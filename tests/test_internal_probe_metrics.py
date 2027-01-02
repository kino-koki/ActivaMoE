"""内部探活/聚合不得污染业务指标，且伪造标记不能让业务请求「隐身」。

修复前的真实故障（实测，2-worker 池）：
上一轮加的 supervisor 每 0.5s 对每个 worker 发 GET /v1/health，
外加 /ready 实时探测与 /v1/health、/v1/metrics、/v1/sessions 的聚合
调用，全都走 worker 的业务指标链路。静置 6 秒不做任何业务请求，
每个 worker 的 requests 净增 12、latency 样本净增 12；同时 K8s 探活
与 Prometheus 抓取的亚毫秒样本把 p50 压到 0.45ms，业务延迟完全失真。

现在：
- serve_pool 生成一次性随机 token 经环境变量交给 worker；master 的
  所有内部调用带 X-ActivaMoE-Internal-Probe: <token>，worker 用常量
  时间比较 + loopback 校验识别，完全不计入 requests/errors/latency/日志。
- 客户端自带的同名头在 master 转发时被无条件剥离，无法借此隐身。
- 延迟分位只统计 GENERATE_PATHS；requests 仍按总 HTTP 请求数，
  保证 error_rate 分母口径不变。
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.server import (INTERNAL_PROBE_HEADER,  # noqa: E402
                              INTERNAL_TOKEN_ENV)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=()):
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet",
           "--rate-limit", "0", *extra]
    log = f"/tmp/activamoe_probe_metrics_{port}.log"
    f = open(log, "w")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=f)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if urllib.request.urlopen(base + "/live", timeout=1).status == 200:
                return p, base, log, f
        except Exception:
            pass
        if p.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError("服务未能启动")


def _stop(p, f=None):
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill()
    if f is not None:
        f.close()


def _get(base, path, timeout=10, headers=None):
    r = urllib.request.Request(base + path, headers=headers or {})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as x:
            return x.status, x.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _metrics(base):
    return json.loads(_get(base, "/v1/metrics")[1])


def _gen(base, extra_headers=None, n=16):
    h = {"Content-Type": "application/json"}
    if extra_headers:
        h.update(extra_headers)
    r = urllib.request.Request(
        base + "/v1/generate",
        data=json.dumps({"prompt": "ROMEO: ",
                         "max_new_tokens": n}).encode(), headers=h)
    with urllib.request.urlopen(r, timeout=20) as x:
        return x.status, json.load(x)


class TestSingleProcessMetricsIsolation(unittest.TestCase):
    def test_probe_paths_do_not_enter_latency(self):
        port = _free_port()
        p, base, log, f = _start(port, ("--log-json",))
        try:
            a = _metrics(base)
            for path in ("/live", "/ready", "/metrics",
                         "/v1/health", "/v1/models"):
                self.assertEqual(_get(base, path)[0], 200, path)
            b = _metrics(base)
            self.assertEqual(b["latency_ms"]["count"],
                             a["latency_ms"]["count"],
                             "运维请求混进了延迟分位")
            self.assertGreater(b["requests"], a["requests"],
                               "requests 仍应是总 HTTP 请求数")
            code, j = _gen(base)
            self.assertEqual(code, 200)
            c = _metrics(base)
            self.assertEqual(c["latency_ms"]["count"],
                             b["latency_ms"]["count"] + 1)
            self.assertGreater(c["latency_ms"]["p50"] or 0, 0)
            # 日志链路完好（曾因变量漏定义而在 _finish_one 报 NameError）
            f.flush()
            with open(log) as fh:
                lines = [json.loads(l) for l in fh
                         if l.strip().startswith("{")]
            self.assertTrue(any(r.get("path") == "/v1/generate"
                                for r in lines))
            self.assertTrue(any(r.get("path") == "/live"
                                for r in lines))
        finally:
            _stop(p, f)

    def test_forged_internal_header_cannot_hide_request(self):
        port = _free_port()
        p, base, log, f = _start(port)
        try:
            a = _metrics(base)
            code, j = _gen(base, {INTERNAL_PROBE_HEADER: "1"})
            self.assertEqual(code, 200)
            b = _metrics(base)
            self.assertGreaterEqual(b["requests"] - a["requests"], 2)
            self.assertEqual(b["latency_ms"]["count"],
                             a["latency_ms"]["count"] + 1)
            self.assertNotEqual(j["id"], "internal")
        finally:
            _stop(p, f)


class TestPoolMetricsIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        port = _free_port()
        cls.proc, cls.base, cls.log, cls.f = _start(
            port, ("--workers", "2", "--log-json"))

    @classmethod
    def tearDownClass(cls):
        _stop(cls.proc, cls.f)

    def test_0_supervisor_probes_do_not_inflate_worker_metrics(self):
        a = _metrics(self.base)
        before = [(x["idx"], x.get("requests", 0),
                   x.get("latency_ms", {}).get("count", 0))
                  for x in a["per_worker"]]
        # 静置 3 秒：supervisor 至少探活 6 轮 × 2 worker
        time.sleep(3)
        b = _metrics(self.base)
        after = [(x["idx"], x.get("requests", 0),
                  x.get("latency_ms", {}).get("count", 0))
                 for x in b["per_worker"]]
        self.assertEqual(after, before,
                         "内部探活污染了 worker 业务指标")
        self.assertEqual(b["latency_ms"]["count"],
                         a["latency_ms"]["count"])

    def test_1_business_request_still_counted_everywhere(self):
        a = _metrics(self.base)
        code, j = _gen(self.base)
        self.assertEqual(code, 200)
        b = _metrics(self.base)
        self.assertEqual(b["latency_ms"]["count"],
                         a["latency_ms"]["count"] + 1)
        self.assertGreater(b["latency_ms"]["p50"] or 0, 0)
        self.assertGreater(b["total_tokens"], a["total_tokens"])
        # worker 侧也应看到这 1 次业务请求（转发不带 internal 头）
        self.assertGreater(
            sum(x.get("requests", 0) for x in b["per_worker"]),
            sum(x.get("requests", 0) for x in a["per_worker"]))

    def test_2_forged_internal_header_cannot_hide_request(self):
        a = _metrics(self.base)
        code, j = _gen(self.base, {INTERNAL_PROBE_HEADER: "1"})
        self.assertEqual(code, 200)
        b = _metrics(self.base)
        self.assertEqual(b["latency_ms"]["count"],
                         a["latency_ms"]["count"] + 1)
        self.assertNotEqual(j["id"], "internal")
        # 聚合时 worker 也真的把它当业务请求处理了
        self.assertGreater(
            sum(x.get("requests", 0) for x in b["per_worker"]),
            sum(x.get("requests", 0) for x in a["per_worker"]))

    def test_3_error_rate_denominator_unchanged(self):
        a = _metrics(self.base)
        self.assertEqual(_get(self.base, "/definitely-not-found")[0], 404)
        b = _metrics(self.base)
        self.assertGreater(b["errors"], a["errors"])
        self.assertLessEqual(b["error_rate"], 1.0)
        self.assertGreaterEqual(b["error_rate"], 0.0)
        self.assertEqual(b["latency_ms"]["count"],
                         a["latency_ms"]["count"],
                         "404 不该进延迟分位")

    def test_4_worker_token_is_not_exposed_to_clients(self):
        """worker 环境变量里的 token 不能出现在任何对外响应里。"""
        h = json.loads(_get(self.base, "/v1/health")[1])
        self.assertNotIn(INTERNAL_TOKEN_ENV, json.dumps(h))
        self.assertNotIn(INTERNAL_PROBE_HEADER, json.dumps(h))
        m = json.dumps(_metrics(self.base))
        self.assertNotIn("internal_token", m)


if __name__ == "__main__":
    unittest.main(verbosity=2)
