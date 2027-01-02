"""Prometheus 抓取端补齐运维告警信号 + SSE 反代缓冲头。

修复前的实测缺口（/metrics 文本只有 14 个 TYPE）：
前面几轮建立的信号在 /v1/metrics JSON 里看得到，但 Prometheus 完全
抓不到——限流器 rate_limit.{tracked_keys, evictions, over_capacity}、
draining 排空状态、worker_restart_failures_total、sid_bindings、
rate_limit_limit/window_s/max_keys。容量防御的 over_capacity 是关键的
"限流正在拒绝新客户端"告警，却没有对应 counter，运维无法告警。

另外 SSE 响应只有 Cache-Control: no-cache：nginx 默认
proxy_buffering on 会把事件攒成一次性响应，客户端看不到逐 token 流，
服务端的 _peer_closed 断连探测也因网关保持连接而失效。

现在：render_prometheus 展开嵌套 rate_limit 为扁平 gauge/counter；
补齐 draining / sid_bindings / worker_restart_failures_total；
SSE 增加 X-Accel-Buffering: no（池 _pipe 原样透传，不重复）；
CORS Allow-Methods 补 HEAD 以支持预检。
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.observability import render_prometheus  # noqa: E402
from activamoe.ratelimit import SlidingWindowLimiter  # noqa: E402

PROM_COUNTERS = ("cancelled_total", "worker_restarts_total",
                 "worker_restart_failures_total",
                 "rate_limit_evictions_total",
                 "rate_limit_over_capacity_total",
                 "aggregation_unavailable_total")
PROM_GAUGES = ("draining", "sid_bindings", "rate_limit_limit",
               "rate_limit_window_s", "rate_limit_tracked_keys",
               "rate_limit_max_keys")


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=()):
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet",
           "--rate-limit", "2", *extra]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if urllib.request.urlopen(base + "/live", timeout=1).status == 200:
                return p, base, port
        except Exception:
            pass
        if p.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError("服务未能启动")


def _stop(p):
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill()


def _prom(text):
    """解析 Prometheus exposition 为 {指标名: (type, value)}。"""
    out = {}
    typ = None
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            _, _, name, t = line.split()
            typ = t
        elif line and not line.startswith("#"):
            parts = line.split()
            if len(parts) >= 2 and typ:
                out[parts[0]] = (typ, parts[1])
                typ = None
    return out


def _sse_heads(port):
    body = json.dumps({"prompt": "ROMEO: ", "max_new_tokens": 3,
                       "stream": True}).encode()
    s = socket.create_connection(("127.0.0.1", port))
    s.settimeout(5)
    s.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
              b"Content-Type: application/json\r\nContent-Length: "
              + str(len(body)).encode() + b"\r\n\r\n" + body)
    f = s.makefile("rb")
    out = b""
    for _ in range(30):
        line = f.readline()
        if line in (b"\r\n", b""):
            break
        out += line
    f.close()
    s.close()
    return out.decode(errors="replace")


class TestRenderPrometheus(unittest.TestCase):
    def test_rate_limit_nested_fields_are_flattened(self):
        snap = {"requests_total": 10, "errors_total": 1,
                "tokens_total": 5, "uptime_seconds": 3.0,
                "draining": 1, "sid_bindings": 7,
                "cancelled_total": 0, "worker_restarts_total": 1,
                "worker_restart_failures_total": 2,
                "aggregation_unavailable_total": 3,
                "rate_limit": {"limit": 2, "window_s": 60.0,
                               "tracked_keys": 3, "max_keys": 4096,
                               "evictions": 11,
                               "over_capacity": 4}}
        text = render_prometheus(snap)
        m = _prom(text)
        self.assertEqual(m["activamoe_rate_limit_limit"],
                         ("gauge", "2"))
        self.assertEqual(m["activamoe_rate_limit_tracked_keys"],
                         ("gauge", "3"))
        self.assertEqual(m["activamoe_rate_limit_max_keys"],
                         ("gauge", "4096"))
        self.assertEqual(m["activamoe_rate_limit_evictions_total"],
                         ("counter", "11"))
        self.assertEqual(m["activamoe_rate_limit_over_capacity_total"],
                         ("counter", "4"))
        self.assertEqual(m["activamoe_draining"], ("gauge", "1"))
        self.assertEqual(m["activamoe_sid_bindings"], ("gauge", "7"))
        self.assertEqual(m["activamoe_worker_restart_failures_total"],
                         ("counter", "2"))
        self.assertEqual(m["activamoe_aggregation_unavailable_total"],
                         ("counter", "3"))
        # 每个指标都有 HELP，且 HELP 文案不是裸露的键名
        for name in PROM_GAUGES + PROM_COUNTERS:
            with self.subTest(name=name):
                self.assertIn(f"# TYPE activamoe_{name}", text)
                help_line = [l for l in text.splitlines()
                             if l.startswith(f"# HELP activamoe_{name} ")]
                self.assertEqual(len(help_line), 1)
                self.assertNotIn(help_line[0].split(" ", 3)[3],
                                 (name, f"activamoe_{name}"))
        # 嵌套对象本身不应污染 exposition
        self.assertNotIn("rate_limit{", text)

    def test_missing_rate_limit_is_safe(self):
        text = render_prometheus({"requests_total": 0})
        self.assertIn("activamoe_up", text)
        self.assertNotIn("activamoe_rate_limit_", text)

    def test_limiter_over_capacity_is_visible_for_alerting(self):
        """真实容量耗尽场景的信号必须能从限流器传到 Prometheus。"""
        lim = SlidingWindowLimiter(2, max_keys=3)
        for k in "abc":
            lim.check(k, 1000.0)
        self.assertFalse(lim.check("d", 1001.0)[0])
        snap = {"rate_limit": lim.stats()}
        m = _prom(render_prometheus(snap))
        self.assertEqual(
            m["activamoe_rate_limit_over_capacity_total"],
            ("counter", "1"))
        self.assertEqual(m["activamoe_rate_limit_tracked_keys"],
                         ("gauge", "3"))
        self.assertEqual(m["activamoe_rate_limit_max_keys"],
                         ("gauge", "3"))


class TestHttpEndpoints(unittest.TestCase):
    def _suite(self, p, base, port):
        try:
            text = urllib.request.urlopen(
                base + "/metrics", timeout=5).read().decode()
            m = _prom(text)
            for name in PROM_GAUGES:
                with self.subTest(gauge=name):
                    self.assertIn("activamoe_" + name, m)
                    self.assertEqual(m["activamoe_" + name][0], "gauge")
            for name in PROM_COUNTERS:
                with self.subTest(counter=name):
                    self.assertIn("activamoe_" + name, m)
                    self.assertEqual(m["activamoe_" + name][0], "counter")
            self.assertEqual(m["activamoe_rate_limit_limit"][1], "2")

            # /v1/metrics 的嵌套 rate_limit 仍保持向后兼容
            j = json.load(urllib.request.urlopen(
                base + "/v1/metrics", timeout=5))
            self.assertIn("rate_limit", j)
            self.assertEqual(j["rate_limit"]["limit"], 2)

            heads = _sse_heads(port)
            self.assertIn("200 OK", heads)
            self.assertIn("text/event-stream", heads)
            self.assertEqual(heads.lower().count("x-accel-buffering: no"),
                             1, "池透传不得产生重复头")
            self.assertIn("HEAD", heads)
            self.assertEqual(
                heads.lower().count("access-control-allow-methods"), 1)
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--workers", "2")))

    def test_metric_shape_is_identical_across_deployments(self):
        """同一套告警规则应对单进程与池都适用，不能一边 no-data。"""
        shapes = []
        for extra in ((), ("--workers", "2")):
            port = _free_port()
            p, base, _ = _start(port, extra)
            try:
                text = urllib.request.urlopen(
                    base + "/metrics", timeout=5).read().decode()
                shapes.append(set(l.split()[2] for l in text.splitlines()
                                  if l.startswith("# TYPE ")))
            finally:
                _stop(p)
        self.assertEqual(shapes[0], shapes[1])
        self.assertGreaterEqual(len(shapes[0]), 24)


if __name__ == "__main__":
    unittest.main(verbosity=2)
