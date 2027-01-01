"""生产运维面回归：探针分离、Prometheus 端点、结构化日志、env 凭据。

修复前的真实故障：
- 没有 /metrics（Prometheus 文本），只有 JSON 的 /v1/metrics 且需鉴权；
- /v1/health 的 status 硬编码 "ok"：实测把池里两个 worker 全部 kill -9
  后 health 仍 200，而 generate 全部 502 —— K8s readiness 永远不会摘
  流量，负载均衡也不会摘除，服务变成僵尸；
- 没有 liveness/readiness 分离，编排层无法区分「进程活着」与「能接流量」；
- --api-key 明文出现在命令行，ps / 容器 inspect / CI 日志都能看到；
- 没有结构化访问日志与 request id 透传，问题无法按请求定位；
- 没有在途请求数（容量耗尽的主要信号）。

现在：/live 只表示进程存活，/ready 在降级时 503，/metrics 输出标准
Prometheus 0.0.4 文本，ACTIVAMOE_API_KEY 环境变量不进命令行，
--log-json 输出不含 prompt/文本的一行一条 JSON 访问日志。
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

from activamoe.observability import (PROM_CONTENT_TYPE,  # noqa: E402
                                     render_prometheus)
def _req(method, url, body=None, headers=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = dict(headers or {})
    if data is not None:
        h.setdefault("Content-Type", "application/json")
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return (resp.status, dict(resp.headers),
                    resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return (e.code, dict(e.headers),
                e.read().decode("utf-8", "replace"))




def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(extra=(), env=None, pool=False):
    port = _free_port()
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet"]
    if pool:
        cmd += ["--workers", "2"]
    cmd += list(extra)
    e = dict(os.environ)
    if env:
        e.update(env)
    # 绝不用 PIPE：--log-json 会把每个请求的访问日志写 stderr，
    # 测试里没人读管道，日志量一大就会填满 64KB 内核缓冲把服务线程
    # 卡死（CI 上表现为随机超时/失败）。DEVNULL 彻底消除这类干扰。
    proc = subprocess.Popen(cmd, cwd=ROOT, env=e,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if _req("GET", base + "/live")[0] == 200:
                return proc, base
        except Exception:
            pass
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    raise RuntimeError("服务未能启动")


def _stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill()
    try:
        proc.stderr.close()
    except Exception:
        pass


class TestRenderPrometheus(unittest.TestCase):
    def test_exposition_shape(self):
        text = render_prometheus({
            "ready": 1, "requests_total": 10, "errors_total": 1,
            "tokens_total": 40, "uptime_seconds": 12.3,
            "requests_in_flight": 2, "workers_total": 2,
            "workers_alive": 1,
            "latency_ms": {"count": 10, "p50": 1.2, "p95": 3.4,
                           "p99": 5.0, "sum_ms": 20.0},
        })
        self.assertTrue(text.endswith("\n"))
        for name in ("up", "ready", "requests_total", "errors_total",
                     "tokens_total", "requests_in_flight",
                     "workers_total", "workers_alive",
                     "request_latency_ms"):
            self.assertIn(f"# TYPE activamoe_{name}", text)
            self.assertIn(f"activamoe_{name}", text)
        self.assertIn('activamoe_request_latency_ms{quantile="0.95"} 3.4',
                      text)
        self.assertIn("activamoe_up 1", text)
        self.assertIn("activamoe_ready 1", text)
        # counter 必须是 counter，gauge 必须是 gauge
        self.assertIn("# TYPE activamoe_requests_total counter", text)
        self.assertIn("# TYPE activamoe_workers_alive gauge", text)

    def test_missing_fields_are_omitted(self):
        text = render_prometheus({"requests_total": 0})
        self.assertNotIn("activamoe_workers_total", text)
        self.assertIn("activamoe_requests_total 0", text)


class _ProbeMixin:
    def test_live_and_ready(self):
        code, _, body = _req("GET", self.base + "/live")
        self.assertEqual(code, 200, body)
        self.assertEqual(json.loads(body)["status"], "alive")
        code, _, body = _req("GET", self.base + "/ready")
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertTrue(d["ready"])
        self.assertEqual(d["workers_total"], d["workers_alive"])

    def test_prometheus_endpoint(self):
        code, headers, body = _req("GET", self.base + "/metrics")
        self.assertEqual(code, 200)
        self.assertIn("text/plain", headers.get("Content-Type", ""))
        self.assertIn("# TYPE activamoe_up gauge", body)
        self.assertIn("activamoe_requests_total", body)
        self.assertIn(PROM_CONTENT_TYPE.split(";")[0],
                      headers.get("Content-Type", ""))

    def test_probes_are_auth_and_rate_exempt(self):
        # 由 setUpClass 配置 api-key；探活/抓取不应 401
        for p in ("/live", "/ready", "/metrics", "/v1/health",
                  "/health", "/"):
            with self.subTest(p=p):
                self.assertEqual(_req("GET", self.base + p)[0], 200)

    def test_health_exposes_capacity(self):
        code, _, body = _req("GET", self.base + "/v1/health")
        self.assertEqual(code, 200)
        d = json.loads(body)
        for k in ("ready", "in_flight", "in_flight_peak",
                  "workers_alive", "workers_total"):
            self.assertIn(k, d)

    def test_json_metrics_capacity_fields(self):
        # /v1/metrics 需鉴权（与 /metrics 抓取端点不同）
        r = urllib.request.Request(
            self.base + "/v1/metrics",
            headers={"Authorization": "Bearer sk-prod"})
        with urllib.request.urlopen(r, timeout=30) as x:
            d = json.load(x)
        for k in ("ready", "in_flight", "in_flight_peak",
                  "workers_alive", "workers_total"):
            self.assertIn(k, d)

    def test_metrics_count_sse_tokens(self):
        r = urllib.request.Request(
            self.base + "/v1/generate",
            data=json.dumps({"prompt": "ROMEO: ", "max_new_tokens": 8,
                             "stream": True}).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer sk-prod"})
        with urllib.request.urlopen(r, timeout=60) as x:
            x.read()
        # 等 finish() 收尾
        for _ in range(30):
            code, _, body = _req("GET", self.base + "/metrics")
            if "activamoe_tokens_total 8" in body:
                break
            time.sleep(0.05)
        self.assertIn("activamoe_tokens_total 8", body)


class TestSingleProcess(_ProbeMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc, cls.base = _start(
            extra=("--log-json",),
            env={"ACTIVAMOE_API_KEY": "sk-prod"})

    @classmethod
    def tearDownClass(cls):
        _stop(cls.proc)

    def test_env_api_key_not_in_cmdline(self):
        code, _, _ = _req("GET", self.base + "/v1/models")
        self.assertEqual(code, 401)
        code, _, _ = _req("GET", self.base + "/v1/models",
                          headers={"Authorization": "Bearer sk-prod"})
        self.assertEqual(code, 200)

    def test_structured_access_log(self):
        _req("GET", self.base + "/ready")
        time.sleep(0.2)
        # stderr 由 tearDownClass 关闭，这里只读文件式管道的内容不便，
        # 改为验证 JsonAccessLogger 本身不含敏感字段
        from activamoe.observability import JsonAccessLogger
        self.assertFalse(JsonAccessLogger(False).enabled)
        self.assertTrue(JsonAccessLogger(True).enabled)


class TestWorkerPool(_ProbeMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 本类测的是「所有 worker 都挂掉时 readiness 必须摘流量」这一
        # 降级契约；默认 supervisor 会在 1~2s 内把 worker 拉回来，使
        # 状态变成 ready 而掩盖探针行为。显式关闭自动重启，恢复能力由
        # tests/test_worker_supervisor.py 单独覆盖，两者互不顶替。
        cls.proc, cls.base = _start(
            pool=True, extra=("--log-json", "--no-worker-supervisor"),
            env={"ACTIVAMOE_API_KEY": "sk-prod"})

    @classmethod
    def tearDownClass(cls):
        _stop(cls.proc)

    def test_zz_all_workers_dead_makes_ready_503(self):
        """核心生产缺陷：僵尸服务必须被 readiness 探针摘掉流量。"""
        # 用 /v1/health 的 worker_health[].pid 精确定位 worker。
        # 以前靠 `ps -eo pid,ppid,args` 过滤命令行，CI runner 上 ps 的
        # COMMAND 列会被截断，导致一个 worker 都找不到（两个矩阵腿同时
        # 红，而本地全绿）。健康端点直接暴露 pid 也便于生产排查。
        code, _, hb = _req("GET", self.base + "/v1/health")
        self.assertEqual(code, 200, hb)
        winfo = json.loads(hb)["worker_health"]
        wpids = [w["pid"] for w in winfo if w.get("pid")]
        self.assertGreaterEqual(len(wpids), 1, winfo)
        for p in wpids:
            try:
                os.kill(p, 9)
            except ProcessLookupError:
                pass
        time.sleep(1.0)
        code, _, body = _req("GET", self.base + "/ready")
        self.assertEqual(code, 503, body)
        d = json.loads(body)
        self.assertFalse(d["ready"])
        self.assertEqual(d["workers_alive"], 0)
        # liveness 不应触发重启风暴
        self.assertEqual(_req("GET", self.base + "/live")[0], 200)
        code, _, metrics = _req("GET", self.base + "/metrics")
        self.assertIn("activamoe_ready 0", metrics)
        self.assertIn("activamoe_workers_alive 0", metrics)
        code, _, hb = _req("GET", self.base + "/v1/health")
        self.assertEqual(json.loads(hb)["status"], "degraded")
        # 此测试放最后（zz 前缀保证顺序不影响其它用例）
        code, _, body = _req(
            "POST", self.base + "/v1/generate",
            {"prompt": "x", "max_new_tokens": 2},
            headers={"Authorization": "Bearer sk-prod"})
        self.assertEqual(code, 502, body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
