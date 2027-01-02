"""客户端取消的请求不得进入生成延迟分位，但 token/请求数仍如实入账。

修复前实测（5 个正常 64-token 请求建立基线，再发 5 个 SSE 只读 1 个
事件就断开的请求）：
- 单进程：latency_ms.count 5 -> 10，p50 46.82 -> 35.42；
- 池：latency_ms.count 5 -> 10，p50 52.21 -> **7.91**（被 5 个几毫秒
  的取消样本拉低 6 倍）。

取消请求的耗时取决于「客户端何时断开」，不是服务端生成能力，混入
summary 会让 SLI 随客户端行为漂移，告警阈值失去意义。现在把 token
累加拆成 note_tokens（总是调用），延迟样本只在「生成类路径 + 未被
取消」时记录；requests 分母与 cancelled_total 口径完全不变。
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.request
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.observability import render_prometheus  # noqa: E402
from activamoe.server import ActivaMoEServer  # noqa: E402
from activamoe.workers import _PoolState  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=()):
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet", *extra]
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


def _metrics(base):
    return json.load(urllib.request.urlopen(base + "/v1/metrics",
                                           timeout=5))


def _normal(base, n=64):
    body = json.dumps({"prompt": "ROMEO: ", "max_new_tokens": n,
                       "temperature": 0}).encode()
    r = urllib.request.Request(base + "/v1/generate", data=body,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=30) as x:
        x.read()


def _prom_sum_count(base):
    text = urllib.request.urlopen(base + "/metrics", timeout=5).read().decode()
    m = {l.split()[0]: float(l.split()[1]) for l in text.splitlines()
         if l.startswith("activamoe_request_latency_ms_")}
    return (m.get("activamoe_request_latency_ms_sum"),
            m.get("activamoe_request_latency_ms_count"))


def _cancel(port):
    """SSE 只读头 + 1 个 data 事件就断开，制造服务端取消。"""
    body = json.dumps({"prompt": "ROMEO: ", "max_new_tokens": 1024,
                       "stream": True}).encode()
    s = socket.create_connection(("127.0.0.1", port))
    s.settimeout(5)
    s.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
              b"Content-Type: application/json\r\nContent-Length: "
              + str(len(body)).encode() + b"\r\n\r\n" + body)
    f = s.makefile("rb")
    for _ in range(8):
        if f.readline() in (b"\r\n", b""):
            break
    for _ in range(2):
        f.readline()
    f.close()
    s.close()


class TestTokenAccountingSplit(unittest.TestCase):
    """引擎级：note_tokens 与 record_latency 互不干扰。"""

    def _server(self):
        s = ActivaMoEServer.__new__(ActivaMoEServer)
        s.metrics_lock = threading.Lock()
        s.counter_lock = threading.Lock()
        s.latencies = deque(maxlen=4000)
        s.total_tokens = 0
        s.latency_window_sum_ms = 0.0
        s.in_flight = 0
        s.in_flight_peak = 0
        s.started = time.time()
        s.n_requests = 0
        s.n_errors = 0
        s.n_cancelled = 0
        s.draining = False
        s.model = object()
        s.dynamic_batch = None
        s.limiter = type("L", (object,), {"stats": lambda x: {}})()
        return s

    def test_note_tokens_does_not_create_latency_sample(self):
        for obj in (self._server(), _PoolState([], None, 0, 0)):
            with self.subTest(type=type(obj).__name__):
                obj.note_tokens(7)
                snap = obj.metrics_snapshot()
                self.assertEqual(snap["tokens_total"], 7)
                self.assertEqual(snap["latency_ms"]["count"], 0)
                self.assertIsNone(snap["latency_ms"]["p50"])
                obj.record_latency(12.5)
                snap = obj.metrics_snapshot()
                self.assertEqual(snap["tokens_total"], 7)
                self.assertEqual(snap["latency_ms"]["count"], 1)
                self.assertEqual(snap["latency_ms"]["sum_ms"], 12.5)


class TestCancelledLatencyHttp(unittest.TestCase):
    def _suite(self, p, base, port):
        try:
            for _ in range(5):
                _normal(base, 64)
            a = _metrics(base)
            self.assertEqual(a["latency_ms"]["count"], 5)
            base_p50 = a["latency_ms"]["p50"]
            sum_a, count_a = _prom_sum_count(base)
            self.assertGreater(base_p50 or 0, 5)

            for _ in range(5):
                _cancel(port)
            time.sleep(0.6)
            b = _metrics(base)

            self.assertEqual(b["latency_ms"]["count"], 5,
                             "取消请求混进了延迟分位")
            self.assertEqual(b["latency_ms"]["p50"], base_p50,
                             "取消请求拉低了 p50")
            sum_b, count_b = _prom_sum_count(base)
            self.assertEqual(sum_b, sum_a,
                             "summary _sum/_count 必须同窗口")
            self.assertEqual(count_b, count_a)
            self.assertGreaterEqual(b["cancelled"] - a["cancelled"], 1,
                                   "取消计数仍应增长")
            self.assertGreater(b["requests"], a["requests"],
                               "requests 分母口径不能变")
            self.assertGreaterEqual(b["total_tokens"], a["total_tokens"],
                                    "已发 token 仍应如实入账")

            # 取消之后正常请求仍进分位
            _normal(base, 64)
            c = _metrics(base)
            self.assertEqual(c["latency_ms"]["count"], 6)

            text = urllib.request.urlopen(
                base + "/metrics", timeout=5).read().decode()
            self.assertIn("完成且未被取消的生成请求", text)
            m = {l.split()[0]: float(l.split()[1])
                 for l in text.splitlines()
                 if l.startswith("activamoe_request_latency_ms_")}
            self.assertEqual(m.get("activamoe_request_latency_ms_count"),
                             6)
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--workers", "2")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
