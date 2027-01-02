"""请求体边界安全 + Prometheus 延迟 summary 窗口口径。

修复前实测的四个真实缺陷：
1. POST /v1/generate 带 `Transfer-Encoding: chunked` 的合法 JSON 返回
   **200**：标准库不解析 chunked，服务端当作 0 字节 body，客户端传的
   prompt/temperature 全部被静默丢弃，改用默认参数生成；chunk 字节还
   留在 rfile 里被 keep-alive 循环解析成下一条畸形请求（多出一条 400）。
2. CL+TE 同时存在只是碰巧因读 2 字节解析失败而 400，没有明确拒绝这种
   经典请求走私歧义。
3. 声明超大 Content-Length 被拒后不关连接，未读 body 被当成下一条
   请求，实测一次产生两条错误响应。
4. 延迟样本只留最近 4000 个，但 sum_ms 是所有历史请求的累计和；
   Prometheus summary 的 `_sum/_count` 因此口径不一致。实测 20 万次
   × 10ms 的恒定请求后，平均延迟被报成 500ms 且随运行时长线性增长。

现在：单进程与池共用 http_body.read_body_bytes（明确拒绝 TE、CL+TE、
超大 CL、短读），未读完 body 的任何响应都带 Connection: close 并断连；
延迟和改为窗口内滚动和，_sum/_count 始终同属最近 4000 个生成请求。
"""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.http_body import BodyError, read_body_bytes  # noqa: E402
from activamoe.observability import render_prometheus  # noqa: E402
from activamoe.server import ActivaMoEServer  # noqa: E402
from activamoe.workers import _PoolState  # noqa: E402


class _Headers(dict):
    def get(self, k, d=None):
        return super().get(k, d)


class _Sock:
    def __init__(self):
        self.timeout = None

    def gettimeout(self):
        return self.timeout

    def settimeout(self, v):
        self.timeout = v


class TestRequestBodyModule(unittest.TestCase):
    def test_reject_chunked_and_ambiguity(self):
        with self.assertRaises(BodyError) as c:
            read_body_bytes(_Headers({"Transfer-Encoding": "chunked"}),
                            io.BytesIO(b""), _Sock())
        self.assertIn("Transfer-Encoding", str(c.exception))
        with self.assertRaises(BodyError) as c:
            read_body_bytes(_Headers({"Transfer-Encoding": "chunked",
                                     "Content-Length": "42"}),
                            io.BytesIO(b""), _Sock())
        self.assertIn("不能同时存在", str(c.exception))

    def test_identity_and_normal_body(self):
        self.assertEqual(read_body_bytes(
            _Headers({"Transfer-Encoding": "identity",
                      "Content-Type": "application/json",
                      "Content-Length": "3"}),
            io.BytesIO(b"abc"), _Sock()), b"abc")
        self.assertEqual(read_body_bytes(_Headers({}),
                                        io.BytesIO(b""), _Sock()), b"")

    def test_bad_length_and_short_read(self):
        for h in ({"Content-Length": "-1"},
                  {"Content-Length": "abc"},
                  {"Content-Length": str((1 << 20) + 1),
                   "Content-Type": "application/json"}):
            with self.subTest(h=h):
                with self.assertRaises(BodyError):
                    read_body_bytes(_Headers(h), io.BytesIO(b""), _Sock())
        with self.assertRaises(BodyError) as c:
            read_body_bytes(_Headers({"Content-Length": "10",
                                     "Content-Type": "application/json"}),
                            io.BytesIO(b"abc"), _Sock())
        self.assertIn("不完整", str(c.exception))


class TestLatencyWindow(unittest.TestCase):
    def _empty_server(self):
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

    def test_single_process_sum_matches_window(self):
        s = self._empty_server()
        for _ in range(200000):
            s.record_latency(10.0, 0)
        d = s.metrics_snapshot()["latency_ms"]
        self.assertEqual(d["count"], 4000)
        self.assertEqual(d["sum_ms"], 40000.0)
        self.assertAlmostEqual(d["sum_ms"] / d["count"], 10.0)
        t = render_prometheus(s.metrics_snapshot())
        lines = {l.split()[0]: l.split()[-1] for l in t.splitlines()
                 if l.startswith("activamoe_request_latency_ms_")}
        self.assertAlmostEqual(
            float(lines["activamoe_request_latency_ms_sum"]) /
            float(lines["activamoe_request_latency_ms_count"]), 10.0)

    def test_pool_sum_matches_window(self):
        st = _PoolState([], None, 0, 0)
        for _ in range(200000):
            st.record_latency(10.0, 0)
        d = st.metrics_snapshot()["latency_ms"]
        self.assertEqual(d["count"], 4000)
        self.assertEqual(d["sum_ms"], 40000.0)
        self.assertAlmostEqual(d["sum_ms"] / d["count"], 10.0)

    def test_rolling_sum_tracks_actual_samples(self):
        for obj in (self._empty_server(), _PoolState([], None, 0, 0)):
            with self.subTest(type=type(obj).__name__):
                for i in range(1, 4501):
                    obj.record_latency(float(i), 0)
                d = obj.metrics_snapshot()["latency_ms"]
                self.assertEqual(d["count"], 4000)
                self.assertAlmostEqual(
                    d["sum_ms"], sum(range(501, 4501)), places=1)
                self.assertAlmostEqual(d["sum_ms"] / d["count"],
                                       (501 + 4500) / 2, places=2)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=()):
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet",
           *extra]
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


def _raw(port, data, timeout=4):
    s = socket.create_connection(("127.0.0.1", port))
    s.settimeout(timeout)
    s.sendall(data)
    out = b""
    try:
        while True:
            x = s.recv(65536)
            if not x:
                break
            out += x
    except socket.timeout:
        pass
    s.close()
    return out


def _gen(port, path="/v1/generate", body=b'{"prompt":"ROMEO: ",'
         b'"max_new_tokens":2}'):
    return (f"POST {path} HTTP/1.1\r\nHost: x\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n").encode() + body


class TestHttpBodyBoundary(unittest.TestCase):
    """单进程与池都要守住同一套请求体边界。"""

    def _suite(self, p, base, port):
        try:
            body = b'{"prompt":"ROMEO: ","max_new_tokens":4}'
            chunked = (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                       b"Content-Type: application/json\r\n"
                       b"Transfer-Encoding: chunked\r\n\r\n"
                       + (b"%x\r\n" % len(body)) + body + b"\r\n0\r\n\r\n")
            out = _raw(port, chunked)
            self.assertIn(b"400 Bad Request", out)
            self.assertIn("Transfer-Encoding".encode(), out)
            self.assertIn(b"Connection: close", out)
            self.assertEqual(out.count(b"HTTP/1.1 4"), 1,
                             "chunk 残留不应被解析成第二条请求")

            both = (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 2\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
            out = _raw(port, both)
            self.assertIn(b"400 Bad Request", out)
            self.assertIn("不能同时存在".encode(), out)
            self.assertIn(b"Connection: close", out)
            self.assertEqual(out.count(b"HTTP/1.1 4"), 1)

            # 超大 CL + 同连接后续请求：只能有一条 400，且明确断连
            out = _raw(port,
                       b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                       b"Content-Length: 1500000\r\n\r\n"
                       + b'{"prompt":"AAAA"}\r\n'
                       + b"GET /live HTTP/1.1\r\nHost: x\r\n\r\n")
            self.assertIn("请求体过大".encode(), out)
            self.assertIn(b"Connection: close", out)
            self.assertEqual(out.count(b"HTTP/1.1 4"), 1, out[:400])

            # 正常 POST 的 keep-alive 不受影响（同一连接两个请求）
            s = socket.create_connection(("127.0.0.1", port))
            s.settimeout(5)
            s.sendall(_gen(port) + _gen(port))
            f = s.makefile("rb")
            ok = 0
            for _ in range(40):
                line = f.readline()
                if not line:
                    break
                if line.startswith(b"HTTP/1.1 200"):
                    ok += 1
                    # 吃掉该响应头与 body
                    n = 0
                    while True:
                        h = f.readline()
                        if h in (b"\r\n", b""):
                            break
                        if h.lower().startswith(b"content-length:"):
                            n = int(h.split(b":", 1)[1])
                    if n:
                        f.read(n)
                    if ok >= 2:
                        break
            s.close()
            self.assertEqual(ok, 2, "正常请求不应被强制断连")
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--workers", "2")))



class TestUndrainedBodyOnRateLimit(unittest.TestCase):
    """限流拒绝发生在读 body 之前，同样不能把残留字节留给下一次解析。"""

    def _suite(self, p, base, port):
        try:
            self.assertEqual(_raw(port, _gen(port)).count(b"200 OK"), 1)
            self.assertEqual(_raw(port, _gen(port)).count(b"200 OK"), 1)
            out = _raw(port, _gen(port))
            self.assertIn(b"429 Too Many Requests", out)
            self.assertIn(b"Connection: close", out)
            self.assertEqual(out.count(b"HTTP/1.1 4"), 1)
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port, ("--rate-limit", "2")))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--rate-limit", "2", "--workers", "2")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
