"""流式生成失败 / 生成路径 4xx 不得伪装成成功，也不得进延迟分位。

三个实测缺口：
1) _stream 的 `except Exception` 分支写 SSE `data: {"error": ...}` 并
   _note_error()，但 HTTP 响应头已是 200：结构化访问日志仍记
   status=200 / level=info，errors_total 涨了却查不到对应日志行。
2) 池 master 的 _pipe 只看 r.status>=400；worker 的 SSE 失败是 200
   响应里夹带的 error 事件，master 的 errors_total 与访问日志完全看不到。
3) 延迟分位此前条件是「path in GENERATE_PATHS 且未取消」，于是
   /v1/generate 的 400 参数错误也进样本：实测 5 个 0.22ms 的 400 把
   p50 从 null 拉到 0.22，与「401/404/429 不进分位」的既有口径矛盾。

现在：
* SSE 失败/夹带 error 时访问日志 status=500 + error 字段 + level=error
  （HTTP 层 200 是 SSE 协议要求，不变）；池 master 同步 note_error。
* 延迟分位只收「2xx 成功完成、未取消、无 log_error」的生成请求。
* requests 分母、cancelled、token 记账口径全部不变。
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.observability import JsonAccessLogger, _HELP  # noqa: E402
from activamoe.workers import _PoolState, _ProxyHandler  # noqa: E402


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


def _post(base, obj, timeout=20):
    body = json.dumps(obj).encode()
    r = urllib.request.Request(base + "/v1/generate", data=body,
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as x:
            return x.status, x.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class TestLatencyOnlySuccessfulGenerations(unittest.TestCase):
    def _suite(self, p, base, port):
        try:
            a = _metrics(base)
            for _ in range(5):
                code, _ = _post(base, {"prompt": "x",
                                      "max_new_tokens": 0})
                self.assertEqual(code, 400)
            b = _metrics(base)
            self.assertEqual(b["latency_ms"]["count"],
                             a["latency_ms"]["count"],
                             "400 参数错误不该进延迟分位")
            self.assertEqual(b["errors"] - a["errors"], 5)
            self.assertGreater(b["requests"], a["requests"])

            # 成功生成仍正常入账
            code, _ = _post(base, {"prompt": "ROMEO: ",
                                   "max_new_tokens": 8})
            self.assertEqual(code, 200)
            c = _metrics(base)
            self.assertEqual(c["latency_ms"]["count"],
                             b["latency_ms"]["count"] + 1)
            self.assertGreater(c["latency_ms"]["p50"] or 0, 1)
            self.assertGreater(c["total_tokens"], b["total_tokens"])

            text = urllib.request.urlopen(
                base + "/metrics", timeout=5).read().decode()
            self.assertIn("成功完成且未被取消的生成请求", text)
            self.assertIn(_HELP["request_latency_ms"], text)
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--workers", "2")))


class TestSingleProcessStreamFailure(unittest.TestCase):
    """同进程 patch stream_generate，注入真实生成期异常。"""

    def test_access_log_marks_sse_failure(self):
        from activamoe import cli
        from activamoe.runtime import ActivaMoE

        port = _free_port()
        model = ActivaMoE.from_pretrained(MODEL)

        def boom(*args, **kwargs):
            raise RuntimeError("injected stream failure")
        model.stream_generate = boom

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            srv = cli.serve(model, port=port, blocking=False,
                            verbose=False, log_json=True)
            base = f"http://127.0.0.1:{port}"
            try:
                for _ in range(120):
                    try:
                        urllib.request.urlopen(base + "/live",
                                               timeout=1).read()
                        break
                    except Exception:
                        time.sleep(0.02)
                a = _metrics(base)
                code, out = _post(base, {"prompt": "ROMEO: ",
                                         "max_new_tokens": 4,
                                         "stream": True})
                self.assertEqual(code, 200)   # SSE 协议仍是 200
                self.assertIn(b'"error"', out)
                time.sleep(0.3)
                c = _metrics(base)
                self.assertEqual(c["errors"] - a["errors"], 1)
                self.assertEqual(c["latency_ms"]["count"],
                                 a["latency_ms"]["count"],
                                 "失败的生成不该进延迟分位")
                self.assertEqual(c["cancelled"], a["cancelled"],
                                 "失败不是取消")
            finally:
                srv.shutdown()
                srv.server_close()
        lines = [json.loads(l) for l in buf.getvalue().splitlines()
                 if l.strip()]
        gen = [r for r in lines if r.get("path") == "/v1/generate"]
        self.assertEqual(len(gen), 1)
        self.assertEqual(gen[0]["status"], 500)
        self.assertEqual(gen[0]["level"], "error")
        self.assertIn("error", gen[0])
        self.assertNotIn("cancelled", gen[0])
        self.assertIn("request_id", gen[0])


class _FakeResp:
    status = 200

    def __init__(self, lines):
        self.fp = io.BytesIO(lines)

    def getheader(self, key):
        return ("text/event-stream; charset=utf-8"
                if key == "Content-Type" else None)

    def getheaders(self):
        return [("Content-Type", "text/event-stream; charset=utf-8")]

    def read(self):
        return b""


class _FakeConn:
    def close(self):
        pass


class TestPoolProxySseFailure(unittest.TestCase):
    """池 master 从 200 SSE 的 error 事件中识别失败。"""

    def _handler(self, lines):
        st = _PoolState([], None, 0, 0)
        st.access_log = JsonAccessLogger(False)
        srv = types.SimpleNamespace(state=st, verbose=False)
        a, b = socket.socketpair()
        # BaseHTTPRequestHandler.handle() 会在构造时立刻读请求行；
        # socketpair 对端不发数据就会等满 60s 连接超时。测试只需
        # handler 实例，屏蔽 handle 后再手动 setup() 重开 wfile。
        from unittest import mock
        with mock.patch.object(_ProxyHandler, "handle",
                               lambda self: None):
            h = _ProxyHandler(a, ("127.0.0.1", 1), srv)
        h.setup()
        h.request_version = "HTTP/1.1"
        h.protocol_version = "HTTP/1.1"
        h._extra_headers = {}
        h.path = "/v1/generate"
        h.command = "POST"
        h._rid = "pool-test"
        h._log_path = "/v1/generate"
        h._method = "POST"
        return st, h, a, b, _FakeResp(lines)

    def _run(self, lines):
        st, h, a, b, r = self._handler(lines)
        try:
            h._begin()
            h._start_request()
            before = st.counters()
            h._pipe(_FakeConn(), r, True, None)
            h.wfile.flush()
            out = b.recv(65536)
            return st, h, before, out
        finally:
            b.close()
            a.close()

    def test_error_event_is_counted_and_logged_as_failure(self):
        lines = (b'data: {"token": "x"}\n\n'
                 + b'data: {"error": "\xe6\xb5\x81\xe5\xbc\x8f'
                   b'\xe7\x94\x9f\xe6\x88\x90\xe5\xa4\xb1\xe8\xb4\xa5"}\n\n'
                 + b'data: [DONE]\n\n')
        st, h, before, out = self._run(lines)
        self.assertEqual(st.counters()[1] - before[1], 1)
        self.assertEqual(h._status, 500)
        self.assertEqual(h._log_error, "流式生成失败")
        self.assertEqual(h.emitted_tokens, 1)
        self.assertFalse(h._cancelled)
        self.assertIn(b"HTTP/1.1 200 OK", out)  # SSE 协议仍是 200
        self.assertIn(b'data: {"error"', out)
        # 失败请求不得进延迟分位
        h._tokens = h.emitted_tokens
        h._finish_one()
        self.assertEqual(st.metrics_snapshot()["latency_ms"]["count"], 0)
        self.assertEqual(st.metrics_snapshot()["tokens_total"], 1)

    def test_normal_sse_stays_success(self):
        lines = (b'data: {"token": "x"}\n\n'
                 b'data: {"token": "y"}\n\n'
                 b'data: [DONE]\n\n')
        st, h, before, out = self._run(lines)
        self.assertEqual(st.counters()[1] - before[1], 0)
        self.assertIsNone(h._log_error)
        self.assertEqual(h.emitted_tokens, 2)
        self.assertFalse(h._cancelled)
        self.assertIn(b"HTTP/1.1 200 OK", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
