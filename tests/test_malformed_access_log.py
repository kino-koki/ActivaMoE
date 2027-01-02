"""标准库错误路径也必须写结构化访问日志，且不得打 traceback。

实测（--log-json，单进程与 --workers 池都复现）：发一个畸形请求行
`GARBAGE\\r\\n`，客户端收到正常的 HTTP/1.1 400，requests/errors 也照常
入账，但结构化日志**一行都没有**，stderr 反而多出一段
`AttributeError: '_Handler' object has no attribute 'path'` 的 traceback。

根因是 `_finish_one` 里的

    path = getattr(self, "_log_path", self.path)
    ...
    method=getattr(self, "_method", self.command),
    path=getattr(self, "_log_path", self.path),

`getattr` 的默认参数会被**立即求值**。标准库 `parse_request` 只在成功
解析请求行之后才设置 `self.command` / `self.path`；畸形请求行在设置
这两个属性之前就 `send_error(400)` 并 `return False`，于是默认表达式
抛 AttributeError，冒到 socketserver 的 process_request_thread。异常点
在 `end_request()` 之后、`access_log.log()` 之前：in_flight 已归还，但
`note_tokens`、延迟记账和访问日志整段被跳过。其它标准库错误路径
（HTTP/0.9、431、501、重复 CL）因为请求行解析成功过，反而有日志——
这正好掩盖了唯一一个真正丢日志的入口，也与上一轮刚补的「标准库
错误路径限流兜底」形成「计数有、日志无」的可观测性黑洞。

现在两处 handler 都改成安全的惰性取值：
    path = (getattr(self, "_log_path", None)
            or getattr(self, "path", None) or "/")
    method = (getattr(self, "_method", None)
              or getattr(self, "command", None) or "-")
缺失时回退到 `_begin()` 预置的 "/" 与 "-"。

守护：逐类畸形请求断言恰好 +1 行日志且 status/method/path 正确、
stderr 无 Traceback/AttributeError、requests/errors 计数与日志一致、
整形后的源码不再出现 `getattr(..., self.path)` / `self.command`。
"""
from __future__ import annotations

import inspect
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

from activamoe.server import _Handler  # noqa: E402
from activamoe.workers import _ProxyHandler  # noqa: E402

H = b"Host: x\r\n"

# (名称, 原始请求, 期望状态, 期望 method, 期望 path)
CASES = [
    ("畸形行", b"GARBAGE\r\n" + H + b"\r\n", 400, "-", "/"),
    ("HTTP/0.9", b"GET /live\r\n\r\n", 505, "GET", "/live"),
    ("超长头", b"GET / HTTP/1.1\r\n" + H + b"X-Big: "
     + b"a" * 70000 + b"\r\n\r\n", 431, "-", "/"),
    ("两词请求行", b"GET /live\r\n" + H + b"\r\n", 505, "GET", "/live"),
    ("PUT", b"PUT /v1/generate HTTP/1.1\r\n" + H + b"\r\n",
     501, "PUT", "/v1/generate"),
    ("重复CL", b"POST /v1/generate HTTP/1.1\r\n" + H
     + b"Content-Type: application/json\r\n"
     + b"Content-Length: 2\r\nContent-Length: 3\r\n\r\n{}",
     400, "POST", "/v1/generate"),
]


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=()):
    log = f"/tmp/activamoe_malformed_log_{port}.log"
    f = open(log, "w")
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet",
           "--log-json", *extra]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=f)
    base = f"http://127.0.0.1:{port}"
    for _ in range(400):
        try:
            if urllib.request.urlopen(base + "/live", timeout=1).status == 200:
                return p, base, port, f, log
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
    if f is not None and hasattr(f, "close"):
        f.close()


def _raw(port, data, timeout=6):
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


def _status(out):
    ls = [x.decode() for x in out.split(b"\r\n")
          if x.startswith(b"HTTP/1.1 ")]
    return ls[0] if ls else "NONE"


def _log_lines(log):
    return [json.loads(l) for l in open(log, encoding="utf-8")
            if l.startswith("{")]


def _stderr_text(log):
    return "".join(l for l in open(log, encoding="utf-8")
                   if not l.startswith("{"))


def _metrics(base):
    return json.load(urllib.request.urlopen(base + "/v1/metrics",
                                           timeout=5))


class TestNoEagerGetattrDefault(unittest.TestCase):
    """源码级守护：默认值不能是会在 parse_request 前不存在的属性。"""

    def test_finish_one_source(self):
        for cls in (_Handler, _ProxyHandler):
            with self.subTest(cls=cls.__name__):
                src = inspect.getsource(cls._finish_one)
                self.assertNotIn('"_log_path", self.path', src)
                self.assertNotIn('"_method", self.command', src)
                self.assertIn('or getattr(self, "path", None)', src)
                self.assertIn('or getattr(self, "command", None)', src)


class _DeployMixin:
    DEPLOY_EXTRA = ()

    def test_every_malformed_request_has_a_log_line(self):
        port = _free_port()
        p, base, _, f, log = _start(port, self.DEPLOY_EXTRA)
        try:
            f.flush()
            before = len(_log_lines(log))
            a = _metrics(base)
            for name, data, code, method, path in CASES:
                with self.subTest(case=name):
                    n0 = len(_log_lines(log))
                    out = _raw(port, data)
                    time.sleep(0.05)
                    recs = _log_lines(log)[n0:]
                    self.assertTrue(
                        _status(out).startswith(f"HTTP/1.1 {code}"),
                        f"{name}: {out[:300]!r}")
                    self.assertEqual(len(recs), 1,
                                     f"{name} 应恰好写一行访问日志")
                    r = recs[0]
                    self.assertEqual(r["status"], code)
                    self.assertEqual(r["method"], method)
                    self.assertEqual(r["path"], path)
                    if b"X-Request-Id: " in out[:600]:
                        rid = (out.split(b"X-Request-Id: ")[-1]
                               .split(b"\r\n")[0].decode())
                        self.assertEqual(r["request_id"], rid)
                    self.assertEqual(r["event"], "http_request")
                    self.assertEqual(r["level"], "error" if code >= 500
                                     else "warn")
            c = _metrics(base)
            n = len(_log_lines(log)) - before
            # a/c 的抓取各自已计入自己的快照，故 a→c 之间是
            # 6 个畸形请求 + c 抓取自身
            self.assertEqual(c["requests"] - a["requests"], 7)
            self.assertEqual(c["errors"] - a["errors"], 6)
            self.assertGreaterEqual(n, 8)
            # 抓取 /v1/metrics 的请求自身仍算在途，故允许 1
            self.assertLessEqual(c["in_flight"], 1,
                                 "畸形请求不得泄漏在途计数")
            # 一整批畸形请求之后服务仍完整可用
            self.assertEqual(_status(_raw(
                port, b"GET /live HTTP/1.1\r\n" + H + b"\r\n")),
                "HTTP/1.1 200 OK")
        finally:
            _stop(p, f)
        err = _stderr_text(log)
        self.assertNotIn("Traceback", err, err[-1500:])
        self.assertNotIn("AttributeError", err, err[-1500:])

    def test_malformed_then_normal_generate(self):
        """畸形行不得影响同一服务后续正常生成与延迟样本。"""
        port = _free_port()
        p, base, _, f, log = _start(port, self.DEPLOY_EXTRA)
        try:
            a = _metrics(base)
            self.assertTrue(_status(_raw(port, CASES[0][1])).startswith(
                "HTTP/1.1 400"))
            body = json.dumps({"prompt": "ROMEO:",
                               "max_new_tokens": 2}).encode()
            gen = (b"POST /v1/generate HTTP/1.1\r\n" + H
                   + b"Content-Type: application/json\r\n"
                   + b"Content-Length: " + str(len(body)).encode()
                   + b"\r\n\r\n" + body)
            self.assertEqual(_status(_raw(port, gen)), "HTTP/1.1 200 OK")
            c = _metrics(base)
            self.assertEqual(c["latency_ms"]["count"]
                             - a["latency_ms"]["count"], 1,
                             "畸形请求不得混入延迟样本，正常请求要入账")
        finally:
            _stop(p, f)
        self.assertNotIn("Traceback", _stderr_text(log))


class TestSingleProcess(_DeployMixin, unittest.TestCase):
    DEPLOY_EXTRA = ()


class TestWorkerPool(_DeployMixin, unittest.TestCase):
    DEPLOY_EXTRA = ("--workers", "2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
