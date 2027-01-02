"""请求体媒体类型契约：声明的 Content-Type 必须与实际解析方式一致。

修复前实测（POST /v1/generate 带合法 JSON body）：
- Content-Type 写成 text/plain / application/x-www-form-urlencoded / 缺失，
  单进程与池都返回 200 并把 body 当 JSON 解析——客户端声明与服务端
  解析不一致，前端按 Content-Type 做的 WAF/过滤可被绕过；
- 池更隐蔽：_worker_call 的默认头是 application/json，master 会把客户端
  的 CT 静默重写后再转发，worker 根本看不到原始声明。

现在有 body 的请求只接受 application/json（大小写不敏感、允许
; charset=... 参数），缺失/不符回 415 + Connection: close；重复
Content-Type 头按既有身份头歧义口径回 400；无 body 的 GET/HEAD/OPTIONS
不受约束。声明超大 CL 依旧优先报「请求体过大」，不破坏既有错误契约。
"""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
from http.client import parse_headers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.http_body import (BodyError, UnsupportedMediaType,  # noqa: E402
                                 check_framing, check_media_type,
                                 read_body_bytes)


class _Sock:
    def __init__(self):
        self.timeout = None

    def gettimeout(self):
        return self.timeout

    def settimeout(self, v):
        self.timeout = v


def _h(raw):
    return parse_headers(io.BytesIO(raw + b"\r\n\r\n"))


class TestCheckMediaType(unittest.TestCase):
    def test_json_variants(self):
        for ct in ("application/json", "APPLICATION/JSON",
                   "application/json; charset=utf-8",
                   "application/json ;charset=UTF-8"):
            with self.subTest(ct=ct):
                check_media_type(_h(b"Host: x\r\nContent-Type: "
                                    + ct.encode()), 10)

    def test_missing_or_wrong(self):
        for raw in (b"Host: x", b"Host: x\r\nContent-Type: text/plain",
                    b"Host: x\r\nContent-Type: "
                    b"application/x-www-form-urlencoded",
                    b"Host: x\r\nContent-Type: application/jsonp"):
            with self.subTest(raw=raw):
                with self.assertRaises(UnsupportedMediaType):
                    check_media_type(_h(raw), 10)

    def test_no_body_is_unconstrained(self):
        check_media_type(_h(b"Host: x"), 0)
        check_media_type(_h(b"Host: x\r\nContent-Type: text/plain"), 0)

    def test_duplicate_content_type(self):
        with self.assertRaises(BodyError) as c:
            check_media_type(_h(b"Host: x\r\n"
                                b"Content-Type: application/json\r\n"
                                b"Content-Type: text/plain"), 10)
        self.assertIn("重复", str(c.exception))
        with self.assertRaises(BodyError):
            check_framing(_h(b"Host: x\r\n"
                             b"Content-Type: application/json\r\n"
                             b"Content-Type: text/plain"), "HTTP/1.1")

    def test_read_body_bytes_order(self):
        h = _h(b"Host: x\r\nContent-Length: 3")
        with self.assertRaises(UnsupportedMediaType):
            read_body_bytes(h, io.BytesIO(b"abc"), _Sock())
        good = _h(b"Host: x\r\nContent-Type: application/json\r\n"
                  b"Content-Length: 3")
        self.assertEqual(read_body_bytes(good, io.BytesIO(b"abc"),
                                         _Sock()), b"abc")
        # 超大 CL 优先报「请求体过大」，不先变成 415
        huge = _h(b"Host: x\r\nContent-Length: 1048577")
        with self.assertRaises(BodyError) as c:
            read_body_bytes(huge, io.BytesIO(b""), _Sock())
        self.assertIn("请求体过大", str(c.exception))
        self.assertNotIsInstance(c.exception, UnsupportedMediaType)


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


def _raw(port, data, timeout=5):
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


def _metrics(base):
    return json.load(urllib.request.urlopen(base + "/v1/metrics",
                                           timeout=5))


BODY = b'{"prompt":"ROMEO: ","max_new_tokens":2}'


def _post(port, path, ct=None, body=BODY, extra=b""):
    d = (b"POST " + path.encode() + b" HTTP/1.1\r\nHost: x\r\n"
         + b"Content-Length: " + str(len(body)).encode() + b"\r\n")
    if ct is not None:
        d += b"Content-Type: " + ct + b"\r\n"
    return _raw(port, d + extra + b"\r\n" + body)


class TestContentTypeHttp(unittest.TestCase):
    def _suite(self, p, base, port):
        try:
            for name, ct in (("缺失", None), ("text/plain", b"text/plain"),
                             ("表单", b"application/x-www-form-urlencoded"),
                             ("近似", b"application/jsonp")):
                with self.subTest(case=name):
                    a = _metrics(base)
                    out = _post(port, "/v1/generate", ct)
                    self.assertIn(b"415 Unsupported Media Type", out)
                    self.assertIn("需要 Content-Type".encode(), out)
                    self.assertIn(b"Connection: close", out)
                    self.assertEqual(out.count(b"HTTP/1.1 415"), 1)
                    self.assertEqual(out.count(b"HTTP/1.1 "), 1,
                                     "残留 body 不应被解析成第二条请求")
                    c = _metrics(base)
                    self.assertEqual(c["errors"] - a["errors"], 1,
                                     "415 应计入错误率")
                    self.assertGreater(c["requests"], a["requests"])

            # 合规 CT（含大小写 / charset 参数）仍完全可用
            for ct in (b"application/json",
                       b"APPLICATION/JSON; charset=utf-8"):
                with self.subTest(ct=ct):
                    out = _post(port, "/v1/generate", ct)
                    self.assertIn(b"200 OK", out)
                    self.assertIn(b'"text"', out)

            # 会话创建同样走 _body，必须守同一套契约
            out = _post(port, "/v1/sessions", None, b"{}")
            self.assertIn(b"415 Unsupported Media Type", out)

            # 重复 Content-Type 头属于歧义，走 400 而非 415
            d = (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                 b"Content-Type: application/json\r\n"
                 b"Content-Type: text/plain\r\nContent-Length: "
                 + str(len(BODY)).encode() + b"\r\n\r\n" + BODY)
            out = _raw(port, d)
            self.assertIn(b"400 Bad Request", out)
            self.assertIn("重复的 Content-Type".encode(), out)

            # 无 body 的 GET/HEAD/OPTIONS 不受约束
            self.assertIn(b"200 OK", _raw(
                port, b"GET /live HTTP/1.1\r\nHost: x\r\n\r\n"))
            self.assertIn(b"204 No Content", _raw(
                port, b"OPTIONS /anything HTTP/1.1\r\nHost: x\r\n\r\n"))
            self.assertEqual(urllib.request.urlopen(
                base + "/live", timeout=5).status, 200)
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
