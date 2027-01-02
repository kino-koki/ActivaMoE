"""请求定界头歧义：CL/CL、TE/TE、CL+TE、HTTP/1.1 缺 Host。

修复前实测（原生 socket 打单进程 / --workers 池）：
- `Content-Length: 5` + `Content-Length: 9`：email.message.get() 只取
  第一个；前端代理若取最后一个就是经典 CL/CL 走私。反过来 (9,5)
  会让服务端按 9 读、客户端只发 5 字节，线程白等 30 秒无响应。
- `Transfer-Encoding: identity` + `Transfer-Encoding: chunked`：get()
  只看到 identity，chunked 被完全忽略，退化成「chunked 请求体被
  静默丢弃、返回 200 用默认参数生成」。
- HTTP/1.1 不带 Host：标准库 BaseHTTPRequestHandler 不校验，返回 200。

现在两个 handler 在 parse_request 成功后统一过 check_framing，
任何歧义明确 400 + Connection: close，且不会留下 body 给下一次解析。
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

from activamoe.http_body import (BodyError, check_framing,  # noqa: E402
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


class TestCheckFraming(unittest.TestCase):
    def test_normal_headers(self):
        h = _h(b"Host: x\r\nContent-Length: 5")
        self.assertEqual(check_framing(h, "HTTP/1.1"), 5)
        self.assertEqual(check_framing(_h(b"Host: x"), "HTTP/1.1"), 0)
        self.assertEqual(check_framing(
            _h(b"Host: x\r\nTransfer-Encoding: identity"), "HTTP/1.1"), 0)

    def test_duplicate_content_length(self):
        with self.assertRaises(BodyError) as c:
            check_framing(_h(b"Host: x\r\nContent-Length: 5\r\n"
                             b"Content-Length: 9"), "HTTP/1.1")
        self.assertIn("重复", str(c.exception))
        # RFC 7230 允许合并完全相同的重复值，按单值处理
        self.assertEqual(check_framing(
            _h(b"Host: x\r\nContent-Length: 5\r\nContent-Length: 5"),
            "HTTP/1.1"), 5)
        with self.assertRaises(BodyError):
            check_framing(_h(b"Host: x\r\nContent-Length: 5, 9"),
                          "HTTP/1.1")

    def test_identity_te_with_cl_is_allowed(self):
        """identity = 无传输编码，与 CL 并存不产生定界歧义（历史契约）。"""
        h = _h(b"Host: x\r\nTransfer-Encoding: identity\r\n"
               b"Content-Type: application/json\r\n"
               b"Content-Length: 3")
        self.assertEqual(check_framing(h, "HTTP/1.1"), 3)
        self.assertEqual(read_body_bytes(h, io.BytesIO(b"abc"),
                                         _Sock()), b"abc")

    def test_duplicate_transfer_encoding(self):
        with self.assertRaises(BodyError) as c:
            check_framing(_h(b"Host: x\r\nTransfer-Encoding: identity\r\n"
                             b"Transfer-Encoding: chunked"), "HTTP/1.1")
        self.assertIn("重复", str(c.exception))

    def test_cl_te_and_chunked(self):
        with self.assertRaises(BodyError) as c:
            check_framing(_h(b"Host: x\r\nContent-Length: 2\r\n"
                             b"Transfer-Encoding: chunked"), "HTTP/1.1")
        self.assertIn("不能同时存在", str(c.exception))
        with self.assertRaises(BodyError):
            check_framing(_h(b"Host: x\r\nTransfer-Encoding: chunked"),
                          "HTTP/1.1")

    def test_host_required_only_for_http11(self):
        with self.assertRaises(BodyError) as c:
            check_framing(_h(b"Content-Length: 0"), "HTTP/1.1")
        self.assertIn("Host", str(c.exception))
        self.assertEqual(check_framing(_h(b"Content-Length: 0"),
                                      "HTTP/1.0"), 0)
        # read_body_bytes 没有 request_version，不应擅自做 Host 判断
        self.assertEqual(check_framing(_h(b"Content-Length: 0")), 0)

    def test_read_body_uses_normalized_length(self):
        h = _h(b"Host: x\r\nContent-Type: application/json\r\n"
               b"Content-Length: 3\r\nContent-Length: 3")
        self.assertEqual(read_body_bytes(h, io.BytesIO(b"abc"),
                                         _Sock()), b"abc")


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


BAD_CASES = {
    "双CL(5,9)": (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                  b"Content-Length: 5\r\nContent-Length: 9\r\n\r\n"
                  + b'{"a":1}', "重复"),
    "双CL(9,5)": (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                  b"Content-Length: 9\r\nContent-Length: 5\r\n\r\n"
                  + b'{"a":1}', "重复"),
    "双TE": (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
             b"Transfer-Encoding: identity\r\n"
             b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n", "重复"),
    "CL+TE": (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
              b"Content-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n"
              b"0\r\n\r\n", "不能同时存在"),
    "缺Host": (b"GET /live HTTP/1.1\r\n\r\n", "Host"),
    "单个chunked": (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
                    "Transfer-Encoding"),
}


class TestHeaderFramingHttp(unittest.TestCase):
    def _suite(self, p, base, port):
        try:
            for name, (payload, expect) in BAD_CASES.items():
                with self.subTest(case=name):
                    out = _raw(port, payload)
                    self.assertIn(b"400 Bad Request", out,
                                  f"{name}: {out[:300]!r}")
                    self.assertIn(expect.encode(), out,
                                  f"{name}: 错误原因不对 {out[:400]!r}")
                    self.assertIn(b"Connection: close", out,
                                  f"{name}: 必须断连")
                    # 只应有一条真正的状态行（错误体文本里可能含
                    # "HTTP/1.1 请求..." 字样，故按前缀+状态行计数）
                    self.assertEqual(out.count(b"HTTP/1.1 400"), 1,
                                     f"{name}: 残留 body 被解析成第二条请求")
            # 重复但取值一致的 CL：RFC 7230 允许合并，正常处理
            body = json.dumps({"prompt": "ROMEO: ",
                               "max_new_tokens": 2}).encode()
            dup = (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                   b"Content-Type: application/json\r\nContent-Length: "
                   + str(len(body)).encode() + b"\r\nContent-Length: "
                   + str(len(body)).encode() + b"\r\n\r\n" + body)
            self.assertIn(b"200 OK", _raw(port, dup))
            # 服务仍健康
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
