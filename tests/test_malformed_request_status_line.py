"""解析失败 / HTTP/0.9 请求必须回完整 HTTP/1.1 响应并断连。

实测的两个真实缺陷（单进程与池都存在）：

1) 标准库 BaseHTTPRequestHandler.parse_request() 把失败时的
   request_version 留成 default_request_version = "HTTP/0.9"，
   send_response_only() 对此不发状态行。实测畸形请求行
   `BADREQUESTLINE\\r\\n\\r\\n` 只回一段裸 JSON body，urllib 直接
   BadStatusLine、任何标准 HTTP 客户端都解析不了。
2) parse_request 在请求行版本解析成功后立刻把 close_connection 置
   False，而 parse_headers 抛 LineTooLong(431) 发生在其后：70KB 未读
   头数据被 keep-alive 循环当成下一条请求，实测产生第二条无状态行的
   400 响应直接拼在第一个 body 后面（响应边界混淆）。
   同理 PUT 501 / OPTIONS 204 带未消费 body 也依赖断连。
3) 两词请求行 `GET /live\\r\\n\\r\\n` 被标准库当 HTTP/0.9 放行到
   do_GET，同样不发状态行，/live 回裸 JSON。

现在两个 handler 的 send_error 强制 request_version=protocol_version
与 close_connection=True；parse_request 成功后对 HTTP/0.9 明确回 505
+ Connection: close。HTTP/1.0 客户端保持原有 200 兼容。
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


def _metrics(base):
    return json.load(urllib.request.urlopen(base + "/v1/metrics",
                                           timeout=5))


GOOD = b"GET /live HTTP/1.1\r\nHost: x\r\n\r\n"

BAD_CASES = {
    "畸形请求行": (b"BADREQUESTLINE\r\n\r\n", b"400 Bad Request"),
    "414 超长URL": (b"GET /v1/generate?" + b"a" * 70000
                    + b" HTTP/1.1\r\nHost: x\r\n\r\n",
                    b"414 Request-URI Too Long"),
    "431 超长头": (b"GET /live HTTP/1.1\r\nHost: x\r\nX-Big: "
                   + b"b" * 70000 + b"\r\n\r\n",
                   b"431 Request Header Fields Too Large"),
    "501 PUT带body": (b"PUT /v1/generate HTTP/1.1\r\nHost: x\r\n"
                     b"Content-Type: application/json\r\n"
                     b"Content-Length: 7\r\n\r\n{\"a\":1}",
                     b"501 Not Implemented"),
    "HTTP/0.9 GET": (b"GET /live\r\n\r\n",
                     b"505 HTTP Version Not Supported"),
}


class TestMalformedRequestResponses(unittest.TestCase):
    def _suite(self, p, base, port):
        try:
            for name, (payload, expect) in BAD_CASES.items():
                with self.subTest(case=name):
                    a = _metrics(base)
                    # 尾随一个合法请求：断连生效时它不该被解析
                    out = _raw(port, payload + GOOD)
                    status_lines = [l for l in out.split(b"\r\n")
                                    if l.startswith(b"HTTP/1.1 ")]
                    self.assertEqual(len(status_lines), 1,
                                     f"{name}: 状态行数不对 "
                                     + repr(status_lines))
                    self.assertIn(expect, status_lines[0],
                                  f"{name}: {out[:300]!r}")
                    self.assertIn(b"Connection: close", out[:500],
                                  f"{name}: 必须断连")
                    self.assertIn(b'"code":', out,
                                  f"{name}: 应是统一 JSON 错误契约")
                    c = _metrics(base)
                    self.assertEqual(c["errors"] - a["errors"], 1,
                                     f"{name}: 应计入 errors")
                    self.assertGreater(c["requests"], a["requests"])

            # HTTP/1.0 兼容不变（状态行 + 200），HTTP/1.1 正常
            o = _raw(port, b"GET /live HTTP/1.0\r\nHost: x\r\n\r\n")
            self.assertIn(b"HTTP/1.1 200 OK", o)
            o = _raw(port, GOOD)
            self.assertIn(b"HTTP/1.1 200 OK", o)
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

    def test_standard_client_sees_http_error(self):
        """urllib 应抛 HTTPError 而不是 BadStatusLine（裸 JSON 症状）。"""
        port = _free_port()
        p, base, _ = _start(port)
        try:
            s = socket.create_connection(("127.0.0.1", port))
            s.settimeout(5)
            # 手写请求，避免 urllib 替我们规范化请求行
            s.sendall(b"GET /v1/generate HTTP/1.1\r\nHost: x\r\n\r\n")
            self.assertIn(b"HTTP/1.1 ", s.recv(4096)[:100])
            s.close()

            r = urllib.request.Request(
                base + "/v1/generate",
                data=b'{"prompt":"x","max_new_tokens":0}',
                headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as c:
                urllib.request.urlopen(r, timeout=10)
            self.assertEqual(c.exception.code, 400)
        finally:
            _stop(p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
