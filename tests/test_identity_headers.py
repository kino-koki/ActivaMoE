"""身份/凭证头的重复歧义：Authorization、X-Request-Id、Host、XFF。

修复前实测：
A) `--trust-proxy --rate-limit 2` 下，客户端在**第一个** XFF 头里伪造
   192.0.2.1/2/3，可信代理把真实 10.0.0.1 追加到**第二个** XFF 头时，
   `client_ip()` 用 `headers.get()` 只看到第一个：三次请求全部 200（每换
   一个伪造 IP 就得到新限流桶），结构化访问日志里也全是伪造地址。
   nginx 等代理正是「把值追加到最后一个同名头」，这是真实部署形态。
B) 两个 Authorization 头 (Bearer secret, Bearer wrong)：服务端按第一个
   鉴权通过返回 200；若前端代理取最后一个则拒绝——典型的凭证判定分歧。
   两个 Host 头 / 两个 X-Request-Id 头同理（后者让日志关联对不上）。

现在：
* `client_ip` 按出现顺序合并 XFF 的所有出现值为一条 hop 链，再取右侧
  第 N 跳，任一侧跳非法仍整体回退对端 IP；
* `check_framing` 同时拒绝重复 Host / Authorization / X-Request-Id；
* framing 预检失败时不回显有争议的上游 rid，改用服务端兜底 id。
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

from activamoe.client_ip import client_ip  # noqa: E402
from activamoe.http_body import BodyError, check_framing  # noqa: E402


def _h(raw):
    return parse_headers(io.BytesIO(raw + b"\r\n\r\n"))


class TestClientIpXff(unittest.TestCase):
    def test_duplicate_xff_headers_join_in_order(self):
        h = _h(b"Host: x\r\nX-Forwarded-For: 192.0.2.1\r\n"
               b"X-Forwarded-For: 10.0.0.1")
        self.assertEqual(client_ip(h, "127.0.0.1", True, 1), "10.0.0.1")
        self.assertEqual(client_ip(h, "127.0.0.1", True, 2), "192.0.2.1")
        # 不信任代理时永远用 TCP 对端
        self.assertEqual(client_ip(h, "127.0.0.1", False, 1), "127.0.0.1")

    def test_chain_across_headers_with_hops(self):
        h = _h(b"Host: x\r\nX-Forwarded-For: 1.1.1.1, 2.2.2.2\r\n"
               b"X-Forwarded-For: 10.0.0.1")
        self.assertEqual(client_ip(h, "127.0.0.1", True, 1), "10.0.0.1")
        self.assertEqual(client_ip(h, "127.0.0.1", True, 2), "2.2.2.2")
        self.assertEqual(client_ip(h, "127.0.0.1", True, 3), "1.1.1.1")

    def test_invalid_or_oversized_hops_fall_back(self):
        cases = (
            (b"X-Forwarded-For: 192.0.2.1\r\nX-Forwarded-For: not-an-ip",
             "127.0.0.1"),
            (b"X-Forwarded-For: 192.0.2.1\r\n"
             + b"X-Forwarded-For: " + b"9" * 1100,
             "127.0.0.1"),
        )
        for raw, expect in cases:
            with self.subTest(raw=raw[:50]):
                self.assertEqual(
                    client_ip(_h(b"Host: x\r\n" + raw), "127.0.0.1",
                              True, 1), expect)
        # hops 超出链长
        self.assertEqual(client_ip(_h(b"Host: x\r\n"
                                      b"X-Forwarded-For: 10.0.0.1"),
                                  "127.0.0.1", True, 2), "127.0.0.1")


class TestFramingIdentityHeaders(unittest.TestCase):
    def test_duplicate_identity_headers_rejected(self):
        cases = (
            (b"Host: a\r\nHost: b", "重复的 Host"),
            (b"Host: x\r\nAuthorization: Bearer a\r\n"
             b"Authorization: Bearer b", "重复的 Authorization"),
            (b"Host: x\r\nX-Request-Id: A\r\nX-Request-Id: B",
             "重复的 X-Request-Id"),
        )
        for raw, msg in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(BodyError) as c:
                    check_framing(_h(raw), "HTTP/1.1")
                self.assertIn(msg, str(c.exception))

    def test_single_identity_headers_ok(self):
        self.assertEqual(check_framing(
            _h(b"Host: x\r\nAuthorization: Bearer a\r\n"
               b"X-Request-Id: A\r\nContent-Length: 0"), "HTTP/1.1"), 0)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=(), env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet", *extra]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, env=env)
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


class TestHttpIdentityHeaders(unittest.TestCase):
    def _suite(self, p, base, port):
        try:
            cases = (
                (b"GET /live HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n",
                 b"\xe9\x87\x8d\xe5\xa4\x8d\xe7\x9a\x84 Host"),
                (b"GET /live HTTP/1.1\r\nHost: x\r\n"
                 b"X-Request-Id: A\r\nX-Request-Id: B\r\n\r\n",
                 b"\xe9\x87\x8d\xe5\xa4\x8d\xe7\x9a\x84 X-Request-Id"),
                (b"GET /live HTTP/1.1\r\nHost: x\r\n"
                 b"Authorization: Bearer a\r\n"
                 b"Authorization: Bearer b\r\n\r\n",
                 b"\xe9\x87\x8d\xe5\xa4\x8d\xe7\x9a\x84 Authorization"),
            )
            for payload, expect in cases:
                with self.subTest(payload=payload[:60]):
                    out = _raw(port, payload)
                    self.assertIn(b"400 Bad Request", out)
                    self.assertIn(expect, out)
                    self.assertIn(b"Connection: close", out)
                    self.assertEqual(out.count(b"HTTP/1.1 400"), 1)
            # 重复 rid 的拒绝不应回显有争议的上游 rid
            out = _raw(port, cases[1][0])
            self.assertNotIn(b'"request_id": "A"', out)
            self.assertNotIn(b'"request_id": "B"', out)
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

    def test_duplicate_xff_cannot_mint_rate_limit_keys(self):
        """真实部署形态：伪造第一个 XFF，代理把真实 IP 追加到第二个。"""
        for extra in ((), ("--workers", "2")):
            port = _free_port()
            p, base, _ = _start(
                port, ("--trust-proxy", "--rate-limit", "2") + extra)
            try:
                statuses = []
                for i in range(3):
                    payload = (
                        b"GET /v1/models HTTP/1.1\r\nHost: x\r\n"
                        + b"X-Forwarded-For: 192.0.2.%d\r\n" % (i + 1)
                        + b"X-Forwarded-For: 10.0.0.1\r\n\r\n")
                    out = _raw(port, payload)
                    statuses.append(out.split(b"\r\n")[0])
                self.assertEqual(statuses[0], b"HTTP/1.1 200 OK")
                self.assertEqual(statuses[1], b"HTTP/1.1 200 OK")
                self.assertEqual(statuses[2], b"HTTP/1.1 429 Too Many "
                                 b"Requests",
                                 "伪造 IP 不应各自得到新的限流桶: "
                                 + repr(statuses))
            finally:
                _stop(p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
