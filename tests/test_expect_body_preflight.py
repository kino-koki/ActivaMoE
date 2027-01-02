"""Expect: 100-continue 预检必须覆盖「只靠头就能判定」的全部拒绝条件。

上一轮只把 framing / 排空 / 鉴权放进预检，而 1 MiB 大小上限与
Content-Type 校验仍发生在 read_body_bytes()（即 100 之后）。实测：

* `Expect: 100-continue` + `Content-Length: 99999999` → 先回
  `HTTP/1.1 100 Continue` 再回 `400 请求体过大`；
* `Expect: 100-continue` + `Content-Type: text/plain` → 先回
  `100 Continue` 再回 `415`。

等于服务端说「发吧」然后拒收，客户端可能已经上传大段 body，违反
RFC 7231 §5.1.1 与 CPython 对 handle_expect_100 的约定，且与同一轮已
修好的「重复 CL / 缺 Host / 错误 Bearer 不发 100」口径不一致。
单进程与池两种部署形态均复现。

现在 http_body.check_body_preflight() 是唯一的头级预检入口：
check_framing → 大小上限 → check_media_type，顺序与 read_body_bytes
完全一致（声明超大 CL 仍优先报「请求体过大」）。两个 handler 的
_expect_reject_reason 改用它，并把 UnsupportedMediaType 映射成 415、
BodyError 映射成 400；read_body_bytes 也复用它，行为不变。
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

from activamoe.http_body import (BodyError, UnsupportedMediaType,  # noqa: E402
                                 check_body_preflight)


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
    for _ in range(400):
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


def _head(cl, ct=b"application/json", extra=b""):
    h = (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
         b"Content-Length: " + str(cl).encode() + b"\r\n")
    if ct is not None:
        h += b"Content-Type: " + ct + b"\r\n"
    return h + b"Expect: 100-continue\r\n" + extra + b"\r\n"


class _Headers:
    """最小的 email.message 替身，支持 get / get_all。"""

    def __init__(self, pairs):
        self._pairs = pairs

    def get(self, name, default=None):
        for k, v in self._pairs:
            if k.lower() == name.lower():
                return v
        return default

    def get_all(self, name, failobj=None):
        vs = [v for k, v in self._pairs if k.lower() == name.lower()]
        return vs or failobj


class TestPreflightUnit(unittest.TestCase):
    def test_size_checked_before_media_type(self):
        h = _Headers([("Content-Length", "99999999"),
                      ("Content-Type", "text/plain"), ("Host", "x")])
        with self.assertRaises(BodyError) as c:
            check_body_preflight(h, "HTTP/1.1")
        self.assertIsNot(type(c.exception), UnsupportedMediaType)
        self.assertIn("请求体过大", str(c.exception))

    def test_media_type_rejected_as_415(self):
        h = _Headers([("Content-Length", "2"),
                      ("Content-Type", "text/plain"), ("Host", "x")])
        with self.assertRaises(UnsupportedMediaType):
            check_body_preflight(h, "HTTP/1.1")

    def test_valid_json_body_passes(self):
        h = _Headers([("Content-Length", "2"),
                      ("Content-Type", "application/json; charset=utf-8"),
                      ("Host", "x")])
        self.assertEqual(check_body_preflight(h, "HTTP/1.1"), 2)

    def test_no_body_has_no_content_type_requirement(self):
        h = _Headers([("Content-Length", "0"), ("Host", "x")])
        self.assertEqual(check_body_preflight(h, "HTTP/1.1"), 0)

    def test_framing_still_rejected_first(self):
        h = _Headers([("Content-Length", "5"),
                      ("Content-Length", "9"),
                      ("Content-Type", "text/plain"), ("Host", "x")])
        with self.assertRaises(BodyError) as c:
            check_body_preflight(h, "HTTP/1.1")
        self.assertIn("重复的 Content-Length", str(c.exception))


class TestExpectPreflightHttp(unittest.TestCase):
    CASES = {
        "超大 CL": (_head(99999999), 400, "请求体过大"),
        "错误 CT": (_head(2, b"text/plain"), 415,
                    "application/json"),
        "缺 CT": (_head(2, None), 415, "application/json"),
        "超大 CL + 错误 CT": (_head(99999999, b"text/plain"), 400,
                             "请求体过大"),
        "重复 CL": (_head(2, b"application/json",
                          b"Content-Length: 9\r\n"), 400,
                    "重复的 Content-Length"),
    }

    def _suite(self, p, base, port):
        try:
            for name, (head, code, msg) in self.CASES.items():
                with self.subTest(case=name):
                    a = _metrics(base)
                    # 故意带上 body 与尾随的合法 GET：被拒绝时 body
                    # 不该被消费，更不能留给 keep-alive 当成下一条请求
                    out = _raw(port, head + b"{}" +
                               b"GET /live HTTP/1.1\r\nHost: x\r\n\r\n")
                    status = [l for l in out.split(b"\r\n")
                              if l.startswith(b"HTTP/1.1 ")]
                    self.assertEqual(len(status), 1,
                                     f"{name}: {out[:400]!r}")
                    self.assertIn(str(code).encode(), status[0])
                    self.assertNotIn(b"100 Continue", out,
                                     f"{name}: 不该先承诺接收 body")
                    self.assertIn(b"Connection: close", out[:500])
                    self.assertIn(msg.encode(), out)
                    self.assertIn(f'"code": {code}'.encode(), out)
                    c = _metrics(base)
                    self.assertEqual(c["errors"] - a["errors"], 1,
                                     f"{name}: 拒绝应计入 errors")

            # 合法 Expect 仍发 100 再 200，且不回显内部异常文本
            body = (b'{"prompt":"ROMEO: ","max_new_tokens":2}')
            good = _head(len(body)) + body
            a = _metrics(base)
            out = _raw(port, good)
            status = [l.decode() for l in out.split(b"\r\n")
                      if l.startswith(b"HTTP/1.1 ")]
            self.assertEqual(status,
                             ["HTTP/1.1 100 Continue", "HTTP/1.1 200 OK"],
                             out[:500])
            self.assertIn(b'"text"', out)
            c = _metrics(base)
            self.assertEqual(c["errors"] - a["errors"], 0)
            self.assertEqual(c["requests"] - a["requests"], 2)
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--workers", "2")))

    def test_standard_client_sees_http_error_not_100(self):
        """urllib 应直接拿到 415，而不是先收到 100 再被拒。"""
        port = _free_port()
        p, base, _ = _start(port)
        try:
            r = urllib.request.Request(
                base + "/v1/generate", data=b"{}",
                headers={"Content-Type": "text/plain",
                         "Expect": "100-continue"})
            with self.assertRaises(urllib.error.HTTPError) as c:
                urllib.request.urlopen(r, timeout=10)
            self.assertEqual(c.exception.code, 415)
        finally:
            _stop(p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
