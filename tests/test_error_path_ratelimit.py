"""标准库错误路径（send_error / parse_request 早退）不得绕过限流。

实测（--rate-limit 2，单进程与 --workers 池均复现）：连发 5 个
``PUT`` 得到 5 个 501；畸形请求行得到 5 个 400；70KB 超长头得到 5 个
431；两词请求行（HTTP/0.9）得到 5 个 505；重复 Content-Length 得到 5 个
400 —— **一次 429 都没有**。这些响应走 BaseHTTPRequestHandler 的
``send_error()``，或在 ``parse_request()`` 里 ``_err`` 后 ``return False``
（标准库随后直接 return，不会再调 send_error），完全不经过任何 do_*
方法，因此前面几轮建立的「限流唯一口径」被整类错误请求绕过：恶意
客户端可以无限打未知方法、畸形请求行或超长头，服务只能靠线程与
CPU 硬扛。

现在 ``ratelimit.check_error_path()`` 是这类路径的唯一兜底入口：
用与业务路径相同的 ``client_ip()`` 口径解析 IP（含 --trust-proxy 的
XFF 链），走同一个 ``SlidingWindowLimiter`` 实例，超限时返回
(429, message, retry_after)，与 ``_PoolState.gate`` 三元组同形。
两个 handler 的 ``send_error`` 与新增的 ``_early_error``（两个
parse_request 早退分支）都接它；429 带 ``Retry-After``、
``Connection: close``、``X-Request-Id``、JSON 错误体，且只有一条
状态行。limit<=0 表示不限流，由 limiter.check 自己决定，不重复语义。
这里不豁免探活路径：无法可靠解析路径的畸形请求不该免费。
"""
from __future__ import annotations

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

from activamoe.ratelimit import (SlidingWindowLimiter,  # noqa: E402
                                 check_error_path)

HOST = b"Host: x\r\n"

CASES = {
    "PUT 未知方法": b"PUT /v1/generate HTTP/1.1\r\n" + HOST + b"\r\n",
    "畸形请求行": b"GARBAGE\r\n" + HOST + b"\r\n",
    "超长头 431": (b"GET /live HTTP/1.1\r\n" + HOST
                + b"X-Big: " + b"a" * 70000 + b"\r\n\r\n"),
    "HTTP/0.9 505": b"GET /live\r\n\r\n",
    "重复 CL 400": (b"POST /v1/generate HTTP/1.1\r\n" + HOST
                  + b"Content-Length: 5\r\nContent-Length: 9\r\n\r\n"),
}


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


def _status(out):
    return [x.decode() for x in out.split(b"\r\n")
            if x.startswith(b"HTTP/1.1 ")]


def _metrics(base):
    return json.load(urllib.request.urlopen(base + "/v1/metrics",
                                           timeout=5))


class TestCheckErrorPathUnit(unittest.TestCase):
    def test_no_limiter_or_unlimited(self):
        self.assertIsNone(check_error_path(None, None, "127.0.0.1"))
        lim = SlidingWindowLimiter(0)
        for _ in range(5):
            self.assertIsNone(check_error_path(lim, None, "127.0.0.1"))

    def test_draining_is_503(self):
        lim = SlidingWindowLimiter(5)
        self.assertEqual(
            check_error_path(lim, None, "127.0.0.1", draining=True),
            (503, "服务正在排空，请稍后重试", None))

    def test_limit_is_enforced_and_reports_retry_after(self):
        lim = SlidingWindowLimiter(2)
        self.assertIsNone(check_error_path(lim, None, "127.0.0.1"))
        self.assertIsNone(check_error_path(lim, None, "127.0.0.1"))
        g = check_error_path(lim, None, "127.0.0.1")
        self.assertEqual(g[0], 429)
        self.assertTrue(g[2].isdigit() and int(g[2]) >= 1)


class _ErrorPathMixin:
    """每个子类用不同的部署参数起服务。"""

    DEPLOY_EXTRA = ()

    def _run_cases(self, rate_limit="2"):
        for name, data in CASES.items():
            with self.subTest(case=name):
                port = _free_port()
                p, base, _ = _start(port, ("--rate-limit", rate_limit,
                                           *self.DEPLOY_EXTRA))
                try:
                    seq = []
                    for _ in range(3):
                        out = _raw(port, data)
                        seq.append(_status(out))
                        last = out
                    self.assertEqual(
                        [s[0] for s in seq[:2]],
                        [seq[0][0], seq[0][0]],
                        f"{name}: 前两次应是同一个原生错误码 {seq}")
                    self.assertEqual(seq[2],
                                     ["HTTP/1.1 429 Too Many Requests"],
                                     f"{name}: 第 3 次必须被限流")
                    self.assertIn(b"Retry-After:", last)
                    self.assertIn(b"Connection: close", last[:500])
                    self.assertIn(b'"code": 429', last)
                    self.assertIn(b"X-Request-Id:", last[:500])
                    self.assertNotIn(b"Unsupported method", last)
                    self.assertEqual(len(_status(last)), 1)
                finally:
                    _stop(p)

    def test_error_paths_are_rate_limited(self):
        self._run_cases()

    def test_unlimited_keeps_native_status(self):
        """rate-limit 0 时兜底不得误挡任何错误路径。"""
        port = _free_port()
        p, _, _ = _start(port, ("--rate-limit", "0",
                                *self.DEPLOY_EXTRA))
        try:
            for name, data in CASES.items():
                with self.subTest(case=name):
                    for _ in range(3):
                        out = _raw(port, data)
                        self.assertNotIn("429", _status(out)[0],
                                         f"{name}: 不限流时不得出现 429")
        finally:
            _stop(p)

    def test_counter_semantics(self):
        """错误路径的 requests / errors 不重复计数。"""
        port = _free_port()
        p, base, _ = _start(port, ("--rate-limit", "20",
                                   *self.DEPLOY_EXTRA))
        try:
            a = _metrics(base)
            for _ in range(3):
                out = _raw(port, CASES["PUT 未知方法"])
                self.assertEqual(_status(out),
                                 ["HTTP/1.1 501 Not Implemented"])
            c = _metrics(base)
            # 3 个错误请求 + 1 次 /v1/metrics 抓取自身
            self.assertEqual(c["requests"] - a["requests"], 4)
            self.assertEqual(c["errors"] - a["errors"], 3)
        finally:
            _stop(p)


class TestSingleProcess(_ErrorPathMixin, unittest.TestCase):
    DEPLOY_EXTRA = ()


class TestWorkerPool(_ErrorPathMixin, unittest.TestCase):
    DEPLOY_EXTRA = ("--workers", "2")


class TestProxyClientIp(unittest.TestCase):
    """兜底必须与业务路径共用同一个 XFF 解析口径。"""

    def _suite(self, extra):
        port = _free_port()
        p, _, _ = _start(port, ("--rate-limit", "2", "--trust-proxy",
                                "--trusted-proxy-hops", "1", *extra))
        try:
            seq = []
            for i in range(3):
                d = (b"PUT /v1/generate HTTP/1.1\r\n" + HOST
                     + b"X-Forwarded-For: 192.0.2." + str(i + 1).encode()
                     + b"\r\n\r\n")
                seq.append(_status(_raw(port, d))[0])
            self.assertEqual(seq,
                             ["HTTP/1.1 501 Not Implemented"] * 3,
                             "不同客户端 IP 不该互相消耗额度")
            seq = []
            for _ in range(3):
                d = (b"PUT /v1/generate HTTP/1.1\r\n" + HOST
                     + b"X-Forwarded-For: 198.51.100.7\r\n\r\n")
                seq.append(_status(_raw(port, d))[0])
            self.assertEqual(
                seq,
                ["HTTP/1.1 501 Not Implemented",
                 "HTTP/1.1 501 Not Implemented",
                 "HTTP/1.1 429 Too Many Requests"])
        finally:
            _stop(p)

    def test_single_process(self):
        self._suite(())

    def test_pool(self):
        self._suite(("--workers", "2"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
