"""Expect: 100-continue 预检 + /v1/health 两种部署形态的契约一致性。

A) RFC 7231 5.1.1：服务端若打算拒绝请求，不应发 100 Continue。
标准库 handle_expect_100() 默认无条件发 100。实测 `Expect: 100-continue`
叠加重复 Content-Length 时，客户端先收到 100 再收到 400——等于先承诺
接收 body 又反悔，客户端会据此开始上传（可能很大的）请求体。CPython
文档明确允许覆盖：「send an error response and return False」。

现在两个 handler 在发 100 前跑一遍不重复计数的预检（framing / 排空 /
鉴权），失败则统一 JSON 错误 + Connection: close 且不发 100；通过的
100 Continue 也带 X-Request-Id。限流/并发上限仍由 _gate 处理，避免一次
请求消耗两次额度。

B) /v1/health：池模式此前完全没有 sessions 字段（单进程有），运维在
--workers 下看不到活跃会话数/容量/TTL；也没有 mode 字段可判断形态。
现在池从并发探活的 worker_health[] 聚合 active/limit/ttl_s，单进程
显式报 mode=single-process，features 里 sticky-session 是真实部署能力
差异，保留。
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


def _health(base):
    return json.load(urllib.request.urlopen(base + "/v1/health",
                                           timeout=5))


def _metrics(base):
    return json.load(urllib.request.urlopen(base + "/v1/metrics",
                                           timeout=5))


def _post(base, obj):
    r = urllib.request.Request(
        base + "/v1/sessions", data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=5) as x:
        return json.load(x)


DUP_CL = (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
          b"Content-Length: 5\r\nContent-Length: 9\r\n"
          b"Expect: 100-continue\r\n\r\n{\"a\":1}")
NO_HOST = (b"POST /v1/generate HTTP/1.1\r\nContent-Length: 5\r\n"
           b"Expect: 100-continue\r\n\r\n{\"a\":1}")
GOOD_BODY = json.dumps(
    {"prompt": "ROMEO: ", "max_new_tokens": 2}).encode()
GOOD = (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
        b"Content-Type: application/json\r\nContent-Length: "
        + str(len(GOOD_BODY)).encode()
        + b"\r\nExpect: 100-continue\r\n\r\n" + GOOD_BODY)


class TestExpectPrecheck(unittest.TestCase):
    def _suite(self, p, base, port):
        try:
            for name, payload, code in (
                    ("双CL", DUP_CL, b"400"),
                    ("缺Host", NO_HOST, b"400")):
                with self.subTest(case=name):
                    a = _metrics(base)
                    out = _raw(port, payload)
                    self.assertEqual(out.count(b"HTTP/1.1 100"), 0,
                                     "要拒绝的请求不该先发 100 Continue")
                    self.assertIn(b"HTTP/1.1 " + code, out)
                    self.assertIn(b"Connection: close", out)
                    self.assertEqual(out.count(b"HTTP/1.1 " + code), 1)
                    b = _metrics(base)
                    # 前后各一次 /v1/metrics 抓取自身就是一个 HTTP
                    # 请求：a 已含前一次抓取，b 含后一次抓取，故 +2。
                    self.assertEqual(b["requests"], a["requests"] + 2,
                                     "拒绝也应计入 requests 分母（含抓取）")
                    self.assertEqual(b["errors"], a["errors"] + 1)

            # 通过预检：一个 100（带 rid）+ 一个 200，requests 只 +1
            a = _metrics(base)
            out = _raw(port, GOOD)
            self.assertEqual(out.count(b"HTTP/1.1 100"), 1)
            self.assertIn(b"X-Request-Id", out[:200])
            self.assertEqual(out.count(b"HTTP/1.1 200"), 1)
            b = _metrics(base)
            self.assertEqual(b["requests"], a["requests"] + 2,
                             "预检不得让一次请求消耗两次计数（+1 业务 +1 抓取）")
            self.assertEqual(b["errors"], a["errors"])
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port))

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--workers", "2")))

    def test_auth_rejection_does_not_send_100(self):
        port = _free_port()
        p, base, _ = _start(port, env_extra={"ACTIVAMOE_API_KEY": "secret"})
        try:
            out = _raw(port, (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                              b"Content-Length: 5\r\n"
                              b"Expect: 100-continue\r\n\r\n{\"a\":1}"))
            self.assertEqual(out.count(b"HTTP/1.1 100"), 0)
            self.assertEqual(out.count(b"HTTP/1.1 401"), 1)
            # 必须带合规 Content-Type：现在预检也覆盖 body 限制，
            # 一个注定 415 的请求即使鉴权通过也不该收到 100。
            authed = (b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                      b"Content-Length: 5\r\nExpect: 100-continue\r\n"
                      b"Content-Type: application/json\r\n"
                      b"Authorization: Bearer secret\r\n\r\n{\"a\":1}")
            out = _raw(port, authed)
            self.assertEqual(out.count(b"HTTP/1.1 100"), 1)
            self.assertEqual(out.count(b"HTTP/1.1 401"), 0)
            # 该用例的 CL 故意短于 body，最终 400 是 JSON 解析失败；
            # 这里只关心「鉴权通过 → 允许继续」，不约束业务状态。
            self.assertGreaterEqual(out.count(b"HTTP/1.1 "), 2)
            # 鉴权通过但媒体类型非法：不发 100，直接 415
            wrong_ct = authed.replace(b"application/json",
                                      b"text/plain")
            out = _raw(port, wrong_ct)
            self.assertEqual(out.count(b"HTTP/1.1 100"), 0)
            self.assertEqual(out.count(b"HTTP/1.1 415"), 1)
        finally:
            _stop(p)


class TestHealthContract(unittest.TestCase):
    def _suite(self, p, base, port, expected_mode):
        try:
            h = _health(base)
            self.assertEqual(h["mode"], expected_mode)
            self.assertEqual(h["version"], "0.1a0")
            self.assertEqual(h["license"], "LicenseRef-MITNC-1.0")
            for key in ("active", "limit", "ttl_s"):
                self.assertIn(key, h["sessions"], key)
            self.assertEqual(h["sessions"]["limit"], 64)
            self.assertEqual(h["sessions"]["ttl_s"], 600.0)
            self.assertIn("features", h)
            self.assertIn("stream", h["features"])

            before = h["sessions"]["active"]
            for _ in range(3):
                _post(base, {})
            h2 = _health(base)
            self.assertEqual(h2["sessions"]["active"], before + 3,
                             "sessions.active 应随会话创建增长")
            if expected_mode == "worker-pool":
                distributed = sum(
                    int(w.get("sessions", {}).get("active", 0))
                    for w in h2["worker_health"])
                self.assertEqual(h2["sessions"]["active"], distributed,
                                 "池 sessions 必须等于各 worker 之和")
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._suite(*_start(port), expected_mode="single-process")

    def test_pool(self):
        port = _free_port()
        self._suite(*_start(port, ("--workers", "2")),
                    expected_mode="worker-pool")


if __name__ == "__main__":
    unittest.main(verbosity=2)
