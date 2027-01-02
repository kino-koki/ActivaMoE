"""反代后客户端身份：限流与访问日志必须按真实 IP，且不能被伪造头绕过。

修复前的真实故障（实测 --rate-limit 2）：
生产部署都在 nginx / ingress 后面，TCP 对端恒为网关 IP。三个不同
X-Forwarded-For 的客户端各发 2 次请求，结果共享同一个桶：
第一个 [200,200]，第二个 [429,429]，第三个 [429,429]；访问日志里
也全是同一个网关 IP，无法排障。

但直接信任 XFF 更危险：客户端随便换个头就得到新桶，限流失效。
现在默认只用 TCP 对端；显式 --trust-proxy 才解析，且只取从右往左
第 N 跳（默认 1），任一项非法/超长/过多跳就整体回退到对端地址。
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

from activamoe.client_ip import client_ip  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=()):
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet",
           "--rate-limit", "2", "--log-json", *extra]
    log = f"/tmp/activamoe_proxy_{port}.log"
    f = open(log, "w")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=f)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if urllib.request.urlopen(base + "/live", timeout=1).status == 200:
                return p, base, log, f
        except Exception:
            pass
        if p.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError("服务未能启动")


def _gen(base, xff=None):
    h = {"Content-Type": "application/json"}
    if xff is not None:
        h["X-Forwarded-For"] = xff
    r = urllib.request.Request(
        base + "/v1/generate",
        data=b'{"prompt":"ROMEO: ","max_new_tokens":2}', headers=h)
    try:
        with urllib.request.urlopen(r, timeout=10) as x:
            return x.status
    except urllib.error.HTTPError as e:
        return e.code


def _stop(p, f=None):
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill()
    if f is not None:
        f.close()


class TestClientIpResolver(unittest.TestCase):
    def test_default_ignores_xff(self):
        self.assertEqual(
            client_ip({"X-Forwarded-For": "203.0.113.9"},
                      "10.0.0.1"), "10.0.0.1")
        self.assertEqual(
            client_ip({"X-Forwarded-For": "203.0.113.9"},
                      "10.0.0.1", trust_proxy=False, trusted_hops=2),
            "10.0.0.1")

    def test_trusts_only_rightmost_hop(self):
        h = {"X-Forwarded-For": "198.51.100.7, 203.0.113.9"}
        self.assertEqual(client_ip(h, "10.0.0.1", True, 1),
                         "203.0.113.9")
        self.assertEqual(client_ip(h, "10.0.0.1", True, 2),
                         "198.51.100.7")
        # hop 越界回退，不越到左边伪造项
        self.assertEqual(client_ip(h, "10.0.0.1", True, 3),
                         "10.0.0.1")

    def test_ipv6_and_normalization(self):
        h = {"X-Forwarded-For": "2001:db8::1"}
        self.assertEqual(client_ip(h, "127.0.0.1", True), "2001:db8::1")
        h2 = {"X-Forwarded-For": "  203.0.113.4  "}
        self.assertEqual(client_ip(h2, "127.0.0.1", True),
                         "203.0.113.4")

    def test_invalid_falls_back_to_peer(self):
        bad = ["203.0.113.1:8080", "not-an-ip", "999.1.1.1",
               "", "   ", "203.0.113.1, not-an-ip",
               "203.0.113.1" * 200, ",".join(
                   f"203.0.113.{i}" for i in range(40))]
        for v in bad:
            with self.subTest(v=v[:50]):
                self.assertEqual(
                    client_ip({"X-Forwarded-For": v}, "10.0.0.1", True),
                    "10.0.0.1")
        # 右侧非法而左侧合法：不能「跳过坏的取好的」
        self.assertEqual(client_ip(
            {"X-Forwarded-For": "198.51.100.7, bad"},
            "10.0.0.1", True, 2), "10.0.0.1")

    def test_no_headers(self):
        self.assertEqual(client_ip(None, "10.0.0.1", True), "10.0.0.1")
        self.assertEqual(client_ip({}, "10.0.0.1", True), "10.0.0.1")


class TestSingleProcessProxy(unittest.TestCase):
    def test_default_xff_cannot_bypass_limit(self):
        port = _free_port()
        p, base, log, f = _start(port)
        try:
            self.assertEqual(_gen(base, "203.0.113.1"), 200)
            self.assertEqual(_gen(base, "203.0.113.1"), 200)
            # 未开 trust-proxy：换 XFF 不能得到新桶
            self.assertEqual(_gen(base, "203.0.113.2"), 429)
            self.assertEqual(_gen(base, "203.0.113.3"), 429)
        finally:
            _stop(p, f)

    def test_trust_proxy_separates_clients_and_logs_ip(self):
        port = _free_port()
        p, base, log, f = _start(port, ("--trust-proxy",))
        try:
            for ip in ("203.0.113.1", "203.0.113.2", "203.0.113.3"):
                with self.subTest(ip=ip):
                    self.assertEqual(_gen(base, ip), 200)
                    self.assertEqual(_gen(base, ip), 200)
            # 同一 IP 第三次才超限
            self.assertEqual(_gen(base, "203.0.113.1"), 429)
            f.flush()
            with open(log) as fh:
                lines = [json.loads(l) for l in fh
                         if l.strip().startswith("{")]
            seen = {r["client_ip"] for r in lines
                    if r.get("path") == "/v1/generate"}
            self.assertEqual(seen, {"203.0.113.1", "203.0.113.2",
                                   "203.0.113.3"}, lines[:3])
            # XFF 原文不进日志
            self.assertTrue(all("X-Forwarded-For" not in r
                                for r in lines))
        finally:
            _stop(p, f)

    def test_invalid_xff_falls_back_to_peer_bucket(self):
        port = _free_port()
        p, base, log, f = _start(port, ("--trust-proxy",))
        try:
            self.assertEqual(_gen(base, "not-an-ip"), 200)
            self.assertEqual(_gen(base, "also-bad"), 200)
            self.assertEqual(_gen(base, "third-bad"), 429,
                             "非法 XFF 必须回退到同一个对端桶")
        finally:
            _stop(p, f)

    def test_trusted_proxy_hops_two(self):
        port = _free_port()
        p, base, log, f = _start(port, ("--trust-proxy",
                                       "--trusted-proxy-hops", "2"))
        try:
            # 倒数第二跳是客户端；只用最后一个会被网关 IP 混淆
            self.assertEqual(_gen(base, "203.0.113.1, 10.0.0.9"), 200)
            self.assertEqual(_gen(base, "203.0.113.1, 10.0.0.9"), 200)
            self.assertEqual(_gen(base, "203.0.113.2, 10.0.0.9"), 200)
        finally:
            _stop(p, f)


class TestPoolProxy(unittest.TestCase):
    def test_pool_uses_xff_for_limit(self):
        port = _free_port()
        p, base, log, f = _start(port, ("--trust-proxy", "--workers", "2"))
        try:
            for ip in ("203.0.113.1", "203.0.113.2"):
                self.assertEqual(_gen(base, ip), 200)
                self.assertEqual(_gen(base, ip), 200)
            self.assertEqual(_gen(base, "203.0.113.3"), 200)
            # 内部转发不带 XFF：worker 侧不会二次解析身份
            f.flush()
            with open(log) as fh:
                lines = [json.loads(l) for l in fh
                         if l.strip().startswith("{")]
            self.assertTrue(all("X-Forwarded-For" not in r
                                for r in lines))
        finally:
            _stop(p, f)


class TestCliValidation(unittest.TestCase):
    def test_hops_requires_trust_proxy_and_bounds(self):
        for extra in (("--trusted-proxy-hops", "2"),
                      ("--trust-proxy", "--trusted-proxy-hops", "0"),
                      ("--trust-proxy", "--trusted-proxy-hops", "99"),
                      ("--trust-proxy", "--trusted-proxy-hops", "abc")):
            with self.subTest(extra=extra):
                r = subprocess.run(
                    [sys.executable, "-m", "activamoe.cli", "serve",
                     "--model", MODEL, *extra],
                    cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 2,
                                 r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
