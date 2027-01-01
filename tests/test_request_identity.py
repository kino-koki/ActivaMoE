"""请求关联与重试契约：X-Request-Id 透传、429 Retry-After、无重复响应头。

修复前的真实故障：
- 结构化访问日志里有 request_id，但客户端在响应头/错误体里拿不到，
  用户报障时无法把一次失败对应到日志行；
- 429 没有 Retry-After，客户端不知道该等多久重试；
- 池 proxy 没有自己的 request id（日志里是 null），也不向 worker 透传，
  同一条请求在 master 与 worker 日志里对不上；
- proxy 的 _pipe 把 worker 的 X-Request-Id/CORS 头连同自己的 _cors()
  一起发出去，生成响应出现两个同名 X-Request-Id 头。

现在：上游 X-Request-Id 可透传（保守白名单校验），服务端生成值兜底，
所有响应（含 /metrics、/ready、OPTIONS、HEAD、SSE）都回带头，错误体
带 request_id，429 带按滑动窗口余量算出的 Retry-After。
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

from activamoe.observability import (normalize_request_id,  # noqa: E402
                                     retry_after_seconds)


def _req(method, url, body=None, headers=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = dict(headers or {})
    if data is not None:
        h.setdefault("Content-Type", "application/json")
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return (resp.status, dict(resp.headers),
                    resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return (e.code, dict(e.headers),
                e.read().decode("utf-8", "replace"))


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(pool=False, rate=1000):
    port = _free_port()
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet",
           "--rate-limit", str(rate)]
    if pool:
        cmd += ["--workers", "2"]
    e = dict(os.environ)
    e["ACTIVAMOE_API_KEY"] = "sk-id"
    proc = subprocess.Popen(cmd, cwd=ROOT, env=e,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if _req("GET", base + "/live")[0] == 200:
                return proc, base
        except Exception:
            pass
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    raise RuntimeError("服务未能启动")


def _stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill()


def _hdr(headers, name):
    """大小写不敏感地取响应头。"""
    n = name.lower()
    for k, v in headers.items():
        if k.lower() == n:
            return v
    return None


class TestHelpers(unittest.TestCase):
    def test_normalize_request_id(self):
        self.assertEqual(normalize_request_id("gw-abc_123"), "gw-abc_123")
        self.assertEqual(normalize_request_id("  abc  "), "abc")
        for bad in ("", "a\nb", "a\rb", "含中文", "x" * 129,
                    None, 123, "a b"):
            with self.subTest(bad=bad):
                self.assertIsNone(normalize_request_id(bad))

    def test_retry_after(self):
        self.assertEqual(retry_after_seconds([], 100.0), 1)
        self.assertEqual(retry_after_seconds([90.0], 100.0), 50)
        self.assertEqual(retry_after_seconds([99.9], 100.0), 60)
        self.assertGreaterEqual(retry_after_seconds([40.0], 101.0), 1)


class _IdentityMixin:
    pool = False

    def test_upstream_id_echoed_everywhere(self):
        rid = "gw-identity-42"
        for method, p in (("GET", "/ready"), ("GET", "/metrics"),
                          ("GET", "/v1/health"), ("OPTIONS", "/v1/generate"),
                          ("HEAD", "/live")):
            with self.subTest(p=p, method=method):
                code, h, _ = _req(method, self.base + p,
                                  headers={"X-Request-Id": rid})
                self.assertLess(code, 400, (p, code))
                self.assertEqual(_hdr(h, "X-Request-Id"), rid)

    def test_generated_id_when_absent(self):
        code, h, _ = _req("GET", self.base + "/ready")
        self.assertEqual(code, 200)
        v = _hdr(h, "X-Request-Id")
        self.assertTrue(v, "服务端必须生成兜底 request id")
        self.assertIsNotNone(normalize_request_id(v))

    def test_error_body_has_request_id(self):
        rid = "gw-fail-5"
        code, _, body = _req("GET", self.base + "/v1/nope",
                             headers={"X-Request-Id": rid,
                                      "Authorization": "Bearer sk-id"})
        self.assertEqual(code, 404)
        self.assertEqual(json.loads(body)["request_id"], rid)

    def test_429_has_retry_after(self):
        # 独立实例 + 独立端口，避免与其它用例共享 IP 限流额度
        proc, base = _start(pool=self.pool, rate=1)
        try:
            hdrs = {"Content-Type": "application/json",
                    "Authorization": "Bearer sk-id"}
            code, h, body = _req("POST", base + "/v1/generate",
                                 {"prompt": "x", "max_new_tokens": 2},
                                 headers=hdrs)
            # 第一次可能已被启动探活之外的请求占用？/live 免限流，
            # 因此这里必为 200，第二次必为 429。
            self.assertEqual(code, 200, body)
            code, h, body = _req("POST", base + "/v1/generate",
                                 {"prompt": "x", "max_new_tokens": 2},
                                 headers=hdrs)
            self.assertEqual(code, 429, body)
            ra = _hdr(h, "Retry-After")
            self.assertIsNotNone(ra, str(h))
            self.assertGreaterEqual(int(ra), 1)
            self.assertLessEqual(int(ra), 60)
            self.assertIn("request_id", json.loads(body))
        finally:
            _stop(proc)

    def test_cors_allows_request_id_header(self):
        _, h, _ = _req("GET", self.base + "/ready")
        self.assertIn("X-Request-Id",
                      _hdr(h, "Access-Control-Allow-Headers") or "")


class TestSingleProcess(_IdentityMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc, cls.base = _start()

    @classmethod
    def tearDownClass(cls):
        _stop(cls.proc)


class TestWorkerPool(_IdentityMixin, unittest.TestCase):
    pool = True

    @classmethod
    def setUpClass(cls):
        cls.proc, cls.base = _start(pool=True)

    @classmethod
    def tearDownClass(cls):
        _stop(cls.proc)

    def test_id_reaches_worker_response_exactly_once(self):
        rid = "gw-pool-77"
        code, h, body = _req(
            "POST", self.base + "/v1/generate",
            {"prompt": "ROMEO: ", "max_new_tokens": 4},
            headers={"X-Request-Id": rid,
                     "Authorization": "Bearer sk-id"})
        self.assertEqual(code, 200, body)
        self.assertEqual(json.loads(body)["id"], rid)
        # 只能有一个 X-Request-Id 响应头
        matches = [k for k in h if k.lower() == "x-request-id"]
        self.assertEqual(len(matches), 1, h)
        self.assertEqual(h[matches[0]], rid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
