"""HTTP 基础契约回归：HEAD 探活、未知方法、常量时间鉴权。

修复前的真实故障：
- 未知方法（PUT/PATCH/TRACE）由标准库 send_error 回一段 HTML 501，
  没有 CORS、不是 JSON 错误契约，log_message 又被静默，且完全不进
  metrics 的 requests/errors（error_rate 看不见它们）。
- HEAD 完全不支持（501），而生产探活常用 HEAD。
- Bearer 令牌用 ``!=`` 逐字符短路比较，存在时序侧信道；池路径同样。
- health 的 features 漏报 strict / split / batch_stream。

单进程与 --workers 池两条路径都覆盖。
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

from activamoe.server import _auth_ok  # noqa: E402

KEY = "sk-http-methods"


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _req(method, url, body=None, headers=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = dict(headers or {})
    if data is not None:
        h.setdefault("Content-Type", "application/json")
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return (resp.status, dict(resp.headers),
                    resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return (e.code, dict(e.headers),
                e.read().decode("utf-8", "replace"))


class TestAuthHelper(unittest.TestCase):
    def test_correct_and_wrong_tokens(self):
        self.assertTrue(_auth_ok(f"Bearer {KEY}", KEY))
        self.assertFalse(_auth_ok("", KEY))
        self.assertFalse(_auth_ok("Bearer wrong", KEY))
        self.assertFalse(_auth_ok(f"bearer {KEY}", KEY))
        self.assertTrue(_auth_ok("anything", ""))

    def test_non_ascii_header_is_rejected(self):
        self.assertFalse(_auth_ok("Bearer 中文", KEY))


class _ContractMixin:
    def _get(self, path, headers=None):
        return _req("GET", self.base + path, headers=headers)

    def test_head_health_is_200_without_body(self):
        code, h, body = _req("HEAD", self.base + "/v1/health")
        self.assertEqual(code, 200)
        self.assertEqual(body, "")
        self.assertEqual(h.get("Access-Control-Allow-Origin"), "*")
        self.assertEqual(h.get("Content-Length"), "0")

    def test_head_health_aliases(self):
        for path in ("/health", "/"):
            with self.subTest(path=path):
                code, _, body = _req("HEAD", self.base + path)
                self.assertEqual(code, 200, body)

    def test_head_non_health_is_405_with_allow(self):
        # HEAD 现在与 GET/POST 共用准入闸门：无凭证先 401，
        # 带凭证才是原本的 405 契约。
        code, h, body = _req("HEAD", self.base + "/v1/generate")
        self.assertEqual(code, 401, body)
        self.assertEqual(body, "")
        self.assertIn("HEAD", h.get("Access-Control-Allow-Methods", ""))
        code, h, body = _req(
            "HEAD", self.base + "/v1/generate",
            headers={"Authorization": f"Bearer {KEY}"})
        self.assertEqual(code, 405)
        self.assertEqual(body, "")
        self.assertIn("HEAD", h.get("Allow", ""))

    def test_unknown_methods_return_json_501_with_cors(self):
        for m in ("PUT", "PATCH", "TRACE"):
            with self.subTest(m=m):
                code, h, body = _req(m, self.base + "/v1/generate")
                self.assertEqual(code, 501, body)
                self.assertIn("application/json",
                              h.get("Content-Type", ""))
                self.assertEqual(h.get("Access-Control-Allow-Origin"), "*")
                d = json.loads(body)
                self.assertEqual(d["error"]["code"], 501)
                self.assertIn("不支持的 HTTP 方法", d["error"]["message"])
                self.assertNotIn("Unsupported method", body)
                self.assertNotIn("<html", body.lower())

    def test_unknown_methods_counted_in_metrics(self):
        auth = {"Authorization": f"Bearer {KEY}"}
        before = json.loads(self._get("/v1/metrics", auth)[2])
        for m in ("PUT", "PATCH"):
            _req(m, self.base + "/v1/generate")
        after = json.loads(self._get("/v1/metrics", auth)[2])
        self.assertGreaterEqual(after["requests"],
                                before["requests"] + 2)
        self.assertGreaterEqual(after["errors"], before["errors"] + 2)
        self.assertLessEqual(after["error_rate"], 1.0)

    def test_auth_still_works(self):
        self.assertEqual(self._get("/v1/models")[0], 401)
        code, _, _ = self._get(
            "/v1/models", {"Authorization": f"Bearer {KEY}"})
        self.assertEqual(code, 200)

    def test_health_features_are_complete(self):
        code, _, body = self._get("/v1/health")
        self.assertEqual(code, 200)
        feats = json.loads(body)["features"]
        for f in ("stream", "batch_stream", "strict", "split",
                  "eos_token_id", "stop"):
            self.assertIn(f, feats)


class TestSingleProcess(_ContractMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet",
             "--api-key", KEY],
            cwd=ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        for _ in range(80):
            try:
                if _req("GET", cls.base + "/v1/health")[0] == 200:
                    return
            except Exception:
                pass
            if cls.proc.poll() is not None:
                break
            time.sleep(0.1)
        raise RuntimeError("服务未能启动")

    @classmethod
    def tearDownClass(cls):
        p = getattr(cls, "proc", None)
        if p and p.poll() is None:
            p.terminate()
            try: p.wait(timeout=10)
            except subprocess.TimeoutExpired: p.kill()


class TestWorkerPool(_ContractMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet",
             "--workers", "2", "--api-key", KEY],
            cwd=ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        for _ in range(120):
            try:
                if _req("GET", cls.base + "/v1/health")[0] == 200:
                    return
            except Exception:
                pass
            if cls.proc.poll() is not None:
                break
            time.sleep(0.1)
        raise RuntimeError("worker 池未能启动")

    @classmethod
    def tearDownClass(cls):
        p = getattr(cls, "proc", None)
        if p and p.poll() is None:
            p.terminate()
            try: p.wait(timeout=15)
            except subprocess.TimeoutExpired: p.kill()


if __name__ == "__main__":
    unittest.main(verbosity=2)
