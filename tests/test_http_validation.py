"""HTTP 入口的参数校验回归测试。

守住的承诺：非法输入一律 400 + 可操作中文错误，绝不静默钳制、
绝不漏成 500；探活别名与文档承诺的「health 免检」一致。

只依赖标准库（urllib），不需要 pytest / requests。
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request

ROOT = __import__("os").path.dirname(
    __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
MODEL = __import__("os").path.join(ROOT, "served_model")
KEY = "sk-http-validation"


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _req(method, url, body=None, headers=None):
    data = None
    h = dict(headers or {})
    if body is not None:
        data = (body if isinstance(body, bytes)
                else json.dumps(body).encode("utf-8"))
        h.setdefault("Content-Type", "application/json")
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


class TestHTTPValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet",
             "--api-key", KEY, "--no-dynamic-batch"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for _ in range(80):
            try:
                code, _ = _req("GET", cls.base + "/v1/health")
                if code == 200:
                    return
            except Exception:
                pass
            if cls.proc.poll() is not None:
                break
            time.sleep(0.1)
        cls.tearDownClass()
        raise RuntimeError("服务未能启动")

    @classmethod
    def tearDownClass(cls):
        p = getattr(cls, "proc", None)
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        if getattr(cls, "proc", None) and cls.proc.stderr:
            cls.proc.stderr.close()

    def _post(self, body, path="/v1/generate", raw=False):
        return _req("POST", self.base + path, body=body,
                    headers={"Authorization": f"Bearer {KEY}"})

    def test_invalid_params_are_400_not_silent_or_500(self):
        cases = [
            {"max_new_tokens": -3},
            {"max_new_tokens": 99999},
            {"max_new_tokens": "abc"},
            {"max_new_tokens": 1.5},
            {"max_new_tokens": True},
            {"temperature": -1},
            {"temperature": 99},
            {"top_p": 5},
            {"repetition_penalty": 0.1},
            {"seed": -1},
            {"seed": 1.5},
            {"session_id": {}},
        ]
        for extra in cases:
            with self.subTest(extra=extra):
                code, text = self._post({"prompt": "ROMEO: ",
                                        "max_new_tokens": 4, **extra})
                self.assertEqual(code, 400, f"{extra} -> {code}: {text[:200]}")
                hint = ("session_id 必须是非空字符串"
                        if "session_id" in extra else "参数非法")
                self.assertIn(hint, text)

    def test_non_finite_number_is_400(self):
        # JSON 标准不含 NaN，但 Python 的 json.loads 默认接受；不能让它进采样器
        code, text = _req(
            "POST", self.base + "/v1/generate",
            body=b'{"prompt":"ROMEO: ","max_new_tokens":4,"temperature":NaN}',
            headers={"Authorization": f"Bearer {KEY}"})
        self.assertEqual(code, 400, text)
        self.assertIn("有限数字", text)

    def test_body_must_be_object(self):
        for body in (b"[1, 2]", b'"hello"', b"42", b"null"):
            with self.subTest(body=body):
                code, text = self._post(body)
                self.assertEqual(code, 400, text)
        # 空请求体等价于 {}，是合法的（默认 prompt / 16 token）
        code, text = _req("POST", self.base + "/v1/generate",
                          headers={"Authorization": f"Bearer {KEY}"})
        self.assertEqual(code, 200, text)

    def test_invalid_content_length(self):
        code, text = _req(
            "POST", self.base + "/v1/generate", body=b"{}",
            headers={"Authorization": f"Bearer {KEY}",
                     "Content-Length": "abc"})
        self.assertEqual(code, 400, text)
        self.assertIn("Content-Length", text)

    def test_batch_params_are_validated(self):
        for body in (
            {"prompts": ["a"], "max_new_tokens": -3},
            {"prompts": ["a"], "temperature": -1},
            {"prompts": ["a"], "seeds": [-1]},
            {"prompts": ["a"], "seed": -1},
        ):
            with self.subTest(body=body):
                code, text = self._post(body, path="/v1/batch_generate")
                self.assertEqual(code, 400, text)

    def test_health_aliases_skip_auth(self):
        for path in ("/v1/health", "/health", "/"):
            with self.subTest(path=path):
                code, text = _req("GET", self.base + path)
                self.assertEqual(code, 200, text)
                self.assertIn('"status": "ok"', text)

    def test_auth_still_required_elsewhere(self):
        code, _ = _req("GET", self.base + "/v1/models")
        self.assertEqual(code, 401)

    def test_valid_request_still_works(self):
        code, text = self._post({"prompt": "ROMEO: ",
                                "max_new_tokens": 8,
                                "temperature": 0.8, "seed": 7})
        self.assertEqual(code, 200, text)
        d = json.loads(text)
        self.assertEqual(len(d["tokens"]), 8)
        self.assertEqual(d["choices"][0]["text"], d["text"])
        self.assertIn("stats", d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
