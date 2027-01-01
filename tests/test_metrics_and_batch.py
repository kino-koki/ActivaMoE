"""流式 token 指标、批量接口契约的回归测试。

修复前的真实故障：
- /v1/metrics 的 total_tokens 完全漏掉 SSE：_stream 只返回 bool，
  do_POST 的 tokens 恒为 0；3 次 8-token 的流式请求后仍是 0。
- 池模式 master 同样漏统计（SSE 透传没有响应体可解析）。
- session_id="" 因 `if sid:` 为假被静默当成无状态请求（返回 200）。
- split 被当 truthy 用，字符串 "false" 会触发池拆分。
- BatchEngine 库 API 静默钳 max_new_tokens（0→1、99999→1024），
  strict + seeds 长度不足直接 IndexError、元素非法抛裸 int() 报错。

只依赖标准库 + numpy。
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

from activamoe.batch import BatchEngine  # noqa: E402
from activamoe.runtime import ActivaMoE  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _req(method, url, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = {"Content-Type": "application/json"} if data else {}
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


class TestBatchEngineValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ActivaMoE.from_pretrained(MODEL)
        cls.be = BatchEngine(cls.m)

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    def test_invalid_max_new_tokens(self):
        for v in (0, -3, 99999, 2.5, True, "4", None):
            with self.subTest(v=v):
                with self.assertRaises(ValueError):
                    self.be.batch_generate(["a"], v)

    def test_valid_boundaries(self):
        for n in (1, 4):
            r = self.be.batch_generate(["ROMEO: "], n)
            self.assertEqual(len(r.results[0].tokens), n)

    def test_seeds_length_checked_before_strict_path(self):
        with self.assertRaises(ValueError) as cm:
            self.be.batch_generate(["a", "b"], 4, strict=True,
                                   seeds=[1])
        self.assertIn("等长", str(cm.exception))
        # 不能是 IndexError
        self.assertIsInstance(cm.exception, ValueError)

    def test_seeds_element_types(self):
        for seeds in (["x", 2], [True, 2], [1.5, 2], [2**40, 2]):
            with self.subTest(seeds=seeds):
                with self.assertRaises(ValueError):
                    self.be.batch_generate(["a", "b"], 4,
                                           seeds=seeds)

    def test_valid_seeds_both_paths(self):
        for strict in (True, False):
            with self.subTest(strict=strict):
                r = self.be.batch_generate(["a", "b"], 4,
                                           strict=strict, seeds=[1, 2])
                self.assertEqual(len(r.results), 2)
                self.assertTrue(all(len(x.tokens) == 4
                                    for x in r.results))


class _ServerBase:
    def _post(self, path, body):
        return _req("POST", self.base + path, body)

    def _metrics(self):
        code, body = _req("GET", self.base + "/v1/metrics")
        self.assertEqual(code, 200)
        return json.loads(body)

    def _sse(self, body):
        code, text = self._post("/v1/generate", body)
        self.assertEqual(code, 200, text)
        self.assertIn("data: [DONE]", text)
        return text


class TestSingleProcessMetrics(_ServerBase, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet"],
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

    def test_sse_tokens_counted(self):
        before = self._metrics()["total_tokens"]
        for _ in range(3):
            self._sse({"prompt": "ROMEO: ", "max_new_tokens": 8,
                       "stream": True})
        after = self._metrics()["total_tokens"]
        self.assertEqual(after - before, 24,
                         "SSE 发出的 token 必须计入 total_tokens")

    def test_sse_eos_counts_only_emitted_tokens(self):
        before = self._metrics()["total_tokens"]
        # eos=1（空格）会在 3 个 token 后停止，不能按 max_new_tokens=16 算
        self._sse({"prompt": "ROMEO: ", "max_new_tokens": 16,
                   "eos_token_id": 1, "stream": True})
        self.assertEqual(self._metrics()["total_tokens"] - before, 3)

    def test_batch_sse_tokens_counted(self):
        before = self._metrics()["total_tokens"]
        code, body = self._post(
            "/v1/batch_generate",
            {"prompts": ["ROMEO: ", "JULIET: "],
             "max_new_tokens": 4, "stream": True})
        self.assertEqual(code, 200, body)
        self.assertIn("data: [DONE]", body)
        # 2 个请求 × 4 步 = 8 个 token
        self.assertEqual(self._metrics()["total_tokens"] - before, 8)

    def test_empty_session_id_is_400(self):
        code, body = self._post(
            "/v1/generate", {"session_id": "", "prompt": "x",
                             "max_new_tokens": 4})
        self.assertEqual(code, 400, body)
        self.assertIn("session_id 必须是非空字符串", body)

    def test_split_must_be_bool(self):
        code, body = self._post(
            "/v1/batch_generate",
            {"prompts": ["a", "b"], "max_new_tokens": 2,
             "split": "false"})
        self.assertEqual(code, 400, body)
        self.assertIn("split 必须是布尔值", body)
        code, body = self._post(
            "/v1/batch_generate",
            {"prompts": ["a", "b"], "max_new_tokens": 2,
             "split": True})
        self.assertEqual(code, 200, body)


class TestPoolMetrics(_ServerBase, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet",
             "--workers", "2"],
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

    def test_pool_sse_tokens_counted(self):
        before = self._metrics()["total_tokens"]
        for _ in range(3):
            self._sse({"prompt": "ROMEO: ", "max_new_tokens": 8,
                       "stream": True})
        after = self._metrics()["total_tokens"]
        self.assertEqual(after - before, 24)

    def test_pool_split_and_session_id(self):
        code, body = self._post(
            "/v1/batch_generate",
            {"prompts": ["a", "b"], "max_new_tokens": 2,
             "split": "false"})
        self.assertEqual(code, 400, body)
        self.assertIn("split 必须是布尔值", body)
        code, body = self._post(
            "/v1/generate", {"session_id": "", "prompt": "x",
                             "max_new_tokens": 2})
        self.assertEqual(code, 400, body)
        self.assertIn("session_id 必须是非空字符串", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
