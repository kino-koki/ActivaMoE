"""批量接口停止条件契约回归测试。

修复前的真实故障：``/v1/batch_generate`` 带 ``eos_token_id`` / ``stop``
时完全静默忽略，返回 200 并跑满 ``max_new_tokens``（实测 16 token 全出，
而单请求 ``/v1/generate`` 的 eos=1 只出 'the'）。客户端以为设了停止条件。

现在：
- strict=true（或 B=1 自动 strict）时真正生效，逐条返回 finish_reason；
- 批量前向上不支持逐请求提前收尾，非 strict 且 B>1 明确 400；
- 批量流式明确 400；
- --workers 池 split=true 自动启用 strict 并如实标记 batch.strict。

覆盖库 API、单进程 HTTP 与 worker 池三条路径。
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
from activamoe.stops import StopCondition  # noqa: E402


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
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


class TestBatchEngineStops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ActivaMoE.from_pretrained(MODEL)
        cls.be = BatchEngine(cls.m)

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    def test_strict_eos(self):
        r = self.be.batch_generate(
            ["ROMEO: ", "JULIET: "], 16, strict=True,
            stop=StopCondition.from_dict(
                {"eos_token_id": 1}, self.m.config))
        self.assertEqual([g.text for g in r.results], ["the", "the"])
        self.assertEqual([g.finish_reason for g in r.results],
                         ["stop", "stop"])
        # strict 路径按实际步数记账：3 个 token + 命中 EOS 的那一步，
        # 两个请求共 8；以前一律按 B*(n+1)=34 估算
        self.assertEqual(r.stats["strict_steps"], 4 + 4)
        self.assertEqual(r.stats["naive_gemms"],
                         self.m.config.k * self.m.config.L * 8)

    def test_strict_stop_string(self):
        r = self.be.batch_generate(
            ["ROMEO: "], 16, strict=True,
            stop=StopCondition.from_dict({"stop": ","}, self.m.config))
        self.assertEqual(r.results[0].text, "the sir")
        self.assertEqual(r.results[0].finish_reason, "stop")

    def test_b1_auto_strict(self):
        r = self.be.batch_generate(
            ["ROMEO: "], 16,
            stop=StopCondition.from_dict(
                {"eos_token_id": 1}, self.m.config))
        self.assertEqual(r.results[0].text, "the")
        self.assertTrue(r.stats["strict"])

    def test_non_strict_rejects_stop(self):
        for d in ({"eos_token_id": 1}, {"stop": ","}):
            with self.subTest(d=d):
                with self.assertRaises(ValueError) as cm:
                    self.be.batch_generate(
                        ["a", "b"], 16,
                        stop=StopCondition.from_dict(d, self.m.config))
                self.assertIn("批量前向不支持停止条件",
                              str(cm.exception))

    def test_no_stop_unchanged(self):
        r = self.be.batch_generate(["ROMEO: ", "JULIET: "], 4)
        self.assertTrue(all(len(g.tokens) == 4 for g in r.results))
        self.assertTrue(all(g.finish_reason == "length"
                            for g in r.results))


class _HTTPMixin:
    def _batch(self, body):
        return _req("POST", self.base + "/v1/batch_generate", body)

    def test_strict_eos_over_http(self):
        code, body = self._batch(
            {"prompts": ["ROMEO: ", "JULIET: "],
             "max_new_tokens": 16, "eos_token_id": 1,
             "strict": True})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual([r["text"] for r in d["results"]],
                         ["the", "the"])
        self.assertEqual([r["finish_reason"] for r in d["results"]],
                         ["stop", "stop"])
        self.assertEqual(d["usage"]["completion_tokens"], 6)

    def test_strict_stop_string_over_http(self):
        code, body = self._batch(
            {"prompts": ["ROMEO: "], "max_new_tokens": 16,
             "stop": ",", "strict": True})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual(d["results"][0]["text"], "the sir")
        self.assertEqual(d["results"][0]["finish_reason"], "stop")

    def test_non_strict_is_400_not_silent(self):
        code, body = self._batch(
            {"prompts": ["ROMEO: ", "JULIET: "],
             "max_new_tokens": 16, "eos_token_id": 1})
        self.assertEqual(code, 400, body)
        self.assertIn("批量前向不支持停止条件", body)

    def test_b1_auto_strict_over_http(self):
        code, body = self._batch(
            {"prompts": ["ROMEO: "], "max_new_tokens": 16,
             "eos_token_id": 1})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual(d["results"][0]["text"], "the")
        self.assertEqual(d["results"][0]["finish_reason"], "stop")

    def test_batch_stream_is_400(self):
        code, body = self._batch(
            {"prompts": ["ROMEO: "], "max_new_tokens": 8,
             "eos_token_id": 1, "stream": True})
        self.assertEqual(code, 400, body)
        self.assertIn("批量流式不支持停止条件", body)

    def test_invalid_stop_is_400(self):
        code, body = self._batch(
            {"prompts": ["a"], "max_new_tokens": 4,
             "eos_token_id": 999})
        self.assertEqual(code, 400, body)
        self.assertIn("超出词表大小", body)

    def test_no_stop_has_length_reason(self):
        code, body = self._batch(
            {"prompts": ["ROMEO: ", "JULIET: "],
             "max_new_tokens": 4})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual([r["finish_reason"] for r in d["results"]],
                         ["length", "length"])


class TestSingleProcess(_HTTPMixin, unittest.TestCase):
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


class TestWorkerPool(_HTTPMixin, unittest.TestCase):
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

    def test_split_with_eos_uses_strict(self):
        code, body = self._batch(
            {"prompts": ["ROMEO: ", "JULIET: "],
             "max_new_tokens": 16, "split": True,
             "eos_token_id": 1})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual([r["text"] for r in d["results"]],
                         ["the", "the"])
        self.assertEqual([r["finish_reason"] for r in d["results"]],
                         ["stop", "stop"])
        self.assertTrue(d["batch"]["strict"])
        self.assertEqual(d["usage"]["completion_tokens"], 6)

    def test_split_explicit_strict_false_is_400(self):
        code, body = self._batch(
            {"prompts": ["ROMEO: ", "JULIET: "],
             "max_new_tokens": 16, "split": True,
             "eos_token_id": 1, "strict": False})
        self.assertEqual(code, 400, body)
        self.assertIn("需 strict=true", body)

    def test_split_without_stop_keeps_strict_false(self):
        code, body = self._batch(
            {"prompts": ["ROMEO: ", "JULIET: "],
             "max_new_tokens": 4, "split": True})
        self.assertEqual(code, 200, body)
        self.assertFalse(json.loads(body)["batch"]["strict"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
