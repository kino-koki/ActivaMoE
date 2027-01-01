"""CLI 参数范围与停止条件边界的回归测试。

修复前的真实故障（与 HTTP 契约不一致）：
- CLI `-n 0` 静默返回空文本 exit 0；`-n 99999` 无上限真跑 99999 步；
  `--temperature 99` 被接受并送进 softmax（HTTP 是 1..1024 / 0..5）。
- `--eos-token-id 999` / 请求里的 eos 越界都被接受，永不命中，静默
  变成「没有停止条件」。
- `stop` 里的空串被 `_parse_stop` 静默丢弃，客户端以为设了停止条件。

只依赖标准库。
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

from activamoe.stops import StopCondition  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "activamoe.cli", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=120)


def _req(method, url, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = {"Content-Type": "application/json"} if data else {}
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


class TestCLIRanges(unittest.TestCase):
    def test_invalid_ranges_are_exit2_without_traceback(self):
        cases = [
            (("-n", "0"), "必须 >= 1"),
            (("-n", "-3"), "必须 >= 1"),
            (("-n", "99999"), "[1, 1024]"),
            (("--temperature", "99"), "[0, 5]"),
            (("--temperature", "-1"), "不能为负"),
            (("--eos-token-id", "999"), "超出词表大小 62"),
            (("--stop", ""), "stop 不能是空字符串"),
        ]
        for args, hint in cases:
            with self.subTest(args=args):
                r = _cli("generate", "--model", MODEL,
                         "--prompt", "ROMEO: ", *args)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertIn(hint, r.stderr)

    def test_boundary_values_still_work(self):
        for args in (("-n", "1"), ("-n", "1024"),
                     ("--temperature", "0"),
                     ("--temperature", "5"),
                     ("--eos-token-id", "61")):
            with self.subTest(args=args):
                r = _cli("generate", "--model", MODEL,
                         "--prompt", "ROMEO: ", *args, "--json")
                self.assertEqual(r.returncode, 0, r.stderr)
                d = json.loads(r.stdout)
                self.assertIsInstance(d["text"], str)

    def test_valid_stop_and_eos_cli(self):
        r = _cli("generate", "--model", MODEL,
                 "--prompt", "ROMEO: ", "-n", "8",
                 "--eos-token-id", "1", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout)
        self.assertEqual(d["text"], "the")
        self.assertEqual(d["finish_reason"], "stop")


class TestStopBoundsUnit(unittest.TestCase):
    def test_vocab_size_check(self):
        self.assertEqual(StopCondition.from_cli(
            [1, 61], [], vocab_size=62).eos_ids, (1, 61))
        with self.assertRaises(ValueError) as cm:
            StopCondition.from_cli([62], [], vocab_size=62)
        self.assertIn("超出词表大小 62", str(cm.exception))

    def test_cfg_driven_dict_check(self):
        class Cfg:
            vocab_size = 62
            eos_token_id = (7,)
        self.assertEqual(StopCondition.from_dict({}, Cfg()).eos_ids, (7,))
        with self.assertRaises(ValueError):
            StopCondition.from_dict({"eos_token_ids": [62]}, Cfg())

    def test_empty_stop_rejected(self):
        for raw in ("", [""], ["OK", ""]):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as cm:
                    StopCondition.from_dict({"stop": raw})
                self.assertIn("不能是空字符串", str(cm.exception))

    def test_none_and_valid_stop_unchanged(self):
        self.assertEqual(StopCondition.from_dict({}).stop_strings, ())
        self.assertEqual(StopCondition.from_dict(
            {"stop": ["END", "END"]}).stop_strings, ("END",))


class _HTTPBase:
    def _post(self, body):
        return _req("POST", self.base + "/v1/generate", body)


class TestHTTPStopBounds(_HTTPBase, unittest.TestCase):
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

    def test_out_of_range_eos_is_400(self):
        for extra in ({"eos_token_id": 999},
                      {"eos_token_ids": [1, 999]},
                      {"eos_token_id": 62}):
            with self.subTest(extra=extra):
                code, body = self._post(
                    {"prompt": "ROMEO: ", "max_new_tokens": 4, **extra})
                self.assertEqual(code, 400, body)
                self.assertIn("超出词表大小 62", body)

    def test_empty_stop_is_400(self):
        for extra in ({"stop": ""}, {"stop": [""]},
                      {"stop": ["OK", ""]}):
            with self.subTest(extra=extra):
                code, body = self._post(
                    {"prompt": "ROMEO: ", "max_new_tokens": 4, **extra})
                self.assertEqual(code, 400, body)
                self.assertIn("stop 不能是空字符串", body)

    def test_valid_stops_still_work(self):
        code, body = self._post(
            {"prompt": "ROMEO: ", "max_new_tokens": 8,
             "eos_token_id": 1})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual(d["finish_reason"], "stop")
        self.assertEqual(d["text"], "the")
        code, body = self._post(
            {"prompt": "ROMEO: ", "max_new_tokens": 8,
             "stop": ","})
        self.assertEqual(code, 200, body)
        self.assertEqual(json.loads(body)["finish_reason"], "stop")


class TestPoolStopBounds(unittest.TestCase):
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

    def test_pool_rejects_out_of_range_eos_and_empty_stop(self):
        for body, hint in (
            ({"prompt": "x", "max_new_tokens": 4,
              "eos_token_id": 999}, "超出词表大小 62"),
            ({"prompt": "x", "max_new_tokens": 4,
              "stop": ""}, "stop 不能是空字符串"),
        ):
            with self.subTest(hint=hint):
                code, text = _req("POST",
                                  self.base + "/v1/generate", body)
                self.assertEqual(code, 400, text)
                self.assertIn(hint, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
