"""停止条件（EOS token / 文本 stop）回归测试。

守住三条：
1. 不传停止条件时行为与历史逐 token 完全一致（finish_reason=length）；
2. 命中停止条件时提前停、EOS 不进文本、finish_reason=stop；
3. 带停止条件的请求绕过攒批器，不会被静默忽略。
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


class TestStopConditionUnit(unittest.TestCase):
    def test_parse_and_defaults(self):
        self.assertTrue(StopCondition().empty)
        c = StopCondition.from_dict({"eos_token_id": [3, 1, 3],
                                    "stop": ["END", "END"]})
        self.assertEqual(c.eos_ids, (1, 3))
        self.assertEqual(c.stop_strings, ("END",))
        self.assertFalse(c.empty)
        # 空串以前被静默丢弃，客户端以为设了停止条件
        with self.assertRaises(ValueError):
            StopCondition.from_dict({"stop": [""]})

    def test_config_default_can_be_overridden(self):
        class Cfg:
            eos_token_id = (7,)
        self.assertEqual(StopCondition.from_dict({}, Cfg()).eos_ids, (7,))
        self.assertEqual(StopCondition.from_dict(
            {"eos_token_id": []}, Cfg()).eos_ids, ())
        self.assertEqual(StopCondition.from_dict(
            {"eos_token_ids": [9]}, Cfg()).eos_ids, (9,))

    def test_invalid_values(self):
        for d in ({"eos_token_id": -1}, {"eos_token_id": 1.5},
                  {"eos_token_id": "abc"}, {"eos_token_id": True},
                  {"stop": 123}, {"stop": [1]}):
            with self.subTest(d=d):
                with self.assertRaises(ValueError):
                    StopCondition.from_dict(d)

    def test_apply_cuts_at_stop_string(self):
        c = StopCondition(stop_strings=("sir",))
        text, toks, reason, matched = c.apply(
            "the sir, the", list(range(12)), list("the sir, the"))
        self.assertEqual(text, "the ")
        self.assertEqual(len(toks), 4)
        self.assertEqual(reason, "stop")
        self.assertEqual(matched, "sir")

    def test_apply_with_multichar_pieces(self):
        c = StopCondition(stop_strings=("XY",))
        text, toks, reason, _ = c.apply(
            "abXY", [1, 2, 3], ["ab", "X", "Y"])
        self.assertEqual((text, toks, reason), ("ab", [1], "stop"))

    def test_earliest_stop_wins(self):
        c = StopCondition(stop_strings=("sir", "the"))
        self.assertEqual(c.match_text("the sir"), 0)


class TestCLIStops(unittest.TestCase):
    def test_default_unchanged(self):
        r = _cli("generate", "--model", MODEL, "--prompt", "ROMEO: ",
                 "-n", "16", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout)
        self.assertEqual(d["text"], "the sir, the sir")
        self.assertEqual(d["finish_reason"], "length")
        self.assertEqual(len(d["tokens"]), 16)

    def test_eos_token(self):
        r = _cli("generate", "--model", MODEL, "--prompt", "ROMEO: ",
                 "-n", "16", "--eos-token-id", "1", "--json")
        d = json.loads(r.stdout)
        self.assertEqual(d["text"], "the")
        self.assertEqual(d["finish_reason"], "stop")
        self.assertEqual(d["tokens"], [55, 43, 40])
        self.assertEqual(d["stats"]["eos_token_id"], 1)

    def test_stop_string(self):
        r = _cli("generate", "--model", MODEL, "--prompt", "ROMEO: ",
                 "-n", "16", "--stop", ",", "--json")
        d = json.loads(r.stdout)
        self.assertEqual(d["text"], "the sir")
        self.assertEqual(d["finish_reason"], "stop")
        self.assertEqual(d["stats"]["matched_stop"], ",")

    def test_stream_eos(self):
        r = _cli("generate", "--model", MODEL, "--prompt", "ROMEO: ",
                 "-n", "16", "--eos-token-id", "1", "--stream", "--stats")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("the\n"))
        self.assertIn('"finish_reason": "stop"', r.stdout)

    def test_stream_rejects_stop_string(self):
        r = _cli("generate", "--model", MODEL, "--stop", ",", "--stream")
        self.assertEqual(r.returncode, 2)
        self.assertIn("流式不支持", r.stderr)

    def test_negative_eos_rejected(self):
        r = _cli("generate", "--model", MODEL,
                 "--eos-token-id", "-1", "--json")
        self.assertEqual(r.returncode, 2)
        self.assertNotIn("Traceback", r.stderr)


class TestHTTPStops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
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
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        if getattr(cls, "proc", None) and cls.proc.stderr:
            cls.proc.stderr.close()

    def _post(self, body, path="/v1/generate"):
        return _req("POST", self.base + path, body)

    def test_eos_and_stop(self):
        cases = [
            ({"eos_token_id": 1}, "the", "stop"),
            ({"eos_token_ids": [1, 55]}, "", "stop"),
            ({"stop": ","}, "the sir", "stop"),
            ({"stop": ["sir", "the"]}, "", "stop"),
            ({}, "the sir, the sir", "length"),
        ]
        for extra, text, reason in cases:
            with self.subTest(extra=extra):
                code, body = self._post({"prompt": "ROMEO: ",
                                        "max_new_tokens": 16, **extra})
                self.assertEqual(code, 200, body)
                d = json.loads(body)
                self.assertEqual(d["text"], text)
                self.assertEqual(d["finish_reason"], reason)
                self.assertEqual(d["choices"][0]["finish_reason"], reason)
                self.assertEqual(len(d["tokens"]), len(text))

    def test_chat_completion_finish_reason(self):
        code, body = self._post(
            {"messages": [{"role": "user", "content": "ROMEO: "}],
             "max_new_tokens": 16, "eos_token_id": 1},
            path="/v1/chat/completions")
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual(d["choices"][0]["finish_reason"], "stop")
        self.assertEqual(d["finish_reason"], "stop")
        content = d["choices"][0]["message"]["content"]
        # chat 端点会把 messages 拼成 "user: ...\nassistant: "，续写文本
        # 与裸 prompt 不同；但 eos=1（空格）命中即停，输出不应含空格
        self.assertIsInstance(content, str)
        self.assertGreater(len(content), 0)
        self.assertNotIn(" ", content)

    def test_invalid_stops_are_400(self):
        for extra in ({"eos_token_id": -1}, {"eos_token_id": "x"},
                      {"eos_token_ids": [1.5]}, {"stop": 1},
                      {"stop": [None]}):
            with self.subTest(extra=extra):
                code, body = self._post({"prompt": "x", **extra})
                self.assertEqual(code, 400, body)
                self.assertIn("参数非法", body)

    def test_sse_eos_reports_finish_reason(self):
        code, body = self._post({"prompt": "ROMEO: ", "max_new_tokens": 16,
                                "eos_token_id": 1, "stream": True})
        self.assertEqual(code, 200, body)
        self.assertIn('"finish_reason": "stop"', body)
        self.assertIn("data: [DONE]", body)
        self.assertNotIn('"piece": " "', body)  # EOS(空格) 未被发出

    def test_sse_rejects_stop_string(self):
        code, body = self._post({"prompt": "x", "stream": True,
                                "stop": ","})
        self.assertEqual(code, 400, body)
        self.assertIn("流式不支持", body)

    def test_session_survives_eos(self):
        code, body = _req("POST", self.base + "/v1/sessions", {})
        self.assertEqual(code, 200, body)
        sid = json.loads(body)["session_id"]
        code, body = self._post({"session_id": sid, "prompt": "ROMEO: ",
                                "max_new_tokens": 16, "eos_token_id": 1})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual((d["text"], d["finish_reason"]), ("the", "stop"))
        # 第二轮不带 EOS：KV 已消费 EOS，不应重复停在同一个 token 上
        code, body = self._post({"session_id": sid, "max_new_tokens": 8})
        self.assertEqual(code, 200, body)
        d2 = json.loads(body)
        self.assertEqual(d2["finish_reason"], "length")
        self.assertEqual(len(d2["tokens"]), 8)
        self.assertEqual(d2["text"], "sir, the")

    def test_stop_requests_bypass_dynamic_batch(self):
        code, body = _req("GET", self.base + "/v1/health")
        self.assertEqual(code, 200)
        before = json.loads(body)["dynamic_batch"].get("groups", 0)
        for _ in range(3):
            self._post({"prompt": "ROMEO: ", "max_new_tokens": 8,
                        "eos_token_id": 1})
        code, body = _req("GET", self.base + "/v1/health")
        after = json.loads(body)["dynamic_batch"].get("groups", 0)
        self.assertEqual(after, before,
                         "带停止条件的请求不应进入自动攒批组")


if __name__ == "__main__":
    unittest.main(verbosity=2)
