"""请求卫生回归：严格布尔、chat 字段类型、会话 seed、断连健壮性。

修复前的真实故障：
- POST /v1/sessions 带非法 seed 会让 _int_field 的 ValueError 冒到
  socketserver，连接直接断开（curl http=000）并打一屏 traceback；
- stream="false" / strict="false" 被 bool() 当成 True，客户端静默切到
  SSE 或绕过攒批；
- chat message 的 dict content 被 f-string 悄悄 str() 化混进 prompt；
- 声明 Content-Length 却提前断开的客户端会让写响应抛 BrokenPipeError，
  服务端打 traceback。

只依赖标准库。
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")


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
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


class TestRequestHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.errlog = tempfile.TemporaryFile(mode="w+")
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=cls.errlog)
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
        getattr(cls, "errlog", None) and cls.errlog.close()

    def _post(self, path, body):
        return _req("POST", self.base + path, body)

    def test_session_invalid_seed_is_400_not_disconnect(self):
        for seed in (-1, "abc", 1.5, True, {}, 2**40):
            with self.subTest(seed=seed):
                code, body = self._post("/v1/sessions", {"seed": seed})
                self.assertEqual(code, 400, body)
                self.assertIn("参数非法", body)

    def test_session_valid_seed(self):
        code, body = self._post("/v1/sessions", {"seed": 7})
        self.assertEqual(code, 200, body)
        self.assertIn("session_id", json.loads(body))

    def test_string_bools_are_rejected(self):
        for field in ("stream", "strict"):
            for v in ("false", "true", 1, 0, None, [], {}):
                with self.subTest(field=field, v=v):
                    code, body = self._post(
                        "/v1/generate",
                        {"prompt": "ROMEO: ", "max_new_tokens": 4,
                         field: v})
                    self.assertEqual(code, 400, body)
                    self.assertIn("必须是布尔值", body)

    def test_real_bools_still_work(self):
        code, body = self._post(
            "/v1/generate",
            {"prompt": "ROMEO: ", "max_new_tokens": 4,
             "stream": True, "strict": False})
        self.assertEqual(code, 200, body)
        self.assertIn("data: ", body)
        self.assertIn("data: [DONE]", body)
        code, body = self._post(
            "/v1/generate",
            {"prompt": "ROMEO: ", "max_new_tokens": 4,
             "stream": False, "strict": True})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual(d["text"], "the ")

    def test_batch_bools_are_strict(self):
        for field in ("stream", "strict"):
            with self.subTest(field=field):
                code, body = self._post(
                    "/v1/batch_generate",
                    {"prompts": ["x"], field: "false"})
                self.assertEqual(code, 400, body)
                self.assertIn("必须是布尔值", body)

    def test_chat_message_field_types(self):
        for msg in ({"role": "user", "content": {"a": 1}},
                    {"role": ["user"], "content": "hi"},
                    {"role": "user", "content": 123},
                    {"role": None, "content": "hi"}):
            with self.subTest(msg=msg):
                code, body = self._post(
                    "/v1/chat/completions",
                    {"messages": [msg], "max_new_tokens": 4})
                self.assertEqual(code, 400, body)
                self.assertIn("role/content", body)

    def test_chat_valid_message(self):
        code, body = self._post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "ROMEO: "}],
             "max_new_tokens": 4})
        self.assertEqual(code, 200, body)
        self.assertTrue(json.loads(body)["id"].startswith("chatcmpl-"))

    def test_short_body_does_not_break_server(self):
        for _ in range(3):
            s = socket.create_connection(("127.0.0.1", self.port),
                                        timeout=5)
            s.sendall(
                b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                b"Content-Length: 100\r\n\r\n{\"prompt\":")
            s.close()
        time.sleep(0.5)
        code, body = self._post(
            "/v1/generate", {"prompt": "ROMEO: ", "max_new_tokens": 4})
        self.assertEqual(code, 200, body)
        self.assertEqual(json.loads(body)["text"], "the ")
        # 服务端不应因客户端断连而打 traceback
        self.errlog.flush()
        self.errlog.seek(0)
        log = self.errlog.read()
        self.assertNotIn("Traceback", log, log[:800])
        self.assertNotIn("BrokenPipeError", log, log[:800])


if __name__ == "__main__":
    unittest.main(verbosity=2)
