"""HTTP 服务契约回归测试：唯一 id、完整 usage、诚实错误率、REST 语义。

修复前的真实故障：24 个并发请求只有 12 个不同的 ``id``（取自
``n_requests`` 当前值），``usage`` 缺 prompt_tokens/total_tokens，
401/404/429 完全不进 error_rate（甚至能算出 >1 的错误率），
5xx 会把内部异常文本直接回给客户端。

只依赖标准库，不需要 pytest / requests。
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
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
KEY = "sk-service-contract"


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


class TestServiceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.auth = {"Authorization": f"Bearer {KEY}"}
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet",
             "--api-key", KEY, "--no-dynamic-batch"],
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
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()

    def _post(self, path, body, headers=None):
        return _req("POST", self.base + path, body,
                    {**self.auth, **(headers or {})})

    def _get(self, path, headers=None):
        return _req("GET", self.base + path,
                    headers={**self.auth, **(headers or {})})

    def test_concurrent_ids_are_unique(self):
        def go(_):
            code, body = self._post(
                "/v1/generate",
                {"prompt": "ROMEO: ", "max_new_tokens": 8})
            self.assertEqual(code, 200, body)
            return json.loads(body)["id"]
        with ThreadPoolExecutor(max_workers=12) as ex:
            ids = list(ex.map(go, range(24)))
        self.assertEqual(len(ids), 24)
        self.assertEqual(len(set(ids)), 24,
                         "并发响应 id 必须唯一，否则客户端无法按 id 追踪")
        self.assertTrue(all(x.startswith("gen-") for x in ids))

    def test_usage_is_complete(self):
        code, body = self._post(
            "/v1/generate", {"prompt": "ROMEO: ", "max_new_tokens": 8})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        u = d["usage"]
        self.assertEqual(u["prompt_chars"], 7)
        self.assertEqual(u["prompt_tokens"], 7)
        self.assertEqual(u["completion_tokens"], 8)
        self.assertEqual(u["total_tokens"], 15)
        self.assertEqual(u["total_tokens"],
                         u["prompt_tokens"] + u["completion_tokens"])

    def test_chat_completion_id_prefix(self):
        code, body = self._post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "ROMEO: "}],
             "max_new_tokens": 4})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertTrue(d["id"].startswith("chatcmpl-"))
        self.assertEqual(d["object"], "chat.completion")
        self.assertIn("total_tokens", d["usage"])

    def test_models_reports_engine_version_and_license(self):
        code, body = self._get("/v1/models")
        self.assertEqual(code, 200, body)
        m = json.loads(body)["data"][0]
        self.assertEqual(m["engine_version"], "0.1a0")
        self.assertEqual(m["license"], "LicenseRef-MITNC-1.0")

    def test_error_rate_includes_auth_and_404_and_stays_bounded(self):
        before = json.loads(self._get("/v1/metrics")[1])
        code, body = _req("GET", self.base + "/v1/models")
        self.assertEqual(code, 401, body)
        code, body = self._get("/v1/nope")
        self.assertEqual(code, 404, body)
        after = json.loads(self._get("/v1/metrics")[1])
        self.assertGreaterEqual(after["errors"], before["errors"] + 2)
        self.assertGreater(after["requests"], before["requests"])
        self.assertGreaterEqual(after["error_rate"], 0.0)
        self.assertLessEqual(after["error_rate"], 1.0)

    def test_delete_unknown_session_is_404(self):
        code, body = _req(
            "DELETE", self.base + "/v1/sessions/definitely-not-here",
            headers=self.auth)
        self.assertEqual(code, 404, body)
        self.assertIn("会话不存在", body)

    def test_delete_known_session_is_200(self):
        code, body = self._post("/v1/sessions", {})
        self.assertEqual(code, 200, body)
        sid = json.loads(body)["session_id"]
        code, body = _req("DELETE", self.base + "/v1/sessions/" + sid,
                          headers=self.auth)
        self.assertEqual(code, 200, body)
        self.assertEqual(json.loads(body)["deleted"], True)

    def test_errors_do_not_leak_internal_details(self):
        # 400 类错误给可操作原因，但不该出现 traceback / 文件路径
        code, body = self._post(
            "/v1/generate", {"prompt": "x", "max_new_tokens": "bad"})
        self.assertEqual(code, 400)
        self.assertNotIn("Traceback", body)
        self.assertNotIn("/data/workspace", body)
        self.assertIn("参数非法", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
