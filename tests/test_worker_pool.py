"""多 worker 池与单进程服务的契约对齐回归测试。

修复前池路径（--workers > 1）与单进程行为不一致的实测缺陷：
- /v1/health 缺 version/license/新 features；/health 与 / 需鉴权、消耗限流
- DELETE 未知会话无条件返回 200 {"deleted": true}
- stream="false" 被 bool() 当 True，proxy 把 worker 的 400 JSON 当 SSE
  按行透传，跳过 Content-Length 并挂住线程，客户端可能收到错位内容
- requests 只算生成请求、errors 不覆盖 401/404/429，error_rate 失真
- shutdown() 不停 worker 子进程

启动一份 workers=2 的池供多个用例复用，避免反复拉起进程。
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
KEY = "sk-pool-contract"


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
            return (resp.status,
                    resp.headers.get("Content-Type", ""),
                    resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return (e.code, e.headers.get("Content-Type", ""),
                e.read().decode("utf-8", "replace"))


class TestWorkerPoolContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.auth = {"Authorization": f"Bearer {KEY}"}
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet",
             "--workers", "2", "--api-key", KEY,
             "--rate-limit", "1000", "--session-ttl", "5",
             "--session-limit", "8"],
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
        cls.tearDownClass()
        raise RuntimeError("worker 池未能启动")

    @classmethod
    def tearDownClass(cls):
        p = getattr(cls, "proc", None)
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)

    def _post(self, path, body, headers=None):
        return _req("POST", self.base + path, body,
                    {**self.auth, **(headers or {})})

    def _get(self, path, headers=None):
        return _req("GET", self.base + path,
                    headers={**self.auth, **(headers or {})})

    def test_health_matches_single_process_contract(self):
        code, _, body = _req("GET", self.base + "/v1/health")
        self.assertEqual(code, 200)
        d = json.loads(body)
        self.assertEqual(d["status"], "ok")
        self.assertEqual(d["mode"], "worker-pool")
        self.assertEqual(d["version"], "0.1a0")
        self.assertEqual(d["license"], "LicenseRef-MITNC-1.0")
        self.assertEqual(d["workers"], 2)
        self.assertIn("stop", d["features"])
        self.assertIn("eos_token_id", d["features"])

    def test_health_aliases_skip_auth(self):
        for path in ("/v1/health", "/health", "/"):
            with self.subTest(path=path):
                code, _, body = _req("GET", self.base + path)
                self.assertEqual(code, 200, body)
                self.assertIn('"status": "ok"', body)

    def test_auth_still_required_elsewhere(self):
        code, _, body = _req("GET", self.base + "/v1/models")
        self.assertEqual(code, 401, body)

    def test_delete_unknown_session_is_404(self):
        code, _, body = _req(
            "DELETE", self.base + "/v1/sessions/definitely-not-here",
            headers=self.auth)
        self.assertEqual(code, 404, body)
        self.assertIn("会话不存在", body)

    def test_session_create_bind_and_delete(self):
        code, _, body = self._post("/v1/sessions", {})
        self.assertEqual(code, 200, body)
        sid = json.loads(body)["session_id"]
        code, _, body = self._post(
            "/v1/generate",
            {"session_id": sid, "prompt": "ROMEO: ",
             "max_new_tokens": 4})
        self.assertEqual(code, 200, body)
        self.assertEqual(json.loads(body)["text"], "the ")
        code, _, body = _req("DELETE",
                             self.base + "/v1/sessions/" + sid,
                             headers=self.auth)
        self.assertEqual(code, 200, body)
        self.assertEqual(json.loads(body)["deleted"], True)

    def test_string_stream_bool_is_clean_400_json(self):
        code, ctype, body = self._post(
            "/v1/generate",
            {"prompt": "ROMEO: ", "max_new_tokens": 4,
             "stream": "false"})
        self.assertEqual(code, 400, body)
        self.assertIn("application/json", ctype)
        self.assertIn("stream 必须是布尔值", body)
        # 绝不能把 worker 的 400 JSON 当 SSE 透传
        self.assertNotIn("data: ", body)
        self.assertNotIn("[DONE]", body)

    def test_real_sse_still_streams(self):
        code, ctype, body = self._post(
            "/v1/generate",
            {"prompt": "ROMEO: ", "max_new_tokens": 4, "stream": True})
        self.assertEqual(code, 200)
        self.assertIn("text/event-stream", ctype)
        self.assertIn("data: [DONE]", body)

    def test_generate_and_eos_over_pool(self):
        code, _, body = self._post(
            "/v1/generate",
            {"prompt": "ROMEO: ", "max_new_tokens": 16,
             "eos_token_id": 1})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        self.assertEqual(d["text"], "the")
        self.assertEqual(d["finish_reason"], "stop")
        self.assertEqual(d["usage"]["total_tokens"],
                         d["usage"]["prompt_tokens"] +
                         d["usage"]["completion_tokens"])

    def test_session_options_reported(self):
        code, _, body = self._get("/v1/sessions")
        self.assertEqual(code, 200)
        d = json.loads(body)
        self.assertEqual(d["ttl_s"], 5.0)
        self.assertEqual(d["limit"], 8)
        self.assertEqual(d["workers"], 2)

    def test_metrics_count_all_requests_and_errors(self):
        before = json.loads(self._get("/v1/metrics")[2])
        _req("GET", self.base + "/v1/models")            # 401
        self._get("/v1/nope")                            # 404
        self._post("/v1/generate", {"prompt": "x",
                                    "max_new_tokens": -3})  # 400 (worker)
        after = json.loads(self._get("/v1/metrics")[2])
        self.assertGreaterEqual(after["requests"], before["requests"] + 3)
        self.assertGreaterEqual(after["errors"], before["errors"] + 3)
        self.assertLessEqual(after["error_rate"], 1.0)
        self.assertGreaterEqual(after["error_rate"], 0.0)

    def test_short_body_does_not_hang_pool(self):
        for _ in range(2):
            s = socket.create_connection(("127.0.0.1", self.port),
                                        timeout=5)
            s.sendall(
                b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                b"Content-Length: 100\r\n\r\n{\"prompt\":")
            s.close()
        time.sleep(0.3)
        code, _, body = self._post(
            "/v1/generate", {"prompt": "ROMEO: ", "max_new_tokens": 4})
        self.assertEqual(code, 200, body)
        self.assertEqual(json.loads(body)["text"], "the ")


class TestPoolEmbeddedShutdown(unittest.TestCase):
    def test_shutdown_stops_workers(self):
        from activamoe.workers import serve_pool
        old = {s: signal.getsignal(s)
               for s in (signal.SIGTERM, signal.SIGINT)}
        srv = None
        try:
            srv = serve_pool(MODEL, workers=2, port=_free_port(),
                             blocking=False, session_ttl=30)
            self.assertTrue(all(w.alive() for w in srv.state.workers))
            srv.shutdown()
            srv.server_close()
            for _ in range(40):
                if not any(w.alive() for w in srv.state.workers):
                    break
                time.sleep(0.05)
            self.assertFalse(any(w.alive() for w in srv.state.workers),
                             "shutdown 后不应留下 worker 子进程")
        finally:
            if srv is not None:
                for w in srv.state.workers:
                    try: w.stop(timeout=3)
                    except Exception: pass
            for s, h in old.items():
                try: signal.signal(s, h)
                except (ValueError, OSError): pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
