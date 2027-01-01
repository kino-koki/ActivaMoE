"""会话生命周期、配置快速失败、优雅关闭的回归测试。

修复前的真实故障：
- session_ttl 只在 create_session 里顺带清理，_get_session 不检查，
  过期会话仍可生成并「复活」；/v1/sessions 报出的 ttl_s 是假的。
- session_ttl / session_limit 无法从 CLI 配置。
- runtime_config.json 缺字段时 int(None) 抛 TypeError，CLI 直接打
  一屏 traceback；vocab_size 与 chars 不一致等配置错误要到前向才炸。
- shutdown() 不停调度器线程，嵌入式用法泄漏 daemon 线程。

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
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.runtime import ActivaMoE, ModelConfig  # noqa: E402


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


class TestSessionLifecycle(unittest.TestCase):
    def setUp(self):
        self.m = ActivaMoE.from_pretrained(MODEL)
        self.m.session_ttl = 0.4

    def tearDown(self):
        self.m.close()

    def test_idle_session_expires_without_new_creation(self):
        sid = self.m.create_session()
        self.assertEqual(len(self.m.list_sessions()), 1)
        time.sleep(0.6)
        self.assertEqual(self.m.list_sessions(), [])
        with self.assertRaises(KeyError):
            self.m._get_session(sid)
        with self.assertRaises(KeyError):
            self.m.session_generate(sid, "ROMEO: ", 4)

    def test_access_renews_idle_ttl(self):
        sid = self.m.create_session()
        time.sleep(0.25)
        self.m._get_session(sid)
        time.sleep(0.25)
        self.assertEqual([x["id"] for x in self.m.list_sessions()], [sid])
        g = self.m.session_generate(sid, "ROMEO: ", 4)
        self.assertEqual(len(g.tokens), 4)

    def test_session_limit_is_lru(self):
        self.m.session_limit = 3
        ids = [self.m.create_session() for _ in range(5)]
        live = [x["id"] for x in self.m.list_sessions()]
        self.assertEqual(len(live), 3)
        self.assertEqual(live, ids[-3:])


class TestConfigValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = json.load(open(os.path.join(MODEL,
                                               "runtime_config.json"),
                                  encoding="utf-8"))

    def tearDown(self):
        self.tmp.cleanup()

    def _load(self, mut):
        d = json.loads(json.dumps(self.base))
        mut(d)
        p = os.path.join(self.tmp.name, "runtime_config.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f)
        return p

    def test_valid_config_still_loads(self):
        cfg = ModelConfig.load(self._load(lambda d: None))
        self.assertEqual(cfg.vocab_size, len(cfg.chars))
        self.assertEqual(cfg.eos_token_id, ())

    def test_missing_field_names_the_field_and_alias(self):
        p = self._load(lambda d: d.pop("hidden_size"))
        with self.assertRaises(ValueError) as cm:
            ModelConfig.load(p)
        self.assertIn("hidden_size", str(cm.exception))
        self.assertIn("d_model", str(cm.exception))

    def test_consistency_checks(self):
        cases = [
            (lambda d: d.update(vocab_size=999), "不一致"),
            (lambda d: d.update(num_experts_per_tok=99), "大于"),
            (lambda d: d.update(chars=d["chars"] + [d["chars"][0]]),
             "重复字符"),
            (lambda d: d.update(eos_token_id=[999]), "超出 vocab_size"),
            (lambda d: d.update(num_hidden_layers=0), "正整数"),
            (lambda d: d.update(chars=[]), "单字符数组"),
        ]
        for mut, hint in cases:
            with self.subTest(hint=hint):
                with self.assertRaises(ValueError) as cm:
                    ModelConfig.load(self._load(mut))
                self.assertIn(hint, str(cm.exception))

    def test_cli_reports_actionable_error_not_traceback(self):
        d = os.path.join(self.tmp.name, "model")
        os.makedirs(d)
        p = os.path.join(d, "runtime_config.json")
        cfg = json.loads(json.dumps(self.base))
        cfg.pop("hidden_size")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        for cmd, extra in (("serve", ("--port", str(_free_port()))),
                           ("info", ())):
            with self.subTest(cmd=cmd):
                r = _cli(cmd, "--model", d, *extra)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertIn("缺少必需字段 hidden_size", r.stderr)

    def test_cli_rejects_bad_session_options(self):
        for args, hint in ((("--session-ttl", "0"), "--session-ttl"),
                           (("--session-limit", "0"), "--session-limit")):
            with self.subTest(args=args):
                r = _cli("serve", "--model", MODEL,
                         "--port", str(_free_port()), *args)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertIn(hint, r.stderr)


class TestHTTPSessionOptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet",
             "--session-ttl", "0.5", "--session-limit", "3"],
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

    def test_reported_options_match_behavior(self):
        code, body = _req("GET", self.base + "/v1/sessions")
        self.assertEqual(code, 200)
        d = json.loads(body)
        self.assertEqual(d["ttl_s"], 0.5)
        self.assertEqual(d["limit"], 3)

    def test_expired_session_is_404_with_clean_message(self):
        code, body = _req("POST", self.base + "/v1/sessions", {})
        self.assertEqual(code, 200, body)
        sid = json.loads(body)["session_id"]
        time.sleep(0.8)
        code, body = _req("GET", self.base + "/v1/sessions")
        self.assertEqual(json.loads(body)["data"], [])
        code, body = _req("POST", self.base + "/v1/generate",
                          {"session_id": sid, "max_new_tokens": 4})
        self.assertEqual(code, 404, body)
        msg = json.loads(body)["error"]["message"]
        self.assertIn("会话不存在或已过期", msg)
        self.assertNotIn("'", msg)  # 不应带 KeyError 的引号

    def test_session_limit_enforced_over_http(self):
        for _ in range(5):
            code, body = _req("POST", self.base + "/v1/sessions", {})
            self.assertEqual(code, 200, body)
        code, body = _req("GET", self.base + "/v1/sessions")
        self.assertEqual(len(json.loads(body)["data"]), 3)


class TestGracefulShutdown(unittest.TestCase):
    def test_shutdown_stops_scheduler_thread(self):
        from activamoe.server import serve
        m = ActivaMoE.from_pretrained(MODEL)
        srv = serve(m, port=0, blocking=False)
        try:
            db = srv.dynamic_batch
            self.assertIsNotNone(db)
            self.assertTrue(db._th.is_alive())
            srv.shutdown()
            srv.server_close()
            for _ in range(30):
                if not db._th.is_alive():
                    break
                time.sleep(0.05)
            self.assertFalse(db._th.is_alive(),
                             "shutdown 后调度器线程应停止")
            self.assertTrue(db._stop)
        finally:
            m.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
