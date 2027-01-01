"""worker 池 sid_owner 粘性绑定生命周期回归测试。

修复前的真实故障（短 TTL 实测）：
- worker 侧会话随 TTL / LRU 消失，master 的 ``sid_owner`` 从不清理：
  TTL 0.5s、6 个会话全部过期后 ``/v1/sessions`` 为空，但
  ``/v1/metrics`` 的 ``sid_bindings`` 仍是 6（单调泄漏）。
- 超过 8192 时 ``bind`` 一刀切删掉前 4096 个（FIFO，可能含刚活跃的
  热会话），后续请求被轮询到错误 worker 而 404。
- worker 因 TTL/LRU 丢掉会话后返回 404，master 仍保留绑定，后续请求
  一直被送到错误 worker。

现在按最后访问时间惰性回收绑定、404 时解绑、DELETE 后解绑，且容量
上限不再牺牲活跃绑定的正确性。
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

from activamoe.workers import _PoolState  # noqa: E402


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


class TestPoolStateBindings(unittest.TestCase):
    def _state(self, ttl=0.2):
        return _PoolState([], "", 0, 0, session_ttl=ttl,
                          session_limit=64)

    def test_bind_owner_unbind(self):
        st = self._state()
        st.bind("s1", 0)
        st.bind("s2", 1)
        self.assertEqual(st.owner("s1"), 0)
        self.assertEqual(st.owner("s2"), 1)
        self.assertIsNone(st.owner("nope"))
        self.assertEqual(st.metrics()["sid_bindings"], 2)
        st.unbind("s1")
        self.assertIsNone(st.owner("s1"))
        self.assertEqual(st.metrics()["sid_bindings"], 1)

    def test_expired_bindings_are_pruned(self):
        st = self._state(ttl=0.15)
        st.bind("old", 0)
        # 回拨最后访问时间，模拟长期无请求
        with st.owner_lock:
            st.sid_seen["old"] = time.time() - 10
        self.assertIsNone(st.owner("new"))
        self.assertEqual(st.metrics()["sid_bindings"], 0)

    def test_active_binding_not_pruned(self):
        st = self._state(ttl=0.15)
        st.bind("hot", 0)
        time.sleep(0.25)
        # owner 命中会刷新 seen 并移到 LRU 末端
        self.assertEqual(st.owner("hot"), 0)
        self.assertEqual(st.metrics()["sid_bindings"], 1)
        st.bind("cold", 1)
        with st.owner_lock:
            st.sid_seen["cold"] = time.time() - 10
        self.assertEqual(st.owner("hot"), 0)
        self.assertEqual(st.metrics()["sid_bindings"], 1)

    def test_capacity_does_not_evict_live_bindings(self):
        st = self._state(ttl=600.0)
        st.MAX_BINDINGS = 8
        for i in range(20):
            st.bind(f"s{i}", i % 2)
        # 以前会一刀切删掉前 4096 个（这里即前 8 个），现在全部保留
        self.assertEqual(st.metrics()["sid_bindings"], 20)
        for i in range(20):
            self.assertEqual(st.owner(f"s{i}"), i % 2)

    def test_lru_order_and_expiry_of_oldest(self):
        st = self._state(ttl=600.0)
        for i in range(5):
            st.bind(f"s{i}", 0)
        st.owner("s0")                    # s0 变成最近访问
        with st.owner_lock:
            for i in range(1, 5):
                # 回拨要超过 bind_ttl（600+1 秒）
                st.sid_seen[f"s{i}"] = time.time() - 1000
        self.assertIsNone(st.owner("nope"))
        self.assertEqual(set(st.sid_owner), {"s0"})


class TestPoolBindingsHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(cls.port), "--quiet",
             "--workers", "2", "--session-ttl", "0.5",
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
        raise RuntimeError("worker 池未能启动")

    @classmethod
    def tearDownClass(cls):
        p = getattr(cls, "proc", None)
        if p and p.poll() is None:
            p.terminate()
            try: p.wait(timeout=15)
            except subprocess.TimeoutExpired: p.kill()

    def _metrics(self):
        return json.loads(_req("GET", self.base + "/v1/metrics")[1])

    def _new_session(self):
        code, body = _req("POST", self.base + "/v1/sessions", {})
        self.assertEqual(code, 200, body)
        return json.loads(body)["session_id"]

    def _generate(self, sid):
        return _req("POST", self.base + "/v1/generate",
                    {"session_id": sid, "prompt": "ROMEO: ",
                     "max_new_tokens": 4})

    def test_ttl_expiry_reclaims_bindings(self):
        before = self._metrics()["sid_bindings"]
        for _ in range(4):
            self._new_session()
        self.assertGreaterEqual(
            self._metrics()["sid_bindings"], before + 4)
        time.sleep(1.8)
        self.assertEqual(self._metrics()["sid_bindings"], 0,
                         "会话过期后 master 绑定必须回收")
        code, body = _req("GET", self.base + "/v1/sessions")
        self.assertEqual(code, 200)
        self.assertEqual(len(json.loads(body)["data"]), 0)

    def test_worker_404_unbinds(self):
        sid = self._new_session()
        self.assertEqual(self._metrics()["sid_bindings"], 1)
        time.sleep(0.7)          # worker TTL 已过，master bind_ttl 未过
        code, body = self._generate(sid)
        self.assertEqual(code, 404, body)
        self.assertIn("会话不存在或已过期", body)
        self.assertEqual(self._metrics()["sid_bindings"], 0,
                         "worker 404 后必须解绑")

    def test_delete_unbinds(self):
        sid = self._new_session()
        self.assertEqual(self._metrics()["sid_bindings"], 1)
        code, _ = _req("DELETE", self.base + "/v1/sessions/" + sid)
        self.assertEqual(code, 200)
        self.assertEqual(self._metrics()["sid_bindings"], 0)
        code, body = self._generate(sid)
        self.assertEqual(code, 404, body)

    def test_live_session_binding_survives(self):
        sid = self._new_session()
        for _ in range(3):
            time.sleep(0.25)
            code, body = self._generate(sid)
            self.assertEqual(code, 200, body)
            self.assertIn("session_id", json.loads(body))
        self.assertEqual(self._metrics()["sid_bindings"], 1,
                         "活跃会话不能被误回收")


if __name__ == "__main__":
    unittest.main(verbosity=2)
