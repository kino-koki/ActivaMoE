"""会话流式生命周期：长流续期、取消后状态一致、锁立即释放。

修复前的真实故障（实测）：
- 慢客户端的 SSE 生成可持续数秒，但 session_stream 只在开头调一次
  _get_session 刷新 last_used / LRU 位置。期间任何 create_session 或
  list_sessions 触发 _prune_sessions_locked，都会按 TTL 把正在生成的
  会话回收、或按 session_limit 从 LRU 最旧端淘汰。实测 --session-ttl 1
  --session-limit 2 下，流还没结束 sid 就已从 /v1/sessions 消失，续写
  必然 404。
- decode 循环把 sess["recent"].append(nxt) 放在 yield 之前。客户端断连
  时 generator 在 yield 处被 close，那个「算了但没发出」的 token 已经
  影响重复惩罚，KV/pos 里却没有它 —— 会话状态与客户端所见历史分叉。
- _stream 取消时只是丢弃 generator 引用，依赖 GC 才退出
  `with sess["lock"]`，同会话的下一个请求要等解释器回收才能拿到锁。

现在：_touch_session 在 prefill/decode 每一步刷新空闲时间与 LRU 位置；
recent / pos / lg 一起在 yield 之后推进；_stream 所有路径 finally
显式 it.close()；池 proxy 的 SSE 循环每 16 行给 master 绑定续期。
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.runtime import ActivaMoE  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _get(url, timeout=10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(base, path, obj, timeout=20):
    r = urllib.request.Request(
        base + path, data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as x:
            return x.status, json.load(x)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _sids(base):
    return [x["id"] for x in json.loads(
        _get(base + "/v1/sessions")[1])["data"]]


class TestStreamStateConsistency(unittest.TestCase):
    """generator 在任何时刻被 close，recent / pos / KV 必须同步。"""

    def setUp(self):
        self.m = ActivaMoE.from_pretrained(MODEL, backend="mmap")

    def tearDown(self):
        self.m.close()

    def test_close_mid_stream_leaves_no_phantom_token(self):
        sid = self.m.create_session()
        prompt = "ROMEO: "
        prompt_len = len(self.m.encode(prompt))
        it, _ = self.m.session_stream(sid, prompt, max_new_tokens=64)
        seen = []
        for i, ch in enumerate(it):
            seen.append(ch.token)
            if i == 2:
                break
        it.close()
        sess = self.m._get_session(sid)
        # append 在 yield 之后：断连时「算了没发」的第 3 个 token
        # 既不进 recent，也不进 KV/pos
        self.assertEqual(len(seen), 3)
        self.assertEqual(len(sess["recent"]), 2, sess["recent"])
        self.assertEqual(sess["pos"], prompt_len + 2)
        self.assertEqual(len(sess["kv"][0]["K"]), sess["pos"])
        self.assertEqual(sess["recent"], seen[:2])

    def test_full_stream_keeps_repetition_equivalence(self):
        """移动 append 位置不改变正常逐 token 等价性。"""
        sid = self.m.create_session()
        it, done = self.m.session_stream(sid, "ROMEO: ", max_new_tokens=24)
        toks = [c.token for c in it]
        st = done()
        sess = self.m._get_session(sid)
        self.assertEqual(len(toks), 24)
        self.assertEqual(sess["recent"][-24:], toks)
        self.assertIn("finish_reason", st)
        ref = self.m.session_generate(sid, "", max_new_tokens=4)
        self.assertEqual(len(ref.tokens), 4)

    def test_active_stream_survives_ttl_prune(self):
        """慢速迭代 generator 时，别处的 prune 不能回收活跃会话。"""
        self.m.session_ttl = 0.2
        sid = self.m.create_session()
        it, _ = self.m.session_stream(sid, "ROMEO: ", max_new_tokens=32)
        try:
            for i, ch in enumerate(it):
                time.sleep(0.05)          # 拉长流，累计远超 TTL
                self.m.list_sessions()    # 模拟其它请求触发 prune
                if i >= 7:
                    break
            self.assertIn(sid, [x["id"] for x in self.m.list_sessions()],
                          "正在生成的会话被 TTL 回收")
        finally:
            it.close()

    def test_active_stream_survives_lru_pressure(self):
        """generator 持续 touch 时，新建会话不能把活跃会话挤出 LRU。"""
        self.m.session_limit = 2
        sid = self.m.create_session()
        it, _ = self.m.session_stream(sid, "ROMEO: ", max_new_tokens=32)
        try:
            for i, ch in enumerate(it):
                self.m.create_session()
                if i >= 7:
                    break
            self.assertIn(sid, [x["id"] for x in self.m.list_sessions()],
                          "活跃流式会话被 LRU 淘汰")
        finally:
            it.close()

    def test_active_generation_is_immune_to_ttl_and_lru(self):
        """网络背压卡住 _iter 时，active 计数比 last_used 更可靠。"""
        self.m.session_ttl = 0.2
        self.m.session_limit = 2
        sid = self.m.create_session()
        sess = self.m._get_session(sid)
        sess["active"] = 1                 # 模拟正在生成、写被背压阻塞
        try:
            time.sleep(0.3)                # 远超 TTL
            self.assertIn(sid, [x["id"] for x in self.m.list_sessions()],
                          "活跃会话被 TTL 回收")
            for _ in range(3):             # LRU 压力
                self.m.create_session()
            self.assertIn(sid, [x["id"] for x in self.m.list_sessions()],
                          "活跃会话被 LRU 淘汰")
            self.assertTrue([x["active"] for x in self.m.list_sessions()
                             if x["id"] == sid][0])
        finally:
            sess["active"] = 0
        time.sleep(0.25)
        self.assertNotIn(sid, [x["id"] for x in self.m.list_sessions()],
                         "活跃结束后应恢复按 TTL 回收")

    def test_active_counter_released_on_generator_close(self):
        sid = self.m.create_session()
        it, _ = self.m.session_stream(sid, "ROMEO: ", max_new_tokens=32)
        sess = self.m._get_session(sid)
        self.assertEqual(sess["active"], 0, "generator 未迭代不该占活跃")
        next(it)
        self.assertEqual(sess["active"], 1)
        it.close()
        self.assertEqual(sess["active"], 0,
                         "断连/close 必须释放活跃计数")

    def test_touch_session_refreshes_idle_and_lru(self):
        sid = self.m.create_session()
        sess = self.m._get_session(sid)
        sess["last_used"] -= 10.0
        self.assertTrue(self.m._touch_session(sess))
        self.assertLess(time.time() - sess["last_used"], 1.0)
        # 被淘汰后不能靠 touch 复活
        self.m.close_session(sid)
        self.assertFalse(self.m._touch_session(sess))


class TestHTTPLongStreamKeepalive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        port = _free_port()
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "activamoe.cli", "serve",
             "--model", MODEL, "--port", str(port), "--quiet",
             "--session-ttl", "5", "--session-limit", "2"],
            cwd=ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        cls.base = f"http://127.0.0.1:{port}"
        cls.port = port
        for _ in range(120):
            try:
                if _get(cls.base + "/live", 1)[0] == 200:
                    break
            except Exception:
                pass
            if cls.proc.poll() is not None:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("服务未能启动")

    @classmethod
    def tearDownClass(cls):
        if cls.proc.poll() is None:
            cls.proc.terminate()
            try: cls.proc.wait(timeout=30)
            except subprocess.TimeoutExpired: cls.proc.kill()

    def test_stream_survives_ttl_and_lru_pressure(self):
        code, r = _post(self.base, "/v1/sessions", {"seed": 0})
        self.assertEqual(code, 200)
        sid = r["session_id"]
        body = json.dumps({"prompt": "ROMEO: ",
                           "max_new_tokens": 1024,
                           "stream": True,
                           "session_id": sid}).encode()
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
        s.connect(("127.0.0.1", self.port))
        s.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                  b"Content-Type: application/json\r\nContent-Length: "
                  + str(len(body)).encode() + b"\r\n\r\n" + body)
        f = s.makefile("rb")
        self.assertIn(b"200", f.readline())

        def slow():
            for _ in range(20):
                if not f.readline():
                    break
                time.sleep(0.1)

        t = threading.Thread(target=slow)
        t.start()
        try:
            time.sleep(0.3)
            self.assertIn(sid, _sids(self.base),
                          "流式生成期间会话不能被 TTL 回收")
            # 制造 LRU 压力：limit=2，新建两个会话
            for _ in range(2):
                _post(self.base, "/v1/sessions", {"seed": 0})
            self.assertIn(sid, _sids(self.base),
                          "活跃流式会话不能被 LRU 淘汰")
        finally:
            t.join(timeout=8)
            f.close()
            s.close()
        code, r = _post(self.base, "/v1/generate",
                        {"prompt": "", "max_new_tokens": 4,
                         "session_id": sid})
        self.assertEqual(code, 200, r)

    def test_cancel_releases_session_lock_immediately(self):
        """断连后同 sid 的下一个请求不能被 generator 的锁卡住。"""
        code, r = _post(self.base, "/v1/sessions", {"seed": 0})
        sid = r["session_id"]
        body = json.dumps({"prompt": "ROMEO: ",
                           "max_new_tokens": 1024,
                           "stream": True,
                           "session_id": sid}).encode()
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\n"
                  b"Content-Type: application/json\r\nContent-Length: "
                  + str(len(body)).encode() + b"\r\n\r\n" + body)
        f = s.makefile("rb")
        for _ in range(12):
            f.readline()
        f.close()
        s.close()
        t0 = time.perf_counter()
        code, r = _post(self.base, "/v1/generate",
                        {"prompt": "x", "max_new_tokens": 3,
                         "session_id": sid}, timeout=4)
        self.assertLess(time.perf_counter() - t0, 2.0,
                        "会话锁未在取消时立即释放")
        self.assertEqual(code, 200, r)


if __name__ == "__main__":
    unittest.main(verbosity=2)
