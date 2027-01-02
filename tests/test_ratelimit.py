"""滑动窗口限流器：高基数 IP 下不能绕过限流，也不能刷新活跃 IP 额度。

修复前的真实故障（实测 --rate-limit 2 --trust-proxy，灌 4096 个活跃 IP）：
- 单进程 server._gate 先 ``setdefault(ip, deque())`` 再在桶数 > 4096
  时清理；清理条件 ``not bucket[k]`` 恰好命中刚创建的当前 IP，把它
  pop 掉，随后 append 写进孤儿 deque。全新 IP 连发 3 次全是 200。
- 池 _PoolState.gate 的 ``list(dict)[:2048]`` 按插入顺序一刀切，
  活跃 IP 只要插得早就被抹掉历史：第 4097 个新 IP 触发清理后，
  老 IP 连发两次都 200（本应 429）。

现在单进程与池共用 SlidingWindowLimiter：LRU + 按最后访问时间回收 +
容量满时拒绝新键（over_capacity 可观测），绝不淘汰活跃桶。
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

from activamoe.ratelimit import SlidingWindowLimiter  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(port, extra=()):
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", MODEL, "--port", str(port), "--quiet",
           "--rate-limit", "2", "--trust-proxy", *extra]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if urllib.request.urlopen(base + "/live", timeout=1).status == 200:
                return p, base
        except Exception:
            pass
        if p.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError("服务未能启动")


def _stop(p):
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill()


def _models(base, ip):
    r = urllib.request.Request(
        base + "/v1/models", headers={"X-Forwarded-For": ip})
    try:
        with urllib.request.urlopen(r, timeout=10) as x:
            return x.status, dict(x.headers)
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers)


class TestLimiterUnit(unittest.TestCase):
    def test_basic_window_and_retry_after(self):
        lim = SlidingWindowLimiter(2)
        t = 1000.0
        self.assertEqual(lim.check("a", t), (True, 0))
        self.assertEqual(lim.check("a", t + 1), (True, 0))
        ok, ra = lim.check("a", t + 2)
        self.assertFalse(ok)
        self.assertGreaterEqual(ra, 1)
        self.assertLessEqual(ra, 60)
        # 越过 60s 窗口后恢复
        self.assertEqual(lim.check("a", t + 62), (True, 0))
        self.assertEqual(lim.check("b", t + 2), (True, 0),
                         "不同键独立")

    def test_limit_zero_is_passthrough(self):
        lim = SlidingWindowLimiter(0)
        self.assertEqual(lim.check("a"), (True, 0))
        self.assertEqual(lim.stats()["tracked_keys"], 0)

    def test_idle_reclaim_uses_last_seen_not_last_allowed(self):
        """持续被 429 的键也算活跃，不能按空闲提前回收。"""
        lim = SlidingWindowLimiter(1, idle_ttl=10)
        t = 1000.0
        self.assertEqual(lim.check("a", t), (True, 0))
        for i in range(1, 9):
            self.assertFalse(lim.check("a", t + i)[0])
        self.assertEqual(lim.stats()["tracked_keys"], 1)
        self.assertEqual(lim.stats()["evictions"], 0)
        # 最后一次访问后超过 idle_ttl 才回收
        self.assertEqual(lim.check("a", t + 25), (True, 0))
        self.assertEqual(lim.stats()["evictions"], 1)

    def test_capacity_never_evicts_active_buckets(self):
        """核心回归：容量满时拒绝新键，而不是淘汰活跃桶。"""
        lim = SlidingWindowLimiter(2, max_keys=3, idle_ttl=120)
        t = 1000.0
        for k in "abc":
            self.assertTrue(lim.check(k, t)[0])
            self.assertTrue(lim.check(k, t + 1)[0])
        # 三个键都活跃，新键必须被拒且不动任何已有桶
        ok, ra = lim.check("d", t + 2)
        self.assertFalse(ok)
        self.assertGreaterEqual(ra, 1)
        st = lim.stats()
        self.assertEqual(st["tracked_keys"], 3)
        self.assertEqual(st["over_capacity"], 1)
        self.assertEqual(st["evictions"], 0)
        # 老键额度没有因为新键到来被刷新
        self.assertFalse(lim.check("a", t + 3)[0])
        self.assertFalse(lim.check("b", t + 3)[0])
        # 反复访问仍不能凭空获得额度（无孤儿 deque）
        for i in range(5):
            self.assertFalse(lim.check("d", t + 3 + i)[0])
        self.assertEqual(lim.stats()["tracked_keys"], 3)

    def test_lru_order_keeps_hot_key_alive(self):
        lim = SlidingWindowLimiter(3, max_keys=3, idle_ttl=30)
        t = 1000.0
        for k in "abc":
            lim.check(k, t)
        # a 持续活跃；b/c 空闲过期后 a 仍应保有原来的计数
        for i in range(1, 20):
            lim.check("a", t + i)
        self.assertEqual(lim.check("a", t + 20)[0], False)
        self.assertEqual(lim.stats()["over_capacity"], 0)
        self.assertGreaterEqual(lim.stats()["tracked_keys"], 1)

    def test_stats_do_not_leak_ip(self):
        lim = SlidingWindowLimiter(2)
        lim.check("203.0.113.77")
        self.assertNotIn("203.0.113.77", json.dumps(lim.stats()))


class TestHttpIntegration(unittest.TestCase):
    def _check(self, p, base):
        try:
            # 同一 IP 第 3 次必 429 且带 Retry-After
            c1, _ = _models(base, "203.0.113.1")
            c2, _ = _models(base, "203.0.113.1")
            c3, h3 = _models(base, "203.0.113.1")
            self.assertEqual([c1, c2, c3], [200, 200, 429])
            ra = h3.get("Retry-After") or h3.get("retry-after")
            self.assertIsNotNone(ra)
            self.assertGreaterEqual(int(ra), 1)
            # 不同 IP 独立额度
            self.assertEqual(_models(base, "203.0.113.2")[0], 200)
            # 探活不消耗额度
            for _ in range(5):
                self.assertEqual(urllib.request.urlopen(
                    base + "/live", timeout=5).status, 200)
            self.assertEqual(_models(base, "203.0.113.2")[0], 200)
            # 限流状态可排障，且不含 IP 字面量
            m = json.load(urllib.request.urlopen(
                base + "/v1/metrics", timeout=5))
            rl = m["rate_limit"]
            self.assertEqual(rl["limit"], 2)
            self.assertGreaterEqual(rl["tracked_keys"], 2)
            self.assertNotIn("203.0.113", json.dumps(rl))
        finally:
            _stop(p)

    def test_single_process(self):
        port = _free_port()
        self._check(*_start(port))

    def test_pool(self):
        port = _free_port()
        self._check(*_start(port, ("--workers", "2")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
