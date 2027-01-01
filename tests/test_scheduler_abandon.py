"""调度器超时降级后不应白算已放弃请求的回归测试。

修复前的真实故障（库 API 实测）：
- DynamicBatcher.submit(timeout=0.02) 返回 None 降级后，runner 仍被调用、
  结果仍计进 stats["requests"]（实测 requests=1）；
- ContinuousScheduler.submit 超时后，那个没人等的请求仍被完整 decode
  到 max_new_tokens（n=64 时跑了 64 个 decode iteration），并计入
  completed / requests，白烧 CPU 且吞吐统计虚高。

现在两者都给任务打 abandoned 标记，调度器在各阶段剔除并计入
abandoned_dropped，不进成功统计；正常请求不受影响。
"""
from __future__ import annotations

import os
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "served_model")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from activamoe.batch import BatchEngine  # noqa: E402
from activamoe.continuous import ContinuousScheduler  # noqa: E402
from activamoe.dynamic import DynamicBatcher  # noqa: E402
from activamoe.runtime import ActivaMoE  # noqa: E402
from activamoe.sampling import SamplingParams  # noqa: E402


class TestDynamicAbandon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ActivaMoE.from_pretrained(MODEL)
        cls.be = BatchEngine(cls.m)
        cls.sp = SamplingParams()
        cls.calls = []

        def runner(prompts, n, sp, seeds):
            cls.calls.append(list(prompts))
            time.sleep(0.15)
            return list(cls.be.batch_generate(
                prompts, n, sp, seeds=seeds).results)

        cls.db = DynamicBatcher(runner, window_ms=1, max_batch=4)

    @classmethod
    def tearDownClass(cls):
        cls.db.stop()
        cls.m.close()

    def test_timeout_does_not_count_as_request(self):
        self.calls.clear()
        before = self.db.stats()
        r = self.db.submit("ROMEO: ", 8, self.sp, 7, timeout=0.02)
        self.assertIsNone(r, "超时必须降级返回 None")
        time.sleep(0.4)
        s = self.db.stats()
        self.assertEqual(s["fallback_timeouts"] - before["fallback_timeouts"], 1)
        self.assertEqual(s["abandoned_dropped"] - before["abandoned_dropped"], 1)
        self.assertEqual(s["requests"] - before["requests"], 0,
                         "已放弃的请求不能计入成功 requests")
        self.assertEqual(s["groups"] - before["groups"], 0)

    def test_normal_request_still_works(self):
        g = self.db.submit("ROMEO: ", 4, self.sp, 3, timeout=5.0)
        self.assertIsNotNone(g)
        self.assertEqual(g.text, "the ")
        self.assertEqual(len(g.tokens), 4)
        s = self.db.stats()
        self.assertEqual(s["requests"], 1)
        self.assertEqual(s["groups"], 1)
        self.assertTrue(s["merged_pct"] >= 0)
        self.assertIn("abandoned_dropped", s)


class TestContinuousAbandon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ActivaMoE.from_pretrained(MODEL)
        cls.sp = SamplingParams()
        cls.cs = ContinuousScheduler(
            cls.m, max_batch=4, join_window_ms=0.0)

    @classmethod
    def tearDownClass(cls):
        cls.cs.stop()
        cls.m.close()

    def test_timeout_does_not_decode_64_steps(self):
        before = self.cs.stats()
        r = self.cs.submit("ROMEO: ", 64, self.sp, 7, timeout=0.02)
        self.assertIsNone(r, "超时必须降级返回 None")
        time.sleep(0.4)
        s = self.cs.stats()
        self.assertEqual(s["fallback_timeouts"] - before["fallback_timeouts"], 1)
        self.assertEqual(s["abandoned_dropped"] - before["abandoned_dropped"], 1)
        self.assertEqual(s["completed"] - before["completed"], 0,
                         "已放弃的请求不能计入 completed")
        self.assertLess(s["iterations"] - before["iterations"], 64,
                        "不能把没人等的请求完整 decode 到 n=64")
        self.assertIn("abandoned_dropped", s)

    def test_normal_request_still_works(self):
        g = self.cs.submit("ROMEO: ", 4, self.sp, 3, timeout=10.0)
        self.assertIsNotNone(g)
        self.assertEqual(g.text, "the ")
        s = self.cs.stats()
        self.assertEqual(s["completed"], 1)
        self.assertGreater(s["decode_batches"], 0)

    def test_stats_semantics_unchanged(self):
        s = self.cs.stats()
        self.assertEqual(s["scheduler"], "continuous")
        self.assertEqual(s["requests"], s["completed"])
        self.assertIn("avg_decode_batch", s)
        self.assertIn("merged_pct", s)


if __name__ == "__main__":
    unittest.main(verbosity=2)
