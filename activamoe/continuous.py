"""迭代级连续批处理调度器（iteration-level continuous batching）。

第七轮的 ``DynamicBatcher`` 是**静态批**：窗口内按相同生成参数分组，
一组请求同步跑完 ``n`` 步再拆回。两个硬限制：

- 不同 ``max_new_tokens`` 不能合组（分组 key 含 n）；
- 短请求必须陪长请求跑完，新请求不能中途插队。

这里改成真实服务端推理的形态：**每个 decode iteration 重新组批**。
调度器后台线程每步把当前所有活跃请求合成一个 MoE 分组批次跑一次，
达到各自 ``n`` 的请求立即出队返回，新提交的请求下一个 iteration
就能加入。不同长度的请求自然混批，短请求先走。

prefill 与 decode 分开调度（标准做法）：新任务先按位置批量 prefill，
再进 decode 池。一步前向直接复用 :meth:`BatchEngine._step_batch`，
每个任务长期持有自己的 KV states，所以数值路径与静态批完全同源。

等价性：贪心/采样都用**每任务独立 rng**（seed）；``_step_batch`` 的
B>1 GEMM 与逐行仍有 ~2e-6 浮点差，实测一致性见
``continuous_correctness.json``，不承诺 bit-identical。
"""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from .runtime import Generation
from .sampling import SamplingParams, sample
from .batch import BatchEngine


class _CTask:
    __slots__ = ("prompt", "n", "sp", "seed", "rng", "ids", "states",
                 "lg", "pos", "tokens", "recent", "ev", "result",
                 "error", "enqueued", "wait_ms", "decode_steps",
                 "abandoned")

    def __init__(self, prompt, n, sp, seed, ids):
        self.prompt = prompt
        self.n = n
        self.sp = sp
        self.seed = seed
        self.rng = np.random.default_rng(int(seed))
        self.ids = ids
        self.states = None
        self.lg = None
        self.pos = 0
        self.tokens = []
        self.recent = []
        self.ev = threading.Event()
        self.result = None
        self.error = None
        self.enqueued = time.perf_counter()
        self.wait_ms = 0.0
        self.decode_steps = 0
        self.abandoned = False


class ContinuousScheduler:
    """``submit(prompt, n, sp, seed) -> Generation | None``（超时降级）。"""

    def __init__(self, model, max_batch: int = 64,
                 max_new_tokens: int = 1024,
                 join_window_ms: float = 2.0,
                 max_join_window_ms: float = 20.0):
        self.m = model
        self.engine = BatchEngine(model)
        self.max_batch = max(2, int(max_batch))
        self.max_new_tokens = max(1, int(max_new_tokens))
        # 冷启动聚合窗口：scheduler 线程一旦开始连续 decode 会长期占 GIL，
        # 把「同时并发提交」却晚到几毫秒的请求饿住，导致它们作为第二波
        # 加入、iteration 数翻倍（实测 33 -> 66，wall 147 -> 1135 ms）。
        # 在第一波到达时短暂等待，把并发请求收齐再开跑。
        self.join_window = max(0.0, float(join_window_ms)) / 1000.0
        self.max_join_window = max(self.join_window,
                                   float(max_join_window_ms) / 1000.0)
        c = self.m.config
        self.W = c.max_position_embeddings
        self.D = self.m.dense
        self.cfg = c

        self._cv = threading.Condition()
        self._incoming = deque()
        self._active = []
        self._stop = False
        self._lock = threading.Lock()
        self._buf = bytearray(self.m.store.slot_bytes)
        self._acts = set()
        self._stats = {
            "enabled": True, "scheduler": "continuous",
            "max_batch": self.max_batch,
            "join_window_ms": self.join_window * 1000,
            "max_join_window_ms": self.max_join_window * 1000,
            "iterations": 0, "prefill_batches": 0,
            "decode_batches": 0, "prefill_rows": 0,
            "decode_rows": 0, "completed": 0,
            "max_decode_batch": 0, "batch_sizes": [],
            "fallback_timeouts": 0, "abandoned_dropped": 0,
            "exec_ms": 0.0,
            "wait_ms_total": 0.0, "prefill_ms": 0.0,
        }
        self._th = threading.Thread(target=self._loop,
                                    name="activamoe-continuous",
                                    daemon=True)
        self._th.start()

    # ---------------------------------------------------------------- 提交
    def submit(self, prompt: str, n: int, sp: SamplingParams, seed: int,
               timeout: float = 60.0):
        n = max(1, min(int(n), self.max_new_tokens))
        ids = self.m._ctx(prompt, n)
        t = _CTask(prompt, n, sp, seed, ids)
        t.states = {l: {"K": [], "V": []}
                    for l in range(self.cfg.L)}
        with self._cv:
            if self._stop:
                return None
            self._incoming.append(t)
            self._cv.notify()
        if not t.ev.wait(timeout):
            t.abandoned = True
            with self._cv:
                self._cv.notify()
            with self._lock:
                self._stats["fallback_timeouts"] += 1
            return None
        if t.error is not None:
            raise t.error
        return t.result

    # ---------------------------------------------------------------- 前向
    def _provider(self, token_local):
        return lambda l, e: self.m.store.get(l, e, token_local, self._buf)

    def _prefill(self, tasks):
        """按位置循环批量 prefill；每个任务拿到自己的初始 logits。"""
        D, W = self.D, self.W
        t0 = time.perf_counter()
        max_len = max(len(t.ids) for t in tasks)
        token_local = {}
        prov = self._provider(token_local)
        for j in range(max_len):
            active = [t for t in tasks if j < len(t.ids)]
            X = np.stack([
                D["tok_emb"][t.ids[j]] + D["pos_emb"][j % W]
                for t in active]).astype(np.float32)
            token_local.clear()
            lg = self.engine._step_batch(
                X, [t.states for t in active],
                np.zeros(len(active), np.int64), prov, self._acts)
            for r, t in enumerate(active):
                t.lg = lg[r]
            with self._lock:
                self._stats["prefill_rows"] += len(active)
        for t in tasks:
            t.pos = len(t.ids)
        with self._lock:
            self._stats["prefill_batches"] += 1
            self._stats["prefill_ms"] += (
                time.perf_counter() - t0) * 1000

    def _decode_one(self, active):
        """跑一个 decode iteration：采样 -> 完成出队 -> 一步 batched 前向。"""
        # 竞态：active 已从 _active 切片出来后客户端才超时降级
        active = [t for t in active if not t.abandoned]
        if not active:
            return []
        D, W = self.D, self.W
        B = len(active)
        LG = np.stack([t.lg for t in active])
        nxts = [int(sample(LG[i], t.sp, t.rng, t.recent))
                for i, t in enumerate(active)]

        done, remaining = [], []
        for i, t in enumerate(active):
            nxt = nxts[i]
            t.tokens.append(nxt)
            t.recent.append(nxt)
            if len(t.recent) > 4096:
                del t.recent[:-4096]
            t.decode_steps += 1
            t.pos += 1
            if len(t.tokens) >= t.n:
                done.append(t)
            else:
                remaining.append((t, nxt))

        if remaining:
            X = np.stack([
                D["tok_emb"][nxt] + D["pos_emb"][(t.pos - 1) % W]
                for t, nxt in remaining]).astype(np.float32)
            token_local = {}
            prov = self._provider(token_local)
            token_local.clear()
            lg = self.engine._step_batch(
                X, [t.states for t, _ in remaining],
                np.zeros(len(remaining), np.int64), prov, self._acts)
            for r, (t, _) in enumerate(remaining):
                t.lg = lg[r]

        with self._lock:
            st = self._stats
            st["decode_batches"] += 1
            st["decode_rows"] += B
            st["max_decode_batch"] = max(st["max_decode_batch"], B)
            st["batch_sizes"].append(B)
        return done

    def _finish(self, t):
        if t.abandoned:
            return
        t.result = Generation(
            text=self.m.decode(t.tokens), tokens=list(t.tokens),
            prompt=t.prompt,
            stats={"backend": self.m.store.backend,
                   "scheduler": "continuous",
                   "tokens": len(t.tokens),
                   "decode_steps": t.decode_steps,
                   "activated_unique": len(self._acts)})
        t.ev.set()

    # ---------------------------------------------------------------- 循环
    def _drop_abandoned_locked(self):
        """调用方必须持有 ``_cv``：清掉已超时降级的任务并记账。

        不清理的话，submit 已经降级返回 None，调度器仍会把这些没人等的
        请求完整 decode 到 max_new_tokens（实测 64 步），白烧 CPU 还把
        它们计入 completed / requests，吞吐统计虚高。
        """
        live_in = deque(t for t in self._incoming if not t.abandoned)
        live_act = [t for t in self._active if not t.abandoned]
        dropped = ((len(self._incoming) - len(live_in))
                   + (len(self._active) - len(live_act)))
        for coll in (self._incoming, self._active):
            for t in coll:
                if t.abandoned:
                    t.ev.set()
        self._incoming, self._active = live_in, live_act
        if dropped:
            with self._lock:
                self._stats["abandoned_dropped"] += dropped

    def _loop(self):
        while True:
            with self._cv:
                while (not self._incoming and not self._active
                       and not self._stop):
                    self._cv.wait()
                if self._stop:
                    break
                self._drop_abandoned_locked()
                if not self._incoming and not self._active:
                    continue
                cold = not self._active
                new = []
                while self._incoming and len(new) < self.max_batch:
                    new.append(self._incoming.popleft())
                # 冷启动聚合：每收到一个请求就重置「静默期」，直到安静
                # join_window 才开跑；硬上限防止持续流量下无限等待。
                # wait 会释放 GIL，让同一波并发请求都能提交进来。
                if cold and new and self.join_window > 0:
                    deadline = time.perf_counter() + self.join_window
                    hard = time.perf_counter() + self.max_join_window
                    while len(new) < self.max_batch:
                        rem = deadline - time.perf_counter()
                        if rem <= 0 or time.perf_counter() >= hard:
                            break
                        self._cv.wait(min(rem, max(
                            0.0, hard - time.perf_counter())))
                        added = False
                        while (self._incoming
                               and len(new) < self.max_batch):
                            new.append(self._incoming.popleft())
                            added = True
                        if added:
                            deadline = (time.perf_counter()
                                        + self.join_window)
            # join_window 期间可能刚好超时降级
            new = [t for t in new if not t.abandoned]
            t_start = time.perf_counter()
            active = []
            try:
                # 1) 新请求批量 prefill 后进入活跃池（下一 iteration 可 decode）
                if new:
                    for t in new:
                        t.wait_ms = (t_start - t.enqueued) * 1000
                    self._prefill(new)
                    with self._cv:
                        self._active.extend(new)
                # 2) 取本 iteration 的 decode 批次
                with self._cv:
                    active = self._active[:self.max_batch]
                    self._active = self._active[self.max_batch:]
                if active:
                    done = self._decode_one(active)
                    dropped = [t for t in active if t.abandoned]
                    if dropped:
                        with self._lock:
                            self._stats["abandoned_dropped"] += len(dropped)
                    # 未完成的放回队首，下个 iteration 继续
                    with self._cv:
                        self._active = [t for t in active
                                        if t not in done
                                        and not t.abandoned] + self._active
                    for t in done:
                        self._finish(t)
                        with self._lock:
                            self._stats["completed"] += 1
                            self._stats["wait_ms_total"] += t.wait_ms
                if new or active:
                    with self._lock:
                        self._stats["iterations"] += 1
                        self._stats["exec_ms"] += (
                            time.perf_counter() - t_start) * 1000
                # 主动让出 GIL：否则连续 decode 会把新到的 HTTP 请求线程
                # 饿住，使它们只能作为下一波加入，iteration 数翻倍
                time.sleep(0.0002)
            except Exception as e:
                # 整批失败：逐个报错，避免请求永久挂住
                for t in active:
                    t.error = e
                    t.ev.set()
                with self._cv:
                    left = list(self._incoming) + list(self._active)
                    self._incoming.clear()
                    self._active = []
                for t in left:
                    t.error = e
                    t.ev.set()

    # ---------------------------------------------------------------- 统计
    def stats(self):
        with self._lock:
            s = dict(self._stats)
        sizes = s.pop("batch_sizes", [])
        s["avg_decode_batch"] = (round(sum(sizes) / max(len(sizes), 1), 2))
        s["avg_wait_ms"] = round(
            s.pop("wait_ms_total", 0.0) / max(s["completed"], 1), 2)
        s["avg_iteration_ms"] = round(
            s["exec_ms"] / max(s["iterations"], 1), 2)
        # 兼容 DynamicBatcher 的字段名，便于 metrics 统一展示
        s.setdefault("groups", s["decode_batches"])
        s.setdefault("requests", s["completed"])
        s["merged_pct"] = round(100 * (1 - s["decode_batches"]
                                       / max(s["decode_rows"], 1)), 2)
        e = self.engine.stats
        eg, nv = e["expert_gemms"], e["naive_gemms"]
        s["expert_gemms"] = eg
        s["naive_gemms"] = nv
        s["gemm_saved_pct"] = round(100 * (1 - eg / max(nv, 1)), 2)
        s["note"] = ("continuous 的 groups=decode iteration 数，"
                     "与 dynamic 的「请求组」语义不同")
        return s

    def stop(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()
            left = list(self._incoming) + list(self._active)
            self._incoming.clear()
            self._active = []
        for t in left:
            t.error = RuntimeError("调度器已停止")
            t.ev.set()
