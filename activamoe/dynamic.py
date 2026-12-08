"""透明自动攒批：把短时间窗口内到达的独立单请求自动合成一个 MoE 批次。

前六轮只有显式 ``/v1/batch_generate``，真实流量仍是一个个请求各自
跑前向。这里在服务端内部把「无状态 / 非流式 / 非会话」的多个
``/v1/generate`` 按相同生成参数分组，交给 ``BatchEngine`` 跑一次，
再把结果拆回各请求。对客户端完全透明：仍是单请求单响应。

等价性关键：每个任务带自己的 seed，批内核用 ``seeds`` 走逐请求
独立 rng（见 :mod:`activamoe.batch`），所以 **greedy 与随机采样
都与逐请求逐 token 一致**；不同 seed、不同采样参数不会混到一组。

代价：单请求要多等一个攒批窗口（默认 4 ms），这是 continuous
batching 的固有延迟换吞吐，不藏。
"""
from __future__ import annotations

import threading
import time
from collections import deque

from .sampling import SamplingParams


class _Task:
    __slots__ = ("prompt", "n", "sp", "seed", "key", "ev",
                 "result", "error", "enqueued", "wait_ms")

    def __init__(self, prompt, n, sp, seed):
        self.prompt = prompt
        self.n = n
        self.sp = sp
        self.seed = seed
        # seed 不入分组键：逐请求独立 rng，seed 不同也能安全合并
        self.key = (n, sp.temperature, sp.top_k, sp.top_p,
                    sp.repetition_penalty, sp.repetition_window)
        self.ev = threading.Event()
        self.result = None
        self.error = None
        self.enqueued = time.perf_counter()
        self.wait_ms = 0.0


class DynamicBatcher:
    """``runner(prompts, n, sp, seeds) -> list[Generation]``。"""

    def __init__(self, runner, window_ms: float = 4.0,
                 max_batch: int = 32):
        self.runner = runner
        self.window = max(0.1, float(window_ms)) / 1000.0
        self.max_batch = max(2, int(max_batch))
        self._cv = threading.Condition()
        self._tasks = deque()
        self._lock = threading.Lock()
        self._stop = False
        self._stats = {
            "enabled": True, "window_ms": window_ms,
            "max_batch": max_batch,
            "groups": 0, "requests": 0, "max_group": 0,
            "single_groups": 0, "exec_ms": 0.0, "wait_ms_total": 0.0,
            "fallback_timeouts": 0,
        }
        self._th = threading.Thread(target=self._loop,
                                    name="activamoe-dynbatch",
                                    daemon=True)
        self._th.start()

    # ---------------------------------------------------------------- 提交
    def submit(self, prompt: str, n: int,
               sp: SamplingParams, seed: int, timeout: float = 30.0):
        """阻塞到本请求所在的批次算完；返回 Generation 或 None（降级）。"""
        t = _Task(prompt, n, sp, seed)
        with self._cv:
            if self._stop:
                return None
            self._tasks.append(t)
            self._cv.notify()
        if not t.ev.wait(timeout):
            with self._lock:
                self._stats["fallback_timeouts"] += 1
            return None            # 降级：调用方走原逐请求路径
        if t.error is not None:
            raise t.error
        return t.result

    # ---------------------------------------------------------------- 循环
    def _loop(self):
        while True:
            with self._cv:
                while not self._tasks and not self._stop:
                    self._cv.wait()
                if self._stop:
                    break
                first = self._tasks.popleft()
                key = first.key
                group = [first]
                deadline = time.perf_counter() + self.window
                while len(group) < self.max_batch:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    self._cv.wait(rem)
                    # 摘出同 key 的任务；异 key 留到下一轮当组长
                    kept = deque()
                    while self._tasks:
                        x = self._tasks.popleft()
                        if x.key == key and len(group) < self.max_batch:
                            group.append(x)
                        else:
                            kept.append(x)
                    self._tasks.extend(kept)
                    if len(group) >= self.max_batch:
                        break
            self._run(group)

    def _run(self, group):
        t_start = time.perf_counter()
        for t in group:
            t.wait_ms = (t_start - t.enqueued) * 1000
        try:
            gens = self.runner(
                [t.prompt for t in group],
                group[0].n, group[0].sp,
                [t.seed for t in group])
            if gens is None or len(gens) != len(group):
                raise RuntimeError(
                    f"攒批 runner 返回 {0 if gens is None else len(gens)} "
                    f"个结果，期望 {len(group)}")
            for t, g in zip(group, gens):
                t.result = g
        except Exception as e:
            for t in group:
                t.error = e
        finally:
            exec_ms = (time.perf_counter() - t_start) * 1000
            with self._lock:
                st = self._stats
                st["groups"] += 1
                st["requests"] += len(group)
                st["max_group"] = max(st["max_group"], len(group))
                st["single_groups"] += int(len(group) == 1)
                st["exec_ms"] += exec_ms
                st["wait_ms_total"] += sum(t.wait_ms for t in group)
            for t in group:
                t.ev.set()

    # ---------------------------------------------------------------- 统计
    def stats(self):
        with self._lock:
            s = dict(self._stats)
        r, g = s["requests"], s["groups"]
        s["avg_group"] = round(r / max(g, 1), 2)
        s["merged_pct"] = round(100 * (1 - g / max(r, 1)), 2)
        s["avg_wait_ms"] = round(s["wait_ms_total"] / max(r, 1), 2)
        s["avg_exec_ms"] = round(s["exec_ms"] / max(g, 1), 2)
        s.pop("wait_ms_total")
        return s

    def stop(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        # 唤醒所有还在等结果的请求，让它们降级
        with self._cv:
            left = list(self._tasks)
            self._tasks.clear()
        for t in left:
            t.error = RuntimeError("攒批器已停止")
            t.ev.set()
