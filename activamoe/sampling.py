"""采样器：把 logits 变成下一个 token，顺序固定、可复现。

顺序（每一步都作用于过滤后的候选集）：
  1. repetition penalty（对最近窗口里出现过的 token）
  2. top-k 截断
  3. top-p (nucleus) 截断
  4. temperature 缩放
  5. softmax → greedy 或按分布抽样

`temperature<=0` 时走纯 greedy，其余参数仍按 1–3 步先过滤。
所有随机性来自调用方给的 `numpy Generator`，同 seed 可复现。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = 0                 # 0 = 不限制
    top_p: float = 1.0             # 1.0 = 不限制
    repetition_penalty: float = 1.0
    repetition_window: int = 32    # 只看最近多少个 token
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict, strict: bool = False):
        """从请求字典构造采样参数。

        ``strict=False``（默认）保持历史的「静默钳到合法区间」行为，
        供内部与离线实验复用；HTTP 入口必须用 ``strict=True``：非法值
        应变成 400，而不是悄悄改成 greedy / top_p=1.0 让用户以为模型坏了。
        ``NaN`` / ``Infinity`` 在任何模式下都不再被当成合法数字。
        """
        def f(k, default, lo, hi, integer=False):
            raw = d.get(k, default)
            if strict:
                # HTTP 入口只接受 JSON 数字：bool 在 Python 里是 int 子类，
                # float(True)=1.0 会把 temperature=true 静默变成随机采样；
                # 字符串 "0.8" 也会被 float() 吞下；整型字段的 2.7 会被
                # int() 截成 2。这些都与 _int_field 的严格口径不一致。
                if isinstance(raw, bool) or \
                        not isinstance(raw, (int, float)):
                    raise ValueError(f"{k} 必须是数字（当前 {raw!r}）")
                v = float(raw)
                if not math.isfinite(v):
                    raise ValueError(f"{k} 必须是有限数字（当前 {raw!r}）")
                if integer and isinstance(raw, float) and raw != int(raw):
                    raise ValueError(f"{k} 必须是整数（当前 {raw!r}）")
                if not (lo <= v <= hi):
                    raise ValueError(
                        f"{k} 必须在 [{lo}, {hi}] 内（当前 {v}）")
                return v
            # lenient 模式（内部/离线实验）保持历史静默钳制行为
            try:
                v = float(raw)
            except (TypeError, ValueError):
                v = float(default)
            if not math.isfinite(v):
                v = float(default)
            return max(lo, min(v, hi))
        return cls(
            temperature=f("temperature", 0.0, 0.0, 5.0),
            top_k=int(f("top_k", 0, 0, 1_000_000, integer=True)),
            top_p=f("top_p", 1.0, 0.0, 1.0),
            repetition_penalty=f("repetition_penalty", 1.0, 1.0, 3.0),
            repetition_window=int(
                f("repetition_window", 32, 1, 4096, integer=True)),
            seed=int(f("seed", 0, 0, 2**31 - 1, integer=True)),
        )

    def to_dict(self):
        return {"temperature": self.temperature, "top_k": self.top_k,
                "top_p": self.top_p,
                "repetition_penalty": self.repetition_penalty,
                "repetition_window": self.repetition_window,
                "seed": self.seed}


def sample(logits: np.ndarray, p: SamplingParams, rng,
           recent: list | None = None) -> int:
    """返回下一个 token id。``recent`` 是已生成的 token id 列表（时间序）。"""
    lg = np.asarray(logits, dtype=np.float64).copy()
    n = lg.size

    # 1) repetition penalty：正值除以 penalty，负值乘以 penalty
    if p.repetition_penalty != 1.0 and recent:
        w = recent[-p.repetition_window:]
        for t in set(int(x) for x in w):
            if 0 <= t < n:
                if lg[t] > 0:
                    lg[t] /= p.repetition_penalty
                else:
                    lg[t] *= p.repetition_penalty

    # 2) top-k
    if 0 < p.top_k < n:
        kth = np.partition(lg, n - p.top_k)[n - p.top_k]
        lg[lg < kth] = -np.inf

    # 3) top-p：按概率质量累积截断
    if 0 < p.top_p < 1.0:
        order = np.argsort(-lg)
        z = lg[order] - np.max(lg[order])
        pr = np.exp(z)
        pr /= pr.sum()
        cum = np.cumsum(pr)
        keep = int(np.searchsorted(cum, p.top_p, side="left") + 1)
        keep = max(1, min(keep, n))
        mask = np.ones(n, bool)
        mask[order[:keep]] = False
        lg[mask] = -np.inf

    finite = np.isfinite(lg)
    if not finite.any():
        return int(np.argmax(np.asarray(logits)))

    # 4/5) temperature + softmax
    if p.temperature <= 0:
        return int(np.argmax(np.where(finite, lg, -np.inf)))
    z = (lg[finite] - lg[finite].max()) / p.temperature
    pr = np.exp(z)
    pr /= pr.sum()
    idx = np.flatnonzero(finite)
    return int(rng.choice(idx, p=pr))


def selfcheck():
    """纯单元自检：不依赖模型，验证采样顺序与确定性。"""
    lg = np.array([1.0, 3.0, 2.0, 0.5, -1.0])
    out = {}
    out["greedy"] = sample(lg, SamplingParams(), None)
    p = SamplingParams(top_k=2)
    # top_k=2 只留 3.0 与 2.0，greedy 必为下标 1
    out["topk_greedy"] = sample(lg, p, None)
    p2 = SamplingParams(temperature=1.0, seed=7)
    a = sample(lg, p2, np.random.default_rng(7))
    b = sample(lg, p2, np.random.default_rng(7))
    out["reproducible"] = (a == b)
    p3 = SamplingParams(repetition_penalty=2.0)
    # 惩罚下标 1 后，greedy 应转向 2
    out["penalty"] = sample(lg, p3, None, recent=[1, 1, 1])
    p4 = SamplingParams(top_p=0.3, temperature=0.0)
    out["topp_greedy"] = sample(lg, p4, None)
    return out
