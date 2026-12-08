"""质量层：量化「近似计算」到底损失了多少。

框架宣称「只加载激活参数」不能改变模型输出；混合精度冷回退是**可选**的
近似优化，默认可关闭。本模块给出三层证据：

1. 专家级：int4 副本相对 fp16 的输出相对 L2 误差 / cosine 相似度；
2. 端到端：精确模式与全量常驻的自回归 token 序列必须逐 token 一致；
   开启近似后给出 token 一致率与隐状态漂移；
3. 权衡曲线：i4 覆盖比例 r 从 0 → 1 时，stall 与误差同时变化。
"""
from __future__ import annotations

import numpy as np

from .engine import ActivaPolicy, AllResident
from .router import _norm


def expert_output_error(store, bb, cfg, samples: int = 128, seed: int = 0):
    """随机抽若干 (层, 专家, 输入)，比较 f16 / i4 副本的专家输出。"""
    rng = np.random.default_rng(seed)
    rel, cos, worst = [], [], 0.0
    for _ in range(samples):
        l = int(rng.integers(0, cfg.layers))
        e = int(rng.integers(0, cfg.experts))
        x = rng.normal(0, 1, cfg.d_model).astype(np.float32)
        x = _norm(x)
        w16 = store.read(l, e, "f16")[:3]
        w4 = store.read(l, e, "i4")[:3]
        y16 = bb.expert_apply(x, w16, 1.0)
        y4 = bb.expert_apply(x, w4, 1.0)
        den = np.linalg.norm(y16) + 1e-12
        r = float(np.linalg.norm(y16 - y4) / den)
        rel.append(r)
        worst = max(worst, r)
        c = float(np.dot(y16, y4) /
                  (np.linalg.norm(y16) * np.linalg.norm(y4) + 1e-12))
        cos.append(c)
    return {
        "rel_l2_mean": float(np.mean(rel)),
        "rel_l2_p95": float(np.percentile(rel, 95)),
        "rel_l2_max": worst,
        "cos_mean": float(np.mean(cos)),
        "samples": samples,
    }


def end_to_end(engine, cfg, store, prerouter, n_tokens: int, domain_seq):
    """精确模式 / 近似模式 / 全量常驻 三条自回归路径对比。"""
    exact = ActivaPolicy(cfg, store, prerouter=prerouter,
                         mixed_precision=False, cost_aware=True,
                         adaptive_budget=True)
    approx = ActivaPolicy(cfg, store, prerouter=prerouter,
                          mixed_precision=True, cost_aware=True,
                          adaptive_budget=True, i4_fraction=0.5)
    full = AllResident(cfg, store)

    t_full, s_full = engine.generate(full, n_tokens, domain_seq, return_states=True)
    t_exact, s_exact = engine.generate(exact, n_tokens, domain_seq, return_states=True)
    t_appr, s_appr = engine.generate(approx, n_tokens, domain_seq, return_states=True)

    agree_exact = float(np.mean([a == b for a, b in zip(t_full, t_exact)]))
    agree_appr = float(np.mean([a == b for a, b in zip(t_full, t_appr)]))
    drift = float(np.mean([
        np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12)
        for a, b in zip(s_full, s_appr)]))
    drift_exact = float(np.mean([
        np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12)
        for a, b in zip(s_full, s_exact)]))
    return {
        "exact_tokens_match": agree_exact,
        "approx_tokens_match": agree_appr,
        "exact_state_drift": drift_exact,
        "approx_state_drift": drift,
        "tokens_exact": t_exact,
        "tokens_full": t_full,
        "tokens_approx": t_appr,
    }


def precision_stall_sweep(cfg, store, prerouter, trace, engine,
                          fractions=(0.0, 0.25, 0.5, 0.75, 1.0),
                          domain_seq=None, n_tokens=12, ref_tokens=None):
    """i4 覆盖比例 → (stall, 冷层 I/O, 端到端 token 一致率) 帕累托。"""
    seq = domain_seq or ["d0"]
    ref_tokens, ref_states = engine.generate(AllResident(cfg, store), n_tokens,
                                            seq, return_states=True)
    rows = []
    for r in fractions:
        p = ActivaPolicy(cfg, store, prerouter=prerouter,
                         mixed_precision=(r > 0), cost_aware=True,
                         adaptive_budget=True, i4_fraction=r)
        res = engine.replay(trace, p)
        toks, states = engine.generate(p, n_tokens, seq, return_states=True)
        match = float(np.mean([a == b for a, b in zip(ref_tokens, toks)]))
        drift = float(np.mean([
            np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12)
            for a, b in zip(ref_states, states)]))
        rows.append({
            "fraction": r,
            "stall_ms": res.stall_ms_per_token,
            "timeline_stall_ms": res.timeline_stall_per_token,
            "io_mb": res.io_mb_per_token,
            "hit_rate": res.hit_rate,
            "token_match": match,
            "state_drift": drift,
        })
    return rows
