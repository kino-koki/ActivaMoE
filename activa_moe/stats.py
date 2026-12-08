"""统计严谨性与机制归因：把「单次好看」变成「可复现、可归因」。

前面所有报告都是固定 seed 的单次回放，没有任何不确定性量化；
机制矩阵只列了「谁有什么」，没量化「每项到底贡献多少」。本模块补齐：

1. 多 seed 独立重复（独立训练轨迹 + 独立评测轨迹），给出均值 ± 95%
   bootstrap 置信区间；配对 sign-flip 精确检验 + Cohen's d 效应量 +
   Holm-Bonferroni 多重比较校正。
2. 完整消融：逐项拆除（leave-one-out）与逐项累加（cumulative ladder），
   量化每个机制的边际贡献，并显式检测交互效应。
3. 细粒度诊断：逐层未命中 / 预取字节 / 作废字节分布，找出瓶颈层。

所有检验只用 numpy 实现，不依赖 scipy；n≤14 时 sign-flip 用精确枚举
（2^n 个符号组合），不做随机近似。
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np

from .baselines import (HOBBITLikePolicy, LRUCachePolicy, ProMoELikePolicy)
from .config import Config
from .engine import (ActivaPolicy, AllResident, Engine, NaiveOnDemand,
                     StaticHotCache)
from .router import PreRouter, generate_trace
from .runtime import CalibratedActivaPolicy


# ---------------------------------------------------------------- 统计工具
def bootstrap_ci(values, B=4000, alpha=0.05, seed=0):
    """百分位 bootstrap 置信区间。"""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    means = v[idx].mean(axis=1)
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def sign_flip_test(diffs, max_exact=15):
    """配对符号翻转检验（双侧精确 p 值）。

    H0：配对差值关于 0 对称。枚举 2^n 个符号组合；n 过大时退化为
    固定 seed 的蒙特卡洛版本（会在返回值里标注）。
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return {"p": 1.0, "n": 0, "exact": True, "mean_diff": 0.0}
    obs = abs(float(d.mean()))
    if n <= max_exact:
        signs = np.asarray(list(product((1.0, -1.0), repeat=n)))
        means = np.abs((signs * d).mean(axis=1))
        p = float(np.mean(means >= obs - 1e-12))
        exact = True
    else:
        rng = np.random.default_rng(0)
        signs = rng.choice((1.0, -1.0), size=(20000, n))
        means = np.abs((signs * d).mean(axis=1))
        p = float((np.sum(means >= obs - 1e-12) + 1) / (len(means) + 1))
        exact = False
    return {"p": p, "n": n, "exact": exact, "mean_diff": float(d.mean())}


def paired_compare(a, b, label="", B=4000):
    """a - b 的配对比较：差值 CI、精确 p、Cohen's d、效应量分级。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert len(a) == len(b), "配对检验要求同 seed 一一对应"
    d = a - b
    t = sign_flip_test(d)
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    cohen_d = float(d.mean() / sd) if sd > 1e-12 else 0.0
    mag = ("可忽略" if abs(cohen_d) < 0.2 else
           "小" if abs(cohen_d) < 0.5 else
           "中" if abs(cohen_d) < 0.8 else "大")
    return {
        "label": label,
        "diff": float(d.mean()),
        "diff_ci": bootstrap_ci(d, B=B),
        "rel_pct": float(d.mean() / max(np.mean(b), 1e-9) * 100),
        "p": t["p"], "exact": t["exact"], "n": t["n"],
        "cohen_d": cohen_d, "magnitude": mag,
        "diffs": d.tolist(),
    }


def holm_adjust(results, alpha=0.05):
    """Holm-Bonferroni 逐步校正，写回 p_adj / significant。"""
    order = sorted(range(len(results)), key=lambda i: results[i]["p"])
    m = len(results)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * results[i]["p"])
        running = max(running, adj)
        results[i]["p_adj"] = running
        results[i]["significant"] = bool(running < alpha)
    return results


# ---------------------------------------------------------------- 多 seed 重复
def _domain_seq(domains, n, seed, block=6):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        d = domains[int(rng.integers(0, len(domains)))]
        out.extend([d] * min(block, n - len(out)))
    return out


def _hot(cfg, trace):
    freq = np.zeros((cfg.layers, cfg.experts))
    for tok in trace:
        for l, (_, ids, _) in enumerate(tok["layers"]):
            for e in ids:
                freq[l, int(e)] += 1
    return [np.argsort(-freq[l])[: cfg.slots_per_layer].tolist()
            for l in range(cfg.layers)]


STAT_POLICIES = ("全量常驻", "静态热缓存", "纯 LRU", "ProMoE 式",
                 "HOBBIT 式", "ActivaMoE")


def repeated_trials(cfg, bb, store, seeds=(11, 23, 37, 51, 67, 83, 97, 113),
                    n_tokens=40, metrics=("tokens_per_s_timeline",
                                          "timeline_stall_per_token",
                                          "hit_rate", "io_mb_per_token",
                                          "wasted_bytes")):
    """每个 seed 生成独立训练/评测轨迹，对 6 个策略逐一回放。

    训练与评测轨迹分开，避免 PreRouter 数据泄漏；策略实例每次新建，
    避免缓存状态跨 seed 污染。
    """
    rows = {m: {n: [] for n in STAT_POLICIES} for m in metrics}
    for s in seeds:
        train = generate_trace(bb, store, n_tokens,
                               _domain_seq(bb.domains, n_tokens, s))
        ev = generate_trace(bb, store, n_tokens,
                            _domain_seq(bb.domains, n_tokens, s + 10000))
        pr = PreRouter(cfg).fit(train)
        hot = _hot(cfg, train)
        eng = Engine(cfg, bb, store, pr)
        facts = [
            ("全量常驻", lambda: AllResident(cfg, store)),
            ("静态热缓存", lambda: StaticHotCache(cfg, store, hot_ids=hot)),
            ("纯 LRU", lambda: LRUCachePolicy(cfg, store)),
            ("ProMoE 式", lambda: ProMoELikePolicy(cfg, store, prerouter=pr)),
            ("HOBBIT 式", lambda: HOBBITLikePolicy(cfg, store, prerouter=pr)),
            ("ActivaMoE", lambda: ActivaPolicy(cfg, store, prerouter=pr)),
        ]
        for name, f in facts:
            r = eng.replay(ev, f())
            for m in metrics:
                v = getattr(r, m)
                rows[m][name].append(float(v / 2**20) if m == "wasted_bytes"
                                     else float(v))
    summary = {}
    for m in metrics:
        summary[m] = {
            n: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                "ci": bootstrap_ci(v), "values": v}
            for n, v in rows[m].items()
        }
    # 配对比较：ActivaMoE vs 其余 5 个，逐项做 Holm 校正
    comps = {}
    for m in metrics:
        ours = rows[m]["ActivaMoE"]
        cs = []
        for n in STAT_POLICIES:
            if n == "ActivaMoE":
                continue
            cs.append(paired_compare(ours, rows[m][n], label=n))
        comps[m] = holm_adjust(cs)
    return {"seeds": list(seeds), "n_tokens": n_tokens,
            "metrics": metrics, "rows": rows, "summary": summary,
            "comparisons": comps}


# ---------------------------------------------------------------- 消融
def _mk(cfg, store, pr, **kw):
    """构造带消融开关的 ActivaPolicy；无预取时同时换掉 Engine。"""
    prefetch = kw.pop("prefetch", True)
    gate = kw.pop("gate", False)
    cls = CalibratedActivaPolicy if gate else ActivaPolicy
    p = cls(cfg, store, prerouter=(pr if prefetch else None), **kw)
    return p, (pr if prefetch else None)


def ablation(cfg, bb, store, pr, ev, bw=None):
    """逐项拆除 + 逐项累加，并检测交互效应。

    bw 给定则覆盖冷层带宽，用于在**带宽压力档**重跑消融：宽带宽下
    预取集合远小于重叠窗口，预算裁剪与 AIMD 会空转（delta=0），
    只有在窄带宽才能看出这两项的真实作用。

    返回 ladder（累加路径）、removals（留一法）、interactions。
    """
    if bw is not None:
        cfg = replace(cfg, bw_pcie_gbs=bw, bw_ssd_gbs=bw)
    full_kw = dict(mixed_precision=True, cost_aware=True,
                   adaptive_budget=True, i4_fraction=0.5, aimd=True,
                   dynamic_remap=True, prefetch=True)

    # 累加阶梯：从裸按需开始，逐项打开
    steps = [
        ("裸：静态小池 + 按需", dict(mixed_precision=False, cost_aware=False,
                              adaptive_budget=False, aimd=False,
                              dynamic_remap=False, prefetch=False)),
        ("+ 动态重映射", dict(mixed_precision=False, cost_aware=False,
                       adaptive_budget=False, aimd=False,
                       dynamic_remap=True, prefetch=False)),
        ("+ 跨层预取", dict(mixed_precision=False, cost_aware=False,
                     adaptive_budget=False, aimd=False,
                     dynamic_remap=True, prefetch=True)),
        ("+ 固定带宽预算", dict(mixed_precision=False, cost_aware=False,
                        adaptive_budget=True, aimd=False,
                        dynamic_remap=True, prefetch=True)),
        ("+ AIMD 闭环", dict(mixed_precision=False, cost_aware=False,
                      adaptive_budget=True, aimd=True,
                      dynamic_remap=True, prefetch=True)),
        ("+ 时间衰减成本淘汰", dict(mixed_precision=False, cost_aware=True,
                           adaptive_budget=True, aimd=True,
                           dynamic_remap=True, prefetch=True)),
        ("+ 混合精度回退（全栈）", dict(full_kw)),
        ("+ 可靠性门控", dict(full_kw, gate=True)),
    ]

    def measure(kw):
        p, prr = _mk(cfg, store, pr, **kw)
        eng = Engine(cfg, bb, store, prr)
        r = eng.replay(ev, p)
        return {
            "tps": r.tokens_per_s_timeline,
            "stall": r.timeline_stall_per_token,
            "io": r.io_mb_per_token,
            "waste_mib": r.wasted_bytes / 2**20,
            "hit": r.hit_rate,
            "cache_hit": r.hit_rate - r.prefetch_hit_rate,
            "pf_hit": r.prefetch_hit_rate,
        }

    ladder = []
    prev = None
    for name, kw in steps:
        m = measure(kw)
        m["name"] = name
        m["delta_stall"] = (m["stall"] - prev["stall"]) if prev else 0.0
        m["delta_tps"] = (m["tps"] - prev["tps"]) if prev else 0.0
        m["delta_io"] = (m["io"] - prev["io"]) if prev else 0.0
        ladder.append(m)
        prev = m

    # 留一法：从全栈逐一关掉
    offs = [
        ("− 跨层预取", dict(prefetch=False)),
        ("− 动态重映射", dict(dynamic_remap=False)),
        ("− 自适应预算", dict(adaptive_budget=False, aimd=False)),
        ("− AIMD 闭环", dict(aimd=False)),
        ("− 成本淘汰", dict(cost_aware=False)),
        ("− 混合精度", dict(mixed_precision=False)),
    ]
    base = ladder[6]
    removals = []
    for name, off in offs:
        kw = dict(full_kw)
        kw.update(off)
        m = measure(kw)
        m.update({"name": name,
                  "delta_stall": m["stall"] - base["stall"],
                  "delta_tps": m["tps"] - base["tps"],
                  "delta_io": m["io"] - base["io"]})
        removals.append(m)

    # 交互效应：AIMD 只在有预取时才有意义
    a = measure(dict(full_kw, prefetch=False, aimd=True))["stall"]
    b = measure(dict(full_kw, prefetch=False, aimd=False))["stall"]
    c = measure(dict(full_kw, prefetch=True, aimd=True))["stall"]
    d = measure(dict(full_kw, prefetch=True, aimd=False))["stall"]
    interactions = {
        "aimd_effect_without_prefetch": a - b,
        "aimd_effect_with_prefetch": c - d,
        "interaction": (c - d) - (a - b),
        "prefetch_only_stall": b,
        "full_stall": c,
    }
    return {"bw": cfg.bw_gbs, "ladder": ladder, "removals": removals,
            "full": base, "interactions": interactions}


# ---------------------------------------------------------------- 逐层诊断
def layer_diagnostics(cfg, bb, store, pr, ev):
    """逐层未命中 / 关键加载 / 预取 / 作废字节，定位瓶颈层。"""
    r = Engine(cfg, bb, store, pr).replay(ev, ActivaPolicy(cfg, store,
                                                           prerouter=pr))
    n = len(ev)
    L = cfg.layers
    def arr(x):
        a = np.asarray(x, float)
        return a[: n * L].reshape(n, L).mean(axis=0)
    hits = arr(r.per_layer_hits)
    miss = 1.0 - hits / max(cfg.topk, 1)
    sync = arr(r.per_layer_sync) / 1024
    pf = arr(r.per_layer_pf) / 1024
    waste = arr(r.per_layer_waste) / 1024
    return {
        "layers": list(range(L)),
        "miss_rate": miss.tolist(),
        "sync_kib": sync.tolist(),
        "prefetch_kib": pf.tolist(),
        "waste_kib": waste.tolist(),
        "worst_layer": int(np.argmax(miss)),
        "worst_miss": float(miss.max()),
        "first_layer_pf": float(pf[0]),
        "late_layer_pf": float(np.mean(pf[1:])),
        "total": {"hit": r.hit_rate, "io": r.io_mb_per_token,
                  "waste_mib": r.wasted_bytes / 2**20},
    }
