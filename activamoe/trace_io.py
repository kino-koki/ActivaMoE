"""外部 router trace 导入与回放（回应研究报告第十章「trace 偏差」风险）。

上一轮所有策略结论都来自**本仓库自训练 tiny router** 的一条 trace。
报告明确指出：用它调出来的策略可能正好迎合 tiny 模型的局部性分布，
而真实 Qwen3/DeepSeek 类模型（共享专家、细粒度专家）会改变最优策略。

本模块做两件事：

1. 定义可交换的 trace 格式，能从外部遥测导入并在**同一套**策略 A/B /
   账本上回放，验证「策略实现与模型解耦」；
2. 用**明确标注为合成**的三种局部性 profile 做敏感性扫描，
   回答「上一轮『策略收益有限』是不是 tiny 负载独有」。

诚实边界：合成 trace 不是真实模型遥测，不能用来推断真实模型行为；
它只检验结论对输入分布的**敏感性**。没有 GPU 实测、没有真实大模型权重。
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter

import numpy as np

from .policies import POLICIES, simulate

TRACE_FORMAT = "activamoe-router-trace/v1"


# ---------------------------------------------------------------- 格式与校验
def validate_trace(doc: dict) -> dict:
    """校验外部 trace 文档，返回诊断（不抛异常，便于批量审）。"""
    errs = []
    if doc.get("format") != TRACE_FORMAT:
        errs.append(f"format 应为 {TRACE_FORMAT}")
    seq = doc.get("access_seq")
    if not isinstance(seq, list) or not seq:
        errs.append("access_seq 必须是非空 list")
    else:
        bad = 0
        for x in seq:
            if not (isinstance(x, (list, tuple)) and len(x) == 2
                    and all(isinstance(i, int) and i >= 0 for i in x)):
                bad += 1
        if bad:
            errs.append(f"access_seq 有 {bad} 个非法元素")
    return {"valid": not errs, "errors": errs,
            "n_events": len(seq) if isinstance(seq, list) else 0,
            "n_layers": max((x[0] for x in seq), default=-1) + 1
            if isinstance(seq, list) and seq else 0,
            "n_experts": max((x[1] for x in seq), default=-1) + 1
            if isinstance(seq, list) and seq else 0,
            "source": doc.get("source", "unknown"),
            "is_synthetic": bool(doc.get("synthetic", False)),
            "category": doc.get("category", "(c) 外部导入 trace")}


def load_trace(path: str) -> dict:
    """导入 JSON 或 JSONL（每行一个 ``[layer, expert]``）。"""
    if path.endswith(".jsonl"):
        seq = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                seq.append(obj["le"] if isinstance(obj, dict) else obj)
        doc = {"format": TRACE_FORMAT, "source": os.path.basename(path),
               "access_seq": seq, "synthetic": True,
               "category": "(c) 外部导入（JSONL）"}
    else:
        doc = json.load(open(path, encoding="utf-8"))
    v = validate_trace(doc)
    if not v["valid"]:
        raise ValueError(f"trace 校验失败: {v['errors'][:3]}")
    return doc


def export_trace(path: str, seq, source: str, meta: dict | None = None,
                 jsonl: bool = False):
    doc = {"format": TRACE_FORMAT, "source": source,
           "access_seq": [[int(a), int(b)] for a, b in seq],
           "synthetic": True,
           "category": "(c) 本原型合成/抽取 trace，非真实模型遥测",
           "gpu_tested": False, "real_model_telemetry": False,
           **(meta or {})}
    if jsonl:
        with open(path, "w", encoding="utf-8") as f:
            for le in doc["access_seq"]:
                f.write(json.dumps({"le": le}) + "\n")
    else:
        json.dump(doc, open(path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    return doc


# ---------------------------------------------------------------- 合成 profile
def synth_trace(profile: str, n_tokens: int = 400, n_layers: int = 8,
                n_experts: int = 64, top_k: int = 2, seed: int = 7):
    """三种**明确标注为合成**的局部性 profile。

    - ``skewed``  高倾斜：少数热门专家承载大部分流量（模拟流量集中）
    - ``drifty``  低局部：近似均匀随机，相邻 token 几乎不复用
    - ``burst``   会话突发：一段内高复用、段间整体切换
    - ``tiny_like`` 复刻本仓库 tiny router 的观测口径（相邻重叠约 0.30）

    这些都不是真实模型遥测，只用于检验策略结论对分布的敏感性。
    """
    rng = np.random.default_rng(seed)
    seq = []
    if profile == "skewed":
        # Zipf：前 20% 专家吃 ~80% 流量
        ranks = np.arange(1, n_experts + 1)
        p = ranks ** (-1.2); p /= p.sum()
        for t in range(n_tokens):
            for l in range(n_layers):
                for e in rng.choice(n_experts, size=top_k,
                                    replace=False, p=p):
                    seq.append((l, int(e)))
    elif profile == "drifty":
        for t in range(n_tokens):
            for l in range(n_layers):
                for e in rng.choice(n_experts, size=top_k,
                                    replace=False):
                    seq.append((l, int(e)))
    elif profile == "burst":
        seg = max(4, n_tokens // 12)
        for t in range(n_tokens):
            if t % seg == 0:
                hot = rng.choice(n_experts, size=max(2, n_experts // 8),
                                 replace=False)
            for l in range(n_layers):
                if rng.random() < 0.85:
                    picks = rng.choice(hot, size=min(top_k, len(hot)),
                                       replace=False)
                else:
                    picks = rng.choice(n_experts, size=top_k,
                                       replace=False)
                for e in picks:
                    seq.append((l, int(e)))
    elif profile == "tiny_like":
        # 目标：相邻 token Jaccard ~0.21 / over_active ~0.30
        # 注意复用发生在 **token 之间**，不是层之间；本原型真实 trace
        # 的 0.30 是相邻 token 口径，写成层间复用会测出 0
        prev_token = None
        for t in range(n_tokens):
            if prev_token is not None and rng.random() < 0.35:
                token_picks = [list(x) for x in prev_token]
            else:
                token_picks = [
                    rng.choice(n_experts, size=top_k,
                               replace=False).tolist()
                    for _ in range(n_layers)]
            prev_token = token_picks
            for l, picks in enumerate(token_picks):
                for e in picks:
                    seq.append((l, int(e)))
    else:
        raise ValueError(f"未知 profile: {profile}")
    return seq


def locality_stats(seq, stride: int = 8) -> dict:
    """与 trace.build_ledger 同口径的两种相邻重叠。

    ``stride`` = 每个 token 的访问事件数 = n_layers * top_k，必须显式
    传入。早期版本从序列开头推断 stride，把「每层事件数」误当成
    「每 token 事件数」，导致相邻重叠恒为 0、LRU 命中率失真。
    """
    by_step = {}
    for i, k in enumerate(seq):
        by_step.setdefault(i // max(1, stride), []).append(k)
    steps = sorted(by_step)
    jac, act = [], []
    for i in range(len(steps) - 1):
        A, B = set(by_step[steps[i]]), set(by_step[steps[i + 1]])
        jac.append(len(A & B) / max(len(A | B), 1))
        act.append(len(A & B) / max(len(A), 1))
    freq = Counter(tuple(x) if isinstance(x, list) else x for x in seq)
    top20 = sorted(freq.values(), reverse=True)[
        :max(1, math.ceil(len(freq) * .2))]
    return {"jaccard_mean": round(float(np.mean(jac)), 4) if jac else 0,
            "over_active_mean": round(float(np.mean(act)), 4) if act else 0,
            "traffic_top20pct": round(
                sum(top20) / max(sum(freq.values()), 1), 4),
            "n_events": len(seq),
            "n_unique": len(freq)}


# ---------------------------------------------------------------- 回放
def replay(seq, capacities=(4, 8, 16, 32), slot_bytes: int = 4096,
           n_layers: int = 8, ttl: int = 16) -> dict:
    """在同一套 policies.py 上回放，产出与上一轮同形的指标表。"""
    rows = []
    for cap in capacities:
        for p in POLICIES:
            rows.append(simulate(seq, cap, p, slot_bytes,
                                 n_layers, ttl))
    by_cap = {}
    for r in rows:
        by_cap.setdefault(r["capacity_experts"], {})[r["policy"]] = r
    verdict = []
    for cap, d in sorted(by_cap.items()):
        rates = {k: v["hit_rate_pct"] for k, v in d.items()
                 if k != "lfu_oracle_pin"}
        lru = d["lru"]["hit_rate_pct"]
        best = max(rates, key=lambda k: rates[k])
        gain = rates[best] - lru
        verdict.append({
            "capacity_experts": cap,
            "lru_hit_pct": lru,
            "oracle_pin_hit_pct": d["lfu_oracle_pin"]["hit_rate_pct"],
            "best_online_policy": best,
            "best_online_hit_pct": rates[best],
            "best_online_minus_lru_pp": round(gain, 2),
            "oracle_minus_lru_pp": round(
                d["lfu_oracle_pin"]["hit_rate_pct"] - lru, 2),
            "policy_worth_it": bool(gain >= 5.0),
        })
    return {"rows": rows, "verdict": verdict,
            "any_worth_it": any(v["policy_worth_it"] for v in verdict),
            "max_gain_pp": max(v["best_online_minus_lru_pp"]
                               for v in verdict)}


def sensitivity_report(out_dir: str, profiles=None,
                       capacities=(16, 24, 32, 48),
                       n_layers: int = 4, n_experts: int = 16,
                       top_k: int = 2) -> dict:
    """四套 profile × 同一套策略，回答结论是否负载依赖。

    口径与上一轮真实 trace 对齐：全集 = n_layers*n_experts = 64，
    容量取 25% / 37.5% / 50% / 75%。早期版本用 8 层 x 64 专家配
    容量 4~32（仅占全集 0.8%~6%），与上一轮不可比，已修正。
    """
    os.makedirs(out_dir, exist_ok=True)
    profiles = profiles or ("tiny_like", "skewed", "drifty", "burst")
    stride = n_layers * top_k
    out = []
    for p in profiles:
        seq = synth_trace(p, n_tokens=400, n_layers=n_layers,
                          n_experts=n_experts, top_k=top_k, seed=7)
        jf = export_trace(os.path.join(out_dir, f"trace_{p}.json"),
                          seq, source=f"synthetic:{p}",
                          meta={"profile": p})
        # JSONL 往返一致性
        jl = os.path.join(out_dir, f"trace_{p}.jsonl")
        export_trace(jl, seq, source=f"synthetic:{p}", jsonl=True)
        back = load_trace(jl)
        doc = load_trace(os.path.join(out_dir, f"trace_{p}.json"))
        st = locality_stats(seq, stride=stride)
        rp = replay(seq, capacities, n_layers=n_layers)
        out.append({
            "profile": p,
            "synthetic": True,
            "locality": st,
            "json_jsonl_roundtrip_identical":
                doc["access_seq"] == back["access_seq"]
                and [[int(a), int(b)] for a, b in seq]
                == back["access_seq"],
            "verdict": rp["verdict"],
            "any_worth_it": rp["any_worth_it"],
            "max_gain_pp": rp["max_gain_pp"],
        })
    # 结论是否随负载翻转
    flips = [r["profile"] for r in out if r["any_worth_it"]]
    return {
        "profiles": list(profiles),
        "config": {"n_layers": n_layers, "n_experts": n_experts,
                   "top_k": top_k, "stride": stride,
                   "total_layer_expert": n_layers * n_experts,
                   "capacities": list(capacities),
                   "capacity_fraction": [
                       round(c / (n_layers * n_experts), 3)
                       for c in capacities]},
        "results": out,
        "conclusion_flips_by_profile": flips,
        "interpretation": (
            "若某些 profile 下「最佳在线策略相对 LRU >= 5pp」，"
            "则上一轮『策略收益有限』是**负载依赖**的结论，"
            "不能推广到真实模型；这正好印证报告第十章的 trace 偏差风险。"
            "合成 trace 不是真实模型遥测，只用于敏感性检验。"),
        "honesty": {
            "real_model_telemetry_used": False,
            "all_traces_synthetic": True,
            "gpu_tested": False,
            "wall_latency_measured": False,
            "note": "离线缓存模拟，不经过 store，不产生 wall 延迟数字",
        },
        "category": "(c) 合成 trace 上的离线回放",
    }
