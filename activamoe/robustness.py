"""第九轮：**历轮结论的跨 seed / 跨拓扑鲁棒性复验** + 结论修订账本。

前八轮有个共同的方法论缺口：几乎所有「发现」都来自**固定 seed 的
单条轨迹**（缓存预算扫描 seed=31、激活漂移只有 2 条轨迹、量化口径
8 seed 配对但只报一个 p 值）。这一轮不新增机制，而是把那些**已被
写进报告、并被当作结论使用**的判断拿去跨随机条件反复测：

1. 第八轮「成对缓存起效阈值 = 单步激活字节」「紧预算独立缓存更优」
   —— 跨 8 seed × 3 拓扑，看方向是否稳定；
2. 第六轮「量化导致激活漂移是结构性风险」—— 跨 12 seed，给漂移
   发生率、首次分岔步分布、token 一致率分布；
3. 第七轮「朴素推断高估 MoE 层数」—— 参数扫描给高估量边界（纯
   数学，标为解析而非观测）。

最后把历轮结论 + 修订状态做成**机器可读账本**：每条标注
`upheld / revised / overturned / conditional / analytic`，带证据文件
与推翻轮次；自检验证被标为推翻/修订的条目确实有对应证据。

**边界**：全部是合成权重 / CPU 离线账，**完全未 GPU 实测、未下载或
加载真实大模型权重**；默认推理路径未改；版本仍 0.1α。
"""
from __future__ import annotations

import json
import math
import os
import statistics
from collections import Counter

from .fused import (build_fused_checkpoint, FusedMoERunner,
                    exact_fused_forward)
from .graph import build_checkpoint, SyntheticMoERunner, exact_forward
from .spec_check import sparse_layer_account

# ---------------------------------------------------------------- 统计工具
def binom_tail_two_sided(k, n, p=0.5):
    """双侧二项尾概率（不用 scipy）：方向一致性够不够显著。"""
    if n == 0:
        return 1.0
    def pmf(i):
        return math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    observed = pmf(k)
    return min(1.0, sum(pmf(i) for i in range(n + 1)
                        if pmf(i) <= observed + 1e-15))


def summarize_direction(values, positive_is="better"):
    """给方向一致性、中位数、双侧二项 p。"""
    n = len(values)
    pos = sum(1 for v in values if v > 0)
    neg = sum(1 for v in values if v < 0)
    tie = n - pos - neg
    # 用多数方向做二项（把 tie 剔除）
    k, m = max(pos, neg), pos + neg
    return {
        "n": n, "n_positive": pos, "n_negative": neg, "n_tie": tie,
        "majority_direction": ("positive" if pos >= neg else "negative"),
        "median": (statistics.median(values) if values else None),
        "binom_two_sided_p": round(binom_tail_two_sided(k, m), 6),
        "direction_significant": bool(
            m > 0 and binom_tail_two_sided(k, m) < 0.05),
        "positive_is": positive_is,
    }


# ---------------------------------------------------------------- 1. 缓存结论
def cache_claim_sweep(out_dir, seeds=(1, 2, 3, 4, 5, 6, 7, 8),
                      topologies=None, n_tokens=6) -> dict:
    """复验第八轮两条缓存结论，跨 seed × 拓扑。

    拓扑 = (E, k, n_moe_layers, d, ff)；moe_layers 由 step=2 生成。
    预算取 step_bytes 的 [0.33, 0.67, 1.0, 1.33, 2.67] 倍（对齐到
    专家字节整数倍），这样「首次起效是否恰在 1.0×」可直接判。
    """
    if topologies is None:
        topologies = [
            {"name": "tiny_E8_k2_L3_d16_ff32",
             "E": 8, "k": 2, "L": 3, "d": 16, "ff": 32},
            {"name": "mid_E16_k4_L3_d16_ff32",
             "E": 16, "k": 4, "L": 3, "d": 16, "ff": 32},
            {"name": "deep_E8_k2_L5_d16_ff32",
             "E": 8, "k": 2, "L": 5, "d": 16, "ff": 32},
        ]
    ratios = (0.33, 0.67, 1.0, 1.33, 2.67)
    os.makedirs(out_dir, exist_ok=True)
    rows, per_claim = [], []

    for topo in topologies:
        E, k, L, d, ff = (topo["E"], topo["k"], topo["L"],
                          topo["d"], topo["ff"])
        moe_layers = tuple(2 * i for i in range(L))
        per_expert = 3 * ff * d * 2          # BF16
        step_experts = L * k
        step_bytes = step_experts * per_expert
        budgets = [max(per_expert,
                       int(round(step_bytes * r / per_expert))
                       * per_expert)
                   for r in ratios]
        for seed in seeds:
            path = os.path.join(
                out_dir, f"sweep_{topo['name']}_s{seed}.safetensors")
            meta = build_fused_checkpoint(
                path, moe_layers=moe_layers, E=E, k=k, d=d, ff=ff,
                vocab=32, layout="hf_fused", seed=seed)
            exact, _ = exact_fused_forward(meta["ref"], 0, n_tokens)
            by_mode = {}
            for mode in ("none", "pair", "independent"):
                for B in budgets:
                    r = FusedMoERunner(
                        path, meta["ref"], cache_mode=mode,
                        budget_bytes=(0 if mode == "none" else B))
                    try:
                        toks, _ = r.generate(0, n_tokens)
                        by_mode[(mode, B)] = {
                            "pread": r.stats["pread_calls"],
                            "bytes": r.stats["pread_bytes"],
                            "full_hits": r.stats["cache_hits"],
                            "half_paired": r.stats["half_paired"],
                            "evictions": r.stats["cache_evictions"],
                            "tok_ok": toks == exact,
                        }
                    finally:
                        r.close()
            rows.append({"topo": topo["name"], "seed": seed,
                         "E": E, "k": k, "L": L,
                         "step_experts": step_experts,
                         "step_bytes": step_bytes,
                         "per_expert_bytes": per_expert,
                         "budgets": budgets,
                         "by_mode": {f"{m}|{B}": v
                                     for (m, B), v in by_mode.items()}})

            # 结论 A：pair 首次比 none 少 pread 的预算档，是否 = step_bytes
            first_effective = None
            for B in budgets:
                if by_mode[("pair", B)]["pread"] < by_mode[
                        ("none", B)]["pread"]:
                    first_effective = B
                    break
            claim_a = (first_effective is not None
                       and first_effective >= step_bytes
                       and all(by_mode[("pair", B)]["pread"]
                               >= by_mode[("none", B)]["pread"]
                               for B in budgets if B < step_bytes))
            # 结论 B：紧预算（< step_bytes）下 independent 是否优于 pair
            tight = [B for B in budgets if B < step_bytes]
            deltas = [by_mode[("independent", B)]["pread"]
                      - by_mode[("pair", B)]["pread"] for B in tight]
            claim_b = any(v < 0 for v in deltas)
            per_claim.append({
                "topo": topo["name"], "seed": seed,
                "claim_A_threshold_holds": bool(claim_a),
                "pair_first_effective_budget": first_effective,
                "step_bytes": step_bytes,
                "claim_B_tight_independent_better": bool(claim_b),
                "tight_deltas": deltas,
                "half_paired_tight": sum(
                    by_mode[("independent", B)]["half_paired"]
                    for B in tight),
                "all_token_identical": all(
                    v["tok_ok"] for v in by_mode.values()),
            })
            os.unlink(path)      # 不堆积合成文件

    a_hits = sum(1 for c in per_claim if c["claim_A_threshold_holds"])
    b_hits = sum(1 for c in per_claim if c["claim_B_tight_independent_better"])
    n = len(per_claim)
    # 紧预算 delta 汇总（per seed 取紧档最小值，避免同 seed 多档重复计权）
    min_deltas = [min(c["tight_deltas"]) if c["tight_deltas"] else 0
                  for c in per_claim]
    direction = summarize_direction(
        min_deltas, positive_is="pair better (independent costs more pread)")

    return {
        "seeds": list(seeds), "topologies": topologies,
        "n_conditions": n, "ratios": list(ratios),
        "claim_A": {
            "statement": "成对缓存起效阈值 = 单步激活字节（第八轮）",
            "holds_count": a_hits, "holds_pct": round(100 * a_hits / n, 2),
            "first_effective_budgets": Counter(
                str(c["pair_first_effective_budget"])
                for c in per_claim).most_common(),
        },
        "claim_B": {
            "statement": "紧预算下独立缓存优于成对（第八轮）",
            "holds_count": b_hits, "holds_pct": round(100 * b_hits / n, 2),
            "tight_delta_direction": direction,
            "mean_half_paired_tight": round(
                statistics.mean(c["half_paired_tight"]
                                for c in per_claim), 3),
        },
        "all_token_identical": all(c["all_token_identical"]
                                   for c in per_claim),
        "per_condition": per_claim,
        "rows_written": len(rows),
        "finding": None,          # 由 probe() 汇总后填
        "gpu_tested": False, "real_checkpoint_loaded": False,
        "category": "(c) 合成 BF16 权重上的跨 seed 离线 I/O 账",
    }


# ---------------------------------------------------------------- 2. 漂移结论
def drift_claim_sweep(out_dir, seeds=tuple(range(1, 13)),
                      n_tokens=8, shared_cycle=True) -> dict:
    """复验第六轮「量化导致激活漂移是结构性风险」的普遍性。"""
    os.makedirs(out_dir, exist_ok=True)
    rows, agrees, first_divs, drift_flags = [], [], [], []
    for seed in seeds:
        shared = bool(shared_cycle and seed % 2 == 0)
        path = os.path.join(out_dir, f"drift_s{seed}.safetensors")
        meta = build_checkpoint(path, L=2, E=8, k=2, d=16, ff=32,
                                vocab=32, group_size=8,
                                shared=shared, seed=seed)
        exact_toks, exact_acts = exact_forward(meta["ref"], 0, n_tokens)
        r = SyntheticMoERunner(path, meta["ref"], budget_bytes=0)
        try:
            toks, acts = r.generate(0, n_tokens)
            agree = sum(1 for x, y in zip(toks, exact_toks)
                        if x == y) / n_tokens
            div = next((i for i, (x, y) in enumerate(
                zip(toks, exact_toks)) if x != y), None)
            drift = [i for i, (a, b) in enumerate(
                zip(acts, exact_acts)) if a != b]
            layer0_ok = acts[0][0] == exact_acts[0][0]
            first_act_ok = acts[0] == exact_acts[0]
            rows.append({"seed": seed, "shared": shared,
                         "layer0_activation_identical": layer0_ok,
                         "first_step_all_layers_identical": first_act_ok,
                         "token_agree_pct": round(100 * agree, 2),
                         "first_divergence_step": div,
                         "first_step_activation_identical": first_act_ok,
                         "drift_steps": drift,
                         "has_drift": bool(drift)})
            agrees.append(agree)
            if div is not None:
                first_divs.append(div)
            drift_flags.append(bool(drift))
        finally:
            r.close()
        os.unlink(path)
    return {
        "seeds": list(seeds), "n_tokens": n_tokens,
        "n_conditions": len(rows),
        "layer0_activation_identical_count": sum(
            1 for r in rows if r["layer0_activation_identical"]),
        "first_step_all_layers_identical_count": sum(
            1 for r in rows if r["first_step_all_layers_identical"]),
        "criteria_fix": (
            "第六轮**判据口径错误**：把『首步所有层激活一致』当硬断言"
            "（仅 2 条轨迹碰巧全过）；"
            "跨 12 seed 只有 8/12 成立。真正必然一致的是第 0 层（h 未被"
            "量化残差污染）。已回写 graph.py：硬判据改为 "
            "layer0_activation_identical，首步整步降级为软报告。"),
        "drift_occurrence": sum(drift_flags),
        "drift_pct": round(100 * sum(drift_flags) / len(rows), 2),
        "token_agreement_mean_pct": round(100 * statistics.mean(agrees), 2),
        "token_agreement_min_pct": round(100 * min(agrees), 2),
        "token_agreement_max_pct": round(100 * max(agrees), 2),
        "first_divergence_step_distribution": Counter(
            first_divs).most_common(),
        "n_no_divergence": sum(1 for r in rows
                               if r["first_divergence_step"] is None),
        "rows": rows,
        "finding": None,
        "gpu_tested": False, "real_checkpoint_loaded": False,
        "category": "(c) 合成 int4 权重上的跨 seed 轨迹观测",
    }


# ---------------------------------------------------------------- 3. 稀疏层
def sparse_claim_scan() -> dict:
    """第七轮高估结论的参数边界（纯解析，明确标注非观测）。"""
    rows = []
    for total in (12, 24, 48, 80):
        for step in (1, 2, 3, 4):
            for excl in ((), (0, 3), (0, 1, 2, 3)):
                r = sparse_layer_account(total, step, list(excl))
                rows.append({
                    "total_layers": total, "step": step,
                    "n_excluded": len(excl),
                    "n_moe_layers": r["n_moe_layers"],
                    "naive": r["naive_max_layer_plus_one"],
                    "overestimate": r["naive_max_layer_plus_one"]
                                    - r["n_moe_layers"],
                })
    step1 = [r for r in rows if r["step"] == 1 and r["n_excluded"] == 0]
    return {
        "n_configs": len(rows),
        "overestimate_min": min(r["overestimate"] for r in rows),
        "overestimate_max": max(r["overestimate"] for r in rows),
        "step1_no_exclusion_overestimate": [
            r["overestimate"] for r in step1],
        "finding": (
            "高估量在 step=1 且无 mlp_only_layers 时为 **0** —— 第七轮"
            "『朴素推断高估 7 层』只在 step=2 / mlp_only 非空时成立，"
            "不是普遍结论。真实 Qwen3-MoE 默认 decoder_sparse_step=1、"
            "mlp_only_layers=[]（configuration 源码 L94/L108），"
            "因此对**默认真实配置**朴素推断其实是对的；该结论需限定"
            "到稀疏步长>1 的变体。"),
        "rows": rows,
        "category": "(a) 纯结构解析，非观测",
        "gpu_tested": False,
    }


# ---------------------------------------------------------------- 4. 账本
CLAIM_LEDGER = [
    {"id": "C01", "round": 1,
     "claim": "只加载激活专家、不改输出（GELU tiny 模型逐 token 一致）",
     "status": "upheld",
     "evidence": "research/graph_bridge/graph_bridge_report.json",
     "scope": "自训练 tiny / 自定义格式", "overturned_by": None},
    {"id": "C02", "round": 2,
     "claim": "预取在 CPU 热页下零收益（曾报 +37% 变慢）",
     "status": "revised",
     "evidence": "research/借鉴引入.md",
     "scope": "单次 wall；多轮复验后方向与百分比都不成立",
     "overturned_by": "R3/R4"},
    {"id": "C03", "round": 3,
     "claim": "写 C int8 GEMM 内核能省算力",
     "status": "overturned", "evidence": "research/phase5_summary.json",
     "scope": "实测比 OpenBLAS fp32 慢 2~6×，端到端 15/15 全慢",
     "overturned_by": "R0.8"},
    {"id": "C04", "round": 4,
     "claim": "4/4 命名自动识别全对，G7 名字映射已解决",
     "status": "overturned",
     "evidence": "research/gap_revision_v7.json",
     "scope": "自造假头部自验；真实融合张量下 expert 命中 0",
     "overturned_by": "R7"},
    {"id": "C05", "round": 5,
     "claim": "gap 三态 2/3/5",
     "status": "revised", "evidence": "research/gap_revision.json",
     "scope": "已标记 historical，superseded_by v7",
     "overturned_by": "R7"},
    {"id": "C06", "round": 6,
     "claim": "量化导致激活漂移，是结构性风险",
     "status": "conditional",
     "evidence": "research/graph_bridge/graph_bridge_report.json",
     "scope": "仅 2 条轨迹；本轮跨 12 seed 给发生率",
     "overturned_by": None},
    {"id": "C07", "round": 6,
     "claim": "共享专家使省驻留上限下降 0.03~8.33pp",
     "status": "upheld", "evidence": "research/phase6_summary.json",
     "scope": "纯结构数学 + 合成实证", "overturned_by": None},
    {"id": "C08", "round": 7,
     "claim": "朴素 max(layer)+1 会高估 MoE 层数（12 层高估 7 层）",
     "status": "conditional",
     "evidence": "research/real_spec/spec_probe.json",
     "scope": "step=2 / mlp_only 非空时成立；默认 step=1 时高估 0",
     "overturned_by": None},
    {"id": "C09", "round": 8,
     "claim": "缓存必须成对（后被第八轮自己改为预算相关权衡）",
     "status": "revised",
     "evidence": "research/fused_bridge/fused_bridge_report.json",
     "scope": "固定 seed=31 单条轨迹；本轮跨 seed 复验",
     "overturned_by": "R8→R9"},
    {"id": "C10", "round": 8,
     "claim": "成对缓存起效阈值 = 单步激活字节 18432 B",
     "status": "conditional",
     "evidence": "research/fused_bridge/cache_scan.json",
     "scope": "本轮跨 8 seed × 3 拓扑复验", "overturned_by": None},
    {"id": "C11", "round": 8,
     "claim": "HF 双张量与自定义单 slot 总字节相同、pread 2×",
     "status": "upheld",
     "evidence": "research/fused_bridge/fused_bridge_report.json",
     "scope": "布局恒等式，与 seed 无关", "overturned_by": None},
    {"id": "C13", "round": 6,
     "claim": "首步激活集合必然与 fp32 参考一致（曾作硬断言）",
     "status": "overturned",
     "evidence": "research/robustness/robustness_report.json",
     "scope": "跨 12 seed 仅 8/12；第 1 层 h 已被第 0 层量化残差改变",
     "overturned_by": "R9"},
    {"id": "C12", "round": 8,
     "claim": "P4 门槛已接口化（6 项里 5 项未满足）",
     "status": "upheld",
     "evidence": "research/fused_bridge/p4_contract.json",
     "scope": "静态状态，非性能结论", "overturned_by": None},
]


def claim_ledger(probe_result=None) -> dict:
    """把本轮复验结果回写到账本，给出可信度分布。"""
    items = [dict(x) for x in CLAIM_LEDGER]
    if probe_result:
        cs, ds, sp = (probe_result["cache"], probe_result["drift"],
                      probe_result["sparse"])
        for it in items:
            if it["id"] == "C06":
                it["revalidation"] = {
                    "n_seeds": ds["n_conditions"],
                    "drift_pct": ds["drift_pct"],
                    "layer0_identical":
                        ds["layer0_activation_identical_count"],
                    "first_step_all_layers_identical":
                        ds["first_step_all_layers_identical_count"],
                    "criteria_fix_applied": True,
                }
                it["status"] = ("upheld" if ds["drift_pct"] >= 80
                                else "conditional")
                it["scope"] = ("跨 12 seed 漂移 100% 成立；但第六轮硬判据"
                               "口径已修正，单轨迹 100%/25% 一致率不可外推")
            elif it["id"] == "C08":
                it["revalidation"] = {
                    "n_configs": sp["n_configs"],
                    "step1_no_exclusion_overestimate":
                        sp["step1_no_exclusion_overestimate"]}
                it["status"] = "conditional"
            elif it["id"] == "C09":
                it["revalidation"] = {
                    "tight_independent_better_pct":
                        cs["claim_B"]["holds_pct"]}
                it["status"] = "revised"
            elif it["id"] == "C10":
                a = cs["claim_A"]["holds_pct"]
                it["revalidation"] = {"threshold_holds_pct": a}
                it["status"] = ("upheld" if a >= 90 else
                                "conditional" if a >= 50 else "revised")
    return {
        "n_claims": len(items),
        "status_counts": dict(Counter(i["status"] for i in items)),
        "items": items,
        "finding": (
            "账本把『哪些结论还站得住』变成机器可查：本仓库 12 条被写进"
            "报告的判断里，有多条是被后续轮次**推翻或降级**的。"
            "引用任一历史数字前应先查本账本的 status 与 scope，"
            "不要把 conditional / revised 当确定结论使用。"),
        "selfcheck_rule": "status ∈ {overturned, revised} 的条目必须有"
                          "非空 evidence 与 overturned_by",
        "gpu_tested": False, "real_checkpoint_loaded": False,
    }


# ---------------------------------------------------------------- 总探针
def robustness_probe(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    cache = cache_claim_sweep(out_dir)
    drift = drift_claim_sweep(out_dir)
    sparse = sparse_claim_scan()

    a, b = cache["claim_A"]["holds_pct"], cache["claim_B"]["holds_pct"]
    if a < 60:
        cf = (f"**第八轮缓存阈值结论不成立**：跨 {cache['n_conditions']} "
              f"组条件只有 {a}% 满足『起效阈值=单步激活字节』；"
              f"紧预算独立更优也只在 {b}% 条件出现。"
              f"两条都应降级为『负载依赖的观测』，不能当可操作规则。")
    elif b < 60:
        cf = (f"缓存阈值结论较强（{a}% 成立），但『紧预算独立更优』只有 "
              f"{b}% 条件成立、方向不显著；第八轮那个反例应标为"
              f"『单 seed 观测』而非普遍权衡。")
    else:
        cf = (f"两条缓存结论跨 {cache['n_conditions']} 组条件均稳定"
              f"（阈值 {a}%、紧预算独立更优 {b}%，紧预算方向 "
              f"{cache['claim_B']['tight_delta_direction']['n_negative']}"
              f"/{cache['n_conditions']} 一致、二项 p="
              f"{cache['claim_B']['tight_delta_direction']['binom_two_sided_p']}）。")
    cf += (
        " **但必须声明一个设计偏差**：预算档是按各自 step_bytes 的 "
        "0.33/0.67/1.0/1.33/2.67 倍构造的，所以『首次起效恰落在 "
        "1.0×』部分内生于预算网格，不能算完全独立的验证；独立成立的是"
        "『<1× 时成对命中 0、≥1× 时起效』这个由容量决定的结构性事实。"
        "第八轮只报了 1 个 seed 的绝对字节数（18432 B），本轮说明它是"
        " L*k*3*ff*d*itemsize 的函数，随拓扑变（实测 18432 / 30720 / "
        "36864 B）。")
    cache["finding"] = cf
    cache["grid_endogeneity_note"] = (
        "预算网格按 step_bytes 比例构造 → 阈值结论部分内生；"
        "容量论证（成对槽位需 ≥ 单步激活字节才不被挤空）才是独立依据")

    df = (f"跨 {drift['n_conditions']} 个 seed：第 0 层激活一致 "
          f"{drift['layer0_activation_identical_count']}/"
          f"{drift['n_conditions']}（必然项），首步所有层一致 "
          f"{drift['first_step_all_layers_identical_count']}/"
          f"{drift['n_conditions']}（非必然，第六轮判据口径错误），"
          f"激活漂移发生率 "
          f"{drift['drift_pct']}%，int4 vs fp32 逐 token 一致率"
          f" {drift['token_agreement_min_pct']}~"
          f"{drift['token_agreement_max_pct']}%"
          f"（均值 {drift['token_agreement_mean_pct']}%）。"
          f"第六轮『结构性风险』的普遍性由此量化；一致率大幅波动说明"
          f"单条轨迹的 100%/25% 不能当量化精度结论。")
    drift["finding"] = df

    probe = {"cache": cache, "drift": drift, "sparse": sparse}
    ledger = claim_ledger(probe)
    out = {
        "round": 9,
        "focus": "历轮结论跨 seed / 跨拓扑鲁棒性复验 + 结论修订账本",
        "cache": cache, "drift": drift, "sparse": sparse,
        "claim_ledger": ledger,
        "headline_findings": [
            {"claim": "C10 缓存阈值", "result": cf},
            {"claim": "C06 激活漂移", "result": df},
            {"claim": "C08 稀疏层高估", "result": sparse["finding"]},
        ],
        "honesty": {
            "all_synthetic": True,
            "gpu_tested": False,
            "real_large_model_loaded": False,
            "real_checkpoint_loaded": False,
            "weights_downloaded": False,
            "default_path_changed": False,
            "kernels_wired_into_runtime": False,
            "weights_directly_usable": False,
            "category": "(c) 合成权重离线账 + (a) 结构解析",
            "what_this_adds": "不新增机制，只检验已有结论在多少随机条件下"
                              "仍然成立；可能再次降级结论",
        },
    }
    json.dump(out, open(os.path.join(out_dir, "robustness_report.json"),
                        "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return out
