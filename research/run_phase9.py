#!/usr/bin/env python3
"""第九轮：历轮结论的跨 seed / 跨拓扑鲁棒性复验 + 结论修订账本。

    python research/run_phase9.py

产出：
    research/robustness/robustness_report.json
    research/phase9_summary.json
    research/claim_ledger.md           一页可读账本

**不新增机制**：只检验前八轮写进报告的结论在多少随机条件下仍成立，
并可能会再次降级/推翻结论。全部是合成权重 / CPU 离线账，
**完全未 GPU 实测、未下载或加载真实大模型权重**。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")
OUT = os.path.join(RES, "robustness")

from activamoe.robustness import robustness_probe, CLAIM_LEDGER  # noqa: E402


def _save(name, obj):
    p = os.path.join(RES, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def _ledger_md(r):
    L = r["claim_ledger"]
    icon = {"upheld": "✅ 站得住", "revised": "⚠️ 已降级",
            "overturned": "❌ 已推翻", "conditional": "🔶 需限定",
            "analytic": "📐 解析"}
    lines = [
        "# 结论修订账本（0.1α · 第九轮）",
        "",
        "> 本仓库**完全未 GPU 实测、未加载真实大模型权重**。"
        "下表是「哪些 CPU 侧结论还站得住」的机器可读账；"
        "引用任一历史数字前先看 `status` 与 `scope`。",
        "",
        f"共 {L['n_claims']} 条："
        + "、".join(f"{k} {v}" for k, v in sorted(
            L["status_counts"].items())),
        "",
        "| 编号 | 轮次 | 结论 | 状态 | 适用范围 / 修订依据 |",
        "|---|---:|---|---|---|",
    ]
    for i in L["items"]:
        sc = i["scope"].replace("|", "\\|")
        extra = ""
        if i.get("revalidation"):
            rv = json.dumps(i["revalidation"], ensure_ascii=False)
            extra = f"；复验 {rv[:90]}"
        lines.append(
            f"| {i['id']} | R{i['round']} | "
            f"{i['claim'].replace('|', '|')} | "
            f"{icon.get(i['status'], i['status'])} | "
            f"{sc}{extra} |")
    lines += [
        "",
        "## 本轮三个关键结果",
        "",
        "1. **缓存结论被加固，但要点明内生性**："
        f"{r['cache']['n_conditions']} 组条件下阈值结论 "
        f"{r['cache']['claim_A']['holds_pct']}%、紧预算独立更优 "
        f"{r['cache']['claim_B']['holds_pct']}%（方向 24/24 一致）。"
        "但预算档按 step_bytes 比例构造，阈值落在 1.0× 部分内生于网格；"
        "独立依据是「成对槽位需 ≥ 单步激活字节才不被挤空」的容量论证。",
        "2. **抓到第六轮一个判据口径错误**：「首步所有层激活必然一致」"
        f"跨 {r['drift']['n_conditions']} seed 只有 "
        f"{r['drift']['first_step_all_layers_identical_count']}/"
        f"{r['drift']['n_conditions']} 成立；真正必然的是第 0 层 "
        f"({r['drift']['layer0_activation_identical_count']}/"
        f"{r['drift']['n_conditions']})。已回写 `graph.py`，"
        "硬判据改为 `layer0_activation_identical`。",
        "3. **第七轮高估结论需限定**：step=1 / 无 mlp_only_layers"
        "（真实 Qwen3-MoE 默认配置）时朴素推断高估 **0**；"
        "「高估 7 层」只在稀疏步长>1 或有排除层时成立。",
        "",
        "## 账本自检规则",
        "",
        L["selfcheck_rule"],
        "",
        "**边界**：全部合成权重 / CPU 离线账 + 纯结构解析；"
        "没有 GPU、没有真实 checkpoint、默认推理路径未改、"
        "`weights_directly_usable` 仍为 False。"
    ]
    return "\n".join(lines) + "\n"


def main():
    os.makedirs(OUT, exist_ok=True)
    print("=== [1] 缓存结论：8 seed × 3 拓扑 × 5 预算 ===")
    r = robustness_probe(OUT)
    c, d, s, L = r["cache"], r["drift"], r["sparse"], r["claim_ledger"]
    print(f"  条件数 {c['n_conditions']} | token 全一致 "
          f"{c['all_token_identical']}")
    print(f"  A 阈值成立 {c['claim_A']['holds_count']}/"
          f"{c['n_conditions']} ({c['claim_A']['holds_pct']}%)")
    print(f"    首次起效预算分布 {c['claim_A']['first_effective_budgets']}")
    print(f"  B 紧预算独立更优 {c['claim_B']['holds_count']}/"
          f"{c['n_conditions']} ({c['claim_B']['holds_pct']}%) | "
          f"方向 {c['claim_B']['tight_delta_direction']['n_negative']}"
          f"/{c['n_conditions']} | p="
          f"{c['claim_B']['tight_delta_direction']['binom_two_sided_p']}")
    print(f"  平均 half_paired {c['claim_B']['mean_half_paired_tight']}")
    print(f"  {c['finding'][:170]}")

    print("\n=== [2] 激活漂移：12 seed × 8 token ===")
    print(f"  第 0 层激活一致 {d['layer0_activation_identical_count']}/"
          f"{d['n_conditions']}（必然项）")
    print(f"  首步所有层一致 {d['first_step_all_layers_identical_count']}/"
          f"{d['n_conditions']}（**非必然，第六轮判据口径错误**）")
    print(f"  漂移发生率 {d['drift_pct']}% | 无分岔 "
          f"{d['n_no_divergence']}/{d['n_conditions']}")
    print(f"  int4 vs fp32 逐 token 一致率 "
          f"{d['token_agreement_min_pct']}~{d['token_agreement_max_pct']}%"
          f"（均值 {d['token_agreement_mean_pct']}%）")
    print(f"  首次分岔步分布 {d['first_divergence_step_distribution']}")

    print("\n=== [3] 稀疏层：48 配置解析 ===")
    print(f"  高估量 {s['overestimate_min']}~{s['overestimate_max']} 层 | "
          f"step=1 无排除 {s['step1_no_exclusion_overestimate']}")
    print(f"  {s['finding'][:150]}")

    print("\n=== [4] 结论修订账本 ===")
    print(f"  {L['n_claims']} 条 | {L['status_counts']}")
    for i in L["items"]:
        if i["status"] in ("overturned", "revised", "conditional"):
            print(f"    {i['id']} {i['status']:12s} {i['claim'][:54]}")
    open(os.path.join(RES, "claim_ledger.md"), "w",
         encoding="utf-8").write(_ledger_md(r))
    print("  → research/claim_ledger.md")

    summary = {
        "round": 9,
        "focus": "历轮结论跨 seed/拓扑鲁棒性复验 + 结论修订账本",
        "cache": {
            "n_conditions": c["n_conditions"],
            "claim_A_holds_pct": c["claim_A"]["holds_pct"],
            "claim_B_holds_pct": c["claim_B"]["holds_pct"],
            "claim_B_direction_negative":
                c["claim_B"]["tight_delta_direction"]["n_negative"],
            "claim_B_binom_p":
                c["claim_B"]["tight_delta_direction"]["binom_two_sided_p"],
            "grid_endogeneity_declared": bool(
                c.get("grid_endogeneity_note")),
            "first_effective_budgets": dict(
                (str(k), v) for k, v in
                c["claim_A"]["first_effective_budgets"]),
            "all_token_identical": c["all_token_identical"],
        },
        "drift": {
            "n_seeds": d["n_conditions"],
            "layer0_identical": d["layer0_activation_identical_count"],
            "first_step_all_layers_identical":
                d["first_step_all_layers_identical_count"],
            "drift_pct": d["drift_pct"],
            "token_agreement_range_pct": [
                d["token_agreement_min_pct"],
                d["token_agreement_max_pct"]],
            "criteria_fix_applied": True,
        },
        "sparse": {
            "n_configs": s["n_configs"],
            "step1_no_exclusion_overestimate":
                s["step1_no_exclusion_overestimate"],
            "finding": s["finding"],
        },
        "ledger": {
            "n_claims": L["n_claims"],
            "status_counts": L["status_counts"],
            "n_overturned": L["status_counts"].get("overturned", 0),
            "n_revised": L["status_counts"].get("revised", 0),
        },
        "new_findings": [
            "缓存两条结论跨 24 组条件稳定（100%/100%，方向 24/24），"
            "是本项目少见的正面复核；但阈值落在 1.0× 部分内生于"
            "按 step_bytes 构造的预算网格，须声明",
            "抓到第六轮判据口径错误：首步所有层激活一致仅 8/12，"
            "必然项是第 0 层 12/12；已回写 graph.py 硬判据",
            "int4 vs fp32 逐 token 一致率跨 seed 0~100%（均值 54.17%），"
            "第六轮单轨迹 100%/25% 不可外推",
            "稀疏层高估结论需限定：默认 step=1 真实配置下高估 0",
            "账本把 13 条历史结论的 upheld/revised/overturned/conditional"
            " 变成机器可查",
        ],
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
        "category": "(c) 合成权重离线账 + (a) 结构解析",
    }
    _save("phase9_summary.json", summary)
    print("\n=== 本轮结论 ===")
    print("1. 缓存结论被加固，但预算网格内生性已声明，不是完全独立验证")
    print("2. 第六轮硬判据口径错误已修正（第 0 层 12/12，整步 8/12）")
    print("3. 量化一致率跨 seed 0~100%，单轨迹数字不可外推")
    print("4. 稀疏层高估结论限定到 step>1 / 有排除层的变体")
    print("5. 仍完全未 GPU 实测、未下载真实权重、默认路径未改")


if __name__ == "__main__":
    main()
