#!/usr/bin/env python3
"""第八轮：融合格式（真实 HF 契约）按需加载链路 + P4 接口契约。

    python research/run_phase8.py

产出：
    research/fused_bridge/fused_bridge_report.json   语义/缓存/布局三份实验
    research/fused_bridge/p4_contract.json          P4 门槛状态 + 结构预检
    research/phase8_summary.json

**边界**：合成 BF16 权重、真实命名与 shape，但**不是任何真实 checkpoint**；
真实权重下载仍被 403 拒绝；无 GPU 实测；默认推理路径未改。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")
OUT = os.path.join(RES, "fused_bridge")

from activamoe.fused import (                  # noqa: E402
    fused_vs_split_consistency, cache_granularity_probe,
    layout_probe, FORMAT, LAYOUTS)
from activamoe.real_adapter import (           # noqa: E402
    p4_status, P4_REQUIREMENTS, P5_REQUIREMENTS,
    DTYPE_ITEMSIZE)


def _save(name, obj):
    p = os.path.join(RES, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def main():
    os.makedirs(OUT, exist_ok=True)
    print("=== [1] 真实线性语义：转置 + 输出维拼接 ===")
    sem = fused_vs_split_consistency()
    print(f"  融合 vs 第六轮分立 max err = "
          f"{sem['fused_vs_split_max_abs_err']:.3e}")
    print(f"  融合 vs 独立逐元素参考 = "
          f"{sem['fused_vs_independent_ref_max_abs_err']:.3e}")
    print(f"  语义 ok = {sem['semantics_ok']}")
    print(f"  {sem['finding'][:110]}")

    print("\n=== [2] 缓存粒度预算扫描（HF 双张量布局）===")
    cache = cache_granularity_probe(OUT)
    _save("fused_bridge/cache_scan.json", cache)
    print(f"  单步激活 {cache['step_experts']} 专家 / "
          f"{cache['step_bytes']} B；起效阈值 "
          f"{cache['pair_effect_threshold_bytes']} B")
    print("  预算     pair容量 gu/dn | none pair indep | pairΔ indepΔ | half")
    for c in cache["curve"]:
        print(f"   {c['budget_bytes']:6d}  {c['budget_experts_pair']:2d}      "
              f"{c['budget_gu_independent']}/"
              f"{c['budget_dn_independent']:<2d}     | "
              f"{c['none']['pread']:3d} {c['pair']['pread']:4d} "
              f"{c['independent']['pread']:5d} | "
              f"{c['pair_minus_none_pread']:+4d} "
              f"{c['independent_minus_pair_pread']:+5d} | "
              f"{c['independent']['half_paired']:2d}")
    print(f"  紧预算独立更优 {cache['tight_budget_independent_better_count']}"
          f"/{len([c for c in cache['curve'] if c['budget_bytes'] < cache['step_bytes']])} 档；"
          f"宽预算成对更优 {cache['roomy_budget_pair_better_count']} 档")
    print(f"  token 全一致 {cache['all_token_identical']} | "
          f"记账全干净 {cache['all_ledger_clean']}")
    print(f"  {cache['finding'][:130]}")

    print("\n=== [3] 布局对照：HF 双张量 vs 自定义单连续 slot ===")
    lay = layout_probe(OUT)
    for r in lay["rows"]:
        print(f"  {r['layout']:20s} HF契约={r['is_real_hf_contract']} "
              f"pread={r['pread_calls']} bytes={r['pread_bytes']} "
              f"per={r['pread_per_expert']} "
              f"tok_id={r['token_identical_vs_memory']}")
    print(f"  字节相等 {lay['bytes_equal']} | pread 比 "
          f"{lay['pread_ratio']}×")

    # 持久化 gap v7 的第八轮细化注记（run_phase7 重跑会重写该文件，
    # 所以必须由本脚本负责写回，不能只在手工步骤里写一次）
    gp = os.path.join(RES, "gap_revision_v7.json")
    g = json.load(open(gp, encoding="utf-8"))
    g["phase8_refinement"] = {
        "note": "第八轮把融合格式链路闭环，G7 从「仅约定 CPU 可验」细化"
                "为「约定 + 合成链路 CPU 可验」；仍属 "
                "kernel_or_convention_only_cpu，仍需真实 checkpoint 验证。"
                "三态 1/4/6 不变。",
        "three_state_unchanged": True,
        "real_checkpoint_loaded": False,
        "gpu_tested": False,
        "round10_note": "第十轮新增多分片契约与第三种真实命名变体，"
                        "G7 仍属同类、仍需真实权重验证；1/4/6 不变",
    }
    json.dump(g, open(gp, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    report = {"format": FORMAT, "layouts": list(LAYOUTS),
              "semantics": sem, "cache": cache, "layout": lay,
              "gpu_tested": False,
              "real_checkpoint_loaded": False,
              "weights_downloaded": False,
              "default_path_changed": False,
              "kernels_wired_into_runtime": False,
              "weights_directly_usable": False,
              "category": "(c) 合成 BF16 权重上的链路闭环与 I/O 账"}
    _save("fused_bridge/fused_bridge_report.json", report)

    print("\n=== [4] P4 / P5 接口契约 ===")
    p4 = p4_status(OUT)
    _save("fused_bridge/p4_contract.json", p4)
    insp = p4["inspection"]
    print(f"  P4 共 {p4['n_p4_requirements']} 项，本沙盒未满足 "
          f"{p4['n_p4_unmet_in_sandbox']} 项 {p4['p4_unmet_ids']}")
    print(f"  结构预检 status = {insp['status']} | "
          f"synthetic={insp['synthetic_marker']} | "
          f"is_real={insp['is_real_checkpoint']}")
    print(f"  融合偏移表 {insp['fused_offsets']}")
    print(f"  dtype 表 {len(DTYPE_ITEMSIZE)} 种；"
          f"权重数据区读取 {insp['weights_data_bytes_read']} 字节")
    print(f"  {p4['honesty'][:110]}")

    summary = {
        "round": 8,
        "focus": "融合格式按需加载链路闭环 + P4 接口契约",
        "format": FORMAT,
        "semantics_ok": sem["semantics_ok"],
        "semantics_fused_vs_split_err":
            sem["fused_vs_split_max_abs_err"],
        "cache_scan": {
            "step_bytes": cache["step_bytes"],
            "pair_effect_threshold_bytes":
                cache["pair_effect_threshold_bytes"],
            "n_budgets": cache["n_budgets"],
            "tight_independent_better":
                cache["tight_budget_independent_better_count"],
            "roomy_pair_better":
                cache["roomy_budget_pair_better_count"],
            "all_ledger_clean": cache["all_ledger_clean"],
            "all_token_identical": cache["all_token_identical"],
        },
        "layout_bytes_equal": lay["bytes_equal"],
        "layout_pread_ratio": lay["pread_ratio"],
        "p4": {"n_requirements": p4["n_p4_requirements"],
               "n_unmet": p4["n_p4_unmet_in_sandbox"],
               "satisfied": p4["p4_satisfied"],
               "inspection_status": insp["status"],
               "synthetic_marker": insp["synthetic_marker"],
               "n_p5_items": len(P5_REQUIREMENTS)},
        "new_findings": [
            "真实线性权重是 (out,in) 且 gate/up 沿输出维拼接；"
            "第六轮分立 (in,out) 差一次转置和一次拼接，交叉对拍 0 误差",
            "真实 norm 是 RMSNorm（不减均值），第六轮用了 LayerNorm",
            "缓存粒度结论被数据推翻：预算 < 单步激活字节时成对缓存命中 0、"
            "纯淘汰，独立缓存因 down 片更小反而省 pread（但半配对）；"
            "预算够时成对才起效",
            "HF 双张量与自定义单连续 slot 总字节完全相同，pread 2×",
            "P4 从一句话变成可调用接口：6 项要求、只读头部结构预检、"
            "15 种 dtype 表、明确未满足",
        ],
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
        "category": "(c) 合成 BF16 权重上的链路闭环与静态契约",
    }
    _save("phase8_summary.json", summary)
    print("\n=== 本轮结论 ===")
    print("1. 融合格式链路闭环：parse_fused_offsets → 2 次 pread → "
          "BF16 → SwiGLU → greedy，逐 token 与内存参考一致")
    print("2. 真实 (out,in) / 输出维拼接 / RMSNorm 语义交叉验实")
    print("3. 缓存粒度是预算相关权衡，不是『必须成对』；"
          "半配对是独立缓存固有代价")
    print("4. P4 门槛已接口化，但 6 项里 5 项本沙盒仍未满足")
    print("5. 仍完全未 GPU 实测、未下载真实权重、默认路径未改")


if __name__ == "__main__":
    main()
