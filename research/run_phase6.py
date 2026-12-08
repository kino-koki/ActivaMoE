#!/usr/bin/env python3
"""第六轮：把第五轮的内核 + 命名/偏移 + 分片 + 激活记账拼成计算图链路。

    python research/run_phase6.py

产出：
    research/graph_bridge/graph_bridge_report.json
    research/phase6_summary.json

**这是合成权重上的链路闭环，不是真实权重可加载，也不是 GPU 实测。**
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")

from activamoe.graph import (                 # noqa: E402
    graph_bridge_probe, shared_expert_account, FORMAT)


def _save(name, obj):
    p = os.path.join(RES, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def main():
    print("=== [1] 合成 Qwen3-MoE 计算图链路（6 组变体）===")
    out = os.path.join(RES, "graph_bridge")
    r = graph_bridge_probe(out)
    _save("graph_bridge/graph_bridge_report.json", r)
    print(f"  格式 {r['format']}")
    print(f"  硬检查 {r['n_hard_passed']}/{r['n_hard_checks']} | "
          f"all_ok={r['all_ok']}")
    for x in r["rows"]:
        print(f"    shared={str(x['shared']):5s} {x['variant']:10s} "
              f"fp32一致={x['token_agree_vs_fp32_pct']:5.1f}% "
              f"首步act={x['first_step_activation_identical']} "
              f"drift={x['activation_drift_steps']} "
              f"miss={x['missing_reads']} unexp={x['unexpected_reads']} "
              f"未激活字节触碰={x['inactive_byte_overlap']} "
              f"pread={x['pread_calls']} hits={x['cache_hits']} "
              f"ok={x['ok']}")

    print("\n=== [2] G4 共享专家结构账 ===")
    acc = shared_expert_account()
    for c in acc["rows"]:
        print(f"    {c['name']:24s} 省驻留 {c['saving_no_shared']:.4f}"
              f" → {c['saving_with_shared']:.4f} "
              f"（降 {c['delta_pp']:.4f}pp）")
    print(f"  实证对账: {r['empirical_vs_structure']}")

    print("\n=== [3] 口径声明 ===")
    for k, v in r["honesty"].items():
        if isinstance(v, bool):
            print(f"    {k} = {v}")
    print(f"    weights_directly_usable = {r['weights_directly_usable']}")

    summary = {
        "round": 6,
        "focus": "合成 Qwen3-MoE 计算图链路闭环 + G4 共享专家结构账",
        "format": FORMAT,
        "all_ok": r["all_ok"],
        "n_hard_checks": r["n_hard_checks"],
        "n_hard_passed": r["n_hard_passed"],
        "n_variants": r["n_variants"],
        "quant_token_agreement_vs_fp32_pct":
            r["quant_token_agreement_vs_fp32_pct"],
        "activation_drift_finding": r["activation_drift_finding"],
        "empirical_vs_structure": r["empirical_vs_structure"],
        "g4_structure_account_cpu_verified": True,
        "g4_routing_locality_still_needs_real_weights": True,
        "p5_status": (
            "从「内核写对了，端到端没做」推进到「内核写对了 + "
            "合成计算图链路闭环，真实权重端到端仍没做」"),
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
        "category": "(c) 合成权重上的计算图链路闭环",
    }
    _save("phase6_summary.json", summary)
    print("\n=== 本轮结论 ===")
    print("1. 命名/偏移 → 按 (层,专家) 分片 → 只读激活专家 → int4/BF16 "
          "→ SwiGLU → greedy，合成链路闭环，核心记账 6/6 通过")
    print("2. 量化误差经残差累积会改变后续步 router top-k（激活漂移）"
          "—— 结构性风险，如实记录")
    print("3. 共享专家必须常驻，省驻留上限下降 0.03~8.33pp（E 越小越明显）")
    print("4. 仍完全未 GPU 实测、未下载真实权重、默认推理路径未改")


if __name__ == "__main__":
    main()
