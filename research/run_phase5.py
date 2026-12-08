#!/usr/bin/env python3
"""第五轮：把 P5 计算图门槛里**内核逻辑**在 CPU 上验实。

    python research/run_phase5.py

产出：
    research/kernel_probe.json      4 个内核与独立参考对拍
    research/p5_pipeline.json       合成 Qwen3 风格链路 + group_size 曲线
    research/gap_revision.json      7 项语义 gap 的状态修订

**这只推进「内核写对了」，不推进「真实权重能加载」。**
没有下载/加载任何真实大模型权重、没有 GPU 实测、没有接入默认推理路径。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")

from activamoe.kernels import (               # noqa: E402
    kernel_probe, synthetic_qwen3_pipeline, GAP_REVISION)
from activamoe.naming import SEMANTIC_GAP      # noqa: E402


def _save(name, obj):
    p = os.path.join(RES, name)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def main():
    print("=== [1] 四个适配内核 vs 独立参考 ===")
    kp = kernel_probe()
    _save("kernel_probe.json", kp)
    for r in kp["rows"]:
        print(f"  {r['kernel']:22s} err={r['max_abs_err']:.3e} "
              f"pass={r['pass']}")
    print(f"  all_pass={kp['all_pass']} | BF16 是有损的，"
          f"与 fp32 原值最大差 {kp['bf16_max_abs_err_vs_fp32']:.5f}")

    print("\n=== [2] 合成 Qwen3-MoE 风格链路 ===")
    pp = synthetic_qwen3_pipeline()
    _save("p5_pipeline.json", pp)
    print(f"  内核自洽误差 {pp['kernel_self_consistency_max_abs_err']:.3e} "
          f"(pass={pp['kernel_self_consistency_pass']})")
    print(f"  量化输出相对 L2 误差 {pp['quant_output_rel_l2_err']:.4f}"
          f"  ← 有损，不是「量化无损」")
    print(f"  BF16 再叠加输出误差 {pp['bf16_output_max_abs_err']:.6f}")
    print("  group_size 曲线（省字节 vs 保精度）：")
    for c in pp["group_size_curve"]:
        print(f"    gs={c['group_size']:2d} 元数据={c['scale_bytes']:4d}B "
              f"relL2={c['output_rel_l2_err']:.4f}")

    print("\n=== [3] 7 项语义 gap 状态修订 ===")
    # 三态：完整 CPU 可验 / 仅内核 CPU 可验 / 仍需真实权重+GPU
    full_cpu, kernel_only, need_real = [], [], []
    entries = []
    for g in SEMANTIC_GAP:
        gid = g["id"]
        if gid in GAP_REVISION:
            rev = GAP_REVISION[gid]
            entry = {"id": gid, "item": g["item"],
                     "was": rev["was"], "now": rev["now"],
                     "kernel": rev["kernel"],
                     "cpu_kernel_verified": True,
                     "cpu_end_to_end_verifiable": gid == "G7",
                     "requires_real_weights": gid != "G7"}
            if gid == "G7":
                full_cpu.append(gid)
            else:
                kernel_only.append(gid)
        else:
            entry = {"id": gid, "item": g["item"],
                     "was": "保持原状态", "now": g["impact"],
                     "kernel": None,
                     "cpu_kernel_verified": False,
                     "cpu_end_to_end_verifiable": bool(g["cpu_verifiable"]),
                     "requires_real_weights": not g["cpu_verifiable"]}
            (full_cpu if g["cpu_verifiable"] else need_real).append(gid)
        entries.append(entry)
    gap = {
        "status": "historical（v5）",
        "superseded_by": "gap_revision_v7.json",
        "note": "第七轮与真实 transformers 建模源码核对后，G7 从"
                "『已解决』下调；本文件的 2/3/5 三态已过时，"
                "权威版本见 gap_revision_v7.json（1/4/6）",
        "entries": entries,
        "full_cpu_verifiable": full_cpu,
        "kernel_only_cpu_verifiable": kernel_only,
        "still_requires_real_weights_gpu": kernel_only + need_real,
        "n_gaps": len(SEMANTIC_GAP),
        "n_full_cpu": len(full_cpu),
        "n_kernel_only": len(kernel_only),
        "n_need_real": len(kernel_only) + len(need_real),
        "weights_directly_usable": False,
        "headline": (
            "P5 从「完全未做」推进到「4 个内核在合成数据上写对了」；"
            "但 7 项 gap 里只有 2 项完整 CPU 可验、3 项仅内核可验，"
            "**5 项仍需真实权重 + GPU 做端到端对齐**。"
            "真实 GPTQ actorder、共享专家路由、MLA/GQA、tokenizer 都没碰。"),
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
    }
    _save("gap_revision.json", gap)
    print(f"  完整 CPU 可验 {gap['n_full_cpu']} 项 | "
          f"仅内核可验 {gap['n_kernel_only']} 项 | "
          f"仍需真实权重+GPU {gap['n_need_real']} 项")
    print(f"  weights_directly_usable={gap['weights_directly_usable']}")

    summary = {
        "round": 5,
        "focus": "P5 计算图内核的 CPU 侧可验证部分",
        "kernels_all_pass": kp["all_pass"],
        "n_kernels": len(kp["rows"]),
        "pipeline_self_consistency_pass":
            pp["kernel_self_consistency_pass"],
        "quant_rel_l2_err": pp["quant_output_rel_l2_err"],
        "gap": {k: gap[k] for k in (
            "n_full_cpu", "n_kernel_only", "n_need_real",
            "weights_directly_usable", "headline")},
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "category": "(c) 合成随机权重上的内核实现自检",
    }
    _save("phase5_summary.json", summary)
    print("\n=== 本轮结论 ===")
    print("1. 4 个适配内核（BF16 / 分组int4含zero / SwiGLU / RoPE）"
          "与独立参考全部对上")
    print("2. 合成链路能跑通，但量化相对 L2 误差 "
          f"{pp['quant_output_rel_l2_err']:.4f} —— 有损，不是无损")
    print("3. P5 只推进到「内核写对了」：5/7 项 gap 仍需真实权重 + GPU")
    print("4. 仍完全未 GPU 实测、未下载真实权重、默认路径未改")


if __name__ == "__main__":
    main()
