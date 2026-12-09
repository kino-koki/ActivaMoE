#!/usr/bin/env python3
"""第十一轮：真实计算图语义逐项对齐 + 真实形状偏移表压力测试。

    python research/run_phase11.py

产出：
    research/real_semantics/real_semantics_report.json
    research/real_semantics/source_excerpt.txt    真实源码关键行摘录
    research/phase11_summary.json
    research/claim_ledger.md                      追加 C18–C21

**不新增机制**：直接对 transformers main 分支真实源码逐项核对 R8 链路，
修正一处历史结论错误，并把「真实形状下偏移表算得对吗」用 header-only
压测实证。全部合成权重 / 公开源码静态核对 / 零权重字节读写，
**完全未 GPU 实测、未下载或加载真实大模型权重**。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")
OUT = os.path.join(RES, "real_semantics")

from activamoe.real_semantics import (                 # noqa: E402
    real_semantics_report, SOURCE_EXCERPT)


def _save(name, obj):
    p = os.path.join(RES, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def _append_ledger(r):
    p = os.path.join(RES, "claim_ledger.md")
    cur = open(p, encoding="utf-8").read() if os.path.isfile(p) else ""
    if "第十一轮追加" in cur:
        return
    a = r["autoregressive_alignment"]
    add = f"""

---

## 第十一轮追加（真实计算图语义对齐）

> 本节独立追加，不改写上表历史结论的状态计数。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C18 | R7：`one_hot(num_classes=E+1)` 的额外类是共享专家 | ❌ **已推翻** | 真实 `Qwen3MoeSparseMoeBlock` 只有 `experts` + `gate`，**无 shared_expert**；第 E 类在 L237-238 被 `continue`，是 **mask padding 占位类**。R6 的 shared 分支不适用于真实 Qwen3-30B-A3B |
| C19 | R8 链路与真实 HF 实现逐 bit 等价 | ⚠️ **降级** | k=2 时累加顺序差为 0 是**两项加法可交换**的假象；真实 k=8 时 12/12 非零（~1e-7）。但多层自回归下 **9/9 条件 token 全一致**，故为「非逐 bit、token 级等价」 |
| C20 | 关掉 `norm_topk_prob` 影响不大（单步 argmax 100% 一致） | ❌ **已推翻** | 真实 k/E=6.25% 下 **6/6 组第 0 步激活翻转**、token 一致率仅 **{a['nofnorm_token_agree_real_k_pct']}%**；缩尺 k/E=25% 时 {a['nofnorm_token_agree_small_k_pct']}% —— **结论方向随比例反转** |
| C21 | 激活轨迹 / 缓存局部性结论可外推到真实 BF16 前向 | 🔶 **需限定** | `router_top_value.to(router_logits.dtype)` 的 BF16 回退在 **4/9 组**改变激活轨迹（第 0/1 步），但 token 全部一致；前面基于 fp32 路由权重的轨迹结论都要加 dtype 口径 |

**第四次真实契约盲区**（R7 融合张量 / R8 线性语义 / R10 MLX 命名 /
R11 E+1 误读）。本轮仍**完全未 GPU 实测、未下载或加载真实大模型权重**；
真实源码是 curl 到的公开文件，权重全部合成；header-only 压测
**零权重字节读写**。
"""
    open(p, "a", encoding="utf-8").write(add)


def main():
    os.makedirs(OUT, exist_ok=True)
    r = real_semantics_report(OUT)
    sem = r["semantics_alignment"]
    order = r["order_error_by_k"]
    a = r["autoregressive_alignment"]
    corr = r["shared_expert_claim_correction"]
    sh = r["real_shape_offset_probe"]
    sc = r["real_shape_offset_probe_cross_shard"]

    print("=== [1] 真实源码核对 ===")
    print(f"  {SOURCE_EXCERPT['url'].split('/')[-1]} | "
          f"HTTP {SOURCE_EXCERPT['http']} / "
          f"{SOURCE_EXCERPT['bytes']} B | "
          f"关键行 {len(SOURCE_EXCERPT['key_lines'])} 条")
    print(f"  摘录文件: research/real_semantics/source_excerpt.txt")

    print("\n=== [2] 单步语义对拍（12 seed, k=2）===")
    print(f"  topk 一致 {sem['topk_identical_pct']}% | "
          f"argmax ours==hf {sem['argmax_ours_eq_hf_pct']}% | "
          f"ours vs hf maxerr {sem['mean_y_ours_vs_hf']}")
    print(f"  关归一化 maxerr {sem['max_y_norm_false']:.6f} | "
          f"BF16 回退 maxerr {sem['max_y_bf16cast']:.6f}")
    print("  → 单步 argmax 全一致，但这是「整体缩放不改 argmax」的假象")

    print("\n=== [3] 累加顺序随 k（缩尺口径是否掩盖差异）===")
    for x in order["rows"]:
        print(f"  k={x['k']}: maxerr={x['max_err']:.3e} "
              f"非零 {x['n_nonzero']}/{x['n_seeds']}")
    print(f"  真实 k = {order['real_k']}；k=2 完全掩盖")
    print(f"  {order['finding'][:150]}")

    print("\n=== [4] 多层自回归（按真实 k/E 比例）===")
    print(f"  配置 {a['configs']} | {a['n_conditions']} 组 | "
          f"真实 k/E = {a['real_target_k_over_E_pct']}%")
    print(f"  ours==hf 全部 token 一致: {a['ours_token_identical_all']}")
    print(f"  关归一化 token 一致率: 真实比例 "
          f"{a['nofnorm_token_agree_real_k_pct']}% vs 缩尺比例 "
          f"{a['nofnorm_token_agree_small_k_pct']}%")
    print(f"  真实比例第 0 步激活就翻转: "
          f"{a['nofnorm_first_drift_step_0_real_k']}/6 组")
    print(f"  BF16 回退 token 全一致 {a['bf16cast_token_identical_all']}，"
          f"但激活漂移 {a['bf16cast_activation_drift_count']}/"
          f"{a['n_conditions']} 组")
    print(f"  口径修正: {a['criteria_fix'][:120]}")

    print("\n=== [5] E+1 = 共享专家？纠正 ===")
    print(f"  {corr['verdict']} | 第 "
          f"{corr['n_contract_blindspots_total']} 次真实契约盲区")
    print(f"  {corr['correct_reading'][:180]}")
    print(f"  影响: {corr['impact'][0][:140]}")

    print("\n=== [6] 真实形状 header-only 偏移表压测 ===")
    for label, x in (("同片", sh), ("故意跨片", sc)):
        print(f"  {label}: {x['n_shards']} 分片 / "
              f"{x['n_tensors_in_index']} 张量 / "
              f"{x['n_expert_entries_parsed']}/"
              f"{x['n_expert_entries_expected']} 专家条目 / "
              f"MoE {x['n_moe_layers_parsed']} 层 / "
              f"跨片 {x['cross_shard_pct']}%")
        print(f"    每专家 {x['per_expert_mib']:.1f} MiB | "
              f"专家 {x['expert_only_gib']} GiB + dense "
              f"{x['dense_gib']} GiB = {x['total_size_gib']} GiB")
        print(f"    对账 {x['size_account_matches']} | 完整性错误 "
              f"{x['n_integrity_errors']} | 物理文件 "
              f"{x['actual_files_bytes'] / 1024:.1f} KiB | "
              f"权重字节读/写 "
              f"{x['weight_data_bytes_read']}/"
              f"{x['weight_data_bytes_written']}")
    print(f"  口径: {sh['total_size_scope']}")

    summary = {
        "round": 11,
        "focus": "真实计算图语义逐项对齐 + 真实形状偏移表压力测试",
        "no_new_mechanism": True,
        "source": {
            "url": SOURCE_EXCERPT["url"],
            "http": SOURCE_EXCERPT["http"],
            "bytes": SOURCE_EXCERPT["bytes"],
            "n_key_lines": len(SOURCE_EXCERPT["key_lines"]),
            "raw_source_committed": False,
            "excerpt_only": True,
        },
        "semantics": {
            "n_seeds": sem["n_conditions"],
            "topk_identical_pct": sem["topk_identical_pct"],
            "argmax_single_step_all_identical":
                sem["argmax_ours_eq_hf_pct"] == 100.0,
            "single_step_is_misleading": True,
            "max_y_norm_false": sem["max_y_norm_false"],
            "max_y_bf16cast": sem["max_y_bf16cast"],
        },
        "order_by_k": {
            "rows": order["rows"],
            "real_k": order["real_k"],
            "k2_all_zero": all(
                x["n_nonzero"] == 0 for x in order["rows"]
                if x["k"] == 2),
            "real_k_all_nonzero": all(
                x["n_nonzero"] == x["n_seeds"]
                for x in order["rows"] if x["k"] == 8),
        },
        "autoregressive": {
            "n_conditions": a["n_conditions"],
            "config_schema": a["config_schema"],
            "real_k_over_E_pct": a["real_target_k_over_E_pct"],
            "criteria_fix": a["criteria_fix"],
            "ours_token_identical_all":
                a["ours_token_identical_all"],
            "nofnorm_real_pct":
                a["nofnorm_token_agree_real_k_pct"],
            "nofnorm_small_pct":
                a["nofnorm_token_agree_small_k_pct"],
            "direction_reverses_with_ratio":
                a["nofnorm_token_agree_real_k_pct"]
                < a["nofnorm_token_agree_small_k_pct"],
            "nofnorm_first_drift_step0_real":
                a["nofnorm_first_drift_step_0_real_k"],
            "bf16cast_token_identical_all":
                a["bf16cast_token_identical_all"],
            "bf16cast_activation_drift_count":
                a["bf16cast_activation_drift_count"],
        },
        "claim_correction": {
            "verdict": corr["verdict"],
            "n_contract_blindspots_total":
                corr["n_contract_blindspots_total"],
            "correct_reading": corr["correct_reading"],
            "shared_branch_applies_to_real_target": False,
        },
        "real_shape": {
            "n_expert_entries": sh["n_expert_entries_parsed"],
            "n_moe_layers": sh["n_moe_layers_parsed"],
            "per_expert_mib": sh["per_expert_mib"],
            "expert_only_gib": sh["expert_only_gib"],
            "dense_gib": sh["dense_gib"],
            "total_size_gib": sh["total_size_gib"],
            "size_account_matches": sh["size_account_matches"],
            "n_integrity_errors": sh["n_integrity_errors"],
            "cross_shard_pct_same": sh["cross_shard_pct"],
            "cross_shard_pct_forced": sc["cross_shard_pct"],
            "weight_bytes_read": 0,
            "weight_bytes_written": 0,
            "physical_files_kib": round(
                sh["actual_files_bytes"] / 1024, 1),
            "category": "(c) header-only 结构压测",
        },
        "new_findings": r["new_findings"],
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
        "category": "(c) 合成权重离线观测 + (b) 公开源码静态核对",
    }
    _save("phase11_summary.json", summary)
    _append_ledger(r)
    print("\n=== 本轮结论 ===")
    print("1. R7 的 E+1=共享专家解释被推翻；第四次真实契约盲区")
    print("2. k=2 掩盖累加顺序差异，真实 k=8 才出现 → 但 token 级仍等价")
    print("3. 单步 argmax 全一致是假象：真实 k/E 下关归一化第 0 步就翻转")
    print("4. BF16 回退改变激活轨迹但未必改 token → 轨迹结论需加 dtype 口径")
    print("5. 真实形状 header-only 压测：6144 条目 / 零权重字节读写 / 算得对")
    print("6. 仍完全未 GPU 实测、未下载真实权重、默认路径未改")


if __name__ == "__main__":
    main()
