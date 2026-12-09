#!/usr/bin/env python3
"""第十轮：多分片契约修复 + 真实公开元数据驱动的结构审计。

    python research/run_phase10.py

产出：
    research/shard_bridge/shard_bridge_report.json    链路 + 审计 + 布局扫描
    research/real_meta_report.json                   真实 config/index 登记 + 规模账
    research/phase10_summary.json
    research/claim_ledger.md                         追加 4 条结论

**这一轮不新增机制**，只做三件事：
1. 修 P4 接口在真实多分片布局下的**静默漏报**（正确性 bug）；
2. 用**真实公开 config/index 文本转述**照出第三次命名盲区；
3. 第一次用真实目标模型规模算「省驻留」的账，并给出一条硬约束。

全部是合成权重离线账 + 公开元数据文本 + 纯解析；
**完全未 GPU 实测、未下载或加载真实大模型权重**。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")
OUT = os.path.join(RES, "shard_bridge")

from activamoe.sharded import (                     # noqa: E402
    build_sharded_fused_checkpoint, parse_sharded_offsets,
    single_file_assumption_audit, sharded_bridge_probe, layout_scan,
    FORMAT)
from activamoe.real_adapter import (                # noqa: E402
    inspect_checkpoint, p4_status)
from activamoe.real_meta import (                   # noqa: E402
    real_meta_report, REAL_MODEL_META, REAL_INDEX_META,
    real_meta_naming_audit, real_scale_account)
from activamoe.naming import CONVENTIONS            # noqa: E402


def _save(name, obj):
    p = os.path.join(RES, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def _append_ledger(r):
    """把本轮 4 条结论追加到可读账本（不改机器账本的状态计数）。"""
    p = os.path.join(RES, "claim_ledger.md")
    cur = open(p, encoding="utf-8").read() if os.path.isfile(p) else ""
    if "第十轮追加" in cur:
        return
    scale = r["scale"]
    scan = r["scan"]
    add = f"""

---

## 第十轮追加（多分片 + 真实元数据）

> 本节是独立追加，不改写上表 13 条历史结论的状态计数。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C14 | `inspect_checkpoint` 能正确识别任意 checkpoint 的 MoE 层数 | ❌ **已推翻** | 12 种分片布局里 **{scan['n_old_wrong']} 种给错**，其中 **{scan['n_partial_underreport']} 种是「非零但错误」的部分漏报**；已改为按 `index.json` 的 `weight_map` 跨文件聚合 |
| C15 | 命名约定已覆盖真实生态 | ❌ **已推翻（第三次）** | 真实 MLX 量化仓库用 `mlp.switch_mlp.*`，R7 六套约定对其专家张量命中 **0** |
| C16 | 第七轮「朴素推断高估 MoE 层数」是普遍结论 | 🔶 **需限定→已实证** | 真实 `Qwen3-30B-A3B-Base` config 为 `decoder_sparse_step=1` / `mlp_only_layers=[]`，48 层全是 MoE，高估 **0** |
| C17 | 「极低显存」与「成对缓存起效」可同时成立 | ⚠️ **硬约束** | 真实规模单步激活 384 专家 = **{scale['step_gib']:.3f} GiB**，而成对缓存起效阈值恰等于这个字节数；缩尺模型的 18432 B 不可外推 |

**本轮仍完全未 GPU 实测、未下载或加载真实大模型权重**；真实元数据来自
公开网页文本转述，不是本沙盒下载的原始文件（huggingface.co 直连仍 403）。
不同量化格式的 `total_size` / 条目数**不可横比**。
"""
    open(p, "a", encoding="utf-8").write(add)


def main():
    os.makedirs(OUT, exist_ok=True)
    print("=== [1] 旧单文件路径的静默漏报（复现历史逻辑）===")
    audit_dir = os.path.join(OUT, "audit")
    build_sharded_fused_checkpoint(
        audit_dir, n_shards=3, split_mode="round_robin", seed=1)
    audit = single_file_assumption_audit(audit_dir)
    print(f"  旧路径报 {audit['old_moe_layer_count']} 层 / 真实 "
          f"{audit['new_moe_layer_count']} 层 | "
          f"失败模式 {audit['failure_mode']}")
    print(f"  逐文件 legacy: "
          f"{[x['n_moe_layers'] for x in audit['per_file_legacy_parse']]}")
    print(f"  新二维表: {audit['new_sharded_parse']}")

    print("\n=== [2] 修复后 inspect_checkpoint ===")
    fixed = inspect_checkpoint(audit_dir)
    print(f"  layout={fixed['layout']} has_index="
          f"{fixed['has_index_json']}")
    print(f"  fused_offsets={fixed['fused_offsets']}")
    assert (fixed["fused_offsets"] or {}).get("n_moe_layers") == 3

    print("\n=== [3] 跨 seed × 分片模式链路（9 组）===")
    bridge = sharded_bridge_probe(OUT)
    for x in bridge["rows"][:3] + bridge["rows"][-1:]:
        print(f"  {x['mode']:12s} s{x['seed']} MoE={x['n_moe_layers']} "
              f"跨片={x['cross_shard_pct']:5.1f}% "
              f"tok={x['token_identical_vs_memory']} "
              f"pread={x['pread_calls']} fd={x['files_touched']} "
              f"miss={x['missing_reads']} unexp={x['unexpected_reads']}")
    print(f"  {bridge['n_conditions']} 组 | token 全一致 "
          f"{bridge['all_token_identical']} | 记账全干净 "
          f"{bridge['all_ledger_clean']} | 旧路径全错 "
          f"{bridge['all_old_path_wrong']}")

    print("\n=== [4] 12 种布局：三种失败模式分布 ===")
    scan = layout_scan(os.path.join(OUT, "layout_scan"))
    print(f"  {scan['failure_mode_distribution']}")
    print(f"  旧路径给错 {scan['n_old_wrong']}/{scan['n_configs']}，"
          f"其中部分漏报 {scan['n_partial_underreport']} 种")
    print(f"  {scan['finding'][:150]}")

    _save("shard_bridge/shard_bridge_report.json", {
        "format": FORMAT, "audit": audit,
        "inspect_after_fix": {
            "layout": fixed["layout"],
            "fused_offsets": fixed["fused_offsets"]},
        "bridge": bridge, "layout_scan": scan,
        "gpu_tested": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "weights_directly_usable": False,
        "category": "(c) 合成多分片 BF16 权重上的链路与结构审计",
    })

    print("\n=== [5] 真实公开元数据（config / index 文本转述）===")
    meta = real_meta_report(RES)
    naming = meta["naming_audit"]
    scale = meta["scale_account"]
    print(f"  来源等级: {REAL_MODEL_META['source_level'][:60]}")
    print(f"  真实 config: L={scale['inputs']['L']} "
          f"E={scale['inputs']['E']} k={scale['inputs']['k']} "
          f"d={scale['inputs']['d']} ff={scale['inputs']['ff']} "
          f"dtype={scale['inputs']['dtype']}")
    print(f"  R7 六套对 MLX 专家名命中 "
          f"{naming['r7_six_mlx_expert_hits']} | "
          f"R10 新增约定命中 {naming['r10_mlx_expert_hits']}")
    print(f"  真实 index 变体 {len(REAL_INDEX_META['observed_variants'])} 种 | "
          f"条目数粒度比 MLX4:AWQ = "
          f"{REAL_INDEX_META['granularity_ratio_mlx4_vs_awq']}×")

    print("\n=== [6] 真实目标模型规模账（解析，非实测）===")
    print(f"  每专家 {scale['per_expert_mib']:.1f} MiB | 单步 "
          f"{scale['step_experts']} 专家 = {scale['step_gib']:.3f} GiB")
    print(f"  全量专家权重 {scale['all_experts_gib']:.1f} GiB | "
          f"理想驻留比 {scale['active_over_total_pct']:.2f}%")
    print(f"  成对缓存起效阈值 = {scale['cache_pair_effect_threshold_gib']:.3f} GiB")
    print(f"  MoE 层 {scale['sparse_layers']['n_moe_layers']} / "
          f"朴素高估 {scale['sparse_layers']['overestimate']}")
    for f in scale["findings"]:
        print(f"    · {f[:150]}")

    print("\n=== [7] P4 状态（仍未跨过）===")
    p4 = p4_status(audit_dir)
    print(f"  {p4['n_p4_requirements']} 项要求，本沙盒未满足 "
          f"{p4['n_p4_unmet_in_sandbox']} 项 | "
          f"inspection={p4['inspection']['status']} | "
          f"layout={p4['inspection']['layout']}")

    summary = {
        "round": 10,
        "focus": "多分片契约修复 + 真实公开元数据驱动的结构审计",
        "no_new_mechanism": True,
        "bug_fixed": {
            "name": "inspect_checkpoint 单文件假设静默漏报",
            "legacy_logic": audit["legacy_logic"],
            "failure_modes": scan["failure_mode_distribution"],
            "n_old_wrong": scan["n_old_wrong"],
            "n_partial_underreport": scan["n_partial_underreport"],
            "fix": "按 index.json 的 weight_map 跨文件聚合成二维偏移表",
            "after_fix_moe_layers":
                fixed["fused_offsets"]["n_moe_layers"],
        },
        "bridge": {
            "n_conditions": bridge["n_conditions"],
            "all_token_identical": bridge["all_token_identical"],
            "all_ledger_clean": bridge["all_ledger_clean"],
            "n_pread_per_expert": 2,
            "cross_shard_pct_range": [
                min(x["cross_shard_pct"] for x in bridge["rows"]),
                max(x["cross_shard_pct"] for x in bridge["rows"])],
            "size_account_matches": all(
                x["size_account_matches"] for x in bridge["rows"]),
        },
        "real_meta": {
            "model": REAL_MODEL_META["model"],
            "source_level": "公开网页文本转述，非本沙盒下载的原始文件",
            "evidence_refs": sorted(set(
                REAL_MODEL_META["evidence_refs"]
                + REAL_INDEX_META["evidence_refs"])),
            "n_naming_blindspots_total": 3,
            "r7_six_mlx_expert_hits":
                naming["r7_six_mlx_expert_hits"],
            "r10_mlx_expert_hits": naming["r10_mlx_expert_hits"],
            "n_real_index_variants":
                len(REAL_INDEX_META["observed_variants"]),
            "granularity_ratio_mlx4_vs_awq":
                REAL_INDEX_META["granularity_ratio_mlx4_vs_awq"],
            "raw_files_downloaded": False,
        },
        "scale": {
            "per_expert_mib": scale["per_expert_mib"],
            "step_experts": scale["step_experts"],
            "step_gib": scale["step_gib"],
            "all_experts_gib": scale["all_experts_gib"],
            "active_over_total_pct": scale["active_over_total_pct"],
            "cache_threshold_gib":
                scale["cache_pair_effect_threshold_gib"],
            "n_moe_layers": scale["sparse_layers"]["n_moe_layers"],
            "naive_overestimate":
                scale["sparse_layers"]["overestimate"],
            "category": "(a) 解析结构账，非 GPU 实测",
        },
        "new_findings": [
            "12 种分片布局里 11 种旧路径给错，其中 7 种是「非零但错误的"
            "层数」部分漏报 —— 比全漏报更危险",
            "审计判据自身也踩坑：只判 old==0 会把部分漏报误判为通过；"
            "且修好接口后必须显式复现历史逻辑，不能调用新实现来代表旧行为",
            "真实 MLX 量化仓库用 mlp.switch_mlp.* 命名，R7 六套约定对其"
            "专家张量命中 0 —— 第三次命名盲区",
            "真实 Qwen3-30B-A3B-Base config 为 step=1 / mlp_only=[]，"
            "48 层全 MoE、朴素推断高估 0，实证印证第九轮限定",
            "真实规模单步激活 3.375 GiB，成对缓存起效阈值恰等于它 —— "
            "对「极低显存」是硬约束，缩尺 18432 B 不可外推",
        ],
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
        "category": "(c) 合成离线账 + 公开元数据文本 + (a) 解析账",
    }
    _save("phase10_summary.json", summary)
    _append_ledger({"scale": scale, "scan": scan})
    print("\n=== 本轮结论 ===")
    print("1. 修掉 P4 接口在真实多分片布局下的静默漏报（正确性 bug）")
    print("2. 11/12 布局旧路径给错，7 种是更难发现的部分漏报")
    print("3. 真实公开元数据照出第三次命名盲区（MLX switch_mlp）")
    print("4. 真实规模账：单步 3.375 GiB、驻留比 6.25%、缓存阈值 3.375 GiB")
    print("5. 仍完全未 GPU 实测、未下载真实权重、默认路径未改")


if __name__ == "__main__":
    main()
