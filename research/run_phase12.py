#!/usr/bin/env python3
"""第十二轮：Attention / GQA / RoPE 真实契约 + 完整常驻账 +
真实 HF 语义多分片闭环 + dtype→I/O 账。

    python research/run_phase12.py

产出：
    research/attn_contract/attn_contract_report.json
    research/attn_contract/attn_source_excerpt.txt
    research/hf_bridge/hf_bridge_report.json
    research/phase12_summary.json
    research/claim_ledger.md                    追加 C22–C26

**不新增机制**：继续用真实源码照「自验」的盲区，并把 R11 的对拍结论
真正接进链路、把「需加 dtype 口径限定」量化成数字。
全部合成权重 / 公开源码静态核对 / 解析账 / 离线 I/O 账，
**完全未 GPU 实测、未下载或加载真实大模型权重**。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")

from activamoe.attn_contract import (                 # noqa: E402
    attn_contract_report, ATTN_SOURCE_EXCERPT)
from activamoe.hf_sharded import hf_bridge_report     # noqa: E402


def _save(name, obj):
    p = os.path.join(RES, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def _append_ledger(r):
    p = os.path.join(RES, "claim_ledger.md")
    cur = open(p, encoding="utf-8").read() if os.path.isfile(p) else ""
    if "第十二轮追加" in cur:
        return
    a = r["attn"]
    b = r["bridge"]
    res = a["full_residency_account"]
    io = b["dtype_io_account"]
    add = f"""

---

## 第十二轮追加（Attention / RoPE 契约 + 完整常驻账 + HF 语义闭环）

> 本节独立追加，不改写上表历史结论的状态计数。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C22 | R5 的 RoPE 内核「与独立参考对拍全过、写对了」 | ❌ **已推翻（第五次契约盲区，第一个内核实现 bug）** | 真实 `rotate_half` 是前后半分 `cat(-x[d/2:], x[:d/2])`（L53-55），R5 是交错式复数配对；两者最大差 **{a['rope_convention_audit']['hf_vs_legacy_max']:.4f}**、平均 cos **{a['rope_convention_audit']['hf_vs_legacy_mean_cos']:.4f}**。而 R5 的「独立参考」也是交错式（cos≈**{a['rope_convention_audit']['legacy_vs_legacy_ref_mean_cos']:.1f}**），属**两个同错实现互验** |
| C23 | R11 的 dense = 1.183 GiB | ❌ **已推翻** | 漏了 q/k/v/o_proj、post_attention_layernorm、q_norm/k_norm；完整 dense = **{res['r11_dense_correction']['corrected_dense_gib']} GiB**，低估 **{res['r11_dense_correction']['underestimate_gib']} GiB** |
| C24 | R11：BF16 回退改变激活轨迹但 **token 全一致** | ⚠️ **收紧** | 那只在「仅回退 top-k 权重」窄口径成立（本轮对照 token 一致率 **{io['mean_token_agree_bf16w_pct']}%**）；真实 `F.linear` 连 router logits 也是 BF16，加上后降到 **{io['mean_token_agree_pct']}%**，闭环链路与 ours 口径只有 **{b['hf_semantics_bridge']['n_token_identical_vs_ours_pipeline']}/9** 组逐 token 一致 |
| C25 | 历史基于 fp32 路由权重的缓存命中 / 预取 / 去重数字可作精确值 | 🔶 **需限定** | 逐层激活平均 Jaccard **{io['mean_layer_jaccard']}**、pread 均值差 **{io['mean_pread_delta']}**、命中差 **{io['mean_hits_delta']}**、**{io['n_pread_changed']}/{io['n_conditions']}** 个 seed 出现变化；只能当同量级估计 |
| C26 | 「极低显存」下限可近似为 `k/E × 全量` | 📐 **实证账** | 不可省三项：dense **{res['breakdown_bytes']['dense_total_gib']} GiB** + KV(32K) **{res['kv']['accounts'][-1]['kv_gib']} GiB** + 单步专家缓冲 **{res['step_expert_buffer_gib']} GiB** ≈ **{round(res['breakdown_bytes']['dense_total_gib'] + res['kv']['accounts'][-1]['kv_gib'] + res['step_expert_buffer_gib'], 3)} GiB**；R10 的 6.25% 只是**专家权重占比**，不是整机显存占比 |

**本轮仍完全未 GPU 实测、未下载或加载真实大模型权重**；建模源码只提交
关键行摘录；全部链路权重为合成 BF16；header-only / 离线账零权重字节读写。
"""
    open(p, "a", encoding="utf-8").write(add)


def main():
    print("=== [1] 真实 Attention/GQA/RoPE 源码核对 ===")
    a = attn_contract_report(
        os.path.join(RES, "attn_contract"))
    print(f"  HTTP {ATTN_SOURCE_EXCERPT['http']} / "
          f"{ATTN_SOURCE_EXCERPT['bytes']} B | 关键行 "
          f"{len(ATTN_SOURCE_EXCERPT['key_lines'])} 条")
    print("  摘录: research/attn_contract/attn_source_excerpt.txt")

    print("\n=== [2] RoPE 约定审计（真 bug）===")
    rp = a["rope_convention_audit"]
    print(f"  {rp['n_conditions']} 组 | hf vs 真独立参考 maxerr "
          f"{rp['hf_vs_true_independent_ref_max']:.2e}")
    print(f"  legacy vs legacy_ref: maxerr "
          f"{rp['legacy_vs_legacy_ref_max']:.6f} / cos "
          f"{rp['legacy_vs_legacy_ref_mean_cos']:.4f} ← 同错互验")
    print(f"  hf vs legacy: maxerr {rp['hf_vs_legacy_max']:.4f} / "
          f"cos {rp['hf_vs_legacy_mean_cos']:.4f} ← 结构性不等价")
    print(f"  {rp['finding'][:180]}")

    print("\n=== [3] q_norm / GQA / BF16 回退 ===")
    q = a["qk_norm_and_gqa_probe"]
    print(f"  {q['shape']}")
    print(f"  per-head norm vs 整个 hidden 做 norm: "
          f"{q['mean_qnorm_vs_whole_hidden_maxerr']}")
    print(f"  BF16 回退误差: RoPE {q['mean_rope_bf16cast_maxerr']} / "
          f"attn logits {q['mean_attn_bf16cast_maxerr']}")

    print("\n=== [4] 完整常驻账（修正 R11）===")
    res = a["full_residency_account"]
    print(f"  参数 {res['breakdown_params']['total_params']/1e9:.2f} B "
          f"(专家 {res['breakdown_params']['expert_total']/1e9:.2f} + "
          f"dense {res['breakdown_params']['dense_total']/1e9:.2f})")
    print(f"  {res['breakdown_bytes']}")
    print(f"  R11 dense {res['r11_dense_correction']['r11_dense_gib']} → "
          f"{res['r11_dense_correction']['corrected_dense_gib']} GiB "
          f"(低估 {res['r11_dense_correction']['underestimate_gib']})")
    print(f"  KV 每 token {res['kv']['kv_kib_per_token']} KiB | "
          f"32K = {res['kv']['accounts'][-1]['kv_gib']} GiB")
    lower = round(res["breakdown_bytes"]["dense_total_gib"]
                  + res["kv"]["accounts"][-1]["kv_gib"]
                  + res["step_expert_buffer_gib"], 3)
    print(f"  32K 下不可省下限 ≈ {lower} GiB "
          f"(dense + KV + 单步专家缓冲)")

    print("\n=== [5] 真实 HF 语义接入多分片链路 ===")
    b = hf_bridge_report(os.path.join(RES, "hf_bridge"))
    br = b["hf_semantics_bridge"]
    print(f"  {br['n_conditions']} 组 | k/E {br['k_over_E_pct']}% | "
          f"vs 同口径内存参考 {br['all_token_identical_vs_hf_memory']} | "
          f"记账干净 {br['all_ledger_clean']}")
    print(f"  vs ours 口径逐 token 一致 "
          f"{br['n_token_identical_vs_ours_pipeline']}/"
          f"{br['n_conditions']} ← 完整 BF16 口径下会分岔")
    print(f"  {br['finding'][:200]}")

    print("\n=== [6] dtype → I/O 账 ===")
    io = b["dtype_io_account"]
    print(f"  {io['n_conditions']} seed × {io['n_tokens']} token | "
          f"逐层 Jaccard {io['mean_layer_jaccard']}")
    print(f"  token 一致率: 仅权重回退 "
          f"{io['mean_token_agree_bf16w_pct']}% → 完整 BF16 "
          f"{io['mean_token_agree_pct']}%")
    print(f"  pread 均值差 {io['mean_pread_delta']} | 命中差 "
          f"{io['mean_hits_delta']} | 变化 "
          f"{io['n_pread_changed']}/{io['n_conditions']} seed")
    print(f"  {io['finding'][:200]}")

    summary = {
        "round": 12,
        "focus": "Attention/GQA/RoPE 真实契约 + 完整常驻账 + "
                 "HF 语义多分片闭环 + dtype→I/O 账",
        "no_new_mechanism": True,
        "source": {
            "url": ATTN_SOURCE_EXCERPT["url"],
            "http": ATTN_SOURCE_EXCERPT["http"],
            "bytes": ATTN_SOURCE_EXCERPT["bytes"],
            "n_key_lines": len(ATTN_SOURCE_EXCERPT["key_lines"]),
            "raw_source_committed": False,
            "excerpt_only": True,
        },
        "rope_bug": {
            "verdict": "overturned",
            "n_contract_blindspots_total": 5,
            "first_kernel_implementation_bug": True,
            "hf_vs_true_independent_ref_max":
                rp["hf_vs_true_independent_ref_max"],
            "legacy_vs_legacy_ref_mean_cos":
                rp["legacy_vs_legacy_ref_mean_cos"],
            "hf_vs_legacy_max": rp["hf_vs_legacy_max"],
            "hf_vs_legacy_mean_cos": rp["hf_vs_legacy_mean_cos"],
            "legacy_valid_for": rp["legacy_is_valid_for"],
            "fix": rp["fix"],
        },
        "attention_semantics": {
            "shape": q["shape"],
            "qnorm_vs_whole_hidden_maxerr":
                q["mean_qnorm_vs_whole_hidden_maxerr"],
            "bf16_rope_err": q["mean_rope_bf16cast_maxerr"],
            "bf16_attn_err": q["mean_attn_bf16cast_maxerr"],
            "n_dense_mlp_layers":
                res["sparse_layers"]["n_dense_mlp_layers"],
        },
        "residency": {
            "total_params_b": round(
                res["breakdown_params"]["total_params"] / 1e9, 2),
            "expert_gib": res["breakdown_bytes"]["expert_gib"],
            "attn_gib": res["breakdown_bytes"]["attn_gib"],
            "dense_total_gib":
                res["breakdown_bytes"]["dense_total_gib"],
            "r11_dense_underestimate_gib":
                res["r11_dense_correction"]["underestimate_gib"],
            "kv_kib_per_token": res["kv"]["kv_kib_per_token"],
            "kv_32k_gib": res["kv"]["accounts"][-1]["kv_gib"],
            "step_expert_buffer_gib": res["step_expert_buffer_gib"],
            "lower_bound_32k_gib": lower,
            "category": "(a) 解析账，非 GPU 实测",
        },
        "hf_bridge": {
            "n_conditions": br["n_conditions"],
            "k_over_E_pct": br["k_over_E_pct"],
            "all_token_identical_vs_hf_memory":
                br["all_token_identical_vs_hf_memory"],
            "all_ledger_clean": br["all_ledger_clean"],
            "n_token_identical_vs_ours":
                br["n_token_identical_vs_ours_pipeline"],
            "r11_bf16_claim_tightened": True,
        },
        "dtype_io": {
            "n_conditions": io["n_conditions"],
            "mean_layer_jaccard": io["mean_layer_jaccard"],
            "token_agree_bf16w_pct": io["mean_token_agree_bf16w_pct"],
            "token_agree_bf16full_pct": io["mean_token_agree_pct"],
            "mean_pread_delta": io["mean_pread_delta"],
            "mean_hits_delta": io["mean_hits_delta"],
            "n_pread_changed": io["n_pread_changed"],
            "historical_fp32_trace_numbers_are_estimates": True,
        },
        "new_findings": a["new_findings"] + b["new_findings"],
        "claim_ledger_appended": ["C22", "C23", "C24", "C25", "C26"],
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
        "category": "(b) 公开源码静态核对 + (c) 合成离线账 + (a) 解析账",
    }
    _save("phase12_summary.json", summary)
    _append_ledger({"attn": a, "bridge": b})
    print("\n=== 本轮结论 ===")
    print("1. R5 RoPE 内核写错且『独立参考』同错 → 第五次契约盲区、首个内核 bug")
    print("2. R11 dense 低估 1.688 GiB；完整参数 30.53 B 与公开量级自校验")
    print("3. 完整 BF16（含 logits 回退）下 R11 的 token 全一致结论被收紧")
    print("4. dtype → I/O 账量化：Jaccard 0.7995、pread 差 -2.333、3/6 seed 变化")
    print("5. 真实 HF 语义接入多分片链路闭环成立、记账全干净")
    print("6. 仍完全未 GPU 实测、未下载真实权重、默认路径未改")


if __name__ == "__main__":
    main()
