#!/usr/bin/env python3
"""第十三轮：真实公开 config 逐字段核对 + 上下文口径 + 量化打包契约。

    python research/run_phase13.py

产出：
    research/meta_contract/meta_contract_report.json
    research/meta_contract/source_excerpt.txt
    research/phase13_summary.json
    research/claim_ledger.md                     追加 C27–C31

**不新增机制**：把前十二轮一直当作地基、却从没核过的
`REAL_MODEL_META` 逐字段对账，补上下文口径，并证伪「自研量化
闭环能接真实量化权重」。
全部为公开页面文本 / 公开源码静态核对 / 合成权重离线对拍 / 解析账，
**完全未 GPU 实测、未下载或加载真实大模型权重**。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")

from activamoe.meta_contract import (                 # noqa: E402
    meta_contract_report, SOURCES, CONFIG_SNAPSHOT_A,
    CONFIG_SNAPSHOT_B, CONFIG_CLASS_DEFAULTS)


def _save(name, obj):
    p = os.path.join(RES, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def _append_ledger(r):
    p = os.path.join(RES, "claim_ledger.md")
    cur = open(p, encoding="utf-8").read() if os.path.isfile(p) else ""
    if "第十三轮追加" in cur:
        return
    c = r["config_field_audit"]
    x = r["context_length_account"]
    q = r["quant_packing_contract"]
    add = f"""

---

## 第十三轮追加（元数据 / 上下文 / 量化打包契约）

> 本节独立追加，不改写上表历史结论的状态计数。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C27 | R10 的真实元数据「文本转述」可直接作地基 | ✅ **已核对，但需补全** | 两份公开 config.json 快照 + curl 到的 Config 类默认值三方对账：R10 已登记 **{c['r10_verified_n']}** 字段一致、**0** 错、**1** 因快照分歧单列（`intermediate_size` 8192/6144，step=1 不产生参数）；**漏登记 {c['r10_missing_n']} 个字段**，其中 `tie_word_embeddings=false` 决定 embed/lm_head 两份、`max_position_embeddings=40960` 决定 KV 账 |
| C28 | `head_dim` 可照 `Qwen3MoeConfig` 源码默认推 | ❌ **已推翻（第六次契约盲区第一半）** | `head_dim` **不在 Config 类里**（建模 L129 用 `getattr` 兜底）；真实 config 显式 **128**。照兜底算成 64 → attention 投影减半、dense **2.871→2.027 GiB**、总参数 **30.53→30.08 B**（与 HF 文档 30.5B 不符，反证 128 正确）。另发现**默认值陷阱 {c['default_value_traps_n']} 处**（层数 24/48、上下文 32768/40960、norm_topk_prob、sliding、rope 字段迁移），R10 只登记了 1 处 |
| C29 | R12 的 9.246 GiB 是「极低显存下限」 | 📐 **必须带上下文口径** | 32K → **{x['rows'][0]['irreducible_floor_gib']} GiB**；config `max_position_embeddings=40960` → **{x['rows'][1]['irreducible_floor_gib']} GiB**；官方 128K（YaRN）→ **{x['rows'][2]['irreducible_floor_gib']} GiB**。KV **{x['kv_kib_per_token']} KiB/token** 随上下文线性涨 |
| C30 | R7/R9 的 int4 量化端到端闭环能接真实量化权重 | ❌ **已推翻（第六次契约盲区第二半）** | MLX affine 4bit（uint32 / group 64 / `scales+biases` / `w=s·q-β`）、AWQ（int32 columnwise + `AWQ_REVERSE_ORDER` / group 128 / `(q-z)·s`）、自研（uint8 双 nibble / flatten / group 32 / `(q-z)·s`）**容器、打包轴、重排、group、零点、张量名全不同**；正确反量化相对 L2 **{q['mean_rel_l2']['correct_range'][0]}~{q['mean_rel_l2']['correct_range'][1]}**，误读爆到 **{q['mean_rel_l2']['misread_awq_as_ours']} / {q['mean_rel_l2']['misread_mlx_as_ours']}** |
| C31 | 前面「逐 token 一致 / 激活轨迹 / 缓存命中」可外推真实模型 | 🔶 **需限定** | 所有链路都是**合成 embed + 合成 lm_head + `ones` final norm + 无 attention/KV/tokenizer/RoPE**；真实 L496 是学出来的 final norm、L587 `lm_head` 独立（tie=false）、L473 causal mask、L462 DynamicCache。结论只证明「按需加载激活专家不改*这条合成链路*的输出」 |

**本轮仍完全未 GPU 实测、未下载或加载真实大模型权重**；config 快照是
公开页面收录文本（非 curl 原始文件），源码只提交关键行摘录；量化
对拍的 AWQ/MLX 打包是按公开契约**重建的模拟**，不是其内核复现。
"""
    open(p, "a", encoding="utf-8").write(add)


def main():
    print("=== [1] 来源等级 ===")
    for k, v in SOURCES.items():
        if "url" in v:
            print(f"  {k}: HTTP {v['http']} / {v['bytes']} B")
        else:
            print(f"  {k}: {v['level']}")
    print("  摘录: research/meta_contract/source_excerpt.txt")

    r = meta_contract_report(os.path.join(RES, "meta_contract"))
    c = r["config_field_audit"]
    print("\n=== [2] config 逐字段核对 ===")
    print(f"  快照 {c['n_fields_snapshot']} 字段 | R10 登记 "
          f"{c['n_fields_r10_registered']} | 一致 "
          f"{c['r10_verified_n']} | 错 {len(c['r10_wrong'])} | "
          f"分歧 {len(c['r10_ambiguous'])}")
    print(f"  漏登记 {c['r10_missing_n']} 个 | 默认值陷阱 "
          f"{c['default_value_traps_n']} 处")
    print(f"  快照分歧: {c['snapshot_disagreements']}")
    print(f"  traps: {[t['field'] for t in c['default_value_traps']]}")
    hd = c["head_dim"]
    print(f"  head_dim: 真实 {hd['real_config_value']} / 兜底 "
          f"{hd['getattr_fallback_value']} | dense "
          f"{hd['dense_gib_if_fallback']} GiB | 参数 "
          f"{hd['total_params_b_if_fallback']} B")
    print(f"  {hd['self_check']}")

    x = r["context_length_account"]
    print("\n=== [3] 上下文口径（KV 与不可省下限）===")
    print(f"  KV {x['kv_kib_per_token']} KiB/token | dense "
          f"{x['dense_gib']} GiB | 单步专家缓冲 "
          f"{x['step_expert_buffer_gib']} GiB")
    for row in x["rows"]:
        print(f"  {row['label']:<28s} {row['context']:>7d} → KV "
              f"{row['kv_gib']:.3f} GiB, 下限 "
              f"{row['irreducible_floor_gib']} GiB")
    print(f"  {x['finding'][:180]}")

    q = r["quant_packing_contract"]
    print("\n=== [4] 量化打包契约（8 seed 合成对拍）===")
    print(f"  正确反量化: {q['mean_rel_l2']}")
    print(f"  误读 AWQ→自研 {q['mean_rel_l2']['misread_awq_as_ours']} | "
          f"MLX→自研 {q['mean_rel_l2']['misread_mlx_as_ours']}")
    for t in q["contract_table"]:
        print(f"  {t['format']:<18s} {t['container']:<22s} "
              f"group={t['group_size']:<12s} {t['dequant']}")
    print(f"  {q['finding'][:200]}")

    m = r["model_level_contract"]
    print("\n=== [5] model 级前向边界 ===")
    print(f"  {m['final_norm'][:120]}")
    print(f"  {m['lm_head'][:120]}")
    print(f"  {m['finding'][:180]}")

    summary = {
        "round": 13,
        "focus": "真实公开 config 逐字段核对 + 上下文口径 + "
                 "量化打包契约 + model 级边界",
        "no_new_mechanism": True,
        "sources": {
            "config_snapshots": "公开页面收录文本，非 curl 原始文件",
            "n_config_fields": len(CONFIG_SNAPSHOT_A),
            "n_config_class_defaults": len(CONFIG_CLASS_DEFAULTS),
            "curl_sources_n": 3,
            "raw_source_committed": False,
            "excerpt_only": True,
        },
        "config_audit": {
            "r10_verified_n": c["r10_verified_n"],
            "r10_wrong_n": len(c["r10_wrong"]),
            "r10_ambiguous_n": len(c["r10_ambiguous"]),
            "r10_missing_n": c["r10_missing_n"],
            "snapshot_disagreements": c["snapshot_disagreements"],
            "default_value_traps_n": c["default_value_traps_n"],
            "tie_word_embeddings": c["tie_word_embeddings"]["value"],
        },
        "head_dim": {
            "real": hd["real_config_value"],
            "fallback": hd["getattr_fallback_value"],
            "in_config_class": False,
            "dense_gib_correct": 2.871,
            "dense_gib_if_fallback": hd["dense_gib_if_fallback"],
            "total_params_b_correct": hd["total_params_b_with_128"],
            "total_params_b_if_fallback":
                hd["total_params_b_if_fallback"],
        },
        "context": {
            "kv_kib_per_token": x["kv_kib_per_token"],
            "rows": x["rows"],
            "r12_is_only_one_bucket": True,
        },
        "quant": {
            "n_contract_blindspots_total": 6,
            "n_conditions": q["n_conditions"],
            "correct_range": q["mean_rel_l2"]["correct_range"],
            "misread_awq_as_ours":
                q["mean_rel_l2"]["misread_awq_as_ours"],
            "misread_mlx_as_ours":
                q["mean_rel_l2"]["misread_mlx_as_ours"],
            "n_formats": 3,
            "reconstructed_simulation_only": True,
        },
        "model_level": {
            "synthetic_head_and_ones_final_norm": True,
            "no_attention_kv_tokenizer_rope": True,
        },
        "new_findings": r["new_findings"],
        "claim_ledger_appended": ["C27", "C28", "C29", "C30", "C31"],
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
        "category": "(b) 公开文本/源码静态核对 + (c) 合成对拍 + (a) 解析账",
    }
    _save("phase13_summary.json", summary)
    _append_ledger(r)
    print("\n=== 本轮结论 ===")
    print("1. 元数据本身首次逐字段核对：18 一致 / 0 错 / 1 分歧 / 15 漏登记")
    print("2. 默认值陷阱 5 处；head_dim 不在 Config 类，兜底 64 会少 0.844 GiB")
    print("3. 上下文口径：9.246 只是 32K 档；40960→9.996、128K→18.246 GiB")
    print("4. 第六次契约盲区：自研 int4 是第三种量化格式，误读误差 ~1.21")
    print("5. 所有 token 结论都建立在合成 head + ones final norm 上")
    print("6. 仍完全未 GPU 实测、未下载真实权重、默认路径未改")


if __name__ == "__main__":
    main()
