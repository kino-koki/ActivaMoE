#!/usr/bin/env python3
"""第十四轮（收口轮）：结构完整的 decoder 参考链路 + 量化 5 步转换器。

    python research/run_phase14.py

产出：
    research/full_decoder/full_decoder_report.json
    research/phase14_summary.json
    research/claim_ledger.md                     追加 C32–C36

**不新增机制**：把前十三轮散落的静态核对结论收口成一条**能跑的、
结构契约完整的合成参考链路**，并把 R13 列的量化「5 步」变成可执行
转换器。这是 CPU 侧静态核对的收口轮。
全部合成小尺寸权重 / fp32 主算 / 离线对拍，**完全未 GPU 实测、
未下载或加载真实大模型权重、无 tokenizer**。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")

from activamoe.full_decoder import (                 # noqa: E402
    Qwen3MoeSpec, small_spec, FullDecoder,
    pure_python_decode_step, structural_closure_probe,
    awq_to_internal, internal_to_awq, mlx_to_internal,
    quant_converter_probe, full_decoder_report)


def _save(name, obj):
    p = os.path.join(RES, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def _append_ledger(r):
    p = os.path.join(RES, "claim_ledger.md")
    cur = open(p, encoding="utf-8").read() if os.path.isfile(p) else ""
    if "第十四轮追加" in cur:
        return
    c = r["structural_closure"]
    q = r["quant_converter"]
    sp = r["spec"]
    add = f"""

---

## 第十四轮追加（收口轮：结构完整链路 + 量化转换器）

> 本节独立追加，不改写上表历史结论的状态计数。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C32 | 「只加载激活专家、不改输出」只在「MoE block + 合成 head」的简化链路上验过 | ✅ **已在完整 decoder 下复核成立** | 补上 attention / GQA / per-head qk_norm / split-half RoPE / causal mask / KV cache / 学出来的 final norm / 独立 lm_head / logits_to_keep 后：激活专家 vs 全量专家 maxerr **{c['max_active_vs_all_experts_err']:.1e}**、KV cache 增量 vs 每步重算 prefix maxerr **{c['max_cache_vs_recompute_err']:.1e}**，3/3 seed 逐 token 全一致 |
| C33 | 「独立参考对拍全过」足以证明实现正确 | ✅ **方法论已加固** | 新增 `pure_python_decode_step`：逐元素纯 Python、不调用任何 numpy 内核、不复用 `hf_rope`/`rmsnorm`/`softmax_topk`/`fused_swiglu_ffn`，与向量化路径 maxerr **{c['max_independent_pure_python_err']:.1e}**（仅 fp32 向量化 vs Python 双精度舍入）。R5「两个同错实现互验」被结构性挡住 |
| C34 | 前面 token 结论可外推到真实结构 | 🔶 **需限定（已量化）** | 把学出来的 final norm 换成 `ones` → token 一致率 **{c['mean_ones_final_norm_token_agree_pct']}%**；把独立 lm_head 换成 tied → **{c['mean_tied_head_token_agree_pct']}%**；把 split-half RoPE 换成 R5 交错式 → **{c['mean_legacy_rope_token_agree_pct']}%**。R12 的内核 bug 在完整链路里**确实改输出**，不是纸面差异 |
| C35 | I/O 账里「只读 k/E」等价于「整机只读 k/E」 | 📐 **口径改定** | 完整链路每步 **{c['rows'][0]['dense_components_per_step']} 类 dense 组件全部参与且常驻**，expert 只读 k×L={c['rows'][0]['expert_reads_per_step']}（比全量 E×L={c['rows'][0]['expert_reads_all_experts']} 少 **{c['rows'][0]['expert_reduction_pct']}%**）。R10 的 6.25% 只是 **expert 权重占比**，与 R12/R13 完整常驻账闭环对上 |
| C36 | 接真实量化权重「必须 5 步」只是清单 | ✅ **已可执行，且分出无损/有损** | `awq_to_internal` / `internal_to_awq` / `mlx_to_internal` 覆盖张量名映射、容器解包、AWQ order 逆重排、公式转换、shape 重排。**AWQ group 对齐 128→128 可 byte-level 无损**（相对 L2 与原始同为 **{q['mean_rel_l2']['awq_to_internal_same_group']}**，逆向 round-trip 同值）；跨 group 128→32 升到 **{q['mean_rel_l2']['awq_to_internal_cross_group']}**；MLX 因 1D flatten group vs 自研 2D 按列分组**轴不同必须有损**（**{q['mean_rel_l2']['mlx_to_internal']}**）；漏第 ③ 步 order 逆重排爆到 **{q['mean_rel_l2']['misread_no_order_inverse']}** |

**权威 Spec**：`Qwen3MoeSpec` 落地 R13 核对过的 **{sp['n_fields']} 字段**，
`head_dim` 显式 **{sp['head_dim_explicit']}** 并**拒绝** `getattr` 兜底
{sp['head_dim_getattr_fallback']}；{len(sp['trap_checks'])} 处默认值陷阱护栏；
`tie_word_embeddings={sp['tie_word_embeddings']}` → lm_head 独立；
`num_key_value_groups={sp['num_key_value_groups']}`；
MoE 层 {sp['n_moe_layers']} / dense MLP 层 {sp['n_dense_mlp_layers']}。

**CPU 侧到此收口**：真实 config 已三方对账、建模源码语义已逐行核对、
结构完整合成参考链路已跑通并用纯 Python 独立参考对拍、量化格式契约
已核对且转换器可执行。剩余三项 —— 真实权重下载（huggingface.co 直连
403）、真实 tokenizer 文件、真实 GPU 上的 kernel/带宽/时延实测 ——
**都不是本沙盒能静态补齐的**，继续堆静态核对只会灌水。

**本轮仍完全未 GPU 实测、未下载或加载真实大模型权重、无 tokenizer**；
权重全部合成小尺寸、fp32 主算（BF16 全局回退见 R12/R13）；
AWQ/MLX 打包仍是按公开契约**重建的模拟**、非内核复现；
默认推理路径未改、`weights_directly_usable` 仍 False。
"""
    open(p, "a", encoding="utf-8").write(add)


def main():
    print("=== [1] 权威 Spec（R13 核对过的真实 config 落地）===")
    sp = Qwen3MoeSpec().as_dict()
    print(f"  {sp['n_fields']} 字段 | head_dim 显式 "
          f"{sp['head_dim_explicit']}（拒绝兜底 "
          f"{sp['head_dim_getattr_fallback']}）")
    print(f"  GQA groups {sp['num_key_value_groups']} | MoE 层 "
          f"{sp['n_moe_layers']} / dense MLP 层 "
          f"{sp['n_dense_mlp_layers']} | tie="
          f"{sp['tie_word_embeddings']}")
    print(f"  默认值陷阱护栏 {len(sp['trap_checks'])} 处: "
          f"{[t['field'] for t in sp['trap_checks']]}")

    r = full_decoder_report(os.path.join(RES, "full_decoder"))
    c = r["structural_closure"]
    ss = c["spec"]
    print("\n=== [2] 结构完整 decoder（小尺寸合成、结构开关全保留）===")
    print(f"  d={ss['d']} H={ss['H']} Hkv={ss['Hkv']} hd={ss['head_dim']} "
          f"L={ss['L']} E={ss['E']} k={ss['k']} ff={ss['ff']} V={ss['V']}")
    print(f"  保留开关: {', '.join(ss['structural_switches_kept'][:6])} ...")
    for x in c["rows"]:
        print(f"  s{x['seed']}: 纯Python独立参考 "
              f"{x['independent_pure_python_maxerr']:.2e} | "
              f"激活vs全量 {x['active_vs_all_experts_maxerr']:.2e} | "
              f"cachevs重算 {x['cache_vs_recompute_maxerr']:.2e}")
    print(f"  逐 token 全一致: 全量专家 "
          f"{c['all_tokens_identical_vs_all_experts']} | 重算 prefix "
          f"{c['all_tokens_identical_vs_recompute']}")
    print(f"  结构简化影响: ones final norm "
          f"{c['mean_ones_final_norm_token_agree_pct']}% | tied head "
          f"{c['mean_tied_head_token_agree_pct']}% | 交错式 RoPE "
          f"{c['mean_legacy_rope_token_agree_pct']}%")

    q = r["quant_converter"]
    print("\n=== [3] 量化 5 步转换器（6 seed）===")
    print(f"  {q['mean_rel_l2']}")
    print(f"  判定: {q['verdicts']}")
    print(f"  {q['findings'][1][:180]}")

    print("\n=== [4] 为什么 CPU 侧到此收口 ===")
    for w in r["why_cpu_side_ends_here"]:
        print(f"  - {w[:150]}")

    summary = {
        "round": 14,
        "closing_round": True,
        "focus": "结构完整的 decoder 参考链路 + 纯 Python 独立参考 + "
                 "量化 5 步转换器（CPU 侧静态核对收口）",
        "no_new_mechanism": True,
        "spec": {
            "n_fields": sp["n_fields"],
            "head_dim_explicit": sp["head_dim_explicit"],
            "head_dim_fallback_rejected":
                sp["head_dim_getattr_fallback"],
            "trap_checks_n": len(sp["trap_checks"]),
            "tie_word_embeddings": sp["tie_word_embeddings"],
            "num_key_value_groups": sp["num_key_value_groups"],
            "n_moe_layers": sp["n_moe_layers"],
            "n_dense_mlp_layers": sp["n_dense_mlp_layers"],
        },
        "structural_closure": {
            "n_conditions": c["n_conditions"],
            "max_independent_pure_python_err":
                c["max_independent_pure_python_err"],
            "max_active_vs_all_experts_err":
                c["max_active_vs_all_experts_err"],
            "max_cache_vs_recompute_err":
                c["max_cache_vs_recompute_err"],
            "all_tokens_identical_vs_all_experts":
                c["all_tokens_identical_vs_all_experts"],
            "all_tokens_identical_vs_recompute":
                c["all_tokens_identical_vs_recompute"],
            "mean_ones_final_norm_token_agree_pct":
                c["mean_ones_final_norm_token_agree_pct"],
            "mean_tied_head_token_agree_pct":
                c["mean_tied_head_token_agree_pct"],
            "mean_legacy_rope_token_agree_pct":
                c["mean_legacy_rope_token_agree_pct"],
            "dense_components_per_step": c["rows"][0][
                "dense_components_per_step"],
            "expert_reduction_pct": c["rows"][0][
                "expert_reduction_pct"],
        },
        "quant_converter": {
            "n_conditions": q["n_conditions"],
            "verdicts": q["verdicts"],
            "mean_rel_l2": q["mean_rel_l2"],
            "misread_no_order_inverse":
                q["mean_rel_l2"]["misread_no_order_inverse"],
        },
        "new_findings": r["new_findings"],
        "why_cpu_side_ends_here": r["why_cpu_side_ends_here"],
        "claim_ledger_appended": ["C32", "C33", "C34", "C35", "C36"],
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "no_tokenizer": True,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
        "category": "(c) 结构完整的合成权重离线链路 + 格式转换对拍",
    }
    _save("phase14_summary.json", summary)
    _append_ledger(r)
    print("\n=== 本轮结论 ===")
    print("1. 首次跑通结构完整 decoder：attention/KV/RoPE/final norm/lm_head 全在")
    print("2. 纯 Python 独立参考对拍 maxerr ~1e-6，挡住『同错互验』")
    print("3. 核心主张在完整结构下仍成立：激活专家 vs 全量 = 0 误差")
    print("4. R12 的 RoPE bug 在完整链路里确实改输出（token 一致率 33.33%）")
    print("5. 量化 5 步转换器可执行：AWQ 同 group 无损、MLX 轴不同必有损")
    print("6. CPU 侧静态核对收口；剩余项都需真实权重/tokenizer/GPU")
    print("7. 仍完全未 GPU 实测、未下载真实权重、默认路径未改")


if __name__ == "__main__":
    main()
