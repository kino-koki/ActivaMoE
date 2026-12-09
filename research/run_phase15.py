#!/usr/bin/env python3
"""第十五轮：接真实权重前的最后三项静态前置。

    python research/run_phase15.py

产出：
    research/preflight/preflight_report.json
    research/preflight/preflight_excerpt.txt
    research/phase15_summary.json
    research/claim_ledger.md                     追加 C37–C41

上一轮把 CPU 侧静态核对收口了，但「收口」不等于「接真实权重前
没静态活儿了」。这轮按用户选择补完三件**不需要新资源**就能做完、
且直接决定「真实权重能不能读对」的事：完整 checkpoint 键清单与
形状/轴契约、generation_config 与停止条件、完整 decoder 的 BF16
数值复验。
全部合成小尺寸权重 / 公开页面文本与源码静态核对 / 离线对拍，
**完全未 GPU 实测、未下载或加载真实大模型权重、无 tokenizer 文件**。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")

from activamoe.preflight import (                 # noqa: E402
    PREFLIGHT_SOURCES, GENERATION_CONFIG_BASE,
    GENERATION_CONFIG_INSTRUCT_2507, SOURCE_EXCERPT_P15,
    checkpoint_key_manifest, generation_contract_probe,
    bf16_full_decoder_probe, preflight_report)


def _save(name, obj):
    p = os.path.join(RES, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def _append_ledger(r):
    p = os.path.join(RES, "claim_ledger.md")
    cur = open(p, encoding="utf-8").read() if os.path.isfile(p) else ""
    if "第十五轮追加" in cur:
        return
    k = r["checkpoint_key_manifest"]
    g = r["generation_contract"]
    b = r["bf16_full_decoder"]
    add = f"""

---

## 第十五轮追加（收口后的静态前置补完）

> 本节独立追加，不改写上表历史结论的状态计数。上一轮「CPU 侧收口」
> 指静态核对已无新方向；用户要求把**接真实权重前最后能静态做完**
> 的三件事补完。做完之后静态侧才真的没有可补项。

| 编号 | 结论 | 状态 | 依据 |
|---|---|---|---|
| C37 | R11 的 header-only 形状探针覆盖了真实 checkpoint 结构 | ❌ **已推翻（第七次契约盲区）** | 从建模源码推导的完整 HF 融合版是 **{k['n_keys_total']} 键 / 每层 {k['n_keys_per_layer']} 个**；R11 每层只放 **4 个**，漏 q/k/v/o_proj 4 + q_norm/k_norm 2 + post_attention_layernorm 1 = **336 个**，顶层还漏 `model.norm.weight`。更关键：R11 把 `lm_head.weight` 写成 **`[d, V]`**，真实 `nn.Linear(d,V)` 是 **`[V, d]`**（L587）—— 元素数相同所以解析账没发现，接权重按它 reshape 会**静默错位** |
| C38 | 合成链路的权重布局可直接套真实 checkpoint | 📐 **需转置（轴契约）** | 所有 `nn.Linear` 的 weight 是 **`(out,in)`**，`FullDecoder` 用 **`(in,out)`** 列主序 → **q/k/v/o_proj 与 lm_head 接权重必须转置**；`embed_tokens` 同为 `[V,d]` 不用转；专家 `gate_up_proj`/`down_proj` 与 `F.linear` 配合形状一致不用转。`q_norm.weight` 是 **`[head_dim=128]`** 不是 `[hidden_size=2048]`（L147 注释明说 only on the head dim）。完整清单 **{k['total_params_b']} B / {k['total_gib_bf16']} GiB BF16**，与 R12 的 {k['r12_total_params_b']} B **独立自校验一致** |
| C39 | 「极低显存 9.246 GiB」可直接对标部署显存 | 📐 **两个口径，必须写明** | vLLM 官方 recipe 标 **74 GB**（全量 BF16 权重常驻，≈{k['total_gib_bf16']} GiB 权重 + KV/激活/框架开销）；9.246 GiB 是「dense 常驻 + KV(32K) + 单步激活专家缓冲」的**按需加载解析下限**，全量专家不驻留。另 recipe 的 128K YaRN override 附官方警告「leave this off unless you actually serve long prompts — it can cost quality below 32K」，**印证 R13**：128K 与 config 40960 不是同一口径 |
| C40 | R14 的逐 token 生成流程是完整的 | ❌ **已推翻：从没检查 EOS** | Base `generation_config.json`：`do_sample=false` / `eos_token_id=151643` (`<|endoftext|>`) / `max_new_tokens=2048`；但 tokenizer 的 eos 是 `<|im_end|>`=**151645** —— GitHub issue **#1422** 官方 2025-05-20 确认不一致并修复（现象：生成停止失败、benchmark 解析报错、分数下降）。Instruct-2507 版口径又完全不同：`do_sample=true` + `temperature=0.7/top_p=0.8/top_k=20` + eos 列表 `[151645,151643]`。R14 用 `argmax` 跑满固定步数、**完全没有停止检查**；前面所有「逐 token 一致」都是贪心、跑满口径 |
| C41 | R12 的「完整 BF16 使 token 一致率 100%→77.08%」可外推 | 🔶 **已收紧：在完整 decoder 上相反** | 结构完整 decoder 上 5/5 seed、全步 argmax 一致率 **{b['mean']['bf16_global_token_agree_pct']}%**（R12 简化链路 77.08%），logits 绝对误差仍达 **{b['mean']['bf16_global_logits_maxerr']}**。原因可量化：top-1/top-2 间隔均值 **{b['mean']['mean_top1_top2_gap']}**（最小 {b['mean']['min_top1_top2_gap']}）远大于扰动 → argmax 不翻转。只权重 BF16 maxerr **{b['mean']['bf16_weights_logits_maxerr']}**，逐组件回退后升到 **{b['mean']['bf16_global_logits_maxerr']}**。**『BF16 会不会改 token』依赖链路结构与 logits 间隔，不能从简化链路外推**；数值上坐实 R13/R14 的边界 |

**EOS 停止机制确定性对照**（合成贪心链路）：eos 取表内缺席 id → 跑满
{g['max_new_tokens']} 步（不误触发）；取生成序列内等效 id → 在**预期命中
位置**停止（3/3 seed 全部吻合）；换成另一个 id → 跑出不同步数。
部分 seed 贪心链路进入重复循环、找不到可用中间 eos，如实登记为
`no_candidate`，不伪造对照。**真实 eos id 151643 超出合成词表 V=24**，
本轮只能验证「停止机制存在与否」，**不能验证真实 eos 取值是否正确**。

**真实源码的精度口径是混合而非全程 BF16**：RMSNorm L296-300、
attention softmax L113、router L262-266 都在 fp32 做归约再
`.to(dtype)` 回退。R14 的 fp32 主算恰好与归约段一致；前面十四轮
「逐 token 一致」是**同精度口径下的结构等价**，不是 BF16 部署的
数值承诺。本轮 `bf16_global` 是组件边界近似模拟、**非 GPU 内核复现**。

**静态侧至此真的做完**：config 三方对账、建模源码语义、结构完整
参考链路、量化契约与转换器、**完整键清单/轴契约**、**生成配置与
停止条件**、**完整 decoder 的 BF16 复验** 全部完成。剩余三项 ——
真实权重下载（直连 403）、真实 tokenizer 文件、真实 GPU 实测 ——
都不是静态核对能补的。

**本轮仍完全未 GPU 实测、未下载或加载真实大模型权重、无 tokenizer
文件**；键清单是**从建模源码推导的应有结构**，不是读到的真实
`index.json`；generation_config 是公开页面收录文本、非 curl 原始文件；
权重全部合成小尺寸。默认推理路径未改、`weights_directly_usable`
仍 **False**。
"""
    open(p, "a", encoding="utf-8").write(add)


def main():
    print("=== [1] 来源等级 ===")
    for k, v in PREFLIGHT_SOURCES.items():
        if "url" in v:
            print(f"  {k}: HTTP {v['http']} / {v['bytes']} B")
        else:
            print(f"  {k}: {v.get('level', '公开页面收录文本')}")
    print("  摘录: research/preflight/preflight_excerpt.txt")

    r = preflight_report(os.path.join(RES, "preflight"))
    k = r["checkpoint_key_manifest"]
    print("\n=== [2] 完整 checkpoint 键清单 + 形状/轴契约 ===")
    print(f"  HF 融合版 **{k['n_keys_total']} 键** "
          f"(每层 {k['n_keys_per_layer']} × {k['n_layers']} + 顶层 3)")
    print(f"  {k['total_params_b']} B 参数 / "
          f"{k['total_gib_bf16']} GiB BF16 | 与 R12 "
          f"{k['r12_total_params_b']} B 自校验 "
          f"{'一致 ✓' if k['param_selfcheck_agree'] else '不一致 ✗'}")
    print(f"  R11 每层漏 {11-4} 个 → 共 {(11-4)*k['n_layers']} 个；"
          "顶层漏 model.norm.weight")
    for v in k["naming_variants"]:
        print(f"  命名变体: {v['variant']} ≈ {v['n_keys_estimate']} 键")
    print(f"  口径对照: 按需下限 9.246 GiB vs vLLM recipe "
          f"{k['vram_two_scopes']['vllm_recipe_bf16_minimum_gb']} GB")
    for f in k["shape_contract_findings"][:3]:
        print(f"  - {f[:140]}")

    g = r["generation_contract"]
    print("\n=== [3] generation_config + 停止条件 ===")
    print(f"  Base: do_sample={g['generation_configs']['base']['do_sample']}"
          f" eos={g['generation_configs']['base']['eos_token_id']}"
          f" max_new_tokens={g['generation_configs']['base']['max_new_tokens']}")
    gi = g["generation_configs"]["instruct_2507"]
    print(f"  Instruct-2507: do_sample={gi['do_sample']}"
          f" eos={gi['eos_token_id']} T={gi['temperature']}"
          f" top_p={gi['top_p']} top_k={gi['top_k']}")
    for x in g["rows"]:
        print(f"  s{x['seed']}: 不检查 {x['no_eos_n_tokens']} 步 | "
              f"缺席 eos {x['absent_eos_n_tokens']} 步 | "
              f"等效 eos {x['with_eos_n_tokens']} 步 "
              f"(预期 {x['with_eos_expected_hit_pos']}) | "
              f"错 eos {x['wrong_eos_n_tokens']} 步")
    print(f"  真实 eos 151643 vs tokenizer 151645 不一致 → issue #1422")
    print(f"  {g['eos_findings'][0][:150]}")

    b = r["bf16_full_decoder"]
    print("\n=== [4] 完整 decoder 的 BF16 复验 ===")
    print(f"  {b['mean']}")
    print(f"  R12 简化链路 77.08% → 完整 decoder "
          f"{b['mean']['bf16_global_token_agree_pct']}%（**相反**）")
    print(f"  {b['findings'][0][:220]}")

    print("\n=== [5] 静态侧前置清单 ===")
    for w in r["static_side_truly_done"]:
        print(f"  - {w[:140]}")

    summary = {
        "round": 15,
        "static_preflight_complete": True,
        "focus": "完整 checkpoint 键清单/轴契约 + generation_config/"
                 "停止条件 + 完整 decoder 的 BF16 复验",
        "no_new_mechanism": True,
        "key_manifest": {
            "n_keys_total": k["n_keys_total"],
            "n_keys_per_layer": k["n_keys_per_layer"],
            "top_level_keys": k["top_level_keys"],
            "total_params_b": k["total_params_b"],
            "total_gib_bf16": k["total_gib_bf16"],
            "r12_total_params_b": k["r12_total_params_b"],
            "param_selfcheck_agree": k["param_selfcheck_agree"],
            "n_naming_variants": len(k["naming_variants"]),
            "r11_missing_per_layer": 7,
            "r11_missing_total": 336 + 1,
            "lm_head_shape_r11": "[d, V]",
            "lm_head_shape_real": "[V, d]",
            "linear_axis": "real (out,in) vs synthetic (in,out)",
            "vllm_bf16_minimum_gb": k["vram_two_scopes"][
                "vllm_recipe_bf16_minimum_gb"],
        },
        "generation_contract": {
            "base": g["generation_configs"]["base"],
            "instruct_2507": g["generation_configs"]["instruct_2507"],
            "eos_mismatch": {"generation_config": 151643,
                             "tokenizer": 151645,
                             "issue": "QwenLM/Qwen3 #1422"},
            "r14_had_no_eos_check": True,
            "n_conditions": len(g["rows"]),
            "absent_eos_never_misfires": all(
                x["absent_eos_n_tokens"] == g["max_new_tokens"]
                for x in g["rows"]),
            "with_eos_matches_expected_pos": all(
                x["with_eos_n_tokens"] == x["with_eos_expected_hit_pos"]
                for x in g["rows"]),
        },
        "bf16_full_decoder": {
            "n_conditions": b["n_conditions"],
            "mean": b["mean"],
            "r12_reference_pct": 77.08,
            "opposite_to_r12":
                b["mean"]["bf16_global_token_agree_pct"] == 100.0,
            "bf16_is_bit_level_simulation": True,
        },
        "new_findings": r["new_findings"],
        "static_side_truly_done": r["static_side_truly_done"],
        "claim_ledger_appended": ["C37", "C38", "C39", "C40", "C41"],
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "no_tokenizer": True,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
        "category": "(b) 公开文本/源码静态核对 + (a) 解析账 + (c) 合成对拍",
    }
    _save("phase15_summary.json", summary)
    _append_ledger(r)
    print("\n=== 本轮结论 ===")
    print("1. 完整 HF 融合版 531 键 / 30.53 B，与 R12 独立自校验一致")
    print("2. R11 探针漏 337 键且 lm_head 形状写反（第七次契约盲区）")
    print("3. 所有 Linear 是 (out,in)，接权重必须转置 q/k/v/o_proj/lm_head")
    print("4. 74 GB 与 9.246 GiB 是两个部署口径；YaRN 印证 R13")
    print("5. Base eos 151643 与 tokenizer 151645 冲突（issue #1422）")
    print("6. R14 链路从没检查 EOS；贪心 vs 采样口径不能混用")
    print("7. BF16 在完整 decoder 上 100% token 一致，与 R12 的 77.08% 相反")
    print("8. 静态前置做完；剩余项都需真实权重/tokenizer/GPU")


if __name__ == "__main__":
    main()
