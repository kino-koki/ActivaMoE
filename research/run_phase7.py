#!/usr/bin/env python3
"""第七轮：把命名约定拿去和**真实 HF 建模源码**核对（一键复现）。

    python research/run_phase7.py

产出：
    research/real_spec/source_manifest.json   源码来源 + 关键行摘录
    research/real_spec/spec_probe.json        旧约定命中矩阵 / 融合切片 / 稀疏层
    research/gap_revision_v7.json            G7 下调后的权威三态（1/4/6）
    research/phase7_summary.json

**边界**：规范来源 = GitHub raw 上的 transformers 公开建模源码；
本轮再次尝试下载真实 checkpoint 仍被沙盒出网策略 403 拒绝。
所以是**源码级契约核对**，不是「真实权重已验证」。
没有 GPU、没有加载真实大模型权重、没有改默认推理路径。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")
SPEC = os.path.join(RES, "real_spec")

from activamoe.spec_check import (              # noqa: E402
    spec_probe, check_against_real_spec, REAL_SPEC,
    fused_expert_slices, sparse_layer_account, FUSED_CONVENTIONS)
from activamoe.naming import (                  # noqa: E402
    parse_fused_offsets, compatibility_report, parse_named_offsets,
    SEMANTIC_GAP)

# 只保留来源与关键行摘录，不把第三方完整源码副本提交进仓库
SOURCE_LINES = {
    "modeling_qwen3_moe.py": {
        219: "self.gate_up_proj = nn.Parameter(torch.empty("
             "self.num_experts, 2 * self.intermediate_dim, "
             "self.hidden_dim))",
        220: "self.down_proj = nn.Parameter(torch.empty("
             "self.num_experts, self.hidden_dim, "
             "self.intermediate_dim))",
        231: "expert_mask = torch.nn.functional.one_hot("
             "top_k_index, num_classes=self.num_experts + 1)",
        237: "if expert_idx == self.num_experts:",
        241: "gate, up = nn.functional.linear(current_state, "
             "self.gate_up_proj[expert_idx]).chunk(2, dim=-1)",
        257: "self.weight = nn.Parameter(torch.zeros("
             "self.num_experts, self.hidden_dim))",
        311: "config.num_experts > 0 and (layer_idx + 1) % "
             "config.decoder_sparse_step == 0",
        313: "self.mlp = Qwen3MoeSparseMoeBlock(config)",
        315: "self.mlp = Qwen3MoeMLP(config, "
             "intermediate_size=config.intermediate_size)",
    },
    "modeling_mixtral.py": {
        65: "self.gate_up_proj = nn.Parameter(torch.empty("
            "self.num_experts, 2 * self.intermediate_dim, "
            "self.hidden_dim))",
        66: "self.down_proj = nn.Parameter(torch.empty("
            "self.num_experts, self.hidden_dim, "
            "self.intermediate_dim))",
        102: "self.weight = nn.Parameter(torch.empty("
             "self.num_experts, self.hidden_dim))",
        338: "self.mlp = MixtralSparseMoeBlock(config)",
    },
    "configuration_qwen3_moe.py": {
        94: "decoder_sparse_step: int = 1",
        95: "moe_intermediate_size: int = 768",
        96: "num_experts_per_tok: int = 8",
        97: "num_experts: int = 128",
        98: "norm_topk_prob: bool = False",
        108: "self.mlp_only_layers = [] if self.mlp_only_layers "
             "is None else self.mlp_only_layers",
    },
}


def _save(name, obj):
    p = os.path.join(RES, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def _fused_fake_header():
    """造一份**合成融合头部**验证 parse_fused_offsets（不读数据区）。"""
    import math
    import struct
    p = os.path.join(SPEC, "fake_fused_qwen3.safetensors")
    E, ff, d = 8, 32, 16
    tensors, blobs, off = {}, [], 0

    def put(name, shape, dtype="BF16"):
        nonlocal off
        n = 2 * int(math.prod(shape))
        tensors[name] = {"dtype": dtype, "shape": list(shape),
                         "data_offsets": [off, off + n]}
        blobs.append(bytes(n)); off += n

    for l in (0, 2, 4):     # 模拟 decoder_sparse_step=2 的稀疏层
        put(f"model.layers.{l}.mlp.experts.gate_up_proj", [E, 2 * ff, d])
        put(f"model.layers.{l}.mlp.experts.down_proj", [E, d, ff])
        put(f"model.layers.{l}.mlp.gate.weight", [E, d])
    put("model.layers.1.mlp.gate_proj.weight", [d, ff])  # dense MLP 层
    head = json.dumps({**tensors,
                       "__metadata__": {"synthetic": True,
                                        "not_a_real_checkpoint": True}},
                      separators=(",", ":")).encode()
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for b in blobs:
            f.write(b)
    return p


def _gap_v7():
    """G7 下调后的权威三态；保留 v5 作为历史状态。"""
    full, kernel_only, only_real, need_real = [], [], [], []
    for g in SEMANTIC_GAP:
        gid = g["id"]
        if gid == "G2":
            full.append(gid)                       # 完整 CPU 可验
        elif gid in ("G1", "G3", "G6", "G7"):
            kernel_only.append(gid)                # 仅内核/约定 CPU 可验
            need_real.append(gid)                  # 但仍需真实权重端到端
        else:                                     # G4, G5：连内核都没验
            only_real.append(gid)
            need_real.append(gid)
    return {
        "revision": 7,
        "supersedes": "gap_revision.json (v5: 2/3/5)",
        "reason": (
            "第七轮与真实 transformers 建模源码核对发现：最新实现把专家"
            "权重存成 3D 融合张量（mlp.experts.gate_up_proj / down_proj），"
            "没有 per-expert 独立名字；旧 4 套约定在真实规范下 "
            "**expert 命中 0**。此前『G7 已解决 / 4/4 自动识别全对』"
            "只是在自造假头部上成立，不能推广到真实 checkpoint。"),
        "g7_revision": {
            "was": "完整 CPU 可验（本模块解决）",
            "now": "仅内核/约定 CPU 可验 + 仍需真实 checkpoint 验证",
            "legacy_conventions_real_expert_hits": 0,
            "new_conventions_added": list(FUSED_CONVENTIONS),
            "parse_fused_offsets_verified_on": "合成融合假头部（非真实权重）",
            "real_spec_source": "GitHub raw transformers 建模源码",
            "real_checkpoint_loaded": False,
        },
        "three_state": {
            "full_cpu_verifiable": full,
            "kernel_or_convention_only_cpu": kernel_only,
            "only_real_weights_gpu_no_cpu_check": only_real,
            "still_requires_real_weights_gpu": need_real,
            "note": "前三类互斥（1+4+2=7）；第四类是重叠视图"
                    "（含前两类中仍需真实权重对齐的项），不是独立分区",
        },
        "n_full_cpu": len(full),
        "n_kernel_only": len(kernel_only),
        "n_only_real": len(only_real),
        "n_need_real": len(need_real),
        "n_gaps": len(SEMANTIC_GAP),
        "counts_consistent": (
            len(full) + len(kernel_only) + len(only_real)
            == len(SEMANTIC_GAP)
            and len(need_real) == len(kernel_only) + len(only_real)
            and set(full).isdisjoint(kernel_only + only_real)),
        "weights_directly_usable": False,
        "headline": (
            "P5/G7 的准确状态：内核写对了 + 合成计算图链路闭环 + "
            "与真实建模源码核对过契约；但**真实 checkpoint 一个都没加载过**，"
            "且刚发现旧命名约定对真实融合格式 0 命中。"
            "7 项 gap 里 6 项仍需真实权重 + GPU 端到端对齐。"),
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
    }


def main():
    os.makedirs(SPEC, exist_ok=True)
    print("=== [1] 真实源码来源与关键行摘录 ===")
    manifest = {
        "source_type": "公开建模源码（非权重文件）",
        "license": "Apache-2.0 (huggingface/transformers)",
        "urls": REAL_SPEC["source"]["files"],
        "fetch_result": "HTTP 200，GitHub raw 可达",
        "weights_download_attempted": True,
        "weights_download_result": REAL_SPEC["source"][
            "weights_download_result"],
        "note": "只保留来源 URL + 关键行号/摘录，不提交第三方完整源码副本",
        "key_lines": SOURCE_LINES,
    }
    _save("real_spec/source_manifest.json", manifest)
    for f, lines in SOURCE_LINES.items():
        print(f"  {f:36s} 摘录 {len(lines)} 行")

    print("\n=== [2] 旧约定 vs 真实规范 ===")
    probe = spec_probe(SPEC)
    chk = probe["legacy_vs_real"]
    for x in chk["rows"]:
        extra = (f" dense={x.get('dense_mlp_hits', '-')}"
                 if "dense_mlp_hits" in x else "")
        print(f"  {x['convention']:18s} {x['kind']:12s} "
              f"expert={x['expert_hits']} router={x['router_hits']}"
              f"{extra}")
    print(f"  旧约定 expert 总命中 = {chk['legacy_total_expert_hits']} "
          f"| 融合约定命中 = {chk['fused_expert_hits']}")
    print(f"  {chk['headline'][:110]}")

    print("\n=== [3] 融合张量按专家切片 ===")
    s = probe["fused_slices"]
    print(f"  shape {s['shapes']} | 每专家 {s['total_bytes_per_expert']}B "
          f"/ {s['n_pread_per_expert']} 次 pread | "
          f"两张量连续? {s['two_tensors_are_contiguous']}")
    print(f"  {s['finding'][:120]}")
    sp = probe["sparse_layers"]
    print(f"  稀疏层: {sp['total_layers']} 层 step={sp['decoder_sparse_step']} "
          f"→ MoE {sp['n_moe_layers']} 层 {sp['moe_layers']}，"
          f"朴素推断高估 {sp['naive_max_layer_plus_one'] - sp['n_moe_layers']} 层")

    print("\n=== [4] parse_fused_offsets 用合成融合头部验证 ===")
    fake = _fused_fake_header()
    r = parse_fused_offsets(fake)
    print(f"  MoE 层 {r['moe_layers']} | dense 层 "
          f"{r['n_dense_mlp_layers']} | 专家条目 "
          f"{r['n_expert_entries']} | 错误 {r['n_integrity_errors']} "
          f"| 每专家 pread {r['n_pread_per_expert']}")
    _save("real_spec/fused_offset_table.json", r)

    print("\n=== [5] G7 下调后的权威三态 ===")
    g7 = _gap_v7()
    _save("gap_revision_v7.json", g7)
    print(f"  v5: 2/3/5 → v7: {g7['n_full_cpu']}/"
          f"{g7['n_kernel_only']}/{g7['n_need_real']} "
          f"| 计数自洽 {g7['counts_consistent']}")
    print(f"  {g7['headline'][:120]}")

    summary = {
        "round": 7,
        "focus": "与真实 HF 建模源码核对命名契约（不重复已否决机制）",
        "spec_source": "GitHub raw transformers 建模源码",
        "weights_download_attempted": True,
        "weights_download_result": "403 policy_default_denied",
        "real_checkpoint_loaded": False,
        "legacy_expert_hits_on_real_names":
            chk["legacy_total_expert_hits"],
        "fused_expert_hits": chk["fused_expert_hits"],
        "new_conventions_added": list(FUSED_CONVENTIONS),
        "parse_fused_offsets_ok": r["n_integrity_errors"] == 0
                                  and r["n_expert_entries"] == 24,
        "n_pread_per_expert_fused": s["n_pread_per_expert"],
        "sparse_layers_naive_overestimate":
            sp["naive_max_layer_plus_one"] - sp["n_moe_layers"],
        "gap_v7": {"n_full_cpu": g7["n_full_cpu"],
                   "n_kernel_only": g7["n_kernel_only"],
                   "n_need_real": g7["n_need_real"],
                   "counts_consistent": g7["counts_consistent"]},
        "p5_status": "内核写对了 + 合成链路闭环 + 真实建模源码契约核对；"
                     "真实 checkpoint 端到端仍未做",
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "weights_directly_usable": False,
        "category": "(c) 公开源码静态核对 + 结构计算",
    }
    _save("phase7_summary.json", summary)
    print("\n=== 本轮结论 ===")
    print("1. 旧 4 套命名约定对真实最新 transformers 融合张量 "
          "**expert 命中 0** —— 此前 4/4 只是自造假头部自验")
    print("2. 真实格式下激活专家 = 两个不相邻大张量各切一片 → "
          "2 次 pread/专家，第六轮「单连续 slot」是自定义便利")
    print("3. decoder_sparse_step / mlp_only_layers 下 MoE 层数会被"
          "朴素推断高估（12 层实测 5 层）")
    print("4. G7 从『已解决』下调，gap 三态 2/3/5 → 1/4/6")
    print("5. 仍完全未 GPU 实测、未下载真实权重、默认路径未改")


if __name__ == "__main__":
    main()
