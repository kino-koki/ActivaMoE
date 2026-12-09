"""第七轮：把命名约定拿去和**真实 HF 建模源码**核对。

前六轮的命名适配只用**自己造的假头部**验证（自己验自己）。这一轮
从 GitHub raw 取 ``transformers`` 的 Qwen3-MoE / Mixtral 建模源码，
提取真实 state_dict 契约，再回头测现有正则 —— 结果挖出一个真问题：

> 最新 transformers 把专家权重存成**融合 3D 张量**
> ``mlp.experts.gate_up_proj (E, 2*ff, d)`` 与
> ``mlp.experts.down_proj (E, d, ff)``，
> **根本没有 per-expert 的独立名字**。
> 旧约定 ``experts.{e}.gate_proj.weight`` 在真实实现下 0 命中。

本模块做三件事：

1. ``check_against_real_spec()``：命中/漏项矩阵，如实报「旧约定 0 命中」；
2. 新增两套 ``*_fused`` 约定，能解析融合张量并从 shape 推 (E, ff, d)；
3. ``fused_expert_slices()``：算**激活专家 e 在两个大张量里的字节区间**，
   给出「融合格式下按需加载 = 2 次不连续 pread / 专家」的结构结论；
   并验证稀疏层规则（不是每层都有 MoE）。

**边界**：规范来源是公开**建模源码**，不是权重文件；本轮再次尝试下载
真实 checkpoint 仍被沙盒出网策略 403 拒绝。所以这是**源码级契约核对**，
不是「真实 checkpoint 已验证」。没有 GPU、没有加载真实大模型权重。
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from .naming import CONVENTIONS

# ---------------------------------------------------------------- 真实契约
# 来源：huggingface/transformers main 分支（GitHub raw，2026-12 抓取）
# 只记录从源码逐行读出的内容，不猜测。
REAL_SPEC = {
    "source": {
        "type": "公开建模源码（非权重文件）",
        "files": [
            "https://raw.githubusercontent.com/huggingface/transformers/main/"
            "src/transformers/models/qwen3_moe/modeling_qwen3_moe.py",
            "https://raw.githubusercontent.com/huggingface/transformers/main/"
            "src/transformers/models/mixtral/modeling_mixtral.py",
            "https://raw.githubusercontent.com/huggingface/transformers/main/"
            "src/transformers/models/qwen3_moe/configuration_qwen3_moe.py",
        ],
        "local_copies": "research/real_spec/",
        "weights_download_attempted": True,
        "weights_download_result": "403 policy_default_denied "
                                   "(huggingface.co / hf-mirror.com)",
        "real_checkpoint_loaded": False,
        "gpu_tested": False,
    },
    "qwen3moe_fused": {
        "module": "Qwen3MoeExperts / Qwen3MoeSparseMoeBlock / "
                  "Qwen3MoeTopKRouter",
        "expert_tensors": {
            "model.layers.{l}.mlp.experts.gate_up_proj": {
                "shape": "(E, 2*moe_intermediate_size, hidden_size)",
                "note": "nn.Parameter 3D 融合张量，gate 与 up 各占后半/前半；"
                        "源码 L241 用 .chunk(2, dim=-1) 拆开",
                "source_line": 219,
            },
            "model.layers.{l}.mlp.experts.down_proj": {
                "shape": "(E, hidden_size, moe_intermediate_size)",
                "note": "nn.Parameter 3D 融合张量",
                "source_line": 220,
            },
        },
        "router_tensor": "model.layers.{l}.mlp.gate.weight",
        "router_shape": "(num_experts, hidden_size)",
        "router_source_line": 257,
        "sparse_layer_rule": (
            "Qwen3MoeDecoderLayer L310-315: "
            "(layer_idx not in mlp_only_layers) and "
            "(num_experts > 0 and (layer_idx+1) % decoder_sparse_step == 0) "
            "→ SparseMoeBlock，否则是普通 Qwen3MoeMLP(dense)"),
        "config_defaults": {
            "num_experts": 128, "num_experts_per_tok": 8,
            "moe_intermediate_size": 768,
            "decoder_sparse_step": 1, "norm_topk_prob": False,
            "mlp_only_layers": [],
            "source": "configuration_qwen3_moe.py L94-98, L108",
        },
        "shared_expert_encoding": (
            "Qwen3MoeExperts.forward L231: one_hot(..., num_classes=E+1)，"
            "L237 expert_idx == num_experts 时 continue —— 共享专家作为"
            "额外的第 E 个路由类，但本 Experts 模块内不计算它"),
        "expert_mask_note": "L231-245 按 expert_hit 循环，只算被命中的专家",
        "act_fn": "ACT2FN[config.hidden_act]（SwiGLU 门控）",
        "norm": "Qwen3MoeRMSNorm（不是 LayerNorm）",
        "dtype": "模型权重 dtype 由 config 决定（常见 BF16）；"
                 "源码本身不写死 dtype",
    },
    "mixtral_fused": {
        "module": "MixtralExperts / MixtralSparseMoeBlock / "
                  "MixtralTopKRouter",
        "expert_tensors": {
            "model.layers.{l}.mlp.experts.gate_up_proj": {
                "shape": "(E, 2*intermediate_dim, hidden_dim)",
                "source_line": 65,
            },
            "model.layers.{l}.mlp.experts.down_proj": {
                "shape": "(E, hidden_dim, intermediate_dim)",
                "source_line": 66,
            },
        },
        "router_tensor": "model.layers.{l}.mlp.gate.weight",
        "router_source_line": 102,
        "decoder_layer_attr": "MixtralDecoderLayer L338: self.mlp = "
                             "MixtralSparseMoeBlock(config)",
        "note": "与 Qwen3-MoE 同构；旧式 block_sparse_moe / w1/w2/w3 "
                "命名在此版本源码里已不出现",
    },
    "what_this_changes": [
        "命名：真实实现无 per-expert 独立张量名，旧约定 0 命中",
        "形状：权重是 (E, ...) 的 3D 融合张量，不是 (in,out) 2D 列表",
        "I/O：激活专家 e 的字节分散在 gate_up_proj 与 down_proj "
              "两个不连续张量里 → 至少 2 次 pread / 专家",
        "层：decoder_sparse_step / mlp_only_layers 决定哪些层是 MoE，"
            "不能用 max(layer_idx)+1 当 MoE 层数",
        "共享专家：作为额外的第 E 个路由类，不是独立张量名",
    ],
}

# 新增两套融合约定（供 naming.py 注册）
FUSED_CONVENTIONS = {
    "qwen3moe_fused": {
        "desc": "transformers 最新版 Qwen3-MoE：3D 融合专家张量",
        "gate_up": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.experts\.gate_up_proj$"),
        "down": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.experts\.down_proj$"),
        "router": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.gate\.weight$"),
        "dense_mlp": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)"
            r"\.weight$"),
    },
    "mixtral_fused": {
        "desc": "transformers 最新版 Mixtral：3D 融合专家张量",
        "gate_up": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.experts\.gate_up_proj$"),
        "down": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.experts\.down_proj$"),
        "router": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.gate\.weight$"),
        "dense_mlp": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)"
            r"\.weight$"),
    },
}


# ---------------------------------------------------------------- 命中核对
def check_against_real_spec() -> dict:
    """旧约定 vs 真实源码契约：逐名字报命中，不给「全对」的错觉。"""
    # 真实 state_dict 会出现的名字（由源码属性名 + 模块层级拼出）
    real_names = [
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.mlp.gate.weight",
        "model.layers.3.mlp.experts.gate_up_proj",
        "model.layers.3.mlp.gate_proj.weight",   # 非 MoE 层的 dense MLP
        "model.layers.0.input_layernorm.weight",
    ]
    # 第十轮后 CONVENTIONS 里多了 mlx_switch_mlp（真实 MLX 变体）。
    # 为保持第七轮结论口径精确，legacy 只指 R7 时的 4 套分立约定。
    R7_LEGACY = {"mixtral_hf", "qwen3moe_hf", "switch_t5",
                 "activamoe_tiny"}
    rows = []
    for name, c in list(CONVENTIONS.items()):
        hits = [r for r in real_names if c["expert"].match(r)]
        rh = ([r for r in real_names
               if c.get("router") and c["router"].match(r)]
              if c.get("router") else [])
        kind = ("R10新增·MLX变体" if name == "mlx_switch_mlp"
                else "旧·分立命名" if name in R7_LEGACY
                else "其他")
        rows.append({"convention": name,
                     "kind": kind,
                     "expert_hits": len(hits),
                     "router_hits": len(rh),
                     "hit_names": hits + rh})
    for name, c in FUSED_CONVENTIONS.items():
        hits = ([r for r in real_names if c["gate_up"].match(r)]
                + [r for r in real_names if c["down"].match(r)])
        rh = [r for r in real_names if c["router"].match(r)]
        dense = [r for r in real_names if c["dense_mlp"].match(r)]
        rows.append({"convention": name,
                     "kind": "新·融合命名",
                     "expert_hits": len(hits),
                     "router_hits": len(rh),
                     "dense_mlp_hits": len(dense),
                     "hit_names": hits + rh})
    legacy = [r for r in rows if r["kind"] == "旧·分立命名"]
    return {
        "real_names_tested": real_names,
        "rows": rows,
        "legacy_total_expert_hits": sum(r["expert_hits"] for r in legacy),
        "fused_expert_hits": max(r["expert_hits"] for r in rows
                                 if r["kind"] == "新·融合命名"),
        "headline": (
            "4 套旧约定对真实最新 transformers 的融合专家张量 "
            "**expert 命中 0**（仅 router 名有 1 处对上）；"
            "此前「4/4 自动识别全对」只是在自造的假头部上成立，"
            "不能推广到真实 checkpoint。"),
        "severity": "G7 从「已解决」下调为「部分解决：旧格式可验、"
                    "真实融合格式本轮补上约定但仍未用真实权重文件验证」",
        "source_level": "建模源码（非权重文件）",
        "gpu_tested": False,
        "real_checkpoint_loaded": False,
    }


# ---------------------------------------------------------------- 融合切片
def fused_expert_slices(*, E: int, ff: int, d: int, dtype: str = "BF16",
                        gate_up_base: int = 0,
                        down_base: int = 1 << 30) -> dict:
    """算激活专家 e 在**两个融合 3D 张量**里的字节区间。

    真实 gate_up_proj shape (E, 2*ff, d)、down_proj shape (E, d, ff)，
    第 e 个专家是各自张量里一段连续切片，但两张量彼此不相邻。

    返回「按需加载 e 需要几次 pread、读多少字节」，并和第六轮
    「一个专家 = 一个连续 slot」假设对照。
    """
    itemsize = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
    gu_per = 2 * ff * d * itemsize
    dn_per = d * ff * itemsize
    total_per = gu_per + dn_per
    slices = []
    for e in range(E):
        slices.append({
            "expert": e,
            "gate_up": [gate_up_base + e * gu_per,
                        gate_up_base + (e + 1) * gu_per],
            "down": [down_base + e * dn_per,
                     down_base + (e + 1) * dn_per],
            "bytes": total_per,
            "n_reads": 2,
        })
    contiguous = all(
        slices[i]["down"][0] == slices[i]["gate_up"][1]
        for i in range(E))
    return {
        "config": {"E": E, "ff": ff, "d": d, "dtype": dtype,
                   "itemsize": itemsize,
                   "gate_up_base": gate_up_base,
                   "down_base": down_base},
        "shapes": {"gate_up_proj": [E, 2 * ff, d],
                   "down_proj": [E, d, ff]},
        "gate_up_bytes_per_expert": gu_per,
        "down_bytes_per_expert": dn_per,
        "total_bytes_per_expert": total_per,
        "n_pread_per_expert": 2,
        "slices": slices[:4],
        "n_slices_total": len(slices),
        "two_tensors_are_contiguous": contiguous,
        "finding": (
            "融合格式下「只加载激活专家」不是读 1 个连续 slot，"
            "而是从 gate_up_proj 与 down_proj 两个**不相邻**的大张量"
            "各切一片 → 每专家至少 2 次 pread。第六轮合成链路假设"
            "「一个专家 = 一个连续 slot」，该假设是自定义格式的便利，"
            "不是真实 HF 契约；缓存槽位与预取粒度需按「双张量切片」"
            "重新设计。总字节数与分立格式相同（3*ff*d*itemsize），"
            "省的是驻留不是字节。"),
        "category": "(c) 从真实源码 shape 推出的结构计算，非 I/O 实测",
        "gpu_tested": False,
        "real_checkpoint_loaded": False,
    }


def sparse_layer_account(total_layers: int, decoder_sparse_step: int = 1,
                         mlp_only_layers=None) -> dict:
    """按真实源码 L310-315 规则算哪些层是 MoE。"""
    mlp_only = set(mlp_only_layers or [])
    moe_layers = [l for l in range(total_layers)
                  if (l not in mlp_only)
                  and (l + 1) % decoder_sparse_step == 0]
    return {
        "total_layers": total_layers,
        "decoder_sparse_step": decoder_sparse_step,
        "mlp_only_layers": sorted(mlp_only),
        "n_moe_layers": len(moe_layers),
        "moe_layers": moe_layers,
        "n_dense_layers": total_layers - len(moe_layers),
        "naive_max_layer_plus_one": total_layers,
        "finding": (
            f"按源码规则，{total_layers} 层里只有 {len(moe_layers)} 层是 "
            f"MoE；此前用 max(layer_idx)+1 推断 MoE 层数在 "
            f"decoder_sparse_step>1 或 mlp_only_layers 非空时会高估，"
            f"进而高估专家槽位总量与驻留账。"),
        "source_line": "Qwen3MoeDecoderLayer L310-315",
        "gpu_tested": False,
    }


# ---------------------------------------------------------------- 总探针
def spec_probe(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    chk = check_against_real_spec()
    sl = fused_expert_slices(E=8, ff=32, d=16, dtype="BF16",
                             gate_up_base=0, down_base=1 << 20)
    sparse = sparse_layer_account(total_layers=12,
                                  decoder_sparse_step=2,
                                  mlp_only_layers=[0, 3])
    out = {
        "real_spec": REAL_SPEC,
        "legacy_vs_real": chk,
        "fused_slices": sl,
        "sparse_layers": sparse,
        "new_conventions": list(FUSED_CONVENTIONS),
        "n_new_conventions": len(FUSED_CONVENTIONS),
        "honesty": {
            "spec_source": "GitHub raw 上的 transformers 建模源码",
            "weights_download_attempted": True,
            "weights_download_result": "403 被沙盒出网策略拒绝",
            "real_checkpoint_loaded": False,
            "real_large_model_loaded": False,
            "gpu_tested": False,
            "default_path_changed": False,
            "what_this_proves": "源码级契约核对 + 从真实 shape 推出的"
                                "结构计算；补上融合命名约定",
            "what_this_does_not_prove": "不代表任一真实 checkpoint 已被"
                                        "解析或加载；融合约定的 shape 推断"
                                        "仍只用合成头部验证",
        },
        "category": "(a?) 不，是 (c)：公开源码静态核对 + 结构计算",
    }
    json.dump(out, open(os.path.join(out_dir, "spec_probe.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    return out
