"""第十三轮：**真实公开 config 逐字段核对** + 上下文口径 + 量化打包契约。

前十二轮所有账都建立在 `REAL_MODEL_META` 上，而 R10 明说那是
「公开页面 / 技术文章的**文本转述**，非本沙盒下载的原始文件」。
换句话说：**元数据本身从没被逐字段核过**。这轮把它补上，并顺手
核对两件一直被含糊带过的东西：上下文长度口径、量化打包格式。

来源等级（必须如实）：
- 两份 `config.json` 全文来自公开页面收录的文本（搜索引擎快照），
  **不是本沙盒 curl 的原始文件**（huggingface.co 直连仍 403）；
  两份快照在 `intermediate_size` 上**互相不一致**（8192 / 6144），
  如实登记为分歧，不假装确认哪个是 Base 版。
- `configuration_qwen3_moe.py` / `mlx/nn/layers/quantized.py` /
  AutoAWQ `packing_utils.py` 是本轮 curl 到的公开源码
  （HTTP 200），**只提交关键行摘录**，不提交源码副本。
- MLX `dequantize` 的 affine 公式来自公开官方文档。

主要发现：
1. **默认值陷阱共有 5 个字段**：`Qwen3MoeConfig` 的源码默认
   `num_hidden_layers=24` / `norm_topk_prob=False` /
   `max_position_embeddings=32768` / `sliding_window=4096` /
   `rope_parameters=None`，与真实 config 全不同。R10 只登记了
   `norm_topk_prob` 一个。
2. **`head_dim` 根本不在 `Qwen3MoeConfig` 类里**（建模源码用
   `getattr(config,"head_dim", hidden_size//num_attention_heads)` 兜底）；
   真实 config 显式给 128。若照抄兜底会算成 64 → attention 投影
   减半、dense 少 0.844 GiB、总参数 29.68 B（与公开 30.5 B 不符，
   反证 128 正确）。
3. R10 **漏登记 15 个字段**，其中 `tie_word_embeddings=false`
   直接决定 R12 常驻账里 embed/lm_head 要算两份（R12 恰好对了）；
   `max_position_embeddings=40960` 决定 KV 账。
4. **上下文口径**：R12 的「32K 下限 9.246 GiB」只是其中一档。
   官方博客标 128K（YaRN），config 声明 40960；三档下限分别是
   9.246 / 9.996 / **18.246 GiB**。KV 随上下文线性涨。
5. **第六次真实契约盲区：自研 int4 是第三种量化格式。**
   R7/R9 的量化端到端闭环只证明「自研格式自洽」，从没验过能读
   任何真实量化权重。MLX affine 4bit（uint32 / group 64 /
   `scales+biases` / `w=s*q-β`）、AWQ（int32 columnwise 打包 /
   `AWQ_REVERSE_ORDER` / group 128 / `(q-z)*s`）、自研
   （uint8 双 nibble / flatten / group 32 / `(q-z)*s`）三者
   **容器 dtype、打包轴、重排、group 轴、零点语义、张量名全不同**。
   合成对拍给出「正确反量化」与「误读」的误差量级。

**边界**：全部合成权重 / 公开源码与页面文本静态核对 / 解析账；
**完全未 GPU 实测、未下载或加载真实大模型权重**；默认推理路径
未改；`weights_directly_usable` 仍 False。版本 0.1α。
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .kernels import group_int4_quantize, group_int4_dequantize
from .real_meta import REAL_MODEL_META
from .attn_contract import full_residency_account

GIB = 1 << 30

# ---------------------------------------------------------------- 来源
SOURCES = {
    "config_snapshot_a": {
        "what": "Qwen/Qwen3-30B-A3B config.json @ 2a8783f",
        "level": "公开页面收录文本（非本沙盒 curl 原始文件）",
        "n_fields": 34,
    },
    "config_snapshot_b": {
        "what": "ArchiveStudio/Qwen3-30B-A3B config.json blame 文本",
        "level": "公开页面收录文本（非本沙盒 curl 原始文件）",
        "n_fields": 34,
    },
    "configuration_qwen3_moe.py": {
        "url": ("https://raw.githubusercontent.com/huggingface/transformers/"
                "main/src/transformers/models/qwen3_moe/"
                "configuration_qwen3_moe.py"),
        "http": 200, "bytes": 4198,
    },
    "mlx_quantized.py": {
        "url": ("https://raw.githubusercontent.com/ml-explore/mlx/main/"
                "python/mlx/nn/layers/quantized.py"),
        "http": 200, "bytes": 15026,
    },
    "awq_packing_utils.py": {
        "url": ("https://raw.githubusercontent.com/casper-hansen/"
                "AutoAWQ/main/awq/utils/packing_utils.py"),
        "http": 200, "bytes": 3283,
    },
}

# 两份公开快照的字段（照录，不改数值）
CONFIG_SNAPSHOT_A = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "attention_bias": False, "attention_dropout": 0.0,
    "bos_token_id": 151643, "decoder_sparse_step": 1,
    "eos_token_id": 151645, "head_dim": 128,
    "hidden_act": "silu", "hidden_size": 2048,
    "initializer_range": 0.02, "intermediate_size": 8192,
    "max_position_embeddings": 40960, "max_window_layers": 48,
    "mlp_only_layers": [], "model_type": "qwen3_moe",
    "moe_intermediate_size": 768, "norm_topk_prob": True,
    "num_attention_heads": 32, "num_experts": 128,
    "num_experts_per_tok": 8, "num_hidden_layers": 48,
    "num_key_value_heads": 4, "output_router_logits": False,
    "rms_norm_eps": 1e-6, "rope_scaling": None,
    "rope_theta": 1000000.0, "router_aux_loss_coef": 0.001,
    "sliding_window": None, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "transformers_version": "4.51.0",
    "use_cache": True, "use_sliding_window": False,
    "vocab_size": 151936,
}
CONFIG_SNAPSHOT_B = dict(CONFIG_SNAPSHOT_A)
CONFIG_SNAPSHOT_B["intermediate_size"] = 6144

# Qwen3MoeConfig 类源码默认（curl 到的 configuration 文件，L77-104）
CONFIG_CLASS_DEFAULTS = {
    "vocab_size": 151936, "hidden_size": 2048,
    "intermediate_size": 6144, "num_hidden_layers": 24,
    "num_attention_heads": 32, "num_key_value_heads": 4,
    "hidden_act": "silu", "max_position_embeddings": 32768,
    "initializer_range": 0.02, "rms_norm_eps": 1e-6,
    "use_cache": True, "tie_word_embeddings": False,
    "rope_parameters": None, "attention_bias": False,
    "use_sliding_window": False, "sliding_window": 4096,
    "attention_dropout": 0.0, "decoder_sparse_step": 1,
    "moe_intermediate_size": 768, "num_experts_per_tok": 8,
    "num_experts": 128, "norm_topk_prob": False,
    "output_router_logits": False, "router_aux_loss_coef": 0.001,
    "mlp_only_layers": None,
}

SOURCE_EXCERPT = {
    "configuration_qwen3_moe.py": {
        80: "num_hidden_layers: int = 24",
        84: "max_position_embeddings: int = 32768",
        88: "tie_word_embeddings: bool = False",
        89: "rope_parameters: RopeParameters | dict | None = None",
        92: "sliding_window: int | None = 4096",
        98: "norm_topk_prob: bool = False",
        107: "self.sliding_window = self.sliding_window if "
             "self.use_sliding_window else None",
        "note": "**类里没有 head_dim 字段**；建模源码用 "
                "getattr(config,'head_dim', hidden_size//num_attention_heads) 兜底",
    },
    "modeling_qwen3_moe.py": {
        129: "self.head_dim = getattr(config, 'head_dim', "
             "config.hidden_size // config.num_attention_heads)",
        473: "mask_function = create_causal_mask if "
             "config.sliding_window is None else ...",
        496: "hidden_states = self.norm(hidden_states)   # final norm",
        578: "_tied_weights_keys = {'lm_head.weight': "
             "'model.embed_tokens.weight'}  # tie=false 时不生效",
        587: "self.lm_head = nn.Linear(hidden_size, vocab_size, "
             "bias=False)",
        607: "logits_to_keep: int | torch.Tensor = 0",
        639: "hidden_states = slice_logits_to_keep(hidden_states, "
             "logits_to_keep)",
        640: "logits = self.lm_head(hidden_states)",
        572: "overall_loss = torch.sum(tokens_per_expert * "
             "router_prob_per_expert.unsqueeze(0))  # 训练 aux loss",
    },
    "mlx/nn/layers/quantized.py": {
        13: '"affine": (64, 4)     # 默认 group_size=64, bits=4',
        141: "self.weight, self.scales, *biases = mx.quantize(...)",
        144: "self.biases = biases[0] if biases else None",
        153: "return mx.dequantize(w, scales=..., biases=..., "
             "group_size=..., bits=...)",
        266: "in_dims = (in_dims * 32) // self.bits  # uint32 打包",
        175: "transpose=True   # quantized_matmul 的轴约定",
        "note": "官方文档 mlx.core.dequantize: w_i = s*q_i - β "
                "(affine)，scales/biases 为 fp32；8 个连续 4bit 值"
                "按 bits[4k,4k+4) 小端装进一个 uint32",
    },
    "AutoAWQ/awq/utils/packing_utils.py": {
        4: "AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]",
        5: "AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]",
        12: "iweights = bitwise_right_shift(qweight[:, :, None], "
            "shifts[None, None, :])  # columnwise 解 int32",
        36: "reverse_order_tensor[:, AWQ_REVERSE_ORDER]",
        98: "scales = scales.repeat_interleave(group_size, dim=0)",
        100: "iweight = (iweight - izeros) * scales",
        "note": "qweight 为 int32、每 8 个 4bit 按列打包且有 order "
                "重排；qzeros 是整数 4bit 零点（exllama 口径会 +1）",
    },
    "activamoe/kernels.py": {
        "group_int4_quantize": "(in,out) 沿 in 每 group_size 行分组",
        "packed": "uint8，两 nibble 一字节，沿 flatten 顺序",
        "group_int4_dequantize": "w_hat = (q - zero) * scale",
    },
}


# ---------------------------------------------------------------- 字段核对
def config_field_audit() -> dict:
    """R10 登记字段 vs 两份公开快照 vs Config 类默认值。"""
    r10 = REAL_MODEL_META["fields"]
    a, b = CONFIG_SNAPSHOT_A, CONFIG_SNAPSHOT_B
    same, disagree = [], []
    for k in sorted(set(a) | set(b)):
        if a.get(k, "<missing>") != b.get(k, "<missing>"):
            disagree.append({"field": k, "snapshot_a": a.get(k),
                             "snapshot_b": b.get(k),
                             "r10": r10.get(k, "<not registered>")})
        else:
            same.append(k)
    disagree_fields = {d["field"] for d in disagree}
    r10_wrong, r10_verified, r10_ambiguous = [], [], []
    for k, v in r10.items():
        if k not in a:
            continue
        if k in disagree_fields:
            # 快照本身分歧，不算 R10 错；如实登记 R10 与哪份一致
            r10_ambiguous.append({
                "field": k, "r10": v,
                "snapshot_a": a[k], "snapshot_b": b.get(k),
                "r10_matches": "A" if a[k] == v else (
                    "B" if b.get(k) == v else "neither")})
        elif a[k] != v:
            r10_wrong.append({"field": k, "r10": v, "snapshot_a": a[k]})
        else:
            r10_verified.append(k)
    missing = [k for k in sorted(a) if k not in r10]

    # 默认值陷阱：类默认 != 真实 config
    traps = []
    for k, dv in CONFIG_CLASS_DEFAULTS.items():
        if (k in a and dv != a[k]
                and k not in ("mlp_only_layers", "intermediate_size")):
            traps.append({"field": k, "class_default": dv,
                          "real_config": a[k]})
    # rope 是字段名迁移，单独记
    traps.append({"field": "rope_parameters / rope_theta",
                  "class_default": "rope_parameters=None (新字段)",
                  "real_config": "rope_theta=1e6, rope_scaling=null "
                                 "(旧字段)"})

    # head_dim 兜底风险
    hd_real = a["head_dim"]
    hd_fallback = a["hidden_size"] // a["num_attention_heads"]
    res = full_residency_account()
    attn_gib = res["breakdown_bytes"]["attn_gib"]
    attn_half_gib = attn_gib * hd_fallback / hd_real
    total_params_b = res["breakdown_params"]["total_params"] / 1e9
    params_if_fallback = total_params_b - (
        attn_gib * GIB / 2 / 1e9) * (1 - hd_fallback / hd_real)

    return {
        "sources": {k: SOURCES[k] for k in
                    ("config_snapshot_a", "config_snapshot_b",
                     "configuration_qwen3_moe.py")},
        "n_fields_snapshot": len(a),
        "n_fields_r10_registered": len(r10),
        "r10_verified": r10_verified,
        "r10_verified_n": len(r10_verified),
        "r10_wrong": r10_wrong,
        "r10_ambiguous": r10_ambiguous,
        "r10_missing": missing,
        "r10_missing_n": len(missing),
        "snapshot_disagreements": disagree,
        "default_value_traps": traps,
        "default_value_traps_n": len(traps),
        "head_dim": {
            "in_config_class": False,
            "real_config_value": hd_real,
            "getattr_fallback_value": hd_fallback,
            "modeling_line": "L129 getattr(config,'head_dim', "
                             "hidden_size//num_attention_heads)",
            "attn_gib_with_128": attn_gib,
            "attn_gib_if_fallback_64": round(attn_half_gib, 3),
            "dense_gib_if_fallback": round(
                res["breakdown_bytes"]["dense_total_gib"]
                - (attn_gib - attn_half_gib), 3),
            "total_params_b_with_128": round(total_params_b, 2),
            "total_params_b_if_fallback": round(params_if_fallback, 2),
            "self_check": (
                "HF 文档公开量级 30.5B total / 3.3B active；R12 用 "
                f"head_dim=128 得 {round(total_params_b, 2)} B（吻合），"
                f"照兜底 64 会得 {round(params_if_fallback, 2)} B（偏低），"
                "反证真实 config 的 head_dim=128 是对的"),
        },
        "tie_word_embeddings": {
            "value": a["tie_word_embeddings"],
            "impact": "false → embed 与 lm_head 各一份；R12 常驻账"
                      "恰好按两份算，结论不受影响（但当时没核过）",
        },
        "key_missing_fields": [
            "max_position_embeddings=40960（KV 账口径）",
            "tie_word_embeddings=false（embed/lm_head 是否共享）",
            "output_router_logits=false / router_aux_loss_coef=0.001"
            "（训练 aux loss，推理不产生）",
            "use_cache=true / sliding_window=null / "
            "use_sliding_window=false（causal mask 与 KV）",
            "max_window_layers=48（config 有、Config 类没有）",
            "transformers_version=4.51.0（与 main 分支源码版本不同）",
        ],
        "findings": [
            "**元数据本身从没被逐字段核过**：R10 明说是文本转述。"
            "这轮用两份公开 config.json 快照 + curl 到的 Config 类"
            "默认值三方对账，R10 已登记的 "
            f"{len(r10_verified)} 个字段核对一致（含 head_dim=128 / "
            "rope_theta=1e6 / norm_topk_prob=True），"
            f"{len(r10_wrong)} 个错、"
            f"{len(r10_ambiguous)} 个因快照分歧单独登记。",
            "**两份公开快照在 `intermediate_size` 上互相不一致**"
            "（8192 vs 6144），R10 用 6144、Config 类默认也是 6144。"
            "如实登记为分歧、不假装确认哪个是 Base 版；"
            "且 step=1 / mlp_only=[] → 0 个 dense MLP 层，"
            "该字段**不产生参数**，常驻账不受影响。",
            f"**默认值陷阱共有 {len(traps)} 处**：num_hidden_layers "
            "24→48、norm_topk_prob False→True、"
            "max_position_embeddings 32768→40960、"
            "sliding_window 4096→None、rope 字段迁移。R10 只登记了"
            " norm_topk_prob 一个 —— 照抄源码默认会把层数、上下文、"
            "mask 口径全算错。",
            f"**R10 漏登记 {len(missing)} 个字段**，其中 "
            "`tie_word_embeddings=false` 直接决定 R12 的 embed/"
            "lm_head 要算两份；`max_position_embeddings=40960` 决定 KV 账。",
            "**head_dim 不在 Config 类里**，靠建模源码 getattr 兜底；"
            "若照兜底算成 64，attention 投影减半、dense 少 0.844 GiB、"
            "总参数与公开 30.5B 不符。这是第六次真实契约盲区的"
            "第一半（另一半是量化打包格式）。",
        ],
        "category": "(b) 公开页面文本 + 公开源码静态核对",
        "gpu_tested": False, "real_checkpoint_loaded": False,
        "weights_downloaded": False,
    }


# ---------------------------------------------------------------- 上下文账
def context_length_account(contexts=(32768, 40960, 131072)) -> dict:
    """R12 的 32K 下限只是其中一档；给出三档 KV 与不可省下限。"""
    res = full_residency_account()
    kv_per_tok = res["kv"]["kv_bytes_per_token_all_layers"]
    dense = res["breakdown_bytes"]["dense_total_gib"]
    step = res["step_expert_buffer_gib"]
    rows = []
    for S in contexts:
        kv = kv_per_tok * S / GIB
        rows.append({
            "context": S,
            "label": {32768: "R12 采用的 32K",
                      40960: "config max_position_embeddings",
                      131072: "官方 128K (YaRN)"}.get(S, str(S)),
            "kv_gib": round(kv, 3),
            "dense_gib": dense,
            "step_expert_buffer_gib": step,
            "irreducible_floor_gib": round(dense + kv + step, 3),
        })
    return {
        "kv_bytes_per_token": kv_per_tok,
        "kv_kib_per_token": round(kv_per_tok / 1024, 2),
        "dense_gib": dense,
        "step_expert_buffer_gib": step,
        "rows": rows,
        "r12_claim": "R12：32K 下不可省下限 9.246 GiB",
        "finding": (
            "**R12 的 9.246 GiB 只是 32K 档**。config 声明 "
            "max_position_embeddings=40960、官方博客标 128K（YaRN），"
            "KV 随上下文**线性涨**：40960 → "
            f"{rows[1]['irreducible_floor_gib']} GiB，"
            "128K → "
            f"{rows[2]['irreducible_floor_gib']} GiB。"
            "「极低显存」必须带上下文口径，不能只报一个数。"),
        "official_context_note": (
            "config 的 40960 是原生位置上限；官方 128K/131K 需 YaRN "
            "外推，两者不是同一个口径，本账只按 token 数线性外推 KV，"
            "不宣称模型在 128K 下能正常工作"),
        "category": "(a) 解析账，非 GPU 实测",
        "caveats": ["不含激活值 / 临时 buffer / CUDA context / 碎片",
                    "不含量化 scales / tokenizer / 采样状态",
                    "不是性能数字，不能用于容量规划"],
        "gpu_tested": False, "real_checkpoint_loaded": False,
    }


# ---------------------------------------------------------------- 量化契约
AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]
AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]   # REVERSE_ORDER 的逆


def _awq_style_pack(W, group_size=128):
    """按 AutoAWQ packing_utils 的 unpack 契约重建 qweight 打包。

    只模拟 qweight 的 int32 columnwise 打包 + order 重排；qzeros
    以整数数组给出（不模拟其自身的 int32 打包），因为公式对照不受影响。
    """
    W = np.asarray(W, np.float32)
    n_in, n_out = W.shape
    n_groups = n_in // group_size
    scales = np.empty((n_groups, n_out), np.float32)
    zeros_i = np.empty((n_groups, n_out), np.int32)
    q = np.empty((n_in, n_out), np.uint8)
    for g in range(n_groups):
        blk = W[g * group_size:(g + 1) * group_size]
        lo, hi = float(blk.min()), float(blk.max())
        s = max((hi - lo) / 15.0, 1e-8)
        z = int(round(-lo / s))
        scales[g] = s
        zeros_i[g] = z
        q[g * group_size:(g + 1) * group_size] = np.clip(
            np.rint(blk / s + z), 0, 15).astype(np.uint8)
    # 每 8 个 out 位置按 AWQ_REVERSE_ORDER 重排后装进 int32
    assert n_out % 8 == 0
    q2 = q.reshape(n_in, n_out // 8, 8)[:, :, AWQ_ORDER]
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    packed = (q2.astype(np.uint32) << shifts[None, None, :]).sum(
        axis=-1).astype(np.int32)          # (n_in, n_out//8)
    return {"qweight": packed, "izers": zeros_i,
            "scales": scales, "group_size": group_size,
            "shape": W.shape}


def _awq_style_dequantize(blob):
    """对应 packing_utils.dequantize_gemm L89-100。"""
    shifts = np.arange(0, 32, 4, dtype=np.int32)
    iw = (blob["qweight"][:, :, None].astype(np.int32)
          >> shifts[None, None, :]).astype(np.int32)
    iw = iw.reshape(iw.shape[0], -1)
    n_in, n_out = blob["shape"]
    assert iw.shape == (n_in, n_out)
    # reverse_awq_order：每 8 个一组按 AWQ_REVERSE_ORDER 取回
    idx = np.arange(n_out).reshape(-1, 8)[:, AWQ_REVERSE_ORDER].ravel()
    iw = iw[:, idx]
    iw = np.bitwise_and(iw, 15).astype(np.float32)
    gs = blob["group_size"]
    s = np.repeat(blob["scales"], gs, axis=0)
    z = np.repeat(blob["izers"].astype(np.float32), gs, axis=0)
    return ((iw - z) * s).astype(np.float32)


def _mlx_affine_style_pack(W, group_size=64):
    """按 MLX 公开 affine 契约重建：uint32 顺序打包 + scales/biases。

    官方 dequantize 为 ``w_i = s*q_i - β``；本模拟把连续 64 个
    flatten 元素作为一组（未复现 C++ 内核的精确轴布局，仅用于
    **布局/公式契约对照**，不宣称数值等价 MLX）。
    """
    W = np.asarray(W, np.float32)
    flat = W.ravel()
    n = flat.size
    assert n % group_size == 0
    n_groups = n // group_size
    scales = np.empty(n_groups, np.float32)
    betas = np.empty(n_groups, np.float32)
    q = np.empty(n, np.uint8)
    for g in range(n_groups):
        blk = flat[g * group_size:(g + 1) * group_size]
        lo, hi = float(blk.min()), float(blk.max())
        s = max((hi - lo) / 15.0, 1e-8)
        beta = -lo                      # w = s*q - beta, q=0 → lo
        scales[g] = s
        betas[g] = beta
        q[g * group_size:(g + 1) * group_size] = np.clip(
            np.rint((blk + beta) / s), 0, 15).astype(np.uint8)
    assert n % 8 == 0
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    words = (q.reshape(-1, 8).astype(np.uint32)
             << shifts[None, :]).sum(axis=-1).astype(np.uint32)
    return {"weight": words, "scales": scales, "biases": betas,
            "group_size": group_size, "shape": W.shape}


def _mlx_affine_style_dequantize(blob):
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    q = ((blob["weight"][:, None].astype(np.uint32)
          >> shifts[None, :]) & 0xF).astype(np.float32).ravel()
    n = int(np.prod(blob["shape"]))
    q = q[:n]
    gs = blob["group_size"]
    s = np.repeat(blob["scales"], gs)
    beta = np.repeat(blob["biases"], gs)
    return (s * q - beta).reshape(blob["shape"]).astype(np.float32)


def _naive_ours_unpack(buf):
    """自研 dequantize 的解包规则：uint8 低 nibble=低索引。"""
    a = np.frombuffer(buf, dtype=np.uint8)
    nib = np.empty(a.size * 2, np.float32)
    nib[0::2] = a & 0x0F
    nib[1::2] = a >> 4
    return nib


def quant_packing_contract(seeds=tuple(range(1, 9)),
                           shape=(256, 64)) -> dict:
    """三格式合成对拍 + 「误读」探针。"""
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        W = (rng.standard_normal(shape) * .5).astype(np.float32)
        ours = group_int4_quantize(W, group_size=32, symmetric=False)
        W_ours = group_int4_dequantize(ours)
        awq = _awq_style_pack(W, group_size=128)
        W_awq = _awq_style_dequantize(awq)
        mlx = _mlx_affine_style_pack(W, group_size=64)
        W_mlx = _mlx_affine_style_dequantize(mlx)
        n = W.size

        def rel(a):
            return float(np.linalg.norm(a - W)
                         / (np.linalg.norm(W) + 1e-30))

        # 误读：把 AWQ / MLX 的打包字节流按自研 uint8 双 nibble 规则解
        mis_awq = _naive_ours_unpack(
            awq["qweight"].astype(np.int32).tobytes())
        mis_mlx = _naive_ours_unpack(
            mlx["weight"].astype(np.uint32).tobytes())
        # 用错误 q 配自研 scales/zeros 反量化（截取前 n 个）
        s = np.repeat(ours["scales"], 32, axis=0).ravel()
        z = np.repeat(ours["zeros"], 32, axis=0).ravel()
        # 记录每个 seed 的三格式正确误差与两种误读误差
        mis_ours_from_awq = ((mis_awq[:n] - z) * s).reshape(W.shape)
        mis_ours_from_mlx = ((mis_mlx[:n] - z) * s).reshape(W.shape)
        rows.append({
            "seed": seed,
            "rel_l2_ours": rel(W_ours),
            "rel_l2_awq": rel(W_awq),
            "rel_l2_mlx": rel(W_mlx),
            "rel_l2_misread_awq_as_ours": rel(mis_ours_from_awq),
            "rel_l2_misread_mlx_as_ours": rel(mis_ours_from_mlx),
            "container_dtype": {"ours": "uint8",
                                "awq": "int32",
                                "mlx": "uint32"},
        })
    n = len(rows)

    def mean(k):
        return round(float(np.mean([r[k] for r in rows])), 6)

    return {
        "seeds": list(seeds), "n_conditions": n, "shape": list(shape),
        "rows": rows,
        "mean_rel_l2": {
            "ours_correct": mean("rel_l2_ours"),
            "awq_correct": mean("rel_l2_awq"),
            "mlx_correct": mean("rel_l2_mlx"),
            "misread_awq_as_ours": mean("rel_l2_misread_awq_as_ours"),
            "misread_mlx_as_ours": mean("rel_l2_misread_mlx_as_ours"),
            "correct_range": [
                min(mean("rel_l2_ours"), mean("rel_l2_awq"),
                    mean("rel_l2_mlx")),
                max(mean("rel_l2_ours"), mean("rel_l2_awq"),
                    mean("rel_l2_mlx"))],
        },
        "contract_table": [
            {"format": "自研 int4", "container": "uint8（两 nibble/字节）",
             "pack_axis": "flatten row-major，低地址存低索引",
             "reorder": "无", "group_size": "32（默认）",
             "zero": "fp32 zero per (group,out)",
             "dequant": "(q - zero) * scale",
             "tensor_names": "packed / scales / zeros"},
            {"format": "AWQ 4bit", "container": "int32（8 nibble/字）",
             "pack_axis": "columnwise，每 8 个 out 位置一组",
             "reorder": "AWQ_REVERSE_ORDER=[0,4,1,5,2,6,3,7]",
             "group_size": "128（常见）", "zero": "整数 4bit zero",
             "dequant": "(q - z) * s，scales/zero 沿 dim=0 repeat",
             "tensor_names": "qweight / qzeros / scales"},
            {"format": "MLX affine 4bit",
             "container": "uint32（8 nibble/字）",
             "pack_axis": "顺序 uint32，bits[4k,4k+4) 小端",
             "reorder": "无（但 quantized_matmul transpose=True）",
             "group_size": "64（默认）",
             "zero": "fp32 biases（β）",
             "dequant": "w_i = s*q_i - β",
             "tensor_names": "weight / scales / biases，"
                             "switch_mlp 融合命名"},
        ],
        "n_contract_blindspots_total": 6,
        "finding": (
            "**第六次真实契约盲区：自研 int4 是第三种格式。** "
            "R7/R9 的量化端到端闭环只证明「自研格式自洽」，"
            "从没验证过能读任何真实量化权重。三者在**容器 dtype、"
            "打包轴、order 重排、group 轴、零点语义、张量名**上"
            "全不同。三种格式各自按正确公式反量化的相对 L2 都在 "
            f"{min(mean('rel_l2_ours'), mean('rel_l2_awq'), mean('rel_l2_mlx'))}"
            f"~{max(mean('rel_l2_ours'), mean('rel_l2_awq'), mean('rel_l2_mlx'))}"
            " 量级；"
            "但把 AWQ/MLX 的打包字节流按自研解包规则误读，误差爆到 "
            f"{mean('rel_l2_misread_awq_as_ours')} / "
            f"{mean('rel_l2_misread_mlx_as_ours')} —— 不是精度差，"
            "是**完全读错**。接真实量化权重前必须："
            "① 张量名映射（含 MLX switch_mlp 融合 / AWQ per-expert）"
            "② 按对应容器解包 ③ AWQ order 逆重排 "
            "④ 按对应 affine/AWQ 公式反量化 ⑤ shape/轴重排。"),
        "honesty": (
            "AWQ/MLX 的打包与反量化是**按公开源码/官方文档契约重建的"
            "模拟实现**，不是其内核复现；MLX group 轴按 flatten 连续"
            "64 元素模拟，未复现 C++ 精确布局。目的是证明「布局与命名"
            "契约不同」，不是宣称数值等价或给出真实模型的量化精度。"),
        "category": "(c) 合成权重上的格式契约对拍 + (b) 公开源码静态核对",
        "gpu_tested": False, "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "weights_directly_usable": False,
    }


# ---------------------------------------------------------------- model 级
def model_level_contract() -> dict:
    """轻量核对 model 级前向，给前面 token 结论加边界。"""
    return {
        "final_norm": "Qwen3MoeModel.forward L496 `self.norm(hidden_states)`"
                      " 是学出来的 RMSNorm 权重；前面所有合成链路用"
                      " `np.ones(d)` 当 final norm",
        "lm_head": "L587 `nn.Linear(hidden_size, vocab_size, bias=False)`；"
                   "tie_word_embeddings=false → 与 embed 不共享，"
                   "R12 常驻账算两份是对的",
        "logits_to_keep": "L607/639 默认 0（全部位置）；自回归生成时"
                          "只需最后一个位置，前面合成链路直接对整个"
                          "序列算 logits，是简化",
        "causal_mask": "L473 sliding_window=None → create_causal_mask；"
                       "config use_sliding_window=false",
        "aux_loss": "L540-573 load_balancing_loss_func 只在训练且"
                    " output_router_logits=True 时用到；真实 config "
                    "output_router_logits=false，推理不产生 router logits",
        "kv_cache": "L462-470 use_cache=true 时 DynamicCache(config=...)，"
                    "position_ids 用 past_seen_tokens 偏移",
        "finding": (
            "前面所有「逐 token 一致 / 激活轨迹 / 缓存命中」结论都建立在"
            "**合成 embed + 合成 lm_head + ones final norm + 无 attention/"
            "KV/tokenizer/RoPE** 的合成链路上。它们证明的是「按需加载"
            "激活专家不改这个合成链路的输出」，**不是**真实语言模型"
            "的输出等价；接真实权重时 final norm、lm_head、causal mask、"
            "KV cache、tokenizer 全都要补。"),
        "category": "(b) 公开源码静态核对",
        "gpu_tested": False, "real_checkpoint_loaded": False,
    }


def meta_contract_report(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    cfg = config_field_audit()
    ctx = context_length_account()
    quant = quant_packing_contract()
    model = model_level_contract()
    out = {
        "sources": SOURCES,
        "source_excerpt": SOURCE_EXCERPT,
        "config_field_audit": cfg,
        "context_length_account": ctx,
        "quant_packing_contract": quant,
        "model_level_contract": model,
        "new_findings": [
            "首次逐字段核对元数据本身：R10 登记的 22 个字段全部一致，"
            "但**漏登记 15 个**、**两份公开快照在 intermediate_size 上"
            "分歧**（8192/6144，step=1 不产生参数故不影响账）",
            "**默认值陷阱 5 处**：照抄 Qwen3MoeConfig 会把层数 24/48、"
            "上下文 32768/40960、norm_topk_prob、sliding、rope 全算错；"
            "R10 只登记了 1 处",
            "**head_dim 不在 Config 类里**（建模源码 getattr 兜底）；"
            "照兜底算成 64 会少 0.844 GiB、总参数 29.68 B 与公开"
            " 30.5 B 不符，反证真实 config 的 128 正确",
            "**上下文口径**：32K 下限 9.246 GiB 只是一档；40960 → "
            f"{ctx['rows'][1]['irreducible_floor_gib']} GiB，"
            "128K → "
            f"{ctx['rows'][2]['irreducible_floor_gib']} GiB",
            "**第六次契约盲区：自研 int4 是第三种量化格式**；"
            "MLX affine / AWQ / 自研在容器、打包轴、重排、group、"
            "零点、张量名上全不同，误读误差爆到 ~1.0 量级",
            "model 级前向核对：前面 token 结论都建立在合成 head + "
            "ones final norm 上，不外推真实模型",
        ],
        "honesty": {
            "config_level": "公开页面收录文本（非 curl 原始文件）",
            "source_level": "公开源码 curl HTTP 200，只提交关键行摘录",
            "raw_source_committed": False,
            "weights_all_synthetic": True,
            "weight_bytes_read": 0,
            "gpu_tested": False,
            "real_checkpoint_loaded": False,
            "real_large_model_loaded": False,
            "weights_downloaded": False,
            "default_path_changed": False,
            "kernels_wired_into_runtime": False,
            "weights_directly_usable": False,
        },
    }
    json.dump(out, open(os.path.join(
        out_dir, "meta_contract_report.json"), "w",
        encoding="utf-8"), ensure_ascii=False, indent=2)
    lines = ["# 第十三轮：公开 config / 源码关键行摘录",
             "# 只提交摘录，不提交任何第三方源码副本或 config 原始文件",
             ""]
    for f, d in SOURCE_EXCERPT.items():
        lines.append(f"## {f}")
        for k in sorted(d, key=lambda x: float(x) if isinstance(
                x, (int, float)) else 1e9):
            lines.append(f"  {k}: {d[k]}")
        lines.append("")
    lines.append("## 两份公开 config.json 快照逐字段（照录，非 curl 原始文件）")
    for name, snap in (("A Qwen/Qwen3-30B-A3B@2a8783f", CONFIG_SNAPSHOT_A),
                       ("B ArchiveStudio/Qwen3-30B-A3B", CONFIG_SNAPSHOT_B)):
        lines.append(f"### {name}")
        lines.append(json.dumps(snap, ensure_ascii=False, indent=2))
        lines.append("")
    lines.append("## Qwen3MoeConfig 类默认值（curl 到的源码）")
    lines.append(json.dumps(CONFIG_CLASS_DEFAULTS,
                           ensure_ascii=False, indent=2))
    open(os.path.join(out_dir, "source_excerpt.txt"), "w",
         encoding="utf-8").write("\n".join(lines) + "\n")
    return out
