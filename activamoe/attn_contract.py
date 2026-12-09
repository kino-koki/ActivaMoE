"""第十二轮：**Attention / GQA / RoPE 真实契约** + 完整常驻账修正。

前十一轮反复对外说「P5 里 attention / KV / RoPE 未适配」，但一直没
真去读那部分源码。这轮 curl `transformers` main
`modeling_qwen3_moe.py`（HTTP 200 / 30363 B），逐行核对 attention
段，**只提交关键行摘录**。结果抓到本仓库迄今最实在的一个 bug：

**R5 的 RoPE 内核写错了，而且「独立参考」也错成一样。**
真实 `rotate_half`（L51-55）是
``cat(-x[..., d//2:], x[..., :d//2])`` —— **前后半分配对**；
R5 `kernels.rope` 用的是 ``x[..., 0::2] / x[..., 1::2]`` ——
**交错式复数配对**（GPT-NeoX 风格）。两者角度序列相同、配对的
维度下标完全不同，数值不等价。更糟的是 R5 的
`rope_reference` 也是交错式，所以「与独立参考对拍 0 误差」是
**两个同错实现互相验证**，不是独立验证。这是**第五次真实契约
盲区**，也是第一次「内核实现本身错」。

本模块给出：
- `hf_rotate_half` / `hf_inv_freq` / `hf_rope` / `hf_rope_reference`
  —— 真实 split-half 语义 + 真正独立的复数参考；
- `rope_convention_audit` —— 把两种约定的数值差量化，并证明
  R5 的「独立参考」不独立；
- `qk_norm_and_gqa_probe` —— per-head q_norm/k_norm（L147-148，
  **不是** hidden_size 上的 norm）、GQA `num_key_value_groups`、
  `scaling=head_dim**-0.5`、cos/sin `.to(dtype=x.dtype)` 回退（L424）；
- `full_residency_account` —— **修正 R11 的不完整 dense 账**，
  给出专家 / attention / embed+lm_head / norm / router / KV cache
  的完整分解与「极低显存」的真实下限。

**边界**：全部合成权重 / 公开源码静态核对 / 纯解析账；
**完全未 GPU 实测、未下载或加载真实大模型权重**；
默认推理路径未改；`weights_directly_usable` 仍 False。版本 0.1α。
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .kernels import rope as legacy_rope, rope_reference as legacy_rope_ref
from .kernels import f32_to_bf16, bf16_to_f32
from .real_meta import REAL_MODEL_META
from .spec_check import sparse_layer_account

GIB = 1 << 30
MIB = 1 << 20

ATTN_SOURCE_EXCERPT = {
    "url": ("https://raw.githubusercontent.com/huggingface/transformers/"
            "main/src/transformers/models/qwen3_moe/"
            "modeling_qwen3_moe.py"),
    "http": 200, "bytes": 30363,
    "key_lines": {
        51: "def rotate_half(x):",
        53: "x1 = x[..., : x.shape[-1] // 2]",
        54: "x2 = x[..., x.shape[-1] // 2 :]",
        55: "return torch.cat((-x2, x1), dim=-1)   # 前后半分，非交错式",
        77: "cos = cos.unsqueeze(unsqueeze_dim)",
        78: "sin = sin.unsqueeze(unsqueeze_dim)",
        79: "q_embed = (q * cos) + (rotate_half(q) * sin)",
        80: "k_embed = (k * cos) + (rotate_half(k) * sin)",
        84: "def repeat_kv(hidden_states, n_rep)",
        92: "hidden_states[:, :, None, :, :].expand(...)",
        93: "reshape(batch, num_key_value_heads * n_rep, slen, head_dim)",
        106: "key_states = repeat_kv(key, module.num_key_value_groups)",
        107: "value_states = repeat_kv(value, module.num_key_value_groups)",
        109: "attn_weights = matmul(query, key_states.transpose(2,3)) * scaling",
        129: "head_dim = getattr(config, 'head_dim', "
             "hidden_size // num_attention_heads)",
        130: "num_key_value_groups = num_attention_heads // "
             "num_key_value_heads",
        131: "scaling = head_dim ** -0.5",
        135: "q_proj = nn.Linear(hidden_size, "
             "num_attention_heads * head_dim, bias=attention_bias)",
        138: "k_proj = nn.Linear(hidden_size, "
             "num_key_value_heads * head_dim, bias=attention_bias)",
        141: "v_proj = nn.Linear(hidden_size, "
             "num_key_value_heads * head_dim, bias=attention_bias)",
        144: "o_proj = nn.Linear(num_attention_heads * head_dim, "
             "hidden_size, bias=attention_bias)",
        147: "q_norm = Qwen3MoeRMSNorm(self.head_dim, eps=...)  "
             "# per-HEAD，不是 hidden_size",
        148: "k_norm = Qwen3MoeRMSNorm(self.head_dim, eps=...)",
        163: "query_states = self.q_norm(self.q_proj(...).view("
             "hidden_shape)).transpose(1, 2)",
        164: "key_states = self.k_norm(self.k_proj(...).view("
             "hidden_shape)).transpose(1, 2)",
        165: "value_states = self.v_proj(...).view(hidden_shape)"
             ".transpose(1, 2)",
        168: "query_states, key_states = apply_rotary_pos_emb(...)",
        171: "key_states, value_states = cache.update(...)",
        189: "attn_output = attn_output.reshape(*input_shape,-1)",
        190: "attn_output = self.o_proj(attn_output)",
        296: "input_dtype = hidden_states.dtype",
        297: "hidden_states = hidden_states.to(torch.float32)",
        298: "variance = hidden_states.pow(2).mean(-1, keepdim=True)",
        299: "hidden_states = hidden_states * rsqrt(variance + eps)",
        300: "return self.weight * hidden_states.to(input_dtype)",
        310: "if (layer_idx not in mlp_only_layers) and "
             "((layer_idx + 1) % decoder_sparse_step == 0)",
        313: "self.mlp = Qwen3MoeSparseMoeBlock(config)",
        315: "else: self.mlp = Qwen3MoeMLP(config, "
             "intermediate_size=config.intermediate_size)",
        316: "self.input_layernorm = Qwen3MoeRMSNorm(hidden_size)",
        317: "self.post_attention_layernorm = Qwen3MoeRMSNorm(hidden_size)",
        414: "inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, "
             "dtype=torch.float) / dim))",
        419: "freqs = position_ids[..., None].float() * inv_freq",
        421: "cos = emb.cos() * attention_scaling",
        422: "sin = emb.sin() * attention_scaling",
        424: "return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)",
    },
}


# ---------------------------------------------------------------- 真实 RoPE
def hf_rotate_half(x):
    """真实 L51-55：前后半分，``cat(-x2, x1)``。"""
    x = np.asarray(x, np.float32)
    d = x.shape[-1]
    assert d % 2 == 0
    x1, x2 = x[..., :d // 2], x[..., d // 2:]
    return np.concatenate((-x2, x1), axis=-1).astype(np.float32)


def hf_inv_freq(head_dim, base=1_000_000.0):
    """真实 L414：``1/(base ** arange(0,dim,2)/dim)``，float32。"""
    return (1.0 / (np.float32(base) ** (
        np.arange(0, head_dim, 2, dtype=np.float32)
        / np.float32(head_dim)))).astype(np.float32)


def hf_rope(x, pos, head_dim=None, base=1_000_000.0,
            cast_cos_sin_to_input_dtype=False, input_dtype_bf16=False):
    """真实 ``apply_rotary_pos_emb``（L59-80）+ cos/sin 构造（L419-424）。

    `emb = cat(freqs, freqs)` → cos/sin 前后半**相同**，长度 = head_dim；
    旋转把 ``(j, j+d/2)`` 配对，角度 ``pos * inv_freq[j]``。
    """
    x = np.asarray(x, np.float32)
    d = x.shape[-1]
    if head_dim is None:
        head_dim = d
    assert head_dim == d
    inv = hf_inv_freq(d, base)
    ang = (np.float32(pos) * inv).astype(np.float32)
    c_half = np.cos(ang).astype(np.float32)
    s_half = np.sin(ang).astype(np.float32)
    c = np.concatenate((c_half, c_half), axis=-1)
    s = np.concatenate((s_half, s_half), axis=-1)
    if cast_cos_sin_to_input_dtype and input_dtype_bf16:
        c = bf16_to_f32(f32_to_bf16(c))
        s = bf16_to_f32(f32_to_bf16(s))
    out = (x * c + hf_rotate_half(x) * s).astype(np.float32)
    if cast_cos_sin_to_input_dtype and input_dtype_bf16:
        out = bf16_to_f32(f32_to_bf16(out))
    return out


def hf_rope_reference(x, pos, base=1_000_000.0):
    """真正独立的复数参考：按真实 **split-half** 配对逐对算。

    与 `hf_rope` 的差别：这里用 Python complex 逐元素算，不复用
    `hf_rotate_half` / 向量化 cos-sin，因而能暴露 `hf_rope` 自身的错误。
    """
    x = np.asarray(x, np.float32)
    d = x.shape[-1]
    out = np.empty_like(x)
    inv = hf_inv_freq(d, base)
    for j in range(d // 2):
        ang = float(np.float32(pos) * inv[j])
        w = complex(math.cos(ang), math.sin(ang))
        a, b = float(x[..., j]), float(x[..., j + d // 2])
        r = complex(a, b) * w
        out[..., j] = np.float32(r.real)
        out[..., j + d // 2] = np.float32(r.imag)
    return out.astype(np.float32)


def rope_convention_audit(seeds=tuple(range(1, 13)),
                          head_dim=128, base=1_000_000.0,
                          positions=(0, 1, 17, 1024, 32767)) -> dict:
    """量化两种 RoPE 约定的差，并证明 R5「独立参考」不独立。"""
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x = (rng.standard_normal(head_dim) * .7).astype(np.float32)
        for pos in positions:
            hf = hf_rope(x, pos, head_dim=head_dim, base=base)
            ref = hf_rope_reference(x, pos, base=base)
            lg = legacy_rope(x, pos, theta=base)
            lgr = legacy_rope_ref(x, pos, theta=base)
            rows.append({
                "seed": seed, "pos": pos,
                "hf_vs_ref_maxerr": float(np.max(np.abs(hf - ref))),
                "legacy_vs_legacyref_maxerr": float(
                    np.max(np.abs(lg - lgr))),
                "legacy_vs_legacyref_cos": float(
                    np.dot(lg, lgr)
                    / (np.linalg.norm(lg) * np.linalg.norm(lgr)
                       + 1e-30)),
                "hf_vs_legacy_maxerr": float(np.max(np.abs(hf - lg))),
                "hf_vs_legacy_cos": float(
                    np.dot(hf, lg)
                    / (np.linalg.norm(hf) * np.linalg.norm(lg) + 1e-30)),
            })
    n = len(rows)
    return {
        "seeds": list(seeds), "positions": list(positions),
        "head_dim": head_dim, "base": base, "n_conditions": n,
        "rows": rows,
        "hf_vs_true_independent_ref_max": max(
            r["hf_vs_ref_maxerr"] for r in rows),
        "legacy_vs_legacy_ref_max": max(
            r["legacy_vs_legacyref_maxerr"] for r in rows),
        "legacy_vs_legacy_ref_mean_cos": round(
            float(np.mean([r["legacy_vs_legacyref_cos"]
                           for r in rows])), 6),
        "hf_vs_legacy_max": max(r["hf_vs_legacy_maxerr"] for r in rows),
        "hf_vs_legacy_mean_cos": round(
            float(np.mean([r["hf_vs_legacy_cos"] for r in rows])), 6),
        "finding": (
            "**R5 的 RoPE 内核实现错了，且『独立参考』不独立**：真实 HF "
            "`rotate_half` 是前后半分 `cat(-x[d/2:], x[:d/2])`（L53-55），"
            "R5 `kernels.rope` 用交错式 `x[0::2]/x[1::2]`（GPT-NeoX 风格）。"
            "两者角度序列相同、配对维度不同，输出**结构性不等价**"
            f"（最大差 {max(r['hf_vs_legacy_maxerr'] for r in rows):.4f}，"
            f"平均 cos {round(float(np.mean([r['hf_vs_legacy_cos'] for r in rows])), 4)}）。"
            "而 R5 的 `rope_reference` 也是交错式复数实现（两者 cos≈"
            f"{round(float(np.mean([r['legacy_vs_legacyref_cos'] for r in rows])), 4)}，"
            "差异仅来自 fp32 向量化 vs Python 双精度的舍入），所以"
            "『与独立参考对拍全过』只是**两个同错实现互相验证**。"
            "这是第五次真实契约盲区，也是第一个内核实现本身的 bug。"),
        "legacy_is_valid_for": (
            "交错式 RoPE（部分 GPT-NeoX / 旧实现的约定），**不适用于"
            "真实 Qwen3-MoE**"),
        "fix": (
            "新增 `hf_rotate_half` / `hf_inv_freq` / `hf_rope` / "
            "`hf_rope_reference`；保留旧 `rope` 原样并明确标注不适用，"
            "不改 R5 历史报告正文，只在账本降级其结论"),
        "category": "(c) 合成向量上的内核对拍 + (b) 公开源码静态核对",
        "gpu_tested": False, "real_checkpoint_loaded": False,
    }


# ---------------------------------------------------------------- qk_norm / GQA
def _rmsnorm(x, weight, eps=1e-6, out_dtype_bf16=False):
    """真实 Qwen3MoeRMSNorm.forward（L295-300）：内部 fp32 → 回退。"""
    x = np.asarray(x, np.float32)
    v = (x ** 2).mean(-1, keepdims=True)
    y = (np.asarray(weight, np.float32)
         * (x * (1.0 / np.sqrt(v + eps)))).astype(np.float32)
    if out_dtype_bf16:
        y = bf16_to_f32(f32_to_bf16(y))
    return y


def _repeat_kv(kv, n_rep):
    """真实 L84-93：``(B, Hkv, S, hd)`` → ``(B, Hkv*n_rep, S, hd)``。"""
    B, Hkv, S, hd = kv.shape
    return np.broadcast_to(
        kv[:, :, None, :, :], (B, Hkv, n_rep, S, hd)
    ).reshape(B, Hkv * n_rep, S, hd).copy()


def qk_norm_and_gqa_probe(seeds=(1, 2, 3, 4, 5), head_dim=128) -> dict:
    """per-head q/k norm、GQA 展开、cos/sin BF16 回退的数值效应。"""
    f = REAL_MODEL_META["fields"]
    H, Hkv = f["num_attention_heads"], f["num_key_value_heads"]
    groups = H // Hkv
    scaling = float(head_dim ** -0.5)
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        q = (rng.standard_normal((1, H, 1, head_dim)) * .7
             ).astype(np.float32)
        k = (rng.standard_normal((1, Hkv, 1, head_dim)) * .7
             ).astype(np.float32)
        wq = np.ones(head_dim, np.float32)
        wk = np.ones(head_dim, np.float32)
        # 真实：先 view 成 (..., -1, head_dim) 再 per-head norm
        qn = _rmsnorm(q, wq)
        kn = _rmsnorm(k, wk)
        # 错误对照：在整个 hidden_size (=H*hd) 上做一次 norm
        q_wrong = _rmsnorm(q.reshape(1, 1, 1, -1),
                           np.ones(H * head_dim, np.float32)
                           ).reshape(1, H, 1, head_dim)
        # RoPE
        pos = 17
        q_rot = hf_rope(qn, pos, head_dim=head_dim)
        k_rot = hf_rope(kn, pos, head_dim=head_dim)
        q_rot_bf = hf_rope(qn, pos, head_dim=head_dim,
                           cast_cos_sin_to_input_dtype=True,
                           input_dtype_bf16=True)
        k_rot_bf = hf_rope(kn, pos, head_dim=head_dim,
                           cast_cos_sin_to_input_dtype=True,
                           input_dtype_bf16=True)
        # GQA + eager attention（单 query 位置，S=1）
        kr = _repeat_kv(k_rot, groups)
        vr = _repeat_kv(k, groups)          # v 不做 norm / 不做 RoPE
        attn = np.matmul(q_rot, kr.transpose(0, 1, 3, 2)) * scaling
        attn_bf = np.matmul(q_rot_bf,
                            _repeat_kv(k_rot_bf, groups)
                            .transpose(0, 1, 3, 2)) * scaling
        rows.append({
            "seed": seed,
            "qnorm_vs_whole_hidden_maxerr": float(
                np.max(np.abs(qn - q_wrong))),
            "qnorm_changes_norm_pct": round(
                100 * float(np.mean(
                    np.abs(np.linalg.norm(qn, axis=-1)
                           - np.linalg.norm(q, axis=-1))
                    / (np.linalg.norm(q, axis=-1) + 1e-30))), 3),
            "rope_vs_bf16cast_maxerr": float(
                np.max(np.abs(q_rot - q_rot_bf))),
            "attn_vs_bf16cast_maxerr": float(
                np.max(np.abs(attn - attn_bf))),
            "attn_argmax_same": bool(
                np.argmax(attn) == np.argmax(attn_bf)),
        })
    return {
        "shape": {"num_attention_heads": H,
                  "num_key_value_heads": Hkv,
                  "num_key_value_groups": groups,
                  "head_dim": head_dim, "scaling": scaling},
        "seeds": list(seeds), "n_conditions": len(rows), "rows": rows,
        "mean_qnorm_vs_whole_hidden_maxerr": round(
            float(np.mean([r["qnorm_vs_whole_hidden_maxerr"]
                           for r in rows])), 6),
        "mean_rope_bf16cast_maxerr": round(
            float(np.mean([r["rope_vs_bf16cast_maxerr"]
                           for r in rows])), 8),
        "mean_attn_bf16cast_maxerr": round(
            float(np.mean([r["attn_vs_bf16cast_maxerr"]
                           for r in rows])), 8),
        "findings": [
            "真实 q_norm / k_norm 是**per-head** RMSNorm（L147-148，"
            "作用在 head_dim=128 上），不是 hidden_size 上的 norm；"
            "把整个 hidden_size 当一维做 norm 会给出明显不同的结果"
            "（见 mean_qnorm_vs_whole_hidden_maxerr）。前面所有链路"
            "完全没有 q_norm/k_norm 这块。",
            f"GQA：`num_key_value_groups = {H}//{Hkv} = {groups}`，"
            "`repeat_kv` 先 expand 再 reshape（L92-93）；"
            "`scaling = head_dim ** -0.5` = "
            f"{scaling:.6f}（L131）。",
            "真实 RMSNorm 内部 fp32 算 variance、输出回退到 input_dtype"
            "（L296-300）；cos/sin 也 `.to(dtype=x.dtype)`（L424）。"
            "所以 BF16 前向里 RoPE 与 attention logits 都有回退误差，"
            "量级见 mean_rope_bf16cast_maxerr / "
            "mean_attn_bf16cast_maxerr。",
            "config 里有 `intermediate_size=6144`，但 step=1 / "
            "mlp_only=[] 使 (l+1)%1==0 对 48 层全成立 → **48 层全是"
            " SparseMoeBlock，没有 dense MLP 层**（L310-315）。"
            "该字段不产生参数，常驻账不能把 dense MLP 算进去。",
        ],
        "category": "(c) 合成向量上的 attention 语义观测",
        "gpu_tested": False, "real_checkpoint_loaded": False,
    }


# ---------------------------------------------------------------- 完整常驻账
def full_residency_account(context_lengths=(1, 4096, 32768)) -> dict:
    """真实 config 的完整参数量 / 常驻 / KV 账，修正 R11 的不完整 dense。

    R11 header-only 目录只放了 router + input_layernorm + embed +
    lm_head，算出 dense 1.183 GiB；**漏了** q/k/v/o_proj、
    post_attention_layernorm、q_norm/k_norm，低估约 1.66 GiB。
    """
    f = REAL_MODEL_META["fields"]
    L = f["num_hidden_layers"]
    E, k = f["num_experts"], f["num_experts_per_tok"]
    d, ff = f["hidden_size"], f["moe_intermediate_size"]
    H, Hkv = f["num_attention_heads"], f["num_key_value_heads"]
    hd = f["head_dim"]
    V = f["vocab_size"]
    itemsize = 2                                     # BF16

    sparse = sparse_layer_account(
        L, f["decoder_sparse_step"], f["mlp_only_layers"])
    n_moe = sparse["n_moe_layers"]

    # 专家（3 矩阵 / 层）
    expert_per_layer = E * (2 * ff * d + d * ff)
    expert_total = n_moe * expert_per_layer
    # attention 投影 / 层（bias=False）
    attn_per_layer = (d * H * hd + d * Hkv * hd
                      + d * Hkv * hd + H * hd * d)
    # norm / 层：input_ln + post_attn_ln + q_norm + k_norm
    norm_per_layer = 2 * d + 2 * hd
    # router / 层
    router_per_layer = E * d
    dense_per_layer = (attn_per_layer + norm_per_layer
                       + router_per_layer)
    dense_layers = L * dense_per_layer
    embed = V * d
    lm_head = d * V                  # tie_word_embeddings=false
    final_norm = d
    dense_total = dense_layers + embed + lm_head + final_norm

    total_params = expert_total + dense_total
    # KV cache：每层 k+v，GQA 按 Hkv 算，BF16
    kv_per_token_per_layer = 2 * Hkv * hd * itemsize
    kv_per_token = n_moe * kv_per_token_per_layer
    kv_accounts = []
    for S in context_lengths:
        b = kv_per_token * S
        kv_accounts.append({
            "context_len": S,
            "kv_bytes": b,
            "kv_gib": round(b / GIB, 3),
            "resident_lower_bound_gib": round(
                (dense_total * itemsize + b) / GIB, 3),
        })
    step_expert_bytes = L * k * (3 * ff * d * itemsize)

    return {
        "model": REAL_MODEL_META["model"],
        "inputs": {"L": L, "E": E, "k": k, "d": d, "ff": ff,
                   "H": H, "Hkv": Hkv, "head_dim": hd, "V": V,
                   "dtype": "BF16", "itemsize": itemsize,
                   "num_key_value_groups": H // Hkv},
        "sparse_layers": {"n_moe_layers": n_moe,
                          "n_dense_mlp_layers":
                              sparse["n_dense_layers"],
                          "note": "step=1 / mlp_only=[] → 0 个 dense "
                                  "MLP 层；intermediate_size 不产生参数"},
        "breakdown_params": {
            "expert_per_layer": expert_per_layer,
            "expert_total": expert_total,
            "attn_per_layer": attn_per_layer,
            "norm_per_layer": norm_per_layer,
            "router_per_layer": router_per_layer,
            "dense_per_layer": dense_per_layer,
            "dense_layers_total": dense_layers,
            "embed": embed, "lm_head": lm_head,
            "final_norm": final_norm,
            "dense_total": dense_total,
            "total_params": total_params,
        },
        "breakdown_bytes": {
            "expert_gib": round(expert_total * itemsize / GIB, 3),
            "attn_gib": round(
                n_moe * attn_per_layer * itemsize / GIB, 3),
            "embed_lmhead_gib": round(
                (embed + lm_head) * itemsize / GIB, 3),
            "dense_total_gib": round(dense_total * itemsize / GIB, 3),
            "total_gib": round(total_params * itemsize / GIB, 3),
        },
        "r11_dense_correction": {
            "r11_dense_gib": 1.183,
            "r11_missed": ("q/k/v/o_proj、post_attention_layernorm、"
                           "q_norm/k_norm"),
            "corrected_dense_gib": round(
                dense_total * itemsize / GIB, 3),
            "underestimate_gib": round(
                dense_total * itemsize / GIB - 1.183, 3),
            "note": ("R10 的 54.0 GiB 只算专家、R11 的 55.183 GiB "
                     "是 header-only 目录里那 194 个张量；两者口径都"
                     "不含完整 attention 投影。本账是第一个完整分解。"),
        },
        "kv": {
            "kv_bytes_per_token_per_layer": kv_per_token_per_layer,
            "kv_bytes_per_token_all_layers": kv_per_token,
            "kv_kib_per_token": round(kv_per_token / 1024, 2),
            "accounts": kv_accounts,
        },
        "step_expert_buffer_gib": round(step_expert_bytes / GIB, 3),
        "findings": [
            f"完整参数量 **{total_params / 1e9:.2f} B**，与公开"
            "「30B-A3B」量级一致（专家 "
            f"{expert_total / 1e9:.2f} B + dense "
            f"{dense_total / 1e9:.2f} B）—— 这是账本的自校验。",
            f"**修正 R11**：dense 不是 1.183 GiB，而是 "
            f"{dense_total * itemsize / GIB:.3f} GiB（低估 "
            f"{dense_total * itemsize / GIB - 1.183:.3f} GiB），"
            "因为漏了 attention 投影 / post_ln / qk_norm。",
            f"KV cache 每 token **{kv_per_token / 1024:.0f} KiB**"
            f"（{n_moe} 层 × 2 × Hkv{Hkv} × hd{hd} × 2B）；"
            f"32K 上下文 = "
            f"{kv_accounts[-1]['kv_gib']:.2f} GiB。",
            "**「极低显存」的真实下限不是 k/E × 全量**：不可省的三项是"
            f" dense {dense_total * itemsize / GIB:.2f} GiB（含 embed/"
            "lm_head/attn）+ KV(S) + 单步激活专家缓冲 "
            f"{step_expert_bytes / GIB:.2f} GiB。R10 的 6.25% 只是"
            "专家权重占比，不是整机显存占比。",
        ],
        "category": "(a) 用真实 config 字段做的完整解析账，非 GPU 实测",
        "caveats": [
            "不含激活值 / 临时 buffer / CUDA context / 碎片",
            "不含量化 scales、tokenizer、采样状态",
            "假设 BF16、无量化打包、无张量并行",
            "不是性能数字，不能用于容量规划或选型",
        ],
        "gpu_tested": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "weights_directly_usable": False,
    }


def attn_contract_report(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rope = rope_convention_audit()
    qk = qk_norm_and_gqa_probe()
    res = full_residency_account()
    out = {
        "attn_source_excerpt": ATTN_SOURCE_EXCERPT,
        "rope_convention_audit": rope,
        "qk_norm_and_gqa_probe": qk,
        "full_residency_account": res,
        "new_findings": [
            "**R5 的 RoPE 内核写错了，且『独立参考』同错**：真实是"
            " split-half `cat(-x[d/2:], x[:d/2])`，R5 是交错式复数配对；"
            "两个不是浮点差而是结构性不等价 —— 第五次真实契约盲区、"
            "第一个内核实现本身的 bug",
            "**R11 的 dense 账不完整**：漏了 attention 投影 / "
            "post_attention_layernorm / q_norm/k_norm，低估约 1.66 GiB",
            "真实 q_norm/k_norm 是 **per-head**（head_dim=128），"
            "GQA groups=8，scaling=head_dim**-0.5，cos/sin 有 BF16 回退",
            "step=1/mlp_only=[] → 48 层全是 MoE、0 个 dense MLP 层，"
            "config 里的 intermediate_size=6144 不产生参数",
            "完整参数量 ~30.5 B 与公开 30B-A3B 量级一致（账本自校验）；"
            "KV 每 token 96 KiB、32K 上下文 3.0 GiB",
            "「极低显存」下限 = dense 2.85 GiB + KV(S) + 单步专家"
            "缓冲 3.375 GiB，不是 k/E × 全量",
        ],
        "honesty": {
            "source": "curl GitHub raw transformers main，HTTP 200",
            "raw_source_committed": False,
            "excerpt_only": True,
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
        out_dir, "attn_contract_report.json"), "w",
        encoding="utf-8"), ensure_ascii=False, indent=2)
    lines = [f"# Attention/GQA/RoPE 真实源码关键行摘录（{ATTN_SOURCE_EXCERPT['url']}）",
             f"HTTP {ATTN_SOURCE_EXCERPT['http']} / "
             f"{ATTN_SOURCE_EXCERPT['bytes']} B；仅摘录，不提交源码副本",
             ""]
    for ln in sorted(ATTN_SOURCE_EXCERPT["key_lines"]):
        lines.append(f"L{ln}: {ATTN_SOURCE_EXCERPT['key_lines'][ln]}")
    open(os.path.join(out_dir, "attn_source_excerpt.txt"), "w",
         encoding="utf-8").write("\n".join(lines) + "\n")
    return out
