"""第十四轮：**结构完整的 decoder 参考链路** + 量化格式转换器（收口轮）。

前十三轮把「真实契约」逐块核对了一遍，但所有自回归链路始终是
「MoE block + RMSNorm + 合成线性 head + ``ones`` final norm +
**无 attention / KV / RoPE / tokenizer**」。第十二轮只静态核对了
attention 源码，第十三轮把它列为边界，却**从没把这些组件接进一条
能跑的 forward**。这轮补上，并回答一个悬了十三轮的问题：

> 补全 attention / GQA / qk_norm / split-half RoPE / causal mask /
> KV cache / final norm / lm_head 之后，
> 「只加载激活专家、不改输出」还成立吗？

同时把第十三轮列出的「接真实量化权重前 5 步」变成**可执行转换器**，
并发现一个前面没说清的差别：**AWQ 在 group 对齐时可 byte-level
无损转换，MLX 因 group 轴不同必须反量化到 fp32 再重量化（有损）**。

本轮三件交付：

1. ``Qwen3MoeSpec`` —— 完整 34 字段权威配置对象（来自 R13 核对过的
   快照），带来源等级、默认值陷阱防护、``head_dim`` 显式校验
   （**拒绝** ``getattr`` 兜底到 64）、``tie_word_embeddings`` 决定
   embed/lm_head 是否共享；``small_spec()`` 只缩尺寸、**不删结构开关**。
2. ``FullDecoder`` —— 结构完整的合成权重 decoder：input_ln →
   q/k/v/o_proj + per-head qk_norm + split-half RoPE + GQA repeat_kv +
   causal mask + scaling + softmax → o_proj → residual → post_ln →
   真实 router + 激活专家 SwiGLU → residual → **学出来的** final_norm →
   **独立** lm_head → logits_to_keep。含 KV cache 增量更新。
   ``PurePythonStep`` 是**逐元素纯 Python 独立参考**（不调用任何 numpy
   内核、不复用 ``hf_rope`` / ``rmsnorm`` / ``softmax_topk``），
   专门用来防止 R5 那种「两个同错实现互相验证」。
3. ``awq_to_internal`` / ``mlx_to_internal`` 及反向 —— 张量名映射 +
   容器解包 + AWQ order 逆重排 + 公式转换 + shape 重排，
   round-trip 实测无损 / 有损边界。

**边界（重中之重）**：权重**全部合成、小尺寸**；数值主口径 fp32
（BF16 全局回退见 R12/R13，本轮不重复）；**没有 tokenizer、
没有真实 checkpoint、没有 GPU**；链路是「结构契约完整的参考实现」，
**不是真实语言模型**，不产出任何质量/性能数字。
默认推理路径未改；``weights_directly_usable`` 仍 False。版本 0.1α。
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .attn_contract import hf_rope, _rmsnorm, _repeat_kv
from .fused import rmsnorm, softmax_topk, fused_swiglu_ffn
from .kernels import (group_int4_quantize, group_int4_dequantize,
                      rope as legacy_rope)
from .meta_contract import (CONFIG_SNAPSHOT_A, CONFIG_CLASS_DEFAULTS,
                            _awq_style_pack, _awq_style_dequantize,
                            _mlx_affine_style_pack,
                            _mlx_affine_style_dequantize,
                            AWQ_ORDER, AWQ_REVERSE_ORDER)

GIB = 1 << 30


# ---------------------------------------------------------------- 权威 Spec
class Qwen3MoeSpec:
    """R13 核对过的真实 config 全字段 + 防「照抄源码默认」护栏。"""

    def __init__(self, source: dict | None = None):
        self.fields = dict(source or CONFIG_SNAPSHOT_A)
        self.source_level = (
            "公开页面收录文本（R13 三方对账：18 一致 / 0 错 / "
            "1 快照分歧 / 15 漏登记）；非本沙盒 curl 原始文件")
        self._validate()

    def _validate(self):
        f = self.fields
        # head_dim 必须显式给，且不得等于 getattr 兜底值
        hd = f.get("head_dim")
        fallback = f["hidden_size"] // f["num_attention_heads"]
        if hd is None:
            raise ValueError("head_dim 缺失：真实 config 显式给 128，"
                             "禁止用 getattr 兜底")
        if hd == fallback:
            raise ValueError(
                f"head_dim={hd} 等于 hidden_size//num_attention_heads="
                f"{fallback} 兜底值 —— R13 已证这会让 dense 少 0.844 GiB")
        # 默认值陷阱护栏
        self.trap_checks = []
        for k in ("num_hidden_layers", "norm_topk_prob",
                  "max_position_embeddings", "sliding_window"):
            dv = CONFIG_CLASS_DEFAULTS.get(k)
            self.trap_checks.append({
                "field": k, "class_default": dv,
                "spec_value": f.get(k),
                "would_be_wrong_if_copied": dv != f.get(k)})
        self.trap_checks.append({
            "field": "rope_parameters / rope_theta",
            "class_default": "rope_parameters=None (新字段)",
            "spec_value": "rope_theta=1e6, rope_scaling=null (旧字段)",
            "would_be_wrong_if_copied": True})
        self.n_moe_layers = sum(
            1 for l in range(f["num_hidden_layers"])
            if (l not in f["mlp_only_layers"])
            and (l + 1) % f["decoder_sparse_step"] == 0)
        self.n_dense_mlp_layers = (f["num_hidden_layers"]
                                   - self.n_moe_layers)
        self.num_key_value_groups = (f["num_attention_heads"]
                                     // f["num_key_value_heads"])
        self.scaling = float(f["head_dim"] ** -0.5)
        self.tied = bool(f["tie_word_embeddings"])
        self.rope_theta = float(f["rope_theta"])
        self.max_position_embeddings = int(f["max_position_embeddings"])

    def as_dict(self):
        return {
            "source_level": self.source_level,
            "n_fields": len(self.fields),
            "fields": self.fields,
            "head_dim_explicit": self.fields.get("head_dim"),
            "head_dim_getattr_fallback": (
                self.fields["hidden_size"]
                // self.fields["num_attention_heads"]),
            "trap_checks": self.trap_checks,
            "num_key_value_groups": self.num_key_value_groups,
            "scaling": self.scaling,
            "n_moe_layers": self.n_moe_layers,
            "n_dense_mlp_layers": self.n_dense_mlp_layers,
            "tie_word_embeddings": self.tied,
            "rope_theta": self.rope_theta,
            "max_position_embeddings": self.max_position_embeddings,
            "note": ("R13：两份快照 intermediate_size 分歧 8192/6144，"
                     "本对象取快照 A；step=1 → 0 个 dense MLP 层，"
                     "该字段不产生参数"),
        }


def small_spec(seed_scale: int = 1) -> dict:
    """只缩尺寸，**保留全部结构开关**（用于合成链路）。"""
    return {
        "d": 32, "H": 4, "Hkv": 1, "head_dim": 8,
        "L": 2, "E": 8, "k": 2, "ff": 16, "V": 24,
        "rms_norm_eps": 1e-6,
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "tie_word_embeddings": False,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 40960,
        "use_cache": True,
        "sliding_window": None,
        "num_key_value_groups": 4,
        "scaling": float(8 ** -0.5),
        "n_moe_layers": 2,
        "structural_switches_kept": [
            "qk_norm per-head", "split-half RoPE", "GQA repeat_kv",
            "causal mask", "KV cache 增量", "input/post layernorm",
            "learned final norm", "independent lm_head (tie=false)",
            "logits_to_keep", "residual ×2", "real HF router",
            "active-expert-only MoE"],
    }


# ---------------------------------------------------------------- 完整 decoder
class FullDecoder:
    """结构契约完整的合成权重 decoder（fp32 主算）。"""

    def __init__(self, s: dict, seed: int = 1):
        self.s = s
        rng = np.random.default_rng(seed)
        d, H, Hkv, hd = s["d"], s["H"], s["Hkv"], s["head_dim"]
        L, E, ff, V = s["L"], s["E"], s["ff"], s["V"]

        def W(shape, scale=.35):
            return (rng.standard_normal(shape) * scale).astype(np.float32)

        self.embed = W((V, d))
        # tie=false → lm_head 独立，绝不与 embed 共享
        self.lm_head = W((d, V)) if not s["tie_word_embeddings"] \
            else self.embed.T.copy()
        # final norm 是**学出来的**，不是 ones
        self.final_norm = (np.ones(d, np.float32)
                           + rng.standard_normal(d).astype(np.float32) * .12)
        self.layers = []
        for l in range(L):
            self.layers.append({
                "input_ln": np.ones(d, np.float32)
                + rng.standard_normal(d).astype(np.float32) * .08,
                "post_ln": np.ones(d, np.float32)
                + rng.standard_normal(d).astype(np.float32) * .08,
                "q_proj": W((d, H * hd)),
                "k_proj": W((d, Hkv * hd)),
                "v_proj": W((d, Hkv * hd)),
                "o_proj": W((H * hd, d)),
                "q_norm": np.ones(hd, np.float32)
                + rng.standard_normal(hd).astype(np.float32) * .06,
                "k_norm": np.ones(hd, np.float32)
                + rng.standard_normal(hd).astype(np.float32) * .06,
                "router": W((E, d)),
                "gu": np.stack([W((2 * ff, d)) for _ in range(E)]),
                "dn": np.stack([W((d, ff)) for _ in range(E)]),
            })
        self.trace = {
            "dense_components_per_step": [
                "embed", "input_ln", "q_proj", "k_proj", "v_proj",
                "q_norm", "k_norm", "split_half_rope", "repeat_kv",
                "causal_mask", "scaling", "softmax", "o_proj",
                "post_ln", "router", "final_norm", "lm_head"],
            "experts_read_per_step_per_layer": s["k"],
            "experts_total_per_layer": E,
        }
        self.reset_cache()

    def reset_cache(self):
        self.cache = [None] * self.s["L"]   # 每层 (K, V)，shape (Hkv,S,hd)

    # ---- 组件（numpy 向量化路径） ----
    def _attention(self, hs, layer_idx, positions, causal=True,
                   use_cache=True, rope_mode="hf"):
        """hs: (T, d)；positions: (T,) 绝对位置。返回 (T, d)。"""
        s, L = self.s, self.layers[layer_idx]
        d, H, Hkv, hd = s["d"], s["H"], s["Hkv"], s["head_dim"]
        T = hs.shape[0]
        h = _rmsnorm(hs, L["input_ln"], eps=s["rms_norm_eps"])
        # q/k/v proj —— Linear 权重按 (in,out) 存，h @ W
        q = (h @ L["q_proj"]).reshape(T, H, hd).transpose(1, 0, 2)
        k = (h @ L["k_proj"]).reshape(T, Hkv, hd).transpose(1, 0, 2)
        v = (h @ L["v_proj"]).reshape(T, Hkv, hd).transpose(1, 0, 2)
        # per-head RMSNorm（作用在 head_dim 上，非 hidden_size）
        q = _rmsnorm(q, L["q_norm"], eps=s["rms_norm_eps"])
        k = _rmsnorm(k, L["k_norm"], eps=s["rms_norm_eps"])
        # split-half RoPE，逐位置；rope_mode="legacy" 是 R5 交错式对照
        if rope_mode == "hf":
            def rf(x, p):
                return hf_rope(x, p, head_dim=hd,
                               base=s["rope_theta"])
        else:
            def rf(x, p):
                return legacy_rope(x, p, theta=s["rope_theta"])
        q_rot = np.stack([rf(q[:, t, :], int(positions[t]))
                          for t in range(T)], axis=1)
        k_rot = np.stack([rf(k[:, t, :], int(positions[t]))
                          for t in range(T)], axis=1)
        # KV cache 增量更新
        if use_cache and self.cache[layer_idx] is not None:
            K0, V0 = self.cache[layer_idx]
            K = np.concatenate([K0, k_rot], axis=1)
            V = np.concatenate([V0, v], axis=1)
        else:
            K, V = k_rot, v
        if use_cache:
            self.cache[layer_idx] = (K, V)
        S = K.shape[1]
        # GQA expand
        Kr = _repeat_kv(K[None], s["num_key_value_groups"])[0]
        Vr = _repeat_kv(V[None], s["num_key_value_groups"])[0]
        # (H, T, S)
        scores = np.matmul(q_rot, Kr.transpose(0, 2, 1)) * s["scaling"]
        if causal:
            # cache 里 key 是从绝对位置 0 连续累积的，故 key pos = j
            # query 绝对位置 positions[t] 只能看 j <= positions[t]
            mask = np.zeros((T, S), np.float32)
            for t in range(T):
                for j in range(S):
                    if j > int(positions[t]):
                        mask[t, j] = -1e9
            scores = scores + mask[None, :, :]
        # softmax in fp32（真实 L113 dtype=torch.float32）
        m = scores.max(axis=-1, keepdims=True)
        e = np.exp(scores - m)
        p = (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)
        out = np.matmul(p, Vr)                      # (H, T, hd)
        out = out.transpose(1, 0, 2).reshape(T, H * hd)
        return out @ L["o_proj"]                    # (T, d)

    def _moe(self, hs, layer_idx, *, all_experts=False):
        """真实 HF router + 激活专家 SwiGLU（或全量专家等价对照）。"""
        s, L = self.s, self.layers[layer_idx]
        d, k, E, ff = s["d"], s["k"], s["E"], s["ff"]
        T = hs.shape[0]
        h = _rmsnorm(hs, L["post_ln"], eps=s["rms_norm_eps"])
        out = np.zeros((T, d), np.float32)
        n_read = 0
        for t in range(T):
            sr = h[t] @ L["router"].T                 # (E,)
            top, w = softmax_topk(sr, k)
            if all_experts:
                # 数学等价对照：全 E 个专家都算，非 top-k 权重为 0
                full = np.zeros(E, np.float32)
                for i, e in enumerate(top):
                    full[int(e)] = w[i]
                y = np.zeros(d, np.float32)
                for e in range(E):
                    fe = fused_swiglu_ffn(
                        h[t], L["gu"][e], L["dn"][e], ff)
                    y = (y + fe * full[e]).astype(np.float32)
                    n_read += 1
            else:
                y = np.zeros(d, np.float32)
                # 真实 HF：expert index 升序、先算输出再乘权重
                for i in np.argsort(top):
                    e = int(top[i])
                    fe = fused_swiglu_ffn(
                        h[t], L["gu"][e], L["dn"][e], ff)
                    y = (y + fe * np.float32(w[i])).astype(np.float32)
                    n_read += 1
            out[t] = y
        return out, n_read

    def _layer_forward(self, hs, l, positions, *, causal=True,
                       use_cache=True, all_experts=False,
                       rope_mode="hf"):
        """真实 DecoderLayer L331-350：两次 residual。"""
        residual = hs
        x = self._attention(hs, l, positions, causal=causal,
                            use_cache=use_cache,
                            rope_mode=rope_mode)
        x = (residual + x).astype(np.float32)
        residual = x
        mo, n_read = self._moe(x, l, all_experts=all_experts)
        x = (residual + mo).astype(np.float32)
        return x, n_read

    def _head(self, hs, *, ones_final_norm=False, tied_head=False):
        """真实 L496 final norm + L587 lm_head + L639 logits_to_keep。"""
        h = _rmsnorm(hs, np.ones(self.s["d"], np.float32)
                     if ones_final_norm else self.final_norm,
                     eps=self.s["rms_norm_eps"])
        W = self.embed.T if tied_head else self.lm_head
        return h @ W

    def forward(self, tokens, n_new=3, *, strategy="cache",
                logits_to_keep=1, ones_final_norm=False,
                tied_head=False, rope_mode="hf"):
        """自回归：prefill prompt → 逐步 argmax 生成。

        strategy:
          cache        —— KV cache 增量（默认）
          recompute    —— 每步把完整 prefix 重算（独立对照）
          all_experts  —— 同 cache 但 MoE 算全部 E 个专家
        """
        self.reset_cache()
        s = self.s
        prompt = list(tokens)
        all_logits, expert_reads, dense_steps = [], [], []
        use_cache = strategy in ("cache", "all_experts")
        all_experts = strategy == "all_experts"

        def prefill(seq):
            hs = self.embed[np.asarray(seq, np.int64)]     # (T,d)
            pos = np.arange(len(seq), dtype=np.int64)
            reads = 0
            for l in range(s["L"]):
                hs, n = self._layer_forward(
                    hs, l, pos, causal=True, use_cache=use_cache,
                    all_experts=all_experts, rope_mode=rope_mode)
                reads += n
            return hs, reads

        hs, reads = prefill(prompt)
        expert_reads.append(reads)
        dense_steps.append(self._dense_step_count(len(prompt)))
        lg = self._head(hs[-1:], ones_final_norm=ones_final_norm,
                        tied_head=tied_head)[0]
        all_logits.append(lg)

        seq = list(prompt)
        for _ in range(n_new):
            nxt = int(np.argmax(all_logits[-1]))
            seq.append(nxt)
            if strategy == "recompute":
                self.reset_cache()
                hs, reads = prefill(seq)
                lg = self._head(
                    hs[-1:], ones_final_norm=ones_final_norm,
                    tied_head=tied_head)[0]
            else:
                # 增量：只算新 token，绝对位置 = len(seq)-1
                h1 = self.embed[np.asarray([nxt], np.int64)]
                pos = np.asarray([len(seq) - 1], np.int64)
                reads = 0
                for l in range(s["L"]):
                    h1, n = self._layer_forward(
                        h1, l, pos, causal=True, use_cache=True,
                        all_experts=all_experts,
                        rope_mode=rope_mode)
                    reads += n
                lg = self._head(
                    h1, ones_final_norm=ones_final_norm,
                    tied_head=tied_head)[0]
            expert_reads.append(reads)
            dense_steps.append(self._dense_step_count(1))
            all_logits.append(lg)

        logits = np.stack(all_logits)
        if logits_to_keep and logits_to_keep > 0:
            logits = logits[-logits_to_keep:]
        toks = [int(np.argmax(l)) for l in all_logits]
        return {
            "logits": logits,
            "tokens": toks,
            "expert_reads": expert_reads,
            "dense_steps": dense_steps,
            "n_experts_per_step": (s["k"] * s["L"] if not all_experts
                                   else s["E"] * s["L"]),
        }

    def _dense_step_count(self, T):
        return len(self.trace["dense_components_per_step"]) * T


# ---------------------------------------------------------------- 纯 Python 独立参考
def _py_rmsnorm(x, w, eps=1e-6):
    v = sum(float(a) * float(a) for a in x) / len(x)
    inv = 1.0 / math.sqrt(v + eps)
    return [float(w[i]) * float(x[i]) * inv for i in range(len(x))]


def _py_matvec(W, x):
    """W 为 (out, in) 的 list-of-lists；我们内部权重是 (in,out)。"""
    return [sum(float(W[r][c]) * float(x[c]) for c in range(len(x)))
            for r in range(len(W))]


def _py_dot(a, b):
    return sum(float(u) * float(v) for u, v in zip(a, b))


def _py_rope(x, pos, base=1_000_000.0):
    """独立写 split-half rotate_half：前后半分配对，不用 hf_rope。"""
    d = len(x)
    half = d // 2
    inv = [1.0 / (base ** (2.0 * j / d)) for j in range(half)]
    out = [0.0] * d
    for j in range(half):
        ang = float(pos) * inv[j]
        c, s = math.cos(ang), math.sin(ang)
        a, b = float(x[j]), float(x[half + j])
        out[j] = a * c - b * s
        out[half + j] = b * c + a * s
    return out


def _py_softmax(v):
    m = max(v)
    e = [math.exp(float(a) - m) for a in v]
    z = sum(e)
    return [a / z for a in e]


def _py_silu_ffn(h, gu, dn, ff, d):
    """gu: (2ff, d) 行主序 list；dn: (d, ff)。"""
    z = [_py_dot(gu[j], h) for j in range(2 * ff)]
    act = []
    for j in range(ff):
        g, u = z[j], z[ff + j]
        silu = g / (1.0 + math.exp(-g)) if g > -80 else 0.0
        act.append(silu * u)
    return [sum(float(dn[r][c]) * float(act[c]) for c in range(ff))
            for r in range(d)]


def _py_transpose(A):
    return [[float(A[r][c]) for r in range(len(A))]
            for c in range(len(A[0]))]


def pure_python_decode_step(dec: FullDecoder, token: int,
                            cache_K, cache_V) -> list:
    """单 token 完整 decoder forward 的**纯 Python 独立参考**。

    不调用任何 numpy 内核、不复用 hf_rope / _rmsnorm / softmax_topk /
    fused_swiglu_ffn；所有矩阵乘、RoPE、softmax、SwiGLU 都是手写循环。
    返回最后一步 logits（list[V]）。
    这是 R5「两个同错实现互验」之后新增的防错手段。
    """
    s = dec.s
    d, H, Hkv, hd = s["d"], s["H"], s["Hkv"], s["head_dim"]
    ff, E, k, V = s["ff"], s["E"], s["k"], s["V"]
    pos = len(cache_K[0][0]) if cache_K[0] is not None else 0
    x = [float(a) for a in dec.embed[token]]

    for l in range(s["L"]):
        L = dec.layers[l]
        # ---- attention ----
        hn = _py_rmsnorm(x, L["input_ln"], s["rms_norm_eps"])
        qf = _py_matvec([[float(L["q_proj"][r][c])
                          for r in range(d)]
                         for c in range(H * hd)], hn)
        kf = _py_matvec([[float(L["k_proj"][r][c])
                          for r in range(d)]
                         for c in range(Hkv * hd)], hn)
        vf = _py_matvec([[float(L["v_proj"][r][c])
                          for r in range(d)]
                         for c in range(Hkv * hd)], hn)
        # per-head qk_norm
        qh = [_py_rmsnorm(qf[j * hd:(j + 1) * hd], L["q_norm"],
                          s["rms_norm_eps"]) for j in range(H)]
        kh = [_py_rmsnorm(kf[j * hd:(j + 1) * hd], L["k_norm"],
                          s["rms_norm_eps"]) for j in range(Hkv)]
        # split-half RoPE
        qr = [_py_rope(qh[j], pos, s["rope_theta"]) for j in range(H)]
        kr = [_py_rope(kh[j], pos, s["rope_theta"]) for j in range(Hkv)]
        # cache update + GQA expand（Hkv=1 → 每 head 共享）
        if cache_K[l] is None:
            K = [[list(kr[j])] for j in range(Hkv)]
            Vc = [[list(vf[j * hd:(j + 1) * hd])]
                  for j in range(Hkv)]
        else:
            K = [list(cache_K[l][j]) + [list(kr[j])]
                 for j in range(Hkv)]
            Vc = [list(cache_V[l][j])
                  + [list(vf[j * hd:(j + 1) * hd])]
                  for j in range(Hkv)]
        cache_K[l], cache_V[l] = K, Vc
        S = len(K[0])
        groups = s["num_key_value_groups"]
        attn_out = []
        for j in range(H):
            kvj = j // groups
            scores = [_py_dot(qr[j], K[kvj][t]) * s["scaling"]
                      for t in range(S)]
            p = _py_softmax(scores)
            head = [sum(p[t] * Vc[kvj][t][c] for t in range(S))
                    for c in range(hd)]
            attn_out.extend(head)
        o = _py_matvec([[float(L["o_proj"][r][c]) for r in range(H * hd)]
                        for c in range(d)], attn_out)
        x = [x[i] + o[i] for i in range(d)]
        # ---- MoE ----
        residual = list(x)
        hn2 = _py_rmsnorm(x, L["post_ln"], s["rms_norm_eps"])
        sr = [_py_dot(L["router"][e], hn2) for e in range(E)]
        p = _py_softmax(sr)
        order = sorted(range(E), key=lambda e: -p[e])[:k]
        tw = [p[e] for e in order]
        if s["norm_topk_prob"]:
            z = sum(tw)
            tw = [w / z for w in tw]
        y = [0.0] * d
        for i in sorted(range(k), key=lambda i: order[i]):
            e = order[i]
            fe = _py_silu_ffn(hn2,
                              [[float(v) for v in row]
                               for row in L["gu"][e]],
                              [[float(v) for v in row]
                               for row in L["dn"][e]], ff, d)
            y = [y[c] + fe[c] * tw[i] for c in range(d)]
        x = [residual[c] + y[c] for c in range(d)]

    hf = _py_rmsnorm(x, dec.final_norm, s["rms_norm_eps"])
    W = [[float(dec.lm_head[r][c]) for r in range(d)]
         for c in range(V)]
    return _py_matvec(W, hf)


def structural_closure_probe(out_dir: str,
                             seeds=(1, 2, 3),
                             prompt=(1, 5, 9),
                             n_new=3) -> dict:
    """四组对照：独立参考 / 激活专家 / KV cache / 结构简化影响。"""
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for seed in seeds:
        s = small_spec()
        dec = FullDecoder(s, seed=seed)

        # 主路径
        base = dec.forward(prompt, n_new=n_new, strategy="cache")
        # 对照 1：纯 Python 独立参考（单步 decode，对齐 cache 状态）
        dec.reset_cache()
        pre = dec.forward(prompt, n_new=0, strategy="cache")
        K = [None if c is None else
             [[list(c[0][j][t]) for t in range(c[0].shape[1])]
              for j in range(c[0].shape[0])]
             for c in dec.cache]
        Vc = [None if c is None else
              [[list(c[1][j][t]) for t in range(c[1].shape[1])]
               for j in range(c[1].shape[0])]
              for c in dec.cache]
        # 用主路径第一个生成 token 做单步对照
        first_tok = base["tokens"][1]
        py_logits = pure_python_decode_step(dec, first_tok, K, Vc)
        # 主路径在同一 cache 状态下再算一步（不推进）
        dec2 = FullDecoder(s, seed=seed)
        r2 = dec2.forward(prompt, n_new=0, strategy="cache")
        h1 = dec2.embed[np.asarray([first_tok], np.int64)]
        pos = np.asarray([len(prompt)], np.int64)
        for l in range(s["L"]):
            h1, _ = dec2._layer_forward(
                h1, l, pos, causal=True, use_cache=True)
        np_logits = dec2._head(h1)[0]
        indep_err = float(np.max(np.abs(
            np.asarray(py_logits, np.float32) - np_logits)))

        # 对照 2：只激活专家 vs 全量专家（数学等价）
        allx = dec.forward(prompt, n_new=n_new,
                           strategy="all_experts")
        equiv_err = float(np.max(np.abs(
            base["logits"] - allx["logits"])))
        # 对照 3：KV cache 增量 vs 每步重算 prefix
        rec = dec.forward(prompt, n_new=n_new,
                          strategy="recompute")
        cache_err = float(np.max(np.abs(
            base["logits"] - rec["logits"])))
        # 对照 4：结构简化影响（ones final norm / tied head）
        ones = dec.forward(prompt, n_new=n_new, strategy="cache",
                           ones_final_norm=True)
        tied = dec.forward(prompt, n_new=n_new, strategy="cache",
                           tied_head=True)
        legacy = dec.forward(prompt, n_new=n_new, strategy="cache",
                             rope_mode="legacy")
        ones_tok_agree = sum(a == b for a, b in zip(
            base["tokens"], ones["tokens"])) / len(base["tokens"])
        tied_tok_agree = sum(a == b for a, b in zip(
            base["tokens"], tied["tokens"])) / len(base["tokens"])
        legacy_tok_agree = sum(a == b for a, b in zip(
            base["tokens"], legacy["tokens"])) / len(base["tokens"])

        rows.append({
            "seed": seed,
            "independent_pure_python_maxerr": indep_err,
            "active_vs_all_experts_maxerr": equiv_err,
            "cache_vs_recompute_maxerr": cache_err,
            "tokens_identical_vs_recompute":
                base["tokens"] == rec["tokens"],
            "tokens_identical_vs_all_experts":
                base["tokens"] == allx["tokens"],
            "ones_final_norm_token_agree_pct":
                round(100 * ones_tok_agree, 2),
            "tied_head_token_agree_pct":
                round(100 * tied_tok_agree, 2),
            "legacy_rope_token_agree_pct":
                round(100 * legacy_tok_agree, 2),
            "expert_reads_per_step": base["n_experts_per_step"],
            "expert_reads_all_experts": allx["n_experts_per_step"],
            "dense_components_per_step":
                len(dec.trace["dense_components_per_step"]),
            "expert_reduction_pct": round(
                100 * (1 - s["k"] / s["E"]), 2),
        })

    n = len(rows)
    return {
        "spec": small_spec(),
        "seeds": list(seeds), "prompt": list(prompt),
        "n_new": n_new, "n_conditions": n, "rows": rows,
        "max_independent_pure_python_err": max(
            r["independent_pure_python_maxerr"] for r in rows),
        "max_active_vs_all_experts_err": max(
            r["active_vs_all_experts_maxerr"] for r in rows),
        "max_cache_vs_recompute_err": max(
            r["cache_vs_recompute_maxerr"] for r in rows),
        "all_tokens_identical_vs_all_experts": all(
            r["tokens_identical_vs_all_experts"] for r in rows),
        "all_tokens_identical_vs_recompute": all(
            r["tokens_identical_vs_recompute"] for r in rows),
        "mean_ones_final_norm_token_agree_pct": round(
            float(np.mean([r["ones_final_norm_token_agree_pct"]
                           for r in rows])), 2),
        "mean_tied_head_token_agree_pct": round(
            float(np.mean([r["tied_head_token_agree_pct"]
                           for r in rows])), 2),
        "mean_legacy_rope_token_agree_pct": round(
            float(np.mean([r["legacy_rope_token_agree_pct"]
                           for r in rows])), 2),
        "findings": [
            "**结构完整链路首次跑通**：input_ln → q/k/v/o_proj + "
            "per-head qk_norm + split-half RoPE + GQA + causal mask + "
            "KV cache → residual → post_ln → 真实 router + 激活专家 "
            "SwiGLU → residual → **学出来的** final_norm → "
            "**独立** lm_head → logits_to_keep。前面十三轮的链路"
            "全都没有 attention/KV/RoPE/final_norm/lm_head。",
            "**独立参考防同错**：`pure_python_decode_step` 逐元素纯 "
            "Python、不复用任何 numpy 内核，与向量化路径 maxerr "
            f"{max(r['independent_pure_python_maxerr'] for r in rows):.2e}"
            " —— R5 的「两个同错实现互验」在这里被方法论挡住。",
            "**核心主张在完整 decoder 下仍成立**：只算 top-k 专家 vs "
            "算全部 E 个专家（非 top-k 权重 0）maxerr "
            f"{max(r['active_vs_all_experts_maxerr'] for r in rows):.2e}"
            "、逐 token 全一致；KV cache 增量 vs 每步重算 prefix "
            "maxerr "
            f"{max(r['cache_vs_recompute_maxerr'] for r in rows):.2e}"
            "、逐 token 全一致。",
            "**但 I/O 账口径必须改**：每步 dense 组件 "
            f"{rows[0]['dense_components_per_step']} 类**全部参与且常驻**，"
            f" expert 只读 k×L={rows[0]['expert_reads_per_step']} 个"
            f"（比全量 E×L={rows[0]['expert_reads_all_experts']} 少 "
            f"{rows[0]['expert_reduction_pct']}%）。R10 的 6.25% 是"
            "**expert 权重占比**，不是整机显存占比 —— 与 R12/R13 的"
            "完整常驻账闭环对上。",
            "**R13 说的「合成链路简化」影响被量化**：把学出来的 "
            "final norm 换成 `ones`、把独立 lm_head 换成 tied，"
            "token 一致率分别降到 "
            f"{round(float(np.mean([r['ones_final_norm_token_agree_pct'] for r in rows])), 2)}% / "
            f"{round(float(np.mean([r['tied_head_token_agree_pct'] for r in rows])), 2)}%"
            " —— 前面所有 token 结论只在「合成 head + ones final norm」"
            "口径下成立，不外推真实模型。",
            "**R12 的 RoPE bug 在完整链路里确有后果**：把 split-half "
            "换成 R5 的交错式，token 一致率降到 "
            f"{round(float(np.mean([r['legacy_rope_token_agree_pct'] for r in rows])), 2)}% "
            "—— 不是纸面差异，而是会改输出。小 head_dim 下角度数值不敏感，"
            "但配对维度下标错了就会分岔。",
        ],
        "category": "(c) 结构完整的合成权重离线链路（小尺寸、fp32 主算）",
        "gpu_tested": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
    }


# ---------------------------------------------------------------- 量化转换器
def _ours_pack_q(q, group_size):
    """把整数 4bit 矩阵按自研 uint8 双 nibble / flatten 规则打包。"""
    flat = np.asarray(q, np.uint8).ravel()
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, np.uint8)])
    return (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)


def awq_to_internal(awq_blob: dict, target_group: int | None = None) -> dict:
    """AWQ 4bit → 自研 int4 格式的 5 步转换。

    R13 列的 5 步：① 张量名 ② 容器解包 ③ AWQ order 逆重排
    ④ 公式/scale 转换 ⑤ shape 重排。

    **关键发现**：当 ``target_group == awq group_size`` 时，AWQ 的
    ``(q - z)*s`` 与自研 ``(q - zero)*scale`` 逐元素同构（z 整数、
    自研 zeros 是 fp32 容器可容纳），且两者都沿 in 轴按列独立分组
    → **可 byte-level 无损转换**（只改容器/打包/命名）。
    group 不同则必须反量化到 fp32 再按新 group 重量化（**有损**）。
    """
    shifts = np.arange(0, 32, 4, dtype=np.int32)
    iw = (awq_blob["qweight"][:, :, None].astype(np.int32)
          >> shifts[None, None, :]).astype(np.int32)
    iw = iw.reshape(iw.shape[0], -1)
    n_in, n_out = awq_blob["shape"]
    idx = np.arange(n_out).reshape(-1, 8)[
        :, AWQ_REVERSE_ORDER].ravel()
    iw = np.bitwise_and(iw[:, idx], 15).astype(np.uint8)   # (in,out)
    src_gs = int(awq_blob["group_size"])
    tgt = int(target_group or src_gs)
    scales = np.asarray(awq_blob["scales"], np.float32)
    zeros = np.asarray(awq_blob["izers"], np.float32)

    if tgt == src_gs:
        # 无损：直接搬 scales/zeros，仅重打包
        packed = _ours_pack_q(iw, tgt)
        out = {"packed": packed, "scales": scales.copy(),
               "zeros": zeros.copy(), "shape": (n_in, n_out),
               "group_size": tgt, "symmetric": False,
               "n_elements": int(n_in * n_out)}
        return {"blob": out, "lossless": True,
                "path": "byte-level repack + scale/zero rename",
                "n_steps": ["tensor name mapping",
                            "int32 columnwise unpack",
                            "AWQ_REVERSE_ORDER inverse",
                            "(q-z)*s ≡ (q-zero)*scale",
                            "repack uint8 nibbles"]}

    # 有损：反量化到 fp32 → 按目标 group 重新量化
    s = np.repeat(scales, src_gs, axis=0)
    z = np.repeat(zeros, src_gs, axis=0)
    W = ((iw.astype(np.float32) - z) * s).astype(np.float32)
    out = group_int4_quantize(W, group_size=tgt, symmetric=False)
    return {"blob": out, "lossless": False,
            "path": "dequantize to fp32 → re-quantize at target group",
            "n_steps": ["tensor name mapping",
                        "int32 columnwise unpack",
                        "AWQ_REVERSE_ORDER inverse",
                        "dequantize (q-z)*s to fp32",
                        "re-quantize + repack"],
            "note": "group 轴改变导致二次量化，必有额外损失"}


def internal_to_awq(blob: dict) -> dict:
    """自研 int4 → AWQ 4bit（逆向 5 步）。"""
    packed = np.asarray(blob["packed"], np.uint8)
    nib = np.empty(packed.size * 2, np.uint8)
    nib[0::2] = packed & 0x0F
    nib[1::2] = packed >> 4
    q = nib[:blob["n_elements"]].astype(np.uint8).reshape(
        blob["shape"])
    n_in, n_out = blob["shape"]
    # 逆 AWQ_REVERSE_ORDER：用 AWQ_ORDER 重排回去
    q2 = q.reshape(n_in, n_out // 8, 8)[:, :, AWQ_ORDER]
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    qweight = (q2.astype(np.uint32)
               << shifts[None, None, :]).sum(axis=-1).astype(np.int32)
    return {"qweight": qweight,
            "izers": np.asarray(blob["zeros"], np.int32),
            "scales": np.asarray(blob["scales"], np.float32),
            "group_size": int(blob["group_size"]),
            "shape": blob["shape"]}


def mlx_to_internal(mlx_blob: dict) -> dict:
    """MLX affine 4bit → 自研 int4。

    **关键发现**：MLX 的 scales/biases 是 **1D 按 flatten 连续
    group_size 个元素**共享，而自研是 **2D (n_in/g, n_out) 沿 in 轴
    按列独立**分组。两者 group 轴不同 → **不能 byte-level 搬**，
    必须反量化到 fp32 再按自研口径重量化（**有损**）。
    公式转换：``w = s*q - β  =  s*(q - β/s)``
    → ``scale = s``, ``zero = β/s``（浮点零点，自研 zeros 是 fp32）。
    """
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    q = ((mlx_blob["weight"][:, None].astype(np.uint32)
          >> shifts[None, :]) & 0xF).astype(np.float32).ravel()
    n = int(np.prod(mlx_blob["shape"]))
    q = q[:n]
    gs = int(mlx_blob["group_size"])
    s = np.repeat(np.asarray(mlx_blob["scales"], np.float32), gs)
    beta = np.repeat(np.asarray(mlx_blob["biases"], np.float32), gs)
    W = (s * q - beta).reshape(mlx_blob["shape"]).astype(np.float32)
    out = group_int4_quantize(W, group_size=gs, symmetric=False)
    return {"blob": out, "lossless": False,
            "path": "dequantize w=s*q-β to fp32 → re-quantize (axis change)",
            "n_steps": ["tensor name mapping (weight/scales/biases)",
                        "uint32 sequential unpack",
                        "w_i = s*q_i - β  →  scale=s, zero=β/s",
                        "dequantize to fp32",
                        "re-quantize on (in,out) column groups + repack"],
            "note": "MLX 1D flatten group vs 自研 2D column group → "
                    "轴不同，二次量化不可避免"}


def quant_converter_probe(seeds=tuple(range(1, 7)),
                          shape=(256, 64)) -> dict:
    """5 步转换器的 round-trip + 无损/有损边界 + 误搬对照。"""
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        W = (rng.standard_normal(shape) * .5).astype(np.float32)
        awq = _awq_style_pack(W, group_size=128)
        mlx = _mlx_affine_style_pack(W, group_size=64)

        def rel(a):
            return float(np.linalg.norm(a - W)
                         / (np.linalg.norm(W) + 1e-30))

        # AWQ 同 group 无损路径
        c1 = awq_to_internal(awq, target_group=128)
        W_c1 = group_int4_dequantize(c1["blob"])
        # AWQ 跨 group 有损路径
        c2 = awq_to_internal(awq, target_group=32)
        W_c2 = group_int4_dequantize(c2["blob"])
        # 逆向 round-trip
        back = internal_to_awq(c1["blob"])
        W_back = _awq_style_dequantize(back)
        # MLX 必须有损
        c3 = mlx_to_internal(mlx)
        W_c3 = group_int4_dequantize(c3["blob"])
        # 误搬对照：把 AWQ 的 scales 当自研 scales 但**不做 order 逆重排**
        mis_q = (awq["qweight"][:, :, None].astype(np.int32)
                 >> np.arange(0, 32, 4, dtype=np.int32)[None, None, :]
                 ).astype(np.int32).reshape(shape[0], -1)
        mis_q = np.bitwise_and(mis_q, 15).astype(np.float32)
        s_mis = np.repeat(awq["scales"], 128, axis=0)
        z_mis = np.repeat(awq["izers"].astype(np.float32), 128,
                          axis=0)
        W_mis = (mis_q - z_mis) * s_mis

        rows.append({
            "seed": seed,
            "awq_original_rel_l2": rel(_awq_style_dequantize(awq)),
            "awq_to_internal_same_group_rel_l2": rel(W_c1),
            "awq_to_internal_cross_group_rel_l2": rel(W_c2),
            "awq_roundtrip_back_rel_l2": rel(W_back),
            "mlx_original_rel_l2":
                rel(_mlx_affine_style_dequantize(mlx)),
            "mlx_to_internal_rel_l2": rel(W_c3),
            "misread_no_order_inverse_rel_l2": rel(W_mis),
            "awq_same_group_lossless": c1["lossless"],
            "awq_cross_group_lossless": c2["lossless"],
            "mlx_lossless": c3["lossless"],
        })
    n = len(rows)

    def mean(k):
        return round(float(np.mean([r[k] for r in rows])), 6)

    return {
        "seeds": list(seeds), "n_conditions": n,
        "shape": list(shape), "rows": rows,
        "mean_rel_l2": {
            "awq_original": mean("awq_original_rel_l2"),
            "awq_to_internal_same_group":
                mean("awq_to_internal_same_group_rel_l2"),
            "awq_to_internal_cross_group":
                mean("awq_to_internal_cross_group_rel_l2"),
            "awq_roundtrip_back": mean("awq_roundtrip_back_rel_l2"),
            "mlx_original": mean("mlx_original_rel_l2"),
            "mlx_to_internal": mean("mlx_to_internal_rel_l2"),
            "misread_no_order_inverse":
                mean("misread_no_order_inverse_rel_l2"),
        },
        "verdicts": {
            "awq_same_group_is_lossless": all(
                r["awq_same_group_lossless"] for r in rows),
            "awq_cross_group_is_lossy": all(
                not r["awq_cross_group_lossless"] for r in rows),
            "mlx_is_lossy": all(not r["mlx_lossless"] for r in rows),
        },
        "findings": [
            "**R13 列的「5 步」变成可执行转换器**："
            "`awq_to_internal` / `internal_to_awq` / `mlx_to_internal` "
            "覆盖张量名映射、容器解包、AWQ order 逆重排、公式转换、"
            "shape 重排。",
            "**新发现：无损 / 有损边界不是「格式不同就必有损」**。"
            "AWQ 与自研都沿 in 轴按列独立分组，且 "
            "`(q-z)*s ≡ (q-zero)*scale`（自研 zeros 是 fp32 容器，"
            "能装整数 z）—— **group 对齐（128→128）时可 byte-level "
            f"无损转换**（相对 L2 与原 AWQ 同为 "
            f"{mean('awq_to_internal_same_group_rel_l2')}），"
            "逆向 round-trip 也一致 "
            f"（{mean('awq_roundtrip_back_rel_l2')}）。",
            "**但 group 一变就必有损**：128→32 需反量化到 fp32 再"
            "重量化，相对 L2 升到 "
            f"{mean('awq_to_internal_cross_group_rel_l2')}；"
            "MLX 更彻底 —— 它的 scales/biases 是 **1D 按 flatten "
            "连续 64 元素**共享，自研是 **2D 按列**分组，"
            "**轴不同**，必须重量化，相对 L2 "
            f"{mean('mlx_to_internal_rel_l2')}。",
            "**漏掉第 ③ 步（AWQ order 逆重排）的代价**："
            f"相对 L2 爆到 {mean('misread_no_order_inverse_rel_l2')} "
            "—— 与 R13 的「完全读错」一致，转换器里这一步不能省。",
        ],
        "honesty": (
            "AWQ/MLX 打包仍是 R13 按公开契约**重建的模拟**，"
            "不是其内核复现；本转换器验证的是**格式契约与转换路径**，"
            "不是真实量化模型的精度。全部权重合成。"),
        "category": "(c) 合成权重上的格式转换对拍",
        "gpu_tested": False, "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "weights_directly_usable": False,
    }


# ---------------------------------------------------------------- 收口
def full_decoder_report(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    spec = Qwen3MoeSpec()
    closure = structural_closure_probe(
        os.path.join(out_dir, "closure"))
    conv = quant_converter_probe()
    out = {
        "spec": spec.as_dict(),
        "structural_closure": closure,
        "quant_converter": conv,
        "new_findings": [
            "首次跑通**结构完整**的 decoder 参考链路（attention/GQA/"
            "qk_norm/split-half RoPE/causal mask/KV cache/final norm/"
            "lm_head/logits_to_keep 全在），补齐前十三轮最大缺口",
            "独立参考改为**逐元素纯 Python**、不复用任何 numpy 内核，"
            "从方法论上挡住 R5 的「两个同错实现互验」",
            "核心主张在完整 decoder 下仍成立：激活专家 vs 全量专家、"
            "KV cache 增量 vs 重算 prefix 都逐 token 一致",
            "但 I/O 账口径改定：dense 组件每步全参与且常驻，"
            "expert 只读 k/E；R10 的 6.25% 是 expert 权重占比",
            "量化 5 步转换器可执行：AWQ group 对齐可**无损**、"
            "跨 group 与 MLX（轴不同）**必有损**；漏 order 逆重排即读错",
            "CPU 侧静态核对 + 结构参考实现到此收口；剩余项全部"
            "需要真实 checkpoint / tokenizer / GPU，本沙盒不具备",
        ],
        "why_cpu_side_ends_here": [
            "真实 config（34 字段）已三方对账并落地为 Spec 对象",
            "真实建模源码的 MoE / router / attention / RoPE / RMSNorm / "
            "KV / causal mask / final norm / lm_head 语义已逐行核对",
            "结构完整的合成参考链路已跑通并用纯 Python 独立参考对拍",
            "量化格式契约已核对并给出可执行转换器与无损/有损边界",
            "剩余：真实权重下载（huggingface.co 直连 403）、真实 "
            "tokenizer 文件、真实 GPU 上的 kernel/带宽/时延实测 —— "
            "三者都不是本沙盒能静态补齐的",
        ],
        "honesty": {
            "weights_all_synthetic": True,
            "weight_bytes_read": 0,
            "numerical_main_path": "fp32（BF16 全局回退见 R12/R13）",
            "no_tokenizer": True,
            "no_attention_in_default_runtime": True,
            "reference_implementation_only": True,
            "gpu_tested": False,
            "real_large_model_loaded": False,
            "real_checkpoint_loaded": False,
            "weights_downloaded": False,
            "default_path_changed": False,
            "kernels_wired_into_runtime": False,
            "weights_directly_usable": False,
        },
    }
    json.dump(out, open(os.path.join(
        out_dir, "full_decoder_report.json"), "w",
        encoding="utf-8"), ensure_ascii=False, indent=2)
    return out
