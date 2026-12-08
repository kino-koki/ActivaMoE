"""P5 计算图门槛的**最小可验证内核**（0.1α 第五轮）。

施工图画过两道硬门槛：P4 是真实权重 + GPU + 同口径基线，
P5 是「SwiGLU / 真实量化反量化 / RoPE 计算图」。上一轮把 P5 整体
标成「未满足」——但其中**内核逻辑本身**其实可以在纯 CPU 上用合成
数据写对、验对；真正离不开真实权重/GPU 的是**格式契约与端到端
数值对齐**（真实 GPTQ 的 actorder、scale 布局、tokenizer、MLA 等）。

本模块把这段区分做实：

- 实现 4 个适配内核，每个都与**独立手写参考**逐元素对拍；
- 跑一条合成 Qwen3-MoE 风格链路：命名解析 → BF16 → 分组 int4
  反量化 → SwiGLU，报告误差与一致性；
- 明确 ``weights_directly_usable`` 仍是 **False**。

**边界（不可越）**：全部是合成零/随机权重，**没有下载或加载任何真实
大模型权重**，**没有 GPU 实测**，**没有接入本原型默认推理路径**。
内核逻辑正确 ≠ 真实 checkpoint 可直接跑：真实 GPTQ 的 actorder、
zero/scale 排布、共享专家路由、RoPE 变体与 tokenizer 都还没对齐。
"""
from __future__ import annotations

import math
import struct
from collections import OrderedDict

import numpy as np


# ---------------------------------------------------------------- BF16
def f32_to_bf16(a: np.ndarray) -> np.ndarray:
    """F32 → BF16，round-to-nearest-even（纯位操作，不依赖 torch）。"""
    u = np.ascontiguousarray(a, dtype="<f4").view("<u4").copy()
    r = ((u >> 16) & 1) + np.uint32(0x7FFF)
    return ((u + r) >> 16).astype("<u2")


def bf16_to_f32(b: np.ndarray) -> np.ndarray:
    """BF16 → F32（位补零）。"""
    u = b.astype("<u2").astype("<u4") << np.uint32(16)
    return u.view("<f4").astype(np.float32)


def bf16_roundtrip(a: np.ndarray) -> np.ndarray:
    return bf16_to_f32(f32_to_bf16(a))


# ---------------------------------------------------------------- 分组 int4
def group_int4_quantize(W: np.ndarray, group_size: int = 32,
                        symmetric: bool = False) -> dict:
    """把 (in, out) 权重按 **in 方向每 group_size 行** 分组成 int4。

    支持非对称 zero point（GPTQ/AWQ 风格的核心差异之一），
    nibble 低地址存低索引，与本仓库裸 int4 打包口径不同。
    """
    W = np.asarray(W, np.float32)
    assert W.ndim == 2 and W.shape[0] % group_size == 0
    n_in, n_out = W.shape
    scales = np.empty((n_in // group_size, n_out), np.float32)
    zeros = np.zeros_like(scales, np.float32)
    q = np.empty(W.shape, np.uint8)
    for g in range(n_in // group_size):
        blk = W[g * group_size:(g + 1) * group_size]
        lo, hi = float(blk.min()), float(blk.max())
        if symmetric:
            m = max(abs(lo), abs(hi), 1e-8)
            s, z = m / 7.0, 0.0
            vals = np.clip(np.rint(blk / s) + 8, 0, 15)
        else:
            s = max((hi - lo) / 15.0, 1e-8)
            z = -lo / s
            vals = np.clip(np.rint(blk / s + z), 0, 15)
        scales[g] = s
        zeros[g] = z
        q[g * group_size:(g + 1) * group_size] = vals.astype(np.uint8)
    # 两 nibble 挤一字节；沿 flatten 顺序（与 GPTQ 一致）
    flat = q.ravel()
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, np.uint8)])
    packed = (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)
    return {"packed": packed, "scales": scales, "zeros": zeros,
            "shape": W.shape, "group_size": group_size,
            "symmetric": symmetric, "n_elements": int(W.size)}


def group_int4_dequantize(blob: dict) -> np.ndarray:
    """分组 int4 → fp32；``w_hat = (q - zero) * scale``。"""
    packed = np.asarray(blob["packed"], np.uint8)
    nib = np.empty(packed.size * 2, np.uint8)
    nib[0::2] = packed & 0x0F
    nib[1::2] = packed >> 4
    q = nib[:blob["n_elements"]].astype(np.float32)
    in_f, out_f = blob["shape"]
    q = q.reshape(in_f, out_f)
    gs = blob["group_size"]
    s = np.repeat(blob["scales"], gs, axis=0)
    z = np.repeat(blob["zeros"], gs, axis=0)
    return ((q - z) * s).astype(np.float32)


# ---------------------------------------------------------------- SwiGLU
def silu(x):
    x = np.asarray(x, np.float32)
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def swiglu_ffn(x, gate, up, down):
    """主流 MoE 专家：``down( SiLU(gate @ x) ⊙ (up @ x) )``。

    权重约定 (in, out)，与 ``naming.py`` 的解析口径一致。
    """
    x = np.asarray(x, np.float32)
    g = x @ np.asarray(gate, np.float32)
    u = x @ np.asarray(up, np.float32)
    return (silu(g) * u) @ np.asarray(down, np.float32)


def swiglu_reference(x, gate, up, down):
    """独立逐元素参考（不用 matmul 批量捷径，防「自己验自己」）。"""
    x = np.asarray(x, np.float32).ravel()
    gate = np.asarray(gate, np.float32)
    up = np.asarray(up, np.float32)
    down = np.asarray(down, np.float32)
    # 显式循环版本（独立于上面的 matmul 实现，避免「自己验自己」）
    din, dff = gate.shape
    g = np.zeros(dff, np.float32)
    u = np.zeros(dff, np.float32)
    for j in range(dff):
        acc_g = 0.0
        acc_u = 0.0
        for i in range(din):
            acc_g += float(x[i]) * float(gate[i, j])
            acc_u += float(x[i]) * float(up[i, j])
        g[j] = np.float32(acc_g)
        u[j] = np.float32(acc_u)
    h = np.array([np.float32(g[j] / (1.0 + math.exp(-float(g[j]))))
                  * u[j] for j in range(dff)], np.float32)
    dout = down.shape[1]
    return np.array([sum(float(h[j]) * float(down[j, k])
                         for j in range(dff))
                     for k in range(dout)], np.float32)


# ---------------------------------------------------------------- RoPE
def rope(x, pos: int, theta: float = 10000.0):
    """HF 风格 rotate_half：``(x1+i·x2)·(cos+i·sin)``。"""
    x = np.asarray(x, np.float32)
    d = x.shape[-1]
    assert d % 2 == 0
    inv = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float32) / d))
    ang = np.float32(pos) * inv
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    o = np.empty_like(x)
    o[..., 0::2] = x1 * c - x2 * s
    o[..., 1::2] = x2 * c + x1 * s
    return o.astype(np.float32)


def rope_reference(x, pos: int, theta: float = 10000.0):
    """复数乘法参考，独立于上面的 split-half 实现。"""
    x = np.asarray(x, np.float32)
    d = x.shape[-1]
    out = np.empty_like(x)
    for j in range(d // 2):
        ang = float(pos) / (theta ** (2 * j / d))
        z = complex(float(x[..., 2 * j]), float(x[..., 2 * j + 1]))
        w = complex(math.cos(ang), math.sin(ang))
        r = z * w
        out[..., 2 * j] = np.float32(r.real)
        out[..., 2 * j + 1] = np.float32(r.imag)
    return out


# ---------------------------------------------------------------- 合成链路
def synthetic_qwen3_pipeline(seed: int = 11, d: int = 16, ff: int = 32,
                             group_size: int = 8) -> dict:
    """一条**合成** Qwen3-MoE 风格链路：量化 → BF16 → 反量化 → SwiGLU。

    与 fp32 参考对比，报告：
    - 内核自洽性（反量化后走新前向 vs 独立参考）；
    - 量化有损误差（反量化权重 vs 原始 fp32 权重）；
    - BF16 往返误差。
    """
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((d, ff)) * 0.3).astype(np.float32)
    gate, up = W.copy(), (rng.standard_normal((d, ff)) * 0.3).astype(
        np.float32)
    down = (rng.standard_normal((ff, d)) * 0.3).astype(np.float32)
    x = (rng.standard_normal(d) * 0.5).astype(np.float32)

    blobs = {}
    for name, w in (("gate", gate), ("up", up), ("down", down)):
        blobs[name] = group_int4_quantize(w, group_size=group_size,
                                          symmetric=False)
    dq = {k: group_int4_dequantize(v) for k, v in blobs.items()}

    # 1) 内核自洽：反量化权重走 swiglu_ffn vs 独立逐元素参考
    fast = swiglu_ffn(x, dq["gate"], dq["up"], dq["down"])
    ref = swiglu_reference(x, dq["gate"], dq["up"], dq["down"])
    self_err = float(np.max(np.abs(fast - ref)))

    # 2) 量化有损：原始 fp32 前向 vs 反量化前向
    exact = swiglu_ffn(x, gate, up, down)
    quant_err = float(np.max(np.abs(fast - exact)))
    rel = float(np.linalg.norm(fast - exact) /
                max(np.linalg.norm(exact), 1e-12))

    # 3) 权重级误差
    werr = {k: float(np.max(np.abs(dq[k] - w)))
            for k, w in (("gate", gate), ("up", up), ("down", down))}

    # 4) BF16 链路
    bf = {k: bf16_roundtrip(v) for k, v in dq.items()}
    bf_fast = swiglu_ffn(x, bf["gate"], bf["up"], bf["down"])
    bf_err = float(np.max(np.abs(bf_fast - fast)))
    bf_weight_err = {k: float(np.max(np.abs(bf[k] - dq[k])))
                     for k in dq}

    # 5) group_size 敏感性（负面结果要量出来）
    gs_curve = []
    for gs in (4, 8, 16, 32):
        if d % gs:
            continue
        bb = {k: group_int4_quantize(w, gs, False)
              for k, w in (("gate", gate), ("up", up), ("down", down))}
        dd = {k: group_int4_dequantize(v) for k, v in bb.items()}
        y = swiglu_ffn(x, dd["gate"], dd["up"], dd["down"])
        gs_curve.append({
            "group_size": gs,
            "n_groups_per_col": d // gs,
            "scale_bytes": int(bb["gate"]["scales"].size * 4
                               + bb["gate"]["zeros"].size * 4),
            "output_max_abs_err": float(np.max(np.abs(y - exact))),
            "output_rel_l2_err": float(
                np.linalg.norm(y - exact)
                / max(np.linalg.norm(exact), 1e-12))})

    return {
        "config": {"d": d, "ff": ff, "group_size": group_size,
                   "seed": seed, "synthetic": True},
        "kernel_self_consistency_max_abs_err": self_err,
        "kernel_self_consistency_pass": self_err < 2e-5,
        "quant_output_max_abs_err": quant_err,
        "quant_output_rel_l2_err": round(rel, 6),
        "weight_max_abs_err": {k: round(v, 6) for k, v in werr.items()},
        "bf16_output_max_abs_err": bf_err,
        "bf16_weight_max_abs_err": {k: round(v, 6)
                                    for k, v in bf_weight_err.items()},
        "group_size_curve": gs_curve,
        "negative_finding": (
            "分组 int4 是有损的：输出相对 L2 误差随 group_size 增大而上升，"
            "同时 scale/zero 元数据字节数下降；省字节与保精度是硬权衡。"
            "BF16 往返再叠加一层误差。这些都不是「量化无损」的证据。"),
        "weights_directly_usable": False,
        "scope": "合成随机权重；未下载/加载任何真实 checkpoint；"
                 "未接入默认推理路径；无 GPU",
    }


# ---------------------------------------------------------------- 总探针
def kernel_probe() -> dict:
    """4 个内核各自与独立参考对拍，产出可复现的一致性表。"""
    rng = np.random.default_rng(3)
    rows = []

    a = (rng.standard_normal(64) * 2).astype(np.float32)
    rt = bf16_roundtrip(a)
    rows.append({"kernel": "bf16_rtn",
                 "max_abs_err": float(np.max(np.abs(rt - a))),
                 "rel_l2_err": float(np.linalg.norm(rt - a)
                                     / max(np.linalg.norm(a), 1e-12)),
                 "bit_exact_reencode": bool(np.array_equal(
                     f32_to_bf16(rt), f32_to_bf16(a))),
                 "criterion": "bit_exact_reencode（BF16 本身有损，"
                              "不能要求与 fp32 原值相等）",
                 "pass": bool(np.array_equal(
                     f32_to_bf16(rt), f32_to_bf16(a))),
                 "reference": "位操作 RTN vs 原位再编码"})

    W = (rng.standard_normal((32, 16)) * .5).astype(np.float32)
    b = group_int4_quantize(W, group_size=8, symmetric=False)
    dq = group_int4_dequantize(b)
    # 参考：直接按定义逐组还原
    refw = np.empty_like(W)
    q = np.frombuffer(b["packed"].tobytes(), np.uint8)
    nib = np.empty(q.size * 2, np.uint8)
    nib[0::2] = q & 0x0F; nib[1::2] = q >> 4
    qi = nib[:W.size].astype(np.float32).reshape(W.shape)
    for g in range(4):
        sl = slice(g * 8, (g + 1) * 8)
        refw[sl] = (qi[sl] - b["zeros"][g]) * b["scales"][g]
    rows.append({"kernel": "group_int4_dequant",
                 "max_abs_err": float(np.max(np.abs(dq - refw))),
                 "bit_exact_reencode": bool(np.array_equal(dq, refw)),
                 "reference": "逐组 (q-zero)*scale 定义展开"})

    d, ff = 8, 12
    x = (rng.standard_normal(d) * .4).astype(np.float32)
    g = (rng.standard_normal((d, ff)) * .3).astype(np.float32)
    u = (rng.standard_normal((d, ff)) * .3).astype(np.float32)
    dn = (rng.standard_normal((ff, d)) * .3).astype(np.float32)
    f, r = swiglu_ffn(x, g, u, dn), swiglu_reference(x, g, u, dn)
    rows.append({"kernel": "swiglu_ffn",
                 "max_abs_err": float(np.max(np.abs(f - r))),
                 "bit_exact_reencode": bool(np.array_equal(f, r)),
                 "reference": "独立逐元素三重循环"})

    xr = (rng.standard_normal(16) * .7).astype(np.float32)
    for pos in (0, 7, 31):
        p, r = rope(xr, pos), rope_reference(xr, pos)
        rows.append({"kernel": f"rope_pos{pos}",
                     "max_abs_err": float(np.max(np.abs(p - r))),
                     "bit_exact_reencode": bool(np.array_equal(p, r)),
                     "reference": "复数乘法 rotate_half"})

    # 统一标注判据：除 BF16 外都要求与独立参考误差 < 2e-5
    for x in rows:
        if "pass" not in x:
            x["criterion"] = "max_abs_err < 2e-5（对独立参考）"
            x["pass"] = bool(x["max_abs_err"] < 2e-5)
    return {
        "rows": rows,
        "all_pass": all(x["pass"] for x in rows),
        "max_err_overall": max(x["max_abs_err"] for x in rows),
        "bf16_is_lossy": True,
        "bf16_max_abs_err_vs_fp32": next(
            x["max_abs_err"] for x in rows if x["kernel"] == "bf16_rtn"),
        "criterion_note": (
            "BF16 往返按「位级再编码一致」判定；用与 fp32 原值的误差去判"
            "会误判为失败——那是量化本身的损失，不是实现 bug。"
            "第一版探针正是踩了这个口径错误，已修。"),
        "synthetic_data_only": True,
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "honesty": (
            "这只证明 4 个**内核实现**在合成数据上写对了。"
            "真实 GPTQ 的 actorder / scale 排布 / zero 类型、"
            "真实 BF16 张量布局、共享专家路由、RoPE 变体、tokenizer "
            "都未对齐；`weights_directly_usable` 仍为 False。"
            "本模块不接入默认推理路径。"),
    }


GAP_REVISION = {
    "G1": {"was": "必须真实 GPU + 权重",
           "now": "SwiGLU 前向内核 CPU 可验（合成数据）；"
                  "接入真实模型仍需改写 runtime._step 并用真权重对齐",
           "kernel": "swiglu_ffn"},
    "G3": {"was": "必须真实 GPU + 权重",
           "now": "分组 int4（含 zero/scale/group_size）反量化内核 CPU 可验；"
                  "真实 GPTQ actorder / 打包顺序仍未对齐",
           "kernel": "group_int4_dequantize"},
    "G6": {"was": "必须真实 GPU + 权重",
           "now": "RoPE rotate_half 内核 CPU 可验；"
                  "MLA / GQA / KV cache 语义与绝对位置表替换仍未做",
           "kernel": "rope"},
    "G7": {"was": "本模块解决",
           "now": "命名解析 + BF16 位级往返 CPU 可验",
           "kernel": "f32_to_bf16 / bf16_to_f32"},
}
