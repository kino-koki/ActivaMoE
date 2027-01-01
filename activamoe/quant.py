"""量化分片格式 V2：把专家权重的 W1/W2 压成 int8 / int4。

**这一层是有损的**，和 fp32 分片不同：不承诺逐 token 一致。
格式向后兼容——运行时按 magic 分派，`AMOE` 走 fp32 老路径，
`AMQ2` 走这里的反量化路径，上层 `_forward_step` 完全不用改。

分片布局（每专家一个页对齐 slot）：

    QHEADER(52B) | qW1 | b1(fp32) | qW2 | b2(fp32) | scales(fp32[])

- dtype: 1=int8, 2=int4（两个 nibble/字节）
- axis:  0=per-tensor（2 个 scale）, 1=per-channel（按输出列，
  W1 有 ff 个、W2 有 d 个）
- 量化整数用无符号偏移存储：int8 = q+128, int4 = q+8 打包成 nibble
- b1/b2 不量化（占比极小，量化它们不划算且放大误差）

命令：
    activamoe quantize --model ./served_model --out ./served_int4 \\
                       --dtype int4 --axis tensor
    activamoe quality  --fp32 ./served_model --quant ./served_int4 --seeds 8
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct

import numpy as np

QMAGIC = b"AMQ2"
QVERSION = 2
# magic, ver, layer, expert, d, ff, k, dtype, axis, n_scales,
# n1..n4 (parts 字节数), sha16
QHEADER = struct.Struct("<4sHHHHHHBBHIIII16s")
F4 = np.dtype("<f4")

DTYPES = {"fp32": 0, "int8": 1, "int4": 2}
DTYPE_NAMES = {v: k for k, v in DTYPES.items()}
AXES = {"tensor": 0, "channel": 1}
AXIS_NAMES = {v: k for k, v in AXES.items()}


# ---------------------------------------------------------------- 编解码
def _qmax(dtype: int) -> int:
    return 127 if dtype == 1 else 7


def _scales_for(W: np.ndarray, dtype: int, axis: int):
    """返回 (scale 数组, 广播用的除数视图)。"""
    q = _qmax(dtype)
    if axis == 0:
        s = np.array([max(float(np.abs(W).max()), 1e-8) / q], np.float32)
        return s, s[0]
    # per-channel：按输出列（axis=1）
    mx = np.abs(W).max(axis=0).astype(np.float32)
    s = np.maximum(mx, np.float32(1e-8)) / np.float32(q)
    return s, s[None, :]


def quantize_array(W: np.ndarray, dtype: int, axis: int):
    """-> (bytes, scale_array)。W 形状 (in, out)。"""
    s, div = _scales_for(W, dtype, axis)
    q = _qmax(dtype)
    qi = np.clip(np.rint(W / div), -q - 1, q).astype(np.int32)
    if dtype == 1:
        raw = (qi + 128).astype(np.uint8).tobytes()
    else:
        nib = (qi.astype(np.int32).ravel() + 8).astype(np.uint8)
        if nib.size % 2:
            nib = np.concatenate([nib, np.zeros(1, np.uint8)])
        lo, hi = nib[0::2], nib[1::2]
        raw = (lo | (hi << 4)).astype(np.uint8).tobytes()
    return raw, s


def dequantize_array(raw: bytes, dtype: int, n: int, scale: np.ndarray,
                     shape) -> np.ndarray:
    """从编码字节恢复 fp32 权重。n 是逻辑元素个数。"""
    if dtype == 1:
        q = np.frombuffer(raw, dtype=np.uint8, count=n).astype(np.float32)
        q -= 128.0
    else:
        packed = np.frombuffer(raw, dtype=np.uint8)
        nib = np.empty(packed.size * 2, np.uint8)
        nib[0::2] = packed & 0x0F
        nib[1::2] = packed >> 4
        q = nib[:n].astype(np.float32) - 8.0
    w = q.reshape(shape)
    if scale.size == 1:
        return (w * scale[0]).astype(np.float32)
    return (w * scale[None, :]).astype(np.float32)


def pack_expert(cfg, arrays: dict, dtype: int, axis: int,
                layer: int, expert: int, page: int = 4096):
    """把 fp32 专家打包成 V2 分片（含页对齐填充）。"""
    d, ff = cfg.d, cfg.ff
    W1 = np.ascontiguousarray(arrays["W1"], F4)
    b1 = np.ascontiguousarray(arrays["b1"], F4)
    W2 = np.ascontiguousarray(arrays["W2"], F4)
    b2 = np.ascontiguousarray(arrays["b2"], F4)
    p1, s1 = quantize_array(W1, dtype, axis)
    p3, s3 = quantize_array(W2, dtype, axis)
    p2, p4 = b1.tobytes(), b2.tobytes()
    scales = np.concatenate([s1, s3]).astype(F4)
    parts = [p1, p2, p3, p4, scales.tobytes()]
    body = b"".join(parts)
    sha = hashlib.sha256(body).digest()[:16]
    head = QHEADER.pack(QMAGIC, QVERSION, layer, expert, d, ff, cfg.k,
                        dtype, axis, scales.size,
                        *(len(x) for x in parts[:4]), sha)
    blob = head + body
    slot = int(math.ceil(len(blob) / page) * page)
    return blob + bytes(slot - len(blob)), slot, {
        "layer": layer, "expert": expert,
        "sha256": hashlib.sha256(body).hexdigest(),
        "bytes": len(body), "scale_count": int(scales.size),
        "W1_rel_err": _rel_err(W1, dequantize_array(
            p1, dtype, W1.size, s1, W1.shape)),
        "W2_rel_err": _rel_err(W2, dequantize_array(
            p3, dtype, W2.size, s3, W2.shape)),
    }


def _rel_err(a, b):
    den = max(float(np.linalg.norm(a)), 1e-12)
    return float(np.linalg.norm(a - b) / den)


class PackedWeight:
    """量化权重常驻形态：只保存编码字节 + scale，不保存 fp32 展开。

    通过 ``__array__`` 在被 ``@`` 使用时临时反量化成 fp32，算完即弃。
    于是 ``resident`` / LRU 槽位里驻留的是 int8/int4 字节（约 1/4~1/8），
    而不是 fp32 权重；代价是每次前向多一次展开（用时间换内存）。

    与 fp32 路径的数值**逐 bit 一致**：展开走的是同一个
    ``dequantize_array``，没有额外近似。
    """

    __slots__ = ("raw", "dtype", "n", "shape", "scale", "owner", "name",
                 "_i8")

    def __init__(self, raw, dtype, n, shape, scale, owner=None, name="W"):
        self.raw = raw                 # bytes，不持有 mmap 导出指针
        self.dtype = dtype
        self.n = n
        self.shape = shape
        self.scale = scale
        self.owner = owner
        self.name = name
        self._i8 = None

    def int8_array(self):
        """还原成 (in,out) int8，供 C 整数 GEMM 用；懒缓存。

        int8 分片：raw 是 q+128 的 uint8，减 128 即真实整数。
        int4 分片：raw 是每字节两个 nibble（q+8），解包减 8。
        两种结果都是 int8 且**仍是打包量级**（1 字节/元素），
        不是 fp32 展开。
        """
        if self._i8 is None:
            b = np.frombuffer(self.raw, dtype=np.uint8)
            if self.dtype == 1:
                q = b.astype(np.int16) - 128
                self._i8 = np.ascontiguousarray(
                    q[:self.n].reshape(self.shape), dtype=np.int8)
            else:
                nib = np.empty(b.size * 2, np.uint8)
                nib[0::2] = b & 0x0F
                nib[1::2] = b >> 4
                q = nib[:self.n].astype(np.int16) - 8
                self._i8 = np.ascontiguousarray(
                    q.reshape(self.shape), dtype=np.int8)
        return self._i8

    @property
    def nbytes(self):
        return len(self.raw) + self.scale.nbytes

    def materialize(self):
        t = __import__("time").perf_counter()
        W = dequantize_array(self.raw, self.dtype, self.n,
                             self.scale, self.shape)
        if self.owner is not None:
            st = self.owner.stats
            with self.owner._lock:
                st["materialize_calls"] += 1
                st["materialize_fp32_bytes"] += W.nbytes
                st["materialize_seconds"] += (
                    __import__("time").perf_counter() - t)
        return W

    def __array__(self, dtype=None, copy=None):
        W = self.materialize()
        if dtype is not None and W.dtype != dtype:
            W = W.astype(dtype, copy=False)
        return W

    def __repr__(self):
        return (f"PackedWeight({DTYPE_NAMES.get(self.dtype, '?')}, "
                f"shape={self.shape}, {self.nbytes}B)")


def parse_expert(raw, cfg, packed: bool = False, owner=None) -> dict:
    """V2 分片 -> {"W1","b1","W2","b2"}。

    ``packed=False``（默认）：W1/W2 展开成 fp32 ndarray（旧行为）。
    ``packed=True``：W1/W2 是 :class:`PackedWeight`，常驻只占量化字节，
    被 @ 使用时临时展开；数值与 fp32 展开完全一致。
    """
    (magic, ver, _l, _e, d, ff, k, dtype, axis, nsc,
     n1, n2, n3, n4, sha) = QHEADER.unpack_from(raw, 0)
    if magic != QMAGIC:
        raise ValueError("不是 V2 量化分片")
    if ver != QVERSION:
        raise ValueError(f"量化分片版本 {ver} 不受支持")
    if (d, ff, k) != (cfg.d, cfg.ff, cfg.k):
        raise ValueError(f"量化分片形状 {(d, ff, k)} 与配置不符")
    if dtype not in (1, 2) or axis not in (0, 1):
        raise ValueError(f"未知 dtype/axis: {dtype}/{axis}")
    off = QHEADER.size
    # pack 时 sha 覆盖完整 body（含尾部 scales 段），校验范围必须一致
    body_len = n1 + n2 + n3 + n4 + nsc * 4
    body = bytes(raw[off:off + body_len])
    if hashlib.sha256(body).digest()[:16] != sha:
        raise ValueError("量化分片 SHA256 校验失败")
    p1 = body[:n1]; p2 = body[n1:n1+n2]
    p3 = body[n1+n2:n1+n2+n3]; p4 = body[n1+n2+n3:n1+n2+n3+n4]
    # scale 必须复制：np.frombuffer 会持有 raw 的导出指针，
    # mmap 后端下会让 close() 抛 BufferError
    sc = np.frombuffer(raw, dtype=F4, count=nsc,
                       offset=off + n1 + n2 + n3 + n4).copy()
    if axis == 0:
        s1, s3 = sc[:1].copy(), sc[1:2].copy()
    else:
        s1, s3 = sc[:ff].copy(), sc[ff:ff + d].copy()
    b1 = np.frombuffer(raw, dtype=F4, count=n2 // 4,
                       offset=off + n1).copy()
    b2 = np.frombuffer(raw, dtype=F4, count=n4 // 4,
                       offset=off + n1 + n2 + n3).copy()
    if packed:
        return {
            "W1": PackedWeight(p1, dtype, d * ff, (d, ff), s1,
                               owner, "W1"),
            "b1": b1,
            "W2": PackedWeight(p3, dtype, ff * d, (ff, d), s3,
                               owner, "W2"),
            "b2": b2,
        }
    return {
        "W1": dequantize_array(p1, dtype, d * ff, s1, (d, ff)),
        "b1": b1,
        "W2": dequantize_array(p3, dtype, ff * d, s3, (ff, d)),
        "b2": b2,
    }


def header_info(raw):
    """不校验 body，只读头，供 verify / info 用。"""
    return QHEADER.unpack_from(raw, 0)


# ---------------------------------------------------------------- 转换
def quantize_model(src_dir: str, out_dir: str, dtype: str = "int4",
                   axis: str = "tensor", quiet: bool = False) -> dict:
    """把 fp32 模型目录转成量化目录；dense.npz / config 原样复制。"""
    from .runtime import (ModelConfig, HEADER, MAGIC, VERSION,
                          _slot_bytes, load_dense)
    if dtype not in ("int8", "int4"):
        raise ValueError("dtype 只能是 int8 / int4")
    if axis not in AXES:
        raise ValueError("axis 只能是 tensor / channel")
    cfg = ModelConfig.load(os.path.join(src_dir, "runtime_config.json"))
    from .manifest import load_manifest
    load_manifest(src_dir, cfg, required=True)  # 源清单必须完整有效
    load_dense(src_dir, cfg)                  # 确保源目录完整
    dt, ax = DTYPES[dtype], AXES[axis]
    os.makedirs(os.path.join(out_dir, "shards"), exist_ok=True)
    shutil.copyfile(os.path.join(src_dir, "dense.npz"),
                    os.path.join(out_dir, "dense.npz"))
    shutil.copyfile(os.path.join(src_dir, "runtime_config.json"),
                    os.path.join(out_dir, "runtime_config.json"))

    src_slot = _slot_bytes(cfg)
    total_qbytes = 0
    shard_meta = []
    for l in range(cfg.L):
        sp = os.path.join(src_dir, "shards", f"L{l:03d}.ash")
        op = os.path.join(out_dir, "shards", f"L{l:03d}.ash")
        with open(sp, "rb") as f, open(op, "wb") as g:
            for e in range(cfg.E):
                f.seek(e * src_slot)
                raw = f.read(src_slot)
                if len(raw) != src_slot:
                    raise ValueError(
                        f"源分片 L{l}E{e} 不完整（读取 {len(raw)} 字节，"
                        f"期望 fp32 槽位 {src_slot} 字节）")
                (magic, ver, _l, _e, d, ff, k,
                 n1, n2, n3, n4, sha) = HEADER.unpack_from(raw, 0)
                if magic != MAGIC or ver != VERSION:
                    raise ValueError(
                        f"源分片 L{l}E{e} 不是 fp32 V1 格式")
                pos = HEADER.size
                arrays = {}
                for name, n, shape in (("W1", n1, (d, ff)),
                                      ("b1", n2, (ff,)),
                                      ("W2", n3, (ff, d)),
                                      ("b2", n4, (d,))):
                    arrays[name] = np.frombuffer(
                        raw, dtype=F4, count=n // 4,
                        offset=pos).reshape(shape).copy()
                    pos += n
                blob, slot, meta = pack_expert(cfg, arrays, dt, ax, l, e)
                g.write(blob)
                total_qbytes += len(blob)
                meta["offset"] = e * slot
                meta["slot_bytes"] = slot
                shard_meta.append(meta)
    slot = shard_meta[0]["slot_bytes"]
    logically = cfg.L * cfg.E * slot
    with open(os.path.join(out_dir, "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump({
            "format": "activamoe-shards-quantized",
            "version": QVERSION, "quant_dtype": dtype,
            "quant_axis": axis, "slot_bytes": slot,
            "source": "activamoe quantize",
            "fp32_slot_bytes": src_slot,
            "shards": shard_meta,
        }, f, ensure_ascii=False, indent=2)

    errs = [m["W1_rel_err"] for m in shard_meta] + \
           [m["W2_rel_err"] for m in shard_meta]
    rep = {
        "dtype": dtype, "axis": axis,
        "shards": cfg.L * cfg.E,
        "fp32_slot_bytes": src_slot, "quant_slot_bytes": slot,
        "fp32_total_mib": round(cfg.L * cfg.E * src_slot / 2**20, 3),
        "quant_total_mib": round(logically / 2**20, 3),
        "compression": round(src_slot / slot, 2),
        "weight_rel_err": {"mean": round(float(np.mean(errs)), 5),
                           "max": round(float(np.max(errs)), 5)},
    }
    if not quiet:
        print(f"quantize OK -> {out_dir}  {dtype}/{axis}")
        print(f"  分片 {src_slot/1024:.1f} -> {slot/1024:.1f} KiB "
              f"({rep['compression']}x)")
        print(f"  目录逻辑大小 {rep['fp32_total_mib']} -> "
              f"{rep['quant_total_mib']} MiB")
        print(f"  权重相对误差 mean={rep['weight_rel_err']['mean']} "
              f"max={rep['weight_rel_err']['max']}")
    return rep


# ---------------------------------------------------------------- 质量评测
def quality_report(fp32_dir: str, quant_dir: str, seeds: int = 8,
                   tokens: int = 24, quiet: bool = False) -> dict:
    """量化有损后到底差多少：单专家误差、logits、自回归一致率与分岔点。

    不包装成「几乎无损」：报告最差 seed、分岔点分布、是否能回到同轨。
    """
    from .runtime import ActivaMoE, _gelu
    a = b = None
    try:
        a = ActivaMoE.from_pretrained(fp32_dir, backend="resident")
        b = ActivaMoE.from_pretrained(quant_dir, backend="resident")
        # 不校验的话，把 fp32 目录当 --quant 传会输出「质量报告 fp32/None」
        # cos=1.0 / 一致率 1.0 的假报告（其实是在跟自己比）；反过来传
        # 同样静默给出无意义数字；不同模型的目录也会算出误导性结论。
        if a.store.quantized:
            raise ValueError(
                f"--fp32 目录是量化模型（quant_dtype="
                f"{a.store.quant_dtype}）: {fp32_dir}\n"
                "  请把 fp32 原目录传给 --fp32")
        if not b.store.quantized:
            raise ValueError(
                f"--quant 目录不是量化模型（quant_dtype="
                f"{b.store.quant_dtype}）: {quant_dir}\n"
                "  先用 activamoe quantize --model <fp32目录> "
                "--out <量化目录> 生成")
        if a.config != b.config:
            raise ValueError(
                "--fp32 与 --quant 的 runtime_config.json 不一致，"
                "无法比较不同模型的量化质量")
        # 1) 单专家输出误差（同一隐状态喂给两个版本）
        rng = np.random.default_rng(0)
        h = rng.standard_normal(a.config.d).astype(np.float32) * .2
        cos, rel = [], []
        for l in range(a.config.L):
            for e in range(a.config.E):
                ea, eb = a.store._resident[(l, e)], b.store._resident[(l, e)]
                za = _gelu(h @ ea["W1"] + ea["b1"])
                zb = _gelu(h @ eb["W1"] + eb["b1"])
                ya = za @ ea["W2"] + ea["b2"]
                yb = zb @ eb["W2"] + eb["b2"]
                cos.append(float(ya @ yb / max(
                    np.linalg.norm(ya) * np.linalg.norm(yb), 1e-12)))
                rel.append(float(np.linalg.norm(ya - yb) /
                                 max(np.linalg.norm(ya), 1e-12)))
        # 2) 首 token logits 余弦
        g_a = a.generate("ROMEO: ", max_new_tokens=1)
        g_b = b.generate("ROMEO: ", max_new_tokens=1)
        first_same = g_a.tokens == g_b.tokens
        greedy_a = a.generate("ROMEO: ", max_new_tokens=tokens).tokens
        greedy_b = b.generate("ROMEO: ", max_new_tokens=tokens).tokens
        greedy_div = next((i for i, (x, y) in
                           enumerate(zip(greedy_a, greedy_b))
                           if x != y), None)

        # 3) 多 seed 自回归：逐 token 一致率 / 分岔点 / 是否回轨
        rows = []
        for s in range(seeds):
            ta = a.generate("ROMEO: ", max_new_tokens=tokens,
                            temperature=0.8, seed=s).tokens
            tb = b.generate("ROMEO: ", max_new_tokens=tokens,
                            temperature=0.8, seed=s).tokens
            match = [x == y for x, y in zip(ta, tb)]
            div = next((i for i, m in enumerate(match) if not m), None)
            prefix = sum(match[:div]) if div is not None else len(match)
            rows.append({"seed": s,
                         "agreement": round(sum(match) / len(match), 4),
                         "prefix_agree": prefix,
                         "diverge_at": div,
                         "rejoin": bool(div is not None
                                       and any(match[div + 1:]))})
        ag = [r["agreement"] for r in rows]
        divs = [r["diverge_at"] for r in rows if r["diverge_at"] is not None]
        rep = {
            "fp32_dir": fp32_dir, "quant_dir": quant_dir,
            "dtype": b.store.quant_dtype, "axis": b.store.quant_axis,
            "expert_output_cos": {"mean": round(float(np.mean(cos)), 5),
                                 "min": round(float(np.min(cos)), 5)},
            "expert_output_rel_err": {
                "mean": round(float(np.mean(rel)), 5),
                "max": round(float(np.max(rel)), 5)},
            "first_token_same": first_same,
            "greedy_diverge_at": greedy_div,
            "greedy_agreement": round(sum(
                x == y for x, y in zip(greedy_a, greedy_b))
                / len(greedy_a), 4),
            "seeds": seeds, "tokens": tokens,
            "agreement": {"mean": round(float(np.mean(ag)), 4),
                          "min": round(float(np.min(ag)), 4),
                          "max": round(float(np.max(ag)), 4)},
            "diverged_seeds": len(divs),
            "first_diverge": {"min": min(divs) if divs else None,
                              "median": float(np.median(divs)) if divs
                              else None,
                              "max": max(divs) if divs else None},
            "rejoin_seeds": sum(r["rejoin"] for r in rows),
            "rows": rows,
            "note": "量化有损；一致率会随分岔后偶然重合而虚高，"
                    "分岔点分布比平均一致率更可信",
        }
        if not quiet:
            print(f"质量报告 {rep['dtype']}/{rep['axis']}  "
                  f"seeds={seeds} tokens={tokens}")
            print(f"  单专家输出 cos={rep['expert_output_cos']['mean']} "
                  f"rel_err={rep['expert_output_rel_err']['mean']}")
            print(f"  首 token 相同: {first_same}, "
                  f"greedy 首次分岔: {greedy_div}")
            print(f"  逐 token 一致率 mean={rep['agreement']['mean']} "
                  f"[{rep['agreement']['min']}, {rep['agreement']['max']}]")
            print(f"  分岔 {len(divs)}/{seeds} seeds, "
                  f"首次分岔 {rep['first_diverge']}, "
                  f"回轨 {rep['rejoin_seeds']} seeds")
        return rep
    finally:
        if a is not None:
            a.close()
        if b is not None:
            b.close()
