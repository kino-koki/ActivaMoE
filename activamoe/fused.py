"""第八轮：**融合格式（真实 HF 契约）**下的按需加载链路闭环。

第七轮与真实 transformers 建模源码核对后发现：专家权重是 3D 融合张量
``gate_up_proj (E,2*ff,d)`` / ``down_proj (E,d,ff)``，旧约定 0 命中，
且激活专家要从两个不相邻张量各切一片。但那一轮**只做了偏移表解析**，
没有把 ``parse_fused_offsets()`` 接进 ``pread → 切片 → SwiGLU`` 的实际
路径。本模块把这段补实，并顺带查清两个真实语义：

1. ``F.linear(x, W)`` 里 W 是 **(out, in)**，不是第六轮假设的 (in, out)；
   ``gate_up_proj[e]`` 是 ``(2*ff, d)``，``.chunk(2, dim=-1)`` 切的是
   **输出维**（前 ff = gate、后 ff = up），不是两个独立矩阵；
2. 真实 norm 是 **RMSNorm**（``x*rsqrt(var+eps)*weight``），不是第六轮
   用的 LayerNorm（减均值）。

链路（全部合成、纯 CPU）：

    合成 HF 风格 safetensors（BF16，真实命名/真实 shape）
    → parse_fused_offsets() → 每专家 2 次 pread
    → BF16 反解 → gu/dn 切片 → fused SwiGLU → router top-k
    → RMSNorm 残差 → greedy 出 token

同时做三个**新实验**：

- 与「整张量常驻」的 fp32 参考逐 bit 对拍（同 BF16 口径，隔离量化损失，
  只验证 I/O 与切片没写错）；
- 激活记账契约：漏读 0 / 意外读 0 / 未激活专家字节区间零触碰；
- **缓存粒度**：成对缓存 vs 独立缓存（同样总字节预算），以及
  HF 双张量布局 vs 第六轮自定义「单连续 slot」布局的 pread / 字节对照。

**边界**：权重是固定 seed 的受控随机值写成 BF16，**不是任何真实
checkpoint**；真实权重下载仍被沙盒 403 拒绝。无 attention / KV cache /
tokenizer / 真实 RoPE，只跑 MoE block + RMSNorm + 线性 head；与默认
``runtime._step`` 完全隔离；**无 GPU 实测**；``weights_directly_usable``
仍是 False。
"""
from __future__ import annotations

import json
import math
import os
import struct
from collections import OrderedDict

import numpy as np

from .kernels import f32_to_bf16, bf16_to_f32
from .naming import parse_fused_offsets
from .policies import VictimSelector

FORMAT = "activamoe-fused-hf-bridge/v1"
LAYOUTS = ("hf_fused", "contiguous_custom")


# ---------------------------------------------------------------- 真实语义
def rmsnorm(x, g, eps=1e-6):
    """Qwen3MoeRMSNorm（源码 L295-300）：不减均值、rsqrt(var+eps)。"""
    x = np.asarray(x, np.float32)
    return (x * np.float32(1.0 / np.sqrt(
        np.float32(np.mean(x * x)) + eps)) * g).astype(np.float32)


def softmax_topk(sr, k):
    """真实 router（L262-266）：先对**全部 E 个** logits softmax，
    再 topk，再对 top-k 权重归一化。"""
    sr = np.asarray(sr, np.float32)
    e = np.exp((sr - sr.max()).astype(np.float32)).astype(np.float32)
    p = e / e.sum()
    top = np.argsort(-p)[:k]
    w = p[top] / p[top].sum()
    return top.astype(np.int64), w.astype(np.float32)


def fused_swiglu_ffn(h, gu, dn, ff):
    """真实融合语义：``dn @ ( SiLU( (gu@h)[:ff] ) ⊙ (gu@h)[ff:] )``。

    gu: (2*ff, d) —— gate/up 沿**输出维**拼接
    dn: (d, ff)   —— down，同样是 (out, in)
    """
    h = np.asarray(h, np.float32)
    z = np.asarray(gu, np.float32) @ h            # (2*ff,)
    g, u = z[:ff], z[ff:]
    act = (g / (np.float32(1.0)
                + np.exp(-g.astype(np.float32)).astype(np.float32))) * u
    return (np.asarray(dn, np.float32) @ act).astype(np.float32)


def fused_swiglu_reference(h, gu, dn, ff):
    """独立逐元素参考（不借助 matmul 批量捷径）。"""
    h = np.asarray(h, np.float32)
    gu = np.asarray(gu, np.float32)
    dn = np.asarray(dn, np.float32)
    d = h.size
    z = np.array([sum(float(h[i]) * float(gu[j, i])
                      for i in range(d)) for j in range(2 * ff)],
                 np.float32)
    act = np.array([
        np.float32(z[j] / (1.0 + math.exp(-float(z[j])))) * z[ff + j]
        for j in range(ff)], np.float32)
    return np.array([sum(float(act[j]) * float(dn[k, j])
                         for j in range(ff)) for k in range(d)],
                    np.float32)


def fused_vs_split_consistency(seed=5, d=16, ff=32) -> dict:
    """把真实融合语义与第六轮分立语义做交叉对拍。

    映射：``gu = concat([gate.T, up.T])``、``dn = down.T``。
    两者应逐元素一致（<=1e-6），证明「转置 + 输出维拼接」写对了。
    """
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(d) * .5).astype(np.float32)
    gate = (rng.standard_normal((d, ff)) * .3).astype(np.float32)
    up = (rng.standard_normal((d, ff)) * .3).astype(np.float32)
    down = (rng.standard_normal((ff, d)) * .3).astype(np.float32)
    # 分立（第六轮 kernels.swiglu_ffn 的等价手写）
    g = x @ gate; u = x @ up
    act = (g / (np.float32(1.0)
                + np.exp(-g.astype(np.float32)).astype(np.float32))) * u
    split = act @ down
    # 融合（真实 HF）
    gu = np.concatenate([gate.T, up.T], axis=0)
    dn = down.T
    fused = fused_swiglu_ffn(x, gu, dn, ff)
    ref = fused_swiglu_reference(x, gu, dn, ff)
    return {
        "fused_vs_split_max_abs_err": float(
            np.max(np.abs(fused - split))),
        "fused_vs_independent_ref_max_abs_err": float(
            np.max(np.abs(fused - ref))),
        "semantics_ok": bool(
            np.max(np.abs(fused - split)) < 1e-6
            and np.max(np.abs(fused - ref)) < 1e-6),
        "mapping": "gu = concat([gate.T, up.T], axis=0); dn = down.T",
        "finding": (
            "真实权重是 (out,in) 且 gate/up 沿输出维拼接；第六轮分立格式"
            "是 (in,out) 两个独立矩阵。二者差一次转置和一次拼接，"
            "本对拍证明融合实现写对了。"),
    }


# ---------------------------------------------------------------- 合成权重
def _bf16_bytes(a):
    return f32_to_bf16(np.asarray(a, np.float32)).tobytes()


def build_fused_checkpoint(path, *, moe_layers=(0, 2, 4), E=8, k=2,
                           d=16, ff=32, vocab=32, layout="hf_fused",
                           seed=31) -> dict:
    """写一份**HF 命名/HF shape/BF16** 的合成 safetensors。

    ``layout="hf_fused"``：真实契约，两个 3D 大张量分离存放；
    ``layout="contiguous_custom"``：第六轮自定义，每个专家一个连续
    slot（gu 片 + dn 片紧邻），用于 pread 次数对照 —— **不是 HF 契约**。
    """
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def rnd(shape, s=.3):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def bf(shape, s=.3):
        # 参考值 = 落盘 BF16 值反解，保证与磁盘字节**同口径**
        return bf16_to_f32(f32_to_bf16(rnd(shape, s)))

    ref = {"config": dict(moe_layers=list(moe_layers), E=E, k=k, d=d,
                          ff=ff, vocab=vocab, layout=layout, seed=seed)}
    tensors, blobs, off, slots = {}, [], 0, []

    def put(name, arr_bf16_f32, shape):
        nonlocal off
        raw = _bf16_bytes(arr_bf16_f32)
        tensors[name] = {"dtype": "BF16", "shape": list(shape),
                         "data_offsets": [off, off + len(raw)]}
        blobs.append(raw); off += len(raw)

    for l in moe_layers:
        gu = bf((E, 2 * ff, d))       # (E, 2ff, d)  (out, in)
        dn = bf((E, d, ff))           # (E, d, ff)
        ref[f"L{l}.gu"] = gu
        ref[f"L{l}.dn"] = dn
        if layout == "hf_fused":
            put(f"model.layers.{l}.mlp.experts.gate_up_proj", gu,
                (E, 2 * ff, d))
            put(f"model.layers.{l}.mlp.experts.down_proj", dn,
                (E, d, ff))
        else:
            for e in range(E):
                start = off
                # 自定义：把第 e 个专家的两片紧邻写，构成单连续 slot
                put(f"model.layers.{l}.mlp.experts.{e}.gate_up_proj",
                    gu[e], (2 * ff, d))
                put(f"model.layers.{l}.mlp.experts.{e}.down_proj",
                    dn[e], (d, ff))
                slots.append({"layer": l, "expert": e,
                              "start": start, "end": off})
        router = bf((E, d))            # 与落盘 BF16 字节同口径
        put(f"model.layers.{l}.mlp.gate.weight", router, (E, d))
        ref[f"L{l}.router"] = router
        ref[f"L{l}.ln.g"] = np.ones(d, np.float32)
        put(f"model.layers.{l}.input_layernorm.weight",
            np.ones(d, np.float32), (d,))

    ref["embed"] = bf((vocab, d))
    ref["head"] = bf((d, vocab))
    dense_start = off                 # dense 区起点（embed/head 之前）
    put("model.embed_tokens.weight", ref["embed"], (vocab, d))
    put("model.lm_head.weight", ref["head"], (d, vocab))

    meta = {
        "format": FORMAT, "synthetic": True,
        "not_a_real_checkpoint": True,
        "gpu_tested": False, "real_large_model_loaded": False,
        "config": ref["config"], "slots": slots,
        "dense_start": dense_start, "layout": layout,
    }
    head = json.dumps({"__metadata__": meta, **tensors},
                      separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for b in blobs:
            f.write(b)
    return {"path": path, "ref": ref, "header_bytes": len(head),
            "data_bytes": off, "n_slots": len(slots),
            "n_tensors": len(tensors), "layout": layout,
            "synthetic": True, "weights_downloaded": False}


def read_fused_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return {"data_start": 8 + n, "metadata": h["__metadata__"],
            "tensors": {k: v for k, v in h.items()
                        if k != "__metadata__"}}


def _decode(raw):
    return bf16_to_f32(np.frombuffer(raw, dtype="<u2")).astype(
        np.float32).copy()


# ---------------------------------------------------------------- Runner
class FusedMoERunner:
    """按融合偏移表只 pread 激活专家；支持成对 / 独立两种缓存。"""

    def __init__(self, path, ref, *, cache_mode="pair",
                 budget_bytes=0, cache_policy="lru"):
        self.path, self.ref = path, ref
        self.h = read_fused_header(path)
        self.cfg = self.h["metadata"]["config"]
        self.layout = self.h["metadata"]["layout"]
        self.E, self.ff, self.d = self.cfg["E"], self.cfg["ff"], self.cfg["d"]
        self.moe_layers = self.cfg["moe_layers"]
        self.fd = os.open(path, os.O_RDONLY)
        self.cache_mode = cache_mode
        self.budget = budget_bytes
        self.sel = VictimSelector(cache_policy,
                                  n_layers=len(self.moe_layers))
        self.pair = OrderedDict()      # (l,e) -> (gu, dn)
        self.gu_c, self.dn_c = OrderedDict(), OrderedDict()
        self.bytes_pair = self.bytes_gu = self.bytes_dn = 0
        self._gu_len = 2 * self.ff * self.d * 2
        self._dn_len = self.d * self.ff * 2
        self._slot_len = self._gu_len + self._dn_len

        if self.layout == "hf_fused":
            self.table = parse_fused_offsets(path)
            self.entries = self.table["entries"]
        else:
            self.entries = {}
            for s in self.h["metadata"]["slots"]:
                a = s["start"] + self.h["data_start"]
                self.entries[f"L{s['layer']}.E{s['expert']}"] = {
                    "layer": s["layer"], "expert": s["expert"],
                    "contiguous": [a, s["end"] + self.h["data_start"]],
                    "bytes": s["end"] - s["start"], "n_reads": 1}

        self.stats = {"pread_calls": 0, "pread_bytes": 0,
                      "cache_hits": 0, "cache_evictions": 0,
                      "gu_hits": 0, "dn_hits": 0,
                      "half_paired": 0, "read_slots": set(),
                      "read_ranges": []}
        self._dense = self._read_dense()

    def _read_dense(self):
        """只解码 dense 名字（router / RMSNorm / embed / head）。

        **专家融合张量不进这个字典** —— 它们只能经 provider 的 pread
        进来，否则「只加载激活参数」的驻留语义就被参考实现污染了。
        """
        import re
        dense_pat = re.compile(
            r"^(model\.embed_tokens\.weight|model\.lm_head\.weight|"
            r"model\.layers\.\d+\.input_layernorm\.weight|"
            r"model\.layers\.\d+\.mlp\.gate\.weight)$")
        with open(self.path, "rb") as f:
            f.seek(self.h["data_start"])
            raw = f.read()
        out = {}
        for name, rec in self.h["tensors"].items():
            if not dense_pat.match(name):
                continue
            a, b = rec["data_offsets"]
            out[name] = _decode(raw[a:b]).reshape(rec["shape"])
        return out

    def _entry_ranges(self, l, e):
        en = self.entries[f"L{l}.E{e}"]
        if self.layout == "hf_fused":
            return (en["gate_up"], en["down"])
        a, b = en["contiguous"]
        return ([a, a + self._gu_len], [a + self._gu_len, b])

    def _pread(self, a, b):
        raw = os.pread(self.fd, b - a, a)
        if len(raw) != b - a:
            raise IOError("pread 不完整")
        self.stats["pread_calls"] += 1
        self.stats["pread_bytes"] += b - a
        self.stats["read_ranges"].append((a, b))
        return _decode(raw)

    def _evict(self, cache, key_len_getter):
        v = self.sel.victim(cache.keys())
        if v is None or v not in cache:
            # 两个子缓存共用 selector 时，victim 可能属于另一个缓存
            return
        del cache[v]
        self.sel.forget(v)
        self.stats["cache_evictions"] += 1
        return key_len_getter()

    def provider(self, l, e):
        key = (l, e)
        self.stats["read_slots"].add(key)
        gu_r, dn_r = self._entry_ranges(l, e)

        if self.cache_mode == "pair" and self.budget > 0:
            if key in self.pair:
                self.stats["cache_hits"] += 1
                self.sel.observe(key, True)
                return self.pair[key]
            need = self._slot_len
            while self.bytes_pair + need > self.budget and self.pair:
                self._evict(self.pair, lambda: self._slot_len)
                self.bytes_pair -= self._slot_len
            gu = self._pread(*gu_r).reshape(2 * self.ff, self.d)
            dn = self._pread(*dn_r).reshape(self.d, self.ff)
            if need <= self.budget:
                self.pair[key] = (gu, dn)
                self.bytes_pair += need
                self.sel.register(key)
            self.sel.observe(key, False)
            return gu, dn

        if self.cache_mode == "independent" and self.budget > 0:
            # 同样总预算，两子缓存各分一半
            half = self.budget // 2
            hit_gu, hit_dn = key in self.gu_c, key in self.dn_c
            self.stats["gu_hits"] += int(hit_gu)
            self.stats["dn_hits"] += int(hit_dn)
            if hit_gu != hit_dn:
                self.stats["half_paired"] += 1
            if hit_gu:
                gu = self.gu_c[key]
            else:
                while self.bytes_gu + self._gu_len > half and self.gu_c:
                    self._evict(self.gu_c, lambda: self._gu_len)
                    self.bytes_gu -= self._gu_len
                gu = self._pread(*gu_r).reshape(2 * self.ff, self.d)
                if self._gu_len <= half:
                    self.gu_c[key] = gu; self.bytes_gu += self._gu_len
            if hit_dn:
                dn = self.dn_c[key]
            else:
                while self.bytes_dn + self._dn_len > half and self.dn_c:
                    self._evict(self.dn_c, lambda: self._dn_len)
                    self.bytes_dn -= self._dn_len
                dn = self._pread(*dn_r).reshape(self.d, self.ff)
                if self._dn_len <= half:
                    self.dn_c[key] = dn; self.bytes_dn += self._dn_len
            if hit_gu and hit_dn:
                self.stats["cache_hits"] += 1
            self.sel.observe(key, hit_gu and hit_dn)
            return gu, dn

        # 无缓存：HF 双张量 2 次；自定义连续 1 次
        if self.layout == "contiguous_custom":
            a, b = self.entries[f"L{l}.E{e}"]["contiguous"]
            raw = os.pread(self.fd, b - a, a)
            self.stats["pread_calls"] += 1
            self.stats["pread_bytes"] += b - a
            self.stats["read_ranges"].append((a, b))
            dq = _decode(raw)
            return (dq[:2 * self.ff * self.d].reshape(2 * self.ff, self.d),
                    dq[2 * self.ff * self.d:].reshape(self.d, self.ff))
        gu = self._pread(*gu_r).reshape(2 * self.ff, self.d)
        dn = self._pread(*dn_r).reshape(self.d, self.ff)
        return gu, dn

    def _step(self, x):
        c = self.cfg
        k, d = c["k"], c["d"]
        acts = []
        for l in c["moe_layers"]:
            h = rmsnorm(x, self._dense[
                f"model.layers.{l}.input_layernorm.weight"])
            # 真实 router: F.linear(h, weight) = h @ weight.T
            sr = h @ self._dense[
                f"model.layers.{l}.mlp.gate.weight"].T
            top, w = softmax_topk(sr, k)
            y = np.zeros(d, np.float32)
            picks = [(l, int(e)) for e in top]
            acts.append(picks)
            for i, (ll, e) in enumerate(picks):
                gu, dn = self.provider(ll, e)
                y += np.float32(w[i]) * fused_swiglu_ffn(
                    h, gu, dn, self.ff)
            x = (x + y).astype(np.float32)
        # head 存成 (d, vocab)：h(d,) @ head(d,vocab) -> (vocab,)
        logits = rmsnorm(x, np.ones(d, np.float32)) @ self._dense[
            "model.lm_head.weight"]
        return logits, acts

    def generate(self, start_id=0, n=4):
        emb = self._dense["model.embed_tokens.weight"]
        x = emb[start_id].copy()
        toks, acts = [], []
        for _ in range(n):
            lg, a = self._step(x)
            t = int(np.argmax(lg))
            toks.append(t); acts.append(a)
            x = emb[t].copy()
        return toks, acts

    def close(self):
        os.close(self.fd)


def exact_fused_forward(ref, start_id=0, n=4):
    """内存参考：直接用完整 3D 张量切片，不经磁盘 / 缓存 / 偏移表。"""
    c = ref["config"]
    d, ff, k = c["d"], c["ff"], c["k"]
    emb, head_w = ref["embed"], ref["head"]
    x = emb[start_id].copy()
    toks, acts = [], []
    for _ in range(n):
        step = []
        for l in c["moe_layers"]:
            h = rmsnorm(x, ref[f"L{l}.ln.g"])
            sr = h @ ref[f"L{l}.router"].T
            top, w = softmax_topk(sr, k)
            y = np.zeros(d, np.float32)
            step.append([(l, int(e)) for e in top])
            for i, e in enumerate(top):
                e = int(e)
                y += np.float32(w[i]) * fused_swiglu_ffn(
                    h, ref[f"L{l}.gu"][e], ref[f"L{l}.dn"][e], ff)
            x = (x + y).astype(np.float32)
        lg = rmsnorm(x, np.ones(d, np.float32)) @ head_w
        t = int(np.argmax(lg))
        toks.append(t); acts.append(step)
        x = emb[t].copy()
    return toks, acts


# ---------------------------------------------------------------- 缓存粒度
def cache_granularity_probe(out_dir, budgets=(6144, 12288, 18432,
                                              24576, 49152)) -> dict:
    """预算扫描：成对缓存 vs 独立缓存（同样总字节预算）。

    单步激活数 = len(moe_layers) * k = 3*2 = 6 个专家，
    单步字节 = 6 * (2*ff*d + d*ff) * 2 = 18432 B。
    预算低于它时成对缓存会被单步流量全部挤掉 —— 这是要量的重点。
    """
    path = os.path.join(out_dir, "fused_hf.safetensors")
    meta = build_fused_checkpoint(path, moe_layers=(0, 2, 4), E=8,
                                  k=2, d=16, ff=32, vocab=32,
                                  layout="hf_fused", seed=31)
    exact, exact_acts = exact_fused_forward(meta["ref"], 0, 6)
    step_experts = len(meta["ref"]["config"]["moe_layers"]) * \
        meta["ref"]["config"]["k"]
    per_expert = 3 * 32 * 16 * 2
    rows, curve = [], []
    for B in budgets:
        line = {"budget_bytes": B,
                "budget_experts_pair": B // per_expert,
                "budget_gu_independent": (B // 2) // (2 * 32 * 16 * 2),
                "budget_dn_independent": (B // 2) // (32 * 16 * 2)}
        for mode in ("none", "pair", "independent"):
            r = FusedMoERunner(path, meta["ref"], cache_mode=mode,
                               budget_bytes=(0 if mode == "none" else B))
            try:
                toks, acts = r.generate(0, 6)
                want = {le for st in acts for lp in st for le in lp}
                inactive = [(l, e)
                            for l in meta["ref"]["config"]["moe_layers"]
                            for e in range(8) if (l, e) not in want]
                overlap = 0
                for (l, e) in inactive:
                    a1, b1 = r._entry_ranges(l, e)[0]
                    a2, b2 = r._entry_ranges(l, e)[1]
                    for (x, y) in r.stats["read_ranges"]:
                        if (x < b1 and y > a1) or (x < b2 and y > a2):
                            overlap += 1
                row = {
                    "budget_bytes": B, "cache_mode": mode,
                    "tokens": toks,
                    "token_identical_vs_memory": toks == exact,
                    "first_step_activation_identical":
                        acts[0] == exact_acts[0],
                    "pread_calls": r.stats["pread_calls"],
                    "pread_bytes": r.stats["pread_bytes"],
                    "cache_hits": r.stats["cache_hits"],
                    "gu_hits": r.stats["gu_hits"],
                    "dn_hits": r.stats["dn_hits"],
                    "cache_evictions": r.stats["cache_evictions"],
                    "half_paired": r.stats["half_paired"],
                    "missing_reads": len(want - r.stats["read_slots"]),
                    "unexpected_reads":
                        len(r.stats["read_slots"] - want),
                    "inactive_byte_overlap": overlap,
                    "pread_per_expert": 2,
                }
                rows.append(row)
                line[mode] = {"pread": row["pread_calls"],
                              "bytes": row["pread_bytes"],
                              "full_hits": row["cache_hits"],
                              "half_paired": row["half_paired"]}
            finally:
                r.close()
        line["pair_minus_none_pread"] = (line["pair"]["pread"]
                                         - line["none"]["pread"])
        line["independent_minus_pair_pread"] = (
            line["independent"]["pread"] - line["pair"]["pread"])
        curve.append(line)

    tight = [c for c in curve
             if c["budget_bytes"] < step_experts * per_expert]
    roomy = [c for c in curve
             if c["budget_bytes"] >= step_experts * per_expert]
    return {
        "rows": rows, "curve": curve,
        "step_experts": step_experts,
        "step_bytes": step_experts * per_expert,
        "per_expert_bytes": per_expert,
        "n_budgets": len(budgets),
        "pair_effect_threshold_bytes": step_experts * per_expert,
        "finding": (
            "**预期被数据推翻**：原以为『两片访问同步 → 必须成对缓存、"
            "独立缓存一定更差』，实际是分预算的。预算 < 单步激活字节"
            f"（{step_experts * per_expert} B）时，成对缓存被单步流量"
            "全部挤掉，命中 0、纯做无用淘汰；而独立缓存里 down 片只有"
            "gate_up 片一半大，同样的半预算能装更多专家，反而省下 pread"
            "（但产生 half_paired 半配对）。预算够大时成对缓存才起效。"
            "所以缓存粒度不是『必须成对』，而是与预算/片大小相关的"
            "权衡；半配对是独立缓存的固有代价。"),
        "tight_budget_independent_better_count": sum(
            1 for c in tight
            if c["independent_minus_pair_pread"] < 0),
        "roomy_budget_pair_better_count": sum(
            1 for c in roomy
            if c["independent_minus_pair_pread"] > 0),
        "all_token_identical": all(x["token_identical_vs_memory"]
                                   for x in rows),
        "all_ledger_clean": all(
            x["missing_reads"] == 0 and x["unexpected_reads"] == 0
            and x["inactive_byte_overlap"] == 0 for x in rows),
        "gpu_tested": False, "real_checkpoint_loaded": False,
        "category": "(c) 合成 BF16 权重上的离线 I/O 账",
    }


def layout_probe(out_dir) -> dict:
    """HF 双张量布局 vs 第六轮自定义单连续 slot：字节相同、pread 不同。"""
    rows = []
    for layout in LAYOUTS:
        p = os.path.join(out_dir, f"fused_{layout}.safetensors")
        meta = build_fused_checkpoint(p, moe_layers=(0, 2, 4), E=8,
                                      k=2, d=16, ff=32, vocab=32,
                                      layout=layout, seed=31)
        exact, _ = exact_fused_forward(meta["ref"], 0, 4)
        r = FusedMoERunner(p, meta["ref"], cache_mode="none")
        try:
            toks, _ = r.generate(0, 4)
            rows.append({
                "layout": layout,
                "is_real_hf_contract": layout == "hf_fused",
                "tokens": toks,
                "token_identical_vs_memory": toks == exact,
                "pread_calls": r.stats["pread_calls"],
                "pread_bytes": r.stats["pread_bytes"],
                "pread_per_expert": 2 if layout == "hf_fused" else 1,
                "bytes_per_expert": 3 * 32 * 16 * 2,
            })
        finally:
            r.close()
    hf, cu = rows
    return {
        "rows": rows,
        "bytes_equal": hf["pread_bytes"] == cu["pread_bytes"],
        "pread_ratio": hf["pread_calls"] / max(cu["pread_calls"], 1),
        "finding": (
            "总字节完全相同（省的是驻留不是字节），但真实 HF 融合布局"
            "每专家 2 次 pread、第六轮自定义连续 slot 只要 1 次。"
            "「单连续 slot」是自定义格式的便利，接入真实权重必须按"
            "双张量切片重设 provider 与缓存粒度。"),
        "gpu_tested": False, "real_checkpoint_loaded": False,
        "category": "(c) 合成权重上的布局对照",
    }
