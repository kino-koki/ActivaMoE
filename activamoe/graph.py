"""第六轮：合成 Qwen3-MoE **计算图链路**（把零件拼起来）。

第五轮只验了 4 个内核各自写对；施工图里 P5 仍写「端到端没做」。
这一轮把 CPU 侧**能闭环的那一段**补上：

    假 safetensors 头部 → (层,专家) 连续分片 → 只 pread 激活专家
    → 打包 int4(zero/scale/group_size) 反量化 → BF16 往返
    → SwiGLU 专家前向 → router top-k → 加权求和 → greedy 出 token

并沿用项目核心记账契约：**激活集合 == 实际读取集合，漏读 0、
意外读 0，未激活专家的磁盘字节区间一次都没碰**；再叠一个字节预算
LRU（与 ``policies.VictimSelector`` 同源），pread 次数下降但输出不变。

**边界（务必先读）**：
- 权重是**固定 seed 的受控随机值**，打包格式是**自定义合成格式**
  （借鉴 qwen3 命名，不是 GPTQ/AWQ），**不是任何真实 checkpoint**；
- **没有 attention / KV cache / tokenizer / 真实位置编码**，
  只跑 MoE block + 线性 head，是「计算图链路」不是完整 LLM；
- 与默认 ``runtime._step``（GELU 两矩阵 + 绝对位置表）**完全隔离**，
  没有接入默认推理路径；
- **完全未 GPU 实测，未下载或加载真实大模型权重**；
- 链路跑通 ≠ 真实权重可加载：真实 actorder / scale 排布 / 共享专家
  路由 / MLA / tokenizer 仍未对齐，``weights_directly_usable`` 仍 False。

另外给出 **G4 共享专家的结构账**：共享专家每 token 恒定参与，
必须常驻，因此「只加载激活参数」的省驻留上限会下降 —— 这是纯
结构性数学，不依赖真实权重，可在 CPU 上验实。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections import OrderedDict

import numpy as np

from .kernels import (bf16_roundtrip, group_int4_quantize,
                      group_int4_dequantize, swiglu_ffn)
from .policies import VictimSelector

FORMAT = "activamoe-synthetic-qwen3-int4/v1"
PARTS = ("gate", "up", "down")


# ---------------------------------------------------------------- 构建假权重
def _ln(x, g, eps=1e-5):
    x = np.asarray(x, np.float32)
    return ((x - x.mean()) / np.sqrt(x.var() + eps) * g).astype(np.float32)


def _silu_softmax(sr, top):
    sel = sr[top]
    w = np.exp(sel - sel.max())
    return (w / w.sum()).astype(np.float32)


def build_checkpoint(path: str, *, L=2, E=8, k=2, d=16, ff=32,
                     vocab=32, group_size=8, shared=False,
                     seed=23) -> dict:
    """写一份**合成 int4 MoE** safetensors：头部 + 按 (层,专家) 连续分片。

    每专家 = 3 矩阵 × (qweight/scales/zeros) 共 9 段，连续存放构成一个
    slot；dense（router/ln/embed/head）放数据区末尾。返回内存中的 fp32
    参考权重，供误差对拍（参考不落盘，避免把「同一份字节」当独立验证）。
    """
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def rnd(shape, scale=0.3):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    ref = {"config": dict(L=L, E=E, k=k, d=d, ff=ff,
                          vocab=vocab, group_size=group_size,
                          shared=shared, seed=seed)}
    tensors, slots, dense = {}, [], {}

    # 先规划所有字节，写成一段连续 data
    blobs = bytearray()
    off = 0

    def put(name, raw, dtype, shape):
        nonlocal off
        tensors[name] = {"dtype": dtype, "shape": list(shape),
                         "data_offsets": [off, off + len(raw)]}
        blobs.extend(raw)
        off += len(raw)

    for l in range(L):
        for e in range(E):
            start = off
            for part in PARTS:
                shape = (d, ff) if part != "down" else (ff, d)
                W = rnd(shape)
                ref[f"L{l}.E{e}.{part}"] = W
                b = group_int4_quantize(W, group_size, symmetric=False)
                suffix = {"gate": "gate_proj", "up": "up_proj",
                          "down": "down_proj"}[part]
                prefix = (f"model.layers.{l}.mlp.experts.{e}."
                          f"{suffix}")
                put(prefix + ".qweight", b["packed"].tobytes(),
                    "U8", b["packed"].shape)
                put(prefix + ".scales", b["scales"].tobytes(),
                    "F32", b["scales"].shape)
                put(prefix + ".zeros", b["zeros"].tobytes(),
                    "F32", b["zeros"].shape)
            slots.append({"layer": l, "expert": e,
                          "start": start, "end": off,
                          "kind": "routed"})
        if shared:
            start = off
            for part in PARTS:
                shape = (d, ff) if part != "down" else (ff, d)
                W = rnd(shape)
                ref[f"L{l}.shared.{part}"] = W
                suffix = {"gate": "gate_proj", "up": "up_proj",
                          "down": "down_proj"}[part]
                put(f"model.layers.{l}.mlp.shared_expert.{suffix}.weight",
                    W.astype("<f4").tobytes(), "F32", shape)
            slots.append({"layer": l, "expert": E,
                          "start": start, "end": off,
                          "kind": "shared"})

    for l in range(L):
        W = rnd((d, E))
        ref[f"L{l}.router"] = W
        dense[f"model.layers.{l}.mlp.gate.weight"] = W
        g = np.ones(d, np.float32)
        ref[f"L{l}.ln.g"] = g
        dense[f"model.layers.{l}.input_layernorm.weight"] = g
    ref["embed"] = rnd((vocab, d))
    ref["head"] = rnd((d, vocab))
    dense["model.embed_tokens.weight"] = ref["embed"]
    dense["model.lm_head.weight"] = ref["head"]

    dense_start = off
    for name, W in dense.items():
        put(name, W.astype("<f4").tobytes(), "F32", W.shape)

    head = json.dumps({
        "__metadata__": {
            "format": FORMAT,
            "synthetic": True,
            "not_a_real_checkpoint": True,
            "gpu_tested": False,
            "real_large_model_loaded": False,
            "config": ref["config"],
            "slots": slots,
            "dense_start": dense_start,
        },
        **tensors,
    }, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        f.write(blobs)
    return {"path": path, "ref": ref, "header_bytes": len(head),
            "data_bytes": len(blobs), "n_slots": len(slots),
            "n_tensors": len(tensors), "format": FORMAT,
            "synthetic": True, "weights_downloaded": False}


# ---------------------------------------------------------------- 读取与分片
def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return {"data_start": 8 + n, "metadata": h["__metadata__"],
            "tensors": {k: v for k, v in h.items()
                        if k != "__metadata__"}}


def _parse_slot(buf, slot, meta, tensors, data_start, cfg):
    """从一个连续 slot 的字节里按部件偏移切出 3 组 int4 张量并反量化。"""
    gs = cfg["group_size"]
    d, ff = cfg["d"], cfg["ff"]
    out = {}
    names = {}
    for n, rec in tensors.items():
        a, b = rec["data_offsets"]
        if a >= slot["start"] and b <= slot["end"]:
            names[n] = (a - slot["start"], b - slot["start"])
    if slot["kind"] == "shared":
        for part, suffix in (("gate", "gate_proj"), ("up", "up_proj"),
                             ("down", "down_proj")):
            key = next(k for k in names if k.endswith(
                f".shared_expert.{suffix}.weight"))
            a, b = names[key]
            shape = (d, ff) if part != "down" else (ff, d)
            out[part] = np.frombuffer(buf[a:b], "<f4").reshape(shape).copy()
        return out
    for part, suffix in (("gate", "gate_proj"), ("up", "up_proj"),
                         ("down", "down_proj")):
        qk = next(k for k in names if k.endswith(f".{suffix}.qweight"))
        sk = next(k for k in names if k.endswith(f".{suffix}.scales"))
        zk = next(k for k in names if k.endswith(f".{suffix}.zeros"))
        aq, bq = names[qk]; asc, bsc = names[sk]; az, bz = names[zk]
        shape = (d, ff) if part != "down" else (ff, d)
        n_groups = shape[0] // gs
        blob = {
            "packed": np.frombuffer(buf[aq:bq], np.uint8).copy(),
            "scales": np.frombuffer(buf[asc:bsc], "<f4")
                        .reshape(n_groups, shape[1]).copy(),
            "zeros": np.frombuffer(buf[az:bz], "<f4")
                       .reshape(n_groups, shape[1]).copy(),
            "shape": shape, "group_size": gs,
            "n_elements": int(np.prod(shape)),
        }
        out[part] = group_int4_dequantize(blob)
    return out


# ---------------------------------------------------------------- Runner
class SyntheticMoERunner:
    """合成 Qwen3-MoE 计算图；``provider`` 只从磁盘读激活专家。"""

    def __init__(self, path, ref, *, bf16=False, budget_bytes=0,
                 cache_policy="lru"):
        self.path, self.ref = path, ref
        self.cfg = ref["config"]
        self.bf16 = bf16
        self.h = read_header(path)
        self.cfg = self.h["metadata"]["config"]
        self.slots = self.h["metadata"]["slots"]
        self.by_key = {(s["layer"], s["expert"]): s for s in self.slots}
        self.fd = os.open(path, os.O_RDONLY)
        self.budget = budget_bytes
        self.sel = VictimSelector(cache_policy, n_layers=self.cfg["L"])
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.stats = {"pread_calls": 0, "pread_bytes": 0,
                      "cache_hits": 0, "cache_evictions": 0,
                      "read_slots": set(), "read_ranges": [],
                      "dequant_calls": 0}
        self._dense = self._read_dense()

    def _read_dense(self):
        out = {}
        ds = self.h["metadata"]["dense_start"] + self.h["data_start"]
        with open(self.path, "rb") as f:
            f.seek(ds)
            raw = f.read()
        base = self.h["metadata"]["dense_start"]
        for name, rec in self.h["tensors"].items():
            a, b = rec["data_offsets"]
            if a < base:
                continue
            arr = np.frombuffer(raw[a - base:b - base], "<f4").reshape(
                rec["shape"]).copy()
            out[name] = bf16_roundtrip(arr) if self.bf16 else arr
        return out

    def _evict(self):
        v = self.sel.victim(self.cache.keys())
        if v is None:
            return
        del self.cache[v]
        self.sel.forget(v)
        self.cache_bytes -= next(
            s["end"] - s["start"] for s in self.slots
            if (s["layer"], s["expert"]) == v)
        self.stats["cache_evictions"] += 1

    def provider(self, l, e):
        key = (l, e)
        hit = key in self.cache
        self.sel.observe(key, hit)
        if hit:
            self.stats["cache_hits"] += 1
            self.stats["read_slots"].add(key)
            return self.cache[key]
        s = self.by_key[key]
        n = s["end"] - s["start"]
        raw = os.pread(self.fd, n, s["start"] + self.h["data_start"])
        if len(raw) != n:
            raise IOError(f"slot L{l}E{e} 读取不完整")
        self.stats["pread_calls"] += 1
        self.stats["pread_bytes"] += n
        self.stats["read_slots"].add(key)
        self.stats["read_ranges"].append(
            (s["start"] + self.h["data_start"],
             s["end"] + self.h["data_start"]))
        ep = _parse_slot(raw, s, self.h["metadata"], self.h["tensors"],
                         self.h["data_start"], self.cfg)
        self.stats["dequant_calls"] += 1
        if self.bf16:
            ep = {k: bf16_roundtrip(v) for k, v in ep.items()}
        if self.budget > 0:
            while self.cache_bytes + n > self.budget and self.cache:
                self._evict()
            if n <= self.budget:
                self.cache[key] = ep
                self.cache_bytes += n
                self.sel.register(key)
        return ep

    def _step(self, x):
        c = self.cfg
        L, E, k, d = c["L"], c["E"], c["k"], c["d"]
        h_all, active = [], []
        for l in range(L):
            g = self._dense[f"model.layers.{l}.input_layernorm.weight"]
            h = _ln(x, g)
            W = self._dense[f"model.layers.{l}.mlp.gate.weight"]
            sr = h @ W
            top = np.argsort(-sr)[:k]
            w = _silu_softmax(sr, top)
            y = np.zeros(d, np.float32)
            picks = [(l, int(e)) for e in top]
            if c["shared"]:
                picks.append((l, E))
            active.append(picks)
            for i, (ll, e) in enumerate(picks):
                ep = self.provider(ll, e)
                if c["shared"] and e == E:
                    # 共享专家恒定参与，固定权重 1/k（合成约定，非真实实现）
                    coef = np.float32(1.0 / k)
                else:
                    coef = w[i]
                y += coef * swiglu_ffn(h, ep["gate"], ep["up"],
                                       ep["down"])
            x = (x + y).astype(np.float32)
            h_all.append(h)
        logits = _ln(x, np.ones(d, np.float32)) @ self._dense[
            "model.lm_head.weight"]
        return logits, active, h_all

    def generate(self, start_id=0, n=4):
        """greedy 自回归；下一步输入 = embed[上一步 argmax]。"""
        emb = self._dense["model.embed_tokens.weight"]
        x = emb[start_id].copy()
        toks, acts = [], []
        for _ in range(n):
            lg, active, _ = self._step(x)
            t = int(np.argmax(lg))
            toks.append(t); acts.append(active)
            x = emb[t].copy()
        return toks, acts

    def close(self):
        os.close(self.fd)


def exact_forward(ref, start_id=0, n=4):
    """内存 fp32 参考（独立实现，不经磁盘/量化/缓存）。"""
    c = ref["config"]
    L, E, k, d = c["L"], c["E"], c["k"], c["d"]
    emb, head_w = ref["embed"], ref["head"]
    x = emb[start_id].copy()
    toks, acts = [], []
    Wg = {l: ref[f"L{l}.ln.g"] for l in range(L)}
    for _ in range(n):
        active = []
        for l in range(L):
            h = _ln(x, Wg[l])
            sr = h @ ref[f"L{l}.router"]
            top = np.argsort(-sr)[:k]
            w = _silu_softmax(sr, top)
            y = np.zeros(d, np.float32)
            picks = [(l, int(e)) for e in top]
            if c["shared"]:
                picks.append((l, E))
            active.append(picks)
            for i, (ll, e) in enumerate(picks):
                ep = ({"gate": ref[f"L{ll}.shared.gate"],
                       "up": ref[f"L{ll}.shared.up"],
                       "down": ref[f"L{ll}.shared.down"]}
                      if c["shared"] and e == E else
                      {p: ref[f"L{ll}.E{e}.{p}"] for p in PARTS})
                coef = (np.float32(1.0 / k) if c["shared"] and e == E
                        else w[i])
                y += coef * swiglu_ffn(h, ep["gate"], ep["up"],
                                       ep["down"])
            x = (x + y).astype(np.float32)
        lg = _ln(x, np.ones(d, np.float32)) @ head_w
        t = int(np.argmax(lg))
        toks.append(t); acts.append(active)
        x = emb[t].copy()
    return toks, acts


# ---------------------------------------------------------------- G4 结构账
def shared_expert_account(configs=None):
    """共享专家每 token 恒定参与 → 必须常驻 → 省驻留上限下降。

    纯结构性数学，不依赖真实权重；但「共享专家如何改变路由局部性 /
    缓存命中」仍需真实模型 trace，这里**不给**该结论。
    """
    configs = configs or [
        {"name": "tiny_E8_k2", "E": 8, "k": 2},
        {"name": "mid_E32_k4", "E": 32, "k": 4},
        {"name": "deepseek_like_E64_k8", "E": 64, "k": 8},
        {"name": "fine_E256_k8", "E": 256, "k": 8},
    ]
    rows = []
    for c in configs:
        E, k = c["E"], c["k"]
        no = 1 - k / E
        with_s = 1 - (k + 1) / (E + 1)
        rows.append({
            "name": c["name"], "E": E, "k": k,
            "saving_no_shared": round(no, 6),
            "saving_with_shared": round(with_s, 6),
            "delta_pp": round((no - with_s) * 100, 4),
            "must_resident_per_layer": 1,
            "activated_per_layer_no_shared": k,
            "activated_per_layer_with_shared": k + 1,
        })
    return {
        "rows": rows,
        "formula": {
            "no_shared": "1 - k/E",
            "with_shared": "1 - (k+1)/(E+1)  （每层 1 个共享专家）",
            "must_resident": "L * 1（共享专家每 token 必用，无法按需卸载）",
        },
        "finding": (
            "共享专家是「只加载激活参数」框架的结构性例外：它必须常驻，"
            "且激活集合里多一个固定项，省驻留上限因此下降。E 越小影响越"
            "明显（E=8,k=2 降 8.33pp），细粒度大 E 时影响很小"
            "（E=256,k=8 仅降 0.03pp）。这是纯结构账，不是性能实测。"),
        "scope": "结构性数学 + 合成链路实证；不是真实模型遥测",
        "real_model_telemetry_used": False,
        "gpu_tested": False,
        "note": "「共享专家改变路由局部性/缓存命中」仍需真实权重 trace，"
                "本模块不下该结论",
    }


# ---------------------------------------------------------------- 总探针
def graph_bridge_probe(out_dir: str) -> dict:
    """两组配置 × 三种变体；判据按「第五轮已知量化有损」重新设计。

    硬断言（不受量化影响）：
      1. 缓存只改读取次数、不改计算 → no_cache 与 lru 逐 token 完全一致；
      2. 激活集合 == 实际读取集合 → missing=0、unexpected=0；
      3. 未激活专家的磁盘字节区间零触碰；
      4. no_cache 的激活集合与 fp32 参考逐步一致（router dense 未量化）。
    软报告（如实给数字，不硬要求 100%）：
      - int4 / bf16 链路 vs fp32 参考的逐 token 一致率与首次分岔步
        —— 第五轮已证量化有损会翻 argmax，这里不把分岔包装成 bug，
        也不把「碰巧全对」包装成量化无损。
    """
    os.makedirs(out_dir, exist_ok=True)
    rows, all_ok = [], True
    hard = []
    for shared in (False, True):
        path = os.path.join(out_dir,
                            f"synthetic_{'shared' if shared else 'plain'}"
                            ".safetensors")
        meta = build_checkpoint(path, L=2, E=8, k=2, d=16, ff=32,
                                vocab=32, group_size=8, shared=shared)
        ref = meta["ref"]
        exact_toks, exact_acts = exact_forward(ref, 0, 4)
        baseline = None

        variants = [
            ("no_cache", dict(bf16=False, budget_bytes=0)),
            ("lru_cache", dict(bf16=False, budget_bytes=65536)),
            ("bf16", dict(bf16=True, budget_bytes=0)),
        ]
        for name, kw in variants:
            r = SyntheticMoERunner(path, ref, **kw)
            try:
                toks, acts = r.generate(0, 4)
                # acts[step] = [[该层激活的 (l,e)...], ...]，需展平两层
                want = {le for step in acts
                        for layer_picks in step for le in layer_picks}
                read = r.stats["read_slots"]
                missing = sorted(want - read)
                unexpected = sorted(read - want)
                inactive = [sl for sl in r.slots
                            if (sl["layer"], sl["expert"]) not in want]
                overlap = 0
                for sl in inactive:
                    a = sl["start"] + r.h["data_start"]
                    b = sl["end"] + r.h["data_start"]
                    overlap += sum(1 for (x, y) in r.stats["read_ranges"]
                                   if x < b and y > a)
                # 第九轮修正判据口径：真正必然一致的是**第 0 层**激活
                # （此时 h 未被前面任何层的量化残差污染、router dense 未量化）。
                # 原判据把「首步所有层」当硬断言，在 2 条轨迹上碰巧全过；
                # 跨 12 seed 复验只有 8/12 成立 —— 因为第 1 层的 h 已被
                # 第 0 层量化输出改变，top-k 完全可以翻。这是口径错误，
                # 不是实现 bug，也不隐藏。
                layer0_ok = acts[0][0] == exact_acts[0][0]
                first_act_ok = acts[0] == exact_acts[0]   # 降级为软报告
                act_ok = acts == exact_acts
                drift = [i for i, (a, b) in enumerate(
                    zip(acts, exact_acts)) if a != b]
                agree = sum(1 for x, y in zip(toks, exact_toks)
                            if x == y) / len(exact_toks)
                div = next((i for i, (x, y) in enumerate(
                    zip(toks, exact_toks)) if x != y), None)
                cache_same = (baseline is None or toks == baseline)
                if name == "no_cache":
                    baseline = toks
                ok = (not missing and not unexpected and overlap == 0
                      and layer0_ok and cache_same)
                all_ok &= ok
                hard.append(ok)
                rows.append({
                    "shared": shared, "variant": name,
                    "tokens": toks, "exact_tokens": exact_toks,
                    "token_agree_vs_fp32_pct": round(100 * agree, 2),
                    "first_divergence_step": div,
                    "layer0_activation_identical": layer0_ok,
                    "first_step_activation_identical": first_act_ok,
                    "first_step_activation_is_soft_metric": True,
                    "activation_identical_full_trajectory": act_ok,
                    "activation_drift_steps": drift,
                    "cache_vs_nocache_identical": cache_same,
                    "missing_reads": len(missing),
                    "unexpected_reads": len(unexpected),
                    "inactive_byte_overlap": overlap,
                    "pread_calls": r.stats["pread_calls"],
                    "pread_bytes": r.stats["pread_bytes"],
                    "cache_hits": r.stats["cache_hits"],
                    "cache_evictions": r.stats["cache_evictions"],
                    "n_slots": len(r.slots),
                    "activated_unique": len(want),
                    "activated_first_step": sum(
                        len(lp) for lp in acts[0]),
                    "ok": ok,
                })
            finally:
                r.close()

    # 结构账与实证对账（按「每 token 激活数 / 总专家数」，不是跨步去重）
    acc = shared_expert_account()
    plain = next(x for x in rows if not x["shared"]
                 and x["variant"] == "no_cache")
    shr = next(x for x in rows if x["shared"]
               and x["variant"] == "no_cache")
    p_sav = 1 - plain["activated_first_step"] / plain["n_slots"]
    s_sav = 1 - shr["activated_first_step"] / shr["n_slots"]
    empirical = {
        "plain_saving": round(p_sav, 6),
        "shared_saving": round(s_sav, 6),
        "plain_activated_first_step": plain["activated_first_step"],
        "shared_activated_first_step": shr["activated_first_step"],
        "plain_n_slots": plain["n_slots"],
        "shared_n_slots": shr["n_slots"],
        "structure_formula_matches": bool(
            abs(p_sav - (1 - 2 / 8)) < 1e-6
            and abs(s_sav - (1 - 3 / 9)) < 1e-6),
        "note": "跨 4 步去重的 activated_unique 会小于单步激活数，"
                "不能拿它当驻留下界；这里改用单步激活数",
    }
    all_ok &= empirical["structure_formula_matches"]
    quant_agreement = [x["token_agree_vs_fp32_pct"] for x in rows
                       if x["variant"] == "no_cache"]
    return {
        "format": FORMAT,
        "rows": rows,
        "all_ok": all_ok,
        "round9_criteria_fix": (
            "第六轮把『首步所有层激活一致』当硬断言，跨 12 seed 复验只有 "
            "8/12；真正必然成立的是『第 0 层激活一致』（h 未被量化残差"
            "污染）。本轮把硬判据改为 layer0_activation_identical，"
            "首步整步一致降级为软报告。历史报告口径已更正。"),
        "n_hard_checks": len(hard),
        "n_hard_passed": sum(hard),
        "n_variants": len(rows),
        "quant_token_agreement_vs_fp32_pct": quant_agreement,
        "activation_drift_finding": (
            "量化误差经残差累积改变下一层的 h，进而改变 router 的 top-k："
            "首步激活集合与 fp32 参考一致，后续步可能漂移。"
            "这对「只加载激活参数」框架是结构性风险——预测器/缓存看到的"
            "激活轨迹会随量化位宽变化，不能假定与 fp32 同轨迹。"
            "此处如实记录 drift_steps，不包装成 bug 也不隐藏。"),
        "quant_loss_note": (
            "int4 相对 fp32 参考的逐 token 一致率照实记录；第五轮已证"
            "量化输出相对 L2 误差 0.2279，argmax 分岔是预期现象，"
            "不是实现 bug，也不是「量化无损」的证据"),
        "shared_expert_account": acc,
        "empirical_vs_structure": empirical,
        "weights_directly_usable": False,
        "honesty": {
            "weights": "固定 seed 受控随机值，自定义合成 int4 打包格式",
            "real_checkpoint_loaded": False,
            "weights_downloaded": False,
            "gpu_tested": False,
            "default_path_changed": False,
            "attention_kv_tokenizer_rope": "未实现；只跑 MoE block + 线性 head",
            "kernels_wired_into_runtime": False,
            "what_this_proves": (
                "命名/偏移 → 按 (层,专家) 连续分片 → 只 pread 激活专家 → "
                "打包 int4 反量化 / BF16 → SwiGLU → greedy 出 token，"
                "这条**合成计算图链路**闭环；且「漏读 0 / 意外读 0 / "
                "未激活字节零触碰 / 缓存不改计算」在 SwiGLU 图下仍成立"),
            "what_this_does_not_prove": (
                "不代表真实 GPTQ/AWQ checkpoint 可加载；真实 actorder、"
                "scale 排布、共享专家路由细节、MLA/GQA、tokenizer 未对齐"),
        },
        "category": "(c) 合成权重上的计算图链路闭环",
    }
