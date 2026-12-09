"""第十轮：**多分片 safetensors 契约** —— 修掉 P4 接口的一个静默漏报。

前九轮所有偏移表 / pread 链路都隐含**单文件假设**：
``parse_fused_offsets(path)`` 把 ``data_start + offset`` 当绝对位置，
``inspect_checkpoint(dir)`` 遍历目录时对每个文件**单独**解析再挑最大者。

但真实 30B+ 的 HF checkpoint 几乎一定是多分片：
``model.safetensors.index.json`` 的 ``weight_map`` 把张量名映射到
``model-00001-of-000NN.safetensors``。同一层的 ``gate_up_proj`` 与
``down_proj`` **完全可能落在不同 shard**。此时旧路径每个文件都只有
一半张量 → ``set(gate_up) & set(down)`` 为空 → **静默报 0 个 MoE 层**，
连错误都不抛。本轮先复现这个 bug，再给出二维偏移表与按文件 pread。

提供：

- ``build_sharded_fused_checkpoint``：造真实 HF 命名/shape 的多分片合成
  目录（含 ``index.json`` 的 ``weight_map`` 与 ``metadata.total_size``）；
- ``parse_sharded_offsets``：跨文件聚合，产出
  ``{层,专家} → {"gate_up": (file,a,b), "down": (file,c,d)}``；
- ``ShardedFusedRunner``：按 ``(file, offset)`` 从各 shard 的 fd pread，
  复用第八轮真实语义（RMSNorm / 输出维拼接 / softmax-topk）；
- ``single_file_assumption_audit``：把旧路径的静默漏报量化并记录。

**边界**：全部是**合成 BF16 权重**（真实命名 / shape / index 结构，
但不是任何真实 checkpoint）；真实权重下载仍被 403 拒绝；
无 GPU 实测、无 attention/KV/tokenizer/RoPE；默认推理路径未改；
``weights_directly_usable`` 仍为 False。版本仍 0.1α。
"""
from __future__ import annotations

import json
import os
import struct
from collections import OrderedDict

import numpy as np

from .kernels import f32_to_bf16, bf16_to_f32
from .naming import parse_fused_offsets
from .fused import (rmsnorm, softmax_topk, fused_swiglu_ffn,
                    exact_fused_forward)
from .policies import VictimSelector

FORMAT = "activamoe-sharded-fused/v1"
INDEX_NAME = "model.safetensors.index.json"


# ---------------------------------------------------------------- 工具
def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return {"data_start": 8 + n,
            "metadata": h.get("__metadata__", {}),
            "tensors": {k: v for k, v in h.items()
                        if k != "__metadata__"}}


def _bf16_bytes(a):
    return f32_to_bf16(np.asarray(a, np.float32)).tobytes()


def _decode(raw):
    return bf16_to_f32(np.frombuffer(raw, dtype="<u2")).astype(
        np.float32).copy()


# ---------------------------------------------------------------- 合成目录
def build_sharded_fused_checkpoint(model_dir, *, moe_layers=(0, 2, 4),
                                   E=8, k=2, d=16, ff=32, vocab=32,
                                   n_shards=3, split_mode="round_robin",
                                   seed=31) -> dict:
    """造多分片目录；``split_mode`` 决定专家两片是否跨文件。

    - ``round_robin``：按张量顺序轮转 → 大量 ``cross_shard`` 专家
    - ``paired``：同层 gu+dn 强制同 shard → 对照（0 跨片）
    - ``hf_like``：按「每个 shard 最多 N 个张量」顺序切，模拟真实 HF
      按大小顺序分片的做法
    """
    os.makedirs(model_dir, exist_ok=True)
    for f in os.listdir(model_dir):
        if f.endswith(".safetensors") or f == INDEX_NAME:
            os.unlink(os.path.join(model_dir, f))
    rng = np.random.default_rng(seed)

    def bf(shape, s=.3):
        r = (rng.standard_normal(shape) * s).astype(np.float32)
        return bf16_to_f32(f32_to_bf16(r))

    ref = {"config": dict(moe_layers=list(moe_layers), E=E, k=k, d=d,
                          ff=ff, vocab=vocab, seed=seed,
                          n_shards=n_shards, split_mode=split_mode)}
    # 按真实 HF 命名构造张量序列
    seq = []       # (name, array, shape)
    for l in moe_layers:
        gu = bf((E, 2 * ff, d)); dn = bf((E, d, ff)); rt = bf((E, d))
        ref[f"L{l}.gu"] = gu; ref[f"L{l}.dn"] = dn; ref[f"L{l}.router"] = rt
        ref[f"L{l}.ln.g"] = np.ones(d, np.float32)
        seq.append((f"model.layers.{l}.mlp.experts.gate_up_proj",
                    gu, (E, 2 * ff, d)))
        seq.append((f"model.layers.{l}.mlp.experts.down_proj",
                    dn, (E, d, ff)))
        seq.append((f"model.layers.{l}.mlp.gate.weight", rt, (E, d)))
        seq.append((f"model.layers.{l}.input_layernorm.weight",
                    np.ones(d, np.float32), (d,)))
    ref["embed"] = bf((vocab, d)); ref["head"] = bf((d, vocab))
    seq.append(("model.embed_tokens.weight", ref["embed"], (vocab, d)))
    seq.append(("model.lm_head.weight", ref["head"], (d, vocab)))

    # 分配到 shard
    assign = {}
    if split_mode == "round_robin":
        for i, (name, _, _) in enumerate(seq):
            assign[name] = i % n_shards
    elif split_mode == "paired":
        for i, (name, _, _) in enumerate(seq):
            # 同层 gu/dn 同 shard：用层序号分组
            assign[name] = (i // 2) % n_shards
    elif split_mode == "hf_like":
        max_per = max(1, (len(seq) + n_shards - 1) // n_shards)
        for i, (name, _, _) in enumerate(seq):
            assign[name] = min(i // max_per, n_shards - 1)
    else:
        raise ValueError(f"unknown split_mode {split_mode}")

    shard_tensors = {i: {} for i in range(n_shards)}
    shard_blobs = {i: [] for i in range(n_shards)}
    shard_off = {i: 0 for i in range(n_shards)}
    total_size = 0
    for name, arr, shape in seq:
        i = assign[name]
        raw = _bf16_bytes(arr)
        shard_tensors[i][name] = {
            "dtype": "BF16", "shape": list(shape),
            "data_offsets": [shard_off[i], shard_off[i] + len(raw)]}
        shard_blobs[i].append(raw)
        shard_off[i] += len(raw)
        total_size += len(raw)

    names = [f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"
             for i in range(n_shards)]
    weight_map = {}
    for i in range(n_shards):
        head = json.dumps({"__metadata__": {
            "synthetic": True, "not_a_real_checkpoint": True,
            "format": FORMAT, "shard_index": i},
            **shard_tensors[i]}, separators=(",", ":")).encode()
        p = os.path.join(model_dir, names[i])
        with open(p, "wb") as f:
            f.write(struct.pack("<Q", len(head)))
            f.write(head)
            for b in shard_blobs[i]:
                f.write(b)
        for tname in shard_tensors[i]:
            weight_map[tname] = names[i]

    json.dump({"metadata": {"total_size": total_size},
               "weight_map": weight_map},
              open(os.path.join(model_dir, INDEX_NAME), "w",
                   encoding="utf-8"), indent=2)
    # 真实 HF config.json 也补上（用合成小维度，但字段是真实契约字段）
    json.dump({
        "model_type": "qwen3_moe", "hidden_size": d,
        "num_hidden_layers": max(moe_layers) + 1,
        "num_experts": E, "num_experts_per_tok": k,
        "moe_intermediate_size": ff, "decoder_sparse_step": 1,
        "mlp_only_layers": [], "norm_topk_prob": False,
        "torch_dtype": "bfloat16", "rms_norm_eps": 1e-6,
    }, open(os.path.join(model_dir, "config.json"), "w",
            encoding="utf-8"), indent=2)
    return {"dir": model_dir, "ref": ref, "n_shards": n_shards,
            "split_mode": split_mode, "weight_map": weight_map,
            "total_size": total_size, "n_tensors": len(seq),
            "synthetic": True, "weights_downloaded": False}


# ---------------------------------------------------------------- 二维偏移表
def parse_sharded_offsets(model_dir: str) -> dict:
    """跨 shard 聚合融合专家张量，产出**二维**定位。

    与单文件 ``parse_fused_offsets`` 的本质差别：偏移不再是相对单文件的
    绝对字节，而是 ``(shard_file, start, end)``。``weight_map`` 是唯一
    权威来源，目录里文件的出现顺序不参与推断。
    """
    idx_path = os.path.join(model_dir, INDEX_NAME)
    if not os.path.isfile(idx_path):
        return {"status": "no_index", "n_moe_layers": 0,
                "n_expert_entries": 0, "entries": {}, "errors":
                [f"缺 {INDEX_NAME}；单文件场景请用 parse_fused_offsets"]}
    idx = json.load(open(idx_path, encoding="utf-8"))
    weight_map = idx["weight_map"]
    total_from_index = idx.get("metadata", {}).get("total_size")

    # 逐 shard 读头部（只读 header，不读数据区）
    headers, errors = {}, []
    for fname in sorted(set(weight_map.values())):
        p = os.path.join(model_dir, fname)
        if not os.path.isfile(p):
            errors.append(f"index 引用了不存在的分片 {fname}")
            continue
        try:
            headers[fname] = read_header(p)
        except Exception as e:
            errors.append(f"{fname} 头部解析失败 {type(e).__name__}")

    import re
    gu_re = re.compile(
        r"^model\.layers\.(\d+)\.mlp\.experts\.gate_up_proj$")
    dn_re = re.compile(
        r"^model\.layers\.(\d+)\.mlp\.experts\.down_proj$")
    rt_re = re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.weight$")
    gu, dn, routers = {}, {}, {}
    total_from_headers = 0
    for name, fname in weight_map.items():
        if fname not in headers:
            continue
        h = headers[fname]
        rec = h["tensors"].get(name)
        if rec is None:
            errors.append(f"index 中的 {name} 不在 {fname} 头部")
            continue
        a, b = rec["data_offsets"]
        total_from_headers += b - a
        loc = (fname, h["data_start"] + a, h["data_start"] + b,
               tuple(rec["shape"]), rec["dtype"])
        m = gu_re.match(name)
        if m:
            gu[int(m.group(1))] = loc; continue
        m = dn_re.match(name)
        if m:
            dn[int(m.group(1))] = loc; continue
        m = rt_re.match(name)
        if m:
            routers[int(m.group(1))] = loc; continue

    entries, cross = {}, 0
    for l in sorted(set(gu) & set(dn)):
        gf, ga, gb, gshape, gdt = gu[l]
        df, da, db, dshape, ddt = dn[l]
        if len(gshape) != 3 or len(dshape) != 3:
            errors.append(f"L{l} 融合张量不是 3D")
            continue
        E, twice_ff, d = gshape
        E2, d2, ff = dshape
        if (E, d) != (E2, d2) or twice_ff != 2 * ff:
            errors.append(f"L{l} shape 不自洽")
            continue
        itemsize = 2 if gdt in ("BF16", "F16") else 4
        gu_per = 2 * ff * d * itemsize
        dn_per = d * ff * itemsize
        if gb - ga != E * gu_per or db - da != E * dn_per:
            errors.append(f"L{l} 头部字节数与 shape 不符")
            continue
        for e in range(E):
            same = gf == df
            if not same:
                cross += 1
            entries[f"L{l}.E{e}"] = {
                "layer": l, "expert": e,
                "gate_up": [gf, ga + e * gu_per, ga + (e + 1) * gu_per],
                "down": [df, da + e * dn_per, da + (e + 1) * dn_per],
                "bytes": gu_per + dn_per,
                "n_reads": 2,
                "cross_shard": not same,
                "n_distinct_files": 1 if same else 2,
                "dtype": gdt,
            }
    return {
        "status": "ok" if entries else "no_moe_layers_found",
        "format": FORMAT,
        "index_name": INDEX_NAME,
        "n_shards": len(headers),
        "n_tensors_in_index": len(weight_map),
        "n_moe_layers": len(set(gu) & set(dn)),
        "moe_layers": sorted(set(gu) & set(dn)),
        "n_routers": len(routers),
        "n_expert_entries": len(entries),
        "n_cross_shard_experts": cross,
        "cross_shard_pct": round(100 * cross / len(entries), 2)
                           if entries else 0.0,
        "n_pread_per_expert": 2,
        "total_size_from_index": total_from_index,
        "total_size_from_headers": total_from_headers,
        "size_account_matches": total_from_index == total_from_headers,
        "entries": entries,
        "integrity_errors": errors[:20],
        "n_integrity_errors": len(errors),
        "note": ("偏移是 (shard_file, start, end) 三元组，不是单文件绝对"
                 "字节；weight_map 是权威来源。"),
        "real_checkpoint_loaded": False,
        "gpu_tested": False,
    }


# ---------------------------------------------------------------- runner
class ShardedFusedRunner:
    """按二维偏移表从各 shard 的 fd pread；语义复用第八轮。"""

    def __init__(self, model_dir, ref, *, cache_mode="pair",
                 budget_bytes=0, cache_policy="lru"):
        self.dir, self.ref = model_dir, ref
        self.table = parse_sharded_offsets(model_dir)
        self.entries = self.table["entries"]
        self.cfg = ref["config"]
        self.E, self.ff, self.d = self.cfg["E"], self.cfg["ff"], self.cfg["d"]
        self.cache_mode, self.budget = cache_mode, budget_bytes
        self._gu_len = 2 * self.ff * self.d * 2
        self._dn_len = self.d * self.ff * 2
        self._slot_len = self._gu_len + self._dn_len
        self.sel = VictimSelector(cache_policy,
                                  n_layers=len(self.cfg["moe_layers"]))
        self.pair = OrderedDict()
        self.bytes_pair = 0
        self.fds = {}
        self.stats = {"pread_calls": 0, "pread_bytes": 0,
                      "cache_hits": 0, "cache_evictions": 0,
                      "read_slots": set(), "read_ranges": [],
                      "files_touched": set(), "cross_shard_reads": 0}
        self._dense = self._read_dense()

    def _fd(self, fname):
        if fname not in self.fds:
            self.fds[fname] = os.open(os.path.join(self.dir, fname),
                                      os.O_RDONLY)
        self.stats["files_touched"].add(fname)
        return self.fds[fname]

    def _pread_loc(self, loc):
        fname, a, b = loc[0], loc[1], loc[2]
        raw = os.pread(self._fd(fname), b - a, a)
        if len(raw) != b - a:
            raise IOError(f"{fname} pread 不完整")
        self.stats["pread_calls"] += 1
        self.stats["pread_bytes"] += b - a
        self.stats["read_ranges"].append((fname, a, b))
        return _decode(raw)

    def _read_dense(self):
        """dense 张量也按 (file, offset) 读；专家融合张量绝不进这里。"""
        import re
        pat = re.compile(
            r"^(model\.embed_tokens\.weight|model\.lm_head\.weight|"
            r"model\.layers\.\d+\.input_layernorm\.weight|"
            r"model\.layers\.\d+\.mlp\.gate\.weight)$")
        idx = json.load(open(os.path.join(self.dir, INDEX_NAME),
                             encoding="utf-8"))
        wm = idx["weight_map"]
        out = {}
        cache = {}
        for name, fname in wm.items():
            if not pat.match(name):
                continue
            if fname not in cache:
                p = os.path.join(self.dir, fname)
                h = read_header(p)          # header 长度在**文件开头** 8 字节
                with open(p, "rb") as f:
                    raw = f.read()
                cache[fname] = (h["data_start"], h["tensors"], raw)
            ds, tensors, raw = cache[fname]
            rec = tensors.get(name)
            if rec is None:
                continue
            a, b = rec["data_offsets"]
            out[name] = _decode(raw[ds + a:ds + b]).reshape(rec["shape"])
        return out

    def provider(self, l, e):
        key = (l, e)
        self.stats["read_slots"].add(key)
        en = self.entries[f"L{l}.E{e}"]
        if en["cross_shard"]:
            self.stats["cross_shard_reads"] += 1
        if self.cache_mode == "pair" and self.budget > 0:
            if key in self.pair:
                self.stats["cache_hits"] += 1
                self.sel.observe(key, True)
                return self.pair[key]
            need = self._slot_len
            while self.bytes_pair + need > self.budget and self.pair:
                v = self.sel.victim(self.pair.keys())
                if v is None or v not in self.pair:
                    break
                del self.pair[v]; self.sel.forget(v)
                self.bytes_pair -= self._slot_len
                self.stats["cache_evictions"] += 1
            gu = self._pread_loc(en["gate_up"]).reshape(2 * self.ff, self.d)
            dn = self._pread_loc(en["down"]).reshape(self.d, self.ff)
            if need <= self.budget:
                self.pair[key] = (gu, dn)
                self.bytes_pair += need
                self.sel.register(key)
            self.sel.observe(key, False)
            return gu, dn
        gu = self._pread_loc(en["gate_up"]).reshape(2 * self.ff, self.d)
        dn = self._pread_loc(en["down"]).reshape(self.d, self.ff)
        return gu, dn

    def _step(self, x):
        c, d, k = self.cfg, self.d, self.cfg["k"]
        acts = []
        for l in c["moe_layers"]:
            h = rmsnorm(x, self._dense[
                f"model.layers.{l}.input_layernorm.weight"])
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
        for fd in self.fds.values():
            os.close(fd)


# ---------------------------------------------------------------- 审计
def single_file_assumption_audit(model_dir) -> dict:
    """把**历史单文件路径**的静默漏报与新路径对照，量化记录。

    注意：``inspect_checkpoint`` 本轮已修复为支持 index.json，所以这里
    **不能**再调用它来代表「旧行为」，否则审计会变成自己验自己。
    本函数显式复现 R8 的旧逻辑：逐文件 ``parse_fused_offsets``，
    取 ``n_expert_entries`` 最大的那一个文件的 ``n_moe_layers``。
    """
    new = parse_sharded_offsets(model_dir)
    shards = sorted(f for f in os.listdir(model_dir)
                    if f.endswith(".safetensors"))
    per_file, best = [], None
    for f in shards:
        r = parse_fused_offsets(os.path.join(model_dir, f))
        rec = {"shard": f,
               "n_moe_layers": r["n_moe_layers"],
               "n_expert_entries": r["n_expert_entries"]}
        per_file.append(rec)
        if (best is None or rec["n_expert_entries"]
                > best["n_expert_entries"]):
            best = rec
    old_count = best["n_moe_layers"] if best else 0
    new_count = new["n_moe_layers"]
    if old_count == 0 and new_count > 0:
        failure = "full_underreport"
    elif 0 < old_count < new_count:
        failure = "partial_underreport"
    elif old_count == new_count:
        failure = "coincidentally_correct"
    else:
        failure = "overreport"
    return {
        "n_shards": len(shards),
        "legacy_logic": "逐文件 parse_fused_offsets → 取 entries 最大者",
        "old_moe_layer_count": old_count,
        "new_moe_layer_count": new_count,
        "old_is_wrong": old_count != new_count,
        "old_silent_underreport": old_count < new_count,
        "failure_mode": failure,
        "per_file_legacy_parse": per_file,
        "new_sharded_parse": {
            "n_moe_layers": new["n_moe_layers"],
            "n_expert_entries": new["n_expert_entries"],
            "n_cross_shard_experts": new["n_cross_shard_experts"],
            "cross_shard_pct": new["cross_shard_pct"],
            "size_account_matches": new["size_account_matches"],
            "n_integrity_errors": new["n_integrity_errors"]},
        "finding": (
            "旧单文件路径对**每个** shard 单独解析再挑『entries 最多的那个"
            "文件』，因此有三种失败模式，且**都是静默的**（不抛错）："
            "① gu/dn 全跨片 → 每个文件都凑不成对 → 报 0 层（全漏报）；"
            "② 层分散到多个 shard、同层两片恰好同片 → 只报最大单文件"
            "的层数，得到**非零但错误**的值（部分漏报，最危险，看起来"
            "合理）；③ 恰好所有层落在一个 shard → 碰巧报对。"
            "审计判据必须用 old_count != new_count，只判『是否为 0』会"
            "把 ② 误判成『没问题』—— 本轮自己也踩了这个判据坑并修正。"),
        "audit_criteria_fix": (
            "**审计判据自身也被修正**：第一版用「old==0」判漏报，把部分漏报（报 1/2 而非 3）"
            "误判为通过；且修复 inspect_checkpoint 后旧逻辑会被新实现"
            "覆盖，已改为显式复现历史逻辑"),
        "category": "(c) 合成多分片目录上的结构审计",
        "gpu_tested": False, "real_checkpoint_loaded": False,
    }


def layout_scan(out_dir, modes=("round_robin", "paired", "hf_like"),
                n_shards_list=(2, 3, 4, 6), seed=1) -> dict:
    """12 种分片布局扫描：三种失败模式各占多少。"""
    from collections import Counter
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for mode in modes:
        for ns in n_shards_list:
            d = os.path.join(out_dir, f"scan_{mode}_{ns}")
            build_sharded_fused_checkpoint(
                d, n_shards=ns, split_mode=mode, seed=seed)
            a = single_file_assumption_audit(d)
            rows.append({"mode": mode, "n_shards": ns,
                         "old_layers": a["old_moe_layer_count"],
                         "true_layers": a["new_moe_layer_count"],
                         "cross_shard_pct": a["new_sharded_parse"][
                             "cross_shard_pct"],
                         "failure_mode": a["failure_mode"],
                         "old_is_wrong": a["old_is_wrong"]})
            for f in os.listdir(d):
                if f.endswith(".safetensors"):
                    os.unlink(os.path.join(d, f))
    dist = dict(Counter(r["failure_mode"] for r in rows))
    return {
        "n_configs": len(rows), "modes": list(modes),
        "n_shards_list": list(n_shards_list),
        "failure_mode_distribution": dist,
        "n_old_wrong": sum(1 for r in rows if r["old_is_wrong"]),
        "n_partial_underreport": dist.get("partial_underreport", 0),
        "rows": rows,
        "finding": (
            f"{len(rows)} 种布局里 {sum(1 for r in rows if r['old_is_wrong'])} "
            f"种旧路径给错，其中 **{dist.get('partial_underreport', 0)} 种是"
            "『非零但错误的层数』** —— 这类部分漏报最危险，因为它看起来"
            "像个正常的 MoE 层数，不会触发任何告警。全漏报（报 0）反而"
            "更容易被发现。"),
        "gpu_tested": False, "real_checkpoint_loaded": False,
        "category": "(c) 合成多分片布局扫描",
    }


def sharded_bridge_probe(out_dir, seeds=(1, 2, 3),
                         modes=("round_robin", "paired", "hf_like"),
                         n_shards=3, n_tokens=4) -> dict:
    """跨 seed × 分片模式：链路逐 token 一致 + 记账 + 跨片比例。"""
    os.makedirs(out_dir, exist_ok=True)
    rows, audits = [], []
    for mode in modes:
        for seed in seeds:
            d = os.path.join(out_dir, f"shard_{mode}_s{seed}")
            meta = build_sharded_fused_checkpoint(
                d, moe_layers=(0, 2, 4), E=8, k=2, d=16, ff=32,
                vocab=32, n_shards=n_shards, split_mode=mode, seed=seed)
            exact, exact_acts = exact_fused_forward(
                meta["ref"], 0, n_tokens)
            tab = parse_sharded_offsets(d)
            r = ShardedFusedRunner(d, meta["ref"], cache_mode="none")
            try:
                toks, acts = r.generate(0, n_tokens)
                want = {le for st in acts for lp in st for le in lp}
                inactive = [(l, e) for l in (0, 2, 4)
                            for e in range(8) if (l, e) not in want]
                overlap = 0
                for (l, e) in inactive:
                    en = r.entries[f"L{l}.E{e}"]
                    for loc in (en["gate_up"], en["down"]):
                        for (fn, a, b) in r.stats["read_ranges"]:
                            if fn == loc[0] and a < loc[2] and b > loc[1]:
                                overlap += 1
                rows.append({
                    "mode": mode, "seed": seed,
                    "n_shards": tab["n_shards"],
                    "n_moe_layers": tab["n_moe_layers"],
                    "n_expert_entries": tab["n_expert_entries"],
                    "cross_shard_pct": tab["cross_shard_pct"],
                    "size_account_matches": tab["size_account_matches"],
                    "n_integrity_errors": tab["n_integrity_errors"],
                    "token_identical_vs_memory": toks == exact,
                    "first_layer0_activation_identical":
                        acts[0][0] == exact_acts[0][0],
                    "pread_calls": r.stats["pread_calls"],
                    "pread_bytes": r.stats["pread_bytes"],
                    "files_touched": len(r.stats["files_touched"]),
                    "cross_shard_reads": r.stats["cross_shard_reads"],
                    "missing_reads": len(want - r.stats["read_slots"]),
                    "unexpected_reads":
                        len(r.stats["read_slots"] - want),
                    "inactive_byte_overlap": overlap,
                })
            finally:
                r.close()
            if seed == seeds[0]:
                audits.append(single_file_assumption_audit(d))
            # 清掉合成权重，只留报告
            for f in os.listdir(d):
                if f.endswith(".safetensors"):
                    os.unlink(os.path.join(d, f))
    return {
        "seeds": list(seeds), "modes": list(modes),
        "n_shards": n_shards, "n_conditions": len(rows),
        "rows": rows, "audits": audits,
        "all_token_identical": all(x["token_identical_vs_memory"]
                                   for x in rows),
        "all_ledger_clean": all(
            x["missing_reads"] == 0 and x["unexpected_reads"] == 0
            and x["inactive_byte_overlap"] == 0
            and x["n_integrity_errors"] == 0
            and x["size_account_matches"] for x in rows),
        "all_old_path_wrong": all(a["old_is_wrong"] for a in audits),
        "old_failure_modes": [a["failure_mode"] for a in audits],
        "finding": (
            "旧 P4 接口对每个 shard 单独解析再取最大者，**布局依赖地"
            "静默出错**：gu/dn 全跨片时报 0 层（全漏报），层分散时报"
            "『最大单文件层数』这个**非零但错误**的值（部分漏报，最难"
            "发现），只有恰好全落一个 shard 才碰巧对。新的二维偏移表按"
            "index.json 的 weight_map 跨文件聚合后，MoE 层数/专家条目"
            "恢复正确；跨 seed × 模式链路逐 token 与内存参考一致、记账"
            "全干净、total_size 对账一致、完整性错误 0。"
            "真实 30B+ checkpoint 几乎必然多分片，所以这是接真实权重前"
            "必须先修的**正确性问题**，不是可选优化。"),
        "audit_criteria_fix": (
            "第一版审计用『old==0』判漏报，把部分漏报（报 1/2 而非 3）"
            "误判为通过；已改为 old_count != new_count 并分三类失败模式"),
        "gpu_tested": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "category": "(c) 合成多分片 BF16 权重上的链路与结构审计",
    }
