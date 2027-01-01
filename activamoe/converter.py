"""把一份真实 safetensors MoE checkpoint 转成 ActivaMoE 可部署模型目录。

输入：
  --checkpoint  X.safetensors   全量权重（本仓库自带真训练产物）
  --config      config.json     HF 风格配置
  --corpus      corpus.txt      用来推字符词表（或 --chars 直接给）

输出 model_dir/：
  runtime_config.json   运行时完整配置（含 chars）
  dense.npz             稠密权重（零第三方依赖，np.load 即可）
  shards/L000.ash ...   每层一个稀疏文件，每专家一个带校验头的分片
  manifest.json         版本 / 形状 / 每分片 SHA256 / 统计

之后 `ActivaMoE.from_pretrained(model_dir)` 即可起服务，
运行时**不需要 safetensors、不需要 autograd、不需要 torch**。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct

import numpy as np

from .runtime import (ModelConfig, DENSE_KEYS, HEADER, MAGIC, VERSION,
                      _slot_bytes, _shard_body_bytes, load_dense,
                      ExpertStore, F4)


def _chars_from_corpus(path: str):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return sorted(set(f.read()))


def _load_checkpoint(path: str):
    try:
        from safetensors.numpy import load_file
    except ImportError as e:
        raise SystemExit(
            "convert 需要 safetensors：python -m pip install safetensors\n"
            "（仅转换时需要，运行时不依赖它）") from e
    return {k: np.asarray(v, dtype=np.float32)
            for k, v in load_file(path).items()}


def build_config(hf: dict, chars: list) -> ModelConfig:
    def g(*names, default=None):
        for n in names:
            if n in hf:
                return hf[n]
        return default
    return ModelConfig(
        vocab_size=int(g("vocab_size", "vocab")),
        hidden_size=int(g("hidden_size", "d_model")),
        intermediate_size=int(g("intermediate_size", "d_ff")),
        num_hidden_layers=int(g("num_hidden_layers", "layers")),
        num_experts=int(g("num_experts", "experts")),
        num_experts_per_tok=int(g("num_experts_per_tok", "topk")),
        max_position_embeddings=int(g("max_position_embeddings", "block")),
        chars=chars,
        model_type=str(g("model_type", default="tiny_moe_lm")),
    )


def convert(checkpoint: str, config: str, out_dir: str,
            corpus: str | None = None, chars: str | None = None,
            page: int = 4096, quiet: bool = False) -> dict:
    params = _load_checkpoint(checkpoint)
    with open(config, encoding="utf-8") as f:
        hf = json.load(f)
    if chars is not None:
        ch = sorted(set(chars))
    elif corpus is not None:
        ch = _chars_from_corpus(corpus)
    elif "chars" in hf:
        ch = list(hf["chars"])
    else:
        raise SystemExit("需要 --corpus / --chars / config 里的 chars 之一")
    cfg = build_config(hf, ch)
    if len(ch) != cfg.vocab_size:
        raise SystemExit(f"词表大小不符：chars={len(ch)} "
                         f"但 vocab_size={cfg.vocab_size}")

    os.makedirs(os.path.join(out_dir, "shards"), exist_ok=True)

    # ---- 稠密 / 专家拆分 ----
    dense, experts = {}, {}
    for k, v in params.items():
        (experts if ".E" in k else dense)[k] = np.asarray(v, np.float32)
    need = list(DENSE_KEYS)
    for l in range(cfg.L):
        need += [f"L{l}.{n}" for n in
                 ("Wq", "Wk", "Wv", "Wo", "router", "ln1.g", "ln2.g")]
    miss = [k for k in need if k not in dense]
    if miss:
        raise SystemExit(f"checkpoint 缺少稠密张量: {miss[:8]}")
    np.savez(os.path.join(out_dir, "dense.npz"), **dense)

    slot = _slot_bytes(cfg, page)
    manifest = {
        "format": "activamoe-shards",
        "version": VERSION,
        "source_checkpoint": os.path.basename(checkpoint),
        "config": cfg.to_dict(),
        "slot_bytes": slot,
        "expert_body_bytes": _shard_body_bytes(cfg),
        "dense_tensors": len(dense),
        "expert_tensors": len(experts),
        "shards": [],
    }
    for l in range(cfg.L):
        path = os.path.join(out_dir, "shards", f"L{l:03d}.ash")
        with open(path, "wb") as f:
            for e in range(cfg.E):
                q = f"L{l}.E{e}."
                arrays = {}
                for n in ("W1", "b1", "W2", "b2"):
                    if q + n not in experts:
                        raise SystemExit(f"checkpoint 缺少 {q+n}")
                    arrays[n] = experts[q + n]
                parts = [np.ascontiguousarray(arrays[n], dtype=F4).tobytes()
                         for n in ("W1", "b1", "W2", "b2")]
                body = b"".join(parts)
                sha = hashlib.sha256(body).hexdigest()
                head = HEADER.pack(MAGIC, VERSION, l, e, cfg.d, cfg.ff,
                                   cfg.k, *(len(p) for p in parts),
                                   hashlib.sha256(body).digest()[:16])
                blob = head + body
                f.write(blob + bytes(slot - len(blob)))
                manifest["shards"].append({
                    "layer": l, "expert": e, "offset": e * slot,
                    "sha256": sha, "bytes": len(body),
                })
        # 稀疏文件：逻辑长度 = E*slot，实际落盘由文件系统稀疏化
    with open(os.path.join(out_dir, "runtime_config.json"), "w",
              encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if not quiet:
        print(f"convert OK -> {out_dir}")
        print(f"  {cfg.L} 层 × {cfg.E} 专家, top-{cfg.k}, "
              f"d={cfg.d} ff={cfg.ff}, vocab={cfg.vocab_size}")
        print(f"  分片 {slot/1024:.1f} KiB × "
              f"{cfg.L*cfg.E} = {cfg.L*cfg.E*slot/2**20:.2f} MiB (逻辑)")
        print(f"  稠密 {len(dense)} 张量 -> dense.npz")
    return manifest


def verify(model_dir: str, quiet: bool = False) -> dict:
    """逐分片校验 magic/版本/形状/SHA256，并做一次三后端一致性抽查。"""
    from .runtime import ActivaMoE
    cfg = ModelConfig.load(os.path.join(model_dir, "runtime_config.json"))
    from .manifest import load_manifest
    man = load_manifest(model_dir, cfg, required=True)
    from .quant import QMAGIC, QHEADER, QVERSION
    slot = man["slot_bytes"]
    is_q = raw_magic = None
    checked = 0
    for l in range(cfg.L):
        path = os.path.join(model_dir, "shards", f"L{l:03d}.ash")
        with open(path, "rb") as f:
            for e in range(cfg.E):
                f.seek(e * slot)
                raw = f.read(slot)
                if len(raw) < QHEADER.size:
                    raise ValueError(
                        f"分片 L{l}E{e} 不完整（{len(raw)} 字节，"
                        f"槽位 {slot} 字节）")
                mg = bytes(raw[:4])
                if mg == QMAGIC:
                    h = QHEADER.unpack_from(raw, 0)
                    if h[1] != QVERSION:
                        raise ValueError(f"量化分片 L{l}E{e} 版本 {h[1]} 不支持")
                    n1, n2, n3, n4 = h[10:14]
                    nsc = h[9]
                    body_len = n1+n2+n3+n4 + nsc*4
                    off = QHEADER.size
                elif mg == MAGIC:
                    h = HEADER.unpack_from(raw, 0)
                    if h[1] != VERSION:
                        raise ValueError(f"分片 L{l}E{e} 版本 {h[1]} 不支持")
                    n1, n2, n3, n4 = h[7:11]
                    body_len = n1+n2+n3+n4
                    off = HEADER.size
                else:
                    raise ValueError(f"分片 L{l}E{e} magic 损坏: {mg!r}")
                body = raw[off:off + body_len]
                if hashlib.sha256(body).hexdigest() != \
                        man["shards"][l*cfg.E+e]["sha256"]:
                    raise ValueError(f"分片 L{l}E{e} SHA256 不符")
                checked += 1
    load_dense(model_dir, cfg)
    # 三后端输出一致性
    outs = {}
    for backend in ("resident", "sharded", "mmap"):
        m = ActivaMoE.from_pretrained(model_dir, backend=backend,
                                      budget_mib=0.5)
        try:
            outs[backend] = m.generate("ROMEO: ", max_new_tokens=8)
        finally:
            m.close()
    same = (outs["resident"].tokens == outs["sharded"].tokens
            == outs["mmap"].tokens)
    res = {"checked_shards": checked, "dense_ok": True,
           "quant_dtype": man.get("quant_dtype", "fp32"),
           "quant_axis": man.get("quant_axis"),
           "backends_agree": same,
           "sample_text": outs["resident"].text,
           "stats": {k: {kk: vv for kk, vv in v.stats.items()
                         if kk in ("pread_calls", "pread_bytes",
                                   "mmap_views", "resident_expert_mib",
                                   "slot_mib", "activated_unique")}
                     for k, v in outs.items()}}
    if not quiet:
        print(f"verify OK: {checked} 分片校验通过 "
              f"({res['quant_dtype']}"
              f"{'/'+res['quant_axis'] if res['quant_axis'] else ''}), "
              f"三后端输出{'一致' if same else '不一致'}")
        print(f"  样例输出: {res['sample_text']!r}")
        for k, v in res["stats"].items():
            print(f"  {k:9s} {v}")
    if not same:
        raise ValueError("三后端输出不一致，模型目录不可用")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="activamoe convert/verify")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="safetensors -> 可部署模型目录")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--config", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--corpus", help="从语料推字符词表")
    c.add_argument("--chars", help="直接给字符词表字符串")
    v = sub.add_parser("verify", help="校验模型目录 + 三后端一致性")
    v.add_argument("--model", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        convert(a.checkpoint, a.config, a.out, a.corpus, a.chars)
    else:
        verify(a.model)


if __name__ == "__main__":
    main()
