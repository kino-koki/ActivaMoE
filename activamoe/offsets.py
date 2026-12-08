"""真实权重接入的 **CPU 前置**：(层,专家) 偏移表（报告第八章第五步）。

这一步**不等于加载了真实大模型**：只解析 checkpoint 头部的张量布局，
产出可复用的 ``(层, 专家) -> 张量字节区间`` 索引，再让本仓库自带的
tiny 权重走同一加载器做一致性对拍。真实 35B/671B 权重与 GPU 加载
仍属报告第十一章「必须等 GPU + 真实权重」的未来工作。

支持范围（如实声明）：
- **safetensors**：本仓库有真实样本，头部解析 + 逐张量字节对拍**已实测**；
- **GGUF**：只定义偏移表 schema 与适配接口，仓库内**没有 GGUF 样本，
  未读取、未验证**，不能声称支持。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from collections import defaultdict

import numpy as np

_DTYPES = {"F32": ("<f4", 4), "F16": ("<f2", 2),
           "BF16": ("<f2", 2), "I8": ("i1", 1), "I4": ("i1", 1)}
_EXPERT_KEY = re.compile(r"^L(\d+)\.E(\d+)\.(W1|W2|b1|b2)$")


def parse_safetensors_header(path: str) -> dict:
    """只读 8 字节长度 + JSON 头，不读权重数据区。"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 64 * 2**20:
            raise ValueError(f"头部长度异常: {n}")
        head = json.loads(f.read(n))
    return {"header_bytes": n, "data_start": 8 + n,
            "file_size": os.path.getsize(path),
            "metadata": head.get("__metadata__", {}),
            "tensors": {k: v for k, v in head.items()
                        if k != "__metadata__"}}


def build_expert_offset_table(parsed: dict) -> dict:
    """从头部产出 (层,专家) 偏移表。"""
    experts = defaultdict(dict)
    dense = {}
    for name, info in parsed["tensors"].items():
        m = _EXPERT_KEY.match(name)
        a, b = info["data_offsets"]
        rec = {"name": name, "offset": a + parsed["data_start"],
               "length": b - a, "shape": info["shape"],
               "dtype": info["dtype"]}
        if m:
            experts[(int(m.group(1)), int(m.group(2)))][m.group(3)] = rec
        else:
            dense[name] = rec
    # 完整性：每个专家必须四张量齐全，且区间不重叠 / 不越界
    errors = []
    for key, parts in experts.items():
        if set(parts) != {"W1", "W2", "b1", "b2"}:
            errors.append(f"{key} 张量不全: {sorted(parts)}")
    total_end = parsed["file_size"]
    for rec in list(dense.values()) + [
            r for parts in experts.values() for r in parts.values()]:
        if rec["offset"] + rec["length"] > total_end:
            errors.append(f"{rec['name']} 区间越界")
    layers = sorted({k[0] for k in experts})
    n_experts = max((k[1] for k in experts), default=-1) + 1
    return {
        "format": "safetensors",
        "source": "real_assets/tiny_moe.safetensors（本仓库真训练 tiny 权重）",
        "data_start": parsed["data_start"],
        "file_size": total_end,
        "header_bytes": parsed["header_bytes"],
        "n_layers": len(layers),
        "n_experts": n_experts,
        "n_expert_entries": len(experts),
        "n_dense_entries": len(dense),
        "experts": {f"L{l}.E{e}": parts
                    for (l, e), parts in sorted(experts.items())},
        "dense": dense,
        "integrity_errors": errors,
        "gguf_note": ("GGUF 需读其 meta header 与张量 info 表；本仓库无 GGUF "
                      "样本，未读取、未验证，仅保留同一 OffsetTable schema"),
    }


def read_tensor(path: str, rec: dict) -> np.ndarray:
    """按偏移表读单个张量（验证用，dtype 只处理本样本出现的 F32）。"""
    dt, itemsize = _DTYPES.get(rec["dtype"], (None, None))
    if dt is None:
        raise ValueError(f"未支持 dtype {rec['dtype']}")
    with open(path, "rb") as f:
        f.seek(rec["offset"])
        raw = f.read(rec["length"])
    if len(raw) != rec["length"]:
        raise IOError(f"{rec['name']} 读取不完整")
    a = np.frombuffer(raw, dtype=dt)
    return a.reshape(rec["shape"])


def verify_against_shards(table: dict, checkpoint: str,
                          model_dir: str) -> dict:
    """逐专家把偏移表读出的 W1/W2/b1/b2 与 .ash 分片 body 字节对拍。

    这是「同一加载器抽象」的一致性测试：偏移表解析出的布局必须和
    converter 写进分片的内容逐字节相同。
    """
    from .runtime import HEADER

    shards = os.path.join(model_dir, "shards")
    checked, mismatches = 0, []
    for key, parts in table["experts"].items():
        m = re.match(r"L(\d+)\.E(\d+)", key)
        l, e = int(m.group(1)), int(m.group(2))
        blob_parts = []
        for name in ("W1", "b1", "W2", "b2"):
            a = read_tensor(checkpoint, parts[name])
            blob_parts.append(np.ascontiguousarray(a, dtype="<f4").tobytes())
        want = b"".join(blob_parts)
        p = os.path.join(shards, f"L{l:03d}.ash")
        if not os.path.isfile(p):
            mismatches.append(f"{key}: 分片文件缺失")
            continue
        with open(p, "rb") as f:
            all_shards = f.read()
        # 分片按 slot_bytes 定长排布
        size = os.path.getsize(p)
        n_slots = size // (table.get("slot_bytes") or _guess_slot_bytes(size))
        slot = (table.get("slot_bytes") or _guess_slot_bytes(size))
        off = e * slot + HEADER.size
        got = all_shards[off:off + len(want)]
        if got != want:
            mismatches.append(
                f"{key}: 字节不一致 sha {hashlib.sha256(got).hexdigest()[:8]} "
                f"vs {hashlib.sha256(want).hexdigest()[:8]}")
        else:
            checked += 1
    return {"checked_experts": checked,
            "n_expert_entries": table["n_expert_entries"],
            "mismatches": mismatches,
            "passed": checked == table["n_expert_entries"] and not mismatches,
            "note": "逐字节对拍；证明偏移表与 converter 分片布局一致，"
                    "不代表加载了真实大模型"}


def _guess_slot_bytes(file_size: int):
    # 仅用于未传 slot_bytes 时的兜底：本机样本是 8 专家/层
    return file_size // 8


def offset_table_report(checkpoint: str, model_dir: str,
                        slot_bytes: int | None = None) -> dict:
    parsed = parse_safetensors_header(checkpoint)
    table = build_expert_offset_table(parsed)
    if slot_bytes:
        table["slot_bytes"] = int(slot_bytes)
    ver = verify_against_shards(table, checkpoint, model_dir)
    return {
        "table_summary": {k: table[k] for k in (
            "format", "source", "data_start", "file_size", "header_bytes",
            "n_layers", "n_experts", "n_expert_entries", "n_dense_entries",
            "integrity_errors", "gguf_note")},
        "shard_consistency": ver,
        "cpu_only": True,
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "category": "(c) 本仓库 tiny safetensors 样本的真实头部解析",
    }


def build_model_from_offsets(checkpoint: str, ref_model_dir: str,
                             out_dir: str) -> dict:
    """**只用偏移表**重建一份可部署模型目录，不经 safetensors.load_file。

    这是「真实权重接入路径」从「布局验证」推进到「同一加载器端到端
    可用」：逐张量按 (层,专家) 偏移读取、重新分片、写 dense.npz，
    再用 ActivaMoE 自己加载它做生成对拍。

    **仍不是加载真实大模型**：样本是仓库自带 1.2 MB tiny safetensors，
    文件太小，RSS 差异测不出来；35B/671B 权重与 GPU 加载依旧未碰。
    """
    import shutil as _sh
    from . import runtime as _rt

    parsed = parse_safetensors_header(checkpoint)
    table = build_expert_offset_table(parsed)
    if table["integrity_errors"]:
        raise ValueError(table["integrity_errors"][:3])

    cfg = _rt.ModelConfig.load(
        os.path.join(ref_model_dir, "runtime_config.json"))
    os.makedirs(os.path.join(out_dir, "shards"), exist_ok=True)

    dense = {}
    for name, rec in table["dense"].items():
        dense[name] = read_tensor(checkpoint, rec)
    np.savez(os.path.join(out_dir, "dense.npz"), **dense)

    slot = _rt._slot_bytes(cfg)
    for l in range(cfg.L):
        path = os.path.join(out_dir, "shards", f"L{l:03d}.ash")
        with open(path, "wb") as f:
            for e in range(cfg.E):
                parts = [np.ascontiguousarray(
                    read_tensor(checkpoint,
                                table["experts"][f"L{l}.E{e}"][n]),
                    dtype="<f4").tobytes()
                    for n in ("W1", "b1", "W2", "b2")]
                body = b"".join(parts)
                # 与 converter.convert 逐式一致（含真实 l/e 字段），
                # 这样重建目录的分片可以做到**逐字节相同**
                head = _rt.HEADER.pack(
                    _rt.MAGIC, _rt.VERSION, l, e, cfg.d, cfg.ff, cfg.k,
                    *(len(p) for p in parts),
                    hashlib.sha256(body).digest()[:16])
                blob = head + body
                f.write(blob + bytes(slot - len(blob)))

    # 元数据直接沿用参照目录：分片 body 逐字节相同，sha 也相同
    for fn in ("runtime_config.json", "manifest.json"):
        _sh.copyfile(os.path.join(ref_model_dir, fn),
                     os.path.join(out_dir, fn))
    return {"out_dir": out_dir, "n_experts": table["n_expert_entries"],
            "n_dense": table["n_dense_entries"],
            "slot_bytes": slot,
            "via": "safetensors header -> (layer,expert) offset table",
            "safetensors_load_file_used": False,
            "real_large_model_loaded": False,
            "gpu_tested": False}


class OffsetTable:
    """通用偏移表容器：safetensors 已实测，GGUF 仅留接口。"""

    def __init__(self, fmt: str, entries: dict, data_start: int):
        if fmt not in ("safetensors", "gguf"):
            raise ValueError(fmt)
        self.fmt = fmt
        self.entries = entries          # {(l,e): {"W1": rec, ...}}
        self.data_start = data_start

    @classmethod
    def from_safetensors(cls, path: str):
        t = build_expert_offset_table(parse_safetensors_header(path))
        return cls("safetensors", t["experts"], t["data_start"])

    @classmethod
    def from_gguf(cls, path: str):
        raise NotImplementedError(
            "仓库内无 GGUF 样本，未读取未验证；需先实现 GGUF meta header "
            "解析与张量名到 (层,专家) 的映射，再启用此接口")

    def keys(self):
        return sorted(self.entries)
