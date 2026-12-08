"""真实权重接入层：把框架与具体模型的张量命名解耦。

推理框架的调度逻辑只依赖 `read(layer, eid, precision)`；接入真实 MoE 时
真正要改的是「HF/GGUF 张量名 → (层, 专家, 矩阵)」的映射与分片读取。
本模块提供三种主流 MoE 的命名模板、safetensors 风格 manifest，以及
可执行的按名读取（定位到 .npy 分片中的字节偏移），并验证读取结果
与内存中的原始权重逐元素一致。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import numpy as np

# 我们的专家是 SwiGLU: w1=up, wg=gate, w2=down
TEMPLATES = {
    "qwen3_moe": {
        "w1": "model.layers.{l}.mlp.experts.{e}.up_proj.weight",
        "wg": "model.layers.{l}.mlp.experts.{e}.gate_proj.weight",
        "w2": "model.layers.{l}.mlp.experts.{e}.down_proj.weight",
    },
    "mixtral": {
        "w1": "model.layers.{l}.block_sparse_moe.experts.{e}.w3.weight",
        "wg": "model.layers.{l}.block_sparse_moe.experts.{e}.w1.weight",
        "w2": "model.layers.{l}.block_sparse_moe.experts.{e}.w2.weight",
    },
    "deepseek_v3": {
        "w1": "model.layers.{l}.mlp.experts.{e}.up_proj.weight",
        "wg": "model.layers.{l}.mlp.experts.{e}.gate_proj.weight",
        "w2": "model.layers.{l}.mlp.experts.{e}.down_proj.weight",
    },
}

# 三种模板共用的反向解析：捕获 layer / expert 与末尾的矩阵名
_PATTERNS = {
    "qwen3_moe": re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(up_proj|gate_proj|down_proj)\.weight$"),
    "mixtral": re.compile(r"^model\.layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.weight$"),
    "deepseek_v3": re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(up_proj|gate_proj|down_proj)\.weight$"),
}
_REVERSE = {
    "qwen3_moe": {"up_proj": "w1", "gate_proj": "wg", "down_proj": "w2"},
    "mixtral": {"w3": "w1", "w1": "wg", "w2": "w2"},
    "deepseek_v3": {"up_proj": "w1", "gate_proj": "wg", "down_proj": "w2"},
}


@dataclass
class TensorMeta:
    key: str
    layer: int
    expert: int
    which: str
    shape: tuple
    dtype: str
    nbytes: int
    shard: str
    offset: int


class HFNameMap:
    def __init__(self, template: str = "qwen3_moe"):
        if template not in TEMPLATES:
            raise ValueError(f"未知模板 {template}，可选 {list(TEMPLATES)}")
        self.template = template
        self.tpl = TEMPLATES[template]

    def key(self, layer: int, expert: int, which: str) -> str:
        return self.tpl[which].format(l=layer, e=expert)

    def parse(self, key: str):
        m = _PATTERNS[self.template].match(key)
        if m is None:
            raise KeyError(f"无法解析张量名: {key}")
        l, e, w = int(m.group(1)), int(m.group(2)), m.group(3)
        return l, e, _REVERSE[self.template][w]


class MappedShardStore:
    """按 HF 张量名读取专家权重的真实分片存储。

    不复制 576 MiB 权重：manifest 记录每个张量在原始 .npy 分片里的
    (文件, 偏移, 形状, dtype)，读取时 mmap 定位到对应行。
    """

    def __init__(self, cfg, store, template: str = "qwen3_moe"):
        self.cfg = cfg
        self.store = store
        self.namemap = HFNameMap(template)
        self.meta = {}
        self._build_meta()

    def _shard_path(self, l, which):
        return os.path.join(self.cfg.cache_dir, f"L{l:02d}_{which}_f16.npy")

    def _build_meta(self):
        c = self.cfg
        for l in range(c.layers):
            for which in ("w1", "wg", "w2"):
                shape = self.store.shape_of(which)
                per = int(np.prod(shape)) * c.fp16_bytes_per_param
                shard = self._shard_path(l, which)
                for e in range(c.experts):
                    key = self.namemap.key(l, e, which)
                    self.meta[key] = TensorMeta(
                        key=key, layer=l, expert=e, which=which,
                        shape=shape, dtype="float16", nbytes=per,
                        shard=shard, offset=e * per)

    def read_by_key(self, key: str) -> np.ndarray:
        m = self.meta[key]
        arr = np.load(m.shard, mmap_mode="r")
        # 按字节偏移定位该专家的行（等价于 safetensors header + mmap slice）
        row = m.offset // m.nbytes
        return np.array(arr[row], dtype=np.float32)

    def read(self, layer, eid, precision="f16"):
        """与 ExpertStore 同签名，可直接替换进任何 Policy / Engine。"""
        if precision == "i4":
            return self.store.read(layer, eid, "i4")
        w1 = self.read_by_key(self.namemap.key(layer, eid, "w1"))
        wg = self.read_by_key(self.namemap.key(layer, eid, "wg"))
        w2 = self.read_by_key(self.namemap.key(layer, eid, "w2"))
        return w1, wg, w2, self.cfg.expert_bytes

    def resident_bytes(self):
        return self.cfg.dense_resident_bytes + self.cfg.slot_bytes

    def export_manifest(self, path: str) -> dict:
        header = {
            "format": "activa-moe/sharded-manifest-v1",
            "template": self.namemap.template,
            "model": {
                "layers": self.cfg.layers, "experts": self.cfg.experts,
                "d_model": self.cfg.d_model, "d_ffn": self.cfg.d_ffn,
            },
            "tensors": {
                k: {"shape": list(v.shape), "dtype": v.dtype,
                    "nbytes": v.nbytes, "shard": os.path.basename(v.shard),
                    "offset": v.offset}
                for k, v in self.meta.items()
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(header, f, ensure_ascii=False)
        return header


def verify_manifest(store, mapped, header, sample_keys=None, seed=0):
    """按 manifest 随机读若干张量，与原始 ExpertStore 逐元素比对。"""
    rng = np.random.default_rng(seed)
    keys = sample_keys or rng.choice(list(header["tensors"].keys()),
                                     size=12, replace=False).tolist()
    errs = []
    for key in keys:
        l, e, which = mapped.namemap.parse(key)
        got = mapped.read_by_key(key)
        ref = np.array(store.fp[(l, which)][e], dtype=np.float32)
        errs.append(float(np.max(np.abs(got - ref))))
    return {
        "checked": len(keys),
        "max_abs_error": float(max(errs)),
        "bit_identical": all(e == 0.0 for e in errs),
        "keys": keys,
    }
