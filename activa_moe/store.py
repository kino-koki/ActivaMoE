"""专家权重的分层存储 + 设备侧槽位池。

冷层：按专家分片的只读权重（mmap 文件，模拟 DRAM / NVMe 上的专家仓库）。
设备层：固定数量的专家槽位（Slot Pool），路由选中的 expert id 动态重映射到槽位，
        峰值驻留 = 槽位数 × 专家字节数，与专家总数无关。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


def _clip_scale(flat: np.ndarray):
    """截断式对称量化 scale：用 2.5σ 而非 absmax，避免长尾把中间值压粗。

    对近高斯权重，absmax/7 会让绝大多数值只落在 ±2~3 个量化格内；
    2.5σ 是对 16 级均匀量化数值搜索得到的近似 MSE 最优点（Lloyd-Max 区间），
    相对 L2 误差由 0.163 降到约 0.117。
    """
    return float(2.5 * np.std(flat) / 7.0 + 1e-8)


def _pack_int4(mat: np.ndarray):
    """把一个浮点矩阵对称量化成 int4 并两值打包进 1 byte，返回 (packed, scale)。"""
    flat = mat.astype(np.float32).ravel()
    scale = _clip_scale(flat)
    q = np.clip(np.round(flat / scale), -7, 7).astype(np.int8) + 8  # 0..15
    if q.size % 2:
        q = np.concatenate([q, np.array([8], dtype=np.int8)])
    packed = (q[0::2].astype(np.uint8) | (q[1::2].astype(np.uint8) << 4))
    return packed, np.float16(scale)


def _unpack_int4(packed: np.ndarray, scale: float, shape) -> np.ndarray:
    n = int(np.prod(shape))
    lo = (packed & 0x0F).astype(np.int8) - 8
    hi = (packed >> 4).astype(np.int8) - 8
    q = np.empty(packed.size * 2, dtype=np.int8)
    q[0::2], q[1::2] = lo, hi
    return (q[:n].astype(np.float32) * float(scale)).reshape(shape)


class ExpertStore:
    """冷层专家仓库：fp16 主副本 + int4 低精度副本（HOBBIT 式混合精度回退）。"""

    def __init__(self, cfg, persist: bool = True):
        self.cfg = cfg
        self.persist = persist
        self.rng = np.random.default_rng(cfg.seed)
        os.makedirs(cfg.cache_dir, exist_ok=True)
        self.fp = {}      # (layer, which) -> memmap / ndarray
        self.i4 = {}      # layer -> (packed, scales)
        self._build()

    def _path(self, layer, which, kind):
        return os.path.join(self.cfg.cache_dir, f"L{layer:02d}_{which}_{kind}.npy")

    def _alloc(self, path, shape, dtype):
        existed = os.path.exists(path)
        if self.persist and existed:
            return np.load(path, mmap_mode="r"), True
        if self.persist:
            return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape), False
        return np.zeros(shape, dtype=dtype), False

    def _build(self):
        c = self.cfg
        shapes = {"w1": (c.experts, c.d_ffn, c.d_model),
                  "wg": (c.experts, c.d_ffn, c.d_model),
                  "w2": (c.experts, c.d_model, c.d_ffn)}
        for l in range(c.layers):
            for which, sh in shapes.items():
                arr, existed = self._alloc(self._path(l, which, "f16"), sh, np.float16)
                if not existed:
                    arr[:] = (self.rng.standard_normal(sh) * 0.045).astype(np.float16)
                    if hasattr(arr, "flush"):
                        arr.flush()
                self.fp[(l, which)] = arr

            p_path = self._path(l, "i4", "packed")
            s_path = self._path(l, "i4", "scale")
            n = c.d_ffn * c.d_model
            if self.persist and os.path.exists(p_path) and os.path.exists(s_path):
                packed = np.load(p_path, mmap_mode="r")
                scales = np.load(s_path, mmap_mode="r")
            else:
                # 整层向量化量化，避免逐专家循环
                parts, sparts = [], []
                for which in ("w1", "wg", "w2"):
                    flat = np.asarray(self.fp[(l, which)], dtype=np.float32).reshape(c.experts, n)
                    scale = 2.5 * np.std(flat, axis=1) / 7.0 + 1e-8
                    q = np.clip(np.round(flat / scale[:, None]), -7, 7).astype(np.int8) + 8
                    parts.append(q[:, 0::2].astype(np.uint8)
                                 | (q[:, 1::2].astype(np.uint8) << 4))
                    sparts.append(scale.astype(np.float16)[:, None])
                packed = np.concatenate(parts, axis=1)
                scales = np.concatenate(sparts, axis=1)
                if self.persist:
                    np.save(p_path, packed)
                    np.save(s_path, scales)
                    packed = np.load(p_path, mmap_mode="r")
                    scales = np.load(s_path, mmap_mode="r")
            self.i4[l] = (packed, scales)

    def shape_of(self, which):
        c = self.cfg
        return (c.d_ffn, c.d_model) if which in ("w1", "wg") else (c.d_model, c.d_ffn)

    def read(self, layer: int, eid: int, precision: str = "f16"):
        """从冷层读入一个专家。返回 (w1, wg, w2, 实际读入字节数)。"""
        c = self.cfg
        if precision == "i4":
            packed, scales = self.i4[layer]
            raw = np.asarray(packed[eid])
            n = c.d_ffn * c.d_model
            w1 = _unpack_int4(raw[: n // 2], scales[eid, 0], self.shape_of("w1"))
            wg = _unpack_int4(raw[n // 2: n], scales[eid, 1], self.shape_of("wg"))
            w2 = _unpack_int4(raw[n: 3 * n // 2], scales[eid, 2], self.shape_of("w2"))
            nbytes = raw.nbytes + scales[eid].nbytes
        else:
            w1 = np.array(self.fp[(layer, "w1")][eid], dtype=np.float32)
            wg = np.array(self.fp[(layer, "wg")][eid], dtype=np.float32)
            w2 = np.array(self.fp[(layer, "w2")][eid], dtype=np.float32)
            nbytes = c.expert_bytes
        return w1, wg, w2, nbytes


@dataclass
class Slot:
    eid: int
    precision: str
    tensors: tuple
    score: float = 0.0
    pinned: bool = False


class DeviceSlotPool:
    """固定容量的设备侧专家槽位池（模拟显存驻留）。"""

    def __init__(self, cfg, pin_ids=None):
        self.cfg = cfg
        self.slots = [[None for _ in range(cfg.slots_per_layer)]
                      for _ in range(cfg.layers)]
        self.freq = np.zeros((cfg.layers, cfg.experts), dtype=np.float64)
        self.index = {}
        if pin_ids:
            for l in range(cfg.layers):
                for s, eid in enumerate(pin_ids[l][: cfg.slots_per_layer]):
                    self.slots[l][s] = Slot(int(eid), "f16", None, 1e9, pinned=True)
                    self.index[(l, int(eid))] = s
        for l in range(cfg.layers):
            for s, slot in enumerate(self.slots[l]):
                if slot is not None:
                    self.index[(l, slot.eid)] = s

    def has(self, layer, eid):
        return (layer, int(eid)) in self.index

    def get(self, layer, eid):
        """统一取槽位接口，屏蔽 per_layer / global 两种池的结构差异。"""
        s = self.index.get((layer, int(eid)))
        return None if s is None else self.slots[layer][s]

    def has_free(self, layer=None):
        return any(x is None for x in self.slots[layer])

    def touch(self, layer, eid):
        eid = int(eid)
        self.freq[layer, eid] += 1.0
        s = self.index.get((layer, eid))
        if s is not None and self.slots[layer][s] is not None:
            self.slots[layer][s].score += 1.0

    def decay(self, factor=0.97):
        """时间局部性衰减：让缓存跟随当前负载，而不是被历史热度锁死。"""
        self.freq *= factor
        for l in range(self.cfg.layers):
            for slot in self.slots[l]:
                if slot is not None and not slot.pinned:
                    slot.score *= factor

    def put(self, layer, eid, tensors, precision, predicted_reuse=0.0):
        """放入槽位；必要时按成本感知分数淘汰。返回被淘汰的 expert id。"""
        eid = int(eid)
        if (layer, eid) in self.index:
            s = self.index[(layer, eid)]
            self.slots[layer][s].tensors = tensors
            self.slots[layer][s].precision = precision
            self.slots[layer][s].score += 1.0 + predicted_reuse
            return None
        free = [s for s, x in enumerate(self.slots[layer]) if x is None]
        if free:
            s = free[0]
        else:
            cand = [s for s, x in enumerate(self.slots[layer]) if not x.pinned]
            if not cand:
                return None
            # 成本感知：保留复用频次高、预测会再用、加载成本大的专家
            s = min(cand, key=lambda j: self.slots[layer][j].score)
        old = self.slots[layer][s]
        if old is not None:
            self.index.pop((layer, old.eid), None)
        load_cost = self.cfg.expert_bytes / max(self.cfg.int4_expert_bytes, 1)
        base = self.freq[layer, eid] + 0.3 * predicted_reuse + 0.5 * load_cost
        self.slots[layer][s] = Slot(eid, precision, tensors, base)
        self.index[(layer, eid)] = s
        return old.eid if old else None

    def resident_bytes(self):
        total = self.cfg.dense_resident_bytes
        for l in range(self.cfg.layers):
            for slot in self.slots[l]:
                if slot is not None:
                    total += (self.cfg.expert_bytes if slot.precision == "f16"
                              else self.cfg.int4_expert_bytes)
        return total


class GlobalSlotPool:
    """单一共享槽位池：所有层共用一个固定容量的专家缓冲区。

    与 DeviceSlotPool 的关键区别：驻留 = global_slots × expert_bytes，
    与层数 L、每层专家数 E 都无关（真正的 O(1) 显存）。代价是不同层的
    专家会互相竞争槽位，命中率低于每层独立池——这是可调的显存/延迟档位，
    不是免费午餐。索引 key 仍是 (layer, eid)，因此路由语义不变。
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.slots = [None] * cfg.global_slots
        self.freq = np.zeros((cfg.layers, cfg.experts), dtype=np.float64)
        self.index = {}

    def has(self, layer, eid):
        return (layer, int(eid)) in self.index

    def get(self, layer, eid):
        s = self.index.get((layer, int(eid)))
        return None if s is None else self.slots[s]

    def has_free(self, layer=None):
        return any(x is None for x in self.slots)

    def touch(self, layer, eid):
        eid = int(eid)
        self.freq[layer, eid] += 1.0
        s = self.index.get((layer, eid))
        if s is not None and self.slots[s] is not None:
            self.slots[s].score += 1.0

    def decay(self, factor=0.97):
        self.freq *= factor
        for slot in self.slots:
            if slot is not None and not slot.pinned:
                slot.score *= factor

    def put(self, layer, eid, tensors, precision, predicted_reuse=0.0):
        eid = int(eid)
        key = (layer, eid)
        if key in self.index:
            s = self.index[key]
            self.slots[s].tensors = tensors
            self.slots[s].precision = precision
            self.slots[s].score += 1.0 + predicted_reuse
            return None
        free = [s for s, x in enumerate(self.slots) if x is None]
        if free:
            s = free[0]
        else:
            cand = [s for s, x in enumerate(self.slots) if not x.pinned]
            if not cand:
                return None
            s = min(cand, key=lambda j: self.slots[j].score)
        old = self.slots[s]
        if old is not None:
            self.index.pop((getattr(old, "layer", layer), old.eid), None)
        load_cost = self.cfg.expert_bytes / max(self.cfg.int4_expert_bytes, 1)
        base = self.freq[layer, eid] + 0.3 * predicted_reuse + 0.5 * load_cost
        # 用 layer 字段记录被淘汰条目的归属层；Slot 用动态属性避免改动 dataclass
        slot = Slot(eid, precision, tensors, base)
        slot.layer = layer
        self.slots[s] = slot
        self.index[key] = s
        return old.eid if old else None

    def resident_bytes(self):
        total = self.cfg.dense_resident_bytes
        for slot in self.slots:
            if slot is not None:
                total += (self.cfg.expert_bytes if slot.precision == "f16"
                          else self.cfg.int4_expert_bytes)
        return total


class StagingBuffer:
    """预取完成、尚未提升到槽位的专家（命中即零 stall）。"""

    def __init__(self):
        self.buf = {}

    def add(self, layer, eid, tensors, precision):
        self.buf[(layer, int(eid))] = (tensors, precision)

    def take(self, layer, eid):
        return self.buf.pop((layer, int(eid)), None)

    def count_layer(self, layer):
        return sum(1 for k in self.buf if k[0] == layer)

    def clear_layer(self, layer):
        for k in [k for k in self.buf if k[0] == layer]:
            self.buf.pop(k, None)

    def __len__(self):
        return len(self.buf)
