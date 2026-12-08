"""机制级基线矩阵：把已知路线的核心思想各自实现成可回放策略。

目的不是「跑赢稻草人」，而是把每条公开路线单独复现出来，在同一条路由轨迹、
同一显存预算下做一一对比，看组合设计是否真的推进了帕累托前沿。

对应关系（按核心机制，非逐行复刻）：
  LayerSplit      llama.cpp --n-gpu-layers / --n-cpu-moe 整层切分
  LRUCache        通用按需缓存（Fiddler / 早期 expert offload）
  StaticHotPin    按离线热度 pin 热专家（Spark / Unsloth 式校准）
  HOBBITLike      混合精度专家缓存 + 固定预取
  ProMoELike      预门控/跨层预测 + 固定 top-k 主动缓存
  SMoELike        缓存未命中时用功能相近的已缓存专家替换（近似计算）
  OD-MoELike      完全无缓存、按需加载用完即卸 + 高精度预测器（给 oracle 上界）
  ActivaMoE       本框架：动态重映射 + 置信度预取 + AIMD 预算 + 衰减淘汰 + int4 回退
"""
from __future__ import annotations

import numpy as np

from .engine import LayerOutcome, Policy
from .store import DeviceSlotPool


class LayerSplitPolicy(Policy):
    """整层切分：前 gpu_layers 层全部专家常驻，其余层按需读。"""

    name = "整层切分 (layer split)"

    def __init__(self, cfg, store, gpu_layers=1, **kw):
        super().__init__(cfg, store)
        self.gpu_layers = gpu_layers

    def resident_bytes(self):
        c = self.cfg
        return (c.dense_resident_bytes
                + self.gpu_layers * c.experts * c.expert_bytes
                + (c.layers - self.gpu_layers) * c.topk * c.expert_bytes)

    def layer(self, l, ids, gates, h, pred_next=None):
        if l < self.gpu_layers:
            return LayerOutcome([None] * len(ids), len(ids), 0, 0, 0, 0, 0.0)
        sync = 0
        tensors = []
        for eid in ids:
            w, nb = self._read(l, eid)
            tensors.append(w)
            sync += nb
        return LayerOutcome(tensors, 0, 0, sync, 0, 0, self.cfg.io_ms(sync))


class LRUCachePolicy(Policy):
    """纯 LRU 缓存：命中即用，未命中同步读，不做任何预测。"""

    name = "纯 LRU 缓存 (no prefetch)"

    def __init__(self, cfg, store, **kw):
        super().__init__(cfg, store)
        self.pool = DeviceSlotPool(cfg)

    def layer(self, l, ids, gates, h, pred_next=None):
        tensors, sync, hits = [], 0, 0
        for eid in ids:
            if self.pool.has(l, eid):
                self.pool.touch(l, eid)
                tensors.append(None)
                hits += 1
            else:
                w, nb = self._read(l, eid)
                self.pool.put(l, eid, w, "f16")
                tensors.append(w)
                sync += nb
        return LayerOutcome(tensors, hits, 0, sync, 0, 0, self.cfg.io_ms(sync))


class HOBBITLikePolicy(Policy):
    """混合精度专家缓存：低重要性 miss 走 int4，固定 top-k 跨层预取。"""

    name = "HOBBIT 式 (混合精度缓存)"

    def __init__(self, cfg, store, prerouter=None, **kw):
        super().__init__(cfg, store, prerouter)
        self.window = cfg.prefetch_window_ms

    def layer(self, l, ids, gates, h, pred_next=None):
        if not self.use_prefetch:
            pred_next = None
        pf_bytes, wasted, pf_stall = 0, 0, 0.0
        if self.pending:
            budget_ms = self.window
            for (pl, eid) in self.pending:
                w, nb = self._read(pl, eid)
                cost = self.cfg.io_ms(nb)
                pf_bytes += nb
                if budget_ms >= cost:
                    self.staging.add(pl, eid, w, "f16")
                    budget_ms -= cost
                else:
                    wasted += nb
            pf_stall = max(0.0, self.cfg.io_ms(pf_bytes) - self.window)
        self.pending = []
        if l > 0:
            self.staging.clear_layer(l - 1)

        med = float(np.median(gates))
        tensors, sync, hits, pf_hits = [], 0, 0, 0
        for eid, gate in zip(ids, gates):
            eid = int(eid)
            if self.pool.has(l, eid):
                self.pool.touch(l, eid)
                tensors.append(None)
                hits += 1
                continue
            got = self.staging.take(l, eid)
            if got is not None:
                self.pool.put(l, eid, got[0], got[1])
                tensors.append(got[0])
                pf_hits += 1
                hits += 1
                continue
            prec = "i4" if float(gate) < med else "f16"
            w, nb = self._read(l, eid, prec)
            self.pool.put(l, eid, w, prec)
            tensors.append(w)
            sync += nb
        self.predicted = set()
        if pred_next is not None and l + 1 < self.cfg.layers:
            # 固定预算：始终取 top-k，不做置信度/带宽自适应
            cand = [int(e) for e in pred_next[: self.cfg.topk]
                    if not self.pool.has(l + 1, int(e))]
            self.pending = [(l + 1, e) for e in cand]
        return LayerOutcome(tensors, hits, pf_hits, sync, pf_bytes, wasted,
                            self.cfg.io_ms(sync) + pf_stall)


class ProMoELikePolicy(Policy):
    """预门控式主动缓存：跨层预测 + 固定预取集合，无混合精度、无预算控制。"""

    name = "ProMoE 式 (跨层预取)"

    def __init__(self, cfg, store, prerouter=None, **kw):
        super().__init__(cfg, store, prerouter)
        self.window = cfg.prefetch_window_ms

    def layer(self, l, ids, gates, h, pred_next=None):
        if not self.use_prefetch:
            pred_next = None
        pf_bytes, wasted, pf_stall = 0, 0, 0.0
        if self.pending:
            budget_ms = self.window
            for (pl, eid) in self.pending:
                w, nb = self._read(pl, eid)
                cost = self.cfg.io_ms(nb)
                pf_bytes += nb
                if budget_ms >= cost:
                    self.staging.add(pl, eid, w, "f16")
                    budget_ms -= cost
                else:
                    wasted += nb
            pf_stall = max(0.0, self.cfg.io_ms(pf_bytes) - self.window)
        self.pending = []
        if l > 0:
            self.staging.clear_layer(l - 1)
        tensors, sync, hits, pf_hits = [], 0, 0, 0
        for eid in ids:
            eid = int(eid)
            if self.pool.has(l, eid):
                self.pool.touch(l, eid)
                tensors.append(None)
                hits += 1
            else:
                got = self.staging.take(l, eid)
                if got is not None:
                    self.pool.put(l, eid, got[0], got[1])
                    tensors.append(got[0])
                    pf_hits += 1
                    hits += 1
                else:
                    w, nb = self._read(l, eid)
                    self.pool.put(l, eid, w, "f16")
                    tensors.append(w)
                    sync += nb
        if pred_next is not None and l + 1 < self.cfg.layers:
            self.pending = [(l + 1, int(e)) for e in pred_next
                            if not self.pool.has(l + 1, int(e))]
        return LayerOutcome(tensors, hits, pf_hits, sync, pf_bytes, wasted,
                            self.cfg.io_ms(sync) + pf_stall)


class SMoELikePolicy(Policy):
    """近似计算：未命中的低重要性专家用池中已缓存专家替换，直接不加载。

    记录替换率，供质量层讨论「省下的 stall 换走了多少精度」。
    """

    name = "SMoE 式 (专家替换)"

    def __init__(self, cfg, store, **kw):
        super().__init__(cfg, store)
        self.substitutions = 0

    def layer(self, l, ids, gates, h, pred_next=None):
        tensors, sync, hits = [], 0, 0
        med = float(np.median(gates))
        for eid, gate in zip(ids, gates):
            eid = int(eid)
            if self.pool.has(l, eid):
                self.pool.touch(l, eid)
                tensors.append(None)
                hits += 1
                continue
            cached = [k for k in self.pool.index
                      if k[0] == l and self.pool.slots[l][self.pool.index[k]] is not None]
            if float(gate) < med and cached:
                # 取一个已在槽位里的专家张量顶替（近似）
                c = cached[0]
                slot = self.pool.slots[l][self.pool.index[c]]
                tensors.append(slot.tensors if slot.tensors is not None
                               else self._read(l, int(c[1]))[0])
                self.substitutions += 1
                hits += 1
                continue
            w, nb = self._read(l, eid)
            self.pool.put(l, eid, w, "f16")
            tensors.append(w)
            sync += nb
        return LayerOutcome(tensors, hits, 0, sync, 0, 0, self.cfg.io_ms(sync))


class ODMoELikePolicy(Policy):
    """完全无缓存 + 按需加载用完即卸；预测器给 oracle 上界。

    即使预测 100% 准确，所有激活专家仍必须每步从冷层流过一次带宽，
    这量化了「无缓存设计」的结构性代价。
    """

    name = "OD-MoE 式 (无缓存/按需)"

    def __init__(self, cfg, store, **kw):
        super().__init__(cfg, store)
        self.pool = DeviceSlotPool(cfg)

    def layer(self, l, ids, gates, h, pred_next=None):
        tensors, sync, pf_hits = [], 0, 0
        # oracle 预测器：pred_next 即下一层真实激活集合，提前搬入暂存
        pf_bytes = 0
        if pred_next is not None and self.pending:
            for (pl, eid) in self.pending:
                w, nb = self._read(pl, eid)
                self.staging.add(pl, eid, w, "f16")
                pf_bytes += nb
        self.pending = []
        for eid in ids:
            got = self.staging.take(l, eid)
            if got is not None:
                tensors.append(got[0])
                pf_hits += 1
            else:
                w, nb = self._read(l, eid)
                tensors.append(w)
                sync += nb
        # 用完立即卸下：清空本层槽位
        for s in range(self.cfg.slots_per_layer):
            self.pool.slots[l][s] = None
        self.pool.index = {k: v for k, v in self.pool.index.items() if k[0] != l}
        if pred_next is not None and l + 1 < self.cfg.layers:
            self.pending = [(l + 1, int(e)) for e in pred_next]
        return LayerOutcome(tensors, 0, pf_hits, sync, pf_bytes, 0,
                            self.cfg.io_ms(sync))


MECHANISM_MATRIX = [
    # 名称, 动态重映射, 预取, 自适应预算, 混合精度, 近似计算, 请求编排
    ("全量常驻", "—", "—", "—", "—", "—", "—"),
    ("整层切分", "—", "—", "—", "—", "—", "—"),
    ("静态热缓存", "—", "—", "—", "—", "—", "—"),
    ("纯 LRU 缓存", "✓", "—", "—", "—", "—", "—"),
    ("ProMoE 式", "✓", "✓", "—", "—", "—", "—"),
    ("HOBBIT 式", "✓", "✓", "—", "✓", "—", "—"),
    ("SMoE 式", "✓", "—", "—", "—", "✓", "—"),
    ("OD-MoE 式(oracle)", "—", "✓", "—", "—", "—", "—"),
    ("OD-MoE 式(真实预测)", "—", "✓", "—", "—", "—", "—"),
    ("ActivaMoE", "✓", "✓", "✓", "✓", "可选", "✓"),
]
