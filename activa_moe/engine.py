"""推理引擎：策略回放、真实自回归前向、局部性感知调度。

核心抽象 Policy：每一种加载/缓存/预取策略实现同一个 layer() 接口，
引擎在完全相同的路由轨迹上回放它们，保证对比公平。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .router import PreRouter, _norm
from .store import DeviceSlotPool, GlobalSlotPool, StagingBuffer
from .timeline import AdaptiveBudgetController, LayerDemand, Timeline


@dataclass
class LayerOutcome:
    tensors: list
    hits: int
    prefetch_hits: int
    sync_bytes: int
    prefetch_bytes: int
    wasted_bytes: int
    stall_ms: float


@dataclass
class Result:
    name: str
    resident_bytes: int
    tokens: int = 0
    requests: int = 0
    hits: int = 0
    prefetch_hits: int = 0
    cold_io_bytes: int = 0
    sync_io_bytes: int = 0
    wasted_bytes: int = 0
    stall_ms: float = 0.0
    compute_ms: float = 0.0
    hbm_ms: float = 0.0
    recall_sum: float = 0.0
    recall_n: int = 0
    timeline_stall_ms: float = 0.0
    timeline_wall_ms: float = 0.0
    late_ratio: float = 0.0
    per_layer_sync: list = field(default_factory=list)
    per_layer_pf: list = field(default_factory=list)
    per_layer_hits: list = field(default_factory=list)
    per_layer_waste: list = field(default_factory=list)
    budget_history: list = field(default_factory=list)

    @property
    def timeline_stall_per_token(self):
        return self.timeline_stall_ms / max(self.tokens, 1)

    @property
    def hit_rate(self):
        return self.hits / max(self.requests, 1)

    @property
    def prefetch_hit_rate(self):
        return self.prefetch_hits / max(self.requests, 1)

    @property
    def io_mb_per_token(self):
        return self.cold_io_bytes / 1024 / 1024 / max(self.tokens, 1)

    @property
    def sync_io_mb_per_token(self):
        return self.sync_io_bytes / 1024 / 1024 / max(self.tokens, 1)

    @property
    def stall_ms_per_token(self):
        return self.stall_ms / max(self.tokens, 1)

    @property
    def total_ms_per_token(self):
        return (self.compute_ms + self.hbm_ms + self.stall_ms) / max(self.tokens, 1)

    @property
    def tokens_per_s(self):
        return 1000.0 / max(self.total_ms_per_token, 1e-9)

    @property
    def tokens_per_s_timeline(self):
        """用双流时间线调度出的 stall 计算吞吐（比解析式更保守）。"""
        wall = self.compute_ms + self.hbm_ms + self.timeline_stall_ms
        return self.tokens / max(wall, 1e-9) * 1e3

    @property
    def recall(self):
        return self.recall_sum / max(self.recall_n, 1)


class Policy:
    name = "policy"
    needs_tensors = True

    def __init__(self, cfg, store, prerouter=None, slot_scope=None, **kw):
        self.cfg = cfg
        self.store = store
        self.prerouter = prerouter
        scope = slot_scope if slot_scope is not None else getattr(cfg, "slot_scope", "per_layer")
        self.slot_scope = scope
        self.pool = (GlobalSlotPool(cfg) if scope == "global"
                     else DeviceSlotPool(cfg))
        self.staging = StagingBuffer()
        self.pending = []
        self.predicted = set()
        self.use_prefetch = prerouter is not None

    def begin_token(self):
        pass

    def resident_bytes(self):
        # 槽位池是预分配的固定张量缓冲，按满载预算计（保守口径）
        return self.cfg.dense_resident_bytes + self.cfg.slot_bytes

    def _read(self, l, eid, precision="f16"):
        w1, wg, w2, nb = self.store.read(l, int(eid), precision)
        return (w1, wg, w2), nb

    def resolve(self, l, eid):
        """返回槽位里实际驻留的张量（含其精度），而非默认假设 fp16。

        命中缓存时若槽位存的是 int4 副本，前向就必须用那份副本，
        否则「近似计算」会在缓存命中处悄悄变回精确计算，导致输出不一致。
        """
        pool = getattr(self, "pool", None)
        if pool is None or not pool.has(l, int(eid)):
            return None
        slot = pool.get(l, int(eid))
        return None if slot is None else slot.tensors

    def layer(self, l, ids, gates, h, pred_next=None):
        raise NotImplementedError


class AllResident(Policy):
    """对照 A：全部专家常驻显存（传统全量加载）。"""
    name = "全量常驻 (load all experts)"
    needs_tensors = False

    def resident_bytes(self):
        return self.cfg.all_expert_bytes + self.cfg.dense_resident_bytes

    def layer(self, l, ids, gates, h, pred_next=None):
        return LayerOutcome([None] * len(ids), len(ids), 0, 0, 0, 0, 0.0)


class NaiveOnDemand(Policy):
    """对照 B：纯按需加载，用完即卸，无缓存无预取（驻留理论最低，stall 最高）。"""
    name = "朴素按需 (no cache / no prefetch)"
    needs_tensors = True

    def resident_bytes(self):
        return (self.cfg.layers * self.cfg.topk * self.cfg.expert_bytes
                + self.cfg.dense_resident_bytes)

    def layer(self, l, ids, gates, h, pred_next=None):
        tensors, sync = [], 0
        for eid in ids:
            w, nb = self._read(l, eid)
            tensors.append(w)
            sync += nb
        return LayerOutcome(tensors, 0, 0, sync, 0, 0, self.cfg.io_ms(sync))


class StaticHotCache(Policy):
    """对照 C：静态热专家 pin + 其余同步读（llama.cpp 式按层/热度切分）。"""
    name = "静态热缓存 (static hot pin)"

    def __init__(self, cfg, store, hot_ids=None, **kw):
        super().__init__(cfg, store)
        self.pool = DeviceSlotPool(cfg, pin_ids=hot_ids)

    def layer(self, l, ids, gates, h, pred_next=None):
        tensors, sync, hits = [], 0, 0
        for eid in ids:
            if self.pool.has(l, eid):
                self.pool.touch(l, eid)
                hits += 1
                tensors.append(None)
            else:
                w, nb = self._read(l, eid)
                tensors.append(w)
                sync += nb
        return LayerOutcome(tensors, hits, 0, sync, 0, 0, self.cfg.io_ms(sync))


class PrefetchOnly(Policy):
    """消融：只加跨层预取 + 固定 LRU，无混合精度、无成本感知淘汰。"""
    name = "仅预取+LRU (single-technique)"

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
            wasted += self.staging.count_layer(l - 1) * self.cfg.expert_bytes
            self.staging.clear_layer(l - 1)

        tensors, sync, hits, pf_hits = [], 0, 0, 0
        for eid in ids:
            if self.pool.has(l, eid):
                self.pool.touch(l, eid)
                hits += 1
                tensors.append(None)
            else:
                got = self.staging.take(l, eid)
                if got is not None:
                    w, prec = got
                    self.pool.put(l, eid, w, prec)
                    pf_hits += 1
                    hits += 1
                    tensors.append(w)
                else:
                    w, nb = self._read(l, eid)
                    self.pool.put(l, eid, w, "f16")
                    sync += nb
                    tensors.append(w)
        self.predicted = set()
        if pred_next is not None and l + 1 < self.cfg.layers:
            self.pending = [(l + 1, int(e)) for e in pred_next
                            if not self.pool.has(l + 1, int(e))]
            self.predicted = {(l + 1, int(e)) for e in pred_next}
        return LayerOutcome(tensors, hits, pf_hits, sync, pf_bytes, wasted,
                            self.cfg.io_ms(sync) + pf_stall)


class ActivaPolicy(Policy):
    """本框架全栈：动态槽位重映射 + 置信度预取 + 带宽自适应预算
    + 时间衰减成本淘汰 + 混合精度冷回退。"""
    name = "ActivaMoE (全栈)"

    def __init__(self, cfg, store, prerouter=None, mixed_precision=True,
                 cost_aware=True, adaptive_budget=True, i4_fraction=0.5,
                 aimd=True, dynamic_remap=True, **kw):
        super().__init__(cfg, store, prerouter,
                         slot_scope=kw.pop("slot_scope", None))
        self.mixed_precision = mixed_precision
        self.cost_aware = cost_aware
        self.adaptive_budget = adaptive_budget
        self.dynamic_remap = dynamic_remap
        self.i4_fraction = i4_fraction
        self.window = cfg.prefetch_window_ms
        self.controller = (AdaptiveBudgetController(cfg)
                           if (adaptive_budget and aimd) else None)

    def _put(self, l, eid, w, prec, reuse=0.0):
        """统一写入口：dynamic_remap=False 时槽位填满即冻结（退化成静态缓存）。

        关闭重映射后，只有「已有空位」或「该专家已在池中」才写入，
        因此池内容不再随负载变化——用于消融实验隔离该机制的贡献。
        """
        if (not self.dynamic_remap and not self.pool.has(l, int(eid))
                and not self.pool.has_free(l)):
            return
        self.pool.put(l, int(eid), w, prec, reuse)

    @property
    def exact_mode(self):
        """精确模式：关闭混合精度回退，输出与全量常驻逐 token 一致。"""
        return not self.mixed_precision

    def begin_token(self):
        if self.cost_aware:
            self.pool.decay()

    def observe(self, timeline):
        """接收上一 decode step 的双流时间线反馈，闭环调整预取预算。"""
        if self.controller is not None:
            self.controller.observe(timeline)

    def _budget_bytes(self):
        if self.controller is not None:
            return self.controller.bytes
        return self.window * self.cfg.bw_gbs * 1e9 / 1e3 * self.cfg.aimd_init_scale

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
            wasted += self.staging.count_layer(l - 1) * self.cfg.expert_bytes
            self.staging.clear_layer(l - 1)

        # i4 覆盖比例 r：按 gate 排序取最低的 floor(r·k) 个专家，
        # 避免 gates 有重复值时分位数阈值把比例漂移掉。
        n_low = int(np.floor(len(gates) * self.i4_fraction))
        low_ids = set(int(e) for e in np.asarray(ids)[np.argsort(gates)[:n_low]]) \
            if n_low > 0 else set()
        tensors, sync, hits, pf_hits = [], 0, 0, 0
        for eid, gate in zip(ids, gates):
            eid = int(eid)
            if self.pool.has(l, eid):
                self.pool.touch(l, eid)
                hits += 1
                tensors.append(None)
                continue
            got = self.staging.take(l, eid)
            if got is not None:
                w, prec = got
                reuse = 1.0 if ((l, eid) in self.predicted and self.cost_aware) else 0.0
                self._put(l, eid, w, prec, reuse)
                pf_hits += 1
                hits += 1
                tensors.append(w)
                continue
            # 低重要性 expert 走 int4 冷回退：减少 4x 搬运字节
            prec = "i4" if (self.mixed_precision and eid in low_ids) else "f16"
            w, nb = self._read(l, eid, prec)
            self._put(l, eid, w, prec,
                      1.0 if ((l, eid) in self.predicted and self.cost_aware) else 0.0)
            sync += nb
            tensors.append(w)

        self.predicted = set()
        if pred_next is not None and l + 1 < self.cfg.layers:
            cand = [int(e) for e in pred_next
                    if not self.pool.has(l + 1, int(e))]
            if self.adaptive_budget:
                budget = self._budget_bytes()
                kept = []
                for e in cand:
                    cost = self.cfg.expert_bytes
                    if budget >= cost:
                        kept.append(e)
                        budget -= cost
                    else:
                        break
                cand = kept
            self.pending = [(l + 1, e) for e in cand]
            self.predicted = {(l + 1, e) for e in cand}
        return LayerOutcome(tensors, hits, pf_hits, sync, pf_bytes, wasted,
                            self.cfg.io_ms(sync) + pf_stall)


class Engine:
    def __init__(self, cfg, backbone, store, prerouter=None, oracle=False):
        self.cfg = cfg
        self.backbone = backbone
        self.store = store
        self.prerouter = prerouter
        self.oracle = oracle
        self.timeline = Timeline(cfg)

    def predict_next(self, l, h, ids=None, gates=None):
        if self.oracle:
            return None            # 由 replay 直接注入真实下一层 ids
        if self.prerouter is None or l + 1 >= self.cfg.layers or ids is None:
            return None
        return self.prerouter.predict(l, ids, gates)

    def replay(self, trace, policy) -> Result:
        """在固定路由轨迹上回放策略，同时解析统计与双流时间线调度。

        每个 token 结束后把时间线反馈给策略（AIMD 闭环），因此预取预算
        是运行时学出来的，不是写死的超参数。
        """
        c = self.cfg
        r = Result(policy.name, policy.resident_bytes())
        for tok in trace:
            policy.begin_token()
            r.tokens += 1
            demands = []
            for l, (h, ids, gates) in enumerate(tok["layers"]):
                # 上一层的预测该结算了：真实激活已知，供在线校准使用
                if hasattr(policy, "on_actual"):
                    policy.on_actual(l, ids)
                pred = self.predict_next(l, h, ids, gates)
                if self.oracle and l + 1 < len(tok["layers"]):
                    pred = [int(e) for e in tok["layers"][l + 1][1]]
                out = policy.layer(l, ids, gates, h, pred)
                r.requests += len(ids)
                r.hits += out.hits
                r.prefetch_hits += out.prefetch_hits
                r.sync_io_bytes += out.sync_bytes
                r.cold_io_bytes += out.sync_bytes + out.prefetch_bytes
                r.wasted_bytes += out.wasted_bytes
                r.stall_ms += out.stall_ms
                r.compute_ms += c.compute_ms_per_layer
                r.hbm_ms += c.hbm_ms(c.topk * c.expert_bytes)
                r.per_layer_sync.append(out.sync_bytes)
                r.per_layer_pf.append(out.prefetch_bytes)
                r.per_layer_hits.append(out.hits)
                r.per_layer_waste.append(out.wasted_bytes)
                demands.append(LayerDemand(out.sync_bytes, out.prefetch_bytes,
                                           c.compute_ms_per_layer, f"L{l}"))
                if pred is not None and l + 1 < len(tok["layers"]):
                    r.recall_sum += PreRouter.recall(pred, tok["layers"][l + 1][1])
                    r.recall_n += 1
            tl = self.timeline.simulate(demands)
            r.timeline_stall_ms += tl.stall_ms
            r.timeline_wall_ms += tl.wall_ms
            r.late_ratio += tl.late_ratio
            if hasattr(policy, "observe"):
                policy.observe(tl)
            if getattr(policy, "controller", None) is not None:
                r.budget_history.append(policy.controller.bytes)
        r.late_ratio /= max(r.tokens, 1)
        return r

    def generate(self, policy, n_tokens: int, domain_seq, prompt_token: int = 0,
                 return_states: bool = False):
        """真实自回归前向：策略真的决定每个专家从哪一层存储被取用。

        return_states=True 时额外返回每步最终隐状态，用于质量漂移测量。
        """
        c, bb = self.cfg, self.backbone
        x = _norm(bb.embed[int(prompt_token)].copy())
        out_tokens, states = [], []
        for t in range(n_tokens):
            dom = domain_seq[t % len(domain_seq)]
            policy.begin_token()
            for l in range(c.layers):
                h = bb.attn(x, l)
                ids, gates = bb.route(l, h, dom)
                pred = self.predict_next(l, h, ids, gates)
                res = policy.layer(l, ids, gates, h, pred)
                y = np.zeros(c.d_model)
                for i, eid in enumerate(ids):
                    w = res.tensors[i]
                    if w is None:
                        w = policy.resolve(l, int(eid))
                    if w is None:
                        w1, wg, w2, _ = self.store.read(l, int(eid), "f16")
                        w = (w1, wg, w2)
                    w1, wg, w2 = w
                    y += bb.expert_apply(x, (w1, wg, w2), float(gates[i]))
                x = _norm(x + 0.5 * y)
            if return_states:
                states.append(x.copy())
            nxt = bb.next_token(x)
            out_tokens.append(nxt)
            x = _norm(bb.embed[nxt].copy() + 0.2 * x)
        return (out_tokens, states) if return_states else out_tokens


class LocalityScheduler:
    """请求级编排：按域把同域请求聚到同一 decode batch，
    抑制 batch 内激活专家并集膨胀（ELDR / Bevy 思路）。"""

    def __init__(self, backbone, seed=11):
        self.bb = backbone
        self.rng = np.random.default_rng(seed)

    def group(self, requests, batch_size):
        buckets = {}
        for r in requests:
            buckets.setdefault(r["domain"], []).append(r)
        groups = []
        for items in buckets.values():
            for i in range(0, len(items), batch_size):
                groups.append(items[i:i + batch_size])
        return [g for g in groups if g]

    def expert_union_ratio(self, batch, layer=0, samples=1):
        """估算一个 batch 在某层需要读取的去重专家数占全池比例。"""
        c = self.bb.cfg
        union = set()
        for req in batch:
            rrng = np.random.default_rng(int(req.get("seed", 0)) + layer)
            for _ in range(samples):
                h = _norm(rrng.normal(0, 1, c.d_model))
                ids, _ = self.bb.route(layer, h, req["domain"])
                union.update(int(i) for i in ids)
        return len(union) / c.experts, len(union)
