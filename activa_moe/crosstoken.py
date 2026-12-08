"""修复第 0 层瓶颈：跨 token 预取 vs 首层静态常驻。

第 22 章定位出 L0 未命中率恒为最高（57%），原因是没有任何前置层能为它
发起跨层预取。这里给出两条真正可实现的路线，并各自量化代价：

1. CrossTokenPreRouter：用 token t **末层的真实路由结果**预测 token t+1
   第 0 层的激活集合。自回归相邻 token 同域、路由高度重叠，因此末层 ids
   里含有关于下一 token 首层的信息。实现上完全复用现有 pending/staging
   机制——在 L(L-1) 层把预测写入 ``pending=[(0, e)]``，下一 token 的
   ``layer(0)`` 开头会自然消费，零侵入 Engine 主循环。

2. FirstLayerPinPolicy：把第 0 层 top-N 热专家预装进槽位池并给高保留分，
   等效「静态常驻」。不额外占显存，但挤占动态槽位，是真实取舍。

另给 OracleCross 上界：直接注入下一 token 真实首层 ids，作为尺子而非方案。

关键账目说明：pending 里的专家在**下一层 layer 开头**才真正 ``_read`` 产生
I/O；序列末尾未消费的 pending 不产生任何搬运，因此冷层 I/O 账目天然闭合，
不需要特殊结算。猜错的 (0, e) 会在下一 token 的 L1 被 ``clear_layer(0)``
计入作废字节，与层内预取同口径。
"""
from __future__ import annotations

import numpy as np

from .engine import ActivaPolicy, Engine
from .router import PreRouter


# ---------------------------------------------------------------- 跨 token 预测器
class CrossTokenPreRouter:
    """末层激活 → 下一 token 首层激活 的稀疏转移先验。

    与层内 PreRouter 同构（每源专家保留 top-K 目标），但训练对是
    ``(trace[t].layers[-1].ids → trace[t+1].layers[0].ids)``。
    不依赖权重数值，只依赖路由轨迹，因此可离线蒸馏、在线增量更新。
    """

    TOP_K = 16

    def __init__(self, cfg, top_k: int = 16, max_extra: int | None = None):
        self.cfg = cfg
        self.K = top_k
        self.max_extra = (cfg.prefetch_max_extra if max_extra is None
                          else max_extra)
        self.top_idx = np.zeros((cfg.experts, self.K), dtype=np.int32)
        self.top_val = np.zeros((cfg.experts, self.K), dtype=np.float32)
        self.bias = np.zeros(cfg.experts, dtype=np.float32)
        self.fitted = False

    def fit(self, trace):
        counts = {}
        for t in range(len(trace) - 1):
            a_ids, a_g = (trace[t]["layers"][-1][1],
                          trace[t]["layers"][-1][2])
            b_ids, b_g = (trace[t + 1]["layers"][0][1],
                          trace[t + 1]["layers"][0][2])
            for a, ga in zip(a_ids, a_g):
                a = int(a)
                row = counts.setdefault(a, {})
                for b, gb in zip(b_ids, b_g):
                    b = int(b)
                    row[b] = row.get(b, 0.0) + float(ga) * float(gb)
                self.bias[b_ids.astype(int)] += b_g
        for a, row in counts.items():
            items = sorted(row.items(), key=lambda kv: -kv[1])[: self.K]
            for j, (b, v) in enumerate(items):
                self.top_idx[a, j] = b
                self.top_val[a, j] = v
        self.bias /= (self.bias.sum() + 1e-9)
        self.fitted = True
        return self

    def predict_first(self, last_ids, last_gates=None, tau=None,
                      max_extra=None):
        """返回下一 token 第 0 层的候选专家列表（按置信度累积裁剪）。"""
        c = self.cfg
        tau = c.prefetch_tau if tau is None else tau
        max_extra = self.max_extra if max_extra is None else max_extra
        cur = np.asarray(last_ids, dtype=int)
        w = (np.asarray(last_gates, dtype=float) if last_gates is not None
             else np.ones(len(cur)))
        w = w / (w.sum() + 1e-9)
        idx = self.top_idx[cur].reshape(-1)
        val = self.top_val[cur].reshape(-1)
        weights = np.repeat(w, self.K) * val
        score = np.bincount(idx, weights=weights, minlength=c.experts)
        score = score / (score.sum() + 1e-9) + 0.05 * self.bias
        p = score / (score.sum() + 1e-9)
        order = np.argsort(-p)
        out, cum = [], 0.0
        limit = c.topk + max_extra
        for e in order:
            out.append(int(e))
            cum += float(p[e])
            if len(out) >= c.topk and cum >= tau:
                break
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def recall(pred, true_ids):
        return len(set(int(e) for e in pred)
                   & set(int(i) for i in true_ids)) / max(len(true_ids), 1)


# ---------------------------------------------------------------- 策略
class CrossTokenActivaPolicy(ActivaPolicy):
    """在最后一层发起「下一 token 首层」预取，复用现有 pending/staging。"""

    name = "ActivaMoE + 跨token首层预取"

    def __init__(self, cfg, store, prerouter=None, cross_router=None,
                 cross_budget_scale=1.0, oracle_first=False,
                 cross_mode="persist", **kw):
        super().__init__(cfg, store, prerouter=prerouter, **kw)
        self.cross_router = cross_router
        self.cross_budget_scale = cross_budget_scale
        self.oracle_first = oracle_first
        self.cross_mode = cross_mode
        self._oracle_ids = None
        self._first_ids = []
        self.cross_pred_total = 0
        self.cross_pred_used = 0

    def set_cross_oracle(self, ids):
        self._oracle_ids = [int(e) for e in ids]

    def layer(self, l, ids, gates, h, pred_next=None):
        if l == 0:
            # 第 0 层真实激活：对下一 token 首层而言是最强的时间局部性信号
            self._first_ids = [int(e) for e in ids]
        out = super().layer(l, ids, gates, h, pred_next)
        if l != self.cfg.layers - 1 or not self.use_prefetch:
            return out
        if self.oracle_first:
            pred0 = self._oracle_ids
            self._oracle_ids = None
        elif self.cross_mode == "persist":
            # 极简方案：相邻 token 首层激活高度重叠，直接沿用本 token 首层
            pred0 = list(self._first_ids)
        elif self.cross_mode == "transfer" and self.cross_router is not None:
            pred0 = self.cross_router.predict_first(ids, gates)
        elif self.cross_mode == "hybrid" and self.cross_router is not None:
            pred0 = list(self._first_ids)
            for e in self.cross_router.predict_first(ids, gates):
                if int(e) not in pred0:
                    pred0.append(int(e))
        else:
            return out
        if not pred0:
            return out
        cand = [int(e) for e in pred0 if not self.pool.has(0, int(e))]
        # 与层内预取共享同一预算口径；末层没有层内预取，因此这里不叠加
        budget = int(self._budget_bytes() * self.cross_budget_scale)
        kept = []
        for e in cand:
            if budget >= self.cfg.expert_bytes:
                kept.append(e)
                budget -= self.cfg.expert_bytes
            else:
                break
        self.cross_pred_total += len(kept)
        self.pending = [(0, e) for e in kept]
        self.predicted = {(0, e) for e in kept}
        return out


class FirstLayerPinPolicy(ActivaPolicy):
    """把第 0 层 top-N 热专家预装进槽位池，给高保留分（软 pin）。

    显存不变（仍是 8 槽/层），但 N 个槽被静态占用，动态重映射只剩
    8-N 个可用槽——这是「静态常驻」路线的真实代价。
    """

    name = "ActivaMoE + 首层静态常驻"

    def __init__(self, cfg, store, prerouter=None, hot_first=None,
                 pin_n: int = 4, **kw):
        super().__init__(cfg, store, prerouter=prerouter, **kw)
        if not hot_first:
            return
        for eid in hot_first[:pin_n]:
            eid = int(eid)
            tensors, _ = self._read(0, eid, "f16")
            self.pool.put(0, eid, tensors, "f16")
            s = self.pool.index.get((0, eid))
            if s is not None:
                self.pool.slots[0][s].score = 1e6   # 软保护，仍可被显式淘汰
        self.pin_n = min(pin_n, len(hot_first))


# ---------------------------------------------------------------- 采集
def first_layer_hot(trace, cfg, n=None):
    """从训练轨迹统计第 0 层最热的专家（离线、无泄漏）。"""
    freq = np.zeros(cfg.experts)
    for tok in trace:
        for e in tok["layers"][0][1]:
            freq[int(e)] += 1
    order = np.argsort(-freq)
    return order[: (n or cfg.slots_per_layer)].tolist()


def collect_l0(cfg, bb, store, pr, train, ev,
               pin_ns=(1, 2, 4, 6, 8),
               scales=(0.25, 0.5, 0.75, 1.0, 1.5)):
    """主线：基线 / 静态 pin 两档 / 三种跨 token 模式 / 预算扫描 / oracle 尺子。"""
    cross = CrossTokenPreRouter(cfg).fit(train)
    hot0 = first_layer_hot(train, cfg)
    hot0_oracle = first_layer_hot(ev, cfg)   # 用评测分布作弊校准的上界
    eng = Engine(cfg, bb, store, pr)

    def r_of(p):
        return eng.replay(ev, p)

    base = r_of(ActivaPolicy(cfg, store, prerouter=pr))

    # 静态常驻：离线热专家 vs 同分布作弊校准
    pins, pins_oracle = [], []
    for n in pin_ns:
        pins.append({"n": n, "r": r_of(FirstLayerPinPolicy(
            cfg, store, prerouter=pr, hot_first=hot0, pin_n=n))})
        pins_oracle.append({"n": n, "r": r_of(FirstLayerPinPolicy(
            cfg, store, prerouter=pr, hot_first=hot0_oracle, pin_n=n))})

    # 三种跨 token 预测来源，固定预算
    modes = {}
    for mode in ("transfer", "persist", "hybrid"):
        p = CrossTokenActivaPolicy(cfg, store, prerouter=pr,
                                   cross_router=cross, cross_mode=mode)
        modes[mode] = r_of(p)

    # 最优模式的预算扫描
    best_mode = max(modes, key=lambda m: modes[m].tokens_per_s_timeline)
    cps = []
    for s in scales:
        p = CrossTokenActivaPolicy(cfg, store, prerouter=pr,
                                   cross_router=cross,
                                   cross_budget_scale=s,
                                   cross_mode=best_mode)
        cps.append({"scale": s, "r": r_of(p)})

    # oracle 尺子：注入下一 token 真实首层 ids
    oracle_eng = Engine(cfg, bb, store, pr)
    op = CrossTokenActivaPolicy(cfg, store, prerouter=pr,
                                oracle_first=True)
    oracle_r = _replay_with_oracle(oracle_eng, op, ev)

    # 预测源本身的召回（在评测轨迹上，纯预测质量，不含缓存效应）
    recalls = {m: [] for m in ("transfer", "persist", "hybrid")}
    overlap_first, overlap_last = [], []
    for t in range(len(ev) - 1):
        true0 = ev[t + 1]["layers"][0][1]
        prev0 = ev[t]["layers"][0][1]
        last = ev[t]["layers"][-1][1]
        tf = cross.predict_first(last)
        recalls["transfer"].append(CrossTokenPreRouter.recall(tf, true0))
        recalls["persist"].append(CrossTokenPreRouter.recall(prev0, true0))
        hy = list(dict.fromkeys(list(prev0) + [int(e) for e in tf]))
        recalls["hybrid"].append(CrossTokenPreRouter.recall(hy, true0))
        overlap_first.append(CrossTokenPreRouter.recall(prev0, true0))
        overlap_last.append(CrossTokenPreRouter.recall(last, true0))
    recalls = {m: float(np.mean(v)) for m, v in recalls.items()}

    best_cp = max(cps, key=lambda x: x["r"].tokens_per_s_timeline)
    return {
        "base": base, "pins": pins, "pins_oracle": pins_oracle,
        "modes": modes, "best_mode": best_mode, "cps": cps,
        "oracle": oracle_r, "best_cross": best_cp,
        "best_pin": max(pins, key=lambda x: x["r"].tokens_per_s_timeline),
        "best_pin_oracle": max(pins_oracle,
                               key=lambda x: x["r"].tokens_per_s_timeline),
        "hot0": hot0, "cross": cross, "recalls": recalls,
        "overlap_first": float(np.mean(overlap_first)),
        "overlap_last": float(np.mean(overlap_last)),
        "scale_list": list(scales), "pin_list": list(pin_ns),
    }


def locality_sweep(cfg, bb, store, pr, blocks=(1, 2, 3, 5, 8, 12, 20),
                   n_tokens: int = 40, seed: int = 4242):
    """按域块长度扫描：跨 token 预取的收益依赖负载的时间局部性。

    block=1 表示每步随机换域（无时间局部性），block 越大同域连续 token
    越多。这个扫描回答「方案什么时候有效、什么时候无效」，并给出翻转点。
    """
    from .router import generate_trace
    from .stats import _domain_seq
    from .engine import ActivaPolicy
    rows = []
    for b in blocks:
        train_seq = _domain_seq(bb.domains, n_tokens, seed + b, block=b)
        ev_seq = _domain_seq(bb.domains, n_tokens, seed + 1000 + b, block=b)
        train = generate_trace(bb, store, n_tokens, train_seq)
        ev = generate_trace(bb, store, n_tokens, ev_seq)
        pr_b = PreRouter(cfg).fit(train)
        cross = CrossTokenPreRouter(cfg).fit(train)
        eng = Engine(cfg, bb, store, pr_b)
        L, k = cfg.layers, cfg.topk

        def l0(r):
            a = np.asarray(r.per_layer_hits, float)[
                : len(ev) * L].reshape(len(ev), L).mean(0)
            return 1 - a[0] / k

        base = eng.replay(ev, ActivaPolicy(cfg, store, prerouter=pr_b))
        out = {"block": b, "base": base}
        for m in ("persist", "transfer", "hybrid"):
            p = CrossTokenActivaPolicy(cfg, store, prerouter=pr_b,
                                       cross_router=cross, cross_mode=m)
            out[m] = eng.replay(ev, p)
        # 相邻 token 首层激活重叠率（负载本身的局部性）
        ov = []
        for t in range(len(ev) - 1):
            ov.append(CrossTokenPreRouter.recall(
                ev[t]["layers"][0][1], ev[t + 1]["layers"][0][1]))
        rows.append({
            "block": b,
            "overlap": float(np.mean(ov)),
            "base_l0": l0(base),
            "l0": {m: l0(out[m]) for m in ("persist", "transfer", "hybrid")},
            "tps": {m: out[m].tokens_per_s_timeline
                    for m in ("persist", "transfer", "hybrid")},
            "base_tps": base.tokens_per_s_timeline,
            "io": {m: out[m].io_mb_per_token
                   for m in ("persist", "transfer", "hybrid")},
            "base_io": base.io_mb_per_token,
        })
    return rows


def _replay_with_oracle(eng, policy, ev):
    """在末层把下一 token 真实首层 ids 注入策略（不现实的上界尺子）。"""
    cfg = eng.cfg
    from .engine import Result
    from .timeline import LayerDemand
    res = Result(policy.name, policy.resident_bytes())
    for ti, tok in enumerate(ev):
        policy.begin_token()
        res.tokens += 1
        demands = []
        for l, (h, ids, gates) in enumerate(tok["layers"]):
            if l == cfg.layers - 1 and ti + 1 < len(ev):
                policy.set_cross_oracle(ev[ti + 1]["layers"][0][1])
            pred = eng.predict_next(l, h, ids, gates)
            out = policy.layer(l, ids, gates, h, pred)
            res.requests += len(ids)
            res.hits += out.hits
            res.prefetch_hits += out.prefetch_hits
            res.sync_io_bytes += out.sync_bytes
            res.cold_io_bytes += out.sync_bytes + out.prefetch_bytes
            res.wasted_bytes += out.wasted_bytes
            res.stall_ms += out.stall_ms
            res.compute_ms += cfg.compute_ms_per_layer
            res.hbm_ms += cfg.hbm_ms(cfg.topk * cfg.expert_bytes)
            res.per_layer_sync.append(out.sync_bytes)
            res.per_layer_pf.append(out.prefetch_bytes)
            res.per_layer_hits.append(out.hits)
            res.per_layer_waste.append(out.wasted_bytes)
            demands.append(LayerDemand(out.sync_bytes, out.prefetch_bytes,
                                       cfg.compute_ms_per_layer, f"L{l}"))
            if pred is not None and l + 1 < len(tok["layers"]):
                res.recall_sum += PreRouter.recall(
                    pred, tok["layers"][l + 1][1])
                res.recall_n += 1
        tl = eng.timeline.simulate(demands)
        res.timeline_stall_ms += tl.stall_ms
        res.timeline_wall_ms += tl.wall_ms
        res.late_ratio += tl.late_ratio
        if hasattr(policy, "observe"):
            policy.observe(tl)
        if getattr(policy, "controller", None) is not None:
            res.budget_history.append(policy.controller.bytes)
    res.late_ratio /= max(res.tokens, 1)
    return res
