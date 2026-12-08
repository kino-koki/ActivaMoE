"""服务端 batched decode：把「局部性分组」从估算变成实测吞吐。

单请求 decode 是 memory-bound：每个专家权重只读一次服务一个 token。
批处理时，同一层的多个请求共享去重专家集合 U_l，权重只读一次却能服务
多个 token —— 这就是 prefill 比 decode 快、也是 MoE 服务端必须用
专家并行或请求编排的原因。

本模块真正回放一个 decode step：把 U_l 作为该层的加载需求交给策略，
用显式双流时间线算出 stall，再给出 tok/s 与「每 MiB 显存吞吐」。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .router import _norm
from .timeline import LayerDemand, Timeline


@dataclass
class BatchResult:
    mode: str
    policy: str
    batch: int
    resident_bytes: int
    total_tokens: int
    wall_ms: float
    stall_ms: float
    union_mean: float
    union_max: int
    hit_rate: float
    cold_io_mb: float
    chosen: str = ""

    @property
    def tokens_per_s(self):
        return self.total_tokens / max(self.wall_ms, 1e-9) * 1e3

    @property
    def tok_s_per_mib(self):
        return self.tokens_per_s / max(self.resident_bytes / 2**20, 1e-9)

    @property
    def efficiency(self):
        """相对全量常驻在同 batch 下的吞吐比例。"""
        return self._eff if hasattr(self, "_eff") else 0.0


def make_requests(bb, n: int, seed: int = 101, domain_skew: float = 0.0):
    """构造 n 个请求；domain_skew=0 为均匀混域，>0 时偏向少数域。"""
    rng = np.random.default_rng(seed)
    doms = bb.domains
    reqs = []
    for i in range(n):
        if domain_skew > 0:
            d = doms[int(rng.integers(0, max(2, len(doms) // 3)))]
        else:
            d = doms[int(rng.integers(0, len(doms)))]
        rrng = np.random.default_rng(seed * 1000 + i)
        layers = []
        for l in range(bb.cfg.layers):
            h = _norm(rrng.normal(0, 1, bb.cfg.d_model))
            ids, gates = bb.route(l, h, d)
            layers.append((h.copy(), ids.copy(), gates.copy()))
        reqs.append({"domain": d, "layers": layers, "seed": seed * 1000 + i})
    return reqs


class BatchEngine:
    def __init__(self, cfg, bb, store, prerouter=None, oracle=False):
        self.cfg = cfg
        self.bb = bb
        self.store = store
        self.prerouter = prerouter
        self.oracle = oracle
        self.timeline = Timeline(cfg)

    def _union(self, group, l):
        counts = {}
        h0 = None
        for r in group:
            h, ids, gates = r["layers"][l]
            if h0 is None:
                h0 = h
            for e in ids:
                counts[int(e)] = counts.get(int(e), 0) + 1
        ids = np.array(sorted(counts), dtype=int)
        # 重要性 = 该专家服务了多少请求；低重要性走 int4 回退
        gates = np.array([counts[int(e)] / len(group) for e in ids], dtype=float)
        return ids, gates, h0

    def _predict(self, l, group, ids, gates):
        if self.oracle:
            nxt = set()
            for r in group:
                nxt.update(int(e) for e in r["layers"][l + 1][1])
            return sorted(nxt)
        if self.prerouter is None or l + 1 >= self.cfg.layers:
            return None
        return self.prerouter.predict(l, ids, gates)

    def step(self, group, policy) -> BatchResult:
        """回放一个 decode step：group 内所有请求并行走完所有层。"""
        cfg = self.cfg
        B = len(group)
        demands = []
        hits = miss = 0
        io_bytes = 0
        union_sizes = []
        policy.begin_token()
        for l in range(cfg.layers):
            ids, gates, h = self._union(group, l)
            union_sizes.append(len(ids))
            pred = self._predict(l, group, ids, gates)
            out = policy.layer(l, ids, gates, h, pred)
            hits += out.hits
            miss += len(ids) - out.hits
            io_bytes += out.sync_bytes + out.prefetch_bytes
            demands.append(LayerDemand(
                sync_bytes=out.sync_bytes,
                prefetch_bytes=out.prefetch_bytes,
                compute_ms=cfg.compute_ms_layer(B, len(ids)),
                label=f"L{l}",
            ))
        tl = self.timeline.simulate(demands)
        return BatchResult(
            mode="", policy=policy.name, batch=B,
            resident_bytes=policy.resident_bytes(),
            total_tokens=B, wall_ms=tl.wall_ms, stall_ms=tl.stall_ms,
            union_mean=float(np.mean(union_sizes)),
            union_max=int(max(union_sizes)),
            hit_rate=hits / max(hits + miss, 1),
            cold_io_mb=io_bytes / 2**20,
        )

    def _groups(self, requests, gs):
        buckets = {}
        for r in requests:
            buckets.setdefault(r["domain"], []).append(r)
        groups = []
        for items in buckets.values():
            for i in range(0, len(items), gs):
                groups.append(items[i:i + gs])
        return [g for g in groups if g]

    def _estimate_wall(self, groups):
        """结构代价估算：步数 × 层数 × 计算 + 去重专家集合的冷层 I/O。

        用于运行时选编排方案，不依赖具体缓存状态，因此不会污染策略。
        分组会缩小并集（省 I/O）但增加步数（重复 attention），
        最优方案随带宽/算力比变化——窄带宽下倾向分组，宽带宽下倾向大 batch。
        """
        cfg = self.cfg
        wall = 0.0
        for g in groups:
            B = len(g)
            for l in range(cfg.layers):
                ids, _, _ = self._union(g, l)
                u = len(ids)
                miss = max(u - cfg.slots_per_layer, 0)
                wall += (cfg.compute_ms_layer(B, u)
                         + cfg.io_ms(miss * cfg.expert_bytes))
        return wall

    def plan(self, requests):
        """在若干编排方案里选结构代价最小者。"""
        B = len(requests)
        cands = [("random", [requests])]
        for gs in sorted({4, 8, 16, 32, max(B, 1)}):
            cands.append((f"locality:{gs}", self._groups(requests, gs)))
        scored = [(n, g, self._estimate_wall(g)) for n, g in cands if g]
        best = min(scored, key=lambda x: x[2])
        return best[0], best[1], [(n, round(c, 4)) for n, _, c in scored]

    def _candidates(self, requests):
        B = len(requests)
        cands = [("random", [requests])]
        for gs in sorted({4, 8, 16, 32, max(B, 1)}):
            g = self._groups(requests, gs)
            if g:
                cands.append((f"locality:{gs}", g))
        return cands

    def serve(self, requests, policy, mode="random", group_size=None,
              policy_factory=None):
        """服务整批请求。

        random   = 全批一个 decode step；
        locality = 同域分组多个 step；
        auto     = 试跑各候选方案，按实测 wall 选最优（推荐）。
                   传 policy_factory 可为每个候选创建干净的策略实例，
                   避免缓存状态在候选之间互相污染。
        """
        chosen = mode
        if mode == "locality":
            gs = group_size or max(1, len(requests) // max(len(set(
                r["domain"] for r in requests)), 1))
            groups = self._groups(requests, gs)
        elif mode == "auto":
            cands = self._candidates(requests)
            if policy_factory is not None:
                scored = []
                for name, groups in cands:
                    p = policy_factory()
                    scored.append((name, groups,
                                   sum(self.step(g, p).wall_ms for g in groups)))
                chosen, groups, _ = min(scored, key=lambda x: x[2])
                policy = policy_factory()
            else:
                chosen, groups, _ = self.plan(requests)
        else:
            groups = [requests]
        results = [self.step(g, policy) for g in groups if g]
        wall = sum(r.wall_ms for r in results)
        tokens = sum(r.total_tokens for r in results)
        stall = sum(r.stall_ms for r in results)
        io_mb = sum(r.cold_io_mb for r in results)
        agg = BatchResult(
            mode=mode, policy=policy.name, batch=len(requests),
            resident_bytes=policy.resident_bytes(),
            total_tokens=tokens, wall_ms=wall, stall_ms=stall,
            union_mean=float(np.mean([r.union_mean for r in results])),
            union_max=max(r.union_max for r in results),
            hit_rate=float(np.mean([r.hit_rate for r in results])),
            cold_io_mb=io_mb,
        )
        agg.chosen = chosen
        return agg, results


def batch_sweep(cfg, bb, store, prerouter, policies, batch_sizes,
                seed=101, make_policy=None):
    """扫 batch size，比较 random / locality 两种编排下的吞吐。"""
    rows = []
    for B in batch_sizes:
        reqs = make_requests(bb, B, seed=seed + B)
        for name, factory in policies:
            for mode in ("random", "locality"):
                p = factory()
                eng = BatchEngine(cfg, bb, store, prerouter)
                agg, _ = eng.serve(reqs, p, mode=mode)
                rows.append((B, name, mode, agg))
    return rows
