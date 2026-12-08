"""在线元控制器：把前 26 章的所有「适用条件」收进一个会自己选档的策略。

前面每一轮都在发现同一个模式的特例：
- 第 21 章：窄带宽下单独开预取反而更慢，预算控制才是前提；宽带宽下
  预算控制与 AIMD 完全空转。
- 第 18 章：宽带宽下可靠性门控让 stall 变差，压力档才改善。
- 第 24 章：跨 token 首层预取依赖路由时间自相关，无局部性时收益消失，
  甚至出现训练/评测泄漏造成的反向假象。
- 第 6 章：混合精度是最大单项贡献，但要精度就必须能一键关掉。

这些都是**条件性结论**，固定一套参数打天下必然在某些环境吃亏。本模块
把它们变成 6 个可切换档位，用「规则先验屏蔽明显不合适的档位 + 短窗口
bandit 按实测 stall 选档」做在线决策，不预知未来、不离线调参。

诚实边界：bandit 的奖励来自解析式时间线 stall，不是真实 GPU wall-clock；
离线 oracle 用完整评测轨迹枚举所有档位取最优，属于作弊上界，只作尺子。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .engine import (ActivaPolicy, Engine, LayerOutcome,
                     AdaptiveBudgetController)
from .router import PreRouter, generate_trace
from .stats import _domain_seq, sign_flip_test


# ---------------------------------------------------------------- 档位定义
PROFILES = {
    "bare": dict(intra=False, gate=None, cross=None, i4=False,
                 budget=False, aimd=False),
    "econ": dict(intra=True, gate=0.45, cross=None, i4=True,
                 budget=True, aimd=True),
    "default": dict(intra=True, gate=None, cross=None, i4=True,
                    budget=True, aimd=True),
    "cross": dict(intra=True, gate=None, cross="persist", i4=True,
                  budget=True, aimd=True),
    "full": dict(intra=True, gate=0.45, cross="persist", i4=True,
                 budget=True, aimd=True),
    "l0only": dict(intra=False, gate=None, cross="persist", i4=True,
                   budget=False, aimd=False),
    "exact_econ": dict(intra=True, gate=0.45, cross=None, i4=False,
                       budget=True, aimd=True),
    "exact_cross": dict(intra=True, gate=None, cross="persist", i4=False,
                        budget=True, aimd=True),
}
PROFILE_NAMES = list(PROFILES)
FIXED_BASELINES = ("bare", "default", "full")


def allowed_profiles(locality: float, exact_only: bool, bw: float | None = None):
    """规则先验把候选缩到 2–4 个，在线学习只在剩下的里面选。

    bw 是部署时已知的硬件参数（不是预知未来的轨迹信息），因此可以合法地
    用来分档：第 21 章显示宽带宽下预算/门控空转，第 18 章显示门控只在
    压力档改善。locality 是在线观测的路由时间自相关。

    这个先验的代价单独量化为「屏蔽代价」——若它屏蔽了真正最优的档位，
    oracle(全档位) 与 oracle(候选内) 的差会暴露出来。
    """
    if exact_only:
        cands = ["bare", "exact_econ", "exact_cross"]
    elif bw is not None and bw >= 5.0:
        # 第 21 章：宽带宽下预算/门控空转，预取候选远小于重叠窗口
        cands = ["default", "cross"]
    elif bw is not None and bw < 0.8:
        # 极窄带宽：预取必须先被预算/门控管住，否则比不预取还慢
        cands = ["econ", "l0only"]
    else:
        # 中等带宽：门控与全特性都有可能最优，保留三个
        cands = ["econ", "full", "default"]
    out = []
    for nm in cands:
        if locality < 0.35 and PROFILES[nm]["cross"] is not None:
            continue
        out.append(nm)
    return out or ["bare"]


# ---------------------------------------------------------------- 自适应策略
class MetaAdaptivePolicy(ActivaPolicy):
    """运行时可切换全部旋钮，槽位池/暂存区/可靠性统计跨档位连续继承。

    与「每窗口新建一个 policy」不同，这里切换只改属性，缓存不会清空——
    否则切档本身就是一次冷启动，奖励信号会被污染。
    """

    name = "ActivaMoE + 在线元控制器"

    def __init__(self, cfg, store, prerouter=None, window: int = 4,
                 epsilon: float = 0.0, alpha: float = 0.55,
                 exact_only: bool = False, init_profile: str | None = None,
                 warmup: int = 2, lock: bool = True, seed: int = 0, **kw):
        super().__init__(cfg, store, prerouter=prerouter, **kw)
        self.window = self.cfg.prefetch_window_ms  # 基类语义：预取重叠窗口
        self.decision_window = window
        self.epsilon = epsilon
        self.alpha = alpha
        self.exact_only = exact_only
        self.warmup = warmup
        self.lock = lock
        self._locked = False
        self._explore_n = None
        self.rng = np.random.default_rng(seed)
        # 乐观初始化：reward = -wall_ms 恒为负，q=0 的未试档位天然被优先
        # 探索，不需要额外 ε-greedy；试遍候选后自动收敛到最优。
        self.q = {nm: 0.0 for nm in PROFILE_NAMES}
        self.profile = init_profile
        self.profile_history = []
        self.allow_history = []
        self.locality_ewma = 0.5
        self._decisions = 0
        self._prev_first = None
        self._tok_since = 0
        self._win_stall = 0.0
        self._win_waste = 0
        self._win_sync = 0
        self._win_pf_hit = 0
        # 门控可靠性（按预测名次）
        self.gate_hit = np.full(cfg.topk + cfg.prefetch_max_extra + 2, 2.0)
        self.gate_miss = np.full_like(self.gate_hit, 2.0)
        self._last_pred = {}
        # 当前档位旋钮
        self.intra_prefetch = True
        self.gate = None
        self.cross_mode = None
        self.controller = None
        first = (init_profile or allowed_profiles(
            self.locality_ewma, exact_only, cfg.bw_gbs)[0])
        self._apply(first)

    # ------------------------------------------------------------ 档位切换
    def _apply(self, nm):
        p = PROFILES[nm]
        self.profile = nm
        self.intra_prefetch = bool(p["intra"])
        self.gate = p["gate"]
        self.cross_mode = p["cross"]
        self.mixed_precision = bool(p["i4"]) and not self.exact_only
        self.adaptive_budget = bool(p["budget"])
        self.controller = (AdaptiveBudgetController(self.cfg)
                           if (p["budget"] and p["aimd"]) else None)
        self.use_prefetch = bool(p["intra"] or p["cross"])

    def _decide(self):
        self._decisions += 1
        reward = -self._win_stall / max(self._tok_since, 1)
        a = self.alpha
        self.q[self.profile] = (1 - a) * self.q[self.profile] + a * reward
        allow = allowed_profiles(self.locality_ewma, self.exact_only,
                                 self.cfg.bw_gbs)
        if self._explore_n is None:
            self._explore_n = len(allow)
        # 前 warmup 个窗口不改档：等 locality_ewma 从初值收敛下来
        if self._decisions <= self.warmup:
            nxt = self.profile
        elif not self.lock:
            # 对照：全程自由切换（乐观 q + ε）。实测会持续抖动，用于量化
            # 「在线切档破坏缓存连续性」的代价。
            if self.rng.random() < self.epsilon:
                nxt = allow[int(self.rng.integers(0, len(allow)))]
            else:
                nxt = max(allow, key=lambda nm: self.q[nm])
        elif self._locked:
            nxt = self.profile
        elif self._decisions <= self.warmup + self._explore_n:
            # 一次性校准：按固定顺序把候选档位各跑一个窗口
            k = self._decisions - self.warmup - 1
            nxt = allow[k % len(allow)]
        else:
            nxt = max(allow, key=lambda nm: self.q[nm])
            self._locked = True
        if nxt != self.profile:
            self._apply(nxt)
        self.profile_history.append(nxt)
        self.allow_history.append(list(allow))
        self._win_stall = 0.0
        self._win_waste = 0
        self._win_sync = 0
        self._win_pf_hit = 0
        self._tok_since = 0

    def begin_token(self):
        if self.cost_aware:
            self.pool.decay()
        if self._tok_since >= self.decision_window:
            self._decide()
        self._tok_since += 1

    def observe(self, timeline):
        # 用 wall_ms 而非 stall_ms：吞吐信息与 stall 一致，但量级更稳定，
        # 便于跨档位比较奖励。
        self._win_stall += getattr(timeline, "wall_ms", 0.0)
        if self.controller is not None:
            self.controller.observe(timeline)

    # ------------------------------------------------------------ 门控
    def _gate(self, pred):
        if self.gate is None:
            return list(pred)
        rel = self.gate_hit / (self.gate_hit + self.gate_miss)
        return [e for r, e in enumerate(pred)
                if rel[min(r, len(rel) - 1)] >= self.gate]

    def _settle(self, l, ids):
        pred = self._last_pred.pop(l, None)
        if pred is None or self.gate is None:
            return
        true = set(int(i) for i in ids)
        for r, e in enumerate(pred):
            j = min(r, len(self.gate_hit) - 1)
            if int(e) in true:
                self.gate_hit[j] += 1.0
            else:
                self.gate_miss[j] += 1.0

    # ------------------------------------------------------------ 前向
    def layer(self, l, ids, gates, h, pred_next=None):
        c = self.cfg
        # 记录首层激活，用于估计路由时间局部性
        if l == 0:
            cur = [int(e) for e in ids]
            if self._prev_first is not None:
                ov = len(set(cur) & set(self._prev_first)) / max(len(cur), 1)
                self.locality_ewma = 0.7 * self.locality_ewma + 0.3 * ov
            self._prev_first = cur
        self._settle(l, ids)

        if not self.intra_prefetch:
            pred_next = None
        pf_bytes, wasted, pf_stall = 0, 0, 0.0
        if self.pending:
            budget_ms = self.window
            for (pl, eid) in self.pending:
                w, nb = self._read(pl, eid)
                cost = c.io_ms(nb)
                pf_bytes += nb
                if budget_ms >= cost:
                    self.staging.add(pl, eid, w, "f16")
                    budget_ms -= cost
                else:
                    wasted += nb
            pf_stall = max(0.0, c.io_ms(pf_bytes) - self.window)
        self.pending = []
        if l > 0:
            wasted += self.staging.count_layer(l - 1) * c.expert_bytes
            self.staging.clear_layer(l - 1)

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
            prec = "i4" if (self.mixed_precision and eid in low_ids) else "f16"
            w, nb = self._read(l, eid, prec)
            self._put(l, eid, w, prec,
                      1.0 if ((l, eid) in self.predicted and self.cost_aware) else 0.0)
            sync += nb
            tensors.append(w)

        self._win_waste += wasted
        self._win_sync += sync
        self._win_pf_hit += pf_hits

        # 层内预取候选
        self.predicted = set()
        if pred_next is not None and l + 1 < c.layers:
            cand_all = [int(e) for e in pred_next
                        if not self.pool.has(l + 1, int(e))]
            cand = self._gate(cand_all)
            if self.gate is not None:
                self._last_pred[l + 1] = list(cand_all)
            if self.adaptive_budget:
                budget = self._budget_bytes()
                kept = []
                for e in cand:
                    if budget >= c.expert_bytes:
                        kept.append(e)
                        budget -= c.expert_bytes
                    else:
                        break
                cand = kept
            self.pending = [(l + 1, e) for e in cand]
            self.predicted = {(l + 1, e) for e in cand}

        # 末层：跨 token 首层预取（覆盖同层 pending；末层本无层内预取）
        if l == c.layers - 1 and self.cross_mode is not None:
            pred0 = list(self._prev_first or [])
            cand0 = [int(e) for e in pred0 if not self.pool.has(0, int(e))]
            self.pending = [(0, e) for e in cand0]
            self.predicted = {(0, e) for e in cand0}

        return LayerOutcome(tensors, hits, pf_hits, sync, pf_bytes, wasted,
                            c.io_ms(sync) + pf_stall)


# ---------------------------------------------------------------- 固定档位策略
class FixedProfilePolicy(MetaAdaptivePolicy):
    """冻结在某个档位、不做在线决策的对照（其余代码路径完全一致）。"""

    name = "固定档位"

    def __init__(self, *a, profile="default", **kw):
        kw.setdefault("epsilon", 0.0)
        kw.setdefault("window", 10 ** 9)
        super().__init__(*a, init_profile=profile, **kw)
        self.name = f"固定 · {profile}"

    def _decide(self):
        pass


# ---------------------------------------------------------------- 环境构造
def _env_trace(cfg, bb, store, block, bw, n_tokens, seed, drift=False):
    from .config import Config
    c = replace(cfg, bw_pcie_gbs=bw, bw_ssd_gbs=bw)
    if drift:
        half = n_tokens // 2
        seq = ([bb.domains[0]] * half + [bb.domains[-1]] * (n_tokens - half))
    else:
        seq = _domain_seq(bb.domains, n_tokens, seed, block=block)
    train = generate_trace(bb, store, n_tokens,
                           _domain_seq(bb.domains, n_tokens, seed + 1,
                                       block=max(block, 2)))
    ev = generate_trace(bb, store, n_tokens, seq)
    pr = PreRouter(c).fit(train)
    return c, ev, pr


def _run(env, profile, meta=False, exact_only=False, lock=True):
    cfg, ev, pr = env
    store = _CACHE_STORE[0]
    eng = Engine(cfg, _CACHE_BB[0], store, pr)
    cls = MetaAdaptivePolicy if meta else FixedProfilePolicy
    kw = dict(exact_only=exact_only)
    if meta:
        kw.update(dict(window=4, epsilon=0.0, seed=17, lock=lock))
    else:
        kw["profile"] = profile
    p = cls(cfg, store, prerouter=pr, **kw)
    return eng.replay(ev, p), p


_CACHE_STORE = [None]
_CACHE_BB = [None]


def collect_meta(cfg, bb, store,
                 blocks=(1, 5, 20), bws=(0.5, 1.0, 2.4, 22.0),
                 n_tokens: int = 36, exact_only: bool = False):
    """多环境矩阵：固定档位 / 在线元控制器 / 离线作弊 oracle。"""
    _CACHE_STORE[0] = store
    _CACHE_BB[0] = bb
    rows = []
    for b in blocks:
        for bw in bws:
            for drift in ((False, True) if b == blocks[-1] else (False,)):
                env = _env_trace(cfg, bb, store, b, bw, n_tokens,
                                 seed=700 + b * 7 + int(bw * 10), drift=drift)
                c, ev, pr = env
                # 负载本身的相邻首层重叠率（只用于报告，不喂给 meta）
                ov = []
                for t in range(len(ev) - 1):
                    a = set(int(x) for x in ev[t]["layers"][0][1])
                    d = set(int(x) for x in ev[t + 1]["layers"][0][1])
                    ov.append(len(a & d) / max(len(d), 1))

                fixed = {}
                for nm in PROFILE_NAMES:
                    r, _ = _run(env, nm, exact_only=exact_only)
                    fixed[nm] = r
                meta_r, meta_p = _run(env, None, meta=True,
                                      exact_only=exact_only, lock=True)
                free_r, free_p = _run(env, None, meta=True,
                                      exact_only=exact_only, lock=False)
                sw = sum(a != b for a, b in zip(meta_p.profile_history,
                                                meta_p.profile_history[1:]))
                sw_free = sum(a != b for a, b in zip(free_p.profile_history,
                                                     free_p.profile_history[1:]))
                oracle_name = max(fixed, key=lambda n: fixed[n].tokens_per_s_timeline)
                oracle_tps = fixed[oracle_name].tokens_per_s_timeline
                # 用控制器**实际探索过的**候选集合，而不是拿离线重叠率
                # 重算一遍规则——后者与在线 locality_ewma 口径不一致，
                # 会把「控制器其实试过并选中的档位」误记成屏蔽代价。
                allow = sorted({n for a in meta_p.allow_history for n in a}) \
                    or ["bare"]
                oracle_allowed_name = max(
                    allow, key=lambda n: fixed[n].tokens_per_s_timeline)
                oracle_allowed = fixed[oracle_allowed_name].tokens_per_s_timeline
                best_fixed = max(fixed[n].tokens_per_s_timeline
                                 for n in FIXED_BASELINES)
                rows.append({
                    "block": b, "bw": bw, "drift": drift,
                    "overlap": float(np.mean(ov)),
                    "fixed": {n: fixed[n].tokens_per_s_timeline
                              for n in PROFILE_NAMES},
                    "meta": meta_r.tokens_per_s_timeline,
                    "meta_free": free_r.tokens_per_s_timeline,
                    "switches": sw, "switches_free": sw_free,
                    "oracle": oracle_tps, "oracle_name": oracle_name,
                    "oracle_allowed": oracle_allowed,
                    "oracle_allowed_name": oracle_allowed_name,
                    "allow": allow,
                    "masking_cost_pct": (oracle_tps - oracle_allowed)
                                        / max(oracle_tps, 1) * 100,
                    "best_fixed": best_fixed,
                    "regret_pct": (oracle_tps - meta_r.tokens_per_s_timeline)
                                  / max(oracle_tps, 1) * 100,
                    "regret_in_allow_pct": (oracle_allowed - meta_r.tokens_per_s_timeline)
                                           / max(oracle_allowed, 1) * 100,
                    "gain_vs_default": meta_r.tokens_per_s_timeline
                                       - fixed["default"].tokens_per_s_timeline,
                    "meta_stall": meta_r.timeline_stall_per_token,
                    "meta_io": meta_r.io_mb_per_token,
                    "profile_history": meta_p.profile_history,
                    "profile_counts": {n: meta_p.profile_history.count(n)
                                       for n in PROFILE_NAMES},
                    "exact_only": exact_only,
                })

    metas = [r["meta"] for r in rows]
    frees = [r["meta_free"] for r in rows]
    def paired(a, b):
        d = np.asarray(a) - np.asarray(b)
        t = sign_flip_test(d.tolist())
        return {"mean": float(d.mean()), "p": t["p"],
                "pos": int(np.sum(d > 0)), "n": len(d)}
    comps = {
        "vs_default": paired(metas, [r["fixed"]["default"] for r in rows]),
        "vs_full": paired(metas, [r["fixed"]["full"] for r in rows]),
        "vs_bare": paired(metas, [r["fixed"]["bare"] for r in rows]),
        "vs_best_fixed": paired(metas, [r["best_fixed"] for r in rows]),
        "lock_vs_free": paired(metas, frees),
    }
    return {"rows": rows, "comps": comps, "blocks": list(blocks),
            "bws": list(bws), "n_tokens": n_tokens,
            "exact_only": exact_only,
            "regret_mean": float(np.mean([r["regret_pct"] for r in rows])),
            "regret_max": float(np.max([r["regret_pct"] for r in rows])),
            "win_rate": float(np.mean([r["meta"] >= r["best_fixed"] - 1e-9
                                       for r in rows]))}
