"""运行时自适应：在线漂移恢复、预取可靠性门控、给定预算自动配参。

前面所有实验里，预测器是离线训练后冻结的，预取集合一旦给出就全搬。
这两个假设在真实服务里都不成立：负载域会漂移，预测会错，而错的预取
在 v2 报告里占了 60%+ 的冷层带宽。本模块做三件事：

1. OnlinePreRouter：用「下一层真实激活」自监督回灌，带遗忘因子在线更新
   跨层转移表，域切换后自动恢复召回率。
2. CalibratedActivaPolicy：按预测名次维护经验命中率（Beta 平滑），
   只预取可靠性过线的候选，把浪费带宽真正降下来。
3. autotune：给定显存预算，自动搜 (作用域, 槽位, tau, i4 比例) 的最优组合，
   把研究结论变成一个可调用的接口。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import Config
from .engine import ActivaPolicy, Engine
from .router import PreRouter
from .scaling import VirtualExpertStore, synthetic_trace, _ScaleRouter


# ---------------------------------------------------------------- 在线预测器
class OnlinePreRouter(PreRouter):
    """带自监督在线更新的跨层预测器。

    第 l+1 层路由算完后，其真实激活对第 l 层而言就是免费标签，用它回灌
    转移计数；每 refresh 步用「遗忘后的在线统计 + 离线先验」重建 top-K。
    """

    def __init__(self, cfg, forget=0.90, refresh=6, blend=0.70, top_k=16):
        super().__init__(cfg, top_k=top_k)
        self.forget = forget
        self.refresh = refresh
        self.blend = blend
        self.online = [dict() for _ in range(max(cfg.layers - 1, 0))]
        self.offline_idx = None
        self.offline_val = None
        self._since = 0

    @classmethod
    def from_offline(cls, pr: PreRouter, **kw):
        o = cls(pr.cfg, **kw)
        o.top_idx = pr.top_idx.copy()
        o.top_val = pr.top_val.copy()
        o.bias = pr.bias.copy()
        o.fitted = True
        # 冻结一份离线先验，在线重建时做混合，避免小样本把先验冲掉
        o.offline_idx = pr.top_idx.copy()
        o.offline_val = pr.top_val.copy()
        return o

    def on_step(self, l, ids, gates, next_ids):
        if l >= self.cfg.layers - 1:
            return
        w = np.asarray(gates, dtype=float) if gates is not None else np.ones(len(ids))
        w = w / (w.sum() + 1e-9)
        row = self.online[l]
        for a, ga in zip(ids, w):
            a = int(a)
            sub = row.setdefault(a, {})
            for b in next_ids:
                b = int(b)
                sub[b] = sub.get(b, 0.0) + float(ga)
        self._since += 1
        if self._since >= self.refresh:
            self._rebuild()
            self._since = 0

    def _rebuild(self):
        for l, tab in enumerate(self.online):
            if not tab:
                continue
            for a, sub in tab.items():
                merged = {}
                # 离线先验（按原权重缩放到与在线同量级）
                if self.offline_val is not None:
                    base = float(np.sum(self.offline_val[l, a])) + 1e-9
                    for j in range(self.K):
                        b = int(self.offline_idx[l, a, j])
                        v = float(self.offline_val[l, a, j]) / base
                        merged[b] = merged.get(b, 0.0) + (1 - self.blend) * v
                tot = sum(sub.values()) + 1e-9
                for b, v in sub.items():
                    merged[b] = merged.get(b, 0.0) + self.blend * v / tot
                items = sorted(merged.items(), key=lambda kv: -kv[1])[: self.K]
                self.top_idx[l, a, :] = 0
                self.top_val[l, a, :] = 0.0
                for j, (b, v) in enumerate(items):
                    self.top_idx[l, a, j] = b
                    self.top_val[l, a, j] = v
        # 遗忘：让旧域的影响自然衰减
        for tab in self.online:
            for a in tab:
                for b in list(tab[a]):
                    tab[a][b] *= self.forget
                    if tab[a][b] < 1e-4:
                        del tab[a][b]


def drift_trace(cfg, bb, domain_seq, seed=0):
    """按指定域序列生成（真实 router 分布的）合成轨迹，用于漂移实验。"""
    rng = np.random.default_rng(seed)
    out = []
    for dom in domain_seq:
        layers = []
        for l in range(cfg.layers):
            h = np.asarray(rng.normal(0, 1, cfg.d_model))
            h = h / (np.linalg.norm(h) + 1e-6) * np.sqrt(len(h))
            ids, gates = bb.route(l, h, dom)
            layers.append((h, ids.copy(), gates.copy()))
        out.append({"domain": dom, "layers": layers})
    return out


def drift_eval(cfg, bb, offline_pr, seed=0, switch_at=30, horizon=60):
    """域中途切换时，冻结预测器 vs 在线预测器的召回恢复曲线。"""
    doms = bb.domains
    # 离线只在 d0/d1 上训练，评测切到 d4/d5 —— 真实分布漂移
    train_seq = [doms[i % 2] for i in range(24)]
    train = drift_trace(cfg, bb, train_seq, seed=seed + 1)
    offline_pr.fit(train)

    seq = ([doms[0]] * switch_at
           + [doms[-1]] * (horizon - switch_at))
    ev = drift_trace(cfg, bb, seq, seed=seed + 2)

    online = OnlinePreRouter.from_offline(offline_pr, forget=0.90,
                                         refresh=6, blend=0.70)
    curves = {"static": [], "online": []}
    for t, tok in enumerate(ev):
        for l in range(cfg.layers - 1):
            ids, gates = tok["layers"][l][1], tok["layers"][l][2]
            nxt = tok["layers"][l + 1][1]
            curves["static"].append(
                PreRouter.recall(offline_pr.predict(l, ids, gates), nxt))
            curves["online"].append(
                PreRouter.recall(online.predict(l, ids, gates), nxt))
            online.on_step(l, ids, gates, nxt)
    per_tok = cfg.layers - 1
    def win(a, b, c):
        s = np.asarray(c["static"][a * per_tok:b * per_tok])
        o = np.asarray(c["online"][a * per_tok:b * per_tok])
        return float(s.mean()), float(o.mean())
    pre_s, pre_o = win(0, switch_at, curves)
    post_s, post_o = win(switch_at, horizon, curves)
    first_s, first_o = win(switch_at, switch_at + 5, curves)
    return {
        "pre_static": pre_s, "pre_online": pre_o,
        "post_static": post_s, "post_online": post_o,
        "first5_static": first_s, "first5_online": first_o,
        "curve_static": curves["static"], "curve_online": curves["online"],
        "switch_at": switch_at, "per_tok": per_tok,
    }


# ---------------------------------------------------------------- 校准门控
class CalibratedActivaPolicy(ActivaPolicy):
    """按预测名次做可靠性校准的选择性预取。

    每个名次维护 Beta(hit, miss) 经验命中率；只有 reliability >= min_precision
    的候选才进入预取队列。这样预测器学会「什么时候别相信自己」，
    把无效 I/O 砍掉，同时把带宽让给真正关键的加载。
    """

    name = "ActivaMoE + 可靠性门控"

    def __init__(self, cfg, store, prerouter=None, min_precision=0.45,
                 alpha=2.0, beta=2.0, **kw):
        super().__init__(cfg, store, prerouter=prerouter, **kw)
        self.min_precision = min_precision
        n_rank = cfg.topk + cfg.prefetch_max_extra + 2
        self.hit = np.full(n_rank, alpha, dtype=float)
        self.miss = np.full(n_rank, beta, dtype=float)
        self.last_pred = {}
        self.gated_total = 0
        self.pred_total = 0

    def on_actual(self, l, ids):
        """引擎回调：第 l 层真实激活已知，结算上一层对该层的预取。"""
        pred = self.last_pred.pop(l, None)
        if pred is None:
            return
        true = set(int(i) for i in ids)
        for r, e in enumerate(pred):
            j = min(r, len(self.hit) - 1)
            if int(e) in true:
                self.hit[j] += 1.0
            else:
                self.miss[j] += 1.0

    def reliability(self):
        return self.hit / (self.hit + self.miss)

    def _gate(self, pred):
        self.pred_total += len(pred)
        rel = self.reliability()
        out = []
        for r, e in enumerate(pred):
            if rel[min(r, len(rel) - 1)] >= self.min_precision:
                out.append(e)
        self.gated_total += len(pred) - len(out)
        return out

    def layer(self, l, ids, gates, h, pred_next=None):
        if pred_next is not None and l + 1 < self.cfg.layers:
            gated = self._gate(list(pred_next))
            self.last_pred[l + 1] = list(gated)
            pred_next = gated
        return super().layer(l, ids, gates, h, pred_next)

    @property
    def gated_ratio(self):
        return self.gated_total / max(self.pred_total, 1)


# ---------------------------------------------------------------- 自动配参
def autotune(cfg, trace, budget_mib: float, pr=None, top=5,
             candidate_slots=(4, 6, 8, 12, 16, 24),
             taus=(0.60, 0.75, 0.90), i4s=(0.0, 0.25, 0.5),
             exact_only=False):
    """给定显存预算，自动挑 (作用域, 槽位, tau, i4 比例) 的最优组合。

    用 VirtualExpertStore + 短轨迹做快速评估：replay 只用字节数，
    不读权重数值，因此结果与完整评测一致但快得多。
    """
    vs = VirtualExpertStore(cfg)
    bb = _ScaleRouter(cfg, seed=7)
    pr = pr or PreRouter(cfg).fit(trace)
    short = trace[: min(24, len(trace))]
    out = []
    for scope in ("per_layer", "global"):
        for slots in candidate_slots:
            kw = (dict(slots_per_layer=slots) if scope == "per_layer"
                  else dict(global_slots=max(2, slots // 2)))
            for tau in taus:
                for i4 in ((0.0,) if exact_only else i4s):
                    c = replace(cfg, slot_scope=scope,
                                prefetch_tau=tau, **kw)
                    mib = (c.dense_resident_bytes + c.slot_bytes) / 2**20
                    if mib > budget_mib:
                        continue
                    p = ActivaPolicy(c, vs, prerouter=pr,
                                     mixed_precision=(i4 > 0),
                                     i4_fraction=i4, slot_scope=scope)
                    r = Engine(c, bb, vs, pr).replay(short, p)
                    out.append({
                        "scope": scope, "slots": kw.get("slots_per_layer",
                                                        kw.get("global_slots")),
                        "tau": tau, "i4": i4, "mib": mib,
                        "tps": r.tokens_per_s_timeline,
                        "stall": r.timeline_stall_per_token,
                        "hit": r.hit_rate, "io": r.io_mb_per_token,
                    })
    out.sort(key=lambda x: -x["tps"])
    return {"budget_mib": budget_mib, "n_candidates": len(out),
            "best": out[0] if out else None, "top": out[:top],
            "frontier": out}
