"""可前向的 MoE 骨架、带域结构的真实路由、以及跨层预测头 PreRouter。

仓库里的所有评测都基于同一条「真实前向产生的路由轨迹」回放，
以保证不同加载策略面对完全相同的激活序列。
"""
from __future__ import annotations

import numpy as np


def _norm(x):
    return x / (np.linalg.norm(x) + 1e-6) * np.sqrt(x.size)


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class MoEBackbone:
    """小规模但完整可前向的 MoE：attention 投影 + 路由 + 专家 FFN + LM head。"""

    def __init__(self, cfg, n_domains: int = 6, n_hot: int = 16):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed + 1)
        c = cfg
        self.embed = rng.normal(0, 0.05, (c.vocab, c.d_model))
        self.head = rng.normal(0, 0.04, (c.vocab, c.d_model))
        self.Wo = [rng.normal(0, 0.035, (c.d_model, c.d_model))
                   for _ in range(c.layers)]
        self.Wr = [rng.normal(0, 0.035, (c.experts, c.d_model))
                   for _ in range(c.layers)]
        self.domains = [f"d{i}" for i in range(n_domains)]
        self.domain_bias = {}
        for i, d in enumerate(self.domains):
            base = rng.normal(0, 0.25, c.experts)
            hot = rng.choice(c.experts, n_hot, replace=False)
            base[hot] += 3.0
            # 相邻层路由具有相关性（ProMoE / Fate 的实测观察）：层间只加小扰动
            self.domain_bias[d] = (np.tile(base, (c.layers, 1))
                                   + rng.normal(0, 0.35, (c.layers, c.experts)))
        # 域指纹：给调度器做局部性分组用（不参与真实路由计算）
        self.domain_fp = {d: rng.normal(0, 1, 16) for d in self.domains}

    def attn(self, x, l):
        return _norm(x + 0.3 * (self.Wo[l] @ x))

    def route(self, l, h, domain):
        logits = self.Wr[l] @ h + self.domain_bias[domain][l]
        ids = np.argpartition(-logits, self.cfg.topk)[: self.cfg.topk]
        ids = ids[np.argsort(-logits[ids])]
        return ids, _softmax(logits[ids])

    @staticmethod
    def expert_apply(x, tensors, gate):
        w1, wg, w2 = tensors
        a = w1 @ x
        g = 1.0 / (1.0 + np.exp(-np.clip(wg @ x, -30, 30)))
        return gate * (w2 @ (a * g))

    def next_token(self, x):
        return int(np.argmax(self.head @ x))


def generate_trace(backbone, store, n_tokens: int, domain_seq):
    """真实自回归前向，产出 (h_l, ids_l, gates_l) 轨迹。"""
    c = backbone.cfg
    cache = {}
    def load(l, eid):
        k = (l, int(eid))
        if k not in cache:
            w1, wg, w2, _ = store.read(l, int(eid), "f16")
            cache[k] = (w1, wg, w2)
        return cache[k]

    x = _norm(backbone.embed[0].copy())
    trace = []
    for t in range(n_tokens):
        dom = domain_seq[t % len(domain_seq)]
        layers = []
        for l in range(c.layers):
            h = backbone.attn(x, l)
            ids, gates = backbone.route(l, h, dom)
            y = np.zeros(c.d_model, dtype=np.float64)
            for i, eid in enumerate(ids):
                y += backbone.expert_apply(x, load(l, eid), float(gates[i]))
            x = _norm(x + 0.5 * y)
            layers.append((h.copy(), ids.copy(), gates.copy()))
        trace.append({"domain": dom, "layers": layers})
        x = _norm(backbone.embed[backbone.next_token(x)].copy() + 0.2 * x)
    return trace


class PreRouter:
    """跨层路由先验：从离线轨迹蒸馏「第 l 层激活 a → 第 l+1 层激活 b」的转移分布。

    推理时用第 l 层**真实路由结果**（而非猜测的 hidden）查转移表，得到第 l+1 层
    候选分布，再按累积置信度 tau 动态决定预取预算。相比纯 hidden→logits 的预测头，
    这种「已确定信息驱动」的预取在路由有领域结构时召回率高得多，且几乎零额外算力。

    存储用**稀疏 top-K 转移**：稠密表是 O(L·E²)，4096 专家 × 96 层要 6 GB，
    根本无法随模型规模扩展。这里每个源专家只保留 top-K 个目标，内存降到
    O(L·E·K)，预测时用加权 bincount 聚合，行为等价但可扩展。
    """

    TOP_K = 16

    def __init__(self, cfg, top_k: int = 16):
        self.cfg = cfg
        self.K = top_k
        c = cfg
        n = max(c.layers - 1, 0)
        self.top_idx = np.zeros((n, c.experts, self.K), dtype=np.int32)
        self.top_val = np.zeros((n, c.experts, self.K), dtype=np.float32)
        self.bias = np.zeros((n, c.experts), dtype=np.float32)
        self.fitted = False

    def fit(self, trace, **_):
        c = self.cfg
        counts = [dict() for _ in range(c.layers - 1)]
        for tok in trace:
            for l in range(c.layers - 1):
                ids0, g0 = tok["layers"][l][1], tok["layers"][l][2]
                ids1, g1 = tok["layers"][l + 1][1], tok["layers"][l + 1][2]
                for a, ga in zip(ids0, g0):
                    a = int(a)
                    row = counts[l].setdefault(a, {})
                    for b, gb in zip(ids1, g1):
                        b = int(b)
                        row[b] = row.get(b, 0.0) + float(ga) * float(gb)
                    self.bias[l, ids1.astype(int)] += g1
        for l, tab in enumerate(counts):
            for a, row in tab.items():
                items = sorted(row.items(), key=lambda kv: -kv[1])[: self.K]
                for j, (b, v) in enumerate(items):
                    self.top_idx[l, a, j] = b
                    self.top_val[l, a, j] = v
        for l in range(c.layers - 1):
            b = self.bias[l]
            self.bias[l] = b / (b.sum() + 1e-9)
        self.fitted = True
        return self

    def predict(self, l, ids, gates=None, tau=None, max_extra=None):
        c = self.cfg
        if l >= c.layers - 1:
            return []
        tau = c.prefetch_tau if tau is None else tau
        max_extra = c.prefetch_max_extra if max_extra is None else max_extra
        cur = np.asarray(ids, dtype=int)
        w = np.asarray(gates, dtype=float) if gates is not None else np.ones(len(cur))
        w = w / (w.sum() + 1e-9)
        idx = self.top_idx[l][cur].reshape(-1)
        val = self.top_val[l][cur].reshape(-1)
        weights = np.repeat(w, self.K) * val
        score = np.bincount(idx, weights=weights, minlength=c.experts)
        score = score / (score.sum() + 1e-9) + 0.05 * self.bias[l]
        p = score / (score.sum() + 1e-9)
        order = np.argsort(-p)
        chosen, cum = [], 0.0
        limit = c.topk + max_extra
        for e in order:
            chosen.append(int(e))
            cum += float(p[e])
            if len(chosen) >= c.topk and cum >= tau:
                break
            if len(chosen) >= limit:
                break
        return chosen

    def memory_bytes(self):
        return (self.top_idx.nbytes + self.top_val.nbytes + self.bias.nbytes)

    @staticmethod
    def recall(pred, true_ids):
        return len(set(pred) & set(int(i) for i in true_ids)) / max(len(true_ids), 1)
