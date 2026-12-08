"""规模可扩展性 + 显存全账：证明「驻留解耦」是结构性的，不是单点调参。

两个 v2 没回答的问题：

1. 换模型规模 / 硬件档位 / 超参，结论还成立吗？
   -> robustness_matrix：多配置组合下统计「吞吐保持率 / 显存压缩比」的分布。

2. 「极低的 GPU 占用」到底低在哪？只算专家权重够吗？
   -> memory_breakdown：把 KV cache、稠密权重、激活工作区全算进去。
      长上下文时 KV 会反超槽位池成为主项，这一点必须诚实呈现。

规模扫描不落磁盘：用合成路由轨迹（真实 router 分布 + 占位权重），
因为策略行为只依赖「哪一层哪个专家被选中」与字节数，不依赖权重数值。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import Config
from .engine import ActivaPolicy, AllResident, Engine, NaiveOnDemand
from .router import PreRouter, _norm, MoEBackbone
from .store import ExpertStore


class VirtualExpertStore:
    """零磁盘专家仓库：只提供字节数与占位张量，用于大规模参数扫描。

    接口与 ExpertStore 完全一致，可直接传给任何 Policy / Engine.replay。
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.fp = {}
        self.dummy = (np.zeros(1), np.zeros(1), np.zeros(1))

    def read(self, layer, eid, precision="f16"):
        n = (self.cfg.int4_expert_bytes if precision == "i4"
             else self.cfg.expert_bytes)
        return self.dummy[0], self.dummy[1], self.dummy[2], n


class _ScaleRouter:
    """规模扫描专用的轻量路由分布源，避免构造 O(L·E·D) 的完整 backbone。

    与 MoEBackbone 同构（域偏置 + 逐层 router 权重），但只保留 route 所需的
    张量且用 float32，因此 4096 专家 × 96 层也只占几十 MB。
    """

    def __init__(self, cfg, seed=0):
        rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.domains = [f"d{i}" for i in range(6)]
        self.Wr = rng.normal(0, 0.035,
                             (cfg.layers, cfg.experts, cfg.d_model)).astype(np.float32)
        self.bias = {}
        for d in self.domains:
            base = rng.normal(0, 0.25, cfg.experts).astype(np.float32)
            hot = rng.choice(cfg.experts, 16, replace=False)
            base[hot] += 3.0
            self.bias[d] = (np.tile(base, (cfg.layers, 1))
                            + rng.normal(0, 0.35,
                                         (cfg.layers, cfg.experts)).astype(np.float32))

    def route(self, l, h, domain):
        z = self.Wr[l] @ h.astype(np.float32) + self.bias[domain][l]
        ids = np.argpartition(-z, self.cfg.topk)[: self.cfg.topk]
        ids = ids[np.argsort(-z[ids])]
        g = z[ids] - z[ids].max()
        e = np.exp(g)
        return ids, e / e.sum()


def synthetic_trace(cfg, bb, n_tokens: int, seed=0, block=6):
    """合成路由轨迹：用真实 router + 域偏置产生激活集合，不做 FFN 前向。

    与 generate_trace 的路由分布同源（同一个 MoEBackbone），但避免 O(N·E)
    的权重读取，因此可以扫到 4096 专家 × 96 层。
    """
    rng = np.random.default_rng(seed)
    seq = []
    while len(seq) < n_tokens:
        d = bb.domains[int(rng.integers(0, len(bb.domains)))]
        seq.extend([d] * min(block, n_tokens - len(seq)))
    trace = []
    for t in range(n_tokens):
        dom = seq[t]
        layers = []
        for l in range(cfg.layers):
            h = _norm(rng.normal(0, 1, cfg.d_model))
            ids, gates = bb.route(l, h, dom)
            layers.append((h, ids.copy(), gates.copy()))
        trace.append({"domain": dom, "layers": layers})
    return trace


def _fit_prerouter(cfg, bb, n=24, seed=1):
    tr = synthetic_trace(cfg, bb, n, seed=seed)
    return PreRouter(cfg).fit(tr)


def memory_breakdown(cfg, context_len=4096, batch=1, kv_bytes=2,
                     scope="per_layer"):
    """总 GPU 显存分解（字节）。

    - dense:  attention / router / embed / head（每层 attention 随层数线性）
    - experts: 全量常驻 = L·E·W；槽位池 = slots·W
    - kv:      2(K,V)·L·context·d·bytes·batch
    - workspace: 激活 / 算子临时缓冲（按 batch 与 hidden 估）
    """
    L, E, D = cfg.layers, cfg.experts, cfg.d_model
    W = cfg.expert_bytes
    dense = cfg.dense_resident_bytes * L / 12.0
    slots = (cfg.global_slots if scope == "global" else L * cfg.slots_per_layer) * W
    kv = 2 * L * context_len * D * kv_bytes * batch
    workspace = 4 * batch * D * cfg.d_ffn * 4
    return {
        "dense": dense,
        "experts_full": L * E * W,
        "experts_slots": slots,
        "kv": kv,
        "workspace": workspace,
    }


def total_vram(cfg, mode, context_len=4096, batch=1, kv_bytes=2):
    b = memory_breakdown(cfg, context_len, batch, kv_bytes,
                         scope="global" if mode == "global" else "per_layer")
    if mode == "full":
        return b["dense"] + b["experts_full"] + b["kv"] + b["workspace"]
    return b["dense"] + b["experts_slots"] + b["kv"] + b["workspace"]


def scale_sweep(expert_list=(64, 128, 256, 512, 1024, 2048, 4096),
                layer_list=(12, 24, 48, 96), n_tokens=24,
                base: Config | None = None, seed=0):
    """扫专家数 E 与层数 L，对比全量常驻 / 每层池 / 全局池的显存与命中率。

    显存是解析结果（结构性）；命中率/stall 是真跑 replay（行为性）。
    """
    base = base or Config()
    rows = []
    for L in layer_list:
        for E in expert_list:
            cfg = replace(base, layers=L, experts=E,
                          dense_resident_bytes=int(
                              base.dense_resident_bytes * L / base.layers))
            bb = _ScaleRouter(cfg, seed=seed + L)
            pr = _fit_prerouter(cfg, bb, n=n_tokens, seed=seed + L)
            ev = synthetic_trace(cfg, bb, n_tokens, seed=seed + 100 + E)
            vstore = VirtualExpertStore(cfg)
            eng = Engine(cfg, bb, vstore, pr)

            full = eng.replay(ev, AllResident(cfg, vstore))
            per_layer = eng.replay(ev, ActivaPolicy(cfg, vstore, prerouter=pr,
                                                    slot_scope="per_layer"))
            global_cfg = replace(cfg, slot_scope="global")
            gp = ActivaPolicy(global_cfg, vstore, prerouter=pr,
                              slot_scope="global")
            glob = Engine(global_cfg, bb, vstore, pr).replay(ev, gp)

            rows.append({
                "layers": L, "experts": E,
                "total_params_M": L * E * (3 * cfg.d_model * cfg.d_ffn) / 1e6,
                "full_mib": full.resident_bytes / 2**20,
                "per_layer_mib": per_layer.resident_bytes / 2**20,
                "global_mib": glob.resident_bytes / 2**20,
                "per_layer_hit": per_layer.hit_rate,
                "global_hit": glob.hit_rate,
                "per_layer_stall": per_layer.timeline_stall_per_token,
                "global_stall": glob.timeline_stall_per_token,
                "full_tps": full.tokens_per_s_timeline,
                "per_layer_tps": per_layer.tokens_per_s_timeline,
                "global_tps": glob.tokens_per_s_timeline,
            })
    return rows


def robustness_matrix(base: Config | None = None, n_tokens=20):
    """多配置稳健性：cold_tier × slots × tau × slot_scope。

    返回每个配置的「显存压缩比」「吞吐保持率」「stall 比静态热缓存降幅」，
    并给出分布统计，证明结论不是单一调参点碰巧好看。
    """
    base = base or Config()
    store = ExpertStore(base, persist=True)
    bb = MoEBackbone(base)
    rows = []
    for tier in ("dram", "ssd"):
        for size in (4, 8, 16):
            for tau in (0.60, 0.75, 0.90):
                for scope in ("per_layer", "global"):
                    # per_layer 扫每层槽位数；global 扫共享池容量（×2 保持量级可比）
                    kw = (dict(slots_per_layer=size) if scope == "per_layer"
                          else dict(global_slots=size * 2))
                    cfg = replace(base, cold_tier=tier, prefetch_tau=tau,
                                  slot_scope=scope, **kw)
                    ev = synthetic_trace(cfg, bb, n_tokens, seed=321)
                    pr = _fit_prerouter(cfg, bb, n=n_tokens, seed=322)
                    vs = VirtualExpertStore(cfg)
                    eng = Engine(cfg, bb, vs, pr)
                    full = eng.replay(ev, AllResident(cfg, vs))
                    ours = eng.replay(ev, ActivaPolicy(cfg, vs, prerouter=pr,
                                                       slot_scope=scope))
                    rows.append({
                        "tier": tier, "slots": size,
                        "pool_slots": (cfg.global_slots if scope == "global"
                                       else cfg.slots_per_layer),
                        "tau": tau, "scope": scope,
                        "compress": full.resident_bytes / ours.resident_bytes,
                        "keep": ours.tokens_per_s_timeline / max(
                            full.tokens_per_s_timeline, 1e-9),
                        "stall": ours.timeline_stall_per_token,
                        "hit": ours.hit_rate,
                    })
    return rows


def summarize(rows, key):
    v = np.array([r[key] for r in rows], dtype=float)
    return {"min": float(v.min()), "p25": float(np.percentile(v, 25)),
            "median": float(np.median(v)), "p75": float(np.percentile(v, 75)),
            "max": float(v.max()), "mean": float(v.mean())}
