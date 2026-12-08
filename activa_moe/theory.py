"""理论边界与实测标定：给仿真结果装上两把尺子。

一把是**信息论上界**：Belady OPT 缓存知道完整未来，命中率是任何在线策略
都不可能超过的天花板。用它量化「框架离最优还有多远」，而不是自己跟自己比。

另一把是**真实 wall-clock**：前面所有时间都来自带宽/算力假设。这里在本机
实测冷层读取吞吐、专家 FFN 有效算力、端到端 token 耗时，把假设值换成
实测值重跑同一组策略，看**排序是否稳健**——如果排序不变，结论就不依赖
那组拍出来的硬件参数。

诚实边界：本机是 CPU + page cache，测到的不是 GPU/NVMe 的真实带宽；
标定用于验证模型结构与相对排序，不用于宣称绝对 GPU 性能。
"""
from __future__ import annotations

import bisect
import os
import time
from dataclasses import replace

import numpy as np

from itertools import combinations

from .baselines import LRUCachePolicy, ProMoELikePolicy
from .config import Config
from .engine import (ActivaPolicy, AllResident, Engine, NaiveOnDemand,
                     StaticHotCache)
from .router import _norm, PreRouter


# ---------------------------------------------------------------- Belady OPT
def belady_opt(trace, cfg, slots: int | None = None):
    """已知完整未来的最优缓存（每层独立 Belady：淘汰下一次使用最远者）。

    返回每层命中率、总命中率、最小同步 I/O 字节数（理论下界）。
    同一 token 内的 top-k 视为同时到达；这不影响上界的有效性。
    """
    slots = cfg.slots_per_layer if slots is None else slots
    L, E = cfg.layers, cfg.experts
    total_req = 0
    total_hit = 0
    per_layer = []

    for l in range(L):
        seq = [[int(e) for e in tok["layers"][l][1]] for tok in trace]
        occ = [[] for _ in range(E)]
        for t, ids in enumerate(seq):
            for e in ids:
                occ[e].append(t)
        ptr = [0] * E

        def next_use(e, t):
            # 同一 token 内的 top-k 是「同时」到达的：t 时刻尚未处理的
            # 请求必须算作「立刻要用」，所以用 < t 而非 <= t。
            i = ptr[e]
            arr = occ[e]
            while i < len(arr) and arr[i] < t:
                i += 1
            ptr[e] = i
            return arr[i] if i < len(arr) else 10 ** 9

        cache = set()
        hits = 0
        req = 0
        for t, ids in enumerate(seq):
            for e in ids:
                req += 1
                if e in cache:
                    hits += 1
                    continue
                if len(cache) >= slots:
                    victim = max(cache, key=lambda c: next_use(c, t))
                    cache.remove(victim)
                cache.add(e)
        total_req += req
        total_hit += hits
        per_layer.append(hits / max(req, 1))

    hit = total_hit / max(total_req, 1)
    return {
        "hit_rate": hit,
        "per_layer_hit": per_layer,
        "requests": total_req,
        "min_sync_bytes": (total_req - total_hit) * cfg.expert_bytes,
        "min_stall_ms_per_token": (
            (total_req - total_hit) * cfg.expert_bytes
            / (cfg.bw_gbs * 1e9) * 1e3 / max(len(trace), 1)),
        "slots": slots,
    }


def opt_gap(trace, cfg, our_cache_hit_rate, slots=None):
    """与 Belady 上界对比。

    注意口径：our_cache_hit_rate 必须**只含槽位缓存命中**，
    即 hit_rate - prefetch_hit_rate。预取命中不占槽位、靠额外带宽换来，
    它不受 Belady 缓存容量上界约束；把两者混在一起会出现「超过理论最优」
    的假象。
    """
    o = belady_opt(trace, cfg, slots)
    return {
        "opt_hit": o["hit_rate"],
        "our_hit": our_cache_hit_rate,
        "gap": o["hit_rate"] - our_cache_hit_rate,
        "attainable_ratio": our_cache_hit_rate / max(o["hit_rate"], 1e-9),
        "opt_min_stall": o["min_stall_ms_per_token"],
        "opt_min_io_bytes": o["min_sync_bytes"],
    }


def io_lower_bound_gap(trace, cfg, our_cold_io_bytes, slots=None):
    """总冷层 I/O 的信息论下界。

    任何策略对「不在缓存里的专家」至少要从冷层搬一次；Belady 给出
    最少的未命中次数，因此 min_io = OPT_miss × expert_bytes 是硬下界
    （预取只能改变搬运时机，不能消除搬运本身）。
    """
    o = belady_opt(trace, cfg, slots)
    return {
        "min_io_bytes": o["min_sync_bytes"],
        "our_io_bytes": our_cold_io_bytes,
        "ratio": our_cold_io_bytes / max(o["min_sync_bytes"], 1),
        "excess_bytes": our_cold_io_bytes - o["min_sync_bytes"],
    }


def bandwidth_sensitivity(cfg, bb, store, pr, trace,
                          bw_list=(0.1, 0.5, 2.4, 5.0, 22.0, 100.0)):
    """在多个带宽档重放策略，找出结论成立的区间与翻转点。

    这比「拿一次 CPU 实测值替换 GPU 假设」更严谨：本机 CPU 路径的
    绝对吞吐根本不是 PCIe/NVMe 带宽，硬套只会得到无意义的数字。
    这里回答的是：带宽低到什么程度时预取策略会失效、排序会翻转。
    """
    facts = [
        ("全量常驻", lambda c: AllResident(c, store)),
        ("朴素按需", lambda c: NaiveOnDemand(c, store)),
        ("纯 LRU", lambda c: LRUCachePolicy(c, store)),
        ("ProMoE 式", lambda c: ProMoELikePolicy(c, store, prerouter=pr)),
        ("ActivaMoE", lambda c: ActivaPolicy(c, store, prerouter=pr)),
    ]
    rows = []
    for bw in bw_list:
        c = replace(cfg, bw_pcie_gbs=bw, bw_ssd_gbs=bw)
        eng = Engine(c, bb, store, pr)
        vals = {n: eng.replay(trace, f(c)).tokens_per_s_timeline
                for n, f in facts}
        rank = sorted(vals, key=lambda k: -vals[k])
        rows.append({"bw": bw, "tps": vals, "rank": rank})
    base = rows[-1]["rank"]      # 带宽最宽的一档作为基准排序
    pb = {k: i for i, k in enumerate(base)}
    for r in rows:
        prank = {k: i for i, k in enumerate(r["rank"])}
        con = dis = 0
        for x, y in combinations(list(pb.keys()), 2):
            if (pb[x] < pb[y]) == (prank[x] < prank[y]):
                con += 1
            else:
                dis += 1
        r["kendall_tau"] = (con - dis) / max(con + dis, 1)
        r["identical"] = r["rank"] == base
    return rows


def opt_frontier(trace, cfg, slot_list=(2, 4, 8, 16, 32, 64)):
    """不同槽位预算下的 OPT 上界曲线（用于回答「加显存还能涨多少」）。"""
    return [{"slots": s, **belady_opt(trace, cfg, s)} for s in slot_list]


# ---------------------------------------------------------------- 实测标定
def measure_bulk_bw(store, cfg, repeats: int = 2):
    """连续大块顺序读吞吐（GB/s）——这才是「带宽」。

    逐专家 read() 里三次 np.array 拷贝、dict 查表、小矩阵分配的固定开销
    与数据量无关；把那个耗时除以字节数会得到荒谬的「0.05 GB/s」。
    这里按字节流顺序读整个分片，把调用开销摊掉，且不做跨步访问。
    """
    paths = [os.path.join(cfg.cache_dir, f"L{l:02d}_{w}_f16.npy")
             for l in range(cfg.layers) for w in ("w1", "wg", "w2")]
    nbytes = 0
    t0 = time.perf_counter()
    for _ in range(repeats):
        for p in paths:
            with open(p, "rb") as f:
                while True:
                    chunk = f.read(8 << 20)
                    if not chunk:
                        break
                    nbytes += len(chunk)
    dt = time.perf_counter() - t0 - 1e-12
    return nbytes / dt / 1e9, dt, nbytes


def measure_cold_read_bw(store, cfg, n: int = 512, seed: int = 0,
                         touch: bool = True):
    """实测两种代价：连续带宽 vs 逐专家调用开销。

    - bulk_bw_gbs：连续读大块分片的吞吐，用于标定带宽假设；
    - per_call_ms / effective_bw：逐专家 read() 的真实耗时与等效吞吐，
      用来暴露「小专家粒度下固定调用开销主导」这一真实系统问题。
    """
    rng = np.random.default_rng(seed)
    warm_total = 0.0
    t0 = time.perf_counter()
    for i in range(n):
        l = i % cfg.layers
        e = int(rng.integers(0, cfg.experts))
        w1, wg, w2, nb = store.read(l, e, "f16")
        if touch:
            warm_total += float(w1[0, 0]) + float(w2[0, 0])
    dt_warm = time.perf_counter() - t0 - 1e-12
    effective_bw = n * cfg.expert_bytes / dt_warm / 1e9

    bulk_bw, bulk_dt, _ = measure_bulk_bw(store, cfg)

    cold_bw = None
    try:
        for l in range(cfg.layers):
            for which in ("w1", "wg", "w2"):
                p = os.path.join(cfg.cache_dir, f"L{l:02d}_{which}_f16.npy")
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
        t0 = time.perf_counter()
        acc = 0.0
        for i in range(min(n, 128)):
            l = i % cfg.layers
            e = int(rng.integers(0, cfg.experts))
            w1, wg, w2, nb = store.read(l, e, "f16")
            acc += float(w1[0, 0]) + float(w2[0, 0])
        dt_cold = time.perf_counter() - t0 - 1e-12
        cold_bw = min(n, 128) * cfg.expert_bytes / dt_cold / 1e9
        warm_total += acc
    except (AttributeError, OSError, PermissionError):
        pass

    return {
        "bulk_bw_gbs": bulk_bw,
        "bulk_ms": bulk_dt * 1e3,
        "per_call_ms": dt_warm / n * 1e3,
        "effective_bw_gbs": effective_bw,
        "cold_bw_gbs": cold_bw,
        "warm_bw_gbs": effective_bw,
        "overhead_ratio": bulk_bw / max(effective_bw, 1e-9),
        "n": n,
        "checksum": warm_total,
    }


def measure_expert_compute(bb, cfg, n: int = 3000, seed: int = 0):
    """实测专家 FFN 的有效算力（GFLOP/s），标定 compute_gflops 假设。"""
    rng = np.random.default_rng(seed)
    x = _norm(rng.normal(0, 1, cfg.d_model))
    w1 = rng.normal(0, 0.045, (cfg.d_ffn, cfg.d_model))
    wg = rng.normal(0, 0.045, (cfg.d_ffn, cfg.d_model))
    w2 = rng.normal(0, 0.045, (cfg.d_model, cfg.d_ffn))
    tensors = (w1, wg, w2)
    bb.expert_apply(x, tensors, 1.0)          # 预热
    t0 = time.perf_counter()
    acc = 0.0
    for _ in range(n):
        acc += float(bb.expert_apply(x, tensors, 1.0)[0])
    dt = time.perf_counter() - t0 - 1e-12
    flops = 2 * 3 * cfg.d_model * cfg.d_ffn
    return {
        "effective_gflops": flops * n / dt / 1e9,
        "ms_per_expert": dt / n * 1e3,
        "n": n,
        "checksum": acc,
    }


def measure_wallclock(engine, policy, n_tokens: int, domain_seq):
    """真实自回归前向的 wall-clock（ms/token）。"""
    t0 = time.perf_counter()
    toks = engine.generate(policy, n_tokens, domain_seq)
    dt = time.perf_counter() - t0
    return {
        "ms_per_token": dt / n_tokens * 1e3,
        "total_ms": dt * 1e3,
        "n_tokens": n_tokens,
        "tokens": toks,
    }


def calibrate(cfg, store, bb, engine, pr, trace, n_tokens=8):
    """汇总标定：返回实测参数、标定后的 Config、以及两种口径下的策略排序。"""
    cold = measure_cold_read_bw(store, cfg)
    comp = measure_expert_compute(bb, cfg)
    seq = [t["domain"] for t in trace[:n_tokens]]

    # 标定带宽取「连续大块读取」：逐专家 read() 的等效吞吐里混入了
    # Python/numpy 固定调用开销，不能拿它当硬件带宽。
    bw = max(cold["bulk_bw_gbs"], 0.1)
    real = {
        "cold_bw": bw,
        "warm_bw": cold["bulk_bw_gbs"],
        "per_expert_effective_bw": cold["effective_bw_gbs"],
        "gflops": max(comp["effective_gflops"], 0.05),
    }
    # 用实测值构造第二套硬件假设，只替换带宽与算力，其他不变
    cal = replace(cfg,
                  bw_pcie_gbs=bw,
                  bw_ssd_gbs=min(bw, 2.4),
                  compute_gflops=real["gflops"])

    wall = measure_wallclock(engine,
                             ActivaPolicy(cfg, store, prerouter=pr),
                             n_tokens, seq)
    analytic = engine.replay(trace[:n_tokens],
                             ActivaPolicy(cfg, store, prerouter=pr))
    scale = wall["ms_per_token"] / max(analytic.total_ms_per_token, 1e-9)

    return {
        "measured": real,
        "cold_detail": cold,
        "compute_detail": comp,
        "calibrated_cfg": cal,
        "wall_ms_per_token": wall["ms_per_token"],
        "analytic_ms_per_token": analytic.total_ms_per_token,
        "wall_analytic_ratio": scale,
    }


def ranking_robustness(cfg, cal, bb, store, pr, trace):
    """同一组策略在「假设硬件」与「实测标定硬件」下的排序对比。"""
    def run(c):
        eng = Engine(c, bb, store, pr)
        facts = [
            ("全量常驻", lambda: AllResident(c, store)),
            ("朴素按需", lambda: NaiveOnDemand(c, store)),
            ("纯 LRU", lambda: LRUCachePolicy(c, store)),
            ("ProMoE 式", lambda: ProMoELikePolicy(c, store, prerouter=pr)),
            ("ActivaMoE", lambda: ActivaPolicy(c, store, prerouter=pr)),
        ]
        return {n: eng.replay(trace, f()).tokens_per_s_timeline
                for n, f in facts}

    a, b = run(cfg), run(cal)
    ra = sorted(a, key=lambda k: -a[k])
    rb = sorted(b, key=lambda k: -b[k])
    pa = {k: i for i, k in enumerate(ra)}
    pb = {k: i for i, k in enumerate(rb)}
    concord = discord = 0
    for x, y in combinations(list(a.keys()), 2):
        if (pa[x] < pa[y]) == (pb[x] < pb[y]):
            concord += 1
        else:
            discord += 1
    tau = (concord - discord) / max(concord + discord, 1)
    return {"assumed": a, "calibrated": b, "rank_assumed": ra,
            "rank_calibrated": rb, "kendall_tau": tau,
            "identical": ra == rb}
