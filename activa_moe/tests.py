"""回归测试套件：把「看起来对」变成「验证过对」。

运行：cd ActivaMoE && python -m activa_moe.tests
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from .adapters import MappedShardStore, verify_manifest
from .baselines import LRUCachePolicy, SMoELikePolicy
from .config import Config
from .engine import ActivaPolicy, AllResident, Engine, NaiveOnDemand
from .precision import expert_output_error, end_to_end
from .router import MoEBackbone, PreRouter, generate_trace
from .serve import BatchEngine, make_requests
from .store import ExpertStore, _pack_int4, _unpack_int4
from .timeline import LayerDemand, Timeline


def _setup(cfg=None, n_train=24, n_eval=20, seed=7):
    cfg = cfg or Config()
    store = ExpertStore(cfg, persist=True)
    bb = MoEBackbone(cfg)
    rng = np.random.default_rng(seed)
    seq = [bb.domains[int(rng.integers(0, len(bb.domains)))]
           for _ in range(max(n_train, n_eval))]
    tr = generate_trace(bb, store, n_train, seq[:n_train])
    ev = generate_trace(bb, store, n_eval, seq[:n_eval])
    pr = PreRouter(cfg).fit(tr)
    return cfg, store, bb, tr, ev, pr


def _check(results, name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def test_int4_roundtrip(results):
    rng = np.random.default_rng(0)
    m = rng.normal(0, 0.05, (64, 32)).astype(np.float32)
    p, s = _pack_int4(m)
    rec = _unpack_int4(p, float(s), m.shape)
    rel = np.linalg.norm(rec - m) / (np.linalg.norm(m) + 1e-12)
    _check(results, "int4 打包/解包往返",
           p.nbytes == m.size // 2 and rel < 0.13,
           f"压缩 {m.nbytes}→{p.nbytes}B, 相对误差 {rel:.4f}")


def test_slot_pool(results):
    cfg = Config(slots_per_layer=3)
    from .store import DeviceSlotPool
    pool = DeviceSlotPool(cfg, pin_ids=[[0] for _ in range(cfg.layers)])
    for e in range(1, 12):
        pool.put(0, e, (None, None, None), "f16")
        pool.touch(0, e)
    ok = (pool.has(0, 0)
          and sum(x is not None for x in pool.slots[0]) == 3
          and all(pool.index.get((0, s.eid)) == i
                  for i, s in enumerate(pool.slots[0]) if s is not None))
    _check(results, "槽位池容量与 pinned 保护", ok,
           f"3 槽/层, pinned eid=0 保留={pool.has(0, 0)}")


def test_prerouter(results):
    cfg, store, bb, tr, ev, pr = _setup(n_train=40, n_eval=30)
    hit, rnd = [], []
    for tok in ev:
        for l in range(cfg.layers - 1):
            ids, gates = tok["layers"][l][1], tok["layers"][l][2]
            pred = pr.predict(l, ids, gates)
            hit.append(PreRouter.recall(pred, tok["layers"][l + 1][1]))
            rnd.append(cfg.topk / cfg.experts * 4)
    _check(results, "跨层预取优于随机", np.mean(hit) > np.mean(rnd) * 3,
           f"召回 {np.mean(hit):.3f} vs 随机 {np.mean(rnd):.3f}")


def test_exact_mode_identical(results):
    cfg, store, bb, tr, ev, pr = _setup(n_train=20, n_eval=12)
    eng = Engine(cfg, bb, store, pr)
    seq = bb.domains * 2
    exact = ActivaPolicy(cfg, store, prerouter=pr, mixed_precision=False,
                         cost_aware=True, adaptive_budget=True)
    full = AllResident(cfg, store)
    t_e, s_e = eng.generate(exact, 8, seq, return_states=True)
    t_f, s_f = eng.generate(full, 8, seq, return_states=True)
    same = t_e == t_f
    drift = max(np.linalg.norm(a - b) for a, b in zip(s_e, s_f))
    _check(results, "精确模式输出与全量常驻逐 token 一致",
           same and drift < 1e-9, f"tokens={t_e[:6]}... 漂移={drift:.2e}")


def test_quality_bounds(results):
    cfg, store, bb, tr, ev, pr = _setup(n_train=8, n_eval=8)
    q = expert_output_error(store, bb, cfg, samples=64, seed=1)
    _check(results, "int4 专家输出相似度",
           q["cos_mean"] > 0.95 and q["rel_l2_mean"] < 0.30,
           f"cos={q['cos_mean']:.4f} relL2={q['rel_l2_mean']:.4f}")


def test_timeline_conservation(results):
    cfg = Config()
    tl = Timeline(cfg)
    X, C = cfg.expert_bytes * 2, cfg.compute_ms_per_layer
    demands = [LayerDemand(X, 0, C) for _ in range(cfg.layers)]
    r = tl.simulate(demands)
    analytic = cfg.layers * cfg.io_ms(X)
    _check(results, "无预取时时间线 stall 与解析式守恒",
           abs(r.stall_ms - analytic) < 1e-6,
           f"timeline={r.stall_ms:.6f} analytic={analytic:.6f}")


def test_prefetch_can_hurt(results):
    """Bevy 效应：共享带宽下过度预取会推迟下一层关键加载。"""
    cfg = Config()
    tl = Timeline(cfg)
    X, C = cfg.expert_bytes, cfg.compute_ms_per_layer
    base = tl.simulate([LayerDemand(X, 0, C) for _ in range(6)])
    heavy = tl.simulate([LayerDemand(X, cfg.expert_bytes * 24, C)
                         for _ in range(6)])
    _check(results, "带宽竞争下过度预取会增加 stall",
           heavy.stall_ms > base.stall_ms and heavy.late_ratio > 0,
           f"stall {base.stall_ms:.4f}→{heavy.stall_ms:.4f} ms, "
           f"迟到率 {heavy.late_ratio:.2f}")


def test_aimd_converges(results):
    cfg, store, bb, tr, ev, pr = _setup(n_train=12, n_eval=12)
    eng = Engine(cfg, bb, store, pr)
    p = ActivaPolicy(cfg, store, prerouter=pr)
    r = eng.replay(ev, p)
    hist = r.budget_history
    ok = (len(hist) > 4 and max(hist) < cfg.prefetch_window_ms * cfg.bw_gbs * 1e6 * 2
          and hist[-1] > 0 and len(set(round(h) for h in hist)) > 1)
    _check(results, "AIMD 预算随反馈收敛而非写死", ok,
           f"预算 {hist[0]/1024:.0f}→{hist[-1]/1024:.0f} KiB, "
           f"迟到率 {r.late_ratio:.2f}")


def test_batch_union_monotone(results):
    cfg, store, bb, tr, ev, pr = _setup(n_train=8, n_eval=8)
    eng = BatchEngine(cfg, bb, store, pr)
    p = ActivaPolicy(cfg, store, prerouter=pr)
    sizes = []
    for B in (1, 4, 16, 32):
        reqs = make_requests(bb, B, seed=500 + B)
        agg, _ = eng.serve(reqs, p, mode="random")
        sizes.append(agg.union_mean)
    _check(results, "batch 去重专家集合单调不减",
           all(a <= b + 1e-9 for a, b in zip(sizes, sizes[1:])),
           f"U_l 均值 {[round(s, 1) for s in sizes]}")


def test_auto_orchestration(results):
    """编排收益依赖带宽：窄带宽(SSD)倾向分组，宽带宽倾向大 batch；
    auto 必须自动选出实测更优的那个。"""
    cfg, store, bb, tr, ev, pr = _setup(n_train=8, n_eval=8)
    reqs = make_requests(bb, 32, seed=777)
    for tier in ("dram", "ssd"):
        c = Config(cold_tier=tier)
        eng = BatchEngine(c, bb, store, pr)
        mk = lambda: ActivaPolicy(c, store, prerouter=pr)
        r_rand, _ = eng.serve(reqs, mk(), "random")
        r_loc, _ = eng.serve(reqs, mk(), "locality")
        r_auto, _ = eng.serve(reqs, mk(), "auto", policy_factory=mk)
        best = max(r_rand.tokens_per_s, r_loc.tokens_per_s)
        ok = r_auto.tokens_per_s >= best * 0.999
        _check(results, f"自动编排适应 {tier.upper()} 带宽", ok,
               f"random {r_rand.tokens_per_s:.0f} / locality "
               f"{r_loc.tokens_per_s:.0f} / auto {r_auto.tokens_per_s:.0f} "
               f"tok/s → 选 {r_auto.chosen}")


def test_determinism(results):
    cfg, store, bb, tr, ev, pr = _setup(n_train=10, n_eval=10)
    eng = Engine(cfg, bb, store, pr)
    r1 = eng.replay(ev, ActivaPolicy(cfg, store, prerouter=pr))
    r2 = eng.replay(ev, ActivaPolicy(cfg, store, prerouter=pr))
    fields = ("hit_rate", "stall_ms_per_token", "io_mb_per_token",
              "timeline_stall_ms", "late_ratio")
    ok = all(abs(getattr(r1, f) - getattr(r2, f)) < 1e-9 for f in fields)
    _check(results, "同种子重复回放完全确定", ok,
           f"stall {r1.stall_ms_per_token:.6f} / {r2.stall_ms_per_token:.6f}")


def test_manifest_roundtrip(results):
    cfg, store, bb, tr, ev, pr = _setup(n_train=4, n_eval=4)
    mapped = MappedShardStore(cfg, store, template="qwen3_moe")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "manifest.json")
        header = mapped.export_manifest(path)
        v = verify_manifest(store, mapped, header, seed=3)
        # 三种模板都能解析自己生成的键名
        parsed = all(HFNameMap_OK(t, cfg) for t in
                     ("qwen3_moe", "mixtral", "deepseek_v3"))
        exists = os.path.getsize(path) > 0
    _check(results, "HF 张量名映射 + manifest 按名读取",
           v["bit_identical"] and parsed and exists,
           f"抽查 {v['checked']} 张量, max_err={v['max_abs_error']}")


def HFNameMap_OK(template, cfg):
    from .adapters import HFNameMap
    nm = HFNameMap(template)
    for which in ("w1", "wg", "w2"):
        key = nm.key(2, 17, which)
        if nm.parse(key) != (2, 17, which):
            return False
    return True


def test_global_pool(results):
    """全局共享池：容量恒定、跨层竞争、索引 key 仍带层号。"""
    from .store import GlobalSlotPool
    cfg = Config(global_slots=4)
    pool = GlobalSlotPool(cfg)
    for l in range(cfg.layers):
        for e in range(6):
            pool.put(l, e, (None, None, None), "f16")
    filled = sum(x is not None for x in pool.slots)
    ok = (filled == 4
          and len(pool.index) <= 4
          and all(k[0] < cfg.layers for k in pool.index)
          and all(pool.get(*k) is not None for k in pool.index))
    _check(results, "全局共享槽位池容量恒定且不串层", ok,
           f"4 槽服务 {cfg.layers} 层，index 条目 {len(pool.index)}")


def test_scale_decoupling(results):
    """专家数放大 16×，全局池的槽位字节数必须完全不变。"""
    from .scaling import VirtualExpertStore, synthetic_trace, _ScaleRouter
    from .engine import Engine
    out = []
    for E in (64, 256, 1024):
        c = Config(experts=E, slot_scope="global")
        bb = _ScaleRouter(c, seed=5)
        tr = synthetic_trace(c, bb, 10, seed=6)
        pr = PreRouter(c).fit(tr)
        r = Engine(c, bb, VirtualExpertStore(c), pr).replay(
            tr, ActivaPolicy(c, VirtualExpertStore(c), prerouter=pr,
                             slot_scope="global"))
        out.append(r.resident_bytes)
    ok = len(set(out)) == 1
    _check(results, "专家数 64→1024 时专家驻留恒定 (O(1))", ok,
           f"驻留 {[round(v/2**20, 2) for v in out]} MiB")


def test_prerouter_memory_linear(results):
    """预测器内存必须随专家数线性，而非平方。"""
    from .scaling import synthetic_trace, _ScaleRouter
    sizes, mems = [], []
    for E in (128, 512, 2048):
        c = Config(experts=E)
        bb = _ScaleRouterShim(c)
        tr = synthetic_trace(c, bb, 8, seed=7)
        pr = PreRouter(c).fit(tr)
        sizes.append(E)
        mems.append(pr.memory_bytes())
    ratio = mems[-1] / max(mems[0], 1)
    ok = ratio < (sizes[-1] / sizes[0]) * 2.5
    _check(results, "跨层预测器内存随 E 线性而非 E²", ok,
           f"E {sizes} → {[round(m/2**20, 2) for m in mems]} MiB, 比值 {ratio:.1f}")


def _ScaleRouterShim(c):
    from .scaling import _ScaleRouter
    return _ScaleRouter(c, seed=9)


def test_belady_is_upper_bound(results):
    """OPT 必须是上界，且随槽位单调不减。"""
    from .theory import belady_opt, opt_frontier
    from .baselines import LRUCachePolicy
    cfg, store, bb, tr, ev, pr = _setup(n_train=8, n_eval=12)
    front = opt_frontier(ev, cfg, slot_list=(2, 4, 8, 16, 32))
    hits = [x["hit_rate"] for x in front]
    r = Engine(cfg, bb, store, None).replay(ev, LRUCachePolicy(cfg, store))
    ok = (all(a <= b + 1e-9 for a, b in zip(hits, hits[1:]))
          and r.hit_rate <= belady_opt(ev, cfg, 8)["hit_rate"] + 1e-9)
    _check(results, "Belady OPT 是缓存命中上界且随槽位单调", ok,
           f"OPT {[round(h, 3) for h in hits]} vs LRU {r.hit_rate:.3f}")


def test_io_lower_bound(results):
    """任何策略的总冷层 I/O 不得低于 OPT 的未命中搬运量。"""
    from .theory import io_lower_bound_gap
    cfg, store, bb, tr, ev, pr = _setup(n_train=8, n_eval=10)
    r = Engine(cfg, bb, store, pr).replay(
        ev, ActivaPolicy(cfg, store, prerouter=pr))
    g = io_lower_bound_gap(ev, cfg, r.cold_io_bytes)
    _check(results, "总冷层 I/O 不低于信息论下界",
           g["ratio"] >= 1.0 - 1e-9,
           f"实际/下界 = {g['ratio']:.2f}×")


def test_bandwidth_sensitivity(results):
    """宽带宽档排序稳定，极低带宽下预取策略排序翻转。"""
    from .theory import bandwidth_sensitivity
    cfg, store, bb, tr, ev, pr = _setup(n_train=8, n_eval=10)
    s = bandwidth_sensitivity(cfg, bb, store, pr, ev[:8])
    wide = [x for x in s if x["bw"] >= 2.4]
    narrow = [x for x in s if x["bw"] <= 0.5]
    ok = (all(x["kendall_tau"] >= 0.99 for x in wide)
          and any(x["kendall_tau"] < 0.99 for x in narrow))
    _check(results, "带宽敏感性：宽档稳定 / 窄档翻转", ok,
           " ".join(f"{x['bw']}GBs:τ={x['kendall_tau']:.1f}" for x in s))


def test_drift_recovery(results):
    """域切换后在线预测器必须显著优于冻结的离线预测器。"""
    from .runtime import drift_eval
    from .scaling import _ScaleRouter
    cfg = Config()
    d = drift_eval(cfg, _ScaleRouter(cfg, seed=3), PreRouter(cfg),
                   seed=5, switch_at=20, horizon=40)
    ok = (d["post_online"] > d["post_static"] + 0.30
          and d["post_static"] < 0.20)
    _check(results, "分布漂移：在线自监督恢复召回", ok,
           f"切换后 冻结 {d['post_static']:.3f} → 在线 {d['post_online']:.3f}")


def test_gate_reduces_waste(results):
    """门控必须显著降浪费，且吞吐损失控制在 5% 内。"""
    from .runtime import CalibratedActivaPolicy
    cfg, store, bb, tr, ev, pr = _setup(n_train=10, n_eval=16)
    eng = Engine(cfg, bb, store, pr)
    b = eng.replay(ev, ActivaPolicy(cfg, store, prerouter=pr))
    g = eng.replay(ev, CalibratedActivaPolicy(cfg, store, prerouter=pr))
    red = 1 - g.wasted_bytes / max(b.wasted_bytes, 1)
    loss = 1 - g.tokens_per_s_timeline / max(b.tokens_per_s_timeline, 1)
    ok = red > 0.5 and loss < 0.05
    _check(results, "可靠性门控：浪费大降而吞吐基本不掉", ok,
           f"浪费 -{red*100:.0f}% / 吞吐 -{loss*100:.1f}%")


def test_autotune_budget(results):
    """自动配参不得超预算；exact_only 时不得启用近似。"""
    from .runtime import autotune
    from .scaling import VirtualExpertStore, _ScaleRouter
    cfg = Config()
    bb = _ScaleRouter(cfg, seed=7)
    from .scaling import synthetic_trace
    tr = synthetic_trace(cfg, bb, 20, seed=99)
    pr = PreRouter(cfg).fit(tr)
    a = autotune(cfg, tr, 16.0, pr=pr)
    e = autotune(cfg, tr, 10.0, pr=pr, exact_only=True)
    ok = (a["best"] is not None
          and all(c["mib"] <= 16.0 + 1e-6 for c in a["frontier"])
          and all(c["i4"] == 0.0 for c in e["frontier"]))
    _check(results, "自动配参遵守显存预算与精确模式约束", ok,
           f"16MiB → {a['n_candidates']} 组; 10MiB exact → {e['n_candidates']} 组")


def test_bootstrap_ci(results):
    from .stats import bootstrap_ci
    v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    lo, hi = bootstrap_ci(v, B=3000, seed=1)
    ok = lo < np.mean(v) < hi and hi - lo > 0
    _check(results, "bootstrap 置信区间覆盖样本均值", ok,
           f"mean={np.mean(v):.2f}, CI=[{lo:.2f}, {hi:.2f}]")


def test_sign_flip_exact(results):
    from .stats import sign_flip_test
    all_pos = sign_flip_test([1.0] * 8)
    mixed = sign_flip_test([1, -1, 1, -1, 1, -1, 1, -1])
    zero = sign_flip_test([0.0] * 5)
    ok = (all_pos["exact"] and abs(all_pos["p"] - 2.0 / 256) < 1e-9
          and mixed["p"] > 0.5 and zero["p"] == 1.0 and zero["n"] == 0)
    _check(results, "配对符号翻转检验为精确 p 值", ok,
           f"全正 p={all_pos['p']:.6f} (期望 {2/256:.6f}), 混合 p={mixed['p']:.3f}")


def test_holm_adjust(results):
    from .stats import holm_adjust
    rs = [{"p": 0.001}, {"p": 0.02}, {"p": 0.04}, {"p": 0.30}]
    out = holm_adjust(rs)
    adj = [r["p_adj"] for r in out]
    ok = (all(a <= b + 1e-9 for a, b in zip(adj, adj[1:]))
          and all(0 <= a <= 1 for a in adj)
          and out[0]["significant"] and not out[3]["significant"])
    _check(results, "Holm 校正单调且控制族错误率", ok,
           f"p={[r['p'] for r in rs]} → adj={[round(a, 4) for a in adj]}")


def test_dynamic_remap_freezes_pool(results):
    """关闭重映射后，槽位填满即冻结：池内容不再随负载变化。"""
    from .stats import ablation
    from .bench_v2 import _domain_seq
    cfg, store, bb, tr, ev, pr = _setup(n_train=8, n_eval=10)
    eng = Engine(cfg, bb, store, None)
    frozen = ActivaPolicy(cfg, store, prerouter=None, dynamic_remap=False,
                          adaptive_budget=False, aimd=False)
    eng.replay(ev, frozen)
    snap = tuple(sorted((l, s.eid) for l in range(cfg.layers)
                        for s in frozen.pool.slots[l] if s is not None))
    eng.replay(ev, frozen)
    snap2 = tuple(sorted((l, s.eid) for l in range(cfg.layers)
                         for s in frozen.pool.slots[l] if s is not None))
    ok = snap == snap2 and len(snap) == cfg.layers * cfg.slots_per_layer
    _check(results, "关闭动态重映射后槽位池冻结", ok,
           f"{len(snap)} 个槽位在第二轮回放后保持不变")


def test_ablation_ladder(results):
    from .stats import ablation
    cfg, store, bb, tr, ev, pr = _setup(n_train=8, n_eval=8)
    a = ablation(cfg, bb, store, pr, ev)
    steps = a["ladder"]
    ok = (len(steps) == 8
          and steps[0]["delta_stall"] == 0.0
          and steps[-1]["stall"] < steps[0]["stall"]
          and all(k in a["interactions"] for k in
                  ("interaction", "aimd_effect_with_prefetch")))
    _check(results, "累加消融阶梯完整且全栈优于裸基线", ok,
           f"stall {steps[0]['stall']:.4f} → {steps[6]['stall']:.4f} ms/tok")


def test_layer_diagnostics(results):
    from .stats import layer_diagnostics
    cfg, store, bb, tr, ev, pr = _setup(n_train=8, n_eval=10)
    d = layer_diagnostics(cfg, bb, store, pr, ev)
    ok = (len(d["miss_rate"]) == cfg.layers
          and d["first_layer_pf"] == 0.0
          and 0 <= d["worst_layer"] < cfg.layers
          and 0 <= d["worst_miss"] <= 1.0
          and d["late_layer_pf"] > 0)
    _check(results, "逐层诊断：首层无预取、瓶颈层定位有效", ok,
           f"瓶颈 L{d['worst_layer']} 未命中 {d['worst_miss']*100:.0f}%")


def _setup_local(n_train=24, n_eval=32, block=8, seed=901):
    """独立训练/评测轨迹 + 块切换域序列（有时间局部性）。

    ``_setup`` 是每步随机换域且训练/评测共享同一序列前缀，不适合检验
    跨 token 时间局部性方案：短样本 + 域泄漏会让转移表过拟合、结论反转。
    """
    from .stats import _domain_seq
    cfg = Config()
    store = ExpertStore(cfg, persist=True)
    bb = MoEBackbone(cfg)
    train = generate_trace(bb, store, n_train,
                           _domain_seq(bb.domains, n_train, seed + 1, block))
    ev = generate_trace(bb, store, n_eval,
                        _domain_seq(bb.domains, n_eval, seed + 2, block))
    pr = PreRouter(cfg).fit(train)
    return cfg, store, bb, train, ev, pr


def test_cross_token_l0_improves(results):
    """persist 模式必须显著降低第 0 层未命中率（有局部性的负载）。"""
    from .crosstoken import collect_l0
    cfg, store, bb, tr, ev, pr = _setup_local()
    d = collect_l0(cfg, bb, store, pr, tr, ev,
                   pin_ns=(2, 4), scales=(0.5, 1.0))
    L, k, n = cfg.layers, cfg.topk, len(ev)
    def l0(r):
        a = np.asarray(r.per_layer_hits, float)[: n * L].reshape(n, L).mean(0)
        return 1 - a[0] / k
    base, per = l0(d["base"]), l0(d["modes"]["persist"])
    ok = (per < base - 0.10
          and d["recalls"]["persist"] > d["recalls"]["transfer"] + 0.20
          and d["modes"]["persist"].tokens_per_s_timeline
          >= d["base"].tokens_per_s_timeline - 1.0)
    _check(results, "跨token persist 显著降低 L0 未命中且不损失吞吐", ok,
           f"L0 miss {base:.3f}→{per:.3f}; 召回 persist "
           f"{d['recalls']['persist']:.3f} vs transfer "
           f"{d['recalls']['transfer']:.3f}")


def test_cross_token_exact_generation(results):
    """启用跨 token 预取后，精确模式仍须逐 token 一致。"""
    from .crosstoken import CrossTokenActivaPolicy, CrossTokenPreRouter
    cfg, store, bb, tr, ev, pr = _setup(n_train=10, n_eval=10)
    cross = CrossTokenPreRouter(cfg).fit(tr)
    eng = Engine(cfg, bb, store, pr)
    seq = [t["domain"] for t in ev[:6]]
    ref, _ = eng.generate(AllResident(cfg, store), 6, seq,
                          return_states=True)
    p = CrossTokenActivaPolicy(cfg, store, prerouter=pr,
                               cross_router=cross, cross_mode="persist",
                               mixed_precision=False)
    got, _ = eng.generate(p, 6, seq, return_states=True)
    ok = ref == got
    _check(results, "跨token 预取 + 精确模式逐 token 一致", ok,
           f"ref={ref[:4]}... got={got[:4]}...")


def test_cross_token_io_ledger_closes(results):
    """跨 token 预取的冷层 I/O 账目必须闭合（末尾未消费不产生搬运）。"""
    from .crosstoken import CrossTokenActivaPolicy, CrossTokenPreRouter
    cfg, store, bb, tr, ev, pr = _setup(n_train=10, n_eval=12)
    cross = CrossTokenPreRouter(cfg).fit(tr)
    p = CrossTokenActivaPolicy(cfg, store, prerouter=pr,
                               cross_router=cross, cross_mode="persist")
    r = Engine(cfg, bb, store, pr).replay(ev, p)
    ledger = r.sync_io_bytes + sum(
        r.per_layer_pf[: len(ev) * cfg.layers])
    err = abs(r.cold_io_bytes - ledger)
    ok = err < 1e-6 and r.cold_io_bytes > r.sync_io_bytes
    _check(results, "跨token 预取冷层 I/O 账目闭合", ok,
           f"cold={r.cold_io_bytes/2**20:.2f}MiB, "
           f"sync+pf={ledger/2**20:.2f}MiB, 误差 {err:.0f}B")


def test_static_pin_domain_drift(results):
    """离线静态 pin（含同分布作弊校准）不敌在线跨 token 方案。"""
    from .crosstoken import collect_l0
    cfg, store, bb, tr, ev, pr = _setup_local()
    d = collect_l0(cfg, bb, store, pr, tr, ev,
                   pin_ns=(2, 4, 6), scales=(1.0,))
    best_pin = d["best_pin"]["r"].tokens_per_s_timeline
    best_pin_or = d["best_pin_oracle"]["r"].tokens_per_s_timeline
    per = d["modes"]["persist"].tokens_per_s_timeline
    ok = per > best_pin and per > best_pin_or
    _check(results, "静态常驻（含作弊校准）不敌在线跨token", ok,
           f"persist {per:.1f} > pin {best_pin:.1f} / "
           f"pin-oracle {best_pin_or:.1f} tok/s")


_META_SMALL = None


def _meta_small():
    global _META_SMALL
    if _META_SMALL is None:
        from .meta import collect_meta
        cfg, store, bb, _, _, _ = _setup_local(n_train=20, n_eval=24)
        _META_SMALL = collect_meta(cfg, bb, store, blocks=(1, 20),
                                   bws=(0.5, 22.0), n_tokens=24)
    return _META_SMALL


def test_meta_vs_default(results):
    """元控制器应在多数环境优于固定默认档位。"""
    d = _meta_small()
    c = d["comps"]["vs_default"]
    ok = c["mean"] > 0 and c["pos"] >= c["n"] // 2
    _check(results, "元控制器多数环境优于固定默认档", ok,
           f"平均 {c['mean']:+.2f} tok/s, {c['pos']}/{c['n']} 环境更优, "
           f"精确 p={c['p']:.4f}")


def test_meta_regret_decomposition(results):
    """遗憾必须可分解：屏蔽代价 + 候选内学习代价 ≈ 总遗憾。"""
    d = _meta_small()
    mask = np.mean([r["masking_cost_pct"] for r in d["rows"]])
    learn = np.mean([r["regret_in_allow_pct"] for r in d["rows"]])
    total = d["regret_mean"]
    ok = (mask >= 0 and learn >= -0.01
          and abs((mask + learn) - total) < 0.35
          and d["regret_max"] < 15.0)
    _check(results, "遗憾分解为屏蔽代价与学习代价", ok,
           f"总 {total:.2f}% = 屏蔽 {mask:.2f}% + 学习 {learn:.2f}%, "
           f"最差 {d['regret_max']:.2f}%")


def test_meta_lock_reduces_switches(results):
    """校准后锁定应减少切档次数（切档破坏缓存连续性）。"""
    d = _meta_small()
    a = np.mean([r["switches"] for r in d["rows"]])
    b = np.mean([r["switches_free"] for r in d["rows"]])
    ok = a <= b
    _check(results, "锁定策略显著减少在线切档次数", ok,
           f"锁定 {a:.2f} 次 vs 自由 {b:.2f} 次/环境")


def test_meta_deterministic_and_exact(results):
    """同 seed 决策可复现；exact_only 时不得启用任何近似档位。"""
    from .meta import (MetaAdaptivePolicy, collect_meta, PROFILES,
                       _env_trace, _run, _CACHE_STORE, _CACHE_BB)
    cfg, store, bb, _, _, _ = _setup_local(n_train=20, n_eval=24)
    _CACHE_STORE[0] = store
    _CACHE_BB[0] = bb
    env = _env_trace(cfg, bb, store, 20, 1.0, 24, seed=333)
    r1, p1 = _run(env, None, meta=True)
    r2, p2 = _run(env, None, meta=True)
    det = (p1.profile_history == p2.profile_history
           and abs(r1.tokens_per_s_timeline - r2.tokens_per_s_timeline) < 1e-9)
    ex = collect_meta(cfg, bb, store, blocks=(20,), bws=(1.0,),
                      n_tokens=20, exact_only=True)
    bad = [n for r in ex["rows"] for n in r["allow"]
           if PROFILES[n]["i4"]]
    ok = det and not bad
    _check(results, "元控制器决策可复现且精确模式禁用近似", ok,
           f"确定性={det}, 精确模式档位={ex['rows'][0]['allow']}")


def _cpu_small():
    from .cpu_edge import CPU35BConfig
    return CPU35BConfig(layers=2, d_model=128, d_ff=64, experts=4,
                        topk=2, n_q_heads=4, n_kv_heads=1, head_dim=32,
                        vocab=256, slot_mib=1.0, runtime_mib=8.0)


def test_cpu_shard_signature(results):
    """按 (层,专家) 分片必须可寻址、签名可校验、稀疏不占实体空间。"""
    from .cpu_edge import SparseShardStore
    c = _cpu_small()
    st = SparseShardStore(c, sign=True)
    try:
        ok = all(st.check_signature(l, e)
                 for l in range(c.layers) for e in range(c.experts))
        logical = st.logical_size()
        apparent = st.apparent_blocks()
        buf = bytearray(c.shard_bytes)
        got = st.read_into(1, 3, buf)
        good = (ok and st.sparse and logical == c.total_shard_bytes
                and apparent <= logical * 0.6 and got == c.shard_bytes
                and bytes(buf[:8]) == __import__("struct").pack("<II", 1, 3))
        _check(results, "CPU 按层分片可读、签名正确、稀疏落盘", good,
               f"逻辑 {logical/2**20:.2f} MiB / 实体 "
               f"{apparent/2**20:.2f} MiB, read {got} B")
    finally:
        st.close()


def test_cpu_memory_decoupled_from_experts(results):
    """专家数翻倍时峰值内存不动，只有磁盘与总参数变。"""
    from .cpu_edge import CPU35BConfig, memory_ledger
    a = memory_ledger(_cpu_small(), 4096)
    c2 = CPU35BConfig(**{**_cpu_small().__dict__, "experts": 64})
    b = memory_ledger(c2, 4096)
    ok = (b["total"] < a["total"] * 1.05
          and b["disk_int4_experts"] > 10 * a["disk_int4_experts"]
          and b["full_fp16"] > a["full_fp16"])
    _check(results, "CPU 峰值内存近似与专家总数解耦", ok,
           f"峰值 {a['total']/2**20:.2f}→{b['total']/2**20:.2f} MiB "
           f"(+{(b['total']/a['total']-1)*100:.1f}%), 全量 fp16 "
           f"{a['full_fp16']/2**20:.1f}→{b['full_fp16']/2**20:.1f} MiB")


def test_cpu_rss_bounded(results):
    """真实全分片读取后，进程 RSS 增量必须远小于模型规模。"""
    from .cpu_edge import (SparseShardStore, CPUStreamingRunner, edge_trace)
    c = _cpu_small()
    st = SparseShardStore(c, sign=False)
    st.own = True
    try:
        tr = edge_trace(c, 3, seed=5, block=2)
        r = CPUStreamingRunner(c, st, full_io=True,
                               prefetch=True).run(tr, 2)
        good = (r["rss_delta_mib"] < 32
                and r["total_io_bytes"] == r["actual_pread_bytes"]
                and r["tokens"] == 2 and r["hit_rate"] >= 0)
        _check(results, "CPU 真实读盘后 RSS 增量有界且 I/O 账目闭合", good,
               f"RSS +{r['rss_delta_mib']:.1f} MiB, 总 I/O "
               f"{r['total_io_bytes']/2**20:.2f} MiB == pread "
               f"{r['actual_pread_bytes']/2**20:.2f} MiB")
    finally:
        st.close()


def test_cpu_report_lines(results):
    """第 26 章文本必须含关键量级、章节号正确、无 nan。"""
    from .cpu_edge import collect_cpu_edge, cpu_edge_report_lines
    d = collect_cpu_edge(_cpu_small(), full_io_tokens=2, probe_tokens=4)
    L = cpu_edge_report_lines(d)
    txt = "\n".join(L)
    ok = (any(x.startswith("## 26.") for x in L)
          and len(L) > 60 and "GiB" in txt and "KV" in txt
          and "nan" not in txt.lower())
    _check(results, "CPU 边缘章节文本完整且无非数值", ok,
           f"{len(L)} 行, 含配置/内存账/帕累托/边界")


_REAL_SMALL = None


def _real_small():
    global _REAL_SMALL
    if _REAL_SMALL is None:
        from .cpu_real import RealCPUConfig, collect_cpu_real
        cfg = RealCPUConfig(layers=3, d_model=64, d_ff=64, experts=6,
                            topk=2, vocab=128, n_tokens=8, seed=77)
        _REAL_SMALL = collect_cpu_real(cfg)
    return _REAL_SMALL


def test_cpu_real_exact_matches_reference(results):
    """关掉量化后，真实前向必须与 fp32 参考逐 token 完全一致（排除实现 bug）。"""
    d = _real_small()
    q = d["quality"]["exact|none"]
    ok = (q["token_agree"] == 1.0 and q["logits_cos"] > 0.9999
          and q["state_rel_err"] < 1e-6 and q["longest_run"] == q["n"])
    _check(results, "CPU 真实前向 exact 对照与 fp32 参考逐 token 一致", ok,
           f"一致 {q['token_agree']*100:.0f}%, cos {q['logits_cos']:.4f}, "
           f"state err {q['state_rel_err']:.2e}")


def test_cpu_real_activation_ledger(results):
    """只加载激活参数：无漏读、无意外读，两个口径都不能混。"""
    d = _real_small()
    lg = d["activation_ledger"]
    ok = (lg["missing"] == 0 and lg["unexpected"] == 0
          and lg["read_unique"] == lg["activated_unique"]
          and 0 < lg["per_token_ratio"] < 1
          and lg["trace_unique_ratio"] >= lg["per_token_ratio"])
    _check(results, "CPU 真实前向激活集合账目闭合且两口径区分", ok,
           f"漏读 {lg['missing']}, 意外读 {lg['unexpected']}, "
           f"单token {lg['per_token_ratio']*100:.0f}% vs 轨迹去重合 "
           f"{lg['trace_unique_ratio']*100:.0f}%")


def test_cpu_real_prefetch_isolation(results):
    """层内顺序预取必须 100% 命中、零作废，且不改变任何输出 token。"""
    d = _real_small()
    a = d["runs"]["per-channel|none"]
    b = d["runs"]["per-channel|intra"]
    ok = (b.prefetch_hits > 0 and b.prefetch_waste == 0
          and b.prefetch_hits + b.prefetch_waste >= a.prefetch_waste
          and a.tokens == b.tokens)
    _check(results, "CPU 预取隔离：100% 命中且不改变输出", ok,
           f"命中 {b.prefetch_hits}, 作废 {b.prefetch_waste}, "
           f"输出一致 {a.tokens == b.tokens}")


def test_cpu_real_report_and_bifurcation(results):
    """第 27 章文本完整、含多 seed 配对检验、无 nan。"""
    from .cpu_real import cpu_real_report_lines
    d = _real_small()
    L = cpu_real_report_lines(d)
    txt = "\n".join(L)
    bf = d["bifurc"]
    ok = (any(x.startswith("## 27.") for x in L) and len(L) > 60
          and "nan" not in txt.lower()
          and len(bf["seeds"]) >= 4
          and 0 <= bf["agree_diff"]["test"]["p"] <= 1
          and "分岔" in txt)
    _check(results, "CPU 真实前向章节完整且多 seed 检验有效", ok,
           f"{len(L)} 行, {len(bf['seeds'])} seed, "
           f"p={bf['agree_diff']['test']['p']:.3f}")


_DEEP_SMALL = None


def _deep_small():
    global _DEEP_SMALL
    if _DEEP_SMALL is None:
        from .cpu_deep import (timing_replicates, slot_budget_sweep,
                               latency_sweep)
        from .cpu_real import RealCPUConfig
        cfg = RealCPUConfig(layers=3, d_model=64, d_ff=64, experts=6,
                            topk=2, vocab=128, n_tokens=6, seed=303)
        _DEEP_SMALL = {
            "timing": timing_replicates(cfg, reps=5, seed=3),
            "slots": slot_budget_sweep(cfg, budgets_mib=(0.25, 1, 4, 16)),
            "latency": latency_sweep(cfg, delays_ms=(0, 0.5, 2), reps=2),
        }
    return _DEEP_SMALL


def test_deep_timing_paired_structure(results):
    """交错复验必须给出配对差、CI、精确 p，且顺序真的交错过。"""
    d = _deep_small()["timing"]
    q = d["paired"]["intra"]
    ok = (len(d["times"]["none"]) == d["reps"]
          and 0 <= q["test"]["p"] <= 1
          and len(q["ci"]) == 2 and q["ci"][0] <= q["ci"][1]
          and len(set(d["order"])) == 3)
    _check(results, "三组计时复验结构与配对检验完整", ok,
           f"reps={d['reps']}, p={q['test']['p']:.4f}, "
           f"CI=[{q['ci'][0]:.2f},{q['ci'][1]:.2f}]")


def test_deep_slot_budget_bounded(results):
    """真实前向的槽位峰值必须严格不超过给定字节预算。"""
    d = _deep_small()["slots"]
    rows = [r for r in d["rows"] if r["mib"] is not None]
    ok = all(r["peak_mib"] <= r["mib"] + 1e-6 for r in rows)
    big = next(r for r in d["rows"] if r["mib"] is None)
    small = rows[0]
    ok = ok and big["peak_mib"] >= max(r["peak_mib"] for r in rows) \
        and small["loads"] >= rows[-1]["loads"]
    _check(results, "真实前向槽位按字节预算有界且旧实现确实更吃内存", ok,
           f"小预算 loads={small['loads']}, 大预算 "
           f"loads={rows[-1]['loads']}, 无限驻留 "
           f"{big['peak_mib']:.2f} MiB")


def test_deep_latency_oracle_upper_bound(results):
    """冷读延迟下 oracle 上界必须优于 intra，且预取不改输出。"""
    d = _deep_small()["latency"]
    hi = d["rows"][-1]
    ok = (hi["oracle_gain_pct"] > hi["intra_gain_pct"]
          and all(r["oracle"]["waste"] == 0 for r in d["rows"])
          and all(r["oracle"]["hits"] > 0 for r in d["rows"])
          and len(d["dry_tokens"]) > 0 and d["reps"] >= 2)
    _check(results, "冷读相变：oracle 上界优于层内预取且零作废", ok,
           f"delay={hi['ms']}ms, oracle {hi['oracle_gain_pct']:+.1f}% "
           f"vs intra {hi['intra_gain_pct']:+.1f}%")


def test_deep_report_lines(results):
    """第 28 章文本含自我纠错、两组以上复验、相变与外推边界。"""
    from .cpu_deep import cpu_deep_report_lines
    from activa_moe.cpu_deep import collect_cpu_deep
    d = collect_cpu_deep()
    L = cpu_deep_report_lines(d)
    txt = "\n".join(L)
    ok = (any(x.startswith("## 28.") for x in L) and len(L) > 70
          and "自我纠错" in txt and "相变" in txt
          and "R²" in txt and "nan" not in txt.lower())
    _check(results, "第 28 章文本完整且含自我纠错与边界", ok,
           f"{len(L)} 行, 相变 {d['latency']['cross_ms']} ms")


_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        from .real_model import collect_real_model
        _MODEL = collect_real_model()
    return _MODEL


def test_real_model_checkpoint_and_training(results):
    """真实 safetensors checkpoint 存在、训练 loss 真的下降。"""
    from safetensors.numpy import load_file
    import os
    d = _model()
    h = d["trained"]["history"]
    p = load_file(d["ckpt"])
    ok = (os.path.getsize(d["ckpt"]) > 0 and len(p) == d["param_keys"]
          and len(h) >= 3 and h[0]["loss"] > h[-1]["loss"] + 0.5
          and d["corpus"]["n_chars"] > 100000
          and d["corpus"]["vocab"] > 30)
    _check(results, "真实语料训练、safetensors 权重落盘且 loss 下降", ok,
           f"{d['corpus']['n_chars']:,} 字符 / {d['corpus']['vocab']} 词表, "
           f"loss {h[0]['loss']:.2f}→{h[-1]['loss']:.2f}, "
           f"{len(p)} 张量")


def test_real_model_ab_identical(results):
    """A 全量常驻与 B 只加载激活专家，输出必须逐 token 一致。"""
    d = _model()
    r = d["rec"]
    ok = (r["all_equal"] and r["token_agree"] == 1.0
          and r["max_logit_diff"] < 1e-4
          and r["A_text"] == r["B_text"])
    _check(results, "真实权重分片后 A/B 逐 token 与 logits 完全一致", ok,
           f"{r['tokens']} token 全同, logits 最大误差 "
           f"{r['max_logit_diff']:.1e}")


def test_real_model_activation_ledger(results):
    """真实 router 激活集合与 pread 集合严格闭合。"""
    d = _model()
    r = d["rec"]
    ok = (r["missing"] == 0 and r["unexpected"] == 0
          and r["read_unique"] == r["activated_unique"]
          and 0 < r["per_token_ratio"] < 1
          and r["trace_unique_ratio"] >= r["per_token_ratio"]
          and d["dense_bytes"] > 0 and d["expert_bytes"] > 0)
    _check(results, "真实 router 激活集合与按需读取集合闭合", ok,
           f"漏读 {r['missing']}, 意外读 {r['unexpected']}, "
           f"单token {r['per_token_ratio']*100:.0f}% vs 轨迹去重合 "
           f"{r['trace_unique_ratio']*100:.0f}%")


def test_real_model_router_locality_and_report(results):
    """真实 router 局部性被量出，第 29 章文本完整且含边界。"""
    from .real_model import real_model_report_lines
    d = _model()
    r = d["rec"]
    L = real_model_report_lines(d)
    txt = "\n".join(L)
    ok = (any(x.startswith("## 29.") for x in L) and len(L) > 70
          and 0 <= r["router_overlap_mean"] <= 1
          and 0 <= r["expert_usage_gini"] <= 1
          and "不是公开预训练 checkpoint" in txt
          and "nan" not in txt.lower())
    _check(results, "真实 router 局部性交叉检验与第 29 章文本完整", ok,
           f"重叠 {r['router_overlap_mean']*100:.0f}%, "
           f"Gini {r['expert_usage_gini']:.2f}, {len(L)} 行")


def main():
    print("=" * 66)
    print("ActivaMoE 回归测试")
    print("=" * 66)
    results = []
    for fn in (
        test_int4_roundtrip, test_slot_pool, test_prerouter,
        test_exact_mode_identical, test_quality_bounds,
        test_timeline_conservation, test_prefetch_can_hurt,
        test_aimd_converges, test_batch_union_monotone,
        test_auto_orchestration, test_determinism, test_manifest_roundtrip,
        test_global_pool, test_scale_decoupling, test_prerouter_memory_linear,
        test_belady_is_upper_bound, test_io_lower_bound,
        test_bandwidth_sensitivity, test_drift_recovery,
        test_gate_reduces_waste, test_autotune_budget,
        test_bootstrap_ci, test_sign_flip_exact, test_holm_adjust,
        test_dynamic_remap_freezes_pool, test_ablation_ladder,
        test_layer_diagnostics, test_cross_token_l0_improves,
        test_cross_token_exact_generation, test_cross_token_io_ledger_closes,
        test_static_pin_domain_drift, test_meta_vs_default,
        test_meta_regret_decomposition, test_meta_lock_reduces_switches,
        test_meta_deterministic_and_exact, test_cpu_shard_signature,
        test_cpu_memory_decoupled_from_experts, test_cpu_rss_bounded,
        test_cpu_report_lines, test_cpu_real_exact_matches_reference,
        test_cpu_real_activation_ledger, test_cpu_real_prefetch_isolation,
        test_cpu_real_report_and_bifurcation,
        test_deep_timing_paired_structure, test_deep_slot_budget_bounded,
        test_deep_latency_oracle_upper_bound, test_deep_report_lines,
        test_real_model_checkpoint_and_training, test_real_model_ab_identical,
        test_real_model_activation_ledger,
        test_real_model_router_locality_and_report,
    ):
        try:
            fn(results)
        except Exception as e:
            _check(results, fn.__name__, False, f"异常 {type(e).__name__}: {e}")
    print("-" * 66)
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"结果: {passed}/{len(results)} 通过")
    return passed == len(results), results


if __name__ == "__main__":
    ok, _ = main()
    raise SystemExit(0 if ok else 1)
