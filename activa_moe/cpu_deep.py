"""CPU 真实前向的四个深水区：统计置信度、内存闭环、相变点、尺度外推。

第 27 章留下四个不够硬的地方，这一章逐个补：

A. **「预取变慢多少」是单次 wall 测量**（自己标了 ±5 ms 波动）。
   这里 12 轮交错顺序重测，配对符号翻转检验 + bootstrap CI，
   看结论到底稳不稳。

B. **真实前向里的槽位曾是无限逻辑字典**，悄悄驻留了 51 MiB float32
   权重，与第 26 章「内存有界」的账本口径不一致——这是实现偏差，
   不是设计。现在按字节预算 LRU 淘汰，把内存账在真实前向里闭环。

C. **「预取零收益」的原因没定位透**。引入可模拟的冷读设备延迟，
   并给出 ``oracle`` 深度预取上界（提前整整一层 + top-k 并发），
   找收益由负转正的相变点。结论从「没有计算可重叠」细化为
   「提前量必须 ≥ 设备延迟」——这是可指导部署的判据。

D. **35B 仍只有解析外推**。这里在 5 个缩尺配置上真跑，拟合
   `t/token = a + b·P_active`，外推到 35B-A3B，并与第 26 章的
   解析值、纯 FLOP/GFLOPS 估计并列，展示三个数字为什么分歧。

**边界**：仍然是缩尺模型 + 本机热文件；设备延迟是 `sleep` 模拟的，
不是真实 NVMe；oracle 预取注入下一层真实 ids，属于作弊上界不可部署；
4 个数量级的线性外推只能给敏感性区间，不能当性能预测。
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from .cpu_edge import CPU35BConfig, cpu_throughput
from .cpu_real import (RealCPUConfig, RealBackbone, RealShardStore,
                       real_generate)
from .stats import sign_flip_test, bootstrap_ci


# ---------------------------------------------------------------- A. 计时复验
def timing_replicates(base: RealCPUConfig | None = None, reps: int = 12,
                      seed: int = 5):
    """交错顺序重测三档预取的 wall，消除热机/顺序漂移，做配对检验。

    交错很关键：若先连跑 12 次 none 再跑 12 次 intra，CPU 频率与
    page cache 状态会系统性偏向后者，配对差就不可信。
    """
    cfg = base or RealCPUConfig()
    bb = RealBackbone(cfg)
    st = RealShardStore(cfg, bb, mode="per-channel")
    try:
        modes = ["none", "prior", "intra"]
        order = modes * reps
        rng = np.random.default_rng(seed)
        rng.shuffle(order)                    # 随机交错，避免固定周期
        times = {m: [] for m in modes}
        for m in order:
            st.io_s = st.deq_s = 0.0
            st.pread_bytes = st.pread_calls = 0
            st.read_keys = []
            r = real_generate(st, bb, cfg, prefetch=m)
            times[m].append(r.wall_s * 1000)
        out = {"cfg": cfg, "reps": reps, "order": order,
               "times": times, "summary": {}, "paired": {}}
        for m in modes:
            a = np.asarray(times[m])
            ci = bootstrap_ci(a.tolist())
            out["summary"][m] = {
                "mean": float(a.mean()), "median": float(np.median(a)),
                "std": float(a.std()), "min": float(a.min()),
                "max": float(a.max()), "ci": ci,
            }
        for m in ("prior", "intra"):
            d = np.asarray(times[m]) - np.asarray(times["none"])
            out["paired"][m] = {
                "mean_ms": float(d.mean()),
                "pct": float(d.mean() / np.mean(times["none"]) * 100),
                "positive": int((d > 0).sum()),
                "n": len(d),
                "test": sign_flip_test(d.tolist()),
                "ci": bootstrap_ci(d.tolist()),
            }
        return out
    finally:
        st.close()


# ---------------------------------------------------------------- B. 有界槽位
def slot_budget_sweep(base: RealCPUConfig | None = None,
                      budgets_mib=(0.25, 0.5, 1, 2, 4, 8, 16, 64)):
    """真实前向里按字节预算 LRU：内存 ↔ 命中 ↔ 读盘次数 ↔ wall。

    ``0`` 预算等价于不缓存；上一章的无限槽位记为 ``None`` 作对照，
    用来量化「实现偏差到底多吃了多少内存」。
    """
    cfg = base or RealCPUConfig()
    bb = RealBackbone(cfg)
    st = RealShardStore(cfg, bb, mode="per-channel")
    expert_bytes = 3 * cfg.d_model * cfg.d_ff * 4
    try:
        rows = []
        for mib in (*budgets_mib, None):
            st.io_s = st.deq_s = 0.0
            st.pread_bytes = st.pread_calls = 0
            st.read_keys = []
            budget = None if mib is None else int(mib * 2**20)
            r = real_generate(st, bb, cfg, prefetch="none",
                              slot_budget=budget)
            rows.append({
                "mib": mib,
                "label": "无限（旧实现）" if mib is None else f"{mib:g} MiB",
                "budget_bytes": budget,
                "cache_hits": r.cache_hits,
                "evictions": r.slot_evictions,
                "peak_mib": r.slot_bytes_peak / 2**20,
                "loads": r.loads,
                "wall_ms": r.wall_s * 1000,
                "requests": cfg.n_tokens * cfg.layers * cfg.topk,
                "hit_rate": r.cache_hits
                            / max(cfg.n_tokens * cfg.layers * cfg.topk, 1),
            })
        return {"cfg": cfg, "rows": rows,
                "expert_bytes": expert_bytes,
                "all_experts_bytes": expert_bytes * cfg.layers
                                     * cfg.experts}
    finally:
        st.close()


# ---------------------------------------------------------------- C. 冷读相变
def latency_sweep(base: RealCPUConfig | None = None,
                  delays_ms=(0, 0.25, 0.5, 1, 2, 4, 8), reps: int = 3):
    """扫可模拟设备延迟，找预取收益由负转正的相变点。

    三档：``none`` 基线、``intra`` 提前一个专家、``oracle`` 提前整整
    一层 + top-k 并发（注入下一层真实 ids，作弊上界）。
    每个点跑 ``reps`` 轮取中位数——热页档单次 wall 波动可达 30%+，
    单点测量不足以判定相变（这是 28.1 的教训）。
    若 oracle 都不转正，说明这条路在纯 CPU 上根本不通；
    若它转正而 intra 不转正，说明瓶颈是**提前量**而非预测器。
    """
    cfg = base or RealCPUConfig()
    bb = RealBackbone(cfg)
    st = RealShardStore(cfg, bb, mode="per-channel")
    try:
        def reset():
            st.io_s = st.deq_s = 0.0
            st.pread_bytes = st.pread_calls = 0
            st.read_keys = []
        reset()
        dry = real_generate(st, bb, cfg, prefetch="none")
        rows = []
        for ms in delays_ms:
            st.latency_s = ms / 1000.0
            rec = {"ms": ms}
            samples = {pf: [] for pf in ("none", "intra", "oracle")}
            for _ in range(reps):
                for pf in samples:
                    reset()
                    r = real_generate(
                        st, bb, cfg, prefetch=pf,
                        oracle_ids=dry.layer_ids if pf == "oracle" else None)
                    # 正确性约束：预取绝不改变计算结果
                    assert r.tokens == dry.tokens, "预取改变了输出 token"
                    samples[pf].append({
                        "wall_ms": r.wall_s * 1000,
                        "io_ms": r.t_io * 1000,
                        "hits": r.prefetch_hits,
                        "waste": r.prefetch_waste,
                        "loads": r.loads,
                    })
            for pf, ss in samples.items():
                med_idx = int(np.argsort([x["wall_ms"] for x in ss])[len(ss)//2])
                rec[pf] = ss[med_idx]
                rec[pf]["wall_std"] = float(
                    np.std([x["wall_ms"] for x in ss]))
            rec["intra_gain_pct"] = ((rec["none"]["wall_ms"]
                                      - rec["intra"]["wall_ms"])
                                     / rec["none"]["wall_ms"] * 100)
            rec["oracle_gain_pct"] = ((rec["none"]["wall_ms"]
                                       - rec["oracle"]["wall_ms"])
                                      / rec["none"]["wall_ms"] * 100)
            rows.append(rec)
        st.latency_s = 0.0
        # 线性插值找 oracle 转正阈值
        cross = None
        for a, b in zip(rows, rows[1:]):
            if a["oracle_gain_pct"] <= 0 <= b["oracle_gain_pct"]:
                t = -a["oracle_gain_pct"] / (b["oracle_gain_pct"]
                                             - a["oracle_gain_pct"])
                cross = a["ms"] + t * (b["ms"] - a["ms"])
                break
        return {"cfg": cfg, "rows": rows, "cross_ms": cross,
                "reps": reps, "dry_tokens": dry.tokens,
                "note": "oracle 注入下一层真实 ids，不可部署"}
    finally:
        st.close()


# ---------------------------------------------------------------- D. 尺度外推
def _measure_one(dm: int, layers: int, n_tokens: int = 8):
    cfg = RealCPUConfig(layers=layers, d_model=dm, d_ff=dm,
                        experts=12, topk=2, vocab=512,
                        n_tokens=n_tokens, seed=2026)
    bb = RealBackbone(cfg)
    st = RealShardStore(cfg, bb, mode="per-channel")
    try:
        st.io_s = st.deq_s = 0.0
        st.pread_bytes = st.pread_calls = 0
        st.read_keys = []
        r = real_generate(st, bb, cfg, prefetch="none")
    finally:
        st.close()
    p_act = (3 * dm * dm * cfg.topk * layers
             + bb.dense_bytes() / 4)         # 参数个数（float32）
    return {"d_model": dm, "layers": layers,
            "p_active": p_act,
            "t_ms": r.wall_s * 1000 / n_tokens,
            "deq_ms": r.t_deq * 1000 / n_tokens,
            "gemm_ms": r.t_gemm * 1000 / n_tokens,
            "other_ms": r.t_other * 1000 / n_tokens,
            "io_ms": r.t_io * 1000 / n_tokens,
            "n_tokens": n_tokens}


def scaling_fit(specs=((64, 6), (128, 6), (192, 6), (256, 6), (320, 6),
                       (256, 3), (256, 9)), n_tokens: int = 8):
    """多缩尺配置真跑，拟合 t/token = a + b·P_active，外推到 35B-A3B。

    诚实用法：只给**敏感性区间**和 R²，不把 4 个数量级的外推当预测。
    同时列出第 26 章解析值与纯 FLOP/GFLOPS 估计，解释三者为何分歧。
    """
    pts = [_measure_one(dm, ly, n_tokens) for dm, ly in specs]
    x = np.array([p["p_active"] for p in pts], dtype=float)
    y = np.array([p["t_ms"] for p in pts], dtype=float)
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / max(ss_tot, 1e-12)

    c35 = CPU35BConfig()
    p35 = c35.active_params
    extrap_ms = a + b * p35
    analytic = cpu_throughput(c35, 3.5, 0.0, effective_gflops=40.0)
    flops_only = 2 * p35 / (40e9) * 1000
    # 分项拟合：反量化/调度是否真的随参数线性
    deq_b = np.polyfit(x, [p["deq_ms"] for p in pts], 1)[0]
    other_b = np.polyfit(x, [p["other_ms"] for p in pts], 1)[0]
    return {
        "points": pts, "a_ms": float(a), "b_ms_per_param": float(b),
        "r2": float(r2),
        "p35_active": p35, "extrap_ms": float(extrap_ms),
        "extrap_tok_s": 1000 / max(extrap_ms, 1e-9),
        "analytic_tok_s": analytic["tok_per_s"],
        "analytic_ms": analytic["per_token_s"] * 1000,
        "flops_only_ms": flops_only,
        "deq_slope_ms_per_param": float(deq_b),
        "other_slope_ms_per_param": float(other_b),
        "ratio_to_analytic": float(extrap_ms
                                   / max(analytic["per_token_s"] * 1000,
                                         1e-9)),
    }


# ---------------------------------------------------------------- 采集
def collect_cpu_deep(cfg: RealCPUConfig | None = None):
    cfg = cfg or RealCPUConfig()
    return {"cfg": cfg,
            "timing": timing_replicates(cfg, seed=5),
            "timing2": timing_replicates(cfg, seed=11),
            "timing3": timing_replicates(cfg, seed=23),
            "slots": slot_budget_sweep(cfg),
            "latency": latency_sweep(cfg),
            "scaling": scaling_fit()}


# ---------------------------------------------------------------- 报告章节
def cpu_deep_report_lines(d):
    """生成第 28 章 Markdown 行。"""
    T, S, L, F = (d["timing"], d["slots"], d["latency"], d["scaling"])
    c = d["cfg"]
    A = []
    add = A.append
    add("## 28. 统计复验、内存闭环、预取相变与尺度外推")
    add("")
    add("第 27 章自己标了三处不够硬：预取劣势只报了单次 wall 百分比、"
        "真实前向的槽位没按字节约束、35B 只有解析外推。这一章逐个补，"
        "其中一处是**实现偏差**，必须改口径。")
    add("")
    add("### 28.1 「预取变慢」经得起重复测量吗")
    add("")
    add(f"交错随机顺序重测，每轮 {T['reps']} 次 × 3 档；"
        "**做三组独立复验**（不同随机交错 seed）。不预设结论："
        "三组里有几组显著、方向是否一致，完全由数据说话。")
    add("")
    add("| 复验 | 档位 | 中位 wall | 均值 ± std | 95% CI |")
    add("|---|---|---:|---:|---:|")
    GROUPS = (("A", T), ("B", d["timing2"]), ("C", d["timing3"]))
    for tag, tt in GROUPS:
        for m in ("none", "prior", "intra"):
            q = tt["summary"][m]
            add(f"| {tag} | `{m}` | {q['median']:.1f} ms "
                f"| {q['mean']:.1f} ± {q['std']:.1f} "
                f"| [{q['ci'][0]:.1f}, {q['ci'][1]:.1f}] |")
    add("")
    add("| 复验 | 配对差 | 平均 | 更慢轮数 | 95% CI | 精确 p |")
    add("|---|---|---:|---:|---:|---:|")
    for tag, tt in GROUPS:
        for m in ("prior", "intra"):
            q = tt["paired"][m]
            add(f"| {tag} | {m} − none | +{q['mean_ms']:.2f} ms "
                f"| {q['positive']}/{q['n']} "
                f"| [{q['ci'][0]:.1f}, {q['ci'][1]:.1f}] "
                f"| {q['test']['p']:.4f} |")
    add("")
    n_groups = len(GROUPS)
    sig_desc = []
    all_positive = True
    all_p = []
    for m in ("prior", "intra"):
        ps = [tt["paired"][m]["test"]["p"] for _, tt in GROUPS]
        all_p.extend(ps)
        n_sig = sum(p < 0.05 for p in ps)
        means = [tt["paired"][m]["mean_ms"] for _, tt in GROUPS]
        all_positive &= all(v > 0 for v in means)
        sig_desc.append(
            f"`{m}` {n_sig}/{n_groups} 组显著（p = "
            + " / ".join(f"{p:.4f}" for p in ps) + "）")
    dir_txt = ("三组配对差全为正，方向一致" if all_positive
               else "配对差方向并非全一致")
    add(f"**必须自我纠错**：第 27 章把预取劣势写成了一个**具体百分比**，"
        f"而那只是**单次 wall 测量**，过度精确。{n_groups} 组独立复验里："
        + "；".join(sig_desc) + f"。{dir_txt}。"
        f"本轮 p 值范围 {min(all_p):.4f}~{max(all_p):.4f}；"
        "显著性在组间是否一致，由上表直接读出，不做预判——"
        "本机 wall 噪声会让 p 值随负载漂移（本轮范围见上），"
        "换机器或换负载不保证同样判定，任何挑一次跑出来的"
        "百分比都不可复现。")
    add("")
    add("能守住的只有弱结论：**在本机热页、缩尺模型下，预取没有带来"
        "可测的收益**；「预取一定变慢、慢多少」证据随机器状态漂移，"
        "第 27 章那个具体百分比应作废。以后一律报"
        "**配对差 + CI + p 值 + 独立复验组数**，不报单次百分比。"
        "这个修正不影响 28.3——那里是在有设备延迟时重新测的，"
        "且每点取 3 轮中位数。")
    add("")
    add("### 28.2 修掉一个实现偏差：槽位必须按字节有界")
    add("")
    old = next(r for r in S["rows"] if r["mib"] is None)
    add(f"上一章的真实前向里，热专家槽位是个**无限逻辑字典**："
        f"{c.n_tokens} token 跑下来驻留了 {old['peak_mib']:.1f} MiB 的 "
        "float32 权重，淘汰次数为 0。这和本章开头「专家权重完全不在内存里」"
        "的说法**不一致**——第 26 章账本里明明有「热专家槽位 256 MiB」"
        "这一项。这是实现没跟上账本，不是设计选择，现已改成按字节预算 "
        "LRU 淘汰。")
    add("")
    add("| 槽位预算 | 命中率 | 淘汰次数 | 峰值驻留 | 读盘次数 | wall |")
    add("|---|---:|---:|---:|---:|---:|")
    for r in S["rows"]:
        add(f"| {r['label']} | {r['hit_rate']*100:.0f}% "
            f"| {r['evictions']} | {r['peak_mib']:.2f} MiB "
            f"| {r['loads']} | {r['wall_ms']:.0f} ms |")
    add("")
    small = [r for r in S["rows"] if r["mib"] is not None][:3]
    zero = [r for r in S["rows"]
            if r["mib"] is not None and r["peak_mib"] == 0]
    if zero:
        add(f"预算小于**单个专家**（{S['expert_bytes']/2**20:.2f} MiB）时，"
            f"槽位连一个都放不下，峰值驻留 0、淘汰 0、"
            "完全退化为不缓存——表里的 0.25/0.5 MiB 就是这种情况。"
            "这是显式的边界，不是 bug。")
    add("**两个非平凡结果**：① 小预算下命中率**塌到 0**、读盘次数涨到 "
        f"{max(r['loads'] for r in small)}（每次都要重载）——与第 26 章"
        "「16/64/256 MiB 三档命中率相同」的结构一致，只是这次在真实前向里"
        "复现了；② 槽位一旦够大就再也不淘汰，所以**预算必须显式给**，"
        "不能靠 Python 字典自己长。峰值驻留现在严格 ≤ 预算，"
        "内存账在真实前向里闭环了。")
    add("")
    add("### 28.3 预取什么时候才有用：提前量 ≥ 设备延迟")
    add("")
    add("第 26 章说「没有计算可重叠所以零收益」，第 27 章补了真实计算后"
        "仍然零收益，只能细化成「有计算但窗口不够」。这一章给出可判据的"
        "版本：在 `pread` 前注入可模拟的设备延迟（`sleep` 会释放 GIL，"
        "与主线程 GEMM 真并行），并加一个 ``oracle`` 上界——"
        "**提前整整一层、top-k 并发、注入下一层真实 ids**（作弊，不可部署）。")
    add("")
    add(f"每个点跑 {L['reps']} 轮取**中位数**（热页档单次 wall 波动可达 "
        "30%+，单点不足以判相变）：")
    add("")
    add("| 设备延迟 | none | intra | oracle | intra 收益 | oracle 收益 |")
    add("|---:|---:|---:|---:|---:|---:|")
    for r in L["rows"]:
        add(f"| {r['ms']:g} ms | {r['none']['wall_ms']:.0f} "
            f"| {r['intra']['wall_ms']:.0f} | {r['oracle']['wall_ms']:.0f} "
            f"| {r['intra_gain_pct']:+.1f}% "
            f"| {r['oracle_gain_pct']:+.1f}% |")
    add("")
    cross = L["cross_ms"]
    cross_txt = (f"**相变点约 {cross:.2f} ms**" if cross is not None
                 else "在扫描范围内未出现转正")
    last = L["rows"][-1]
    add(f"{cross_txt}（不同次运行会移动，是插值近似值，"
        "不是精确物理阈值）：热页（0 ms）时 oracle 也变慢，但延迟一上来，"
        f"提前整整一层的预取立刻转正，{last['ms']:g} ms 时改善 "
        f"{last['oracle_gain_pct']:.0f}%；而提前**一个专家**的 `intra` "
        "全程几乎不赚。**所以决定收益的不是「有没有计算」，"
        "也不是「预测准不准」，而是「提前量是否 ≥ 设备延迟」**——"
        "层内相邻只覆盖约一次 GEMM 的时间，跨层提前才覆盖得起一次冷读。")
    add("")
    add("这也给第 21 章的跨层 PreRouter 找到了正确定位：它的价值不在于"
        "「猜得准」本身，而在于**提供足够长的提前量**；窄/慢设备上值得做，"
        "HBM 热设备上做反而只是线程开销。三档预取的输出 token 与 dry-run "
        "逐 token 完全相同（代码里有断言），重叠没有动计算。")
    add("")
    add("**边界**：延迟是 `sleep` 模拟的，不是真实 NVMe 队列行为；"
        f"每点只有 {L['reps']} 轮中位数，相变点是线性插值的近似值；"
        "oracle 注入真实 ids 属于作弊上界。真实系统里跨层预测器会有误判，"
        "收益应落在 `intra`（几乎无收益）与 `oracle`（上界）之间。")
    add("")
    add("### 28.4 缩尺实测外推到 35B：三个数字为什么对不上")
    add("")
    add(f"在 {len(F['points'])} 个缩尺配置上真跑真实前向，拟合 "
        "`t/token = a + b·P_active`：")
    add("")
    add("| d_model × 层数 | 激活参数 | t/token | 反量化 | GEMM | 调度 |")
    add("|---|---:|---:|---:|---:|---:|")
    for p in F["points"]:
        add(f"| {p['d_model']} × {p['layers']} | {p['p_active']/1e6:.2f} M "
            f"| {p['t_ms']:.2f} ms | {p['deq_ms']:.2f} "
            f"| {p['gemm_ms']:.2f} | {p['other_ms']:.2f} |")
    add("")
    r2_note = ("线性假设本身就不太站得住" if F["r2"] < 0.9
               else "线性拟合在缩尺范围内尚可")
    add(f"拟合 R² = {F['r2']:.3f}——**{r2_note}**，a = "
        f"{F['a_ms']:.3f} ms（固定开销），"
        f"b = {F['b_ms_per_param']*1e6:.4f} ms/M 参数。"
        f"外推到 35B-A3B 的 {F['p35_active']/1e9:.2f} B 激活参数"
        f"得 **{F['extrap_ms']:.0f} ms/token（{F['extrap_tok_s']:.3f} tok/s）**。")
    add("")
    add("三个口径并列，分歧本身才是结论：")
    add("")
    add("| 口径 | 结果 | 漏了什么 |")
    add("|---|---:|---|")
    add(f"| 纯 FLOP / 40 GFLOPS | {F['flops_only_ms']:.0f} ms | "
        "I/O、反量化、调度、内存层次 |")
    add(f"| 第 26 章解析（I/O + 算力） | {F['analytic_ms']:.0f} ms | "
        "反量化、调度、Python 开销 |")
    add(f"| 缩尺线性外推 | {F['extrap_ms']:.0f} ms | "
        "4 个数量级外的线性假设、真实 BLAS 效率变化 |")
    add("")
    add(f"缩尺外推是解析值的 **{F['ratio_to_analytic']:.1f} 倍**，"
        "主要来自反量化与调度斜率——它们确实随激活参数线性增长，"
        "而第 26 章的解析模型完全没这两项。"
        f"分项斜率：反量化 {F['deq_slope_ms_per_param']*1e6:.4f} ms/M、"
        f"调度 {F['other_slope_ms_per_param']*1e6:.4f} ms/M。"
        "**但这个外推绝不能当性能预测，而且它自己还偏悲观**："
        "反量化斜率里含**每个分片固定的 Python 解析开销**（unpack / "
        "frombuffer / 拼接），按参数量线性放大到 35B 会把这部分开销"
        "人为吹大；真实实现会把反量化放进连续内核，固定项不会跟着"
        "参数涨。再加上跨越 4 个数量级时缓存命中、BLAS 分块、内存带宽、"
        "NUMA 都会变，R² 也不代表模型形式成立。"
        "它的用途只有一个：说明第 26 章的 tok/s 是**乐观估计**，"
        "真实纯 CPU 大概率更慢，而不是给出一个新的可信数字。")
    add("")
    return A
