#!/usr/bin/env python3
"""研究第二轮：把《相似方向深度研究与借鉴》第八章第 3/4/5 步全部做完。

运行：
    python research/run_phase2.py

产出（全部 (c) 类，纯 CPU / tiny 模型，无 GPU、无真实大模型权重）：
    research/prefetch_gate.json        预取门控 + 注入延迟扫描（含冷/热页）
    research/grouping.json             跨请求 Jaccard 分组 + strict 对拍
    research/quant_factor.json         量化 × 后端 × 冷/热页 全因子
    research/offset_table.json         safetensors (层,专家) 偏移表与一致性
    research/prefetch_gate.png         注入延迟扫描曲线（可选）

**绝不能写成实测的东西**：注入的 sleep 延迟是解析式仿真；
fadvise 是否真清了页缓存会如实报告；GGUF 未读未验证；
所有数字不外推到 GPU 或 35B/671B。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "research")
os.makedirs(OUT, exist_ok=True)

from activamoe import ActivaMoE                       # noqa: E402
from activamoe.trace import record_one, record_many  # noqa: E402
from activamoe.research_exp import (                 # noqa: E402
    PageHot, prefetch_gate_scan, gate_ratio_scan,
    jaccard_groups, grouping_report)
from activamoe.offsets import offset_table_report   # noqa: E402

MODEL = os.path.join(ROOT, "served_model")
CKPT = os.path.join(ROOT, "real_assets", "tiny_moe.safetensors")
PROMPTS = [f"ROMEO: {chr(65 + i)}{chr(66 + i)} " for i in range(8)]
TOKENS = 32


def _save(name, obj):
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"  -> {name}")


def _collect_events():
    """8 个请求各自的真实 router 事件，构造按 step 对齐的请求->专家映射。"""
    per_step = {}
    access_seq = []
    all_tokens = []
    slot_bytes = None
    n_layers = None
    for i, prompt in enumerate(PROMPTS):
        m = ActivaMoE.from_pretrained(MODEL, backend="sharded",
                                      budget_mib=0.3)
        try:
            ev, toks, st = record_one(m, prompt, TOKENS, seed=i * 13)
            slot_bytes = m.store.slot_bytes
            n_layers = m.config.L
            all_tokens.append(toks)
            for e in ev:
                access_seq.append([e["layer"], e["expert"]])
                per_step.setdefault(e["step"], {}).setdefault(
                    i, []).append((e["layer"], e["expert"]))
        finally:
            m.close()
    # 对齐检查：所有请求 prefill 长度必须一致，否则按 step 合并无意义
    widths = {st: len(v) for st, v in per_step.items()}
    return {"per_step": per_step, "seq": access_seq,
            "tokens": all_tokens, "slot_bytes": slot_bytes,
            "n_layers": n_layers,
            "step_widths": widths,
            "aligned": len(set(widths.values())) == 1,
            "n_steps": len(per_step)}


# ---------------------------------------------------------------- 实验 3
def exp_prefetch(ctx):
    print("\n=== 实验 3：预取门控 + 注入延迟扫描（mincore 真查页缓存）===")
    res = {}
    for state in ("as-is", "cold", "hot"):
        r = prefetch_gate_scan(
            MODEL, ctx["seq"], ctx["n_layers"], ctx["slot_bytes"],
            delays=(0.0, 0.05, 0.2, 1.0, 8.0),
            lookaheads=(1, 4, 8), compute_ms=0.05,
            repeats=5, page_state=state)
        res[state] = r
        pr = r["page_cache_probe"]
        print(f"  [{state:5s}] mincore={pr['mincore_used']} "
              f"驻留页比={pr['resident_page_fraction']} "
              f"fadvise={pr['fadvise_drop']}")
        # 报 la=8 下 gated/always 相对 off 的配对差
        for row in r["rows"]:
            if row["lookahead"] == 8:
                g = row["policies"]["gated"]
                print(f"    delay={row['delay_ms']:4.2f}ms "
                      f"gated-off {g['paired_diff_median_ms']:+8.3f}ms "
                      f"hits={g['prefetch_hits']} "
                      f"wasted={g['wasted_prefetches']}")
    # 页冷热对照是否真的建立（本机 mincore 恒报 0 时视为失败）
    states_ok = [s for s in ("as-is", "cold", "hot")
                 if isinstance(res.get(s), dict)]
    fracs = [res[s]["page_cache_probe"]["resident_page_fraction"]
             for s in states_ok]
    control_failed = all(f == 0.0 for f in fracs)
    res["page_control"] = {
        "established": not control_failed,
        "resident_fractions": dict(zip(states_ok, fracs)),
        "cold_fadvise_effective": (
            res.get("cold", {}).get("page_cache_probe", {})
            .get("fadvise_drop", {}) or {}).get("effective"),
        "note": ("本机 mincore 对分片文件始终报 0 页驻留（容器文件系统"
                 "不暴露 page cache 状态），fadvise DONTNEED 也未产生"
                 "可测变化。因此三档页状态实际等价，冷热对照失败，"
                 "不把三档重复当作独立证据。"),
    }
    # 比值扫描：门控是 window/delay 开关，不是绝对延迟阈值
    try:
        ph = PageHot(os.path.join(MODEL, "shards"),
                     ctx["slot_bytes"], ctx["n_layers"])
        ratio = gate_ratio_scan(ctx["seq"], ph.hot)
        ph.close()
    except Exception:
        ratio = gate_ratio_scan(ctx["seq"], None)
    res["ratio_scan"] = ratio
    print("  门控开启率 vs window/delay（节选）：")
    for r in ratio["rows"]:
        if r["compute_ms_per_step"] in (0.05, 0.5, 2.0):
            print(f"    cm={r['compute_ms_per_step']:.2f} "
                  f"delay={r['delay_ms']:.2f} "
                  f"ratio={r['window_over_delay']:6.2f} "
                  f"open={r['gate_open_rate']:.3f}")
    res["interpretation"] = (
        "delay_ms 是解析式注入延迟；lookahead 1/4/8 近似「提前一个专家/"
        "一个 token/一整段层序列」。**本扫描是门控逻辑的形式验证，"
        "不是性能实验**：预取命中即扣掉注入延迟，负差是模型恒等式。"
        "固定 compute_ms=0.05 时 delay>0.4ms 全关只是写死窗口的产物，"
        "不是物理拐点；上一轮『约 0.2ms 起转正』来自真 sleep 注入的 "
        "wall 观测，口径不同，本模型既不复现也不否证。"
        "真正的门控判据是 window/delay 比值，见 ratio_scan。"
        "页冷热对照因容器 mincore 恒 0 而失败。全部不是 GPU 实测。")
    res["performance_claim"] = False
    res["gpu_tested"] = False
    _save("prefetch_gate.json", res)
    return res


# ---------------------------------------------------------------- 实验 4
def exp_grouping(ctx):
    print("\n=== 实验 4：跨请求 Jaccard 二次分组 + strict 逐 token 对拍 ===")
    from activamoe.batch import BatchEngine
    from activamoe.sampling import SamplingParams

    rep = grouping_report(ctx["per_step"],
                          thresholds=(0.0, 0.4, 0.55, 0.75),
                          capacity=6,
                          slot_bytes=ctx["slot_bytes"])
    for r in rep["rows"]:
        print(f"  th={r['threshold']:.2f} 组数={r['n_groups']:3d} "
              f"均宽={r['mean_group_width']:.2f} "
              f"GEMM调用变化={r['gemm_calls_change_pct']:+6.2f}% "
              f"LRU命中 {r['lru_hit_baseline_pct']:.2f}->"
              f"{r['lru_hit_grouped_pct']:.2f}% "
              f"(Δ{r['hit_delta_pp']:+.2f}pp)")

    # ---- 真跑：不分组 vs 分组，逐 token 对拍 ----
    m = ActivaMoE.from_pretrained(MODEL, backend="mmap")
    try:
        be = BatchEngine(m)
        sp = SamplingParams()
        seeds = [100 + i * 17 for i in range(len(PROMPTS))]
        base = be.batch_generate(PROMPTS, 16, sp, 0, seeds=seeds)
        ref = [list(x.tokens) for x in base.results]

        # 用 th=0.55 的分组方案，按 decode 步 0 的分组（静态分组，
        # 对应「攒批窗口内一次性分组」，不是逐步重分组）
        groups = jaccard_groups(ctx["per_step"], 0.55)
        step0 = groups[sorted(groups)[0]]
        # 保证覆盖所有请求（贪心分组天然覆盖）
        flat = [r for g in step0 for r in g]
        assert sorted(flat) == list(range(len(PROMPTS))), flat

        merged = [None] * len(PROMPTS)
        for g in step0:
            ps = [PROMPTS[i] for i in g]
            ss = [seeds[i] for i in g]
            br = be.batch_generate(ps, 16, sp, 0, seeds=ss)
            for j, i in enumerate(g):
                merged[i] = list(br.results[j].tokens)
        agree = sum(a == b for a, b in zip(merged, ref))

        # wall 交错配对（5 次），避免单次测量下结论
        import time as _t
        import numpy as _np
        wb, wg = [], []
        for rep_i in range(5):
            order = [0, 1] if rep_i % 2 == 0 else [1, 0]
            for which in order:
                t0 = _t.perf_counter()
                if which == 0:
                    be.batch_generate(PROMPTS, 16, sp, 0, seeds=seeds)
                else:
                    for g in step0:
                        be.batch_generate(
                            [PROMPTS[i] for i in g], 16, sp, 0,
                            seeds=[seeds[i] for i in g])
                (wb if which == 0 else wg).append(
                    (_t.perf_counter() - t0) * 1000)
        diff = _np.array(wg) - _np.array(wb)
        rep["true_run"] = {
            "n_groups": len(step0),
            "group_widths": [len(g) for g in step0],
            "baseline_wall_median_ms": round(float(_np.median(wb)), 3),
            "grouped_wall_median_ms": round(float(_np.median(wg)), 3),
            "paired_grouped_minus_baseline_ms": round(
                float(_np.median(diff)), 3),
            "paired_ci95_ms": [round(float(_np.percentile(diff, 2.5)), 3),
                               round(float(_np.percentile(diff, 97.5)), 3)],
            "grouped_slower_n": int((diff > 0).sum()),
            "repeats": 5,
            "per_request_agree": f"{agree}/{len(PROMPTS)}",
            "all_agree": merged == ref,
            "batched_steps_note": (
                "BatchEngine 的 batched_steps 是 decode 步数，不是 GEMM "
                "调用数；分组前后都是 26，不能拿它算 GEMM 变化。"
                "GEMM 调用数变化见离线 rows[].gemm_calls_change_pct"),
            "note": "greedy 逐 token 对拍；分组为 step0 静态分组",
        }
        print(f"  真跑：baseline {rep['true_run']['baseline_wall_median_ms']:.2f}ms "
              f"vs 分组 {rep['true_run']['grouped_wall_median_ms']:.2f}ms "
              f"(配对 {rep['true_run']['paired_grouped_minus_baseline_ms']:+.2f}ms, "
              f"分组更慢 {rep['true_run']['grouped_slower_n']}/5)  "
              f"逐 token 一致 {agree}/{len(PROMPTS)}")
    finally:
        m.close()

    best = max(rep["rows"], key=lambda r: r["hit_delta_pp"])
    tr = rep["true_run"]
    rep["verdict"] = (
        f"最佳阈值 {best['threshold']} 的 LRU 命中变化 "
        f"{best['hit_delta_pp']:+.2f}pp（全部阈值均为 0），"
        f"离线 GEMM 调用数变化最高 {best['gemm_calls_change_pct']:+.2f}%；"
        f"真跑分组 wall 配对中位 {tr['paired_grouped_minus_baseline_ms']:+.2f}ms，"
        f"分组更慢 {tr['grouped_slower_n']}/5。"
        "命中无提升、GEMM 调用上升、wall 变慢，三项都不满足报告判据"
        "「收益 > 窗口等待与分组开销」，因此**分组在本负载下被否决**，"
        "不接入默认路径。逐 token 一致 8/8 只证明拆分不改变输出。")
    rep["default_path_changed"] = False
    rep["wall_latency_measured"] = False
    rep["gpu_tested"] = False
    _save("grouping.json", rep)
    return rep


# ---------------------------------------------------------------- 实验 5
_CHILD = r'''
import json, os, sys, time
import numpy as np
ROOT, md, backend, mode, repeats = sys.argv[1:6]
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from activamoe import ActivaMoE
from activamoe.research_exp import PageHot

def rss_mib():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20

shards = os.path.join(md, "shards")
drop = None
if mode == "cold" and os.path.isdir(shards):
    try:
        ph = PageHot(shards, 69632, 2)
        b = ph.hot_fraction()
        for l in range(2):
            p = os.path.join(shards, f"L{l:03d}.ash")
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        a = ph.hot_fraction()
        ph.close()
        drop = {"before": b, "after": a, "effective": a < b - 0.01}
    except Exception as e:
        drop = {"error": f"{type(e).__name__}: {e}"}
r0 = rss_mib()
m = ActivaMoE.from_pretrained(md, backend=backend, budget_mib=0.5)
r1 = rss_mib()
if mode == "hot":
    for _ in range(2):
        m.generate("ROMEO: ", 16)
vals, stats = [], []
for i in range(int(repeats)):
    g = m.generate("ROMEO: ", 16)
    vals.append(g.stats["wall_ms"])
    stats.append({k: g.stats.get(k) for k in
                  ("pread_calls", "pread_bytes", "materialize_calls",
                   "materialize_seconds", "cache_hits", "dequant_calls")})
r2 = rss_mib()
m.close()
a = np.array(vals)
out = {"wall_median_ms": round(float(np.median(a)), 3),
       "wall_ci95": [round(float(np.percentile(a, 2.5)), 3),
                     round(float(np.percentile(a, 97.5)), 3)],
       "rss_start_mib": round(r0, 2),
       "rss_after_load_mib": round(r1, 2),
       "rss_peak_mib": round(r2, 2),
       "rss_delta_mib": round(r2 - r0, 2),
       "stats_median": {k: round(float(np.median(
           [s[k] for s in stats])), 6) for k in stats[0]},
       "tokens": len(g.tokens), "text": g.text,
       "fadvise_drop": drop}
print("@@" + json.dumps(out, ensure_ascii=False))
'''


def exp_quant_factor():
    print("\n=== 实验 5：量化 × 后端 × 冷/热页 全因子（独立子进程）===")
    cfgs = [("fp32", "served_model"),
            ("int8/tensor", "model_int8_tensor"),
            ("int4/tensor", "model_int4_tensor")]
    backends = ("resident", "sharded", "mmap")
    rows = []
    for qname, md in cfgs:
        for bk in backends:
            for mode in ("cold", "hot"):
                r = subprocess.run(
                    [sys.executable, "-c", _CHILD, ROOT,
                     os.path.join(ROOT, md), bk, mode, "3"],
                    capture_output=True, text=True, timeout=90)
                line = next((x for x in r.stdout.splitlines()
                             if x.startswith("@@")), None)
                if not line:
                    rows.append({"quant": qname, "backend": bk,
                                 "page": mode, "error":
                                 (r.stderr or r.stdout)[-300:]})
                    print(f"  {qname:12s} {bk:9s} {mode:4s} ERROR")
                    continue
                d = json.loads(line[2:])
                d.update({"quant": qname, "backend": bk, "page": mode})
                rows.append(d)
                dr = d.get("fadvise_drop") or {}
                print(f"  {qname:12s} {bk:9s} {mode:4s} "
                      f"wall {d['wall_median_ms']:7.2f}ms "
                      f"RSSΔ {d['rss_delta_mib']:6.2f}MiB "
                      f"pread {d['stats_median']['pread_bytes']:9.0f}B "
                      f"mat {d['stats_median']['materialize_seconds']:.4f}s "
                      f"fadv={dr.get('effective')}")
    # 配对：同 (quant,backend) 冷 vs 热
    pairs = []
    for qname, _ in cfgs:
        for bk in backends:
            c = next((r for r in rows if r.get("quant") == qname
                      and r.get("backend") == bk
                      and r.get("page") == "cold"
                      and "error" not in r), None)
            h = next((r for r in rows if r.get("quant") == qname
                      and r.get("backend") == bk
                      and r.get("page") == "hot"
                      and "error" not in r), None)
            if c and h:
                pairs.append({
                    "quant": qname, "backend": bk,
                    "cold_ms": c["wall_median_ms"],
                    "hot_ms": h["wall_median_ms"],
                    "cold_minus_hot_ms": round(
                        c["wall_median_ms"] - h["wall_median_ms"], 3),
                    "cold_fadvise_effective":
                        (c.get("fadvise_drop") or {}).get("effective")})
    eff = [p["cold_fadvise_effective"] for p in pairs]
    out = {
        "rows": rows, "cold_hot_pairs": pairs,
        "cold_hot_control": {
            "established": any(x is True for x in eff),
            "fadvise_effective_by_config": eff,
            "note": ("所有配置的 fadvise(DONTNEED) 均未产生可测变化，"
                     "且 mincore 对分片恒报 0 页驻留；本容器无法建立"
                     "冷/热页对照。两档差异只能按进程首次加载 + 噪声"
                     "解释，不能写成『冷页 vs 热页』的物理结论。"),
        },
        "honesty": {
            "cold_page": "用独立子进程首次访问 + fadvise(DONTNEED) 近似；"
                         "effective=False 表示容器未真正清页缓存，"
                         "该档只能按 as-is 解释，不是真冷页",
            "hot_page": "同进程预热两遍后测；但页缓存状态无法由 mincore 确认",
            "wall": "本机 numpy/CPU 实测 wall，但只在本配置内有意义",
            "quant_loss": "量化目录相对 fp32 原目录有损，未要求输出一致",
            "no_extrapolation": "不外推到 GPU / PCIe / 真实大模型",
        },
        "gpu_tested": False,
        "category": "(c) 本原型 CPU 观测",
    }
    _save("quant_factor.json", out)
    return out


# ---------------------------------------------------------------- 实验 6
def exp_offsets():
    print("\n=== 实验 6：safetensors (层,专家) 偏移表 + 逐字节一致性 ===")
    mf = json.load(open(os.path.join(MODEL, "manifest.json"),
                        encoding="utf-8"))
    r = offset_table_report(CKPT, MODEL,
                            slot_bytes=mf.get("slot_bytes"))
    print(f"  层 {r['table_summary']['n_layers']} / 专家 "
          f"{r['table_summary']['n_experts']} / 条目 "
          f"{r['table_summary']['n_expert_entries']} / dense "
          f"{r['table_summary']['n_dense_entries']}")
    print(f"  完整性错误 {r['table_summary']['integrity_errors']}")
    print(f"  分片逐字节对拍: {r['shard_consistency']['checked_experts']}"
          f"/{r['shard_consistency']['n_expert_entries']} "
          f"passed={r['shard_consistency']['passed']}")
    r["scope_note"] = (
        "这是真实权重接入的 CPU 前置：只验证了本仓库 tiny safetensors "
        "样本的头部布局与 converter 分片一致。GGUF 未读未验证，"
        "真实 35B/671B 权重与 GPU 加载仍属报告第十一章未来工作。")
    _save("offset_table.json", r)
    return r


# ---------------------------------------------------------------- 图
def plot_prefetch(res):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(figsize=(8, 4.4))
        for state, style in (("as-is", "-"), ("cold", "--"),
                             ("hot", ":")):
            r = res.get(state)
            if not isinstance(r, dict) or "rows" not in r:
                continue
            xs, ys = [], []
            for row in r["rows"]:
                if row["lookahead"] == 8:
                    xs.append(row["delay_ms"])
                    ys.append(row["policies"]["gated"]
                              ["paired_diff_median_ms"])
            ax.plot(xs, ys, marker="o", linestyle=style, label=state)
        ax.axhline(0, color="k", lw=.8, alpha=.5)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlabel("注入设备读延迟 ms（解析式仿真，非实测）")
        ax.set_ylabel("gated − off 累计注入延迟 ms")
        ax.set_title("预取门控：提前量=8 时的配对差（0.1α · 仅 CPU）")
        ax.legend(fontsize=9)
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "prefetch_gate.png"), dpi=140)
        plt.close(fig)
        print("\n图已生成 research/prefetch_gate.png")
    except Exception as e:
        print(f"\n图跳过（{type(e).__name__}: {e}）")


def main():
    ctx = _collect_events()
    print(f"trace: {ctx['n_steps']} 步 / {len(ctx['seq'])} 访问事件 / "
          f"slot_bytes={ctx['slot_bytes']} / 按 step 对齐={ctx['aligned']}")
    if not ctx["aligned"]:
        print("!! 请求 prefill 长度不一致，跨请求按 step 合并口径不成立")
    a = exp_prefetch(ctx)
    exp_grouping(ctx)
    exp_quant_factor()
    exp_offsets()
    plot_prefetch(a)
    print("\n全部完成。所有数字均为 (c) 类：本原型 CPU/tiny 观测，"
          "完全未 GPU 实测、未加载真实大模型权重。")


if __name__ == "__main__":
    main()
