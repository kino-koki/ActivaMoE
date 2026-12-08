#!/usr/bin/env python3
"""借鉴引入实验：trace 账本 + 替换策略 A/B（研究第八章第一、二步）。

纯 CPU、零风险、不改推理路径。运行：

    python research/run_research.py

产出：
    research/trace_ledger.json   真实 router 逐 token 账本
    research/policy_ab.json      六种策略 × 四档预算的 A/B 指标
    research/policy_ab.png       命中率曲线（可选，matplotlib 缺失则跳过）

所有数字标记为数据类别 (c)：本原型 CPU/numpy 自有观测，
不含 GPU、真实大模型权重或 wall 延迟结论。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "research")
os.makedirs(OUT, exist_ok=True)

from activamoe.trace import record_many          # noqa: E402
from activamoe.policies import ab_scan, verdict  # noqa: E402

MODEL = os.path.join(ROOT, "served_model")
PROMPTS = [f"ROMEO: {chr(65 + i)}{chr(66 + i)} " for i in range(8)]
TOKENS = 32


def main():
    print("=== 第一步：真实 router trace 账本 ===")
    led = record_many(MODEL, PROMPTS, max_new_tokens=TOKENS,
                      backend="sharded", budget_mib=0.3)
    seq = led["access_seq"]
    pr = led["per_request"]
    cross = led["cross_request_merge"]

    agg = {
        "n_requests": len(pr),
        "mean_adjacent_overlap_jaccard": round(
            sum(r["adjacent_token_overlap"]["jaccard_mean"] for r in pr)
            / len(pr), 4),
        "mean_adjacent_overlap_over_active": round(
            sum(r["adjacent_token_overlap"]["over_active_mean"] for r in pr)
            / len(pr), 4),
        "mean_top20_traffic": round(
            sum(r["traffic_top20pct_experts"] for r in pr) / len(pr), 4),
        "mean_io_ratio_read_over_shard_total": round(
            sum(r["io_ratio_read_over_shard_total"] for r in pr)
            / len(pr), 4),
        "mean_intra_request_dedup_saved_pct": round(
            sum(r["dedup"]["saved_pct"] for r in pr) / len(pr), 2),
        "cross_request": cross,
        "unique_layer_expert_in_access_seq": len(
            set(tuple(x) for x in seq)),
        "access_seq_len": len(seq),
        "category": "(c) ActivaMoE 0.1α 自有 CPU 观测",
        "gpu_tested": False,
    }
    print(json.dumps(agg, ensure_ascii=False, indent=2))

    with open(os.path.join(OUT, "trace_ledger.json"), "w",
              encoding="utf-8") as f:
        json.dump({"aggregate": agg, "per_request": pr,
                   "cross_request_merge": cross},
                  f, ensure_ascii=False, indent=2)

    # ---- 第二步：同 trace 替换策略 A/B ----
    print("\n=== 第二步：替换策略 A/B（同一条 trace，禁止换 trace 比策略）===")
    first = pr[0]
    slot_bytes = first["slot_bytes"]
    n_layers = 2                      # served_model: L=2
    n_total = first["n_total_layer_expert"]
    caps = sorted({max(2, int(n_total * f))
                   for f in (0.25, 0.375, 0.5, 0.75)})
    rows = ab_scan(seq, caps, slot_bytes, n_layers=n_layers, ttl=16)
    vd = verdict(rows)
    for v in vd:
        print(f"cap={v['capacity_experts']:2d}  LRU {v['lru_hit_pct']:6.2f}%  "
              f"oracle_pin {v['oracle_pin_hit_pct']:6.2f}%  "
              f"best_online {v['best_online_policy']:<17s} "
              f"{v['best_online_hit_pct']:6.2f}%  "
              f"ΔvsLRU {v['best_online_minus_lru_pp']:+5.2f}pp  "
              f"{v['verdict']}")

    with open(os.path.join(OUT, "policy_ab.json"), "w",
              encoding="utf-8") as f:
        json.dump({"config": {"capacities": caps,
                              "slot_bytes": slot_bytes,
                              "n_total_layer_expert": n_total,
                              "access_seq_len": len(seq),
                              "ttl": 16},
                   "rows": rows, "verdict": vd,
                   "category": "(c) 离线缓存模拟，非 wall 实测",
                   "wall_latency_measured": False,
                   "gpu_tested": False},
                  f, ensure_ascii=False, indent=2)

    # ---- 可选图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for p in ("lru", "fifo", "lfu_online", "shallow_first",
                  "session_ttl_pin", "lfu_oracle_pin"):
            ys = [next(r["hit_rate_pct"] for r in rows
                       if r["capacity_experts"] == c and r["policy"] == p)
                  for c in caps]
            ax.plot(caps, ys, marker="o", label=p,
                    linestyle="--" if p == "lfu_oracle_pin" else "-")
        ax.set_xlabel("槽位预算（专家数）")
        ax.set_ylabel("命中率 %")
        ax.set_title("同一条真实 trace 上的替换策略 A/B（0.1α · 仅 CPU）")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "policy_ab.png"), dpi=140)
        plt.close(fig)
        print("\n图已生成 research/policy_ab.png")
    except Exception as e:
        print(f"\n图跳过（{type(e).__name__}: {e}）")

    # ---- 判据输出 ----
    sens = [v["policy_sensitive"] for v in vd]
    print("\n=== 报告判据 ===")
    print("存在某档「最佳在线策略相对 LRU 净增益 >= 5pp」:", any(sens))
    print("全局热门度 oracle pin 是否强于 LRU:",
          any(v["oracle_beats_lru_pp"] > 0 for v in vd))
    print("结论口径：若为 False，应写「本负载下替换策略不敏感」，"
          "跳到跨请求去重，不再投入策略复杂度。")
    return agg, rows, vd


if __name__ == "__main__":
    main()
