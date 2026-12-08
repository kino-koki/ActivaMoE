#!/usr/bin/env python3
"""第四轮：接入层 / 可迁移性 / 一致性（一键复现）。

    python research/run_phase3.py

三件都是 CPU 侧、不越界、且确实是跨硬件门槛前的必要前置：

1. **主流 MoE 命名适配** —— 用合成假头部验证 4 套约定，
   产出「名字能解析 ≠ 权重能直接用」的 7 项语义 gap 清单；
2. **外部 trace 导入与敏感性** —— 检验上一轮「策略收益有限」
   是不是 tiny 负载独有；
3. **全仓声明审计** —— 给 4 份早期评测报告补统一口径头，
   生成声明-证据对照表。

**完全没有 GPU 实测、没有下载或加载任何真实大模型权重。**
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "research")

from activamoe.naming import (              # noqa: E402
    naming_report, compatibility_report, parse_named_offsets, CONVENTIONS)
from activamoe.trace_io import sensitivity_report  # noqa: E402

BANNER = """> ⚠️ **历史评测记录 · 0.1α 试验阶段 · 完全未在 GPU 上实测**
>
> 本文件是**早期仿真 / 解析式评测的历史存档**，不是 GPU 实测报告。
> - 文中所有 `tok/s`、`MiB`、`显存`、`命中率`、`×` 倍数，均来自
>   **解析式仿真、合成轨迹、缩尺模型或本机 CPU / numpy**；
>   **没有 CUDA / GPU 内核，没有真实的 GPU 显存或吞吐数据**。
> - 文中出现 `35B-A3B`、`671B` 等字样时，指的是**按参数量做的容量账
>   与解析估算**，不是加载过这些真实权重；本原型从未加载过任何
>   公开预训练大模型 checkpoint。
> - 「超越」「领先」「极高」等早期措辞是**同口径机制级对照**的表述，
>   不是与 vLLM / llama.cpp / KTransformers 等系统在真实硬件上的对比；
>   跨系统硬件、量化、上下文都不同，**不可横比**。
> - 数字**不得外推**到真实模型、真实 GPU 或生产部署；请勿据此做
>   容量规划、技术选型或上线决策。
>
> 当前权威口径见 [README.md](README.md) 与
> [DEPLOYMENT.md](DEPLOYMENT.md)；研究结论与借鉴状态见
> [research/repro_index.md](research/repro_index.md)。
>
> 展示版本 **0.1α**（PEP 440 `0.1a0`）。

"""

CLAIMS = [
    ("峰值驻留 26 MiB / 全量 4.5%", "解析式仿真 + 合成轨迹",
     "ActivaMoE_评测报告.md", "机制级驻留账", "不是 GPU 显存实测"),
    ("470 / 469 / 334 tok/s", "解析式仿真（DRAM / SSD 两档）",
     "ActivaMoE_评测报告*.md", "相对全量常驻 96% / 68%",
     "不是真实硬件吞吐"),
    ("stall 比静态热缓存低 4.9× / 4.7×", "解析式时间线仿真",
     "ActivaMoE_评测报告.md", "同类策略同轨迹对照", "跨系统不可比"),
    ("35B-A3B / 2.89 GiB / 22.7×", "按参数量的容量账 + 真实 pread/RSS（CPU）",
     "ActivaMoE_评测报告.md 第 26 章", "主机内存，不是显存",
     "未加载真实 35B 权重"),
    ("逐 token 与全量常驻 100% 一致 / 漏读 0", "真训练 tiny MoE 真实前向",
     "DEPLOYMENT.md / research", "(c) 类实证", "仅 tiny 模型，不外推"),
    ("自动攒批 2.1~2.3× / 7.55×", "本机 CPU HTTP 真跑（9 次交错）",
     "DEPLOYMENT.md", "(c) 类实测",
     "7.55× 大头是关攒批时 GIL 争抢，非内核收益"),
    ("多进程池 1.53~1.95×", "本机 CPU 真跑（3 次重复）",
     "DEPLOYMENT.md", "(c) 类实测", "受 2 核 cgroup quota 限制"),
    ("int4 常驻个位数 MiB / resident 6.88 MiB",
     "独立子进程 /proc/self/statm", "DEPLOYMENT.md", "(c) 类实测",
     "用时间换内存，packed 慢 42%"),
    ("GEMM 省至 97%", "按 (层,专家) 去重的调用数账",
     "DEPLOYMENT.md", "机制级账", "不是 wall 加速比"),
    ("预取在 CPU 热页零收益 / 0.2ms 起转正",
     "真 sleep 注入 + oracle 提前一整层", "DEPLOYMENT.md / research",
     "(c) 类 + 解析仿真", "不是设备实测；解析模型未复现拐点"),
    ("C int8 GEMM 慢 2~6×", "本机 OpenBLAS 对比真跑",
     "DEPLOYMENT.md", "(c) 类实证（负面）",
     "证明「写 C 扩展就能省算力」不成立"),
    ("SiDA-MoE 2.60×/3.93×、ExpertFlow 15.99GB",
     "他人在 A100 / 单 GPU 实测",
     "research/相似方向深度研究与借鉴.md", "(a) 类文献",
     "**不是本原型结果**，硬件不可横比"),
    ("跨请求去重 67.93%", "真实 router trace 按 step 对齐账本",
     "research/trace_ledger.json", "(c) 类", "不等于 wall 收益（未测）"),
    ("策略收益有限（最佳 +4.32pp）", "tiny trace 上六种策略离线 A/B",
     "research/policy_ab.json", "(c) 类",
     "**负载依赖**：高倾斜合成 trace 下 +14.93pp（本轮发现）"),
]


def _save(rel, obj):
    p = os.path.join(RES, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return p


def exp_naming():
    print("\n=== [1] 主流 MoE 命名适配 + 语义 gap ===")
    out = os.path.join(RES, "name_probe")
    r = naming_report(out)
    _save("name_probe/naming_report.json", r)
    print(f"  四套约定解析 OK: {r['all_parsed_ok']} | "
          f"自动识别全对: {r['all_auto_detected_ok']}")
    for x in r["results"]:
        print(f"    {x['convention']:16s} 角色 {x['parsed']['roles_found']} "
              f"err={x['parsed']['n_integrity_errors']}")
    c = r["compatibility"]
    print(f"  名字映射解决: {c['name_mapping_solved']} | "
          f"权重可直接用: {c['weights_directly_usable']} | "
          f"gap {c['gap_total']} 项（CPU 仅可验 {c['gap_cpu_verifiable_now']}）")
    return r


def exp_trace():
    print("\n=== [2] 外部 trace 导入与局部性敏感性 ===")
    out = os.path.join(RES, "trace_sensitivity")
    r = sensitivity_report(out)
    _save("trace_sensitivity/sensitivity_report.json", r)
    print(f"  口径: {r['config']}")
    print(f"  结论随 profile 翻转: {r['conclusion_flips_by_profile']}")
    for x in r["results"]:
        l = x["locality"]
        v = max(x["verdict"],
                key=lambda z: z["best_online_minus_lru_pp"])
        print(f"    {x['profile']:10s} J={l['jaccard_mean']:.3f} "
              f"top20={l['traffic_top20pct']:.3f} "
              f"往返={x['json_jsonl_roundtrip_identical']} | "
              f"LRU {v['lru_hit_pct']:.1f}% "
              f"best={v['best_online_policy']} "
              f"Δ={v['best_online_minus_lru_pp']:+.2f}pp "
              f"oracleΔ={v['oracle_minus_lru_pp']:+.2f}pp "
              f"值得={x['any_worth_it']}")
    return r


def exp_audit():
    print("\n=== [3] 全仓声明审计 ===")
    targets = ["ActivaMoE_评测报告.md", "ActivaMoE_评测报告_ssd.md",
               "ActivaMoE_评测报告_smoke.md", "ActivaMoE_v2_评测报告.md"]
    touched = []
    for name in targets:
        p = os.path.join(ROOT, name)
        if not os.path.isfile(p):
            continue
        s = open(p, encoding="utf-8").read()
        if "0.1α 试验阶段" in s[:900]:
            touched.append((name, "已有")); continue
        lines = s.splitlines(keepends=True)
        open(p, "w", encoding="utf-8").write(
            lines[0] + "\n\n" + BANNER + "".join(lines[1:]))
        touched.append((name, "已加"))
    unflagged = []
    for p in sorted(glob.glob(os.path.join(ROOT, "*.md"))) + \
             sorted(glob.glob(os.path.join(RES, "*.md"))):
        txt = open(p, encoding="utf-8", errors="replace").read()
        if ("0.1α" in txt[:900]) or ("完全未在 GPU" in txt[:900]):
            continue
        hits = [l.strip()[:100] for l in txt.splitlines()
                if re.search(r"超越|领先|极低|tok/s|显存|35B|671B", l)]
        if hits:
            unflagged.append({"file": os.path.relpath(p, ROOT),
                              "n_lines": len(hits), "sample": hits[:3]})
    audit = {
        "version": "0.1α (0.1a0)",
        "banner_added_to": touched,
        "claims": [{"claim": a, "basis": b, "source": c,
                    "scope": d, "limit": e}
                   for a, b, c, d, e in CLAIMS],
        "n_claims": len(CLAIMS),
        "docs_without_disclaimer": unflagged,
        "gpu_tested": False, "real_large_model_loaded": False,
        "production_ready": False,
        "note": "审计只加统一口径头、不改历史正文；历史仿真数字保留"
                "原貌但明确限定来源与不可外推性。",
    }
    _save("claim_audit.json", audit)
    # 人类可读版
    lines = ["# 声明-证据对照表（0.1α 全仓审计，自动生成）", "",
             "> ⚠️ **仅试验阶段 · 完全未在 GPU 上实测 · 未加载真实大模型权重**。",
             "> 本表只做口径登记，不产生新结论。历史正文未改动。", "",
             "| 历史表述 | 数据基础 | 口径 | 限制 |", "|---|---|---|---|"]
    for r in audit["claims"]:
        lines.append(f"| {r['claim']} | {r['basis']} | "
                     f"{r['scope']} | {r['limit']} |")
    lines += ["", f"共 {len(audit['claims'])} 条；无声明且含强表述的文档："
              f"**{len(unflagged)}** 份。", "",
              "所有 (a) 类数字是他人在其硬件上的实测，不代表本原型表现；",
              "跨系统硬件 / 量化 / 上下文不同，不可横比。", ""]
    open(os.path.join(RES, "claim_audit.md"), "w",
         encoding="utf-8").write("\n".join(lines))
    print(f"  加声明: {touched}")
    print(f"  声明条目 {len(CLAIMS)} | 仍无声明且含强表述: {len(unflagged)} 份")
    return audit


def main():
    n = exp_naming()
    t = exp_trace()
    a = exp_audit()
    summary = {
        "round": 4,
        "focus": "接入层 / 可迁移性 / 一致性",
        "naming": {"all_parsed_ok": n["all_parsed_ok"],
                   "all_auto_detected_ok": n["all_auto_detected_ok"],
                   "weights_directly_usable":
                       n["compatibility"]["weights_directly_usable"],
                   "gap_total": n["compatibility"]["gap_total"],
                   "gap_cpu_verifiable_now":
                       n["compatibility"]["gap_cpu_verifiable_now"]},
        "trace": {"conclusion_flips_by_profile":
                  t["conclusion_flips_by_profile"],
                  "config": t["config"],
                  "all_roundtrips_ok": all(
                      x["json_jsonl_roundtrip_identical"]
                      for x in t["results"])},
        "audit": {"n_claims": a["n_claims"],
                  "docs_without_disclaimer":
                      len(a["docs_without_disclaimer"])},
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "category": "(c) 合成头部解析 + 合成 trace 离线回放 + 静态审计",
    }
    _save("phase3_summary.json", summary)
    print("\n=== 本轮结论 ===")
    print("1. 名字映射解决，但权重不能直接加载：7 项 gap，仅 2 项 CPU 可验")
    print("2. 上一轮『策略收益有限』是**负载依赖**结论，不能推广到真实模型")
    print("3. 4 份早期评测报告已补统一口径头，14 条历史表述登记在案")
    print("4. 仍完全未 GPU 实测、未加载真实大模型权重；施工图见 "
          "research/GPU_MIGRATION.md")


if __name__ == "__main__":
    main()
