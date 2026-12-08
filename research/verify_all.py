#!/usr/bin/env python3
"""0.1α 研究产物复现自检（收口轮）。

不产生新的性能结论，只回答三个问题：
1. 四份实验 JSON 的**口径标记**是否都还在（防止以后被人误读成 GPU 实测）；
2. 离线策略 A/B 与运行时缓存是否**同源**（同 trace + 同预算，命中数必须相等）；
3. 偏移表重建目录是否仍逐字节一致、三后端逐 token 一致。

运行：
    python research/verify_all.py

产物：
    research/verify_all.json
    research/repro_index.md       全部实验的一页索引（自动生成）
"""
from __future__ import annotations

import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "research")

from activamoe import ActivaMoE                      # noqa: E402
from activamoe.trace import record_one              # noqa: E402
from activamoe.policies import simulate, POLICIES   # noqa: E402
from activamoe.offsets import build_model_from_offsets  # noqa: E402
from activamoe.converter import verify as verify_model  # noqa: E402
from activamoe.runtime import _shard_body_bytes     # noqa: E402

MODEL = os.path.join(ROOT, "served_model")
CKPT = os.path.join(ROOT, "real_assets", "tiny_moe.safetensors")


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    return {"name": name, "ok": bool(ok), "detail": str(detail)}


def check_disclaimers(checks):
    """口径标记：这些字段一旦被删，报告就会被误读成 GPU 实测。"""
    expect = {
        "prefetch_gate.json": [
            "gpu_tested", "performance_claim",
            "page_control.established", "as-is.identity_warning"],
        "grouping.json": ["gpu_tested", "default_path_changed",
                          "wall_latency_measured", "verdict"],
        "quant_factor.json": ["gpu_tested",
                              "cold_hot_control.established"],
        "offset_table.json": ["cpu_only", "gpu_tested",
                              "real_large_model_loaded"],
        "policy_ab.json": ["gpu_tested", "wall_latency_measured"],
        "trace_ledger.json": ["aggregate.gpu_tested"],
    }
    for fn, paths in expect.items():
        p = os.path.join(OUT, fn)
        if not os.path.isfile(p):
            checks.append(check(f"{fn} 存在", False, "缺失"))
            continue
        d = json.load(open(p, encoding="utf-8"))
        missing = []
        for path in paths:
            cur = d
            for part in path.split("."):
                if not isinstance(cur, dict) or part not in cur:
                    missing.append(path)
                    break
                cur = cur[part]
        checks.append(check(f"{fn} 口径字段齐全",
                            not missing, f"缺 {missing}" if missing else ""))
    # 硬断言：这些值必须是「否」，不是「是」
    pg = json.load(open(os.path.join(OUT, "prefetch_gate.json"),
                        encoding="utf-8"))
    checks.append(check("预取实验标记为非性能结论",
                        pg.get("performance_claim") is False
                        and pg.get("page_control", {})
                        .get("established") is False))
    g = json.load(open(os.path.join(OUT, "grouping.json"),
                       encoding="utf-8"))
    checks.append(check("分组实验标记为未接入默认路径",
                        g.get("default_path_changed") is False
                        and "否决" in g.get("verdict", "")))
    q = json.load(open(os.path.join(OUT, "quant_factor.json"),
                       encoding="utf-8"))
    checks.append(check("量化实验如实标记冷热对照失败",
                        q.get("cold_hot_control", {})
                        .get("established") is False))
    ot = json.load(open(os.path.join(OUT, "offset_table.json"),
                        encoding="utf-8"))
    checks.append(check("偏移表如实标记未加载真实大模型",
                        ot.get("real_large_model_loaded") is False
                        and ot.get("gpu_tested") is False))


def check_policy_parity(checks):
    """运行时 store 与离线模拟是否真的同源。"""
    m0 = ActivaMoE.from_pretrained(MODEL, backend="sharded",
                                   budget_mib=0.3)
    ev, toks, _ = record_one(m0, "ROMEO: AB ", 32, 0)
    seq = [(e["layer"], e["expert"]) for e in ev]
    cfg = m0.config
    expert_bytes = _shard_body_bytes(cfg)
    slot_bytes = m0.store.slot_bytes
    m0.close()
    cap = 4
    budget_mib = cap * expert_bytes / 2**20
    online = [p for p in POLICIES if p != "lfu_oracle_pin"]
    rows = []
    for p in online:
        m = ActivaMoE.from_pretrained(
            MODEL, backend="sharded", budget_mib=budget_mib,
            cache_policy=p)
        try:
            buf = bytearray(slot_bytes)
            hits = 0
            for k in seq:
                before = m.store.stats["cache_hits"]
                # 每步独立 token_local：保证每次访问都进槽位分支，
                # 与离线模拟「每次访问都 observe」口径一致
                m.store.get(k[0], k[1], {}, buf)
                hits += m.store.stats["cache_hits"] - before
            sim = simulate(seq, cap, p, slot_bytes,
                           n_layers=cfg.L, ttl=16)
            rows.append({"policy": p, "runtime_hits": hits,
                         "offline_hits": sim["hits"],
                         "equal": hits == sim["hits"],
                         "runtime_hit_pct": round(
                             100 * hits / len(seq), 2)})
        finally:
            m.close()
    for r in rows:
        print(f"    {r['policy']:17s} runtime {r['runtime_hits']:3d} "
              f"/ offline {r['offline_hits']:3d}  equal={r['equal']}")
    checks.append(check("运行时与离线策略同源（全部命中数相等）",
                        all(r["equal"] for r in rows),
                        f"{sum(r['equal'] for r in rows)}/{len(rows)}"))
    return rows


def check_default_path(checks):
    """默认 lru 不破坏原有逐 token 一致性契约。"""
    ref = ActivaMoE.from_pretrained(MODEL, backend="resident")
    try:
        base = ref.generate("ROMEO: ", 32).tokens
    finally:
        ref.close()
    rows = []
    for bk in ("sharded", "mmap"):
        m = ActivaMoE.from_pretrained(MODEL, backend=bk,
                                      budget_mib=0.3)
        try:
            t = m.generate("ROMEO: ", 32).tokens
            rows.append({"backend": bk, "identical": t == base,
                         "policy": m.store.cache_policy})
        finally:
            m.close()
    checks.append(check("默认 lru 下三后端与全量常驻逐 token 一致",
                        all(r["identical"] for r in rows)
                        and all(r["policy"] == "lru" for r in rows),
                        str(rows)))
    return rows


def check_offset_roundtrip(checks):
    """偏移表重建目录：逐字节 + verify + 三后端逐 token。"""
    out = os.path.join(OUT, "model_from_offsets")
    shutil.rmtree(out, ignore_errors=True)
    meta = build_model_from_offsets(CKPT, MODEL, out)
    byte_same = True
    for l in (0, 1):
        a = open(os.path.join(MODEL, "shards", f"L{l:03d}.ash"),
                 "rb").read()
        b = open(os.path.join(out, "shards", f"L{l:03d}.ash"),
                 "rb").read()
        byte_same &= (a == b)
    v = verify_model(out, quiet=True)
    agree = []
    for bk in ("resident", "sharded", "mmap"):
        x = ActivaMoE.from_pretrained(MODEL, backend=bk)
        y = ActivaMoE.from_pretrained(out, backend=bk)
        try:
            agree.append(x.generate("ROMEO: ", 32).tokens
                         == y.generate("ROMEO: ", 32).tokens)
        finally:
            x.close(); y.close()
    checks.append(check("偏移表重建分片与 converter 逐字节相同",
                        byte_same))
    checks.append(check("重建目录 verify 16/16 且三后端一致",
                        v["checked_shards"] == 16
                        and v["backends_agree"]))
    checks.append(check("重建目录三后端与参照逐 token 一致",
                        all(agree), f"{sum(agree)}/3"))
    checks.append(check("重建未调用 safetensors.load_file",
                        meta["safetensors_load_file_used"] is False))
    return {"byte_same": byte_same, "verify": v["checked_shards"],
            "agree": agree, "meta": meta}


def write_index(result):
    p = os.path.join(OUT, "repro_index.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("""# 0.1α 研究实验一页索引（自动生成，勿手改）

> ⚠️ **仅试验阶段 · 完全未在 GPU 上实测 · 未加载真实大模型权重**。
> 本页所有数字都是 (c) 类：本机 CPU / numpy、解析式仿真、自训练 tiny
> 字符级 MoE。报告中 (a) 类数字是他人在其硬件上的实测，不可横比，
> 不代表本原型表现。

## 一键复现

```bash
python research/run_research.py     # 第一轮：trace 账本 + 六种策略 A/B
python research/run_phase2.py       # 第二轮：门控 / 分组 / 全因子 / 偏移表
python research/verify_all.py       # 收口：口径标记 + 同源 + 偏移表往返
```

## 产物与结论

| 产物 | 内容 | 结论 |
|---|---|---|
| `trace_ledger.json` / `policy_ab.json` / `policy_ab.png` | 真实 router 账本、六种策略 A/B | 策略收益有限（最佳 +4.32pp），否决继续投入 |
| `prefetch_gate.json` / `prefetch_gate.png` | mincore 门控 + 注入延迟扫描 | **降级为形式验证**；门控是 window/delay 比值开关；页冷热对照失败 |
| `grouping.json` | 跨请求 Jaccard 分组 + strict 对拍 | **否决接入**；命中 0 变化、GEMM +103%、wall 无改善 |
| `quant_factor.json` | 9 配置 × 2 页状态全因子 | 位宽影响随后端反转；冷/热对照未建立 |
| `offset_table.json` | safetensors (层,专家) 偏移表 | 16/16 逐字节对拍；GGUF 未读未验证 |
| `model_from_offsets/` | 偏移表重建的可部署目录 | 分片逐字节相同、三后端逐 token 一致 |
| `verify_all.json` | 本页自检结果 | 见下 |

## 收口自检

""")
        f.write(f"- 检查项 **{result['passed']}/{result['total']}** 通过\n")
        f.write("- 运行时缓存与离线 A/B **同源**（`VictimSelector`），"
                "默认策略仍是 `lru`\n")
        f.write("- `--cache-policy` / `--gemm-backend` 为可开关能力，"
                "**未改默认推理路径**\n\n")
        f.write("""## 仍然没做（不是遗漏，是硬件边界）

- 无任何 GPU / CUDA 实测，无 35B-A3B、671B 等真实大模型权重加载；
- GGUF 解析未读未验证（`OffsetTable.from_gguf` 明确抛 NotImplementedError）；
- 冷/热页对照在本容器无法建立（`mincore` 恒报 0 页驻留、fadvise 无效）；
- 预取注入延迟是解析式仿真，不是设备实测；
- 报告第十一章列出的 9 类结论，全部必须等真实 GPU + 真实权重。

**CPU 侧到此收口**。在跨过硬件门槛前，本仓库保持 0.1α 试验口径，
不写「超越 / 领先 / 可用」，不做容量规划或上线决策。
""")


def main():
    print("=== 0.1α 研究产物复现自检 ===")
    checks = []
    print("\n[1] 口径标记")
    check_disclaimers(checks)
    print("\n[2] 运行时 / 离线策略同源")
    parity = check_policy_parity(checks)
    print("\n[3] 默认路径未破坏")
    default = check_default_path(checks)
    print("\n[4] 偏移表往返")
    roundtrip = check_offset_roundtrip(checks)
    result = {"checks": checks,
              "passed": sum(c["ok"] for c in checks),
              "total": len(checks),
              "parity": parity, "default_path": default,
              "offset_roundtrip": roundtrip,
              "gpu_tested": False, "production_ready": False}
    json.dump(result, open(os.path.join(OUT, "verify_all.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    write_index(result)
    print(f"\n结果: {result['passed']}/{result['total']} 通过"
          f"  (research/verify_all.json, research/repro_index.md)")
    return 0 if result["passed"] == result["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
