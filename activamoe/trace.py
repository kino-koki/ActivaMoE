"""统一 trace 与账本（对应《相似方向深度研究与借鉴》第八章第一步）。

从**真实 tiny MoE 的 router** 抽取逐 token 的 (层, 专家) 访问序列，
而不是合成随机轨迹；同时记录 store 的真实读盘/命中计数，用于复核
两条已知观测：相邻 token 激活重叠约 35%、累计读字节可大于分片总量。

产出是纯数据（JSON），不改动任何推理路径，也不产生未测的性能结论。
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict

from .sampling import SamplingParams, sample
from .runtime import _ln, _gelu  # noqa: F401  仅确保依赖可用


def record_one(model, prompt: str, max_new_tokens: int = 24,
               seed: int = 0, temperature: float = 0.0):
    """回放一次生成，返回逐事件访问序列与 store 计数差。

    事件结构：``{"step": t, "phase": "prefill"/"decode",
                "layer": l, "expert": e, "token": id}``
    """
    m, c, D = model, model.config, model.dense
    sp = SamplingParams(temperature=temperature, seed=seed)
    rng = __import__("numpy").random.default_rng(sp.seed)
    ids = m._ctx(prompt, max_new_tokens)
    kv = {l: {"K": [], "V": []} for l in range(c.L)}
    token_local = {}
    buf = bytearray(m.store.slot_bytes)
    events = []
    t_index = [0]

    before = m._stats_before()

    def provider(l, e):
        ep = m.store.get(l, e, token_local, buf)
        events.append({"step": t_index[0],
                       "phase": "prefill" if t_index[0] < len(ids)
                       else "decode",
                       "layer": int(l), "expert": int(e),
                       "token": -1})
        return ep

    # ---- prefill ----
    lg = None
    for j, ch in enumerate(ids):
        pos = j % c.max_position_embeddings
        x_t = D["tok_emb"][ch] + D["pos_emb"][pos]
        t_index[0] = j
        lg = m._step(x_t, pos, kv, provider, [])
    # ---- decode ----
    recent = []
    out_tokens = []
    for i in range(max_new_tokens):
        nxt = int(sample(lg, sp, rng, recent))
        recent.append(nxt)
        out_tokens.append(nxt)
        t_index[0] = len(ids) + i
        pos = (len(ids) + i) % c.max_position_embeddings
        x_t = D["tok_emb"][nxt] + D["pos_emb"][pos]
        token_local.clear()
        lg = m._step(x_t, pos, kv, provider, [])
    # 回填 decode 事件的 token（prefill 事件保持 -1）
    for ev in events:
        if ev["phase"] == "decode":
            k = ev["step"] - len(ids)
            if 0 <= k < len(out_tokens):
                ev["token"] = out_tokens[k]

    after = m._stats_delta(before, set())
    return events, out_tokens, after


def _overlap(a, b):
    if not a and not b:
        return 1.0
    return len(set(a) & set(b)) / max(len(set(a) | set(b)), 1)


def build_ledger(events, out_tokens, stats, n_experts_total: int,
                 slot_bytes: int, shard_total_bytes: int):
    """把事件序列压成可审计账本。"""
    by_step = defaultdict(list)
    for ev in events:
        by_step[ev["step"]].append((ev["layer"], ev["expert"]))
    steps = sorted(by_step)

    # 相邻 token 重叠：同时给两种口径，避免悄悄换定义
    # jaccard = |A∩B|/|A∪B|；over_active = |A∩B|/|A|（此前 35% 用的口径）
    dec_steps = [s for s in steps if s >= len(steps) - len(out_tokens)]
    adj_j, adj_a = [], []
    for i in range(len(dec_steps) - 1):
        A, B = set(by_step[dec_steps[i]]), set(by_step[dec_steps[i + 1]])
        adj_j.append(_overlap(by_step[dec_steps[i]],
                              by_step[dec_steps[i + 1]]))
        adj_a.append(len(A & B) / max(len(A), 1))

    # 频次集中度
    freq = Counter((ev["layer"], ev["expert"]) for ev in events)
    n_uniq = len(freq)
    top20 = sorted(freq.values(), reverse=True)[:max(1, math.ceil(n_uniq * .2))]
    traffic_top20 = sum(top20) / max(sum(freq.values()), 1)

    # 每步去重专家数（对应按 (层,专家) 去重 GEMM 的输入）
    dedup_rows = [len(set(by_step[s])) for s in steps]
    naive_rows = [len(by_step[s]) for s in steps]

    read_bytes = float(stats.get("pread_bytes", 0))
    return {
        "n_events": len(events),
        "n_steps": len(steps),
        "decode_tokens": len(out_tokens),
        "n_unique_layer_expert": n_uniq,
        "n_total_layer_expert": n_experts_total,
        "adjacent_token_overlap": {
            "note": "jaccard=|A∩B|/|A∪B|；over_active=|A∩B|/|A|，"
                    "此前报告里的约 35% 用的是 over_active 口径",
            "jaccard_mean": round(sum(adj_j) / max(len(adj_j), 1), 4),
            "over_active_mean": round(
                sum(adj_a) / max(len(adj_a), 1), 4),
            "n_pairs": len(adj_a),
        },
        "traffic_top20pct_experts": round(traffic_top20, 4),
        "expert_freq_top5": [[list(k), v] for k, v in freq.most_common(5)],
        "dedup": {
            "naive_expert_calls": sum(naive_rows),
            "deduped_calls": sum(dedup_rows),
            "saved_pct": round(100 * (1 - sum(dedup_rows)
                                      / max(sum(naive_rows), 1)), 2),
            "mean_rows_per_step": round(
                sum(dedup_rows) / max(len(dedup_rows), 1), 2),
        },
        "store": {
            "pread_calls": stats.get("pread_calls", 0),
            "pread_bytes": read_bytes,
            "cache_hits": stats.get("cache_hits", 0),
            "cache_evictions": stats.get("cache_evictions", 0),
            "token_dedup": stats.get("token_dedup", 0),
            "activated_unique": stats.get("activated_unique", 0),
        },
        "io_ratio_read_over_shard_total": round(
            read_bytes / max(shard_total_bytes, 1), 4),
        "slot_bytes": slot_bytes,
        "shard_total_bytes": shard_total_bytes,
        "note": "数据类别 (c)：本原型 CPU/numpy 自有观测，"
                "不含任何 GPU 或真实大模型外推。",
    }


def record_many(model_dir: str, prompts: list, max_new_tokens: int = 24,
                seeds: list | None = None, backend: str = "sharded",
                budget_mib: float = 0.3):
    """多请求一次建账（每请求独立模型实例，避免槽位状态串味）。"""
    from .runtime import ActivaMoE, _shard_body_bytes

    all_events, per_request, out = [], [], []
    shard_total = None
    for i, p in enumerate(prompts):
        m = ActivaMoE.from_pretrained(model_dir, backend=backend,
                                      budget_mib=budget_mib)
        try:
            sd = int(seeds[i]) if seeds else i * 13
            ev, toks, st = record_one(m, p, max_new_tokens, sd)
            cfg = m.config
            n_total = cfg.L * cfg.E
            sb = m.store.slot_bytes
            if shard_total is None:
                shard_total = n_total * sb
            led = build_ledger(ev, toks, st, n_total, sb, shard_total)
            led["request_index"] = i
            led["prompt"] = p
            per_request.append(led)
            for e in ev:
                e["req"] = i
            all_events.extend(ev)
            out.append({"request": i, "tokens": toks})
        finally:
            m.close()

    # 跨请求合并去重（对应矩阵「跨请求/跨 batch 复用」行）
    # 正确口径：攒批窗口 = **同一 decode 步** 的多个请求按 (层,专家) 合并，
    # 不是把整条轨迹压成一个集合（那样会把跨时间重复也算进去，虚高）。
    by_step_req = defaultdict(list)
    for e in all_events:
        by_step_req[e["step"]].append((e["req"], e["layer"], e["expert"]))
    naive_sum, merged_sum, n_steps = 0, 0, 0
    per_step_saved = []
    for st, items in sorted(by_step_req.items()):
        per_req_keys = defaultdict(set)
        for req, l, ex in items:
            per_req_keys[req].add((l, ex))
        naive = sum(len(v) for v in per_req_keys.values())
        merged = len(set().union(*per_req_keys.values())) \
            if per_req_keys else 0
        naive_sum += naive
        merged_sum += merged
        n_steps += 1
        per_step_saved.append(100 * (1 - merged / max(naive, 1)))
    merged = {
        "n_requests": len(prompts),
        "n_aligned_decode_steps": n_steps,
        "per_request_deduped_calls_sum": naive_sum,
        "merged_deduped_calls": merged_sum,
        "extra_dedup_pct": round(
            100 * (1 - merged_sum / max(naive_sum, 1)), 2),
        "per_step_saved_pct_mean": round(
            sum(per_step_saved) / max(len(per_step_saved), 1), 2),
        "note": "合并域 = 同一 decode 步的多个请求（攒批窗口），"
                "只用已到达的真实路由，零预测误差；"
                "不等于 wall 收益（未测），也不含跨时间步重复。",
    }
    return {"per_request": per_request,
            "cross_request_merge": merged,
            "access_seq": [[e["layer"], e["expert"]] for e in all_events],
            "generated": out}
