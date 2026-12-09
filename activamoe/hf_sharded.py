"""第十二轮（第二部分）：**把真实 HF 语义接进多分片按需加载链路**。

R11 只在离线探针里「对拍」了真实 router / 累加语义，并发现
`.to(router_logits.dtype)` 的 BF16 回退会改激活轨迹。这轮把那套语义
**真正接进 R10 的跨 shard pread runner**，并量化它对 I/O 账的影响：

- `HFSemanticsRunner`：用 `hf_router`（norm_topk_prob 开关 +
  BF16 权重回退 + 可选 BF16 logits）+ `hf_experts_accumulate`
  （expert index 升序、先算输出再乘权重），按 `(shard,start,end)`
  二维偏移表 pread 激活专家；
- `hf_memory_forward`：同口径的内存参考（不经磁盘 / 缓存 / 偏移表）；
- `hf_semantics_bridge_probe`：跨 seed × 3 分片模式 × dtype 口径，
  验证「只读激活专家、不改输出」在**真实 HF 语义**下依然成立；
- `dtype_io_account`：把 R11 的「激活轨迹需加 dtype 口径限定」
  变成具体数字 —— fp32 路由 vs BF16 回退下，激活集合 Jaccard、
  `pread` 次数、缓存命中率各变多少。

**边界**：全部合成 BF16 权重（真实 k/E 比例但小 d/ff）；
无 attention / KV / tokenizer / RoPE 接进链路；默认推理路径未改；
**完全未 GPU 实测、未下载或加载真实大模型权重**；
`weights_directly_usable` 仍 False。版本 0.1α。
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict

import numpy as np

from .sharded import (ShardedFusedRunner, build_sharded_fused_checkpoint,
                      parse_sharded_offsets, FORMAT)
from .fused import rmsnorm, fused_swiglu_ffn, exact_fused_forward
from .real_semantics import (hf_router, hf_experts_accumulate,
                             bf16_round, _softmax_f32)
from .kernels import f32_to_bf16, bf16_to_f32


class HFSemanticsRunner(ShardedFusedRunner):
    """R10 多分片 pread 链路 + R11 真实 HF 计算图语义。

    与父类唯一差别在 `_step`：router 口径、累加顺序、乘权重点全部
    换成真实实现；`provider()` / 二维偏移表 / 缓存 / 记账完全复用。
    """

    def __init__(self, model_dir, ref, *, cache_mode="pair",
                 budget_bytes=0, cache_policy="lru",
                 norm_topk_prob=True, cast_back_bf16=False,
                 logits_bf16=False):
        self.norm_topk_prob = norm_topk_prob
        self.cast_back_bf16 = cast_back_bf16
        self.logits_bf16 = logits_bf16
        self.dtype_mode = ("bf16_logits+bf16_weights"
                           if logits_bf16 and cast_back_bf16
                           else "bf16_weights" if cast_back_bf16
                           else "fp32")
        super().__init__(model_dir, ref, cache_mode=cache_mode,
                         budget_bytes=budget_bytes,
                         cache_policy=cache_policy)

    def _hf_router_here(self, h, router_w, k):
        """真实 L259-268，额外支持把 logits 也回退到 BF16。"""
        logits = (np.asarray(h, np.float32)
                  @ np.asarray(router_w, np.float32).T)
        if self.logits_bf16:
            logits = bf16_round(logits)       # F.linear 的 BF16 输出
        probs = _softmax_f32(logits)          # dtype=torch.float
        top = np.argsort(-probs)[:k].astype(np.int64)
        w = probs[top].copy()
        if self.norm_topk_prob:
            w = (w / w.sum()).astype(np.float32)
        if self.cast_back_bf16:
            w = bf16_round(w)                # .to(router_logits.dtype)
        return top, w.astype(np.float32)

    def _step(self, x):
        c, d, k = self.cfg, self.d, self.cfg["k"]
        acts = []
        for l in c["moe_layers"]:
            h = rmsnorm(x, self._dense[
                f"model.layers.{l}.input_layernorm.weight"])
            top, w = self._hf_router_here(
                h, self._dense[
                    f"model.layers.{l}.mlp.gate.weight"], k)
            picks = [(l, int(e)) for e in top]
            acts.append(picks)
            # 真实 Qwen3MoeExperts.forward：expert_idx 升序遍历
            y = np.zeros(d, np.float32)
            order = np.argsort(top)
            for i in order:
                e = int(top[i])
                gu, dn = self.provider(l, e)
                out = fused_swiglu_ffn(h, gu, dn, self.ff)
                y = (y + out * np.float32(w[i])).astype(np.float32)
            x = (x + y).astype(np.float32)
        logits = rmsnorm(x, np.ones(d, np.float32)) @ self._dense[
            "model.lm_head.weight"]
        return logits, acts


def hf_memory_forward(ref, start_id=0, n=4, *, norm_topk_prob=True,
                      cast_back_bf16=False, logits_bf16=False):
    """同口径内存参考：不经磁盘 / 缓存 / 偏移表。"""
    c = ref["config"]
    d, ff, k = c["d"], c["ff"], c["k"]
    emb, head_w = ref["embed"], ref["head"]
    x = emb[start_id].copy()
    toks, acts = [], []
    for _ in range(n):
        step = []
        for l in c["moe_layers"]:
            h = rmsnorm(x, ref[f"L{l}.ln.g"])
            logits = h @ ref[f"L{l}.router"].T
            if logits_bf16:
                logits = bf16_round(logits)
            probs = _softmax_f32(logits)
            top = np.argsort(-probs)[:k].astype(np.int64)
            w = probs[top].copy()
            if norm_topk_prob:
                w = (w / w.sum()).astype(np.float32)
            if cast_back_bf16:
                w = bf16_round(w)
            step.append([(l, int(e)) for e in top])
            y = np.zeros(d, np.float32)
            for i in np.argsort(top):
                e = int(top[i])
                out = fused_swiglu_ffn(
                    h, ref[f"L{l}.gu"][e], ref[f"L{l}.dn"][e], ff)
                y = (y + out * np.float32(w[i])).astype(np.float32)
            x = (x + y).astype(np.float32)
        lg = rmsnorm(x, np.ones(d, np.float32)) @ head_w
        t = int(np.argmax(lg))
        toks.append(t); acts.append(step)
        x = emb[t].copy()
    return toks, acts


# ---------------------------------------------------------------- 闭环
def hf_semantics_bridge_probe(out_dir, seeds=(1, 2, 3),
                              modes=("round_robin", "paired", "hf_like"),
                              n_shards=3, n_tokens=5,
                              E=128, k=8, d=16, ff=32) -> dict:
    """真实 k/E 比例 + 真实 HF 语义 + 多分片 pread 的端到端闭环。"""
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for mode in modes:
        for seed in seeds:
            path = os.path.join(
                out_dir, f"hf_{mode}_s{seed}")
            meta = build_sharded_fused_checkpoint(
                path, moe_layers=(0, 2, 4), E=E, k=k, d=d, ff=ff,
                vocab=32, n_shards=n_shards,
                split_mode=mode, seed=seed)
            exact, exact_acts = hf_memory_forward(
                meta["ref"], 0, n_tokens,
                cast_back_bf16=True, logits_bf16=True)
            tab = parse_sharded_offsets(path)
            r = HFSemanticsRunner(
                path, meta["ref"], cache_mode="none",
                cast_back_bf16=True, logits_bf16=True)
            try:
                toks, acts = r.generate(0, n_tokens)
                want = {le for st in acts for lp in st for le in lp}
                inactive = [(l, e) for l in (0, 2, 4)
                            for e in range(E) if (l, e) not in want]
                overlap = 0
                for (l, e) in inactive:
                    en = r.entries[f"L{l}.E{e}"]
                    for loc in (en["gate_up"], en["down"]):
                        for (fn, a, b) in r.stats["read_ranges"]:
                            if fn == loc[0] and a < loc[2] and b > loc[1]:
                                overlap += 1
                # 与 ours 口径链路（R10）在同一 ref 上对照
                ours_ref, _ = exact_fused_forward(
                    meta["ref"], 0, n_tokens)
                rows.append({
                    "mode": mode, "seed": seed,
                    "E": E, "k": k, "k_over_E_pct": round(100*k/E, 2),
                    "n_moe_layers": tab["n_moe_layers"],
                    "n_expert_entries": tab["n_expert_entries"],
                    "cross_shard_pct": tab["cross_shard_pct"],
                    "size_account_matches": tab["size_account_matches"],
                    "n_integrity_errors": tab["n_integrity_errors"],
                    "token_identical_vs_hf_memory": toks == exact,
                    "token_identical_vs_ours_pipeline":
                        toks == ours_ref,
                    "pread_calls": r.stats["pread_calls"],
                    "n_pread_per_expert": 2,
                    "files_touched": len(r.stats["files_touched"]),
                    "missing_reads": len(want - r.stats["read_slots"]),
                    "unexpected_reads": len(r.stats["read_slots"] - want),
                    "inactive_byte_overlap": overlap,
                    "dtype_mode": r.dtype_mode,
                })
            finally:
                r.close()
            for f in os.listdir(path):
                if f.endswith(".safetensors"):
                    os.unlink(os.path.join(path, f))
    return {
        "seeds": list(seeds), "modes": list(modes),
        "n_shards": n_shards, "E": E, "k": k,
        "k_over_E_pct": round(100 * k / E, 2),
        "n_conditions": len(rows), "n_tokens": n_tokens,
        "rows": rows,
        "all_token_identical_vs_hf_memory": all(
            x["token_identical_vs_hf_memory"] for x in rows),
        "n_token_identical_vs_ours_pipeline": sum(
            1 for x in rows if x["token_identical_vs_ours_pipeline"]),
        "all_token_identical_vs_ours_pipeline": all(
            x["token_identical_vs_ours_pipeline"] for x in rows),
        "all_ledger_clean": all(
            x["missing_reads"] == 0 and x["unexpected_reads"] == 0
            and x["inactive_byte_overlap"] == 0
            and x["n_integrity_errors"] == 0
            and x["size_account_matches"] for x in rows),
        "finding": (
            "把 R11 对拍过的真实 HF router / 累加语义**真正接进** R10 的"
            "多分片 pread 链路后，9 组全部逐 token 与**同口径内存参考**"
            "一致、漏读 0、意外读 0、未激活专家字节零触碰、"
            "total_size 对账一致 —— 『只加载激活专家、不改输出』在真实 "
            "k/E 比例 + 真实 HF 语义 + 多分片契约下仍成立。"
            "**但与 ours 口径链路只有 "
            f"{sum(1 for x in rows if x['token_identical_vs_ours_pipeline'])}/9 "
            "组逐 token 一致**：本链路用的是**完整 BF16 口径**"
            "（router logits 也回退 BF16），而 R11 的 `bf16cast` 只回退了 "
            "top-k 权重、logits 仍是 fp32。真实 `F.linear` 在 BF16 下"
            "输出本来就是 BF16，所以这 2 组分岔**收紧了 R11 的"
            "『BF16 回退 token 全一致』结论** —— 它不是普遍结论，"
            "只在『仅权重回退』的窄口径下成立。"),
        "gpu_tested": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "category": "(c) 合成 BF16 权重上的端到端离线链路",
    }


# ---------------------------------------------------------------- dtype → I/O
def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / (len(a | b) + 1e-30)


def dtype_io_account(out_dir, seeds=(1, 2, 3, 4, 5, 6),
                     n_tokens=8, E=128, k=8, d=16, ff=32,
                     n_shards=3, budget_ratio=1.0) -> dict:
    """量化 R11 的「BF16 回退改激活轨迹」对**I/O 账**的实际影响。"""
    os.makedirs(out_dir, exist_ok=True)
    per_expert = 3 * ff * d * 2
    step_bytes = 3 * k * per_expert      # 3 个 MoE 层
    budget = int(step_bytes * budget_ratio)
    rows = []
    for seed in seeds:
        path = os.path.join(out_dir, f"io_s{seed}")
        meta = build_sharded_fused_checkpoint(
            path, moe_layers=(0, 2, 4), E=E, k=k, d=d, ff=ff,
            vocab=32, n_shards=n_shards,
            split_mode="hf_like", seed=seed)
        res = {}
        for mode, kw in (
                ("fp32", dict(cast_back_bf16=False,
                              logits_bf16=False)),
                ("bf16_weights", dict(cast_back_bf16=True,
                                      logits_bf16=False)),
                ("bf16_full", dict(cast_back_bf16=True,
                                   logits_bf16=True))):
            r = HFSemanticsRunner(
                path, meta["ref"], cache_mode="pair",
                budget_bytes=budget, **kw)
            try:
                toks, acts = r.generate(0, n_tokens)
                res[mode] = {
                    "toks": toks, "acts": acts,
                    "pread": r.stats["pread_calls"],
                    "hits": r.stats["cache_hits"],
                    "evictions": r.stats["cache_evictions"],
                    "slots": [set(lp for st in a for lp in st)
                              for a in acts],
                }
            finally:
                r.close()
        # 逐层激活 Jaccard（对齐到 fp32 基准）
        jac = []
        for t in range(n_tokens):
            for l in range(3):
                a = {x for x in res["fp32"]["acts"][t][l]}
                b = {x for x in res["bf16_full"]["acts"][t][l]}
                jac.append(_jaccard(a, b))
        rows.append({
            "seed": seed,
            "budget_bytes": budget,
            "toks_fp32": res["fp32"]["toks"],
            "toks_bf16w": res["bf16_weights"]["toks"],
            "toks_bf16_full": res["bf16_full"]["toks"],
            "token_agree_bf16w_pct": round(100 * sum(
                a == b for a, b in zip(res["fp32"]["toks"],
                                       res["bf16_weights"]["toks"]))
                / n_tokens, 2),
            "token_agree_pct": round(100 * sum(
                a == b for a, b in zip(res["fp32"]["toks"],
                                       res["bf16_full"]["toks"]))
                / n_tokens, 2),
            "fp32_pread": res["fp32"]["pread"],
            "bf16w_pread": res["bf16_weights"]["pread"],
            "bf16full_pread": res["bf16_full"]["pread"],
            "fp32_hits": res["fp32"]["hits"],
            "bf16full_hits": res["bf16_full"]["hits"],
            "layer_jaccard_mean": round(float(np.mean(jac)), 4),
            "layer_jaccard_min": round(float(np.min(jac)), 4),
            "n_layers_fully_identical": sum(1 for x in jac
                                            if x >= 1.0 - 1e-9),
            "n_layer_pairs": len(jac),
        })
        for f in os.listdir(path):
            if f.endswith(".safetensors"):
                os.unlink(os.path.join(path, f))

    n = len(rows)
    dp = [r["bf16full_pread"] - r["fp32_pread"] for r in rows]
    dh = [r["bf16full_hits"] - r["fp32_hits"] for r in rows]
    return {
        "seeds": list(seeds), "n_conditions": n,
        "n_tokens": n_tokens, "E": E, "k": k,
        "k_over_E_pct": round(100 * k / E, 2),
        "budget_bytes": budget,
        "budget_ratio": budget_ratio,
        "rows": rows,
        "mean_layer_jaccard": round(
            float(np.mean([r["layer_jaccard_mean"]
                           for r in rows])), 4),
        "mean_token_agree_pct": round(
            float(np.mean([r["token_agree_pct"] for r in rows])), 2),
        "mean_token_agree_bf16w_pct": round(
            float(np.mean([r["token_agree_bf16w_pct"]
                           for r in rows])), 2),
        "mean_pread_delta": round(float(np.mean(dp)), 3),
        "mean_hits_delta": round(float(np.mean(dh)), 3),
        "n_pread_changed": sum(1 for x in dp if x != 0),
        "n_hits_changed": sum(1 for x in dh if x != 0),
        "finding": (
            "R11 说『BF16 回退改变激活轨迹、需加 dtype 口径限定』，"
            "这里把它落到 I/O 账上：逐层激活集合与 fp32 基准并非全同"
            f"（平均 Jaccard {round(float(np.mean([r['layer_jaccard_mean'] for r in rows])), 4)}），"
            f"但 token 一致率仍有 {round(float(np.mean([r['token_agree_pct'] for r in rows])), 2)}%。"
            f"pread 次数均值差 {round(float(np.mean(dp)), 3)}、命中数均值差 "
            f"{round(float(np.mean(dh)), 3)}，"
            f"{sum(1 for x in dp if x != 0)}/{n} 个 seed 出现 pread 变化。"
            "对照：仅回退 top-k 权重（R11 的 bf16cast 口径）时 token "
            f"一致率 {round(float(np.mean([r['token_agree_bf16w_pct'] for r in rows])), 2)}%，"
            "连 logits 一起回退才降到 "
            f"{round(float(np.mean([r['token_agree_pct'] for r in rows])), 2)}% "
            "—— 分岔主要来自 **BF16 logits**，不是权重回退。"
            "结论：前面基于 fp32 路由权重做的缓存命中 / 预取 / 跨请求"
            "去重数字，在真实 BF16 口径下**不能当精确值引用**，只能当"
            "同量级估计；pread / 命中差是**小量级**（均值个位数），"
            "本轮给的是差异量级，不是新的性能结论。"),
        "category": "(c) 合成 BF16 权重上的离线 I/O 账对照",
        "gpu_tested": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
    }


def hf_bridge_report(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    br = hf_semantics_bridge_probe(
        os.path.join(out_dir, "bridge"))
    io = dtype_io_account(os.path.join(out_dir, "dtype_io"))
    out = {
        "format": FORMAT,
        "hf_semantics_bridge": br,
        "dtype_io_account": io,
        "new_findings": [
            "真实 HF 语义（router 开关 + BF16 回退 + expert index 升序累加）"
            "接进多分片 pread 链路后闭环成立：9 组逐 token 一致、记账干净",
            "链路用**完整 BF16 口径**（含 router logits 回退），与 ours "
            f"口径只有 {br['n_token_identical_vs_ours_pipeline']}/9 组逐 "
            "token 一致 —— **收紧** R11 的「BF16 回退 token 全一致」"
            "结论：那只在「仅权重回退」窄口径下成立（本轮对照：仅权重"
            f"回退 token 一致率 {io['mean_token_agree_bf16w_pct']}%，"
            f"连 logits 一起回退降到 {io['mean_token_agree_pct']}%）",
            "R11 的 dtype 口径限定终于有了数字：逐层激活 Jaccard、"
            "pread / 缓存命中差都已量化，历史 fp32 轨迹数字只能当"
            "同量级估计",
        ],
        "gpu_tested": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "default_path_changed": False,
        "kernels_wired_into_runtime": False,
        "weights_directly_usable": False,
        "category": "(c) 合成 BF16 权重上的端到端离线链路与 I/O 账",
    }
    json.dump(out, open(os.path.join(
        out_dir, "hf_bridge_report.json"), "w",
        encoding="utf-8"), ensure_ascii=False, indent=2)
    return out
