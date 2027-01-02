"""MoE 批推理内核：把 batch 内 token 按专家分组，每个专家只做一次 GEMM。

逐请求路径里，一层里 B 个 token × top-k 个专家 = ``B*k`` 次专家 GEMM；
这里按 ``(layer, expert)`` 去重分组，一层最多 ``E`` 次，通常远小于
``B*k``。这是服务端 MoE 推理最核心的一块，也是前五轮一直缺的
「批处理 / 动态 batching」。

数值边界（实测）：
- B=1 直接走原 ``ActivaMoE._step``，**逐 bit 一致**；
- B>1 时 batched GEMM 与逐行 gemv 有约 2e-6 浮点差（BLAS kernel 不同），
  叠加到 logits 后可能造成 argmax 分岔。提供 ``strict=True`` 退回
  逐请求串联，保证 100% 等价。
- attention 用 pad + mask 支持各请求不同 KV 长度。

    from activamoe.batch import BatchEngine
    be = BatchEngine(model)
    r = be.batch_generate(["ROMEO: ", "JULIET: "], max_new_tokens=16)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .runtime import Generation, _gelu, _ln
from .sampling import SamplingParams, sample
from .stops import StopCondition


@dataclass
class BatchResult:
    results: list
    stats: dict = field(default_factory=dict)


class BatchEngine:
    def __init__(self, model):
        self.m = model
        self.reset()

    def reset(self):
        self.stats = {
            "expert_gemms": 0,        # 分组后实际做的专家 GEMM 次数
            "naive_gemms": 0,         # 逐请求独立会做的次数
            "batched_steps": 0,       # 真正走 batched 前向的步数
            "strict_steps": 0,        # B=1 走原路径的步数
            "prefill_rows": 0, "decode_rows": 0,
        }

    # ---------------------------------------------------------------- 前向
    def _step_batch(self, X, states, pos_arr, provider, acts):
        """X:(B,d) -> LG:(B,vocab)。states 是 B 个独立 KV 状态。"""
        m, c, D = self.m, self.m.config, self.m.dense
        B, d = X.shape
        self.stats["batched_steps"] += 1

        for l in range(c.L):
            q = f"L{l}."
            H = _ln(X, D[q + "ln1.g"])
            Qt = H @ D[q + "Wq"]
            Kt = H @ D[q + "Wk"]
            Vt = H @ D[q + "Wv"]

            # 每请求独立 KV；超窗丢最早的
            for i in range(B):
                kv = states[i][l]
                kv["K"].append(Kt[i].copy())
                kv["V"].append(Vt[i].copy())
                if len(kv["K"]) > c.max_position_embeddings:
                    kv["K"].pop(0); kv["V"].pop(0)

            # 变长 KV -> pad + mask，一次 batched attention
            lens = np.array([len(states[i][l]["K"]) for i in range(B)])
            T = int(lens.max())
            Kp = np.zeros((B, T, d), np.float32)
            Vp = np.zeros((B, T, d), np.float32)
            for i in range(B):
                n = int(lens[i])
                Kp[i, :n] = np.stack(states[i][l]["K"])
                Vp[i, :n] = np.stack(states[i][l]["V"])
            sc = np.einsum("btd,bd->bt", Kp, Qt) / math.sqrt(d)
            sc[np.arange(T)[None, :] >= lens[:, None]] = -np.inf
            sc = sc - sc.max(axis=1, keepdims=True)
            a = np.exp(sc); a /= a.sum(axis=1, keepdims=True)
            ctx = np.einsum("bt,btd->bd", a, Vp)
            X = X + ctx @ D[q + "Wo"]

            # router + 分组专家
            H2 = _ln(X, D[q + "ln2.g"])
            SR = H2 @ D[q + "router"]                    # (B,E)
            top = np.argsort(-SR, axis=1)[:, :c.k]        # (B,k)
            sel = np.take_along_axis(SR, top, axis=1)
            w = np.exp(sel - sel.max(axis=1, keepdims=True))
            w /= w.sum(axis=1, keepdims=True)

            groups = {}
            for i in range(B):
                for j in range(c.k):
                    groups.setdefault(int(top[i, j]), []).append((i, j))
            self.stats["naive_gemms"] += B * c.k

            cache = {}
            for e, items in groups.items():
                idx = np.array([it[0] for it in items], np.int64)
                ep = provider(l, e)
                Z = _gelu(m._linear(H2[idx], ep["W1"], ep["b1"]))
                Ye = m._linear(Z, ep["W2"], ep["b2"])
                cache[e] = (idx, Ye, {i: r for r, i in enumerate(idx)})
                self.stats["expert_gemms"] += 1

            # 按 token、按 top-k 顺序累加，与逐请求循环顺序完全一致
            Y = np.zeros((B, d), np.float32)
            for i in range(B):
                for j in range(c.k):
                    e = int(top[i, j])
                    idx, Ye, pos = cache[e]
                    Y[i] += np.float32(w[i, j]) * Ye[pos[i]]
            X = X + Y
        return _ln(X, D["ln_f.g"]) @ D["head"]             # (B,V)

    # ---------------------------------------------------------------- 生成
    def batch_generate(self, prompts: list, max_new_tokens: int = 16,
                       sampling: SamplingParams | None = None,
                       seed: int = 0, strict: bool = False,
                       seeds: list | None = None,
                       on_step=None,
                       stop: StopCondition | None = None) -> BatchResult:
        """``on_step(step, nxts)`` 在每个 decode 步采样后调用，
        供 SSE 流式推送；不影响数值路径。"""
        """``seeds`` 给定时，每个请求用 ``default_rng(seeds[i])`` 独立采样，
        与逐请求 ``generate(..., sampling=sp)`` 等价；不给则共享一条
        随机流（旧行为，保留兼容）。"""
        """批量生成。``strict=True`` 时逐个调用原 ``generate``，保证等价。"""
        """``stop`` 只在 strict（或 B==1 自动 strict）路径生效：批量前向
        让所有请求同步推进 decode，无法逐请求提前收尾。非 strict 路径
        明确报错，绝不静默忽略客户端的停止条件。"""
        m, c, D = self.m, self.m.config, self.m.dense
        self._seeds_given = seeds is not None
        if not isinstance(prompts, list) or not prompts:
            raise ValueError("prompts 必须是非空字符串数组")
        if not all(isinstance(p, str) for p in prompts):
            raise ValueError("prompts 元素必须是字符串")
        B = len(prompts)
        # 库 API 原先静默把 0 钳成 1、把 99999 钳成 1024；与 HTTP / CLI
        # 的严格口径不一致。统一快速失败。
        if isinstance(max_new_tokens, bool) or \
                not isinstance(max_new_tokens, (int, float)):
            raise ValueError("max_new_tokens 必须是整数")
        n = int(max_new_tokens)
        if isinstance(max_new_tokens, float) and \
                max_new_tokens != n:
            raise ValueError("max_new_tokens 必须是整数")
        if not (1 <= n <= 1024):
            raise ValueError(
                f"max_new_tokens 必须在 [1, 1024] 内（当前 {n}）")
        # seeds 必须在两条路径之前校验：strict 路径以前直接 seeds[i]，
        # 长度不足会 IndexError、元素非整数会抛裸 int() 报错
        if seeds is not None:
            if not isinstance(seeds, (list, tuple)) or \
                    len(seeds) != B:
                raise ValueError("seeds 必须是与 prompts 等长的数组")
            checked = []
            for x in seeds:
                if isinstance(x, bool) or not isinstance(x, (int, float)):
                    raise ValueError(f"seeds 元素必须是整数（当前 {x!r}）")
                v = int(x)
                if isinstance(x, float) and x != v:
                    raise ValueError(f"seeds 元素必须是整数（当前 {x!r}）")
                if not (0 <= v <= 2**31 - 1):
                    raise ValueError(f"seeds 元素超出范围（当前 {x!r}）")
                checked.append(v)
            seeds = checked
        sp = sampling or SamplingParams(seed=int(seed))
        goes_strict = strict or B == 1
        if stop is not None and not stop.empty and not goes_strict:
            raise ValueError(
                "批量前向不支持停止条件（eos_token_id / stop），"
                "请改用 strict=true 或 /v1/generate")

        if goes_strict:
            self.reset()
            t0 = time.perf_counter()
            # B==1 会「自动 strict」：此前该分支完全不调用 on_step，
            # 实测 /v1/batch_generate?stream=true 且单条 prompt 时
            # SSE 一个 batch.chunk 都没有，只有 done(steps=0)+[DONE]，
            # 客户端看到「零步却生成了文本」，total_tokens 也漏记。
            # 单请求时把回调透传给 generate，是真正逐 token 实时推送。
            step_cb = on_step if (on_step is not None and B == 1) else None
            if seeds is not None:
                rs = []
                for i, p in enumerate(prompts):
                    spi = SamplingParams(**{**sp.__dict__,
                                            "seed": int(seeds[i])})
                    rs.append(m.generate(p, max_new_tokens=n,
                                         sampling=spi, stop=stop,
                                         on_step=step_cb))
            else:
                rs = [m.generate(p, max_new_tokens=n, sampling=sp,
                                 stop=stop, on_step=step_cb)
                      for p in prompts]
            if on_step is not None and B > 1 and step_cb is None:
                # strict 是逐个独立生成，无法给出「所有请求同步一步」的
                # nxts；库 API 若直接这么调，按最短长度补推，保证事件
                # 契约不缺失（HTTP 层 stream 与 strict 互斥，不走这里）。
                for t in range(min(len(g.tokens) for g in rs)):
                    on_step(t, [g.tokens[t] for g in rs])
            # 命中停止条件时按实际 token 数记账，不再一律按 n+1 估算
            actual = sum(len(g.tokens) + 1 for g in rs)
            self.stats["strict_steps"] += actual
            self.stats["naive_gemms"] = c.k * c.L * actual
            self.stats["expert_gemms"] = self.stats["naive_gemms"]
            self.stats["wall_ms"] = round(
                (time.perf_counter() - t0) * 1000, 2)
            self.stats.update(self._summary(B, strict=True))
            return BatchResult(rs, dict(self.stats))

        self.reset()
        t0 = time.perf_counter()
        # 逐请求独立 rng（seeds 给定）或共享随机流（旧行为）
        rng = None if seeds is not None else np.random.default_rng(sp.seed)
        rngs = ([np.random.default_rng(x) for x in seeds]
                if seeds is not None else None)
        ids_list = [m._ctx(p, n) for p in prompts]
        states = [{l: {"K": [], "V": []} for l in range(c.L)}
                  for _ in range(B)]
        positions = [len(x) for x in ids_list]
        lg = [None] * B
        recent = [[] for _ in range(B)]
        token_local, buf = {}, bytearray(m.store.slot_bytes)
        acts = set()
        provider = lambda l, e: m.store.get(l, e, token_local, buf)
        orig_provider = provider

        def prov(l, e):
            acts.add((l, e))
            return orig_provider(l, e)

        # ---- prefill：按位置循环，active 子集一起算 ----
        max_prefill = max(len(x) for x in ids_list)
        for j in range(max_prefill):
            active = [i for i in range(B) if j < len(ids_list[i])]
            X = np.stack([
                D["tok_emb"][ids_list[i][j]]
                + D["pos_emb"][j % c.max_position_embeddings]
                for i in active]).astype(np.float32)
            token_local.clear()
            sub = self._step_batch(
                X, [states[i] for i in active],
                np.array([j % c.max_position_embeddings] * len(active)),
                prov, acts)
            self.stats["prefill_rows"] += len(active)
            for r, i in enumerate(active):
                lg[i] = sub[r]

        # ---- decode：所有请求同步推进 ----
        new_tokens = [[] for _ in range(B)]
        for t in range(n):
            LG = np.stack(lg)                              # (B,V)
            nxts = [int(sample(LG[i], sp,
                               rngs[i] if rngs is not None else rng,
                               recent[i]))
                    for i in range(B)]
            if on_step is not None:
                on_step(t, list(nxts))
            for i, nxt in enumerate(nxts):
                new_tokens[i].append(nxt)
                recent[i].append(nxt)
                if len(recent[i]) > 4096:
                    del recent[i][:-4096]
            pos_arr = np.array(
                [(positions[i] + t) % c.max_position_embeddings
                 for i in range(B)])
            X = np.stack([
                D["tok_emb"][nxts[i]] + D["pos_emb"][int(pos_arr[i])]
                for i in range(B)]).astype(np.float32)
            token_local.clear()
            lg = list(self._step_batch(X, states, pos_arr, prov, acts))
            self.stats["decode_rows"] += B

        results = []
        for i in range(B):
            results.append(Generation(
                text=m.decode(new_tokens[i]), tokens=new_tokens[i],
                prompt=prompts[i],
                stats={"activated_unique": len(acts),
                       "backend": m.store.backend,
                       "tokens": len(new_tokens[i]),
                       "batch_size": B}))
        self.stats["wall_ms"] = round(
            (time.perf_counter() - t0) * 1000, 2)
        self.stats.update(self._summary(B, strict=False))
        return BatchResult(results, dict(self.stats))

    def _summary(self, B, strict):
        e, nv = self.stats["expert_gemms"], self.stats["naive_gemms"]
        return {
            "batch_size": B,
            "strict": strict,
            "per_request_rng": getattr(self, "_seeds_given", False),
            "gemm_saved_pct": round(100 * (1 - e / max(nv, 1)), 2),
            "expert_gemms_per_token": round(e / max(
                self.stats["decode_rows"] + self.stats["prefill_rows"], 1), 3),
        }
