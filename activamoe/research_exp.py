"""研究第二轮实验内核（对应《相似方向深度研究与借鉴》第八章第三、四步）。

四个实验里前两个在本模块：
- :func:`prefetch_gate_scan` 预取门控 + 注入延迟扫描
- :func:`jaccard_groups` / :func:`grouping_report` 跨请求二次分组

**口径纪律**（报告反复强调，这里逐条落实）：
- mincore 查到的是**本机真实 OS 页缓存驻留状态**，不是模拟；
- `sleep(delay)` 注入的是**解析式设备延迟仿真**，不是真实设备实测；
- 门控实验不碰生产推理路径，不改 store，全部离线回放同一条真实
  router trace；
- 所有 wall 数字做交错重复 + 配对 + CI，不写死方向。
"""
from __future__ import annotations

import ctypes
import math
import mmap
import os
import time
from collections import Counter, defaultdict

import numpy as np

from .policies import simulate

PAGE = 4096


# ---------------------------------------------------------------- 页缓存热探测
class PageHot:
    """用 mincore 真查分片文件的 OS 页缓存驻留位。

    ``hot(layer, expert)`` 返回该专家槽位首字节所在页是否已在 page cache。
    这是**真实内核状态查询**，不是「读过的集合」软件模拟。
    容器若无 mmap/mincore 权限，构造会抛异常，由调用方降级并标注。
    """

    def __init__(self, shards_dir: str, slot_bytes: int, n_layers: int):
        self.slot_bytes = int(slot_bytes)
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.mmap.restype = ctypes.c_void_p
        self.libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.c_void_p]
        self.libc.mincore.restype = ctypes.c_int
        self._maps = []
        for l in range(n_layers):
            p = os.path.join(shards_dir, f"L{l:03d}.ash")
            fd = os.open(p, os.O_RDONLY)
            size = os.fstat(fd).st_size
            base = self.libc.mmap(None, size, mmap.PROT_READ,
                                  mmap.MAP_SHARED, fd, 0)
            if base in (0, ctypes.c_void_p(-1).value):
                os.close(fd)
                raise OSError(f"mmap 失败 {p}: {ctypes.get_errno()}")
            os.close(fd)
            self._maps.append((base, size, (size + PAGE - 1) // PAGE))

    def close(self):
        for base, size, _ in self._maps:
            try:
                self.libc.munmap(ctypes.c_void_p(base), size)
            except Exception:
                pass
        self._maps = []

    def hot(self, layer: int, expert: int) -> bool:
        if layer >= len(self._maps):
            return False
        base, size, npages = self._maps[layer]
        idx = int(expert * self.slot_bytes) // PAGE
        if idx < 0 or idx >= npages:
            return False
        vec = (ctypes.c_ubyte * npages)()
        rc = self.libc.mincore(ctypes.c_void_p(base), size, vec)
        if rc != 0:
            return False                       # 查询失败保守当作冷
        return bool(vec[idx] & 1)

    def hot_fraction(self):
        tot = res = 0
        for base, size, npages in self._maps:
            vec = (ctypes.c_ubyte * npages)()
            if self.libc.mincore(ctypes.c_void_p(base), size, vec) == 0:
                tot += npages
                res += sum(1 for x in vec if x & 1)
        return round(res / max(tot, 1), 4)

    def try_drop(self, shards_dir: str, n_layers: int):
        """尝试用 POSIX_FADV_DONTNEED 丢弃 clean 页，造冷页对照。

        容器内可能无效；返回 drop 前后驻留比例，由调用方判断是否真生效，
        **不假装清了页缓存**。
        """
        before = self.hot_fraction()
        for l in range(n_layers):
            p = os.path.join(shards_dir, f"L{l:03d}.ash")
            try:
                fd = os.open(p, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except (AttributeError, OSError):
                pass
        after = self.hot_fraction()
        return {"before": before, "after": after,
                "effective": bool(after < before - 0.01)}


# ---------------------------------------------------------------- 预取门控
def _simulate_prefetch(seq, policy: str, delay_ms: float,
                       lookahead: int, hot_fn, compute_ms: float = 0.05,
                       repeats: int = 1):
    """单个策略的一次回放。

    ``delay_ms`` 是注入的「设备读延迟」（sleep 仿真）；预取若命中则
    该次读的延迟被重叠掉。``lookahead`` 是提前步数（1=提前一个专家，
    L=提前一整层，见上一轮「提前一个专家全程不赚」的观测）。
    """
    prefetched = set()
    hits = wasted = 0
    injected_ms = 0.0
    for i, key in enumerate(seq):
        # ---- 预取决策：看未来 lookahead 步 ----
        if policy != "off":
            window_ms = lookahead * compute_ms
            for j in range(1, lookahead + 1):
                if i + j >= len(seq):
                    break
                fk = tuple(seq[i + j])
                if fk in prefetched:
                    continue
                is_hot = hot_fn(fk[0], fk[1]) if hot_fn else False
                if policy == "always":
                    do = True
                elif policy == "gated":
                    # 两个开关：页已热则跳过；可重叠窗口不足则跳过
                    do = (not is_hot) and (window_ms >= delay_ms)
                else:
                    do = False
                if do:
                    prefetched.add(fk)
        # ---- 消费本步 ----
        k = tuple(key)
        if k in prefetched:
            hits += 1
            prefetched.discard(k)
        else:
            # 页已热时 OS 直接给，注入延迟按 0 计；否则模拟设备读
            if hot_fn is None or not hot_fn(k[0], k[1]):
                injected_ms += delay_ms
    # 未被消费的预取 = 无效搬运
    wasted = len(prefetched)
    return {"hits": hits, "wasted": wasted,
            "injected_ms": round(injected_ms, 4)}


def prefetch_gate_scan(model_dir: str, seq, n_layers: int,
                       slot_bytes: int,
                       delays=(0.0, 0.05, 0.2, 1.0, 8.0),
                       lookaheads=(1, 8),
                       compute_ms: float = 0.05,
                       repeats: int = 7,
                       page_state: str = "as-is"):
    """注入延迟 × 提前量 × 策略的三因子扫描（交错重复、配对）。

    ``page_state``: ``as-is``（用当前真实页状态）/ ``cold``（试 fadvise
    DONTNEED，是否生效会如实报告）/ ``hot``（先全量读一遍再测）。
    """
    shards = os.path.join(model_dir, "shards")
    try:
        ph = PageHot(shards, slot_bytes, n_layers)
        drop = None
        if page_state == "cold":
            drop = ph.try_drop(shards, n_layers)
        elif page_state == "hot":
            for l in range(n_layers):
                with open(os.path.join(shards, f"L{l:03d}.ash"),
                          "rb") as f:
                    f.read()
        hot_frac = ph.hot_fraction()
        hot_fn = ph.hot
        page_cache_real = True
        reason = None
    except Exception as e:
        ph, hot_fn, hot_frac, drop = None, None, None, None
        page_cache_real = False
        reason = f"{type(e).__name__}: {e}"

    rows = []
    rng = np.random.default_rng(23)
    for d in delays:
        for la in lookaheads:
            # 三种策略交错随机顺序重复，配对比较
            rec = {"off": [], "always": [], "gated": []}
            walls = {"off": [], "always": [], "gated": []}
            for rep in range(repeats):
                order = ["off", "always", "gated"]
                rng.shuffle(order)
                for p in order:
                    t0 = time.perf_counter()
                    r = _simulate_prefetch(seq, p, d, la, hot_fn,
                                           compute_ms)
                    walls[p].append((time.perf_counter() - t0) * 1000)
                    # 主指标只用解析式注入延迟：mincore 探测次数随策略变化，
                    # 把本机 wall 混进来会污染策略比较（always 探测更多）。
                    rec[p].append(r["injected_ms"])
            out = {"delay_ms": d, "lookahead": la,
                   "compute_ms_per_step_assumed": compute_ms,
                   "policies": {}}
            for p, v in rec.items():
                a = np.array(v)
                w = np.array(walls[p])
                out["policies"][p] = {
                    "median_ms": round(float(np.median(a)), 4),
                    "ci95": [round(float(np.percentile(a, 2.5)), 4),
                             round(float(np.percentile(a, 97.5)), 4)],
                    "wall_probe_median_ms": round(float(np.median(w)), 4),
                }
            # 配对差：gated / always 相对 off
            off = np.array(rec["off"])
            for p in ("always", "gated"):
                diff = np.array(rec[p]) - off
                out["policies"][p]["paired_diff_median_ms"] = round(
                    float(np.median(diff)), 4)
                out["policies"][p]["paired_ci95"] = [
                    round(float(np.percentile(diff, 2.5)), 4),
                    round(float(np.percentile(diff, 97.5)), 4)]
                out["policies"][p]["faster_n"] = int((diff < 0).sum())
            # 预取有效性（用中位数那次的 hits/wasted 近似，另跑一次确定性）
            for p in ("always", "gated"):
                r = _simulate_prefetch(seq, p, d, la, hot_fn, compute_ms)
                out["policies"][p]["prefetch_hits"] = r["hits"]
                out["policies"][p]["wasted_prefetches"] = r["wasted"]
            rows.append(out)
    if ph is not None:
        ph.close()
    return {
        "page_cache_probe": {
            "mincore_used": page_cache_real,
            "page_state_requested": page_state,
            "resident_page_fraction": hot_frac,
            "fadvise_drop": drop,
            "note": ("mincore 查的是本机真实 OS 页缓存驻留位；"
                     "但 delay_ms 是 sleep 注入的解析式仿真，不是设备实测。"
                     "fadvise 若 effective=False，说明容器未真正清页缓存，"
                     "该档按 as-is 解释"),
            **({} if page_cache_real else {"reason": reason}),
        },
        "delays_ms": list(delays), "lookaheads": list(lookaheads),
        "repeats": repeats, "rows": rows,
        "metric_note": "median_ms 是解析式累计注入延迟（主指标）；"
                       "wall_probe_median_ms 含 mincore 探测次数差异，"
                       "仅作参考、不参与策略优劣判定",
        "identity_warning": (
            "预取命中即扣掉注入延迟，所以 gated/always 相对 off 的负差是"
            "本解析模型的恒等式，不是性能发现。此扫描只能验证门控的"
            "开关行为，不能回答『预取省多少时间』。"),
        "page_state_control_failed": bool(
            page_cache_real and hot_frac == 0.0),
        "category": "(c) 本原型 CPU 观测；注入延迟属解析式仿真；"
                    "属形式验证而非性能实验",
    }


def gate_ratio_scan(seq, hot_fn, delays=(0.05, 0.2, 1.0, 8.0),
                    compute_ms_grid=(0.05, 0.1, 0.2, 0.5, 1.0, 2.0),
                    lookahead: int = 8):
    """门控开启率 vs 「可重叠窗口 / 设备读延迟」比。

    这才是本解析模型真正能回答的问题：门控是一个**比值判据**，不是
    「延迟超过某个绝对阈值就转正」。固定 compute_ms 时得到的
    「delay>0.4ms 就全关」只是写死窗口的产物，不是物理拐点。
    """
    rows = []
    for cm in compute_ms_grid:
        window = lookahead * cm
        for d in delays:
            ratio = window / max(d, 1e-9)
            r = _simulate_prefetch(seq, "gated", d, lookahead,
                                   hot_fn, cm)
            r_off = _simulate_prefetch(seq, "off", d, lookahead,
                                       hot_fn, cm)
            rows.append({
                "compute_ms_per_step": cm,
                "delay_ms": d,
                "window_ms": round(window, 4),
                "window_over_delay": round(ratio, 3),
                "gate_open_rate": round(r["hits"] / max(len(seq), 1), 4),
                "prefetch_hits": r["hits"],
                "wasted": r["wasted"],
                "injected_ms_gated": r["injected_ms"],
                "injected_ms_off": r_off["injected_ms"],
                "identity_diff_ms": round(
                    r["injected_ms"] - r_off["injected_ms"], 4),
            })
    return {
        "rows": rows,
        "identity_warning": (
            "「gated 比 off 少 X ms」在本解析模型里是恒等式："
            "预取命中就直接扣掉注入延迟，因此它**不构成性能证据**，"
            "不能用来支持『预取能省多少时间』。本表只用于验证"
            "门控是一个 window/delay 比值开关。"),
        "absolute_threshold_not_established": True,
        "note": "上一轮报告的『约 0.2ms 起转正』来自真 sleep 注入 + "
                "oracle 提前一整层的 wall 观测；本解析模型口径不同，"
                "不能复现也不否证那个拐点。",
        "category": "(c) 解析式模型的形式验证（sanity check）",
    }


# ---------------------------------------------------------------- 跨请求分组
def _jaccard(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(len(A | B), 1)


def jaccard_groups(per_step_keys: dict, threshold: float = 0.55):
    """把同一步的多个请求按激活集合 Jaccard 相似度贪心分组。

    ``per_step_keys``: {step: {request_id: [(l,e), ...]}}
    返回 {step: [[req, ...], ...]}。不引入预测器，只用已到达的真实路由。
    """
    out = {}
    for st, reqmap in sorted(per_step_keys.items()):
        ids = list(reqmap)
        groups = []
        used = set()
        for rid in ids:
            if rid in used:
                continue
            cur = [rid]
            used.add(rid)
            for other in ids:
                if other in used:
                    continue
                # 与当前组所有成员的相似度都要过线
                if all(_jaccard(reqmap[rid], reqmap[o]) >= threshold
                       for o in cur):
                    cur.append(other)
                    used.add(other)
            groups.append(cur)
        out[st] = groups
    return out


def grouping_report(per_step_keys: dict, thresholds=(0.0, 0.4, 0.55, 0.75),
                    capacity: int = 6, slot_bytes: int = 4096):
    """分组的**正确指标**：每批需同时驻留的专家集合，以及缓存命中率。

    注意：按 (层,专家) 去重时，分组后各组专家集合的并集仍等于全集，
    Σ|set_g| ≥ |∪set_g|，所以 **GEMM 调用数必然不降**（等号仅当各组
    不相交）。分组真正的价值在「每批同时需要的专家数下降 → 槽位预算
    更容易覆盖」，命中率才是该测的指标。这里把这个反直觉点算清楚。
    """
    rows = []
    for th in thresholds:
        groups_all = jaccard_groups(per_step_keys, th)
        n_groups, sum_group_uniq, sum_baseline_uniq, sum_naive = 0, 0, 0, 0
        widths = []
        # 分组后的访问序列：按组交错喂给缓存模拟器
        grouped_seq = []
        baseline_seq = []
        for st, groups in sorted(groups_all.items()):
            reqmap = per_step_keys[st]
            base_keys = [(l, e) for keys in reqmap.values()
                         for (l, e) in keys]
            baseline_seq.extend(tuple(x) for x in base_keys)
            sum_baseline_uniq += len(set(base_keys))
            for g in groups:
                n_groups += 1
                widths.append(len(g))
                ks = [(l, e) for r in g for (l, e) in reqmap[r]]
                sum_naive += len(ks)
                u = set(ks)
                sum_group_uniq += len(u)
                grouped_seq.extend(tuple(x) for x in ks)
        sim_base = simulate(baseline_seq, capacity, "lru", slot_bytes)
        sim_grp = simulate(grouped_seq, capacity, "lru", slot_bytes)
        rows.append({
            "threshold": th,
            "n_steps": len(groups_all),
            "n_groups": n_groups,
            "mean_group_width": round(sum(widths) / max(len(widths), 1), 2),
            "baseline_unique_per_step_sum": sum_baseline_uniq,
            "grouped_unique_per_step_sum": sum_group_uniq,
            "gemm_calls_change_pct": round(
                100 * (sum_group_uniq / max(sum_baseline_uniq, 1) - 1), 2),
            "lru_hit_baseline_pct": sim_base["hit_rate_pct"],
            "lru_hit_grouped_pct": sim_grp["hit_rate_pct"],
            "hit_delta_pp": round(sim_grp["hit_rate_pct"]
                                  - sim_base["hit_rate_pct"], 2),
        })
    return {
        "capacity_experts": capacity,
        "rows": rows,
        "note": ("GEMM 调用数按 Σ|各批去重专家集合| 计，分组后数学上不降"
                 "（Σ|set_g|>=|∪set_g|）；本实验测的是「每批同时驻留专家数」"
                 "与 LRU 命中率变化，不是 wall 收益（未测）"),
        "wall_latency_measured": False,
        "category": "(c) 离线缓存模拟 + 真实 router trace",
    }
