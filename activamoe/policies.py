"""可插拔专家缓存替换策略（对应《相似方向深度研究与借鉴》第八章第二步）。

在同一条真实 trace 上重放六种 policy，只回答一个问题：
**本负载下替换策略敏不敏感、全局热门度 pin 是否强于 LRU。**

这是离线缓存模拟：访问序列来自真实 router，但命中/换出由模拟器决定，
不经过 store、不产生 wall 延迟。因此指标只有命中率、miss 次数、
累计读字节与常驻字节；**p50/p99 延迟本模块不测、不编造**。

策略清单：
- ``lru``            现有基线（最久未用换出）
- ``fifo``           先入先出（SiDA-MoE 基线族）
- ``lfu_online``     截至当前的累计频次（在线，无未来信息）
- ``lfu_oracle_pin`` 用整条 trace 的频次静态 pin 热门专家（**用了未来
                     信息，属 oracle 上界，不是可实现策略**）
- ``shallow_first``  浅层优先保留（Fate 家族）
- ``session_ttl_pin`` 最近窗口频次 + 时间衰减（FineMoE/ADEPT 家族）
"""
from __future__ import annotations

from collections import Counter, deque

POLICIES = ("lru", "fifo", "lfu_online", "lfu_oracle_pin",
            "shallow_first", "session_ttl_pin")


class SlotCache:
    def __init__(self, capacity: int, policy: str, access_seq=None,
                 n_layers: int = 1, ttl: int = 16):
        if policy not in POLICIES:
            raise ValueError(f"未知 policy: {policy}")
        if capacity <= 0:
            raise ValueError("capacity 必须 > 0")
        self.capacity = capacity
        self.policy = policy
        self.n_layers = max(1, int(n_layers))
        self.ttl = max(1, int(ttl))
        self.resident = {}          # key -> 装入时的序号
        self.clock = 0
        self.last_used = {}
        self.freq_online = Counter()
        self.freq_window = deque(maxlen=ttl)
        self.oracle_freq = (Counter(tuple(x) for x in access_seq)
                            if access_seq is not None else Counter())
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.miss_keys = []

    def _priority(self, key):
        """返回换出优先级：值越小越该被换出。"""
        l = key[0] if isinstance(key, (tuple, list)) else 0
        if self.policy == "lru":
            return self.last_used.get(key, -1)
        if self.policy == "fifo":
            return -self.resident.get(key, 0)
        if self.policy == "lfu_online":
            return self.freq_online.get(key, 0)
        if self.policy == "lfu_oracle_pin":
            # 热门的永远不该被换出（priority 极高）
            return self.oracle_freq.get(key, 0)
        if self.policy == "shallow_first":
            # 层号越小越该保留 -> 层号大的优先换出
            return -l
        if self.policy == "session_ttl_pin":
            w = sum(1 for x in self.freq_window if x == key)
            return w * 1000 + self.last_used.get(key, -1) / 1e6
        return 0

    def access(self, key):
        self.clock += 1
        key = tuple(key) if isinstance(key, list) else key
        self.freq_online[key] += 1
        self.freq_window.append(key)
        if key in self.resident:
            self.hits += 1
            self.last_used[key] = self.clock
            return True
        self.misses += 1
        self.miss_keys.append(list(key))
        if len(self.resident) >= self.capacity:
            victim = min(self.resident, key=self._priority)
            del self.resident[victim]
            self.evictions += 1
        self.resident[key] = self.clock
        self.last_used[key] = self.clock
        return False


def simulate(access_seq, capacity: int, policy: str,
             slot_bytes: int, n_layers: int = 1, ttl: int = 16):
    c = SlotCache(capacity, policy, access_seq, n_layers, ttl)
    for k in access_seq:
        c.access(k)
    total = len(access_seq)
    return {
        "policy": policy,
        "capacity_experts": capacity,
        "resident_bytes": len(c.resident) * slot_bytes,
        "hits": c.hits,
        "misses": c.misses,
        "hit_rate_pct": round(100 * c.hits / max(total, 1), 2),
        "evictions": c.evictions,
        "cumulative_read_bytes": c.misses * slot_bytes,
        "read_over_shard_total": round(
            c.misses / max(len(set(tuple(x) for x in access_seq)), 1), 4),
        "resident_keys": [list(k) for k in sorted(c.resident)],
        "oracle": policy == "lfu_oracle_pin",
        "note": ("lfu_oracle_pin 用整条 trace 的频次，含未来信息，"
                 "只是上界参照，不是可实现策略；其余策略均为在线。"),
    }


def ab_scan(access_seq, capacities, slot_bytes: int,
            n_layers: int = 1, ttl: int = 16):
    """全因子扫描，返回按 (capacity, policy) 的指标表。"""
    rows = []
    for cap in capacities:
        for p in POLICIES:
            rows.append(simulate(access_seq, cap, p, slot_bytes,
                                 n_layers, ttl))
    return rows


def verdict(rows):
    """按报告判据给结论：策略是否敏感、全局 pin 是否强于 LRU。"""
    by_cap = {}
    for r in rows:
        by_cap.setdefault(r["capacity_experts"], {})[r["policy"]] = r
    out = []
    for cap, d in sorted(by_cap.items()):
        rates = {k: v["hit_rate_pct"] for k, v in d.items()
                 if k != "lfu_oracle_pin"}
        spread = max(rates.values()) - min(rates.values())
        lru = d["lru"]["hit_rate_pct"]
        oracle = d["lfu_oracle_pin"]["hit_rate_pct"]
        best = max(rates, key=lambda k: rates[k])
        gain = rates[best] - lru
        out.append({
            "capacity_experts": cap,
            "lru_hit_pct": lru,
            "oracle_pin_hit_pct": oracle,
            "best_online_policy": best,
            "best_online_hit_pct": rates[best],
            "online_spread_pp": round(spread, 2),
            "best_online_minus_lru_pp": round(gain, 2),
            # 决策判据看「可实现策略相对 LRU 的净增益」，
            # 而不是被最差策略拉大的 spread
            "policy_sensitive": bool(gain >= 5.0),
            "oracle_beats_lru_pp": round(oracle - lru, 2),
            "verdict": ("值得换策略" if gain >= 5.0
                        else "提升有限，不值得增加策略复杂度"),
        })
    return out
