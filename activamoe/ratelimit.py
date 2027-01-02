"""单进程与池共用的滑动窗口限流器（按客户端 IP / 限流键）。

替换原先在 server._gate 与 _PoolState.gate 里各抄一遍的
``rate_bucket`` 字典 + 清理逻辑。那段逻辑有两个实测出来的缺陷：

1. 单进程侧先 ``setdefault(ip, deque())`` 再在桶数 > 4096 时清理，
   清理条件 ``not bucket[k]`` 恰好命中**刚创建的当前 IP**（空 deque），
   把它 pop 掉；随后 ``dq.append(now)`` 写进一个已不在字典里的孤儿
   deque，本次请求完全不计数，下个请求又拿到新桶。实测 --rate-limit 2
   下高基数 IP 场景中，一个全新 IP 连发 3 次全是 200，限流形同虚设。
2. 池侧清理放在 append 之后，虽无孤儿问题，但 ``list(dict)[:2048]``
   是按**插入顺序**一刀切，活跃 IP 只要插得早就会被抹掉历史额度。
   实测 4096 个活跃 IP 后再来一个新 IP，老 IP 的额度被刷新，连发两次
   都是 200（本应 429）。

这里统一为 LRU ``OrderedDict``：
* 每次 check 都 ``move_to_end``，持续活跃的键永远在末尾；
* 回收只从最旧端按空闲时长（idle_ttl = 2×窗口）进行，与 LRU 顺序一致；
* 容量上限是**防御性**的：没有过期项可清时，拒绝新键并计
  ``over_capacity``，绝不淘汰活跃桶来腾位置，也不静默刷新任何人额度；
* 所有状态在自带锁内，调用方无需再持 gate_lock。
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque

from .observability import retry_after_seconds


class SlidingWindowLimiter:
    def __init__(self, limit, window=60.0, max_keys=4096,
                 idle_ttl=None):
        self.limit = int(limit)
        self.window = float(window)
        self.max_keys = int(max_keys)
        self.idle_ttl = (2.0 * self.window if idle_ttl is None
                         else float(idle_ttl))
        self._buckets = OrderedDict()
        # 最后访问时间（含被 429 拒绝的访问）：LRU 顺序与它一致，
        # 空闲回收用时间戳判据，不用「最后一次成功请求」的时间，
        # 免得持续超限的键被当成空闲而提前回收。
        self._last_seen = {}
        self._lock = threading.Lock()
        self.evictions = 0          # 空闲回收数
        self.over_capacity = 0      # 因容量上限被拒的新键数

    def _prune_locked(self, now):
        # LRU 顺序 == 最后访问时间顺序：清到第一个仍活跃的键即可
        while self._buckets:
            k = next(iter(self._buckets))
            if now - self._last_seen.get(k, 0.0) <= self.idle_ttl:
                break
            self._buckets.pop(k, None)
            self._last_seen.pop(k, None)
            self.evictions += 1

    def check(self, key, now=None):
        """返回 (allowed, retry_after_seconds)。limit<=0 表示不限流。"""
        if self.limit <= 0:
            return True, 0
        now = time.time() if now is None else float(now)
        with self._lock:
            self._prune_locked(now)
            is_new = key not in self._buckets
            if is_new and len(self._buckets) >= self.max_keys:
                # 活跃 IP 数真的超过上限：不让新键挤掉任何活跃桶。
                # 拒绝比静默刷新别人的额度更可预期，也可观测。
                self.over_capacity += 1
                return False, max(1, int(self.window + 0.999))
            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq
            self._buckets.move_to_end(key)
            self._last_seen[key] = now
            while dq and now - dq[0] > self.window:
                dq.popleft()
            if len(dq) >= self.limit:
                return False, retry_after_seconds(dq, now, self.window)
            dq.append(now)
            return True, 0

    def stats(self):
        """供 /v1/metrics 排障；不暴露任何 IP 字面量。"""
        with self._lock:
            return {"limit": self.limit, "window_s": self.window,
                    "tracked_keys": len(self._buckets),
                    "max_keys": self.max_keys,
                    "evictions": self.evictions,
                    "over_capacity": self.over_capacity}


def check_error_path(limiter, headers, peer_ip, trust_proxy=False,
                     trusted_hops=1, draining=False):
    """标准库错误路径（501 / 400 / 431 / 505）的限流兜底。

    实测（--rate-limit 2，单进程与池均复现）：连发 5 个 ``PUT`` 得到
    5 个 501，连发畸形请求行得到 5 个 400，连发 70KB 超长头得到 5 个
    431 —— **没有一次 429**。这些响应走 BaseHTTPRequestHandler 的
    ``send_error()``，不经过任何 do_* 方法，因此前面几轮建立的
    「限流唯一口径」被整类错误请求绕过：恶意客户端可以无限打未知方法、
    畸形请求行或超长头，服务只能靠线程/CPU 硬扛。

    返回 None 表示放行，否则返回 (429, message, retry_after)，与
    ``_PoolState.gate`` 的三元组形状一致，调用方直接接 _err 即可。
    这里不豁免探活路径：无法可靠解析路径的畸形请求本就不该免费，
    而 ``PUT /live`` 这类异常请求也不是真正的健康检查。
    """
    if draining:
        return (503, "服务正在排空，请稍后重试", None)
    if limiter is None:
        return None
    # limit<=0 表示不限流，由 SlidingWindowLimiter.check 自己决定，
    # 这里不重复一份语义。
    from .client_ip import client_ip  # 局部导入，避免与上层模块形成环
    ip = client_ip(headers, peer_ip, trust_proxy, trusted_hops)
    ok, retry_after = limiter.check(ip)
    if ok:
        return None
    return (429, "速率超限（每 IP 每分钟）", str(retry_after))
