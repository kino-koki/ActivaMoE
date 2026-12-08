"""显式双流时间线：把 stall 从「公式」变成「调度出来的结果」。

解析模型假设预取 I/O 不占关键路径、且同步 miss 与预取互不干扰；
真实系统里它们共享同一条 PCIe / NVMe 带宽，预取排错队反而会推迟下一层
的关键加载（Bevy 论文指出的「预取可能有害」）。本模块把这一点显式建模：

- compute stream：各层顺序执行，层 l 必须等关键 load 完成才能开始；
- copy stream：单一带宽资源，任务按发起时刻排队，先到先服务；
- 预取任务在层计算开始时发起，deadline 为目标层的开始时刻，迟到即作废。

返回的 stall 是调度结果，不是 io_ms(sync) 的直接求和。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LayerDemand:
    """一层对冷层带宽的需求。"""
    sync_bytes: int          # 必须在本层计算开始前搬完
    prefetch_bytes: int      # 本层发起、供未来层使用的预取
    compute_ms: float        # 本层计算时长
    label: str = ""


@dataclass
class CopyEvent:
    layer: int
    kind: str                # "critical" | "prefetch"
    nbytes: int
    start: float
    end: float
    deadline: float = -1.0
    late: bool = False


@dataclass
class TimelineResult:
    wall_ms: float
    compute_ms: float
    stall_ms: float
    copy_ms: float
    late_prefetches: int
    prefetch_events: int
    events: list = field(default_factory=list)
    per_layer_stall: list = field(default_factory=list)
    layer_starts: list = field(default_factory=list)
    layer_ends: list = field(default_factory=list)

    @property
    def late_ratio(self):
        return self.late_prefetches / max(self.prefetch_events, 1)

    @property
    def bandwidth_util(self):
        return self.copy_ms / max(self.wall_ms, 1e-9)


class Timeline:
    """共享拷贝带宽的双流模拟器。"""

    def __init__(self, cfg):
        self.cfg = cfg

    def io_ms(self, nbytes):
        return nbytes / (self.cfg.bw_gbs * 1e9) * 1e3

    def simulate(self, demands: list[LayerDemand]) -> TimelineResult:
        cfg = self.cfg
        copy_free = 0.0            # copy stream 下一个空闲时刻
        compute_end = 0.0          # 上一层计算结束（= 下一层路由结果可知时刻）
        events: list[CopyEvent] = []
        stalls = []
        layer_starts = []
        layer_ends = []
        late_tasks = []            # (copy_end, target_layer, nbytes)
        total_compute = 0.0
        total_stall = 0.0
        depth = max(cfg.prefetch_depth, 1)

        for l, d in enumerate(demands):
            t_issue = compute_end                     # 路由结果刚出来
            # 1) 关键加载：占 copy stream，层计算必须等它
            if d.sync_bytes > 0:
                start = max(copy_free, t_issue)
                end = start + self.io_ms(d.sync_bytes)
                copy_free = end
                events.append(CopyEvent(l, "critical", d.sync_bytes, start, end))
                need_by = end
            else:
                need_by = t_issue
            layer_start = max(compute_end, need_by)
            layer_starts.append(layer_start)
            stall = layer_start - compute_end
            stalls.append(stall)
            total_stall += stall
            layer_end = layer_start + d.compute_ms
            layer_ends.append(layer_end)
            total_compute += d.compute_ms
            compute_end = layer_end

            # 2) 预取：层一开始就能发起，排队占带宽，目标在 depth 层之后
            if d.prefetch_bytes > 0:
                start = max(copy_free, layer_start)
                end = start + self.io_ms(d.prefetch_bytes)
                copy_free = end
                target = l + depth
                events.append(CopyEvent(l, "prefetch", d.prefetch_bytes,
                                        start, end, target))
                late_tasks.append((end, target, d.prefetch_bytes))

        # 迟到判定：用目标层的真实开始时刻（而非估算 deadline）
        late = 0
        for end, target, nb in late_tasks:
            deadline = layer_starts[target] if target < len(layer_starts) else compute_end
            if end > deadline:
                late += 1
                for e in events:
                    if e.kind == "prefetch" and e.end == end:
                        e.late = True
                        e.deadline = deadline
                        break
        copy_busy = sum(e.end - e.start for e in events)
        return TimelineResult(
            wall_ms=compute_end,
            compute_ms=total_compute,
            stall_ms=total_stall,
            copy_ms=copy_busy,
            late_prefetches=late,
            prefetch_events=len(late_tasks),
            events=events,
            per_layer_stall=stalls,
            layer_starts=layer_starts,
            layer_ends=layer_ends,
        )


class AdaptiveBudgetController:
    """AIMD 运行时预取预算控制器。

    观察上一 decode step 的「预取迟到率」与关键路径 stall 变化：
    网络/带宽宽裕时加性放大预算，检测到预取开始挤压关键路径时乘性收缩。
    这把固定启发式变成真正的自适应运行时系统。
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.budget = cfg.prefetch_window_ms * cfg.bw_gbs * 1e9 / 1e3 * cfg.aimd_init_scale
        self.history = []
        self.stall_ema = None
        self.cooldown = 0

    def observe(self, timeline: TimelineResult):
        cfg = self.cfg
        s = timeline.stall_ms
        self.stall_ema = s if self.stall_ema is None else 0.8 * self.stall_ema + 0.2 * s
        # 只对「明显」的恶化收缩：单步微抖动不该触发乘性减，否则会在
        # 带宽宽裕时把预算无谓地压死（典型 AIMD 抖动）。
        pressure = timeline.late_ratio > cfg.aimd_late_target
        stall_rising = (self.cooldown == 0 and self.stall_ema is not None
                        and s > self.stall_ema * 1.15)
        if pressure or stall_rising:
            self.budget *= cfg.aimd_mul
            self.cooldown = 3
        else:
            self.budget += cfg.aimd_add_bytes
            self.cooldown = max(0, self.cooldown - 1)
        cap = cfg.prefetch_window_ms * cfg.bw_gbs * 1e9 / 1e3 * 1.2
        self.budget = float(np.clip(self.budget, 0.0, cap))
        self.history.append(self.budget)
        return self.budget

    @property
    def bytes(self):
        return self.budget


def demands_from_result(cfg, sync_per_layer, prefetch_per_layer,
                        compute_ms=None, batch=1):
    """把 replay 统计出的逐层字节数转成时间线输入。"""
    c_ms = cfg.compute_ms_layer(batch) if compute_ms is None else compute_ms
    n = len(sync_per_layer)
    return [LayerDemand(int(sync_per_layer[i]), int(prefetch_per_layer[i]),
                        c_ms, f"L{i}") for i in range(n)]
