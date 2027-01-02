"""生产可观测性：Prometheus exposition 渲染 + 结构化 JSON 访问日志。

只依赖标准库，供单进程 ``server`` 与 ``workers`` 池共用同一套口径。

设计约束：
- 纯函数 ``render_prometheus`` 便于脱离服务单测；
- 访问日志**不记录 prompt / 生成文本 / 鉴权头**，只记录脱敏元数据，
  避免把用户内容写进日志系统；
- 所有指标都是 gauge/counter/summary 的标准 exposition 文本，可直接
  被 Prometheus / OpenTelemetry Collector 抓取。
"""
from __future__ import annotations

import json
import sys
import time

PROM_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

_COUNTERS = ("requests_total", "errors_total", "tokens_total",
             "cancelled_total", "worker_restarts_total",
             "worker_restart_failures_total",
             "rate_limit_evictions_total",
             "rate_limit_over_capacity_total",
             "aggregation_unavailable_total")
_GAUGES = ("up", "ready", "draining", "requests_in_flight",
           "requests_in_flight_peak", "uptime_seconds",
           "workers_total", "workers_alive", "workers_responsive",
           "scheduler_tasks_waiting", "sid_bindings",
           "rate_limit_limit", "rate_limit_window_s",
           "rate_limit_tracked_keys", "rate_limit_max_keys")
# /v1/metrics 里嵌套的 rate_limit 字典 -> Prometheus 扁平指标的映射
_RATE_LIMIT_FIELDS = {
    "limit": "rate_limit_limit",
    "window_s": "rate_limit_window_s",
    "tracked_keys": "rate_limit_tracked_keys",
    "max_keys": "rate_limit_max_keys",
    "evictions": "rate_limit_evictions_total",
    "over_capacity": "rate_limit_over_capacity_total",
}
_HELP = {
    "up": "服务进程是否存活 (1)",
    "ready": "服务是否可承接流量 (1/0)",
    "requests_total": "累计 HTTP 请求数",
    "errors_total": "累计 4xx/5xx 响应数",
    "cancelled_total": "客户端断连后主动取消的生成数",
    "worker_restarts_total": "池 supervisor 自动拉起的 worker 次数",
    "worker_restart_failures_total": "池 supervisor 重建 worker 失败次数",
    "rate_limit_evictions_total": "限流器按空闲回收的客户端键数",
    "rate_limit_over_capacity_total": "限流键达上限且无空闲项而拒绝的新键数",
    "aggregation_unavailable_total": "池聚合接口查询 worker 失败的次数",
    "rate_limit_limit": "每客户端每窗口允许的请求数（0 为不限流）",
    "rate_limit_window_s": "限流滑动窗口秒数",
    "rate_limit_tracked_keys": "限流器当前跟踪的客户端键数",
    "rate_limit_max_keys": "限流器跟踪键数的防御上限",
    "sid_bindings": "池 master 当前粘性会话绑定数",
    "draining": "是否处于 SIGTERM 排空期 (1/0)",
    "tokens_total": "累计生成的 token 数（含流式）",
    "requests_in_flight": "当前在途请求数",
    "requests_in_flight_peak": "在途请求数历史峰值",
    "uptime_seconds": "进程运行秒数",
    "workers_total": "worker 总数（单进程为 1）",
    "workers_alive": "存活 worker 数（单进程为 1）",
    "workers_responsive": "最近一次短超时探活有响应的 worker 数",
    "scheduler_tasks_waiting": "调度器等待中的任务数",
    "request_latency_ms": "成功完成且未被取消的生成请求端到端延迟（毫秒）分位",
}


def _num(name, v):
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def render_prometheus(s: dict) -> str:
    """把指标快照渲染成 Prometheus 0.0.4 文本格式。

    ``s`` 至少含 ``requests_total`` / ``errors_total`` / ``tokens_total`` /
    ``uptime_seconds``；``latency_ms`` 是 ``{"count","p50","p95","p99",
    "max","sum_ms"}`` 形式，可选。``rate_limit`` 嵌套字典会被展开成
    扁平的 gauge/counter，否则 /v1/metrics 里看得到的容量告警信号在
    Prometheus 抓取端完全不可见。
    """
    lines = []
    s = dict(s)
    rl = s.pop("rate_limit", None)
    if isinstance(rl, dict):
        for src, dst in _RATE_LIMIT_FIELDS.items():
            if src in rl:
                s[dst] = rl[src]

    def emit(name, typ, value):
        v = _num(name, value)
        if v is None:
            return
        lines.append(f"# HELP activamoe_{name} {_HELP.get(name, name)}")
        lines.append(f"# TYPE activamoe_{name} {typ}")
        lines.append(f"activamoe_{name} {v}")

    emit("up", "gauge", 1)
    for name in _GAUGES[1:]:
        if name in s:
            emit(name, "gauge", s[name])
    for name in _COUNTERS:
        if name in s:
            emit(name, "counter", s[name])
    # summary：用已算好的分位，避免为了直方图桶再改采集链路
    lat = s.get("latency_ms") or {}
    lines.append("# HELP activamoe_request_latency_ms "
                 + _HELP["request_latency_ms"])
    lines.append("# TYPE activamoe_request_latency_ms summary")
    for q, key in ((0.5, "p50"), (0.95, "p95"), (0.99, "p99")):
        if lat.get(key) is not None:
            lines.append(
                f'activamoe_request_latency_ms{{quantile="{q}"}} '
                f'{_num(key, lat[key])}')
    lines.append("activamoe_request_latency_ms_sum "
                 + _num("sum", lat.get("sum_ms") or 0))
    lines.append("activamoe_request_latency_ms_count "
                 + _num("count", lat.get("count") or 0))
    return "\n".join(lines) + "\n"


REQUEST_ID_HEADER = "X-Request-Id"


def normalize_request_id(raw):
    """接收网关/客户端透传的 request id，防止日志注入与超长字段。

    只保留可见 ASCII 的保守字符集，长度上限 128；无效则调用方生成。
    """
    if not raw or not isinstance(raw, str):
        return None
    v = raw.strip()
    if not v or len(v) > 128:
        return None
    if any(ord(c) < 0x21 or ord(c) > 0x7e for c in v):
        return None
    return v


def retry_after_seconds(dq, now, window=60.0):
    """滑动窗口限流的 Retry-After：最老请求过期还剩几秒（至少 1）。"""
    if not dq:
        return 1
    return max(1, int((dq[0] + window - now) + 0.999))


class JsonAccessLogger:
    """每行一个 JSON 对象的访问日志；关闭时完全无开销、无输出。"""

    def __init__(self, enabled: bool = False):
        self.enabled = bool(enabled)

    def log(self, *, method, path, status, duration_ms, request_id=None,
            tokens=0, worker=None, error=None, cancelled=False,
            client_ip=None):
        if not self.enabled:
            return
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            "level": "error" if status >= 500 else (
                "warn" if status >= 400 else "info"),
            "event": "http_request",
            "method": method or "-",
            "path": path,
            "status": int(status),
            "duration_ms": round(float(duration_ms), 3),
        }
        if request_id:
            rec["request_id"] = str(request_id)
        if client_ip:
            # 仅 IP 字面量（由 client_ip() 规范化），不写 XFF 原文，
            # 避免把伪造头里的任意文本灌进结构化日志
            rec["client_ip"] = str(client_ip)[:64]
        if tokens:
            rec["tokens"] = int(tokens)
        if worker is not None:
            rec["worker"] = int(worker)
        if error:
            rec["error"] = str(error)[:200]
        if cancelled:
            rec["cancelled"] = True
        # prompt / 文本 / Authorization 一律不入日志
        try:
            print(json.dumps(rec, ensure_ascii=False, sort_keys=True),
                  file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass
