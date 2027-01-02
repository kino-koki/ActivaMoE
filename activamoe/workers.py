"""多进程 worker 池：绕开 GIL 的 CPU 并发方案。

上一轮实测发现：单进程里加并发**不带来吞吐扩展**（GIL + BLAS 线程
争抢，并发 2/4/8/16 相对串行只有 0.67~0.87×）。这一轮用真正的
多进程解决：

- master 监听对外端口，自己不做前向，只做**路由 + 转发**。
- N 个 worker 各自是完整的 `ActivaMoE` 实例，绑定 127.0.0.1 的
  独立本地端口；启动前把 `OPENBLAS_NUM_THREADS` 等设为 1，
  每个进程独占一份算力，不互相抢 BLAS 线程池。
- 无状态请求**轮询**分发；有状态会话按 `sid_owner` **粘性路由**
  （KV 在 worker 进程内，不能随机分发，否则第二轮会 404）。
- master 自带鉴权 / 限流 / 并发上限 / 延迟指标，worker 不暴露公网。
- SSE 流式按行透传，不缓冲。

启动：
    activamoe serve --model ./served_model --workers 2 --port 8080

或 Python：
    from activamoe.workers import serve_pool
    serve_pool(model_dir="...", workers=2, port=8080)
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .observability import (PROM_CONTENT_TYPE, REQUEST_ID_HEADER,
                            JsonAccessLogger, normalize_request_id,
                            render_prometheus)
from .client_ip import XFF_HEADER, client_ip as resolve_client_ip
from .http_body import (BodyError, UnsupportedMediaType,
                        check_body_limits, check_framing,
                        read_body_bytes)
from .ratelimit import SlidingWindowLimiter, check_error_path
from .server import (DEFAULT_CONNECTION_TIMEOUT, GENERATE_PATHS,
                     HEALTH_PATHS, INTERNAL_PROBE_HEADER,
                     INTERNAL_TOKEN_ENV, _auth_ok, peer_fin,
                     _bool_field, _percentile)
from .version import VERSION, LICENSE_ID


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


class _Worker:
    def __init__(self, idx, model_dir, backend, budget, env_base,
                 weight_mode="auto", gemm_backend="fp32",
                 cache_policy="lru", dynamic_batch=True,
                 batch_window_ms=4.0, batch_max=32,
                 scheduler="dynamic",
                 join_window_ms=2.0,
                 session_ttl=600.0, session_limit=64):
        self.idx = idx
        self.port = _free_port()
        self.model_dir = model_dir
        env = dict(env_base)
        # 必须在 import numpy 之前生效；子进程全新解释器，天然满足
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                  "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                  "NUMEXPR_NUM_THREADS"):
            env[k] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [sys.executable, "-m", "activamoe.cli", "serve",
               "--model", model_dir, "--host", "127.0.0.1",
               "--port", str(self.port), "--backend", backend,
               "--budget", str(budget), "--quiet",
               "--weight-mode", weight_mode,
               "--gemm-backend", gemm_backend,
               "--cache-policy", cache_policy]
        if not dynamic_batch:
            cmd += ["--no-dynamic-batch"]
        cmd += ["--batch-window-ms", str(batch_window_ms),
                "--batch-max", str(batch_max),
                "--scheduler", scheduler,
                "--join-window-ms", str(join_window_ms),
                "--session-ttl", str(session_ttl),
                "--session-limit", str(session_limit)]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, text=True)

    def wait_ready(self, timeout=30):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"worker {self.idx} 提前退出 "
                    f"rc={self.proc.returncode}: "
                    f"{self.proc.communicate()[0][-400:]}")
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port,
                                               timeout=1)
                c.request("GET", "/v1/health")
                if c.getresponse().status == 200:
                    c.close(); return True
                c.close()
            except OSError:
                pass
            time.sleep(.1)
        raise RuntimeError(f"worker {self.idx} 在 {timeout}s 内未就绪")

    def alive(self):
        return self.proc.poll() is None

    def stop(self, timeout=10):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill(); self.proc.communicate()
        return self.proc.returncode


class _PoolState:
    # 防御性上限；正常活会话数受 worker 侧 session_limit 约束，远小于它
    MAX_BINDINGS = 8192

    def __init__(self, workers, api_key, rate_limit, max_concurrency,
                 session_ttl=600.0, session_limit=64,
                 log_json=False, shutdown_timeout=30.0,
                 spawn_worker=None, supervisor_interval=0.5,
                 trust_proxy=False, trusted_hops=1,
                 internal_token="",
                 connection_timeout=DEFAULT_CONNECTION_TIMEOUT):
        self.workers = workers
        self.internal_token = internal_token
        self.connection_timeout = float(connection_timeout)
        self.trust_proxy = bool(trust_proxy)
        self.trusted_hops = int(trusted_hops)
        # idx -> 可重新构造该 worker 的零参工厂（保存全部启动参数）
        self.spawn_worker = spawn_worker
        self.supervisor_interval = float(supervisor_interval)
        self._supervisor_stop = threading.Event()
        self._supervisor = None
        self.n_restarts = 0
        self.n_restart_failures = 0
        # 聚合接口（/v1/sessions、/v1/metrics 的 per_worker）查询
        # worker 失败次数：worker 全卡死时不能把「查不到」伪装成
        # 「空列表 200」，Prometheus 也需要能对这类降级告警。
        self.n_aggregation_unavailable = 0
        # idx -> 最近一次短超时探活是否有响应；probe_ms 记该轮耗时。
        # 「进程活着」不等于「能接流量」：SIGSTOP / 线程池卡死 / 死锁时
        # poll() 仍是 None，但 HTTP 无响应，此时必须摘流量。
        self.probe_lock = threading.Lock()
        self.responsive = {}
        self.probe_ms = {}
        self.probe_timeout = 0.4
        self.api_key = api_key
        self.rate_limit = int(rate_limit)
        self.max_concurrency = int(max_concurrency)
        self.session_ttl = float(session_ttl)
        self.session_limit = int(session_limit)
        # master 的 seen 与 worker 的 last_used 几乎同时刷新，留 1s 余量
        # 避免临界点误删仍存活的绑定
        self.bind_ttl = self.session_ttl + 1.0
        self.sem = (threading.BoundedSemaphore(max_concurrency)
                    if max_concurrency > 0 else None)
        # 与单进程共用同一个 LRU 滑动窗口限流器（自带锁与空闲回收）
        self.limiter = SlidingWindowLimiter(rate_limit)
        self.rr_lock = threading.Lock()
        self.rr = 0
        # session_id -> worker idx（LRU 顺序）；sid_seen 记最后访问时间
        self.sid_owner = OrderedDict()
        self.sid_seen = {}
        self.owner_lock = threading.Lock()
        self.metrics_lock = threading.Lock()
        self.counter_lock = threading.Lock()
        self.latencies = deque(maxlen=4000)
        self.total_tokens = 0
        # 与单进程同口径：窗口内样本和，保证 summary _sum/_count 一致
        self.latency_window_sum_ms = 0.0
        self.in_flight = 0
        self.in_flight_peak = 0
        self.draining = False
        self.shutdown_timeout = float(shutdown_timeout)
        self.access_log = JsonAccessLogger(log_json)
        # 与单进程服务保持同一口径：requests=总 HTTP 请求数，
        # errors=所有 4xx/5xx（含鉴权/未知路径/限流），error_rate 才在 0..1
        self.n_requests = 0
        self.n_errors = 0
        self.n_cancelled = 0
        self.started = time.time()

    def begin_request(self):
        """原子累计请求数 + 在途容量信号，返回兜底 request id。"""
        with self.counter_lock:
            self.n_requests += 1
            self.in_flight += 1
            self.in_flight_peak = max(self.in_flight_peak,
                                      self.in_flight)
            return f"pool-{self.n_requests}"

    note_request = begin_request

    def note_tokens(self, tokens):
        """独立累加已发出的 token：取消请求也要如实计入 total_tokens。"""
        if tokens:
            with self.metrics_lock:
                self.total_tokens += tokens

    def record_latency(self, wall_ms, tokens=0):
        with self.metrics_lock:
            if len(self.latencies) == self.latencies.maxlen:
                self.latency_window_sum_ms -= self.latencies[0]
            self.latencies.append(wall_ms)
            self.latency_window_sum_ms += wall_ms
            self.total_tokens += tokens

    def end_request(self):
        with self.counter_lock:
            self.in_flight = max(0, self.in_flight - 1)

    def workers_alive(self):
        return sum(1 for w in self.workers if w.alive())

    def drain(self, timeout=None):
        """SIGTERM 排空：停止接新请求，等在途完成，再停 worker 子进程。"""
        self.draining = True
        limit = self.shutdown_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + max(0.0, limit)
        while time.monotonic() < deadline:
            with self.counter_lock:
                left = self.in_flight
            if left <= 0:
                break
            time.sleep(0.05)

    def ready(self):
        """至少有一个 worker 存活才承接流量。

        以前 /v1/health 的 status 硬编码 "ok"：实测把两个 worker 都
        kill -9 后 health 仍 200，而 generate 全部 502；再后来改成看
        workers_alive，但对 SIGSTOP / 线程池打满 / 死锁仍无效——进程
        poll() 是 None 却完全不响应，/ready 依旧 200 而 /v1/health
        串行等 90s。现在用后台并发短超时探活的 responsive 判据。
        """
        return (not self.draining and len(self.workers) > 0
                and self.responsive_count() > 0)

    def metrics_snapshot(self):
        """供 /metrics（Prometheus）与 /v1/metrics（JSON）共用的口径。"""
        reqs, errors = self.counters()
        with self.counter_lock:
            inflight, peak = self.in_flight, self.in_flight_peak
            cancelled = self.n_cancelled
            draining = self.draining
            restarts = self.n_restarts
            restart_failures = self.n_restart_failures
            agg_fail = self.n_aggregation_unavailable
        with self.metrics_lock:
            lat = list(self.latencies)
            total_tokens = self.total_tokens
            lat_sum = self.latency_window_sum_ms
        alive = self.workers_alive()
        with self.owner_lock:
            self._prune_bindings_locked()
            bindings = len(self.sid_owner)
        return {
            "sid_bindings": bindings,
            "ready": int(self.ready()),
            "draining": int(draining),
            "cancelled_total": cancelled,
            "worker_restarts_total": restarts,
            "worker_restart_failures_total": restart_failures,
            "aggregation_unavailable_total": agg_fail,
            "requests_total": reqs,
            "errors_total": errors,
            "tokens_total": total_tokens,
            "uptime_seconds": round(time.time() - self.started, 3),
            "requests_in_flight": inflight,
            "requests_in_flight_peak": peak,
            "workers_total": len(self.workers),
            "workers_alive": alive,
            "workers_responsive": self.responsive_count(),
            # master 自身不做攒批（调度器在 worker 进程内），master
            # 视角恒为 0；保留这个键让两种部署形态的指标形状一致，
            # 同一条 Prometheus 告警规则可以复用。
            "scheduler_tasks_waiting": 0,
            "rate_limit": self.limiter.stats(),
            "latency_ms": {
                "count": len(lat),
                "p50": _percentile(lat, .50),
                "p95": _percentile(lat, .95),
                "p99": _percentile(lat, .99),
                "max": round(max(lat), 2) if lat else None,
                "sum_ms": round(lat_sum, 3),
            },
        }

    def _unbind_worker(self, idx):
        """worker 换过进程后，旧 KV 已不存在：解绑指向它的粘性会话。

        否则后续请求仍被路由到新进程，worker 返回 404，客户端只能删会话
        重来。解绑后这些 sid 会重新分配到存活 worker（会话内容确实丢了，
        但 404 会变成明确的「会话不存在」，且新会话可正常建立）。
        """
        with self.owner_lock:
            dead = [sid for sid, w in self.sid_owner.items()
                    if w == idx]
            for sid in dead:
                self.sid_owner.pop(sid, None)
                self.sid_seen.pop(sid, None)
            return len(dead)

    def ping_worker(self, idx, timeout=None):
        """短超时探活单个 worker，把结果写入 state 并返回 (ok, ms)。"""
        t0 = time.perf_counter()
        ok = False
        try:
            with self.rr_lock:
                w = self.workers[idx]
                port = w.port
            c = http.client.HTTPConnection(
                "127.0.0.1", port,
                timeout=self.probe_timeout if timeout is None else timeout)
            try:
                c.request("GET", "/v1/health", headers={
                    INTERNAL_PROBE_HEADER: self.internal_token})
                r = c.getresponse()
                r.read()
                ok = r.status == 200
            finally:
                # worker 卡死/超时时 r.read() 抛异常，旧实现把连接
                # 留给 GC；supervisor 每 0.5s × N 并发探测，长期运行
                # 会持续漏 fd（实测一堆 unclosed socket 警告）。
                try: c.close()
                except Exception: pass
        except Exception:
            ok = False
        ms = (time.perf_counter() - t0) * 1000
        with self.probe_lock:
            self.responsive[idx] = ok
            self.probe_ms[idx] = round(ms, 2)
        return ok, ms

    def responsive_count(self):
        with self.probe_lock:
            flags = dict(self.responsive)
        with self.rr_lock:
            alive_idx = {i for i, w in enumerate(self.workers)
                         if w.alive()}
        # 尚未探测过的 worker（启动瞬间）按 alive 计，避免冷启动误摘流量
        return sum(1 for i in alive_idx if flags.get(i, True))

    def probe_all(self):
        """并发探测全部 worker：N 个卡死 worker 不会串行累加超时。"""
        with self.rr_lock:
            idxs = list(range(len(self.workers)))
        if not idxs:
            return
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=len(idxs)) as ex:
            list(ex.map(self.ping_worker, idxs))

    def _supervise(self):
        # 首次进入前先不探活，避免与 serve_pool 的 wait_ready 竞争
        while not self._supervisor_stop.wait(self.supervisor_interval):
            if self.draining:
                continue
            # 探测始终运行（即使关闭了自动重启）：/ready 必须知道
            # worker 是「活着」还是「真的能响应」，而不只是 poll()。
            self.probe_all()
            if self.spawn_worker is None:
                continue
            with self.rr_lock:
                snapshot = list(enumerate(self.workers))
            for idx, w in snapshot:
                if self._supervisor_stop.is_set() or self.draining:
                    break
                if w.alive():
                    continue
                try:
                    w.stop(timeout=2)          # 回收僵尸进程与管道
                except Exception:
                    pass
                fresh = None
                try:
                    fresh = self.spawn_worker[idx]()
                    fresh.wait_ready(timeout=15)
                except Exception as e:
                    with self.counter_lock:
                        self.n_restart_failures += 1
                    if getattr(self, "verbose", False):
                        print(f"[activamoe] worker {idx} 重启失败: {e!r}",
                              file=sys.stderr, flush=True)
                    if fresh is not None:
                        try: fresh.stop(timeout=2)
                        except Exception: pass
                    continue
                with self.rr_lock:
                    # 停机已开始就不要再把新进程塞回去
                    if self._supervisor_stop.is_set() or self.draining:
                        fresh.stop(timeout=2)
                        break
                    self.workers[idx] = fresh
                self._unbind_worker(idx)
                with self.counter_lock:
                    self.n_restarts += 1
                if getattr(self, "verbose", False):
                    print(f"[activamoe] worker {idx} 已自动重启",
                          file=sys.stderr, flush=True)

    def start_supervisor(self):
        if self._supervisor is not None:
            return
        # 服务开始接流量前先填好 responsive 标志，避免首个请求落到
        # 「尚未探测」的宽容窗口里。
        self.probe_all()
        self._supervisor = threading.Thread(
            target=self._supervise, name="activamoe-supervisor",
            daemon=True)
        self._supervisor.start()

    def stop_supervisor(self):
        self._supervisor_stop.set()
        t = self._supervisor
        if t is not None and t is not threading.current_thread():
            t.join(timeout=3)

    def note_aggregation_unavailable(self, n=1):
        with self.counter_lock:
            self.n_aggregation_unavailable += n

    def note_cancelled(self):
        with self.counter_lock:
            self.n_cancelled += 1

    def note_error(self):
        with self.counter_lock:
            self.n_errors += 1

    def counters(self):
        with self.counter_lock:
            return self.n_requests, self.n_errors

    def pick(self):
        # 轮询也要看探活结果：把请求发给 SIGSTOP / 死锁中的 worker 会
        # 让客户端挂到 90s 超时，哪怕池里还有健康的 worker 闲置。
        with self.probe_lock:
            flags = dict(self.responsive)
        with self.rr_lock:
            n = len(self.workers)
            order = [(self.rr + j) % n for j in range(n)]
            alive = [i for i in order if self.workers[i].alive()]
            if not alive:
                raise RuntimeError("所有 worker 都已退出")
            healthy = [i for i in alive if flags.get(i, True)]
            chosen = healthy[0] if healthy else alive[0]
            self.rr = (chosen + 1) % n
            return chosen

    def _prune_bindings_locked(self, now=None):
        """调用方必须持有 ``owner_lock``：回收超时未访问的粘性绑定。

        worker 侧的会话会随 TTL/LRU 消失，master 以前从不清理，导致
        sid_bindings 单调增长；超过 8192 时还会一刀切删掉前 4096 个
        （FIFO，可能包含刚活跃的热会话），后续请求被轮询到错误 worker
        而 404。这里按最后访问时间回收，绝不误删仍存活的绑定。
        """
        now = time.time() if now is None else now
        # LRU 顺序与 sid_seen 一致，从最旧端清到第一个未过期即可
        while self.sid_owner:
            sid = next(iter(self.sid_owner))
            if now - self.sid_seen.get(sid, 0.0) <= self.bind_ttl:
                break
            self.sid_owner.pop(sid, None)
            self.sid_seen.pop(sid, None)

    def owner(self, sid):
        with self.owner_lock:
            self._prune_bindings_locked()
            if sid not in self.sid_owner:
                return None
            self.sid_owner.move_to_end(sid)
            self.sid_seen[sid] = time.time()
            return self.sid_owner[sid]

    def bind(self, sid, idx):
        with self.owner_lock:
            self._prune_bindings_locked()
            self.sid_owner[sid] = idx
            self.sid_owner.move_to_end(sid)
            self.sid_seen[sid] = time.time()
            # 只回收过期项，不为凑上限牺牲正确性；活绑定数受 worker 侧
            # session_limit 约束，正常情况下远低于 MAX_BINDINGS。

    def unbind(self, sid):
        with self.owner_lock:
            self.sid_owner.pop(sid, None)
            self.sid_seen.pop(sid, None)

    def gate(self, path, ip, rate_checked=False):
        # 鉴权在 handler 里做（需要读 Authorization header）；
        # 这里只管限流与排空，不能因为开了 api_key 就把限流整段跳过。
        # 排空期探活/抓取仍可访问（/ready 报 503），新业务请求快速失败。
        if self.draining and path not in HEALTH_PATHS:
            return (503, "服务正在排空，请稍后重试")
        if path not in HEALTH_PATHS and not rate_checked:
            ok, retry_after = self.limiter.check(ip)
            if not ok:
                return (429, "速率超限（每 IP 每分钟）",
                        str(retry_after))
        return None

    def metrics(self):
        reqs, errors = self.counters()
        with self.owner_lock:
            self._prune_bindings_locked()
            bindings = len(self.sid_owner)
        with self.counter_lock:
            inflight, peak = self.in_flight, self.in_flight_peak
            cancelled = self.n_cancelled
            restarts = self.n_restarts
            restart_failures = self.n_restart_failures
            agg_fail = self.n_aggregation_unavailable
        with self.metrics_lock:
            lat = list(self.latencies)
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "requests": reqs, "errors": errors,
                "error_rate": round(errors / max(reqs, 1), 4),
                "total_tokens": self.total_tokens,
                "latency_ms": {"count": len(lat),
                               "p50": _percentile(lat, .5),
                               "p95": _percentile(lat, .95),
                               "p99": _percentile(lat, .99),
                               "max": round(max(lat), 2) if lat else None},
                "workers": len(self.workers),
                "workers_total": len(self.workers),
                "sid_bindings": bindings,
                "workers_alive": self.workers_alive(),
                "workers_responsive": self.responsive_count(),
                "rate_limit": self.limiter.stats(),
                "cancelled": cancelled,
                "worker_restarts": restarts,
                "worker_restart_failures": restart_failures,
                "aggregation_unavailable": agg_fail,
                "ready": self.ready(),
                "draining": self.draining,
                "in_flight": inflight,
                "in_flight_peak": peak,
            }


class _ProxyHandler(BaseHTTPRequestHandler):
    @property
    def timeout(self):
        """与单进程同口径：每条 TCP 连接设读/写空闲超时。"""
        return getattr(self.server.state, "connection_timeout",
                       DEFAULT_CONNECTION_TIMEOUT)

    server_version = "ActivaMoEPool/0.3"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    # ---------------- 请求生命周期 / 生产可观测性 ----------------
    def end_headers(self):
        # handle_expect_100() 也走 end_headers()，但 100 Continue 只是
        # 中间响应，不代表最终响应头已提交。上一轮把这里一律置 True
        # 后实测：Expect: 100-continue + worker 不可用，客户端只收到
        # 100 Continue 再接一段裸 `data: {"error":...}`，没有最终
        # HTTP 状态行（urllib 直接 BadStatusLine）。102/103 同理。
        buf = getattr(self, "_headers_buffer", None) or []
        first = buf[0].split(b"\r\n", 1)[0] if buf else b""
        interim = (first.startswith(b"HTTP/")
                   and any(b" %d " % c in first
                           for c in (100, 102, 103)))
        super().end_headers()
        if not interim:
            self._response_committed = True

    def _begin(self):
        st = self.server.state
        self._t0 = time.perf_counter()
        self._begun = True
        self._status = None
        self._tokens = 0
        self._method = "-"
        self._log_path = "/"
        self._extra_headers = {}
        # Expect: 100-continue 已在 handle_expect_100 里消耗过限流额度
        self._expect_rate_checked = False
        self._cancelled = False
        self._log_error = None
        # end_headers() 一旦 flush，响应头就不可撤回；外层 502 处理
        # 必须靠它判断能否再写一条 HTTP 状态行。
        self._response_committed = False
        self._declared_body = False
        self._body_consumed = True
        self._rid = None
        self._fallback_rid = None
        # 空闲 keep-alive 连接不占 in_flight（见单进程同口径说明）
        self._active = False

    def _start_request(self):
        if getattr(self, "_active", False):
            return
        self._active = True
        self._t0 = time.perf_counter()
        self._fallback_rid = self.server.state.begin_request()
        self._rid = self._fallback_rid

    def handle_expect_100(self):
        """与单进程同口径：会被拒绝的请求不先发 100 Continue。"""
        self._start_request()
        if getattr(self, "headers", None) is not None:
            self._late_init()
        r = self._expect_reject_reason()
        if r is not None:
            self.close_connection = True
            self._rid = getattr(self, "_fallback_rid", None)
            st = self.server.state
            g = check_error_path(
                st.limiter, getattr(self, "headers", None),
                self.client_address[0], st.trust_proxy,
                st.trusted_hops, st.draining)
            if g:
                if g[2]:
                    self._extra_headers["Retry-After"] = g[2]
                self._err(g[1], g[0])
            else:
                self._err(r[1], r[0])
            return False
        st = self.server.state
        g = check_error_path(
            st.limiter, getattr(self, "headers", None),
            self.client_address[0], st.trust_proxy, st.trusted_hops,
            False)
        if g:
            self.close_connection = True
            if g[2]:
                self._extra_headers["Retry-After"] = g[2]
            self._err(g[1], g[0])
            return False
        self._expect_rate_checked = True
        self.send_response_only(100)
        rid = getattr(self, "_rid", None)
        if rid:
            self.send_header(REQUEST_ID_HEADER, rid)
        self.end_headers()
        return True

    def _expect_reject_reason(self):
        st = self.server.state
        try:
            n = check_framing(self.headers,
                              getattr(self, "request_version", None))
        except BodyError as e:
            return (400, str(e))
        path = getattr(self, "path", "/").split("?", 1)[0].rstrip("/") or "/"
        if st.draining and path not in HEALTH_PATHS:
            return (503, "服务正在排空，请稍后重试")
        if st.api_key and path not in HEALTH_PATHS and not _auth_ok(
                self.headers.get("Authorization", ""), st.api_key):
            return (401, "需要 Authorization: Bearer <api-key>")
        try:
            check_body_limits(self.headers, n)
        except UnsupportedMediaType as e:
            return (415, str(e))
        except BodyError as e:
            return (400, str(e))
        return None

    def _early_error(self, msg, code):
        """parse_request 早退分支的错误响应，补上标准库路径的限流兜底。

        标准库在 parse_request 返回 False 后直接 return，不会再调
        send_error；因此 505（HTTP/0.9）、framing 400 这两个 _err
        早退点必须自己过一遍 check_error_path，否则同样可无限绕过限流。
        """
        st = self.server.state
        g = check_error_path(
            st.limiter, getattr(self, "headers", None),
            self.client_address[0], st.trust_proxy, st.trusted_hops,
            st.draining)
        if g:
            if g[2]:
                self._extra_headers["Retry-After"] = g[2]
            self._err(g[1], g[0])
        else:
            self._err(msg, code)

    def parse_request(self):
        ok = super().parse_request()
        if getattr(self, "raw_requestline", b""):
            self._start_request()
            if ok:
                self._late_init()
                # 与单进程同口径：两词请求行被标准库当 HTTP/0.9，
                # send_response_only() 不发状态行，/live 会回裸 JSON。
                if self.request_version == "HTTP/0.9":
                    self.request_version = self.protocol_version
                    self.close_connection = True
                    self._early_error(
                        "不支持 HTTP/0.9，需要 HTTP/1.1 请求行", 505)
                    return False
                try:
                    check_framing(self.headers,
                                  getattr(self, "request_version", None))
                except BodyError as e:
                    self.close_connection = True
                    # 上游 X-Request-Id 可能是重复头里的第一个值；
                    # 拒绝歧义头时不应把有争议的值回显给客户端。
                    self._rid = getattr(self, "_fallback_rid", None)
                    self._early_error(e, 400)
                    return False
        return ok

    def _late_init(self):
        self._method = getattr(self, "command", None) or "-"
        self._log_path = (getattr(self, "path", "/").split("?", 1)[0]
                          .rstrip("/") or "/")
        headers = getattr(self, "headers", None)
        try:
            declared = int((headers.get("Content-Length", "0") or 0)
                           if headers is not None else 0)
        except (TypeError, ValueError):
            declared = 0
        # Transfer-Encoding (chunked 等) 同样意味着 rfile 里还有未读
        # 字节；标准库不解析它，必须标成未消费以便响应后断连，
        # 否则 chunk 会被 keep-alive 循环当成下一条请求行。
        te = ((headers.get("Transfer-Encoding") or "").strip().lower()
              if headers is not None else "")
        undrained = declared > 0 or (te != "" and te != "identity")
        self._declared_body = undrained
        self._body_consumed = not undrained
        upstream = (normalize_request_id(headers.get(REQUEST_ID_HEADER))
                    if headers is not None else None)
        if upstream:
            self._rid = upstream
        elif self._log_path == "/v1/chat/completions":
            self._rid = "chatcmpl-" + self._fallback_rid.split("-", 1)[-1]

    def handle_one_request(self):
        """与单进程同口径：keep-alive 上按请求配对 _begin/_finish_one。"""
        self._begin()
        try:
            super().handle_one_request()
        except socket.timeout:
            # 空闲连接到期：不是 HTTP 请求，不计数、不打 traceback
            self.close_connection = True
        finally:
            self._finish_one()

    def _finish_one(self):
        if not getattr(self, "_active", False):
            return
        self._active = False
        self._begun = False
        st = self.server.state
        dur = (time.perf_counter() - self._t0) * 1000
        tokens = getattr(self, "_tokens", 0)
        if getattr(self, "_declared_body", False) and not getattr(
                self, "_body_consumed", True):
            # 与单进程同护栏：提前返回时未读 body 不能留给下一次解析
            self.close_connection = True
        st.end_request()
        # 与单进程同口径：延迟分位只统计生成类请求。K8s 探活、
        # Prometheus 抓取、管理端点若混进来，p50/p95 会变成亚毫秒
        # 噪声，业务延迟完全看不出来（requests 仍按总 HTTP 请求数）。
        # getattr 的默认参数会被立即求值：`self.path` / `self.command`
        # 只在标准库 parse_request 成功解析请求行之后才存在。畸形请求行
        # （如 GARBAGE 请求行）在设置这两个属性之前就 send_error(400)
        # 并 return False，于是这里抛 AttributeError 冒到 socketserver：
        # 实测该请求既不写结构化访问日志，又打一屏 traceback，而
        # requests/errors 已经计入——刚刚补上的「标准库错误路径限流兜底」
        # 在日志侧是破的。改用安全的惰性取值，缺失时回退到
        # _begin() 预置的 "/" 与 "-"。
        path = (getattr(self, "_log_path", None)
                or getattr(self, "path", None) or "/")
        # 与单进程同口径：取消请求的耗时不是服务端生成能力，
        # 不得污染延迟分位；token 与 requests 分母仍照常入账。
        st.note_tokens(tokens)
        # 延迟分位只统计「成功完成的生成请求」：HTTP 状态 2xx、未被
        # 取消、且没有 SSE 200 里夹带的 error 事件。否则 /v1/generate
        # 的 400 参数错误（实测 5 个 0.22ms 样本把 p50 从 null 拉到
        # 0.22）和流式生成失败（0.4ms）会把业务延迟稀释掉，与
        # 「401/404/429 不进分位」的既有口径自相矛盾。
        status = getattr(self, "_status", None)
        completed = (isinstance(status, int) and 200 <= status < 300
                     and not getattr(self, "_cancelled", False)
                     and not getattr(self, "_log_error", None))
        if path in GENERATE_PATHS and completed:
            st.record_latency(dur)
        st.access_log.log(
            method=(getattr(self, "_method", None)
                    or getattr(self, "command", None) or "-"),
            path=path,
            status=getattr(self, "_status", None) or 0,
            duration_ms=dur, tokens=tokens,
            request_id=getattr(self, "_rid", None),
            cancelled=bool(getattr(self, "_cancelled", False)),
            error=getattr(self, "_log_error", None),
            client_ip=resolve_client_ip(
                getattr(self, "headers", None),
                self.client_address[0],
                st.trust_proxy, st.trusted_hops))

    def log_request(self, code="-", size="-"):
        try:
            self._status = int(code)
        except (TypeError, ValueError):
            self._status = code
        if getattr(self.server, "verbose", False):
            super().log_request(code, size)

    def _peer_closed(self):
        """与单进程同口径：窥探客户端 FIN，及时取消上游 worker 生成。"""
        return peer_fin(self.connection)

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers",
                         f"Content-Type, Authorization, {REQUEST_ID_HEADER}")
        self.send_header("Access-Control-Allow-Methods",
                         "GET, POST, DELETE, OPTIONS, HEAD")
        rid = getattr(self, "_rid", None)
        if rid:
            self.send_header(REQUEST_ID_HEADER, rid)
        self.send_header("Access-Control-Max-Age", "600")
        for k, v in (getattr(self, "_extra_headers", None) or {}).items():
            self.send_header(k, v)

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        # HEAD 响应按 HTTP 语义不能有 body：客户端不读残留字节，
        # 会污染同一 keep-alive 连接上的下一次响应解析。
        if getattr(self, "command", None) == "HEAD":
            b = b""
        if getattr(self, "_declared_body", False) and not getattr(
                self, "_body_consumed", True):
            self.close_connection = True
        try:
            self.send_response(code)
            self.send_header("Content-Type",
                             "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self._cors(); self.end_headers(); self.wfile.write(b)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _err(self, msg, code=400):
        if code >= 400:
            self.server.state.note_error()
        out = {"error": {"message": str(msg), "code": code}}
        rid = getattr(self, "_rid", None)
        if rid:
            out["request_id"] = rid
        self._json(out, code)

    def send_error(self, code, message=None, explain=None):
        """未知方法/畸形请求行也走统一 JSON 错误契约并计入 metrics。"""
        # 与单进程同口径：解析失败时必须发状态行并断连，否则
        # HTTP/0.9 的 request_version 让响应变成裸 JSON，且残留
        # 未读头数据会被 keep-alive 循环解析成第二条畸形请求。
        self.request_version = self.protocol_version
        self.close_connection = True
        self._start_request()
        if message and getattr(self.server, "verbose", False):
            print(f"[activamoe] {code}: {message}", file=sys.stderr,
                  flush=True)
        st = self.server.state
        g = check_error_path(
            st.limiter, getattr(self, "headers", None),
            self.client_address[0], st.trust_proxy, st.trusted_hops,
            st.draining)
        if g:
            if g[2]:
                self._extra_headers["Retry-After"] = g[2]
            self._err(g[1], g[0])
            return
        self._err("不支持的 HTTP 方法或请求格式", code)

    def do_HEAD(self):
        """HEAD 探活：与 GET 相同的状态码，不带响应体。"""
        p = self.path.split("?")[0].rstrip("/") or "/"
        if self._gate_common(p):
            return
        code = 200 if p in HEALTH_PATHS else 405
        try:
            self.send_response(code)
            self._cors()
            if code == 405:
                self.send_header("Allow",
                                 "GET, POST, DELETE, OPTIONS, HEAD")
            self.send_header("Content-Length", "0")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True
        if code >= 400:
            self.server.state.note_error()

    def _gate_common(self, path, require_auth=True):
        """do_HEAD / do_OPTIONS 与 do_GET / do_POST 共用同一套准入。

        此前这两个方法完全不跑 gate：--rate-limit 2 下连发 3 个
        HEAD /v1/models 全是 405、没有 429；OPTIONS 同理；开启
        api_key 时也不校验；排空期仍照常响应 —— 限流/鉴权/排空
        可被 HEAD/OPTIONS 整体绕过。

        ``require_auth=False`` 仅供 CORS 预检：浏览器预检按规范
        不带 Authorization，要求鉴权会让跨域调用全部失败。

        返回 None 表示放行，否则已经写好错误响应并返回 True。
        """
        st = self.server.state
        g = st.gate(path, resolve_client_ip(
            self.headers, self.client_address[0],
            st.trust_proxy, st.trusted_hops),
            rate_checked=getattr(self, "_expect_rate_checked", False))
        if g:
            if len(g) > 2 and g[0] == 429:
                self._extra_headers["Retry-After"] = g[2]
            self._err(g[1], g[0])
            return True
        if (require_auth and st.api_key and path not in HEALTH_PATHS
                and not _auth_ok(self.headers.get("Authorization", ""),
                                 st.api_key)):
            self._err("需要 Authorization: Bearer <api-key>", 401)
            return True
        return None

    def _read_body(self):
        data = read_body_bytes(self.headers, self.rfile, self.connection)
        self._body_consumed = True
        return data

    def _worker_call(self, idx, method, path, body=b"",
                     headers=None, stream=False, timeout=1.0,
                     check_responsive=True,
                     body_timeout=30.0, internal=False):
        """转发到 worker，返回 (status, headers, data 或 fp)。

        check_responsive=True 时先查最近探活结果，避免把请求发到
        SIGSTOP / 死锁中的 worker 后挂到 90s（尤其是粘性会话路径，
        owner() 返回的 idx 是固定的，没有轮询可以绕开）。探活调用
        本身显式传 False，否则就永远探不出「无响应」了。
        """
        if check_responsive:
            with self.server.state.probe_lock:
                ok = self.server.state.responsive.get(idx, True)
            if not ok:
                raise RuntimeError(f"worker {idx} 探活无响应")
        w = self.server.state.workers[idx]
        if not w.alive():
            raise RuntimeError(f"worker {idx} 已退出")
        c = http.client.HTTPConnection("127.0.0.1", w.port,
                                       timeout=timeout)
        hs = {"Content-Type": "application/json"}
        # worker 继承 ACTIVAMOE_API_KEY 时也会自己鉴权（内部端口同样受
        # 保护），proxy 的每次内部调用必须带上凭据，否则所有请求在
        # worker 侧 401，再被透传回客户端。
        if self.server.state.api_key:
            hs["Authorization"] = f"Bearer {self.server.state.api_key}"
        rid = getattr(self, "_rid", None)
        if rid:
            hs[REQUEST_ID_HEADER] = rid
        if headers: hs.update(headers)
        # 内部转发绝不能带客户端 XFF：worker 若也开 trust-proxy 会二次
        # 解析、把 master 已判定的身份改掉（也避免内部链路被计入限流）。
        hs.pop(XFF_HEADER, None)
        # 客户端不能自带内部标记来"隐身"：先无条件剥掉，
        # 只有 master 自己标记的内部调用才用真 token 重新加回。
        hs.pop(INTERNAL_PROBE_HEADER, None)
        if internal and self.server.state.internal_token:
            hs[INTERNAL_PROBE_HEADER] = self.server.state.internal_token
        if body:
            hs["Content-Length"] = str(len(body))
        c.request(method, path, body=body or None, headers=hs)
        r = c.getresponse()
        # timeout 只用来卡「等响应头」：worker 卡死时 1s 内就失败，
        # 不会让客户端挂到 90s。拿到响应头后放宽，供非流式大响应体
        # 与 SSE 逐 token 读取（每次 recv 独立计时）。
        try:
            c.sock.settimeout(body_timeout)
        except (AttributeError, OSError):
            pass
        return c, r

    def _worker_json(self, idx, method, path, body=b"", timeout=5):
        """取 worker 的 JSON 响应（供拆分子请求并发使用，不碰 wfile）。"""
        c, r = self._worker_call(idx, method, path, body, timeout=timeout)
        try:
            data = r.read()
        finally:
            # 上游提前断连时 r.read() 抛 IncompleteRead，旧实现直接
            # 把 HTTPConnection 丢给 GC（实测一堆 unclosed socket
            # ResourceWarning）；拆分子请求并发时泄漏更明显。
            c.close()
        return r.status, json.loads(data) if data else {}

    def _pipe(self, c, r, stream, sid=None):
        """所有异常路径都放回 worker 连接，避免 GC 才关的悬挂 socket。"""
        try:
            return self._pipe_impl(c, r, stream, sid)
        finally:
            try: c.close()
            except Exception: pass

    def _pipe_impl(self, c, r, stream, sid=None):
        """把 worker 响应透传回客户端；SSE 按行 flush。

        只有 worker 真的返回 ``text/event-stream`` 才走流式分支。此前只要
        客户端请求里声明 stream 就按行读，worker 返回 400 JSON 时会被当成
        流：跳过 Content-Length、readline() 等不到换行而挂住线程，客户端
        还可能收到错位/残留内容。
        """
        is_sse = (stream and r.status == 200 and
                  "text/event-stream" in (r.getheader("Content-Type") or ""))
        if r.status >= 400:
            self.server.state.note_error()
        self.send_response(r.status)
        for k, v in r.getheaders():
            kl = k.lower()
            # 这些头由 proxy 自己统一发：否则 worker 的 X-Request-Id /
            # CORS 头会和 _cors() 的重复，出现两个同名响应头。
            if kl in ("transfer-encoding", "connection", "content-length",
                      "server", "date", "x-request-id", "retry-after") \
                    or kl.startswith("access-control-"):
                continue
            self.send_header(k, v)
        self._cors()
        self.emitted_tokens = 0
        saw_done = False
        if is_sse:
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            lines = 0
            try:
                while True:
                    # 长流期间持续给 master 绑定续期：否则 bind_ttl
                    # （worker TTL+1s）会在慢客户端流式生成途中把绑定
                    # 回收，流还没结束 sid 就已经不可路由。
                    lines += 1
                    if sid and lines % 4 == 0:
                        self.server.state.owner(sid)
                    if self._peer_closed():
                        # 客户端已走：立刻断开到 worker 的连接，让
                        # worker 自己的 _peer_closed 取消生成，避免
                        # 上游继续白跑满 max_new_tokens。
                        self.server.state.note_cancelled()
                        self._cancelled = True
                        break
                    line = r.fp.readline()
                    if not line:
                        break
                    if line.startswith(b"data: [DONE]"):
                        saw_done = True
                    # 顺带数出真正发出去的 token，供 master 的
                    # total_tokens 使用（SSE 没有响应体 data 可解析）
                    if line.startswith(b"data: {\"token\""):
                        self.emitted_tokens += 1
                    elif line.startswith(b'data: {"error"'):
                        # worker 的 SSE 生成失败是 200 响应里夹带的
                        # error 事件：master 的 r.status>=400 分支看不到，
                        # errors_total / 访问日志会把失败记成成功。
                        self.server.state.note_error()
                        self._status = 500
                        self._log_error = "流式生成失败"
                    self.wfile.write(line)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError,
                    socket.timeout):
                # 客户端不读导致 wfile.write 触发连接空闲超时，
                # 与断连同属取消，不该抬高 errors_total。
                self.server.state.note_cancelled()
                self._cancelled = True
            if (not saw_done and not self._cancelled
                    and not getattr(self, "_log_error", None)):
                # worker 的 _stream / _batch_sse 正常收尾都会写
                # `data: [DONE]`。上游崩溃/连接提前关闭时
                # HTTPResponse.readline() 只返回 EOF（不抛异常），
                # 实测 master 把它当成正常结束：errors=0、
                # cancelled=0、访问日志 status=200，纯属把故障
                # 伪装成成功。响应头已提交，不能写第二条状态行，
                # 按 SSE 契约补一个 error 事件并如实记 502。
                self.server.state.note_error()
                self._status = 502
                self._log_error = "上游流式响应不完整"
                try:
                    self.wfile.write(("data: " + json.dumps(
                        {"error": "上游流式响应不完整"},
                        ensure_ascii=False) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                except OSError:
                    pass
            data = b""
        else:
            try:
                data = r.read()
            except Exception:
                # worker 提前断连（IncompleteRead 等）时，
                # send_response(r.status) 已把 200 状态行写进
                # _headers_buffer 但尚未 flush。若不清理，外层 502 的
                # send_response 会追加第二条状态行，实测客户端收到
                # 「HTTP/1.1 200」+「HTTP/1.1 502」拼在同一个响应里，
                # 且 200 没有 Content-Length，keep-alive 直接挂死。
                self._headers_buffer = []
                raise
            self.send_header("Content-Length", str(len(data)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        c.close()
        return data

    def do_OPTIONS(self):
        p = self.path.split("?")[0].rstrip("/") or "/"
        if self._gate_common(p, require_auth=False):
            return
        self.send_response(204); self._cors()
        self.send_header("Content-Length", "0"); self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/") or "/"
        st = self.server.state
        if self._gate_common(path):
            return
        snap = st.metrics_snapshot()
        if path == "/metrics":
            body = render_prometheus(snap).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", PROM_CONTENT_TYPE)
                self.send_header("Content-Length", str(len(body)))
                self._cors(); self.end_headers(); self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True
            return
        if path == "/live":
            self._json({"status": "alive"})
            return
        if path == "/ready":
            # readiness 必须是实时判据，不等后台 0.5s 周期；并发短超时
            # 保证 N 个卡死 worker 也不会把探活本身拖成挂死。
            st.probe_all()
            snap = st.metrics_snapshot()
            ok = st.ready()
            if not ok:
                self.server.state.note_error()
            self._json({"status": "ready" if ok else "not_ready",
                        "ready": ok,
                        "checks": {
                            "workers_alive": snap["workers_alive"],
                            "workers_responsive": snap["workers_responsive"],
                            "draining": bool(snap["draining"])},
                        "workers_alive": snap["workers_alive"],
                        "workers_total": snap["workers_total"]},
                       200 if ok else 503)
            return
        if path in ("/v1/health", "/health", "/"):
            from concurrent.futures import ThreadPoolExecutor

            def probe(i):
                t0 = time.perf_counter()
                try:
                    c, r = self._worker_call(
                        i, "GET", "/v1/health", timeout=0.6,
                        check_responsive=False, internal=True)
                    try:
                        h = json.loads(r.read())
                    finally:
                        c.close()
                    return {"idx": i, "alive": True, "responsive": True,
                            "pid": st.workers[i].proc.pid,
                            "probe_ms": round(
                                (time.perf_counter() - t0) * 1000, 2),
                            "backend": h.get("backend"),
                            "scheduler": h.get("scheduler"),
                            "sessions": h.get("sessions", {})}
                except Exception as e:
                    return {"idx": i, "alive": False,
                            "responsive": False,
                            "pid": st.workers[i].proc.pid,
                            "probe_ms": round(
                                (time.perf_counter() - t0) * 1000, 2),
                            "error": str(e)[:120]}

            # 并发：N 个卡死 worker 不会串行累出 90s × N 的探活挂死
            with ThreadPoolExecutor(max_workers=max(1, len(st.workers))) as ex:
                ws = list(ex.map(probe, range(len(st.workers))))
            alive = snap["workers_alive"]
            # /v1/health 的 sessions 契约此前只在单进程存在，池模式
            # 完全缺失：运维在 --workers 下看不到活跃会话数/容量/TTL。
            # 从并发探活的 worker_health[] 聚合（每个 worker 已有
            # sessions），与单进程同样的 active/limit/ttl_s 三键。
            sess_active = sum(
                int(w.get("sessions", {}).get("active", 0)) for w in ws)
            sess_cfg = next((w.get("sessions", {}) for w in ws
                             if w.get("sessions")), {})
            # 部分 worker 无响应时 active 只是「可见会话数」，不能让
            # 运维误读成全集群总数；明确标注不完整与响应的 worker 数。
            responded = sum(1 for w in ws if w.get("responsive"))
            sess_out = {"active": sess_active,
                        "limit": sess_cfg.get("limit"),
                        "ttl_s": sess_cfg.get("ttl_s")}
            if responded < len(ws):
                sess_out.update({"partial": True,
                                 "workers_responded": responded})
            self._json({"status": "ok" if snap["ready"] else "degraded",
                        "mode": "worker-pool",
                        "version": VERSION, "license": LICENSE_ID,
                        "sessions": sess_out,
                        "workers": len(st.workers),
                        "workers_total": len(st.workers),
                        "workers_alive": alive,
                        "workers_responsive": snap["workers_responsive"],
                        "ready": bool(snap["ready"]),
                        "in_flight": snap["requests_in_flight"],
                        "in_flight_peak": snap["requests_in_flight_peak"],
                        "worker_health": ws,
                        "backend": ws[0].get("backend") if ws else None,
                        "features": ["stream", "sessions", "sticky-session",
                                     "top_k", "top_p", "batch_generate",
                                     "repetition_penalty", "temperature",
                                     "batch_stream", "strict", "split",
                                     "eos_token_id", "stop"],
                        "max_batch": 64,
                        "dynamic_batch": "per-worker",
                        "scheduler": (ws[0].get("scheduler")
                                      if ws else None),
                        "blas_threads_per_worker": 1})
        elif path == "/v1/metrics":
            from concurrent.futures import ThreadPoolExecutor

            def one(i):
                try:
                    c, r = self._worker_call(i, "GET", "/v1/metrics",
                                             timeout=0.6,
                                             check_responsive=False,
                                             internal=True)
                    try:
                        d = {"idx": i, **json.loads(r.read())}
                    finally:
                        c.close()
                    return d
                except Exception as e:
                    st.note_aggregation_unavailable()
                    return {"idx": i, "error": str(e)[:120]}

            with ThreadPoolExecutor(max_workers=max(1, len(st.workers))) as ex:
                per = list(ex.map(one, range(len(st.workers))))
            unavailable = [x["idx"] for x in per if "error" in x]
            self._json({**st.metrics(), "per_worker": per,
                        "per_worker_unavailable": unavailable})
        elif path in ("/v1/models", "/v1/stats", "/v1/sessions"):
            # 聚合：models/stats 取 worker0；sessions 合并全部
            from concurrent.futures import ThreadPoolExecutor
            if path == "/v1/sessions":
                def one(i):
                    try:
                        c, r = self._worker_call(i, "GET", path,
                                                 timeout=0.6,
                                                 check_responsive=False,
                                                 internal=True)
                        try:
                            j = json.loads(r.read())
                        finally:
                            c.close()
                        return j
                    except Exception:
                        return None
                with ThreadPoolExecutor(
                        max_workers=max(1, len(st.workers))) as ex:
                    got = list(ex.map(one, range(len(st.workers))))
                failed = [i for i, j in enumerate(got) if j is None]
                if failed:
                    st.note_aggregation_unavailable(len(failed))
                # 实测：两个 worker 各持 1 个会话且全被 SIGSTOP 时，
                # 旧实现把异常吞成 None 后返回
                # 200 {"object":"list","data":[],"workers":2}
                # —— 明明有活跃会话却报「空列表且成功」。这是把
                # 「查不到」伪装成「没有」，运维排障会被引到错误方向。
                if st.workers and len(failed) == len(st.workers):
                    self._err("所有 worker 均不可用，无法列出会话", 503)
                    return
                all_s, limits = [], None
                for i, j in enumerate(got):
                    if j is None:
                        continue
                    for s in j.get("data", []):
                        all_s.append({**s, "worker": i})
                    limits = {"limit": j.get("limit"),
                              "ttl_s": j.get("ttl_s")}
                out = {"object": "list", "data": all_s,
                       **(limits or {}), "workers": len(st.workers)}
                if failed:
                    # 部分降级：只报拿得到的 worker，并明确标注不完整
                    out.update({"degraded": True,
                                "unavailable_workers": failed,
                                "workers_responded":
                                    len(st.workers) - len(failed)})
                self._json(out)
            else:
                # 别死盯 worker0：它可能正被 SIGSTOP / 线程打满，
                # 而其它 worker 完全健康。按最近探活结果挑一个可用的。
                with st.probe_lock:
                    order = sorted(
                        range(len(st.workers)),
                        key=lambda i: not st.responsive.get(i, True))
                last = None
                for i in order:
                    # check_responsive 默认开启：卡死的 worker 立刻跳过，
                    # 不去等 0.6s
                    try:
                        c, r = self._worker_call(i, "GET", path,
                                                 timeout=0.6,
                                                 internal=True)
                        self._pipe(c, r, False)
                        return
                    except Exception as e:
                        last = e
                if last is not None and getattr(
                        self.server.state, "verbose", False):
                    print(f"[activamoe] worker 不可用: {last!r}",
                          file=sys.stderr, flush=True)
                self._err("worker 不可用，请稍后重试", 502)
        else:
            self._err(f"未知路径 {path}", 404)

    def do_DELETE(self):
        path = self.path.split("?")[0].rstrip("/")
        st = self.server.state
        # 与 do_GET/do_POST/do_HEAD/do_OPTIONS 共用同一套准入。
        # 这里此前是 `if st.api_key and not _auth_ok(...)`，没有
        # `path not in HEALTH_PATHS` 豁免：实测开启 api_key 时
        # DELETE /live、/v1/health、/ready、/metrics 都返回 401，
        # 而单进程返回 404（未知路径），两种部署形态契约漂移。
        if self._gate_common(path):
            return
        if path.startswith("/v1/sessions/"):
            sid = path.rsplit("/", 1)[-1]
            idx = st.owner(sid)
            if idx is None:
                # 未绑定的 sid 也尝试让各 worker 删（兼容外部创建的会话），
                # 但只有真的删掉了才返回成功，否则与单进程一样是 404。
                deleted = False
                for i in range(len(st.workers)):
                    try:
                        c, r = self._worker_call(i, "DELETE", path,
                                                 timeout=5)
                        d = json.loads(r.read() or b"{}")
                        c.close()
                        if r.status == 200 and d.get("deleted"):
                            deleted = True
                    except Exception: pass
                if not deleted:
                    self._err(f"会话不存在或已过期: {sid}", 404)
                    return
                self._json({"deleted": True, "session_id": sid})
                return
            try:
                c, r = self._worker_call(idx, "DELETE", path)
                self._pipe(c, r, False)
                st.unbind(sid)
            except Exception as e:
                if getattr(self.server.state, "verbose", False):
                    print(f"[activamoe] worker 不可用: {e!r}",
                          file=sys.stderr, flush=True)
                self._err("worker 不可用，请稍后重试", 502)
        else:
            self._err(f"未知路径 {path}", 404)

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        st = self.server.state
        if self._gate_common(path):
            return
        if path not in GENERATE_PATHS + ("/v1/sessions",):
            self._err(f"未知路径 {path}", 404); return
        if st.sem and not st.sem.acquire(blocking=False):
            self._err("并发上限已满，请稍后重试", 429); return
        t0 = time.perf_counter(); ok = False; tokens = 0
        try:
            try:
                body = self._read_body()
            except UnsupportedMediaType as e:
                self._err(e, 415); return
            except ValueError as e:
                self._err(e, 400); return
            req = {}
            if body:
                try:
                    req = json.loads(body.decode("utf-8"))
                except Exception as e:
                    self._err(f"JSON 解析失败: {e}", 400); return
                if not isinstance(req, dict):
                    self._err("请求体必须是 JSON 对象", 400); return
            try:
                # 与单进程一致：字符串 "false" 不能静默切成 SSE
                stream = _bool_field(req, "stream")
                if path == "/v1/batch_generate":
                    _bool_field(req, "split")
            except ValueError as e:
                self._err(f"参数非法: {e}", 400); return
            sid = req.get("session_id")
            if sid is not None and (not isinstance(sid, str) or not sid):
                self._err("session_id 必须是非空字符串", 400); return

            if path == "/v1/sessions":
                # 创建会话：选一个 worker，绑定粘性路由
                idx = st.pick()
                c, r = self._worker_call(idx, "POST", path, body)
                data = self._pipe(c, r, False)
                try:
                    out = json.loads(data)
                    if out.get("session_id"):
                        st.bind(out["session_id"], idx)
                except Exception:
                    pass
                ok = r.status == 200
                return

            # ---- 池感知 batch 拆分：把大 batch 切成每 worker 一份 ----
            if (path == "/v1/batch_generate" and req.get("split")
                    and isinstance(req.get("prompts"), list)
                    and len(req["prompts"]) >= 2
                    and len(st.workers) > 1):
                allp = req["prompts"]
                W = len(st.workers)
                n = len(allp)
                # 必须连续分块：交错切块会让合并结果与原 prompts 顺序错乱
                chunks = [allp[i * n // W:(i + 1) * n // W]
                          for i in range(W)]
                chunks = [c for c in chunks if c]
                tasks = []
                # 停止条件在批量前向上不支持，拆出的子请求必须走 strict
                # 逐请求路径，否则 worker 会 400、master 误报 502。
                has_stop = any(req.get(k) is not None for k in
                               ("eos_token_id", "eos_token_ids", "stop"))
                if has_stop and req.get("strict") is False:
                    self._err("带停止条件的拆分 batch 需 strict=true",
                              400); return
                for j, chunk in enumerate(chunks):
                    sub = dict(req)
                    sub["prompts"] = chunk
                    sub.pop("split", None)
                    if has_stop:
                        sub["strict"] = True
                    tasks.append((j % W, json.dumps(
                        sub, ensure_ascii=False).encode()))
                t_split = time.perf_counter()
                with __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor(
                        max_workers=len(tasks)) as ex:
                    futs = [ex.submit(self._worker_json, i, "POST",
                                      path, sb) for i, sb in tasks]
                    got = [f.result() for f in futs]
                merge_wall = (time.perf_counter() - t_split) * 1000
                merged, agg = [], {}
                se = sn = 0
                max_wall = 0.0
                for (status, j), (i, sb) in zip(got, tasks):
                    if status != 200:
                        self._err(j.get("error", {}).get(
                            "message", "子 batch 失败"), 502)
                        return
                    merged.extend(j.get("results", []))
                    b = j.get("batch", {})
                    se += int(b.get("expert_gemms", 0))
                    sn += int(b.get("naive_gemms", 0))
                    max_wall = max(max_wall, float(b.get("wall_ms", 0)))
                    for k in ("batched_steps", "prefill_rows",
                              "decode_rows"):
                        agg[k] = agg.get(k, 0) + int(b.get(k, 0))
                agg.update({
                    "batch_size": len(allp), "split": True,
                    "workers_used": len(tasks), "strict": bool(has_stop),
                    "expert_gemms": se, "naive_gemms": sn,
                    "gemm_saved_pct": round(100 * (1 - se / max(sn, 1)), 2),
                    # wall_ms 报端到端（含转发与合并），不要只报子任务最大值
                    "wall_ms": round(merge_wall, 2),
                    "max_worker_wall_ms": round(max_wall, 2),
                })
                tokens = sum(len(x.get("tokens", [])) for x in merged)
                self._json({"object": "batch.completion", "batch": agg,
                            "usage": {"prompts": len(allp),
                                      "completion_tokens": tokens},
                            "results": merged})
                ok = True
                return

            if sid:
                idx = st.owner(sid)
                if idx is None:
                    self._err(f"会话不存在或不属于本集群: {sid}", 404)
                    return
            else:
                idx = st.pick()

            c, r = self._worker_call(idx, "POST", path, body,
                                     stream=stream)
            data = self._pipe(c, r, stream, sid=sid)
            ok = r.status == 200
            if r.status == 404 and sid:
                # worker 已因 TTL/LRU 丢掉会话，master 的粘性绑定必须同步
                # 失效，否则后续请求一直被送到错误 worker 上 404。
                st.unbind(sid)
            if stream and not data:
                tokens = getattr(self, "emitted_tokens", 0)
            elif not stream and data:
                try:
                    j = json.loads(data)
                    tokens = len(j.get("tokens", []))
                    if not tokens:
                        tokens = j.get("usage", {}).get(
                            "completion_tokens", 0)
                    if path == "/v1/batch_generate":
                        tokens = j.get("usage", {}).get(
                            "completion_tokens", tokens)
                except Exception:
                    pass
        except Exception as e:
            if getattr(self.server, "verbose", False) or getattr(
                    st, "verbose", False):
                print(f"[activamoe] worker 不可用: {e!r}",
                      file=sys.stderr, flush=True)
            if getattr(self, "_response_committed", False):
                # SSE 响应头/部分事件已经发出，绝不能再写第二条 HTTP
                # 状态行。按 _stream 同口径记错误并断连，客户端从
                # 事件流提前结束即可判断失败。
                st.note_error()
                self._status = 502
                self._log_error = "worker 不可用"
                self.close_connection = True
                try:
                    self.wfile.write(("data: " + json.dumps(
                        {"error": "worker 不可用，请稍后重试"},
                        ensure_ascii=False) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                except OSError:
                    pass
            else:
                # 上游连接已处于异常状态，明确断连，不留半开的
                # keep-alive 连接给下一次解析。
                self.close_connection = True
                try: self._err("worker 不可用，请稍后重试", 502)
                except Exception: pass
            ok = False
        finally:
            self._tokens = tokens
            if st.sem: st.sem.release()


class _PoolServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, state, verbose=False):
        super().__init__(addr, _ProxyHandler)
        self.state = state
        self.verbose = verbose

    @property
    def connection_timeout(self):
        return self.state.connection_timeout

    def shutdown(self):
        """关服务前先停 supervisor 与 worker，避免留下子进程。

        必须先停 supervisor：否则停机过程中它会把刚停掉的 worker
        重新拉起，SIGTERM 反而变成「杀不完」。
        """
        self.state.drain()
        self.state.stop_supervisor()
        stopped = []
        for w in self.state.workers:
            try:
                stopped.append(w.stop())
            except Exception:
                pass
        if self.verbose and stopped:
            print("worker 退出码:", stopped)
        super().shutdown()


def serve_pool(model_dir, backend="mmap", budget=1.0, workers=2,
               host="127.0.0.1", port=8080, verbose=False,
               blocking=True, api_key=None, rate_limit=0,
               max_concurrency=0, weight_mode="auto",
               gemm_backend="fp32", cache_policy="lru",
               dynamic_batch=True,
               batch_window_ms=4.0,
               batch_max=32, scheduler="dynamic",
               join_window_ms=2.0,
               session_ttl=600.0, session_limit=64, log_json=False,
               shutdown_timeout=30.0, worker_supervisor=True,
               trust_proxy=False, trusted_hops=1,
               connection_timeout=DEFAULT_CONNECTION_TIMEOUT):
    assert workers >= 1, "workers 至少 1"
    # master -> worker 内部调用的一次性身份：worker 只认这个 token，
    # 客户端即便猜到头名也无法把自己的业务请求从指标里消掉。
    import secrets
    internal_token = secrets.token_hex(16)
    env = dict(os.environ)
    env[INTERNAL_TOKEN_ENV] = internal_token
    # 工厂保留全部启动参数，supervisor 才能在 worker 崩溃后原样重建
    import functools
    spawn = [functools.partial(
        _Worker, i, model_dir, backend, budget, env, weight_mode,
        gemm_backend, cache_policy, dynamic_batch, batch_window_ms,
        batch_max, scheduler, join_window_ms, session_ttl, session_limit)
        for i in range(workers)]
    ws = [f() for f in spawn]
    for w in ws:
        w.wait_ready()
    state = _PoolState(ws, api_key, rate_limit, max_concurrency,
                       session_ttl=session_ttl,
                       session_limit=session_limit,
                       log_json=log_json,
                       shutdown_timeout=shutdown_timeout,
                       spawn_worker=(spawn if worker_supervisor else None),
                       trust_proxy=trust_proxy,
                       trusted_hops=trusted_hops,
                       internal_token=internal_token,
                       connection_timeout=connection_timeout)
    state.verbose = verbose
    srv = _PoolServer((host, port), state, verbose=verbose)
    state.start_supervisor()

    def _stop(signum, frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try: signal.signal(sig, _stop)
        except (ValueError, OSError): pass
    if verbose:
        print(f"ActivaMoE worker-pool http://{host}:{port}  "
              f"workers={workers} backend={backend} "
              f"blas_threads=1/worker "
              f"auth={'on' if api_key else 'off'}")
    if blocking:
        try:
            srv.serve_forever(poll_interval=0.2)
        finally:
            srv.server_close()
            rcs = [w.stop() for w in ws]
            if verbose: print("worker 退出码:", rcs)
        return srv
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv
