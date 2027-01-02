"""ActivaMoE HTTP 服务：标准库实现，零 web 框架依赖。

启动：
    activamoe serve --model ./model_dir --port 8080 --backend mmap --budget 1

接口：
    GET    /v1/health              健康检查 + 模型/后端/能力
    GET    /v1/models              模型列表
    GET    /v1/stats               累计运行统计
    GET    /v1/metrics             可观测指标（延迟分位、token 数、错误率）
    GET    /v1/sessions            会话列表
    POST   /v1/sessions            创建会话 {"seed":0} -> {"session_id":...}
    DELETE /v1/sessions/<id>       删除会话
    POST   /v1/generate            生成（JSON 或 SSE 流式）
    POST   /v1/batch_generate      MoE 分组专家批推理
    POST   /v1/completions         OpenAI 风格别名
    POST   /v1/chat/completions    OpenAI chat 风格（messages -> prompt）

生成请求体：
    {"prompt": "ROMEO: ", "max_new_tokens": 16,
     "temperature": 0, "top_k": 0, "top_p": 1.0,
     "repetition_penalty": 1.0, "repetition_window": 32,
     "seed": 0, "stream": false,
     "session_id": "可选，复用 KV 做多轮"}

可选护栏：--api-key（Bearer 鉴权，health 免检）、--rate-limit（每 IP
每分钟请求数）、--max-concurrency（同时处理上限）。超限返回 429。
"""
from __future__ import annotations

import hmac
import itertools
import json
import math
import os
import signal
import socket
import sys
from collections import deque
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .observability import (PROM_CONTENT_TYPE, REQUEST_ID_HEADER,
                            JsonAccessLogger, normalize_request_id,
                            render_prometheus)
from .client_ip import client_ip as resolve_client_ip
from .http_body import (BodyError, UnsupportedMediaType,
                        check_body_limits, check_framing,
                        read_body_bytes)
from .ratelimit import SlidingWindowLimiter, check_error_path
from .runtime import ActivaMoE
from .sampling import SamplingParams
from .stops import StopCondition

GENERATE_PATHS = ("/v1/generate", "/v1/completions",
                  "/v1/chat/completions", "/v1/batch_generate")
MAX_BATCH = 64
MAX_NEW_TOKENS = 1024
MAX_SEED = 2**31 - 1
# 每个 TCP 连接的读/写空闲超时（秒）。ThreadingHTTPServer 每条连接
# 一个线程且默认 socket 无超时：慢速请求行（slowloris）或完成一次请求
# 后不发第二个的 keep-alive 连接会永久占住线程。实测挂 20 个连接后
# 线程数 4 -> 24，等 12 秒不回收，只有客户端关闭才降回 4。
# 由 --connection-timeout 配置，测试可设短值验证回收。
DEFAULT_CONNECTION_TIMEOUT = 60.0
# 探活与抓取端点统一免鉴权、免限流（生产惯例：/metrics 由网络策略保护，
# 不靠 Bearer 令牌，否则 Prometheus 抓取本身会消耗限流额度并拖垮 health）
HEALTH_PATHS = ("/v1/health", "/health", "/", "/ready", "/live",
                "/metrics")
# master -> worker 的内部探活/聚合调用标记。值是一次性随机 token，
# 由 serve_pool 生成并经环境变量传给 worker；客户端伪造不出来，
# 因此无法借此把自己的业务请求从指标里"消掉"。
INTERNAL_PROBE_HEADER = "X-ActivaMoE-Internal-Probe"
INTERNAL_TOKEN_ENV = "ACTIVAMOE_INTERNAL_TOKEN"


def _auth_ok(header, key):
    """常量时间比较 Bearer 令牌，避免逐字符短路带来的时序侧信道。"""
    if not key:
        return True
    expected = f"Bearer {key}"
    # compare_digest 要求同类型；非 ASCII 头值直接判失败
    try:
        return hmac.compare_digest(header.encode("latin-1"),
                                   expected.encode("latin-1"))
    except UnicodeEncodeError:
        return False


def peer_fin(sock):
    """非阻塞窥探对端是否 orderly shutdown（单进程/池共用唯一口径）。

    仅靠 wfile.write 的 BrokenPipeError 不够——内核发送缓冲会把已关闭
    连接的前若干次写全部收下，等 RST 抵达时 generator 可能已经跑完 n
    个 token（幽灵生成）。MSG_PEEK 不消费数据，返回 b'' 即 FIN。

    ⚠️ 一旦 socket 用 settimeout() 设了超时（连接空闲防护开启后），
    Python 的 recv() 会走 select 等待可读，即使带 MSG_DONTWAIT 也会
    等满 timeout 再抛 socket.timeout；实测 --connection-timeout 2 下
    SSE 每个 token 前卡 2 秒并被误判为客户端断连，响应 200 却一个
    事件都没有。这里临时切回 blocking 模式让 MSG_DONTWAIT 立即返回，
    再恢复原 timeout，保证写阶段仍受空闲超时保护。
    """
    prev = sock.gettimeout()
    try:
        if prev is not None:
            sock.setblocking(True)
        return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except (BlockingIOError, InterruptedError):
        return False
    except (OSError, ValueError):
        return True
    finally:
        if prev is not None:
            try:
                sock.settimeout(prev)
            except OSError:
                pass


def _percentile(vals, q):
    if not vals:
        return None
    a = sorted(vals)
    i = min(len(a) - 1, int(round(q * (len(a) - 1))))
    return round(a[i], 2)


def _bool_field(req, name, default=False):
    """布尔字段只接受真正的 JSON true/false。

    此前 ``bool(req.get("stream", False))`` 把字符串 ``"false"``、
    数字 ``1``、空对象都当成 True，客户端一个类型错误就 silently 切到
    SSE 或绕过攒批，且没有任何提示。
    """
    raw = req.get(name, default)
    if not isinstance(raw, bool):
        raise ValueError(f"{name} 必须是布尔值（当前 {raw!r}）")
    return raw


_MISSING = object()


def _int_field(req, name, default, lo, hi, aliases=()):
    """解析请求里的整数字段：非法值抛 ValueError（HTTP 层转成 400）。

    以前用 ``max(1, min(int(...), 1024))`` 静默钳制，``max_new_tokens=-3``
    会返回 200 且生成 1 个 token，``seed=-1`` 更是漏到 500。统一在这里
    拒绝越界、非整数小数、布尔、字符串、null 与非有限值。

    实测过的致命缺陷：JSON 数字 ``1e999`` 是合法语法，但 Python
    ``json.loads`` 会把它解析成 ``float('inf')``；``int(inf)`` 抛
    **OverflowError**（不是 ValueError 的子类），绕过 do_POST 的
    ``except (TypeError, ValueError)`` 冒到 socketserver —— 单进程连接
    直接断开、零响应且打一屏 traceback，池里 worker 线程炸掉使
    master 返回 502。同类还有 ``Infinity`` / ``-Infinity`` 字面量。
    因此非有限值必须在 int() 之前拦下，OverflowError 也要兜底。
    """
    # 用 sentinel 区分「字段没出现」与「显式 JSON null」：原先
    # req.get() 返回 None 两种情形都当缺省，于是
    # `max_new_tokens: null` 静默用默认 16 生成，客户端以为传了值。
    raw = req.get(name, _MISSING)
    if raw is _MISSING:
        for a in aliases:
            if a in req:
                raw = req[a]
                break
    if raw is _MISSING:
        raw = default
    # HTTP 层只接受 JSON 数字：与 SamplingParams.from_dict(strict=True)
    # 同口径。此前允许 str，导致 `max_new_tokens: "16"` 返回 200 而
    # 同一请求里的 `seed: "1"` 被严格模式拒绝，两个整数字段契约分叉。
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name} 必须是整数（当前 {raw!r}）")
    if isinstance(raw, float) and not math.isfinite(raw):
        raise ValueError(f"{name} 必须是有限整数（当前 {raw!r}）")
    try:
        v = int(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} 必须是整数（当前 {raw!r}）") from None
    if isinstance(raw, float) and raw != v:
        raise ValueError(f"{name} 必须是整数（当前 {raw!r}）")
    if not (lo <= v <= hi):
        raise ValueError(f"{name} 必须在 [{lo}, {hi}] 内（当前 {v}）")
    return v


class _Handler(BaseHTTPRequestHandler):
    server_version = "ActivaMoE/0.1"
    protocol_version = "HTTP/1.1"

    @property
    def timeout(self):
        """socketserver.StreamRequestHandler.setup() 会用它设置
        connection.settimeout(self.timeout)。从 server 实例取值，让
        --connection-timeout 对每个连接生效；覆盖类属性的默认值 None。
        """
        return getattr(self.server, "connection_timeout",
                       DEFAULT_CONNECTION_TIMEOUT)

    # ---------------- 工具 ----------------
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers",
                         f"Content-Type, Authorization, {REQUEST_ID_HEADER}")
        self.send_header("Access-Control-Allow-Methods",
                         "GET, POST, DELETE, OPTIONS, HEAD")
        # 每个响应都回带 request id：客户端报错时能直接给出可检索的 id，
        # 与结构化访问日志的 request_id 字段一一对应。
        rid = getattr(self, "_rid", None)
        if rid:
            self.send_header(REQUEST_ID_HEADER, rid)
        self.send_header("Access-Control-Max-Age", "600")
        for k, v in (getattr(self, "_extra_headers", None) or {}).items():
            self.send_header(k, v)

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        # HEAD 响应按 HTTP 语义不能有 body。若 _err() 仍写一段 JSON，
        # 客户端不会读它，残留字节会污染同一 keep-alive 连接上的下一次
        # 响应解析。置空 body 并让 Content-Length 为 0 即可，错误码、
        # X-Request-Id、CORS 与计数口径全部不变。
        if getattr(self, "command", None) == "HEAD":
            body = b""
        # 请求体没读完就回响应时，必须显式关闭连接：否则 keep-alive
        # 循环会把残留 body 当成下一条请求行解析（实测一次产生两条
        # 错误响应，是典型的 CL 请求边界混淆）。
        if getattr(self, "_declared_body", False) and not getattr(
                self, "_body_consumed", True):
            self.close_connection = True
        try:
            self.send_response(code)
            self.send_header("Content-Type",
                             "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self._cors()
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            # 客户端（探活、超时、短读）提前断开是正常现象：安静收尾，
            # 不让 socketserver 打一屏 traceback，也不影响其它线程。
            self.close_connection = True

    def _err(self, msg, code=400):
        # 所有 4xx/5xx 统一计入错误率；此前 401/429/404 在 _gate 里直接
        # return，metrics 的 error_rate 完全看不到它们。
        if code >= 400:
            with self.server.counter_lock:
                self.server.n_errors += 1
        out = {"error": {"message": str(msg), "code": code}}
        rid = getattr(self, "_rid", None)
        if rid:
            out["request_id"] = rid
        self._json(out, code)

    def send_error(self, code, message=None, explain=None):
        """未知方法/畸形请求行也走统一 JSON 错误契约。

        标准库默认回一段 HTML 501，既没有 CORS、也不进 metrics，
        log_message 又被静默，等于整个错误对外不可见。
        """
        # 标准库在解析失败时把 request_version 留成
        # default_request_version (HTTP/0.9)，send_response_only() 因此
        # **不发状态行**：实测畸形请求行只回一段裸 JSON body，urllib 直接
        # BadStatusLine，任何标准客户端都解析不了。
        # 另外 parse_request 在请求行版本解析成功后就把 close_connection
        # 置 False，而 parse_headers 抛 LineTooLong(431) 发生在其后：
        # 残留 70KB 未读头数据被 keep-alive 循环当成下一条请求，实测
        # 产生第二条无状态行的 400 响应拼在第一个 body 后面。
        self.request_version = self.protocol_version
        self.close_connection = True
        self._start_request()
        if message and getattr(self.server, "verbose", False):
            print(f"[activamoe] {code}: {message}", file=sys.stderr,
                  flush=True)
        # send_error 不经过 do_* 方法，必须在这里补上限流检查，否则
        # 未知方法 / 畸形请求行 / 超长头可以无限绕过速率限制。
        g = check_error_path(
            self.server.limiter, getattr(self, "headers", None),
            self.client_address[0], self.server.trust_proxy,
            self.server.trusted_hops, self.server.draining)
        if g:
            if g[2]:
                self._extra_headers["Retry-After"] = g[2]
            self._err(g[1], g[0])
            return
        # 不把标准库的内部文案（如 "Unsupported method ('PUT')"）回给客户端
        self._err("不支持的 HTTP 方法或请求格式", code)

    def do_HEAD(self):
        """HEAD 探活：与 GET 相同的状态码，但不带响应体。"""
        p = self.path.split("?")[0].rstrip("/") or "/"
        # 此前 HEAD 完全不跑 _gate：--rate-limit 2 下连发 3 个
        # HEAD /v1/models 全是 405、没有 429，开了 api_key 也不校验，
        # 排空期也不返回 503 —— 限流/鉴权可被 HEAD 整体绕过。
        g = self._gate(p)
        if g:
            self._err(g[1], g[0]); return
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
            self._note_error()

    def _note_error(self):
        """流式路径没有 _err（响应头已发出），单独补记错误数。"""
        with self.server.counter_lock:
            self.server.n_errors += 1

    def _server_error(self, label, exc=None):
        """5xx 不把内部异常文本回给客户端，只在 verbose 时打服务端日志。"""
        if exc is not None and getattr(self.server, "verbose", False):
            print(f"[activamoe] {label}: {exc!r}", file=sys.stderr,
                  flush=True)
        self._err(label, 500)

    def _body(self):
        raw = read_body_bytes(self.headers, self.rfile, self.connection)
        self._body_consumed = True
        if not raw:
            return {}
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as e:
            raise ValueError(f"JSON 解析失败: {e}") from e
        # 常量、数组、null 会在后面被当成 dict 解包而抛 500
        if not isinstance(obj, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return obj

    def log_message(self, fmt, *args):
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    # ---------------- 请求生命周期 / 生产可观测性 ----------------
    def _begin(self, method=None):
        """每个 HTTP 请求开头：登记在途、分配兜底 request id。

        此时标准库还没 parse_request，``headers`` / ``path`` /
        ``command`` 都不存在，因此请求上下文在 _late_init 里补齐。
        """
        srv = self.server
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
        self._internal_probe = False
        self._declared_body = False
        self._body_consumed = True
        self._rid = None
        self._fallback_rid = None
        # 关键：此时只是阻塞等待下一个请求（keep-alive），还没有
        # 真正开始处理任何请求，不能计入 in_flight，否则每个空闲
        # keep-alive 连接都会占住计数，SIGTERM 排空永远等不到归零。
        self._active = False
        return None

    def _is_internal_probe(self):
        """只有同时满足「带正确 token」与「来自 loopback」才算内部调用。"""
        tok = getattr(self.server, "internal_token", "")
        if not tok:
            return False
        h = getattr(self, "headers", None)
        if h is None:
            return False
        peer = self.client_address[0] if self.client_address else ""
        if peer not in ("127.0.0.1", "::1"):
            return False
        try:
            return hmac.compare_digest(
                str(h.get(INTERNAL_PROBE_HEADER, "")), tok)
        except (TypeError, UnicodeError):
            return False

    def _start_request(self):
        if getattr(self, "_active", False):
            return
        self._active = True
        self._t0 = time.perf_counter()
        self._internal_probe = self._is_internal_probe()
        self._fallback_rid = self.server.begin_request(
            internal=self._internal_probe)
        self._rid = self._fallback_rid

    def handle_expect_100(self):
        """RFC 7231 5.1.1：打算拒绝请求时，服务端不应发 100 Continue。

        标准库默认无条件发 100；实测 `Expect: 100-continue` 叠加重复
        Content-Length 时，客户端先收到 100 再收到 400，等于先承诺接收
        body 又反悔。CPython 文档明确允许覆盖此方法：「send an error
        response and return False」。这里在发 100 前先跑一遍不会重复计数的
        预检（framing / 排空 / 鉴权），失败则统一 JSON 错误 + 断连。
        预检通过时由本方法消耗一次限流额度（通过才发 100），并通过
        _expect_rate_checked 让 _gate 不再扣；预检拒绝时不再调用
        do_*，由 check_error_path 兜底消耗一次。每个请求恰好一次，
        既不重复计数，也不会「先发 100 再 429」。
        """
        # handle_expect_100 在 super().parse_request() 内部运行，此时我们
        # 的 parse_request 钩子尚未执行：补齐记账/rid，让拒绝也进
        # metrics 与结构化访问日志。
        self._start_request()
        srv = self.server
        if getattr(self, "headers", None) is not None:
            self._late_init()
        r = self._expect_reject_reason()
        if r is not None:
            self.close_connection = True
            self._rid = getattr(self, "_fallback_rid", None)
            # 预检拒绝后标准库直接 return，不调用 do_*，因此 _gate
            # 不会运行：这些请求本该和 send_error / parse_request 早退
            # 一样过一遍限流兜底。实测 --rate-limit 2 下连发 5 个
            #「Expect + 重复 CL / 错误 CT / 超大 CL / 错误 Bearer」
            # 全是 400/401，一次 429 都没有，等于又一条限流绕过的口子。
            g = check_error_path(
                srv.limiter, getattr(self, "headers", None),
                self.client_address[0], srv.trust_proxy,
                srv.trusted_hops, srv.draining)
            if g:
                if g[2]:
                    self._extra_headers["Retry-After"] = g[2]
                self._err(g[1], g[0])
            else:
                self._err(r[1], r[0])
            return False
        # 预检通过也必须现在就限流：否则服务端先发 100 Continue
        # 承诺接收 body，客户端上传完才在 _gate 里收到 429（实测
        # --rate-limit 2 下第 3 个合法 Expect 就是 100 + 429），
        # 白白浪费最多 1 MiB 上行与一次连接，同样违反 §5.1.1。
        # 这里消耗的那一次额度由 _expect_rate_checked 告诉 _gate
        # 不要再扣，保证每个请求恰好一次。
        g = check_error_path(
            srv.limiter, getattr(self, "headers", None),
            self.client_address[0], srv.trust_proxy,
            srv.trusted_hops, False)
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
        srv = self.server
        try:
            n = check_framing(self.headers,
                              getattr(self, "request_version", None))
        except BodyError as e:
            return (400, str(e))
        path = getattr(self, "path", "/").split("?", 1)[0].rstrip("/") or "/"
        if srv.draining and path not in HEALTH_PATHS:
            return (503, "服务正在排空，请稍后重试")
        if srv.api_key and path not in HEALTH_PATHS and not _auth_ok(
                self.headers.get("Authorization", ""), srv.api_key):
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
        g = check_error_path(
            self.server.limiter, getattr(self, "headers", None),
            self.client_address[0], self.server.trust_proxy,
            self.server.trusted_hops, self.server.draining)
        if g:
            if g[2]:
                self._extra_headers["Retry-After"] = g[2]
            self._err(g[1], g[0])
        else:
            self._err(msg, code)

    def parse_request(self):
        ok = super().parse_request()
        # raw_requestline 非空才算读到一个请求；EOF 只是连接关闭
        if getattr(self, "raw_requestline", b""):
            self._start_request()
            if ok:
                self._late_init()
                # 标准库对两词请求行（GET /path，无版本）默认按
                # HTTP/0.9 处理：send_response_only() 不发状态行，
                # 实测 GET /live 直接回一段裸 JSON，客户端无法解析。
                # 本服务只声明 HTTP/1.1，明确拒绝并带状态行断连。
                if self.request_version == "HTTP/0.9":
                    self.request_version = self.protocol_version
                    self.close_connection = True
                    self._early_error(
                        "不支持 HTTP/0.9，需要 HTTP/1.1 请求行", 505)
                    return False
                # 请求定界头必须全局一致：重复 CL/TE、CL+TE 歧义、
                # HTTP/1.1 缺 Host 都是代理与服务端解释不一致的走私面。
                # 在 parse_request 阶段就拒绝，且强制断连（body 未消费）。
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
        """parse_request 成功后补齐 method/path 与上游 request id。"""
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
        if getattr(self, "_internal_probe", False):
            return              # 内部调用不占用业务 request id 命名空间
        if upstream:
            self._rid = upstream
        elif self._log_path == "/v1/chat/completions":
            self._rid = "chatcmpl-" + self._fallback_rid.split("-", 1)[-1]

    def handle_one_request(self):
        """覆盖标准库：keep-alive 连接上每个请求都完整记账。

        标准库 finish() 只在整条连接关闭时调用一次，而 HTTP/1.1
        keep-alive 会在同一连接上跑多个请求。之前把 end_request 放在
        finish() 里，导致 in_flight 单调累加永不归零（进而让 SIGTERM
        排空死等到超时）。这里按请求粒度配对 _begin / _finish_one。
        """
        self._begin()
        try:
            super().handle_one_request()
        except socket.timeout:
            # 空闲连接（请求行没读完 / keep-alive 一直不发新请求）到期。
            # 这不是一个 HTTP 请求，不能计入 requests/errors，也不能
            # 让 socketserver.handle_error 打一屏 traceback。
            self.close_connection = True
        finally:
            self._finish_one()

    def _finish_one(self):
        if not getattr(self, "_active", False):
            return
        self._active = False
        self._begun = False
        srv = self.server
        dur = (time.perf_counter() - self._t0) * 1000
        tokens = getattr(self, "_tokens", 0)
        if getattr(self, "_declared_body", False) and not getattr(
                self, "_body_consumed", True):
            # 任何分支提前返回（鉴权/限流/排空/未知方法/参数错误）
            # 都会留下未读 body；统一在这里断连，防止下一次解析错位。
            self.close_connection = True
        if getattr(self, "_internal_probe", False):
            # master 的探活/聚合：worker 侧完全不计入业务指标，
            # 否则 supervisor 每 0.5s × N 的请求会把 requests 与
            # 延迟分位彻底灌水（实测 6s 静置每 worker 净增 12）。
            return
        srv.end_request()
        # 延迟分位只统计生成类请求；探活、抓取、管理端点与
        # 401/404/429 仍计入 requests（保持 error_rate 分母为总 HTTP
        # 请求数），但绝不混进延迟样本——K8s 高频探活的亚毫秒样本
        # 会把业务 p50/p95 稀释到失去意义。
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
        # 客户端主动取消的请求耗时取决于「它何时断开」，不是服务端
        # 生成能力：混入分位会把 p50/p95 拉低（实测池模式 5 个正常
        # 64-token 请求后 p50=52ms，5 个取消请求进来变成 7.9ms）。
        # token 仍单独如实计入，requests 分母口径也不变。
        srv.note_tokens(tokens)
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
            srv.record_latency(dur)
        srv.access_log.log(
            method=(getattr(self, "_method", None)
                    or getattr(self, "command", None) or "-"),
            path=path,
            status=getattr(self, "_status", None) or 0,
            duration_ms=dur, request_id=getattr(self, "_rid", None),
            tokens=tokens,
            cancelled=bool(getattr(self, "_cancelled", False)),
            error=getattr(self, "_log_error", None),
            client_ip=resolve_client_ip(
                getattr(self, "headers", None),
                self.client_address[0],
                srv.trust_proxy, srv.trusted_hops))

    def log_request(self, code="-", size="-"):
        """send_response 的标准钩子：所有响应路径（含 SSE / OPTIONS）都过。"""
        try:
            self._status = int(code)
        except (TypeError, ValueError):
            self._status = code
        if getattr(self.server, "verbose", False):
            super().log_request(code, size)

    # ---------------- 护栏 ----------------
    def _gate(self, path, require_auth=True):
        """返回 None 表示放行，否则返回 (code, message)。

        ``require_auth=False`` 仅供 CORS 预检（OPTIONS）使用：浏览器
        预检请求按规范不携带 Authorization，若要求鉴权会让跨域调用
        全部失败；限流与排空检查仍照常生效。
        """
        srv = self.server
        key = srv.api_key
        # 排空期：探活/抓取仍可访问（/ready 会报 503 摘流量），
        # 新业务请求快速失败，让在途请求独占资源尽快跑完。
        if srv.draining and path not in HEALTH_PATHS:
            return (503, "服务正在排空，请稍后重试")
        # 限流必须在鉴权之前，与池 _gate_common（st.gate 先于 auth）
        # 同序。实测漂移：--api-key SEC --rate-limit 2 下连发 3 个无
        # 凭证 POST，单进程是 401/401/401 且完全不消耗额度（鉴权先行
        # 直接 return），随后 3 个带凭证请求仍拿到 200/200/429；池是
        # 401/401/429，额度被无凭证请求消耗。单进程等于对未认证洪泛
        # 完全不限流，攻击者可无限打 401（解析、计数、访问日志全照跑）。
        # 探活不消耗限流额度（生产惯例），否则健康检查会先把自己挡掉
        if path not in HEALTH_PATHS and not getattr(
                self, "_expect_rate_checked", False):
            ip = resolve_client_ip(
                self.headers, self.client_address[0],
                srv.trust_proxy, srv.trusted_hops)
            ok, retry_after = srv.limiter.check(ip)
            if not ok:
                self._extra_headers["Retry-After"] = str(retry_after)
                return (429, "速率超限（每 IP 每分钟）")
        if require_auth and key and path not in HEALTH_PATHS:
            auth = self.headers.get("Authorization", "")
            if not _auth_ok(auth, key):
                return (401, "需要 Authorization: Bearer <api-key>")
        return None

    def _acquire(self):
        srv = self.server
        if srv.sem is None:
            return True
        return srv.sem.acquire(blocking=False)

    def _release(self):
        if self.server.sem is not None:
            self.server.sem.release()

    def _peer_closed(self):
        """非阻塞窥探客户端 socket：对端 FIN 时立即返回 True。

        仅靠 wfile.write 的 BrokenPipeError 不够——内核发送缓冲会把已
        关闭连接的前若干次写全部收下，等 RST 抵达时 generator 可能已经
        跑完 n 个 token（幽灵生成）。MSG_PEEK 不消费数据、不阻塞，
        返回 b'' 即表示对端已 orderly shutdown。
        """
        return peer_fin(self.connection)

    def _record(self, wall_ms, tokens=0):
        # 延迟与 token 统一在 finish() -> end_request() 里累计，避免重复
        # 计数；这里只把本次实际发出的 token 数交给访问日志/指标。
        # tokens 必须包含 SSE 流式实际发出的 token，否则 total_tokens
        # 会把整个流式接口漏掉（此前 _stream 只返回 bool，这里恒为 0）。
        self._tokens = tokens

    # ---------------- 路由 ----------------
    def do_OPTIONS(self):
        p = self.path.split("?")[0].rstrip("/") or "/"
        # 预检免鉴权（不携带凭证），但限流与排空必须生效，否则
        # OPTIONS 同样可以无限绕过速率限制。
        g = self._gate(p, require_auth=False)
        if g:
            self._err(g[1], g[0]); return
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        p = self.path.split("?")[0].rstrip("/") or "/"
        g = self._gate(p)
        if g:
            self._err(g[1], g[0]); return
        m = self.server.model
        snap = self.server.metrics_snapshot()
        if p == "/metrics":
            # Prometheus / OTel Collector 抓取端点（纯文本 exposition）
            body = render_prometheus(snap).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", PROM_CONTENT_TYPE)
                self.send_header("Content-Length", str(len(body)))
                self._cors()
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True
            return
        if p == "/live":
            # liveness 只表示进程还能响应；不因下游降级而触发重启
            self._json({"status": "alive"})
            return
        if p == "/ready":
            ok = bool(self.server.ready())
            if not ok:
                self._note_error()   # 5xx 口径与其余端点一致
            self._json(
                {"status": "ready" if ok else "not_ready",
                 "ready": ok,
                 "checks": {"model": self.server.model is not None,
                            "draining": bool(snap["draining"])},
                 "workers_alive": snap["workers_alive"],
                 "workers_total": snap["workers_total"]},
                200 if ok else 503)
            return
        if p in ("/v1/health", "/health", "/"):
            h = m.health()
            db = self.server.dynamic_batch
            h["scheduler"] = self.server.scheduler_kind
            h["dynamic_batch"] = db.stats() if db is not None else {
                "enabled": False, "scheduler": "off"}
            # 生产探针所需的就绪/容量字段
            h["ready"] = bool(self.server.ready())
            h["in_flight"] = snap["requests_in_flight"]
            h["in_flight_peak"] = snap["requests_in_flight_peak"]
            h["workers_alive"] = snap["workers_alive"]
            h["workers_total"] = snap["workers_total"]
            self._json(h)
        elif p == "/v1/models":
            h = m.health()
            self._json({"object": "list", "data": [{
                "id": h["model_type"], "object": "model",
                "owned_by": "activamoe", "backend": h["backend"],
                "engine_version": h["version"],
                "license": h["license"],
                "params": h["params"]}]})
        elif p == "/v1/stats":
            reqs, errors = self.server.counters()
            self._json({"uptime_s": round(time.time()
                                         - self.server.started, 1),
                        "requests": reqs,
                        "errors": errors,
                        "store": m.store.snapshot()})
        elif p == "/v1/metrics":
            reqs, errors = self.server.counters()
            self._json({
                "uptime_s": round(time.time()
                                  - self.server.started, 1),
                "requests": reqs,
                "errors": errors,
                "error_rate": round(errors / max(reqs, 1), 4),
                "total_tokens": snap["tokens_total"],
                "latency_ms": {k: v for k, v in
                               snap["latency_ms"].items()
                               if k != "sum_ms"},
                "in_flight": snap["requests_in_flight"],
                "in_flight_peak": snap["requests_in_flight_peak"],
                "ready": bool(snap["ready"]),
                "draining": bool(snap["draining"]),
                "cancelled": snap["cancelled_total"],
                "workers_alive": snap["workers_alive"],
                "workers_total": snap["workers_total"],
                "store": m.store.snapshot(),
                "dynamic_batch": (
                    self.server.dynamic_batch.stats()
                    if self.server.dynamic_batch is not None
                    else {"enabled": False}),
                "rate_limit": snap["rate_limit"],
            })
        elif p == "/v1/sessions":
            self._json({"object": "list", "data": m.list_sessions(),
                        "limit": m.session_limit,
                        "ttl_s": m.session_ttl})
        else:
            self._err(f"未知路径 {p}", 404)

    def do_DELETE(self):
        p = self.path.split("?")[0].rstrip("/")
        g = self._gate(p)
        if g:
            self._err(g[1], g[0]); return
        if p.startswith("/v1/sessions/"):
            sid = p.rsplit("/", 1)[-1]
            deleted = self.server.model.close_session(sid)
            if not deleted:
                self._err(f"会话不存在或已过期: {sid}", 404)
                return
            self._json({"deleted": True, "session_id": sid})
        else:
            self._err(f"未知路径 {p}", 404)

    def _batch_sse(self, prompts, n, sp, seeds, m):
        """批量流式：每个 decode 步推一个事件，含该步所有请求的 token。"""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.close_connection = True
        self._cors()
        self.end_headers()
        steps = [0]
        emitted = [0]

        def on_step(t, nxts):
            if self._peer_closed():
                raise ConnectionResetError("client disconnected")
            steps[0] += 1
            emitted[0] += len(nxts)
            payload = json.dumps({
                "object": "batch.chunk", "step": t,
                "tokens": [int(x) for x in nxts]},
                ensure_ascii=False)
            self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
            self.wfile.flush()

        try:
            br = self.server.batch_engine.batch_generate(
                prompts, n, sp, sp.seed, seeds=seeds, on_step=on_step)
            tail = json.dumps({
                "done": True, "steps": steps[0],
                "batch": {k: v for k, v in br.stats.items()
                          if k not in ("expert_gemms",)},
                "texts": [x.text for x in br.results]},
                ensure_ascii=False)
            self.wfile.write(f"data: {tail}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return True, emitted[0]
        except (BrokenPipeError, ConnectionResetError):
            self.server.note_cancelled()
            self._cancelled = True
            return False, emitted[0]
        except Exception as e:
            if getattr(self.server, "verbose", False):
                print(f"[activamoe] 批量流式生成失败: {e!r}",
                      file=sys.stderr, flush=True)
            self._note_error()
            # 与 _stream 同口径：SSE 响应头已是 200，失败只能靠
            # 200 里的 error 事件表达；访问日志与延迟分位必须按
            # 实际结果标记，否则 errors_total 涨了却查不到日志行，
            # 且 0.x ms 的失败会混进业务延迟分位。
            self._status = 500
            self._log_error = "批量流式生成失败"
            try:
                self.wfile.write(("data: " + json.dumps(
                    {"error": "批量流式生成失败"}, ensure_ascii=False)
                    + "\n\n").encode("utf-8"))
                self.wfile.flush()
            except OSError:
                pass
            return False, emitted[0]

    def _completion(self, m, p, prompt, g2, sid=None, rid=None,
                    prompt_tokens=None):
        n_out = len(g2.tokens)
        usage = {"prompt_chars": len(prompt),
                 "completion_tokens": n_out}
        if prompt_tokens is not None:
            usage["prompt_tokens"] = prompt_tokens
            usage["total_tokens"] = prompt_tokens + n_out
        out = {"id": rid or f"gen-{self.server.counters()[0]}",
               "object": ("chat.completion" if p ==
                          "/v1/chat/completions"
                          else "text_completion"),
               "created": int(time.time()),
               "model": m.config.model_type,
               "usage": usage,
               "stats": g2.stats}
        reason = getattr(g2, "finish_reason", "length")
        if p == "/v1/chat/completions":
            out["choices"] = [{"index": 0,
                               "message": {"role": "assistant",
                                           "content": g2.text},
                               "finish_reason": reason}]
        else:
            out["choices"] = [{"text": g2.text, "index": 0,
                               "finish_reason": reason}]
        out["finish_reason"] = reason
        if p == "/v1/generate":
            out.update({"text": g2.text, "tokens": g2.tokens})
            if sid:
                out["session_id"] = sid
        self._json(out)

    def do_POST(self):
        p = self.path.split("?")[0].rstrip("/")
        rid = self._rid
        g = self._gate(p)
        if g:
            self._err(g[1], g[0]); return
        if p not in GENERATE_PATHS + ("/v1/sessions",):
            self._err(f"未知路径 {p}", 404)
            return
        if not self._acquire():
            self._err("并发上限已满，请稍后重试", 429)
            return
        t0 = time.perf_counter()
        tokens = 0
        try:
            if p == "/v1/sessions":
                try:
                    req = self._body()
                    seed = _int_field(req, "seed", 0, 0, MAX_SEED)
                except UnsupportedMediaType as e:
                    self._err(e, 415); return
                except ValueError as e:
                    self._err(f"参数非法: {e}", 400); return
                sid = self.server.model.create_session(seed=seed)
                self._json({"session_id": sid, "object": "session"})
                return
            try:
                req = self._body()
            except UnsupportedMediaType as e:
                self._err(e, 415); return
            except ValueError as e:
                self._err(e, 400); return

            # ---- MoE 分组专家批推理 ----
            if p == "/v1/batch_generate":
                prompts = req.get("prompts")
                if not isinstance(prompts, list) or not prompts:
                    self._err("prompts 必须是非空数组", 400); return
                if len(prompts) > MAX_BATCH:
                    self._err(f"batch 上限 {MAX_BATCH}", 400); return
                if not all(isinstance(x, str) for x in prompts):
                    self._err("prompts 元素必须是字符串", 400); return
                try:
                    bn = _int_field(req, "max_new_tokens", 16, 1,
                                    MAX_NEW_TOKENS, aliases=("max_tokens",))
                    bsp = SamplingParams.from_dict(req, strict=True)
                    bsp.seed = _int_field(req, "seed", 0, 0, MAX_SEED)
                    bstrict = _bool_field(req, "strict")
                    bstream = _bool_field(req, "stream")
                    _bool_field(req, "split")  # 池模式用 truthy 触发拆分
                    bstop = StopCondition.from_dict(
                        req, self.server.model.config)
                    bseeds = req.get("seeds")
                    if bseeds is not None:
                        if (not isinstance(bseeds, list)
                                or len(bseeds) != len(prompts)):
                            self._err("seeds 必须是与 prompts 等长的数组",
                                      400); return
                        bseeds = [_int_field({"seed": x}, "seed", 0, 0,
                                             MAX_SEED) for x in bseeds]
                except (TypeError, ValueError) as e:
                    self._err(f"参数非法: {e}", 400); return
                if bstream and bstrict:
                    self._err("strict 与 stream 互斥", 400); return
                if bstream:
                    if not bstop.empty:
                        self._err(
                            "批量流式不支持停止条件，请用 /v1/generate",
                            400); return
                    _, tokens = self._batch_sse(
                        prompts, bn, bsp, bseeds, self.server.model)
                    return
                try:
                    br = self.server.batch_engine.batch_generate(
                        prompts, bn, bsp, bsp.seed,
                        strict=bstrict, seeds=bseeds, stop=bstop)
                except ValueError as e:
                    self._err(e, 400); return
                except Exception as e:
                    self._server_error("批生成失败", e); return
                tokens = sum(len(x.tokens) for x in br.results)
                self._json({
                    "object": "batch.completion",
                    "model": self.server.model.config.model_type,
                    "batch": br.stats,
                    "usage": {"prompts": len(prompts),
                              "completion_tokens": tokens},
                    "results": [{"text": x.text, "tokens": x.tokens,
                                 "prompt": x.prompt, "stats": x.stats,
                                 "finish_reason": x.finish_reason}
                                for x in br.results],
                })
                return

            # chat 风格：messages -> prompt
            if p == "/v1/chat/completions":
                msgs = req.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    self._err("messages 必须是非空数组", 400); return
                chunks = []
                for x in msgs:
                    if not isinstance(x, dict):
                        self._err("message 必须是对象", 400); return
                    role = x.get("role", "user")
                    content = x.get("content", "")
                    # 未校验时 dict/list 会被 f-string 悄悄 str() 化，
                    # 混进 prompt 还返回 200，客户端完全看不到类型错误
                    if not isinstance(role, str) or \
                            not isinstance(content, str):
                        self._err("message 的 role/content 必须是字符串",
                                  400); return
                    chunks.append(f"{role}: {content}")
                prompt = "\n".join(chunks) + "\nassistant: "
            else:
                prompt = req.get("prompt", "")

            if not isinstance(prompt, str):
                self._err("prompt 必须是字符串", 400); return
            try:
                n = _int_field(req, "max_new_tokens", 16, 1,
                               MAX_NEW_TOKENS, aliases=("max_tokens",))
                seed = _int_field(req, "seed", 0, 0, MAX_SEED)
                sp = SamplingParams.from_dict(req, strict=True)
                sp.seed = seed
                stream = _bool_field(req, "stream")
                strict_flag = _bool_field(req, "strict")
                stop_cond = StopCondition.from_dict(
                    req, self.server.model.config)
            except (TypeError, ValueError) as e:
                self._err(f"参数非法: {e}", 400); return
            if stream and stop_cond.stop_strings:
                # SSE 已发出的 piece 无法撤回，文本 stop 只在非流式精确生效
                self._err("流式不支持 stop 字符串，请用 eos_token_id", 400)
                return
            sid = req.get("session_id")
            if sid is not None and (not isinstance(sid, str) or not sid):
                # 空串之前因 `if sid:` 为假被静默当成无状态请求，
                # 客户端以为开了会话其实没有
                self._err("session_id 必须是非空字符串", 400); return
            m = self.server.model

            if sid:
                try:
                    m._get_session(sid)
                except KeyError as e:
                    # KeyError 的 str() 会带一层引号，别把它当文案发回
                    self._err(e.args[0] if e.args
                              else "会话不存在或已过期", 404); return

            # ---- 透明自动攒批：仅无状态 / 非流式 / 非会话 / 非 strict ----
            # 带停止条件的请求必须走逐请求路径，否则攒批器会静默忽略它
            db = self.server.dynamic_batch
            if (db is not None and not stream and not sid
                    and not strict_flag and stop_cond.empty):
                try:
                    g2 = db.submit(prompt, n, sp, seed)
                except Exception as e:
                    if getattr(self.server, "verbose", False):
                        print(f"[activamoe] 攒批降级: {e!r}",
                              file=sys.stderr, flush=True)
                    g2 = None          # 攒批失败静默降级到逐请求
                if g2 is not None:
                    tokens = len(g2.tokens)
                    self._completion(m, p, prompt, g2, sid, rid,
                                     len(m._ctx(prompt, n)))
                    return

            if stream:
                _, tokens = self._stream(m, prompt, n, sp, seed, sid,
                                         stop_cond)
            else:
                try:
                    g2 = (m.session_generate(sid, prompt, n, sp,
                                             stop=stop_cond) if sid
                          else m.generate(prompt, max_new_tokens=n,
                                          sampling=sp, stop=stop_cond))
                except Exception as e:
                    self._server_error("生成失败", e); return
                tokens = len(g2.tokens)
                ptok = (max(1, len(m.encode(prompt))) if sid
                        else len(m._ctx(prompt, n)))
                self._completion(m, p, prompt, g2, sid, rid, ptok)
        finally:
            self._record((time.perf_counter() - t0) * 1000, tokens)
            self._release()

    def _stream(self, m, prompt, n, sp, seed, sid, stop=None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        # nginx 默认 proxy_buffering on 会把 SSE 攒成一次性响应：客户端
        # 看不到逐 token 流，服务端的断连探测也因网关保持连接而失效。
        # 这是反代事实标准头；池 _pipe 会原样透传给 master。
        self.send_header("X-Accel-Buffering", "no")
        # 无 Content-Length 时用连接关闭界定消息体，否则客户端一直等 EOF
        self.send_header("Connection", "close")
        self.close_connection = True
        self._cors()
        self.end_headers()
        emitted = 0
        it = None
        try:
            it, done = (m.session_stream(sid, prompt, n, sp, stop=stop)
                        if sid else m.stream_generate(
                            prompt, n, sampling=sp, stop=stop))
            for ch in it:
                if self._peer_closed():
                    self.server.note_cancelled()
                    self._cancelled = True
                    return False, emitted
                payload = json.dumps(ch.to_dict(), ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
                emitted += 1
            stats = done()
            tail = json.dumps({"done": True, "stats": stats,
                               "finish_reason": stats.get("finish_reason",
                                                          "length")},
                              ensure_ascii=False)
            self.wfile.write(f"data: {tail}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return True, emitted
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            # 客户端断连 / 完全不读导致写超时：计为「取消」，不是服务端
            # 错误（连接空闲超时开启后 wfile.write 也可能抛 timeout）。
            # 已发出的 token 仍要计入 total_tokens。
            self.server.note_cancelled()
            self._cancelled = True
            return False, emitted
        except Exception as e:
            if getattr(self.server, "verbose", False):
                print(f"[activamoe] 流式生成失败: {e!r}",
                      file=sys.stderr, flush=True)
            self._note_error()
            # SSE 响应头已经是 200，但生成确实失败了：若访问日志仍记
            # status=200/level=info，errors_total 涨了却查不到对应行，
            # 排障时对不上。用 500 + error 标记实际结果（HTTP 层面的
            # 200 是 SSE 协议要求，不改变）。
            self._status = 500
            self._log_error = "流式生成失败"
            try:
                self.wfile.write(("data: " + json.dumps(
                    {"error": "流式生成失败"}, ensure_ascii=False)
                    + "\n\n").encode("utf-8"))
                self.wfile.flush()
            except OSError:
                pass
            return False, 0
        finally:
            # 显式 close，不依赖 GC：session_stream 的 generator 用
            # `with sess["lock"]` 包住整个迭代，断连/异常时若只丢引用，
            # 锁要等到解释器回收 generator 才释放（非 CPython 上可能
            # 长期不释放），同会话的下一个请求就会一直阻塞。
            if it is not None:
                try:
                    it.close()
                except Exception:
                    pass


class ActivaMoEServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, model: ActivaMoE, verbose=False,
                 api_key=None, rate_limit=0, max_concurrency=0,
                 dynamic_batch=True, batch_window_ms=4.0,
                 batch_max=32, scheduler="dynamic",
                 join_window_ms=2.0,
                 session_ttl=600.0, session_limit=64,
                 log_json=False, shutdown_timeout=30.0,
                 trust_proxy=False, trusted_hops=1,
                 connection_timeout=DEFAULT_CONNECTION_TIMEOUT):
        super().__init__(addr, _Handler)
        from .batch import BatchEngine
        from .dynamic import DynamicBatcher
        from .continuous import ContinuousScheduler
        assert scheduler in ("dynamic", "continuous", "off"), scheduler
        if session_ttl <= 0 or session_limit < 1:
            raise ValueError("session_ttl 必须 > 0 且 session_limit 必须 >= 1")
        # 让 /v1/sessions 报出的 ttl_s / limit 与真实行为一致
        model.session_ttl = float(session_ttl)
        model.session_limit = int(session_limit)
        self.model = model
        self.batch_engine = BatchEngine(model)
        self.scheduler_kind = scheduler
        # dynamic_batch 作为统一字段名保留（三种模式都通过它 submit）
        if scheduler == "continuous":
            self.dynamic_batch = ContinuousScheduler(
                model, max_batch=batch_max,
                join_window_ms=join_window_ms)
        elif scheduler == "dynamic" and dynamic_batch:
            # 攒批器用独立 BatchEngine，避免与显式 batch 接口的 stats 互串
            self.dynamic_batch = DynamicBatcher(
                self._dyn_runner, batch_window_ms, batch_max)
        else:
            self.dynamic_batch = None
        self.started = time.time()
        self.trust_proxy = bool(trust_proxy)
        self.trusted_hops = int(trusted_hops)
        self.internal_token = os.environ.get(INTERNAL_TOKEN_ENV, "")
        self.n_requests = 0
        self.n_errors = 0
        self.n_cancelled = 0
        self.draining = False
        self.shutdown_timeout = float(shutdown_timeout)
        self.connection_timeout = float(connection_timeout)
        # 之前响应 id 取自 ``n_requests`` 的当前值，并发下 24 个请求只
        # 有 12 个不同 id；计数也是无锁的 += 。统一收进 counter_lock。
        self.counter_lock = threading.Lock()
        self._request_seq = itertools.count(1)
        self.verbose = verbose
        self.api_key = api_key
        self.rate_limit = int(rate_limit)
        self.max_concurrency = int(max_concurrency)
        self.sem = (threading.BoundedSemaphore(max_concurrency)
                    if max_concurrency > 0 else None)
        # 单进程/池共用的 LRU 滑动窗口限流器，自带锁与空闲回收
        self.limiter = SlidingWindowLimiter(rate_limit)
        self.metrics_lock = threading.Lock()
        self.latencies = deque(maxlen=4000)
        self.total_tokens = 0
        # 只统计最近 4000 个生成请求样本的和：Prometheus summary 的
        # _sum/_count 必须同属一个窗口，否则长期运行后平均延迟会
        # 被历史累计值无限放大（实测 20 万次 x 10ms 报 500ms）。
        self.latency_window_sum_ms = 0.0
        self.in_flight = 0
        self.in_flight_peak = 0
        self.access_log = JsonAccessLogger(log_json)

    def begin_request(self, chat: bool = False, internal: bool = False):
        """每个 HTTP 请求开头调用：原子分配序号/唯一 id 并累计请求数。

        分母用总请求数，401/404/429 才能进入 error_rate 而不是算出 >1。
        in_flight 是容量耗尽的主要信号（比 CPU/GPU 利用率更可信）。
        internal=True（master 内部探活/聚合）不占任何业务计数。
        """
        if internal:
            return "internal"
        with self.counter_lock:
            seq = next(self._request_seq)
            self.n_requests += 1
            self.in_flight += 1
            self.in_flight_peak = max(self.in_flight_peak,
                                      self.in_flight)
        prefix = "chatcmpl-" if chat else "gen-"
        return f"{prefix}{seq}"

    # 兼容旧调用名
    note_request = begin_request

    def note_tokens(self, tokens):
        """独立累加已发出的 token：取消请求也要如实计入 total_tokens。"""
        if tokens:
            with self.metrics_lock:
                self.total_tokens += tokens

    def record_latency(self, wall_ms, tokens=0):
        """在响应写完的 finally 里调用，保证下游抓取指标时已入账。

        只应由「完整完成且未被取消」的生成请求调用；tokens 参数保留
        兼容旧的直接调用，主链路统一走 note_tokens，避免重复累加。
        """
        with self.metrics_lock:
            if len(self.latencies) == self.latencies.maxlen:
                self.latency_window_sum_ms -= self.latencies[0]
            self.latencies.append(wall_ms)
            self.latency_window_sum_ms += wall_ms
            self.total_tokens += tokens

    def end_request(self):
        """finish() 里调用：只收在途计数（异常/断连路径也必达）。"""
        with self.counter_lock:
            self.in_flight = max(0, self.in_flight - 1)

    def note_cancelled(self):
        with self.counter_lock:
            self.n_cancelled += 1

    def counters(self):
        with self.counter_lock:
            return self.n_requests, self.n_errors

    def drain(self, timeout=None):
        """SIGTERM 排空：先停止接新请求，等在途请求跑完再关服务。

        daemon_threads=True 会让进程退出时直接杀掉在途线程；排空期间
        /ready 返回 503（编排层摘流量）、新业务请求返回 503，已在途的
        生成可以正常完成。超时后不再死等，避免卡住容器停机流程。
        """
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
        """单进程：模型已加载即 ready；调度器停止则明确不可承接流量。"""
        if self.draining:
            return False
        db = getattr(self, "dynamic_batch", None)
        if db is not None and hasattr(db, "_stop") and db._stop:
            return False
        return self.model is not None

    def metrics_snapshot(self):
        """供 /metrics（Prometheus）与 /v1/metrics（JSON）共用的口径。"""
        reqs, errors = self.counters()
        with self.counter_lock:
            inflight, peak = self.in_flight, self.in_flight_peak
            cancelled = self.n_cancelled
            draining = self.draining
        with self.metrics_lock:
            lat = list(self.latencies)
            total_tokens = self.total_tokens
            lat_sum = self.latency_window_sum_ms
        db = self.dynamic_batch
        waiting = 0
        if db is not None:
            try:
                st = db.stats()
                waiting = int(st.get("requests", 0)) - int(
                    st.get("completed", st.get("groups", 0)))
            except Exception:
                pass
        snap = {
            "ready": int(self.ready()),
            "draining": int(draining),
            "cancelled_total": cancelled,
            "requests_total": reqs,
            "errors_total": errors,
            "tokens_total": total_tokens,
            "uptime_seconds": round(time.time() - self.started, 3),
            "requests_in_flight": inflight,
            "requests_in_flight_peak": peak,
            "workers_total": 1,
            "workers_alive": 1 if self.model is not None else 0,
            # 与池模式保持同一套指标键：Prometheus 告警规则不该因为
            # 部署形态（单进程 / --workers）不同而变成 no-data。
            "workers_responsive": 1 if self.model is not None else 0,
            "sid_bindings": 0,
            "worker_restarts_total": 0,
            "worker_restart_failures_total": 0,
            # 单进程没有聚合查询，恒 0；保留此键让两种部署形态的
            # Prometheus 指标形状一致，同一套告警规则都能命中。
            "aggregation_unavailable_total": 0,
            "scheduler_tasks_waiting": max(0, waiting),
            "latency_ms": {
                "count": len(lat),
                "p50": _percentile(lat, .50),
                "p95": _percentile(lat, .95),
                "p99": _percentile(lat, .99),
                "max": round(max(lat), 2) if lat else None,
                "sum_ms": round(lat_sum, 3),
            },
            "rate_limit": self.limiter.stats(),
        }
        return snap

    def shutdown(self):
        """先停调度器再关服务。

        之前 SIGTERM 只调 ``srv.shutdown()``，DynamicBatcher /
        ContinuousScheduler 的 daemon 线程会一直活到进程退出；嵌入式
        （``serve(blocking=False)``）用法会留下线程与在途任务。stop()
        会唤醒等待攒批结果的请求，让它们降级到逐请求路径。
        """
        self.drain()
        db = getattr(self, "dynamic_batch", None)
        if db is not None and hasattr(db, "stop"):
            try:
                db.stop()
            except Exception as e:
                if getattr(self, "verbose", False):
                    print(f"[activamoe] 调度器停止异常: {e!r}",
                          file=sys.stderr, flush=True)
        super().shutdown()

    def _dyn_runner(self, prompts, n, sp, seeds):
        from .batch import BatchEngine
        if not hasattr(self, "_dyn_engine"):
            self._dyn_engine = BatchEngine(self.model)
        return list(self._dyn_engine.batch_generate(
            prompts, n, sp, sp.seed, seeds=seeds).results)


def serve(model: ActivaMoE, host="127.0.0.1", port=8080,
          verbose=False, blocking=True, api_key=None,
          rate_limit=0, max_concurrency=0,
          dynamic_batch=True, batch_window_ms=4.0, batch_max=32,
          scheduler="dynamic", join_window_ms=2.0,
          session_ttl=600.0, session_limit=64, log_json=False,
          shutdown_timeout=30.0, trust_proxy=False, trusted_hops=1,
          connection_timeout=DEFAULT_CONNECTION_TIMEOUT):
    srv = ActivaMoEServer((host, port), model, verbose=verbose,
                          api_key=api_key, rate_limit=rate_limit,
                          max_concurrency=max_concurrency,
                          dynamic_batch=dynamic_batch,
                          batch_window_ms=batch_window_ms,
                          batch_max=batch_max, scheduler=scheduler,
                          join_window_ms=join_window_ms,
                          session_ttl=session_ttl,
                          session_limit=session_limit,
                          log_json=log_json,
                          shutdown_timeout=shutdown_timeout,
                          trust_proxy=trust_proxy,
                          trusted_hops=trusted_hops,
                          connection_timeout=connection_timeout)

    def _stop(signum, frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _stop)
        except (ValueError, OSError):
            pass
    if verbose:
        h = model.health()
        print(f"ActivaMoE 服务已启动 http://{host}:{port}  "
              f"backend={h['backend']} budget={h['budget_mib']} MiB  "
              f"auth={'on' if api_key else 'off'} "
              f"rate={rate_limit}/min conc={max_concurrency or 'unlimited'} "
              f"scheduler={scheduler} "
              f"{f'({batch_window_ms}ms)' if scheduler == 'dynamic' else ''}")
    if blocking:
        try:
            srv.serve_forever(poll_interval=0.2)
        finally:
            srv.server_close()
        return srv
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv
