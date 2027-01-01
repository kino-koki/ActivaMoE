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

import json
import math
import signal
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .runtime import ActivaMoE
from .sampling import SamplingParams
from .stops import StopCondition

GENERATE_PATHS = ("/v1/generate", "/v1/completions",
                  "/v1/chat/completions", "/v1/batch_generate")
MAX_BATCH = 64
MAX_NEW_TOKENS = 1024
MAX_SEED = 2**31 - 1
# 探活别名统一免鉴权、免限流（文档一直承诺 "health 免检"）
HEALTH_PATHS = ("/v1/health", "/health", "/")


def _percentile(vals, q):
    if not vals:
        return None
    a = sorted(vals)
    i = min(len(a) - 1, int(round(q * (len(a) - 1))))
    return round(a[i], 2)


def _int_field(req, name, default, lo, hi, aliases=()):
    """解析请求里的整数字段：非法值抛 ValueError（HTTP 层转成 400）。

    以前用 ``max(1, min(int(...), 1024))`` 静默钳制，``max_new_tokens=-3``
    会返回 200 且生成 1 个 token，``seed=-1`` 更是漏到 500。统一在这里
    拒绝越界、非整数小数、布尔与非有限值。
    """
    raw = req.get(name)
    if raw is None:
        for a in aliases:
            raw = req.get(a)
            if raw is not None:
                break
    if raw is None:
        raw = default
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError(f"{name} 必须是整数（当前 {raw!r}）")
    try:
        v = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须是整数（当前 {raw!r}）") from None
    if isinstance(raw, float):
        if not math.isfinite(raw) or raw != v:
            raise ValueError(f"{name} 必须是整数（当前 {raw!r}）")
    if not (lo <= v <= hi):
        raise ValueError(f"{name} 必须在 [{lo}, {hi}] 内（当前 {v}）")
    return v


class _Handler(BaseHTTPRequestHandler):
    server_version = "ActivaMoE/0.1"
    protocol_version = "HTTP/1.1"

    # ---------------- 工具 ----------------
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers",
                         "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods",
                         "GET, POST, DELETE, OPTIONS")

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _err(self, msg, code=400):
        self._json({"error": {"message": str(msg), "code": code}}, code)

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length", "0") or 0)
        except (TypeError, ValueError):
            raise ValueError("Content-Length 必须是非负整数") from None
        if n < 0:
            raise ValueError("Content-Length 不能为负")
        if n == 0:
            return {}
        if n > 1 << 20:
            raise ValueError("请求体过大（上限 1 MiB）")
        raw = self.rfile.read(n)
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

    # ---------------- 护栏 ----------------
    def _gate(self, path):
        """返回 None 表示放行，否则返回 (code, message)。"""
        srv = self.server
        key = srv.api_key
        if key and path not in HEALTH_PATHS:
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {key}":
                return (401, "需要 Authorization: Bearer <api-key>")
        # 探活不消耗限流额度（生产惯例），否则健康检查会先把自己挡掉
        if srv.rate_limit > 0 and path not in HEALTH_PATHS:
            ip = self.client_address[0]
            now = time.time()
            with srv.gate_lock:
                dq = srv.rate_bucket.setdefault(ip, deque())
                while dq and now - dq[0] > 60:
                    dq.popleft()
                # 防长期服务里 IP 字典无限增长
                if len(srv.rate_bucket) > 4096:
                    for k in list(srv.rate_bucket):
                        if not srv.rate_bucket[k] or \
                                now - srv.rate_bucket[k][-1] > 120:
                            srv.rate_bucket.pop(k, None)
                    if len(srv.rate_bucket) > 4096:
                        for k in list(srv.rate_bucket)[:2048]:
                            srv.rate_bucket.pop(k, None)
                if len(dq) >= srv.rate_limit:
                    return (429, "速率超限（每 IP 每分钟）")
                dq.append(now)
        return None

    def _acquire(self):
        srv = self.server
        if srv.sem is None:
            return True
        return srv.sem.acquire(blocking=False)

    def _release(self):
        if self.server.sem is not None:
            self.server.sem.release()

    def _record(self, ok, wall_ms, tokens=0):
        srv = self.server
        with srv.metrics_lock:
            srv.latencies.append(wall_ms)
            if len(srv.latencies) > 4000:
                srv.latencies = srv.latencies[-4000:]
            srv.total_tokens += tokens
            if not ok:
                srv.n_errors += 1

    # ---------------- 路由 ----------------
    def do_OPTIONS(self):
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
        if p in ("/v1/health", "/health", "/"):
            h = m.health()
            db = self.server.dynamic_batch
            h["scheduler"] = self.server.scheduler_kind
            h["dynamic_batch"] = db.stats() if db is not None else {
                "enabled": False, "scheduler": "off"}
            self._json(h)
        elif p == "/v1/models":
            h = m.health()
            self._json({"object": "list", "data": [{
                "id": h["model_type"], "object": "model",
                "owned_by": "activamoe", "backend": h["backend"],
                "params": h["params"]}]})
        elif p == "/v1/stats":
            self._json({"uptime_s": round(time.time()
                                         - self.server.started, 1),
                        "requests": self.server.n_requests,
                        "errors": self.server.n_errors,
                        "store": m.store.snapshot()})
        elif p == "/v1/metrics":
            with self.server.metrics_lock:
                lat = list(self.server.latencies)
                self._json({
                    "uptime_s": round(time.time()
                                      - self.server.started, 1),
                    "requests": self.server.n_requests,
                    "errors": self.server.n_errors,
                    "error_rate": round(
                        self.server.n_errors
                        / max(self.server.n_requests, 1), 4),
                    "total_tokens": self.server.total_tokens,
                    "latency_ms": {
                        "count": len(lat),
                        "p50": _percentile(lat, .50),
                        "p95": _percentile(lat, .95),
                        "p99": _percentile(lat, .99),
                        "max": round(max(lat), 2) if lat else None,
                    },
                    "store": m.store.snapshot(),
                    "dynamic_batch": (
                        self.server.dynamic_batch.stats()
                        if self.server.dynamic_batch is not None
                        else {"enabled": False}),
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
            self._json({"deleted": self.server.model.close_session(sid),
                        "session_id": sid})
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

        def on_step(t, nxts):
            steps[0] += 1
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
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False
        except Exception as e:
            try:
                self.wfile.write(("data: " + json.dumps(
                    {"error": str(e)}, ensure_ascii=False)
                    + "\n\n").encode("utf-8"))
                self.wfile.flush()
            except OSError:
                pass
            return False

    def _completion(self, m, p, prompt, g2, sid=None):
        out = {"id": f"gen-{self.server.n_requests}",
               "object": ("chat.completion" if p ==
                          "/v1/chat/completions"
                          else "text_completion"),
               "created": int(time.time()),
               "model": m.config.model_type,
               "usage": {"prompt_chars": len(prompt),
                         "completion_tokens": len(g2.tokens)},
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
        ok = False
        tokens = 0
        try:
            if p == "/v1/sessions":
                try:
                    req = self._body()
                except ValueError as e:
                    self._err(e, 400); return
                sid = self.server.model.create_session(
                    seed=_int_field(req, "seed", 0, 0, MAX_SEED))
                self._json({"session_id": sid, "object": "session"})
                ok = True
                return
            self.server.n_requests += 1
            try:
                req = self._body()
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
                bstrict = bool(req.get("strict", False))
                bstream = bool(req.get("stream", False))
                if bstream and bstrict:
                    self._err("strict 与 stream 互斥", 400); return
                if bstream:
                    ok = self._batch_sse(
                        prompts, bn, bsp, bseeds, self.server.model)
                    tokens = len(prompts) * bn if ok else 0
                    return
                try:
                    br = self.server.batch_engine.batch_generate(
                        prompts, bn, bsp, bsp.seed,
                        strict=bstrict, seeds=bseeds)
                except ValueError as e:
                    self._err(e, 400); return
                except Exception as e:
                    self._err(f"批生成失败: {e}", 500); return
                tokens = sum(len(x.tokens) for x in br.results)
                self._json({
                    "object": "batch.completion",
                    "model": self.server.model.config.model_type,
                    "batch": br.stats,
                    "usage": {"prompts": len(prompts),
                              "completion_tokens": tokens},
                    "results": [{"text": x.text, "tokens": x.tokens,
                                 "prompt": x.prompt, "stats": x.stats}
                                for x in br.results],
                })
                ok = True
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
                    chunks.append(f"{x.get('role', 'user')}: "
                                  f"{x.get('content', '')}")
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
                stop_cond = StopCondition.from_dict(
                    req, self.server.model.config)
            except (TypeError, ValueError) as e:
                self._err(f"参数非法: {e}", 400); return
            stream = bool(req.get("stream", False))
            if stream and stop_cond.stop_strings:
                # SSE 已发出的 piece 无法撤回，文本 stop 只在非流式精确生效
                self._err("流式不支持 stop 字符串，请用 eos_token_id", 400)
                return
            sid = req.get("session_id")
            if sid is not None and not isinstance(sid, str):
                self._err("session_id 必须是字符串", 400); return
            m = self.server.model

            if sid:
                try:
                    m._get_session(sid)
                except KeyError as e:
                    self._err(e, 404); return

            # ---- 透明自动攒批：仅无状态 / 非流式 / 非会话 / 非 strict ----
            # 带停止条件的请求必须走逐请求路径，否则攒批器会静默忽略它
            db = self.server.dynamic_batch
            if (db is not None and not stream and not sid
                    and not req.get("strict") and stop_cond.empty):
                try:
                    g2 = db.submit(prompt, n, sp, seed)
                except Exception:
                    g2 = None          # 攒批失败静默降级到逐请求
                if g2 is not None:
                    tokens = len(g2.tokens)
                    self._completion(m, p, prompt, g2, sid)
                    ok = True
                    return

            if stream:
                ok = self._stream(m, prompt, n, sp, seed, sid, stop_cond)
            else:
                try:
                    g2 = (m.session_generate(sid, prompt, n, sp,
                                             stop=stop_cond) if sid
                          else m.generate(prompt, max_new_tokens=n,
                                          sampling=sp, stop=stop_cond))
                except Exception as e:
                    self._err(f"生成失败: {e}", 500); return
                tokens = len(g2.tokens)
                self._completion(m, p, prompt, g2, sid)
                ok = True
        finally:
            self._record(ok, (time.perf_counter() - t0) * 1000, tokens)
            self._release()

    def _stream(self, m, prompt, n, sp, seed, sid, stop=None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        # 无 Content-Length 时用连接关闭界定消息体，否则客户端一直等 EOF
        self.send_header("Connection", "close")
        self.close_connection = True
        self._cors()
        self.end_headers()
        try:
            it, done = (m.session_stream(sid, prompt, n, sp, stop=stop)
                        if sid else m.stream_generate(
                            prompt, n, sampling=sp, stop=stop))
            for ch in it:
                payload = json.dumps(ch.to_dict(), ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
            stats = done()
            tail = json.dumps({"done": True, "stats": stats,
                               "finish_reason": stats.get("finish_reason",
                                                          "length")},
                              ensure_ascii=False)
            self.wfile.write(f"data: {tail}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False
        except Exception as e:
            try:
                self.wfile.write(("data: " + json.dumps(
                    {"error": str(e)}, ensure_ascii=False)
                    + "\n\n").encode("utf-8"))
                self.wfile.flush()
            except OSError:
                pass
            return False


class ActivaMoEServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, model: ActivaMoE, verbose=False,
                 api_key=None, rate_limit=0, max_concurrency=0,
                 dynamic_batch=True, batch_window_ms=4.0,
                 batch_max=32, scheduler="dynamic",
                 join_window_ms=2.0):
        super().__init__(addr, _Handler)
        from .batch import BatchEngine
        from .dynamic import DynamicBatcher
        from .continuous import ContinuousScheduler
        assert scheduler in ("dynamic", "continuous", "off"), scheduler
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
        self.n_requests = 0
        self.n_errors = 0
        self.verbose = verbose
        self.api_key = api_key
        self.rate_limit = int(rate_limit)
        self.max_concurrency = int(max_concurrency)
        self.sem = (threading.BoundedSemaphore(max_concurrency)
                    if max_concurrency > 0 else None)
        self.gate_lock = threading.Lock()
        self.rate_bucket = {}
        self.metrics_lock = threading.Lock()
        self.latencies = []
        self.total_tokens = 0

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
          scheduler="dynamic", join_window_ms=2.0):
    srv = ActivaMoEServer((host, port), model, verbose=verbose,
                          api_key=api_key, rate_limit=rate_limit,
                          max_concurrency=max_concurrency,
                          dynamic_batch=dynamic_batch,
                          batch_window_ms=batch_window_ms,
                          batch_max=batch_max, scheduler=scheduler,
                          join_window_ms=join_window_ms)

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
