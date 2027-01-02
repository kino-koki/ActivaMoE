"""ActivaMoE 命令行入口。

    activamoe convert  --checkpoint X.safetensors --config config.json \
                       --corpus corpus.txt --out ./model_dir
    activamoe verify   --model ./model_dir
    activamoe info     --model ./model_dir
    activamoe generate --model ./model_dir --prompt "ROMEO: " -n 16
    activamoe serve    --model ./model_dir --port 8080 --backend mmap --budget 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .runtime import ActivaMoE
from .converter import convert, verify
from .server import serve
from .stops import StopCondition
from .version import VERSION, DISPLAY_VERSION, LICENSE_ID


def _model(args):
    return ActivaMoE.from_pretrained(
        args.model, backend=args.backend, budget_mib=args.budget,
        weight_mode=getattr(args, "weight_mode", "auto"),
        gemm_backend=getattr(args, "gemm_backend", "fp32"),
        cache_policy=getattr(args, "cache_policy", "lru"))


def cmd_convert(a):
    convert(a.checkpoint, a.config, a.out, a.corpus, a.chars)
    print("下一步: activamoe verify --model", a.out)


def cmd_verify(a):
    verify(a.model)


def cmd_info(a):
    m = _model(a)
    try:
        print(json.dumps(m.health(), ensure_ascii=False, indent=2))
    finally:
        m.close()


def cmd_generate(a):
    m = _model(a)
    try:
        stop = StopCondition.from_cli(
            getattr(a, "eos_token_id", ()) or (),
            getattr(a, "stop", ()) or (),
            vocab_size=m.config.vocab_size)
        if a.stream:
            if stop.stop_strings:
                raise ValueError("流式不支持 --stop，请用 --eos-token-id")
            it, done = m.stream_generate(a.prompt, a.max_new_tokens,
                                         a.temperature, a.seed, stop=stop)
            for ch in it:
                sys.stdout.write(ch.piece)
                sys.stdout.flush()
            print()
            if a.stats:
                print(json.dumps(done(), ensure_ascii=False, indent=2))
        else:
            g = m.generate(a.prompt, a.max_new_tokens, a.temperature,
                           a.seed, stop=stop)
            if getattr(a, "json", False):
                print(json.dumps({"version": VERSION, "text": g.text,
                                  "tokens": g.tokens, "prompt": g.prompt,
                                  "stats": g.stats,
                                  "finish_reason": g.finish_reason},
                                 ensure_ascii=False))
            else:
                print(g.text, end="" if a.raw else "\n")
                if a.stats:
                    print(json.dumps(g.stats, ensure_ascii=False, indent=2))
    finally:
        m.close()


def cmd_selftest(a):
    from .e2e import run
    import json as _json
    r = run(a.model, a.backend, a.budget, verbose=not a.json,
            extra=(("--scheduler", a.scheduler)
                   if getattr(a, "scheduler", "dynamic") != "dynamic"
                   else ()))
    if a.json:
        print(_json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print(f"\n端到端结果: {r['passed']}/{r['total']} 通过 "
              f"({'OK' if r['all_ok'] else 'FAILED'})")
    if not r["all_ok"]:
        raise SystemExit(1)


def cmd_bench_scheduler(a):
    from .bench_scheduler import run as _run
    import json as _json
    r = _run(a.model, a.case, a.repeats, a.backend, a.budget,
             out=a.out, verbose=not a.json, seed=a.seed)
    if a.json:
        print(_json.dumps(r, ensure_ascii=False, indent=2))


def cmd_bench_dynamic(a):
    from .bench import run_dynamic_compare
    import json as _json
    r = run_dynamic_compare(a.model, a.backend, a.budget, a.workers,
                            a.concurrency, a.tokens, a.repeats,
                            a.window_ms, a.batch_max, a.out,
                            verbose=not a.json)
    if a.json:
        print(_json.dumps(r, ensure_ascii=False, indent=2))


def cmd_bench_batch(a):
    from .bench import run_batch_compare
    import json as _json
    r = run_batch_compare(a.model, a.backend, a.budget, a.workers,
                          a.batch_size, a.tokens, a.repeats, a.out,
                          verbose=not a.json)
    if a.json:
        print(_json.dumps(r, ensure_ascii=False, indent=2))


def cmd_quantize(a):
    from .quant import quantize_model
    import json as _json
    r = quantize_model(a.model, a.out, a.dtype, a.axis)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            _json.dump(r, f, ensure_ascii=False, indent=2)
    if a.quality:
        from .quant import quality_report
        q = quality_report(a.model, a.out, a.seeds, a.tokens)
        if a.report:
            with open(a.report.replace(".json", "_quality.json"),
                      "w", encoding="utf-8") as f:
                _json.dump(q, f, ensure_ascii=False, indent=2)
    print("下一步: activamoe verify --model", a.out)


def cmd_quality(a):
    from .quant import quality_report
    import json as _json
    q = quality_report(a.fp32, a.quant, a.seeds, a.tokens)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            _json.dump(q, f, ensure_ascii=False, indent=2)


def cmd_selftest_pool(a):
    from .e2e_pool import run
    import json as _json
    r = run(a.model, a.backend, a.budget, a.workers, verbose=not a.json,
            extra=(("--scheduler", a.scheduler)
                   if getattr(a, "scheduler", "dynamic") != "dynamic"
                   else ()))
    if a.json:
        print(_json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print(f"\n池自检结果: {r['passed']}/{r['total']} 通过 "
              f"({'OK' if r['all_ok'] else 'FAILED'})")
    if not r["all_ok"]:
        raise SystemExit(1)


def cmd_serve(a):
    n = getattr(a, "workers", 1)
    # 生产安全：凭据优先走环境变量，避免出现在命令行 / ps / 容器 inspect
    # / CI 日志里。显式 --api-key 仍保留兼容，但文档中推荐 env。
    key = a.api_key or os.environ.get("ACTIVAMOE_API_KEY") or None
    log_json = bool(getattr(a, "log_json", False))
    if n > 1:
        from .workers import serve_pool
        serve_pool(a.model, backend=a.backend, budget=a.budget,
                   workers=n, host=a.host, port=a.port,
                   verbose=not a.quiet, api_key=key,
                   rate_limit=a.rate_limit,
                   max_concurrency=a.max_concurrency,
                   weight_mode=a.weight_mode,
                   dynamic_batch=a.dynamic_batch,
                   batch_window_ms=a.batch_window_ms,
                   batch_max=a.batch_max, scheduler=a.scheduler,
                   join_window_ms=a.join_window_ms,
                   session_ttl=a.session_ttl,
                   session_limit=a.session_limit,
                   log_json=log_json,
                   shutdown_timeout=a.shutdown_timeout,
                   worker_supervisor=not a.no_worker_supervisor,
                   trust_proxy=a.trust_proxy,
                   trusted_hops=a.trusted_proxy_hops,
                   connection_timeout=a.connection_timeout)
        return
    m = _model(a)
    try:
        serve(m, host=a.host, port=a.port, verbose=not a.quiet,
              api_key=key, rate_limit=a.rate_limit,
              max_concurrency=a.max_concurrency,
              dynamic_batch=a.dynamic_batch,
              batch_window_ms=a.batch_window_ms,
              batch_max=a.batch_max, scheduler=a.scheduler,
              join_window_ms=a.join_window_ms,
              session_ttl=a.session_ttl,
              session_limit=a.session_limit, log_json=log_json,
              shutdown_timeout=a.shutdown_timeout,
              trust_proxy=a.trust_proxy,
              trusted_hops=a.trusted_proxy_hops,
              connection_timeout=a.connection_timeout)
    finally:
        m.close()


def cmd_bench(a):
    from .bench import run
    import json as _json
    r = run(a.model, a.backend, a.budget, a.requests, a.concurrency,
            a.tokens, a.api_key, a.warmup, a.out, verbose=not a.json)
    if a.json:
        print(_json.dumps(r, ensure_ascii=False, indent=2))


def build_parser():
    ap = argparse.ArgumentParser(
        prog="activamoe",
        description="只加载激活专家的 MoE 推理引擎（CPU / numpy）")
    ap.add_argument("--version", action="version",
                    version=(f"ActivaMoE {DISPLAY_VERSION} "
                             f"(PEP 440 {VERSION}, {LICENSE_ID})"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", required=True, help="模型目录")
        p.add_argument("--backend", default="mmap",
                       choices=("mmap", "sharded", "resident"))
        p.add_argument("--budget", type=float, default=1.0,
                       help="专家热槽位预算 MiB（0=不缓存）")
        p.add_argument("--cache-policy", default="lru",
                       choices=("lru", "fifo", "lfu_online",
                                "shallow_first", "session_ttl_pin"),
                       help="专家槽位替换策略（默认 lru）；与 research/ 离线"
                            "A/B 同源。lfu_oracle_pin 需未来信息，仅离线可用")
        p.add_argument("--gemm-backend", default="fp32",
                       choices=("fp32", "int8"),
                       help="专家 GEMM：fp32（默认，无损）/ int8（可选 C 内核，"
                            "激活量化有损、无编译器时自动降级）")
        p.add_argument("--weight-mode", default="auto",
                       choices=("auto", "packed", "fp32"),
                       help="量化权重常驻形态：auto/packed 存 int8/int4 字节，"
                            "fp32 展开后常驻")

    c = sub.add_parser("convert", help="safetensors -> 可部署模型目录")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--config", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--corpus", help="从语料推字符词表")
    c.add_argument("--chars", help="直接给字符词表字符串")
    c.set_defaults(fn=cmd_convert)

    v = sub.add_parser("verify", help="校验分片 + 三后端输出一致性")
    v.add_argument("--model", required=True)
    v.set_defaults(fn=lambda a: cmd_verify(a))

    i = sub.add_parser("info", help="打印模型/后端信息")
    common(i); i.set_defaults(fn=cmd_info)

    g = sub.add_parser("generate", help="本地生成")
    common(g)
    g.add_argument("--prompt", default="ROMEO: ")
    g.add_argument("-n", "--max-new-tokens", type=int, default=16)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--stream", action="store_true")
    g.add_argument("--raw", action="store_true", help="不追加换行")
    g.add_argument("--stats", action="store_true", help="打印运行统计")
    g.add_argument("--json", action="store_true",
                   help="单行 JSON 输出（text/tokens/prompt/stats），便于脚本调用")
    g.add_argument("--stop", action="append", default=[],
                   help="命中该文本即停止（可重复，非流式精确生效）")
    g.add_argument("--eos-token-id", action="append", type=int, default=[],
                   help="命中该 token id 即停止且不输出它（可重复，流式亦生效）")
    g.set_defaults(fn=cmd_generate)

    bs = sub.add_parser(
        "bench-scheduler",
        help="off/dynamic/continuous 三调度模式真 HTTP 对比")
    common(bs)
    bs.add_argument("--case", default="spread",
                    choices=("mixed", "uniform", "spread", "long", "all"))
    bs.add_argument("--repeats", type=int, default=7)
    bs.add_argument("--seed", type=int, default=53)
    bs.add_argument("--out")
    bs.add_argument("--json", action="store_true")
    bs.set_defaults(fn=cmd_bench_scheduler)

    bd = sub.add_parser("bench-dynamic",
                        help="开/关自动攒批的真 HTTP 吞吐对比")
    bd.add_argument("--model", required=True)
    bd.add_argument("--backend", default="mmap")
    bd.add_argument("--budget", type=float, default=0.5)
    bd.add_argument("--workers", type=int, default=1)
    bd.add_argument("--concurrency", type=int, default=8)
    bd.add_argument("--tokens", type=int, default=16)
    bd.add_argument("--repeats", type=int, default=9)
    bd.add_argument("--window-ms", type=float, default=4.0)
    bd.add_argument("--batch-max", type=int, default=32)
    bd.add_argument("--out")
    bd.add_argument("--json", action="store_true")
    bd.set_defaults(fn=cmd_bench_dynamic)

    bb = sub.add_parser("bench-batch",
                        help="批推理 vs 并发/串行逐请求的真 HTTP 对比")
    bb.add_argument("--model", required=True)
    bb.add_argument("--backend", default="mmap")
    bb.add_argument("--budget", type=float, default=0.5)
    bb.add_argument("--workers", type=int, default=1)
    bb.add_argument("--batch-size", type=int, default=8)
    bb.add_argument("--tokens", type=int, default=16)
    bb.add_argument("--repeats", type=int, default=5)
    bb.add_argument("--out")
    bb.add_argument("--json", action="store_true")
    bb.set_defaults(fn=cmd_bench_batch)

    qz = sub.add_parser("quantize", help="fp32 模型目录 -> int8/int4 量化目录")
    qz.add_argument("--model", required=True, help="fp32 源目录")
    qz.add_argument("--out", required=True)
    qz.add_argument("--dtype", choices=("int8", "int4"), default="int4")
    qz.add_argument("--axis", choices=("tensor", "channel"),
                    default="tensor")
    qz.add_argument("--report", help="量化报告 JSON 落盘")
    qz.add_argument("--quality", action="store_true",
                    help="同时跑有损质量评测")
    qz.add_argument("--seeds", type=int, default=8)
    qz.add_argument("--tokens", type=int, default=24)
    qz.set_defaults(fn=cmd_quantize)

    qy = sub.add_parser("quality", help="量化前后有损质量评测")
    qy.add_argument("--fp32", required=True)
    qy.add_argument("--quant", required=True)
    qy.add_argument("--seeds", type=int, default=8)
    qy.add_argument("--tokens", type=int, default=24)
    qy.add_argument("--out")
    qy.set_defaults(fn=cmd_quality)

    t = sub.add_parser("selftest", help="真起 HTTP 服务跑端到端自检")
    common(t)
    t.add_argument("--json", action="store_true")
    t.add_argument("--scheduler", default="dynamic",
                   choices=("dynamic", "continuous", "off"))
    t.set_defaults(fn=cmd_selftest)

    tp = sub.add_parser("selftest-pool",
                        help="真起多进程池跑端到端自检")
    common(tp)
    tp.add_argument("--workers", type=int, default=2)
    tp.add_argument("--json", action="store_true")
    tp.add_argument("--scheduler", default="dynamic",
                    choices=("dynamic", "continuous", "off"))
    tp.set_defaults(fn=cmd_selftest_pool)

    s = sub.add_parser("serve", help="启动 HTTP 服务")
    common(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--quiet", action="store_true")
    s.add_argument("--api-key",
                   help="Bearer 鉴权（推荐改用 ACTIVAMOE_API_KEY 环境变量，"
                        "避免凭据出现在命令行）")
    s.add_argument("--log-json", action="store_true",
                   help="每行一条结构化 JSON 访问日志（不含 prompt/文本）")
    s.add_argument("--shutdown-timeout", type=float, default=30.0,
                   help="SIGTERM 排空在途请求的最长等待秒数（默认 30）")
    s.add_argument("--connection-timeout", type=float, default=60.0,
                   help="单条 TCP 连接的读/写空闲超时秒数（默认 60，"
                        "范围 1~600；防止慢请求行与空闲 keep-alive 占满线程）")
    s.add_argument("--no-worker-supervisor", action="store_true",
                   help="关闭池 worker 崩溃自动重启（交给外部编排器接管）")
    s.add_argument("--trust-proxy", action="store_true",
                   help="信任反代追加的 X-Forwarded-For（默认关闭，"
                        "开启后限流按真实客户端 IP 而非网关 IP）")
    s.add_argument("--trusted-proxy-hops", type=int, default=1,
                   help="XFF 从右往左第 N 跳作为客户端 IP（默认 1，"
                        "需配合 --trust-proxy；范围 1~32）")
    s.add_argument("--rate-limit", type=int, default=0,
                   help="每 IP 每分钟请求上限，0=不限")
    s.add_argument("--max-concurrency", type=int, default=0,
                   help="同时处理上限，0=不限")
    s.add_argument("--workers", type=int, default=1,
                   help="worker 进程数，>1 走多进程池绕开 GIL")
    s.add_argument("--no-dynamic-batch", dest="dynamic_batch",
                   action="store_false", default=True,
                   help="关闭透明自动攒批（默认开启）")
    s.add_argument("--batch-window-ms", type=float, default=4.0,
                   help="自动攒批时间窗口毫秒（默认 4）")
    s.add_argument("--batch-max", type=int, default=32,
                   help="自动攒批单组上限（默认 32）")
    s.add_argument("--scheduler", default="dynamic",
                   choices=("dynamic", "continuous", "off"),
                   help="单请求调度：dynamic=静态攒批(默认)/"
                        "continuous=迭代级连续批处理/off=逐请求")
    s.add_argument("--join-window-ms", type=float, default=2.0,
                   help="continuous 冷启动静默期毫秒（默认 2，硬上限 20）")
    s.add_argument("--session-ttl", type=float, default=600.0,
                   help="会话空闲超时秒数（默认 600，每次访问续期）")
    s.add_argument("--session-limit", type=int, default=64,
                   help="最大会话数，超出按 LRU 淘汰（默认 64）")
    s.set_defaults(fn=cmd_serve)

    b = sub.add_parser("bench", help="真起服务并发发请求的压测")
    common(b)
    b.add_argument("--requests", type=int, default=40)
    b.add_argument("--concurrency", type=int, default=8)
    b.add_argument("--tokens", type=int, default=8)
    b.add_argument("--api-key")
    b.add_argument("--warmup", type=int, default=2)
    b.add_argument("--out", help="结果 JSON 落盘")
    b.add_argument("--json", action="store_true")
    b.set_defaults(fn=cmd_bench)
    return ap


# 允许为 0 的参数（0 有明确语义：不缓存 / greedy / 不限流 …）
_NONNEGATIVE = ("budget", "temperature", "rate_limit",
                "max_concurrency", "batch_window_ms", "join_window_ms",
                "warmup", "repeats", "seed")
# 必须 >= 1 的参数
_POSITIVE = ("workers", "batch_max", "requests", "concurrency",
             "tokens", "batch_size", "port", "max_new_tokens",
             "seeds")


def _validate(a):
    """把静默吞掉的错误参数变成明确的报错。

    以前 ``-n -3`` 会因 ``range(-3)`` 为空而静默返回空文本（exit 0），
    ``--temperature -1`` 被 runtime 的 ``max(0.0, ...)`` 悄悄钳成 greedy。
    两者都让用户以为模型坏了，其实只是参数非法。本轮补齐 ``-n 0`` /
    ``-n 99999`` / ``--temperature 99`` 与 HTTP 侧一致的 1..1024、
    0..5 范围。
    """
    for name in _NONNEGATIVE:
        v = getattr(a, name, None)
        if v is not None and v < 0:
            raise ValueError(f"--{name.replace('_', '-')} 不能为负（当前 {v}）")
    for name in _POSITIVE:
        v = getattr(a, name, None)
        if v is not None and v < 1:
            raise ValueError(f"--{name.replace('_', '-')} 必须 >= 1（当前 {v}）")
    port = getattr(a, "port", None)
    if port is not None and port > 65535:
        raise ValueError(f"--port 超出范围 1..65535（当前 {port}）")
    n = getattr(a, "max_new_tokens", None)
    if n is not None and n > 1024:
        # CLI 以前没有上限：99999 会真的跑 99999 步，HTTP 侧是 1..1024
        raise ValueError(
            f"--max-new-tokens 必须在 [1, 1024] 内（当前 {n}）")
    temp = getattr(a, "temperature", None)
    if temp is not None and temp > 5.0:
        # HTTP 契约是 0..5；CLI 之前静默接受 99 并把它送进 softmax
        raise ValueError(
            f"--temperature 必须在 [0, 5] 内（当前 {temp}）")
    hops = getattr(a, "trusted_proxy_hops", 1)
    if not 1 <= hops <= 32:
        raise ValueError("--trusted-proxy-hops 必须是 1~32 之间的整数")
    if hops != 1 and not getattr(a, "trust_proxy", False):
        raise ValueError("--trusted-proxy-hops 需配合 --trust-proxy 使用")
    ct = getattr(a, "connection_timeout", None)
    if ct is not None and not (1 <= ct <= 600):
        raise ValueError(
            f"--connection-timeout 必须是 1~600 之间的数（当前 {ct}）")
    st = getattr(a, "shutdown_timeout", None)
    if st is not None and not (0 <= st <= 3600):
        raise ValueError(
            "--shutdown-timeout 必须是 0~3600 之间的有限数")
    ttl = getattr(a, "session_ttl", None)
    if ttl is not None and ttl <= 0:
        raise ValueError(f"--session-ttl 必须 > 0（当前 {ttl}）")
    lim = getattr(a, "session_limit", None)
    if lim is not None and lim < 1:
        raise ValueError(f"--session-limit 必须 >= 1（当前 {lim}）")


def _check_model(a):
    """模型目录预检：给出可操作的中文错误，而不是一屏 traceback。"""
    if a.cmd == "convert":
        return
    # quality 用的是 --fp32 / --quant 双目录，以前完全没预检，目录不存在
    # 时抛裸 OSError 路径，没有任何「去哪里生成」的提示
    if a.cmd == "quality":
        dirs = [("--fp32", a.fp32), ("--quant", a.quant)]
    else:
        dirs = [("--model", getattr(a, "model", None))]
    for flag, d in dirs:
        if not d:
            continue
        # --model 沿用历史措辞（既有测试/文档依赖它），双目录则带 flag
        label = "模型目录" if flag == "--model" else f"{flag} 目录"
        if not os.path.isdir(d):
            raise ValueError(
                f"{label}不存在: {d}\n"
                "  先生成: activamoe convert --checkpoint ... --config ... "
                "--corpus ... --out ./served_model")
        rc = os.path.join(d, "runtime_config.json")
        if not os.path.isfile(rc):
            raise ValueError(
                f"{label}缺少 runtime_config.json: {d}\n"
                "  该目录不是有效的部署目录；用 activamoe convert 生成，"
                "量化目录用 activamoe quantize 生成。")


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "verify":
        a.backend, a.budget = "mmap", 0.0
    try:
        _validate(a)
        _check_model(a)
        a.fn(a)
    except (FileNotFoundError, OSError, ValueError, TypeError,
            KeyError, json.JSONDecodeError) as e:
        print(f"activamoe: 错误: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
