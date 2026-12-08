"""真实压测：起一个 HTTP 服务，用线程池并发发请求，报延迟分位与吞吐。

    activamoe bench --model ./served_model --requests 40 --concurrency 8

输出 JSON（也可 --out 落盘）。**数字是本机 CPU 小模型的实测**，
不代表大模型性能；用途是确认服务在并发下不崩、延迟分布可观测。
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close()
    return p


def _wait(base, timeout=25):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(base + "/v1/health", timeout=1).ok:
                return True
        except requests.RequestException:
            pass
        time.sleep(.15)
    return False


def _pct(v, q):
    if not v: return None
    a = sorted(v); i = min(len(a)-1, int(round(q*(len(a)-1))))
    return round(a[i], 2)


def run(model_dir, backend="mmap", budget=1.0, requests_n=40,
        concurrency=8, tokens=8, api_key=None, warmup=2, out=None,
        verbose=True, workers=1, weight_mode="auto"):
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", model_dir, "--port", str(port),
           "--backend", backend, "--budget", str(budget), "--quiet",
           "--weight-mode", weight_mode]
    if workers > 1:
        cmd += ["--workers", str(workers)]
    if api_key:
        cmd += ["--api-key", api_key]
    env = dict(os.environ)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=env)
    hdr = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        if not _wait(base):
            raise RuntimeError("服务未就绪")
        body = {"prompt": "ROMEO: ", "max_new_tokens": tokens}
        for _ in range(warmup):
            requests.post(base + "/v1/generate", json=body,
                          headers=hdr, timeout=30)

        lat, toks, errs = [], 0, 0
        t0 = time.perf_counter()

        def one(i):
            q = dict(body)
            q["prompt"] = f"ROMEO: {chr(65 + i % 26)} "
            ts = time.perf_counter()
            try:
                r = requests.post(base + "/v1/generate", json=q,
                                  headers=hdr, timeout=60)
                dt = (time.perf_counter() - ts) * 1000
                if r.ok:
                    return dt, len(r.json().get("tokens", [])), None
                return dt, 0, f"{r.status_code}: {r.text[:80]}"
            except Exception as e:
                return (time.perf_counter()-ts)*1000, 0, repr(e)

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(one, i) for i in range(requests_n)]
            for f in as_completed(futs):
                dt, n, err = f.result()
                lat.append(dt); toks += n
                if err: errs += 1
        wall = time.perf_counter() - t0
        srv = requests.get(base + "/v1/metrics", headers=hdr,
                           timeout=10).json()
        res = {
            "config": {"backend": backend, "budget_mib": budget,
                       "requests": requests_n, "concurrency": concurrency,
                       "tokens_per_request": tokens, "warmup": warmup,
                       "workers": workers, "weight_mode": weight_mode},
            "client": {
                "wall_s": round(wall, 3),
                "success": requests_n - errs, "errors": errs,
                "error_rate": round(errs / max(requests_n, 1), 4),
                "total_tokens": toks,
                "tokens_per_s": round(toks / max(wall, 1e-9), 2),
                "requests_per_s": round(requests_n / max(wall, 1e-9), 2),
                "latency_ms": {"min": round(min(lat), 2),
                               "p50": _pct(lat, .5), "p95": _pct(lat, .95),
                               "p99": _pct(lat, .99),
                               "max": round(max(lat), 2)},
            },
            "server_metrics": srv,
            "note": "本机 CPU 字符级 tiny MoE 实测，不代表大模型性能",
        }
        if out:
            with open(out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)
        if verbose:
            c = res["client"]
            print(f"压测 {requests_n} 请求 / 并发 {concurrency} / "
                  f"backend={backend} / workers={workers}")
            print(f"  成功 {c['success']}/{requests_n}, "
                  f"错误率 {c['error_rate']*100:.1f}%")
            print(f"  wall {c['wall_s']} s, "
                  f"{c['tokens_per_s']} tok/s, "
                  f"{c['requests_per_s']} req/s")
            print(f"  延迟 p50={c['latency_ms']['p50']} "
                  f"p95={c['latency_ms']['p95']} "
                  f"p99={c['latency_ms']['p99']} ms")
            print(f"  服务端统计 requests={srv['requests']} "
                  f"errors={srv['errors']} "
                  f"tokens={srv['total_tokens']}")
        return res
    finally:
        p.terminate()
        try:
            p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill(); p.communicate()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="mmap")
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--requests", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--api-key")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=1,
                    help="worker 进程数，>1 走多进程池")
    ap.add_argument("--weight-mode", default="auto",
                    choices=("auto", "packed", "fp32"))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.model, a.backend, a.budget, a.requests, a.concurrency,
            a.tokens, a.api_key, a.warmup, a.out, verbose=not a.json,
            workers=a.workers, weight_mode=a.weight_mode)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- 批推理对比
def run_batch_compare(model_dir, backend="mmap", budget=0.5, workers=1,
                      batch_size=8, tokens=16, repeats=5,
                      out=None, verbose=True):
    """分层比较 batch_generate / 并发逐请求 / 串行逐请求。

    交错随机顺序重复，避免把单次噪声当结论。同时也测池组合：
    ``workers>1`` 时 batch 请求整体转发到一个 worker（不拆分）。
    """
    import random
    port = _free_port(); base = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", model_dir, "--port", str(port),
           "--backend", backend, "--budget", str(budget),
           "--quiet", "--weight-mode", "auto",
           # 显式 batch 对比必须关掉透明攒批，否则「逐请求」基线
           # 会被自动合并，speedup 失去可比性
           "--no-dynamic-batch"]
    if workers > 1:
        cmd += ["--workers", str(workers)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ))
    try:
        if not _wait(base):
            raise RuntimeError("服务未就绪")
        prompts = [f"ROMEO: {chr(65 + i % 26)} " for i in range(batch_size)]
        rng = random.Random(7)
        rec = {"batch": [], "concurrent": [], "serial": []}
        bstats = None
        body = {"prompts": prompts, "max_new_tokens": tokens}

        def one_batch():
            nonlocal bstats
            t = time.perf_counter()
            r = requests.post(base + "/v1/batch_generate", json=body,
                              timeout=90)
            dt = (time.perf_counter() - t) * 1000
            j = r.json(); bstats = j.get("batch", {})
            assert r.ok and len(j["results"]) == batch_size
            return dt

        def one_concurrent():
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=batch_size) as ex:
                rs = [f.result() for f in [
                    ex.submit(requests.post, base + "/v1/generate",
                              json={"prompt": q,
                                    "max_new_tokens": tokens}, timeout=90)
                    for q in prompts]]
            dt = (time.perf_counter() - t) * 1000
            assert all(r.ok for r in rs)
            return dt

        def one_serial():
            t = time.perf_counter()
            for q in prompts:
                r = requests.post(base + "/v1/generate",
                                  json={"prompt": q,
                                        "max_new_tokens": tokens},
                                  timeout=90)
                assert r.ok
            return (time.perf_counter() - t) * 1000

        fns = {"batch": one_batch, "concurrent": one_concurrent,
               "serial": one_serial}
        for _ in range(repeats):
            order = list(fns); rng.shuffle(order)
            for k in order:
                rec[k].append(fns[k]())
        res = {"config": {"backend": backend, "workers": workers,
                          "batch_size": batch_size, "tokens": tokens,
                          "repeats": repeats,
               "dynamic_batch": "off (fixed baseline)"},
               "wall_ms": {}, "tok_per_s": {}}
        for k, v in rec.items():
            a = sorted(v)
            med = a[len(a) // 2]
            res["wall_ms"][k] = {
                "median": round(med, 2), "min": round(a[0], 2),
                "max": round(a[-1], 2),
                "ci95": [round(a[max(0, int(.025 * len(a)))], 2),
                         round(a[min(len(a) - 1, int(.975 * len(a)))], 2)]}
            res["tok_per_s"][k] = round(
                batch_size * tokens / max(med / 1000, 1e-9), 1)
        res["speedup_batch_vs_concurrent"] = round(
            res["wall_ms"]["concurrent"]["median"]
            / res["wall_ms"]["batch"]["median"], 2)
        res["speedup_batch_vs_serial"] = round(
            res["wall_ms"]["serial"]["median"]
            / res["wall_ms"]["batch"]["median"], 2)
        # 配对比较（同一 repeat 内，顺序已打乱但仍配对）
        for k in ("concurrent", "serial"):
            d = [rec["batch"][i] - rec[k][i] for i in range(repeats)]
            res[f"paired_batch_minus_{k}"] = {
                "median_ms": round(sorted(d)[len(d)//2], 2),
                "batch_faster": int(sum(x < 0 for x in d)),
                "n": len(d)}
        res["batch_stats"] = bstats
        res["note"] = "字符级 tiny MoE 本机 CPU 实测，绝对数字不可外推；" \
                      "batch 含少发 HTTP 请求的收益，内核收益另见 batch_scaling.json"
        if out:
            with open(out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)
        if verbose:
            print(f"batch 对比 B={batch_size} tok={tokens} "
                  f"workers={workers} repeats={repeats}")
            for k in ("serial", "concurrent", "batch"):
                print(f"  {k:11s} wall {res['wall_ms'][k]['median']:7.2f} ms "
                      f"{res['tok_per_s'][k]:7.1f} tok/s "
                      f"CI {res['wall_ms'][k]['ci95']}")
            print(f"  batch/concurrent = "
                  f"{res['speedup_batch_vs_concurrent']}x, "
                  f"batch/serial = {res['speedup_batch_vs_serial']}x")
            print(f"  GEMM 省 {bstats.get('gemm_saved_pct')}% "
                  f"({bstats.get('expert_gemms')}/{bstats.get('naive_gemms')})")
        return res
    finally:
        p.terminate()
        try: p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill(); p.communicate()


def cmd_batch_compare(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="mmap")
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = run_batch_compare(a.model, a.backend, a.budget, a.workers,
                          a.batch_size, a.tokens, a.repeats, a.out,
                          verbose=not a.json)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- 攒批开关对比
def run_dynamic_compare(model_dir, backend="mmap", budget=0.5, workers=1,
                        concurrency=8, tokens=16, repeats=9,
                        window_ms=4.0, batch_max=32,
                        out=None, verbose=True):
    """真起两个服务（开/关自动攒批），交错随机顺序重复比较。"""
    import random
    import numpy as np
    procs, bases = [], {}

    def spawn(dyn):
        port = _free_port()
        cmd = [sys.executable, "-m", "activamoe.cli", "serve",
               "--model", model_dir, "--port", str(port),
               "--backend", backend, "--budget", str(budget),
               "--quiet", "--weight-mode", "auto",
               "--batch-window-ms", str(window_ms),
               "--batch-max", str(batch_max)]
        if workers > 1:
            cmd += ["--workers", str(workers)]
        if not dyn:
            cmd += ["--no-dynamic-batch"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True,
                             env=dict(os.environ))
        procs.append(p)
        base = f"http://127.0.0.1:{port}"
        if not _wait(base):
            raise RuntimeError("服务未就绪")
        return base

    try:
        bases["on"] = spawn(True)
        bases["off"] = spawn(False)
        prompts = [f"ROMEO: {chr(65 + i % 26)}{chr(66 + i // 26)} "
                   for i in range(concurrency)]
        body = {"prompt": None, "max_new_tokens": tokens}

        def one(dyn):
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                rs = [f.result() for f in [
                    ex.submit(requests.post, bases["on" if dyn else "off"]
                              + "/v1/generate",
                              json={"prompt": q,
                                    "max_new_tokens": tokens},
                              timeout=90) for q in prompts]]
            assert all(r.ok for r in rs), [r.status_code for r in rs]
            return (time.perf_counter() - t) * 1000, [r.json() for r in rs]

        rec = {"on": [], "off": []}
        agree = total = 0
        rng = random.Random(19)
        for rep in range(repeats):
            order = [True, False] if rep % 2 == 0 else [False, True]
            got = {}
            for d in order:
                w, js = one(d)
                rec["on" if d else "off"].append(w)
                got[d] = js
            agree += sum(a["tokens"] == b["tokens"]
                         for a, b in zip(got[True], got[False]))
            total += concurrency
        on, off = np.array(rec["on"]), np.array(rec["off"])
        d = on - off
        res = {
            "config": {"backend": backend, "workers": workers,
                       "concurrency": concurrency, "tokens": tokens,
                       "repeats": repeats, "window_ms": window_ms,
                       "batch_max": batch_max},
            "wall_ms": {
                k: {"median": round(float(np.median(v)), 2),
                    "ci95": [round(float(np.percentile(v, 2.5)), 2),
                             round(float(np.percentile(v, 97.5)), 2)]}
                for k, v in rec.items()},
            "speedup": round(float(np.median(off) / np.median(on)), 2),
            "paired_on_minus_off_ms": round(float(np.median(d)), 2),
            "on_faster": int((d < 0).sum()), "n": len(d),
            "agreement": f"{agree}/{total}",
            "dynamic_batch_stats": requests.get(
                bases["on"] + "/v1/metrics", timeout=10).json()
                .get("dynamic_batch", {}),
            "note": "开攒批收益含「绕开单进程 GIL 争抢 + 分组 GEMM」；"
                    "单请求要多等一个攒批窗口，见 dynamic_single_cost.json",
        }
        if out:
            with open(out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)
        if verbose:
            print(f"攒批对比 C={concurrency} workers={workers} "
                  f"repeats={repeats}")
            print(f"  on  {res['wall_ms']['on']['median']:7.2f} ms "
                  f"CI {res['wall_ms']['on']['ci95']}")
            print(f"  off {res['wall_ms']['off']['median']:7.2f} ms "
                  f"CI {res['wall_ms']['off']['ci95']}")
            print(f"  speedup {res['speedup']}x  "
                  f"on 更快 {res['on_faster']}/{res['n']}  "
                  f"一致 {res['agreement']}")
        return res
    finally:
        for p in procs:
            p.terminate()
            try:
                p.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill(); p.communicate()


def cmd_dynamic(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="mmap")
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--window-ms", type=float, default=4.0)
    ap.add_argument("--batch-max", type=int, default=32)
    ap.add_argument("--out")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = run_dynamic_compare(a.model, a.backend, a.budget, a.workers,
                            a.concurrency, a.tokens, a.repeats,
                            a.window_ms, a.batch_max, a.out,
                            verbose=not a.json)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
