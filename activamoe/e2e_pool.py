"""多进程 worker 池的端到端自检：真起 master + N worker，真发 HTTP。

    activamoe selftest-pool --model ./served_model --workers 2

覆盖：池健康 / 非流式 / SSE / 会话粘性两轮等价 / 会话归属 /
未知 sid / 并发 / 聚合指标 / 鉴权限流 / master 与 worker 级联退出。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from .runtime import ActivaMoE


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


def _spawn(model_dir, backend, budget, workers, extra=()):
    port = _free_port(); base = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", model_dir, "--port", str(port),
           "--backend", backend, "--budget", str(budget),
           "--workers", str(workers), "--quiet", *extra]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env=dict(os.environ),
                         text=True)
    t0 = time.time()
    while time.time() - t0 < 40:
        try:
            if requests.get(base + "/v1/health", timeout=1).ok:
                return p, base
        except requests.RequestException:
            pass
        time.sleep(.15)
    p.kill()
    raise RuntimeError(f"池未就绪: {p.communicate()[0][-500:]}")


def _stop(p):
    p.send_signal(signal.SIGTERM)
    try:
        out = p.communicate(timeout=20)[0]
    except subprocess.TimeoutExpired:
        p.kill(); out = p.communicate()[0]
    return p.returncode, (out or "").strip()[:300]


def _worker_pids():
    out = subprocess.run(["ps", "-eo", "pid,cmd"],
                         capture_output=True, text=True).stdout
    return [l.split()[0] for l in out.splitlines()
            if "activamoe.cli serve" in l and "--workers" not in l]


def run(model_dir, backend="mmap", budget=1.0, workers=2,
        verbose=True, extra=()):
    checks = []
    results = {"checks": checks, "workers": workers, "backend": backend}

    def ck(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        if verbose:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
        return ok

    before_pids = set(_worker_pids())
    p, base = _spawn(model_dir, backend, budget, workers, extra)
    guarded = None
    try:
        h = requests.get(base + "/v1/health", timeout=8).json()
        ck("池健康检查", h.get("mode") == "worker-pool"
           and h.get("workers") == workers
           and all(w.get("alive") for w in h["worker_health"]),
           f"workers={h.get('workers')} "
           f"alive={[w['alive'] for w in h['worker_health']]}")
        ck("每个 worker 独占 BLAS 单线程",
           h.get("blas_threads_per_worker") == 1)
        new_pids = set(_worker_pids()) - before_pids
        ck("确实起了 N 个独立 worker 进程",
           len(new_pids) >= workers, f"{len(new_pids)} new pids")

        ref = ActivaMoE.from_pretrained(model_dir, backend=backend,
                                       budget_mib=budget)
        try:
            j = requests.post(base + "/v1/generate",
                              json={"prompt": "ROMEO: ",
                                    "max_new_tokens": 16},
                              timeout=30).json()
            g = ref.generate("ROMEO: ", max_new_tokens=16)
            ck("非流式生成与本地引擎逐 token 一致",
               j.get("tokens") == g.tokens, repr(j.get("text")))

            pieces, tail = [], None
            with requests.post(base + "/v1/generate",
                               json={"prompt": "ROMEO: ",
                                     "max_new_tokens": 8,
                                     "stream": True},
                               stream=True, timeout=30) as sr:
                for line in sr.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "): continue
                    pl = line[6:]
                    if pl == "[DONE]": break
                    o = json.loads(pl)
                    if o.get("done"): tail = o
                    else: pieces.append(o["piece"])
            ck("SSE 流式透传不缓冲", len(pieces) == 8
               and "".join(pieces) == j["text"][:8]
               and tail is not None, repr("".join(pieces)))

            # ---- 会话粘性：两轮必须落在同一 worker 且等价 ----
            sc = requests.post(base + "/v1/sessions", json={},
                               timeout=10).json()
            sid = sc["session_id"]
            ck("创建会话并返回 id", bool(sid), f"id={sid}")
            g1 = requests.post(base + "/v1/generate",
                               json={"session_id": sid,
                                     "prompt": "ROMEO: ",
                                     "max_new_tokens": 8},
                               timeout=30).json()
            g2 = requests.post(base + "/v1/generate",
                               json={"session_id": sid,
                                     "prompt": "JULIET: ",
                                     "max_new_tokens": 8},
                               timeout=30).json()
            concat = ref.generate("ROMEO: " + g1["text"] + "JULIET: ",
                                  max_new_tokens=8)
            ck("粘性路由下会话两轮与拼接一次性等价",
               g2.get("tokens") == concat.tokens,
               f"r1={g1['text']!r} r2={g2['text']!r}")
            sl = requests.get(base + "/v1/sessions", timeout=10).json()
            owners = [x.get("worker") for x in sl["data"]
                      if x["id"] == sid]
            ck("会话列表标注 worker 归属", len(owners) == 1
               and owners[0] is not None, f"owner={owners}")
            bad = requests.post(base + "/v1/generate",
                                json={"session_id": "not-exist",
                                      "prompt": "x"}, timeout=10)
            ck("未绑定会话返回 404", bad.status_code == 404,
               f"status={bad.status_code}")
            de = requests.delete(base + "/v1/sessions/" + sid, timeout=10)
            ck("删除会话", de.ok)

            # ---- 并发：无状态请求应被分发到不同 worker ----
            qs = [f"ROMEO: {chr(65+i)*3} " for i in range(8)]
            with ThreadPoolExecutor(max_workers=8) as ex:
                rs = [f.result() for f in [
                    ex.submit(requests.post, base + "/v1/generate",
                              json={"prompt": q, "max_new_tokens": 8},
                              timeout=30) for q in qs]]
            texts = [r.json().get("text") for r in rs]
            local = [ref.generate(q, 8).text for q in qs]
            ck("并发 8 请求全部成功且结果正确",
               all(r.ok for r in rs) and texts == local,
               f"{sum(r.ok for r in rs)}/8")
            # ---- 池转发 batch 与拆分 ----
            bps = [f"ROMEO: {chr(65 + i)} " for i in range(8)]
            refs = [ref.generate(q, max_new_tokens=16).tokens
                    for q in bps]
            bj = requests.post(base + "/v1/batch_generate",
                               json={"prompts": bps,
                                     "max_new_tokens": 16},
                               timeout=30).json()
            ck("池转发 batch 整体到单 worker 且结果一致",
               [x["tokens"] for x in bj["results"]] == refs
               and bj["batch"]["batch_size"] == 8,
               f"省 {bj['batch']['gemm_saved_pct']}%")
            if workers > 1:
                bs = requests.post(base + "/v1/batch_generate",
                                   json={"prompts": bps,
                                         "max_new_tokens": 16,
                                         "split": True},
                                   timeout=30).json()
                b2 = bs["batch"]
                ck("池拆分 batch 结果顺序正确且逐 token 一致",
                   [x["tokens"] for x in bs["results"]] == refs,
                   f"{sum(a['tokens'] == b for a, b in zip(bs['results'], refs))}/8")
                ck("拆分用了多个 worker 并如实报告聚合耗时",
                   b2.get("workers_used", 1) > 1
                   and b2.get("max_worker_wall_ms", 0) > 0,
                   f"workers_used={b2.get('workers_used')} "
                   f"wall={b2.get('wall_ms')}ms")
                ck("拆分后 GEMM 去重收益下降（如实不美化）",
                   b2["gemm_saved_pct"] < bj["batch"]["gemm_saved_pct"],
                   f"{b2['gemm_saved_pct']}% < "
                   f"{bj['batch']['gemm_saved_pct']}%")
            ck("池 health 声明每 worker 自动攒批",
               h.get("dynamic_batch") == "per-worker",
               str(h.get("dynamic_batch")))
            dps = [f"ROMEO: {chr(65 + i)} " for i in range(8)]
            dref = [ref.generate(q, max_new_tokens=16).tokens
                    for q in dps]
            with ThreadPoolExecutor(max_workers=8) as ex:
                drs = [f.result().json() for f in [
                    ex.submit(requests.post, base + "/v1/generate",
                              json={"prompt": q, "max_new_tokens": 16},
                              timeout=40) for q in dps]]
            ck("池下自动攒批并发 8 请求逐 token 一致",
               [x["tokens"] for x in drs] == dref,
               f"{sum(a['tokens'] == b for a, b in zip(drs, dref))}/8")

            ck("池 health 声明 batch 能力",
               "batch_generate" in h.get("features", []))

            met = requests.get(base + "/v1/metrics", timeout=10).json()
            ck("聚合指标含 per_worker 与分位",
               met.get("workers") == workers
               and len(met.get("per_worker", [])) == workers
               and met["latency_ms"]["p95"] is not None,
               f"p95={met['latency_ms']['p95']}ms "
               f"per_worker={len(met.get('per_worker', []))}")
        finally:
            ref.close()

        # ---- 池级鉴权 / 限流 ----
        guarded, gbase = _spawn(model_dir, backend, budget, workers,
                                extra=("--api-key", "sk-pool",
                                       "--rate-limit", "3"))
        nk = requests.post(gbase + "/v1/generate",
                           json={"prompt": "x"}, timeout=10)
        wk = requests.post(gbase + "/v1/generate",
                           json={"prompt": "ROMEO: ",
                                 "max_new_tokens": 4},
                           headers={"Authorization": "Bearer sk-pool"},
                           timeout=10)
        hf = requests.get(gbase + "/v1/health", timeout=10)
        ck("池级鉴权 / health 免检",
           nk.status_code == 401 and wk.ok and hf.ok,
           f"{nk.status_code}/{wk.status_code}/{hf.status_code}")
        codes = [requests.post(
            gbase + "/v1/generate", json={"prompt": "x"},
            headers={"Authorization": "Bearer sk-pool"},
            timeout=10).status_code for _ in range(3)]
        ck("池级限流生效", 429 in codes, f"codes={codes}")
        rc_g, _ = _stop(guarded); guarded = None
        ck("护栏池优雅退出", rc_g == 0, f"exit={rc_g}")
    except Exception as e:
        ck("池端到端流程无异常", False, repr(e))
    finally:
        if guarded is not None:
            try: _stop(guarded)
            except Exception: pass
        rc, log = _stop(p)
        ck("master SIGTERM 优雅退出", rc == 0, f"exit={rc}")
        time.sleep(.3)
        left = set(_worker_pids()) - before_pids
        ck("级联清理所有 worker 进程", len(left) == 0,
           f"残留 {len(left)} 个")
        results["server_log"] = log

    results["passed"] = sum(c["ok"] for c in checks)
    results["total"] = len(checks)
    results["all_ok"] = results["passed"] == results["total"]
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="mmap")
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--scheduler", default="dynamic",
                    choices=("dynamic", "continuous", "off"))
    a = ap.parse_args(argv)
    r = run(a.model, a.backend, a.budget, a.workers, verbose=not a.json,
            extra=(("--scheduler", a.scheduler)
                   if getattr(a, "scheduler", "dynamic") != "dynamic"
                   else ()))
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print(f"\n结果: {r['passed']}/{r['total']} 通过 "
              f"({'OK' if r['all_ok'] else 'FAILED'})")
    return 0 if r["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
