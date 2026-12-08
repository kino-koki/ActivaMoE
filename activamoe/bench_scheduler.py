"""三调度模式（off / dynamic / continuous）真 HTTP 对比，可一键复现。

    activamoe bench-scheduler --model ./served_model --case spread --repeats 7

四类负载分别对应不同的结论，别只看一个：

- ``mixed``    8 短 + 8 长，静态攒批占优（短组能独立跑完）
- ``uniform``  全 16，continuous 小幅领先
- ``spread``   16 个长度全不同，continuous 大幅领先（动态进出）
- ``long``     全 32，两者持平

所有数字来自本机 CPU 字符级 tiny MoE，不能外推大模型。
"""
from __future__ import annotations

import json
import os
import random
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

_MODES = ("off", "dynamic", "continuous")
_CASES = {
    "mixed": [4] * 8 + [32] * 8,
    "uniform": [16] * 16,
    "spread": [4, 6, 8, 10, 12, 14, 16, 18,
               20, 22, 24, 26, 28, 30, 32, 34],
    "long": [32] * 16,
}


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _spawn(model_dir, mode, backend="mmap", budget=0.5,
           join_window_ms=2.0):
    port = _free_port()
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", model_dir, "--port", str(port),
           "--backend", backend, "--budget", str(budget),
           "--quiet", "--scheduler", mode,
           "--join-window-ms", str(join_window_ms)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ))
    base = f"http://127.0.0.1:{port}"
    for _ in range(150):
        try:
            if requests.get(base + "/v1/health", timeout=1).ok:
                return p, base
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"{mode} 服务未就绪")


def _one(base, bodies, C):
    t = time.perf_counter()
    lats = []

    def f(x):
        t0 = time.perf_counter()
        r = requests.post(base + "/v1/generate", json=x, timeout=120)
        return r.json(), (time.perf_counter() - t0) * 1000

    with ThreadPoolExecutor(max_workers=C) as ex:
        out = [g.result() for g in
               [ex.submit(f, x) for x in bodies]]
    return ((time.perf_counter() - t) * 1000,
            [o[0] for o in out], [o[1] for o in out])


def run(model_dir: str, case: str = "spread", repeats: int = 7,
        backend: str = "mmap", budget: float = 0.5,
        cases=None, out=None, verbose=True, seed: int = 53):
    if cases is None:
        cases = [case] if case != "all" else list(_CASES)
    procs, bases = {}, {}
    for k in _MODES:
        procs[k], bases[k] = _spawn(model_dir, k, backend, budget)
    result = {"config": {"model_dir": model_dir, "repeats": repeats,
                         "cases": cases, "backend": backend,
                         "budget": budget}, "cases": {}}
    try:
        for name in cases:
            ns = _CASES[name]
            C = len(ns)
            prompts = [f"ROMEO: {chr(65 + i % 26)}{chr(66 + i // 26)} "
                       for i in range(C)]
            bodies = [{"prompt": q, "max_new_tokens": n,
                       "seed": 100 + i * 7}
                      for i, (q, n) in enumerate(zip(prompts, ns))]
            ref = [requests.post(
                bases["off"] + "/v1/generate", json=x,
                timeout=120).json()["tokens"] for x in bodies]
            rec = {k: [] for k in _MODES}
            agree = {k: 0 for k in _MODES}
            ntot = 0
            rng = random.Random(seed)
            for rep in range(repeats):
                order = list(_MODES)
                rng.shuffle(order)
                got = {}
                for k in order:
                    w, js, _ = _one(bases[k], bodies, C)
                    rec[k].append(w)
                    got[k] = js
                for k in _MODES:
                    agree[k] += sum(a["tokens"] == b
                                    for a, b in zip(got[k], ref))
                ntot += C
            row = {"ns": ns, "wall_ms": {}, "agreement": {}}
            for k in _MODES:
                a = np.array(rec[k])
                row["wall_ms"][k] = {
                    "median": round(float(np.median(a)), 2),
                    "ci95": [round(float(np.percentile(a, 2.5)), 2),
                             round(float(np.percentile(a, 97.5)), 2)]}
                row["agreement"][k] = f"{agree[k]}/{ntot}"
            d = np.array(rec["continuous"]) - np.array(rec["dynamic"])
            row["continuous_vs_dynamic"] = {
                "median_ms": round(float(np.median(d)), 2),
                "continuous_faster": f"{int((d < 0).sum())}/{len(d)}"}
            result["cases"][name] = row
            if verbose:
                print(f"--- {name} ---")
                for k in _MODES:
                    print(f"  {k:11s} "
                          f"{row['wall_ms'][k]['median']:8.2f} ms  "
                          f"CI {row['wall_ms'][k]['ci95']}  "
                          f"一致 {row['agreement'][k]}")
                print(f"  continuous - dynamic "
                      f"{row['continuous_vs_dynamic']}")
        result["note"] = (
            "本机 CPU / 字符级 tiny MoE 实测；"
            "continuous 在长度分散负载占优、在短长两档混合下反而落后，"
            "默认调度仍是 dynamic。绝对数字不可外推。")
        if out:
            with open(out, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        return result
    finally:
        for p in procs.values():
            p.terminate()
            try:
                p.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.communicate()
