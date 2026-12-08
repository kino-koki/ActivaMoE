"""端到端自检：真的起 HTTP 服务，用网络请求拿生成结果。

    python -m activamoe.e2e --model ./served_model

覆盖：健康检查 / 模型列表 / 非流式 / SSE 流式 / 流式与非流式一致 /
并发 8 请求 / 长 prompt / 参数校验 / 运行统计 / 延迟指标 /
有状态会话与 KV 复用等价性 / 采样器 / chat 兼容 /
Bearer 鉴权 / 限流 / SIGTERM 优雅退出。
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
from .sampling import SamplingParams


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


def _spawn(model_dir, backend, budget, extra=()):
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "activamoe.cli", "serve",
           "--model", model_dir, "--host", "127.0.0.1",
           "--port", str(port), "--backend", backend,
           "--budget", str(budget), "--quiet", *extra]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env=dict(os.environ),
                         text=True)
    t0 = time.time()
    while time.time() - t0 < 25:
        try:
            if requests.get(base + "/v1/health", timeout=1).ok:
                return p, base
        except requests.RequestException:
            pass
        time.sleep(.15)
    p.kill()
    raise RuntimeError(f"服务未就绪: {p.communicate()[0][-500:]}")


def _stop(p):
    p.send_signal(signal.SIGTERM)
    try:
        out = p.communicate(timeout=12)[0]
    except subprocess.TimeoutExpired:
        p.kill(); out = p.communicate()[0]
    return p.returncode, (out or "").strip()[:400]


def run(model_dir: str, backend: str = "mmap", budget: float = 1.0,
        verbose: bool = True, extra=()) -> dict:
    results = {"checks": [], "backend": backend}

    def check(name, ok, detail=""):
        results["checks"].append({"name": name, "ok": bool(ok),
                                 "detail": str(detail)})
        if verbose:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
        return ok

    p, base = _spawn(model_dir, backend, budget, extra)
    guarded = None
    try:
        h = requests.get(base + "/v1/health", timeout=5).json()
        check("GET /v1/health", h.get("status") == "ok"
              and h.get("backend") == backend,
              f"backend={h.get('backend')} experts={h['params']['experts']}")
        check("health 声明会话与采样能力",
              "sessions" in h and "top_k" in h.get("features", []))
        check("GET /v1/models",
              requests.get(base + "/v1/models", timeout=5).json()
              ["data"][0]["id"] == h["model_type"])

        ref = ActivaMoE.from_pretrained(model_dir, backend=backend,
                                       budget_mib=budget)
        try:
            body = {"prompt": "ROMEO: ", "max_new_tokens": 16,
                    "temperature": 0}
            r = requests.post(base + "/v1/generate", json=body, timeout=30)
            j = r.json()
            g = ref.generate("ROMEO: ", max_new_tokens=16)
            check("POST /v1/generate 返回文本", r.ok and "text" in j,
                  repr(j.get("text", "")))
            check("HTTP 结果与本地引擎逐 token 一致",
                  j.get("tokens") == g.tokens,
                  f"{len(j.get('tokens', []))} tokens")
            check("响应携带真实运行统计",
                  "activated_unique" in j.get("stats", {})
                  and j["stats"]["tokens"] == 16,
                  f"pread={j['stats'].get('pread_calls')} "
                  f"mmap_views={j['stats'].get('mmap_views')}")
            j2 = requests.post(base + "/v1/completions", json=body,
                               timeout=30).json()
            check("POST /v1/completions 别名一致",
                  j2["choices"][0]["text"] == j["text"])

            # ---- SSE ----
            pieces, tail = [], None
            with requests.post(base + "/v1/generate",
                               json={**body, "max_new_tokens": 8,
                                     "stream": True},
                               stream=True, timeout=30) as sr:
                for line in sr.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]": break
                    obj = json.loads(payload)
                    if obj.get("done"): tail = obj
                    else: pieces.append(obj["piece"])
            stream_text = "".join(pieces)
            check("SSE 流式收到逐 token 事件", len(pieces) == 8,
                  f"{len(pieces)} chunks: {stream_text!r}")
            check("流式与非流式前缀一致", stream_text == j["text"][:8],
                  f"{stream_text!r} vs {j['text'][:8]!r}")
            check("流式末尾带统计与 [DONE]", tail is not None
                  and "stats" in tail)

            # ---- 并发 ----
            prompts = [f"ROMEO: {chr(65+i)*3} " for i in range(8)]
            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(requests.post, base + "/v1/generate",
                                  json={"prompt": q,
                                        "max_new_tokens": 8}, timeout=30)
                        for q in prompts]
                rs = [f.result() for f in futs]
            ok = all(r.ok for r in rs)
            texts = [r.json().get("text") for r in rs]
            check("并发 8 请求全部成功", ok, f"{sum(ok for r in rs)}/8")
            local = [ref.generate(q, max_new_tokens=8).text for q in prompts]
            check("并发结果与本地串行逐项一致", texts == local)

            # ---- 长 prompt / 错误路径 ----
            rl = requests.post(base + "/v1/generate",
                               json={"prompt": "ROMEO: " * 30,
                                     "max_new_tokens": 8}, timeout=30)
            check("超长 prompt 滑动窗口不崩", rl.ok,
                  f"status={rl.status_code}")
            bad1 = requests.post(base + "/v1/generate",
                                 json={"prompt": 123}, timeout=10)
            bad2 = requests.post(base + "/v1/generate",
                                 json={"prompt": "x",
                                       "max_new_tokens": "abc"}, timeout=10)
            bad3 = requests.get(base + "/v1/nope", timeout=10)
            check("错误输入返回 400 / 未知路径 404",
                  bad1.status_code == 400 and bad2.status_code == 400
                  and bad3.status_code == 404,
                  f"{bad1.status_code}/{bad2.status_code}/{bad3.status_code}")

            st = requests.get(base + "/v1/stats", timeout=10).json()
            check("累计统计随请求增长",
                  st["requests"] >= 12 and st["errors"] >= 2,
                  f"requests={st['requests']} errors={st['errors']}")
            met = requests.get(base + "/v1/metrics", timeout=10).json()
            check("GET /v1/metrics 有延迟分位与 token 计数",
                  met["latency_ms"]["p95"] is not None
                  and met["latency_ms"]["count"] >= 12
                  and met["total_tokens"] > 0,
                  f"p50={met['latency_ms']['p50']} "
                  f"p95={met['latency_ms']['p95']}ms "
                  f"tokens={met['total_tokens']}")

            # ---- 有状态会话 ----
            sc = requests.post(base + "/v1/sessions", json={"seed": 0},
                               timeout=10)
            sid = sc.json().get("session_id")
            check("POST /v1/sessions 创建会话", sc.ok and bool(sid),
                  f"id={sid}")
            sl = requests.get(base + "/v1/sessions", timeout=10).json()
            check("GET /v1/sessions 列出会话",
                  any(x["id"] == sid for x in sl["data"]),
                  f"{len(sl['data'])} active")
            g1 = requests.post(base + "/v1/generate",
                               json={"session_id": sid,
                                     "prompt": "ROMEO: ",
                                     "max_new_tokens": 8}, timeout=30).json()
            g2 = requests.post(base + "/v1/generate",
                               json={"session_id": sid,
                                     "prompt": "JULIET: ",
                                     "max_new_tokens": 8}, timeout=30).json()
            concat = ref.generate("ROMEO: " + g1["text"] + "JULIET: ",
                                  max_new_tokens=8)
            check("会话两轮 KV 复用与拼接一次性逐 token 等价",
                  g2.get("tokens") == concat.tokens,
                  f"r1={g1['text']!r} r2={g2['text']!r}")
            check("会话响应带 session_id 与位置计数",
                  g2.get("session_id") == sid
                  and g2["stats"]["session_positions"] == 31,
                  f"pos={g2['stats'].get('session_positions')}")
            bad_sid = requests.post(base + "/v1/generate",
                                    json={"session_id": "nope",
                                          "prompt": "x"}, timeout=10)
            check("未知 session 返回 404", bad_sid.status_code == 404,
                  f"status={bad_sid.status_code}")
            de = requests.delete(base + "/v1/sessions/" + sid, timeout=10)
            check("DELETE /v1/sessions 删除会话",
                  de.ok and de.json().get("deleted") is True)

            # ---- 长会话超窗边界 ----
            # 会话表是服务进程内的，必须全程走 HTTP（不能混用本地 ref）
            lsid = requests.post(base + "/v1/sessions", json={},
                                 timeout=10).json()["session_id"]
            last_stat = None
            for t in ("ROMEO: ", "JULIET: ", "HAMLET: ", "MACBETH: ",
                      "OTHELLO: ", "LEAR: "):
                rr = requests.post(base + "/v1/generate",
                                   json={"session_id": lsid, "prompt": t,
                                         "max_new_tokens": 6},
                                   timeout=30).json()
                last_stat = rr["stats"]
            check("长会话 KV 有界且标记超窗",
                  last_stat["window_truncated"]
                  and last_stat["kv_entries"] <= 24,
                  f"pos={last_stat['session_positions']} "
                  f"kv={last_stat['kv_entries']} "
                  f"truncated={last_stat['window_truncated']}")
            lr = requests.post(base + "/v1/generate",
                               json={"session_id": lsid, "prompt": "x",
                                     "max_new_tokens": 4}, timeout=30)
            check("超窗会话继续可用不崩", lr.ok,
                  f"status={lr.status_code}")
            requests.delete(base + "/v1/sessions/" + lsid, timeout=10)

            # ---- MoE 分组专家批推理 ----
            bps = ["ROMEO: ", "JULIET: ", "HAMLET: ", "MACBETH: "]
            one = requests.post(base + "/v1/batch_generate",
                                json={"prompts": [bps[0]],
                                      "max_new_tokens": 16},
                                timeout=30).json()
            ref1 = ref.generate(bps[0], max_new_tokens=16)
            check("batch B=1 与逐请求逐 token 一致",
               one["results"][0]["tokens"] == ref1.tokens,
               repr(one["results"][0]["text"]))
            b4 = requests.post(base + "/v1/batch_generate",
                               json={"prompts": bps,
                                     "max_new_tokens": 24},
                               timeout=30).json()
            refs = [ref.generate(q, max_new_tokens=24).tokens for q in bps]
            check("batch B=4 全部与逐请求逐 token 一致",
               [x["tokens"] for x in b4["results"]] == refs,
               f"{sum(a['tokens'] == b for a, b in zip(b4['results'], refs))}/4")
            bb = b4["batch"]
            check("batch 报告真实分组 GEMM 收益",
               bb["expert_gemms"] < bb["naive_gemms"]
               and bb["gemm_saved_pct"] > 0
               and bb["batch_size"] == 4,
               f"{bb['expert_gemms']}/{bb['naive_gemms']} "
               f"省 {bb['gemm_saved_pct']}%")
            vp = ["R", "ROMEO: ", "the king and the queen and the ",
                  "HAMLET: " * 9]
            bv = requests.post(base + "/v1/batch_generate",
                               json={"prompts": vp,
                                     "max_new_tokens": 20},
                               timeout=30).json()
            vref = [ref.generate(q, max_new_tokens=20).tokens for q in vp]
            check("变长 prompt（pad+mask）逐 token 一致",
               [x["tokens"] for x in bv["results"]] == vref)
            sp8 = SamplingParams(temperature=0.9, top_k=5, seed=3)
            bst = requests.post(base + "/v1/batch_generate",
                                json={"prompts": bps,
                                      "max_new_tokens": 12,
                                      "temperature": 0.9, "top_k": 5,
                                      "seed": 3, "strict": True},
                                timeout=30).json()
            sref = [ref.generate(q, max_new_tokens=12,
                                 sampling=sp8).tokens for q in bps]
            check("strict 模式退回逐请求、采样下也一致",
               [x["tokens"] for x in bst["results"]] == sref
               and bst["batch"]["strict"] is True)
            badb = [
                requests.post(base + "/v1/batch_generate",
                              json={"prompts": "x"}, timeout=10),
                requests.post(base + "/v1/batch_generate",
                              json={"prompts": []}, timeout=10),
                requests.post(base + "/v1/batch_generate",
                              json={"prompts": [1, 2]}, timeout=10),
                requests.post(base + "/v1/batch_generate",
                              json={"prompts": bps, "stream": True,
                                    "strict": True}, timeout=10),
                requests.post(base + "/v1/batch_generate",
                              json={"prompts": ["x"] * 65}, timeout=10),
            ]
            check("batch 参数校验全部 400",
               all(r.status_code == 400 for r in badb),
               f"{[r.status_code for r in badb]}")
            # ---- 批量 SSE 流式 ----
            with requests.post(
                    base + "/v1/batch_generate",
                    json={"prompts": bps, "max_new_tokens": 20,
                          "stream": True},
                    stream=True, timeout=40) as bs_r:
                check("batch SSE 返回事件流",
                      bs_r.ok and "text/event-stream" in
                      bs_r.headers.get("Content-Type", ""))
                bs_chunks, bs_tail, bs_done = [], None, False
                for line in bs_r.iter_lines():
                    if not line:
                        continue
                    st = line.decode("utf-8")
                    if st == "data: [DONE]":
                        bs_done = True; break
                    if st.startswith("data: "):
                        bs_ev = json.loads(st[6:])
                        if bs_ev.get("object") == "batch.chunk":
                            bs_chunks.append(bs_ev)
                        elif bs_ev.get("done"):
                            bs_tail = bs_ev
                bs_ref = [ref.generate(q, max_new_tokens=20).tokens
                        for q in bps]
                bs_rec = [[c["tokens"][i] for c in bs_chunks]
                        for i in range(len(bps))]
                check("batch SSE 每步事件数与拼接逐 token 一致",
                      bs_done and len(bs_chunks) == 20 and bs_rec == bs_ref
                      and bs_tail is not None and bs_tail["steps"] == 20,
                      f"bs_chunks={len(bs_chunks)} steps="
                      f"{bs_tail['steps'] if bs_tail else None}")
                check("batch SSE bs_tail 文本与逐请求一致",
                      bs_tail is not None
                      and all(bs_tail["texts"][i] == ref.decode(bs_ref[i])
                              for i in range(len(bps))))
            check("health 声明 batch_stream 能力",
                  "batch_stream" in h.get("features", []))

            # ---- continuous 迭代级调度专项（仅该模式） ----
            if h.get("scheduler") == "continuous":
                cps = [f"OTHELLO: {chr(65 + i)} " for i in range(8)]
                cns = [4, 6, 10, 14, 18, 22, 26, 30]
                cb = [{"prompt": q, "max_new_tokens": n,
                       "seed": 700 + i * 11}
                      for i, (q, n) in enumerate(zip(cps, cns))]
                cref = [ref.generate(q, n, seed=700 + i * 11).tokens
                        for i, (q, n) in enumerate(zip(cps, cns))]
                with ThreadPoolExecutor(max_workers=8) as ex:
                    crs = [f.result().json() for f in [
                        ex.submit(requests.post, base + "/v1/generate",
                                  json=x, timeout=60) for x in cb]]
                check("continuous 不同 max_new_tokens 混批逐 token 一致",
                      [x["tokens"] for x in crs] == cref,
                      f"ns={cns} 一致 "
                      f"{sum(a['tokens'] == b for a, b in zip(crs, cref))}/8")
                # 中途插队：长请求先发，短请求延迟发
                import time as _t
                with ThreadPoolExecutor(max_workers=3) as ex:
                    fl = [ex.submit(requests.post, base + "/v1/generate",
                                    json={"prompt": "LEAR: A ",
                                          "max_new_tokens": 24,
                                          "seed": 810 + i}, timeout=60)
                          for i in range(2)]
                    _t.sleep(0.008)
                    fs = ex.submit(requests.post, base + "/v1/generate",
                                   json={"prompt": "LEAR: B ",
                                         "max_new_tokens": 4,
                                         "seed": 812}, timeout=60)
                    lrs = [f.result().json() for f in fl]
                    srs = fs.result().json()
                lref = [ref.generate("LEAR: A ", 24, seed=810 + i).tokens
                        for i in range(2)]
                sref = ref.generate("LEAR: B ", 4, seed=812).tokens
                check("continuous 中途插队逐 token 一致",
                      [x["tokens"] for x in lrs] == lref
                      and srs["tokens"] == sref)
                cmet = requests.get(base + "/v1/metrics",
                                    timeout=10).json()["dynamic_batch"]
                check("continuous metrics 声明迭代级统计",
                      cmet.get("scheduler") == "continuous"
                      and cmet.get("decode_batches", 0) > 0
                      and cmet.get("max_decode_batch", 0) >= 2
                      and cmet.get("join_window_ms", 0) > 0,
                      f"decode_batches={cmet.get('decode_batches')} "
                      f"max={cmet.get('max_decode_batch')}")
                # 降级：会话/SSE/strict 不进迭代池
                c0 = cmet["requests"]
                csid = requests.post(base + "/v1/sessions", json={},
                                     timeout=10).json()["session_id"]
                requests.post(base + "/v1/generate",
                              json={"session_id": csid, "prompt": "x",
                                    "max_new_tokens": 4}, timeout=20)
                with requests.post(base + "/v1/generate",
                                   json={"prompt": "x",
                                         "max_new_tokens": 4,
                                         "stream": True},
                                   stream=True, timeout=20) as sr2:
                    for line in sr2.iter_lines():
                        if line and b"[DONE]" in line:
                            break
                c1 = requests.get(base + "/v1/metrics", timeout=10)                    .json()["dynamic_batch"]["requests"]
                check("continuous 会话/SSE 自动降级不进迭代池",
                      c1 == c0, f"{c0} -> {c1}")

            check("health 声明自动攒批已开启",
                  h.get("dynamic_batch", {}).get("enabled") is True,
                  str(h.get("dynamic_batch", {}).get("enabled")))
            dps = [f"ROMEO: {chr(65 + i)} " for i in range(8)]
            dref = [ref.generate(q, max_new_tokens=16).tokens
                    for q in dps]
            with ThreadPoolExecutor(max_workers=8) as ex:
                drs = [f.result().json() for f in [
                    ex.submit(requests.post, base + "/v1/generate",
                              json={"prompt": q, "max_new_tokens": 16},
                              timeout=40) for q in dps]]
            check("自动攒批并发 8 请求逐 token 一致",
                  [x["tokens"] for x in drs] == dref,
                  f"{sum(a['tokens'] == b for a, b in zip(drs, dref))}/8")
            sb = [{"prompt": q, "max_new_tokens": 20,
                   "temperature": 0.9, "top_k": 5, "seed": 100 + i * 17}
                  for i, q in enumerate(dps)]
            with ThreadPoolExecutor(max_workers=8) as ex:
                sos = [f.result().json() for f in [
                    ex.submit(requests.post, base + "/v1/generate",
                              json=x, timeout=40) for x in sb]]
            sref = [ref.generate(x["prompt"], 20,
                                 sampling=SamplingParams(
                                     temperature=0.9, top_k=5,
                                     seed=x["seed"])).tokens
                    for x in sb]
            check("自动攒批采样(不同 seed)逐 token 一致",
                  [x["tokens"] for x in sos] == sref,
                  f"{sum(a['tokens'] == b for a, b in zip(sos, sref))}/8")
            met0 = requests.get(base + "/v1/metrics",
                                timeout=10).json()
            check("metrics 暴露攒批统计",
                  met0.get("dynamic_batch", {}).get("enabled") is True
                  and met0["dynamic_batch"]["requests"] >= 16,
                  f"requests={met0['dynamic_batch'].get('requests')} "
                  f"avg_group={met0['dynamic_batch'].get('avg_group')}")
            # 降级：会话 / SSE / strict 都不应进入攒批
            q0 = met0["dynamic_batch"]["requests"]
            sid_d = requests.post(base + "/v1/sessions", json={},
                                  timeout=10).json()["session_id"]
            requests.post(base + "/v1/generate",
                          json={"session_id": sid_d, "prompt": "ROMEO: ",
                                "max_new_tokens": 8}, timeout=20)
            with requests.post(base + "/v1/generate",
                               json={"prompt": "ROMEO: ",
                                     "max_new_tokens": 8,
                                     "stream": True},
                               stream=True, timeout=20) as sr:
                for line in sr.iter_lines():
                    if line and b"[DONE]" in line:
                        break
            requests.post(base + "/v1/generate",
                          json={"prompt": "ROMEO: ",
                                "max_new_tokens": 8, "strict": True},
                          timeout=20)
            q1 = requests.get(base + "/v1/metrics",
                              timeout=10).json()["dynamic_batch"]["requests"]
            check("会话/SSE/strict 自动降级不进攒批", q1 == q0,
                  f"{q0} -> {q1}")

            check("health 声明 batch 能力与上限",
               "batch_generate" in h.get("features", [])
               and h.get("max_batch") == 64)

            # ---- 采样器 ----
            sa = {"prompt": "ROMEO: ", "max_new_tokens": 8,
                  "temperature": 1.0, "seed": 42}
            q1 = requests.post(base + "/v1/generate", json=sa,
                               timeout=30).json()["tokens"]
            q2 = requests.post(base + "/v1/generate", json=sa,
                               timeout=30).json()["tokens"]
            check("同 seed 采样可复现", q1 == q2, f"{q1[:4]}...")
            tk = requests.post(base + "/v1/generate",
                               json={"prompt": "ROMEO: ",
                                     "max_new_tokens": 8,
                                     "top_k": 1}, timeout=30).json()
            check("top_k=1 等价于 greedy",
                  tk["tokens"] == j["tokens"][:8],
                  f"{tk['text']!r}")
            rp = requests.post(base + "/v1/generate",
                               json={"prompt": "ROMEO: ",
                                     "max_new_tokens": 12,
                                     "repetition_penalty": 2.5},
                               timeout=30).json()
            check("repetition_penalty 改变输出",
                  rp["tokens"] != j["tokens"],
                  f"{rp['text']!r}")

            # ---- chat 兼容 ----
            chat = requests.post(base + "/v1/chat/completions",
                                 json={"messages": [
                                     {"role": "user", "content": "ROMEO: "}],
                                     "max_new_tokens": 8}, timeout=30)
            cj = chat.json()
            check("POST /v1/chat/completions OpenAI 风格",
                  chat.ok and "content" in
                  cj["choices"][0]["message"],
                  repr(cj["choices"][0]["message"].get("content")))
        finally:
            ref.close()

        # ---- 护栏：另起一个带 key / 限流的服务 ----
        guarded, gbase = _spawn(model_dir, backend, budget,
                                extra=("--api-key", "sk-test-123",
                                       "--rate-limit", "3"))
        no_key = requests.post(gbase + "/v1/generate",
                               json={"prompt": "x"}, timeout=10)
        with_key = requests.post(
            gbase + "/v1/generate", json={"prompt": "ROMEO: ",
                                          "max_new_tokens": 4},
            headers={"Authorization": "Bearer sk-test-123"}, timeout=10)
        hfree = requests.get(gbase + "/v1/health", timeout=10)
        check("Bearer 鉴权：无 key 401 / 有 key 200 / health 免检",
              no_key.status_code == 401 and with_key.ok
              and hfree.ok,
              f"{no_key.status_code}/{with_key.status_code}/"
              f"{hfree.status_code}")
        # 已消耗 1 个额度（with_key），再发 3 个应出现 429
        codes = [requests.post(
            gbase + "/v1/generate", json={"prompt": "x"},
            headers={"Authorization": "Bearer sk-test-123"},
            timeout=10).status_code for _ in range(3)]
        check("每 IP 每分钟限流生效", 429 in codes, f"codes={codes}")
        rc_g, log_g = _stop(guarded)
        guarded = None
        check("护栏服务 SIGTERM 优雅退出", rc_g == 0, f"exit={rc_g}")
    except Exception as e:
        check("端到端流程无异常", False, repr(e))
    finally:
        if guarded is not None:
            try: _stop(guarded)
            except Exception: pass
        rc, log = _stop(p)
        check("主服务 SIGTERM 优雅退出", rc == 0, f"exit={rc}")
        results["server_log"] = log

    results["passed"] = sum(c["ok"] for c in results["checks"])
    results["total"] = len(results["checks"])
    results["all_ok"] = results["passed"] == results["total"]
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="mmap")
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--scheduler", default="dynamic",
                    choices=("dynamic", "continuous", "off"))
    a = ap.parse_args(argv)
    r = run(a.model, a.backend, a.budget, verbose=not a.json,
            extra=(("--scheduler", a.scheduler) if a.scheduler != "dynamic"
                   else ()))
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print(f"\n结果: {r['passed']}/{r['total']} 通过 "
              f"({'OK' if r['all_ok'] else 'FAILED'})")
    return 0 if r["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
