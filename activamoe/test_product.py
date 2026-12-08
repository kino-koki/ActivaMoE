"""产品自检（不启服务）：一条命令验证转换、分片、三后端与 wheel。

    python -m activamoe.test_product --checkpoint real_assets/tiny_moe.safetensors \
        --config real_assets/config.json --corpus tinyshakespeare.txt
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tempfile

import numpy as np

from .sampling import SamplingParams, selfcheck
from .converter import convert, verify
from .runtime import ActivaMoE
from .build_wheel import build


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--corpus", required=True)
    a = ap.parse_args(argv)
    tmp = tempfile.mkdtemp(prefix="activamoe_product_")
    checks = []

    def ck(name, ok, detail=""):
        checks.append((name, bool(ok), str(detail)))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")

    try:
        md = os.path.join(tmp, "model")
        convert(a.checkpoint, a.config, md, corpus=a.corpus, quiet=True)
        ck("convert 产出完整目录",
           all(os.path.exists(os.path.join(md, f)) for f in
               ("runtime_config.json", "dense.npz", "manifest.json",
                "shards/L000.ash")))
        v = verify(md, quiet=True)
        ck("分片 SHA256 校验 + 三后端一致", v["backends_agree"],
           f"{v['checked_shards']} 分片, {v['sample_text']!r}")

        outs = {}
        for b in ("resident", "sharded", "mmap"):
            m = ActivaMoE.from_pretrained(md, backend=b, budget_mib=0.3)
            try:
                outs[b] = m.generate("ROMEO: ", max_new_tokens=12)
            finally:
                m.close()
        ck("三后端逐 token 一致",
           len({tuple(o.tokens) for o in outs.values()}) == 1,
           repr(outs["mmap"].text))
        ck("sharded 真的发生了 pread",
           outs["sharded"].stats["pread_calls"] > 0,
           f"{outs['sharded'].stats['pread_calls']} 次")
        ck("mmap 真的建立只读视图",
           outs["mmap"].stats["mmap_views"] > 0,
           f"{outs['mmap'].stats['mmap_views']} 次")
        ck("resident 不读盘",
           outs["resident"].stats["pread_calls"] == 0)
        ck("激活去重集合闭合",
           all(o.stats["activated_unique"] > 0 for o in outs.values()))

        ck("采样器单元自检", all([
            selfcheck()["greedy"] == 1,
            selfcheck()["topk_greedy"] == 1,
            selfcheck()["reproducible"] is True,
            selfcheck()["penalty"] == 2]), str(selfcheck()))

        # 流式 / 会话 / 采样 / 超窗
        m = ActivaMoE.from_pretrained(md, backend="mmap")
        try:
            it, done = m.stream_generate("ROMEO: ", max_new_tokens=8)
            txt = "".join(c.piece for c in it)
            ck("流式与非流式前缀一致",
               txt == outs["mmap"].text[:8], repr(txt))
            ck("流式统计可用", "activated_unique" in done())

            sid = m.create_session()
            r1 = m.session_generate(sid, "ROMEO: ", max_new_tokens=8)
            r2 = m.session_generate(sid, "JULIET: ", max_new_tokens=8)
            concat = m.generate("ROMEO: " + r1.text + "JULIET: ",
                                max_new_tokens=8)
            ck("会话 KV 复用与拼接一次性逐 token 等价",
               r2.tokens == concat.tokens, repr(r2.text))
            ck("会话与一次性首轮一致",
               r1.tokens == outs["mmap"].tokens[:8])

            # 超窗：KV 有界、标记 truncated、仍能继续
            sid2 = m.create_session()
            last = None
            for t in ("ROMEO: ", "JULIET: ", "HAMLET: ", "MACBETH: ",
                      "OTHELLO: ", "LEAR: "):
                last = m.session_generate(sid2, t, max_new_tokens=6)
            ck("长会话 KV 有界且标记超窗",
               last.stats["window_truncated"]
               and last.stats["kv_entries"] <= 24,
               f"pos={last.stats['session_positions']} "
               f"kv={last.stats['kv_entries']}")
            ck("超窗后仍可继续生成",
               len(m.session_generate(sid2, "x", 4).tokens) == 4)
            ck("会话可删除", m.close_session(sid2))

            sp = SamplingParams(temperature=1.0, top_k=5, seed=3)
            a1 = m.generate("ROMEO: ", 8, sampling=sp)
            a2 = m.generate("ROMEO: ", 8, sampling=sp)
            ck("采样同 seed 可复现", a1.tokens == a2.tokens,
               repr(a1.text))
            ck("top_k=1 等价 greedy",
               m.generate("ROMEO: ", 8,
                          sampling=SamplingParams(top_k=1)).tokens
               == outs["mmap"].tokens[:8])
        finally:
            m.close()

        # ---- 量化闭环：转换 -> 校验 -> 三后端 -> 有损质量 ----
        from .quant import quantize_model, quality_report
        qdir = os.path.join(tmp, "int4_model")
        qrep = quantize_model(md, qdir, "int4", "tensor", quiet=True)
        ck("quantize 产出 int4 目录且压缩生效",
           qrep["compression"] > 5.0
           and os.path.exists(os.path.join(qdir, "manifest.json")),
           f"{qrep['compression']}x, {qrep['quant_total_mib']} MiB")
        qv = verify(qdir, quiet=True)
        ck("量化分片 SHA256 + 三后端一致",
           qv["backends_agree"]
           and qv["quant_dtype"] == "int4",
           f"{qv['checked_shards']} 分片 / {qv['quant_dtype']}")
        qouts = {}
        for b in ("resident", "sharded", "mmap"):
            m = ActivaMoE.from_pretrained(qdir, backend=b, budget_mib=0.3)
            try:
                qouts[b] = m.generate("ROMEO: ", max_new_tokens=12)
            finally:
                m.close()
        ck("量化目录三后端逐 token 一致",
           len({tuple(o.tokens) for o in qouts.values()}) == 1,
           repr(qouts["mmap"].text))
        ck("量化路径真的发生反量化",
           qouts["sharded"].stats["dequant_calls"] > 0,
           f"{qouts['sharded'].stats['dequant_calls']} 次")
        mq = ActivaMoE.from_pretrained(qdir, backend="mmap")
        try:
            ck("health 声明量化格式",
               mq.health().get("quant_dtype") == "int4")
        finally:
            mq.close()
        qr = quality_report(md, qdir, seeds=4, tokens=12, quiet=True)
        # ---- 可选 C 整数 GEMM 内核 ----
        from . import native as _nv
        nb = _nv.load_native()
        ck("C 内核可加载且声明 AVX2 分派",
           nb is not None and nb.info()["available"] is True,
           str(nb.info().get("avx2") if nb else None))
        if nb is not None:
            import ctypes as _ct
            from .native import _C8, _C32
            rng0 = np.random.default_rng(5)
            A0 = rng0.integers(-100, 100, (3, 64), dtype=np.int8)
            W0 = rng0.integers(-100, 100, (64, 128), dtype=np.int8)
            C0 = np.zeros((3, 128), np.int32)
            nb.lib.amoe_i8gemm(
                A0.ctypes.data_as(_C8), W0.ctypes.data_as(_C8),
                C0.ctypes.data_as(_C32), 3, 64, 128)
            ck("C int8 累加与 int32 参考逐元素一致（不溢出）",
               np.array_equal(C0,
                              A0.astype(np.int32) @ W0.astype(np.int32)),
               f"max|C|={int(np.abs(C0).max())}")
        # int8 路径：四种量化目录抽两种，逐 token 一致
        for qmd in (os.path.join(tmp, "int4_model"),
                    "model_int4_tensor") if os.path.isdir(
                        "model_int4_tensor") else (os.path.join(tmp, "int4_model"),):
            f0 = ActivaMoE.from_pretrained(
                qmd, backend="resident", weight_mode="fp32")
            f1 = ActivaMoE.from_pretrained(
                qmd, backend="resident", weight_mode="packed",
                gemm_backend="int8")
            try:
                g0 = f0.generate("ROMEO: ", max_new_tokens=24)
                g1 = f1.generate("ROMEO: ", max_new_tokens=24)
                ck(f"C int8 路径与 fp32 展开逐 token 一致 "
                   f"({os.path.basename(qmd)})",
                   g0.tokens == g1.tokens
                   and (f1.native is None
                        or g1.stats["int8_gemm_calls"] > 0),
                   f"C调用={g1.stats['int8_gemm_calls']}")
                ck("health 声明 gemm_backend 与 native 状态",
                   f1.health().get("gemm_backend") == "int8"
                   and isinstance(f1.health().get("native"), dict))
            finally:
                f0.close(); f1.close()
        # 降级：空缓存 + 假编译器，服务仍可用且输出一致
        _old_cache = os.environ.get("ACTIVAMOE_NATIVE_CACHE")
        _old_cc = os.environ.get("ACTIVAMOE_CC")
        _tmpc = tempfile.mkdtemp(prefix="amoe_native_degrade_")
        try:
            os.environ["ACTIVAMOE_NATIVE_CACHE"] = _tmpc
            os.environ["ACTIVAMOE_CC"] = "/nonexistent/cc-xyz"
            ck("无编译器时 C 内核优雅降级",
               _nv.load_native(force=True) is None
               and _nv.native_info()["available"] is False,
               _nv.native_info().get("reason", "")[:60])
            dg = ActivaMoE.from_pretrained(
                os.path.join(tmp, "int4_model"), backend="resident",
                weight_mode="packed", gemm_backend="int8")
            try:
                ck("降级后 model.native 为 None 且不报错",
                   dg.native is None)
                ck("降级后输出与 fp32 展开逐 token 一致",
                   dg.generate("ROMEO: ", 16).tokens
                   == ActivaMoE.from_pretrained(
                       os.path.join(tmp, "int4_model"),
                       backend="resident",
                       weight_mode="fp32").generate(
                           "ROMEO: ", 16).tokens)
            finally:
                dg.close()
        finally:
            for k, v in (("ACTIVAMOE_NATIVE_CACHE", _old_cache),
                         ("ACTIVAMOE_CC", _old_cc)):
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v
            shutil.rmtree(_tmpc, ignore_errors=True)
            _nv.load_native(force=True)
            ck("恢复后 C 内核重新可用",
               _nv.native_info()["available"] is True)
        # on_step 回调（batch SSE 的内核侧）
        from .batch import BatchEngine
        bme = ActivaMoE.from_pretrained(
            os.path.join(tmp, "int4_model"), backend="mmap")
        try:
            seen = []
            br = BatchEngine(bme).batch_generate(
                ["ROMEO: ", "JULIET: "], 10,
                on_step=lambda t, ts: seen.append((t, list(ts))))
            ck("batch on_step 每步回调且顺序正确",
               len(seen) == 10
               and [t for t, _ in seen] == list(range(10))
               and all(len(ts) == 2 for _, ts in seen)
               and [ts[0] for _, ts in seen]
               == br.results[0].tokens,
               f"steps={len(seen)}")
        finally:
            bme.close()

        # ---- 迭代级连续批处理调度器 ----
        from .continuous import ContinuousScheduler
        from concurrent.futures import ThreadPoolExecutor
        cm = ActivaMoE.from_pretrained(md, backend="mmap",
                                       budget_mib=0.3)
        try:
            cs = ContinuousScheduler(cm, max_batch=16,
                                    join_window_ms=2.0)
            try:
                cqs = [f"OTHELLO: {chr(65 + i)} " for i in range(8)]
                cns = [4, 6, 10, 14, 18, 22, 26, 30]
                css = [700 + i * 11 for i in range(8)]
                cref = [cm.generate(q, n, seed=ss).tokens
                        for q, n, ss in zip(cqs, cns, css)]
                with ThreadPoolExecutor(max_workers=8) as ex:
                    cres = [f.result() for f in [
                        ex.submit(cs.submit, q, n, SamplingParams(), ss)
                        for q, n, ss in zip(cqs, cns, css)]]
                ck("continuous 不同 n 混批逐 token 一致",
                   [g.tokens for g in cres] == cref,
                   f"ns={cns}")
                stc = cs.stats()
                ck("continuous 统计声明迭代数与最大批",
                   stc["scheduler"] == "continuous"
                   and stc["decode_batches"] > 0
                   and stc["max_decode_batch"] >= 2
                   and stc["completed"] == 8
                   and stc["join_window_ms"] > 0,
                   f"iters={stc['decode_batches']} "
                   f"max={stc['max_decode_batch']}")
                ck("continuous 不同 n 确实合到同一 decode 批",
                   stc["max_decode_batch"] >= 4
                   and stc["gemm_saved_pct"] > 0,
                   f"max={stc['max_decode_batch']} "
                   f"省{stc['gemm_saved_pct']}%")
                # 中途插队
                with ThreadPoolExecutor(max_workers=3) as ex:
                    fl = [ex.submit(cs.submit, "LEAR: A ", 24,
                                    SamplingParams(), 810 + i)
                          for i in range(2)]
                    __import__("time").sleep(0.01)
                    fs = ex.submit(cs.submit, "LEAR: B ", 4,
                                   SamplingParams(), 812)
                    lr = [f.result() for f in fl]
                    sr = fs.result()
                lref = [cm.generate("LEAR: A ", 24,
                                    seed=810 + i).tokens for i in range(2)]
                ck("continuous 中途插队逐 token 一致",
                   [g.tokens for g in lr] == lref
                   and sr.tokens == cm.generate(
                       "LEAR: B ", 4, seed=812).tokens)
            finally:
                cs.stop()
            ck("continuous 停止后 submit 返回 None（可降级）",
               cs.submit("x", 4, SamplingParams(), 0) is None)
        finally:
            cm.close()

        # ---- 可插拔缓存策略（运行时 / 离线同源）----
        from .policies import POLICIES as _POL, simulate as _sim
        _repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cp_dir = os.path.join(tmp, "int4_model")
        base_cp = ActivaMoE.from_pretrained(
            cp_dir, backend="sharded", budget_mib=0.3)
        try:
            ref_t = base_cp.generate("ROMEO: ", 24).tokens
            ck("health 声明默认 cache_policy=lru",
               base_cp.health().get("cache_policy") == "lru")
            for pol in ("fifo", "lfu_online", "shallow_first",
                        "session_ttl_pin"):
                mx = ActivaMoE.from_pretrained(
                    cp_dir, backend="sharded", budget_mib=0.3,
                    cache_policy=pol)
                try:
                    ck(f"--cache-policy {pol} 输出与默认逐 token 一致",
                       mx.generate("ROMEO: ", 24).tokens == ref_t
                       and mx.health()["cache_policy"] == pol)
                finally:
                    mx.close()
        finally:
            base_cp.close()
        # 同源抽查：同 trace、同预算下运行时命中数 == 离线模拟
        from .trace import record_one as _ro
        from .runtime import _shard_body_bytes as _sbb
        probe = ActivaMoE.from_pretrained(
            os.path.join(_repo, "served_model"), backend="sharded",
            budget_mib=0.3)
        try:
            ev, _, _ = _ro(probe, "ROMEO: AB ", 32, 0)
            seq = [(e["layer"], e["expert"]) for e in ev]
            eb = _sbb(probe.config)
            cap = 4
            bud = cap * eb / 2**20
            for pol in ("lru", "lfu_online", "shallow_first"):
                mm = ActivaMoE.from_pretrained(
                    os.path.join(_repo, "served_model"),
                    backend="sharded", budget_mib=bud,
                    cache_policy=pol)
                try:
                    buf = bytearray(mm.store.slot_bytes)
                    hits = 0
                    for k in seq:
                        before = mm.store.stats["cache_hits"]
                        mm.store.get(k[0], k[1], {}, buf)
                        hits += mm.store.stats["cache_hits"] - before
                    off = _sim(seq, cap, pol, mm.store.slot_bytes,
                               n_layers=mm.config.L, ttl=16)
                    ck(f"运行时与离线策略同源 [{pol}]",
                       hits == off["hits"],
                       f"runtime={hits} offline={off['hits']}")
                finally:
                    mm.close()
        finally:
            probe.close()

        # ---- 透明自动攒批器 ----
        from .batch import BatchEngine
        from .dynamic import DynamicBatcher
        dm = ActivaMoE.from_pretrained(md, backend="mmap",
                                       budget_mib=0.3)
        calls = []

        def runner(prompts, n, sp, seeds):
            calls.append((list(prompts), n, list(seeds)))
            be2 = BatchEngine(dm)
            return list(be2.batch_generate(
                prompts, n, sp, sp.seed, seeds=seeds).results)

        dy = DynamicBatcher(runner, window_ms=25, max_batch=8)
        try:
            from concurrent.futures import ThreadPoolExecutor
            sp0 = SamplingParams()
            qs = [f"ROMEO: {chr(65 + i)} " for i in range(6)]
            with ThreadPoolExecutor(max_workers=6) as ex:
                gs = [f.result() for f in [
                    ex.submit(dy.submit, q, 12, sp0, 100 + i * 9)
                    for i, q in enumerate(qs)]]
            loc = [dm.generate(q, 12).tokens for q in qs]
            ck("攒批器同构请求合并成一组且逐 token 一致",
               len(calls) == 1 and len(calls[0][0]) == 6
               and [g.tokens for g in gs] == loc,
               f"groups={len(calls)} size={len(calls[0][0]) if calls else 0}")
            st = dy.stats()
            ck("攒批统计如实报告合并率与等待",
               st["groups"] == 1 and st["merged_pct"] > 0
               and st["avg_wait_ms"] >= 0,
               f"merged={st['merged_pct']}% wait={st['avg_wait_ms']}ms")
            calls.clear()
            sp1 = SamplingParams(temperature=0.9, top_k=5)
            with ThreadPoolExecutor(max_workers=4) as ex:
                sg = [f.result() for f in [
                    ex.submit(dy.submit, qs[i], 12, sp1, 200 + i * 7)
                    for i in range(4)]]
            sr = [dm.generate(qs[i], 12, sampling=SamplingParams(
                temperature=0.9, top_k=5, seed=200 + i * 7)).tokens
                for i in range(4)]
            ck("不同 seed 同参合组且采样逐 token 一致",
               len(calls) == 1 and [g.tokens for g in sg] == sr,
               f"groups={len(calls)}")
            calls.clear()
            sps = [SamplingParams(top_k=k) for k in (1, 2, 3, 4)]
            with ThreadPoolExecutor(max_workers=4) as ex:
                for i in range(4):
                    ex.submit(dy.submit, qs[i], 8, sps[i], i).result()
            ck("异构采样参数拆成不同组",
               len(calls) == 4 and all(len(c[0]) == 1 for c in calls),
               f"groups={len(calls)} sizes={[len(c[0]) for c in calls]}")
        finally:
            dy.stop()
            dm.close()

        # ---- MoE 分组专家批推理内核 ----
        bm = ActivaMoE.from_pretrained(md, backend="mmap",
                                       budget_mib=0.3)
        try:
            be = BatchEngine(bm)
            saves = []
            for B in (1, 2, 4, 8):
                ps = [f"ROMEO: {chr(65 + i)} " for i in range(B)]
                br = be.batch_generate(ps, max_new_tokens=16)
                rr = [bm.generate(q, max_new_tokens=16).tokens
                      for q in ps]
                ck(f"batch B={B} 与逐请求逐 token 一致",
                   [x.tokens for x in br.results] == rr,
                   f"GEMM 省 {br.stats['gemm_saved_pct']}%")
                saves.append(br.stats["gemm_saved_pct"])
            ck("分组收益随 batch 增大单调上升",
               all(saves[i] <= saves[i + 1]
                   for i in range(len(saves) - 1))
               and saves[-1] > 50, str(saves))
            vp = ["R", "ROMEO: ", "the king and the queen and the ",
                  "HAMLET: " * 9]
            bv = be.batch_generate(vp, max_new_tokens=20)
            ck("变长 prompt pad+mask 一致",
               [x.tokens for x in bv.results]
               == [bm.generate(q, 20).tokens for q in vp])
            st = be.batch_generate(vp[:2], 12, strict=True)
            ck("strict 退回逐请求", st.stats["strict"] is True)
        finally:
            bm.close()

        # ---- packed 常驻：内存形态、逐 bit 一致、auto 自适应 ----
        pp = {}
        for b in ("resident", "sharded", "mmap"):
            for wm in ("fp32", "packed"):
                mm = ActivaMoE.from_pretrained(
                    qdir, backend=b, budget_mib=0.3, weight_mode=wm)
                try:
                    pp[f"{b}/{wm}"] = (
                        mm.generate("ROMEO: ", max_new_tokens=16),
                        mm.store.weight_mode_effective,
                        mm.store._expert_bytes)
                finally:
                    mm.close()
        ck("packed 与 fp32 展开逐 token 完全一致",
           all(pp[f"{b}/packed"][0].tokens
               == pp[f"{b}/fp32"][0].tokens
               for b in ("resident", "sharded", "mmap")),
           repr(pp["resident/packed"][0].text))
        ck("packed 常驻字节显著低于 fp32 展开",
           pp["resident/packed"][2] < pp["resident/fp32"][2] // 4,
           f"{pp['resident/packed'][2]}B vs "
           f"{pp['resident/fp32'][2]}B")
        au = {}
        for b in ("resident", "sharded", "mmap"):
            mm = ActivaMoE.from_pretrained(qdir, backend=b,
                                           budget_mib=0.3)
            try:
                au[b] = mm.store.weight_mode_effective
            finally:
                mm.close()
        ck("auto 按后端自适应（resident=packed / 其余=fp32）",
           au == {"resident": "packed", "sharded": "fp32",
                  "mmap": "fp32"}, str(au))
        ck("packed 路径真的发生临时展开",
           pp["resident/packed"][0].stats["materialize_calls"] > 0,
           f"{pp['resident/packed'][0].stats['materialize_calls']} 次")
        mh = ActivaMoE.from_pretrained(qdir, backend="resident")
        try:
            ck("health 声明 effective weight_mode",
               mh.health().get("weight_mode_effective") == "packed")
        finally:
            mh.close()

        ck("质量报告如实标记有损与分岔",
           qr["dtype"] == "int4"
           and qr["diverged_seeds"] > 0
           and "first_diverge" in qr,
           f"分岔 {qr['diverged_seeds']}/{qr['seeds']}, "
           f"greedy@{qr['greedy_diverge_at']}")
        # 量化目录真起服务发一个请求
        try:
            import socket as _sock
            import requests as _rq
            so = _sock.socket(); so.bind(("127.0.0.1", 0))
            pp = so.getsockname()[1]; so.close()
            cp = subprocess.Popen(
                [sys.executable, "-m", "activamoe.cli", "serve",
                 "--model", qdir, "--port", str(pp), "--quiet"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                text=True)
            bb = f"http://127.0.0.1:{pp}"
            hh = None
            for _ in range(150):
                try:
                    r0 = _rq.get(bb + "/v1/health", timeout=1)
                    if r0.ok: hh = r0.json(); break
                except Exception: pass
                time.sleep(.1)
            ck("量化目录能起服务且声明 dtype",
               hh is not None and hh.get("quant_dtype") == "int4",
               f"dtype={hh.get('quant_dtype') if hh else None}")
            if hh:
                rr = _rq.post(bb + "/v1/generate",
                              json={"prompt": "ROMEO: ",
                                    "max_new_tokens": 8}, timeout=30)
                ck("量化服务生成与本地量化引擎一致",
                   rr.ok and rr.json().get("tokens")
                   == qouts["mmap"].tokens[:8],
                   repr(rr.json().get("text") if rr.ok else ""))
            cp.send_signal(signal.SIGTERM)
            try: cp.communicate(timeout=20)
            except subprocess.TimeoutExpired: cp.kill()
        except Exception as e:
            ck("量化服务冒烟无异常", False, repr(e))

        # 多进程池轻量冒烟：真起 2 worker，发一个请求，级联退出
        try:
            import socket as _sock
            import requests as _rq
            so = _sock.socket(); so.bind(("127.0.0.1", 0))
            pp = so.getsockname()[1]; so.close()
            cp = subprocess.Popen(
                [sys.executable, "-m", "activamoe.cli", "serve",
                 "--model", md, "--port", str(pp), "--workers", "2",
                 "--quiet"], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, text=True)
            bb = f"http://127.0.0.1:{pp}"
            hh = None
            for _ in range(150):
                try:
                    r0 = _rq.get(bb + "/v1/health", timeout=1)
                    if r0.ok: hh = r0.json(); break
                except Exception: pass
                time.sleep(.1)
            ck("多进程池起 2 worker 并就绪",
               hh is not None and hh.get("workers") == 2
               and hh.get("mode") == "worker-pool",
               f"workers={hh.get('workers') if hh else None}")
            if hh:
                rr = _rq.post(bb + "/v1/generate",
                              json={"prompt": "ROMEO: ",
                                    "max_new_tokens": 8}, timeout=30)
                ck("多进程池能生成且与单进程一致",
                   rr.ok and rr.json().get("tokens")
                   == outs["mmap"].tokens[:8],
                   repr(rr.json().get("text") if rr.ok else ""))
            cp.send_signal(signal.SIGTERM)
            try: cp.communicate(timeout=20)
            except subprocess.TimeoutExpired: cp.kill()
            ck("池级联退出无异常", cp.returncode == 0,
               f"exit={cp.returncode}")
        except Exception as e:
            ck("多进程池冒烟无异常", False, repr(e))

        # wheel 构建 + 安装 + 脱离源码 import
        wd = os.path.join(tmp, "dist")
        whl = build(wd)
        inst = os.path.join(tmp, "install")
        pr = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet",
             "--no-deps", "--target", inst, whl],
            capture_output=True, text=True, timeout=120)
        ck("wheel 可被 pip 安装", pr.returncode == 0,
           os.path.basename(whl))
        env = dict(os.environ)
        env["PYTHONPATH"] = inst + os.pathsep + env.get("PYTHONPATH", "")
        pr2 = subprocess.run(
            [sys.executable, "-c",
             "import activamoe,os;assert '%s' in activamoe.__file__;"
             "print(activamoe.__version__)" % inst],
            capture_output=True, text=True, timeout=60, env=env,
            cwd=tmp)
        ck("脱离源码目录可 import", pr2.returncode == 0,
           (pr2.stdout or pr2.stderr).strip()[:80])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n = sum(c[1] for c in checks)
    print(f"\n产品自检: {n}/{len(checks)} 通过 "
          f"({'OK' if n == len(checks) else 'FAILED'})")
    return 0 if n == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
