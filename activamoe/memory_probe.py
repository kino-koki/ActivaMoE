"""内存结构探针：放大权重，在独立子进程里量三种后端的真实 RSS 增量。

**注意**：这里的权重是随机合成的，只用来验证「驻留是否随专家数增长」
这个结构性性质，**不是**语言模型、不代表模型质量。真实权重的正确性
由 `activamoe verify` 和 `activamoe selftest` 负责。

    activamoe memory-probe --out ./big_model --experts 16 --layers 4

输出 JSON：resident / sharded / mmap 各自的 RSS 增量与读盘统计。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def make_big_checkpoint(out_dir: str, layers=4, experts=16, d=128,
                        ff=512, block=24, vocab=62, seed=7):
    """按运行时 schema 生成一份放大的合成 checkpoint。"""
    try:
        from safetensors.numpy import save_file
    except ImportError as e:
        raise SystemExit("需要 safetensors: pip install safetensors") from e
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    p = {}
    p["tok_emb"] = rng.standard_normal((vocab, d)).astype(np.float32) * .08
    p["pos_emb"] = rng.standard_normal((block, d)).astype(np.float32) * .04
    p["ln_f.g"] = np.ones(d, np.float32)
    p["head"] = rng.standard_normal((d, vocab)).astype(np.float32) * .05
    for l in range(layers):
        q = f"L{l}."
        for n, sh, s in (("Wq", (d, d), .05), ("Wk", (d, d), .05),
                         ("Wv", (d, d), .05), ("Wo", (d, d), .05),
                         ("router", (d, experts), .08)):
            p[q + n] = rng.standard_normal(sh).astype(np.float32) * s
        p[q + "ln1.g"] = np.ones(d, np.float32)
        p[q + "ln2.g"] = np.ones(d, np.float32)
        for e in range(experts):
            k = q + f"E{e}."
            p[k + "W1"] = rng.standard_normal((d, ff)).astype(np.float32) * .09
            p[k + "b1"] = np.zeros(ff, np.float32)
            p[k + "W2"] = rng.standard_normal((ff, d)).astype(np.float32) * .09
            p[k + "b2"] = np.zeros(d, np.float32)
    ckpt = os.path.join(out_dir, "big.safetensors")
    save_file(p, ckpt)
    # 字符词表用可打印 ASCII，避免依赖外部语料
    chars = [chr(i) for i in range(32, 32 + vocab)]
    cfg = {"model_type": "tiny_moe_lm", "vocab_size": vocab,
           "max_position_embeddings": block, "hidden_size": d,
           "intermediate_size": ff, "num_hidden_layers": layers,
           "num_experts": experts, "num_experts_per_tok": 2,
           "chars": chars, "synthetic": True}
    with open(os.path.join(out_dir, "big_config.json"), "w",
              encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return ckpt, os.path.join(out_dir, "big_config.json"), cfg


def _rss_mib():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def probe_one(model_dir: str, backend: str, budget: float, tokens: int,
              weight_mode: str = "auto"):
    """在**独立进程**里跑，避免前一个后端污染 RSS。"""
    from .runtime import ActivaMoE
    base = _rss_mib()
    m = ActivaMoE.from_pretrained(model_dir, backend=backend,
                                  budget_mib=budget,
                                  weight_mode=weight_mode)
    after_load = _rss_mib()
    r = m.generate("ROMEO: ", max_new_tokens=tokens)
    after_gen = _rss_mib()
    out = {"backend": backend,
           "rss_base_mib": round(base, 2),
           "rss_after_load_mib": round(after_load, 2),
           "rss_after_gen_mib": round(after_gen, 2),
           "load_delta_mib": round(after_load - base, 2),
           "total_delta_mib": round(after_gen - base, 2),
           "text": r.text,
           "stats": {k: r.stats.get(k) for k in
                     ("pread_calls", "pread_bytes", "mmap_views",
                      "dequant_calls", "dequant_seconds",
                      "materialize_calls", "materialize_fp32_bytes",
                      "resident_expert_mib", "slot_mib",
                      "activated_unique")}}
    m.close()
    return out


def run(model_dir: str, tokens: int = 6, budget: float = 0.0,
        weight_mode: str = "auto"):
    """父进程：为每个后端 fork 一个干净子进程取 RSS。"""
    import subprocess
    rows = []
    for b in ("resident", "sharded", "mmap"):
        code = ("import json;"
                "from activamoe.memory_probe import probe_one;"
                "print(json.dumps(probe_one(%r,%r,%r,%r,%r)))" %
                (model_dir, b, budget, tokens, weight_mode))
        env = dict(os.environ)
        parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = parent + os.pathsep + env.get("PYTHONPATH", "")
        pr = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=180,
                            env=env, cwd=parent)
        if pr.returncode != 0:
            raise RuntimeError(f"{b} 探针失败: {pr.stderr[-500:]}")
        rows.append(json.loads(pr.stdout.strip().splitlines()[-1]))
    same = len({r["text"] for r in rows}) == 1
    res = {"note": "放大权重为随机合成，仅验证内存结构，非语言模型",
           "model_dir": model_dir, "tokens": tokens,
           "budget_mib": budget, "weight_mode": weight_mode,
           "backends_agree": same, "rows": rows}
    if same and len(rows) == 3:
        rd = rows[0]["total_delta_mib"]
        for r in rows[1:]:
            r["vs_resident_mib"] = round(rd - r["total_delta_mib"], 2)
        res["resident_minus_mmap_mib"] = round(
            rows[0]["total_delta_mib"] - rows[2]["total_delta_mib"], 2)
        res["resident_minus_sharded_mib"] = round(
            rows[0]["total_delta_mib"] - rows[1]["total_delta_mib"], 2)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="生成放大合成 checkpoint")
    m.add_argument("--out", required=True)
    m.add_argument("--layers", type=int, default=4)
    m.add_argument("--experts", type=int, default=16)
    m.add_argument("--d", type=int, default=128)
    m.add_argument("--ff", type=int, default=512)
    p = sub.add_parser("probe", help="三后端 RSS 探针")
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", type=int, default=6)
    p.add_argument("--budget", type=float, default=0.0)
    p.add_argument("--weight-mode", default="auto",
                   choices=("auto", "packed", "fp32"))
    a = ap.parse_args(argv)
    if a.cmd == "make":
        ck, cf, _ = make_big_checkpoint(a.out, a.layers, a.experts, a.d, a.ff)
        print(f"生成 {ck} ({os.path.getsize(ck)/2**20:.1f} MiB)")
        print(f"配置 {cf}")
        print("下一步: activamoe convert --checkpoint ... --config ... "
              "--out <model_dir>（config 里已带 chars，无需 --corpus）")
    else:
        print(json.dumps(run(a.model, a.tokens, a.budget, a.weight_mode),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
