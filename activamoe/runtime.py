"""ActivaMoE 运行时：只依赖 numpy 的可部署推理引擎。

三种后端，同一个前向实现：

- ``resident`` 全量专家常驻内存（对照 / 小模型够快时）
- ``sharded`` 专家权重只放磁盘，按 router 真实激活 ``os.pread``
- ``mmap``   层文件只读 mmap，专家张量是**视图**，由内核按页按需调页，
             进程堆里没有专家副本 —— 这是最接近生产的部署模式

核心保证：三种后端用**同一个** ``_forward_step``，唯一差别是
``provider(l, e)`` 从哪里取专家权重，因此输出逐 token 一致。
"""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import struct
import threading
import time
from collections import OrderedDict
from .policies import POLICIES as _CACHE_POLICIES
from .policies import VictimSelector
from dataclasses import dataclass, field
from typing import Iterator

from .sampling import SamplingParams, sample
from .stops import StopCondition, _parse_eos as _parse_eos_ids
from .manifest import load_manifest
from .version import (VERSION as PKG_VERSION, DISPLAY_VERSION,
                      LICENSE_ID)

import numpy as np

MAGIC = b"AMOE"
VERSION = 1
HEADER = struct.Struct("<4sHHHHHHIIII16s")   # 48 bytes
F4 = np.dtype("<f4")
COUNTERS = ("pread_calls", "pread_bytes", "pread_seconds", "cache_hits",
            "cache_evictions", "token_dedup", "mmap_views",
            "dequant_calls", "dequant_seconds",
            "materialize_calls", "materialize_fp32_bytes",
            "materialize_seconds", "int8_gemm_calls",
            "int8_gemm_seconds")


# ---------------------------------------------------------------- 配置
@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_experts: int
    num_experts_per_tok: int
    max_position_embeddings: int
    chars: list
    model_type: str = "tiny_moe_lm"
    eos_token_id: tuple = ()       # 可选：runtime_config.json 的默认停止 token

    @property
    def d(self): return self.hidden_size

    @property
    def ff(self): return self.intermediate_size

    @property
    def L(self): return self.num_hidden_layers

    @property
    def E(self): return self.num_experts

    @property
    def k(self): return self.num_experts_per_tok

    @classmethod
    def load(cls, path: str):
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        if not isinstance(j, dict):
            raise ValueError(f"{path} 顶层必须是 JSON 对象")
        # 兼容 HF 风格字段名与我们自己的运行时配置
        def g(*names, default=None):
            for n in names:
                if n in j:
                    return j[n]
            return default

        def req_int(*names):
            """取必需的正整数字段，缺字段/类型错都给可操作中文提示。

            以前直接 ``int(g(...))``，缺字段会抛 TypeError('NoneType')
            并打一屏 traceback（CLI 的 except 也没接 TypeError）。
            """
            raw = g(*names)
            if raw is None:
                raise ValueError(
                    f"runtime_config.json 缺少必需字段 {names[0]}"
                    + (f"（也可用 {', '.join(names[1:])}）"
                       if len(names) > 1 else ""))
            if isinstance(raw, bool):
                raise ValueError(f"{names[0]} 必须是正整数（当前 {raw!r}）")
            try:
                v = int(raw)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{names[0]} 必须是正整数（当前 {raw!r}）") from None
            if isinstance(raw, float) and (raw != v or raw != raw):
                raise ValueError(f"{names[0]} 必须是正整数（当前 {raw!r}）")
            if v <= 0:
                raise ValueError(f"{names[0]} 必须是正整数（当前 {raw!r}）")
            return v

        chars = g("chars", "tokenizer_chars")
        if chars is None and isinstance(j.get("tokenizer"), dict):
            chars = j["tokenizer"].get("chars")
        if chars is None:
            raise ValueError("配置缺少 chars（字符词表），无法 encode/decode")
        if not isinstance(chars, (list, tuple)) or not chars or \
                not all(isinstance(c, str) and len(c) == 1 for c in chars):
            raise ValueError("chars 必须是非空的单字符数组")
        if len(set(chars)) != len(chars):
            raise ValueError("chars 存在重复字符，字符词表无法一一映射")
        cfg = cls(
            vocab_size=req_int("vocab_size", "vocab"),
            hidden_size=req_int("hidden_size", "d_model"),
            intermediate_size=req_int("intermediate_size", "d_ff"),
            num_hidden_layers=req_int("num_hidden_layers", "layers"),
            num_experts=req_int("num_experts", "experts"),
            num_experts_per_tok=req_int("num_experts_per_tok", "topk"),
            max_position_embeddings=req_int(
                "max_position_embeddings", "block"),
            chars=list(chars),
            model_type=str(g("model_type", default="tiny_moe_lm")),
            eos_token_id=_parse_eos_ids(
                g("eos_token_id", "eos_token_ids")),
        )
        # 启动前一致性校验：否则要到权重加载/前向才炸出莫名 shape 错误
        if cfg.vocab_size != len(cfg.chars):
            raise ValueError(
                f"vocab_size={cfg.vocab_size} 与 chars 长度 "
                f"{len(cfg.chars)} 不一致（token id 会越界）")
        if cfg.num_experts_per_tok > cfg.num_experts:
            raise ValueError(
                f"num_experts_per_tok={cfg.num_experts_per_tok} 大于 "
                f"num_experts={cfg.num_experts}")
        bad_eos = [t for t in cfg.eos_token_id if t >= cfg.vocab_size]
        if bad_eos:
            raise ValueError(
                f"eos_token_id {bad_eos} 超出 vocab_size={cfg.vocab_size}")
        return cfg

    def to_dict(self):
        return {
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "max_position_embeddings": self.max_position_embeddings,
            "chars": self.chars,
            **({"eos_token_id": list(self.eos_token_id)}
               if self.eos_token_id else {}),
        }


# ---------------------------------------------------------------- 分片
def _shard_body_bytes(cfg: ModelConfig) -> int:
    return 4 * (cfg.d * cfg.ff + cfg.ff + cfg.ff * cfg.d + cfg.d)


def _slot_bytes(cfg: ModelConfig, page: int = 4096) -> int:
    n = HEADER.size + _shard_body_bytes(cfg)
    return int(math.ceil(n / page) * page)


def pack_expert(cfg: ModelConfig, arrays: dict) -> bytes:
    """把 W1/b1/W2/b2 打包成带校验头的分片。"""
    parts = [np.ascontiguousarray(arrays[n], dtype=F4).tobytes()
             for n in ("W1", "b1", "W2", "b2")]
    body = b"".join(parts)
    sha = hashlib.sha256(body).digest()[:16]
    head = HEADER.pack(MAGIC, VERSION, 0, 0, cfg.d, cfg.ff, cfg.k,
                       *(len(p) for p in parts), sha)
    blob = head + body
    return blob + bytes(_slot_bytes(cfg) - len(blob))


class ExpertStore:
    """按层稀疏文件 + 三种取数后端。线程安全（服务并发用）。"""

    def __init__(self, model_dir: str, cfg: ModelConfig,
                 backend: str = "sharded", budget_mib: float = 0.0,
                 manifest: dict | None = None,
                 weight_mode: str = "auto",
                 gemm_backend: str = "fp32",
                 cache_policy: str = "lru"):
        assert backend in ("resident", "sharded", "mmap"), backend
        assert cache_policy in _CACHE_POLICIES, cache_policy
        self.cache_policy = cache_policy
        self.dir = model_dir
        self.cfg = cfg
        self.backend = backend
        self.manifest = manifest or {}
        # 量化目录清单里带自己的 slot_bytes；fp32 老目录按公式推
        self.slot_bytes = int(self.manifest.get(
            "slot_bytes", _slot_bytes(cfg)))
        self.quant_dtype = self.manifest.get("quant_dtype", "fp32")
        self.quant_axis = self.manifest.get("quant_axis", None)
        self.quantized = self.quant_dtype != "fp32"
        assert weight_mode in ("auto", "packed", "fp32"), weight_mode
        # packed：量化权重以 int8/int4 字节常驻，@ 时临时展开 fp32。
        # auto 按后端自适应：
        #   resident —— 全量专家常驻，packed 省 3~5 倍内存，收益最大；
        #   sharded/mmap —— 本来只驻留少量热专家，存展开后的 fp32
        #     反而避免每次 @ 重复反量化，RSS 实测也更低。
        # 实测依据见 packed_memory.json / packed_latency_repeat.json。
        self.weight_mode = weight_mode
        assert gemm_backend in ("fp32", "int8"), gemm_backend
        self.gemm_backend = gemm_backend
        if weight_mode == "packed":
            self.packed = bool(self.quantized)
        elif weight_mode == "fp32":
            self.packed = False
        else:
            self.packed = bool(self.quantized and backend == "resident")
        self.weight_mode_effective = (
            "packed" if self.packed else "fp32")
        self.paths = [os.path.join(model_dir, "shards", f"L{l:03d}.ash")
                      for l in range(cfg.L)]
        self.budget = int(budget_mib * 2**20)
        self._lock = threading.RLock()
        self._fds = []
        self._maps = []
        self._resident = {}
        self._slot = OrderedDict()
        self._slot_bytes = 0
        # 与 policies.py 离线模拟同源；默认 lru，行为与旧版逐位一致
        self.victim = VictimSelector(cache_policy, n_layers=cfg.L, ttl=16)
        if self.packed and self.manifest.get("shards"):
            # LRU 预算按真实驻留字节（编码权重 + bias + scale），
            # 不按 fp32 展开后的尺寸，否则预算账会虚高 4~8 倍
            self._expert_bytes = int(
                self.manifest["shards"][0]["bytes"])
        else:
            self._expert_bytes = _shard_body_bytes(cfg)
        self.reset_stats()

        for p in self.paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"分片文件不存在: {p}")
            self._fds.append(os.open(p, os.O_RDONLY))
            if backend == "mmap":
                f = open(p, "rb")
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                self._maps.append((f, mm))
        if backend == "resident":
            for l in range(cfg.L):
                for e in range(cfg.E):
                    self._resident[(l, e)] = self._parse(self._pread(l, e))

    # ---------------- 统计 ----------------
    def reset_stats(self):
        self.stats = {
            "pread_calls": 0, "pread_bytes": 0, "pread_seconds": 0.0,
            "cache_hits": 0, "cache_evictions": 0, "token_dedup": 0,
            "activated_reads": set(), "mmap_views": 0,
            "dequant_calls": 0, "dequant_seconds": 0.0,
            "materialize_calls": 0, "materialize_fp32_bytes": 0,
            "materialize_seconds": 0.0,
            "int8_gemm_calls": 0, "int8_gemm_seconds": 0.0,
        }

    def snapshot(self):
        s = dict(self.stats)
        s["activated_unique"] = len(s.pop("activated_reads"))
        s["slot_entries"] = len(self._slot)
        s["slot_mib"] = self._slot_bytes / 2**20
        s["backend"] = self.backend
        s["quant_dtype"] = self.quant_dtype
        s["quant_axis"] = self.quant_axis
        s["weight_mode"] = self.weight_mode
        s["weight_mode_effective"] = self.weight_mode_effective
        s["packed"] = self.packed
        s["expert_bytes"] = self._expert_bytes
        s["gemm_backend"] = self.gemm_backend
        s["cache_policy"] = self.cache_policy
        s["budget_mib"] = self.budget / 2**20
        s["resident_expert_mib"] = (
            len(self._resident) * self._expert_bytes / 2**20)
        return s

    # ---------------- 读 / 解析 ----------------
    def _pread(self, l: int, e: int, buf: bytearray | None = None):
        fd = self._fds[l]
        off = e * self.slot_bytes
        n = self.slot_bytes
        dst = buf if buf is not None else bytearray(n)
        got, t = 0, time.perf_counter()
        while got < n:
            chunk = os.pread(fd, n - got, off + got)
            if not chunk:
                break
            dst[got:got + len(chunk)] = chunk
            got += len(chunk)
        self.stats["pread_seconds"] += time.perf_counter() - t
        self.stats["pread_calls"] += 1
        self.stats["pread_bytes"] += got
        return dst

    def _view(self, l: int, e: int):
        """mmap 视图：不复制字节，由内核按需调页。"""
        mm = self._maps[l][1]
        base = e * self.slot_bytes
        self.stats["mmap_views"] += 1
        return memoryview(mm)[base:base + self.slot_bytes]

    def _parse(self, raw, copy: bool = True):
        # 按 magic 分派：fp32 V1 老路径 / 量化 V2 反量化路径。
        # 两者都返回同形 fp32 dict，上层前向完全不用改。
        from .quant import QMAGIC, parse_expert
        magic = bytes(raw[:4])
        if magic == QMAGIC:
            t = time.perf_counter()
            ep = parse_expert(raw, self.cfg, packed=self.packed,
                              owner=self if self.packed else None)
            with self._lock:
                self.stats["dequant_seconds"] += time.perf_counter() - t
                self.stats["dequant_calls"] += 1
            return ep
        c = self.cfg
        (magic, ver, _l, _e, d, ff, k,
         n1, n2, n3, n4, sha) = HEADER.unpack_from(raw, 0)
        if magic != MAGIC:
            raise ValueError("分片 magic 错误，模型目录损坏")
        if ver != VERSION:
            raise ValueError(f"分片版本 {ver} 不受支持（需要 {VERSION}）")
        if (d, ff, k) != (c.d, c.ff, c.k):
            raise ValueError(f"分片形状 {(d, ff, k)} 与配置 "
                             f"{(c.d, c.ff, c.k)} 不符")
        off = HEADER.size
        body = bytes(raw[off:off + n1 + n2 + n3 + n4])
        if hashlib.sha256(body).digest()[:16] != sha:
            raise ValueError(f"分片 SHA256 校验失败（层/专家权重损坏）")
        out, pos = {}, off
        for name, n, shape in (("W1", n1, (c.d, c.ff)),
                              ("b1", n2, (c.ff,)),
                              ("W2", n3, (c.ff, c.d)),
                              ("b2", n4, (c.d,))):
            arr = np.frombuffer(raw, dtype=F4, count=n // 4,
                                offset=pos).reshape(shape)
            out[name] = arr.copy() if copy else arr
            pos += n
        return out

    def get(self, l: int, e: int, token_local: dict, buf: bytearray):
        """provider：唯一随后端变化的地方。"""
        key = (l, e)
        with self._lock:
            self.stats["activated_reads"].add(key)
            if key in token_local:
                self.stats["token_dedup"] += 1
                return token_local[key]
            if self.backend == "resident":
                ep = self._resident[key]
                token_local[key] = ep
                return ep
            elif self.backend == "mmap" and not self.quantized:
                # fp32：mmap 由内核页缓存充当缓存，不在 Python 层持有视图，
                # 否则视图会钉住 mmap 导致 close 失败，也失去按需调页语义
                ep = self._parse(self._view(l, e), copy=False)
                token_local[key] = ep
                return ep
            elif self.backend == "mmap" and self.quantized:
                # 量化：反量化结果不持有 mmap 导出指针，可以进槽位缓存，
                # 避免每个 token 重复做一遍反量化（它比 GEMM 还贵）
                hit = key in self._slot
                self.victim.observe(key, hit)
                if hit:
                    ep = self._slot[key]
                    # 不再 move_to_end：换出由 VictimSelector 的优先级决定，
                    # 保持与离线 SlotCache（普通 dict，命中不移动）相同的
                    # 迭代顺序，平局策略（lfu/shallow_first）才不会漂移
                    self.stats["cache_hits"] += 1
                else:
                    ep = self._parse(self._view(l, e), copy=False)
                    if self.budget > 0:
                        while (self._slot_bytes + self._expert_bytes
                               > self.budget and self._slot):
                            self._evict_one()
                        if self._expert_bytes <= self.budget:
                            self._slot[key] = ep
                            self._slot_bytes += self._expert_bytes
                            self.victim.register(key)
                token_local[key] = ep
                return ep
            else:
                hit = key in self._slot
                self.victim.observe(key, hit)
                if hit:
                    ep = self._slot[key]
                    # 不再 move_to_end：换出由 VictimSelector 的优先级决定，
                    # 保持与离线 SlotCache（普通 dict，命中不移动）相同的
                    # 迭代顺序，平局策略（lfu/shallow_first）才不会漂移
                    self.stats["cache_hits"] += 1
                else:
                    ep = self._parse(self._pread(l, e, buf), copy=True)
                    if self.budget > 0:
                        while (self._slot_bytes + self._expert_bytes
                               > self.budget and self._slot):
                            self._evict_one()
                        if self._expert_bytes <= self.budget:
                            self._slot[key] = ep
                            self._slot_bytes += self._expert_bytes
                            self.victim.register(key)
                token_local[key] = ep
                return ep

    def _evict_one(self):
        """按可插拔策略换出一个专家槽位（与离线模拟同源）。"""
        v = self.victim.victim(self._slot.keys())
        if v is None:
            return
        del self._slot[v]
        self.victim.forget(v)
        self._slot_bytes -= self._expert_bytes
        self.stats["cache_evictions"] += 1

    def close(self):
        import gc
        with self._lock:
            # 先释放所有可能持有 mmap 导出的数组视图
            self._resident.clear()
            self._slot.clear()
            for fd in self._fds:
                try: os.close(fd)
                except OSError: pass
            self._fds = []
            maps, self._maps = self._maps, []
            gc.collect()
            for f, mm in maps:
                try:
                    mm.close()
                except BufferError:
                    gc.collect()
                    try: mm.close()
                    except BufferError: pass   # 残余视图随进程退出释放
                try: f.close()
                except OSError: pass


# ---------------------------------------------------------------- 稠密权重
DENSE_KEYS = ("tok_emb", "pos_emb", "ln_f.g", "head")


def load_dense(model_dir: str, cfg: ModelConfig):
    path = os.path.join(model_dir, "dense.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺少稠密权重 {path}")
    z = np.load(path)
    out = {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
    # 形状由 _step 的前向结构唯一确定，启动时一次校验完，避免畸形权重
    # 到前向才炸出 matmul 报错/IndexError，或干脆静默变成另一个模型
    d, V, P, E = (cfg.d, cfg.vocab_size,
                  cfg.max_position_embeddings, cfg.num_experts)
    expected = {
        "tok_emb": (V, d), "pos_emb": (P, d),
        "ln_f.g": (d,), "head": (d, V),
    }
    for l in range(cfg.L):
        q = f"L{l}."
        for n in ("Wq", "Wk", "Wv", "Wo"):
            expected[q + n] = (d, d)
        expected[q + "router"] = (d, E)
        expected[q + "ln1.g"] = (d,)
        expected[q + "ln2.g"] = (d,)
    missing = [k for k in expected if k not in out]
    if missing:
        raise ValueError(f"dense.npz 缺少张量: {missing[:6]}")
    bad = [(k, out[k].shape, exp) for k, exp in expected.items()
           if out[k].shape != exp]
    if bad:
        detail = ", ".join(f"{k}: {got} != 期望 {exp}"
                           for k, got, exp in bad[:6])
        if len(bad) > 6:
            detail += f" ... 共 {len(bad)} 项"
        raise ValueError(
            f"dense.npz 张量形状与 runtime_config.json 不符: {detail}")
    return out


# ---------------------------------------------------------------- 前向
def _ln(x, g, eps=1e-5):
    return (x - x.mean(axis=-1, keepdims=True)) \
        / np.sqrt(x.var(axis=-1, keepdims=True) + eps) * g


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608
                                   * (x + 0.044715 * x ** 3)))


# ---------------------------------------------------------------- 结果
@dataclass
class Generation:
    text: str
    tokens: list
    prompt: str
    stats: dict = field(default_factory=dict)
    finish_reason: str = "length"

    def to_dict(self):
        return {"text": self.text, "tokens": self.tokens,
                "prompt": self.prompt, "stats": self.stats,
                "finish_reason": self.finish_reason}


@dataclass
class StreamChunk:
    token: int
    piece: str
    index: int

    def to_dict(self):
        return {"token": self.token, "piece": self.piece,
                "index": self.index}


# ---------------------------------------------------------------- 主类
class ActivaMoE:
    """可部署的 MoE 推理对象。

    ```python
    from activamoe import ActivaMoE
    m = ActivaMoE.from_pretrained("model_dir", backend="mmap", budget_mib=1)
    print(m.generate("ROMEO: ", max_new_tokens=16).text)
    m.close()
    ```
    """

    def __init__(self, model_dir: str, cfg: ModelConfig, dense: dict,
                 store: ExpertStore, manifest: dict | None = None):
        self.model_dir = os.path.abspath(model_dir)
        self.config = cfg
        self.dense = dense
        self.store = store
        self.manifest = manifest or {}
        self.stoi = {c: i for i, c in enumerate(cfg.chars)}
        self._buf = bytearray(store.slot_bytes)
        # 有状态会话：KV 跨请求复用，同 session 串行、不同 session 并行
        self._sessions = OrderedDict()
        self._sess_lock = threading.RLock()
        self.session_limit = 64
        self.session_ttl = 600.0

    @classmethod
    def from_pretrained(cls, model_dir: str, backend: str = "mmap",
                        budget_mib: float = 1.0,
                        manifest: dict | None = None,
                        weight_mode: str = "auto",
                        gemm_backend: str = "fp32",
                        cache_policy: str = "lru"):
        cfg = ModelConfig.load(os.path.join(model_dir, "runtime_config.json"))
        dense = load_dense(model_dir, cfg)
        if manifest is None:
            manifest = load_manifest(model_dir, cfg)
        store = ExpertStore(model_dir, cfg, backend=backend,
                            budget_mib=budget_mib, manifest=manifest,
                            weight_mode=weight_mode,
                            gemm_backend=gemm_backend,
                            cache_policy=cache_policy)
        obj = cls(model_dir, cfg, dense, store, manifest)
        from .native import load_native
        obj.native = (load_native()
                      if (gemm_backend == "int8" and store.quantized
                          and store.packed)
                      else None)
        return obj

    # ---------------- tokenizer ----------------
    def encode(self, text: str) -> list:
        unk = self.stoi.get(" ", 0)
        return [self.stoi.get(ch, unk) for ch in text]

    def decode(self, ids) -> str:
        return "".join(self.config.chars[int(i)] for i in ids)

    # ---------------- 前向一步 ----------------
    def _linear(self, x, W, b=None):
        """专家 GEMM 分派：C int8 内核 / 原 fp32 matmul。

        int8 路径要求权重是 ``PackedWeight``（量化目录 + packed 常驻）
        且 C 内核可用；否则与原路径完全一样，不改动数值。
        """
        nb = getattr(self, "native", None)
        if nb is None or not hasattr(W, "int8_array"):
            return x @ W + (b if b is not None else 0)
        a = np.asarray(x, dtype=np.float32)
        one = (a.ndim == 1)
        X = a[None, :] if one else np.ascontiguousarray(a)
        t = time.perf_counter()
        try:
            Y = nb.qlinear(X, W, b)
        finally:
            with self.store._lock:
                self.store.stats["int8_gemm_calls"] += 1
                self.store.stats["int8_gemm_seconds"] += (
                    time.perf_counter() - t)
        return Y[0] if one else Y

    def _step(self, x_t, pos, kv, provider, acts):
        c, D = self.config, self.dense
        d = c.d
        for l in range(c.L):
            q = f"L{l}."
            h = _ln(x_t, D[q + "ln1.g"])
            qt = h @ D[q + "Wq"]
            kt = h @ D[q + "Wk"]
            vt = h @ D[q + "Wv"]
            kv[l]["K"].append(kt)
            kv[l]["V"].append(vt)
            # 滑动窗口：位置表有限，超过就丢最早的 K/V
            if len(kv[l]["K"]) > c.max_position_embeddings:
                kv[l]["K"].pop(0)
                kv[l]["V"].pop(0)
            K = np.stack(kv[l]["K"])
            V = np.stack(kv[l]["V"])
            sc = (K @ qt) / math.sqrt(d)
            a = np.exp(sc - sc.max())
            a /= a.sum()
            x_t = x_t + (a @ V) @ D[q + "Wo"]

            h = _ln(x_t, D[q + "ln2.g"])
            sr = h @ D[q + "router"]
            top = np.argsort(-sr)[:c.k]
            sel = sr[top]
            w = np.exp(sel - sel.max())
            w /= w.sum()
            y = np.zeros(d, np.float32)
            for i, e in enumerate(top):
                e = int(e)
                ep = provider(l, e)
                z = _gelu(self._linear(h, ep["W1"], ep["b1"]))
                y += np.float32(w[i]) * self._linear(
                    z, ep["W2"], ep["b2"])
            x_t = x_t + y
        return _ln(x_t, D["ln_f.g"]) @ D["head"]

    def _ctx(self, prompt, max_new_tokens):
        ids = self.encode(prompt)
        if not ids:
            ids = [self.stoi.get(" ", 0)]
        # 长 prompt 只保留最近一个位置窗口，服务不会因超长崩掉
        return ids[-self.config.max_position_embeddings:]

    # ---------------- 生成 ----------------
    def _stats_delta(self, before: dict, acts: set) -> dict:
        """并发安全：用全局计数器的差值当作本请求统计量。"""
        with self.store._lock:
            st = self.store.snapshot()
            out = {k: round(st[k] - before.get(k, 0), 6)
                   for k in COUNTERS}
            out["activated_unique"] = len(acts)
            out["slot_entries"] = st["slot_entries"]
            out["slot_mib"] = st["slot_mib"]
            out["backend"] = st["backend"]
            out["budget_mib"] = st["budget_mib"]
            out["resident_expert_mib"] = st["resident_expert_mib"]
        return out

    def _stats_before(self) -> dict:
        with self.store._lock:
            return {k: self.store.stats[k] for k in COUNTERS}

    def _params(self, sampling, temperature, seed):
        if sampling is not None:
            return sampling
        return SamplingParams(temperature=max(0.0, float(temperature)),
                              seed=int(seed))

    def stream_generate(self, prompt: str, max_new_tokens: int = 16,
                        temperature: float = 0.0, seed: int = 0,
                        reset_stats: bool = False,
                        sampling: SamplingParams | None = None,
                        stop: StopCondition | None = None):
        """流式生成：每个请求独立 KV / 独立读盘缓冲 / 独立统计，可真并发。

        返回 ``(chunk_iter, done)``，``done`` 是取本次统计的函数。
        """
        sp = self._params(sampling, temperature, seed)
        rng = np.random.default_rng(sp.seed)
        c = self.config
        ids = self._ctx(prompt, max_new_tokens)
        kv = {l: {"K": [], "V": []} for l in range(c.L)}
        token_local = {}
        buf = bytearray(self.store.slot_bytes)   # 每请求独立，避免并发串缓冲
        before = self._stats_before()
        acts_this = set()
        if reset_stats:
            self.store.reset_stats()
            before = self._stats_before()
        cond = stop or StopCondition()
        finish = {"finish_reason": "length"}

        def provider(l, e):
            ep = self.store.get(l, e, token_local, buf)
            acts_this.add((l, e))
            return ep

        def _iter():
            # prefill
            lg = None
            for j, ch in enumerate(ids):
                pos = j % c.max_position_embeddings
                x_t = self.dense["tok_emb"][ch] + self.dense["pos_emb"][pos]
                lg = self._step(x_t, pos, kv, provider, [])
            recent = []
            for i in range(max_new_tokens):
                nxt = sample(lg, sp, rng, recent)
                # EOS 不进入输出；无状态链路的 KV 随请求销毁，无需推进
                if cond.hit_eos(nxt):
                    finish["finish_reason"] = "stop"
                    finish["eos_token_id"] = int(nxt)
                    return
                recent.append(nxt)
                yield StreamChunk(token=nxt, piece=c.chars[nxt], index=i)
                pos = (len(ids) + i) % c.max_position_embeddings
                x_t = self.dense["tok_emb"][nxt] + self.dense["pos_emb"][pos]
                token_local.clear()
                lg = self._step(x_t, pos, kv, provider, [])

        def done():
            st = self._stats_delta(before, acts_this)
            st.update(finish)
            return st
        return _iter(), done

    def generate(self, prompt: str, max_new_tokens: int = 16,
                 temperature: float = 0.0, seed: int = 0,
                 sampling: SamplingParams | None = None,
                 stop: StopCondition | None = None,
                 on_step=None) -> Generation:
        """``on_step(step, [token])`` 在每个 decode token 算出时实时调用。

        批量流式的 strict 路径用它把单请求生成接成 SSE 事件，避免
        「先攒完再补发」；回调抛异常（客户端断连）时显式 close
        generator，不依赖 GC。
        """
        t0 = time.perf_counter()
        it, done = self.stream_generate(prompt, max_new_tokens,
                                        temperature, seed,
                                        sampling=sampling, stop=stop)
        chunks = []
        try:
            for step, c in enumerate(it):
                if on_step is not None:
                    on_step(step, [c.token])
                chunks.append(c)
        finally:
            try:
                it.close()
            except Exception:
                pass
        toks = [c.token for c in chunks]
        pieces = [c.piece for c in chunks]
        st = done()
        text = self.decode(toks)
        reason = st.pop("finish_reason", "length")
        if stop is not None and stop.stop_strings:
            text, toks, reason, matched = stop.apply(text, toks, pieces)
            if matched is not None:
                st["matched_stop"] = matched
        st["wall_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        st["tokens"] = len(toks)
        return Generation(text=text, tokens=toks, prompt=prompt,
                          stats=st, finish_reason=reason)

    # ---------------- 有状态会话 ----------------
    def create_session(self, seed: int = 0, session_id: str | None = None) -> str:
        """创建会话，返回 id。KV 为空，后续请求只算新增位置。"""
        import uuid
        sid = session_id or uuid.uuid4().hex[:16]
        sess = {
            "id": sid, "kv": {l: {"K": [], "V": []}
                              for l in range(self.config.L)},
            "pos": 0, "lg": None, "recent": [],
            "rng": np.random.default_rng(int(seed)),
            "lock": threading.RLock(), "created": time.time(),
            "last_used": time.time(), "calls": 0,
            # 正在进行的 session_stream 计数：网络背压把 _iter 卡在
            # wfile.write 时，_touch_session 不会执行，仅靠 last_used
            # 无法证明会话活跃。CI 上实测慢流期间新建会话触发 LRU，
            # 把活跃流淘汰掉（本地 CPU 慢没复现）。
            "active": 0,
        }
        with self._sess_lock:
            self._prune_sessions_locked()
            while len(self._sessions) >= self.session_limit:
                victim = next((k for k, v in self._sessions.items()
                               if v.get("active", 0) == 0), None)
                if victim is None:
                    # 全是活跃流：宁可暂时略超上限，也不杀正在生成的会话
                    break
                self._sessions.pop(victim, None)
            self._sessions[sid] = sess
            self._sessions.move_to_end(sid)
        return sid

    def _prune_sessions_locked(self):
        """调用方必须已持有 _sess_lock。按空闲时长回收过期会话。

        TTL 之前只在 create_session 里顺带跑，客户端只要不新建会话，
        过期项就一直留在表里，且 _get_session 仍会让它「复活」——
        /v1/sessions 对外宣称的 ttl_s 形同虚设。
        """
        now = time.time()
        for k in list(self._sessions):
            v = self._sessions[k]
            if v.get("active", 0) > 0:
                continue           # 活跃生成中的会话不按 TTL 回收
            if now - v["last_used"] > self.session_ttl:
                self._sessions.pop(k, None)

    def list_sessions(self):
        with self._sess_lock:
            self._prune_sessions_locked()
            now = time.time()
            return [{"id": k, "calls": v["calls"],
                     "active": bool(v.get("active", 0)),
                     "positions": v["pos"],
                     "age_s": round(now - v["created"], 1),
                     "idle_s": round(now - v["last_used"], 1)}
                    for k, v in self._sessions.items()]

    def close_session(self, sid: str) -> bool:
        with self._sess_lock:
            return self._sessions.pop(sid, None) is not None

    def _touch_session(self, sess):
        """流式生成期间持续续期：刷新空闲时间与 LRU 位置。

        长 SSE（尤其是慢客户端）可能持续数十秒，而 last_used 只在
        session_stream 开头刷新一次。期间任何 create_session /
        list_sessions 触发的 prune 都会按 TTL 把正在生成的会话回收，
        或按 session_limit 把它从 LRU 最旧端淘汰——客户端手里的 sid
        在流还没结束时就失效，续写只能得到 404。
        """
        with self._sess_lock:
            sid = sess["id"]
            if self._sessions.get(sid) is not sess:
                return False
            sess["last_used"] = time.time()
            self._sessions.move_to_end(sid)
            return True

    def _get_session(self, sid):
        with self._sess_lock:
            self._prune_sessions_locked()
            s = self._sessions.get(sid)
            if s is None:
                raise KeyError(f"会话不存在或已过期: {sid}")
            s["last_used"] = time.time()
            self._sessions.move_to_end(sid)
            return s

    def session_stream(self, sid: str, text: str,
                       max_new_tokens: int = 16,
                       sampling: SamplingParams | None = None,
                       stop: StopCondition | None = None):
        """会话内生成：复用 KV，把 text 与生成出的 token 都推进状态。

        与「把历史拼成一个 prompt 一次性生成」逐 token 等价——
        这条性质由 `test_product.py` 实测，不是假设。
        """
        sess = self._get_session(sid)
        sp = sampling or SamplingParams()
        c, D = self.config, self.dense
        before = self._stats_before()
        acts_this = set()
        cond = stop or StopCondition()
        finish = {"finish_reason": "length"}

        def _iter():
            with self._sess_lock:
                sess["active"] = sess.get("active", 0) + 1
            try:
              with sess["lock"]:
                  token_local = {}
                  buf = bytearray(self.store.slot_bytes)
                  kv = sess["kv"]

                  def provider(l, e):
                      ep = self.store.get(l, e, token_local, buf)
                      acts_this.add((l, e))
                      return ep

                  # 新增输入 prefill
                  ids = self.encode(text)
                  if sess["lg"] is None and not ids:
                      ids = [self.stoi.get(" ", 0)]
                  for ch in ids:
                      self._touch_session(sess)
                      pos = sess["pos"] % c.max_position_embeddings
                      x_t = D["tok_emb"][ch] + D["pos_emb"][pos]
                      sess["lg"] = self._step(x_t, pos, kv, provider, [])
                      sess["pos"] += 1
                  if sess["lg"] is None:
                      raise ValueError("会话尚无上下文，请先提供 text")

                  for i in range(max_new_tokens):
                      self._touch_session(sess)
                      nxt = sample(sess["lg"], sp, sess["rng"], sess["recent"])
                      pos = sess["pos"] % c.max_position_embeddings
                      x_t = D["tok_emb"][nxt] + D["pos_emb"][pos]
                      # EOS 不 yield，但仍推进 KV：否则下一轮会从同一组
                      # logits 再次采样到 EOS，会话状态与逐 token 等价性都坏掉
                      if cond.hit_eos(nxt):
                          sess["pos"] += 1
                          token_local.clear()
                          sess["lg"] = self._step(x_t, pos, kv, provider, [])
                          finish["finish_reason"] = "stop"
                          finish["eos_token_id"] = int(nxt)
                          break
                      yield StreamChunk(token=nxt, piece=c.chars[nxt],
                                        index=i)
                      # recent / pos / lg 必须在一起推进：客户端断连时
                      # generator 会在 yield 处被 close，若提前 append，
                      # 那个「算了但没发出」的 token 会污染重复惩罚，
                      # 而 KV 里根本没有它 —— 会话状态与所见历史分叉。
                      sess["recent"].append(nxt)
                      # 长期会话不能让历史列表无限增长
                      if len(sess["recent"]) > 4096:
                          del sess["recent"][:-4096]
                      sess["pos"] += 1
                      token_local.clear()
                      sess["lg"] = self._step(x_t, pos, kv, provider, [])
                  sess["calls"] += 1
                  self._touch_session(sess)

            finally:
                with self._sess_lock:
                    sess["active"] = max(0, sess.get("active", 0) - 1)
                self._touch_session(sess)

        def done():
            st = self._stats_delta(before, acts_this)
            st.update(finish)
            return st
        return _iter(), done

    def session_generate(self, sid: str, text: str,
                         max_new_tokens: int = 16,
                         sampling: SamplingParams | None = None,
                         stop: StopCondition | None = None) -> Generation:
        t0 = time.perf_counter()
        it, done = self.session_stream(sid, text, max_new_tokens,
                                       sampling, stop=stop)
        chunks = list(it)
        toks = [c.token for c in chunks]
        pieces = [c.piece for c in chunks]
        st = done()
        text_out = self.decode(toks)
        reason = st.pop("finish_reason", "length")
        if stop is not None and stop.stop_strings:
            text_out, toks, reason, matched = stop.apply(
                text_out, toks, pieces)
            if matched is not None:
                st["matched_stop"] = matched
        st["wall_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        st["tokens"] = len(toks)
        st["session_id"] = sid
        sess = self._get_session(sid)
        st["session_positions"] = sess["pos"]
        st["window_truncated"] = bool(
            sess["pos"] > self.config.max_position_embeddings)
        st["kv_entries"] = len(sess["kv"][0]["K"])
        return Generation(text=text_out, tokens=toks, prompt=text,
                          stats=st, finish_reason=reason)

    # ---------------- 运维 ----------------
    def health(self):
        return {
            "status": "ok",
            # 与池模式同契约：客户端可用同一段代码判断部署形态
            "mode": "single-process",
            "version": PKG_VERSION,
            "display_version": DISPLAY_VERSION,
            "license": LICENSE_ID,
            "model_dir": self.model_dir,
            "model_type": self.config.model_type,
            "params": {
                "hidden_size": self.config.d,
                "intermediate_size": self.config.ff,
                "layers": self.config.L,
                "experts": self.config.E,
                "top_k": self.config.k,
                "vocab_size": self.config.vocab_size,
                "max_position_embeddings":
                    self.config.max_position_embeddings,
            },
            "backend": self.store.backend,
            "quant_dtype": self.store.quant_dtype,
            "quant_axis": self.store.quant_axis,
            "weight_mode": self.store.weight_mode,
            "weight_mode_effective": self.store.weight_mode_effective,
            "packed": self.store.packed,
            "gemm_backend": self.store.gemm_backend,
            "cache_policy": self.store.cache_policy,
            "native": (self.native.info()
                       if getattr(self, "native", None) is not None
                       else {"available": False}),
            "budget_mib": self.store.budget / 2**20,
            "shard_bytes": self.store.slot_bytes,
            "shards_total_mib": round(
                self.config.L * self.config.E * self.store.slot_bytes
                / 2**20, 3),
            "sessions": {"active": len(self._sessions),
                         "limit": self.session_limit,
                         "ttl_s": self.session_ttl},
            "features": ["stream", "sessions", "top_k", "top_p",
                         "repetition_penalty", "temperature",
                         "batch_generate", "batch_stream", "strict",
                         "split", "eos_token_id", "stop"],
            "max_batch": 64,
        }

    def close(self):
        with self._sess_lock:
            self._sessions.clear()
        self.store.close()

    def __enter__(self): return self

    def __exit__(self, *a): self.close()
