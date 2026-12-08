"""可选 C 整数 GEMM 后端：运行时编译、加载与优雅降级。

前六轮反复写「纯 numpy 下 int8 累加溢出、转 int32 又慢 20~36 倍，
要省算力必须写 C 扩展」——这个文件就是把那条硬约束真正补上。

设计约束：
- wheel 仍是**纯 Python 包**，只带一份 ``native/amoe_gemm.c`` 源码；
- 运行时用 ``cc`` 现场编译到缓存目录（按源码内容 hash 复用）；
- 没编译器 / 编译失败 / 加载失败 → 返回 ``None``，上层自动退回 fp32，
  **不影响任何既有功能**；
- 编译产物不跨机器分发，所以不同 CPU 会走各自的 AVX2 / 标量分派。

    from activamoe.native import load_native
    nb = load_native()
    if nb is not None:
        y = nb.qlinear(x_fp32, packed_weight, bias)
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading

import numpy as np

_LOCK = threading.Lock()
_CACHE: dict = {}          # key -> NativeGemm | None
_C8 = ctypes.POINTER(ctypes.c_int8)
_C32 = ctypes.POINTER(ctypes.c_int32)
_CF = ctypes.POINTER(ctypes.c_float)


def _source_path() -> str:
    # 包内：activamoe/native/amoe_gemm.c；源码树：native/amoe_gemm.c
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "native", "amoe_gemm.c"),
              os.path.join(here, "..", "native", "amoe_gemm.c")):
        if os.path.isfile(p):
            return os.path.abspath(p)
    raise FileNotFoundError("amoe_gemm.c 未随包分发")


def _cache_dir() -> str:
    base = os.environ.get("ACTIVAMOE_NATIVE_CACHE")
    if not base:
        base = os.path.join(tempfile.gettempdir(),
                            f"activamoe_native_{os.getuid()}")
    os.makedirs(base, exist_ok=True)
    return base


class NativeGemm:
    """已加载的 C 内核。``qlinear`` 直接吃 PackedWeight，不展开 fp32。"""

    def __init__(self, lib, so_path: str, avx2: bool, compiler: str,
                 from_cache: bool = False):
        self.lib = lib
        self.so_path = so_path
        self.avx2 = bool(avx2)
        self.compiler = compiler
        self.from_cache = bool(from_cache)
        self.calls = 0
        self.int32_madds = 0
        self._bind()

    def _bind(self):
        self.lib.amoe_backend_avx2.restype = ctypes.c_int
        self.lib.amoe_i8gemm_f32.restype = ctypes.c_int
        self.lib.amoe_i8gemm_f32.argtypes = [
            _C8, _C8, _CF, _CF, _CF, _CF,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int]

    def info(self):
        return {"available": True, "avx2": self.avx2,
                "compiler": self.compiler, "so": self.so_path,
                "from_cache": self.from_cache,
                "calls": self.calls, "int32_madds": self.int32_madds}

    # ------------------------------------------------------------ 量化线性层
    def qlinear(self, x: np.ndarray, pw, bias=None) -> np.ndarray:
        """``x @ pw`` 的整数路径。x:(M,K) fp32 -> (M,N) fp32。

        激活做 per-row 对称 int8 量化（qmax=127），权重保持打包 int8，
        C 内核完成 int32 累乘加并融合 scale 与 bias。
        """
        x = np.ascontiguousarray(x, dtype=np.float32)
        M, K = x.shape
        N = pw.shape[1]
        if K != pw.shape[0]:
            raise ValueError(f"形状不符 x{K} vs W{pw.shape}")

        # 激活 per-row 对称量化
        mx = np.max(np.abs(x), axis=1).astype(np.float32)
        asc = np.maximum(mx, np.float32(1e-8)) / np.float32(127.0)
        qi = np.clip(np.rint(x / asc[:, None]), -127, 127)
        A = np.ascontiguousarray(qi, dtype=np.int8)
        asf = np.ascontiguousarray(asc, dtype=np.float32)

        W = pw.int8_array()                       # (K,N) int8，常驻形态
        ws = np.ascontiguousarray(pw.scale, dtype=np.float32)
        per_channel = 1 if ws.size > 1 else 0
        if per_channel and ws.size != N:
            raise ValueError(f"scale 数量 {ws.size} != 输出维 {N}")
        bf = (np.ascontiguousarray(bias, dtype=np.float32)
              if bias is not None else None)

        Y = np.empty((M, N), dtype=np.float32)
        bptr = (bf.ctypes.data_as(_CF) if bf is not None
                else ctypes.cast(None, _CF))
        rc = self.lib.amoe_i8gemm_f32(
            A.ctypes.data_as(_C8), W.ctypes.data_as(_C8),
            ws.ctypes.data_as(_CF), asf.ctypes.data_as(_CF),
            bptr, Y.ctypes.data_as(_CF),
            M, K, N, per_channel, 1)
        if rc != 0:
            raise RuntimeError(f"C 内核返回 {rc}")
        self.calls += 1
        self.int32_madds += M * K * N
        return Y


def _try_compile(src: str) -> tuple:
    cc = (os.environ.get("ACTIVAMOE_CC") or shutil.which("cc")
          or shutil.which("gcc") or shutil.which("clang"))
    if not cc:
        return None, "no C compiler"
    digest = hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]
    tag = f"{sys.platform}_{os.uname().machine}_{digest}"
    so = os.path.join(_cache_dir(), f"libamoe_gemm_{tag}.so")
    from_cache = os.path.isfile(so)
    if not from_cache:
        tmp = so + ".tmp"
        cmd = [cc, "-O3", "-fPIC", "-shared", "-o", tmp, src]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=90)
        except Exception as e:
            return None, f"compile failed: {e}"
        if r.returncode != 0:
            return None, f"cc rc={r.returncode}: {r.stderr[:300]}"
        os.replace(tmp, so)
    try:
        lib = ctypes.CDLL(so)
        avx2 = bool(lib.amoe_backend_avx2())
        return (NativeGemm(lib, so, avx2, os.path.basename(cc),
                           from_cache), None)
    except Exception as e:
        return None, f"load failed: {e}"


def load_native(force: bool = False):
    """返回 :class:`NativeGemm` 或 ``None``（降级）。结果按进程缓存。"""
    with _LOCK:
        if not force and "v" in _CACHE:
            return _CACHE["v"]
        try:
            src = _source_path()
        except FileNotFoundError as e:
            _CACHE["v"] = None
            _CACHE["reason"] = str(e)
            return None
        obj, err = _try_compile(src)
        _CACHE["v"] = obj
        _CACHE["reason"] = err
        return obj


def native_info():
    nb = load_native()
    if nb is None:
        return {"available": False,
                "reason": _CACHE.get("reason", "not loaded"),
                "fallback": "fp32 materialize + numpy matmul"}
    return nb.info()
