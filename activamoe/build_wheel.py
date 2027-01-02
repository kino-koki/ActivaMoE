"""构建标准 py3-none-any wheel（不依赖 setuptools 的 copy2）。

某些受限沙盒里 setuptools 的 build_py 调 copystat 会 EPERM，
这里用 zipfile 按 PEP 427 直接写 wheel，产物可用 `pip install *.whl` 安装。

    python -m activamoe.build_wheel --out ./dist
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import os
import zipfile

from .version import (VERSION, DISPLAY_VERSION, LICENSE_ID,
                      LICENSE_NAME)

NAME = "activamoe"
HERE = os.path.dirname(os.path.abspath(__file__))
MODULES = ["version.py", "stops.py", "__init__.py", "runtime.py", "converter.py", "server.py",
           "cli.py", "e2e.py", "build_wheel.py", "memory_probe.py",
           "test_product.py", "sampling.py", "bench.py",
           "workers.py", "e2e_pool.py", "quant.py", "batch.py",
           "dynamic.py", "native.py", "continuous.py",
           "bench_scheduler.py", "trace.py", "policies.py",
           "research_exp.py", "offsets.py", "naming.py", "trace_io.py",
           "kernels.py", "graph.py", "spec_check.py",
           "fused.py", "real_adapter.py", "robustness.py",
           "sharded.py", "real_meta.py", "real_semantics.py",
           "attn_contract.py", "hf_sharded.py",
           "meta_contract.py", "full_decoder.py",
           "preflight.py", "manifest.py", "observability.py",
           "client_ip.py", "ratelimit.py", "http_body.py"]

METADATA = f"""Metadata-Version: 2.1
Name: {NAME}
Version: {VERSION}
Summary: ActivaMoE 0.1α 试验原型（仅 CPU，完全未 GPU 实测，非生产可用）
Requires-Python: >=3.9
Requires-Dist: numpy>=1.23
Provides-Extra: convert
Requires-Dist: safetensors>=0.4; extra == "convert"
Provides-Extra: dev
Requires-Dist: pytest; extra == "dev"
Requires-Dist: requests>=2.28; extra == "dev"
License: {LICENSE_NAME}
License-File: LICENSE

EXPERIMENTAL ALPHA. NOT GPU-TESTED. NOT PRODUCTION-READY.
Display version: {DISPLAY_VERSION} (PEP 440: {VERSION}).
Licensed under {LICENSE_NAME} ({LICENSE_ID}); NOT the plain MIT license.
See the bundled LICENSE file for the NO CLAUDE exclusion and flow-down terms.
All measurements are CPU-only / simulation / tiny-model.

ActivaMoE runtime: resident / sharded / mmap backends,
KV-cache decode, HTTP service and CLI.
"""

WHEEL = """Wheel-Version: 1.0
Generator: activamoe-build-wheel
Root-Is-Purelib: true
Tag: py3-none-any
"""

ENTRY_POINTS = """[console_scripts]
activamoe = activamoe.cli:main
"""


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(
        hashlib.sha256(data).digest()).rstrip(b"=").decode()


def build(out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    dist = f"{NAME}-{VERSION}.dist-info"
    path = os.path.join(out_dir, f"{NAME}-{VERSION}-py3-none-any.whl")
    files = {}
    # C 源码随 wheel 分发，运行时由 native.py 现场编译（保持纯 Python 包）
    native_src = os.path.abspath(os.path.join(
        HERE, "..", "native", "amoe_gemm.c"))
    if not os.path.isfile(native_src):
        raise RuntimeError(f"C 源码缺失: {native_src}")
    with open(native_src, "rb") as f:
        files[f"{NAME}/native/amoe_gemm.c"] = f.read()

    # 许可证必须随 wheel 分发：MITNC-1.0 第 1 条要求 NOTICE 与
    # NO CLAUDE 排除条款随所有副本流转，仅靠 METADATA 一行不够。
    license_src = os.path.abspath(os.path.join(HERE, "..", "LICENSE"))
    if not os.path.isfile(license_src):
        raise RuntimeError(f"LICENSE 缺失: {license_src}")
    with open(license_src, "rb") as f:
        license_text = f.read()
    if LICENSE_ID not in license_text.decode("utf-8"):
        raise RuntimeError("LICENSE 与 LICENSE_ID 不一致")
    files[f"{dist}/LICENSE"] = license_text

    for m in MODULES:
        with open(os.path.join(HERE, m), "rb") as f:
            files[f"{NAME}/{m}"] = f.read()
    files[f"{dist}/METADATA"] = METADATA.encode("utf-8")
    files[f"{dist}/WHEEL"] = WHEEL.encode("utf-8")
    files[f"{dist}/entry_points.txt"] = ENTRY_POINTS.encode("utf-8")
    files[f"{dist}/top_level.txt"] = f"{NAME}\n".encode()

    # RECORD 必须包含除自身外所有条目
    rows = []
    for k in sorted(files):
        rows.append([k, f"sha256={_b64(files[k])}", str(len(files[k]))])
    rows.append([f"{dist}/RECORD", "", ""])
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerows(rows)
    files[f"{dist}/RECORD"] = buf.getvalue().encode("utf-8")

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=6) as z:
        for k in sorted(files):
            z.writestr(k, files[k])
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist")
    a = ap.parse_args(argv)
    p = build(a.out)
    print(f"wheel OK -> {p} ({os.path.getsize(p)/1024:.0f} KiB)")
    print(f"安装: python -m pip install --no-deps {p}")


if __name__ == "__main__":
    main()
