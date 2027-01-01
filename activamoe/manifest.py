"""部署清单 manifest.json 的统一加载与快速失败校验。

此前各读取点直接 ``json.load`` 后下标访问，实测四类损坏都会晚炸：
  - 顶层数组 -> verify 报 "list indices must be integers"，
    info 抛 AttributeError traceback 或干脆显示 ok；
  - shards 长度不足 -> verify 抛 IndexError traceback；
  - slot_bytes 错 -> struct.error: unpack_from requires a buffer...
  - 缺 shards -> verify 报隐晦的 list indices 错误。
manifest 是部署包的核心元数据，应当在加载时给出可操作的中文提示。

只依赖标准库，避免与 runtime / quant 形成循环导入。
"""
from __future__ import annotations

import json
import os
import re

# fp32 分片头 48 字节，量化分片头 52 字节（见 runtime.HEADER /
# quant.QHEADER）。这里放一个宽松下限，足以拦住会炸 unpack_from 的值。
MIN_SLOT_BYTES = 48
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def load_manifest(model_dir: str, cfg=None, required: bool = False) -> dict:
    """加载并校验 manifest.json，返回 dict；非法一律 ValueError。

    ``cfg`` 给定时用它推导应有的分片数（L * E）。
    ``required=False`` 保持历史兼容：文件缺失返回 {}（ExpertStore 会
    自行检查分片文件）；``required=True`` 用于 verify 这类必须有清单的路径。
    """
    path = os.path.join(model_dir, "manifest.json")
    if not os.path.isfile(path):
        if required:
            raise ValueError(
                f"模型目录缺少 manifest.json: {model_dir}\n"
                "  该目录不是有效的部署目录；用 activamoe convert 生成。")
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            man = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"manifest.json JSON 解析失败: {e}") from None
    if not isinstance(man, dict):
        raise ValueError("manifest.json 顶层必须是 JSON 对象")

    slot = man.get("slot_bytes")
    if isinstance(slot, bool) or not isinstance(slot, int) or \
            slot < MIN_SLOT_BYTES:
        raise ValueError(
            "manifest.json 的 slot_bytes 必须是 >= "
            f"{MIN_SLOT_BYTES} 的整数（当前 {slot!r}）")

    shards = man.get("shards")
    if not isinstance(shards, list):
        raise ValueError("manifest.json 缺少 shards 数组")
    if cfg is not None:
        expected = cfg.L * cfg.E
        if len(shards) != expected:
            raise ValueError(
                f"manifest.json 的 shards 长度 {len(shards)} 与配置不符"
                f"（期望 {expected} = {cfg.L} 层 × {cfg.E} 专家）")
    for i, s in enumerate(shards):
        if not isinstance(s, dict):
            raise ValueError(f"shards[{i}] 必须是对象")
        sha = s.get("sha256")
        if not isinstance(sha, str) or not _SHA256_RE.match(sha):
            raise ValueError(
                f"shards[{i}].sha256 必须是 64 位十六进制哈希"
                f"（当前 {sha!r}）")
        b = s.get("bytes")
        if isinstance(b, bool) or not isinstance(b, int) or b <= 0:
            raise ValueError(
                f"shards[{i}].bytes 必须是正整数（当前 {b!r}）")
    return man
