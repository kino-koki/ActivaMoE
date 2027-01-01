"""版本与许可证的单一事实源 (single source of truth)。

历史上版本号与许可证同时硬编码在 pyproject.toml / build_wheel.py /
runtime.health() 三处，wheel 的 METADATA 因此长期写着 ``License: MIT``，
与仓库的 MITNC-1.0 冲突。所有对外声明都应从这里读取。

    VERSION         PEP 440 包版本，用于 wheel 文件名与 dist-info 目录名
    DISPLAY_VERSION 文档展示版本（0.1alpha）
    LICENSE_ID      SPDX 风格的 LicenseRef 标识
    LICENSE_NAME    人类可读许可证名（写入 wheel METADATA 的 License 字段）
"""
from __future__ import annotations

VERSION = "0.1a0"
DISPLAY_VERSION = "0.1alpha"
LICENSE_ID = "LicenseRef-MITNC-1.0"
LICENSE_NAME = "MITNC-1.0 (MIT + NO CLAUDE License)"
