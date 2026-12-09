"""P4 门槛的**可执行接口契约**（第八轮）。

前几轮反复写「剩下只有真实权重 + GPU」，但那只是一句话。本模块把它
变成一份可调用的接口：说清接真实 checkpoint 到底需要哪些输入、加载前
做哪些结构校验、以及当前环境为什么还不满足。

**不改变任何结论**：
- 本沙盒**没有**真实大模型权重；真实 checkpoint 下载被 403 拒绝；
- 这里所有校验都**只读头部 / config，不读权重数据区**；
- **没有 GPU 实测**；`weights_directly_usable` 仍是 False；
- 默认推理路径完全未改。

本模块能跑通的唯一对象是本仓库的**合成** HF 风格文件，用于证明
「接口本身写对了」，并明确标注它不是真实权重。
"""
from __future__ import annotations

import glob
import json
import os

from .naming import parse_fused_offsets
from .sharded import INDEX_NAME, parse_sharded_offsets

# ---------------------------------------------------------------- P4 清单
P4_REQUIREMENTS = [
    {"id": "R1", "item": "真实开源 MoE checkpoint",
     "example": "Qwen3-30B-A3B / Mixtral-8x7B 等",
     "why": "合成权重不能验证 actorder / scale 排布 / 真实 router 分布",
     "status_in_sandbox": "❌ 未满足（下载 403）"},
    {"id": "R2", "item": "config.json（完整）",
     "keys": ["hidden_size", "num_experts", "num_experts_per_tok",
              "moe_intermediate_size", "decoder_sparse_step",
              "mlp_only_layers", "norm_topk_prob", "num_hidden_layers",
              "rms_norm_eps", "torch_dtype"],
     "why": "第七轮已证 decoder_sparse_step / mlp_only_layers 决定 MoE 层数，"
            "朴素推断会高估",
     "status_in_sandbox": "❌ 未满足"},
    {"id": "R3", "item": "tokenizer（vocab / merges / chat template）",
     "why": "没有它无法做 prompt→ids 与逐 token 对齐",
     "status_in_sandbox": "❌ 未满足"},
    {"id": "R4", "item": "可用 GPU（含驱动 / CUDA / 显存约束）",
     "why": "E1–E9 全部是 GPU 侧实验；CPU 侧数字不可外推",
     "status_in_sandbox": "❌ 未满足"},
    {"id": "R5", "item": "同机同量化同上下文的基线系统",
     "example": "llama.cpp / vLLM / KTransformers 至少其一",
     "why": "跨系统硬件/量化/上下文不同不可横比",
     "status_in_sandbox": "❌ 未满足"},
    {"id": "R6", "item": "专家前向改为真实计算图",
     "why": "G1 SwiGLU / G3 真实反量化 / G6 RoPE+MLA 的端到端对接；"
            "第五~八轮只验了内核与合成链路",
     "status_in_sandbox": "⚠️ 内核已验、端到端未做"},
]

P5_REQUIREMENTS = [
    {"id": "S1", "item": "真实量化打包解析（actorder / zero / scale 排布）",
     "status": "❌ 未做（G3）"},
    {"id": "S2", "item": "共享专家路由细节（extra one-hot class）",
     "status": "⚠️ 结构账已验、真实路由未验（G4）"},
    {"id": "S3", "item": "router correction bias / norm_topk_prob 对齐",
     "status": "❌ 未做（G5）"},
    {"id": "S4", "item": "RoPE 变体 + MLA/GQA + KV cache 语义",
     "status": "⚠️ rotate_half 内核已验、注意力层未接（G6）"},
    {"id": "S5", "item": "融合 3D 张量的按专家切片接入 runtime",
     "status": "✅ 第八轮合成链路已闭环；真实权重未验（G7）"},
]

# 真实 safetensors 常见 dtype（itemsize 用于按专家切片账）
DTYPE_ITEMSIZE = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
    "BOOL": 1,
    "F8_E4M3": 1, "F8_E4M3FN": 1, "F8_E5M2": 1,
    "F8_E8M0": 1, "F4": 0.5,
}
PARSER_SUPPORTED_DTYPES = ("BF16", "F16", "F32", "U8")


def dtype_audit(header_tensors: dict) -> dict:
    """统计头部 dtype 分布，标出解析器还不支持的类型。"""
    seen, unsupported = {}, []
    for name, rec in header_tensors.items():
        dt = rec.get("dtype", "?")
        seen[dt] = seen.get(dt, 0) + 1
        if dt not in PARSER_SUPPORTED_DTYPES and dt not in unsupported:
            unsupported.append(dt)
    return {
        "dtype_counts": seen,
        "n_tensors": len(header_tensors),
        "parser_supported": list(PARSER_SUPPORTED_DTYPES),
        "unsupported_dtypes": unsupported,
        "note": "出现 F8_*/I*/F4 等说明是量化 checkpoint，"
                "当前 parse_fused_offsets 只能算字节区间，不能反量化",
        "weights_data_bytes_read": 0,
    }


def inspect_checkpoint(model_dir: str) -> dict:
    """**只读头部 / config** 的结构预检，不读权重数据区。

    对一个目录做：config 字段核对、safetensors 头部枚举、融合偏移表解析、
    dtype 审计、合成标记识别。任何一步失败都记进 errors，不抛异常。
    """
    out = {"model_dir": os.path.abspath(model_dir),
           "errors": [], "config": None, "shards": [],
           "fused_offsets": None, "dtype_audit": None,
           "weights_data_bytes_read": 0,
           "gpu_tested": False,
           "real_checkpoint_loaded": False}
    if not os.path.isdir(model_dir):
        out["errors"].append("目录不存在")
        out["status"] = "not_available"
        return out

    idx_path = os.path.join(model_dir, INDEX_NAME)
    out["has_index_json"] = os.path.isfile(idx_path)
    out["layout"] = "sharded" if out["has_index_json"] else "single_file"

    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.isfile(cfg_path):
        try:
            cfg = json.load(open(cfg_path, encoding="utf-8"))
            out["config"] = {k: cfg.get(k) for k in (
                "model_type", "hidden_size", "num_hidden_layers",
                "num_experts", "num_experts_per_tok",
                "moe_intermediate_size", "decoder_sparse_step",
                "mlp_only_layers", "norm_topk_prob", "torch_dtype",
                "rms_norm_eps")}
            missing = [k for k in (
                "hidden_size", "num_experts", "num_experts_per_tok",
                "num_hidden_layers") if cfg.get(k) is None]
            if missing:
                out["errors"].append(f"config 缺关键字段 {missing}")
        except Exception as e:
            out["errors"].append(f"config 解析失败: {type(e).__name__}")
    else:
        out["errors"].append("缺 config.json（R2）")

    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    out["shards"] = [os.path.basename(p) for p in shards]
    if not shards:
        out["errors"].append("目录下无 .safetensors")

    # 合成标记识别：本仓库产物必须被明确标出来，不能冒充真实权重。
    # 要遍历**所有**分片：目录里可能同时有自定义布局与 HF 布局的合成文件，
    # 只停在第一个会把融合层数误报成 0。
    synthetic = False
    all_tensors, best_fused = {}, None
    for p in shards:
        try:
            import struct
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            md = h.get("__metadata__", {})
            if md.get("synthetic") or md.get("not_a_real_checkpoint"):
                synthetic = True
            all_tensors.update({k: v for k, v in h.items()
                                if k != "__metadata__"})
            fused = parse_fused_offsets(p)
            if (fused["n_moe_layers"] > 0
                    and (best_fused is None
                         or fused["n_expert_entries"]
                         > best_fused["n_expert_entries"])):
                best_fused = fused
        except Exception as e:
            out["errors"].append(
                f"{os.path.basename(p)} 头部解析失败: {type(e).__name__}")
    out["dtype_audit"] = dtype_audit(all_tensors)
    if best_fused:
        out["fused_offsets"] = {
            "n_moe_layers": best_fused["n_moe_layers"],
            "moe_layers": best_fused["moe_layers"],
            "n_expert_entries": best_fused["n_expert_entries"],
            "n_pread_per_expert": best_fused["n_pread_per_expert"],
            "n_integrity_errors": best_fused["n_integrity_errors"],
        }
    out["synthetic_marker"] = synthetic
    out["is_real_checkpoint"] = bool(shards) and not synthetic

    # 第十轮修复：有 index.json 时按 weight_map 跨文件聚合，不再逐文件
    # 取最大者（那会静默漏报或给出非零但错误的层数）。
    if out["has_index_json"]:
        try:
            tab = parse_sharded_offsets(model_dir)
            out["fused_offsets"] = {
                "layout": "sharded",
                "n_shards": tab["n_shards"],
                "n_moe_layers": tab["n_moe_layers"],
                "moe_layers": tab["moe_layers"],
                "n_expert_entries": tab["n_expert_entries"],
                "n_pread_per_expert": tab["n_pread_per_expert"],
                "n_cross_shard_experts": tab["n_cross_shard_experts"],
                "cross_shard_pct": tab["cross_shard_pct"],
                "size_account_matches": tab["size_account_matches"],
                "n_integrity_errors": tab["n_integrity_errors"],
            }
            out["sharded_parse_status"] = tab["status"]
        except Exception as e:
            out["errors"].append(
                f"index.json 解析失败: {type(e).__name__}")

    out["status"] = ("synthetic_demo_only" if synthetic else
                     "structure_checked_real_weights_still_unverified"
                     if out["is_real_checkpoint"] else "not_available")
    return out


def p4_status(model_dir: str | None = None) -> dict:
    """当前 P4/P5 门槛状态；把「还差什么」变成机器可读清单。"""
    inspected = inspect_checkpoint(model_dir) if model_dir else None
    unmet = [r["id"] for r in P4_REQUIREMENTS
             if r["status_in_sandbox"].startswith("❌")]
    return {
        "requirements": P4_REQUIREMENTS,
        "p5_requirements": P5_REQUIREMENTS,
        "n_p4_requirements": len(P4_REQUIREMENTS),
        "n_p4_unmet_in_sandbox": len(unmet),
        "p4_unmet_ids": unmet,
        "p4_satisfied": len(unmet) == 0,
        "inspection": inspected,
        "weights_download_attempted": True,
        "weights_download_result": "403 policy_default_denied",
        "real_checkpoint_loaded": False,
        "real_large_model_loaded": False,
        "gpu_tested": False,
        "weights_directly_usable": False,
        "default_path_changed": False,
        "next_step": (
            "把 R1–R5 放到位后，先跑 inspect_checkpoint() 做结构预检，"
            "再做 GPU_MIGRATION.md 的 E1（拷贝能否被隐藏）一条因果链；"
            "不要一次性对比全部系统、不要复用 CPU 侧绝对毫秒数"),
        "honesty": (
            "本模块只把门槛变成接口，**没有跨过门槛**。"
            "能跑通的对象是本仓库合成 HF 风格文件，明确标注 synthetic；"
            "所有校验只读头部 / config，权重数据区 0 字节。"),
        "category": "(c) 接口契约 + 静态结构预检",
    }
