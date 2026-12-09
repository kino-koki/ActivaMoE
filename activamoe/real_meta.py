"""第十轮：**真实公开元数据**登记与真实目标模型的规模账。

前九轮全部用合成缩尺参数。这一轮通过公开可检索的**真实模型仓库
元数据**（config.json 与 model.safetensors.index.json 的文本内容，
不是权重文件）把两件事落地：

1. 把真实 ``Qwen3-30B-A3B-Base`` 的 config 字段登记下来，用**真实
   目标模型规模**算一次「只加载激活专家」的驻留 / 单步 / 缓存阈值账；
2. 把真实 ``index.json`` 的 ``weight_map`` 里出现的**第三种命名变体**
   （MLX ``mlp.switch_mlp.{gate,up,down}_proj``）与 HuggingFace 原版
   融合命名对照，测旧 6 套约定的命中。

**来源等级（必须如实）**：
- 字段来自公开模型仓库页面 / 技术文章的**文本转述**，不是本沙盒
  ``curl`` 下载的原始文件（沙盒出网策略对 huggingface.co 仍 403）；
- ``total_size`` / ``weight_map`` 条数是**别人的仓库**，量化格式
  （MLX 6bit / MLX 4bit / AWQ 4bit）与本仓库 BF16 假设**不同**，
  **不可横比**，只用于结构对照；
- 本模块所有计算是 **(a) 解析 / 结构账**，不是 GPU 实测、不是
  真实权重加载、不是性能数字。

``weights_directly_usable`` 仍为 False；默认推理路径未改；版本 0.1α。
"""
from __future__ import annotations

import json
import math
import os

from .naming import CONVENTIONS
from .spec_check import FUSED_CONVENTIONS
from .spec_check import sparse_layer_account

GIB = 1 << 30
MIB = 1 << 20

# ---------------------------------------------------------------- 真实元数据
REAL_MODEL_META = {
    "model": "Qwen/Qwen3-30B-A3B-Base",
    "source_level": (
        "公开模型仓库 config.json 的**文本转述**（权威页面检索），"
        "非本沙盒下载的原始文件；huggingface.co 直连仍 403"),
    "evidence_refs": ["citation:1", "citation:3"],
    "fields": {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 48,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 768,
        "intermediate_size": 6144,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "torch_dtype": "bfloat16",
        "vocab_size": 151936,
        "rope_theta": 1000000.0,
    },
    "why_it_matters": [
        "decoder_sparse_step=1 且 mlp_only_layers=[] —— **实证印证第九轮"
        "结论**：真实目标模型下朴素 max(layer)+1 推断 MoE 层数高估为 0，"
        "48 层全部是 MoE 层；第七轮『高估 7 层』只适用于稀疏步长>1 的变体",
        "norm_topk_prob=True —— 第七轮从源码读到的默认值是 False，"
        "真实目标模型是 True；router 后处理口径不能照抄源码默认",
        "torch_dtype=bfloat16 —— 与第八/十轮合成 BF16 链路同 dtype，"
        "但权重内容仍是合成的",
    ],
}

REAL_INDEX_META = {
    "source_level": (
        "公开模型仓库 model.safetensors.index.json 的文本转述 / 仓库"
        "文件解析文章；**不是本沙盒下载的权重或索引原始文件**"),
    "evidence_refs": ["citation:2", "citation:4", "citation:5"],
    "structure": {
        "fields": ["metadata.total_size", "weight_map"],
        "weight_map_semantics": (
            "键 = 张量名，值 = 分片文件名；加载器据此**只打开对应的"
            "那一个分片**，而不是扫描全部文件"),
        "total_size_semantics": "全部张量数据区字节合计，可核对分片大小之和",
    },
    "observed_variants": [
        {
            "repo": "Qwen3-30B-A3B-MLX-6bit",
            "n_shards": 5,
            "total_size_bytes": 23853477888,
            "n_weight_map_entries": None,
            "expert_naming": (
                "model.layers.L.mlp.switch_mlp."
                "{gate_proj,up_proj,down_proj}.{weight,scales,biases}"),
            "granularity": "每层 3 个融合/打包张量（非 per-expert 独立条目）",
            "evidence": "citation:2",
        },
        {
            "repo": "Qwen3-30B-A3B-MLX-4bit",
            "n_shards": 4,
            "total_size_bytes": 17174622208,
            "n_weight_map_entries": 1351,
            "granularity": (
                "MLX 把每层专家权重合并进 mlp.switch_mlp 的 "
                "gate_proj/up_proj/down_proj 统一存储；索引里**没有**"
                "128 个专家的独立条目"),
            "evidence": "citation:4",
        },
        {
            "repo": "Qwen3-30B-A3B-AWQ",
            "n_shards": 4,
            "total_size_bytes": None,
            "n_weight_map_entries": 56115,
            "granularity": (
                "条目数远大于 MLX 版，推测是 per-expert / per-tensor "
                "更细分立存储（**未看到具体张量名，标为推测，不假装确认**）"),
            "evidence": "citation:5",
        },
    ],
    "cross_format_warning": (
        "MLX 6bit / MLX 4bit / AWQ 4bit 的 total_size 与条目数彼此**不可"
        "横比**（量化位宽、是否打包、是否含 scales/biases 都不同）；"
        "更不能与本项目 BF16 解析账直接比较。这里只用于说明「真实"
        "index.json 确实是多分片、且张量粒度随量化格式变化」。"),
    "granularity_ratio_mlx4_vs_awq": round(56115 / 1351, 2),
}

# 两组真实名字分开测，避免把「HF 融合」与「MLX 打包」混在一个口径里。
# MLX 组从 citation:2 的 index.json weight_map 逐字抄录代表性条目。
REAL_HF_FUSED_NAMES = [
    "model.layers.0.mlp.experts.gate_up_proj",
    "model.layers.0.mlp.experts.down_proj",
    "model.layers.0.mlp.gate.weight",
]
REAL_MLX_NAMES = [
    "model.layers.0.mlp.switch_mlp.gate_proj.weight",
    "model.layers.0.mlp.switch_mlp.up_proj.weight",
    "model.layers.0.mlp.switch_mlp.down_proj.weight",
    "model.layers.0.mlp.switch_mlp.gate_proj.scales",
    "model.layers.0.mlp.switch_mlp.down_proj.biases",
    "model.layers.0.mlp.gate.weight",
    "model.layers.0.mlp.gate.biases",
]


# ---------------------------------------------------------------- 命名命中
def _naming_hits(names):
    rows = []
    R7_LEGACY = ("mixtral_hf", "qwen3moe_hf", "switch_t5",
                 "activamoe_tiny")
    all_conv = [(k, dict(v)) for k, v in CONVENTIONS.items()] + [
        (k, {"expert": v["gate_up"], "expert2": v["down"],
             "router": v["router"]})
        for k, v in FUSED_CONVENTIONS.items()]
    for name, c in all_conv:
        hits = [r for r in names if c["expert"].match(r)]
        if c.get("expert2"):
            hits += [r for r in names
                     if c["expert2"].match(r) and r not in hits]
        rh = [r for r in names
              if c.get("router") and c["router"].match(r)]
        group = ("R10新增·MLX" if name == "mlx_switch_mlp"
                 else "R7六套" if (name in R7_LEGACY
                                   or name in FUSED_CONVENTIONS)
                 else "其他")
        rows.append({"convention": name, "group": group,
                     "expert_hits": len(hits),
                     "router_hits": len(rh),
                     "hit_names": hits + rh})
    return rows


def real_meta_naming_audit() -> dict:
    """把 R7 六套 + R10 新增约定对**两组真实名字**分别测一遍。"""
    hf_rows = _naming_hits(REAL_HF_FUSED_NAMES)
    mlx_rows = _naming_hits(REAL_MLX_NAMES)
    r7_mlx = [r for r in mlx_rows if r["group"] == "R7六套"]
    r10_mlx = [r for r in mlx_rows if r["group"] == "R10新增·MLX"]
    r7_hf = [r for r in hf_rows if r["group"] == "R7六套"]
    return {
        "hf_fused_names": REAL_HF_FUSED_NAMES,
        "mlx_names": REAL_MLX_NAMES,
        "rows_hf": hf_rows,
        "rows_mlx": mlx_rows,
        "r7_six_hf_expert_hits": sum(
            r["expert_hits"] for r in r7_hf),
        "r7_six_mlx_expert_hits": sum(
            r["expert_hits"] for r in r7_mlx),
        "r7_six_mlx_router_hits": sum(
            r["router_hits"] for r in r7_mlx),
        "r10_mlx_expert_hits": sum(
            r["expert_hits"] for r in r10_mlx),
        "r10_mlx_router_hits": sum(
            r["router_hits"] for r in r10_mlx),
        "finding": (
            "真实 MLX 量化仓库的 index.json 里专家命名是 "
            "``mlp.switch_mlp.{gate,up,down}_proj``，既不是 HF 原版的 "
            "``mlp.experts.gate_up_proj/down_proj``，也不是历史分立 "
            "``experts.{e}.w1/w2/w3``。R7 六套约定对 MLX **专家张量命中 "
            f"{sum(r['expert_hits'] for r in r7_mlx)}**（router 名 "
            "``mlp.gate.*`` 恰好共用，命中 "
            f"{sum(r['router_hits'] for r in r7_mlx)}）；R10 新增 "
            "``mlx_switch_mlp`` 约定命中 "
            f"{sum(r['expert_hits'] for r in r10_mlx)} 个专家张量 + "
            f"{sum(r['router_hits'] for r in r10_mlx)} 个 router/附属。"
            "且量化版附带 ``.scales`` / ``.biases``，偏移表必须区分"
            "权重与量化元数据，不能一律当权重反量化。这是**第三次**"
            "命名契约被真实材料照出盲区（R7 融合、R8 语义、R10 MLX）。"),
        "n_naming_blindspots_total": 3,
        "source_level": "公开 index.json 文本转述，非本沙盒下载的原始文件",
        "gpu_tested": False,
        "weights_downloaded": False,
    }


# ---------------------------------------------------------------- 真实规模账
def real_scale_account() -> dict:
    """用真实目标模型 config 算「只加载激活专家」的结构账。

    纯解析，**不是性能实测**；不含 attention / dense MLP / embed /
    lm_head / KV cache / 量化元数据，只算专家三矩阵权重。
    """
    f = REAL_MODEL_META["fields"]
    L = f["num_hidden_layers"]
    E = f["num_experts"]
    k = f["num_experts_per_tok"]
    d = f["hidden_size"]
    ff = f["moe_intermediate_size"]
    itemsize = 2                      # bfloat16

    per_expert = 3 * ff * d * itemsize        # gu(2ff*d) + dn(d*ff)
    step_experts = L * k
    step_bytes = step_experts * per_expert
    all_experts = L * E * per_expert

    sparse = sparse_layer_account(
        total_layers=L,
        decoder_sparse_step=f["decoder_sparse_step"],
        mlp_only_layers=f["mlp_only_layers"])

    return {
        "model": REAL_MODEL_META["model"],
        "inputs": {"L": L, "E": E, "k": k, "d": d, "ff": ff,
                   "dtype": "BF16", "itemsize": itemsize},
        "per_expert_bytes": per_expert,
        "per_expert_mib": round(per_expert / MIB, 3),
        "step_experts": step_experts,
        "step_bytes": step_bytes,
        "step_gib": round(step_bytes / GIB, 3),
        "all_experts_bytes": all_experts,
        "all_experts_gib": round(all_experts / GIB, 3),
        "active_over_total_ratio": round(k / E, 6),
        "active_over_total_pct": round(100 * k / E, 2),
        "sparse_layers": {
            "n_moe_layers": sparse["n_moe_layers"],
            "naive_max_layer_plus_one": sparse[
                "naive_max_layer_plus_one"],
            "overestimate": sparse["naive_max_layer_plus_one"]
                            - sparse["n_moe_layers"],
        },
        "cache_pair_effect_threshold_bytes": step_bytes,
        "cache_pair_effect_threshold_gib": round(step_bytes / GIB, 3),
        "findings": [
            (f"真实目标模型每专家 {per_expert / MIB:.1f} MiB，单步激活 "
             f"{step_experts} 个专家 = **{step_bytes / GIB:.2f} GiB**；"
             f"全量专家权重 {all_experts / GIB:.1f} GiB（仅三矩阵，"
             f"不含 attn/dense/embed/KV/量化元数据）。"),
            (f"第八/九轮的『成对缓存起效阈值 = 单步激活字节』在真实规模下"
             f"是 **{step_bytes / GIB:.2f} GiB** —— 想让成对缓存不被单步"
             f"流量挤空，槽位预算至少要这个量级。这对『极低显存占用』是"
             f"一条**硬约束/反例**，前面用缩尺模型看到的 18432 B 完全"
             f"不能外推。"),
            (f"理想驻留比 k/E = **{100 * k / E:.2f}%**（只算专家权重、"
             f"假设零缓存且无重复激活）；但实际必须加上上面那个 "
             f"{step_bytes / GIB:.2f} GiB 的槽位/缓冲，且前几轮实测"
             f"『省驻留不省总 I/O』仍然成立。"),
            (f"真实 config 的 decoder_sparse_step=1 / mlp_only_layers=[] "
             f"→ {sparse['n_moe_layers']} 层全是 MoE，朴素推断高估 "
             f"{sparse['naive_max_layer_plus_one'] - sparse['n_moe_layers']} "
             f"层：**实证印证第九轮『高估结论需限定』**。"),
        ],
        "category": "(a) 用真实 config 字段做的解析结构账，非 GPU 实测",
        "caveats": [
            "只算专家三矩阵；真实驻留还要加 attention / dense MLP / "
            "embed / lm_head / KV cache / 量化 scales",
            "假设 BF16、无量化打包；与 citation:2/4/5 的 MLX/AWQ "
            "量化版 total_size **不可横比**",
            "不含激活轨迹复用率；真实 router 相邻 token 重叠此前实测约 30%",
            "不是性能数字，不能用于容量规划或选型",
        ],
        "gpu_tested": False,
        "real_checkpoint_loaded": False,
        "weights_downloaded": False,
        "weights_directly_usable": False,
    }


def real_meta_report(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    naming = real_meta_naming_audit()
    scale = real_scale_account()
    out = {
        "real_model_meta": REAL_MODEL_META,
        "real_index_meta": REAL_INDEX_META,
        "naming_audit": naming,
        "scale_account": scale,
        "honesty": {
            "metadata_source": "公开网页文本转述 / 权威页面检索",
            "raw_files_downloaded": False,
            "huggingface_direct": "403 policy_default_denied",
            "weight_bytes_read": 0,
            "gpu_tested": False,
            "real_checkpoint_loaded": False,
            "real_large_model_loaded": False,
            "weights_downloaded": False,
            "default_path_changed": False,
            "weights_directly_usable": False,
            "cross_format_comparison_forbidden": True,
            "what_this_is": "用真实公开 config/index 文本做结构审计与"
                            "解析账，不是真实权重加载、不是 GPU 实测",
        },
    }
    json.dump(out, open(os.path.join(out_dir, "real_meta_report.json"),
                        "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return out
