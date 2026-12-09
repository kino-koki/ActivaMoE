"""主流 MoE checkpoint 的张量命名适配 + **语义 gap 清单**。

这一层是「真实权重接入路径」在 CPU 侧最后一段还没做的前置。
上一轮的 ``offsets.py`` 只认识本仓库自定义命名 ``L0.E0.W1``；
真实 HF/GGUF MoE 用的是完全不同的名字，而且**语义也不兼容**。

本模块做两件事，边界写死：

1. 从 safetensors **头部**（不读权重数据区）把主流命名解析成统一的
   ``(层, 专家, 角色) -> 字节区间`` 表；用**合成的假头部**验证，
   不下载、不加载任何真实大模型权重。
2. 产出一份**语义 gap 清单**：把「名字能解析」和「权重能直接用」
   分开。这是本轮最重要的结论——解析命名只是第一步，真正的差距在
   计算图、量化打包与共享专家。

**没有 GPU 实测，没有加载 35B-A3B / 671B 等真实权重。**
"""
from __future__ import annotations

import json
import os
import re
import struct
from collections import defaultdict

# ---------------------------------------------------------------- 命名约定
# 角色统一为：gate / up / down / expert_bias / router / shared_gate 等
# 注意真实 MoE 普遍是 SwiGLU：FFN(x) = down( SiLU(gate(x)) * up(x) )
# 本原型是 GELU 两矩阵：FFN(x) = W2( GELU(W1 x + b1) + b2 )
CONVENTIONS = {
    "mixtral_hf": {
        "desc": "Mixtral / Mistral HF block_sparse_moe（SwiGLU）",
        "expert": re.compile(
            r"^model\.layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)"
            r"\.(w1|w2|w3)\.weight$"),
        "role": {"w1": "gate", "w2": "down", "w3": "up"},
        "router": re.compile(
            r"^model\.layers\.(\d+)\.block_sparse_moe\.gate\.weight$"),
    },
    "qwen3moe_hf": {
        "desc": "Qwen3-MoE / DeepSeek-MoE HF mlp.experts（SwiGLU，"
                "常带共享专家与 e_score_correction_bias）",
        "expert": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)"
            r"\.(gate_proj|up_proj|down_proj)\.weight$"),
        "role": {"gate_proj": "gate", "up_proj": "up",
                 "down_proj": "down"},
        "router": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.gate\.weight$"),
    },
    "switch_t5": {
        "desc": "Switch / T5 风格专家（两矩阵，无 SwiGLU up）",
        "expert": re.compile(
            r"^(?:encoder|decoder)\.block\.(\d+)\.layer\.\d+\.mlp"
            r"\.experts\.expert_(\d+)\.(wi|wo)\.weight$"),
        "role": {"wi": "gate", "wo": "down"},
        "router": re.compile(r"router\.classifier\.weight$"),
    },
    # 第十轮：真实 MLX 量化仓库 index.json 里的**第三种**命名变体。
    # 见 research/real_meta_report.json / citation:2,4。注意它不是
    # per-expert 独立条目，而是每层一个打包张量 + .scales/.biases。
    "mlx_switch_mlp": {
        "desc": "Qwen3-30B-A3B-MLX 量化版：mlp.switch_mlp.{gate,up,down}_proj",
        "expert": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.switch_mlp\."
            r"(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"),
        "router": re.compile(
            r"^model\.layers\.(\d+)\.mlp\.gate\."
            r"(weight|scales|biases)$"),
        "layout": "per-layer-packed",
        "real_source": "公开 model.safetensors.index.json 文本转述",
    },
    "activamoe_tiny": {
        "desc": "本仓库自训练 tiny MoE（GELU 两矩阵 + bias）",
        "expert": re.compile(r"^L(\d+)\.E(\d+)\.(W1|W2|b1|b2)$"),
        "role": {"W1": "gate", "W2": "down",
                 "b1": "gate_bias", "b2": "down_bias"},
        "router": re.compile(r"^L(\d+)\.router$"),
    },
}

SEMANTIC_GAP = [
    {"id": "G1", "item": "FFN 计算图", "ours": "GELU 两矩阵 W1/b1/W2/b2",
     "theirs": "SwiGLU 三矩阵 gate/up/down（SiLU(gate) ⊙ up → down）",
     "impact": "致命：张量数量、形状、前向都不同，"
               "必须重写专家前向，不能只改名字映射",
     "cpu_verifiable": False},
    {"id": "G2", "item": "bias", "ours": "每个专家有 b1/b2",
     "theirs": "主流 MoE 专家通常无 bias",
     "impact": "低：缺项补零即可，但要写进适配层契约",
     "cpu_verifiable": True},
    {"id": "G3", "item": "量化打包", "ours": "自研 per-tensor/per-channel "
                                          "int8/int4 + scale，裸字节分片",
     "theirs": "GPTQ / AWQ / GGUF 的分组量化（group_size、zero point、"
               "交错 nibble、actorder）",
     "impact": "致命：字节布局不兼容，需按真实格式实现反量化内核",
     "cpu_verifiable": False},
    {"id": "G4", "item": "共享专家", "ours": "无",
     "theirs": "Qwen3-MoE / DeepSeek 常含 shared_expert 恒定参与",
     "impact": "中：改变路由局部性与缓存命中；文献已证共享专家"
               "会拉低路由一致性",
     "cpu_verifiable": False},
    {"id": "G5", "item": "router 结构", "ours": "L{l}.router 单层线性 + top-k",
     "theirs": "gate.weight + e_score_correction_bias + norm/top-k 变体",
     "impact": "中：激活集合不同，缓存/预取结论不可直接迁移",
     "cpu_verifiable": False},
    {"id": "G6", "item": "注意力与位置编码", "ours": "绝对位置表 + 单层简化 attn",
     "theirs": "RoPE / MLA / GQA + KV cache 语义",
     "impact": "致命：会话等价性与窗口行为都不同",
     "cpu_verifiable": False},
    {"id": "G7", "item": "张量命名与 dtype", "ours": "L0.E0.W1 / F32",
     "theirs": "model.layers.0... / BF16、F16、打包 int4",
     "impact": "**部分解决**：旧分立格式可验；真实最新 transformers "
               "用 3D 融合张量，旧约定 0 命中，本轮补了融合约定但"
               "仍未用真实 checkpoint 验证。其余 G1–G6 仍未解决",
     "cpu_verifiable": False},
]

# 第七轮修订：与真实 transformers 建模源码核对后发现，最新实现把专家
# 权重存成 3D 融合张量（mlp.experts.gate_up_proj / down_proj），
# **没有 per-expert 独立名字**；旧 4 套约定在真实规范下 expert 命中 0。
# 因此 G7 从「本模块解决」下调为「部分解决」。权威三态见
# research/gap_revision_v7.json（v5 的 2/3/5 已过时）。
_FUSED_REGEX = {
    "gate_up": re.compile(
        r"^model\.layers\.(\d+)\.mlp\.experts\.gate_up_proj$"),
    "down": re.compile(
        r"^model\.layers\.(\d+)\.mlp\.experts\.down_proj$"),
    "router": re.compile(
        r"^model\.layers\.(\d+)\.mlp\.gate\.weight$"),
    "dense_mlp": re.compile(
        r"^model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)"
        r"\.weight$"),
}


def parse_fused_offsets(path: str) -> dict:
    """解析**真实最新 transformers** 的融合 3D 专家张量偏移表。

    与 ``parse_named_offsets`` 不同：这里每个 `(层,专家)` 不是独立张量，
    而是 ``gate_up_proj`` / ``down_proj`` 两个大张量里的一段切片。
    返回每个专家的**字节区间**，供「只加载激活参数」直接 pread。

    ``gate_up_proj`` shape (E, 2*ff, d) → 每专家 2*ff*d*itemsize 字节；
    ``down_proj``   shape (E, d, ff)   → 每专家 d*ff*itemsize 字节。
    """
    from .kernels import f32_to_bf16  # noqa: F401  仅确认依赖可用
    h = read_header(path)
    itemsize_by_dt = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1}
    entries, errors = {}, []
    gate_up, down, routers, dense_mlp = {}, {}, {}, []
    for name, info in h["tensors"].items():
        a, b = info["data_offsets"]
        rec = {"name": name, "offset": a + h["data_start"],
               "length": b - a, "shape": info["shape"],
               "dtype": info["dtype"]}
        m = _FUSED_REGEX["gate_up"].match(name)
        if m:
            gate_up[int(m.group(1))] = rec; continue
        m = _FUSED_REGEX["down"].match(name)
        if m:
            down[int(m.group(1))] = rec; continue
        m = _FUSED_REGEX["router"].match(name)
        if m:
            routers[int(m.group(1))] = rec; continue
        m = _FUSED_REGEX["dense_mlp"].match(name)
        if m:
            dense_mlp.append(int(m.group(1))); continue

    for l in sorted(set(gate_up) & set(down)):
        gu, dn = gate_up[l], down[l]
        if len(gu["shape"]) != 3 or len(dn["shape"]) != 3:
            errors.append(f"L{l} 融合张量不是 3D: "
                          f"{gu['shape']} / {dn['shape']}")
            continue
        E, twice_ff, d = gu["shape"]
        E2, d2, ff = dn["shape"]
        if (E, d) != (E2, d2) or twice_ff != 2 * ff:
            errors.append(f"L{l} 融合 shape 不自洽: "
                          f"gu={gu['shape']} dn={dn['shape']}")
            continue
        itemsize = itemsize_by_dt.get(gu["dtype"], 2)
        gu_per = 2 * ff * d * itemsize
        dn_per = d * ff * itemsize
        for e in range(E):
            entries[f"L{l}.E{e}"] = {
                "layer": l, "expert": e,
                "gate_up": [gu["offset"] + e * gu_per,
                            gu["offset"] + (e + 1) * gu_per],
                "down": [dn["offset"] + e * dn_per,
                         dn["offset"] + (e + 1) * dn_per],
                "bytes": gu_per + dn_per,
                "n_reads": 2,
                "dtype": gu["dtype"],
            }
    return {
        "format": "hf-fused-moe-offset-table/v1",
        "source": os.path.basename(path),
        "data_start": h["data_start"],
        "n_moe_layers": len(set(gate_up) & set(down)),
        "moe_layers": sorted(set(gate_up) & set(down)),
        "n_dense_mlp_layers": len(dense_mlp),
        "n_routers": len(routers),
        "n_expert_entries": len(entries),
        "entries": entries,
        "shapes": {"gate_up_proj": "[E, 2*ff, d]",
                   "down_proj": "[E, d, ff]"},
        "n_pread_per_expert": 2,
        "integrity_errors": errors[:20],
        "n_integrity_errors": len(errors),
        "note": "真实最新 transformers 是 3D 融合张量；按需加载 = 从两个"
                "不相邻张量各切一片，不是 1 个连续 slot。"
                "本函数只读头部，不读权重数据区。",
        "real_checkpoint_loaded": False,
        "gpu_tested": False,
    }


# 第五轮修订：把「CPU 可验」拆成三态，避免把「内核写对了」夸大
# 成「gap 已关闭」。第七轮后权威版本见 research/gap_revision_v7.json。
_KERNEL_VERIFIED = {
    "G1": "swiglu_ffn",
    "G3": "group_int4_dequantize",
    "G6": "rope",
    "G7": "f32_to_bf16 / bf16_to_f32",
}
for _g in SEMANTIC_GAP:
    _g["cpu_kernel_verified"] = _g["id"] in _KERNEL_VERIFIED
    _g["kernel_name"] = _KERNEL_VERIFIED.get(_g["id"])
    _g["cpu_end_to_end_verifiable"] = bool(_g["cpu_verifiable"])
    _g["requires_real_weights_gpu"] = True   # 第七轮：G7 也需真实文件验证
    if _g["id"] == "G7":
        _g["cpu_kernel_verified"] = True
        _g["kernel_name"] = "parse_fused_offsets"
        _g["real_spec_source"] = "GitHub raw transformers 建模源码"
        _g["legacy_conventions_real_expert_hits"] = 0



# ---------------------------------------------------------------- 头部解析
def read_header(path: str) -> dict:
    """只读头部 JSON，不读权重数据区（与 offsets.py 同口径）。"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 64 * 2**20:
            raise ValueError(f"头部长度异常: {n}")
        head = json.loads(f.read(n))
    return {"header_bytes": n, "data_start": 8 + n,
            "file_size": os.path.getsize(path),
            "tensors": {k: v for k, v in head.items()
                        if k != "__metadata__"}}


def detect_convention(header: dict) -> tuple:
    """按命中张量数自动选命名约定，返回 (name, score)。"""
    best, score = None, 0
    for name, spec in CONVENTIONS.items():
        n = sum(1 for k in header["tensors"]
                if spec["expert"].match(k))
        if n > score:
            best, score = name, n
    return best, score


def parse_named_offsets(path: str, convention: str | None = None) -> dict:
    """解析成统一的 ``(层, 专家, 角色)`` 偏移表 + 完整性诊断。"""
    h = read_header(path)
    conv, hits = (convention or detect_convention(h)[0],
                  detect_convention(h)[1])
    if conv is None:
        raise ValueError("未识别任何 MoE 命名约定")
    spec = CONVENTIONS[conv]

    experts = defaultdict(dict)
    routers, shared, other = {}, {}, []
    for name, info in h["tensors"].items():
        a, b = info["data_offsets"]
        rec = {"name": name, "offset": a + h["data_start"],
               "length": b - a, "shape": info["shape"],
               "dtype": info["dtype"]}
        m = spec["expert"].match(name)
        if m:
            l, e, raw = int(m.group(1)), int(m.group(2)), m.group(3)
            role = spec["role"][raw]
            experts[(l, e)][role] = rec
            continue
        rm = spec["router"].match(name) if spec.get("router") else None
        if rm:
            routers[int(rm.group(1)) if rm.groups() else -1] = rec
            continue
        if "shared_expert" in name or "shared" in name.lower():
            shared[name] = rec
            continue
        other.append(name)

    # 完整性：每个专家应有的角色集合
    want_roles = set(spec["role"].values())
    errors = []
    for key, parts in sorted(experts.items()):
        miss = want_roles - set(parts)
        if miss:
            errors.append(f"L{key[0]}E{key[1]} 缺角色 {sorted(miss)}")
    layers = sorted({k[0] for k in experts})
    n_experts = max((k[1] for k in experts), default=-1) + 1

    return {
        "convention": conv,
        "convention_desc": spec["desc"],
        "source": os.path.basename(path),
        "data_start": h["data_start"],
        "file_size": h["file_size"],
        "n_layers": len(layers),
        "n_experts": n_experts,
        "n_expert_entries": len(experts),
        "roles_expected": sorted(want_roles),
        "roles_found": sorted({r for p in experts.values()
                               for r in p}),
        "n_routers": len(routers),
        "n_shared_expert_tensors": len(shared),
        "n_other_tensors": len(other),
        "integrity_errors": errors[:20],
        "n_integrity_errors": len(errors),
        "experts": {f"L{l}.E{e}": parts
                    for (l, e), parts in sorted(experts.items())},
        "data_bytes_read": 0,
        "note": "仅解析头部 JSON；未读取任何权重数据区字节",
    }


def compatibility_report(parsed: dict) -> dict:
    """把「名字解析成功」与「权重能直接用」明确分开。"""
    conv = parsed["convention"]
    return {
        "convention": conv,
        "name_mapping_solved": parsed["n_integrity_errors"] == 0,
        "weights_directly_usable": False,
        "reason": "偏移表只解决 G7（命名/dtype）；G1 计算图、G3 量化打包、"
                  "G4 共享专家、G5 router、G6 注意力/位置编码 均未适配",
        "gap_items": SEMANTIC_GAP,
        "gap_total": len(SEMANTIC_GAP),
        "gap_cpu_verifiable_now": sum(1 for g in SEMANTIC_GAP
                                      if g["cpu_verifiable"]),
        "gap_cpu_kernel_verified_now": sum(
            1 for g in SEMANTIC_GAP if g.get("cpu_kernel_verified")),
        "gap_requires_real_weights_gpu": sum(
            1 for g in SEMANTIC_GAP
            if g.get("requires_real_weights_gpu")),
        "gap_three_state_note": (
            "第七轮修订：1 项完整 CPU 可验（G2）、4 项仅内核/约定 CPU 可验"
            "（G1/G3/G6/G7）、6 项仍需真实权重+GPU 端到端对齐"
            "（G1/G3/G4/G5/G6/G7）。G7 已从『已解决』下调：真实最新"
            " transformers 用 3D 融合张量，旧 4 套约定 expert 命中 0。"
            "内核正确 ≠ gap 关闭；权威三态见 research/gap_revision_v7.json，"
            "v5 的 2/3/5 已过时"),
        "conclusion": (
            "「能解析出 (层,专家) 偏移表」不等于「能加载真实 MoE 权重」。"
            "本原型当前前向是 GELU 两矩阵 + 绝对位置表 + 自研裸 int4，"
            "与主流 SwiGLU/BF16/GPTQ/RoPE 模型不兼容；"
            "需要重写专家前向、反量化内核与注意力，"
            "且这些必须配合真实权重与 GPU 才能验证。"),
        "gpu_tested": False,
        "real_large_model_loaded": False,
        "category": "(c) 头部布局解析 + 静态语义分析，非运行验证",
    }


# ---------------------------------------------------------------- 合成验证
def make_fake_checkpoint(path: str, convention: str,
                         n_layers: int = 2, n_experts: int = 8,
                         shapes: dict | None = None) -> dict:
    """造一份**只有头部 + 全零数据区**的假 safetensors 用于验证解析。

    绝不下载权重；张量内容是零，只用来验证命名→偏移表映射正确。
    """
    spec = CONVENTIONS[convention]
    shapes = shapes or {"gate": (128, 64), "up": (128, 64),
                        "down": (64, 128), "gate_bias": (128,),
                        "down_bias": (64,), "router": (n_experts, 64)}
    tensors, off, blobs = {}, 0, []
    raw_to_role = {v: k for k, v in spec["role"].items()}
    # 反查：role -> 原始后缀名
    role_to_raw = {}
    for raw, role in spec["role"].items():
        role_to_raw[role] = raw
    for l in range(n_layers):
        for e in range(n_experts):
            for role, raw in role_to_raw.items():
                if convention == "mixtral_hf":
                    name = (f"model.layers.{l}.block_sparse_moe."
                            f"experts.{e}.{raw}.weight")
                elif convention == "qwen3moe_hf":
                    name = (f"model.layers.{l}.mlp.experts.{e}."
                            f"{raw}.weight")
                elif convention == "switch_t5":
                    name = (f"encoder.block.{l}.layer.1.mlp."
                            f"experts.expert_{e}.{raw}.weight")
                else:
                    name = f"L{l}.E{e}.{raw}"
                shp = list(shapes.get(role, (4, 4)))
                nbytes = 4 * int(__import__("math").prod(shp))
                tensors[name] = {"dtype": "F32", "shape": shp,
                                 "data_offsets": [off, off + nbytes]}
                blobs.append(bytes(nbytes))
                off += nbytes
    # router
    if convention == "mixtral_hf":
        rn = f"model.layers.0.block_sparse_moe.gate.weight"
    elif convention == "qwen3moe_hf":
        rn = f"model.layers.0.mlp.gate.weight"
    elif convention == "switch_t5":
        rn = "router.classifier.weight"
    else:
        rn = "L0.router"
    shp = list(shapes["router"])
    nb = 4 * int(__import__("math").prod(shp))
    tensors[rn] = {"dtype": "F32", "shape": shp,
                   "data_offsets": [off, off + nb]}
    blobs.append(bytes(nb))
    off += nb

    head = json.dumps(tensors, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for b in blobs:
            f.write(b)
    return {"path": path, "n_tensors": len(tensors),
            "header_bytes": len(head), "data_bytes": off,
            "weights_are_zeros": True, "downloaded": False}


def naming_report(out_dir: str) -> dict:
    """对四套约定各造一份假 checkpoint，验证解析并产出 gap 清单。"""
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for conv in CONVENTIONS:
        fake = os.path.join(out_dir, f"fake_{conv}.safetensors")
        meta = make_fake_checkpoint(fake, conv)
        parsed = parse_named_offsets(fake, conv)
        auto, score = detect_convention(read_header(fake))
        results.append({
            "convention": conv,
            "desc": CONVENTIONS[conv]["desc"],
            "fake_meta": meta,
            "auto_detected": auto,
            "auto_detect_correct": auto == conv,
            "parsed": {k: parsed[k] for k in (
                "n_layers", "n_experts", "n_expert_entries",
                "roles_expected", "roles_found", "n_routers",
                "n_shared_expert_tensors", "n_integrity_errors")},
            "integrity_ok": parsed["n_integrity_errors"] == 0,
        })
    return {
        "conventions_tested": list(CONVENTIONS),
        "results": results,
        "all_parsed_ok": all(r["integrity_ok"] for r in results),
        "all_auto_detected_ok": all(r["auto_detect_correct"]
                                    for r in results),
        "compatibility": compatibility_report(
            parse_named_offsets(
                os.path.join(out_dir,
                             "fake_qwen3moe_hf.safetensors"),
                "qwen3moe_hf")),
        "honesty": {
            "weights_downloaded": False,
            "data_bytes_read_from_real_checkpoint": 0,
            "fake_tensors_are_zeros": True,
            "gpu_tested": False,
            "real_large_model_loaded": False,
            "what_this_proves": "只验证命名→(层,专家,角色)偏移表的映射正确；"
                                "不证明任何真实权重可被本原型加载或推理",
        },
        "category": "(c) 合成头部解析 + 静态语义分析",
    }
