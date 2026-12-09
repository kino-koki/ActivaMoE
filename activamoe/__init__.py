"""ActivaMoE —— 只加载激活专家的 MoE 推理引擎。

零重依赖：运行时只需要 numpy。
    from activamoe import ActivaMoE
    m = ActivaMoE.from_pretrained("model_dir", backend="mmap")
    print(m.generate("ROMEO: ").text)
"""
from .runtime import (ModelConfig, ExpertStore, ActivaMoE, Generation,
                      StreamChunk, load_dense)
from .converter import convert, verify
from .server import serve, ActivaMoEServer
from .sampling import SamplingParams, sample
from .quant import PackedWeight
from .batch import BatchEngine, BatchResult
from .dynamic import DynamicBatcher
from .native import load_native, native_info
from .trace import record_one, record_many, build_ledger
from .policies import POLICIES, SlotCache, simulate, ab_scan, verdict
from .research_exp import (PageHot, prefetch_gate_scan, gate_ratio_scan,
                           jaccard_groups, grouping_report)
from .offsets import (parse_safetensors_header, build_expert_offset_table,
                      offset_table_report, build_model_from_offsets,
                      OffsetTable)
from .naming import (CONVENTIONS, SEMANTIC_GAP, detect_convention,
                     parse_named_offsets, parse_fused_offsets,
                     compatibility_report, naming_report, read_header)
from .preflight import (PREFLIGHT_SOURCES, GENERATION_CONFIG_BASE,
                        GENERATION_CONFIG_INSTRUCT_2507,
                        checkpoint_key_manifest,
                        generation_contract_probe,
                        bf16_full_decoder_probe, preflight_report)
from .full_decoder import (Qwen3MoeSpec, small_spec, FullDecoder,
                           pure_python_decode_step,
                           structural_closure_probe,
                           awq_to_internal, internal_to_awq,
                           mlx_to_internal, quant_converter_probe,
                           full_decoder_report)
from .meta_contract import (SOURCES as META_CONTRACT_SOURCES,
                            CONFIG_SNAPSHOT_A, CONFIG_SNAPSHOT_B,
                            CONFIG_CLASS_DEFAULTS, SOURCE_EXCERPT as
                            META_SOURCE_EXCERPT, config_field_audit,
                            context_length_account,
                            quant_packing_contract,
                            model_level_contract,
                            meta_contract_report)
from .attn_contract import (ATTN_SOURCE_EXCERPT, hf_rotate_half,
                            hf_inv_freq, hf_rope, hf_rope_reference,
                            rope_convention_audit,
                            qk_norm_and_gqa_probe,
                            full_residency_account,
                            attn_contract_report)
from .hf_sharded import (HFSemanticsRunner, hf_memory_forward,
                         hf_semantics_bridge_probe, dtype_io_account,
                         hf_bridge_report)
from .real_semantics import (SOURCE_EXCERPT, hf_router, ours_router,
                             bf16_round, hf_experts_accumulate,
                             ours_experts_accumulate,
                             semantics_alignment_probe, order_error_by_k,
                             autoregressive_alignment_probe,
                             shared_expert_claim_correction,
                             real_shape_offset_probe,
                             real_semantics_report)
from .sharded import (FORMAT as SHARDED_FORMAT, INDEX_NAME,
                      build_sharded_fused_checkpoint,
                      parse_sharded_offsets, ShardedFusedRunner,
                      single_file_assumption_audit, layout_scan,
                      sharded_bridge_probe)
from .real_meta import (REAL_MODEL_META, REAL_INDEX_META,
                        REAL_HF_FUSED_NAMES, REAL_MLX_NAMES,
                        real_meta_naming_audit, real_scale_account,
                        real_meta_report)
from .robustness import (binom_tail_two_sided, summarize_direction,
                         cache_claim_sweep, drift_claim_sweep,
                         sparse_claim_scan, CLAIM_LEDGER,
                         claim_ledger, robustness_probe)
from .fused import (FORMAT as FUSED_BRIDGE_FORMAT,
                    rmsnorm, softmax_topk, fused_swiglu_ffn,
                    fused_swiglu_reference, fused_vs_split_consistency,
                    build_fused_checkpoint, FusedMoERunner,
                    exact_fused_forward, cache_granularity_probe,
                    layout_probe)
from .real_adapter import (P4_REQUIREMENTS, P5_REQUIREMENTS,
                           DTYPE_ITEMSIZE, dtype_audit,
                           inspect_checkpoint, p4_status)
from .spec_check import (REAL_SPEC, FUSED_CONVENTIONS,
                         check_against_real_spec, fused_expert_slices,
                         sparse_layer_account, spec_probe)
from .graph import (FORMAT as SYNTH_GRAPH_FORMAT, build_checkpoint,
                    read_header as read_graph_header,
                    SyntheticMoERunner, exact_forward,
                    shared_expert_account, graph_bridge_probe)
from .kernels import (f32_to_bf16, bf16_to_f32, bf16_roundtrip,
                      group_int4_quantize, group_int4_dequantize,
                      silu, swiglu_ffn, swiglu_reference,
                      rope, rope_reference,
                      kernel_probe, synthetic_qwen3_pipeline,
                      GAP_REVISION)
from .trace_io import (TRACE_FORMAT, validate_trace, load_trace,
                       export_trace, synth_trace, locality_stats,
                       replay, sensitivity_report)
from .continuous import ContinuousScheduler

__version__ = "0.1α"
__all__ = [
    "ActivaMoE", "ModelConfig", "ExpertStore", "Generation", "StreamChunk",
    "load_dense", "convert", "verify", "serve", "ActivaMoEServer",
    "SamplingParams", "sample", "PackedWeight", "BatchEngine",
    "BatchResult", "DynamicBatcher", "ContinuousScheduler",
    "load_native", "native_info",
    "e2e_run", "bench_run",
    "serve_pool", "__version__",
]


def __getattr__(name):
    """惰性导出：避免 `python -m activamoe.e2e` 触发 runpy 预导入警告。"""
    if name == "e2e_run":
        from .e2e import run
        return run
    if name == "bench_run":
        from .bench import run
        return run
    if name == "serve_pool":
        from .workers import serve_pool
        return serve_pool
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
