"""ActivaMoE：只驻留激活专家的 MoE 推理框架原型。"""
from .config import Config
from .engine import (ActivaPolicy, AllResident, Engine, LocalityScheduler,
                     NaiveOnDemand, Policy, PrefetchOnly, StaticHotCache)
from .router import MoEBackbone, PreRouter, generate_trace
from .store import DeviceSlotPool, ExpertStore, StagingBuffer
from .timeline import AdaptiveBudgetController, LayerDemand, Timeline, TimelineResult
from .serve import BatchEngine, BatchResult, make_requests
from .precision import end_to_end, expert_output_error, precision_stall_sweep
from .adapters import HFNameMap, MappedShardStore, verify_manifest
from .baselines import (HOBBITLikePolicy, LayerSplitPolicy, LRUCachePolicy,
                        ODMoELikePolicy, ProMoELikePolicy, SMoELikePolicy)
from .theory import (belady_opt, opt_gap, io_lower_bound_gap, opt_frontier,
                     calibrate, bandwidth_sensitivity, measure_bulk_bw,
                     measure_expert_compute)
from .runtime import (OnlinePreRouter, CalibratedActivaPolicy, drift_eval,
                      autotune)
from .stats import (bootstrap_ci, sign_flip_test, paired_compare,
                    holm_adjust, repeated_trials, ablation,
                    layer_diagnostics)
from .crosstoken import (CrossTokenPreRouter, CrossTokenActivaPolicy,
                         FirstLayerPinPolicy, collect_l0, locality_sweep,
                         first_layer_hot)
from .meta import (MetaAdaptivePolicy, FixedProfilePolicy, PROFILES,
                   PROFILE_NAMES, allowed_profiles, collect_meta)
from .cpu_edge import (CPU35BConfig, SparseShardStore, CPUStreamingRunner,
                       memory_ledger, collect_cpu_edge, slot_sweep,
                       gflops_sweep, measure_cpu_gflops,
                       cpu_edge_report_lines, cpu_throughput)
from .cpu_real import (RealCPUConfig, RealShardStore, RealBackbone,
                       quantize_int4, dequant_int4, real_generate,
                       reference_generate, compare_runs, quant_error,
                       quant_structure, bifurcation_sweep,
                       collect_cpu_real, cpu_real_report_lines)
from .cpu_deep import (timing_replicates, slot_budget_sweep, latency_sweep,
                       scaling_fit, collect_cpu_deep, cpu_deep_report_lines)

__all__ = [
    "Config", "ExpertStore", "DeviceSlotPool", "StagingBuffer",
    "MoEBackbone", "PreRouter", "generate_trace",
    "Engine", "Policy", "ActivaPolicy", "AllResident", "NaiveOnDemand",
    "StaticHotCache", "PrefetchOnly", "LocalityScheduler",
    "Timeline", "TimelineResult", "LayerDemand", "AdaptiveBudgetController",
    "BatchEngine", "BatchResult", "make_requests",
    "expert_output_error", "end_to_end", "precision_stall_sweep",
    "HFNameMap", "MappedShardStore", "verify_manifest",
    "LayerSplitPolicy", "LRUCachePolicy", "HOBBITLikePolicy",
    "ProMoELikePolicy", "SMoELikePolicy", "ODMoELikePolicy",
    "belady_opt", "opt_gap", "io_lower_bound_gap", "opt_frontier",
    "calibrate", "bandwidth_sensitivity", "measure_bulk_bw",
    "measure_expert_compute", "OnlinePreRouter", "CalibratedActivaPolicy",
    "drift_eval", "autotune", "bootstrap_ci", "sign_flip_test",
    "paired_compare", "holm_adjust", "repeated_trials", "ablation",
    "layer_diagnostics", "CrossTokenPreRouter", "CrossTokenActivaPolicy",
    "FirstLayerPinPolicy", "collect_l0", "locality_sweep",
    "first_layer_hot", "MetaAdaptivePolicy", "FixedProfilePolicy",
    "PROFILES", "PROFILE_NAMES", "allowed_profiles", "collect_meta",
    "CPU35BConfig", "SparseShardStore", "CPUStreamingRunner",
    "memory_ledger", "collect_cpu_edge", "slot_sweep", "gflops_sweep",
    "measure_cpu_gflops", "cpu_edge_report_lines", "cpu_throughput",
    "RealCPUConfig", "RealShardStore", "RealBackbone", "quantize_int4",
    "dequant_int4", "real_generate", "reference_generate", "compare_runs",
    "quant_error", "quant_structure", "bifurcation_sweep",
    "collect_cpu_real", "cpu_real_report_lines", "timing_replicates",
    "slot_budget_sweep", "latency_sweep", "scaling_fit",
    "collect_cpu_deep", "cpu_deep_report_lines",
    "TinyMoeConfig", "load_corpus", "init_params", "train",
    "RealExpertShards", "generate", "generate_full", "generate_sharded",
    "collect_real_model", "real_model_report_lines",
]
