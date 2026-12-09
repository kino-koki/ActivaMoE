#!/usr/bin/env python3
"""0.1α 研究产物复现自检（收口轮）。

不产生新的性能结论，只回答三个问题：
1. 四份实验 JSON 的**口径标记**是否都还在（防止以后被人误读成 GPU 实测）；
2. 离线策略 A/B 与运行时缓存是否**同源**（同 trace + 同预算，命中数必须相等）；
3. 偏移表重建目录是否仍逐字节一致、三后端逐 token 一致。

运行：
    python research/verify_all.py

产物：
    research/verify_all.json
    research/repro_index.md       全部实验的一页索引（自动生成）
"""
from __future__ import annotations

import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "research")

from activamoe import ActivaMoE                      # noqa: E402
from activamoe.trace import record_one              # noqa: E402
from activamoe.policies import simulate, POLICIES   # noqa: E402
from activamoe.offsets import build_model_from_offsets  # noqa: E402
from activamoe.converter import verify as verify_model  # noqa: E402
from activamoe.runtime import _shard_body_bytes     # noqa: E402

MODEL = os.path.join(ROOT, "served_model")
CKPT = os.path.join(ROOT, "real_assets", "tiny_moe.safetensors")


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    return {"name": name, "ok": bool(ok), "detail": str(detail)}


def check_disclaimers(checks):
    """口径标记：这些字段一旦被删，报告就会被误读成 GPU 实测。"""
    expect = {
        "prefetch_gate.json": [
            "gpu_tested", "performance_claim",
            "page_control.established", "as-is.identity_warning"],
        "grouping.json": ["gpu_tested", "default_path_changed",
                          "wall_latency_measured", "verdict"],
        "quant_factor.json": ["gpu_tested",
                              "cold_hot_control.established"],
        "offset_table.json": ["cpu_only", "gpu_tested",
                              "real_large_model_loaded"],
        "policy_ab.json": ["gpu_tested", "wall_latency_measured"],
        "trace_ledger.json": ["aggregate.gpu_tested"],
        "phase3_summary.json": ["gpu_tested",
                                "real_large_model_loaded",
                                "weights_downloaded",
                                "default_path_changed"],
        "name_probe/naming_report.json": ["all_parsed_ok",
                                          "all_auto_detected_ok",
                                          "compatibility.weights_directly_usable"],
        "trace_sensitivity/sensitivity_report.json": [
            "conclusion_flips_by_profile",
            "config.capacity_fraction",
            "honesty.real_model_telemetry_used"],
        "claim_audit.json": ["n_claims", "gpu_tested",
                             "docs_without_disclaimer"],
        "phase5_summary.json": ["kernels_all_pass", "n_kernels",
                                "gpu_tested",
                                "real_large_model_loaded",
                                "weights_downloaded",
                                "default_path_changed"],
        "kernel_probe.json": ["all_pass", "bf16_is_lossy",
                              "criterion_note"],
        "p5_pipeline.json": ["kernel_self_consistency_pass",
                             "quant_output_rel_l2_err",
                             "weights_directly_usable"],
        "gap_revision.json": ["n_full_cpu", "n_kernel_only",
                              "n_need_real", "weights_directly_usable"],
        "phase6_summary.json": ["all_ok", "n_hard_passed",
                                "gpu_tested",
                                "real_large_model_loaded",
                                "weights_downloaded",
                                "default_path_changed",
                                "kernels_wired_into_runtime",
                                "weights_directly_usable"],
        "graph_bridge/graph_bridge_report.json": [
            "all_ok", "n_hard_passed", "n_variants",
            "activation_drift_finding",
            "empirical_vs_structure.structure_formula_matches"],
        "phase7_summary.json": ["legacy_expert_hits_on_real_names",
                                "fused_expert_hits",
                                "parse_fused_offsets_ok",
                                "gpu_tested",
                                "real_checkpoint_loaded",
                                "weights_downloaded",
                                "default_path_changed",
                                "weights_directly_usable"],
        "real_spec/source_manifest.json": [
            "source_type", "weights_download_result",
            "key_lines"],
        "real_spec/spec_probe.json": [
            "legacy_vs_real.legacy_total_expert_hits",
            "fused_slices.n_pread_per_expert",
            "sparse_layers.n_moe_layers"],
        "gap_revision_v7.json": ["n_full_cpu", "n_kernel_only",
                                 "n_only_real", "n_need_real",
                                 "counts_consistent",
                                 "weights_directly_usable",
                                 "phase8_refinement.three_state_unchanged"],
        "phase8_summary.json": ["semantics_ok",
                                "cache_scan.all_ledger_clean",
                                "cache_scan.all_token_identical",
                                "layout_bytes_equal",
                                "layout_pread_ratio",
                                "p4.satisfied",
                                "gpu_tested",
                                "real_checkpoint_loaded",
                                "weights_downloaded",
                                "default_path_changed",
                                "kernels_wired_into_runtime",
                                "weights_directly_usable"],
        "fused_bridge/fused_bridge_report.json": [
            "semantics.semantics_ok",
            "cache.all_token_identical",
            "cache.all_ledger_clean",
            "layout.bytes_equal"],
        "fused_bridge/p4_contract.json": [
            "n_p4_unmet_in_sandbox", "p4_satisfied",
            "inspection.synthetic_marker",
            "inspection.weights_data_bytes_read",
            "weights_directly_usable"],
        "phase9_summary.json": [
            "cache.n_conditions", "cache.claim_A_holds_pct",
            "cache.claim_B_holds_pct",
            "cache.grid_endogeneity_declared",
            "drift.layer0_identical",
            "drift.first_step_all_layers_identical",
            "drift.criteria_fix_applied",
            "ledger.n_claims", "ledger.n_overturned",
            "gpu_tested", "real_checkpoint_loaded",
            "weights_downloaded", "default_path_changed",
            "weights_directly_usable"],
        "robustness/robustness_report.json": [
            "cache.all_token_identical",
            "cache.grid_endogeneity_note",
            "drift.criteria_fix",
            "drift.drift_pct",
            "sparse.step1_no_exclusion_overestimate",
            "claim_ledger.status_counts",
            "claim_ledger.selfcheck_rule"],
        "phase10_summary.json": [
            "bug_fixed.n_old_wrong",
            "bug_fixed.n_partial_underreport",
            "bug_fixed.after_fix_moe_layers",
            "bridge.all_token_identical",
            "bridge.all_ledger_clean",
            "real_meta.r7_six_mlx_expert_hits",
            "real_meta.r10_mlx_expert_hits",
            "real_meta.raw_files_downloaded",
            "scale.step_gib",
            "scale.cache_threshold_gib",
            "scale.naive_overestimate",
            "gpu_tested", "real_checkpoint_loaded",
            "weights_downloaded", "default_path_changed",
            "weights_directly_usable"],
        "shard_bridge/shard_bridge_report.json": [
            "audit.old_moe_layer_count",
            "audit.new_moe_layer_count",
            "audit.failure_mode",
            "inspect_after_fix.fused_offsets.n_moe_layers",
            "layout_scan.failure_mode_distribution",
            "layout_scan.n_partial_underreport"],
        "real_meta_report.json": [
            "real_model_meta.fields.num_experts",
            "real_model_meta.fields.decoder_sparse_step",
            "real_index_meta.granularity_ratio_mlx4_vs_awq",
            "scale_account.step_gib",
            "scale_account.active_over_total_pct",
            "honesty.raw_files_downloaded",
            "honesty.gpu_tested",
            "honesty.cross_format_comparison_forbidden"],
        "phase11_summary.json": [
            "source.http", "source.excerpt_only",
            "source.raw_source_committed",
            "semantics.single_step_is_misleading",
            "order_by_k.k2_all_zero",
            "order_by_k.real_k_all_nonzero",
            "autoregressive.real_k_over_E_pct",
            "autoregressive.criteria_fix",
            "autoregressive.ours_token_identical_all",
            "autoregressive.nofnorm_real_pct",
            "autoregressive.nofnorm_small_pct",
            "autoregressive.direction_reverses_with_ratio",
            "autoregressive.bf16cast_activation_drift_count",
            "claim_correction.verdict",
            "claim_correction.n_contract_blindspots_total",
            "claim_correction.shared_branch_applies_to_real_target",
            "real_shape.n_expert_entries",
            "real_shape.expert_only_gib",
            "real_shape.weight_bytes_read",
            "real_shape.weight_bytes_written",
            "gpu_tested", "real_checkpoint_loaded",
            "weights_downloaded", "default_path_changed",
            "weights_directly_usable"],
        "real_semantics/real_semantics_report.json": [
            "source_excerpt.http",
            "order_error_by_k.finding",
            "autoregressive_alignment.criteria_fix",
            "shared_expert_claim_correction.correct_reading",
            "real_shape_offset_probe.size_account_matches",
            "real_shape_offset_probe_cross_shard.cross_shard_pct",
            "honesty.weight_bytes_read",
            "honesty.gpu_tested"],
        "phase12_summary.json": [
            "source.http", "source.excerpt_only",
            "source.raw_source_committed",
            "rope_bug.verdict",
            "rope_bug.n_contract_blindspots_total",
            "rope_bug.first_kernel_implementation_bug",
            "rope_bug.legacy_vs_legacy_ref_mean_cos",
            "rope_bug.hf_vs_legacy_max",
            "residency.total_params_b",
            "residency.dense_total_gib",
            "residency.r11_dense_underestimate_gib",
            "residency.kv_32k_gib",
            "residency.lower_bound_32k_gib",
            "attention_semantics.n_dense_mlp_layers",
            "hf_bridge.all_token_identical_vs_hf_memory",
            "hf_bridge.all_ledger_clean",
            "hf_bridge.n_token_identical_vs_ours",
            "hf_bridge.r11_bf16_claim_tightened",
            "dtype_io.mean_layer_jaccard",
            "dtype_io.token_agree_bf16w_pct",
            "dtype_io.token_agree_bf16full_pct",
            "dtype_io.mean_pread_delta",
            "dtype_io.n_pread_changed",
            "gpu_tested", "real_checkpoint_loaded",
            "weights_downloaded", "default_path_changed",
            "weights_directly_usable"],
        "attn_contract/attn_contract_report.json": [
            "attn_source_excerpt.http",
            "rope_convention_audit.finding",
            "qk_norm_and_gqa_probe.shape.num_key_value_groups",
            "full_residency_account.r11_dense_correction",
            "full_residency_account.sparse_layers.n_dense_mlp_layers",
            "honesty.weight_bytes_read"],
        "hf_bridge/hf_bridge_report.json": [
            "hf_semantics_bridge.finding",
            "dtype_io_account.mean_token_agree_bf16w_pct",
            "dtype_io_account.finding",
            "gpu_tested"],
        "phase13_summary.json": [
            "sources.config_snapshots", "sources.excerpt_only",
            "sources.raw_source_committed",
            "config_audit.r10_verified_n",
            "config_audit.r10_wrong_n",
            "config_audit.r10_ambiguous_n",
            "config_audit.r10_missing_n",
            "config_audit.default_value_traps_n",
            "config_audit.tie_word_embeddings",
            "head_dim.real", "head_dim.fallback",
            "head_dim.in_config_class",
            "head_dim.dense_gib_if_fallback",
            "head_dim.total_params_b_if_fallback",
            "context.kv_kib_per_token",
            "context.r12_is_only_one_bucket",
            "quant.n_contract_blindspots_total",
            "quant.correct_range",
            "quant.misread_awq_as_ours",
            "quant.misread_mlx_as_ours",
            "quant.reconstructed_simulation_only",
            "gpu_tested", "real_checkpoint_loaded",
            "weights_downloaded", "default_path_changed",
            "weights_directly_usable"],
        "meta_contract/meta_contract_report.json": [
            "config_field_audit.head_dim.self_check",
            "config_field_audit.snapshot_disagreements",
            "context_length_account.rows",
            "quant_packing_contract.contract_table",
            "quant_packing_contract.honesty",
            "model_level_contract.finding",
            "honesty.config_level",
            "honesty.weight_bytes_read"],
        "phase14_summary.json": [
            "closing_round", "spec.n_fields",
            "spec.head_dim_explicit",
            "spec.head_dim_fallback_rejected",
            "spec.trap_checks_n", "spec.tie_word_embeddings",
            "spec.num_key_value_groups", "spec.n_moe_layers",
            "spec.n_dense_mlp_layers",
            "structural_closure.max_independent_pure_python_err",
            "structural_closure.max_active_vs_all_experts_err",
            "structural_closure.max_cache_vs_recompute_err",
            "structural_closure.all_tokens_identical_vs_all_experts",
            "structural_closure.all_tokens_identical_vs_recompute",
            "structural_closure.mean_legacy_rope_token_agree_pct",
            "structural_closure.mean_tied_head_token_agree_pct",
            "quant_converter.verdicts.awq_same_group_is_lossless",
            "quant_converter.verdicts.awq_cross_group_is_lossy",
            "quant_converter.verdicts.mlx_is_lossy",
            "quant_converter.misread_no_order_inverse",
            "why_cpu_side_ends_here",
            "gpu_tested", "real_checkpoint_loaded",
            "weights_downloaded", "no_tokenizer",
            "default_path_changed", "weights_directly_usable"],
        "full_decoder/full_decoder_report.json": [
            "spec.head_dim_explicit",
            "structural_closure.findings",
            "quant_converter.findings",
            "quant_converter.honesty",
            "why_cpu_side_ends_here",
            "honesty.weight_bytes_read",
            "honesty.reference_implementation_only"],
        "phase15_summary.json": [
            "static_preflight_complete",
            "key_manifest.n_keys_total",
            "key_manifest.n_keys_per_layer",
            "key_manifest.total_params_b",
            "key_manifest.total_gib_bf16",
            "key_manifest.param_selfcheck_agree",
            "key_manifest.r11_missing_total",
            "key_manifest.lm_head_shape_r11",
            "key_manifest.lm_head_shape_real",
            "key_manifest.linear_axis",
            "key_manifest.vllm_bf16_minimum_gb",
            "generation_contract.eos_mismatch",
            "generation_contract.r14_had_no_eos_check",
            "generation_contract.absent_eos_never_misfires",
            "generation_contract.with_eos_matches_expected_pos",
            "bf16_full_decoder.mean.bf16_global_token_agree_pct",
            "bf16_full_decoder.mean.mean_top1_top2_gap",
            "bf16_full_decoder.opposite_to_r12",
            "bf16_full_decoder.bf16_is_bit_level_simulation",
            "static_side_truly_done",
            "gpu_tested", "real_checkpoint_loaded",
            "weights_downloaded", "no_tokenizer",
            "default_path_changed", "weights_directly_usable"],
        "preflight/preflight_report.json": [
            "checkpoint_key_manifest.is_derived_not_read",
            "checkpoint_key_manifest.shape_contract_findings",
            "checkpoint_key_manifest.vram_two_scopes",
            "generation_contract.eos_findings",
            "generation_contract.yarn_note",
            "bf16_full_decoder.hf_precision_contract",
            "honesty.key_manifest_is_derived_not_read",
            "honesty.bf16_is_bit_level_simulation",
            "honesty.weight_bytes_read"],
    }
    for fn, paths in expect.items():
        p = os.path.join(OUT, fn)
        if not os.path.isfile(p):
            checks.append(check(f"{fn} 存在", False, "缺失"))
            continue
        d = json.load(open(p, encoding="utf-8"))
        missing = []
        for path in paths:
            cur = d
            for part in path.split("."):
                if not isinstance(cur, dict) or part not in cur:
                    missing.append(path)
                    break
                cur = cur[part]
        checks.append(check(f"{fn} 口径字段齐全",
                            not missing, f"缺 {missing}" if missing else ""))
    # 硬断言：这些值必须是「否」，不是「是」
    pg = json.load(open(os.path.join(OUT, "prefetch_gate.json"),
                        encoding="utf-8"))
    checks.append(check("预取实验标记为非性能结论",
                        pg.get("performance_claim") is False
                        and pg.get("page_control", {})
                        .get("established") is False))
    g = json.load(open(os.path.join(OUT, "grouping.json"),
                       encoding="utf-8"))
    checks.append(check("分组实验标记为未接入默认路径",
                        g.get("default_path_changed") is False
                        and "否决" in g.get("verdict", "")))
    q = json.load(open(os.path.join(OUT, "quant_factor.json"),
                       encoding="utf-8"))
    checks.append(check("量化实验如实标记冷热对照失败",
                        q.get("cold_hot_control", {})
                        .get("established") is False))
    ot = json.load(open(os.path.join(OUT, "offset_table.json"),
                        encoding="utf-8"))
    checks.append(check("偏移表如实标记未加载真实大模型",
                        ot.get("real_large_model_loaded") is False
                        and ot.get("gpu_tested") is False))

    # ---- 第四轮：接入层 / 可迁移性 / 一致性 ----
    nr = json.load(open(os.path.join(OUT, "name_probe",
                                     "naming_report.json"),
                        encoding="utf-8"))
    checks.append(check("四套 MoE 命名约定解析且自动识别全对",
                        nr.get("all_parsed_ok") is True
                        and nr.get("all_auto_detected_ok") is True,
                        f"{len(nr.get('results', []))} 套"))
    checks.append(check("如实标记权重不可直接使用",
                        nr.get("compatibility", {})
                        .get("weights_directly_usable") is False
                        and nr.get("compatibility", {})
                        .get("gap_total", 0) >= 5))
    sr = json.load(open(os.path.join(OUT, "trace_sensitivity",
                                     "sensitivity_report.json"),
                        encoding="utf-8"))
    checks.append(check("trace JSON/JSONL 往返四套全一致",
                        all(x.get("json_jsonl_roundtrip_identical")
                            for x in sr.get("results", []))))
    checks.append(check("策略结论如实记录为负载依赖",
                        len(sr.get("conclusion_flips_by_profile", [])) >= 1
                        and sr.get("honesty", {})
                        .get("real_model_telemetry_used") is False))
    ca = json.load(open(os.path.join(OUT, "claim_audit.json"),
                        encoding="utf-8"))
    checks.append(check("全仓声明审计：无遗漏强表述文档",
                        ca.get("docs_without_disclaimer") == []
                        and ca.get("n_claims", 0) >= 10))
    for name in ("ActivaMoE_评测报告.md",
                 "ActivaMoE_评测报告_ssd.md",
                 "ActivaMoE_评测报告_smoke.md",
                 "ActivaMoE_v2_评测报告.md"):
        p = os.path.join(ROOT, name)
        checks.append(check(f"{name} 已有 0.1α 口径头",
                            os.path.isfile(p)
                            and "完全未在 GPU 上实测"
                            in open(p, encoding="utf-8").read()[:900]))
    checks.append(check("GPU 迁移施工图存在且标明未执行",
                        os.path.isfile(os.path.join(
                            OUT, "GPU_MIGRATION.md"))))
    ps = json.load(open(os.path.join(OUT, "phase3_summary.json"),
                        encoding="utf-8"))
    checks.append(check("第四轮标记未 GPU / 未下载权重 / 未改默认路径",
                        ps.get("gpu_tested") is False
                        and ps.get("weights_downloaded") is False
                        and ps.get("default_path_changed") is False))

    # ---- 第五轮：P5 内核 ----
    kp = json.load(open(os.path.join(OUT, "kernel_probe.json"),
                        encoding="utf-8"))
    checks.append(check("4 个适配内核与独立参考全部对上",
                        kp.get("all_pass") is True
                        and len(kp.get("rows", [])) >= 6,
                        f"{len(kp.get('rows', []))} 条对拍"))
    checks.append(check("BF16 如实标记为有损转换",
                        kp.get("bf16_is_lossy") is True
                        and kp.get("bf16_max_abs_err_vs_fp32", 0) > 0))
    pl = json.load(open(os.path.join(OUT, "p5_pipeline.json"),
                        encoding="utf-8"))
    checks.append(check("合成链路自洽但量化有损被如实记录",
                        pl.get("kernel_self_consistency_pass") is True
                        and pl.get("quant_output_rel_l2_err", 0) > 0.05
                        and pl.get("weights_directly_usable") is False))
    gr = json.load(open(os.path.join(OUT, "gap_revision.json"),
                        encoding="utf-8"))
    checks.append(check("gap 三态计数自洽且未夸大",
                        gr.get("n_full_cpu") == 2
                        and gr.get("n_kernel_only") == 3
                        and gr.get("n_need_real") == 5
                        and gr.get("n_gaps") == 7
                        and gr.get("weights_directly_usable") is False))
    gm = open(os.path.join(OUT, "GPU_MIGRATION.md"),
              encoding="utf-8").read()
    checks.append(check("施工图 P5 状态已更新为部分推进",
                        "部分推进" in gm
                        and "内核写对了，端到端没做" in gm))
    s5 = json.load(open(os.path.join(OUT, "phase5_summary.json"),
                        encoding="utf-8"))
    checks.append(check("第五轮标记未 GPU / 未下载权重 / 未改默认路径",
                        s5.get("gpu_tested") is False
                        and s5.get("weights_downloaded") is False
                        and s5.get("default_path_changed") is False))

    # ---- 第六轮：合成计算图链路 ----
    s6 = json.load(open(os.path.join(OUT, "phase6_summary.json"),
                        encoding="utf-8"))
    checks.append(check("第六轮标记未 GPU / 未下载权重 / 未接默认路径",
                        s6.get("gpu_tested") is False
                        and s6.get("weights_downloaded") is False
                        and s6.get("default_path_changed") is False
                        and s6.get("kernels_wired_into_runtime") is False
                        and s6.get("weights_directly_usable") is False))
    gb = json.load(open(os.path.join(OUT, "graph_bridge",
                                     "graph_bridge_report.json"),
                        encoding="utf-8"))
    checks.append(check("合成计算图链路 6/6 硬检查通过",
                        gb.get("all_ok") is True
                        and gb.get("n_hard_passed") == 6
                        and gb.get("n_variants") == 6,
                        f"{gb.get('n_hard_passed')}/"
                        f"{gb.get('n_hard_checks')}"))
    bad = [x for x in gb.get("rows", [])
           if x["missing_reads"] or x["unexpected_reads"]
           or x["inactive_byte_overlap"]
           or not x["layer0_activation_identical"]
           or not x["cache_vs_nocache_identical"]]
    checks.append(check("每组变体漏读/意外读/未激活字节触碰均为 0",
                        not bad, f"{len(bad)} 组异常"))
    checks.append(check("激活漂移被如实记录（非隐藏非包装）",
                        "激活轨迹会随量化位宽" in
                        gb.get("activation_drift_finding", "")
                        and all("activation_drift_steps" in x
                                for x in gb.get("rows", []))))
    checks.append(check("G4 结构账与合成链路实证对上",
                        gb.get("empirical_vs_structure", {})
                        .get("structure_formula_matches") is True
                        and s6.get("g4_structure_account_cpu_verified")
                        is True
                        and s6.get(
                            "g4_routing_locality_still_needs_real_weights")
                        is True))
    gm2 = open(os.path.join(OUT, "GPU_MIGRATION.md"),
               encoding="utf-8").read()
    checks.append(check("施工图已更新为合成链路闭环 / 真实权重仍未做",
                        "合成计算图链路闭环" in gm2
                        and "真实权重端到端没做" in gm2
                        and "G4 共享专家" in gm2))

    # ---- 第七轮：真实建模源码契约核对 ----
    s7 = json.load(open(os.path.join(OUT, "phase7_summary.json"),
                        encoding="utf-8"))
    checks.append(check("第七轮标记未 GPU / 未下载权重 / 未改默认路径",
                        s7.get("gpu_tested") is False
                        and s7.get("weights_downloaded") is False
                        and s7.get("real_checkpoint_loaded") is False
                        and s7.get("default_path_changed") is False
                        and s7.get("weights_directly_usable") is False))
    manifest = json.load(open(os.path.join(OUT, "real_spec",
                                           "source_manifest.json"),
                              encoding="utf-8"))
    checks.append(check("规范来源标为公开建模源码（非权重文件）",
                        "建模源码" in manifest.get("source_type", "")
                        and "403" in manifest.get(
                            "weights_download_result", "")
                        and len(manifest.get("key_lines", {})) >= 3))
    sp = json.load(open(os.path.join(OUT, "real_spec",
                                     "spec_probe.json"),
                        encoding="utf-8"))
    checks.append(check("旧 4 套约定对真实融合名字 expert 命中 0",
                        sp.get("legacy_vs_real", {})
                        .get("legacy_total_expert_hits") == 0
                        and s7.get(
                            "legacy_expert_hits_on_real_names") == 0))
    checks.append(check("融合格式如实记录每专家 2 次 pread",
                        sp.get("fused_slices", {})
                        .get("n_pread_per_expert") == 2
                        and sp.get("fused_slices", {})
                        .get("two_tensors_are_contiguous") is False))
    checks.append(check("稀疏层规则高估被量化记录",
                        sp.get("sparse_layers", {})
                        .get("n_moe_layers") < sp.get(
                            "sparse_layers", {})
                        .get("naive_max_layer_plus_one")))
    g7 = json.load(open(os.path.join(OUT, "gap_revision_v7.json"),
                        encoding="utf-8"))
    checks.append(check("G7 下调后三态 1/4/6 自洽",
                        g7.get("n_full_cpu") == 1
                        and g7.get("n_kernel_only") == 4
                        and g7.get("n_only_real") == 2
                        and g7.get("n_need_real") == 6
                        and g7.get("counts_consistent") is True
                        and g7.get("weights_directly_usable") is False))
    v5 = json.load(open(os.path.join(OUT, "gap_revision.json"),
                        encoding="utf-8"))
    checks.append(check("v5 gap 文件标记为已被 v7 取代",
                        "historical" in v5.get("status", "")
                        and "v7" in v5.get("superseded_by", "")))
    checks.append(check("施工图已写明第七轮契约核对与 G7 下调",
                        "第七轮" in gm2
                        and "403" in gm2
                        and "G7 从「已解决」下调" in gm2
                        and "1/4/6" in gm2))

    # ---- 第八轮：融合链路 + P4 接口 ----
    s8 = json.load(open(os.path.join(OUT, "phase8_summary.json"),
                        encoding="utf-8"))
    checks.append(check("第八轮标记未 GPU / 未下载权重 / 未接默认路径",
                        s8.get("gpu_tested") is False
                        and s8.get("real_checkpoint_loaded") is False
                        and s8.get("weights_downloaded") is False
                        and s8.get("default_path_changed") is False
                        and s8.get("kernels_wired_into_runtime") is False
                        and s8.get("weights_directly_usable") is False))
    fb = json.load(open(os.path.join(OUT, "fused_bridge",
                                     "fused_bridge_report.json"),
                        encoding="utf-8"))
    checks.append(check("真实 (out,in) / 输出维拼接语义交叉对拍通过",
                        fb.get("semantics", {})
                        .get("semantics_ok") is True
                        and fb.get("semantics", {})
                        .get("fused_vs_split_max_abs_err", 1) < 1e-6))
    checks.append(check("融合链路 15 组变体逐 token 一致且记账干净",
                        fb.get("cache", {})
                        .get("all_token_identical") is True
                        and fb.get("cache", {})
                        .get("all_ledger_clean") is True
                        and len(fb.get("cache", {}).get("rows", [])) == 15))
    cs = fb.get("cache", {})
    tight = [c for c in cs.get("curve", [])
             if c["budget_bytes"] < cs.get("step_bytes", 0)
             and c["independent_minus_pair_pread"] < 0]
    checks.append(check("缓存粒度结论如实记录为预算相关（预期被推翻）",
                        len(tight) >= 1
                        and "预期被数据推翻" in cs.get("finding", "")
                        and cs.get("pair_effect_threshold_bytes")
                        == cs.get("step_bytes")))
    checks.append(check("布局对照：字节相同、pread 2 倍",
                        fb.get("layout", {}).get("bytes_equal") is True
                        and fb.get("layout", {})
                        .get("pread_ratio") == 2.0))
    p4 = json.load(open(os.path.join(OUT, "fused_bridge",
                                     "p4_contract.json"),
                        encoding="utf-8"))
    checks.append(check("P4 接口如实标记 5 项未满足且未跨过门槛",
                        p4.get("p4_satisfied") is False
                        and p4.get("n_p4_unmet_in_sandbox") == 5
                        and p4.get("inspection", {})
                        .get("synthetic_marker") is True
                        and p4.get("inspection", {})
                        .get("weights_data_bytes_read") == 0
                        and p4.get("weights_directly_usable") is False))
    checks.append(check("施工图已写明第八轮融合链路闭环与缓存反例",
                        "第八轮" in gm2
                        and "预期被数据推翻" in gm2
                        and "18432" in gm2
                        and "synthetic_demo_only" in gm2))

    # ---- 第九轮：鲁棒性复验与结论账本 ----
    s9 = json.load(open(os.path.join(OUT, "phase9_summary.json"),
                        encoding="utf-8"))
    checks.append(check("第九轮标记未 GPU / 未下载权重 / 未改默认路径",
                        s9.get("gpu_tested") is False
                        and s9.get("real_checkpoint_loaded") is False
                        and s9.get("weights_downloaded") is False
                        and s9.get("default_path_changed") is False
                        and s9.get("weights_directly_usable") is False))
    rob = json.load(open(os.path.join(OUT, "robustness",
                                      "robustness_report.json"),
                         encoding="utf-8"))
    checks.append(check("跨 24 组条件缓存结论稳定且 token 全一致",
                        rob.get("cache", {})
                        .get("all_token_identical") is True
                        and rob.get("cache", {})
                        .get("claim_A", {}).get("holds_pct") == 100.0
                        and rob.get("cache", {})
                        .get("claim_B", {}).get("holds_pct") == 100.0
                        and s9.get("cache", {})
                        .get("n_conditions") == 24))
    checks.append(check("预算网格内生性被如实声明（不包装成独立验证）",
                        s9.get("cache", {})
                        .get("grid_endogeneity_declared") is True
                        and "内生" in rob.get("cache", {})
                        .get("grid_endogeneity_note", "")))
    checks.append(check("第六轮判据口径错误已修正：layer0 12/12、整步 8/12",
                        s9.get("drift", {}).get("layer0_identical") == 12
                        and s9.get("drift", {})
                        .get("first_step_all_layers_identical") == 8
                        and s9.get("drift", {})
                        .get("criteria_fix_applied") is True
                        and "口径错误" in rob.get("drift", {})
                        .get("criteria_fix", "")))
    gb9 = json.load(open(os.path.join(OUT, "graph_bridge",
                                      "graph_bridge_report.json"),
                         encoding="utf-8"))
    checks.append(check("graph_bridge 报告已改用 layer0 硬判据",
                        "round9_criteria_fix" in gb9
                        and all(x.get("layer0_activation_identical") is True
                                for x in gb9.get("rows", []))
                        and all(x.get(
                            "first_step_activation_is_soft_metric") is True
                                for x in gb9.get("rows", []))))
    checks.append(check("激活漂移普遍性被量化（100%）且一致率范围如实",
                        rob.get("drift", {}).get("drift_pct") == 100.0
                        and s9.get("drift", {})
                        .get("token_agreement_range_pct") == [0.0, 100.0]))
    checks.append(check("稀疏层高估结论限定到 step>1",
                        rob.get("sparse", {})
                        .get("step1_no_exclusion_overestimate") == [0, 0, 0, 0]
                        and "step=1" in rob.get("sparse", {})
                        .get("finding", "")))
    led = rob.get("claim_ledger", {})
    bad_led = [i for i in led.get("items", [])
               if i["status"] in ("overturned", "revised")
               and (not i.get("evidence") or not i.get("overturned_by"))]
    checks.append(check("结论账本：13 条且被推翻/降级条目证据齐全",
                        led.get("n_claims") == 13
                        and not bad_led
                        and led.get("status_counts", {})
                        .get("overturned", 0) >= 3
                        and os.path.isfile(os.path.join(
                            OUT, "claim_ledger.md"))))
    gm3 = open(os.path.join(OUT, "GPU_MIGRATION.md"),
               encoding="utf-8").read()
    checks.append(check("施工图已写明第九轮复验与账本",
                        "第九轮" in gm3
                        and "8/12" in gm3
                        and "内生" in gm3
                        and "claim_ledger" in gm3))

    # ---- 第十轮：多分片 + 真实元数据 ----
    s10 = json.load(open(os.path.join(OUT, "phase10_summary.json"),
                         encoding="utf-8"))
    checks.append(check("第十轮标记未 GPU / 未下载权重 / 未改默认路径",
                        s10.get("gpu_tested") is False
                        and s10.get("real_checkpoint_loaded") is False
                        and s10.get("weights_downloaded") is False
                        and s10.get("default_path_changed") is False
                        and s10.get("weights_directly_usable") is False
                        and s10.get("real_meta", {})
                        .get("raw_files_downloaded") is False))
    sb = json.load(open(os.path.join(OUT, "shard_bridge",
                                     "shard_bridge_report.json"),
                        encoding="utf-8"))
    checks.append(check("多分片静默漏报被复现且接口已修复",
                        sb.get("audit", {})
                        .get("old_moe_layer_count") == 0
                        and sb.get("audit", {})
                        .get("new_moe_layer_count") == 3
                        and sb.get("inspect_after_fix", {})
                        .get("fused_offsets", {})
                        .get("n_moe_layers") == 3
                        and sb.get("inspect_after_fix", {})
                        .get("fused_offsets", {})
                        .get("layout") == "sharded"))
    ls = sb.get("layout_scan", {})
    checks.append(check("12 布局如实记录 11 错 / 7 种部分漏报",
                        ls.get("n_old_wrong") == 11
                        and ls.get("n_partial_underreport") == 7
                        and sum(ls.get("failure_mode_distribution", {})
                                .values()) == 12
                        and "审计判据" in sb.get("audit", {})
                        .get("audit_criteria_fix", "")))
    checks.append(check("跨 seed 多分片链路逐 token 一致且记账干净",
                        sb.get("bridge", {})
                        .get("all_token_identical") is True
                        and sb.get("bridge", {})
                        .get("all_ledger_clean") is True
                        and sb.get("bridge", {})
                        .get("n_conditions") == 9
                        and sb.get("bridge", {})
                        .get("all_old_path_wrong") is True))
    rm = json.load(open(os.path.join(OUT, "real_meta_report.json"),
                        encoding="utf-8"))
    checks.append(check("真实公开元数据标为文本转述、禁止跨格式横比",
                        rm.get("honesty", {})
                        .get("cross_format_comparison_forbidden") is True
                        and rm.get("honesty", {})
                        .get("weight_bytes_read") == 0
                        and "文本转述" in rm.get("real_model_meta", {})
                        .get("source_level", "")))
    checks.append(check("第三次命名盲区：R7 六套对 MLX 专家名命中 0",
                        rm.get("naming_audit", {})
                        .get("r7_six_mlx_expert_hits") == 0
                        and rm.get("naming_audit", {})
                        .get("r10_mlx_expert_hits") >= 5
                        and s10.get("real_meta", {})
                        .get("n_naming_blindspots_total") == 3))
    sc = rm.get("scale_account", {})
    checks.append(check("真实规模账：3.375 GiB / 6.25% / 高估 0 已记录",
                        sc.get("step_gib") == 3.375
                        and sc.get("all_experts_gib") == 54.0
                        and sc.get("active_over_total_pct") == 6.25
                        and sc.get("cache_pair_effect_threshold_gib")
                        == 3.375
                        and sc.get("sparse_layers", {})
                        .get("overestimate") == 0
                        and sc.get("category", "").startswith("(a)")))
    gm4 = open(os.path.join(OUT, "GPU_MIGRATION.md"),
               encoding="utf-8").read()
    checks.append(check("施工图已写明第十轮分片修复与真实规模硬约束",
                        "第十轮" in gm4
                        and "部分漏报" in gm4
                        and "3.375 GiB" in gm4
                        and "switch_mlp" in gm4
                        and "不可横比" in gm4))
    checks.append(check("可读账本已追加第十轮 4 条结论",
                        "第十轮追加" in open(os.path.join(
                            OUT, "claim_ledger.md"),
                            encoding="utf-8").read()))

    # ---- 第十一轮：真实计算图语义对齐 ----
    s11 = json.load(open(os.path.join(OUT, "phase11_summary.json"),
                         encoding="utf-8"))
    checks.append(check("第十一轮标记未 GPU / 未下载权重 / 未改默认路径",
                        s11.get("gpu_tested") is False
                        and s11.get("real_checkpoint_loaded") is False
                        and s11.get("weights_downloaded") is False
                        and s11.get("default_path_changed") is False
                        and s11.get("weights_directly_usable") is False
                        and s11.get("source", {})
                        .get("raw_source_committed") is False
                        and s11.get("source", {})
                        .get("excerpt_only") is True))
    rs = json.load(open(os.path.join(OUT, "real_semantics",
                                     "real_semantics_report.json"),
                        encoding="utf-8"))
    checks.append(check("真实源码只留摘录、关键行齐全",
                        rs.get("source_excerpt", {}).get("http") == 200
                        and len(rs.get("source_excerpt", {})
                                .get("key_lines", {})) >= 20
                        and os.path.isfile(os.path.join(
                            OUT, "real_semantics", "source_excerpt.txt"))
                        and not os.path.isfile(os.path.join(
                            OUT, "real_semantics",
                            "qwen3_moe_modeling.py"))))
    checks.append(check("k=2 掩盖累加顺序差异、真实 k=8 才显现",
                        s11.get("order_by_k", {})
                        .get("k2_all_zero") is True
                        and s11.get("order_by_k", {})
                        .get("real_k_all_nonzero") is True
                        and "两项浮点加法" in rs.get("order_error_by_k", {})
                        .get("finding", "")))
    ar = s11.get("autoregressive", {})
    checks.append(check("自回归按真实 k/E 比例且方向反转如实记录",
                        ar.get("real_k_over_E_pct") == 6.25
                        and ar.get("direction_reverses_with_ratio") is True
                        and ar.get("nofnorm_real_pct") < 40
                        and ar.get("nofnorm_small_pct") > 80
                        and "口径错误" in ar.get("criteria_fix", "")
                        and ar.get("ours_token_identical_all") is True))
    checks.append(check("BF16 回退改变激活轨迹但 token 全一致已如实记录",
                        ar.get("bf16cast_token_identical_all") is True
                        and ar.get("bf16cast_activation_drift_count") >= 1
                        and "dtype 口径限定" in " ".join(
                            rs.get("autoregressive_alignment", {})
                            .get("findings", []))))
    cc = s11.get("claim_correction", {})
    checks.append(check("E+1=共享专家结论被推翻、第四次盲区已登记",
                        cc.get("verdict") == "overturned"
                        and cc.get("n_contract_blindspots_total") == 4
                        and cc.get("shared_branch_applies_to_real_target")
                        is False
                        and "mask padding" in cc.get(
                            "correct_reading", "")))
    shp = s11.get("real_shape", {})
    checks.append(check("真实形状 header-only 压测零权重字节读写且算对",
                        shp.get("n_expert_entries") == 6144
                        and shp.get("expert_only_gib") == 54.0
                        and shp.get("weight_bytes_read") == 0
                        and shp.get("weight_bytes_written") == 0
                        and shp.get("size_account_matches") is True
                        and shp.get("n_integrity_errors") == 0
                        and rs.get("real_shape_offset_probe_cross_shard", {})
                        .get("cross_shard_pct") == 100.0))
    gm5 = open(os.path.join(OUT, "GPU_MIGRATION.md"),
               encoding="utf-8").read()
    checks.append(check("施工图已写明第十一轮语义对齐与 E+1 纠正",
                        "第十一轮" in gm5
                        and "mask padding" in gm5
                        and "25.69" in gm5
                        and "6144" in gm5
                        and "第四次" in gm5))
    checks.append(check("可读账本已追加第十一轮 C18–C21",
                        "第十一轮追加" in open(os.path.join(
                            OUT, "claim_ledger.md"),
                            encoding="utf-8").read()
                        and "C21" in open(os.path.join(
                            OUT, "claim_ledger.md"),
                            encoding="utf-8").read()))

    # ---- 第十二轮：Attention/RoPE 契约 + 完整账 + HF 闭环 ----
    s12 = json.load(open(os.path.join(OUT, "phase12_summary.json"),
                         encoding="utf-8"))
    checks.append(check("第十二轮标记未 GPU / 未下载权重 / 未改默认路径",
                        s12.get("gpu_tested") is False
                        and s12.get("real_checkpoint_loaded") is False
                        and s12.get("weights_downloaded") is False
                        and s12.get("default_path_changed") is False
                        and s12.get("weights_directly_usable") is False
                        and s12.get("source", {})
                        .get("raw_source_committed") is False))
    ac = json.load(open(os.path.join(OUT, "attn_contract",
                                     "attn_contract_report.json"),
                        encoding="utf-8"))
    checks.append(check("真实 attention 源码只留摘录、关键行齐全",
                        ac.get("attn_source_excerpt", {})
                        .get("http") == 200
                        and len(ac.get("attn_source_excerpt", {})
                                .get("key_lines", {})) >= 40
                        and os.path.isfile(os.path.join(
                            OUT, "attn_contract",
                            "attn_source_excerpt.txt"))))
    rb = s12.get("rope_bug", {})
    checks.append(check("RoPE 内核 bug 被推翻且第五次盲区已登记",
                        rb.get("verdict") == "overturned"
                        and rb.get("n_contract_blindspots_total") == 5
                        and rb.get("first_kernel_implementation_bug")
                        is True
                        and rb.get("legacy_vs_legacy_ref_mean_cos")
                        >= 0.999
                        and rb.get("hf_vs_legacy_max") > 1.0
                        and "同错实现互" in ac.get(
                            "rope_convention_audit", {})
                        .get("finding", "")))
    rr = s12.get("residency", {})
    checks.append(check("完整常驻账修正 R11 并自校验 30.53B",
                        rr.get("total_params_b") == 30.53
                        and rr.get("dense_total_gib") == 2.871
                        and rr.get("r11_dense_underestimate_gib")
                        == 1.688
                        and rr.get("kv_32k_gib") == 3.0
                        and rr.get("lower_bound_32k_gib") == 9.246
                        and s12.get("attention_semantics", {})
                        .get("n_dense_mlp_layers") == 0))
    hb = s12.get("hf_bridge", {})
    checks.append(check("真实 HF 语义接入多分片链路闭环成立",
                        hb.get("all_token_identical_vs_hf_memory") is True
                        and hb.get("all_ledger_clean") is True
                        and hb.get("n_conditions") == 9
                        and hb.get("k_over_E_pct") == 6.25
                        and hb.get("r11_bf16_claim_tightened") is True
                        and hb.get("n_token_identical_vs_ours") < 9))
    di = s12.get("dtype_io", {})
    checks.append(check("完整 BF16 logits 收紧 R11 的 token 全一致结论",
                        di.get("token_agree_bf16w_pct") == 100.0
                        and di.get("token_agree_bf16full_pct") < 90
                        and "**BF16 logits**" in ac.get(
                            "full_residency_account", {}).get(
                            "findings", [""])[0] + " ".join(
                            json.load(open(os.path.join(
                                OUT, "hf_bridge",
                                "hf_bridge_report.json"),
                                encoding="utf-8"))["dtype_io_account"]
                            .get("finding", "").split())))
    checks.append(check("dtype→I/O 账：Jaccard / pread / 命中差如实记录",
                        di.get("mean_layer_jaccard") < 0.9
                        and abs(di.get("mean_pread_delta", 0)) < 10
                        and di.get("n_pread_changed") >= 1
                        and di.get("historical_fp32_trace_numbers_are_estimates")
                        is True))
    gm6 = open(os.path.join(OUT, "GPU_MIGRATION.md"),
               encoding="utf-8").read()
    checks.append(check("施工图已写明第十二轮 RoPE bug / 完整账 / 闭环",
                        "第十二轮" in gm6
                        and "rotate_half" in gm6
                        and "2.871" in gm6
                        and "9.246" in gm6
                        and "77.08" in gm6))
    led = open(os.path.join(OUT, "claim_ledger.md"),
               encoding="utf-8").read()
    checks.append(check("可读账本已追加第十二轮 C22–C26",
                        "第十二轮追加" in led
                        and all(f"C{i}" in led
                                for i in (22, 23, 24, 25, 26))))

    # ---- 第十三轮：元数据 / 上下文 / 量化打包契约 ----
    s13 = json.load(open(os.path.join(OUT, "phase13_summary.json"),
                         encoding="utf-8"))
    checks.append(check("第十三轮标记未 GPU / 未下载权重 / 未改默认路径",
                        s13.get("gpu_tested") is False
                        and s13.get("real_checkpoint_loaded") is False
                        and s13.get("weights_downloaded") is False
                        and s13.get("default_path_changed") is False
                        and s13.get("weights_directly_usable") is False
                        and s13.get("sources", {})
                        .get("raw_source_committed") is False))
    mc = json.load(open(os.path.join(OUT, "meta_contract",
                                     "meta_contract_report.json"),
                        encoding="utf-8"))
    checks.append(check("config 快照只留摘录、第三方源码副本已排除",
                        os.path.isfile(os.path.join(
                            OUT, "meta_contract", "source_excerpt.txt"))
                        and "公开页面收录文本" in mc.get("honesty", {})
                        .get("config_level", "")
                        and not any(os.path.isfile(os.path.join(
                            OUT, "meta_contract", f)) for f in (
                            "configuration_qwen3_moe.py",
                            "mlx_quantized.py",
                            "awq_packing_utils.py"))))
    ca = s13.get("config_audit", {})
    checks.append(check("元数据逐字段核对结果如实登记",
                        ca.get("r10_verified_n") == 18
                        and ca.get("r10_wrong_n") == 0
                        and ca.get("r10_ambiguous_n") == 1
                        and ca.get("r10_missing_n") == 15
                        and ca.get("default_value_traps_n") == 5
                        and ca.get("tie_word_embeddings") is False
                        and mc["config_field_audit"]
                        ["snapshot_disagreements"][0]["field"]
                        == "intermediate_size"))
    hd13 = s13.get("head_dim", {})
    checks.append(check("head_dim 兜底风险与 30.5B 自校验已登记",
                        hd13.get("real") == 128
                        and hd13.get("fallback") == 64
                        and hd13.get("in_config_class") is False
                        and hd13.get("dense_gib_if_fallback") == 2.027
                        and hd13.get("total_params_b_if_fallback")
                        == 30.08
                        and "30.5B" in mc["config_field_audit"]
                        ["head_dim"]["self_check"]))
    ctx = s13.get("context", {})
    rows13 = mc["context_length_account"]["rows"]
    checks.append(check("上下文三档下限如实记录",
                        ctx.get("kv_kib_per_token") == 96.0
                        and ctx.get("r12_is_only_one_bucket") is True
                        and [r["irreducible_floor_gib"]
                             for r in rows13]
                        == [9.246, 9.996, 18.246]
                        and rows13[2]["kv_gib"] == 12.0))
    q13 = s13.get("quant", {})
    checks.append(check("量化打包契约：三格式 / 第六次盲区 / 误读量级",
                        q13.get("n_contract_blindspots_total") == 6
                        and q13.get("n_formats") == 3
                        and q13.get("misread_awq_as_ours") > 1.0
                        and q13.get("misread_mlx_as_ours") > 0.5
                        and q13.get("correct_range")[1] < 0.2
                        and q13.get("reconstructed_simulation_only")
                        is True
                        and len(mc["quant_packing_contract"]
                                ["contract_table"]) == 3))
    checks.append(check("model 级边界与合成 head 结论未外推",
                        "ones final norm" in mc[
                            "model_level_contract"]["finding"]
                        and s13.get("model_level", {}).get(
                            "synthetic_head_and_ones_final_norm") is True))
    gm7 = open(os.path.join(OUT, "GPU_MIGRATION.md"),
               encoding="utf-8").read()
    checks.append(check("施工图已写明第十三轮元数据 / 上下文 / 量化",
                        "第十三轮" in gm7
                        and "18.246" in gm7
                        and "AWQ_REVERSE_ORDER" in gm7
                        and "第六次" in gm7
                        and "head_dim" in gm7))
    led = open(os.path.join(OUT, "claim_ledger.md"),
               encoding="utf-8").read()
    checks.append(check("可读账本已追加第十三轮 C27–C31",
                        "第十三轮追加" in led
                        and all(f"C{i}" in led
                                for i in (27, 28, 29, 30, 31))))

    # ---- 第十四轮：结构完整链路 + 量化转换器（收口轮） ----
    s14 = json.load(open(os.path.join(OUT, "phase14_summary.json"),
                         encoding="utf-8"))
    checks.append(check("第十四轮标记为收口轮且未 GPU / 未下载 / 无 tokenizer",
                        s14.get("closing_round") is True
                        and s14.get("gpu_tested") is False
                        and s14.get("real_checkpoint_loaded") is False
                        and s14.get("weights_downloaded") is False
                        and s14.get("no_tokenizer") is True
                        and s14.get("default_path_changed") is False
                        and s14.get("weights_directly_usable") is False))
    fd = json.load(open(os.path.join(OUT, "full_decoder",
                                     "full_decoder_report.json"),
                        encoding="utf-8"))
    sp14 = s14.get("spec", {})
    checks.append(check("权威 Spec 落地 34 字段并拒绝 head_dim 兜底",
                        sp14.get("n_fields") == 34
                        and sp14.get("head_dim_explicit") == 128
                        and sp14.get("head_dim_fallback_rejected") == 64
                        and sp14.get("trap_checks_n") == 5
                        and sp14.get("tie_word_embeddings") is False
                        and sp14.get("num_key_value_groups") == 8
                        and sp14.get("n_moe_layers") == 48
                        and sp14.get("n_dense_mlp_layers") == 0))
    sc = s14.get("structural_closure", {})
    checks.append(check("结构完整链路：纯 Python 独立参考 / 激活专家 / KV cache",
                        sc.get("max_independent_pure_python_err") < 1e-4
                        and sc.get("max_active_vs_all_experts_err") < 1e-6
                        and sc.get("max_cache_vs_recompute_err") < 1e-4
                        and sc.get("all_tokens_identical_vs_all_experts")
                        is True
                        and sc.get("all_tokens_identical_vs_recompute")
                        is True
                        and sc.get("n_conditions") == 3))
    checks.append(check("R12 的 RoPE bug 在完整链路里确实改输出",
                        sc.get("mean_legacy_rope_token_agree_pct") < 50
                        and sc.get("mean_tied_head_token_agree_pct") == 0.0
                        and "交错式" in " ".join(
                            fd["structural_closure"]["findings"])))
    qc = s14.get("quant_converter", {})
    checks.append(check("量化转换器：AWQ 同 group 无损 / 跨 group 与 MLX 有损",
                        qc.get("verdicts", {}).get(
                            "awq_same_group_is_lossless") is True
                        and qc.get("verdicts", {}).get(
                            "awq_cross_group_is_lossy") is True
                        and qc.get("verdicts", {}).get(
                            "mlx_is_lossy") is True
                        and qc.get("misread_no_order_inverse") > 1.0
                        and qc.get("n_conditions") == 6
                        and len(fd["quant_converter"]
                                ["findings"]) >= 4))
    checks.append(check("收口理由如实登记且指向真实权重/tokenizer/GPU",
                        len(s14.get("why_cpu_side_ends_here", [])) == 5
                        and "403" in " ".join(
                            s14.get("why_cpu_side_ends_here", []))
                        and fd["honesty"]["reference_implementation_only"]
                        is True
                        and fd["honesty"]["weight_bytes_read"] == 0))
    gm8 = open(os.path.join(OUT, "GPU_MIGRATION.md"),
               encoding="utf-8").read()
    checks.append(check("施工图已写明第十四轮收口与结构完整链路",
                        "第十四轮" in gm8
                        and "pure_python_decode_step" in gm8
                        and "收口" in gm8
                        and "0.143822" in gm8))
    led = open(os.path.join(OUT, "claim_ledger.md"),
               encoding="utf-8").read()
    checks.append(check("可读账本已追加第十四轮 C32–C36",
                        "第十四轮追加" in led
                        and all(f"C{i}" in led
                                for i in (32, 33, 34, 35, 36))))

    # ---- 第十五轮：收口后的静态前置补完 ----
    s15 = json.load(open(os.path.join(OUT, "phase15_summary.json"),
                         encoding="utf-8"))
    checks.append(check("第十五轮标记静态前置完成且未 GPU / 未下载 / 无 tokenizer",
                        s15.get("static_preflight_complete") is True
                        and s15.get("gpu_tested") is False
                        and s15.get("real_checkpoint_loaded") is False
                        and s15.get("weights_downloaded") is False
                        and s15.get("no_tokenizer") is True
                        and s15.get("default_path_changed") is False
                        and s15.get("weights_directly_usable") is False))
    pf = json.load(open(os.path.join(OUT, "preflight",
                                     "preflight_report.json"),
                        encoding="utf-8"))
    km = s15.get("key_manifest", {})
    checks.append(check("完整键清单 531 键且与 R12 参数量独立自校验一致",
                        km.get("n_keys_total") == 531
                        and km.get("n_keys_per_layer") == 11
                        and km.get("total_params_b") == 30.532
                        and km.get("total_gib_bf16") == 56.871
                        and km.get("param_selfcheck_agree") is True
                        and km.get("r11_missing_total") == 337
                        and km.get("lm_head_shape_r11") == "[d, V]"
                        and km.get("lm_head_shape_real") == "[V, d]"
                        and pf["checkpoint_key_manifest"]
                        ["is_derived_not_read"] is True))
    checks.append(check("轴契约与命名变体 / 74GB 双口径如实登记",
                        "out,in" in km.get("linear_axis", "")
                        and len(pf["checkpoint_key_manifest"]
                                ["naming_variants"]) == 4
                        and km.get("vllm_bf16_minimum_gb") == 74
                        and "9.246" in pf["checkpoint_key_manifest"]
                        ["vram_two_scopes"]["explanation"]
                        and "YaRN" in pf["generation_contract"]
                        ["yarn_note"]))
    gc = s15.get("generation_contract", {})
    checks.append(check("generation_config eos 冲突与停止机制对照",
                        gc.get("eos_mismatch", {}).get(
                            "generation_config") == 151643
                        and gc.get("eos_mismatch", {}).get(
                            "tokenizer") == 151645
                        and gc.get("r14_had_no_eos_check") is True
                        and gc.get("absent_eos_never_misfires") is True
                        and gc.get("with_eos_matches_expected_pos") is True
                        and gc.get("base", {}).get("do_sample") is False
                        and gc.get("instruct_2507", {}).get(
                            "do_sample") is True))
    bf = s15.get("bf16_full_decoder", {})
    checks.append(check("BF16 完整 decoder 复验与 R12 相反且如实解释",
                        bf.get("opposite_to_r12") is True
                        and bf.get("mean", {}).get(
                            "bf16_global_token_agree_pct") == 100.0
                        and bf.get("mean", {}).get(
                            "bf16_global_logits_maxerr") > 0.05
                        and bf.get("mean", {}).get(
                            "mean_top1_top2_gap") > 1.0
                        and bf.get("n_conditions") == 5
                        and bf.get("bf16_is_bit_level_simulation") is True
                        and "77.08" in pf["bf16_full_decoder"]
                        ["r12_reference"]["what"]))
    checks.append(check("静态侧前置清单确实补完且指向真实资源",
                        len(s15.get("static_side_truly_done", [])) == 8
                        and "403" in " ".join(
                            s15.get("static_side_truly_done", []))
                        and "tokenizer" in " ".join(
                            s15.get("static_side_truly_done", []))))
    gm9 = open(os.path.join(OUT, "GPU_MIGRATION.md"),
               encoding="utf-8").read()
    checks.append(check("施工图已写明第十五轮静态前置补完",
                        "第十五轮" in gm9
                        and "531" in gm9
                        and "151643" in gm9
                        and "100.0" in gm9
                        and "74" in gm9
                        and "vram_minimum_gb" in gm9))
    led = open(os.path.join(OUT, "claim_ledger.md"),
               encoding="utf-8").read()
    checks.append(check("可读账本已追加第十五轮 C37–C41",
                        "第十五轮追加" in led
                        and all(f"C{i}" in led
                                for i in (37, 38, 39, 40, 41))))


def check_policy_parity(checks):
    """运行时 store 与离线模拟是否真的同源。"""
    m0 = ActivaMoE.from_pretrained(MODEL, backend="sharded",
                                   budget_mib=0.3)
    ev, toks, _ = record_one(m0, "ROMEO: AB ", 32, 0)
    seq = [(e["layer"], e["expert"]) for e in ev]
    cfg = m0.config
    expert_bytes = _shard_body_bytes(cfg)
    slot_bytes = m0.store.slot_bytes
    m0.close()
    cap = 4
    budget_mib = cap * expert_bytes / 2**20
    online = [p for p in POLICIES if p != "lfu_oracle_pin"]
    rows = []
    for p in online:
        m = ActivaMoE.from_pretrained(
            MODEL, backend="sharded", budget_mib=budget_mib,
            cache_policy=p)
        try:
            buf = bytearray(slot_bytes)
            hits = 0
            for k in seq:
                before = m.store.stats["cache_hits"]
                # 每步独立 token_local：保证每次访问都进槽位分支，
                # 与离线模拟「每次访问都 observe」口径一致
                m.store.get(k[0], k[1], {}, buf)
                hits += m.store.stats["cache_hits"] - before
            sim = simulate(seq, cap, p, slot_bytes,
                           n_layers=cfg.L, ttl=16)
            rows.append({"policy": p, "runtime_hits": hits,
                         "offline_hits": sim["hits"],
                         "equal": hits == sim["hits"],
                         "runtime_hit_pct": round(
                             100 * hits / len(seq), 2)})
        finally:
            m.close()
    for r in rows:
        print(f"    {r['policy']:17s} runtime {r['runtime_hits']:3d} "
              f"/ offline {r['offline_hits']:3d}  equal={r['equal']}")
    checks.append(check("运行时与离线策略同源（全部命中数相等）",
                        all(r["equal"] for r in rows),
                        f"{sum(r['equal'] for r in rows)}/{len(rows)}"))
    return rows


def check_default_path(checks):
    """默认 lru 不破坏原有逐 token 一致性契约。"""
    ref = ActivaMoE.from_pretrained(MODEL, backend="resident")
    try:
        base = ref.generate("ROMEO: ", 32).tokens
    finally:
        ref.close()
    rows = []
    for bk in ("sharded", "mmap"):
        m = ActivaMoE.from_pretrained(MODEL, backend=bk,
                                      budget_mib=0.3)
        try:
            t = m.generate("ROMEO: ", 32).tokens
            rows.append({"backend": bk, "identical": t == base,
                         "policy": m.store.cache_policy})
        finally:
            m.close()
    checks.append(check("默认 lru 下三后端与全量常驻逐 token 一致",
                        all(r["identical"] for r in rows)
                        and all(r["policy"] == "lru" for r in rows),
                        str(rows)))
    return rows


def check_offset_roundtrip(checks):
    """偏移表重建目录：逐字节 + verify + 三后端逐 token。"""
    out = os.path.join(OUT, "model_from_offsets")
    shutil.rmtree(out, ignore_errors=True)
    meta = build_model_from_offsets(CKPT, MODEL, out)
    byte_same = True
    for l in (0, 1):
        a = open(os.path.join(MODEL, "shards", f"L{l:03d}.ash"),
                 "rb").read()
        b = open(os.path.join(out, "shards", f"L{l:03d}.ash"),
                 "rb").read()
        byte_same &= (a == b)
    v = verify_model(out, quiet=True)
    agree = []
    for bk in ("resident", "sharded", "mmap"):
        x = ActivaMoE.from_pretrained(MODEL, backend=bk)
        y = ActivaMoE.from_pretrained(out, backend=bk)
        try:
            agree.append(x.generate("ROMEO: ", 32).tokens
                         == y.generate("ROMEO: ", 32).tokens)
        finally:
            x.close(); y.close()
    checks.append(check("偏移表重建分片与 converter 逐字节相同",
                        byte_same))
    checks.append(check("重建目录 verify 16/16 且三后端一致",
                        v["checked_shards"] == 16
                        and v["backends_agree"]))
    checks.append(check("重建目录三后端与参照逐 token 一致",
                        all(agree), f"{sum(agree)}/3"))
    checks.append(check("重建未调用 safetensors.load_file",
                        meta["safetensors_load_file_used"] is False))
    return {"byte_same": byte_same, "verify": v["checked_shards"],
            "agree": agree, "meta": meta}


def write_index(result):
    p = os.path.join(OUT, "repro_index.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("""# 0.1α 研究实验一页索引（自动生成，勿手改）

> ⚠️ **仅试验阶段 · 完全未在 GPU 上实测 · 未加载真实大模型权重**。
> 本页所有数字都是 (c) 类：本机 CPU / numpy、解析式仿真、自训练 tiny
> 字符级 MoE。报告中 (a) 类数字是他人在其硬件上的实测，不可横比，
> 不代表本原型表现。

## 一键复现

```bash
python research/run_research.py     # 第一轮：trace 账本 + 六种策略 A/B
python research/run_phase2.py       # 第二轮：门控 / 分组 / 全因子 / 偏移表
python research/run_phase3.py       # 第四轮：命名适配 / trace 敏感性 / 声明审计
python research/run_phase5.py       # 第五轮：P5 计算图内核的 CPU 验证
python research/run_phase6.py       # 第六轮：合成 Qwen3-MoE 计算图链路闭环
python research/run_phase7.py       # 第七轮：与真实 HF 建模源码核对契约
python research/run_phase8.py       # 第八轮：融合格式链路闭环 + P4 接口化
python research/run_phase9.py       # 第九轮：跨 seed 鲁棒性复验 + 结论修订账本
python research/run_phase10.py      # 第十轮：多分片契约修复 + 真实公开元数据审计
python research/run_phase11.py      # 第十一轮：真实计算图语义对齐 + 真实形状偏移表压测
python research/run_phase12.py      # 第十二轮：Attention/RoPE 契约 + 完整常驻账 + HF 语义闭环
python research/run_phase13.py      # 第十三轮：config 逐字段核对 + 上下文口径 + 量化打包契约
python research/run_phase14.py      # 第十四轮（收口轮）：结构完整 decoder 链路 + 量化 5 步转换器
python research/run_phase15.py      # 第十五轮：接真实权重前的最后三项静态前置
python research/verify_all.py       # 收口：口径 + 同源 + 往返 + 接入层 + 内核 + 链路 + 契约 + 融合 + 鲁棒性 + 分片 + 语义 + attn + 元数据 + 完整结构 + 静态前置
```

## 第三、四轮

| 轮次 | 做了什么 | 结论 |
|---|---|---|
| 三（收口） | `--cache-policy` 接进运行时、`VictimSelector` 与离线同源、偏移表端到端重建 | 5/5 同源；默认 lru 未改；抓到 2 个真 bug |
| 五（P5 内核） | 4 个适配内核（BF16 / 分组 int4 含 zero / SwiGLU / RoPE）与独立参考对拍，合成 Qwen3 链路 | 全部对上；但量化相对 L2 误差 0.2279，**有损**；7 项 gap 仍 5 项需真实权重+GPU |
| 六（链路闭环） | 命名/偏移 → 按 (层,专家) 分片 → 只读激活专家 → int4/BF16 → SwiGLU → greedy；G4 共享专家结构账 | 6/6 硬检查；发现**激活漂移**（量化改变后续步 router top-k）；省驻留上限降 0.03~8.33pp |
| 七（源码核对） | 取 `transformers` 真实建模源码，把 4 套命名约定对其 state_dict 跑一遍；补融合约定与按专家切片 | **旧约定 expert 命中 0**（此前 4/4 只是自造假头部自验）；融合格式每专家 **2 次 pread**；MoE 层数被朴素推断高估 7 层；**G7 下调**，三态 2/3/5 → **1/4/6** |
| 八（融合闭环） | `parse_fused_offsets` → 2 次 pread → BF16 → SwiGLU → greedy；真实 (out,in)/RMSNorm 语义；缓存粒度预算扫描；P4 接口化 | 15 组逐 token 一致、记账全干净；**缓存「必须成对」预期被数据推翻**（阈值 18432B）；布局字节相同 pread 2×；P4 6 项仍 5 项未满足 |
| 九（鲁棒性） | 8 seed × 3 拓扑复验缓存结论；12 seed 复验激活漂移；48 配置解析稀疏层；13 条结论修订账本 | 缓存两结论 **24/24 稳定**（但预算网格**内生性**已声明）；抓到第六轮**判据口径错误**（layer0 12/12、整步 8/12）；一致率跨 seed **0~100%**；默认 step=1 时高估 0；账本 6 站得住 / 3 降级 / 3 推翻 / 1 需限定 |
| 十（分片） | 真实多分片 `index.json` 契约；修 `inspect_checkpoint` 静默漏报；真实公开 config/index 文本审计；真实规模解析账 | **12 布局里 11 种旧路径给错、7 种「非零但错误」部分漏报**；第三次命名盲区（MLX `switch_mlp`）；真实 30B-A3B 单步 **3.375 GiB**、驻留比 **6.25%**、缓存阈值同为 3.375 GiB；48 层全 MoE、高估 0 |
| 十一（语义） | 对真实建模源码逐项对齐 R8 链路；按真实 k/E 比例多层自回归；真实形状 header-only 偏移表压测 | **R7 的 E+1=共享专家被推翻**（是 mask padding 占位类）；k=2 掩盖累加顺序差异、真实 k=8 才显现（但 token 级等价）；单步 argmax 全一致是假象，关归一化在真实比例下 **6/6 组第 0 步激活翻转**、token 一致率 **25.69% vs 94.44%**；BF16 回退改轨迹不改 token；**6144 条目 / 零权重字节读写**算对 |
| 十二（attn） | 真实 `rotate_half`/qk_norm/GQA/RoPE 源码核对；完整常驻账；把真实 HF 语义接进多分片链路；dtype→I/O 账 | **R5 的 RoPE 内核写错且『独立参考』同错**（第五次盲区、首个内核 bug，hf vs legacy cos **0.5774**）；**R11 dense 低估 1.688 GiB**（1.183→2.871）；完整参数 **30.53 B** 自校验；32K 不可省下限 **9.246 GiB**；完整 BF16（含 logits 回退）使 token 一致率 **100%→77.08%**，**收紧** R11 结论；逐层 Jaccard **0.7995**、pread 差 **-2.333**；闭环 9/9 与同口径参考一致 |
| 十三（契约） | 首次逐字段核对元数据本身；上下文三档 KV 账；MLX/AWQ/自研量化打包契约；model 级边界 | **18 字段一致 / 0 错 / 1 快照分歧 / 15 漏登记 / 默认值陷阱 5 处**；`head_dim` **不在 Config 类**（兜底 64 会少 0.844 GiB）；**R12 的 9.246 只是 32K 档**，40960→**9.996**、128K→**18.246 GiB**；**第六次盲区：自研 int4 是第三种量化格式**，误读相对 L2 **1.21 / 0.73**；token 结论建立在合成 head + ones final norm |
| 十四（**收口**） | 结构完整 decoder 参考链路（含 attention/GQA/qk_norm/split-half RoPE/causal mask/KV cache/final norm/lm_head）+ 纯 Python 独立参考 + 量化 5 步转换器 | **核心主张在完整结构下仍成立**（激活专家 vs 全量 maxerr **0**、cache vs 重算 **~1e-6**、3/3 逐 token 一致）；纯 Python 独立参考 maxerr **~1e-6**，挡住「同错互验」；**R12 RoPE bug 在完整链路里确实改输出**（交错式 token 一致率 **33.33%**）、tied head **0%**；量化转换器可执行：**AWQ group 对齐 128→128 无损**（0.143822）、跨 group **0.200838**、MLX 轴不同**必有损**（0.16519）、漏 order 逆重排 **1.234716**；**CPU 侧静态核对到此收口** |
| 十五（**静态前置补完**） | 完整 checkpoint 键清单 / 形状·轴契约；generation_config + 停止条件；完整 decoder 的 BF16 复验 | **HF 融合版 531 键 / 30.53 B / 56.87 GiB BF16**，与 R12 **独立自校验一致**；**R11 探针漏 337 键且把 `lm_head.weight` 写成 `[d,V]`（真实 `[V,d]`）**（第七次契约盲区）；所有 Linear 是 `(out,in)` → 接权重须转置；**74 GB 全量常驻 vs 9.246 GiB 按需下限两个口径**；**Base eos 151643 与 tokenizer 151645 冲突**（issue #1422）、R14 **从没检查 EOS**；**BF16 在完整 decoder 上 100% token 一致，与 R12 的 77.08% 相反**（gap 1.158 > 扰动 0.0696）；**静态侧至此真的做完** |
| 四（接入层） | 4 套主流 MoE 命名适配、外部 trace 导入与敏感性、全仓声明审计、**GPU 迁移施工图** | **名字能解析 ≠ 权重能直接用**（7 项 gap，CPU 仅可验 2 项）；上一轮「策略收益有限」是**负载依赖**结论；4 份旧报告补齐 0.1α 口径头 |

第四轮产物：`name_probe/naming_report.json`、
`trace_sensitivity/sensitivity_report.json`（含 4 套合成 trace）、
`claim_audit.json` / `claim_audit.md`、`phase3_summary.json`、
`GPU_MIGRATION.md`。

**施工图不是实验结果**：9 个 GPU 实验（E1–E9）全部尚未执行，
P4（真实权重 + GPU + 同口径基线）与 P5（SwiGLU / 真实反量化 / RoPE
计算图）是硬门槛。跨过去之前不写「可用」「超越」。

## 产物与结论

| 产物 | 内容 | 结论 |
|---|---|---|
| `trace_ledger.json` / `policy_ab.json` / `policy_ab.png` | 真实 router 账本、六种策略 A/B | 策略收益有限（最佳 +4.32pp），否决继续投入 |
| `prefetch_gate.json` / `prefetch_gate.png` | mincore 门控 + 注入延迟扫描 | **降级为形式验证**；门控是 window/delay 比值开关；页冷热对照失败 |
| `grouping.json` | 跨请求 Jaccard 分组 + strict 对拍 | **否决接入**；命中 0 变化、GEMM +103%、wall 无改善 |
| `quant_factor.json` | 9 配置 × 2 页状态全因子 | 位宽影响随后端反转；冷/热对照未建立 |
| `offset_table.json` | safetensors (层,专家) 偏移表 | 16/16 逐字节对拍；GGUF 未读未验证 |
| `model_from_offsets/` | 偏移表重建的可部署目录 | 分片逐字节相同、三后端逐 token 一致 |
| `name_probe/naming_report.json` | 4 套主流 MoE 命名 + 语义 gap | 名字映射解决但权重不可直接用 |
| `trace_sensitivity/sensitivity_report.json` | 4 套合成 trace 回放 | 策略结论负载依赖（高倾斜下 +14.93pp） |
| `claim_audit.json` / `.md` | 14 条历史表述的口径登记 | 4 份旧报告已补 0.1α 头 |
| `kernel_probe.json` / `p5_pipeline.json` | 4 个适配内核对拍 + 合成链路 | 内核写对了，端到端没做 |
| `gap_revision.json` | 7 项 gap 三态修订 | 2 完整可验 / 3 仅内核 / 5 需真实权重+GPU |
| `graph_bridge/graph_bridge_report.json` | 合成 Qwen3-MoE 计算图链路 6 组变体 | 6/6 硬检查；含激活漂移与缓存 pread 账 |
| `phase6_summary.json` | 第六轮摘要 | G4 结构账 CPU 可验，路由局部性仍需真权重 |
| `real_spec/source_manifest.json` | 真实建模源码 URL + 关键行摘录 | 权重下载仍 403；**源码级**核对，非权重文件验证 |
| `real_spec/spec_probe.json` | 旧约定命中矩阵 / 融合切片 / 稀疏层 | 0 命中 / 2 次 pread / 高估 7 层 |
| `gap_revision_v7.json` | G7 下调后的权威三态 | **1/4/6**，v5 的 2/3/5 已标记 historical |
| `fused_bridge/fused_bridge_report.json` | 语义 / 缓存扫描 / 布局对照 | 0 误差 / 阈值 18432B / 字节相同 pread 2× |
| `fused_bridge/p4_contract.json` | P4 六项要求 + 只读头部结构预检 | 5 项未满足；权重数据区 0 字节；`synthetic_demo_only` |
| `robustness/robustness_report.json` | 24 组缓存 + 12 seed 漂移 + 48 配置解析 | 100%/100%；layer0 12/12、整步 8/12；step=1 高估 0 |
| `shard_bridge/shard_bridge_report.json` | 多分片链路 / 审计 / 12 布局扫描 | 9 组逐 token 一致、记账全干净；11/12 旧路径错 |
| `real_semantics/real_semantics_report.json` | 真实语义对拍 / 自回归 / E+1 纠正 / 形状压测 | 25.69% vs 94.44%；6144 条目；零权重字节读写 |
| `preflight/preflight_report.json` | 531 键清单 / eos 冲突 / BF16 复验 | 30.53 B 自校验；151643≠151645；100% vs 77.08% |
| `preflight/preflight_excerpt.txt` | 建模源码 / generation_config 关键行摘录 | 非 curl 原始文件；不提交第三方源码副本 |
| `full_decoder/full_decoder_report.json` | 结构完整链路 / 独立参考 / 量化 5 步转换器 | 激活 vs 全量 0 误差；交错式 RoPE 33.33%；AWQ 无损 0.143822 |
| `meta_contract/meta_contract_report.json` | config 三方对账 / 上下文三档 / 量化格式对拍 | 18 一致、5 陷阱；18.246 GiB；误读 1.21 |
| `meta_contract/source_excerpt.txt` | 两份 config 快照 + 多份源码关键行摘录 | **非 curl 原始文件**；不提交第三方源码副本 |
| `attn_contract/attn_contract_report.json` | RoPE bug / qk_norm / GQA / 完整常驻账 | hf vs legacy cos 0.5774；30.53 B；32K 下限 9.246 GiB |
| `attn_contract/attn_source_excerpt.txt` | Attention 段真实源码关键行摘录（45 条） | **不提交第三方源码副本** |
| `hf_bridge/hf_bridge_report.json` | 真实 HF 语义多分片闭环 + dtype→I/O 账 | 9/9 闭环；Jaccard 0.7995；pread 差 -2.333 |
| `real_semantics/source_excerpt.txt` | 真实建模源码关键行摘录（22 条） | **不提交第三方源码副本** |
| `real_meta_report.json` | 真实公开 config/index 文本登记 + 规模账 | **非本沙盒下载的原始文件**；跨量化格式**不可横比** |
| `claim_ledger.md` | 13 条历史结论 + 第十轮追加 4 条 | 引用历史数字前必查 `status` 与 `scope` |
| `GPU_MIGRATION.md` | E1–E9 可执行施工图 | **全部尚未执行**；P5 = 内核 + 两条合成链路 + 源码契约 + 融合闭环 + 鲁棒性复验，真实权重端到端没做 |
| `verify_all.json` | 本页自检结果 | 见下 |

## 收口自检

""")
        f.write(f"- 检查项 **{result['passed']}/{result['total']}** 通过\n")
        f.write("- 运行时缓存与离线 A/B **同源**（`VictimSelector`），"
                "默认策略仍是 `lru`\n")
        f.write("- `--cache-policy` / `--gemm-backend` 为可开关能力，"
                "**未改默认推理路径**\n\n")
        f.write("""## 仍然没做（不是遗漏，是硬件边界）

- 无任何 GPU / CUDA 实测，无 35B-A3B、671B 等真实大模型权重加载；
- GGUF 解析未读未验证（`OffsetTable.from_gguf` 明确抛 NotImplementedError）；
- 冷/热页对照在本容器无法建立（`mincore` 恒报 0 页驻留、fadvise 无效）；
- 预取注入延迟是解析式仿真，不是设备实测；
- 4 套命名约定只用**合成的零权重假头部**验证，未下载任何真实 checkpoint；
- 4 套敏感性 trace 全是**合成**，不是真实模型 router 遥测；
- 第五轮 4 个内核与合成链路用的是**随机合成权重**，只证明内核逻辑写对，
  不证明真实 checkpoint 可加载（真实 GPTQ actorder / 共享专家 / MLA / tokenizer 未对齐）；
- 第六轮链路是**自定义合成 int4 格式 + 固定 seed 随机权重**，无 attention /
  KV cache / tokenizer / 真实位置编码，只跑 MoE block + 线性 head；
  **未接入默认 `runtime._step`**；量化相对 fp32 的逐 token 一致率 100% / 25%
  如实记录，不是「量化无损」的证据；
- 第七轮规范来自 **GitHub raw 上的 transformers 建模源码**，真实 checkpoint
  下载仍被 403 拒绝，**没有解析或加载过任何真实权重文件**；融合约定只用
  合成假头部验证；旧 4 套约定对真实融合名字 expert 命中 0；
- 第八轮链路是**合成 BF16 权重**（真实命名与 shape，但不是真实 checkpoint），
  无 attention / KV / tokenizer / 真实 RoPE，只跑 MoE block + RMSNorm +
  线性 head；与默认 `runtime._step` 完全隔离；缓存扫描 15 组的 I/O 数字
  是离线账，不是 wall 延迟；`inspect_checkpoint` 只读头部、权重数据区 0 字节；
- 第九轮全部是**合成权重离线账 + 纯结构解析**；缓存预算档按 step_bytes
  比例构造，阈值落在 1.0× 部分**内生于网格**，不是完全独立验证；
  第六轮「首步激活必然一致」硬判据已**修正为第 0 层**；
  `claim_ledger.md` 标出 3 条已推翻、3 条已降级结论，引用前必查；
- 第十轮的真实元数据是**公开网页文本转述**，不是本沙盒下载的原始文件
  （huggingface.co 直连仍 403）；MLX 6bit / 4bit / AWQ 4bit 的
  `total_size` 与条目数**不可横比**；规模账是 (a) 解析账、非 GPU 实测，
  不含 attention / dense / embed / KV / 量化元数据；
- 第十一轮的建模源码是 curl 到的公开文件，但**只提交关键行摘录**、
  不提交源码副本；权重全部合成，header-only 压测**零权重字节读写**；
  语义对拍中的 `argmax` 是**线性 head + 合成权重**，不是真实语言模型
  输出；`norm_topk_prob`/BF16 回退结论是**多层合成离线观测**，需加
  dtype 口径限定，不可直接外推真实 BF16 前向的激活轨迹；
- 第十二轮**修正 R5 的 RoPE 内核结论**（内核本身写错，旧实现保留并标注
  不适用真实模型）；**修正 R11 的 dense 1.183 GiB**；完整常驻账是
  (a) 解析值、非 GPU 实测，不含激活值/临时 buffer/CUDA context/碎片；
  dtype→I/O 账是合成离线对照，历史 fp32 轨迹数字只能当**同量级估计**；
- 第十三轮的 config 快照是**公开页面收录文本**（非 curl 原始文件），
  两份快照在 `intermediate_size` 上分歧且未确认哪个是 Base 版；
  MLX/AWQ 打包是**按公开契约重建的模拟**，不是其内核复现；上下文账
  按 token 数线性外推 KV，**不宣称模型在 128K 下能正常工作**；
- 第十四轮的「结构完整 decoder」是**小尺寸合成权重的参考实现**
  （d=32 / L=2 / E=8 / fp32 主算），不是真实语言模型；无 tokenizer、
  无真实 checkpoint、无 GPU。它的 token 序列只是合成链路的输出，
  **不是语言模型质量证据**；量化转换器验证的是格式契约，不是真实
  量化模型精度。**CPU 侧静态核对到此收口**：剩余项需真实权重
  （直连 403）/ tokenizer / GPU，继续堆静态核对只会灌水；
- 报告第十一章列出的 9 类结论，全部必须等真实 GPU + 真实权重
  （见 `GPU_MIGRATION.md` 的 E1–E9 与 P4/P5 门槛）。

**CPU 侧到此收口**。在跨过硬件门槛前，本仓库保持 0.1α 试验口径，
不写「超越 / 领先 / 可用」，不做容量规划或上线决策。
""")


def main():
    print("=== 0.1α 研究产物复现自检 ===")
    checks = []
    print("\n[1] 口径标记")
    check_disclaimers(checks)
    print("\n[2] 运行时 / 离线策略同源")
    parity = check_policy_parity(checks)
    print("\n[3] 默认路径未破坏")
    default = check_default_path(checks)
    print("\n[4] 偏移表往返")
    roundtrip = check_offset_roundtrip(checks)
    result = {"checks": checks,
              "passed": sum(c["ok"] for c in checks),
              "total": len(checks),
              "parity": parity, "default_path": default,
              "offset_roundtrip": roundtrip,
              "gpu_tested": False, "production_ready": False}
    json.dump(result, open(os.path.join(OUT, "verify_all.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    write_index(result)
    print(f"\n结果: {result['passed']}/{result['total']} 通过"
          f"  (research/verify_all.json, research/repro_index.md)")
    return 0 if result["passed"] == result["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
