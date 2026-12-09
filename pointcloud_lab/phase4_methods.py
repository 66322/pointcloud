"""Torch-free identities and data requirements for the fourth-stage suite."""

from importlib.metadata import PackageNotFoundError, version
import re


POINTCEPT_PTV3_PIN = "4e277e6802eb3a6299fd71f707394d918b96f5fc"
POINT_PROBE_PRESETS = {"sonata_small": "sonata_small", "concerto": "concerto_origin", "utonia_tiny": "utonia_tiny"}
POINT_PROBE_METHODS = {f"b8_{name}_{variant}": (preset, variant == "pretrained")
                       for name, preset in POINT_PROBE_PRESETS.items() for variant in ("random", "pretrained")}


def point_probe_runtime_error():
    try:
        torch_version = version("torch")
        match = re.match(r"^(\d+)\.(\d+)", torch_version)
        if match and tuple(map(int, match.groups())) >= (2, 10):
            return None
    except PackageNotFoundError:
        torch_version = "unavailable"
    return f"Pointcept PTv3 requires Torch >= 2.10 (active: {torch_version}) and matching DITR extensions"

PHASE4_METHODS = (
    # B1: Image upsampling
    "b1_bilinear", "b1_anyup_linear", "b1_uplift_fast", "b1_jafar_rope", "b1_rgb_refine", "b1_hard_hires",
    "b1_grid_2x_linear", "b1_anyup_official",
    "b1_dinov2s_grid_2x", "b1_uplift_s14_official", "b1_jafar_s14_official", "b1_loftup_s14_official",
    "b1_local_hires_control", "b1_local_hires_dino",
    # B2: Visual denoising / proxies
    "b2_high_norm_suppress", "b2_dvt_pe_proxy", "b2_spatial_smooth_proxy",
    "b2_spectral_qkv", "b2_position_field",
    # B3: Frequency enhancement
    "b3_alpf", "b3_ahpf", "b3_freq_fusion", "b3_haar_wavelet", "b3_quality_gated_ahpf",
    "b3_uniform_detail", "b3_geometry_depth_detail",
    "b3_freqfusion_pair_control", "b3_official_freqfusion",
    # B4: VFM adapters
    "b4_adapter", "b4_lora", "b4_fit3d_concat", "b4_rein_token", "b4_backbone_lora", "b4_full_finetune", "b2_multilayer", "b1_input_518",
    "b4_backbone_adapter", "b4_official_rein",
    "b5_dinov2_matched_size", "b5_dinov3_vitl16",
    # B6-B7: Point branch
    "b6_knn_prop", "b6_geom_prop", "b6_lact_fast_weight", "b7_local_geom", "b7_frnet_1x3_ring",
    "b6_exact_knn", "b6_multiscale_knn", "b7_normals_curvature", "b7_fourier_xyz", "b7_point_voxel_range",
    "b6_window_256", "b6_window_512", "b6_morton_fixed", "b6_hilbert_fixed",
    "b6_ssm_memoryless", "b6_ssm_morton", "b6_ssm_hilbert",
    "b8_cross_ptv3_dinov2", "b8_cross_ptv3_dinov3", "b8_cross_litept_dinov2", "b8_cross_litept_dinov3",
    *POINT_PROBE_METHODS,
    # B9-B10: Fusion & synergy
    "b9_path_consistency", "b9_lidar_only", "b9_fresh_lidar", "b10_mscr_synergy",
    "b9_encoder_residual", "b9_decoder_residual_matched",
    "b10_shared_private", "b10_factorized_control",
    *(f"b9_only_dec{stage}" for stage in range(4)),
    *(f"b9_drop_dec{stage}" for stage in range(4)),
    # B12-B14: Correspondence & occlusion in the native DITR route
    "b12_anchors_horiz", "b12_anchors_iso", "b12_anchors_ring9", "b12_anchors_vert", "b12_center", "b12_dynamic",
    "b12_coarse_to_fine",
    "b13_unchecked", "b13_depth_splat", "b13_min_pool_3x3", "b13_single_pixel", "b13_raw_depth_3x3",
    "b14_softmax", "b14_searaft_reject", "b14_null", "b14_sigmoid",
    "b14_geometry_only", "b14_semantic_only",
    # B15-B19: Quality & missing robustness
    "b15_upfuse_drift", "b15_static_evidential", "b15_dynamic_evidential", "b15_complement", "b16_projected_grad", "b17_bidirectional", "b17_conflict_reconstruct",
    "b16_mm_joint", "b16_mmpareto", "b16_sam_joint", "b16_msam",
    "b17_oneway_matched", "b17_conflict_suppress", "b17_conflict_reject",
    "b15_static_evidential_dark", "b15_corrupt_control",
    "b15_aleatoric_discount", "b15_epistemic_discount", "b15_intensity_control", "b15_point_quality",
    "b18_isolated_control", "b18_switch_dropout", "b18_mofe", "b18_metabev_mofe", "b19_unshared_slkd", "b19_unshared", "b19_shared_head_slkd",
    "b18_paired_ce", "b18_switch_paired_ce",
    "b18_local_projected_mask", "b18_local_rgb_occlusion", "b18_local_rgb_stripes",
    "b19_fixed_slkd", "b19_ema_slkd", "b19_selective_ema_slkd", "b19_feature_kd",
    "b19_progressive_independent", "b19_gap_align",
    # B21: Temporal memory
    "b21_ema_memory", "b21_lact_4d_memory",
    "b21_pair_lidar", "b21_pair_lidar_decay", "b22_pair_static_gate",
    "b21_previous_image_persistent", "b21_previous_image_transient", "b22_previous_image_static_gate",
    # B23-B25: Extensions
    "b23_topk_attn", "b23_attn", "b24_focal", "b24_small_boost", "b25_missing_token", "b25_seq_ib",
    "b23_valid_mean", "b23_quality_weighted", "b23_depth_weighted",
    "b24_ce_only", "b24_class_reweighted", "b24_boundary_ce", "b24_hard_ce",
    "b24_within_class_uniform", "b24_within_class_hard",
)

PROPAGATION_METHODS = (
    "b27_grid_region", "b30_geo_soft", "b30_geo_hard", "b30_sem_aux_control",
    "b30_sem_soft", "b30_sem_hard", "b30_uncertainty",
    "b31_global", "b31_online", "b31_online_no_reject",
    "b30_knn1", "b30_knn4", "b30_knn8", "b30_knn16",
    "b30_k8_geo_soft", "b30_k8_geo_hard", "b30_k8_radius", "b30_k8_sem_aux",
    "b30_k8_sem_soft", "b30_k8_sem_soft_aux", "b30_k8_sem_hard_aux",
    "b31_online_top3", "b31_online_all", "b31_global_online", "b31_online_super", "b31_online_support1",
    "b37_negative", "b37_distance", "b37_region", "b37_reliable_source",
)
REGION_BACKBONES = ("b27_cross_ptv3_dinov2", "b27_cross_litept_dinov2")
DIVEUP_METHODS = ("b1_diveup_s14_official", "b1_diveup_l14_official")
VISUAL_POOL_METHODS = ("b33_mean", "b33_masked_mean", "b33_support_mean", "b33_geometry_mean", "b33_learned_geometry_mean")
REDESIGN_POOL_METHODS = ("valid_isolated", "redesign_point_votes", "redesign_patch_votes")
REDESIGN_BLUR_METHODS = ("redesign_blur_clean", "redesign_blur_exposed", "redesign_blur_consistency")
UNIMODAL_METHODS = (
    "b32_visual_mid", "b32_visual_equal", "b32_scale_layer", "b32_static_mix", "b32_cond_layer",
    "b32_fdr", "b32_deep_ce", "b32_self_kd", "b32_selective_kd",
    "b33_point_bypass", "b33_subvoxel_bypass",
    "b34_boundary_contrast", "b34_decoder_noise",
    "b35_rgb_restore", "b35_feature_restore", "b35_depth_filter",
)
RESTORATION_METHODS = ("b15_corrupt_control", "b15_upfuse_drift",
                       "b35_rgb_restore", "b35_feature_restore", "b35_depth_filter")
UNIMODAL_WEATHER_METHODS = (*RESTORATION_METHODS, "control", "b32_visual_equal",
                            "b33_point_bypass", "b32_fdr")
AUTONOMOUS_QUERY = ("autonomy_dense_query", "autonomy_sparse_query", "autonomy_geometric_query", "autonomy_naf",
                    "autonomy_uniform_query", "autonomy_density_query", "autonomy_range_query")
AUTONOMOUS_EXTERNAL_VISION = ("autonomy_dinov2_g", "autonomy_dinov3_l")
AUTONOMOUS_SHARED = (*AUTONOMOUS_EXTERNAL_VISION, "autonomy_b_shared", "autonomy_late_lite")
AUTONOMOUS_B = (*AUTONOMOUS_SHARED, "autonomy_b_oneway", "autonomy_b_bidirectional",
                "autonomy_b_detach", "autonomy_b_aux")
AUTONOMOUS_PMM = ("autonomy_c_pmm_zero", "autonomy_c_pmm")
AUTONOMOUS_PROPAGATION = ("autonomy_c_prop_off", "autonomy_c_prop_fixed", "autonomy_c_prop_reliable")
REDESIGN_FUSION_METHODS = ("autonomy_redesign_residual_joint", "autonomy_redesign_residual_isolated")
AUTONOMOUS_C = ("autonomy_c", "autonomy_c_aux", "autonomy_c_protected", "autonomy_c_fast",
                "autonomy_c_transfer", "autonomy_c_frozen", "autonomy_c_missing",
                "autonomy_c_missing_aux", "autonomy_c_missing_balanced", *AUTONOMOUS_PMM, *AUTONOMOUS_PROPAGATION,
                *REDESIGN_FUSION_METHODS)
AUTONOMOUS_POINT = ("autonomy_lite_only", "autonomy_lite_xyz", "autonomy_lite_ring_id")
AUTONOMOUS_LITE = ("autonomy_late_lite", "autonomy_c_fast", *AUTONOMOUS_POINT)
AUTONOMOUS_REGION = ("autonomy_region_semantic", "autonomy_region_point", "autonomy_region_mean",
                     "autonomy_region_affinity", "autonomy_region_affinity_aux")
AUTONOMOUS_FUSED = (*AUTONOMOUS_B, *AUTONOMOUS_C, *AUTONOMOUS_QUERY, *AUTONOMOUS_REGION, "autonomy_a_fresh")
AUTONOMOUS_METHODS = (*AUTONOMOUS_FUSED, *AUTONOMOUS_POINT, "autonomy_a_sync")
CAMERA_LAYOUT_METHODS = frozenset(AUTONOMOUS_FUSED) - {"autonomy_a_fresh"}
LIDAR_DISTILL_METHODS = frozenset({"het_lidar_distill", "b19_lidar_linear", "b19_lidar_mlp"})
COMPETITIVE_CORRESPONDENCE = ("b13_adaptive_depth", "b23_consensus", "b23_incidence", "b23_center_weighted")
LSS_METHODS = ("ptv3_redesign_pointwise", "ptv3_redesign_lss")
SLOT_METHODS = ("ptv3_slots_pointwise", "ptv3_slots_grid", "ptv3_slots_ancestor")
SPCD_METHODS = ("i1_spcd_patch", "i1_spcd_geometry", "i1_spcd_subpatch")
PURE_DETAIL_METHODS = frozenset({"ptv3_b34_boundary", "ptv3_b33_absolute", "ptv3_b33_relative",
                                *LSS_METHODS, *SLOT_METHODS})
PHASE5_METHODS = (*COMPETITIVE_CORRESPONDENCE, "het_b19_shared_decoder", "het_lidar_distill", "b19_lidar_linear", "b19_lidar_mlp", *PROPAGATION_METHODS,
                  *REGION_BACKBONES, *DIVEUP_METHODS, *VISUAL_POOL_METHODS, *UNIMODAL_METHODS, *AUTONOMOUS_METHODS,
                  *sorted(PURE_DETAIL_METHODS), *SPCD_METHODS, "b1_anchorup_l14_official", "b3_freqfusion_projection_guard")
R04_NATIVE_METHODS = ("b25_route_dense", "b25_route_fixed", "b25_route_support")
NATIVE_HOOK_METHODS = PHASE4_METHODS + PHASE5_METHODS + R04_NATIVE_METHODS + REDESIGN_POOL_METHODS + REDESIGN_BLUR_METHODS

# These historical IDs remain discoverable while the required inputs are developed.
BLOCKED_METHODS = {
    "b21_ema_memory": "requires chronological scene batches, per-frame poses, and exactly one update per frame",
    "b21_lact_4d_memory": "requires chronological scene batches, per-frame poses, and a TTA-safe memory policy",
}

DEPTH_METHODS = frozenset(m for m in (*PHASE4_METHODS, *COMPETITIVE_CORRESPONDENCE)
                          if ((m.startswith(("b13_", "b14_")) and m not in {"b13_unchecked", "b14_semantic_only"})
                              or m in {"b23_depth_weighted", "b3_geometry_depth_detail"})) | {
                                  "b3_freqfusion_projection_guard", *SPCD_METHODS}
INCIDENCE_METHODS = frozenset({"b23_incidence"})
RING_METHODS = frozenset({"b7_frnet_1x3_ring", "b7_point_voxel_range", "autonomy_lite_ring_id"})
RAW_DEPTH_METHODS = frozenset({"b13_raw_depth_3x3"})
PTV3_CONFIG_METHODS = frozenset({"b6_window_256", "b6_window_512", "b6_morton_fixed", "b6_hilbert_fixed"})
HISTORY_METHODS = frozenset({"b21_pair_lidar", "b21_pair_lidar_decay", "b22_pair_static_gate"})
PAST_IMAGE_METHODS = frozenset(m for m in PHASE4_METHODS if "previous_image" in m)
TEMPORAL_METHODS = HISTORY_METHODS | PAST_IMAGE_METHODS

DINO_TRAINABLE_METHODS = frozenset({"b4_backbone_lora", "b4_full_finetune", "b4_backbone_adapter", "b2_spectral_qkv"})
BACKBONE_METHODS = frozenset(m for m in PHASE4_METHODS if m.startswith("b8_cross_")) | set(REGION_BACKBONES)
POINT_ONLY_METHODS = frozenset({"b9_lidar_only", "b9_fresh_lidar", *LIDAR_DISTILL_METHODS, *POINT_PROBE_METHODS,
                                 *AUTONOMOUS_POINT, *PURE_DETAIL_METHODS})
NAMED_ROUTE_METHODS = PAST_IMAGE_METHODS | {"b18_isolated_control", "b19_unshared", "het_b19_shared_decoder"}
FRESH_POINT_METHODS = frozenset({"b9_fresh_lidar", *POINT_PROBE_METHODS, *AUTONOMOUS_FUSED, *AUTONOMOUS_POINT,
                                 *PURE_DETAIL_METHODS}) | BACKBONE_METHODS
SMALL_UPSAMPLER_CONTROL = "b1_dinov2s_grid_2x"
SMALL_UPSAMPLER_SOURCES = {f"b1_{name}_s14_official": name for name in ("uplift", "jafar", "loftup")}
SMALL_UPSAMPLING_METHODS = frozenset({SMALL_UPSAMPLER_CONTROL, *SMALL_UPSAMPLER_SOURCES, DIVEUP_METHODS[0]})
EXTERNAL_METHODS = {
    "b1_anchorup_l14_official": ("anchorup_repo", "anchorup_commit", "anchorup_weight"),
    "b3_freqfusion_projection_guard": ("freqfusion_repo", "freqfusion_commit"),
    "autonomy_dinov2_g": ("dinov2_repo", "dinov2_commit", "dinov2_vitg14_reg_weight"),
    "autonomy_dinov3_l": ("dinov3_repo", "dinov3_commit", "dinov3_vitl16_weight"),
    "autonomy_naf": ("naf_repo", "naf_commit", "naf_weight"),
    **dict.fromkeys(AUTONOMOUS_LITE, ("litept_repo", "litept_commit")),
    **dict.fromkeys(("autonomy_c_transfer", "autonomy_c_frozen", *AUTONOMOUS_PMM), ("autonomy_c0_pt_run",)),
    **{method: ("pointcept_ptv3_repo", "pointcept_ptv3_commit") +
       ((f"{preset}_weight",) if pretrained else ())
       for method, (preset, pretrained) in POINT_PROBE_METHODS.items()},
    SMALL_UPSAMPLER_CONTROL: ("dinov2_s14_weight",),
    **{method: ("dinov2_s14_weight", f"{name}_repo", f"{name}_commit", f"{name}_s14_weight")
       for method, name in SMALL_UPSAMPLER_SOURCES.items()},
    "b1_diveup_s14_official": ("dinov2_s14_weight", "diveup_repo", "diveup_commit", "diveup_weight"),
    "b1_diveup_l14_official": ("diveup_repo", "diveup_commit", "diveup_weight"),
    "b1_anyup_official": ("anyup_repo", "anyup_commit", "anyup_paper_weight"),
    "b3_official_freqfusion": ("freqfusion_repo", "freqfusion_commit"),
    "b4_official_rein": ("rein_repo", "rein_commit"),
    "b5_dinov3_vitl16": ("dinov3_repo", "dinov3_commit", "dinov3_vitl16_weight"),
    "b8_cross_ptv3_dinov3": ("dinov3_repo", "dinov3_commit", "dinov3_vitl16_weight"),
    "b8_cross_litept_dinov2": ("litept_repo", "litept_commit"),
    "b27_cross_litept_dinov2": ("litept_repo", "litept_commit"),
    "b8_cross_litept_dinov3": ("litept_repo", "litept_commit", "dinov3_repo", "dinov3_commit", "dinov3_vitl16_weight"),
}

DIRECT_CONTROLS = {
    "b25_route_fixed": "b25_route_dense",
    "b25_route_support": "b25_route_fixed",
    "b1_anchorup_l14_official": "b1_grid_2x_linear",
    "b3_freqfusion_projection_guard": "b3_official_freqfusion",
    "autonomy_c_pmm": "autonomy_c_pmm_zero",
    "autonomy_c_prop_fixed": "autonomy_c_prop_off",
    "autonomy_c_prop_reliable": "autonomy_c_prop_fixed",
    "autonomy_region_point": "autonomy_region_semantic",
    "autonomy_region_mean": "autonomy_region_point",
    "autonomy_region_affinity": "autonomy_region_mean",
    "autonomy_region_affinity_aux": "autonomy_region_affinity",
    **dict.fromkeys(PURE_DETAIL_METHODS, "b9_fresh_lidar"),
    "ptv3_redesign_lss": "ptv3_redesign_pointwise",
    "redesign_blur_exposed": "redesign_blur_clean",
    "redesign_blur_consistency": "redesign_blur_exposed",
    "redesign_patch_votes": "redesign_point_votes",
    "valid_isolated": "valid_both",
    "autonomy_redesign_residual_isolated": "autonomy_redesign_residual_joint",
    "b27_cross_ptv3_dinov2": "b8_cross_ptv3_dinov2",
    "b27_cross_litept_dinov2": "b8_cross_litept_dinov2",
    "p_offset": "p_center",
    "p_offset_metric": "p_offset",
    "p_offset_metric_local": "p_offset_metric",
    "p_offset_token_template": "p_offset",
    "p_offset_cov_constant": "p_offset_metric",
    "p_offset_cov_geometry": "p_offset_metric",
    "p_detail_uniform": "p_center",
    "p_detail_geometry": "p_center",
    "p_gate_appearance": "p_asym_independent",
    "p_gate_factored": "p_asym_independent",
    "p_context_fixed": "p_center",
    "p_context_adaptive": "p_center",
    "p_state_uniform": "p_center",
    "p_state_reason": "p_center",
    "p_state_pool": "p_center",
    "p_asym_independent": "p_asym",
    "p_calib_aux": "p_center",
    "p_calib_se3": "p_calib_aux",
    "p_calib_oracle": "p_calib_se3",
    "b6_ssm_morton": "b6_ssm_memoryless",
    "b6_ssm_hilbert": "b6_ssm_morton",
    **{f"b8_{name}_pretrained": f"b8_{name}_random" for name in POINT_PROBE_PRESETS},
    **dict.fromkeys(SMALL_UPSAMPLER_SOURCES, SMALL_UPSAMPLER_CONTROL),
    "b9_encoder_residual": "b9_decoder_residual_matched",
    "b16_sam_joint": "b16_mm_joint",
    "b16_msam": "b16_sam_joint",
    "b1_anyup_official": "b1_grid_2x_linear",
    "b1_local_hires_dino": "b1_local_hires_control",
    "b1_diveup_s14_official": SMALL_UPSAMPLER_CONTROL,
    "b1_diveup_l14_official": "b1_grid_2x_linear",
    "b3_geometry_depth_detail": "b3_uniform_detail",
    "b3_official_freqfusion": "b3_freqfusion_pair_control",
    "b5_dinov3_vitl16": "b5_dinov2_matched_size",
    "b4_backbone_adapter": "b4_adapter",
    "b4_official_rein": "b4_backbone_adapter",
    "b6_exact_knn": "b6_knn_prop",
    "b6_multiscale_knn": "b6_exact_knn",
    "b6_hilbert_fixed": "b6_morton_fixed",
    "b7_normals_curvature": "b7_local_geom",
    "b7_fourier_xyz": "b7_local_geom",
    "b7_point_voxel_range": "b7_frnet_1x3_ring",
    **{name: "b12_center" for name in PHASE4_METHODS if name.startswith("b12_") and name != "b12_center"},
    **{name: "b13_unchecked" for name in PHASE4_METHODS if name.startswith("b13_") and name != "b13_unchecked"},
    "b13_raw_depth_3x3": "b13_min_pool_3x3",
    "b13_adaptive_depth": "b13_min_pool_3x3",
    **{name: "b14_softmax" for name in PHASE4_METHODS if name.startswith("b14_") and name != "b14_softmax"},
    "b15_upfuse_drift": "b15_corrupt_control",
    "b15_dynamic_evidential": "b15_static_evidential_dark",
    "b15_complement": "b15_static_evidential",
    "b15_aleatoric_discount": "b15_static_evidential",
    "b15_epistemic_discount": "b15_static_evidential",
    "b15_point_quality": "b15_intensity_control",
    "b16_projected_grad": "b10_mscr_synergy",
    "b16_mmpareto": "b16_mm_joint",
    "b10_shared_private": "b10_factorized_control",
    "b17_conflict_reconstruct": "b17_bidirectional",
    "b17_bidirectional": "b17_oneway_matched",
    "b17_conflict_suppress": "b17_bidirectional",
    "b17_conflict_reject": "b17_bidirectional",
    "b18_switch_dropout": "b18_isolated_control",
    "b18_mofe": "b18_paired_ce",
    "b18_metabev_mofe": "b18_switch_paired_ce",
    "b18_local_projected_mask": "b18_paired_ce",
    "b18_local_rgb_occlusion": "b18_local_projected_mask",
    "b18_local_rgb_stripes": "b18_local_rgb_occlusion",
    "b19_unshared_slkd": "b19_unshared",
    "b19_fixed_slkd": "b19_unshared_slkd",
    "b19_ema_slkd": "b19_unshared_slkd",
    "b19_selective_ema_slkd": "b19_ema_slkd",
    "b19_feature_kd": "b19_unshared",
    "b19_progressive_independent": "b19_unshared_slkd",
    "b19_gap_align": "b19_feature_kd",
    "b21_pair_lidar_decay": "b21_pair_lidar",
    "b22_pair_static_gate": "b21_pair_lidar_decay",
    "b21_previous_image_persistent": "b18_switch_dropout",
    "b21_previous_image_transient": "b18_switch_dropout",
    "b22_previous_image_static_gate": "b21_previous_image_persistent",
    "b23_topk_attn": "b23_attn",
    "b23_attn": "b23_valid_mean",
    "b23_quality_weighted": "b23_valid_mean",
    "b23_consensus": "b23_valid_mean",
    "b23_incidence": "b23_valid_mean",
    "b23_center_weighted": "b23_valid_mean",
    "b23_depth_weighted": "b23_valid_mean",
    "b24_within_class_hard": "b24_within_class_uniform",
}
