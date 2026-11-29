"""Granular per-experiment registry mapping B1-B25 sub-solutions to code, configs, records, and honest status."""

STATUS_ENUM = (
    "仅设计",
    "独立模块已实现",
    "独立模块单元测试通过",
    "已接入真实模型",
    "独立训练配置已完成",
    "真实数据前向已验证",
    "真实CUDA反向已验证",
    "可以正式训练",
    "训练与评测完成",
    "运行失败",
    "存在明确阻塞条件",
)

EXPERIMENT_REGISTRY = {
    "BASE": {
        "line": "F", "b_id": "B9", "nature": "官方权重复现",
        "module": "pointcloud_lab/run_views.py",
        "config": "configs/experiments/default_assignment.json",
        "record": "records/experiments/view_assignment_fullval_20261101_r02/README.md",
        "status": "训练与评测完成",
    },
    "VIEW-MEAN": {
        "line": "F", "b_id": "B23.1", "nature": "原权重干预对照",
        "module": "pointcloud_lab/interventions.py",
        "config": "configs/experiments/mean_visible_cameras.json",
        "record": "records/experiments/view_assignment_fullval_20261101_r02/README.md",
        "status": "训练与评测完成",
    },
    "EXP-L1": {
        "line": "F/M", "b_id": "B23.1,B18.2", "nature": "兼容十轮训练",
        "module": "pointcloud_lab/campaign.py",
        "config": "configs/training/fusion_with_legacy_10ep.json",
        "record": None,
        "status": "可以正式训练",
    },
    "EXP-L2": {
        "line": "A/Q/M", "b_id": "B12-B14,B15.3,B18", "nature": "14模型混合协议筛查",
        "module": "pointcloud_lab/proposal_model.py",
        "config": "configs/training/proposal_mixed_14.json",
        "record": None,
        "status": "独立训练配置已完成",
    },
    "EXP-D0": {
        "line": "F/F2", "b_id": "B9,B6", "nature": "真实预测分层与正负融合诊断CLI",
        "module": "pointcloud_lab/run_diagnostics.py",
        "config": None,
        "record": None,
        "status": "独立模块单元测试通过",
    },
    "EXP-D4": {
        "line": "T", "b_id": "B21", "nature": "CPU历史视锥新增覆盖统计",
        "module": "pointcloud_lab/view_coverage.py",
        "config": None,
        "record": "records/experiments/coverage_overlap_range_pilot100_20261101/summary.json",
        "status": "独立模块单元测试通过",
    },
    # --- Wired B1-B25 executable methods (integrated into training_models.py + phase4_hooks.py) ---
    "b1_image_upsamplers": {
        "line": "F1", "b_id": "B1.1-B1.3", "nature": "简化机制对照(AnyUp/UPLiFT/JAFAR思想)",
        "module": "pointcloud_lab/phase4_hooks.py",
        "config": "configs/training/b_suite/b1_b4_image_2ep.json",
        "record": None,
        "status": "独立训练配置已完成",
    },
    "b2_image_denoise_proxies": {
        "line": "F1", "b_id": "B2.1-B2.2", "nature": "简化代理(spatial_smooth_proxy/dvt_pe_proxy)",
        "module": "pointcloud_lab/phase4_hooks.py",
        "config": "configs/training/b_suite/b1_b4_image_2ep.json",
        "record": None,
        "status": "独立训练配置已完成",
    },
    "b3_b4_freq_adapters": {
        "line": "F1", "b_id": "B3-B4", "nature": "独立机制实现(FreqFusion/Haar/LoRA/FiT3D拼接/Rein)",
        "module": "pointcloud_lab/phase4_hooks.py",
        "config": "configs/training/b_suite/b1_b4_image_2ep.json",
        "record": None,
        "status": "独立训练配置已完成",
    },
    "b6_b7_point_branch": {
        "line": "F2", "b_id": "B6-B7", "nature": "独立机制实现(kNN/LaCT盲区扩散/FRNet 1x3)",
        "module": "pointcloud_lab/phase4_hooks.py",
        "config": "configs/training/b_suite/b6_b14_point_fusion_2ep.json",
        "record": None,
        "status": "独立训练配置已完成",
    },
    "b9_b14_fusion_corresp": {
        "line": "F/A", "b_id": "B9-B14", "nature": "独立机制实现(Path/MSCR/Depth-Splat/SEA-RAFT)",
        "module": "pointcloud_lab/phase4_hooks.py",
        "config": "configs/training/b_suite/b6_b14_point_fusion_2ep.json",
        "record": None,
        "status": "独立训练配置已完成",
    },
    "b15_b25_qual_miss_temp": {
        "line": "Q/M/T", "b_id": "B15-B25", "nature": "独立机制实现(UP-Fuse/Evidential/MoFe/SLKD/LaCT-4D)",
        "module": "pointcloud_lab/phase4_hooks.py",
        "config": "configs/training/b_suite/b15_b25_quality_missing_2ep.json",
        "record": None,
        "status": "独立训练配置已完成",
    },
    # --- Blocked / External weight or full-retrain backbones ---
    "B5_dinov3_upgrade": {
        "line": "F1", "b_id": "B5.1", "nature": "视觉主干换代(需外部DINOv3权重与重训proj)",
        "module": "pointcloud_lab/image_branch.py",
        "config": None,
        "record": None,
        "status": "存在明确阻塞条件",
    },
    "B8_litept_sonata_concerto_utonia": {
        "line": "F2", "b_id": "B8.1-B8.3", "nature": "非兼容点云主干重训(需外部仓库与从头训练)",
        "module": "pointcloud_lab/point_branch.py",
        "config": None,
        "record": None,
        "status": "存在明确阻塞条件",
    },
    "B20_mma_lts_calibration": {
        "line": "M", "b_id": "B20.1", "nature": "事后无损温度校准(需先完成模型训练并保存val logits)",
        "module": "pointcloud_lab/quality_missing.py",
        "config": None,
        "record": None,
        "status": "独立模块单元测试通过",
    },
}


def validate_registry():
    for exp_id, entry in EXPERIMENT_REGISTRY.items():
        if entry["status"] not in STATUS_ENUM:
            raise ValueError(f"Invalid status for {exp_id}: {entry['status']}")
    return True
