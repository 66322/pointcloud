"""Granular per-experiment registry mapping B1-B25 sub-solutions to code, configs, records, and honest status."""

from .phase4_methods import (BLOCKED_METHODS, EXTERNAL_METHODS, PHASE4_METHODS, POINT_PROBE_METHODS,
                             SMALL_UPSAMPLING_METHODS, DIVEUP_METHODS, PROPAGATION_METHODS, REGION_BACKBONES,
                             UNIMODAL_METHODS, VISUAL_POOL_METHODS)

UNIMODAL_REUSE = {
    "B32": {"visual_mix": "B2", "injection_and_gate": "B9 + gate", "cross_modal_teacher": "B19"},
    "B33": {"masked_max": "B25 valid_pool", "post_projection_mask": "B25 valid_both",
            "fully_blind_bn_isolation": "B18 isolated_control"},
    "B34": {"frequency": "B3", "depth": "B13", "weighted_boundary_ce": "B24"},
    "B35": {"quality_downgrade": "B15", "execution_skip": "B29 / EXP-EFF-1"},
    "B36": {"causal_history": "B21", "motion_reference": "B22", "feature_cache": "B28"},
    "B37": {"visual_mix": "B2 / EXP-UNI-1", "top_k_all_hybrid_superclass": "B31"},
}

STATUS_ENUM = (
    "仅设计",
    "独立模块已实现",
    "独立模块单元测试通过",
    "已接入真实模型",
    "独立训练配置已完成",
    "本地模拟集成测试通过",
    "真实数据前向已验证",
    "真实CUDA反向已验证",
    "可以正式训练",
    "正在训练",
    "训练完成",
    "评测完成",
    "结果分析完成",
    "实验完成且大型产物已清理",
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
    "VIEW-FIRST": {
        "line": "F", "b_id": "B23.1", "nature": "原权重干预对照",
        "module": "pointcloud_lab/interventions.py",
        "config": "configs/experiments/first_visible_camera.json",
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
        "module": "pointcloud_lab/diagnostic_campaign.py",
        "config": "configs/training/phase4_diagnostics.json",
        "record": None,
        "status": "独立训练配置已完成",
    },
    "p_calib_aux": {
        "line": "A", "b_id": "B12", "nature": "等容量训练控制",
        "module": "pointcloud_lab/extrinsic_calibration.py",
        "config": "configs/training/proposal_camera_calibration_2ep.json", "record": None,
        "status": "本地模拟集成测试通过", "real_cuda_verified": False,
        "implementation_detail": "学习相同的逐相机外参与使用相同辅助损失，融合保持输入投影。",
    },
    "p_calib_se3": {
        "line": "A", "b_id": "B12", "nature": "已知合成扰动监督的可学习物理外参补偿",
        "module": "pointcloud_lab/extrinsic_calibration.py",
        "config": "configs/training/proposal_camera_calibration_2ep.json", "record": None,
        "status": "本地模拟集成测试通过", "real_cuda_verified": False,
        "implementation_detail": "每台相机用十三个几何候选汇聚图像与点特征，回归刚体校正并重新生成投影、深度和可见性。",
        "blocked_by": "真实 CUDA/AMP 验证及有真值的车辆实测漂移",
    },
    "p_calib_oracle": {
        "line": "A", "b_id": "B12", "nature": "已知合成逆变换参考",
        "module": "pointcloud_lab/extrinsic_calibration.py",
        "config": "configs/training/proposal_camera_calibration_2ep.json", "record": None,
        "status": "独立模块单元测试通过", "real_cuda_verified": False,
        "implementation_detail": "使用施加扰动的解析逆变换，验证数据、投影和分割的可恢复范围。",
    },
    "EXP-D2": {
        "line": "F3", "b_id": "B11", "nature": "同权重 RGB 干预和原始点配对分层",
        "module": "pointcloud_lab/diagnostic_campaign.py", "config": "configs/training/phase4_diagnostics.json",
        "record": None, "status": "独立训练配置已完成",
    },
    "EXP-D3": {
        "line": "M", "b_id": "B18,B20", "nature": "场景独立的 TTA 温度校准",
        "module": "pointcloud_lab/calibration.py", "config": "configs/training/phase4_diagnostics.json",
        "record": None, "status": "独立训练配置已完成",
    },
    "EXP-D4": {
        "line": "T", "b_id": "B21", "nature": "CPU历史视锥新增覆盖统计",
        "module": "pointcloud_lab/view_coverage.py",
        "config": None,
        "record": "records/experiments/coverage_overlap_range_pilot100_20261101/summary.json",
        "status": "独立模块单元测试通过",
    },
    "EXP-B-TIME-ONLINE": {
        "line": "T", "b_id": "B21,B22", "nature": "完整 TTA 后的分数级时间记忆及无记忆对照",
        "module": "pointcloud_lab/ordered_memory.py", "config": "configs/training/phase4_ordered_memory.json",
        "record": None, "status": "独立模块单元测试通过", "real_cuda_verified": False,
    },
    "EXP-B-MOTION-EMA": {
        "line": "T", "b_id": "B22", "nature": "预测三维轨迹刚体补偿与离开区域拖影诊断",
        "module": "pointcloud_lab/tracked_motion.py", "config": "configs/training/phase4_motion_memory.json",
        "record": None, "status": "独立模块单元测试通过", "real_cuda_verified": False,
        "blocked_by": "nuScenes tracking 格式的相同场景因果 LiDAR 跟踪 JSON",
    },
    "EXP-B-INSTANCE-SIZE": {
        "line": "F3", "b_id": "B24", "nature": "真实三维标注尺寸、实例数和语义分层",
        "module": "pointcloud_lab/instance_audit.py", "config": "configs/training/phase4_b1_b25_suite.json",
        "record": None, "status": "独立模块单元测试通过", "real_cuda_verified": False,
    },
    "EXP-B-OVERLAP": {
        "line": "F3", "b_id": "B23", "nature": "同原始点缓存的单视角和重叠视角增益",
        "module": "pointcloud_lab/run_diagnostics.py", "config": "configs/training/phase4_b1_b25_suite.json",
        "record": None, "status": "独立模块已实现", "blocked_by": "first_predictions, mean_predictions",
    },
    "B20_mma_lts_calibration": {
        "line": "M", "b_id": "B20.1", "nature": "熵难度代理的全局、局部和缺失感知温度缩放",
        "module": "pointcloud_lab/calibration.py",
        "config": None,
        "record": None,
        "status": "独立模块单元测试通过",
    },
}


# Review of all 43 unique IDs in 943dc4e. The historical handoff counted 41.
PHASE4_ORIGINAL_REVIEW = {
    "b1_bilinear": "原先先放大特征再取整。改为按投影像素直接连续采样。",
    "b1_anyup_linear": "RGB 引导和稠密残差代理，保留独立对照。外部官方权重未接。",
    "b1_uplift_fast": "原 scale=2 时和 RGB 细化等价。新增粗尺度细化后再细尺度预测。",
    "b1_jafar_rope": "二维余弦调制代理，保留独立对照。",
    "b1_rgb_refine": "RGB 引导单级高分辨率 token 残差，改用低维瓶颈。",
    "b1_hard_hires": "门控密集插值，尚未按困难区域重新提取原图高分辨率。",
    "b2_high_norm_suppress": "相机内高范数截断。正式实验需要高范数类别和误差分层。",
    "b2_dvt_pe_proxy": "1×1 残差代理，位置编码分解尚待实现。",
    "b2_spatial_smooth_proxy": "深度可分卷积代理，SINDER 主干谱优化尚待接入。",
    "b3_alpf": "只保留低通输出，移除未使用的增益参数。",
    "b3_ahpf": "原式与高低频融合等价。修改为高频单带输入。",
    "b3_freq_fusion": "联合低高频，两个可训练增益。保留为频带融合代理。",
    "b3_haar_wavelet": "Haar 低频与细节近似重合成，移除闲置低通卷积。",
    "b3_quality_gated_ahpf": "高频受学习门控。与 B15 成对漂移监督分开解释。",
    "b4_adapter": "DINO 输出瓶颈 Adapter。",
    "b4_lora": "DINO 输出低秩残差。主干 QKV 实验为 b4_backbone_lora。",
    "b4_fit3d_concat": "输出分支拼接，尚无 FiT3D 三维预训练目标。",
    "b4_rein_token": "逐 token MLP，尚无 Rein 令牌交互。",
    "b6_knn_prop": "实际可见掩码和原帧偏移。上限采样键集中的单近邻。",
    "b6_geom_prop": "同帧近邻并按距离衰减，真实尺度效应待核验。",
    "b6_lact_fast_weight": "同帧可见点更新快速线性状态的代理。",
    "b7_local_geom": "真实原帧内体素密度、离中心程度及范围，尚未计算法线。",
    "b7_frnet_1x3_ring": "使用原始环号和采集索引，切断跨环和角间隙邻接。",
    "b9_path_consistency": "真实纯点云分支和辅助头，加监督及跨路径 KL。",
    "b10_mscr_synergy": "三种独立预测，图像头只在可投影 LiDAR 标签上监督。",
    "b12_anchors_horiz": "直接安装实际采样，5 个水平候选。",
    "b12_anchors_iso": "直接安装实际采样，中心加 4 个斜向候选。",
    "b12_anchors_ring9": "9 个候选全部进入真实连续采样。",
    "b13_depth_splat": "真实光轴深度，近物按 1/d 扩散，遮挡样本拒配。",
    "b13_min_pool_3x3": "真实光轴深度，3×3 最小池化，与扩散为独立机制。",
    "b14_searaft_reject": "深度残差和扫描语义共同建模，双 Laplace 降权实际影响注入。",
    "b15_upfuse_drift": "同一输入的干净/暗化 DINO 特征成对监督漂移。",
    "b15_static_evidential": "独立点云和视觉证据进入静态折扣与类别合成。",
    "b15_dynamic_evidential": "真实视觉漂移控制点级动态折扣，联合训练。",
    "b18_metabev_mofe": "全、部分缺失和纯点云真实前向，切换与单调损失有独立配置。",
    "b19_unshared_slkd": "共享编码器、独立完整/缺失解码器及分类头，在线全模态教师。",
    "b21_ema_memory": "历史状态依赖原型保留。随机样本和 TTA 缺少有序写入协议。",
    "b21_lact_4d_memory": "历史状态依赖原型保留。缺逐场景读写、断点状态和时序 TTA 核验。",
    "b23_topk_attn": "在真实逐点相机候选上选择两路，受可见性与相机开关约束。",
    "b24_focal": "Focal 辅助项从真实分类头取训练态 logits，保留原标准损失。",
    "b24_small_boost": "小目标类别加权辅助项，真实实例尺寸加权尚待实现。",
    "b25_missing_token": "只用有效点更新视觉归一化，缺失标记不读取无效图像。",
    "b25_seq_ib": "四级注入均用独立点云与视觉表征及真实支持；无支持时直接回退。",
}

B_RESEARCH = {
    1: ("F1", "Q2"), 2: ("F1", "Q2"), 3: ("F1/Q", "Q2/Q5"), 4: ("F1", "Q2/Q9"),
    5: ("F1", "Q2"), 6: ("F2", "Q1"), 7: ("F2", "Q1/Q7"), 8: ("F2/F1", "Q7"),
    9: ("F3", "Q6"), 10: ("F3/Q", "Q5/Q6"), 11: ("F3/Q", "Q6/Q9"),
    12: ("A", "Q4"), 13: ("A", "Q4"), 14: ("A", "Q4"), 15: ("Q", "Q5"),
    16: ("Q", "Q5"), 17: ("Q", "Q10"), 18: ("M", "Q3"), 19: ("M", "Q3"),
    20: ("M", "Q3"), 21: ("T", "Q8"), 22: ("T", "Q8"), 23: ("F3", "Q9"),
    24: ("F3", "Q2/Q9"), 25: ("M/F3", "Q3/Q6"),
}

B_IMPLEMENTATION = {**dict.fromkeys(range(1, 6), "image_branch"), 6: "point_branch", 7: "point_branch",
                    8: "phase4_multimodal", 9: "phase4_multimodal", 10: "phase4_multimodal",
                    12: "phase4_sampling", 13: "phase4_sampling", 14: "phase4_sampling",
                    **dict.fromkeys(range(15, 20), "phase4_multimodal"), 21: "phase4_data",
                    22: "phase4_data", 23: "phase4_sampling", 24: "extensions_b23_b25", 25: "validity"}

CONTINUATION_DETAIL = {
    "b1_anyup_official": "原论文 AnyUp 官方源码和原版权重，冻结后对 DITR ViT-L 特征 2× 重采样。",
    "b1_grid_2x_linear": "相同几何尺寸和最近点赋值的 2× 双线性特征格对照。",
    "b1_local_hires_control": "756×1344 输入下采样后只重采样粗分辨率特征。",
    "b1_local_hires_dino": "真实高输入裁剪，同 DINO 主干重新编码相机内部点投影区域。",
    "b1_dinov2s_grid_2x": "同一冻结 DINOv2-S/14、224×224 相机输入和训练投影的双线性 2× 直接对照。",
    "b1_uplift_s14_official": "作者 DINOv2-S/14 检查点和原生单级 2× UPLiFT，冻结后接入 DITR。",
    "b1_jafar_s14_official": "作者 DINOv2-S/14 检查点，使用全图 RGB 引导在 32×32 输出原生 JAFAR。",
    "b1_loftup_s14_official": "作者 DINOv2-S/14 检查点及 ChannelNorm，RGB 引导先缩到 32×32。",
    "b6_ssm_memoryless": "同参数对角状态空间投影只使用零时滞核，各点独立。",
    "b6_ssm_morton": "按 Morton 序列做每帧双向对角状态空间残差，核截断至 128 点。",
    "b6_ssm_hilbert": "保持同参数对角状态空间残差，改用 Hilbert 序列。",
    "b9_encoder_residual": "在 PTv3 首层编码前对可见点注入视觉残差，同时更新稀疏张量。",
    "b9_decoder_residual_matched": "在末层解码后应用相同参数和点支持的视觉残差，匹配编码器位置对照。",
    "b16_sam_joint": "匹配 B16 结构和联合损失的两次前向 SAM，原参数位置只执行一次优化器更新。",
    "b16_msam": "DITR 任务适配。按可见点的两模态类别概率分解，优势模态损失在扰动参数处求梯度，另一路和辅助损失在原参数处求梯度。",
    "b2_spectral_qkv": "在实际 ViT QKV 权重中沿主奇异分量学习衰减，使用任务监督。",
    "b2_position_field": "通过 Patch 对齐的平移成对图像学习零均值共享位置场。",
    "b3_uniform_detail": "同一高频增强核对所有 Patch 均匀作用。",
    "b3_geometry_depth_detail": "真实投影点的相邻 Patch 光轴深度跳变调节高频增益。",
    "b3_official_freqfusion": "官方 FreqFusion 的动态低通、高通及相似性重采样，适配 RGB/DINO 双尺度。",
    "b4_official_rein": "作者的 LoRAReins 特征模块接在每个 DINO block 后，保留首部及 register tokens。",
    "b4_backbone_adapter": "冻结视觉主干，ViT 各块输出增加零初始化瓶颈残差。",
    "b6_exact_knn": "相同门控使用完整可见点树的严格 Euclidean 1NN。",
    "b6_multiscale_knn": "严格 4/16 双尺度逆距离传播，记录局部半径，仅更新不可见点。",
    "b6_window_256": "用原生 PTv3 配置把编码和解码窗口等比设置为 256。",
    "b6_window_512": "用原生 PTv3 配置把编码和解码窗口设置为 512。",
    "b6_morton_fixed": "固定 Morton Z 码序列化和窗口，关闭随机次序。",
    "b6_hilbert_fixed": "按相同窗口固定 Hilbert 序列化，关闭随机次序。",
    "b7_normals_curvature": "严格 16 邻域 PCA 法线、曲率与平面性，退化面法线抑制。",
    "b7_fourier_xyz": "现有 xCPE 上加四个频率的三维 Fourier 坐标残差。",
    "b7_point_voxel_range": "按原生环号和环绕方位角汇聚，并与稀疏体素特征联合更新原点。",
    "b10_factorized_control": "共享及私有分路结构与单模态监督对照。",
    "b10_shared_private": "对齐共享项并惩罚共享与私有冗余，参与真实分割前向。",
    "b12_coarse_to_fine": "9 个粗候选的软后验中心决定第二次 9 候选连续采样位置。",
    "b13_raw_depth_3x3": "在 2D 增强后、任何体素化前用完整原始点建 3×3 光轴深度缓冲。",
    "b14_geometry_only": "仅用光轴深度一致性构造候选权重及可靠性。",
    "b14_semantic_only": "仅用点云与图像分类概率相似度选择候选，类别头有投影点监督。",
    "b15_point_quality": "依据点密度、距离和反射强度，对四级实际输入缩放强度回归并折扣点证据。",
    "b15_aleatoric_discount": "按 Dirichlet 分类期望条件熵折扣视觉证据。",
    "b15_epistemic_discount": "按 Dirichlet 预测熵与期望条件熵之差折扣视觉证据。",
    "b16_mmpareto": "按论文双损失 Pareto 公式更新点编码器和视觉 Adapter，等结构联合控制。",
    "b17_oneway_matched": "与双向相同模块和参数量，视觉图更新输入来自图像而非点特征。",
    "b17_conflict_suppress": "以两路类别证据的连续相似度衰减视觉残差。",
    "b17_conflict_reject": "两路 top-1 类别冲突时拒绝视觉残差。",
    "b18_local_projected_mask": "遮挡几何只阻断投影点对应，RGB 保持原样。",
    "b18_local_rgb_occlusion": "训练随机方形 RGB 遮挡及同位置投影屏蔽。",
    "b18_local_rgb_stripes": "训练随机竖向条带 RGB 遮挡及同位置投影屏蔽。",
    "b19_progressive_independent": "前 1/3 训练进度独立监督，后段增加标准化 logit 蒸馏。",
    "b19_gap_align": "在共享可投影样本内按类对齐特征均值与标准差。",
    "b24_within_class_uniform": "保留原类别频率权重，每类均匀采样四分之一点训练辅助 CE。",
    "b24_within_class_hard": "相同类内样本数量和类别权重，选择困难点训练辅助 CE。",
}


for method in PHASE4_METHODS:
    b_id = int(method.split("_", 1)[0][1:])
    line, question = B_RESEARCH[b_id]
    config = ("b1_b4_image_2ep" if b_id <= 4 else "b5_visual_backbone_2ep" if b_id == 5 else
              "b8_cross_backbones_50ep" if b_id == 8 else "b6_b14_point_fusion_2ep" if b_id <= 14
              else "b15_b25_quality_missing_2ep")
    if method in SMALL_UPSAMPLING_METHODS:
        config = "b1_s14_upsamplers_2ep"
    if method in {"b9_encoder_residual", "b9_decoder_residual_matched"}:
        config = "b9_fusion_position_2ep"
    if method in {"b16_sam_joint", "b16_msam"}:
        config = "b16_modality_sam_2ep"
    if method in POINT_PROBE_METHODS:
        config = "b8_point_foundation_probe_10ep"
    if method.startswith("b6_ssm_"):
        config = "b6_serialized_ssm_2ep"
    blocked = BLOCKED_METHODS.get(method)
    external = EXTERNAL_METHODS.get(method)
    if blocked:
        status, evidence = "存在明确阻塞条件", None
    elif external:
        status, evidence = "独立训练配置已完成", "外部资源接口静态核对，实际权重待验证"
        if method in SMALL_UPSAMPLING_METHODS:
            evidence = "公开权重 CPU 模拟通过视觉依赖、投影梯度、参数更新与严格重载，CUDA 待验证"
        elif method == "b1_anyup_official":
            evidence = "官方权重本地 CPU 1024 通道前向及严格重载通过，真实帧和 CUDA 待验证"
        elif method == "b3_official_freqfusion":
            evidence = "官方源码 CPU 前向、反向与严格重载通过，CUDA CARAFE 待验证"
        elif method == "b4_official_rein":
            evidence = "官方特征模块接入 DITR CPU 模拟通过参数更新与严格重载"
        elif "_litept_" in method:
            evidence = "固定 LitePT 源码与 72 通道接口已核对，独立算子及真实 DITR 冒烟待服务器"
    else:
        status, evidence = "本地模拟集成测试通过", "tests/test_batches_7_8_9.py / unified_runner mock"
    if method in POINT_PROBE_METHODS:
        preset, pretrained = POINT_PROBE_METHODS[method]
        description = f"官方 {preset} 同一结构的冻结点编码器，几何输入，{'官方预训练' if pretrained else '固定随机初始化'}，训练同结构探针。"
        evidence = "官方权重或对应随机结构已通过 CPU 探针更新、权重检查和严格重载，真实 CUDA 待回执"
    else:
        description = CONTINUATION_DETAIL.get(method)
    path = None if blocked else f"configs/training/b_suite/{config}.json"
    EXPERIMENT_REGISTRY[method] = {
        "line": line, "question": question, "b_id": f"B{b_id}", "status": status,
        "nature": ("官方源码或权重适配" if external else "项目适配或机制对照"),
        "module": ("pointcloud_lab/serialized_ssm.py" if method.startswith("b6_ssm_")
                   else "pointcloud_lab/point_foundation.py" if method in POINT_PROBE_METHODS
                   else "pointcloud_lab/modality_sam.py" if method in {"b16_sam_joint", "b16_msam"}
                   else "pointcloud_lab/official_upsamplers.py" if method in SMALL_UPSAMPLING_METHODS
                   else f"pointcloud_lab/{B_IMPLEMENTATION[b_id]}.py"),
        "config": path, "record": None, "real_cuda_verified": False, "weight_state": "待训练",
        "evidence": evidence, "review_943dc4e": PHASE4_ORIGINAL_REVIEW.get(method),
        "implementation_detail": description,
        "blocked_by": blocked or (", ".join(external) if external else None),
        "train_command": (f"python -m pointcloud_lab.campaign --plan configs/training/"
                          f"phase4_b1_b25_suite.json --method {method} --preview" if path else None),
    }


for method, group, detail in (
    ("het_b19_shared_decoder", "EXP-HET-P1-B", "保留独立缺失分类头，复用正常解码器和前视监督。"),
    ("het_lidar_distill", "EXP-HET-P1-C", "固定教师只监督有效可见点，学生权重和部署前向只含点云路径。"),
):
    line, question = B_RESEARCH[19]
    EXPERIMENT_REGISTRY[method] = {
        "line": line, "question": question, "b_id": "B19", "status": "本地模拟集成测试通过",
        "nature": "Phase 5 直接对照", "module": "pointcloud_lab/phase4_multimodal.py",
        "config": "configs/training/phase5_heterogeneous_suite.json", "record": None,
        "real_cuda_verified": False, "implementation_detail": detail,
        "train_command": ("python -m pointcloud_lab.campaign --plan configs/training/"
                          f"phase5_heterogeneous_suite.json --group {group} --method {method} --preview"),
    }


for method in (*PROPAGATION_METHODS, *REGION_BACKBONES, *DIVEUP_METHODS):
    if method in DIVEUP_METHODS:
        group = f"EXP-B-UP-{method.split('_')[2].upper()}-DIVEUP"
        track, question, b_id = "F1", "同尺度的官方特征上采样", "B1.5"
        module = "official_upsamplers.py"
    else:
        if method.startswith("b37_"):
            group = "EXP-UNI-6"
        elif method.startswith("b30_k"):
            group = "EXP-P2-BoundaryK"
        elif method.startswith("b31_") and method not in {"b31_global", "b31_online", "b31_online_no_reject"}:
            group = "EXP-P2-ProtoCandidates"
        else:
            group = ("EXP-EFF-5" if method in REGION_BACKBONES else "EXP-P2-BoundaryProp" if method.startswith("b30_")
                     else "EXP-P2-ProtoMatch" if method.startswith("b31_") else "EXP-P2-RegionProp")
        track, question, b_id = "F2", "可见点向固定盲区的特征传播", method.split("_")[0].upper()
        module = "phase4_multimodal.py" if method in REGION_BACKBONES else "propagation.py"
    EXPERIMENT_REGISTRY[method] = {
        "line": track, "question": question, "b_id": b_id, "status": "独立训练配置已完成",
        "nature": "官方权重适配" if method in DIVEUP_METHODS else "项目单机制",
        "module": f"pointcloud_lab/{module}", "config": "configs/training/phase5_heterogeneous_suite.json",
        "real_cuda_verified": False, "record": None,
        "blocked_by": ", ".join(EXTERNAL_METHODS.get(method, ())) or None,
        "train_command": (f"python -m pointcloud_lab.campaign --plan configs/training/phase5_heterogeneous_suite.json"
                          f" --group {group} --method {method} --preview"),
    }


for method in (*UNIMODAL_METHODS, *VISUAL_POOL_METHODS):
    candidate = method.split("_")[0].upper()
    group = {"B32": "EXP-UNI-1", "B33": "EXP-UNI-2", "B34": "EXP-UNI-2", "B35": "EXP-UNI-4"}[candidate]
    module = ("validity.py" if method in VISUAL_POOL_METHODS else
              "visual_restoration.py" if candidate == "B35" else "unimodal.py")
    EXPERIMENT_REGISTRY[method] = {
        "line": {"B32": "F1/F3", "B33": "F2/F3", "B34": "F2/A", "B35": "Q/F1"}[candidate],
        "question": group, "b_id": candidate, "status": "独立训练配置已完成",
        "nature": "项目单机制", "module": f"pointcloud_lab/{module}",
        "config": "configs/training/phase5_heterogeneous_suite.json", "real_cuda_verified": False,
        "record": None, "blocked_by": None,
        "train_command": (f"python -m pointcloud_lab.campaign --plan configs/training/phase5_heterogeneous_suite.json"
                          f" --group {group} --method {method} --preview"),
    }


for group, line, candidate, module, methods in (
    ("STAGE2-IMG-02", "F1/EFF", "B1", "autonomous.py",
     ("autonomy_uniform_query", "autonomy_density_query", "autonomy_range_query")),
    ("STAGE2-PT-02", "F2/HET", "B7,B8", "autonomous.py",
     ("autonomy_lite_xyz", "autonomy_lite_ring_id")),
    ("STAGE2-PT-POOL", "F2/F3", "B33", "validity.py",
     ("b33_geometry_mean", "b33_learned_geometry_mean")),
    ("STAGE2-CORR-01", "A", "B13", "phase4_sampling.py", ("b13_adaptive_depth",)),
    ("STAGE2-VIEW-01", "F3/A/Q", "B23", "phase4_sampling.py",
     ("b23_consensus", "b23_incidence", "b23_center_weighted")),
    ("STAGE2-DIST-01", "F2/M", "B19", "phase4_multimodal.py", ("b19_lidar_linear", "b19_lidar_mlp")),
    ("STAGE2-MISS-01", "M/Q", "B18,B24", "autonomous.py",
     ("autonomy_c_missing_aux", "autonomy_c_missing_balanced")),
):
    for method in methods:
        EXPERIMENT_REGISTRY[method] = {
            "line": line, "b_id": candidate, "status": "独立训练配置已完成", "nature": "项目单机制",
            "module": f"pointcloud_lab/{module}", "config": "configs/training/phase5_heterogeneous_suite.json",
            "record": None, "real_cuda_verified": False,
            "blocked_by": ", ".join(EXTERNAL_METHODS.get(method, ())) or None,
            "train_command": ("python -m pointcloud_lab.campaign --plan configs/training/phase5_heterogeneous_suite.json"
                              f" --group {group} --method {method} --preview"),
        }


def validate_registry():
    for exp_id, entry in EXPERIMENT_REGISTRY.items():
        if entry["status"] not in STATUS_ENUM:
            raise ValueError(f"Invalid status for {exp_id}: {entry['status']}")
    return True
