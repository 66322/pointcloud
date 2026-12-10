# EXPERIMENTS — 科研实验索引

> 第二节的 249 项由 `pointcloud_lab/experiment_registry.py` 的 `EXPERIMENT_REGISTRY` 导出（2026-12-10），
> 作为**历史 ID 追溯**保留；第一节已更新为**当前实际目录**（2026-12-11），单个方法的最终名称以实际实现为准。
> 历史 `run_id`/`job_id`/权重路径/归档回执不改名。

## 一、研究线 → 现在的实际位置（2026-12-11 更新为现状，不再是草案）

| B 组 / 研究线 | 实现模块 | 现在的位置 | 状态 |
|---|---|---|---|
| B1–B8 图像分支 | `image_branch.py` | `experiments/image/feature_upsampling/` | B8 上采样七臂**已独立**；去噪/频域/低秩/谱衰减/位置伪影/官方 AnyUp **未接线** |
| B6–B7 点云几何与传播 | `point_branch.py` | `experiments/point/blind_zone_propagation/` + `experiments/point/local_geometry_encoding/` | B6 传播**已独立**；B7 几何编码为**机制库（未接线）** |
| B9–B11 融合结构与正则 | `fusion_correspondence.py`、`phase4_multimodal.py` | `experiments/fusion/fusion_regularization/` + `experiments/fusion/regional_visual_fusion/` | B9 路径一致性与区域融合**已独立**；MSCR 协同损失、注入位置 hook **未接线** |
| B12–B14 跨模态对应 | `phase4_sampling.py` | `experiments/alignment/projection_correspondence/` | B12 搜索七臂**已独立**；B13 遮挡需逐点深度、B14 拒止 **未接线** |
| B15–B17 质量与冲突 | `phase4_multimodal.py` | `experiments/robustness/evidence_under_quality_conflict/` | **机制库（未接线）**，README 逐项列需要的对照条件 |
| B18–B20 缺失模态 | `phase4_multimodal.py` | `experiments/robustness/missing_modality_decoding/` | B19 缺失解码**已独立**；B18 MoFe 损失、B20 校准 **未接线** |
| B21–B22 时序记忆 | `phase4_data.py` | `experiments/propagation/temporal_memory/` | **已独立**（四臂） |
| B23–B25 解码与目标 | `extensions_b23_b25.py`、`validity.py` | `experiments/decoder/loss_objectives/` + `experiments/decoder/visual_pooling/` | B24 八种损失**已独立**；B33 有效池化**已独立** |
| B27/B30/B31/B37 可见→盲区 | `propagation.py` | `experiments/propagation/visible_to_blind/` | **已独立**（五臂） |
| B32–B36 单模态与部署 | `unimodal.py` | `experiments/training/lidar_only_deployment/` | B9 纯点部署**已独立**；B32 层路由/阶段头/自蒸馏、B34 边界对比 **未接线** |
| B35 图像修复 | `visual_restoration.py` | `experiments/robustness/visual_restoration/` | **已独立**（四臂） |
| 12 月分支机制 | `redesign.py`、`local_slots.py`、`subpatch.py`、`vino_fusion.py`、`region_correspondence.py` | `invalid_visual_feature_isolation`、`appearance_consistency_under_blur`、`visual_vote_aggregation`、`local_structure_residual`、`residual_head_gradient_isolation`、`decoder/semantic_slots`、`decoder/subpatch_decoding`、`fusion/vino_online_residual`、`fusion/regional_visual_fusion` | 9 个**已独立** |

研究问题码：F1 图像 / F2 点云 / F3 融合 / A 跨模态对应 / Q 质量与互补（Q1–Q10）/ M 缺失 / T 时序。

> 注：`B_RESEARCH` 与 `B_IMPLEMENTATION` 只登记到 B25，B27/B30–B37 的研究问题码两列为空，**已按真实代码补位置**而非按旧编号猜。
>
> **编号核实**：`b11_` / `b26_` / `b29_` 前缀**零命中** —— 只有设计、没有实现。`b28_` 仅配置文件（空间特征缓存参数，与 `CausalSpatialCache` 同口径，**复用而非独立实现**）。`b36_` 零命中，是**组合行**（causal_history→B21、motion_reference→B22、feature_cache→B28）。
>
> **未接线 ≠ 未实现**：上表标"机制库/未接线"的目录都有真实代码与 README，但没有配置化训练入口，因此**不构成已验证结论**。

## 二、实验总表（249 项）

| 旧 ID | B 组 | 说明 | 状态 | 代码 | 配置 | 记录 |
|---|---|---|---|---|---|---|
| `autonomy_density_query` | B1 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/autonomous.py | configs/training/phase5_heterogeneous_suite.json |  |
| `autonomy_range_query` | B1 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/autonomous.py | configs/training/phase5_heterogeneous_suite.json |  |
| `autonomy_uniform_query` | B1 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/autonomous.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b1_anyup_linear` | B1 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_anyup_official` | B1 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_bilinear` | B1 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_dinov2s_grid_2x` | B1 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/official_upsamplers.py | configs/training/b_suite/b1_s14_upsamplers_2ep.json |  |
| `b1_grid_2x_linear` | B1 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_hard_hires` | B1 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_input_518` | B1 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_jafar_rope` | B1 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_jafar_s14_official` | B1 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/official_upsamplers.py | configs/training/b_suite/b1_s14_upsamplers_2ep.json |  |
| `b1_local_hires_control` | B1 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_local_hires_dino` | B1 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_loftup_s14_official` | B1 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/official_upsamplers.py | configs/training/b_suite/b1_s14_upsamplers_2ep.json |  |
| `b1_rgb_refine` | B1 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_uplift_fast` | B1 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b1_uplift_s14_official` | B1 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/official_upsamplers.py | configs/training/b_suite/b1_s14_upsamplers_2ep.json |  |
| `b1_diveup_l14_official` | B1.5 | 官方权重适配 | 独立训练配置已完成 | pointcloud_lab/official_upsamplers.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b1_diveup_s14_official` | B1.5 | 官方权重适配 | 独立训练配置已完成 | pointcloud_lab/official_upsamplers.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b2_dvt_pe_proxy` | B2 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b2_high_norm_suppress` | B2 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b2_multilayer` | B2 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b2_position_field` | B2 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b2_spatial_smooth_proxy` | B2 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b2_spectral_qkv` | B2 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b3_ahpf` | B3 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b3_alpf` | B3 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b3_freq_fusion` | B3 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b3_freqfusion_pair_control` | B3 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b3_geometry_depth_detail` | B3 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b3_haar_wavelet` | B3 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b3_official_freqfusion` | B3 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b3_quality_gated_ahpf` | B3 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b3_uniform_detail` | B3 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b4_adapter` | B4 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b4_backbone_adapter` | B4 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b4_backbone_lora` | B4 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b4_fit3d_concat` | B4 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b4_full_finetune` | B4 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b4_lora` | B4 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b4_official_rein` | B4 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b4_rein_token` | B4 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b1_b4_image_2ep.json |  |
| `b5_dinov2_matched_size` | B5 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/image_branch.py | configs/training/b_suite/b5_visual_backbone_2ep.json |  |
| `b5_dinov3_vitl16` | B5 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/image_branch.py | configs/training/b_suite/b5_visual_backbone_2ep.json |  |
| `b6_exact_knn` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b6_geom_prop` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b6_hilbert_fixed` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b6_knn_prop` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b6_lact_fast_weight` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b6_morton_fixed` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b6_multiscale_knn` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b6_ssm_hilbert` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/serialized_ssm.py | configs/training/b_suite/b6_serialized_ssm_2ep.json |  |
| `b6_ssm_memoryless` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/serialized_ssm.py | configs/training/b_suite/b6_serialized_ssm_2ep.json |  |
| `b6_ssm_morton` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/serialized_ssm.py | configs/training/b_suite/b6_serialized_ssm_2ep.json |  |
| `b6_window_256` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b6_window_512` | B6 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b7_fourier_xyz` | B7 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b7_frnet_1x3_ring` | B7 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b7_local_geom` | B7 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b7_normals_curvature` | B7 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b7_point_voxel_range` | B7 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/point_branch.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `autonomy_lite_ring_id` | B7,B8 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/autonomous.py | configs/training/phase5_heterogeneous_suite.json |  |
| `autonomy_lite_xyz` | B7,B8 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/autonomous.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b8_concerto_pretrained` | B8 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/point_foundation.py | configs/training/b_suite/b8_point_foundation_probe_10ep.json |  |
| `b8_concerto_random` | B8 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/point_foundation.py | configs/training/b_suite/b8_point_foundation_probe_10ep.json |  |
| `b8_cross_litept_dinov2` | B8 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b8_cross_backbones_50ep.json |  |
| `b8_cross_litept_dinov3` | B8 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b8_cross_backbones_50ep.json |  |
| `b8_cross_ptv3_dinov2` | B8 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b8_cross_backbones_50ep.json |  |
| `b8_cross_ptv3_dinov3` | B8 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b8_cross_backbones_50ep.json |  |
| `b8_sonata_small_pretrained` | B8 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/point_foundation.py | configs/training/b_suite/b8_point_foundation_probe_10ep.json |  |
| `b8_sonata_small_random` | B8 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/point_foundation.py | configs/training/b_suite/b8_point_foundation_probe_10ep.json |  |
| `b8_utonia_tiny_pretrained` | B8 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/point_foundation.py | configs/training/b_suite/b8_point_foundation_probe_10ep.json |  |
| `b8_utonia_tiny_random` | B8 | 官方源码或权重适配 | 独立训练配置已完成 | pointcloud_lab/point_foundation.py | configs/training/b_suite/b8_point_foundation_probe_10ep.json |  |
| `BASE` | B9 | 官方权重复现 | 训练与评测完成 | pointcloud_lab/run_views.py | configs/experiments/default_assignment.json | records/experiments/view_assignment_fullval_20261101_r02/README.md |
| `b9_decoder_residual_matched` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b9_fusion_position_2ep.json |  |
| `b9_drop_dec0` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b9_drop_dec1` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b9_drop_dec2` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b9_drop_dec3` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b9_encoder_residual` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b9_fusion_position_2ep.json |  |
| `b9_fresh_lidar` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b9_lidar_only` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b9_only_dec0` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b9_only_dec1` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b9_only_dec2` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b9_only_dec3` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b9_path_consistency` | B9 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `EXP-D0` | B9,B6 | 真实预测分层与正负融合诊断CLI | 独立训练配置已完成 | pointcloud_lab/diagnostic_campaign.py | configs/training/phase4_diagnostics.json |  |
| `b10_factorized_control` | B10 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b10_mscr_synergy` | B10 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b10_shared_private` | B10 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `EXP-D2` | B11 | 同权重 RGB 干预和原始点配对分层 | 独立训练配置已完成 | pointcloud_lab/diagnostic_campaign.py | configs/training/phase4_diagnostics.json |  |
| `b12_anchors_horiz` | B12 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b12_anchors_iso` | B12 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b12_anchors_ring9` | B12 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b12_anchors_vert` | B12 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b12_center` | B12 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b12_coarse_to_fine` | B12 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b12_dynamic` | B12 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `p_calib_aux` | B12 | 等容量训练控制 | 本地模拟集成测试通过 | pointcloud_lab/extrinsic_calibration.py | configs/training/proposal_camera_calibration_2ep.json |  |
| `p_calib_oracle` | B12 | 已知合成逆变换参考 | 独立模块单元测试通过 | pointcloud_lab/extrinsic_calibration.py | configs/training/proposal_camera_calibration_2ep.json |  |
| `p_calib_se3` | B12 | 已知合成扰动监督的可学习物理外参补偿 | 本地模拟集成测试通过 | pointcloud_lab/extrinsic_calibration.py | configs/training/proposal_camera_calibration_2ep.json |  |
| `EXP-L2` | B12-B14,B15.3,B18 | 14模型混合协议筛查 | 独立训练配置已完成 | pointcloud_lab/proposal_model.py | configs/training/proposal_mixed_14.json |  |
| `b13_adaptive_depth` | B13 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/phase4_sampling.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b13_depth_splat` | B13 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b13_min_pool_3x3` | B13 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b13_raw_depth_3x3` | B13 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b13_single_pixel` | B13 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b13_unchecked` | B13 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b14_geometry_only` | B14 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b14_null` | B14 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b14_searaft_reject` | B14 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b14_semantic_only` | B14 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b14_sigmoid` | B14 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b14_softmax` | B14 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b6_b14_point_fusion_2ep.json |  |
| `b15_aleatoric_discount` | B15 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b15_complement` | B15 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b15_corrupt_control` | B15 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b15_dynamic_evidential` | B15 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b15_epistemic_discount` | B15 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b15_intensity_control` | B15 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b15_point_quality` | B15 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b15_static_evidential` | B15 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b15_static_evidential_dark` | B15 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b15_upfuse_drift` | B15 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b16_mm_joint` | B16 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b16_mmpareto` | B16 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b16_msam` | B16 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/modality_sam.py | configs/training/b_suite/b16_modality_sam_2ep.json |  |
| `b16_projected_grad` | B16 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b16_sam_joint` | B16 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/modality_sam.py | configs/training/b_suite/b16_modality_sam_2ep.json |  |
| `b17_bidirectional` | B17 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b17_conflict_reconstruct` | B17 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b17_conflict_reject` | B17 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b17_conflict_suppress` | B17 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b17_oneway_matched` | B17 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b18_isolated_control` | B18 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b18_local_projected_mask` | B18 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b18_local_rgb_occlusion` | B18 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b18_local_rgb_stripes` | B18 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b18_metabev_mofe` | B18 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b18_mofe` | B18 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b18_paired_ce` | B18 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b18_switch_dropout` | B18 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b18_switch_paired_ce` | B18 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `EXP-D3` | B18,B20 | 场景独立的 TTA 温度校准 | 独立训练配置已完成 | pointcloud_lab/calibration.py | configs/training/phase4_diagnostics.json |  |
| `autonomy_c_missing_aux` | B18,B24 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/autonomous.py | configs/training/phase5_heterogeneous_suite.json |  |
| `autonomy_c_missing_balanced` | B18,B24 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/autonomous.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b19_ema_slkd` | B19 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b19_feature_kd` | B19 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b19_fixed_slkd` | B19 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b19_gap_align` | B19 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b19_lidar_linear` | B19 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/phase4_multimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b19_lidar_mlp` | B19 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/phase4_multimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b19_progressive_independent` | B19 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b19_selective_ema_slkd` | B19 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b19_shared_head_slkd` | B19 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b19_unshared` | B19 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b19_unshared_slkd` | B19 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `het_b19_shared_decoder` | B19 | Phase 5 直接对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `het_lidar_distill` | B19 | Phase 5 直接对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_multimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `B20_mma_lts_calibration` | B20.1 | 熵难度代理的全局、局部和缺失感知温度缩放 | 独立模块单元测试通过 | pointcloud_lab/calibration.py |  |  |
| `EXP-D4` | B21 | CPU历史视锥新增覆盖统计 | 独立模块单元测试通过 | pointcloud_lab/view_coverage.py |  | records/experiments/coverage_overlap_range_pilot100_20261101/summary.json |
| `b21_ema_memory` | B21 | 项目适配或机制对照 | 存在明确阻塞条件 | pointcloud_lab/phase4_data.py |  |  |
| `b21_lact_4d_memory` | B21 | 项目适配或机制对照 | 存在明确阻塞条件 | pointcloud_lab/phase4_data.py |  |  |
| `b21_pair_lidar` | B21 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_data.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b21_pair_lidar_decay` | B21 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_data.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b21_previous_image_persistent` | B21 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_data.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b21_previous_image_transient` | B21 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_data.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `EXP-B-TIME-ONLINE` | B21,B22 | 完整 TTA 后的分数级时间记忆及无记忆对照 | 独立模块单元测试通过 | pointcloud_lab/ordered_memory.py | configs/training/phase4_ordered_memory.json |  |
| `EXP-B-MOTION-EMA` | B22 | 预测三维轨迹刚体补偿与离开区域拖影诊断 | 独立模块单元测试通过 | pointcloud_lab/tracked_motion.py | configs/training/phase4_motion_memory.json |  |
| `b22_pair_static_gate` | B22 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_data.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b22_previous_image_static_gate` | B22 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_data.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `EXP-B-OVERLAP` | B23 | 同原始点缓存的单视角和重叠视角增益 | 独立模块已实现 | pointcloud_lab/run_diagnostics.py | configs/training/phase4_b1_b25_suite.json |  |
| `b23_attn` | B23 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b23_center_weighted` | B23 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/phase4_sampling.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b23_consensus` | B23 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/phase4_sampling.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b23_depth_weighted` | B23 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b23_incidence` | B23 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/phase4_sampling.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b23_quality_weighted` | B23 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b23_topk_attn` | B23 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b23_valid_mean` | B23 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/phase4_sampling.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `VIEW-FIRST` | B23.1 | 原权重干预对照 | 训练与评测完成 | pointcloud_lab/interventions.py | configs/experiments/first_visible_camera.json | records/experiments/view_assignment_fullval_20261101_r02/README.md |
| `VIEW-MEAN` | B23.1 | 原权重干预对照 | 训练与评测完成 | pointcloud_lab/interventions.py | configs/experiments/mean_visible_cameras.json | records/experiments/view_assignment_fullval_20261101_r02/README.md |
| `EXP-L1` | B23.1,B18.2 | 兼容十轮训练 | 可以正式训练 | pointcloud_lab/campaign.py | configs/training/fusion_with_legacy_10ep.json |  |
| `EXP-B-INSTANCE-SIZE` | B24 | 真实三维标注尺寸、实例数和语义分层 | 独立模块单元测试通过 | pointcloud_lab/instance_audit.py | configs/training/phase4_b1_b25_suite.json |  |
| `b24_boundary_ce` | B24 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/extensions_b23_b25.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b24_ce_only` | B24 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/extensions_b23_b25.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b24_class_reweighted` | B24 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/extensions_b23_b25.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b24_focal` | B24 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/extensions_b23_b25.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b24_hard_ce` | B24 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/extensions_b23_b25.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b24_small_boost` | B24 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/extensions_b23_b25.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b24_within_class_hard` | B24 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/extensions_b23_b25.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b24_within_class_uniform` | B24 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/extensions_b23_b25.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b25_missing_token` | B25 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/validity.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b25_seq_ib` | B25 | 项目适配或机制对照 | 本地模拟集成测试通过 | pointcloud_lab/validity.py | configs/training/b_suite/b15_b25_quality_missing_2ep.json |  |
| `b27_cross_litept_dinov2` | B27 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/phase4_multimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b27_cross_ptv3_dinov2` | B27 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/phase4_multimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b27_grid_region` | B27 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_geo_hard` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_geo_soft` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_k8_geo_hard` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_k8_geo_soft` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_k8_radius` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_k8_sem_aux` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_k8_sem_hard_aux` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_k8_sem_soft` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_k8_sem_soft_aux` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_knn1` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_knn16` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_knn4` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_knn8` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_sem_aux_control` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_sem_hard` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_sem_soft` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b30_uncertainty` | B30 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b31_global` | B31 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b31_global_online` | B31 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b31_online` | B31 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b31_online_all` | B31 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b31_online_no_reject` | B31 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b31_online_super` | B31 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b31_online_support1` | B31 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b31_online_top3` | B31 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b32_cond_layer` | B32 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b32_deep_ce` | B32 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b32_fdr` | B32 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b32_scale_layer` | B32 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b32_selective_kd` | B32 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b32_self_kd` | B32 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b32_static_mix` | B32 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b32_visual_equal` | B32 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b32_visual_mid` | B32 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b33_geometry_mean` | B33 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/validity.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b33_learned_geometry_mean` | B33 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/validity.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b33_masked_mean` | B33 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/validity.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b33_mean` | B33 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/validity.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b33_point_bypass` | B33 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b33_subvoxel_bypass` | B33 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b33_support_mean` | B33 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/validity.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b34_boundary_contrast` | B34 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b34_decoder_noise` | B34 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/unimodal.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b35_depth_filter` | B35 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/visual_restoration.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b35_feature_restore` | B35 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/visual_restoration.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b35_rgb_restore` | B35 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/visual_restoration.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b37_distance` | B37 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b37_negative` | B37 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b37_region` | B37 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |
| `b37_reliable_source` | B37 | 项目单机制 | 独立训练配置已完成 | pointcloud_lab/propagation.py | configs/training/phase5_heterogeneous_suite.json |  |

## 三、状态分布
| 状态 | 数量 |
|---|---:|
| 本地模拟集成测试通过 | 147 |
| 独立训练配置已完成 | 89 |
| 独立模块单元测试通过 | 6 |
| 训练与评测完成 | 3 |
| 存在明确阻塞条件 | 2 |
| 可以正式训练 | 1 |
| 独立模块已实现 | 1 |

## 四、已归档结果目录
| 记录目录 | 关联实验数 |
|---|---:|
| `records/experiments/coverage_overlap_range_pilot100_20261101/summary.json` | 1 |
| `records/experiments/view_assignment_fullval_20261101_r02/README.md` | 3 |

## 五、回执侧实际执行（与 registry 的差异）

> 2026-12-10 扫描 `records/server_uploads/**/jobs/*.json`（412 个 job，22 个实验）得到。
> **registry 是设计/配置登记表，不是结果登记表**：249 项中只有 4 项带 `record` 字段，3 项标「训练与评测完成」。
> 实际执行证据在服务器回执里，且其 ID 与 registry 部分不对应 —— 迁移命名时必须同时映射两套 ID。

| 实验（回执 ID） | 完成 | 阻塞 | 失败 | 在 registry |
|---|---:|---:|---:|:--:|
| `EXP-L2` | 102 | 0 | 0 | 是 |
| `EXP-L-RECOVERY` | 32 | 4 | 4 | **否** |
| `EXP-L1` | 31 | 0 | 0 | 是 |
| `EXP-B-POINT` | 26 | 64 | 0 | **否** |
| `EXP-D0` | 22 | 0 | 0 | 是 |
| `EXP-B-IMG` | 18 | 0 | 0 | **否** |
| `STAGE2-PT-01` | 12 | 0 | 0 | **否** |
| `EXP-R02-HET-VISPROP` | 12 | 0 | 0 | **否** |
| `STAGE1-DIAG-05-VISUAL` | 10 | 0 | 0 | **否** |
| `EXP-D3` | 10 | 0 | 0 | 是 |
| `EXP-B-FUSION-POS` | 10 | 0 | 0 | **否** |
| `EXP-D2` | 9 | 0 | 0 | 是 |
| `EXP-R02-B33-PTV3` | 6 | 0 | 0 | **否** |
| `EXP-R02-C33-ANCHORUP` | 6 | 0 | 0 | **否** |
| `EXP-B-TIME-ONLINE` | 5 | 0 | 0 | 是 |
| `PTV3-OFFICIAL-NUSCENES` | 4 | 0 | 0 | **否** |
| `EXP-B-QUALITY` | 4 | 10 | 0 | **否** |
| `EXP-R02-B3-PROJECTION` | 3 | 0 | 0 | **否** |
| `EXP-R02-B34-PTV3` | 2 | 0 | 0 | **否** |
| `EXP-D4` | 2 | 0 | 0 | 是 |
| `STAGE1-DIAG-05` | 1 | 0 | 2 | **否** |
| `EXP-B-INSTANCE-SIZE` | 1 | 0 | 0 | 是 |

合计：回执侧 **22 个实验**，其中 **14 个不在 registry**（`EXP-B-FUSION-POS`、`EXP-B-IMG`、`EXP-B-POINT`、`EXP-B-QUALITY`、`EXP-L-RECOVERY`、`EXP-R02-B3-PROJECTION`、`EXP-R02-B33-PTV3`、`EXP-R02-B34-PTV3`、`EXP-R02-C33-ANCHORUP`、`EXP-R02-HET-VISPROP`、`PTV3-OFFICIAL-NUSCENES`、`STAGE1-DIAG-05`、`STAGE1-DIAG-05-VISUAL`、`STAGE2-PT-01`）。

**待办（阶段六）**：为上述 14 个回执 ID 建立到科研语义名的映射，并把结果回填到本索引第二节。

## 六、回执 ID → 研究线 → 实验目录

> 2026-12-10 从 `records/server_uploads/**/jobs/*.json` 统计，与第五节的计数一致。
> **这张表就是「两套 ID 宇宙」之间的桥**：左边是服务器回执里的历史 ID，右边是重构后的实验目录。
> 迁移期查历史结果：先在本表找到实验所属研究线，再进对应目录的 README。

| 回执 ID | 完成 | 阻塞 | 失败 | 研究线 | 实验目录 |
|---|---:|---:|---:|---|---|
| `EXP-L2` | 102 | 0 | 0 | 多实验混合协议筛查（对齐/融合/传播） | `experiments/alignment/ + fusion/` |
| `EXP-L-RECOVERY` | 32 | 4 | 4 | 续跑与恢复验证 | `experiments/执行层（campaign resume）` |
| `EXP-L1` | 31 | 0 | 0 | 兼容十轮训练（B23.1 + B18.2） | `experiments/robustness/missing_modality_decoding` |
| `EXP-B-POINT` | 26 | 64 | 0 | B6–B7 点云几何与传播 | `experiments/point/blind_zone_propagation` |
| `EXP-D0` | 22 | 0 | 0 | 真实预测分层与正负融合诊断 | `experiments/analysis/instance_size` |
| `EXP-B-IMG` | 18 | 0 | 0 | B1–B5 图像分支 | `experiments/image/feature_upsampling` |
| `STAGE2-PT-01` | 12 | 0 | 0 | 点云骨干对比 | `experiments/architecture/backbone_comparison` |
| `EXP-R02-HET-VISPROP` | 12 | 0 | 0 | 异构视觉传播 | `experiments/propagation/visible_to_blind` |
| `STAGE1-DIAG-05-VISUAL` | 10 | 0 | 0 | 视觉诊断（池化/有效性） | `experiments/decoder/visual_pooling` |
| `EXP-D3` | 10 | 0 | 0 | 场景独立 TTA 温度校准 | `experiments/robustness/missing_modality_decoding` |
| `EXP-B-FUSION-POS` | 10 | 0 | 0 | 融合注入位置 | `experiments/fusion/fusion_regularization` |
| `EXP-D2` | 9 | 0 | 0 | 同权重 RGB 干预配对分层 | `experiments/analysis/instance_size` |
| `EXP-R02-B33-PTV3` | 6 | 0 | 0 | B33 图像特征有效池化 | `experiments/decoder/visual_pooling` |
| `EXP-R02-C33-ANCHORUP` | 6 | 0 | 0 | 上采样锚点对照 | `experiments/image/feature_upsampling` |
| `EXP-B-TIME-ONLINE` | 5 | 0 | 0 | B21 在线时空记忆 | `experiments/propagation/temporal_memory` |
| `PTV3-OFFICIAL-NUSCENES` | 4 | 0 | 0 | PTv3 官方协议复现 | `experiments/reproduction/ptv3` |
| `EXP-B-QUALITY` | 4 | 10 | 0 | B15 质量与证据融合 | `experiments/robustness/missing_modality_decoding` |
| `EXP-R02-B3-PROJECTION` | 3 | 0 | 0 | B3 频域细节与投影 | `experiments/image/feature_upsampling` |
| `EXP-R02-B34-PTV3` | 2 | 0 | 0 | B34 边界对比/解码噪声 | `experiments/decoder/loss_objectives` |
| `EXP-D4` | 2 | 0 | 0 | CPU 历史视锥新增覆盖统计 | `experiments/propagation/visible_to_blind` |
| `STAGE1-DIAG-05` | 1 | 0 | 2 | 视觉诊断（首步/数值） | `experiments/decoder/visual_pooling` |
| `EXP-B-INSTANCE-SIZE` | 1 | 0 | 0 | 实例规模分层评测 | `experiments/analysis/instance_size` |

合计 22 个回执实验，完成 328 / 阻塞 78 / 失败 6 个 job。
