# 科研方案与实际代码映射总索引（`redesign_v2_20261217`）

> **日期**：2026-12-17 · **分支**：`gemini` · **清理基线**：`3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5`  
> **状态边界**：下表全部 10 项方案均已完成深度论证、实际 PyTorch 源码编写、50 轮完整实验配置、机制诊断工具与本地 CPU+CUDA 合成验证；**尚未经多 AI 独立复检，尚未在服务器启动任何真实 nuScenes 训练，严禁将本地验证标记为真实科研精度结论。**

---

## 一、10 项重构科研方案 ↔ 代码 ↔ 配置 ↔ 基线 ↔ 诊断总表

| 方案编号 | 方向 | 设计文档 | 实际模型源码 | 训练 / 评测入口 | 实验配置 | 直接对照 | 消融臂数 | 机制诊断工具 | 当前验证状态 |
|---|---|---|---|---|---|---|---:|---|---|
| **`IMG-FREQ-01`** | 图像分支 | [02_image_frequency_guidance_design.md](02_image_frequency_guidance_design.md) | `full_training/experiments/image/frequency_guidance_positions/{operators,models}.py` | 同目录 `train.py` / `evaluate.py` | `configs/frequency_positions_50ep.json` | `_rgb_base` 原块语义 + `ctrl_equal_capacity_nofreq`（对齐 12/18/24 层槽） | 6 臂（Ctrl + 位置 A/B/C/D/E） | `diagnostics.py`（2D FFT 径向谱、DINO 漂移、同块混类分离、边缘/噪声比、参数组梯度审计） | 本地 CPU+CUDA 合成验证通过；真实 DINOv2+nuScenes 待上机 |
| **`IMG-FREQ-02`** | 图像×3D | 同上 §4.2 | `full_training/experiments/image/frequency_guidance_positions/{operators,ditr_hook}.py` | 挂接 `_ditr_base`（`install_ditr_frequency_guidance`） | `configs/ditr_depth_barrier_freq_50ep.json` | D0（完整 4 级 DITR）+ `content_alpf` + `shuffled_depth_alpf` | 4 臂（content / depth_barrier / shuffled / 2× wavelet+barrier） | `ContentAdaptiveFreqFilter.last_diagnostics`（跨深度 vs 同深度核权重比、偏移 px） | 本地 CPU+CUDA 验证跨深度权重衰减 638×；真实 DITR 待上机 |
| **`IMG-FREQ-03`** | 图像退化 | 同上 §4.3 | `full_training/experiments/image/frequency_guidance_positions/{operators,ditr_hook}.py` | 挂接 `_ditr_base`（`mode="spatial_freq_deblur"`） | `configs/ditr_depth_barrier_freq_50ep.json` | M1 仅模糊增强 + 原 1×1 `TokenResidual` | 1 升级臂（+ 分频一致性损失） | `SpatialFreqTokenResidual.last_stats` + `frequency_band_consistency_loss` | 本地 CPU+CUDA 合成验证通过；真实退化评测待上机 |
| **`PT-GEOM-01`** | 点云编码 | [03_point_local_geometry_and_backbone_design.md](03_point_local_geometry_and_backbone_design.md) | `full_training/experiments/point/geom_modulated_backbone/{geometry_ops,blocks}.py` | `train.py --arch ptv3_geom` | `configs/pt_geom_50ep.json` | `P0′`（同实现 PTv3 50ep）& 现有 `E`（离散 SubMConv） | 3 臂（`shallow_geomod` / `deep_rope` / `joint_encoder`） | `GeoModLocalBlock.last_diagnostics`（Linear/Planar/Spherical 分层门幅值）+ `PointROPERegionAttention` | 本地 CPU+CUDA 验证（线性/平面/球形精准分离、RoPE 范数守恒）；真实 spconv+PTv3 待上机 |
| **`PT-GEOM-02`** | 点云解码 | 同上 §2.2 | `full_training/experiments/point/geom_modulated_backbone/{geometry_ops,blocks}.py` | `train.py --arch ptv3_geom --mode bc_unpool` | `configs/pt_geom_50ep.json` | `P0′` & 现有 `U`（`parent_child_decoder`） | 2 臂（`bc_unpool` / `joint_all` + 纯 GPU 多尺度边界损失） | `BoundaryCompetitiveUnpoolHead.last_diagnostics` + `gpu_multiscale_boundary_loss` 混合父格统计 | 本地 CPU+CUDA 验证（单子点严格归零、零 CPU 拷贝）；真实 nuScenes 待上机 |
| **`PT-GEOM-03`** | 独立纯点骨干 | 同上 §2.3 | `full_training/experiments/point/geom_modulated_backbone/standalone_geolitept.py` | `train.py --arch geolitept` | `configs/pt_geom_50ep.json` | PTv3 50ep (`80.62`) & LitePT-S 50ep | 2 臂（`lite_competitive` 9.24M / `symmetric` 11.03M） | `GeoLitePTNet.last_diagnostics`（全网各向异性、区域摘要数、竞争解码、边界损失） | 本地 CPU+CUDA 完整前反向通过；真实 50 轮训练待上机 |
| **`ALIGN-CORR-01`** | 跨模态对应 | [04_cross_modal_correspondence_design.md](04_cross_modal_correspondence_design.md) | `full_training/experiments/alignment/ditr_prefusion_correspondence/correspondence.py` | `train.py --mode ...`（`install_ditr_prefusion_correspondence`） | `configs/prefusion_correspondence_50ep.json` | D0（完整 4 级 DITR 50ep，原始中心查表） | 3 臂（`content_only` / `geom` / `geom_reject`） | `PreFusionRegionalMatcher.last_diagnostics`（中心保留率、均值偏移 px、遮挡 vs 清晰拒配率、熵） | 本地 CPU+CUDA 验证无循环依赖与 4 级保留；真实 DITR+偏航评测待上机 |
| **`ALIGN-CORR-02`** | 多视角聚合 | 同上 §2.3 | 同上 `correspondence.py`（`view_scorer`） | `train.py --mode regional_geom_reject_multiview` | `configs/prefusion_correspondence_50ep.json` | `ALIGN-CORR-01c`（最后有效视角覆盖） | 1 臂（+ 6.52% 重叠区软聚合） | 重叠区点占比、视角权重熵 | 本地 CPU+CUDA 验证通过；真实 6.52% 重叠区评测待上机 |
| **`FUSE-SPATIAL-01`** | 多模态空间融合 | [05_multimodal_fusion_and_robustness_design.md](05_multimodal_fusion_and_robustness_design.md) | `full_training/experiments/fusion/protected_spatial_fusion/{spatial_fusion,ditr_installer}.py` | `train.py --arm ...` | `configs/protected_spatial_fusion_50ep.json` | `D0`、`F` 与同码 `arm_pointwise_mlp`（阶段一先冻结点底座，阶段二联合 + 纯点参照） | 3 臂（`pointwise_mlp` / `spatial_strict_cone` / `spatial_controlled_prop`） | `diagnostics.py`（锥内/锥外净纠错、0-cam 逐位相等校验、盲区传播点数） | 本地 CPU+CUDA 验证 0-cam 严格逐位相等、锥外 0 泄漏、Mix3D 帧隔离；真实 DITR 待上机 |
| **`FUSE-QUAL-02`** | 双侧质量与缺失鲁棒 | 同上 §2.2 | `full_training/experiments/fusion/protected_spatial_fusion/{quality,spatial_fusion,ditr_installer}.py` | `train.py --arm arm_dual_quality_amd --use-amd` | `configs/protected_spatial_fusion_50ep.json` | 同 AMD 曝光下的 `arm_spatial_strict_cone`（拆分曝光增益与双侧门控增益） | 2 臂（AMD 曝光对照 + `DS-QGate`） | `diagnostics.py`（门控分箱校准、清晰/模糊/暗光/高 JS 分层门值、AMD 分布审计） | 本地 CPU+CUDA 验证锐度/亮度/JS 探测与 AMD 5 态；真实退化/偏移评测待上机 |

---

## 二、外部依赖与尚未在本地验证的真实边界（明确登记，不瞒报）

| 依赖 / 验证项 | 当前本地状态 | 服务器执行前需确认事项 |
|---|---|---|
| 真实 nuScenes-lidarseg 数据集与 `Pointcept` / `DITR@f66d1da` 上游仓库 | 本地不可用（未挂载服务器数据盘） | 核对 `configs/paths.local.json` 指向服务器 `data_root`、`hf_cache`（离线 DINOv2-L/14）与 `DITR` 源码 |
| `spconv.pytorch.SubMConv3d` CUDA 编译算子 | 本地采用数学等价 `TorchSubmanifold3x3` 完成 CPU+CUDA 语义验证 | 服务器训练期 `GeoModLocalBlock`、`GeoLitePTNet` 与 `Spatial3DResidualBlock` 切回 `backend="spconv"`，首轮实测延迟与显存 |
| `IMG-FREQ-01` 位置 A/B/C 穿过真实 24 层 DINOv2-L 梯度检查点显存 | 本地仅在 24 层轻量 ViT 桩上验证梯度链路与冻结权值零改动 | 服务器单卡 Batch 12 实测 `--grad-checkpointing` 峰值显存（1 路前视 `CAM_FRONT` = 12 图/批，远小于 6 路 DITR 的 72 图/批） |
| `D0` 50 轮独立复现与 `P0′` 同实现纯点 50 轮参照 | 历史尚未运行完整 50 轮 | 经用户明确授权后再按各自直接基线排程启动 |
| 多 AI 独立复检（`AGENTS.md` §2.1） | **待独立复检** | 本分支（`gemini`）全部提交完成后，应交由未参与编写的另一 AI 复核证据、数学、源码与本地测试 |
