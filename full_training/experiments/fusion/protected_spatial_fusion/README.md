# `protected_spatial_fusion` — 受保护双路径 3D 空间残差融合与双侧质量门控（`FUSE-SPATIAL-01` & `FUSE-QUAL-02`）

> 详细研究论证与数学推导见：[`docs/research/redesign_v2_20261217/05_multimodal_fusion_and_robustness_design.md`](../../../../docs/research/redesign_v2_20261217/05_multimodal_fusion_and_robustness_design.md)。  
> 状态：**代码与本地 CPU+CUDA 验证已完成；服务器 50 轮正式训练尚未授权启动。**

## 四臂统一对照设计

| 臂名 | 核心机制 | 解决的历史缺口 |
|---|---|---|
| `arm_pointwise_mlp` | 40 cm 原帧安全掩码最大池化 + 5 cm 差异视觉 + 逐点 1×1 等容量控制 | 修复旧 `F` 未按 Mix3D `orig_frame` 拆帧，作为无 3D 传播对照 |
| `arm_spatial_strict_cone`（`F-Spatial-Strict`） | 在 40 cm 与 5 cm 并行视觉残差路径加入真实 3D 稀疏空间残差块，输出严格受 `own_valid` 保护 | 弥合“空间解码鸿沟”，同时保证 0-cam 零视觉快通与锥外逐位不变 |
| `arm_spatial_controlled_prop`（`F-Spatial-Prop`） | 在 40 cm 观测父格的未观测子点上增加独立零初始化盲区传播门 `g_prop` | 同底座直接量化近邻盲区传播的净改对 vs 误传代价 |
| `arm_dual_quality_amd`（`DS-QGate`） | 9 维无泄漏双侧可靠性线索（相机锐度/亮度/对比度 + 独立视觉头跨模态 JS 散度 + LiDAR 距离/密度/熵）+ 精确归一化空间暗光退化与非对称模态丢弃 AMD | 直击 UP-Fuse 不防外参漂移与 LiDAR 稀疏退化双盲点 |

- **完整 `_ditr_base` 接线入口**：`train.py`（支持 `--freeze-point-backbone` + `--init-point-weight`、双头验证与 `fusion_diagnostics.jsonl` 落盘）与 `evaluate.py`（支持 6/3/1/0-cam `--skip-vision` 快通、blur/dark/yaw 评测、锥外零改动硬校验与 `diagnostics.py` 归档）。
