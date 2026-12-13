# 实验代码怎么用

[四分支设计（待审）](../docs/FOUR_BRANCH_RESEARCH.md) · [历史结果与局限](../docs/EXPERIMENTS.md) · [当前服务器记录](../docs/STATUS.md)

## 真实数据入口

| 研究问题 | 本分支入口 | 能确认的范围 |
|---|---|---|
| 无效视觉行是否影响注入 | [F0](invalid_visual_feature_isolation/) 的 `train.py`、`evaluate.py` | 接入外部 DITR、nuScenes 和历史 F0 权重。重构版未在 H800 验证 |
| 逐点与局部中心化残差 | [P1](point/local_structure_residual/) 的 `train.py`、`evaluate.py` | 接入外部点骨干、nuScenes 和历史 P1 权重。重构版未在 H800 验证 |

旧服务器回执来自对应批次的执行代码。用 [234 项评测](../records/analyses/four_branch_evidence_20261212.csv) 中的“执行快照或官方版本”和“回执”定位，再查 [12 月 13 日上传的 73 项](../records/analyses/redesign_20261213_evaluations.csv)和[实跑复盘](../docs/RESEARCH_PLAN.md#evidence-1213)。同名原型不保证数据、损失或权重格式相同。例如旧版[区域融合](fusion/regional_visual_fusion/)的 `point` 使用图像语义与局部细节，当前原型改用了点特征作为上下文。

## 研究方向和现有原型

下面列出的原型只适合阅读算法和本地调试。含 `--backend mock` 的命令、`smoke_*.py` 和 [简化运行时](_runtime.py) 使用合成数据。即使某些原型列出了 `upstream` 选项，也不代表已接入真实数据批次。原型输出的 loss 和 mIoU 不进入研究结果。

| 方向 | 可以参考的代码 |
|---|---|
| 点云 | [几何编码](point/local_geometry_encoding/)、[盲区传播](point/blind_zone_propagation/)、[纯点部署](training/lidar_only_deployment/) |
| 图像 | [模糊增强与一致性](appearance_consistency_under_blur/)、[特征上采样](image/feature_upsampling/)、[退化补偿](robustness/visual_restoration/) |
| 对应 | [点图搜索与视角分配](alignment/projection_correspondence/)、[图像块内解码](decoder/subpatch_decoding/) |
| 融合 | [视觉投票](visual_vote_aggregation/)、[残差头梯度](residual_head_gradient_isolation/)、[区域融合](fusion/regional_visual_fusion/)、[有效池化](decoder/visual_pooling/)、[融合正则](fusion/fusion_regularization/)、[在线残差](fusion/vino_online_residual/) |
| 其他机制 | [质量冲突](robustness/evidence_under_quality_conflict/)、[缺失模态](robustness/missing_modality_decoding/)、[语义槽](decoder/semantic_slots/)、[损失](decoder/loss_objectives/)、[时序记忆](propagation/temporal_memory/)、[可见区传播](propagation/visible_to_blind/) |
| 对照与分析 | [骨干比较](architecture/backbone_comparison/)、[实例尺寸](analysis/instance_size/) |

每个获批方案按研究问题放在对应方向下。同组共用实际的数据和训练入口。只迁移本次会用的机制，先复用作者代码或原批次已经跑通的路径。无需逐个把上述原型重写成训练项目。
