# 12 月 9 日 Phase 4 配对证据

12 月 9 日 11:20:36（北京时间）的原始队列共 695 项，268 完成、2 失败、78 阻塞、347 待执行（125 训、222 评），无运行节点。当时 GPU 0、1 各为 4 MiB、0% 使用。相对 12 月 6 日稳定回执，完成增加 105。这次上传新增 80 份终态任务回执。剩余冻结节点与新授权队列是不同的任务集合。 [12 月 9 日](../server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/progress.json) · [12 月 6 日](../server_uploads/phase4_full_20261130_r01/20261206_073551_472107_UTC/progress.json)

| 配对问题 | 最新数据（mIoU %） | 科研解释 |
| --- | --- | --- |
| L2 Control 的相机退化 | 模糊 80.547、暗化 81.851、稀疏 82.349、暗化加稀疏 81.889。yaw ±3° 为 78.656/78.859 | 该协议下投影偏移与中心模糊的差异大于稀疏改变。区分空间错误和低质量外观，分别测对齐与退化一致性。 [模糊](../server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_blur.json) |
| 召回先验与拒绝机制 | P-Prior 在从后视到前右的五个单路条件中高于 Control 0.97–2.31 pp。`triple_a/b` 低约 2.34/3.08 pp。P-Reject 在模糊和 yaw ±3° 分别低约 3.14 和 3.03/3.48 pp。 | 先验的作用随覆盖变化。在所有可见范围统一采用同强度先验会混淆机制。拒绝不能用当前两轮的共同下降判断训练极限，下一步为稳定预算的适应曲线及有效支持分层。 [P-Prior 左后](../server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_prior_only_back_left.json) · [P-Reject 模糊](../server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_reject_blur.json) |
| ImgDepth 在投影偏移下的额外证据 | yaw ±3° 75.313/75.012，对照 78.656/78.859。 | 两轮的投影误差条件仍有缺口。按深度支持是否存在与边界分层，核对是对应错误、训练欠适应，还是深度校正本身的作用不足。 [ImgDepth](../server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_imgdepth_yaw_p3.json) |
| 残差注入位置 | 0/1/3 路下，编码器 36.931/48.952/60.648，匹配解码器 36.223/48.338/60.409。 | 差距最大在零路，包含点路径训练差异。用独立点头及两臂一致的全点损失区分视觉注入与点骨干差异。 [编码](../server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-FUSION-POS__robust_b9_encoder_residual_cam0.json) · [解码](../server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-FUSION-POS__robust_b9_decoder_residual_matched_cam0.json) |
| 公开 PTv3 复现 | 6019 帧、原生十 TTA 下作者权重 80.31，自训 80.62，+0.31 pp。自训 50 轮用时约 18.46 小时，作者与自训评测约 6.80/6.88 小时。 | 每类差异见评测回执。例如 construction_vehicle +8.23、motorcycle −2.84 pp。属于官方协议参照，不能当成本项目单恒等少轮训练的点分支直接对照。 [总体、逐类与耗时](../experiments/continuous_r01_window/review_metrics_20261206.json) |

质量感知与蒸馏继续沿用已经完成的直接对照读证据。当前回执中的池化 CUDA 诊断用于数值资格，模型收益需要独立配对，Valid Pool 和 Valid Both 的已通过诊断无需重复。缺少匹配的逐类/分层或耗时项目继续标为待补评。 [L2 已有质量、蒸馏和干预分析](phase4_l2_24h_20261204.md) · [当前代码和实验优先级](../../docs/research/redesign_202612/IMPLEMENTATION.md)
