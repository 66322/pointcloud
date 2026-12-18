# 2026-12-18 实验数据驱动调整记录

## 证据入口

- 数据分支：`origin/exp-december-full-observation-20261218`，`43c20ee`。
- 服务器运行代码：`2449f4075367e06851934cefa8dcab0eace1a37b`。
- 计划与执行入口：[`docs/EXPERIMENT_EXECUTION_PLAN_20261218.md`](../../docs/EXPERIMENT_EXECUTION_PLAN_20261218.md)。
- 相关历史总账：[`docs/EXPERIMENTS.md`](../../docs/EXPERIMENTS.md) 与 `records/server_uploads/`。

## 数据对下一步的约束

| 观察 | 计算 | 结论边界 | 调整 |
|---|---:|---|---|
| D0 最佳普通验证 | 82.1094，epoch 42 | 训练期普通验证，不是正式终评 | 保留为同协议基线并补 clean/only_front/none 终评 |
| F0 `masked_max_valid_rows` | 81.6657，epoch 43 | 相对 D0 −0.4438 pp；50 个观察轮次中 11 轮超过 D0；场景 bootstrap 约 [−1.061,+0.362] pp | 不淘汰 F0；原组同时改池化、注入、BN/梯度路径，不能归因 |
| F0 终评 | 日志停在 `Totally 6019 x 1 samples in val set.` | clean/only_front/none 尚无统一正式终评 | 终评完成前不写最终融合结论 |
| `none` 条件 | 仍执行图像编码，点上走 missing 向量 | 只能回答同一权重的图像注入净改错，不能称纯点推理 | 另保留独立纯点基线；记录真实计算路径 |
| RGB 原块 | 原训练被离线 timm 模型名/缓存阻断 | 不是 RGB 方法负结果 | 统一 `vit_large_patch14_reg4_dinov2`，训练前运行 `preflight.py` |
| timesync | `previous_pose`/tracking 链缺失 | 当前结果不可判定 | 暂停，先修数据链 |

## 训练调整

阶段 B 只安排完整周期门禁通过后的 P0′、RGB 原块、D0 和严格 F0 2×2 四个主组：
`original`、`masked_max_all_rows`、`valid_rows`、`masked_max_valid_rows`。历史
`masked_max` 保留用于回溯，不纳入池化×注入主效应。

所有同组直接比较固定数据、初始化、batch、seed、epoch、优化器、调度、增强、选模和评测协议。
第 2/6/10/20 轮只记录过程，不提前淘汰重要候选。每轮保留 loss、真实 LR、更新/AMP 跳步、显存、吞吐、逐类与场景混淆；F0 另保留有效行、污染簇、空洞簇、投影输入和无效残差统计。

## 未解决问题

真实 DITR 上的 `data["image"]` 形状、resize 后 `image_coord` 坐标、图像编码器 patch size、池化/反池化字段契约，以及服务器缓存仍须在零训练门禁中核对。CPU smoke、自检和编译通过不等价于真实 CUDA/AMP/nuScenes 完整训练通过。
