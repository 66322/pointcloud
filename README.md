# 点云与图像语义分割 · 硕士论文研究

项目以 nuScenes-lidarseg 三维逐点分割为主基准。DITR（DINOv2 + PTv3）是主要对照之一，独立纯点网络、自主融合结构、分支改进和跨领域迁移均可发展为论文方法。硕士论文以清楚的问题、可验证的改进和充分的直接对照为目标，SOTA 作为外部参照。总体、逐类、小目标、边界、缺图、跨库或效率上的收益与代价共同决定方向。两台电脑和服务器以 GitHub `main` 同步计划、代码和轻量结果。

| 要做的事 | 从这里开始 |
|---|---|
| AI / 开发者协作规范（接手前必读） | [AGENTS.md](AGENTS.md) · [历史记录模板（已归档）](docs/archive/RECORD_TEMPLATE.md) |
| 查做过什么实验、结果、分析与下一步 | [科研实验索引（249 项 + 回执映射）](docs/EXPERIMENTS.md) · [批次报告目录](records/experiments/README.md) |
| 接手项目，查最新状态 | [当前状态](docs/STATUS.md) · [研究规划](docs/RESEARCH_PLAN.md) · [实验清单](EXPERIMENTS.yaml) |
| 论文复现到什么程度 | [复现总表](docs/REPRODUCTION.md) · [DITR](reproduction/ditr/README.md) · [PTv3](reproduction/ptv3/README.md) |
| 看本轮问题、对照和证据 | [基于 DITR 的实验计划](docs/research/20261126_proposal_experiments.md) · [论文与代码的数据流](docs/BASELINE_AND_DATAFLOW.md) · [异构传感器调研](docs/research/sensor_heterogeneity_202611/README.md) · [Phase 5 实验协议](docs/research/sensor_heterogeneity_202611/PHASE5.md) · [2025–2026 自主基线专项](docs/research/autonomous_baseline_202612/README.md) |
| 运行或预览 | [双卡运行手册](docs/PROPOSAL_RUNBOOK.md) · [正常六路默认配置](configs/training/proposal_20261126.json) |
| 独立分析训练及评测吞吐 | [DITR 性能诊断执行手册](docs/DITR_PERFORMANCE_RUNBOOK.md) |
| 第一波结束后评估更大 Batch Size | [Batch Size 专项](docs/BATCH_STUDY_RUNBOOK.md) |
| 找旧实验、失败和逐类结果 | [路线索引](docs/EXPERIMENTS.md) · [11 月 8 日五组十轮](docs/archive/RESOURCE_EXPERIMENT_RUNBOOK.md) · [实验回执目录](records/experiments/README.md) |
| 服务器直接上传结果 | [服务器实验结果收件箱](records/server_uploads/README.md) |
| 换电脑、同步回执 | [GitHub 同步约定](docs/archive/GITHUB_SYNC.md) |

## 当前安排

第一波继续按冻结的 Batch 6 和单种子 20261101 运行，正式验证使用完整 6,019 帧。最新仓库回执与逐项分析见下方批次报告。下一批先准备有效池化首步和独立纯点对照，Batch Size 专项等第一波自然结束。融合位置、图像特征、时序、蒸馏与跨库候选按匹配证据调整顺序。 [阶段结果](records/experiments/phase4_full_20261130_r01/README.md) · [正确性审查](records/analyses/phase4_code_review_20261130.md#2026-12-03-源码复核与修复)

| 已有观察 | 可比较的数值 |
|---|---:|
| 同一原权重，原赋值 → 有效视角均值 | 82.48% → 82.64% |
| 两轮微调，正常六路，control → mean | 82.20% → 82.47% |
| 两轮微调，固定三路，control → camera_dropout | 60.79% → 73.13% |
| 上一行同一对模型，正常六路 | 82.20% → 82.04% |

Phase 4 首批十轮回执中，正常六路 control 为 82.58%，mean 为 82.70%，两种已评测的 dropout 为 82.26% 和 82.27%。12月2日第二次回执已收齐四种dropout的固定3/1/0路结果，uniform 0路73.29%相对control37.27%提升36.02pp，clean82.03%（−0.55pp）。单种子固定子集，本项目两轮随机初始化纯点基线现为62.99%（与十轮微调非同协议）。[Phase 4 回执](records/experiments/phase4_full_20261130_r01/README.md)

表中为此前的服务器回执。[原权重推理](records/experiments/view_assignment_fullval_20261101_r02/README.md) · [四组微调](records/experiments/finetune_stage1_20261101_r02/README.md) · [缺失实验](records/experiments/multi_route_20261101_r01/README.md)

`configs/` 存实验定义，`pointcloud_lab/` 存训练评测适配器，`scripts/` 存后台入口。服务器由用户执行，仅用 GPU 0、1。机内路径放在忽略提交的 `configs/paths.local.json`，数据、权重和逐点预测保存在服务器。
