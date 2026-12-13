# 点云与图像协同语义分割

以 nuScenes-lidarseg 为主基准，研究图像如何帮助点云完成全场景分割，并考察单前视与无图条件下的迁移。**目前处于方案审核阶段。** 重构后的真实数据入口还未在 H800 验证。

本分支 `codex20261213` 基于 `deepseek/refactor` 的 `a4a3a11`，只同步研究方案和轻量证据。服务器旧实验按原批次执行版本解读，不能用本分支的同名原型解释。

## 从这里接手

1. **[当前决定与项目进度](docs/STATUS.md)**　先查哪些已经确认、哪些只是候选。服务器回执以 GitHub main 为先，终端补充另列。协作约定在 [AGENTS.md](AGENTS.md)。
2. **[论文复现](docs/REPRODUCTION.md)**　区分作者公布值、作者权重复评、自训阶段验证与正式评测。[PTv3](reproduction/ptv3/README.md) 已自训并完成十 TTA，mIoU 80.62%。[DITR](reproduction/ditr/README.md) 当前 82.48% 来自作者权重复评。
3. **[已做实验与直接对照](docs/EXPERIMENTS.md)**　先按研究问题找同组参照、实跑设置和负结果，再判断能否复用。相同模型名可能对应不同批次。
4. **[四分支研究讨论稿](docs/FOUR_BRANCH_RESEARCH.md)**　仅讨论设计。第 11 节区分 PTv3 结构改进和 P1 历史短训，第 25 节说明实验对比。新增实验先审核，确认后再实现。

## 12 月 13 日的实验结论

[服务器终端输出](records/experiments/redesign_simple_20261210_024032/20261213_terminal.txt)中有 73 个分数，上次的 47 个全部一致。新增 26 项的[组内对照与代码核对](docs/RESEARCH_PLAN.md#redesign-fusion)显示，区域融合加局部细节使六路提高 0.772 个百分点，单前视和无图分别下降 2.702 与 3.624。支持度选层胜过只在最细层注入，对四层注入尚无一致优势。优先区分训练期图像监督和推理期局部修正，暂缓增加区域聚合与辅助损失。

## 需要查原件时

| 要找的内容 | 入口 |
|---|---|
| 训练、评测与权重 | [逐任务回执](records/analyses/all_job_receipts.csv) · [逐类评测](records/analyses/four_branch_evidence_20261212.csv) · [12 月 13 日回传的 73 项评测](records/analyses/redesign_20261213_reported.csv) · [复用候选](records/analyses/reuse_20261211.csv) |
| 真实代码与原型 | [实现范围](experiments/README.md) · [视觉有效性隔离 F0](experiments/invalid_visual_feature_isolation/) · [纯点局部结构 P1](experiments/point/local_structure_residual/) |
| 复算与结论边界 | [执行版本核对](docs/RESEARCH_PLAN.md) · [相机覆盖分区](records/analyses/camera_coverage_effects_20261213.csv) · [逐类对照](records/analyses/branch_class_effects_20261213.csv) · [条件对照](records/analyses/paired_condition_effects_20261212.csv) |
| 资料与旧方案 | [论文调研](docs/research/) · [历史批次](records/experiments/README.md) · [过往计划和操作手册](docs/archive/) |

历史队列仅用于追溯。服务器保存真实数据和权重，仓库保存设计、配置、实现与轻量记录。
