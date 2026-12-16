> **当前阶段**：先深入分析历史实验及真实执行证据，再重写科研方案；旧队列和候选实现不构成新训练授权。入口：[状态](docs/STATUS.md) · [实验](docs/EXPERIMENTS.md) · [方案](docs/EXPERIMENT_PROPOSALS.md) · [两轮审计与修复](docs/audits/cleanup_20261216/README.md)。

# 点云与图像语义分割 · 硕士论文研究

项目以 nuScenes-lidarseg 三维逐点语义分割为主基准，研究**激光点云为主、图像为辅助**的语义分割：纯点云、图像、跨模态对应、融合与鲁棒性/效率可各自独立立题，DITR（冻结 DINOv2 + PTv3）与自主网络是起点和比较底座，不是预先锁定的终点。目标是以可解释、可验证、对照充分的贡献支撑硕士学位论文；SOTA 仅作外部参照。两台电脑与服务器通过 GitHub 共享计划、代码和轻量证据；**`main` 是唯一正式科研资产与知识来源**。

> **2026-12-16 清理轮**：本地已完成 19 个远端历史分支的核查、备份、恢复验证与整合，候选版本合并了 `codex20261213`、`deepseek/full-training`、`gemini` 与本地未推送的 3 个提交，并重建统一文档体系。**当前进入多 AI 独立复检阶段**：候选版本推送到临时分支 `cleanup-review-20261216`，并以 Draft PR #4 提交给其他 AI 独立复检（[审查指南](docs/archive/REVIEW_GUIDE.md)）。**复检完成并经用户最终授权前：不更新/合并 `main`、不关闭 PR #1–#3、不删除旧分支、不修改仓库保护、不删备份、不启动服务器训练**；远端仍保留原 19 个分支与 3 个历史 PR，供清理前后对照。正式清理计划见 [清理报告](docs/archive/PROJECT_CLEANUP_REPORT_20261216.md) §14、[分支归档索引](docs/archive/BRANCH_ARCHIVE_INDEX.md)、[资产迁移索引](docs/archive/ASSET_MIGRATION_INDEX.csv)。

## 从这里开始

| 要做的事 | 入口 |
|---|---|
| **接手前必读**（长期 AI 行为规范） | [AGENTS.md](AGENTS.md) |
| 快速恢复长期科研上下文（背景/路线/发现/失败/假设/证据索引/阅读顺序） | [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) |
| 看**当前状态**、有效决定、待办与阻塞 | [docs/STATUS.md](docs/STATUS.md) |
| 写方案前看**深度与训练过程分析标准** | [docs/DEPTH_STANDARD.md](docs/DEPTH_STANDARD.md) |
| 查做过什么实验、对照、结果与限制 | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) · [docs/REPRODUCTION.md](docs/REPRODUCTION.md) · [历史复盘 docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) |
| 看/提完整训练方案与实现级规格 | [docs/EXPERIMENT_PROPOSALS.md](docs/EXPERIMENT_PROPOSALS.md) · [full_training/docs/](full_training/docs/) |
| 查文献（唯一活跃库 v2.2）与历史调研 | [docs/literature/README.md](docs/literature/README.md) · [docs/research/README.md](docs/research/README.md) |
| 看现行审计/复核与历史分析 | [docs/audits/README.md](docs/audits/README.md) · [docs/archive/README.md](docs/archive/README.md) |
| 查原始回执、批次总结、跨实验分析 | [records/server_uploads/](records/server_uploads/README.md) · [records/experiments/](records/experiments/README.md) · [records/analyses/](records/analyses/) |
| 看/改科研方案代码与完整训练代码 | [experiments/README.md](experiments/README.md) · [full_training/README.md](full_training/README.md) · [reproduction/](reproduction/) |
| 清理/备份/恢复与历史分支追溯 | [清理报告](docs/archive/PROJECT_CLEANUP_REPORT_20261216.md) · [分支归档索引](docs/archive/BRANCH_ARCHIVE_INDEX.md) · [PR 历史](docs/archive/PR_HISTORY.md) · [r03/redesign 源码索引](docs/archive/R03_REDESIGN_SOURCE_INDEX.md) |
| **独立复检**（候选版本、证据入口、核对清单） | [docs/archive/REVIEW_GUIDE.md](docs/archive/REVIEW_GUIDE.md) · [Draft PR #4](https://github.com/66322/pointcloud/pull/4) · [AGENTS.md](AGENTS.md) §2.1（多 AI 独立复检原则） |
| 代码运行入口 | [full_training/docs/SERVER_BATCH.md](full_training/docs/SERVER_BATCH.md) · [full_training/docs/EXPERIMENT_EXECUTION_GUIDE.md](full_training/docs/EXPERIMENT_EXECUTION_GUIDE.md) · [docs/PROPOSAL_RUNBOOK.md](docs/PROPOSAL_RUNBOOK.md) · [docs/PTV3_OFFICIAL_PARITY_AUDIT.md](docs/PTV3_OFFICIAL_PARITY_AUDIT.md) |

## 当前关键事实（截至 2026-12-16，旧回执非实时）

- **完整训练**：2026-12-14 用户决定新训练按所选直接基线完成全部轮次/步数；四支各自选直接基线；组内种子一致；撤回“第 6/10 轮收尾”；Batch/Seed 不再跨任务强制统一（历史 Batch 6/20261101 只保留为实际历史配置）。详见 [DECISION_LOG.md](docs/archive/DECISION_LOG.md)。
- **已有锚点**：PTv3 自训 50 轮完成（普通验证最佳 78.17 / 10-TTA 终评 80.62；作者权重同协议 80.31）；DITR 作者权重本机复评 82.48（TTA 次数待核实）；DITR 独立全程 D0 **尚未完成**（仅 12-15 H800 三更新/两帧探针，非精度结果）。
- **历史短训**：95 次完成训练中 94 次为 2/6/10 轮；288 条评测中 284 条来自短训。短训只作过程观察与线索，**不得用于最终排名或淘汰方向**，也不得与 50 轮/作者权重复评混排。
- **已实现待上机**：四支完整训练实验（`full_training/experiments/`，24 个方案目录）与 R01–R08/A01 新基线复现队列（`full_training/reproduction/`，15 默认/21 展开训练阶段）均**尚无完训回执**。
- **执行 provenance**：12-11/12-13 回执由 `9c08646`（redesign-impl）执行，`lab_git=c0cdabe` 工作区有未上传差异；历史代码以归档标签保存，不能声称 12-13 结果可由新 main 代码逐行复现。

## 目录导航

```
pointcloud/
├── README.md  AGENTS.md
├── docs/
│   ├── PROJECT_CONTEXT.md STATUS.md DEPTH_STANDARD.md
│   ├── EXPERIMENTS.md REPRODUCTION.md RESEARCH_PLAN.md EXPERIMENT_PROPOSALS.md
│   ├── RESEARCH_CHARTER.md FOUR_BRANCH_RESEARCH.md 运行手册与数据流文档
│   ├── literature/   唯一活跃文献库 v2.2（规则/索引/批次/卡片/校验）
│   ├── research/     历史专题研究（literature_202611、autonomous_baseline_202612、redesign_202612、sensor_heterogeneity_202611）
│   ├── audits/       现行审计/复核/路线图/144 项审查
│   └── archive/      清理报告、分支/PR/资产索引、旧 HANDOFF/MASTER/MATRIX、r03 归档、历史审计/会议
├── records/          experiments/ server_uploads/ analyses/  ← 轻量原始回执与分析（数值依据）
├── experiments/      按研究问题组织的独立实验目录（README/配置/训练/评测）
├── reproduction/     论文复现（PTv3、DITR 记录与入口；新基线 R01–R08/A01 在 full_training/reproduction/）
├── full_training/    四支完整训练实验（自含 README/docs/experiments/reproduction/scripts）
├── configs/ pointcloud_lab/ scripts/ tests/  ← 历史与共享实现、配置、入口、测试
```

## 五个长期分支

| 分支 | 角色 |
|---|---|
| `main` | 唯一正式科研资产与知识来源；只经用户明确同意后更新 |
| `codex` | Codex 独立工作分支 |
| `gemini` | Gemini / Antigravity 独立工作分支（文献、调研、审计） |
| `deepseek` | DeepSeek 独立工作分支（重构、完整训练实现等） |
| `claude` | Claude 独立工作分支（恢复、机制对照等） |

四个工作分支初始化时与整理后的 `main` 指向同一提交；各自从该提交出发独立工作，**不得擅自合并他人分支或合入 `main`**；成果经 Draft PR 与用户审核后合入。历史 19 个分支的提交由归档标签 `archive/pre-cleanup-20261216/<branch>` 与本地完整备份保留，映射见 [BRANCH_ARCHIVE_INDEX.md](docs/archive/BRANCH_ARCHIVE_INDEX.md)。

## 约定要点

- 数据、权重、逐点预测、缓存、凭据、完整大日志**不入 Git**；GitHub 只放代码、配置、轻量记录与索引。机器路径放忽略提交的 `configs/paths.local.json`。
- 未经验证不得标“已证实/有效”；短训、作者权重、独立完整训练、普通验证、正式评测与 TTA 分列；原始回执优先于汇总。
- 研究记录更新规则、服务器授权边界与收尾检查见 [AGENTS.md](AGENTS.md) §6–§8、§12；证据分级与训练过程分析标准见 [DEPTH_STANDARD.md](docs/DEPTH_STANDARD.md)。
