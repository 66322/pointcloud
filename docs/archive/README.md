# Archive — 历史与归档索引

> 本目录保存**已停用、已归档或仅作历史追溯**的文档、日志与旧审计；只读，不再更新现行状态。当前状态看 [../STATUS.md](../STATUS.md)，实验总表看 [../EXPERIMENTS.md](../EXPERIMENTS.md)，复现看 [../REPRODUCTION.md](../REPRODUCTION.md)。

## 清理与分支归档（2026-12-16）

| 文件 | 内容 |
|---|---|
| [PROJECT_CLEANUP_REPORT_20261216.md](PROJECT_CLEANUP_REPORT_20261216.md) | 清理报告（核查、备份、整合、文档、验证、未决问题、正式执行计划、恢复方法） |
| [REVIEW_GUIDE.md](REVIEW_GUIDE.md) | 独立复检指南（候选分支 `cleanup-review-20261216` / Draft PR #4 入口、核对清单、已知缺口、报告方式）；**先读** |
| [BRANCH_ARCHIVE_INDEX.md](BRANCH_ARCHIVE_INDEX.md) | 清理前 19 个远端分支的完整 SHA、归档标签与去向；备份/恢复验证；未覆盖范围 |
| [ASSET_MIGRATION_INDEX.csv](ASSET_MIGRATION_INDEX.csv) | 重要资产清理前后对应表（去向、动作、证据状态） |
| [PR_HISTORY.md](PR_HISTORY.md) | PR #1/#2/#3 事实、成果去向、建议处置（close as superseded）与执行记录 |
| [DECISION_LOG.md](DECISION_LOG.md) | 用户决定原文/来源与仍待拍板事项 |
| [R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md) | r01/r02/r03/redesign 独有代码/测试/脚本的文件级归档索引、候选资产与等价实现映射 |
| [MIGRATION_INDEX.md](MIGRATION_INDEX.md) | 旧路径/旧文档 → 新位置/归档/重定向的迁移表（含旧链接说明） |
| [HANDOFF_20261209_delta.md](HANDOFF_20261209_delta.md) | 仅存于本地 Claude 脏工作区的 12-09 HANDOFF 增量（历史交接） |
| [audits/20261216/](audits/20261216/) | 本轮 7 份专项报告、资产 CSV、分支图、备份校验清单、GitHub API 副本与脚本 |

## 旧交接/总表/运行手册

| 文件 | 原位置 | 说明 |
|---|---|---|
| [handoff_log.md](handoff_log.md) | `docs/HANDOFF.md`（旧 main 391 行） | 历史交接日志；`docs/HANDOFF.md` 仅保留跳转指针 |
| [EXPERIMENT_MASTER.md](EXPERIMENT_MASTER.md) | `docs/EXPERIMENT_MASTER.md`（12-05 版） | 旧实验总表；现由 `docs/EXPERIMENTS.md` 承担唯一总表 |
| [EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md) | `docs/EXPERIMENT_MATRIX.md`（12-05 版） | 旧路线/状态矩阵；现由 `docs/EXPERIMENTS.md` + `docs/research/` 承担 |
| 旧 runbook | `docs/{CAMPAIGN_RUNBOOK,CODE_COVERAGE_AUDIT,CODE_IMPLEMENTATION_ROADMAP,GITHUB_SYNC,NEXT_PHASE_EXECUTION_PLAN,RECORD_TEMPLATE,RESOURCE_EXPERIMENT_RUNBOOK,TRAINING_RUNBOOK}.md` | 已归档；规则并入 `AGENTS.md`，现行运行入口见 `docs/` 根与 `full_training/docs/` |
| [audits/20261210/](audits/20261210/) | 12-10 本地分析 + 重构验收/执行层审查 | `AGENTS规则差异对照表`、`Claude方案评审`、`现状核查`、`改造计划`、`梳理方案`、`ACCEPTANCE_20261210`、`EXECUTION_LAYER_20261210` |
| [audits/20261214/](audits/20261214/) | 本地 `codex20261213分支精读报告_20261214.md` | 读 `871b7fd`；当前分支已到 `d0b0c09`，仅作历史精读 |
| [research/2026-11-04_ditr_and_ideas/](research/2026-11-04_ditr_and_ideas/) | 根目录 6 篇 11-04 早期分析 | 二次材料，非最终依据 |
| [meetings/](meetings/) | 组会记录 2 份 | 汇报摘要（derivative），非原始证据 |
| [r03/](r03/) | r03/redesign 旧总表、runbook、HANDOFF、机制版 `IMPLEMENTATION.md`、redesign worktree 未跟踪文件 | 旧协议（Batch6/两轮/自动恢复/CORE 配额）已失效；仅追溯；代码索引见 [R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md) |

## 使用提醒

- 归档文档中的数值、结论与协议停留在其写作时点；**不得直接当作当前状态或现行规则**。发现与现行文档冲突时，以 `AGENTS.md`、`STATUS.md`、`EXPERIMENTS.md`、`REPRODUCTION.md` 与原始回执为准。
- 归档文档中的相对链接已尽量修复；仍指向不可访问的外部/旧代码路径的链接（如 `ditr_f66d1da_cpu_contract/`、旧 `pointcloud_lab/` 模块、r03 分支文件）属历史引用，恢复方法见 [BRANCH_ARCHIVE_INDEX.md](BRANCH_ARCHIVE_INDEX.md) §5 与 [R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md) §5。
