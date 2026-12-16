# 迁移与链接索引（旧路径 → 新位置）

> 记录 2026-12-16 清理中**文件/目录迁移**与**旧链接处理**。旧文档中的相对链接已尽量自动修复；对已迁移的旧路径在 `docs/` 保留了**跳转指针**（3–5 行，不承载内容），避免旧链接失效。历史 `run_id`/`job_id`、权重路径、回执路径、`records/experiments/<run_id>/`、`records/server_uploads/<run_id>/<观察时间>/` **一律未改名/未迁移**。

## 1. 文档迁移

| 旧路径 | 新位置 | 处理 |
|---|---|---|
| `docs/HANDOFF.md`（旧 main 391 行） | `docs/archive/handoff_log.md` | 原文件归档；`docs/HANDOFF.md` 保留 7 行跳转（停用） |
| r03 `docs/HANDOFF.md`（501 行，12-06 版） | `docs/archive/r03/HANDOFF.md` | 归档；不合并进 handoff_log（保留 r03 增量） |
| `docs/EXPERIMENT_MASTER.md`（main 12-05） | `docs/archive/EXPERIMENT_MASTER.md` + `docs/EXPERIMENT_MASTER.md` 跳转 | 唯一实验总表由 `docs/EXPERIMENTS.md` 承担；r03 12-06 版在 `docs/archive/r03/EXPERIMENT_MASTER.md` |
| `docs/EXPERIMENT_MATRIX.md`（main 12-05） | `docs/archive/EXPERIMENT_MATRIX.md` + 跳转 | 同上；r03 版在 `docs/archive/r03/EXPERIMENT_MATRIX.md` |
| `docs/{CAMPAIGN_RUNBOOK,CODE_COVERAGE_AUDIT,CODE_IMPLEMENTATION_ROADMAP,GITHUB_SYNC,NEXT_PHASE_EXECUTION_PLAN,RECORD_TEMPLATE,RESOURCE_EXPERIMENT_RUNBOOK,TRAINING_RUNBOOK}.md` | `docs/archive/<同名>.md` + `docs/<同名>.md` 跳转 | 旧 runbook/规范归档；规则并入 `AGENTS.md`、`DEPTH_STANDARD.md`；现行运行入口见 `docs/` 根与 `full_training/docs/` |
| `docs/ACCEPTANCE.md`、`docs/EXECUTION_LAYER.md` | `docs/archive/audits/20261210/ACCEPTANCE_20261210.md`、`.../EXECUTION_LAYER_20261210.md` + 原路径跳转 | 一次性验收/执行层审计归档 |
| `docs/CONTINUOUS_CAMPAIGN_RUNBOOK.md`、`docs/SERVER_WORKSPACE_RUNBOOK.md`、`docs/RESOURCE_PREPARATION_20261206.md`、`docs/EXPERIMENT_IMPLEMENTATION_STANDARD.md`（r03/redesign） | `docs/archive/r03/<同名>.md` + 原路径跳转 | 旧运维/标准归档；不进入新工作流 |
| `docs/EXPERIMENT_MASTER.md#...` 等旧锚点 | `docs/archive/...`（内容保留）；当前主题看 `docs/EXPERIMENTS.md` | 锚点不保证逐字保留；以内容与标题为准 |
| 本地 `代码与方案审计/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`（与 gemini 同一 blob） | `docs/audits/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`（唯一副本） | 不双份入库；本地备份保留 |
| 本地 `代码与方案审计/研究方案与代码实现一致性复核_20261216.md` | `docs/audits/RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md` | 新增入 main |
| 本地 `pointcloud分析/点云144项实验审查与排程_20261216.md` | `docs/audits/点云144项实验审查与排程_20261216.md` | 新增入 main |
| 根目录 12 篇分析 md | `docs/archive/audits/20261210/`（5 篇 12-10）、`docs/archive/audits/20261214/`（1 篇精读）、`docs/archive/research/2026-11-04_ditr_and_ideas/`（6 篇 11-04） | 二次材料归档，非最终依据 |
| `组会/` 2 篇 md | `docs/archive/meetings/` | 汇报摘要归档 |
| `pointcloud-redesign-202612` 未跟踪 4 文件 | `docs/archive/r03/redesign_worktree_untracked/` | 归档；未接线 |
| gemini `docs/literature/{CODE_EXPERIMENT_FORENSIC_AUDIT_20261216,THESIS_IMPROVEMENT_ROADMAP_20261216}.md` | `docs/audits/`（同文件迁移） | 文献库 119 文件；审计/路线图移入 `docs/audits/`，`docs/literature/README.md` 导航相应更新 |
| `docs/research/literature_202611/` | **原位保留**（`docs/research/literature_202611/`） | 冻结 + 迁移横幅；唯一活跃文献库 `docs/literature/`；不合并编号 |
| `docs/research/redesign_202612/` | 原位 + 从 redesign 分支补入 `IMPLEMENTATION.md`、`DECEMBER_TASK_IDS.txt`、更新版 `README.md` | 历史设计 + 实际实现记录；旧 00–10 内容保留 |
| r03 3 篇研究文档 | `docs/research/{claude_continuation_20261204,20261205_methods_r04,20261206_antigravity_mapping}.md` | 加历史/协议已失效提示后并入 |
| `cleanup-staging/reports/*` | `docs/archive/audits/20261216/reports/` | 7 份专项报告 + 资产 CSV |
| `cleanup-staging/{branch-analysis,gh-api,backup-verification.log}` | `docs/archive/audits/20261216/{branch-analysis,github-api,backup-verification.log}` | 审计证据副本 |
| 备份清单（`pointcloud-backup-20261216/manifest/`） | `docs/archive/audits/20261216/backup-manifest/`（副本；原始仍在备份目录） | 校验/恢复用 |
| `docs/archive/{EXPERIMENT_MASTER,EXPERIMENT_MATRIX,handoff_log}.md` 中 `research/...` 链接 | `../research/...` | 修复既有断链（14 处） |
| 归档/专题文档中指向 `../records/`、`../pointcloud_lab/`、`../configs/` 等断链 | 自动修正为 `../../...` 等可解析路径（632 处） | 脚本见 `docs/archive/audits/20261216/scripts/fixlinks.py`；剩余断链见 §3 |
| `docs/archive/r03/*` 中指向 r03 旧代码的链接（如 `../../../pointcloud_lab/local_slots.py`） | 历史引用，不在 main | 通过 `docs/archive/R03_REDESIGN_SOURCE_INDEX.md` 从标签提取；不伪造本地文件 |
| `../../../../ditr_f66d1da_cpu_contract/...` 等外部检出链接 | 外部依赖路径 | 仅历史引用；`ditr_repo` 在 `D:\大论文\ditr_repo`（未入 Git） |
| `docs/archive/audits/20261216/reports/*` 中 `cleanup-staging/...` 路径 | 说明性路径 | 报告为审计证据原文；对应文件已移入本目录，或见备份 |

## 2. 代码/配置/记录迁移（非文档）

| 类别 | 变化 | 说明 |
|---|---|---|
| `pointcloud_lab/` | 合入 codex20261213 版本（删 `select_tokens.py`；新增 `method_facts.py`、`primitives.py`）；回补 12-04 恢复 5 文件；加入 `official_ptv3*.py`（本地提交） | `experiments/` 与 `tests/` 入口保持 |
| `experiments/`、`full_training/`、`reproduction/` | 从 codex20261213 合入；`full_training/` 保留为子目录（未扁平化） | 路径/配置引用不改；扁平化留作独立后续步骤（需重写链接） |
| `configs/training/` | 新增 17 个 r03/redesign 历史配置 | 原文件未改；历史配置不等同已执行 |
| `records/` | 以 codex20261213 676 文件为底；补 r03/redesign 6 文件 + 2 份更新 README + 更新版 `experiment_code_coverage.csv` | `run_id`/`job_id`/路径未改名；未删回执 |
| `docs/` 根 | 新增 `PROJECT_CONTEXT.md`、`STATUS.md`、`DEPTH_STANDARD.md`、`audits/`、`literature/`；`EXPERIMENTS.md`、`REPRODUCTION.md`、`RESEARCH_PLAN.md`、`EXPERIMENT_PROPOSALS.md` 采用 codex 版；`README.md`、`AGENTS.md` 重写；`FOUR_BRANCH_RESEARCH.md` 加讨论稿头注 | 见 [BRANCH_ARCHIVE_INDEX.md](BRANCH_ARCHIVE_INDEX.md) |
| `records/experiments/continuous_r01_window/README.md`、`phase4_full_20261130_r01/README.md` | 采用 r03/redesign 更新版（12-06/12-10）；修复 `EXPERIMENT_MASTER` 旧链接指向 `EXPERIMENTS.md` | 内容更完整（含 PTv3 80.62 等），非覆盖历史数据 |
| `docs/research/literature_202611/README.md` | 顶部加历史冻结/新库迁移横幅 | 原文保留 |
| `docs/literature/` | 119 文件；`README/VALIDATION/CHANGELOG/batches/README/cards/README` 陈旧状态文案更新；`INDEX/CANDIDATES/COVERAGE` 等原件不动（B03 patches 待用户批准） | 校验脚本复跑 PASS |

## 3. 仍不可解析的链接（历史/外部引用，已登记）

自动修复后剩余断链主要为：

1. `docs/archive/r03/*` 指向 r03 旧 `pointcloud_lab/`、旧 scripts 的链接（文件在归档标签中，不在 main）；提取方式见 [R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md)。
2. `docs/research/**` 指向 `../../../../ditr_f66d1da_cpu_contract/...` 的外部本地检出（上游 DITR 代码，未入 Git）；可在 `D:\大论文\ditr_repo` 或重新 clone `RWTHVision/ditr@f66d1da` 获取。
3. 少量指向已不存在配置/旧路径的历史链接（如 `configs/training/multi_route_queue.json`、`configs/paths.server.example.json`、`scripts/audit_frozen_resources.py` 等）；原分支/旧 main 中亦未找到或已随重构删除，保留为历史引用，不伪造文件。
4. `docs/archive/audits/20261216/reports/*` 中指向 `cleanup-staging/...` 的工作路径（审计证据原文；对应副本已在本目录或备份）。
5. 中文文件名 URL 编码链接（如 `01_%E6%95%B0...`）在本地检查器中显示为未解析，浏览器可解码；文件实际存在。属检查器限制，非断链。

链接检查记录：修复前 58 文件/705 处断链 → 修复后见 `docs/archive/audits/20261216/` 与清理报告 §12（最终以清理报告数字为准）。
