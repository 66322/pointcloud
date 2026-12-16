# 文档体系、AI 规则与用户决定核查报告（docs）

- 作者：`docs`（task-5）；完成时间：2026-12-16 17:30（Asia/Shanghai）；只读核查，未改任何仓库文件、未做远端写操作。
- 素材：`cleanup-staging/refs/{main,gemini,deepseek_refactor,deepseek_full-training,codex20261213,codex_claude-research-continuation-r03}` 快照；镜像 `pointcloud-backup-20261216/mirror/pointcloud.git`（分支 SHA、commit 日期）；`AGENTS规则差异对照表_20261210.md`、`改造计划_20261210.md`、`Claude方案评审_20261210.md`、`代码与方案审计/研究方案与代码实现一致性复核_20261216.md`；`cleanup-staging/BRIEFING.md`。
- 交付：本报告 + 统一规范草案 [`cleanup-staging/drafts/AGENTS.md`](../drafts/AGENTS.md)（约 190 行，含来源映射附录）。

## 1. 结论先行

1. **已找到 2026-12-14 决定原文**：`deepseek/full-training@e0406ca` `AGENTS.md:51`、`docs/STATUS.md:13,17`、`README.md:14-16`、`docs/EXPERIMENT_PROPOSALS.md:3,11,25`；对应提交 `ec055cd`（12-14 21:58）、`f134259`（12-14 22:21）、`871b7fd`（12-14 07:22）。原文含"按所选直接基线完成全部轮次或步数""点云可独立对点云，比图像、几何对应、融合时各选相应任务的直接基线""沿各自完整轮次或步数，组内种子保持一致""撤回第 6 或第 10 轮收尾的提议"。
2. **"Batch Size 与 Seed 不再跨任务强制统一"证据链完整**：main 旧规则为 `AGENTS.md:36`（默认 seed 20261101）+ `AGENTS.md:42`（项目内统一 Batch 6）；12-10 仍裁决"统一 Batch 6、第二轮后议"（`AGENTS规则差异对照表_20261210.md:77`）。12-14 新决定与 `deepseek/refactor@a4a3a11` `AGENTS.md:42`"项目没有全局统一 Batch/Epoch/Seed/LR/优化器/协议"、`full-training` `AGENTS.md:38,42-46`、`STATUS.md:15`"历史 20261101 没有跨组通用含义"一致；12-15 进一步落到硬件：`codex20261213@d0b0c09` `full_training/docs/STATUS.md:84`"DITR 根据显卡实际能力适配卡数与批量。nuScenes 先单卡试 12……作者双卡各 6 保留为来源与可选布局"，`:58`"D0 默认单卡 12，显式 NPROC=2 时双卡各 6"。
3. **文档体系存在"两代半"并存**：main/gemini/r03 用 `HANDOFF + EXPERIMENT_MASTER + EXPERIMENT_MATRIX + EXPERIMENTS?` 旧体系；`deepseek/refactor` 已建成 `STATUS + EXPERIMENTS + REPRODUCTION + EXPERIMENT_PROPOSALS + RESEARCH_CHARTER + archive` 新体系并停用 HANDOFF；`full-training/codex20261213` 再把 `RESEARCH_PLAN` 扩为 758 行历史复盘、新增 `FOUR_BRANCH_RESEARCH`、`full_training/` 子项目文档。**同名文档在不同分支内容/职责不同**（`RESEARCH_PLAN`、`EXPERIMENT_PROPOSALS`、`README` 最明显），不能按文件名合并。
4. **唯一"总表"应归 `docs/EXPERIMENTS.md`**；`EXPERIMENT_MASTER`/`EXPERIMENT_MATRIX` 只在 main/r03/gemini 为现行、在 deepseek 已归档。main 的三份文档存在逐字重复：`HANDOFF.md:127` = `EXPERIMENT_MASTER.md:78` = `EXPERIMENT_MATRIX.md:78`（"正式原件已上传：695 项中 102 完成……"）。
5. **`deepseek/refactor` 内部自相矛盾**：`AGENTS.md:42` 已写"没有全局统一 Batch/Epoch/Seed"，但 `README.md:20` 仍写"第一波继续按冻结的 Batch 6 和单种子 20261101"、`RESEARCH_PLAN.md:21` 仍写"项目内部协议：Batch 6、单种子 20261101、两轮初筛"。该分支在 12-14 前冻结，属**时间差残留**，不是新决定。
6. **r03 的 `CORE-* 25/25/20/20` 配额条款必须退役**：`r03/AGENTS.md:10`、`EXPERIMENT_MATRIX.md` 的"四个核心方向投入"与 12-14"时间与方案数量不设上限/取消固定组数、统一对照"及 12-10 结论"不采用 CORE 配额"（`改造计划_20261210.md:149`）冲突。另 `r03/AGENTS.md:70` 的 Windows 路径 `G:/postgraduate/...` 与事实 `D:\大论文` 不符（2026-12-10 已列缺陷 2），不可带入。
7. **12-15/16 最新状态在 `codex20261213` 子目录**：`full_training/docs/STATUS.md`（178 行，12-15）记录授权边界、单卡 12 实测、新基线队列、开放决策；`full_training/docs/EXPERIMENT_PROPOSALS.md`（471 行）有 `#review-1215` 修订；`full_training/docs/{BASELINE_PAPER_EVIDENCE_2026,BASELINE_REPRODUCTIONS_2026,EXPERIMENT_EXECUTION_GUIDE,SERVER_BATCH,NEW_BASELINE_QUEUE}.md` 为 codex 独有。`deepseek/full-training` 只有前 3 个 docs（`EXPERIMENT_PROPOSALS/NEW_BASELINE_QUEUE/STATUS`）。头部 `2449f40` 与 `d0b0c09` 的 docs 内容相同（后者只改 `SERVER_BATCH.md` 与 `launch_batch.py`）。
8. **12-16 的新分析尚未进入任何分支**：`D:\大论文\代码与方案审计\研究方案与代码实现一致性复核_20261216.md`（72 行，含"两项优先重设计"与 4 项证据模板）与 `gemini/docs/literature/{CODE_EXPERIMENT_FORENSIC_AUDIT_20261216,THESIS_IMPROVEMENT_ROADMAP_20261216}.md` 是最新审计层，应分别进入 `docs/audits/`（或 `docs/research/`）与 `docs/research/literature/`，并在 `PROJECT_CONTEXT`/`EXPERIMENT_PROPOSALS` 引用。
9. **统一规范草案已覆盖任务要求全部条款**（最新决定优先、问题—方案分离、创新非首次、四支独立、不预锁 DITR/网络、模块/表征/架构/训练可研究、参数量/复杂度/实验数≠价值、历史实验/文献、短训不否定、完整训练、逐实验直接对照/论文协议、重要变更须确认、不擅动服务器、实质工作后更新记录、各 AI 只改自己分支、未经同意不合 main、五分支/PR/临时分支卫生、文件职责、备份与资产恢复、无凭据/权重/数据）。
10. **待用户最终确认**：五分支命名与"四工作分支初始化后与 main 同提交"（来自 2026-12-16 清理目标，尚非仓库既有文档）、PR 说明要素与临时分支卫生细则为本次清理新拟条款（草案中已标注"清理目标/以用户最终批准为准"）；不在本轮生效任何远端改动。

## 2. 用户最新决定证据链（原文、日期、出处）

| 日期 | 决定 | 原文摘录 | 证据 |
|---|---|---|---|
| 2026-12-09 | 复用已有基线、按作者设置复现 | "12 月 9 日用户要求复用已有基线、按作者设置复现" | `full-training@e0406ca` `docs/STATUS.md:17` |
| 2026-12-13 | AI 不得自行更换对照 | "12 月 13 日明确 AI 不得自行更换对照"；129 项回执核对、7 项沿用旧训练未获确认 | 同上 `STATUS.md:17,27`；提交 `55339d4`（用户上传 12-13 回执） |
| 2026-12-14 | **完整训练**；第 6/10 轮收尾撤回 | "2026-12-14 用户决定，新训练按所选直接基线完成全部轮次或步数。自定义任务单独审定完整周期。第 2、6、10 轮只作过程观察，禁止以短训排名提前筛选。历史短训保留并标出实际条件。" | `full-training` `AGENTS.md:51`；`RESEARCH_PLAN.md#full-evidence`；`EXPERIMENT_PROPOSALS.md:3,25`；提交 `ec055cd`、`f134259` |
| 2026-12-14 | **各分支独立选基线** | "点云可独立对点云，比图像、几何对应、融合时各选相应任务的直接基线"；"每条研究线可以单独选择"；"取消固定组数、统一对照和整套开关组合" | `STATUS.md:13`；`EXPERIMENT_PROPOSALS.md:3,11`；`FOUR_BRANCH_RESEARCH.md:3,18` |
| 2026-12-14 | 组内种子一致；不设时间/数量上限；撤回统一短调度/默认多种子 | "沿各自完整轮次或步数，组内种子保持一致"；"两张 H100，时间与方案数量不设上限"；"撤回上一稿按编号生成的种子、统一独立短调度和默认多种子复测" | `STATUS.md:13`；`FOUR_BRANCH_RESEARCH.md:18`；`AGENTS.md:42,46` |
| 2026-12-14 起 | **Batch/Seed 不跨任务强制** | "项目没有全局统一 Batch/Epoch/Seed/LR/优化器/协议"；"不同论文的协议互不通用；不把内部历史 Batch 6 / Seed 20261101 强加给论文复现"；"历史 20261101 没有跨组通用含义"；"先选直接对照再定参数……不能用最近一次任务或日期给新组分配参数" | `refactor@a4a3a11` `AGENTS.md:42`；`full-training` `AGENTS.md:38,42,45`；`STATUS.md:15` |
| 2026-12-15 | **DITR 适配卡数/批量（单卡 12）** | "DITR 根据显卡实际能力适配卡数与批量。nuScenes 先单卡试 12，另一张卡可独立开发验证。作者双卡各 6 保留为来源与可选布局。D0、F0、F 直接比较时保持同一布局。" | `codex20261213@d0b0c09` `full_training/docs/STATUS.md:84`；`:58,86`（实测单卡每批 12 帧、seed 24549500） |
| 2026-12-15 | 授权边界 | "开发与单卡适配。用户要求复用已有 `codex20261213` 分支，新增内容只放在 `full_training/`。由用户手动在服务器实测，不启动正式训练、不排队、不删历史权重。" | 同上 `STATUS.md:82` |
| 2026-12-15 | 基线复现补充 | "第一批优先审核 nuScenes 的 LitePT-S、SemanticKITTI 的 RangeRet……基线保留作者协议，卡数和批量随硬件调整。" | 同上 `STATUS.md:95`、`BASELINE_REPRODUCTIONS_2026.md` |
| 2026-12-15 | 开放决策（未拍板） | EMA `model_best_raw.pth` 去留；回填头选模；LitePT-S/JPT 种子；`ptv3_config`/`raw_root` 核对 | 同上 `STATUS.md:138-143` |
| 2026-12-16 | 清理/治理目标 | 远端只保留 `main`、`codex`、`gemini`、`deepseek`、`claude`；四工作分支初始化时与整理后 `main` 同提交；`main` 唯一正式科研资产与知识来源；先本地核查备份、用户集中确认前不改远端 | `cleanup-staging/BRIEFING.md:5-9,94`（本次清理，尚未落入仓库文档） |
| 2026-12-16 | 12-16 审计结论 | 方案与代码脱节两类来源；E/U 真实改变骨干内部路径、优先保留；F 暂按端部视觉修正解释；"两项优先重设计"（图像频率受控差异、融合空间传播对照）；4 项证据模板 | `代码与方案审计/研究方案与代码实现一致性复核_20261216.md:5,38-70` |

> 12-15 的 `full_training/docs/STATUS.md` 还声明"后续决定更新在此，实际结果填回原记录"（`:17`），可作为"决定日志"落点；建议统一后由 `docs/STATUS.md` 顶部"有效决定"区 + `docs/*/archive/DECISION_LOG.md` 承接。

## 3. 文档责任/覆盖矩阵（按分支实际内容）

图例：● = 存在且为该分支现行；◐ = 存在但已归档/被声明历史；○ = 不存在；同内容只标一次。

| 文档族 | main@5e0092f | gemini@4fa9a01 | deepseek/refactor@a4a3a11 | deepseek/full-training@e0406ca | codex20261213@d0b0c09 | r03@b98446e |
|---|---|---|---|---|---|---|
| `AGENTS.md` | ● 131 行，12-02 | ● 同 main | ● 134 行，新规范（12-11） | ● 138 行，含 12-14/15 | ● 同 full-training | ● 156 行，12-04（main+增补） |
| `README.md` | ● 33 行，旧"当前安排" | ● 同 main | ● 34 行，旧正文+新链接 | ● 31 行，重写（12-14 决定） | ● 同 full-training | ● 33 行，12-06 安排 |
| `docs/HANDOFF.md` | ● 391 行 54 节日志 | ● 同 main | ◐ 7 行停用跳转 | ◐ 7 行停用跳转 | ◐ 7 行停用跳转 | ● 501 行日志 |
| `docs/STATUS.md` | ○ | ○ | ● 75 行（12-11，含"当前有效文档"表） | ● 51 行（12-14） | ● 51 行（与 full-training 同） | ○ |
| `docs/EXPERIMENT_MASTER.md` | ● 403 行 | ● 同 main | ◐ `docs/archive/` | ○（归档） | ○ | ● 431 行（12-06） |
| `docs/EXPERIMENT_MATRIX.md` | ● 536 行 | ● 同 main | ◐ `docs/archive/` | ○ | ○ | ● 666 行（12-06，含 CORE 配额表） |
| `docs/EXPERIMENTS.md` | ○ | ○ | ● 196 行（464 回执） | ● 290 行（574 回执/535 项/288 评测） | ● 同 full-training | ○ |
| `docs/REPRODUCTION.md` | ○ | ○ | ● 42 行 | ● 58 行（含 PTv3 80.62、作者日志） | ● 同 full-training | ○ |
| `docs/RESEARCH_PLAN.md` | ○ | ○ | ● 63 行"当前目标与路线"（12-10 覆盖） | ● 758 行历史复盘（§1–24） | ● 同 full-training | ○ |
| `docs/EXPERIMENT_PROPOSALS.md` | ○ | ○ | ● 95 行"下一批"（12-11） | ● 432 行"四支完整训练"（12-15） | ● 同 full-training | ○ |
| `docs/RESEARCH_CHARTER.md` | ○ | ○ | ● 82 行（12-02 §1–9 存档，声明 AGENTS 优先） | ● 同 refactor | ● 同 refactor | ○ |
| `docs/FOUR_BRANCH_RESEARCH.md` | ○ | ○ | ○ | ● 542 行（12-13/14 讨论稿） | ● 同 full-training | ○ |
| `docs/ACCEPTANCE.md` / `EXECUTION_LAYER.md` | ○ | ○ | ● 105 / 74 行（重构验收，12-10） | ● 同 refactor | ● 同 refactor | ○ |
| `docs/research/`（8 个专题目录+文件） | ● | ● | ● | ● | ● | ● + `20261205_methods_r04`、`20261206_antigravity_mapping`、`claude_continuation_20261204` |
| `docs/research/literature/` | ○（`literature_202611` 旧调研在 research 下） | ● 121 文件 v2.2（含 12-16 审计/路线图） | ○ | ○ | ○ | ○ |
| `docs/archive/` | ○ | ○ | ● 11 文件（旧 MASTER/MATRIX/HANDOFF 等） | ● 同 refactor | ● 同 refactor | ○ |
| `docs/GITHUB_SYNC.md`、各 runbook | ● 现行（HANDOFF 体系） | ● 同 main | ◐ GITHUB_SYNC 归档；保留 BATCH/EVAL/DITR_PERF/PHASE4/PROPOSAL/PTV3/RUNBOOK 等 | ● 同 refactor | ● 同 refactor | ● 另增 `CONTINUOUS_CAMPAIGN_RUNBOOK`、`SERVER_WORKSPACE_RUNBOOK`、`EXPERIMENT_IMPLEMENTATION_STANDARD`、`RESOURCE_PREPARATION_20261206` |
| `full_training/` | ○ | ○ | ○ | ● README + docs×3 + experiments/reproduction | ● README + docs×7（多 4 份）+ 代码修订 | ○ |

**职责判定**：

- `README.md`：仅入口/概览，不承载结果表与"当前安排"。目前 main/r03/refactor 都仍带"当前安排/已有观察数值表"，属越权。
- `AGENTS.md`：仅长期规则。r03/main 仍含一次性配额（CORE）、PTv3 复现登记、Windows 目录细则；deepseek 版把方案流程/权重/最小实现/交付写清，但缺复现五条与资产分级。
- `docs/STATUS.md`：唯一"现在"（deepseek 定义正确："覆盖式重写，不追历史"）。full-training 版混入"已核实历史进展"与 GitHub 同步示例，需瘦身或把历史段留在 `RESEARCH_PLAN`。
- `docs/EXPERIMENTS.md`：唯一实验总表（refactor 明确写"唯一实验总表"）。full-training 已把 574 回执/535 项/288 评测并入；`EXPERIMENT_MASTER/MATRIX` 内容应并入它后归档。
- `docs/REPRODUCTION.md`：唯一复现总表（5 类分账 + 协议差异 + 未开始候选）。deepseek 版结构最佳，建议为底。
- `docs/RESEARCH_PLAN.md`：两分支同名不同义——full-training 为历史复盘/教训（758 行），refactor 为"当前路线"（63 行）。统一后：**当前路线 → `PROJECT_CONTEXT.md`/`STATUS.md`；历史复盘 → `docs/RESEARCH_PLAN.md`（或 `docs/research/history/`）**；refactor 旧版归档。
- `docs/EXPERIMENT_PROPOSALS.md`：两处 owner 冲突——`docs/EXPERIMENT_PROPOSALS.md`（四支设计总纲）与 `full_training/docs/EXPERIMENT_PROPOSALS.md`（47 个训练位置/实现级方案，471 行）。建议：`docs/EXPERIMENT_PROPOSALS.md` 为唯一方案总纲（保留 12-14/15 决定与 review-1215），`full_training/docs/EXPERIMENT_PROPOSALS.md` 改名为实现级规格（如 `full_training/docs/IMPLEMENTATION_SPEC.md`）并在两处互链；或并入总纲。`full_training/docs/STATUS.md` 同理，应明确"子项目实现状态"，不得与根 `STATUS.md` 竞争。
- `docs/research/literature/`：gemini 独有且最新（v2.2、12-15/16 更新），应成为 `docs/research/literature/` 唯一文献库；main 旧 `docs/research/literature_202611/` 与 `autonomous_baseline_202612` 属专题调研，保留为 research 子目录并互链，不另建第二套 literature 库。
- `docs/FOUR_BRANCH_RESEARCH.md`：12-13/14 讨论稿，明确"当前方案以 EXPERIMENT_PROPOSALS 为准"，应移入 `docs/research/` 并加"讨论稿/非现行方案"头注。
- `docs/RESEARCH_CHARTER.md`：研究哲学与历史规范存档（12-02 版 §1–9），声明与 AGENTS 冲突以 AGENTS 为准；可保留为 `docs/RESEARCH_CHARTER.md` 或并入 `docs/archive/`，由 `PROJECT_CONTEXT` 链接。
- `docs/ACCEPTANCE.md`、`EXECUTION_LAYER.md`：12-10 一次性重构验收/执行层审查，属审计证据，归 `docs/audits/` 或 `docs/archive/`。
- r03 的 `CONTINUOUS_CAMPAIGN_RUNBOOK`（自动恢复/维护执行）、`SERVER_WORKSPACE_RUNBOOK`（旧服务器目录治理）、`RESOURCE_PREPARATION_20261206`、`EXPERIMENT_IMPLEMENTATION_STANDARD`：前两者为 Codex 阶段运维文档，含与 main 现实不符的目录/路径与"连续自动恢复"机制；建议归 `docs/archive/`（或 `docs/research/history/`），其中 `EXPERIMENT_IMPLEMENTATION_STANDARD` 的"研究设计/匹配对照/可证伪假设"非 Batch6 部分并入 `DEPTH_STANDARD`/AGENTS §3。`SERVER_WORKSPACE_RUNBOOK` 的目录原则若仍适用，改写为 `docs/runbooks/SERVER_WORKSPACE.md` 后再留。
- `docs/GITHUB_SYNC.md`：deepseek 已归档并把同步纪律并入 AGENTS §9；建议统一由 AGENTS §9 承担，`GITHUB_SYNC.md` 归档（或保留为 `docs/runbooks/GITHUB_SYNC.md` 的操作细节，避免两处规则）。

## 4. 冲突、过时与待处置条款清单

| # | 条款/内容 | 位置与证据 | 冲突/问题 | 处置 |
|---|---|---|---|---|
| C1 | 统一 Batch 6、默认 seed 20261101、两轮初筛 | `main/AGENTS.md:36,42`；`main/README.md:20`；`main/HANDOFF.md:7,11,24,303`；`main/EXPERIMENT_MASTER.md:38,68,297`；`r03/AGENTS.md:44`；`r03/docs/EXPERIMENT_IMPLEMENTATION_STANDARD.md:13`；`r03/docs/research/20261205_methods_r04.md:3`；`refactor/README.md:20`；`refactor/docs/RESEARCH_PLAN.md:21` | 与 2026-12-14"完整训练/各支独立/不跨任务强制"及 12-15"单卡 12"直接冲突；与 `refactor/AGENTS.md:42` 自相矛盾 | 新任务不再强制；规则文本更新/退役；历史参数保留在 `EXPERIMENTS.md` 与回执；旧文本入 archive |
| C2 | 论文复现五条缺失 | `refactor/full-training/codex20261213 AGENTS.md` §2 只有两段（作者协议、不套 Batch6/seed、保留日志），无"复现对象须先获同意/同权重双协议/三类分账/硬件适配登记" | 2026-12-10 已警告：删掉"复现须授权"=任何 agent 可自行派发复现（`AGENTS规则差异对照表_20261210.md:79-87`） | **保留 main 五条为底**，并入 deepseek "不同论文协议互不通用/完整复现是长期资产/不重训"（见草案 §4） |
| C3 | CORE 四方向 25/25/20/20 配额 | `r03/AGENTS.md:10`；`r03/docs/EXPERIMENT_MATRIX.md`"四个核心方向的科研投入" | 与 12-14"取消固定组数/数量不设上限"冲突；12-10 已定不采用（`改造计划_20261210.md:149`） | 失效，进 archive；不写入统一 AGENTS |
| C4 | 旧 Windows 路径 `G:/postgraduate/大论文/github_pointcloud/` | `r03/AGENTS.md:70` | 实际为 `D:\大论文`（2026-12-10 缺陷 2） | 删除；路径规则按现行工作区/服务器目录重写 |
| C5 | HANDOFF 当实时状态 + 三表重复 | `main/docs/HANDOFF.md`（391 行/54 节，日期倒序日志）；`:127`=`MASTER:78`=`MATRIX:78`；`r03/HANDOFF.md` 501 行 | 与"STATUS 唯一现在、EXPERIMENTS 唯一总表"冲突；HANDOFF 退化为日志 | HANDOFF 停用为 7 行跳转；日志 → `docs/archive/handoff_log.md`；MASTER/MATRIX → archive，主题行并入 EXPERIMENTS（重复段需去重，不是复制） |
| C6 | 同名 `RESEARCH_PLAN.md` 两种职责 | `refactor/RESEARCH_PLAN.md`（63 行当前路线） vs `full-training/RESEARCH_PLAN.md`（758 行历史复盘） | 同名不同义，跨分支引用会错读 | 当前路线→PROJECT_CONTEXT/STATUS；历史复盘保留 RESEARCH_PLAN；refactor 版归档 |
| C7 | 同名 `EXPERIMENT_PROPOSALS.md` 两代 | `refactor` 95 行（12-11 下一批） vs `full-training` 432 行（12-14/15 四支）；`full_training/docs` 471 行 | 旧版链接仍被引用（新文档头部指向 `871b7fd` 旧版） | 以 `full-training/codex20261213` 为底；旧版 archive；`full_training/docs` 实现级规格改名并互链，避免双 owner |
| C8 | main README 的"当前安排"与"已有观察" | `main/README.md:20-31`；`refactor/README.md` 同 | 仍写"第一波按 Batch 6/seed 20261101""Batch Size 专项等第一波自然结束"；数值表与 EXPERIMENTS/README 职责重叠 | README 重写为入口/摘要；当前状态只留链接；数值表移 EXPERIMENTS |
| C9 | `EXPERIMENT_MASTER` 状态过时 | `main/EXPERIMENT_MASTER.md:9`（"自训10 TTA待回执"，实际 80.62 已完成）、`:27`（Phase4 163/695 旧计数） | 数据陈旧；r03 版已更新到 12-06 | 以 `full-training/docs/EXPERIMENTS.md` 为底合并；MASTER/MATRIX 归档 |
| C10 | 连续队列自动恢复 / Draft PR 交付作为长期机制 | `r03/AGENTS.md:48,87,135,155`；`r03/docs/CONTINUOUS_CAMPAIGN_RUNBOOK.md`；`改造计划_20261210.md:133`（建议砍掉） | 2026-12-10 评审认定是"过度工程化"规则源头之一；与 12-15 授权边界（不自动启动）冲突 | 长期规则不保留自动恢复/自动派发；按需授权的一次性运维记录进 archive；**Draft PR 作为协作/评审通道保留**（PR 要素见草案 §9），但不作为自动合并机制 |
| C11 | 服务器目录/权限细则 | main AGENTS §4（共用锁/双卡短窗/Phase4 维护暂停）；r03 `SERVER_WORKSPACE_RUNBOOK`（`workspace/`）；full-training `full_training/README.md`（`runs/full_training|checkouts|tmp|sync`、`external/`） | 三套目录习惯并存，历史路径不能破坏 | 统一原则写入 AGENTS §6；旧 Phase4 锁/短窗规则随 runbook 归档；`full_training/` 新目录规则保留；迁移前核查引用 |
| C12 | 缺 12-16 最新审计/路线图 | `研究方案与代码实现一致性复核_20261216.md`（本地，未入库）；`gemini/docs/literature/THESIS_IMPROVEMENT_ROADMAP_20261216.md`、`CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md` | 分支内最新分析未进入 main；存在同名/近似本地版本 | 纳入 `docs/audits/` 与 `docs/research/literature/`；由 context/literature 任务核对版本；`EXPERIMENT_PROPOSALS` 引用"两项优先重设计" |
| C13 | 12-15 开放决策未拍板 | `full_training/docs/STATUS.md:138-143` | EMA raw 权重、回填头选模、LitePT/JPT seed、`ptv3_config`/`raw_root` 待用户决定 | 写入 `STATUS.md`"待用户确认"；不擅自决定 |
| C14 | `docs/STATUS.md`（refactor）称 HANDOFF/EXPERIMENT_MATRIX/PROPOSAL_RUNBOOK 均"历史规划" | `refactor/docs/STATUS.md:17` | PROPOSAL_RUNBOOK 等仍在 main/r03 使用，不能一概视为历史 | 运行手册按仍否适用决定保留/归档并加版本声明；不随 deepseek 清单机械照搬 |

## 5. main AGENTS 规则处置映射（保留 / 更新 / 归档）

| main AGENTS 条款 | 处置 | 去向与说明 |
|---|---|---|
| §1 学位论文目标、开放范围、问题—方案分离、创新非首次、DITR 15 维/6 档、8 项深度比较、未证实标"潜在" | **保留**（哲学全文） | 保留于 `docs/RESEARCH_CHARTER.md`（12-02 原文已由 deepseek 存档）并在 AGENTS §1 摘要；细节仍可链接 `docs/research/`；不得丢失 |
| §1 短训与评价、"总体接近强基线时逐类/边界/效率可成贡献、不选择性报告" | **保留** | 并入 AGENTS §1、§5（"短训不能单独否定方向"+"结论用词"） |
| §2 接手前必读、`git pull --ff-only`、按最新任务接续、旧 PID 非实时 | **更新** | 阅读顺序改 `AGENTS→PROJECT_CONTEXT→STATUS→EXPERIMENTS/REPRODUCTION`；"按 HANDOFF 接续"改"按 STATUS/用户最新决定"；"继续"不重规划保留；git 规则并入 §9 |
| §3 论文复现五条（对象须同意、原协议完整复现、同权重双协议、硬件适配登记、三类分账） | **保留** | 全部进入 AGENTS §4；比 deepseek 版更完整，是防"擅自复现"闸门 |
| §3 统一 Batch 6、默认 seed 20261101、两轮初筛 | **退役/归档** | 12-14 决定取代；历史实跑值留在 EXPERIMENTS；旧条款文本进 archive/RESEARCH_CHARTER 历史部分，注明失效 |
| §3 编码前强制门槛、一帧检查/82.48 参照、复用匹配产物、不设时间上限、保留正负、执行 commit、外部参考 | **保留/更新** | 并入 §3；Phase4 维护暂停专属条款随 `PHASE4_MAINTENANCE_RUNBOOK` 归档，通用"不设人为上限/不擅改已批计划"保留 |
| §3 反误删三条硬证据 + 11 维评价 | **保留** | 原样进入 §5 |
| §4 服务器授权、GPU 0/1、`/home/jovyan/zzx/`、共用锁/队列、nohup、恢复、缓存/AMP/BF16/TF32、先查已有实现 | **更新** | 授权条款采用 r03 明确表述（"只有获用户对本次操作授权才访问/操作服务器"）；GPU 0/1 与目录保留；Phase4 专用锁/短窗/维护暂停细节归档到 runbook；缓存/数值语义保留；与 deepseek"最小完整实现"合并 |
| §5 文件职责表 + "禁止重复总表" + 原始回执/未知/null/不覆盖回执 | **更新** | 新表见草案 §8：HANDOFF 退役、MASTER/MATRIX→archive、新增 PROJECT_CONTEXT/DEPTH_STANDARD、EXPERIMENTS/REPRODUCTION 唯一 owner；回执纪律保留 |
| §6 收到回执 6 步 + 实验总结 6 问 + 更新总表/交接 | **保留/更新** | 目标改为 `EXPERIMENTS.md` 主题行/方案 README/`STATUS.md`，跨实验进 `records/analyses/`；6 问原文保留 |
| §7 收尾检查 + 交付格式 | **更新** | 同步目标改"用户指定分支/PR；main 须用户同意"；其余保留；交付格式并入 §12 |
| §8 A/B/C/D 资产分级、权重状态、密集统计轻量 | **保留** | 与 deepseek 权重策略合并（best/resume、不删历史权重、不删唯一断点） |
| §9 GitHub 同步（pull --ff-only、diff check、paths.local、数据/权重/凭据不入 Git、不重复训练） | **更新** | 并入 §9，另加五分支/PR/临时分支卫生/main 保护/禁止未经同意 merge/push；保留不 force push、不 reset --hard |
| （deepseek 新增）方案 12 项、不自动启动、不实现成程序、权重策略、目录命名、代码复用/最小实现、交付 | **保留** | 并入 §2、§3、§6、§7、§12；"历史 B/Phase/EXP 编号不再作新方案主名，但历史名称受保护"保留 |
| （r03 新增）服务器授权、Draft PR、开发测试验收、目录治理、大型中间产物用途原则 | **部分保留** | 服务器授权/测试验收（前向-反向-更新-严格恢复、真实入口）/大型产物用途保留；自动恢复、CORE 配额、G 盘路径、旧 `workspace/` 细则不保留（归档） |

## 6. 文档迁移表（旧 → 新/归档/失效，含链接注意）

| 旧路径/来源 | 新去向 | 处理 | 链接注意 |
|---|---|---|---|
| `docs/HANDOFF.md`（main/gemini 391 行；r03 501 行） | `docs/archive/handoff_log.md`（+ r03 增量并入/单列） + 7 行 `docs/HANDOFF.md` 跳转 STATUS | 停用；不再更新 | 旧文档内 `docs/HANDOFF.md` 链接仍可达；锚点 `#...` 需按合并后的日志重建或注明失效 |
| `docs/EXPERIMENT_MASTER.md`（main 403/r03 431） | 主题内容并入 `docs/EXPERIMENTS.md`；原文 → `docs/archive/EXPERIMENT_MASTER.md` | 归档；唯一 owner = EXPERIMENTS | `EXPERIMENT_MASTER.md#...` 锚点改指 EXPERIMENTS 对应节；维护重定向说明表 |
| `docs/EXPERIMENT_MATRIX.md`（main 536/r03 666） | 状态/路线内容并入 `docs/EXPERIMENTS.md`（或作为 `EXPERIMENTS.md` 的"路线状态"节）；原文 → `docs/archive/EXPERIMENT_MATRIX.md` | 归档；CORE 配额表只作历史 | 同上；r03 区域/VINO/AB 内容进 EXPERIMENTS 历史节或 RESEARCH_PLAN |
| `docs/EXPERIMENTS.md`（refactor 196 / full-training 290） | 保留 `docs/EXPERIMENTS.md`，以 full-training 290 行为底，合并 main/r03 独有主题行与去重口径 | 唯一实验总表 | 旧 `EXPERIMENTS.md` 链接不变；旧 MASTER/MATRIX 链接经重定向 |
| `docs/REPRODUCTION.md`（refactor 42 / full-training 58） | 保留 `docs/REPRODUCTION.md`（58 行版为底） | 唯一复现总表 | 链接不变 |
| `docs/STATUS.md`（refactor 75 / full-training 51 / codex 51） | 保留 `docs/STATUS.md`：只留当下状态、有效决定、边界、待办；历史段移 `RESEARCH_PLAN.md`/`records/analyses/` | 覆盖式；12-14/15 决定与"待用户确认"置顶 | 旧 STATUS 链接不变 |
| `docs/RESEARCH_PLAN.md`（full-training 758 行） | 保留为历史复盘/教训；`refactor` 63 行当前路线内容拆入 `PROJECT_CONTEXT.md`/`STATUS.md`，原文 → archive | 单一职责：历史分析；当前路线不在此 | 章节锚点 `#full-evidence`、`#evidence-1213` 保留 |
| `docs/EXPERIMENT_PROPOSALS.md` | `docs/EXPERIMENT_PROPOSALS.md`（432 行为底，补 12-15 修订与 12-16 审计链接）；`refactor` 95 行 → archive | 唯一方案总纲 | `871b7fd` 旧版链接保留为历史引用 |
| `full_training/docs/EXPERIMENT_PROPOSALS.md`（471 行） | 改名 `full_training/docs/IMPLEMENTATION_SPEC.md`（或并入总纲） | 实现级规格；不与总纲争 owner | 两处互链；`full_training/docs/STATUS.md` 同标"实现状态" |
| `docs/FOUR_BRANCH_RESEARCH.md`（542 行） | `docs/research/four_branch_research.md`（加"讨论稿/非现行方案"头注；源链接改相对路径） | 保留为调研讨论稿 | 原 `docs/FOUR_BRANCH_RESEARCH.md` 可留一行跳转 |
| `docs/RESEARCH_CHARTER.md`（82 行） | 保留 `docs/RESEARCH_CHARTER.md`（研究哲学/历史规范存档，AGENTS 优先） | 归档性保留 | 与 AGENTS §1 的关系写清 |
| `docs/ACCEPTANCE.md`、`docs/EXECUTION_LAYER.md` | `docs/audits/` 或 `docs/archive/`（保留 12-10 日期与"只写不做"状态） | 一次性审计证据 | `docs/archive/` 或 `docs/audits/` 选一，全库统一 |
| `docs/research/literature/`（gemini 121 文件） | 合并为 `docs/research/literature/` 唯一文献库；版本 v2.2 保留 `KB_VERSION`/CHANGELOG | 唯一文献库 | `docs/research/literature_202611/`、`autonomous_baseline_202612/` 保留为专题调研并互链；不得建第二套卡片库 |
| `docs/research/` r03 增量（`20261205_methods_r04`、`20261206_antigravity_mapping`、`claude_continuation_20261204`） | 并入 `docs/research/`（标历史日期）或 `docs/research/history/` | 保留；Batch6/两轮表述加失效注 | 链接改公共相对路径 |
| `docs/CONTINUOUS_CAMPAIGN_RUNBOOK.md`、`docs/SERVER_WORKSPACE_RUNBOOK.md`、`docs/RESOURCE_PREPARATION_20261206.md`（r03） | `docs/archive/`（服务器目录原则若仍用，改写进 `docs/runbooks/SERVER_WORKSPACE.md`） | 归档；自动恢复机制不入长期规则 | 其他文档引用改指 archive 或新 runbook |
| `docs/EXPERIMENT_IMPLEMENTATION_STANDARD.md`（r03） | 非 Batch6/seed 部分并入 `docs/DEPTH_STANDARD.md`；原文 → archive | 合并后归档 | 引用改 DEPTH_STANDARD |
| `docs/GITHUB_SYNC.md`（main/r03） | 规则并入 AGENTS §9；操作细节可保留 `docs/runbooks/GITHUB_SYNC.md` 或 archive | 避免两处规则 | 旧链接重定向 |
| Phase4/旧批次 runbook：`CAMPAIGN_RUNBOOK`、`NEXT_PHASE_EXECUTION_PLAN`、`RESOURCE_EXPERIMENT_RUNBOOK`、`TRAINING_RUNBOOK`、`CODE_COVERAGE_AUDIT`、`CODE_IMPLEMENTATION_ROADMAP`、`BATCH_STUDY_RUNBOOK`、`PHASE4_MAINTENANCE_RUNBOOK`、`EVAL_STUDY_RUNBOOK`、`RECORD_TEMPLATE` | `docs/archive/`（deepseek 已归档前 6 个及 RECORD_TEMPLATE；其余按"是否仍有现行用途"决定） | 历史运行手册；现行入口以 `full_training/README`、`docs/runbooks/` 为准 | `RECORD_TEMPLATE` 归档后回执模板指向 `docs/DEPTH_STANDARD`/新模板 |
| `docs/BASELINE_AND_DATAFLOW.md`、`PTV3_OFFICIAL_PARITY_AUDIT.md`、`DITR_PERFORMANCE_RUNBOOK.md`、`PROPOSAL_RUNBOOK.md`、`RUNBOOK.md` | 暂保留原路径（标"是否现行"）；`RUNBOOK` 若仅历史则 archive | 有引用价值，不轻易移动 | 移动前查链接（literature/records 报告可能引用） |
| `full_training/docs/{BASELINE_PAPER_EVIDENCE_2026,BASELINE_REPRODUCTIONS_2026,EXPERIMENT_EXECUTION_GUIDE,SERVER_BATCH,NEW_BASELINE_QUEUE,STATUS}.md` | 保留在 `full_training/docs/`（自含子项目）；根 `README`/`STATUS`/`EXPERIMENT_PROPOSALS`/`REPRODUCTION` 链接 | 保留；子项目状态标范围 | 根文档引用用相对路径 `full_training/docs/...` |
| 本地 `代码与方案审计/研究方案与代码实现一致性复核_20261216.md` | `docs/audits/RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md`（中文文件名可保留或英文化） | 新增入 main；与 gemini `CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md` 并列；核对版本 | 12-16 审计引用 `2449f40` 链接，入 main 后改指 main 路径/commit |
| `gemini/docs/literature/{CODE_EXPERIMENT_FORENSIC_AUDIT_20261216,THESIS_IMPROVEMENT_ROADMAP_20261216}.md` | 随 literature 合入 `docs/research/literature/`；路线图可另在 `docs/` 链接摘要 | 最新 12-16 分析 | 与本地同名审计核对是否同一 Git blob（literature 任务） |

**目录层面建议**：`docs/` 根只放规范/总表/状态/计划；运行手册进 `docs/runbooks/`；审计进 `docs/audits/`；历史进 `docs/archive/`；专题进 `docs/research/`、`docs/research/literature/`。这与 BRIEFING 目标（`docs/ PROJECT_CONTEXT.md STATUS.md DEPTH_STANDARD.md RESEARCH_PLAN.md EXPERIMENT_PROPOSALS.md EXPERIMENTS.md REPRODUCTION.md literature/ research/ archive/`、根 `audits/`）二选一：**建议审计统一在 `docs/audits/`**（仓库根 `audits/` 亦可，但避免两处），由 lead 统一定夺。

## 7. README / STATUS / EXPERIMENTS / REPRODUCTION 职责建议

- **README.md**（≤40 行）：项目一句话定位 + "从这里接手"（AGENTS → PROJECT_CONTEXT → STATUS → EXPERIMENTS/REPRODUCTION → research/literature → archive）+ 关键结论 3–4 条链接摘要 + 当前有效分支/工作分支说明。**不写**"当前安排"日期流水、不堆结果表、不重复 AGENTS 规则。
- **docs/STATUS.md**（≤60 行，覆盖式）：顶部"有效决定（日期+来源）"（12-09/12-13/12-14/12-15/12-16、开放决策）；"当前边界/未授权事项"；"已核实的关键证据（一行一条，链接 EXPERIMENTS/REPRODUCTION）"；"待办/阻塞"；"仍缺的历史证据"；"服务器记录范围与最新回执时间"。历史流水 → `RESEARCH_PLAN`/`archive`；不写同步操作示例（放 runbook）。
- **docs/EXPERIMENTS.md**（唯一总表）：统计口径与去重规则 → 论文复现索引（链 REPRODUCTION）→ 按研究问题/分支主题行（为什么做/对照/实跑设置/代表结果/限制/下一步/完整记录）→ 12 月批次与历史批次索引（链接 `records/` 与 `RESEARCH_PLAN`）→ 未完成/阻塞 → 已撤回/更正。**不按日期追加流水**；不重复 `RESEARCH_PLAN` 的逐场景分析，只放结论与链接。
- **docs/REPRODUCTION.md**（唯一复现总表）：5 类分账定义 → 当下状态表（作者成绩/作者权重复评/独立训练/官方终评/状态）→ 论文目录 → 尚未开始候选（未批不列入）→ 对比时取哪项 → PTv3/DITR 可复用基准 → 作者日志与项目回执分开。**不把跨协议差值归因于方法**；不因补表重训。
- 交叉关系：`PROJECT_CONTEXT` = 背景/路线/发现/假设/开放问题/证据索引（相对稳定）；`STATUS` = 当下；`EXPERIMENTS` = 实跑证据索引；`REPRODUCTION` = 复现分账；`RESEARCH_PLAN` = 历史复盘；`EXPERIMENT_PROPOSALS` = 待审/已审方案；`DEPTH_STANDARD` = 深度与证据标准；`AGENTS` = 规则。七者互链、互不复制。

## 8. 风险与未核实项

1. **12-16 五分支/PR/临时分支条款**来自清理简报（用户目标），尚未经用户对具体条文的最终确认；草案已显式标注"清理目标/以用户最终批准为准"。四工作分支的最终分支名与基点（`codex`/`deepseek`/`claude`/`gemini` 各自对应哪条历史线）需 lead/用户拍板；本报告只给角色建议。
2. **main 与 r03/gemini 的 `EXPERIMENT_MASTER/MATRIX` 全文未逐行并入**：主题行合并需与 `records` 任务的逐项回执映射对齐；本报告只给责任与迁移方向，不替代 records 的资产清单。
3. **`RESEARCH_CHARTER.md` 位于 `docs/research/` 之外**（deepseek 放 `docs/`），与 BRIEFING 的 `docs/research/` 划分略有出入；建议保留 `docs/RESEARCH_CHARTER.md`，在 `docs/research/` 加指针。
4. **同名审计版本**：`gemini/docs/literature/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md` 与本地 `D:\大论文\代码与方案审计\` 同名文件是否同一 blob、`研究方案与代码实现一致性复核_20261216.md` 与 gemini 材料的关系，待 literature 任务核对；本报告不判定。
5. **12-15 开放决策**（EMA raw 权重、回填头选模、LitePT/JPT seed、`ptv3_config`/`raw_root`）仍待用户；不应在 AGENTS/STATUS 中写成既定。
6. **`2449f40` 非分支头**：12-16 审计引用该提交（`codex20261213` 历史中）；头 `d0b0c09` 仅改 `SERVER_BATCH.md`/`launch_batch.py`，`docs/STATUS.md` 与 `EXPERIMENT_PROPOSALS.md` 与 `2449f40` 相同（已用 `git diff --stat` 核实），链接内容仍有效。
7. **未做的核查**：未逐行 diff main 与 gemini 的 `records/` 与 `docs/research/`（超出本任务；gemini 仅在 main 基础上加 `docs/literature` 与 3 个 commits）；未运行链接检查（移动文档后需统一跑一次相对链接/锚点校验）。

## 9. 建议后续动作（按优先级）

1. lead 审阅并定稿 `cleanup-staging/drafts/AGENTS.md`（尤其 §9 五分支/PR/临时分支与 §8 文档 owner）；合并前同步 `docs/archive/DECISION_LOG.md`（拟建）与 12-14/15/16 决定出处。
2. 按 §6 迁移表重建 `docs/` 目录：先落 `STATUS.md`、`EXPERIMENTS.md`、`REPRODUCTION.md`、`PROJECT_CONTEXT.md`、`DEPTH_STANDARD.md`（context 任务交付），再做归档与重定向；重定向表写入 `docs/archive/MIGRATION_INDEX.md`。
3. 统一 `full_training/` 与根文档 owner：根 `EXPERIMENT_PROPOSALS/STATUS` 为主，子项目 docs 改名/标范围并互链；`full_training/README` 与根 `README` 不重复。
4. 合并 `EXPERIMENT_MASTER/MATRIX` 主题行时与 records 报告对齐；去重段落（HANDOFF:127 等）只保留一份并链回回执。
5. 将 12-16 审计、gemini 路线图/审计纳入 `docs/audits/` 与 `docs/research/literature/`；在 `EXPERIMENT_PROPOSALS` 标注"两项优先重设计"为待审候选。
6. 全部移动完成后跑一次 Markdown 链接/锚点检查，并核对 `README/AGENTS` 在四工作分支初始化后与 `main` 同内容。
7. 待用户确认后再做远端：建五分支、打 archive 标签、删临时/历史分支、关/并 PR——本报告不建议任何未经确认的远端动作。

## 10. 交付物

- 报告：`D:\大论文\cleanup-staging\reports\docs.md`（本文件）
- 统一规范草案：`D:\大论文\cleanup-staging\drafts\AGENTS.md`
- 完成时间：2026-12-16 17:30（Asia/Shanghai）。
