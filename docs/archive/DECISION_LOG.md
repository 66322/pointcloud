# DECISION_LOG — 用户决定与来源

> 只记录**长期有效或改变研究方向的用户明确决定**及其原文/来源；不是聊天记录，也不是操作流水。最新决定优先于旧文档；新决定请追加在文末并注明日期、来源（提交/文件/行号）。当前状态见 [../STATUS.md](../STATUS.md)，长期上下文见 [../PROJECT_CONTEXT.md](../PROJECT_CONTEXT.md)。

| 日期 | 决定 | 原文/要点 | 来源（合并前版本） |
|---|---|---|---|
| 2026-12-02 | 研究范围开放、反误删、11 维评价、DITR 15 环节/6 档贡献层次；不预锁 DITR/开题网络；未证实只标“潜在研究贡献” | “不得以‘研究问题是否首次提出’‘是否已有相似论文/跨领域技术’或‘非从零原创’作为唯一创新标准或淘汰依据”；“2 epoch 仅作机制初筛，不能单凭短训负结果淘汰候选” | `main@5e0092f:AGENTS.md` §1、§3（原文保留于 [../RESEARCH_CHARTER.md](../RESEARCH_CHARTER.md)，历史归档见 [handoff_log.md](handoff_log.md)） |
| 2026-12-05 | 论文复现独立成体系：复现对象先经用户同意；作者协议完整复现；三类分账；同权重双协议按需；硬件适配登记 | “仅关键基线或效果突出且有明确科研比较价值的论文考虑完整复现，新增对象先与用户讨论并获同意”；“不同论文的协议互不通用；不把内部历史 Batch 6 / Seed 20261101 强加给论文复现” | `main@5e0092f:docs/HANDOFF.md`（12-05；现归档 [handoff_log.md](handoff_log.md)）；`AGENTS.md` §4 保留并扩展 |
| 2026-12-09 | 复用已有基线、按作者设置复现；不再铺开末端小模块 | “12 月 9 日用户要求复用已有基线、按作者设置复现” | `codex20261213@d0b0c09:docs/STATUS.md`（“决定来源”） |
| 2026-12-10 | 编排定案 B（单一执行入口）；运维 CLI 保留；不采用 CORE 固定配额；不建议自动恢复/连续队列机制长期化 | “编排 A/B → 已定 B”；“`maintenance_defer`/`preflight`/`receipt_index` 均不删”；“不采用 CORE 配额” | `docs/archive/audits/20261210/改造计划_20261210.md`、`AGENTS规则差异对照表_20261210.md`；`deepseek/refactor@a4a3a11:docs/EXECUTION_LAYER.md`（现归档 [audits/20261210/EXECUTION_LAYER_20261210.md](audits/20261210/EXECUTION_LAYER_20261210.md)） |
| 2026-12-13 | **AI 不得自行更换对照**；四支研究讨论稿成形；保留/暂缓以证据为准 | “12 月 13 日明确 AI 不得自行更换对照” | `codex20261213@d0b0c09:docs/STATUS.md`、`docs/FOUR_BRANCH_RESEARCH.md`、`docs/RESEARCH_PLAN.md` §23 |
| 2026-12-14 | **完整训练 + 四支独立**：两张 H100、时间与方案数量不设上限；点云可独立对点云；图像/几何对应/融合各选相应直接基线；沿各自完整轮次或步数、组内种子一致；**撤回第 6 或第 10 轮收尾的提议**；每轮保留损失、实测学习率、验证 mIoU 和类别错误（非分割任务记对应主指标） | “2026-12-14 用户决定，新训练按所选直接基线完成全部轮次或步数。自定义任务单独审定完整周期。第 2、6、10 轮只作过程观察，禁止以短训排名提前筛选。”；“点云可独立对点云，比图像、几何对应、融合时各选相应任务的直接基线”；“沿各自完整轮次或步数，组内种子保持一致”；“撤回第 6 或第 10 轮收尾的提议” | 首次落入 `f134259`（2026-12-14）；`deepseek/full-training@e0406ca:docs/STATUS.md`、`AGENTS.md`；`codex20261213@d0b0c09:docs/STATUS.md`、`docs/EXPERIMENT_PROPOSALS.md` |
| 2026-12-14 起 | **Batch Size 与 Seed 不再跨任务强制统一**；历史 Batch 6/20261101 只作历史实际配置；协议来源只认“续做历史实验查该批实际设置 / 沿论文基线改进查该论文复现配置” | “项目没有全局统一 Batch/Epoch/Seed/LR/优化器/协议”；“历史 20261101 没有跨组通用含义”；“不得用最近一次任务或日期给新组分配参数” | `deepseek/refactor@a4a3a11:AGENTS.md`；`deepseek/full-training@e0406ca:AGENTS.md`、`docs/STATUS.md`；`codex20261213@d0b0c09:docs/EXPERIMENT_PROPOSALS.md` §2.1 |
| 2026-12-15 | **硬件适配**：DITR 按显卡实际能力适配卡数/批量，nuScenes 先单卡试 12，另一卡可独立开发验证；作者双卡各 6 保留为来源与可选布局；D0/F0/F 直接比较保持同一布局 | “DITR 根据显卡实际能力适配卡数与批量。nuScenes 先单卡试 12……作者双卡各 6 保留为来源与可选布局。D0、F0、F 直接比较时保持同一布局。” | `codex20261213@d0b0c09:full_training/docs/STATUS.md`（“12 月 15 日硬件决定”）；`9dfcff9` |
| 2026-12-15 | **授权边界**：复用已有 `codex20261213` 分支，新增内容只放 `full_training/`；由用户手动在服务器实测；不启动正式训练、不排队、不删历史权重 | “开发与单卡适配。用户要求复用已有 `codex20261213` 分支，新增内容只放在 `full_training/`。由用户手动在服务器实测，不启动正式训练、不排队、不删历史权重。” | `codex20261213@d0b0c09:full_training/docs/STATUS.md`（“授权边界”） |
| 2026-12-15 | 新基线复现补充：第一批优先审核 nuScenes 的 LitePT-S、SemanticKITTI 的 RangeRet；基线保留作者协议，卡数和批量随硬件调整 | “第一批优先审核 nuScenes 的 LitePT-S、SemanticKITTI 的 RangeRet……基线保留作者协议，卡数和批量随硬件调整。” | `codex20261213@d0b0c09:full_training/docs/STATUS.md`、`BASELINE_REPRODUCTIONS_2026.md` |
| 2026-12-16 | **项目清理/治理目标**：本地先核查、备份、整合；正式远端操作前集中审核；最终远端只保留 `main`、`codex`、`gemini`、`deepseek`、`claude`；四工作分支初始化时与整理后 main 同提交；main 为唯一正式科研资产与知识来源；历史分支以 `archive/pre-cleanup-20261216/<branch>` 标签与备份保留；各 AI 只在自己的工作分支工作，未经用户明确同意不得合入 main | 本次清理任务说明（见 [PROJECT_CLEANUP_REPORT_20261216.md](PROJECT_CLEANUP_REPORT_20261216.md) 与 [../STATUS.md](../STATUS.md) §4、§8） | 2026-12-16 用户任务说明；本轮本地执行依据 |
| 2026-12-16 | 清理轮本地整合完成（不改变科研设置）：`codex20261213` + `deepseek/full-training` + `gemini` + 本地 3 个未推送提交合入整理后 main；`r01/r02/r03/redesign-*` 文档/配置/分析并入、代码以 tag 保存；12-04 Claude 恢复补丁 5 文件回补（使 main 文档与实现一致）；本地新审计/144 项审查纳入 `docs/audits/` | 详见 [PROJECT_CLEANUP_REPORT_20261216.md](PROJECT_CLEANUP_REPORT_20261216.md) §5–§9 | 2026-12-16 清理整合提交（`baseline/post-cleanup-20261216`） |
| 2026-12-16 18:25 | **新增独立审查阶段 + 多 AI 独立复检原则**：不直接执行正式远端清理；候选推送临时分支 `cleanup-review-20261216`、开 Draft PR #4 → `main` 供其他 AI 独立复检；**复检期间**禁止更新/合并 main、关闭 PR #1–#3、删除/重设旧分支、改权限/main 保护、删备份、启动服务器训练；原 19 分支与 3 PR 保留对照；临时审查分支不属于最终五分支，复检/修复/正式整合后删除；**以后重要科研任务必须多 AI 独立复检**——执行 AI 不能仅凭自身检查认定任务完成；其他 AI 基于实际证据复检；用户决定是否合入 main；复检通过不等于自动合入 | 用户 2026-12-16 18:25 指示：①创建临时审查分支并推候选；②创建 Draft PR；③确保报告/索引/PR 方案/备份验证/上下文文档/代码可经审查分支访问；④提供链接与候选 SHA；⑤把多 AI 独立复检纳入 AGENTS 及相关文档；禁止项见左栏；原 PR 最终仍按 superseded 关闭（待复检后）；main 保护最终 `enforce_admins=true`（待正式阶段） | 写入 [../STATUS.md](../STATUS.md)、[REVIEW_GUIDE.md](REVIEW_GUIDE.md)、[../../../AGENTS.md](../../AGENTS.md) §2.1、[../PROJECT_CONTEXT.md](../PROJECT_CONTEXT.md) §2/§14、[PR_HISTORY.md](PR_HISTORY.md)、[PROJECT_CLEANUP_REPORT_20261216.md](PROJECT_CLEANUP_REPORT_20261216.md)；Draft PR #4 |

## 仍待用户拍板（不要当作已决定）

- 清理后远端执行顺序与最终五分支（见 [PROJECT_CLEANUP_REPORT_20261216.md](PROJECT_CLEANUP_REPORT_20261216.md) §14）。
- **独立复检结论与正式清理授权**：Draft PR #4 复检（阻断/建议/已核实/无法核实）完成后，由用户决定是否进入正式清理（推归档标签、更新 main、关闭 PR #1–#3、删旧分支、初始化五分支、配置保护）。
- 完整周期四支方案的具体上机范围与对照（`docs/EXPERIMENT_PROPOSALS.md`、`full_training/docs/EXPERIMENT_PROPOSALS.md`）。
- 新基线 R01–R08/A01 的立项批准与优先级（`full_training/docs/NEW_BASELINE_QUEUE.md`）。
- 12-16 一致性复核的两项优先重设计（图像频率受控对照、融合空间注入后传播对照）。
- 12-15 开放决策：EMA `model_best_raw.pth` 去留；回填头选模；LitePT-S/JPT seed；`ptv3_config`/`raw_root` 核对；`server_paths.json` 资源键。
- 文献 B03 patches（13+2）是否合并进 INDEX/CANDIDATES；`COVERAGE.csv` 状态是否更新。
- 历史归档标签是否推送到远端（当前只在本地备份/镜像）；本报告建议推送以便删分支后可追溯。
