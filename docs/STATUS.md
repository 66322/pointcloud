# STATUS — 当前项目状态

> 只写“现在是什么状态、接下来做什么”。长期背景见 [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)，历史复盘见 [RESEARCH_PLAN.md](RESEARCH_PLAN.md) 与 `records/`，不在此追加流水。
>
> **日期**：2026-12-16。**性质**：项目清理轮状态快照。**本地**已完成核查、备份、整合与文档建设；**当前阶段 = 多 AI 独立复检**：候选版本已推送到临时分支 `cleanup-review-20261216`，并创建 Draft PR #4（→ `main`）供其他 AI 独立复检（[REVIEW_GUIDE.md](archive/REVIEW_GUIDE.md)）。**复检完成并经用户最终授权前**：不更新/合并 `main`、不关闭 PR #1–#3、不删除/重设旧分支、不修改仓库保护、不删备份、不启动服务器训练；远端仍为 19 分支 + 3 个 open draft PR。正式清理计划见 [PROJECT_CLEANUP_REPORT_20261216.md](archive/PROJECT_CLEANUP_REPORT_20261216.md) §14。
>
> **非实时声明**：全部服务器数字来自既有回执与文档记录，不是实时状态。旧 PID、`running`、旧进度、旧回执时间均不代表当前服务器；本轮未访问服务器、未查询 GPU、未收到 12-15 之后的新回执。

## 1. 当前研究阶段

- **阶段**：从“短训探索/机制初筛 + 作者权重复评”转入“**各支独立选择直接基线、按完整周期重跑**”的**待启动/已开发待上机**阶段。
- **已确认的基线事实**：PTv3 自训 50 轮完成（普通验证最佳 78.17 / 10-TTA 终评 80.62 / 作者权重同协议 80.31）；DITR 作者权重本机复评 82.48；DITR 独立全程 D0 **尚未完成**（仅 12-15 三更新/两验证帧探针）；历史 95 次完成训练中 94 次为 2/6/10 轮短训，只作线索。
- **代码**：四支完整训练实现与 R01–R08/A01 新基线队列代码已在 `full_training/`；整理后 `main` 以 `codex20261213@d0b0c09` 为基线并合入 `main@5e0092f`、`deepseek/full-training`、`gemini` 与本地 3 个未推送提交（`7283ca2`、`42036cd`、`839b0ec`）；**尚无完整周期新结果**。
- **用户边界**：正式训练/排队/服务器操作由用户执行；新实验按 [EXPERIMENT_PROPOSALS.md](EXPERIMENT_PROPOSALS.md) 与 [full_training/docs/EXPERIMENT_PROPOSALS.md](../full_training/docs/EXPERIMENT_PROPOSALS.md) 审核后推进。
- **多 AI 独立复检（2026-12-16 用户决定）**：执行 AI 不能仅凭自身检查认定重要任务完成；重要成果须由另一 AI 基于实际证据独立复检，用户决定是否合入。当前清理候选正处此阶段；复检通过不等于自动合入（[AGENTS.md](../AGENTS.md) §2.1）。

## 2. 当前可用版本与入口

| 版本/资产 | 位置 | 说明 |
|---|---|---|
| 整理候选 `cleanup-review-20261216` | 临时审查分支（Draft PR #4 → `main`）；初始候选 `61524e1`，本文件所在提交为最新候选 tip（完整 SHA 见 PR #4 head 与执行汇报）；本地基线标签 `baseline/post-cleanup-20261216` | 候选版本内容：`experiments/`、`full_training/`、`reproduction/`、`docs/{EXPERIMENTS,REPRODUCTION,RESEARCH_PLAN,EXPERIMENT_PROPOSALS,PROJECT_CONTEXT,DEPTH_STANDARD,STATUS}.md`、`docs/literature/`、`docs/audits/`、`docs/archive/`、`records/`、`configs/`、`pointcloud_lab/`。**远端 `main` 尚未更新**（仍为 `5e0092f`）；候选不是最终五分支。 |
| 历史分支归档 | 本地标签 `archive/pre-cleanup-20261216/<branch>`（19 个，指向 2026-12-16 16:40 核实的原分支完整 SHA）；备份 `D:\大论文\pointcloud-backup-20261216\` | 19 个旧远端分支的提交/资产全部可恢复；标签**尚未 push**。映射见 [BRANCH_ARCHIVE_INDEX.md](archive/BRANCH_ARCHIVE_INDEX.md)。 |
| `codex20261213` | `d0b0c09`（已合入 main） | 原 ahead 90 / behind 1；含 `deepseek/refactor` 全部 + 8 共享 + 13 独有；其 `full_training/` 为 12-15 最新整合版。 |
| `deepseek/full-training` | `e0406ca`（已合入；内容以 codex 更新版为准） | 原 ahead 84 / behind 1；7 个 12-15 独有提交的内容已由 codex `49ec79e` 整合并经后续修复。 |
| `deepseek/refactor` | `a4a3a11`（被 codex20261213 包含） | `experiments/`、`reproduction/`、`docs/STATUS|EXPERIMENTS|REPRODUCTION` 体系的起点。 |
| `gemini` | `4fa9a01`（已合入；`docs/literature/` 整体进入 main） | v2.2 文献库 + B01–B03 + 24 张卡 + 6 综合报告。 |
| `r01/r02/r03` | `bb47f39` / `a08b953` / `b98446e`（归档标签） | PR #1/#2/#3 均 open draft、无评论/审查；未整支合并；研究文档/配置/分析已并入，独有代码以 tag 保存；**目前保留开放供独立复检对照**；最终按 superseded 关闭（用户已定原则），待复检与最终授权后执行。 |
| `redesign-impl` / `redesign-mech` | `9c08646` / `0c2fc36`（归档标签） | 12-11/12-13 回执的 provenance（`9c08646`）；`IMPLEMENTATION.md`、`DECEMBER_TASK_IDS.txt`、更新版 README 已并入；独有代码以 tag 保存。 |
| `recovery/*` | `1dd9cb9` / `2b2fb4b`（归档标签） | Claude 工作区恢复/补丁归档；本地未提交补丁见备份与恢复报告。 |
| `survey/*`（7 个） | 归档标签 | 全为旧 main 祖先，内容已全部在 main。 |
| 本地备份 | `D:\大论文\pointcloud-backup-20261216\` | mirror（19 分支 + 归档标签 + PR refs）、3 个 bundle、本地 `.git`/未同步资产/分析文档 tar；校验清单 `manifest/`；验证记录见 §5 与 `docs/archive/PROJECT_CLEANUP_REPORT_20261216.md` §2。 |

> 明显过期、勿当现状：旧 `main@5e0092f:docs/HANDOFF.md`（停用，历史已归档为 `docs/archive/handoff_log.md`）；`docs/archive/EXPERIMENT_MASTER.md` / `EXPERIMENT_MATRIX.md`（12-05 版，仅历史）；`docs/archive/r03/` 下 r03 12-06 版旧总表；`deepseek/refactor@a4a3a11:docs/STATUS.md`（12-11 观察）。以本文、`docs/EXPERIMENTS.md`、`docs/REPRODUCTION.md`、`docs/EXPERIMENT_PROPOSALS.md` 与最新回执为准。

## 3. 最新服务器证据观察时间与来源

| 证据 | 观察/提交时间（北京时间） | 来源 | 能支持什么 |
|---|---|---|---|
| 旧 main 最新归档回执 | 2026-12-11 15:02 | `5e0092f:records/server_uploads/`（已合入 main） | 截至该时的 Phase 4/5、连续窗口、作者权重复评与自训结果；234 项正式评测 |
| 12-13 补件（129 队列） | 2026-12-13 22:06（UTC 目录 `20261213_140602_220858_UTC`） | 用户提交 `55339d4`；`records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/` | 129 项全部终态：完成 103（30 训/73 评）、blocked 23、reused 3、failed 0；30 训=136 模型轮、31,915 条抽样损失；无逐轮验证 mIoU/实测 LR |
| 12-13 汇总分析 | 2026-12-13/14 | `records/analyses/redesign_20261213_{evaluations,comparisons,epochs}.csv`、`camera_coverage_effects_20261213.csv`、`branch_class_effects_20261213.csv`、`evaluation_evidence_20261214.csv`（288 条）、`author_training_curves_20261214.csv`（作者 50 轮曲线） | 配对/留一敏感性、逐类、覆盖与视角重算；全部为既有回执复算；作者曲线非项目实测 |
| 12-15 H800 单卡探针 | 2026-12-15 | `full_training/docs/STATUS.md`；提交 `699587d`、`b35b7f1`；服务器运行目录 `full_training/runs/ditr_pair.2zdNxDBi` | D0 与 F0 各 3/3 更新、2 验证帧，CE 2.7394/2.7462，训练峰值显存 27.92/27.72 GiB，约 265 s（含启动）；**仅运行探针，非精度结果；`probe.json` 未回传** |
| 12-15 资产/队列 | 2026-12-15 | `full_training/docs/SERVER_BATCH.md`、`STATUS.md`；提交 `2449f40`、`d0b0c09` | 服务器返回 `DINO ready 1024`；已排队匹配的单次 DITR 基线评测；资产准备脚本与后台下载流程；**无新训练完成回执归档** |
| 新基线队列 | 12-15 前 | `full_training/docs/NEW_BASELINE_QUEUE.md`、`BASELINE_REPRODUCTIONS_2026.md` | R01–R08/A01 均未核到完训回执（15 默认/21 展开训练阶段，均为待审/未实跑）；服务器可能有未同步结果（先查 `litept_repro` 旧运行） |

**结论**：截至 2026-12-16 本轮结束，**没有可证实的新完整周期训练结果**；D0/F0 是否已正式开跑、跑了几轮、R01–R08 是否有结果，均**待核实**（需用户回传或新回执）。不把 12-15 三更新探针写成训练结果。

## 4. 本轮清理任务（2026-12-16）

**本地已完成**：
1. 只读核查：7 个专项并行——r01/r02/r03 + redesign + PR #1–#3；deepseek refactor/full-training/codex20261213 + 本地未推送；实验/记录/复现资产；文献资产；文档体系与 AGENTS；recovery/本地脏工作区/unreachable/外部依赖；长期上下文与标准文档。
2. 备份与恢复验证：远端 19 分支镜像 + archive 标签 + PR refs、3 个 bundle、本地 `.git`/未同步资产/分析文档；fsck、bundle verify、独立目录恢复、关键文件读取、patch apply、unreachable 抽检全部通过。
3. 整合：在独立本地 worktree `cleanup/integration-20261216` 以 `main@5e0092f` 为历史基础，合入 `codex20261213`、`deepseek/full-training`、`gemini`，cherry-pick 本地 3 个未推送提交；补齐 r03/redesign 的研究文档/配置/分析/记录与本地 12-16 审计；重建统一文档体系与归档索引。
4. 报告：`docs/archive/PROJECT_CLEANUP_REPORT_20261216.md`、`BRANCH_ARCHIVE_INDEX.md`、`ASSET_MIGRATION_INDEX.csv`、`PR_HISTORY.md`、`DECISION_LOG.md`、`R03_REDESIGN_SOURCE_INDEX.md`、`MIGRATION_INDEX.md`；7 份专项报告与明细 CSV 在 `docs/archive/audits/20261216/`。
5. **复检准备**：2026-12-16 18:25 复核远端未变化（19 分支 SHA 与清理前清单一致、0 tag、3 个 open draft PR、无新 PR/评论）；核实候选（初始 `61524e1`）覆盖清理前远端资产：`main`/`gemini`/`codex20261213`/`deepseek/*`/7 个 `survey/*` 为祖先；r01/r02/r03/redesign/recovery 的 **docs/configs/records 缺失数 = 0**，仅旧 `pointcloud_lab/scripts/tests` 代码由归档标签保存；补丁另存 `docs/archive/r03/patches/`。已推送临时分支 `cleanup-review-20261216` 并创建 Draft PR #4；新增 `docs/archive/REVIEW_GUIDE.md` 与 AGENTS §2.1 多 AI 独立复检原则。

**当前只执行了授权动作**：创建并推送临时审查分支 `cleanup-review-20261216`、创建 Draft PR #4、追加复检文档。**未更新/合并 main、未关闭/合并 PR #1–#3、未删除/重设旧分支、未修改仓库权限/protection、未删备份、未启动服务器训练**。正式远端清理见 §8 第 6 项与清理报告 §14，须待独立复检与用户最终授权。

## 5. 已完成（本地，截至本轮）

- 远端分支/PR/协作者/保护状态核查（19 分支、3 个 open draft PR、无 tag/ruleset、仅 collaborator 66322）；分支图（290 commits、独有提交与包含关系）；`r03` 执行 provenance（`9c08646`）与 PR 依赖链核实。
- 备份与验证：`mirror/pointcloud.git`（19 分支 + `archive/pre-cleanup-20261216/<branch>` 标签 + `refs/pull/*`）、3 个 bundle（remote/local/unpushed）、本地 `.git` tar、未提交补丁/文件、根目录分析文档；恢复验证全部通过（见清理报告 §2）。
- 本地整合：`main@5e0092f` + `codex20261213` + `deepseek/full-training` + `gemini` + 本地 3 提交，无 main 历史重写；冲突仅 `full_training/` 19 文件，按 codex 更新版解决，full-training 7 个独有提交内容已确认由 codex 整合版覆盖。
- 资产补齐：r03/redesign 独有记录 6 文件 + 2 份更新 README + 更新版 `experiment_code_coverage.csv`；r03 研究文档 3 份；redesign `IMPLEMENTATION.md`/`DECEMBER_TASK_IDS.txt`/README；r03/redesign 历史配置 17 个；本地 12-16 复核与 144 项审查；r03/redesign 旧文档与 runbook 归档。
- 文档体系：统一 `AGENTS.md`、`README.md`、`docs/PROJECT_CONTEXT.md`、`STATUS.md`、`DEPTH_STANDARD.md`、`EXPERIMENTS.md`、`REPRODUCTION.md`、`docs/literature/`、`docs/audits/`、`docs/archive/`；`HANDOFF` 停用为跳转；`EXPERIMENT_MASTER/MATRIX` 归档；旧链接迁移说明。
- 核查与轻量验证：Python 语法/轻量测试/文献校验/链接检查/敏感文件检查结果见清理报告 §12–§13；未启动训练、未访问服务器。

## 6. 未完成 / 待办

- **独立复检（当前阶段）**：其他 AI 按 [REVIEW_GUIDE.md](archive/REVIEW_GUIDE.md) 对 `cleanup-review-20261216` / Draft PR #4 做基于实际证据的独立复检；执行 AI 逐项回应/修复并留档；形成复检结论（阻断/建议/已核实/无法核实）后交用户。**未经用户进一步确认，不执行正式远端清理。**
- **正式远端清理（待复检 + 用户最终授权）**：推送归档标签 → 更新 `main`（快进/正常合并，不 force）→ 推送 `baseline/post-cleanup-20261216` → 关闭 PR #1–#3 并写明替代映射 → 删除旧分支（含 `cleanup-review-20261216` 与 19 个旧分支；先处理 `codex/*`/`deepseek/*` 命名空间）→ 创建/初始化 `codex`/`gemini`/`deepseek`/`claude` 指向整理后 main → 配置 main 保护（用户已选 `enforce_admins=true`；本轮未改）。详见清理报告 §14–§15。
- **科研数据缺口**（不重训补表）：`184→129` 计划差额（需服务器侧清单）；PTv3 自训第 2/6/10/20/最佳轮日志；12 月短训逐轮验证与实测 LR；旧运行环境未提交差异（`lab_git=c0cdabe`）；28/73 评测无场景矩阵；DITR 82.48 的 TTA 数；R01 采集器漏行、R08 损失解析（已由 codex 修复，仍需从原日志重采）；H800 探针 `probe.json` 原件；服务器 `litept_repro` 旧运行盘点。
- **科研**：所有完整周期实验（D0、LitePT-S、E/U、F、F-Spatial、图像频率/上采样、对应、教师、跨库）尚未开始或结果未回传。
- **治理**：`codex`/`gemini`/`deepseek`/`claude` 工作分支初始化后，各 AI 需按 `AGENTS.md` §9 执行；`docs/literature/` 的 README/VALIDATION/CHANGELOG 陈旧文案、B03 patches（13+2）待用户批准；`COVERAGE.csv` 状态更新待决定。

## 7. 已确认决定（现行有效）

- **2026-12-14**：两张 H100、时间与方案数量不设上限；四支各选直接基线；沿各自完整轮次或步数，组内种子一致；撤回第 6/10 轮收尾；每轮保留损失、实测 LR、验证 mIoU、类别错误（`docs/EXPERIMENT_PROPOSALS.md`、`AGENTS.md`）。
- **2026-12-15**：复用 `codex20261213`，新增只放 `full_training/`；用户手动服务器实测；不自动正式训练/排队/删历史权重；DITR 单卡 12 先试、作者双卡各 6 保留为来源；D0/F0/F 直接比较同布局。
- **2026-12-16（清理轮）**：本地只读核查/备份/整合/文档整理；不经用户确认不 push、不改远端分支/PR/设置、不关闭 PR、不访问服务器、不启动训练/删权重日志；整理后远端只保留 `main/codex/gemini/deepseek/claude`，四工作分支初始化时与整理后 main 同提交；main 为唯一正式科研资产与知识来源；重要方案/设置调整先经用户确认。决定原文与来源见 [DECISION_LOG.md](archive/DECISION_LOG.md) 与 [PROJECT_CLEANUP_REPORT_20261216.md](archive/PROJECT_CLEANUP_REPORT_20261216.md)。
- 长期原则见 `AGENTS.md` 与 [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) §2、§14。

## 8. 待用户审核的计划（未获批准前不实现/不启动）

1. **完整周期四支方案**：`docs/EXPERIMENT_PROPOSALS.md`（12-14 版）与 `full_training/docs/EXPERIMENT_PROPOSALS.md`（12-15 修订，实现级规格）——待用户逐项确认上机范围与对照。
2. **新基线复现队列 R01–R08/A01**：`full_training/docs/NEW_BASELINE_QUEUE.md`、`BASELINE_REPRODUCTIONS_2026.md`——LitePT-S、RangeRet、D0 优先；`BASELINE_PAPER_EVIDENCE_2026.md` 为论文数据；均**未实跑**。
3. **本地一致性复核的两项优先重设计**：① 图像频率受控差异（同层/同分辨率、内容自适应核 vs 固定核、深度边界阻断、同初始化 `x+βR`）；② 融合“注入后 3D 空间传播”对照（逐点臂 vs 空间臂，链路/容量/曝光匹配）——见 `docs/audits/RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md`。
4. **gemini 路线图 / 144 项审查的候选动作**：`docs/audits/THESIS_IMPROVEMENT_ROADMAP_20261216.md`、`docs/audits/点云144项实验审查与排程_20261216.md`。**注意**：路线图中单 seed/Batch6/2ep 微调等操作建议早于 12-14 决定，已不适用；零训练诊断（D-1 bootstrap、M0 安慰剂、CORR-UPC-0、A01 补评）可作候选，须按 12-14 后规则重写后提交。
5. **开放决策**（`full_training/docs/STATUS.md`）：EMA `model_best_raw.pth` 终评后是否删；回填头选模用普通验证还是原始点；LitePT-S/JPT 作者实跑 seed 缺失时用官方入口自动 seed；开跑前核对服务器 `ptv3_config` 与历史占据 `raw_root`；`server_paths.json` 待填资源键。
6. **清理轮远端处置**：当前先做独立复检（Draft PR #4）；复检与修复完成、用户最终授权后再执行正式清理（清理报告 §14）。用户已明确：PR #1–#3 最终按 superseded 关闭，但**现在不关闭、不删对应分支**；main 保护采用 `enforce_admins=true`（待正式阶段执行）。
7. **文献 B03 patches**：13 条 INDEX + 2 条 CANDIDATES 升级待用户逐条批准；`COVERAGE.csv` 状态是否更新待决定。

## 9. 真实阻塞与风险

- **服务器无授权/无实时核验**：本轮不能访问服务器；D0/F0 是否正式开跑、新基线是否有未同步结果、GPU 占用与磁盘/资产状态均未知。
- **资产与依赖**：新基线所需外部资源/环境未齐——PointCNN++（编译环境、MSC 数据、梯度累积）、RangeViM（Mamba CUDA）、GeoID（MinkowskiEngine）、VINO（CUDA 12.6 vs 现 cu12.4）、Utonia（官方预训练权重与预处理）、nuScenes-C、SemanticSTF 约 7 GB、SemanticKITTI；`server_paths.json` 待填；`litept_repro` 旧运行未盘点。
- **DITR 正式训练前置**：`DINO ready 1024` 已由 12-15 探针确认；但正式实验范围/对照与开跑待用户确认；作者权重 82.48 的 TTA 数未定，影响复现表口径。
- **归因风险**：E 合改两因素；F0 两因素；b1 混协议；M1 增强/一致性；F 端部修正 vs 空间传播；重跑前不得用短训定论。
- **历史执行 provenance**：12-13 回执指向 `9c08646` + `lab_git=c0cdabe` dirty，差异未上传；新 main 不能声称逐行复现 12-13 结果；`9c08646`/`b98446e` 归档标签必须保留。
- **未同步数据**：`c0cdabe` 工作区差异、H800 探针原件、PTv3 阶段日志、184 计划清单不在仓库；只能待用户只读回传，不伪造、不重训补表。
- **远端执行风险**：分支命名空间冲突（`codex/*`、`deepseek/*` 旧分支存在时不能建 `codex`/`deepseek`）；需按清理报告顺序：推标签 → 更新 main → 关 PR → 删旧分支 → 建五分支；先复查远端 SHA 未变化，检测并发修改。
- **本地未同步残留**：`github_claude/pointcloud` 6 个未提交修改、11 个 unreachable commits、redesign 4 个未跟踪文件仅存在于本地备份/归档；已记录去向，不再作为远端分支状态。

## 10. 下一步科研动作（建议顺序；均待用户确认/授权）

1. **零 GPU/低风险（可先做，仍待用户点头）**：修 R01/R08 采集器并从原日志重采；盘点服务器 `litept_repro` 旧运行；取回服务器计划清单核对 `184→129`；补 DITR 82.48 的 TTA 数证据（先查原记录，必要时同权重补缺评测）；把 `records/analyses/` 口径与 `docs/EXPERIMENTS.md`/`REPRODUCTION.md` 对齐。
2. **完整周期首批（按用户选择）**：D0 独立 50 轮（含 `D0-eval` 10-TTA 与 `D0-eval-single` 单次）+ F0 四组（或先 E/U 纯点线）——对应 12-15 已排队任务；LitePT-S 50 轮复现（R01）待立项批准；RangeRet 作 SemanticKITTI 次级。
3. **机制裁决**：F-MLP vs F-Spatial（自适应 3D 空间传播）；频率受控对照（内容自适应核/深度边界阻断，先 A01 离线与同槽对照）；对应 §5.3 接入 DITR；图像教师 T1–T3；M1 扩展多退化一致性（作候选）。
4. **收尾扩展**：LitePT-S/S* 的多模态解码器角色检验；跨库（SK/STF）与双侧可靠性；PointCNN++ 浅层替换；再按证据决定是否组合成论文主网络。
5. **清理收尾**：其他 AI 独立复检 Draft PR #4 → 执行 AI 回应/修复 → 用户最终授权 → 执行远端五分支清理 / 关闭旧 PR / 删旧分支 / 配置保护 → 各 AI 从新 main 工作分支启动 → 再启动新周期实验。

## 11. 现在不做什么

- 未获用户明确授权：不访问/操作服务器，不启动训练/排队/停止进程，不删权重/日志/回执。
- 当前除已授权的审查分支/PR/复检文档外：不 push 到其他分支、不改远端旧分支/PR/设置、不关闭 PR #1–#3、不合并/更新 main、不删除旧分支、不改 main 保护、不做破坏性 Git 操作。
- 不把执行者自查/测试通过当作最终验收；不把"复检通过"当作"用户已批准合入"。
- 不把短训成绩与 50 轮/作者权重复评混排；不把 12-15 探针写成结果；不把 12-11/12-13 回执当实时；不把 R01–R08/A01 写成已复现。
- 不为补历史表格重训；不重复已完成且匹配的复现；不新建审批/资格系统；不把 mock/占位目录当可运行实验。

## 12. 文档入口

- 长期上下文：[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) · 深度与训练分析标准：[DEPTH_STANDARD.md](DEPTH_STANDARD.md) · 规则：[../AGENTS.md](../AGENTS.md) · 简介：[../README.md](../README.md)
- 实验/复现：[EXPERIMENTS.md](EXPERIMENTS.md) · [REPRODUCTION.md](REPRODUCTION.md) · [RESEARCH_PLAN.md](RESEARCH_PLAN.md) · [EXPERIMENT_PROPOSALS.md](EXPERIMENT_PROPOSALS.md) · [full_training/](../full_training/)
- 文献：[literature/README.md](literature/README.md) · 审计：[audits/README.md](audits/README.md) · 专题研究：`research/` · 历史与归档：[archive/README.md](archive/README.md) · 原始记录：[../records/](../records/)
- 清理：[PROJECT_CLEANUP_REPORT_20261216.md](archive/PROJECT_CLEANUP_REPORT_20261216.md) · [BRANCH_ARCHIVE_INDEX.md](archive/BRANCH_ARCHIVE_INDEX.md) · [PR_HISTORY.md](archive/PR_HISTORY.md) · [ASSET_MIGRATION_INDEX.csv](archive/ASSET_MIGRATION_INDEX.csv)
- 独立复检：[REVIEW_GUIDE.md](archive/REVIEW_GUIDE.md) · [Draft PR #4](https://github.com/66322/pointcloud/pull/4) · 分支 `cleanup-review-20261216`
