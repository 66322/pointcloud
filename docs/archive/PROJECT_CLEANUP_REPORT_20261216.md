# 点云科研项目清理报告（2026-12-16）

> **范围**：GitHub `66322/pointcloud`（清理前 19 个分支、3 个开放 Draft PR、无 tag/ruleset）；本地全部可访问 clone/worktree/未推送/未提交资产；不访问服务器、不启动训练、不删除任何服务器权重/日志/数据。
>
> **执行状态**：**本地阶段（核查、备份、恢复验证、整合、文档建设、验证）已完成**；**当前进入多 AI 独立复检阶段**：候选版本已推送到临时分支 `cleanup-review-20261216`，并创建 **Draft PR #4 → `main`**（https://github.com/66322/pointcloud/pull/4 ）供其他 AI 独立复检（[REVIEW_GUIDE.md](REVIEW_GUIDE.md)）。**复检完成并经用户最终授权前**：不更新/合并 `main`、不关闭 PR #1–#3、不删除/重设旧分支、不修改仓库权限/main 保护、不删备份、不启动服务器训练；远端仍为原 19 个分支 + 3 个 open draft PR。**正式远端阶段（推送归档标签、更新 main、关闭 PR #1–#3、删除旧分支、初始化五分支、配置保护）尚未执行**，见 §14。
>
> **整合提交与候选分支**：本地分支 `cleanup/integration-20261216`；合并提交 `12c07a5`（codex20261213）、`9b31dd3`（full-training）、`f45ac9f`（gemini）、cherry-pick `8f1644b`/`d188d33`/`c740b2c`（本地未推送 3 提交），其上为文档/资产/恢复补丁/归档整理提交（`e26b2b0`）与清单小修（`61524e1`）。**候选版本**已推送至临时分支 `cleanup-review-20261216`；初始候选 `61524e1`，加入独立复检指南/AGENTS §2.1 等后的候选 tip 以 PR #4 head SHA 与 `git ls-remote origin refs/heads/cleanup-review-20261216` 为准。本地标签 `baseline/post-cleanup-20261216` 指向当前候选 tip（**未推送**）；归档标签 `archive/pre-cleanup-20261216/*`（**未推送**，仅在本地与备份镜像）。`main` 原历史 `5e0092f` 为第一父链祖先，未 force push、未重写。
>
> **配套文件**：[REVIEW_GUIDE.md](REVIEW_GUIDE.md)（独立复检入口/清单/已知缺口）、[BRANCH_ARCHIVE_INDEX.md](BRANCH_ARCHIVE_INDEX.md)（19 分支完整 SHA/标签/去向/恢复验证）、[ASSET_MIGRATION_INDEX.csv](ASSET_MIGRATION_INDEX.csv)（清理前后对应表）、[PR_HISTORY.md](PR_HISTORY.md)、[DECISION_LOG.md](DECISION_LOG.md)、[R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md)、[MIGRATION_INDEX.md](MIGRATION_INDEX.md)；7 份专项报告与明细 CSV 在 [audits/20261216/reports/](audits/20261216/reports/)。**本报告 §14 执行计划需先完成独立复检并经用户最终授权后才能实施。**

---

## 0. 用户验收摘要

1. **远端现状（待清理）**：19 个分支、3 个 open draft PR（#1 r01→main、#2 r02→r01、#3 r03→r02），无标签/ruleset/保护；全部已备份并建归档标签。
2. **备份与恢复验证通过**：仓库外 `D:\大论文\pointcloud-backup-20261216\`（1.1 GB）：远端完整镜像（19 分支 + 19 归档标签 + 6 PR refs）、3 个 bundle、3 个本地 `.git` tar、未提交补丁/文件、`github_claude` zip、根目录分析文档；fsck/bundle verify/独立目录恢复/关键文件读取/patch apply/unreachable 抽检全部通过。
3. **整理后 main（本地）**：以 `main@5e0092f` 历史为基础，合入 `codex20261213`（含 `deepseek/refactor` + `full_training` 整合版 + 13 独有）、`deepseek/full-training`（作为祖先记录）、`gemini`（文献库）、本地未推送 3 提交；补入 r03/redesign 文档、配置、记录、分析；回补 12-04 Claude 恢复 5 文件；统一文档体系（AGENTS/README/PROJECT_CONTEXT/STATUS/DEPTH_STANDARD/EXPERIMENTS/REPRODUCTION/literature/audits/archive）。
4. **历史资产去向**：19 分支无遗漏——7 个 survey 为旧 main 祖先；gemini/codex20261213/full-training 已合入；r01/r02/r03/redesign 文档/配置/分析已并入、独有代码由归档标签保存并有[文件级索引](R03_REDESIGN_SOURCE_INDEX.md)；recovery 12-04 补丁已回补；本地未推送/脏工作区/未跟踪/unreachable 已归档或备份。
5. **PR 处置**：用户已定原则——三个旧 PR 均不整支合并、最终按"已被本次整合取代（superseded）"关闭；**当前不关闭、不删对应分支**，保留开放供独立复检对照，待复检完成与用户最终授权后执行。替换映射与说明见 [PR_HISTORY.md](PR_HISTORY.md)。
6. **验证**：Python `compileall` 通过；`git diff --check` 仅历史导入文件的尾部空白/空行；`pytest tests/test_method_registry_consistency.py tests/test_proposal.py` → **21 passed**（含回补的 2 项新测试）；本地 3 提交 15 项测试通过（专项报告）；文献库 `validate.py` 全 PASS、`test_validate.py` 15/15；Markdown 相对链接自查 58 文件/705 处 → 修复 632+ 处，剩余 **7 处（5 文件）**均为外部/历史引用（见 §12）；无新增 >2MB 异常文件（仅历史数据 CSV）；未发现凭据/密钥；未启动训练/未访问服务器。
7. **独立复检阶段（2026-12-16 18:25 起）**：候选分支 `cleanup-review-20261216` + Draft PR #4；AGENTS/README/PROJECT_CONTEXT/STATUS/DECISION_LOG/PR_HISTORY 已纳入"多 AI 独立复检"原则；复检 AI 按 [REVIEW_GUIDE.md](REVIEW_GUIDE.md) 核对，执行 AI 逐项回应/修复，用户最终决定是否正式清理。**复检前未更新 main、未关旧 PR、未删旧分支、未改保护、未删备份、未启动服务器训练。**
8. **未决**：独立复检与正式远端执行（§14）；完整周期实验全部未开始/未回传；若干数据缺口与待核实项（§13）；r03/redesign 独有代码未整树合入（用户允许的标签+索引方案，理由见 §6；请复检 AI 判断是否满足去向要求）。

---

## 1. 清理前所有分支及完整 SHA

完整表（含日期、ahead/behind、独有提交、标签 SHA、去向）见 [BRANCH_ARCHIVE_INDEX.md](BRANCH_ARCHIVE_INDEX.md) §1 与 [backup-manifest/branches_pre_cleanup.tsv](audits/20261216/backup-manifest/branches_pre_cleanup.tsv)。摘要：

- `main` = `5e0092fdf52940ffcc8e6f259947505d29c5ddf2`（2026-12-11 15:22）
- `gemini` = `4fa9a01b138b2fff53a3cea258d57dbdd1db4ac1`（+3 on main）
- `codex20261213` = `d0b0c092b6af996beab51f22cfff232c5c41eba5`（ahead 90）
- `deepseek/refactor` = `a4a3a11edc051c700285addaa6ba6b68d5711743`；`deepseek/full-training` = `e0406ca9b578c82aec59b0dd980eae8791e4d161`
- `codex/next-stage-code-dev-r01` = `bb47f391d0d59e12a7edb88500de66646e0b5a58`；`codex/research-model-dev-r02` = `a08b953cd283a02583550ba5bb57b5c316db39ad`；`codex/claude-research-continuation-r03` = `b98446ea3ee096bb32d92601c8fea989f3adbb84`
- `codex/redesign-202612-implementation` = `9c08646c5c7102ab59e3ab9d1aca6c65ea59a636`；`codex/redesign-202612-mechanisms` = `0c2fc36db252a4edf40fca1932ee93b61bbe9565`
- `recovery/claude-applied-20261204` = `1dd9cb9445a9dc3f0fac7113ec22a8649e78a7bf`；`recovery/claude-local-20261204` = `2b2fb4b34c961199c36eef385c699444f901db3f`
- `survey/*` 7 个：`03e8cb03…`、`b94398da…`、`4ca7b596…`、`c8ce0ec6…`、`7c153aa4…`、`26c48910…`、`a0cafbe2…`（均旧 main 祖先）

**核查发现**：全仓库 290 commits（首 2026-11，末 2026-12-15）；无 tag、无 ruleset、无 classic protection（API 404）；仅 collaborator `66322`（admin）；仓库 public；`.gitattributes` 无 LFS 规则、无 `.gitmodules`（未用 LFS/子模块）。PR #1 的 base `3efd466` 落后 main 14，`mergeable=dirty`；PR #2/#3 仅相对链式 base clean。

## 2. 备份路径、校验值与恢复验证

**位置**：`D:\大论文\pointcloud-backup-20261216\`（仓库外；1.1 GB，含根目录分析文档/开题素材备份）。manifest 副本：[backup-manifest/](audits/20261216/backup-manifest/)；校验日志：[backup-verification.log](audits/20261216/backup-verification.log)。

| 备份件 | 大小 | SHA-256（前 16 位） | 覆盖 |
|---|---:|---|---|
| `mirror/pointcloud.git` | ~30 MB .git | fsck ok；refs 见 manifest | 19 分支 + 19 标签 `archive/pre-cleanup-20261216/*` + 6 `refs/pull/*` |
| `bundles/pointcloud-remote-all-refs-20261216.bundle` | 16.3 MB | `041d790ff0c51adf…` | mirror `--all`（含标签、PR refs）；bundle verify `okay` |
| `bundles/pointcloud-local-repo-all-refs-20261216.bundle` | 15.7 MB | `ec104a565f4c91d7…` | 本地主仓库全部 refs（含未推送 `839b0ec`、worktree refs） |
| `bundles/pointcloud-local-unpushed-deepseek-refactor-20261216.bundle` | 6.0 MB | `6f3fdce098837bff…` | 仅未推送 3 提交分支 |
| `local-work/local-git/pointcloud-git-dir-20261216.tar.gz` | 25.9 MB | `a350f9d1ec1b618a…` | 主仓库 `.git`（含 reflog、11 个 unreachable commits） |
| `local-work/local-git/{gthub_deepseek,github_claude}-git-dir-*.tar.gz` | 9.0 / 6.9 MB | 见 `backup_files.sha256` | 两个本地 clone 的 `.git` |
| `local-work/local-git/pointcloud-redesign-untracked-*.tar.gz` | 7.8 KB | `aaa8cfd0f6bbee33…` | redesign worktree 4 个未跟踪文件 |
| `local-work/github_claude-pointcloud/github_claude-uncommitted.patch` | 20.1 KB | `8b071ffa4ee7f16f…` | 6 文件补丁（含 HANDOFF 12-09 增量）；5 代码文件另存副本 |
| `local-work/external/github_claude-pointcloud-20261204.zip` | 8.6 MB | `87df21114343e2…` | 补入缺口：12-04 Claude 工作区 zip（97caeb2 + .git） |
| `local-work/root-analysis-docs/` | ~1.0 GB | 见 manifest | 根目录 12 分析 md、`代码与方案审计/`、`组会/`、`pointcloud分析/`（含 .wiscode/开题 PPT，仅备份不入 main） |
| `manifest/` | — | — | 分支/标签/文件 SHA-256、大小、本地清单、恢复说明 |

**恢复验证（2026-12-16 17:24–18:10，全部通过）**：
- mirror `git fsck --full --strict` 退出 0；3 个 bundle `git bundle verify` 均 `okay`；`git bundle list-heads` 覆盖 19 分支/标签/PR refs。
- 独立目录（`cleanup-staging/restore-test/`）从 remote bundle `clone --mirror` 恢复：`fsck` 通过；19 个分支 SHA 与 19 个归档标签 SHA 逐一比对**全部 OK**（`branch_restore_fail=0`）；6 个 PR refs 存在。
- 关键历史文件可读抽检：main `AGENTS.md`/`docs/EXPERIMENT_MASTER.md`/`records/experiments/README.md`；gemini `docs/literature/START_HERE.md`/`INDEX.md`；r01/r02/r03/redesign 的 `AGENTS.md`/`research_window.py`/`vino_fusion.py`/`redesign.py`/`local_slots.py`/`subpatch.py`；codex20261213 `full_training/docs/STATUS.md`；full-training `R01_litept/run.sh`；recovery `HANDOFF.md`；survey `README.md`。
- 本地 bundle 恢复：`deepseek/refactor` = `839b0ec`；3 个未推送提交与 `docs/EXEC_20261214.md`、`official_ptv3.py`、`teacher_relation/pairs.py`、`frozen_student_correction/heads.py` 可读；unpushed bundle 单独恢复成功。
- unreachable 备份：解包 `pointcloud-git-dir` tar 后 `fsck` 仍报 11 个 unreachable commits，抽检 `e61912a`/`f7db49f`/`3d67081` 可读。
- `github_claude` 补丁对 `360e7ec` `git apply --check` 通过；补丁在 main 快照上 5 文件 apply 通过并复跑测试通过。
- 归档标签与分支 SHA 一致性：19/19（标签为轻量标签，直接指向提交，不是 tag object）。
- 已知探针修正：初版探测 `pointcloud_lab/semantic_slots.py` 不存在（机制分支实际文件为 `local_slots.py`/`subpatch.py`），已改用实际文件复验；非备份缺失。

**未覆盖（明确不声称已备份）**：服务器权重/原始训练日志/数据集；`pointcloud-data`（6.5 GB 数据集与申请材料）；`github_claude/baseline/VINO`（93 MB 外部作者代码，可重新 clone）；`ditr_repo` 上游仓库（可重新 clone `f66d1da`；untracked `_paper_text.txt` 已备份）；`开题/`、`论文/` 原始 PPT/论文文件；其他电脑/其他 AI 未同步到本机的修改；Git LFS 对象（未使用）；子模块（无）。

## 3. 各历史分支的重要科研成果

- **gemini**（12-16）：文献库 v2.2（121 文件；25 正式索引 + 15 候选/历史 + B01–B03 + 24 卡 + 6 综合报告 + 路线图 + 取证审计）；校验脚本自洽。→ 已合入。
- **codex20261213**（12-15）：最完整代码/记录线：`experiments/` 24 方案目录、`full_training/` 24 实验 + R01–R08/A01 复现队列、12-13 全部回执与分析（574 任务回执/535 去重；95 训、271 评、61 诊断；129 队列全终态）、12-14 288 项评测盘点与作者曲线、12-15 H800 D0/F0 探针与续训修复、批量调度/AnyUp/preflight。→ 已作为基线合入。
- **deepseek/refactor**（12-11）：`experiments/`/`reproduction/` 架构、统一文档体系、18 守卫/72 断言、`select_tokens.py` 删除等。→ 包含于 codex。
- **deepseek/full-training**（12-15）：7 独有提交（§6.1 尺度分工、模糊/一致性、深度辅助、RGB 特征变体、学习式匹配、STATUS、R01–R08/A01 + 条件项/队列总表）。→ 内容已由 codex 整合并经修复；作为祖先合入。
- **r01**（12-03）：多数据集相机布局与有效性校验、统一实施标准、覆盖审计。→ 无服务器结果；文档/标准吸收，代码归档。
- **r02**（12-03/04）：B34 边界对比、B33 几何、AnchorUp、FreqFusion 深度保护、PMM、有限视野传播三臂。→ 部分臂 12-11/12-13 实跑（2 轮）；官方 AnchorUp/FreqFusion 作者版/PMM 未训练；`experiments/` 有等价重实现；旧代码归档。
- **r03**（12-04–12-06）：Claude 遗留代码恢复、`p_asym_independent`、`p_offset_metric`（12-04 原版已回补 main；演进版在标签）、场景配对 bootstrap、r04 7 组（19 训/87 评预览）、VINO/Volt 接入、`claude_review_20261205.md` 审计。→ 多臂实跑（短训），演进版/未跑组在标签；文档/配置/分析并入。
- **redesign-impl / mechanisms**（12-09/10）：12 月执行代码（F0/F2/M1/D1/P1、区域融合、路由、语义槽/子块等）、`IMPLEMENTATION.md`、任务白名单、3 配置；12-11/12-13 回执 provenance（`9c08646`）。→ 核心机制已迁移为 `experiments/` 目录；旧代码归档；语义槽/子块无回执。
- **recovery/claude-***（12-04）：5 代码文件恢复 + 244 行补丁。→ 5 文件回补 main；标签归档。
- **survey/***（11-30–12-03）：7 个调研分支，均为旧 main 祖先，内容零丢失。→ 仅标签。

**证据状态口径**：95 次完成训练中 94 次为 2/6/10 轮短训；288 条评测中 284 条来自短训、3 条作者权重、1 条完整自训（PTv3 50 轮 10-TTA 80.62）；DITR 仅作者权重复评 82.48（TTA 数待核实）；2026 新完整周期实验尚无完训回执。

## 4. 三个历史 PR 的实际内容及建议处置

详见 [PR_HISTORY.md](PR_HISTORY.md)（事实、正文摘要、提交清单、成果映射、关闭说明草稿、执行记录）。要点：
- 三个 PR 为同一依赖链草稿：r01（5 commits）→ r02（r01+18）→ r03（r02+37，25 自有 + 10 main + 2 merge）；comments/reviews 均为空；PR #1 base 落后 main 14、`mergeable=dirty`。
- PR 正文的验证声称（CPU 292/312/351/363 项、mock/严格加载等）本轮**未复跑**；其中 12-04 补丁 2 项与本地 3 提交 15 项已复跑通过。不得把 PR 标题/声称当作已验证。
- **建议**：三个 PR 均按 superseded 关闭（不合并，不得写"已合并"）：r01/r02/r03 独有资产已通过文档/配置/分析并入、代码归档标签、等价 `experiments/` 重实现与回执 provenance 保留；关闭说明须写替代映射与 `9c08646` provenance 保留要求。**当前未关闭、未合并、未评论**；待用户确认后执行。
- 未解决科研问题（PMM、AnchorUp/FreqFusion 作者版、VINO 全臂、r04 未跑组、AB 队列、语义槽/子块、T1 曲线、11 项复用未确认、M1 阈值未达等）转入 `docs/STATUS.md` §8–§10 与 `docs/EXPERIMENT_PROPOSALS.md`。

## 5. 进入整理后 main 的成果

- **代码/配置**：`codex20261213` 的 `experiments/`、`full_training/`（24 实验 + 8 复现包 + _shared + 条件项 + 脚本）、`reproduction/`、`pointcloud_lab/`（92 模块 + 回补 12-04 5 文件 + `official_ptv3*`）、`scripts/`、`tests/`（81 + 本地/恢复测试）；17 个 r03/redesign 历史配置；`configs/`。
- **记录/分析**：`records/` 以 codex 676 文件为底 + r03/redesign 6 文件 + 2 份更新 README + 更新版 `experiment_code_coverage.csv`；`records/analyses/` 含 `redesign_20261213_*.csv`、`evaluation_evidence_20261214.csv`、`author_training_curves_20261214.csv`、r03 独有审计/分析等。
- **文献**：`docs/literature/`（119 文件，v2.2）；`docs/audits/` 四份；旧 `docs/research/` 冻结互链。
- **文档**：`AGENTS.md`、`README.md`、`docs/PROJECT_CONTEXT.md`、`docs/STATUS.md`、`docs/DEPTH_STANDARD.md`、`docs/EXPERIMENTS.md`（修正 §7 口径）、`docs/REPRODUCTION.md`、`docs/RESEARCH_PLAN.md`、`docs/EXPERIMENT_PROPOSALS.md`（12-14 稿；12-15 实现级在 `full_training/docs/EXPERIMENT_PROPOSALS.md`）、`docs/FOUR_BRANCH_RESEARCH.md`（加讨论稿头注）、`docs/archive/*` 索引与迁移说明。
- **未并入工作树**：r03/redesign 独有代码/测试/脚本（见 §6）；`pointcloud_lab` 旧版历史实现（在标签）。

## 6. 通过归档标签保存的历史代码

- 标签：`archive/pre-cleanup-20261216/<branch>`（19 个，轻量，直接指向原 SHA）；备份见 §2。
- **r01/r02/r03** 独有 74 路径（22 模块、19 测试、7 脚本、14 配置、7 文档、5 记录）+ 65 个修改路径；**redesign-impl** 独有（`redesign.py`、`research_resources.py`、`review_chain.py`、3 配置、2 脚本、4 测试等）；**redesign-mech** 独有 5 文件（`local_slots.py`、`subpatch.py`、`qualification.py`、`review_first_update.py`、`scripts/qualify_december_recovery.py`）；**recovery** 两分支；**r01/r02** 各分支。
- 文件级索引、提取命令、候选清单与 `experiments/` 等价映射：[R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md)。**不整树合并理由**：用户允许历史实现以固定提交/标签/源码索引保留；整树合并会在 39 个共享 `pointcloud_lab` 模块、19 个旧测试、旧总表/runbook/执行器上产生大面积冲突，可能破坏新 `experiments/` 入口与现行协议；关键机制已有 `experiments/` 迁移版，12-04 原版 5 文件已回补，故"文档/配置/记录/分析并入 + 代码归档 + 候选索引"更符合"选择性吸收、不盲目合并、不新增模块"的清理目标。
- 若后续要恢复某机制：先按 [R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md) §5 提取，再按新架构/新规则立项（用户确认后），不直接把旧 `pointcloud_lab` 覆盖回 main。

## 7. 尚未验证的方案/结果

- **完整周期实验全部未开始/无回执**：D0、LitePT-S、E/U 纯点、F、F-Spatial、图像频率/上采样/深度/模糊、学习式对应、教师 T1–T3、跨库、M1 扩展、LitePT-S/S* 多模态解码等；`full_training/experiments/` 与 R01–R08/A01 仅为代码/计划（68 个训练位置为账面清点）。
- **12-15 H800 探针**：D0/F0 各 3 更新 + 2 验证帧，仅 STATUS 叙述；`probe.json` 未上传；不是精度结果。
- **仅短训证据**：2/6/10 轮结果（含 F0 81.108→81.613、M1、P1、区域融合等）只作线索；单 seed、无多重比较校正、`9c08646`/`c0cdabe` provenance 差异未上传；不能作充分训练结论或淘汰方向依据。
- **未训练候选**：AnchorUp、FreqFusion 作者版/深度保护、PMM、VINO/Volt 全臂、r04 四组、AB 队列、语义槽/子块、T1 适应曲线、`c17e194`/74 项视觉风险、183→129 差额、PTv3 阶段日志等。
- **12-16 审计的两项优先重设计**：图像频率受控差异、融合空间注入后传播——仅是建议，未实现/未批准。
- **文献**：B03 的 13+2 条 patches 未合并；`COVERAGE.csv` 状态未更新；`LIT` 路线图操作建议部分过时；未做新检索/PDF 获取。

## 8. 原始实验数据与源码的对应关系

- **按 `run_id + job_id` 读原件**：`records/server_uploads/<run_id>/<观察时间UTC>/{progress.json,blocked.json,jobs/}`；批次总结 `records/experiments/<run_id>/README.md`；跨实验分析 `records/analyses/`。`run_id`/`job_id`/路径未改名。
- **执行源码映射**：
  - 12-11（52 回执）/12-13（110 回执）→ `9c08646`（redesign-impl，含 r03 全部）执行；`lab_git=c0cdabe` dirty 未附 diff；回执在 main records，分析在 codex `redesign_20261213_*.csv`。相关实现（`redesign.py`/`autonomous.py`/`proposal_model.py` 等）在归档标签。
  - 12-13 之前的 Phase 4/5、连续窗口、作者权重复评 → 旧 main 执行快照（`5154324`、`a08b953` 等，见各 README/回执）；代码在 main 的 `pointcloud_lab/` 与历史标签。
  - `full_training/` / R01–R08/A01 → 当前 main `full_training/`（无回执）。
  - 新 `experiments/` 迁移版 → 尚无对应服务器结果（旧版回执不等于迁移版结果）。
- **分账**：作者权重本机复评 / 独立完整训练 / 项目短训 / 普通验证 / 正式评测 / 十 TTA / 单次变换 / 离线复算严格分列；见 `docs/EXPERIMENTS.md`、`docs/REPRODUCTION.md`、`docs/RESEARCH_PLAN.md` §23–§24。
- **r03/redesign 独有记录** 的去向见 [ASSET_MIGRATION_INDEX.csv](ASSET_MIGRATION_INDEX.csv) 与 `R03_REDESIGN_SOURCE_INDEX.md` §1。
- 已修正：main/codex 旧 `continuous_r01_window/README.md`/`phase4_full.../README.md` 仍写 PTv3 10-TTA 待回执 → 采用 r03/redesign 更新版（80.62）；旧 `EXPERIMENT_MASTER/MATRIX` 归档；`experiments/` 目录 README 明确"迁移版/未服务器验证"。

## 9. 文献库整合结果

- `docs/literature/`（来自 gemini，v2.2）为**唯一活跃文献库**：119 文件（`README/RULES/SCHEMA/START_HERE/INDEX/CANDIDATES/COVERAGE*/BACKLOG/EXECUTIVE_SUMMARY/LITERATURE_SURVEY_REPORT/RESEARCH_SYNTHESIS/METHOD_COMPARISON/BASELINE_CANDIDATES/RESEARCH_OPPORTUNITIES/PROTOCOLS`、`batches/{B01,B02,B03}`、`cards/`、`scripts/`、`templates/`、`archive/`）。校验：`validate.py` canonical/B01/B02/B03 PASS、`test_validate.py` 15/15（副本离线复跑）；canonical 实为 25 index/15 candidates/80 coverage/18 coverage-metrics/19 backlog/21 recall。
- **不合并编号**：旧 `docs/research/literature_202611/`（21 文件，P01–P151，139 arXiv/46 DOI）保留原位、冻结 + 迁移横幅；与 gemini KB 交集极低（旧∩根 1 arXiv/2 DOI；旧∩卡 6 arXiv/2 DOI），互补非重复。`autonomous_baseline_202612`、`sensor_heterogeneity_202611`、`redesign_202612` 冻结互链；新增 `docs/research/README.md` 导航 + 编号对照表（B1–B37 vs B01–B03 vs TMP；P/Q/H/M/L/C 等）。
- 审计/路线图迁移：`CODE_EXPERIMENT_FORENSIC_AUDIT_20261216`（与本地同名文件 sha256 一致 `f1d47953…`，仅一份）与 `THESIS_IMPROVEMENT_ROADMAP_20261216` 移至 `docs/audits/`；本地新增 `RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216`、`点云144项实验审查与排程_20261216` 同目录；审计头部加复核指针对照。
- 修复文献库陈旧文案：README 当前状态（B03/22 卡/6 报告/校验）、VALIDATION（18/19 行 + B03 行 + 12-16 复跑）、CHANGELOG（B03/报告/审计补记）、batches/README、cards/README；`INDEX/CANDIDATES/COVERAGE` 原件不动（B03 patches 待用户批准）。
- 7 个 survey 分支验证为旧 main 祖先、零删除文件 → 无需 cherry-pick；标签保留。
- `.wiscode`（241 MB 第三方缓存）、开题 PPT/含他人材料、`outputs` 空目录仅备份不入 main；`overall_network_schematic.svg` 未单独入库。

## 10. 文档职责及规范冲突处理

- **冲突/过时条款**：main 12-02 `AGENTS` 的“项目内统一 Batch 6 / 默认 seed 20261101”被 12-14 决定取代；r03 `AGENTS` 的 CORE 25/25/20/20 配额、`G:>` 路径、自动恢复/连续队列长期化被 12-10/12-14 决定取代；`deepseek/refactor` README/RESEARCH_PLAN 仍写 Batch6/20261101（12-14 前时间差）；`deepseek` AGENTS 缺少“复现须用户同意/同权重双协议/三类分账/硬件适配登记”五条，已在统一 AGENTS 以 main 五条为底合并；`gemini` 路线图单 seed/Batch6/2ep 微调建议已过时（加头注、只作参考）；`full_training/docs/STATUS` “代码清单以 e0406ca 为准/汇合保留两修复”更新为整理后 main/codex 整合版；`full_training/README` 与 docs 中 `codex20261213` 分支引用改为 main/工作分支流程。
- **职责统一**：`AGENTS.md` 唯一长期规则；`README.md` 导航；`PROJECT_CONTEXT.md` 长期上下文；`STATUS.md` 唯一“现在”；`DEPTH_STANDARD.md` 深度+训练分析标准；`EXPERIMENTS.md` 唯一实验总表；`REPRODUCTION.md` 唯一复现总表；`EXPERIMENT_PROPOSALS.md` 方案（根为提案总表；`full_training/docs/EXPERIMENT_PROPOSALS.md` 为实现级规格）；`RESEARCH_PLAN.md` 历史复盘（不作实时状态）；`HANDOFF.md` 停用为跳转；`EXPERIMENT_MASTER/MATRIX` 归档为历史；旧 runbook 归档 + 跳转。
- **旧链接**：保留 16 个跳转指针（HANDOFF + 15 个迁移文档）；archive 链接自动修复 632 处；`EXPERIMENT_MASTER/MATRIX` 的 14 处 `research/...` 断链修复；文档迁移表见 [MIGRATION_INDEX.md](MIGRATION_INDEX.md)。冲突条款按“最新决定优先、保留历史原文”处理，原文不删。
- **决定证据**：[DECISION_LOG.md](DECISION_LOG.md) 列出 12-02/12-05/12-09/12-10/12-13/12-14/12-15/12-16 的决定原文与分支/SHA/行号来源；仍待拍板事项单列。

## 11. AI 上下文管理体系

- **多 AI 独立复检（2026-12-16 新增，AGENTS §2.1/§9/§10.7/§12）**：执行 AI 不能仅凭自身检查认定重要任务完成；重要科研任务/成果须由未执行该任务的另一 AI 基于实际证据独立复检，再由用户决定是否合入 main；复检通过不等于自动合入。执行 AI 提供候选分支/提交、证据入口、可复现命令、已知风险与未验证项；复检 AI 以评论/review/审查文档/自建审查分支提交"阻断/建议/已核实/无法核实"结论；意见与回应留档。**当前清理候选正处该阶段（`cleanup-review-20261216` / Draft PR #4）；复检前不更新 main、不关旧 PR、不删旧分支。**
- `AGENTS.md`（184 行）：五分支协作（main 唯一正式；各 AI 只改自己分支；PR 要求；临时分支卫生；合入须用户同意）；用户决定优先；研究问题—方案分离；不锁 DITR/网络；四支独立；完整训练/组内种子/硬件适配；12 项方案；复现五条；反误删/11 维；服务器/资源安全；记录/证据/权重；文件唯一职责；备份/恢复/红线；收尾检查。来源映射在 [audits/20261216/reports/docs.md](audits/20261216/reports/docs.md) 与清理报告。
- `PROJECT_CONTEXT.md`（~270 行）：14 项长期上下文，含证据分级、关键数字与证据边界、失败/误实现/教训、设计选择、确认/待定/被否假设、开放问题、证据索引、用户决定原文、新 AI 阅读顺序。
- `STATUS.md`（~150 行）：只写当下——研究阶段、可用版本/入口、最新服务器证据观察时间、清理轮完成/待办、现行决定、待审计划、阻塞/风险、下一步、现在不做什么。
- `DEPTH_STANDARD.md`（~217 行）：E1–E6 证据分级（与文献 L0–L4 独立）、设计 8 问、证据充足度 I–IV、反玩具化红线、频率引导六位置工作示例（“编码前频率优于编码后”明确为 E6 未验证问题，含受控检验设计）、训练过程 15 项标准/固定诊断样本/轻量摘要、提案与结题清单；明确本轮只定标准、不实现诊断/不启动实验。
- 新 AI 阅读顺序：`AGENTS.md` → `README.md` → `STATUS.md` → `PROJECT_CONTEXT.md` → `DEPTH_STANDARD.md` → `EXPERIMENTS/REPRODUCTION/RESEARCH_PLAN` → `FOUR_BRANCH_RESEARCH`/`EXPERIMENT_PROPOSALS` → 文献 → 记录 → 代码 → 归档。

## 12. 目录调整与代码兼容性检查结果

- **目录**：`docs/{PROJECT_CONTEXT,STATUS,DEPTH_STANDARD,EXPERIMENTS,REPRODUCTION,RESEARCH_PLAN,EXPERIMENT_PROPOSALS}.md`、`docs/literature/`、`docs/research/`、`docs/audits/`、`docs/archive/`、`records/`、`experiments/`、`reproduction/`、`full_training/`、`configs/`、`pointcloud_lab/`、`scripts/`、`tests/`。未扁平化 `full_training/`（避免大规模链接重写；作为后续独立步骤）；未迁移历史回执/配置路径。
- **兼容性检查**（本地 CPU，未启动训练/GPU）：
  - `python -m compileall -q pointcloud_lab experiments full_training scripts tests` → 退出 0（无语法错误）。
  - `pytest -q tests/test_method_registry_consistency.py tests/test_proposal.py` → **21 passed, 22 subtests passed**（含回补 12-04 补丁的 2 项）。
  - 本地 3 提交测试（专项报告）：`test_teacher_relation_pairs.py`(4) + `test_frozen_student_heads.py`(3) = 7 passed；`test_evaluate_image_resize.py` + `test_experiment_entry_args.py` = 8 passed；均 CPU/合成。
  - 文献：`validate.py` canonical/B01/B02/B03 PASS；`test_validate.py` 15/15。
  - `git diff --check` 通过；未发现新增 >2MB 异常文件（>2MB 的仅历史数据 CSV：`docs/literature/batches/2026-12-15-B03/enumerated_titles.csv`、`records/analyses/experiment_code_coverage.csv`）；凭据/私钥/令牌扫描未发现（`.claude/settings.local.json` 仅 Bash 白名单；备份 zip/tar 未入 Git）。
  - Markdown 相对链接检查：修复前 58 文件/705 处断链 → 修复 632+ 处 → 剩余 **7 处（5 文件）**，均为：外部/归档引用——`docs/research/autonomous_baseline_202612/{00,02,08}_...md` 指向 `../../../../ditr_f66d1da_cpu_contract/...`（4 处，外部 DITR 本地检出）、`full_training/reproduction/R07_utonia/README.md` 指向本地 `基线论文复现/...` 计划文件（1 处）、`docs/archive/audits/20261216/reports/docs.md` 指向 `../drafts/AGENTS.md`（1 处，报告原文工作路径）、`docs/research/autonomous_baseline_202612/08...` 的截断示例链接（1 处）。r03 归档文档指向旧代码的链接已改指 `R03_REDESIGN_SOURCE_INDEX.md`；中文 URL 编码链接已改回可解析中文路径。**无新文档断链**（所有新增 README/归档/审计链接均解析）。
  - **未验证/未运行**：完整 `pytest` 全量（81+ 测试；依赖/耗时；未跑）；真实 CUDA/AMP/GPU 前向与训练；`full_training/scripts` 真实启动；R01–R08 需要的外部环境；`check_manifest.py`/`run_all.py` 未实跑；服务器状态。
- **风险**：`experiments/` 部分迁移版为原型/未接线（README 已标）；`full_training/` 与根 `experiments/` 两套目录并存（已分工/互链，扁平化留后续）；`pointcloud_lab/` 中 `select_tokens.py` 删除（refactor 已论证零引用并在档）；旧文档中指向历史分支/旧路径的链接为历史引用。

## 13. 尚未解决的问题及未覆盖资产

- 服务器状态未知（未访问）：D0/F0 是否正式开跑、R01–R08 是否有未同步结果、GPU/磁盘/资产、`litept_repro` 旧运行。
- 数据缺口：184→129 清单、PTv3 阶段日志/最佳轮、12 月短训逐轮验证与实测 LR、`c0cdabe` 差异、28/73 评测场景矩阵、DITR 82.48 TTA 数、H800 `probe.json` 原件。
- 资产：`pointcloud-data`、VINO、`ditr_repo`、开题/论文原始文件、其他电脑未同步修改未备份（见 §2）。
- 研究：完整周期实验、两项重设计、未训练候选、新基线环境、文献 B03 patches/覆盖更新、r03/redesign 演进实现与迁移版差异逐项登记。
- 治理：远端执行；五分支保护；`codex`/`deepseek` 命名空间冲突顺序；`codex`/`gemini`/`deepseek`/`claude` 初始化后各 AI 同步与 PR 流程；`DECISION_LOG` 后续维护；`full_training/` 扁平化/文档 owner 收口。
- 未核实：`c0cdabe` 来源；`paired_bootstrap_scene_miou` 旧版是否曾接线；R01–R08 作者权重/协议细节；12-15 探针实际命令/配置；文献 B03 13+2 patches 内容逐条评审。

## 14. 正式合入、分支删除及初始化计划（待用户确认；不自动执行）

> **当前状态（2026-12-16 18:25 起）**：本阶段已按用户指示**暂停在独立复检**——候选版本在临时分支 `cleanup-review-20261216`、Draft PR #4（→ `main`）；原 19 分支与 3 个 open PR 保留；**未更新 main、未关闭 PR、未删旧分支、未改保护、未删备份、未启动训练**。本 §14 的正式执行需：①其他 AI 完成独立复检；②执行 AI 回应/修复；③用户最终授权。用户已定：PR #1–#3 最终 close-as-superseded；main 保护最终 `enforce_admins=true`；`cleanup-review-20261216` 为临时分支，复检/修复/正式整合后删除。

**前置核查（执行当天）**：
1. `git ls-remote --heads origin` / API 复查 19 分支 SHA 仍等于 [BRANCH_ARCHIVE_INDEX.md](BRANCH_ARCHIVE_INDEX.md) 记录；检查是否有新提交/PR/协作者变化。若有新提交：先 fetch 保存新增提交、评估并入，不得直接覆盖。
2. 确认备份仍可读（mirror fsck/bundle verify 或抽检）；确认归档标签与 SHA 映射。
3. 由用户确认本报告与 PR 处置方案（建议 close-as-superseded）。

**执行顺序（建议）**：
```bash
# 0) 远端状态快照（只读）
git ls-remote --heads --tags origin > remote-before-final.txt
# 确认本地整合分支与 main 关系（main@5e0092f 是祖先，可 fast-forward）
git merge-base --is-ancestor 5e0092f baseline_sha && echo OK
# 1) 先推归档标签（19 个）并逐个校验
git --git-dir=D:/大论文/pointcloud-backup-20261216/mirror/pointcloud.git \
  push https://github.com/66322/pointcloud.git \
  'refs/tags/archive/pre-cleanup-20261216/*:refs/tags/archive/pre-cleanup-20261216/*'
git ls-remote --tags origin | grep 'archive/pre-cleanup-20261216/'
# 2) 更新 main（快进，非 force；保留原历史）——使用复检/修复后的候选分支 tip
git push origin cleanup-review-20261216:refs/heads/main
# 3) 创建并推送清理后基线标签（本地已建，指向整理后提交）
git push origin refs/tags/baseline/post-cleanup-20261216
# 4) 关闭 PR #1/#2/#3（API，先评论说明/替代映射，再 PATCH state=closed；不得标 merged）
#    评论内容用 docs/archive/PR_HISTORY.md §4 草稿
# 5) 删除旧分支（先删命名空间 codex/*、deepseek/* 与旧 gemini 之外的所有旧分支；gemini 可快进到新 main）
#    顺序：codex/{next-stage-code-dev-r01,research-model-dev-r02,claude-research-continuation-r03,redesign-202612-implementation,redesign-202612-mechanisms},
#          codex20261213, deepseek/full-training, deepseek/refactor,
#          recovery/*, survey/*；每次删除前后核对 SHA
# 6) 初始化/更新五个工作分支（均指向整理后 main 提交）：
#    codex / deepseek / claude：在旧命名空间删除后创建；gemini：旧分支为整理后 main 祖先，可快进更新
git push origin <baseline_sha>:refs/heads/codex
git push origin <baseline_sha>:refs/heads/deepseek
git push origin <baseline_sha>:refs/heads/claude
git push origin <baseline_sha>:refs/heads/gemini   # 快进；若远端 gemini 被他人推进则先核查
# 7) 删除临时审查分支 cleanup-review-20261216（正式整合完成后；PR #4 转为 merged 或按用户决定关闭并保留记录）
git push origin --delete cleanup-review-20261216
# 8) 最终核验：远端仅 main/codex/gemini/deepseek/claude，四工作分支 SHA == main SHA；归档标签 19 个仍在
# 9) 配置 main 保护（用户已选 enforce_admins=true；当前无 protection/ruleset；待正式阶段执行）
```
**main 保护（API；仓库当前无保护；用户 2026-12-16 已选 `enforce_admins=true`，正式阶段执行）**：启用 classic protection 或 ruleset——禁止 force push、禁止删除、要求 PR 合并、`enforce_admins=true`（含管理员也须走 PR）；`required_approving_review_count` 仅有一个账号时设 0（否则无法满足）；**不修改仓库所有者/协作者/可见性/安全设置**。注意：唯一 collaborator 是用户账号 66322，AI 使用同一凭据，保护只能防止误操作/未经授权推送，不能区分 AI 与用户；`enforce_admins=true` 时用户也须通过 PR 合并。
**PR 关闭说明**：见 [PR_HISTORY.md](PR_HISTORY.md) §4；关闭后把执行时间/链接回填 §5 执行记录。
**不删除**：备份目录、归档标签、`refs/pull/*`（若 API 保留）、仓库历史；不删除用户 worktree/本地 clone；不强制覆盖 `gemini`（用快进；若远端被推进则先保存新提交）。

## 15. 发现遗漏后的恢复方法

1. **按文件**：`git --git-dir=D:/大论文/pointcloud-backup-20261216/mirror/pointcloud.git show archive/pre-cleanup-20261216/<branch>:<path>`；或推送标签后 `git show archive/pre-cleanup-20261216/<branch>:<path>`。
2. **按分支整树**：`git archive archive/pre-cleanup-20261216/<branch> | tar -x -C <dir>`（r03/redesign 优先用 `codex/redesign-202612-implementation` 作 12 月执行代码）。
3. **整库恢复**：从 `mirror/pointcloud.git` 或 `bundles/pointcloud-remote-all-refs-20261216.bundle` `git clone --mirror`；本地独有/未推送用 `bundles/pointcloud-local-*` 或 `local-work/local-git/pointcloud-git-dir-20261216.tar.gz`。
4. **未提交/未跟踪**：`local-work/github_claude-pointcloud/`（补丁+文件）、`local-work/external/github_claude-pointcloud-20261204.zip`、`local-work/local-git/pointcloud-redesign-untracked-*.tar.gz`、`local-work/root-analysis-docs/`。
5. **主线恢复策略**：优先从归档标签/固定 SHA 提取缺失文件或知识，按新架构重新接线并补测试；**不要默认整体回退 main**。若误删远端分支且标签已推：从标签重建分支或直接 `git push origin archive/...:refs/heads/<name>`；若标签未推：从备份 mirror 重新推。若误改 main：`git revert` 或从备份/`main@5e0092f` 修复，禁止 force push 重写历史以免破坏其他电脑/标签。
6. **验证恢复**：恢复后核对 SHA 与 [BRANCH_ARCHIVE_INDEX.md](BRANCH_ARCHIVE_INDEX.md) 记录一致；抽读关键文件；跑对应轻量测试；不要用恢复的旧代码覆盖新 main。

## 16. 对其他电脑、服务器 Git 同步及现有实验的潜在影响

- **服务器活动实验**：本轮未访问/未修改服务器；活动实验的冻结源码、队列、权重、日志不受影响。删除远端旧分支**不会**改变服务器上已 checkout/冻结的目录；但服务器若仍有脚本执行 `git pull origin codex20261213` 或 `git push origin codex/server-receipts-*`/`deepseek/*` 等旧分支/服务器分支名，清理后将失败。
  - 已核查仓库内硬编码：main 的 `GITHUB_SYNC.md`/runbook 只用 `main`（安全）；`full_training/docs/STATUS.md` 与 README 已改为工作分支流程；r03/impl/mech 旧 runbook 中 `codex/server-receipts-*`、`推到 codex20261213` 等仅存于归档（历史，不再执行）；`claude_continuation_20261204.md` 引用 recovery 分支名 → 已注明用 SHA/标签。**服务器上仓库外的脚本未核查**（无访问）。
  - 建议（需用户/服务器侧执行，本轮不做）：盘点服务器同步脚本/定时任务中的旧分支名；改为“回执提交到负责 AI 的工作分支（或经用户批准后入 main）”；活动实验继续用原冻结提交/目录，不拉新 main；不要把新 main 代码直接换入正在运行的实验。
- **其他电脑**：`git fetch --prune` 后旧 `origin/*` 会消失/被重定向到新五分支；本地若仍检出旧分支或有未提交修改，**不要 reset/clean**；先提交/备份本地修改（可 `git bundle` 或 patch），再切到新 `main`/对应工作分支。其他电脑未同步的修改本轮无法备份（未覆盖，见 §2）。
- **各 AI 工具/会话**：旧的 `codex20261213`、`r03`、`deepseek/refactor` 等分支引用将失效；上下文改读 `main` 的 `AGENTS.md` → `README.md` → `docs/STATUS.md` → `PROJECT_CONTEXT.md`；历史检索用归档标签（`docs/archive/BRANCH_ARCHIVE_INDEX.md`）。各 AI 从新 `codex`/`gemini`/`deepseek`/`claude` 工作分支开始，不共用写入。
- **GitHub PR/审计链接**：`docs/EXPERIMENTS.md`/`RESEARCH_PLAN.md`/审计中指向 `9c08646`、`2449f40`、`e0406ca` 等历史提交的 GitHub 链接在分支删除后仍可按 SHA 访问（提交对象保留）或通过归档标签定位；若 GitHub 因分支删除使某些链接失效，用归档标签/SHA 访问。PR 页面保留（关闭不删除），正文与替代说明可追溯。
- **备份与磁盘**：备份 1.1 GB 位于 `D:\大论文\pointcloud-backup-20261216\`，未入 Git；请勿误删或上传到公开仓库（包含本地分析/开题素材）。`github_claude-pointcloud-20261204.zip` 与本地 `.git` tar 含工作区历史，勿推送。

---

## 附录 A：本轮交付文件清单（main 新增/更新，节选）

- 根：`AGENTS.md`、`README.md`、`requirements-diagnostics.txt`
- `docs/`：`PROJECT_CONTEXT.md`、`STATUS.md`、`DEPTH_STANDARD.md`、`EXPERIMENTS.md`（修正）、`FOUR_BRANCH_RESEARCH.md`（头注）、16 个跳转指针 + 迁移说明
- `docs/audits/`：`README.md`、`CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`、`RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md`、`THESIS_IMPROVEMENT_ROADMAP_20261216.md`、`点云144项实验审查与排程_20261216.md`
- `docs/literature/`：119 文件 + README/VALIDATION/CHANGELOG/batches/cards 更新
- `docs/research/`：`README.md`、3 篇 r03 研究文档、`redesign_202612/{README,IMPLEMENTATION,DECEMBER_TASK_IDS}`、`literature_202611/README.md` 横幅
- `docs/archive/`：`README.md`、`PROJECT_CLEANUP_REPORT_20261216.md`、`BRANCH_ARCHIVE_INDEX.md`、`ASSET_MIGRATION_INDEX.csv`、`PR_HISTORY.md`、`DECISION_LOG.md`、`R03_REDESIGN_SOURCE_INDEX.md`、`MIGRATION_INDEX.md`、`HANDOFF_20261209_delta.md`、`r03/`、`audits/`、`meetings/`、`research/`
- `records/`：r03/redesign 6 文件 + 2 份更新 README + `experiment_code_coverage.csv`
- `configs/training/`：17 个历史配置
- `pointcloud_lab/`：12-04 补丁 5 文件 + `official_ptv3*.py`；`experiments/`：teacher_relation、frozen_student_correction 原型；`tests/`：对应测试
- `full_training/`：README/STATUS/EXPERIMENT_PROPOSALS 等分支/整合状态更新

## 附录 B：后续 AI 接手提示词（可直接复制）

```
你是本项目的 AI 协作者，只在自己的工作分支（codex/gemini/deepseek/claude 之一）工作。
先读：AGENTS.md → README.md → docs/STATUS.md → docs/PROJECT_CONTEXT.md → docs/DEPTH_STANDARD.md。
再按任务读 docs/EXPERIMENTS.md、docs/REPRODUCTION.md、docs/EXPERIMENT_PROPOSALS.md、docs/literature/ 与 records/ 原件。
最新用户决定（2026-12-14+）：完整训练、四支独立选直接基线、组内种子一致、Batch/Seed 不跨任务强制统一；旧短训只作线索。
未经用户明确同意：不改 main、不合并/推送、不访问服务器、不启动训练、不删权重/日志/回执；重要方案/设置变更先提交方案待确认。
历史资产查 docs/archive/BRANCH_ARCHIVE_INDEX.md、R03_REDESIGN_SOURCE_INDEX.md（归档标签 archive/pre-cleanup-20261216/*）；不要依赖已删除的旧分支名。
完成实质工作后更新对应记录/EXPERIMENTS/STATUS 并提交到自己的分支；PR 说明按 AGENTS.md §9。
```

## 附录 C：验收核对（对照用户 18 项；当前为"候选/待独立复检"，正式远端清理后复核）

| # | 验收项 | 本地状态（2026-12-16） | 远端执行后 |
|---|---|---|---|
| 1 | 远端仅 main/codex/gemini/deepseek/claude | 待执行 | §14 后核验 |
| 2 | 四分支与 main 同 SHA | 待执行 | §14 后核验 |
| 3 | 旧分支提交可追溯 | 归档标签 + 镜像 + bundle + 恢复验证通过 | 标签推送后按 SHA 核验 |
| 4 | 三个 PR 妥善处理 | 事实/去向/说明已备；**未关闭**（用户决定保留供独立复检对照；最终 superseded） | 复检+最终授权后关闭并回填 |
| 5 | main 未 force 重写 | 是（合并/快进；5e0092f 为祖先） | 推送为快进 |
| 6 | 实验记录/结果/配置/源码有索引 | 是（EXPERIMENTS/REPRODUCTION/records/R03 索引） | 同 |
| 7 | 文献成果保留 | 是（docs/literature + research 冻结 + 审计） | 同 |
| 8 | 各分支代码/方案有去向 | 是（ASSET_MIGRATION_INDEX + R03 索引） | 同 |
| 9 | 已验证/未验证区分 | 是（STATUS/PROJECT_CONTEXT/EXPERIMENTS/审计） | 同 |
| 10 | 用户最新决定保留 | 是（DECISION_LOG/AGENTS/STATUS/文档更新） | 同 |
| 11 | 无多套冲突正式规范 | 是（AGENTS 唯一；旧版归档） | 同 |
| 12 | 新 AI 可恢复上下文 | 是（AGENTS→STATUS→PROJECT_CONTEXT→DEPTH_STANDARD） | 同 |
| 13 | 代码入口/配置/复现能力未破坏 | 本地编译/关键测试通过；完整测试未跑；旧执行代码在标签 | 同 |
| 14 | 未启动服务器训练/删产物 | 是（未访问） | 同 |
| 15 | 未上传权重/数据/凭据 | 是（扫描+大文件检查；备份不入 Git） | 推送前再扫 |
| 16 | 清理前后 Git 对照 | 是（原 SHA + 归档标签；合并提交） | 标签推送后 |
| 17 | 遗漏可从历史恢复 | 是（§15） | 同 |
| 18 | 未确认/未验证事项已记录 | 是（§13/STATUS） | 同 |

**当前阶段（2026-12-16 18:25 起）**：候选版本已推至临时分支 `cleanup-review-20261216`，Draft PR #4 待其他 AI 独立复检（[REVIEW_GUIDE.md](REVIEW_GUIDE.md)）；执行 AI 的自查/测试仅作候选材料。**用户下一步**：安排另一 AI 按审查指南独立复检 → 执行 AI 逐项回应/修复并留档 → 用户最终决定是否进入正式清理（§14）→ 正式执行后按附录 C 复核、关闭 PR #1–#3 并回填记录、删除 `cleanup-review-20261216` 临时分支。
