# 独立复检指南（cleanup-review-20261216 / Draft PR #4）

> 生成：2026-12-16。**用途**：供**未参与本轮清理执行的另一 AI**对清理候选版本做基于实际证据的独立复检；执行 AI 的自查/测试/报告只作候选材料，不作最终验收（见 [AGENTS.md](../../AGENTS.md) §2.1）。
>
> **候选分支**：`cleanup-review-20261216`（临时审查分支，不属于最终五分支）→ `main`；**Draft PR #4**：https://github.com/66322/pointcloud/pull/4
> **基点**：`main@5e0092fdf52940ffcc8e6f259947505d29c5ddf2`（未改变，仍为远端 main）。
> **初始候选提交**：`61524e14a0115574152abe725df01efddffd297a`；本指南加入后的候选 tip 以 PR #4 head SHA / `git ls-remote origin refs/heads/cleanup-review-20261216` 为准（执行 AI 在最终汇报中给出完整 SHA）。
> **本地标签**：`baseline/post-cleanup-20261216`（本地；未推送）；归档标签 `archive/pre-cleanup-20261216/*`（本地/备份；未推送）。
> **远端未动**：19 个旧分支、3 个 open draft PR（#1/#2/#3）、0 tag、无 protection/ruleset；均在，供独立对照。

## 1. 本轮范围（执行方声称；请独立核实）

- 核查 19 个远端分支、3 个 PR、本地 clone/worktree/未推送/未提交/unreachable/外部依赖。
- 备份与恢复验证：`D:\大论文\pointcloud-backup-20261216\`（仓库外，1.1 GB）——镜像、3 bundle、本地 `.git` tar、脏工作区补丁/文件/zip、根目录分析文档；验证记录在本目录 `audits/20261216/backup-verification.log` 与 `backup-manifest/`。
- 本地整合（不重写 main 历史）：`main@5e0092f` + `codex20261213@d0b0c09` + `deepseek/full-training@e0406ca`（作为祖先；内容以 codex 更新版为准）+ `gemini@4fa9a01` + 本地未推送 3 提交（`7283ca2`/`42036cd`/`839b0ec`）；补 r03/redesign 文档/配置/记录/分析；回补 12-04 Claude 恢复 5 文件；统一文档、审计、归档索引。
- 未做（明确禁止/未授权）：更新/合并 `main`、关闭 PR #1–#3、删除/重设旧分支、改权限/保护、删备份、访问服务器/启动训练、删除服务器权重/日志。

## 2. 复检入口（均在候选分支内）

| 对象 | 路径 |
|---|---|
| 清理报告（核查/备份/整合/文档/验证/未决/恢复/影响/执行计划） | `docs/archive/PROJECT_CLEANUP_REPORT_20261216.md` |
| 清理前后资产对应表 | `docs/archive/ASSET_MIGRATION_INDEX.csv`（明细另见 `audits/20261216/reports/*-assets.csv`） |
| 分支归档索引（19 分支 SHA/标签/去向/恢复验证/未覆盖） | `docs/archive/BRANCH_ARCHIVE_INDEX.md` |
| PR #1–#3 事实、成果去向、处置方案（**尚未关闭**） | `docs/archive/PR_HISTORY.md` |
| 备份验证与清单 | `docs/archive/audits/20261216/backup-verification.log`、`backup-manifest/`（分支/标签 SHA、备份文件 SHA-256、大小、本地清单） |
| r03/redesign 源码索引、候选资产、补丁 | `docs/archive/R03_REDESIGN_SOURCE_INDEX.md`、`docs/archive/r03/patches/` |
| 用户决定与来源 | `docs/archive/DECISION_LOG.md` |
| 迁移/旧链接处理 | `docs/archive/MIGRATION_INDEX.md` |
| 7 份专项报告 + CSV | `docs/archive/audits/20261216/reports/{codex-r03,deepseek-codex,records,literature,docs,recovery,context}.md` 及对应 `*-assets.csv` |
| 分支图/集合对比/API 副本/脚本 | `docs/archive/audits/20261216/{branch-analysis,github-api,scripts}/` |
| 统一规范（含新增“多 AI 独立复检”） | `AGENTS.md`（§2.1、§9、§10.7、§12） |
| 长期上下文/当前状态/深度标准 | `docs/PROJECT_CONTEXT.md`、`docs/STATUS.md`、`docs/DEPTH_STANDARD.md` |
| 实验/复现/方案/复盘 | `docs/EXPERIMENTS.md`、`docs/REPRODUCTION.md`、`docs/EXPERIMENT_PROPOSALS.md`、`docs/RESEARCH_PLAN.md`、`docs/FOUR_BRANCH_RESEARCH.md` |
| 文献库/历史调研 | `docs/literature/README.md`（唯一活跃 KB v2.2）、`docs/research/README.md`（含编号对照） |
| 审计/复核 | `docs/audits/{README,CODE_EXPERIMENT_FORENSIC_AUDIT_20261216,RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216,THESIS_IMPROVEMENT_ROADMAP_20261216,点云144项实验审查与排程_20261216}.md` |
| 实际整理后代码 | `experiments/`、`full_training/`、`pointcloud_lab/`、`reproduction/`、`configs/`、`tests/`、`scripts/` |
| 原始回执/分析 | `records/`（`server_uploads/`、`experiments/`、`analyses/`；路径/run_id 未改） |
| 清理前后对照 | 远端旧分支仍在（`main`、`codex20261213`、`deepseek/full-training`、`gemini`、r01/r02/r03、redesign-impl/mech、recovery/*、survey/*）；本 PR diff vs `main`；本机备份镜像/归档标签（未推送，见分支索引 §5） |

## 3. 执行方已做核查（请复算/抽查，不要直接采信）

1. **远端未变化（2026-12-16 18:25 复核）**：`git ls-remote --heads --tags origin` → 19 个分支 SHA 与 `backup-manifest/branches_pre_cleanup.tsv` 完全一致；0 tags；PR 列表仍为 #1/#2/#3 open draft、comments/reviews 0；本 PR #4 为新增 review PR；未新增其他 PR。
2. **候选覆盖**：以 `git merge-base --is-ancestor` 检查 19 个旧 tip：`main`、`gemini`、`codex20261213`、`deepseek/full-training`、`deepseek/refactor`、7 个 `survey/*` = **祖先**（全部提交/文件在候选历史中）；`r01/r02/r03/redesign-impl/redesign-mech/recovery-*` = 非祖先，独有文件由归档标签 + 备份保存。对 r03/redesign：**docs、configs、records 路径在候选树中缺失数 = 0**（全部文档/配置/记录已并入或由更新版覆盖）；缺失路径仅为 `pointcloud_lab/`、`scripts/`、`tests/` 的旧代码/测试/脚本（共 r03 47、r01 3、r02 18、impl 55、mech 60、recovery 1–2 个），全部在归档标签；12-04 补丁已回补，补丁另存 `docs/archive/r03/patches/`。
3. **备份恢复验证**：mirror fsck 通过；3 个 bundle verify okay；独立目录恢复 19 分支 + 19 标签 SHA 全对；关键历史文件可读；本地 bundle 恢复 `839b0ec`；unreachable 11 个保留于 `.git` tar；补丁 apply check 通过。**（备份文件在 `D:\大论文\pointcloud-backup-20261216\`，复检 AI 若无本机访问，可从 GitHub 旧分支+报告/清单核对，或请用户提供备份访问；不要声称独立验证了不可访问的文件。）**
4. **本地测试/检查**：`python -m compileall` 通过；`pytest tests/test_method_registry_consistency.py tests/test_proposal.py` → 21 passed；本地 3 提交 15 项测试通过（专项报告）；文献 `validate.py` PASS、`test_validate.py` 15/15；`git diff --check` 仅历史导入文件的尾部空白/空行；Markdown 相对链接仅剩 7 处外部/历史引用；无 >2MB 新增大文件（仅历史 CSV）；凭据/密钥扫描无发现。**完整 pytest 81+ 未跑；无真实 GPU/CUDA 验证（本轮不启动训练）。**
5. **本 PR 变更规模**：候选根含 1683 文件（`docs/` 315、`records/` 682、`experiments/` 150、`full_training/` 275）；相对 `main@5e0092f` 新增/修改见 PR diff；合并提交 `12c07a5`（codex20261213）、`9b31dd3`（full-training）、`f45ac9f`（gemini）、cherry-pick `8f1644b`/`d188d33`/`c740b2c`、整理 `e26b2b0`、清单小修 `61524e1`，以及本指南/复检原则提交。

## 4. 建议复检清单（请逐项给结论 + 证据）

- [ ] **A. 资产无遗漏**：19 分支逐一核对 `BRANCH_ARCHIVE_INDEX.md` 与 `ASSET_MIGRATION_INDEX.csv`；抽查 r03/redesign 独有文档/配置/记录是否在候选或归档标签有明确去向；`recovery/*` 补丁与 HANDOFF 增量；本地未推送 3 提交；本地未提交/未跟踪/unreachable 是否如实记录（含未覆盖项）。
- [ ] **B. PR #1–#3**：PR 正文/提交/文件与 `PR_HISTORY.md` 是否一致；是否把"未合并"误写为"已合并"；建议的 close-as-superseded 是否有足够替代映射；是否保留 `9c08646`/`b98446e` provenance；是否明确"待用户确认才关闭"。
- [ ] **C. records 与数值**：抽查 `records/` 计数（574/535/95/271/288）、12-13 129 队列（103/23/3）、PTv3 80.62/78.17/80.31、DITR 82.48、短训 94/95、新基线未实跑；检查是否重复计数/把短训当完整训练/把作者权重当自训/改写 run_id。
- [ ] **D. 文献**：`docs/literature/` 是否为唯一活跃 KB、`docs/research/literature_202611/` 是否冻结互链、编号对照是否准确；审计/路线图迁移后引用是否更新；B03 patches 是否仍待批准、`COVERAGE.csv` 是否未被擅改。
- [ ] **E. 文档与用户决定**：AGENTS/README/PROJECT_CONTEXT/STATUS/DEPTH_STANDARD 职责是否唯一；12-14 完整训练/四支独立/组内种子/Batch·Seed 不再统一、12-15 硬件/授权边界、12-16 清理与多 AI 复检是否准确保留；旧版 Batch6/seed/CORE 配额/自动恢复是否只作历史；HANDOFF/MASTER/MATRIX 是否停用/归档且旧链接有迁移说明。
- [ ] **F. 代码与兼容性**：抽查 `experiments/`/`full_training/`/`pointcloud_lab/` 关键入口/配置/README；`p_offset_metric`/`paired_bootstrap_scene_miou` 回补是否与 `docs/research/redesign_202612` 一致；`full_training/` 整合版是否确含 full-training 7 提交内容与 12-15 修复；`requirements-diagnostics`/配置引用是否自洽；未验证项是否明示（迁移版原型、未跑 R01–R08、无 GPU）。
- [ ] **G. 备份/恢复**：核对 `backup-verification.log`/manifest 的 SHA 与 `BRANCH_ARCHIVE_INDEX.md` 一致；检查恢复命令可行；确认未声称已备份不可访问项（服务器/其他电脑/数据集/VINO 等）。
- [ ] **H. 越权/隐私/大文件**：确认候选未更新 main/未关 PR/未删旧分支/未改保护；无凭据/密钥/权重/数据集/私密路径误入；备份不在 Git 中；`git diff --check` 问题如实。
- [ ] **I. 多 AI 独立复检原则**：AGENTS §2.1/§9/§10.7/§12、README、PROJECT_CONTEXT、STATUS、DECISION_LOG、清理报告是否一致、可执行，是否明确"执行 AI 不能仅凭自身检查认定完成；重要成果须其他 AI 实际证据复检；用户决定合入"。
- [ ] **J. 审查分支与最终五分支**：`cleanup-review-20261216` 是否被明确为临时分支、用完删除；旧 19 分支/3 PR 保留对照；未推送归档标签的现状是否如实说明、是否需在正式清理前推送。

## 5. 已知缺口/风险/未核实（执行方自认，请独立判断是否阻断）

1. **r03/redesign 独有代码未整树合入 main**（旧 `pointcloud_lab` 23+ 模块、39 个共享模块差异、19+ 测试、7+ 脚本仅在归档标签/备份）；理由是避免旧架构冲突与旧协议回流；文档/配置/记录/分析已并入，核心机制在 `experiments/` 有迁移版（部分未服务器验证）。**请判断这是否满足"重要代码/方案具有明确去向"；若认为不满足，请列出必须合入/修复的具体文件与理由。**
2. **归档标签未推送远端**（仅本地/备份）；旧分支仍在远端，故当前仍可对照；正式清理前须先推标签（见清理报告 §14）。
3. **未复跑完整测试/无 GPU**：81+ 测试仅跑关键 21 项 + 本地 15 项 + 文献 15 项；`experiments/`/`full_training/` 的真实训练入口未实跑；不把本地测试当真实训练验证。
4. **历史执行 provenance**：12-13 回执 `9c08646`/`c0cdabe` dirty 差异未上传；`184→129` 差额、PTv3 阶段日志、DITR TTA 数、H800 `probe.json` 等缺证；不重训补表、不伪造。
5. **数据/文档取舍**：`full_training/` 未扁平化到根 `experiments/`/`reproduction/`（避免大规模链接改写）；`FOUR_BRANCH_RESEARCH.md` 留在 `docs/`（广泛引用）并加讨论稿头注；`docs/archive/audits/20261216/reports/*` 保留工作路径引用；个别历史文档残留断链/尾部空白。
6. **备份 1.1GB 在本机**（含根目录分析/开题素材/`.wiscode`）；公开仓库只含文本证据副本与清单，不含大文件/zip/tar/数据集/权重。
7. **`github_claude/pointcloud` 脏工作区未 reset/clean**（保留原状）；补丁/文件/zip 在备份，5 文件已回补 main、HANDOFF 增量已归档；请确认无未保存修改遗漏。
8. **未覆盖**：服务器权重/日志/数据集；`pointcloud-data`（6.5GB）；VINO（93MB）；`ditr_repo`；其他电脑/其他 AI 未同步修改（无法从本机访问）；LFS/子模块（未使用）。
9. **本轮未关闭 PR、未改保护**：PR #4 为审查用 Draft，不是正式合入；main 保护策略（用户已选 enforce_admins=true）待正式清理阶段执行，本轮未改。
10. **历史审计中的原始尾部空白/断链**：`RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md`、`点云144项...md` 等原文导入，未改内容；链接残留仅外部/历史引用（7 处）。

## 6. 复检方式与报告

- 可直接在本 PR 以 **review / 评论**提交结论；或在自己的审查分支写复检报告（不要改 `cleanup-review-20261216` 或 `main`）。建议结论结构：
  1. **总体结论**：可进入正式整合 / 修复后可整合 / 阻断。
  2. **阻断合入项**：编号、证据（文件/行/提交/回执/命令）、影响、建议修复。
  3. **建议改进项**（非阻断）。
  4. **已核实通过项**（写明核对了什么、用什么证据）。
  5. **无法核实项**（原因/需要用户提供什么）。
- 复检期间约束：不合并/不更新 main、不关闭 PR #1–#3、不删/重设旧分支、不改权限/保护、不删备份、不启动服务器训练；不把"复检通过"视为用户已批准合入。
- 执行 AI 将逐项回应、修复（如有）并更新候选分支；由**用户**决定是否进入正式清理（清理报告 §14）。正式清理前不会关闭 PR #1–#3、删除旧分支或更新 main。
