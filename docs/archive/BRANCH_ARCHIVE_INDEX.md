> **后续核验（2026-12-16）**：远端已有 22 个归档标签（原 19 分支及三个候选/审查分支），独立镜像逐项核对 SHA 并读取代表性源码和回执；[清单与证据](../audits/cleanup_20261216/REMOTE_ARCHIVE_MANIFEST.tsv)。下文是清理前时点快照；其原本机备份当前不可访问，以下验证为原执行者记录，非本次独立复核。

# 分支归档索引（清理前 19 个远端分支）

> 记录时间：2026-12-16 16:40–18:30（Asia/Shanghai）。**清理前远端**（`https://github.com/66322/pointcloud`）共 19 个分支、0 个 tag、0 个 ruleset、仅 1 个协作者（66322）；本索引记录每个分支的完整 SHA、提交时间、与旧 `main@5e0092f` 的关系、归档标签与去向。
>
> **归档标签命名**：`archive/pre-cleanup-20261216/<branch>`，轻量标签，直接指向原分支 tip 的完整提交 SHA（不是 tag object）。已在本地镜像 `D:\大论文\pointcloud-backup-20261216\mirror\pointcloud.git` 创建并写入 bundle；**尚未 push 到远端**（待用户确认，见 [PROJECT_CLEANUP_REPORT_20261216.md](PROJECT_CLEANUP_REPORT_20261216.md) §14）。
>
> **关键结论**：7 个 `survey/*` 全为旧 main 祖先（零丢失）；`gemini`、`codex20261213` 已合入整理后 main；`deepseek/full-training` 的 7 个独有提交内容已由 `codex20261213` 整合并合入；`r01/r02/r03/redesign-*` 未整支合并，研究文档/配置/分析/记录已并入、独有代码以标签保存；`recovery/*` 的 12-04 补丁 5 文件已回补进 main。

## 1. 清理前 19 个分支总表

`ahead/behind` 相对旧 `main@5e0092f`；`独有` = 仅该分支可达、其他非 main 分支 tip 不可达的提交数（对 r01/r02/r03 为 0 是因为被下游分支包含；其自身增量见备注）。

| 分支 | 完整 SHA | 提交时间 (+08:00) | ahead/behind | 独有 | 归档标签 | 去向 |
|---|---|---|---:|---:|---|---|
| `main` | `5e0092fdf52940ffcc8e6f259947505d29c5ddf2` | 2026-12-11 15:22:00 | 0/0 | 0 | `archive/pre-cleanup-20261216/main` | 历史基线；整理后 main 保留其全部历史并新增合并/整理提交；清理后基线见 `baseline/post-cleanup-20261216` |
| `gemini` | `4fa9a01b138b2fff53a3cea258d57dbdd1db4ac1` | 2026-12-16 07:50:03 | 3/0 | 3 | `archive/pre-cleanup-20261216/gemini` | **已合入 main**（3 commits：v2.2 文献库 + B01–B03 + 24 卡 + 6 综合报告 + 路线图 + 取证审计；`docs/literature/` 整体进入 main，审计/路线图移至 `docs/audits/`） |
| `codex20261213` | `d0b0c092b6af996beab51f22cfff232c5c41eba5` | 2026-12-15 21:40:38 | 90/1 | 13 | `archive/pre-cleanup-20261216/codex20261213` | **已合入 main**（整合基线：`deepseek/refactor` 69 + 8 共享 + 13 独有；`full_training/` 整合版；12-13/14/15 回执与分析；A01/批量调度/preflight/续训修复） |
| `deepseek/refactor` | `a4a3a11edc051c700285addaa6ba6b68d5711743` | 2026-12-11 20:06:27 | 69/1 | 0 | `archive/pre-cleanup-20261216/deepseek/refactor` | **已包含于 codex20261213 → main**（`experiments/`、`reproduction/`、统一文档体系起点；另本地未推送 3 commits 见 §3） |
| `deepseek/full-training` | `e0406ca9b578c82aec59b0dd980eae8791e4d161` | 2026-12-15 19:05:53 | 84/1 | 7 | `archive/pre-cleanup-20261216/deepseek/full-training` | **已合入 main（作为祖先合并记录）**；7 个独有提交（§4 实验实现 + R01–R08/A01 队列 + STATUS）的内容已由 codex `49ec79e` 整合并经后续修复；冲突处采用 codex 更新版 |
| `codex/next-stage-code-dev-r01` | `bb47f391d0d59e12a7edb88500de66646e0b5a58` | 2026-12-03 19:11:56 | 5/14 | 0（r01 增量 5） | `archive/pre-cleanup-20261216/codex/next-stage-code-dev-r01` | **归档**（PR #1 head；未整支合并；相机布局/标准/文档评估后提取或归档；代码在标签） |
| `codex/research-model-dev-r02` | `a08b953cd283a02583550ba5bb57b5c316db39ad` | 2026-12-04 16:01:47 | 23/14 | 0（r01+18） | `archive/pre-cleanup-20261216/codex/research-model-dev-r02` | **归档**（PR #2 head；r01+18；完整包含于 r03 链；部分机制有迁移或模拟原型，具体差异见 `docs/audits/cleanup_20261216/MECHANISM_VERSIONS.md`） |
| `codex/claude-research-continuation-r03` | `b98446ea3ee096bb32d92601c8fea989f3adbb84` | 2026-12-06 21:48:52 | 50/4 | 0（r02+37；25 自有） | `archive/pre-cleanup-20261216/codex/claude-research-continuation-r03` | **归档**（PR #3 head；研究文档 3 份 + 配置 + 分析 + 审计已并入 main；独有代码/测试/脚本/runbook 在标签与 `docs/archive/r03/`） |
| `codex/redesign-202612-implementation` | `9c08646c5c7102ab59e3ab9d1aca6c65ea59a636` | 2026-12-10 10:27:47 | 64/1 | 3 | `archive/pre-cleanup-20261216/codex/redesign-202612-implementation` | **归档（12-11/12-13 回执 provenance）**；`IMPLEMENTATION.md`/`DECEMBER_TASK_IDS.txt`/README 已并入 `docs/research/redesign_202612/`；独有代码在标签 |
| `codex/redesign-202612-mechanisms` | `0c2fc36db252a4edf40fca1932ee93b61bbe9565` | 2026-12-09 21:00:16 | 65/1 | 4 | `archive/pre-cleanup-20261216/codex/redesign-202612-mechanisms` | **归档**；兄弟分支；语义槽/SPCD 已迁移为 `experiments/decoder/{semantic_slots,subpatch_decoding}`（无回执）；独有代码在标签；机制版 `IMPLEMENTATION.md` 归档为 `docs/archive/r03/IMPLEMENTATION_mechanisms_20261209.md` |
| `recovery/claude-applied-20261204` | `1dd9cb9445a9dc3f0fac7113ec22a8649e78a7bf` | 2026-12-04 23:50:14 | 1/10 | 1 | `archive/pre-cleanup-20261216/recovery/claude-applied-20261204` | **归档**；12-04 脏工作区 5 个代码文件的逐字恢复；**5 文件补丁已回补进整理后 main**（`pointcloud_lab/{metrics,phase4_methods,proposal_model,training_protocol}.py` + `tests/test_proposal.py`；测试通过） |
| `recovery/claude-local-20261204` | `2b2fb4b34c961199c36eef385c699444f901db3f` | 2026-12-04 23:40:09 | 1/10 | 1 | `archive/pre-cleanup-20261216/recovery/claude-local-20261204` | **归档**；仅存 244 行补丁 `records/recovery/claude_uncommitted_97caeb2.patch`（SHA-256 `bd262a78…f29716`）；`docs/research/claude_continuation_20261204.md` 引用其 SHA |
| `survey/autonomous-baseline-202612` | `03e8cb03712d198f4cdb6206b3705735f39a4227` | 2026-12-01 23:36:30 | 0/48 | 0 | `archive/pre-cleanup-20261216/survey/autonomous-baseline-202612` | **旧 main 祖先，内容零丢失**；仅保留标签 |
| `survey/deep-fusion-efficiency-202612` | `b94398da3a2eb7a38e8ba2b9caabeee85f9b2bfa` | 2026-12-01 12:45:33 | 0/67 | 0 | `archive/pre-cleanup-20261216/survey/deep-fusion-efficiency-202612` | 同上 |
| `survey/eval-rules-revision-202612` | `4ca7b596619cb52e895320182d09b350bf6c828b` | 2026-12-02 00:14:10 | 0/46 | 0 | `archive/pre-cleanup-20261216/survey/eval-rules-revision-202612` | 同上 |
| `survey/four-track-fusion-202612` | `c8ce0ec6584b5dd2fae168f60fecb2a665d52b9e` | 2026-12-01 17:14:34 | 0/57 | 0 | `archive/pre-cleanup-20261216/survey/four-track-fusion-202612` | 同上 |
| `survey/heterogeneous-sensor-fov` | `7c153aa4dc3f5c3ce661e390df7aaa73a91c6a2d` | 2026-11-30 23:52:52 | 0/74 | 0 | `archive/pre-cleanup-20261216/survey/heterogeneous-sensor-fov` | 同上 |
| `survey/research-deepening-20261202` | `26c489100016e1b26a6839e2b203cefd38b97583` | 2026-12-03 00:21:34 | 0/23 | 0 | `archive/pre-cleanup-20261216/survey/research-deepening-20261202` | 同上 |
| `survey/unimodal-transfer-202612` | `a0cafbe27793b93dcadd101c0c7a70c53001f86e` | 2026-12-01 18:59:00 | 0/54 | 0 | `archive/pre-cleanup-20261216/survey/unimodal-transfer-202612` | 同上 |

> 完整清单（分支、SHA、日期、作者、主题、标签、标签 SHA）：[backups manifest](audits/20261216/backup-manifest/branches_pre_cleanup.tsv) 与 [JSON](audits/20261216/backup-manifest/branches_pre_cleanup.json)。分支图（290 commits、包含关系、独有提交）：[audits/20261216/branch-analysis/branch_graph.md](audits/20261216/branch-analysis/branch_graph.md)。

## 2. 主题分组与资产去向

### 2.1 `survey/*`（7 个）
核验：`merge-base(tip, main@5e0092f) == tip`；`main..tip` ahead=0；`diff --diff-filter=D survey/tip main` = 0 个被删文件（仅 main 后续更新 M）。内容全部在旧 main 历史中，**无需 cherry-pick**；归档标签 + 备份即可。删除分支不丢任何提交。

### 2.2 `gemini`
旧 main + 3 提交（`8f1056a`、`60d841f`、`4fa9a01`）：`docs/literature/` v2.2（121 文件）、B01–B03 批次、24 文件卡、6 份综合报告、`THESIS_IMPROVEMENT_ROADMAP_20261216.md`、`CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`。已合入 main：`docs/literature/`（119 文件；审计/路线图移至 `docs/audits/`）；校验脚本复跑 PASS、`test_validate.py` 15/15（副本运行）。旧 `docs/research/literature_202611/` 为独立历史调研（冻结互链，不合并编号）。

### 2.3 `deepseek/refactor` → `deepseek/full-training` → `codex20261213`
- `deepseek/refactor`（ahead 69）全部包含于 `codex20261213`；引入 `experiments/`（24 个方案目录/146 文件）、`reproduction/`、统一文档（STATUS/EXPERIMENTS/REPRODUCTION/RESEARCH_PLAN/CHARTER/PROPOSALS）、18 守卫/72 断言、`select_tokens.py` 删除等。
- `deepseek/full-training`（ahead 84）= refactor + 8 共享 + 7 独有：`83115ba`（§6.1 尺度分工）、`f91344e`（模糊/一致性）、`acc2030`（深度辅助）、`ea3067f`（RGB 特征变体）、`8c44355`（学习式匹配）、`a7a5812`（STATUS）、`e0406ca`（R01–R08/A01 复现队列 + 条件项 + 队列总表）。**内容已全部在 codex `49ec79e` 及后续修复中**（`git diff --diff-filter=D e0406ca d0b0c09` 为空；5 个实验目录逐字节相同；44 文件差异均为 codex 更新：R01/R02 时间戳前缀、R08 解析、A01 evaluate、大图索引、DITR 续训等）。合并采用 ours 解决 18 AA + 1 UU 冲突，保留 full-training 为祖先。
- `codex20261213`（ahead 90）= refactor + 8 共享 + 13 独有（`699587d`、`b35b7f1`、`4d4ccb7`、`b97b8b5`、`76c131c`、`7bc67ac`、`3cd09c5`、`49ec79e`、`a6491b0`、`96efc94`、`65fa7d3`、`2449f40`、`d0b0c09`）。已作为整理后 main 的代码/记录基线合入。

### 2.4 `r01` / `r02` / `r03` 与 `redesign-*`（PR #1–#3 链）
- 未整支合并（会与 `experiments/` 新架构、旧协议文档、旧 `pointcloud_lab/` 大范围冲突；用户允许历史实现通过标签 + 源码索引保留）。详见 [PR_HISTORY.md](PR_HISTORY.md) 与 [R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md)。
- 已并入 main：研究文档 3 份（`docs/research/{claude_continuation_20261204,20261205_methods_r04,20261206_antigravity_mapping}.md`）、redesign `IMPLEMENTATION.md`/`DECEMBER_TASK_IDS.txt`/更新版 README、17 个历史配置（`configs/training/`）、6 个 records 文件 + 2 份更新 README + 更新版 `experiment_code_coverage.csv`、r03 旧总表/runbook/HANDOFF（`docs/archive/r03/`）。
- 代码/测试/脚本：归档标签；文件级索引见 [R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md)。
- **12-04 Claude 恢复补丁 5 文件已回补进 main**（`recovery/claude-applied-20261204@1dd9cb9` 的 `pointcloud_lab/{metrics,phase4_methods,proposal_model,training_protocol}.py` + `tests/test_proposal.py`），使 `docs/research/redesign_202612/{08,10,README}` 的“已实现”陈述与 main 代码一致；r03/redesign 的演进版（`p_offset_metric_local`、协方差、标定焦距等）仍在标签中，不冒充同一实现。

### 2.5 `recovery/*`
- `recovery/claude-applied-20261204@1dd9cb9` = 12-04 脏工作区 5 代码文件逐字恢复（旧基 `97caeb2`，+140/−6）；与 `github_claude/pointcloud` 及备份 `files/` SHA-256 全同。
- `recovery/claude-local-20261204@2b2fb4b` = 244 行补丁归档。
- `docs/HANDOFF.md` 的 12-09 增量（+31 行）仅存于脏工作区与备份 patch，已归档为 [HANDOFF_20261209_delta.md](HANDOFF_20261209_delta.md)；其科研/待办结论已在 `docs/research/redesign_202612/`。
- 本地 `github_claude/pointcloud` 脏工作区保留未动；补丁/文件副本与 `pointcloud.zip` 已备份（见 §5）。

## 3. 本地未推送 / 本地独有资产（不在 19 个远端分支中）

| 资产 | 位置/来源 | 处置 |
|---|---|---|
| 本地 `deepseek/refactor` 3 个未推送提交 | `7283ca2`（12-14 首批三项执行 docs/EXEC_20261214.md）、`42036cd`（评测侧大图入口 + `pointcloud_lab/official_ptv3*.py` + P1 `--plan-epochs`）、`839b0ec`（教师点对/关系损失 + 冻结学生修正头纯函数件 + 测试） | **已 cherry-pick 合入 main**（`docs/EXEC_20261214.md`、`pointcloud_lab/official_ptv3*.py`、`experiments/point/{teacher_relation,local_structure_residual}`、`experiments/fusion/frozen_student_correction`、tests）；15 项测试通过 |
| `github_claude/pointcloud` 6 个未提交修改 | docs/HANDOFF.md + 5 代码文件（补丁 285 行，SHA-256 `8b071ffa…`） | 5 代码文件已回补 main；HANDOFF 12-09 增量归档；补丁/文件/`pointcloud.zip` 在备份；工作区未改动 |
| `pointcloud-redesign-202612` 4 个未跟踪文件 | `AGENTS.new.md`、`EXPERIMENTS.yaml`、`scripts/check_manifest.py`、`scripts/run_all.py` | 归档于 `docs/archive/r03/redesign_worktree_untracked/` + 备份 tar；未接入 main（与现行规则/用户决定冲突，`cmd` 为 TODO；`check_manifest` 四数思路可后续重写） |
| 主仓库 11 个 unreachable commits | `git fsck --unreachable`（7 个 r01 重写残留树相同、`326e729`、`f7db49f`、`b612a63`、`e61912a` 均为可达提交的更早草稿） | **仅备份**（本地 `.git` tar；备份 `local-work/local-git/pointcloud-git-dir-20261216.tar.gz`）；无独立新资产，不建 main 引用 |
| 工作树 | `.work/review-codex20261213`（`871b7fd`）、`<redacted-user-path>/.codex/worktrees/redesign-202612/pointcloud`（`6bb5182`） | 均干净且提交可达；无需动作；不删除用户工作树 |

## 4. PR refs（备份中）

`git clone --mirror` 抓取了 GitHub 暴露的 `refs/pull/*`；远端 bundle 含：

| ref | SHA |
|---|---|
| `refs/pull/1/head` | `bb47f391d0d59e12a7edb88500de66646e0b5a58` |
| `refs/pull/1/merge` | `a9fc9f5eca88b6692afb68d85ff99a396679b9a5` |
| `refs/pull/2/head` | `a08b953cd283a02583550ba5bb57b5c316db39ad` |
| `refs/pull/2/merge` | `5b659d7f462d4474a571f318ab353aa403e8b26f` |
| `refs/pull/3/head` | `b98446ea3ee096bb32d92601c8fea989f3adbb84` |
| `refs/pull/3/merge` | `ff46a7077afa8aa560b772e65a2299bae3242307` |

PR 头分支与对应分支 tip 相同；PR merge ref 是 GitHub 生成的测试合并提交，供历史审计（不用于合入）。

## 5. 备份与恢复

- 备份目录：`D:\大论文\pointcloud-backup-20261216\`（仓库外）。
  - `mirror/pointcloud.git`：远端完整镜像（19 分支 + 19 归档标签 + 6 PR refs；`git fsck --full --strict` 通过）。
  - `bundles/pointcloud-remote-all-refs-20261216.bundle`：mirror `--all`（含归档标签与 PR refs）。
  - `bundles/pointcloud-local-repo-all-refs-20261216.bundle`：本地主仓库全部 refs（含未推送 `839b0ec` 与 worktree refs）。
  - `bundles/pointcloud-local-unpushed-deepseek-refactor-20261216.bundle`：仅未推送分支。
  - `local-work/local-git/*.tar.gz`：三个本地 `.git` 目录（含 unreachable/reflog）、redesign untracked、review-tmp。
  - `local-work/github_claude-pointcloud/`：未提交补丁、文件副本、status；`local-work/external/github_claude-pointcloud-20261204.zip`（补入的 12-04 工作区 zip，SHA-256 `87df2111…`）；`ditr_repo_paper_text.txt`。
  - `local-work/root-analysis-docs/`：根目录 12 篇分析 md、`代码与方案审计/`、`组会/`、`pointcloud分析/`（含 `.wiscode`、开题 PPT 等，仅备份不入 main）。
  - `manifest/`：分支/标签/文件 SHA-256、大小、本地清单；校验副本见 `docs/archive/audits/20261216/backup-manifest/`。
- 恢复单分支/文件（无需恢复整库）：
  ```bash
  # 从备份镜像（或远端推送标签后从 origin）读取
  git --git-dir=D:/大论文/pointcloud-backup-20261216/mirror/pointcloud.git \
      show archive/pre-cleanup-20261216/codex/claude-research-continuation-r03:pointcloud_lab/camera_layout.py
  # 恢复完整历史到新目录
  git clone --mirror D:/大论文/pointcloud-backup-20261216/mirror/pointcloud.git restore.git
  # 仅取某分支到工作目录（归档标签也可当 tree-ish）
  git --git-dir=D:/大论文/pointcloud-backup-20261216/mirror/pointcloud.git \
      archive archive/pre-cleanup-20261216/codex/redesign-202612-implementation | tar -x -C restore-dir
  # 从 bundle 恢复
  git clone --mirror D:/大论文/pointcloud-backup-20261216/bundles/pointcloud-remote-all-refs-20261216.bundle restore-from-bundle.git
  ```
- 恢复验证结果（详见 [backup-verification.md](audits/20261216/backup-verification.md)）：mirror fsck 通过；3 个 bundle `git bundle verify` 均 `okay`；独立目录恢复出 19 分支 + 19 标签 + 6 PR refs；19 个分支 SHA 与标签 SHA 全部与清理前清单一致（`branch_restore_fail=0`）；15 个关键历史文件可读（其中 1 个探针路径原本不存在，已改用 `local_slots.py`/`subpatch.py` 复验）；本地 bundle 恢复 `839b0ec` 与 3 个未推送提交可读；`github_claude` 补丁对 `360e7ec` `git apply --check` 通过；unreachable tar 中 11 个提交可读；`github_claude-pointcloud-20261204.zip` 已补入并记录 SHA-256。
- **未覆盖范围**（不声称已备份）：服务器权重/原始训练日志/数据集；`pointcloud-data`（6.5 GB SemanticSTF 与申请材料）；`github_claude/baseline/VINO`（93 MB 外部代码，可重新 clone `AdrianKruse/VINO@16c0c5c`）；`ditr_repo`（可重新 clone `RWTHVision/ditr@f66d1da`，untracked `_paper_text.txt` 已备份）；`开题/`、`论文/` 原始 PPT/论文文件；其他电脑/其他 AI 未同步至当前机器的本地修改（无法从本机访问，未覆盖）；Git LFS 实际对象（仓库 `.gitattributes` 为空，未使用 LFS）；无子模块（`.gitmodules` 不存在）。

## 6. 删除旧远端分支的前置条件（待用户确认）

1. 归档标签已 push 到远端，且逐个 `git rev-parse` 校验等于本表 SHA。
2. 备份验证通过（已完成，见 §5）；`main` 已更新为整理后提交并记录完整 SHA。
3. PR #1–#3 已按 [PR_HISTORY.md](PR_HISTORY.md) 处置（或用户明确同意后关闭）。
4. 远端 SHA 再次复查，与 2026-12-16 16:40 记录一致；若发现其他 AI/电脑/服务器的新提交，先保存并检查新成果，不直接覆盖。
5. 删除顺序：先删 `codex/*`、`deepseek/*` 等命名空间下旧分支，再创建顶层 `codex`、`deepseek`；`gemini` 当前旧 tip 是候选祖先，可快进；正式处理仍须用户授权并复核远端 SHA，禁止强推。
