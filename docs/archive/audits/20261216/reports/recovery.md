# Recovery / Claude 分支、本地脏工作区、不可达提交、外部依赖与旧分支依赖核查

- **作者**：teammate `recovery`（task-6）
- **完成时间**：2026-12-16 17:52 +08:00（Asia/Shanghai）
- **范围**：`recovery/claude-applied-20261204`、`recovery/claude-local-20261204`；`D:\大论文\github_claude\pointcloud` 6 个修改文件与备份补丁；`D:\大论文\pointcloud-redesign-202612` 4 个未跟踪文件；`D:\大论文\pointcloud` 11 个 unreachable commits；`.work/review-codex20261213` 与 codex worktree；外部依赖 `ditr_repo`/`VINO`/`pointcloud-data`；旧分支引用与同步说明；本地配置/凭据排查。
- **只读声明**：未修改任何仓库、worktree、`github_claude`、`gthub_deepseek`、备份目录；未访问服务器；未做任何远端写操作。所有验证在 `cleanup-staging/scratch/recovery/` 的副本上进行。CSV 见 `cleanup-staging/reports/recovery-assets.csv`；证据副本见 `cleanup-staging/scratch/recovery/`。

---

## 一、结论先行（TL;DR）

1. **`recovery/claude-applied-20261204@1dd9cb9` 是 2026-12-04 Claude 本地脏工作区 5 个代码文件的逐字恢复**：在 `97caeb2` 上 `+140/−6`（`pointcloud_lab/{metrics,phase4_methods,proposal_model,training_protocol}.py` + `tests/test_proposal.py`）。这 5 个文件与 `github_claude/pointcloud` 脏工作区、备份 `files/` **逐字节一致**（SHA-256 全同）。
2. **`recovery/claude-local-20261204@2b2fb4b` 只归档补丁文本**：新增 `records/recovery/claude_uncommitted_97caeb2.patch`（244 行），SHA-256 = `bd262a78…f29716`，与 `1dd9cb9` commit message 及 r03 文档记录一致；**不含** `docs/HANDOFF.md` 的 12-09 修改。
3. **`docs/HANDOFF.md` 的 12-09 增量（+31 行）是唯一未被任何分支/标签收录的恢复相关文本**：仅在 `github_claude/pointcloud` 脏工作区与备份 `github_claude-uncommitted.patch`（285 行，SHA-256 `8b071ffa…`）中；`github_claude/pointcloud.zip` 内的 HANDOFF 是 12-04 版（与 `1dd9cb9` 相同），不含 12-09。其实质内容已由 main 的 `docs/research/redesign_202612/{08,09,10,README,00,01,02,07}` 覆盖，**无独立科研事实丢失**；作为交接记录建议归档/保留备份。
4. **main tip (`5e0092f`) 并没有这 5 个代码改动**：`97caeb2..main` 对这 5 个文件零改动；`main` 中无 `paired_bootstrap_scene_miou` / `p_offset_metric` 实现。但 main 的 `docs/research/redesign_202612/08_reconciliation_with_code_and_ledger.md:40,60`、`10_codex_implementation_spec.md:47`、`README.md:44-45` 把它们描述为“已实现、未接线”。**这是 main 上的文档—代码不一致**。
5. **该 12-04 代码已被 r03/redesign 分支“逐项接入经过验证的语义”所吸收/演进**：`codex/claude-research-continuation-r03` 及其衍生的 `redesign-impl`、`redesign-mech` 已有 `paired_bootstrap_scene_miou` / `paired_scene_scenes`（`metrics.py:85,98`，更严格校验、`repeats=2000`）和 `METRIC_OFFSET_METHOD="p_offset_metric"` / `p_offset_metric_local` / 协方差臂（`training_protocol.py:8-13`、`proposal_model.py:51-67,180-227,297`），并有自身测试；r03 `docs/research/claude_continuation_20261204.md:5` 明言“恢复提交单独留档，研发分支逐项接入经过验证的语义”。因此：**若新 main 吸收 r03/redesign 内容，则 recovery 代码属已被覆盖（superseded），无需合入；若新 main 不吸收 r03/redesign，则需从 `1dd9cb9` 或补丁回补这 5 个文件，否则 main 的 08/10 文档指向不存在的实现。**
6. **补丁仍可无冲突回补**：用 main 快照的 5 个文件（与 `97caeb2` 相同）做 `git apply --check`：5 文件补丁 **通过**；含 HANDOFF 的 285 行备份补丁也 **通过**。在 `recovery/claude-applied` 快照副本上跑新增的两条测试：**2 tests OK（0.668s，CPU torch 2.15.0）**。
7. **11 个 unreachable commits 全部被可达提交覆盖，无独特资产**：
   - 7 个 12-03 r01 重写残留：`3d67081`= `bde7cb5`、`b7f654b`= `619093c`、`9559860`= `619093c`、`b5f6157`= `42a426d`、`1dc4e0f`= `42a426d`、`33fa4f5`= `8f95e27`、`8538f6f`= `8f95e27`（**树哈希完全相同**）；且不含 r01 最后的 `bb47f39` 修复。
   - `326e729` = `5fd4cd2`（树相同）。
   - `f7db49f`（12-09 20:54:22）是 `8daf782`（20:57:41，redesign-mech 可达）的**早期草稿**：仅 2 文件差异（runbook 一句 + `collect_december_recovery.py` 的 same-method 匹配/`match` 字段，后者是新增）。
   - `b612a63`（11-27 11:26:59）是 `fc03594`（12:37:35，main 可达）的**早期草稿**：仅新增分析小节 + 测试惰性 import，无内容丢失。
   - `e61912a`（12-14 11:20:04，committer 11:20:04）是本地未推送 `7283ca2`（committer 11:21:16，local `deepseek/refactor`）的**早期草稿**：仅 `docs/EXEC_20261214.md` 差 10+/8−（`7283ca2` 新增“行号约定”并把行号引用改为小节号，更完善）。
   - 建议：**仅作 backup-only 保留**（已含于 `local-work/local-git/pointcloud-git-dir-20261216.tar.gz` 与本地 `.git`），不必在 main 建引用/归档；`git gc/prune` 前若要再保险可在备份仓库建 `refs/backup/unreachable-*`（非必须）。
8. **`pointcloud-redesign-202612` 的 4 个未跟踪文件只在 worktree + 备份 tar 中，不在任何分支/标签/提交**：`AGENTS.new.md`（12-10 操作契约草稿）、`EXPERIMENTS.yaml`（X01/X02，`cmd` 为 TODO）、`scripts/check_manifest.py`（declared/present/completed/missing 四数自检）、`scripts/run_all.py`（逐项执行/失败隔离/`--shard`/`--retry-failed`）。已备份于 `local-work/local-git/pointcloud-redesign-untracked-20261216.tar.gz`（与 live SHA-256 已核对，见 CSV）。**独立价值有限但“清单四数”思路有价值**；`AGENTS.new.md`/YAML 与现行 AGENTS/用户最新决定冲突（见 §3），不建议原样合入；建议 archive+backup，若要采用 `check_manifest.py` 思路需按新 main 的 `runs/` 与分支规则重写。
9. **`github_claude/pointcloud.zip`（8,566,431 B，621 文件，12-04 20:50）是备份集的覆盖缺口**：含 `97caeb2` 基础上同一套 12-04 脏文件（5 代码文件与 `1dd9cb9` 相同，HANDOFF 为 12-04 版）、`.git`（`HEAD -> refs/heads/main=97caeb2`，`AUTO_MERGE=aa3bad7…`）、旧 `packed-refs`（r01/r02/origin main=97caeb2/5 个 survey + 旧 remote refs）。**未包含在 `pointcloud-backup-20261216/`**（`find` 无匹配）。建议补充只读复制进备份（约 8.5 MB），不必入 Git。
10. **外部依赖与数据不在 Git/备份，属预期但需登记缺口**：`ditr_repo`（RWTHVision/ditr @ `f66d1da`，untracked `_paper_text.txt` 已备份）、`VINO`（AdrianKruse/VINO @ `16c0c5c`，93 MB，未备份，可重新 clone；权重在 HF）、`pointcloud-data`（6.5 GB SemanticSTF + `数据申请邮件/ScanNet_TOS.pdf`，未备份/未入 Git）。服务器权重/日志/数据集未在本地、未访问（见 §5）。
11. **旧分支依赖集中在 r03/redesign/deepseek/codex20261213 文档**（main 的 `GITHUB_SYNC.md`/`PROPOSAL_RUNBOOK.md` 全部基于 `main`，清理后仍可用）。会实际报错的硬编码命令见 §6 表；另有本地/其他电脑的 upstream 跟踪、`codex`/`deepseek` 与旧 `codex/*`/`deepseek/*` 的 ref 命名冲突（须先删子分支再建顶层分支）、gemini 审计文档中的 `origin/*` 链接需改。给出了迁移方案草案。
12. **未发现凭据/密钥入库风险**：`.claude/settings.local.json` 只有 `permissions.allow` 6 条 Bash 白名单；无 `paths.local.json`、无 `.env`、无 `.git-credentials`；所有 remote 均为无内嵌凭据的 https 公共 URL。详见 §7。

---

## 二、证据：recovery 分支与 Claude 脏工作区（任务 1）

### 2.1 两个 recovery 分支

镜像/本地仓库均可读；快照 `cleanup-staging/refs/recovery_claude-applied-20261204/` 与 `.../recovery_claude-local-20261204/` 已存在；备份镜像已有标签：
`archive/pre-cleanup-20261216/recovery/claude-applied-20261204 -> 1dd9cb9445a9dc3f0fac7113ec22a8649e78a7bf`
`archive/pre-cleanup-20261216/recovery/claude-local-20261204 -> 2b2fb4b34c961199c36eef385c699444f901db3f`

| 分支 | commit | 父 | 变更 | 说明 |
|---|---|---|---|---|
| `recovery/claude-applied-20261204` | `1dd9cb9445a9dc3f0fac7113ec22a8649e78a7bf` | `97caeb2` | 5 files, +140/−6 | `M pointcloud_lab/metrics.py` (+50)、`phase4_methods.py` (+1)、`proposal_model.py` (+32/−3 左右)、`training_protocol.py` (+3/−1)、`tests/test_proposal.py` (+60/−1)；commit message：`Recover Claude working tree verbatim at 97caeb2` / `Archive: 2b2fb4b… Patch SHA-256: bd262a78…f29716` |
| `recovery/claude-local-20261204` | `2b2fb4b34c961199c36eef385c699444f901db3f` | `97caeb2` | 1 file, +244 | `A records/recovery/claude_uncommitted_97caeb2.patch`；message：`Archive recovered Claude local WIP patch without applying it` |

- 两个分支均 based on `97caeb2`、behind main 10；无其他新增文件。
- 补丁内容（`1dd9cb9` 与 `2b2fb4b` 内的 patch 均相同，5 文件 +140/−6）：
  - `metrics.py`：新增 `paired_bootstrap_scene_miou(reference, candidate, repeats=500, seed=20261101)`、`dump_scene_confusions`、`load_scene_confusions(payload, classes=16)`、`paired_scene_scenes(left, right, classes=16)`；后者当前为宽松返回 `None` 版本。
  - `proposal_model.py`：新增 `METRIC_KERNEL={"p_offset_metric"}`、`METRIC_RADIUS_M=.5`、`METRIC_GAIN=34.`、`METRIC_SCALE_RANGE=(.25,2.)`；候选采样按 `scale=(.5*34/z).clamp(.25,2)` 缩放 anchors/delta；`p_offset_metric` 同样跳过深度项；`BIDIRECTIONAL` 返回消息 `returned` 不再乘 incoming gate（修复双向门被两个 sigmoid 相乘压扁）。
  - `training_protocol.py`：`PROPOSAL_METHODS` 加入 `p_offset_metric`；`phase4_methods.py`：`DIRECT_CONTROLS["p_offset_metric"]="p_offset"`。
  - `tests/test_proposal.py`：新增 `test_metric_kernel_holds_a_physical_radius_across_depth`、`test_point_to_image_message_is_not_scaled_by_the_incoming_gate`。

### 2.2 与 `github_claude/pointcloud` 脏工作区的对应

- `git -C github_claude/pointcloud status --short`（复核，第二次确认）：`M docs/HANDOFF.md`、`M pointcloud_lab/{metrics,phase4_methods,proposal_model,training_protocol}.py`、`M tests/test_proposal.py`；`diff --stat` = 6 files, +171/−6；`HEAD=360e7ec`。
- 备份 `pointcloud-backup-20261216/local-work/github_claude-pointcloud/files/` 的 6 文件与 live 工作区 **SHA-256 全部相同**（`docs/HANDOFF.md`、5 个代码文件）。
- 5 个代码文件与 `1dd9cb9` 树中对应文件 **逐字节相同**（`diff -q`/SHA 核对；脚本见 scratch）。
- `docs/HANDOFF.md`：live/备份 = 12-09 更新版（含 `2026-12-09 第二轮方案设计…` 与 `2026-12-09 14:54+08 方案重设计专题…` 两节，+31 行）；`1dd9cb9`/`2b2fb4b` 的 HANDOFF 是 `97caeb2` 版（12-05 起），**不含** 12-09 两节。
- 备份 `github_claude-uncommitted.patch`（285 行，SHA-256 `8b071ffa…`）= 5 代码文件 + HANDOFF 12-09 增量；本地 `2b2fb4b` 的 patch（244 行，`bd262a78…`）= 仅 5 代码文件。`github_claude-staged.patch` 为 0 行（无暂存）。
- 结论：**`1dd9cb9` = 脏工作区 5 个代码文件的精确快照（旧基 `97caeb2`）；`2b2fb4b` = 5 文件补丁文本归档。HANDOFF 12-09 增量只存在于 live 脏文件与 285 行备份 patch。**

### 2.3 12-09 HANDOFF 增量内容与 main 的覆盖

- 全文在 `github_claude/pointcloud/docs/HANDOFF.md:3-34`（备份 patch 1-41 行）。内容：12-09 两轮 redesign 专题的完成项（`docs/research/redesign_202612/` 08/09/10 + README 修订）、6 条发现（F0=B33/B25、C1 须用 `p_offset_metric` 对照、I1=`b1_local_hires`、D-1 工具已实现未接线、撤销 SUF/DPA、SSD/OPR/DRE/ECF/CAF 复查）、未完成 T0-A/B/C、T1–T3、队列关系、本地未提交状态（12-04 5 文件）、下一步。
- main 已包含：`docs/research/redesign_202612/` 全部 12 个文件（`360e7ec` 加入）；对 12-09 各关键点逐一 grep：`b1_local_hires`、`paired_bootstrap_scene_miou`、`SUF`、`DPA`、`R1/盲点零向量`、`F0/B33`、`T0-A` 均命中（`00/01/02/07/08/09/10/README`）。
- main `docs/HANDOFF.md` 自 `8bd1c49`（12-05）后未再改，**没有** 12-09 两节；全部 12 个快照的 `docs/HANDOFF.md` grep `2026-12-09 第二轮方案设计` 均为 0。
- 因此：**12-09 HANDOFF 是“交接状态快照”，其科研/待办结论在 main 的 redesign 文档中重复存在；不构成独立科研资产丢失。** 建议：把 12-09 两节作为历史交接记录归档（`docs/archive/HANDOFF_20261209_delta.md` 或备份说明），或按需并入新 `docs/HANDOFF.md`；不要求合入 recovery 分支。

### 2.4 main 缺失代码 vs r03/redesign 的覆盖

- main tip 代码 grep：`paired_bootstrap_scene_miou|p_offset_metric|paired_scene_scenes` 在 `pointcloud_lab/`、`tests/` 命中 0（仅 docs 与 1 个 progress.json 提及 `p_offset_metric`）。`git log 97caeb2..main -- <5 files>` 为空。
- 全快照代码命中统计：`codex_claude-research-continuation-r03` 9 文件、`codex_redesign-202612-implementation` 8、`codex_redesign-202612-mechanisms` 9；其余（main、codex20261213、deepseek/*、gemini、r01、r02、recovery-local）0；`recovery-applied` 5。
- r03 演进实现：
  - `pointcloud_lab/metrics.py:85` `paired_scene_scenes`（要求两臂 scene 集合相同、≥2、support 相同，否则 `ValueError`）；`:98` `paired_bootstrap_scene_miou(reference, candidate, repeats=2000, seed=20261101)`（校验 shape/对齐/≥2，否则 `ValueError`）；`:67` `load_scene_confusions` 更严格（整数/非负/精确展平）。
  - `pointcloud_lab/training_protocol.py:8-13`：`METRIC_OFFSET_METHOD="p_offset_metric"`、`ADAPTIVE_METRIC_METHOD="p_offset_metric_local"`、`METRIC_OFFSET_METHODS`、`CALIBRATED_OFFSET_METHODS`；`PROPOSAL_METHODS` 含 `p_offset_metric`、`p_offset_metric_local`。
  - `pointcloud_lab/phase4_methods.py:201-205`：`p_offset_metric -> p_offset`、`p_offset_metric_local -> p_offset_metric`、协方差臂等。
  - `pointcloud_lab/proposal_model.py`：`METRIC_RADIUS_M=.5`、`METRIC_RADIUS_BINS_M=(.125…,.75)`、`local_metric_radius`、`projection_std_tokens`、`candidates(..., meters_per_token=None, radius_m=...)`、按标定焦距/深度换算；`returned` 不乘 incoming（`:339-357`）。
  - 对应 commits：`a816ddd Add independent proposal gates and calibrated metric offset controls`、`294a0cc Stream scene-paired evaluation and archive verified uncertainty evidence`、`0fcdbd3 Isolate metric template effects and add calibration covariance controls` 等（r03 链）。
  - 关键文档：`docs/research/claude_continuation_20261204.md:5`（r03/impl/mech 均有），明确 `2b2fb4b` 补丁 SHA-256 与 `1dd9cb9` 恢复，以及“研发分支逐项接入经过验证的语义”。同文还记录 `p_asym_independent`、`p_offset_metric` ↔ `p_offset`、场景配对 bootstrap 三项首批设计。
- **语义差异（需注意）**：applied 版 `p_offset_metric` 用 **固定** `METRIC_GAIN=34` 与 `.5m` 半径、`scale` clamp(.25,2)、`METRIC_KERNEL` 集合；r03 版改为按 `meters_per_token = z * patch / focal` 标定（更贴近真实相机内参），并新增局部半径/协方差/模板臂。因此 r03 不是逐字复制，而是**吸收并验证后的演进**；applied 版可作为“12-04 原始假设/设计来源”的 provenance 留档，不能当成 r03 的同义实现。

### 2.5 测试/可回补性验证

- 在 `scratch/recovery/applied-run/`（`recovery/claude-applied` 快照副本，17 MB）运行：
  `PYTHONPATH=. python -m unittest tests.test_proposal.FusionChecks.test_metric_kernel_holds_a_physical_radius_across_depth tests.test_proposal.FusionChecks.test_point_to_image_message_is_not_scaled_by_the_incoming_gate -v` → **Ran 2 tests in 0.668s — OK**（Python 3.11.9，torch 2.15.0+cpu）。未跑全套测试/harness（成本与时间）。
- `scratch/recovery/applytest/`：把 main 快照的 5 个文件放入独立目录，`git apply --check -p1 local-branch.patch` → **APPLIES CLEANLY**；`applytest2/` 加 HANDOFF 后对 285 行备份 patch → **FULL PATCH APPLIES CLEANLY**。因为 5 文件与 HANDOFF 在 `97caeb2..main` 均未改。

### 2.6 处置建议（recovery）

- **不需要把 recovery 分支合入 main**（内容已被 r03/redesign 演进覆盖；且 `2b2fb4b` 在旧基上会引入 12-04 旧状态，冲突/回退风险大于价值）。
- 保留方式：远端/本地已有 `archive/pre-cleanup-20261216/recovery/*` 轻量标签；建议清理时**保留 archive 标签（或至少保留 SHA 在 `BRANCH_ARCHIVE_INDEX.md`）**，删除远端 `recovery/*` 分支。`docs/research/claude_continuation_20261204.md:5` 引用了 `recovery/claude-local-20261204@2b2fb4b` 与 `recovery/claude-applied-20261204`，删除分支后这两个名字不可 `git show`；迁移时应把文字改为 SHA + archive 标签说明。
- **若最终新 main 不含 r03/redesign 代码**：必须从 `1dd9cb9`（或备份 patch）回补 5 个文件，否则 `docs/research/redesign_202612/{08,10,README}` 的“已实现”陈述与 main 不符；回补方式已验证无冲突。
- 归档建议：`docs/archive/BRANCH_ARCHIVE_INDEX.md` 记录两个 recovery 分支 + 补丁 SHA；可把 `github_claude-uncommitted.patch` 的 HANDOFF 增量另存 `docs/archive/HANDOFF_20261209_delta.md`（或并入交接文档），不把整包补丁塞入 main。
- `github_claude/pointcloud` 脏工作区：**当前不要 reset/clean**（用户/其他电脑可能还要用）；在确认 r03/redesign 已覆盖、HANDOFF 归档后，再由用户决定是否丢弃 5 代码文件修改/提交 HANDOFF；本报告只读。注意该工作区 HEAD 是 `360e7ec`（main 落后 tip 1 个 `5e0092f`）。

---

## 三、`pointcloud-redesign-202612` 未跟踪文件（任务 2）

位置：worktree `D:\大论文\pointcloud-redesign-202612`（HEAD `9c08646`，分支 `codex/redesign-202612-implementation`），`git status`：`?? AGENTS.new.md`、`?? EXPERIMENTS.yaml`、`?? scripts/check_manifest.py`、`?? scripts/run_all.py`；tracked diff 为空。备份：`pointcloud-backup-20261216/local-work/local-git/pointcloud-redesign-untracked-20261216.tar.gz`（4 文件）；`local-work/pointcloud-redesign-202612/` 只有 `worktree-state.txt`（记录 HEAD/分支/status，**不含文件副本**）。

| 文件 | 大小/时间 | 内容与价值 | 冲突/限制 |
|---|---|---|---|
| `AGENTS.new.md` | 6,433 B，12-10 11:31 | 12-10 起草的“操作契约”精简版：开工 60 秒（STATE.md ≤40 行、EXPERIMENTS.yaml）、工程预算（≤3 新文件/≤300 行/0 新依赖/0 新抽象）、完成判据=命令输出、`check_manifest.py` 四数、单入口 `python -m pointcloud_lab.run_training`、`runs/<run_id>/<unit>/status.json` 权威、禁止运行时依赖/调度器、探索代码放 `scratch/`、文档只有 `STATE.md`+`EXPERIMENTS.yaml`、GPU 0/1 + seed 20261101 + Batch 6 + 基线 82.48 + 服务器 `/home/jovyan/zzx/pointcloud`、`git pull --ff-only` | 与 main/现行 AGENTS.md 及用户 12-14 新决定冲突：Batch 6 统一各任务、标量 seed、GPU 只 0/1、硬性“文档只有两份/新增 Markdown 0”、把“回执/授权/冻结/SHA”一律视为历史术语；未反映 12-14“完整训练、各分支独立基线、Batch/Seed 不再跨任务强制统一”和 r03/redesign 的队列/回执机制。属早期草案 |
| `EXPERIMENTS.yaml` | 1,622 B，12-10 11:35 | 人工实验清单：`id/run_id/protocol/cmd/env/note`；X01 `x01_redesign_202612` → `configs/training/research_redesign_202612.json`；X02 `x02_b1_b25` → `configs/training/phase4_b1_b25_suite.json`；`cmd` 均为 `"TODO 填核实过的入口命令"`；历史 H01 为注释 | 两个 protocol：`research_redesign_202612.json` 仅在 redesign-impl/mech 有，main 无；`phase4_b1_b25_suite.json` main 有。条目未核实、未执行；无 `runs/` 目录。不能直接作为 main 资产 |
| `scripts/check_manifest.py` | 4,178 B | 对 `EXPERIMENTS.yaml` 做 declared/present/completed/missing 四数自检；兼容 `{"methods":[...]}` 旧 schema 与 `{"stages":[{"id","tests"}]}` 新 schema（后者正是 redesign 配置）；检查 `runs/<run_id>/<unit>/status.json`；`cmd` 未核实/缺 `run_id|protocol` 报错；退出码定义“没做完”；`--decl-only` | 依赖 PyYAML；以本地 `runs/` 为准（服务器产物不在仓库时 present=0）；目标 schema 是 redesign 配置，不是 main 现有 `experiments/` 体系；未实跑验证（缺 PyYAML 也未验证） |
| `scripts/run_all.py` | 6,532 B | 读同一 YAML，逐项执行 `cmd` 原字符串（`shell=True`, cwd=ROOT, timeout 48h），已完成/failed 默认跳过，`--retry-failed`、`--shard i/N`、日志 `runs/_status.jsonl`；不建 DAG、失败隔离 | 同样依赖 YAML/`check_manifest`；`cmd` 为 TODO 时全跳过；未验证真实入口；与 r03/redesign 的 `pointcloud_lab` 队列/`scripts/collect_server_receipts.py` 体系并存会造成“第二套调度” |

**是否已在任何分支/标签/提交**：`find cleanup-staging/refs -maxdepth 3` 对 4 个文件名零命中；6 个主要分支 `git ls-tree` 零命中；对 `cleanup-staging/refs/*` 文档/脚本 grep `EXPERIMENTS.yaml`/`check_manifest`/`run_all.py`/`STATE.md` 零命中（仅 git 对象/快照无）。结论：**只存在于该 worktree + 备份 tar，未进入任何分支历史。**

**与 codex20261213 / deepseek 实验架构比较**：
- codex20261213 / deepseek/full-training 的体系：`experiments/`（25 个实验目录 + `_runtime.py`）、`full_training/`（仅 full-training）、`docs/EXPERIMENTS.md`（288 项评测总表 + 去重口径）、`docs/EXPERIMENT_PROPOSALS.md`（四支完整训练方案）、`docs/RESEARCH_PLAN.md`（复盘）、`configs/training/*.json`、`scripts/start_training_experiments.sh` 等服务器启动脚本、`pointcloud_lab` 的 campaign/queue/`runs/` 产物；没有 YAML 清单、`STATE.md`、`check_manifest.py`、`run_all.py`。
- r03/redesign 的体系：`configs/training/*.json`（stages schema）、`pointcloud_lab` 队列/回执/资格校验/连续运行、`scripts/collect_server_receipts.py` 等；也没有 YAML 清单。
- 因此 4 文件是**一条未被采用的并行简化方案**：`check_manifest` 的“四数对账”有独立方法论价值（与 team 当前“不重新编号、保留路径”清查目标一致），但需适配新 main 的目录/入口与服务器 `runs/` 布局；`AGENTS.new.md` 与 `EXPERIMENTS.yaml` 不宜原样采纳。

**处置建议**：4 文件 **archive + backup-only**（备份 tar 已有；可在 `docs/archive/` 增加索引条目/副本或 `docs/archive/prototypes/redesign_202612/`；或在 `BRANCH_ARCHIVE_INDEX.md` 记录其 SHA-256 与 tar 路径）。如用户希望保留“清单四数”能力：由主集成者在新 main 上重写 `scripts/check_manifest.py`（去掉对 redesign 配置/`STATE.md` 的依赖，改为读取最终 `EXPERIMENTS.md`/队列或新的 `experiments.yaml`，并允许 `--runs-root` 指向服务器导出目录），不要直接合入这 4 个未跟踪文件（无提交历史、未验证）。

---

## 四、11 个 unreachable commits（任务 3）

- 获取：`git -C pointcloud fsck --unreachable --no-reflogs`（完整输出存 `scratch/recovery/fsck-unreachable.txt`）：11 个 commit + 若干 tree/blob。已整体保留在 `local-work/local-git/pointcloud-git-dir-20261216.tar.gz`（本地 `.git` 完整 tar）。
- 对比方法：`git rev-parse <c>^{tree}` + `git diff --stat`/`git diff`（对可达同名主题提交）。结果表：

| unreachable | 时间 | subject | 对应可达提交 | 树/差异 | 结论 |
|---|---|---|---|---|---|
| `3d67081` | 12-03 18:25:38 | feat: validate native camera layouts and isolate unsupported views | `bde7cb5`（r01） | **树相同** `92d9575…` | 重复（r01 重写/aborted rebase） |
| `b7f654b` | 12-03 18:25:40 | docs: establish the next-stage experiment implementation standard | `619093c`（r01） | **树相同** `3482c88…` | 重复 |
| `9559860` | 12-03 18:25:40 | 同上 | `619093c`（r01） | **树相同** | 重复（另一条重写链） |
| `b5f6157` | 12-03 18:25:42 | docs: reconcile coverage and verify pure-point experiment paths | `42a426d`（r01） | **树相同** `e22e8f7…` | 重复 |
| `1dc4e0f` | 12-03 18:25:42 | 同上 | `42a426d`（r01） | **树相同** | 重复 |
| `33fa4f5` | 12-03 18:25:44 | docs: prioritize next-stage research candidates and update handoff | `8f95e27`（r01） | **树相同** `08a579d…` | 重复 |
| `8538f6f` | 12-03 18:25:44 | 同上 | `8f95e27`（r01） | **树相同** | 重复 |
| `326e729` | 11-30 11:30:49 | Repair DITR experiment paths and unify Phase 4 execution | `5fd4cd2`（main 历史） | **树相同** `22ae8c3…` | 重复 |
| `f7db49f` | 12-09 20:54:22 | Capture historical DITR differences and effective optimizer settings | `8daf782`（redesign-mech）/`035505e`（redesign-impl） | 与 `8daf782` 同父 `269f855`，diff 2 文件 +5/−2；与 `035505e` 不同基不直接比 | **早期草稿**：`8daf782` 后 commit（20:57:41）加入 `collect_december_recovery.py` 的 same-method 匹配/`match` 字段与 runbook 一句；无独有内容 |
| `b612a63` | 11-27 11:26:59 | Run matched clean, dropout and alignment screens and audit past-view coverage | `fc03594`（main 历史） | 同父 `e567283`；diff 2 文件 +9/−2（`records/analyses/proposal_validation_20261126.md` 新增“2026-11-27 发布复核”6 行；`tests/test_resource_execution.py` 惰性 import） | **早期草稿**，`fc03594` 更晚更全，无内容丢失 |
| `e61912a` | 12-14 11:20:04 | docs: 12-14 首批三项的具体执行（教师 T/O-P-V 头/大图×偏航）与四个前置缺口 | 本地未推送 `7283ca2`（parent 均 `a4a3a11`） | 仅 `docs/EXEC_20261214.md` 差 10+/8−：`7283ca2` 加入“行号约定”并把 `:行号` 引用改为 12-14 版小节号/相对路径 | **早期草稿**；`7283ca2`（committer 11:21:16）更新，已随本地分支进 `pointcloud-local-repo-all-refs` 与 `local-git/pointcloud-git-dir` 备份；`e61912a` 无独有内容 |

- 备注：`7283ca2` 本身在本地 `deepseek/refactor` 上但**未推送**（属 task-2 范围）；`e61912a` 与它同主题，容易被误当成另一份工作；结论是 `e61912a` 可弃、`7283ca2` 是更新版。本报告不重复 task-2 对 3 个未推送 commits 的处置。
- **建议**：11 个 unreachable **全部 backup-only**（`.git` tar 已保存；`git fsck` 可复现），不需要为它们建 main 引用/归档；在 `docs/archive/BRANCH_ARCHIVE_INDEX.md` 加一小节“本地不可达对象”记录来源、11 个 SHA、对应可达提交与结论，防止以后误以为丢失。若希望备份仓库中可长期 `git show`，可在 `pointcloud-backup-20261216/mirror/pointcloud.git`（或恢复出的备份 `.git`）上建 `refs/backup/unreachable/<short>` 标签（仅本地备份，不推远端）；**不要**在 live 仓库 `git gc --prune`（当前未做）。

---

## 五、Worktree 与外部依赖（任务 4/5）

### 5.1 Worktrees

| 位置 | HEAD | 状态 | 可达性 | 处置 |
|---|---|---|---|---|
| `.work/review-codex20261213` | `871b7fd`（detached） | `git status --porcelain --branch` 仅 `## HEAD (no branch)`（干净） | 本地 `cleanup/integration-20261216`、`origin/codex20261213`、`origin/deepseek/full-training` 可达（`git branch -a --contains 871b7fd`） | 无需数据保护；清理后可按需 `git worktree remove`/`prune`；其中 `871b7fd` 是 12-14 规划文档版本，内容随 codex 分支保留 |
| `<redacted-user-path>/.codex/worktrees/redesign-202612/pointcloud` | `6bb5182`（detached） | 干净 | `origin/codex/redesign-202612-implementation`、`origin/codex/redesign-202612-mechanisms` 可达 | 同上；无独立资产 |
| `D:/大论文/pointcloud-integration-20261216`（新发现，briefing 之后创建） | `12c07a5`/`c740b2c`，本地 `cleanup/integration-20261216`（ahead origin/main 106，含恢复提交） | 非本任务范围，未动 | 本地新建集成分支 | 提示：这是当前集成工作区，清理/删除 worktree 时勿误删；由 lead/integrator 处理 |

- 补充：`pointcloud` 本地 `git worktree list` 还列出 `pointcloud-next-stage-r01`、`pointcloud-perf-20261202`、`pointcloud-redesign-202612`、`pointcloud-research-model-r02`；均非本任务，未动。

### 5.2 外部依赖

| 资产 | 位置/版本 | 状态/来源 | 为什么不在 Git/备份 | 覆盖缺口与建议 |
|---|---|---|---|---|
| `ditr_repo` | `D:\大论文\ditr_repo`；origin `https://github.com/RWTHVision/ditr.git`；HEAD `f66d1da`（完整 pin `f66d1dadb82e97ded7750567a043e4783305b01c`，见 r03 `PHASE4_MAINTENANCE_RUNBOOK.md` 的 `expected_upstream_commit`/`clean_ditr=/home/jovyan/zzx/DITR_diagnostics_f66d1da`；`docs/EXPERIMENTS.md` 记为 DITR @ `f66d1da`） | 工作区仅 `?? _paper_text.txt`（70,750 B，论文原文文本提取）；`.idea/` 等本地目录；`main...origin/main` | 外部作者仓库，Pin 固定即可重现；不应复制进 pointcloud Git | **`_paper_text.txt` 已备份**在 `local-work/external/ditr_repo_paper_text.txt`；代码本体未备份但可 `git clone` + checkout pin（公开）。建议在 `EXTERNAL_DEPS.md` 记录 pin 与论文文本的备份位置/许可注意（论文原文勿推公开仓库）。 |
| `github_claude/baseline/VINO` | `https://github.com/AdrianKruse/VINO.git` @ `16c0c5c`（完整 `16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2`，r03 `claude_continuation_20261204.md` 明确 pin）；93 MB；工作区干净 | 外部作者代码；weights 目录本地为空，权重在 HF `adrkruse/VINO` | 外部 baseline，非点云仓库内容；完整权重不应入 Git | **未备份**（backup `local-work/external/` 只有 paper text）。缺口：可重新 clone（公开）但离线时不可用；建议在备份中增加源码 tar（93 MB 可接受）或至少在外部依赖清单登记 URL+pin；权重需按 HF 许可另行获取。 |
| `pointcloud-data` | `D:\大论文\pointcloud-data`，6.5 GB：`SemanticSTF/` + `数据申请邮件/ScanNet_TOS.pdf`（17,893 B，12-12） | 本地数据副本，非 Git | 数据集体积大、许可/ToS 约束；不进 Git/备份 | **未备份**（briefing 已列“未覆盖/不备份”）。缺口：本地数据损坏/丢失需重新申请/下载；`ScanNet_TOS.pdf` 属协议/申请材料，建议至少备份该 PDF 与数据清单/校验清单（不含数据本体）；r03 代码默认 `data_root` 等见 `configs/paths.server.example.json`/服务器 paths.local。 |
| 服务器资产 | `/home/jovyan/zzx/pointcloud/runs/...`（权重、断点、完整日志、逐点预测）、`/home/jovyan/zzx/DITR_diagnostics_f66d1da` 等 | 未访问（无 SSH 授权） | 体积/凭据/服务器本地 | 未核实；`GITHUB_SYNC.md` 明确完整产物留服务器；备份不含。清理不得影响服务器已有 run（`git pull` 不改 run 快照）。 |
| 其他未纳入本任务外部项 | `github_claude/pointcloud.zip`（见 §2/§9）、`pointcloud-backup-20261216` 本身 | — | — | zip 未备份，建议补；见 §1 第 9 条。 |

---

## 六、旧分支/同步说明依赖与迁移计划（任务 6）

### 6.1 main（保留分支）内：全部兼容 `main`，无需改命令

- `docs/GITHUB_SYNC.md:9,39-40,79`：`git pull --ff-only`、`git push origin main`；`:40` 等；`git clone --branch main`（`PROPOSAL_RUNBOOK.md:24`）、`git switch main`（`:485`）、`git push origin main`（`:585,:1030`）、`git pull --ff-only origin main`（多处）。清理旧分支不影响。
- `AGENTS.md:23` `git pull --ff-only`；`:131` 指向 `GITHUB_SYNC`；`README.md:16` 指向同步约定。均基于 main。
- 例外：`main` 的 `docs/CODE_IMPLEMENTATION_ROADMAP.md:5` 等 prose 提到 `Draft PR #2`/r03 分支及“尚未合入 main”，属历史描述，非命令；清理 PR 后建议更新（属 codex-r03 范围）。
- `main` 没有硬编码 `codex/*`、`deepseek/*`、`recovery/*`、`origin/<old>` 的可执行命令。

### 6.2 会在清理后**报错**的硬编码（需改）

| 分支/文件:行 | 现内容 | 清理后问题 | 迁移建议 |
|---|---|---|---|
| r03 `docs/CONTINUOUS_CAMPAIGN_RUNBOOK.md:20,23`（impl/mech 同文件同样内容） | `branch=codex/claude-research-continuation-r03`；`git -C "$lab" switch --detach "origin/$branch"` | r03 删除后 `origin/codex/claude-research-continuation-r03` 不存在，clone/switch 失败 | 改为最终分支（如 `branch=claude` 或 `codex`/`main`）或直接 `switch --detach <SHA>`（记录已审核 SHA）；若用户要求“四工作分支与 main 同提交”，用 `origin/main`/`origin/claude` |
| r03/impl/mech `docs/CONTINUOUS_CAMPAIGN_RUNBOOK.md:77`；`docs/PHASE4_MAINTENANCE_RUNBOOK.md:51` | `git fetch origin refs/heads/codex/research-model-dev-r02`，随后 `worktree add ... FETCH_HEAD`/`git rev-parse FETCH_HEAD` | r02 删除后 fetch 失败；部署/CPU 预检无法启动 | 改为 `git fetch origin <最终分支>`（如 `codex`/`main`）或 `git fetch origin <SHA>`；把 `repair_sha` 固定为 SHA；`clean_ditr` 路径保留 |
| mech `docs/CONTINUOUS_CAMPAIGN_RUNBOOK.md:271` | `git clone --single-branch --branch codex/redesign-202612-implementation ...` | impl 删除后失败 | 改为最终分支（如 `claude`/`codex`/`main`）或去掉 `--single-branch --branch` 后 `switch --detach <SHA>` |
| impl `docs/CONTINUOUS_CAMPAIGN_RUNBOOK.md:374`；mech `:434` | `git -C "$publish" push origin HEAD:"refs/heads/codex/server-receipts-$name"` | 会在远端创建 `codex/server-receipts-*` 临时分支；若最终仅保留 `codex`（无子命名空间）/按策略会留下临时分支；且与顶层 `codex` 分支名 D/F 冲突 | 改为推到最终回执去向（`main`，或按用户确认的 `codex`/`claude` 分支），或改为 PR/不上传临时分支；**须避免在保留顶层 `codex`/`deepseek` 后再创建 `codex/*`/`deepseek/*` ref**（Git 会因 D/F 冲突拒绝建顶层分支/子 ref） |
| r03/impl/mech `docs/CODE_IMPLEMENTATION_ROADMAP.md:97` | prose：`r02 分支 codex/research-model-dev-r02`、`PR #1`、`PR #2` | 仅链接/指代失效，不阻断执行 | 改为 `archive/pre-cleanup-20261216/codex/research-model-dev-r02` 或 SHA；PR 清理见 PR 报告 |
| r03/impl/mech `docs/HANDOFF.md:70,117,124,129,137,144` 等 | 引用 PR #1–#3、`recovery/claude-*`、`codex/...`、`Draft PR #2` | 历史记录；链接/分支名失效 | 保留历史文本，加“archive 标签/SHA”说明；或统一迁移到新 HANDOFF |
| r03/impl/mech `docs/research/claude_continuation_20261204.md:5` | `recovery/claude-local-20261204@2b2fb4b`、`recovery/claude-applied-20261204` | 分支删除后 `git show` 失败 | 改为 `archive/pre-cleanup-20261216/recovery/claude-local-20261204@2b2fb4b`（或 SHA `2b2fb4b…`）与 `1dd9cb9…` |
| codex20261213 / deepseek/full-training `docs/STATUS.md:30,34,43`、`README.md:5`、`AGENTS.md:58` | “本分支以 `deepseek/refactor` 的 `a4a3a11` 为起点”；“服务器记录同步到 codex20261213”；“只将本次生成的目录推到 `codex20261213`”；“另查 `codex20261213` 的轻量补充记录” | **push 指令指向将被删除的分支**；新 AI 按此操作会失败；README 分支身份描述过时 | 统一改为最终 `codex`/`deepseek`（用户保留的顶层分支）或 `main`；历史身份说明改为“原 `codex20261213`/`deepseek/full-training` 已并入 <最终分支>，见 archive 标签”；`AGENTS.md:58` 查询路径改为 `main`+最终分支；`EXPERIMENTS.md:4`、`RESEARCH_PLAN.md:712` 的 GitHub 链接含固定 SHA（`5e0092f`/`55339d4`）保留，但 `tree/codex20261213` 链接（`docs/STATUS.md:34`）需替换 |
| gemini `docs/literature/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md:4,185,247-249,56,74,87,94` | 正文/链接引用 `origin/main`、`origin/codex/research-model-dev-r02`、`origin/codex/redesign-202612-mechanisms`、`origin/deepseek/full-training`（含行号定位） | 删除远端分支后这些 `origin/*` 引用不可解析；审计可追溯性下降 | 改为 `archive/pre-cleanup-20261216/<branch>@<SHA>` 或 `main@<SHA>`/最终分支+固定 SHA；审计结论文字本身保留（同一提交内容可通过 SHA/标签定位） |
| `github_claude`/`gthub_deepseek` 本地 clone 与 `pointcloud` worktrees | `gthub_deepseek` 本地 `deepseek/refactor` 跟踪 `origin/deepseek/refactor`；`gthub_deepseek main` 与 origin 分叉（ahead 60/behind 1，历史遗留）；`pointcloud` 本地 `codex/next-stage-code-dev-r01`、`codex/redesign-*`、`codex/research-model-dev-r02` 跟踪将删的 remote；`deepseek/refactor` 无 upstream；`perf/ditr-diagnostics-20261202` 跟踪 `origin/main`（安全） | 删远端后 `git pull --ff-only` 在这些分支报 no upstream/无跟踪；`git fetch --prune` 会删 stale remote refs | 迁移步骤见 §6.3；`gthub_deepseek` 的 60 个本地 commits 是否已由 `e0406ca`/codex 覆盖由 task-2/lead 确认（不在本任务范围，只标记） |
| 服务器已有检出 | 例如 `/home/jovyan/zzx/pointcloud`（main）、`workspace/recovery/future_*`（旧 runbook 的 detached r03）、`pointcloud_continuous_r01`、`pointcloud_r03_diagnostic_repair_01`、`pointcloud_ptv3_official` 等 | 已有 detached/SHA 固定的目录**继续可用**；按旧 runbook 新克隆/新 fetch 才失败 | 保留现有目录与 run 快照；新部署改用更新后的 runbook；`git pull --ff-only` 在 main 工作树仍安全（但若本地 checkout 在已删分支，先切分支） |
| 其他电脑 | 可能 checkout 在 `codex20261213`、`deepseek/full-training`、`deepseek/refactor`、`codex/*` 或 `recovery/*`；按 `GITHUB_SYNC.md` 执行 `git pull --ff-only` | 上游删除后 pull 失败（remote ref 被 prune 后）；分辨率/推送目标 `codex20261213` 失效 | §6.3 迁移指引；清理前先通知另一台电脑 fetch/切分支，或保留 archive 标签便于切换 |

> 说明：`PROPOSAL_RUNBOOK.md` 中 `git push origin main` / `clone --branch main`、`RUNBOOK.md`/`CAMPAIGN_RUNBOOK.md`/`TRAINING_RUNBOOK.md` 中 `git -c credential.helper= push origin main` 均是 `main`，不受删分支影响。`docs/archive/GITHUB_SYNC.md` 为历史归档，非当前操作入口。

### 6.3 迁移方案（建议，待用户确认后由 lead/integrator 执行；本报告未做任何远端/仓库写）

**A. 远端清理顺序（关键：先删子命名空间，再建顶层分支）**
1. 在用户确认前保留现有 `archive/pre-cleanup-20261216/<branch>` 标签（备份 mirror 已有；如远端也要，需用户批准后 `git push origin 'refs/tags/archive/pre-cleanup-20261216/*'`，或至少把 SHA 表写入 `docs/archive/BRANCH_ARCHIVE_INDEX.md`）。
2. 删除远端旧分支（待批准）：`recovery/claude-applied-20261204`、`recovery/claude-local-20261204`、`codex/next-stage-code-dev-r01`、`codex/research-model-dev-r02`、`codex/claude-research-continuation-r03`、`codex/redesign-202612-implementation`、`codex/redesign-202612-mechanisms`、`deepseek/refactor`、`deepseek/full-training`、`codex20261213`、`survey/*` 7 个（全部已在 main 历史或归档），以及若存在 `codex/server-receipts-*` 临时分支。
3. **先删 `refs/heads/codex/*`、`refs/heads/deepseek/*` 后**，再创建/更新顶层 `codex`、`deepseek`、`claude`、`gemini`、`main`（Git 不允许 `refs/heads/codex` 与 `refs/heads/codex/...` 同时存在；`refs/heads/deepseek` 同理）。用户目标：最终仅 `main`、`codex`、`gemini`、`deepseek`、`claude`；四个工作分支初始化时与整理后 main 指向同一提交。
4. 若 `claude` 分支需要保留 recovery 语义：可直接指向新 main（r03/redesign 内容已入 main 后无需 recovery）；如需保留原始恢复提交，用 archive 标签/SHA，不改写历史。

**B. 文档/代码改动（可做成一个迁移 PR/commit，保留历史）**
- 逐项处理 §6.2 表格：r03/impl/mech 的 `CONTINUOUS_CAMPAIGN_RUNBOOK`、`PHASE4_MAINTENANCE_RUNBOOK`、`CODE_IMPLEMENTATION_ROADMAP`、`claude_continuation_20261204.md`、`HANDOFF`；codex20261213/deepseek 的 `STATUS/README/AGENTS`；gemini 的 forensic audit 引用。统一规则：
  - 可执行命令：`origin/<旧分支>` → `origin/main`（或最终 `codex`/`claude`/`deepseek`）或固定 SHA；`fetch origin refs/heads/<旧>` → `fetch origin <新>`；临时 `codex/server-receipts-*` push → `main`（或保留但需用户确认分支策略，避免与 `codex` 顶层冲突）。
  - 可追溯引用：`branch@SHA` 或 `archive/pre-cleanup-20261216/<branch>`；不删除历史文本，只加“已归档/已并入”前缀。
  - codex20261213/deepseek `STATUS.md` 的“推到 codex20261213”改为最终分支；`README.md` 身份句改为“原分支已并入”。
- 在 `docs/GITHUB_SYNC.md` 增加“清理后分支约定”：最终分支表、新工作流程（`git switch main` 或 `codex`/`claude`；`git pull --ff-only`；回执提交到 main/最终分支；不再创建 `codex/*` 子分支）；把 `GITHUB_SYNC.md` 的 `git push origin main` 保留。
- 在 `docs/archive/BRANCH_ARCHIVE_INDEX.md` 写：旧分支 → 归档标签 → SHA → 原用途/替代入口；包括 recovery、11 个 unreachable、4 个 redesign untracked 的备份位置、zip、外部依赖。

**C. 本地/其他电脑/服务器迁移**
- 每台机器：`git fetch --prune origin` → `git switch main`（或 `codex`/`claude`/`deepseek`）→ `git pull --ff-only`；旧本地分支可保留为 archive 或删除（删前确认无未推送 commits）；worktree 逐个 `git worktree repair`/`remove`；`git branch --set-upstream-to=origin/<new>`。
- `gthub_deepseek`：先确认本地 `deepseek/refactor` 与 `main` 的未推送内容（`a4a3a11` 远端已有；本地 main ahead 60 可能旧）→ 切到 `codex`/`main`；`github_claude` 仅 main，切新 main 前先保存/决定 6 个修改（见 §2.6）。
- 服务器：现有 `workspace/recovery/future_*` 等 detached 检出不用动；如需新部署，按更新后的 runbook 用最终分支或 SHA；`/home/jovyan/zzx/pointcloud` 保持 main 工作树可继续 `git pull --ff-only`（在删除远端旧分支前先 `git remote set-branches` 或 `fetch --prune`；若本地当前分支在已删分支则先切 `main`）。旧 run 的执行快照/`code/` 目录均在服务器且不随 `git pull` 改变，不受影响。
- 回执上传：现有 `scripts/collect_server_receipts.py`/`collect_december_recovery.py` 均不硬编码分支，只依赖 run 目录；仅 runbook 中的 git 命令与 `push` 目标需改。`push origin HEAD:main`（r03 runbook:147）在清理后仍安全。

---

## 七、`.claude/settings.local.json` 与本地配置/凭据排查（任务 7）

- `D:\大论文\.claude\settings.local.json`（工作区根目录，**不在** `pointcloud` 仓库内）：
  - 结构：`{"permissions": {"allow": [...]}}`，`allow` 共 6 条 Bash 白名单：`Bash(conda env *)`、`Bash(python -c "import sys; print\(sys.executable\)")`、`Bash(python -m pip list)`、`Bash(sed -E 's/.*pointcloud_lab\\.//')`、`Bash(sed -E 's/^[[:space:]]+//')`、`Bash(awk 'NR>=60 && NR<=140' AGENTS.md)`。
  - **无 token/密码/URL/凭证/服务器密钥**；仅本地工具权限白名单。**不要**把 `.claude/` 或该文件提交进 main/上传公开仓库（属机器本地配置，非项目资产）。
- 未发现：`configs/paths.local.json`（本地不存在；main 只有 `configs/paths.server.example.json`/占位示例，无凭据；服务器/其他电脑另行生成）、`.env`、`.netrc`、`.git-credentials`（`~/.git-credentials` 不存在）、`*.pem/*.key`、`credentials*`。
- 远端 URL：`pointcloud`、`github_claude`、`gthub_deepseek`、`pointcloud-redesign`、`.work/review` 均 `https://github.com/66322/pointcloud.git`，无内嵌凭据；`ditr_repo`/`VINO` 为公开上游 HTTPS。`.git/config` 只含公共 URL 与分支映射；`~` 未发现凭据文件。
- `_dsh_bootstrap/ponytail/benchmarks/.env.example` 为示例文件（非真实凭据），不在 pointcloud 仓库。
- 提醒：备份目录 `local-work/local-git/*` 与 `github_claude/pointcloud.zip` 内含 `.git` 与本地提交身份（`<redacted-email>`、`66322` noreply、本机路径），属备份资料，**不得推送到公开仓库**（非密钥，但含个人/机器信息）；`pointcloud.zip` 中 `.git/config` 亦只有公共 URL。

---

## 八、未核实项 / 风险

1. **未运行全量测试**：只跑了 applied 的两条新测试；未在 r03/redesign 上复跑其 `paired`/`p_offset_metric` 测试（由 codex-r03 队友负责）；未验证 `check_manifest.py`/`run_all.py`（缺 PyYAML/无 runs/`cmd` TODO），仅做静态阅读。
2. **服务器状态/已有目录**未核实（未访问）；§6 中服务器目录名来自旧 runbook 文本，实际是否存在/是否仍被使用需用户确认。
3. `gthub_deepseek` 本地 `main` 与 `deepseek/refactor` 的 60/84 commits 关系由 task-2 分析；本报告只指出 upstream 删除会破坏其 `git pull`。
4. `pointcloud-data` 是否可从公开/申请渠道重新获取未核实；`ScanNet_TOS.pdf` 内容未读取（仅文件名/大小）。
5. `e61912a` 与 `7283ca2` 的先后由 committer 时间与 diff 方向判断（author date 相同）；若两版有用户偏好差异，需以内容审阅为准（`7283ca2` 明确增加行号约定，判断为修订版）。
6. `f7db49f` 与 `035505e` 分属不同父链，无法简单判定“同一补丁”；但与同父的 `8daf782` 对比证明其无独有内容（`8daf782` 可达）；`035505e` 是 impl 链上同名主题，另有其独立增量（属 codex-r03 范围）。
7. 旧分支 `codex`/`deepseek` 顶层命名与子命名空间 D/F 冲突是 Git ref 存储行为；实际创建时请以 `git check-ref-format --branch` + 远端试建确认（未在远端试，遵守只读）。
8. `github_claude/pointcloud.zip` 内容只做了关键文件哈希/ref 抽查（未解压全量审计其 `.git` objects/reflog）；建议备份时整体复制，不必逐对象核验。

---

## 九、建议的后续动作（本任务产出物之外）

1. **lead 决策点**：新 main 是否吸收 r03/redesign 代码。若否 → 回补 `1dd9cb9` 5 文件（补丁已验证可 clean apply）；若是 → recovery 仅 archive/provenance，保留 archive 标签 & `claude_continuation` 文档 SHA 说明。
2. **备份补充**：把 `D:\大论文\github_claude\pointcloud.zip`（8.5 MB）复制到 `pointcloud-backup-20261216/local-work/external/` 或 `local-work/github_claude/`；可选把 VINO 源码 tar（93 MB）与 `pointcloud-data/数据申请邮件/ScanNet_TOS.pdf` 纳入备份；核对 `pointcloud-redesign-untracked` tar 的 SHA-256 与 live 一致（本次已核）。
3. **归档文本**：在 `docs/archive/` 增加 `HANDOFF_20261209_delta.md`（12-09 两节，来自备份 patch/当前 live HANDOFF）与 `BRANCH_ARCHIVE_INDEX.md` 中 recovery/11 unreachable/4 untracked/zip 条目；在 `docs/research/claude_continuation_20261204.md` 把 recovery 分支名改为 archive 标签/SHA。
4. **迁移 PR**：按 §6.2/§6.3 修改 r03/impl/mech、codex20261213/deepseek、gemini 的旧分支引用与 push 目标；更新 `GITHUB_SYNC.md` 加“清理后分支约定”；`docs/STATUS.md`/`README`/`AGENTS` 的分支身份说明。
5. **cleanup 后**：`git fetch --prune` 后再删本地/其他电脑 stale 分支；`pointcloud-integration-20261216` 与 `cleanup/integration-20261216` 为当前集成工作区，勿误删；`.work/review-codex20261213` 与 codex worktree 可清理（无独有数据）。
6. **不要**在用户确认前：reset/clean `github_claude` 脏工作区、删除 `recovery/*` 远端、push archive 标签、动 `pointcloud-backup-20261216`、动 `github_claude/pointcloud.zip`（只读复制建议由用户/备份负责人执行）。

---

## 十、证据文件索引（scratch/recovery）

- `fsck-unreachable.txt`：`git fsck --unreachable --no-reflogs` 原始输出（11 commits）。
- `local-branch.patch`：从 `recovery/claude-local-20261204:records/recovery/claude_uncommitted_97caeb2.patch` 提取的 5 文件补丁（SHA-256 `bd262a78…`）。
- `applied_<file>`：从 `recovery/claude-applied-20261204` 提取的 5 个文件（用于与 live/备份逐字节比对）。
- `applytest/`、`applytest2/`：在 main 快照 5 文件（及 HANDOFF）上做 `git apply --check` 的副本（均干净通过）。
- `applied-run/`：applied 快照副本，用于跑两条新测试（2 tests OK）。
- 备份侧（只读，未改）：`pointcloud-backup-20261216/local-work/github_claude-pointcloud/{github_claude-uncommitted.patch,files/,diffstat.txt,git-status.txt,HEAD.txt}`；`local-work/external/ditr_repo_paper_text.txt`；`local-work/local-git/pointcloud-redesign-untracked-20261216.tar.gz`、`pointcloud-git-dir-20261216.tar.gz`；`mirror/pointcloud.git` 的 `archive/pre-cleanup-20261216/recovery/*` 标签。

**报告结束（recovery，2026-12-16 17:52 +08:00）。**
