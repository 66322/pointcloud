# 点云科研项目清理成果独立复检报告（Antigravity 独立审查）

> **审查日期**：2026-12-16
> **审查角色**：独立复检 AI（Antigravity；未参与本轮清理执行，未参考 Codex、Claude 或 DeepSeek 后续审查意见）
> **审查对象**：`https://github.com/66322/pointcloud` — 审查分支 `cleanup-review-20261216` / Draft PR #4
> **固定候选提交（完整 SHA）**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`
> **清理前 `main`（完整 SHA）**：`5e0092fdf52940ffcc8e6f259947505d29c5ddf2`
> **总体审查结论**：**`修复明确问题后可以整合`**（注：本独立复检不代表用户已批准正式合入 `main`；正式合并与远端清理须待修复复核并由用户明确授权）

---

## 目录

1. [审查版本、第一轮 Git 异常说明与实际审查范围](#1-审查版本第一轮-git-异常说明与实际审查范围)
2. [历史科研资产完整性检查](#2-历史科研资产完整性检查)
3. [文献库与研究知识体系检查](#3-文献库与研究知识体系检查)
4. [实验、代码、八大研究方向与追溯性检查](#4-实验代码八大研究方向与追溯性检查)
5. [AI 长期上下文管理检查（冷启动 10 问实测）](#5-ai-长期上下文管理检查冷启动-10-问实测)
6. [后续历史实验深度分析与科研方案重写可行性检查](#6-后续历史实验深度分析与科研方案重写可行性检查)
7. [已确认问题清单与完整证据（P0 / P1 / P2 / P3）](#7-已确认问题清单与完整证据p0--p1--p2--p3)
8. [尚无法核实的内容与证据缺口](#8-尚无法核实的内容与证据缺口)
9. [分阶段可执行修复建议](#9-分阶段可执行修复建议)
10. [总体审查结论与对后续科研的影响判断](#10-总体审查结论与对后续科研的影响判断)

---

## 1. 审查版本、第一轮 Git 异常说明与实际审查范围

### 1.1 固定审查版本与远端实况核验

复检开始时对远端 `https://github.com/66322/pointcloud.git` 执行 `git ls-remote --heads --tags` 及 PR refs 拉取，独立核实如下：

| 项目 | 独立核实结果 |
|---|---|
| 固定候选分支 & PR | `cleanup-review-20261216` / `refs/pull/4/head` = `6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`（**完全一致，审查期间未发生变化**） |
| 清理前 `main` | `5e0092fdf52940ffcc8e6f259947505d29c5ddf2`（与 `docs/archive/audits/20261216/backup-manifest/branches_pre_cleanup.tsv` 一致，且为 `6ed4e3ef` 的直接第一父祖先，未改写历史） |
| 原有 19 个历史分支 | 全部保留在远端且 SHA 与清理前清单逐位一致（远端实测共 20 个分支 = 原 19 支 [1 个 `main` + 18 个非 `main` 历史分支] + 新增临时审查分支 `cleanup-review-20261216`） |
| 原有 PR #1 / #2 / #3 | `refs/pull/1/head` = `bb47f391d0d59e12a7edb88500de66646e0b5a58`（`r01`）、`refs/pull/2/head` = `a08b953cd283a02583550ba5bb57b5c316db39ad`（`r02`）、`refs/pull/3/head` = `b98446ea3ee096bb32d92601c8fea989f3adbb84`（`r03`），均保持未关闭、未合并 |
| 远端标签（Tags） | **0 个**（`git ls-remote --tags` 为空；`archive/pre-cleanup-20261216/*` 与 `baseline/post-cleanup-20261216` **尚未推送至远端**） |
| 候选树规模 | `6ed4e3ef` 含 **1,688** 个跟踪文件（`main@5e0092f` 为 830 个文件；`5e0092f..6ed4e3ef` 净变更涵盖 900+ 文件） |

### 1.2 第一轮本地 `git status` 退出码 1 的原因与独立只读工作区搭建

- **第一轮失败根因**：当前工作空间路径 `g:\postgraduate\大论文\github_pointcloud` 本身是**上层父目录**（包含多个独立子克隆/工作目录如 `pointcloud/`、`pointcloud_research_r03/` 等），并非 `.git` 仓库根目录；直接在该目录运行 `git status` 会返回 `fatal: not a git repository`（退出码 `128`/PowerShell 包装退出码 `1`）。
- **独立只读检出方案**：严格遵守“不修改现有本地工作区、不修改任何远端状态”的边界，在独立隔离的暂存目录使用 `git clone -c core.longpaths=true https://github.com/66322/pointcloud.git` 克隆，额外拉取全部分支、标签及 `refs/pull/{1,2,3,4}/head`，并固定 `checkout --detach 6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`。
- **附带发现（Windows 长路径）**：若不开启 `-c core.longpaths=true`，克隆或 Python 常规路径读写会在 `records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-CALIBRATION-COVARIANCE__seed_20261101_p_offset_cov_{constant,geometry}_only_front.json`（相对路径 170 字符）处触碰 Windows 260 字符 `MAX_PATH` 限制（见 [P3-2](#p3-2)）。

### 1.3 审查方法、读取的历史分支与实际覆盖范围

本次复检未采信 DeepSeek 自查报告的通过结论，全部基于独立脚本、逐文件 Git diff 与轻量测试交叉核验：

1. **Git 祖先关系与树级/Blob 哈希全量比对**：对全部 **19 个清理前历史分支**（`main`、`gemini`、`codex20261213`、`deepseek/full-training`、`deepseek/refactor`、`codex/next-stage-code-dev-r01`、`codex/research-model-dev-r02`、`codex/claude-research-continuation-r03`、`codex/redesign-202612-implementation`、`codex/redesign-202612-mechanisms`、`recovery/claude-local-20261204`、`recovery/claude-applied-20261204` 及 7 个 `survey/*` 分支）和 **PR #1–#4** 执行祖先关系检查、全量 `git ls-tree -r` 路径与 blob SHA 对账，区分“同路径内容一致 / 内容被覆盖或替代 / 仅在历史分支保留 / 真正迁移”。
2. **高风险文件逐行内容 Diff**：对 `deepseek/full-training` 独有提交文件（`A01_anyup`、`R01–R08`）、`r03`/`redesign-impl`/`redesign-mech` 全部共有文档与配置（含 11 份文档的行数矩阵与独有章节逐项核查）、`docs/research/` 清理前后及与 `r03` 的差异、`gemini` `docs/literature/` 全部 121 文件、`docs/EXPERIMENT_PROPOSALS.md` 与 `full_training/docs/EXPERIMENT_PROPOSALS.md` 差异、`pointcloud_lab/` 缩容文件与 `primitives.py`、`recovery/claude-applied-20261204` 5 文件回补执行逐行或逐字节核验。
3. **数据/回执/文献/链接/隐私自动扫描**：
   - 全量解析 `records/server_uploads/` 全部 **590 份 JSON**（574 份 `jobs/*.json` + 16 份汇总/进度文件，含 15 份 `progress.json`），核验数值完整性、去重口径及 `source_snapshot.source_git.sha` 祖先可达性。
   - 独立运行 `docs/literature/scripts/validate.py`（canonical + B01/B02/B03）与 `test_validate.py`（15/15），并逐张抽核 B02/B03 全部 **24 份阅读卡**的 `L0–L4`/`M0–M2` 证据等级与负面证据保留情况。
   - 独立校验全库 **2,425 条 Markdown 相对链接**、**452 个 `.py` 文件 AST 语法**、删除/标签态模块导入引用、**39 个 `configs/training/*.json`** 与 `pointcloud_lab.phase4_methods` 的方法注册匹配度、私密路径/凭据/过期分支引用扫描。
4. **轻量自动化测试复跑**：
   - `full_training/reproduction/R01..R08/collect.py --self-check`（8/8 通过）。
   - `docs/literature/scripts/test_validate.py`（15/15 通过）。
   - `tests/` 全量 `unittest` 双环境复跑（Base Python 3.13.5 跑 212 项；`dl` Conda Python 3.9.23 + PyTorch 2.4.1 + PIL 11.3.0 跑 173 项），并独立运行 3 份关键 pytest 风格守卫测试（9/9 通过）。
5. **文档精读与冷启动实测**：完整阅读 12 个必读审查入口文档、`docs/EXPERIMENTS.md`、`docs/REPRODUCTION.md`、`docs/EXPERIMENT_PROPOSALS.md`、`full_training/docs/*`、`docs/audits/*` 及部分执行侧子报告，完成 10 问冷启动 AI 实测与 8 项后续科研可行性评估。

---

## 2. 历史科研资产完整性检查

### 2.1 清理前 19 个历史分支、3 个旧 PR 与本地增量处置全景表

严格区分六类处置状态：**① 原资产完整保留、② 合理整理/迁移、③ 新版本替代（有实质差异）、④ 仅在历史版本（待推标签）保留、⑤ 存在遗漏或错误覆盖、⑥ 无法核实**。

| 资产来源（分支 / PR / 本地增量） | 固定 SHA | 是否为 `6ed4e3ef` 祖先 | 独立核查处置状态 | 实证说明 |
|---|---|:-:|---|---|
| `main`（清理前） | `5e0092fd...` | 是 | ① 完整保留 | 直接第一父祖先；830 个文件主干演进无历史改写 |
| `gemini` | `4fa9a01b...` | 是 | ① 完整保留 + ② 合理迁移 | 121 个 `docs/literature/` 文件中 114 个逐字节一致；2 份 12-16 审计/路线图迁入 `docs/audits/`（仅增 1 行迁移声明，正文零删改）；5 份说明文档轻量更新（见 §3） |
| `codex20261213` | `d0b0c092...` | 是 | ② 合理整合 + ⑤ 遗留断链/双主权 | 成为 `6ed4e3ef` 合并主基线，保留 `experiments/`、`full_training/`、12-13 回执与分析；但 `full_training/docs/SERVER_BATCH.md` 仍硬编码 `origin/codex20261213`（[P1-4](#p1-4)），且 `full_training/docs/EXPERIMENT_PROPOSALS.md` 的 12-15 修订未合入根 `docs/EXPERIMENT_PROPOSALS.md`（[P1-5](#p1-5)） |
| `deepseek/full-training` | `e0406ca9...` | 是 | ③ 新版本正向替代 | 7 个独有提交内容均已并入 `codex20261213` 与 `6ed4e3ef`；逐行 diff 证实 `A01_anyup/evaluate.py`（替代 exit-3 骨架）及 `R01`/`R02`/`R08` `collect.py` 解析修复均为正向升级，8/8 `--self-check` 通过 |
| `deepseek/refactor` | `a4a3a11e...` | 是 | ② 合理整合 | 经 `codex20261213` 完整继承；`pointcloud_lab/` 缩容文件将共用算子抽入 `primitives.py` 并保留向后兼容重导出，0 个断链导入 |
| 7 个 `survey/*` 分支 | 见 `branches_pre_cleanup.tsv` | 全为 是 | ① 完整保留 | 7 支所有 `docs/research/` 文件在 `6ed4e3ef` 中缺失数为 **0**；清理相对 `main@5e0092f` 未对既有调研正文做破坏性删改 |
| `codex/next-stage-code-dev-r01` / **PR #1** | `bb47f391...` | 否 | ④ 仅历史分支（未推标签）+ ⑤ 文档覆写 | `camera_layout.py`（纯标准库，多数据集相机布局核心模块）与 `test_camera_layout.py` 未迁入工作树；共有文档 `PTV3_OFFICIAL_PARITY_AUDIT.md` 等被旧 `main` 覆盖（[P1-2](#p1-2)） |
| `codex/research-model-dev-r02` / **PR #2** | `a08b953c...` | 否 | ④ 仅历史分支（**56 项实跑回执源码，未推标签**） | **`continuous_r01_window` 58 项（56 完成，含 PTv3 50 轮自训 80.62）的实际执行提交**！`anchorup.py`/`neighbors.py`/`research_window.py` 等仅存分支/未推标签（[P1-1](#p1-1)）；`official_ptv3.py` 已由本地提交 `d188d33` 迁回 |
| `codex/claude-research-continuation-r03` / **PR #3** | `b98446ea...` | 否 | ④ 仅历史分支 + **⑤ 多份核心文档与事实修正被旧 `main` 覆盖** | 新增文档（`20261205_methods_r04.md`、`claude_continuation_20261204.md`、`claude_review_20261205.md` 等）与配置已迁入；但 **6 份同路径核心文档被旧 `main@5e0092f` 覆盖**（丢失 1,003 行），**4 份 `docs/research/` 文档丢失已核实的 VINO 开源/DINOv2-g 与 `dec3` 0.4m/max-pool 事实修正**（[P1-2](#p1-2)、[P1-3](#p1-3)） |
| `codex/redesign-202612-implementation` | `9c08646c...` | 否 | ④ 仅历史分支（**103 项实跑回执源码，未推标签**）+ **⑤ 12-07~10 文档增量漏归档** | **全部 12 月 F0/F2/M1/D1/P1/区域融合/R03/R04（129 项/103 完成）的实际执行提交**！`redesign.py` 等仅在分支/未推标签（[P1-1](#p1-1)）；`docs/archive/r03/` 中 `HANDOFF.md`、`CONTINUOUS_CAMPAIGN_RUNBOOK.md`、`RESOURCE_PREPARATION_20261206.md` 错取了 12-06 `r03` 旧版，丢失 12-07~10 关键增补（[P1-2](#p1-2)） |
| `codex/redesign-202612-mechanisms` | `0c2fc36d...` | 否 | ④ 仅历史分支 + **⑤ 配置两阶段遗漏** | `local_slots.py`/`subpatch.py` 在 `experiments/decoder/` 有原型迁移；但 `configs/training/research_redesign_202612.json` 只留了 `impl` 版，丢弃了 `mech` 独有的 `REDESIGN-I1-SUBPATCH` 与 `REDESIGN-P1-SEMANTIC-SLOTS` 两阶段定义（[P1-2](#p1-2)） |
| `recovery/claude-local-20261204` & `recovery/claude-applied-20261204` | `2b2fb4b3...` / `1dd9cb94...` | 否 | ① 代码完整回补 + ④ 历史保留 | 逐字节核验确认 `pointcloud_lab/{metrics,phase4_methods,proposal_model,training_protocol}.py` 与 `tests/test_proposal.py` 5 文件与 `1dd9cb9` 完全一致；补丁另存 `docs/archive/r03/patches/` |
| 本地未推送 3 提交（`7283ca2`/`42036cd`/`839b0ec`） | cherry-pick 为 `8f1644b`/`d188d33`/`c740b2c` | 是 | ② 部分有效 + **⑤ 引入过时文档与重复占位目录** | `d188d33` 成功迁回 `official_ptv3.py`/`official_ptv3_identity.py` 与大图评测参数；但 `8f1644b`/`c740b2c` 把过期 `docs/EXEC_20261214.md`（仍要求 6 轮/Batch 6/seed 20261101）和与 `full_training/` 重复的 `experiments/` 占位目录带入现行目录（[P1-5](#p1-5)） |
| 外部本地审计与备份 | `D:\大论文\...` | 不适用 | ② 审计文档已入库 / ⑥ 本地备份无法核实 | `RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md`、`点云144项实验审查与排程_20261216.md` 与 2026-12-10/14/16 历史审计已入库；`D:\大论文\pointcloud-backup-20261216\` 无法跨盘直接核实（见 §8） |

### 2.2 用户最新重要研究决定的保留核验

逐条对照 `AGENTS.md`、`docs/STATUS.md`、`docs/PROJECT_CONTEXT.md`、`docs/archive/DECISION_LOG.md`：

- **已准确保留**：2026-12-09 复用基线与按作者协议复现；2026-12-13 AI 不得擅换对照；2026-12-14 **完整周期训练**（取消 6/10 轮收尾与短训淘汰）、**四支独立选直接基线**、**组内种子一致且不再跨任务强制 Batch 6 / seed 20261101**、双 H100 不设时长与实验数上限；2026-12-15 **DITR 单卡批量 12 适配**与未授权不自动开训/不排队/不删权重；2026-12-16 五分支稳态规划与**多 AI 独立复检原则**；旧 `CORE` 25/25/20/20 配额与自动恢复机制已按决定退出长期规范。
- **存在执行残留冲突**：
  1. `docs/EXEC_20261214.md` 留在现行 `docs/` 根目录下，仍要求冻结学生修正头跑 6 轮/Batch 6/seed 20261101，直接违背 12-14/12-15 决定（[P1-5](#p1-5)）。
  2. `docs/EXPERIMENT_PROPOSALS.md` 仍停留在 12-14 版（L86/L413 仍写 DITR“两张 H100 各 6，每次单独使用两卡”），未同步 12-15 单卡 12 决定与 `#review-1215`（[P1-5](#p1-5)）。
  3. 清理后用户确立的下一项首要科研任务（“先重新深入分析全部历史实验并重写科研方案”）尚未写入 `docs/STATUS.md` 的“下一步科研动作”（[P2-2](#p2-2)）。

---

## 3. 文献库与研究知识体系检查

### 3.1 `gemini@4fa9a01` 唯一活跃文献库（`docs/literature/` v2.2）完整性核验

对 `gemini@4fa9a01:docs/literature/`（121 文件）与 `6ed4e3ef` 逐文件执行 `git diff --name-status` 与结构/单测复算：

- **114 / 121 文件逐字节完全一致**：
  - 核心数据表全部零改动：`INDEX.md`（25 条正式索引：`26-F01..F06`、`26-P01..P12`、`26-X01..X07`）、`CANDIDATES.md`（15 条候选/历史线索：`Q01–Q07`、`H01–H08`）、`COVERAGE.csv`（80 覆盖单元，未被擅改）、`COVERAGE_METRICS.csv`（18 行五级覆盖指标）、`BACKLOG.csv`（19 条未完成队列 `BK0001–BK0019`）、`RECALL_TEST_SET.csv`（**21/21 全命中**，含 B03 补齐的 `RC20 MSCD`、`RC21 FLARES`）。
  - **B01 / B02 / B03 三批次完整无损**：`raw_hits.csv`、`screened.csv`、`enumerated_titles.csv`、`query_log.csv`、`staged_index.csv`、`staged_candidates.csv`、`notes.md`、`patches.md`（B03 的 13+2 条待批升级补丁严格保持未合并态，未被擅自合入）。
  - **全部 24 份论文阅读卡完整无损**（B02 2 份：`RobustSeg`、`UP-Fuse`；B03 22 份：`26-F01/F02/F03`、`26-P01/P02/P03/P05/P08/P09`、`Q02`、`PAYWALLED_L1_NOTES`、2 份重核纠偏精读卡及 `TMP-2026-12-15-B03-0001..0009`）。逐卡核查确认：**所有 `L0–L4` 阅读等级与 `M0–M2` 元数据核验等级均未被篡改**（含受限全文 L1 保守标注、B02→B03 纠偏说明），**24/24 份卡均完整保留负面证据/局限/适用边界字段**。
  - 全部 6 份综合调研报告、v2.0/v2.1 归档、`SCHEMA.md`、`RULES.md`、`ACCESS_POLICY.md`、`EVIDENCE_GRADES.md`、模板与校验脚本均原样保留。
- **2 / 121 文件迁移至 `docs/audits/`（零正文删改）**：
  - `CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`（代码—实验取证审计）与 `THESIS_IMPROVEMENT_ROADMAP_20261216.md`（学位论文改进路线图）移至 `docs/audits/`，逐行 diff 证实**仅顶部增补 1 行来源/时效提示，正文无任何删减或观点改写**。
- **5 / 121 文件轻量更新**：`CHANGELOG.md`、`README.md`、`VALIDATION.md`、`batches/README.md`、`cards/README.md` 仅做索引/迁移导航更新。
- **独立校验执行通过**：
  - `python docs/literature/scripts/validate.py`（canonical）：**PASS（rc=0）**；
  - `validate.py batches/2026-12-15-B01`（1,655 raw / 1,655 screened）：**PASS（rc=0）**；
  - `validate.py batches/2026-12-15-B02`（1,830 raw / 103 decided / 1,727 undecided）：**PASS（rc=0）**；
  - `validate.py batches/2026-12-15-B03`（646 raw / 53 decided / 593 undecided）：**PASS（rc=0）**；
  - `test_validate.py`：**15/15 PASS（rc=0）**。

### 3.2 `survey/*` 分支与 `docs/research/` 研究知识核验（发现重要回退）

- **正向确认**：7 个 `survey/*` 分支的全部调研文档（`literature_202611/`、`sensor_heterogeneity_202611/`、`autonomous_baseline_202612/`、`redesign_202612/` 00–10）均完整存在于 `6ed4e3ef`，且新增了 `docs/research/README.md` 建立旧 `P/B/Q` 编号与新 `26-*` 编号的对照导航。
- **已确认问题**：
  1. **[P1-3] `docs/research/` 发生实质科研事实回退**：因清理直接沿用 `main@5e0092f` 而未吸收 `r03@b98446e` 的勘误提交，`01c_extended_cards_2025_2026_p201_plus.md` 与 `14_deep_research_five_themes_20261202.md` 仍将 **P209 VINO** 错标为“**是否开源：否**”“**DINOv3 多视角原型**”（与仓库内 `claude_continuation_20261204.md` 及 `R08_vino` 公开仓库 `AdrianKruse/VINO` + DINOv2-g 直接矛盾）；`18_four_track_innovation_and_empirical_synthesis.md` 与 `19_unimodal_vision_and_pointcloud_research.md` 仍将 DITR `dec3` 错写为“**最粗 0.8m 层**”“**0.8m 粗网格池化平均**”（丢失 `r03` 已按源码核实的 `0.8m → 0.4m` 上采样与 `segment_csr max` 聚合）。
  2. **[P2-5] 冻结导航链接指错**：`docs/research/literature_202611/README.md:1` 中 `[docs/research/README.md](../../../README.md)` 实际跳至仓库根目录 `README.md` 而非 `../README.md`。
  3. **[P2-6] 文献元信息小幅漂移**：`PROJECT_CONTEXT.md:101` 写“22 张卡”而 `STATUS.md:26` 与实际文件为 24 张；`docs/literature/README.md:42` 仍写旧数“19 条”（与 L33“25 条”矛盾，且 L13 多余空行打断 Markdown 表格）；`docs/literature/VALIDATION.md:58-60` 仍显示 B02 旧召回 `19/21` 而非已更新的 `21/21`。

---

## 4. 实验、代码、八大研究方向与追溯性检查

### 4.1 原始回执、数值核对与执行代码祖先可达性

- **590 份服务器 JSON 全部合法（零损坏）**：使用 Windows 长路径前缀 `\\?\` 全量解析 `records/server_uploads/` 下 **574 份 `jobs/*.json`** + **16 份非 job JSON**（含 15 份 `progress.json`），解析失败数为 **0**。
- **去重口径独立复算一致**：按 `(run_id, job_id)` 取最新上传目录去重后共 **535** 项：`completed` **427**（`train` **95**、`eval` **271**、`cpu_diag` **22**、`diag_eval` **22**、`gpu_diag` **17**）、`blocked` **101**、`failed` **4**、`reused` **3**。抽查核心指标（PTv3 80.31/80.62/78.17、B1 82.85、F0 81.1077/81.6135、F2 79.7715/74.1208、M1 82.8011、P1 73.9060/74.2806/74.2230）与总表及分析 CSV 一致。
- **关键追溯风险（[P1-1](#p1-1)）**：全量核对 15 份 `progress.json` 的 `source_snapshot.source_git.sha` 得出：

| 服务器批次 `run_id` | 去重项数 / 完成项数 | `source_snapshot.source_git.sha` | 是否为 `6ed4e3ef` 祖先 | 远端当前可达途径 |
|---|---:|---|:-:|---|
| `phase4_full_20261130_r01` | 348 / 268 | `515432451d4eba5c5e5e1a7a4e6df55680294c42` | **是** | `main` 历史直接可达 |
| `continuous_r01_window` | 58 / 56 | `a08b953cd283a02583550ba5bb57b5c316db39ad` | **否** | 仅经 `r02`/`r03`/`redesign-*` 分支（**0 个远端 tag**） |
| `redesign_simple_20261210_024032` | 129 / 103 | `9c08646c5c7102ab59e3ab9d1aca6c65ea59a636` | **否** | 仅经 `redesign-202612-implementation` 分支（**0 个远端 tag**） |

> **核心结论**：**37.2% 的已完成服务器任务（159/427 项，含 PTv3 50 轮正式复现及全部 12 月 F0/F2/M1/D1/P1/区域融合/R03/R04 实验）实际执行代码不在 `6ed4e3ef` 祖先链内**。在远端尚未推送归档标签的情况下，一旦删除旧分支，这些实跑提交将在远端变为不可达对象并导致文档中所有 GitHub 源码链接失效。

### 4.2 八大研究方向完整保留度评估（含研究动机、设计依据、候选网络、结果与未验证假设）

| 研究方向 | 研究动机与设计依据保留 | 候选网络 / 方案与未验证假设 | 历史结果与负结果保留 | 可执行代码落点与隐患 |
|---|---|---|---|---|
| **1. 图像分支优化** | **完整**：`docs/research/literature_202611/02`、`autonomous_baseline_202612/02`、`redesign_202612/01`、`EXPERIMENT_PROPOSALS.md` §4、`THESIS_IMPROVEMENT_ROADMAP` | AnyUp / DiveUp / AnchorUp / NAF / UPLiFT / FreqFusion / 高分 518×924 / 多层与频率拆分 / 深度辅助 / 弱监督；12-16 一致性审计“图像频率受控差异” | B1 整图 82.85 vs 局部裁块 82.25 负结果、B2 多层 82.03、B4 LoRA 82.41 完整保留 | `full_training/experiments/image/`（5 组）+ `full_training/reproduction/A01_anyup/`（完整）；但 `anchorup.py` 仅在归档标签、`docs/EXPERIMENT_PROPOSALS.md` 缺 12-15 修订 |
| **2. 点云分支优化** | **完整**：`literature_202611/03`、`autonomous_baseline_202612/03`、`redesign_202612/02`、`EXPERIMENT_PROPOSALS.md` §3、`RESEARCH_PLAN.md` | PTv3（E 浅层局部+深层区域摘要、U 父子解码、原始点输出头、扫描邻域、占有率辅助、类别均衡、EMA）、LitePT-S、PointCNN++、Utonia、RangeRet、JPT-B、MixPT-S | P0 自训 80.62 vs 作者 80.31；P1 +0.375 但留一法 −0.159 负证据；B33/B34 车辆与薄结构反向效应完整保留 | `full_training/experiments/point/`（9 组）+ `R01/R03/R05/R07`；`official_ptv3*.py` 已迁回，但 `docs/EXPERIMENTS.md` & `reproduction/ptv3/README.md` 仍错写未迁移（[P2-3](#p2-3)）；`PTV3_OFFICIAL_PARITY_AUDIT.md` 被旧 `main` 覆盖丢 283 行（[P1-2](#p1-2)） |
| **3. 跨模态对应与特征匹配** | **完整**：`literature_202611/04`、`redesign_202612/03`、`20261205_methods_r04.md`、`EXPERIMENT_PROPOSALS.md` §5 | 几何标定误差测量（偏航/平移/时间同步/遮挡边缘）、学习式局部匹配与像素坐标回归、度量半径偏移、协方差感知偏移、GeoFree-CoSeg | L2 中心 77.377 / 偏移 78.392 落后 82.320、R03/R04 `p_offset_metric` 78.26 / `p_offset_cov_*` 78.29-78.30 均保留 | `full_training/experiments/alignment/`（2 组）+ `experiments/alignment/`；历史 R03/R04 实跑配置留在 `configs/training/` 但对应 `pointcloud_lab` 方法仅在标签态（[P1-5](#p1-5)） |
| **4. 图像与点云融合** | **完整**：`literature_202611/01,18`、`autonomous_baseline_202612/04`、`redesign_202612/04,05`、`EXPERIMENT_PROPOSALS.md` §6 | DITR 有效行隔离（F0 四分解）、粗细尺度分工、纯点主预测+局部视觉修正（F）、冻结学生修正头（§6.3）、区域融合、语义槽、SPCD 子块、VINO、12-16 审计“融合空间传播对照” | F0 +0.506（含双因素混杂警告）、F2 净改对 127,255 点但 79.77 落后 DITR、区域融合锥内 +1.222 / 锥外 −3.554、B9 40cm(81.59) vs 5cm(79.04) 完整保留 | `full_training/experiments/fusion/`（4 组）与 `experiments/fusion/` + `experiments/invalid_visual_feature_isolation/` 并存；`frozen_student_correction` 存在双目录冲突（[P1-5](#p1-5)）；`docs/research/` `dec3` 0.4m/max-pool 与 VINO 事实发生回退（[P1-3](#p1-3)） |
| **5. 模态质量感知** | **完整**：`literature_202611/05`、`redesign_202612/01,04`、`EXPERIMENT_PROPOSALS.md` §4.3/§6.1 | 图像模糊/退化一致性（M1）、外观质量与对应可靠性分解（`r04_factored_gate`）、不确定性门控（UP-Fuse / RobustSeg 阅读卡）、跨模态冲突门控 | M1 模糊暴露净增 +1.083、一致性额外 −0.078 负结果、B15 CE/NLL 历史数学错误记录（`claude_review_20261205.md`）均保留 | `full_training/experiments/image/rgb_quality_consistency/` + `experiments/appearance_consistency_under_blur/` + `experiments/robustness/`；`r04_factored_gate.json` 仅配置入树、实现仅在标签 |
| **6. 模态缺失鲁棒性** | **完整**：`literature_202611/06,11`、`sensor_heterogeneity_202611/`、`EXPERIMENT_PROPOSALS.md` §6.1/§6.2/§7 | 相机掉线增强、独立纯点路径（F）、训练看图推理无图（§7 关系教师 / IPFP / 2DPASS）、可见→盲区传播、时序记忆、缺失模态解码、IncomSeg 文献卡 | L1 均匀丢相机无图 +36.017 但六路 −0.55 权衡、D1 无图 −0.448、L2 `p_distill` 全部下降 0.095–0.738 负结果均完整保留 | `full_training/experiments/{fusion/point_independent_correction,image/teacher_relation}` + `experiments/{propagation,robustness/missing_modality_decoding,training/lidar_only_deployment}`；`teacher_relation` 存在双目录冲突（[P1-5](#p1-5)） |
| **7. 不同数据集相机布局适配** | **文档完整，支撑代码缺位**：`sensor_heterogeneity_202611/`（9 份完整报告）、`autonomous_baseline_202612/05`、`EXPERIMENT_PROPOSALS.md` §9 | nuScenes 六路（76.96%/11.20%）、SemanticKITTI 单前视 `image_2`（15.04% 首帧）、SemanticSTF 校正左前视（8.80% / 9 共同类）、直接迁移与原生训练协议 | 几何投影实测 JSON（`het_p2_sk_native_frame08_20261201`、`het_d1_semanticstf_val_20261201`、`camera_coverage_effects_20261213.csv`）保留 | `full_training/experiments/datasets/cross_dataset_transfer/` 仅覆盖评估迁移；**r01 核心通用多数据集相机布局模块 `pointcloud_lab/camera_layout.py` 未迁入当前工作树**（仅存归档标签，[P2-7](#p2-7)） |
| **8. 训练策略及模型效率** | **完整**：`autonomous_baseline_202612/06`、`ditr_performance_20261202.md`、`DITR_PERFORMANCE_RUNBOOK.md`、`EXPERIMENT_PROPOSALS.md` §2/§10/§11 | 完整 50/64/80 轮策略、单卡 12 vs 双卡 6 硬件布局、EMA、类别均衡、扫描稀疏化、端到端与分阶段延迟计时、LitePT/FLARES/RangeRet 效率基线 | R04 `b25_route_support` 投影行 −86.31% 但每帧仍 589ms 且远距掉 2.721 的反面证据、作者 150 轮曲线 CSV 完整保留 | `full_training/experiments/point/{ema_training,class_balance,beam_sparsify}` + `full_training/scripts/`；但 `SERVER_BATCH.md` 仍指向待删分支 `origin/codex20261213`（[P1-4](#p1-4)） |

### 4.3 静态分析、代码重构与完整测试统计（严格区分通过 / 失败 / 错误 / 跳过 / 未执行）

> **诚实口径声明**：本机现存环境均未安装 `pytest`（且 Base Python 3.13.5 缺 `PIL`，Conda `dl` Python 3.9.23 遇既有 PEP 604 `X | None` 语法不兼容），因此 `tests/` 套件**不能表述为“全部测试通过”**。下表严格按实际已执行结果分类统计，明确区分实际通过、逻辑失败（FAIL）、环境/依赖/版本错误（ERROR）、跳过（skipped）及未执行范围：

| 测试 / 检查项 | 运行环境 | 总计 / 发现 | 实际通过 | 逻辑失败 (FAIL) | 环境/依赖错误 (ERROR) | 跳过 (SKIP) | 未执行 / 根因明细 |
|---|---|---:|---:|---:|---:|---:|---|
| 文献库结构校验 `validate.py`（canonical + B01/B02/B03） | Base Py 3.13.5 | 4 次调用 | **4** | 0 | 0 | 0 | 无（B02/B03 含既有 `query_log` 空命中 `WARNING`，退出码均为 0） |
| 文献库单测 `docs/literature/scripts/test_validate.py` | Base Py 3.13.5（隔离副本） | 15 | **15** | 0 | 0 | 0 | 无（退出码 0） |
| 新基线采集器自检 `R01..R08/collect.py --self-check` | Base Py 3.13.5 | 8 | **8** | 0 | 0 | 0 | 无（8/8 退出码 0） |
| 全库 Python AST 语法解析 | Base Py 3.13.5 | 452 文件 | **452** | 0 | 0 | 0 | 无（0 语法错；已删/标签态模块悬空导入 = 0） |
| Markdown 相对链接校验 | Base Py 3.13.5 | 2,425 链接 | **2,418** | 7 断链 | 0 | 0 | 7 处均为已披露的外部/历史引用（另人工核出 1 处活链错指见 P2-5） |
| 独立运行 3 份核心 `def test_*` 守卫文件（`test_method_registry_consistency` 5 + `test_experiment_entry_args` 1 + `test_frozen_student_heads` 3） | Conda `dl` Py 3.9.23 + `torch 2.4.1` + `PIL 11.3.0` | 9 | **9** | 0 | 0 | 0 | 直接调用测试函数，全部通过 |
| `unittest discover -s tests`（环境 A） | Base Py 3.13.5（**无 `PIL`、无 `pytest`**） | Ran **212**（退出码 1） | **179** | **0** | **20** | **13** | **20 ERROR 全为环境缺包**：缺 `PIL` 15 项、缺 `pytest` 5 项（其中 17 项在模块导入阶段即 `_FailedTest`，模块内用例未执行）；**13 SKIP**：Linux `flock`/subreaper/`pidfd` 3 项 + 缺上游 DITR/Torch/权重缓存 10 项；另 36 个纯 `def test_*` 文件不被 `unittest` 收集 |
| `unittest discover -s tests`（环境 B） | Conda `dl` Py 3.9.23 + `torch 2.4.1` + `PIL 11.3.0`（**无 `pytest`**） | Ran **173**（退出码 1） | **142**（注¹） | **0** | **22** | **9** | **22 ERROR 全为环境/版本问题**：缺 `pytest` 5 项；Python 3.9 不兼容 `X \| None`（PEP 604）17 项（`sensor_profile.py:14` 14 项、`autonomous.py:24` 3 项，均系 `main@5e0092f` 既有历史遗留，非清理引入）；**9 SKIP**：Linux 系统调用与缺上游缓存资源 |
| 其余 pytest 风格用例（5 个 `import pytest` + 33 个未单独运行的纯 `def test_*` 文件） | 未执行 | 38 文件 | — | — | — | — | 本机全部环境均未安装 `pytest`，按本轮边界不另行安装依赖；列入 §8 未核实范围 |

> 注¹：`unittest` 汇总输出为 `Ran 173 tests in 132.771s` / `FAILED (errors=22, skipped=9)`；其中 `test_batches_7_8_9` 含 1 项 subTest 级 ERROR，按顶层测试统计为 142 项净通过（0 逻辑失败）。全库 `tests/` 共 84 个 `test_*.py` 文件（43 个 `unittest.TestCase` + 5 个显式 `import pytest` + 36 个纯 `def test_*` 风格）。

**代码结构与重构核验结论**：
- `pointcloud_lab/` 缩容模块将共用算子抽入 `pointcloud_lab/primitives.py` 并维持兼容重导出，在已实际执行用例中逻辑失败数为 0；
- **代码树三层并存与配置混杂**：当前仓库同时存在 `pointcloud_lab/`（历史 Phase 4/5 调度框架）、`experiments/`（24 个重构/原型目录，其中绝大多数 `train.py` 仅含 mock 入口，仅 F0/P1 有真实入口）、`full_training/experiments/`（21 个 12-15 完整训练目录）。`configs/training/`（39 个 JSON）直接混入了 **17 个来自 r03/redesign 的标签态历史配置**（含 `p_asym_independent`、`p_offset_cov_*`、`p_gate_*`、`p_state_*`、`p_detail_*`、`p_context_*` 等当前 `pointcloud_lab` 不存在的方法），且目录下没有任何 `README.md` 区分可运行与仅存档配置（[P1-5](#p1-5)）。

---

## 5. AI 长期上下文管理检查（冷启动 10 问实测）

模拟一个**从未参与过本项目的新 AI**，严格**只读取项目规定的 5 个核心入口**（`AGENTS.md`、`docs/PROJECT_CONTEXT.md`、`docs/STATUS.md`、`docs/DEPTH_STANDARD.md`、`docs/archive/DECISION_LOG.md`），逐题测试能否准确回答用户指定的 10 个问题：

| 序号 | 测试问题 | 仅读 5 核心入口得分 | 实测结论与具体缺口/误导位置 |
|:-:|---|:-:|---|
| 1 | 硕士论文研究目标是什么？ | **完全可答** | `PROJECT_CONTEXT.md` §1 与 `AGENTS.md` §1 清晰给出：自动驾驶室外场景“激光点云为主、图像为辅助”的三维逐点语义分割，nuScenes 16 类主基准 + 跨库/退化/缺图评测，以可解释、可验证、充分直接对照的贡献为目标。 |
| 2 | 目前有哪些研究分支？ | **完全可答** | `PROJECT_CONTEXT.md` §3 清晰列出四条独立研究线（点云、图像、跨模态对应、融合/训练期教师）及跨库/效率维度；`AGENTS.md` §9 与 `STATUS.md` §2 清晰交代五分支稳态规划与当前审查态。 |
| 3 | 已经复现了哪些论文？ | **基本可答（有口径小瑕）** | `PROJECT_CONTEXT.md` §4 与 `STATUS.md` §1 准确交代 PTv3（自训 50 轮 80.62 / 作者权重复评 80.31）、DITR（作者权重复评 82.48 / 独立 50 轮 D0 未完成）、以及 R01–R08/A01（LitePT-S、VOLT、PointCNN++、VaViT、RangeViM、GeoID、Utonia、VINO、AnyUp）仅为已登记未实跑。但未点明 `docs/REPRODUCTION.md` 尚未链接 R01–R08/A01 细目（[P2-3](#p2-3)）。 |
| 4 | 已经开展了哪些实验？ | **完全可答** | `PROJECT_CONTEXT.md` §5–§6 与 `STATUS.md` §1/§4 清晰覆盖 Phase 4（B1–B25）、Phase 5（B27–B37/异构几何）、L1/L2、12 月 Redesign（F0/F2/M1/D1/P1/区域融合/R03/R04）及 574 回执/535 去重项/95 训练/288 评测证据规模。 |
| 5 | 哪些实验真实执行，哪些只是设计方案？ | **基本可答（存在局部混淆风险）** | `PROJECT_CONTEXT.md` §6/§10 与 `STATUS.md` §1/§4/§7 明确区分“已实跑但 94/95 为短训”、“12-15 仅 3 更新探针非精度结果”、“完整训练四支方案与 R01–R08/A01 均未实跑”；但未在核心入口明确区分 `experiments/`（多为 mock 原型）与 `full_training/experiments/`（12-15 完整训练代码），新 AI 容易误把 `experiments/` 下的 `train.py` 当作可上机实跑入口或历史实跑代码（[P2-7](#p2-7)）。 |
| 6 | 历史实验暴露了哪些问题？ | **基本可答（但引用路径断链）** | `PROJECT_CONTEXT.md` §8–§9 汇总了短训排序不可靠、94/95 短训、F0 双因素混杂、b1 局部裁块失上下文、P1 留一法反号、区域融合锥外退化、74 项冻结风险、`c0cdabe` 缺 diff 等核心问题；**但 `PROJECT_CONTEXT.md` §8–§9 及 §12 共 8 处把 12-16 审计指向不存在的本地路径 `代码与方案审计/研究方案与代码实现一致性复核_20261216.md`**，且 §14 L264 把 `docs/audits/` 文件写在了 `docs/literature/` 路径下（[P2-1](#p2-1)）。 |
| 7 | 目前有哪些重要科研发现？ | **完全可答** | `PROJECT_CONTEXT.md` §7 按证据等级列出 10 条核心发现（PTv3 复现、F0 +0.506、B1 82.85、F2 净改对 127,255 点、M1 增强 vs 一致性、L1 缺图权衡、区域融合锥内外分裂、B9 最粗 40cm 81.59 vs 最细 5cm 79.04、R04 稀疏路由 589ms 与远距退化、短训排序反转）。 |
| 8 | 为什么以前采用某些网络设计？ | **基本可答（略有薄弱）** | `PROJECT_CONTEXT.md` §3/§5/§8 概述了从 DITR 末端小改转向独立四支、保留纯点决策、拆离有效行与质量/曝光因素的演变；但对于早期具体网络模块（如 `p_asym_independent`、`p_offset_metric`、B33/B34、`local_slots`、`subpatch`）的设计动机，5 核心入口只留目录索引，且下游 `docs/archive/r03/` 与 `docs/research/` 存在文档覆写/事实回退（[P1-2](#p1-2)、[P1-3](#p1-3)），会影响顺链深挖。 |
| 9 | 当前下一项科研任务是什么？ | **存在脱节 / 需更新** | `STATUS.md` §10（L104–107）将“下一步科研动作”写为：① 独立复检与正式清理 → ② 直接启动 D0 独立 50 轮 + F0 四组 / E·U / R01 LitePT-S 上机训练；**未体现用户清理后“先重新深入分析全部历史实验并重写科研方案”的首要阶段目标**（若此安排系清理方案提出后新确定，也必须在交接给下一轮 AI 前更新 `STATUS.md`，避免新 AI 直接围绕旧方案准备上机，见 [P2-2](#p2-2)）。 |
| 10 | 如何找到对应的真实源码、训练数据和实验记录？ | **部分缺失（关键断点）** | 5 核心入口给出了 `docs/EXPERIMENTS.md`、`records/server_uploads/`、`docs/archive/R03_REDESIGN_SOURCE_INDEX.md`、`docs/archive/BRANCH_ARCHIVE_INDEX.md` 的导航；但：① 缺少一张从**实验 ID → 实际执行提交/归档标签 → 精确源码文件与配置**的一站式索引表；② `9c08646`/`a08b953` 归档标签尚未推送远端（[P1-1](#p1-1)）；③ `PROJECT_CONTEXT.md` 中 8 处本地审计路径断链（[P2-1](#p2-1)）；④ `STATUS.md` 与 `DECISION_LOG.md` 未提示 `docs/EXPERIMENT_PROPOSALS.md` 与 `full_training/docs/EXPERIMENT_PROPOSALS.md` 存在版本分叉（[P1-5](#p1-5)）。 |

**综合评价**：DeepSeek 建立的 5 文档长期上下文体系（`AGENTS` + `PROJECT_CONTEXT` + `STATUS` + `DEPTH_STANDARD` + `DECISION_LOG`）**框架设计优秀、结构清晰、红线明确**，显著优于清理前碎片化的 `HANDOFF`/`MASTER`/`MATRIX`；但受限于路径未清洗、两套 `EXPERIMENT_PROPOSALS` 分叉、下一步阶段目标未更新以及历史实跑代码追溯链路未闭环，当前冷启动准确度约 **7.5/10**，补齐 P1/P2 修复项后可达 **9.5/10**。

---

## 6. 后续历史实验深度分析与科研方案重写可行性检查

针对清理后的下一项核心科研任务（**重新深入分析全部历史实验 + 结合代码/过程数据/评测/文献重写科研方案**），逐项检验 8 项核心支撑能力：

| 检验维度 | 可行性评级 | 当前仓库已提供的支撑 | 当前仓库阻碍或固有缺口 |
|---|:-:|---|---|
| **1. 根据实验 ID 找到真实执行代码** | **有条件可行（受 P1-1 制约）** | `phase4_full_20261130_r01`（268 完成项）执行提交 `5154324` 在 `main` 祖先链内，可直接 `git show` 核对；`R03_REDESIGN_SOURCE_INDEX.md` 已建立部分模块定位。 | **仓库侧阻碍**：`continuous_r01_window`（`a08b953`，56 完成项）与 `redesign_simple_20261210_024032`（`9c08646`，103 完成项）均不在 `6ed4e3ef` 祖先内且远端 0 tag，且缺“实验 ID → 执行 commit/tag → 精确函数位置”总表（[P1-1](#p1-1)）。**固有缺口**：12 月批次服务器 `lab_git=c0cdabe` 有未提交脏改动且无 diff 存档（见 §8）。 |
| **2. 找到实际训练配置和模型权重** | **配置半畅通 / 权重仅路径登记** | 39 份历史配置在 `configs/training/`，`records/server_uploads/` 回执记录了服务器权重绝对路径与阶段配置；12-15 `full_training/` 有完整配置。 | **仓库侧阻碍**：`configs/training/` 混放 17 份标签态配置无说明且丢弃了 `mech` 两阶段（[P1-2](#p1-2)、[P1-5](#p1-5)）。**固有缺口**：模型权重均留在服务器磁盘（符合不入 Git 规则），离线无法直接加载复测。 |
| **3. 找到训练过程数据（loss/LR/逐轮曲线）** | **部分可用（固有缺口为主）** | 仓库含 `records/analyses/redesign_20261213_epochs.csv`（136 行 12 月批次轮次采样损失）、`records/analyses/author_training_curves_20261214.csv`（作者 150 轮曲线），以及部分训练回执摘要。 | **固有缺口**：绝大多数历史训练（尤其是 Phase 4 早期与 PTv3 50 轮）的完整逐轮 `train.log`/LR/梯度/验证曲线仅存服务器，Git 仅留轻量汇总，无法离线重画全部历史训练曲线（属历史资产边界，非本次清理造成）。 |
| **4. 找到逐类 IoU、场景级和专项评测数据** | **高度可行** | 574 份 JSON 原始回执（含 271 完成评测、269 项分组指标）、`evaluation_evidence_20261214.csv`（288 行）、`redesign_20261213_evaluations.csv`（73 行）、`redesign_20261213_comparisons.csv`（53 组配对与 95% CI）、`camera_coverage_effects_20261213.csv`（6,019 帧分区）均完整无损。 | **固有缺口**：12 月批次仍有 28 份评测缺逐场景混淆矩阵（文档已如实披露）；`continuous_r01_window` 部分早期项无场景矩阵。 |
| **5. 找到当时的研究动机和方案** | **基本可行（受 P1-2 / P1-3 制约）** | `docs/research/`（`literature_202611`、`sensor_heterogeneity_202611`、`autonomous_baseline_202612`、`redesign_202612` 00–10）、`docs/RESEARCH_PLAN.md`（758 行复盘）、`docs/FOUR_BRANCH_RESEARCH.md` 均完整保留。 | **仓库侧阻碍**：`PROPOSAL_RUNBOOK.md`（缺 321 行）、`PTV3_OFFICIAL_PARITY_AUDIT.md`（缺 283 行）、`NEXT_PHASE_EXECUTION_PLAN.md`（缺 136 行）、`CODE_IMPLEMENTATION_ROADMAP.md`（缺 167 行）、`HANDOFF.md`（缺 12-07~10 段）被旧版覆盖，导致 12-04~12-10 期间多处动机/资源/复评推理在当前工作树中断档（[P1-2](#p1-2)）。 |
| **6. 对比不同版本的代码实现** | **有条件可行（需推标签 + 防混淆）** | 本地 `git diff 5154324..a08b953`、`a08b953..9c08646`、`9c08646..6ed4e3ef` 可精确比对历史实跑版与重构版差异；`claude_review_20261205.md` 与 12-16 两份代码审计提供了关键差异基线。 | **仓库侧阻碍**：若归档标签不先推送，删分支后无法对比 `a08b953`/`9c08646`/`0c2fc36`；此外 `experiments/` 与 `full_training/experiments/` 存在同名目录重复（[P1-5](#p1-5)），需明确切勿将当前 `experiments/` 迁移版等同于历史实跑代码。 |
| **7. 分析实验现象并追溯其原因** | **基本可行（受 P1-2 / P1-3 干扰）** | 两份 12-16 深度代码审计（`CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`、`RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md`）+ `claude_review_20261205.md` + `RESEARCH_PLAN.md` 已定位大部分代码—现象因果链。 | **仓库侧阻碍**：`docs/research/` 中 `dec3` 0.8m/平均池化错误回流与 VINO 错误卡片可能误导新 AI 的归因分析（[P1-3](#p1-3)）；`PROJECT_CONTEXT.md` 中 8 处指向旧本地审计目录的死引用需修复（[P2-1](#p2-1)）。 |
| **8. 利用历史论文和阅读卡重新设计网络** | **高度可行** | `docs/literature/` v2.2（25 正式索引 + 15 候选 + 24 张含负面证据的精读卡 + 6 综合报告 + 176 渠道监测）与 `THESIS_IMPROVEMENT_ROADMAP_20261216.md` 完整无损、结构严格、经 `validate.py` 核验。 | **轻微缺口**：需同步修复 [P1-3](#p1-3)（VINO 事实回退）、[P1-5](#p1-5)（统一两份 `EXPERIMENT_PROPOSALS.md` 并纳入 `#review-1215` 判伪表）与 [P2-6](#p2-6)（卡片数/索引数小漂移）。 |

---

## 7. 已确认问题清单与完整证据（P0 / P1 / P2 / P3）

> **P0 判定说明**：本轮独立复检确认 **P0 = 0 项**。原因是全部 19 个历史分支和 PR #1–#3 目前仍完好保留在 GitHub 远端，`main` 未被改写，**尚未发生不可逆的科研资产永久丢失**。但特别预警：**若未先解决 [P1-1](#p1-1)（推送 19 个归档标签并核验 SHA）即执行删分支，P1-1 将直接升级为 P0 级不可恢复追溯断裂事故。**

---

### P1 级问题（影响历史实验追溯、核心资产完整性、文档权威性或公开仓库合规性）

#### <a name="p1-1"></a>P1-1：37.2% 的已完成服务器实跑回执指向非 `6ed4e3ef` 祖先提交，远端尚无归档标签，且缺“实验 ID → 实跑源码”总索引

1. **具体问题**：全库 427 项已完成服务器回执中，159 项（`continuous_r01_window` 56 项 + `redesign_simple_20261210_024032` 103 项）的实际执行代码提交 `a08b953cd283` 与 `9c08646c5c71` 均**不是**候选提交 `6ed4e3ef` 的 Git 祖先；但远端 `git ls-remote --tags` 当前为 **0 个标签**。同时，现行文档缺少一张可直接按实验 ID 反查“执行 commit / 归档标签 / 精确配置 / 精确代码文件”的统一追溯索引表。
2. **清理前证据**：
   - `records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/progress.json`：`source_snapshot.source_git.sha = "a08b953cd283a02583550ba5bb57b5c316db39ad"`（对应 `codex/research-model-dev-r02`）。
   - `records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/progress.json`：`source_snapshot.source_git.sha = "9c08646c5c7102ab59e3ab9d1aca6c65ea59a636"`（对应 `codex/redesign-202612-implementation`）。
   - `docs/REPRODUCTION.md:48`、`docs/EXPERIMENTS.md:205-250`、`docs/RESEARCH_PLAN.md:558-698`、`docs/audits/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md:4` 均直接以 GitHub blob URL 引用 `9c08646`、`a08b953`、`0c2fc36`。
3. **清理后证据**：
   - 独立执行 `git merge-base --is-ancestor a08b953cd283 6ed4e3ef` → **False**；`git merge-base --is-ancestor 9c08646c5c71 6ed4e3ef` → **False**。
   - 独立执行 `git ls-remote --tags https://github.com/66322/pointcloud.git` → **输出为空（0 tags）**。
   - `docs/archive/DECISION_LOG.md:26` 仍将“历史归档标签是否推送到远端”列为“待用户拍板”。
4. **对应提交 SHA 及文件路径**：候选 `6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；涉及 `records/server_uploads/{continuous_r01_window,redesign_simple_20261210_024032}/*/progress.json`、`docs/archive/DECISION_LOG.md:26`、`docs/archive/BRANCH_ARCHIVE_INDEX.md`、`docs/archive/R03_REDESIGN_SOURCE_INDEX.md`、`docs/EXPERIMENTS.md`。
5. **可能造成的影响**：一旦后续正式清理按计划删除 18 个历史分支而未将 19 个 `archive/pre-cleanup-20261216/*` 标签推上远端，`a08b953` 与 `9c08646` 将在远端变成孤立不可达对象，导致 159 项已完成历史实验在远端失去真实执行源码，且仓库内大量 GitHub 源码直链失效；即使保留标签，缺实验 ID→实跑代码映射表也会大幅增加下一阶段历史实验深挖的误读风险（误把 `experiments/` 迁移原型当历史实跑代码）。
6. **建议修复方案**：
   - **合入前**：在 `docs/archive/R03_REDESIGN_SOURCE_INDEX.md`（或新建 `docs/archive/EXPERIMENT_EXECUTION_TRACEABILITY.md` 并由 `docs/EXPERIMENTS.md` 链出）补齐按 `run_id` / 实验组映射的 `source_git`、对应 `archive/pre-cleanup-20261216/*` 标签名、实际执行源码路径与 `git show <tag>:<path>` 查验命令；将 `DECISION_LOG.md:26` 明确改为“推送归档标签为删除任何历史分支前的**硬前置条件**”。
   - **正式清理阶段**：强制先推送全部 19 个 `archive/pre-cleanup-20261216/*` 标签并运行 `git ls-remote --tags origin` 逐条校验 SHA，未完成前严禁删除任何历史分支。
7. **是否阻断正式合入 `main`**：**是（文档索引补齐阻断合入；远端推标签阻断正式删分支）**。

---

#### <a name="p1-2"></a>P1-2：`r02`/`r03`/`redesign-impl`/`redesign-mech` 多份核心文档与配置存在旧版覆盖或版本取旧遗漏（证伪自查报告“缺失数 = 0”）

1. **具体问题**：`docs/archive/REVIEW_GUIDE.md:44` 声称“对 r03/redesign：docs、configs、records 路径在候选树中缺失数 = 0（全部文档/配置/记录已并入或由更新版覆盖）”。经逐文件行数与内容 diff 核查，该判断仅检查了“路径是否存在”，实质上存在三类重要内容丢失/错覆盖：
   - **类别 A（6 份同路径核心文档保留了过时的 `main@5e0092f` 旧版，从未在 `docs/archive/r03/` 归档 `r03`/`impl` 的大幅增补版，合计遗漏 1,003 行）**：
     - `docs/PTV3_OFFICIAL_PARITY_AUDIT.md`：`6ed4e3ef` 仅 **69 行**（12-05 旧稿，竟仍写 PTv3 10-TTA 终评无回执，且正被根 `README.md:23` 直接链接！）vs `r03@b98446e`/`impl@9c08646` **352 行**（**遗漏 283 行**：官方 PTv3 复现结果、OPR 原始点恢复诊断、50 轮权重恒等复评、官方复现执行方案、`r01` 训练入口验收）。
     - `docs/PROPOSAL_RUNBOOK.md`：`6ed4e3ef` **1,033 行** vs `r03`/`impl` **1,354 行**（**遗漏 321 行**：r03 独立续做、12-05 r04 接续与资源、VINO 环境与发布校验摘要、74 项冻结视觉风险独立验证、DITR/LitePT-S 共享资产、H800 资格；且 `docs/archive/r03/RESOURCE_PREPARATION_20261206.md` 仍反向引用这些章节）。
     - `docs/PHASE4_MAINTENANCE_RUNBOOK.md`：`6ed4e3ef` **110 行** vs `r03`/`impl` **260 行**（**遗漏 150 行**：r03 维护准入离线复验、首步诊断修复后独立重跑与 `ab0dd777` 15 项失败审计）。
     - `docs/archive/CODE_IMPLEMENTATION_ROADMAP.md`：**78 行**（`main`）vs `r03` **245 行**（**遗漏 167 行**）。
     - `docs/archive/NEXT_PHASE_EXECUTION_PLAN.md`：**191 行**（`main`）vs `r03` **327 行**（**遗漏 136 行**：四方向与 A/B/C 执行池、12-06 早期 A–E 候选）。
     - `docs/archive/CODE_COVERAGE_AUDIT.md`：**135 行**（`main`）vs `r03` **181 行**（**遗漏 46 行**）。
   - **类别 B（5 份已归档至 `docs/archive/r03/` 的文档错取了 12-06 `r03@b98446e` 而非 12-09/10 `impl@9c08646`/`mech@0c2fc36` 最新版）**：
     - `docs/archive/r03/HANDOFF.md`：**501 行**（`r03`）vs `impl` **521 行**（**丢失 12-07~10 关键说明**：精确解释 184 项恢复队列、95 项阻塞、14 个历史父权重与 221 节点 12 月白名单）。
     - `docs/archive/r03/CONTINUOUS_CAMPAIGN_RUNBOOK.md`：**327 行**（`r03`）vs `impl` **450 行**（+123 行）/ `mech` **510 行**（+183 行）。
     - `docs/archive/r03/RESOURCE_PREPARATION_20261206.md`：**140 行** vs `impl` **150 行**（丢失 `December 服务器资源登记` 与 DINOv2-g SHA-256）。
     - `docs/archive/r03/EXPERIMENT_MASTER.md`（431 vs 433 行）与 `EXPERIMENT_MATRIX.md`（666 vs 670 行）缺失 12-09 修订头注。
   - **类别 C（配置变体遗漏）**：`configs/training/research_redesign_202612.json` 仅保留 `impl@9c08646` 版，丢弃了 `mech@0c2fc36` 独有的 `REDESIGN-I1-SUBPATCH` 与 `REDESIGN-P1-SEMANTIC-SLOTS` 两阶段（21 行配置），且未另存 `-mechanisms` 副本。
2. **清理前证据**：分支 `codex/claude-research-continuation-r03@b98446e`、`codex/redesign-202612-implementation@9c08646`、`codex/redesign-202612-mechanisms@0c2fc36` 对应路径完整文件（可通过 `git show <sha>:<path> | wc -l` 复现）。
3. **清理后证据**：候选 `6ed4e3ef` 中上述 6 份 `docs/` 或 `docs/archive/` 文件与 `main@5e0092f` 相同或仅增归档头；`docs/archive/r03/` 5 份文件经 `git diff b98446e:docs/<f> 6ed4e3ef:docs/archive/r03/<f>` 证实为 `b98446e` 旧版；`git diff 0c2fc36:configs/training/research_redesign_202612.json 6ed4e3ef:configs/training/research_redesign_202612.json` 显示 2 个机制阶段被删除。
4. **对应提交 SHA 及文件路径**：`b98446ea3ee096bb32d92601c8fea989f3adbb84`、`9c08646c5c7102ab59e3ab9d1aca6c65ea59a636`、`0c2fc36db252a4edf40fca1932ee93b61bbe9565` vs `6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；路径见上文清单及 `docs/archive/REVIEW_GUIDE.md:44`、`README.md:23`。
5. **可能造成的影响**：下一阶段重新分析 12-04~12-10 历史实验（尤其是 PTv3 复现/OPR 诊断、74 项冻结视觉风险、VINO 资源核验、184→129 队列背景、语义槽与子块配置）时，若仅看 `main` 工作树会读到过期矛盾信息（如根 README 链接的 `PTV3_OFFICIAL_PARITY_AUDIT.md` 仍说无 10-TTA 回执），直接损害复盘准确性。
6. **建议修复方案**：
   - 将 `impl@9c08646` 的 `PTV3_OFFICIAL_PARITY_AUDIT.md`、`PROPOSAL_RUNBOOK.md`、`PHASE4_MAINTENANCE_RUNBOOK.md`（或将其最新完整版补档至 `docs/archive/r03/` 并更新 `docs/` 现行文件头部与 `README.md:23` 链接）及 `CODE_IMPLEMENTATION_ROADMAP.md`、`NEXT_PHASE_EXECUTION_PLAN.md`、`CODE_COVERAGE_AUDIT.md` 的 `r03`/`impl` 版本补充归档到 `docs/archive/r03/`；
   - 将 `docs/archive/r03/{HANDOFF,CONTINUOUS_CAMPAIGN_RUNBOOK,RESOURCE_PREPARATION_20261206,EXPERIMENT_MASTER,EXPERIMENT_MATRIX}.md` 升级为 `impl@9c08646`（并在 `CONTINUOUS_CAMPAIGN_RUNBOOK` 另留或注明 `mech@0c2fc36` 增量）；
   - 将 `mech@0c2fc36:configs/training/research_redesign_202612.json` 另存为 `configs/training/research_redesign_202612_mechanisms.json`（标明历史标签态配置）；
   - 更正 `REVIEW_GUIDE.md` 与清理报告中的“缺失数 = 0”表述。
7. **是否阻断正式合入 `main`**：**是**。

---

#### <a name="p1-3"></a>P1-3：`docs/research/` 发生科研事实回退（丢失 `r03` 已核实的 P209 VINO 开源/DINOv2-g 及 `dec3` 0.4m / `max` 池化修正）

1. **具体问题**：清理后 `docs/research/` 直接继承了 `main@5e0092f` 较旧的 4 份研究报告，导致 `r03@b98446e` 中已经按官方代码与仓库核实并修复的两处重大科研事实错误回流至当前工作树：
   - **P209 VINO 事实错误**：`01c_extended_cards_2025_2026_p201_plus.md` 与 `14_deep_research_five_themes_20261202.md` 仍将 VINO 标为“**是否开源：否**”并误称为“**DINOv3 多视角原型**”，丢失 `r03` 2026-12-05 核实修正（已开源 `github.com/AdrianKruse/VINO@16c0c5c` + HF 权重，视觉编码器为 **DINOv2-g/14**，附已核实 Stage1/Stage2/FT 指标表），且与同库 `docs/research/claude_continuation_20261204.md` 及 `full_training/reproduction/R08_vino/` 自相矛盾。
   - **DITR `dec3` 架构事实错误**：`18_four_track_innovation_and_empirical_synthesis.md` 与 `19_unimodal_vision_and_pointcloud_research.md` 仍把 DITR `dec3` 写成“**最粗 0.8m 层**”和“**0.8m 粗网格池化平均**”，丢失 `r03` 按上游 DITR 源码核实的修正（`dec3` 是 `0.8m → 0.4m` 上采样层，且 DITR 使用 `segment_csr` **max** 归约而非平均池化）。
2. **清理前证据**：`git diff 5e0092f b98446e -- docs/research/` 可完整复现 4 个文件的勘误增删。
3. **清理后证据**：`git diff 5e0092f 6ed4e3ef -- docs/research/autonomous_baseline_202612/01c_extended_cards_2025_2026_p201_plus.md docs/research/autonomous_baseline_202612/14_deep_research_five_themes_20261202.md docs/research/literature_202611/18_four_track_innovation_and_empirical_synthesis.md docs/research/literature_202611/19_unimodal_vision_and_pointcloud_research.md` **输出为空**（4 文件仍停留在 `5e0092f` 错版）。
4. **对应提交 SHA 及文件路径**：`b98446ea3ee096bb32d92601c8fea989f3adbb84` vs `6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；涉及 `docs/research/autonomous_baseline_202612/{01c_extended_cards_2025_2026_p201_plus,14_deep_research_five_themes_20261202}.md`、`docs/research/literature_202611/{18_four_track_innovation_and_empirical_synthesis,19_unimodal_vision_and_pointcloud_research}.md`。
5. **可能造成的影响**：这两处均属于底层事实与机制判断错误；后续 AI 在重写科研方案与分析融合层尺度（B9/F/尺度分工）或复核 VINO 路线时，一旦读到这 4 份历史调研报告会被直接误导。
6. **建议修复方案**：从 `b98446e` 合入这 4 份文档中已核实的 VINO 开源/DINOv2-g 与 `dec3` 0.4m/`segment_csr max` 勘误补丁（同时保留 `docs/research/literature_202611/` 已冻结标注，在勘误处注明“按 `r03@b98446e` 源码核实勘误”）。
7. **是否阻断正式合入 `main`**：**是**。

---

#### <a name="p1-4"></a>P1-4：现行服务器批次入口 `full_training/docs/SERVER_BATCH.md` 仍硬编码 `origin/codex20261213`，正式清理后将直接失效

1. **具体问题**：`full_training/docs/SERVER_BATCH.md` 是仓库根 `README.md:23` 指向的现行服务器执行入口，但其 L3、L9、L11、L13 仍硬编码 `codex20261213` 并执行 `git fetch/worktree/merge origin/codex20261213`。然而 `docs/archive/PROJECT_CLEANUP_REPORT_20261216.md:234`（§16）错误地声称已核查全部现行 runbook 分支引用、`codex20261213` 仅残留在已归档文档中。
2. **清理前证据**：`codex20261213@d0b0c09:full_training/docs/SERVER_BATCH.md:3,9,11,13`（清理前针对临时分支编写，当时合理）。
3. **清理后证据**：`6ed4e3ef:full_training/docs/SERVER_BATCH.md:3,9,11,13` 原封未动：
   - L3：`代码同步使用 codex20261213。`
   - L9：`git -C "$project" fetch origin refs/heads/codex20261213:refs/remotes/origin/codex20261213`
   - L11：`git -C "$project" worktree add --detach "$checkout" origin/codex20261213`
   - L13：`git -C "$checkout" merge --ff-only origin/codex20261213`
4. **对应提交 SHA 及文件路径**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；`full_training/docs/SERVER_BATCH.md:3,9,11,13`、`README.md:23`、`docs/archive/PROJECT_CLEANUP_REPORT_20261216.md:234`。
5. **可能造成的影响**：正式清理删除 `codex20261213` 分支后，按该入口在服务器同步代码会立即报错退出；且执行方自查报告与实际文件矛盾，暴露文本检索漏查。
6. **建议修复方案**：将 `full_training/docs/SERVER_BATCH.md` 改为参数化分支变量（如 `BRANCH="${BRANCH:-main}"`，并注明正式合入前测试可传 `cleanup-review-20261216`，清理稳态后按当前批准分支如 `main` 或各自工作分支同步），同步修正清理报告 §16 表述。
7. **是否阻断正式合入 `main`**：**是**。

---

#### <a name="p1-5"></a>P1-5：实验方案双主权冲突（`docs/` vs `full_training/docs/` 缺 12-15 修订）、过时 `docs/EXEC_20261214.md` 与重复代码目录残留、以及 `configs/training/` 混放 17 个不可运行标签态配置

1. **具体问题**：整合后存在三处紧耦合的代码/方案/配置混淆问题：
   - **方案总纲双主权分叉**：`AGENTS.md` §8（L126）指定 `docs/EXPERIMENT_PROPOSALS.md` 为唯一方案总纲，但它仍是 **2026-12-14 旧版（432 行）**，仍写 DITR“两张 H100 各 6，每次单独使用两卡”（L86/L413）；而真正的 **2026-12-15 修订版（471 行，含整节 `## 12 月 15 日修订`、`#review-1215` 判伪矩阵、P0/P0' 区分、P1/F0 95% 场景置信区间、DITR 单卡 12 适配、`BASELINE_REPRODUCTIONS_2026.md` 与 RangeRet 替换 MixPT-S 缺码假设）**却孤立留在 `full_training/docs/EXPERIMENT_PROPOSALS.md`——而 DeepSeek 自己的子报告 `docs/archive/audits/20261216/reports/docs.md:72,130-131` 曾明确警告需合并去重，实际清理却遗漏执行。
   - **过时执行文档与重复占位目录**：cherry-pick 本地提交 `8f1644b`/`c740b2c` 将 `docs/EXEC_20261214.md` 直接放入现行 `docs/` 根目录（未在 `AGENTS.md` §8 登记），该文仍以 `deepseek/refactor` 为目标分支、仍声称 `docs/EXPERIMENT_PROPOSALS.md` 是 12-11 版、仍规定冻结学生修正头跑 **6 轮 / Batch 6 / seed 20261101**（与 12-14/12-15 50 轮决定直接冲突，见 `full_training/docs/STATUS.md:126`）；同时在 `experiments/point/teacher_relation/` 与 `experiments/fusion/frozen_student_correction/` 留下半成品占位目录（其 README L5 也错写 `docs/EXPERIMENT_PROPOSALS.md` 为 12-11 版），与 `full_training/experiments/{image/teacher_relation,fusion/frozen_student_correction}/` 完整实现重复冲突。
   - **配置目录混放 17 个不可运行的历史配置**：`configs/training/`（39 个 JSON）并入了 17 个 `r03`/`redesign` 历史配置（如 `r03_independent_gate.json`、`r03_metric_local.json`、`r04_*.json`、`research_redesign_202612.json` 等），其引用的方法名在当前 `pointcloud_lab/phase4_methods.py` 中不存在，但目录内无 `README.md` 区分可运行配置与仅用于归档追溯的标签态配置。
2. **清理前证据**：
   - `codex20261213@d0b0c09:full_training/docs/EXPERIMENT_PROPOSALS.md`（471 行，2026-12-15）vs `docs/EXPERIMENT_PROPOSALS.md`（432 行，2026-12-14）。
   - `docs/archive/audits/20261216/reports/docs.md:72,130-131` 明确提出方案双 owner 冲突。
   - 本地提交 `8f1644b` / `c740b2c` 写于 12-14 上午（早于 12-14 晚完整训练拍板及 12-15 `full_training/` 落地）。
3. **清理后证据**：
   - `git diff --no-index docs/EXPERIMENT_PROPOSALS.md full_training/docs/EXPERIMENT_PROPOSALS.md` 实测 **+63 / −24 行实质分叉**，整个 `#review-1215` 节缺失于根方案。
   - `docs/EXEC_20261214.md:3-19`、`experiments/point/teacher_relation/README.md:5`、`experiments/fusion/frozen_student_correction/README.md:5` 仍写旧 12-11 / 6 轮口径。
   - 独立校验 `configs/training/*.json` 对 `pointcloud_lab.phase4_methods` 显示 `r03_independent_gate.json`、`r03_metric_local.json`、`r04_{calibration_covariance,factored_gate,observation_state,pixel_detail,range_context,token_template}.json` 等均含当前未注册方法，且 `configs/training/README.md` 不存在。
4. **对应提交 SHA 及文件路径**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`（及 cherry-pick `8f1644b`、`c740b2c`）；`docs/EXPERIMENT_PROPOSALS.md`、`full_training/docs/EXPERIMENT_PROPOSALS.md`、`docs/EXEC_20261214.md`、`experiments/{point/teacher_relation,fusion/frozen_student_correction}/`、`configs/training/`。
5. **可能造成的影响**：新 AI 按 `AGENTS.md` 只读根 `docs/EXPERIMENT_PROPOSALS.md` 会漏掉整份 12-15 核心修订（甚至沿用已撤回的双卡限定与 MixPT-S 误判）；误读 `docs/EXEC_20261214.md` 会把已撤回的 6 轮方案当成现行执行指令；误用 `configs/training/` 或 `experiments/` 重复目录会造成运行失败或改错代码树。
6. **建议修复方案**：
   - 将 `full_training/docs/EXPERIMENT_PROPOSALS.md` 的 12-15 修订（含 `#review-1215`、单卡 12、RangeRet 与置信区间）合入根 `docs/EXPERIMENT_PROPOSALS.md` 作为唯一方案总纲；将 `full_training/docs/EXPERIMENT_PROPOSALS.md` 改为精简指针或更名为 `IMPLEMENTATION_SPEC.md` 避免双 owner；
   - 将 `docs/EXEC_20261214.md` 移入 `docs/archive/` 并加“已由 12-14/12-15 完整训练决定与 `full_training/` 取代”头注；在 `experiments/{point/teacher_relation,fusion/frozen_student_correction}/README.md` 顶部标注已被 `full_training/experiments/` 取代（同时保留 `tests/test_teacher_relation_pairs.py` 与 `tests/test_frozen_student_heads.py` 不破）；
   - 在 `configs/training/` 新增 `README.md`（或将标签态配置移入 `configs/training/archive_r03_redesign/` 并更新索引），明确标注哪些配置仅作历史定义且需检出对应归档标签才可运行。
7. **是否阻断正式合入 `main`**：**是**。

---

#### <a name="p1-6"></a>P1-6：公开仓库清理新增/导入文档中泄露个人 Windows 用户名路径（及纯文本企业邮箱转储），违反 `AGENTS.md` §10.4 与 §11

> **隐私脱敏声明**：以下问题记录严格隐藏真实个人用户名与企业邮箱，仅给出脱敏占位符、确切文件位置、行号与修复要求。

1. **具体问题**：`https://github.com/66322/pointcloud` 为**公开 GitHub 仓库**，`AGENTS.md` §10.4 & §11 明确禁止“把个人路径写进将进入 `main` 的文档”。但本次清理**新编写**的 `docs/archive/BRANCH_ARCHIVE_INDEX.md` 及导入的审计/报告文件中，明文写入了带个人 Windows 用户名的绝对目录路径 `C:/Users/<REDACTED_USER>/.codex/worktrees/redesign-202612/pointcloud`（4 文件 5 处）；此外，导入的 `docs/archive/audits/20261216/github-api/pr{1,2,3}_commits_per_page_100.json` 与 `docs/archive/audits/20261214/codex20261213分支精读报告_20261214.md:13` 也在仓库文本中明文转储了个人企业邮箱 `<REDACTED_EMAIL>`。
2. **清理前证据**：`main@5e0092f` 工作树中不存在上述 4 份清理新增/导入文件。
3. **清理后证据**：对个人用户名关键词执行全仓 `git grep -n` 实测命中如下脱敏位置：
   - `docs/archive/BRANCH_ARCHIVE_INDEX.md:70`（**本轮新写文档**）：含 `C:/Users/<REDACTED_USER>/.codex/worktrees/redesign-202612/pointcloud`（1 处）
   - `docs/archive/audits/20261210/点云项目现状核查与优化建议_20261210.md:50,56`（本轮导入）：同上（2 处）
   - `docs/archive/audits/20261216/reports/recovery-assets.csv:21` & `docs/archive/audits/20261216/reports/recovery.md:151`（本轮导入）：同上（2 处）
   - `docs/archive/audits/20261214/codex20261213分支精读报告_20261214.md:13` & `docs/archive/audits/20261216/github-api/pr{1,2,3}_commits_per_page_100.json`（多处 `"email": "<REDACTED_EMAIL>"`）
   - （注：历史 Git commit metadata 本身已存在该邮箱，不建议改写历史，但新入库文本文件不应继续明文扩散。）
4. **对应提交 SHA 及文件路径**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；见上列文件路径与行号，`AGENTS.md:171,181`。
5. **可能造成的影响**：在公开仓库直接暴露作者个人操作系统用户名与工作路径、公司域名邮箱，违反项目自定隐私红线，且在 `REVIEW_GUIDE.md:58` 明确要求核查“无私密路径误入”。
6. **建议修复方案**：将上述 4 文件 5 处 Windows 用户目录脱敏替换为 `%USERPROFILE%/.codex/worktrees/redesign-202612/pointcloud`（或 `<LOCAL_USER_HOME>/.codex/...`）；对 `docs/archive/audits/20261216/github-api/*.json` 中 commit author 邮箱字段及 `codex20261213分支精读报告_20261214.md:13` 邮箱做脱敏处理（保留 SHA 与统计事实），然后补跑 `git grep` 确认 0 个人路径及明文个人邮箱残留。
7. **是否阻断正式合入 `main`**：**是（公开仓库合入前必须脱敏）**。

---

### P2 级问题（文档冲突、索引缺失、知识组织不严谨；建议合入前一并修复）

#### <a name="p2-1"></a>P2-1：`docs/PROJECT_CONTEXT.md` 残留 8 处不存在的本地未迁移路径，且 §14 审计路径指错目录

1. **具体问题**：核心上下文入口 `docs/PROJECT_CONTEXT.md` 中 8 处仍写清理前的本机目录 `代码与方案审计/研究方案与代码实现一致性复核_20261216.md`（仓库内实际路径为 `docs/audits/RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md`），且 L264 暗示 `THESIS_IMPROVEMENT_ROADMAP_20261216.md` 与 `CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md` 位于 `docs/literature/` 而非迁移后的 `docs/audits/`。
2. **清理前证据**：本地分析文件原位于 `D:\大论文\代码与方案审计\`、`gemini@4fa9a01` 原位于 `docs/literature/`。
3. **清理后证据**：`docs/PROJECT_CONTEXT.md:139,142,144,155,157,158,160,220` 出现 `代码与方案审计/研究方案与代码实现一致性复核_20261216.md`；L264 指向 `docs/literature/`。
4. **对应提交 SHA 及文件路径**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；`docs/PROJECT_CONTEXT.md:139-160,220,264`。
5. **可能造成的影响**：新 AI 按核心上下文读取审计证据时找不到文件，触发反复全局搜索或误以为文件缺失。
6. **建议修复方案**：统一替换为仓库内相对链接 `[RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md](../RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md)`，并将 L264 改为指向 `docs/audits/`。
7. **是否阻断正式合入 `main`**：**否（但强烈建议合入前顺手修复，工作量 <5 分钟）**。

#### <a name="p2-2"></a>P2-2：`docs/STATUS.md` 下一阶段科研目标与用户最新优先级脱节，且存在分支数/快进描述误差

1. **具体问题**：① `docs/STATUS.md` §10（L104–107）将清理后的下一步科研工作写为直接上机跑 D0/F0/R01，未反映“先重新深入分析全部历史实验并重写科研方案”的首要阶段目标；② `STATUS.md:71` 误写删除“`cleanup-review-20261216` 与 19 个旧分支”（19 个含 `main`，实际非 `main` 旧分支为 **18 个**）；③ `docs/archive/BRANCH_ARCHIVE_INDEX.md:120` 称 `gemini` 分支为“非快进更新”，与 `PROJECT_CLEANUP_REPORT_20261216.md:212` 及 `git merge-base --is-ancestor 4fa9a01 6ed4e3ef = True`（可正常快进）矛盾。
2. **清理前证据**：远端清理前共 19 分支 = 1 个 `main` + 18 个非 `main` 分支；`gemini@4fa9a01` 已被合入 `6ed4e3ef` 成为祖先。
3. **清理后证据**：`docs/STATUS.md:71,104-107`、`docs/archive/BRANCH_ARCHIVE_INDEX.md:120`、`docs/archive/PROJECT_CLEANUP_REPORT_20261216.md:212`。
4. **对应提交 SHA 及文件路径**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；上述三文件及行号。
5. **可能造成的影响**：下一轮接手 AI 可能误把“准备上机跑旧方案”当成第一优先级；执行清理指令时可能因误数分支数或误判 `gemini` 非快进而使用不必要的高风险命令。
6. **建议修复方案**：在 `docs/STATUS.md` §10 将“结合实跑源码、训练/评测数据、原始回执与文献重新深入分析全部历史实验并重写科研方案”列为清理合入后的第一阶段科研任务（原 D0/F0/R01 队列标为重写后再行审定）；将 L71 改为“18 个非 main 历史分支 + `cleanup-review-20261216`”；更正 `BRANCH_ARCHIVE_INDEX.md:120` 为快进更新。
7. **是否阻断正式合入 `main`**：**否（强烈建议合入前修复）**。

#### <a name="p2-3"></a>P2-3：`docs/EXPERIMENTS.md`、`reproduction/ptv3/README.md`、`docs/REPRODUCTION.md` 与 `ASSET_MIGRATION_INDEX.csv` 多处陈述过时或相互矛盾

1. **具体问题**：
   - `d188d33` 已将 `pointcloud_lab/official_ptv3.py` 与 `official_ptv3_identity.py` 迁回仓库，但 `docs/EXPERIMENTS.md:211` 与 `reproduction/ptv3/README.md:53-55,68-69` 仍写二者“未迁移/不在当前分支”。
   - `docs/EXPERIMENTS.md:50` 仍写 P1 `pointwise`/`lss` “实际训练配置仍待完整回执确认”，直接与同文件 §7 L243（“不再列为待确认；旧稿已撤”）自相矛盾；L208–209 称 VINO/语义槽/子块未迁移而 `experiments/` 已有迁移原型（应区分“未迁移执行版”与“仅有合成原型”）。
   - `docs/archive/ASSET_MIGRATION_INDEX.csv` 第 28 行（`REC-13`）声称 `docs/REPRODUCTION.md` 已“R01-R08/A01 appendix linked via full_training docs”，但 `docs/REPRODUCTION.md` 全文对 R01–R08、A01、`NEW_BASELINE_QUEUE.md`、`BASELINE_REPRODUCTIONS_2026.md` **零引用**。
2. **清理前证据**：`codex20261213@d0b0c09` 在合入 `d188d33` 前确实不含 `official_ptv3*.py`。
3. **清理后证据**：`pointcloud_lab/official_ptv3.py`（237 行）与 `pointcloud_lab/official_ptv3_identity.py`（98 行）存在于 `6ed4e3ef`；`docs/EXPERIMENTS.md:50,208-211,243`、`reproduction/ptv3/README.md:53-55,68-69`、`docs/REPRODUCTION.md`、`docs/archive/ASSET_MIGRATION_INDEX.csv:28`。
4. **对应提交 SHA 及文件路径**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；上述 4 文件。
5. **可能造成的影响**：误导后续 AI 重复迁移已有文件、误判 P1 初始化悬案未结、或在 `docs/REPRODUCTION.md` 找不到 R01–R08/A01 复现队列入口。
6. **建议修复方案**：同步更新 `docs/EXPERIMENTS.md`（修正 L50、L208–211）、`reproduction/ptv3/README.md`（标明 `official_ptv3*.py` 已在工作树）并在 `docs/REPRODUCTION.md` 末尾补齐 `full_training/docs/{NEW_BASELINE_QUEUE,BASELINE_REPRODUCTIONS_2026,BASELINE_PAPER_EVIDENCE_2026}.md` 链接。
7. **是否阻断正式合入 `main`**：**否（建议合入前修复）**。

#### <a name="p2-4"></a>P2-4：`full_training/docs/STATUS.md` 与 `full_training/README.md` 内部状态自相矛盾并残存过期分支说明

1. **具体问题**：`full_training/docs/STATUS.md:43,60` 仍写 A01 共同有效点集与 37×66 网格接入“仍待落实”且 L60 链接旧提交 `e0406ca`，与同目录 `NEW_BASELINE_QUEUE.md:7` 及实际已落地的 `full_training/reproduction/A01_anyup/evaluate.py` 矛盾；L156 仍保留“本分支以 `deepseek/refactor` 的 `a4a3a11` 为起点，只同步研究记录与说明”的过期段落；`full_training/README.md:59` 仍提示 DeepSeek 去实现已实现的 §4.1 和 §5.2。
2. **清理前证据**：`codex20261213@d0b0c09` 已合并 `A01_anyup/evaluate.py` 但未清扫 `full_training/docs/STATUS.md` 旧段。
3. **清理后证据**：`6ed4e3ef:full_training/reproduction/A01_anyup/evaluate.py` 存在且可执行；`full_training/docs/STATUS.md:43,60,156` 与 `full_training/README.md:59` 仍留旧述。
4. **对应提交 SHA 及文件路径**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；`full_training/docs/STATUS.md:43,60,156`、`full_training/README.md:59`。
5. **可能造成的影响**：误导后续开发者重复开发 A01 评测器或误解 `full_training/` 基线来源。
6. **建议修复方案**：更新 `full_training/docs/STATUS.md` L43/L60（改链本仓库 `../reproduction/A01_anyup/` 并标明评测代码已落地、仅待服务器真实数据验证）、删改 L156 过时起点声明与 `full_training/README.md:59`。
7. **是否阻断正式合入 `main`**：**否**。

#### <a name="p2-5"></a>P2-5：`docs/research/literature_202611/README.md:1` 导航链接指错目标

1. **具体问题**：清理新加头注中的 `[docs/research/README.md](../../../README.md)` 使用了三层上跳，实际指向仓库根 `README.md` 而非 `docs/research/README.md`（应为 `../README.md`）。（因目标文件存在，自动化死链检查无法发现此“活链错指”缺陷。）
2. **清理前证据**：`main@5e0092f` 无此冻结头注。
3. **清理后证据**：`6ed4e3ef:docs/research/literature_202611/README.md:1`。
4. **对应提交 SHA 及文件路径**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；`docs/research/literature_202611/README.md:1`。
5. **可能造成的影响**：读者从 2026-11 调研目录点击新旧编号对照导航时跳回根 README，无法直达 `docs/research/README.md`。
6. **建议修复方案**：将 `../../../README.md` 改为 `../README.md`。
7. **是否阻断正式合入 `main`**：**否**。

#### <a name="p2-6"></a>P2-6：文献库元信息计数轻微漂移及表格渲染断裂

1. **具体问题**：① `docs/PROJECT_CONTEXT.md:101` 写“22 张卡”，而 `docs/STATUS.md:26` 与实际文件数为 **24 张**（B02 2 张 + B03 22 张）；② `docs/literature/README.md:42` 仍写旧数“19 条正式/候选英文字段索引”，与同文 L33“正式索引 25 条”冲突，且 L13 多余空行导致 L14 表格断行；③ `docs/literature/VALIDATION.md:58-60` 仍保留 B02 旧召回 `19/21` 描述，与实际已全部通过的 `RECALL_TEST_SET.csv`（21/21）不同步。
2. **清理前证据**：`gemini@4fa9a01` 中 `README.md:42` 与 `VALIDATION.md:58-60` 已有历史滞后；`PROJECT_CONTEXT.md:101` 为本轮清理新写引入。
3. **清理后证据**：`docs/PROJECT_CONTEXT.md:101`、`docs/literature/README.md:13-14,33,42`、`docs/literature/VALIDATION.md:58-60`、`docs/literature/RECALL_TEST_SET.csv`（21/21 `Y`）。
4. **对应提交 SHA 及文件路径**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；上述 4 文件。
5. **可能造成的影响**：轻微口径混淆，不涉及文献正文或证据等级损坏。
6. **建议修复方案**：将 `PROJECT_CONTEXT.md:101` 改为“24 份卡片文件（B02 2 + B03 22）”；同步修正 `docs/literature/README.md` L13 空行与 L42 计数，并在 `VALIDATION.md` 注明 19/21 为 B02 时点、B03 已达 21/21。
7. **是否阻断正式合入 `main`**：**否**。

#### <a name="p2-7"></a>P2-7：多数据集相机布局模块 `camera_layout.py` 等仍仅留标签态，且缺代码三层目录定位说明

1. **具体问题**：`r01` 的 `pointcloud_lab/camera_layout.py`（纯标准库、零冲突，支撑 nuScenes/SemanticKITTI/SemanticSTF 多数据集相机布局）以及 `anchorup.py`、`opr_nuscenes.py`、`scene_metrics.py` 均仅在归档标签中（连 DeepSeek 自己的 `codex-r03.md` §5.2 都建议优先迁入 `main`）；同时仓库内 `pointcloud_lab/`、`experiments/`、`full_training/experiments/` 三套代码目录并存，但 `docs/PROJECT_CONTEXT.md` 与 `docs/EXPERIMENTS.md` 缺少一张清晰的“三树职责与真实/原型边界”说明。
2. **清理前证据**：`bb47f39:pointcloud_lab/camera_layout.py`、`a08b953:pointcloud_lab/anchorup.py`、`b98446e:pointcloud_lab/{opr_nuscenes,scene_metrics}.py`、`docs/archive/audits/20261216/reports/codex-r03.md:179-181`。
3. **清理后证据**：`6ed4e3ef` 仅在 `docs/archive/R03_REDESIGN_SOURCE_INDEX.md` 登记为标签态，工作树中不存在上述模块。
4. **对应提交 SHA 及文件路径**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；`docs/archive/R03_REDESIGN_SOURCE_INDEX.md`、`docs/EXPERIMENTS.md`。
5. **可能造成的影响**：不造成资产丢失（前提是推标签），但后续若开展多数据集相机适配或补跑 OPR/场景配对分析时需额外从标签提取；且三层目录边界不明容易让新 AI 误改 `experiments/` 原型目录。
6. **建议修复方案**：在 `docs/PROJECT_CONTEXT.md` 或 `docs/EXPERIMENTS.md` 增加一段“三套代码目录定位表”（`pointcloud_lab/`=历史共享层、`experiments/`=12-10/11 重构与合成原型层、`full_training/`=12-14/15 完整训练实现层）；待重新制定科研方案后按需从归档标签回迁 `camera_layout.py` 等模块。
7. **是否阻断正式合入 `main`**：**否**。

---

### P3 级问题（普通优化建议，不阻断合入）

- **<a name="p3-1"></a>P3-1（文档小笔误与统计滞后）**：`docs/PROJECT_CONTEXT.md:39-40` 连续两条编号均为 `10.`；`docs/archive/DECISION_LOG.md:19` 链接显示文本误写为 `[../../../AGENTS.md](../../../../../AGENTS.md)`；`docs/archive/REVIEW_GUIDE.md:47` 仍写前两提交的旧统计（1,683 文件 / 682 records vs `6ed4e3ef` 实际 1,688 文件 / 680 records）。不阻断，顺手修正即可。
- **<a name="p3-2"></a>P3-2（Windows `MAX_PATH` 260 字符可移植性提示）**：`records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-CALIBRATION-COVARIANCE__seed_20261101_p_offset_cov_{constant,geometry}_only_front.json` 相对路径达 170 字符，在 Windows 深目录克隆时会触发 260 字符上限。历史回执严禁改名，建议在 `README.md` 与 `AGENTS.md` 注明 Windows 克隆使用 `git clone -c core.longpaths=true`。
- **<a name="p3-3"></a>P3-3（Python 3.9 类型注解兼容遗留）**：`pointcloud_lab/sensor_profile.py:14` 与 `pointcloud_lab/autonomous.py:24` 使用 PEP 604 `X | None` 语法且无 `from __future__ import annotations`，导致在 Python 3.9（如本地 `dl` 环境）导入报 `TypeError`（经 diff 核实为 `main@5e0092f` 既有历史遗留，非本次清理引入）。建议补一行 `from __future__ import annotations` 或在 `README.md` 注明要求 Python ≥ 3.10。
- **<a name="p3-4"></a>P3-4（改进未来复检自查方法）**：本轮清理报告在判定 r03/redesign 资产完整性时过度依赖“文件路径存在”和“Git 祖先关系”，导致未能自查出 6 份被旧 `main` 覆盖的文档、4 份 `docs/research/` 事实回退及 `SERVER_BATCH.md` 断链。建议后续重要整合自查增加“同名覆盖文件行数/关键节 diff”与“待删分支全仓现行文档 grep”。

---

## 8. 尚无法核实的内容与证据缺口

严格遵守证据诚实原则，以下内容本轮独立复检**无法访问或无法实测**，明确列入未核实范围，不声称已验证：

1. **本机仓库外备份目录（`D:\大论文\pointcloud-backup-20261216\`）**：无法访问 `D:` 盘该目录中的 1.1 GB 镜像、3 个 `.bundle`、`.git` tar 包、脏工作区补丁/zip 及根目录原始分析文档；本报告仅核对了入库清单 `docs/archive/audits/20261216/backup-verification.md` 与 `backup-manifest/` 的 SHA 逻辑一致性，未独立重做 bundle/tar 恢复测试。
2. **服务器实时状态与 2026-12-15 之后的新产出**：未访问服务器 `/home/jovyan/zzx/`；无法核实 GPU 占用、磁盘空间、D0/F0 是否已正式启动或跑至第几轮、R01–R08/A01 是否有未同步的新产出，以及 12-15 单卡探针的原始 `probe.json`。
3. **历史服务器遗留证据缺口（仓库文档已披露但仍未补齐）**：
   - 12 月批次服务器工作区 `lab_git=c0cdabe` 的**未提交改动 diff**（影响 103 项 12 月回执的逐行级绝对复现）；
   - `c17e194` 在 GitHub 无此对象，74 项冻结视觉风险仍未核销；
   - 服务器 `184 → 129` 完整队列清单与 28 份缺失的 12 月逐场景混淆矩阵；
   - PTv3 50 轮完整逐轮训练日志、`DITR 作者权重复评 82.48` 的确切 TTA 次数记录；
   - 历史模型权重文件（`.pth`）与原始数据集完整性。
4. **其他电脑上的本地未同步修改**：无法获知除远端 20 个分支及已入库材料外，其他机器上是否存在尚未提交或未推送的代码、笔记或回执。
5. **真实 GPU / CUDA 训练评测与未运行的 `pytest` 用例**：本机所有环境均未安装 `pytest`，因此 5 个显式 `import pytest` 文件与 33 个未单独运行的纯 `def test_*` 文件（合计 38/84 个测试文件）未在完整 `pytest + Py≥3.10 + torch + PIL` 环境中运行；已执行的 `unittest` 套件因缺包/Py3.9 注解问题也存在环境错误（详见 §4.3 完整统计表）；且本轮禁止启动服务器真实 CUDA/H800 训练与大数据集前向。

---

## 9. 分阶段可执行修复建议

建议按以下三阶段精准修复（全部修改目标明确、改动量可控，不需推倒重来）：

### 阶段 A：合入 `main` 前必须修复（对应全部 6 项 P1 阻断项）

1. **补齐实跑追溯索引（P1-1 文档侧）**：在 `docs/archive/R03_REDESIGN_SOURCE_INDEX.md`（或新表）按 `run_id` / 实验组补齐 `source_git`（`5154324` / `a08b953` / `9c08646`）、归档标签名、关键源码文件及 `git show <tag>:<path>` 查验命令，并从 `docs/EXPERIMENTS.md` 顶部链接；更新 `DECISION_LOG.md:26` 将“先推归档标签”定为删分支硬门禁。
2. **补档 `r03`/`impl`/`mech` 遗漏文档与配置（P1-2）**：
   - 将 `impl@9c08646` 的 `PTV3_OFFICIAL_PARITY_AUDIT.md`（352 行）、`PROPOSAL_RUNBOOK.md`（1,354 行）、`PHASE4_MAINTENANCE_RUNBOOK.md`（260 行）、`CODE_IMPLEMENTATION_ROADMAP.md`（245 行）、`NEXT_PHASE_EXECUTION_PLAN.md`（327 行）、`CODE_COVERAGE_AUDIT.md`（181 行）完整补入 `docs/archive/r03/`（并同步更新 `docs/PTV3_OFFICIAL_PARITY_AUDIT.md` 或 `README.md:23` 链接，避免现行入口展示过期“无回执”旧稿）；
   - 将 `docs/archive/r03/{HANDOFF,CONTINUOUS_CAMPAIGN_RUNBOOK,RESOURCE_PREPARATION_20261206,EXPERIMENT_MASTER,EXPERIMENT_MATRIX}.md` 升级至 `impl@9c08646`（并在 runbook 保留 `mech@0c2fc36` 增量）；
   - 另存 `mech@0c2fc36:configs/training/research_redesign_202612.json` 为 `configs/training/research_redesign_202612_mechanisms.json`；更正 `REVIEW_GUIDE.md:44` 措辞。
3. **恢复 `docs/research/` 4 文件已核实科研勘误（P1-3）**：从 `r03@b98446e` 合入 P209 VINO（已开源 + DINOv2-g）与 DITR `dec3`（`0.4m` + `segment_csr max`）修正到 `01c_extended_cards_2025_2026_p201_plus.md`、`14_deep_research_five_themes_20261202.md`、`18_four_track_innovation_and_empirical_synthesis.md`、`19_unimodal_vision_and_pointcloud_research.md`。
4. **修复服务器入口待删分支硬编码（P1-4）**：将 `full_training/docs/SERVER_BATCH.md:3,9,11,13` 的 `origin/codex20261213` 改为可配置分支（默认 `main`），更正清理报告 §16 自查声明。
5. **消除方案双主权、清理过时执行稿并标注标签态配置（P1-5）**：
   - 将 `full_training/docs/EXPERIMENT_PROPOSALS.md` 的 12-15 `#review-1215` 修订合并进根 `docs/EXPERIMENT_PROPOSALS.md`，子目录副本改为指针或更名去重；
   - 将 `docs/EXEC_20261214.md` 归档至 `docs/archive/`；在 `experiments/{point/teacher_relation,fusion/frozen_student_correction}/README.md` 标明以 `full_training/` 为准；
   - 为 `configs/training/` 新增 `README.md`，明确列出 17 份历史标签态配置及对应检出标签。
6. **公开仓库隐私脱敏（P1-6）**：脱敏 `BRANCH_ARCHIVE_INDEX.md:70`、`docs/archive/audits/20261210/点云项目现状核查与优化建议_20261210.md:50,56`、`docs/archive/audits/20261216/reports/{recovery.md,recovery-assets.csv}` 中的 Windows 个人路径，以及入库 JSON/审计文本中的个人邮箱明文，复跑 `git grep` 确认清零。

### 阶段 B：强烈建议合入前顺手修复（P2-1 ~ P2-7 与 P3-1 ~ P3-2）

- 修复 `docs/PROJECT_CONTEXT.md` 8 处旧本地审计路径、L264 目录错指、L101“22→24 张卡”与 L39-40 重复编号；
- 更新 `docs/STATUS.md` §10 下一阶段首要科研任务（重新深挖历史实验并重写科研方案）、L71“18 个非 main 旧分支”，并修正 `BRANCH_ARCHIVE_INDEX.md:120`；
- 修正 `docs/EXPERIMENTS.md`（L50/L208–211）、`reproduction/ptv3/README.md`、`docs/REPRODUCTION.md`（补链 R01–R08/A01）、`full_training/docs/STATUS.md`（A01 状态与旧基点）及 `docs/research/literature_202611/README.md:1` 错链；
- 修正 `docs/literature/README.md`（L13 空行与 L42 计数）与 `VALIDATION.md` 召回说明；
- 增补代码三树职责说明与 Windows `git clone -c core.longpaths=true` 提示。

### 阶段 C：正式合入与远端清理执行硬门禁（须用户逐项批准后执行）

1. **硬门禁 1**：必须**先推送全部 19 个 `archive/pre-cleanup-20261216/*` 标签至 GitHub**，并执行 `git ls-remote --tags origin` 逐条与 `branches_pre_cleanup.tsv` 比对 SHA 完全一致（特别确认 `a08b953cd283` 与 `9c08646c5c71` 已被远端标签钉住）。
2. **硬门禁 2**：复检修复提交后，经用户明确同意再更新 `main`、推送 `baseline/post-cleanup-20261216`、关闭 PR #1–#3（注明归档标签替代映射）、删除 18 个非 `main` 历史分支及 `cleanup-review-20261216`、初始化四工作分支并启用保护。

---

## 10. 总体审查结论与对后续科研的影响判断

### 10.1 总体审查结论

**结论档位：`修复明确问题后可以整合`**

### 10.2 核心判断依据

- **值得肯定的扎实基础**：DeepSeek 本轮清理未重写 `main` 历史、未越权修改远端 19 分支与 PR #1–#3；`gemini` v2.2 文献知识库（114/121 逐字节无损、24 卡完整保留证据等级与负面证据、校验与单测全过）、7 个 `survey/*` 调研分支、574 份原始服务器回执与去重统计、12-04 恢复 5 文件、`full_training/` 整合代码与采集器自检、以及 5 文档长期 AI 上下文架构均已建立起远优于清理前的可靠底座（注：本地 `tests/` 套件受环境缺 `pytest`/`PIL` 及 Py 3.9 兼容限制，存在环境错误且 38 个 pytest 风格文件未完整运行，不表述为全部测试通过，详见 §4.3）。
- **当前暂不宜直接合入的原因**：本轮独立复检核实出 **6 项 P1 级阻断问题**（159 项已完成实跑回执提交不在 `main` 祖先且远端 0 tag；`r03`/`impl`/`mech` 多份核心文档与配置被旧版覆盖或遗漏；`docs/research/` 出现 VINO 与 `dec3` 两处科研事实回退；现行 `SERVER_BATCH.md` 仍硬编码待删分支 `origin/codex20261213`；方案总纲与子目录存在 12-15 修订分叉、残留 6 轮过时执行稿与 17 个未标注不可运行配置；公开仓库新文档泄露个人 Windows 路径）及 **7 项 P2 级上下文/一致性缺陷**。这些问题均证据确凿、修复路径清晰且不涉及架构返工。
- **对下一阶段“历史实验深挖与科研方案重写”的影响**：若不修复上述 P1 问题即进入下一阶段，新接手 AI 将面临实跑源码脱锚风险、读到过时的 PTv3/PROPOSAL 文档、受到 VINO/`dec3` 错误事实及双版本方案误导；**在完成第 9 节阶段 A（及建议的阶段 B）定向修复、并严格执行阶段 C 先推归档标签的硬门禁后，整理后的仓库将具备作为硕士论文长期科研、历史实验深度复盘、方案重写与多 AI 协作统一基线的充分条件**。

> **权限声明**：本独立复检全程在独立只读副本完成，未修改 `cleanup-review-20261216`、`main`、PR #1–#4、原有 19 个分支、现有本地工作区或任何 GitHub 配置，未访问服务器。本复检结论供用户决策与 DeepSeek 定向修复使用，**不代表用户已授权正式合入 `main`**。
