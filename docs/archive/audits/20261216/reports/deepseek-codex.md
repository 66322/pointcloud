# deepseek / codex20261213 分支与本地未推送提交分析

- **分析人**：`deepseek-codex`（teammate，task-2）
- **完成时间**：2026-12-16（Asia/Shanghai）
- **范围**：远端 `deepseek/refactor@a4a3a11`、`deepseek/full-training@e0406ca`、`codex20261213@d0b0c09`；本地 `D:\大论文\pointcloud` 分支 `deepseek/refactor@839b0ec` 上 3 个未推送提交 `7283ca2`、`42036cd`、`839b0ec`；为兼容性对照只读检查了 `main@5e0092f`、`codex/claude-research-continuation-r03@b98446e`、`codex/redesign-202612-implementation@9c08646`、`refs` 快照与镜像 `pointcloud-backup-20261216/mirror/pointcloud.git`。
- **只读声明**：未改任何仓库/worktree；本地 3 个提交用 `git archive` 解到 `cleanup-staging/scratch/deepseek-codex/` 后跑轻量 pytest；无远端写、无训练/GPU。
- **配套清单**：`cleanup-staging/reports/deepseek-codex-assets.csv`（逐资产行）。

---

## 一、结论先行

1. **`codex20261213@d0b0c09` 是三者中内容最全、最适合作为新 main 集成基线的分支**：它 = `main` 父提交 `360e7ec` + `deepseek/refactor` 全部 69 个提交 + 8 个与 `full-training` 共享的提交 + 13 个独有提交；相对 main 只落后 1 个提交 `5e0092f`（补传回执），并含 refactor 的完整新架构（`experiments/`、`full_training/`、`reproduction/`、`docs/{STATUS,EXPERIMENTS,REPRODUCTION,RESEARCH_PLAN,EXPERIMENT_PROPOSALS,FOUR_BRANCH_RESEARCH,EXECUTION_LAYER,ACCEPTANCE}.md`、`docs/archive/`、`records/analyses/` 42 文件、81 个测试）。
2. **`deepseek/full-training` 的 7 个独有提交在 git 祖先关系上不在 `codex20261213` 中，但其内容已在 `codex20261213` 中并被后续 13 个提交更新/取代**。证据：`git diff --name-status --diff-filter=D e0406ca d0b0c09` 为空；`full-training` 独有的 5 个实验目录（`full_training/experiments/{alignment/learned_matching,fusion/scale_division,image/rgb_depth_aux,image/rgb_feature_variants,image/rgb_quality_consistency}`）在两个分支 tip 上**逐字节相同**；`e0406ca` 的根目录 `docs/` 与 `codex20261213` 的完全一致；差异仅 44 个文件且全部是 codex 侧更新（R01/R02 日志时间戳前缀解析、R08 正则与 `Train result` 解析、A01 `evaluate.py` 与 README 精简、`large_image_inference` 的 `np.logical_or.at`、DITR 本地 ViT 权重/续训修复、`SERVER_BATCH.md`/`scripts/launch_batch.py` 等）。因此 **full-training 只需保留为归档/历史引用，不需要再 merge 内容**（若需保留提交史，可在 archive 索引中注明 7 个 SHA 及其被 `49ec79e` 整合、被后续提交修订）。
3. **8 个共享提交**（`a7d758c`、`7eac43f`、`55339d4`、`1abece8`、`871b7fd`、`ec055cd`、`f134259`、`9dfcff9`）是 12-13/12-14/12-15 的研究记录与方案主体：12-13 回执/四分支研究稿/复盘、288 项评测与作者曲线、12-14 完整训练方案（`EXPERIMENT_PROPOSALS` 422 行）、12-15 `full_training/` 首批 24 个方案与 DITR 探针（含 `teacher_relation` 完整实现）。它们是相对 main/r03 的**新增研究资产**，已在 codex 基线内。
4. **13 个 codex 独有提交**进一步提供：本地 ViT 权重 DITR 探针与续训修复（`699587d`、`b35b7f1`）、四方向 2026 基线计划与作者结果/诊断（`4d4ccb7`、`b97b8b5`、`BASELINE_*.md`）、训练阶段/服务器路径盘点与对账（`76c131c`、`7bc67ac`、`3cd09c5`）、把 full-training 内容整合进 codex（`49ec79e`，96 files / +27962 行）、两卡批量调度/A01 评测/预检/跳过重试/后台备资（`a6491b0`、`96efc94`、`65fa7d3`、`2449f40`）、单遍 DITR 基线队列（`d0b0c09`）。
5. **本地 3 个未推送提交是有独立价值的新增能力，且可无冲突移植**：`git log a4a3a11..d0b0c09 -- <它们触及的路径>` 为空，codex 也缺少 `docs/EXEC_20261214.md`、`experiments/point/teacher_relation/`、`experiments/fusion/frozen_student_correction/`、`pointcloud_lab/official_ptv3*.py`。建议按原顺序 cherry-pick 到新 main（基线上先于 r03/redesign 合并执行，避免 `official_ptv3.py` add/add 冲突）。
   - `42036cd` 的 G1 文件 `pointcloud_lab/official_ptv3.py` blob 与 r03 的 `27da990a…` **完全相同**（`_identity.py` 同理）；说明它是从 9c08646/r03 系正确迁回，不是新写实现。
   - 我跑了 4 个测试文件共 **15 项全部通过**：`test_teacher_relation_pairs.py`(4) + `test_frozen_student_heads.py`(3) 共 7 passed（62.7 s）；`test_evaluate_image_resize.py` + `test_experiment_entry_args.py` 共 8 passed（6.0 s）。均为纯 CPU/合成数据，无训练/GPU。
6. **本地 `839b0ec` 的两个纯函数模块是"原型/规则锁定件"，概念上已被 `9dfcff9` 的完整实现覆盖，但文件/测试并不重复、且 API 不兼容，建议保留**：`full_training/experiments/image/teacher_relation/` 自带 16 文件完整实现（`pairs.py` 209 行，`block_depth_bins`/`block_permutation`/`build`），`full_training/experiments/fusion/frozen_student_correction/heads.py` 为生产版（6849 B，`neighbor_mean` 在 `frozen.py`，`head_parameters(head)` 需传参）；本地 `pairs.py` 197 行/`heads.py` 4332 B 是独立自检版，15 项回归锁住 §3.2/§4 规则。保留为 `experiments/point/teacher_relation/` 与 `experiments/fusion/frozen_student_correction/` 的轻量校验入口，并在 README 互链说明与 `full_training/` 实现的关系（不要合并到 `full_training/` 同名路径，否则 API 冲突）。
7. **与 r03/redesign 的兼容性风险集中在 `pointcloud_lab/`、`tests/`、`docs/`、`scripts/`、`configs/`，不是目录结构冲突**：r03/redesign 没有 `experiments/`、`full_training/`、`reproduction/`；`codex20261213` 的 92 个 `pointcloud_lab` 文件与 r03(113)/redesign(116) 相比：**39 个共有文件被双方改过**、r03 侧多 23 个模块（`anchorup`、`continuous_campaign`、`core_pool`、`review_handoff`、`unified_runner` 等研究代码及 `official_ptv3*`、`select_tokens.py`）、codex 侧多 2 个模块（`method_facts.py`、`primitives.py`，refactor 重构新增）；若干共有模块 r03 行数更多（如 `phase4_campaign.py`、`unified_runner.py`、`proposal_model.py`、`review_handoff.py`）。**不能整树 `--ours`/`--theirs` 覆盖**。`experiments/` 代码实际 import 的 `pointcloud_lab` 模块（`common`、`proposal_data`、`sensor_profile`、`metrics`、`model_init`、`eval_conditions`、`phase4_data`、`tracked_motion`、`semanticstf`、`point_backbones`、`inference_profile`、`view_coverage`、`train`、`raw_cache`、`proposal_model`、`phase4_methods`）都不在"r03 独有 23 模块"中，可在 3-way 合并后通过导入冒烟与测试验证。
8. **main 只差 `5e0092f`（12-11 回执上传）**；`records/` 上 codex 是 main 的严格超集（main→codex：130 A / 1 M / 0 D）。但 codex 缺 r03/redesign 的 5–6 个记录文件（`claude_review_20261205.md`、`core_research_catalog_20261206.csv`、`phase4_l2_24h_20261204.md`、`review_metrics_20261206.json`、`recovery_20261206.reported.json`，redesign 另有 `phase4_research_20261209.md`），合并 r03/redesign 时须保留为并集。
9. **依赖/配置有可修的小缺口**：`experiments/`+`full_training/` 实际 import `torch`(340)、`numpy`(102)、`timm`(12)、`scipy`(12)、`cv2`(8)、`PIL`(7)、`yaml`(5)；`requirements-diagnostics.txt` 只声明 `numpy/Pillow/opencv-python-headless/PyYAML`，缺 `torch/timm/scipy/pytest`（服务器环境已有 torch 系，但文档应注明）；codex 的 requirements 注释引用了 `scripts/check_manifest.py` 与 `EXPERIMENTS.yaml`，二者在 codex 树中**不存在**（仅存在于 redesign worktree 未跟踪文件），属文档-文件不一致，应在整合时修正注释或迁入文件。r03/requirements 比 codex 少 `opencv-python-headless` 与 `PyYAML` 两行，合并时取 codex 版本。
10. **推荐集成路线**：以 `codex20261213` 为新 main 基线 → 合入 `main@5e0092f` → cherry-pick 本地 3 提交 → 3-way 合并 r03/redesign（保留双方资产并解决 39 个模块 conflict）→ 文档收口（`EXPERIMENT_PROPOSALS` 以 full_training 12-15 版为准、旧 12-14 版入 archive；`STATUS`/`REPRODUCTION` 建立索引；修正 full_training STATUS 中"代码清单以 e0406ca 为准"的过时表述）→ 目录扁平化（把 `full_training/experiments/*` 并入 `experiments/*`、`full_training/reproduction/*` 并入 `reproduction/`）作为**独立、可回滚的后续提交**，先保留 `full_training/` 原路径避免大面积断链。若 r03/redesign 合并风险超预期，保底方案是 codex 基线 + 本地 3 提交 + r03/redesign 独特资产的"加法式"迁入（不覆盖 codex 共有模块），r03/redesign 以 archive 标签保留。

---

## 二、分支与提交结构（可追溯证据）

| 分支 | SHA | ahead/behind main | 独有提交数 | 关键事实 |
|---|---|---:|---:|---|
| `deepseek/refactor` | `a4a3a11` | +69 / −1 | 0（全部被 codex 包含） | 父提交 `360e7ec`；60 个 round2/round3 重构；新架构起点 |
| `deepseek/full-training` | `e0406ca` | +84 / −1 | 7 | `refactor` + 8 共享 + 7 独有；与 codex 的 merge-base = `9dfcff9` |
| `codex20261213` | `d0b0c09` | +90 / −1 | 13 | `refactor` + 8 共享 + 13 独有；仅缺 main 的 `5e0092f` |
| `main` | `5e0092f` | — | — | codex 相对它仅 behind 1（`5e0092f`，回执上传） |
| `r03` | `b98446e` | +50 / −4 | 0 | 无 `experiments/`、`full_training/`、`reproduction/`；`pointcloud_lab` 113 文件 |
| `redesign-impl` | `9c08646` | +64 / −1 | 3 | r03 链 + redesign；`pointcloud_lab` 116 文件；无 `experiments/` 等 |

**full-training 的 7 个独有提交（branch_graph 精确 SHA）**：

1. `83115ba627` feat(fusion): §6.1 粗细分层四组（`full_training/experiments/fusion/scale_division/`，7 文件 +2914）
2. `f91344e971` feat(image): 模糊/一致性三组（`rgb_quality_consistency/` + `_rgb_base/train.py` 修复）
3. `acc2030126` feat(image): §4.4 深度辅助三组（`rgb_depth_aux/`）
4. `ea3067fb7c` feat(image): §4.1/§4.2 多层等容量+语义细节+块内 RGB（`rgb_feature_variants/`）
5. `8c443552bd` feat(alignment): §5.2 学习式匹配两解法（`learned_matching/`，12 文件 +3593）
6. `a7a58129cb` docs(STATUS): 第二批完成（`full_training/docs/STATUS.md`）
7. `e0406ca9b5` feat(reproduction): 基线复现队列 R01–R08/A01 + 条件项登记 + 队列总表（57 文件 +14551）

**它们与 codex20261213 的关系**：不是祖先（`git log d0b0c09..e0406ca` 列出全部 7 个；反向列出 13 个 codex 独有）。但 `49ec79e "Integrate complete DeepSeek experiment implementations"`（12-15 20:05，晚于 e0406ca 19:05）把上述 5 个实验目录与 entire `full_training/reproduction`、`NEW_BASELINE_QUEUE.md` 等加入 codex；随后 codex 的 `a6491b0`/`96efc94`/`65fa7d3`/`2449f40`/`d0b0c09` 继续修改。验证结果：`git diff e0406ca d0b0c09` 44 文件（无 D），5 个实验目录 diff 为空；`full_training/reproduction` 的差异是 codex 修复了 R01/R02 `collect.py` 的 `[timestamp INFO]` 前缀剥离、R08 的 epoch/precise/`Train result` 解析，新增 A01 `evaluate.py` 与 `large_image_inference` 索引修复。**结论：内容以 codex 为准；full-training 7 提交仅作历史 SHA 归档。**

**8 个共享提交（full-training 与 codex 共有，均在 `9dfcff9` 及之前）**：

| SHA | 日期 | 内容 |
|---|---|---|
| `a7d758c` | 12-13 | 四分支研究稿 `FOUR_BRANCH_RESEARCH.md`、`RESEARCH_PLAN.md`、`EXPERIMENTS/STATUS`、12-13 分析表 |
| `7eac43f` | 12-13 | `scripts/collect_server_receipts.py` 轨迹/逐类/场景采集 |
| `55339d4` | 12-13 | 上传 `records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/`（progress/blocked/jobs） |
| `1abece8` | 12-13 | 对账 `all_job_receipts.csv`、`redesign_20261213_{comparisons,epochs,evaluations}.csv`、场景区间图 |
| `871b7fd` | 12-14 | `EXPERIMENT_PROPOSALS.md` 12-14 版（422 行）；`.work/review-codex20261213` 即在此提交 |
| `ec055cd` | 12-14 | 288 项评测 `evaluation_evidence_20261214.csv`、作者曲线 `author_training_curves_20261214.csv`、`author_nuscenes_learning_20261214.png` |
| `f134259` | 12-14 | 四支独立完整训练方案（`EXPERIMENT_PROPOSALS` 重写 505 行变更、AGENTS/README） |
| `9dfcff9` | 12-15 | 新建 `full_training/`：24 个实验方案（含 `teacher_relation` 完整实现）、`_ditr_base`、DITR 探针；`full_training/docs/{EXPERIMENT_PROPOSALS,STATUS}` |

**13 个 codex 独有提交**：`699587d4f7`（DITR 仅用本地 ViT 权重、D0/F0 独立运行）、`b35b7f12fc`（H800 单卡探针记录 + 续训修复）、`4d4ccb7144`（四方向 2026 基线计划 `BASELINE_REPRODUCTIONS_2026.md`）、`b97b8b5466`（作者结果/诊断 `BASELINE_PAPER_EVIDENCE_2026.md`）、`76c131c1dd`（训练阶段盘点 + 服务器输出路径统一，`run_ditr_d0.sh`）、`7bc67acc0c`（与 deepseek 训练分支对账）、`3cd09c52f2`（假设→服务器就绪映射 `EXPERIMENT_EXECUTION_GUIDE.md`）、`49ec79e206`（整合 full-training 全部实现，96 文件）、`a6491b0676`（批量调度 `launch_batch.py` + A01 评测）、`96efc94c59`（预检与回执输出收紧）、`65fa7d35ef`（缺数据/权重跳过与重试）、`2449f40753`（后台备资 `prepare_batch_assets.py` + frozen student 依赖修复）、`d0b0c092b6`（单遍 DITR 基线队列）。

---

## 三、架构对比（refactor / full-training / codex / r03 / redesign / main）

快照文件计数（解压快照 `cleanup-staging/refs/*`）：

| 分支 | 总文件 | experiments | full_training | reproduction | docs | records | configs | scripts | tests | pointcloud_lab |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| main `5e0092f` | 830 | 0 | 0 | 0 | 87 | 546 | 43 | 15 | 43 | 91 |
| refactor `a4a3a11` | 1029 | 146 | 0 | 2（仅 README） | 96 | 549 | 43 | 15 | 81 | 92 |
| full-training `e0406ca` | 1425 | 146 | 268 | 2 | 97 | 676 | 43 | 15 | 81 | 92 |
| codex20261213 `d0b0c09` | 1432 | 146 | 275 | 2 | 97 | 676 | 43 | 15 | 81 | 92 |
| r03 `b98446e` | — | 0 | 0 | 0 | 82 | 317 | 57 | 22 | 62 | 113 |
| redesign-impl `9c08646` | — | 0 | 0 | 0 | 96 | 499 | 60 | 23 | 66 | 116 |

**各自定位**

- **`deepseek/refactor`**：把旧 `pointcloud_lab` 单体/多入口重构为**可独立入口的实验目录**：
  - `experiments/`：24 个方案目录（`experiments/{point,image,fusion,alignment,decoder,propagation,robustness,training,architecture,analysis,appearance_consistency_under_blur,invalid_visual_feature_isolation,residual_head_gradient_isolation,visual_vote_aggregation}/…`，每目录含 README/configs/model/train/evaluate/smoke），共享 `_runtime.py`。
  - `docs/archive/`：把旧 `EXPERIMENT_MASTER/MATRIX`、`CAMPAIGN_RUNBOOK`、`CODE_COVERAGE_AUDIT` 等 11 个文件归档；新建 `STATUS.md`(51 行，12-14)、`EXPERIMENTS.md`(290 行，574 回执/535 去重任务/95 训练/288 评测)、`REPRODUCTION.md`(58 行)、`RESEARCH_PLAN.md`(758 行)、`RESEARCH_CHARTER.md`、`ACCEPTANCE.md`（18 守卫文件/72 断言）、`EXECUTION_LAYER.md`（阶段五执行层取证；明确 `select_tokens.py` 已删且零引用，`review_handoff` 等属 codex 分支）、`PTV3_OFFICIAL_PARITY_AUDIT.md`、多种 RUNBOOK。
  - `pointcloud_lab/`：删 `select_tokens.py`，新增 `method_facts.py`、`primitives.py`（共享原语层，`test_primitives_layer.py` 验证 re-export 同一对象），`evaluate.py` 等 7 文件被改。
  - `tests/`：43→81（+38 个一致性/入口测试）。
  - `records/`：仅 +3 文件（549 vs 546），新增分析多在共享提交。
- **`deepseek/full-training`**：在 refactor 上增加
  - `full_training/`（268 文件）：`README.md`、`docs/{EXPERIMENT_PROPOSALS(471 行,12-15 审阅修订),STATUS(105→178 行),NEW_BASELINE_QUEUE}`、`experiments/` 24 个方案（5 类：`point/`10、`image/`6、`fusion/`5、`alignment/`2、`datasets/`1；其中 3 共享底座 `_ptv3_base/_rgb_base/_ditr_base`、3 纯评测 `geometry_calibration/large_image_inference/cross_dataset_transfer`）、`reproduction/`（9 包 `R01_litept…R08_vino` + `A01_anyup`，`_shared/` 4 文件，`conditional/` 2 文件）、`scripts/`（`launch_batch.py` 458 行、`prepare_batch_assets.py` 294 行、`run_ditr_d0.sh`）。
  - `docs/FOUR_BRANCH_RESEARCH.md`（12-13 讨论稿，553 行；codex20261213 也含，refactor 无）。
  - 独特实验：`scale_division`（§6.1 粗细分工）、`rgb_quality_consistency`、`rgb_depth_aux`、`rgb_feature_variants`、`learned_matching`；独特队列：R01–R08/A01 的 protocol/prepare/collect/provenance + 条件登记 `conditional/STATUS.json` + 队列总表。
  - 复现口径（`full_training/docs/STATUS.md` 12-15）：四支 47 训练位置 + 2 个待 T3 权重位置；复现 15 默认/21 展开训练阶段；代码口径合计 68 训练位置；四支 24 方案 = 3 共享底座 + 18 训练入口 + 3 纯评测。
- **`codex20261213`**：= refactor + full-training 内容 + codex 独有：
  - 新增 `full_training/docs/{BASELINE_PAPER_EVIDENCE_2026,BASELINE_REPRODUCTIONS_2026,EXPERIMENT_EXECUTION_GUIDE,SERVER_BATCH}.md`；`full_training/scripts/{launch_batch.py,prepare_batch_assets.py}`；A01 `evaluate.py`；`full_training/reproduction` 采集/启动修复。
  - `full_training/README.md` 重写（服务器目录约定 `/home/jovyan/zzx/pointcloud/{runs,external}`、两卡启动、DITR 本地 ViT 权重说明）。
  - `full_training/docs/STATUS.md` 更新到 178 行（12-15 当前状态：D0/F0 H800 单卡实测 3 更新/2 帧验证、峰值显存 27.72–27.92 GiB、CE 2.7394/2.7462；"代码清单以 deepseek/full-training@e0406ca 为准"为**过时表述**，整合时需改为指向 codex 当前树/两 SHA 说明）。
  - 新增 13 独有提交中的 `full_training/scripts/*`、`SERVER_BATCH`、A01 评测，以及 R01/R02/R04/R08 采集修复与 `large_image_inference` 修复（见 §二）。
- **r03 / redesign**（与 codex 不同 lineage）：仍以 `docs/EXPERIMENT_MASTER.md`、`EXPERIMENT_MATRIX.md`、`CAMPAIGN_RUNBOOK.md`、`CONTINUOUS_CAMPAIGN_RUNBOOK.md`、`EXPERIMENT_IMPLEMENTATION_STANDARD.md`、`SERVER_WORKSPACE_RUNBOOK.md` 为主；没有 `experiments/`、`full_training/`、`reproduction/`；研究代码集中在 `pointcloud_lab/`（r03 独有 23 模块）与 `configs/training/`（r03 独有 14 个）、`scripts/`（r03 独有 7 个）、`tests/`（r03 独有 19 个测试）、`records/`（317/499）。其 `docs/EXPERIMENT_MASTER/MATRIX` 与 codex 的 `EXPERIMENTS.md` 是**同一批历史实验的两种总表**，不是简单重复：需在整合时对照数值口径（见 task-3/task-5，本报告不重复审计）。

**主表/旧文档的重复与归档**：codex 已把 main 的 11 个旧文档移入 `docs/archive/`；r03 仍在 `docs/` 根保留并更新了其中若干部（`CAMPAIGN_RUNBOOK`、`EXPERIMENT_MASTER/MATRIX`、`TRAINING_RUNBOOK` 等）。合并时建议：以 codex 新文档为主，r03 的旧文档（若含 main/codex 没有的增量）入 `docs/archive/r03_legacy/` 或 `docs/research/`，并建立 `docs/RESEARCH_PLAN.md`/`EXPERIMENTS.md` 的映射说明，**不要在 `docs/` 根并存两套同义总表**。

---

## 四、资产清单与去向（摘要；逐行见 CSV）

CSV 字段：`asset_id, asset_type, source_branch, source_path, source_commit, description, unique_or_duplicate, evidence_status, proposed_destination, proposed_action, notes`。

### 4.1 代码/实验资产

| 资产 | 来源 | 独特性 | 去向 | 动作 |
|---|---|---|---|---|
| `experiments/` 24 方案（含 P1 `point/local_structure_residual`、F0 `invalid_visual_feature_isolation`、B 系列/decoder/propagation 等） | refactor→codex | 相对 main/r03 独有 | 新 main `experiments/` | 原路径保留；README 标注 12-11 代实验；与 full_training 同名/近名模块互链 |
| `full_training/experiments/` 24 方案（`_ptv3_base`、`_rgb_base`、`_ditr_base`、`point/*`、`image/*`、`fusion/*`、`alignment/*`、`datasets/*`） | `9dfcff9`(共享) + 5 个 full-training 独有提交（`49ec79e` 整合） | 相对 main/r03 独有；5 个模块与 full-training 逐字节相同 | 新 main `full_training/experiments/`（后续可平迁 `experiments/`） | 原路径保留；路径内 `paths.py`/README/记录引用不改，待独立提交重写链接 |
| `full_training/experiments/image/teacher_relation/` 16 文件完整实现（`pairs.py` 209 行、`model.py`、`train.py`、`teacher.py` 等） | `9dfcff9`（full-training 已有） | 独有；是本地 839b0ec 纯函数原型的完整落地 | 新 main 原路径 | 保留；与本地 `experiments/point/teacher_relation/` 互链 |
| `full_training/experiments/fusion/frozen_student_correction/` 13 文件（生产版 `heads.py` 6849 B 等） | `9dfcff9`；`2449f40` 修 frozen 依赖 | 独有；生产版 | 新 main 原路径 | 保留；与本地 `experiments/fusion/frozen_student_correction/` 互链 |
| `full_training/reproduction/{R01..R08,A01,_shared,conditional}` + `NEW_BASELINE_QUEUE.md` | `e0406ca` 新增 + `49ec79e` 整合 + codex 后续修复 | 独有（r03/main 无） | 新 main `full_training/reproduction/`（后续建议 `reproduction/baselines/`） | **以 codex 版为准**（含 R01/R02/R08 修复、A01 evaluate）；full-training `e0406ca` 仅归档 |
| `full_training/scripts/{launch_batch.py,prepare_batch_assets.py,run_ditr_d0.sh}` | `9dfcff9`/`a6491b0`/`2449f40`/`76c131c`/`b35b7f1`/`d0b0c09` | 独有 | 新 main `full_training/scripts/`（后续 `scripts/`） | 保留；`prepare_batch_assets.py` 有 `--project/--paths/--semanticstf` 资源约定 |
| `pointcloud_lab/method_facts.py`、`primitives.py` | refactor | 独有（r03/main 无） | 新 main `pointcloud_lab/` | 保留；与 r03 合并时不可删 |
| `experiments/_runtime.py`、`experiments/README.md` | refactor | 独有 | 新 main 原路径 | 保留 |
| `tests/` 81 个（38 个仅 codex 有：`test_*_experiment_entry.py`、`test_*_consistency.py`、`test_execution_layer_method_facts.py`、`test_primitives_layer.py` 等） | refactor + 共享/独有 | 独有/部分共有 | 新 main `tests/` | 保留并集；6 个双方都改的测试（`test_autonomous/test_phase4_execution/test_phase5_dispatch/test_proposal/test_pure_point_execution/test_upstream_optimizer`）3-way 合并 |

### 4.2 文档资产

| 资产 | 来源/版本 | 独特性/重复 | 去向 | 动作 |
|---|---|---|---|---|
| `docs/EXPERIMENT_PROPOSALS.md` **12-15 版 471 行**（`full_training/docs/`） | `9dfcff9`/`f134259` 等 | 最新；与 12-14 版 432 行为不同版本 | 新 main `docs/EXPERIMENT_PROPOSALS.md`（canonical） | 以 12-15 版为准；旧 12-14 版（codex 根 `docs/`）入 `docs/archive/EXPERIMENT_PROPOSALS_20261214.md` |
| `docs/EXPERIMENT_PROPOSALS.md` 12-14 版 432 行 | `871b7fd`（root） | 被 12-15 版取代；本地 `EXEC_20261214.md` 引用其行号 | `docs/archive/` | 归档，保留供 `EXEC_20261214.md` 追溯（`EXEC` 已注明 git 引用） |
| `docs/STATUS.md` 51 行（12-14） | codex 根 | 与 `full_training/docs/STATUS.md` 178 行（12-15）互补 | 新 main `docs/STATUS.md` | 顶层写项目当前状态，full_training 状态保留在 `full_training/docs/STATUS.md` 或并入 `docs/STATUS.md#current-runs`；修正 "代码清单以 e0406ca 为准" |
| `docs/EXPERIMENTS.md` 290 行 | 共享 + refactor | 相对 main/r03 新体系；与 r03 `EXPERIMENT_MASTER/MATRIX` 重叠 | 新 main `docs/EXPERIMENTS.md` | 保留；建立与旧总表映射；不删除旧表 |
| `docs/REPRODUCTION.md` 58 行 | refactor + 共享 | 新体系；需补 R01–R08/A01 索引 | 新 main `docs/REPRODUCTION.md` | 保留并加 `NEW_BASELINE_QUEUE` 入口 |
| `docs/RESEARCH_PLAN.md` 758 行 | 共享 | 独有复盘（95 训练/288 评测/四分支证据） | 新 main `docs/RESEARCH_PLAN.md` | 保留 |
| `docs/FOUR_BRANCH_RESEARCH.md` 553 行 | `a7d758c`/`f134259` | 独有（refactor 无，main/r03 无） | 新 main `docs/` | 保留 |
| `docs/EXECUTION_LAYER.md`、`docs/ACCEPTANCE.md`、`docs/RESEARCH_CHARTER.md` | refactor | 独有 | 新 main `docs/` | 保留（审计/验收证据） |
| `full_training/docs/STATUS.md`、`SERVER_BATCH.md`、`EXPERIMENT_EXECUTION_GUIDE.md`、`NEW_BASELINE_QUEUE.md`、`BASELINE_REPRODUCTIONS_2026.md`、`BASELINE_PAPER_EVIDENCE_2026.md` | `9dfcff9`+codex 独有 | 独有 | 新 main `full_training/docs/`（或后续 `docs/full_training/`） | 保留；旧 full-training `NEW_BASELINE_QUEUE` 已被 codex 加 2 行指向 `SERVER_BATCH` |
| `docs/archive/` 11 文件 | refactor | main 旧文档的归档副本（相较于 main 的 `docs/` 根） | 新 main `docs/archive/` | 保留；r03 的旧 runbook 若需保留另置 `docs/archive/r03_legacy/` |
| r03 独有 docs（`CONTINUOUS_CAMPAIGN_RUNBOOK`、`EXPERIMENT_IMPLEMENTATION_STANDARD`、`RESOURCE_PREPARATION_20261206`、`SERVER_WORKSPACE_RUNBOOK`、`docs/research/{20261205_methods_r04,20261206_antigravity_mapping,claude_continuation_20261204}.md`） | r03 | 相对 codex 独有 | `docs/research/` 或 `docs/archive/r03_legacy/` | 合并 r03 时保留，避免并入根文档体系造成双总表 |

### 4.3 记录/分析资产

| 资产 | 来源 | 说明/独特性 | 去向 | 动作 |
|---|---|---|---|---|
| `records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/{progress.json,blocked.json,jobs/*}` | 共享 `55339d4` | 12-13 服务器补件（129 项/30 训练/73 评测/23 阻塞）；相对 main/r03 新增 | `records/` 原路径 | 保留；`STATUS`/`EXPERIMENTS` 已有引用 |
| `records/analyses/all_job_receipts.csv`、`redesign_20261213_{comparisons,epochs,evaluations}.csv`、`redesign_20261213_scene_intervals.png`、`camera_coverage_effects_20261213.csv`、`branch_class_effects_20261213.csv`、`four_branch_evidence_20261212.csv`、`paired_condition_effects_20261212.csv`、`redesign_20261212_reported.csv`、`redesign_20261213_reported.csv`、`reuse_20261211.csv` | 共享 `a7d758c`/`1abece8` | 12-13 复盘分析 | `records/analyses/` | 保留（task-3 审计数值） |
| `records/analyses/evaluation_evidence_20261214.csv`(289 行)、`author_training_curves_20261214.csv`(153 行)、`author_nuscenes_learning_20261214.png` | 共享 `ec055cd` | 288 项评测与作者 150 轮曲线分离 | `records/analyses/` | 保留 |
| `records/analyses/` 42 文件（codex） | codex | main→codex +130 文件/0 删除，codex 是 main 严格超集 | `records/analyses/` | 保留 |
| r03/redesign 独有 5–6 记录（`claude_review_20261205.md`、`core_research_catalog_20261206.csv`、`phase4_l2_24h_20261204.md`、`continuous_r01_window/review_metrics_20261206.json`、`phase4_full_20261130_r01/receipts/recovery_20261206.reported.json`、redesign 另 `phase4_research_20261209.md`） | r03/redesign | codex 无 | `records/` 原路径 | 合并 r03/redesign 时**保留**，不能因取 codex 版而丢 |

### 4.4 配置/脚本

- `configs/` 43 个：refactor/full-training/codex 相同；r03/redesign 另有 14 个训练配置（`phase4_research_priority_20261206.json`、`r03_*`、`r04_*`、`research_*`）→ 合并 r03/redesign 时并集保留。
- `scripts/`：codex 15 个（含 `collect_server_receipts.py` 共享改动）；r03/redesign 独有 7/8 个（`prepare_research_increment.py`、`prepare_vino.py`、`vino_online.py`、`vino_first_update.py`、`resume_continuous_review.sh`、`check_research_upsamplers.py`、`scripts/__init__.py`）→ 并集保留。
- `requirements-diagnostics.txt`：codex 比 r03 多 `opencv-python-headless>=4.5`、`PyYAML>=6`（及注释）；合并取 codex 版，并补 `torch/timm/scipy/pytest` 说明或另建 `requirements-experiments.txt`。

---

## 五、本地 3 个未推送提交（`D:\大论文\pointcloud`，仅本地 `deepseek/refactor@839b0ec`）

```
a4a3a11 (origin/deepseek/refactor)
  └─ 7283ca2d75c011e1b7fb746c4e9fedacafc5a37e  2026-12-14 11:20  docs: 12-14 首批三项具体执行 + 四个前置缺口
       └─ 42036cd3b2d9299b2d0366132908033781f8630a  2026-12-14 11:36  feat(eval): 大图入口 + official PTv3 + P1 --plan-epochs
            └─ 839b0ec7483fc70e695a5ab7eb80246ce78f36ba  2026-12-14 11:40  feat(round3): 教师点对/关系损失 + 冻结学生修正头纯函数件
```

| 提交 | 改动（`--stat`） | 内容与评价 |
|---|---|---|
| `7283ca2` | `docs/EXEC_20261214.md` +235 | 针对 `codex20261213@871b7fd` 的 12-14 版方案与 `RESEARCH_PLAN §23` 写"怎么做"：G1–G4 四缺口、组 1 教师 T0–T3（T/O-P-V 头、大图×偏航、Pointcept_T 两文件、配对自检、配置/命令/验收/55.4 卡时预算）、组 2 冻结学生修正头 O/P/V（9296 参数、零初始化恒等、PCA、6 轮/批量 6、命令）、组 3 大图评测（真实大图 vs 插值大图）；明确"只写怎么做，不含授权"，服务器路径 `/home/jovyan/zzx/pointcloud`、GPU 0/1。是**执行方案文档**，与 codex `docs/EXPERIMENT_PROPOSALS.md` 12-14 版配套；12-15 版方案已重排，引用需注明历史版本。 |
| `42036cd` | 7 文件 +509/−5：`pointcloud_lab/evaluate.py`(+63)、`official_ptv3.py`(+237)、`official_ptv3_identity.py`(+98)、`experiments/point/local_structure_residual/train.py`(+2)、`tests/test_evaluate_image_resize.py`(+67)、`tests/test_experiment_entry_args.py`(+32)、`EXEC` 更新 | **G1** 迁回 official PTv3 运行器（blob 与 r03 `b98446e` 相同：`27da990a…`；codex/refactor/main 均无此文件）；**G2** 评测侧 `--image-resize/--image-upsample {none,bicubic}` + `BicubicUpsample`（同比缩放 `image_coord`，等价上游 albumentations Resize）；**G3** P1 `--plan-epochs`（与 F0 对齐）。**新 main 必需**：否则 codex 的 `experiments/` 中 T 组无官方 PTv3 入口、大图两行无评测入口、P1 模板训练会 `AttributeError`。 |
| `839b0ec` | 7 文件 +505：`experiments/point/teacher_relation/{README.md,pairs.py}`(197 行)、`experiments/fusion/frozen_student_correction/{README.md,heads.py}`(98 行)、`tests/test_teacher_relation_pairs.py`(4 项)、`tests/test_frozen_student_heads.py`(3 项)、`EXEC` +3 | 纯 numpy/torch 纯函数件：`pairs.py` = 前视投影/3×3 深度缓冲/`0.30+0.01z` 剔除/14px 块/5 m 深度档/块循环置换/2 m 内 ≤8 块点对/温度 0.1 权重 0.1 关系损失/合成自检；`heads.py` = `CorrectionHead` 128→64→16 GELU 末层零初始化（恰好 9296 参数）/`neighbor_mean` 同帧 1 m ≤8 近邻/`pca_basis|project` 1024→64/`apply_correction z+m×δ`。**README 明确"未落地"**：N2 `GridSample` 不透传点号（需 Pointcept_T 自定义采样 transform）、N1 学生权重格式（Pointcept state_dict vs DITR 适配）；故本地只交纯函数+测试，不写跑不起来的 train。 |

**验证（本地、只读）**：在 `scratch/deepseek-codex/test839b0ec/` 与 `test42036cd/` 解包后运行：
- `pytest -q tests/test_teacher_relation_pairs.py tests/test_frozen_student_heads.py` → **7 passed in 62.68s**
- `pytest -q tests/test_evaluate_image_resize.py tests/test_experiment_entry_args.py` → **8 passed in 6.04s**

**与远端的关系**：
- 三者不在任何远端分支（`a4a3a11..839b0ec` 3 个 commit；origin 的 refactor 停在 a4a3a11）；不在 full-training/codex20261213。`git log a4a3a11..d0b0c09 -- <3 提交触及的路径>` 为空 → **在 codex 基线上 cherry-pick 干净**（除 `official_ptv3.py` 若 r03 已先并入则可能 add/add 同内容；故建议**先 cherry-pick，再合 r03**）。
- `839b0ec` 的 `pairs.py`/`heads.py` 与 `full_training/` 生产实现**不重复也不兼容**：`full_training/experiments/image/teacher_relation/pairs.py` 209 行（`block_depth_bins`/`block_permutation`/`build`）、`full_training/experiments/fusion/frozen_student_correction/heads.py` 6849 B（`neighbor_mean` 在 `frozen.py`、`head_parameters(head)` 带参）；本地测试依赖本地 API（`head_parameters()` 无参、`heads.neighbor_mean`），不能直接改指生产文件。**保留本地文件+测试作为规则回归件**，README 互链即可。
- 注意 `D:\大论文\pointcloud` 的 unreachable 提交 `e61912a` 与 `7283ca2` 同标题不同树（BRIEFING §本地工作区，task-6 负责）；本报告只确认 `7283ca2` 是本地分支可达版本。

---

## 六、兼容性与风险

### 6.1 codex20261213 vs r03 / redesign（高风险，需 3-way 合并）

| 维面 | 事实（`git diff b98446e d0b0c09`，r03→codex 方向） | 风险/处置 |
|---|---|---|
| `pointcloud_lab/` | 39 个共有文件被改（r03→codex 共 −5787/+638 行；`phase4_campaign.py`、`unified_runner.py`、`proposal_model.py`、`proposal_metrics.py`、`review_handoff.py`、`proposal_observation.py`、`region_correspondence.py`、`research_window.py`、`resource_audit.py`、`resource_discovery.py`、`scene_metrics.py`、`vino_fusion.py`、`visual_risk_registry.py`、`workspace_audit.py` 等在 codex 中要么缺失要么为旧版；codex 另增 `method_facts.py`、`primitives.py`） | **不能整树覆盖**。用 `git merge`（merge-base `ab9f30e`）3-way 合并；对 14 个 r03 独有模块与 `select_tokens.py` 保留；对 `evaluate.py`/`common.py`/`metrics.py`/`proposal_data.py`/`phase4_data.py`/`train.py` 等逐文件核对双方改动（r03 有研究增量、codex 有重构/清理）。合并后跑导入冒烟 + 现有测试；重点核对 `experiments/` import 的 16 个模块 |
| `tests/` | 38 A（codex 独有入口/一致性测试）、19 D（r03 独有 `test_r02_*`/`test_r03_*`/`test_research_*` 等）、6 M（`test_autonomous`、`test_phase4_execution`、`test_phase5_dispatch`、`test_proposal`、`test_pure_point_execution`、`test_upstream_optimizer`） | 并集保留；6 个冲突测试需逐项合并；预期新 main 测试 ~100 |
| `docs/` | 24 A（codex 新体系 + `docs/archive/*` + `docs/research/redesign_202612/*`）、9 D（r03 旧 runbook 等）、12 M + 8 renames | 以 codex 新体系为主；r03 独有增量入 `docs/research/` 或 `docs/archive/r03_legacy/`；不要双总表并存；`docs/research/redesign_202612/*` 在 codex/main 已有，r03 无（r03 基于旧 main），保留 codex 版 |
| `configs/` | r03 独有 14 个训练配置；codex 无独有 | 并集保留 |
| `scripts/` | r03 独有 7 个；codex 无独有；4 个共有被改 | 并集保留；共有 4 个 3-way 合并 |
| `records/` | codex +364 / −5 / 4 M（r03 独有 5 文件见 §4.3） | 并集；勿丢 r03/redesign 独有 5–6 文件 |
| `pointcloud_lab/official_ptv3*.py` | r03 有（`27da990…`/`02537c4…`）；codex 无；本地 `42036cd` 提供同一 blob | 先 cherry-pick 本地提交可避免合并缺口；若 r03 先合并，直接采用 r03 文件并跳过 `42036cd` 的 add（内容相同）；**不要两份并存** |
| redesign 独有 | `redesign-impl` 比 r03 多 3 个提交（`5cf2abf`/`035505e`/`9c08646`）、`pointcloud_lab` 116 文件、docs 96、records 499、scripts 23；`redesign-mech` 另有 4 独有提交（`269f855` 等）；worktree `pointcloud-redesign-202612` 有未跟踪 `AGENTS.new.md`/`EXPERIMENTS.yaml`/`scripts/check_manifest.py`/`scripts/run_all.py` | 由 task-1/task-6 定夺；本报告建议把 redesign 的 `scripts/run_all.py`/`check_manifest.py`/`EXPERIMENTS.yaml` 作为可选迁入项，正好补齐 codex requirements 注释里的缺失文件；`redesign-impl` 与 `redesign-mech` 是兄弟分支，需合并两者独有 |

### 6.2 与 main

- codex 距 main 仅 1 提交 `5e0092f`（`Upload December experiment receipts 20261211`；codex 的 records 已是 main 超集：130 A/1 M/0 D，故该提交的实质内容可能已大部分在 codex；合并可能只剩 `all_job_receipts.csv` 一处或冲突）。
- `select_tokens.py`：main/r03 有、codex 无（refactor 于 2026-12-10 删除；`docs/EXECUTION_LAYER.md` 记录"24 行、全库零引用"）；合并后保持删除即可，但需在文档/审计说明中保留理由。
- `codex` 的 `method_facts.py`/`primitives.py` 为 refactor 新增；main 无；合并后保留。

### 6.3 分支内/资产级风险

1. **full_training vs 顶层 `experiments/` 概念重叠**：`experiments/invalid_visual_feature_isolation`（F0 旧）vs `full_training/experiments/fusion/invalid_visual_isolation`（新）；`experiments/point/local_structure_residual`（P1）vs `full_training/.../point_independent_correction`/`frozen_student_correction`；`experiments/appearance_consistency_under_blur` vs `full_training/.../rgb_quality_consistency`；`experiments/alignment/projection_correspondence` vs `full_training/.../learned_matching`；`experiments/image/feature_upsampling` vs `full_training/.../rgb_feature_variants`/`rgb_depth_aux`；`experiments/fusion/fusion_regularization`/`regional_visual_fusion` vs `full_training/.../_ditr_base`/`invalid_visual_isolation`。**不要合并/覆盖**；在 `experiments/README.md`/`docs/EXPERIMENTS.md` 标注两代实现与实验 ID，避免把旧代码当新方案入口。
2. **`full_training/docs/STATUS.md` 的过时表述**："代码清单以 `deepseek/full-training@e0406ca` 为准"与"DeepSeek 的 e0406ca 从共同祖先 9dfcff9 之后独立开发，服务器验证和后续代码汇合需保留这两项修复"：代码已在 `49ec79e` 整合并更新，应改为"当前代码清单以 `codex20261213@d0b0c09`（或新 main）为准；`e0406ca` 为输入来源之一，DITR 修复见 `699587d`/`b35b7f1`"。
3. **`requirements-diagnostics.txt` 注释引用的 `scripts/check_manifest.py`/`EXPERIMENTS.yaml` 不在 codex 树**；要么从 redesign 未跟踪文件迁入，要么改注释。另缺 `torch/timm/scipy/pytest` 声明（服务器环境已有 torch；本地测试需 pytest）。
4. **路径断链风险**：`full_training/README.md`/docs/各包 README/records 大量相对链接 `full_training/...`；若把 `full_training/experiments/*` 迁到 `experiments/*`、`full_training/reproduction/*` 迁到 `reproduction/*`，需同步改 README、`paths.py`、`run.sh`、`docs/*.md` 链接以及记录路径；建议独立提交 + 链接检查 + `smoke.py`/纯函数测试，且保留旧路径重定向 README 一个版本。**首轮整合不要做扁平化**。
5. **`/home/jovyan/zzx/...` 路径**：`EXEC_20261214.md`、`full_training/docs/SERVER_BATCH.md`、各 README 含服务器路径（已有级别，无密钥/密码）；符合 BRIEFING 的"引用路径仅保留 `/home/jovyan/zzx/...` 级别"。仍建议合入 main 前做一次凭据/密钥/主机名扫描（本报告未逐文件穷举，标注待核实）。
6. **未运行重测**：未跑 81 个测试全集（部分需 torch/timm/scipy/albumentations 等重型依赖/数据），仅将本地 4 个测试文件 15 项在 scratch 跑通；`smoke.py`、`launch_batch.py plan`、`collect` 自检未跑，标"待核实"。
7. **`9dfcff9` 中 `full_training/` 与 `deepseek/full-training` 共享的历史**：full-training 7 个提交的 commit 日期均为 2026-12-15 19:05（同一时间戳，疑为整理后重放），合并/归档时不要误判为独立开发时间线；内容对应关系以本报告 §二 为准。

---

## 七、推荐集成策略（可直接执行）

**原则**：`codex20261213` 为基线；full-training 只归档；本地 3 提交 cherry-pick；r03/redesign 3-way 合并并集；目录扁平化后置。

### Phase 1 — 新 main 骨架（低冲突，建议先做）

1. 以 `d0b0c09` 为新 main 起点（或 `git switch -c new-main d0b0c09`）；打 archive 标签保留所有旧 SHA（已有 `archive/pre-cleanup-20261216/*`）。
2. 合入 `main@5e0092f`：`git merge 5e0092f`（预期仅 `records/analyses/all_job_receipts.csv` 或少量回执冲突；如有，取并集/重算）。验证 `git diff --name-status 5e0092f -- records` 无 D。
3. 依次 cherry-pick 本地 3 提交：`git cherry-pick 7283ca2 42036cd 839b0ec`。
   - 预期全部干净（codex 未触碰这些路径）；若先合 r03，`42036cd` 的 `official_ptv3.py`/`_identity.py` 与 r03 同 blob，可跳过这两文件的 add 或直接接受。
   - 跑 `pytest -q tests/test_teacher_relation_pairs.py tests/test_frozen_student_heads.py tests/test_evaluate_image_resize.py tests/test_experiment_entry_args.py`（15 项，已在本机 scratch 验证通过）；再加 `python -m experiments.point.teacher_relation.pairs` / `...frozen_student_correction.heads` 自检（可选）。
4. 打中间快照标签（如 `snapshot/new-main-deepseek-codex-20261216`），此时新 main = codex 全部资产 + 本地 3 提交 + main 回执；已可独立交付。
5. 文档小修：`full_training/docs/STATUS.md` 过时两处（§6.3-2）；`requirements-diagnostics.txt` 注释；`docs/REPRODUCTION.md` 增加 `full_training/reproduction` 入口。此步由 docs/context 负责人统一处理，避免多人改同文件。

### Phase 2 — 合入 r03 / redesign（与 task-1 结论对齐后执行）

6. 先合 r03：`git merge --no-commit b98446e`（或按 r03 的 50 提交序列，但 3-way 结果等价）。预期冲突：
   - `pointcloud_lab/` 39 个共有文件：逐文件 3-way，**保留双方改动**；不要 `-X ours/theirs`；`official_ptv3*` 已由本地提交引入则取同 blob；`select_tokens.py` 保持删除（或按 r03 需要恢复？当前无引用，建议删并注记）。
   - `tests/` 6 个共有修改测试：合并。
   - `docs/` 12 M + renames：codex 新文档为准；r03 独有 9 个文档入 `docs/archive/r03_legacy/` 或 `docs/research/`；`docs/research/redesign_202612/*` 保留。
   - `configs/` 14 个、`scripts/` 7 个、`records/` 5 个、`tests/` 19 个：直接取 r03 新增。
   - 验证：`git diff --name-status` 中不得出现 r03 独有 23 模块、19 测试、14 配置、7 脚本、5 记录的删除；恢复 codex 2 模块/38 测试/`experiments/`/`full_training/`。
7. 再合 redesign（`9c08646` 与 `0c2fc36` 两兄弟；由 task-1 确定先后/并集）：重点纳入 `scripts/run_all.py`、`scripts/check_manifest.py`、`EXPERIMENTS.yaml`、`AGENTS.new.md`（若确认）与 redesign 独有的 `pointcloud_lab` 文件、records；`redesign` 的 `phase4_*`/`proposal_model` 等以 r03/redesign 中较新者为准并保留 codex 重构改动（如 `method_facts`/`primitives` 引用）。
8. 合并后验证清单（轻量）：`python -c "import pointcloud_lab.<experiments 依赖的 16 模块>"`；`pytest -q tests/test_primitives_layer.py tests/test_execution_layer_method_facts.py tests/test_*_experiment_entry.py`（若依赖齐）；`scripts/run_all.py --help`/`check_manifest.py`（若迁入）；`experiments/` 与 `full_training/` 各自 `smoke.py` 抽 2–3 个（如 `geometry_calibration/smoke.py`、`learned_matching/smoke.py`、`frozen_student_correction/smoke.py`）——全部标"待执行"。

### Phase 3 — 文档与目录收口（可独立提交，低代码风险）

9. 文档 canonical：`docs/EXPERIMENT_PROPOSALS.md` ← 12-15 版（`full_training/docs/`），旧 12-14 版入 `docs/archive/EXPERIMENT_PROPOSALS_20261214.md`；`docs/STATUS.md` 合并当前状态（顶层 + `full_training/docs/STATUS.md#current-runs`）；`docs/REPRODUCTION.md` 加 R01–R08/A01 索引；`docs/EXPERIMENTS.md` 加与 `EXPERIMENT_MASTER/MATRIX`（r03/归档）映射；`docs/archive/BRANCH_ARCHIVE_INDEX.md` 记录 `deepseek/refactor@a4a3a11`、`full-training@e0406ca`、`codex20261213@d0b0c09`、本地 3 SHA 的归档/来源关系。
10. 可选扁平化（Phase 4）：`full_training/experiments/*` → `experiments/*`（无目录名冲突，需改 `paths.py`/README/记录链接与 `full_training/README` 中的 `cd full_training` 说明）；`full_training/reproduction/*` → `reproduction/{ptv3,ditr,baselines/R01..R08,A01,_shared,conditional}`；`full_training/docs/*` → `docs/full_training/`；`full_training/scripts/*` → `scripts/`。**保留旧路径重定向 README**，跑链接检查与 smoke 后再切；不建议与 Phase 2 合并冲突解决同批做。

### 资产去向总表（简版）

| 资产 | 去向 |
|---|---|
| codex 整树（含 experiments/、full_training/、reproduction/、docs 新体系、records/、tests/、configs/、scripts/、pointcloud_lab/） | 新 main 基线（原路径） |
| 本地 3 提交（EXEC_20261214、official_ptv3*、eval 大图入口、P1 `--plan-epochs`、teacher_relation 纯函数、frozen heads 纯函数 + 4 测试） | 新 main 原路径（cherry-pick） |
| main@5e0092f 回执 | 新 main `records/`（merge） |
| r03/redesign 独有 `pointcloud_lab` 23+ 模块、19 测试、14 配置、7 脚本、5–6 记录、docs/research 3 篇、旧 runbook 增量 | 新 main 并集（3-way / 归档） |
| full-training 7 提交（`83115ba…e0406ca`） | archive 标签 + 文档索引；内容以 codex 现行版为准 |
| 8 共享提交 + 13 codex 独有提交 | 新 main 历史（已在基线）；archive 标签保留 SHA |

---

## 八、未核实/待办

- 未跑 codex 全量 81 测试、`full_training` 各 `smoke.py`、`launch_batch.py plan`、`collect_server_receipts.py` 实际采集；依赖（torch/timm/scipy/albumentations/数据/权重）不满足，需服务器或有环境者验证。
- r03/redesign 的 39 个共有 `pointcloud_lab` 文件"哪边更新/是否互相包含"未逐文件审计（task-1 在做）；本报告只给行数方向与合并原则。
- `5e0092f` 与 codex 的精确合并冲突未实际试跑（仅逻辑判断）。
- 未检查代码/文档中的敏感信息（仅按 BRIEFING 抽看）；合入 main 前建议机器扫描。
- `redesign-impl` vs `redesign-mech` 兄弟分支并集与 `AGENTS.new.md`/`EXPERIMENTS.yaml` 是否迁入由 task-1/6/5 决定。
- unreachable 提交 `e61912a` vs `7283ca2` 的差异由 task-6 核对；本报告确认 `7283ca2` 为本地分支可达版。
