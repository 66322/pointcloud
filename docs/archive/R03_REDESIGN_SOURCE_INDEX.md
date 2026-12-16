> **2026-12-16 补充**：完整机制差异、运行状态和恢复入口见 [机制版本表](../audits/cleanup_20261216/MECHANISM_VERSIONS.md)；17 项历史文件的实际兼容性见 [配置说明](../../configs/training/README.md)。历史、候选及执行快照不可笼统称等价。

# r01 / r02 / r03 / redesign 分支源码索引与候选资产

> 记录时间：2026-12-16。适用标签：`archive/pre-cleanup-20261216/codex/next-stage-code-dev-r01`（`bb47f39`）、`…/codex/research-model-dev-r02`（`a08b953`）、`…/codex/claude-research-continuation-r03`（`b98446e`）、`…/codex/redesign-202612-implementation`（`9c08646`）、`…/codex/redesign-202612-mechanisms`（`0c2fc36`）。**12-11/12-13 回执记载冻结快照 `9c08646`；不能据此断言全部实际运行文件一致**：`lab_git=c0cdabe` dirty，上游亦存在 dirty 记录，差异和运行时导入路径尚待补证。逐项见 [95 项训练追溯表](../audits/cleanup_20261216/CODEX_TRAINING_TRACE_95_20261216.csv)。
>
> **处置原则**：这些分支的代码基于旧 `pointcloud_lab/` 单体架构，与整理后 main 的 `experiments/` 新架构在 39 个共享模块/测试/文档上重叠且实现不同；整支合并会引入旧协议文档、旧总表与旧执行器并破坏新入口。依据用户"历史实现可通过固定提交/历史标签/源码索引保留；不要求全部同时留在 main 工作目录"的要求，**未整支合并**；研究文档、配置、记录、分析已并入 main；独有代码/测试/脚本由归档标签保存，文件级去向如下。**未验证网络不是被丢弃**：见 §4 的候选清单与版本差异映射。

## 1. 直接并入 main 的资产（不在标签中）

| 资产 | 来源 | main 位置 |
|---|---|---|
| 12-04 Claude 恢复 5 文件（`paired_bootstrap_scene_miou`/`paired_scene_scenes`/`dump_scene_confusions`、`p_offset_metric`、`p_asym` 返回门修复等） | `recovery/claude-applied-20261204@1dd9cb9`（r03 链吸收并演进） | `pointcloud_lab/{metrics,phase4_methods,proposal_model,training_protocol}.py` + `tests/test_proposal.py`；`pytest tests/test_method_registry_consistency.py tests/test_proposal.py` → 21 passed（含新增 2 项） |
| `official_ptv3.py` / `official_ptv3_identity.py` | `42036cd`（本地未推送，blob 与 r03 相同） | `pointcloud_lab/`；`tests/test_evaluate_image_resize.py`、`tests/test_experiment_entry_args.py` |
| 研究文档 | r03/redesign | `docs/research/claude_continuation_20261204.md`、`docs/research/20261205_methods_r04.md`、`docs/research/20261206_antigravity_mapping.md`、`docs/research/redesign_202612/{README,IMPLEMENTATION,DECEMBER_TASK_IDS}` |
| 实验配置 17 个 | r03（14）+ redesign（3） | `configs/training/`：`research_model_r02`、`research_continuation_r03`、`research_methods_r04`、`research_region_fusion`、`r03_independent_gate`、`r03_metric_local`、`r03_metric_offset`、`r04_calibration_covariance`、`r04_factored_gate`、`r04_observation_state`、`r04_pixel_detail`、`r04_range_context`、`r04_token_template`、`phase4_research_priority_20261206`、`research_redesign_202612`、`research_adaptation_202612`、`research_adaptation_proposal_202612` |
| r03/redesign 独有记录与分析 | r03/redesign | `records/analyses/{claude_review_20261205.md,phase4_l2_24h_20261204.md,phase4_research_20261209.md,core_research_catalog_20261206.csv}`、`records/experiments/continuous_r01_window/{review_metrics_20261206.json,README.md}`、`records/experiments/phase4_full_20261130_r01/{receipts/recovery_20261206.reported.json,README.md}`、`records/analyses/experiment_code_coverage.csv`（r03 超集版） |
| r03 旧总表/runbook/HANDOFF | r03（12-06 版） | `docs/archive/r03/`：`EXPERIMENT_MASTER.md`、`EXPERIMENT_MATRIX.md`、`HANDOFF.md`、`CONTINUOUS_CAMPAIGN_RUNBOOK.md`、`SERVER_WORKSPACE_RUNBOOK.md`、`RESOURCE_PREPARATION_20261206.md`、`EXPERIMENT_IMPLEMENTATION_STANDARD.md`；机制版 `IMPLEMENTATION_mechanisms_20261209.md` |
| redesign worktree 未跟踪 4 文件 | 本地 `pointcloud-redesign-202612` | `docs/archive/r03/redesign_worktree_untracked/`（`AGENTS.new.md`、`EXPERIMENTS.yaml`、`scripts/{check_manifest,run_all}.py`；仅归档，未接线，`cmd` 为 TODO） |

## 2. 仅存于归档标签的 r03 独有资产（相对旧 main@5e0092f 新增 74 路径）

**提取方式**：`git --git-dir=备份/mirror/pointcloud.git show archive/pre-cleanup-20261216/codex/claude-research-continuation-r03:<path>`；或推送标签后 `git show archive/...:<path>`；或 `git archive <tag> | tar -x -C <dir>`（整树恢复后按其 `AGENTS.md`/requirements 运行；旧依赖见原分支 `requirements-diagnostics.txt`）。下表中"去向"= 整理后 main 对应位置或"仅标签"。

### 2.1 `pointcloud_lab/` 独有模块（22 个；另有 `select_tokens.py` 被 refactor 删除且零引用）

| 模块 | 作用/价值 | 状态与去向 |
|---|---|---|
| `camera_layout.py` | 多数据集相机布局（nuScenes 6 路 / SemanticKITTI `image_2` / SemanticSTF 校正左相机）、动态视角与纯点隔离基础设施（纯标准库） | r01 核心；**仅标签**（新 main 未接线；需要时按 `experiments/` 架构迁移）；`tests/test_camera_layout.py` 一并保存 |
| `anchorup.py` | 作者 AnchorUp token 恢复（NATTEN 依赖；带 `camera_layout`/`common` import） | r02；官方权重已核验、NATTEN/真数据未跑；**仅标签**（候选） |
| `neighbors.py` | 诊断性 PointOps 近邻后端（依赖 `point_branch.exact_neighbors`） | r02；**仅标签**（候选） |
| `official_ptv3.py`、`official_ptv3_identity.py` | 原生 Pointcept PTv3 运行器与恒等/原点校验 | **已并入 main**（本地提交 `42036cd`；与 r03 同 blob） |
| `opr_nuscenes.py`、`opr_diagnostic.py` | OPR 观测/诊断（依赖 `diagnostics_suite`、`het_coverage`、`resource_audit`、`sensor_profile`） | r03 工具；依赖多个 r03 模块；**仅标签**（候选，不建议单文件牵入） |
| `vino_fusion.py` | VINO 在线视觉残差（VINO/Volt 作者协议） | **仅标签**（候选；无运行回执；新 main 有 `experiments/fusion/vino_online_residual` 迁移原型，两者不可互称同一实现） |
| `region_correspondence.py` | 区域视觉对应（12 月实跑执行代码之一） | 12-11/12-13 回执 provenance；新 main 有 `experiments/fusion/regional_visual_fusion`；**仅标签** |
| `local_slots.py`、`subpatch.py`（mech 独有） | 语义槽解码（P1）与 SPCD 子块解码（I1） | 候选提供 `experiments/decoder/semantic_slots`、`experiments/decoder/subpatch_decoding` 原型；SPCD 与旧版视觉注入结构不同（**无服务器回执**；`0c2fc36` 仅 pinned smoke 梯度验证）；**仅标签**保存 mech 原版 |
| `continuous_campaign.py`、`research_window.py`、`resource_audit.py`、`resource_discovery.py`、`workspace_audit.py`、`core_catalog.py`、`core_pool.py`、`dispatch_priority.py`、`review_handoff.py`、`dataset_inventory.py`、`proposal_observation.py`、`scene_metrics.py`、`visual_risk_registry.py` | 连续窗口/资源审计/优先级/审查交接/数据集盘点/场景配对指标/视觉风险登记等运维与审计工具 | r03 运维资产；**仅标签**（新 main 运维入口为 `campaign.py`/`full_training/scripts` 等，二者不合并）；`p_asym_independent`/`p_offset_metric` 等已由 12-04 补丁与 experiments 覆盖 |
| `redesign.py`、`research_resources.py`、`review_chain.py`（impl 独有） | 12 月 redesign 执行入口（F0/F2/M1/D1/P1 等实跑代码）、资源链与审查链 | 12-11/12-13 回执 provenance；新 main 对应 `experiments/{invalid_visual_feature_isolation,residual_head_gradient_isolation,appearance_consistency_under_blur,visual_vote_aggregation,point/local_structure_residual}`（迁移版未服务器验证）；**仅标签** |
| `qualification.py`、`review_first_update.py`（mech 独有） | 首步资格/审查（impl `9c08646` 已删除，改为直接运行实验） | **仅标签**（历史） |

### 2.2 测试（r03 独有 19 个 + mech/impl 独有 4 个）

- r03：`test_ab_readiness.py`、`test_camera_layout.py`、`test_continuous_campaign.py`、`test_core_preparation.py`、`test_dispatch_priority.py`、`test_r02_{anchorup,freqfusion,pmm,points,propagation,suite}.py`、`test_r03_research_acceptance.py`、`test_research_{execution,execution_increment,methods_r04,window}.py`、`test_review_handoff.py`、`test_vino_online.py`、`test_workspace_resource_diagnostics.py`。
- impl/mech 独有：`test_adaptation_checkpoints.py`、`test_december_recovery.py`、`test_redesign_202612.py`、`test_research_resources_chain.py`（impl 版；mech 的 `test_december_recovery.py`/`test_redesign_202612.py` 等与 impl 有差异）。
- **去向**：仅标签（与对应旧实现一起使用；不能直接跑在新 main 上）。其中 CPU/mock 测试声称（292/312/351/363 项）未在本轮复跑；已复跑的是 12-04 补丁的 2 项（通过）。

### 2.3 脚本（r03 独有 7 个 + redesign 独有 2 个）

`scripts/{check_research_upsamplers.py,prepare_research_increment.py,prepare_vino.py,resume_continuous_review.sh,vino_first_update.py,vino_online.py,__init__.py}`；redesign `scripts/{collect_december_recovery.py,qualify_december_recovery.py}`。**仅标签**（部分依赖 r03 模块/旧连续窗口流程；新 main 不提供这些入口）。

### 2.4 文档/runbook（除已并入的 3 篇研究文档与 redesign 实现文档外）

`docs/CONTINUOUS_CAMPAIGN_RUNBOOK.md`、`SERVER_WORKSPACE_RUNBOOK.md`、`RESOURCE_PREPARATION_20261206.md`、`EXPERIMENT_IMPLEMENTATION_STANDARD.md`、旧 `HANDOFF.md`、`EXPERIMENT_MASTER.md`、`EXPERIMENT_MATRIX.md` 已归档于 `docs/archive/r03/`；其中 Batch6/seed/两轮/自动恢复/CORE 配额等条款已被 2026-12-14 后决定取代，**不得作为现行规则**（原则性内容已吸收进 `AGENTS.md` 与 `DEPTH_STANDARD.md`）。

## 3. 配置与实验状态（配置已并入 main；状态以回执/分析为准）

- 已并入 `configs/training/` 的 17 个配置是**历史实验定义**；其中多数臂在 12-11/12-13 回执中实跑（2/6/10 轮短训、seed 20261101、单卡 Batch 6），部分配置（`research_adaptation_*`、`r04_*` 未跑组、VINO/Volt、AB 队列）**无完成回执**，不得把配置存在当作已执行。
- 回执与逐项分析见 `records/server_uploads/redesign_simple_20261210_024032/`、`records/analyses/redesign_20261213_{evaluations,comparisons,epochs}.csv`、`docs/EXPERIMENTS.md`、`docs/RESEARCH_PLAN.md` §23。
- 重点审计依据：`records/analyses/claude_review_20261205.md`（双向门恢复差异、B15 数学错误、8192 键近邻近似、TTA 帧序、随机消耗归因、`c17e194` 未证等）；`docs/audits/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`（同名不同码/实现事故/玩具代理）。

## 4. 候选资产清单（未验证网络，不因未训练丢弃；不等同“已验证”）

| 候选 | 原实现（标签路径） | 候选对应位置（未必等价） | 证据状态 | 建议下一步 |
|---|---|---|---|---|
| AnchorUp token 恢复 | `r03:pointcloud_lab/anchorup.py` + `configs/training/research_model_r02.json` | `experiments/image/feature_upsampling`（AnyUp/上采样 B8 族，非 AnchorUp 本体） | 源码/权重核验；**未跑通 NATTEN/真数据**；无回执 | 若恢复该路线：按新架构独立实验目录 + 真实 NATTEN 验证 + 与双线性对照（须用户批准） |
| FreqFusion 深保护/内容感知频率 | `r03:pointcloud_lab/{phase4_hooks,image_branch}.py` 与 `tests/test_r02_freqfusion.py`（作者版未跑通，保护臂未迁入当前入口）；`configs/training/research_model_r02.json` | 部分在 `experiments/image/feature_upsampling`；`docs/audits/RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md` 建议“图像频率受控差异” | 作者版从未跑通；b3 代理对照不作为频域证据（审计 §2.1） | 按 12-16 复核的受控对照重设计（同层/同分辨率、内容自适应核 vs 固定核、深度边界阻断、`x+βR`），待用户批准 |
| PMM / 合格 C0 教师 | `r03:pointcloud_lab/autonomous.py` 等 + `configs/training/research_model_r02.json` | `experiments/residual_head_gradient_isolation`（F2 相关）等 | 无服务器回执；未训练 | 重审“合格 C0 共同初始化/零损失等容量臂”，按新协议登记 |
| VINO / Volt 在线残差 | `r03:pointcloud_lab/vino_fusion.py`、`scripts/vino_*.py`、`configs/training/research_continuation_r03.json` | `experiments/fusion/vino_online_residual`（原型；未服务器验证）；`full_training/reproduction/R08_vino`（复现队列，未实跑） | 无回执；环境 Py3.12/Torch2.8/CUDA12.6 与现环境不一致 | 先做 R08 资源/协议核对与作者权重预检，再决定是否重跑 |
| r04 未跑四组（observation_state / range_context / factored_gate / token_template） | `r03:configs/training/r04_*.json` + 对应 `pointcloud_lab/` / `experiments/` | 部分在 `experiments/`（B 系列/对齐）；未逐一迁移 | 配置存在、**无回执** | 逐项核对与已迁移实验的重复关系；不重复立项 |
| `p_asym_independent` / `p_offset_metric_local` / 协方差 / 模板臂 | `r03:pointcloud_lab/{proposal_model,training_protocol,phase4_methods}.py`（演进版） | 12-04 原版已回补（`p_offset_metric`/返回门）；演进版（标定焦距/本地尺度/协方差）仅标签；`experiments/alignment/projection_correspondence`、`experiments/fusion/` | 12-11/12-13 回执已跑部分（2 轮短训）；演进版与 12-04 版不可互称 | 若继续对应/度量采样：先明确用哪版实现，再按 12-14 完整周期规则重验 |
| 语义槽 `local_slots.py` / SPCD `subpatch.py` | `mech:pointcloud_lab/{local_slots,subpatch}.py` | `experiments/decoder/semantic_slots`、`experiments/decoder/subpatch_decoding` | **无服务器回执**；仅 smoke 梯度验证 | 按 `EXPERIMENT_PROPOSALS` 审核后进入完整训练；不要把迁移原型当已验证 |
| redesign 12 月执行（F0/F2/M1/D1/P1、区域融合、路由等） | `impl:pointcloud_lab/redesign.py`、`autonomous.py`、`proposal_model.py` 等 + `configs/training/research_redesign_202612.json` | `experiments/` 对应迁移版（F0/P1/M1/D1/F2/区域融合/VINO 等） | 旧版短训回执见 `records/`；迁移版 README 明示未服务器验证 | 新实验必须用迁移版重新验证，不直接引用旧版分数作为迁移版结果 |
| `camera_layout.py` 多库相机适配 | `r01:pointcloud_lab/camera_layout.py` + `tests/test_camera_layout.py` | 仅标签；新 main 无调用 | r01 无服务器结果；标准库模块可独立复用 | 若开展 SemanticKITTI/SemanticSTF 多库适配，从标签提取并按新 reader/实验目录重接 |
| 实验清单/批量运行思路 | `docs/archive/r03/redesign_worktree_untracked/`（`check_manifest.py`/`run_all.py`/`EXPERIMENTS.yaml`） | 未接入 | `cmd` 为 TODO；与 12-14 后规则冲突 | 不原样恢复；若需要“计划数/实际产物数”对账，按新 `full_training/scripts` 重写 |

## 5. 恢复与引用

- 单文件：`git show archive/pre-cleanup-20261216/codex/claude-research-continuation-r03:pointcloud_lab/camera_layout.py`（标签需先推送或从备份镜像读取）。
- 整树：`git archive archive/pre-cleanup-20261216/codex/redesign-202612-implementation | tar -x -C <dir>`（该快照含 r03 全部 + 12-09 修复；实际运行文件仍须核实 dirty 差异与导入路径）。
- 引用格式：`archive/pre-cleanup-20261216/<branch>@<完整SHA>:<path>`；不要写已删除的分支名作为可 `git show` 的引用（分支删除后不可解析，标签/SHA 可解析）。
- 备份位置与恢复验证：见 [BRANCH_ARCHIVE_INDEX.md](BRANCH_ARCHIVE_INDEX.md) §5；逐项资产清单见 [audits/20261216/reports/codex-r03-assets.csv](audits/20261216/reports/codex-r03-assets.csv) 与 [PR_HISTORY.md](PR_HISTORY.md)。
