# PR 历史与处置记录（PR #1 / #2 / #3）

> 记录时间：2026-12-16。数据来源：GitHub API（`pr{1,2,3}.json`、commits/files 列表，副本见 [audits/20261216/github-api/](audits/20261216/github-api/)），2026-12-16 16:40 复核；提交/文件事实经镜像 git 核对。**当前状态（2026-12-16 18:25 后）：三个 PR 仍为 open draft、未关闭、未合并；按用户决定保留开放，供其他 AI 独立复检对照；PR #4（`cleanup-review-20261216` → `main`）是清理候选的 Draft 审查 PR，不是对旧 PR 的替代合并。** 处置原则已定（三个均 close as superseded），但**关闭/删除对应分支只在独立复检完成、用户最终授权后执行**；本文件在关闭执行后补充关闭时间与理由即可，不回写历史事实。

## 1. 概览

| 项 | PR #1 | PR #2 | PR #3 |
|---|---|---|---|
| 链接 | https://github.com/66322/pointcloud/pull/1 | https://github.com/66322/pointcloud/pull/2 | https://github.com/66322/pointcloud/pull/3 |
| 标题 | 下一阶段 r01：多数据集相机适配与实验代码审查 | r02：纯 PTv3、图像特征恢复与缺图融合研究实现 | r03：恢复 Claude 遗留代码并验证融合与度量采样 |
| 状态（12-16） | open, draft, merged=false | open, draft, merged=false | open, draft, merged=false |
| created / updated (UTC) | 2026-12-03T10:26:57Z / 2026-12-03T11:21:54Z | 2026-12-03T11:29:58Z / 2026-12-04T08:01:56Z | 2026-12-04T15:57:55Z / 2026-12-06T13:51:37Z |
| head → base | `codex/next-stage-code-dev-r01` `bb47f391…` → `main` `3efd466a…` | `codex/research-model-dev-r02` `a08b953c…` → r01 `bb47f391…` | `codex/claude-research-continuation-r03` `b98446ea…` → r02 `a08b953c…` |
| mergeable（12-16 查询） | false, dirty（base 3efd466 落后 main 14） | true, clean（相对链式 base） | true, clean（相对链式 base） |
| commits / files / +/− | 5 / 22 / +714 −81 | 18 / 53 / +4154 −171 | 37 / 216 / +708576 −409 |
| comments / reviews | 0 / 0 | 0 / 0 | 0 / 0 |
| 归档标签（清理前 SHA） | `archive/pre-cleanup-20261216/codex/next-stage-code-dev-r01` | `archive/pre-cleanup-20261216/codex/research-model-dev-r02` | `archive/pre-cleanup-20261216/codex/claude-research-continuation-r03` |
| 执行 provenance 标签 | — | — | `archive/pre-cleanup-20261216/codex/redesign-202612-implementation`（`9c08646`，含 r03 全部 + 12-09 修复） |

**依赖链**：`main@3efd466` → r01（+5）→ r02（r01+18）→ r03（r02+37，其中 25 自有 + 10 main 合入 + 2 merge）→ `redesign-impl`（r03 + 17）与 `redesign-mech`（r03 + 18）为兄弟，非祖先。三个 PR 是同一链条上的逐级草稿，不能独立理解。

**评论/审查**：三份 PR JSON 的 `comments=0`、`review_comments=0`、`reviews=[]`、`issue_comments=[]`；无讨论线程可摘录。PR 正文是研究目的、实现与验证声称的主要来源。

## 2. 各 PR 内容摘要

### PR #1（r01，5 commits）

- **目的/变更**：接入 nuScenes 六路、SemanticKITTI 原生 `image_2`、SemanticSTF 校正左相机的布局元数据；对自主模型的动态视角、投影和有效性统一校验；无支持相机不参与视觉提取或反向，无图使用同权重纯点路径；更新统一实施标准、研究规划覆盖审计、PTv3/LitePT-S 核查、三条研究路线与交接。
- **验证声称**（未由本轮复跑）：相机专项 8 项；Windows CPU 全量 292（285 过/7 跳过）；SemanticSTF 真帧 CPU 核对 111,392 原始点/8,070 有效投影；纯 PTv3 2/50 轮单臂离线展开；LitePT-S 源码/配置摘要检查（CUDA ABI 待验）；`git diff --check`；相对 `3efd466` Phase 4 冻结源码/配置/队列/回执一致；复核补丁后相机 12 项 + 异构数据 12 项。
- **待验/TODO**：SemanticKITTI、SemanticSTF、自主相机路径真实 GPU 端到端；H800 CUDA/AMP 数值行为。
- **提交**：`bde7cb5025`、`619093cf7e`、`42a426d86c`、`8f95e27835`、`bb47f391d0`。
- **研究证据状态**：无服务器结果；为 r02/r03 基础设施。

### PR #2（r02，18 commits）

- **目的/变更**：纯 PTv3 接入 B34 训练期边界对比损失、B33 绝对坐标/帧内相对几何补偿各单独对照；DITR 接入冻结作者 AnchorUp 与同分辨率双线性对照，作者 FreqFusion 对照加光轴深度保护（边界回退双线性）；Plan C 接入以合格 C0 为共同初始化、冻结 DINO 全输入教师停止梯度的 PMM + 等容量零损失臂；有限视野传播接入关/固定邻域/可靠性约束三臂（nuScenes/SemanticSTF 入口，SemanticKITTI 独立原生 CLI）。
- **验证声称**：`configs/training/research_model_r02.json` 离线展开 15 训/36 评（继承两轮/Batch6/seed 20261101）；r02 专项 16 项；Windows CPU 全量 312（305 过/7 跳过）；AnchorUp 源码与发布权重核验、NATTEN 形状替身严格加载；FreqFusion 作者 CPU 回退。**真实 NATTEN、MMCV CARAFE、PMM 合格 C0、真实数据训练与多库 GPU 评测均待验。**
- **提交（18）**：`1230f442f6`、`fbeedc1694`、`92969df1ba`、`05a880d7ab`、`32b19c2790`、`27c2077136`、`354a0ac388`、`635709e733`、`79c0ebd6f9`、`3bf064788b`、`23c9374977`、`ab0dd777f2`、`ab3a4cd45f`、`d710ddb57a`、`3d6ac4d2fa`、`f8ab4c6176`、`8682e5c0d7`、`a08b953cd2`。
- **实际证据**：部分臂在 12-11/12-13 回执中实跑（EXP-R02-B3-PROJECTION、B33、C33-ANCHORUP、B34、HET-VISPROP）；但官方 AnchorUp、FreqFusion 作者版、PMM 等仍**未训练/无回执**；短训 2 轮，不能当机制验证。

### PR #3（r03，37 commits）

- **目的/变更**：恢复 Claude 遗留代码并验证融合与度量采样；`p_asym_independent` 隔离返回消息接收门；`p_offset_metric` 用变换后 fx/fy、patch size 和光轴深度，`p_offset_metric_local` 用原始 LiDAR 深度跨度调节同一物理半径；独立 r03 套件 4 训 22 评、三组合并去重 5 训 28 评；流式原点场景混淆、完整性哈希、Bootstrap、可选场景交换检验、轻量回执与 `receipt_index`；VINO 作者资源预检与分项审查记录。
- **r04 增量（12-05）**：同模板同裁剪 Token 尺度臂、固定光轴/按点投影协方差对照；等预算像素细节、视觉外观质量与 LiDAR 对应可靠性分解、量程/密度自适应邻域、三类观测状态与缺失 Token 跨层传播、逐点单层视觉注入；7 组 DITR 静态预览 19 训/87 评；VINO/Volt 接作者 Pointcept 七通道纯点与同初始化在线 RGB，3 对 6 训/12 评。真实 VINO/DINO 权重加载、H800 训评、LitePT ABI 待验。
- **验证声称**：Windows CPU 全库 351（331 过/20 跳过）、入口调整后复测 Proposal 20 项 + Phase4 执行 22 项；八个历史方法同权重有限输入逐位一致；SemanticSTF 真帧与替代特征 CPU 验证；SemanticKITTI 08 真帧投影/图像尺寸变换核对。**真实 H800、CUDA/AMP、权重复评与运行指标待回执。**
- **提交**：37 = 25 自有（`7bc97721aa` 起至 `b98446ea3e`）+ 10 main 提交 + 2 merge。`+708,576` 行含 111 个 main 继承文件（107 回执 + 4 records），不是 r03 自有新增。
- **实际证据**：r02/r03/r04 多数臂在 12-09~12-13 服务器实跑；回执原件在 `records/server_uploads/redesign_simple_20261210_024032/`（12-11 52 份、12-13 110 份），分析在 `records/analyses/redesign_20261213_*.csv`。**"已实跑"≠"机制已验证"**：94/95 训练为 2/6/10 轮短训、单 seed、无多重比较校正；`source_snapshot=9c08646`、`lab_git=c0cdabe` dirty 未附 diff。未训练/无回执：官方 AnchorUp、FreqFusion 作者版、PMM、VINO 全臂、r04 四组、AB 队列、mech 语义槽/子块、T1 适应曲线。

## 3. 与整理后 main 的对应关系（成果去哪了）

| 原 PR 内容 | 整理后 main 中的位置/状态 |
|---|---|
| r01 相机布局 `pointcloud_lab/camera_layout.py` + 调用方 + `tests/test_camera_layout.py` | **仅归档标签**（`archive/pre-cleanup-20261216/codex/next-stage-code-dev-r01`）；`camera_layout.py` 为纯标准库模块，未被新 main 代码调用；若后续需要多数据集相机适配，从标签提取并按新架构接线（见 [R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md)）。 |
| r01 实施标准/覆盖审计/研究规划 | `docs/archive/r03/EXPERIMENT_IMPLEMENTATION_STANDARD.md`、`docs/research/`、`docs/archive/audits/20261210/` 与 `docs/DEPTH_STANDARD.md`（原则吸收）。 |
| r02 各机制（B33/B34/PMM/传播/AnchorUp/FreqFusion） | 新 main 的 `experiments/` 有独立重实现/等价目录：`experiments/point/local_geometry_encoding`、`experiments/decoder/loss_objectives`、`experiments/residual_head_gradient_isolation`、`experiments/point/blind_zone_propagation`、`experiments/propagation/visible_to_blind`、`experiments/image/feature_upsampling` 等；旧实现与配置在 r03/redesign 标签；`configs/training/research_model_r02.json` 已并入 `configs/training/`。 |
| r03 `p_asym_independent` / `p_offset_metric` / 场景配对 bootstrap / 12-04 Claude 恢复实现 | **12-04 原版 5 文件已回补进 main**（`pointcloud_lab/{metrics,phase4_methods,proposal_model,training_protocol}.py` + `tests/test_proposal.py`，测试 21 passed 含新增 2 项）；`p_asym_independent`/r03 演进版（`p_offset_metric_local`、协方差、模板臂等）在 r03/redesign 标签；新 main 的对应实验在 `experiments/alignment/projection_correspondence`、`experiments/fusion/`（B9 等）。 |
| r03 区域融合 / VINO / 语义槽 / 子块解码 | 已迁移为 `experiments/fusion/regional_visual_fusion`、`experiments/fusion/vino_online_residual`、`experiments/decoder/semantic_slots`、`experiments/decoder/subpatch_decoding`（迁移版为原型/未服务器验证；旧实现与 `vino_fusion.py`、`local_slots.py`、`subpatch.py` 在 r03/redesign 标签）。 |
| r03 研究文档/配置/分析/审计 | `docs/research/claude_continuation_20261204.md`、`20261205_methods_r04.md`、`20261206_antigravity_mapping.md`；`docs/research/redesign_202612/{README,IMPLEMENTATION,DECEMBER_TASK_IDS}`；`configs/training/` 14 个 r03 配置 + 3 个 redesign 配置；`records/analyses/{claude_review_20261205.md,phase4_l2_24h_20261204.md,phase4_research_20261209.md,core_research_catalog_20261206.csv}`；`records/experiments/...` 独有文件；旧总表/runbook 在 `docs/archive/r03/`。 |
| r03/redesign 独有代码、测试、脚本 | **归档标签保存**；文件级去向见 [R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md)。 |
| PR 说明、讨论、验证/风险记录 | 本文件 + `docs/archive/audits/20261216/reports/codex-r03.md`（逐项分析、风险和映射）+ PR JSON 副本。 |

## 4. 处置方案（用户已定原则；执行待独立复检 + 最终授权）

**处置原则（用户 2026-12-16 18:25 确认）：三个 PR 均不整支合并，最终按"已被本次整合取代（superseded）"关闭；但当前不关闭任何 PR、也不删除对应分支**——先由其他 AI 通过 Draft PR #4 独立复检，确认三个旧 PR 的全部重要科研成果已妥善整合或归档，并经用户最终授权后再关闭。不得写成"已合并"。

| PR | 处置 | 关闭说明要点（写入 PR 评论/关闭说明） |
|---|---|---|
| #1 | close as superseded | 基点 `3efd466` 落后 main 14、`mergeable=dirty`；r01 内容已被 r02/r03 继承；相机布局与审计文档已按 [R03_REDESIGN_SOURCE_INDEX.md](R03_REDESIGN_SOURCE_INDEX.md) 评估/归档；完整历史见 `archive/pre-cleanup-20261216/codex/next-stage-code-dev-r01`。 |
| #2 | close as superseded | 为 r01→r03 中间 base，无独立于 r03 的提交；r03 链完整包含 r02；归档标签 `archive/pre-cleanup-20261216/codex/research-model-dev-r02`；机制实现与回执去向见上表 §3。 |
| #3 | close as superseded | r03 链与 12-09/12-12 回执记录的冻结源码快照为 `archive/pre-cleanup-20261216/codex/redesign-202612-implementation`（`9c08646`）；dirty 工作区与上游差异未归档，实际导入代码待核实；机制已由 `experiments/` 独立重实现、回执在 `records/server_uploads/redesign_simple_20261210_024032/`、分析在 `records/analyses/redesign_20261213_*.csv`；r03 独有文档/配置/分析/审计已并入 main；独有代码由 `archive/pre-cleanup-20261216/codex/claude-research-continuation-r03` 保存；后续研究按 12-14 后完整训练/四支独立规则推进。 |

**关闭后仍需保留**：`archive/pre-cleanup-20261216/codex/*`（5 个）标签、本地备份与 bundle、PR 页面与讨论（无评论，但保留正文与链接）、本文件与 `records/` 原始回执。**不得删除 `9c08646` / `b98446e` 的可达性**（`docs/EXPERIMENTS.md`、`docs/RESEARCH_PLAN.md`、审计文档引用它们作为 provenance）。

**未解决问题转入统一研究规划**（不随 PR 关闭而消失）：PMM、官方 AnchorUp/FreqFusion 深度保护、VINO/Volt 全臂、r04 未跑四组、AB 队列、语义槽/子块、T1 适应曲线、11 个历史父训练复用未确认、M1 偏移阈值未达、`c17e194` 部署回执等——见 [../STATUS.md](../STATUS.md) §8–§10 与 `docs/EXPERIMENT_PROPOSALS.md`。

## 5. 关闭执行记录（待填；当前未开始）

- [ ] 其他 AI 独立复检 Draft PR #4 完成，确认 PR #1–#3 重要成果已整合/归档（日期/复检人/结论链接）
- [ ] 用户最终授权正式清理（日期/方式）
- [ ] 归档标签已推送到远端并核对 SHA（见清理报告 §14）
- [ ] PR #1 关闭（时间/操作者/说明链接）
- [ ] PR #2 关闭（时间/操作者/说明链接）
- [ ] PR #3 关闭（时间/操作者/说明链接）
- [ ] 关闭后复核三 PR 状态为 closed、merged=false，且归档标签仍可 `git show`
- [ ] 临时审查分支 `cleanup-review-20261216` / Draft PR #4 的后续处置（复检/修复/正式整合后删除临时分支；PR #4 是否转为正式合入或关闭由用户决定）
