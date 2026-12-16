# codex r01/r02/r03 + redesign 分支与 PR #1/#2/#3 核查报告

- **作者**：teammate `codex-r03`（任务 task-1）
- **完成时间**：2026-12-16 17:44 CST
- **范围**：PR #1/#2/#3；分支 `codex/next-stage-code-dev-r01`(r01)、`codex/research-model-dev-r02`(r02)、`codex/claude-research-continuation-r03`(r03)、`codex/redesign-202612-implementation`(impl)、`codex/redesign-202612-mechanisms`(mech)
- **方法**：只读。PR 事实取自 `cleanup-staging/gh-api/pr{1,2,3}*.json`；分支/提交/树取自镜像 `pointcloud-backup-20261216/mirror/pointcloud.git`（`ls-tree -r` 全量树哈希 + 定向 `diff --name-status`/`show --stat`）；文档读取自 `cleanup-staging/refs/<branch>` 快照；外部评审取自 `D:\大论文\codex20261213分支精读报告_20261214.md`、`D:\大论文\代码与方案审计\` 及 12-10 根目录分析。中间产物在 `cleanup-staging/scratch/codex-r03/`（`trees/*.tree`、`*.ns`、`r03_own_paths.txt`）。**未做任何远端写操作、未修改任何仓库文件、未复跑测试、未访问服务器。**
- **配套 CSV**：`cleanup-staging/reports/codex-r03-assets.csv`（44 行资产台账）。

---

## 0. 结论先行

1. **三个 PR 是同一条依赖链上的草稿**（r01 5 commits → r02 再 +18 → r03 再 +37），均 open draft、未合并；PR 评论/审查为空；PR #1 `mergeable_state=dirty`（base `3efd466` 落后 main 14 个提交，冲突），PR #2/#3 仅相对链式 base 为 clean。**不应整支合入未来 main**，只应抽取资产后关闭（须用户确认）。
2. **修正简报中的提交口径**：`rev-list` 实测 r01=main 基线 `3efd466`+5；r02=r01+**18**（非 23）；r03=r02+**37**=25 个自有提交+10 个 main 提交+2 个 merge；r03 相对当前 main 为 behind 4 / ahead **50**（=5+18+25+2）。GitHub PR commits 列表同为 5/18/37，一致。
3. **r01/r02/r03 有 74 个新增路径、65 个相对 main 修改的路径**，这些路径在 `codex20261213` 中全部不存在（c13 位于 `deepseek/refactor` 基线上、自己的 613 个新增文件）；65 个共有路径内容也全部不同。**不存在"c13 已逐字包含 r03 内容"的情况**；但 r02/r03 的机制在 c13 的 `experiments/` 有**等价重实现**（见 §4），且 c13 文档/审计明确把 `9c08646`（redesign-impl）当作实跑执行快照引用。
4. **两个 redesign 分支是 r03 的超集**：均 = `main@360e7ec` + r03 全部 + 11 个共享 12-09 提交 + 各自独有提交；相对 main 为 behind 1，ahead 64/65。共享 12-09 工作含 `docs/research/redesign_202612/` 的 `IMPLEMENTATION.md`、`DECEMBER_TASK_IDS.txt`、3 个 config、6 个模块、脚本/测试与分析；**00–10+README 设计文档已在 main@`360e7ec`**。impl 独有 3 个提交（`035505e`、`5cf2abf`、`9c08646`），mech 独有 4 个（`269f855`、`8daf782`、`10da157`、`0c2fc36`）。
5. **两个 redesign 分支不是祖先关系**：mech 独有 5 个文件（`local_slots.py`、`subpatch.py`、`qualification.py`、`review_first_update.py`、`scripts/qualify_december_recovery.py`），21 个共有文件内容不同。其中 `local_slots.py`/`subpatch.py` 是 mech 新增的语义槽/SPCD 子块解码；`qualification.py` 等 3 个是共享 12-09 文件、被 impl 的 `9c08646` 删除（"直接运行实验、科学对照与依赖分离"）。
6. **实验证据状态（关键）**：r01 无任何服务器结果；r02/r03 的多数臂在 12-09 至 12-13 已由服务器实跑，**回执原件已在 main 与 codex20261213 的 `records/server_uploads/redesign_simple_20261210_024032/`**：main@`5e0092f` 12-11 上传 52 份（26 completed/23 blocked/3 reused，覆盖 EXP-R02-B3-PROJECTION、B33、C33-ANCHORUP、EXP-R03-INDEPENDENT-GATE/METRIC-OFFSET、EXP-R04-PIXEL-DETAIL、REDESIGN-D1/F0/M1/P1），c13 12-13 上传 110 份（103 completed/7 blocked，覆盖 CORE-REGION-FUSION 20 项、EXP-R02-B34/HET-VISPROP、EXP-R03 全组、EXP-R04-CALIBRATION-COVARIANCE/DECODER-ROUTE/PIXEL-DETAIL、REDESIGN-F0/F2/M1/D1/P1）。**"已实跑"≠"机制已验证"**：审计显示 94/95 次训练为 2/6/10 轮短训、单 seed、无多重比较校正。
7. **实现但无回执（未训练）的资产**：r02 的官方 AnchorUp、FreqFusion 作者版（ALPF/AHPF+深度保护）、PMM；r03 的 VINO/Volt 全部臂、`r04_observation_state`/`r04_range_context`/`r04_factored_gate`/`r04_token_template` 四组、AB 33 训/55 评、OPR 真实数值；mech 的语义槽 `local_slots.py` 与子块解码 `subpatch.py`（c13 迁移版 README 明确"本仓库 records/ 内没有它的服务器训练回执，无 mIoU 可报"；`0c2fc36` 仅 pinned smoke 梯度验证）；T1 适应曲线（c13 `EXPERIMENTS.md:205`：未见完成回执）。
8. **可追溯性风险（最重要）**：c13 文档与 12-16 审计记录 103 项 `source_snapshot=9c08646`、`lab_git=c0cdabe` 且**工作区有改动、未附 diff**；`EXPERIMENTS.md`/`RESEARCH_PLAN.md`/`FOUR_BRANCH_RESEARCH.md`/`REPRODUCTION.md` 中大量源码/配置链接直接指向 `9c08646`、`a08b953`、`b98446e`。因此**`9c08646` 与 r03 链的 ref 必须保留**（archive tag/备份），否则 c13 的分析与审计将失去 provenance 锚点。
9. **r03 自有审计（`records/analyses/claude_review_20261205.md`）是很有价值的 in-repo 记录**：列出双向门控恢复差异、B15 CE/NLL 数学错误、8192 键点近邻近似、深度空集、TTA 帧序、`process_alive`、随机消耗归因、多机制归因、`c17e194` 未证（74 项冻结风险 pending）等，12-16 审计仍在提同类问题。应作为审计依据进入新 main 或归档。
10. **12-14 之后的用户决定（完整训练、四支独立选基线、不再强制跨任务统一 Batch/Seed、最终远端只留 main/codex/gemini/deepseek/claude）晚于这批分支**：r01/r02/r03 的 AGENTS/标准仍写"新建可比较训练统一 Batch 6、seed 20261101、两轮筛选"；r03 的 `8bd1c49` 已把"论文复现须用户批准、保留第一轮 batch 政策"写回，且该规则已进入 main@`5e0092f` 的 131 行 AGENTS。**不得用 r01/r02/redesign 的 AGENTS 覆盖 main 版本。**

---

## 1. PR 事实（全部来自 `gh-api/pr*.json`，未做远端写）

| 项 | PR #1 | PR #2 | PR #3 |
|---|---|---|---|
| 标题 | 下一阶段 r01：多数据集相机适配与实验代码审查 | r02：纯 PTv3、图像特征恢复与缺图融合研究实现 | r03：恢复 Claude 遗留代码并验证融合与度量采样（含 2026-12-05 r04 增量） |
| 链接 | https://github.com/66322/pointcloud/pull/1 | https://github.com/66322/pointcloud/pull/2 | https://github.com/66322/pointcloud/pull/3 |
| 状态 | open, draft, merged=false | open, draft, merged=false | open, draft, merged=false |
| created / updated | 2026-12-03T10:26:57Z / 2026-12-03T11:21:54Z | 2026-12-03T11:29:58Z / 2026-12-04T08:01:56Z | 2026-12-04T15:57:55Z / 2026-12-06T13:51:37Z |
| head → base | `codex/next-stage-code-dev-r01` `bb47f391d0d59e12a7edb88500de66646e0b5a58` → `main` `3efd466a7484d3016c9fdb203aed752daebd48bb` | `codex/research-model-dev-r02` `a08b953cd283a02583550ba5bb57b5c316db39ad` → r01 `bb47f391…` | `codex/claude-research-continuation-r03` `b98446ea3ee096bb32d92601c8fea989f3adbb84` → r02 `a08b953c…` |
| commits / files / +/− | 5 / 22 / +714 −81 | 18 / 53 / +4154 −171 | 37 / 216 / +708576 −409 |
| mergeable | **false, dirty** | true, clean | true, clean |
| comments / reviews | 0 / 0 | 0 / 0 | 0 / 0 |

**评论/审查为空**：三个 PR JSON 的 `comments=0, review_comments=0`；`pr{cases}_comments_per_page_100.json`、`pr{cases}_reviews_per_page_100.json` 均为 `[]`（`review_comments`/`issue_comments` 端点返回 404，不可用；与简报"已核实为空"一致）。

### 1.1 PR #1（r01）body 摘要
- **研究目的/变更**：接入 nuScenes 六路、SemanticKITTI 原生 `image_2`、SemanticSTF 校正左相机的布局元数据；对自主模型的动态视角/投影/有效性统一校验；无支持相机不参与视觉提取或反向、无图走同权重纯点路径；更新实施标准、研究规划覆盖审计、PTv3/LitePT-S 核查、三条研究路线与交接；新可比较训练 Batch 6 + seed 20261101；复核两套 suite 的 2,241 静态节点、87 分组、71 份正式历史回执。
- **验证声称**：相机专项 8 项通过；Windows CPU 全量 292 项（285 过、7 平台/资源跳过）；SemanticSTF 真帧 CPU 核对原生标定/图像/111,392 原始点/8,070 有效投影；纯 PTv3 2/50 轮单臂离线展开、纯点 CPU 7 项；LitePT-S 作者源码提交及配置摘要检查通过（目标 CUDA ABI 待验）；`git diff --check` 通过；相对 `3efd466` Phase 4 冻结源码/历史配置/队列/回执一致。复核补丁后相机专项 12 项 + 异构数据回归 12 项通过；动态相机张量适配范围入覆盖审计。
- **已知风险/TODO（body 自述）**：SemanticKITTI、SemanticSTF、自主相机路径的真实 GPU 端到端验证需后续独立授权；本轮未访问服务器/未启动 GPU；H800 CUDA/AMP 数值行为待验证。
- **commits**：`bde7cb5025` feat validate native camera layouts…；`619093cf7e` docs establish standard；`42a426d86c` docs reconcile coverage…；`8f95e27835` docs prioritize next-stage…；`bb47f391d0` fix preserve camera metadata/reject nonfinite。

### 1.2 PR #2（r02）body 摘要
- 明确依赖 PR #1 `bb47f39`，base 为 r01，供独立审核增量。
- **实际实现**：纯 PTv3 接入 B34 训练期边界对比损失、B33 绝对坐标/帧内相对几何补偿各单独对照；DITR 接入冻结作者 AnchorUp 与同分辨率双线性对照，作者 FreqFusion 对照加光轴深度保护（边界回退双线性底座）；Plan C 接入以合格 C0 为共同初始化、冻结 DINO 全输入教师停止梯度的 PMM，配等容量零损失臂；有限视野传播接入关/固定邻域/可靠性约束三臂（nuScenes+SemanticSTF 评测入口，SemanticKITTI 独立原生 CLI）。
- **验收与资源**：`configs/training/research_model_r02.json` 离线展开 15 训/36 评，继承两轮/Batch6/seed 20261101；正式运行需真实资产与单独审核；r02 专项 16 项；Windows CPU 全量 312（305 过/7 跳过）；PR#1 相机 12 项；AnchorUp 源码与发布权重已核验、NATTEN 形状替身下严格加载；FreqFusion 作者 CPU 回退已验证。
- **待验/TODO**：真实 NATTEN、MMCV CARAFE、PMM 合格 C0、真实数据训练与多库 GPU 评测均待验；服务器访问与 GPU 任务为零。
- **commits（18）**：`1230f442f6`、`fbeedc1694`、`92969df1ba`、`05a880d7ab`、`32b19c2790`、`27c2077136`、`354a0ac388`、`635709e733`、`79c0ebd6f9`、`3bf064788b`、`23c9374977`、`ab0dd777f2`、`ab3a4cd45f`、`d710ddb57a`、`3d6ac4d2fa`、`f8ab4c6176`、`8682e5c0d7`、`a08b953cd2`。

### 1.3 PR #3（r03）body 摘要
- 依赖 PR #2 `a08b953`；"研发分支集成 main `97caeb2` 的已有记录；原样恢复补丁保存在 `recovery/claude-applied-20261204` 的 `1dd9cb9`，原补丁归档仍为 `2b2fb4b`"。
- **交付**：`p_asym_independent` 隔离返回消息接收门（六个历史双向方法保留原计算）；`p_offset_metric` 用变换后 fx/fy、patch size、光轴深度，`p_offset_metric_local` 用原始 LiDAR 深度跨度调节同一物理半径；独立 r03 套件默认 4 训 22 评，三组合并去重 5 训 28 评（Batch6/seed 20261101/两轮）；流式原点场景混淆、完整性哈希、Bootstrap、可选场景交换检验、轻量回执与 `receipt_index`；新增 VINO 作者资源预检与分项审查。
- **已验/待验**：Windows CPU 全库 351（331 过/20 跳过），入口调整后复测 Proposal 20 项 + Phase4 执行 22 项；八个历史方法同权重有限输入逐位一致；SemanticSTF 真帧与替代特征 CPU 验证；SemanticKITTI 08 真帧投影/图像尺寸变换核对。真实 H800、CUDA/AMP、权重正式复评及运行指标待回执。"活动服务器通过原代码和队列继续执行"；74 项风险登记以 12-04 14:52:06 稳定回执为准、全部 pending；`c17e194` 完整部署回执/源码未到。
- **2026-12-05 r04 增量**：新增同模板同裁剪 Token 尺度臂、固定光轴/按点投影协方差对照；等预算像素细节、视觉外观质量与 LiDAR 对应可靠性分解、量程/密度自适应邻域、三类观测状态与缺失 Token 跨层传播、逐点单层视觉注入；B32 按点语义层、B23 多视角几何权重、LitePT-S 原生点云及融合复用；7 组 DITR 静态预览 19 训/87 评（15 新臂+4 历史父臂）；VINO/Volt 接作者 Pointcept 七通道纯点与同初始化在线 RGB，3 对 6 训/12 去重评测定义；CPU 全库 363（343 过/20 跳过）；真实 VINO/DINO 权重加载、H800 训评、LitePT ABI 及延迟待验证。
- **commits**：37 = 25 个自有（`7bc97721aa` 起至 `b98446ea3e`，见 §2）+ 10 个 main 提交（`cf99c92135`、`87bef6d7b2`、`8ce8dd921f`、`97caeb2e98`、`ac6b49e4a2`、`8c1da8e21f`、`9a6ebda689`、`428148e1ed`、`8bd1c49179`、`ab9f30ea9b`）+ 2 个 merge（`6b9be28545` 合入 `97caeb2`；`9e89220255` 合入 `ab9f30e`）。
- **注意**：+708,576 行的 diff 含 111 个 main 继承文件（107 个 `records/server_uploads` 回执 + 4 个 records 文件，经 merge 带入），不是 r03 自有新增；r03 自有新增/修改见 §2、§3。

---

## 2. 继承关系与口径更正

```
main: 3efd466 ─ cf99c92 ─ 87bef6d ─ 8ce8dd9 ─ 97caeb2 ─ ac6b49e ─ 8c1da8e ─ 9a6ebda ─ 428148e ─ 8bd1c49 ─ ab9f30e ─ 0b824b8 ─ bea0649 ─ 360e7ec ─ 5e0092f
          \                         \                                     \
 r01: 3efd466 + bde7cb5,619093c,42a426d,8f95e27,bb47f39 (=bb47f39)
                                   r02: r01 + 18 = a08b953
                                              r03: r02 + 25 own + main merge 97caeb2 + main merge ab9f30e = b98446e
360e7ec ── 3725465 … 76c6171 (11 shared 12-09) ── impl: +035505e,+5cf2abf,+9c08646 = 9c08646
                                                └─ mech: +269f855,+8daf782,+10da157,+0c2fc36 = 0c2fc36
```

- **r01 ⊂ r02 ⊂ r03 ⊂ impl, r03 ⊂ mech**（merge-base 实测：r01/main=`3efd466`，r02/r01=`bb47f39`，r03/r02=`a08b953`，r03/impl=r03/mech=`b98446e`，impl/main=mech/main=`360e7ec`；`rev-list --left-right --count`：r01 vs main 14/5、r02 vs r01 0/18、r03 vs r02 0/37、r03 vs main 4/50、impl vs r03 0/17、mech vs r03 0/18、impl vs main 1/64、mech vs main 1/65、impl vs mech 0/5）。
- **简报"r02=+23、r03=+50（r02 链+50）"不准确**：实测 r02=r01+18；r03 相对 r02 为 37（含 10 main + 2 merge，自有 25）；50 是相对 main 的 ahead（=5+18+25+2）。
- **redesign 相对 r03 的 17/18 个提交** = 3 个 main 提交（`0b824b8`、`bea0649`、`360e7ec`，r03 未含）+ 11 个两分支共享 12-09 提交（`3725465`、`25745bd`、`ed3c907`、`8284061`、`6bb5182`、`0952d81`、`8b4a3e0`、`a8b6a9a`、`5b801c6`、`a5afff5`、`76c6171`）+ 各自独有（impl：`035505e`、`5cf2abf`、`9c08646`；mech：`269f855`、`8daf782`、`10da157`、`0c2fc36`）。`8daf782`/`10da157` 与 impl 的 `035505e`/`5cf2abf` 同题不同 SHA（cherry-pick 型复制）。
- **rsync 树级统计（`ls-tree -r` 全量，见 `scratch/codex-r03/trees/`）**：
  - r01（476 文件）vs main（830）：仅 main 有 357、仅 r01 有 3、内容不同 24；r01 新增 3 个文件（`docs/EXPERIMENT_IMPLEMENTATION_STANDARD.md`、`pointcloud_lab/camera_layout.py`、`tests/test_camera_layout.py`）。
  - r02（495）vs r01：新增 19、改 34、删 0。
  - r03（658）vs r02：新增 163 = 111 个 main 继承（107 个 `records/server_uploads` + 4 个 records）+ 52 个 r03 自有新增；改 53、删 0；相对 **main**：新增 **74**（=r01/r02 的 22 + r03 自有 52）、改 **65**、缺 main 的 246 个（12-07 之后 main 新增回执/文档）。
  - r03 的 74 个"main 无"路径：14 个 `configs/training/*.json`、3 个 `docs/research/*.md`、4 个 runbook/标准文档、22 个 `pointcloud_lab/*.py`、3 个 `records/analyses`、2 个 `records/experiments`、7 个 `scripts`、19 个 `tests`（完整清单见 CSV / `r03_own_paths.txt`）。
  - c13（1432 文件）：r03 的 74 个新增路径**无一存在**；65 个 r03 修改路径在 c13 中内容全部不同（c13 基于 refactor 线重写）；c13 相对 main 新增 613 个文件。r01/r02/impl/mech 的"main 无"路径也**无一**出现在 c13。
  - impl（865）vs r03：新增 207（含 main 3 提交带入 119 + r03 新 74 + **redesign 新 14**）、改 36、删 0。mech（870）vs r03：新增 212、改 35；mech 独有 5 文件、21 共有文件不同（见 §0.5）；impl 无 mech 独有文件。

---

## 3. 研究资产与证据状态

### 3.1 r01（12-03，无服务器结果）
- 代码：`pointcloud_lab/camera_layout.py`（新增，提交 `bde7cb5`，`bb47f39` 收尾修改）；调用方 `autonomous.py`、`phase4_data.py`、`semantic_kitti.py`、`semanticstf.py`、`sensor_profile.py`、`evaluate.py`、`train.py`、`unified_runner.py`、`het_coverage.py`。功能：多数据集相机布局元数据、动态视角/投影/有效性校验、无支持相机隔离、无图纯点路径。
- 文档：`docs/EXPERIMENT_IMPLEMENTATION_STANDARD.md`；`CODE_COVERAGE_AUDIT.md`、`CODE_IMPLEMENTATION_ROADMAP.md`、`EXPERIMENT_MASTER.md`、`EXPERIMENT_MATRIX.md`、`HANDOFF.md`、`NEXT_PHASE_EXECUTION_PLAN.md`、`PTV3_OFFICIAL_PARITY_AUDIT.md` 更新。
- 测试：`tests/test_camera_layout.py`。
- 证据：仅 CPU 测试（PR 声称 8→12 项，未复跑）；无任何 H800/服务器回执。**属于"运行支撑代码"而非实验结论**。该文件 c13 也没有；r03/redesign 与 9c08646 实跑依赖它。

### 3.2 r02（12-03～12-04）
- 新代码：`anchorup.py`（`32b19c2`）、`neighbors.py`（`635709e`）、`official_ptv3.py`（`8682e5c`）、`continuous_campaign.py`、`research_window.py`、`scripts/check_research_upsamplers.py`；修改 `phase4_methods/multimodal/hooks`、`autonomous.py`、`image_branch.py`、`propagation.py`、`train.py`、`training_setup.py`、`training_protocol.py`、`unified_runner.py`、`calibration.py`、`campaign.py`、`evaluate.py`、`export_record.py`、`het_coverage.py`、`maintenance.py`、`phase4_campaign.py`、`point_lineage.py`、`proposal_metrics.py`、`semantic_kitti_benchmark.py`、`unimodal.py`、`artifact_cleanup.py` 等；新增 `configs/training/research_model_r02.json`（`1230f44`）、`docs/CONTINUOUS_CAMPAIGN_RUNBOOK.md`、`records/analyses/phase4_l2_24h_20261204.md`（`a08b953`）、6 个 `tests/test_r02_*.py` 等。
- 机制：B34 边界对比、B33 绝对/相对几何、PMM（C0 合格、冻结 DINO 全图教师 detach）、传播三臂、AnchorUp、FreqFusion 深度保护。
- 证据：PR 只声称离线预览与 CPU 资格。**in-repo 回执**：main@`5e0092f` 12-11 上传 52 份中 EXP-R02-B3-PROJECTION（仅 `b3_freqfusion_pair_control` 的 train/clean/only_front，**不是**带 ALPF/AHPF 的官方 FreqFusion；审计称 CARAFE 缺失从未运行）、EXP-R02-B33-PTV3（absolute/relative）、EXP-R02-C33-ANCHORUP（仅 `b1_grid_2x_linear` 与 control）、EXP-R03-INDEPENDENT-GATE（`p_asym` 父臂）、EXP-R03-METRIC-OFFSET（`p_offset` 父臂）、EXP-R04-PIXEL-DETAIL（`p_center` 父臂）；c13 12-13 追加 EXP-R02-B34-PTV3（2）、EXP-R02-HET-VISPROP（9）、其余父臂。**AnchorUp 官方臂、FreqFusion ALPF/AHPF 官方臂、PMM 臂无回执。**

### 3.3 r03（12-04～12-06，r03+r04）；已验证与待验
- 新代码：r03 自有新增 16 个 `pointcloud_lab` 模块：`official_ptv3_identity.py`（`e319c72`）、`region_correspondence.py`（`a7dc62c`）、`vino_fusion.py`（`f9c944e`）、`opr_nuscenes.py`（`3d9b884`）、`opr_diagnostic.py`、`scene_metrics.py`、`receipt_index.py`、`review_handoff.py`、`resource_audit.py`、`resource_discovery.py`、`workspace_audit.py`、`dataset_inventory.py`、`core_catalog.py`、`core_pool.py`、`dispatch_priority.py`、`visual_risk_registry.py`、`proposal_observation.py`（另 r02 的 `anchorup.py`/`neighbors.py`/`official_ptv3.py`/`continuous_campaign.py`/`research_window.py` 与 r01 的 `camera_layout.py` 也在 r03 快照内，属 §3.1/§3.2）。相对 main 被 r03 快照修改的 65 个文件中含：`proposal_model/metrics/data/queue/record.py`、`validity.py`、`calibration.py`、`metrics.py`、`autonomous.py`、`phase4_methods/hooks/campaign/multimodal.py`、`train.py`、`unified_runner.py`、`image_branch.py`、`propagation.py`、`sensor_profile.py`、`semanticstf.py`、`semantic_kitti.py`、`semantic_kitti_benchmark.py`、`point_branch.py`、`prepare_point_probe.py`、`point_lineage.py`、`training_protocol.py`、`training_setup.py`、`unimodal.py`、`export_record.py`、`compare.py`、`campaign.py`、`maintenance.py`、`artifact_cleanup.py`、`het_coverage.py`、`evaluate.py` 等。
- 新配置（r03 快照 14 个，含 r02 的 `research_model_r02.json`）：`research_continuation_r03.json`（`a816ddd`）、`research_methods_r04.json`、`research_region_fusion.json`、`r03_independent_gate.json`、`r03_metric_local.json`、`r03_metric_offset.json`、`r04_calibration_covariance.json`（`0fcdbd3`）、`r04_factored_gate.json`、`r04_observation_state.json`、`r04_pixel_detail.json`、`r04_range_context.json`、`r04_token_template.json`、`phase4_research_priority_20261206.json`。
- 新文档：`docs/PROPOSAL_RUNBOOK.md`（1354 行 r03 版）、`docs/SERVER_WORKSPACE_RUNBOOK.md`、`docs/RESOURCE_PREPARATION_20261206.md`、`docs/research/20261205_methods_r04.md`、`docs/research/20261206_antigravity_mapping.md`、`docs/research/claude_continuation_20261204.md`、`records/analyses/claude_review_20261205.md`（`9b9c800`）、`core_research_catalog_20261206.csv`（`1e62cd3`）、`phase4_l2_24h_20261204.md`、`records/experiments/.../review_metrics_20261206.json`、`recovery_20261206.reported.json`。
- 脚本/测试：`scripts/{vino_online,vino_first_update,prepare_vino,prepare_research_increment,check_research_upsamplers,__init__}.py`、`resume_continuous_review.sh` 等；19 个新增测试（`test_r03_research_acceptance`、`test_research_methods_r04`、`test_research_execution_increment`、`test_review_handoff`、`test_ab_readiness`、`test_core_preparation`、`test_dispatch_priority`、`test_workspace_resource_diagnostics`、`test_vino_online`、`test_r02_*`、`test_continuous_campaign`、`test_research_window`、`test_research_execution`、`test_camera_layout`）。
- **已实跑并已有 in-repo 回执/分析的臂**（r03+r04 在 12-11/12-13 上传中；c13 分析 `records/analyses/redesign_20261213_{evaluations,epochs,reported,comparisons}.csv`，73 条评测、136 条轮次、53 条比较）：
  - EXP-R03-INDEPENDENT-GATE：`p_asym_independent`（train/clean/only_front）+ `p_asym` 父臂；
  - EXP-R03-METRIC-OFFSET：`p_offset_metric`（含 tx_020）+ `p_offset`；
  - EXP-R04-CALIBRATION-COVARIANCE：`p_offset_cov_constant`/`p_offset_cov_geometry`（各 4 条件）；
  - EXP-R04-PIXEL-DETAIL：`p_detail_uniform`/`p_detail_geometry` + `p_center`；
  - EXP-R04-DECODER-ROUTE：`b25_route_dense/fixed/support`；
  - CORE-REGION-FUSION：`autonomy_region_{point,semantic,mean,affinity,affinity_aux}` 各 4 条件（20 回执）；
  - 数值例（审计/`RESEARCH_PLAN.md`）：`p_offset_metric` 78.26%（R03 两项缺同批 `p_asym`/`p_offset` 对照，`RESEARCH_PLAN.md:562`）；`p_offset_cov_constant/geometry` 78.29/78.30；`p_detail_uniform/geometry` 77.40/77.38；region_point 75.65 vs region_semantic 74.88（+0.77 clean，0-cam 反降 52.78→49.16）；`b25_route_support` 投影行 −86.31%、0–20/20–40/≥40m 差 +0.063/−1.105/−2.721（`RESEARCH_PLAN.md:698`）。**注意**：`research_region_fusion.json` 的 `point` 臂仍使用图像（`RESEARCH_PLAN.md:597`），不是纯点基线；`b3_official_freqfusion`/AnchorUp 真实算子从未跑通（`CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md:55,59`）。
- **实现但无回执/未派发**：`r04_observation_state`、`r04_range_context`、`r04_factored_gate`、`r04_token_template` 四组（在 main+c13 的 `redesign_simple` 回执目录与 c13 全部 `experiments/*` 中检索无对应 job）；VINO/Volt 全部 6 训/12 评（`records/` 无 `*vino*` 文件）；AB 33 训/55 评（r03 HANDOFF 12-06 称静态白名单、未派发）；`p_asym_independent` 之外的 r03 其它测试项仅 CPU；OPR 真实数值待服务器；T1 适应曲线未见完成回执（`c13 docs/EXPERIMENTS.md:205`）。
- **r03 遗留风险/矛盾（in-repo）**：
  - `claude_review_20261205.md`：双向门控原实现 `α(V+βM)` 与恢复补丁 `αV+βM` 的版本差异（高）；B15 `quality_missing`/`phase4_multimodal` 的 CE/NLL 数学判断错误（原数学错误，不据此重跑）；8192 键点 chunked NN 采样近似（已复现，中）；深度 +Inf 空监督（边缘）；TTA 帧序/顺序（潜在，已加显式失败）；`process_alive` Windows 信号 0 问题（研发版局部修复，Linux 待验）；随机消耗在 B15/B18/B19 的归因风险；P-Reject/P-Neighbor/P-Asym 多机制归因；`c17e194` 在 GitHub REST 无此对象、`validity.masked_visual_max` 源码最近提交 `fd2b185`，"功能存在，不能核销服务器 SHA 等价"，74 项风险仍 pending。
  - r03 body 与 redesign README 的口径差：r03 声称"流式场景混淆/Bootstrap/场景交换已接"（`294a0cc`、`a816ddd`）；但 12-09 redesign `README.md` §3 表仍写 `D-1` 场景级配对 bootstrap"工具已实现、未接线：`metrics.paired_bootstrap_scene_miou`/`paired_scene_scenes` 无调用者"。**待核实**：r03 的流式入口与 `metrics.paired_bootstrap_*` 是否同一实现/是否已在 `proposal_record` 接线。
  - r03 `recovery_20261206.reported.json` 是用户回传的 reported 证据，非服务器原始回执。
  - 统一协议（Batch6/seed 20261101/两轮）与 12-14 用户决定不一致；r03 AGENTS 修订日期 12-04，未含 12-14 后规则。

### 3.4 redesign-impl / redesign-mech（12-09～12-10）
- **共享 12-09 工作**（相对 r03，`r03..76c6171`：210 新增/34 修改；其中 193 个是 main 继承——181 个回执 + 12 个 main@`360e7ec` 已含的 redesign 设计文档；真正 12-09 新增 17 个文件：3 config、`IMPLEMENTATION.md`、`DECEMBER_TASK_IDS.txt`、`redesign.py`、`research_resources.py`、`review_chain.py`、`qualification.py`、`review_first_update.py`、`collect_december_recovery.py`、`qualify_december_recovery.py`、`phase4_research_20261209.md`、4 个测试；其中 `qualification.py`/`review_first_update.py`/`qualify_december_recovery.py` 后被 impl `9c08646` 删除、mech 保留；逐文件见 `shared_1209.ns`）：
  - 文档：`docs/research/redesign_202612/IMPLEMENTATION.md`（`8284061`）、`DECEMBER_TASK_IDS.txt`、`records/analyses/phase4_research_20261209.md`（`8284061`）；修改 `CONTINUOUS_CAMPAIGN_RUNBOOK.md`、`EXPERIMENT_MASTER/MATRIX.md`、`HANDOFF.md`、`RESOURCE_PREPARATION_20261206.md`、`AGENTS.md`。
  - 代码：`pointcloud_lab/redesign.py`（`25745bd`：M0/F0/M1/P1/F2 实现）、`research_resources.py`、`review_chain.py`（`a8b6a9a`）；修改 `core_pool.py`、`phase4_campaign.py`、`phase4_hooks.py`、`phase4_methods.py`、`phase4_multimodal.py`、`review_handoff.py`、`train.py`、`unified_runner.py`、`campaign.py`、`compare.py`、`evaluate.py`、`het_coverage.py`、`validity.py`、`training_protocol.py`、`training_checkpoint.py`、`training_models.py`、`autonomous.py`、`diagnostic_*`、`eval_conditions.py`、`proposal_queue.py`、`resource_audit.py` 等。
  - 配置：`research_redesign_202612.json`（`ed3c907`）、`research_adaptation_202612.json`（`8b4a3e0`）、`research_adaptation_proposal_202612.json`；脚本 `collect_december_recovery.py`、`qualify_december_recovery.py`；测试 `test_redesign_202612.py`、`test_december_recovery.py`、`test_adaptation_checkpoints.py`、`test_research_resources_chain.py`。
  - 设计文档 00–10+README 已在 main@`360e7ec`（见 §2）；12-09 分支只新增 `IMPLEMENTATION.md` 与 `DECEMBER_TASK_IDS.txt`（main HEAD 无）。
- **impl 独有**：`035505e` 捕获历史 DITR 差异与有效优化器设置（`train.py`、`collect_december_recovery.py`、`test_campaign.py`、runbook）；`5cf2abf` 保留旧同 checkout 训练复用（`phase4_campaign.py`、`test_december_recovery.py`）；`9c08646` 直接运行实验、科学对照与依赖分离：删 `qualification.py`（−149）、`review_first_update.py`（−91）、`scripts/qualify_december_recovery.py`（−69），改 `campaign.py`、`core_pool.py`、`phase4_campaign.py`、`review_handoff.py`、`train.py`、runbook、HANDOFF、AGENTS 等（18 文件 +255/−937），**这是服务器实际 checkout 的 `9c08646`**。
- **mech 独有**：`269f855` 语义槽 `local_slots.py`（83 行，pointwise/grid/ancestor，GRU 2 轮、质量均衡 0.05、熵 0.01）与 `subpatch.py`（90 行，`patch_geometry`+`SubpatchResidual`，小数坐标/投影深度几何低秩残差）；`0c2fc36` 在 pinned smoke 路径验证语义槽梯度（`unified_runner.py`、`test_r03_research_acceptance.py`）；`8daf782`、`10da157` 与 impl 同题；保留 `qualification.py`/`review_first_update.py`/`qualify_december_recovery.py`。
- **证据**：12 月套件 M0/F0/M1/D1/P1/F2 已实跑（回执同 §3.3：REDESIGN-F0-ISOLATED 8+8、F2 8、M1 12+15、D1 8+4、P1 6+2；c13 `redesign_20261213_*.csv` 分析）；`REDESIGN-P1-LOCAL-STRUCTURE` 初始化在 c13 已按 `9c08646` 纠正（`FRESH_POINT_METHODS` 随机初始化，非 DITR 预训练）；`T1` 未见完成回执；**语义槽/子块无服务器回执**（c13 `experiments/decoder/semantic_slots/README.md`、`subpatch_decoding/README.md` 明说）；`0c2fc36` 只有梯度 smoke。
- **provenance 风险**：`docs/EXPERIMENTS.md:205-217,232,250`、`docs/REPRODUCTION.md:48`、`docs/FOUR_BRANCH_RESEARCH.md:86,163`、`docs/RESEARCH_PLAN.md:558-562,597,696,698`、审计 `CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md:4,55-57,74,87,100,104` 与 12-14 精读报告均以 `9c08646`（impl）或 `0c2fc36`（mech）或 `a08b953`（r02）为执行版本；审计 P3-3：103 项 `source_snapshot=9c08646`、`lab_git=c0cdabe` 且工作区有改动、未附 diff；上游 DITR 仅 P1 原始组标干净。

### 3.5 外部/早期评审文档的相关结论
- `D:\大论文\codex20261213分支精读报告_20261214.md`：`docs/research/` 68 份中 `redesign_202612/` 12 份是 12 月设计来源（:100）；c13 的 `experiments/*`（fusion/regional、vino、decoder/semantic_slots、subpatch、loss、视觉池化等）多为 mock（:147-148）；轮数 F0/M1=6、D1/P1/F2=10、B34/VISPROP/区域融合/R03/R04=2（:166）；DITR 基线 82.48–83.1 与 F2 79.77/74.12 的结构差距（:19 附近/审计）；可追溯性缺口（:19）；P1-1/P1-2 文档与回执矛盾（:269-270）；单 seed/无多重比较校正（:295）；7 个历史复用未确认导致 16 项对照缺失（:298）。→ 与本 scope 直接相关：r02/r03/redesign 的臂大多在 2 轮短训下评估，**不能把 2 轮小负读作机制无效**（design README §2 亦如此判断）。
- `D:\大论文\代码与方案审计\CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`：基线 main `5e0092f`，交叉核对 r02 `a08b953`、mech `0c2fc36`、full-training `e0406ca`（:4）；r02/r03/redesign 机制在 c13 的迁移版与真实执行版差距（:55-57 的 b3_freqfusion_pair_control、p_detail_geometry、region_point）；anchorup.py 与 official_upsamplers.py 并列为"官方高分上采样资产"（:216）；`source_snapshot=9c08646`（:19/table）；建议激活官方 AnyUp/DiveUp/AnchorUp/NAF 对照、M1 升级为 3×3 DWConv 等（:216-217）。→ 结论：**r02/r03 的官方上采样/频域/区域对应资产应保留为候选，不应因短训负结果淘汰**。
- `D:\大论文\代码与方案审计\研究方案与代码实现一致性复核_20261216.md`：以 `5e0092f`/`0c2fc36`/`2449f40` 交叉核对；F0 历史赋值见 `0c2fc36:pointcloud_lab/training_models.py:56-67`；当前 F0 配置 `2449f40`（:34）。
- 12-10 根目录文档：`点云项目现状核查与优化建议_20261210.md:18-25,48-60` 记录 r01/r02/redesign worktree 与 HEAD（`bb47f39`/`a08b953`/`9c08646`）；`Claude方案评审_20261210.md:11-23,105` 记录 `AGENTS.new.md`、`EXPERIMENTS.yaml`、`STATE.md`、`scripts/check_manifest.py`、`scripts/run_all.py` 只存在于 redesign worktree 且**未被跟踪**（brief 已备份）；`AGENTS规则差异对照表_20261210.md:22-25,108` 记录 V2(r01 124 行)/V4(r02 137)/V5(redesign 157)/V3(main 131)。→ 说明 redesign 分支确有未提交的规划草稿（仅本地备份，不在任何远端分支中），不能在清理后当作仓库资产。

---

## 4. 与 codex20261213 / deepseek 分支的等效覆盖映射

`codex20261213`（`d0b0c09`）位于 `deepseek/refactor`（`a4a3a11`）线上，拥有自己的 `experiments/` 独立实验目录与 `docs/STATUS.md`/`EXPERIMENTS.md`/`RESEARCH_PLAN.md` 等体系；`docs/STATUS.md:30` 明确"本分支以 `deepseek/refactor` 的 `a4a3a11` 为起点，只同步研究记录与说明；其他本地分支的代码修复不在本次同步范围"。因此下表是**机制级等价重实现**，不是同一份代码：

| r01/r02/r03/redesign 资产 | c13 等价位置/提交 | 证据状态 |
|---|---|---|
| r02 AnchorUp（`anchorup.py`） | c13 无 `anchorup.py`；有 `pointcloud_lab/official_upsamplers.py`（AnyUp/DiveUp/NAF 等）；`experiments/image/feature_upsampling/README.md` 记 AnyUp 等；迁移/运行状态多未跑 | AnchorUp 源码/权重已核验、NATTEN 未验；无服务器回执 |
| r02 B33 绝对/相对几何 | `experiments/point/local_geometry_encoding/`（eafbe05 拆分）、Intra/Inter 对照 | EXP-R02-B33 有回执；迁移版为基础重构 |
| r02 B34 边界对比 | `experiments/decoder/loss_objectives/`（B24/B34 类）、`experiments/point/...` | EXP-R02-B34 回执（c13 12-13） |
| r02 PMM/Plan C | `experiments/residual_head_gradient_isolation/`（F2 相关）、`experiments/decoder/visual_pooling/`、`invalid_visual_feature_isolation` | 重构版"有数据入口，尚无该版本 H800 训练验证"（STATUS:30） |
| r02 传播三臂 | `experiments/point/blind_zone_propagation/`、`experiments/propagation/{visible_to_blind,temporal_memory}` | EXP-R02-HET-VISPROP 9 回执；迁移版为基础重构 |
| r02 FreqFusion/深度保护 | `experiments/image/feature_upsampling/` README 提及；无可运行官方 CARAFE 版 | 从未跑通（审计:55,59） |
| r03 p_asym_independent / p_offset_metric | `experiments/alignment/projection_correspondence/`、`experiments/fusion/fusion_regularization/`（B9 路径一致性） | EXP-R03 回执（c13 12-13）；`RESEARCH_PLAN.md:562` R03 两项缺同批父对照 |
| r03 区域对应 | `experiments/fusion/regional_visual_fusion/`（迁移提交 `a2a11ce`，c13 12-11） | 旧服务器 5 组 15 mIoU 已回传；迁移版 README："合成数据原型，未在服务器验证" |
| r03 VINO | 无可运行版；c13 仅文档提及 VINO 资格/独立环境 | 无回执 |
| r03 场景配对/bootstrap | `experiments/analysis/instance_size/` 不覆盖；c13 `records/analyses/redesign_20261213_comparisons.csv` 为离线复算 | 12-13 分析按场景配对复算（离线） |
| r03 r04 臂（PIXEL-DETAIL/CALIBRATION-COVARIANCE/DECODER-ROUTE） | c13 对应方法未全部独立成目录；回执在 `records/server_uploads/redesign_simple_.../20261213_*` | 已跑（见 §3.3） |
| redesign M0/F0/M1/D1/P1/F2 | `experiments/{invalid_visual_feature_isolation,residual_head_gradient_isolation,appearance_consistency_under_blur,visual_vote_aggregation,point/local_structure_residual,training/lidar_only_deployment/mock_local_structure}` | 旧批回执指 `9c08646`；迁移版多为原型/未服务器验证 |
| mech 语义槽 `local_slots.py` | `experiments/decoder/semantic_slots/`（`ce57103` 迁移） | **无服务器回执**；仅 `0c2fc36` smoke 梯度验证 |
| mech SPCD `subpatch.py` | `experiments/decoder/subpatch_decoding/`（`bbd5ace` 迁移） | **无服务器回执** |
| r03 `official_ptv3.py`/`official_ptv3_identity.py` | c13 `reproduction/` + `REPRODUCTION.md` 引用 `9c08646:pointcloud_lab/official_ptv3.py#L101`；c13 无同路径文件 | 官方 50 轮自训 80.62% 回执在 records；文件本身只在 r03/9c08646 链 |
| r03 `camera_layout.py` | c13 无 | 仅 r01/r03/redesign 链 |
| r03 `claude_review_20261205.md` | c13 无（c13 的审计在外部 `代码与方案审计/` 与 `docs/` 中） | 应保留为审计记录 |

---

## 5. 处置建议

### 5.1 PR 处置（**在用户确认前不得关闭/合并/推送**）
| PR | 建议 | 精确替换映射/标签 | 理由 |
|---|---|---|---|
| #1 | **close as superseded**（不合并） | 归档 ref：`archive/pre-cleanup-20261216/codex/next-stage-code-dev-r01` @ `bb47f391d0d59e12a7edb88500de66646e0b5a58`；独特内容见 R01-*；替换去向：`pointcloud_lab/camera_layout.py`+调用方 diff+`docs/EXPERIMENT_IMPLEMENTATION_STANDARD.md`+`tests/test_camera_layout.py` 抽取到新 main | base 落后 main 14、`mergeable_state=dirty`；且 r01 内容已被 r02/r03 继承；直接合并会带入整套旧 `pointcloud_lab` 布局与旧协议文档 |
| #2 | **close as superseded**（不合并） | 归档 ref：`archive/pre-cleanup-20261216/codex/research-model-dev-r02` @ `a08b953cd283a02583550ba5bb57b5c316db39ad`；替换：r03 的 `b98446e` 完整包含 r02；PR2 是中间 base | PR2 相对 r01 无独立于 r03 的提交；叙述性说明在 r03 body/r02 文档中已保留；保留 tag 即可追溯 |
| #3 | **close as superseded**（不合并；先抽取资产、后关闭） | 归档 ref：`archive/pre-cleanup-20261216/codex/claude-research-continuation-r03` @ `b98446ea3ee096bb32d92601c8fea989f3adbb84`；执行 provenance 以 `archive/pre-cleanup-20261216/codex/redesign-202612-implementation` @ `9c08646c5c7102ab59e3ab9d1aca6c65ea59a636` 为准（含 r03 全部+12-09 修复）；设计文档以 main@`360e7ec` 已含的 `docs/research/redesign_202612/` 为准；分析以 c13 `records/analyses/redesign_20261213_*.csv` 与 `records/server_uploads/redesign_simple_20261210_024032/` 回执为准 | PR3 的 diff 基于 r02 且含 main merge 提交与 107 份继承回执；其机制已被 c13 `experiments/` 独立重实现、结果已在 main/c13 回执与分析中；整支合并与 12-14 后体系（experiments/ 布局、完整训练、四支独立）冲突。r03 独有且不在 c13 的资产（camera/VINO/OPR/资源审计/工具/测试/文档）先按 §5.2 抽取 |

> 说明：`archive/pre-cleanup-20261216/<branch>` 轻量标签已在本地镜像/包中创建（brief §备份）；若最终远端只保留 `main/codex/gemini/deepseek/claude`，请用户在确认后决定是否把这些 archive 标签推到远端（当前**未推送**）。在删任何远端分支前必须确认 bundle/镜像可恢复。

### 5.2 重要资产去向（详见 CSV 44 行）
- **整合进新 main（候选，优先）**：
  - `pointcloud_lab/camera_layout.py` + r01 调用方 diff + `tests/test_camera_layout.py`（多数据集相机/纯点隔离基础设施；c13 无）。
  - `pointcloud_lab/anchorup.py`、`neighbors.py`、`official_ptv3.py`、`official_ptv3_identity.py`、`opr_nuscenes.py`、`opr_diagnostic.py`（官方上采样/原生 PTv3/OPR 工具；c13 文档已引用 9c08646 的 `official_ptv3.py`，不迁移会死链）。
  - `records/analyses/claude_review_20261205.md` → `records/analyses/` 或 `docs/audits/`（r03 缺陷审计依据）。
  - `docs/research/redesign_202612/IMPLEMENTATION.md`（合并 impl/mech 两版）+ `DECEMBER_TASK_IDS.txt` → main 已有 00–10+README 的同一目录。
  - `docs/research/20261205_methods_r04.md`、`20261206_antigravity_mapping.md`、`claude_continuation_20261204.md` → `docs/research/`（设计/映射依据）。
  - `configs/training/` 中 R03/R04/区域融合/`research_redesign_202612`/`research_adaptation_*` 作为历史实验定义（需与回执逐臂核对；无回执臂标"未执行/未训练"）。
  - 实验脚本/工具按需：`scripts/{vino_online,vino_first_update,prepare_vino}.py`、`vino_fusion.py`（VINO 候选）；`scripts/{audit_frozen_resources,check_visual_risk_queue,prepare_research_increment,collect_december_recovery}.py`、`research_resources.py`、`review_chain.py`（资源/风险/恢复）；`scripts/resume_continuous_review.sh`。与 c13 的 `campaign.py`/调度器去重后择优。
- **保留为候选资产（不阻塞 main，但不要删）**：
  - VINO/Volt 全套（环境依赖 Py3.12/Torch2.8/CUDA12.6，当前无回执）；r04 未跑四组 config；AB 队列；`local_slots.py`/`subpatch.py`（已被 c13 迁移为 experiments，无回执）；`redesign.py` 与旧 12 月执行实现（provenance 用 9c08646 tag）。
  - `pointcloud_lab/{resource_audit,resource_discovery,workspace_audit,dataset_inventory,core_catalog,core_pool,dispatch_priority,review_handoff,visual_risk_registry,continuous_campaign,research_window,region_correspondence,proposal_*}.py`：其中 `proposal_*`/`region_correspondence` 是 12 月实跑执行代码，**以 tag 保存**；是否进新 main 取决于新 main 是否保留 `pointcloud_lab/`（c13 重构后 `experiments/` 已覆盖大部分机制）。
  - 19+6 个测试：随对应代码迁移；仅 CPU/mock 证据。
- **仅归档（archive tag/备份）**：
  - r01/r02/r03 的旧 `docs/{HANDOFF,EXPERIMENT_MASTER,EXPERIMENT_MATRIX,CODE_COVERAGE_AUDIT,CODE_IMPLEMENTATION_ROADMAP,NEXT_PHASE_EXECUTION_PLAN,PTV3_OFFICIAL_PARITY_AUDIT,PROPOSAL_RUNBOOK,SERVER_WORKSPACE_RUNBOOK}.md`、`AGENTS.md`（V2/V4/V5）、`README.md`、`.gitignore`、`records/experiments/*/README.md` 等被 c13 更新版取代的文档；12-03～12-06 的 `HANDOFF`/`EXPERIMENT_MASTER` 状态不应进入新 main 的权威入口。
  - `redesign` 的 `records/analyses/phase4_research_20261209.md`：可作为历史分析进入 `records/analyses/`，但权威入口应是 c13 12-13 分析。
  - `9c08646` 与 `0c2fc36` 整个分支树：作为回执 provenance 归档（**必须保留 tag + bundle**）。
- **等效覆盖映射（新研究走 c13 `experiments/`）**：§4 表；同时注意 c13 迁移版与旧执行版不能互相代称（`RESEARCH_PLAN.md:597`、`regional_visual_fusion/README.md`），新实验必须按新版本重新验证。

---

## 6. 风险与未核实项

1. **未复跑任何测试**：PR 声称的 292/312/351/363 项 CPU 测试、12 项相机、15 臂静态预览、VINO 固定变换原点契约等均按原文转述，待核实；本次仅静态核对提交/树/回执文件。
2. **执行快照与回执的对齐**：`source_snapshot=9c08646` 但 `lab_git=c0cdabe` 且工作区有改动（审计 P3-3）；12-11/12-13 回执没有逐项 `source_snapshot` 字段（只含 method/condition/status/artifacts 等），无法从回执 JSON 直接证明每个臂来自 `9c08646`；`redesign_20261213_reported.csv` 的"来源"列与 c13 文档说明是当前唯一线索。**待核实**：`c0cdabe` 与 9c08646 的差异是否被备份（brief 提到本地 11 个 unreachable commits 与 `.codex/worktrees/redesign-202612` 的 `6bb5182`；`c0cdabe` 不在镜像分支中，可能仅服务器侧）。
3. **`c17e194`**：GitHub 无此对象；74 项冻结视觉风险仍 pending/条件性；`validity.masked_visual_max` 的服务器 SHA 等价未被核销（r03 `claude_review`、c13 `EXPERIMENTS.md` 多处）。
4. **单 seed/短训/无多重比较校正**：r02/r03/redesign 的结论均为 seed 20261101、2/6/10 轮、无多重比较校正；审计 P3-2、精读报告 :295；2 轮差异不可用于淘汰机制（design README §2、`EXPERIMENTS.md:277-279`）。
5. **口径/归因矛盾**：region_point 非纯点（`RESEARCH_PLAN.md:597`）；多机制同时变化（P-Reject/P-Neighbor/P-Asym，`claude_review`）；`b3_freqfusion_pair_control` 不是官方 FreqFusion（审计 :55）；P1-1/P1-2 是 c13 README 与回执矛盾（精读报告 :269-270，非本 scope 分支但影响本 scope 资产在 c13 的呈现）。
6. **AGENTS/协议时效**：r01/r02/r03/redesign 的 AGENTS 早于 12-14 用户决定；main@`5e0092f` 的 AGENTS（131 行）包含较新的论文复现规则（源自 r03 `8bd1c49` 但已在 main 演进）。**不要用分支版覆盖 main**。
7. **未跟踪草稿**：redesign worktree 的 `AGENTS.new.md`、`EXPERIMENTS.yaml`、`scripts/check_manifest.py`、`scripts/run_all.py` 不在任何远端分支中（仅本地备份 `local-work`），`Claude方案评审_20261210.md` 记录其来源/边界问题；本报告未能核对其内容（不在 `refs/` 快照内）。
8. **PR #1 dirty、PR #2/#3 的 clean 仅相对链式 base**；PR #3 body 中"活动服务器通过原代码和队列继续执行"等状态描述是 12-06 时点，与后续 12-09/12-13 的 9c08646 批次不同，不可当作当前状态。
9. **CSV 中部分 `source_commit` 为聚合/区间/添加提交**（例如 grouped 行），已在 CSV 中标明；精确到单文件的添加提交可用 `scratch/codex-r03` 复算。

---

## 7. 建议的后续动作（供 lead/用户）

1. **先冻结证据**：确认 `archive/pre-cleanup-20261216/{codex/next-stage-code-dev-r01,codex/research-model-dev-r02,codex/claude-research-continuation-r03,codex/redesign-202612-implementation,codex/redesign-202612-mechanisms}` 标签与 bundle 完整可恢复；在用户确认最终远端仅 5 分支前，保留这 5 个远端分支不动。
2. **按 §5.2 生成资产抽取清单/patch**：优先 `camera_layout.py`+调用方、`anchorup.py`、`official_ptv3*.py`、`opr_*`、`claude_review_20261205.md`、`IMPLEMENTATION.md`、r04/VINO 文档/配置；由 lead 汇总到 `cleanup-staging/drafts/` 后再定新 main 的落点（`pointcloud_lab/` vs `experiments/`）。
3. **PR 处置**：待用户确认后，按 §5.1 关闭 PR #1/#2/#3 并写入 `docs/archive/PR_HISTORY.md`（含标题/链接/时间/关闭理由/替换 tag）；**当前不关闭**。
4. **待核实项**（建议下一轮）：`c0cdabe` 与 9c08646 的差异来源；`paired_bootstrap_scene_miou` 是否已接线；VINO/AB/r04 未跑四组是否仍需保留为"未执行"候选；r02/r03 资产在 c13 迁移版与旧版之间的差异是否需要逐项登记。
5. 若用户要把 archive 标签推到远端：需单独授权（本轮**未做任何远端写**）。

---

## 附录：本地产物
- `cleanup-staging/reports/codex-r03.md`（本报告）
- `cleanup-staging/reports/codex-r03-assets.csv`（44 行资产台账）
- `cleanup-staging/scratch/codex-r03/`：
  - `trees/{main,main360e7ec,main3efd466,mainab9f30e,codex20261213,r01,r02,r03,impl,mech,fulltraining,dsrefactor,gemini}.tree`（`git ls-tree -r`）
  - `r01_vs_main.ns`、`r02_vs_r01.ns`、`r03_vs_r02.ns`、`main_3efd466_to_ab9f30e.ns`、`shared_1209.ns`、`r03_own_paths.txt`
