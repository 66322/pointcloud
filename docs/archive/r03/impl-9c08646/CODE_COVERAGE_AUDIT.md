# 实验规划与代码覆盖审计

## r02 实施增量

新增纯点 B34、B33 的绝对／相对两臂，接通作者 AnchorUp、作者 FreqFusion 的深度边界保护、等容量 C0-PMM 对照和等容量有限视野传播三臂。用现有训练、评测和严格 checkpoint 接口展开，入口和唯一变量见[r02 路线](../../../CODE_IMPLEMENTATION_ROADMAP.md#r02-实际网络与执行入口)。现有 CSV 追加 r02 分组和展开节点，保持历史原件的 ID 与状态。r02 正式实测仍为空。

B33/B34 保留独立纯点路径，历史 DITR 融合结果各归原方法。AnchorUp 与 FreqFusion 均记录作者实现和后端资格。PMM 两臂等待真实 C0，传播共同九类 STF 迁移与原生 KITTI 19 类原点协议分开登记。 [跨库和资源状态](../../../CODE_IMPLEMENTATION_ROADMAP.md#实测代价及资源口径)

审计日期为 2026-12-03（北京时间）。源码基点为 GitHub `main` 的 `efdfb9a02cf235bb1c503f6b43d8b9c81dbdd677`。正式队列源码为 `515432451d4eba5c5e5e1a7a4e6df55680294c42`，最新稳定快照为 2026-12-03 10:23:06。两棵源码树以及各自的任务图分开核对。 [逐 ID 明细](../../../../records/analyses/experiment_code_coverage.csv) · [冻结快照](../../../../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/progress.json) · [实施路线图](../../../CODE_IMPLEMENTATION_ROADMAP.md)

## r01 代码与记录增量

PR #1 复核补充：动态视角合同接在使用 `UnifiedSample` 的自主 B、C、C-Fast、查询与 Late-Lite 路径。原生 DITR Control、Plan A0/A1、B17 等旧融合入口沿用各自已注册的数据合同。受控 `none` 保留原生槽和失效标记。合法路径的文件缺失、解码或权限错误向上报出，越界路径在自主 nuScenes 和原生读帧处拒绝。相机尺寸在几何变换及 ToTensor 之后采集，随实际 Collect/Collate 进入模型。对活动相机的非有限 RGB 或 encoder／恢复特征，在赋值之前报错。此检查提供输入边界隔离，CUDA AMP 下网络内部反向仍待验证。重叠投影下末相机赋值按实际张量顺序，有效均值使用对齐后的同一组相机时与顺序无关。物理邻接仍取 RING，相机名称选择和原始相机顺序分别使用名称与数据索引。旧 r01 的无效槽测试与本次新增的活动槽失败测试分别解释。

开发基点更新到 `3efd466a7484d3016c9fdb203aed752daebd48bb`。以现有 CSV 为逐项明细，对照最新配置、分支代码、规划编号和历史正式原件。重新离线展开两个 suite 的全部分组，Phase 4 为 33 组、858 个静态节点，Phase 5 为 54 组、1,383 个静态节点。两套 suite 的 2,241 个节点和 87 个分组均可按 ID 查到，冻结实际 695 个节点沿用原回执。旧 `implementation_status` 记录源码成熟度，以下 A–F 用于本轮综合验收。独立 PTv3 计划和相机实施项单列，沿用原静态清单。 [原始明细](../../../../records/analyses/experiment_code_coverage.csv)

| 审查范围 | 结论与入口 |
|---|---|
| 原生相机及自主模型 | E。`SensorProfile.camera_layout` 指定数据集、相机顺序、前视及标定来源。nuScenes 上游原生 tensor 顺序和物理环邻接各自定义，实际样本的相机顺序可由 info 验证。SemanticKITTI 为校正左彩色 `image_2`、逐序列 `calib.txt` 的 `P2/Tr`。SemanticSTF 为校正左相机 `CAM_FRONT`，使用左相机标定和车辆坐标变换树。 [布局](https://github.com/66322/pointcloud/blob/9c08646/pointcloud_lab/camera_layout.py) · [原生配置](../../../../pointcloud_lab/sensor_profile.py) |
| 相机与投影契约 | `UnifiedSample.projected_inputs` 沿用 `image[B,V,C,H,W]`、`image_coord[N,V,2]`、`image_mask[N,V]` 和 `unmix3d_offset/offset`。可选 `cam_valid_mask[B,V]` 与变换后未补齐的 `lab_image_sizes[B,V,2]`（H,W）。原生分辨率由数据读帧或标定提供，可异于网络尺寸。不同分辨率需先按共享张量画布整理，传入真实有效尺寸，或沿用 `proposal_data.prepare_frame(output_hw=...)` 同步缩放图像与投影。 |
| 缺图、无效值与计算 | 按相机名选择，保持原生槽位。单相机 clean 与只前视可等价，六路只前视继续登记原生六路。全部失效和整个模态未提供在元数据中区分，两者在自主模型走同权重的纯点旁路。按帧和视角过滤越界及非有限坐标，只编码有支持的相机槽，恢复原顺序后延用原视角赋值优先级。无效槽不参与编码和反向。显式磁盘缺文件仍由各数据读取器或资产盘点报错。动态选视角及数值清理的真实 CUDA/显存成本待测。 |
| 真实数据核对 | 本地从 SemanticSTF 原始压缩包用官方 val 名单读取雪天第一帧 `2018-02-04_11-20-41_00000`，单路 1024×1920，111,392 点，8,070 有效投影。与无图读取逐点核对坐标、标签及顺序一致。此证据覆盖读帧、原生标定、投影和张量合同。SemanticKITTI 本轮为码表、读帧入口和 CPU 夹具复核。两库 GPU 训练与评测仍待单独验收。 |
| 纯 PTv3 与 LitePT-S | 纯 PTv3 为 E，2/50 轮单臂均离线展开一训一评。LitePT-S 为 D，源码接口、适配和 CPU 替身已验证，目标 CUDA ABI 是具体阻塞。 [纯点核查](../../../PTV3_OFFICIAL_PARITY_AUDIT.md#r01-训练入口与依赖验收) |
| Plan A/B/C/C-Fast | A1 稀疏同步、B 同容量交互、C 末端视觉残差均为 E，C-Fast 受 LitePT-S ABI 限制为 D。完整 A2–A5、B 的跨阶段组合与 C 的 PMM 转移均保留设计状态 C。C0 冻结／联合入口已接父训练审计，等待匹配且完整的父权重回执。 |
| 跨库和独立分支 | `STAGE5-DS-SK` 有原生 19 类独立 CLI，`STAGE5-ARCH-STF` 有共同九类迁移入口。STF 原生 19 类训练、全跨库资格及共同训练按各自设计登记。独立 RGB 像素头有训练、评测、严格重载及 CPU 测试，缺原生标签及 S/14 资产，归 D。原 B28 真实骨干跳算归 B，固定权重原生语义头特征回放 `EXP-B28-FEATURE` 归 E。 |

## 本轮状态口径

| 状态 | 判定证据 |
|---|---|
| A | 模型／干预、数据和登记范围的训练、评测、配置均接通。CPU 专项或评测-only 的训练明确不适用。 |
| B | 只有局部实现或当前机制的训练／评测链路缺一环。单独配置、类定义、代理原型归到实际完成的范围。 |
| C | 只有设计或论文分析。引用成熟对照或作者公开成绩仍沿用候选的代码状态。 |
| D | 明确受外部数据、源码、权重、父回执或 CUDA ABI 限制，待就绪后复核实际代码完整性。 |
| E | 有对应代码和本地测试，新增运行路径尚无真实 GPU 验证。 |
| F | 严格对应 ID、条件和执行版本的正式项目训练或评测回执。家族、方法、阶段行仅链接其子项证据。 |

逐项查 `research_question`、`hypothesis_evidence`、`baseline`、`competing_methods`、模型文件与函数、训练／评测入口、配置、`test_file`、`resource_dependency`、`checkpoint`、`comparison_scope`、`runtime_status` 和 `evidence_file`。`registered_groups` 与 `parent_dependencies` 可回到配对和训练来源。唯一主变量以配置的配对和 `research_source` 对应协议为准，随对照一起变化的变量或未单列假设仍是待补字段。评测的历史输出或原件用 `evidence_file` 追溯；正式未派发项没有真实输出目录或 checkpoint，用[标准](../../../EXPERIMENT_IMPLEMENTATION_STANDARD.md#4-回执与复盘)登记将来的运行目录。B1–B37、C01–C42、P201–P248、STAGE1–STAGE7 均已按登记 ID 核对。B0 用现有 `BASE` 和冻结 `control` 子 ID 查历史基线，P01–P200 继续由两个文献索引管理。 [实验矩阵](../../../EXPERIMENT_MATRIX.md#问题到运行与证据的索引) · [文献总索引](../../../research/autonomous_baseline_202612/01_retrieval_progress_and_master_index.md) · [旧文献索引](../../../research/literature_202611/README.md)

下方表格保留旧审计列的原始用法。逐 ID 转读时，`implementation_status=A` 可形成 A，已有针对性的 CPU 测试且仍待 GPU 的可形成 E。旧 B 的外部依赖为 D，入口仍缺则为 B。旧 C 的局部代码为 B。旧 D 的候选设计为 C，明确外部前置项在各自子臂登记 D。仅 `evidence_grade=E` 且 `runtime_status=completed`、正式节点类型为 `train/eval`、原件确认一致的精确 ID 为 F。本快照有 71 个 F，26 个带证据标记的索引行仅指向受限的子项。待派发、失败、阻塞或 GPU 首步诊断仍按原件状态解释。

### 候选层逐项转读

- **B1–B37** 的已有核心沿用下方逐 B 行。B5 的外部骨干及 B22 的因果跟踪臂为 D，已有几何对照单列。B28 为 B，已接回放子臂为 E。以 `EXP-B-QUALITY`、`STAGE2-QUAL-01`、`STAGE2-FUS-01` 和 `STAGE2-VIEW-01` 分别查 B15/B17/B23 的等容量、质量、末端双专家和视角对照。B32 特征抽层有 E 类对照，原生独立 2D 是另一任务。
- **C01–C42** 对应候选机制逐行保留。C11 的深度近邻规则在现有代码可执行。C01 的 DINOv3、C03 的 LitePT-S、C05 的 Utonia 冻结探针、C06 的 NAF 上采样按各子臂的实现与资源状态查证。C01 的 INSID3 和其余设计中的作者机制按 C 管理，已有 B 系列代理依各自子任务登记，D 用于明确的外部前置项。 [C 系列对照与风险](../../../EXPERIMENT_MATRIX.md#c-系列逐项核查)
- **P201–P248** 的 48 项按已登记的迁移方案均为 C。有关权重或作者资源缺口按逐卡与对应 C/B 子臂查证。AnchorUp、HilDA、FuseAdapt 或 LitePT 等上游证据只能用于对应机制的参照。 [48 篇原卡](../../../research/autonomous_baseline_202612/01c_extended_cards_2025_2026_p201_plus.md) · [逐 P/C 复用关系](../../../research/autonomous_baseline_202612/15_incremental_evidence_20261203.md)
- **STAGE1–STAGE7** 的组级与任务级状态并存。STAGE1/2/4/5 已有下方所列组。STAGE3/6/7 的完整组合、真实腐败或多种子阶段尚为 C，已有控制和单机制仍使用项目实际 ID。KITTI CLI、STF 共同标签迁移、独立五十轮和 B28 采用独立入口。 [逐阶段入口](../../../NEXT_PHASE_EXECUTION_PLAN.md) · [路线与候选](../../../CODE_IMPLEMENTATION_ROADMAP.md)

本轮专项与全量 CPU 验证见[交接](../../../HANDOFF.md#2026-12-03-r01-相机适配与代码验收)。下文的测试计数用于对应历史源码快照。

## 2026-12-03 实施增量

- 现有 PTv3 真实单帧命令现在用独立协议。已接回滚动断点、严格重载和恢复后更新；可生成独立 50 轮计划。原静态配对不变。
- C0 外置父权重加入队列 ID、数据、seed、预算、实际更新、源码与原件哈希校验。训练入口绑定父证明，真实 GPU 待验。
- B28 新增 `EXP-B28-FEATURE` 分割头回放支线，已接真实模型评测入口和独立队列。稀疏骨干跳算仍是待实现项。
- 2D RGB 已有 `image_segmentation` 独立训练和原像素评测。冻结 DINOv2-S/14 与像素先验成对，现缺合格原生像素标签和 CUDA 结果。
- LitePT-S 通过作者固定源码和配置检查，训练不需要作者分割权重。FlashAttention、spconv、torch-scatter 与 PointROPE 的 H800 ABI 需回执。既有 A/B/C/C-Fast、图像和点云候选复用已有入口。

下表保留原审计快照的统计，后增的独立入口未计入原默认队列。 [完整执行入口](../../../NEXT_PHASE_EXECUTION_PLAN.md#本批新增训练和评测入口)

## 覆盖总表

| 统计层次 | 数量 | 代码成熟度或范围 |
|---|---:|---|
| Phase 4 冻结队列 | 695 | 全部有原队列 ID，进度取稳定快照 |
| 冻结源码默认离线展开 | 737 | 695 个实际 ID 全部在其中，42 个预览节点因冻结准备状态未入队 |
| 当前 Phase 4 默认 / 全组选取 | 797 / 858 | 全组 A 813、B 45，含冻结登记 695、开发版默认额外 102、全组再额外 61 |
| 当前 Phase 5 默认 / 全组选取 | 7 / 1,383 | 全组 A 1,297、B 86，19 GPU 诊断中含 10 项新增视觉数值首步对照 |
| 两套 suite 分组 | 87 | A 70、B 9、D 8，含资源门控的完整配对和未形成执行节点的组合 |
| 方法臂 | 285 | A 253、B 30、C 2，方法注册、分组注册和执行节点分层 |
| B1–B37 | 37 | A 34、B 2、C 1，状态对应行中的核心范围，分支变体可能同时包含其他状态 |
| C01–C42 | 42 | A 1、B 4、D 37，其局部对照常已有实现 |
| P201–P248 | 48 | D 48，作者方案或增量提案的本项目接入均待完成 |
| 其余阶段蓝图、专项、配置及历史锚点 | 192 | 含 STAGE1–7、四个 Plan、独立分支、迁移、Batch Size 与评测效率 |
| CSV 总行数 | **2,932** | 2,241 个两套 suite 静态执行 ID，加方法、分组、配置及交叉索引。各层级有重叠 |

A 表示登记范围的模型与训练、评测入口已接通，满足列出的运行条件后可执行。纯 CPU、固定权重或首步诊断的训练列注明适用范围。B 表示还需额外源码、权重、数据、ABI 或记录可审计的检查点。C 表示只找到局部模块、CPU 原型或受已知合同拦截的试验路径。D 表示观察到的是设计。E 单列为实测证据。它只给有已校验正式训练或评测原件的精确 ID，并可从家族行追溯。CPU 几何、真实 GPU 诊断、失败、运行中和历史转述各自保留类别。

CSV 用 `scope` 区分冻结任务、静态配置、方法臂和设计。用 `implementation_status` 选择 A/B/C/D，用 `runtime_status` 选择实际快照状态，用 `evidence_grade`、`checkpoint`、`evidence_file` 和 `formal_result` 查 E。每行列出所用模型类或函数、训练配置与入口、评测入口、测试及缺口，`parent_dependencies` 保留原依赖。训练行的评测入口列可列举前几个节点，余项用子任务的父 ID 查全。源码行号均指审计基点的 `main`。冻结实测只归属它的冻结执行版本。

## Phase 4 原队列及剩余任务

| 种类 | 完成 | 运行 | 等待 | 失败 | 阻塞 |
|---|---:|---:|---:|---:|---:|
| 正式训练 | 17 | 0 | 188 | 2 | 1 |
| 正式评测 | 54 | 2 | 379 | 0 | 3 |
| CPU 诊断 | 22 | 0 | 0 | 0 | 0 |
| 固定权重诊断评测 | 22 | 0 | 0 | 0 | 0 |
| GPU 诊断 | 5 | 0 | 0 | 0 | 0 |
| 合计 | **120** | **2** | **567** | **2** | **4** |

本快照的 **71 项 E** 为 17 个训练回执和 54 个正式评测回执。49 个完成的诊断另计。按现有证据索引重算，34 项差值通过配对条件核验，11 项已有结果尚缺匹配对照或可核验权重血缘。126 个终态记录逐项核对了 run ID、task ID、kind 和 status。运行中的两项是 `EXP-L2__seed_20261101_p_asym_only_front_left`（GPU 0）与 `EXP-L2__seed_20261101_p_asym_only_back_left`（GPU 1）。这些状态来自该次历史观察。 [原件和逐次回执](../../../../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/progress.json)

- Gate、Local Attention、Center Select 的十轮 clean 分别为 82.52%、82.42%、82.40%。各自结果使用相应冻结训练目录的 `model/model_last.pth`，匹配比较仍需核验协议、点序和初始化。 [Gate](../../../../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_gate_clean.json) · [Local Attention](../../../../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_local_attention_clean.json) · [Center Select](../../../../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_center_select_clean.json)
- 冻结 `valid_pool` 和 `valid_both` 两轮首步不有限，阻塞对应两项短训 clean 以及十轮 `valid_both` 训练和 clean。开发版有 scatter Max、首步实际输入指纹和有效更新检查，CUDA 对照仍待证。 [原失败与依赖](../../../../records/experiments/phase4_full_20261130_r01/README.md) · [诊断方案](../../../PROPOSAL_RUNBOOK.md#有效池化首步诊断)
- 冻结源码预览比实际登记多出的 42 个 ID，按生成组为 POINT-FM 14、UP-S14 8、IMG 6、BACKBONE 6、WEATHER 5、VFM 2、OVERLAP 1。分别对应授权权重/源码、模型 ABI、天气数据或历史预测门。已登记的 695 个 ID 延续原代码。main 其余节点保留静态身份。 [冻结资源选择](../../../../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/progress.json)

## 代码追踪和实质缺口

1. **派发至实际入口**。从 `phase4_campaign.expand` 重建两套全组清单。逐项调用 `phase4_campaign.command`、检查 `train`、`evaluate`、`diagnostic_campaign`、`view_coverage` 与 `het_coverage` 的参数定义，并核对点专用、命名视图、原生天气、proposal 及诊断时序约束。两套配置分别展开 243 / 226 个正式训练，560 / 1,119 个正式评测，55 / 38 个诊断。在本轮核对的生成节点中，未发现未注册命令参数、缺失的显式父节点、已编译训练缺后续评测、或命名条件触发可静态判明的评测拒绝。检查范围是命令、配置和可见守卫，真实 CUDA 行为由回执判定。 [计划编译与命令](../../../../pointcloud_lab/phase4_campaign.py#L29) · [训练方法校验](../../../../pointcloud_lab/training_protocol.py) · [评测守卫](../../../../pointcloud_lab/evaluate.py#L175)
2. **发现两种不可执行的历史时序模型名**。`b21_ema_memory`、`b21_lact_4d_memory` 留在方法名空间，`validate_protocol` 和 `install_treatment` 明确拒绝。 `CausalTemporalMemory` 和 B28 的 `CausalSpatialCache` 有 CPU 测试，尚未接到对应真实训练/缓存跳算路径。真正已接的是上一关键帧的读取、固定几何与 `OrderedScoreMemory` 的逐帧分数融合。另一对旧方法 `center_weighted`、`local_average` 可通过旧 `multi_route_queue`，不在两套当前 suite 中。 [方法登记](../../../../pointcloud_lab/phase4_methods.py#L125) · [时序原型](../../../../pointcloud_lab/temporal_memory.py) · [有序预测](../../../../pointcloud_lab/ordered_memory.py) · [旧队列](../../../../configs/training/multi_route_queue.json)
3. **外部 C0 依赖不在队列图上**。`STAGE2-C-TRANSFER` 的 `deps=[]`，由 `autonomy_c0_pt_run` 指向已完成的 `b9_fresh_lidar`。当前检查终态、方法、权重文件、点路径和头的键与严格加载。现已通过 `point_lineage.validate_c0` 校验训练划分、seed、预算、输入合同与源码血缘。两臂绑定同一已证明的外置父任务和最终权重。 [配置](../../../../configs/training/phase5_heterogeneous_suite.json) · [资源门](../../../../pointcloud_lab/phase4_campaign.py#L261) · [权重入口](../../../../pointcloud_lab/autonomous.py#L225)
4. **代码代理与独立研究分开**。Depth-Splat/B14 是项目光轴规则与拒配策略，B7 的 FRNet 是局部 1×3 适配，B27 为网格区域，B15 的证据/质量、B18 的 MoFe 及 C 的缺图 CE 都有各自控制。项目没有用这些分支宣称完成 SEA-RAFT、FRNet、SPCNet/EZ-SP、原 D-DITR、CoRiM、AMD/MCRM 或 DAPL 分箱。官方 AnyUp、S14、DiveUp、NAF、Rein、FreqFusion、LitePT、Pointcept 探针以及 VFM 入口按各自 pin 和权重登记。 [采样安装](../../../../pointcloud_lab/phase4_hooks.py#L288) · [骨干与作者资源](../../../../pointcloud_lab/phase4_methods.py#L150) · [原型与区域传播](../../../../pointcloud_lab/propagation.py)
5. **独立图像、点云和融合的完成程度不同**。 `b9_fresh_lidar` 训练和推理只将点字段交给骨干，构建外壳和项目预检仍依赖兼容 DITR。纯 LitePT-S 另需官方源码及 CUDA ABI。有视觉辅助的点级监督、图像特征调试和末端视觉专家可执行，独立 2D 语义头、像素损失和原分辨率评测已接通，尚缺登记的合格原生像素标签。跨模态融合可单独研究，不因纯图像缺口推迟各自的同项目控制。 [纯点及蒸馏路径](../../../../pointcloud_lab/phase4_multimodal.py#L192) · [视觉辅助](../../../../pointcloud_lab/unimodal.py) · [自主结构](../../../../pointcloud_lab/autonomous.py)
6. **共享节点与权重复用已经存在**。Phase 4 有 24 个静态 ID 属于多组，补足 49 个组成员关系。Phase 5 为 384 个和 667 个。`STAGE4-ARCH-CORE` 的 24 个节点全部属于 MVP。两套当前计划以及冻结计划的重复预算核对使用真实 ID、初始化、覆盖/TTA、前序权重和原点顺序。正式旧十轮 DITR、Mean、dropout 及固定权重反事实可以在协议相同处复用。同名 `Control`、同一方法类或同一候选文献不能单独证明重复。 [归并与复用实现](../../../../pointcloud_lab/phase4_campaign.py) · [预算和血缘核查](../../../../pointcloud_lab/receipt_index.py)
7. **评测效率要按实际合同验收**。双卡维护专项的 6 个条件分出 60 个初筛请求。34 个请求在当前固定模型合同下标为 C，其中 30 个合批请求受评测态序列随机排列限制，4 个跳相机请求未接同一图合同。见 CSV 每臂状态，后续只由已验证单项晋级。Batch Size 专项使用前序批次终态门槛，评测效率专项使用授权维护排空门槛。前者 6/8/12/16/18/24 仅为候选，真实吞吐、显存及同轮数精度仍缺新原件。 [评测效率代码](../../../../pointcloud_lab/eval_study_worker.py#L22) · [评测运行手册](../../../EVAL_STUDY_RUNBOOK.md) · [Batch Size 入口](../../../../pointcloud_lab/batch_study.py)

## B1–B37 实现定位

下表为可运行核心、原型及具体缺口。每一方法的实际配置、训练／评测入口、测试、资源键和证据在 CSV 中按同 ID 可筛选。

| 编号 | 研究机制 | 主要源码符号 | 状态 | 关键缺口或边界 |
|---|---|---|:---:|---|
| B1 | 图像特征上采样与局部成像 | `phase4_hooks.install_phase4_treatment`, `image_branch.ImageFeatureUpsampler`, `image_branch.load_anyup` [phase4_hooks.py](../../../../pointcloud_lab/phase4_hooks.py) · [image_branch.py](../../../../pointcloud_lab/image_branch.py) | A | 作者权重与 ABI 分开审计。NAF/DiveUp/S14 与 ViT-L 的项目预算各用匹配对照 |
| B2 | 图像层与位置偏差去噪 | `phase4_hooks.install_phase4_treatment`, `image_branch.install_backbone_image_treatment`, `image_branch.PositionalArtifactField` [phase4_hooks.py](../../../../pointcloud_lab/phase4_hooks.py) · [image_branch.py](../../../../pointcloud_lab/image_branch.py) | A | 代码含位置场/谱降噪等代理，SINDER、DVT、INSID3 作者流程仍未接通 |
| B3 | 多尺度及高低频融合 | `phase4_hooks.install_phase4_treatment`, `image_branch.FrequencyDetailEnhancer`, `image_branch.load_freqfusion` [phase4_hooks.py](../../../../pointcloud_lab/phase4_hooks.py) · [image_branch.py](../../../../pointcloud_lab/image_branch.py) | A | 先用同尺度低/高带控制，官方 CARAFE 真 CUDA 反向再比较 |
| B4 | 视觉适配与参数微调 | `phase4_hooks.install_phase4_treatment`, `image_branch.VisualAdapterSuite`, `image_branch.install_backbone_image_treatment` [phase4_hooks.py](../../../../pointcloud_lab/phase4_hooks.py) · [image_branch.py](../../../../pointcloud_lab/image_branch.py) | A | 检查官方 Rein 及实际 RGB 语义迁移。独立 2D 训练另设 |
| B5 | 视觉基础骨干替换 | `phase4_hooks.install_phase4_treatment`, `phase4_data.configure_phase4_data`, `image_branch.load_dinov3` [phase4_hooks.py](../../../../pointcloud_lab/phase4_hooks.py) · [phase4_data.py](../../../../pointcloud_lab/phase4_data.py) | B | DINOv3 授权权重、官方代码、patch 网格及 GPU 兼容仍待回执 |
| B6 | 点邻域、序列窗口与状态空间 | `phase4_hooks.install_phase4_treatment`, `point_branch.ExactGeometryPropagation`, `serialized_ssm.install_serialized_ssm` [phase4_hooks.py](../../../../pointcloud_lab/phase4_hooks.py) · [point_branch.py](../../../../pointcloud_lab/point_branch.py) | A | 本项目截断对角 SSM 与同帧快权值代理。不能写为 LaCT 时序训练 |
| B7 | 点特征、环号和尺度 | `phase4_hooks.install_phase4_treatment`, `point_branch.SparseGeometryEnhancer`, `phase4_data.PointMetadataReader` [phase4_hooks.py](../../../../pointcloud_lab/phase4_hooks.py) · [point_branch.py](../../../../pointcloud_lab/point_branch.py) | A | 核对原始 ring、真实角度和点顺序。FRNet 是局部 1×3 移植 |
| B8 | 纯点/融合骨干与预训练 | `phase4_multimodal.install_multimodal`, `phase4_data.configure_phase4_data`, `autonomous.install_autonomous` [phase4_multimodal.py](../../../../pointcloud_lab/phase4_multimodal.py) · [phase4_data.py](../../../../pointcloud_lab/phase4_data.py) | A | 固定 LitePT-S 算子与 Pointcept 探针 ABI。匹配从零/预训练及 2/50 轮 |
| B9 | 注入位置及纯点路径 | `phase4_multimodal.install_position_matched_fusion`, `phase4_multimodal.install_multimodal`, `phase4_data.configure_phase4_data` [phase4_multimodal.py](../../../../pointcloud_lab/phase4_multimodal.py) · [phase4_data.py](../../../../pointcloud_lab/phase4_data.py) | A | D0 是固定权重诊断。A1 稀疏同步、注入位置和纯点配对独立验证 |
| B10 | 两模态互补、共享/私有 | `phase4_multimodal.install_multimodal` [phase4_multimodal.py](../../../../pointcloud_lab/phase4_multimodal.py) | A | 同宽度、同辅助头监督预算。独立 2D 标签协议未配置 |
| B11 | 视觉反事实与融合依赖 | `diagnostic_campaign.split_scenes`, `diagnostic_campaign.run_cpu`, `diagnostics_suite.install_stagewise_injection` [diagnostic_campaign.py](../../../../pointcloud_lab/diagnostic_campaign.py) · [diagnostics_suite.py](../../../../pointcloud_lab/diagnostics_suite.py) | A | 仅输入干预。无新训练机制，不能推出因果互补收益 |
| B12 | 点像素对应及外参纠偏 | `training_models.install_treatment`, `training_models.AssignmentPolicy`, `interventions.assign_variant` [training_models.py](../../../../pointcloud_lab/training_models.py) · [interventions.py](../../../../pointcloud_lab/interventions.py) | A | b12_dynamic main 修补需真 CUDA。合成 SE(3) 与实车外参扰动分列 |
| B13 | 遮挡防穿透与深度支持 | `phase4_sampling.CorrespondenceAssignment`, `phase4_data.BuildRawDepthBuffer`, `phase4_sampling.adaptive_depth_surface` [phase4_sampling.py](../../../../pointcloud_lab/phase4_sampling.py) · [phase4_data.py](../../../../pointcloud_lab/phase4_data.py) | A | 当前项目光轴深度规则。无实车深度真值及薄物遮挡独立回执 |
| B14 | 对应不确定性及拒配 | `phase4_sampling.CorrespondenceAssignment` [phase4_sampling.py](../../../../pointcloud_lab/phase4_sampling.py) | A | SEA-RAFT 风格双 Laplace 为本项目拒配代理。非原作者流网络 |
| B15 | 模态质量、证据及互补 | `training_models.install_treatment`, `training_models.FusionGate`, `phase4_multimodal.install_multimodal` [training_models.py](../../../../pointcloud_lab/training_models.py) · [phase4_multimodal.py](../../../../pointcloud_lab/phase4_multimodal.py) | A | 首轮证据为 gate。作者 QMF/PDF/CoRiM 及真实天气需独立验证 |
| B16 | 多模态梯度冲突 | `phase4_multimodal.install_multimodal`, `modality_sam.backward_sam` [phase4_multimodal.py](../../../../pointcloud_lab/phase4_multimodal.py) · [modality_sam.py](../../../../pointcloud_lab/modality_sam.py) | A | 接通训练更新。真实 AMP、梯度回放与成功更新仍待回执 |
| B17 | 交互方向及冲突处理 | `phase4_multimodal.install_multimodal`, `quality_missing.TrueBidirectionalInteraction` [phase4_multimodal.py](../../../../pointcloud_lab/phase4_multimodal.py) · [quality_missing.py](../../../../pointcloud_lab/quality_missing.py) | A | 现有单向/双向共享适配。两分支末端不等同原作循环交互 |
| B18 | 模态缺失训练与旁路 | `training_models.install_treatment`, `training_models.AssignmentPolicy`, `interventions.assign_variant` [training_models.py](../../../../pointcloud_lab/training_models.py) · [interventions.py](../../../../pointcloud_lab/interventions.py) | A | 已有四种缺失设置正式结果。AMD/MCRM 的实例/错点机制待适配 |
| B19 | 冻结教师与纯点蒸馏 | `phase4_multimodal.install_multimodal`, `phase4_data.configure_phase4_data` [phase4_multimodal.py](../../../../pointcloud_lab/phase4_multimodal.py) · [phase4_data.py](../../../../pointcloud_lab/phase4_data.py) | A | 完整 D-DITR 作者蒸馏与 TSA/多层教师未接。核对同初始化和训练覆盖 |
| B20 | 条件置信校准 | `diagnostic_campaign.split_scenes`, `diagnostic_campaign.run_cpu`, `calibration.export_tta` [diagnostic_campaign.py](../../../../pointcloud_lab/diagnostic_campaign.py) · [calibration.py](../../../../pointcloud_lab/calibration.py) | A | 置信校准属于留出诊断。不计为分割涨点 |
| B21 | 因果历史与跨帧支持 | `view_coverage.main`, `ordered_memory.ordered_scene_tokens`, `ordered_memory.OrderedScoreMemory` [view_coverage.py](../../../../pointcloud_lab/view_coverage.py) · [ordered_memory.py](../../../../pointcloud_lab/ordered_memory.py) | A | 历史原型和 LaCT 的训练时序尚未接。同帧及分数级结果须分列 |
| B22 | 真实运动补偿与静态门 | `ordered_memory.ordered_scene_tokens`, `ordered_memory.OrderedScoreMemory`, `ordered_memory.evaluate` [ordered_memory.py](../../../../pointcloud_lab/ordered_memory.py) · [tracked_motion.py](../../../../pointcloud_lab/tracked_motion.py) | B | 真实运动臂需因果跟踪文件。硬类别和静态代理不能替代轨迹验证 |
| B23 | 多路相机评分与融合 | `training_models.install_treatment`, `training_models.AssignmentPolicy`, `interventions.assign_variant` [training_models.py](../../../../pointcloud_lab/training_models.py) · [interventions.py](../../../../pointcloud_lab/interventions.py) | A | 相同 Mean 或已有同条件评测直接复用。先核对隔离投影与权重 |
| B24 | 长尾、边界及真实实例大小 | `phase4_hooks.install_phase4_treatment`, `extensions_b23_b25.LongTailSmallObjectLoss`, `instance_audit.audit` [phase4_hooks.py](../../../../pointcloud_lab/phase4_hooks.py) · [extensions_b23_b25.py](../../../../pointcloud_lab/extensions_b23_b25.py) | A | 真实框用于评测分层。b24_small_boost 是类别代理，缺按实例大小训练权重 |
| B25 | 有效视觉池化/投影遮罩 | `validity.install_visual_pool`, `validity.validity_pool_forward`, `validity.validity_unpool_forward` [validity.py](../../../../pointcloud_lab/validity.py) · [phase4_hooks.py](../../../../pointcloud_lab/phase4_hooks.py) | A | 冻结两失败/四阻塞仍在。scatter 修复 CUDA/AMP、valid_both 的整层 BN 影响待验 |
| B26 | 视觉读图与投影效率 | `phase4_hooks.install_phase4_treatment`, `image_branch.local_hires_tokens`, `autonomous.install_autonomous` [phase4_hooks.py](../../../../pointcloud_lab/phase4_hooks.py) · [image_branch.py](../../../../pointcloud_lab/image_branch.py) | A | 目前主要是采样和 ROI 路径。稀疏采样不保证 DINO/H2D 调用减少 |
| B27 | 网格区域/可学习超点传播 | `propagation.install_decoder_propagation`, `propagation.RegionPropagation`, `phase4_multimodal.install_backbone_comparison` [propagation.py](../../../../pointcloud_lab/propagation.py) · [phase4_multimodal.py](../../../../pointcloud_lab/phase4_multimodal.py) | A | 网格区域可运行，SPCNet/EZ-SP 的作者超点与无 RGB 适配待做 |
| B28 | 空间缓存与真实跳算 | `temporal_memory.CausalSpatialCache` [temporal_memory.py](../../../../pointcloud_lab/temporal_memory.py) | C | 分割头特征回放已连到真实 DITR 和独立有序入口，已做 CPU 验证。骨干跳算仍待实现 |
| B29 | 缺失视觉短路 | `inference_profile.deploy_path`, `inference_profile.DeploymentDataset`, `inference_profile.run_profile` [inference_profile.py](../../../../pointcloud_lab/inference_profile.py) | A | 可运行的固定策略部署分析。学习式短路与真拔设备测试未实现 |
| B30 | 边界门与固定 K | `propagation.install_decoder_propagation`, `propagation.BoundaryKPropagation` [propagation.py](../../../../pointcloud_lab/propagation.py) | A | 先固定 K/访问点数，真实 CUDA/点序/跨界误伤待验 |
| B31 | 全局和在线原型拒配 | `propagation.install_decoder_propagation`, `propagation.PrototypeCandidatePropagation`, `propagation.PrototypePropagation` [propagation.py](../../../../pointcloud_lab/propagation.py) | A | 全局、在线和在线 Top-K 已接。动态距离分箱/新内存预算另做 |
| B32 | 图像层路由与分层辅助 | `unimodal.install_unimodal`, `unimodal.install_layers`, `unimodal.install_stage_heads` [unimodal.py](../../../../pointcloud_lab/unimodal.py) | A | 是图像特征层路由和点级监督。独立原生图像训练尚无 |
| B33 | 点几何与支持池化 | `unimodal.install_unimodal`, `unimodal.install_point_detail`, `validity.install_visual_pool` [unimodal.py](../../../../pointcloud_lab/unimodal.py) · [validity.py](../../../../pointcloud_lab/validity.py) | A | 区分纯点与视觉有效汇聚、无命中、BN 隔离等处理 |
| B34 | 边界对比与噪声 | `unimodal.install_unimodal`, `unimodal.install_point_detail` [unimodal.py](../../../../pointcloud_lab/unimodal.py) | A | CBL 型适配和噪声控制已接，作者完整频率/距离方法待实现 |
| B35 | 模态质量恢复/算子裁剪 | `visual_restoration.install_restoration` [visual_restoration.py](../../../../pointcloud_lab/visual_restoration.py) | A | 恢复以合成监督和固定条件为主。真实天气与相机短路分开 |
| B36 | 历史写入准入与静态兼容 | `ordered_memory.ordered_scene_tokens`, `ordered_memory.OrderedScoreMemory`, `ordered_memory.evaluate` [ordered_memory.py](../../../../pointcloud_lab/ordered_memory.py) · [phase4_data.py](../../../../pointcloud_lab/phase4_data.py) | A | 已接预测层时间门。显式遮挡、轨迹真实度及学习写入分别核验 |
| B37 | 负类/距离/区域/可靠原型 | `propagation.install_decoder_propagation`, `propagation.PrototypeCandidatePropagation` [propagation.py](../../../../pointcloud_lab/propagation.py) | A | 独立复用 B31 Top3 父臂。未实现独立 DAPL 可学习距离分箱 |

## C、P 与分阶段规划

C01、C03、C05、C06 的直接路径为 B，其中 C01 的 DINOv3 路与 INSID3 消偏分开。C11 的项目固定和自适应光轴深度对照为 A。其余 37 项中，C14/C16/C18/C22/C25/C26 已有测试可用的局部对照，但其新机制与完整方案仍为 D。C27–C42 的 MixPT/PhasorPT、Zipf、HilDA、AnchorUp、PMM、动态门等各自按设计或作者资源准备登记。P201–P248 每篇的研究题、技术策略、互补局限、资源与本项目对照均逐行保留，原作者评测指标不升级为项目实测。 [原 C 候选矩阵](../../../EXPERIMENT_MATRIX.md#c-系列逐项核查) · [P201–P248 逐篇卡片](../../../research/autonomous_baseline_202612/01c_extended_cards_2025_2026_p201_plus.md) · [增量技术对应关系](../../../research/autonomous_baseline_202612/15_incremental_evidence_20261203.md)

| 阶段 | 已接通的登记范围 | 蓝图尚需实现或对齐编号 |
|---|---|---|
| STAGE1 | DIAG-04、DIAG-05、DIAG-05-VISUAL、A-SYNC | DIAG-01/02/03 是对 D0/D2/D4 的规划映射，没有同名派发 ID |
| STAGE2 | PT-01/02、PT-01-FULL、PT-POOL、IMG-01/02/03、FUS-01、C-TRANSFER、VIEW/CORR/QUAL/DIST/MISS/PROP | DATA-01 同步增强无入口。IMG/PT/FUS 无后缀短写是范围标签 |
| STAGE3 | 单机制对照可复用 | IMG-COMB、FUS-COMB、PLAN-C-COMB 未编译为运行任务 |
| STAGE4 | ARCH-MVP、CORE、TTA | BASE-01–05 无同名组。BASE-01 可映射纯点真实配对，其余完整增强、双专家和室外新骨干分开登记 |
| STAGE5 | ARCH-STF、COV-CURVE、COV-C1。SemanticKITTI 有原生独立 CLI | DS-SK 是独立入口映射。DS-WOD、DS-SNPP、MULTI-JOINT 无完整原生协议。ZERO-STF 的完整跨域/测试协议超出当前共同九类 val |
| STAGE6 | 已有局部遮挡、缺相机、暗化与 SE(3) 合成对照 | ROBO-CORR、MISS-MATRIX、EXTRAP-ERR、ONLINE-TTT 无完整运行配置 |
| STAGE7 | 单种子结果、旧几何与分数时序有独立证据 | SEED-MULTI、ABL-FULL、TEMP-OPT 尚无可执行完整计划 |

| 自主或独立路线 | 当前成熟度 | 已接实现与范围 |
|---|:---:|---|
| Plan A | A | A0 原 DITR 可复用，A1 `install_sparse_unpool_sync` 已接，完整 A2–A5 组合设计独立 |
| Plan B | A | `DualExpert` 与共享/单向/双向/detach。完整跨阶段 DA-FSS/CoRiM 蓝图未接 |
| Plan C | A | `install_autonomous` 的独立点头与条件视觉残差，选择从零、C0 转移、保护或缺失策略。完整 ConD/CBC-SLP 未接 |
| Plan C-Fast | B | 同规则的 C 搭配官方 LitePT-S。VaViT-B/BEV 原生版尚为设计 |
| 原生独立图像 | B | `image_segmentation` 已接冻结 DINOv2-S/14、独立像素头/损失和原像素评测。原生标签、作者编码器权重及 CUDA 验证待齐 |
| 独立纯点 | A / B | PTv3 从零入口为 A。LitePT-S 为 B。官方从零、公开预训探针、DITR 继承和图像蒸馏是不同初始化 |
| 跨数据集 | A–D | nuScenes 主基准 A。SemanticKITTI 原生 CLI 和 SemanticSTF 共同九类需完整数据/权重/CUDA（B）。Waymo、ScanNet200/++、多库联合训练为 D |
| 模态缺失、质量和时间 | A–D | 已接 fixed/random/0 相机、投影位置、暗化、分层和预测分数层历史。物理多传感破坏、时序训练缓存和新质量作者方案各自保持待补 |

[阶段规划](../../../research/autonomous_baseline_202612/11_phased_experiment_master_plan.md) · [自主蓝图及实接范围](../../../research/autonomous_baseline_202612/13_execution_and_resources_20261202.md) · [异构协议](../../../research/sensor_heterogeneity_202611/PHASE5.md)

## 本地验收与边界

在 Windows CPU、不可见 CUDA 的本地环境执行现有 `python -m unittest discover -s tests -v`，共 272 项，264 通过、8 按平台或可选作者资源跳过。跳过包含真实 Linux flock/子进程和内核 pidfd 检查，以及可选作者模型或固定上游测试环境。CSV 的测试列指相关方法、模块或入口的可定位测试。家族级合成夹具不代表每个真实训练组合均有单独真帧测试。审计同时复核了 32 份训练/调度 JSON。未访问服务器、未开维护、未运行新 CUDA 任务，未修改实验实现、冻结队列或历史原件。
