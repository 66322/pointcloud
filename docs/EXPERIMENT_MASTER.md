# 点云与图像语义分割实验总表

## 科研阅读入口（按研究问题查实验）

12 月 9 日新上传的 80 项终态结果补齐 L2 Control 的多项退化、P-Prior 单路与三路、ImgDepth 偏移，以及匹配残差注入位置等比较。已有结果优先复用，视觉安慰剂、同域独立计票与自主残差的下一步使用严格匹配对照。 [最新科学分析](../records/analyses/phase4_research_20261209.md) · [实际代码与实验](research/redesign_202612/IMPLEMENTATION.md)

CORE-IMAGE（视觉表达）、CORE-POINT（三维表达）、CORE-ALIGN（二维到三维关联）、CORE-FUSION（结构及信息交互）为四个同级主问题。把现有结果继续按实际对照阅读；旧 F/A/Q/M 等保留作索引。决定下一步先看各分支直接对照、正常精度及计算代价，低覆盖、降质、时序及迁移各按其可回答的问题部署。 [研究投入盘点](EXPERIMENT_MATRIX.md#四个核心方向的科研投入) · [A–C 真实任务计划](NEXT_PHASE_EXECUTION_PLAN.md#四个核心方向与-abc-执行池)

12 月 6 日 16:24 用户报告已恢复 Phase 4，16:32 L2 Control 和整图 518 分别为 380/9,376、240/9,376 步。518 已执行实际优化器更新，DINO 冻结且在 eval。两者稳态约 0.484、0.727 s/step，约 50% 差异包含训练协议差异。分辨率的直接比较使用共享 screen Control。运行观察不进入下表的终态指标。 [运行观察](../records/experiments/phase4_full_20261130_r01/receipts/recovery_20261206.reported.json) · [当前候选池](NEXT_PHASE_EXECUTION_PLAN.md#四个核心方向与-abc-执行池)

最近原始回执为 main `ab9f30e`，北京时间 2026-12-06 15:35:59 连续窗口、15:35:51 冻结 Phase 4。以下按问题组织实际研究证据，同一任务跨主题引用不重复计数。 [窗口原始回执](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/progress.json)

| 研究方向 | 做了什么 / 直接对照 | 代表结果（mIoU%，不同协议分账） | 分析与下一步 | 完整记录 |
|---|---|---|---|---|
| 基线复现 | DITR；PTv3 作者权重及单 H800 从零 50 轮 | DITR 82.48；PTv3 官方十 TTA 80.31/80.62；自训训练期 5 cm 验证 78.17 | 完整复现结束；只在确需统一协议参照时考虑同自训权重完整分片 × 单恒等 | [连续窗口](../records/experiments/continuous_r01_window/README.md)、[DITR](../records/experiments/view_assignment_fullval_20261101_r02/README.md) |
| 多视角融合 | 同权重last/first/mean，微调均值及中心选择 | 同权重82.48/82.55/82.64；历史两轮82.20→82.47；十轮82.58→82.70 | 小幅正向，核查重叠点与计算代价 | [原权重](../records/experiments/view_assignment_fullval_20261101_r02/README.md)、[早期多路线](../records/experiments/multi_route_20261101_r01/README.md)、[Phase4](../records/experiments/phase4_full_20261130_r01/README.md) |
| 图像特征与取样 | 历史取样及新两轮 2× 线性／双路线性对照 | 2× 线性六路 −0.091 pp，固定前视 +0.829 pp；正常边界和小目标变化小 | 先检验实际输入 518、局部高分辨率和 RGB 细节预算；AnchorUp/FreqFusion 本体待资源与 CUDA 资格 | [新窗口](../records/experiments/continuous_r01_window/README.md#36-视觉上采样标尺) · [历史取样](../records/experiments/multi_route_20261101_r01/README.md) |
| 点云几何与边界 | 随机纯点、B33绝对、相对、B34边界 | 两轮62.99/63.25/62.89/63.04 | Absolute+0.26pp；单种子，B34代价高，待专项分层 | [连续窗口](../records/experiments/continuous_r01_window/README.md) |
| 跨模态对应 | L2 Center/Offset/Geom/ImgDepth | 两轮77.3772/78.3921/78.7109/78.7564；Offset±3°比Center约+1.39/+1.41pp | Offset保留；Geom额外相对抗扰动未证实；ImgDepth补扰动 | [L2](../records/analyses/phase4_l2_review_20261204.md)、[补充](../records/analyses/phase4_l2_followup_20261204.md) |
| 模态质量与交互 | Oneway/Asym，暗化、模糊、稀疏等 | clean79.0943→79.2491；五条件差约0.14–0.16pp | 未见明显额外抗退化优势；保留独立门控和质量分解 | [L2](../records/analyses/phase4_l2_review_20261204.md) |
| 缺图训练 | Control及相机dropout | 十轮uniform：6路82.58→82.03，0路37.27→73.29；历史2轮3路60.79→73.13 | 鲁棒性收益及正常精度代价；匹配纯点比较仍需充分训练 | [Phase4](../records/experiments/phase4_full_20261130_r01/README.md)、[早期缺失](../records/experiments/multi_route_20261101_r01/README.md) |
| 蒸馏与后备 | Asym/Distill，Prior待 | none67.3632/67.2923；中远距约+1.81pp | 非直接对照，不能归因蒸馏，补Prior | [L2补充](../records/analyses/phase4_l2_followup_20261204.md) |
| 自主网络 | A/B 共用两轮预算，C 传播臂固定前视训练 | A/B 六路 79.43/74.06，前视 39.38/53.06、无图 30.20/49.46，纯点 62.99 | 比较共同训练条件的 A/B/C，先用 C0 血缘、点头辅助监督和同结构相机故障增强核对后备路径 | [A/B、开销与分层](../records/experiments/continuous_r01_window/README.md#34-ab-正常精度纯点路径与输入开销) |
| 注入层级与传播 | D0 24 帧同权重层级干预；C 多级训练后的局部传播对照 | D0 编号 0 为最粗 `dec3`，与重训比较分账。可靠传播独立训练六路 +0.5116 pp，同权重净正确点 −15,294 | 优先匹配 encoder/decoder 重训与粗细单层干预，传播按受益/伤害、类别、距离及开销检验 | [Phase 4](../records/experiments/phase4_full_20261130_r01/README.md) · [传播](../records/experiments/continuous_r01_window/README.md#35-c-视觉传播的两类比较) |
| 多数据集与布局 | SemanticKITTI首帧、SemanticSTF 250帧几何覆盖 | 原始点16.18%（SK单帧）、7.91%（STF），不是分割分数 | 输入契约已验证，正式跨库训评待 | [SK](../records/experiments/het_p2_sk_native_frame08_20261201/README.md)、[STF](../records/experiments/het_d1_semanticstf_val_20261201/README.md) |
| 数值与效率 | 旧 CSR、五对视觉数值诊断与有效 AMP | 旧 CSR 两项非有限；4 对代表覆盖通过；B23 Attention 两项完成而覆盖不足 | 74 个风险任务以源码与数据为凭逐项审查；训练评测开销和计算访次分账 | [连续窗口](../records/experiments/continuous_r01_window/README.md) · [风险表](../records/analyses/phase4_invalid_visual_risk_20261203.md) |

### 尚未完成（不计作已验证成果）

Phase 4 完成 163/695（23 训、91 评、49 诊断），526 待、2 失败、4 阻塞。连续窗口 56 完成、2 失败。按用户实时回传，优先池 105 项由独立恢复控制器执行。Phase 5 常规阶段尚无启动回执。 [冻结回执](../records/server_uploads/phase4_full_20261130_r01/20261206_073551_472107_UTC/progress.json) · [检查点和优先候选](NEXT_PHASE_EXECUTION_PLAN.md#2026-12-06-恢复后的执行顺序)

[Draft PR3 0d7f779](https://github.com/66322/pointcloud/tree/0d7f77938b5e2880e520d4957b375d52bc5b6e73) r03/r04去重21训98评，VINO6训12评，代码及CPU资格不等于正式H800结果；[开发矩阵](https://github.com/66322/pointcloud/blob/0d7f77938b5e2880e520d4957b375d52bc5b6e73/docs/EXPERIMENT_MATRIX.md)。

已登记 AB 合并去重，八个历史训练父臂需复用，只在原优先池自然停点和获批后接续。区域对应与 VINO 同构微调已通过本地接口检查，分别待真帧首步与正式结果。 [执行矩阵](EXPERIMENT_MATRIX.md#区域对应与项目-vino-微调) · [AB 准入](CONTINUOUS_CAMPAIGN_RUNBOOK.md#优先池自然停点的独立接续)

### 更新规则

本主题索引维护当前有效代表结果、限制、具体下一步、证据链接，不再只堆叠日期。每次新回执更新对应主题行和批次README：目的、方法/对照、协议、结果、逐类/专项、分析、限制、下一步。详查[批次报告目录](../records/experiments/README.md)、[执行矩阵](EXPERIMENT_MATRIX.md)、[交接](HANDOFF.md)。保留历史负结果和不同协议，不提前锁定论文主线。

---

## 历史时间线（原有详细记录）

## 2026-12-05 执行证据索引

本轮新增执行资格检查和跨批次复用审查，科研数值仍取已有原始回执。官方 PTv3、连续窗口、Phase 4、Phase 5 及 r03/r04/VINO 的最新状态见 [执行矩阵](EXPERIMENT_MATRIX.md#2026-12-05-执行资格与跨批次复用)。同预算 L2 对照、逐类和距离观察继续引用 [L2 24 小时分析](../records/analyses/phase4_l2_24h_20261204.md) 及 [补充回执分析](../records/analyses/phase4_l2_followup_20261204.md)。

## 2026-12-05 Claude 恢复与 r03 独立增量

- L2 冻结最新回执观察于北京时间 12 月 4 日 14:52:06，163 完成、526 等待、2 失败、4 阻塞。十轮 uniform dropout 相比 control 的 clean 为 82.03/82.58，全缺图为 73.29/37.27。L2 两轮 P-Offset 对 P-Center clean +1.01 pp，P-Asym 对 P-Oneway +0.155 pp。P-Distill 全缺图 67.29，待匹配 P-Prior 才评估蒸馏。D0 的各层关断为同权重干预，结果不可相加。远距退化同时保留点密度、视觉尺度、对应误差、遮挡和类别构成解释。 [冻结结果](../records/analyses/phase4_l2_followup_20261204.md) · [代码复核](../records/analyses/claude_review_20261205.md)
- 第一对比较原 P-Asym 耦合与独立返回门。第二对比较原 P-Offset 与实际内参、patch 和光轴深度决定的固定物理尺度。可选第三对在固定物理尺度基础上只改变局部 LiDAR 深度跨度估计的半径。共同兼容初始化、Batch 6、2 轮、seed 20261101。评价合并场景配对区间、距离、覆盖、物理半径、原始像素位移和资源。真实 CUDA、训练、正式统计均待实测。 [方法设计与文献](research/claude_continuation_20261204.md) · [执行矩阵](EXPERIMENT_MATRIX.md#2026-12-05-claude-续做-r03)
- 继续复用 r02 的 AnchorUp/等分辨率双线性、投影保护 FreqFusion、B33/B34、PMM 等容量控制、HET 传播以及 C0。VINO 作者权重与普通初始化分开记录，官方 PTv3 的作者指标、权重复评、从零复现和内部 Batch 6 纯点也分别归档。 [作者复现](PTV3_OFFICIAL_PARITY_AUDIT.md) · [VINO 预检](research/claude_continuation_20261204.md#vino-预检与复现分臂)

## 2026-12-03 r01 本地验收

新建可比较训练统一 Batch 6 和共同种子 20261101，训练 Batch Size 专项暂停。相机布局与投影合同通过 CPU 验收，纯 PTv3 两种预算已离线展开。图像、点云和融合候选优先比较登记的单机制。真实跨域和训练结果等待单独审核后的真实回执。 [实施路线](CODE_IMPLEMENTATION_ROADMAP.md) · [实施标准](EXPERIMENT_IMPLEMENTATION_STANDARD.md)

## 2026-12-04 L2 对应、质量、蒸馏与图像深度

P-Offset 对固定中心在 clean +1.01 pp、±3° +1.39 / +1.41 pp，值得保留。P-Geom 的增益较小，ImgDepth 相对 P-Geom 的 clean 差为 +0.05 pp。P-Distill 全缺图 67.29%，当前还缺匹配 P-Prior，不能归因到蒸馏。先补 L2 Control、P-Reject、P-Prior 和 ImgDepth 剩余条件。 [最近 24 小时、34 项评分及逐类和分层数据](../records/analyses/phase4_l2_24h_20261204.md) · [连续运行](CONTINUOUS_CAMPAIGN_RUNBOOK.md)

## 2026-12-04 官方 PTv3 独立复现

`PTV3-OFFICIAL-NUSCENES` 先核验官方权重在同一数据上的公开成绩复现度，再比较官方权重与单 H800 随机训练权重。训练使用发布配置的 Batch 12、50 轮、seed 28024989。两次独立精测均使用原生 Pointcept 的完整 val、16 类映射和十组 TTA。报告作者公布 mIoU、两套权重实测 mIoU 与逐类 IoU。实际训练及精测待授权和真机回执。 [执行及数据契约](PTV3_OFFICIAL_PARITY_AUDIT.md#官方复现执行方案)

## 2026-12-04 L2阶段证据与下一步

最新稳定回执为11:06:32+08:00，161/695完成（23训89评49诊断），新增6训35评。L2同预算Offset相对Center clean +1.01pp，±3°平均下降3.50 vs3.89pp；Geom绝对更高但未显示额外相对抗扰动优势。Asym相对Oneway五条件仅+0.14–0.16pp；Distill对Asym描述性比较clean −0.74pp，直接P-Prior仍待。Asym全缺图67.36%。L2 Control尚未完成，不以历史L1作直接因果对照。先完成真实数值诊断与独立纯点锚点，保留其他候选；固定Batch6、单seed，训练Batch Size专项暂停。 [复盘及原始证据](../records/analyses/phase4_l2_review_20261204.md)

## 2026-12-03 下一批可执行代码

纯点 PTv3 真实冒烟、独立五十轮计划和 C0 训练父权重校验已接。B28 先比同权重原始分割头与历史特征回放，主要观察静态命中率及逐点精度，帧内固定只写一次。独立 2D 先比像素类别先验与冻结图像特征线性头，指标是原生像素的分割准确率与类别 IoU。两个实验均等待真实资产和 CUDA 回执。已有无效视觉 74 项的冻结历史不变。 [执行及资源](NEXT_PHASE_EXECUTION_PLAN.md)

## 2026-12-03 双卡评测效率专项

固定 Phase 4 已有权重和完整 TTA，从 200 帧单机制筛选、组合与换卡复测晋级到 6019 帧。对照分别登记 Control、Gate、Local Attention 和 P-Asym 的 clean、only_front、none。主要指标为原点预测一致性、混淆及分层、墙钟、frames/s 与 points/s。授权维护只排空已运行的训练与评测，两卡按依赖动态派发。真实 CUDA 和收益待回执。 [专项方案和操作步骤](EVAL_STUDY_RUNBOOK.md)

## 2026-12-03 调研整合与风险验收

新增 P201–P248、C27–C42 及五专题八方案均已保留。现有分支独立研究有各自对照资格。以已有研究改进、跨域迁移和任务适配为候选，按同协议的总体、类别、边界、鲁棒性、效率与代价决定方向。0.5、0.8、1.0、1.5 pp 等为阶段参考。组合方案先验证单因素。 [五专题](research/autonomous_baseline_202612/14_deep_research_five_themes_20261202.md) · [增量映射](research/autonomous_baseline_202612/15_incremental_evidence_20261203.md)

冻结旧视觉路径的 74 项在最新快照均待执行。已回传的独立实现成绩继续引用原回执。保留 Gate/Center clean 回收、有效池化首步、视觉风险代表性核查、独立纯点锚点。Batch Size 专项结果可更新后续批次的批量，固定历史协议按各自预算解释。 [风险与后续补跑条件](../records/analyses/phase4_invalid_visual_risk_20261203.md) · [专项手册](BATCH_STUDY_RUNBOOK.md)

B12 Dynamic 的插值反传隔离已通过 CPU 合成回归。后续 `STAGE1-DIAG-05-VISUAL` 比较 B12 Dynamic、B13 Min Pool 3×3、B14 Semantic Only、B23 Valid Mean、B23 Attention 的同输入冻结/修复配对，默认只做首个真实更新尝试。原 Control 和有效池化仍走 `STAGE1-DIAG-05`。两组真实 CUDA 与 AMP 数值结论待回执。 [方案和判读](PROPOSAL_RUNBOOK.md#视觉候选数值验证)

## 2026-12-03 阶段证据与后续选择

硕士论文以明确的问题、可解释的改动和同协议结果为目标。DITR、自主融合、图像或点云分支及训练策略都可作为候选。SOTA、最新模型和首次提出的问题作为文献参照。性能收益可来自逐类、边界、小目标、缺图、跨库或效率，需同时登记代价与退化。

正式最新来源仍为北京时间 2026-12-02 21:00:54 的冻结回执。已复核 104 项完成和 6 项失败/阻塞原件，正式评测通过 31 组匹配差值。Gate / Center Select 十轮 clean 待回执。十轮缺图收益与正常六路代价、两轮 Center/Bilinear 类别变化、最细级视觉注入、校准和时序的证据边界见原批次分析。 [逐项报告与结构化导出](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-03-逐项证据复核)

先解决有效池化的 CUDA 首步证据并保留独立纯点对照。下一批按矩阵复用同条件产物。Batch Size 专项在第一波自然结束后先测吞吐，再用新 Batch 6 Control 和 2～3 个候选完成同轮数精度比较。方法和训练预算按具体证据调整。 [成熟度与去重](EXPERIMENT_MATRIX.md) · [Batch Size 专项](BATCH_STUDY_RUNBOOK.md)

## 2026-12-02 21:00:54 最新 Phase 4 回执与下轮研究

Gate 和 Center Select 的十轮训练均已完成，两个 clean 评测正在运行。该次冻结快照共有 695 项，104 完成、2 运行、583 等待、2 失败、4 阻塞。两项失败仍为 `valid_pool` 和 `valid_both` 两轮训练。clean mIoU 待正式回执。 [批次分析与原始证据](../records/experiments/phase4_full_20261130_r01/README.md) · [2026-12-02 深化调研与 8 项证伪设计](research/autonomous_baseline_202612/14_deep_research_five_themes_20261202.md)

下一轮先验证独立从零 PTv3/LitePT-S 和有效池化首批。纯点匹配固定相同 nuScenes 划分、点增强、seed 20261101、Batch 6、预算与评价，主变量为点主干。初筛沿用两轮，另备可选 50 轮配对。有效池化固定原两轮协议与权重，主变量为 masked Max 后端，实际仅诊断首批。A/B/C/C-Fast 的局部对照分别留档，架构选择待匹配实验。服务器性能诊断暂缓。 [统一矩阵](EXPERIMENT_MATRIX.md#2026-12-02-独立纯点对照与首步正确性) · [执行与首步门槛](PROPOSAL_RUNBOOK.md#phase-5-机制对照与逐项回执)

## 2026-12-02 DITR 训练与 TTA 性能诊断

先区分主机同步、动态点云算子、DINO/跨模态采样和评测 TTA 管线。固定完整 nuScenes、兼容原权重、seed 20261101、同方法、Batch 6 和 40 步预热。120–200 步普通吞吐提供直接对照，5–20 步模块、算子和时间线另采。评测固定有序 token、六路及全部 TTA fragments。活动队列保持原设置，专项还没有服务器测量。 [已核查实现、证据与单变量计划](research/ditr_performance_20261202.md) · [独立执行命令](DITR_PERFORMANCE_RUNBOOK.md)

首组 Gate 在授权维护窗口中使用可核实的冻结 loader 设置，16/2 按独立资源条件登记。先测普通吞吐、模块和 Nsight Systems，算子疑点再用 PyTorch Profiler。 [维护操作](PHASE4_MAINTENANCE_RUNBOOK.md) · [Gate 协议差异](research/ditr_maintenance_20261202.md)

## 2026-12-02 16:56:35 正式回执：两轮缺图与投影偏移

正式原件已上传：695 项中 102 完成（49 诊断、13 训、40 评），2 运行、585 等待、2 失败、4 阻塞。两轮 RECOVERY +4px：control 82.0385、bilinear 82.1887、local_attention 82.0810；双线性净收益 +0.1502 pp 与 clean +0.15 接近，局部注意力弱正 +0.0426 pp，单向弱扰动和不同 clean/stream 指标实现限制结论。两轮 0 路 control/camera/whole=36.3690/61.8755/64.6100；3 路=60.4983/73.0468/73.7980；1 路=48.6607/66.8035/68.2705；6 路=82.23/81.95/82.37。与十轮分预算记录，逐类无图差异指向类别依赖诊断，待独立纯点与解码/融合隔离。当前 gate/center 十轮各至 24320/21780 步（总46880），无新增失败，新池化仍待独立 CUDA/AMP。冻结队列不变。[正式原件](../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/progress.json) · [分析](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-165635-正式回执两轮缺图与投影偏移)。

## 2026-12-02 下午用户回传进度

用户下午约 16:54（北京时间，回传时刻而非精确查询时刻）报告 695 项中 102 完成、0 复用、2 运行、585 等待、2 失败、4 阻塞；其中 49 诊断、13 训练、40 正式评测完成。比上午原件新增 8 评，未提供新增指标。GPU 0/1 分别运行 `EXP-L-RECOVERY__medium_gate_train` 和 `EXP-L-RECOVERY__medium_center_select_train`（十轮），步数未知。原池化失败及依赖状态不变，继续冻结队列；等结构化回执再作同协议结果分析。最新正式上传仍为 10:43:08。 [用户回传记录](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-下午用户回传进度)

## 以研究问题组织实验

截至 2026-12-02，以 `9921944` 的计划和北京时间 10:43:08 的服务器上传为依据。F、A、Q、M 及 T、HET、EFF 保留为历史和专项索引。纯图像、纯点云、编码器、解码器、采样、池化、特征提取、整体架构及训练优化均可提出独立问题。原 DITR、独立纯点和自主 Plan A/B/C/C-Fast 能作为实验底座，也能作为各自的研究对象。每个机制先选能隔离变量的底座，出现迁移问题或明确交互时再增加比较底座。表中的问题编号用于查找，执行及产物沿用原 ID，同一训练、评测或诊断只登记一次。

| 层次 | 要回答的事 | 可采用的证据 |
|---|---|---|
| L0 基础对照 | 固定初始化、有效训练预算及评价条件后，候选相对哪个基准变化 | 兼容原 DITR、同条件 control、独立 PTv3/LitePT 以及针对问题的等容量或等计算量控制 |
| L1 问题诊断 | 问题发生在何处、影响多少、能否复现 | 固定权重干预、真实数据分层、同点错误转移、首步数值追踪、资源调用记录 |
| L2 已有方法标尺 | 已有强方法使用了什么机制，能否在本项目复现 | 核实后的论文/官方模型库参考单列。作者模块/权重接入后，明确权重来源、数据与训练协议 |
| L3 竞争性方案 | 同一问题用不同机制解决时，各自在哪些条件有效 | 同初始化、同预算、同一批原始评价点的配对。每臂指定直接对照 |
| L4 方法深化 | 候选的哪个局限能由单一改动改善 | 用父版本和等容量/等信息控制检验机制指标，同时记录 clean、退化和代价 |
| L5 充分验证 | 效果是否在充分训练、不同条件及不同数据集成立 | 匹配收敛轨迹和更新预算、独立消融、异构数据及无 TTA 部署效率。独立种子复核按项目既定规则安排 |

L0–L5 是任务所回答的问题层次。L4 可以有代码和配置而尚无现场验证；L5 需在同协议比较上支持结论。历史 `EXP-L1` 是实验名。下表的 L2 为直接相关的作者方案或查阅对象，状态见矩阵；作者成绩、作者权重、项目启发式适配、等初始化短训、同协议充分训练各自注明。DITR 82.48% 是已有全量原权重验证，PTv3 80.40%、DITR 作者 PTv3 79.90%、D-DITR 80.90%、LitePT-S 82.20% 为各自公开 nuScenes Val 协议，后者的任务、训练和 TTA 依据原文或官方表登记。 [项目基线和公开参照](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-补充公开纯点云参照及失败日志) · [LitePT 官方模型及协议](https://litept.github.io/) · [LitePT-S nuScenes 官方权重表](https://huggingface.co/yuanwenyue/LitePT/blob/140bb5dd9bf5c4dd02913256b632ff25c1c00ef6/README.md)

### 历史四类实验的研究问题总表

每行末列给出支持改动的机制判据。使用同一原始点索引对齐结果，类别、距离、重叠、边界与可见分层都报告点数和类别支持。边界代理与语义/实例真值分别标记，固定盲区用于跨条件比较，随条件变化的可见区用于描述覆盖。L5 的共同要求见上表；跨库、退化和效率的对应任务见后文。

| 问题 | L0/L1 对照和当前证据 | L2/L3 直接竞争及现有实验 | L4 当前深化与机制判据 |
|---|---|---|---|
| F1-1 投影附近低分辨率视觉 token 能否恢复细节 | 原 patch 查表、同骨干/网格双线性。RECOVERY 两轮双线性 82.38 对 82.23；D0/D2 给出混标签 patch 和感受区域证据 | B1 AnyUp、UPLiFT、JAFAR、LoftUp、DiveUp、NAF；`EXP-B-IMG`、`EXP-B-UP-S14`、L/14 DiveUp 和 `STAGE2-IMG-02`。骨干、取样坐标和分辨率分别控制 | 已有稠密与同坐标稀疏、五点、距离/密度/三维约束。缺相同权重的 ViT-Up 稀疏等价后加单独物理深度门。看边界错贴、纯/混标签 patch、远小物体、查询点数和端到端代价 |
| F1-2 哪些视觉层在各解码尺度有用 | D0 同权重层保留/移除指向第 0 个注入位置在该诊断子集敏感；需额外区分编码器中间层与解码器注入层 | B2/B32 末层、中层、等权、学习混合、静态与点条件选层；`EXP-UNI-1`、`STAGE2-IMG-03`。SINDER、DVT、D-FINE 提供不同任务参照 | 已有固定层映射和点条件门；缺视觉保留路径独立消融。固定访问层/维度，比较共池化与分层后按解码级读取，查特征漂移、层有效秩、每级贡献和跨层载荷 |
| F1-3 如何适配冻结视觉骨干而保留其表征 | 同冻结 DINO 与同量级可训练控制；真实适配收益待回执 | 冻结 DINOv2-L/g、DINOv3-L、B2 去伪影、B3 频率、B4 Adapter/LoRA、FiT3D/Rein、全微调；`EXP-B-VFM`、`STAGE2-IMG-01/03` | 已有频率和几何门、原生/项目适配并列。缺 INSID3 删除坐标偏分量 vs 同秩随机投影，及同参数 GeoLoRA vs 普通 LoRA；看弱纹理偏差、投影边界、跨视角一致性、跨库迁移 |
| F2-1 局部几何由什么机制稳健建模 | 纯 PTv3、只用 XYZ/强度通道控制；D0 禁图诊断说明融合对点分支的依赖程度 | B6 近邻、窗口、序列化、双向 SSM；B7 法线/几何/ring；B8 LitePT 及官方 3D 预训练探针；`EXP-B-POINT`、`EXP-B-POINT-SSM`、`STAGE2-PT-01/02` | 已有同参数零时滞/有序 SSM、输入同宽控制；缺同样本同预算的径向/欧式邻域竞争。查距离×密度、邻点跨类别率、空邻域、点序变换和邻域开销 |
| F2-2 哪些输入点与视觉观测应在采样/池化时保留 | 原 GridSample 和 Max、固定权重再看两轮。两次 Valid Pool/Both 首步失败，根因待查 | B25 有效 Max、B33 普通/有效/支持加权 Mean、固定几何权和可学几何尺度；`EXP-UNI-2-WEIGHTS`、`EXP-UNI-2`、`STAGE2-PT-POOL`；FastAdapter / IAL 的机制参考 | 已有独立视觉均值及连续/亚体素旁路；缺边界保护、可靠质量权、点几何与视觉各自取代表、独立跨层保留。单独改变聚合权或聚合域，查全盲组、负通道、支持分布、细结构留存及两侧跨界率 |
| F2-3 小目标和边界细节丢失发生在哪一级 | B24 类频率/实例大小/硬点控制。实例诊断有 GT box 体积，比较固定类别并保留标注限度 | B24 边界 CE、B34 CBL 代理和一步特征噪声一致性、B33 连续旁路、B30 边界传播门；`EXP-B-INSTANCE-SIZE`、`EXP-UNI-2/3`、`EXP-P2-BoundaryK` | 优先拆分重采样损失、越界传播和监督稀释。缺同邻点预算的自适应边界窗口与同参数减法旁路；看同类体积分层、边界 IoU、细长支撑召回和对→错/错→对 |
| F3-1 多视角如何聚合有效而冲突的观测 | 官方末路覆盖、反转顺序、同权重有效均值 82.48→82.64。L1 十轮原 control 82.58、mean 82.70 | B23 首/末/均值、中心、深度、质量、入射角、视角一致性与注意力；`STAGE2-VIEW-01` 比较同隔离注入条件 | 已有单评分因素。缺稳定度校准后同一权重前向的合成视角冲突实验；先检验相机置换不变、只在重叠有效点变化、低质量视角加入后的错贴和退出率 |
| F3-2 融合放在哪一级且用何种交互 | 原 DITR 四级相加；D0 层保留和关闭，A0/A1 稀疏同步独立对照 | B9 等容量编码/解码残差、指定层位，B10 共享/私有，B17 单/双向和冲突抑制；`EXP-B-FUSION-POS`、`STAGE2-FUS-01`；外部 IAL GTF/SPE、DA-FSS 等 | 已有同容量梯度隔离和逐级语义残差。缺同一底座按覆盖选择同预算层位及 3D→图像边界修正。看每级梯度、盲区保真、稀疏特征同步、边界与增量耗时 |
| A-1 局部对应能否在投影偏差下保留匹配 | 原整数与 center_select；两轮 control 82.23、center 82.52、local attention 82.23，只反映 clean | B12 固定候选/可学偏移/粗细搜索、B14 softmax 或拒配、`STAGE2-CORR-01` 的 clean 与 ±4 px、`EXP-B-SE3` 的物理参数恢复；粗到细与学习刚体互为竞争机制 | 已有固定、可学、粗细及空候选。缺扰动适配半径与局部/全局偏移顺序消融；查像素残差、候选覆盖/拒配和同幅扰动恢复误差，保留合成与实车两类证据 |
| A-2 如何判断遮挡、区分投影在框与真正可见 | 无过滤、单像素、固定窗与原始/采样后深度缓冲；D2 是间接反事实证据 | B13/C11 最小深度、Depth-Splat 和自适应窗，B14 空匹配；`EXP-B-POINT`、`STAGE2-CORR-01`。IAL 同步增强解决另一类错位 | 自适应光轴深度窗已配。缺稀疏缺测的不确定状态对照、固定前景/背景的可靠遮挡代理和同距离误拒配验证。量化穿透率、薄物体误杀率、保留覆盖和真实可见标尺 |
| A-3 增强、原点保留及录像错位如何影响几何对应 | 固定源码的坐标映射和原点→体素→原点索引；SE(3) 已知注入条件可复验 | `EXP-B-SE3` 固定中心、局部偏移、等容量相机框补偿、学习重投影和已知逆变换；C13 IAL PieAug、C23 全点 GTF/SPE 进入对照设计 | 先分离增强同步、投影模型、全点聚合。同步扇区与同扇区独立变换比较几何误差；在同可靠掩码比较代表点和全原始点，查出界、位姿、时延误差 |
| Q-1 能否评估图像/点云质量并校准置信度 | D2 暗化/擦除；D3 缺失感知温度在留出 0/1/3 路 ECE 最低，六路表现不同 | B15 门控、静态/动态证据、两类不确定性折扣、点质量；B20 全局/局部/缺失标定；`STAGE2-QUAL-01`、`EXP-B-WEATHER`，作者 QMF/PDF/CoRiM 对照待适配 | 已有合成明暗和不确定性形式比较；缺同风险阈值的真实天气校准泛化。按退化强度及固定分层报 NLL/Brier/ECE、风险覆盖、门分数单调性及点云质量退化 |
| Q-2 恢复图像或特征的收益何时超过降权与旁路 | 同帧合成清晰/受损配对。SemanticSTF 有真实覆盖，清晰目标和真实天气的监督口径不同 | B35 RGB 恢复、冻结清晰 token 目标、LiDAR 距离过滤、B15 降权、B29 跳过；`EXP-UNI-4`、`EXP-B-WEATHER` | 已有三类恢复/拒绝。缺同容量门控局部修复与全图/全 token 修复，按退化范围与耗时比较清晰 token 距离、边界转移、错贴和实际编码次数 |
| Q-3 图像是否提供点云尚未获得的互补信息 | D0 同权重禁视觉和 D2 扰动；需同点的点头与融合头及强纯点基准 | B10 私有/共享、B15 互补评分与证据、B17 冲突拒配，CoRiM-FW/DGFM 为外部机制；`STAGE2-QUAL-01`、`STAGE2-FUS-01`、`STAGE5-COV-C1` | 已有标量门和冲突抑制；缺相同概率下的先校准后估计收益版本，与同容量质量门比较。以仅点错/仅融错/均错/均对、门捕捉到的修正与伤害、分层 CR/CR_rec 判断 |
| Q-4 训练时是否出现模态失衡，以及由何处传递 | 同网络同初始化的普通联合与点头监督。Dropout 的 clean 长尾变化提示排查 | B16 梯度投影、MMPareto、普通 SAM/M-SAM，B10 共享/私有、Plan B 双向 stop-grad；`EXP-B-QUALITY`、`EXP-B-MM-SAM`、`STAGE2-FUS-01` | 梯度干预已配；缺用实际层位、点头和视觉适配器梯度轨迹定位冲突后再验证按冲突触发的保护。报范数/余弦、触发率、冻结层状态、收敛与单态性能 |
| M-1 如何在缺失训练中保持全态能力 | EXP-L1 十轮完整及固定 0/1/3 路，uniform 0 路 73.29 对 control 37.27，clean 82.03 对 82.58。half 与 uniform 缺失成绩接近 | B18 四种相机 Dropout、切换/局部、MoFe、C 基座的随机缺失与类别平衡；`EXP-L1`、`STAGE2-MISS-01`、HET-P1-A。PanDA AMD 提供不同遮挡机制 | 已有全局、局部和类均衡缺失监督。缺遮挡面积与失活概率匹配的 AMD 边界/实例干预，后续再比较课程安排。查 clean/缺失代价曲线、固定前视与随机一路、类别及退化持续长度 |
| M-2 如何保护可单独运行的点云能力 | 三臂为独立训练 PTv3/LitePT、同融合权重关图、同一 C 点头；覆盖几何使用同参考 | B9/18/19/25/29，隔离注入、独立解码、冻结/联合 C0、可选视觉 logits 残差；`STAGE2-PT-01`、`STAGE2-C-TRANSFER`、HET-P1-A/B。MoBaNet MCRM、ConD、CBC-SLP 为相关控制 | 已有冻结和 detach/辅助监督。缺同一底座的融合错点选样与同数量的随机误差以外点控制，再独立测类均衡。报点头完整训练轨迹、固定盲区、零图不读/编码和全态对→错 |
| M-3 哪种蒸馏可使纯点学生消化有限视觉 | 同预算纯点 CE、同教师同可见集合；已有作者 D-DITR 公开结果 | B19 固定/EMA/选择教师、概率 KL 与线性/MLP 特征、渐进与独立学生；`STAGE2-DIST-01`、HET-P1-C。原 D-DITR 预训练作为待复现对照 | 已有学生部署无图、KL 与特征目标。缺固定教师/学生的占用、PSA、教师选视角/类快照、伪点反投各单因素。测有效监督点数、特征秩、缺类和覆盖率下零图收益 |
| M-4 如何向固定盲区可靠传播当帧语义 | 无传播、独立纯点，与 D0 可见/非可见干预区分；固定前视协议可复用 | B6 局部近邻/LaCT、B27 区域、B30 同 K 门、B31/B37 全局/在线原型与拒配、B34 对比；`STAGE2-PROP-01`、`EXP-P2-RegionProp/BoundaryK/ProtoCandidates`；SPCNet、EZ-SP 待适配 | 已有同 K 边界/半径、易混负类、距离/区域/可靠源。缺同容量真实超点及距离分箱原型分别对照。看跨界误传播、无来源/缺席类、拒配、错→对与错误强化 |
| M-5 何时历史补偿优于单帧或空间传播 | D4 全量几何覆盖；TIME-ONLINE 322 帧 EMA 在 1/3 路 +1.82/+2.22 pp，Fast weights 此条件略负，硬静态代理削弱部分恢复 | B21/22/28/36 单帧、EMA/注意力、成对 LiDAR 或历史图像、运动保护、可靠写入与空间缓存；`EXP-B-MOTION-EMA`、`EXP-UNI-5`，专项 T 共用 | 已有因果读入、静态代理、长短历史。缺同历史集合的遮挡/实例运动门和学习更新。分开瞬时/持续掉线，测历史新增可靠支持、移动拖影、写入污染及状态内存 |

### 具有独立研究价值的项目

回查历史计划中“视觉只为三维投影服务”、用融合协议决定点云骨干去留、用论文结构筛选整体网络的安排。下表记录因此没有独立实证或被弱化的比较。已有候选保留原执行 ID。新问题的配置在数据、对照及评价确定后登记。

| 独立问题 | 已有证据和控制 | 缺失对照及深化 |
|---|---|---|
| 视觉特征在原生稠密任务上是否保留边界及局部语义 | F1/B1–B5/B32 已有 3D 融合侧配置，NAF、AnyUp 等提供 2D 公开参考。DINO 的无图路径和投影点辅助头各有独立用途 | 缺纯 RGB、固定视觉骨干的原生密集标签探针。冻结骨干和同头/同图像分辨率，比较双线性、作者上采样和独立多层表征。先核定 2D 数据及分割规范，报告边界 IoU、mIoU、实际开销；nuScenes 投影稀疏点标签只支持覆盖点评价 |
| 单独的点云编码器和解码器能否提高结构恢复或效率 | `STAGE2-PT-01/02`、`STAGE1-A-SYNC` 和 B8 官方骨干/预训练探针，独立纯点与融合权重关图各有入口 | 先同有效预算比较纯 PTv3/LitePT，随后选一个固定编码器比较稀疏同步、原点索引、连续旁路和解码容量。纯点路径独立测长尾、边界、距离、资源；不以视觉增量决定其价值 |
| 点云采样策略能否保留细长结构与小实例 | GridSample、B33 连续/亚体素旁路及 B24 同类体积分组。视觉池化中的支持权与点保留策略可分别研究 | 缺相同点数预算的随机代表、几何代表及保边界采样的纯点比较。先测同类点/体素保留率、亚体素位置方差和逆索引，再做同架构训练；几何门不读取验证语义标签 |
| 整体结构如何在有效预算下改变精度、鲁棒性和成本 | 已有 `STAGE4-ARCH-MVP/TTA`、`STAGE2-PT-01`、`STAGE2-FUS-01` 和源权重 A0/A1 | A/B/C/C-Fast 的结构变化可作整体比较。得到整体差异后再用相同骨干、视觉来源和训练预算定位贡献，按有效更新、可训练参数、纯点和有图路径及资源分别报结果 |
| 纯点训练目标和输入物理量如何影响跨传感器泛化 | B7、B8、B16、B24 与 `STAGE2-PT-02` 已有去强度/真实 ring 等子因素；SemanticKITTI、SemanticSTF 有几何读取证据 | 保留纯点的归一化、物理通道与蒸馏课程各自对照。复查 VaViT、MuDDoS 等候选的完整协议与许可；同骨干同数据分解输入、Norm、训练顺序，再评价目标域鲁棒性 |

### 三个专项如何提供证据

| 专项 | 问题和复用 | 进入充分验证的条件 |
|---|---|---|
| T | M-5/A-1/A-2/Q-1 共用 D4、TIME-ONLINE、B21/22/28/36。显式区分静态几何可见、新增匹配、实际语义增益 | 场景重置、因果时序、TTA 一帧一次状态更新、配对运动/遮挡、同一固定盲区；当前 LiDAR 因果跟踪与正式时序覆盖未齐 |
| HET | A-3/F1-1/F2-1/M-1–4 共用 HET-D0/D1/D2、P1-A/B/C、P2-SK/OCC/WAYMO/INDOOR、P3 及 STAGE5。已复用 STF 250 帧覆盖与 SK 08 原生首帧 | nuScenes 先固定点集和实际覆盖率，再做 SK 原生 19 类、STF 9 共同类零样本等。按数据、相机方向、密度、标签、姿态、天气分别记协议；覆盖曲线以实际有效点分母为准 |
| EFF | F1-1/F2-1/F3-2/Q-2/M-2/M-5 共用 B26–B29、`EXP-EFF-1/2/4/5`。EFF-3 跟 B1 共用训练 | 实测读图/编码/投影/融合调用、无 TTA batch 1 稳态延迟、峰值显存及同机训练吞吐。缓存需输入/几何/增强一致且场景因果，量化跳算代价及尾部退化 |

[既有调研和证据目录](research/literature_202611/README.md) · [25 项源码细节及 15 个 DITR 环节](research/autonomous_baseline_202612/08_ditr_audit_and_existing_expts.md) · [异构协议](research/sensor_heterogeneity_202611/PHASE5.md) · [候选、执行及证据来源](EXPERIMENT_MATRIX.md#问题到运行与证据的索引)

### 结果如何驱动版本演进

| 现有观察 | 父版本 → 适配/改进版本与独立对照 | 支持或反驳改进的证据 |
|---|---|---|
| 双线性 +0.15 pp、中心选择 +0.29 pp（同批两轮） | 原整数 → 同骨干双线性/中心选择 → 单一几何或质量约束。并列作者上采样、局部注意力，优先接续已有配置 | 固定扰动和边界上净改善且无明显误拒，若仅 clean 改善，检查查询支持和受扰类型 |
| Mean +0.12 pp（十轮） | 原末路覆盖 → Mean；同隔离注入的有效 Mean → 单评分因子集合聚合；保留源 Mean 协议 | 重叠区收益、非重叠区近似不变、相机置换以及退化视角退出。只在重叠/全点分数不同方向时追查覆盖 |
| Gate +0.01 pp、local attention 0.00 pp（两轮 clean） | 普通门 → 同容量证据或互补门；中心 → 同位置 local attention → 仅改候选或仅加拒配。继续既有十轮及退化、偏移对照 | 若梯度不连通先排实现；有训练信号但未分离时检查扰动与拒配、饱和或短训预算；充分协议才判断保留或替换 |
| Dropout 缺图收益明显且 clean 下降 | control → 四种 dropout，优先复用 half/uniform；与不同机制的独立点、固定教师蒸馏、C 残差并列。遮挡统计匹配时才接 AMD | 分别看 0 路绝对差距、各视角条件、clean、类别和固定盲区。零图远低于独立基准时检查点头信号与注入泄漏 |
| EMA 缺视角有正例，Fast weights 小负，硬静态门抑制收获 | 单帧 → EMA → 同历史集合的软运动或遮挡保护；Fast weights 先核对写入与衰减，保留同协议反例 | 分别计恢复和新错，按可运动类别与真实运动统计。维护相同历史长度，排除历史覆盖差异和缓存泄漏 |
| Valid Pool/Both 首步失败 | 普通 Max 与两种原配置；先定位首个非有限张量，再把拟修算子作为唯一改动 | 同初始化及首批样本记录执行版本、输入精度、池化与注入、logits/loss 和真实首个成功更新。失败不产生精度结论 |

每个进入 L4 的版本登记父版本、唯一主要改动、假设及反证、直接对照、数据和预算、机制指标、进阶依赖。错误分析按实现/数值、采样/超参、训练更新、数据覆盖和架构适配逐项找证据。正例先定位收益区域；负例保留原协议。已有方法的适配若改变了有效点支持、对应机制、梯度路径或计算量，可以作为潜在研究贡献，需写清与作者机制的技术差异及支撑实验。优先使用 P0–P6 的依赖顺序和增量决策。 [执行顺序与真实新增项](EXPERIMENT_MATRIX.md#phase-5-执行优先级与依赖)

### Antigravity 精读任务

每项回填现有候选调研的论文卡与实验矩阵。每篇核对原文表格、作者源码和可访问权重，记录机制前提、原任务收益、失败条件、与本库的精确差异、移植的张量/样本限制、最小竞争臂及可证伪指标。

| 优先级 | 问题与精读对象 | 需要回填的信息 |
|---|---|---|
| 先做 | F1-1/2/3 · NAF、ViT-Up、DiveUp、INSID3、GeoLoRA | 明确 S/L/g 的 patch、原生特征规格和权重限制；是否允许稀疏点查询与稠密精确配对；核实是否依赖高分 RGB、多个中间层或外部 3D 标签；把边界改进和编码成本分开。 [NAF 作者实现](https://github.com/valeoai/NAF) |
| 先做 | F2-1/2/3 · LitePT、FastAdapter、SphereFormer、HEDNet、CBL | 核对 LitePT 作者 nuScenes 和计时分辨率、点属性、TTA、可用权重；FastAdapter 的亚体素恢复是否可做同预算旁路；比较径向邻域、稀疏连接与边界监督的适用前提 |
| 先做 | A-1/2/3 / F3-2 · DITR 固定源码、IAL PieAug/GTF/SPE、局部匹配/拒配 | 逐处验证原点、增强、体素和相机对应；核对 IAL 附录中的模块名/定义，区分泛分割与逐点语义协议；给出冻结源 A0/A1、局部几何/光学深度缓冲的单因素对照和遮挡判据。 [IAL 原文](https://proceedings.mlr.press/v267/pan25c.html) |
| 先做 | Q-1/2/3/4 · QMF、PDF、CoRiM、DGFM、MMPareto、M-SAM | 核对样本/像素冲突定义、先验和概率校准；说明怎样在点数规模下比较稀疏路由、证据融合、轻恢复或梯度平衡，以及同参数/迭代开销控制 |
| 先做 | M-1/2/3 · PanDA AMD、MoBaNet MCRM、SimMLM、ConD、D-DITR、CleverDistiller、STARS | 拆开遮挡抽样、错点筛选、类别均衡、梯度隔离和蒸馏正则；定位需要未标目标域/教师训练的前提，列出同覆盖、同学生与监督点对照。 [PanDA 原文](https://openaccess.thecvf.com/content/CVPR2026/html/Pan_PanDA_Unsupervised_Domain_Adaptation_for_Multimodal_3D_Panoptic_Segmentation_in_CVPR_2026_paper.html) · [SimMLM 原文](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_SimMLM_A_Simple_Framework_for_Multi-modal_Learning_with_Missing_Modality_ICCV_2025_paper.pdf) |
| 随对应证据推进 | M-4/5、T、HET、EFF · SPCNet/EZ-SP、DAPL/IGLOSS、空间缓存、Point-MoE/SNAP、MuDDoS、D3CTTA/GeoID | 对比聚类是否需要 RGB/标注、原型是否使用测试折标签、在线学习是否因果；核对分组归一化、标签映射、动作真值、计算跳过和覆盖门槛。给出可运行输入及无许可数据时的待办 |

调研入口合并参考自主基线 01/01b–11、主线 01–20、异构 01–09/PHASE5 及两份历史开发方案。工程和证据仍由原有配置及回执管理。 [自主基线专题](research/autonomous_baseline_202612/README.md) · [异构专题](research/sensor_heterogeneity_202611/README.md)

## 2026-12-02 公开参考基线及失败日志补充

暂用PTv3原论文80.40%、DITR作者复现79.90%作为公开Val参考；D-DITR 80.90%为视觉蒸馏后纯点推理参考。十轮uniform无图73.29%，低于前两者7.11/6.61pp，属跨协议差值，不是同预算因果结果。保留独立纯点云对照计划，实测完成后再比较。用户提供的valid_pool/both两项子日志均为 `Non-finite first training loss`（冻结train.py:252），失败类型已明确，首个异常算子待定位。原回执失败/阻塞状态不变；新批次核验修复，不操作活动队列。[公开来源及日志摘录](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-补充公开纯点云参照及失败日志)

## 2026-12-02 10:43:08 最新服务器回执（北京时间）

695项：94完成、2运行、593等待、2失败、4依赖阻塞；比12月1日新增37完成（9训28评）。十轮L1已收齐6路及四种dropout的3/1/0路：control 82.58/61.53/49.63/37.27，uniform 82.03/77.31/74.62/73.29；half三路77.34。单种子、固定相机子集，独立纯点云对照待测。RECOVERY两轮control82.23、bilinear82.38、center_select82.52、gate82.24、local_attention82.23；两项有效池化训练退出1，四项依赖阻塞，异常原因待子日志。当前Phase4占用65.01 GiB，较此前手工25.73 GiB约增39.28 GiB（非精确日增），可用3.98 TiB。下一步只读查看valid_pool/both日志，核验新实现后独立后续批次补跑；继续冻结队列，保留现有实验及单种子协议。最新静态Phase5库存1364（另见下文），不是已派发任务。

[原始回执](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/progress.json) · [完整成绩、解释、失败及存储分析](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-104308北京时间第二次服务器结构化回执)

## 单模态迁移与独立机制验证

保留 B32–B37 作为研究编号，子机制复用 B1–B31 的适配器、权重和配对控制。优先检验负值、全盲偏置、支持传播与解码索引，再比较同权重和同初始化微调。UNI-3 以同协议的图像、点云、融合结构单项对照评价收益，组合等独立证据。UNI-4 的合成清晰目标和真实天气分别登记。 [执行矩阵](EXPERIMENT_MATRIX.md#单模态机制和迁移对照)

## 存储管理与独立传播机制

B30 在同 K 下检验边界门的独立贡献，B31 测量初始错误被修正或强化的条件。联合路线的交互量用四臂差值估计。EXP-EFF-1 分列权重置零、跳过融合投影、跳过 DINO 编码和跳过 RGB 读取。方法仍处于独立候选验证阶段。 [最新调研](research/literature_202611/18_four_track_innovation_and_empirical_synthesis.md) · [执行矩阵](EXPERIMENT_MATRIX.md#b30b31-与效率续做)

用户提供的 Phase 4 存储观测已归档，观测时间未知。回执新增按需实占快照与容量预测，断点只读预览保留现有归档和依赖限制。后续常规训练后评估优先流式保留指标，预测缓存用于登记的逐点分析。 [存储证据](../records/experiments/phase4_full_20261130_r01/README.md#用户提供的服务器存储观测)

## 12 月 1 日执行准备与证据核查

本轮按 F、A、Q、M 四个核心方向及 T、HET、EFF 三个专项关联 B1–B31、Phase 4/5 配置与历史记录。最新上传的 695 个冻结 ID 已与静态计划逐项核对。差额为 102 个静态节点，归因等待冻结选择及资源证据。现有实验的假设、对照、指标与历史结论沿用，覆盖索引和下一批验证缺口见实验矩阵。[统一研究覆盖索引](EXPERIMENT_MATRIX.md#统一研究覆盖索引)

优先补齐 L1 缺视角正式评测、D0 可复用缓存核查、SemanticKITTI 完整目录及 CUDA、SemanticSTF 模型预测分层。Phase 4 继续使用冻结队列。两轮、十轮及正式训练分别判断，所有新 GPU 工作接续实际前序终态及共享锁。[执行手册](PROPOSAL_RUNBOOK.md#phase-5-异构传感器与有限视觉覆盖)

## 12 月 1 日 16:18:13 服务器结构化回执

| 研究问题 | 新证据 | 下一步 |
|---|---|---|
| D0 / M / F3 | 24 帧原图历史预测 80.71→关闭视觉31.89；不可见点85.48→58.25 | 独立 PTv3 与传播、融合路径控制；不把干预等同独立训练 |
| D2 / A / Q | 中心擦除/纹理 −25.19/−20.87 pp；混标签 patch 负向转移2.90% vs补集0.98% | 同受扰范围及匹配类别、边界对照 |
| D3 / Q / M | Missing-aware 0/1/3 路 ECE 1.38/0.56/1.09%，低于各自 raw/global/local；六路非最优 | 留出泛化、风险覆盖；非 mIoU 增益 |
| D4 / T | 6019 帧静态几何历史覆盖，瞬时与持续掉线配对盲区新增72.47%/39.00% | 动态补偿、可靠对应、语义收益另证 |
| TIME-ONLINE / T | 322 帧 EMA 一/三路+1.82/+2.22 pp，Fast weights 略负；类别硬保护存在收益损失 | B21/B22 运动保护、同协议全量对照 |
| L1 / 资源 | 4 个十轮使用16/2、batch 6；19–20 次 AMP 跳步；clean 6019 帧 | 等两组训练及缺视角结果；真实稳态取数与 GPU 采样 |

[原始上传](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/progress.json) · [详细分析](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-01-161813北京时间服务器结构化回执补充)。57/695 完成；诊断与正式训练协议分开，不重复登记为新的运行。

## 12 月 1 日 Phase 4 十轮干净输入与前置诊断

| 比较 | 此次回执 | 待验证 |
|---|---|---|
| EXP-L1 正常六路十轮 | control 82.58%，mean 82.70%（+0.12 个百分点），逐相机 dropout 82.26%（−0.32），整组 dropout 82.27%（−0.31） | 单种子。余下两组 clean 及同条件缺视角配对待回执。 |
| EXP-D0 / D2 | 原权重诊断中，关闭视觉 31.89%。0 级在单级保留时最高，单独移除 0 级时分数最低。中心 RGB 干预分数低于类区域干预。 | 按同一分区的原图、TTA、配对点和受扰范围计算细项差值。 |
| EXP-D3 / B-TIME-ONLINE | D3 留出场景从六路 80.48% 降到零路 31.51%。TIME-ONLINE 四个相机数条件均显示完成。 | D3 的 ECE/NLL 配对和时序各策略相对无记忆对照的结果待获取。 |

回执中 57/695 项完成。十轮正常输入与缺视角各用对应条件的 control。诊断权重与诊断场景子集各自沿用其协议。[阶段回执](../records/experiments/phase4_full_20261130_r01/README.md)

## 12 月 1 日 深化机制与部署效率

B30 检验单独改变传播门控能否抑制跨边界退化，B31 检验同帧可信类别原型能否补远距盲区，B27 先试项目几何区域再做骨干和区域的 2×2。每个固定前视对照使用相同点集和独立预算，比较语义边界代理、深度跳变、远距及小目标分层。两轮与十轮各合并 15 训、105 评。仅历史兼容结果可复用，真实胜负待回执。

EFF-1 在相同权重比较六路、遮蔽及实际视觉跳过，另列独立纯点基线和蒸馏。EFF-2 先纳入投影占用和按视图跳算，EFF-4 等待真实有序连续帧的特征缓存与跳算集成。EFF-3 沿用 B1 体系加入官方 DiveUp，无独立重复赛马。[登记设计](research/literature_202611/17_deep_mechanisms_propagation_and_open_problems.md#本轮实现协议) · [执行状态](EXPERIMENT_MATRIX.md#2026-12-01-新增机制与效率)

## 12 月 1 日 Phase 5 异构传感器与有限视觉覆盖

在同一批原始点比较固定前视、随机一路、全六路训练以及独立 PTv3。记录各条件几何覆盖、全点、固定参考盲区、距离、方位和逐类指标。先用已有权重评方向和视角子集，再用两个训练预算层次核对。传播、独立点云能力保护、因果历史和覆盖率–蒸馏曲线按单机制设计推进。[七个问题与实验编号](research/sensor_heterogeneity_202611/PHASE5.md#问题与实验编号)

SemanticSTF 验证 250 帧的本地 CPU 前视覆盖为 7.91%（全点）、8.80%（有效标签）和 9.62%（九共同类）。nuScenes 全量覆盖及新增 GPU 性能待实际回执。保留 100 帧和 6,019 帧历史结果的各自协议。[原始统计](../records/experiments/het_d1_semanticstf_val_20261201/README.md) · [实现状态](EXPERIMENT_MATRIX.md#2026-12-01-phase-5-接续)

续做登记 P1-B 的 12 组单机制对照以及 P1-C 的五个覆盖级别和纯点部署。在共享固定前视控制、匹配机制和点云基线后，两轮合并 A/B/C 静态展开 35 训、149 评。阶段性归档与 GPU 成绩由各单项终态记录。SemanticKITTI 目前有官方首帧真实数据读取及投影结果，完整序列验证等数据和服务器回执。[首帧回执](../records/experiments/het_p2_sk_native_frame08_20261201/README.md) · [启动命令](PROPOSAL_RUNBOOK.md#phase-5-机制对照与逐项回执)

本地复审在模拟 DITR 验证 B6 的 KNN/LaCT 会在更新后改变同一盲区的特征和 logits，B19 独立解码器仅在缺失条件参与，B21 只读历史允许视角。蒸馏学生部署前向无 RGB，固定几何参考点的评价仍单独读取图像尺寸。当前未取得新 mIoU 或新双卡吞吐。十轮 A/C 合并为 21 训、39 评。[派发、预览和证据索引](../records/analyses/phase5_phase4_reuse_20261201.md#本地派发与行为复审)

> **第三阶段科研深化与统一实验蓝图（2026-11-30）**：在保留下述所有历史基线、两轮/十轮配置与既有回执的前提下，已完成基于 61 篇文献与 `B1–B25` 突破方向库的六阶段统一实验设计，详见 [研究问题与方案总表](research/literature_202611/12_research_problems_and_master_table.md) 与 [统一六阶段实验体系](research/literature_202611/15_unified_experiment_system_and_plan.md)。当前仅更新规划文档，未修改训练代码或启动服务器任务。

## 11 月 30 日第四阶段代码复审

新版训练、推理和严格重载共用固定 DITR 接口。已修复损失自比、9 候选截断、假遮挡、未执行证据融合、零系数视角输出和无效视觉注入。兼容实验保留共同种子 20261101。更换骨干、分辨率或训练输入分布使用各自直接对照。

本地集成状态、各 B 方案边界和真实验证缺项见 [实验矩阵](EXPERIMENT_MATRIX.md#2026-11-30-第四阶段代码复审) 与 [方法登记](../pointcloud_lab/experiment_registry.py)。统一队列及检查按 [第四阶段运行手册](PROPOSAL_RUNBOOK.md#第四阶段统一队列与验证) 执行。历史基线和负结果仍从原回执读取。

接续批次的 EXP-D0/D2/D3/D4 与 EXP-L-RECOVERY 已进入统一队列。新增点云、对应和视觉 Adapter 子方案按两轮机制摸底、登记十轮对照及 B8 五十轮骨干训练配置。正式训练待 Linux 执行和回执。详见 [当前诊断及历史补跑](EXPERIMENT_MATRIX.md#诊断队列和回执)。

EXP-B-TIME-ONLINE 已提供时序分数层评价。EXP-B-CONFIRM 提供显式选择的二十四轮配对。局部遮挡实验包含同区域投影屏蔽和真实 RGB 缺失的分离控制，以及 25%/50% 的独立评测条件。详见 [当前实验矩阵](EXPERIMENT_MATRIX.md#2026-11-30-第四阶段代码复审)。

新的独立机制包括官方 FreqFusion 与 Rein 特征模块、MMPareto、Dirichlet 两种折扣、点云质量监督及渐进蒸馏。CPU 可处理有原始标注或历史缓存支撑的实例尺寸、重叠收益。真实回执仍待服务器执行。详见 [诊断分类](EXPERIMENT_MATRIX.md#诊断队列和回执)。

EXP-B-MOTION-EMA 在同一顺序推理中比较有/无对象运动补偿，并评估移动框离开区域的误伤。显式启用前核对因果 LiDAR 跟踪文件与验证样本。详见 [服务器时序说明](PROPOSAL_RUNBOOK.md#linux-服务器从核查到归档)。

第四阶段新队列分开登记评估权重和优化器断点。各任务先导出审计证据，终态再核实后续引用与预登记用途。B9 逐层两轮探针的组合使用同一原始初始化与轻量诊断，允许按证据核查 D 类权重。需复用训练权重时可在输入快照显式保留。见 [产物归档和清理](PROPOSAL_RUNBOOK.md#大型产物归档和清理)。

独立新组包含 EXP-B-UP-S14 的三个作者模块和同骨干双线性，EXP-B-FUSION-POS 的等容量编码器与末层对照，以及 EXP-B-WEATHER 的 250 帧外部天气转移。LitePT 固定源码、CUDA/AMP 验证和整帧入口并行准备。实验结果需对应 Linux 回执。

EXP-B-MM-SAM 增加等结构的普通 SAM 和 M-SAM（DITR 两模态改编）两轮及十轮配对。EXP-B-POINT-FM 将三个官方 Pointcept 预训练骨干冻结，以十轮独立探针比较固定随机初始化与公开预训练。官方权重保持一份外部保留，探针保存其独立可训练参数。

EXP-B-POINT-SSM 使用相同对角状态空间参数比较零时滞、Morton 与 Hilbert，在同帧序列内计算双向响应。

EXP-B-SE3 比较已知合成外参偏移下的固定中心、局部偏移、等容量补偿控制、学习刚体重投影和已知逆变换参考。原始点的分割与物理误差按相同条件记录。车辆实测漂移仍需独立标定数据。

## 11 月 29 日统一实验盘点

用户要求正常融合精度和开题三项一起执行。统一方法、状态、对照与开发依赖见[实验矩阵：统一盘点](EXPERIMENT_MATRIX.md#2026-11-29-统一实验盘点与合跑规划)，不另建重复总表。既有回执不变，无新服务器成绩。当前合跑6训21评，独立对应3训9评；另有旧十轮四组、旧短训修复和缺失/偏移补评，待确认实际产物并接入统一执行。现有14个开题方法的混合协议统一筛查为新增建议，尚无本轮完整配置。保持单种子、两卡、不同训练配方的独立control。

## 11 月 26 日实验安排

| 入口 | 唯一问题 | 预算和当前状态 |
|---|---|---|
| 正常融合 | 原多级 DITR 上的有效视角均值能否保留两轮的 +0.27 pp？ | 单种子，各十轮；两组、最多两次训练与两次 clean 评测；新成绩待回传 |
| 新旧合跑 | 同时观察正常精度与原相机缺失训练的代价 | 同种子十轮；六组共用对照，最多六次训练与 21 次评测；可复用相同产物 |
| 可靠对应 | 相同解码后注入位置的局部候选与中心采样如何？ | 单种子，各两轮；含原多级 DITR 参照，三次训练与九次评测；新成绩待回传 |
| 质量与缺失 | 定位哪个方向分享了有用信息，辨别同帧选视角与历史新增观测 | 门控与同帧路由已有原型。时间邻近的几何可行性可先查；时序融合效果待验证 |

[实验问题与论文依据](research/20261126_proposal_experiments.md) · [运行与记录](PROPOSAL_RUNBOOK.md)

**2026-11-08 开发更新。** [首批资源执行安排](RESOURCE_EXPERIMENT_RUNBOOK.md)
已落实 N000/M0/M1/M11/M2 五组十轮入口，含 5 次训练、20 次完整评测的固定上限。
旧队列中完成且预算、方法、数据及评测条件匹配的结果可复用。
新增增强前共享解码帧缓存、多进程缓存构建、GPU/主机资源记录和训练分段计时。
有效池化改用有限最小值，首次 loss 检查提前到 backward 前，归档导出边界已修补。
这些是本地开发状态，新增服务器结果尚无回执。下文服务器结果继续以 11 月 2 日为准。

更新日期：2026-11-02。来源是用户回传的服务器日志/报告/两份最终summary JSON；最近带时间的完成事件为北京时间14:15:23，随后确认下一批START。未直连服务器，不把回执中的running写成实时保证。

换电脑先读[HANDOFF](HANDOFF.md)。数值依据按批次存放在[records/experiments](../records/experiments/README.md)，运行手册中的历史命令不代表需要重跑。

## 共同协议与已有基础

- nuScenes lidarseg 16类，28130条train索引、完整val6019帧；PTv3+DINOv2-L，DINO冻结/eval。
- 历史完整val基线82.48% mIoU、90.03% mAcc、94.63% OA；作者83.1%仅参考。
- 两轮微调：单模型单GPU batch6，4688步/轮，共9376次计划迭代；seed20261101，max_lr2e-4、block组0.1倍；原AdamW、增强、损失、AMP和TTA。
- 每组从同一个原兼容checkpoint开始；只评价最后checkpoint一次，不逐轮完整验证或选best。原3D网络/图像投影/分类头继续训练，不只是训练新增模块。
- 十轮任务从原checkpoint重新开始，独立十轮OneCycle、46880次计划迭代；与十轮control比较，不能改旧两轮epochs后当同一实验续训。
- 成功更新/AMP跳步与计划迭代分开记录。所有运行只用GPU0/1、独立输出、nohup。
- 接受已有基线，新路径一次确认可运行后直接实验；不重复基线、20/100帧关卡或例行SHA检查。

旧100帧/全量离线诊断已结束，其84.3997%/81.7190%受原始标签20映射错误影响，撤回为有效指标。纯几何统计与标签相关统计分开看，不要求重跑旧诊断。[更正](../records/analyses/diagnostic_mapping_correction_20261101.md)

## 1. 无需训练的推理对照：已完成

| 方法 | 要验证的问题 | mIoU % | 相对历史基线 pp |
|---|---|---:|---:|
| BASE 原赋值 | 已有复现基准 | 82.48 | 0.00 |
| VIEW-MEAN | 有效多视图均值是否优于后视图覆盖 | 82.64 | +0.16 |
| VIEW-FIRST | 首有效视图选择是否影响重叠点预测 | 82.55 | +0.07 |

r02于2026-11-01 19:38:55 completed，原权重/原TTA/完整6019帧。mean/first的mAcc为90.06/89.94%，OA和逐类尚待回传。单次小幅差异保留为线索，不重跑完整val追分。[批次依据](../records/experiments/view_assignment_fullval_20261101_r02/README.md)

## 2. 同预算两轮训练与clean验证

旧四组finetune_stage1_20261101_r02已于2026-11-02 00:50:19 completed；其8个训练/验证节点被multi_route_20261101_r01复用。后者新增九组短训中七组完成、两组失败。因此13种定义中11组已有clean结果，复用不算独立重复。

| 方法 | 唯一处理变化 | 要验证的问题 | mIoU % | 相对两轮control pp |
|---|---|---|---:|---:|
| control | 原赋值/加法继续训练 | 分离额外训练预算本身的影响 | 82.20 | 0.00 |
| gate | 四级图像注入的恒等初始化门控 | 学习注入强度是否优于原加法 | 82.21 | +0.01 |
| mean | 有效多视图特征均值 | 重新训练适配均值后是否有收益 | 82.47 | +0.27 |
| camera_dropout | 逐相机 p=0.2 删除对应证据 | 正常精度与缺相机能力的取舍 | 82.04 | -0.16 |
| center_select | 图像中心质量代理 top-1 | 固定质量选择是否优于原选择/均值 | 82.46 | +0.26 |
| center_weighted | 中心质量代理加权 | 固定质量加权是否优于等权均值 | 82.42 | +0.22 |
| bilinear | 对齐后的双线性取样 | 离散 nearest 取样是否限制融合 | 82.36 | +0.16 |
| local_average | 3×3 有效图像 token 邻域均值 | 无参数局部上下文是否有益 | 81.86 | -0.34 |
| local_attention | xyz/strength 查询的3×3局部注意力 | 学习局部对应是否优于原取样/局部均值 | 82.21 | +0.01 |
| valid_mask | 投影后无观测点零注入 | 无对应图像支路的偏置是否影响结果 | 82.06 | -0.14 |
| valid_pool | 图像池化排除无效项 | 无效零值是否压过有效负特征 | 训练失败 | — |
| valid_both | 有效性 mask 与有效池化组合 | 两种处理是否需要共同传播 | 训练失败 | — |
| whole_camera_dropout | p=0.2 整组六相机证据丢弃 | 显式整组缺失训练是否优于逐相机 dropout | 82.41 | +0.21 |

control/gate/mean/camera_dropout均完成9376次计划迭代，成功optimizer更新分别9371/9372/9371/9371；由差值推算AMP跳步5/4/5/5。七组新增成功训练的更新数尚待train/summary.json。

normal-input观察：mean/中心选择/中心加权/整组dropout/bilinear分别较同预算control高0.27/0.26/0.22/0.21/0.16pp。control比历史基线低0.28pp；当前全部两轮clean结果未超过82.48%，不把相对训练control的恢复写成已刷新历史最佳。gate与local_attention各+0.01pp不足以建立稳定优势；短训负结果也不证明整条研究路线无效。

[四组微调证据](../records/experiments/finetune_stage1_20261101_r02/README.md) · [多路线证据/CSV](../records/experiments/multi_route_20261101_r01/README.md)

## 3. 缺相机配对验证：部分完成

目的：在同一相机子集下比较control、逐相机dropout、整组dropout，区分正常精度与缺失鲁棒性。

| 方法 | clean 6路 | 固定3路 | 固定1路 | 0路图像证据 |
|---|---:|---:|---:|---:|
| control | 82.20 | 60.79 | 49.20 | 36.80 |
| camera_dropout | 82.04 | 73.13 | 最近回执运行中 | 最近回执运行中 |
| whole_camera_dropout | 82.41 | 最近完整快照待执行 | 最近完整快照待执行 | 最近完整快照待执行 |

- 固定子集：3路=[0,2,4]、1路=[0]、0路=[]，不是全部组合均值。
- camera_dropout三路相对同条件control +12.34pp，clean−0.16pp。clean→三路降幅control21.41pp、dropout8.91pp，降幅差12.50pp。
- 当前结论限于本次训练与固定三路条件；1/0路及整组dropout未收到最终分数。
- 零相机证据不等于另训的纯LiDAR模型，也不能据仍读取/编码图像的实现宣称计算加速。
- 已收到两份完整16类summary：control零路36.80/44.59/85.42，dropout三路73.13/81.12/93.68（mIoU/mAcc/OA，%）。

[逐类结果及来源](../records/experiments/multi_route_20261101_r01/README.md)

## 4. 投影偏移评价：已排队，尚无结果

control/bilinear/local_attention三个两轮模型，各在resize后横向+4px条件下完整val。验证对应错位敏感性；与同样+4px的control比较，而非正常输入control。它是像素错位压力测试，不是SE(3)外参扰动。最近完整队列表中三项pending，之后没有新回执。

## 5. 十轮训练：已排队，尚无最终结果

预先固定control、gate、center_select、local_attention、valid_both、whole_camera_dropout，检验短训观察在较长相同预算下是否保留。除valid_both外的五项最近完整快照待执行；valid_both因短训失败，训练和评价均blocked。

晋级依据是短训与clean评价执行成功，不按两轮分数取消预定十轮路线。十轮不是已证明收敛的最终训练；各候选必须与十轮control比较，后续再对少量候选做必要多seed/消融/泛化验证。

## 6. 故障、机器重启和最近任务

- valid_pool与valid_both在首次loss检查报Non-finite first training loss，尚无首次成功更新。共同池化路径是排查范围，具体根因尚未定位；不是方法无收益。
- 依赖阻断4节点：screen_valid_pool_clean、screen_valid_both_clean、medium_valid_both_train、medium_valid_both_clean。其余独立任务继续。
- 用户报告11月2日10点多机器重启。两项中断验证旧输出/日志已保留归档，重新排队从头算；已有完成结果保留。
- 恢复父PID59334；dropout三路PID59343于14:15:03结束，control零路PID59338于14:15:23结束。
- 随后确认：GPU1启动robust_camera_dropout_cam1（PID100312），GPU0启动robust_camera_dropout_cam0（PID100432）。这是回执时刻状态，不是实时查询。
- 10:24快照counts为reused8/completed16/failed2/blocked4/running2/pending18；之后未收到完整queue.json，不把旧计数当最新。

[恢复记录与原恢复脚本边界](../records/analyses/campaign_restart_20261102.md)

## 7. 每条路线需要补齐的证据

| 路线 | 当前已回答的部分 | 仍要验证 |
|---|---|---|
| 输入选择/聚合 | 推理mean/first、训练mean/中心代理均已有分数 | 十轮中心选择、逐类/分组收益，必要时参数与预算匹配 |
| 局部对应 | bilinear/局部均值/局部注意力短训已有分数 | 配对4px、十轮注意力；额外参数容量消融；语义query/几何约束尚未实现 |
| 有效性传播 | valid_mask有clean结果 | 修复并新批次补跑valid_pool/both，再做单项/组合对照 |
| 融合门控 | 普通gate短训已有分数 | 十轮gate；显式可信度r/互补价值u仍未实现，不能用普通gate代替 |
| 鲁棒训练 | 固定三路dropout比control高12.34pp | 1/0路、整组dropout配对、必要多seed/更多子集，正常精度一并报告 |
| 完整方法结论 | 单seed筛选及部分压力评价 | 少量候选的充分训练/多seed/必要消融和泛化；不把6019帧当6019次训练重复 |

## 8. 记录与双电脑交接

每次新回执更新docs/HANDOFF.md和本表，在records/experiments/<run_id>/保留来源、日期/时区、配置/执行commit（未知写未知）、方法/预算/条件、最终指标、失败/恢复和下一步。完整16类JSON保持原回传值；展示表可四舍五入，原缺失字段保持null。

本次是用户服务器回执整理，不是完整export_record导出或独立重跑。尚缺多数逐类/有效配置/实际快照commit、更新与AMP统计、runtime和显存。记录提交commit不能冒充实验执行commit。

两机开发/服务器先git pull --ff-only；不force push。运行使用已保存代码快照，拉取文档不改变排队任务。大权重、预测、数据、大日志和凭据不提交。[同步约定](GITHUB_SYNC.md) · [描述性校核](../records/analyses/results_interpretation_20261102.md)

## 9. 自主基线与阶段实验

研究问题是同预算下，点云结构、交互结构和图像选择各贡献多少，以及全模态和无图表现如何取舍。A0 保留官方 DITR。A1 只更新反池化稀疏特征，分别登记同权重与微调。A2、A3、A4、A5 关联 B25/B33、B13/B23、B1–B5/UNI-1、B8/EFF-5。B、C 和 C-Fast 的首批独立训练与短训配置已进入现有派发器。官方权重、同初始化、随机点云主干和充分训练分别登记。组合以单因素证据为依据。 [研究协议](research/autonomous_baseline_202612/11_phased_experiment_master_plan.md) · [当前状态](EXPERIMENT_MATRIX.md#自主基础网络竞争实验)

研究问题允许并列解法和 DITR 内部改进。每条路线同时衡量精度、鲁棒性、泛化、效率、机制差异、问题价值与证据。覆盖曲线用于检验相对收益如何变化。新增分组及其配对条件见现有 [统一矩阵](EXPERIMENT_MATRIX.md#竞争方案补齐与静态去重)。历史证据保持原协议，合并节点与真实可复用成绩分别核对。
