# DITR实验总表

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

## 9. 自主基线与 `STAGE1-*..STAGE7-*` 拓展规划衔接 (`2026-12-01` / `2026-12-02` 规则修订)

- 为突破 DITR 固定解码结构限制、纳入 2025–2026 视觉/点云新一代主干（`LitePT / VaViT / C-RADIOv4 / ViT-Up`）及防失能融合机理（`ConD / RobustSeg / CoRiM / CleverDistiller / IAL`），已另立**不碰撞既有 `B0–B37` 与既有 `79` 个 `EXP-*`** 的分阶段体系：详见 [自主基线分阶段规划 (`STAGE1..7`)](research/autonomous_baseline_202612/11_phased_experiment_master_plan.md) 及 [DITR 25项审查与15环节评估](research/autonomous_baseline_202612/08_ditr_audit_and_existing_expts.md)。
- **2026-12-02 评价规则与方向筛选修订**：严格按 [AGENTS.md](../AGENTS.md) 执行“问题与多方案分离 + 11 项独立维度评分 + 编码前‘研究目的/竞争假设/直接对照’门禁”。保留原编号并恢复被过早淘汰或降级的方向（`B1` 全套上采样 `AnyUp/LoftUp/UPLiFT/JAFAR/DiveUp`、`B15` `QMF/PDF/Deep Evidential`、`gate/local_attention` 十轮验证、`D-DITR` 线性蒸馏对照、`SINDER/DVT/FiT3D/FreqFusion`、`B9` 解耦注入位置及改造型跨领域方法），所有 `Plan A/B/C/C-Fast` 与候选机理均按 **`潜在研究贡献`** 并列接受同协议对照检验，绝不在实测前预判最终胜负或锁定唯一创新点。
- 既有 `Phase 4 EXP-L1 (control 82.58 / mean 82.70)` 等已完成结果作为历史对照锚点直接复用（绝不重复重跑）；所有新 GPU 实验严格限用 GPU 0 / GPU 1 并待现有队列终态确认后再按 Stage 顺序推进，初期统一固定单种子 `20261101`。
