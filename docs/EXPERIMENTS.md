<a id="handbook"></a>

# 点云语义分割实验手册

**记录范围**　2026 年 12 月 25 日，E01 已收齐 50 轮训练与 9 项终评。[完整分析与复算](../records/experiments/v3_stage1_20261221_r02/README.md)可追到每次评测。用户确认 E02 仍在运行。最新轮数和成绩待回传，见[当前状态](STATUS.md)。

[第一章　已做的实验](#done)　·　[论文与权重对照](#papers)　·　[短训与原始记录](#short)　·　[50 轮成绩](#long)　·　[第二章　正在进行](#running)　·　[第三章　后续计划](#next)　·　[回传路径与更新方法](#records)

**先看进度。** 11 月从作者权重开始试验。12 月的历史清单含 94 次短训和 1 次完整训练 P0，后来又有 6 次完整训练。**七次 50 轮训练已有主要成绩**。E02 正在运行，尚未计入这七次。后续先看[修订后的研究顺序](#next)，老方案里的名额不直接排队。

> **先看这三个问题**
>
> - **哪次实验用了谁的模型？** 先查论文表。P0 和 P0′ 都训练了 PTv3，各自产生一份权重。P0 检验能否重现论文，P0′ 给项目内改动提供起点。
> - **什么改动有帮助？** 在前视图像上，多层语义与细节方案提高了 **1.9947 个百分点**。换到三维全场后能否保留收益，还需要做融合实验。
> - **图像帮到了哪些点？** E01 末轮从六路变为仅前视，前方仍可投影的点只降 0.59 个百分点，六路均投不到的点却降了 21.76 个百分点。要区分邻点帮助与错误传播，需要同点比较和实际取图记录。

### 看懂分数再比较

主任务用 **nuScenes-lidarseg 验证集**。模型给每个激光点标出道路、汽车、行人等 16 类中的一类。正式全场评测有 150 个场景、6,019 帧、150,248,550 个带有效标签的原始点。图像实验只评前视图中有标签的 16,801,600 个位置，单独成组。下文分数均为百分数，差值用百分点（pp），按未舍入值计算。

| 看到的词 | 它回答什么问题 | 怎么用 |
|---|---|---|
| IoU / mIoU | 例如真有 100 个行人点，认对 80 个，还把 20 个其他点误认成行人。行人 IoU 为 80 ÷ (100 + 20) = 66.67%。mIoU 把各类 IoU 等权平均 | 主指标，越高越好。漏检和误报都会扣分 |
| mAcc / OA | mAcc 先算每类找回多少真点，再平均。OA 把全部点放一起算正确率 | 道路点多，OA 高仍可能漏掉整类小目标。看每类的误报和漏检 |
| 权重、从头训练、微调 | 权重是模型学到的参数。可以直接用作者的参数评测，也可以从随机参数开始学习，或接着已有参数再学 | 写明哪些部分重训、哪些冻结。冻结即训练时保持参数不变 |
| 轮、种子、批量 | 一轮大致遍历一次训练集。种子决定随机起点和抽样。批量是一次用多少帧更新模型 | 同名方法换了起点、轮数或训练程序，要另记一次训练 |
| 普通验证、终评 | 训练时每轮在采样点上看进展。三维终评汇总各片段预测，再映射回原始点 | 两者不混算提升。`best` 指普通验证最高的那轮，`last` 指真正的末轮 |
| TTA1 / TTA10 | 同一份权重，原样预测一次，或用五种缩放各配原向与翻转，共十次再汇总 | 多次预测会增加耗时。比较方法时先对齐次数 |
| 六路 / 仅前视 / 屏蔽全部图像对应（`none`） | `clean` 用全六路，`only_front` 只保留前相机。在 D0、F0、E01 中，`none` 屏蔽图像与点的对应，但仍运行图像编码器 | 真正的 0-Cam 要验证不读图、不调用图像编码器。旧表的 `camera_0` 按该批定义单列 |
| 场景配对 95% 区间 | 用同一批场景反复抽样，看看两方案差值波动多大 | 区间跨 0 时，现有抽样不足以确定谁更好。它不包含换种子重训的波动 |

**为什么旧实验有些列是空的？** 11 月主要记整体分数和取图规则。12 月短训逐渐补记每类成绩、训练损失和不同场景。完整训练开始按轮记录学习率（每次调整参数的步幅）、耗时和显存。V3 又分开保存最佳轮和末轮，追踪同一个点是否被改对。早期没留的字段写明缺项，不能用后来实验的数据补填。原件和[更新方法](#records)在文末。

**后续实验的变化。** 12 月 25 日起，项目主比较用固定验证规则选出的最佳权重、原生完整输入、单次无增强、全部有效原始点。下文末轮主结果、双权重与多工况矩阵保留 V3 当时的定义。详见[选模、分片和论文复现](EXPERIMENT_PROPOSALS.md#evaluation-1225)。

<a id="done"></a>

## 第一章　已经进行的实验

<a id="papers"></a>

### 1.1　基线论文和权重验证

**基线**是用来判断改动有没有帮助的参照。这里按 nuScenes 验证集列 mIoU。作者日志保留了比论文更细的小数。自行训练一列只写基线实现，改进方法在后面的同组表比较。

| 论文与输入 | 论文报告 | 作者模型库或训练日志 | 我们直接评作者权重 | 我们自己训练权重再评 | 复现到哪一步 |
|---|---:|---|---|---|---|
| [PTv3](../reproduction/ptv3/README.md) · 只用点云 | **80.4** | 模型库 80.3，日志 80.32，十次预测 | [80.31](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/PTV3-OFFICIAL-NUSCENES__author.json)，十次预测。mAcc 87.24，OA 94.63 | [80.62](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/PTV3-OFFICIAL-NUSCENES__scratch.json)，P0 最佳轮，十次预测。[项目版 P0′](#long) 同样十次预测为 80.0176 | 作者用 4 张卡，我们用 1 张卡，总批量同为 12。自训比复评高 0.31，未增加新模块 |
| [DITR](../reproduction/ditr/README.md) · 点云加六路图像 | **83.1** | 日志 83.06，十次预测 | [82.48](../records/experiments/view_assignment_fullval_20261101_r02/README.md)，mAcc 90.03，OA 94.63。旧记录缺实际预测次数 | [D0](#fusion50) 最佳轮 82.4053。E01 最佳轮 82.5635、末轮 81.2581。均为项目单卡自训、六路单次预测 | 论文与作者权重复评相差 0.62。自训已有单次结果，原作者完整条件的对照仍缺证据 |

**怎样理解来源。** PTv3 学习邻近点的空间关系。DITR 在 PTv3 恢复逐点预测的四个尺度上加进相机信息，图像由预先训练好的 DINOv2 提取特征。D0 和 E01 从头学习点云和融合部分，保留冻结的 DINOv2。后面的“项目自建”指我们自己设计实验或改动方式，仍会列出沿用的论文模型和代码。

[PTv3 原论文表 22](https://arxiv.org/html/2312.10035v2) 另报测试集 82.7，不参与验证集比较。[DITR 原文](https://arxiv.org/abs/2503.18944) 与[作者日志对照](RESEARCH_PLAN.md#full-evidence)可查评测差异。DITR 在 SemanticKITTI 的作者日志只收到了第 50 轮普通验证 67.03，项目没有对应的完整分割成绩。更多版本、卡数和配置见[论文复现记录](REPRODUCTION.md)。

### 1.2　2026 年 11 月，先看同一个点怎么选相机

同一个点有时会落在两台相机的照片里。先固定 DITR 作者权重，只换取图规则，随后用该权重继续训练两轮，让模型适应新规则。这两组对照回答不同问题。

| 做法与记录 | 同组起点 | 改动后的 mIoU | 得到的启示 |
|---|---|---|---|
| [只换推理方式](../records/experiments/view_assignment_fullval_20261101_r02/comparison.csv)，原评测设置、6,019 帧 | 作者权重原规则 82.48 | 取第一台有效相机 82.55，多相机平均 82.64 | 平均高 0.16，适合作为简单对照，差值很小 |
| [从作者权重微调两轮](../records/experiments/finetune_stage1_20261101_r02/comparison.csv)，都评六路 | 原规则同样微调 82.20 | 平均 82.47，自动调节图像强度 82.21，随机丢相机 82.04 | 平均高 0.27。丢相机训练的价值还要在缺图时测 |
| [同批扩展](../records/experiments/multi_route_20261101_r01/README.md)，两轮、六路 | 复用 82.20 | 选最靠中心的图 82.46，按中心距离加权 82.42，四邻插值 82.36，局部平均 81.86，局部注意力 82.21，仅屏蔽无效投影 82.06，整组丢弃 82.41 | 扩大取图范围可能混入背景，后续应分开比较位置、窗口和图像缺失 |
| [缺图复测](../records/experiments/multi_route_20261101_r01/comparison.csv)，仍用两轮权重 | 原对照留三路 60.79、一路 49.20、零路 36.80 | 逐相机丢弃训练后，留三路 73.13 | 已回传 4/9 项。三路改善值得追踪，一路和零路仍需完整对照 |

这批的两种有效性处理训练失败，偏移与十轮成绩未收齐。[原始进度和缺项](../records/experiments/multi_route_20261101_r01/reported_results.json)保留。另有一次离线重算把应忽略的标签算进摩托车，相关语义数值已[撤回](../records/analyses/diagnostic_mapping_correction_20261101.md)，不影响上表的作者流程记录。

<a id="short"></a>

### 1.3　12 月上旬，短训练先找问题

这里的 94 次短训来自[历史训练清单](audits/cleanup_20261216/CODEX_TRAINING_TRACE_95_20261216.csv)，共 73 次两轮、5 次六轮、16 次十轮。清单中余下的 1 次是 50 轮 P0，已在论文表列出。11 月单独回传的结果另列。各组按回传时期与模型来源排列，同一组先看对照再看改动。

**展开可查原件。** 方法代号链接到训练记录，分数链接到对应的评测文件。表内以[补齐后的评测明细](../records/analyses/evaluation_evidence_20261214.csv)为数值依据，早期少量分数来自补件。短训用 nuScenes 验证集、批量 6、种子 20261101。下文“微调”表示从 DITR 作者兼容权重继续训练，“点网从头训”表示点云部分随机初始化，有图的模型仍可使用预训练图像特征。各批“关闭”沿用自己的关图实现，不能据列名判断计算是否省掉。**短训只用来决定要查什么，不据此给 50 轮方法排名。**

#### A．在 DITR 上改多相机取图和缺图训练

**为什么做。** 车上的相机可能只剩一台可用。模型若从没见过缺图，换取图方法能解决问题吗？先对比取图规则，再让训练阶段主动缺几台相机。下表每一行都从同一类作者权重继续训练十轮，固定权重分别测四种相机数量。 这一批“一路”固定用编号 0，“三路”固定用 0、2、4。其他批次还测了随机留一路，几种结果要分开看。

| 训练时怎样用相机 | 六路 | 留三路 | 留一路 | 零路 |
|---|---:|---:|---:|---:|
| L1 原对照 | 82.58 | 61.53 | 49.63 | 37.27 |
| 逐台随机丢弃 | 82.26 | 75.79 | 71.68 | 68.62 |
| 逐台按一半概率丢弃 | 82.10 | 77.34 | 74.43 | 73.08 |
| 随机整组关闭 | 82.27 | 77.08 | 73.55 | 72.06 |
| 均匀抽取保留数量，再随机选相机 | 82.03 | 77.31 | 74.62 | 73.29 |

**反馈。** 最后一行零路提高 36.02 个百分点，六路降低 0.55。今后同时写出正常代价和缺图收益。单独改成多视角平均的十轮成绩是 82.70，缺少同权重的缺图成绩。

**另一个问题是取图位置稍有偏差时怎么办。** 恢复批两轮对照、四邻插值和局部注意力的正常成绩为 82.23、82.38、82.23。横向偏 4 像素时分别为 82.038、82.189、82.081。插值两种情况下都约高 0.15，还看不出它专门抵抗错位。中心选图、自动调权、局部注意力在两轮和十轮的排序也变了，后续保留同轮对照。

<details>
<summary>展开相机数量与取图方式的 16 次训练与 43 份评测</summary>

| 方法代号 · 点开训练回执 | 训练起点 | 正常输入或纯点 mIoU | 其余条件下的 mIoU · 点分数查回执 |
|---|---|---|---|
| [control](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_control_train.json) | 10 轮 · 微调 | [六路 82.580](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_control_clean.json) | [零路 37.275](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_control_cam0.json) · [一路 49.633](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_control_cam1.json) · [三路 61.534](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_control_cam3.json) |
| [camera_dropout](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_camera_dropout_train.json) | 10 轮 · 微调 | [六路 82.260](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_camera_dropout_clean.json) | [零路 68.616](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_camera_dropout_cam0.json) · [一路 71.676](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_camera_dropout_cam1.json) · [三路 75.795](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_camera_dropout_cam3.json) |
| [camera_dropout_half](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__screen_camera_dropout_half_train.json) | 10 轮 · 微调 | [六路 82.100](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__screen_camera_dropout_half_clean.json) | [零路 73.078](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_camera_dropout_half_cam0.json) · [一路 74.426](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_camera_dropout_half_cam1.json) · [三路 77.343](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_camera_dropout_half_cam3.json) |
| [whole_camera_dropout](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_whole_camera_dropout_train.json) | 10 轮 · 微调 | [六路 82.270](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_whole_camera_dropout_clean.json) | [零路 72.063](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_whole_camera_dropout_cam0.json) · [一路 73.552](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_whole_camera_dropout_cam1.json) · [三路 77.075](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_whole_camera_dropout_cam3.json) |
| [uniform_camera_dropout](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__screen_uniform_camera_dropout_train.json) | 10 轮 · 微调 | [六路 82.030](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__screen_uniform_camera_dropout_clean.json) | [零路 73.291](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_uniform_camera_dropout_cam0.json) · [一路 74.619](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_uniform_camera_dropout_cam1.json) · [三路 77.313](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__robust_uniform_camera_dropout_cam3.json) |
| [mean](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_mean_train.json) | 10 轮 · 微调 | [六路 82.700](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_mean_clean.json) | — |
| [control](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_control_train.json) | 2 轮 · 微调 | [六路 82.230](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_control_clean.json) | [零路 36.369](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__robust_control_cam0.json) · [一路 48.661](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__robust_control_cam1.json) · [三路 60.498](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__robust_control_cam3.json) · [偏 4 像素 82.038](../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/jobs/EXP-L-RECOVERY__projection_control_shift.json) |
| [center_select](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_center_select_train.json) | 2 轮 · 微调 | [六路 82.520](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_center_select_clean.json) | — |
| [gate](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_gate_train.json) | 2 轮 · 微调 | [六路 82.240](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_gate_clean.json) | — |
| [bilinear](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_bilinear_train.json) | 2 轮 · 微调 | [六路 82.380](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_bilinear_clean.json) | [偏 4 像素 82.189](../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/jobs/EXP-L-RECOVERY__projection_bilinear_shift.json) |
| [local_attention](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_local_attention_train.json) | 2 轮 · 微调 | [六路 82.230](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_local_attention_clean.json) | [偏 4 像素 82.081](../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/jobs/EXP-L-RECOVERY__projection_local_attention_shift.json) |
| [camera_dropout](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_camera_dropout_train.json) | 2 轮 · 微调 | [六路 81.950](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_camera_dropout_clean.json) | [零路 61.875](../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/jobs/EXP-L-RECOVERY__robust_camera_dropout_cam0.json) · [一路 66.803](../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/jobs/EXP-L-RECOVERY__robust_camera_dropout_cam1.json) · [三路 73.047](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__robust_camera_dropout_cam3.json) |
| [whole_camera_dropout](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_whole_camera_dropout_train.json) | 2 轮 · 微调 | [六路 82.370](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L-RECOVERY__screen_whole_camera_dropout_clean.json) | [零路 64.610](../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/jobs/EXP-L-RECOVERY__robust_whole_camera_dropout_cam0.json) · [一路 68.271](../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/jobs/EXP-L-RECOVERY__robust_whole_camera_dropout_cam1.json) · [三路 73.798](../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/jobs/EXP-L-RECOVERY__robust_whole_camera_dropout_cam3.json) |
| [center_select](../records/server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/jobs/EXP-L-RECOVERY__medium_center_select_train.json) | 10 轮 · 微调 | [六路 82.400](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_center_select_clean.json) | — |
| [gate](../records/server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/jobs/EXP-L-RECOVERY__medium_gate_train.json) | 10 轮 · 微调 | [六路 82.520](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_gate_clean.json) | — |
| [local_attention](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_local_attention_train.json) | 10 轮 · 微调 | [六路 82.420](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_local_attention_clean.json) | — |

</details>

#### B．在 DITR 上改投影位置和图像可信程度

**为什么做。** 点落在车身边缘，投影偏一点就可能取到路面。L2 在同一套两轮混合条件下尝试向附近搜索、利用深度和拒绝可疑对应。横移试验把标定人为移动 20 厘米。

| 做法 | 正常六路 | 横移 20 厘米 | 判断与下一步 |
|---|---:|---:|---|
| 保留四层融合 | 82.320 | 81.949 | 作为整套系统的参照 |
| 末端只取中心 | 77.377 | 76.462 | 作为下面几种取图方式的直接对照 |
| 允许学习偏移位置 | 78.392 | 77.895 | 比中心高 1.015 和 1.432，可继续查投影误差 |
| 再看局部几何 | 78.711 | 78.155 | 仍落后四层融合，下一次保留强基线的融合位置 |
| 加入图像深度 | 78.756 | 78.196 | 相对几何组只高约 0.04，需要更强的遮挡证据 |
| 可拒绝不可靠匹配 | 79.042 | 78.481 | 追踪拒绝了多少错误匹配，又丢了多少有用点 |

这组还把融合从四层移到了末端，因此与四层基线之间的差距混入了网络结构变化。另一路让点云和图像按不同规则互相补充，单向组 79.094、非对称组 79.249，模糊时为 77.452 和 77.588。加入邻视角先验得到 79.250，再让学生模仿教师预测得到 78.512，后者在十个共同条件都落后。优先保留先验对照。稀疏点云删掉了部分难点，须在两边都保留的点上重算。

<details>
<summary>展开位置搜索和质量判断的 10 次训练与 92 份评测</summary>

| 方法代号 · 点开训练回执 | 训练起点 | 正常输入或纯点 mIoU | 其余条件下的 mIoU · 点分数查回执 |
|---|---|---|---|
| [control](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_control_train.json) | 2 轮 · 微调 | [六路 82.320](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_control_clean.json) | [仅前 66.967](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_control_only_front.json) · [三路 A 76.011](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_triple_a.json) · [三路 B 77.049](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_triple_b.json) · [关闭 62.921](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_control_none.json) · [模糊 80.547](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_blur.json) · [暗光 81.851](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_dark.json) · [暗光加稀疏 81.889](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_dark_sparse.json) · [正后 68.319](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_only_back.json) · [右后 68.464](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_only_back_right.json) · [左后 67.137](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_only_back_left.json) · [左前 67.976](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_only_front_left.json) · [右前 67.779](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_only_front_right.json) · [点稀疏 82.349](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_sparse.json) · [横移 20 厘米 81.949](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_control_tx_020.json) · [偏航 −1° 81.778](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_yaw_m1.json) · [偏航 +1° 81.704](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_yaw_p1.json) · [偏航 −3° 78.656](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_yaw_m3.json) · [偏航 +3° 78.859](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_control_yaw_p3.json) |
| [p_center](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_center_train.json) | 2 轮 · 微调 | [六路 77.377](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_center_clean.json) | [横移 20 厘米 76.462](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_center_tx_020.json) · [偏航 −1° 76.684](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_center_yaw_m1.json) · [偏航 +1° 76.272](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_center_yaw_p1.json) · [偏航 −3° 73.615](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_center_yaw_m3.json) · [偏航 +3° 73.362](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_center_yaw_p3.json) |
| [p_offset](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_offset_train.json) | 2 轮 · 微调 | [六路 78.392](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_offset_clean.json) | [横移 20 厘米 77.895](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_offset_tx_020.json) · [偏航 −1° 77.986](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_offset_yaw_m1.json) · [偏航 +1° 77.830](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_offset_yaw_p1.json) · [偏航 −3° 75.003](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_offset_yaw_m3.json) · [偏航 +3° 74.772](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_offset_yaw_p3.json) |
| [p_geom](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_geom_train.json) | 2 轮 · 微调 | [六路 78.711](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_geom_clean.json) | [横移 20 厘米 78.155](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_geom_tx_020.json) · [偏航 −1° 78.285](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_geom_yaw_m1.json) · [偏航 +1° 78.091](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_geom_yaw_p1.json) · [偏航 −3° 75.222](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_geom_yaw_m3.json) · [偏航 +3° 75.009](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_geom_yaw_p3.json) |
| [p_imgdepth](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_imgdepth_train.json) | 2 轮 · 微调 | [六路 78.756](../records/server_uploads/phase4_full_20261130_r01/20261204_065206_682483_UTC/jobs/EXP-L2__seed_20261101_p_imgdepth_clean.json) | [横移 20 厘米 78.196](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_p_imgdepth_tx_020.json) · [偏航 −1° 78.344](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_imgdepth_yaw_m1.json) · [偏航 +1° 78.119](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_imgdepth_yaw_p1.json) · [偏航 −3° 75.313](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_imgdepth_yaw_m3.json) · [偏航 +3° 75.012](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_imgdepth_yaw_p3.json) |
| [p_reject](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_p_reject_train.json) | 2 轮 · 微调 | [六路 79.042](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_p_reject_clean.json) | [模糊 77.403](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_reject_blur.json) · [暗光 78.667](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_reject_dark.json) · [暗光加稀疏 79.221](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_reject_dark_sparse.json) · [点稀疏 79.582](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_reject_sparse.json) · [横移 20 厘米 78.481](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_p_reject_tx_020.json) · [偏航 −1° 78.609](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_reject_yaw_m1.json) · [偏航 +1° 78.383](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_reject_yaw_p1.json) · [偏航 −3° 75.630](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_reject_yaw_m3.json) · [偏航 +3° 75.376](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_reject_yaw_p3.json) |
| [p_oneway](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_oneway_train.json) | 2 轮 · 微调 | [六路 79.094](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_oneway_clean.json) | [模糊 77.452](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_oneway_blur.json) · [暗光 78.716](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_oneway_dark.json) · [暗光加稀疏 79.222](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_oneway_dark_sparse.json) · [点稀疏 79.590](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_oneway_sparse.json) |
| [p_asym](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_train.json) | 2 轮 · 微调 | [六路 79.249](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_clean.json) | [仅前 69.266](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_only_front.json) · [三路 A 73.157](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_triple_a.json) · [三路 B 73.575](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_triple_b.json) · [关闭 67.363](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_asym_none.json) · [模糊 77.588](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_blur.json) · [暗光 78.866](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_dark.json) · [暗光加稀疏 79.384](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_dark_sparse.json) · [正后 69.227](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_only_back.json) · [右后 69.385](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_only_back_right.json) · [左后 69.279](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_asym_only_back_left.json) · [左前 69.489](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_asym_only_front_left.json) · [右前 69.638](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_only_front_right.json) · [点稀疏 79.753](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L2__seed_20261101_p_asym_sparse.json) |
| [p_prior](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_p_prior_train.json) | 2 轮 · 微调 | [六路 79.250](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_p_prior_clean.json) | [仅前 69.413](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_p_prior_only_front.json) · [三路 A 73.674](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_prior_triple_a.json) · [三路 B 73.964](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_prior_triple_b.json) · [关闭 67.387](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-L2__seed_20261101_p_prior_none.json) · [正后 69.285](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_prior_only_back.json) · [右后 69.599](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_prior_only_back_right.json) · [左后 69.446](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_prior_only_back_left.json) · [左前 69.691](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_prior_only_front_left.json) · [右前 69.761](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-L2__seed_20261101_p_prior_only_front_right.json) |
| [p_distill](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_distill_train.json) | 2 轮 · 微调 | [六路 78.512](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_distill_clean.json) | [仅前 69.174](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_distill_only_front.json) · [三路 A 73.237](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_distill_triple_a.json) · [三路 B 73.531](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_distill_triple_b.json) · [关闭 67.292](../records/server_uploads/phase4_full_20261130_r01/20261204_065206_682483_UTC/jobs/EXP-L2__seed_20261101_p_distill_none.json) · [正后 69.052](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_distill_only_back.json) · [右后 69.406](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_distill_only_back_right.json) · [左后 69.269](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_distill_only_back_left.json) · [左前 69.579](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_distill_only_front_left.json) · [右前 69.508](../records/server_uploads/phase4_full_20261130_r01/20261204_030632_587359_UTC/jobs/EXP-L2__seed_20261101_p_distill_only_front_right.json) |

</details>

#### C．沿用 PTv3，检验点云细节和自主融合

这里的“自主”指项目自己设计如何合并点云和图像，仍沿用 PTv3 和已有的图像特征。点云部分都从头训练两轮。几厘米的小格里常有多个点，把它们压成一个代表点会丢掉边界信息。

| 研究问题 | 具体对照与结果 | 结论与下一步 |
|---|---|---|
| B33/B34 能否找回边界？ | 纯点原版 62.994。额外输入绝对坐标 63.253、相对坐标 62.894，给边界额外监督 63.035 | 绝对坐标平均高 0.259，但行人和交通锥下降。下次单看边界和小类 |
| 让点云与图像共享处理，掉线时更稳吗？ | 自建 A 组与共享版 B 组，六路 79.434 → 74.057，仅前视 39.385 → 53.063，关闭图像 30.202 → 49.463 | 少相机时更好，六路代价大。保留能独立预测的点云分支，分别评测有图与无图 |
| 能把图像帮助传给旁边看不到的点吗？ | C 组关闭传播、固定传播、按可靠程度传播。六路 70.405 / 70.503 / 70.916，仅前视 64.980 / 65.069 / 65.171 | 三行是三份权重。另在同一份可靠性模型内切换传播，六路净少判对 15,294 个点，前视多判对 37,656 个。以后同时记录纠错和误改 |

<details>
<summary>展开纯点与自主融合的 9 次训练与 23 份评测</summary>

| 方法代号 · 点开训练回执 | 训练起点 | 正常输入或纯点 mIoU | 其余条件下的 mIoU · 点分数查回执 |
|---|---|---|---|
| [b9_fresh_lidar](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B33-PTV3__b9_fresh_lidar_train.json) | 2 轮 · 点网从头训 | [62.994](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B33-PTV3__b9_fresh_lidar_point_only.json) | — |
| [ptv3_b33_absolute](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B33-PTV3__ptv3_b33_absolute_train.json) | 2 轮 · 点网从头训 | [63.253](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B33-PTV3__ptv3_b33_absolute_point_only.json) | — |
| [ptv3_b33_relative](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B33-PTV3__ptv3_b33_relative_train.json) | 2 轮 · 点网从头训 | [62.894](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B33-PTV3__ptv3_b33_relative_point_only.json) | — |
| [ptv3_b34_boundary](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B34-PTV3__ptv3_b34_boundary_train.json) | 2 轮 · 点网从头训 | [63.035](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B34-PTV3__ptv3_b34_boundary_point_only.json) | — |
| [autonomy_a_fresh](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE2-PT-01__autonomy_a_fresh_train.json) | 2 轮 · 点网从头训 | [六路 79.434](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE2-PT-01__autonomy_a_fresh_clean.json) | [仅前 39.385](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE2-PT-01__autonomy_a_fresh_only_front.json) · [随机一路 42.886](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE2-PT-01__autonomy_a_fresh_random_one.json) · [三路 A 64.534](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/STAGE2-PT-01__autonomy_a_fresh_triple_a.json) · [关闭 30.202](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/STAGE2-PT-01__autonomy_a_fresh_none.json) |
| [autonomy_b_shared](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/STAGE2-PT-01__autonomy_b_shared_train.json) | 2 轮 · 点网从头训 | [六路 74.057](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/STAGE2-PT-01__autonomy_b_shared_clean.json) | [仅前 53.063](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/STAGE2-PT-01__autonomy_b_shared_only_front.json) · [随机一路 53.655](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/STAGE2-PT-01__autonomy_b_shared_random_one.json) · [三路 A 61.805](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/STAGE2-PT-01__autonomy_b_shared_triple_a.json) · [关闭 49.463](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/STAGE2-PT-01__autonomy_b_shared_none.json) |
| [autonomy_c_prop_off](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_off_train.json) | 2 轮 · 点网从头训 | [六路 70.405](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_off_clean.json) | [仅前 64.980](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_off_only_front.json) · [关闭 63.736](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_off_none.json) |
| [autonomy_c_prop_fixed](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_fixed_train.json) | 2 轮 · 点网从头训 | [六路 70.503](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_fixed_clean.json) | [仅前 65.069](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_fixed_only_front.json) · [关闭 63.614](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_fixed_none.json) |
| [autonomy_c_prop_reliable](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_reliable_train.json) | 2 轮 · 点网从头训 | [六路 70.916](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_reliable_clean.json) | [仅前 65.171](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_reliable_only_front.json) · [关闭 63.794](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_reliable_none.json) |

</details>

#### D．沿用 DITR，检查图像细节、点云输入和融合位置

下表都是两轮微调。正常六路筛选参照为 82.23，单独做过配套对照的行使用自己的参照。几百分之一的差距只供确定下次对照。

| 为什么改 | 这次具体改了什么，六路 mIoU 如何 | 反馈与启示 |
|---|---|---|
| 网格更密能看清小物体吗？ | C33 原网格 82.318，线性加密 82.227。另有频率细化配套对照 82.264 | 仅插值未见提升。频率组只收到对照，缺实验组。不能把线性加密当作跑过 AnchorUp 论文 |
| B1 提高输入分辨率是否有用？ | 整图放大到 518×924 得 82.85。局部高分辨率对照 82.53，局部提图像特征 82.25 | 整图比筛选参照高 0.62，训练和评测同时变，代码现场也有未留存改动。用同一权重区分真实细节和放大效果 |
| B2 / B3 怎样补图像细节？ | 多层 82.03。均匀挑点细化 82.18，按深度挑点 82.44 | 后两者相差 0.26。后续先固定挑点数量，再看边界附近是否少认错 |
| B4 需要重训图像编码器吗？ | 只加小适配层 82.35，用小矩阵调整原权重（LoRA）82.41，全部放开训练 82.21 | 短训里全部放开没有优势。先冻结图像编码器建立可比基线 |
| B7 点云缺少什么形状信息？ | 局部几何 82.24，周期坐标 82.29，按激光线取邻居 82.23，表面方向与弯曲度 82.38，点、格子和距离组合 82.27 | 正常六路差距小。先定位哪类边界被混淆，再加输入 |
| B9 图像信息应在哪里进入？ | 放在编码端 82.409，解码端 82.386。按执行顺序 0 至 3 逐次去掉一层得 80.37 / 82.54 / 82.39 / 82.25，只留一层得 81.59 / 80.42 / 80.06 / 79.04 | 单独保留一层都不及原筛选参照。执行序 0 是约 40 厘米的粗层。后续保留四层对照 |
| B15 让两种证据互补能否改善判断？ | 固定组合 69.59，互补头 69.79 | 组内只高 0.20，两边都换了分类路径。先保留原分类器再隔离新改动 |

<details>
<summary>展开图像与几何输入的 17 次训练与 20 份评测</summary>

| 方法代号 · 点开训练回执 | 训练起点 | 正常输入或纯点 mIoU | 其余条件下的 mIoU · 点分数查回执 |
|---|---|---|---|
| [control](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-C33-ANCHORUP__control_train.json) | 2 轮 · 微调 | [六路 82.318](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-C33-ANCHORUP__control_clean.json) | [仅前 48.654](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-C33-ANCHORUP__control_only_front.json) |
| [b1_grid_2x_linear](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-C33-ANCHORUP__b1_grid_2x_linear_train.json) | 2 轮 · 微调 | [六路 82.227](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-C33-ANCHORUP__b1_grid_2x_linear_clean.json) | [仅前 49.483](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-C33-ANCHORUP__b1_grid_2x_linear_only_front.json) |
| [b3_freqfusion_pair_control](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-B3-PROJECTION__b3_freqfusion_pair_control_train.json) | 2 轮 · 微调 | [六路 82.264](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-B3-PROJECTION__b3_freqfusion_pair_control_clean.json) | [仅前 49.135](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/EXP-R02-B3-PROJECTION__b3_freqfusion_pair_control_only_front.json) |
| [b1_input_518](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-IMG__screen_b1_input_518_train.json) | 2 轮 · 微调 | [六路 82.850](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-IMG__screen_b1_input_518_clean.json) | — |
| [b1_local_hires_control](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-IMG__screen_b1_local_hires_control_train.json) | 2 轮 · 微调 | [六路 82.530](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-IMG__screen_b1_local_hires_control_clean.json) | — |
| [b1_local_hires_dino](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-IMG__screen_b1_local_hires_dino_train.json) | 2 轮 · 微调 | [六路 82.250](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-IMG__screen_b1_local_hires_dino_clean.json) | — |
| [b2_multilayer](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b2_multilayer_train.json) | 2 轮 · 微调 | [六路 82.030](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b2_multilayer_clean.json) | — |
| [b3_uniform_detail](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b3_uniform_detail_train.json) | 2 轮 · 微调 | [六路 82.180](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b3_uniform_detail_clean.json) | — |
| [b3_geometry_depth_detail](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b3_geometry_depth_detail_train.json) | 2 轮 · 微调 | [六路 82.440](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b3_geometry_depth_detail_clean.json) | — |
| [b4_backbone_adapter](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b4_backbone_adapter_train.json) | 2 轮 · 微调 | [六路 82.350](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b4_backbone_adapter_clean.json) | — |
| [b4_backbone_lora](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b4_backbone_lora_train.json) | 2 轮 · 微调 | [六路 82.410](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b4_backbone_lora_clean.json) | — |
| [b4_full_finetune](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b4_full_finetune_train.json) | 2 轮 · 微调 | [六路 82.210](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-IMG__screen_b4_full_finetune_clean.json) | — |
| [b7_local_geom](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-POINT__screen_b7_local_geom_train.json) | 2 轮 · 微调 | [六路 82.240](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-POINT__screen_b7_local_geom_clean.json) | — |
| [b7_fourier_xyz](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b7_fourier_xyz_train.json) | 2 轮 · 微调 | [六路 82.290](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b7_fourier_xyz_clean.json) | — |
| [b7_frnet_1x3_ring](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b7_frnet_1x3_ring_train.json) | 2 轮 · 微调 | [六路 82.230](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b7_frnet_1x3_ring_clean.json) | — |
| [b7_normals_curvature](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b7_normals_curvature_train.json) | 2 轮 · 微调 | [六路 82.380](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b7_normals_curvature_clean.json) | — |
| [b7_point_voxel_range](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b7_point_voxel_range_train.json) | 2 轮 · 微调 | [六路 82.270](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b7_point_voxel_range_clean.json) | — |

</details>

<details>
<summary>展开注入位置与证据组合的 12 次训练与 18 份评测</summary>

| 方法代号 · 点开训练回执 | 训练起点 | 正常输入或纯点 mIoU | 其余条件下的 mIoU · 点分数查回执 |
|---|---|---|---|
| [b9_encoder_residual](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-FUSION-POS__screen_b9_encoder_residual_train.json) | 2 轮 · 微调 | [六路 82.409](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-FUSION-POS__screen_b9_encoder_residual_clean.json) | [零路 36.931](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-FUSION-POS__robust_b9_encoder_residual_cam0.json) · [一路 48.952](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-FUSION-POS__robust_b9_encoder_residual_cam1.json) · [三路 60.648](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-FUSION-POS__robust_b9_encoder_residual_cam3.json) |
| [b9_decoder_residual_matched](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-FUSION-POS__screen_b9_decoder_residual_matched_train.json) | 2 轮 · 微调 | [六路 82.386](../records/server_uploads/phase4_full_20261130_r01/20261207_031418_207906_UTC/jobs/EXP-B-FUSION-POS__screen_b9_decoder_residual_matched_clean.json) | [零路 36.223](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-FUSION-POS__robust_b9_decoder_residual_matched_cam0.json) · [一路 48.338](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-FUSION-POS__robust_b9_decoder_residual_matched_cam1.json) · [三路 60.409](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-FUSION-POS__robust_b9_decoder_residual_matched_cam3.json) |
| [b9_drop_dec0](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_drop_dec0_train.json) | 2 轮 · 微调 | [六路 80.370](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_drop_dec0_clean.json) | — |
| [b9_drop_dec1](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_drop_dec1_train.json) | 2 轮 · 微调 | [六路 82.540](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_drop_dec1_clean.json) | — |
| [b9_drop_dec2](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_drop_dec2_train.json) | 2 轮 · 微调 | [六路 82.390](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_drop_dec2_clean.json) | — |
| [b9_drop_dec3](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_drop_dec3_train.json) | 2 轮 · 微调 | [六路 82.250](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_drop_dec3_clean.json) | — |
| [b9_only_dec0](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_only_dec0_train.json) | 2 轮 · 微调 | [六路 81.590](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_only_dec0_clean.json) | — |
| [b9_only_dec1](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_only_dec1_train.json) | 2 轮 · 微调 | [六路 80.420](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_only_dec1_clean.json) | — |
| [b9_only_dec2](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_only_dec2_train.json) | 2 轮 · 微调 | [六路 80.060](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_only_dec2_clean.json) | — |
| [b9_only_dec3](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_only_dec3_train.json) | 2 轮 · 微调 | [六路 79.040](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-POINT__screen_b9_only_dec3_clean.json) | — |
| [b15_static_evidential](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-QUALITY__screen_b15_static_evidential_train.json) | 2 轮 · 微调 | [六路 69.590](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-QUALITY__screen_b15_static_evidential_clean.json) | — |
| [b15_complement](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-QUALITY__screen_b15_complement_train.json) | 2 轮 · 微调 | [六路 69.790](../records/server_uploads/phase4_full_20261130_r01/20261209_032036_606805_UTC/jobs/EXP-B-QUALITY__screen_b15_complement_clean.json) | — |

</details>

### 1.4　12 月 10 至 13 日，把前面的想法拆开验证

这一批共 30 次训练、73 份评测。先看每组只想回答的那个问题。斜线分隔的数字按表头顺序读。[逐轮损失](../records/analyses/redesign_20261213_epochs.csv)是抽样记录，[逐项差值](../records/analyses/redesign_20261213_comparisons.csv)可查具体对照。

**沿用 DITR 作者权重微调。** 前两项做六轮，第三项做十轮。F0 训练时随机留一路，M1 用六路，两行不能互当对照。

| 要查的问题 | 实际改动 | 同组 mIoU | 下一步 |
|---|---|---|---|
| 短训 F0，没图的点会影响有图的点吗？ | 两组都只从有效点取最大值。改进组还改了图像赋值，并只让有效行经过图像投影层 | 六路 81.108 → 81.613，仅前视 74.044 → 74.171，关闭 72.469 → 72.789 | 六路高约 0.51。两处一起改，后面要在完整训练中再看。与 50 轮 F0 分开 |
| M1，学过模糊图后，还需要要求清晰图和模糊图预测相近吗？ | 原图、加模糊训练、再加一致性约束三组 | 模糊图 78.959 / 79.869 / 80.114，清晰图 82.650 / 82.477 / 82.801 | 一致性额外提高 0.245，清晰图也高 0.324。未见额外抗模糊优势，未过原定 0.30 触发线 |
| D1，同一图像块被很多点重复使用会有害吗？ | 从每点计一次改成每个图像块计一次 | 六路 82.511 → 82.571，仅前视 48.436 → 48.381，关闭 36.656 → 36.208 | 效果随输入变，保留逐点方式对照 |

<details>
<summary>展开隔离、模糊和去重的 7 次训练与 21 份评测</summary>

| 方法代号 · 点开训练回执 | 训练起点 | 正常输入或纯点 mIoU | 其余条件下的 mIoU · 点分数查回执 |
|---|---|---|---|
| [valid_both](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F0-ISOLATED__valid_both_train.json) | 6 轮 · 微调 | [六路 81.108](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F0-ISOLATED__valid_both_clean.json) | [仅前 74.044](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F0-ISOLATED__valid_both_only_front.json) · [关闭 72.469](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F0-ISOLATED__valid_both_none.json) |
| [valid_isolated](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F0-ISOLATED__valid_isolated_train.json) | 6 轮 · 微调 | [六路 81.613](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F0-ISOLATED__valid_isolated_clean.json) | [仅前 74.171](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F0-ISOLATED__valid_isolated_only_front.json) · [关闭 72.789](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F0-ISOLATED__valid_isolated_none.json) |
| [redesign_blur_clean](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_clean_train.json) | 6 轮 · 微调 | [六路 82.650](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_clean_clean.json) | [仅前 48.895](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_clean_only_front.json) · [模糊 78.959](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_clean_redesign_blur.json) |
| [redesign_blur_exposed](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_exposed_train.json) | 6 轮 · 微调 | [六路 82.477](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_exposed_clean.json) | [仅前 52.039](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_exposed_only_front.json) · [模糊 79.869](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_exposed_redesign_blur.json) |
| [redesign_blur_consistency](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_consistency_train.json) | 6 轮 · 微调 | [六路 82.801](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_consistency_clean.json) | [仅前 52.106](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_consistency_only_front.json) · [模糊 80.114](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-M1-APPEARANCE__redesign_blur_consistency_redesign_blur.json) |
| [redesign_point_votes](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-D1-VOTES__redesign_point_votes_train.json) | 10 轮 · 微调 | [六路 82.511](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-D1-VOTES__redesign_point_votes_clean.json) | [仅前 48.436](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-D1-VOTES__redesign_point_votes_only_front.json) · [关闭 36.656](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-D1-VOTES__redesign_point_votes_none.json) |
| [redesign_patch_votes](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-D1-VOTES__redesign_patch_votes_train.json) | 10 轮 · 微调 | [六路 82.571](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-D1-VOTES__redesign_patch_votes_clean.json) | [仅前 48.381](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-D1-VOTES__redesign_patch_votes_only_front.json) · [关闭 36.208](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-D1-VOTES__redesign_patch_votes_none.json) |

</details>

**用 PTv3 从头训练点云部分，项目自行设计修正和传播规则。**

| 问题和轮数 | 怎么做、怎么测 | 反馈与启示 |
|---|---|---|
| P1 · 10 轮，局部形状有用吗？ | 纯点原版 73.906，加逐点修正头 74.281，改用相对中心的位置、点数和半径 74.223 | 中心化比相同容量的逐点头低 0.058。先控制新增参数，再判断几何本身的作用 |
| F2 · 10 轮，图像误差要不要影响点网学习？ | 让误差传回点网 vs 阻断这条路径。六路 79.772 / 79.499，仅前视 74.926 / 74.785，关闭 74.121 / 74.062 | 三项差异的场景区间都跨 0。联合组仅前视时图像改对 256,270 点、改错 129,015 点。下次加同样大小的纯点头比较 |
| B34 · 2 轮，再查边界监督 | 新批纯点 63.597，旧批同名 63.035 | 新批缺同批原版，不能将两批分差算作边界收益 |
| VISPROP · 2 轮，传播是否还能帮到前视？ | 关闭、固定、按可靠程度传播。仅前视 64.992 / 65.516 / 65.137，关闭图像 63.724 / 64.069 / 63.733 | 固定传播组关图也更高。用同一份权重切换传播再看，防止把训练差异误算为传播收益 |
| 区域融合 · 2 轮，要不要借用周围图像？ | 依次用本点语义、加细节、邻域平均、按相似程度加权、再加辅助监督。六路 74.876 / 75.648 / 75.543 / 75.483 / 75.553，仅前视 56.012 / 53.310 / 51.514 / 50.816 / 45.322 | 只加细节时六路最好，前视反而退步。先保留本点对照，单独统计邻域误改 |

<details>
<summary>展开点云结构和自主融合的 14 次训练与 31 份评测</summary>

| 方法代号 · 点开训练回执 | 训练起点 | 正常输入或纯点 mIoU | 其余条件下的 mIoU · 点分数查回执 |
|---|---|---|---|
| [b9_fresh_lidar](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-P1-LOCAL-STRUCTURE__b9_fresh_lidar_train.json) | 10 轮 · 点网从头训 | [73.906](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-P1-LOCAL-STRUCTURE__b9_fresh_lidar_point_only.json) | — |
| [ptv3_redesign_pointwise](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-P1-LOCAL-STRUCTURE__ptv3_redesign_pointwise_train.json) | 10 轮 · 点网从头训 | [74.281](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-P1-LOCAL-STRUCTURE__ptv3_redesign_pointwise_point_only.json) | — |
| [ptv3_redesign_lss](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-P1-LOCAL-STRUCTURE__ptv3_redesign_lss_train.json) | 10 轮 · 点网从头训 | [74.223](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-P1-LOCAL-STRUCTURE__ptv3_redesign_lss_point_only.json) | — |
| [autonomy_redesign_residual_joint](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F2-RESIDUAL__autonomy_redesign_residual_joint_train.json) | 10 轮 · 点网从头训 | [六路 79.772](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F2-RESIDUAL__autonomy_redesign_residual_joint_clean.json) | [仅前 74.926](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F2-RESIDUAL__autonomy_redesign_residual_joint_only_front.json) · [关闭 74.121](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F2-RESIDUAL__autonomy_redesign_residual_joint_none.json) |
| [autonomy_redesign_residual_isolated](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F2-RESIDUAL__autonomy_redesign_residual_isolated_train.json) | 10 轮 · 点网从头训 | [六路 79.499](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F2-RESIDUAL__autonomy_redesign_residual_isolated_clean.json) | [仅前 74.785](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F2-RESIDUAL__autonomy_redesign_residual_isolated_only_front.json) · [关闭 74.062](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-F2-RESIDUAL__autonomy_redesign_residual_isolated_none.json) |
| [ptv3_b34_boundary](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-B34-PTV3__ptv3_b34_boundary_train.json) | 2 轮 · 点网从头训 | [63.597](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-B34-PTV3__ptv3_b34_boundary_point_only.json) | — |
| [autonomy_c_prop_off](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_off_train.json) | 2 轮 · 点网从头训 | 未收齐 | [仅前 64.992](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_off_only_front.json) · [关闭 63.724](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_off_none.json) |
| [autonomy_c_prop_fixed](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_fixed_train.json) | 2 轮 · 点网从头训 | 未收齐 | [仅前 65.516](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_fixed_only_front.json) · [关闭 64.069](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_fixed_none.json) |
| [autonomy_c_prop_reliable](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_reliable_train.json) | 2 轮 · 点网从头训 | 未收齐 | [仅前 65.137](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_reliable_only_front.json) · [关闭 63.733](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R02-HET-VISPROP__autonomy_c_prop_reliable_none.json) |
| [autonomy_region_semantic](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_semantic_train.json) | 2 轮 · 点网从头训 | [六路 74.876](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_semantic_clean.json) | [仅前 56.012](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_semantic_only_front.json) · [关闭 52.782](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_semantic_none.json) |
| [autonomy_region_point](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_point_train.json) | 2 轮 · 点网从头训 | [六路 75.648](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_point_clean.json) | [仅前 53.310](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_point_only_front.json) · [关闭 49.158](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_point_none.json) |
| [autonomy_region_mean](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_mean_train.json) | 2 轮 · 点网从头训 | [六路 75.543](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_mean_clean.json) | [仅前 51.514](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_mean_only_front.json) · [关闭 47.198](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_mean_none.json) |
| [autonomy_region_affinity](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_affinity_train.json) | 2 轮 · 点网从头训 | [六路 75.483](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_affinity_clean.json) | [仅前 50.816](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_affinity_only_front.json) · [关闭 46.527](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_affinity_none.json) |
| [autonomy_region_affinity_aux](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_affinity_aux_train.json) | 2 轮 · 点网从头训 | [六路 75.553](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_affinity_aux_clean.json) | [仅前 45.322](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_affinity_aux_only_front.json) · [关闭 42.734](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_affinity_aux_none.json) |

</details>

**在 DITR 上微调两轮，检查位置误差与信息写入。** 这里的 R03、R04 是旧实验代号，与后面的论文候选编号分开使用。

| 问题 | 改动与成绩 | 结论与启示 |
|---|---|---|
| R03，能单独判断图像是否有用吗？ | 独立调权，六路 79.263、前视 69.281。另把位置偏移改成按米表示，六路 78.256、横移 20 厘米 77.844、前视 68.722 | 两个改动分别缺同批原版，保留绝对分，不借早期 L2 分数归因 |
| R04，搜索范围随几何变化有用吗？ | 固定和按几何调节范围。六路 78.287 / 78.297，横移 77.890 / 77.886，前视 68.721 / 68.716 | 差距很小且方向不同，先定位偏移和遮挡高发处 |
| R04，优先细化深度变化大的像素吗？ | 均匀选点与优先选深度突变处，六路 77.396 / 77.381，前视 69.149 / 69.123 | 后者没有领先。保留均匀选点，补无细化对照才能判断细化本身 |
| R04，图像只写进一层够吗？ | 四层都写、只写最细层、按图像支持程度选层。六路 81.780 / 77.255 / 81.542，前视 71.480 / 70.783 / 71.566 | 选层优于只写最细层，六路仍落后四层。减少计算行数能否提速还要量实际耗时 |

<details>
<summary>展开对应与写入层选择的 9 次训练与 21 份评测</summary>

| 方法代号 · 点开训练回执 | 训练起点 | 正常输入或纯点 mIoU | 其余条件下的 mIoU · 点分数查回执 |
|---|---|---|---|
| [p_asym_independent](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R03-INDEPENDENT-GATE__seed_20261101_p_asym_independent_train.json) | 2 轮 · 微调 | [六路 79.263](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R03-INDEPENDENT-GATE__seed_20261101_p_asym_independent_clean.json) | [仅前 69.281](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R03-INDEPENDENT-GATE__seed_20261101_p_asym_independent_only_front.json) |
| [p_offset_metric](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R03-METRIC-OFFSET__seed_20261101_p_offset_metric_train.json) | 2 轮 · 微调 | [六路 78.256](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R03-METRIC-OFFSET__seed_20261101_p_offset_metric_clean.json) | [仅前 68.722](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R03-METRIC-OFFSET__seed_20261101_p_offset_metric_only_front.json) · [横移 20 厘米 77.844](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R03-METRIC-OFFSET__seed_20261101_p_offset_metric_tx_020.json) |
| [p_offset_cov_constant](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-CALIBRATION-COVARIANCE__seed_20261101_p_offset_cov_constant_train.json) | 2 轮 · 微调 | [六路 78.287](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-CALIBRATION-COVARIANCE__seed_20261101_p_offset_cov_constant_clean.json) | [仅前 68.721](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-CALIBRATION-COVARIANCE__seed_20261101_p_offset_cov_constant_only_front.json) · [横移 20 厘米 77.890](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-CALIBRATION-COVARIANCE__seed_20261101_p_offset_cov_constant_tx_020.json) |
| [p_offset_cov_geometry](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-CALIBRATION-COVARIANCE__seed_20261101_p_offset_cov_geometry_train.json) | 2 轮 · 微调 | [六路 78.297](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-CALIBRATION-COVARIANCE__seed_20261101_p_offset_cov_geometry_clean.json) | [仅前 68.716](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-CALIBRATION-COVARIANCE__seed_20261101_p_offset_cov_geometry_only_front.json) · [横移 20 厘米 77.886](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-CALIBRATION-COVARIANCE__seed_20261101_p_offset_cov_geometry_tx_020.json) |
| [p_detail_uniform](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-PIXEL-DETAIL__seed_20261101_p_detail_uniform_train.json) | 2 轮 · 微调 | [六路 77.396](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-PIXEL-DETAIL__seed_20261101_p_detail_uniform_clean.json) | [仅前 69.149](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-PIXEL-DETAIL__seed_20261101_p_detail_uniform_only_front.json) |
| [p_detail_geometry](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-PIXEL-DETAIL__seed_20261101_p_detail_geometry_train.json) | 2 轮 · 微调 | [六路 77.381](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-PIXEL-DETAIL__seed_20261101_p_detail_geometry_clean.json) | [仅前 69.123](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-PIXEL-DETAIL__seed_20261101_p_detail_geometry_only_front.json) |
| [b25_route_dense](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-DECODER-ROUTE__b25_route_dense_train.json) | 2 轮 · 微调 | [六路 81.780](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-DECODER-ROUTE__b25_route_dense_clean.json) | [仅前 71.480](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-DECODER-ROUTE__b25_route_dense_only_front.json) |
| [b25_route_fixed](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-DECODER-ROUTE__b25_route_fixed_train.json) | 2 轮 · 微调 | [六路 77.255](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-DECODER-ROUTE__b25_route_fixed_clean.json) | [仅前 70.783](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-DECODER-ROUTE__b25_route_fixed_only_front.json) |
| [b25_route_support](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-DECODER-ROUTE__b25_route_support_train.json) | 2 轮 · 微调 | [六路 81.542](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-DECODER-ROUTE__b25_route_support_clean.json) | [仅前 71.566](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/EXP-R04-DECODER-ROUTE__b25_route_support_only_front.json) |

</details>

<a id="long"></a>

### 1.5　12 月 5 至 25 日，完整训练 50 轮的七次实验

按研究阶段把较早完成的 P0 放回纯点组。**7 次训练，七次的主要终评已齐。E01 占一次训练、九项终评。** 同一份模型可以保存最佳轮和最后一轮，也可以测多种工况，都只算一次训练。50 轮组均为单卡、每批 12 帧。表中点击分数查看对应的评测摘要，点击“曲线”查看每轮数据。

#### ① 只用点云，P0 和 P0′ 到底差在哪？

两次都用 PTv3 的基础网络，随机初始化、种子 28024989，各自从头训练。**P0 走作者程序，P0′ 走项目程序。** 后者把训练、逐轮记录、挑选权重和还原原始点的步骤接入我们自己的实验代码，方便后续只替换一个模块。没有把 P0 的参数拿来接着练，也没有在 P0′ 里加新算法。

| 用途与回传 | 成功更新次数 | 最佳普通验证 | 最佳权重单次终评 | 同权重十次终评 |
|---|---:|---|---:|---:|
| [论文复现版 PTv3](../reproduction/ptv3/README.md)（P0） · [训练](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/PTV3-OFFICIAL-NUSCENES__train.json) | 117,155 | 78.17，轮号未留存 | 未收齐 | [80.62](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/PTV3-OFFICIAL-NUSCENES__scratch.json) |
| [项目对照版 PTv3](../full_training/experiments/point/_ptv3_base/README.md)（P0′） · [训练](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/point-_ptv3_base/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/point-_ptv3_base/epochs.csv) | 117,152 | 78.2045，第 45 轮 | [78.4536](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/point-_ptv3_base/eval/summary.json) | [80.0176](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/point-_ptv3_base/eval_tta10/summary.json) |

**怎么用。** 核对论文复现看 P0。检验项目里的点云改动，优先找相同训练程序和相同评测方式的 P0′。同样用十次预测时，P0′ 比 P0 低 0.6024 个百分点，采样、执行环境和成功更新数都不完全相同，无法归因于单一原因。只有 P0′ 同一份权重的 78.4536 → 80.0176 能说明多次预测的收益，增加 **1.5640**，耗时从 2,211 秒增至 24,995 秒，约 11.3 倍。

旧版 FSC 选用的 **T0 就是 P0 的最佳权重**。插入修正头前，先在 FSC 的同一路径测一次纯点分数 O。P0′ 的 78.4536 不能代填 O。

<a id="fusion50"></a>

#### ② 沿用 DITR，图像缺失时，过滤无效信息能否保住精度？

本组种子为 24549500。三次训练均从头学习点云和融合部分，使用预训练后冻结的图像编码器。正式结果均为 **nuScenes-lidarseg 验证集、原始点、单次预测**。后三列使用同一行指定的权重。E01 两行属于同一次训练。

| 实验与权重 | 训练记录 | 六路 | 仅前视 | 屏蔽全部图像对应（`none`） |
|---|---|---:|---:|---:|
| D0 · 项目原版 DITR，最佳第 42 轮 | [训练](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/D0/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/D0/epochs.csv) | [82.4053](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/D0/eval_single/clean/summary.json) | [50.7669](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/D0/eval_single/only_front/summary.json) | [40.4011](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/D0/eval_single/none/summary.json) |
| F0 · 过滤无效信息，最佳第 43 轮 | [训练](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/F0-masked_max_valid_rows/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/F0-masked_max_valid_rows/epochs.csv) | [81.9041](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/F0-masked_max_valid_rows/eval/masked_max_valid_rows/clean/summary.json) | [46.8727](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/F0-masked_max_valid_rows/eval/masked_max_valid_rows/only_front/summary.json) | [34.1054](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/F0-masked_max_valid_rows/eval/masked_max_valid_rows/none/summary.json) |
| **E01 · V3 基线，末轮 50，主结果** | [训练](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/epochs.csv) | [81.2581](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/last/tta1/clean/main/summary.json) | [52.3705](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/last/tta1/only_front/main/summary.json) | [42.2774](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/last/tta1/none/main/summary.json) |
| E01 · 同一次训练，最佳第 32 轮，辅助结果 | 同上 | [82.5635](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/best/tta1/clean/main/summary.json) | [50.7818](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/best/tta1/only_front/main/summary.json) | [40.5698](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/best/tta1/none/main/summary.json) |

- **[原版 D0](../full_training/experiments/fusion/_ditr_base/README.md)** 用作者的四层融合方式建立项目内对照。仅前视就比六路低 31.6385。正常精度和相机减少后的表现要一起看。D0、F0 首批终评中断，表中使用后来对原权重的补评。
- **[50 轮 F0](../full_training/experiments/fusion/invalid_visual_isolation/README.md)** 在一组点里只从有图的点取图像特征，也只把图像写给有效点。相比 D0，六路低 0.5012，场景区间 [−1.0074, +0.3706] 跨 0。仅前视低 **3.8942**，`none`（屏蔽全部图像对应）低 **6.2957**。重评还修订了越界过滤。只做这套过滤没能解决缺图，后续应分开检验“怎样汇总”和“写给谁”。
- **[E01 的完整分析](../records/experiments/v3_stage1_20261221_r02/README.md)** 对照 D0 最佳，E01 最佳在三列分别高 0.1582、0.0149、0.1687 个百分点，配对区间都跨零。优先复用现有基线。E01 自己的最佳轮比末轮六路高 1.3054，前视却低 1.5887，屏蔽时低 1.7075。原 V3 以末轮单次为主，不能因看过结果再换轮次。
- **十次增强另列。** 同一末轮按表中列序依次为 82.3263、55.2018、43.8412。三项共 53.68 小时，占九项终评用时的 84.25%。三种条件均有提高，六路与仅前视仍相差 27.12 个百分点。

**查缺图到底损失在哪里。** 固定 E01 末轮，先按六台相机的原始投影划分相同的点，再关掉五台。前相机能投到的点优先归入第一组。几何上投进画面不保证没有遮挡。

| 原始分区 | 标注点数 | 六路 | 仅前视 | 屏蔽全部图像对应（`none`） | 从六路变仅前视 |
|---|---:|---:|---:|---:|---:|
| 前视能投到 | 16,821,953 | 76.80 | 76.21 | 35.30 | −0.59 |
| 只能投到其他相机 | 98,815,808 | 82.39 | 47.25 | 41.64 | −35.13 |
| 六路都投不到 | 34,610,789 | 75.59 | 53.83 | 46.05 | −21.76 |

从六路切到仅前视，全场少认对 8,155,771 个点，其中第二组净减少 7,354,521 个，占 90.18%。第三组里，卡车被认成小汽车的次数从 6,204 增至 177,753。第三组 mIoU 下降 21.76 个百分点，整体准确率只下降 2.28 个百分点。地面点多，容易掩盖车辆等类别的退步。原始投影分组与距离分组不能相加，净差也无法拆出每个点的对错转换。见[分区和距离](../records/analyses/e01_20261225/metrics.csv)及[主要错误](../records/analyses/e01_20261225/errors.csv)。

#### ③ 固定 DINOv2，在前视图上单独测图像细节

这是项目自建的图像任务，用激光点投到照片上的类别作为答案。相机固定为正前方，输入 378×672，种子 24549500，两项均用第 22 轮最佳权重。只比较相同的稀疏标注位置。

| 方法、动机与改动 | 训练记录 | 稀疏 mIoU | mAcc | OA |
|---|---|---:|---:|---:|
| [RGB 原版](../full_training/experiments/image/_rgb_base/README.md) · 只用图像模型最后一层判断类别 | [训练](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core_rgb_retry/rgb-_rgb_base/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core_rgb_retry/rgb-_rgb_base/epochs.csv) | [59.9990](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core_rgb_retry/rgb-_rgb_base/eval/summary.json) | 71.64 | 90.63 |
| [SD 语义与细节](../full_training/experiments/image/rgb_feature_variants/README.md) · 从第 12、18 层取特征，把局部平均和偏离平均的细节分开，补回最后一层 | [训练](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/rgb-rgb_feature_variants-semantic_detail/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/rgb-rgb_feature_variants-semantic_detail/epochs.csv) | [61.9937](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/rgb-rgb_feature_variants-semantic_detail/eval/summary.json) | 73.80 | 91.71 |

**反馈。** SD 高 **1.9947**，场景区间 [+1.4716, +2.8200]。150 个场景中 111 个改善，16 类中 15 类上升，工程车低 4.58。可训练参数从 133,264 增到 363,952，评测从 114.8 秒增到 122.8 秒。要验证“分开语义和细节”本身有没有用，下一步应保持取图层数和参数量一致，只取消细节分解。全场点云收益需另测。

<details>
<summary>展开 20 份终评的完整指标和计算开销</summary>

每行是一份已回传的终评。mAcc 和 OA 同样以百分数表示。末列取回执的计时范围，不同程序的计时起止点可能不同。点击前表的分数查看逐类数据。

| 模型与权重 | 评测范围 | mIoU | mAcc | OA | 计时（秒） |
|---|---|---:|---:|---:|---:|
| P0 · 最佳 | 十次 · 纯点 | 80.62 | 86.63 | 94.73 | — |
| SD · 最佳 | 前视稀疏 | 61.9937 | 73.80 | 91.71 | 122.8 |
| RGB · 最佳 | 前视稀疏 | 59.9990 | 71.64 | 90.63 | 114.8 |
| P0′ · 最佳 | 单次 · 纯点 | 78.4536 | 86.01 | 94.20 | 2210.9 |
| P0′ · 最佳 | 十次 · 纯点 | 80.0176 | 86.75 | 94.56 | 24994.7 |
| D0 · 最佳 | 单次 · 六路 | 82.4053 | 89.66 | 94.70 | 6451.7 |
| F0 · 最佳 | 单次 · 六路 | 81.9041 | 89.90 | 94.67 | 6491.3 |
| D0 · 最佳 | 单次 · 仅前视 | 50.7669 | 57.57 | 88.74 | 6412.9 |
| F0 · 最佳 | 单次 · 仅前视 | 46.8727 | 52.84 | 87.10 | 6582.4 |
| D0 · 最佳 | 单次 · 屏蔽全部图像对应（`none`） | 40.4011 | 47.21 | 86.74 | 6327.5 |
| F0 · 最佳 | 单次 · 屏蔽全部图像对应（`none`） | 34.1054 | 40.18 | 84.18 | 6583.1 |
| E01 · 末轮 | 单次 · 六路 | 81.2581 | 89.83 | 94.70 | 5965.4 |
| E01 · 末轮 | 单次 · 仅前视 | 52.3705 | 59.35 | 89.27 | 6044.0 |
| E01 · 末轮 | 单次 · 屏蔽全部图像对应（`none`） | 42.2774 | 49.17 | 87.57 | 6018.6 |
| E01 · 最佳 | 单次 · 六路 | 82.5635 | 89.09 | 94.66 | 5974.3 |
| E01 · 最佳 | 单次 · 仅前视 | 50.7818 | 57.44 | 88.77 | 6011.5 |
| E01 · 最佳 | 单次 · 屏蔽全部图像对应（`none`） | 40.5698 | 47.29 | 86.92 | 6098.5 |
| E01 · 末轮 | 十次 · 六路 | 82.3263 | 90.19 | 94.87 | 64274.7 |
| E01 · 末轮 | 十次 · 仅前视 | 55.2018 | 61.15 | 90.09 | 64756.3 |
| E01 · 末轮 | 十次 · 屏蔽全部图像对应（`none`） | 43.8412 | 49.62 | 88.09 | 64212.6 |

[E01 配对差值和区间](../records/analyses/e01_20261225/paired.csv) · [按类别和场景看详细分析](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/analyses/core_batch_observation_20261221.md)。每次按场景成对抽样，先合并各场景的分类计数再取各类平均。涉及 E01 的比较重抽 2,000 次，其余 50 轮配对比较重抽 5,000 次。结果只代表固定权重在验证集上的波动。

</details>

### 1.6　只做诊断的项目，以及没有跑出成绩的尝试

**先查点和照片能不能对上。** 这是项目自建的五项几何测量，使用 nuScenes 验证集 6,019 帧，统计 208,978,400 个原始点，包含没有语义标签的点。这里至少投到一台相机的比例是 55.57%。上一节只看有标签的点，覆盖约 76.96%。两组分母不同，均不能当成分割精度。

| 点开查看原始摘要 | 做法与读数 | 对后续的影响 |
|---|---|---|
| [相机朝向偏差](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/geometry-yaw/summary.json) | 看图像边缘是否与点对齐，用留出的一部分点检查修正值。无偏差时误修率由 60.01% 降至 8.89%。模拟 −1° 时平均截断误差由 7.815 降到 6.187 像素 | 保留“不修正”的选择，同时报告正常输入被误改的比例 |
| [相机横移](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/geometry-translation/summary.json) | 模拟横移 +20 厘米，同时估计角度和位移。近处误差 14.775 → 13.337 像素，远处 1.942 → 4.201 | 远处变差，且各方法有效点数略异。按距离和共同点集比较 |
| [遮挡筛选](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/geometry-visibility/summary.json) | 在投影附近 3×3 像素内比较深度，保留 99.114% 图内点 | 规则内零冲突不能证明真实遮挡全判对。还要看误删的点 |
| [多相机重叠](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/geometry-multicam/summary.json) | 比较同一点有多台相机可选时的分配。9,844,893 个点有至少两路几何投影 | 单列重叠区，再看全场能受益多少。此处没有语义准确率 |
| [拍摄与扫描时差](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/geometry-timesync/summary.json) | 尝试用上一帧位置补偿。36,114 个相机观测中成功补偿 0 个 | 没有有效比较，先查前一帧索引、时间间隔和位置数据 |

跨数据集只完成过覆盖检查。[SemanticSTF](../records/experiments/het_d1_semanticstf_val_20261201/summary.json) 的 250 帧中，原生有效点前视覆盖 8.80%。[SemanticKITTI](../records/experiments/het_p2_sk_native_frame08_20261201/summary.json) 的序列 08 首帧为 15.04%。两项都用于判断可用图像的范围，不填入论文 mIoU 表。

**12 月 18 至 21 日批次的失败和补跑。** 没有进入有效训练的任务保留失败原因，成绩留空。详见[批次核查](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/analyses/core_batch_observation_20261221.md)。

| 尝试与日志 | 原因、改动和预定对照 | 目前能得出的结论 |
|---|---|---|
| [纯点整网](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/job_records/point-full_point_model-full/batch.log) | 在 PTv3 上组合局部几何、恢复细节和模拟稀疏输入，计划与 P0′ 同条件评原始点 | 首次更新前退出。检查可能把刚开始的学习率与峰值比较，先核实参数分组和调度 |
| [局部图像匹配](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/job_records/matching-local/batch.log) | 在投影周围搜索更合适的图像位置，计划比较中心采样和局部候选的误差 | 创建图像模型时找不到离线权重，需核对缓存和加载入口 |
| [RGB 原任务](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/job_records/rgb-_rgb_base/batch.log) | 为 SD 取得同一前视点集的对照。早期加载权重失败，随后又遇到离线环境变量作用域错误 | 单独重试已完成。只计 1 次成功训练，使用 1.5 节的 RGB 结果 |

<details>
<summary>历史批次如何去重，早期回执和更正到哪里找</summary>

- 截至 12 月 13 日的[旧汇总](../records/analyses/all_job_receipts.csv)共有 574 份文件，按批次和任务名得到 535 个任务。成功训练 95 次、评测 271 次、诊断 61 次，另有阻塞 101、失败 4、复用 3。加上 11 月另存的 17 条，历史评测明细共 288 条。短训 284 条（本章折叠表 269 条，11 月早期回传 17 条，其中 2 条与本表重复，新增 15 条）、P0 终评 1 条、直接用作者权重 3 条。另存的 DITR 82.48 单列。P0 同时出现在 95 次训练和 7 次完整训练里，只计一次。
- 12 月 10 日批次最终有 129 个任务，[103 个完成](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/progress.json)中含 30 次训练与 73 次评测。另有 [23 个阻塞](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/blocked.json)和 3 个复用。12 月 11、12、13 日回传是同批不同时间的进度。原提及的 184 项缺逐条清单。
- [逐项追溯](audits/cleanup_20261216/CODEX_TRAINING_TRACE_95_20261216.csv)中，训练 24 次点网随机初始化、71 次继续训练。P1 三组均从头训练。B9 的第 0 个解码步骤对应代码中的 dec3。部分执行现场有未归档改动，见[缺证记录](audits/cleanup_20261216/EVIDENCE_GAPS.md)。
- [历史分析](RESEARCH_PLAN.md)保留每组的原始设计、执行偏差、速度与类别变化。[改版前的完整总表](https://github.com/66322/pointcloud/blob/06f8330c56efdbcf46bf33f135c0024587761eb1/docs/EXPERIMENTS.md)可查旧队列、失败任务编号、版本更正、复用记录和当时的资源开销。早期方案数、任务数、评测数均不能代替独立训练数。

</details>

<a id="running"></a>

## 第二章　正在进行的实验

### 2.1　E02 正在运行，等待新的训练与评测记录

**12 月 25 日，用户确认 E02 仍在跑。** 最近一份带步数的队列记录来自当天 18:07:11（北京时间），任务为 `v3_stage1_20261221_r02/E02_s1_f05a_v3_r01`。其中 18:02:37 的训练日志显示第 1 轮已尝试 2,300 步，完成 2,298 次更新。那时尚无完整轮次或终评回执。本次 GitHub 上传只有 E01，不能据这条旧日志推算 E02 现在的轮数、完成时间或成绩。无需重新启动。

### 2.2　这次队列怎样计数

E01 的九项已移到[第一章](#fusion50)。E02 按原版 V3 登记两份权重各测三种条件，合计六次。每次同时输出三个结果，保存为不同文件。三份结果共用一次前向。统计完成数时要查齐同一次的三个头，不能加成 18 次评测。训练期间每轮的普通验证另计。

### 2.3　E02 要回答的问题，图像能否只在有帮助时改答案？

**从哪里改起。** [F05a-V3](../full_training/experiments/v3/slots.json) 是项目在 PTv3 和 DITR 代码上设计的改法。E01 在恢复点云细节的过程中分四层加入图像。E02 让点云先独立给出每类的分数，只有投影合法的地方才让图像补一笔。两部分一起训练，纯点部分的参数也可能被改变。

[执行版本模型](https://github.com/66322/pointcloud/blob/84390cb6ac9500e3cc4e03c7f56032135e3152bf/full_training/experiments/fusion/point_independent_correction/model.py)取消 DITR 四次中间图像注入，把四个尺度的点和图像特征各压到 32 维，拼成 256 维，经 64 维隐层输出 16 类修正量。门控还看点云预测的不确定性和有效视角数。点云与融合共同受监督。一次对比能评价这套组合，无法单独评价其中某一层。

| 读哪两个结果 | 要核对的内容 | 能回答什么 |
|---|---|---|
| 最终预测 `fused` 对 E01 | 同一轮次角色、同一图像条件、单次预测，按 150 个场景配对 | 整套新做法是否优于原先四层融合 |
| 最终预测对修正前 `point_head` | 对齐同一帧的同一个原始点，数两边都对、改对、改错、两边都错。再按第一章的三个分区、距离、类别拆开 | 哪些地方图像有帮助，哪里反而带来错误 |
| `closed_vision` 对 `point_head` | [执行版本](https://github.com/66322/pointcloud/blob/84390cb6ac9500e3cc4e03c7f56032135e3152bf/full_training/experiments/fusion/point_independent_correction/evaluate.py)复用了同一预测，先核对 `comparison.hard_checks` 及 `none` 下的输出 | 两者一致是构造结果。只有研究物理零相机时，才另查是否真正跳过读图和编码 |
| `point_head` 对 C03 | 若要判断一起训练会不会损伤纯点能力，需用同种子独立训练的纯点模型作参照 | P0 和 P0′ 的种子、训练程序不同，不能替代这一对照 |

**拿到回传先做什么。** 查 `comparison.transitions` 的改对、改错和净改对，按类别、距离和有效视角数检查损失来源。按执行版本，摘要应给出全场转换数。不同分组的两张混淆矩阵无法恢复逐点变化，缺分组转换时标为待补，必要时同权重补统计。

<a id="next"></a>

## 第三章　后续的实验规划

**先看一辆停在路边的卡车。** 点落在车身边缘，对应的图像位置却可能偏到路面上。我们有三个机会把它认对。点云网络可以从车身形状认出它，融合网络可以在投影附近找到车身，训练时还可以利用图像里的车辆轮廓，让落在同一辆车上的点互相印证。三种办法解决的问题不同，值得同时研究。

**下一轮建议直接做一套完整模型。** 把 DITR 的 PTv3 换成 LitePT-S，保留四层图像融合，让每个点在附近几块图像中选择证据，也允许它拒绝图像。另一路研究只在训练时利用物体轮廓，看看推理时只看点云能保留多少收益。后续实验不设数量上限，这些建议尚未排队。前期可以一次改多个地方，先看组合能否解决问题，取得收益后再拆开验证。

[要跑哪些论文](#papers-next) · [为什么换掉 PTv3](#lite-in-ditr) · [怎样找准图像区域](#point-region) · [怎样借用物体轮廓](#mask-training) · [根据 E02 决定先后](#after-e02) · [以后如何评测](#new-eval) · [旧计划](#prior-plans) · [配置、对照和依据](EXPERIMENT_PROPOSALS.md#experiments-1225)

<a id="papers-next"></a>

### 3.1　先跑新方法，看它们还会犯哪些错

以前把 PTv3 当作固定起点。现在还要回答一个更直接的问题。**如果点云本身已经更强，哪些点仍然需要照片？** 三组工作可与 E02 的结果整理并行准备。下表的数值均来自论文，各用自己的训练、输入和评测，不能和第一章直接排名。

| 论文解决了什么问题 | 在我们的数据上怎样跑 | 跑完要找的薄弱处 |
|---|---|---|
| [LitePT，CVPR 2026](https://litept.github.io/) 把浅层留给卷积辨认局部形状，深层再用注意力联系远处结构。小模型减少了解码时的计算 | 核对旧运行和作者权重，与已有 PTv3 同场评测。补齐 LitePT-S 完整自训，另看增加解码处理块的 `S*`。作者表中纯点 S 为 82.2，`S*` 为 81.8 | 小目标和远处行人有没有丢失？加图后，轻解码器还能不能把可见车身的信息送到相邻的不可见点？纯点的排序可能改变 |
| [VINO，2026 预印本](https://adriankruse.github.io/VINO/) 先让点云模型自己学，再让它学习图像模型提供的语义 | 用室外版第一、第二阶段权重各训练相同的线性分类器，再各自微调。作者冻结骨干时报告 76.7 和 80.6 | 不给实时照片时，第二阶段学到的知识能否改善盲区卡车、远处行人？若充分微调后差距消失，优先研究少标注和迁移 |
| [Utonia，ICML 2026](https://proceedings.mlr.press/v306/zhang26gs.html) 让同一编码器适应不同密度、尺度和可用信息 | 先看无颜色的三种训练范围，分别只教分类器、再训练解码器、微调整网。作者报告 74.5、77.2、81.1。各版均按验证 mIoU 选权重。另测保留颜色的对应版本 | 几何本身能认到什么程度？颜色只改善可见点，还是会让网络更依赖有图区域？按距离、类别、边界分开看 |

**为什么有时一份权重会有两行成绩？** 这三组的作者配置先按 2.5 厘米网格选点，再对不同缩放和翻转的输入按 5 厘米网格分片预测。项目比较直接固定 5 厘米代表点，只测原样输入。即使同一份权重，差值也可能来自采样和预测次数。判断新模型用项目同条件的成绩，复现论文才看作者协议。

这里的“只教分类器”指固定已经学好的点云特征，只学怎么把它们分成 16 类。“微调整网”允许原有特征一起改变。两者都需要训练。**每一组都留一份错误分析**，固定相同场景和原始点，列出新认对、反而认错、两边都错的例子，以及每帧耗时和显存。特别看卡车和小汽车、人行道和车道、远处行人和细小物体。

<a id="lite-in-ditr"></a>

### 3.2　把 LitePT 装进 DITR，究竟想改善什么？

第一章证明了四层融合在本项目中有可复用的成绩。换骨干时最容易把这个优势一起丢掉。LitePT-S 仍有逐级上采样和跳连，只是没有在每一级恢复分辨率以后再堆处理块。新方案会把图像特征分别变换到这四级所需的宽度，在对应层加入，并核对还原后每个点的编号。

| 准备比较的网络 | 它回答的问题 |
|---|---|
| 已有 PTv3、DITR 与新测的 LitePT-S | 不改图像分支，先画出两种纯点模型在哪些类别和距离各有优势。DITR 在新评测规则下缺的分数用原权重补 |
| **LitePT-S + DITR 四层融合 + 区域选图** | 第一套完整改进。固定 DINOv2-L 图像来源，把模型精度、车辆混淆、边界、小目标和整帧速度一起与 DITR 比 |
| LitePT-S 加回局部解码处理，或采用 `S*` 做同样的融合 | 若纯点已经很好、加图后盲区却变差，判断邻近点缺少信息交换是否限制了收益。还要检查信息有没有传过车身边界 |
| 在轻量点云网络中加入 VINO 式分阶段学习或 Utonia 式信息遮蔽 | 若已有权重显示不用实时图像也能改善同类错误，尝试把训练方法移植到轻模型。不同网络的参数不能直接互换 |

这个问题来自 [Gemini 的 G01、G02 方案](https://github.com/66322/pointcloud/blob/cfa4b5f37a08c3a3b0e919895d77e28df8fc0879/docs/research/h100_50ep_master_plan_20261223/02_NUSCENES_PRIMARY_50EP_EXPERIMENTS.md)。即使纯点成绩接近，如果整套模型更快、更省显存，或者给高分辨率图像腾出了资源，也有继续研究的价值。要计入六张图的编码成本，不能只报点云网络的速度。

<a id="point-region"></a>

### 3.3　点投到了路面上，怎么在附近找到车身？

**现有 DITR 实际取了什么？** 在本项目里，六张图分别缩到 378 × 672。DINOv2 每 14 × 14 个像素输出一个特征，形成 27 × 48 的特征图。点投影后取所在格的一条特征。多台相机都能看到时，项目所用[上游代码](https://github.com/RWTHVision/ditr/blob/f66d1dadb82e97ded7750567a043e4783305b01c/pointcept/models/point_transformer_v3/utils.py#L42-L73)按顺序写入，留下最后一个有效视角。这个格已经包含图像上下文，但点没有主动比较周围格子。

**以前有没有试过？** [第一章的 L2 实验](#short)做了两轮微调，把末端只取中心的 77.377 提到了可拒绝错误对应的 79.042，仍低于保留四层融合的 82.320。旧实验同时换了融合位置。现在要保留四层，把搜索提前到第一次融合之前。[PatchFusion](https://doi.org/10.1016/j.isprsjprs.2026.09.008) 已经提出用局部图像块和交叉注意力找信息，值得研究的还有“附近根本没有正确答案时怎么办”。

1. **先找范围。** 用真实相机参数把点投到每个有效视角。保留中心，邻近区域的大小随相机焦距、点的深度和投影误差变化。近处同样的横向偏移会跨更多格。越界格直接去掉。
2. **再找位置。** 用尚未看图的点云特征去比较候选图像块。若附近已有更近的点挡住了车身，或隔着明显的深度断层，就降低相应候选的可信度。没有深度观测的位置保留“不知道”。
3. **允许不用。** 多个相机分别挑选，再比较视角。所有候选都可疑时，放弃这次图像写入。其他点的信息仍可能经过网络传过来。记录最后取自哪台相机、偏了几格、何时放弃。没有直接图像的点单独研究邻点传播。
4. **验证真的找准了。** 先看正常场景。另在已知方向和大小的投影偏差下，看正确格是否进入搜索范围、进入后有没有被选中、最终类别有没有改对。真实边界还要抽查叠图。只看注意力热图，无法证明选对了物体。

如果正确位置总在候选外，改搜索范围。如果位置在里面却经常找错，改几何判断和打分。如果位置找对了仍把车认成路面，查图像分辨率和特征如何写入点云。三种失败需要不同的下一步。

<a id="mask-training"></a>

### 3.4　能否让图像在训练时教会点云辨认整辆车？

[SAM2-AMML](https://www.sciencedirect.com/science/article/pii/S1569843226006187) 的启发是，照片除了提供特征，还能告诉模型哪些点可能属于同一个物体。它借助点到图像的投影生成物体掩码，利用掩码约束三维预测的一致性。**掩码给出轮廓，不直接给出“卡车”这个类别。**

- **先看轮廓是否可信。** 在训练集上将点投到图中，避开物体边缘选提示点。检查同一轮廓是否把相邻车辆、地面或被遮挡的背景一起圈了进来。两辆车深度不同，即使在同一轮廓中也先拆开。
- **做一套只在训练时看图的模型。** 对可信区域内部、深度相连的点加一致性约束，保留每个点原有的分类监督。部署只输入点云。与相同点云网络比较，看车身内部零散误判能否减少，车身与地面的边界有没有变糊。
- **再试与区域选图结合。** 前一节解决“从哪里取”，这里解决“哪些点可以互相参考”。若二者各自解决不同错误，再把轮廓用于训练区域选择器，推理不依赖人工标注或预生成的验证集掩码。

另一种思路是 [IPFP，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Han_Image-to-Point_Cloud_Feature_Back-Projection_for_Multimodal_Training_of_3D_Semantic_CVPR_2026_paper.pdf)。如果远处行人只有一两个激光点，连适合互相约束的点都不够，可把更多图像区域借助深度估计投回三维，再检查错误深度会不会把前景送到背景。[哪些来自论文，哪些是本项目的设计](EXPERIMENT_PROPOSALS.md#literature-1225)。

<a id="after-e02"></a>

### 3.5　E02 跑完以后，什么结果会改变下一步？

E02 在点云先作出判断后才加入图像。把同一次推理中原来错、后来对的点记为“改对”，原来对、后来错的点记为“改错”。两者相减得到净改对。两项都很大时，只报净值会掩盖问题。分组计数缺失时，用原权重补同点统计。

| 如果看到这样的结果 | 下一步优先做什么 | 还要排除什么解释 |
|---|---|---|
| 前景边界经常改错，重叠视角比单视角更明显 | 优先做区域选图、多相机选择和拒绝错误匹配 | 先查原始点与代表点是不是借用了不同相机，再在同类、同距离内比较 |
| 看得见的车身改对很多，另一侧仍容易漏认 | 比较四层融合和有边界限制的邻点传播 | 先排除同格回填。另看图像是否让相邻地面也被认成车 |
| 图像改对很少，点云分支本身已经弱 | 先跑强点云模型和训练时的轮廓约束。必要时再训练与 E02 相同配置的独立纯点对照 | E02 的点分支也参加了联合训练，不能用它代替独立纯点模型 |
| 清晰图能帮忙，暗光、反光或遮挡时反复改错 | 把图像质量和点云自身把握程度一起用于决定是否采纳，另测只在训练时用图的方案 | 真实夜雨和人工退化分开。少用图带来的小降幅要和正常场景绝对分数一起看 |
| E02 在正常输入就整体落后于 E01 | 保留强四层融合做区域搜索，单独研究末端修正的优缺点 | E02 同时改变了融合位置和训练方式，不能据此否定所有区域匹配方法 |

**怎样安排消融？** 先让完整方法与可复用的强基线公平比较。若发现收益，再补“只换 LitePT”“只在 PTv3 上做区域选图”两个组合，与原版和完整方案组成四格，看看两项改动相互促进还是相互抵消。接着只拆有证据支持的部分，比如去掉拒绝选项、换回固定窗口、取消轮廓约束。每项从相同条件重新训练。最终有价值的方案再和直接对照一起换种子。

**不限定实验总数。** 每做完一组，都把最有代表性的成功和失败放回第一章，并据此修改本章。若全场没提升，仍应核对预先关注的类别、边界和速度。如果只在人工偏移时有改善，结论限定为抗错位。如果精度、重点错误和成本都没有改善，先查原因，再决定是否沿用这套设计。

<a id="new-eval"></a>

### 3.6　以后每做一次实验，评什么、留什么？

| 问题 | 后续项目的做法 |
|---|---|
| 用哪份权重？ | 训练时按固定验证规则选出 mIoU 最高的一轮，并列取早。长期保留最佳权重、配置、完整训练曲线与评测记录。训练期间另留可恢复的断点。旧权重不动 |
| 主成绩怎样得到？ | 用模型正常、完整的输入。nuScenes 验证集 6,019 帧逐帧评一次，不加测试增强。优先整帧，先在 H800 上试最大帧。确需分片就固定同组分法，按索引汇总。统一比较固定 5 厘米网格、代表点和回填关系，对全部有效原始标注点计分 |
| 还测仅前视、屏蔽、图像偏移或十次增强吗？ | 只给相关问题补必要诊断。正常输入下先把点按能用 0、1、至少 2 个视角分组。复现论文时另保留原作评测，协议相同就复用。E01、E02 按原约定读，不再给后续实验统一安排双权重和多种工况 |
| 怎么看提升？ | 先读全场 mIoU，再看各类、同点改对与改错、场景间波动、每帧耗时和峰值显存。固定使用同一批原始点。训练配置或输入不同的论文结果只作参考 |

[逐项配置、预计开销和判断依据](EXPERIMENT_PROPOSALS.md#experiments-1225) · [选模和原始点计分规则](EXPERIMENT_PROPOSALS.md#evaluation-1225)

<a id="prior-plans"></a>

### 3.7　旧规划哪些还可用？

**不再沿用旧的训练名额、分数门槛、权重矩阵和自动接续顺序。** 原 V3、FSC、GSRC、08/09 和 Gemini 的清单只保留研究思路、历史约定和代码来源。可以复用的有同点分析、等容量对照、遮挡判断和错误检查。旧程序本身没有改动。

<details>
<summary>展开查看旧版 V3 名额、诊断清单、FSC 八项和 GSRC 矩阵（历史备查）</summary>

#### 旧案　V3 名额与触发条件

**来源与执行状态。** V3 是项目在 DITR、PTv3 和冻结的 DINOv2 上做的对照研究。[登记表](../full_training/experiments/v3/slots.json)有 19 种方法，上限为 8 次探索、3 次复核或参照、2 次前视专训。E01 和 E02 已占首批两位。主分支已有[接续程序](../full_training/experiments/v3/continuation_queue.py)和[本地实现检查](../full_training/docs/V3_IMPLEMENTATION_REPORT.md)，后续真实数据、显存和训练仍待验证。表里同一名额列出的多个改法最多选一个。

| 名额和问题 | 沿用谁、怎么改 | 要比较什么，什么时候做 |
|---|---|---|
| E03 · 没有图像的点，会干扰同一格里有图像的点吗？ | F01a 在 E01 上只汇总有效图像，也只写给有效点。与第一章 F0 同类 | 先重看 E01。混在同一大格里的有效点受影响达 10 个场景且至少 1,000 点，或固定投影重算能复现差异，才与 E01 对照。缺记录先补诊断 |
| E04 · 是遮挡、训练冲突，还是图像进错层？ | 沿用 E02，Z 用深度拒绝被遮住的对应，G 隔开两路训练信号。另一种 F04b 沿用 E01，在粗层提供语义、细层补细节 | 末轮六路 E02 比 E01 低超过 0.30 就跳过。否则按顺序查深度误配、两路训练方向至少两次相反、40 厘米格内跨图像块的错误。前两项对 E02，最后一项要求差值严格大于 −0.30，且对 E01 |
| E05 · 点被合并后丢了边界，还是图像本身不清楚？ | 从前四项中选定参照。P10c 从大格恢复小格差别，C0 恢复同格原始点的不同位置。只有图像证据时先做图像单项 | 分别统计两类点上可纠正的错误，对同一参照看边界和全场。没有足够证据就空出这次 |
| E06 · 图像改进能独立起作用吗？ | I 是单改图像。I-continuous 在连续坐标上取浅层颜色细节，I08a 从中间层分出平滑和细节信息，I-layer 给不同层送不同信息。也可选点云和图像合用 PI、图像加可信度控制 I+D2 或同规模对照 | 查同块特征是否雷同、物体是否被分成碎片、两类错误是否重叠。单项对原参照，组合还要对已有单项。规模对照用于排除“只是参数变多” |
| E07 · 两种改法会互补吗？ | 补做缺少的单项、组合 PI 或替换位置和参数量相当的对照 | 有值得保留的改法才拆开查。组合要比最好的单项仍有帮助，才支持互补 |
| E08 · 缺相机后怎么保住预测？ | 在 E05/E06 后锁定的参照上，F07a 训练随机留 0 至 6 路，B3 让点云学习教师模型判断邻点关系的方式，D2 按图像可信度和点云需要决定改多少 | 先查仅前视或关闭时末轮下降至少 0.50 且最佳轮同向，再查教师能否提供有效邻点关系，最后查不可靠图像造成的误改。按序择一，不依赖 E07 的结果 |
| C01、C02 · 换个随机起点还有效吗？ | 同时给 E01 和锁定的候选换成第二个种子 24549501 | 先在每个种子内比较候选和基线，再汇总两个差值。C02 需要先有候选 |
| C03 · 独立训练的纯点模型能做到什么水平？ | T0-new 用与 E02 相同的种子 24549500，从头训练 PTv3，全程无图 | 与 E02 的修正前分数比。它与 P0、P0′ 及下节复用的 T0 都有不同的实验身份 |
| V01、V02 · 一直只有前相机，重新训练会更好吗？ | V01 用 DITR、V02 用锁定候选，从第一轮就只给前图 | 两者按相同前视条件比较，再各自对六路训练后临时只留前视的版本。永久少相机与临时故障分开报告 |

**旧规则的适用范围。** [V3 的评测规则](../full_training/experiments/v3/v3_protocol.json)以同一验证集原始点、单次预测为主。常规晋级看六路末轮提高至少 0.20 个百分点、最佳轮也提高，逐个去掉一个场景后最小差值仍为正，五组场景至少三组为正。还要核对卡车、自行车等重点类。针对缺图等特殊条件另有判据，详见[判断程序](../full_training/experiments/v3/decision.py)。

**接续注意。** [原接续程序](../full_training/docs/V3_RUNBOOK.md)仍可能安排重复种子、纯点参照和永久前视专训。探索期不启动 C01/C02 或 V01/V02。只有要明确判断联合训练对点分支的影响，才评估是否需要 C03。新规划未改旧配置，也未启动接续程序。

#### 旧案　先用现有模型查原因，不重新训练

下表是按问题选用的诊断工具。优先查已有原件。E01 只有融合输出，E02 有修正前后输出。先利用同次前向，额外扰动只在有具体假设时做。

| 问题 | 用什么模型，怎么查 | 结果会改变什么决定 |
|---|---|---|
| 关闭图像能否还原纯点判断（诊断 D1、D2） | 按第二章在 E02 上比较显式跳过视觉计算与修正前的逐点类别分数，记录最大绝对差、变类点数、读图和编码次数。再看图像加回来后的纠错和误改 | 若关闭仍改写，先查实现。E01 的 `none` 无法充当这一对照 |
| 为什么盲区会一起下降（D3、D4） | 固定 E01 末轮，按原始点比较六路与仅前视。把盲区分成同一小格有没有可见代表点两组，再看误改和漏检 | 判断是否值得先查代表点回填。两组有差别也只能说明有关联 |
| 遮住、弄模糊或移动图像后，错误集中在哪（D5、D6） | 在固定子集上测 D0、E01 的清晰图、模糊图、打乱图块和相机角度偏差。对真实夜雨场景另列 E01 与 P0′，报样本数 | 区分取图位置问题和图像质量问题。人工退化与真实天气单列，不能互相替代 |
| 模型真的利用了图片内容吗（E0-2） | 固定 D0 和点云，依次用真实照片、同帧打乱图块、其他场景照片、均值图、全零图 | 若错误照片也能达到相近分数，先查模型是否只用了位置和有无图像的提示 |
| 更清晰的位置或图片是否有用（E0-3） | 固定 D0，比较取整、在相邻位置间插值和 518×924 高分辨率。每次只换一项，另记耗时和显存 | 决定 C3 是否值得加入高分辨率。历史 B1 同时改了训练和评测，不能直接代替 |

若需用小样本排查问题，单列样本清单，不参与正式排名或选模。主比较固定完整验证集及映射。

#### 旧案　FSC 的已有实现和暂缓的八项计划

**为什么单独做。** E01 的盲区损失和十轮随机缺图训练的六路代价提示，需要一个能直接退回纯点预测的对照。FSC 是项目自建方法，使用我们按 PTv3 作者程序训练的 P0 最佳权重，固定点云模型和图像编码器，只训练一个小型修正网络。图像看不到的点保留原来的判断。代价是这些点也无法从图片直接受益。

**原手册更正。** O 是原始纯点预测，P 用邻点特征修正，V 用图像特征修正。六路候选的[训练入口](https://github.com/66322/pointcloud/blob/bd97ca992b96bb1b71941bd97a1a262cbde515e3/full_training/experiments/fusion/frozen_student_correction/train.py)每次选 P 或 V，两种头各有 9,296 个可训练参数。[评测入口](https://github.com/66322/pointcloud/blob/bd97ca992b96bb1b71941bd97a1a262cbde515e3/full_training/experiments/fusion/frozen_student_correction/evaluate.py)可以把分别训练的两个修正量相加。要先验证 O+P+V 联合学习，仍需设计共同训练路径。

**以下为 12 月 24 日八项旧草案，未执行。** 等容量对照和去掉单项的改法可供后续消融复用。若 C5 与 C4 只差随机缺图，不再重复训练去掉该项的版本。

| 拟训练项目 | 对照和具体改法 | 怎么评，结果如何使用 |
|---|---|---|
| 1 · B0-V | 对 O。六路中只取位置和深度都合适的图片，同一点有多张可用时等权平均 | 先验收盲区和零相机，再看正常六路全场增加多少。没有优势就只报告保护效果 |
| 2 · B0-P | 对 B0-V。用同样大小的网络，把图像输入换成附近点的特征 | 若两者接近，不能把增加一个修正网络的收益都归给照片 |
| 3 · C3-V | 对 B0-V。取图时在相邻位置间插值，汇总周围 3×3 个图像特征块，合并第 12、18、24 层。是否放大图片由 E0-3 决定 | 看全场、边界和小目标，主指标先定。若退步，拆开查采样与特征，后续可退回 B0 |
| 4 · C4-V | 对通过验证的 C3 或 B0。训练时加入暗光、模糊等情形，利用点附近的亮度、过曝和清晰度控制修正幅度 | 在干净和相同退化条件各算一次增量。若两种条件都升，另看退化时多升多少 |
| 5 · C5-V | 对 C4。训练时随机保留 1 至 6 台相机，评测另设零相机 | 分别只留每一台，报告六个全场 mIoU、等权平均与最差一路。前视只计一次，同时看六路是否退步。必要时保留 C4 |
| 6 · 最终版 P | 对最终版 V。相同相机选择和训练预算，换成等规模的邻点修正网络 | 验证完整方案中图像内容还有多少净收益。若最终退到 B0 且条件相同，复用 B0-P |
| 7 · 最终版去区域汇总 | 只取消 3×3 区域取图，其余保持一致并重训 | 若确实用了这项，检查它对正常全场和边界的独立贡献 |
| 8 · 最终版去质量调节 | 保留相同训练增强，把调节系数固定为 1 后重新训练 | 分离见过退化图和主动缩小修正的贡献。只在评测时关掉调节，不能替代此对照 |

**旧版保护目标。** 该版要求没有合法投影的点保留 O，零相机时不读图、不编码且输出与 O 相同。它可作为严格保护对照。允许邻点传播或允许 P 在纯点模式下继续改进时，应重新定义无图参照，见[修订方案](EXPERIMENT_PROPOSALS.md#revision-1225)。

**代码做到哪里。** [主分支的早期版](../full_training/experiments/fusion/frozen_student_correction/README.md)用于前视。[六路候选说明](https://github.com/66322/pointcloud/blob/bd97ca992b96bb1b71941bd97a1a262cbde515e3/full_training/experiments/fusion/frozen_student_correction/README.md)、[C5 配置](https://github.com/66322/pointcloud/blob/bd97ca992b96bb1b71941bd97a1a262cbde515e3/full_training/experiments/fusion/frozen_student_correction/configs/correction_50ep.json)和[固定系数配置](https://github.com/66322/pointcloud/blob/bd97ca992b96bb1b71941bd97a1a262cbde515e3/full_training/experiments/fusion/frozen_student_correction/configs/correction_50ep_g1.json)来自 `origin/deepseek@bd97ca9`。已有原始点各自的可见范围、零相机跳过图像、多层取图和输出后调节。与 09 草案相比，随机训练从 1 路起，质量在修正后调节。深度筛选的 3×3 像素和 C3 的 3×3 特征块是两项功能。逐项配置、区域特征汇总、训练时退化和末轮评测入口尚需补齐或验证。不能据此认定八项都已能直接开跑。

#### 旧案　GSRC 与其他候选的取舍

**GSRC 的十次训练与 124 项评测暂缓。** 这套方案在 E02 末端修正结构上搜索附近图像位置。先查真实误配，确认有可纠正的错误后才考虑比较原位与动态搜索。原表如下。

| 组别 | 具体改动和比较 | 要回答的问题 |
|---|---|---|
| GSRC-B0、F9、D5，各两个种子 | B0 保留 E02，F9 用 9 个固定位置，D5 用中心和 4 个可学习的位置 | 正常输入与角度偏差时，搜索是否比原样取图更好，方向是否能重复 |
| F5、D5-MidKey，各一个种子 | F5 固定 5 个位置与 D5 比。MidKey 在 D5 上加入第 12、18 层细节参与匹配 | 控制位置个数后，移动位置和增加中层特征各有多少帮助 |
| B0-J、D5-J，各一个种子 | 两者都在训练时模拟同样的相机角度和位移偏差，再与未加扰动的版本比 | 优势来自搜索，还是只因训练时见过偏差 |

[GSRC 候选代码说明](https://github.com/66322/pointcloud/blob/bd97ca992b96bb1b71941bd97a1a262cbde515e3/full_training/experiments/alignment/gsrc/README.md)登记 7 种方法、10 次训练。每次用两份权重各测正常、仅前视、关闭图像、左右各偏 1°，共 100 项。另有三个模型各加 8 项更强扰动，共 124 项单次预测评测。先按数据、版本、设置和权重核对能否复用 E02 作为 GSRC-B0 第一种子，能复用就只补缺的评测。**这里的 GSRC-B0 指候选的 E02 原版口径，是否等同仍以数据、版本、设置和权重核对为准。它和 FSC-B0 冻结 P0 不同。**

两条候选线的代码来自同一份较早分出的开发分支，没有包含后来主分支增加的全部 V3 接续文件。已有本地模拟检查，真实 GPU 和完整数据仍待验证。实施时以当前主分支为准，逐项核对需要引入的改动。

| 其余候选 | 来源、原因与改法 | 准备如何判断 |
|---|---|---|
| 图像同规模对照 | 在第 1.5 节 SD 的同一组图像层上保留相近参数量，去掉平滑和细节的拆分 | 只比前视相同标注位置。若优势消失，就不能把 1.9947 的提升归给拆分 |
| E01 + SD | 把项目图像细节方案放进 DITR 六路融合，检查能否从前视图像推广到全场 | 对齐 E01 的种子、权重角色和单次预测。09 的 0.50 个百分点仅为旧提议，结合区间、目标类别与代价判断 |
| D-DITR-lite | 旧方案拟让只看点云的模型在训练中向图像模型学习，部署时不读图 | 仍是设想。先验证不读图，再与同条件纯点模型比较，和 E08 的教师学习方案先核对区别 |
| [LitePT-S](../full_training/reproduction/R01_litept/README.md) | 提前为重点纯点候选。作者数值与本项目实测分列 | 先查两处权重能否加载，按论文与项目协议复评。需要独立复现时才另列完整训练 |

<details>
<summary>其他旧提案、只写过部分代码的方向和暂停原因</summary>

- [其他论文候选](../full_training/docs/NEW_BASELINE_QUEUE.md)曾列出 Volt、PointCNN++、VaViT、RangeViM、GeoID、Utonia、VINO 和 AnyUp。Utonia 和 VINO 已在本章 3.1 单列，AnyUp 是可借用的模块。
- [项目提案](EXPERIMENT_PROPOSALS.md)与[四个方向讨论稿](FOUR_BRANCH_RESEARCH.md)用于查设计来源。早期[249 条登记](../records/analyses/experiment_registry_249.csv)含组合方案和仅有配置的条目。旧版 PMM、相机布局、图像内容替换和语义分组等需先查[历史代码索引](archive/R03_REDESIGN_SOURCE_INDEX.md)。有模拟示例不等于真实训练已接通。
- 20 轮中间存档的 T1 计划缺完成记录。B11、B26、B29 旧表未列出实现。B16–18、B20、B32 仅部分实现或尚未接通。以前标成“被阻塞”的实验先查它依赖的任务。已跑的 B34、VISPROP 等查[同名任务清单](../records/analyses/reuse_20261211.csv)及第一章，不能据旧待办重排。

</details>

</details>

<a id="records"></a>

### 3.8　回传数据放在哪里，下一次怎么更新

**想查一个分数，直接点它。** 例如点击 E01 末轮六路的 [81.2581](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/last/tta1/clean/main/summary.json)，就能看到这次终评。沿目录往上读，`last` 是第 50 轮，`tta1` 是单次预测，`clean` 是正常六路，`main` 是该模型的主输出。回到[这次训练的文件夹](https://github.com/66322/pointcloud/tree/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01)可以查训练曲线和完成记录。核对最佳轮时要改看 `best` 目录。

| 想看什么 | 从哪里找 | 查找提示 |
|---|---|---|
| 11 月记录、补传和撤回 | [早期实验](../records/experiments/) · [分析目录](../records/analyses/) | 先看该批 README，再看对照表、补件和更正。有撤回说明时按更正使用 |
| 12 月短训 | [服务器上传](../records/server_uploads/) · [95 次训练](audits/cleanup_20261216/CODEX_TRAINING_TRACE_95_20261216.csv) · [288 条评测](../records/analyses/evaluation_evidence_20261214.csv) | 用批次 `run_id` 加任务名 `job_id` 一起找，核对训练和评测指向同一权重。少数分数由后续材料补齐，来源见 `metric_source` |
| D0、F0、五个几何检查 | [12 月 18 日上传](https://github.com/66322/pointcloud/tree/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC) | 查训练摘要和曲线。D0、F0 首次终评中断，后来的完整分数在下一行 |
| P0′、RGB、SD、D0/F0 补评 | [12 月 21 日上传](https://github.com/66322/pointcloud/tree/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC) | `20261218_core` 放主批，`20261218_core_rgb_retry` 放补跑成功的 RGB。P0 的原件另在第一章论文表 |
| E01 完整回传 | [完成记录](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/completion.json) · [每轮数据](https://github.com/66322/pointcloud/blob/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/epochs.csv) · [评测目录](https://github.com/66322/pointcloud/tree/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval) | 回传目录为 `v3_stage1_20261221_r02/E01_s1_d0_v3_r01/`。九项摘要均齐，详见[训练与分析](../records/experiments/v3_stage1_20261221_r02/README.md) |

**本地找不到某个目录时。** 上面两批 12 月 18、21 日链接固定在仓库版本 `8708038`，E01 在 `7984faa`，覆盖早期 `a4db005` 的五项摘要并补齐四项。它们是不同时间回传的文件，不一定出现在当前主分支目录中。固定版本链接保留当时的证据，需要仓库访问权限。大模型参数文件仍按回执给出的服务器路径与文件指纹找，摘要本身不能拿来加载模型。

**以后每多一份回传，按这四步更新。**

1. **先认清是哪一次。** 记录实验编号、批次与任务、时间、数据集与划分、代码版本、配置、评测规则版本和权重文件指纹。重传只更新原行，续训写断点，从头重训另起一行。作者权重复评、自训和继续微调分开写。
2. **写给自己看。** 用一句话说为什么做、借用了哪篇论文的哪段代码、哪些是本项目新设计。列出直接对照，说明改变和保持不变的部分。把种子、批量、轮数、学习率、损失、数据增强、卡数和运行命令放进链接的配置或回执。
3. **填入可比较的成绩。** 注明最佳或末轮、预测次数、相机组合、帧数与点集。并列两端 mIoU、差值、mAcc、OA、重要类别、场景区间和耗时显存。分区和逐点检查按实验目的添加。每个分数链接到对应文件，失败项保留日志和退出原因。缺数据写“待回传”，不能写 0。
4. **写结论和下一步。** 哪些点改对，哪些点改错，付出了什么代价，还有什么不能解释。写清继续、暂停或补哪一个对照。训练已完成但终评未齐时，第一章列已有成绩，第二章记录缺口。全部收齐再移出第二章，第三章同步取消已完成的计划。

**一条反馈的例子。** M1 已经用过模糊图训练，再要求清晰和模糊时尽量给出相同答案，模糊图提高 0.245305，清晰图提高 0.323646。用模糊图的增量减清晰图的增量，得 −0.078341 个百分点。场景配对区间 [−0.326, +0.115] 跨过 0。可以写“两种输入都提高”，还不能写“专门解决了模糊问题”。[查看两项增量和区间](../records/analyses/redesign_20261213_comparisons.csv) · [其他条件对照](../records/analyses/paired_condition_effects_20261212.csv)。

[回到开头](#handbook)
