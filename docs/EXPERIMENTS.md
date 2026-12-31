<a id="handbook"></a>

# 点云语义分割实验手册

**记录范围**　更新至 2026 年 12 月 31 日北京时间 15:12 的服务器回传。[LitePT 与相机失效进度](#litept) · [GPU 0 队列](STATUS.md#gpu0) · [E01/E02 原始相机覆盖分区复算](../records/analyses/v3_e01_e02_comparison_20261228.md#coverage)。

[第一章　已做的实验](#done)　·　[论文与权重对照](#papers)　·　[短训与原始记录](#short)　·　[50 轮成绩](#long)　·　[第二章　近期完成与待决](#running)　·　[第三章　后续计划](#next)　·　[回传路径与更新方法](#records)

**先看进度。** 已完成 **11 次 50 轮训练**。早期 8 次包括纯点 P0、P0′，图像 RGB、SD，融合 D0、F0、E01、E02。本批新增两次纯点 S2_01、S2_02 和一次融合 S3_01，三项轻量回执已归档。S6_01 已从断点恢复到 **16/50 轮**，第 16 轮正常六路验证为 **79.7510**。四组 E02+ 已加入队列，其中只有完整方案通过三次更新小批启动探针，尚未开始完整 50 轮训练。E01 的 9 项评测和 E02 的 1 次最佳权重三头评测已归档，E02 末轮终评仍待核实。历史 95 次训练含 P0 和 94 次短训，P0 只算一次。

**2026-12-31 同步。** E01 的完整轻量训练与评测回执已放入 `v3_stage1_20261221_r02/E01_s1_d0_v3_r01/`，后续链接直接指向 main。E02 已有最佳权重 clean/tta1 回执，末轮正式评测仍待服务器补算。S2_01、S2_02、S3_01 的轻量终态回执已放入 [`litept_50ep`](../records/server_uploads/gemini_gpu0_next_stage_20261228_r02/litept_50ep/README.md)，权重和大文件仍保留在服务器。下午补充队列的回执见[批次记录](../records/experiments/gemini_gpu0_next_stage_20261228_r02/README.md)和[下午终端摘录](../records/experiments/gemini_gpu0_next_stage_20261228_r02/receipts/20261231_1512_CST_supplement.txt)。

> **先看这三个问题**
>
> - **哪次实验用了谁的模型？** 先查论文表。P0 和 P0′ 都训练了 PTv3，各自产生一份权重。P0 检验能否重现论文，P0′ 给项目内改动提供起点。
> - **什么改动有帮助？** 在前视图像上，多层语义与细节方案提高了 **1.9947 个百分点**。换到三维全场后能否保留收益，还需要做融合实验。
> - **为什么后面要做缺图实验？** 只保留前相机后，六路基线 E01 第 50 轮的全场分数从 **81.2581 降到 52.3705**。连原本六台相机都看不到的区域也降了 **21.76 个百分点**。下一步要找出哪些点被图像改对、哪些被改错。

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

### 1.5　12 月 5 至 28 日，完整训练 50 轮的八次实验

本节列出截至 12 月 28 日的 8 次完整训练，其中 E01 和 E02 均已完成最佳权重六路单次评测。另三次完整训练见[第二章](#litept)。同一份模型可以保存最佳轮和最后一轮，也可以测多种工况，都只算一次训练。本节 8 次均为单卡、每批 12 帧。表中点击分数查看对应的评测摘要，点击“曲线”查看每轮数据。

#### ① 只用点云，P0 和 P0′ 到底差在哪？

两次都用 PTv3 的基础网络，随机初始化、种子 28024989，各自从头训练。**P0 走作者程序，P0′ 走项目程序。** 后者把训练、逐轮记录、挑选权重和还原原始点的步骤接入我们自己的实验代码，方便后续只替换一个模块。没有把 P0 的参数拿来接着练，也没有在 P0′ 里加新算法。

| 用途与回传 | 成功更新次数 | 最佳普通验证 | 最佳权重单次终评 | 同权重十次终评 |
|---|---:|---|---:|---:|
| [论文复现版 PTv3](../reproduction/ptv3/README.md)（P0） · [训练](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/PTV3-OFFICIAL-NUSCENES__train.json) | 117,155 | 78.17，轮号未留存 | 未收齐 | [80.62](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/PTV3-OFFICIAL-NUSCENES__scratch.json) |
| [项目对照版 PTv3](../full_training/experiments/point/_ptv3_base/README.md)（P0′） · [训练](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/point-_ptv3_base/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/point-_ptv3_base/epochs.csv) | 117,152 | 78.2045，第 45 轮 | [78.4536](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/point-_ptv3_base/eval/summary.json) | [80.0176](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/point-_ptv3_base/eval_tta10/summary.json) |

**怎么用。** 核对论文复现看 P0。检验项目里的点云改动，优先找相同训练程序和相同评测方式的 P0′。同样用十次预测时，P0′ 比 P0 低 0.6024 个百分点，采样、执行环境和成功更新数都不完全相同，无法归因于单一原因。只有 P0′ 同一份权重的 78.4536 → 80.0176 能说明多次预测的收益，增加 **1.5640**，耗时从 2,211 秒增至 24,995 秒，约 11.3 倍。

后文 FSC 选用的 **T0 就是 P0 的最佳权重**。插入修正头前，先在 FSC 的同一路径测一次纯点分数 O。P0′ 的 78.4536 不能代填 O。

<a id="fusion50"></a>

#### ② 沿用 DITR，图像缺失时，过滤无效信息能否保住精度？

本组种子为 24549500。D0、F0、E01 和 E02 均从头学习点云与融合部分，使用预训练后冻结的图像编码器。D0、F0 和 E01 的表格主结果为 **nuScenes-lidarseg 验证集、原始点、单次预测**。E02 现有终评为 `best/clean/tta1`，同时保留 `point_head` 与 `closed_vision` 两个辅助头。后三列使用同一行指定的权重。E01 两行属于同一次训练，E02 是独立的 F05a-V3 训练。

| 实验与权重 | 训练记录 | 六路 | 仅前视 | 屏蔽全部图像对应（`none`） |
|---|---|---:|---:|---:|
| D0 · 项目原版 DITR，最佳第 42 轮 | [训练](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/D0/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/D0/epochs.csv) | [82.4053](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/D0/eval_single/clean/summary.json) | [50.7669](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/D0/eval_single/only_front/summary.json) | [40.4011](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/D0/eval_single/none/summary.json) |
| F0 · 过滤无效信息，最佳第 43 轮 | [训练](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/F0-masked_max_valid_rows/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC/F0-masked_max_valid_rows/epochs.csv) | [81.9041](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/F0-masked_max_valid_rows/eval/masked_max_valid_rows/clean/summary.json) | [46.8727](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/F0-masked_max_valid_rows/eval/masked_max_valid_rows/only_front/summary.json) | [34.1054](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/F0-masked_max_valid_rows/eval/masked_max_valid_rows/none/summary.json) |
| **E01 · V3 基线，末轮 50，主结果** | [训练](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/summary.json) · [曲线](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/epochs.csv) | [81.2581](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/last/tta1/clean/main/summary.json) | [52.3705](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/last/tta1/only_front/main/summary.json) | [42.2774](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/last/tta1/none/main/summary.json) |
| E01 · 同一次训练，最佳第 32 轮，辅助结果 | 同上 | [82.5635](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/best/tta1/clean/main/summary.json) | [50.7818](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/best/tta1/only_front/main/summary.json) | [40.5698](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/best/tta1/none/main/summary.json) |
| **E02 · F05a-V3，最佳第 36 轮，辅助结果** | [回执](../records/server_uploads/E02_s1_f05a_v3_r01/20261228_065618_796954_UTC/README.md) | [81.1739](../records/server_uploads/E02_s1_f05a_v3_r01/20261228_065618_796954_UTC/evaluation/fused/summary.json) | 未测 | 未测 |

- **[原版 D0](../full_training/experiments/fusion/_ditr_base/README.md)** 用作者的四层融合方式建立项目内对照。仅前视就比六路低 31.6385。正常精度和相机减少后的表现要一起看。D0、F0 首批终评中断，表中使用后来对原权重的补评。
- **[50 轮 F0](../full_training/experiments/fusion/invalid_visual_isolation/README.md)** 在一组点里只从有图的点取图像特征，也只把图像写给有效点。相比 D0，六路低 0.5012，场景区间 [−1.0074, +0.3706] 跨 0。仅前视低 **3.8942**，`none`（屏蔽全部图像对应）低 **6.2957**。重评还修订了越界过滤。只做这套过滤没能解决缺图，后续应分开检验“怎样汇总”和“写给谁”。
- **[V3 的 E01](../full_training/docs/V3_RUNBOOK.md)** 再建立一套基线，专门保存最佳和末轮两份权重，固定相机分区，供 E02 比较。最佳轮六路比 D0 最佳高 0.1582，区间 [−0.8611, +0.9490]，没有充分证据证明改进。它比自己的末轮六路高 1.3054，前视却低 1.5887。以后固定末轮为主，不能在每种工况挑高分。

**E01 的九项评测已经收齐。** `TTA1` 覆盖 `best/last × clean/only_front/none`。`TTA10` 只覆盖 `last × clean/only_front/none`。E01 `last/clean` 从 TTA1 的 81.2581 提高到 TTA10 的 82.3263，增加 1.0682 个百分点。这个增量只用于 E01 内部的预测次数对照。

**E02 的正式结果。** F05a-V3 在第 36 轮选出 `best` 权重，`clean/tta1` 的 `fused` 为 81.1739，`point_head` 为 77.5481，`closed_vision` 也为 77.5481。`fused` 相对 `point_head` 错误改正确 1,024,275 个点，正确改错误 514,002 个点，净改正确 510,273 个点，视锥外改动为 0。`closed_vision` 与 `point_head` 数值相同，但当前回执没有证明物理跳过图像编码。详见[批次总结](../records/experiments/v3_stage1_20261221_r02/README.md)和[跨实验分析](../records/analyses/v3_e01_e02_comparison_20261228.md)。

**查缺图到底损失在哪里。** 固定 E01 末轮，先按六台相机的原始投影划分相同的点，再关掉五台。前相机能投到的点优先归入第一组。几何上投进画面不保证没有遮挡。

| 原始分区 | 标注点数 | 六路 | 仅前视 | 屏蔽全部图像对应（`none`） | 从六路变仅前视 |
|---|---:|---:|---:|---:|---:|
| 前视能投到 | 16,821,953 | 76.80 | 76.21 | 35.30 | −0.59 |
| 只能投到其他相机 | 98,815,808 | 82.39 | 47.25 | 41.64 | −35.13 |
| 六路都投不到 | 34,610,789 | 75.59 | 53.83 | 46.05 | −21.76 |

六路都投不到的点仍降了 **21.76**。这提示要排查周围点的影响以及多个原始点共用一个代表点的处理，已有分区统计无法确定原因。按距离另看，20–40 米由 72.01 降到 40.17，40 米及以上由 45.31 降到 25.77。距离与投影分区是两种切法，不能把降幅相加。

#### ③ 固定 DINOv2，在前视图上单独测图像细节

这是项目自建的图像任务，用激光点投到照片上的类别作为答案。相机固定为正前方，输入 378×672，种子 24549500，两项均用第 22 轮最佳权重。只比较相同的稀疏标注位置。

| 方法、动机与改动 | 训练记录 | 稀疏 mIoU | mAcc | OA |
|---|---|---:|---:|---:|
| [RGB 原版](../full_training/experiments/image/_rgb_base/README.md) · 只用图像模型最后一层判断类别 | [训练](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core_rgb_retry/rgb-_rgb_base/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core_rgb_retry/rgb-_rgb_base/epochs.csv) | [59.9990](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core_rgb_retry/rgb-_rgb_base/eval/summary.json) | 71.64 | 90.63 |
| [SD 语义与细节](../full_training/experiments/image/rgb_feature_variants/README.md) · 从第 12、18 层取特征，把局部平均和偏离平均的细节分开，补回最后一层 | [训练](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/rgb-rgb_feature_variants-semantic_detail/summary.json) · [曲线](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/rgb-rgb_feature_variants-semantic_detail/epochs.csv) | [61.9937](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/rgb-rgb_feature_variants-semantic_detail/eval/summary.json) | 73.80 | 91.71 |

**反馈。** SD 高 **1.9947**，场景区间 [+1.4716, +2.8200]。150 个场景中 111 个改善，16 类中 15 类上升，工程车低 4.58。可训练参数从 133,264 增到 363,952，评测从 114.8 秒增到 122.8 秒。要验证“分开语义和细节”本身有没有用，下一步应保持取图层数和参数量一致，只取消细节分解。全场点云收益需另测。

<details>
<summary>展开 23 份终评的完整指标和计算开销</summary>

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
| E02 · 最佳 · `fused` | 单次 · 六路 `clean` | 81.1739 | 88.59 | 94.52 | 7265.3 |
| E02 · 最佳 · `point_head` | 单次 · 六路 `clean` | 77.5481 | 85.64 | 94.18 | 7265.3 |
| E02 · 最佳 · `closed_vision` | 单次 · 六路 `clean` | 77.5481 | 85.64 | 94.18 | 7265.3 |

[按类别和场景看详细分析](https://github.com/66322/pointcloud/blob/8708038c44df25fec3a41cee26f3166089ae1d53/records/analyses/core_batch_observation_20261221.md)。每次按场景成对抽样，先合并各场景的分类计数再取各类平均。涉及 E01 的比较重抽 2,000 次，其余 50 轮配对比较重抽 5,000 次。结果只代表固定权重在验证集上的波动。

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

## 第二章　近期完成与待决问题

### 2.1　已完成的训练与有回执的评测

两次训练都保存了最佳和末轮权重。V3 以 `last` 为主、`best` 为辅。下表只比较两边都有的最佳权重，末轮结果单独列出。

| 训练任务 | 训练 | 评测回执 | 最佳轮六路单次 | 末轮六路单次 |
|---|---|---|---:|---:|
| E01 · 项目版 DITR 基线 | 50/50，最佳第 32 轮 | 6 项 TTA1、3 项末轮 TTA10 | 82.5635 | 81.2581 |
| E02 · 点云先预测，图像再修正 | 50/50，最佳第 36 轮 | 1 次 TTA1，同一次前向输出 3 个头 | 81.1739 | 未归档 |

E01 的九项和 E02 的三头结果均已写入[批次总结](../records/experiments/v3_stage1_20261221_r02/README.md)。E02 的上传提交为 [`2b8bd67`](https://github.com/66322/pointcloud/commit/2b8bd675b16b7224427e9d14492b4893ab9f8108)，E01 的完整评测位于 `main` 的 `v3_stage1_20261221_r02/E01_s1_d0_v3_r01/`。

<a id="litept"></a>

### 2.1a　LitePT 纯点基线、图像融合和相机失效实验

[12 月 31 日 GPU 0 回传](../records/experiments/gemini_gpu0_next_stage_20261228_r02/README.md)显示，项目版 LitePT 的两次纯点训练和一次融合训练均已完成。下表区分**训练期间的验证**和**训练结束后用最佳权重单次评测**。分数均为 mIoU。

| 任务与改动 | 训练进度 | 已回传的训练期验证 | 最佳权重单次终评 |
|---|---|---|---|
| S2_01 · 只用点云，LitePT-S 轻量解码器 | 50/50 | 第 42 轮 77.3748 | **77.3807** |
| S2_02 · 只用点云，LitePT-S* 加强解码器 | 50/50 | 第 42 轮 78.1969 | **78.1991** |
| S3_01 · DITR 的点云骨干换为 LitePT-S，四层融合图像 | 50/50 | 最佳第 49 轮 81.5106 | 最佳权重单次终评 **81.5069**（mAcc 88.6656，OA 94.3791） |
| S6_01 · 模拟相机掉线和图像损坏，让点云分支学习正常图像下的判断 | 16/50，断点恢复中 | 第 16 轮正常六路 **79.7510**，当前最佳 | 正常六路、仅前相机、无相机均待评 |

**换解码器的效果。** S2_02 比 S2_01 的纯点终评高 **0.8184 个百分点**。两项都属于项目实现。官方 LitePT 在另一个任务 S2_03 中运行预检，未进入正式评测。

**加图像的效果。** S3_01 最佳权重单次终评为 **81.5069**，独立 S2_01 为 **77.3807**，两者相差 **4.1262 个百分点**。S3_01 自身点云头终评为 72.7260，融合输出比同一权重的点云头高 **8.7809 个百分点**。这两个差值使用最佳权重，属于项目结果，不能单独拆分为某一个模块的因果贡献。

**哪些点受益？** 第 30 轮融合输出比内部点云头净多判对 1,747,732 个点。有图像点贡献 1,731,055 个，无图像点贡献 16,677 个。无图像点在第 10、15、20 轮分别净少判对 44,083、15,496、26,303 个。无图区域的变化方向还不稳定。净改对点数不能代替分组 mIoU。

**相机故障时能保住多少精度？** S6_01 已从第 15 轮断点恢复并完成第 16 轮，但当前仍只看到正常六路验证成绩。训练后用同一份最佳权重改变相机输入，再量化损失。这里专门检验相机故障，常规统计仍按有图像点和无图像点分组。[训练方法、计时、显存与后续评测](../records/experiments/gemini_gpu0_next_stage_20261228_r02/README.md#s6)。

**下午补充队列。** Codex 补充队列复用了已完成的 S2_01、S2_02、S3_01，当前继续跑 S6_01，并把四组 E02+ 放在后续。只有 `E02P_full_multiview_50ep` 有三次更新小批探针通过回执，其他三组没有单独的 GPU 探针回执。探针的 `origin_miou=2.5349` 只用于确认入口和参数更新，不是正式成绩。SAM2 单帧加载通过并生成 333 个区域，但全量 28,130 帧轮廓缓存还没有 `manifest.json` 证据，因此依赖 SAM2 缓存的任务仍未启动。补充队列的设计和服务器命令见 [固定提交 `1b2c021`](https://github.com/66322/pointcloud/blob/1b2c021065971161ae9f22c30a92db6f00e14a0a/docs/GPU0_SUPPLEMENT_QUEUE.md)。

### 2.2　为什么练一次，要测这么多次？

- **训练时要看有没有学好。** E01 的 50 轮训练和逐轮验证保留了最佳第 32 轮与末轮第 50 轮。E02 以第 36 轮普通验证最高作为 `best`，并保留第 50 轮。
- **E01 的 TTA1 评测。** 最佳和末轮各测 `clean`、`only_front`、`none`，共 6 次。每次遍历 6,019 帧。
- **E01 的 TTA10 评测。** 只测末轮的三种图像条件。`last/clean` 从 81.2581 提高到 82.3263，但单次评测耗时约从 5,965 秒增至 64,275 秒。
- **E02 当前的正式评测。** 同一份最佳权重在 `clean/tta1` 下输出 `fused`、`point_head`、`closed_vision` 三个头，回执记录 7,265.25 秒。E02 尚无 `only_front`、`none` 或 TTA10 成绩。

### 2.3　E02 要回答的问题，图像能否只在有帮助时改答案？

**从哪里改起。** [F05a-V3](../full_training/experiments/v3/slots.json) 是项目在 PTv3 和 DITR 代码上设计的改法。E01 在恢复点云细节的过程中分四层加入图像。E02 让点云先独立给出每类的分数，只有投影合法的地方才让图像补一笔。两部分一起训练，纯点部分的参数也可能被改变。

| 读哪两个结果 | 要核对的内容 | 能回答什么 |
|---|---|---|
| 最终预测 `fused` 对 E01 | 同一轮次角色、同一图像条件、单次预测，按 150 个场景配对 | 整套新做法是否优于原先四层融合 |
| 最终预测对修正前 `point_head` | 对齐同一帧的同一个原始点，数两边都对、改对、改错、两边都错。再按第一章的三个分区、距离、类别拆开 | 哪些地方图像有帮助，哪里反而带来错误 |
| 关闭视觉修正 `closed_vision` 对 `point_head` | 先比 `none` 条件下的 `fused` 与 `point_head`，再用 `--skip-vision` 重推，逐点检查输出、读图次数和图像编码调用次数 | 检验关闭逻辑。两份 `closed_vision` 与 `point_head` 相同，只能说明输出口径相同，不能单独证明物理 0-Cam 或节省了图像计算 |
| `point_head` 对 C03 | 若要判断一起训练会不会损伤纯点能力，需用同种子独立训练的纯点模型作参照 | P0 和 P0′ 的种子、训练程序不同，不能替代这一对照 |

**目前的结论。** 用各自最佳权重、六路图像和单次预测，E02 比 E01 低 1.3896 个百分点。只看 E02，图像修正让全场 mIoU 提高了 3.6259 个百分点。两者的参照不同。前者比较两套模型，后者检查同一模型的修正效果。检查修正效果无需再训练一套 PTv3。

### 2.4　按每个点能否投到图像上比较

| 范围 | 有效标注点数 | E01 mIoU（%） | E02 mIoU（%） | E02 − E01（百分点） |
|---|---:|---:|---:|---:|
| 全部点 | 150,248,550 | 82.5635 | 81.1739 | −1.3896 |
| 有图点 | 115,637,761 | 82.3001 | 81.4635 | −0.8366 |
| 无图点 | 34,610,789 | 77.4555 | 68.8841 | **−8.5714** |

本表固定 `best/clean/tta1`。一帧中只要点投到任一路原始相机，就算有图。六路都投不到的点算无图。在只有前相机的数据集上，按前相机覆盖划分即可。相机失效、只开前视、屏蔽对应等属于另做的输入对照。分区没有有效标注点时标为不适用。

最需要解释的是无图区域。E02 在这部分的修正前后成绩相同，和 E01 的差距仍有 8.5714 个百分点。现有结果能定位差距，无法区分限制传播和联合训练各自的影响。[复算方法、误报与漏检示例、场景区间及源码](../records/analyses/v3_e01_e02_comparison_20261228.md#coverage)。

### 2.5　GPU 0 队列在验证什么

上午 10:27 的[原始终端回传](../records/experiments/gemini_gpu0_next_stage_20261228_r02/receipts/20261231_1026_CST_terminal.txt)覆盖[Gemini 本批配置](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/configs/training/gemini_gpu0_master_queue_20261227.json)的 19 个队列项，记录为 3 项完成、1 项运行、5 项等待、10 项跳过。这个统计只代表上午的旧控制器。下午已切换到 [Codex 补充队列](https://github.com/66322/pointcloud/blob/1b2c021065971161ae9f22c30a92db6f00e14a0a/docs/GPU0_SUPPLEMENT_QUEUE.md)，不能把两套计数直接相加。一个队列项可能包含多次训练，也可能只准备缓存或做诊断。V3 的 E03 等名额另计。

| 队列项 | 要回答的问题 | 本次状态 |
|---|---|---|
| S2_01–05 | LitePT 两种解码器的纯点成绩如何？官方实现能提供什么对照？ | S2_01、S2_02 已完成并被补充队列复用。S2_03、S2_04 预检失败，S2_05 执行失败，待后续补查 |
| PREP_08、S3_01–03 | 换用 LitePT 后，基础融合、按图像区域匹配和跨点传播各能提供什么信息？ | S3_01 已完成并被复用。SAM2 单帧测试已通过，但全量缓存未核验，S3_02、S3_03 尚未启动 |
| S4_01–02、S5_01–02 | 图像教给点云的知识能否保留？再加几何细节或高分辨率图像是否有帮助？ | 四项均因上游任务未完成而跳过 |
| S6_01–05 | 相机失效、时间错位、俯视空间关系、少标注和仅前视训练如何影响分割？ | S6_01 已从第 15 轮恢复到 16/50，其余四项尚未开始。S6_04 包含 1% 和 10% 两次少标注训练 |
| S7_01 | 单独移除组件或更换种子后，收益还在吗？ | 等待，默认不启用 |

**下午补充队列的新增内容。** 四组 E02+ 已加入队列，其中只有完整方案 `E02P_full_multiview_50ep` 有三次更新启动探针通过回执，完整训练尚未开始：

| 队列项 | 主要验证内容 | 当前状态 |
|---|---|---|
| `E02P_ab1_grad_isolation_50ep` | 关闭未训练纯图像头的可靠性评分，检查梯度隔离影响 | 已入队，未单独 GPU 探针，50 轮未开始 |
| `E02P_ab2_multiview_boundary_50ep` | 加入多视角边界约束 | 已入队，未单独 GPU 探针，50 轮未开始 |
| `E02P_ab3_blind_diffusion_50ep` | 在边界约束上加入盲区表面传播 | 已入队，未单独 GPU 探针，50 轮未开始 |
| `E02P_full_multiview_50ep` | 完整多视角、盲区传播、反事实门控和 V2P 蒸馏 | 小批探针通过，50 轮未开始 |

四组 E02+ 都保持 Gemini 原配置的 `WARMSTART=none`，batch 12、训练 workers 16、验证 workers 8。探针输出的 `origin_miou=2.5349` 是 `E02P_full_multiview_50ep` 三次更新过程值，不能和 50 轮终评 mIoU 比较。SAM2 单帧实测生成 333 个区域，只证明模型能加载和处理一帧，不能证明 28,130 帧离线缓存已完成。

<a id="next"></a>

## 第三章　后续的实验规划

**先用现有证据解释机制。** 第二章记录有启动或评测证据的任务。本章保留 V3 选项、FSC、GSRC 和复现候选的设计依据。当前补充队列单独列出，它复用 3 项已完成训练、续跑 1 项 S6_01，并新增 4 项 E02+，不能和上午旧队列的 19 项简单相加。

### 当前已经入队的补充实验

这部分是服务器上已经通过启动检查、等待 GPU 0 依次执行的具体任务，不是泛泛的候选方案。S6_01 当前先占用 GPU 0，四组 E02+ 排在它之后。它们都从各自配置的随机初始化开始，`WARMSTART=none`，不因为跳过已经完成的 LitePT 实验而改变训练协议。

| 任务 | 要验证的问题 | 当前状态 |
|---|---|---|
| `S6_01_CAMERA_FAILURE_ASYMGATE_EMA_50EP` | 训练时模拟相机掉线、过暗、过曝和模糊后，点云分支能否保住判断 | 已从第 15 轮恢复到 16/50，当前最佳验证 79.7510；正式三条件终评待训练结束 |
| `E02P_ab1_grad_isolation_50ep` | 未训练的纯图像头是否干扰融合，关闭其可靠性评分后是否改善 | 已入队，未单独 GPU 探针，完整训练未开始 |
| `E02P_ab2_multiview_boundary_50ep` | 多视角边界约束是否改善对应边界 | 已入队，未单独 GPU 探针，完整训练未开始 |
| `E02P_ab3_blind_diffusion_50ep` | 边界约束上的盲区表面传播是否帮助无图像点 | 已入队，未单独 GPU 探针，完整训练未开始 |
| `E02P_full_multiview_50ep` | 多视角、盲区传播、反事实门控和 V2P 蒸馏合用的总效果 | 小批探针通过，完整训练未开始 |

`E02P_full_multiview_50ep` 的三次更新探针 `origin_miou=2.5349` 只说明入口完成了参数更新，不能当作该实验的 mIoU。SAM2 已通过单帧实测并生成 333 个区域，但全量 28,130 帧轮廓缓存仍需 `manifest.json` 证明，依赖它的 S3_02、S3_03、S4 和 S5 任务暂不写成已启动。补充队列的固定代码和命令见 [提交 `1b2c021`](https://github.com/66322/pointcloud/blob/1b2c021065971161ae9f22c30a92db6f00e14a0a/docs/GPU0_SUPPLEMENT_QUEUE.md)。

| 想弄清什么 | 第一步 | 代码与排队状态 |
|---|---|---|
| 一起训练会不会让点云自己变差？ | 用 V3 的 C03 对 E02 修正前结果 | 主分支已有训练入口。V3 余下最多 11 个训练位，并非 11 项必跑 |
| 相机全坏时能否原样退回可靠的纯点模型？ | 固定已经训好的 P0，验证关闭图像前后逐点一致，再看六路能否提高分数 | FSC 部分实现。下面 8 项为调整后的核心设计，尚缺逐项配置和真实验证 |
| 图像是否常常取错位置？ | 先固定 E02 权重，量出附近有正确线索却取错的比例 | GSRC 有候选代码。原计划 10 次训练，先查能复用哪些 |

这三条研究线可以先后回答不同问题。若同一项缺图训练、图像增强或位置修正已在一种模型上做过，换到另一种模型前先写明新增的问题。不要把三列预算相加当作排队数。

### 3.1　延续 V3，按错误类型选择下一次实验

**来源与执行状态。** V3 是项目在 DITR、PTv3 和冻结的 DINOv2 上做的对照研究。[登记表](../full_training/experiments/v3/slots.json)有 19 种方法，上限为 8 次探索、3 次复核或参照、2 次前视专训。E01 和 E02 已占首批两位。主分支已有[接续程序](../full_training/experiments/v3/continuation_queue.py)和[本地实现检查](../full_training/docs/V3_IMPLEMENTATION_REPORT.md)，后续真实数据、显存和训练仍待验证。表里同一名额列出的多个改法最多选一个。 判断需要 E02 末轮成绩的条件时，先查对应回执。不能用最佳权重低 1.3896 个百分点的结果代替末轮差值。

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

**怎么判读。** [V3 的评测规则](../full_training/experiments/v3/v3_protocol.json)以同一验证集原始点、单次预测为主。常规晋级看六路末轮提高至少 0.20 个百分点、最佳轮也提高，逐个去掉一个场景后最小差值仍为正，五组场景至少三组为正。还要核对卡车、自行车等重点类。针对缺图等特殊条件另有判据，详见[判断程序](../full_training/experiments/v3/decision.py)。

**完整程序和节省算力的建议分开看。** [原接续流程](../full_training/docs/V3_RUNBOOK.md)已接入前视专训。走到复核阶段会安排 C01、C03、V01，有锁定候选再做 C02、V02。末轮十次预测登记给 E01、锁定候选和这五个复核或前视名额。若只想先回答第二章的一个问题，建议先利用已有权重做诊断，另列缩减后的计划。这里没有变更接续程序。

### 3.2　先用现有模型查原因，不重新训练

12 月 24 日的复盘 08、09 提出先做诊断，再组合改动。下面按实际模型能输出的内容整理。**三份输出已经属于 E02，E01 只有原融合结果。** E02 的配对计数已回传，但 `--skip-vision` 的物理等价性仍缺证据。三个区域各自的平均分不能倒推出哪个点被改错。缺逐点输出时，需要用同一份权重重做推理并当场对齐。

| 问题 | 用什么模型，怎么查 | 结果会改变什么决定 |
|---|---|---|
| 关闭图像能否还原纯点判断（诊断 D1、D2） | 按第二章在 E02 上比较显式跳过视觉计算与修正前的逐点类别分数，记录最大绝对差、变类点数、读图和编码次数。再看图像加回来后的纠错和误改 | 若关闭仍改写，先查实现。E01 的 `none` 无法充当这一对照 |
| 为什么盲区会一起下降（D3、D4） | 固定 E01 末轮，按原始点比较六路与仅前视。把盲区分成同一小格有没有可见代表点两组，再看误改和漏检 | 判断是否值得先查代表点回填。两组有差别也只能说明有关联 |
| 遮住、弄模糊或移动图像后，错误集中在哪（D5、D6） | 在固定子集上测 D0、E01 的清晰图、模糊图、打乱图块和相机角度偏差。对真实夜雨场景另列 E01 与 P0′，报样本数 | 区分取图位置问题和图像质量问题。人工退化与真实天气单列，不能互相替代 |
| 模型真的利用了图片内容吗（E0-2） | 固定 D0 和点云，依次用真实照片、同帧打乱图块、其他场景照片、均值图、全零图 | 若错误照片也能达到相近分数，先查模型是否只用了位置和有无图像的提示 |
| 更清晰的位置或图片是否有用（E0-3） | 固定 D0，比较取整、在相邻位置间插值和 518×924 高分辨率。每次只换一项，另记耗时和显存 | 决定 C3 是否值得加入高分辨率。历史 B1 同时改了训练和评测，不能直接代替 |

D7 负责记录两侧是否用了相同数据、权重角色和预测次数。筛选可固定约四分之一验证帧（1,505 帧），注明抽样清单。正式比较仍用全部 6,019 帧。子集结果不上论文复现表。

### 3.3　FSC，保留纯点模型的答案，只允许图像局部修正

**为什么单独做。** E01 的盲区损失和十轮随机缺图训练的六路代价提示，需要一个能直接退回纯点预测的对照。FSC 是项目自建方法，使用我们按 PTv3 作者程序训练的 P0 最佳权重，固定点云模型和图像编码器，只训练一个小型修正网络。图像看不到的点保留原来的判断。代价是这些点也无法从图片直接受益。

**先把三个字母读成三句话。** O 是原始纯点答案。O+P 允许旁边的点提供修正，O+V 允许照片提供修正，O+P+V 同时叠加两种修正，而且仍是同一次训练输出的不同报告头，不另算一次训练。P 和 V 各有 9,296 个可训练参数，在相同允许修正的位置比较。用 O+V 减 O 看加图后的总收益，用 O+V 减 O+P 看同样多的参数用于图像是否更值。O 不需要重训，须先核对 P0 权重身份并在同一程序得到 O。

**下面是对 09 的建议调整，尚未执行。** 原方案有 4 个逐级改进、最终纯点对照和 3 个去掉单项的复验。若 C5 和 C4 只差随机缺相机训练，C4 就是去掉这项后的对照。建议把空出的名额用于最初的 B0-P，仍为最多 8 次 50 轮。若两组还有别的差异，不能这样复用。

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

**什么结果才值得保留。** 每次先写明主指标和允许的六路损失，按场景配对报差值和 95% 区间。区间跨零时写“尚不能确认单项贡献”。加入一组改动只能说明这组改动的总效果。每一级还要逐点确认盲区与 O 完全相同，零相机时读图和图像网络调用均为零、全场输出与 O 相同。只看四舍五入后的 mIoU 相等不够。

**代码做到哪里。** [主分支的早期版](../full_training/experiments/fusion/frozen_student_correction/README.md)用于前视。[六路候选说明](https://github.com/66322/pointcloud/blob/bd97ca992b96bb1b71941bd97a1a262cbde515e3/full_training/experiments/fusion/frozen_student_correction/README.md)、[C5 配置](https://github.com/66322/pointcloud/blob/bd97ca992b96bb1b71941bd97a1a262cbde515e3/full_training/experiments/fusion/frozen_student_correction/configs/correction_50ep.json)和[固定系数配置](https://github.com/66322/pointcloud/blob/bd97ca992b96bb1b71941bd97a1a262cbde515e3/full_training/experiments/fusion/frozen_student_correction/configs/correction_50ep_g1.json)来自 `origin/deepseek@bd97ca9`。已有原始点各自的可见范围、零相机跳过图像、多层取图和输出后调节。与 09 草案相比，随机训练从 1 路起，质量在修正后调节。深度筛选的 3×3 像素和 C3 的 3×3 特征块是两项功能。逐项配置、区域特征汇总、训练时退化和末轮评测入口尚需补齐或验证。不能据此认定八项都已能直接开跑。

### 3.4　要等前面有证据再决定的实验

**GSRC，投影偏了一点，能否从附近找回来？** 项目沿用 E02 的逐点修正，新增局部候选位置和可信度判断。先用固定权重检查误差是否集中在标定不准、遮挡或边缘。第一章 L2 的末端搜索落后于四层基线，必须保留和 E02 同结构的对照。下表均未取得真实训练结果。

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
| E01 + SD | 把项目图像细节方案放进 DITR 六路融合，检查能否从前视图像推广到全场 | 对齐 E01 的种子、权重角色和单次预测。09 拟看全场能否多 0.50 个百分点且区间排除 0 |
| D-DITR-lite | 旧方案拟让只看点云的模型在训练中向图像模型学习，部署时不读图 | 仍是设想。先验证不读图，再与同条件纯点模型比较，和 E08 的教师学习方案先核对区别 |
| [官方 LitePT-S](../full_training/reproduction/R01_litept/README.md) | 作者权重复评、官方训练和项目实现分别记录 | [本批](../records/experiments/gemini_gpu0_next_stage_20261228_r02/README.md#skips) S2_01、S2_02 为项目实现。官方流程 S2_03 预检失败，未取得官方评测结果 |

<details>
<summary>其他旧提案、只写过部分代码的方向和暂停原因</summary>

- [其他论文候选](../full_training/docs/NEW_BASELINE_QUEUE.md)包括 Volt、PointCNN++、VaViT、RangeViM、GeoID、Utonia、VINO 和 AnyUp。最后一项是借用模块。候选列表本身不能证明已经复现。
- [项目提案](EXPERIMENT_PROPOSALS.md)与[四个方向讨论稿](FOUR_BRANCH_RESEARCH.md)用于查设计来源。早期[249 条登记](../records/analyses/experiment_registry_249.csv)含组合方案和仅有配置的条目。旧版 PMM、相机布局、图像内容替换和语义分组等需先查[历史代码索引](archive/R03_REDESIGN_SOURCE_INDEX.md)。有模拟示例不等于真实训练已接通。
- 20 轮中间存档的 T1 计划缺完成记录。B11、B26、B29 旧表未列出实现。B16–18、B20、B32 仅部分实现或尚未接通。以前标成“被阻塞”的实验先查它依赖的任务。已跑的 B34、VISPROP 等查[同名任务清单](../records/analyses/reuse_20261211.csv)及第一章，不能据旧待办重排。

</details>

<a id="records"></a>

### 3.5　回传数据放在哪里，下一次怎么更新

**想查一个分数，直接点它。** 例如点击 E01 末轮六路的 [81.2581](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval/last/tta1/clean/main/summary.json)，就能看到这次终评。沿目录往上读，`last` 是第 50 轮，`tta1` 是单次预测，`clean` 是正常六路，`main` 是该模型的主输出。回到[这次训练的文件夹](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01)可以查训练曲线和完成记录。核对最佳轮时要改看 `best` 目录。

| 想看什么 | 从哪里找 | 查找提示 |
|---|---|---|
| 11 月记录、补传和撤回 | [早期实验](../records/experiments/) · [分析目录](../records/analyses/) | 先看该批 README，再看对照表、补件和更正。有撤回说明时按更正使用 |
| 12 月短训 | [服务器上传](../records/server_uploads/) · [95 次训练](audits/cleanup_20261216/CODEX_TRAINING_TRACE_95_20261216.csv) · [288 条评测](../records/analyses/evaluation_evidence_20261214.csv) | 用批次 `run_id` 加任务名 `job_id` 一起找，核对训练和评测指向同一权重。少数分数由后续材料补齐，来源见 `metric_source` |
| D0、F0、五个几何检查 | [12 月 18 日上传](https://github.com/66322/pointcloud/tree/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/december_full_01/20261218_041256_552430_UTC) | 查训练摘要和曲线。D0、F0 首次终评中断，后来的完整分数在下一行 |
| P0′、RGB、SD、D0/F0 补评 | [12 月 21 日上传](https://github.com/66322/pointcloud/tree/8708038c44df25fec3a41cee26f3166089ae1d53/records/server_uploads/20261218_core/20261221_022518_419395_UTC) | `20261218_core` 放主批，`20261218_core_rgb_retry` 放补跑成功的 RGB。P0 的原件另在第一章论文表 |
| E01 的第一批原件 | [完成记录](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/completion.json) · [每轮数据](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/epochs.csv) · [评测目录](../v3_stage1_20261221_r02/E01_s1_d0_v3_r01/eval) | 回传目录为 `v3_stage1_20261221_r02/E01_s1_d0_v3_r01/`。里面有的条件只留状态，分数以相应评测摘要为准 |
| E02 的 main 回执 | [批次 README](../records/experiments/v3_stage1_20261221_r02/README.md) · [上传回执](../records/server_uploads/E02_s1_f05a_v3_r01/20261228_065618_796954_UTC/README.md) · [fused 摘要](../records/server_uploads/E02_s1_f05a_v3_r01/20261228_065618_796954_UTC/evaluation/fused/summary.json) | `main` 提交为 `2b8bd675b16b7224427e9d14492b4893ab9f8108`。训练和三头 `clean/tta1` 评测均已完成，权重与逐点预测仍在服务器 |
| GPU 0 的 LitePT 和相机失效实验 | [批次记录](../records/experiments/gemini_gpu0_next_stage_20261228_r02/README.md) · [终端摘录](../records/experiments/gemini_gpu0_next_stage_20261228_r02/receipts/20261231_1026_CST_terminal.txt) · [前 30 轮分析](../records/analyses/s3_litept_ditr_base_progress_20261230.md) | 12 月 31 日回传含 19 项状态和 S6_01 前 10 轮。S3_01 的终评分数查本批子目录 `S3_litept_ditr_base_50ep/completion.json` |

**本地找不到某个目录时。** 上面两批 12 月 18、21 日链接固定在仓库版本 `8708038`，E01 的完整评测固定在 `7984faa`，E02 回执已进入 `main` 的 `2b8bd67`。它们是不同时间回传的文件，不一定都出现在同一历史目录中。固定版本链接保留当时的证据，需要仓库访问权限。大模型参数文件仍按回执给出的服务器路径与文件指纹找，摘要本身不能拿来加载模型。

**以后每多一份回传，按这四步更新。**

1. **先认清是哪一次。** 记录实验编号、批次与任务、时间、数据集与划分、代码版本、配置、评测规则版本和权重文件指纹。重传只更新原行，续训写断点，从头重训另起一行。作者权重复评、自训和继续微调分开写。
2. **写给自己看。** 用一句话说为什么做、借用了哪篇论文的哪段代码、哪些是本项目新设计。列出直接对照，说明改变和保持不变的部分。把种子、批量、轮数、学习率、损失、数据增强、卡数和运行命令放进链接的配置或回执。
3. **填入可比较的成绩。** 注明最佳或末轮、预测次数、相机组合、帧数与点集。并列两端 mIoU、差值、mAcc、OA、重要类别、场景区间和耗时显存。分区和逐点检查按实验目的添加。每个分数链接到对应文件，失败项保留日志和退出原因。缺数据写“待回传”，不能写 0。
4. **写结论和下一步。** 哪些点改对，哪些点改错，付出了什么代价，还有什么不能解释。写清继续、暂停或补哪一个对照。训练已完成但终评未齐时，第一章列已有成绩，第二章记录缺口。全部收齐再移出第二章，第三章同步取消已完成的计划。

**一条反馈的例子。** M1 已经用过模糊图训练，再要求清晰和模糊时尽量给出相同答案，模糊图提高 0.245305，清晰图提高 0.323646。用模糊图的增量减清晰图的增量，得 −0.078341 个百分点。场景配对区间 [−0.326, +0.115] 跨过 0。可以写“两种输入都提高”，还不能写“专门解决了模糊问题”。[查看两项增量和区间](../records/analyses/redesign_20261213_comparisons.csv) · [其他条件对照](../records/analyses/paired_condition_effects_20261212.csv)。

[回到开头](#handbook)
