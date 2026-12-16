# 新增基线的论文数据与科研分析

覆盖 `deepseek/full-training` 在 `e0406ca` 登记的 R01–R08 和 A01。数据来自论文、补充材料和作者模型库。nuScenes 指 lidarseg 验证集，mIoU、mAcc、allAcc 和逐类 IoU 以百分数表示，差值以百分点表示。R09 HilDA 和 R10 LOSC 仍按原队列作为条件项。现有四支实验的直接对照继续以各自方案和实跑配置为准。 [DeepSeek 新增基线队列](https://github.com/66322/pointcloud/blob/e0406ca9b578c82aec59b0dd980eae8791e4d161/full_training/docs/NEW_BASELINE_QUEUE.md)

## 论文与作者发布结果

| 编号和用途 | 作者实验数据 | 复评和引用时记录的口径 | 一手来源 |
|---|---|---|---|
| R01 LitePT-S · CVPR 2026 · 轻量点云主干 | 有分片和 TTA 时 LitePT-S **82.2**、PTv3 **80.4**。两者同时关闭时 **80.4**、**78.3**。参数量分别为 **12.7M**、**46.1M**。作者位置编码消融中，无 PointROPE、球坐标、笛卡尔坐标依次为 **79.6 / 80.7 / 82.2** | 两种评测条件内的 LitePT 优势分别为 **+1.8**、**+2.1**。LitePT 自身相差 1.8，由分片与 TTA 共同变化产生。原生普通验证、单次原始点评测与作者完整终评各自登记。位置编码结果可支持对输入几何与位置编码的设计取舍 | [LitePT 补充材料表 2、5、11](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Yue_LitePT_Lighter_Yet_CVPR_2026_supplemental.pdf)、[arXiv 表 22](https://arxiv.org/html/2512.13689)、[作者模型库](https://github.com/prs-eth/LitePT#model-zoo) |
| R02 Volt-S · ECCV 2026 · 点云 Transformer 与训练配方 | 论文单数据集 nuScenes val **81.0**，作者模型库单数据集发布权重 **81.1**，**23.7M** 参数 | 两个值分别对应论文与发布来源，复评发布权重时保存普通和正式终评。论文的 CNN 特征蒸馏发生在训练阶段，推理仍是纯点。单数据集和联合数据集版本分别引用 | [Volt 表 2](https://arxiv.org/html/2604.19609#S4)、[作者模型库](https://github.com/YilmazKadir/Volt#semantic-segmentation-single-dataset-training) |
| R03 PointCNN++ · CVPR 2026 · 原始点卷积与 MSC | 同一 ResUNet2 + MSC 比较中，PointCNN++ **78.2 mIoU / 85.3 mAcc、2.43 GB、0.102 s/iter**，MinkowskiEngine **74.4 / 81.7、2.61 GB、0.131 s/iter**。公开指南中发布 MSC 起点 **约 76.31 → 77.84**，重训 MSC 起点 **约 76.13 → 78.15** | 两条箭头左侧是普通验证峰值，右侧是同来源的 val 投票终评。两条公开记录的名次随评测口径反转。保留 MSC 初始化来源和测试投票设置，论文效率沿用原测量工况 | [PointCNN++ 表 3](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_PointCNN_Performant_Convolution_on_Native_Points_CVPR_2026_paper.pdf#page=8)、[作者 MSC 微调指南](https://github.com/robbyant-research/pointelligence/blob/e8a078e73cb38a1995bd8389f8729caa27d9eee4/docs/reproduction/05_pointcept_msc_finetune.md) |
| R04 VaViT-B · 2026 预印本，作者标注 WACV 2027 · 纯点 ViT | nuScenes 单次 **81.3**，发布 `last`/`best` 均 **81.3**。同论文单次比较中，作者复评 LitePT **80.7**、PTv3 **78.9**。S/B/L 分别是 **80.6 / 81.3 / 81.0**，参数约 **21 / 86 / 304M** | 论文表 1 可作为同一作者、同一验证集及无 TTA 的系统对比。其 LitePT 80.7 与 LitePT 附录 80.4 归属不同作者记录。论文还评估了训练增强，可为后续点云增强对照提供依据 | [VaViT 表 1、6–8](https://arxiv.org/html/2605.31177v1#S4)、[作者模型库](https://github.com/valeoai/VaViT) |
| R05 RangeViM · KES 2026 · 距离图与效率 | nuScenes val **76.88**，作者发布权重和逐类指标。自行车 **45.68**、行人 **74.66**、交通锥 **64.80** | 保留距离图尺寸、近点覆盖远点的规则和回传方式。逐类得分提出问题，投影点保留率和原始点回传实测用于解释原因 | [论文](https://www.sciencedirect.com/science/article/pii/S1877050926036951)、[作者权重及逐类 IoU](https://github.com/winprn/rangevim#nuscenes-per-class-iou-) |
| R06 GeoID · CVPR 2026 · 腐蚀与测试时适应 | nuScenes-C 八类腐蚀平均 mIoU，固定源模型 **51.25**、DUA **51.71**、GeoID **56.73**。相对固定源模型 **+5.48** | 使用同一源模型权重分别运行固定权重与作者适应协议，沿用作者的腐蚀与严重度分组，同时记录重置边界、时序、更新步数和时耗 | [GeoID 表 2](https://openaccess.thecvf.com/content/CVPR2026/papers/Kim_Test-Time_Training_for_LiDAR_Semantic_Segmentation_under_Corruption_via_Geometric_CVPR_2026_paper.pdf#page=7)、[作者代码](https://github.com/hskim617/GeoID) |
| R07 Utonia · ICML 2026 · 跨域预训练 | 线性头 **75.5 / 84.8 / 93.7**，冻结编码器训解码器 **78.2 / 87.1 / 94.3**，完整微调 **82.2 / 88.3 / 94.8**，依次为 mIoU、mAcc 与 allAcc | 三行沿用同一预训练方法，训练范围逐步扩大。保留权重版本、输入字段及预训练数据范围。补记原论文是否涵盖目标数据源，以及我们实际使用的权重、下游划分与可用模态 | [Utonia 表 4](https://arxiv.org/html/2603.03283v1)、[ICML 论文](https://proceedings.mlr.press/v306/zhang26gs.html) |
| R08 VINO · 2026 预印本 · 视觉参与预训练 | 冻结 Volt-B 编码器，3D-only Stage 1 **76.7**，加 2D 监督的 Stage 2 **80.6**。Stage 2 联合微调 **83.2** | 线性头组内差 **+3.9**。Stage 2 同时增加训练阶段和视觉监督，论文表 5 反映完整阶段变化。表 6 的 83.2 对应另一种下游训练协议。下游推理仅用点云。已发布检查点与确实能执行的下游组分别登记 | [VINO 表 5–6](https://arxiv.org/html/2611.07176v1#S4.SS1)、[作者资源](https://github.com/AdrianKruse/VINO) |
| A01 AnyUp · ICLR 2026 Oral · 图像特征上采样迁移 | 2D 稠密分割，表 2 的 COCO-Stuff 线性探测下双线性 **59.48**、AnyUp **62.16**。表 11 中固定 DINOv2 ViT-S 预训练线性头、224 像素条件下是 **35.54** 和 **37.91** | 两项差值分别是 **+2.68**、**+2.37**。图像像素指标用于选候选方法。DITR 中的投影原始点、固定网格、错位与模糊属于 A01 自己的评测。已有 A01 协议仍待真实入口 | [AnyUp 表 2、11](https://arxiv.org/html/2510.12764)、[作者项目页](https://wimmerth.github.io/anyup/) |

## 可直接用于设计对照的数据

前三列来自 VaViT 表 1，在 nuScenes val 无 TTA，LitePT 和 PTv3 由 VaViT 作者复评。第四列来自 RangeViM 作者仓库，同为 nuScenes val，用于定位值得复查的类别。 [VaViT 表 1](https://arxiv.org/html/2605.31177v1#S4)、[RangeViM 逐类 IoU](https://github.com/winprn/rangevim#nuscenes-per-class-iou-)

| nuScenes 验证集 | PTv3 | LitePT | VaViT-B | RangeViM |
|---|---:|---:|---:|---:|
| **mIoU** | 78.9 | 80.7 | 81.3 | 76.88 |
| 隔离栏 | 79.7 | 79.2 | 79.6 | 74.80 |
| 自行车 | 49.7 | 52.3 | 54.4 | 45.68 |
| 公交车 | 95.6 | 95.7 | 95.2 | 93.77 |
| 小汽车 | 93.6 | 94.2 | 93.9 | 90.05 |
| 工程车辆 | 46.0 | 64.4 | 65.4 | 54.19 |
| 摩托车 | 84.6 | 84.8 | 88.8 | 83.36 |
| 行人 | 82.2 | 82.8 | 83.6 | 74.66 |
| 交通锥 | 70.1 | 68.9 | 72.0 | 64.80 |
| 挂车 | 72.9 | 72.9 | 74.1 | 72.30 |
| 卡车 | 84.0 | 87.7 | 87.3 | 83.76 |
| 可行驶路面 | 96.9 | 97.0 | 97.1 | 96.46 |
| 其他平面 | 74.7 | 76.7 | 75.3 | 71.87 |
| 人行道 | 76.3 | 77.3 | 77.0 | 75.41 |
| 地形 | 75.5 | 76.8 | 76.2 | 74.00 |
| 人造结构 | 90.8 | 91.1 | 91.3 | 88.53 |
| 植被 | 89.1 | 89.6 | 89.7 | 86.36 |

1. **点云的增益可能集中在少数类。** VaViT-B 相对该表 PTv3 的 mIoU 高 2.4，工程车辆高 19.4，可行驶路面高 0.2。LitePT 整体高 1.8，交通锥低 1.2。VaViT 模型从 B 放大到 L 也由 81.3 降至 81.0。项目的 P1 历史差值为 +0.375，配对场景区间为 [−0.426, +0.975]，移除一个高影响场景后为 −0.159。优先同时记录逐类支持量、按距离与边界分桶的 TP/FP/FN、逐场景混淆矩阵。R01 给出轻量主干参照，R02/R04 给出 Transformer 系统参照，R03/R05 分别用于检验原始点局部细节和距离图投影的得失。 [VaViT 表 1、7](https://arxiv.org/html/2605.31177v1#S4)、[项目配对场景复算](../../records/analyses/redesign_20261213_comparisons.csv)
2. **图像细节、对应可靠性与融合隔离可以用同一批点分开分析。** AnyUp 的 2D 增益支持开展 BILINEAR 与 ANYUP 的等网格比较。固定同一 DITR 权重、同一 37×66 目标网格、同一低分辨率编码特征与同一参考点集合，登记 AnyUp 使用的 RGB 引导。原生分辨率、高分辨率输入和插值放大 RGB 沿 A01 各自对比。对齐时若边界获益，继续看偏航 ±3° 下净纠错是否保留。模糊按项目原定义复用。F0 历史六路组合 +0.506 同时涉及赋值掩码和缺失值传参。M1 模糊增强在模糊下 +0.911，一致性的额外收益尚不明确。针对这些历史情况应记录正确转错误、错误转正确，并同步报可见率，便于判断上采样是在补细节还是放大污染。 [AnyUp 表 2、11](https://arxiv.org/html/2510.12764)、[四支计划中的历史证据](EXPERIMENT_PROPOSALS.md)
3. **训练用图像与推理用图像对应两项研究问题。** R07 的三种下游训练范围可定位冻结表征和任务适配的空间。R08 表 5 给到冻结编码器的 Stage 1/2 对照，适合检验视觉监督能否在推理纯点时保留收益。若后续要单独归因给视觉监督，需另审从同一 Stage 1 继续、额外训练步数相同的纯 3D 对照。融合研究仍用对应的 DITR/F0 基线，原生六路、仅前视及无图下分别统计全场、参考前视覆盖区、前视外和六路均不可见区。nuScenes 的仅前视是固定覆盖的诊断，可为只提供一路相机的数据集形成假设。 [Utonia 表 4](https://arxiv.org/html/2603.03283v1)、[VINO 表 5–6](https://arxiv.org/html/2611.07176v1#S4.SS1)

GeoID 表 2 的数值可用于安排点云腐蚀诊断。雪和串扰的增益较大，湿地面和回波不全的变化很小。串扰中 GeoID 的 30.84 低于 DUA 的 32.90。后续汇报保留各条件的分项成绩和额外适应时耗。表中的 `Motion Blur` 指 LiDAR 腐蚀，历史 M1 的模糊发生在 RGB 相机。 [GeoID 表 2](https://openaccess.thecvf.com/content/CVPR2026/papers/Kim_Test-Time_Training_for_LiDAR_Semantic_Segmentation_under_Corruption_via_Geometric_CVPR_2026_paper.pdf#page=7)

| nuScenes-C 腐蚀 | 固定源模型 | GeoID | 差值（百分点） |
|---|---:|---:|---:|
| 雾 | 47.23 | 57.40 | +10.17 |
| 湿地面 | 69.12 | 69.27 | +0.15 |
| 雪 | 37.69 | 53.91 | +16.22 |
| LiDAR 运动模糊 | 67.20 | 69.12 | +1.92 |
| 缺束 | 63.07 | 63.49 | +0.42 |
| 串扰 | 19.71 | 30.84 | +11.13 |
| 回波不全 | 59.62 | 59.72 | +0.10 |
| 跨传感器 | 46.38 | 50.11 | +3.73 |
| **平均 mIoU** | **51.25** | **56.73** | **+5.48** |

## 归档与执行顺序

| 工作项 | 留下的证据 | 完成后回答的问题 |
|---|---|---|
| 找齐每个已登记模型的作者配置、发布权重和官方评测入口，优先复用已验证的同协议结果。按原论文评测发布权重，有缺项时在同一权重上补测 | 作者引用、权重版本、实际输入与增强、验证集、模型选取规则、普通验证与正式终评 | 能否复现作者发布结果？差异集中在哪些类别或评测环节？ |
| 对审核通过且确实要自己训练的模型跑作者完整预算。按作者协议定初始化、采样、调度、轮数、评测，允许硬件适配批量并记录差异 | 每轮主辅损失、LR、训练/验证耗时、作者验证 mIoU 与逐类结果、最佳轮和端点、正式终评混淆。论文值、本项目作者权重复评、本项目自训三列分开填写 | 差距出现在何时？来源是优化进程、选模、测试协议，还是模型能力？ |
| 按研究问题增加相同验证点上的比较。点云先按 0–20、20–40、≥40 m 与类别分析，图像与融合增加固定参考覆盖与几何条件，GeoID 按原腐蚀协议记录固定权重与适应分别的结果 | 16 类混淆、各分桶支持量、同场景配对差值，比较相同点集时以场景为单位估计区间。记录实际端到端时延和显存。常规只保留聚合统计 | 效果是否集中在少数场景、薄结构、远距、可见区域，或由测试时额外计算获得？ |

复用现有 PTv3 的 50 轮自训结果，训练期普通验证最佳 **78.17**、十 TTA 终评 **80.62**，作者权重同协议复评 **80.31**。DITR 历史 **82.48** 是作者兼容权重复评，当次测试增强数待核，独立 D0 仍待完整训练。R01–R08 和 A01 的本项目成绩等真实记录回传后填写。 [项目复现总表](../../docs/REPRODUCTION.md)、[完整训练状态](STATUS.md)
