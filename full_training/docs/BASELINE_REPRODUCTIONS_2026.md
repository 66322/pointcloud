# 2026 年基线复现计划

本计划补充[四支完整训练方案](EXPERIMENT_PROPOSALS.md)。已发表论文按正式发表年份登记，2026 年预印本另外标记。比对论文、作者代码、公开配置和模型库后，优先选择在相同数据集上具有可运行入口的模型。本文所有新增任务均为待审计划。既有 PTv3 自训结果和 DITR 作者权重复评沿用[复现总表](../../docs/REPRODUCTION.md)。

DeepSeek 新增的 R01–R08 与 A01 对应[论文数据与科研分析](BASELINE_PAPER_EVIDENCE_2026.md)，可按编号核对原文数值、评测口径和建议保留的诊断证据。

## 固定协议与允许改动

- 固定原模型版本、初始化和预训练来源、训练与验证划分、类别及忽略标签、输入帧数和模态、采样与增强、损失、优化器、学习率调度、完整轮数或训练步数、EMA、选模和官方评测。原配置继承的值也纳入最终配置。
- 卡数、每卡批量、数据加载进程、数据路径和输出路径随机器调整。能保留全局批量时优先保留。例如 LitePT 公布的 4 卡各 3，可先评估两张 H800 各 6。单卡 12 也可实测。卡数变化会影响本地 BN 的统计、Mix3D 配对和抽样，归档实际变化。
- 必须改全局批量时，先记录原值与拟改值，算出每轮更新数、总更新数和 warmup 长度。按作者已有规则调整学习率。按轮调度与按步调度分别处理。梯度累积只能保留名义有效批量，应检查调度步进，同时记录它与原 BN 和增强的差别。改变全局批量的结果标为硬件适配复现。
- 作者实跑种子优先。若作者发布的是 `seed=None` 且实跑日志缺失，沿用作者的自动取种子机制并保存生成值。以后从该模型出发做改进时，基线与改进使用同一已记录的种子。组内常量不套到其他论文。
- 公开资料冲突时保留具体出处。先用发布权重、发布配置和该实验的作者日志定位表格对应的运行。配置可运行但仍无法对应发表结果时，记录为作者公开配置复现，并列出差异。

## 候选及执行顺序

| 顺序与方向 | 候选与原协议 | 复现范围及对照 | 一手来源 |
|---|---|---|---|
| 1 · nuScenes 纯点 | **LitePT-S · CVPR 2026**。50 轮，全局批量 12，作者启动为四卡，5 cm 训练体素，AdamW + OneCycleLR，峰值 0.002 / 0.0002，CE + Lovász | 先用作者 `model_best.pth` 和原工具复评 nuScenes val，已有同口径成绩即可复用。再独立随机初始化跑完整 50 轮，优先双卡各 6 或实测单卡 12。82.2 是作者有分片和 TTA 的基准，附录 80.4 同时去除分片和 TTA，不能直接拿来代表只关 TTA。是 E/U 之外的轻量点云系统参照 | [论文与项目页](https://litept.github.io/)、[原配置](https://github.com/prs-eth/LitePT/blob/436d04801c8151faebe66a1b2d368a9711e7e6aa/configs/nuscenes/semseg-litept-small-v1m1.py)、[附录表 2、11](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Yue_LitePT_Lighter_Yet_CVPR_2026_supplemental.pdf)、[作者权重](https://huggingface.co/prs-eth/LitePT/tree/e95fc58/nuscenes-semseg-litept-small-v1m1) |
| 1 · SemanticKITTI 纯点 | **RangeRet · WACV 2026**。作者 YAML 为 64 轮、每批 8、64×1024 距离图、AdamW、WarmupCosine、原类别权重与 KNN 回传 | 先用 `rangeret-kitti-657.pt` 在原生序列 08 复评，作者模型库记录 val 65.7、test 64.5。复训优先单卡原批量 8。它补充距离图网络的效率与远距离对照。配置中 `learning_rate=0.01` 与旁注的 AdamW 建议不同，复现按作者有效配置与训练器核对，不能自行照注释改成 0.0001 | [作者训练评测与模型库](https://github.com/SiMoM0/RangeRet/tree/c198144169c6fc8ddfc990f78639c3f162bfa82f)、[原配置](https://github.com/SiMoM0/RangeRet/blob/c198144169c6fc8ddfc990f78639c3f162bfa82f/config/RangeRet-semantickitti.yaml) |
| 1 · nuScenes 多模态 | **DITR · 3DV 2026**。延续已规划的 D0，50 轮，种子 24549500，作者双卡各 6，项目双组短实测已支持单卡 12 | 保留历史作者权重复评结果。确认正式训练使用的 DINOv2 ViT-L/14 Reg4 预训练后，再做独立 50 轮。正式全场 mIoU、逐类及效率为融合主参照，覆盖率和缺图按项目统一专项另测 | [DITR 原码与权重](https://github.com/RWTHVision/ditr/tree/f66d1dadb82e97ded7750567a043e4783305b01c)、[作者训练日志](https://huggingface.co/rwthvision/ditr/blob/a656b4385aa28060b30152676023903a923b4a17/nuscenes/semseg-ptv3_dino-L/train.log)、[已实测的批量](STATUS.md) |
| 2 · 训练看图、推理纯点 | **D-DITR · 3DV 2026**。发布配置为 50 轮蒸馏 + 50 轮语义微调，两个阶段全局批量均为 12，配置种子分别为 14047740 和 32336762 | 优先复评最终微调权重，作者仓库记录 nuScenes val 80.9。若先用作者蒸馏权重再跑完整 50 轮，记为下游微调复现。两阶段都按作者配置重跑才记完整链路。保留发布配置指定的蒸馏末轮初始化。与 §7 图像教师对应，部署仅用点云 | [作者模型库](https://github.com/RWTHVision/ditr#model-zoo)、[蒸馏配置日志与权重](https://huggingface.co/rwthvision/ditr/tree/main/nuscenes/distill-ptv3_nuscenes_dino-L)、[微调配置日志与权重](https://huggingface.co/rwthvision/ditr/tree/main/nuscenes/semseg-ptv3_weight=distill-ptv3_nuscenes_dino-L) |
| 2 · nuScenes 纯点 | **JPT-B · 2026 年 12 月预印本**。80 轮，全局 12，原版 token 保留率、BF16、EMA 及 OneCycleLR，AdamW 权重衰减 0.01，峰值 0.002 / 0.0002 | 已核到 nuScenes 训练入口和配置，尚未核到可直接复评的 nuScenes 官方头权重。优先按作者入口复训一个 JPT-B，论文报 82.5 val。独立回答平坦 Transformer 与分层点云网络的系统比较。JPT-S 需要效率对照时再单列，原始短训数据不能替代 | [原文表 1、附录 B](https://arxiv.org/html/2612.11389v1)、[原代码](https://github.com/octree-nn/jpt/tree/8feefdede3c13f589eed5afaef166e24e01e0fdb)、[S 基础配置](https://github.com/octree-nn/jpt/blob/8feefdede3c13f589eed5afaef166e24e01e0fdb/configs/nuscenes/semseg-jpt-v1m1-small.py)、[B 覆盖配置](https://github.com/octree-nn/jpt/blob/8feefdede3c13f589eed5afaef166e24e01e0fdb/configs/nuscenes/semseg-jpt-v1m1-base.py) |
| 2 · RGB 独立分割 | **Pixio-H/16 · CVPR 2026**。首选 ADE20K 150 类线性头协议，冻结发布编码器，256 裁剪，60 轮，作者每卡 2 × 8 卡，全局 16，LR 0.0002，原滑窗评测 | 复现完整下游线性头训练，作者记录 50.2 mIoU。两卡各 8 仅作为保留全局批量的建议，先实测显存。保持发布编码器、SyncBN 与原评测。ADE20K 稠密 mIoU 与 nuScenes 点投影稀疏 RGB 指标分表，后者是本项目新增实验。发布代码环境记录为 PyTorch 2.8 + CUDA 12.8 | [正式论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_In_Pursuit_of_Pixel_Supervision_for_Visual_Pre-training_CVPR_2026_paper.pdf)、[原代码和编码器发布](https://github.com/facebookresearch/pixio/tree/5868b47eba9132ba21faef0c29ea705712768690)、[ADE20K 原配置](https://github.com/facebookresearch/pixio/blob/5868b47eba9132ba21faef0c29ea705712768690/evaluation/semseg/configs/ade20k_linear.yaml) |
| 2 · 图像与点云对应 | **DRS-VPT · ECCV 2026**。采用作者权重、数据预处理、配对、扰动和求解设置。首选已具备原始数据的 KITTI 09/10，其次是作者 nuScenes test | 复现发布版几何评测，分别报 RTE、RRE 和召回率。作者 README 有发布版重构后成绩，对照该版本。作者十数据集预训练单列，当前公开快速入口是 KITTI 从发布权重微调。它可以作为 §5 的几何对照，接入 DITR 后测语义是另一个设定 | [ECCV 论文](https://ora.ox.ac.uk/objects/uuid%3Aa3c9e54f-a4ea-4624-95a3-67f14875620d)、[作者发布版](https://github.com/ori-drs/drs-vpt/tree/a13d571c0906635f53d98bd6293c0378b61e9f7c)、[微调说明](https://github.com/ori-drs/drs-vpt/blob/a13d571c0906635f53d98bd6293c0378b61e9f7c/train.md) |

第一批建议先审核 **LitePT-S 与 RangeRet** 的作者权重复评和完整自训。两者在已有数据集上独立跑各自协议。D0 走已经准备好的路线，优先确认正式视觉权重来源。若论文主结果优先强调“无相机部署”，第二批先做 D-DITR 和 JPT-B。若优先回答图像或几何问题，可独立推进 Pixio 或 DRS-VPT。

预算以完整数据遍历和原评测为单位。首批包括 LitePT-S 的 50 轮和 RangeRet 的 64 轮，以及各自的作者权重复评和自训终评。JPT-B 作者附录估计原设置约 11 小时，不能直接换算成本机两卡的实耗；其他新模型按第一个正常训练轮的耗时、显存和数据读取量记录预算，继续使用原轮数。

## 扩展候选及其适用范围

| 候选 | 目前可做的复现及尚缺证据 |
|---|---|
| **VINO · 2026 预印本** | nuScenes / SemanticKITTI 有官方微调配置与室外 stage 2 编码器。发布配置为全局批量 16、`epoch=3`、`eval_epoch=1`。需沿作者运行器区分数据遍历和验证频率，并确认表中模型对应的发布版本。论文表 6 的 83.2 / 75.2 是大规模预训练之后的下游微调成绩，单设预训练组。三轮按作者配置属于下游完整预算。保留原法线/投影特征读取及预处理，不用零字段填充旧 PTv3 数据。 [论文表 6](https://arxiv.org/html/2611.07176v1)、[作者资源](https://github.com/AdrianKruse/VINO/tree/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2) |
| **GeoID · CVPR 2026** | 作为 nuScenes-C、SemanticKITTI-C 的测试时适应参照，作者公开干净数据源训练及测试时更新的配置和入口。只有研究测试时可更新部署才加入；保持原腐蚀与严重度，并区分测试时更新和固定权重。SemanticSTF 自然天气另列。 [作者配置与入口](https://github.com/hskim617/GeoID/tree/55b117f8788efe435d1236b9684d1bec9317b05d) |
| **ZIL · 2026 预印本及后续会议版本** | 作者发布了配准推理、预处理、权重和评测协议，README 将完整训练代码标为待发布。可用权重复评位置与姿态误差；等完整训练资产后再规划独立训练。 [论文](https://arxiv.org/abs/2609.22716v2)、[发布状态](https://github.com/ZijunLi7/ZIL#-release-status) |
| **IPFP · CVPR 2026** | 与 §7 最接近，发表结果可引用；本轮未定位能启动官方训练的代码与配置。先用 D-DITR 做可运行对照，IPFP 待补官方资产。 [论文与表 1](https://openaccess.thecvf.com/content/CVPR2026/papers/Han_Image-to-Point_Cloud_Feature_Back-Projection_for_Multimodal_Training_of_3D_Semantic_CVPR_2026_paper.pdf) |
| **MixPT、UniD-Shift、DPA-I2P · 2026 预印本** | MixPT 项目页将代码标为待发布。UniD-Shift 的论文指向公开仓库，但该仓库当前是可视化。DPA-I2P 未核到可运行的作者代码。保留其发表或预印本结果与研究启发，等原代码、配置或权重后再分步复现。 [MixPT 项目页](https://minkyunseo.github.io/MixPT/)、[UniD-Shift 仓库](https://github.com/shuaizhang69/UniD-Shift)、[DPA-I2P 论文](https://arxiv.org/abs/2608.26589) |

## 论文结果与本项目结果怎么对比

- **原协议表**并列作者报告、项目用作者权重得到的数值、项目完整训练得到的数值。每行写数据划分、推理模态、帧数、预训练、TTA 与分片、类别及评测器版本。只公布作者成绩时，项目两列留空。权重复评成功后可复用作外部系统参照。
- **受控实验表**由原项目中的 PTv3、D0 或对应的直接基线与改进组构成。相同划分、权重选取规则、输入条件和评测口径下报告差值。跨论文有不同训练预算、预训练数据或推理模态时，可以展示系统间差距，只对组内受控差异做归因。
- **效率另报**。同一张 H800、相同数据和条件，记录每帧推理时间、峰值显存和 TTA 数。作者报告的不同 GPU 工况分列。摄像头覆盖按各数据集原生条件报告，如 nuScenes 六路和 SemanticKITTI 前视。统一覆盖实验属于项目专项。
- **交给 DeepSeek**。每个批准的候选先登记代码提交、权重版本、原指令、全部实际配置、原作者值与硬件改动。运行作者入口，先准备原协议复评，再准备原预算自训。只做必要的路径与启动适配，按 [§10](EXPERIMENT_PROPOSALS.md#reporting) 留证据。实际发生的结果再汇总到复现总表。
