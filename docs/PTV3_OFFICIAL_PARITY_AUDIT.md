# 官方 PTv3 nuScenes 与项目纯点基线核验

## 2026-12-05 论文复现口径与实际进展（最新补充）

用户明确要求：选定论文不仅复评作者权重，还按原作者代码和完整训练方式复现，除硬件适配外尽量保持训练与评测协议。项目内部 Batch6、两轮、seed20261101 与官方复现分账。

PTv3 实际独立复现已经采用固定原生 Pointcept 代码（v1.5.1 基础 72a7993，服务器兼容提交 f3dc35d）、官方随机初始化、50轮、seed28024989、单 H800 全局 Batch12，作者公开四卡每卡3、全局12。保留官方训练配置及十组 TTA 精测。单卡每卡12与四卡每卡3即使全局一致，非同步 BN、Mix3D 局部组批、DDP采样及随机流仍可能不同；因此登记为**官方协议的单卡硬件适配复现**，不是逐细节等价的四卡复现。发布配置历史执行 Git SHA 未完全公开，不能声称完全重建作者环境。

PTv3 自训 50 轮、117155 次有效更新后，最佳权重的 nuScenes val **十组 TTA 终评为 80.62%**；作者权重同协议十组 TTA 复评为 **80.31%**；**78.17% 是自训训练期普通验证最佳值**，来自用户日志，非十 TTA 终评。80.62 与 80.31 是各自权重的同评测协议结果，78.17 不应与十 TTA 数值直接作同协议差距。[自训正式回执](../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/PTV3-OFFICIAL-NUSCENES__scratch.json) · [完整历史审计](archive/r03/impl-9c08646/PTV3_OFFICIAL_PARITY_AUDIT.md) · [复现记录](../reproduction/ptv3/README.md)。

进一步明确：作者最终公开成绩对应十组 TTA，必须用自训最佳权重进行同协议精测；作者训练期验证/选模与最终精测是不同阶段，并非每轮必须十组 TTA。必要时另对同一最佳 checkpoint 做项目普通评测，若已有训练期验证严格满足该普通协议可复用，否则单独补评。普通验证78.17%不能替代十 TTA 成绩。双评不是重新训练，也不是默认所有候选重复评测。新增完整论文复现（包括 DITR、LitePT、VINO 等候选）先与用户讨论获批准，不自动派发。

既有 b9_fresh_lidar 的 Batch6、2轮、单TTA 62.99% 属项目独立纯点筛选，非官方完整复现。下方原审计的四卡严格等价要求保留为差异分析，不要求实际改用四张卡；未来以用户授权 GPU0/1 的硬件适配方案为准。不改现有训练或重跑已完成任务。

审计基准为项目 GitHub `main` 的 `c0bd4b35f120f1610190c6a9f4eda1e04feb2831`。本轮在本地读取源码、配置和已归档回执，检查 CPU 回归与队列展开。新的真实帧 CUDA、断点续跑和科研精度仍待验证。

> 下文为早期 `b9_fresh_lidar` 两轮及当时拟议 50 轮的历史协议对照，不是当前训练待办；自训 50 轮与十组 TTA 结果以上方更新及完整历史审计为准。

## 结论（历史对照）

`b9_fresh_lidar` 可以复用为**项目内从零训练的独立纯点 PTv3 基线**。它保留 PTv3 的点云编码器、解码器与语义头，从随机权重开始，训练和网络推理均不读取 RGB 像素、不加载 DITR 权重、不接入图像教师。标准分层评测为定义固定几何分组会读取图像头部尺寸。它与官方发布配置的网络规格一致，实际点算子来自固定 DITR 分支，训练更新数和评测协议也有实质差异。当前成绩只能以“项目纯点 PTv3，单 H800，Batch 6，项目协议”署名。

两轮路径已经接通，无需补模型代码。50 轮需要选择现有完整配对，或改用独立的单臂计划文件。后一种只需要配置级调整。如果登记为十视图 TTA，必须在独立评测中显式配置并核实十组变换。当前正常继承的 DITR 配置只有一个恒等几何增强。复用项目现有 nuScenes 数据是首选，先核验 split、token、原点顺序及标签，发现不兼容再单独重建索引。没有证据支持现在重跑全量预处理。

## 取证版本

- **公开分数的配置依据**为 Pointcept 发布的 `nuscenes-semseg-pt-v3m1-0-base/config.py`，归档 `5e25cfaf759289b03db1f90f143b3dc5172929d3`，本地下载 SHA-256 为 `e76714dbd93b7eed2e436df0cc2041072d17b1225ef0fd9897283d47edb68804`。作者表列 nuScenes 验证 mIoU **80.3%**、4 GPU、无额外数据。 [作者发布结果](https://huggingface.co/Pointcept/PointTransformerV3) · [归档训练配置](https://huggingface.co/Pointcept/PointTransformerV3/blob/5e25cfaf759289b03db1f90f143b3dc5172929d3/nuscenes-semseg-pt-v3m1-0-base/config.py)
- **官方源码对照**采用 Pointcept `v1.5.1` 的 `72a799353c568c29a3365c02a15129ebe7fe637a`。用其模型、数据、DDP 配置解析和评测器解释归档参数，也核对了当前官方 main 的同名配置。归档配置未给出其训练时 Git SHA，历史 tag 对照不等于重建了 80.3% 的完整运行环境。 [固定配置](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/configs/nuscenes/semseg-pt-v3m1-0-base.py) · [当前官方入口](https://github.com/Pointcept/Pointcept/blob/main/configs/nuscenes/semseg-pt-v3m1-0-base.py) · [PTv3 作者仓库](https://github.com/Pointcept/PointTransformerV3)
- **项目源码与配置**使用 DITR `f66d1dadb82e97ded7750567a043e4783305b01c` 和 DINOv2-L 的发布配置。读取的 DITR 配置归档为 `0a84ac16213afb3ad7a922240e75c0aade84c446`，SHA-256 `2f642d2fd5bedea3e5123f70d3b87a2ae4fa996e06527c1a2fbf4a42c0bd19fe`。三组已有 clean 回执与该配置一致，`test_aug_count=1`。新的纯点任务仍要记录实际文件校验值和生效值。 [固定 DITR 源码](https://github.com/RWTHVision/ditr/tree/f66d1dadb82e97ded7750567a043e4783305b01c) · [DITR 作者资产](https://huggingface.co/rwthvision/ditr/tree/0a84ac16213afb3ad7a922240e75c0aade84c446/nuscenes/semseg-ptv3_dino-L)

## 逐项差异

“完全一致”用于已核对的字段或函数，“有合理差异”用于可明示并保留的项目口径。“可能影响精度”需作为协议差异解释。“必须修复”指当前路径会阻碍相应运行或导致报告口径错误，适用范围见表。细分证据见 [CSV](../records/analyses/ptv3_official_parity.csv)。

| 项目 | Pointcept 发布配置 | 项目有效行为 | 判定 |
|---|---|---|---|
| 网络配置 | Embedding 4 输入，5 级编码、4 级解码，步幅 `2×4`。编码深度 `2/2/2/6/2`、通道 `32/64/128/256/512`、头 `2/4/8/16/32`。解码按配置次序深度 `2/2/2/2`、通道 `64/64/128/256`、头 `4/4/8/16`。各级 Patch 1024，线性头 `64→16` | 归档 DITR 配置的这些字段相同，也保留 PreNorm、MLP ratio 4、DropPath 0.3，以及关闭 RPE 的设置 | 完全一致 |
| 序列化与实现 | `z / z-trans / hilbert / hilbert-trans`，`shuffle_orders=True` | 同参数，`Point.serialization`、Embedding 和 `SerializedAttention` 的所核对函数 AST 一致。image 类的池化只在存在 `image_feat` 时额外处理图像，纯点替换的 Unpooling 保留 `proj_skip + proj(coarse)[inverse]` | 完全一致（列出的参数和点数据路径） |
| 点 Block | 对照 tag 的 `Block.forward` 末尾调用 `replace_feature` | DITR 显式接回 `replace_feature` 的返回值。多了可选 LayerScale 包装，当前 `init_values=None`，为 Identity。保持固定实现并记录差别，实际影响取决于 spconv 行为，未在 CUDA 上做逐层差分 | 可能影响精度 |
| 输入与原点 | 单个 LiDAR keyframe，变换前从 Nx5 读取 XYZ、强度除 255，忽略 ring，原始点数随帧变化 | 固定 DITR 数据类同样读取同字段。训练体素采样抽点，评测通过逆索引回到原点。运行时需核验逐帧原始点数与标签顺序，帧总数本身不足以确认 | 完全一致（读取及字段） |
| Sweep、划分与类别 | legacy `10sweeps` info 中保存历史 sweep，所核对的 `get_data` 只读取 keyframe。v1.0-trainval 的 train/val，16 类，忽略 `-1` | 同类 info 和读法，没有拼 10 帧。两个上游 `get_learning_map` AST 相同，项目固定 16×16 混淆矩阵使用同映射。冻结回执支持 train 28,130 / val 6,019 的规模，项目待运行资产的 token 与原点仍需核验 | 完全一致（数据契约），待核输入身份 |
| 点增强 | Z 旋转 `[-π,π]` 概率 .5，缩放 `[.9,1.1]`，翻转 .5，Jitter σ=.005、clip=.02 | 删除图像变换后点变换参数对齐。项目按 seed、epoch、row 派生各样本增强随机数，使用配对采样/CUDA 随机状态。两种协议不要求逐样本增强抽样相同 | 有合理差异（随机流） |
| Mix3D | 概率 .8，按 DDP 每 rank 的 3 帧批次重写 offset | 同概率。单卡每批 6 帧，混合组成不同，`PairedCollator` 用独立可复现随机流 | 可能影响精度 |
| GridSample | FNV，训练 0.05 m，评测先 0.025 m 保留 inverse，再按 0.05 m 构造分片 | 体素尺寸、模式与点字段同源。先核验输入点序及每帧分片/逆映射，再宣称真实验证协议匹配 | 完全一致（配置） |
| Loss 与 Optimizer | CE + Lovász 各权重 1、ignore=-1。AdamW 峰值 LR .002、Block .0002、WD .005 | 配置匹配。项目额外用 `img_enc` 前缀归类低 LR，纯点状态中图像编码器无参数 | 完全一致（纯点参数组） |
| Scheduler | OneCycleLR，`pct_start=.04`、cosine、`div_factor=10`、`final_div_factor=100`。成功更新才步进 | 相同规则，按本次 `len(loader) × epochs` 建立总步数。由于 batch 与总尝试数不同，LR 随数据进度的有效轨迹不等价 | 可能影响精度 |
| Batch | 全局 12，四卡 DDP 单卡 3，`sync_bn=False`，无累积 | 每任务单卡且全局 6，默认无累积。两项任务双卡并行时各自仍为 6 | 可能影响精度 |
| Epoch 与更新 | 50 轮。在 28,130 帧、DDP 4 卡且 DataLoader drop-last 的条件下，名义 2,344 次/轮，117,200 次尝试。公开分数未提供成功计数 | 同帧数时 4,688 次/轮，2 轮 9,376 次、50 轮 234,400 次尝试，训练回执另计成功与 AMP 跳过。两种协议名义都是每轮 28,128 个帧输入 | 可能影响精度 |
| 初始化、AMP、Flash | 无初始权重，seed 28024989，AMP 和 FlashAttention 启用 | 无点权重、无蒸馏，seed 20261101，AMP/Flash 开关对齐。构建临时 DINO 壳与训练随机流会改变初始化抽样。需记录 Torch/CUDA/spconv/FlashAttention 版本与实际核实现 | 可能影响精度 |
| 原点逆映射和指标 | `SemSegTester` 在分片 index 位累加 softmax，回到原始点集。按 16 类累计交并集后计算 mIoU | `original_point_scores` 累计分片、按 inverse 回原点。`stream_tta_metrics` / `stream_nuscenes` 按 16 类累加混淆矩阵，排除 ignore。全量对照要报 fixed16 mIoU、各类支持及混淆矩阵 | 完全一致（指标定义），真实点对齐待核 |
| TTA | 五尺度 .9/.95/1/1.05/1.1 各用原版及确定性翻转，共 10 组 | 2 轮强制单增强 `[[]]`。50 轮的开关只是继承配置，当前归档 DITR 只设 1 组零角旋转。两者都保留完整分片 | **必须修复**（若登记十组 TTA），使用独立评测覆盖并核对 `test_aug_count=10` |
| 验证选权重 | `eval_epoch=50`，`PreciseEvaluator(test_last=False)` 选择 `model_best` 做精测 | 项目训练不做内部逐轮选优，严格读末轮 `model_last.pth`。需保留选模差别，匹配官方需独立受控复现 | 可能影响精度 |
| 50 轮单臂入口 | 独立 PTv3 配置 | `STAGE2-PT-01-FULL` 要完整 PTv3/LitePT 配对。只指定 `b9_fresh_lidar` 的离线展开已拒绝 | **必须修复**（若单独充分训练），仅用隔离计划拆出单臂 |

[官方模型](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py) · [DITR 模型目录](https://github.com/RWTHVision/ditr/tree/f66d1dadb82e97ded7750567a043e4783305b01c/pointcept/models/point_transformer_v3) · [官方 legacy 数据类](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/datasets/nuscenes.py) · [官方 DDP Batch 定义](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/engines/defaults.py#L134) · [训练循环](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/engines/train.py) · [精测钩子](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/engines/hooks/evaluator.py)

## 从训练到评测的实际入口

1. [两轮训练协议](../configs/training/phase5_autonomous_training.json) 定义 seed 20261101、Batch 6、Workers 16、Prefetch 2、峰值 LR .002 与 Block 比率 .1。训练与评测依赖由 [Phase 5 suite](../configs/training/phase5_heterogeneous_suite.json) 的 `STAGE2-PT-01`、`STAGE2-PT-01-FULL` 及 [het_training_jobs](../pointcloud_lab/phase4_campaign.py#L330) 建立。命令经 `pointcloud_lab.campaign` 下发到 `pointcloud_lab.train`、`pointcloud_lab.evaluate`。
2. [train.main](../pointcloud_lab/train.py#L158) 计算 `read_rgb=False`，绕过解码缓存。`FRESH_POINT_METHODS` 跳过 DITR 初始 state dict。构造期间的 `checkpoint_only_dino_init` 抑制 DINO 权重拉取。`b9_lidar_only` 是继承权重对照，蒸馏变体有教师，均有独立初始化身份。固定 DITR 配置与导入环境仍是本基线的执行依赖。
3. [configure_phase4_data](../pointcloud_lab/phase4_data.py#L26) 关闭 `with_images` 并移除相关变换和收集字段。[install_multimodal](../pointcloud_lab/phase4_multimodal.py#L192) 将实际 DINO 模块与各级视觉投影换成 Identity，解码使用 [point_only_unpool](../pointcloud_lab/proposal_model.py#L306)。[run_point_backbone](../pointcloud_lab/training_models.py#L90) 以 `coord/grid_coord/feat/offset` 执行原有点云 Embedding、Encoder、Decoder，保留原语义头与联合分割损失。
4. [train checkpoint](../pointcloud_lab/train.py#L267) 更新同一任务的 `model/model_resume.pth`，恢复时严格加载模型以及 optimizer、scheduler、scaler、epoch/batch、计数及 RNG。完成会单独写 `model/model_last.pth` 供评测。Suite 对纯点训练启用 split checkpoint、权重保护和 optimizer 保留。[evaluate.main](../pointcloud_lab/evaluate.py#L340) 用同方法重建再严格读终态权重。真实 CUDA 上的同断点续跑和首评另行验证。
5. Suite 的 `point_only` 同时报告固定可见性分层。[nuscenes_frame](../pointcloud_lab/het_coverage.py#L123) 读取图像头部尺寸构建参考几何，不解码 RGB 像素，也不将图像交给模型。完全无图像文件的总体指标可走 `pointcloud_lab.evaluate --metrics-only --trained-run …`，省略 `--het-condition`，由 [stream_tta_metrics](../pointcloud_lab/calibration.py#L140) 在原点计算。落盘时分别登记总体口径与固定几何分层口径。

## 数据资格与官方 80.3% 的使用范围

- 运行前对已存在的 legacy info 和原始数据核验 v1.0-trainval、train/val 唯一 token，期望规模 28,130/6,019，记录 token 集合及顺序哈希。按每帧核对 LiDAR 二进制大小为 5×float32 的整数倍且点数等于标签字节数。抽查跨场景原点文件和标签映射，确认训练正标签与评测 inverse 一致。不同实现的 loader 内部顺序允许有差异，复用预测时逐帧点序必须一致。已经符合时复用原文件。若 info 缺失、split 或字段不符，才在独立目录按 legacy 脚本补导出。原始数据与 Phase 4 路径维持现状。 [官方旧版导出脚本](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/pointcept/datasets/preprocessing/nuscenes/preprocess_nuscenes_info.py)
- 可以将 80.3% 与项目成绩列在同一外部参照表，明确同数据集、纯点 XYZI、16 类 mIoU、同 PTv3 架构规格。50 轮数相同也可列明。Batch、更新预算、随机性、稀疏特征实现、TTA 和 checkpoint 取法不同。两轮是可靠性初筛，50 轮是项目充分预算，不能用任何一者与 80.3% 的差值归因 PTv3 实现、融合或项目优化。
- 若后续要声明官方协议复现，另立受控条目，固定作者源码和执行环境，核对数据、4-rank 的每 rank Batch 3、实际更新预算、seed、十组 TTA、选模及原点指标。现有两项单卡并行的资源方案不能提供这一训练条件。可以单独验证作者发布权重和十组 TTA 的分值再现，证据类型是官方权重复评。 [发布目录](https://huggingface.co/Pointcept/PointTransformerV3/tree/5e25cfaf759289b03db1f90f143b3dc5172929d3/nuscenes-semseg-pt-v3m1-0-base)

执行顺序、分批放行与可复核的计划展开见 [下一阶段执行计划](archive/NEXT_PHASE_EXECUTION_PLAN.md)。
