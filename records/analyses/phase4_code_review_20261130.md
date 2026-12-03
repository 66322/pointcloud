# 第四阶段代码复审与实验设计修订

## 2026-12-03 源码复核与修复

复核以开发基点 `fd2b185`、冻结执行快照 `5154324` 和固定 DITR `f66d1da` 为准。API 核对读取本机固定上游源码。CUDA 稀疏算子、权重、不同相机覆盖下的实际反向和正式评测分别登记。

| 环节 | 核查的位置、行为和边界 | 后续验证 |
|---|---|---|
| 图像来源、层级与上采样 | `training_models.install_treatment` 先选择实际 encoder 再冻结。 `image_branch.install_backbone_image_treatment`、`unimodal.install_layers` 和 `phase4_hooks._wrap_get_image_feat` 将输出接回同次点图赋值，检查通道与 patch 比例。LoRA、全微调及 adapter 的参数资格由方法恢复。AnyUp/FreqFusion/Rein 的接口有独立绑定，受固定资源限制 | 真模型核对 hub/视觉权重来源、层索引、尺寸、插值坐标。每个新增参数应可见于 optimizer 和实际权重更新。弱代理与作者实现使用各自标签 |
| 图像缓存 | `data_pipeline.FrameImageCache` 按帧清空，限制到 eval/no-grad，同 encoder、autocast、图像内容、布局一致。历史图像用子缓存。视觉变换在缓存后的方法包装重新计算。 `raw_cache.attach_raw_cache` 属于增强前解码缓存 | 逐项核对未来新缓存是否跨帧、跨增强或把可训练输出缓存。当前真实多视图/多分片的一致性宜保留同权重缓存开关对照 |
| PTv3 索引和稀疏张量 | `training_models.run_point_backbone` 保留序列化、sparsify、embedding、编码器和解码器。冻结固定上游 `SerializedPooling` 的 `cluster` 返回为 `pooling_inverse`，父对象保存为 `pooling_parent`。固定上游 image Unpooling 在加法后保留旧 `sparse_conv_feat`，后续 CPE 读取可能滞后。A1 在 `autonomous.install_sparse_unpool_sync` 只刷新这一张量 | 原权重 `STAGE1-DIAG-04` 检查密集/稀疏同步和对输出的影响。 `STAGE1-A-SYNC` 独立匹配训练。历史冻结成绩继续描述其原始算子版本 |
| 投影、遮挡和局部搜索 | `sampling.point_validity` 合并有限值、图像掩码和 token 界。 `phase4_sampling.CorrespondenceAssignment` 的深度变体要求对齐光轴深度并限定正深度，B13 另列点采样后缓冲、全点栅格及自适应窗。+4px 属图像偏移，外参误差用 SE(3) 单独测试 | 同点序核对 resize/flip、外参、可见深度和空候选，分别观察单视角、重叠、深度间断。视锥覆盖与真实可见性各用自己的证据 |
| 多相机与实际预测 | `training_models.AssignmentPolicy` 实际注入 Mean、Center、Bilinear 和 Local，再经四级解码进入分割。Gate 初始化乘数为 1，Local Attention 的残差系数初始为 0，早期倾向先更新系数。两者与 strict reload 的 state 绑定。B23 另有独立学习权重和缺失回退 | 看至少两次真实更新后新增参数与 logits，并用同骨干同输入的容量对照。B23 的非有限无效视角回归见下文 |
| 真纯点与缺失 | `training_data`、`phase4_data` 及 `point_backbones` 支持去 RGB 输入，`b9_fresh_lidar` 使用独立随机点主干、`b9_lidar_only` 继承 DITR 点权重。历史 dropout 屏蔽对应，训练仍执行图像提取。零路干预描述原模型适应。C 的点 logits 与视觉有效点残差分开，零路构造跳过图分支 | 分开测 RGB 读入、DINO 调用、课程缺图、固定原生前视和全无图，真实检查纯点权重加载与预测点序。单相机和同一六相机系统随机保留一路分别登记 |
| 蒸馏、异构与时序 | `phase4_multimodal` 用有图教师、点云学生，评测走独立点路径。SK 按 19 类原生映射、P2/Tr 标定，STF 模型复用按共同 9 类映射做压力验证。 `ordered_memory` 在完整 TTA 后更新，历史运动补偿需匹配因果 LiDAR 跟踪 | 同初始化无教师为直接对照，检查教师冻结、监督掩码和数据变换一致。真 GPU/native validation 及运动误伤仍待验证 |

### 现有有效池化失败

两项历史 `valid_pool`、`valid_both` 在冻结 `train.py:252` 首个前向 loss 非有限，四项后继阻塞。旧处理给无效特征填 `finfo(dtype).min`。在组内全部成员等于 CUDA CSR Max 初始值时，argmax 的有效索引缺乏保证，源码证据只表明边界条件。实际首个非有限张量的位置仍缺服务器证据。

`validity.masked_visual_max` 当前使用原 pooling_inverse 作为索引，通过 `scatter_reduce_(amax)` 归约图像特征，再把全无效组写为零。 `validity_pool_forward` 在异常时也恢复跳接父节点的图像特征，点云仍走原 CSR。 `valid_both` 在四级投影后再将无效位置写零，BN 统计中是否保留无效样本属于另一个隔离实验。已有 CPU 测试验证全无效组、有负值、有限反向及父链。相同值梯度分配可能随归约后端变化。

保留已实现的 `STAGE1-DIAG-05` 五臂。用 Control 验证共同入口，同方法对照旧 CSR 和现 `scatter_reduce`。比较首批指纹、首个非有限算子、四级掩码、未缩放梯度、AMP 真实首尝试及 head 权重变化。正式修复臂只在得到该证据后补原受影响训练和评测，旧件继续归档。 [首步方案](../../docs/PROPOSAL_RUNBOOK.md#有效池化首步诊断) · [冻结失败原件](../experiments/phase4_full_20261130_r01/README.md#2026-12-02-补充公开纯点云参照及失败日志)

### 本轮修复：无效视角和候选值

`extensions_b23_b25.MultiViewAggregator.forward` 原来把权重归零后仍与原特征相乘，NaN × 0 为 NaN。学习式 scorer 在屏蔽得分前已经读到 NaN，反向会污染权重。 `phase4_sampling.CorrespondenceAssignment.sample` 原来对无效候选保留从地图取出的值，同样可在加权时传播。当前在 scorer、语义候选及加权归约之前对无效位置写零，Center 权重的无效距离也在指数前屏蔽。有效视角的数值含义保持原协议。

影响范围为使用该赋值和聚合器的 B12/B13/B14/B23 候选及调用同一代码的路线。最新冻结回执没有这些候选的正式完成分数，L1 原 Mean、RECOVERY 的 Bilinear/Center Select/Local Attention 使用独立入口。没有证据表明这次缺陷导致 `valid_pool` / `valid_both` 首步失败。CPU 回归覆盖部分/全部缺失、NaN 哨兵、输出、图像梯度和 scorer 梯度。实际 GPU AMP 下应以首次有效训练通过为准。若后续旧版产物包含同一候选并发现非有限无效视角，再按同协议评估补跑必要性。 [聚合修复](../../pointcloud_lab/extensions_b23_b25.py) · [候选修复](../../pointcloud_lab/phase4_sampling.py) · [回归测试](../../tests/test_batches_7_8_9.py)

后续复核定位了 B12 Dynamic 的独立采样反传边界。新开发版先隔离非有限 token，再对四点邻域判定支持。CPU 已验证冻结版的非有限网格和偏移梯度，以及修复版在全有限输入下的数值和梯度容差。真实 CUDA 配对诊断已准备，等待执行回执。 [B12 因果链与最小验证](phase4_invalid_visual_risk_20261203.md#本地代表性检查)

复审基准为项目 943dc4e 与上游 DITR f66d1da。对照第一轮 584de67 及研究规划 635ae75。上游的上采样、图像赋值、点特征池化、四级注入与训练态返回结构均按固定代码审查。训练态 DefaultSegmentorV2 只暴露 loss。原模拟模型分别调用图像函数与点分类函数，无法验证图像到预测的依赖。复审从模型正常前向验证依赖、有效监督、更新和严格重载。[固定上游](https://github.com/RWTHVision/ditr/tree/f66d1dadb82e97ded7750567a043e4783305b01c)

## 每个研究问题的证据界限

| 问题 | 现有证据可支持的判断 | 本轮保留的主要对照 |
|---|---|---|
| Q1 不可见点的上下文 | 历史几何覆盖说明视觉支持分布不均。不能从可见率推定改善规模。 | 原 PTv3、同帧传播与真实前一 LiDAR 帧分开检验。不可见、远距和稀疏点独立报告。 |
| Q2 图像粒度和伪影 | DINO patch 粗分割机制可直接核对。高范数与项目误分的相关性需要实际逐点证据。 | nearest、双线性、原图分辨率、细化分离。先按图像特征范数和边界分层。 |
| Q3 缺相机 | 历史固定三路退化和 dropout 回升是直接证据。零路融合模型回退与独立训练纯点云分开。 | 同相机掩码和种子比较实际完整/部分/零路。在相同监督和抽样上隔离 MoFe。 |
| Q4 错位与遮挡 | 像素偏移和外参扰动可单独测试。视锥覆盖与几何遮挡、时间错位有不同误差来源。 | 同采样核比较候选，深度缓冲共用有效点隔离。可证伪不同偏移轴向的假设。 |
| Q5 质量与优化 | 合成特征漂移可作为弱监督。模态质量、任务置信和对当前点的真实收益要分别测。 | 静态/动态证据折扣、去视觉增益监督、同共享头联合/梯度投影。 |
| Q6 融合位置 | 历史末端原型同时改变方法和位置，比较会混入容量与匹配约束。 | 同权重层级干预、逐层独立训练、分类分支一致性、另存末端复合对照。 |
| Q7 骨干效率 | 外部主干论文给出候选思路，实际六相机成本依赖分辨率、GPU 内核和注入。 | 固定末端融合与从头点云预算分别换点主干和图像主干。 |
| Q8 时空覆盖与重影 | 历史视锥有几何可行性。前序帧可能包含遮挡、姿态差和运动误差。 | 单帧、真实同场景前一帧点云与图像、年龄衰减和近邻距离门。原连续记忆原型仍需顺序读写与恢复，目标运动补偿需可靠实例轨迹。 |
| Q9 相机重叠与视觉噪声 | 两轮 mean 的历史差值支持继续比较。4.76% 是特定样本的重叠几何比例，不约束整体 mIoU。 | 固定视角策略与学习聚合，先看同一模型的重叠点与受扰样本。 |
| Q10 冲突重构 | 熵或两条分类路径不一致可以给出候选冲突。还要验证高冲突点上重构优于单纯抑制。 | 同容量双向交互与冲突局部重构。真实对照需补同位置抑制及不确定性分解。 |

## 原方法与项目实现

- PathFusion 约束深度融合的中间两条变换路径。本项目先建立独立点云与融合预测，用分类 KL 检验路径约束是否有益。MSCR 原方法包含对加性单模态参考的超越和单模态主导约束。本项目使用稀疏投影语义与三路预测构成任务适配。[PathFusion](https://arxiv.org/abs/2212.06244) · [MSCR](https://arxiv.org/abs/2610.24395)
- SEA-RAFT 的混合 Laplace 服务于光流。本项目将它用于对齐候选的标定光轴深度残差，保留同线索 Softmax、Null 和 Sigmoid 对照。候选错误概率仍需用真实错位统计验证。[SEA-RAFT](https://arxiv.org/abs/2405.14793)
- FreqFusion 包含空间变化滤波与重采样偏移，本轮低通/高通是机制对照。UP-Fuse 依赖范围图、深度补全与二维/三维解码，本轮只使用它的退化前后特征漂移思想。[FreqFusion](https://arxiv.org/abs/2408.12879) · [UP-Fuse](https://upfuse.cs.uni-freiburg.de/)
- MMPareto 同时处理方向与幅值。B16 仅在真实共享分类头实施辅助任务冲突投影。同架构 B10 保留普通反向。SimMLM 包含动态专家和 MoFe 排序，本项目使用点级 CE 的排序约束，与同样路径和监督的配对 CE 保持单变量比较。[MMPareto](https://proceedings.mlr.press/v235/wei24d.html) · [SimMLM](https://github.com/LezJ/SimMLM)
- LitePT 建议用官方独立包，MIT 许可。DINOv3 直接以本地授权权重接入。各自版本由提交和本地资源登记决定。执行前记录实际依赖版本和权重来源。[LitePT 官方代码](https://github.com/prs-eth/LitePT) · [DINOv3 官方代码](https://github.com/facebookresearch/dinov3)

43 个唯一原始方法的逐项审查、输出路径与实现类型见 [方法登记](../../pointcloud_lab/experiment_registry.py)。B1–B25 缺项、剩余对照、外部依赖见 [实验矩阵](../../docs/EXPERIMENT_MATRIX.md#2026-11-30-第四阶段代码复审)。旧回执中的数值继续由原路径支撑。本地仅有模拟与静态接口证据，当前没有真实服务器访问、CUDA 命令结果或新训练成绩。开展正式训练之前用真实 smoke 命令检查相机、深度、独立预测路径及重载。[服务器入口](../../docs/PROPOSAL_RUNBOOK.md#第四阶段统一队列与验证)

## 本地验证记录

最终 Windows CPU Torch 2.8 的 88 项测试全部通过。固定上游 OneCycleLR 将旧 verbose 参数传给 Torch，在此版本已不能调用。项目适配层在新 Torch 使用同参数的原生 OneCycleLR，旧 Torch 仍沿用上游入口。96 项模拟运行覆盖图像输入依赖、缺失输入、指定新增参数更新和严格重载。另有两项历史连续记忆缺必要时序运行条件，四个配置需要外部资源。队列预览在资源齐备且未复用旧节点时为 126 个训练、318 个评测、2 个 CPU 覆盖诊断。队列预览和清理演练未运行真实训练、评测或删除服务器文件。

后续补充了同训练条件的静态漂移对照、固定与 EMA 教师、特征及选择性蒸馏、语义区域干预、历史图像、曝光和深度权重，并在 B24 分开保留原损失、仅 CE、类别重权、困难点与局部语义边界。旧有计划和回执沿用之前的编号，各机制的代码和未实测状态见登记表。
