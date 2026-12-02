# 自主基线可执行性和资源核查

## 2026-12-03 候选成熟度

每列独立登记。配套仓库实现、CPU 替身、实际 GPU 路径和项目正式评测各有证据要求。公开作者结果沿用原协议。以下状态按最新仓库原件与开发检查填写。

| 候选 | 有调研 | 有设计 | 已实现 | 本地验证 | 真实 GPU | 项目正式训评 |
|---|---|---|---|---|---|---|
| DITR / Gate / Center / Bilinear / Local / Mean / dropout | 有 | 有 | 原生分支 | 有 | 相应历史任务实测 | 见现有结果，Gate/Center 十轮 clean 待回执 |
| 原生独立 PTv3、LitePT-S | 有 | PT-01 / FULL | 从零两个点路。LitePT 需作者源 | PTv3 与 LitePT 替身，真源码接口另审 | 待 | 待 |
| 继承 DITR 的纯点、图像辅助蒸馏 | 有 | PT/DIST/HET | DITR 点权重继承，教师和 Linear/MLP 已接入 | 有，模拟梯度、无图和重载 | 每路待 | 待 |
| 视觉恢复、多层、适配器换视觉编码器 | 有 | IMG-01/02/03，B1–B5 | 双线性、部分层级、S/14 对照、Rein/FreqFusion/DINOv3 入口。ViT-Up 等另见设计 | 本地适配与替身，作者权重/CUDA 待逐项 | 仅历史 DINOv2 核心路径 | 仅既有 DINOv2 相关历史对照 |
| 点云特征、采样、边界、传播 | 有 | PT-POOL、B6/B8/B24/B30/B31 | 多个独立对照。纯点去图优化和官方骨干探针见各自入口 | 有，个别作者环境缺 | 候选待 | 实例尺度为固定权重分层，无训练候选结论 |
| 早、中、晚融合与 A0/A1 | 有 | FUS/B9/A-SYNC | 注入位置、末端/中间位置、A1 同步已接。完整多因素 A 蓝图留作设计 | 结构、点索引和梯度可测 | A0 有，A1 及其余候选待 | A0 有，配对变体待 |
| B 独立模态专家、C 可选 logits、C-Fast | 有 | FUS-01/ARCH-CORE/MVP | 专家末端交互、C0/C 残差、LitePT-S 绑定 | 模拟梯度与缺失退化。LitePT 作者算子待 | 待 | 待 |
| 传感器异构和原生覆盖 | 有 | HET、STAGE5、SK 专项 | nuScenes 固定/随机缺图、SK 原生 19 类、STF 压力验证入口。Waymo/室内按各自数据合同 | SK 单帧与 STF 250 帧几何有真数据记录 | nuScenes 历史相机条件有，其余待 | nuScenes 有，SK/STF 同协议待 |
| CoRiM、IAL 全物理点体素、跨库完整大模型 | 有 | 有候选和直接对照方向 | 当前部分机制代理，不具完整作者等价版本 | 相应代理按各自记录 | 待 | 待 |

### 数据、源码及授权的实际边界

| 资源 | 已有证据 | 仍缺或需核对 |
|---|---|---|
| nuScenes-lidarseg | 冻结原件证实服务器 DITR 训练 28,130 帧和完整 6,019 帧验证，16 类。固定 DITR 源码 `f66d1da` 本机已检查 | 新独立检出复用原同版 train/val info、`raw/samples`、`raw/lidarseg`、相机标定、兼容权重和 HF 缓存。工作树未登记本机 nuScenes 训练资产。需新增原始数据时按官方账号条款和既有预处理，同步记录版本。 [仓库数据流](../../BASELINE_AND_DATAFLOW.md) |
| SemanticKITTI | 本机序列 08 smoke 有 velodyne、labels、calib 及 image_2，已有真实单帧原生投影记录 | 全 train/val 与颜色帧需按官方序列清单核对。使用 `semantic_kitti_benchmark inventory` 查 stems、尺寸、标签和标定。项目 19 类原生头，固定前视及纯点分别核验 |
| SemanticSTF | 已有 250 帧真实 CPU 几何回执，本机验证名单、左相机标定及首帧 scan/label/image 路径可读 | 新服务器检出检查实际 root、所有天气与逐点推理，不据本机证明服务器存在。原生标签 19 类与 nuScenes 权重压力验证的共同 9 类分别保留 |
| 作者模型与依赖 | 下方表为固定源码、权重和环境清单，冻结缺项 30 个字段，另有 8 个设计无明确字段 | LitePT-S 从零臂用源码、依赖和适配。DINOv3 与门控 Sonata 分别核验权限。Pointcept 探针独立 ABI。AnyUp 用已登记发布权重。Rein/FreqFusion 检查具体方法和梯度。先用只读脚本核对文件，再按需要运行局部准备 |

资源命令 `python -m scripts.audit_frozen_resources --progress <progress.json> --paths <paths.local.json>` 同时检查冻结依赖和当前配置的数据入口，仅读取路径、固定提交、最小目录/名单与校准记录。无 `--paths` 时只显示当次冻结缺口和未配置字段。资源准备沿用现有 S/14 脚本、点预训练探针准备、SemanticKITTI inventory 和项目手册。 [入口](../../PROPOSAL_RUNBOOK.md) · [只读检查](../../../scripts/audit_frozen_resources.py)

固定 DITR 的配置导出调用 `FormatCode(..., verify=True)`。本机 YAPF 0.40.2 在该调用处失败。按固定上游约束 `yapf<0.40.2` 使用锁文件的 0.40.1，配置、优化器、调度及首次更新的 CPU 合约通过。该项依赖检查与 H800/CUDA 扩展验证分别记录。 [固定上游依赖](https://github.com/RWTHVision/ditr/blob/f66d1dadb82e97ded7750567a043e4783305b01c/pyproject.toml)

依据为 `51ed4c0` 中 2026-12-02 21:00:54 北京时间的 Phase 4 回执和本地源码。104 完成、2 运行、583 等待、2 失败、4 阻塞是该次观察。两项运行均为 Gate 和 Center Select 的十轮 clean 评测。十轮训练已结束，clean 精度待单项正式回执。当前研究批次优先跑纯点和有效池化首步，服务器性能专项暂缓。 [原始回执](../../../records/server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/progress.json)

## 方法、初始化和可执行程度

| 路线 | 代码与初始化 | 本地验证 | 服务器和科研状态 |
| --- | --- | --- | --- |
| `b9_fresh_lidar` 纯 PTv3 | 复用固定 DITR 的 PTv3 点算子和语义头构建接口，跳过完整 DITR 权重加载。学生以随机点参数和随机头开始。训练去掉图像读入/变换，模型移除 DINO 参数和四级视觉投影，四级 decoder 改为点跳接。入口现在只传坐标、网格、点特征、偏移给点主干。构建期仍借用 DITR 外壳及仅架构的 DINO 初始化 | 模拟前后向、点字段过滤和 C0/C 同权重关图一致性。读入对照可独立检查 | 同协议训练和正式精度待测。正常依赖（nuScenes、固定 DITR 和经验证 CUDA 扩展）齐备可送一帧 |
| `autonomy_lite_only` 纯 LitePT-S | 固定作者模块 `litept.model.LitePT`，核对 Git 和实际模块位置。固定作者 S 源码默认四通道、末级 72 通道，统一 DITR 数据入口为 XYZ+强度。项目以随机 LitePT-S 和 16 类点头开始。修复 `Identity` 被父模型置为训练态而误触 DINO 审计 | 官方固定源码接口已读，CPU 用替身验点字段、头、反向和严格语义。替身覆盖 train 后的冻结标志 | 该次冻结回执缺 LitePT 源码和 pin，真实 spconv/FlashAttention/PointROPE/AMP 待验证 |
| `b9_lidar_only` | 先完整严格加载 DITR，再移除视觉分支并独立微调纯点学生。保留为继承初始化对照 | 已检查加载次序和点路径 | 只在匹配初始化与预算的项目结果间配对 |
| `STAGE2-DIST-01` | `het_lidar_distill` 以同一 DITR 初始化学生，冻结固定六路模型教师的点/图参数，限定训练条件和有效投影标签，推理仅学生点路径。Linear/MLP 臂使用冻结视觉特征目标，并进一步隔离头类型。直接对照为同预算 `b9_lidar_only` 或已登记 Linear | 模拟覆盖无图推理、教师冻结、蒸馏条件及严格重载。教师加入图像变换，应在真实核对中检查点增广与样本顺序后再归因 | CUDA、实际教师标签覆盖及正式精度待验。需要真实图像、投影、标定和 DITR 权重 |
| A0 / A1 / A fresh | A0 原 DITR。A1 仅改 Unpooling 稀疏张量同步，分别有同权重诊断与匹配微调。A fresh 为冻结 DINOv2-L 配随机 PTv3 的跨架构对照 | 真固定源码边界可用 CPU 替身测试，测试环境记录是否载入固定源码 | 具备基础资源时可按原入口验证。多项组合增强仍属设计蓝图 |
| B | 末端几何与投影视觉各有专家特征头及预测，比较共享、单向、双向和交互梯度隔离。当前视觉专家为投影特征与独立头，独立优化或大规模图像专训为后续设计 | 端到端模拟和梯度隔离测试 | 基础资源齐备后可送 `STAGE2-FUS-01`，依次使用共享→单向→双向；与 A fresh 的差值只描述完整架构版本 |
| C | 独立点头始终输出基础 logits，只有有效视觉点增加残差。可选同源 C0 转移或冻结，单独记初始化和保护因素 | CPU 模拟同权重点 logits 等价、无图时 DINO 零调用、视觉头梯度、状态严格重载 | 随机 C 可在基础资源齐备后验证。C0 转移需已完成且保留权重的 `b9_fresh_lidar` |
| C-Fast | 保留 C 的末端残差规则，单独替换为官方 LitePT-S。先与 `autonomy_c` 匹配，再参考同主干纯 LitePT-S。轻量室外替代、额外缓存和融合组合仍为候选 | CPU LitePT 替身与同权重缺失退化路径测试 | 依赖与纯 LitePT-S 相同，当前没有真实精度或效率结果 |

纯点两臂沿用项目 DITR 的构建外壳和 Phase 5 共用资源预检。目前仍需登记上游配置、兼容 checkpoint 文件和 HF 缓存目录。从零臂的权重加载在方法分支跳过，DINO 构建只取架构，实际训练与推理依赖点路径及各自生成的权重。

官方预训练点骨干探针为 Sonata、Concerto、Utonia 冻结 encoder + 匹配随机 encoder，项目训练的是探针。`EXP-EFF-5` 及原 B8 的 50 轮属于融合任务。`STAGE2-PT-01-FULL` 只登记两臂从零纯点，缺一臂资源时整组不派发。作者公开 PTv3/LitePT-S 分数和官方权重只能说明各自协议。当前未接入公开权重直接严格加载为项目纯点 checkpoint 的映射，因此不会用作者权重顶替从零臂。 [官方 LitePT-S 实现](https://github.com/prs-eth/LitePT/tree/436d04801c8151faebe66a1b2d368a9711e7e6aa) · [Pointcept 配置与模型库](https://github.com/Pointcept/Pointcept)

本地全量测试在 Windows / Torch 2.5.1+CPU 执行，247 项中 241 通过、6 跳过。已用固定 DITR 源文件跑视觉边界替身回归。静态预览确认两轮和 50 轮各 2 训练、2 评测，原首步诊断仍为 5 项。 [执行手册](../../PROPOSAL_RUNBOOK.md#纯点云两轮与充分训练)

## 排队门槛、失败判别和公平性

1. 先核实同一 nuScenes train/val、16 类、XYZ+强度、样本顺序、点增广、seed 20261101、Batch 6 和训练预算。纯点数据路径不读 RGB。原点分层评测单列读取相机图像尺寸和标定的开销，测部署耗时应走同一无视觉评测协议。混合教师使用图像输入和增强，预热时另核对共享点增广及学到的有效更新。
2. 资源齐全时每个新 CUDA 路径一帧检查，验证有限 Loss、head/点梯度、成功 AMP 更新、严格保存/重载及原点顺序。两轮短训沿用 `STAGE2-PT-01 --method autonomy_lite_only`，点云 6019 帧单几何增强的全部体素分片评价作为初筛。若 LitePT 缺资源，可先独立跑 PTv3 短训，但暂缓两主干差值。两轮通过以后，核对 CUDA、同协议直接对照、有效更新与权重留存，再批准 50 轮候选。充分训练采用全量原点 TTA，记录 schedule、实际更新和收敛。两轮和 50 轮从零分开运行及报告。
3. `STAGE1-DIAG-05` 重用五个节点。从相同原 DITR 权重、相同两轮 schedule、16 workers/prefetch 2、Batch 6 和种子出发，实际只尝试首批。比较各臂输入指纹和第一异常边界。原始 control 验证公共路径。两种方法各比较当前 masked visual Max 与历史有限下界 CSR。成功需首次真实前向有限、反向未缩放梯度有限且进入点云与语义头且梯度非零、首步未 AMP 跳过并实际改变 head 权重。
4. `valid_pool` 记录四级 masked pool 的有效/无效组和无效位置零输出。`valid_both` 另记录四级 decoder 投影后逐点掩码。无观测组必须被实际覆盖。投影 BN 仍以整层样本计算统计，其隔离程度是不同实验条件。CPU CSR 替身检验正负值、无效组和父链恢复。H800 的原 CSR 崩溃、AMP 与训练曲线仍待新队列回执，冻结的两失败四阻塞继续留档。 [首步方案](../../PROPOSAL_RUNBOOK.md#有效池化首步诊断)

## 官方资源准备清单

以下是冻结 `frozen_selection.pending` 的物料清单，反映快照时可见性。文件存在、通过文件或 commit 检查、CUDA/数据适配通过、科研结果成立需分开记。下载命令沿用现有资源手册，只在获准时逐项执行。源码、准备缓存、数据和项目产物各自留盘。下载时预算包括暂存文件和解包占用。

| 资源与配置字段 | 固定身份、下载或授权 | 环境与存储预算 |
| --- | --- | --- |
| LitePT-S `litept_repo/commit` | 作者 `prs-eth/LitePT@436d04801c8151faebe66a1b2d368a9711e7e6aa`。从零训练只需源码。若以后单列作者参照，作者模型库路径是 `nuscenes-semseg-litept-small-v1m1/model/model_best.pth`，152,723,619 bytes。保留同目录配置及实际模型库 revision。 [源码](https://github.com/prs-eth/LitePT/tree/436d04801c8151faebe66a1b2d368a9711e7e6aa) · [作者分割权重](https://huggingface.co/prs-eth/LitePT/blob/main/nuscenes-semseg-litept-small-v1m1/model/model_best.pth) | 复验 Torch/CUDA ABI、spconv、FlashAttention、torch-scatter 与 PointROPE 路径。同一项目纯点配对先估留约 2 GiB 供滚动断点、临时原子写和最终权重。估算不含现有数据和依赖 |
| DINOv3 `dinov3_repo/commit/vitl16_weight` | `facebookresearch/dinov3@6876159a11b4df116f30f667f8c9888617df0751`，预期 `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`。用官方申请、获批 URL 和原文件名，独立登记 SHA。 [许可及获取](https://github.com/facebookresearch/dinov3#pretrained-backbones) | 官方同模型 HF safetensors 约 1.21 GB，仅作预算参考。项目需作者 Hub .pth。当前 Torch 2.5.1+cu124 先查本地 Hub 路径，必要时在独立环境匹配 Torch/CUDA，权重与暂存合计先留约 2.5 GB。 [容量参考](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/tree/main) |
| Pointcept 预训练 `pointcept_ptv3_repo/commit` 与三个 `*_weight` | `Pointcept/PointTransformerV3@4e277e6802eb3a6299fd71f707394d918b96f5fc`。`sonata_small.pth` 154,699,705 bytes，`concerto_base_origin.pth` 433,990,557，`utonia_tiny.pth` 37,390,848。对应模型库 revision 为 Sonata `df99897472c09f91ba9288da0a034aacffc0b010`、Concerto `efc130718a564eba0ce4899318f3c20b19d9c752`、Utonia `9457f025e36c7001ee962a542f0d27a5b600e1e7`。复用既有 `prepare_point_probe` 逐一核对 revision、许可、SHA 和字节。Sonata 门控，Concerto/Utonia 按各模型研究使用条款。 [作者固定资产定义](https://github.com/Pointcept/PointTransformerV3/blob/4e277e6802eb3a6299fd71f707394d918b96f5fc/src/point_transformer_v3/presets.py) | 裸权重合约 626 MB，缓存与临时副本单列。此统一接口要求 Python 3.10+、Torch 2.10+及匹配 Triton/CUDA 与 DITR 扩展。独立环境核验 |
| AnyUp `anyup_repo/commit/paper_weight` | `wimmerth/anyup@351807a9c4287368732cc247f26c7c81c9139af4`，作者 v1 `anyup_paper.pth` 3.38 MB，既有脚本已登记 SHA。 [v1 发布资产](https://github.com/wimmerth/anyup/releases/expanded_assets/checkpoint) | 项目走论文版非 NATTEN 路径，先验 Python≥3.10、真实输入及资源。训练大特征图开销另计 |
| FreqFusion `freqfusion_repo/commit` | `Linwei-Chen/FreqFusion@3fb0c70637a3c194fb74294d3ce4681958b26241`，本项目训练融合模块，无单独预训练文件。 [固定源码](https://github.com/Linwei-Chen/FreqFusion/tree/3fb0c70637a3c194fb74294d3ce4681958b26241) | 检查 `mmcv.ops.carafe` 的 CUDA/ABI、H800 架构和实际梯度。另留编译缓存空间，大小待目标环境测量 |
| Rein `rein_repo/commit` | `w1oves/Rein@38b688ea7236b0aa58d1186dcaf37a240816bd81` 的 simple_reins，项目从 DITR 初始化并训练适配器。 [固定源码](https://github.com/w1oves/Rein/tree/38b688ea7236b0aa58d1186dcaf37a240816bd81/simple_reins) | 无额外作者权重文件。核对实际 torch/timm 接口、适配器键和真实梯度 |
| SemanticSTF `semanticstf_root` | 作者项目与发布的 `SemanticSTF.zip`，以源码 `77ebee6196b6dcd9a0dce1ebe57f35c9e29c5bb7` 的数据合同及已登记 val 名单核对。需有 250 帧及对应 `velodyne/labels/images` 和 `calib` 左相机与 TF JSON。遵循原始 STF 使用条件。 [作者获取说明](https://github.com/xiaoaoran/SemanticSTF/blob/77ebee6196b6dcd9a0dce1ebe57f35c9e29c5bb7/README.md) · [作者压缩包](https://huggingface.co/datasets/AR-X/SemanticSTF/tree/main) | 作者 archive 6.96 GB。解包额外空间按归档目录字节与留存方式核定。已有 250 帧可原样复用。现项目适配使用 DITR 环境 |
| 其他冻结缺项 | DINOv2-S/14、UPLiFT/JAFAR/LoftUp 复用现有 `scripts/prepare_s14_upsamplers.sh` 固定 commit 和 SHA。`EXP-B-OVERLAP` 缺历史 `first_predictions/mean_predictions`，先定位同条件产物。其余 8 项为设计或未接入依赖，脚本单列。 [既有资源命令](../../PROPOSAL_RUNBOOK.md#官方-anyup-与-dinov3-资源) | S/14 各臂保留同一 encoder 和匹配 Torch/CUDA。按发布资产大小逐项估计，未知不填。预测先查保留产物再决定是否补评 |

只读资源脚本以指定回执的 `frozen_selection.pending` 提取配置字段。传入本机 paths 时检查固定源码、已有文件字节和 SemanticSTF 清单及首帧路径。它不创建目录、下载资源或验证 CUDA。缺文件仅说明该本机配置下不可用。
