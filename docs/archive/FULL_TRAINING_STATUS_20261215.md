# 当前决定与项目进度

## 2026 年 12 月 15 日 · 接手先读

**先读[完整训练方案](../../full_training/docs/EXPERIMENT_PROPOSALS.md)与[95 次训练和 288 项评测复盘](../RESEARCH_PLAN.md#full-evidence)。** 四支各选直接对照。本机已有部分实现。新增实验继续按方案审核，尚未启动服务器训练或排队。此前[12 月 13 日复盘](../RESEARCH_PLAN.md#evidence-1213)与[研究讨论稿](../FOUR_BRANCH_RESEARCH.md)作依据。

| 要继续的工作 | 对照从哪里取 | 当前边界 |
|---|---|---|
| 复现论文或沿论文做改进 | [复现总表](../REPRODUCTION.md)及各论文原配置 | 复用 PTv3 的完整训练。DITR 现有成绩来自作者权重。独立训练待审 |
| 续做某组历史实验 | [实验总表](../EXPERIMENTS.md)中的同组参照和对应回执 | 12 月 13 日服务器补件已对应全部 129 项。P1、F0、M1 等按各组初始化和训练条件比较 |
| 比较新结构 | [待审实验设计](../../full_training/docs/EXPERIMENT_PROPOSALS.md)列出实际参照与候选设置 | 先确认比较关系、训练和评测预算，有改动先写明原因再请用户决定 |

**12 月 14 日用户决定**　两张 H100，时间与方案数量不设上限。点云可独立对点云，比图像、几何对应、融合时各选相应任务的直接基线。沿各自完整轮次或步数，组内种子保持一致。撤回第 6 或第 10 轮收尾的提议。每轮保留损失、实测学习率、验证 mIoU 和类别错误，非分割任务记录对应主指标。详见[记录约定](../../full_training/docs/EXPERIMENT_PROPOSALS.md#reporting)。

**协议来源**　[PTv3 自训](../REPRODUCTION.md)为 50 轮、种子 28024989。DITR 按作者实跑，nuScenes 50 轮、24549500，SemanticKITTI 50 轮、32226192。其他模型用各自协议。新任务的候选种子、周期和结构尚待逐项审核。历史 20261101 没有跨组通用含义。论文最终成绩和自训正式评测按同口径比较。

**决定来源**　12 月 9 日用户要求复用已有基线、按作者设置复现，12 月 13 日明确 AI 不得自行更换对照，12 月 14 日明确全程训练与四支独立。后续决定更新在此，实际结果填回原记录。

<a id="current-runs"></a>

## 当前任务数与可分析记录

DeepSeek 实现已整合入整理后 `main` 的 `full_training/`（原 `codex20261213@d0b0c09` 版本，包含 `deepseek/full-training@e0406ca` 内容与 12 月 15 日已核实的训练和续训修复）。服务器返回 `DINO ready 1024`，正式 DINOv2 缓存已核实。两卡运行方式和所需资源见[服务器批次](../../full_training/docs/SERVER_BATCH.md)。

每个实验的研究问题、直接对照、是否可做正式评测以及首轮要核查的项目，见[各实验要回答的问题与上机方式](../../full_training/docs/EXPERIMENT_EXECUTION_GUIDE.md)。

**代码清单以整理后 `main` 的 `full_training/`（原 `codex20261213@d0b0c09` 整合版）为准**；合并前 `deepseek/full-training@e0406ca` 的 7 个独有提交内容已由 `49ec79e` 整合并经后续修复，`e0406ca` 仅作历史归档 SHA。`experiments/` 有 24 个方案目录，包括 3 个共享底座、18 个其他带训练入口的方案和 3 个纯评测方案。按共享对照复用计数，四支有 **47 个训练位置，另有 2 个依赖 T3 权重的位置**。复现有 **15 个默认训练阶段，展开 Utonia 的可选输入后为 21 个**。因此代码口径下四支和复现合计 **68 个训练位置**，T3 两头与 GeoID 测试时适应另行登记。该数用于科研清点，实际上机范围按资源、完整运行证据及已确认的对照决定。

### 新增基线队列

`reproduction/` 有 9 个实验包（R01–R08 与 A01），另有一份条件登记和一个公共工具目录。先查整理后 `main` 的 `records/`（含原 `main@5e0092f` 与 `codex20261213` 回执），未核到新增基线的完训回执。服务器可能还有未同步结果，已有 `litept_repro` 优先盘点。 [队列和各包入口](../../full_training/docs/NEW_BASELINE_QUEUE.md)

| 编号 | 需要训练的阶段 | 数量 | 复用或前置资源 |
|---|---|---:|---|
| R01 LitePT-S | 从零训练 50 轮 | 1 | 先查旧 LitePT 的作者权重复评、完整训练和配置。普通验证与精测各按实际设置复用 |
| R02 Volt-S | 单数据集带教师训练 50 轮 | 1 | 作者 UNet 教师权重和带 panoptic 的数据。教师权重已发布，用于训练学生 |
| R03 PointCNN++ | MSC 预训练 5 轮；从自训和作者 MSC 各微调 50 轮 | 3 | 作者下游权重可独立复评。需独立编译环境、MSC 数据以及与实际批量匹配的梯度累积设置 |
| R04 VaViT-B | 自训 45 轮 | 1 | 作者 last/best 先按官方入口复评，确认每卡批量含义 |
| R05 RangeViM | 自训 120 轮 | 1 | 作者公开 nuScenes 权重。需具备 Mamba CUDA 算子环境 |
| R06 GeoID | clean 源模型训练 400,000 步 | 1 | 需 MinkowskiEngine 环境。nuScenes-C 的固定权重与测试时更新按数据可用情况补评 |
| R07 Utonia | 含颜色和法线时线性头、冻结编码器训解码器、全量微调，各 50 轮。`nocolor` 和 `nonormal` 各有同样三组 | 3 默认 + 6 可选 | 依赖官方预训练权重和相应输入的预处理。`nocolor` 保留法线，`nonormal` 保留颜色。按研究问题选用输入变体 |
| R08 VINO | Stage 1 / Stage 2 各跑线性头及完整微调 | 4 | 核对两个发布权重及原配置 `epoch/eval_epoch` 的实际运行语义 |
| A01 AnyUp | 原生、双线性、AnyUp、真高分辨率、放大 RGB 后编码 | 0 | 5 个评测方案。固定 DITR 权重、网格适配和共同有效点集入口仍待落实 |
| **训练阶段合计** | | **15 默认 / 21 展开** | R06 源训练计 1 次，`train-adapt` 需源权重和 nuScenes-C。R09 HilDA、R10 LOSC 和 H01–H08 是条件项 |

作者权重复评、训练内验证和自训后的原论文终评随各作者协议执行。保留同权重、同数据、同设置的已有记录，作者训练内已完成的同口径终评可直接复用。按距离、可见性或场景的项目诊断安排在产出相应权重后。

### 四支训练变体和复用项

| 现有完整训练代码范围 | 对照位置数 | 展开 |
|---|---:|---|
| 点云 | 21 | 同实现 PTv3 对照 P0′ 1，E、U 各 1，原点头 2，扫描邻域 4，整束增强 2，类别平衡 2，占据辅助 2，EMA 1，纯点整网及其消融 5 |
| 图像及训练期教师 | 12 | RGB 稀疏监督底座 1，RGB 特征变体 4，深度辅助 2，模糊与一致性 2，T1/T2/T3 学生 3 |
| 跨模态对应 | 2 | 学习式匹配的局部像素匹配及相机坐标回归各 1 |
| 融合 | 12 | D0 1，F0 四组 4，独立点头 F 1，尺度分工 4，冻结 T0 的纯点与图像修正头 2 |
| **四支训练位置合计** | **47** | 冻结 T3 的纯点与图像修正头共 2 个条件位置，等待 T3 权重 |

账面 47 组复用 `rgb_depth_aux/main` 和 `rgb_quality_consistency/clean` 的 RGB 底座。P0′ 可按需使用同实现 PTv3 入口，已有 P0 的普通验证最佳 **78.17** 和十 TTA **80.62** 继续按原协议复用。F0 `original` 与 D0 目前各占一个位置，只有真实同协议记录证实等价后才合用。D0 默认单卡 12，显式 `NPROC=2` 时双卡各 6。

几何标定、大图推理、跨库迁移是 `experiments/` 的三个纯评测包。A01 有五种评测方案，项目侧的共同有效点集和 37×66 网格接入仍待落实。评测次数跟随各自的权重、输入条件和评测协议。 [A01 项目入口](https://github.com/66322/pointcloud/tree/e0406ca9b578c82aec59b0dd980eae8791e4d161/full_training/reproduction/A01_anyup)

H800 已通过的 D0/F0 各三次更新和两帧验证来自 `699587d`。`b35b7f1` 补了续训修复；两项修复已包含在整理后 main 的 `full_training/` 中（合并采用 codex 更新版）。DeepSeek 的 `e0406ca` 从共同祖先 `9dfcff9` 之后独立开发，其 7 个独有提交内容已由 `49ec79e` 整合。RangeRet、JPT、D-DITR、Pixio 等见[扩展候选](../../full_training/docs/BASELINE_REPRODUCTIONS_2026.md)。

### 指标与原件在哪里

| 记录 | 路径或文件名 | 可用于 |
|---|---|---|
| 历史整批回执 | [12 月 13 日采集索引](../../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/progress.json)、同目录 `jobs/` 与 [`blocked.json`](../../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/blocked.json) | 30 次训练协议与 31,915 条采样，73 次评测及逐类 IoU，其中 45 次有逐场景混淆，23 项有阻塞原因 |
| 历史分析表 | [逐轮抽样损失](../../records/analyses/redesign_20261213_epochs.csv)、[全量评测与逐类](../../records/analyses/redesign_20261213_evaluations.csv)、[配对场景分析](../../records/analyses/redesign_20261213_comparisons.csv) | 找对照、训练趋势、类别和距离差值、固定视野诊断。旧损失是抽样统计，部分逐轮验证和实测学习率缺失 |
| 四支新运行 | `config.py` 或实际配置、`epochs.csv` 或 `metrics.jsonl`、`trajectory.jsonl`、`summary.json`、`status.json`、`eval/<条件>/summary.json`。支持的入口另有 `scene_confusion.npz` 或 `scenes/epoch_*.npz` | 逐轮真实损失及学习率、验证 mIoU/mAcc/OA、逐类 TP/FP/FN、最佳轮次和权重、耗时和显存。场景矩阵用于配对区间与高影响场景定位 |
| 新基线运行 | 各包的 `protocol.json`、`provenance.json`、作者原始 `train.log` / `console.log` 与独立评测日志，逐轮 `metrics.csv` | 锁定提交、实际配置、输入、初始化、批量/梯度累积、原协议终评。需用实际日志校对逐轮数据和终评类型 |
| 论文数据 | [作者结果、逐类 IoU 与腐蚀分项](../../full_training/docs/BASELINE_PAPER_EVIDENCE_2026.md) | 查论文来源、作者权重、评测条件和能回答的科研问题 |

DeepSeek 后增的五个模块都接有各自的记录。RGB 特征、深度和模糊一致性保留逐轮 CSV、逐类和场景汇总。学习式匹配的 `epochs.csv` 记录七种验证条件、拒绝率及重投影误差，按全点截断平均误差选模。尺度分工的 `epochs.csv` 和终评 `summary.json` 保存逐层投影行数，并按薄结构、距离与覆盖条件评估。 [五个模块的代码与 README](../../full_training/experiments)

**新基线记录有两处已知需要修正（codex 版已修解析代码，仍需从原日志重采）。** R01 的采集器原对部分行从行首匹配，作者日志带时间戳时会漏掉逐轮记录；R08 原解析每轮第一条匹配的损失当轮均值。整理后 main 采用 `codex20261213` 的修复版 `collect.py`（时间戳前缀剥离、R08 正则与逐轮解析），但旧回执仍须按原日志重采，不能用旧解析结果下结论。保留原日志，修正后从原件重采即可。各包的公共诊断字段还要核对真实产物。正式回传只取配置和轻量指标，作者权重、训练权重和大型原始结果留在服务器。 [R01 采集代码](../../full_training/reproduction/R01_litept/collect.py)、[R08 采集代码](../../full_training/reproduction/R08_vino/collect.py)

新任务的训练、临时解压、代码检出和回执工作副本归入[服务器目录](../../full_training/README.md#服务器目录)。先按现有路径运行和定位历史原件，整理旧目录时按任务引用逐个处理。

## 12 月 15 日 · 全量实验代码开发（DeepSeek）

**授权边界（2026-12-15 当时决定；清理后仍有效的是“不自动启动/不排队/不删历史权重”，分支流程按新规则）**　12-15 用户要求复用已有 `codex20261213` 分支、新增内容只放在 `full_training/`；由用户手动在服务器实测，不启动正式训练、不排队、不删历史权重。2026-12-16 清理后 `full_training/` 已合入 `main`，后续新增按 `AGENTS.md` §9 在各 AI 工作分支进行并须用户同意后合入。按 [EXPERIMENT_PROPOSALS.md](../../full_training/docs/EXPERIMENT_PROPOSALS.md) 已给出目的/算法/对照/协议的方案实现；仅提出研究角度的留在 [../../docs/FOUR_BRANCH_RESEARCH.md](../FOUR_BRANCH_RESEARCH.md) 作候选。

**12 月 15 日硬件决定**　DITR 根据显卡实际能力适配卡数与批量。nuScenes 先单卡试 12，另一张卡可独立开发验证。作者双卡各 6 保留为来源与可选布局。D0、F0、F 直接比较时保持同一布局。启动命令见 [D0 说明](../../full_training/experiments/fusion/_ditr_base/README.md)。

**12 月 15 日服务器实测**　提交 `9dfcff9` 的 D0 与 F0 在 DINOv2 初始化时遇到 `LocalEntryNotFoundError`。提交 `699587d` 复测通过，运行目录为服务器上的 `full_training/runs/ditr_pair.2zdNxDBi`。两组各用一张 H800（79.18 GiB），每批 12 帧，种子 24549500。仅从历史兼容文件严格载入 343 个冻结的 ViT 张量。

| 方法 | 实际更新 / 尝试 | 验证帧数 | 训练峰值显存（已分配） | CUDA 峰值保留 | 验证 CE |
|---|---:|---:|---:|---:|---:|
| D0 原版 | 3 / 3 | 2 | 27.92 GiB | 28.95 GiB | 2.7394 |
| F0 `masked_max_valid_rows` | 3 / 3 | 2 | 27.72 GiB | 28.78 GiB | 2.7462 |

正式训练采用单卡 12 作为起始设置。约 265 秒包含启动开销，显存来自实际执行的三批数据，不能代表整轮吞吐或最大占用。两帧 CE 只记录运行情况。开正式实验前核对原始 DINOv2 ViT-L/14 Reg4 离线加载，并确认本批正式实验范围。50 轮完整结果和作者权重的正式终评仍待取得。

**2026 年基线复现补充**　第一批优先审核 nuScenes 的 LitePT-S、SemanticKITTI 的 RangeRet，并继续原有 D0 计划。基线保留作者协议，卡数和批量随硬件调整。JPT-B 的 nuScenes 入口已公开，D-DITR 的两个训练阶段均有发布配置。见[候选和原协议](../../full_training/docs/BASELINE_REPRODUCTIONS_2026.md)。

**后续开发**　RGB 特征对照、学习式匹配、深度辅助、模糊一致性、尺度分工已在 DeepSeek 分支实现，见[当前任务数](#current-runs)。本分支 VIT 权重来源与续训修复须在代码汇合时保留。F0 的 `original` 与 `masked_max` 同时改变池化与无效行残差。更严格的双因素对照仍需审核“原池化、全投影后无效置零”组。

### Codex 服务器验证分支的代码范围与审阅结果

这一节对应 `codex20261213` 的服务器验证版本（历史）。下表记录该版本的 19 个目录。合并后的 24 个目录按上面的[当前任务数](#current-runs)核算。对照选择和历史结果的解释以[本轮修订](../../full_training/docs/EXPERIMENT_PROPOSALS.md#review-1215)为准。

- **训练与选模**　修正训练态 PTv3 只返回 loss 时取不到 logits、DDP 入口缺引用及统计汇总。D0、无效视觉隔离及独立修正沿作者 `data.val` 选模。`data.test` 分片回填的原始点成绩另列。实际学习率在调度前读取。点云底座与 RGB 底座按轮保存 `scenes/epoch_NNN.npz`，保留最新 `scene_confusion.npz`。
- **机制**　E 复用原 MLP，避免重复计算，按点与每个摘要质心的逐轴绝对偏移打分。E 的摘要和 U 的分组从 `unmix3d_offset` 和实际池化映射恢复原帧，已混帧的格不再追加相应残差。这不能消除原骨干已混入的上下文。回填训练使用原始逆映射与批内偏移，评测两头使用相同增强和全部分片。
- **验证边界**　CPU 检查了上游采样/拼批函数的小样本、原帧分组、零初始化回填与反向、区域打分梯度、分片分组和逐轮文件。真实标签与投影、全部稀疏卷积、双卡同步、显存和断点恢复仍待服务器确认。没有据此判定任何新方法有效。
- **下一次复用**　先查 P0 和作者 DITR 终评。需要归因时再审同实现 P0′、浅层单独对照及 F 的等覆盖、纯点对照。未另建训练或改历史回执。跨数据集入口仅表示有代码，各库可用模态、标签映射与实际覆盖需要分别核对。

| 目录 | 内容 | 对照 |
|---|---|---|
| `experiments/point/_ptv3_base` | 纯点 PTv3 训练+单次/十组 TTA 评测底座 | P0（78.17 / 80.62 复用） |
| `experiments/fusion/_ditr_base` | DITR D0 单卡优先 torchrun 50 轮 + clean/only_front/none 评测 | 作者日志 83.06 / 旧权重复评 82.48 |
| `experiments/image/_rgb_base` | RGB 稀疏监督图像分割底座（DINOv2 冻结+线性头） | 自建 RGB 基线 |
| `experiments/point/local_global_encoder` | E：5/10cm 子流形卷积局部 + 40cm 区域摘要交叉注意力 | P0 |
| `experiments/point/parent_child_decoder` | U：20→10/10→5 两级细节残差 + 逐通道门控 | P0 |
| `experiments/point/raw_point_head` | 原点回填头：附加通道置零 vs 格内偏移/强度差 | P0；两组互比 |
| `experiments/point/scan_neighborhood` | 扫描邻域四格（共享 32 维投影 × 欧氏/方向 × 常规/分路） | 四格互比 + P0 |
| `experiments/point/beam_sparsify` | 整束稀疏增强 vs 等量均匀丢弃（0.5/20%） | P0 + 两臂互比 |
| `experiments/point/class_balance` | 类频加权 CE、固定类别对背景误报抑制 | P0 |
| `experiments/point/occupancy_aux` | 占据辅助：本帧遮挡重建 vs 过去三帧配准占据 | P0 |
| `experiments/point/ema_training` | PTv3 EMA 0.999（仅成功更新递推，双曲线双权重） | 原参数曲线 |
| `experiments/fusion/invalid_visual_isolation` | 无效视觉隔离 2×2 四组（原赋值/掩码池化 × 全行/仅有效行） | 四组互比（原版为对照） |
| `experiments/fusion/point_independent_correction` | F 组：`z + m·g·δ` 独立点头 + 四层视觉 + 双损失 | D0 |
| `experiments/alignment/geometry_calibration` | 几何专项五项（偏航/平移/可见性/时差/多相机），无训练 | 输入标定 |
| `experiments/datasets/cross_dataset_transfer` | 冻结源模型 → SK 08 / STF（共同九类 + 原生类） | 只用九类表跨库比 |
| `experiments/point/full_point_model` | §3.6 完整纯点整网（整束增强+E+U+回填头+格内均衡损失）+ 四个完整 50 轮消融 | P0；消融互比 |
| `experiments/fusion/frozen_student_correction` | §6.3 冻结学生 O/P/V 三输出（已改 50 轮/28024989/预热+余弦/关 Mix3D；旧 6 轮配置标撤回） | P−O、V−P、V−O；T0 冻结 |
| `experiments/image/teacher_relation` | §7 训练期图像教师三学生（T1 类别关系 / T2 错位 / T3 对齐；已关图像增强、p0 对照） | p0 自训 PTv3 |
| `experiments/image/large_image_inference` | §8.1 插值大图与真实大图在正常及 ±3° 条件下补评 | 同权重原分辨率 |

### Codex 分支尚缺的对照与实现

1. 点云的 E+U 单独组合不能直接用引入整束增强与回填的整网代替。浅层单独对照及 P0′ 是否训练待审。
2. 图像的多层特征、语义细节、深度和模糊一致性可从 DeepSeek 分支接续。稠密分割、AnyUp 评测接线和弱监督仍待落实。
3. 对应的两种学习式解法可从 DeepSeek 分支接续。§5.3 九候选接入 DITR 仍待落实。
4. 融合的粗细分工可从 DeepSeek 分支接续。覆盖与质量、同曝光对照、六路教师仍依各自方案审核。
5. 跨库独立训练和部分历史权重诊断待安排。LitePT-S 与 RangeRet 先查同口径的作者权重复评记录。

### 已知开放决策（需用户拍板，不自行决定）

1. EMA 的 `model_best_raw.pth`：终评后是否删除（§3.6 说"临时保留到评测完成"）。
2. 回填头当前按普通验证代表点选模，原始点做终评。若改为每轮原始点选模需另审。
3. LitePT-S 与 JPT 优先查作者实跑种子。若未获得，保存官方入口自动生成的种子。MixPT 与其他待发布资产另列。
4. 开跑前核对服务器的 `ptv3_config` 和历史占据所需的 `raw_root`，不上传本地路径文件。

## 服务器记录范围

先查 [main 的服务器回执](https://github.com/66322/pointcloud/tree/5e0092fdf52940ffcc8e6f259947505d29c5ddf2/records)，其最近归档为 12 月 11 日 15:02（北京时间）。再查本分支 12 月 13 日 22:06 的[原始进度与回执索引](../../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/progress.json)，用户已用提交 [55339d4](https://github.com/66322/pointcloud/commit/55339d462db591d3aaa3e14c749a7c14729fb07c) 上传。进度仅代表采集时的旧队列。

## 已核实的历史进展

- [历史总表](../EXPERIMENTS.md)汇总 [574 份任务回执](../../records/analyses/all_job_receipts.csv)。按批次和任务去重后有 535 项，完成 95 次训练、271 次评测、61 次诊断，另有 101 项阻塞、4 项失败、3 项复用。11 月另补 17 次评测，合计[288 条](../../records/analyses/evaluation_evidence_20261214.csv)。94 次训练和 284 条评测来自 2、6、10 轮。错误标签映射涉及的离线诊断已撤回，原始记录保留。
- PTv3 已完成自训和十 TTA 终评，普通验证最佳 78.17、终评 80.62。DITR 作者权重复评 82.48，尚未独立训练。权重位置见[复现记录](../../reproduction/ptv3/README.md#自训权重定位)。
- 用户回传的 73 项成绩与服务器上传全部一致。129 项中完成 30 次训练与 73 次评测，阻塞 23 项，复用 3 项。7 项沿用旧训练未获确认，牵连 13 项评测，另 3 项 M1 偏移评测未达原定条件。[逐项原因](../EXPERIMENTS.md)已核对。无需重启队列。
- [按场景配对复算](../../records/analyses/redesign_20261213_comparisons.csv)显示，P1 逐点残差增加 0.375，去掉一个高影响场景后变为 −0.159。F0 隔离组合在六路提高 0.506。M1 模糊增强在模糊下增加 0.911，一致性的额外抗模糊收益尚不明确。差值单位为 mIoU 百分点。
- 在前视条件下，F2 联合组开图后净改对 127,255 点。区域融合加本点细节后比仅语义组在前视锥内 +1.222，锥外 −3.554。支持度路由投影行数减少 86.31%，六路计时基本不变。结论及局限见[第 23 节](../RESEARCH_PLAN.md#evidence-1213)。
- 重构版 [F0](../../experiments/invalid_visual_feature_isolation) 和 [P1](../../experiments/point/local_structure_residual) 有数据入口，尚无该版本的 H800 训练验证。本分支以 `deepseek/refactor` 的 `a4a3a11` 为起点，只同步研究记录与说明。其他本地分支的代码修复不在本次同步范围。

## GitHub 轻量记录同步

服务器记录已随清理整合入 `main`（原 12-13 记录在 `codex20261213`）。[终端记录](../../records/experiments/redesign_simple_20261210_024032/20261213_terminal.txt)和[当时的对照](../../records/analyses/redesign_20261213_reported.csv)保留供追溯。实际来源、时间和训练设置以服务器原件为准。

**本批已经上传。** 下列为后续同类采集的示例。在 `pointcloud/runs/sync/` 内的同步副本用目标运行的绝对路径。[采集脚本](../../scripts/collect_server_receipts.py)只用 CPU 和 Python 标准库，读取带 `queue.json` 的旧批量队列，写入同步副本的 `records/server_uploads/<run_id>/<UTC 时间>/`。R01–R08 各自从作者日志采集，上传时选择该次运行的轻量指标和实际配置。

```bash
run=/home/jovyan/zzx/pointcloud/runs/redesign_simple_20261210_024032
dest=$(python scripts/collect_server_receipts.py --research --run "$run") &&
git status --short -- "$dest"
```

- `progress.json` 的 `research_counts` 汇总实际收到的配置、轨迹、逐类评测及阻塞原因数量。`terminal_evidence` 按任务定位原件，未变化的回执可引用之前的时间目录。只将本次生成的目录提交到负责的 AI 工作分支（或经用户批准后合入 `main`），不直接推 `main`。
- `blocked.json` 单列阻塞说明、依赖状态、原条件和已有的按场景判断结果。原因取队列或任务状态的脱敏摘录，未提供时留空。查看是否有未通过阈值、历史复用缺证或依赖未完成等情况，区分实际运行异常。
- `jobs/` 中的 `planned_protocol` 来自批次配置，实际训练看 `experiment.json` 和 `provenance.json`。`training_samples` 保存 `trajectory.jsonl` 中已记录的轮次、步数、损失及可用的学习率等字段。旧版通常每 20 步采样。没有记录的学习率或验证成绩不反推，采样损失均值不视为全轮均值。
- 评测保留已有的逐类 IoU、混淆矩阵、分组、同权重点头对比、投影行数、耗时和场景混淆矩阵。大于 2 MB 的汇总只提取统计字段，纯点参考视角保留六路与仅前视。数据、权重、逐点预测和整份训练日志留在服务器。收到新回执后按 `run_id + job_id` 对照，不重复累计。

## 仍缺的历史证据

- 若能找到 PTv3 自训原日志，补第 2、6、10、20 轮和最佳轮。12 月短训缺逐轮验证和实测 LR。旧运行环境有未提交改动，差异文件未附。28 项评测没有场景矩阵。均不为补表重训。
- [固定点集的相机覆盖对照](../../records/analyses/camera_coverage_effects_20261213.csv)是旧回执复算。六路外分数变化的具体原因还需分离，不能直接归因于某个模块。
