# 下一阶段实验执行计划

## 四个核心方向与 A、B、C 执行池

CORE-IMAGE、CORE-POINT、CORE-ALIGN、CORE-FUSION 同为一级。规划预算参考 25%、25%、20%、20%，余下约 10% 留给专项。初筛以正常输入和单机制指标为主；同权复评优先。对应方向下一批加不同数据关联机制与必要对照，减少同质 Yaw、Translation 与 Blur 网格。B7、518、多层视觉、B9 匹配位置及 L2 先用当前优先池的真实结果。模态缺失、跨库、蒸馏按需求保留，时序大池后移。 [投入盘点](../../../EXPERIMENT_MATRIX.md#四个核心方向的科研投入) · [源码和候选证据](../../../research/20261206_antigravity_mapping.md)

| 方向 | 已有机制与还缺的比较 | 最先闭合的直接对照与指标 |
| --- | --- | --- |
| CORE-IMAGE | B1 普通插值、整图 518、ROI 真实重编码分别登记。B2/B32 已有多层读取、等权、逐点层选择；LFR 仍有「末层主导＋互补深层＋可训重组」的具体差异。B3 原始 RGB 细节与频率融合，B4 Adapter／LoRA／Full finetune／Rein。 | `STAGE2-IMG-02` 的 dense/sparse/uniform/geometric 用相同视觉骨干与预算核对边界、小类、峰显存、实际图像编码访次。AnchorUp 和 FreqFusion 复用各自等网格线性对照。B2 等池中多层结果，再比最后层、等间隔、同容量末层＋互补深层。 |
| CORE-POINT | B7 既有局部几何、法向曲率、Fourier、量程和 ring；B33/34 纯点亚体素与边界。r04 的 range context 改传播邻域。PTv3、LitePT、Volt 和 VINO 独立路线保留。 | `STAGE2-PT-01` 同预算四通道从零比较 PTv3/LitePT，然后做两种主干的纯点和在线 RGB 增量。`EXP-B-POINT-FM` 对每个预训练 encoder 使用同构冻结随机头对照。纯点主结果加距离、边界、低密和整链效率。 |
| CORE-ALIGN | L2 Center/Offset/Geom/ImgDepth/Reject；B12 候选范围、B13 深度、B14 拒绝、B23 多视角；r03 固定物理半径与局部范围，r04 协方差。粗层代表点重投影和子点区域聚合尚无受控证据。 | 先在 `STAGE2-CORR-01` 审 Center、Local attention、共享 Control 的真实 10 轮协议和 clean/单项偏移。再比较同模板等候选数的协方差臂，关注边界、尺度及可见支持。粗层先查子点可见并集和质心落在背景的比例，再考虑与 DITR 的 `segment_csr(reduce="max")` 同容量比较。 |
| CORE-FUSION | B9 匹配位置和 only/drop，D0 固定权重 24 帧；A/B 不止位置不同，C 传播为固定前视训练；消融先比同协议 A/B/C 及显式点路。B15 Complement、B18 MoFe、P-Asym 和 r04 gate 已覆盖部分互补。 | `STAGE2-FUS-01` 比共享、单向、双向、截断梯度和独立辅助监督。`STAGE4-ARCH-CORE` 同训练协议比较 A/B/C/C-Fast，先 clean、逐类、净纠错、端到端推理成本。SSD 若进入代码，须证实语义层与细节层接不同来源，有容量匹配对照；CAF/DRE/ECF 先用现有因子化门、保护残差和位置臂定位未覆盖作用。 |

视觉清洗先在相同冻结图像导出的 patch 上比较原特征与逐 token 无仿射 LayerNorm，记录通道均值／范数、同网格空间邻居余弦、投影标签的同类与跨类距离、不同距离及边界。位置均值基用场景分离的拟合/检查集合，分别记录 pre-norm 与 `x_norm_patchtokens`，避免把已归一化的特征误作原始输出。若需要视觉辅助监督，使用三维逐点语义的有效稀疏投影与独立梯度监测，验证主视觉适配参数实际更新。DINOv2 Register 单独记录，DINOv2-g 与 DINOv3-L 的对照同时涉及规格和预训练，不能单独归因版本。 [DINOv3 模型卡](https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md) · [资源表](../../../RESOURCE_PREPARATION_20261206.md)

### 可生成的确切实验清单

`python -B -m pointcloud_lab.core_pool {a,b,c,ab}` 输出确切节点 ID、共享成员及依赖闭包；`--plan` 与 `--selection` 同传时写出供授权使用的俩文件。下表是本地静态展开。历史必复用意味着没有匹配证据时阻塞，单列的数字不保证资产留存。一个评测节点复用曾经的数字还需点序、TTA、相机条件、证据和权重身份一致。待服务器审查前，新增训使用区间：若必复用的训练全部验证，最高新增等于定义数减必复用数；其他训练或评测复用可进一步降低。

| 方案 | 注册组及配对 | 任务与成本 | 执行条件 |
| --- | --- | --- | --- |
| A 基础 | `STAGE2-IMG-02` 四臂、`EXP-R02-B33-PTV3` 三个已训纯点、`STAGE2-CORR-01` 三臂、`STAGE2-FUS-01` 五臂 | 15 训/27 评，4 个必复用；新增上限 11 训/27 评。55.4–97.2 GPU h 名义，复用后下降 | 以实际有效旧权重和源代码核验为准。已有纯点记录不为补边界或场景边车重训。正常六路优先，少数一相机/位移作为直接检验。 |
| B 资源扩展 | `STAGE2-PT-01`，`EXP-B-POINT-FM`，`STAGE2-IMG-01`，`EXP-R02-C33-ANCHORUP`，`EXP-R02-B3-PROJECTION` | 20 训/31 评，6 必复用、13 个非必复用训练需要外部资源和真实首步；新增上限 14 训/31 评；84.0–152.4 GPU h 名义 | 不同 CUDA ABI 按独立环境拆分。VINO 独立 6 训/12 评约 24–48 GPU h；Volt 监督权重复评单列候选，从 0 训/1 评起，确认严格加载及官方协议后再实测。 |
| C 研究扩展 | `EXP-R03-INDEPENDENT-GATE`、`EXP-R03-METRIC-OFFSET`、`EXP-R04-CALIBRATION-COVARIANCE`、`EXP-R04-PIXEL-DETAIL`、`EXP-R04-DECODER-ROUTE`、`STAGE4-ARCH-CORE` | 16 训/36 评，4 必复用、10 个非必复用训练需要真实首步；新增上限 12 训/36 评；49.8–81.6 GPU h 名义 | 用当前 L2/B9/视觉证据决定是否授权。r04 geometry/state 使用已有实现，单独看有效支持，缺证据先补同权重评测。MixPT、PhasorPT、DOS 和新整体网络仅作为作者资产与机制候选。 |
| AB 连续候选 | 合并 A/B 同协议训练与依赖，输出明确 ID | 33 训/55 评、8 必复用、13 个非必复用训练需外部资格；新增上限 25 训/55 评。134.3–241.2 GPU h 名义 | 双卡满负荷约 2.8–5.0 天，依赖、共享 I/O 和隔离环境切换留出约 3–7 天计划范围。资产不足时按可用分支缩小。A/B 单独加总会重复两个训练和三个评测定义。 |

用空白外部资源和已存在基础路径的本地模拟展开，A 保留 42/42 节点，AB 保留 54/88、34 个因资源未展开，C 保留 18/52、34 个因资源或场景元数据未展开。该模拟只证明分支过滤和白名单闭合，真实训练/评测、匹配权重和 ABI 待当前服务器证据。

A 类是已有实现和通常可用的 DITR 资源，代表真机资格按实际回执登记。B 类需要外部资产/SHA/独立环境/首步。C 类的进入由当前池结果决定。D 类如真正的质心/区域对应、带连续反池的纯点解码、新的视觉分工架构，以及可训练 Volt＋RGB，待先完成现有直接配对；E 类如作者资产未就绪方法与低成本 OPR、视觉偏置诊断。真实资格要记录方法参数量、有限 loss 和有效更新、目标梯度、实际候选位置/支持和严格加载。点头冻结探针、完整微调、在线融合分开。所有 50 轮或更长作者协议，待讲清成本和理由后独立批准。

执行顺序为原优先池自然停点 → 资源查重及已授权首步 → 四个方向单机制 → 强骨干与自主架构 → 有证据的组合 → 充分训练和跨库。批准的白名单结束即停，新科研方法需要新的授权。 [安全接续命令](../../../CONTINUOUS_CAMPAIGN_RUNBOOK.md#优先池自然停点的独立接续)

## 2026-12-06 早期 A–E 候选（完整定义与历史预算）

16:24 恢复实际选择了 `priority_pool`。当前 105 项自然结束后停止；下表只供独立后续计划，所有可派发项仍需用户确认、真实终态和项目 GPU 0/1 锁。训练初期单种子 20261101、项目内部 Batch 6。单列原作者协议。静态数来自真实登记配置展开，行之间共享父臂与评测，不加总。GPU 小时为资源规划区间，按本项目已有约 1.2–2.4 h/两轮及约 0.85–1.2 h/常规单条件，并为大主干/10 轮另留预算。全 TTA、分片密集、跨库和 VINO 真机代价以资格回执修订。无实际 ID 的文献方向保留关联 ID，新增运行数从零记。

| 类别 / 实际组 | 科研问题、方法及直接对照 | 训练 / 评测总定义；粗估 GPU h | 资源、当前资格、复用边界 |
| --- | --- | --- | --- |
| A / `PTV3-OFFICIAL-NUSCENES` 同权恒等评测 | 自训 50 轮纯点锚，完整分片单组恒等；对照已有同权十组 TTA。 | 0 / 1，约 0.9–1.2；正式 50 轮已完。 | 现有盘上文件和 SHA 核对后可执行，缺这份条件才补；若只需作者协议参考直接引用 80.62%。 |
| A / `EXP-R02-B33-PTV3` 已完 `b9_fresh_lidar` | 回收两轮 62.99 纯点参照及边界、距离和实例统计；原组 absolute/relative 是各有训练的子体素臂。 | 父臂已完，新增 0 / 0–1，0–1.2（同权边车）；全组 3 / 3。 | 既有资源，核实际权重 SHA 和是否已有条件边车；不同分片不合并。 |
| A / `STAGE2-DIST-01` | 冻结 RGB/DITR 教师对点分支的离线增益：`het_lidar_distill` 与 `b9_lidar_only`；线性/MLP 另配。 | 4 / 4，8–16。 | 现有实现和标准 DITR 资源，先核教师和纯点权重留存及训练源；执行授权后用现有入口，复用合格结果。 |
| B / `STAGE2-PT-01`（其余完整组） | 原生 PTv3 vs LitePT-S 四通道从零；`autonomy_a_fresh` vs `autonomy_b_shared`；`autonomy_late_lite` vs PTv3 同策略。骨干和 RGB 增益分项。 | 5 / 17，20–36；优先 LitePT 纯点及同协议 PTv3，已有控制可把新增缩至 1 训及缺评。 | LitePT 独立 ABI、实际首步和参数／时延；A/B 原节点待逐项匹配。`STAGE2-PT-01-FULL` 为既有暂缓定义，本轮授权不含 50 轮训练。 |
| B / `EXP-B-POINT-FM` | 冻结预训练是否优于同结构冻结随机；Sonata、Concerto、Utonia 分别成对，control 为背景。 | 7 / 7，45–105（原登记十轮）；资源只验 CPU 时为 0。 | B8 已接点云，不需加网络；独立环境、官方 SHA、原点索引、有效头梯度、冻结梯度为零。PTv3 正式 50 轮只作背景。 |
| B / VINO 项目原生 `scripts.vino_online` | 同一 Volt 的 random/stage1/stage2 各做纯点 vs 在线 S/14 RGB；各纯点模型一份权重复用至 RGB 三条件分析。 | 6 / 12，24–48 初账，尚无同机吞吐；VINO 按 CLI 三个 `--initialization` × 两个 `--arm` 生成独立 run ID。启用前固化相同的版本和配置，统一命名 `vino_{random,stage1,stage2}_{point,rgb}`，已有 run 保持实际 ID。 | 独立环境、nuScenes panoptic/法向七通道、严格重载、0/1/全相机真机；作者 linear 与 fine-tuning 分列。 |
| B / `EXP-R02-C33-ANCHORUP` ＋ `EXP-R02-B3-PROJECTION` | 官方 AnchorUp 对 2× 线性；官方 FreqFusion 对双路线性；光轴深度保护对官方 FreqFusion。 | 合并定义 6 / 12，约 10–20；窗口 3 / 6 若全匹配，则新增上界 3 / 6。 | NATTEN/CARAFE 真实资格、作者文件 SHA、色彩/网格/前视都闭合后开，Control 82.3179 及两线性臂查重。 |
| B / `STAGE2-IMG-01` | DINOv2-g/register、DINOv3-L/16 与同架构 `autonomy_b_shared` 的匹配视觉对照。 | 3 / 9，12–24。 | 官方授权和同骨干输入，真实视觉首步；无匹配注册版本先阻塞。 |
| B / r03、r04 合并研究窗口 | 门、偏移、协方差、原像素、传播、观测和解码路由，依原协议的零/容量/父权重对照。 | 21 / 98 名义，约 110–175；先只选代表臂和缺证据配对，数量随复用减少。 | 现有入口，需首步机制检查；与 105 项中 B1/B3/B7/B9/B15 对照血缘核验，再决定分组。 |
| C / `STAGE2-FUS-01`；`STAGE4-ARCH-CORE/MVP` | B shared/oneway/bidirectional/detach/aux；A 复用、C 预测残差与 C-Fast；MVP 加 C 保护及缺图训练。 | 5 / 25；Core 4 / 20；MVP 7 / 35 含 Core，分别 28–42 / 22–35 / 38–59。 | 已有代码。先看 clean、类别/小目标、速度、有效参数，再挑三路／一／零相机。A/B 仅匹配有效预算才复用，来自 B9 的 encoder/decoder 结果用于选路线。 |
| C / `STAGE2-C-TRANSFER`、`STAGE2-MISS-01`、`EXP-R02-C36-PMM` | 同 C0 冻结 vs 联合微调、可见／缺图训练对照、PMM vs 零损失。 | 2 / 10（11–17）；4 / 20（22–35）；2 / 8（9–15）。 | C0 候选 `3bff89c8…` 权重、初始化和每臂训练顺序需匹配；clean 与抗缺图分别判断。 |
| C / `STAGE5-ARCH-STF` | 同四个 Core 架构跨传感器，固定左相机、天气和可映射类别。 | 4 / 4 静态；复用 Core 后 0 / 4，约 0.5–2；单列原生 SK。 | 确认 STF 250 帧、有效投影和模型身份；同权不重复训练。 |
| D / `STAGE2-PT-01`、`EXP-B-POINT-FM` 的延伸 | 将验证过的强 3D 预训练升级到可训练骨干及同骨干在线 RGB；MixPT/PhasorPT 仅在作者资源就绪后加入。 | 尚无新 ID、0 已登记；讨论时每种只以一对 2 轮／clean 先估 4–12。 | 先查作者接口、原点恢复、冻结／解冻和同一输入。B8 已有同构探针，VINO 已有 RGB，避免相同重新开发。 |
| E / `EXP-B-IMG`、`STAGE2-IMG-03`、`EXP-UNI-1`、`STAGE2-QUAL-01`、`STAGE2-MISS-01` | LFR、UnsupSeg Bias、CableMoE 的机制边界；SSD/DRE/ECF/CAF 等先跨现有分支看是否存在未回答的可证伪问题。 | 0 / 0 新派发；映射的既有定义不用重复批次。 | 当前池的多层、局部细节、B9、B15 结果先审；等能单独改变一个机制与配对资产时再立 ID。 |
| E / OPR 原点恢复（CPU） | 同帧真实 inverse 与单次 5 cm 组成 inverse 的多数标签诊断。 | 0 / 0 GPU；已有预测才做同权分析。 | CPU 代码已验，用原始 nuScenes 标签和真实映射；未收到数据实测。 |

r03/r04/VINO 的完整名义数、方法路径和启动预览沿用 [去重与真实首步](../../../PROPOSAL_RUNBOOK.md#真实-h800-资格与评测复用)。支撑“能上 H800”的最低回执包括严格加载完整权重、真帧全图/仅前视/全缺图、有限 loss、反向、AMP 未跳步且参数实际更新、可归因到方法模块的非零有限梯度和峰值显存。分别核冻结模块零梯度、机制被触发、点/图有效支持条件。算子、资源、帧或场景边车缺失分别记账。对 74 项冻结风险，等待 `c17e194` 完整控制器、子任务源码及生效补丁；相同等价源码且协议/资产匹配可复用，训练同源但评测路径或边车改变先同权补评，有效训练机制改变才重训。

后续窗口的安全顺序是收终态 → 验证原锁与断点 → 解析实际完成节点 → 用新 checkout、独立 run ID 和 `--preview-details` 做闭合配对 → 仅对已批准候选及资源齐全节点使用现有增量入口。当前优先池自然停点不被现行 `--after` 接受。可复用已授权的原 Phase 4 维护准入，也可待整体终态后用 `--after`；本次 `paused_for_review` 由独立接续入口核验，按首页的新命令和真实回执执行。发派示例和控制器权交接见 [连续手册](../../../CONTINUOUS_CAMPAIGN_RUNBOOK.md#优先池自然停点的独立接续)。 [外部资源](../../../RESOURCE_PREPARATION_20261206.md) · [调研机制映射](../../../research/20261206_antigravity_mapping.md)

```bash
python -B -m pointcloud_lab.campaign --plan configs/training/phase5_heterogeneous_suite.json \
  --group STAGE2-PT-01 --group STAGE4-ARCH-CORE --preview --preview-details
python -B -m pointcloud_lab.campaign --plan configs/training/phase4_b1_b25_suite.json \
  --group EXP-B-POINT-FM --preview --preview-details
```

## 2026-12-06 恢复后的执行顺序

从 [冻结 Phase 4 原件](../../../../records/server_uploads/phase4_full_20261130_r01/20261206_073551_472107_UTC/progress.json) 复核 695 项，163 完成、2 失败、4 阻塞、526 待执行，其中 182 训、344 评。用户报告原连续窗口终态及自动恢复导入错误，GPU 空闲是原观察时点。先验证 [调度恢复及原队列身份](../../../CONTINUOUS_CAMPAIGN_RUNBOOK.md#2026-12-06-从窗口终态恢复并按科研顺序派发)。[独立优先级清单](../../../../configs/training/phase4_research_priority_20261206.json) 展开时验证全部任务 ID、方法、种类和依赖摘要，补齐先决任务，兼容已完成单元及现有断点。

### 第一检查点

两卡均空闲时，先派 GPU 0 的 L2 Control 训练、GPU 1 的 `b1_input_518` 训练。之后任一卡取按优先级已经就绪的任务，训练结束后相应核心评测自然进入就绪集合。调度器按读到的终态和资源决定实际卡号。第一检查点为 6 训、12 评，另引用已完成的共享两轮 Control 与 ImgDepth 父训练。以下 ID 中方括号为清单中已列出的多个确切后缀。

| 方向及优先级 | 队列任务和协议 | 训 / 评 | GPU 总小时估计 | 依赖、复用和能回答的问题 |
|---|---|---:|---:|---|
| 对应，P1-C | `EXP-L2__seed_20261101_control_[train,clean,tx_020,none,only_front]` | 1 / 4 | 4.6–7.4 | 兼容 DITR 初始权重、两轮 mixed 协议。与同预算已有 Center、Offset、Geom、ImgDepth、Asym/Distill 的对应条件比较；保留绝对效果和相对退化两个指标。其他两轮 Control 的原生训练输入不替代 mixed Control。 |
| 图像，P1-A | `EXP-B-IMG__screen_b1_input_518_[train,clean]` | 1 / 1 | 2.1–4.1 | 共享 `EXP-L-RECOVERY__screen_control_[train,clean]` 已完成，核对继承初始化与冻结 DINO。整图提高 DINO 输入分辨率，记录变换内参、像素投影、实际网格、显存与耗时。与 2× 插值的解释分开。 |
| 点云，P1-E | `EXP-B-POINT__screen_b7_local_geom_[train,clean]` | 1 / 1 | 2.1–3.4 | 同一两轮 Control，共同 DITR 初始化，以局部几何支路检查类和距离。B33/B34 纯点从零是独立预算锚。 |
| 融合位置，P1-B | `EXP-B-FUSION-POS__screen_b9_[decoder_residual_matched,encoder_residual]_[train,clean]` | 2 / 2 | 4.2–6.8 | 匹配残差支路参数/宽度、点网及预算，只改变位置的首要对照。旧 D0 为 24 帧同权重干预，提供层级选择依据。 |
| 对应补评，P1-C | `EXP-L2__seed_20261101_p_imgdepth_tx_020` | 0 / 1 | 0.8–1.2 | 赓续已完成 ImgDepth 末轮权重，配 L2 Control、Geom 及原手册中的平移设定。 |
| 缺图和互补，P1-C | `EXP-L2__seed_20261101_p_prior_[train,clean,only_front,none]` | 1 / 3 | 3.6–6.0 | 同初始化和混合训练，优先关闭 Distill 的后备对照缺口，并检查前视与 clean 代价。 |

常规短训参考窗口 1.2–1.7 小时，旧 L2 为 1.46–2.21 小时，传统单条件全验证约 0.85–1.07 小时。518 的 16:32 稳态约 0.727 s/step；若持续至 9,376 步，仅训练约 1.89 GPU 小时，完整评测和启动另计。第一检查点约 **17–29 GPU 小时**。双卡持续领任务的下界约 9–15 小时，依赖、训练与评测共享 CPU/I/O、显卡暂不可用时以 **约 11–19 小时**作计划区间，单卡按 GPU 小时估量。既有两个阶段的训练预算、实际样本、有效更新、算子及前处理均独立核查。

### 扩展到完整优先池

第一检查点结束后按同次回执审查。进一步批准 `priority_pool` 时继续同一队列，累计 **29 训、76 评**，含用户建议的 24 训、71 评以及 B7 五对任务。以下列数量为整个主组静态剩余，第一检查点中的已完成单元自动跳过。优先池都按真实冻结 ID 与闭包检查。后移的任务继续留在原计划。

| 冻结执行组 | 优先级 | 完整剩余训 / 评 | GPU 总小时估计 | 匹配对照、资源与阶段判据 |
|---|---|---:|---:|---|
| `EXP-B-IMG/screen` | P1-A | 9 / 9 | 20–34 | 518 和多层 Token 分别比共享 Control。局部高分辨率 DINO 比等区域局部插值 control，核对 crop/ROI 相同，记录实际像素和编码成本。B3 等预算均匀细节比几何深度细节，并引用无细节 Control。LoRA、Adapter、全微调比较冻结 Control，参数和语义不等价，分别记录可训练量、显存及精度；全微调另核真实首步。 |
| `EXP-B-FUSION-POS`、`EXP-B-POINT` 的 B9 | P1-B | 10 / 16 | 26–41 | Encoder/Decoder residual 的 clean 先行，随后 cam3/cam1/cam0 对照复用同名 `EXP-L-RECOVERY/robust` Control 结果。四个 only、四个 drop 都重训，各自比已完成 screen Control。层级编号按 D0 编号与模型 `dec` 名称分别登记。 |
| `EXP-L2` | P1-C | 3 / 44 | 39–60 | Control、P-Reject、P-Prior 三训。P-ImgDepth 只补五次相机扰动评测。先 clean、平移、±3°、前视与全缺，按直接对照确定后再完成其余质量与覆盖。P-Reject 的主要对照 Geom/Offset，P-Prior 的主要对照 Asym/Distill 与协议 Control。 |
| `EXP-B-QUALITY/screen` 的 B15 | P1-D | 2 / 2 | 4–7 | `b15_complement` 对 `b15_static_evidential`，并引用共享 Control。共同 softplus 点/图证据和融合，新增门用停止梯度的点/图 logits，标签由未加门融合是否提高真实类概率构造，只对可见有效点监督。非独立二元「纠错率」指标，训练与推理共用该门。 |
| `EXP-B-POINT/screen` 的 B7 | P1-E | 5 / 5 | 10–17 | 局部几何、法向曲率、Fourier、体素量程和 ring 路径都与同一两轮 Control 比较。ring 核对原始 LiDAR 读列与增强索引。B33/B34 先提取已有真分层，不为了分层缺件重训。 |

累计约 **100–160 GPU 小时**，两卡约 **55–90 小时**，含依赖和资源竞争余量，以实际运行日志修订。清单先闭合少量直接对照，优先池不要求先完成 L2 的 44 次评测。普通插值余项、相似时序和大量组合扰动列 P3，保持各自原定义。

### 冻结余项审查

以原 ID 的首个注册组分配每个节点一次，保留其他组成员关系。下表来自 12-06 原始 695 节点的本地展开审计。「依赖就绪」含从未获得视觉数值资格的节点，真机可运行性还需核资源和风险。

| 首个注册组 | 待训练 | 待评测 | 纳入优先池 | 冻结风险 | 依赖就绪 | 后续条件 |
|---|---:|---:|---:|---:|---:|---|
| EXP-L2 | 7 | 65 | 47 | 0 | 12 | 后移未选的 Shared、Blind、LiDAR、Neighbor；优先补齐强基线与直接对照。 |
| EXP-B-IMG | 36 | 36 | 18 | 0 | 31 | 相似插值、代理、稠密恢复及显式十轮预算后移；匹配窗口 2×/双路 Control 身份，已有匹配则复用。 |
| EXP-B-VFM | 1 | 1 | 0 | 0 | 1 | 当前只有匹配尺寸参照；正式 DINOv3 需授权权重，按同尺寸验证。 |
| EXP-B-POINT-SSM | 6 | 6 | 0 | 0 | 3 | 先核扫描排序、匹配记忆无效控制、全量吞吐；仓库代理与作者模型分别解读。 |
| EXP-B-FUSION-POS | 2 | 8 | 10 | 0 | 2 | 先 matching residual 的 clean，再开 0/1/3 路。 |
| EXP-B-POINT | 58 | 76 | 26 | 64 | 46 | B7 和 B9 先行。旧池化或数值风险依证据冻结；B6/B25 传播、窗口、排序各保留主对照。 |
| EXP-B-QUALITY | 62 | 136 | 4 | 10 | 61 | B15 单机制先行。其余退化、时序、蒸馏和组合在配对证据齐全后展开。 |
| EXP-B-MM-SAM | 6 | 6 | 0 | 0 | 2 | 先核同初始化、双步更新及训练成本；与既有任务梯度对照配对。 |
| EXP-L-ALIGN | 3 | 9 | 0 | 0 | 3 | 对齐训练分布有别于 mixed L2，不能复用仅同名方法。 |
| EXP-B-BACKBONE | 1 | 1 | 0 | 0 | 1 | 当前为来源和初始化明确的骨干参照；扩至 LitePT/DINOv3 前验资源与同协议。 |

Phase 5 已保存连续选组的离线展开是 25 组、107 训、497 正式评、6 诊断评、2 CPU 诊断，全部未按服务器当前资源和结果过滤。优先使 `STAGE2-PT-01` 与已完成窗口节点对账，并在 `STAGE4-ARCH-CORE/MVP` 只补闭合机制。普通完整分片 TTA、固定前视与跨库条件各有不同评价资产。已完成诊断的受控重复只在数值覆盖或证据身份不足时重新登记，长组合与时序还需基本单机制结果。进入 `all` 前先复核潜在同名父臂和外部资源，此处第一检查点保留为恢复前的历史计划，实际已选完整优先池。

### 跨批次资格与候选顺序

| 方向 / 登记组 | 已有证据及直接对照 | 下一步和资源 |
|---|---|---|
| P0 官方 PTv3 原协议、普通参照 | 原作者复评 80.31、自训 80.62，都是十 TTA；自训 78.17 为训练期 5 cm 验证。B33 纯点的恒等评测使用另一权重。 | 在权重 SHA、帧顺序、完整分片、恒等增强、标签映射完全匹配时复用。现有原件中尚无自训 SHA 对应该单元。需要同协议比较再批准一次评测，已完成 50 轮的正式复现直接引用。 |
| P1-E `STAGE2-PT-01` / LitePT-S | PTv3 两轮 62.99 成果及 SHA 已归档。LitePT-S 作者源码可作同预算从零骨干对照，在真实 DITR 同环境配原生纯点，C-Fast 单独验 RGB。 | 先验 Torch/cu124、FlashAttention、spconv、torch-scatter 与 PointROPE，再核对是否可重用 `EXP-R02-B33-PTV3__b9_fresh_lidar` 的运行源码、有效步、帧顺序、期望权重和 TTA。未匹配时暂停该组，不自动重训 PTv3。合格后 Light 单训单评约 1.5–3 GPU 小时待测。 |
| P1-E VINO / B8 强骨干 | 随机、Stage1、Stage2 各配冻结同 Volt 的纯点与在线 RGB，CPU 合同已通过。Sonata/Concerto/Utonia 按各自随机/预训练同构方案和现有 B8 端点代码管理。 | VINO 环境单独安装并验证原始 panoptic、七通道法向和权重 SHA。先用一帧和 Batch 6 检查首次更新及严格加载。B8 需要各固定来源、许可证、点序、骨干与 CUDA ABI。现阶段授权范围为资格或项目配对评估准备。 |
| P2 `STAGE4-ARCH-CORE/MVP`、`STAGE2-C-TRANSFER`、`STAGE2-MISS-01` | A/B 已完成，C 传播为前视训练。Core/MVP 同条件无视图干预的 C 与 A、B 交互臂分别配对。缺图训练有同结构 C 对照。C0 冻结/联合、PMM-zero/PMM 是另一配对。 | Core/MVP/TTA/STF 的同训练节点可合并。先在有同权重条件时复用 A/B 评测，再选 clean/固定前视/none 三核心单元；全量分片 TTA 与单组恒等单独解释。C0 候选 SHA `3bff89c8…`，须核对权重留存和血缘。核实 STF 250 帧/原相机、KITTI 08 原点顺序和跨库共同标签。 |
| P2 r03/r04 | 合并定义 21 训、98 评。三套 L2 历史父臂有回执，实际代码和资产一致性待资格认定。r04 解码路由不依赖这些父臂。 | 先代表真实首步及真实有效机制梯度；匹配父权重和 TTA 后优先少量关键配对。场景边车缺失先同权重补评。r04 的局部像素、传播邻域和观测状态均有独立定义。 |
| P3 74 项冻结风险 | 旧 CSR 已确认数值失败。B23 Attention 两臂代表输入覆盖不足，其余四对首步通过仅覆盖所测输入。 | 等 `c17e194`完整证据或审查源码差异后逐任务复用、同权补评、补训。资格补跑用独立 run ID。原队列选择与结果仍按旧 ID 可查。 |

图像外部资源沿用 [固定下载、校验与独立环境](../../../PROPOSAL_RUNBOOK.md#增量资源与真实首步) 和 [AnyUp/Rein/DINOv3 等现有资源入口](../../../PROPOSAL_RUNBOOK.md#官方-freqfusion-与-rein-资源)。AnchorUp 及 FreqFusion 的窗口线性控制已完成，优先在匹配快照、检查点、六路和前视的情况下复用。AnyUp 的作者代码与权重、旧代理须分别登记；DINOv3 使用原授权且与等尺寸 DINOv2 比较；Rein 作者适配与 B4 项目简化适配器分别登记。实际未就绪项以资源预览为准。禁止用 ABI 未验的环境代替当前 DITR 环境。

### 尚需科研论证的候选

SSD 对应局部高分辨率、原始 RGB 与多层特征；ECF 可先看 B9 匹配 encoder/decode；CAF 先审 B15 的预测互补标签和 B18 的遮缺监督；DRE 先用已登记 C0、B-shared、C 残差及保护臂。以上是候选问题与已做工作的对应关系，待独立审查后决定是否新增。OPR 优先设计无需训练的标签混合与同权重分片诊断。[原点恢复口径](../../../PTV3_OFFICIAL_PARITY_AUDIT.md#原始点恢复与-opr-待确认诊断)

2026-12-03 r01 生效约束见[实验代码实施标准](../../../EXPERIMENT_IMPLEMENTATION_STANDARD.md)及[实施路线图](../../../CODE_IMPLEMENTATION_ROADMAP.md)。新建可比较训练固定 Batch 6，训练 Batch Size 专项暂停。下文命令按各路线的授权、数据与环境条件使用。

服务器执行须另获批准，使用独立检出及独立运行目录。当前 Phase 4 冻结任务继续执行。现有 Phase 5 训练控制器要求 `--after` 指向实际前序项目批次的终态回执，再按项目锁准入。评测效率专项的授权维护排空适用其自身流程。本计划不使用该专项的权限启动训练。 [复用及锁检查](../../../../pointcloud_lab/phase4_campaign.py#L737) · [PTv3 核验](../../../PTV3_OFFICIAL_PARITY_AUDIT.md)

## P0　基础可靠性

先在 GitHub 复核 DITR 已有 clean 结果。三者均使用自有 10 轮末轮权重、全相机、6,019 帧和一次几何增强。结果是已有正式服务器回执。确认初始化血缘、权重可读性、每帧点序及协议匹配后，才在后续主表中标作配对可复用。

| 任务 | mIoU | 尝试 / 成功 / AMP 跳步 | 处理 |
|---|---:|---:|---|
| `EXP-L1__screen_control_clean` | 82.58% | 46880 / 46861 / 19 | 保留 10 轮项目多模态锚点。 [评测回执](../../../../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_control_clean.json) · [训练回执](../../../../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__screen_control_train.json) |
| `EXP-L-RECOVERY__medium_gate_clean` | 82.52% | 46880 / 46861 / 19 | 保留 Gate 现有结果。 [评测回执](../../../../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_gate_clean.json) · [训练回执](../../../../records/server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/jobs/EXP-L-RECOVERY__medium_gate_train.json) |
| `EXP-L-RECOVERY__medium_center_select_clean` | 82.40% | 46880 / 46862 / 18 | 保留 Center Select 现有结果。 [评测回执](../../../../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_center_select_clean.json) · [训练回执](../../../../records/server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/jobs/EXP-L-RECOVERY__medium_center_select_train.json) |

这三个 clean 点估计未给出 Gate 或 Center Select 超过 Control 的证据。后续候选按匹配权重、预算、评测点集及缺模态或边界条件的实际结果选入。当前无需重复训练三组。已归档快照不是当前资源空闲证明。 [冻结结果索引](../../../../records/experiments/phase4_full_20261130_r01/README.md)

| 条目 | 直接对照与唯一主要变化 | 放行证据 |
|---|---|---|
| `STAGE1-DIAG-05` | 共用 Control、`valid_pool` 历史 CSR/当前 masked Max、`valid_both` 历史 CSR/当前 masked Max，共五臂。各方法内部只改变 masked Max 后端 | 记录相同首批样本及输入摘要。见证非空合法视觉与隔离的非法视觉。不接受只有前向成功或全部不可见的空验证。Control 和待放行的当前后端须有有限 loss、AMP unscale 后有限梯度、实际成功更新和可见/无效视觉隔离证据。历史 CSR 臂用于复现及定位，首次失败也作为对照结果如实保留。若唯一问题是覆盖不足或出现一次可解释 AMP 跳步，只为对应配对批准至多三次尝试，按首个成功更新及首个尝试分别记录。冻结两项失败及其阻塞关系留在冻结队列。 |
| `b9_fresh_lidar` 资格 | 固定 DITR 配置下的随机 PTv3，真实训练不接图像及教师。记录冻结源码 SHA、发布配置哈希、实际 split/token、原始点标签对齐 | 复用 legacy info 前先按审计数据清单验明身份。使用专用协议的 `real_ditr_smoke` 检查一个真实帧的标签、有限 loss、点主干梯度、语义头更新、严格重载和一次恢复后更新。RGB 扰动隔离已有 CPU 模拟证据。真实烟测通过才派发两轮，首个实际 Batch 6 的训练回执要核对初始权重为空、DINO 可训练参数为 0。 |

离线预览和获批后的真实冒烟入口如下。命令在独立 `/home/jovyan/zzx` 检出运行，沿用已经核准的服务端 Python 环境及路径配置。 `prior` 只是首个前序示例，后续使用实际前序正式终态批次。

~~~bash
suite=configs/training/phase5_heterogeneous_suite.json
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01

python -m pointcloud_lab.campaign --plan "$suite" --group STAGE1-DIAG-05 \
  --preview --preview-details
python -m pointcloud_lab.campaign --plan "$suite" --group STAGE2-PT-01 \
  --method b9_fresh_lidar --preview --preview-details

# 获批、前序终态且锁核验后，先执行以下独立任务之一，随后核查回执。
bash scripts/start_campaign.sh phase5_p0_first_update_r01 --plan "$suite" \
  --group STAGE1-DIAG-05 --after "$prior"
# 正式 Phase 5 控制器使用全局项目保护锁，真实冒烟在其释放后执行。
prior="$PWD/runs/phase5_p0_first_update_r01"
python -m pointcloud_lab.unified_runner --mode real_ditr_smoke \
  --paths configs/paths.local.json --protocol configs/training/phase5_pure_point_smoke.json \
  --method b9_fresh_lidar --gpu 0 --after "$prior" --out "$PWD/runs/phase5_ptv3_smoke_r01"
~~~

冒烟是资格检查，不是二轮结果。视觉数值风险另用 `STAGE1-DIAG-05-VISUAL` 的五组冻结/当前配对，沿用 74 项风险映射。若首步诊断有单个失败，先复核是否影响纯点路径。P0 诊断结果仅决定相关视觉机制是否进入 P2。 [有效池化现有手册](../../../PROPOSAL_RUNBOOK.md#视觉候选数值验证)

## P1　独立纯点云

复现作者公开 PTv3 基线时走 [Pointcept 官方独立方案](../../../PTV3_OFFICIAL_PARITY_AUDIT.md#官方复现执行方案)，用官方全局 Batch 12 和十组 TTA。本节的纯 PTv3/LitePT 继续作为项目内机制对照。

### 2 Epoch 初筛

- **目的**为验证真实流水线、端到端权重血缘和原点分割评测。首轮单独预览 `STAGE2-PT-01 --method b9_fresh_lidar`，只有 1 训、1 评。若官方 LitePT-S 固定源码、扩展 ABI 及真实算子预检都已就绪，可改为 `--method autonomy_lite_only`，自动加入 PTv3 直接对照。两臂都是随机初始化，只换点主干。
- **生效协议**为单卡 Batch 6、Seed 20261101、Workers 16 和 Prefetch 2 请求值、原生训练增强、AdamW 与 OneCycle。H800 间切换或者并行不改变 batch、LR、seed、数据及预算。两轮完整训练使用 6,019 帧原点单增强评测。采集全部采样分片。每轮在 28,130 帧时有 4,688 个尝试机会，两轮 9,376。
- **通过条件**为完成注册训练和评测、所有样本的来源与原点支持相符、`attempts = optimizer_updates + amp_skipped_steps`，更新/梯度和损失证据正常。保存末轮权重，严格重载，以相同 checkpoint 对同帧复核预测及 inverse。记录固定 16 类混淆矩阵、IoU/支持，以及全量 mIoU。每类指标必需有原始点支持记录。对权重已可恢复的短训，获批后可在独立短程测试检查同一协议的中断点续跑，核对下一批次、LR、scaler、成功更新计数和严格重载。80.3% 不是两轮放行阈值。

~~~bash
# prior 更新为符合入口要求的实际前序项目队列。独立 smoke 需完成并释放锁。
bash scripts/start_campaign.sh phase5_ptv3_2ep_r01 --plan "$suite" \
  --group STAGE2-PT-01 --method b9_fresh_lidar --after "$prior"
~~~

### 50 Epoch 充分训练

两轮验收并另获批准后，从新随机初始化建立 50 轮 OneCycle，保持单卡 Batch 6、Seed 20261101 和同样数据增强。两轮 checkpoint 只保留作为短训证据，50 轮的中断只恢复本次 50 轮任务的断点。以 28,130 帧估算 234,400 次尝试，使用实际成功更新数解释训练预算。

| 情况 | 运行方式 | 验证登记 |
|---|---|---|
| LitePT-S 已通过预检、两臂短训齐全 | 预览 `STAGE2-PT-01-FULL --method autonomy_lite_only`，2 训 2 评，经同一控制器分别给两张 H800 各一项 | 两臂末轮分别做等协议的完整 val，唯一主要变量是点主干 |
| LitePT-S 资源仍缺 | 按下方方式生成仅含 `STAGE2-PT-01-FULL-PTV3` 的独立计划。保留原有完整配对定义 | 1 训 1 评，建立项目锚点。日后要配对时先检查其训练与评测协议是否严格匹配，匹配时复用，确认不了才安排独立且明确的新臂 |
| 需要十组尺度/翻转评测 | 固定同一个末轮权重。独立输出目录使用私有评测配置副本，只替换 `data.test.test_cfg.aug_transform` 为官方十组。先在小帧集检查生效配置、`test_aug_count=10`、分片、原点逆映射及混淆矩阵，经原项目锁保护后再评全量 | 记录所用基础配置与改动哈希、PTv3 权重 SHA、数据及点序。保留原项目单增强锚点。用十组 TTA 比较两臂时必须用相同十组，CPU 预览不能证明 GPU 数值等价 |

默认评测继承 DITR 归档的一组零角旋转。此配置可作为完整原点单增强项目基准。50 轮如果采用显式十组 TTA，也应单列成绩，避免和一组增强的线上锚点混写。若两个协议间只对比 TTA，直接复用相同权重，不训练新模型。因现有控制器的 `--paths` 将同一配置同时传给训练和评测，单独批准的十组复评以评测专用路径配置副本连接既有终态训练目录，随调度使用受同等全局锁保护的独立评测步骤。不得替换或覆盖 DITR 配置。

~~~bash
# 只有在选择单臂 50 轮时，才在独立检出生成配置。此段不派发 GPU。
mkdir -p runs/_plans
solo="$PWD/runs/_plans/phase5_ptv3_50ep_r01.json"
python -m scripts.prepare_ptv3 --out "$solo"
python -m pointcloud_lab.campaign --plan "$solo" --group STAGE2-PT-01-FULL-PTV3 \
  --method b9_fresh_lidar --preview --preview-details

# 预览确认 50 轮 1 训 1 评，单独授权后指向最新已终态的前序队列。
bash scripts/start_campaign.sh phase5_ptv3_50ep_r01 --plan "$solo" \
  --group STAGE2-PT-01-FULL-PTV3 --method b9_fresh_lidar --after "$prior"
~~~

配对 50 轮选择 `--plan "$suite" --group STAGE2-PT-01-FULL --method autonomy_lite_only`。首批只使用 20261101。官方 80.3% 仅为外部参照，按 [可比条件](../../../PTV3_OFFICIAL_PARITY_AUDIT.md#数据资格与官方-803-的使用范围) 标记。

## P2　融合与自主架构

P2 从 P0 的真实首步和 P1 的独立基线资格取得放行证据。先前已有的匹配短训、缺图评测和足以判定的单机制结果应先复用。两轮资格通过后，独立的 P2 实验可在同一控制器按已满足依赖并行，不以五十轮训练完成为前置条件。两轮与五十轮新增训练均按 Batch 6 登记。按以下顺序提交少量配对。每轮复核后再批准后续。

| 次序 | 待选实验 | 直接配对、权重与选择条件 |
|---|---|---|
| 1 | A1 稀疏同步，`STAGE1-A-SYNC --method autonomy_a_sync` | 先查 `STAGE1-DIAG-04` 同权重 A0/A1 对 CPE、梯度、逆索引和严格加载的证据，必要时补真实诊断。之后 `control ↔ autonomy_a_sync` 使用同一兼容 DITR 初始权重及相同 2 轮协议，唯一主要变化是稀疏特征同步。历史十轮 clean 分数用于背景。 |
| 2 | `STAGE2-FUS-01 --method autonomy_b_oneway` | 先比 `autonomy_b_shared ↔ autonomy_b_oneway`，两臂采用等预算的项目随机点初始化协议，只改变交互方向。如果真实回执支持，再以 single-direction 为直接对照测试 bidirectional。已有 shared/oneway 的匹配结果复用。梯度隔离和辅助监督仍各自单列。 |
| 3 | `STAGE4-ARCH-CORE`，然后按需补 `STAGE4-ARCH-MVP` | CORE 的四臂是同预算随机点初始化的 A、B、C、C-Fast。A 使用 `autonomy_a_fresh` 与第 1 步继承初始化分开登记。B 用已验证的单方向对照筛选双向。C 验证纯点输出及可选视觉修正，要求同权重零有效视觉路径与独立点头一致。C-Fast 与 C 公平比较时只更换 LitePT-S 点主干。未通过 LitePT 原件/CUDA 资格时用 `--method autonomy_c` 只选 A/C 或另选 B 的配对。 |
| 4 | 竞争候选组合 | CORE 与 MVP 的共同 4 训、20 评完全复用。只在已完成的单机制配对中选择有实际比较证据的候选，以相同 direct control、seed、训练预算及原点协议先做小规模组合。附加辅助头、梯度保护、图像缺失训练作为独立增量。 |

A/B/C 的训练路径不同，ARCH 组给出架构竞争结果，单机制归因以各自配对为依据。优先从共享控制、单向、双向、零视觉 / 有视觉残差等有可追踪作用链的比较入手。clean 之外另看原始点集上的缺模态、覆盖分层及按类代价。当前不指定最终架构。 [原矩阵](../../../EXPERIMENT_MATRIX.md) · [Phase 5 阶段定义](../../../../configs/training/phase5_heterogeneous_suite.json)

## GPU 0/1 与恢复

- 所有任务都留在同一已获批准的项目队列或经过同一锁约束的预检入口。控制器同时占项目保护锁并对各物理 GPU 独占派发，限定 0/1，每卡至多 1 个训练或评测。当前正式任务自然结束，前序终态和锁检查后才从独立检出启动。GPU 资格检查只限 0、1。
- P0 的五个诊断中两卡可先领 Control 与第一项新后端诊断，完成就领取下一就绪臂。独立真实冒烟使用 1 卡且很短，避免单独启动第二控制器与前一批次竞争。P1 对照齐备时两卡分别执行 PTv3、LitePT。只剩 PTv3 时其评测依赖训练，空闲卡可由**同一获批控制器**领取无依赖且已放行的项目任务。没有合格就绪任务时空闲，避免自动开启 P2。P2 A0/A1、B 的共享/单向、A/C 分批由两卡各执行一臂，训练结束后动态领取依赖满足的评测。计划中卡号可以互换，实际以派发记录为准。
- 记录 `queue.json` 中的 `resources.dispatches`、`progress.json`、各任务 `provenance.json`、`summary.json`、训练 `trajectory.jsonl`、评测 `runtime.json` 及运行 stdout。至少取物理 GPU、候选与并行任务、起止/终态、实际加载资源、峰值显存、秒/step、训练帧/s 与采样点/s、评测原点数和墙钟、成功及跳步。原样保留失败和阻塞记录。混合并行期间关注共享 CPU、内存和 I/O。之后若比较速度，再用相同批量和协议配对换卡，保留单卡参考。
- 中断用 `bash scripts/resume_campaign.sh <run_id>` 读取原运行快照，接管存活进程和可恢复的同协议断点。确认 `model_resume.pth` 与末轮 `model_last.pth` 的用途、哈希及落盘状态。不要用同 ID 创建第二个控制器或把两轮 checkpoint 接成五十轮。所有运行文件保存在 `/home/jovyan/zzx` 内独立目录。 [项目运行恢复](../../../CAMPAIGN_RUNBOOK.md)

## 本批新增训练和评测入口

以下启动示例均在已获批准、实际前序队列终态后执行。各任务独立 ID、独立输出。相同协议只复用现有已完成权重与回执。

### 独立数值诊断及后续补跑

`STAGE1-DIAG-05` 保留有效池化五臂。 `STAGE1-DIAG-05-VISUAL` 保留 B12 Dynamic、B13 Min Pool 3×3、B14 Semantic Only 和 B23 两组的冻结/当前十臂。最新已归档快照的 74 项风险行离线复查仍全为 pending。该快照不是服务器当前状态。两套诊断的真实回执应各自收集。首步配对不能覆盖所有旧任务输入，不自动重跑既有节点。 [74 项映射](../../../../records/analyses/phase4_invalid_visual_risk_20261203.md)

~~~bash
python -m scripts.check_visual_risk_queue --queue "$prior/queue.json"
python -m pointcloud_lab.campaign --plan "$suite" --group STAGE1-DIAG-05 \
  --group STAGE1-DIAG-05-VISUAL --preview --preview-details
bash scripts/start_campaign.sh phase5_visual_numeric_r01 --plan "$suite" \
  --group STAGE1-DIAG-05-VISUAL --after "$prior"
# 若回执证实当前候选修复且对应历史训练不可复用，预览新批次的直接对照。
python -m pointcloud_lab.campaign --plan configs/training/phase4_b1_b25_suite.json \
  --group EXP-B-POINT --method b12_dynamic --preview --preview-details
~~~

旧/新真实首步需比较 batch 指纹、固定初始权重、有限性边界、非零梯度及 AMP 有效更新。若旧 checkpoint 干净可读，优先以同权重补评。若需比较冻结和当前推理，使用两个独立、经过核验的源码目录和同权重、点集、TTA；运行目录分别保存。若存在首损、梯度或权重污染，只提交受影响候选最短同初始化对照和必要评测。执行旧分支评测也须按项目锁准入。

### C0 冻结与联合微调

现有 `STAGE2-C-TRANSFER` 的两个候选共享一个完成的 `STAGE2-PT-01` 纯 PTv3 父训练。唯一主要变量是点主干及其头冻结或共同微调。先完成本版两轮实际训练并保留受保护的终态权重与 `point_source.json`。只凭旧权重文件或没有生效协议的元数据无法证明比较匹配。五十轮父权重只有另立预算匹配方案后才可比较。

在独立检出忽略提交的 `configs/paths.local.json` 设置 `autonomy_c0_pt_run` 为原始 `<run>/jobs/STAGE2-PT-01__b9_fresh_lidar_train` 的绝对目录。预检验证父队列 ID、实际完成状态、原始数据索引/配置、源版本、种子、预算、无图像随机初始化、实际有效次数及最终权重 SHA。正式父摘要绑定到新队列，两臂加载同一原件并严格核对参数键及形状。中断恢复时从本臂断点恢复及读取已绑定的父身份。

~~~bash
python -m pointcloud_lab.point_lineage --paths configs/paths.local.json
python -m pointcloud_lab.campaign --paths configs/paths.local.json --plan "$suite" \
  --group STAGE2-C-TRANSFER --preview --preview-details
bash scripts/start_campaign.sh phase5_c0_transfer_r01 --plan "$suite" \
  --group STAGE2-C-TRANSFER --after "$prior"
~~~

### B28 真实分割头特征回放

`EXP-B28-FEATURE` 在两个固定按时间排序的完整场景内，分别对零路和六路相机运行。每个条件在同一个固定 DITR checkpoint 上直接比较原模型与因果历史特征两路预测。唯一变化是原生语义头处的点特征在空间命中时换成过去观测。竞争假设是静态背景能保留可用信息，也可能因错误对应引入新误差。保留完整体素分片，只使用恒等几何增强。仅在帧全部分片结束后写入当帧有限的本地特征，基于模型置信度和预测动态类别过滤，跨场景清空，使用相同原点集报告命中、变化点及混淆矩阵。

这一版执行真实 DITR 点特征和语义头，仍完整计算骨干。可验证特征复用是否改善或损害预测，暂不能用作跳算或速度结论。初次固定两场景，小评测中断重新用新 ID，既有分数记忆的续跑路径继续保留。

~~~bash
b28=configs/training/phase5_b28_suite.json
python -m pointcloud_lab.campaign --plan "$b28" --group EXP-B28-FEATURE --preview --preview-details
bash scripts/start_campaign.sh phase5_b28_features_r01 --plan "$b28" \
  --group EXP-B28-FEATURE --after "$prior"
~~~

### 独立 RGB 像素分割

`pointcloud_lab.image_segmentation` 接通原生 RGB 与像素标签的训练、严格重载及原始像素评测。第一组只改变 2D 头是否使用冻结 DINOv2-S/14 的局部图像特征，`pixel_prior` 学习同类别的常数像素先验，与 `dino_linear` 用同 split、seed、标签、训练更新和评测指标。若固定图像特征提供空间定位信息，原像素 mIoU 和逐类指标应优于先验。保留可能的稀有类及边界负例。该阶段尚无登记的原生 16 类 2D mask 数据集。本地合成测试只验证代码，不冒充 nuScenes 相机语义标注。也不使用 LiDAR 投影伪装成原生 2D 标签。

`--manifest` 使用 JSON 对象，`annotation` 为 `native_dense`，`classes` 为 `pointcloud_lab.metrics.CLASS_NAMES` 的 16 类顺序。`train` 和 `val` 各为含 `id`、`scene`、`image`、`mask` 的数组，场景独立。图像和单通道类别 PNG 路径相对于 `--data-root`，标签 0–15，255 代表 ignore。用 224×224 输入训练，验证将 logits 恢复至原 mask 尺寸。使用现有 `dinov2_s14_weight` 原件。保存末轮头、最近完整 epoch 的优化器与采样器断点、标注与编码器哈希、支撑数和混淆矩阵。中断后用同一训练命令、输出和协议加 `--resume`。此 2D 基线独立执行，当前使用单任务项目锁。

~~~bash
image_root=/home/jovyan/zzx/pointcloud_image_labels
manifest="$image_root/manifest.json"
python -m pointcloud_lab.image_segmentation train --data-root "$image_root" --manifest "$manifest" \
  --method dino_linear --preview
# 两臂各用独立输出，顺序等待已登记的前序任务。预算默认 2 轮、Batch 6。
for method in pixel_prior dino_linear; do
  python -m pointcloud_lab.image_segmentation train --data-root "$image_root" --manifest "$manifest" \
    --method "$method" --gpu 0 --after "$prior" --out "$PWD/runs/phase5_rgb_${method}_r01" || break
  prior="$PWD/runs/phase5_rgb_${method}_r01"
done
# 对 dino_linear 既有权重单独做严格重载复评。
train="$PWD/runs/phase5_rgb_dino_linear_r01"
python -m pointcloud_lab.image_segmentation evaluate --data-root "$image_root" --manifest "$manifest" \
  --method dino_linear --gpu 0 --after "$train" --checkpoint "$train/head_last.pth" \
  --out "$PWD/runs/phase5_rgb_dino_linear_reload_r01"
~~~

## 本地验证与待验收

| 离线预览 | 已验证展开 |
|---|---|
| `STAGE1-DIAG-05` | 5 个 GPU 诊断节点，每臂默认仅做首次尝试 |
| `STAGE2-PT-01 --method b9_fresh_lidar` | 2 Epoch，1 训 1 评，point_only 评测有明确训练依赖，单增强 |
| 原 `STAGE2-PT-01-FULL` | 单臂被现有配对资格拒绝。按 LitePT 臂选择时静态 2 训 2 评，资源可用性留待运行前核验 |
| 建议的 `STAGE2-PT-01-FULL-PTV3` | 50 Epoch，1 训 1 评，评测继承路径配置。示例仅在本地展开，未加入项目默认队列 |
| `STAGE1-A-SYNC --method autonomy_a_sync` 与 `STAGE2-FUS-01 --method autonomy_b_oneway` | 各 2 训 10 评 |
| `STAGE4-ARCH-CORE` | 4 训 20 评，含资源就绪后的 C-Fast |

本批最终 Windows CPU 全量回归 276 通过、8 跳过。新增 12 例均通过，包括真实 CLI 的无 GPU 协议预览、纯点随机状态恢复、C0 不匹配拒绝、B28 因果回放、2D 断点及原像素指标和 LitePT 校验。

前次审计的四套定位用 CPU 测试（`test_autonomous`、`test_phase5_behavior`、`test_competitive`、`test_training`）共 36 项，35 通过、1 项因其指定的独立冻结源码 fixture 目录缺失而跳过。另跑 `pointcloud_lab.unified_runner --mode mock_ditr_e2e --method b9_fresh_lidar` 通过，观察到点主干非零梯度、语义头更新、RGB 扰动无差异和严格重载一致。这些是模块、调度和模拟梯度证据。正式执行仍需用户批准，真实 CUDA、实际资产身份、恢复、十组 TTA 及 2/50 轮结果待真实回执。
