# 实验代码实施路线图

2026-12-03 r01 以 `3efd466a7484d3016c9fdb203aed752daebd48bb` 为开发基准。新训练固定 Batch 6、共同 seed 20261101，匹配划分、轮数、优化器、学习率策略与预算。真实运行另行审核。获批后优先 GPU 0、1 各执行一项独立实验。 [覆盖报告](CODE_COVERAGE_AUDIT.md) · [实施标准](EXPERIMENT_IMPLEMENTATION_STANDARD.md) · [逐 ID 索引](../records/analyses/experiment_code_coverage.csv)

## r01 实施顺序

| 优先级 | 交付和下一道验证 |
|---|---|
| P0 | 已接相机布局、投影校验与 CPU 回归，更新覆盖审计与统一标准。获批后先验证 nuScenes 旧六路、KITTI 原生单路、STF 原生左路各一帧完整链路，再独立核对有效池化和无效视觉的真实首步。 |
| P1 | 先验证纯 PTv3 随机初始化、真实训练恢复与原点评测。LitePT-S 单列扩展 ABI 验收。候选按下列顺序复用冻结 DINO、纯点和 DITR 对照，优先测试完整可匹配的单机制。 |
| P2 | 根据首批证据补齐选定候选的训练和评测。现有控制器可编排已具备入口的实验。统一新队列、结果汇总和论文消融表在明确选中对照与回执格式后接入。 |

## P1 图像分支

共用原始 DITR 冻结 DINOv2-L、原点主干、投影、注入和全量原点评测。图像提取与视觉点查询独立配对。真实运行使用单卡每臂。

| 顺序与状态 | 原方法、适配及代码 | 直接对照、资源与风险 |
|---|---|---|
| 1. B2/B32 等权抽层 · E | DINOv2 以自监督训练得到可迁移的 patch 表征。DITR 将冻结特征投影并注入点网络。复用 `unimodal.install_layers` 的 `b32_visual_equal`，沿用同一个 DINOv2-L，唯一变化为末层改成已登记的层均值。已有模块和 `STAGE2-IMG-03`／`EXP-UNI-1`，无需新骨干或新头。 [DINOv2 原文](https://arxiv.org/abs/2304.07193) · [DITR 原文](https://openreview.net/pdf?id=jrKH9CL2Tb) | 首比 `control` 末层，进一步的 `b2_multilayer` 对比等权。沿用两轮及同样的 clean、前视和低覆盖原点评测。复用 DITR 权重和 DINOv2-L，记录多层暂存、运行时间和小物体／边界收益。浅层纹理可能放大错投影。 |
| 2. C33/P223 AnchorUp · C | AnchorUp 用经典插值提供平滑先验，以 RGB 引导的局部注意力和单标量混合补细节。项目先固定 DINOv2-L 和输入尺寸，借 `autonomous.query_tokens` 的稠密 2× 接口加入独立 AnchorUp 适配、权重校验和投影坐标一致性测试。属图像到点云传递。 [AnchorUp 预印本](https://arxiv.org/abs/2611.24296) · [作者权重](https://github.com/KotaroHorikawa/AnchorUp#pretrained-weights) | 同一采样器的稠密双线性为直接控制，原 DITR 与已有 AnyUp/NAF 为竞争参照。先单帧确认固定权重、通道和网格，再训练匹配的两轮融合头，报告逐类／边界、延迟和显存。作者在 DINOv3 上训练的权重迁移到 DINOv2-L 需验，平面补细节可能跨深度边界。 |

局部特征增强复用 IMG-02 的稀疏／稠密查询，频率方案复用 B3 的代理及作者 FreqFusion 配对，轻量适配复用 B4，替换骨干复用 IMG-01 的 DINOv2-g／DINOv3-L 固定接口。优先取得上述两个单因素的证据。独立 RGB 像素先验／线性头 `image_segmentation` 等原生标签和 S/14 权重齐备，作为独立 2D 问题。 [FreqFusion 作者实现](https://github.com/Linwei-Chen/FreqFusion) · [独立 RGB 协议](NEXT_PHASE_EXECUTION_PLAN.md#独立-rgb-像素分割)

## P1 点云分支

统一单帧 XYZI、纯点语义头与原点验证协议。用项目从零 `b9_fresh_lidar` 做直接锚点。共享每臂一张卡、Batch 6 和相同有效预算。

| 顺序与状态 | 原方法、适配及代码 | 直接对照、资源与风险 |
|---|---|---|
| 1. P159 LitePT-S · D | LitePT 用高分辨率浅层卷积抽几何、低分辨率深层注意力做上下文，并用 PointROPE 编码位置。`point_backbones.load_litept` 已接独立作者骨干，`autonomy_lite_only` 保留纯点输入和同任务输出，随机初始化。无需新增结构或用作者分割权重。 [LitePT CVPR 2026 原文](https://openaccess.thecvf.com/content/CVPR2026/papers/Yue_LitePT_Lighter_Yet_Stronger_Point_Transformer_CVPR_2026_paper.pdf) | `STAGE2-PT-01` 同预算对比 PTv3，先两轮再决定 50 轮。固定标签与 TTA，测距离／稀疏度、延迟和显存。两臂在同类 GPU 独立运行，计时用同设备口径。LitePT 的 Torch ABI 和小目标损失是主要待验项。 |
| 2. B34 纯点边界对比 · B | CBL 在多尺度语义邻域拉近同类、拉远异类。项目已有 `unimodal.boundary_contrast` 和在 DITR 上的训练臂。将该 loss 接到纯点解码后、语义头前的同一组点特征，保留 `b9_fresh_lidar` 编解码、体素化和 head。新增纯点方法注册、训练配对、遮罩与恢复测试。 [CBL CVPR 原文](https://openaccess.thecvf.com/content/CVPR2022/papers/Tang_Contrastive_Boundary_Learning_for_Point_Cloud_Segmentation_CVPR_2022_paper.pdf) | 唯一变量为 loss 权重从零到固定非零。先两轮，比较固定边界、距离、薄结构和总体；B30 固定 K 传播保留独立竞争方案。邻域内存随点数和 K 增长，单卡先测峰值及点稀缺时的有效支持。 |

已登记的 B6 几何邻域、B27 区域、B30 边界门、B31/B37 多尺度原型及 B33 点细节可复用现成模块。当前不少对应臂从 DITR 路径取特征或视觉有效性，借用时需显式接纯点入口并登记新身份。点属性与编码器消融留在 PT-02、PT-POOL 的对应分支。 [原 PTv3 CVPR 配置依据](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Point_Transformer_V3_Simpler_Faster_Stronger_CVPR_2024_paper.html) · [纯点核验](PTV3_OFFICIAL_PARITY_AUDIT.md)

## P1 融合分支

保留 DITR 注入对照以及独立纯点下界，先验证各机制在单独启用时的作用。记录 clean、原生前视或受控只前视、全缺图，以及本机制相关的对齐或暗化条件。

| 顺序与状态 | 原方法、适配及代码 | 直接对照、资源与风险 |
|---|---|---|
| 1. B17 真实 3D→2D→3D 交互 · E | U2MKD 用双向特征融合补视野外图像证据，并用单模态教师向融合模型传知识。项目先复用 `quality_missing.TrueBidirectionalInteraction` 和 `phase4_multimodal` 的点到 token 聚合与回读，只开启真实的点到图信息流，维持无图点云路径。Plan B 的末端双专家另测。 [U2MKD TPAMI 原文](https://doi.org/10.1109/TPAMI.2024.3451658) | `b17_bidirectional` 对 `b17_oneway_matched`，配置为 `b15_b25_quality_missing_2ep.json`，两轮、同容量、同投影。先核现有 `EXP-B-QUALITY` 回执再决定是否需新配对。看遮挡边界和错投影对→错，记录额外 token 归约、显存和时延。 |
| 2. B15 条件质量 · E | QMF 用样本级预测不确定性调整模态权重。CoRiM 以不确定性与预测冲突定义风险并以 Frank–Wolfe 优化权重。项目先复用 `DynamicEvidentialFusion`，比较同暗化训练下的动态和静态证据门，保留有效图像遮罩。作者 CoRiM 迭代优化另属待开发。 [QMF ICML 原文](https://proceedings.mlr.press/v202/zhang23ar.html) · [CoRiM CVPR 2026 原文](https://openaccess.thecvf.com/content/CVPR2026/papers/Zou_CoRiM_Conflict-driven_Risk_Minimization_for_Dynamic_Multimodal_Fusion_CVPR_2026_paper.pdf) | `STAGE2-QUAL-01` 的 `b15_dynamic_evidential` 对 `b15_static_evidential_dark`，沿用匹配十轮，另报告历史简单 `gate`。单卡测 clean、暗化、前视、无图的原点 mIoU、校准及代价。合成暗化可能让门学会退化标签，STF 天气只能在单列协议验证。 |
| 3. C36/P234 PMM 缺图目标 · C | FuseAdapt 冻结共享视觉模型，使用私有低秩适配和交互残差。训练时在缺失输入下预测完整输入教师的潜特征。先复用 `autonomous.install_autonomous` 与 `STAGE2-MISS-01`，新增训练期轻量预测头及停止梯度的完整输入教师目标，只用有参考投影的点监督。部署继续使用同一纯点兜底。 [FuseAdapt 原文](https://arxiv.org/abs/2610.21779) | 固定 Plan C、训练缺图抽样、头容量与优化预算，匹配 PMM 权重零／非零。先两轮，报告 clean 与 6/3/1/0 路、固定盲区、额外教师显存和 DINO 调用。教师对遮挡和错投影的误差可能被蒸馏，首次只评估已核定的对应。 |

视角聚合优先复用 B23 有效均值与 `STAGE2-VIEW-01`。多尺度注入复用 D0 阶段诊断及现有训练臂。组合前固定相机布局与投影条件，防止把覆盖、对齐或主干差异归因为融合。

## 本批实现与放行顺序

| 入口 | 当前交付 | 仍待 |
|---|---|---|
| PTv3 / LitePT-S | 专用冒烟协议检查与独立 50 轮生成器。真实冒烟用正式训练断点序列化路径，CPU 中断续步结果一致 | 真单帧 CUDA、正式两轮。50 轮另行放行，其他独立对照可在两轮资格后并行 |
| 数值诊断 | 5 个池化首步、10 个无效视觉首步和冻结回执 74 项映射均离线复核 | 真实 batch、AMP 梯度隔离与必要的匹配补评或短训 |
| C0 | 两臂共用可追踪匹配父任务，核对原件摘要、数据身份与训练预算 | 生产本版两轮父回执，再跑真实冻结/联合微调 |
| B28 | 新增原生 DITR 语义头因果特征回放，独立队列与 CPU 回归 | 真实两场景、0/6 路；稀疏计算跳过另做实验 |
| 2D RGB | 独立训练和原像素评测、像素先验直接对照、严格头加载 | 提供原生像素标签和 S/14 权重；先检查同场景泄漏与真实 CUDA |

[准确命令和回执要求](NEXT_PHASE_EXECUTION_PLAN.md#本批新增训练和评测入口) · [LitePT-S 版本与下载](PROPOSAL_RUNBOOK.md#litept-算子检查与真实单帧冒烟)

## P0 先用已接通的对照

| 范围 | 现有入口与可直接使用的条件 | 需核验的成果 |
|---|---|---|
| Phase 4 已登记待执行节点 | 原冻结控制器及原预算照常。已有十轮、缺图和固定权重诊断按匹配协议复用 | `runtime_status` 是回执快照。两失败四阻塞按原状态登记，不用开发版补写冻结状态 |
| 有效池化和无效视觉数值 | `STAGE1-DIAG-05` 的五臂与 `STAGE1-DIAG-05-VISUAL` 十臂均已接通，独立窗口选取明确对照 | 同输入指纹、原方法/修复方法的第一次真实前反向、有限梯度、实际 AMP 更新、分层遮罩。 `valid_both` 的即时无效残差与投影 BN 整层隔离分别报 |
| 从零纯点 | `STAGE2-PT-01 --method b9_fresh_lidar` 可在共享项目数据和 CUDA 就绪后独立验证。与官方 LitePT-S 完整配对需要 B 类资源 | 统一 seed 20261101、Batch 6、划分、点增强、原始点序。两轮初筛用单几何增强的完整分片，50 轮候选保留同协议原点评测，十组 TTA 用单独配置验证 |
| 已有 A/B/C 局部架构或 C0 | A1 稀疏同步、B 的等容量方向控制、C 的随机初始化末端点头/视觉残差都可在环境具备时盘点。先用现成权重或同预算新行 | 不把 A1 单因素算成整套 A Full。C0 转移走下面的血缘检查，C-Fast 与 C 用同融合规则 |
| 同权重诊断及复用 | D0/D2/D3/D4、HET-D0/D2、普通覆盖、校准和分数时序重用对应 CPU 或原权重评测流程 | 同一 token、初始化、视角、TTA 和指标才复用。冻结一份训练的多种测试条件只做新增必要评测 |
| 独立评测效率 | 正式授权排空后可用 `eval_study` 的原生 B1、流式、图像传输和通过合同的 DINO 路。Linux 下旧锁、项目锁和各卡锁共同准入 | 200 帧逐点相等，GPU 交换，候选才升至 6019 帧。真实加速、Linux 继承锁和 GPU 行为仍待证 |

以下是只读预览示例，在独立检出执行。它们只展开配置。

~~~bash
python -m pointcloud_lab.campaign --plan configs/training/phase5_heterogeneous_suite.json --group STAGE1-DIAG-05 --preview --preview-details
python -m pointcloud_lab.campaign --plan configs/training/phase5_heterogeneous_suite.json --group STAGE2-PT-01 --method b9_fresh_lidar --preview --preview-details
python -m pointcloud_lab.eval_study preview
~~~

实际执行条件与维护授权见原手册。 [Phase 5](PROPOSAL_RUNBOOK.md) · [评测效率](EVAL_STUDY_RUNBOOK.md) · [已暂停的训练 Batch Size 专项](BATCH_STUDY_RUNBOOK.md)

## P0 代码完整但需要补强的证据门

| 优先顺序 | 影响的 ID | 已定位入口 | 后续实现或核验 |
|---|---|---|---|
| 1 | `STAGE1-DIAG-05`、`STAGE1-DIAG-05-VISUAL` | `first_update.trace_first_forward`、`visual_numeric`、`validity.masked_visual_max`、`phase4_sampling.CorrespondenceAssignment` | 复用现成入口。先验同输入和有限性，再定位 GPU 失败边界及真实梯度。只在新输出保留回执 |
| 2 | `STAGE2-C-TRANSFER`、Plan C 的冻结／转移 | `phase4_campaign.het_variants`、`autonomous.load_c0` | 外置父 ID、合同、预算、权重摘要与严格加载已接通。先完成实际两轮锚点和两臂 CUDA；同队列父节点绑定另按科研需要实现 |
| 3 | 六个评测条件的 Fragment/Multi-frame 臂 | `eval_study_worker.verify_batch_contract`、`evaluate.main`、固定上游 Point 序列化及 SerializedPooling | 保留现有拒绝门。只有能按分片复现各级排列及注意力合同才接真 B>1。先对照单增强与完整 TTA 的原始点和混淆矩阵，保持每分片随机序列化，而后测性能 |
| 4 | `STAGE2-CORR-01`、`b12_dynamic`、`p_calib_se3` | `phase4_sampling`、`extrinsic_calibration.CameraCalibrator`、`proposal_metrics.stream_extrinsic_scores` | 合成外参扰动已有控制，先收真 CUDA 梯度和任务分层。有真值的车辆外参漂移另登记，不套用合成结论 |

[首步与视觉数值实现](../pointcloud_lab/first_update.py) · [C0 入口](../pointcloud_lab/autonomous.py#L225) · [批量评测守卫](../pointcloud_lab/eval_study_worker.py)

## P1 外部资源补齐后可用的 D 类路线

| 资源与对应组 | 已有代码可复用 | 准备顺序和独立比较 |
|---|---|---|
| LitePT-S，PT-01/02、C-Fast、EFF-5 | `point_backbones.load_litept`、`unified_runner` 单帧、(b9) 纯点数据路径 | 固定作者源码及 FlashAttention/spconv/PointROPE ABI。验证原始点映射、标签、失败重载。50 轮配对等两臂短训与实际更新匹配 |
| Pointcept Sonata/Concerto/Utonia，POINT-FM | `point_foundation.pointcept_api`、`PointProbeBackbone`、`prepare_point_probe` | 固定作者版本、同结构随机探针与预训练权重。单独验证 Python/Torch ≥2.10 和 Triton 路，保留活动训练环境 |
| DINOv3-L / DINOv2-g，VFM、IMG-01 | `image_branch.load_dinov3`、`autonomous.load_vision_backbone` | 先核授权和权重来源、输入 patch/对齐和完整真一帧。INSID3 或 C-RADIOv4 另开设计，不把它归给相同视觉替换 |
| AnyUp、DiveUp、S14 三项、NAF，B1/EFF-2 | `image_branch.load_anyup`、`official_upsamplers.install_small_upsampling`、`autonomous.query_tokens` | 已接接口复用，补权重及目标 NATTEN/ABI。同输入分辨率/同 VFM 栅格独立计时 |
| FreqFusion、Rein，B3/B4 和 IMG-03 | `image_branch.load_freqfusion`、`install_official_rein` | 分辨官方算法和本项目视觉代理。CARAFE CUDA 正反向与实际注入位置独立回执 |
| SemanticSTF、SemanticKITTI | `semanticstf.validation_tokens`、`proposal_metrics.stream_semanticstf`、`semantic_kitti_benchmark.main` | 任意子集与正式 250 帧、共同九类和原生 19 类分开。KITTI 先核原生标定、前图、兼容权重和统一点集，真实天气不替代受控退化 |
| 跟踪与历史预测，B22/OVERLAP | `tracked_motion.read_tracking`、`ordered_memory.evaluate`、`run_diagnostics.overlap_gain` | 使用已有匹配预测和可审计的因果跟踪，先不做重复训练。检查逐帧来源、轮数和 TTA，几何覆盖与实际分割分列 |

[固定版本及文件清单](research/autonomous_baseline_202612/13_execution_and_resources_20261202.md) · [资源审读脚本](../scripts/audit_frozen_resources.py)

## P2 新实现按独立问题递进

| 缺口 | 可复用底座 | 可审计的最小增量 |
|---|---|---|
| 独立图像训练和评测 | `image_branch.py`、`unimodal.py`、已有原生 VFM 加载 | 原生像素首个头、训练/评测已接通。提供原生标签后先测像素先验配对。稀疏投影作为后续独立输入来源另配对 |
| 真时序特征缓存和有序训练（B21/B28/B36、STAGE7） | `phase4_data.PastFrameReader`、`ordered_memory`、`temporal_memory.CausalSpatialCache` | 已接 B28 有序、同权重的语义头特征回放与无缓存对照。根据真实命中和精度再判断可跳算位置。B21/B36 有序训练和跨 TTA 特征复用待实现 |
| 作者几何、蒸馏和质量机制（C07–C26、C27–C42、P201–P248） | `phase4_sampling`、`phase4_multimodal`、`propagation`，独立点结构和已登记控制 | 原作资源固定后先做一个机制。例：多层教师先固定学生和监督点。区域传播先比同 K/无边界。PMM 先固定缺失抽样。双曲/置信拆两臂。作者方案、项目代理、扩展组合各有独立 ID |
| 原生 Waymo、ScanNet200/++ 与多库联合（STAGE5） | SemanticKITTI 原生 19 类适配、`sensor_profile`、`het_coverage` 固定分层 | 先实现和验证独立库标签、传感器内外参、点序、划分及图像尺寸合同，再接训练/流式评测。共同标签映射、各域 head/Norm、混合预算每次只改一项 |
| STAGE2-DATA-01、STAGE3、STAGE6、STAGE7 | 已接采样、缺失、原始点指标和时序诊断 | 先登记安装函数与正负配对，分别加同步增强、组合交互、真实腐蚀或 TTT。后续独立种子须由匹配证据和用户授权触发。保留候选的独立价值 |

架构选择继续以同预算实证为依据。独立图像、纯点、融合与自主架构可以各自研究。使用同权重结果或重叠静态任务时，保留原文件、数据条件及来源，并在新比较注明复用关系。
