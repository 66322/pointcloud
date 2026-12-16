# 实验代码实施路线图

## 2026-12-04 证据驱动的执行优先级

当前暂不扩展模型代码。先真实数值诊断，再纯点PTv3/B33/B34冒烟与匹配4训4评，保留C0权重。PointOps保持诊断用途，正式路径用SciPy。r03实际实现/维护修复在Draft PR #2 ab0dd777，尚未合入main；服务器独立检出CPU预检已通过，H800尚未验证。恢复Phase4后优先取得L2 Control、P-Reject/P-Prior及ImgDepth结果，保留Offset优先候选与其他分支的独立研究价值。训练Batch Size专项暂停；下文历史安排不覆盖该决定。 [阶段分析](../../records/analyses/phase4_l2_review_20261204.md)

2026-12-03。以本轮审计的 GitHub `main` 和冻结回执为依据。顺序先处理会导致结论不可信的路径，再做真实数据可执行验证和外部依赖，最后补新的科学机制。原覆盖审计之后按以下增量继续实施，冻结主队列不变。 [覆盖报告](CODE_COVERAGE_AUDIT.md) · [逐 ID 清单](../../records/analyses/experiment_code_coverage.csv)

## 本批实现与放行顺序

| 入口 | 当前交付 | 仍待 |
|---|---|---|
| PTv3 / LitePT-S | 专用冒烟协议检查与独立 50 轮生成器。真实冒烟用正式训练断点序列化路径，CPU 中断续步结果一致 | 真单帧 CUDA、正式两轮、训练 Batch Size 专项。50 轮另行放行，其他独立对照可在两轮资格后并行 |
| 数值诊断 | 5 个池化首步、10 个无效视觉首步和冻结回执 74 项映射均离线复核 | 真实 batch、AMP 梯度隔离与必要的匹配补评或短训 |
| C0 | 两臂共用可追踪匹配父任务，核对原件摘要、数据身份与训练预算 | 生产本版两轮父回执，再跑真实冻结/联合微调 |
| B28 | 新增原生 DITR 语义头因果特征回放，独立队列与 CPU 回归 | 真实两场景、0/6 路；稀疏计算跳过另做实验 |
| 2D RGB | 独立训练和原像素评测、像素先验直接对照、严格头加载 | 提供原生像素标签和 S/14 权重；先检查同场景泄漏与真实 CUDA |

[准确命令和回执要求](NEXT_PHASE_EXECUTION_PLAN.md#本批新增训练和评测入口) · [LitePT-S 版本与下载](../PROPOSAL_RUNBOOK.md#litept-算子检查与真实单帧冒烟)

## P0 先用已接通的对照

| 范围 | 现有入口与可直接使用的条件 | 需核验的成果 |
|---|---|---|
| Phase 4 已登记待执行节点 | 原冻结控制器及原预算照常。已有十轮、缺图和固定权重诊断按匹配协议复用 | `runtime_status` 是回执快照。两失败四阻塞按原状态登记，不用开发版补写冻结状态 |
| 有效池化和无效视觉数值 | `STAGE1-DIAG-05` 的五臂与 `STAGE1-DIAG-05-VISUAL` 十臂均已接通，独立窗口选取明确对照 | 同输入指纹、原方法/修复方法的第一次真实前反向、有限梯度、实际 AMP 更新、分层遮罩。 `valid_both` 的即时无效残差与投影 BN 整层隔离分别报 |
| 从零纯点 | `STAGE2-PT-01 --method b9_fresh_lidar` 可在共享项目数据和 CUDA 就绪后独立验证。与官方 LitePT-S 完整配对需要 B 类资源 | 统一 seed 20261101、Batch 6、划分、点增强、原始点序。两轮初筛用单几何增强的完整分片，50 轮候选保留同协议原点评测，十组 TTA 用单独配置验证 |
| 已有 A/B/C 局部架构或 C0 | A1 稀疏同步、B 的等容量方向控制、C 的随机初始化末端点头/视觉残差都可在环境具备时盘点。先用现成权重或同预算新行 | 不把 A1 单因素算成整套 A Full。C0 转移走下面的血缘检查，C-Fast 与 C 用同融合规则 |
| 同权重诊断及复用 | D0/D2/D3/D4、HET-D0/D2、普通覆盖、校准和分数时序重用对应 CPU 或原权重评测流程 | 同一 token、初始化、视角、TTA 和指标才复用。冻结一份训练的多种测试条件只做新增必要评测 |
| 独立评测效率 | 正式授权排空后可用 `eval_study` 的原生 B1、流式、图像传输和通过合同的 DINO 路。Linux 下旧锁、项目锁和各卡锁共同准入 | 200 帧逐点相等，GPU 交换，候选才升至 6019 帧。真实加速、Linux 继承锁和 GPU 行为仍待证 |
| Batch Size | `batch_study` 预览、吞吐和同轮数计划已接。前序终态后走项目共用和设备锁 | 同环境 Batch 6 锚。按 40/120 短窗、实际帧点吞吐、AMP/OOM 和竞争区分窗口，再挑候选重测精度 |

以下是只读预览示例，在独立检出执行。它们只展开配置。

~~~bash
python -m pointcloud_lab.campaign --plan configs/training/phase5_heterogeneous_suite.json --group STAGE1-DIAG-05 --preview --preview-details
python -m pointcloud_lab.campaign --plan configs/training/phase5_heterogeneous_suite.json --group STAGE2-PT-01 --method b9_fresh_lidar --preview --preview-details
python -m pointcloud_lab.eval_study preview
~~~

实际执行条件与维护授权沿用原手册。 [Phase 5](../PROPOSAL_RUNBOOK.md) · [评测效率](../EVAL_STUDY_RUNBOOK.md) · [训练 Batch Size](../BATCH_STUDY_RUNBOOK.md)

## P0 代码完整但需要补强的证据门

| 优先顺序 | 影响的 ID | 已定位入口 | 后续实现或核验 |
|---|---|---|---|
| 1 | `STAGE1-DIAG-05`、`STAGE1-DIAG-05-VISUAL` | `first_update.trace_first_forward`、`visual_numeric`、`validity.masked_visual_max`、`phase4_sampling.CorrespondenceAssignment` | 复用现成入口。先验同输入和有限性，再定位 GPU 失败边界及真实梯度。只在新输出保留回执 |
| 2 | `STAGE2-C-TRANSFER`、Plan C 的冻结／转移 | `phase4_campaign.het_variants`、`autonomous.load_c0` | 外置父 ID、合同、预算、权重摘要与严格加载已接通。先完成实际两轮锚点和两臂 CUDA；同队列父节点绑定另按科研需要实现 |
| 3 | 六个评测条件的 Fragment/Multi-frame 臂 | `eval_study_worker.verify_batch_contract`、`evaluate.main`、固定上游 Point 序列化及 SerializedPooling | 保留现有拒绝门。只有能按分片复现各级排列及注意力合同才接真 B>1。先对照单增强与完整 TTA 的原始点和混淆矩阵，保持每分片随机序列化，而后测性能 |
| 4 | `STAGE2-CORR-01`、`b12_dynamic`、`p_calib_se3` | `phase4_sampling`、`extrinsic_calibration.CameraCalibrator`、`proposal_metrics.stream_extrinsic_scores` | 合成外参扰动已有控制，先收真 CUDA 梯度和任务分层。有真值的车辆外参漂移另登记，不套用合成结论 |

[首步与视觉数值实现](../../pointcloud_lab/first_update.py) · [C0 入口](../../pointcloud_lab/autonomous.py#L225) · [批量评测守卫](../../pointcloud_lab/eval_study_worker.py)

## P1 外部资源补齐后可用的 B 类路线

| 资源与对应组 | 已有代码可复用 | 准备顺序和独立比较 |
|---|---|---|
| LitePT-S，PT-01/02、C-Fast、EFF-5 | `point_backbones.load_litept`、`unified_runner` 单帧、(b9) 纯点数据路径 | 固定作者源码及 FlashAttention/spconv/PointROPE ABI。验证原始点映射、标签、失败重载。50 轮配对等两臂短训与实际更新匹配 |
| Pointcept Sonata/Concerto/Utonia，POINT-FM | `point_foundation.pointcept_api`、`PointProbeBackbone`、`prepare_point_probe` | 固定作者版本、同结构随机探针与预训练权重。单独验证 Python/Torch ≥2.10 和 Triton 路，保留活动训练环境 |
| DINOv3-L / DINOv2-g，VFM、IMG-01 | `image_branch.load_dinov3`、`autonomous.load_vision_backbone` | 先核授权和权重来源、输入 patch/对齐和完整真一帧。INSID3 或 C-RADIOv4 另开设计，不把它归给相同视觉替换 |
| AnyUp、DiveUp、S14 三项、NAF，B1/EFF-2 | `image_branch.load_anyup`、`official_upsamplers.install_small_upsampling`、`autonomous.query_tokens` | 已接接口复用，补权重及目标 NATTEN/ABI。同输入分辨率/同 VFM 栅格独立计时 |
| FreqFusion、Rein，B3/B4 和 IMG-03 | `image_branch.load_freqfusion`、`install_official_rein` | 分辨官方算法和本项目视觉代理。CARAFE CUDA 正反向与实际注入位置独立回执 |
| SemanticSTF、SemanticKITTI | `semanticstf.validation_tokens`、`proposal_metrics.stream_semanticstf`、`semantic_kitti_benchmark.main` | 任意子集与正式 250 帧、共同九类和原生 19 类分开。KITTI 先核原生标定、前图、兼容权重和统一点集，真实天气不替代受控退化 |
| 跟踪与历史预测，B22/OVERLAP | `tracked_motion.read_tracking`、`ordered_memory.evaluate`、`run_diagnostics.overlap_gain` | 使用已有匹配预测和可审计的因果跟踪，先不做重复训练。检查逐帧来源、轮数和 TTA，几何覆盖与实际分割分列 |

[固定版本及文件清单](../research/autonomous_baseline_202612/13_execution_and_resources_20261202.md) · [资源审读脚本](../../scripts/audit_frozen_resources.py)

## P2 新实现按独立问题递进

| 缺口 | 可复用底座 | 可审计的最小增量 |
|---|---|---|
| 独立图像训练和评测 | `image_branch.py`、`unimodal.py`、已有原生 VFM 加载 | 原生像素首个头、训练/评测已接通。提供原生标签后先测像素先验配对。稀疏投影作为后续独立输入来源另配对 |
| 真时序特征缓存和有序训练（B21/B28/B36、STAGE7） | `phase4_data.PastFrameReader`、`ordered_memory`、`temporal_memory.CausalSpatialCache` | 已接 B28 有序、同权重的语义头特征回放与无缓存对照。根据真实命中和精度再判断可跳算位置。B21/B36 有序训练和跨 TTA 特征复用待实现 |
| 作者几何、蒸馏和质量机制（C07–C26、C27–C42、P201–P248） | `phase4_sampling`、`phase4_multimodal`、`propagation`，独立点结构和已登记控制 | 原作资源固定后先做一个机制。例：多层教师先固定学生和监督点。区域传播先比同 K/无边界。PMM 先固定缺失抽样。双曲/置信拆两臂。作者方案、项目代理、扩展组合各有独立 ID |
| 原生 Waymo、ScanNet200/++ 与多库联合（STAGE5） | SemanticKITTI 原生 19 类适配、`sensor_profile`、`het_coverage` 固定分层 | 先实现和验证独立库标签、传感器内外参、点序、划分及图像尺寸合同，再接训练/流式评测。共同标签映射、各域 head/Norm、混合预算每次只改一项 |
| STAGE2-DATA-01、STAGE3、STAGE6、STAGE7 | 已接采样、缺失、原始点指标和时序诊断 | 先登记安装函数与正负配对，分别加同步增强、组合交互、真实腐蚀或 TTT。后续独立种子须由匹配证据和用户授权触发。保留候选的独立价值 |

架构选择继续以同预算实证为依据。独立图像、纯点、融合与自主架构可以各自研究。使用同权重结果或重叠静态任务时，保留原文件、数据条件及来源，并在新比较注明复用关系。
