# Phase 5 启动前的 Phase 4 证据核对

## 首次直接上传的逐项核查

北京时间 16:18:13 的 V1 快照覆盖冻结队列全部 695 个 ID。用当前 Phase 4 套件核对，冻结独有 0，静态独有 102，已上传的共同定义字段一致。22 项 CPU、22 项诊断推理和 5 项 GPU 诊断都有完成状态和对应摘要。该快照的选择和复用原件未上传。静态独有任务仍等待逐项归因，外部资源组需分别核对实际可用证据。[索引、分组差额与对照检查](../../docs/EXPERIMENT_MATRIX.md#2026-12-01-冻结任务和直接对照核查)

EXP-L1 有 3 个同预算 clean 差值可复用。该证据对应实际训练和各自最后权重，初始化的登记路径和文件大小一致。正式全点逐类由此次回执提供，固定地图覆盖分层仍由配套预测补齐。D0/D2/D3/D4、时序和尺寸各保留原评价协议。P1-A/B/C 合并时共享匹配的固定前视及独立 PTv3 节点，B6/B9/B13/B18–B25 的历史实现或诊断不得替代不同预算、不同视角分布的正式配对。[冻结结果及证据](../experiments/phase4_full_20261130_r01/README.md)

本地真实输入检查中，已存的 SemanticKITTI 08 首帧包含完整 4,071 个时间戳，余下 4,070 帧的点云、标签和左图均未入该包。SemanticSTF native19 与无 RGB 入口在官方第一个 val ID 上读出 111,392 个原始点，左相机投影范围内 8,070 点。训练、验证、测试各有 1,326、250、500 套文件。该检查支持新原生读入路径，已归档的 250 帧覆盖保持原样。暂无模型预测结果或新增服务器分数。[原生数据和评测命令](../../docs/PROPOSAL_RUNBOOK.md#cpu-几何覆盖和数据准备)

## 首次直接上传前的盘点

2026-12-01。静态配置从 `ab5e527` 的 Phase 4 体系重新展开，共 797 节点（232 训练、515 训练后评价、23 CPU 诊断、22 诊断评测、5 GPU 诊断）。其中 D0/D2/D3/D4 共 43 项（20 CPU、22 诊断评测、1 GPU 诊断）。历史服务器回执为 695 节点、208 训练、49 前置诊断已完成。49 的诊断范围及每项产物待冻结 `queue.json`、`selection.json`、`reuse.json`、源码快照和单项 `status.json` / `summary.json` 核验。前两项计数差为 102 和 24。当前没有可用服务器会话或冻结文件副本，逐节点归因与实际运行状态仍未知。[历史吞吐回执](phase4_loader_throughput_20261130.md) · [只读命令](../../docs/PROPOSAL_RUNBOOK.md#phase-5-异构传感器与有限视觉覆盖)

| 既有实验 | 可复用内容 | Phase 5 增量 |
|---|---|---|
| D0 | 全六路官方基线 82.48% 及历史原始点预测缓存。逐层禁用、恒等 TTA、四象限和 patch 审计各沿用既有协议。 | 完整原点的命名视角覆盖和固定前视参考分层。已核对缓存后 CPU 重新汇总即可。 |
| D2 | 中心/类条件 RGB 擦除和纹理位移有配对配置。 | 相机遮蔽评测保持原点与 TTA。扰动含义不同，原 D2 按其目的保留。 |
| D3 | 0/1/3/6 路场景划分下的温度拟合、留出验证和分数分片。 | 同协议直接复用该分区的校准结果。小分区和抽样分片无完整验证点覆盖。 |
| D4 | `triple_a` 的当前缺失和持续缺失历史几何统计。 | 固定前视历史实验可用同一 `view_coverage` 入口和真实时间戳。原三路结果作为已有条件。 |
| B6 | 原生窗口、严格近邻、多尺度传播及序列状态空间代码与对照。 | 固定前视下单独改变传播机制，按不可见点距可见点的距离分层。 |
| B9 | 层级注入、独立有/无视觉训练、同权重关闭注入和双路径保护。 | P1-A 复用 `b9_lidar_only` 实现。训练回执和权重匹配后才能复用结果。融合关图独立登记。 |
| B13 | 等结构 voxel 后与原始点 3×3 深度缓冲方案。 | 同库固定 FOV 与独立密度干预。SemanticKITTI 原生 XYZI 无 ring。 |
| B18 | 旧两轮固定三路同条件回执 `60.79% → 73.13%`，以及旧零路结果。 | 固定前视和每帧随机一路训练属新分布。旧结果支持原固定索引和旧权重的对照。 |
| B19、B20 | 蒸馏教师、独立解码器与温度校准，配置及其匹配对照已在 Phase 4。 | 各覆盖量下分别评在线与蒸馏，登记教师数据、额外预算和相同测试输入。 |
| B21、B22 | 真实时间顺序、当前/历史输入、预测轨迹补偿和拖影。 | 固定单视野与历史新增覆盖，沿用因果输入及动态负对照。 |
| B23 | 原权重 `first` 82.55%、`mean` 82.64% 及同协议缓存。 | 聚合机制在有重叠的配对条件下评价。单目天然无同帧跨相机重叠。 |
| B24 | 类不平衡、尺寸、边界和类内采样。 | 新库原生类和实例定义下重新构建分层。 |
| B25 | 两轮 `valid_mask` 历史回执，`valid_pool/both` 首轮失败及后续修复。 | 固定前视下隔离无效点。旧失败记录保留，修复状态以实际运行回执为准。 |

已归档的 pilot100 全点无图 44.45% 和跨相机重叠 4.76% 可用于原 100 帧几何证据。原 `23.06%` 有效点无图与 `6.59%` 有效点重叠受 raw 20 映射错误影响。一并撤回旧离线全量重算 81.719%。补齐这些口径只需使用修正标签和匹配原始预测做 CPU 汇总。[映射更正](diagnostic_mapping_correction_20261101.md) · [pilot100 原件](../experiments/coverage_overlap_range_pilot100_20261101/summary.json) · [原权重 6,019 帧](../experiments/view_assignment_fullval_20261101_r02/README.md) · [历史缺视角对照](../experiments/multi_route_20261101_r01/README.md)

Phase 4 继续按冻结快照执行。读取实际回执后逐项记录配置差、选组、资源门控、归并、同协议复用或未知。只有完成产物、点序、标签、条件、TTA、训练预算及初始化匹配时，旧结果可以替代对应新任务。已有同协议指标但清理过权重的实验可复用该指标，新条件推理仍需要兼容权重。缺文件和当前静态表多出的 ID 留待核实。

12 月 1 日归档的用户回执确认 695 项中已完成 57 项，其中 49 项诊断、4 项十轮训练和 4 项普通评测，队列复用计数为 0。D0/D2/D3 的评测汇总和部分组的十轮 clean 已可查。冻结有效配置和诊断逐项产物仍待只读核对，102/24 静态计数差待逐项归因。[阶段回执](../experiments/phase4_full_20261130_r01/README.md)


## 本地派发与行为复审

本节记录 Windows CPU 与公开固定 DITR 源码契约。Phase 4 原运行目录保持原状。现行静态 797 项、232 训再次复核，服务器冻结 695 项、208 训、49 项前置诊断仍只有历史交接，102/24 差额及任务级复用等待独立审计 JSON 和实际产物。

| 静态选择 | 训练 | 评测 | CPU 诊断 |
|---|---:|---:|---:|
| 默认 D0 + D2 | 0 | 6 | 1 |
| D0 + D1 + D2 + D2-CLEAN | 0 | 7 | 2 |
| 两轮 P1-A | 4 | 22 | 0 |
| 两轮 P1-B | 17 | 119 | 0 |
| 两轮 P1-C | 20 | 20 | 0 |
| 两轮 P1-A/B/C 合并 | 35 | 149 | 0 |
| 十轮 P1-A | 4 | 22 | 0 |
| 十轮 P1-C | 20 | 20 | 0 |
| 十轮 P1-A/C 合并 | 21 | 39 | 0 |

合并去掉两轮 6 训、12 评和十轮 3 训、3 评的重复登记。A/B/C 共享固定前视基础融合训练和对应前视评测。B/C 另共享匹配的前视隔离与传播。A/C 共享相同预算下的完整融合及纯点基线。每个评测只依赖其对应训练节点。用 `--preview-details` 核查每个节点、组别和直接对照。选择部署路径后，主数据、索引、DITR 固定源、配置、权重和 HF 缓存缺失的组写入 `pending`。B21 另要求真实 nuScenes `sample.json`，缺失只影响相关臂；D1 仅要求已登记的本地 SemanticSTF 根。P1-B 目前只登记两轮，保持独立的充分训练提案。

| 本轮核对 | 修订及本地证据 |
|---|---|
| 资源链路 | `test_dispatch_16_2_on_two_gpus_with_cpu_diagnostic` 模拟 36 核、内存充足时，两卡实构造 PyTorch loader 各 16/2，控制器及 CPU 诊断计入 36 核预算。`test_dispatch_override_caps_and_eval_threads_and_zero_worker` 覆盖显式方案 24/3 在 12 核下得到 4/3，评测用 2 条 I/O 线程及 1 条前取线程，紧约束下 0 worker、无前取和 persistent。另有内存、shm、I/O 和冻结恢复检查。 |
| 启动及只读 | `test_queue_cli_saves_overrides_before_dispatch_and_requires_prior` 验证覆盖请求、先核对前序、再进入旧项目锁。`test_independent_gpu_outputs_share_existing_project_lock` 验证两独立输出归属一把锁。`test_job_archive_rejects_symlink_and_shares_only_finished_evidence` 拒绝同目录和链接回指，并比较源文件字节。 |
| 相机及 TTA | `test_named_camera_reader_in_real_spawned_dataloader` 用真 PyTorch worker 核实跨 epoch 的选择。`test_camera_reads_encoding_and_projected_fusion_across_named_conditions` 对前/后/随机一路、前视裁剪、三路、六路和零路分别追踪 RGB、编码和掩码。科研遮蔽仍读取、编码六路，相机改动仅在可见掩码允许时影响输出。 |
| B6 | `test_b6_changes_blind_decoder_features_and_logits_after_update` 比较同权重关闭传播、训练后特征和 logits、允许来源及无来源行为。LaCT 初始零门控保留同一基线，移除双重 0.01 衰减并在无可见来源时跳过传播。该检查仅说明机制参加预测。 |
| 蒸馏及部署 | `test_existing_distillation_kl_student_update_and_strict_reload` 调用此前 KD 梯度、参数变化与严格重载验证。`test_fixed_teacher_freezes_and_point_deployment_reads_no_rgb` 核对教师 eval、无梯度、优化器排除、参数不变和纯态读取与前向。科研 TTA 固定参考几何另读取图像头信息。 |
| 路由、时序、缓存 | `test_b19_independent_decoder_only_routes_missing_observations` 验证无缺失直走共用读出。`test_b21_reader_opens_only_permitted_earlier_camera` 使用真实小图像和姿态检查同场景、时间、允许相机及文件打开，跳过未使用的历史点云。增强前解码缓存检查数据分割与上游 git，复用原有同帧特征缓存。 |
| SemanticKITTI | `test_native_semantic_kitti_keeps_the_upstream_loader_and_supports_zero_workers` 覆盖原生两个入口共用的零 worker 配置和有 worker 时沿用作者构造。沿用已归档 08/000000 真实首帧；完整数据和权重仍待服务器。 |

Windows CPU 全量回归共 156 项，154 项通过，2 项因缺官方 S/14 和点云探针资源跳过，最终无失败。包含固定 DITR f66d1da 的优化器和池化/反池化源码契约，未调用 CUDA 扩展。真 spawn 使用一个 CPU worker，16/2 的双卡样例构造 loader 对象且模拟派发。

本地证据不用于估计真实吞吐变化。历史 0.60 和 0.4865 秒/步来自单卡窗口。新双卡队列使用 `queue.json`、各训练的 `loader.json`、`trajectory.jsonl` 及 `provenance.json`，评测使用 `runtime.json`。具体指令与服务器出件路径见 [运行手册](../../docs/PROPOSAL_RUNBOOK.md#phase-5-异构传感器与有限视觉覆盖)。

| 下一项真实验证 | 所需资源和预期证据 |
|---|---|
| D0 / D2 / P1 | 需要 nuScenes 完整 val、共同训练数据、兼容权重和登记的 DITR CUDA 环境。D0 用 CPU 输出全点及有效点覆盖；D2 与 P1 写任务级 summary、TTA/效能证据及对应权重。复用前必须匹配点序、标签、条件、共同预算、初始化、权重与 TTA。 |
| GPU 单帧与双卡 | 启动需要真实的前序终态与项目锁。`unified_runner --mode real_ditr_smoke` 输出 `status.json`、`summary.json`。双卡匹配窗口通过资源监控和两卡训练轨迹核对取数、GPU 利用率、峰值内存、吞吐及数据盘争用。 |
| P2-SK / P2-OCC | `semantic_kitti_benchmark train/evaluate` 完整库入口待全量官方点云、标签、彩色图、时序、兼容 19 类权重和 Pointcept 扩展。预期原生 `summary.json`、训练 `loader.json` 和 `model/model_last.pth`。P2-OCC 需匹配库内点密度对照、遮挡统计和可验证的 ring；原生 XYZI 不提供 ring。 |
| SemanticSTF、Waymo、室内、P3 | D1 复用真实 250 帧几何。原生训练、Waymo/室内和跨域对照仍需各自授权数据、标签、标定以及 SDK/依赖。P3 先以 `view_coverage` 的真实因果位姿得到覆盖 summary，再登记跨时或跨库训练。各数据资源入口沿用 [运行手册](../../docs/PROPOSAL_RUNBOOK.md#cpu-几何覆盖和数据准备) 与 [Phase 5 设计](../../docs/research/sensor_heterogeneity_202611/PHASE5.md)。 |
