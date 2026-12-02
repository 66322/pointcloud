# Phase 4 首批十轮结果与诊断回执

## 2026-12-02 21:00:54（北京时间）正式快照

GitHub `51ed4c0` 的快照来自冻结检出 `515432451d4eba5c5e5e1a7a4e6df55680294c42`，计数为 104 完成、2 运行、583 等待、2 失败、4 阻塞。两项运行分别是 `EXP-L-RECOVERY__medium_gate_clean` 和 `EXP-L-RECOVERY__medium_center_select_clean`。 [源回执](../../server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/progress.json)

RECOVERY 用统一预算补齐 Gate 和 Center Select 的十轮训练和 clean 评测，覆盖两种视觉选择机制及后续同预算比较。两训练均为 seed 20261101、Batch 6、16 workers、prefetch 2、AMP，均已达 46,880 次尝试。单种子 clean mIoU、配对差值和逐类结果待各自正式评测。

| 十轮机制 | 完成的有效更新 | AMP 跳步 | clean 评测 |
|---|---:|---:|---|
| Gate | 46,861 | 19 | 快照中运行 |
| Center Select | 46,862 | 18 | 快照中运行 |

[Gate 训练原件](../../server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/jobs/EXP-L-RECOVERY__medium_gate_train.json) · [Center Select 训练原件](../../server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/jobs/EXP-L-RECOVERY__medium_center_select_train.json)

`screen_valid_pool_train` 和 `screen_valid_both_train` 仍是原两项失败。阻塞为两项 screen clean、`medium_valid_both_train` 及其 clean。两训练的 loss 首步非有限，历史 CSR 在空支持组的行为是待验证解释。保留原结果，后续使用 Phase 5 独立短诊断比实际同输入的第一次尝试、前反向和更新，并检查无效边界；训练稳定性与精度再按原两轮预算判定。 [独立短诊断](../../../docs/PROPOSAL_RUNBOOK.md#有效池化首步诊断)

## 2026-12-02 后续用户轨迹统计（非正式回执）

用户提供每卡最近50个20步窗口：gate 30220/46880、有效更新30207、ETA142.127min；center_select 27740/46880、有效更新27728、ETA161.874min。两卡平均窗口秒/步0.5074765/0.5008390，标准差0.0098068/0.0074615，取数等待0.000376795/0.000353034 s/step（约0.074%/0.070%），batch6 下约11.82/11.98帧/s。CPU affinity 0–223，cpu.max 无输出，CPU/IO/memory PSI avg10/60/300 均为0；实际 cgroup CPU 配额及 loader 生效值仍未知（loader 文件未打印）。nsys、ncu 可执行路径存在，版本及采集权限未验证。GPU0/1 单次利用率95/86%、显存23915/23697MiB、功耗335.83/319W、温度53/46C。精确观测时刻未给出；不视为新结构化回执或 CUDA 根因证据。

下一步先复用独立 throughput/ForwardPhaseProfile，验证完整分阶段轨迹及 frozen/checkout 兼容性，再按需要启用短时间进程级 PyTorch Profiler/Nsight Systems（不采其他进程/GPU）。不把 profiler 插桩耗时作为正常吞吐；仅在独立获准 GPU 时段实施，旧 throughput 要求两卡空闲，不自动停止 Phase4。记录 AMP 跳步、scheduler 语义与数值等价，日志同步、缓存、batch 变化分别控制。此处只追加诊断记录，无代码、任务或队列变更。

## 2026-12-02 17:36 用户 GPU 吞吐观测（非正式回执）

用户终端日志 17:36:04/05：冻结队列仍为 102 完成、2 运行、585 等待、2 失败、4 阻塞。GPU0 gate 29060/46880（61.99%）、累计 0.512 s/step、ETA152.1min；GPU1 center_select 26580/46880（56.70%）、0.508 s/step、ETA171.8min。最近 20 步窗口 0.491–0.511/0.493–0.508 s，wait 日志舍入 0.000 s。用户 dmon 1s 采样提前 Ctrl+C，每卡40个有效观测；SM 利用率均值60.35/62.025%、中位数81/84%、总体标准差36.73/36.81pp、低于30% 11/12次、零值5/4次、两卡同组低于30%共7次。显存读写活动均值17.775/17.55%，功耗337.23/330.75W，温度47.65/43.08C，核心频率1915.88/1917.38MHz，显存23915/23697MiB。统计基于用户短采样而非全时段积分，不能从利用率推断 SM occupancy 或带宽百分比。累计吞吐约11.72/11.81帧/s，未显示明显 DataLoader 饥饿；冻结 train.py（5154324）每步 AMP get_scale 前后读取、每20步 cuda.synchronize、动态稀疏算子及共享主机/采样混叠待独立 profiling。早期20步 CUDA event model_stream 不能当作当前 GPU 核心活跃时间。当前不修改队列/批大小/训练实现；后续仅在独立性能试验中分解 CPU launch、AMP 同步、GPU kernel 空隙和模块时间，保持同初始化、数据序、有效 batch、更新及数值检查。

## 2026-12-02 16:56:35 正式回执：两轮缺图与投影偏移

正式上传提交 `1022ace`，观测时间北京时间 16:56:35.757129，冻结 695 项：102 完成（49 诊断、13 训、40 评）、2 运行、585 等待、2 失败、4 阻塞。比上午新增 8 评：RECOVERY 三个 +4px 投影评测、camera_dropout 的 0/1 路与 whole_camera_dropout 的 0/1/3 路。两项失败回执仍无 summary；未验证新池化实现。原件：[progress](../../server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/progress.json)、[新增逐任务回执](../../server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/jobs)。

配对检查：RECOVERY 两轮同协议、batch6、seed 20261101、冻结源码 515432451d4eba5c5e5e1a7a4e6df55680294c42；验证帧序 SHA256 相同（3a644c180dd403118e5a9dd2f354da6a074bf0e9ad609b26a71232db01f7d161），6019 帧，新增流式原点指标均为 150248550 有效标签点、16 类、test_aug_count=1。clean 来自 upstream SemSegTester 日志（两位小数），专项为 stream 原点混淆矩阵；同条件方法差值可直接比较，clean 对偏移的降幅为近似值，仍保留评测实现口径差异。

| 两轮方法 | clean | +4px | 下降约 pp | +4px 相对 control pp |
|---|---:|---:|---:|---:|
| control | 82.23 | 82.0385 | 0.19 | 0 |
| bilinear | 82.38 | 82.1887 | 0.19 | +0.1502 |
| local_attention | 82.23 | 82.0810 | 0.15 | +0.0426 |

双线性在 clean 与偏移下收益近似相同，未见额外抗偏移证据；局部注意力仅弱正信号。单一正向4px、短训单种子不足以证明或否定抗错位机制。先复用既有 L2/ALIGN/SE3/CORR-01，按实际缺口再补偏移强度、反方向、边界及远距分层；像素坐标扰动不等同物理标定误差。

| 两轮方法 | 6路 | 3路[0,2,4] | 1路[0] | 0路 |
|---|---:|---:|---:|---:|
| control | 82.23 | 60.4983 | 48.6607 | 36.3690 |
| camera_dropout | 81.95 | 73.0468 | 66.8035 | 61.8755 |
| whole_camera_dropout | 82.37 | 73.7980 | 68.2705 | 64.6100 |

同协议 0 路收益分别 +25.5065、+28.2410 pp；whole 相对 camera 在 0/1/3 路 +2.7345/+1.4670/+0.7511 pp。十轮原 L1 同类方法 0 路分别 37.27/68.62/72.06；相对两轮约 +0.90/+6.74/+7.45 pp，属于不同预算独立实验，不是同一训练的学习曲线。完全无图时 control 的 bus/trailer/construction_vehicle IoU 接近零；whole 分别 69.91/35.02/16.56，truck 6.16→58.12，motorcycle 8.84→64.91，bicycle 6.86→24.51。类别依赖差异可作为诊断线索，不能直接归因于点编码器、融合或解码器某一项；后续用已有独立纯点、点头监督、独立解码、蒸馏控制和固定分层核实。公开 PTv3 80.40 仍只是跨协议参照。正常输入和缺图均需报告，避免只按缺图增量排序。

用户 16:56 日志：GPU0 medium_gate 24320/46880、0.513s/step、ETA192.9min；GPU1 medium_center_select 21780/46880、0.509s/step、ETA213.1min。最近数据等待均为0，日志对应预测训练结束约20:09/20:29（不含评测，非实时保证）。GPU0/1 瞬时利用率100%/78%、显存23915/22769 MiB，单次采样不说明持续瓶颈。无队列、源码或服务器操作。本回执替代下午用户统计的状态依据，历史统计保留。

## 2026-12-02 下午用户回传进度

用户于北京时间 2026-12-02 约 16:54 回传服务器 `queue.json` 的终端汇总；实际查询时刻未随输出提供。本节是用户报告的只读状态，不是新的结构化 server_uploads 原件。最新正式上传仍为北京时间 10:43:08。冻结 run_id 为 `phase4_full_20261130_r01`。

| 类型 | 总数 | 完成 | 运行 | 等待 | 失败 | 阻塞 |
|---|---:|---:|---:|---:|---:|---:|
| CPU 诊断 | 22 | 22 | 0 | 0 | 0 | 0 |
| 诊断评测 | 22 | 22 | 0 | 0 | 0 | 0 |
| GPU 诊断 | 5 | 5 | 0 | 0 | 0 | 0 |
| 训练 | 208 | 13 | 2 | 190 | 2 | 1 |
| 正式评测 | 438 | 40 | 0 | 395 | 0 | 3 |
| 合计 | 695 | 102 | 2 | 585 | 2 | 4 |

已复用 0 项，有效完成率 14.68%。比 10:43:08 原始回执新增 8 项完成评测，没有新增完成训练或失败。GPU 0 为 `EXP-L-RECOVERY__medium_gate_train`，GPU 1 为 `EXP-L-RECOVERY__medium_center_select_train`，均为十轮验证；未提供步数或启动时间。失败仍为 `EXP-L-RECOVERY__screen_valid_pool_train`、`EXP-L-RECOVERY__screen_valid_both_train`；阻塞为对应两个 screen clean、medium_valid_both train 和 clean。

本次只能确认进度和状态，新增 8 项评测的逐项指标未提供，不据此产生方法优劣结论。继续冻结队列，待下一份原始回执核对新增评测 ID、mIoU、逐类成绩、训练有效更新及同协议直接对照；修复后的池化仅在独立批次取得 CUDA/AMP 证据后补跑。

## 用户提供的服务器存储观测

本记录来自用户提供的实际服务器统计，观测时间未知。容量为报告时的约数。当前冻结目录和历史暂停备份的计数范围未随原件提供。

| 项目 | 报告占用 |
|---|---:|
| Phase 4 目录 | 25.73 GiB |
| 恢复断点 | 13.25 GiB |
| 最终权重 | 5.23 GiB |
| 预测及评测产物 | 7.12 GiB |
| 单个最终权重 | 约 1.31 GiB |
| 单个恢复断点 | 约 1.66 GiB |
| 单次完整评测 | 约 1.8 GiB |
| 历史暂停备份 | 约 3.31 GiB |
| 挂载盘剩余容量 | 约 4 TiB |

这些分类数可能与备份或其他未分项文件交叉，保留原报告口径。24 小时内修改文件的大小反映被触及的文件。磁盘净增长用同目录的相邻有效快照相减，保留分配字节与逻辑字节两列。

固定上游普通 nuScenes 评测把每帧的 Argmax 索引存为 `result/<token>_pred.npy`。按此前全量 208,978,400 点和 int64 计算，预测载荷约 1.56 GiB，此外还可能有提交文件、日志、统计及运行元数据。1.8 GiB 的真实构成需从同一服务器评测目录取分项快照。逐点结果仍保留给明确登记的配对任务。 [只读存储观测与预览](../../../docs/RESOURCE_EXPERIMENT_RUNBOOK.md#存储快照与断点预览)

2026-12-01（北京时间）归档用户粘贴的 Linux 终端输出。服务器查询时间未知。此次回执显示 695 项中完成 57 项（8.20%），2 项运行中，636 项待运行，复用、失败和阻塞均为 0。[终端输出摘录](receipts/terminal.reported.txt) · [结构化回执](reported_results.json)

## 📋 实验目的与协议

EXP-L1 检验有效视角均值能否提升正常六路的分割精度，以及四种训练时相机 dropout 能否改善缺视角鲁棒性。各候选与同预算的原 DITR control 比较。均值组改变视角聚合，dropout 组分别改变图像掉线分布。登记协议为种子 20261101、Batch 6、十轮、同一原始权重初始化、冻结 DINOv2，并以最终权重在 nuScenes 完整验证集 6,019 帧上评测，沿用原 TTA。回执确认已完成训练的实际轮数和更新次数。执行 commit、冻结配置、实际 loader 参数、评测帧清单和权重审计待原件核实。[十轮配置](../../../configs/training/fusion_with_legacy_10ep.json) · [运行协议](../../../docs/PROPOSAL_RUNBOOK.md)

## 📊 十轮配对结果

| 方法 | 正常六路 mIoU % | 对照差值（百分点） | mAcc % | OA % | 优化器更新 | 本次调用耗时（小时） |
|---|---:|---:|---:|---:|---:|---:|
| control | 82.58 | 0.00 | 90.09 | 94.65 | 46,861 | 6.52 |
| mean | 82.70 | +0.12 | 90.15 | 94.68 | 46,861 | 6.66 |
| camera_dropout | 82.26 | −0.32 | 90.24 | 94.71 | 46,861 | 6.53 |
| whole_camera_dropout | 82.27 | −0.31 | 90.25 | 94.70 | 46,860 | 6.55 |

均值融合本次领先 control 0.12 个百分点，两种 dropout 分别低 0.32、0.31 个百分点，刻画了正常六路下的表现。两种 dropout 间仅差 0.01 个百分点。单种子结果支持保留这些观测，方法排名的稳定性仍未知。逐类、逐场景、显存和取数窗口未回传。耗时为回执所列的单次调用壁钟，完整累计运行时间未知。比较表把同一条 82.58% clean 对照列在七个组内，评测任务数按唯一任务 ID 计。[结构化回执](reported_results.json)

## 🔍 前置诊断

| 诊断 | 回执观察 | 可回答的问题与缺项 |
|---|---|---|
| D0 视觉注入 | 同权重关闭视觉 31.89%。仅保留 0/1/2/3 级依次为 74.07/54.27/35.85/36.29%。分别移除 0/1/2/3 级为 69.62/76.36/80.39/80.42%。恒等增强为 80.51%。 | 0 级在单级保留时最高，移除 0 级后的分数在四个移除条件中最低。优先核对该级的配对分层。关闭视觉只表征原融合权重的干预响应。恒等增强改变了 TTA，全六路同条件参考应从同一诊断子集的配对原件读取。Patch/质量审计的细项待回传。 |
| D2 RGB 反事实 | 中心擦除/纹理移位为 55.52/59.85%，类区域擦除/纹理移位为 77.94/77.89%。 | 两种中心干预的分数都低于类区域干预。两组的覆盖范围和受影响点不同，需结合原图配对、覆盖及受扰点分组后解释。 |
| D3 缺视角校准 | 留出评估侧 0/1/3/6 路为 31.51/43.88/54.15/80.48%，从六路到零路下降 48.97 个百分点。 | 这些是场景子集上的分割分数。判断温度校准需要该留出集上的 ECE、NLL 等配对结果。拟合侧分数单列于回执。 |
| B-TIME-ONLINE 时序 | 四个相机数量条件均显示完成。 | 当前回执只显示摘要路径，需读取各时序策略和无记忆对照的细项才能判断是否有效。 |

状态计数中，22 项 CPU 诊断、22 项诊断评测和 5 项 GPU 诊断均已完成。回执列出全部 27 项诊断评测及 GPU 诊断的任务 ID 和可见字段，CPU 诊断只收到聚合计数。现行配置对 D0/D2 使用预训练权重和诊断分区，D3 分开拟合与留出场景。实际分区和逐点配对产物仍需读取冻结批次。[诊断实现](../../../pointcloud_lab/diagnostic_campaign.py) · [诊断配置](../../../configs/training/phase4_diagnostics.json) · [结构化回执](reported_results.json)

## ⏳ 待回传项目

```mermaid
flowchart LR
    accTitle: Phase 4 剩余评测与汇总
    accDescr: 训练完成后评测正常输入和有登记的缺视角条件。全队列进入终态后生成总报告。
    pending_training["余下两组十轮训练"] --> clean_eval["读取余下两组 clean 成绩"]
    pending_training --> camera_eval["读取各组固定 3/1/0 路配对成绩"]
    ready_checkpoints["已完成的对照和 dropout 权重"] --> camera_eval
    clean_eval --> terminal["全队列进入终态"]
    camera_eval --> terminal
    other_jobs["批次其余任务"] --> terminal
    terminal --> report["生成批次 report.md"]
```

- 回执中 GPU 1 运行 `camera_dropout_half`，GPU 0 运行 `uniform_camera_dropout`。两组 clean 和登记的 15 项固定 3/1/0 路评测均待运行。取得结果后，每组在相同相机条件下与十轮 control 比较，把缺视角收益与上表的正常输入代价一起判断。现有队列已登记这些比较。[终端输出摘录](receipts/terminal.reported.txt)
- 当前 `comparison.csv` 随队列更新。`report.md` 在所有任务进入终态（completed、reused、failed 或 blocked）后写出。回执中的文件不存在提示与部分运行状态一致。[报告生成逻辑](../../../pointcloud_lab/phase4_campaign.py)
- 有新回执时优先核对冻结任务清单，并读取 D0 配对分层、D3 校准和 TIME-ONLINE 细项。已结束的任务可按任务 ID 导出证据，便于核实协议和后续复用。[只读审计与单项导出](../../../docs/PROPOSAL_RUNBOOK.md#phase-4-冻结队列只读核查)

终端摘录保留可见输出，去除了提示符、进程号和单机路径前缀。当前无服务器原始 `queue.json`、完整 `comparison.csv`、单项正式导出或实时 GPU 采样。结构化回执中的缺失指标用 `null` 表示。

## 2026-12-01 16:18:13（北京时间）服务器结构化回执补充

[服务器上传目录](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/progress.json)（上传提交 `5bcbf2d33219820c144fa90577c6a8d0a03e90fe`）。57/695 完成，2 运行中，636 待运行；读取期间队列未变化。57 个终态任务有轻量收集回执，含 49 个诊断、4 训和 4 评。此为新观察时间的证据补齐，并非新增 57 次实验。冻结 source_git 为 `515432451d4eba5c5e5e1a7a4e6df55680294c42`；训练 provenance 另有 lab_git 等版本字段（control 的 lab_git 为 `c0cdabe220466301a8effdd7be0302807bae2983`），两者不混用。旧 reported_results 和终端摘录保持原状。

### 十轮训练与资源核验

四个已完成训练的 experiment/provenance、派发资源均记录 batch 6、workers 16、prefetch 2、seed 20261101；计划尝试步数 46880，前三组 AMP 跳过 19 步，whole_camera_dropout 跳过 20 步，解释之前的更新次数差异。四组 clean runtime 各记录 6019 帧；逐类 IoU 已回传。

| 方法 | 调用墙钟秒/尝试步（推算） | AMP 跳步 | 验证端到端秒/帧（含 TTA 等） | 训练峰值 allocated GiB |
|---|---:|---:|---:|---:|
| control | 0.5010 | 19 | 0.5450 | 17.40 |
| mean | 0.5118 | 19 | 0.5185 | 17.39 |
| camera_dropout | 0.5015 | 19 | 0.5474 | 17.39 |
| whole_camera_dropout | 0.5028 | 20 | 0.5122 | 17.39 |

墙钟/步由本次调用时长除尝试步数，非稳态 CUDA profile；allocated 非 nvidia-smi 整卡占用。验证端到端时间不是 Batch 1 无 TTA 模型延迟。四组评测累计阻塞取数约 1.07–1.22 秒/6019 帧，但训练取数窗口、真实 GPU 利用率及双卡同时运行的稳态仍未上传。Mean 的 construction_vehicle、trailer、truck IoU 较 control 分别 +0.64、+0.45、+0.30 pp；两种 dropout 的 construction_vehicle 为 −4.00、−3.34 pp，仍需同条件缺视角结果，不能由单种子 clean 判断鲁棒性。见 [EXP-L1__screen_control_train](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_control_train.json)、[EXP-L1__screen_control_clean](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_control_clean.json) 及同目录对应方法。

### D0/D2：固定参考分层与视觉依赖

24 帧、572221 有效点，原图历史预测整体 mIoU 80.7127。关闭注入后整体 31.8881（−48.8246 pp）；可见点 440137，80.1344→30.5990（−49.5354 pp）；不可见点 132084，85.4795→58.2539（−27.2256 pp）。这是固定融合权重的干预，不是独立纯点模型对照；表明不可见点预测也受到全局视觉注入影响，具体传播路径和正向净收益须用 B6/B27/B30/B31 与独立 PTv3 验证。该 24 帧的几何可见率约 76.92%，不替代全量 HET-D0，也不恢复已撤回的旧 pilot100 有效点数值。见 [EXP-D0__no_vision_strata](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-D0__no_vision_strata.json)。

D2 四项相对同一历史参考总体差值：中心擦除 −25.19、中心纹理 −20.87、类别区域擦除 −2.77、类别区域纹理 −2.83 pp。中心擦除下固定单视角点 −27.38、多视角点 −2.04、不可见点 −0.78 pp；只说明此次干预敏感性不同，受扰范围、覆盖、类别与历史预测协议需要匹配，不能直接把差值归因于相机冗余或边界位置。见 [EXP-D2__center_erase_strata](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-D2__center_erase_strata.json)。Patch/质量统计提供多标签 patch 及变暗漂移分层的预测转移计数；混标签组负向转移 1990/68515（2.90%），补集 3631/371622（0.98%）。分母是各组全部点，不能称作条件错误概率；该结果是关联证据，未隔离类别和边界等混杂因素。变暗漂移与 clean 预测转移为不同观测。见 [EXP-D0__patch_and_quality](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-D0__patch_and_quality.json)。

### D3：置信度校准

拟合与留出各 8 场景、24 帧；各相机条件留出采样 24576 点。ECE（百分数，越低越好）：

| 相机数 | Raw | Global | Local | Missing-aware |
|---:|---:|---:|---:|---:|
| 0 | 7.47 | 2.90 | 2.60 | 1.38 |
| 1 | 5.67 | 1.79 | 1.58 | 0.56 |
| 3 | 5.18 | 2.22 | 2.06 | 1.09 |
| 6 | 2.99 | 1.37 | 1.34 | 1.50 |

Missing-aware 在 0/1/3 路 ECE 最低，六路不及 global/local；相对 raw 的 NLL 分别 0.5798→0.4960、0.4593→0.3995、0.3636→0.3130、0.2288→0.1945。该诊断支持缺失条件特定校准，非 mIoU 提升证明；仍需更大留出集和风险覆盖曲线，不用拟合集宣称泛化。见 [EXP-D3__calibration](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-D3__calibration.json)。

### D4 与 TIME-ONLINE：历史观测及语义记忆

D4 全量 6019 帧（5869 有同场景上一关键帧）原始点几何视锥统计：全六路覆盖 116123651/208978400（55.57%），保留 triple_a 三路覆盖 61036397/208978400（29.21%）。配对帧当前三路未覆盖的 144253927 个原始点中，当前帧掉线、历史六路可用时新增几何覆盖 104538203（72.47%）；持续掉线、历史同三路时新增 56253470（39.00%）。静态世界变换和几何视锥不是遮挡可见性或可靠语义匹配，运动、时间及遮挡误差需另测；原始点分母不等于有效标签点。该历史三路组合也不是固定单前视。见 [EXP-D4__triple_a_current-only](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-D4__triple_a_current-only.json)、[EXP-D4__triple_a_persistent](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-D4__triple_a_persistent.json)。

TIME-ONLINE 的 8 场景、322 帧，各相机条件同自身单帧基线比较固定16类 mIoU：

| 相机数 | 单帧 | EMA Δpp | Attention Δpp | Fast weights Δpp | Static-gated EMA Δpp |
|---:|---:|---:|---:|---:|---:|
| 0 | 36.9084 | −0.0248 | +0.0858 | −0.0082 | +0.1486 |
| 1 | 46.1630 | +1.8197 | +0.4573 | −0.0316 | +0.7233 |
| 3 | 62.4331 | +2.2218 | +0.4811 | −0.0247 | +0.6363 |
| 6 | 85.9237 | +0.3149 | +0.1579 | −0.0026 | +0.1480 |

普通 EMA 在一路、三路取得较明显的正向观察，Fast weights 在此配置均略负；零路没有明显收益。三路 EMA 引入可运动类别错误 1066、恢复 4415，static-gated 对应 101、2；硬类别保护降低错误也抑制恢复，不是实际运动估计。当前属于子集、固定权重的预测层时序诊断，非完整验证和新增模型训练，不能把 D4 几何覆盖直接解释成 EMA 的因果增益。见 [EXP-B-TIME-ONLINE__cam0](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-B-TIME-ONLINE__cam0.json)、[EXP-B-TIME-ONLINE__cam1](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-B-TIME-ONLINE__cam1.json)、[EXP-B-TIME-ONLINE__cam3](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-B-TIME-ONLINE__cam3.json)、[EXP-B-TIME-ONLINE__cam6](../../server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-B-TIME-ONLINE__cam6.json)。后续优先保留 EMA 直接对照，核查 B21/B22 实际运动保护和历史语义有效性；现有队列优先复用，未追加训练。

### 当前决定与待核查

- 正式十轮 clean 结果不变；继续等待 half/uniform 两组及 3/1/0 路评测。
- EXP-B-INSTANCE-SIZE 已上传 6019 帧、187528 个 box 观测的体积分组；分组类别构成不同，不使用固定16类 mIoU直接断言体积大小的独立效应。后续做同类别不同体积的对照。
- 保留本次原始轻量文件链接，不重复复制；完整冻结队列、路径匹配/复用审计、剩余逐项诊断核对、训练 trajectory 和双卡稳态性能尚缺。原活动队列不修改、不重启。

## 2026-12-02 10:43:08（北京时间）第二次服务器结构化回执

原始上传： [progress.json](../../server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/progress.json) · [逐任务证据](../../server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/)。上传提交 `a32a18b`，冻结执行源码仍为 `515432451d4eba5c5e5e1a7a4e6df55680294c42`（clean），读取期间队列不变。695 项：完成94（13.53%），运行2，等待593，失败2，依赖阻塞4；完成数比上次增加37（9训、28评），47份新增或变更终态回执不等于47项新完成。49项诊断不变。训练13/208完成、2失败、1阻塞、192等待；评测32/438完成、2运行、3阻塞、401等待。观测时 GPU0/1 分别执行 RECOVERY camera_dropout cam1/cam0，设备瞬时利用率32%/54%、显存各2951 MiB，不代表稳态训练利用率。

### EXP-L1：十轮缺失训练

目的（M/F3）：比较训练相机可用分布，检验正常输入精度与图像缺失性能。单种子20261101，Batch6，10轮；同一控制协议。缺失评测6019帧、150248550标注点、相同帧序SHA256，固定相机索引3路[0,2,4]、1路[0]、0路[]，无像素偏移；原上游clean与流式原点缺失指标的实现入口不同，均登记原TTA协议和相同帧序，不凭 test_aug_count=1 推断无TTA。各缺失方法与相同条件control比较。clean值沿用首批及本批回执。

| 方法 | 6路 mIoU% | 3路 | 1路 | 0路 | 6/3/1/0路 Δpp vs control |
|---|---:|---:|---:|---:|---|
| control | 82.58 | 61.5336 | 49.6327 | 37.2747 | 0/0/0/0 |
| mean | 82.70 | — | — | — | +0.12/—/—/— |
| camera_dropout | 82.26 | 75.7950 | 71.6763 | 68.6157 | −0.32/+14.26/+22.04/+31.34 |
| whole_camera_dropout | 82.27 | 77.0751 | 73.5515 | 72.0630 | −0.31/+15.54/+23.92/+34.79 |
| camera_dropout_half | 82.10 | 77.3427 | 74.4263 | 73.0785 | −0.48/+15.81/+24.79/+35.80 |
| uniform_camera_dropout | 82.03 | 77.3135 | 74.6194 | 73.2914 | −0.55/+15.78/+24.99/+36.02 |

half/uniform 各46880尝试、46861更新、19 AMP跳步，实际 batch6/16 workers/PF2，耗时23425.79/23476.73秒，峰值已分配18677307392字节。缺失评测每项约2932–3103秒。各缺失条件下，dropout均明显提高分割成绩，完整输入降低0.31–0.55pp。half/uniform缺失成绩接近，不能以单种子细微差值确定最佳方法。该固定子集不代表所有掉线组合或异构相机布局；0路融合模型不等于独立纯PTv3。后续复用整组、half、uniform为竞争对照，与同协议独立点云、C残差路径、蒸馏、类别平衡缺失等比较；保持既有队列。

### EXP-L-RECOVERY：两轮补齐与失败

| 方法 | clean mIoU% | 同批control Δpp |
|---|---:|---:|
| control | 82.23 | 0 |
| bilinear | 82.38 | +0.15 |
| center_select | 82.52 | +0.29 |
| gate | 82.24 | +0.01 |
| local_attention | 82.23 | 0.00 |
| camera_dropout | 81.95 | −0.28 |
| whole_camera_dropout | 82.37 | +0.14 |

以上是同批两轮结果，不混用历史两轮82.20对照或十轮82.58。control固定3/1/0路为60.4983/48.6607/36.3690；camera_dropout固定3路73.0468（+12.55pp），1/0路在回执时运行中。center_select和bilinear有小幅正常精度收益，gate/local_attention不能凭短训否定；继续已有十轮、偏移和容量匹配对照。

screen_valid_pool_train、screen_valid_both_train 均退出码1，failure_category=unclassified；未收到异常栈及训练summary，不能确认与历史非有限loss为同一原因。对应clean两项、medium_valid_both_train及clean共4项被阻塞。优先只读提取两项子日志的最后异常栈，核对冻结代码和当前修复路径，另批补跑并验证真实CUDA/AMP，不将失败记为零分或算法无效，不自动重试或修改冻结队列。

### 磁盘快照

树实际分配69803437568字节（65.01 GiB），逻辑69775761178字节，158281个唯一常规文件，无跳过。挂载盘剩余4374721986560字节（3.98 TiB）。相比用户此前约25.73 GiB手动统计，约增加39.28 GiB（旧观测时间未知且分类不同，不是精确日净增；本次为首次有效自动快照）。

| 类别 | GiB |
|---|---:|
| 恢复断点 | 24.90 |
| 最终权重 | 17.01 |
| 逐点预测 | 20.36 |
| benchmark submission | 2.55 |
| 日志、指标、其他数组和文件 | 约0.20 |

普通clean每次6019个预测npy（1674114048字节分配）及6019个提交文件（209558016字节分配），两者约1.75 GiB；流式缺失评测已完成的目录不保存这两类大文件，约0.3 MiB轻量记录。分类器将时序 temporal_state.npz 归入resume类别，应与真实训练断点区分，后续修正分类而非清理时序证据。预测器对192项等待训练及283项密集评测等已计价任务估算后续毛需求1.054 TiB，另有120项评测未计价，不能当作完整容量上限或净增预测。保持活跃训练和依赖文件，常规评测优先流式，所有清理仍需独立依赖审查。

本次为真实回执读取和归档，未重跑GPU、未删除产物、未改变冻结队列。尚未逐项重审全部94份完成任务的所有细分指标；原始回执可复查。

## 2026-12-02 补充：公开纯点云参照及失败日志

用户决定：独立纯点云同协议结果尚未取得时，先引用核实的论文公开成绩判断研究空间，不等待重训才能展开分析；原独立对照仍保留，待完成后重新比较。公开成绩单独标注，不写成项目实测或匹配因果对照。

| 公开方法 | nuScenes Val mIoU % | 来源 |
|---|---:|---|
| PTv3 | 80.40 | [CVPR 2024 原论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_Point_Transformer_V3_Simpler_Faster_Stronger_CVPR_2024_paper.pdf) |
| PTv3 官方公开模型 | 80.30 | [Model Zoo](https://huggingface.co/Pointcept/PointTransformerV3) |
| PTv3（DITR 作者复现） | 79.90 | [DITR v2 Table 2/4/5](https://arxiv.org/html/2503.18944v2) |
| D-DITR | 80.90 | DITR Table 4，训练时视觉蒸馏、推理纯点 |
| D-DITR multi-dataset | 80.70 | DITR Table 4 |
| DITR DINOv2-L | 83.10 | DITR Table 5/6 |
| DITR DINOv2-g | 84.20 | DITR Table 2/6 |

本批十轮 uniform 无图73.2914，较原论文PTv3低7.11pp，较DITR复现PTv3低6.61pp，较D-DITR低7.61pp；这些是跨协议参考差值，不归因为融合机制。DITR Appendix A 室外50轮、batch12，与本批从DITR权重微调10轮、batch6不同。原论文 Appendix B Table 9 无图37.5、1路50.9、3路72.7、6路83.1；固定相机实际语义与TTA等需核对，不能用同相机数量假定条件一致。保留同批control的+36.02pp缺失增益与clean −0.55pp。后续比较独立PTv3、蒸馏、C可选视觉路径及改进dropout，目标为减小无图差距并保留有图收益。

### 用户提供的两项失败日志摘录（北京时间）

- EXP-L-RECOVERY__screen_valid_pool_train：2026-12-02 05:44:47.316 已记录 TRAIN，28130 frames/epoch，2 epochs，batch6，9376计划步，GPU0。
- EXP-L-RECOVERY__screen_valid_both_train：2026-12-02 05:50:33.190 已记录 TRAIN，同预算，GPU0。
- 两项都经过数据初始化、严格权重加载、优化器初始化，随后在冻结 `pointcloud_lab/train.py:252` 抛出 `RuntimeError: Non-finite first training loss`。明确失败类型为首步非有限loss；不是日志显示的OOM。未定位产生首个非有限值的算子，不将历史相似错误或池化掩码哨兵假设当成已验证根因。原上传的 unclassified 保留，本条补充人工日志证据。
- 下一步检查冻结和当前有效池化实现、无有效点组输出与负通道、AMP精度和梯度；在独立后续批次验证单帧/首个真实更新后补齐两失败训练及四阻塞任务。不得直接改动活动冻结队列。日志未整体上传，只归档必要摘录。
