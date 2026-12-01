# Phase 4 首批十轮结果与诊断回执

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
