# DITR Batch Size 专项

> 2026-12-05 用户最新决定：本手册为后续备选专项，第一轮已确认的项目内部实验规划跑完前统一 Batch6，不启动增大训练 batch 专项；已批准的论文原协议复现例外。第一轮结束后先与用户讨论是否启动、选择何种 batch 及匹配控制，再执行，不因显存充裕自动增大。原手册其他历史建议以此门槛为准，不更改活动队列。

研究问题是增大实际 Batch Size 能否在分割结果可接受的前提下缩短实验周转。直接对照是本专项同代码和同环境新跑的 Batch 6 DITR Control。更大的 batch 可能提高每秒处理帧数，也可能受动态点数、显存、CPU/I/O 或更少优化器更新限制。准确率与吞吐用各自配对协议判断。项目当前已有 Batch 6 回执用于背景参考。 [专项配置](../configs/training/batch_study.json)

## 第一阶段：稳定窗口与容量

- 初始批量为 6、8、12、16、18、24。从小到大探测容量。默认每臂 40 步预热、120 步稳态，均从已登记的 Phase 4 十轮 `EXP-L1__screen_control_train` 的完整兼容权重与原生六路 Control 协议冷启动。采用固定 seed 20261101、训练划分、点和图像增强、AMP、数据缓存、workers 及 prefetch。
- 同 seed 复用同一训练序列和逐样本增强。相同的步数在不同 batch 下覆盖不同数量的帧，Mix3D 的同批配对也会变化。结合窗口内实际点数、绝对吞吐和重复窗口解释。8 workers / prefetch 2 为专项起始配置，选定前可修改配置副本。入口用候选最大 batch 和两个并发任务估计 host 预算，若资源不足整组采用共同的更低设置重新配对。
- 先取得单卡 Batch 6 与候选窗口。GPU 0/1 同型号也分别登记。双卡用 `--paired` 为同一对候选生成两张卡的命令，控制同步起跑时间，再交换卡位复测。读取两张 GPU 的时间采样、CPU 核配额、CPU/I/O 压力、可用内存、DataLoader 阻塞时间与闭合窗口内的相交时间，分开报告单卡和双卡结果。
- 比较帧/s、模型点/s、步耗时、估算每轮秒数、CUDA allocated/reserved 峰值及物理卡采样显存和利用率。每轮估算为秒/步 × 实际 steps/epoch，另报告训练验证的整段耗时。记录 AMP 跳步、点数 P50/P95/最大值。失败回执保留退出码、CUDA OOM 以及已送入的最近 batch 点数。若尚未载入 batch，检查 worker/host 资源日志。未见 OOM 的短窗只证明该窗口可用，高点数窗口和整轮仍需验证。

### 后续人工执行入口

在独立干净检出和既有 Conda 环境中执行。Phase 4 自然结束并审核终态以后，先生成命令核查。下面只打印参数，不启动子进程。

```bash
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
root=/home/jovyan/zzx/pointcloud_batch_runs
python -m pointcloud_lab.batch_study screen-command --batch 6 --gpu 0 --after "$prior" --out "$root/solo_b6_r01"
```

生成命令调用 `pointcloud_lab.throughput`。实际执行示例以下列选项保持两者一致。可用 `--upstream-root` 指向已核验的同提交独立上游源码。其他命令仍按同一次配对的源码和路径执行。

```bash
python -m pointcloud_lab.throughput --mode throughput --run "$prior" \
  --job EXP-L1__screen_control_train --gpu 0 --out "$root/solo_b6_r01" \
  --batch-size 6 --batch-capacity 24 --workers 8 --prefetch-factor 2 --warmup-steps 40 --steps 120
```

`--paired-batch-trial` 允许另一张卡同步进行专项短窗。每臂持有原运行的共享控制器锁、旧版共用的 `.gpu01.controller.lock` 共享锁和对应物理卡独占锁。旧控制器和正式队列使用同一个项目锁的独占模式。锁按原顺序取，失败即退出，默认单卡窗口继续独占项目锁。诊断只在指定前序队列全部节点终态、无打开的维护窗口且目标物理卡空闲时进入。现有 Linux 子进程监督器继承所有持有的锁，并等待被收养的诊断后代退出。

每个窗口使用新输出。保留 `trial.json`、`protocol_comparison.json`、`summary.json`、`status.json`、稳态窗口与轻量资源采样。短窗无训练权重。比较结果可引用既有记录模板，汇总按同卡、同负载类型、同源和同精度配对。 [记录字段](archive/RECORD_TEMPLATE.md#ditr-性能诊断记录)

## 第二阶段：同轮数精度

从吞吐提升与显存余量均可复核的候选中选 2～3 个。默认 10 轮、原最大 LR 0.0002，所有臂从同一完整 DITR 初始权重新建优化器，沿用第一阶段已确认的训练数据、增强、精度和 loader。以最终权重完整验证 nuScenes 6019 帧 16 类，保留原 TTA，clean、3/1/0 路分别比较同条件的 Batch 6。选用统一的流式评测，保留逐类、mIoU/mAcc/OA、耗时和显存，保留滚动恢复断点及单份最终权重。换默认 batch 前建立这个新 Control 锚点。

```bash
plan=$(python -m pointcloud_lab.batch_study prepare-accuracy \
  --candidates 8 12 --out "$root/accuracy_plan_r01")
python -m pointcloud_lab.campaign --plan "$plan" --preview --preview-details
```

以上 8 和 12 为生成预览的示例。后续完成候选选择、前序终态核实和新资产路径复核后，使用现有队列入口。

```bash
python -m pointcloud_lab.campaign --plan "$plan" --paths configs/paths.local.json \
  --out "$root/accuracy_r01" --after "$prior"
```

长期训练按项目既有后台方式与恢复规则运行。paths 指向已核验的同一训练与验证资产，计划配置在首次派发前保留，恢复使用运行目录内的快照。Batch 6 使用新训练锚点，专项关闭历史 run 的自动复用。

OneCycleLR 的计划总步数为 `floor(train_frames / batch) × epochs`。调度按成功更新推进，AMP 跳步不推进。核对回执的 `scheduler.total_steps`、`pct_start`、各组峰值 LR、实际成功更新、尝试步和样本数。其余调度参数沿用实际上游配置。每轮尾部因 `drop_last` 可能丢弃少量不同帧，记录实际数量。原 LR 比较完成后，如需考查调度适配，用 `--lr-factor` 为每个候选另加一个相同 batch、相同轮数的 LR 臂，同时保留原 LR 臂和 Batch 6。先核对是否已有同协议结果。若大 batch 的精度变化与步数差异难以区分，单独登记匹配优化器更新目标的补充对照，给大 batch 增加训练步预算并统一 OneCycle 曲线，同时报告增加的样本暴露。整轮只能近似匹配时明确写出差异，精确补充需要在各臂同样启用按成功更新停止的配置。

决策依据为总墙钟收益、显存裕量、相同条件逐类退化、整体 mIoU 波动及关键鲁棒性。单一 seed 的小幅差异按方向性观察管理。若吞吐遇到平台或精度代价明显，保留更稳健的中等 batch。Batch 6 继续用于已冻结及既有匹配对照。本专项本地完成预览与测试，真实 CUDA、容量、双卡重叠、跨轮稳定性和最终精度尚待后续回执。

## 2026-12-03 专项验收

按回执的 28,130 个训练帧、`drop_last=True` 和默认 10 轮，下表为计划预算。实际成功更新按尝试步与 AMP 跳步计，实际样本和耗时以运行记录为准，恢复时分调用核对。原 LR 比较在两组最大值 0.0002 / 0.00002 下进行。可选调 LR 试验使用独立配置，并保留每一候选的原 LR 臂。

| Batch | 每轮尝试步 | 10 轮尝试步 | 每轮实用帧（计划） |
|---:|---:|---:|---:|
| 6 | 4,688 | 46,880 | 28,128 |
| 8 | 3,516 | 35,160 | 28,128 |
| 12 | 2,344 | 23,440 | 28,128 |
| 16 | 1,758 | 17,580 | 28,128 |
| 18 | 1,562 | 15,620 | 28,116 |
| 24 | 1,172 | 11,720 | 28,128 |

历史 Batch 6 成绩只作背景。同协议专项 Batch 6 需与候选一起使用同路径、同 GPU/负载区间、同实际 loader 和缓存。短窗依据冻结控制的实际配置，记录生效 Batch、frames/points、时间窗口、显存、利用率、AMP、最近 OOM 批、CPU/I/O 和双卡重叠。精度队列的 provenance 和 summary 记录 OneCycleLR、实际样本与优化器更新、AMP、训练时间及验证资源。切换后续批量时同时记录这一锚点和协议差异。 [本地验收](../records/analyses/integration_acceptance_20261203.md)
