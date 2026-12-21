# december_full_01：重启后进度观察

> 候选分析，待独立复检。来源为用户在服务器终端手工执行命令后粘贴的输出，并非本机直接读取的服务器原始文件；不将本记录作为原始结果文件或实时状态。

## 观察范围与代码

- 批次：`runs/full_training/december_full_01`；服务器时间 2026-12-18 11:25:38 CST，随后查询批次状态。
- 服务器检出 HEAD：`2449f4075367e06851934cefa8dcab0eace1a37b`；`git status --short` 显示 3 个未跟踪的环境工具文件，未报告已跟踪文件修改；不能因此证明运行时与该提交完全一致。
- 此次观察 GPU 0、1 均为 0% 利用率、4/81559 MiB；指定模式的 `ps` 查询未匹配调度器或训练/评估脚本。它不是所有可能进程的全面证明。
- 调度器的 `GPU=1` 表示任务所需卡数，不代表物理 GPU 1；详见上述代码版本的 `full_training/scripts/launch_batch.py`。

## 任务进度

最初的状态统计为 144 项：完成 7、running 2、pending 80、blocked 54、failed 1。11:25 的逐项查询列出相同的 7 项 completed、2 项 running 和 1 项 failed；其余计数在该次观察中尚未重新自动复算。这里的单位是调度任务，包括训练与评估，并非 144 个独立训练实验。

| 任务 | 观察 |
|---|---|
| D0 | 训练日志显示 50/50 轮完成；最佳第 42 轮，训练期验证 mIoU 82.1094；第 50 轮 82.0517。 |
| F0-masked_max_valid_rows | 训练日志显示 50/50 轮完成；最佳第 43 轮，训练期验证 mIoU 81.6657；第 50 轮 81.6536。 |
| geometry-yaw、geometry-translation、geometry-visibility、geometry-timesync、geometry-multicam | 调度状态 completed；已看到各自 summary.json，指标和实验设置尚未复核。 |
| D0-eval、F0-masked_max_valid_rows-eval | 仍显示 running；此前日志只显示验证集 6019 帧的初始化，分别于 12-17 20:17:31、21:17:19 最后修改，未见终评结果。结合 11:25 进程/GPU 观察，很可能是重启遗留状态；应以实际进程及完整输出复核。 |
| rgb-_rgb_base | failed；日志报告 timm 构建 DINOv2 时未能在线或从本地缓存找到所需文件。具体缺哪个文件、下载与缓存配置是否修复仍待核查。 |

D0 最佳值与 F0 最佳值相差 0.4437 个百分点，但仅是两个训练期验证指标之差；尚未核实执行配置、随机种子、数据、选模细节的一致性，不应归因为方法效果。两项终评命令分别为 clean + TTA 10 和 clean + TTA 1，终评口径本就不同，不能直接作匹配终评比较。

## 恢复与资料缺口

- 该服务器代码版本的 `read_status` 读取各 `job_records/<job>/batch_status.json`；`dispatch` 对历史 `completed`、`failed` 和 `running` 均跳过。因此直接重新运行批调度不能可靠恢复两项残留 running 的评估或失败的 RGB 任务。不要未经核实覆盖状态、删除断点或重新提交整个队列。
- 已看到 D0 和 F0 各自的 `summary.json`、`epochs.csv`、`scene_confusion.npz`、`model/model_best.pth`，以及五个几何任务的 `summary.json`。文件存在不等于内容可读、权重可加载或评估完成；逐项数据还需核验。
- 初次状态输出中的 blocked 项包含资源/配置缺失和依赖阻塞。11:25 状态输出中部分 blocked 项未附当前 missing 信息；应核对相应状态文件与依赖，不能将所有 blocked 归为同一种故障。
- 公开仓库只应同步经检查的轻量结果、配置和记录；模型权重、数据集、缓存、机器专用配置和大型中间产物留在服务器。服务器本身无法由此工作环境直接访问，实际文件导出及 GitHub 同步需用户在服务器手动执行。
- 仅分析和归档现有实验；未启动新训练或重新评估。后续先保全记录并核实权重、终评、错误及资源，再另行商定恢复操作。
