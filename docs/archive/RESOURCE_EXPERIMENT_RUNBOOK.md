# DITR 首批实验与资源执行安排

编制于 2026-11-08，Asia/Shanghai。代码从 GitHub main 的 5a9e16e 接续。
历史服务器证据截至 11 月 2 日回执，本文件的新增配置待用户在服务器执行。

2026-12-02 的专项使用[独立训练与 TTA 诊断入口](../DITR_PERFORMANCE_RUNBOOK.md)及[允许登记任务自然完成的维护交接](../PHASE4_MAINTENANCE_RUNBOOK.md)。本页历史暂停后短训流程按当次授权记录保留。

## Phase 5 常规资源检查

接续材料提供的历史单卡短训中，Workers 4 的训练约 0.60 秒/步、阻塞取数 120–200 ms。Workers 16、Prefetch 2 时约 0.4865 秒/步、取数约 0.29 ms、GPU 利用率中位数约 84%、峰值显存约 20,229 MiB。此次无该窗口的服务器原始日志与双卡稳态回执，配置选择保留其历史条件。

Phase 5 新队列的协议请求每卡 16 workers、prefetch 2。启动时可用 `--workers` 和 `--prefetch-factor` 显式覆盖。先按 affinity 与各层 cgroup 配额取较小值，为控制器、两张卡各自的主进程和一个 CPU 诊断各预留一核。训练池按每 worker 单线程计。评测保留自己的 0 DataLoader worker，并将有序 I/O 线程和一条前取线程计入卡位共享预算。

训练每卡 worker 上限取 CPU、可用内存和共享内存约束中的最小值。内存按每 worker 192 MiB 加每个前取样本 24 MiB 估算，两卡总额度留半数给主进程和其他开销。NumPy 管道只按每 worker 2 MiB 预留 IPC 共享内存。I/O pressure some avg10 ≥ 10% 时将训练 workers 至多安排为 4，并暂停并行原始读取。上述估算用于派发和排障，实际内存峰值与磁盘吞吐以配对服务器窗口为准。独立 CPU 队列使用独立目录，在已核查 CPU、内存和文件系统余量时启动。

`queue.json` 中的 `resources` 保留请求来源、预算、降配原因、冻结协议路径及派发记录。任务输出的 `loader.json` 和 `loader_resume.json` 来自构造后的 PyTorch DataLoader。0 workers 时生成 `prefetch_factor: null`、`persistent_workers: false`。CUDA 路径调用非阻塞拷贝。断点恢复沿用冻结路径并记录来源。Batch 6、共同种子、样本和更新预算沿用原协议。

训练保留有界前取、persistent workers、pinned memory、非阻塞传输和每 worker 单线程。增强前解码缓存按实际读取统计命中和请求数。评测采用同帧有限 DINO 缓存及有序 I/O，输出真实等待、帧吞吐和命中次数。D0 每帧共享原始投影和固定参考分组，历史影像分支只读取实际保留的视角。跨任务前景特征、随机增强后的视觉特征和多模型权重驻留需另外验证收益与预算。

训练总步、取数、样本/点吞吐和最高显存低频记录。既有 `profile_steps` 窗口分别累计 H2D、forward、backward、optimizer 和可观测的图像骨干、点云编码/解码、融合投影时间。模块计时可能相互包含，完整教师成本包含在总 forward。AMP 类型、FlashAttention、稀疏 CUDA、TF32 和 BF16 的改动各自需要同数据、同配置、同硬件配对。

从 Phase 5 独立检出执行本机配额与空间核查。采样时只传已知项目子进程 PID；需要 GPU 实测时移除 `--cpu-only`，工具固定查询 GPU 0/1。

~~~bash
cd /home/jovyan/zzx/pointcloud_phase5
mkdir -p audits
stamp=$(date +%Y%m%d_%H%M%S)
CUDA_VISIBLE_DEVICES='' python -m pointcloud_lab.resource_monitor --cpu-only \
  --data-path /home/jovyan/zzx/pointcloud_data --out "audits/phase5_cpu_$stamp.json"
CUDA_VISIBLE_DEVICES=0,1 python -m pointcloud_lab.resource_monitor \
  --data-path /home/jovyan/zzx/pointcloud_data --out "audits/phase5_gpu01_$stamp.json"
~~~

先核对 CPU/内存限制、`/dev/shm`、数据与缓存所在文件系统和 I/O 压力。结合已完成短训证据与双卡实际窗口决定是否改变 worker 或缓存。只为区分当前瓶颈运行必要的新配对。已结束的单项可以立即导出阶段、依赖和采样性能证据。[阶段性导出命令](../PROPOSAL_RUNBOOK.md#phase-5-机制对照与逐项回执)

### 活动队列的轻量资源观测

独立回执检出用 `python scripts/collect_server_receipts.py --run "$run" --gpu-observation` 只读物理 GPU 0 和 1，以及当前运行训练的少量数值轨迹。离线索引用同次启动的步数和累计时间差计算近期样本吞吐及 DataLoader 等待。按观测的作业种类标记同时训练、同时评测或训练/评测混跑。同一资源配置下用多次稳定观测比较，单个 GPU 样本和首次启动窗口各自保留。缺轨迹、有效 batch 或同次启动的计数时，窗口留空。

原生 SemanticKITTI 的 Pointcept DataLoader 使用张量 IPC，额外按共享内存限制派发。保留每次执行的估算上限、降配原因及实际 worker、prefetch 与 batch。现有 Phase 4 的 16/2 与 batch 6 配置从回执读取。本次暂无实际稳态窗口或新增 GPU 利用率回执。[收集与审查](../../records/server_uploads/README.md#一键收集推荐)

### 存储快照与断点预览

默认轻量收集保持原有读盘范围。排队 I/O 较低时按需启用 `--disk-snapshot`，反复使用同一同步检出保存相邻快照。Linux 报告去重后的常规文件逻辑字节、`st_blocks × 512` 分配字节、目录分配字节、分类和各评测输出构成。硬链只计一次，链接及异文件系统子树跳过。活跃目录是遍历时段观测，出现无法读取的条目、物理目录更换或队列变化时，该回执不参加净增长对比。独立记录挂载空间及相邻快照的目录净变化。

容量预警默认保留 20 GiB，可用 `--disk-warning-gib` 调整。预测按冻结任务的实际类型和留存方式估算。每项 split 训练临时计最终权重 1.31 GiB 和恢复断点 1.66 GiB，普通密集评测计 1.8 GiB。全量 nuScenes 配对缓存采用原始点序 uint8，预测载荷估算为 208,978,400 bytes。未定价任务、已在写产物、临时峰值和回收范围需结合实际空间核查。用户提供的存储约数保存在原实验记录中。[历史观测](../../records/experiments/phase4_full_20261130_r01/README.md#用户提供的服务器存储观测)

~~~bash
cd /home/jovyan/zzx/pointcloud_results_sync
git pull --ff-only origin main
run=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
receipt=$(CUDA_VISIBLE_DEVICES='' python scripts/collect_server_receipts.py --run "$run" --disk-snapshot)
command du -sh "$receipt"
mkdir -p audits
out="audits/phase4_resume_$(date -u +%Y%m%d_%H%M%S).json"
( set -o noclobber; CUDA_VISIBLE_DEVICES='' python -m pointcloud_lab.artifact_cleanup \
    --run "$run" --resume-preview > "$out" )
~~~

恢复预览读取原队列、最终模型、归档评测、暂停史和项目已登记引用。活动或未完成的整批一律保护。暂停备份保留，等待独立确认其恢复用途和归档引用。预览输出及日志只保存在同步检出的审计目录。

## Phase 4 暂停后恢复训练吞吐

历史维护记录。当前 Phase 5 接续对原 Phase 4 只进行审计和终态单项导出。以下方案仅在旧队列实际需要维护且得到独立授权时适用。先测一组 16 Workers、Prefetch 2，使用真实 Control、冻结队列的路径和训练协议、Batch 6、seed 20261101。默认预热 40 步，再计量 120 步。参考已有第 1,560 步记录与 11 月 1 日历史回执。[当前与历史证据对比](../../records/analyses/phase4_loader_throughput_20261130.md)

### 运行短训

~~~bash
set -euo pipefail
cd /home/jovyan/zzx/pointcloud
git pull --ff-only
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate pointcept-torch2.5.0-cu12.4
run=phase4_full_20261130_r01
trial=phase4_loader16_pf2_20261130_r01
nvidia-smi -i 0,1 --query-gpu=index,name,utilization.gpu,memory.used --format=csv
python -m pointcloud_lab.queue_resources --run "runs/$run" inspect
bash scripts/start_throughput.sh "$run" "$trial"
~~~

沿用正式队列实际使用的 Conda 环境。短训持有原队列锁与项目 GPU 0/1 锁，确认两卡空闲后只使用 GPU 0。首轮真实前向、反向、优化器、调度器、AMP 与原计时流程一致。运行输出只有必要配置、性能窗口、资源采样和日志，训练结束在第 160 步，模型目录不保存权重。若冻结训练入口与已审查版本不同，先对比服务器冻结入口与当前 Git 版本，确认差异后可用新试验 ID 加 `--checkout-code` 显式测试当前 checkout。报告会记载实际代码来源。

~~~bash
tail -n 20 "runs/_launch/$trial/console.log" "runs/$trial/console.log"
cat "runs/$trial/summary.json"
cat "runs/$trial/comparison_inputs.json"
~~~

`summary.json` 给出稳态秒/步、帧/秒、阻塞取数、GPU 利用率及原有 CUDA 事件统计。同步时间仅采样日志调用里的 `torch.cuda.synchronize()`，CUDA 事件沿用训练入口的原采样窗口。CPU quota、压力、内存、共享内存和两卡状态在 `resources.jsonl`。对照文件优先使用 `trajectory.jsonl`，同时保存服务器可读的旧训练协议和回执。当前基准窗口默认 1440–1560；日志仅有累计均值时精度受日志舍入影响。单卡短训的 Ceph 负载可能低于恢复双卡后的负载。

### 恢复原队列

约 0.45–0.46 秒/步且阻塞取数 10–30 ms 时，恢复同一个队列。汇总中的 `target_met` 对应每步至多 0.465 秒且取数至多 30 ms，更快也通过。已手动停止的队列用 `record-pause` 登记，登记只读核实进程和两卡空闲，再写暂停回执。若某项确认为这次主动中断、但已被旧控制器记为失败，在首次登记时增加 `--job <队列中的完整ID>`。需要主动停止仍在运行的 Phase 4 时，另用 `pause`，由旧控制器登记的 PID 和队列状态核定信号对象。

~~~bash
if python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["target_met"] else "短训尚未达到目标")' "runs/$trial/summary.json"; then
  python -m pointcloud_lab.queue_resources --run "runs/$run" record-pause &&
    python -m pointcloud_lab.queue_resources --run "runs/$run" stage --workers 16 --prefetch-factor 2 &&
    bash scripts/resume_campaign.sh "$run"
fi
~~~

默认从完整断点沿用原有效资源设置。若决定让主动暂停的两项早期训练也采用新资源，将上面的恢复命令改为 `bash scripts/resume_campaign.sh "$run" --restart-paused`，只执行一次。旧中间产物移入该次暂停的审计目录，原任务日志追加写入。已完成及已复用节点继续保留；正式任务由原快照启动。资源修订按时间及适用任务登记于 `resources/revisions/`，实际接收的配置随派发登记在 `queue.json` 中。正式产物延续原滚动断点、终态证据与依赖审查清理。主动暂停的历史断点保留在审计目录。

若仍有明显取数等待，先用资源采样检查 cgroup 限流、内存和 Ceph I/O。再用新试验 ID 单独测试 `--workers 24`，或加 `--decoded-train-cache /home/jovyan/zzx/.../decoded_train` 测已有兼容解码缓存。若取数达标而整体较慢，比较 CUDA 流时间与同步样本。恢复后读取两卡普通训练日志的稳定窗口复核。

试验结束后执行下面的轻量导出。根据收到的回执补写实际结论，再按 GitHub 同步约定提交；完整日志、缓存和断点留在服务器。

~~~bash
python -m pointcloud_lab.export_record --run "runs/$trial" \
  --record "records/experiments/$run/$trial"
~~~

## 首批可以启动的五组

共同协议为 seed 20261101、单模型单卡 batch 6、十轮、46,880 次计划迭代。
从原兼容权重重新开始十轮 OneCycle，保持原增强、损失、DINO 冻结和最后权重 TTA。

| 方案编号 | 入口方法 | 处理 | 直接比较 |
|---|---|---|---|
| N000 | control | 原 DITR 继续训练 | 正常输入和缺相机的同预算对照 |
| M0 | camera_dropout | 每台相机独立 p=0.2 掉线 | 对 N000，平均保留 4.8 台 |
| M1 | whole_camera_dropout | p=0.2 整组六台掉线 | 对 M0，保持相同期望可用数 |
| M11 | camera_dropout_half | 每台独立 p=0.5 | 对 M2，平均保留三台 |
| M2 | uniform_camera_dropout | k=0…6 等概率，再均匀选 k 台 | 对 M11，检验缺失分布的作用 |

每组一次正常 6,019 帧验证，加固定三路、一路、零路各一次完整验证。
首批上限为 **5 次训练＋20 次完整评测，共 25 个任务节点**。
三路仍是旧定义 [0,2,4]，一路 [0]。相机名称与输入顺序在本批有效配置中记录，
这三种条件仅用于衔接旧记录。全部 64 种命名组合在入选模型上另作 V17。
零路当前是屏蔽图像证据，尚会读图及编码，不能据此填写零相机部署时延。

旧 bilinear 在点到图像赋值处生效，随后影响各级注入，不能代替总方案中
只改 dec0 的 N08。本批因此保留上述五组，N08 待独立接好最细层入口后再跑。

旧队列中的十轮 control、whole_camera_dropout 若已完成且原始产物齐全，
新队列会复用匹配节点。旧两轮结果继续作为历史依据。
这批是总方案首轮 65 个配置中的五个，未一次性实现剩余网络路线。

## 两张卡与共享资源

| 资源 | 首批设置 | 后续调整依据 |
|---|---|---|
| GPU0、GPU1 | 每卡一个独立训练或评测进程，空闲后领下一节点 | 旧队列先完成。模型间不相互占同卡 |
| 每卡训练加载 | 4 个 spawn 进程，prefetch=1，persistent workers | CPU 配额少时降为 1–2。取数持续阻塞且 CPU 有余量时试 8 |
| worker 内部线程 | Torch/OpenCV 各 1，OMP/MKL/OpenBLAS 各 1 | 防止每个进程再开大量线程 |
| 解码缓存构建 | 默认 4 个 CPU 进程，两个 GPU 共用一个缓存目录 | 与训练同时构建时计入总 CPU 和内存预算 |
| 评测 | 每卡一个模型进程，两个任务并行。保留有序取帧、原 TTA 与同帧 DINO 缓存 | 先读已解码共享缓存，现有原始读取还可用 I/O 线程预取 |
| 主机内存 | 综合 MemAvailable、容器限制与当前使用量 | 缓存目标初选可用预算的 50%，另保留至少 16 GiB 或可用量的 25% |
| CPU 汇总与写盘 | 使用原评测器累计交并集，完成一次才导出小结果 | 逐点预测留服务器。归档不与关键训练抢大量 I/O |

CPU 配额按 cpuset/CPU quota 检查。两卡各 4 个 worker 加两个主进程，
应至少有约 12 核有效预算。主机显示很多 CPU/内存时，仍要看容器限额。
快照分别给出空闲时与训练并行时可分配的缓存构建进程数。
后者为零时，把解码构建排到 CPU 有余量的时段。
训练传输继续使用 NumPy 管道和主进程 pinned memory，避免大 Tensor 填满 /dev/shm。
大内存缓存通过文件映射与系统页缓存共享，worker 只保留当前样本和预取批次。

## 为什么先测分段耗时

11 月 1 日原始训练记录的最近 120 步约 0.458/0.463 秒每步，
累计等待取数约 0.013/0.017 秒每步。原记录尚不支持把全部 GPU 波动归于磁盘。
首次约 80 秒包含编译、加载进程启动和第一次 checkpoint，会拉高累计 ETA。

新入口在正式训练的第 21–40 次迭代采集 CUDA 事件，包含主机到显存传输、
前向/反向/优化器所在流的区间耗时。每 20 步记录最近窗口的端到端耗时和取数等待。
这 20 步属于正式训练。CUDA 流区间包含流上的空隙，不能当成纯算子时间之和。
训练摘要仍分开记计划迭代、成功更新和 AMP 跳步。

resource_stage1 启动器每 10 秒记录 GPU 利用率、显存、功耗、温度、
主机/容器内存、CPU 累计计数、缺页/交换计数和 I/O pressure。
利用率短时下跌只作定位线索，主要比较稳定窗口的秒/步或秒/帧。

| 实际读数 | 优先措施 |
|---|---|
| data_wait 持续占每步较大比例，磁盘或缺页压力高 | 共享原始帧缓存，查存储是否为网络盘，分配本地 SSD 和更多有效预取 |
| raw 文件已在内存，但 CPU 高且 JPEG 解码/投影耗时长 | 用下述已解码缓存，或在 CPU 预算内增加加载 worker |
| 等待很低，CPU 一核繁忙、GPU 呈短脉冲 | 查序列化/稀疏索引、Python 调度、同步点与 cfg.empty_cache，不继续盲增 worker |
| H2D 区间较高 | 查 pin_memory 是否生效、传输体积与 NUMA/PCIe 拓扑 |
| 显存接近上限或分配抖动 | 查有效 config、激活和点数变化。统一修改对照组的 batch，另开批次 |
| 并行后两卡均更慢 | 查总 CPU 配额、存储带宽、RAM 和容器压力，减少后台构建或预取 |

性能调整保持 batch、种子、样本、增强、损失与训练更新预算相同。
验证结果采用原评测器。调整 worker/prefetch 不改变已有按样本/epoch 设定的增强种子。

## 内存缓存如何使用

缓存调用原 NuScenesDataset.get_data，保存解码后的 uint8 图像、点云、标签、
相机投影和有效掩码，位于随机增强之前。两个 GPU 和所有 worker
读取同一份 .npy 文件，借助操作系统页缓存共用内存页。
读入后为本次增强建立可写副本，因此旋转、裁剪和颜色增强不会污染下一轮。
训练时继续实时计算 DINO 特征。

以原始 900×1600 RGB 图像为量纲例子，六路图像每帧约 24.7 MiB。
28,130 帧训练图像本身约 679 GiB，6,019 帧验证图像约 145 GiB，
另有点云、投影与标签。实际缓存大小和覆盖率以 manifest 为准。
服务器内存较大也需先算全量解码是否能容纳。

文件位于本地 SSD 时，系统可按内存压力自动回收缓存页。
若服务器已经提供属于本项目、容量充足的 RAM 文件系统，也可把缓存目录放在那里。
缓存目录独立于原始数据和 /dev/shm。新缓存开始写入后，完整成功的 manifest 才标为 ready。
构建失败保留输出供排查。读到已列入 manifest 的损坏文件时直接报错。

--max-gib 限制发布的缓存文件总量，未缓存的帧仍用原读取路径。
构建时最多另有 workers 个帧正在解码写入，磁盘和内存要为它们留出余量。
全部副本和 pinning 缓冲也计入容器内存，不能把目标缓存大小当成总峰值。

先生成资源快照，可同时查看旧任务的日志，不必再跑旧基线。

```bash
cd /home/jovyan/zzx/pointcloud
git pull --ff-only
conda activate pointcept-torch2.5.0-cu12.4
CUDA_VISIBLE_DEVICES=0,1 python -m pointcloud_lab.resource_monitor \
  --out runs/resource_inventory_20261108.json
cat runs/resource_inventory_20261108.json
df -h /home/jovyan/zzx /dev/shm
findmnt -T /home/jovyan/zzx
```

如资源允许，先缓存重复读取的验证集。以下 64 GiB 是可修改示例，
使用前按快照给出的 combined_decoded_cache_target_bytes 分配 train/val 总预算。
该示例可能只覆盖部分验证帧，不声称足够容纳整套数据。

```bash
mkdir -p /home/jovyan/zzx/pointcloud/runs/_launch/cache_val_20261108
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
CUDA_VISIBLE_DEVICES=0,1 nohup python -u -m pointcloud_lab.raw_cache \
  --paths configs/paths.local.json --split test \
  --out /home/jovyan/zzx/pointcloud_cache/decoded_val_v1 \
  --max-gib 64 --workers 4 \
  > runs/_launch/cache_val_20261108/console.log 2>&1 < /dev/null &
echo $! > runs/_launch/cache_val_20261108/pid
```

缓存 ready 后，在忽略提交的 configs/paths.local.json 中设置
decoded_val_cache 为上述目录。训练缓存用 --split train 和新目录构建，
然后设置 decoded_train_cache。两个键均可省略。
路径、标签映射、原始数据或原始读取实现变更后，为缓存另建版本。
缓存命中仍按帧 token 校验，并核对数据根目录、类、图像开关、ignore 与标签映射。
对应扰动和图像退化在缓存读取后施加，再计算当次视觉特征。
缓存路径变化只影响新队列，已经保存的旧队列继续读取自己的路径快照。

## 启动首批

旧 multi_route 的实时状态还需服务器确认。下面的 --after 会等待其终态，
随后检查 GPU0/1 空闲并查找可复用结果。旧任务已有进程时继续原任务。
缓存构建为可选提速步骤，首次正式训练不依赖一次全量缓存构建成功。
缓存首次构建与冷读成本单列，以重复评测的稳态吞吐及总用时决定是否采用。

```bash
cd /home/jovyan/zzx/pointcloud
git pull --ff-only
conda activate pointcept-torch2.5.0-cu12.4
bash scripts/start_resource_stage1.sh resource_stage1_20261108_r01 \
  --after runs/multi_route_20261101_r01
```

如旧队列的状态因机器重启仍停在 running，先按已有恢复记录处理。
不能通过重复启动首批绕过旧状态。
入口使用 nohup、断开 stdin、输出重定向、PID 和独立运行目录。
控制器退出会停止自己的资源采样，新入口首次真实更新做基本梯度和冻结检查。

如果快照显示 CPU 有效预算不足以支持两卡各 4 个加载进程，
在启动前统一修改 resource_stage1.json 的 workers，再记录新提交。
所有模型使用相同设置。若新增性能配置已启动，则在下一批应用。

启动后查看两个位置。

```bash
tail -n 20 runs/_launch/resource_stage1_20261108_r01/console.log
tail -n 20 runs/resource_stage1_20261108_r01/logs/screen_control_train.log
```

WAIT、START、first actual update、训练窗口、DONE 和失败都应有记录。
出现失败时只阻断依赖该模型的评测，其他独立节点继续。

## 后续具体次序

| 批次 | 需要接入的内容 | 首个成对实验 |
|---|---|---|
| 首批 | 本文五组，相机缺失分布与资源诊断 | N000/M0/M1，M11/M2 |
| 正常融合 | N08 仅 dec0 双线性，F1 语义查询与拒配，P1 部分旋转，I1 图像细化 | N000/N001，L0/L1，然后补 N000–N111 八格 |
| 对应 | A0 同扰动对照，A4 深度拒配，A5 全局纠偏 | A0/A4/A5，接好组合后 A6 |
| 退化 | 原始、仅坏图、仅坏点云、双坏的同帧版本 | R0/R4/R9，后接 R5/R6 |
| 缺失深化 | 纯点云解码头、同教师蒸馏、伪视觉开关 | M3/M4/M5，M3/M6/M7 |
| 联合与真实天气 | 三开关共用增强分布，跨库投影及类别映射 | J000–J111，K2/K3 与 T0/T1 |

其余 A/R/M/N 配置按总方案逐项补齐，首轮仍为每配置一个共同种子。
上述“需接入”项目前只存在研究设计和部分参考算子，不当作已可执行入口。
修复有效池化后，以新输出检查原失败方法的首次真实更新，保留旧失败记录。
它不是本文五组的前置依赖。

五组十轮共有 234,400 次计划迭代。按历史约 0.47 秒/步估算，
单算训练约 30.6 GPU 小时，两卡约 15.3 小时，实际复用项会减少。
完整评测时间用当前运行的 wall/frame 估计，20 次×6,019 帧×秒/帧÷3,600 得 GPU 小时。
排期把训练、评测和缓存构建分别计时，待首批窗口取得实测再更新 ETA。

## 本次防止重复故障的改动

| 历史问题 | 本次处理与验证边界 |
|---|---|
| timm 再读 DINO 缓存导致初始化失败 | 保留已有 checkpoint-only 结构构建和严格加载，不引入第二次下载 |
| optimizer 参数组是普通 dict，原构建器按属性读取失败 | 保留 ConfigDict 修复，检查原 optimizer/scheduler 集成测试 |
| valid_pool/both 首次 loss 非有限 | 将池化掩码的负无穷改为 dtype 有限最小值，全无效簇仍回零。测试训练态中间归约输入有限。CUDA 根因还需实测确认 |
| 非有限首次 loss 已经执行 backward | 将首次 loss 检查放到 backward 前，直接保留错误 |
| 机器重启后旧 running 字段误导接续 | 继续使用原恢复规则，旧 PID 只作历史记录。训练恢复保留 optimizer/scheduler/scaler/RNG/批次位置 |
| 导出器扫到 .interrupted 旧目录而拒绝 | 按当前 queue 引用选择产物，原归档继续保留 |
| 加载进程可能复制整套 RAM 数据 | 使用文件映射和系统共享页，缓存读取后仅为当前增强复制 |
| 替换读取入口后的绑定方法在 spawn 中回指自身 | 保存原类方法，真实 spawn 子进程测试覆盖缓存命中与未命中的读取 |
| 借用旧入口的名称但改动范围不符 | 首批排除全层 bilinear，N08 明确留给最细层实现 |

本地 CPU 检查与队列模拟只证明相应接口和控制逻辑。
本文件不包含新增服务器成绩或 GPU 利用率提升倍数。

实现依据可查 PyTorch 的 [DataLoader 文档](https://docs.pytorch.org/docs/2.15/data.html)
与 [性能调优指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)。
服务器沿用原 PyTorch 2.5 环境，新增代码使用该环境已支持的 spawn、
pin_memory、自定义 batch 和 CUDA events 接口。
