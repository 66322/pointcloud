# D0　DITR 完整复现（nuScenes，双卡，作者条件，从头训练）

> 2026-12-25 更新　[实跑 D0 和 E01](../../../../docs/EXPERIMENTS.md#fusion50)均为单卡批量 12，已完成 50 轮。下文保留原始设计与运行条件。[E01 结果](../../../../records/experiments/v3_stage1_20261221_r02/README.md)含 9 次独立评测，旧版 `none` 仍执行图像编码。后续先复用基线。

> **12 月 15 日硬件调整**　作者原记录为两卡各 6，项目优先单卡试 12。正式 D0、F0 与 F 直接对照保持相同卡数、每卡批量、全局 12 及种子。实测用训练入口的 `--probe-batch 12`，只做 3 次更新和 2 帧验证，最多 5 批。正式运行不要传此参数。

DITR（冻结 DINOv2 + PTv3，六路相机 + LiDAR）在 nuScenes-lidarseg 16 类上的**按作者条件从头训练**。
D0 是[第 6 节](../../../docs/EXPERIMENT_PROPOSALS.md)全部融合实验与第 7 节教师实验的直接对照，
也是判断"本项目兼容权重 82.48 与作者 83.1 的 0.62 pp 差距"之外**必须存在的独立训练基线**。

- 上游：`RWTHVision/ditr` @ `f66d1da`（`paths.ditr_root`），配置 `paths.config`（作者 nuScenes image 配置）。
- 三个数分列、互不替代：作者公布 **83.1**（论文/作者）、作者日志十组终评 **83.06**、本项目旧作者权重复评 **82.48**。
- 本目录只做 D0，**不含**任何融合改进；第 6 节的候选改动应另开目录，按同一协议训练。

## 代码分工

| 文件 | 职责 |
|---|---|
| `paths.py` | `paths.local.json` 键校验与绝对化；`HF_HOME`/`HF_HUB_OFFLINE=1`、`sys.path`、`chdir(ditr_root)` |
| `pipeline.py` | 上游数据集装配、`DistributedSampler`、Mix3D collate、评测相机条件、DINO 冻结与 `train()` 后复核 |
| `setup.py` | 上游配置覆盖、DDP 包装、AdamW + 参数组、OneCycleLR、AMP、跨卡参数一致性抽查 |
| `checkpoint.py` | `model_best.pth`（只含权重+验证信息）与覆盖式 `model_resume.pth`（含 DDP 权重/优化器/调度/AMP/进度/RNG） |
| `record.py` | 混淆矩阵→指标、逐类 TP/FP/FN、`all_reduce` 折算、场景矩阵、逐轮 CSV、`summary.json`、`--self-check` |
| `train.py` | `torchrun` 训练入口（`--paths --config --out [--resume] [--epochs] [--self-check]`） |
| `evaluate.py` | 评测入口（`--condition clean\|only_front\|none --tta 1\|10 --weight --out --gpu`） |
| `configs/ditr_nuscenes_50ep.json` | 协议常量与来源（含三个基准数、作者协议来源） |
| `scripts/run_ditr_d0.sh` | 单卡实测 / 训练 / 续训 / 三条件评测 / 自检 |

## 作者协议逐项对照

| 项 | 值（本实现） | 来源 |
|---|---|---|
| 上游 / 配置 | `f66d1da` + 作者 nuScenes image 配置，不覆盖模型结构 | `docs/EXPERIMENT_PROPOSALS.md` §2.1 |
| 物理卡 / 批量 | 项目优先单卡 12。作者双卡各 6 可显式指定 `NPROC=2`。组内统一布局 | §2.1 |
| 种子 | **24549500**（每 rank 同 seed；数据顺序由 sampler 决定） | 作者 nuScenes 训练日志 |
| 初始化 | **整网初始权重为空**（不加载任何 checkpoint）；DINOv2 ViT-L/14 从 `hf_cache` 离线加载后冻结 | 作者日志「初始整网权重为空」；§2.1 |
| 冻结 | `requires_grad_(False)` + `eval()` + 覆盖 `train()`；每个 epoch `model.train()` 后 `verify_vision_frozen` 复核，首步再查梯度 | §2.1「保持推理模式」 |
| 周期 | **50 轮**，每轮普通验证 | 作者日志；§2.1 |
| 验证 | 作者 `data.val` 普通验证，六路正常、每卡 1 帧、跨卡合并混淆矩阵。原始点终评单列 | §2.1/§2.2 |
| 优化器 | AdamW，weight decay **0.005**，AMP 与 FlashAttention 用上游配置 | §2.2 |
| 学习率 | OneCycleLR 以 50 轮总步数构建，`pct_start=0.04`、`div_factor=10`、`final_div_factor=100`、`anneal_strategy=cos`；`img_enc\|block` 组 **0.0002**、其余 **0.002** | §2.2（0.0002 = 0.002 × 0.1） |
| 损失 | 上游 `criteria`（CE + 多类 Lovász 各 1），不额外加项 | §2.2 |
| 增强 | 点/图像增强全部用上游 `data.transforms`，不覆盖；Mix3D **0.8**（由 `cfg.mix_prob` 传入上游 collate） | §2.2 |
| 同步 BN | **关闭**：不调用 `convert_sync_batchnorm`，并强制 `cfg.sync_bn=False` | 作者两份 nuScenes 日志关闭同步 BN |
| 选模 | 六路正常输入普通验证全场 mIoU 最高（同分保留较早轮）→ `model/model_best.pth` | §2.1 |
| 权重留存 | 只留 `model_best.pth`；`model_resume.pth` 覆盖式，正常结束后删除 | AGENTS §4；§10.2 |
| 终评 | 6019 帧、批量 1、原始点回填；单次恒等 + 十组（五尺度 × 原/翻）分列 | §2.2/§10.2；作者日志十组终评 83.06 |
| 标签/点数 | 16 类、忽略 −1（兼容 255）、5 cm 网格、原始点回填后再计分 | §2.2；`docs/BASELINE_AND_DATAFLOW.md` |

## 与本项目其它实现 / 作者环境的差异

| 差异 | 说明 |
|---|---|
| 硬件适配与作者环境 | 作者公开日志记录"单卡优先、全局 12"，但作者机器型号、驱动、CUDA/cuDNN、timm 与 PyTorch 版本未知；跨卡行为（尤其 BN 统计）不能默认为完全等价。 |
| 不开 SyncBN | 每卡 BN 统计独立（`broadcast_buffers=False`，见下）；这是"关闭同步 BN"的直接含义，但作者 DDP 的具体参数（是否广播 buffer）未核实。 |
| 验证/终评每卡 1 帧 | 训练期验证把 6019 帧按 `range(rank, n, world)` 分给实际进程，各自 batch 1 前向，再合并混淆矩阵；终评单卡 batch 1。作者日志的验证实现细节（是否分卡、是否分片累加）只能从代码推断，未核对。 |
| 初始权重 | 项目历史的 DITR 运行都加载兼容权重（859 项 strict 匹配）；D0 **不加载**，因此点云分支、`proj_image_feat`、`seg_head` 等全部随机初始化，只有 DINOv2 是预训练。 |
| `dinov2_frozen` | 沿用**作者配置里的值**（代码不再改成项目惯用的 `False`），另加显式冻结。该开关在上游的实现细节未核实，见「未验证」。 |
| DINOv2 预训练加载 | 正式训练遵照作者协议从本地 HF 缓存取预训练权重。仅在实测时，若给定历史兼容文件，先跳过 timm 下载，再严格载入其视觉子模块。 |
| 数据顺序 / 增强随机流 | 项目历史入口用 `PairedDataset` 按 `(seed, epoch, index)` 派生增强种子；D0 不做这层包装，直接用 `DistributedSampler(seed=24549500)` + DataLoader 的 `Generator(seed+503)`。作者如何绑定增强随机流未核实。 |
| AMP 跳步 | 沿用上游/项目的 `GradScaler` 跳步处理并记录真实更新；**未做跨卡跳步同步**，改用每轮参数一致性抽查拦截分叉（见「未验证」）。 |

## 训练产物（`--out` 下）

| 文件 | 内容 |
|---|---|
| `epochs.csv` | **每轮一行**：epoch、每卡步数、全局成功更新数（累计）、AMP 跳过数（累计）、训练总损失、主损失、各参数组实际 LR、验证 loss/mIoU/mAcc/OA、逐类 IoU、逐类 TP/FP/FN、类别支持数、当前最佳与最佳轮、训练秒、验证秒、每卡显存峰值 |
| `trajectory.jsonl` | 每 20 步：epoch、batch、attempts、updates、loss、点数、各参数组 LR、墙钟秒、显存峰值 |
| `scene_confusion.npz` | rank0 汇总的场景混淆矩阵，键 `epoch_XX_clean`（150 场景 × 256），另含 `class_names`、`scenes` |
| `summary.json` | 最佳轮/最佳验证、attempts/updates、初始化（`empty` + DINOv2-L 预训练）、权重路径、协议、配置覆盖审计、来源 |
| `status.json` | running / completed / completed_short_run / failed |
| `config.py` | `cfg.dump` 的实际生效训练配置 |
| `first_step.json` | 首步验证：loss、更新到的参数、冻结审计、步数计划、协议常量 |
| `model/model_best.pth` | 验证最佳权重（评测只读它） |
| `model/model_resume.pth` | 覆盖式断点，正常结束后删除 |

`epochs.csv` 的 `train_total_loss` 与 `train_main_loss` **同值**：上游 forward 只返回一个总损失
（CE + Lovász 各 1），没有分项；`val_loss` 另行用逐片段逐点交叉熵（和/有效点数）记录，**不是**
训练目标本身。两者的口径写进 `summary.json`，避免把验证 loss 当训练目标比较。

## 评测产物（`<out>/<condition>/`）

`summary.json`：总体与逐类指标（含 TP/FP/FN/支持数）、分层（`all`、`dist_0_20`、`dist_20_40`、
`dist_40_plus`、`boundary`、`interior`、`frustum_in`、`frustum_out`）、150 场景混淆矩阵、
耗时（均值/中位/P95）、显存峰值、`test_aug_count`、`tta_pipelines`、权重记录的最佳轮与验证分；
另写 `eval_config.py` 与 `status.json`。

- `clean`：六路原始掩码。
- `only_front`：只保留 `CAM_FRONT`，其余相机 `image_mask` 关闭；模型结构与图像前向不变。
- `none`：六路 `image_mask` 全关，点上无投影走**上游缺失向量**；**不跳过视觉编码前向**（D0 原语义）。
- `--skip-vision`（真跳过视觉编码）**未实现**，只作为分析项登记在 `summary.unimplemented`。
- 视锥分层按**当前条件**的逐点投影掩码定义：`clean` 即六路原始视锥；`none` 下所有点都落在视锥外（如实记录，不另造定义）。

## 命令（服务器，工作目录为仓库根）

```bash
# 0) 自检（无数据/GPU）：import、协议常量、指标折算、TP/FP/FN
./scripts/run_ditr_d0.sh self-check

# 1) 双卡训练（50 轮，每轮验证）
./scripts/run_ditr_d0.sh train runs/ditr_d0_nuscenes_r01

# 2) 中断后续训（同一 --out；每轮末覆盖 model_resume.pth）
./scripts/run_ditr_d0.sh resume runs/ditr_d0_nuscenes_r01

# 3) 三条件评测（默认十组 TTA；也可只跑一组）
./scripts/run_ditr_d0.sh eval runs/ditr_d0_nuscenes_r01 10
./scripts/run_ditr_d0.sh eval-one runs/ditr_d0_nuscenes_r01 clean 1
```

等价的原始命令：

```bash
torchrun --standalone --nproc_per_node=1 --master_port=29531 \
  experiments/fusion/_ditr_base/train.py --paths configs/paths.local.json \
  --config experiments/fusion/_ditr_base/configs/ditr_nuscenes_50ep.json \
  --out runs/ditr_d0_nuscenes_r01

python experiments/fusion/_ditr_base/evaluate.py --paths configs/paths.local.json \
  --config experiments/fusion/_ditr_base/configs/ditr_nuscenes_50ep.json \
  --weight runs/ditr_d0_nuscenes_r01/model/model_best.pth \
  --condition clean --tta 10 --gpu 0 --out runs/ditr_d0_nuscenes_r01/eval
```

`paths.local.json` 需要：`ditr_root`、`config`、`data_root`、`hf_cache`、`info`；可选
`nuscenes_samples`（默认 `data_root/v1.0-trainval/sample.json`）。正式训练不载入历史整网权重。

实测命令带 `--probe-batch`。当 `paths.weight` 指向项目可信的 `model_best_compat.pth` 时，读取其中的 `backbone.img_enc.vit.*`，严格匹配到 `img_enc.vit`，不载入点云、融合、分割头和优化器。缺少视觉参数或维度不同会报错。来源见 `probe.json` 的 `dino` 字段。此方法只用于跑通链路，尚未验证它与原始预训练权重逐项一致。

### 准备正式训练使用的预训练缓存

在服务器的 Pointcept 环境中执行以下命令。它在 CPU 上用与 DITR 相同的 timm 调用加载 ViT。缓存缺失时会尝试联网下载约 1.22 GB 的权重文件。若服务器禁止联网，可在可联网机器用同一命令填充缓存，再把缓存目录复制到服务器。权重来源见 [timm 官方模型页](https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m/tree/main)。

```bash
ditr_cache=/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
HF_HOME="$ditr_cache" HF_HUB_CACHE="$ditr_cache/hub" HF_HUB_OFFLINE=0 \
python - <<'PY'
import timm

name = "vit_large_patch14_reg4_dinov2"
model = timm.create_model(
    name, pretrained=True, dynamic_img_size=True, num_classes=0, global_pool=""
)
print(f"loaded {name}, embed_dim={model.embed_dim}")
PY
```

`loaded vit_large_patch14_reg4_dinov2, embed_dim=1024` 表示该环境成功读取预训练参数。正式训练入口默认离线。若环境已配置其他 HF 缓存，在正式命令中显式指定上面的 `HF_HOME` 和 `HF_HUB_CACHE`。

### 在服务器确认单卡能否容纳 12 帧

在 `full_training/` 目录执行 `bash scripts/run_ditr_d0.sh probe 0 12`。0 表示空闲的物理卡，另一张用 1。未指定 `PATHS` 时依次查找本目录、仓库根目录中的 `configs/paths.local.json`，再使用仓库的 `configs/paths.server.example.json`。直接指定已有绝对路径配置也可以。

命令进入真实 D0 训练流程，最多取 5 批，完成 3 次更新后做 2 帧普通验证。保留 50 轮学习率计划。只在独立的 `runs/ditr_probe.*/` 下记录 `console.log`、`result/probe.json`、逐批记录与首步信息，不生成最佳或恢复权重。小样本不能代表整轮显存峰值，也不能估计正式 mIoU。若显存不足才用更小批量单独定位容量。不要将小批量结果当成正式对照。

## 本机已验证（无数据、无 GPU）

```bash
$ cd experiments/fusion/_ditr_base && python -m py_compile paths.py pipeline.py setup.py \
    checkpoint.py record.py train.py evaluate.py     # 通过
$ python train.py --self-check
自检通过：
  - import:paths,pipeline,setup,checkpoint
  - constants:epochs/batch/gpus/global/seed/frames
  - constants:optimizer/scheduler/mix/sync_bn/init/dino
  - baseline-and-eval-declaration
  - tp/fp/fn-and-miou/macc/oa
  - all_reduce-fold-before-metrics
  - empty-matrix-and-validation-loss
  - scene-layout-and-epoch-columns
$ python evaluate.py --self-check                # 同样 8 项通过
```

自检覆盖：协议常量与 JSON 一致（50 轮 / 每卡 12 / 单卡 / 全局 12 / seed 24549500 / 6019 帧 /
0.002 与 0.0002 / pct_start .04 / div 10 / final_div 100 / cos / wd 0.005 / mix 0.8 / 关闭 SyncBN /
空权重 / `vit_large_patch14_reg4_dinov2` 冻结）；合成混淆矩阵上的 TP/FP/FN/支持数、mIoU/mAcc/OA；
"先合并分卡矩阵再算指标 = 整块矩阵"的折算；空矩阵不产生 NaN/假满分；场景布局与逐轮表头。

## 未验证（需服务器核对）

| 项 | 现状与核对方法 |
|---|---|
| 双卡 DDP 与上游模型 | **未在真实 GPU 上跑过**。`find_unused_parameters=False`、`broadcast_buffers=False` 是保守默认值；若上游有分支在某批未用到的可训练参数，DDP 会报未使用参数错误，此时按报错提示改 `configs/ditr_nuscenes_50ep.json → protocol.distributed.find_unused_parameters` 并记录。是否与作者 DDP 参数一致**未知**。 |
| 上游 `Point` 序列化在 DDP 下是否安全 | 上游 PTv3 用自定义 `Point` 容器与 `SerializedAttention`（FlashAttention 自定义 autograd），DDP 的 reducer 只关心自动求导图。理论上安全，但**未实测**；需核对：首轮无 "Expected to have finished reduction" 报错、`assert_replicas_consistent` 不触发、`first_step.json` 的 `updated_parameters` 合理。 |
| AMP 跳步的跨卡一致性 | `GradScaler` 的跳步是**本卡**判定的；若两卡不同步跳步，参数会静默分叉。本实现每轮末做参数一致性抽查，发现分叉立即终止（不保存最佳权重）。真实跳步率（作者日志 291/637568 ≈ 0.046%）与是否出现分叉需实测。 |
| `dinov2_frozen` 的上游语义 | 本实现沿用作者配置值 + 显式冻结；若该开关在上游表示"不把 DINO 注册进 state_dict"，则 `model_best.pth` 不含 DINO 权重，评测重建时依赖 `hf_cache`（本实现正是这样重建的）。需核对 `model_state_dict` 条目数与 DINO 参数是否被保存。 |
| DINOv2 预训练是否真的从 `hf_cache` 加载 | 离线模式（`HF_HUB_OFFLINE=1` + `HF_HOME=hf_cache`）下 `build_model()` 成功即说明未联网；但仍需核对 timm 版本与权重名（`vit_large_patch14_reg4_dinov2`）能被上游构造，以及首步 loss 量级正常（随机 DINO 会明显异常）。 |
| 十组 TTA 的 transform 语义 | `--tta 10` 用上游 transform 名 `RandomScale`（固定尺度 `[s, s]`）与 `RandomFlip`（`p=1`）拼出五尺度 × 原/翻。作者 `test_cfg.aug_transform` 的**实际写法和图像/像素坐标同步细节未核实**；若上游类名或同步逻辑不同，需按作者配置改写 `evaluate.tta_pipelines`。 |
| 视锥/分层掩码 | `frustum_in/out` 用当前条件的 `image_mask`（`none` 下全为视锥外）；`boundary` 用 1 m 体素同格异类。作者是否用同一口径未核实。 |
| 续训后的随机性 | 恢复粒度是**轮**（中断最多丢一轮）；恢复的是 rank0 的 RNG，其余 rank 从自身种子重新起算，数据顺序由 `DistributedSampler(seed+epoch)` 决定。续训轨迹不保证与不中断逐位一致。 |
| 时间与资源估算 | 50 轮 + 每轮 6019 帧验证的实际墙钟、显存峰值未知；作者日志只给轮数与精度。请以首轮 `epochs.csv` 的 `train_seconds` / `val_seconds` / `peak_bytes_rank*` 外推。 |
| 数据划分与标签 | 沿用上游 `data_root` 与作者 config；本仓库不重做划分，也未在服务器核对 train/val 帧数（训练集按 DataLoader 实际步数记录）。 |

## 未实现（明确不在本次范围）

- `--skip-vision`（`none` 条件下"真跳过"视觉编码前向）只登记为分析项，未实现。
- 深度跳变、传播前后等需要逐点相机深度的分层未实现。
- 多机多卡、SyncBN 变体、作者未公开的评测实现细节未尝试复刻。

## 限制

- 训练损失只有上游返回的总损失，CE/Lovász 分项未拆分；`val_loss` 是监控用交叉熵，与训练目标不同。
- `evaluate.py` 默认要求 6019 帧；子集调试需显式 `--allow-subset`（结果不可作科研结论）。
- 训练期验证把帧按 rank 轮转切分，两卡处理的帧数可能相差 1 帧（6019 为奇数），不影响合并后的全场指标。
- 本目录不产生任何科研结论；D0 的对照价值取决于服务器实跑是否满足上表全部协议项。
