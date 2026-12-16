# R02 Volt-S（ECCV 2026 Long Oral，单数据集）官方复现包

仓库原先没有 Volt 资产，本目录首次登记固定 commit、config SHA256、教师/学生权重 identity 与数据前提。
本包只做「官方训练入口 + 逐轮记录 + 评测 + 队列登记」，不训练、不下载权重、不 clone、不改官方文件；
协议事实全部来自固定 commit 的官方代码与 README（2026-12-15 联网核对），未核到的项写进
[阻塞](#11-阻塞已验证未验证与放行条件)。

| 文件 | 职责 |
|---|---|
| `protocol.json` | 结构化协议（逐项 `verified` + 来源 URL）、教师/学生权重 identity、阶段、队列、资源、阻塞 |
| `prepare.py` | 核对检出 commit、config SHA256、关键超参、官方代码语义、教师权重（必需）、可选学生权重、数据（含 panoptic）；写 `provenance.json` |
| `collect.py` | 解析官方 `train.log` / `test` 日志 → `metrics.csv`（`_shared.EpochCSV` 公共列 + Volt 专项列）；`--self-check` 用合成日志自检 |
| `run.sh` | `prepare` / `eval-author` / `train` / `eval-selftrain` / `collect` / `status` |

复用 `full_training/reproduction/_shared/` 的 `require_pinned`/`sha256_file`/`record`/`collect_environment`/`launch`/`EpochCSV`；
不另起管理框架，不覆盖官方 config。

## 1. 来源与许可、固定 commit

- 仓库：<https://github.com/YilmazKadir/Volt>，MIT。
- 固定 commit：`8dcd608a4d9e75e17005b85c65f8517f2cf9be50`（2026-12-15 `git ls-remote ... HEAD` 返回该值）。
- 官方 config：`configs/nuscenes/semseg-volt-distill.py`，
  SHA256 = `0c3e961d3cc9fc471d8bf40304a9fbdc1af787c45d1512bf5d689193892ab31d`（从固定 commit 下载后按 LF 归一化计算，6542 字节）。
- 基线运行配置：`configs/_base_/default_runtime.py`。
- 论文/主页/权重：<https://arxiv.org/abs/2604.19609>、<http://vision.rwth-aachen.de/Volt>、<https://huggingface.co/KadirYilmaz/Volt>。
- 仓库基于 Pointcept（README 指明 base 为 `Pointcept@04a0232b…`），训练/评测框架与 R01 同源但**各自独立检出、独立环境**。

## 2. 官方入口原文（README / 固定 commit）

```shell
# 1) 下载教师权重（必需；作者命令）
hf download KadirYilmaz/Volt --include "teacher_weights/*.pth" --local-dir weights/

# 2) 训练（NuScenes + semseg-volt-distill；-g 4 是作者示例）
sh scripts/train.sh -g 4 -d nuscenes -c semseg-volt-distill -n semseg-volt-distill

# 3) 测试（官方 wrapper；-w 默认 model_best，读取 exp/<dataset>/<name>/model/<weight>.pth）
sh scripts/test.sh -g 4 -d nuscenes -c semseg-volt-distill -n semseg-volt-distill -w model_best
```

`run.sh` 不重写协议：`train` 原样调用 `scripts/train.sh`（只把 `-g 4` 改成 `-g $GPUS`，默认 2）；
`eval-author`/`eval-selftrain` 调用 `tools/test.py`（`scripts/test.sh` 内部也是它），把 `weight` 直接指到
作者学生权重或自训 `model_best.pth`，从而**不用把作者权重复制进官方仓库**。

## 3. 协议表（作者值来自固定 commit；项目适配值单独标注）

| 项 | 作者协议（官方代码/README） | 项目适配 | 来源 / verified |
|---|---|---|---|
| 模型 | DefaultSegmentorV2 + Volt-S：`embed_dim=384`、`depth=12`、`num_heads=6`、`mlp_ratio=4`、`qk_norm=True`、`drop_path=0.3`、`stride=5`、`kernel_size=5`、`increase_drop_path=True`、`up_mlp_dim=128`、`in_channels=4`、`backbone_out_channels=128`。README 未给参数量 | 同（0.05 m 体素 ⇒ 单 Token 约 0.25 m 立方体积） | config / README；`verified: true` |
| 轮数 | `epoch = 50`、`eval_epoch = 50` ⇒ `max_epoch = eval_epoch = 50`、`data.train.loop = 1`；每轮遍历训练集一次 | 同（50 轮完整训练，不提前结束） | config / `pointcept/engines/train.py` / `defaults.py`；`verified: true` |
| 验证频率 | `evaluate=True`，每轮 `SemSegEvaluator.after_epoch` 调 `eval()`；**用 EMA 权重**验证 | 同；`metrics.csv` 每轮一行 | `pointcept/engines/hooks/evaluator.py`；`verified: true` |
| batch | `batch_size = 16`（全局）、`num_worker = 24`（全局）；`batch_size_per_gpu = batch_size // world_size`；`gradient_accumulation_steps = 1`（默认，config 未覆盖） | 两卡全局 16（每卡 8；worker 每卡 12）。DDP rank 2≠作者 4，登记为硬件适配差异 | config / `default_runtime.py` / `defaults.py`；`verified: true` |
| 优化器 | AdamW `lr=0.002`、`weight_decay=0.05`；`param_dicts=None`（无分层学习率） | 同 | config；`verified: true` |
| 调度 | OneCycleLR：`max_lr=optimizer['lr']=0.002`、`pct_start=0.04`、`cos`、`div_factor=10`、`final_div_factor=100`；`total_steps = len(train_loader)*eval_epoch // gradient_accumulation_steps` | 同（两卡/四卡每轮 1758 步一致） | config / `engines/train.py`；`verified: true` |
| 损失 | 监督：CE(`loss_weight=1.0`, `label_smoothing=0.1`, `ignore_index=-1`) + Lovasz(`multiclass`, 1.0)；蒸馏：教师 seg_logits 的 **argmax 硬标签**为目标，独立 `distill_heads` 线性头，同一 criteria 计算 `distill_loss`；**总 loss = 0.5×监督 + 0.5×蒸馏**；教师 `no_grad`/冻结/eval | 原样保留作者实现（不改损失） | config / `pointcept/models/default.py`；`verified: true` |
| 教师 | `DefaultSegmentor + SpUNet-v1m1`，`in_channels=4`，`channels=(32,64,128,256,256,128,96,96)`，`layers=(2,3,4,6,2,2,2,2)`；权重 `weights/teacher_weights/nuscenes_unet_teacher.pth`（配置内相对路径，相对官方仓库根） | 必须放到 `<官方检出>/weights/teacher_weights/`；本包不复制/不改路径 | config / `pointcept/models/default.py` / README；`verified: true` |
| EMA | `use_ema=True`、`ema_decay=0.999`；每次成功 `optimizer.step` 后更新 EMA；验证/精测都用 EMA；`model_best.pth` 同时存 `state_dict` 与 `ema_state_dict` | 同（AMP 跳步时不更新 EMA，与作者一致） | config / `default_runtime.py` / `engines/train.py`；`verified: true` |
| 精度 | `enable_amp=True`、`amp_dtype='float16'`；`sync_bn=False`、`clip_grad=None`；无梯度累积 | 同 | config / `default_runtime.py`；`verified: true` |
| 增强 | `mix_prob=0.85`；RandomRotate(z ±1 rad, p=.5)、RandomRotate(x/y ±1/64 rad, p=.5)、`PointClipDistance(max_dist=70, z∈[-4,2])`、RandomScale(.9–1.1)、RandomFlip(.5)、RandomJitter(σ=.005, clip=.02)、GridSample(0.05)、`SphereCrop(sample_rate=0.6, mode='random')`；特征 coord+strength（4 通道） | 同（与 R01 的增强不同，不能混用） | config / `engines/train.py`；`verified: true` |
| seed | `seed = None`：随机生成并写入 `<save_path>/config.py` 与日志 Config 段；**作者未公布实跑 seed** | 待决策：保持随机（与作者一致）或固定项目值（计划未给，需用户确认） | `default_runtime.py` / `defaults.py` / `pointcept/utils/env.py`；`verified: true`（事实） |
| 选模 | 每轮 EMA 验证 mIoU；超过历史最佳时复制为 `model/model_best.pth`；训练结束 `PreciseEvaluator(test_last=False)` 加载 best 的 `ema_state_dict` 跑精测；`save_freq=None` 不存 `epoch_*` | 长期只保留 `model_best.pth`（含 EMA 状态） | config hooks / `pointcept/engines/hooks/misc.py`；`verified: true` |
| 精测 TTA | `test_cfg`：`PointClipDistance(70,-4,2)` → `GridSample(0.025, train, return_inverse=True)` → `GridSample(0.05, test)`；`aug_transform` 共 **10 组**（5 尺度 0.9/0.95/1.0/1.05/1.1 × {原向, RandomFlip(p=1)}）；累加后 argmax，用 `inverse` 回填原始点 | 同；`epoch=precise` 行记录 10 TTA，与训练期普通验证分开 | config / `pointcept/engines/test.py` / `scripts/test.sh`；`verified: true` |
| 评测数据 | `data.test.split='val'`（6,019 帧）；16 类、`ignore_index=-1` | 同；公共诊断统一到 §6.2 口径（单次变换） | config / `pointcept/engines/hooks/evaluator.py`；`verified: true` |
| 数据（关键） | v1.0-trainval、10 sweeps；`data_root='data/nuscenes'`；作者预处理在 info 每条记录额外写 `gt_panoptic_path`；`NuScenesDataset.get_data` 在 train/val **无条件** `np.load(data_root/raw/<gt_panoptic_path>)['data'] % 1000` 读 instance。语义配置 `Collect` 只取 coord/grid_coord/segment，**instance 不进模型/损失，但文件缺失会在取数时报错** | 现有 `nuScenes_DITR` 预处理大概率无该键 ⇒ 需在**独立新目录**重跑作者预处理（命令见 §11），不覆盖现有数据 | README 预处理段 / `pointcept/datasets/nuscenes.py` / `preprocess_nuscenes_info.py`；`verified: true` |

期望训练/验证帧数 28,130 / 6,019 来自计划文件与项目统计（非官方文件，`verified: false`），
若 `prepare.py --data-root` 读出的实际条数不同，会作为 `[WARN]` 记录。

## 4. 权重与 SHA256

| 名称 | 用途 | URL | 字节 | SHA256 |
|---|---|---|---|---|
| `teacher_weights/nuscenes_unet_teacher.pth` | 训练蒸馏教师（**训练硬依赖**），须位于 `<repo>/weights/teacher_weights/nuscenes_unet_teacher.pth` | `https://huggingface.co/KadirYilmaz/Volt/resolve/main/teacher_weights/nuscenes_unet_teacher.pth` | 470,152,666 | `3069c1c4d98cd3a57c566172091bade46ee73d7592713cfe5d7bb5c5d4967dce` |
| `Volt_experiments/single_dataset/nuscenes/model/model_best.pth` | 作者学生权重（仅评测：普通 + 10 TTA 精测） | `https://huggingface.co/KadirYilmaz/Volt/resolve/main/Volt_experiments/single_dataset/nuscenes/model/model_best.pth` | 377,786,589 | `ea30225795465cf46e135ac86ee7cd7fdd6cd29d6f4dbed3335550bab90f1dbb` |
| `<repo>/exp/nuscenes/<NAME>/model/model_best.pth` | 自训最佳权重（含 `ema_state_dict`） | 本地 | — | 训练结束后人工补登 |

identity 来自 HF API 文件树（LFS sha256/size）；本包**不下载**。作者权重 81.1 为 README 单数据集表的值
（不是多数据集 81.8/82.2），且 README 未注明是否含 10 TTA，需实测区分。

## 5. 阶段划分与队列登记

| 阶段 ID | 目标 | 依赖 | 产物 | 入口 |
|---|---|---|---|---|
| `R02-AUTHOR-EVAL` | 作者 Volt-S 单数据集权重复评（普通 + 10 TTA） | 检出、作者学生权重（校验） | `runs/eval_author/test_author.log`、`metrics.csv(stage=eval_author)` | `run.sh eval-author` |
| `R02-SELFTRAIN` | Volt-S 50 轮蒸馏训练（作者协议，两卡） | prepare 通过（含**教师权重**与 **panoptic 数据**）、官方 uv 环境 | `<repo>/exp/nuscenes/<NAME>/model/model_best.pth`、`runs/train/console.log`、`metrics.csv(stage=train)` | `run.sh train` |
| `R02-BEST-EVAL` | 自训最佳权重普通 + 10 TTA 精测 | `R02-SELFTRAIN` 的 best | `runs/eval_selftrain/*` | `run.sh eval-selftrain` |

`prepare.py` 是训练/评测前闸门：缺教师权重、缺 `gt_panoptic_path`、protocol 不匹配都会返回非 0 并拒绝训练；
`[BLOCK]` 段是不阻止 prepare 通过、但放行前必须人工处理的已知事项。

## 6. 命令（服务器，独立 uv 环境内）

```bash
export VOLT_REPO=/home/jovyan/zzx/pointcloud_repro/Volt
export NUSCENES_DATA=/home/jovyan/zzx/pointcloud_data/processed/nuScenes_Volt      # 含 panoptic 的新目录
export PYTHON=$VOLT_REPO/.venv/bin/python

bash full_training/reproduction/R02_volt/run.sh prepare
bash full_training/reproduction/R02_volt/run.sh status

bash full_training/reproduction/R02_volt/run.sh train            # 50 轮，两卡，全局 batch 16
bash full_training/reproduction/R02_volt/run.sh eval-selftrain   # 自训 best 普通+10 TTA

AUTHOR_WEIGHT=<下载的 Volt model_best.pth> bash full_training/reproduction/R02_volt/run.sh eval-author
bash full_training/reproduction/R02_volt/run.sh collect train <log> <out>
```

本机可先跑（不联网、不读大文件）：

```bash
python full_training/reproduction/R02_volt/prepare.py --dry-run
python full_training/reproduction/R02_volt/collect.py --self-check
python -m py_compile full_training/reproduction/R02_volt/prepare.py full_training/reproduction/R02_volt/collect.py
bash -n full_training/reproduction/R02_volt/run.sh
```

## 7. 逐轮记录解析方式

与 R01 同一套 Pointcept 日志格式（固定 commit 核实）：

```
Train: [1/50][1/1758] Data 0.12 (0.12) Batch 0.45 (0.45) Remain 06:12:33 loss: 2.3456 Lr: 0.00020
Train result: loss: 2.0123
>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>
Test: [100/100] Loss 1.2345
Val result: mIoU/mAcc/allAcc 0.7000/0.8000/0.9000.
Class_0-barrier Result: iou/accuracy 0.5000/0.6000
<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<
Best validation mIoU updated to: 0.7000
>>>>>>>>>>>>>>>> Start Precise Evaluation >>>>>>>>>>>>>>>>
... Val result: mIoU/mAcc/allAcc 0.8110/... (10 TTA)
```

字段映射同 R01：`train_loss`、`lr`（`param_groups[0]`）、`updates`（轮次×迭代数，名义步；EMA 每步更新）、
`train_seconds`（data+batch 平均×迭代数，估计值）、`val_loss`（Test 行均值）、`val_*`（百分数）、
`best_epoch/best_val_miou`、`extra.class_iou`；精测行 `epoch=precise` 只填 `precise_*` 与 `extra.test_aug_count=10`。

Volt 专项列 `frame_tokens`、`points_per_token`、`token_size_m`、`attn_ms`、`boundary_error_pre_m`、
`boundary_error_post_m`、`distill_loss` 由后续独立诊断写入，`collect.py` **保持空白**：
官方训练 forward 只返回总 loss（蒸馏损失无单独输出），日志也没有 token/耗时，填任何数值都是编造。
无法识别任何官方行时显式报错退出。

## 8. 公共诊断挂接（§6.2 统一口径）

可复用资产与 R01 相同：`full_training/experiments/point/_ptv3_base/evaluate.py`（6,019 帧原始点、普通/十 TTA、
距离/边界/场景/耗时/显存）、`pointcloud_lab/diagnostics_suite.py::compute_strata_masks`（距离、密度、边界、深度突变、
可见性分层）、`pointcloud_lab/metrics.py`（16×16 混淆与逐类定义）。

缺的适配（本包不实现，属后续诊断阶段）：

1. **官方结果→原始点适配器**：Volt 官方 tester 产物在自身 `save_path/result`，需按 `lidar_token` 对齐到 6,019 帧
   清单并核对 token/原点顺序 hash；`_ptv3_base/evaluate.py` 绑定项目 PTv3 包装模型，不能直接加载官方 Volt 权重。
2. **70 m 裁剪的未覆盖点**：官方 val/test 变换含 `PointClipDistance(70, -4, 2)`，裁剪掉的原始点既不属于
   模型输入也不可能被预测；需要按计划 §6.2 明确统计"未覆盖点数/全场覆盖率"，不能悄悄丢弃。
3. **EMA 权重口径**：官方精测读 `ema_state_dict`；公共诊断必须显式记录用 EMA 还是原始 `state_dict`，
   两者不混算。本包评测入口用官方 `tools/test.py`（即 EMA 口径），不另建权重选择。

## 9. 专项诊断（Volt：体积 Token 与蒸馏）

| 专项量 | 定义/分母 | 阶段 | 状态 |
|---|---|---|---|
| 每帧 Token 数 | 0.05 m 体素经 `stride=5,kernel_size=5` 切块后的非空 Token 数；分母为该帧在 70 m 裁剪内、0.05 m 体素化后的非空体素数 | 固定权重诊断（作者学生权重 + 自训 best） | `frame_tokens` 列已留；需 forward 钩子（缺） |
| 每 Token 点数/类别混杂度 | 每个 Token 聚合的原始点数；Token 内 GT 类别熵/多数类占比（分母：Token 内有效标注点） | 同上 | `points_per_token` 列已留；需 token 索引与 GT 对齐（缺） |
| Token 尺寸 | 物理边长 = `stride × 0.05 m ≈ 0.25 m`（config 推导）；实际覆盖体积按非空格数统计 | 同上 | `token_size_m` 列已留（常量 0.25，可由 config 推导，仍需实测对照） |
| 注意力耗时 | 12 层全局注意力 CUDA event 计时（前向），按层/整体；固定 batch 与帧集合 | 同上 | `attn_ms` 列已留；需 profiler 适配 |
| 解码前后边界误差 | 上采样（单转置卷积 + 线性头）后预测边界与 GT 语义边界的距离误差；对比 Token 网格上 argmax 的边界误差（分母：边界带内有效点） | 同上 | `boundary_error_pre/post_m` 列已留；需定义边界带并复用 `diagnostics_suite` 边界 mask（缺） |
| 教师-学生逐类差/蒸馏损失 | 同一帧同一 Token 空间上教师（SpUNet）与学生逐类 IoU 差；蒸馏损失=教师 argmax 标签上的 CE(.1)+Lovasz（作者实现），**官方日志无此分项** | 同上 | `distill_loss` 列已留；需独立前向诊断入口（不改官方文件），本包只登记缺口 |
| 小目标/近邻 | 行人、自行车、摩托车、交通锥等逐类 IoU；Token 是否把相邻小目标混入同一 Token（按实例统计混合率） | 同上 | 需实例定义；当前无实现 |

科研问题（照计划 §2 R02）：体积 Token 是否更适合作为跨模态交互单位；Token 聚合会不会弱化小目标、边界或近邻物体；
蒸馏教师贡献多大。后续候选对照（独立机制实验，不冒称原论文复现）：同一 Volt-S 有/无教师重训；同一 Token 空间接入
视觉特征，与 DITR 四层注入比较——不能同时改多个未知因素后直接归因。

## 10. 已验证 / 未验证

已验证（联网 + 固定 commit 代码）：

- commit `8dcd608…` 是上游 HEAD；config SHA256 已登记；
- 50 轮 / 全局 batch 16 / 每卡=全局÷卡数 / 无梯度累积；
- AdamW .002、WD .05；OneCycle .04/cos/10/100，`total_steps=len(train_loader)*eval_epoch//grad_accum`；
- CE(label_smoothing .1)+Lovasz；蒸馏 0.5/0.5、教师 argmax 硬标签、独立 distill_heads、教师冻结 no_grad；
- EMA 0.999 每个优化步更新，验证/精测都用 EMA；
- 增强含 `PointClipDistance(70,-4,2)` 与 `SphereCrop(0.6)`；Mix3D .85；0.05 m 体素；
- 每轮验证 + 按 mIoU 选模 + 训练结束 10 组 TTA 精测（5 尺度×翻转）；
- 预处理必须写 `gt_panoptic_path`，dataset 取数时无条件读取（语义损失不用 instance）；
- 教师 470,152,666 字节 / SHA256，学生 377,786,589 字节 / SHA256；README 单数据集 81.1。

未验证：

- 81.1 对应普通验证还是 10 TTA 精测（README 未注明）；
- Volt-S 参数量、显存、卡时（官方无公开数值，本机无 GPU 未实测）；
- 28,130 / 6,019 帧数（项目统计）；
- 服务器数据是否含 panoptic 与 `gt_panoptic_path`。

## 11. 阻塞：已验证未验证与放行条件

| ID | 缺什么 | 需要什么才能放行 |
|---|---|---|
| R02-B1 | 含 `gt_panoptic_path` 的预处理 pkl 与 `raw/panoptic` 文件（现有 `nuScenes_DITR` 大概率没有） | 在**独立新目录**跑官方预处理（不覆盖现有数据）：<br>`uv run --no-project --python 3.12 --with nuscenes-devkit python pointcept/datasets/preprocessing/nuscenes/preprocess_nuscenes_info.py --dataset_root <原始 nuScenes> --output_root <新目录>`；然后 `run.sh prepare` 核对 pkl 首条记录与 raw/lidar、raw/lidarseg、raw/panoptic |
| R02-B2 | 教师权重未下载（只登记 URL/SHA） | 下载 470,152,666 字节文件到 `<repo>/weights/teacher_weights/nuscenes_unet_teacher.pth`，`run.sh prepare` 校验 SHA256 通过 |
| R02-B3 | 独立环境未在 H800 建立：`pyproject.toml` 固定 Python 3.12、torch 2.8.0+cu126、spconv-cu126、flash-attn、torch-scatter/cluster、pointops/pointgroup-ops/pointseg | `uv sync` 建独立 `.venv`（不复用 DITR/LitePT 环境），在 H800 上验证 CUDA 算子并跑真实单帧冒烟 |
| R02-B4 | 作者 seed 未公布，计划未给项目 seed | 用户决策：保持随机（与作者一致）或固定项目值；不得标成作者 seed |
| R02-B5 | 蒸馏损失/教师-学生逐类差无法从官方日志读出（forward 只返回总 loss） | 后续独立诊断入口（不改官方文件）在固定权重上做前向；本包只登记缺口，不填数值 |

## 12. 与计划文件不一致处 / 需用户决策

1. 计划 §1/§2 的值（50 轮、全局 16、AdamW .002、WD .05、OneCycle .04/10/100、作者 UNet 教师、panoptic 预处理）
   与官方 config/README 一致，已逐项登记；计划未写的细节已补：CE `label_smoothing=0.1`、蒸馏 0.5/0.5 且目标为
   教师 argmax 硬标签、EMA 0.999（验证/精测都用 EMA）、训练含 `PointClipDistance(70)` 与 `SphereCrop(0.6)`。
2. **README 与代码不一致**：README News（2026-06-13）称「no longer depends on spconv」，但
   `pointcept/engines/train.py` 仍 `import spconv` 且 `pyproject.toml` 仍列 `spconv-cu126`；本包以代码为准，
   环境按 pyproject 装（R02-B3）。
3. 计划 R02 目标写「val 81.1」：官方 README 单数据集表为 81.1；多数据集 81.8/82.2 不作为本任务目标，已登记。
4. 计划未写 seed 处理：官方 `seed=None`（随机并记录），R02 无项目 seed 建议值 → 需用户决策。
5. 需用户决策：①是否允许为 Volt 建独立 uv 环境（Python 3.12/torch 2.8，与现有环境不同）；②panoptic 预处理新目录
   放在 `/home/jovyan/zzx/pointcloud_data/processed/` 下哪个路径；③作者 seed 处理方式；④教师权重/学生权重下载位置。
