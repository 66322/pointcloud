# PTv3 纯点底座（`_ptv3_base`）

> **2026-12-21 核心批次实测更新**　本次 P0′ 已满 50 轮，117152 次更新，普通验证最佳第 45 轮 78.2045%；6019 帧原始点单次 78.4536%，十 TTA 80.0176%。点云整网的同批比较尚缺。 [完整证据及候选结论](../../../../records/analyses/core_batch_observation_20261221.md)。

**这是纯点实验的共用训练/评测底座，不是一个新的科研方案。** 它把「官方 PTv3 base 配置 + §2 纯点协议 +
逐轮记录 + 选模 + 原始点终评」装配成一个可独立启动的真实入口，供
`docs/EXPERIMENT_PROPOSALS.md` §3.2（E）、§3.3（U）、§3.6（整网）等纯点实验复用；
本轮只实现底座本身，模型/损失/增强/优化全部来自作者配置，因此它同时就是**原版对照入口**。

不改动任何已有目录；与历史入口的关系：

| 项 | 内容 |
|---|---|
| 本底座 | 官方 base 配置（`paths.ptv3_config`）+ §2 协议的新实现入口；首次实跑即 P0 同协议的"原版对照" |
| P0 | 项目历史单卡 50 轮复现（[`reproduction/ptv3/README.md`](../../../../reproduction/ptv3/README.md)）：普通验证最佳 78.17、十组 TTA 80.62、117,155 次更新；历史运行器未迁入当前分支 |
| 作者 | 论文验证 80.4 / 模型库 80.3 / 作者日志终评 80.32（十组 TTA） |
| 关系 | 本入口若跑完，应与 P0 同协议比较；**P0 与作者的既有数字不等于本入口已验证**，本机无法验证任何真实数值 |

## 协议逐项（严格，不得改）

| 项 | 值 | 出处 |
|---|---|---|
| 模型/数据 | 上游 Pointcept/DITR 检出里的官方 PTv3 base 配置，数据用 `paths["data_root"]` | 方案 §2.1 表；`paths.ptv3_config`，缺省 `<ditr_root>/configs/nuscenes/semseg-pt-v3m1-0-base.py` |
| 初始化 | 随机，不加载任何权重 | 方案 §2.1（纯点 PTv3 系列，P0 不是训练起点） |
| 周期 / batch / seed | 50 轮 / 单卡全局 12 / 28024989 | 方案 §2.1 表 |
| 优化器 | AdamW，weight_decay 0.005，AMP 开 | 方案 §2.2 优化段；作者配置 |
| 损失 | 配置自带 `criteria`：CrossEntropyLoss(1.0) + LovaszLoss(multiclass, 1.0)，ignore_index=-1 | 方案 §2.2 损失段；作者配置（代码不另拼损失） |
| LR | OneCycleLR 以 **50 轮总步数**构建：`pct_start=0.04`、`div_factor=10`、`final_div_factor=100`、cosine；block 组峰 0.0002，其余 0.002 | 方案 §2.2 优化段；作者配置 |
| 增强 | 官方 base 配置原样（z 旋转 ±π p=0.5、缩放 0.9–1.1、翻转 p=0.5、抖动 σ=0.005/clip=0.02、Mix3D p=0.8） | 方案 §2.2 点增强段；作者配置 |
| 验证 | **每轮普通验证**（官方 `data.val` 采样口径），按全场 mIoU 选最佳，`model/model_best.pth` | 方案 §2.2 验证段、§10.2 |
| 权重 | 长期只留 `model_best.pth`；训练期覆盖式 `model_resume.pth`，正常结束且记录落盘后删除 | AGENTS §4 |
| 评测 | 6019 帧原始点，批量 1，单次恒等（`test_aug_count=1`）为默认；另提供十组 TTA 分支 | 方案 §2.2、§10.2；复现 README |
| 观察点 | 第 2/6/10/20/50 轮只作过程观察，**默认禁止提前结束** | 方案 §10.2；AGENTS §3（2026-12-14 决定） |

协议常量集中在 `paths.py`，`configs/ptv3_50ep.json` 是同一协议的留档（含 P0 来源与数值、逐项 `protocol_source`）；
`paths.verify_protocol` 逐项核对，改协议必须两边同时改，否则拒绝训练。

## 目录与代码分工

| 文件 | 职责 |
|---|---|
| `paths.py` | 解析 `paths.local.json`（`ditr_root`/`data_root`/`ptv3_config`/`hf_cache`，可选 `info`/`nuscenes_samples`），协议常量与核对 |
| `pipeline.py` | 官方 base 配置原样的数据/增强、按 (seed, epoch, index) 的 RNG 隔离、批处理与 DataLoader |
| `setup.py` | 配置装配（官方配置 + 协议覆盖）、优化器/OneCycleLR、criteria/网格/划分核对、AMP |
| `checkpoint.py` | best/resume（模型+优化器+调度器+AMP+进度+RNG+最佳记录），原子写入 |
| `record.py` | 16×16 混淆矩阵、TP/FP/FN、逐轮 `epochs.csv`、场景混淆矩阵、最佳元信息 |
| `train.py` | 训练入口（`--gpu 0|1 --out --resume --paths --config`、`--self-check`） |
| `evaluate.py` | 评测入口（`--tta 1|10 --gpu --weight --out [--compare-to]`） |
| `configs/ptv3_50ep.json` | schema/id/baseline(P0)/protocol/validation_frames/eval/protocol_source |
| `scripts/run_ptv3_base.sh` | 训练 / 续训 / 评测（含十组 TTA）三条命令 |

未引入配置继承、注册表、审批/资格机制、mock 或合成批；训练与评测路径只用真实数据集与真实前向。

## 准备 `paths.local.json`（服务器本地，不入库）

仓库现有 `configs/paths.server.example.json` 没有 `ptv3_config` 键；本底座**不改公共配置**，在服务器本地
`paths.local.json` 里补上即可（缺省值见上表）：

```json
{
  "ditr_root": "/home/jovyan/zzx/pointcloud_repro/DITR",
  "data_root": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR",
  "ptv3_config": "/home/jovyan/zzx/pointcloud_repro/DITR/configs/nuscenes/semseg-pt-v3m1-0-base.py",
  "hf_cache": "/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache",
  "info": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR/info/nuscenes_infos_10sweeps_val.pkl",
  "nuscenes_samples": "/path/to/v1.0-trainval/sample.json"
}
```

`info`/`nuscenes_samples` 只用于场景标识缺失时的 `lidar_token→sample_token→scene_token` 映射；缺了会把
`scene_confusion.npz` 降级为单条全场矩阵并显式写缺失原因。

## 命令（服务器，仓库根目录）

```bash
# 训练（50 轮完整训练；GPU 0/1 二选一，单卡即全局 batch 12）
python experiments/point/_ptv3_base/train.py --paths configs/paths.local.json \
  --config experiments/point/_ptv3_base/configs/ptv3_50ep.json --gpu 0 --out runs/ptv3_base_r01

# 续训（同一 --out，必须沿用同一协议；意外中断后才用）
python experiments/point/_ptv3_base/train.py --paths configs/paths.local.json \
  --config experiments/point/_ptv3_base/configs/ptv3_50ep.json --gpu 0 --out runs/ptv3_base_r01 --resume

# 评测（读 model_best.pth；单次恒等 = test_aug_count=1，6019 帧原始点）
python experiments/point/_ptv3_base/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/_ptv3_base/configs/ptv3_50ep.json \
  --weight runs/ptv3_base_r01/model/model_best.pth --tta 1 --gpu 0 --out runs/ptv3_base_r01/eval

# 十组 TTA 分支（五尺度 0.9/0.95/1/1.05/1.1 × 原向/翻转，显式核对 test_aug_count=10）
python experiments/point/_ptv3_base/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/_ptv3_base/configs/ptv3_50ep.json \
  --weight runs/ptv3_base_r01/model/model_best.pth --tta 10 --gpu 0 \
  --out runs/ptv3_base_r01/eval_tta10 --compare-to runs/ptv3_base_r01/eval/summary.json

# 等价入口脚本（会先 cd 到仓库根目录）
bash scripts/run_ptv3_base.sh train  runs/ptv3_base_r01 0
bash scripts/run_ptv3_base.sh resume runs/ptv3_base_r01 0
bash scripts/run_ptv3_base.sh eval   runs/ptv3_base_r01 0 1     # 1|10 选 TTA 组数
```

## 产物

| 文件 | 内容 |
|---|---|
| `epochs.csv` | **每轮一行**（含首末轮）：epoch、实际训练步数、成功更新数、AMP 跳过数、训练总损失/主损失/辅助损失、各参数组 LR 首末/极值、验证 loss/mIoU/mAcc/OA、逐类 IoU/TP/FP/FN/支持数、当前最佳与最佳轮、训练/验证秒数、训练/验证显存峰值、场景矩阵信息 |
| `trajectory.jsonl` | 每 20 步：epoch/step/lr/loss/耗时（另有 attempts/updates/points/峰值显存） |
| `scene_confusion.npz` | 验证集场景混淆矩阵：`scene_id`、`matrix(uint64,N×16×16)`、`epoch`、`frame_count`（另有 `source`）；每轮覆盖写，`epoch` 键标识轮次 |
| `summary.json` | 最佳轮/最佳验证、`initialization=random`、更新数/尝试数/AMP 跳过、总耗时、权重路径、数据与网格信息、场景标识来源、命令 |
| `status.json` | running / completed / failed |
| `config.py` | `cfg.dump` 实际生效配置（含官方 base 配置的最终值） |
| `first_step.json` | 首步检查：loss 有限、合并后参数确实被更新 |
| `train.log` | 训练日志（协议、网格、每轮汇总） |
| `model/model_best.pth` | 验证 mIoU 最佳权重（评测只读它） |
| `model/model_resume.pth` | 训练期覆盖式断点；**正常结束后自动删除** |
| `eval/summary.json` | 总体/逐类/分层/逐类 TP/FP/FN/场景矩阵/耗时/峰值显存/`test_aug_count`；十组 TTA 时附与单次的差值 |

`metrics.jsonl` 不生成：按方案 §10.1 二选一，`epochs.csv` 已包含全部字段。

## 评测口径

- **每轮普通验证**在官方 `data.val` 的采样点上算 mIoU（与作者训练期 validation 一致，不做 `inverse`
  回原点），用于选模；**原始点口径**只在 `evaluate.py`（0.025 m 预采样 + 5 cm 分片 + `inverse` 回原始点）。
- 测试帧带 `fragment_list`：逐片段前向 → 按片段 `index` 累加 softmax → 总质量归一化 → `origin_segment`/`inverse`
  还原到**原始点集**；批量 1，逐帧。
- 分层用原始点坐标（2.5 cm 代表点近似）：距离 `[0,20)/[20,40)/[40,∞)` m；语义边界为 1 m 格内出现多类标签的点；
  另报 `all`/`interior`。十组 TTA 用识别出的恒等几何组坐标做分层（组号写进 `summary.json`）。
- `--tta 1` 显式把 `test_cfg.aug_transform` 置为 `[[]]` 并记录 `test_aug_count=1`；`--tta 10` 在配置自带十组时
  直接沿用，配置组数不是 10 时按 §2.2 显式构造十组（五尺度 × 原向/翻转），并在 `summary.json.tta.tta_source`
  记录来源；两种情况都核对 `test_aug_count=10` 与五尺度（对不上记 `tta_spec_verified=false`）。
- `--compare-to` 只在 `--tta 10` 时可用，要求对方 `test_aug_count=1`，输出 mIoU/mAcc/OA/逐类差值与双方口径。

## 默认禁止短训

训练默认 50 轮完整周期，第 2/6/10/20/50 轮只作过程观察（`summary.json` 的 `observation_epochs`），
**不得以第 10 轮暂时落后淘汰模型**。`--plan-epochs` 只服务"50 轮计划但人工提前观察"：
`--epochs 10 --plan-epochs 50` 会让 OneCycleLR 仍按 50 轮总步数构建；不给 `--plan-epochs` 时 `--epochs`
会被拒绝并提示。任何短训成绩不得用于排名或筛选。

## 本机已验证（Python 3.13.3 / torch 2.7.1+cpu / numpy 2.2.6，无 GPU/数据）

```text
$ python -m py_compile experiments/point/_ptv3_base/{paths,pipeline,setup,checkpoint,record,train,evaluate}.py
ok（7 个文件全部通过，无输出）

$ python -m experiments.point._ptv3_base.train --self-check
[ok] 导入本包模块（未加载上游 pointcept）
[ok] 协议常量与 configs/ptv3_50ep.json 一致 — epochs=50 batch=12 seed=28024989 lr=0.002/0.0002
     wd=0.005 pct_start=0.04 div=10.0 final=100.0 mix=0.8 frames=6019 tta=(1, 10) conditions=('clean',)
[ok] 16×16 混淆矩阵的 TP/FP/FN 与 mIoU/mAcc/OA — 25 点合成矩阵与手算一致
[ok] epochs.csv 字段完整 — 110 列（含逐类 IoU/TP/FP/FN/支持数与 LR 分组首末极值）
[ok] scene_confusion.npz 键与类型 — scene_id / matrix(uint64,2×16×16) / epoch / frame_count
[ok] 场景标识缺失时显式降级 — 样本无 scene 字段且缺少可用 info/sample.json 映射
[ok] 数据增强 RNG 隔离（结束恢复外层随机流）
[ok] 单次/十组 TTA 分支 — test_aug_count=1 → [[]]；10 → 配置十组直接用，配置缺十组时按 §2.2 显式构造并核对
自检通过：8 项（只做结构与记录函数检查，不代替真实训练/评测）
```

`--self-check` 不需要数据/GPU，只 import 本包模块、核对协议常量与记录函数（用合成 16×16 混淆矩阵手算
TP/FP/FN/mIoU/mAcc/OA 并断言），**不允许**用它代替真实训练或冒充实跑成绩。

## 未验证 / 需服务器核对

1. `paths.ptv3_config` 指向的官方 base 配置是否存在于 DITR 检出、`_base_/default_runtime.py` 是否完整；
   本机没有上游源码。
2. 官方 `NuScenesDataset` 能否直接读取 `paths["data_root"]` 的处理数据（info pkl、lidarseg/标签、token 身份、
   train 28,130 / val 6,019 帧）；不同实现的 loader 内部顺序允许不同，但逐帧点序必须一致。
3. 每轮验证用官方 `data.val`；其 `GridSample` 实际是否 0.05 m 未在本机核对（代码原样使用配置，并把
   train/val/test 实际 grid_size 写进 `summary.json.validation_grid`，不在此处改数据口径）。
4. 测试模式是否返回 `fragment_list`/`index`/`origin_segment`/`inverse`，以及 2.5 cm 预采样是否在数据集内部完成；
   键缺失时评测直接报错，不降级成合成批。另假设“一组增强 = 一个片段”（片段组数与增强组数不等即报错），
   `point_collate_fn` 与模板评测用的 `collate_fn` 在单片段上等价，且片段 `index` 覆盖全部帧点
   （任一点没有概率质量时报“存在未被片段覆盖的点”，不静默补零）。
5. 官方配置的 `test_cfg.aug_transform` 是否恰为十组五尺度 × 原/翻转：是则直接用；不是则按 §2.2 显式构造
   `RandomScale`（五尺度）+ `RandomFlip(p=1)`，但官方“确定性翻转”的轴定义仍需服务器核对（见偏差 4）。
6. `cfg.param_dicts` 是否只有 keyword=`block` 一组、optimizer 参数组数是否为 2 且顺序（其余→block）与
   `scheduler.max_lr=[0.002, 0.0002]` 对应；不一致时 `enforce_optimizer` 会报错。
7. 上游 `DefaultSegmentorV2.forward` 返回 `seg_logits`/`loss` 键（模板已用，本机未验证）；`loss` 缺失时
   验证 loss 记为 `null`，不影响 mIoU。
8. AMP 跳步语义：本实现只有成功更新才 `scheduler.step()`，AMP 跳过数逐轮记录；未与 P0 历史实现的跳步计数逐项对齐。
9. 场景标识：`data_list` 是否有 `scene_token`/`scene_name`，或 `info`+`sample.json` 映射是否可用；缺失时按上表降级。
10. 单卡 batch 12 的显存/每轮耗时（H100 未测；方案预算约 18.47 卡时/50 轮，仅作预估）、十组 TTA 约 6.88 卡时未复核。
11. 真实训练曲线、选模轮次、78.17/80.62 的可复现性：本机无数据/GPU，全部未验证。

## 需要决策的偏差（请确认后再实跑）

1. **每轮验证的数据分支**：本实现用官方 `cfg.data.val`（作者训练期普通验证）；若服务器核对其采样不是 5 cm，
   或希望验证改用 test-mode 恒等分片（与 `evaluate.py` 同口径的原始点评估），需先定口径再改。
2. **workers=16 / prefetch=2** 是项目运行时适配（作者配置 num_worker=8），只影响吞吐，不改变增强分布；
   若要求严格原样可改回 8。
3. **训练期"主损失"** 记为 CE（仅记录，优化目标仍是配置自带 criteria 的总损失），辅助项 = 总损失 − CE 推得；
   若需要逐项精确取自上游 criteria 模块，需另读上游损失实现。
4. **十组 TTA**：配置自带十组就直接沿用；否则按 §2.2 显式构造（五尺度 × 原向/翻转，`RandomScale` + `RandomFlip(p=1)`），
   `tta_source` 写明来源。官方“确定性翻转”的轴/顺序如与构造不同，需在服务器核对后决定是否拆出。
5. **场景混淆矩阵** 每轮覆盖写单个 `scene_confusion.npz`（`epoch` 键标识轮次），不保留每轮历史；
   需要逐轮场景矩阵再加低成本可扩展。
6. **评测分层坐标** 用原始点对应的 2.5 cm 代表点（`inverse` 取回），不是严格原始坐标；如需严格原始坐标需上游返回
   `origin_coord`。
7. `scripts/run_ptv3_base.sh` 提供 train/resume/eval 三条命令（eval 第 4 个参数选 1 或 10 组 TTA）。
