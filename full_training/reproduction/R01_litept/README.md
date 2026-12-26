# R01 LitePT-S（CVPR 2026 Highlight）官方复现包

本目录只做「官方训练入口 + 逐轮记录 + 评测 + 队列登记」，不训练、不下载权重、不 clone、不改官方文件、
不创建全局 config 覆盖。协议事实全部来自固定 commit 的官方代码与 README（2026-12-15 联网核对），
未核到的项写进[阻塞](#11-阻塞已验证未验证与放行条件)并保持 `verified: false`。

| 文件 | 职责 |
|---|---|
| `protocol.json` | 结构化协议（逐项 `verified` + 来源 URL）、权重 identity、阶段、队列、资源、阻塞 |
| `prepare.py` | 核对官方检出 commit、config SHA256、关键超参、官方代码语义、可选作者权重、数据；写 `provenance.json` |
| `collect.py` | 解析官方 `train.log` / `test` 日志 → `metrics.csv`（`_shared.EpochCSV` 公共列 + LitePT 专项列）；`--self-check` 用合成日志自检 |
| `run.sh` | `prepare` / `eval-author` / `train` / `eval-selftrain` / `collect` / `status` |

复用项目已有资产（不另写一套）：`pointcloud_lab/point_backbones.py` 的 `LITEPT_COMMIT`、`litept_source`；
`scripts/check_litept_resources.py` 的官方 config SHA256、作者权重 revision/字节/SHA256 与校验函数；
`full_training/reproduction/_shared/` 的 `require_pinned`/`git_head`/`sha256_file`/`record`/`collect_environment`/`write_json`/`EPOCH_CSV`/`launch`。

## 1. 来源与许可、固定 commit

- 仓库：<https://github.com/prs-eth/LitePT>，MIT。
- 固定 commit：`436d04801c8151faebe66a1b2d368a9711e7e6aa`（2026-12-15 `git ls-remote ... HEAD` 返回该值，
  与项目既有常量 `LITEPT_COMMIT`、`docs/PROPOSAL_RUNBOOK.md` 的 pin 一致）。
- 官方 config：`configs/nuscenes/semseg-litept-small-v1m1.py`，
  SHA256 = `9cf4aafc4955cb3356b9ff124fd325a142148a52cd37d113620a47b7a9ca826b`（与 `check_litept_resources.py` 登记值一致；LF 归一化后 7155 字节）。
- 基线运行配置：`configs/_base_/default_runtime.py`。
- 论文/主页/权重：<https://arxiv.org/abs/2512.13689>、<https://litept.github.io/>、<https://huggingface.co/prs-eth/LitePT>。

## 2. 官方入口原文（README，固定 commit）

```shell
# 训练（NuScenes + LitePT-S；-g 4 是作者示例）
sh scripts/train.sh -g 4 -d nuscenes -c semseg-litept-small-v1m1 -n semseg-litept-small-v1m1

# 测试（训练流程结束时 PreciseEvaluator 会自动跑一次；也可单独跑）
export PYTHONPATH=./
python tools/test.py --config-file configs/nuscenes/semseg-litept-small-v1m1.py --num-gpus 4 \
  --options save_path=exp/nuscenes/semseg-litept-small-v1m1 \
  weight=exp/nuscenes/semseg-litept-small-v1m1/model/model_best.pth
```

`run.sh` 不重写协议：`train` 原样调用 `scripts/train.sh`（只把 `-g 4` 改成 `-g $GPUS`，默认 2），
`eval-author`/`eval-selftrain` 调用同一 `tools/test.py`，只是把 `weight` 指到作者权重或自训 `model_best.pth`。

## 3. 协议表（作者值来自固定 commit；项目适配值单独标注）

| 项 | 作者协议（官方代码/README） | 项目适配 | 来源 / verified |
|---|---|---|---|
| 模型 | LitePT-S，12.7M；`enc_depths=(2,2,2,6,2)`，`enc_channels=(36,72,144,252,504)`，`enc_conv=(T,T,T,F,F)`，`enc_attn=(F,F,F,T,T)`，`dec_depths=(0,0,0,0)`，`backbone_out_channels=72`，`in_channels=4`，`drop_path=0.3` | 同 | config + README；`verified: true` |
| 轮数 | `epoch = 50`，`eval_epoch = 50` ⇒ `max_epoch = eval_epoch = 50`，`data.train.loop = epoch//eval_epoch = 1`；共 50 轮、每轮遍历训练集一次 | 同（50 轮完整训练，不提前结束） | config / `engines/train.py` / `engines/defaults.py`；`verified: true` |
| 验证频率 | `evaluate=True`，`SemSegEvaluator.after_epoch` 每轮调用 `eval()`；不是只在第 50 轮验证 | 同；`metrics.csv` 每轮一行 | `engines/hooks/evaluator.py`；`verified: true` |
| batch | `batch_size = 12`（全局）、`num_worker = 24`（全局）；`batch_size_per_gpu = batch_size // world_size`；`gradient_accumulation_steps` 不存在 ⇒ 无梯度累积 | 两卡全局 12（每卡 6；worker 每卡 12）。DDP rank 2≠作者 4，登记为硬件适配差异 | config / `engines/defaults.py`；`verified: true` |
| 优化器 | AdamW `lr=0.002`，`weight_decay=0.005`；`param_dicts=[dict(keyword="block", lr=0.0002)]` ⇒ 名字含 `block` 的参数用 0.0002 | 同 | config / `utils/optimizer.py`；`verified: true` |
| 调度 | OneCycleLR：`max_lr=[0.002, 0.0002]`、`pct_start=0.04`、`anneal_strategy="cos"`、`div_factor=10`、`final_div_factor=100`；`total_steps = len(train_loader) * eval_epoch` | 同（步数由真实 `len(train_loader)` 决定，两卡/四卡每轮 2344 步一致） | config / `engines/train.py` / `utils/scheduler.py`；`verified: true` |
| 损失 | `CrossEntropyLoss(1.0, ignore_index=-1)` + `LovaszLoss(multiclass, 1.0, ignore_index=-1)`；forward 只返回总 loss | 同；`metrics.csv` 的 `loss_parts` 留空 | config / `models/default.py`；`verified: true` |
| 增强 | `mix_prob=0.8`（Mix3D，collate 阶段）；RandomRotate(z, ±1 rad, p=.5)、RandomScale(.9–1.1)、RandomFlip(.5)、RandomJitter(σ=.005, clip=.02)、GridSample(0.05, train)；**无 SphereCrop**；特征 coord+strength（强度/255，4 通道） | 同 | config / `engines/train.py`；`verified: true` |
| 精度 | `enable_amp=True`、`amp_dtype='float16'`；`sync_bn=False`、`clip_grad=None` | 同 | config + `_base_/default_runtime.py`；`verified: true` |
| seed | `seed = None`：`default_config_parser` 在 None 时 `get_random_seed()` 生成，写进 `<save_path>/config.py` 与日志 Config 段；**作者未公布实跑 seed** | 与作者一致（随机并记录）或固定项目值 `28024989`（**待用户确认，不能标成作者 seed**） | `_base_/default_runtime.py` / `engines/defaults.py` / `utils/env.py`；`verified: true`（事实），项目值待定 |
| 选模 | 每轮验证 mIoU；超过历史最佳时把 `model_last.pth` 复制为 `model/model_best.pth`；训练结束 `PreciseEvaluator(test_last=False)` 加载 best | 长期只保留 `model_best.pth`；`save_freq=3` 产生的 `epoch_*.pth` 在确认后清理（项目规范） | config hooks / `engines/hooks/misc.py`；`verified: true` |
| 精测 TTA | `test_cfg`：先 `GridSample(0.025, train, return_inverse=True)` 预采样，再 `GridSample(0.05, test)` 体素化；`aug_transform` 共 **10 组**（5 尺度 0.9/0.95/1.0/1.05/1.1 × {原向, RandomFlip(p=1)}），累加后 argmax，用 `inverse` 回填原始点 | 同；`stage=precise` 行记录 10 TTA 结果，与训练期普通验证分开 | config / `engines/test.py` / README；`verified: true` |
| 评测数据 | `data.test.split = 'val'`（6,019 帧）；16 类，`ignore_index=-1`，learning map 见 `datasets/nuscenes.py` | 同；公共诊断统一到 §6.2 口径（单次变换） | config / `datasets/nuscenes.py`；`verified: true` |
| 数据 | v1.0-trainval、10 sweeps；`data_root='data/nuscenes'`，`info/nuscenes_infos_10sweeps_{train,val,test}.pkl`，`raw/` 下拼 lidar/lidarseg | 期望 28,130 / 6,019 帧（项目统计，非官方文件）；服务器用 `prepare.py --data-root` 核对 | `datasets/nuscenes.py` / 预处理脚本；`verified: true`（布局），帧数 `verified: false` |

## 4. 权重与 SHA256

| 名称 | 用途 | URL / revision | 字节 | SHA256 |
|---|---|---|---|---|
| `nuscenes-semseg-litept-small-v1m1/model/model_best.pth` | 作者权重（仅评测；从零训练不需要） | `https://huggingface.co/prs-eth/LitePT/resolve/a8e76e92efbb2061639f5c683968bc5d248ee002/nuscenes-semseg-litept-small-v1m1/model/model_best.pth`，HF revision `a8e76e92…` | 152,723,619 | `95f151f6edcfbf315cd06df6afd261f2a2fde300d3c693dd26b1305d642ecc30` |
| `<repo>/exp/nuscenes/<NAME>/model/model_best.pth` | 自训最佳权重（本包训练产物） | 本地 | — | 训练结束后由 `collect` 之外的人工步骤补登 |

作者权重 identity 与 `scripts/check_litept_resources.py` 登记值、HF API 文件树一致；本包**不下载**，
评测前按 README 下载到 `external/litept_reference/` 并用：

```bash
python -m scripts.check_litept_resources --repo <官方检出> --author-weight <下载的 model_best.pth>
```

## 5. 阶段划分与队列登记

| 阶段 ID | 目标 | 依赖 | 产物 | 入口 |
|---|---|---|---|---|
| `R01-AUTHOR-EVAL` | 作者权重普通验证 + 作者精测（10 TTA） | 检出、作者权重（校验）、数据 | `runs/eval_author/test_author.log`、`metrics.csv(stage=eval_author)` | `run.sh eval-author` |
| `R01-SELFTRAIN` | 随机初始化完整 50 轮（作者协议，两卡） | prepare 通过、官方环境 | `<repo>/exp/nuscenes/<NAME>/model/model_best.pth`、`runs/train/console.log`、`metrics.csv(stage=train)` | `run.sh train` |
| `R01-BEST-EVAL` | 自训最佳权重普通 + 精测（10 TTA） | `R01-SELFTRAIN` 的 best | `runs/eval_selftrain/*` | `run.sh eval-selftrain` |

队列只登记 ID/依赖/产物，不新建管理框架；作者权重评测与自训互不阻塞（同一张卡不要同时跑）。
`prepare.py` 是训练/评测前的资产闸门：退出码 0 = 资产一致；1 = 有 ERROR（不匹配/缺失）。
`[BLOCK]` 段是不阻止 prepare 通过、但放行前必须人工处理的已知阻塞（见 §11）。

## 6. 命令（服务器，官方依赖环境内）

```bash
export LITEPT_REPO=/home/jovyan/zzx/pointcloud_repro/LitePT       # 官方检出（@436d048…）
export NUSCENES_DATA=/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR
export PYTHON=/home/jovyan/envs/pointcloud_litept_t251/bin/python

bash full_training/reproduction/R01_litept/run.sh prepare
bash full_training/reproduction/R01_litept/run.sh status

# 作者权重复评（先下载 + 校验）
AUTHOR_WEIGHT=$LITEPT_REPO/../litept_reference/nuscenes_litept_s_best.pth \
  bash full_training/reproduction/R01_litept/run.sh eval-author

# 自训 50 轮（两卡；全局 batch 12；结束后自动解析 console.log → metrics.csv）
bash full_training/reproduction/R01_litept/run.sh train

# 自训最佳权重复评
bash full_training/reproduction/R01_litept/run.sh eval-selftrain

# 手工补解析任意官方日志
bash full_training/reproduction/R01_litept/run.sh collect train <log> <out>
```

本机可先跑（不联网、不读大文件）：

```bash
python full_training/reproduction/R01_litept/prepare.py --dry-run
python full_training/reproduction/R01_litept/collect.py --self-check
python -m py_compile full_training/reproduction/R01_litept/prepare.py full_training/reproduction/R01_litept/collect.py
bash -n full_training/reproduction/R01_litept/run.sh
```

## 7. 逐轮记录解析方式

官方日志行（来自 `engines/hooks/misc.py` + `engines/hooks/evaluator.py`，已在固定 commit 核对）：

```
Train: [1/50][1/2344] Data 0.12 (0.12) Batch 0.45 (0.45) Remain 04:12:33 loss: 2.3456 Lr: 0.00020
Train result: loss: 2.0123
>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>
Test: [100/100] Loss 1.2345
Val result: mIoU/mAcc/allAcc 0.7000/0.8000/0.9000.
Class_0-barrier Result: iou/accuracy 0.5000/0.6000
<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<
Best validation mIoU updated to: 0.7000
>>>>>>>>>>>>>>>> Start Precise Evaluation >>>>>>>>>>>>>>>>
... Val result: mIoU/mAcc/allAcc 0.8220/... (10 TTA)
```

`collect.py` 的字段映射：

- 每轮一行（`stage=train`）：`train_loss` = `Train result` 的 loss 均值；`lr` = 该轮最后一个迭代行的 `Lr`
  （只含 `param_groups[0]`，block 组 = 0.1×该值，见协议表）；`updates` = 轮次 × 每轮迭代数（**名义**优化步，
  AMP 跳步官方不记录）；`step` = 该轮最后迭代序号；`train_seconds` = (data 平均 + batch 平均) × 迭代数的**估计值**；
  `val_loss` = 该轮 `Test` 行 Loss 平均；`val_miou/macc/oa` = `Val result`（转百分数）；
  `best_epoch/best_val_miou` = 截至该轮的验证 mIoU 最佳；`extra` 内 `class_iou` 为 16 类逐类 iou/macc（百分数）。
- 精测行（`epoch=precise`）：只填 `precise_miou/macc/oa` 与 `extra.test_aug_count=10`，不参与选模比较。
- 单独评测日志（`tools/test.py`，无 Train 行）：一行 `epoch=final`，填 `val_*` 与逐类。
- 留空且不填 0 冒充：`loss_parts`（官方只返回总 loss）、`amp_skipped`（不记录）、`peak_memory_mib`（需 profiler）、
  `val_seconds`（日志无时间戳）、以及 LitePT 专项列（由后续诊断入口写入）。
- 同 stage 重跑会覆盖该 stage 的旧行，其他 stage 保留；无法识别任何官方行时**显式报错退出**，不静默产出空表。

## 8. 公共诊断挂接（§6.2 统一口径）

已有可复用资产：

- `full_training/experiments/point/_ptv3_base/evaluate.py`：6,019 帧原始点、批量 1、`fragment_list`/`index` 聚合、
  `origin_segment`/`inverse` 回填原始点、默认 `--tta 1`（普通）与 `--tta 10`（五尺度×翻转）、输出全局/逐类 IoU、
  TP/FP/FN、距离 `[0,20)/[20,40)/[40,∞)`、语义边界、150 场景混淆、耗时/峰值显存到 `eval/summary.json`。
- `pointcloud_lab/diagnostics_suite.py::compute_strata_masks`：距离、密度、语义边界、深度突变、相机可见性等分层 mask；
  `pointcloud_lab/metrics.py` 的 16×16 混淆/逐类指标定义。
- `pointcloud_lab/inference_profile.py`（部署 benchmark）与 `pointcloud_lab/performance.py`（训练/TTA 计时）提供计时口径。

缺的适配（本包不实现，属后续诊断阶段）：

1. **官方结果→原始点适配器**：LitePT 官方 tester 把预测写在自己 `save_path/result` 下并按 `lidar_token` 命名，
   需要新增读取/对齐层（与 `_ptv3_base/evaluate.py` 的 6,019 帧口径共用同一帧清单与标签），并核对 token 与原点顺序 hash。
   现有 `_ptv3_base/evaluate.py` 绑定项目 PTv3 包装模型，不能直接加载官方 LitePT 权重。
2. **未覆盖点统计**：官方 val 变换是 `GridSample(0.05)` + `inverse` 回填；若某些原始点未被任何体素覆盖，
   需单独统计"未覆盖点数/覆盖率"，不能悄悄丢弃。
3. 普通（单变换）与作者精测（10 TTA）必须分开：本次 `metrics.csv` 已用 `stage`/`epoch=precise` 区分，
   公共诊断报告默认只用普通口径，TTA 作为独立行；不把普通验证数值当十 TTA 成绩（参考 `docs/PTV3_OFFICIAL_PARITY_AUDIT.md`）。

## 9. 专项诊断（LitePT：卷积与注意力分工）

| 专项量 | 定义/分母 | 阶段 | 状态 |
|---|---|---|---|
| 各 stage 点数/通道 | 每个 encoder stage 前向后的点数与通道数（`enc_channels` 36/72/144/252/504；patch 1024，stride 2） | 固定权重诊断（作者权重 + 自训 best） | 字段已入 `metrics.csv`（`enc_stage_points`/`enc_stage_channels`）；需前向钩子，缺实现 |
| Conv vs Attention 参数 | 按 `.conv*` 与 `.attn*` 模块名分组统计可训练参数量与占比 | 同上 | `enc_conv_params`/`enc_attn_params` 列已留；需参数遍历脚本 |
| 各 stage 耗时/显存 | CUDA event 分摊到 stage 的前向（及反向）时间；峰值显存按固定 batch/分辨率 | 同上 | `stage_ms` 列 + 现有 `inference_profile.py` 计时口径；需适配官方 forward |
| 逐层特征类别可分性 | 固定 50 帧验证片段，取各 stage 特征做线性探测/类内类间距离，分母为该层有效点数 | 同上 | 现有 `pointcloud_lab/spatial_feature_eval.py` 只支持 DITR 原生线性头，不适用；需为 LitePT 写特征收集+探测（缺） |
| 距离/边界/稀疏分层 | 0–20/20–40/≥40 m、语义边界/非边界、按原始点密度分桶的 mIoU 与逐类 IoU | 同上 | 复用 `diagnostics_suite.compute_strata_masks` 定义；需先有 §8 的官方结果适配器 |

科研问题（照计划 §2 R01）：浅层卷积与深层注意力如何分工；PTv3 局部几何增强收益有限是插入位置还是算子本身。
后续候选对照（独立改进实验，不冒称原论文复现）：保持容量/协议一致分别换浅层局部算子或深层注意力；
把 LitePT 骨干接入同一视觉融合头，与 PTv3 在同融合/输入协议下比较。

## 10. 已验证 / 未验证

已验证（联网 + 固定 commit 代码）：

- commit `436d048…` 是上游 HEAD；config SHA256 与项目登记一致；
- 50 轮 / 全局 batch 12 / 每卡 = 全局÷卡数 / 无梯度累积；
- AdamW .002、block .0002、WD .005；OneCycle .04/cos/10/100，`total_steps=len(train_loader)*eval_epoch`；
- CE+Lovasz；Mix3D .8；增强与 0.05 m 体素、无 SphereCrop；AMP float16；
- 每轮验证 + 按 mIoU 选模 + 训练结束 10 组 TTA 精测（5 尺度×翻转）；
- `seed=None` 随机并记录；作者未公布 seed；
- 作者权重 revision/字节/SHA256；README 报告 82.2 与 12.7M 参数。

未验证：

- 82.2 对应普通验证还是 10 TTA 精测（README 未注明，需作者权重实测区分）；
- 28,130 / 6,019 帧数（项目统计，非官方文件）；
- H800 两卡实际显存、单步时间、总卡时（官方未公布，本机无 GPU，未实测）；
- 服务器数据是否已是 10 sweeps 且含 `raw/lidarseg`。

## 11. 阻塞：已验证未验证与放行条件

| ID | 缺什么 | 需要什么才能放行 |
|---|---|---|
| R01-B1 | 官方环境未在 H800 验证：README 要求 Torch 2.4.1+cu124、spconv-cu124、FlashAttention、CUDA 编译 PointROPE（sm_90）；项目文档记录现用 Torch 2.5.1+cu124 | 按 `docs/PROPOSAL_RUNBOOK.md` 的 LitePT 段建独立 conda、编译/安装并跑单帧真实冒烟（有限 loss、有效梯度、严格重载），记录实际 ABI/回退路径 |
| R01-B2 | [12 月 23 日清单](../../../records/server_uploads/resources/20261223/README.md)有两处同大小权重 | 优先核对 152,723,619 字节的已有文件，核验版本和加载结果后再评作者权重 |
| R01-B3 | 服务器数据未核实（10 sweeps / raw/lidarseg） | `run.sh prepare` 带 `NUSCENES_DATA`，核对 info pkl 条数与首条 raw 文件；不符则按官方 `datasets/preprocessing` 在独立目录重生成 |
| R01-B4 | 作者 seed 未公布 | 用户决策：保持随机（与作者一致）或固定 `28024989`（项目配对）；固定值只能记为项目适配 |

## 12. 与计划文件不一致处 / 需用户决策

1. 计划 §2 R01 说「作者权重普通/作者精测」，但 README 只给一个 val mIoU 82.2，未说明评测模式；
   官方训练流程末尾自动跑 10 TTA 精测，故 82.2 很可能是精测值——本包把普通与精测分列，用实测区分，不预设。
2. 计划 §1 写「全局12（作者4卡示例）」：官方 config 的 `batch_size=12` 确实是全局值，每卡=12/卡数；
   两卡适配为每卡 6，更新数 2344/轮与四卡一致（但 DDP rank 数与每卡样本数不同，已登记为硬件适配差异）。
3. 计划未写损失细节：官方 R01 是 CE+Lovasz（各权重 1.0，ignore_index=-1），已补登。
4. 计划未写 seed 处理：官方 `seed=None`（随机并记录），项目拟用的 `28024989` 需用户确认，不能称作者 seed。
5. 需用户决策：①作者 seed 处理；②是否允许在 H800 上为 LitePT 建独立 conda 环境（不改 DITR 环境）；
   ③作者权重下载位置（建议 `external/litept_reference/`，本包不自动下载）。
