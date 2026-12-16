# R05 RangeViM（KES 2026）复现包

nuScenes-lidarseg 16 类单帧 **range-view** 语义分割：TinyViM（卷积 + 状态空间 SS2D）+ FPN 解码器，
整幅 32×2048 距离图，KNN 后处理还原到点。本目录只放**复现与诊断所需的项目侧文件**，
作者代码、配置、数据均不修改、不内嵌。

- 官方仓库：<https://github.com/winprn/rangevim>
- 固定 commit：`3c6deb7f12c7e8787793c5a87f0c9299f5ba876e`（2026-12-15 `git ls-remote ... HEAD`）
- 许可：Apache-2.0（`LICENSE` 11,357 B；`main.py`/`train.py`/`option.py` 头部声明）；`utils/postproc/knn.py`、
  `utils/metrics/iou_eval.py` 头部声明 MIT（沿用 SalsaNext / lidar-bonnetal）
- 计划文件：`基线论文复现/20261215_新增基线复现与科研诊断计划.md` §2 R05
- 机器可读协议（逐项带 URL）：[protocol.json](protocol.json)

## 1. 官方入口（固定 commit 上已核实）

```bash
# 作者 README 的训练命令（4 卡，每卡 6）
python -m torch.distributed.launch --nproc_per_node=4 --master_port=63545 --use_env \
    main.py config/nusc/config_nusc_tinyvim_full.yaml \
    --data_root <NUSCENES_ROOT> --save_path ./logs/rangevim_nusc

# 验证（作者 REPRODUCE_RANGEVIM_RESULTS.md §4）
python main.py config/nusc/config_nusc_tinyvim_full.yaml \
    --data_root "$NUSC_ROOT" --save_path runs/reproduce_nusc_base \
    --checkpoint checkpoint/nuscene_base/best_miou_model.pth --val_only
```

`Trainer` 内 DDP：`SyncBatchNorm.convert_sync_batchnorm` + `DistributedDataParallel(find_unused_parameters=True)`；
数据侧 `DistributedSampler(trainset)` + `drop_last=True`；验证 batch 固定 1。作者只给 4 卡示例，
代码本身与卡数无关。

## 2. 协议表（作者值 / 项目适配值）

| 项 | 作者协议（固定 commit） | 项目适配（2×H800） | 依据 / 说明 |
|---|---|---|---|
| 训练轮数 | 120 | 120（不改） | `training.n_epochs` |
| 每卡 batch / 卡数 | 6 / 4 卡（全局 24） | **12 / 2 卡（全局 24，默认）**；OOM 退 6 / 2 卡（全局 12） | `training.batch_size`；全局 24 时每 epoch 更新数、warmup、cosine T_max 与作者完全一致 |
| optimizer 更新数 | 1172 步/epoch，共 **140,640** | 2×12：1172 步/epoch，**140,640**（等价）；2×6：2344 步/epoch，281,280（不等价） | `DistributedSampler` 补齐到可整除：作者 4 卡→7033 帧/卡→`7033//6=1172`；项目 2 卡→14065 帧/卡→`14065//12=1172` |
| 峰值 / 最小 LR | 3e-4 / 4e-5 | 同作者 | `training.lr`、`training.min_lr` |
| 调度 | 10 epoch 线性 warmup 后 cosine 到 min_lr | 同作者（2×12：warmup 11,720 步，T_max 128,920） | `WarmupCosineLR(warmup_steps=warmup_epochs*len(loader), max_steps=len(loader)*(n_epochs-warmup_epochs))` |
| 优化器 / WD | AdamW，**weight_decay=0.01**（代码硬编码） | 同作者 | `train.py::_initOptimizer`；YAML 里没有 WD |
| 精度 | AMP FP16（`use_fp16: true` → `GradScaler`+`autocast`） | 同作者 | 作者日志不打印 GradScaler 跳步数，`amp_skipped` 列留空 |
| 损失 | Focal(γ=2, ignore 0, w1) + Lovasz(w1)；boundary/aux 权重 0 | 同作者 | `training.loss.*` |
| 模型 | TinyViM-Base + FPN，in_channels 5，`image_size=[32,2048]`，整幅无滑窗 | 同作者 | `model.*`、`decoder: fpn` |
| 传感器投影 | proj_h 32, proj_w 2048, fov_up 10, fov_down −30, 方位 −180..180 | 同作者 | `sensor.*`（`sensor.name` 写 HDL64，实际 32 线，只是标签） |
| 后处理 | KNN：search 7 / k 5 / sigma 1.0 / cutoff 1.0 | 同作者 | `point_postproc: knn`、`knn_*`、`utils/postproc/knn.py` |
| 增强 | 点云 flip/trans/rot + `range_aug`（GPU 上 range-image 级） | 同作者 | `range_aug: true`、`augmentation.*` |
| 验证周期 | 每 epoch（`val_frequency: 1`），`batch_size_val: 1`，6019 帧 | 同作者（120 次验证） | 选模与逐类表都来自这次验证 |
| 选模 / 保存 | 按点级 `miou_point` 存 `checkpoint/best_miou_model.pth`；**每 epoch 另存 `checkpoint.pth`**（`save_epochs_at: []`） | 保留作者 best；长训后 `checkpoint.pth` 是否删除见 §8 决策 Q2 | `main.py` 保存逻辑 |
| 随机种子 | 配置无 seed；`main.py --seed` 默认 1 | seed=1（登记值，非作者公布） | `option.py Option.seed=1`、argparse 默认 1 |
| 预训练 | TinyViM ImageNet 权重，经 `--pretrained_model` | 同作者 | 加载链见 §3 |
| 参考成绩 | nuScenes val **76.88 mIoU / 88.31 mAcc** | NA（未运行） | README + `REPRODUCE_RANGEVIM_RESULTS.md` §4 |

DDP/BN 说明：作者 4 卡 × 6 与项目 2 卡 × 12 的**每步全局样本数都是 24**，SyncBN 统计覆盖的样本数相同；
差别只在 rank 数（4→2）。2×6 备选把全局 batch 减半、更新数翻倍、LR 调度长度改变，**不能称为同一协议**。

项目侧只对作者 YAML 做两处登记过的覆盖（`prepare.py --emit-config` 生成 `runs/configs/…local.yaml`，
并断言差异集合恰好等于登记键）：

1. `mlflow.enable: true → false`：作者 `tracking_uri` 是远程 `http://140.245.117.232:5000`，
   离线服务器上 `mlflow.set_experiment` 会联网/超时，且与科研无关；
2. `training.batch_size: 6 → 12`（仅默认 2×12 时；用 `BATCH=6` 就不产生该差异）。

`data_root`/`save_path`/`checkpoint`/`pretrained_model`/`seed` 都由官方 CLI 覆盖，不需要改配置。

## 3. `--pretrained_model` 真的会加载吗（已核实，但 `strict=False` 有静默风险）

加载链（固定 commit）：`main.py` → `build_rangevit_model(settings, pretrained_path=self.settings.pretrained_model)`
→ `models.RangeViT(pretrained_path=...)` → `torch.load(path, weights_only=False)` →
TinyViM 分支给每个键加 `encoder.model.` 前缀 → 首层 `patch_embed.0.c.weight` 由 3 通道
`adapt_input_conv` 到 5 通道 → `load_state_dict(..., strict=False)`。

因此“传了参数”不等于“权重真加载”。`prepare.py --dry-run` 对本地权重做
SHA256 + 键名核对（`patch_embed.0.c.weight`、输入通道 3 或 5），并要求运行日志核对：

```bash
grep -nE "Loading pretrained parameters|Adapting TinyViM|_IncompatibleKeys|missing_keys" \
    <run>/log_exp_nusc_tinyvim_full/log/console.log
```

必须看到 `Loading pretrained parameters from …`、`Adapting TinyViM first conv: 3 → 5 channels`，
并记录 `_IncompatibleKeys` 的 missing/unexpected 数量（`strict=False` 下缺失键会被静默跳过）。

## 4. 权重与 SHA

| 资产 | 来源 | SHA |
|---|---|---|
| 作者 nuScenes 权重（`best_miou_model.pth` 等） | [Google Drive 文件夹](https://drive.google.com/drive/folders/1OuU6_o6ltRa6arTK6QdRxaSjsVG6tuXL) | **未登记**（无公开文件级校验和；下载后用 `prepare.py --out` 写入 provenance） |
| TinyViM ImageNet 预训练骨干 | README 指向 <https://github.com/Zhangour24/TinyViM>，**2026-12-15 访问 HTTP 404**（jsdelivr 也取不到版本） | 未取得（见 §7 B1） |
| nuScenes 帧清单 | 仓库自带 `dataset/nuScenes/nuscenes_lidar_n_label_data_info.json`（7.26 MB） | 随 commit 固化 |

本轮**不下载权重**；作者权重是 Google Drive 文件夹（非文件直链），需人工下载后登记 SHA。
`prepare.py` 只对本地实际文件计算并记录 SHA，不伪造校验和。

## 5. 阶段

| 阶段 | 内容 | 资源 | 前置 |
|---|---|---|---|
| `R05-smoke` | `import selective_scan_cuda/mamba_ssm` + 官方 `tools/profile_metrics.py` 单帧前向（合成张量，不需权重） | 1 卡，分钟级 | 独立环境装好 mamba-ssm |
| `R05-eval-author` | 作者权重普通验证（`--val_only`，KNN 后处理） | 1 卡，6019 帧 | 权重下载 + SHA 登记 |
| `R05-selftrain` | TinyViM ImageNet 初始化 + 120 轮官方协议 | 2 卡（2×12） | 权重取得 + smoke 通过 |
| `R05-eval-best` | 自训 `best_miou_model.pth` 普通验证 | 1 卡 | selftrain |
| `R05-diagnose` | 投影/碰撞/分层/计时诊断（只读，见 §6） | 数据侧 0 卡；需预测的部分 1 卡 | 诊断脚本另立入口（尚未实现，B4） |

## 6. 专项诊断：字段、分母、阶段与挂接

`protocol.json.diagnostics` 有机器可读版本。本轮**只登记定义与挂接点，未实现脚本**（不改作者仓库，B4）。

| ID | 量 | 定义 / 分母 | 需要 | 挂接点 | 状态 |
|---|---|---|---|---|---|
| D1 | 投影碰撞率、无效像素率 | 每帧 collided = N_points − `proj_mask.sum()`；rate = collided/N_points；无效像素率 = 1 − `proj_mask.mean()`（32×2048）。分母：验证集 6019 帧全部原始点 | 数据侧只读 | `dataset/preprocess/projection.py::RangeProjection.doProjection` 返回的 `proj_idx/proj_mask` | 定义已登记，脚本未实现 |
| D2 | 同像素多点数 | 每 `(py,px)` 落入点数直方图（1/2/3/4+）、均值、最大值；分方位 12 桶与距离 3 桶 | 数据侧只读 | 同上 | 定义已登记 |
| D3 | 最近点 / 被覆盖点类别与 IoU | 最近点 = `proj_idx[py,px]==i`；被覆盖点 = 其余。分别报 GT 16 类占比；IoU 需预测 | 类别=数据侧；IoU=需同一次验证预测 | `train.py` 验证分支的 `unproj_argmax`/`sem_label` | **缺条件**（逐点预测不落盘） |
| D4 | 后处理前后指标 | 像素级 mIoU = 日志 `IOU avg`（未过 KNN，32×2048 有效像素）；点级 mIoU = `IOU_point`（KNN 后，全部原始点）。另报“无后处理点级”：`pred_argmax[uproj_y_idx, uproj_x_idx]` 直接作为点预测 | 前两项=官方日志（`collect.py` 已采）；第三项=只读补丁 | `train.py: unproj_argmax = self.knn_post(...)` 之后 | 像素/点级已可采集；**无后处理点级缺条件** |
| D5 | 方位 / 距离分层 | hub 距离 0–20/20–40/≥40 m × 方位 12×30° 桶；每层有效点数、类分布、占用像素率、碰撞率、点级 IoU | 数据侧 + 预测 | 同 D1/D3 | 定义已登记 |
| D6 | 卷积与 SSM 耗时 | 按 stage 拆 RepDW 卷积 / SS2D / FFN 前向时间占比与峰值显存；同 GPU、batch 1、预热 20、计时 50 | 只读 profiler | 官方 `tools/profile_metrics.py` 只给整模型（Params/FLOPs/Latency/VRAM）；分层需另立 hook | **缺条件** |

## 7. 已验证 / 未验证 / 阻塞

**已验证（固定 commit + URL 见 `protocol.json.verified`）**：commit；官方入口与 DDP 方式；
配置 29 个协议键（`prepare.py` 自动核对）；AdamW `weight_decay=0.01` 硬编码；warmup/cosine 语义；
FP16 GradScaler；`--pretrained_model` 进入建模与加载/通道适配代码；投影按深度降序写入
（同像素保留**最近点**，`proj_idx` 存该点索引）；KNN 后处理 4 参数与实现；指标口径
（`n_classes=17, ignore=[0]`，mIoU = 16 类均值；像素/点两套）；日志格式（`console.log` 逐 epoch 行、
`==== Point/ Pixel-wise Evaluation Results` 段、`Get better miou_point model at epoch N`）；
参考成绩 76.88/88.31 及 16 类 IoU；作者环境（CUDA 12.1 / Py3.10 / torch 2.5.0+cu121 / mamba-ssm 2.3.0）。

**未验证**：作者权重与 TinyViM 权重的文件级 URL/SHA；论文正文（表号/seed/补充细节，README 的 Paper 链接为空）；
H800 实机显存与吞吐（batch 12 是否 OOM）；AMP 跳步数；逐 epoch 纯训练耗时（日志只有整轮耗时与迭代行 DT/PT）。

**阻塞 / 风险**：

- **B1 TinyViM ImageNet 权重不可得**：README 给的 `https://github.com/Zhangour24/TinyViM` 2026-12-15 为 **404**。
  这直接阻断“按作者协议从 ImageNet 初始化训练”；不能用随机初始化冒充作者协议。需向作者索取权重 + SHA。
- **B2 mamba-ssm / `selective_scan_cuda` 未在 H800(sm_90) 验证**：作者只在 CUDA 12.1 + A100 验证。
  TinyViM 的 SS2D 依赖该扩展，编译失败或数值异常会直接阻断训练。**先按 `run.sh smoke` 做单帧前向，通过才入队。**
- **B3 作者权重 SHA 未登记**（Google Drive 文件夹），下载后补。
- **B4 D1–D6 诊断脚本未实现**：本轮只登记定义与挂接点，不改作者仓库；需另立只读诊断入口（待批准）。

与计划或 README 的出入：README 的 Repository Structure 写成 `config/nusc/reproduce/`，固定 commit 上
**只有** `config/nusc/config_nusc_tinyvim_full.yaml`（`reproduce/` 仅存在于 `config/kitti/`）——
计划里写的配置路径是对的，README 目录树过期。`sensor.name: HDL64` 与 32 线投影不符，仅标签问题。
计划写“确认 `--pretrained_model` 实际加载”——代码路径已核实，但因 `strict=False`，**必须在运行日志里核对**（§3）。

## 8. 命令（本目录）

```bash
# 0) 离线核对（服务器上先跑；本机无仓库/数据/GPU 也能跑，只是把缺项列为 blocker）
python prepare.py --dry-run --strict --repo <RangeViM> --data-root <nuscenes> \
    --pretrained <tinyvim.pth> --out runs/prepare --json

# 1) 入队前 smoke（不需要权重，先验证算子与单帧前向）
REPO=<RangeViM> DATA_ROOT=<nuscenes> OUT=runs/nusc_selftrain bash run.sh smoke

# 2) 正式训练（默认 2 卡 × 每卡 12；OOM 时 NPROC=2 BATCH=6）
REPO=<RangeViM> DATA_ROOT=<nuscenes> PRETRAINED=<tinyvim.pth> OUT=runs/nusc_selftrain bash run.sh train

# 3) 验证（作者权重或自训 best）
REPO=<RangeViM> DATA_ROOT=<nuscenes> CKPT=<best_miou_model.pth> OUT=runs/nusc_eval_author bash run.sh eval

# 4) 解析日志 -> metrics.csv
python collect.py --log <run>/log_exp_nusc_tinyvim_full/log/console.log --stage selftrain --out runs/metrics.csv
python collect.py --self-check
```

`run.sh` 支持 `configs/paths.local.json`（仓库既有约定）里的 `rangevim_root`/`nuScenes_root`/`tinyvim_weight`；
`train` 会先跑 `prepare.py --dry-run --strict`，未通过则**不入队**。`train`/`eval` 的命令、cwd、GPU 与
本地配置差异都写到 `$OUT/logs/<stage>.cmd`，provenance 写到 `$OUT/prepare/provenance.json`。

## 9. 逐轮解析（`collect.py`）

输入：官方 `Recorder` 写的 `<save_path>/log/console.log`（每行带 `%(asctime)s INFO:`，多行消息续行无时间戳）。
解析已核实的行：

- `>>> Train Loss L Acc A IOU I Recall_pixel R` / `>>> Validation Loss L … | Acc_point .. IOU_point .. Recall_point .. | Mem_alloc ..MB Mem_res ..MB`
- `==== Pixel/Point-wise Evaluation Results` 段：`Acc avg/Iou avg/Recall avg` 行 + PrettyTable `| id | name | IOU | Acc | Recall |`
- `Get better miou_point model at epoch N: X`、`=== Total cost time: H:MM:SS`
- 迭代行 `>>> Train E[120|0NN] I[..|NNNN] DT[..] PT[..] LR .. Loss ..`（取 LR 首/末与每 epoch 总迭代数）

写入 `metrics.csv`（公共列见 `_shared/epochs.py`）的约定：

- `val_miou` = 点级 `IOU_point` × 100（**百分数**，作者选模口径）；`pixel_miou` = `IOU avg` × 100（未过 KNN）；
  二者来自同一次验证，可直接做“后处理前后”对照（注意前者是**点**、后者是**像素**，不是严格同分母）。
- `updates`/`step` = 累计训练迭代数（= 优化步数，`drop_last` 后）；`iters_per_epoch` 单列。
- `lr` = `{"first":…, "last":…}`（epoch 内首末迭代）；`epoch_wall_seconds` 由相邻 epoch 首条迭代行时间戳差推导，
  **含验证与逐类表打印**，不是纯训练秒数（作者不打印纯训练秒数，`train_seconds` 留空）。
- `amp_skipped` 留空（作者不打印）；`loss_parts` 留空（逐 epoch 只打印加权 total）。
- `extra` 里另存 `class_iou_point`/`class_iou_pixel`（百分数）、`pixel_macc`、`point_recall`、`run_total_seconds` 等。
- 解析不到任何 epoch 级记录时**显式失败**（不产生空表）；缺某轮 summary 时打 WARN。

## 10. 待决策

- **Q1**：2×H800 用 2×12（默认，复刻全局 24 与 140,640 更新）还是 2×6（省显存但协议不等价）？
  建议先 `smoke` 探显存，能放下就 2×12。
- **Q2**：作者每 epoch 存 `checkpoint.pth`（含优化器状态）；项目规则要求长训后只留 best。
  是否允许在确认训练完成、不再需要 resume 后删除 `checkpoint.pth` 并登记差异？
- **Q3**：是否批准新增“无后处理点级 mIoU + 投影碰撞/分层”只读诊断入口（import 作者模块、不改官方文件）？
