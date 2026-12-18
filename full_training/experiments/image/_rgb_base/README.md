# RGB 独立语义分割底座（§4.1「原块语义」组）

**一句话。** 训练和推理都**只读单张 CAM_FRONT RGB**，冻结 DINOv2-L/14 + 线性头，在
nuScenes-lidarseg 标注点投影出的稀疏像素上学 16 类语义；点云只在离线生成标签与评测口径里出现。
这是 `docs/EXPERIMENT_PROPOSALS.md` §4.1 四组与 §4.2/§4.3/§4.4 的**共同底座**，本包只实现
「原块语义」一组，其余三组留成接口桩（不实现，避免与后续包重复）。

> 本线的直接对照**只有自建 RGB 基线**（同数据、同协议、同评测点的后续 RGB 变体）。
> **禁止用点云网络或 DITR 作为这条线的对照**：那是另外几条研究线的比较关系，混进来就得不出
> 「图像语义是否变好」的结论。

---

## 1 任务定义

| 项 | 内容 |
|---|---|
| 输入 | 单张 `CAM_FRONT` 原图，缩放到 **378×672**，ImageNet 均值方差归一化 |
| 输出 | 27×48 粗 logits（16 类），在**连续原像素坐标**上双线性回采（见 §3） |
| 监督 | nuScenes-lidarseg 官方标注点投影生成的**稀疏**目标（每帧几百到几千个像素） |
| 训练 | 50 轮全 train，每轮全 val；单卡全局 12；seed 24549500；AdamW 峰值 0.001/wd 0.01；前 5% 步线性预热再余弦到 1e-5；AMP |
| 选模 | 每轮验证集投影有效位置上的 16 类**稀疏 mIoU** 最高者 → `model/model_best.pth` |
| 禁止 | 训练/推理都不输入点云、不用时序、不做三维增强；不用点云网络或 DITR 做对照 |
| 来源 | `docs/EXPERIMENT_PROPOSALS.md` §4.1（基线段 + 自定义完整周期建议 + 能证明什么）、§10.1（记录字段） |

## 2 稀疏标签生成规则与冲突处理（`labels.py`）

协议原文：**「离线用 nuScenes 训练帧的标注点投影生成稀疏目标。原图同像素冲突只保留最近正深度点，
距离并列且类别冲突则忽略。忽略无标签区域。目标随图像变换同步映射，先在连续原像素上定义同一批
评测点，再回采不同分辨率的预测。」**

实现（每条都被 `smoke.py` 单独断言）：

1. **投影**：复用 `pointcloud_lab.proposal_data.camera_geometry`（`clean` 条件、单相机、原标定、
   未做任何三维增强的关键帧原始点）。`z > 0`、有限、落在原图内才算可见。
2. **坐标**：原图连续像素坐标 → 输入栅格连续坐标用 **PIL BILINEAR resize 的半像素逆映射**
   `(u + 0.5) * s - 0.5`（`s = 672/1600 = 378/900`）。与 `grid_sample(align_corners=False)`
   同口径，像素中心仍是像素中心。
3. **同像素**：像素号 `= (round(u), round(v))`（像素中心坐标约定）。同像素多个点**只保留最近正
   深度点**；若最近深度的并列集合（`|z - z_min| <= 1 mm`）里出现两个以上类别，该像素**整体忽略**；
   并列但同类别只保留最近一个。容差 1 mm 是"并列"的数值化读法（记录在
   `configs/rgb_sparse_50ep.json:labels.depth_tie_tolerance_m`）。
4. **忽略**：无标签点（原始 lidarseg 经 `pointcloud_lab.metrics.LEARNING_MAP` 映射为 -1）、越界、
   非正深度都不产生监督。**一帧可以产生 0 个点（空图不产生监督）**。
5. **评测点固定**：保留下来的点用它**自己的连续坐标**（不是整像素）作为评测点身份，类别取最近点
   的标注。这批点在某个 split 上是几何 + 标注决定的常量，与网络分辨率、与训练轮次无关。
6. **增强同步**：只做水平翻转（颜色抖动只改图像），翻转按 `u -> (W-1) - u` 精确映射到像素索引，
   标签**不插值**。翻转后归一化横坐标严格取负（`smoke.py` 断言），即图像与监督是同一个镜像。

标签统计（每轮写进记录、评测时写进 `coverage`）：`points`、`points_outside`、
`points_ignored_label`、`pixels_occupied`、`pixels_kept`（= 评测点数）、`points_farther`
（被更近点覆盖）、`points_tie_dropped`（并列同类别丢弃）、`pixels_tie_ignored` /
`points_tie_ignored`（并列冲突整像素忽略）、`frames_empty`、逐类支持数。

## 3 模型与「双线性回原坐标」（`model.py`）

```
image 378×672 ──(冻结 ViT-L/14, patch 14, 27×48 token)──▶ 27×48×1024
              ──1×1 卷积 1024→128──▶ GELU ──1×1 卷积 128→16──▶ 27×48×16 粗 logits
              ──grid_sample(align_corners=False) 在连续原像素坐标上双线性回采──▶ [N,16]
```

不物化 378×672 全图 logits：16×378×672 张量与「回采」相比没有额外信息，而回采口径正是 §4.1 的
「先在同一批连续原像素上定义评测点，再回采不同分辨率的预测」。归一化坐标
`x = 2(u+0.5)/672 - 1` 只依赖原像素坐标，**与预测分辨率无关**：换成 54×96 的输出只换粗网格，
同一批评测点仍然落在同一位置（`smoke.py` 用 27×48 与 54×96 两张"同一函数"的图断言取值一致）。

- 编码器：`timm` 的 `vit_large_patch14_reg4_dinov2`，`pretrained=True` 且 `HF_HOME=paths.hf_cache`、
  `HF_HUB_OFFLINE=1`。缓存缺失会直接报错（不会静默给随机权重，也不会联网）。
- 冻结：构造时 `requires_grad_(False)` + `eval`，`FrozenDino.train()` 永远返回 eval；
  **不进优化器**；`setup.audit_frozen` 在建优化器前后各查一次（参数、训练态、优化器泄漏、
  token 网格、抽样权重指纹），任一项不过直接报错。
- AMP：冻结编码器前向 `no_grad + autocast(bfloat16)`，分类头在 fp32 计算。因此**没有 GradScaler**，
  `amp_skipped` 记录的是"整批无有效监督或 loss 非有限而被跳过"的批次数（正常为 0）。
- 检查点只存**可训练部分**（分类头，约 0.5 MB；`smoke.py` 实测 15.7 KB 的小模型场景）+
  编码器名/指纹/协议；评测时重新从缓存加载冻结 DINO，不重复存 1.2 GB。

### §4.2 三个变体的接口桩（本包不实现）

| 变体 | 接口位置 | 状态 |
|---|---|---|
| 多层等容量（第 12/18/24 层 + 降维 + 门控 + 残差） | `model.MultilayerEqualCapacity`、`RGBSparseSegmentor.build_variant("multilayer_equal_capacity")` | 构造即 `NotImplementedError`，提示由 `experiments/image/_rgb_multilayer` 实现 |
| 语义与细节（3×3 低通取低频、原值减低频得局部差异） | `model.SemanticDetail`、`build_variant("semantic_detail")` | 同上 |
| 块内 RGB 细化（16→32 下采样、块内横纵坐标 34 维、末层零初始化增量） | `model.IntraPatchRGB`、`build_variant("intra_patch_rgb")` | 同上 |

分类头初值由固定种子（`model.HEAD_SEED = 24549500`）的确定性初始化给出，**后续四组必须共用同一
初值**（§4.1「三组残差分支的初始输出为零，与原块语义组共用相同分类头初值」）。
`RGBSparseSegmentor.build(variant=...)` 是本包留给后续包的唯一接线点。

## 4 指标口径（必须原样引用）

> **这是「投影到的标注像素上的稀疏 mIoU」，不是密集图像 mIoU，也不是点云全场 mIoU。**

- 评测点 = 验证帧标注点投影后按 §2 规则保留的像素（每帧一份，逐轮固定）。
- `val_sparse_miou`：只在**有真值支持的类**上平均（不把无样本类当 0 分），**选模用它**。
- `val_miou_all16`：16 类等权平均（无并集类记 0，与仓库点云底座的历史口径一致），仅并列参考。
- `val_macc` = 逐类召回平均；`val_oa` = 对角线 / 全部评测点。
- 逐类 IoU / TP / FP / FN / support 全部由 16×16 整数混淆矩阵推出（TP=对角线，FP=列和−TP，
  FN=行和−TP，support=行和）；同时报**每类监督覆盖**（`coverage.class_support` 与
  `train_support_*` 列）与每帧评测点数、空图数。
- 每轮验证 loss 与训练同口径（每图先平均再按有效图平均），全局值 = 各帧图的均值再平均。

**能证明什么**：在投影到的标注像素上，冻结 DINOv2 原块特征 + 线性头能把 16 类区分到什么程度；
为 §4.2/§4.3/§4.4 提供同数据、同评测点的可比基线；误差集中在哪些类（小目标、同块异类、远距）。

**不能证明什么**：不能写成密集图像 mIoU（没有稠密二维真值）；不能写成点云全场 mIoU（评测点只是
投影可见的稀疏像素）；不覆盖无标签区域与遮挡区，存在**遮挡与无标签覆盖偏差**；blur/天气等退化只
在本任务稀疏点上可比，不能外推为二维分割鲁棒性；单种子（24549500），不做初始化稳定性结论。

## 5 协议表（`configs/rgb_sparse_50ep.json` 与 `paths.py` 常量逐项核对）

| 项 | 值 | 出处 |
|---|---|---|
| 数据 | nuScenes-lidarseg 官方 train/val（28130 / 6019 帧） | §4.1 |
| 相机 / 输入 | CAM_FRONT / 378×672 | §4.1 |
| 轮次 | 50 轮全 train，每轮全 val（禁止提前结束） | §4.1「自定义完整周期建议」 |
| 全局 batch | 12（单卡一进程一 GPU） | 同上 |
| seed | 24549500 | 同上（仅固定抽样，不称作者二维复现） |
| 优化器 | AdamW，峰值 0.001，wd 0.01（只作用于新参数/分类头） | 同上 |
| 调度 | 前 5% 步线性预热 → 余弦到 0.00001；总步数 = 50 × steps_per_epoch | 同上 |
| AMP | bf16（冻结编码器前向），头 fp32，无 GradScaler | 同上（"AMP"） |
| 损失 | 仅有效监督像素 CE；每图先平均再按有效图平均；空图不产生监督 | 同上 |
| 增强 | 亮度 0.4、对比度 0.4、饱和度 0.2、色调 0.1、水平翻转 0.5 | 同上 |
| 模型 | 冻结 DINOv2-L/14 末层 1024 → 线性 128 → GELU → 16 类 → 双线性回原坐标 | 同上（组一） |
| 选模 | 验证稀疏 mIoU（同像素集合）每轮取最佳，同分保留较早轮 | §4.1 + §10.2 |
| 评测 | 单次、无增强、无 TTA（二维任务不设） | 本包约定，README §4 |

`steps_per_epoch = ceil(28130 / 12) = 2345`（§4.1 记作"约 2344"，差别来自是否丢弃不满一批的
2 帧；本包 `drop_last=False`，summary 落盘实际值）。50 轮总步数 = 117,250，预热 ≈ 5,863 步。

## 6 目录与代码分工

```
experiments/image/_rgb_base/
├── README.md            本文件
├── configs/rgb_sparse_50ep.json   协议与全部口径（与 paths.py 常量互校）
├── paths.py             paths.local.json 解析 + 协议常量 + 子集闸门 + 输出目录
├── labels.py            稀疏标签：投影→最近深度→并列冲突→忽略→连续评测点；含覆盖审计 CLI
├── pipeline.py          数据集（图像+稀疏点）/ 颜色抖动 / 翻转 / 批处理 / RNG 隔离 / 损失口径
├── model.py             冻结 DINOv2-L/14 + 线性头 + 连续坐标回采 + §4.2 接口桩
├── setup.py             AdamW / 预热+余弦 / AMP / 冻结审计
├── checkpoint.py        只存可训练头的 resume/best + 身份核对
├── record.py            16×16 混淆、逐类 TP/FP/FN/support、epochs.csv、场景矩阵、覆盖
├── train.py             训练入口（--gpu --out --resume --paths --config [--limit --allow-subset]）
├── evaluate.py          稀疏像素评测（逐类/场景矩阵/覆盖；无 --tta）
└── smoke.py             纯 CPU 自检（29 项断言，不读真实数据、不建 DINOv2、不训练）
```

复用而不重写：`pointcloud_lab.proposal_data.camera_geometry`（投影/深度/掩码）、
`pointcloud_lab.sensor_profile.NUSCENES.read_points`（读原始点）、
`pointcloud_lab.metrics.LEARNING_MAP/CLASS_NAMES`（16 类映射）、
`pointcloud_lab.common.load_infos/resolve_raw/select_infos`（索引与路径安全）。
DINOv2 构建方式与本仓库既有图像实验（`experiments/image/teacher_relation/teacher.py`）一致。

## 7 服务器命令

`paths.local.json`（服务器本地，不入库；键名与 `configs/paths.server.example.json` 同源）：

```json
{
  "data_root": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR",
  "train_info": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR/info/nuscenes_infos_10sweeps_train.pkl",
  "val_info":   "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR/info/nuscenes_infos_10sweeps_val.pkl",
  "hf_cache":   "/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache",
  "ditr_root":  "/home/jovyan/zzx/pointcloud_repro/DITR"
}
```

```bash
# 0) 先核对离线 timm 模型、缓存和 patch token 形状（不读 nuScenes、不训练）
python experiments/image/_rgb_base/preflight.py --paths configs/paths.local.json \
  --config experiments/image/_rgb_base/configs/rgb_sparse_50ep.json --gpu 0

# 0) 先看稀疏标签覆盖与投影冲突（不训练，几分钟）
python experiments/image/_rgb_base/labels.py --paths configs/paths.local.json --split train \
  --out runs/image_rgb_base/label_coverage_train.json
python experiments/image/_rgb_base/labels.py --paths configs/paths.local.json --split val \
  --out runs/image_rgb_base/label_coverage_val.json

# 1) 完整协议训练（单卡；50 轮，禁止提前结束）
python experiments/image/_rgb_base/train.py --paths configs/paths.local.json \
  --config experiments/image/_rgb_base/configs/rgb_sparse_50ep.json \
  --gpu 0 --out runs/image_rgb_base/

# 2) 续训（协议与冻结编码器指纹必须一致）
python experiments/image/_rgb_base/train.py ... --out runs/image_rgb_base/ --resume

# 3) 稀疏像素评测（读 model_best.pth；二维不设 TTA）
python experiments/image/_rgb_base/evaluate.py --paths configs/paths.local.json \
  --weight runs/image_rgb_base/model/model_best.pth \
  --out runs/image_rgb_base_eval/ --gpu 0

# 4) 本机纯 CPU 自检（不读数据、不建 DINOv2、不训练）
python experiments/image/_rgb_base/smoke.py
```

调试子集：`--limit 200 --allow-subset`（`train.py` / `evaluate.py` / `labels.py` 都有；缺
`--allow-subset` 直接拒绝）。子集运行的 `status.json`/`summary.json` 记 `subset_debug: true`，
**不得当作协议成绩**。

输出目录（`train.py`）：`epochs.csv`（每轮一行）、`trajectory.jsonl`（每 20 步）、
`scene_confusion.npz`（验证集场景×16×16）、`summary.json`、`status.json`、`config.py`（本次实际
生效配置）、`first_step.json`（首步更新校验）、`train.log`、`model/model_best.pth`、
`model/model_resume.pth`（训练期覆盖式，正常结束后删除）。

## 8 每轮记录字段（`epochs.csv`，127 列）

`epoch`、`train_images`、`train_valid_pixels`、`train_empty_images`、`train_batches`、
`train_updates`、`amp_skipped`、`train_loss_total`（均值，分母=成功更新步数）、
`lr_first/last/min/max`（单参数组：只有分类头可训练）、`val_images`、`val_valid_pixels`、
`val_empty_images`、`val_loss`、`val_sparse_miou`、`val_miou_all16`、`val_macc`、`val_oa`、
`val_eval_points`、`val_classes_scored`、逐类 `val_iou_*` / `val_support_*` / `val_tp_*` /
`val_fp_*` / `val_fn_*` / `train_support_*`（16 类各一组）、`best_epoch`、
`best_val_sparse_miou`、`train_seconds`、`val_seconds`、`train_peak_gpu_mb`、`val_peak_gpu_mb`、
`scene_confusion`、`scene_frames`、`scene_source`。

`trajectory.jsonl` 每 20 步：`epoch/step/batches/updates/lr/loss/images/valid_pixels/
empty_images/wall_seconds/peak_gpu_bytes`。`summary.json` 另存协议、路径、帧数、步数、冻结审计、
模型描述、最佳轮次与指标、峰值显存、命令、`subset_debug`、`unverified`。

## 9 已验证 / 未验证

**本机已验证（Windows，CPU，无 GPU/无 timm/无真实数据）**

- 全部 10 个 `.py` 通过 `python -m py_compile`（Python 3.13.3 / torch 2.7.1+cpu）。
- `smoke.py` 29 项断言全部通过、退出码 0：稀疏标签四类冲突规则（最近深度、并列冲突忽略、并列
  同类别保留、1 mm 容差）、越界/无标签忽略、空图、连续坐标保留、原图→输入栅格坐标映射、标签
  计数自洽、每图平均口径（与逐像素平均可区分）、稀疏 mIoU/mAcc/OA/TP-FP-FN 手算、回采解析式与
  分辨率无关性、翻转同步、冻结审计（含人为解冻被拒）、接口桩提示、调度端点与极值、检查点身份
  核对、批处理填充、`--limit` 闸门、增强随机流可复现。
- `train.py` / `evaluate.py` / `labels.py` 可 import（不触发 timm 与 pointcept）。

**未验证（需要服务器真实数据/GPU，第一次跑请先看 `labels.py` 的覆盖报告）**

1. `info` 索引里相机与标定字段的实际位置：本包按仓库既有读法使用
   `info["cams"][CAM_FRONT]["sensor2lidar_rotation" / "sensor2lidar_translation" /
   "camera_intrinsics" / "data_path"]`、`info["lidar_path"]`、`info["gt_segment_path"]`、
   `info["scene_token"]`、`info["lidar_token"] / ["token"]`。**本机没有服务器数据，未核对真实
   pickle 的键名**；键错会在第一帧读图/投影时就报错，不会静默跑偏。
2. nuScenes `CAM_FRONT` 原图是否为 900×1600：代码以 JPEG 实际尺寸为准，`paths.NATIVE_HW`
   只做核对（`labels.py --audit` 会打印 actual/expected）。
3. DINOv2-L/14 是否真的从 `paths.hf_cache` 离线加载成功：先用 `preflight.py` 构建
   `vit_large_patch14_reg4_dinov2` 并核对 `(27,48,1024)` token；缓存缺失或模型名不匹配在训练前失败。
   正式训练仍记录抽样指纹 `fingerprint` 供多次运行互相对照。
4. 训练集 28130 帧是否与本服务器的 info 索引一致（不一致只告警并写进 summary；val 6019 不一致
   直接拒绝训练）。
5. 稀疏投影是否覆盖全部 16 类、每帧评测点数量规模、`pixels_tie_ignored` 的实际比例：用 §7 第 0 步
   在服务器上核对后再定结论。
6. 显存与耗时：单卡 batch 12 + 冻结 ViT-L/14（378×672，1296 token）的峰值显存与每轮秒数按 §4.1
   "每轮约 2,344 训练步加一次验证实测核算"，本机无法实测。

## 10 与后续包的接线（不在本包实现）

- **§4.2 多层 / 分频 / 块内 RGB**：`model.RGBSparseSegmentor.build(variant=...)` + 三个接口桩；
  新包继承同一 `head` 初值、同一 `input_hw`、同一评测点与评测脚本（`evaluate.py` 只依赖
  `model.logits_from_features` 接口，回采与分辨率无关，可直接复用）。
- **§4.3 稠密二维分割**：另立数据集与 160k 步协议，与本包分数**不可直接比较**。
- **§4.4** 输入超分/特征上采样、深度辅助、小目标、模糊、弱监督、LoRA/DINOv3 等都以本包为起点，
  改点应限制在 `model.py` 或新增模块，协议表与 `paths.py` 常量同步改。
