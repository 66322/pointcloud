# 冻结学生修正头（fusion / frozen_student_correction）

## 研究问题与出处

论文主线是「点云独立完成全场分割，相机只在可靠区域提供**可关闭**的局部修正」。前端融合（旧 F2）
把残差路径和点云联合训练，学生本身被图像梯度改写，因此**无法区分"学生变好"和"视觉修正有用"**。
本组把学生完全冻结，只加两个**等容量**分类头，分别吃纯点上下文（P）与图像块向量（V），回答：

- 同一位置多一个纯点分类头（P − O）是不是已经够用？
- 同参数量下，图像内容相对纯点上下文还有增量吗（V − P，**主比较**）？
- 打开相机的实际部署收益是多少（V − O）？中央模糊、块置换、偏航 ±3° 下还剩多少？

出处：`docs/EXPERIMENT_PROPOSALS.md` **§6.3**（冻结已有 PTv3 与 DINOv2、三种输出、固定前视、
局部视觉修正）；训练协议见 §6.3 原文与 §2.1–2.2；记录与选模见 §10.1–10.2；
改对/改错/净改对口径沿用 `docs/RESEARCH_PLAN.md` §23.5（F2）。

## O / P / V 对照表

| 冻结哪份最佳权重 | O 关闭修正 | P 等容量纯点修正 | V 图像修正 |
|---|---|---|---|
| **T0 自训纯点 PTv3**（普通验证 78.17 / 十 TTA 80.62） | 原点头 `seg_head(h)`，复用 | 新训一个头（1 m 内 8 近邻的 h 均值） | 新训一个头（DINOv2-L/14 块向量 + 训练集 PCA） |
| T3 对齐视觉学生 | 原点头，复用 | 新训一个头 | 新训一个头 |
| 本次实现 | ✅ `--student t0` | ✅ `--student t0 --head p` | ✅ `--student t0 --head v` |
| T3 入口 | `--student t3` | `--student t3 --head p` | `--student t3 --head v` |

**T3 一行需要对齐视觉教师实验的 T3 最佳权重。** 独立运行时设置 `t3_weight`，批次运行可用同批次 T3 产物。加载时同时核对检查点记录的 `t3` 组别和点网络权重的键与形状。P/V 两个入口共用训练集拟合的 PCA 文件。
每个学生的 P/V 两头顶层**各自独立训练**（不同 `--head`、独立输出目录、从头训满 50 轮），
但**配对初始化**：两份 `initial_parameters.json` 的参数指纹必须相同，`evaluate.py` 会核对并在
不一致时直接报错退出。

另外，P 与 V 两次训练用同一 seed、同一条 transform 链与同一套 per-sample 种子隔离
（`pipeline.PairedDataset` / `FrontCollator` / `EpochSampler`），因此两个头看到**完全相同的
增强数据与顺序**，只有辅助输入不同 —— 这是 V − P 可比较的前提，不只是初始化配对。

## 协议逐项核对（全部来自 §6.3 原文）

| 项 | 新值 | 来源 / 说明 |
|---|---|---|
| 学生 | T0 = `runs/continuous_r01/.../PTV3-OFFICIAL-NUSCENES__train/model/model_best.pth` | `reproduction/ptv3/README.md`「自训权重定位」+ 训练回执；权重 SHA-256 记在配置里，加载时校验 |
| 学生状态 | 全程 `requires_grad=False` + `eval()`，归一化统计冻结 | §6.3「直接冻结已有 PTv3 最佳权重及归一化统计，DINOv2-L 同样冻结」；`frozen.freeze()` 逐参数断言，冻结模块的 `train()` 被替换为 no-op |
| 只训头 | 只有 `CorrectionHead`（9,296 参数）进 AdamW 单参数组 | §6.3；主干与视觉编码器不更新 |
| 头结构 | `128 → 64 → 16` 两层线性 + GELU + 偏置，末层权重/偏置零初始化 | §6.3；参数量 `128*64+64 + 64*16+16 = 9296`，`heads.build_head()` 里 assert，smoke 里再核对一次 |
| 输出 | `z + m × δ`，`m` 是合格前视投影掩码；无相机/无合格投影直接返回 `z`；**修正后无跨点传播** | §6.3；`heads.corrected_scores` 只在掩码内 `index_add_`，修正后不再池化/传播/归一化/回写特征 |
| O/P/V 同原始点比较 | 三种输出都从**同一原始点**比较：片段平均概率 → `log` 基准分数 → 按原始点号聚合 → 统一原始掩码修正一次 | §6.3；`heads.merge_origin`、`heads.baseline_scores`，smoke 核对 `argmax(log p) == argmax(p)` 与零头等价 |
| P 辅助输入 | 同帧 1 m 内至多 8 个最近**其他**点 h 均值，空邻域取 h | §6.3；`frozen.neighbor_mean`（逐帧 cKDTree，不跨帧） |
| V 辅助输入 | DINOv2-L/14 末层归一化 patch token（1024 维，27×48）经**训练集**固定 PCA 1024→64（不白化，记录解释方差） | §6.3；`frozen.front_tokens` / `pca.fit`；逐轮记录 `pca_explained_variance_total` |
| 归一化与拼接 | 两者都先 L2 归一化，再与归一化 h 拼接 | §6.3；`heads.CorrectionHead.forward` |
| 投影（**原始投影**） | 固定 `CAM_FRONT`；`lab_uv` = 上游 `get_data::points2image` 在**未增强原始点**上算出的投影，随 `ImageResize` / `ImageRandomHorizontalFlip` 同步到 378×672；不在增强后的坐标上重算投影 | §6.3「保留…原始投影」+ §2.2「图像翻转、缩放与像素坐标同步」；几何复用 `pointcloud_lab.proposal_data.camera_geometry`，掩码在 `pipeline.LabFrontMask` |
| 有效投影掩码 | 正深度、有限、在图内；目标分辨率 3×3 像素最小原始深度为参考，超出 `0.30 + 0.01*z` 视为遮挡剔除 | §6.3「有效投影掩码」；深度规则是首版已实现口径，登记在 `configs/correction_50ep.json` 的 `projection` 段 |
| 训练样本 | 当前帧、5 cm 网格采样、固定普通前视 | §6.3 + §2.2 |
| 场景混合 | **关闭 Mix3D**：`cfg.mix_prob = 0.0`，`FrontCollator` 拒绝非零 `mix_prob`，批里出现 `unmix3d_offset` 直接报错 | §6.3「关闭场景混合」；Mix3D 在上游 collate 内，配置字段与 collate 参数两处都核 |
| 点增强 | **保留** §2.2 成对点增强：`RandomRotate(angle=[-1,1],axis=z,p=0.5)`、`RandomScale([0.9,1.1])`、`RandomFlip(p=0.5)`、`RandomJitter(σ=0.005, clip=0.02)`；`pipeline.configure_front_data` **一步不删**，点位增强只改 `coord`，不动投影键 | §6.3「保留成对的点增强」+ §2.2；训练 split 缺任一步直接报错 |
| 轮数 / 批量 / 种子 | **50 轮**、**单卡全局 12**、seed **28024989** | §6.3 原文；§2.1（纯点 PTv3 系列种子 28024989） |
| 优化 | AdamW 单参数组，主 LR **0.001**、weight decay **0.005**、AMP | §6.3 原文 |
| 调度 | **前 5% 更新线性预热**（`round(总步数×5%)`）**再余弦到 0.00001**；总步数 = 50 × len(loader)；只有**成功更新**推进调度器（AMP 跳步/空批不推进），逐轮记录实测 LR 首末值与极值 | §6.3 原文；`train.learning_rate` / `build_scheduler`（替换旧 6 轮 `CosineAnnealingLR`），smoke 核对端点 |
| 损失 | **只在有效前视标注点**（合格投影掩码 ∩ `segment >= 0`）上算修正后交叉熵，权重 1.0；空批跳过并记录 | §6.3 原文；`metrics.jsonl` 记 `loss_ce` / `loss_weight` / `loss_ce_weighted` / `loss_total` |
| 选模 | **每轮固定前视全场验证 mIoU 最高**者为最佳（同分保留较早轮），只按此选，不另挑 | §6.3 + §10.2 第 2 条；`evaluate.validation_miou` |
| 评测 | 6019 帧，单次恒等变换（`test_cfg.aug_transform=[[]]`），原始点聚合，评测种子 28024989 | §6.3 + §10.1；三种输出共用同一份最佳权重 |
| 评测条件 | `clean`、中央模糊（31×31、σ=8，原生分辨率、归一化前）、深度分档块置换（5 m 一档，单块档保留原值）；**可选**偏航 ±3°（`yaw_m3`/`yaw_p3`，只改标定/投影，图像 clean） | §6.3 原文；模糊复用 `corrupt_image`，块置换在视觉特征上做且保留修正掩码，偏航复用 `eval_conditions.ALIGN` |
| 验证帧数 | 6019 | §2.1 / §10.1 |
| workers / prefetch | 16 / 2 | 历史单卡 batch 6 的沿用值（`configs/training/phase5_autonomous_training.json`）；**batch 12 下是否需上调未验证**，先按同值跑并记录吞吐 |

**冻结学生前向用 fp32 推理模式**（与 P1 模板的原始点评测口径一致）；AMP 只作用于新增的分类头，
避免 O 的基准预测与历史单次原始点评测出现精度口径差。

## 与旧 6 轮首版的关系（**已撤回**）

本目录的**首版**按旧方案写成 6 轮 / 单卡 batch 6 / seed 20261101 / 6 轮余弦 / 剔除全部点增强，
配置文件是 `configs/correction_6ep.json`。**该设置在 2026-12-14 方案中已撤回**：§6.3 原文写明
「两头均从相同初始参数完整训练 50 轮，单卡全局 12，种子 28024989，AdamW 主 LR 0.001，权重衰减 0.005，
前 5% 更新预热再余弦到 0.00001……关闭场景混合，保留成对的点增强和原始投影……头部独立训练是自定义设置，
旧 6 轮方案已撤回」。

- 旧配置**保留在原处**（`configs/correction_6ep.json`），文件内 `status: "withdrawn"` +
  「已撤回，仅存档」，只用于追溯首版设计；`train.py` / `evaluate.py` / `run.sh` 不再读取它。
- 新配置为 `configs/correction_50ep.json`；旧协议若被误用，`train.check_protocol` 会直接报错退出
  （smoke 里就断言了「把 6 轮或 Mix3D 改回来必须被拒绝」）。
- 旧 6 轮版本**没有产生任何可用的训练结果或权重**（目录内无 `runs/`），因此不存在需要保留的历史成绩，
  也不与新 50 轮结果混表。

## 每轮记录（§10.1 的 epochs.csv 同等日志）

`metrics.jsonl` 每轮一行（含第一轮与最后一轮），字段：

| 组 | 字段 |
|---|---|
| 轮次与步数 | `epoch`、`steps`、`steps_updated`、`steps_skipped`、`empty_batches`、`updates`（累计成功更新）、`steps_total_planned`、`warmup_steps` |
| 损失 | `loss_ce`（未加权均值）、`loss_weight`、`loss_ce_weighted`、`loss_total`（本组只有一个 CE 项，权重 1.0；不含 §6.2 的 0.5 倍点头项） |
| 实测 LR | `lr_first`、`lr_last`、`lr_max`、`lr_min`、`learning_rates`（各参数组当前值） |
| 验证 | `val_miou`、`val_macc`、`val_oa`、`val_frames`、`val_correctable_points`、`val_outside_points`、`val_labelled_points`、`per_class_iou`（各含 `iou_pct`/`tp`/`fp`/`fn`/`support`） |
| 最佳/耗时/资源 | `best_epoch`、`best_val_miou`、`improved`、`train_seconds`、`val_seconds`、`epoch_seconds`、`peak_memory_mb` |
| 训练口径与信息损失 | `train_selected_points`（该轮有效前视标注点累计）、`pca_explained_variance_total`、`resume_from_epoch` |

步平均只作波动定位，不用抽样均值替代全轮；验证先合并各帧混淆计数再算 IoU。

## 与历史编号的关系

- **旧 F2**（`experiments/residual_head_gradient_isolation`，`REDESIGN-F2-RESIDUAL`，10 轮联合训练）：
  §23.5 的「点头 vs 融合头」改对/改错/净改对（256,270 改对 / 129,015 改错 / 127,255 净改对，
  前视全场 +0.805）是本组要**沿用报法**的口径来源，但 F2 的残差路径与点云一起训练，**不是**本组的对照。
- **B23 / 等容量头**（`pointcloud_lab/extensions_b23_b25.py`）：历史对"新增容量"的对照思路。
  本组把等容量做实：P 与 V 参数量完全相同（9,296），只有辅助输入不同。
- **不能做的事**：不能把 T0 与 T3 两个不同学生之间的差额算成修正头收益。学生的差额属于训练期
  教师实验（§7），修正头的收益只在同学生内部（P − O、V − P、V − O）比较。
- 历史短训/末轮/十 TTA 的成绩与本组不可直接混表：本组只报告同一次前向的 O/P/V 单次原始点结果。

## 运行命令（服务器，项目根目录）

```bash
# 0) 一次 PCA：训练集 1024 帧 × 每帧最多 128 个有投影块 → 1024→64（不白化，禁止用验证集）
./experiments/fusion/frozen_student_correction/run.sh pca

# 1) 四条训练（每个学生 P/V 各一次，各自 50 轮；T3 两个头等 T3 权重就绪后再加）
./experiments/fusion/frozen_student_correction/run.sh train t0 p
./experiments/fusion/frozen_student_correction/run.sh train t0 v
# ./experiments/fusion/frozen_student_correction/run.sh train t3 p   # 未就绪：显式报错
# ./experiments/fusion/frozen_student_correction/run.sh train t3 v

# 2) 每个学生一次评测：同一次前向输出 O/P/V，条件 clean / blur / block_permute
./experiments/fusion/frozen_student_correction/run.sh eval t0
# 2b) 可选：另评偏航 ±3°（yaw_m3 yaw_p3）
./experiments/fusion/frozen_student_correction/run.sh eval-yaw t0

# 3) 中断续训（同一输出目录）
./experiments/fusion/frozen_student_correction/run.sh resume t0 p

# 4) 本机纯 CPU 自检
./experiments/fusion/frozen_student_correction/run.sh smoke
```

等价的完整命令（`GPU` 用物理 0/1，一次一张卡；配置是 `correction_50ep.json`）：

```bash
python experiments/fusion/frozen_student_correction/train.py --fit-pca \
    --paths configs/paths.local.json --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \
    --out runs/fsc_pca --gpu 0
python experiments/fusion/frozen_student_correction/train.py \
    --paths configs/paths.local.json --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \
    --student t0 --head p --pca runs/fsc_pca/dino_pca_1024_64.npz --gpu 0 --out runs/fsc_t0/p
python experiments/fusion/frozen_student_correction/train.py \
    --paths configs/paths.local.json --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \
    --student t0 --head v --pca runs/fsc_pca/dino_pca_1024_64.npz --gpu 1 --out runs/fsc_t0/v
python experiments/fusion/frozen_student_correction/evaluate.py \
    --paths configs/paths.local.json --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \
    --student t0 --student-out runs/fsc_t0 --pca runs/fsc_pca/dino_pca_1024_64.npz \
    --gpu 0 --out runs/fsc_t0/eval
```

`configs/paths.local.json` 需要：`ditr_root`、`data_root`、`config`（DITR 的
`semseg-ptv3_dino-L/config.py`）、`hf_cache`（DINOv2-L/14 权重缓存，离线加载）、
`t0_weight`（T0 自训纯点最佳权重，相对项目根）；可选 `t3_weight`（T3 就绪后）。

## 代码分工

| 文件 | 职责 |
|---|---|
| `paths.py` | `paths.local.json` 解析（必需键 `t0_weight/ditr_root/data_root/config/hf_cache`，可选 `t3_weight`），学生权重定位（T3 未就绪显式退出） |
| `pipeline.py` | 固定前视 frame reader（只保留 `CAM_FRONT`，含 clean/blur/yaw 条件）、`LabFrontMask` 投影/深度筛选 transform、**保留 §2.2 增强只关 Mix3D**、RNG 隔离与确定性 DataLoader |
| `frozen.py` | 冻结学生：严格加载纯点权重、纯点前向返回 `h/z`、`freeze()` 断言、DINOv2 块向量、1 m 邻域 h 均值、训练批图像形状还原 |
| `pca.py` | 训练集固定 PCA 1024→64（协方差特征分解、不白化），npz 保存/加载与解释方差 |
| `heads.py` | `CorrectionHead`（9,296 参数、末层零初始化）、P/V 上下文、`z + m × δ`、原始点聚合、概率基准、改对/改错计数、**配对初始化指纹** |
| `checkpoint.py` | 头断点（`model_best.pth` / `model_resume.pth`，原子写入，只含头权重） |
| `train.py` | 真实训练入口（含 `--fit-pca`）：§6.3 协议断言、预热+余弦、配对初始化、§10.1 逐轮记录 |
| `evaluate.py` | 真实评测入口：O/P/V × clean/blur/block_permute（可选 yaw_m3/yaw_p3），配对初始化核对 |
| `smoke.py` | 纯 CPU 自检（协议常量、调度端点、参数量、接线与口径；不产科研结论） |

## 产物

| 路径 | 内容 |
|---|---|
| `runs/fsc_pca/dino_pca_1024_64.npz` | PCA 均值、基、解释方差、帧数/块数、不白化标记；两学生共用 |
| `runs/fsc_pca/summary.json` | PCA 拟合报告（解释方差合计、实际帧数、向量数） |
| `runs/fsc_t0/<p\|v>/model/model_best.pth` | 验证最佳头权重（评测读取；只含头权重与验证信息） |
| `runs/fsc_t0/<p\|v>/model/model_resume.pth` | 训练期覆盖式断点，**正常完成后自动删除** |
| `runs/fsc_t0/<p\|v>/initial_parameters.json` | 配对初始化指纹（P/V 必须相同；评测入口据此核对） |
| `runs/fsc_t0/<p\|v>/metrics.jsonl` | 逐轮记录（见上表：步数/成功更新/损失/实测 LR/mIoU/mAcc/OA/逐类 TP-FP-FN/最佳轮/耗时/显存峰值/PCA 解释方差/可修正点数） |
| `runs/fsc_t0/<p\|v>/{config.py,train.log,first_step.json,summary.json,status.json}` | 生效配置、日志、首步参数更新检查、最佳轮与最佳验证、状态（`summary.json` 里另有增强列表、调度端点与初始化指纹） |
| `runs/fsc_t0/eval/summary_<condition>.json` | 每个条件的 O/P/V 全场/锥内/锥外 mIoU、mAcc、OA、逐类 IoU、可修正点数、改变点数、改对/改错/净改对 |
| `runs/fsc_t0/eval/summary.json` | 汇总：权重、PCA 摘要、各条件、配对初始化核对、解读顺序、点级口径 |

## PCA 与掩码：服务器必须核对的点

PCA：

1. `summary.json.explained_variance_total` 的实际值。**信息损失大时本组结论只适用于压缩方案**
   （§6.3 明说记录解释方差；压缩损失严重时结论只适用于该压缩方案）。
2. 实际取到的帧数是否为 1,024（训练集里没有合格投影的帧会跳过并记录 `frames_used`）。
3. npz 的 `frames/blocks_per_frame/whiten=False` 与配置一致；**确认没有任何验证帧参与拟合**。

掩码（本次改动最需要服务器核对的一处）：

1. `lab_uv` 现在直接取上游 `image_coord` 的前视列（原始点投影，已随 `ImageResize`/
   `ImageRandomHorizontalFlip` 同步），不再由本实现按原生宽高比缩放。需核对：训练 batch 里
   `image_coord` 的列数 = 图像路数 = 1（只保留 `CAM_FRONT`），且 `LabFrontMask` 运行时图像已是
   378×672；若上游 `ImageResize` 目标不是 378×672，`frozen.front_tokens` 会在块向量形状不是
   27×48 时直接报错。
2. 前视投影覆盖率（评测 `projection.projection_coverage_pct`）应与历史固定前视几何覆盖量级一致
   （参考：nuScenes 固定前视几何覆盖约 11.20%，见 §9 表）。
3. `LabFrontMask` 插在最后一个图像步骤之后、点增强之前：点增强只改 `coord`，不得改动
   `image_coord`/`image_mask`/`lab_depth`。若上游把某步增强也改投影，需在此处重新核对顺序。
4. `lab_uv` / `lab_project_mask` / `lab_depth` 是否真的穿过 `GridSample`（训练）与
   `test_cfg.voxelize + Collect`（评测）到达 batch/fragment（`configure_front_data` 里集中补键），
   **不允许**改成在模型里重算投影。
5. 3×3 最小原始深度参考是在**目标分辨率**上做的（`lab_depth` 是原始点相机深度，不随点增强改变）。

## 本机已验证 / 未验证

**已在服务器之外验证（纯 CPU，`python experiments/fusion/frozen_student_correction/smoke.py`）**

- **协议常量**：50 轮 / 单卡 12 / seed 28024989 / lr 1e-3 / wd 0.005 / 预热 5% / `mix_prob=0`、
  `mix3d=false`、保留点增强；旧 6 轮配置与"改回 6 轮 / 打开 Mix3D"的配置**必须被拒绝**（`SystemExit`）。
- **调度端点**：`round(总步数×5%)` 步线性升到 1e-3（首步 = 1e-3/预热步数），之后单调余弦，
  末步 ≈ 1e-5；50×2344 步量级下同样成立。
- **参数量不变**：单头正好 9,296，末层零初始化；`train.PROTOCOL["parameters"]` 与 `heads.PARAMETERS` 一致。
- **配对初始化**：同 seed 构造的 P/V 头指纹相同，换 seed 不同（评测入口比对两份指纹）。
- **零等价**：末层零初始化时最终分数与 `z` 完全相等；掩码外点不允许被修正；关闭修正恢复同一基准。
- **投影掩码（新口径）**：用上游 `image_coord`/`image_mask` + `lab_depth` 复现 3×3 最小原始深度 +
  `0.30 + 0.01*z` 规则；镜像（水平翻转同步）后掩码不变；可见掩码为 False 的点被剔除；
  缺投影键 / 视角越界报错。
- **图像批形状**：训练批 `[B*V,3,H,W]` 还原成 `[B,V,3,H,W]`（batch 12 下 V 头前向不再因 4 维形状报错，
  这是首版 batch>1 路径的隐藏 bug，本次一并修掉）。
- **增强契约**：`RandomRotate/RandomScale/RandomFlip/RandomJitter` 全部登记、`FrontCollator`
  拒绝非零 `mix_prob`。
- **transform 配置（用桩替换 `pointcept` 后调用 `configure_front_data`）**：训练 split 的点增强
  **一步不删**（只插入 `LabFrontMask`，位置在最后一个图像步骤之后、点增强之前），剔除任一点增强
  或缺图像步骤直接报错；`GridSample`/`Collect` 与 test 的 voxelize/Collect 都带上
  `lab_uv/lab_project_mask/lab_depth`；test 的 `aug_transform` 被置成 `[[]]`（单次恒等变换、无 TTA）。
- **偏航条件**：`yaw_m3`/`yaw_p3` 只改标定、图像 clean；配置里 `conditions` 与
  `optional_conditions` 一致。
- 1 m 邻域（同帧、最多 k 个、空邻域取 h）、PCA（正交归一、解释方差单调、不白化、numpy/torch 一致）、
  块置换（5 m 分档单循环、单块档保留原值）、改对/改错/净改对计数口径。
- 所有 `.py` 通过 `python -m py_compile`。

**未验证（必须服务器）**

- 真实 nuScenes 读盘、前视图像 → DITR 冻结 DINOv2-L/14 的 27×48 块向量、上游 `ImageResize`/
  `ImageRandomHorizontalFlip` 对 `image_coord` 的实际跟踪结果与键名。
- T0 官方 Pointcept 纯点权重加载进 DITR 点算子壳的逐键校验是否通过（不通过会报错退出，届时按报错
  列出的键核对，**不要**改成部分加载或换权重）。
- `api.get_image_feat` 的返回值形状与 `patch` 语义、图像是否已由上游归一化。
- 5 cm 网格采样后 `lab_*` 点键的顺序与 `coord` 一致（本实现把逐点键放在 collator 里自行拼接）。
- **50 轮 × 每轮 6,019 帧全场验证的实测开销**：首版只有 6 轮且无实测；按 §10.1 每轮验证是硬要求，
  若单次验证远超预期，改动选模方式前必须先经确认（不擅自改成隔轮验证）。
- **batch 12 + §2.2 点增强下的吞吐、显存与 workers 是否够用**（workers/prefetch 沿用 batch 6 的值）。
- **frame reader 仍沿用上游 `get_data` 的整帧读取**：它会读六路图并算六路投影，本组只用
  `CAM_FRONT`，其余五路是浪费的 I/O + 投影（首版同样如此，本次未改）。50 轮下若 DataLoader
  成为瓶颈，先测吞吐再决定是否另做一个只读前视的 reader（不改投影与掩码口径）。
- AMP 下头部的数值行为、每帧端到端延迟；10,000 帧级别的真实 O/P/V 差异；偏航 ±3° 条件的实际覆盖变化。

## 判读规则（沿用 §6.3）

1. 读表顺序：同学生 **P − O**（多一个纯点头够不够）→ 同学生 **V − P**（主比较，图像相对纯点上下文
   的增量）→ 同学生 **V − O**（打开相机的部署收益，连新增延迟/显存一起报）。
2. **V 胜 O 却不胜 P** → 优先简化为点修正（图像可省）。
3. 两种学生的 V 都胜 P，且模糊下**改错集中** → 再研究何时关闭相机。
4. **只有 T0 获益** → 优先选择性能接近且无需相机的 T3。
5. 错位（块置换）只表示**依赖性**，不把人为输入破坏量当作图像绝对收益。
6. 锥外若出现预测变化（`variants.*.outside` 的 O→V 改变点数非零），先定位掩码或片段聚合差异，
   那是 bug 而不是收益。
7. `(V − P)_T3 − (V − P)_T0` 一项在 T3 就绪前写「待」，不估数。

## 需决策/待确认的偏差

1. **旋转幅度**：§2.2 文字写「绕 z 轴 ±π 旋转」，但作者 DITR 图像配置与官方 PTv3 base 配置都是
   `RandomRotate(angle=[-1, 1])`（弧度，约 ±57.3°）。本组按**配置原样**执行（不重写增强），
   并把差异记进 `configs/correction_50ep.json` 的 `mixture.augmentation.spec_note`。
   若要严格照 ±π，需先确认冻结学生分布是否接受（会影响 h 的可比性）。
2. **点增强与图像对应**：作者的点增强（旋转/缩放/抖动/翻转）只改 `coord`，不改 `image_coord`；
   本组按 §6.3「保留成对的点增强和原始投影」保留这一作者口径 —— 冻结学生看到增强后的点，
   图像对应仍指向该原始点的真实像素（与作者 `points2image` + 图像变换跟踪一致）。
   **不**在增强后坐标上重算投影（那会把 V 头读到错误像素）。
3. **workers/prefetch 16/2** 沿用 batch 6 的值；batch 12 下未验证，建议服务器先跑 1 轮看吞吐。
4. 旧 6 轮首版从未产生结果与权重，因此没有历史值需要保留或对比（见上文「已撤回」）。
