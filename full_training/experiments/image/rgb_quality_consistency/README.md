# §4.4 图像质量退化：50% 批次模糊增强与有监督块一致性（clean / blur / blur_consistency）

**一句话。** 在 RGB 独立语义分割底座（冻结 DINOv2-L/14 + 线性头，稀疏投影监督）上，比较
「原图训练」「训练期 50% 批次对中央半宽半高区域做 31×31、σ=8 高斯模糊」「在模糊之上再加
0.25 倍干净/模糊双前向的有监督块 Smooth L1 一致性」三组，在同一批固定评测点上分别测
`clean / seen_blur / unseen_motion / unseen_dark` 四个条件，用**退化增量**与**相对 blur 的条件收益**
判断“抗退化”是否真的成立、以及正常输入是否被损害。

来源：`docs/EXPERIMENT_PROPOSALS.md` §4.4 第四行「模糊、一致性、生成」；协议沿用 §4.1 的
[RGB 底座](../_rgb_base/README.md)（50 轮 / 单卡 12 / seed 24549500 / 同标签与评测点）；记录口径
按 §10.1、判读按 §10.3。生成天气（AutoAWG 一类）**缺外部生成模型，单列缺条件，本包不实现**。

---

## 1 三组（同协议，只差训练期退化与损失项）

| variant | 训练图 | 额外损失 | 直接对照 |
|---|---|---|---|
| `clean` | 原图 | 无 | 底座 `_rgb_base` 原块语义组（同数据/同协议/同 seed/同分类头初值，**可复用底座结果**） |
| `blur` | 每批 50% 概率对**中央半宽半高**区域做 **31×31、σ=8** 高斯模糊（反射填充，标签与评测点不变） | 无 | `clean` |
| `blur_consistency` | 同 `blur`（同一判定、同一随机流） | 判定为模糊的批再加 **0.25 ×** 干净/模糊**两次前向**的**有监督块 Smooth L1**（两次共享同一冻结 DINOv2；目标分支 `no_grad` + `detach`） | `blur` |

三组共享：同一 seed（24549500）、同一数据顺序与颜色抖动/翻转随机流、同一分类头初值
（底座 `HEAD_SEED`）、同一优化器/调度/AMP、同一选模口径、**不引入任何新可训练参数**。
训练循环结构沿用底座；`clean` 组第一次跑可用来核对复现性（不预设逐位相等，CUDA 仍有非确定算子）。

## 2 评测四条件（同一批固定评测点，四条件完全一致）

| 条件 | 做法 | 训练中是否出现 |
|---|---|---|
| `clean` | 原图（仅 ImageNet 归一化） | 是（正常验证就是它） |
| `seen_blur` | **训练同参数**：中央半宽半高 31×31、σ=8 高斯模糊（与训练增强**同一函数**） | 是（blur 两组的 50% 批） |
| `unseen_motion` | **15 像素水平运动模糊**（长度 15 的均匀核、反射填充），训练中从未出现 | 否 |
| `unseen_dark` | **亮度 ×0.2**，在归一化空间按 ImageNet 均值/方差精确换算（= 原图像素 ×0.2 后归一化） | 否 |

- 条件**只改图像**：`model.apply_condition(images, condition)` 的签名里没有评测点或标签；
  评测点仍是底座 `labels.frame_targets` 在验证帧上固定的那批连续原像素坐标。
- `evaluate.py` 逐组逐条件累加时**断言**四条件的 `eval_points / frames / empty_images` 完全相同，
  不同就直接报错——防止“换条件顺手改了点数”。
- 四个绝对分同表列出；每轮普通验证与选模**始终用原图**（§10.2：不能拿退化条件重挑权重）。

## 3 怎么判读（主判读，禁止把正常输入变化当鲁棒性）

设 `s(G, D)` 为组 G 在条件 D 的稀疏 mIoU：

1. **退化增量**（每组各自相对自己的 clean）：`Δ(G,D) = s(G,D) − s(G,clean)`，负数是下降；
   同时输出 `drop = s(G,clean) − s(G,D)`。
2. **新方法相对 blur 的条件收益**：
   `gain(D) = (s(blur_consistency,D) − s(blur,D)) − (s(blur_consistency,clean) − s(blur,clean))`。
   等价写法（`evaluate.py` 两种都算并互相校验）：
   `blur 的退化下降 − blur_consistency 的退化下降`。
3. **正常输入变化单列**：`s(blur_consistency,clean) − s(blur,clean)` 与各组相对 `clean` 组
   （同条件）的差都放 `normal_increment_pct / normal_input_change_pct`，**不并入条件收益**。
   若新方法的正常分也掉了，条件收益为正不能说明“更鲁棒”，只能说“退化下相对少掉、正常下也掉”。
4. 主表同时看四个绝对分：收益只在 `seen_blur` 出现而 `unseen_motion/unseen_dark` 无变化，说明
   学到的是**训练同参数**的暴露效应，不能外推为一般退化鲁棒性。

## 4 协议（同底座，逐项可核对）

`configs/rgb_quality_50ep.json` 的 `protocol / data / labels / model / augmentation` 与底座
`configs/rgb_sparse_50ep.json` 逐项相同，并由底座 `paths.verify_protocol` **强制核对**
（改坏 epochs/seed/LR/输入尺寸等会直接报错）；本包 `model.quality_settings` 再核对退化参数
（kernel=31、σ=8、50% 批次、区域=中央半宽半高、motion=15、dark=0.2、一致性=0.25 Smooth L1、
四条件名单与顺序）。

| 项 | 值 |
|---|---|
| 数据/相机/输入 | nuScenes-lidarseg 官方 train/val；CAM_FRONT；378×672；点云只在离线标签与评测里出现 |
| 轮次/批量/seed | 50 轮全 train、每轮全 val；单卡全局 12；seed 24549500 |
| 优化/调度/AMP | AdamW 峰值 0.001、wd 0.01；5% 步线性预热 + 余弦到 1e-5；冻结编码器 bf16 前向、头 fp32、无 GradScaler |
| 损失 | 只有稀疏监督像素 CE（每图先平均再按有效图平均）+ `blur_consistency` 组的 0.25 倍一致性 |
| 选模 | 每轮**原图**验证稀疏 mIoU 最高者 → `model/model_best.pth`（三组同口径） |
| 评测 | 官方 val；单次、无增强、无 TTA；三组×四条件同一批评测点 |

## 5 实现位置

| 文件 | 内容 |
|---|---|
| `model.py` | 退化模块：`central_bounds`（区域 = `h//4:3h//4, w//4:3w//4`，与 `pointcloud_lab.proposal_data.corrupt_image` 同口径）、`gaussian_kernel`、`central_gaussian_blur`（可分离 31×31、σ=8、反射填充、区域外逐位不变）、`horizontal_motion_blur`（15 像素水平均匀核）、`darken`（归一化空间精确换算）、`apply_condition`（四条件，只吃图像）；判定：`batch_blur_decision`（每批一次、`mix_seed(seed,epoch,batch)` 派生 private Generator，不占全局随机流）；一致性：`block_index`（连续坐标→27×48 粗块）、`supervised_block_consistency`（有监督块 Smooth L1，目标 detach，块级等权）；双前向：`DualForward`（一次调用两次共享冻结编码器前向，返回模糊分支 logits + 一致性原值 + 0.25 加权值 + 块数）；`build_model`（直接建底座整网，不改结构参数） |
| `train.py` | 三组训练入口 `--variant clean\|blur\|blur_consistency`；与底座同一训练循环，只加“按批判定 + 模糊/双前向 + 一致性项 + 质量记录字段”；检查点身份含 `variant`（防止跨组续训/评测） |
| `evaluate.py` | 三组权重一次装入、每帧只读一次数据、四个条件复用同一批 `uv/cls/mask`；输出绝对分、退化增量、条件收益、正常输入变化、逐类与场景矩阵（组×条件×场景）；`clean` 标签可回退接受**底座** `model_best.pth` 身份 |
| `smoke.py` | 纯 CPU 自检（19 项断言）：不读数据、不建 DINOv2、不训练 |
| `configs/rgb_quality_50ep.json` | 协议 + 退化参数 + 四条件定义 + 判读口径 + 未验证清单 |
| `run.sh` | `smoke` / `train VARIANT [GPU]` / `eval [GPU]` 三条命令（只跑一条，不替你起服务器任务） |

不引入新模块：从而 `checkpoint` 保存的只有底座分类头，`summary.json` 与 `config.py` 记录 variant 与
全部退化参数。**不改底座、不改其它目录、不碰 `docs/`、不 git 提交、不训练。**

## 6 每轮记录（§10.1）

`epochs.csv` = 底座 127 列 + 本包 8 列：

```
variant, train_blur_batches, train_clean_batches, train_consistency_batches,
train_consistency_blocks, train_loss_ce, train_loss_consistency_raw,
train_loss_consistency_weighted
```

- `train_loss_total` = 优化目标（CE + 0.25×一致性）的更新步平均；`train_loss_ce` = CE 平均；
  `train_loss_consistency_raw` = 有该项的批上的 Smooth L1 原值平均（无则空）；
  `train_loss_consistency_weighted` = 0.25×原值在**全部更新步**上的平均（所以
  `total = ce + weighted`）。
- `train_blur_batches / train_clean_batches` 是本轮实际判定结果；`train_consistency_blocks` 是
  本轮参与一致性的有监督粗块数（机制证据，不是监督点数）。
- `trajectory.jsonl` 每 20 步另记该步 `blur_batch / consistency / consistency_blocks`。
- `evaluate.py` 产物：`metrics.json`（`groups` = 三组×四条件全部指标；`analysis.table` 12 行绝对分；
  `analysis.degradation`；`analysis.condition_gain`；`analysis.normal_increment_pct`）、
  `per_class.csv`、`scene_confusion.npz`（键 `variant|condition|...`）、`summary.json`。

## 7 命令

```bash
# 0) 本机纯 CPU 自检（不读数据、不建 DINOv2、不训练）
python experiments/image/rgb_quality_consistency/smoke.py

# 1) 三组完整训练（服务器；一条命令一组；PATHS 指向服务器 paths.local.json）
bash experiments/image/rgb_quality_consistency/run.sh train clean 0
bash experiments/image/rgb_quality_consistency/run.sh train blur 1
bash experiments/image/rgb_quality_consistency/run.sh train blur_consistency 0

# 2) 三组 × 四条件评测 + 条件收益表
bash experiments/image/rgb_quality_consistency/run.sh eval 0
```

也可以直接调用（等价）：

```bash
python experiments/image/rgb_quality_consistency/train.py --paths configs/paths.local.json \
  --config experiments/image/rgb_quality_consistency/configs/rgb_quality_50ep.json \
  --variant blur_consistency --gpu 0 --out runs/image_rgb_quality_blur_consistency

python experiments/image/rgb_quality_consistency/evaluate.py --paths configs/paths.local.json \
  --config experiments/image/rgb_quality_consistency/configs/rgb_quality_50ep.json --gpu 0 \
  --weight clean=runs/image_rgb_quality_clean/model/model_best.pth \
  --weight blur=runs/image_rgb_quality_blur/model/model_best.pth \
  --weight blur_consistency=runs/image_rgb_quality_blur_consistency/model/model_best.pth \
  --out runs/image_rgb_quality_eval
```

调试子集：`--limit 200 --allow-subset`（结果不得当协议成绩）。续训：同一 `--out` 加 `--resume`
（协议、variant、冻结编码器指纹必须一致）。

## 8 已验证（本机 Windows，CPU，无 GPU/无 timm/无真实数据）

- 四个 `.py` 全部 `python -m py_compile` 通过（Python 3.13.3 / torch 2.7.1+cpu）。
- `smoke.py` **19 项断言全部通过**、退出码 0（`python experiments/image/rgb_quality_consistency/smoke.py`）：
  1. 本包协议与底座 `verify_protocol` 逐项一致；改坏 epochs / 一致性权重 / σ / 条件名单均被拒。
  2. 模糊核 31×31、σ 由相邻权重比反解 = 8.0000、归一化、对称、峰在中心；区域 378×672 →
     rows 94:283、cols 168:504（= `h//4:3h//4`）；区域外逐位不变；可分离实现与独立 31×31
     二维核卷积一致；常量图保持；批内独立；小图报错。
  3. 运动模糊与 numpy 反射滑窗手算一致；逐行常数保持（只沿列混叠）；偶数核被拒。
  4. 暗光与「原图像素×0.2 后归一化」在 float 下等价；非法因子被拒。
  5. 50% 批次判定：同 (seed,epoch,batch) 恒定、2000 批比例 0.517、概率 0/1 边界、
     **不消耗全局 torch/numpy 随机流**、`mix_seed` 与底座 `pipeline.sample_seed` 同算法。
  6. 有监督块 Smooth L1 手算一致（0.65625，beta=1）；块号映射 6.5→0 / 13.9→0 / 14.0→1 / 边界夹紧；
     同块多点去重、空 mask → None、部分 mask 只算有效块；目标分支 detach、学生梯度 = 手算 sign/线性。
  7. 双前向封装：桩编码器 + 真实底座分类头；编码器恰好两次前向且都在 `no_grad`；一致性 = 手算；
     加权 = 0.25×原值；梯度只到分类头、编码器无梯度；空监督批 → None；负权重被拒。
  8. 四条件只改图像（签名断言）、uv/cls/mask 逐位不变、`clean` 返回原值、四条件互不相同、未知条件被拒。
  9. `epochs.csv` = 底座 127 列 + 本包 8 列 = 135 列，真实落盘一行往返列数正确。
  10. 条件收益表手算：退化增量、正常差单列、两种等价写法一致；缺对照时不产生收益表。
  11. 检查点身份：训练与评测同构、三组互不相同；`clean` 标签回退接受底座权重、
      `blur` 标签拒绝底座权重（不会把别的组权重静默当本组）。
- `train.py` / `evaluate.py` 可 import（不建 DINOv2、不要求 CUDA）。
- 另用一次性 CPU 桩数据 harness（**不属本包、未入库**）把真实 `train.run()` 与
  `evaluate.main()` 各跑了一遍：桩编码器 + 12 张假帧、2 轮、batch 2；三组 `epochs.csv` 均 135 列、
  `summary.json` completed、最佳权重落盘、恢复权重按规则删除；`blur` 组模糊批 = 3–4/6、
  `blur_consistency` 组一致性原值 > 0 且块数 > 0、`clean` 组模糊批 = 0；`evaluate.main()` 三组×
  四条件跑通，12 行绝对分、3 条条件收益、四条件 `eval_points` 相同、`clean` 标签回退到底座身份、
  `per_class.csv` / `scene_confusion.npz` 落盘。桩数据没有科研意义，只证明代码链路不报错。

## 9 未验证（逐条，第一次上服务器请按此清单核对）

1. **未见运动模糊的实现**：任务只给「15 像素水平运动模糊、反射填充」，本包取长度 15 的**均匀
   水平核**（单方向匀速拖影）。真实相机运动模糊的核形状、方向、长度都不同；`unseen_motion`
   的结论只能说明“对这一个合成核”的泛化，未验证真实运动模糊。
2. **双前向的显存与耗时**：`blur_consistency` 每个模糊批多一次冻结 DINOv2-L/14 前向（1,296 token），
   本机无 GPU，**未实测显存峰值与每轮秒数**。上线先看 `train_peak_gpu_mb`、`train_seconds`
   与 `trajectory.jsonl` 的 `peak_gpu_bytes`；单卡 12 是否仍稳定需实测（底座本身也未见实测）。
3. **真实天气不可得**：没有外部生成模型（AutoAWG 一类）与可用权重，四条件里没有真实雨/雾/雪，
   不实现、不评测、不能外推为真实天气鲁棒性。
4. **暗光施加在归一化空间**：与历史 `corrupt_image`（uint8 ×0.2 截断）数值略有差异；本包在
   float 归一化空间做精确换算（smoke 断言 float 等价），uint8 截断版本未验证。
5. **一致性的读法**：作用在分类头 27×48 粗 logits 的**有监督块**上（不是特征，不加额外残差模块）；
   “逐监督点”的另一种读法未实现、未对照。
6. **服务器真实数据链路**：info 索引字段、DINOv2 离线缓存、nuScenes 原图尺寸、帧数等沿底座
   `_rgb_base` 的未验证项；本包未重复核对（这些错会在第一帧读图/投影/建网时报错，不会静默）。
   第一次跑前建议先按底座 README §7 第 0 步核对稀疏标签覆盖。
7. **三组四条件是否可分辨**：未跑真实训练与评测，本包只有 CPU 结构自检；四条件分数与条件收益
   全部为待实测项。
8. **50% 判定的粒度**：本包是“**按批**判定、整批同糊”，不是按图独立 50%；batch=12 时每批
   要么 12 张全糊要么全不糊。与“按图 50%”的暴露分布不同，未做对照。
9. **模糊区域边界硬缝**：区域外逐位不变、区域内模糊，边界处是硬接缝（与历史 `corrupt_image`
   同口径）；真实失焦没有这种接缝，未做软化版本。
10. **clean 组复现性**：与底座训练循环结构一致（同 seed/协议/初值），但未在同一机器上逐位核对；
    `evaluate.py` 兼容底座 checkpoint 身份，可直接复用底座结果（推荐先这样跑，省一次 50 轮）。
11. **底座 `train.py` 的已知隐患（本包不改底座，只记录）**：底座 `train.py` 打印分类头日志时
    读取 `audit["frozen_parameters"]`，而 `_rgb_base/setup.audit_frozen()` 不返回该键
    （底座 smoke 也没覆盖到这行），首次真实运行会在建优化器后 `KeyError`。本包 `train.py`
    已改用 `describe["frozen_parameters"]` 规避；若“复用底座 clean 结果”靠的是从头跑底座，
    需要先由底座负责人修这一行（或使用此前已存在的底座 checkpoint）。本包未改动底座文件。

## 10 需决策的偏差（本包已按一种读法实现，请确认）

1. **一致性粒度**：`有监督块` → 实现为“含有效监督点的 14×14 粗块上块级等权”，而不是“逐监督点”。
   理由：DINOv2 token 就是 14×14 块；块级等权不会让点多的小目标块被放大。若要逐点读法，需另加
   `point` 粒度开关（本包未做）。
2. **一致性对象**：作用在分类头 logits（与主损失同空间），不引入旧 M1 的 `TokenResidual`
   零初始化残差。这样三组之间只差退化暴露与损失项、不差容量；若希望一致性作用在特征上，
   需另加模块（会引入新可训练参数，三组不再等容量）。
3. **训练模糊施加顺序**：在底座颜色抖动/翻转之后、归一化张量上施加（高斯模糊线性、与在
   uint8 原图上施加的差异只在 jitter 顺序与量化）。若要与历史 M1“先模糊后 jitter”完全一致，
   需要把模糊接进 `pipeline.FrameDataset`（会改底座，本包按“不改底座”没有这么做）。
4. **clean 组复用**：底座 `_rgb_base` 已有同 seed/协议/初值的完整训练结果时，直接用它作为
   `clean` 标签权重（`evaluate.py` 已支持）；若坚持三组都由本包训练，则 `clean` 只是同协议重跑，
   不增加对照价值。是否复用请确认。
5. **条件收益口径**：同时输出两种等价写法（相对差之差 / 退化下降之差）与正常输入变化；
   论文主表建议只报“条件收益 + 四个绝对分 + 正常差”，其余放附录。
6. **生成天气**：缺外部生成模型与授权权重，按 `docs/STATUS.md` 标“单列缺条件”，不实现。

## 11 明确不做 / 不越界

- 不改 `_rgb_base`、不改点云/融合/对应各包、不碰 `docs/`、不 git 提交、不启动训练。
- 不做 §4.2 的三组图像变体（由 `experiments/image/rgb_feature_variants` 负责）。
- 不做真实天气生成、不做 motion blur 的物理建模、不加 TTA。
- 不把本线的稀疏像素 mIoU 写成密集图像 mIoU 或点云全场 mIoU；本包分数只与同数据同评测点的
  自建 RGB 组比较，不与 DITR/点云网络比较。
