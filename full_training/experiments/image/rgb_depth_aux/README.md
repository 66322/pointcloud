# §4.4 语义与深度几何：等容量辅助分类头 / 训练期稀疏深度头

**一句话。** 在 §4.1 底座（冻结 DINOv2-L/14 + 线性头，稀疏投影标签）上，**训练和推理都只读单张
CAM_FRONT RGB**，只加一个零初始化的 128→16 训练期分支：`aux_head` 用它在同一批标签上做辅助
分类（**容量对照**），`depth_head` 只监督它第 0 通道为**对数深度**（**0.1 × 有效深度点上的
Smooth L1**，beta=1.0），**推理前整支移除**。三组（含 `main`＝底座原样）除这个小分支外，数据、
标签、增强、调度、选模、评测点全部相同。

> 本线的直接对照**只有自建 RGB 组内部**（`main` / `aux_head` / `depth_head`）。
> **禁止用点云网络或 DITR 作为这条线的对照**；**禁止把真值深度（或任何点云/深度张量）送进推理**。
> 依据：`docs/EXPERIMENT_PROPOSALS.md` §4.4 第二行「语义与深度几何」+ §4.1 协议 + §10.1 记录口径。

---

## 1 三组与归因逻辑

| 组名 | 模型差异 | 训练期损失 | 训练 / 评测入口 |
|---|---|---|---|
| `main` | 底座原样：1024→128→GELU→16 类，无辅助分支 | 只在有效监督像素上的 CE | 复用 `experiments/image/_rgb_base` 的 50 轮结果，**本包不训练**；评测用底座 `evaluate.py`（`run.sh eval-main` 转发） |
| `aux_head` | 同一共享干 + 零初始化分支 128→16，做辅助 16 类分类 | 主 CE + **1.0** × 辅助 CE（同一批标签） | `train.py --variant aux_head` / `evaluate.py --variant aux_head` |
| `depth_head` | 同一共享干 + **同一个** 128→16 分支，只监督第 0 通道为 log 深度（输出 27×48×1） | 主 CE + **0.1** × 有效深度点上的 Smooth L1(log depth) | `train.py --variant depth_head` / `evaluate.py --variant depth_head` |

**为什么必须同时做 `aux_head`。** §4.4 的对照是「额外容量」对「深度监督」。若只有
`main` 与 `depth_head`，深度组相对基线提高时分不清是深度目标有用、还是「多了一个带梯度通路的
分支」有用。`aux_head` 与 `depth_head` 共用同一个分支模块形状（各 2,064 参数，严格相等），
唯一差别是监督目标：它多出来的容量/梯度通路与深度组完全一样。

**归因规则（写进 README，避免事后改口径）**：

- `depth_head` 相对 `main` 提高、而 `aux_head` 不提高 → 可以把差异归因于**深度监督**。
- 两组同幅相对 `main` 提高 → 只能说明「多一个带梯度通路的分支/额外容量」有用，**不能**说深度有用。
- `depth_head` 与 `aux_head` 都不动 → 该深度辅助项在 50 轮里没有可测的主任务收益（同样是有用结论）。

## 2 模型与参数量（`model.py`）

```
image 378×672 ──(冻结 DINOv2-L/14, patch 14)──▶ F: 27×48×1024（no_grad + bf16 autocast）
                 ┌─ 主头（三组共用，底座同一个类、同一初值）：
F ──1×1 conv 1024→128──▶ GELU ──1×1 conv 128→16──▶ 27×48×16 粗 logits ──回采──▶ [N,16]
                 └─ 训练期分支（零初始化，推理前 drop_aux_branch() 整支移除）：
GELU 输出 ──1×1 conv 128→16──▶ 27×48×16
     aux_head  ：16 类辅助 CE（同一批标签）
     depth_head：只取第 0 通道 → 27×48×1 log 深度 → 在保留像素上回采 → 0.1 × Smooth L1
```

| 部分 | 参数量（不含冻结编码器） | 说明 |
|---|---|---|
| 主头 `1024→128` | 131,200 | 与底座逐参数相同（同一个 `initialize_head(HEAD_SEED)`） |
| 主头 `128→16` | 2,064 | 同上 |
| 训练期分支 `128→16` | 2,064 | 权重与偏置**全零**初始化；两组同一个形状 |
| `main` 可训练 | 133,264 | — |
| `aux_head` / `depth_head` 可训练 | 135,328 | 两组严格相等，只差监督目标 |
| 冻结 DINOv2-L/14 | 约 3.0 亿（约 1.2 GB） | 不进优化器；检查点只存可训练部分（约 0.53 MB） |

**两条实现约束（都是实验能否成立的前提）**：

1. **分支必须读主头的共享干**（`head.project` / `head.activate` 这几个模块本身，不是副本）。
   编码器冻结、特征是 `no_grad`，若分支另起一套 1024→128，它的损失对主头没有梯度通路，三组主头
   会完全一样，实验退化成「挂一个无关分支」。`smoke.py` 断言：零初始化时分支对共享干梯度为 0，
   分支更新一步后共享干获得非零梯度。
2. **零初始化不能影响主头**。分支零初始化 → 组网时主头输出与底座 `torch.equal`（`smoke.py` 断言），
   深度图/辅助输出恒为 0；把分支权重改成任意非零值后主头输出**仍然**逐元素相同（分支没有通往主头
   输出的边）。三组因此共用同一分类头初值，step 0 就是可比的。

**深度组为什么是 16 通道而不是 1 通道**：为了满足 §4.4 的「**等容量**辅助分类头」。16 通道里只有
通道 0 被监督，其余 15 通道无梯度、恒为 0，因此深度组的**有效**容量不大于辅助分类组。这比
「辅助头 128→16、深度头 128→1」更严格地控制了参数量，代价是深度头多 15 个无用通道（计算可忽略）。

## 3 深度目标口径（`train.py:depth_targets`）

| 项 | 口径 |
|---|---|
| 来源 | `pointcloud_lab.proposal_data.camera_geometry(condition="clean")` 的 `lab_depth`＝**逐点光轴深度 z**（米）；来自训练/验证帧**标注点投影**，不是真值深度图，也不是网络输入 |
| 点集 | **与主头完全同一批保留像素**：保留规则原样调用底座 `labels.frame_targets`（同像素只留最近正深度、深度并列且类别冲突则整像素忽略、无标签/越界忽略），本包**不重写冲突规则** |
| 选深度的候选集 | 与语义标签同一候选集：可见 + 有限 + `z>0` + 有标签 + 落在输入栅格内；逐像素取**最小 z**，命中的正是被保留的那个最近点（更近但**无标签**的点不提供深度） |
| 目标值 | `log(z)`（自然对数，米）；`z` 全部有限且 `>0`，不会产生 NaN/Inf 目标 |
| 有效位 | **主头同一个 mask**（这些点按构造都有正深度，没有额外的 `depth_mask`）；`collate` 的补零位 `depth=0`、非正/非有限值在损失里再排除一次 |
| 损失 | `0.1 × SmoothL1(log 预测, log 真值)`，beta=1.0（`|x|<1` 段 `0.5x²`，否则 `|x|−0.5`） |
| 归约 | 与主 CE 同口径：每图先在有效深度点上平均，再按**有有效深度点的图**平均；整批无有效深度 → 返回 `None`（不产生深度监督） |
| 增强同步 | 只做水平翻转；翻转只改横坐标 `u→(W−1)−u`，**深度不插值、不改值**，与 `uv` 行对齐 |
| 覆盖分母 | `depth_coverage_pct = 100 × 有效深度点 / 标注投影点 points_labelled`。**注意**：按构造它恒等于语义监督覆盖率（每个保留像素都有正深度），所以这个字段只用来核对这条恒等关系与逐帧点数量级，不是新的覆盖信息 |
| 诊断量 | `depth_abs_log_err`（训练批上的平均绝对 log 误差）、`depth_rel_err_pct`；只在训练批上算（验证集不做深度监督，**没有验证深度指标**，深度精度也不是本线指标） |

实现上每帧多一次 `camera_geometry`（numpy，单相机，与底座 `labels.py` 那次相同参数）：这样做是为了
**不修改底座 `labels.py`**，同时保证保留像素集合与深度来自同一套规则，而不是重写一遍冲突逻辑。

## 4 推理路径校验（硬约束，三处代码 + 自检）

> 协议原文：**「推理去掉深度头」**、**「不能将真值深度送入 RGB 推理」**。

1. **结构上不可能**：模型的推理入口 `features(image)` / `logits_from_features(features, uv)` /
   `inference_logits(image, uv)` 的签名里**没有任何深度参数**（传 `depth=` 直接 `TypeError`）。
   深度只通过训练期方法 `depth_map` / `depth_at` 出现。
2. **推理前移除分支**：`evaluate.py` 先 `model.drop_aux_branch()` 再 `model.assert_inference_ready()`
   （`branch is None` 才算就绪）；没移除就调用推理入口会直接 `RuntimeError`。移除后
   `branch_map` / `depth_at` 一律报错，`state_dict()` 里也不再有 `branch.*`。
3. **逐批断言数据无深度**：`evaluate.depth_free_batch(packed)` 对每一批调用
   `model.assert_no_depth_input`——键名含 `depth`（或正好是 `z` / `range_m` / `meters` 一类）就报错。
   评测数据集用的是底座 `pipeline.FrameDataset`，**根本不生成深度目标**；`metrics.json` /
   `summary.json` 写 `inference_depth_input: false`、`depth_targets_computed: false`、
   `aux_branch_removed: true`。

`smoke.py` 对上述每一条都有断言（签名扫描、`depth=` 抛 `TypeError`、注入 `depth` 键的批次被拒、
移除前推理报错、移除后推理正常且与移除前主头输出逐元素相同）。

## 5 协议表（`configs/rgb_depth_aux_50ep.json` ↔ 底座 `paths.py` 常量，代码逐项核对）

| 项 | 值 | 出处 |
|---|---|---|
| 数据 | nuScenes-lidarseg 官方 train/val（28130 / 6019 帧） | §4.1 |
| 相机 / 输入 | CAM_FRONT / 378×672（网格 27×48） | §4.1 |
| 轮次 | 50 轮全 train，每轮全 val（禁止提前结束） | §4.1「自定义完整周期建议」 |
| 全局 batch | 12（单卡一进程一 GPU） | 同上 |
| seed | 24549500 | 同上（仅固定抽样，不称作者二维复现） |
| 优化器 | AdamW，峰值 0.001，wd 0.01，单参数组（共享干 + 主头 + 分支） | 同上 |
| 调度 | 前 5% 步线性预热 → 余弦到 1e-5；总步数 = 50 × steps_per_epoch | 同上 |
| AMP | 冻结编码器前向 bf16（`no_grad` + autocast），头/分支 fp32，无 GradScaler | 同上（"AMP"） |
| 损失 | 主 CE（每图先平均再按有效图平均）；aux +1.0×辅助 CE；depth +0.1×SmoothL1(log depth) | §4.1 + §4.4 |
| 增强 | 亮度 0.4、对比度 0.4、饱和度 0.2、色调 0.1、水平翻转 0.5；同一 `(seed, epoch, index)` 随机流 | §4.1 |
| 选模 | 每轮验证集投影有效位置上的 16 类稀疏 mIoU 最高者（同分保留较早轮） | §4.1 + §10.2 |
| 评测 | 单次、无增强、无 TTA；只在投影到的标注像素上 | 本包约定 |

`steps_per_epoch = ceil(28130/12) = 2345`，50 轮总步数 = 117,250，预热 ≈ 5,863 步；`drop_last=False`，
summary 落盘实际值。协议常量由底座 `paths.verify_protocol` 逐项核对，**改轮次/批量/seed/LR/
增强/帧数会被直接拒绝**；本包另核对 `depth weight=0.1`、`beta=1.0`、分支通道数、辅助权重。

## 6 目录与代码分工

```
experiments/image/rgb_depth_aux/
├── README.md                       本文件
├── configs/rgb_depth_aux_50ep.json 协议 + 三组定义 + 深度口径 + 记录列（与代码互校）
├── model.py                        两组整网 + 对数深度损失 + 推理保护 + 协议核对
├── train.py                        --variant aux_head|depth_head 训练（底座循环薄实现 + 稀疏深度目标）
├── evaluate.py                     稀疏像素评测（移除训练期分支、逐批断言无深度；main 用底座入口）
├── smoke.py                        纯 CPU 自检（13 项断言，不读数据、不建 DINOv2、不训练）
└── run.sh                          服务器命令封装（train / resume / eval / eval-main / smoke）
```

**复用而不重写**（全部来自 `experiments/image/_rgb_base`，本包不改底座任何文件）：

| 复用 | 内容 |
|---|---|
| `paths.py` | 协议常量、`paths.local.json` 解析、子集闸门、`verify_protocol` |
| `labels.py` | 投影 / 同像素最近正深度 / 并列冲突 / 忽略规则 / 连续评测点 / 翻转同步 |
| `pipeline.py` | 读图与缩放、颜色抖动、翻转、RNG 隔离、`EpochSampler`、变长补零、CE 每图平均 |
| `model.py` | `FrozenDino`、`initialize_head`、`OriginalPatchHead`、`normalize_coords`、`sample_at` |
| `setup.py` | AdamW、预热+余弦、AMP 上下文、冻结审计 |
| `checkpoint.py` | 只存可训练部分的 resume/best + 身份核对（本包把 `variant` 放进身份字典） |
| `record.py` | 16×16 混淆矩阵、逐类 TP/FP/FN/support、覆盖、`epochs.csv`、场景矩阵 |

底座与后续包的接线方式不变：`model.py` 若被底座 `train.py` 调用是按 `RGBSparseSegmentor.build`
约定；本包不改这条约定，只在自己的入口里用自己的 `model.build(variant, ...)`。

`train.py` 用 `spawn` 起 DataLoader worker；数据集类定义在入口脚本里（`__main__`），spawn 会按路径
重新导入主脚本，所以**用脚本方式启动**（`run.sh` 的做法），不要在交互式/import 方式里跑训练。

## 7 服务器命令

`paths.local.json` 与底座**同一份**（键名见 `experiments/image/_rgb_base/README.md` §7：
`data_root` / `train_info` / `val_info` / `hf_cache`）。

```bash
# 0) 本机纯 CPU 自检（不读数据、不建 DINOv2、不训练）
bash experiments/image/rgb_depth_aux/run.sh smoke

# 1) 完整协议训练（两组各一次，两张卡各跑一组；50 轮，禁止提前结束）
bash experiments/image/rgb_depth_aux/run.sh train aux_head  runs/image_rgb_depth_aux/aux_head  0
bash experiments/image/rgb_depth_aux/run.sh train depth_head runs/image_rgb_depth_aux/depth_head 1

# 2) 续训（同一 --out；协议、变体与冻结编码器指纹必须一致）
bash experiments/image/rgb_depth_aux/run.sh resume depth_head runs/image_rgb_depth_aux/depth_head 1

# 3) 稀疏像素评测（读 model_best.pth；先移除训练期分支、逐批断言无深度）
bash experiments/image/rgb_depth_aux/run.sh eval aux_head \
  runs/image_rgb_depth_aux/aux_head/model/model_best.pth runs/image_rgb_depth_aux/aux_head_eval 0
bash experiments/image/rgb_depth_aux/run.sh eval depth_head \
  runs/image_rgb_depth_aux/depth_head/model/model_best.pth runs/image_rgb_depth_aux/depth_head_eval 1

# 4) 对照 main：直接用底座入口（同一稀疏口径、同一批评测点）
bash experiments/image/rgb_depth_aux/run.sh eval-main \
  runs/image_rgb_base/model/model_best.pth runs/image_rgb_depth_aux/main_eval 0
```

调试子集：`--limit 200 --allow-subset`（`train.py` / `evaluate.py` 都有；缺 `--allow-subset` 直接拒绝），
子集运行在 `status.json` / `summary.json` 记 `subset_debug: true`，**不得当作协议成绩**。

输出目录（`train.py`）：`epochs.csv`（每轮一行，140 列）、`trajectory.jsonl`（每 20 步）、
`scene_confusion.npz`、`summary.json`、`status.json`、`config.py`、`first_step.json`、`train.log`、
`model/model_best.pth`、`model/model_resume.pth`（训练期覆盖式，正常结束后删除）。

## 8 每轮记录（`epochs.csv` = 底座 127 列 + 本包 13 列）

新增列及口径：`variant`；`train_loss_ce`（主 CE 未加权均值，分母＝有监督的批数）；
`aux_loss_raw` / `aux_loss_weighted`（辅助 CE 未加权/加权，分母＝有辅助项的批数）；
`depth_loss_raw` / `depth_loss_weighted`（Smooth L1 未加权/加权，分母＝有深度项的批数）；
`depth_valid_points`（本轮有效深度点总数）；`depth_coverage_pct`（见 §3，恒等于语义监督覆盖率）；
`depth_abs_log_err` / `depth_rel_err_pct`（按有效图加权平均）；`aux_branch_parameters` /
`depth_head_parameters`（2064）；`inference_depth_input`（**恒为 `false`**）。

`train_loss_total` 是**优化目标**（含加权辅助项），`train_loss_ce` 是主任务未加权 CE；两组的
`train_loss_total` 不可直接比较，比较主任务只看 `train_loss_ce` 与验证指标。验证 loss 只算主 CE。

## 9 已验证 / 未验证

**本机已验证（Windows，CPU，无 GPU / 无 timm / 无真实数据）**

- 4 个 `.py` 全部通过 `python -m py_compile`（Python 3.13.3 / torch 2.7.1+cpu）。
- `smoke.py` **13 项断言全部通过、退出码 0**：协议核对与被改坏的协议被拒；三组形状与参数量
  （`main` 133,264 / `aux_head`=`depth_head` 135,328，只多 2,064 的分支）；零初始化不影响主头
  （逐参数相同、`torch.equal`、分支改成 1 后仍相同）；对数深度损失手算（含两段公式、每图平均、
  梯度）；无效深度不参与（0/负/NaN/Inf/mask=False，全无效→`None`）；推理接口无深度参数与三处断言；
  深度目标口径（同候选集最近正深度、无标签近点不提供深度、并列冲突像素不出现、翻转/空帧/多点）；
  辅助项塑形共享干（step0 梯度 0 → 分支更新后非零）；检查点身份（三组不串用、只存可训练部分）；
  `epochs.csv` 列与行对齐；日志里的冻结参数量取自 `describe()`（`setup.audit_frozen` 没有该键）。
- `train.py` / `evaluate.py` 可 import 且 `--help` 正常（不触发 timm / pointcept）；`--variant main`
  在训练入口被明确拒绝（main 复用底座结果）。
- 深度目标函数在合成相机上与底座 `labels.frame_targets` 使用同一批点（同一候选集、同一冲突规则）。

**未验证（需要服务器真实数据 / GPU）**

1. **深度目标的真实规模**：每帧有效深度点数量级、`points_farther` 与 `pixels_tie_ignored` 的实际
   比例，只有真实数据能给出；本机无数据。`depth_coverage_pct` 按构造恒等于语义监督覆盖率，
   **不构成新的覆盖结论**。
2. **两项损失的量级与相互影响**：主 CE 与 `0.1×SmoothL1(log depth)`（及 `1.0×` 辅助 CE）在真实
   数据上的数值范围、梯度尺度、相对权重是否合适未实测。深度权重 0.1 由 §4.4 固定不改；
   **beta=1.0 是 Smooth L1 默认值，协议未规定**。
3. **显存与耗时**：单卡 batch 12 下多一个 27×48 上的 1×1 卷积分支的峰值显存与每轮秒数未实测；
   深度目标每帧多一次 numpy `camera_geometry`（预计毫秒级）未实测。
4. 底座 README §9 的未验证项同样适用：info 索引键名、CAM_FRONT 原图是否为 900×1600、
   DINOv2-L/14 是否从 `hf_cache` 离线加载成功、训练集 28130 帧、稀疏投影是否覆盖全部 16 类。
5. 辅助分类头权重 1.0 是本包的对照设计（§4.4 只规定深度项 0.1），未在真实数据上确认这是最强的
   容量对照口径。
6. 深度分支用 16 通道换等容量：没有验证「1 通道深度头」是否反而主任务更好（那会破坏等容量对照，
   属于另一组实验）。

## 10 能证明什么 / 不能证明什么

**能证明。** 在同一批投影标注像素（同一批连续原像素坐标、同一增强、同一步数）上，训练期加一个
**0.1 倍对数深度**辅助项、且推理完全去掉该分支时，16 类稀疏 mIoU 相对 `main` 与 `aux_head` 的变化；
以及「这个变化是否只能由深度监督解释」（`aux_head` 分摊掉额外容量与梯度通路）。逐类 IoU 与覆盖可以
回答误差是否集中在近/远物体、小目标、同块异类上，配合 `depth_abs_log_err` 看「深度项本身是否可学」。

**不能证明。**

- 不能写成密集图像 mIoU（没有稠密二维真值），也不能写成点云全场 mIoU（评测点只是投影可见的稀疏
  像素）；不覆盖无标签区域与遮挡区，存在**遮挡与无标签覆盖偏差**。
- **不能把深度精度当本线主指标**：`depth_abs_log_err` 只是训练批上的诊断量，不是验证/测试深度指标，
  也没有独立深度真值（目标本身来自标注点投影）。
- 不能把本次结论外推成「RGB 推理可以用深度」：真值深度只在训练期、只作辅助损失；推理路径在代码
  结构上就取不到深度（§4）。
- 单种子（24549500），不做初始化稳定性结论；「50 轮是本稀疏任务拟定的完整周期」，不是作者二维复现。
- 若 `depth_head` 与 `aux_head` 同幅提高，**不能**说深度监督有贡献（见 §1 归因规则）。

## 11 与方案原文的偏差与待决策项（请审核）

1. **深度分支通道数** ＝ 16（只监督第 0 通道）而不是 1：为了让「等容量辅助分类头」成立
   （两组分支参数严格相等）。代价是深度头多 15 个无梯度通道。若更希望「深度头就是 1 通道」，
   那么 `aux_head` 需要改成 128→1 的辅助分支（无法做 16 类分类），对照语义就得另设计。
2. **Smooth L1 的 beta=1.0**：§4.4 只写「Smooth L1」，未规定 beta；取 PyTorch 默认 1.0，
   已在配置与 README 标注。
3. **辅助分类权重 1.0**：§4.4 只规定深度项 0.1，辅助项权重是本包对照设计。
4. **深度目标用二次投影取最近正深度**，而不是修改底座 `labels.py` 让它同时返回深度：
   这样底座一行不动、保留像素集合与深度保证同源；代价是每帧多一次 numpy 投影（毫秒级）。
5. **有效深度位＝语义 mask**（没有独立 depth_mask）：保留像素按构造都有正深度，多一个 mask 只会
   多一个恒真的字段；损失函数仍会排除非正/非有限/补零位（防御性）。
6. **`main` 组的评测走底座入口**（`run.sh eval-main`），本包 `evaluate.py` 只评两组训练过的变体；
   三者输出的字段同构（`metrics.json` / `per_class.csv` / `scene_confusion.npz`），可直接并表。
