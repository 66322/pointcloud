# RGB 特征变体（§4.1 四组 / §4.2 机制）

> **2026-12-21 核心批次实测更新**　semantic_detail 完成 50 轮，最佳第 22 轮 61.9937% 稀疏 mIoU；对原块 +1.9947 pp，50/50 同轮验证胜出，15/16 类提升，construction_vehicle 下降。场景配对区间 [1.472, 2.820] pp；门控后的增量非零，等容量不分频对照尚缺。 [完整证据及候选结论](../../../../records/analyses/core_batch_observation_20261221.md)。

**一句话。** 在「原块语义」底座（冻结 DINOv2-L/14 末层 + 线性头，稀疏投影监督，投影像素上的
稀疏 mIoU）上，只换**残差增量分支**实现 §4.1 的另外三组（多层等容量 / 语义与细节 / 块内 RGB
细化），并补一组**块内坐标打乱**对照；数据、稀疏标签、评测点、训练循环、损失、增强、调度、
选模、检查点与记录全部复用 [`_rgb_base`](../_rgb_base/README.md)，**不改底座任何文件、不重训底座**。

```
experiments/image/rgb_feature_variants/
├── README.md            本文件
├── configs/rgb_feature_variants_50ep.json   协议（与底座逐项相同）+ 四组模型常量
├── model.py             四组整网、中间层 hook 提取、块内 RGB/坐标、打乱对照、build/loop_shim
├── train.py             薄封装：复用底座 train.py 的完整 50 轮循环（--variant）
├── evaluate.py          薄封装：复用底座 evaluate.py 的稀疏像素评测（--variant）
├── smoke.py             纯 CPU 自检（29 项；不读真实数据、不建 DINOv2、不训练）
└── run.sh               服务器入口（train/resume/eval/smoke）
```

> 本线的直接对照**只有自建 RGB 基线**（同数据、同协议、同评测点的 RGB 变体）。
> **禁止用点云网络或 DITR 作为这条线的对照**。分数口径必须是「**投影到的标注像素上的稀疏
> mIoU**」：不是密集图像 mIoU，也不是点云全场 mIoU。

---

## 1 四组定义（与 §4.1 组名表、§4.2 第 1–3 步的对应）

| variant | 中间层（hook，1-based） | 频带（§4.2 第 1 步） | 块内 RGB/坐标（§4.2 第 2–3 步） | 直接对照 |
|---|---|---|---|---|
| `multilayer_equal_capacity` | 第 **12/18/24** 层 | 不分频：原特征同时喂两个频带槽 | 34 通道**零填充** | `_rgb_base` 原块语义 |
| `semantic_detail` | 第 **12/18** 层 | 3×3 归一化低通 → 原值减低通 = 局部差异 | 34 通道**零填充** | `multilayer_equal_capacity` |
| `intra_patch_rgb` | 第 12/18 层 | 同上 | 32 维块内 RGB 细节 + 2 维块内横纵相对坐标 | `semantic_detail` |
| `intra_patch_shuffled` | 第 12/18 层 | 同上 | 同上，但块内坐标在**同块内**置换 | `intra_patch_rgb` |

四组**共用**：同一冻结 DINOv2-L/14（底座 `FrozenDino`）、同一分类头类与**同一初值**
（底座 `initialize_head` + `HEAD_SEED = 24549500`）、同一稀疏标签与评测点、同一增强/调度/选模、
同一 `logits_from_features` 接口（连续原像素坐标上双线性回采）。差异只在残差分支的输入。

## 2 统一计算链（四组同一组模块）

```
F   = 冻结 DINOv2 末层空间 token                  [B,1024,27,48]（与底座同一份）
Lℓ  = 第 ℓ 个 Transformer 块的空间 token           同一次前向、forward hook、去特殊 token
R    = reduce(F) / Rℓ = reduce(Lℓ)               1×1 卷积 1024→64（末层语义与中间层共用）
band = [Rℓ, Rℓ]（多层组） / [LPF(Rℓ), Rℓ−LPF(Rℓ)]（分频组）   3×3 均值低通、复制填充
Gℓ   = merge(band)                               1×1 卷积 128→64（中间层变化图）
s    = R@uv, cℓ = Gℓ@uv                          在投影位置双线性读 64 维（未用层槽 = 0）
x34  = 该位置 34 维块内 RGB/坐标                  不用块内 RGB 的两组按同一尺寸填零
h    = GELU(Linear([s, c12, c18, c24, x34]))     **64 维隐藏层**：末层语义 + 该位置中间层变化（+34）
g    = sigmoid(Linear(h))                        **逐通道门控**（1024 维）
Δ    = delta(h)                                  Linear 64→1024，权重与偏置**零初始化**
inc  = g ⊙ Δ                                     [B,N,1024] 的 1024 维增量
logits = sample_at(head(F), uv) + [head(Fp+inc) − head(Fp)]，Fp = sample_at(F, uv)
```

这与 §4.2 第 2–3 步逐句对应：**「把该位置的中间层变化和末层 64 维语义一起输入 64 维隐藏层」**
就是 `hidden`（线性 290→64 后 GELU）；**「用末层语义与局部变化预测门控，输出 1024 维增量，末层
零初始化，加回作者特征」**就是 `gate` 输出 1024 维逐通道门控缩放 `delta`（零初始化）的 1024 维
增量，增量加回该点末层特征后走**同一分类头**。块内 RGB（只在 `intra_patch_rgb` /
`intra_patch_shuffled` 生效）就是隐藏层输入的 34 列：

```
detail   = GELU(conv2(GELU(conv1(image))))        3→16→32、两次 3×3/stride 2/pad 1 → [B,32,95,168]
detail_at= 双线性读 detail（卷积中心口径，见 §6）   [B,N,32]
(rx,ry)  = 点相对所在 14×14 块中心的连续偏移        −0.5~0.5
x34      = [detail_at, rx, ry]                    [B,N,34]，直接拼进 64 维隐藏层的输入
```

点级增量用**「同一头差分」**加回（而不是先回采特征再算 logits）：底座是「27×48 粗 logits 再
双线性回采」，GELU 在回采之内；差分 `head(Fp+inc) − head(Fp)` 在 inc=0 时严格为 0，且不新增任何
头权重。注意实现里必须先算差分再与粗 logits 相加（写成 `a + b − b` 会因浮点舍入残留 ULP 级
差异，step 0 就不逐元素相等了）。

**step 0 等价**：1024 维增量的末层 `delta` 零初始化 ⇒ Δ=0 ⇒ inc=0 ⇒ 四组 logits 与底座原块
语义**逐元素相同**（`smoke.py` 用 `torch.equal` 断言）。因此四组与底座的差别只能来自训练后的增量。

## 3 四组同构、共用分类头初值、零填充

- **分类头**：直接构底座 `OriginalPatchHead`，再用底座 `initialize_head(..., HEAD_SEED)` 赋初值；
  `smoke.py` 逐参数与底座 `RGBSparseSegmentor` 比对（`torch.equal`）。点级增量复用**同一组头
  权重**（`_head_points`），不新增头、不改 `logits_from_features` 的评测口径。
- **模块集合与参数量四组完全一致**（见 §7）：`reduce / merge / hidden / gate / delta /
  rgb_conv1 / rgb_conv2`。隐藏层输入固定 290 维 = 64 语义 + 3×64 变化 + 34 块内通道；不用块内
  RGB 的两组 `side_input` 返回 `[B,N,34]` **零张量**（形状与参数量一致，不省略，34 个输入列
  恒为 0、梯度恒为 0）。
- **层槽零填充**：分频/块内 RGB 组不使用第 24 层槽，该槽的 64 维填入零（`hidden` 对应 64 个
  输入列恒为 0），让四组隐藏层输入宽度、形状与参数量一致。
- **零初始化只加在 1024 维增量的末层**（`delta`，Linear 64→1024）；`hidden` 与 `gate` 是普通
  初值，否则门控/隐藏层从零起步会让增量永远回不到非零（`delta` 先学，`gate/hidden` 之后才有梯度）。
- **多层组不分频的写法**：`band = [R, R]`（原特征同时喂两个频带槽），merge 仍为 128→64。
  没有写成 `[R, 0]`：那会让 merge 的一半权重**恒无梯度**（实际容量小于分频组），与「等容量」
  冲突。这是与最初草稿的一处有意修正。

## 4 与底座的接线（只换模型，不改底座文件）

| 项 | 底座 `_rgb_base` | 本包 |
|---|---|---|
| 数据 / 标签 / 评测点 / 增强 / 损失 / 优化器 / 调度 / 选模 / 记录 | 全部实现 | **原样复用**（薄封装直接调底座 `main()`） |
| 模型 | 冻结 DINOv2 + 分类头 | 冻结 DINOv2 **+ 同一分类头 + 残差增量分支（+ 块内 RGB）** |
| 建网点 | `modelmod.RGBSparseSegmentor.build(hidden, classes)` | `model.loop_shim(variant)` 提供同名建网点 |
| 组名/身份 | `paths.TREATMENT = "rgb_original_patch"` | 运行时改成 `rgb_variant_<variant>`（四组互不相同） |
| `features()` / `logits_from_features()` | 张量 / 粗回采 | **dict（末层+中间层）/ 同一回采 + 增量** |

`train.py` / `evaluate.py` 只做三件事：①`--variant` 选组并换 `modelmod` 替身；②把
`paths.TREATMENT` 换成该变体的 treatment——**检查点身份里带 treatment**，所以四组权重不能互串
（`checkpoint.load_best` 会核对）；③先用本包配置核对协议，再把其余参数原样转给底座入口。
底座的 `epochs.csv`（127 列）、`trajectory.jsonl`、`scene_confusion.npz`、`summary.json`、
`status.json`、`config.py`、`first_step.json`、`train.log`、`model_best.pth` 全部照旧产出；
`summary.json` 的 `model` 字段（`model.describe()`）换成该变体的结构与参数量，顶层 `group`
文本沿用底座（变体组名见 `model.group`）。

## 5 中间层提取（forward hook）与断言

`IntermediateLayerExtractor` 在**同一次**前向里给 `vit.blocks[层号−1]` 挂 forward hook
（第 24 块 = 最后一个块），每次 `features(image)` 新建、用完即摘：

1. 抓到的 token 含特殊 token（cls/register），按 `vit.num_prefix_tokens` 去掉；
2. **断言** `(batch, 1296, 1024)`：27×48=1296 个空间 token、1024 通道；每层必须恰好被捕获一次；
3. 归一化用 `vit.norm`（与 timm `get_intermediate_layers(norm=True)` 同口径），先转 **fp32** 再归一化；
4. 按 `(batch, row, column, channel)` 行优先 reshape 回 27×48（timm patch token 的展开顺序）；
5. 在 `no_grad + autocast(bfloat16)` 下工作（特征出 hook 后即转 fp32，可训练分支始终 fp32）。

本机 `smoke.py` 用**替身 ViT**（24 个 block、`num_prefix_tokens=1`、恒等 `norm`、token 里编码
序号/行列/层号）验证：每层 1296×1024、去 cls、27×48 行优先顺序、层号与 hook 对应、每层只抓一次、
hook 用完摘除、**token 数不对（26×48）→ ValueError、某层没抓到 → RuntimeError**、bf16 autocast 可跑。

## 6 块内 RGB 与块内坐标的口径

- **细节图**：ImageNet 归一化后的输入图 → `3→16→32`、两次 3×3/stride 2/pad 1 + GELU →
  `[B,32,95,168]`（378/672 的两次 stride 2：189→95、336→168）。
- **读图坐标**：卷积输出 j 的中心在输入 `2·(2j)=4j`（不是 resize 口径的 `4j+1.5`）。原像素 u
  对应特征坐标 `u/4`，`grid_sample` 的归一化坐标按**特征图自身尺寸**算：`z = 2(u/4+0.5)/S−1`。
  纵向上 `378/4 = 94.5 ≠ 95`，直接用 `(u+2)/H·2−1` 会差约 0.2%，所以必须用 S。
- **块号**：`floor((u+0.5)/14)`，等价于「像素号 `round(u)//14`」，块边界在 `14k+13.5`（相邻像素
  中心的中点，与底座粗网格边界一致）。块中心 `14k+6.5`，偏移 `(u−(14k+6.5))/14 ∈ [−0.5,0.5]`。
- **打乱对照**（`intra_patch_shuffled`）：块内按 `(块号, 块内坐标量化散列)` 排序，再用
  `(块号, 块内点数, seed)` 的整数混合派生 `step∈[1,k−1]` 做**块内循环移位**，最后 scatter 回原始
  点序。因此：同块内坐标**多重集不变、不跨块**、块内 1 点时不动、不消耗任何 RNG、同一批输入逐位
  可复现；只换坐标、不动该位置采到的 RGB 细节（要检验的正是「块内坐标/空间关系是否必要」）。
- 已知限制：模型接口拿不到帧号，置换随「帧在批里的位置」变化（验证/评测 `shuffle=False`，
  逐帧固定；训练每轮抽样顺序变，置换也随之变）；`uv` 补零的填充点会参与第 (0,0) 块的置换。

## 7 参数量

| 支路 | 形状 | 参数量 |
|---|---|---|
| 分类头（与底座同一组权重） | 1024→128→GELU→16 | 133,264 |
| `reduce` | 1×1 卷积 1024→64 | 65,600 |
| `merge` | 1×1 卷积 128→64 | 8,256 |
| `hidden`（§4.2 第 2 步的 64 维隐藏层） | Linear 290→64 + GELU | 18,624 |
| `gate`（逐通道门控） | Linear 64→1024 → sigmoid | 66,560 |
| `delta`（零初始化，1024 维增量） | Linear 64→1024 | 66,560 |
| `rgb_conv1` + `rgb_conv2` | 3→16→32，3×3/stride 2 | 448 + 4,640 = 5,088 |
| **可训练合计** | 四组完全相同 | **363,952**（≈0.36 M） |

- 底座原块语义组可训练参数 **133,264**；本包每组多 **230,688**。
- `model_best.pth` 只存可训练部分（约 1.4 MB）+ 验证信息与身份；冻结 DINOv2（约 3 亿级参数）
  不重复存，评测时重新从 `paths.hf_cache` 离线加载（参数量由 `describe()` / `audit_frozen` 在
  服务器实测记录）。
- 「等容量」指**参数量相等**；前向计算量略有差异：多层组跑 3 个层槽，分频组跑 2 个层槽 + 一次
  3×3 低通；块内 RGB 两组多两次 stride 2 卷积（34 通道进隐藏层，不再有独立 MLP）。

## 8 协议表（与底座逐项相同，`model.verify_config` 与 `paths.verify_protocol` 双重核对）

| 项 | 值 | 来源 |
|---|---|---|
| 数据 / 相机 / 输入 | nuScenes-lidarseg 官方 train/val（28130 / 6019 帧）、CAM_FRONT、378×672 | §4.1 |
| 轮次 | 50 轮全 train，每轮全 val（禁止提前结束） | §4.1「自定义完整周期建议」 |
| 全局 batch / GPU | 12（单卡一进程一 GPU） | 同上 |
| seed | 24549500 | 同上 |
| 优化器 | AdamW，峰值 0.001，wd 0.01（只作用于可训练分支与分类头） | 同上 |
| 调度 | 前 5% 步线性预热 → 余弦到 1e-5；总步数 = 50 × steps_per_epoch | 同上 |
| AMP | 冻结编码器前向 bf16 autocast（no_grad），可训练分支 fp32，无 GradScaler | 同上 |
| 损失 | 仅有效监督像素 CE；每图先平均再按有效图平均；空图不产生监督 | 同上 |
| 增强 | 亮度 0.4 / 对比度 0.4 / 饱和度 0.2 / 色调 0.1 / 水平翻转 0.5 | 同上 |
| 选模 | 每轮验证集投影有效位置上的 16 类稀疏 mIoU 最高者，同分保留较早轮 | §4.1 + §10.2 |
| 评测 | 单次、无增强、无 TTA；同一批连续原像素评测点上回采 | 底座约定 |

改协议必须同时改 `configs/rgb_feature_variants_50ep.json` 与底座 `paths.py` 常量，否则两边
核对直接报错（`smoke.py` 断言「改坏协议被拒」「误传底座配置被拒」）。

## 9 命令（服务器；从 `full_training` 目录执行）

```bash
# 0) 本机纯 CPU 自检（不读数据、不建 DINOv2、不训练）
python experiments/image/rgb_feature_variants/smoke.py

# 1) 四组各一次完整 50 轮（单卡；已有目录会拒绝覆盖）
for V in multilayer_equal_capacity semantic_detail intra_patch_rgb intra_patch_shuffled; do
  python experiments/image/rgb_feature_variants/train.py --variant "$V" \
    --paths configs/paths.local.json \
    --config experiments/image/rgb_feature_variants/configs/rgb_feature_variants_50ep.json \
    --gpu 0 --out "runs/image_rgb_feature_variants/$V"
done
# 或用入口脚本：
./experiments/image/rgb_feature_variants/run.sh train semantic_detail \
    runs/image_rgb_feature_variants/semantic_detail 0

# 2) 续训（同一 --out；协议/编码器指纹/变体必须一致）
python experiments/image/rgb_feature_variants/train.py --variant semantic_detail \
  --paths configs/paths.local.json \
  --config experiments/image/rgb_feature_variants/configs/rgb_feature_variants_50ep.json \
  --gpu 0 --out runs/image_rgb_feature_variants/semantic_detail --resume

# 3) 稀疏像素评测（读该组自己的 model_best.pth；treatment 不符会直接拒绝）
python experiments/image/rgb_feature_variants/evaluate.py --variant semantic_detail \
  --paths configs/paths.local.json \
  --config experiments/image/rgb_feature_variants/configs/rgb_feature_variants_50ep.json \
  --weight runs/image_rgb_feature_variants/semantic_detail/model/model_best.pth \
  --gpu 0 --out runs/image_rgb_feature_variants/semantic_detail/eval

# 4) 调试子集（必须显式确认；结果不得当协议成绩）
... --limit 200 --allow-subset
```

`paths.local.json` 见底座 README §7（`data_root / train_info / val_info / hf_cache`）。
输出目录与底座一致（`epochs.csv` / `trajectory.jsonl` / `scene_confusion.npz` / `summary.json` /
`status.json` / `config.py` / `first_step.json` / `train.log` / `model/model_best.pth`，
训练期 `model/model_resume.pth` 正常结束后删除）。

## 10 每轮看什么（§10.1 记录口径沿用底座；变体额外证据）

- 主指标仍是 `val_sparse_miou`（选模用它）；同时看 `val_miou_all16`、`val_macc`、`val_oa`、
  逐类 IoU/TP/FP/FN/support、每类监督覆盖、场景×16×16 混淆矩阵（全部由底座记录）。
- 变体身份：`summary.json` 的 `model` 字段（`treatment/variant/group/intermediate_layers/
  band_split/uses_intra_patch_rgb/shuffled_coordinates/参数分解/可训练参数量`）。
- 机制证据（`model.last_stats`，诊断用、不进计算图）：`gate_mean`（1024 维逐通道门控的均值，
  初始约 0.5）、`delta_abs_mean`（1024 维增量绝对均值）、`side_abs_mean`（34 通道输入的绝对值
  均值；不用块内 RGB 的两组应为 0，可确认零填充生效）。§4.2 第 4 步的「同块异类数、同块点是否
  得到不同向量、增量的分距离/分组统计」**本包没有专门入口**，需要在评测端另行统计。
- 零初始化的后果（正常且应记录）：step 0 只有分类头与 `delta` 有梯度，`reduce/merge/hidden/
  gate`（以及 rgb_conv）的梯度严格为 0；`delta` 离开零后这些上游分支才有梯度（`smoke.py` 断言
  这两阶段）。

## 11 已验证 / 未验证

**本机已验证（Windows，CPU，无 GPU / 无 timm / 无真实数据）**

- 4 个 `.py` 全部 `python -m py_compile` 通过（Python 3.13.3 / torch 2.7.1+cpu）。
- `python smoke.py` **29 项断言全部通过、退出码 0**：协议与底座逐项一致（含改坏协议/误传底座
  配置被拒）、四组同构（state_dict 键/形状、参数量 363,952、支路名单）、四组分类头与底座逐参数
  同初值、`build` 默认接底座 `FrozenDino`（替身替换验证）、零初始化、**step 0 四组 logits 与
  底座 `torch.equal`**、64 维隐藏层（290→64）与逐通道门控（64→1024）结构、34 维零填充、块内
  坐标口径、打乱置换（多重集/不跨块/单点不动/可复现/seed 生效）、hook（1296×1024/去 cls/层序/
  每层一次/摘 hook/报错路径）、bf16 autocast 可跑、两阶段反向与冻结审计、块内细节读图口径、
  `features→logits_from_features` 接口与 `loop_shim`。
- `train.py` / `evaluate.py` 可 import 并复用底座入口（本机不建 timm、不读数据）。

**未验证（需要服务器真实数据 / GPU / timm；第一次跑先看日志与首步校验）**

1. **timm 中间层 hook**：`vit.blocks[i]` 的输出必须是 tensor 且 `forward_features` 真的走完整条
   block 链；`vit.norm` 用于中间层的口径按 `get_intermediate_layers(norm=True)` 复制，未做数值核对。
   timm 版本差异（`num_prefix_tokens` 是否含 register、patch token 是否行优先、block 是否返回
   tuple）未实测——不符会**显式报错**，不会静默错位。
2. 第 12/18 层 token 是否确为 1024 通道（ViT-L/14 假定）；编码器 `channels` 与本包常量的对应未实测。
3. **显存与耗时**：中间层 hook 多缓存 2–3 层 27×48×1024、块内 RGB 两次 stride 2 卷积（378×672）、
   点级 1024 维增量（两次 1024→128→16 点级头）——单卡 batch 12 的峰值显存与每轮秒数本机无法实测。
4. 真实 DINOv2 + bf16 autocast 下的 **step 0 逐元素等价**未复测（本机只用替身编码器验证）。
5. **块内细节读图口径**（卷积中心 = 4j）只用替身解析特征图验证；真实细节图的数值影响未实测。
6. 打乱对照的置换随「帧在批里的位置」变化、填充点参与第 (0,0) 块置换（见 §6 限制）。
7. 底座的 `info` 索引相机/标定字段位置、原图是否 900×1600、DINOv2 缓存离线加载（沿用底座读法）。

## 12 能证明什么 / 不能证明什么

**能证明**：在**同数据、同协议、同评测点、同分类头初值**下，把中间层语义（12/18/24）、低频/
局部差异分工、块内 RGB 与块内坐标分别加进残差增量分支后，投影到的标注像素上的 16 类稀疏 mIoU
是否提高；提高来自哪一步（多层增容 → 分频 → 块内 RGB）；块内坐标打乱后收益是否消失，从而判断
「同块点读到不同向量」是否真的需要**空间关系**而非仅仅需要**输入方差**。

**不能证明**：不能写成密集图像 mIoU（没有稠密二维真值）；不能写成点云全场 mIoU（评测点只是投影
可见的稀疏像素）；不覆盖无标签区与遮挡区，存在**遮挡与无标签覆盖偏差**；单种子（24549500）、
单周期（50 轮），不做初始化/种子稳定性结论；四组「等容量」只保证参数量相等，不保证算力相等；
打乱对照只检验块内坐标，不检验 RGB 细节本身。

## 13 与 §4.2 文字的对照与需决策偏差

| 项 | §4.2 文字 | 本包实现 | 说明 |
|---|---|---|---|
| 多层组「不分频」 | 「输入原特征而不分频」 | `band=[R,R]`（原特征喂两个频带槽） | 不用 `[R,0]`：后者让 merge 一半权重恒无梯度，削弱「等容量」 |
| 1024 维增量的施加位置 | 「输出 1024 维增量，末层零初始化，加回作者特征」/「单独做图像时按像素查询」 | 增量在**投影像素**处加回该点采样到的末层特征 `Fp`，再走同一分类头；27×48 粗网格上不加 Δ | 按像素查询正是 §4.2 对单独做图像的说法；用「同一头差分」保证 step 0 与底座逐元素相同（见 §2） |
| 打乱对照的「按帧派生 RNG」 | 「按帧派生固定 RNG，不跨块」 | 由 `(seed, 批内位置, 块号, 块内点数, 块内坐标)` 派生的块内循环移位 | 模型接口拿不到帧号；不消耗 RNG、同一批输入可复现，验证/评测逐帧固定（见 §6） |
| 「等容量」 | 「使用与下一组相同的降维、门控和残差结构」 | 模块与参数量完全一致 | 前向计算量略有差异（3 槽 vs 2 槽+低通），已记录 |

「64 维隐藏层 → 逐通道门控 → 1024 维增量」按 §4.2 第 2–3 步字面实现（见 §2），已不再是与方案文字的
偏差。需要用户确认的只剩上表第 1 行（多层组 band 写法）；其余为工程实现细节，不改变科学对照。
