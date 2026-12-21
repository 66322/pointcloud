# §3.6 完整纯点整网（`full_point_model`）

> **2026-12-21 核心批次实测更新**　核心队列中 full 在首批更新前失败，优化器分组核对在 OneCycle 初始化后进行，将预热 LR 0.0002 与峰值 0.002 比较退出。参数分组与调度校核待修复，尚无性能结论；关联评测阻塞。 [完整证据及候选结论](../../../../records/analyses/core_batch_observation_20261221.md)。

**一个可以直接挑战 P0 的纯点整网**：整束稀疏增强 → E 编码器 → U 解码 → 回填头 → 格内均衡损失。
依据 `docs/EXPERIMENT_PROPOSALS.md` §3.6（另见 §3.2 E、§3.3 U、§3.4 第一/三行）。

本包**不重写任何机制**，按文件加载同组四个实现并调用它们的安装/接线函数（不改那些文件）：

| 组成 | 复用来源 | 本包调用位置 |
|---|---|---|
| 整束稀疏增强（0.5 概率、20%）| `experiments/point/beam_sparsify/augmentation.py` | `train.py` 的 `attach_sparsity` / `SparseCollator`；`evaluate.py` 的稀疏条件 |
| E 编码器（5/10 cm 子流形卷积 + 40 cm 区域摘要）| `experiments/point/local_global_encoder/model.py` | `model.build_*` 里的 `install_encoder` |
| U 解码（20→10、10→5 两级细节残差 + 门控）| `experiments/point/parent_child_decoder/model.py` | `install_parent_child_decoder` |
| 回填头 + 格内 1/n 加权 CE + 代表点 Lovász | `experiments/point/raw_point_head/model.py` | `install_raw_point_head`（`geom` / `zero`）|
| 训练/评测/记录底座（官方 base 配置、数据、优化器、每轮验证、断点、记录）| `experiments/point/_ptv3_base/` | `paths` / `pipeline` / `setup` / `checkpoint` / `record` / `evaluate` |

加载方式：`model.py` 用 `importlib` 按**文件路径**加载四个同组模块（四个包都有 `model.py`，不能用同名
import 互相覆盖），并把 `_ptv3_base` 加入 `sys.path`。同组文件一行未改。

## 1. 整网结构（文字图）

```text
单帧 XYZI（原始点，含真实线号供训练期稀疏）
   │  训练期：0.5 概率按扫描束整束移除约 20% 回波（beam_sparsify，几何增强之前）
   ▼
官方 base 训练/验证变换：旋转/缩放/翻转/抖动 → 5 cm GridSample → Collect         ← 原样，不改
   │  ← 在 5 cm GridSample **之前**抓“本帧未丢点”，重建 5 cm 原点→代表点逆索引
   ▼
E 编码器（§3.2，local_global_encoder）
   5 cm / 10 cm：自注意力分支 → 3×3×3 子流形稀疏卷积 + 逐点通道混合（保留残差与原 MLP）
   20 cm：原 PTv3 序列化块
   40 cm：第 3、6 块在原窗口注意力后加同帧 4×4×4 区域摘要交叉注意力（kv 64、4 头、零初始化出口）
   80 cm：原结构
   ▼
U 解码（§3.3，parent_child_decoder）：80→40、40→20 原样；20→10、10→5 两级
   输出 = 原上采样结果 + gate(父语义, 子特征) · detail(自身−均值, 相对质心/网格, 量程差, log 支持数)
   末层零初始化 ⇒ 装 U 的初始网络与原网络逐位相同；父格标签不参与
   ▼
原 seg_head（64 → 16）：代表点（5 cm 采样点）分类分数
   ▼
回填头（§3.4 第一行 + §3.6 第 3 条，raw_point_head）
   原点基础分数 = 所属代表点分数（按 origin_index 回填）
   附加 4 维：3 维格内偏移（原点−代表点，除以 5 cm）+ 1 维强度差（处理后相减）
   68 → 32 → 16（GELU），末层零初始化 ⇒ 原点分数 = 回填分数 + 0
   ▼
损失（回填头组合）：格内均衡原点 CE（每 5 cm 格总权重 1，权重 1）+ 代表点 Lovász（权重 1）
每轮选模：官方 data.val 的 5 cm 代表点全场 mIoU（与 P0 同口径）
          同一次骨干前向另记“回填头启用/关闭”两套原点 mIoU（只记录，不进选模）
终评：6019 帧原始点全场（单次 + 十组 TTA）、稀疏扰动 0.2/0.5/0.7、分层与逐类、净纠错、速度与内存
```

**两级逆映射都保留**（§3.6 第 3 条）：① 片段 `index`（代表点 → 帧点）累加 softmax；
② 帧 `inverse`（原始点 → 帧点）取回分数与格内偏移。评测时回填头的 4 维格内信息在**每个测试变换
自身坐标系**里计算（该组帧点坐标按 `index` 回填、再按 `inverse` 取回），不把 2.5 cm 预采样代表点
误当全部原始点。

## 2. 与 P0 / 各单点的关系

| 组 | 整束稀疏 | E | U | 回填头 | 训练 |
|---|---|---|---|---|---|
| **P0**（`reproduction/ptv3`）| – | – | – | – | 已有自训，**复用不重训**（普通验证 78.17、十 TTA 80.62）|
| E（`local_global_encoder`）| – | ✔ | – | – | 单点机制组 |
| U（`parent_child_decoder`）| – | – | ✔ | – | 单点机制组 |
| EU（STATUS 登记的 `encoder_decoder_joint`）| – | ✔ | ✔ | – | E+U 交互 |
| beam（`beam_sparsify`）| ✔ | – | – | – | 数据增强组 |
| raw_head（`raw_point_head`）| – | – | – | ✔ | 回填头组（geom vs zero）|
| **full（本组主组）** | ✔ | ✔ | ✔ | ✔（geom）| 整网 50 轮 |

- `full − P0` = **方法结果**（输入处理、损失、输出头、骨干同时变动，§3.6 允许作为方法结果）。
- 本组的四个消融是「**在整网内只去掉一项**」，用来定位整网增益来源；它们**不能**替代 E/U/beam/raw_head
  各自的单点对照（单臂结论仍以那些目录为准）。
- 本组是 EU 组的超集：`full` 同时含 E 与 U，但多出整束稀疏、回填头与格内均衡损失，所以不能直接读成
  “EU 的最终版”；两者结论都保留。
- P0 复用已有自训权重与成绩（`runs/continuous_r01/.../model/model_best.pth`），本包只训练 full 与四个消融。

## 3. 消融矩阵（每个都完整训练 50 轮，独立 `--out`）

| `--ablation` | 整束增强 | E | U | 4 维格内信息 | 与原网络参数量差 | 说明 |
|---|---|---|---|---|---|---|
| `full` | ✔ | ✔ | ✔ | 格内偏移+强度差 | `+E净差 +U新参数 +回填头` | §3.6 主组 |
| `minus_beam` | ✘ | ✔ | ✔ | 同上 | **完全相同** | 数据侧消融：网络与 full 一致，只关训练期稀疏 |
| `minus_encoder` | ✔ | ✘（原编码器）| ✔ | 同上 | `+U新参数 +回填头` | 去掉 E |
| `minus_decoder` | ✔ | ✔ | ✘（原解码）| 同上 | `+E净差 +回填头` | 去掉 U |
| `zero_geom` | ✔ | ✔ | ✔ | **显式置零**（保留原点监督）| 与 full 相同 | 分离“额外监督”与“格内几何” |

实现上四个组合各走一个**独立构建函数**（`build_full` / `build_minus_encoder` / `build_minus_decoder` /
`build_zero_geom`，`build_minus_beam` 与 `build_full` 同网络），`build_for_ablation` 只是字典查表，
没有 `if/elif` 拼模型。`minus_beam` 的差别写在 `ablation_plan`（`beam=False`）与训练入口的数据接线里。

结论范围：
- `full − minus_beam` = 整束稀疏增强在整网中的贡献（含交互；不是 beam 单臂的独立结论）。
- `full − minus_encoder` / `full − minus_decoder` = E / U 在**整网配置下**的贡献（与 E、U 单点组的
  净变化可能不同，因为骨干、损失、增强都变了）。
- `full − zero_geom` = 4 维格内几何信息本身的贡献（两组都有原点监督，只差这 4 个通道）。

## 4. 损失与「每格权重」口径

- 原点 CE：用**原始点标签**，每 5 cm 格内按 `1/n` 加权，**每格已标注点总权重恰为 1**（忽略点权重 0，
  跨帧不串格，格号 = `floor(坐标/0.05)` 拼原帧号）；格间按“有标注的格”等权平均 → 总权重 = 已标注格数。
- 代表点 Lovász：沿用上游 `model.criteria` 里的作者 `LovaszLoss`（`criterion(logits, target)`），
  用**代表点标签**，权重 1。
- 两项权重各 1，由回填头组合成 `loss`；`epochs.csv` 的 `train_loss_total` 记本组目标，
  `train_loss_main` 仍记代表点未加权 CE（与 P0 的 CE 对照），四项原值/加权值另写 `full_stats.jsonl`。
- 末层零初始化：训练第 0 步回填头残差恒为 0，因此“装头 = 原版 + 额外监督”，不改变起始网络。

## 5. 数据契约：原点逆索引的两条路径

**训练/每轮验证**　稀疏和几何增强后，在 GridSample 前保留原始点字段。由该次采样直接返回原点到代表点的逆映射，拼批时平移索引。没有最近邻回退。

**终评**　`_ptv3_base.pipeline.TestOrigin` 在预采样前保留 XYZI，用各增强组的坐标变换同步原始点。每个片段通过 `index` 与 `inverse` 复合得到覆盖点。

字段缺失（`origin_segment` / `inverse` / 坐标 / `geom` 组强度）一律**点名报错**，不猜字段名、
不拿代表点数据冒充原始点、不在缺强度时塞 0。

## 6. 记录（每轮）

`epochs.csv`（底座全部字段）：`epoch / train_steps / updates / amp_skipped / train_loss_total /
train_loss_main / train_loss_aux / lr_g*_{first,last,min,max} / val_loss / val_miou / val_macc / val_oa /
val_frames / val_labelled_points / 逐类 iou/support/tp/fp/fn / best_epoch / best_val_miou /
train_seconds / val_seconds / train_peak_gpu_mb / val_peak_gpu_mb / scene_confusion / scene_frames /
scene_source`。

`full_stats.jsonl`（每轮一行，§3.6 的额外要求）：

| 字段 | 内容 |
|---|---|
| `loss_parts_mean` | 格内加权原点 CE、原点 CE 原值、代表点 Lovász 原值/加权值（每步均值）|
| `train_points` | 每帧代表点数、原点数、原点/代表点比例、格对齐 strict/nearest 比例 |
| `validation_origin` | 回填头**关闭/启用**两套原始点 mIoU/mAcc/OA + 净纠错 + 原点/代表点比例 |
| `sparsity` | 每帧移除比分布、整束移除数分布、线号来源计数、稀疏帧比例（`minus_beam` 为 `null`）|
| `backfill` | 原点/代表点数、5 cm 格单类/多类比例、残差范数、两类损失原值/加权值 |
| `decoder` / `encoder` | U 每层父格/子点/单子点比例/门控均值；E 局部卷积与区域注意力耗时占比、每帧摘要数 |
| `train_peak_gpu_mb` / `val_peak_gpu_mb` | 训练/验证峰值显存 |

`trajectory.jsonl`（每 20 步）：loss、loss 分量、代表点/原点个数、LR、峰值显存。

## 7. 评测（`evaluate.py`）

读 `model/model_best.pth`（只读最佳权重，不读恢复权重），消融与网络结构从权重里的
`lab.protocol.ablation` 读出，**禁止猜**。

产出 `summary.json`：

- `origin_head_off`：关闭回填头（代表点分数按 inverse 回填）的原始点全场指标（单次与十组 TTA）——
  与 `_ptv3_base`/P0 同累加口径，可直接与 80.62 比。
- `origin_head_on`：启用回填头的原始点指标；`delta_head_on_vs_off`（总体 + 逐类）。
  `support.head_on_groups_per_origin_*` 记录每个原始点被多少个变换组覆盖（回填头按覆盖组数归一化）：
  一个测试变换组只覆盖它自己 5 cm 分片里的帧点，未被覆盖的原始点该组不参与累计（与作者规则一致）。
- `net_correction`：启用 vs 关闭的错转对/对转错（总数、逐真类）。
- `conflict`：同 5 cm 格单类/多类冲突点上的准确率（真值判定）与格计数。
- `strata`：距离 [0,20)/[20,40)/[40,∞) m、1 m 语义边界/内部，两套头都给。
- `sparsity`：稀疏条件（0.2/0.5/0.7 × beam/uniform）的帧级统计；指标只在保留点上算，support 会下降。
- `timing` / `peak_gpu_mb`：总耗时、数据/推理耗时、帧时延均值/P95、帧/秒、峰值显存。
- `scene`：场景混淆矩阵；`two_stage_inverse_mapping`：两级逆映射与每变换坐标系的说明。

## 8. 协议（与 §2 逐项一致，不得改）

| 项 | 值 |
|---|---|
| 初始化 | 随机（不加载任何权重，包括 P0）|
| 周期 | 50 轮完整训练；第 2/6/10/20/50 轮只是观察点 |
| batch / seed | 单卡全局 12 / 28024989 |
| 优化器 | AdamW，wd 0.005；CE + Lovász 权重各 1（本组由回填头组合格内均衡 CE + 代表点 Lovász）|
| LR | OneCycleLR（pct_start 0.04、div 10、final 100、cos）；block 组 0.0002，其余（含 E 区域摘要/U 细节头/回填头）0.002 |
| AMP | 开；只有成功更新才推进调度器 |
| 增强 | 官方 base 配置原样（z 旋转 ±π p=0.5、缩放 0.9–1.1、翻转 p=0.5、抖动 σ=0.005 clip=0.02、Mix3D 0.8）；整束稀疏在其之前 |
| 网格 | 训练 5 cm；验证/测试沿用官方配置 |
| 选模 | 每轮官方 val 的 5 cm 代表点全场 mIoU（与 P0 同口径）；启用回填头 |
| 终评 | 6019 帧原始点；单次恒等 + 十组 TTA（0.9/0.95/1/1.05/1.1 × 原向/翻转）；批量 1 |
| 稀疏条件 | clean + beam/uniform × 0.2/0.5/0.7 |
| 权重 | 长期只保留 `model/model_best.pth`（含 best epoch 与验证指标）；训练期 `model_resume.pth` 覆盖式，正常结束删除 |

## 9. 文件与命令

```
experiments/point/full_point_model/
├── README.md                      # 本文件
├── configs/full_point_50ep.json   # §2 协议 + §3.6 四项机制 + 五个消融登记
├── model.py                       # 整网组合 + 五个构建函数 + 原点逆索引/上游接口适配
├── train.py                       # 训练入口（--ablation），稀疏+原点逆索引接线、每轮记录
├── evaluate.py                    # 终评（原始点/十组 TTA/稀疏/分层/净纠错/速度内存）+ 每轮验证函数
├── smoke.py                       # 纯 CPU 结构自检（不需要数据/GPU/pointcept）
└── run.sh                         # 入口脚本
```

```bash
# 主组：50 轮完整训练（GPU 0/1 二选一；单卡即全局 12）
python experiments/point/full_point_model/train.py --paths configs/paths.local.json \
  --config experiments/point/full_point_model/configs/full_point_50ep.json \
  --ablation full --gpu 0 --out runs/full_point_model_full_r01

# 四个消融：各自独立 --out、各自完整 50 轮
python experiments/point/full_point_model/train.py ... --ablation minus_beam \
  --gpu 1 --out runs/full_point_model_minus_beam_r01
python experiments/point/full_point_model/train.py ... --ablation minus_encoder \
  --gpu 0 --out runs/full_point_model_minus_encoder_r01
python experiments/point/full_point_model/train.py ... --ablation minus_decoder \
  --gpu 1 --out runs/full_point_model_minus_decoder_r01
python experiments/point/full_point_model/train.py ... --ablation zero_geom \
  --gpu 0 --out runs/full_point_model_zero_geom_r01

# 续训（同一 --out、同一 --ablation；只在意外中断后用）
python experiments/point/full_point_model/train.py ... --ablation full \
  --gpu 0 --out runs/full_point_model_full_r01 --resume

# 单次恒等终评（原始点；含启用/关闭两套结果与净纠错）
python experiments/point/full_point_model/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/full_point_model/configs/full_point_50ep.json \
  --weight runs/full_point_model_full_r01/model/model_best.pth --tta 1 --gpu 0 \
  --out runs/full_point_model_full_r01/eval

# 十组 TTA（与单次比较）
python experiments/point/full_point_model/evaluate.py ... --tta 10 --gpu 0 \
  --out runs/full_point_model_full_r01/eval_tta10 \
  --compare-to runs/full_point_model_full_r01/eval/summary.json

# 稀疏扰动（0.2/0.5/0.7 × beam/uniform；与 clean 分开读数）
python experiments/point/full_point_model/evaluate.py ... --sparsity 0.5 --sparsity-mode beam \
  --out runs/full_point_model_full_r01/eval_beam_0.5

# 等价入口脚本
./run.sh train  runs/full_point_model_full_r01 full 0
./run.sh eval   runs/full_point_model_full_r01 0 10
./run.sh smoke
```

## 10. 产物

`epochs.csv`、`full_stats.jsonl`、`trajectory.jsonl`、`scene_confusion.npz`、`summary.json`、
`status.json`、`config.py`、`first_step.json`、`train.log`、`model/model_best.pth`；
正常结束后删除 `model/model_resume.pth`。评测目录：`summary.json`、`eval_config.py`、`status.json`。

## 11. 本机已验证（Python 3.13.3 / torch 2.7.1+cpu / numpy 2.2.6，无 GPU、无数据、无 pointcept）

```text
$ python -m py_compile experiments/point/full_point_model/{model,train,evaluate,smoke}.py
ok（4 个文件全部通过，无输出）

$ python experiments/point/full_point_model/smoke.py
冒烟通过：13 项（纯 CPU 合成点，不读真实数据、不训练、不产生科研结论）
```

`smoke.py` 覆盖（合成点到上游结构替身，不读数据/不加载 pointcept）：

1. 协议与 `_ptv3_base/paths.py` 常量逐项一致；`ablations` 与 `model.ABLATIONS`、`BUILDERS` 一致。
2. `ablation_plan` 的（整束增强, E, U, 4 维格内信息）开关与 §3.6 一致；未知消融报错。
3. 整束稀疏：`prob=0` 全保留、`prob=1` 按束移除约 19%（合成 32 线）且 beam/uniform 移除点数相同；
   原点号透传扩展在缺 `Collect` 时报错。
4. 原点逆索引：5 cm 格对齐得到正确的原点→代表点索引与 3 个字段（dtype/长度）；同格重复代表点、
   格对不上且未允许回退都点名报错；最近点回退计数 strict/nearest 正确。
5. 格内 1/n 权重：4 个 5 cm 格（含跨帧同坐标）每格总权重恰为 1，忽略点权重 0。
6. 五个构建函数在最小 PTv3 替身上各自完成前向：代表点 logits `(M,16)`、原点 logits `(N,16)`；
   **回填头末层零初始化 ⇒ `origin_logits == origin_base_logits`**；基础分数 = 代表点分数按索引取值。
7. 消融参数量差异与解析式一致：`full−minus_encoder` = E 净差（替身上 377,752）、
   `full−minus_decoder` = U 新参数（20,096）、`zero_geom`/`minus_beam` 与 `full` 相同、
   回填头 2,736。
8. U 末层零初始化时整模型输出与原模型**逐位相同**；随机化细节层后输出改变（门控没吞掉残差）。
9. E 替换后整网输出与原编码器不同（局部卷积块不是恒等）；区域摘要参数存在。
10. 训练态损失可算且有限、四项分量齐全、格内加权 CE ≠ 未加权 CE；`geom` 对原点格内偏移敏感、
    `zero_geom` 对同一扰动**不敏感**（4 维信息确实置零）。
11. 学习率分组意图：E 替代块参数名含 `block`（0.0002 组），区域摘要/U 细节头/回填头不含 `block`（0.002 组）。

## 12. 未验证 / 需服务器核对

1. **三个包接口在上游真实张量上的兼容性**：E 的 `install_encoder`（`model.backbone.enc` 的 5 个 stage、
   `SerializedAttention` 定位、`Point` 的 `feat/grid_coord/offset`）、U 的 `install_parent_child_decoder`
   （`SerializedUnpooling` 的 `proj/proj_skip/pooling_parent/pooling_inverse`）、回填头的
   `install_raw_point_head`（`seg_head` 64→16、`model.criteria` 里的 LovaszLoss）全部只在合成替身上验证过，
   未在官方 PTv3 base 真模型上跑过。任一接口不符时安装函数会点名报错，不会静默继续。
2. **整束稀疏与原点逆索引的顺序**：本实现用“在 `GridSample` 之前抓本帧全点”来保证稀疏在原点逆索引**之前**
   （与 §3.6 第 1 条一致），但 `GridSample` 是否真的从 `dataset.get_data → transform 链` 取值、`Collect`
   是否保留 `segment/strength`、以及 `transform` 列表里 `GridSample` 的类名，均需服务器核对；
   任何一项不符时 `train.OriginDataset` 在第一次取数据就报错。训练批是否会带 `origin_*` 字段同理
   （本包自己注入，不依赖上游提供）。
3. 仍需核对真实批次的逆映射、原始强度、代表点 Lovász 和拼批后各帧覆盖。小样本通过不代表实际数据已验证。
7. **test_mode 预分片与稀疏**：稀疏在 `dataset.get_data` 处施加，依赖 `test_mode` 的 `fragment_list`
   在每次 `__getitem__` 时重建（与 `beam_sparsify` 评测同一机制，未在真实数据上核对）；若预分片被缓存，
   稀疏条件会退化成 clean，需服务器确认。
8. **显存与耗时**：主组按方案预算约 18.47 卡时 + 结构开销（E 子流形卷积、U 两级细节头、
   回填头按 `origin_index` 的 gather、原始点 ≈ 代表点的 2–3 倍），终评 6.88 卡时 + 每帧多一套原点概率；
   峰值显存与每轮用时以 `epochs.csv`/`full_stats.jsonl`/`summary.json` 实测为准，本机未测。
9. 终评累计全部变换和片段。单片段可能只覆盖部分点，需核对每组累计的点集与原始点集一致。
10. **任何数值结论**（mIoU、净纠错数、冲突格准确率、稀疏扰动曲线）都需服务器实跑，本机未验证。

## 13. 需要决策的偏差（请确认后再实跑）

1. **每轮验证的原点结果需要验证集带原点字段**：本实现给验证集也挂了 `OriginDataset`（同一套“采样前全点”
   抓取），因此每轮能给出启用/关闭两套原点 mIoU；若希望验证只跑代表点（省时间），需要显式关闭这条。
2. **格对齐失败时的回退**：当前允许“最近代表点 ≤2×5 cm”回退并记录比例，超过 20% 报错。
   若要求**绝对严格**（不允许任何回退），把 `train.OriginDataset` 里的 `nearest_limit=None` 即可，
   但上游格取整若不同会直接训练不起来。
3. **评测的强度来源**：`geom` 组缺 `strength` 时直接报错。若允许用 0 或代表点强度近似（会污染强度差通道），
   需要在协议里显式写清楚并接受该偏差。
4. **消融的 `zero_geom`** 保留 4 个恒零通道（参数量与 full 完全相同），因此“只差格内几何信息”。
   若希望 zero_geom 用 64→32→16（参数更少），就不再是“同容量只去信息”，与 §3.6 的对照关系不符。
5. **`minus_beam` 的网络完全相同**：这是 §3.6 “只去掉整束增强”的直译；它的差别只在数据侧。
   如果希望 `minus_beam` 同时用 `uniform` 移除做对照，需要另加一臂（本包未做）。
6. **选模口径**：按 §3.6 第 3 条用“代表点普通验证 mIoU”选模（与 P0 同口径，使用启用回填头后的分数）；
   若希望按“回填头启用的原始点验证”选模，需要每轮跑 test_mode 原始点验证（成本大幅上升）。

## 14. 结论范围

- `full` 与 P0 同协议、同评测口径（6019 帧原始点、单次 + 十组 TTA），可以直接比；整网同时改动
  输入处理/损失/输出头/骨干，**整体获益可作为方法结果**，单点机制贡献只能由四个消融定位。
- 每个消融都完整训练 50 轮、各自同口径终评；不以第 2/6/10/20 轮的阶段成绩排名或筛选。
- 训练期普通验证（代表点 mIoU）与终评（原始点/十组 TTA）分列；稀疏条件的 support 会下降，
  必须与 clean 分开读数。
- 本机只验证了结构与口径（第 11 节），没有训练也没有任何科研结论（第 12 节逐条列出未验证项）。
