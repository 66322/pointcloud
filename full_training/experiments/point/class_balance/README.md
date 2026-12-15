# 类别均衡与背景误报监督（`class_balance`）

**问题。** 纯点 PTv3 在 nuScenes-lidarseg 上，少数前景类（摩托车、挂车等）的误差里有多少来自
“被背景大类误报拖累”，即背景点被高置信判成前景？`docs/EXPERIMENT_PROPOSALS.md` §3.4 第四行给
了两条互不包含的独立改法，本目录把它们和原版对照放在同一 §2 纯点协议下：

| 组 | 训练 | 改动 | treatment |
|---|---|---|---|
| `p0` | **不训练**（复用已有自训 P0 最佳权重） | 原样 CE + Lovász | 底座 `ptv3_base` |
| `freq` | 50 轮从头 | CE 换成**训练集类别频率平方根倒数加权**（归一、截断 [0.5,2]），Lovász 不变 | `class_balance_freq` |
| `bgfp` | 50 轮从头 | 原 CE + **背景误报项**：每帧取最高前景置信的 10% 背景点加 0.2 倍 CE；类别对事先固定 | `class_balance_bgfp` |

直接对照是 P0（`reproduction/ptv3/README.md`：普通验证最佳 78.17、十组 TTA 80.62、117,155 次更新）。
`freq − P0` 是只改 CE 类别权重的净变化；`bgfp − P0` 是只加背景误报监督的净变化；两组之间互不包含。

**同条件（不得改）**：官方 PTv3 base 配置、随机初始化、单卡全局 12、50 轮、seed 28024989、
AdamW wd 0.005、OneCycleLR（pct_start 0.04 / div 10 / final 100，block 0.0002 其余 0.002）、AMP、
作者原增强（含 Mix3D 0.8）、每轮普通验证按全场 mIoU 选最佳、6019 帧原始点终评。
**有意改变**：只有损失的 CE 监督项（freq）或额外加一项背景误报 CE（bgfp）。

## 与底座的关系

训练循环、数据管道、优化/调度、检查点、逐轮记录、评测口径全部来自同组共享底座
`experiments/point/_ptv3_base/`（只 import 它的 `paths`/`pipeline`/`setup`/`checkpoint`/`record`
与 `evaluate.py` 的逐帧概率/分层函数，不复制协议常量）。本目录只写方法本体与记录扩展：

| 文件 | 职责 |
|---|---|
| `model.py` | 加权 CE、背景误报项、训练集类频统计与缓存加载/校验、损失分量组装、epochs.csv 扩展字段 |
| `train.py` | 训练入口（`--method freq|bgfp`；`p0` 不训练故无此分支） |
| `evaluate.py` | 评测入口（`--method p0|freq|bgfp`；底座字段 + 固定混淆对 + 置信分布 + 距离分层） |
| `smoke.py` | 纯 CPU 结构自检（10 项，见下） |
| `configs/class_balance_50ep.json` | 三组定义、协议、类频公式与截断、10%/0.2 参数、固定类别对、来源 |
| `run.sh` | train / resume / eval / smoke 四条入口 |

## 权重公式与截断落地位置

- **常量**：`model.py::FORMULA`（`w_raw_c = 1 / sqrt(p_c)`）、`NORMALIZATION`（除以 support>0 类的
  均值）、`CLIP = (0.5, 2.0)`；协议 JSON 的 `class_frequency` 段由
  `model.settings_from_protocol` 逐项核对，**改一处必须两边同时改**，否则训练直接拒绝。
- **统计**：`model.count_train_labels` 只用 `cfg.data.train` 的 `dataset.get_data(index)`
  （几何增强 / 5 cm 体素化 / Mix3D 之前）累计 16 类 support，忽略 -1 与 255；`split="train"` 写进记录。
  底座 `setup.check_splits` 已强制 `cfg.data.train.split == "train"`。
- **权重**：`model.class_weights` 依次做 平方根倒数 → 除以 present 类均值（截断前均值为 1）→ 截断
  [0.5,2]；support=0 的类按最稀类处理（截断到上界）并显式记录。
- **加载/校验**：`model.save_class_frequency` / `load_class_frequency` / `verify_class_frequency`；
  续训读回 `class_frequency.json` 时校验 split=train、训练集帧数一致、support 与 points 自洽、
  落盘权重 == 按 support 重算的权重、权重全在截断区间内；任一项不符拒绝续训。
- **使用**：`train.py` 里 `weighted_ce(logits, target, weight)`，weight 为截断后的 16 维张量；
  Lovász 不加权。每轮权重向量作为 `w_<类名>` 列写进 `epochs.csv`，另有 `class_weight_min/max/mean/clipped`。

归一按“截断前 present 类均值为 1”，截断后再各截一部分，因此截断后均值不必等于 1（记录里
`mean_after_clip` 会写出实际值）。加权 CE 用 `F.cross_entropy(weight=..., reduction="mean")`，
PyTorch 语义是**按权重点数和归一**（不是按点数），本机已用 CPU 手算核对（见已验证）。

## 背景误报项（bgfp）的实现与固定类别对

- **背景大类（6）**：`driveable_surface, other_flat, sidewalk, terrain, manmade, vegetation`；
  **前景类（10）**：其余车辆/弱势交通参与者类。两者不交叠且正好覆盖 16 类。
- **固定类别对**：`植被→摩托车`、`人造物→挂车`（`model.PAIRS`，协议同值，smoke 断言）。
  类别对在训练前写死，**不按验证集结果调整、不做动态挖例**。
- **每段选择**：候选 = 真值属于固定类别对的背景大类；得分 = 模型对该点“所属类别对前景类”的
  softmax 概率（`p(motorcycle)` / `p(trailer)`）；每段取
  `k = max(1, round(0.1 × 候选数))`，确定性降序、平局按点号升序，被选点号升序返回。
- **“每帧”的定义**：训练 batch 是 Mix3D 之后的拼接张量，原始帧身份不可恢复；本实现用上游
  `point_collate_fn` 的 `offset`（累计点数）切出的每个 **batch 段**当作“一帧”，并把来源写进
  `bgfp_per_frame_source`。`offset` 缺失时整批当一段（记录 `whole_batch`）；`offset` 末项不等于总
  点数或非严格递增时直接报错。
- **额外项**：`0.2 × CE(被选点, reduction=mean)`，与监督 CE、Lovász 一起逐项相加；某段没有候选点时
  该段选 0 个，整个 batch 都没选中时额外项为可微的 0（`logits.sum() * 0`），空步数逐轮记录。
- **禁用验证集动态挖例**：`select_background_points(probabilities, target, settings)` 只接收当前
  训练 batch 的概率与训练真值，签名里没有任何数据集/验证集参数；smoke 用
  `inspect.signature` + 函数体标识扫描做结构断言。

## 损失分量与记录

总损失**逐项相加**，不做隐式缩放：`总 = 监督 CE（freq 加权 / bgfp 原始）+ Lovász + 额外项（仅 bgfp）`。
`model.assemble_total` 只做加法，训练每个 epoch 结束后会断言“分量和 == 总损失”，不符直接报错不落盘。

| 产物 | 内容 |
|---|---|
| `epochs.csv` | 底座 110 列（epoch/步数/更新数/AMP 跳过/总·主·辅助损失/LR 分组首末极值/验证 loss·mIoU·mAcc·OA/逐类 IoU·support·TP·FP·FN/最佳轮/耗时/显存/场景矩阵）+ 扩展 37 列：`train_loss_raw_ce`、`train_loss_weighted_ce`、`train_loss_extra`、`train_loss_lovasz`、`class_weight_min/max/mean/clipped`、`w_<16 类>`、`bgfp_steps/segments/eligible_points/selected_points/selected_ratio/empty_steps/selected_argmax_foreground/selected_argmax_paired_foreground/pair_vegetation_to_motorcycle/pair_manmade_to_trailer/selected_vegetation/selected_manmade/per_frame_source` |
| `class_frequency.json` | 仅 freq：训练集 support/frequency/inverse_sqrt/normalized/clipped 五向量、帧数、有效点数、subset、截断类名、零支持类 |
| `first_step.json` | 首步分量（原 CE / 加权 CE / Lovász / 额外项 / 总）、更新参数、bgfp 首段统计，以及**作者 criteria 内部 loss 与本实现 原CE+Lovász 的交叉核对差值** |
| `trajectory.jsonl` | 每 20 步：loss 与五分量、bgfp 候选/被选点数、LR、点数、耗时、峰值显存 |
| `summary.json` | 底座 summary 字段 + 三组定义、类别权重来源与完整向量、bgfp 参数与 50 轮累计统计、损失分量口径 |
| `scene_confusion.npz` | 每轮覆盖写，`epoch` 键标识轮次 |

`p0` 不产生训练产物，直接复用历史 `model_best.pth`；评测用 `evaluate.py --method p0`。

## 评测口径

与底座完全一致：逐片段前向 → 按片段 `index` 累加 softmax → 2.5 cm `inverse` 回到**原始点**再算指标；
批量 1；`--tta 1` 单次恒等、`--tta 10` 五尺度 × 原向/翻转。指标：

- **全场** mIoU / mAcc / OA，逐类 IoU、TP/FP/FN/support（`record.scores`）；
- **固定混淆对**：植被→摩托车、人造物→挂车，两个方向都报（背景真值→前景预测 = 该前景类 FP 的来源；
  前景真值→背景预测 = 该前景类 FN 的来源），并给出该前景类 FP 中来自对应背景大类的占比；另报
  背景→前景、前景→背景的合计点数；
- **置信分布**：前景真值点、背景真值点、背景真值被判前景、类别对命中点的“最高前景置信”
  （10 个前景类最大 softmax）的 mean 与 p50/p90/p95/p99；1000 桶直方图 + 桶内线性插值，误差 ≤ 1/1000；
- **按距离分层**：`[0,20)/[20,40)/[40,∞)` m 与语义边界/内部（沿用底座 `strata_masks`）；
- 场景混淆矩阵、耗时、峰值显存。

这两项新增**只作诊断**，不回灌训练、不用于挑例（训练期挖例只用训练 batch 与训练真值）。

## 判读口径（写进结论，不允许事后放宽）

1. `freq − P0`、`bgfp − P0` 分别只说明“只改 CE 权重”和“只加背景误报监督”的净变化；两者不是同一
   方法的两个部件，不能互相相加当“组合收益”。
2. **若某少数类召回升（FN 降）但背景大类假阳性大幅上升（背景→前景 FP 明显增加），不称为长尾改进**，
   只能写“把背景误判换成了前景误判/提高了前景召回并以背景假阳性为代价”。
3. 主看 IoU、逐类 FP/FN、混淆对两方向计数与置信分布；mIoU 提升但背景假阳性大增的组按第 2 条处理。
4. 与 P0 比较必须同口径：同 6019 帧原始点、同 `test_aug_count`、同选模规则；`p0` 权重来自历史运行器，
   其选模轮次不在本组重跑，需在记录里注明这一点。
5. 第 2/6/10/20/50 轮只作过程观察，**禁止以短训排名提前筛选**；`--plan-epochs` 只服务“50 轮计划但
   人工提前观察”，该成绩不得用于排名。

## 准备与命令（服务器，仓库根目录）

`paths.local.json` 与底座相同（`ditr_root`/`data_root`/`ptv3_config`/`hf_cache`，可选 `info`/
`nuscenes_samples`），本组不新增路径键。

```bash
# CPU 结构自检（不需要数据/GPU）
python experiments/point/class_balance/smoke.py

# 训练（50 轮完整训练；GPU 0/1 二选一）
python experiments/point/class_balance/train.py --paths configs/paths.local.json \
  --config experiments/point/class_balance/configs/class_balance_50ep.json \
  --method freq --gpu 0 --out runs/class_balance_freq_r01
python experiments/point/class_balance/train.py --paths configs/paths.local.json \
  --config experiments/point/class_balance/configs/class_balance_50ep.json \
  --method bgfp --gpu 0 --out runs/class_balance_bgfp_r01

# 续训（同一 --out、同一 --method、同一协议；意外中断后才用）
python experiments/point/class_balance/train.py ... --method bgfp \
  --out runs/class_balance_bgfp_r01 --resume

# 评测（单次恒等；十组 TTA 把 --tta 换成 10 并改 --out 目录）
python experiments/point/class_balance/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/class_balance/configs/class_balance_50ep.json \
  --method bgfp --weight runs/class_balance_bgfp_r01/model/model_best.pth \
  --tta 1 --gpu 0 --out runs/class_balance_bgfp_r01/eval
# p0（复用历史自训权重，--weight 缺省取协议登记路径）
python experiments/point/class_balance/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/class_balance/configs/class_balance_50ep.json \
  --method p0 --tta 1 --gpu 0 --out runs/class_balance_p0_eval

# 等价入口脚本
bash experiments/point/class_balance/run.sh smoke
bash experiments/point/class_balance/run.sh train  freq runs/class_balance_freq_r01 0
bash experiments/point/class_balance/run.sh eval   bgfp runs/class_balance_bgfp_r01 0 1
```

## 本机已验证（Python 3.13.3 / torch 2.7.1+cpu / numpy 2.2.6，无 GPU、无数据、无上游 pointcept）

```text
$ python -m py_compile experiments/point/class_balance/{model,train,evaluate,smoke}.py
ok（4 个文件全部通过，无输出）

$ python experiments/point/class_balance/smoke.py
类别均衡自检（Python 3.13.3，torch 2.7.1+cpu，CPU）
[ok] 协议常量与方法段逐项核对 — epochs=50 batch=12 seed=28024989 ratio=0.1 extra=0.2 clip=(0.5, 2.0) pairs=(('vegetation', 'motorcycle'), ('manmade', 'trailer'))
[ok] 类别权重：平方根倒数 → 归一 → 截断 [0.5,2] — 极端频率下截断类=15/16（例 ['barrier', 'bicycle']），零支持类→上界 ['vegetation']，截前 present 均值=1
[ok] 类频统计只读训练集（get_data/增强之前）与缓存校验 — frames=6 points=3696 support=[72, 18, 48, 240]… 缺键/无 get_data/篡改全部被拒
[ok] 每帧 10% 背景点选择确定性 — k=round(0.1×候选数) 且至少 1；平局按点号；空段 0；分段来源=offset（上游 point_collate_fn 累计点数）；pairs_only=false 分支候选=40 选 4
[ok] 禁用验证集动态挖例（结构断言） — select_background_points('probabilities', 'target', 'settings') 无数据集参数、函数体无 ('val_dataset', 'validation', 'evaluate', 'test_dataset')
[ok] 损失分量相加等于总（含 ignore_index 与 0.2 倍额外项） — 原始 CE=3.041141 加权 CE=3.119719 额外项=0.555315 总=监督CE+0.7(Lovász替身)+额外项
[ok] 固定类别对：植被↔摩托车、人造物↔挂车 — pairs=(('vegetation', 'motorcycle'), ('manmade', 'trailer')) 背景6类/前景10类 覆盖16类
[ok] epochs.csv 扩展字段 — 底座 110 列 + 扩展 37 列
[ok] 评测：固定混淆对两方向计数/占比 + 置信分位数 — 植被→摩托车 20（占该前景类 FP 0.80），已知分布 p50=0.6995
[ok] 三组定义与权重归属校验 — p0 复用自训（不训练）；treatment=['class_balance_bgfp', 'class_balance_freq']
自检通过：10 项（只做结构与数值契约检查，不代替真实训练/评测）
```

已验证的是：协议与方法段一致性、权重公式/归一/截断的手算一致、类频统计与缓存校验的拒绝路径、
每段 10% 选择的确定性与分段语义、禁用验证集挖例的结构断言、损失分量可相加且可回传梯度、
epochs.csv 字段与落盘读回、混淆对与置信分位数的数值正确性、三组与权重归属校验。
**不允许**用这些本地检查代替真实训练或冒充正式成绩。

## 未验证 / 需服务器核对

1. **类频统计来源与帧数**：协议登记的训练集帧数是文档值 28,130；本机无数据，未核对
   `len(cfg.data.train)` 实际值。`max_frames=0` 表示全部帧精确统计，读 28,130 帧标签的一次性耗时未测；
   上游 `NuScenesDataset.get_data` 是否存在、`segment` 键是否为 numpy 数组（而不是路径）未验证——
   键缺失或类型不认识会**直接报错**，不会静默改用 `__getitem__`（那会统计到增强后的体素点）。
2. **10% 背景点定义在真实数据上的可行性**：候选是“真值属于植被/人造物”的点，但训练 batch 是
   5 cm 体素化 + Mix3D 之后的点，10% 是相对**混合后段内点数**；Mix3D 后帧身份不可恢复，只能按
   `offset` 段近似“每帧”；真实帧里两类背景点的比例、每段是否总有候选、`bgfp_selected_ratio` 是否
   稳定在 0.1 附近，均未在真实数据上观察过。若某段没有候选点则该段选 0 个（记录 `empty_steps`）。
3. **AMP 下额外项数值**：分量统一在 fp32 上计算（`logits.float()`），但前向仍是 autocast fp16；
   0.2×被选点 CE 的实际量级、是否会出现极小值（候选点极少时 CE 方差大）、AMP 跳步下按尝试数平均的
   影响，均未在真实数据上验证。
4. **显存与耗时**：本组每步会**多算一遍 Lovász**（作者 criteria 内部的 CE+Lovász 仍随前向计算，
   但其 `loss` 不参与反传；本实现的分量是另算的），另加一次 softmax（N×16）、一次候选 argsort 和
   一两次小 CE。前者只多保 O(N) 的准则中间量、后者是小张量，但**全部未实测**；真实每步耗时预计略高于
   P0，50 轮总时长沿用方案 18.47 卡时估算（H100 未测），本组开销未核算。freq 组启动时的一次性类频
   统计耗时也未测。
5. **上游 criteria 的访问方式**：`model.criteria` 是 `nn.ModuleList` / 容器模块 / 单项、Lovász 准则的
   类名是否含 `lovasz`、`DefaultSegmentorV2.forward` 是否返回 `loss` 键，均由底座 README 标为未验证。
   本实现找不到唯一 Lovász 项时**直接报错**（不重写 Lovász）；`first_step.json` 会写下
   “作者内部 loss vs 本实现 原CE+Lovász”的差值供服务器核对。
6. **`offset` 键**：上游 `point_collate_fn` 是否返回累计点数 `offset`、Mix3D 后段数是否仍为 12，
   未验证；缺失时降级为“整批一段”并在 `bgfp_per_frame_source` 记录 `whole_batch`。
7. **加权 CE 的归一语义**：PyTorch `weight=` 的 `mean` 按权重点数和归一（不是点数），本机已手算核对；
   它对首轮 loss 量级的影响需服务器实测，与 P0 的 CE 量级不严格同标度。
8. **真实训练曲线、选模轮次、78.17/80.62 的可复现性**：本机无数据/GPU，全部未验证；本组三组的
   正式数字均未产生。
9. **p0 权重**：协议登记的 P0 权重是历史自训产物（`runs/continuous_r01/...`），其 `lab.treatment`
   可能缺失；`--method p0` 只记录实际值、不做本组校验，且该组**不重跑训练**。
10. **置信分位数**是 1000 桶直方图近似（误差 ≤ 1/1000），不是精确分位数。

## 需要决策的偏差（请确认后再实跑）

1. **bgfp 候选范围**：默认 `pairs_only=true`——只有植被、人造物两类背景点参与挑选（最贴合“类别对
   事先固定”）；若要求 6 个背景大类全部参与、类别对只用于报告，把协议里的 `pairs_only` 设为 `false`
   （此时非类别对背景大类按“10 个前景类最大概率”打分），不需要改代码。
2. **“每帧”的定义**：按 Mix3D 后的 `offset` 段计（与真实帧不完全等价）。若要严格原始帧，需要在
   collate 之前记录帧号并让它透传增强链，属于改数据管道，不在本组范围，需先定口径。
3. **10% 的取整与下限**：`k = max(1, round(0.1 × 候选数))`（round，且每段至少 1 点）。若要求严格
   `floor`、或按整个 batch 合计取整，需要确认后改 `model.selected_count` 与协议说明。
4. **额外项归一方式**：取 `0.2 × CE(被选点 mean)`，即被选点内平均；另一种写法是
   `0.2 × CE(被选点 sum) / 总点数`（量级会小一个数量级、几乎不起作用）。默认取前者，需确认。
5. **分量在 fp32 计算**：前向仍是 autocast fp16，但 CE/Lovász/额外项在 `logits.float()` 上算；
   比 P0 的“criteria 内部在 autocast 下算 Lovász”更稳，但与原版数值不完全等价。
6. **类频统计的帧范围**：默认 `max_frames=0`（全量精确）。若服务器上读全量标签过慢，可设
   `max_frames`（等距抽样、确定性、记录 `subset=true`），需确认是否接受估计值。
7. **p0 复用历史权重**：P0 的选模轮次与运行器不是本组重跑，跨组比较时需在记录里注明；如需完全同
   运行器的 P0，得先用底座 `_ptv3_base/train.py` 跑一次同协议 P0（另有 18.47 卡时开销）。
