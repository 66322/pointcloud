# §3.4 第一行｜原始点回填头（`raw_point_head`）

**问题（`docs/EXPERIMENT_PROPOSALS.md` §3.4 第一行）：初始体素丢点，还是后续解码丢信息？**
在原版纯点 PTv3 之外，比较**两个同容量的逐点头**：都把代表点（5 cm 网格）的解码特征回填到原始点，
再对每个原始点做 16 类残差修正；两组的唯一差别是附加通道——一组**置零**，另一组接
**原点相对体素质心的偏移和强度差**。两头同样使用原点标签，把「格内几何信息」与「额外监督」
分开。判别证据：相同 5 cm 格内多类冲突点、边界召回、原始点回填后的错转对/对转错。

三组（本仓库只训练后两组）：

| 组 | 训练 | 内容 |
|---|---|---|
| `p0` | 否（复用已有自训；或同协议 `_ptv3_base` 入口） | 原版纯点 PTv3，代表点直接出 16 类 |
| `zero` | 是（`--method zero`） | 回填头，附加 4 通道**显式置零** = 只有额外监督，没有格内几何 |
| `geom` | 是（`--method geom`） | 回填头，附加 4 通道 = 原点相对所属 5 cm 代表点的偏移（除以 5 cm，3 维）+ 强度差（处理后，1 维） |

## 1. 机制（§3.4 第一行 + §3.6 第 3 条的通道口径）

```
代表点（5 cm） ──seg_head 前的 64 维解码特征──┐
                                               ├─ 68→32→16（GELU，末层零初始化）→ 逐原始点 16 类残差
原始点 4 项附加通道（zero 全 0 / geom 偏移+强度差）─┘
原始点分数 = 所属代表点的原分类分数（按 inverse 回填） + 残差
```

- **代表点特征**：`seg_head` 的输入，即 PTv3 base 最后一级解码的 64 维逐点特征（`train.py` 会核对
  `seg_head.in_features == 64`，不是就拒绝，不悄悄换宽度）。
- **回填**：原始点 j 的基础分数 = 它所属代表点 r 的原分类分数；r 由上游「原始点 → 代表点」索引给出
  （`inverse`/`origin_index`，见第 3 节）。评测里口径同底座：`fragment index` 累加 → `inverse` 回原始点。
- **附加 4 通道**　`offset = (原点坐标 − 所属组的原点质心) / 0.05`（3 维），
  `strength_diff = 处理后原点强度 − 组内平均强度`（1 维）。`zero` 组同形状 4 通道全部置零。
  **这是两组唯一的差别**，残差头结构、参数量、初始化完全相同。
- **零初始化**：末层投影权重/偏置为 0，训练开始时残差恒为 0，所以「装头」= 原版 + 额外监督，
  不会改变起始网络输出（smoke 用 `torch.equal(origin_logits, origin_base_logits)` 验证）。
- **标签用法**：原点 CE 用**原点**标签；代表点 Lovász 用**代表点**标签。两组的监督来源完全相同。

## 2. 与 P0 的关系与结论边界

- 直接对照是 P0（项目单卡 50 轮复现：普通验证最佳 78.17、十组 TTA 80.62），或同协议 `_ptv3_base`
  入口跑出的原版。三组同协议、同种子（28024989）、同增强/调度，只有输出头与损失不同。
- 本组**不改**编码器、解码器、代表点采样、增强；只在代表点分数之后加逐原始点残差与格内加权 CE。
- `zero` vs P0 = 纯「额外监督」（原点上多一层 16 类修正 + 格内均衡 CE）；
  `geom` vs `zero` = 同一份额外监督下换掉格内几何通道。因此
  `geom − zero` 才是「格内几何信息」的证据，`zero − p0` 是「额外监督」的证据。
- 只有冲突格变好、全场不变，也可按 §3.4 定为局部问题；这不是失败结论。
- 纯点实验没有相机视锥，**锥外/锥内指标不适用**（`summary.json` 里显式写 `cone_outside.applicable=false`）。

## 3. 损失与「每格权重」口径（写清不歧义）

设原始点 `i` 属于 5 cm 格 `c(i)`，该格内**已标注**点（标签 0..15）数为 `n_c`，`ignore=-1` 不参与。

```
w_i = 1 / n_c(i)            （未标注点 w_i = 0）
L_CE = Σ_i w_i · CE_i / Σ_i w_i  =  已标注格上的「格内平均 CE → 格间等权平均」
L_Lovasz = 上游 LovaszLoss(代表点 logits, 代表点标签)      # 沿代表点，不到原始点
L = 1.0 · L_CE + 1.0 · L_Lovasz
```

- **每格总权重恰为 1**（`Σ_{i∈c} w_i = 1`，忽略点不占权重），总权重 = 已标注格数；
  格号直接采用上游采样逆映射。拼批前按前面各帧的代表点数平移索引。
- 与 P0 的 `CE + Lovász` 不是同一目标：P0 的 CE 是在代表点上逐点平均，本组是原点上格内均衡；
  所以 `epochs.csv` 的 `train_loss_total` 是本组目标，`train_loss_main` 仍记**代表点未加权 CE**
  （与 P0 的 CE 可对照），`train_loss_aux = total − main` 只作差分。
- 两项损失的**原值与加权值**每轮都记：`origin_ce_raw_mean` / `origin_ce_weighted_mean`（原点上）、
  `lovasz_raw_mean` / `lovasz_weighted_mean`（代表点上）。Lovász 权重为 1，故加权值 = 原值 ×1.0，
  仍然分列记录，避免以后改权重时口径混淆。

## 4. 回填的数据契约（`model.resolve_origin`，缺字段点名报错）

| 字段 | 含义 | 缺失时 |
|---|---|---|
| `origin_segment` | 训练时使用原始点标签 | 终评真值不传给网络 |
| `inverse` 或 `origin_index` | 原始点 → 代表点行（长度 = 原始点数） | `RuntimeError` 点名并给出候选键与行数 |
| `origin_coord` | 原始点坐标（N×3），用于格内偏移与 5 cm 格统计 | `RuntimeError`：代表点坐标会把偏移压成 0，不替代 |
| `origin_strength` | 处理后原始点强度（N），用于强度差 | `RuntimeError` 点名 |
| `coord` / `feat` | 上游采样后的网络输入 | 额外通道从采样前坐标和强度计算 |
| `segment` | 代表点标签（Lovász 用） | `RuntimeError` |

终评按每个分片的 `index` 与整帧 `inverse` 复合定位原始点，仅对当前分片覆盖的点累加。所有分片合计必须覆盖整帧。

## 5. 参数量

残差头 `68→32→16`：`(64+4)×32 + 32 + 32×16 + 16 = 2,736` 参数（两组相同；`model.head_parameters`
与 smoke 交叉核对）。总参数量、新层占比、实际 LR 组写在 `summary.json.parameters`。

## 6. 记录与评测

**每轮**（`epochs.csv` 字段与底座完全相同 + `backfill_stats.jsonl` 每轮一行）：

- 底座字段：epoch、训练步/更新/AMP 跳过、总损失/代表点 CE/差分、各参数组 LR 首末极值、验证
  loss/mIoU/mAcc/OA、逐类 IoU/TP/FP/FN/支持数、最佳轮、耗时与峰值显存、场景矩阵信息。
- 另记：每批**原始点/代表点比例**（`origin_rep_ratio`）、**5 cm 格内单类/多类比例**
  （`single_class_cell_ratio`/`multi_class_cell_ratio`）、**回填后各类支持**
  （`per_class_origin_support`，16 类）、**残差范数**（`head.residual_norm_mean`、
  `head.residual_abs_max`）、附加通道绝对值均值、四项损失原值/加权值。`trajectory.jsonl` 每 20 步
  也带当步 `loss_parts`/`backfill_stats`。
- **选模**：每轮普通验证（官方 `data.val` 5 cm 代表点口径）按全场 mIoU 选最佳 → `model/model_best.pth`。
  用启用回填头后相同代表点的分数选模，原始点全场结果另列（见「需要决策的偏差 1」）。

**终评**（`evaluate.py`，读 `model_best.pth`，6019 帧原始点，批量 1）：

- **原点头**：代表点分数按 `inverse` 回填原始点后的全场 mIoU/mAcc/OA/逐类/TP-FP-FN —— 与底座 P0
  同口径，`--tta 1|10` 照常累加；
- **回填头**　在相同增强、相同分片上分别累加原点头和回填头，再按相同原始点集计算差值
  （`backfill_diagnostics.json` 的 `paired_heads` 和 `delta_same_tta`）。
- **同格多类冲突点准确率**：按原始点坐标取 5 cm 格，用真值判单类/多类格，两头分别报准确率与逐类；
- **边界召回**：底座同口径 1 m 语义边界分层（`boundary` 层 mAcc = 逐类召回平均），另报距离分层；
- **净纠错**：回填头相对原点头的 `fixed`（错转对）/`worsened`（对转错）/`net_fixed`/`both_right`/
  `both_wrong`，并给逐真类的错转对与对转错；
- **锥外**：不适用（纯点）。

## 7. 协议（与底座/§2 逐项一致，不得改）

| 项 | 值 |
|---|---|
| 模型/数据 | 官方 PTv3 base 配置（`paths.ptv3_config`）+ `paths.data_root` |
| 初始化 | 随机，不加载任何权重 |
| 周期 / batch / seed | 50 轮 / 单卡全局 12 / 28024989 |
| 优化 | AdamW wd 0.005，AMP；OneCycleLR（50 轮总步数，pct_start 0.04、div 10、final 100、cos） |
| LR | block 组 0.0002，其余 0.002；**新增回填头落在「其余」组 → 0.002**（`train.py` 逐张量核对，落进 block 组直接报错） |
| 增强 | 官方 base 配置原样（z 旋转 ±π p=0.5、缩放 0.9–1.1、翻转 p=0.5、抖动 σ=0.005/clip=0.02、Mix3D 0.8） |
| 损失 | 原点 CE（格内 1/n，每格总权重 1，权重 1）+ 代表点 Lovász（权重 1） |
| 代表点 Lovász | 沿用上游 `model.criteria` 里的 `LovaszLoss`（不在本包重写） |
| 验证 | 每轮普通验证（5 cm 代表点），按 mIoU 选最佳 |
| 权重 | 长期只留 `model_best.pth`；训练期覆盖式 `model_resume.pth`，正常结束且记录落盘后删除 |
| 观察点 | 第 2/6/10/20/50 轮只作过程观察，**默认禁止提前结束** |

`paths.verify_protocol` 逐项核对 `configs/raw_head_50ep.json` 与底座常量，改协议必须两边同时改。

## 8. 文件与命令

| 文件 | 职责 |
|---|---|
| `model.py` | 格内 1/n 权重、加权 CE、附加通道、回填映射与校验、`68→32→16` 残差头、install/统计 |
| `train.py` | 底座训练骨架 + `--method zero\|geom` + 回填头安装 + 每轮额外记录 |
| `evaluate.py` | 底座评测口径 + 回填头 / 冲突格 / 边界召回 / 净纠错 / 锥外不适用 |
| `smoke.py` | 纯 CPU 结构与口径自检（14 项，不需要数据/GPU/pointcept） |
| `configs/raw_head_50ep.json` | 协议、三组定义、`raw_head` 机制与出处 |
| `run.sh` | train / resume / eval / smoke 四个入口 |

```bash
# 训练（50 轮完整；两组各一条命令，GPU 0/1 二选一，单卡即全局 12）
python experiments/point/raw_point_head/train.py --paths configs/paths.local.json \
  --config experiments/point/raw_point_head/configs/raw_head_50ep.json \
  --method zero --gpu 0 --out runs/raw_point_head_zero_r01
python experiments/point/raw_point_head/train.py --paths configs/paths.local.json \
  --config experiments/point/raw_point_head/configs/raw_head_50ep.json \
  --method geom --gpu 1 --out runs/raw_point_head_geom_r01

# 续训（同一 --out、同一 --method；只在意外中断后用）
python experiments/point/raw_point_head/train.py ... --method geom --gpu 1 \
  --out runs/raw_point_head_geom_r01 --resume

# 单次恒等终评（6019 帧原始点；原点头 + 回填头 + 冲突格 + 净纠错）
python experiments/point/raw_point_head/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/raw_point_head/configs/raw_head_50ep.json \
  --weight runs/raw_point_head_geom_r01/model/model_best.pth --tta 1 --gpu 1 \
  --out runs/raw_point_head_geom_r01/eval

# 十组 TTA 分支（与单次比较；geom 组回填头指标在恒等几何组上单列）
python experiments/point/raw_point_head/evaluate.py ... --tta 10 --out <out>/eval_tta10 \
  --compare-to <out>/eval/summary.json

# 等价入口脚本
bash experiments/point/raw_point_head/run.sh train runs/raw_point_head_zero_r01 zero 0
bash experiments/point/raw_point_head/run.sh eval  runs/raw_point_head_zero_r01 0 1
bash experiments/point/raw_point_head/run.sh smoke
```

## 9. 产物

`epochs.csv`、`trajectory.jsonl`、`backfill_stats.jsonl`、`scene_confusion.npz`、`summary.json`、
`status.json`、`config.py`、`first_step.json`、`train.log`、`model/model_best.pth`
（`model_resume.pth` 正常结束后删除）；评测写 `eval/summary.json` + `eval/backfill_diagnostics.json`
+ `eval/status.json` + `eval/eval_config.py`。

## 10. 本机已验证（Python 3.13.3 / torch 2.7.1+cpu / numpy 2.2.6，无 GPU、无数据、无 pointcept）

```text
$ python -m py_compile experiments/point/raw_point_head/{model,train,evaluate,smoke}.py
ok（4 个文件全部通过，无输出）

$ python experiments/point/raw_point_head/smoke.py
自检通过：14 项（只做结构与口径检查，不代替真实训练/评测）
```

自检覆盖：协议与底座常量一致、`raw_head.methods` 只含 zero/geom；**格内 1/n 权重每格和为 1**
（忽略点 0、跨帧不串格）；加权 CE 与独立 numpy 手算一致，且每格点数不同时加权≠原值；
附加通道的形状、零通道和残差零初始化。旧检查不证明真实分片的分组口径正确。
回填分数=代表点分数按索引取值；**两组参数量相同**（公式 2,736，smoke 用 8 通道小替身交叉核对）；
**置零组只增监督**（残差头取非零权重后改动原点坐标：`zero` 输出不变、`geom` 输出改变）；
回填索引校验（缺字段点名/越界/负值/行数不符）；install 契约（重复安装、无 seg_head、训练态缺原点
字段报错、评测态降级、`model.criteria` 还原）；损失 = 原点加权 CE + 代表点 Lovász 且四项原值/加权值
都记；逐轮统计（原始/代表点比例、单类/多类格比例、各类支持、残差范数）；评测侧复合回填索引、
5 cm 冲突格分层、错转对/对转错与逐真类统计、原点字段优先级与缺字段报错。

## 11. 未验证 / 需服务器核对

- 训练/普通验证在 GridSample 前保留坐标、强度和标签，并使用采样器自己的逆映射。训练使用每个 5 cm 格的均值。普通验证按本轮采样代表点对应的修正结果选模。
- 终评在 2.5 cm 预采样之前保存原始 XYZI，按真实增强同步变换。每个分片按其覆盖的原始点及对应代表点分组，组均值未必等于训练时完整 5 cm 格均值。应区分此差异与几何特征的实际收益。
- 代表点 Lovász 仍来自上游。训练态使用回填头自己的损失，真实上游损失、标签与批次仍需核对。
- **代表点特征**　`seg_head` 入口按 64 维设计。启动时核对
   `seg_head.in_features`，不一致即拒绝。
- **显存与耗时**：两支训练各按方案预算约 18.47 卡时 + 回填头开销，评测约 6.88 卡时未复核；
   回填头每步多一次按 `inverse` 的 gather 与 2,736 参数的 MLP（原始点 ≈ 代表点的 2–3 倍），
   峰值显存与每轮用时以 `epochs.csv`/`summary.json` 实测为准。
- **每轮验证口径**：用代表点普通验证选模（与 P0 相同），对采样到的点使用回填后分数；见偏差 1。
- **十组 TTA**　两个头均使用所有变换和所有分片。需在真实样本核对覆盖与投票。
- **任何数值结论**（mIoU、净纠错数、冲突格准确率）都需服务器实跑，本机未验证。

## 12. 需要决策的偏差（请确认后再实跑）

1. **选模口径**：本实现按 §2.2 用「5 cm 代表点普通验证」选最佳（与 P0 相同，用回填后的代表点分数）。
   若希望按**回填头的原始点验证**选模，需要每轮跑 test_mode 原始点验证（成本大幅上升），请确认口径。
2. 采样逆映射已接到数据变换，真实数据上的额外 CPU 开销和内存占用未测。
3. **每格权重的分母**：本实现为「格内 1/n → 格间等权平均」，总权重 = 已标注格数（每格总权重 1）。
   若希望「每格总权重 1，但整体再除以总点数」（梯度尺度不同），需改一行归一化，请确认。
4. **`zero` 组的“同容量”方式**：`zero` 也保留 4 个恒零通道（68→32→16），从而两组参数量完全相同；
   若希望 `zero` 用 64→32→16（参数更少），就不再是「同容量逐点头」，与 §3.4 的对照关系不符。
