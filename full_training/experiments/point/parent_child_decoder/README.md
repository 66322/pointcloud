# U 组｜用父子关系恢复同格细节（`parent_child_decoder`）

**只改解码的两次恢复（20→10 cm、10→5 cm），编码器参数、向下的最大池化、原通道数、原 skip
特征全部不动。** 依据 `docs/EXPERIMENT_PROPOSALS.md` §3.3；直接对照是 P0（项目单卡 50 轮复现，
普通验证最佳 78.17、十组 TTA 80.62，见 `reproduction/ptv3/README.md`）。训练/评测骨架与协议
**完全复用同组底座** `experiments/point/_ptv3_base/`（入口 import 它的 `paths`/`pipeline`/
`setup`/`checkpoint`/`record`，评测直接复用它的 `evaluate.py` 函数），本目录只加解码机制与
U 专项诊断。

## 1. 机制（§3.3 逐条 → 实现）

| §3.3 要求 | 本实现 |
|---|---|
| 两次池化保存实际父子索引、池化前子特征与坐标统计 | 不复制上游池化：直接读上游 `SerializedUnpooling` 自己持有的 `pooling_parent`（细层/池化前点，带 `feat`/`coord`/`offset`）与 `pooling_inverse`（子点→父格）。取不到时 `RuntimeError` 点名缺哪个字段，**不猜字段名** |
| 复用原 skip 特征、原最大池化与原通道数 | 上游 `proj`/`proj_skip`/池化全部原样；新增层只吃特征与几何，不改通道 |
| 同一父格内：子特征均值、坐标质心、子点数 | `child_groups` + `geometry_inputs` 一次性算出（`index_add_` 归约） |
| 子点输入四项 | `自身 − 组内均值特征`；`(坐标 − 组内质心) / 该层细网格`；`相对量程差 = ‖xyz‖ − 组内量程均值`；`log(支持数)` |
| 共享小网络投到当前输出通道，隐藏宽度 32，GELU | `ChildDetailHead.trunk = Linear(C+5, 32) → GELU`，`detail = Linear(32, out)`（两级各自一个 head，同一层内共享） |
| 以父语义与子特征预测逐通道 sigmoid 门控 | `gate = sigmoid(Linear([trunk 输出, 父语义], out))`；父语义 = **原上采样结果在该子点上的向量**（`proj(粗特征)[inverse] + proj_skip(子特征)`） |
| 输出 = 原上采样结果 + 门控后的细节残差 | `ParentChildUnpool.forward` 先跑上游原 `forward`，再 `result.feat = base + gate * detail` |
| 末层零初始化 | `detail.weight/bias` 全零；`gate.bias` 零 ⇒ 训练起点残差恰为 0（smoke 断言与原模型 `torch.equal`） |
| 只有一个子点时残差置零 | 支持数 ≤1 的行 `masked_fill(0)`（即使随机化新层后也恰为 0） |
| 父格标签不参与网络 | `ChildDetailHead.forward` 只接收特征/坐标/offset/inverse/父语义，没有任何标签入口 |
| Mix3D 的父格按原帧再分组 | 优先按 `unmix3d_offset` 和各层真实逆映射恢复帧号，同一父格按原帧分别统计。已混帧的子格不加细节残差 |

**插入位置**：`install_parent_child_decoder` 在模型里按注册顺序找到 4 级上游
`SerializedUnpooling`（解码顺序 80→40、40→20、20→10、10→5），只替换下标 2、3 两级
（细网格 0.10 m、0.05 m，由 `base_grid=0.05 × 2**(4-1-index)` 推出）。替换方式与项目既有做法一致：
`stage.add_module("lab_child_unpool", holder)` + `stage.forward = holder.forward`，`holder.base_forward`
保存上游原 forward。因此**权重里新增的只有 `*.lab_child_unpool.head.*`**，其余键名与上游一致。

若上游反池化带 `proj_image_feat`（DITR image 变体）安装时**显式拒绝**——本组只做纯点底座。

## 2. 与 P0 的差异

| 项 | P0 / 纯点底座 | 本组（U） |
|---|---|---|
| 编码器 | 原 PTv3 base | **完全相同（不改任何编码器参数）** |
| 向下池化 | 原 `SerializedPooling`（max）+ 原通道数 | **完全相同** |
| 解码 80→40、40→20 | 原 `SerializedUnpooling` | **完全相同** |
| 解码 20→10、10→5 | 原 `SerializedUnpooling` | 原上采样 **+ 门控细节残差**（两级各一个 head） |
| 损失 / 增强 / 优化 / 选模 / 评测 | 见 §2 协议 | **完全相同**；新增层落在“其余参数组”，LR 0.002 |
| 参数量 | base ≈ 46.1M | 多 **17,984**（推算，见 §3） |
| 额外记录 | 底座 `epochs.csv` 等 | 另加 `decoder_stats.jsonl`、`u_diagnostics.json` |

## 3. 参数量

`head_parameter_count(child, out, hidden=32) = (child+6)*32 + 33*out + (32+out+1)*out`。

按 §3.2 的通道 32/64/128/256/512 推算两级：`20→10`（child 128 → out 64）12,608；
`10→5`（child 64 → out 32）5,376；合计 **17,984**（约 base 的 0.04%）。实际通道以上游配置为准，
`train.py` 把 per-level 实际值写进 `summary.json.decoder_install` 与 `summary.json.parameters`，
`smoke.py` 已核对“解析式 = 实际 = install 报告”三者一致（合成 8 通道模型：2,080）。

## 4. 记录与诊断口径

**训练期（每轮一行 `decoder_stats.jsonl`）**：每层父格数、子点数（按批均值）、单子点父格比例、
残差范数均值、门控均值、参数量。`epochs.csv` 字段与底座完全一致（不额外加列，避免破坏表头核对）。

**评测期（`u_diagnostics.json`，只用真值，不进训练、不进网络）**：两级父格
`5 cm→10 cm`、`10 cm→20 cm`，在**原点号恢复后的原始点集**上统计（坐标用 2.5 cm 代表点近似）：

| 字段 | 含义 |
|---|---|
| `parents` / `parents_with_labels` | 父格数 / 其中有已标注点的父格数 |
| `single_class_parents` / `multi_class_parents` | 父格内已标注点只含 1 类 / ≥2 类（§3.3 的“单类、多类”） |
| `single_child_parents` / `single_child_parent_ratio` | 父格只含 1 个子格（子点）的比例（§3.3 的“单子点”） |
| `child_cells` / `labelled_child_cells_missing` | 子格数 / 无已标注点的子格数 |
| `strata.{all,single_class_parent,multi_class_parent,single_child_parent,multi_class_child_cell}` | 每个分层的支持数、mIoU/mAcc/OA、逐类 IoU/TP/FP/FN（`multi_class_child_cell` 就是 §3.3 说的“同一 5 cm 格多类冲突”） |
| `strata.*.focus_classes` | 自行车、摩托车、行人、交通锥的 TP/FP/FN/IoU/支持数/预测数 |
| `strata.*.focus_pair.vegetation->motorcycle` | 植被→摩托车误报数；给参照权重时另报 fixed/worsened |
| `strata.*.paired` | 需 `--reference-weight`：错转对（fixed）、对转错（worsened）、都对/都错、逐真值类计数、`reference_wrong`、`fixed_rate_of_reference_wrong` |
| `decoder_stats` | 评测前向过程中同一组门控/残差统计 |

支持数为 0 的分层写 `"scores": null` 并注明“不当 0 分”。**单子点分层是机制自检点**：该分层残差被
置零，理论上应与参照权重逐点一致（`fixed = worsened = 0`）；若不是，说明索引或掩码有问题。

## 5. 协议（与底座/§2 逐项一致，不得改）

| 项 | 值 |
|---|---|
| 模型/数据 | 官方 PTv3 base 配置（`paths.ptv3_config`）+ `paths.data_root` 的 nuScenes-lidarseg |
| 初始化 | 随机，不加载任何权重 |
| 周期 / batch / seed | 50 轮完整训练 / 单卡全局 12 / 28024989 |
| 优化器 | AdamW，wd 0.005，AMP 开 |
| 损失 | 配置自带 criteria：CE(1.0) + 多类 Lovász(1.0)，ignore_index=-1 |
| LR | OneCycleLR（50 轮总步数）：pct_start 0.04、div 10、final 100、cos；block 组峰 0.0002，其余 0.002；**新增父-子解码层不在 block 组 ⇒ 0.002** |
| 增强 | 官方 base 配置原样（含 Mix3D 0.8） |
| 验证 / 选模 | 每轮普通验证（官方 `data.val` 口径），按全场 mIoU 选最佳 → `model/model_best.pth` |
| 权重 | 只留 `model_best.pth`；训练期覆盖式 `model_resume.pth`，正常结束且记录落盘后删除 |
| 评测 | 6019 帧原始点、批量 1、单次恒等为默认；另提供十组 TTA（五尺度 × 原向/翻转） |

协议常量在底座 `paths.py`；`configs/decoder_50ep.json` 是同一协议的留档，`pathmod.verify_protocol`
逐项核对，改一处即拒绝训练。`configs/decoder_50ep.json.u_method` 是唯一新增块（机制参数与诊断口径），
`train.py`/`evaluate.py` 都从它取安装参数，保证两边结构一致。

## 6. 文件与命令

| 文件 | 职责 |
|---|---|
| `model.py` | `ChildDetailHead`（四项输入 + 共享投影 + 逐通道门控 + 零初始化残差）、`ParentChildUnpool`（替换后两级）、`install_parent_child_decoder`、统计与协议参数解析 |
| `train.py` | 底座训练骨架 + 模型替换；记录新增层参数量/实际 LR 组、每轮门控与残差统计 |
| `evaluate.py` | 底座评测（直接复用底座函数）+ §3.3 专项诊断与错转对/对转错 |
| `smoke.py` | 纯 CPU 结构自检（合成层级点云） |
| `configs/decoder_50ep.json` | 协议留档 + `u_method` |
| `run.sh` | train / resume / eval / smoke |

```bash
# 训练（50 轮完整；GPU 0/1 二选一，单卡即全局 12）
python experiments/point/parent_child_decoder/train.py --paths configs/paths.local.json \
  --config experiments/point/parent_child_decoder/configs/decoder_50ep.json \
  --gpu 0 --out runs/parent_child_decoder_r01

# 续训（同一 --out，必须沿用同一协议；只在意外中断后用）
python experiments/point/parent_child_decoder/train.py --paths configs/paths.local.json \
  --config experiments/point/parent_child_decoder/configs/decoder_50ep.json \
  --gpu 0 --out runs/parent_child_decoder_r01 --resume

# 单次恒等评测（读 model_best.pth；6019 帧原始点）+ 与底座参照权重的错转对/对转错
python experiments/point/parent_child_decoder/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/parent_child_decoder/configs/decoder_50ep.json \
  --weight runs/parent_child_decoder_r01/model/model_best.pth --tta 1 --gpu 0 \
  --out runs/parent_child_decoder_r01/eval \
  --reference-weight runs/ptv3_base_r01/model/model_best.pth

# 十组 TTA 分支（与单次比较）
python experiments/point/parent_child_decoder/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/parent_child_decoder/configs/decoder_50ep.json \
  --weight runs/parent_child_decoder_r01/model/model_best.pth --tta 10 --gpu 0 \
  --out runs/parent_child_decoder_r01/eval_tta10 \
  --compare-to runs/parent_child_decoder_r01/eval/summary.json

# 等价入口脚本（会先 cd 到仓库根目录）
bash experiments/point/parent_child_decoder/run.sh train  runs/parent_child_decoder_r01 0
bash experiments/point/parent_child_decoder/run.sh eval   runs/parent_child_decoder_r01 0 1 \
  runs/ptv3_base_r01/model/model_best.pth

# 本机纯 CPU 自检
python experiments/point/parent_child_decoder/smoke.py
```

产物：`epochs.csv`（每轮一行，底座字段）、`trajectory.jsonl`（每 20 步）、`decoder_stats.jsonl`
（每轮门控/残差/父格分布）、`scene_confusion.npz`、`summary.json`（含 `decoder_install`、
`parameters`、`u_method`、`decoder_stats_final`）、`first_step.json`、`config.py`、`train.log`、
`model/model_best.pth`；评测目录另有 `u_diagnostics.json`、`eval_config.py`、`summary.json`。

## 7. 本机已验证（Python 3.13.3 / torch 2.7.1+cpu / numpy 2.2.6，无 GPU/数据）

```text
$ python -m py_compile experiments/point/parent_child_decoder/{model,train,evaluate,smoke}.py
ok（4 个文件全部通过，无输出）

$ python experiments/point/parent_child_decoder/smoke.py
[ok] 安装只替换 20→10、10→5 两级 — unpools=4 替换=2 细网格={2: 0.1, 3: 0.05} 新参数=2080
[ok] 末层零初始化 ⇒ 替换后输出与原上采样路径逐位相同 — 残差恰为 0（torch.equal 通过）
[ok] 随机化新层后残差改变输出 — max|Δlogits|=0.05556
[ok] 单子点父格残差置零 + 多子点父格残差非 0 — 单点子点行 |r|=0.000000
[ok] 门控逐通道 sigmoid 范围 — gate∈[0.4607,0.5162]
[ok] 参数量与解析式一致 — 两级合计 2080 个（每层 child→out 各一处，hidden=32）
[ok] 缺父子字段时明确报错 — 错误信息点名 pooling_parent / pooling_inverse，不做字段猜测
[ok] Mix3D 后按原帧再分组 — 父格编号相同但分属两帧时不互当父子（组内均值恰为 0，几何量保持帧内小量）
[ok] 每层记录可用 — unpool_2_child_grid_0.1m 父格/批=43.0 单子点=0.88 门控=0.516; unpool_3_child_grid_0.05m 父格/批=48.0 单子点=1.00 门控=0.506
[ok] 协议 JSON 驱动安装参数 + 拒绝图像变体 — base_grid=0.05 hidden=32 levels=(2, 3)
[ok] 反向梯度可用 — 零初始化下 detail 末层梯度非 0（trunk/门控等它起来后才动）；随机化后 gate=0.0526 trunk=0.3347
[ok] §3.3 评测诊断在合成数据上自洽 — 两级父格；分层 5 个；错转对/对转错守恒；JSON 可写
自检通过：12 项（纯 CPU、合成层级点云；不代替真实训练/评测）
```

另已核对：`train.py`/`evaluate.py` 在**未加载上游 pointcept**的情况下可 import；协议 JSON 使
`pathmod.verify_protocol` 通过，篡改 seed 即被拒绝；`u_settings` 解析为
`{base_grid: 0.05, hidden: 32, levels: (2, 3)}`。

**零初始化的梯度行为（smoke 已实测）**：`detail` 末层为零时，第 1 步只有 `detail` 自己有非零梯度，
`trunk` 与门控的梯度为 0（`residual = gate · detail` 对二者的偏导含 `detail`）。这是零初始化输出层
的通性；第 1 步后 `detail` 非零，`trunk`/门控即开始学习（smoke 用随机化后的权重复验了
`gate`/`trunk` 梯度非零）。若希望第 1 步就让它们拿到梯度，可把 `detail` 改成 1e-3 量级而非严格 0，
但会失去“训练起点与 P0 逐位相同”的性质，故本实现保留严格零初始化。

## 8. 未验证 / 需服务器核对

1. **上游池化/反池化字段名**：本机没有 DITR 检出，`SerializedPooling` 是否确实在结果点上保留
   `pooling_parent`/`pooling_inverse`、`SerializedUnpooling` 是否确实以 `proj`+`proj_skip`+
   `feat[inverse]` 上采样，均未在真实源码上核对。缺字段/形状不符会在首帧显式报错，不会静默降级。
   若上游用 `traceable` 之类的开关控制是否保留父子索引，需在构建模型时打开（本实现不擅自改上游 flag，
   只报错并说明缺什么）。
2. **两级顺序与网格大小**：解码 4 级的注册顺序（80→40…10→5）与通道（512/256/128/64/32）未在本机核对；
   下标的细网格由 `base_grid × 2**(级别差)` 推得。`summary.json.decoder_install` 会写出实际
   `child_channels/out_channels/child_grid`，首轮前需确认下标 2、3 确实是 20→10、10→5。
3. **Mix3D 分组**　已用小样本核对原帧恢复。仍需在真实批次记录已经混帧的子格占比，不能由分组正确推断主干内部从未混帧。
4. **显存与耗时**：新增两级小网络（每子点 `C+5` 维 → 32 → out）的显存/每轮增量未测；底座预算
   18.47 卡时/50 轮、6.88 卡时终评只是预估，U 未另行测算。
5. **诊断分层的坐标口径**：父格/子格用 2.5 cm 代表点坐标取整，不是严格原始坐标（底座同样限制）；
   “单子点”按 5/10 cm 子格数计，不是原始点数。这些口径会影响分层支持数，需在服务器上确认量级合理。
6. **错转对/对转错**依赖 `--reference-weight`（底座 `model_best.pth`）。底座若尚未实跑，该栏为空，
   只能报本组分层。
7. **真实训练曲线、78.17/80.62 的可复现性、U − P0 的增减**：本机无数据/GPU，全部未验证。
8. **AMP 行为**：head 内部强制 float32（几何量为 cm 级小量，bf16 尾数不够），实际在 H100 + AMP 下的
   数值与速度未核对。
9. **参数量 17,984 是推算值**，实际以 `summary.json.parameters`/`decoder_install` 为准。

## 9. 需要决策的偏差（请确认后再实跑）

1. **“相对量程差”定义**：实现为 `子点量程 − 组内量程均值`（米）。§3.3 只写了“相对量程差”，若希望
   改成“(子点量程 − 父格质心量程) / 网格大小”或按“0.30 m + 2% 中心量程”归一（§3.4 的邻域口径），
   需确认后改 `geometry_inputs` 的第 3 项。
2. **“父语义”取值**：用**原上采样结果**（`proj(粗特征)[inverse] + proj_skip(子特征)`）在该子点上的
   向量，而不是纯粗层特征。好处是零初始化即恒等、且不必猜上游 `proj`/`proj_skip` 的调用契约；若要
   严格“父 = 只含粗层语义”，需重写 forward 并固定上游 `proj`/`proj_skip` 的 tensor/Point 契约。
3. **门控输入**：用 `trunk 输出（子特征编码）+ 父语义`，而不是“四项原始输入 + 父语义”。若要严格按
   字面拼接，可改 `ChildDetailHead.forward` 两行。
4. **门控初始化**：只把 `detail` 末层零初始化，`gate.bias` 置零（门初值 = sigmoid(0) = 0.5，权重默认）；
   若希望门权重也零初始化，初值仍是 0.5，无行为差别，但会让门与 detail 同时“从 0.5 起步”。
5. **诊断“单子点”按子格数**（5 cm/10 cm）而非原始点数；如需按原始点数（2.5 cm 预采样点）另计，
   需在 `u_masks` 里换计数口径。
6. **底座参照权重**：错转对/对转错要求先有同协议、未装本解码的底座权重路径；是否需要我先只跑底座
   再跑 U，请明确次序（两组独立启动，无程序依赖）。
