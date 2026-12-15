# PTv3 + EMA 0.999（`ema_training`）

`docs/EXPERIMENT_PROPOSALS.md` §3.6 **第二个训练问题**的实现入口：在**原 PTv3** 上单独研究
[MixPT 附录 B.1](https://arxiv.org/html/2610.31455v1) 的 EMA 0.999。不改网络结构、不改数据读取、
不改损失、不改优化与调度——只在同一次训练里多维护一份影子参数，并用**同一批验证样本**分别评
原参数与均值参数，回答"0.999 EMA 在 PTv3 上有多少收益、收益在哪些类/距离段上"。

底座是同组共享的 `experiments/point/_ptv3_base/`（协议常量、数据管道、优化器/OneCycleLR、AMP 跳步、
每轮普通验证、记录、终评口径全部复用，只 import 不复制协议常量）。本目录不碰其它目录、不做框架化。

## 两组（同 §2 纯点协议）

| 组 | 内容 | 是否训练 | 数字来源 |
|---|---|---|---|
| `base` | 原 PTv3（复用已有自训 P0） | **不训练** | `reproduction/ptv3/README.md`：训练期普通验证 78.17、十组 TTA 80.62（80.32 作者精确评测） |
| `ema` | 原 PTv3 + EMA 0.999（一次训练，同时维护原始参数与影子参数） | 训练一次 50 轮 | 本次训练的 `epochs.csv` / `summary.json` / 两套权重终评 |

`base` 组不重训的理由是 §3.6 原文：**历史上 P0 缺逐步参数，无法事后恢复 EMA 曲线**；同协议下
P0 就是原版对照，本实验只补 EMA 这一侧。两组共用同一协议（单卡 12、50 轮、seed 28024989、随机初始化、
原增强/Mix3D 0.8、CE+Lovász 各 1、OneCycleLR、每轮普通验证选模），**唯一差异**是 EMA 组的训练过程
多维护一份影子参数并多做一次验证前向。

## EMA 规则（逐条，对应 §3.6 原文）

| 项 | 本实现 |
|---|---|
| 影子初始化 | **从初始参数复制**（`ema.py` 的 `INIT_SOURCE="copy_of_initial_parameters"`）；因此首步是 `0.999×初始 + 0.001×首步后参数`（不是"首步原地初始化"） |
| 更新触发 | **只有 AMP 判定为真实成功更新**（`scaler` 未降 scale）后才更新；跳步不动影子。本轮 `ema_updates` 增量必须等于本轮真实更新数，不等直接报错终止 |
| 更新公式 | `shadow = 0.999 × shadow + 0.001 × 当前参数`（逐元素，`ParameterEMA.update`） |
| 更新范围 | 只含 `requires_grad=true` 的**可训练参数**；每轮 `check_model` 校验参数集合/形状未变，变了直接报错 |
| BN 统计 | **不进入影子**；用 EMA 参数验证时沿用当前模型（原参数）的 buffer（§3.6"BN 统计沿用当前模型"） |
| 每轮验证 | **同一批验证样本**（同一个 `val_dataset` 对象、同一个 `scenes`）分别评**原参数**与 **EMA 参数**，顺序固定：先原参数后影子；两次的 `frames`/`labelled_points` 不一致直接报错（不假装同批） |
| 主结果 | **预先指定为 EMA 参数**（训练前固定在配置 `ema.primary_result=ema`，训练入口会核对） |
| 另一条曲线 | 原参数曲线全量保留（`val_miou_raw` 等列），末轮两份分数写进 `summary.json.final_epoch_validation` |
| 两套最佳 | 各自按自身验证 mIoU 选最佳：`model/model_best.pth`（EMA，主结果）与 `model/model_best_raw.pth`（原参数，对照），两份都长期保留 |
| 额外成本 | 一份参数（常驻影子）+ 每轮一次额外验证前向；**不需要第二次反向**；EMA 验证期间另有一份原参数临时克隆（换入/还原用） |

### 主结果与"选择性报告"禁区

主结果在训练前就定为 **EMA 参数**，`raw` 只作对照曲线，**不采用** MixPT 附录 B.1 那种"作者报告与
自身 EMA 版取较高"的取高做法（那是选择性报告）。因此：

- `epochs.csv` 里 `val_miou_main`（主结果 = EMA）与 `val_miou_ema` 是同一数值的显式别名；
  `val_miou_raw` 是原参数曲线，独立记录，不参与主结果选择；
- 逐类 IoU/TP/FP/FN 与场景混淆矩阵记的是**主结果（EMA）**；raw 的逐类指标在正式终评
  （`evaluate.py --weight raw`）里给全套；
- 两套终评结论若冲突（如 EMA 的十组 TTA 反而更低），两条都报，不择优。

## 协议（与底座逐项相同，`verify_protocol` 核对）

模型/数据 = 官方 PTv3 base 配置（`paths.ptv3_config`）+ `paths["data_root"]`；随机初始化；50 轮完整
训练（第 2/6/10/20/50 轮只是观察点，**禁止提前结束**）；单卡全局 12 / seed 28024989；AdamW wd 0.005、
CE + Lovász 各 1（配置自带 `criteria`）、OneCycleLR（pct_start 0.04 / div 10 / final 100、
block 0.0002、其余 0.002）、AMP 开；官方增强原样（z 旋转 ±π p=0.5、缩放 0.9–1.1、翻转 p=0.5、
抖动 σ=0.005/clip=0.02、Mix3D 0.8）；5 cm 训练网格；每轮官方 `data.val` 普通验证选模。

`configs/ema_50ep.json` 同时记录两组、EMA 段、每轮两份验证、新增 `epochs.csv` 列与来源；
`paths.verify_protocol` 会拒绝与底座常量不一致的协议（改协议必须两边同时改）。

## 目录与代码分工

| 文件 | 职责 |
|---|---|
| `ema.py` | `ParameterEMA`：参数复制、按成功更新更新、差异统计、换入/还原、状态存取；实验常量（treatment / 两套权重文件名 / 主结果）集中一份，不含网络改动 |
| `train.py` | 底座 `train.py` 骨架 + EMA 集成：建模型后复制影子、成功更新后更新影子、每轮两份验证、两套选模与两套权重、断点含 EMA 状态、`epochs.csv` 增列、`summary.json` 记两份曲线 |
| `evaluate.py` | 终评入口 `--weight main|raw`（→ `model_best.pth` / `model_best_raw.pth`），逐帧几何/概率/分层/场景矩阵口径**按文件加载底座 `evaluate.py` 复用**，`--tta 1|10` 都支持 |
| `smoke.py` | 纯 CPU 结构自检（12 项，见下） |
| `configs/ema_50ep.json` | schema / 两组 / baseline(P0) / protocol / ema 段 / 记录列 / 来源 |
| `run.sh` | train / resume / eval(main\|raw\|both) / base-eval / smoke |

## 命令（服务器，仓库根目录）

```bash
# 训练（ema 组；50 轮完整训练，禁止提前结束）
python experiments/point/ema_training/train.py --paths configs/paths.local.json \
  --config experiments/point/ema_training/configs/ema_50ep.json --gpu 0 \
  --out runs/ptv3_ema_999_r01

# 续训（同一 --out；EMA 影子与两套最佳一起恢复）
python experiments/point/ema_training/train.py --paths configs/paths.local.json \
  --config experiments/point/ema_training/configs/ema_50ep.json --gpu 0 \
  --out runs/ptv3_ema_999_r01 --resume

# 正式终评：主结果（EMA）单次恒等 / 十组 TTA
python experiments/point/ema_training/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/ema_training/configs/ema_50ep.json \
  --run runs/ptv3_ema_999_r01 --weight main --tta 1 --gpu 0
python experiments/point/ema_training/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/ema_training/configs/ema_50ep.json \
  --run runs/ptv3_ema_999_r01 --weight main --tta 10 --gpu 0 \
  --compare-to runs/ptv3_ema_999_r01/eval_main/summary.json

# 对照（原参数）同样两条：--weight raw（默认输出 eval_raw / eval_raw_tta10）

# 等价入口脚本
bash experiments/point/ema_training/run.sh train runs/ptv3_ema_999_r01 0
bash experiments/point/ema_training/run.sh eval  runs/ptv3_ema_999_r01 both 0 1
bash experiments/point/ema_training/run.sh eval  runs/ptv3_ema_999_r01 both 0 10
# base 组（P0）重评（走底座评测入口，见"需要决策的偏差"第 6 条）
bash experiments/point/ema_training/run.sh base-eval <p0_weight> 0 10

# 本机 CPU 结构自检（不代替真实训练/评测）
bash experiments/point/ema_training/run.sh smoke
```

## 产物

| 文件 | 内容 |
|---|---|
| `epochs.csv` | **每轮一行，130 列**：底座原列（`val_miou`/逐类/`best_*` 等填主结果=EMA）+ 本组 20 个新列 |
| `trajectory.jsonl` | 每 20 步：epoch/step/lr/loss/耗时/attempts/**updates/ema_updates** |
| `scene_confusion.npz` | 每轮覆盖写**主结果（EMA）**的验证集场景混淆矩阵（raw 的场景矩阵不重复存） |
| `summary.json` | 两套最佳（轮次/验证/权重路径）、`ema`（衰减/初始化/更新规则/更新数/末轮差异）、末轮两份分数、协议、命令 |
| `first_step.json` | 首步检查：loss 有限、参数确实被更新、**首步 EMA 递推逐位核对**（`ema_rule_verified`） |
| `train.log` / `status.json` / `config.py` | 训练日志、状态、实际生效配置 |
| `model/model_best.pth` | **主结果**：EMA 影子参数的最佳验证权重（含当轮 buffer、角色标记、EMA 元信息） |
| `model/model_best_raw.pth` | 对照：原参数的最佳验证权重 |
| `model/model_resume.pth` | 训练期覆盖式断点（含 EMA 状态与两套最佳），正常结束后删除 |
| `eval_{main,raw}[_tta10]/summary.json` | 两套权重各自的总/逐类/分层/场景/耗时/峰值显存/`test_aug_count` |

`epochs.csv` 新增列语义：

| 列 | 含义 |
|---|---|
| `val_loss_main` / `val_miou_main` / `val_macc_main` / `val_oa_main` | **主结果（EMA 参数）**的验证指标 |
| `val_miou_ema` | = `val_miou_main` 的显式别名（主结果就是 EMA，避免误读） |
| `val_loss_raw` / `val_miou_raw` / `val_macc_raw` / `val_oa_raw` | **原参数**的同轮验证指标（对照曲线） |
| `val_seconds_main` / `val_seconds_raw` | 两份验证各自的耗时；底座列 `val_seconds` 是两者之和 |
| `val_peak_gpu_mb_raw` | 原参数那次验证的显存峰值；底座列 `val_peak_gpu_mb` 取两次较大值 |
| `ema_updates` / `ema_decay` | 影子累计更新次数 / 衰减 |
| `ema_diff_max` / `ema_diff_mean` | 本轮末影子与原参数的**最大/平均**逐元素绝对差 |
| `best_epoch_main` / `best_val_miou_main` / `best_epoch_raw` / `best_val_miou_raw` | 两套各自的当前最佳轮与最佳分数（底座列 `best_epoch`/`best_val_miou` = 主结果） |

**为什么保留两份权重**：§3.6 要求"若需要两套最佳权重的正式终评，临时保留到评测完成"。主结果
`model_best.pth`（EMA）与对照 `model_best_raw.pth`（原参数）来自**同一次训练**，只有在同一评测口径下
分别出数，才能把"EMA 的收益"与"训练随机性/选模差异"分开。因此两份都长期保留到两套终评都完成；
评测完成后 raw 是否删除见"需要决策的偏差"第 5 条（默认保留）。

## 本机已验证（Python 3.13.3 / torch 2.7.1+cpu / numpy 2.2.6，无 GPU/数据）

```text
$ python -m py_compile experiments/point/ema_training/{ema,train,evaluate,smoke}.py
ok（4 个文件全部通过，无输出）

$ python experiments/point/ema_training/smoke.py
[ok] 协议与底座常量一致、EMA 段与 ema.py 一致、主结果预先指定为 ema — epochs=50 batch=12
     seed=28024989 decay=0.999 init=copy_of_initial_parameters primary=ema 新增列=20
[ok] 影子从初始参数复制（初始与原参数逐位相同） — 2 个参数 / 15 个元素
[ok] EMA 递推手算一致（含首步 0.999×初始 + 0.001×当前，区别于首步原地初始化）
[ok] 影子与原参数的差异统计与手算一致 — max=1.47799 mean=1.09236
[ok] AMP 跳步不更新影子（成功判定与 EMA 更新契约一致）
[ok] BN/其它 buffer 不参与影子（更新不动 buffer；EMA 评测沿用当前模型 buffer）
[ok] 换入影子后退出逐位还原原参数（buffer 不变）
[ok] EMA 状态可存取（落盘往返含影子/更新计数/衰减；参数集合不符时报错）
[ok] 两份最佳权重互不覆盖（main=EMA 参数、raw=原参数，各自独立保存）
[ok] epochs.csv 两份指标分列且行/表头对齐 — 130 列
[ok] 同一轮两份验证用同一批样本（同一 dataset/scenes，原参数在前、影子在后，退出还原）
[ok] 终评入口 --weight main|raw 角色解析与权重校验
自检通过：12 项（只做结构与记录函数检查，不代替真实训练/评测）
```

`smoke.py` 不 import 上游 `pointcept`、不需要数据/GPU；用合成张量与假 scaler 复现 AMP 跳步语义，
逐条核对上表规则。**它不能代替真实训练或评测，也不构成任何成绩。**

## 未验证 / 需服务器核对

1. **AMP 跳步与 EMA 的交互**：代码契约是"只有 `scaler` 未降 scale 才算成功更新，成功才 `ema.update`"，
   并且每轮 `ema_updates` 增量 ≠ 本轮真实更新数时**直接报错终止**；但本机无 GPU，真实 `GradScaler`
   的跳步频率、以及"长串连续跳步时影子停在旧值"对曲线的影响未实测。服务器上先看
   `epochs.csv` 的 `updates` / `amp_skipped` / `ema_updates` 三列是否逐轮自洽。
2. **DDP 不涉及**：本实现是单卡单进程（`CUDA_VISIBLE_DEVICES` 单卡、无 `DistributedDataParallel`）。
   多卡时影子每步要不要 all-reduce、BN buffer 怎么同步都未设计也未验证；本组实验不引入。
3. **显存与验证双跑耗时**：每轮验证从 1 次变 2 次，验证耗时约 **2×**；显存方面影子常驻 +1 份参数，
   EMA 验证期间因"换入/还原"再 +1 份临时克隆（约 = 参数量 × 4 B × 2 的峰值增量）。H100 上未测，
   总时长预算（方案约 18.47 卡时/50 轮）需按实测验证占比复核。训练期每步多一次全参数 EMA 更新、
   每轮多一次全参数差异统计，吞吐影响未测。
4. 真实训练曲线、两套最佳轮次、EMA 相对原参数的实际高低：本机无数据/GPU，全部未验证；
   78.17 / 80.62 是 P0 的历史数字，**不等于本入口已验证**。
5. 上游 `validation_miou` 在本实验的两次调用（`main` 与 `raw`）依赖底座已用字段
   （`frames`/`labelled_points`/`loss`/`per_class`/`scene*`）；真实数据上两份验证的
   `frames`/`labelled_points` 是否恒等只在逻辑上断言，未实测。
6. `named_parameters` 是否覆盖 PTv3 全部可训练参数、是否存在共享权重/冻结策略：影子按
   `requires_grad` 收集并每轮核对集合不变，真实模型上的这一步未跑过。
7. 首步递推逐位核对用 `torch.allclose(rtol=1e-5, atol=1e-8)`；autocast 下参数仍是 fp32，
   预计无问题，但真实模型（大批量、多参数）上未实测。
8. `--resume` 的 EMA 状态恢复与两套最佳合并只在 CPU 上验证了状态往返，真实断点续训未跑；
   缺 `first_step.json` 续训时首步递推不逐位核对（`ema_rule_verified=null` 并写明原因）。
9. `run.sh base-eval` 依赖底座评测入口的 `lab.treatment` 校验，P0 历史权重可能被拒绝（见偏差 6）。

## 需要决策的偏差（请确认后再实跑）

1. **影子初始化方式**：按 §3.6 原文取"从初始参数复制"（首步 `0.999×初始 + 0.001×当前`）。另一种常见
   做法是"第一次成功更新后用当前参数原地初始化"，两者只差最初几步的 `0.001` 权重项。如需后者，
   改 `ema.py` 的 `__init__`/`update` 各一处（并同步 `INIT_SOURCE`、配置、smoke）。
2. **主结果 = EMA，所以 `val_miou_main` 与 `val_miou_ema` 同值**（显式别名，避免"main 是哪个"的误读）。
   若希望主结果改为原参数，需同时改 `ema.py` 的 `PRIMARY_ROLE`/`PRIMARY_RESULT`、配置
   `ema.primary_result`、两套权重文件名语义与 README（smoke 会核对这三处一致）。
3. **逐类字段与场景混淆矩阵只记主结果（EMA）**：raw 的逐类指标在正式终评给。若要求每轮 raw 逐类，
   `epochs.csv` 再加 16×5 列、`scene_confusion.npz` 需存两份（每轮成本上升）。
4. **每轮验证顺序固定"先原参数、后影子"**，两份耗时分别记录；若要求随机化或交错顺序，需改
   `train.validate_pair`（会改变可复现性，不建议）。
5. **两份最佳权重长期保留**与 AGENTS §4"自定义实验只留 `model_best.pth`"的常规不同，依据是 §3.6
   "两套最佳权重临时保留到评测完成"。两套终评都完成后 raw 是否删除、何时删除，请用户决定（默认保留）。
6. **base 组不训练也不重评**：P0 是历史运行器产物，其权重若没有 `lab.treatment="ptv3_base"` 标记，
   底座评测入口会拒绝；本组因此直接引用 P0 记录（78.17 / 80.62）。若要与本组同入口重评 P0，
   需要用户同意放宽底座评测入口的校验（属 `_ptv3_base/` 目录，不在本任务写入范围）。
7. **配对比较只在 ema 组这一次训练内部成立**：base 组没有逐轮 EMA/原参数配对曲线（P0 缺逐步参数，
   §3.6 原文），所以"EMA 是否更好"的证据是**同一次训练内两条曲线 + 两套终评**，不是跨训练次比较；
   若需要跨 seed/跨训练次结论，需另提方案。
