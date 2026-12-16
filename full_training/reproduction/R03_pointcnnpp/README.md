# R03 — PointCNN++ (CVPR 2026)：NuScenes MSC 预训练 → 语义分割微调 → TTA 评测

计划条目：`基线论文复现/20261215_新增基线复现与科研诊断计划.md` §2 R03。
本目录只放**复现入口、协议、采集与核对**，不含网络实现；训练/评测全部在官方仓库 + 官方 overlay 构建树里跑。

## 1. 来源与许可

| 项 | 值 | 来源 |
|---|---|---|
| 论文 | PointCNN++: Performant Convolution on Native Points，CVPR 2026 | <https://arxiv.org/abs/2511.23227> |
| 官方仓库 | <https://github.com/robbyant-research/pointelligence> | — |
| **固定 commit** | `e8a078e73cb38a1995bd8389f8729caa27d9eee4` | `git ls-remote ... HEAD`（2026-12-15） |
| 许可 | Apache-2.0（仓库根 `LICENSE`） | 已读 |
| Pointcept 子模块 | `examples/Pointcept` → `Pointcept/Pointcept` @ `81ab8f5c4781bf63ed76d6e97e2d7241e4ceffc8`（v1.7.0） | `overlays/Pointcept/PINNED_COMMIT.txt`（`build.sh` 强制校验） |
| 构建方式 | `git clone --recursive` → `bash overlays/Pointcept/build.sh` → 产物 `build/Pointcept/`；运行时 `PYTHONPATH=<repo>/build/Pointcept` | 官方 README / `overlays/README.md` |

⚠️ `docs/reproduction/00_setup_overlay.md` 仍写子模块 `96e109d…`(v1.6.0) 与已删除的 `apply.sh`；
`docs/reproduction/05_…md` 仍写 `cd examples/Pointcept`。**以 pinned `PINNED_COMMIT.txt` + `build.sh` 为准**（本目录已按真实代码核对）。

## 2. 官方入口（pinned 代码）

```bash
# 0) 独立环境（不得改动现有 DITR 环境）
conda create -n pcnnpp python=3.10 -y && conda activate pcnnpp
pip install --index-url https://download.pytorch.org/whl/cu124 'torch>=2.6,<2.10' triton
cd <pointelligence> && pip install -e .        # 编译 internals.* 与 extensions.sparse_engines_cuda
export TORCH_CUDA_ARCH_LIST="9.0+PTX"          # Hopper(sm_90)；官方指南对 H100 用此值
bash overlays/Pointcept/build.sh

# 1) R03-PRE：MSC 自监督 5 轮
bash scripts/train.sh -d nuscenes_pretrain -c msc-pointcnnpp-base -n msc_$(date +%Y%m%d_%H%M%S) -g 8
# 2) R03-FT-SELF / R03-FT-AUTHOR：50 轮语义微调（-w 指向 MSC model_last.pth）
bash scripts/train.sh -d nuscenes -c semseg-pointcnnpp-base -n ft_self -w <MSC>/model/model_last.pth -g 8
# 3) 官方 TTA 复评（canonical test/mIoU）
bash scripts/test.sh -d nuscenes -n <FT_EXP> -w model_best -g 8
```

**本机入口的实际差异（已写入 `protocol.json -> stages`）**：官方 `scripts/train.sh` 只转发
`save_path/resume/weight`，不转发 `--options`；而 overlay 配置的 `data_root` 是占位符
`/path/to/nuscenes_processed`。因此 `run.sh` 直接调用 `tools/train.py` / `tools/test.py`
（即 `train.sh`/`test.sh` 的唯一实质命令）并显式 `--options data.*.data_root=...`，
**命令原文、工作目录、环境变量全部登记在 `protocol.json`**，`run.sh` 只做变量展开与日志落地。

## 3. 协议表（作者值 vs 本项目适配值）

| 项 | 作者/pinned 配置 | 本项目（2×H800） | 差异说明 |
|---|---|---|---|
| MSC 入口 | `-d nuscenes_pretrain -c msc-pointcnnpp-base` | 同（`tools/train.py` + `--options`） | 仅补 data_root/输出路径 |
| MSC 轮数 | 5（`epoch=5`，`eval_epoch=5`） | 5 | 不延长（作者发布权重即 5 轮） |
| MSC batch | 全局 24（8 卡 × 3） | 全局 24（2 卡 × 12） | 全局一致；每卡 12 vs 3 → BN/梯度分组不同 |
| MSC 网格 | **0.1 m**（`GridSample grid_size=0.1`，backbone `voxel_size=0.1`） | 同 | **计划/指南写 5 cm，与代码不符** |
| MSC 优化器 | **SGD** lr .08、momentum .8、nesterov、WD 1e-4；OneCycle pct_start .01/div10/final 1e4 | 同 | **指南写 AdamW，与代码不符** |
| MSC AMP/验证 | `enable_amp=False`、`evaluate=False`；只存 `model_last.pth` | 同 | 无逐轮 val |
| 微调轮数 | 50（`epoch=50`、`eval_epoch=50` → trainer `max_epoch=50`） | 50 | `SemSegEvaluator` 每 epoch 验证 |
| 微调 batch | 全局 48（8 卡 × 6） | 全局 12/迭代 × `gradient_accumulation_steps=4` = **有效 48** | 优化器更新数、scheduler 总步数一致（29,300）；每卡 BN 样本 6（与作者相同），但每 48 样本发生 4 次 BN 更新 |
| 微调网格/增强 | GridSample 0.05 m；RandomRotate/Scale(0.9–1.1)/Flip/Jitter；`mix_prob=0` | 同 | 不引入 Mix3D |
| 采样器 | `use_class_balanced_sampler=True`（iou_levels 乘子 + high_freq 0.6，`seed=42`） | 同 | 采样器内部 seed，不是全局 seed |
| 损失 | CE(权重 class_weights) .35 + Focal(γ1.35, α=.25×w) .25 + Lovasz .4 | 同 | — |
| 优化器/调度 | AdamW lr .0018、WD .005；OneCycle pct_start .05/div10/final100 | 同 | — |
| AMP | `enable_amp=True`，`amp_dtype` 默认 `float16` → **FP16 + GradScaler** | 同 | 不是 BF16；跳过的 step 不推进 scheduler |
| 输入 | 10-sweep 聚合纯 LiDAR：coord + strength(=intensity/255)，无颜色/法向 | 同 | 多帧输入，须与单帧纯点分开登记 |
| 评测 | `tools/test.py`：val split 6019 帧，TTA 见下 | 同（`-g 2`） | 2 卡 DDP-test 约 4× 作者耗时 |
| 全局 seed | 配置 `seed=None`（作者未公布） | 保持 `None`（不改随机性语义） | 若需固定 seed，须另行决策并登记 |

### 评测协议（重要）

- **普通 val**：训练期每 epoch 的 `SemSegEvaluator`，`split=val`，GridSample 0.05、单增强；
  参考 **76.13–76.31**（作者：published-MSC 微调 76.31@ep48；自训-MSC 微调 76.13）。
- **官方 TTA**：`tools/test.py`（`test.sh` 的实质命令）。`data.test` 使用 **val split**；
  TTA 集合由配置 `data.test.test_cfg.aug_transform` 决定，pinned 配置为 **10 项**：
  `{0.9,0.95,1.0,1.05,1.1}` 五个 scale + 同五个 scale × `RandomFlip(p=1)`。
  Pointcept v1.7.0 的 `RandomFlip(p=1)` **同时翻转 x 与 y**（等价绕 z 轴 180°），
  不是文档所称的 flip-X / flip-Y 两种变体。参考 **77.84（作者 MSC 微调）/ 78.15（自训 MSC 微调）**，容差 ±0.5 pp。
- **不得**用 PTv3 的十 TTA 替代本配置的 aug_transform 集合。
- 作者权重 `model_best.pth` 另外跑一次**单增强普通复评**（`--options data.test.test_cfg.aug_transform=[[{'type':'RandomScale','scale':[1,1]}]]`），
  这是**项目适配**（不是作者提供的入口），结果与 TTA 分列登记。

> 计划 §2 与 `docs/05` 写“15 TTA（5 scale × 2 翻转组合）”，按 pinned 配置实际是 **10 项**。
> 首次真实 test 后须用日志（逐帧 `Batch: i/N`）确认实际 fragment 数并回填本节。

## 4. 权重与 SHA

| 权重 | 用途 | 下载 | SHA256 |
|---|---|---|---|
| `msc_model_last.pth` | R03-FT-AUTHOR 初始化 | <https://drive.google.com/file/d/1x8cyOZAKerBR0aNbUtHufwlVDDFBp8zM> | **未公布**：下载后 `sha256sum` 回填 `protocol.json` |
| `finetune_model_best.pth` | 普通/TTA 作者基准 | <https://drive.google.com/file/d/1lwENP_nWhP8YaK7I6UzTYa_3QQDiPYJo> | 同上 |

```bash
gdown 'https://drive.google.com/file/d/1x8cyOZAKerBR0aNbUtHufwlVDDFBp8zM' -O weights/msc_model_last.pth
gdown 'https://drive.google.com/file/d/1lwENP_nWhP8YaK7I6UzTYa_3QQDiPYJo' -O weights/finetune_model_best.pth
sha256sum weights/*.pth      # 回填 protocol.json -> weights[*].sha256 与 provenance.json
```

本目录**不下载权重**；`prepare.py` 只核对在场文件并提示回填。

## 5. 阶段与本目录入口

| 阶段 | 含义 | `run.sh` |
|---|---|---|
| R03-PRE | MSC 5 轮自监督（全局 24） | `bash run.sh pretrain` |
| R03-FT-SELF | 50 轮微调（自训 MSC 初始化） | `bash run.sh ft-self`（依赖 PRE 产物） |
| R03-FT-AUTHOR | 50 轮微调（作者 MSC 初始化） | `bash run.sh ft-author` |
| 全链路 | PRE → FT-SELF | `bash run.sh train` |
| 作者复评 | 作者 `model_best.pth`：官方 TTA + 单增强普通 | `bash run.sh eval-author` |
| 自训复评 | 自训 `model_best.pth`：官方 TTA + 单增强普通 | `bash run.sh eval-selftrain` |
| 核对 | 只读检查清单 + `provenance.json` | `bash run.sh prepare --dry-run` |
| 采集 | 官方日志 → `metrics.csv` | `bash run.sh collect --log <log> --stage <stage> --out metrics.csv --grad-accum 4` |
| 状态 | 产物/日志/指标概览 | `bash run.sh status` |

输出目录默认都在本包内（`R03_RUNS_DIR`、`R03_WEIGHTS_DIR`），避免污染官方 `exp/`。

## 6. 逐轮解析（`collect.py`）

解析对象：官方 `train.log`（Pointcept logger）与 `test.log`。

| 日志行（官方代码位置） | 写入列 |
|---|---|
| `Train: [e/E][i/N] loss: x Lr: y`（`hooks/misc.py` InformationWriter） | `lr`、`extra.iters` |
| `Train result: loss: x ...`（每 epoch 聚合，模型输出键） | `train_loss`、`loss_parts`(JSON) |
| `Val result: mIoU/mAcc/allAcc a/b/c.`（`hooks/evaluator.py`） | `val_miou/val_macc/val_oa`（0–1 → ×100） |
| `Best validation mIoU updated to: x` / `Currently Best mIoU: x` | `best_epoch` / `best_val_miou` |
| test.log 的最终 `Val result: ...` | `tta_miou/tta_macc/tta_allacc`（普通复评同列，`stage` 区分） |
| `updates`/`step` | 由 `iterations // --grad-accum` 累计（默认 1；2 卡适配为 4） |

- 官方日志**不打印**：逐轮耗时、峰值显存、AMP 跳步数 → 这些列留空，**不填 0**（需要时另用诊断脚本计时/测显存）。
- `metrics.csv` 表头 = `_shared.epochs.EPOCH_COLUMNS` + `tta_miou/tta_macc/tta_allacc`。
- 若日志里既没有 `Train result:` 也没有 `Val result:`（版本/格式变了），`collect.py` **显式失败**并把 blocker 写进 `provenance.json`，不静默产出空表。
- `python collect.py --self-check` 用合成日志验证解析与落盘（含 grad_accum=4、TTA 行）。

## 7. 公共诊断挂接（计划 §6）

诊断读取固定权重 + 同一次前向结果，不重复训练、不改官方代码。**先写字段定义（分母/统计口径/阶段）再采数**：

1. **全局指标**：mIoU/mAcc/OA、16 类 IoU/P/R/TP/FP/FN、16×16 混淆矩阵（全部有效点，ignore=-1 除外）。
2. **距离分层**：0–20 / 20–40 / ≥40 m（同一原始 LiDAR 坐标系，按原始点距离）。
3. **专项（R03 特有）**：
   - 邻域点数/邻域距离分布（按层、按中心点），**空邻域/稀疏邻域比例**；
   - **格内位置离散度**：原始点到 0.05 m 体素中心的偏移分布（看连续几何被体素化丢失多少高频信息）；
   - 边界/薄结构/远距 IoU（复用项目既有边界定义并登记版本）；
   - CUDA 卷积与邻域搜索算子耗时（按层、前向/反向，H800 实测，同步计时+预热）；
   - MSC 正负对与 loss 曲线（每步正对数、唯一负对数、hard-negative 比例，逐 epoch contrastive loss）。
4. **落盘**：`runs/<stage>/diagnostics.json` 只存轻量统计；大特征/逐点预测不进仓库。

## 8. 已核实 / 未核实 / 阻塞

**已核实（`protocol.json` 中 `verified: true`）**
- 官方 commit、子模块 pin、overlay 构建方式、Apache-2.0 许可；
- 两个 overlay 配置的入口、轮数、batch 语义、网格、优化器/调度、损失权重、AMP 类型、采样器、TTA 配置与参考成绩；
- Pointcept v1.7.0 的 trainer/evaluator/checkpoint 行为（每 epoch 验证、`model_last/model_best`、`max_epoch=eval_epoch`）；
- 数据准备命令与 10-sweep info PKL 布局。

**未核实**
- H800 上自定义 CUDA 算子/Triton 内核（`internals.*`、`extensions.sparse_engines_cuda`）能否编译并跑通；
- 2 卡适配的实际显存/耗时（每卡 6+accum4 或每卡 12+accum2）；
- 作者权重 SHA256（未下载）；
- TTA 实际 fragment 数（10 vs 文档 15）与首个 test 日志格式细节；
- 单增强普通复评的 `--options` 覆盖能否被 DictAction 正确解析（代码已读，未实跑）。

**阻塞（详见 `protocol.json -> blockers`）**
- B1 自定义算子 H800 兼容性未验证（**前置依赖**：先在独立环境跑官方 unittest + 一次真实前反向 smoke）；
- B2 作者权重无公布 SHA256；
- B3 TTA 增强数文档/配置冲突待首次运行确认；
- B4 2 卡适配的显存/耗时未测；
- B5 数据/权重未在本机准备（按任务要求不下载、不训练）。

## 9. 与计划/官方文档不一致处（须知）

1. **MSC 网格**：计划/指南写 5 cm，pinned 配置为 **0.1 m**。
2. **MSC 优化器**：指南写 AdamW，pinned 配置为 **SGD(lr .08, momentum .8, nesterov, WD 1e-4)**。
3. **TTA 数量**：计划/指南写 15（5 scale + flip-X + flip-Y），pinned 配置为 **10 项**，且 `RandomFlip(p=1)` 同时翻 x、y。
4. **`data_root`**：`docs/02` 称默认相对路径 `data/nuscenes_processed`，实际是占位符 `/path/to/nuscenes_processed`。
5. **`--options` 透传**：`docs/02` 说可在 `scripts/train.sh` 后加 `--options`，pinned `train.sh` **不转发** → 本目录改调 `tools/train.py`（实质同一命令）。
6. **子模块 pin / 构建方式**：`docs/00` 的 v1.6.0 + `apply.sh` 已过期；实际 v1.7.0 + `build.sh` → `build/Pointcept`。
7. **运行目录**：`docs/05` 写 `cd examples/Pointcept`，按 sibling-build 应使用 `build/Pointcept`。

## 10. 文件

| 文件 | 作用 |
|---|---|
| `README.md` | 本文（来源/协议/命令/诊断/阻塞） |
| `protocol.json` | 结构化协议 + verified 标记 + 来源 URL + 权重 + 期望成绩 + 阶段命令 + 资源 + blockers + discrepancies |
| `prepare.py` | 只读核对（commit/子模块/构建树/配置/数据/权重/环境/GPU），`--dry-run` 离线可跑，写 `provenance.json` |
| `collect.py` | 官方日志 → `metrics.csv`（`_shared.EpochCSV`）；`--self-check` 合成日志自检；格式未知显式失败并登记 blocker |
| `run.sh` | `prepare / pretrain / ft-self / ft-author / train / eval-author / eval-selftrain / collect / status` |
