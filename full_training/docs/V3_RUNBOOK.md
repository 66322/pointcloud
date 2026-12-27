# V3 三分支分割实验运行说明

> 2026-12-25 更新　[E01 已经完成，E02 已见启动日志](../../docs/STATUS.md)。本文记录原协议和命令。[后续研究修订](../../docs/EXPERIMENT_PROPOSALS.md#revision-1225)已暂缓第 5.2 节的批量接续。程序本身仍会按旧规则调度，勿按此页自动开跑。

本页命令以 `full_training/` 为工作目录。首阶段实际使用 `84390cb`。V3 通过 `experiments/v3/configgen.py` 生成的有效配置启用，`v3_protocol.json` 不直接交给训练器。

## 1. 文件与契约

- 计划契约副本：`experiments/v3/v3_protocol.json`（sha256 `fe2f95f7a3a0642645ba40dd942a8d72645e9e763faff587995a905a90fe21c6`）。
- 名额/模型登记：`experiments/v3/slots.json`（E01–E08、C01–C03、V01–V02，共 13 位）。
- 有效配置生成：`python -B -m experiments.v3.configgen {generate,dry-run,list,show,check}`；薄包装 `scripts/run_v3.sh` 只转发该 CLI，不执行训练。
- 首阶段执行队列：`python -B -m experiments.v3.stage1_queue {plan,run}`；只处理 E01/E02，显式执行时在一张指定物理卡上串行完成训练和评测，默认 GPU 0。
- 三个权重：`model/model_best.pth`、`model/model_last.pth`、`model/model_resume.pth`。`last` 仅真实第 50 轮；两角色通过核验后 `model_resume.pth` 才删除；短跑/中断不产生正式 `last`。训练完成与评测完成分开（`summary.json` 的 `training_status` 与 `eval_status`）。
- 评测输出：`<run_dir>/eval/<role>/tta<1|10>/<condition>/<head>/`。六头约定：D0/F01a/F04b/T0-new=`main`；F05a 一次前向写 `fused`（主）、`point_head`、`closed_vision` 三个头目录。

## 2. 环境与数据前置

- 服务器/Linux：使用现有 DITR/Pointcept CUDA Python 环境、已安装且核对过的 pointcept/DITR 源码、离线 DINOv2-L/14 缓存、`configs/paths.local.json`（`ditr_root`、`config`、`data_root`、`hf_cache`、`info`，可选 `nuscenes_samples`、`weight`）。本地 Windows 测试只有 CPU；下文的真实训练/评测命令供用户在有资源的服务器执行。
- 本机 bash 若指向 WSL 自带的旧 Python，`./scripts/run_v3.sh` 会失败；Windows 本地请直接用 `python -B -m experiments.v3.configgen ...`。正式入口 `torchrun` 需在 Linux/已装 torchrun 环境。
- 不做内部折、不在验证集拟合温度/分位/超参；E01–E08 仅 s1=24549500，C01/C02 仅 s2=24549501，C03/V01/V02 仅 s1。错误种子/组别/输入策略由 `configgen`、各入口 `self_check`、checkpoint 身份校验明确拒绝。
- **V01/V02（`only_front` 永久前视专训）尚未实现训练数据接线**：目前只有名额、配置身份与评测条件；D0/F05a/F01a/F04b 四个融合训练器仍按六路 clean 构建训练集，并已加启动前守卫直接拒绝 `train_view != six`。因此 V01/V02 的 dry-run 只可作身份/评测规划，不能据此启动；候选模型里未接线的条件模块同样会失败。

## 3. 旧行为回归（CPU，安全）

```bash
cd full_training
python -B experiments/fusion/_ditr_base/train.py --self-check
python -B experiments/fusion/point_independent_correction/train.py --self-check
python -B experiments/fusion/invalid_visual_isolation/train.py --self-check
python -B experiments/fusion/scale_division/train.py --self-check
python -B experiments/point/_ptv3_base/train.py --self-check
```

五条旧自检均读取各自旧配置/旧常量（DITR 24549500、纯点 28024989），默认 TTA 声明仍按旧行为。生成的 V3 配置用同一命令加 `--config` 走 V3 分支：

```bash
python -B experiments/fusion/_ditr_base/train.py --self-check --config runs/v3/configs/E01_s1_d0_v3_r01.json
python -B experiments/fusion/point_independent_correction/train.py --self-check --config runs/v3/configs/E02_s1_f05a_v3_r01.json
python -B experiments/fusion/invalid_visual_isolation/train.py --self-check --config runs/v3/configs/E03_s1_f01a_r01.json
python -B experiments/fusion/scale_division/train.py --self-check --config runs/v3/configs/E04_s1_f04b_r01.json
python -B experiments/point/_ptv3_base/train.py --self-check --config runs/v3/configs/C03_s1_t0_new_r01.json
```

`runs/` 下的生成配置不随 Git 同步。请先按第 4 节生成对应配置（E03 需带 `--trigger E03=F01a`），再运行上述自检。第 5.1 节的首阶段队列会为 E01/E02 自动生成自己的有效配置。

## 4. 生成 V3 配置与 dry-run（不训练）

E01/E02（阶段 1，固定 s1）：

```bash
python -B -m experiments.v3.configgen generate --slot E01 --run-id E01_s1_d0_v3_r01
python -B -m experiments.v3.configgen generate --slot E02 --run-id E02_s1_f05a_v3_r01
python -B -m experiments.v3.configgen dry-run --slot E01 --run-id E01_s1_d0_v3_r01
python -B -m experiments.v3.configgen dry-run --slot E02 --run-id E02_s1_f05a_v3_r01 --json
```

E02 默认物理卡 1 / 静态端口 29532，E01 物理卡 0 / 29531；两者是独立单卡任务，命令无 `--standalone`。

双卡同训同一融合任务（2×6）与单卡 1×12 是**不同的配置身份**（布局参与 `protocol_hash`，已有配置不会被覆盖）。若前面已生成 E01 的 1×12 配置，下面这条必须换一个新的 run_id；不能与已生成的 `E01_s1_d0_v3_r01` 共用 run_id，否则会以 exit 2 拒绝覆盖：

```bash
python -B -m experiments.v3.configgen dry-run --slot E01 --run-id E01_s1_d0_v3_2x6_r01 --nproc 2
```

该形态 `CUDA_VISIBLE_DEVICES=0,1`、`--nproc_per_node=2`，两个 rank 共用同一 `127.0.0.1:29531`；全局 batch 仍为 12。1×12 与 2×6 只能二选一，同一 run 开始后不得切换布局。T0-new 仅登记单卡 1×12。

其余基础/条件配置示例（条件名额必须先有触发证据；E04 三选一）：

```bash
python -B -m experiments.v3.configgen generate --slot E03 --trigger E03=F01a --run-id E03_s1_f01a_r01
python -B -m experiments.v3.configgen generate --slot E04 --trigger E04=F04b --model F04b --run-id E04_s1_f04b_r01
python -B -m experiments.v3.configgen generate --slot E04 --trigger E04=F05a-G --model F05a-G --run-id E04_s1_f05a_g_r01
python -B -m experiments.v3.configgen generate --slot C03 --run-id C03_s1_t0_new_r01
python -B -m experiments.v3.configgen generate --slot C01 --seed s2 --run-id C01_s2_d0_v3_r01
```

`--model` 可省时用登记默认模型；C02/V02 需 `--lock-model <候选>`。负例（应为 exit 2）：E01 用 s2、C01 用 s1、E09 第九次探索、错误组别/输入策略、无触发或无锁定证据。

注意：`--trigger`、`--lock-model`、`--started-slots`、`--closed-slots` 都是**调用方声明的证据**。`configgen` 只校验这些声明的格式、一致性与名额上限，不读取真实实验回执、不核验触发线/锁定结果，也不持久化占位台账；实际触发、锁定和启动记录仍以 `records/` 回执为准。`generate`/`dry-run` 成功不等于真实启动条件已被独立核实。

## 5. E01/E02 单卡队列与独立启动命令

### 5.1 GPU 0 串行队列（2026-12-21）

在服务器现有 DITR/Pointcept 环境中，从本仓库的独立 Git 检出版本进入 `full_training/`。本例使用已有真实路径配置及项目下新的运行根目录，若配置存放于 `full_training/configs/`，将 `PATHS` 指向该文件。

```bash
PROJECT=/home/jovyan/zzx/pointcloud
PATHS="$PROJECT/configs/paths.local.json"
RUN_ROOT="$PROJECT/runs/v3_stage1_20261221"

# 安全预览；将当前提交 SHA 写进生成的有效配置，只有显式 run 才执行任务。
python -B -m experiments.v3.stage1_queue plan --paths "$PATHS" --run-root "$RUN_ROOT" --gpu 0

# 用户手动启动。
mkdir -p "$RUN_ROOT"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 nohup python -B -m experiments.v3.stage1_queue run \
  --paths "$PATHS" --run-root "$RUN_ROOT" --gpu 0 >> "$RUN_ROOT/queue.log" 2>&1 &
tail -f "$RUN_ROOT/queue.log"
```

队列给 E01、E02 的训练和全部评测显式分配 GPU 0、单卡 batch 12，串行使用端口 29531，每次启动前查询选定卡的计算进程。GPU 0 已占用则停止；GPU 1 即使空闲也不会被自动使用。E01 完成 50 轮及 9 次评测，之后 E02 完成 50 轮及 6 次评测（每次同时写三头）。条件实验及 E02 的锁定后 TTA10 仍需后续真实证据。

首次部署应按 [DITR 预训练缓存准备说明](../experiments/fusion/_ditr_base/README.md#准备正式训练使用的预训练缓存) 在 CPU 上加载同一 `vit_large_patch14_reg4_dinov2`，确认 `embed_dim=1024`。队列明确将 `HF_HOME` 绑定到配置的 `hf_cache`、`HF_HUB_CACHE` 绑定到其 `hub` 子目录，并在创建训练目录前只读查找 DINOv2 作者权重。缺少缓存时提示准备权重后重试。训练与评测继续离线执行。

中断后使用同一个代码提交、路径配置与 `RUN_ROOT` 重复 `run` 命令。存在恢复权重时加 `--resume`，已核对完整训练和三头评测回执时跳过对应步骤；已有目录且没有断点或完整回执时停止并保留目录。队列用现有单卡诊断锁防止同卡队列重复启动，服务器上其他未遵循该锁的调度器也应避开本次 GPU 0。旧任务独占 GPU 1 时可以与本队列同时运行。

2026-12-21 首次用户启动在模型初始化阶段因缺失 DINOv2 缓存退出；用户随后已成功加载同一预训练模型。使用修复后的提交重新启动时，将 `RUN_ROOT` 设为 `$PROJECT/runs/v3_stage1_20261221_r02`，保留原失败运行目录。V3 的布局必须与生成配置一致（单卡 12 或登记的双卡各 6），训练入口仅核对有效配置身份；如做 V3 小探针，`--probe-batch` 须等于登记的单卡批量。

### 5.2 V3 后续名额接续

在新的冻结代码 checkout 下启动，原 E01/E02 仍使用原 checkout 与运行目录。接续程序读取原控制器锁，在 E01/E02 完成 50 轮及所有登记评测后取得 GPU 0，接续其余名额。

```bash
PROJECT=/home/jovyan/zzx/pointcloud
STAGE1="$PROJECT/runs/v3_stage1_20261221_r02"
OLD_CODE="$PROJECT/runs/checkouts/v3_84390cb"
NEXT="$PROJECT/runs/v3_followup_20261221"
PATHS="$PROJECT/configs/paths.local.json"
mkdir -p "$NEXT"
# 在接续版冻结 checkout 的 full_training/ 下执行
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
nohup python -u -B -m experiments.v3.continuation_queue run \
  --stage1-root "$STAGE1" --stage1-checkout "$OLD_CODE" \
  --run-root "$NEXT" --paths "$PATHS" --gpu 0 \
  >> "$NEXT/queue.log" 2>&1 &
```

`tail -f "$NEXT/queue.log"` 查看等待、选择、实测和正式训练。`$NEXT/continuation.json` 记录已选、已完成、已关闭名额及 H/R3/最终候选锁。中断后可在同一冻结代码、同一目录下重跑本命令，真实 checkpoint 负责断点续训，并核对已有回执。优先使用 GPU 0，C01 原规划换 GPU 1 的实验安排按用户本次资源授权改为 GPU 0。

- E03/E04、E05/E06、E07/E08 顺阶段读取正式 last/best 评测，流式重放真实原点、合法投影、深度、实际池化父链和分类输出。真实跨片统计与正式 clean 矩阵一致后保存整数证据。未知证据保留并中止相关路由以待补充。
- 2026-12-21 用户确认 F05a-G 触发为四次固定批深检中至少两次梯度余弦为负。A/C、C0、D 交集与 V3 已登记的 50% 小集合覆盖阈值用于 PI 和 I+D2 选择，PI 优先，已有组合后补缺失的图像单项以完成归因。可见同类碎裂实现采用同帧同相机、可靠、7 像素内、深度差 ≤0.30 m 的同真值异预测跨块近邻。该定义与组合优先顺序是根据已登记方法卡语义落实的实现细节。
- P10c/C0、I-continuous/I08a/I-layer、PI、I+D2、F05a-Z、F07a、B3、D2、I-control、P-control 的 `condition_recipe` 保留实际 H/R3 基座与条件组件。P-control 的 P10c 版本保留同宽同参数，以几何附加输入置零作容量对照。C0 采用真实 5cm 映射并保留原点分片投票；前视训练、普通验证及终评按相机名称限制输入。
- 新条件和前视训练首先使用独立 `preflight/` 运行目录做三次成功更新的实测及有限损失验证，随后正式训练沿原 50 轮协议从头开始。若评测排名并列，实际执行同机 50 帧预热、500 帧交错顺序计时后选择。锁定候选补独立 TTA10 评测，C01/C02/C03/V01/V02 继续按名额登记和锁定配方运行。
- 锁定候选与 E01 额外评测 13 个压力条件（六种单路掉线、每连续五帧掉两路、四个自车竖轴偏航角、前视局部模糊及过曝），复用 clean/only_front/none 正式回执，按实际原点和场景汇总。保存 `stress_comparison.json`，同点重放累积四格与正式全场混淆矩阵核对后生成 `pair.json`，并输出 V3 六份 CSV 和决策清单至 `reports/`。

### 5.3 单独启动示例（两张物理卡均可用时）

先复制 dry-run 打印的 `shell`/`command_line`（含 `CUDA_VISIBLE_DEVICES`、`CUDA_DEVICE_ORDER=PCI_BUS_ID`、`OMP/MKL/OPENBLAS_NUM_THREADS=1`、`HF_HUB_OFFLINE=1`）；`configgen` 不会执行这些命令。下列示例要求相应物理卡空闲。GPU 1 正在运行其他任务时应使用 §5.1 的单卡队列。

```bash
# E01：物理卡 0，端口 29531（dry-run 原样打印；此处为单行等价写法）
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1 \
torchrun --nnodes=1 --node_rank=0 --nproc_per_node=1 --master_addr=127.0.0.1 --master_port=29531 \
  experiments/fusion/_ditr_base/train.py --paths configs/paths.local.json \
  --config runs/v3/configs/E01_s1_d0_v3_r01.json --out runs/v3/E01_s1_d0_v3_r01

# E02：物理卡 1，端口 29532
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1 \
torchrun --nnodes=1 --node_rank=0 --nproc_per_node=1 --master_addr=127.0.0.1 --master_port=29532 \
  experiments/fusion/point_independent_correction/train.py --paths configs/paths.local.json \
  --config runs/v3/configs/E02_s1_f05a_v3_r01.json --out runs/v3/E02_s1_f05a_v3_r01
```

T0-new 无 torchrun/端口：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1 \
python experiments/point/_ptv3_base/train.py --paths configs/paths.local.json \
  --config runs/v3/configs/C03_s1_t0_new_r01.json --gpu 0 --out runs/v3/C03_s1_t0_new_r01
```

旧 `--probe-batch N` 保留：在同一新目录命令后加 `--probe-batch 12` 可做最多 5 批 / 3 次成功更新的旧探针，不保存正式权重；它不替代下面第 9 节的新基准。首次真实 GPU 运行前先确认 torchrun 版本支持静态 `--nnodes/--node_rank/--nproc_per_node/--master_addr/--master_port`、物理卡空闲、`paths.local.json` 有效；一轮/一个真实 batch 的形状核对见各入口日志与 `docs/V3_IMPLEMENTATION_REPORT.md` 的待验证项。

## 6. 续训与幂等收尾

同一 run 中断后用**同一有效配置**，在原命令后加 `--resume`（DITR 系需 `--resume` 以读回历史 `scene_epochs`；P 用 `scenes/epoch_EEE.npz` 归档）。dry-run 可预览：

```bash
python -B -m experiments.v3.configgen dry-run --slot E01 --run-id E01_s1_d0_v3_r01 \
  --resume --started-slots E01
```

收尾顺序由 `CheckpointLifecycle.commit_epoch/finalize` 保证：CSV 按 epoch 幂等 upsert → 场景矩阵 → 原子 `model_resume.pth`（提交点）→ 同源真实 state_dict 派生 best（严格提高/同分取早）与第 50 轮 last → 校验两角色、轮记录与场景矩阵后才写 `completion.json` 并删除唯一 resume。中断在最后一步之后可由 resume 真实第 50 轮状态重建缺失 last；较早轮 best（如 epoch 17）缺失不会拿末轮替代，`completion.json` 标记 `repair_needed` 并保留 resume。短跑（`--epochs <50`）只产生 `completed_short_run` 与 best、保留 resume；之后用 `--resume` 跑满 50 轮可继续转为正式完成；已完成 run 再运行 `--resume` 幂等返回 completed，不执行第 51 轮。

## 7. 评测（显式 role / weight / tta）

V3 评测要求 `--weight-role best|last`、真实 `--weight` 路径、`--tta 1|10`，且 `--out` 必须是 `<run_dir>/eval`。`configgen dry-run ... --json` 的 `eval_plans` 列出默认矩阵命令，可直接复制；例：

```bash
# E01（D0-V3，head=main）last 单次三条件；再把 --condition 换成 only_front/none
python experiments/fusion/_ditr_base/evaluate.py --paths configs/paths.local.json \
  --config runs/v3/configs/E01_s1_d0_v3_r01.json \
  --weight runs/v3/E01_s1_d0_v3_r01/model/model_last.pth --weight-role last \
  --out runs/v3/E01_s1_d0_v3_r01/eval --condition clean --tta 1 --gpu 0

# best 同口径（--weight 换 model_best.pth，--weight-role best）
python experiments/fusion/_ditr_base/evaluate.py --paths configs/paths.local.json \
  --config runs/v3/configs/E01_s1_d0_v3_r01.json \
  --weight runs/v3/E01_s1_d0_v3_r01/model/model_best.pth --weight-role best \
  --out runs/v3/E01_s1_d0_v3_r01/eval --condition clean --tta 1 --gpu 0

# 终评 last TTA=10（仅 tta10_roles 指定角色；best 传 --tta 10 会被拒绝）
python experiments/fusion/_ditr_base/evaluate.py --paths configs/paths.local.json \
  --config runs/v3/configs/E01_s1_d0_v3_r01.json \
  --weight runs/v3/E01_s1_d0_v3_r01/model/model_last.pth --weight-role last \
  --out runs/v3/E01_s1_d0_v3_r01/eval --condition clean --tta 10 --gpu 0

# E02（F05a）一次前向同时写 fused / point_head / closed_vision 三头目录；--head fused 为 dry-run 主命令
python experiments/fusion/point_independent_correction/evaluate.py --paths configs/paths.local.json \
  --config runs/v3/configs/E02_s1_f05a_v3_r01.json \
  --weight runs/v3/E02_s1_f05a_v3_r01/model/model_last.pth --weight-role last \
  --out runs/v3/E02_s1_f05a_v3_r01/eval --condition clean --head fused --tta 1 --gpu 1
```

`evaluate.py` 只加载角色匹配的权重并校验 run/seed/协议哈希/组别/视野/epoch/tta/weight_hash；缺失或错角色即失败。V3 模式下 D/A/B/C 评测器不二次覆盖已选物理卡（环境变量与 `--gpu` 不一致直接报错）。V3 summary 同时写 `regions`（front/other/outside 16×16 整数矩阵，来自未切换 `raw6`）与 `v3_weight` 元数据，供报表复算；`eval_status` 与训练完成分开。

## 8. 六份报表与决策

对同一 `role/tta/condition/head` 的候选/参照（及 D0/T0-new）回执运行：

```bash
python -B -m experiments.v3.reports \
  --candidate runs/v3/E02_s1_f05a_v3_r01/eval/last/tta1/clean/fused/summary.json \
  --reference runs/v3/E01_s1_d0_v3_r01/eval/last/tta1/clean/main/summary.json \
  --d0 runs/v3/E01_s1_d0_v3_r01/eval/last/tta1/clean/main/summary.json \
  --t0new runs/v3/C03_s1_t0_new_r01/eval/last/tta1/none/main/summary.json \
  --output-root runs/v3/reports/E02_vs_E01 --role last --tta 1 --condition clean --head fused
```

输出 `conditions.csv`、`regions.csv`、`transitions.csv`、`residuals.csv`、`stability.csv`、`cost.csv`，以及 `matrices/scene_matrices.json`、`decisions/*.json`、`report_manifest.json`。`conditions/regions/stability` 由已校验回执与场景矩阵复算；`pairs`（同点四格）、`residuals`（A/B/C/D 交叉）、`cost`（同机 batch1 计时）必须提供真实证据（`--pairs/--residuals/--cost`，或 API `build_reports(..., pairs=..., residuals=..., cost=...)`），缺时只写表头并标 pending，不伪造。报表会读 V3 summary 自带 `regions`；也可用 `--regions` 外部注入。T09 四格样例（cc=70,wc=15,cw=5,ww=10）与 T10 固定决策样例在 `tests/test_v3_reporting.py`；决策规则为预登记启发式，不是显著性检验。

同点配对/残余的流式采集入口（不落逐点预测/概率）：`experiments.v3.pairing.PairAccumulator.add_frame` → `.result()`；`experiments.v3.route.ResidualAccumulator.add_frame(labels,prediction,known_bits,hit_bits,...)` → `.result()`。真实 150 场景运行需要在线两模型逐帧对齐；本轮未执行。

## 9. 基准与压力/条件入口

- F05a 更新基准（真实运行仅在授权 GPU；本机只验证 `--dry-run`）：

```bash
python -B -m experiments.v3.benchmark_f05a --config runs/v3/configs/E02_s1_f05a_v3_r01.json \
  --out runs/v3/benchmark/E02_new --logging new --gpu 1 --dry-run
# 授权后用同一配置/种子/输入分别跑 old（旧 4+11 Python 标量转换）、new（设备端累计+首5梯度探针）、off（不增日志）；建议交替 AB/BA 复测
python -B -m experiments.v3.benchmark_f05a --config runs/v3/configs/E02_s1_f05a_v3_r01.json \
  --out runs/v3/benchmark/E02_old --logging old --gpu 1
python -B -m experiments.v3.benchmark_f05a --config runs/v3/configs/E02_s1_f05a_v3_r01.json \
  --out runs/v3/benchmark/E02_new --logging new --gpu 1
```

每次报告 `benchmark.json`（10 次成功预热 + 50 次成功计时；AMP 跳步不占名额，首 5 步单列；CUDA 事件时间/峰值显存/等待/日志字节）。CPU 小模型基准只作工具自测（`telemetry.benchmark` 测试），不冒充实测速度/显存。

- F05a 训练遥测（V3 自动启用）：`first_updates.jsonl`（首 5 成功更新的 unscale 前后/裁剪前后梯度、参数变化、LR、有效输入、冻结支路；AMP 跳步不占号）、`events.jsonl`（每 100 次尝试进度）、`telemetry_epochs.jsonl`（轮末设备端归并；CE/Lovász 若不可拆为 null）、`diagnostics.jsonl`（第 5/15/30/50 轮对首个有图支持固定训练批做 F05a 双头共享参数梯度范数/点积/余弦；隔离 BN/RNG/梯度/采样状态，诊断失败只记录不改变训练）。开关一致性测试见 `tests/test_v3_telemetry.py`。
- 条件模块（`experiments/v3/conditions/{point_conditions,visual_conditions,stress}.py`，默认全关，独立单测）：
  - **F05a-G** 已真实接入 F05a 训练/评测：`configgen generate --slot E04 --model F05a-G --trigger E04=F05a-G ...` 生成 `v3.conditions=["F05a-G"]`；`model.install` 仅断开四级点特征到 `point_proj` 的反向，前向逐位不变，经 z 回传与修正头更新保留（`tests/test_v3_integration.py`）。
  - F05a-Z、P10c、C0、D2、F07a、B3、连续浅层 RGB、I08a/分层语义、PI 与首对照已经接入对应真实宿主的训练与评测调用路径。组合配置需要真实锁定的组件。新增条件的 GPU 实测在 §5.2 接力时执行，CPU 测试不构成真实训练结果。

## 10. 本地验收命令（已执行，退出码见报告）

```bash
cd full_training
python -B -m unittest discover -s tests -p "test_v3_*.py" -v   # 注意 visual 测试为直接运行脚本
python -B tests/test_v3_conditions_visual.py
python -B -m experiments.v3.configgen check
```

逐文件退出码、覆盖范围与仍未验证项见 [V3_IMPLEMENTATION_REPORT.md](V3_IMPLEMENTATION_REPORT.md)。
