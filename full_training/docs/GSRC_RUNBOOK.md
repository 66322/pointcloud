# GSRC 服务器运行说明（可直接复制）

> **重要**：以下命令供**用户本人在已获授权的 GPU 服务器**上执行。本候选实现没有访问服务器，没有启动、暂停、重试或停止任何真实训练/队列，也没有在真实数据/权重上运行这些命令。本地只验证了 CPU/合成测试、配置生成、dry-run、plan/status/export/report 的本地路径。真实 GPU 运行前请先做 §3 预检与 §4 计划核对；首次运行请先在独立终端查看日志。**不要**用本文件中的命令删除任何历史权重、日志、回执或运行目录；不要 `git push`/合并 `main`（除非用户另行授权）。

所有命令默认 **cwd = `full_training/`**（仓库根下的 `full_training` 目录），使用服务器现有 DITR/Pointcept CUDA Python 环境；`python`/`torchrun` 若不在 PATH，请替换为环境中的绝对路径（`configgen` 的 `--python`/`--torchrun` 可指定）。`python -B -m ...` 的形式与 `configgen`/`controller` 打印的命令一致；暂停/状态命令可在另一个终端直接运行。

## 1. 一次性环境变量

```bash
# 进入你检出本候选代码的独立工作区（示例路径；按实际修改；不要改到他人的旧工作区）
PROJECT=/home/jovyan/zzx/pointcloud
cd "$PROJECT/full_training" || exit 1

PATHS="$PROJECT/configs/paths.local.json"                 # 已有服务器 DITR/数据/缓存路径配置
RUN_ROOT="$PROJECT/runs/gsrc_20261221_r01"              # 新的输出根目录（每次新开一轮用新名字）

# 从 paths.local.json 读取离线 DINOv2 缓存目录；不存在/路径不同时请手工改 HF_CACHE
HF_CACHE=$(python -B -c "import json; print(json.load(open('$PATHS'))['hf_cache'])") || exit 1
export HF_HOME="$HF_CACHE"
export HF_HUB_CACHE="$HF_CACHE/hub"
export HF_HUB_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# 注意：不要在这里 export CUDA_VISIBLE_DEVICES 限制 controller；队列为每个子任务自行设置 CUDA_VISIBLE_DEVICES=<物理卡>。

# E02/F05a-V3 基线目录（可选）：若 E02 不在自动发现位置，取消下一行注释并改成真实完成目录
BASE_ARGS=()
# BASE_ARGS=(--baseline-run "$PROJECT/runs/v3_stage1_20261221_r02/E02_s1_f05a_v3_r01")

git rev-parse HEAD && git status --short --branch   # 记录本次代码提交；不要带入未预期改动
```

说明：当前 `configs/paths.local.json` 在服务器仓库根 `$PROJECT/configs/`；若你的文件在 `full_training/configs/`，把 `PATHS` 改成对应路径。`controller` 会自动把 `HF_HOME`/`HF_HUB_CACHE`/`HF_HUB_OFFLINE=1`/线程数/`CUDA_DEVICE_ORDER` 传给子任务；预检要求当前 shell 的 `HF_HOME`/`HF_HUB_CACHE` 与 paths 配置一致（上面已绑定）。

**授权卡**：下面示例使用 `--gpus 0,1`（同时使用两张空闲授权卡）。若只想用一张卡，把该参数与启动命令里的 `--gpus` 改成 `0`（或 `1`）。`--gpus` 明确列出允许使用的物理卡；GPU 1 若被其他任务占用，队列会只用 GPU 0 并在忙卡释放后使用它，**不会停止或抢占他人的进程**。不要另开第二个 controller 指向同一个 `RUN_ROOT`。

## 2. 先看矩阵与 E02 基线状态（只读，不写任何文件）

```bash
python -B -m experiments.alignment.gsrc.controller plan \
  --paths "$PATHS" --run-root "$RUN_ROOT" --gpus 0,1 "${BASE_ARGS[@]}"
```

- 输出 10 个 run、训练/终评节点、E02 基线状态（`absent`/`running`/`incomplete`/`repair_needed`/`weights_ready`/`reusable`）、GPU 分配、端口与**名义** GPU 小时估计（不是实测）。
- 若 E02 已完成但计划显示 `absent`，检查 `BASE_ARGS` 是否指向实际的 E02 run 目录；若 E02 正在训练，B0-s1 会显示 `blocked_external`，其余 9 个 run 仍会独立训练/评测。
- **基线身份硬校验**：只有真实 E02/F05a-V3/s1（初始化 empty、1×12 训练、E02 评测协议）且权重/配置/完成回执自洽的 run 才会被接受为 reusable；显式指向其他合法 V3 运行（如 E01/D0）会显示 `repair_needed` 并给出 `baseline identity rejected`，不会借用其权重。运行中 E02 完成后，controller 用完整基线配置扩展 B0-s1 节点；落盘 `queue_state.json` 只保留压缩摘要。
- 本命令不生成配置/目录。要同时把 10 个有效配置写到 `$RUN_ROOT/configs/`，加 `--write-configs`（见 §4）。

只看单个 run 的完整命令（仍只读）：

```bash
python -B -m experiments.alignment.gsrc.controller dry-run \
  --paths "$PATHS" --run-root "$RUN_ROOT" --gpus 0,1 --run-id GSRC-D5-s1 "${BASE_ARGS[@]}"
```

## 3. 只读预检（不启动任务）

```bash
python -B -m experiments.alignment.gsrc.controller preflight \
  --paths "$PATHS" --run-root "$RUN_ROOT" --gpus 0,1 --write-preflight "${BASE_ARGS[@]}"
```

- 检查：paths/数据/信息文件可读、离线 DINOv2 缓存、Git 状态、两张卡的计算进程、`run_root` 可写与磁盘、是否已有队列状态、E02 基线状态。
- 预检还会给出 **GSRC 深度张量主机内存估计**（`memory.gsrc_prefetch_estimate`，warning）：每帧 `gsrc_depth_min`(fp32)+`gsrc_depth_src`(int64) 约 34.9 MiB；协议默认 16 workers × prefetch_factor 2 × batch 12 的最坏 worker 预取约 13.1 GiB 主机内存（不含图像/点/拼接副本）。这只是深度张量估计，必须在服务器实测主存/共享内存/拷贝耗时后再决定是否降低 worker/prefetch；触发内存压力时预检会警告，不会静默改协议。
- 非零退出表示存在 blocker；先按输出修正（例如 HF 缓存路径、缺失数据、已有不同内容的配置）。预检只写 `<RUN_ROOT>/preflight.json`（`--write-preflight` 时会创建 `RUN_ROOT`）。
- GPU 0 若正在运行 E02，预检可能将其视为占用/警告；队列会等卡或先使用另一张卡。**不要**为了预检通过而停止任何已有任务。

## 4. 生成有效配置（显式写配置，不训练）

`controller run` 会自动为需要训练的 run 生成缺失配置；也可以先单独生成以检查：

```bash
python -B -m experiments.alignment.gsrc.controller plan \
  --paths "$PATHS" --run-root "$RUN_ROOT" --gpus 0,1 --write-configs "${BASE_ARGS[@]}"

ls "$RUN_ROOT/configs"     # 10 个 GSRC-*.json（复用 E02 时 B0-s1 不生成新训练配置）
python -B -m experiments.alignment.gsrc.configgen show --run-id GSRC-D5-s1
```

等价底层命令：`python -B -m experiments.alignment.gsrc.configgen generate-configs --run-root "$RUN_ROOT"`。配置写入是原子的；相同内容不重写；不同内容拒绝覆盖（不会修改旧配置）。所有配置固定 50 epoch、global batch 12、seed s1=24549500/s2=24549501 与 TTA1 终评矩阵。

## 5. 基准测量（可选，真实 GPU；与正式训练/终评分开）

### 5.1 训练步 telemetry 开销（`off`/`old`/`new`；无需权重）

先 dry-run（不导入 torch/CUDA/数据）：

```bash
python -B -m experiments.alignment.gsrc.benchmark train \
  --paths "$PATHS" --config "$RUN_ROOT/configs/GSRC-D5-s1.json" --gpu 0 \
  --out "$RUN_ROOT/benchmarks/GSRC-D5-s1/train" --dry-run
```

真实测量（10 次成功 warmup + 50 次成功计时；AMP 跳过不计入窗口但计数并计入 wall）：

```bash
CUDA_VISIBLE_DEVICES=0 python -B -m experiments.alignment.gsrc.benchmark train \
  --paths "$PATHS" --config "$RUN_ROOT/configs/GSRC-D5-s1.json" --gpu 0 \
  --out "$RUN_ROOT/benchmarks/GSRC-D5-s1/train" \
  --modes off,old,new --warmup 10 --timed 50 --first-updates 5 \
  > "$RUN_ROOT/benchmarks_GSRC-D5-s1_train.out" 2>&1
```

结果：`$RUN_ROOT/benchmarks/GSRC-D5-s1/train/benchmark.json` 与 `.md`；只有真实 CUDA 测量才写 ratio/`requested_device` 证据，本地/CPU 假运行标注 `cpu_self_test_no_gpu_claim`，不产生加速比声明。建议 GPU 空闲时做，避免被其他任务干扰；该测试不更新正式权重/正式日志。

### 5.2 终评路径对照（`reference` vs `optimized`；需要一个真实权重）

```bash
# 先 dry-run 检查计划
python -B -m experiments.alignment.gsrc.benchmark eval \
  --paths "$PATHS" --config "$RUN_ROOT/configs/GSRC-D5-s1.json" \
  --weight "$RUN_ROOT/GSRC-D5-s1/model/model_last.pth" --weight-role last --gpu 0 \
  --out "$RUN_ROOT/benchmarks/GSRC-D5-s1/eval" --frames 500 --warmup-frames 50 \
  --modes reference,optimized --condition clean --dry-run

# 真实计时（权重路径按实际；若在训练前没有权重，先跳过本节，训练后或复用 E02 权重再做）
CUDA_VISIBLE_DEVICES=0 python -B -m experiments.alignment.gsrc.benchmark eval \
  --paths "$PATHS" --config "$RUN_ROOT/configs/GSRC-D5-s1.json" \
  --weight "$RUN_ROOT/GSRC-D5-s1/model/model_last.pth" --weight-role last --gpu 0 \
  --out "$RUN_ROOT/benchmarks/GSRC-D5-s1/eval" --frames 500 --warmup-frames 50 \
  --modes reference,optimized --condition clean \
  --eval-io-workers 4 --eval-prefetch-depth 4 --dino-cache \
  > "$RUN_ROOT/benchmarks_GSRC-D5-s1_eval.out" 2>&1
```

`--dino-cache` 只作用于 `optimized`；`reference` 总是关闭。测量结果在输出目录 `benchmark.json`/`benchmark.md`，并会被 `export`/`report` 纳入性能表。正式对照的整数混淆矩阵须逐位一致；浮点/计时差异必须在报告中如实给出，不能以 benchmark 代替正式终评。

**测速口径限制**：`benchmark eval` 每个模式都重建独立数据集/reader/transform、复位随机流并核对帧/分片身份后才比较耗时；它只测前向/分片路径，**不包含**正式 evaluator 的逐帧统计累加、场景/状态写盘、checkpoint 写入与导出，不能外推为端到端终评耗时。设备绑定：若 `CUDA_VISIBLE_DEVICES` 只暴露物理 GPU 1，脚本把请求的物理卡映射为进程内逻辑 `cuda:0`（`--gpu` 可为列表中的物理 id，或有效逻辑下标）；`CUDA_VISIBLE_DEVICES` 未设置时先绑定再初始化 CUDA。

## 6. 启动双 GPU 独立连续队列

建议在 `tmux` 会话中运行，防止 SSH 断线；若用 `nohup`，按下面方式后台启动并记录 PID。`run` 是前台 controller；它自己管理训练与终评子进程，**不会**调用或停止 `stage1_queue` 或任何外部任务。

```bash
mkdir -p "$RUN_ROOT"
cd "$PROJECT/full_training"

# 方式 A：tmux（推荐；断开后可 tmux attach -t gsrc 查看）
tmux new-session -d -s gsrc "cd '$PROJECT/full_training' && \
  PATHS='$PATHS' RUN_ROOT='$RUN_ROOT' HF_HOME='$HF_HOME' HF_HUB_CACHE='$HF_HUB_CACHE' \
  HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  python -B -m experiments.alignment.gsrc.controller run \
    --paths '$PATHS' --run-root '$RUN_ROOT' --gpus 0,1 --eval-concurrency 1 ${BASE_ARGS[*]} \
    >> '$RUN_ROOT/controller.out' 2>&1"

# 方式 B：nohup 后台（不依赖 tmux）
# nohup env HF_HOME="$HF_HOME" HF_HUB_CACHE="$HF_HUB_CACHE" HF_HUB_OFFLINE=1 \
#   NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
#   OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
#   python -B -m experiments.alignment.gsrc.controller run \
#     --paths "$PATHS" --run-root "$RUN_ROOT" --gpus 0,1 --eval-concurrency 1 "${BASE_ARGS[@]}" \
#     >> "$RUN_ROOT/controller.out" 2>&1 &
# echo $! > "$RUN_ROOT/controller.pid"

# 观察 controller 输出（训练/终评详细日志在每个节点自己的 logs/*.log）
sleep 5
tail -n 40 "$RUN_ROOT/controller.out"
```

说明：

- **单卡连续队列**：把两处 `--gpus 0,1` 改成 `--gpus 0`（或 `1`）；`--eval-concurrency 1` 可保留（单卡训练与终评不会同时抢同一卡）。双卡时训练可同时占两卡，终评默认同一时刻只跑一个 I/O 型作业，另一卡可继续训练；只剩终评时另一卡有意空闲。
- 若 `BASE_ARGS` 非空，tmux 的 `${BASE_ARGS[*]}` 会展开为 `--baseline-run <path>`；若为空则无参数。方式 B 取消注释时同理。
- `controller run` 会在需要时为训练 run 写缺失配置（`$RUN_ROOT/configs/`）；已有配置若协议哈希一致会被保留（不会因 `code_commit` 不同而阻断恢复），哈希不一致会报错并保留现场。
- 不要同时再启动第二个 GSRC controller；若 `run` 提示已有 controller 持锁，用 `status` 查看，不要重复启动。

## 7. 状态、日志与健康检查

```bash
# 人类可读摘要（每节点状态/进度/错误类别/恢复次数/日志路径）；可随时重复
python -B -m experiments.alignment.gsrc.controller status --run-root "$RUN_ROOT"

# 机器可读 JSON（脚本/监控用）
python -B -m experiments.alignment.gsrc.controller status --run-root "$RUN_ROOT" --json

# 主要状态文件
ls -la "$RUN_ROOT" | sed -n '1,40p'
# queue_state.json        队列状态（controller 写入；勿手工改）
# queue_summary.csv       每节点一行摘要
# queue_events.jsonl      事件流（暂停/恢复/重试/失败等）
# health/                 健康快照（若已生成）
# logs/                   每个节点的 stdout/stderr 日志
# receipts/               节点完成/失败回执（轻量）
# results_manifest.json   export 生成的结果清单

tail -f "$RUN_ROOT/logs/"train_GSRC-D5-s1.log    # 示例；实际文件名以 status 输出的 log_path 为准
tail -f "$RUN_ROOT/controller.out"
```

退出码 `0` 只表示 controller 正常结束/暂停；**是否完成**必须看 `status` 与节点回执/训练 `completion.json`、`eval/<role>/tta1/<condition>/fused/summary.json` 等。训练完成核对 50 轮、best/last、`epochs.csv`、场景混淆与身份哈希；终评完成核对三头 `status=completed` 与身份摘要。任何缺失/不匹配都会使节点保持未完成或 `repair_needed`，不会用 exit code 0 冒充完成。

## 8. 暂停、继续与机器重启后恢复

### 8.1 暂停派发（不杀正在运行的训练/终评）

```bash
python -B -m experiments.alignment.gsrc.controller pause --run-root "$RUN_ROOT"
```

- 只写 `<RUN_ROOT>/dispatch.pause`；正在运行的训练/终评**继续完成**并持续被监控/记录；controller 不再派发新作业，等当前子进程都结束后退出为 `paused`。
- 想立即确认：`tail -n 20 "$RUN_ROOT/controller.out"` 或 `controller status`。**不要**用 `kill -9` 中断训练；若必须终止单个进程，由用户明确操作并保留现场，再用 `retry`/`resume` 处理。

### 8.2 继续（controller 还在运行时）

```bash
python -B -m experiments.alignment.gsrc.controller resume --run-root "$RUN_ROOT"
```

若 controller 仍持锁，此命令仅清除暂停标志并返回，现有 controller 在下一轮询继续派发；若 controller 已退出（锁空闲），它会直接在当前终端前台拉起 controller（需要完整参数，见下）。

### 8.3 继续/重启（controller 已退出、SSH/机器重启后）

```bash
# 后台重新拉起同一 RUN_ROOT 的 controller；它会读取 queue_state.json，
# 对已有 model_resume.pth 的训练节点走 --resume，对已有有效分片/终评状态的节点续评，
# 已完成且回执校验通过的节点跳过。
cd "$PROJECT/full_training"
nohup env HF_HOME="$HF_HOME" HF_HUB_CACHE="$HF_HUB_CACHE" HF_HUB_OFFLINE=1 \
  NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  python -B -m experiments.alignment.gsrc.controller resume \
    --paths "$PATHS" --run-root "$RUN_ROOT" --gpus 0,1 --eval-concurrency 1 "${BASE_ARGS[@]}" \
    >> "$RUN_ROOT/controller.out" 2>&1 &
echo $! > "$RUN_ROOT/controller.pid"
tail -n 30 "$RUN_ROOT/controller.out"
```

- 机器重启/断电不会自动拉起队列；必须由你执行上面的 `resume`（或重新 `run`）。同一代码提交、同一 `PATHS`、同一 `RUN_ROOT` 才保证身份哈希一致；若代码/配置变化导致协议哈希不同，队列会拒绝并保留现场，不会静默覆盖。
- 若某节点在 `queue_state.json` 中为 `repair_needed`（例如既有输出目录但无恢复权重/无完整回执，或身份不一致），`resume` 不会覆盖它；先按 `status`/日志检查，必要时用 §9 的 `retry`（可能被拒绝以保护既有输出），或换新的 `RUN_ROOT` 重跑。

## 9. 人工重试失败/中断节点

```bash
# 先用只读 status 查看哪些节点失败/中断及 failure_kind；retry 本身会修改队列状态，
# 不是预览命令（即使带 --json 也会真实重排）。
python -B -m experiments.alignment.gsrc.controller status --run-root "$RUN_ROOT"

# 只重排指定节点（可重复 --node；节点 id 以 status/plan 输出为准，例如 train:GSRC-F9-s1）
python -B -m experiments.alignment.gsrc.controller retry --run-root "$RUN_ROOT" --node "train:GSRC-F9-s1"

# 重排所有可重排的失败/中断节点
python -B -m experiments.alignment.gsrc.controller retry --run-root "$RUN_ROOT"
```

- `retry` 仅在 controller 未运行（无锁）时安全使用；若 controller 正在运行，先 `pause` 并等它退出，或让 controller 自己的自动重试（若启用）处理，不要并发改状态。
- 保留节点历史、日志、训练/终评产物与恢复权重；已有输出但既不能 resume 也不完整时会保持 `repair_needed` 并拒绝盲目重跑。训练中断后若存在 `model/model_resume.pth` 会以 `--resume` 重排；终评若存在 `_eval_state` 有效分片会续评。
- 重排后重新执行 §6 的 `run`/`resume` 命令拉起队列（若 controller 已退出）。

## 10. 导出结果、统一报表与 GSRC-Probe

### 10.1 导出 + 报表

```bash
# 刷新轻量回执并写 results_manifest.json（只读扫描 run_root + 写结果清单/可选副本）
python -B -m experiments.alignment.gsrc.controller export --run-root "$RUN_ROOT"

# 导出后生成统一 CSV/JSON/Markdown 到 $RUN_ROOT/reports/unified/
python -B -m experiments.alignment.gsrc.controller report \
  --run-root "$RUN_ROOT" --out "$RUN_ROOT/reports/unified"

ls -la "$RUN_ROOT/reports/unified" | sed -n '1,60p'
# 预期包括：runs.csv, eval_matrix.csv, research_effects.csv, class_effects.csv,
# regions.csv, strata.csv, special_scenes.csv, pairs_transitions.csv,
# mechanism_training.csv/first_updates/summary, performance.csv, unified_report.md,
# analysis_summary.json 等（以实际生成文件为准）。
```

也可直接调用分析模块（等价）：`python -B -m experiments.alignment.gsrc.analysis --run-root "$RUN_ROOT" --results-manifest "$RUN_ROOT/results_manifest.json" --out "$RUN_ROOT/reports/unified"`。未完成的 run/终评/probe 在报表中明确标 `pending`/缺失，不会填造数字；E02 复用回执按基线来源单列，不与新训练混淆。

### 10.2 GSRC-Probe（不训练、不更新权重；输出到新的 probe 目录）

先跑本地/服务器自检（CPU，无数据/权重也可）：

```bash
python -B -m experiments.alignment.gsrc.probe --self-check
```

真实数据探针（示例：复用已完成的 D5-s1 权重；若权重尚不存在则跳过或换已有 B0/E02 权重；**`--out` 必须是新目录**，已有 `probe.json` 时拒绝覆盖）：

```bash
cd "$PROJECT/full_training"
CUDA_VISIBLE_DEVICES=0 python -B -m experiments.alignment.gsrc.probe \
  --paths "$PATHS" --config "$RUN_ROOT/configs/GSRC-D5-s1.json" \
  --weight "$RUN_ROOT/GSRC-D5-s1/model/model_last.pth" --weight-role last \
  --out "$RUN_ROOT/probes/GSRC-D5-s1" --gpu 0 \
  --limit 150 --ability-frames 150 --benchmark-warmup 50 --benchmark-frames 500 --dino-cache \
  > "$RUN_ROOT/probe_GSRC-D5-s1.out" 2>&1
```

- `--out "$RUN_ROOT/probes/<run_id>"` 放在 `run_root/probes/` 下，`controller export`/`report` 会自动发现 `probe.json` 与同目录 `pairs_active_vs_forced_center.json` / `pairs_active_vs_point_head.json`；重复运行请用新目录名（如 `probes/GSRC-D5-s1_r02`），不要覆盖旧证据。
- 缺权重/GPU/数据/RGB 兼容性时对应章节保持 `pending` 并写原因；B0/B0-J 的 GSRC 配对/反事实为 `not_applicable`。`--baseline-weight/--baseline-config` 仅作 B0 吞吐/显存参照，不伪造配对；`--allow-subset` 仅用于小样本探针并标记 `full_val_claim=false`，不可当正式全验证结论。
- probe 完成后重新执行 `controller export` 与 `controller report` 使统一报表纳入探针/配对/吞吐证据。

## 11. 单独运行某个训练/终评（调试；正式仍建议由队列统一调度）

从 `controller dry-run --run-id <ID>` 复制完整 `cmd`（含各卡环境变量与静态端口）。例如（GPU 0，单卡 12；确保卡空闲且没有同卡其他队列）：

```bash
cd "$PROJECT/full_training"
# 训练（输出目录必须是尚未存在的新目录；续训在原目录加 --resume；正式队列会自动判断）
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1 \
  torchrun --nnodes=1 --node_rank=0 --nproc_per_node=1 --master_addr=127.0.0.1 --master_port 29531 \
  experiments/alignment/gsrc/train.py --paths "$PATHS" \
  --config "$RUN_ROOT/configs/GSRC-D5-s1.json" --out "$RUN_ROOT/GSRC-D5-s1"

# 终评一个逻辑条件（--out 必须是 <run_dir>/eval；一次写三头；--head fused 是主头约定）
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1 \
  python -B experiments/alignment/gsrc/evaluate.py --paths "$PATHS" \
  --config "$RUN_ROOT/configs/GSRC-D5-s1.json" \
  --weight "$RUN_ROOT/GSRC-D5-s1/model/model_last.pth" --weight-role last \
  --out "$RUN_ROOT/GSRC-D5-s1/eval" --condition clean --tta 1 --gpu 0 --head fused
```

注意：单独训练/终评**绕过队列的 GPU 锁与节点状态**；只在调试或队列未运行时执行。不要手工用不完整权重/非计划 TTA 写正式回执；`--weight-role` 必填且必须与权重 payload 角色一致。`--force-lambda-zero` 仅用于 GSRC 启用的消融/probe，不是正式矩阵条件；`--skip-vision` 仅 `none` 条件。终评默认开启 `--resume`；要强制重算一个已完成条件，先确认身份/产物并换新 run 或按 `evaluate.py --no-resume` 语义谨慎处理，不要删除旧记录。

**反事实/消融隔离**：`--force-lambda-zero` 必须写到 `<run_dir>/counterfactual/forced_lambda_zero/eval`（不能写正式 `<run_dir>/eval`）；不带该开关也不能写反事实目录。`fused` 正式验收会逐头核对 `forced_lambda_zero=false`、`skipped_vision=false`、权重/协议/角色/条件/帧数；任一旧消融或 skip-vision 回执留在正式目录都会被拒绝，不能计为正式成绩。归一化 `--skip-vision` 只用于 `none` 且同样按开关字段验收。

## 12. 失败排查速查

| 现象 | 处理 |
|---|---|
| `preflight` 报 `HF_HOME`/`HF_HUB_CACHE` 不匹配或 DINO 缓存缺失 | 按 §1 重新 export，确认 `paths.local.json` 的 `hf_cache`；缓存准备按既有 DITR 文档，不在训练中自动下载 |
| 计划一直显示某卡 busy | 队列在等该卡释放或把可改派作业放到另一卡；不打断他人任务。`status`/`controller.out` 看等待原因 |
| controller 提示锁被占用 | 已有 controller 在运行；用 `status` 查看，不要重复启动；`pause` 后再观察其退出 |
| 训练中途失败/被中断 | `status` 看 `failure_kind`；有 `model/model_resume.pth` 且输出完整时 `retry --node ...` 后重新 `resume`；不要删除目录或手工改权重 |
| 终评中断 | 保持 `eval/`；`retry --node <eval-node>` 后 `resume`；已有有效 `_eval_state` 分片会续评；损坏分片会从第一个坏块重算并保留记录 |
| `repair_needed` / 已有输出但拒绝重跑 | 不要强行删旧输出；检查身份/回执/权重是否匹配。确需重跑时由用户决定换新 `RUN_ROOT`，保留旧目录作为证据 |
| `retry` 提示 controller 运行中 | 先 `pause` 等 controller 退出，或等待它完成当前派发；不要并发写队列状态 |
| 机器重启后队列没动 | 不会自动重启；执行 §8.3 `resume`（同 run_root/同代码/同 paths） |
| 报表某个数字是 pending | 对应 run/权重/条件/probe 尚未产出完整回执；先 `status`/`export` 检查，不填造、不把计划估计当结果 |
| 退出码 0 但训练未完成 | 以 `status`/回执/`completion.json`/三头 summary 为准；exit 0 不是完成证明 |

## 13. 服务器首次运行建议顺序（最短路径）

```bash
# 0) 按 §1 设置 PROJECT/PATHS/RUN_ROOT/HF_*；确认在正确分支/提交且工作树无意外改动
# 1) 只读计划（观察 E02 状态与卡分配）
# 2) 预检（写入 preflight.json）
# 3) 生成配置（只写 configs）
# 4) 启动后台队列（先用 tmux/nohup；观察 controller.out 与 logs/）
# 5) 训练/终评跑起来后，按需打 benchmark/probe；全部完成后 export + report
```

对应命令依次为 §2、§3、§4、§6，之后 §7 监控、§8 暂停/恢复、§9 重试、§10 导出/探针/报表、§5 基准。正式矩阵的完成判据是：10 个 run 的训练回执（或 B0-s1 经校验的 E02 复用回执）与 124 个逻辑终评三头齐全并通过身份/完成校验；任何缺失都应在 `status` 与 `unified_report.md` 中显式可见。

## 14. 本地（无 GPU）自检命令

在本地检出目录 `full_training/` 下（Windows/Linux 均可；Windows 本机若 C 盘空间紧张，把 `TEMP/TMP/TMPDIR` 与 pytest `--basetemp` 指向 D 盘临时目录）：

```bash
cd full_training
python -B -m experiments.alignment.gsrc.smoke                 # 纯 CPU 模型/几何/深度/首步/MidKey 自检
python -B experiments/alignment/gsrc/train.py --self-check --config <生成的 GSRC-*.json>
python -B -m experiments.alignment.gsrc.evaluate --self-check
python -B -m experiments.alignment.gsrc.probe --self-check
python -m pytest experiments/alignment/gsrc/tests -q -p no:cacheprovider
```

本地测试只证明 CPU/合成/假驱动逻辑；不能替代服务器的真实 pointcept/DINOv2/数据/GPU/权重/6019 帧终评。服务器上建议先运行：

```bash
python -B -m experiments.alignment.gsrc.evaluate --self-check    # CPU 自检；不读真实数据
CUDA_VISIBLE_DEVICES=0 python -B -m experiments.alignment.gsrc.evaluate \
  --paths "$PATHS" --config "$RUN_ROOT/configs/GSRC-D5-s1.json" \
  --weight "$RUN_ROOT/GSRC-D5-s1/model/model_last.pth" --weight-role last \
  --out "$RUN_ROOT/GSRC-D5-s1/eval" --condition clean --tta 1 --gpu 0 --head fused --allow-subset
```

（`--allow-subset` 只用于调试/小样本自检，输出标记为子集，不进入正式 124 计数；正式矩阵不要加。）
