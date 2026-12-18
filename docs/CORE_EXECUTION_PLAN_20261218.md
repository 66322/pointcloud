# 服务器主实验 · 2026-12-18

默认执行 **5 次完整训练和 7 个评测任务**。点云和图像各比较一对完整系统。对应实验在同一批点上比较修正前后。融合复用两份已训满 50 轮的最佳权重。每个任务只用一张卡，单卡按队列串行执行，两张空闲卡可并行启动 P0′ 和 RGB 原块。计划依据见[中断批次记录](../records/analyses/experiment_adjustment_20261218.md)。

| 方向 | 实际执行 | 支持或削弱假设的证据 |
|---|---|---|
| 点云 | `_ptv3_base` 对 `full_point_model --ablation full`，各 50 轮，单卡 batch 12，seed 28024989。两组普通验证选模，原始点单次终评为主，十组 TTA 分列 | 组合包含局部/全局编码、父子解码、整束稀疏、回填与格内均衡损失。比较 P0′ 和整网 `origin_head_on`，看边界、远距与细类别是否同向。直接读取同权重 `origin_head_off` 估计回填头的推理影响。若只改善代表点，不能声称原始点恢复更好。 |
| 图像 | `_rgb_base` 对 `rgb_feature_variants --variant semantic_detail`，各 50 轮，batch 12，seed 24549500。同冻结 DINO、同分类头初值、同投影点和增强。按稀疏 mIoU 选模并在正常输入终评 | 比较末层原块与多层特征低通、局部差分和门控组合。检查有效像素数、逐类变化、门控和增量。增量长期接近零时先查梯度。仅有整体提升不能归因于分频、频率注入位置或抗模糊能力。 |
| 对应 | `learned_matching local`，40 轮，batch 4，seed 20261101。按拟合后截断像素误差选模，验证与未见扰动分列 | 同一批参考点比较 `input / pointwise / fitted`。拒绝和越界按 64 px 记入总体误差。若只改善已接受点，或正常标定误修增加，不能认定总体对应改善。 |
| 融合 | 读取 `december_full_01` 的 D0 和 F0 `masked_max_valid_rows`，各一次评测任务，任务内分别跑 `clean / only_front / none`，均为单次恒等变换 | 比较同条件 mIoU、逐类、距离、边界和从 clean 到缺相机的下降量。若 F0 只在缺失时改善，报告与正常精度的取舍。`none` 仍执行图像编码。当前 F0 多了越界过滤，结果标为旧权重在当前实现下的重评，不能冒充新掩码重训成绩。 |

历史训练期普通验证 D0 为 82.1094，F0 为 81.6657，相差 −0.4438 个百分点。两组已各训练 50 轮，回执中的训练用时约 46.7 和 47.7 小时，按原始秒数合计 94.3 单卡小时。历史回执仅记载路径，服务器上的权重是否仍存在由 `plan` 检查。缺权重只阻塞相应评测。yaw、translation、visibility、multicam 已有各 6,019 帧回执，不重复执行。timesync 等补齐前帧位姿和 tracking 数据后再评。

## 服务器执行

在已激活训练环境的 Bash 终端执行。可从 `/home/jovyan/zzx` 或其他目录开始。上批的实际代码目录为 `pointcloud/runs/checkouts/full-training`，配置见上批 `job_records/D0/batch_status.json` 的 `--paths`。下方命令从远端 `codex` 创建独立工作树，不在上传记录的分支上拉取合并。重复执行将复用这次检出，恢复训练时保持同一 `BATCH`。

```bash
project=/home/jovyan/zzx/pointcloud
repo="$project"
if [ ! -e "$repo/.git" ]; then repo="$project/runs/checkouts/full-training"; fi
checkout="$project/runs/checkouts/core-20261218"
export BATCH="$project/runs/full_training/20261218_core"
export FUSION_FROM="$project/runs/full_training/december_full_01"
export PATHS="$FUSION_FROM/paths.effective.json"
if [ ! -f "$PATHS" ]; then PATHS="$project/runs/full_training/server_paths.json"; fi
export GPUS=0
runner="$checkout/full_training/scripts/run_core_batch.sh"

(
  set -eu
  if [ ! -e "$checkout/.git" ]; then
    git -C "$repo" fetch --no-tags --refmap= origin refs/heads/codex
    git -C "$repo" worktree add --detach "$checkout" FETCH_HEAD
  fi
  git -C "$checkout" log -1 --oneline
  test -f "$PATHS" || { echo "找不到配置 $PATHS，请指定已有配置的绝对路径"; exit 1; }
  bash "$runner" plan
  nvidia-smi -i 0,1
)
```

`--refmap=` 让本次抓取跳过默认的远程跟踪引用映射。即使本机保留了 `origin/codex/research-model-dev-r02`，也可以从这次抓取的 `FETCH_HEAD` 创建工作树，无需删除旧引用。

确认输出包含 `jobs=12`，核对 `missing=`。缺资源的任务会阻塞，`plan` 仍可能成功退出。若配置另有位置，设置 `export PATHS=/实际路径/paths.local.json` 后重跑 `bash "$runner" plan`，字段见[配置示例](../configs/paths.server.example.json)。查看显存、利用率和进程，确认 GPU 0 空闲可用。若 GPU 0 和 1 均可用，可在启动前执行 `export GPUS="0 1"`。

在同一终端执行下面一段。预检通过后才会启动后台调度器。启动后用 `tail -n 30 "$BATCH/nohup.log"` 查看日志。

```bash
(
  set -eu
  bash "$runner" preflight
  mkdir -p "$BATCH"
  nohup bash "$runner" run >>"$BATCH/nohup.log" 2>&1 </dev/null &
  echo "调度器 PID=$!"
)
```

`plan` 只列任务、依赖和缺失资源。`preflight` 用第一张指定卡调用正式训练所用的冻结编码器，离线读取权重，检查一次前向及 27×48 个空间 token。两组历史融合补评不需要再训练。若另行重训 D0/F0，两张空闲卡上可手动执行 `bash scripts/run_ditr_d0.sh probe-pair 12` 核实真实上游与显存。`run` 不会自动执行这些预检。完整历史队列仍在 `launch_batch.py --profile all`，直接调用该脚本时需显式写 `--profile core` 才是本页范围。

```bash
# 查看与汇总使用同一 BATCH
bash "$runner" status
bash "$runner" collect

# 可选分组执行，通配符须保留引号以包含关联评测
bash "$runner" run 'point-*'
bash "$runner" run 'rgb-*' 'matching-*'
bash "$runner" run 'D0-*' 'F0-*'
```

同一批次一次只启一个调度器。已完成任务跳过，缺失资源补齐后可重跑 `run`。服务器重启后确认原进程已退出，过期的 running 标记在下一次 run 时按心跳识别为 interrupted，默认 60 分钟，可设置 `STALE_AFTER_MINUTES`。中断训练存在同目录 `model/model_resume.pth` 才能续训。失败项看 `job_records/<任务>/batch.log`，不会自动重试。无可用断点且已存在输出时，保留原目录，换新批次仅跑需要的那组。

## RGB 启动失败后的补跑

`codex@e72cfa6` 的预检只覆盖编码器。训练写配置时的 `NameError: name 'offline_env' is not defined` 会影响原块与 `semantic_detail`。更新检出后，在原终端保留原 `BATCH` 和 `runner`，执行一次下方命令。现有调度器可以继续运行。已经执行中的 Python 进程保持原版本，后续新启动的 RGB 进程从更新后的检出加载代码。

```bash
export GPUS=0
nohup bash "$runner" retry-rgb >>"$BATCH/retry-rgb.log" 2>&1 </dev/null &
echo "补跑等待进程 PID=$!"
tail -n 20 "$BATCH/retry-rgb.log"
```

`[wait]` 表示等待原批次的 `.launch.lock`，期间不占卡。原调度器退出后，脚本检查两个训练目录的 `status.json`，只选择上述错误且没有 `first_step.json` 和 `model/` 的任务，连同其评测写入 `${BATCH}_rgb_retry`。仅原块失败时应看到 `jobs=2`，同样的错误影响两组时为 4。原批次保留 failed 和 blocked。补跑开始后，使用下方命令查看状态和收集结果。

```bash
PATHS="$BATCH/paths.effective.json" BATCH="${BATCH}_rgb_retry" bash "$runner" status 'rgb-*'
BATCH="${BATCH}_rgb_retry" bash "$runner" collect
```

## 结果与后续判断

- 训练记录在 `$BATCH/<训练名>/`。用 `epochs.csv`、`trajectory.jsonl`、`first_step.json` 和 `summary.json` 对照 loss、实际 LR、梯度范数、更新次数、AMP、峰值显存及耗时。吞吐按对应帧数与时间计算。RGB 记录分类头更新范数和组合支路门控、增量。模型只保留必要的最佳权重与中断断点。
- `collect` 写 `core_results.csv` 和 `core_results.json`。训练最佳分与终评分列，三种相机条件、点云 TTA 和匹配扰动分别成行。RGB 用 `sparse_miou`，匹配用像素误差，均不能与三维 mIoU 混排。逐类和分层看各行指向的原始回执。空值代表未记录或尚未完成。
- 只比较整套方案时允许同时改变多个因素。若需要解释一项关键结果，优先用同权重读数或补一个最有信息量的完整对照。点云按现象选一次去除组件，图像可加同层等容量无分频对照，融合只有要区分池化与注入时才做[严格 2×2](EXPERIMENT_EXECUTION_PLAN_20261218.md)。历史 `masked_max` 仅供回溯。教师学生、复杂频率、退化增强及论文复现保留为扩展。短训仅用于观察训练过程。
