# 两张服务器卡启动完整实验

代码同步使用 `codex20261213`。旧训练、权重和数据继续用已登记的路径。命令只在 `/home/jovyan/zzx/pointcloud/runs/` 下新建工作副本、配置与运行记录。

```bash
project=/home/jovyan/zzx/pointcloud
checkout="$project/runs/checkouts/full-training"
mkdir -p "$project/runs/checkouts" "$project/runs/full_training" "$project/runs/tmp"
git -C "$project" fetch origin refs/heads/codex20261213:refs/remotes/origin/codex20261213
if [ ! -e "$checkout/.git" ]; then
  git -C "$project" worktree add --detach "$checkout" origin/codex20261213
else
  git -C "$checkout" merge --ff-only origin/codex20261213
fi
cd "$checkout/full_training"
git log -1 --oneline

batch="$project/runs/full_training/december_full_01"
paths="$project/runs/full_training/server_paths.json"
if [ ! -f "$paths" ]; then
  cp "$checkout/configs/paths.server.example.json" "$paths"
fi
export TMPDIR="$project/runs/tmp"
export HF_HOME=/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_OFFLINE=1
python scripts/launch_batch.py plan --batch "$batch" --paths "$paths"
```

若服务器已有 `configs/paths.local.json`，创建 `server_paths.json` 时优先复用那份路径。补入的资源路径使用绝对路径。已有同协议训练时用 `--skip` 保留历史产物。

`plan` 显示每项卡数、缺少的资源键和产物依赖。带 `--include` 时可按名称选择，支持如 `'D0*'` 的通配符。默认调度所有可运行项。核对两张物理卡空闲后用 `nohup` 启动。

```bash
nvidia-smi
mkdir -p "$batch"
nohup python -u scripts/launch_batch.py run --batch "$batch" --paths "$paths" --gpus 0 1 \
  >> "$batch/nohup.log" 2>&1 </dev/null &
printf 'queue PID=%s\n' "$!"
```

公开资源在现有 `download_dinov2g` 会话中另开一个窗口。下载程序使用 CPU，写到项目的 `external/` 和 `data/`，把可用资源填入 `server_paths.json`。窗口内的命令可重复执行，使用已有的已核对文件。若需要 SemanticSTF，保留 `--semanticstf`，会下载作者公开的约 7 GB 压缩包，仅解出本实验所需验证集及标定。安装环境、预处理、需账号的下载由各作者入口处理。[SemanticSTF 下载页](https://huggingface.co/datasets/AR-X/SemanticSTF/blob/main/SemanticSTF.zip)

```bash
server_python=$(command -v python)
asset_log="$project/runs/full_training/assets_download.log"
tmux new-window -d -t download_dinov2g: -n pointcloud_assets -c "$PWD" \
  "CUDA_VISIBLE_DEVICES='' '$server_python' -u scripts/prepare_batch_assets.py --project '$project' --paths '$paths' --semanticstf 2>&1 | tee -a '$asset_log'; exec bash"
```

OpenDataLab 的 nuScenes-C 可按 Robo3D 的数据准备页在该会话中下载。SemanticKITTI 的点云、标定和标签可从官网入口取得。RangeViM 的原始 TinyViM 预训练文件若仍不可访问，作者发布的整网权重可通过仓库模型库取得，继续保持两种权重用途独立。[Robo3D nuScenes-C](https://github.com/worldbench/Robo3D/blob/main/docs/DATA_PREPARE.md#nuscenes-c)、[SemanticKITTI 下载](https://semantic-kitti.org/dataset.html#download)、[RangeViM 模型库](https://github.com/winprn/rangevim)

只启动已做过真实训练探测的两条基线时，在同一启动命令后附 `--include D0 D0-eval D0-eval-single F0-masked_max_valid_rows F0-masked_max_valid_rows-eval`。D0 和 F0 各占一张卡并按正式 50 轮开始。作者 DINOv2 正式缓存已由服务器返回 `DINO ready 1024`。同一批次的后续 `run` 会沿用已完成记录。运行日志在 `<批次>/job_records/<任务>/batch.log`，实验配置、逐轮指标、权重和评测在对应实验目录。当前批次运行时，另一个终端可执行 `status` 查看结果。

`D0-eval` 做六路正常输入的十组 TTA，用于论文复现表。`D0-eval-single` 读取同一最佳权重，在六路、仅前视、无图三条件下做单次原始点评测，用于与 F0 和 F 同口径对比。结果分别写入 `D0/eval/` 和 `D0/eval_single/`。用旧版调度器完成训练的批次，可更新代码后通过 `--include D0-eval-single` 只补单次评测。

新增复现需要补充真实资源路径，使用 `server_paths.json` 键或同名环境变量。外部论文共享的环境和数据仍走各自官方协议。

| 任务 | 需在本机核对并填写的资源 |
|---|---|
| 大图与 A01 | `l2_control_weight` 指向历史 EXP-L2 control 的末轮权重。A01 还需 `anyup_repo`、`anyup_commit`、`anyup_paper_weight` |
| 跨库 / 冻结修正 | `t0_weight`；跨库再填 `semantickitti_root` 或 `semanticstf_root`。已有 `t3_weight` 可直接用，否则等待同批次 T3 训练 |
| LitePT | `LITEPT_REPO`、`LITEPT_DATA`，作者复评再填 `LITEPT_AUTHOR_WEIGHT`。先核对服务器 `litept_repro` 中已有实验 |
| Volt | `VOLT_REPO`、`VOLT_DATA`、`VOLT_TEACHER_WEIGHT`，作者复评再填 `VOLT_AUTHOR_WEIGHT` |
| PointCNN++ | `R03_POINTELLIGENCE_DIR`、`R03_NUSCENES_PROCESSED`、`R03_PYTHON`。如使用作者权重，再填 `R03_WEIGHTS_DIR` |
| VaViT | `R04_VAVIT_DIR`、`NUSCENES_RAW`，作者复评再填 `R04_AUTHOR_RUN_DIR` |
| RangeViM | `RANGEVIM_REPO`、`NUSCENES_RAW`、`TINYVIM_WEIGHT`、`R05_PYTHON`，作者复评填 `RANGEVIM_AUTHOR_WEIGHT` |
| GeoID | `GEOID_REPO`、`NUSCENES_RAW`、`R06_PYTHON`、`GEOID_SOURCE_CONFIG`。适应另需 `NUSCENES_C` 和 `GEOID_ADAPT_CONFIG`，适应配置指向实际源训练权重 |
| Utonia | `POINTCEPT_ROOT`、`UTONIA_WEIGHT`，作者仓库 `data/nuscenes` 指向正确预处理，或通过 `UTONIA_DATA` 显式传入 |
| VINO | `VINO_REPO`、`VINO_DATA`、`VINO_WEIGHTS_DIR`。核对 Stage 1 和 Stage 2 权重版本 |

队列在分配 GPU 之前检查资源配置和文件是否存在。缺资源的任务记为 `blocked`，在 `batch_status.json` 的 `missing` 字段记录具体文件或配置键。依赖它的评测也记为 `blocked`，调度继续从剩余任务中选能运行的实验。VINO 的两个阶段分别按自己的权重判断。补齐资源后用同一批次再次 `run`，此前缺资源的任务重新检查，已完成的任务继续复用。若训练已产生恢复权重，复用该实验独立入口的 `resume` 命令，把该次训练继续跑完。已有同协议结果通过 `--skip` 略过对应训练与重复评测。
