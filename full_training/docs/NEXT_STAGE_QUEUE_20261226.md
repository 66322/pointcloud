# 下一阶段实验队列（2026-12-26）

本文件解释 [`configs/training/next_stage_queue_20261226.json`](../../configs/training/next_stage_queue_20261226.json)。现在有连续调度入口 `python -m experiments.v3.next_stage_queue run`。它先在 CPU 上核对 `paths.local.json`、E02 断点、DINOv2 实体权重和 E02 冻结提交，再按依赖自动下发正式训练与评测。服务器运行根目录使用新的 `/home/jovyan/zzx/pointcloud/runs/next_stage_20261226_r02`，不覆盖此前失败的 `r01`，也不复用旧 `stage1_queue` 和 `continuation_queue`。网络结构、损失和手动命令见[下一阶段具体实验方案](NEXT_STAGE_DETAILED_PLAN_20261227.md)。


## 连续自动执行

服务器只需要启动一次连续入口。它会在同一个进程里完成以下动作。

1. 对可以提前检查的任务做快速检查。这个步骤不训练，不占用长时间 GPU。
2. 运行 E02 恢复和精简终评。
3. 一个任务正常结束后，立即寻找下一个依赖已经满足的任务。
4. 一个任务退出码非零时，保存失败原因和日志，然后继续执行不依赖它的任务。
5. 如果后续任务必须使用失败任务的权重，就标记为 `blocked_dependency`，不会拿不存在的结果继续跑。
6. N1、N2、N3 的实现文件出现后，队列才运行各自的 `--self-check`，通过后自动进入正式训练。

推荐在服务器后台启动。`--watch` 表示暂时没有可运行任务时继续等待，不需要用户一直查看终端。

```bash
cd /home/jovyan/zzx/pointcloud/full_training
export ENV=/home/jovyan/miniconda3/envs/pointcept-torch2.5.0-cu12.4
export PATHS=/home/jovyan/zzx/pointcloud/configs/paths.local.json
mkdir -p /home/jovyan/zzx/pointcloud/runs/next_stage_20261226_r02
nohup "$ENV/bin/python" -u -m experiments.v3.next_stage_queue run \
  --queue-file /home/jovyan/zzx/pointcloud/configs/training/next_stage_queue_20261226.json \
  --run-root /home/jovyan/zzx/pointcloud/runs/next_stage_20261226_r02 \
  --paths "$PATHS" --python "$ENV/bin/python" --gpu 0 --watch --poll-seconds 60 \
  > /home/jovyan/zzx/pointcloud/runs/next_stage_20261226_r02/queue.log 2>&1 &
echo $! > /home/jovyan/zzx/pointcloud/runs/next_stage_20261226_r02/queue.pid
```

队列会把启动时的 Python 放到子任务 `PATH` 最前面，并用非登录 shell 执行子命令，避免服务器 `.bashrc` 把任务切回 base conda。`paths.local.json` 中的 `hf_cache` 也会自动传给 `HF_HOME` 和 `HF_HUB_CACHE`。DINOv2 预检会调用原来 stage-1 队列使用的离线缓存检查，只有发现真实权重文件才允许 E02 进入 GPU。E02 训练和它的精简终评会从登记的 `84390cb6ac9500e3cc4e03c7f56032135e3152bf` 生成队列运行目录下的独立代码归档，再从归档运行，不会因为队列所在分支较新而静默使用修改后的 E02 文件。这里不能再使用裸的 `python` 或 `torchrun` 启动队列。

查看状态时不需要停止队列。

```bash
cd /home/jovyan/zzx/pointcloud/full_training
"$ENV/bin/python" -m experiments.v3.next_stage_queue status \
  --queue-file /home/jovyan/zzx/pointcloud/configs/training/next_stage_queue_20261226.json \
  --run-root /home/jovyan/zzx/pointcloud/runs/next_stage_20261226_r02
```

每项任务的正式日志在 `queue_logs/<任务编号>.run.log`，快速检查日志在同目录的 `*.preflight.log` 或 `*.smoke.log`。DINOv2、路径和断点检查也会写入 `*.preflight.log`。检查失败时会写入状态，然后继续寻找下一个可运行任务。

## 队列顺序

| 顺序 | 任务 | 当前状态 | 说明 |
|---:|---|---|---|
| 1 | `E02-RESUME-50` | 可恢复 | 使用原代码、原配置、原目录和 `model_resume.pth` 从第 38 轮恢复到第 50 轮 |
| 2 | `E02-BEST-CLEAN-TTA1` | 等待第 1 项 | 只评最佳权重、正常六路、单次预测，输出 `fused`、`point_head`、`closed_vision` 回执 |
| 3 | `R01-LITEPT-AUTHOR-EVAL` | 等待预检 | 先核对 LitePT 环境、作者权重和数据，再做作者权重复评 |
| 4 | `R01-LITEPT-SELFTRAIN` | 等待预检 | LitePT-S 完整 50 轮自训，不能用短训代替 |
| 5 | `R08-VINO-FOUR-STAGES` | 等待预检 | E02 精简终评后即可独立预检，两个发布阶段分别做 LIN 和 FT，共四个阶段 |
| 6 | `R07-UTONIA-COLOUR-NOCOLOUR` | 等待预检 | E02 精简终评后即可独立预检，LIN、DEC、FT 各做有颜色和无颜色版本 |
| 7 | `DITR-LITEPT-INTEGRATION`（N1） | 待实现 | 只替换 LitePT-S 点云骨干，加入四个局部邻域适配器，保留原四层融合 |
| 8 | `DITR-POINT-TO-REGION`（N2） | 待实现 | 多候选点对区域搜索、几何遮挡软判断、相机级与局部级选择、null拒绝和边界监督 |
| 9 | `TRAINING-ONLY-VISION-TEACHER`（N3） | 待实现 | LitePT-S 训练期使用 DINOv2 和 SAM2 区域关系，推理期完全点云 |
| 10 | `VALIDATED-ABLATIONS` | 条件项 | 只有完整模型有效后，才拆关键改动并补第二随机种子 |

## E02 的恢复规则

E02 在 2026 年 12 月 26 日 23:49:42（北京时间）停止。最后完整完成第 38 轮，断点时间为 23:41:46。恢复必须满足以下条件：

1. 代码提交仍是 `84390cb6ac9500e3cc4e03c7f56032135e3152bf`。
2. 配置仍是 `E02_s1_f05a_v3_r01.json`。
3. 输出目录仍是原目录，不能另起目录冒充续训。
4. 命令显式带 `--resume`。
5. 训练完成后只执行队列登记的一项正式终评。旧六项评测不自动启动。

恢复完成后，在同一冻结代码目录执行下面这条评测命令。`evaluate.py` 会在同一项 `clean` 评测下写出 `fused`、`point_head` 和 `closed_vision` 三个头的回执。

```bash
python -B experiments/fusion/point_independent_correction/evaluate.py \
  --paths /home/jovyan/zzx/pointcloud/configs/paths.local.json \
  --config /home/jovyan/zzx/pointcloud/runs/v3_stage1_20261221_r02/configs/E02_s1_f05a_v3_r01.json \
  --weight /home/jovyan/zzx/pointcloud/runs/v3_stage1_20261221_r02/E02_s1_f05a_v3_r01/model/model_best.pth \
  --weight-role best \
  --out /home/jovyan/zzx/pointcloud/runs/v3_stage1_20261221_r02/E02_s1_f05a_v3_r01/eval \
  --condition clean --head fused --tta 1 --gpu 0
```

## 新实验的共同规则

- 探索第一轮允许把多个改进合并进完整模型，先回答整套方案是否有效。
- 只有出现有效结果，才把关键改动拆成消融实验，并决定是否增加第二随机种子。
- 论文复现先记录作者权重、作者协议和项目内统一评测，不能把不同阶段、不同输入和不同 TTA 混成一个分数。
- LitePT、VINO、Utonia 的任务在环境、权重、数据和单帧真实冒烟完成前保持 `blocked_preflight`，不会被队列误启动。
- `DITR-LITEPT-INTEGRATION`、`DITR-POINT-TO-REGION` 和 `TRAINING-ONLY-VISION-TEACHER` 目前只有研究登记，没有声称代码已经接通。

## 当前未做的事

没有在本次更新中启动新队列、恢复 E02、下载权重、修改服务器文件或改变旧实验回执。服务器启动仍由用户手动执行，实际命令和终态回执需要回传后再更新 `STATUS.md` 与 `EXPERIMENTS.md`。
