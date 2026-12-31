---
run_id: gemini_gpu0_next_stage_20261228_r02
observed_at: "2026-12-31T10:26:55+08:00"
latest_observed_at: "2026-12-31T15:12:32+08:00"
source: user_terminal_excerpt
latest_source: user_terminal_excerpt
code_branch: codex-next-stage-review-20261228
code_commit: "46c137077579e324c65b1db9ac1c21b4c6fab30a"
---

# GPU 0 实验记录 · LitePT、图像融合与相机失效

**上午 10:27 的旧回执**显示，两次纯点训练和一次图像融合训练已完成，S6_01 为 10/50 轮。[上午终端摘录](receipts/20261231_1026_CST_terminal.txt)保留了当时的 19 项状态、显卡读数和前 10 轮日志。

**下午最新回执**显示，Codex 补充队列已接管并从断点恢复 S6_01。它从第 15 轮恢复，已完成第 16/50 轮，当前最佳为第 16 轮、验证 mIoU **79.7510**。[下午终端摘录](receipts/20261231_1512_CST_supplement.txt)还记录了 E02+ 三次更新小批实测和 SAM2 单帧实测。下文把训练中看到的分数、启动探针和训练结束后正式评测分开。

## 已完成的三次训练

| 队列项 | 研究问题 | 训练 | 最佳权重单次终评 mIoU |
|---|---|---|---:|
| S2_01 · LitePT-S | 只给点云，用轻量解码器能分多准？ | 50/50，最佳第 42 轮 | 77.3807 |
| S2_02 · LitePT-S* | 加强从粗到细恢复点云细节的解码器后有何变化？ | 50/50，最佳第 42 轮 | 78.1991 |
| S3_01 · LitePT-S + DITR | 将 DITR 的 PTv3 换成 LitePT-S，在四层解码中接入图像，能否改善分割？ | 50/50，最佳第 49 轮 | 最佳权重 `clean/tta1` 终评 **81.5069**（mAcc 88.6656，OA 94.3791） |

两次纯点训练的终评相差 **0.8184 个百分点**，这次加强解码器的版本更高。分数来自 [12 月 30 日回传](../../analyses/s3_litept_ditr_base_progress_20261230.md)，属于项目实现。官方复现进度单列在下方。

S3_01 在[前 30 轮](../../analyses/s3_litept_ditr_base_progress_20261230.md)中最高为第 18 轮的 **80.9672**。完整训练的最佳轮为第 49 轮，最佳权重单次终评为 **81.5069**，比独立 S2_01 的 **77.3807** 高 **4.1262 个百分点**。同一权重的点云头终评为 **72.7260**，融合输出高 **8.7809 个百分点**。这两个比较使用不同实验的最佳权重或同一权重的两路输出，不能单独归因于某一个模块。

**如何判定 S3_01 已完成？** [任务配置](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/configs/training/gemini_gpu0_master_queue_20261227.json#L129-L139)指向 [50 轮配置](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/stage3_litept_region_ditr/configs/s3_litept_ditr_base_50ep.json)。[训练程序](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/runtime/trainer.py#L823-L850)会加载最佳权重做单次终评。[队列](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/gpu0_queue.py#L345-L415)会检查训练轮数、最佳权重文件和 `eval/clean` 下的状态、分数与混淆矩阵，要求 150 个场景、6,019 帧、150,248,550 个有效点。本次队列验收后的终评文件已归档到 [`records/server_uploads/gemini_gpu0_next_stage_20261228_r02/litept_50ep/S3_litept_ditr_base_50ep/`](../../server_uploads/gemini_gpu0_next_stage_20261228_r02/litept_50ep/S3_litept_ditr_base_50ep/)。

<a id="s6"></a>

## S6_01 在验证什么

**相机失灵时，模型还能靠点云分清物体吗？** [训练代码](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/runtime/fast_data.py#L467-L537)会模拟相机掉线、过暗、过曝、模糊等情况。[模型](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/stage5_6_expansions/models_stage6.py#L350-L465)先用点云给出判断，再按图像可靠程度决定修正幅度。训练时，另一个能看到正常图像的模型给点云分支提供参考。没有相机输入时，代码直接返回点云分支的预测。

- [配置](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/stage5_6_expansions/configs/e6_1_camera_failure_selfdistill_50ep.json)为单张 H800、每批 12 帧、种子 24549500、训练和验证各用 12 和 8 个加载进程。输出目录为 `$RUN/E6_1_camera_failure_50ep/`。
- 第 1 至 10 轮训练损失从 3.0082 降到 1.2030。上午回执中第 10 轮的 **78.7157** 是当时最高的[正常六路验证](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/runtime/trainer.py#L307-L352) mIoU。下午恢复后第 16 轮已达到 **79.7510**，成为当前最高。相机故障模拟只用于训练。按[队列命令](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/configs/training/gemini_gpu0_master_queue_20261227.json#L220-L233)，训练后先做正常终评，再依次评同一最佳权重仅有前相机和没有相机的表现。三组终评都待回传。
- 下午补充队列从 `model_resume.pth` 继续训练，日志显示从第 15 轮恢复并完成第 16 轮。第 16 轮 loss 为 1.0575，正常六路验证 mIoU 为 **79.7510**，成为当前最佳。该回执没有包含第 50 轮完成、最佳权重正式终评或仅前相机/零相机终评。
- **如何判断效果？** 比较三种输入下的全场 mIoU，记录少相机时掉了多少分。另按原始相机覆盖分有图像点和无图像点，检查各自的纠错与误改。一个点天然投不到相机，和一整帧相机故障，是两个不同的问题。仅凭正常六路分数，无法判断掉线时能保住多少精度。

### 时间和显存

第 6–10 轮平均每轮等数据 7.90 秒、训练计算 2,582.12 秒、验证 402.54 秒，共 **49.88 分钟**。上午 10:27 的“约在 2027 年 1 月 1 日 19:11 结束”只是当时的估计，下午恢复后不再作为当前 ETA。第 16 轮回执记录 data=214.0 秒、comp=2623.6 秒、val=471.3 秒，当前没有新的完整结束时间估计。

第 10 轮张量占用峰值为 41.84 GiB，PyTorch 保留的显存池峰值为 63.09 GiB。前 10 轮张量峰值在 41.11–43.39 GiB 之间，显存池峰值从 44.70 增至 63.09 GiB。[这两个峰值每轮重新统计](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/runtime/trainer.py#L615-L623)，出现时刻可能不同，不能相加。10:26:59 的整卡读数为 67,471 / 81,559 MiB，利用率 100%。后续观察显存池是否趋稳，现有读数不足以判断显存泄漏。

<a id="skips"></a>

## 原始队列的跳过记录与补充队列

| 队列项 | 状态 | 已知原因与排查位置 |
|---|---|---|
| S2_03 官方 LitePT、S2_04 VINO | 预检跳过 2 项 | 两个 `prepare` 命令均返回 1。先查各自的 `.preflight.log` |
| S2_05 Utonia | 执行失败 1 项 | 退出码 1，六个预期的 `metrics.csv` 均缺失。脚本遇错即退出，无法据此认定六组都启动过。查 `.run.log` 的首个错误 |
| PREP_08 | 预检跳过 1 项 | `paths.local.json` 未配置 `sam2_checkpoint`，轮廓缓存准备未完成 |
| S3_02、S3_03、S4_01、S4_02、S5_01、S5_02 | 依赖跳过 6 项 | S3_02、S4_01、S5_01、S5_02 直接依赖 PREP_08。S3_03 等 S3_02，S4_02 等 S4_01 |
| S6_02、S6_03、S6_04、S6_05 | 等待 4 项 | 依次研究多帧、俯视空间关系、少标注、固定前相机。[S6_04](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/configs/training/gemini_gpu0_master_queue_20261227.json#L261-L273) 将 1% 和 10% 两次训练串在一起，四个队列项共计划五次训练 |
| S7_01 | 等待 1 项 | 条件任务，[默认不启用](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/gpu0_queue.py#L475-L479)，暂不计入必跑训练 |

[12 月 23 日资源清单](../../server_uploads/resources/20261223/README.md)列过 LitePT、VINO、Utonia 的权重。三个任务的具体错误仍需查看日志，不能归因于 SAM2。调度器会继续执行独立任务，[沿用同一状态文件时会跳过已记为失败的任务](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/gpu0_queue.py#L469-L489)，补齐资源后仍需单独核对待补项目。

### 下午补充队列的最新状态

- 已复用并跳过重复训练：`S2_01`、`S2_02`、`S3_01`。
- 当前运行：`S6_01`，从断点恢复到第 16/50 轮。
- 四组 E02+ 均已加入补充队列，但下午回执只明确显示 `E02P_full_multiview_50ep` 的三次更新小批探针通过。其他三组没有单独的 GPU 探针回执，完整训练均未完成。回执中的 `origin_miou=2.5349` 只属于 `E02P_full_multiview_50ep` 的三次更新小批探针，不能当作实验成绩。
- SAM2 单帧加载和区域提取通过，生成 333 个区域。全量 28,130 帧轮廓缓存的 `manifest.json` 尚未核验，因此 S3_02、S3_03、S4、S5 相关任务仍不能写成已启动或已完成。
- S2_03、S2_04、S2_05、S6_02–S6_05 以及其他旧队列剩余任务的正式状态，以补充队列后续回执为准。上午 19 项队列的“3 完成、1 运行、5 等待、10 跳过”只保留为历史快照。

<a id="read"></a>

## 只读查询

下面的命令只读已生成的摘要与日志，不调用训练或评测程序。第一段取回 S3_01 的最终分数与两组逐点变化。

```bash
RUN=/home/jovyan/zzx/pointcloud/runs/gemini_gpu0_next_stage_20261228_r02
PY=/home/jovyan/miniconda3/envs/pointcept-torch2.5.0-cu12.4/bin/python
"$PY" - "$RUN/S3_litept_ditr_base_50ep" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
c = json.loads((d / "completion.json").read_text())
m = json.loads((d / "eval/clean/summary.json").read_text())["metrics"]
for k in ("epochs_completed", "best_epoch", "best_val_origin_miou", "final_clean_tta1_miou"):
    print(k, c[k])
for k in ("origin_miou", "point_head_origin_miou", "origin_macc", "origin_oa"):
    print(k, m[k])
t = m["transitions"]["by_slice"]
for label, parts in (("有图像点", ("fov_front", "fov_other5")), ("无图像点", ("fov_blind6",))):
    good = sum(t[p]["wrong_to_right"] for p in parts)
    bad = sum(t[p]["right_to_wrong"] for p in parts)
    print(label, "错改对", good, "对改错", bad, "净增", good - bad)
print("无图像点融合 mIoU", m["slices"]["fov_blind6"]["miou_pct"])
PY
```

[评测代码](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/runtime/fast_eval.py#L212-L231)将前相机覆盖、仅其他相机覆盖、全部相机均未覆盖划为互斥分区。前两组的点数可相加，mIoU 不能直接相加或平均。[摘要](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/runtime/fast_eval.py#L281-L339)中只有融合输出的分区 mIoU 和两路输出间的逐点变化，缺少合并有图像点所需的分区混淆矩阵。

第二段查看三项官方复现任务报错。

```bash
RUN=/home/jovyan/zzx/pointcloud/runs/gemini_gpu0_next_stage_20261228_r02
tail -n 40 "$RUN"/queue_logs/S2_03_*.preflight.log \
           "$RUN"/queue_logs/S2_04_*.preflight.log \
           "$RUN"/queue_logs/S2_05_*.run.log
```

## 原始材料

- 服务器批次为 `gemini_gpu0_next_stage_20261228_r02`，代码来自 `codex-next-stage-review-20261228` 的[固定快照 `46c1370`](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/configs/training/gemini_gpu0_master_queue_20261227.json)。12 月 28 日 17:37（北京时间）启动后首查为 1 项运行、18 项等待。[当时的记录](https://github.com/66322/pointcloud/blob/7216472b960ac07436db57ffc87f6339b435b4e9/docs/STATUS.md#gpu0)。
- [12 月 31 日终端摘录](receipts/20261231_1026_CST_terminal.txt)来自用户回传，保留状态、计时和每轮数值。去掉主机名、提示符及重复行，将运行根目录、检出目录、路径配置和 Python 解释器分别简写为 `$RUN`、`$W`、`$C`、`$PY`。本次未直接登录服务器，未取得完整训练文件。
