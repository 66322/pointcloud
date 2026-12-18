> **服务器入口**　[从任意目录准备代码和配置](../docs/CORE_EXECUTION_PLAN_20261218.md#服务器执行) · [当前状态](../docs/STATUS.md)。在 `/home/jovyan/zzx` 登录后先按手册检出 `codex`，进入新工作树的 `full_training/` 后可运行 `bash scripts/run_core_batch.sh plan` 查看五次训练与七项评测。

# 四个分支的完整训练实验

本目录已随 2026-12-16 清理整合入候选（尚未合入 `main`），代码基线为原 `codex20261213@d0b0c09` 的 `full_training/`（已包含 `deepseek/full-training@e0406ca` 的 7 个提交内容与 12 月 15 日服务器验证/续训修复；合并时冲突采用 codex 更新版）。原有实验和历史记录仍在外层。新增或修改本批代码时只在本目录工作，保留仓库根目录的 `pointcloud_lab`、`configs` 和记录供读取。保留整个仓库，用本目录作为下面命令的工作目录。

[实验方案与判断依据](docs/EXPERIMENT_PROPOSALS.md) · [实现范围与待开发项](docs/STATUS.md) · [新增基线复现队列](docs/NEW_BASELINE_QUEUE.md) · [DITR 入口说明](experiments/fusion/_ditr_base/README.md)

核心脚本优先读取上一批 D0/F0 权重补评。下方 D0/F0 训练探查仅在需要重训或排查上游兼容问题时使用。

[两卡正式启动与资源路径](docs/SERVER_BATCH.md)

## 服务器目录

新建的运行、临时、同步和代码检出使用服务器现有的 `/home/jovyan/zzx/pointcloud`。项目工作目录、外部作者仓库与结果分别使用下表中的路径。同一作者仓库复用固定检出，已经登记的源码、数据、缓存和权重使用现有路径。

| 内容 | 相对于 `/home/jovyan/zzx/pointcloud` |
|---|---|
| 单独检出的工作分支（确有需要时） | `runs/checkouts/<用途>`，同一用途继续使用同一检出 |
| 作者仓库及其原生 `exp/`（现有资产无合适版本时） | `external/<论文>` |
| 正式训练及评测 | `runs/full_training/<方法>/<本次编号>` |
| 临时解压、短实测 | `runs/tmp/` |
| 回执生成与 GitHub 同步工作副本 | `runs/sync/` |

按需要建目录，下例可重复执行。后续需要 `mktemp` 时显式使用 `"$TMPDIR/用途.XXXXXXXX"`。本进程的 `TMPDIR` 也供遵循该变量的工具使用。

```bash
project=/home/jovyan/zzx/pointcloud
mkdir -p "$project"/runs/{checkouts,full_training,tmp,sync} "$project/external"
export TMPDIR="$project/runs/tmp"
```

训练脚本用各自实际支持的选项传绝对路径。项目入口用 `--out` 或对应脚本的输出参数。论文原入口有时同时写工作目录和 `<官方仓库>/exp/`，需先核对实际 `save_path`、实验名、日志和权重路径。单独设置 `WORK` 只能约束读取该变量的输出。记录与归档见[当前任务和指标](docs/STATUS.md#current-runs)。

现有顶层的 `pointcloud_repro`、`pointcloud_data` 仍由服务器路径配置引用，`litept_repro` 先核对已有训练日志和权重。旧 `pointcloud_test.*`、`pointcloud_sync.*`、`receipts-*`、`frames.*` 归档前查对应作业、未上传回执、子目录权重和路径引用。确认用途后再做一次单独整理。

## 服务器实测

两张卡空闲时，在 `full_training/` 执行下面的命令。GPU 0 运行 D0，GPU 1 运行 F0 的 `masked_max_valid_rows`。两项各自独立启动，在 `RUNS_DIR` 中建一个 `ditr_pair.*/`，结束后打印各自的 `probe.json` 或错误日志。正式训练通过已有输出目录参数指定绝对路径。

```bash
RUNS_DIR=/home/jovyan/zzx/pointcloud/runs/tmp bash scripts/run_ditr_d0.sh probe-pair 12
```

实测优先从 `paths.weight` 指定的本地可信兼容权重中仅提取 DINOv2 ViT，并冻结它。没有配置 `weight` 时使用本地 HF 缓存。正式训练继续要求作者预训练来源，不能用本次实测代替其核对。

### 单卡 D0

先确认哪张卡空闲。在仓库根目录执行 `cd full_training`，下例选择物理卡 0。若 1 空闲就把 0 换成 1。脚本只使用指定卡，不停止已有进程。

```bash
RUNS_DIR=/home/jovyan/zzx/pointcloud/runs/tmp bash scripts/run_ditr_d0.sh probe 0 12
```

若有配置文件，可在命令前指定 `PATHS=/绝对路径/paths.json`。未指定时依次查找本目录和仓库根目录的 `configs/paths.local.json`，最后读取仓库内的[服务器路径示例](../configs/paths.server.example.json)。配置需指向真实 DITR 源码、作者配置、nuScenes 数据和 DINOv2 缓存。全程不下载权重。

- 本次只验证 D0 的真实六路数据、反向更新、普通验证和显存。3 次成功更新后停止取训练批，最多尝试 5 批，随后验证 2 帧。若未完成 3 次更新则退出并保留错误。不会进入正式 50 轮训练或生成模型权重。
- 结果在 `$RUNS_DIR/ditr_probe.*/result/probe.json`，逐批损失与峰值在同目录的 `trajectory.jsonl`。失败时查看上一级的 `console.log`。实测数据不报作分割成绩。显存容纳少量批次不能保证整轮都能容纳。
- 正式 nuScenes DITR、F0 与独立点头直接对照优先单卡 12，显式指定 `NPROC=2` 才会双卡各 6。单卡与双卡的局部归一化和混帧配对有差异。正式训练前先确认同组布局，保持各自原协议的种子和周期。

## 当前交接

先读仓库根目录的 [AGENTS.md](../AGENTS.md) 和 [当前状态](../docs/STATUS.md)。图像原块与语义细节、学习式局部匹配已在核心队列中。模拟结果不得作为科研结果。历史交接与队列见 `docs/archive/`。
