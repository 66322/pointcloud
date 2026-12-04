# 双 H800 连续实验执行

使用独立检出启动一次。现有 `campaign` 在每个阶段内按单任务依赖派发，物理 GPU 0、1 各运行一个任务。阶段之间沿用项目共用锁、设备锁和 Phase 4 原控制器恢复入口。

| 阶段 | 自动执行 |
|---|---|
| 已授权维护窗口 | GPU 0 开始官方 PTv3 Batch 12 八批检查，通过后接 50 轮从零训练。GPU 1 先评作者权重，结束就取同一队列的下一条可运行任务。正式训练完成后创建的自训评测节点使用同一官方程序、6,019 帧、十组 TTA。窗口内其他节点来自已授权的数值诊断、项目纯点 B33/B34、LitePT 配对、AnchorUp、FreqFusion、PMM 和可靠传播入口，按数据、权重和 CUDA 资源就绪情况展开。 |
| 冻结 Phase 4 | 窗口达到终态且所有子进程退出后，复验已归档授权与队列指纹，自动释放同一窗口并接回原队列。优先派发就绪的 L2 Control、P-Reject、P-Prior 和 ImgDepth。未获冻结实现资格的 74 个登记视觉风险 ID 只允许将待执行状态登记为阻塞，保留定义、已有结果和原文件。其依赖按原规则处理。 |
| Phase 5 | 读取原计划默认组、已列入连续运行的缺图／跨库／C0／独立架构组与 r02 计划。复用严格匹配的训练和评测记录。窗口中如果产生通过血缘校验的项目纯点 C0，自动将其提供给后续 PMM 和转移。未就绪的资源和可选方案在预览和选组回执中保留。 |

已由用户确认 CUDA 通过的 Valid Pool 和 Valid Both 当前臂跳过。CSR 对照、Control 和 B12 Current 保留。其他数值诊断等待代表节点通过，B12 须有实际覆盖。普通候选失败仅阻塞其下游。磁盘满、CUDA 驱动不可用等共享错误暂停新派发，已运行任务自然收尾。这时保留原窗口，排障后可用同一命令接续。资源冲突时等对应锁和物理卡可用。

官方训练保持 Batch 12、50 轮、seed 28024989。项目既有协议保持 Batch 6 和 seed 20261101。本次不新增 Batch Size 专项。连续运行仅导出轻量回执，保留权重、断点和旧目录。 [官方复现与资源身份](PTV3_OFFICIAL_PARITY_AUDIT.md#官方复现执行方案)

当前无资源过滤的本地展开为窗口 88 节点（23 个依赖就绪）及 Phase 5 选组 612 节点（115 个依赖就绪）。该数字含跨阶段可复用项和需资源验证的候选，仅用于查看计划。真实节点、复用与未展开原因由服务器路径预览和队列回执给出。未主动入列的既有可选阶段仍可在原计划选择。

## 启动一次

以下在服务器的独立检出中使用。先确认允许整个维护阶段的计算及随后的自动释放。服务器已报告官方 CPU 预检通过，选择当时的原始发布配置和权重路径。若资产已在其他位置，设置 `PTV3_CONFIG`、`PTV3_WEIGHT`。路径配置沿用原数据和缓存，并将严格审计使用的 `ditr_root` 指向固定干净检出。

```bash
set -euo pipefail
project=/home/jovyan/zzx/pointcloud
checkout=/home/jovyan/zzx/pointcloud_continuous_r01
git -C "$project" fetch origin refs/heads/codex/research-model-dev-r02
git -C "$project" worktree add --detach "$checkout" FETCH_HEAD
cd "$checkout"
conda activate pointcept-torch2.5.0-cu12.4

phase4="$project/runs/phase4_full_20261130_r01"
out="$project/runs/continuous_r01"
paths="$PWD/configs/paths.local.json"
prior_paths="$project/configs/paths.local.json"
pc=/home/jovyan/zzx/pointcloud_ptv3_official
official_cfg=${PTV3_CONFIG:-$project/runs/ptv3_official_nuscenes_r01/author_config.py}
official_weight=${PTV3_WEIGHT:-$project/runs/ptv3_official_nuscenes_r01/author_model_best.pth}
native="$out/official_inputs.json"
mkdir -p "$out"
test -s "$official_cfg"
test -s "$official_weight"
python -B - "$prior_paths" "$paths" "$pc" "$official_cfg" "$official_weight" "$native" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

old, new, pc, cfg, weight, native = map(Path, sys.argv[1:])
paths = json.loads(old.read_text())
paths["ditr_root"] = "/home/jovyan/zzx/DITR_diagnostics_f66d1da"
head = subprocess.check_output(["git", "-C", str(pc), "rev-parse", "HEAD"], text=True).strip()
inputs = {"root": str(pc), "commit": head, "config": str(cfg), "weight": str(weight),
          "data": paths["data_root"]}
for file, contents in ((new, paths), (native, inputs)):
    if file.exists():
        assert json.loads(file.read_text()) == contents, f"Review the existing input file {file}"
    else:
        with file.open("x") as stream:
            json.dump(contents, stream, indent=2)
PY

python -B -m pointcloud_lab.continuous_campaign --frozen "$phase4" --out "$out" --paths "$paths" --preview
nohup env PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  python -u -m pointcloud_lab.continuous_campaign --frozen "$phase4" --out "$out" \
  --paths "$paths" --official-ptv3 "$native" --maintenance-id r03-research-01 \
  --authorize-window-and-release </dev/null >>"$out/console.log" 2>&1 &
echo "$!" >"$out/sequence.pid"
```

若流程中断，先检查旧进程及锁，再原样重用最后一条 `nohup` 命令和原输出 ID。序列继续读取已有队列。官方训练沿用自己的原生 `model_last.pth`，项目训练沿用原有断点布局。序列锁由活动阶段控制器继承。已有维护回执不符时启动拒绝接管。已释放窗口且仍有阶段未完成时，按序列回执继续。已经启动的任务和记录的有效配置保持原样。

## 查询与上传

```bash
python -B -m pointcloud_lab.continuous_campaign --frozen "$phase4" --out "$out" --status
tail -n 50 "$out/console.log"
```

`dependency_ready` 是当前队列依赖已满足的待执行数。资源未展开见 `unexpanded`，它统计阶段或方法原因。GPU 分派、配置和失败原因在对应 `queue.json`，轻量指标与原生 PTv3 比较在 `summary.json` / `comparison.csv`，长任务日志保存在服务器。上传用原轻量收集器。只在确认输出内容可公开后提交到 GitHub。

```bash
publish=$(mktemp -d /home/jovyan/zzx/receipts-continuous-XXXXXX)
git fetch origin main
git worktree add --detach "$publish" origin/main
for folder in "$phase4" "$out/${out##*/}_window" "$out/${out##*/}_phase5"; do
  [[ -f "$folder/queue.json" ]] || continue
  receipt=$(python -B scripts/collect_server_receipts.py --run "$folder" --gpu-observation)
  mkdir -p "$publish/${receipt%/*}"
  cp -a "$receipt" "$publish/$receipt"
  git -C "$publish" add -- "$receipt"
done
git -C "$publish" diff --cached --check
git -C "$publish" diff --cached --stat
```

审核暂存的轻量回执后执行 `git -C "$publish" commit -m "Upload continuous experiment receipts"` 及 `git -C "$publish" push origin HEAD:main`。运行代码继续留在对应开发分支。若远端已更新，先同步回执分支，保留已有提交。
