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

## PR #3 增量在自然边界接续

先用本手册的只读 `--status`，核对原 `sequence.json`、窗口和 Phase 5 的 `status.json`，并确认原始 PTv3 回执、进程身份和维护 ID。观察到一张卡短暂空闲时仍由 PR #2 持有项目锁和派发权。旧窗口带自动释放授权，终态后会直接恢复冻结 Phase 4；该自动转换本身不能承载新批准的工作。

```mermaid
flowchart TD
    accTitle: PR 3 增量实验接续
    accDescr: 在原任务自然完成并获得已归档维护许可后运行增量。独立的结果和原有队列分别保存，人工释放维护窗口后回到原序列。
    inspect["读取 PR #2 阶段与回执"] --> boundary{"独立且已授权的自然边界？"}
    boundary -->|"尚未到达"| offline["离线准备资产与合并去重"]
    boundary -->|"已认证"| verify["运行少量真实 H800 资格诊断"]
    verify --> ready{"直接对照与资源已合格？"}
    ready -->|"已合格"| execute["独立运行已选配对"]
    ready -->|"待证据"| report["归档资格及阻塞原因"]
    execute --> report
    report --> resume["释放本次许可，继续原序列"]
```

| 当前原批次状态 | 当时可采用的路径 |
|---|---|
| PR #2 正在维护窗口内派发 | 保留窗口的自动释放和原子任务，先完成离线准备。若它自然处于已授权暂停、原连续控制器及所有子进程都退出，且确认没有自动恢复者，再校验新的明确授权与归档回执。 |
| PR #2 的冻结 Phase 4 已恢复 | 最早可在下一次**用户另行授权**的自然任务结束窗口接入。由操作者使用[已有维护入口](PHASE4_MAINTENANCE_RUNBOOK.md#停止派发与等待任务)登记独立 ID，旧任务自然完成。等待 `status=paused`、原连续控制器退出、归档匹配且 GPU 锁可取。 |
| Phase 4 已终态、Phase 5 未取得派发权 | 可在已明确交给增量计划的独立间隙使用 `--after "$phase4"`。现有序列会自动进入 Phase 5，除非已确认有合法停点，否则不从外侧抢这一间隙。 |
| Phase 5 已经派发 | 继续原 Phase 5。只有已验证适用的授权交接入口才能在中间进入增量，否则使用实际 Phase 5 终态作为 `--after`。当前 Phase 4 的维护入口只承认冻结 Phase 4。 |

### 预生成与批准后的运行

准备独立 `$lab` 和本地 `$paths`，确认以下变量均指登记的真实目录。首次增量选一个依赖已满足的闭合配对。原生解码路由组有三训练臂、九评，不依赖未判定的旧 L2 checkpoint。可先运行该组的代表真帧；若 H800 或资产还没达标，先做资格诊断并交还窗口。全量合并计划包括原可选的 `EXP-R03-METRIC-LOCAL`，下文全量预览显式选择它。每次计划使用新输出名。

```bash
cd "$lab"
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
plan_home=/home/jovyan/zzx/pointcloud_research_plans
mkdir -p "$plan_home"
plan="$plan_home/pr3_r03r04_01.json"
python -B -m scripts.prepare_research_increment --out "$plan"
python -B -m pointcloud_lab.campaign --plan "$plan" \
  --group EXP-R03-INDEPENDENT-GATE --group EXP-R03-METRIC-OFFSET --group EXP-R03-METRIC-LOCAL \
  --group EXP-R04-TOKEN-TEMPLATE --group EXP-R04-CALIBRATION-COVARIANCE --group EXP-R04-PIXEL-DETAIL \
  --group EXP-R04-FACTORED-GATE --group EXP-R04-RANGE-CONTEXT --group EXP-R04-OBSERVATION-STATE \
  --group EXP-R04-DECODER-ROUTE --preview --preview-details
group=EXP-R04-DECODER-ROUTE
python -B -m pointcloud_lab.campaign --plan "$plan" --group "$group" --paths "$paths" --preview --preview-details
```

在真机首步、资产、对照均符合后，且当前维护回执已经明确批准该配对时，可运行以下命令。VINO 在同一边界单独使用其解释器与同一项目锁，保持每次试验的运行目录。先记录终态再交接，不让诊断后台和长跑争用锁。

```bash
out_inc="/home/jovyan/zzx/pointcloud/runs/pr3_decoder_01"
launch="$plan_home/launch_pr3_decoder_01"
mkdir "$launch"
nohup python -u -m pointcloud_lab.campaign --plan "$plan" --group "$group" --paths "$paths" \
  --out "$out_inc" --maintenance-run "$phase4" --maintenance-id "$maint" --authorize-maintenance \
  </dev/null > "$launch/console.log" 2>&1 &
printf '%s\n' "$!" > "$launch/pid"
```

中断后先确认进程和锁，使用同 `--out`、原维护参数和 `--resume`，省略 `--plan`、`--group` 和 `--paths`，从已归档的选择及断点继续。合法终态方案则将全套维护参数换为 `--after "$prior"`，`$prior` 指已经确认交出调度权的实际前序批次。若资源错误或复用未核，保留独立回执，待解决后再继续对应计划。需要采集证据时按本手册原收集命令追加新批次，评测场景边车按[复用要求](PROPOSAL_RUNBOOK.md#真实-h800-资格与评测复用)核验。

### 把调度权归还给原序列

原维护 ID 自动释放权限只归属原登记窗口。新的增量 ID 由操作者确认独立任务退出并主动释放。若原序列处在已保存的 `frozen_phase4`，在 PR #3 独立检出重启同一序列时携带已释放的增量 ID。原序列的 `$seq_out`、`$seq_paths`、`$native` 和 `$original_maintenance_id` 全部取自原 `experiment.json`，`$seq_out` 仍指原 `continuous_r01`。新恢复入口要求原窗口已终态、原维护释放记录和增量释放归档同时成立，并复用已保存 Phase 5 计划。

```bash
python -B -m pointcloud_lab.maintenance --run "$phase4" release --id "$maint" --authorize
nohup python -u -m pointcloud_lab.continuous_campaign --frozen "$phase4" --out "$seq_out" \
  --paths "$seq_paths" --official-ptv3 "$native" --maintenance-id "$original_maintenance_id" \
  --authorize-window-and-release --resume-after-maintenance-id "$maint" \
  </dev/null >> "$seq_out/console.log" 2>&1 &
printf '%s\n' "$!" > "$seq_out/sequence.pid"
```

恢复后核对同一个原 run、原任务和风险保留规则。Phase 4 子任务继续使用其已经冻结的源码和原断点；Phase 5 继续原序列准备的选组与已保存配置。如果 Phase 5 已建自己的队列，沿用其原 `--resume` 路径。PR #3 的增量资格或正式结果使用自己的运行 ID。
