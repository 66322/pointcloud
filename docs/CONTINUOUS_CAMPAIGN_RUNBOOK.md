# 双 H800 连续实验执行

## 2026-12-06 从窗口终态恢复并按科研顺序派发

当前已运行，用户报告 16:24 实际选择 `priority_pool`，恢复树为 `/home/jovyan/zzx/pointcloud/workspace/recovery/20261206`，代码 `5f27cc9`。本次 105 项完毕自动停止，Phase 5 保留待授权。下面的 `first_review` 是部署前另一合法选项，勿用于重新启动本轮。 [16:32 运行观察](../records/experiments/phase4_full_20261130_r01/receipts/recovery_20261206.reported.json) · [目录治理](SERVER_WORKSPACE_RUNBOOK.md)

适用于已终态的 `continuous_r01_window`。原始上传确认 56 完成、2 失败，Phase 4 仍为 163/695 完成、526 待执行。自动恢复报告 `ModuleNotFoundError: scripts.check_visual_risk_queue`。PR #2 的恢复函数在 `hold_frozen_visual_risks` 中导入 checkout 外层的 `scripts`，后续还会读取 Markdown 表。生产冻结快照构建只复制 `pointcloud_lab/` 及明示配置，包快照缺少这两个源码外依赖。回执分别记录窗口 `a08b953`、Phase 4 `5154324`，以及部分工作的运行源码/上游 dirty 状态。实际失败进程的完整 `sys.path` 以服务器原日志为准。本次针对相同快照目录形状独立复现了缺失导入与修复路径。

74 个 ID 现在随 Python 包分发，原 Markdown 仍是科研风险及原因的证据表，回归测试对比两者全部 ID 和任务类型。新控制器负责验证、分批和风险隔离。Phase 4 的训练与评测命令由原 `run/code` 包构造，子任务继续在该目录执行，旧代码快照无需改动。运行前检查冻结队列 695 项定义摘要，现有终态任务不再执行，原队列的失败文件和恢复前状态随新派发归档保留。

### 复制执行

只有获批准后才使用 `--launch`。以下克隆到全新目录，并把新控制器固定到包含本手册的审核提交。首次在现有服务器训练环境激活成功后运行。解释器通过 `command -v python` 固定为当前已验证的环境。下面的 `git rev-parse` 打印实际部署 SHA，应与本次批准的提交核对。

```bash
set -euo pipefail
base=/home/jovyan/zzx/pointcloud
mkdir -p "$base/workspace/recovery"
lab="$base/workspace/recovery/future_$(date -u +%Y%m%d_%H%M%S)"
branch=codex/claude-research-continuation-r03
test ! -e "$lab"
git clone --no-checkout https://github.com/66322/pointcloud.git "$lab"
git -C "$lab" switch --detach "origin/$branch"
git -C "$lab" rev-parse HEAD
git -C "$lab" status --short
cd "$lab"
conda activate pointcept-torch2.5.0-cu12.4
export POINTCLOUD_PYTHON="$(command -v python)"
bash scripts/resume_continuous_review.sh --check first_review 0,1
frozen=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
python -B -m pointcloud_lab.resource_audit \
  --progress records/server_uploads/phase4_full_20261130_r01/20261206_073551_472107_UTC/progress.json \
  --paths "$frozen/paths.json"
```

预检读取原序列的参数和原始维护释放归档，确认窗口所有节点终态、Phase 5 未派发、旧控制器已退出、GPU 0/1 的目标卡空闲、冻结命令可构造。若仍显示维护未释放或有旧任务，保留现场，按实际记录核验后再批准。预检既可双卡，也可用末参数 `0` 或 `1` 限定单卡派发。

```bash
cd "$lab"
bash scripts/resume_continuous_review.sh --launch first_review 0,1
launch=/home/jovyan/zzx/pointcloud/runs/_launch/continuous_r01_research_review
tmux -S "$launch/tmux.sock" list-sessions
tail -n 80 "$launch/console.log"
python -B -m pointcloud_lab.continuous_campaign \
  --frozen /home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01 \
  --out /home/jovyan/zzx/pointcloud/runs/continuous_r01 --status
```

同一 tmux 会话自动领取第一检查点的 6 训、12 评。未就绪依赖不会挤占 GPU，独立任务在另一个实验失败时仍可运行。到达 `paused_for_review` 时已派子任务自然收尾，保留剩余任务。意外退出时检查旧进程和锁，再用同一 `--launch first_review 0,1` 从已存断点/状态接续。确认首轮证据后要继续累计优先池，只把阶段换为 `priority_pool`。明确批准回到完整既有计划时才使用 `all`，优先池覆盖完后恢复普通待执行顺序，Phase 4 终态才进入原序列已保存的 Phase 5。改优先级要更新独立清单和审批记录，保留工作快照及原任务配置。普通故障只阻塞依赖项，共享环境故障沿用暂停规则。 [检查点与预算](NEXT_PHASE_EXECUTION_PLAN.md#2026-12-06-恢复后的执行顺序)

若需撤回排序策略，也在自然复盘点进行。在新检出提交只改变排序的清单版本，保留 catalog 和 74 项隔离；先用 `pointcloud_lab.dispatch_priority` 比较两次预览，复盘后显式选择新清单重新启动序列。原运行的旧启动脚本不负责识别本次审查边界。

结果通过本手册后面的原始上传方式收集。针对第一检查点，在独立同步检出运行 `python -B scripts/collect_server_receipts.py --run "$frozen"`，另附 `resources/dispatch_priority.json` 的审核后轻量摘要，核对观察时间和已派发队列。上传目录追加新时间戳，保留窗口终态和原失败两项。提交只包括经审查的轻量记录。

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
sync_dir=/home/jovyan/zzx/pointcloud/workspace/sync
mkdir -p "$sync_dir"
publish=$(mktemp -d "$sync_dir/receipts-continuous-XXXXXX")
git fetch origin main
git worktree add --detach "$publish" origin/main
for folder in "$phase4" "$out/${out##*/}_window" "$out/${out##*/}_phase5"; do
  [[ -f "$folder/queue.json" ]] || continue
  receipt=$(cd "$publish" && python -B scripts/collect_server_receipts.py --run "$folder" --gpu-observation)
  git -C "$publish" add -- "$receipt"
done
git -C "$publish" diff --cached --check
git -C "$publish" diff --cached --stat
```

审核暂存的轻量回执后执行 `git -C "$publish" commit -m "Upload continuous experiment receipts"` 及 `git -C "$publish" push origin HEAD:main`。运行代码继续留在对应开发分支。若远端已更新，先同步回执分支，保留已有提交。

## 优先池自然停点的独立接续

`5f27cc9` 仍负责当前优先池。从新的固定检出运行 `pointcloud_lab.review_handoff`。待机程序可由用户提前启动，会按 30 秒间隔读旧序列，等待控制器自行发布 `priority_pool / paused_for_review`。旧控制器无需热更新或预先知道新程序。在旧序列仍运行时，等待进程只持有新 run 的独立等待锁，读取少量 JSON，使用标准输出日志。尚未启动的旧自动恢复者属于调度运营条件，提交授权前核对 tmux/已有后台启动程序只保留当前序列；任何遵守项目锁的竞争派发都会在接续期间被拦截。

```mermaid
flowchart TD
    accTitle: 优先池独立增量接续
    accDescr: 先审查精确任务与依赖，再等待旧控制器在优先池自然停点退出。增量通过共同 GPU 锁后执行，终态再交还。
    plan["预览与确认授权摘要"] --> watch["独立进程等待旧序列"]
    watch --> stop{"105 项及 3 个依赖均已终态？"}
    stop -->|"仍运行"| watch
    stop -->|"已自然停点"| locks["取得原序列、原 run 及 GPU 锁后再核对"]
    locks --> probes["复用已完成对照，执行已批准的首步"]
    probes --> run["执行白名单内的已就绪任务"]
    run --> release["验终态并记录交还"]
```

### 只读预检与创建授权草案

AB 采用 Draft PR #3 的 `e319c72` 工作树，后续区域融合使用独立源码版本和授权。固定 AB 提交使原方法实现的运行指纹可核验。这一步只准备独立检出。已有同版本干净检出时沿用 `lab`。 [Draft PR #3](https://github.com/66322/pointcloud/pull/3)

```bash
base=/home/jovyan/zzx/pointcloud
sha='e319c72702314deb85456292951809f3150dfbdb'
lab="$base/workspace/worktrees/core-review-${sha:0:12}"
mkdir -p "$base/workspace/worktrees"
test ! -e "$lab"
git clone --no-checkout https://github.com/66322/pointcloud.git "$lab"
git -C "$lab" switch --detach "$sha"
test "$(git -C "$lab" rev-parse HEAD)" = "$sha"
test -z "$(git -C "$lab" status --porcelain)"
# 在当前独立终端使用服务器已有的 DITR 解释器，不安装或升级包。
conda activate pointcept-torch2.5.0-cu12.4
```

随后执行 AB 计划预览。使用此处所登记的 AB 工程提交和已验证的 DITR 解释器。预览显示资源缺件、完整期望节点和可核对的条件匹配控制；历史权重与正式 CUDA 资格在真实路径上依次核验。无 `--paths` 时只展开静态配置。带 `--paths` 时读取资源注册和路径元数据，缺件与连带控制分别报告。创建计划、复制注册表和授予文件只写入新 `workspace/resources/research-plans/`。`--qualify` 以实际训练任务 ID 加帧索引登记一项独立 H800 首步，可重复指定。高风险或外部资源方法只在同身份的已有首步可验证，或本次授权的对应首步通过后进入训练。训练父节点先检查训练协议、源码快照、权重与完整有效更新；评测复用再核条件、TTA、原点和场景边车。自然停点的 Phase 4 回执经队列摘要验证后也可供复用。八个必复用父臂若核验失败，连带候选停在对应分支，其他就绪分支可派发。

```bash
base=/home/jovyan/zzx/pointcloud
frozen="$base/runs/phase4_full_20261130_r01"
seq="$base/runs/continuous_r01"
cd "$lab"
py="$(command -v python)"
"$py" -B -m pointcloud_lab.continuous_campaign --frozen "$frozen" --out "$seq" --status
"$py" -B -m pointcloud_lab.core_pool ab

home="$base/workspace/resources/research-plans"
stamp="$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$home"
plan="$home/core_ab_$stamp.json"
selection="$home/core_ab_$stamp.selection.json"
paths="$home/core_ab_$stamp.paths.json"
grant="$home/core_ab_$stamp.grant.json"
out="$base/runs/core_ab_$stamp"
cp -- "$frozen/paths.json" "$paths"
"$py" -B -m pointcloud_lab.core_pool ab --paths "$paths" --plan "$plan" --selection "$selection"
"$py" -B -m pointcloud_lab.review_handoff prepare --grant "$grant" --plan "$plan" \
  --paths "$paths" --out "$out" --selection "$selection"
```

草案打印确切 SHA-256、节点数及尚未展开条件。用 `cat "$grant"` 审阅 `whitelist`、`first_updates`、路径和 checkout 身份。用户对具体摘要授权后才执行下列命令。若要在同一次授权中订入代表性首步，创建新的草案文件，并在 prepare 加如 `--qualify STAGE2-IMG-02__autonomy_geometric_query_train=0`。已经同协议复用或缺少资源的节点不会执行额外首步。AB 首次采用合并去重白名单，共 33 个训练节点和 55 个评测节点，包括可复用节点。先按资产盘点填写未来批次的注册表，保留已完成权重并只给缺真实资格的新臂登记首步。原生 VINO 保持独立解释器，可在已审核的增量整体终态后使用其现有 `--after "$out"` 入口另行批准。

### 一次批准后等待、恢复与交还

```bash
# grant 和 py 沿用上一段；手工以已经审阅并确认的完整 SHA-256 替换下行。
approved='<已批准的 grant SHA-256>'
launch="$base/workspace/tmp/$(basename "$out").launch"
mkdir -- "$launch"
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 \
  nohup "$py" -B -u -m pointcloud_lab.review_handoff watch --grant "$grant" --authorize "$approved" \
  </dev/null >"$launch/console.log" 2>&1 &
printf '%s\n' "$!" >"$launch/watcher.pid"
"$py" -B -m pointcloud_lab.review_handoff status --grant "$grant"
tail -n 60 "$launch/console.log"
```

自然停点要求 105 项实际 ID 和 3 个旧依赖全部为终态，完整队列目录仍可能有未入池条目。准入同时校验原始释放存档、冻结计划／路径／帧顺序／快照摘要和冻结目录登记的运行版本，并记录停点原始队列文件的 SHA-256。执行会持有旧连续序列与旧 Phase 4 控制器的文件锁，以及项目 GPU0/1 和两个设备锁；增量子进程继承这些锁。出现其它阶段、已接续、白名单变化、锁争用、共享磁盘或 CUDA 故障就停止。普通首步失败保留独立日志并阻塞对应训练与依赖；独立分支可继续。默认档位使用同一计划中已批准节点，检查共享 CPU、GPU 0/1，不扩大任务集。服务器快照尚待实际验收。

已初始化增量意外退出，在状态显示原控制器和原增量进程退出后，用相同草案摘要执行 `resume`，使用原代码、配置、权重与训练断点。增量对自己的代码、配置与注册表留 SHA 清单，恢复和释放都核验，已完成节点跳过。首步有失败证据时保留失败，重新诊断使用另获授权的新运行。若 watch 在生成 `queue.json` 前退出且输出不存在，可重启同一 watch。若只留下部分初始化文件，保留故障目录，审查后改用新 run ID 与新 grant。释放命令在没有旧/新任务仍活动且增量已整体终态时生效，为独立 run 写 `review_release.json`。随后另行决定是否使用原恢复入口与真实旧队列；释放本身不触发旧阶段或者 Phase 5。

```bash
"$py" -B -m pointcloud_lab.review_handoff resume --grant "$grant" --authorize "$approved"
"$py" -B -m pointcloud_lab.review_handoff release --grant "$grant" --authorize "$approved"
"$py" -B -m pointcloud_lab.review_handoff status --grant "$grant"
```

### 独立区域融合首步

AB 仍以本节登记的工程提交派发。区域套件在包含 `research_region_fusion.json` 的干净检出预览；正式使用自己的授权摘要、选帧和输出目录。只有原序列仍在合法自然停点并完成上一批锁交接时，才可按上述 watch / resume / release 流程使用。`--qualify` 可用每臂实际具备前视、其他视角、同帧双尺度支持的帧索引；每个待训练臂须有同身份的合格首步，直接对照先通过。样本不足时相应分支保持阻塞，检查 `qualification/<任务>/summary.json` 或失败日志。

```bash
region_plan="$PWD/configs/training/research_region_fusion.json"
"$py" -B -m pointcloud_lab.campaign --plan "$region_plan" --group CORE-REGION-FUSION \
  --paths "$paths" --preview --preview-details

# 已审核帧索引示例，填写实际索引后只生成授权草案。
probe=()
for arm in semantic point mean affinity affinity_aux; do
  probe+=(--qualify "CORE-REGION-FUSION__autonomy_region_${arm}_train=$frame")
done
"$py" -B -m pointcloud_lab.review_handoff prepare --grant "$region_grant" --plan "$region_plan" \
  --paths "$paths" --out "$region_out" --group CORE-REGION-FUSION "${probe[@]}"
```

## 12 月重设计与已有候选的连续队列

`december` 合并 25 组经登记实验，静态展开为 70 训、148 评、3 同权重诊断。六个重设计组占 12 训、33 评、3 诊，其中三个 M1 平移评测按成对结果接续。其余沿用 AB、区域融合、r02–r04 和 Phase 5 的现有实现。11 个已有训练父臂优先只复用。其余 59 个训练节点的授权可包含原地首步。以下命令在已有合法自然停点上接续。本机预览计数不代表资源齐全或实际开始。 [白名单任务 ID](research/redesign_202612/DECEMBER_TASK_IDS.txt) · [科学对照及后续条件](research/redesign_202612/IMPLEMENTATION.md)

服务器报告的 176 项资源初步满足和 45 项缺件来自原预检。新授权再过滤 Batch 2 的历史探针、缺少对照和下游节点，以新 grant 的 `whitelist` 和 `excluded` 为准。历史协议和已授权目录保留。资源恢复后生成新的补充授权；活动批次仍用自己的代码、注册表和原摘要。

### 独立检出、资源核验和白名单

~~~bash
set -euo pipefail
base=/home/jovyan/zzx/pointcloud
frozen="$base/runs/phase4_full_20261130_r01"
seq="$base/runs/continuous_r01"
plans="$base/workspace/resources/research-plans"
stamp="$(date -u +%Y%m%d_%H%M%S)"
lab="$base/workspace/worktrees/redesign_202612_$stamp"
mkdir -p -- "$(dirname "$lab")" "$plans" "$base/workspace/tmp"
git clone --single-branch --branch codex/redesign-202612-implementation \
  https://github.com/66322/pointcloud.git "$lab"
sha="$(git -C "$lab" rev-parse HEAD)"
git -C "$lab" switch --detach "$sha"
cd "$lab"
test -z "$(git status --porcelain)"
conda activate pointcept-torch2.5.0-cu12.4
py="$(command -v python)"
"$py" -B -m pointcloud_lab.continuous_campaign --frozen "$frozen" --out "$seq" --status

name="redesign_december_$stamp"
out="$base/runs/$name"
plan="$plans/$name.json"
selection="$plans/$name.selection.json"
paths="$plans/$name.paths.json"
grant="$plans/$name.grant.json"
launch="$base/workspace/tmp/$name.launch"
mkdir -- "$launch"
# 复用既有数据、权重和 HF cache。从已通过审计的源码检出读取代码。
"$py" -B -m pointcloud_lab.research_resources --base-paths "$frozen/paths.json" --out "$paths" \
  --ditr-root /home/jovyan/zzx/DITR_diagnostics_f66d1da --check-env

"$py" -B -m pointcloud_lab.core_pool december --paths "$paths" --plan "$plan" --selection "$selection"
probes=()
mapfile -t probe_ids < <("$py" -B -c \
  'import json,sys; print("\n".join(json.load(open(sys.argv[1],encoding="utf-8"))["first_update_train_job_ids"]))' \
  "$selection")
for id in "${probe_ids[@]}"; do probes+=(--qualify "$id=0"); done
"$py" -B -m pointcloud_lab.review_handoff prepare --grant "$grant" --plan "$plan" \
  --paths "$paths" --out "$out" --selection "$selection" "${probes[@]}"
~~~

资源入口调用真实 `audit_upstream`，复用 `workspace/third_party` 的固定提交并校验已登记权重。原 DITR 树及缓存保持原位。资源注册和宿主导入检查分开报告。首步默认第 0 帧，遇到前视、深度或区域支持不足的候选，可在审阅白名单时为对应节点另选一帧。授权之后使用原注册表、计划、任务 ID 和首步范围。 [权重续传及依赖复验](RESOURCE_PREPARATION_20261206.md#december-服务器资源登记)

### 补充资源或排入适应曲线

补充批次使用新注册表和新 run ID。在上述预览命令增加 `--followup-of "$previous_grant"`。它只选上次授权中缺席、现已可用的节点及其依赖，已授权训练父节点只允许复用。适应曲线批次将 `core_pool december` 换成 `core_pool adaptation`，其余准入和首步参数生成流程相同。T1 使用 3 个相同 20 轮 OneCycle 训练，按 2、5、10、20 轮使用原验证集和同一协议评测，共 36 评。额外权重只保存变化的模型状态，沿用原滚动训练断点。

### 12 月 9 日失败队列的取证和恢复

从修复提交的干净独立检出运行。沿用 `pointcept-torch2.5.0-cu12.4` 和原始数据、资源及固定上游提交。以下命令读取原任务回执与指定历史目录，并生成新的轻量证据文件。

~~~bash
base=/home/jovyan/zzx/pointcloud
plans="$base/workspace/resources/research-plans"
old="$base/runs/redesign_december_fixed_20261209_102322"
t1="$base/runs/redesign_adaptation_20261209_102322"
dec_sha=ad78d215bfcf66343c0686c2357ca1e809b8f6a83f3e0e996696ab7b5f1bb4bc
stamp="$(date -u +%Y%m%d_%H%M%S)"
conda activate pointcept-torch2.5.0-cu12.4
py="$(command -v python)"
"$py" -B -m scripts.collect_december_recovery \
  --december "$old" --december-authorize "$dec_sha" --adaptation "$t1" \
  --chain "$plans/chain_20261209_102322.json" --chain-pid 1672506 \
  --chain-authorize 982a24eca2b0b1776569714c542b6bab9201a1be71a9eaf22f23c246834e891c \
  --prior "$base/runs/continuous_r01/continuous_r01_window" \
  --prior "$base/runs/phase4_full_20261130_r01" --hash-weights \
  --out "$plans/december_evidence_$stamp.json"
~~~

检查 `december.m0` 的 camera_mean 状态、`december.released` 和回执中的队列摘要，以及 `adaptation.queue_exists`。外层控制器最后写入的状态可能滞后，以原 PID 与原清单是否匹配为运行佐证。`hf_marker` 读取环境变量与服务器已安装 Transformers 的缓存标记写入源码。旧版 Transformers 的 `utils/hub.py` 会在导入时把缓存格式版本写到 `${TRANSFORMERS_CACHE}/version.txt`，缺少显式缓存目录时使用 Hub 缓存位置。实际服务器是否由此路径写入，须结合该回执确认。 [Transformers 4.44.2 源码](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/utils/hub.py#L1202-L1250)

选择新注册表 `paths`。下列最小门禁执行正式 Batch 6 的 loader、优化器、调度器和 AMP，首次有效更新后停止，另起进程用该断点恢复。先验 Control、纯点、Plan A 和稠密图像方案。每次 `--out` 新建，现场可指定空闲物理 GPU `0` 或 `1`。

~~~bash
paths="$plans/december_recovery_$stamp.paths.json"
"$py" -B -m pointcloud_lab.research_resources --base-paths "$old/paths.json" \
  --out "$paths" --ditr-root /home/jovyan/zzx/DITR_diagnostics_f66d1da --check-env
"$py" -B -u -m scripts.qualify_december_recovery --paths "$paths" --gpu 1 \
  --out "$base/runs/december_qualification_base_$stamp" \
  --id STAGE2-CORR-01__control_train \
  --id REDESIGN-P1-LOCAL-STRUCTURE__b9_fresh_lidar_train \
  --id STAGE2-PT-01__autonomy_a_fresh_train \
  --id STAGE2-IMG-02__autonomy_dense_query_train
"$py" -B -u -m scripts.qualify_december_recovery --paths "$paths" --gpu 1 \
  --out "$base/runs/december_qualification_mechanisms_$stamp" \
  --id REDESIGN-F0-ISOLATED__valid_both_train \
  --id REDESIGN-M1-APPEARANCE__redesign_blur_clean_train \
  --id REDESIGN-D1-VOTES__redesign_point_votes_train \
  --id REDESIGN-F2-RESIDUAL__autonomy_redesign_residual_joint_train
~~~

验收查看每项 `summary.json`、`initial.json`、`resumed.json` 和 `provenance.json`。每阶段成功行应有 6 帧、有限 loss、有限非零梯度范数、参数确实改变和未跳过的 AMP 更新。`resumed` 应恢复初始保存的游标、调度器 LR 与 AMP scaler，累计更新数为 2。相机模型同时核对六路、前视和零路；纯点模型核对仅点云。允许 `--frame` 指定有前视及其它相机投影的视图检验帧。它只影响视图评测，训练批次始终由生产 sampler 决定。早期 AMP 溢出按尝试逐项保留，连续 16 次没有有效更新就停止诊断。

spconv 仍失败时读取失败回执的 `last_spconv_input`、索引和输入的范围、dtype、空间形状、卷积选项与环境字段。相同环境下的对照优先看是否仅单帧旧入口失败，以及历史 Batch 6 与本次 Batch 6 的实际数据形状及生效配置。保持现有 Torch/spconv 版本与正式 AMP，等真实运行证据决定后续修复。

已上传的 `continuous_r01_window` 回执确认 B33 两臂、B34、Plan A/B、AnchorUp 的双线性对照、FreqFusion 配对对照和 Plan C 传播三臂完成了 Batch 6 两轮训练。每项有 9,376 次尝试与 5–7 次 AMP 跳步。十项使用 H800、Torch 2.5.1+cu124、工程提交 `a08b953cd283a02583550ba5bb57b5c316db39ad`，首步记录来自正式训练。另有四份同方法而任务 ID 不同的两轮完训记录。独立 B9 在 `EXP-R02-B33-PTV3`，`p_asym`、`p_offset`、`p_center` 在 `EXP-L2`。B9 的 10 轮 P1 基线不与两轮历史臂合并；proposal 的混合训练策略、损失和部署路径需逐方法比对。旧回执的 DITR pin 与当前相同，`dirty` 仅存布尔值。取证记录同时保留原训练的实际 provenance 和旧源码树在采集时的跟踪差异，两者的时间含义需要分别核对。

收到原队列释放和 H800 结果后，用新的 `name`、`out`、`plan`、`selection` 和 `grant` 生成恢复计划。`previous_grant` 指向原 December grant 文件。以下命令只生成草案；继续使用本节前面的 `prepare` 命令封存新授权。

~~~bash
name="redesign_recovered_$stamp"
out="$base/runs/$name"
plan="$plans/$name.json"
selection="$plans/$name.selection.json"
grant="$plans/$name.grant.json"
test "$(sha256sum "$previous_grant" | cut -d' ' -f1)" = "$dec_sha"
"$py" -B -m pointcloud_lab.core_pool december --paths "$paths" \
  --recover-from "$previous_grant" --recover-authorize "$dec_sha" \
  --plan "$plan" --selection "$selection"
~~~

先核对草案里的 `previously_failed_or_blocked`、资源缺口和只复用的已完成依赖。确证需重训的历史父节点，另用新草案路径并逐个加 `--rerun-historical TRAIN_ID`。匹配预算、源码和评测协议的历史结果优先复用。存在兼容权重时补新条件评测，历史权重清理且已有匹配评测时保留原证据。缺必要权重、污染或预算不符时重训关联对照，先解除独立 PTv3 和 Plan A/B 的阻塞。新版 T1 独立生成 39 节点并封存，使用原 20 轮 OneCycle 和 2、5、10、20 轮评测。两批均审核后可使用 `review_chain` 接续。

跨工程版本且运行文件不完全相同时，逐方法审核源码差异及已知缺陷。通过后可将取证结果登记到 `--reuse-evidence`。JSON 的键是当前训练 ID，对应对象包含历史队列目录 `run`、历史训练 ID `train_id`、两个完整提交 `historical_source` 和 `target_source`、按取证得到的 `provenance_sha256` 和 `weight_sha256`，以及说明该方法未受运行差异或已知缺陷影响的 `review`。归档证明确已清理的权重将 `weight_sha256` 设为 `null`。运行时仍核对数据与配置身份、上游固定提交、训练预算、历史完成状态、权重和评测证据。变更源代码后使用新的目标提交重新审核。

需要一次授权自动接续多个已审核的 grant 时，创建一个新清单，按顺序记录各自的检出和 SHA。若首批已有控制器运行，新入口等待它发布终态，再核对释放回执。全局故障保留暂停，失去资源的单组节点不会扩大下一批授权。

~~~bash
# 第二批可以是资源补充或 adaptation。变量来自各批实际草案。
chain="$plans/chain_$stamp.json"
"$py" -B - "$chain" "$first_grant" "$first_sha" "$first_checkout" \
  "$next_grant" "$next_sha" "$next_checkout" <<'PY'
import json, sys
destination, *values = sys.argv[1:]
stages = [dict(zip(("grant", "sha256", "checkout"), values[i:i+3])) for i in range(0, len(values), 3)]
with open(destination, "x", encoding="utf-8") as stream:
    json.dump({"schema": "review_chain_v1", "stages": stages}, stream, indent=2)
PY
sha256sum "$chain"
approved_chain='<已审核的链清单 SHA-256>'
"$py" -B -m pointcloud_lab.review_chain --manifest "$chain" --authorize "$approved_chain" --check
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 \
  nohup "$py" -B -u -m pointcloud_lab.review_chain --manifest "$chain" --authorize "$approved_chain" \
  </dev/null >"$base/workspace/tmp/chain_$stamp.log" 2>&1 &
~~~

### 一次启动与故障接续

~~~bash
# 依次使用刚审核的 launch、grant 和实际授权摘要。
approved='<已批准的 grant SHA-256>'
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 \
  nohup "$py" -B -u -m pointcloud_lab.review_handoff watch --auto-release \
    --grant "$grant" --authorize "$approved" </dev/null >"$launch/console.log" 2>&1 &
printf '%s\n' "$!" >"$launch/watcher.pid"

"$py" -B -m pointcloud_lab.review_handoff status --grant "$grant"
tail -n 60 "$launch/console.log"
~~~

已就绪的新研究与旧候选共享两卡，每卡一项。已选真实首步在对应任务分到的卡上执行，另一卡继续领取独立任务。首次和恢复更新均需通过，然后该任务进入自己的正式训练并保留断点。缺资源或普通失败会隔离关联节点。公共故障不发释放回执。相同协议下已有权重优先补评。已查到历史同预算而源码有差异的臂保留待核状态。队列耗尽时 `--auto-release` 留交还回执。本授权包括此白名单，既有冻结队列仍使用它的独立恢复入口。

若实际初始化已完成、控制器退出且队列仍需继续，在同一检出、相同 grant 和摘要下，以单独日志运行同命令，将 `watch` 改为 `resume`。资格回执在 `qualification/<id>/`，任务日志在 `logs/`，自动同场景对照在 `scene_comparisons.json`。正常阶段切换期间无需重启控制器。服务器审查发现无法使用的路径或公共错误时先保留运行目录和回执。

### 轻量回执上传

~~~bash
publish="$base/workspace/sync/redesign_results_$stamp"
mkdir -p -- "$(dirname "$publish")"
git clone --branch main https://github.com/66322/pointcloud.git "$publish"
cd "$lab"
receipt="$("$py" -B -c '
from pathlib import Path
import sys
from scripts.collect_server_receipts import collect
print(collect(Path(sys.argv[1]), Path(sys.argv[2]) / "records/server_uploads", gpu=True))
' "$out" "$publish")"
relative="${receipt#"$publish"/}"
git -C "$publish" status --short -- "$relative"
git -C "$publish" add -- "$relative"
git -C "$publish" diff --cached --check
git -C "$publish" commit -m "Record December research execution receipts"
git -C "$publish" push origin HEAD:"refs/heads/codex/server-receipts-$name"
~~~

## PR #3 既有维护窗口接续（备选）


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
plan_home=/home/jovyan/zzx/pointcloud/workspace/resources/research-plans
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
