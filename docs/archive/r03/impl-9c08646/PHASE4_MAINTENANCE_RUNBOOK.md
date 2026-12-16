# Phase 4 授权维护暂停

双 GPU 评测效率使用同一维护申请。省略 `--eval`，现有任务自然收尾即可。原队列仍可保留待执行节点。专项同时独占项目共用锁与 GPU 0/1 设备锁，继续沿用手动释放和恢复。 [双卡专项命令](../../../EVAL_STUDY_RUNBOOK.md)

适用于旧冻结控制器仍在派发、需要留出独立性能诊断窗口的情况。以下命令供收到本次服务器操作授权后执行。从独立检出启动，使用原 Phase 4 的同一 Conda/Python 环境。维护只管理派发，继续保留原 run 的代码、配置、任务状态、既有产物和断点。活动任务不接收暂停或结束信号。

## r03 维护准入离线复验

在检出 Draft PR #2 的执行链路补丁后，从仓库根目录用项目 Python 运行下列命令。测试直接读取仓库计划，复用实际提交队列时的 `expand()` 和 `validate_selection()`。集成测试用本地临时路径运行真实队列入口、资源预检、命令拼装、训练及评测入口校验、断点任务接续和终态归档。测试在调用上游模型前停下，用替身模拟设备状态与工作进程回执。实际 Phase 4 目录、GPU 和服务器维护回执均不参与复验。

无效视觉配对从 Git 历史读取 `515432451d4eba5c5e5e1a7a4e6df55680294c42` 的两个冻结模块。若是浅检出，先取得该提交，再运行离线命令。

~~~bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=tests python -B -m unittest -v \
  test_research_window.ExpandedSelectionTests test_research_execution
~~~

| 预检选择 | 预期节点和结果 |
| --- | --- |
| `STAGE1-DIAG-05` | 有效池化 5 个 GPU 诊断节点，准入通过 |
| `STAGE1-DIAG-05-VISUAL` | 无效视觉 10 个 GPU 诊断节点，准入通过 |
| `EXP-R02-B33-PTV3` 与 `EXP-R02-B34-PTV3` | 4 个训练、4 个评估节点，准入通过 |
| 在内存中合并两份现有计划并选择四组 | 23 个节点，准入通过 |

实际 `--group` 参数填写父实验组。准入仅在选中的数值诊断阶段接受该阶段精确的 `/gpu_diag` 子组，并核对 `gpu_diag` 和 `first_update` 任务类型。回归同时核对非法子组、未授权组及外部阶段或任务依赖的拒绝行为。实际运行仍使用已授权维护回执及项目锁。 [r03 实际执行命令](../../../CODE_IMPLEMENTATION_ROADMAP.md#r03-获批的独立维护窗口)

需评估完整 nuScenes 验证集的短训队列在派发前验证 6,019 个不同的 token。恢复时用同一个输出目录和维护授权，沿用已登记的协议与断点。已终态的独立队列会拒绝重复恢复并保留状态。证据目录中的 `maintenance_execution.json` 与该次执行的终态回执一致。

## r03 首步诊断修复后的独立重跑

用户回执记录了 `ab0dd777f204965428692b17fa1bc9450e2fa3be` 上的 15 项失败。有效池化 5 项在训练回执写入时报 AdamW 无法序列化。无效视觉 10 项在严格源审计发现 Hugging Face 缓存标记文件时终止。保留两批旧目录及其回执。以下命令使用原 `r03-research-01` 已暂停回执和新的运行 ID。

| 入口 | DITR 源检查 |
|---|---|
| `STAGE1-DIAG-05` 首步诊断 | 共用 `pointcloud_lab.train`。默认首步诊断没有触发严格源审计。 |
| `STAGE1-DIAG-05-VISUAL` Current 与 Frozen | 子进程加载配置前运行 `runtime_audit()`，随后核验实际导入的上游文件。 |
| B33/B34 正式纯点短训、LitePT-S 纯点对照 | 共用训练回执链路。普通运行下这些方法本身没有触发严格源审计。同组 `b9_fresh_lidar` 正式训练会审计并登记 C0 父权重来源。 |
| `unified_runner` 真实纯点冒烟 | 读取并核对 DITR 完整 SHA，复用优化器及调度器构建和断点恢复。 |
| C0 父权重预检、C0 继承训练 | `point_lineage` 校验已完成父任务的源码回执、数据、协议和最终权重身份。继承训练对子进程当前 DITR 源码再执行严格审计。 |

### 独立检出与 CPU 离线复验

在此前的独立诊断检出内运行，使用与原任务相同的 Conda 环境。若此前使用显式 `--paths`，将 `previous_paths` 指向该文件的绝对路径。源审计会实际读取 Git 索引、源码入口和原有配置、权重及 HF 缓存路径。

```bash
set -e
previous_paths="$PWD/configs/paths.local.json"
deployment=/home/jovyan/zzx/pointcloud_r03_diagnostic_repair_01
clean_ditr=/home/jovyan/zzx/DITR_diagnostics_f66d1da
test -f "$previous_paths"
git fetch origin refs/heads/codex/research-model-dev-r02
repair_sha=${POINTCLOUD_R03_REPAIR_SHA:-$(git rev-parse 'FETCH_HEAD^{commit}')}
git merge-base --is-ancestor "$repair_sha" FETCH_HEAD
git worktree add --detach "$deployment" "$repair_sha"
cd "$deployment"
paths="$PWD/configs/paths.local.json"
python -B - "$previous_paths" "$paths" "$clean_ditr" <<'PY'
import json
import sys
from pathlib import Path
from pointcloud_lab.common import read_json
from pointcloud_lab.diagnostic_upstream import audit_upstream

previous, target, clean_ditr = sys.argv[1:]
paths = read_json(previous)
pin = "f66d1dadb82e97ded7750567a043e4783305b01c"
if paths["expected_upstream_commit"] != pin:
    raise SystemExit("Unexpected registered DITR pin")
for key in ("data_root", "info", "config", "weight", "hf_cache"):
    if not Path(paths[key]).is_absolute():
        raise SystemExit(f"Expected the existing absolute path for {key}")
paths["ditr_root"] = clean_ditr
receipt, _ = audit_upstream(paths)
print(json.dumps(receipt, indent=2))
with Path(target).open("x", encoding="utf-8") as stream:
    json.dump(paths, stream, ensure_ascii=False, indent=2)
    stream.write("\n")
PY
HF_HOME=$(python -B -c 'import sys; from pointcloud_lab.common import read_json; print(read_json(sys.argv[1])["hf_cache"])' "$paths")
export HF_HOME
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES="" POINTCLOUD_UPSTREAM_ROOT="$clean_ditr" \
  PYTHONPATH="$PWD/tests${PYTHONPATH:+:$PYTHONPATH}" python -B -m unittest -v \
  test_upstream_optimizer test_research_window.ExpandedSelectionTests test_research_execution
heterogeneous=configs/training/phase5_heterogeneous_suite.json
groups=(--group STAGE1-DIAG-05 --group STAGE1-DIAG-05-VISUAL)
representatives=(--diagnostic-job STAGE1-DIAG-05__control \
  --diagnostic-job STAGE1-DIAG-05-VISUAL__b12_dynamic_current)
python -B -m pointcloud_lab.campaign --paths "$paths" --plan "$heterogeneous" \
  "${groups[@]}" "${representatives[@]}" --preview --preview-details
python -B -m pointcloud_lab.campaign --paths "$paths" --plan configs/training/research_model_r02.json \
  --group EXP-R02-B33-PTV3 --group EXP-R02-B34-PTV3 --preview --preview-details
```

以后执行 C0 继承训练时，从同一独立检出对实际 C0 路径运行以下预检。它还会核对父权重的 SHA-256。

```bash
python -B -m pointcloud_lab.point_lineage --paths "$paths" \
  --protocol configs/training/phase5_autonomous_training.json
```

### 获批后，先两项代表诊断，再按回执放行余下 13 项

在同一 Bash 环境继续。预览应恰有两个节点。真实派发继续走原维护授权、GPU 0/1 互斥与回执机制。代表项全部通过且 B12 存在实际覆盖后，再执行余下节点的命令。若代表项失败，保留其新目录及原 15 项失败证据，先看任务的 `status.json`、`summary.json` 和 `first_update_audit.json`。

```bash
phase4=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
runbase=/home/jovyan/zzx/pointcloud/runs
auth=(--maintenance-run "$phase4" --maintenance-id r03-research-01 --authorize-maintenance)
pilot="$runbase/r03_schedfix_pilot_01"
python -u -m pointcloud_lab.campaign --paths "$paths" --plan "$heterogeneous" \
  "${groups[@]}" "${representatives[@]}" "${auth[@]}" --out "$pilot"

python -B - "$pilot" <<'PY'
import sys
from pathlib import Path
from pointcloud_lab.common import read_json

run = Path(sys.argv[1])
if read_json(run / "maintenance_execution.json")["status"] != "completed":
    raise SystemExit("Pilot maintenance execution did not complete")
for name, visual in (("STAGE1-DIAG-05__control", False),
                     ("STAGE1-DIAG-05-VISUAL__b12_dynamic_current", True)):
    job = run / "jobs" / name
    summary = read_json(job / "summary.json")
    provenance = read_json(job / "provenance.json")
    if (read_json(job / "status.json")["status"] != "completed"
            or read_json(job / "first_step.json")["status"] != "passed"
            or summary["counts"]["optimizer_updates"] < 1
            or (visual and summary.get("verdict") != "passed")
            or provenance["protocol"]["batch_size"] != 6
            or provenance["protocol"]["seed"] != 20261101
            or provenance["scheduler"]["type"] != "OneCycleLR"
            or "optimizer" in provenance["scheduler"]):
        raise SystemExit(f"Pilot diagnostic has not passed: {name}")
    print(f"PASS {name}")
PY

remaining=()
for arm in valid_pool valid_pool_legacy_csr valid_both valid_both_legacy_csr; do
  remaining+=(--diagnostic-job "STAGE1-DIAG-05__$arm")
done
remaining+=(--diagnostic-job STAGE1-DIAG-05-VISUAL__b12_dynamic_frozen)
for arm in b13_min_pool_3x3 b14_semantic_only b23_valid_mean b23_attn; do
  for version in frozen current; do
    remaining+=(--diagnostic-job "STAGE1-DIAG-05-VISUAL__${arm}_$version")
  done
done
python -B -m pointcloud_lab.campaign --paths "$paths" --plan "$heterogeneous" \
  "${groups[@]}" "${remaining[@]}" --preview --preview-details
python -u -m pointcloud_lab.campaign --paths "$paths" --plan "$heterogeneous" \
  "${groups[@]}" "${remaining[@]}" "${auth[@]}" --out "$runbase/r03_schedfix_remaining_01"
```

检查新目录的任务回执和维护执行回执。Phase 4 恢复仍需用户单独批准。B33/B34 的 H800 正式短训和 CUDA/AMP 资格以实际结果登记。

## 维护前的安全预检

在独立检出、同一个 Phase 4 Conda 环境及容器中执行。两个预检均可在原队列运行时单独执行。它们不读取 GPU、不接管控制器、不写维护回执。

~~~bash
cd /home/jovyan/zzx/pointcloud_perf
run=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
job=EXP-L-RECOVERY__medium_gate_train
python -B -m pointcloud_lab.pidfd_compat
python -B -m pointcloud_lab.throughput --run "$run" --job "$job" --audit-upstream
~~~

pidfd 预检对它自己启动的临时子进程验证 open、信号 0、STOP、CONT、TERM、KILL、poll 和回收。分别记录 Python 与 Libc 是否暴露 open/send。接口优先级为原生 Python、Libc 封装和已核实的 Linux x86-64/arm64 系统调用。正式交接前会再次执行预检，结果为 `ok` 才能对已登记身份的调度器发信号。 [Linux pidfd_open](https://man7.org/linux/man-pages/man2/pidfd_open.2.html) · [Linux pidfd_send_signal](https://man7.org/linux/man-pages/man2/pidfd_send_signal.2.html)

| 预检结果 | 现场判读 |
| --- | --- |
| `status=ok` | 所选 open/send 后端及实际信号流程可用。Python 或 Libc 字段为 false 时，查看 `backend` 判明实际走了哪一层 |
| `no_reviewed_userspace_interface` | 缺少可用的 Python、Libc 或当前 ABI 的已核实系统调用入口。内核能力尚未测得 |
| `kernel_syscall_unavailable_no_seccomp` | 本次实际调用返回 `ENOSYS`，进程报告 `Seccomp=0` |
| `syscall_unavailable_or_filtered` | 实际调用返回 `ENOSYS`，存在过滤或状态未知。容器内无法仅凭该 errno 区分宿主内核缺失和过滤器伪装 |
| `permission_or_process_policy` / `syscall_filter_sigsys` | 实际调用被拒绝或触发 SIGSYS。请授权管理员核对容器 syscall 策略、PID 命名空间与进程权限后，在相同环境重跑 |
| 其余 `blocked` | 以 `stage`、`errno_name` 和错误详情核对临时进程创建、等待或本地运行条件 |

若预检始终受限，保留旧控制器继续派发。可由管理员核实宿主是否支持 pidfd，并只在获准的相同运行环境中确认针对这两个调用的权限，再跑同一预检。若仍不可用，当前冻结控制器继续使用已有终态诊断门槛。未来启动接续控制器时可增加无信号的协作排空协议，由控制器在同一队列锁及项目锁内读取授权请求、停止派发、收齐指定任务回执后签发暂停确认，再以模拟竞态和真实子进程测试验证。该方案需要支持协作的控制器，当前已运行的冻结进程不会消费这类请求。 [Linux seccomp 过滤规则](https://docs.kernel.org/userspace-api/seccomp_filter.html)

上游预检和独立检出的选法见 [DITR 来源检查](../../../DITR_PERFORMANCE_RUNBOOK.md#维护前的上游-ditr-来源检查)。两个预检通过后，再发起下方排空。

## 停止派发与等待任务

在独立检出设置路径和唯一维护 ID。先读现有回执，核对所需评测 ID、依赖和已登记任务。

~~~bash
cd /home/jovyan/zzx/pointcloud_perf
conda activate pointcept-torch2.5.0-cu12.4
run=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
maint=ditr_gate_maint_r01
launch="$PWD/runs/_launch/$maint"
mkdir -p "$launch"

python -m pointcloud_lab.maintenance --run "$run" status
python -m pointcloud_lab.throughput --run "$run" --audit-frozen \
  --job EXP-L-RECOVERY__medium_gate_train
~~~

只排空已登记任务时省略两个 `--eval`。示例指定 Gate 和 Center Select 的六路 clean 评测。控制器只纳入这两项及其尚待执行的评测类祖先，沿用原依赖。若还需要未开始的训练或非评测诊断，维护入口会拒绝该选择。

~~~bash
CUDA_VISIBLE_DEVICES=0,1 TMPDIR="$launch" PYTHONDONTWRITEBYTECODE=1 \
  nohup python -u -m pointcloud_lab.maintenance --run "$run" drain \
  --id "$maint" --authorize \
  --eval EXP-L-RECOVERY__medium_gate_clean \
  --eval EXP-L-RECOVERY__medium_center_select_clean \
  >> "$launch/drain.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$launch/drain.pid"
~~~

冻结版本没有协作暂停信号。交接先固定旧调度器 PID、启动身份、命令和 run 路径，用 pidfd 暂停该调度器并检查子进程与已登记任务。处于派发临界区时会继续旧调度器并提示重试。核验成功后仅结束旧调度器，由维护进程取得原队列锁及项目 GPU 0/1 锁，接管已有任务的观察和必要评测的派发。必要评测从冻结代码目录调用原命令构建器，完成或失败沿用其真实回执。维护不会激活其他待派发任务。

~~~bash
python -m pointcloud_lab.maintenance --run "$run" status
~~~

只有 `status=paused` 表示控制器完成交接、无登记或已跟踪的项目任务运行、两张卡空闲，并已写队列摘要指纹。此时 run 顶层状态为 `maintenance_paused`，原 `pending` 节点保留。 `requested`、`draining` 和旧版 `paused_for_performance` 均不发放维护诊断许可。审计记录在 `resources/maintenance.json` 与 `resources/maintenance/<ID>.json`。

## 独立诊断与恢复

按 [Gate 诊断命令](../../../DITR_PERFORMANCE_RUNBOOK.md#独立训练短窗) 对每次运行传入 `--maintenance-id "$maint"`。先普通吞吐、模块计时和 Nsight Systems，需要时才采 PyTorch Profiler。每条命令使用不同输出 ID 并等待上一条终态。诊断在两层锁内重新核对精确 ID、队列指纹、控制器身份、两卡空闲与跟踪进程。诊断子监督进程在外层 CLI 异常退出时继续持锁，直至 profiler、训练及收养的孤儿子进程退出。Nsight 使用目标进程树的 `--wait=all`。 [Linux 子进程收养接口](https://man7.org/linux/man-pages/man2/PR_SET_CHILD_SUBREAPER.2const.html) · [Nsight Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

- 单条诊断失败时，查看该独立输出的 `status.json` 和 `console.log`。维护许可仍暂停原队列。可用新输出 ID 重做符合协议的诊断，或释放窗口并恢复正式队列。
- 排空进程退出时，查看 `drain.log` 和维护回执。用原维护 ID 和相同评测列表重试 `drain`。若旧调度器停在交接初期，重试会重新核验身份。已结束的任务根据原终态回执登记。缺终态回执时保留原状态并拒绝发放诊断许可。
- 放弃未完成的排空时，在上次命令已退出后，用 `release --id "$maint" --authorize --abandon-drain`。旧控制器仍存活时，仅对同一身份解除停顿。若旧控制器已退出，该命令须先取得两层锁，确认所有已跟踪任务和两卡都空闲，才能关闭许可并交给原恢复流程核对剩余状态。
- 恢复前核对诊断子进程已退出。释放窗口不会自动启动队列。单独执行原恢复入口，使用同一个 run 和既有资源覆盖，保持冻结子任务路径。若撤销结果为 `cancelled`，原控制器已继续，无需启动新控制器。

~~~bash
python -m pointcloud_lab.maintenance --run "$run" release --id "$maint" --authorize
bash scripts/resume_campaign.sh "$run"
~~~

在恢复日志中核对原 run ID、原有 task ID 和下一次正常派发。保留暂停回执、原任务日志及剩余队列。另行优化、切换正式版本或调整资源配置需要单独登记对照。


## 将已运行的旧排空改为仅等待训练（授权操作）

新请求默认不传 --eval 即可。已在运行的维护 CLI 不会热加载源码。若旧维护仍在排空、所有指定评测从未启动，使用新的独立检出执行以下受控替换。不要更新旧活动检出，不要手工修改 queue.json 或 maintenance.json，不要直接 kill 训练 PID。

~~~bash
cd /home/jovyan/zzx
git clone https://github.com/66322/pointcloud.git pointcloud_perf_defer
cd /home/jovyan/zzx/pointcloud_perf_defer
conda activate pointcept-torch2.5.0-cu12.4
run=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
maint=ditr_gate_maint_r01
old=/home/jovyan/zzx/pointcloud_perf
old_pid=$(cat "$old/runs/_launch/$maint/drain.pid")
launch="$PWD/runs/_launch/$maint"
mkdir -p "$launch"
CUDA_VISIBLE_DEVICES=0,1 TMPDIR="$launch" PYTHONDONTWRITEBYTECODE=1 \\
  nohup python -u -m pointcloud_lab.maintenance_defer --run "$run" \\
  --id "$maint" --old-pid "$old_pid" --old-checkout "$old" --authorize \\
  > "$launch/defer.log" 2>&1 < /dev/null &
printf '%s\\n' "$!" > "$launch/defer.pid"
~~~

检查新日志和维护状态。旧 CLI 已退出且 maintenance.json 中 requested_evals/allowed_evals 均为空、eval_deferral 已登记才表示调整生效。待训练自然完成且 status=paused 后才可诊断。若拒绝或失败，先核对日志与 maintenance/<ID>.defer-evals.json；无意图或旧 CLI 仍存活时不可自行结束旧 CLI；若旧 CLI 已退出且有意图，可用同 PID、同旧检出和同维护 ID 重试。原 queue 任务状态不会由延期操作改写。若评测已启动，保留原排空路径，不停止评测。此入口新增的测试和真实服务器替换待核验。
