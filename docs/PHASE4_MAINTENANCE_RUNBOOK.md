# Phase 4 授权维护暂停

适用于旧冻结控制器仍在派发、需要留出独立性能诊断窗口的情况。以下命令供收到本次服务器操作授权后执行。从独立检出启动，使用原 Phase 4 的同一 Conda/Python 环境。维护只管理派发，继续保留原 run 的代码、配置、任务状态、既有产物和断点。活动任务不接收暂停或结束信号。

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

按 [Gate 诊断命令](DITR_PERFORMANCE_RUNBOOK.md#独立训练短窗) 对每次运行传入 `--maintenance-id "$maint"`。先普通吞吐、模块计时和 Nsight Systems，需要时才采 PyTorch Profiler。每条命令使用不同输出 ID 并等待上一条终态。诊断在两层锁内重新核对精确 ID、队列指纹、控制器身份、两卡空闲与跟踪进程。诊断子监督进程在外层 CLI 异常退出时继续持锁，直至 profiler、训练及收养的孤儿子进程退出。Nsight 使用目标进程树的 `--wait=all`。 [Linux 子进程收养接口](https://man7.org/linux/man-pages/man2/PR_SET_CHILD_SUBREAPER.2const.html) · [Nsight Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

- 单条诊断失败时，查看该独立输出的 `status.json` 和 `console.log`。维护许可仍暂停原队列。可用新输出 ID 重做符合协议的诊断，或释放窗口并恢复正式队列。
- 排空进程退出时，查看 `drain.log` 和维护回执。用原维护 ID 和相同评测列表重试 `drain`。若旧调度器停在交接初期，重试会重新核验身份。已结束的任务根据原终态回执登记。缺终态回执时保留原状态并拒绝发放诊断许可。
- 放弃未完成的排空时，在上次命令已退出后，用 `release --id "$maint" --authorize --abandon-drain`。旧控制器仍存活时，仅对同一身份解除停顿。若旧控制器已退出，该命令须先取得两层锁，确认所有已跟踪任务和两卡都空闲，才能关闭许可并交给原恢复流程核对剩余状态。
- 恢复前核对诊断子进程已退出。释放窗口不会自动启动队列。单独执行原恢复入口，使用同一个 run 和既有资源覆盖，保持冻结子任务路径。若撤销结果为 `cancelled`，原控制器已继续，无需启动新控制器。

~~~bash
python -m pointcloud_lab.maintenance --run "$run" release --id "$maint" --authorize
bash scripts/resume_campaign.sh "$run"
~~~

在恢复日志中核对原 run ID、原有 task ID 和下一次正常派发。保留暂停回执、原任务日志及剩余队列。另行优化、切换正式版本或调整资源配置需要单独登记对照。
