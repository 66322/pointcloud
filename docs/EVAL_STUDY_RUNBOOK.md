# DITR 双卡评测效率专项

## 研究问题与放行协议

检验固定权重下，完整原点 TTA 的推理、结果传输与指标累加能否减少评测墙钟。竞争假设为重复视觉与文件开销占主导，或点序列化、CUDA 形状、CPU 和 I/O 竞争使候选无净收益。单臂只改变一个机制。每个模型和相机条件独立比较，使用同一冻结来源、样本顺序、TTA、原点集和指标。共同指标为每秒帧与原点、实际墙钟、逐点一致率、每帧 TTA 分片、16 类混淆与 IoU。全量结论需覆盖 6019 帧。吞吐测试保留原工作流的指标及文件写入开销，模块 profiler 独立登记。

- 第一阶段用固定 200 帧，分别比较原 Batch 1、流式 Batch 1、同帧分片 2/4/8/16（支持时可选更大）、多帧、同帧图像传输复用、DINO 命中与无投影相机。原评测在每个代表条件均新跑短基准。原点输出、分片规模或指标变化即拒绝。PTv3 的输入批次本身可能改变序列化排列、池化排列和注意力形状，实际合同不满足的请求登记为不兼容。
- 第二阶段仅组合通过单项正确性且达到预登记最小加速的兼容机制，与同一短参考比较，并交换 GPU 复测关键配置。按需增加单卡独占参考。
- 第三阶段对单项或组合中已复测通过的候选运行完整 6019 帧。历史预测只在独立比较器读取，要求已登记的权重 SHA-256、顺序、评测协议及文件清单可核对。缺历史证据使用完整新跑原评测。原队列独立恢复。正式切换需要单独授权，独立替代评测保留明确的原任务身份与回退口径。

## 1. 独立检出与离线清点

在 `/home/jovyan/zzx/` 内使用独立干净检出和正式研究环境。以下预检不查询 GPU、不改原队列。回执依据是北京时间 12 月 3 日 10:23:06 的 GitHub 快照，当时 120 完成、2 运行、567 等待、2 失败、4 阻塞。快照中的任务状态和实际保留权重分别核对。该快照中四个选用训练均完成，P-Asym 全缺相机尚在等待评测。 [原始快照](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/progress.json)

| 验证对象 | 冻结训练 | 相机条件 |
|---|---|---|
| Control | `EXP-L1__screen_control_train` | 六路原始图像 |
| Gate | `EXP-L-RECOVERY__medium_gate_train` | 十轮权重，六路 |
| Local Attention | `EXP-L-RECOVERY__medium_local_attention_train` | 十轮权重，六路 |
| P-Asym | `EXP-L2__seed_20261101_p_asym_train` | clean、only_front、none 独立登记 |

~~~bash
cd /home/jovyan/zzx
git clone https://github.com/66322/pointcloud.git pointcloud_eval_opt
cd /home/jovyan/zzx/pointcloud_eval_opt
conda activate pointcept-torch2.5.0-cu12.4
git status --short
git rev-parse HEAD
run=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
base=/home/jovyan/zzx/pointcloud_eval_opt_runs
maint=phase4_eval_eff_20261203_r01
out="$base/eval_eff_20261203_r01"
launch="$base/_launch/$maint"
mkdir -p "$launch"
export TMPDIR="$launch" PYTHONDONTWRITEBYTECODE=1
python -B -m pointcloud_lab.eval_study preview > "$launch/preview.json"
python -B -m pointcloud_lab.eval_study audit --run "$run" > "$launch/inventory.json"
python -B -m pointcloud_lab.pidfd_compat > "$launch/pidfd.json"
~~~

预览为 6 个模型条件各 10 项初筛请求。必要时用重复 `--case` 选代表组。只读清点列出已保留 checkpoint、历史 provenance、summary、预测文件数量及 token/权重路径比对。缺权重的 case 保留阻塞记录，其他 case 继续，无重新训练。开始专项时才对可用权重做 SHA-256，并固定已核验的 DITR Git commit、配置、索引和有序 token。可用 `--upstream-root` 提供同一 SHA 的干净上游检出。 [上游来源预检](DITR_PERFORMANCE_RUNBOOK.md#维护前的上游-ditr-来源检查)

## 2. 经授权排空和双卡运行

用户确认维护窗口后执行。省略 `--eval`，现有训练或评测各自自然收尾。从 `status` 等到 `paused` 后运行下一条。`pending` 节点可以继续留在原队列。 [pidfd 交接与失败恢复](PHASE4_MAINTENANCE_RUNBOOK.md#停止派发与等待任务)

~~~bash
CUDA_VISIBLE_DEVICES=0,1 nohup python -u -m pointcloud_lab.maintenance \
  --run "$run" drain --id "$maint" --authorize \
  > "$launch/drain.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$launch/drain.pid"
python -m pointcloud_lab.maintenance --run "$run" status
~~~

~~~bash
CUDA_VISIBLE_DEVICES=0,1 nohup python -u -m pointcloud_lab.eval_study run \
  --run "$run" --maintenance-id "$maint" --out "$out" --authorize \
  >> "$launch/study.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$launch/study.pid"
tail -f "$launch/study.log"
~~~

准入检查暂停 ID、归档回执、原控制器身份、队列 SHA-256、GPU 0/1 空闲和冻结 Git 内容。专项控制器独占原 run 的派发锁、旧版项目共用锁以及两把设备锁，隔离正式恢复和 Batch Size 短窗。物理索引 0/1 经限定查询映射至不同 GPU UUID，子进程每次只暴露自己登记的 UUID。两卡各运行一个工作进程，空闲卡领取首个满足依赖的任务。交叉复测按实际 GPU 固定卡位。`--solo-crossover` 可把这一对安排为单卡独占，锁门槛相同。每个子监督器继承这四把锁，等子进程树退出后关闭。旧控制器使用同一共用锁。所有 GPU 进程查询限设备 0 或 1。

## 3. 分阶段证据、复用和性能解释

- **短窗** 使用冻结顺序前 200 帧，原评测与流式锚点均真实推理。分片和多帧候选要求配置及实际模型有可保持的序列化合同。固定 DITR 在测试模式仍为每次前向独立打乱各层序列顺序，当前注册模型的配置因此会登记不兼容。更大批量依次继承较小批量验证。只有另行登记可保持原始路径的协议时，才使用实验性的合批路径。镜像移位等模型变化保留各自对照，不关闭随机排列获取批量提速。
- **单项** 保留原生已有 GPU 图像比较缓存作为锚点。CPU 已证明完全相等的图像和相机选择可替代 DINO 缓存命中的 GPU 等待。图像 H2D 复用单列。无有效投影相机仅为 Control/Gate 开启候选，P-Asym 已会按已选相机编码，Local Attention 缺少该裁剪合同。有效机制至少达到预登记的 3% 短窗墙钟收益，且准确性通过，才参与组合或复测。观测不代表已取得提升。
- **二阶段** 只组合独立通过且兼容的机制。通过的组合须相对最佳单项有净收益。关键配置换到另一张物理 GPU，在同卡重跑原评测基准和候选；原基准本身也要对上第一轮逐点输出。并行的任务 ID、实际交叠时间、配额、CPU/内存/I/O 压力与可用内存见回执。如果共享资源负载解释不了差异，可用预先登记的 `--solo-crossover` 同卡复测，再批准结果。
- **三阶段** 独立按 case 选择通过筛选及交叉复测的候选跑 6019 帧。默认同卡新跑完整原评测与候选。预测和混淆严格一致、全量墙钟收益达门槛后才有通过回执。用可信历史对照时，全量只验证正确性，性能只声明新短窗和交叉证据。模型或相机条件未通过时继续采用相应原评测。
- **测量口径** 普通计时从模型装载后真实 TTA 开始，含冷启动首帧、不加 profiler。计时包括对应工作流 I/O 和相同分层统计，另报直接墙钟、完整含审计墙钟、取数、峰值显存和审计用时。原生基准保留既有写盘和日志开销，流式臂实时累计。模块/CUDA 诊断独立使用现有性能工具的短窗，在专项释放双卡资源后另开命令。以 frames/s、原始 points/s 和绝对耗时判定收益。

若历史文件仍齐全且已有可信的同期身份记录，可在首次启动和恢复时加入 `--history "$launch/reference_index.json"`。索引是 `{"control":"/home/jovyan/zzx/.../reference.json"}` 一类映射。每份参考 manifest 包含：

- `schema: ditr_eval_study_reference_v1` 和 `identity`。身份按专项 `request.json` 的 case 定义，含原训练 ID、模型、条件、训练协议、权重/配置/验证索引/有序 token 的摘要和上游 SHA。
- `frames`、`frames_sha256` 和 `predictions`。`frames` 是带有完整有序 `frames` 数组的原始证据，含每帧 token、点数、分片数、模型点数、`raw_sha256`、`tta_sha256` 与 `prediction_sha256`。预测目录每个 token 应有 train ID 一维 `<token>_pred.npy`。
- `counts` 和 `metrics`。count 范围含 frames/points/fragments/model_points，指标使用 16 类原点混淆、逐类和路由/距离分层。

现有回执只有权重路径和大小时，不能补填同期摘要。用默认的新全量基准。参考目录只由推理后的比较器读取。新评测输出根为空，候选始终从模型前向计算。对照所需预测临时保留为 uint8。验收后仅清理专项自建的重复数组，保留原点统计、逐点差异数、每帧摘要和所有历史产物。

## 4. 恢复、结果带回与版本决定

若控制器异常退出，先看 `study.log`、专项 `status.json` 及每次尝试的回执。不要停止仍在运行的评测。继承锁释放且两卡空闲后，用相同命令追加 `--resume`。已获完整控制器回执的任务复用，控制器中断时尚未确认的任务用新尝试目录重新登记，旧证据保留。专项会核对同一维护、原队列、代码、权重、输入与计划。任务失败或 OOM 留下日志与原因，只影响对应依赖。正式队列保持暂停，直到用户执行最后一步。

~~~bash
python -m json.tool "$out/status.json"
python - "$out/acceptance.json" <<'PY'
import json, sys
for case, result in json.load(open(sys.argv[1]))["cases"].items():
    print(case, result["frozen_eval_id"], result["acceptance"])
PY
~~~

从 `acceptance.json` 带回每个 case 的验收、临时预测清理状态和 `resources.jsonl` 的轻量竞争摘要。原点证据在各尝试的 `frames.json`。记录实际代码 SHA、权重摘要、GPU/并行任务、帧点数、完整 TTA、逐点差异、混淆矩阵、各类 IoU、mIoU 和分层。禁用大规模预测归档。

以下入口批准或撤回一个**独立替代评测结果**。它按冻结评测任务 ID、权重及协议身份去重和追踪，复用已验收的 6019 帧结果。只有已通过的相同模型及相同相机条件可以选择。新权重、版本或条件需新验证。运行中的 Phase 4 永远沿用自己的冻结评测程序，独立版本不会改变或补写它的任务状态。

~~~bash
python -m pointcloud_lab.eval_study version --out "$out" --case control \
  --id eval_control_v1 --authorize
# 回退独立复用决策
python -m pointcloud_lab.eval_study version --out "$out" --case control \
  --id eval_control_rollback_v1 --authorize --rollback
~~~

专项结束或用户决定停止等待时，确认两个专项进程树均自然退出。单独释放维护，再执行原恢复。资源锁持有期间释放会被拒绝。该过程无自动恢复，也无冻结代码切换。

~~~bash
python -m pointcloud_lab.maintenance --run "$run" release --id "$maint" --authorize
bash scripts/resume_campaign.sh "$run"
~~~
