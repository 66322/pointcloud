# 服务器实验结果上传入口

此目录是服务器到 GitHub 的轻量证据收件箱。按 run_id 和服务器观察时刻追加，不修改原运行目录。上传不等于已分析、正式归档或完成整个队列。已分析的历史回执仍在 [experiments](../experiments/README.md)，研究结论仍在 [analyses](../analyses/)；不迁移、不重复上传旧证据。分析者按 [AGENTS.md](../../AGENTS.md) 核查并更新正式记录，总结引用本目录的原始证据和提交，不复制相同大型内容。

## 推荐使用方式

1. 在服务器独立的同步检出（例如 `/home/jovyan/zzx/pointcloud_results_sync`）更新 main。不要在活动训练目录拉取或提交，不启动第二个 GPU 控制器。
2. 已有上一轮生成的 `phase4_completed_日期时间.json`、只读审计 JSON 或资源回执时，直接复制到 `records/server_uploads/<run_id>/<观察时间>/`。已有目标不得覆盖。观察时间为服务器实际生成结果时刻，不把上传时间当查询时间。
3. 对当前活动队列的终态单项，可在独立检出复用 `python -m pointcloud_lab.export_record --run ... --job ... --record ...`。对整体未结束的队列不执行整批正式导出。进度快照只读，与终态证据分开。
4. 检查待提交文件，确认无隐私信息和大文件后，只提交本次目录；正常 push main，不 force push。公开仓库中的数据任何人可见，凭据、原始数据、权重、逐点预测、完整训练日志、机器绝对路径和其他用户信息不得上传。必要时在独立副本中脱敏并说明，原件留服务器。
5. 通知 ChatGPT/Codex “读取 GitHub server_uploads 最新结果”。分析者先看最新时间目录及已归档记录，核对 run_id、执行版本、观测时刻、实验协议和状态；缺失字段不推测。

## 目录约定

```text
records/server_uploads/<run_id>/<YYYYMMDD_HHMMSS_microseconds_UTC>/
  progress.json                 # 观察时刻、各状态/类型计数
  comparison.csv                # 旧回执或经审核的既有轻量比较表
  completed.json                # 可选：已完成任务摘要合并文件
  jobs/<job_id>.json            # 或拆分的小型摘要
  jobs/<job_id>/                # 或 export_record 终态单项证据包
  audit.json                    # 可选：脱敏的冻结队列审计
  resources.json                # 可选：仅本项目、GPU 0/1 的资源回执
```

无需每个目录包含所有文件。优先使用可直接读取的 JSON/CSV/短文本，不使用压缩包，不上传模型权重和全量预测。优先上传新增或更正的单项；进度快照可独立更新，旧快照保留。JSON 太大时按任务拆分。所有实际观察时间、运行版本、条件和数值保留来源；未知为 null。


## 一键收集（推荐）

在独立同步检出中执行（不会启动训练、修改原队列或自动推送）：

```bash
cd /home/jovyan/zzx/pointcloud_results_sync
git pull --ff-only origin main
run=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
dest=$(CUDA_VISIBLE_DEVICES='' python scripts/collect_server_receipts.py --run "$run")
echo "$dest"
git status --short -- "$dest"
command du -sh "$dest"
```

收集脚本以原子目录发布 V2 快照。历史相同单项引用已上传文件，终态单项有变化才新增。冻结选择、已记录的复用 ID、版本、训练预算、AMP、逐类和分层取自小型结构化产物。使用 `python -m pointcloud_lab.receipt_index --run-id phase4_full_20261130_r01` 生成历史状态、方向和经过协议匹配的差值。V1 快照仍可读。队列读取期间发生更新会标记 `queue_unchanged_during_read: false`，可在新时刻重读。

最新稳定快照的逐项结果由同一索引生成。需要表格时添加 `--csv <新文件>`。表格每个终态任务一行，包含可核实的父训练、实际预算、评价指标、分层和直接对照，待执行任务留在 JSON 队列视图。更新报告时引用相同的 `--snapshot` 和原件，历史人工回传单列。

训练轨迹只读尾部 64 KiB 的至多 12 条数值记录。失败只上传分类及退出码，逐帧评测列表保留顺序摘要。大于 2 MB、非本地复用或不安全的单项附件在回执标出原因。默认只用 CPU，添加 `--gpu-observation` 可取物理 GPU 0 和 1 的利用率及显存，不查询进程。单次 GPU 采样仅反映观察时刻。多次取样与对应的训练窗口对齐后才解释稳态与训练/评测竞争。代码和数据留在服务器，上传前按下文检查公开内容。

按需添加 `--disk-snapshot` 收集实验树的逻辑、分配字节、文件数、按评测任务分项、容量预警及相邻有效快照净变化。V2 保留可选的 `disk_snapshot`，未启用时不遍历产物树。使用 `artifact_cleanup --resume-preview` 或存储手册中的完整命令查看断点保护与依赖。 [存储快照与断点预览](../../docs/RESOURCE_EXPERIMENT_RUNBOOK.md#存储快照与断点预览)

## 服务器同步命令（已有结果文件）

```bash
cd /home/jovyan/zzx
sync=/home/jovyan/zzx/pointcloud_results_sync
if [ ! -e "$sync" ]; then
  git clone --branch main https://github.com/66322/pointcloud.git "$sync"
fi
cd "$sync"
git status --short
git pull --ff-only origin main
```

下面的 `src` 必须指定实际存在、已经核查的轻量结果文件；例如之前生成在 `/home/jovyan/zzx/pointcloud_audits/` 的 JSON。目标时间以回执实际观察时刻为准；如果观察时间未知，使用文件名中的真实生成时间并保留 JSON 中的未知字段。

```bash
run=phase4_full_20261130_r01
read -r -p '已核查的结果文件绝对路径: ' src
read -r -p '回执时间目录名（含时区）: ' stamp
dest="records/server_uploads/$run/$stamp"
test -f "$src" || exit 1
[[ "$stamp" =~ ^[0-9]{8}_[0-9]{6}(_[A-Za-z0-9+-]+)?$ ]] || exit 1
mkdir -p "records/server_uploads/$run"
mkdir "$dest" || exit 1
cp -- "$src" "$dest/"
git status --short -- "$dest"
```

**先检查文件内容（公开仓库），再单独执行：**

```bash
git add -- "$dest"
git diff --cached --stat
git diff --cached --check
git diff --cached -- "$dest"
# 确认暂存区仅包含本次经过审查的结果后：
git commit -m "Upload server receipt: $run $stamp"
git push origin main
git log -1 --oneline
```

遇到 main 被推进，保留本地提交，按 [同步手册](../../docs/GITHUB_SYNC.md) 正常合并，不覆盖他人工作，不 force push。没有服务器写权限时可在 GitHub 网页上传经过审查的文件；不发送 token。

## 当前 Phase 4 入口

运行 ID：`phase4_full_20261130_r01`。已归档的 57/695 阶段回执见 [正式记录](../experiments/phase4_full_20261130_r01/README.md)。本目录创建时没有新增服务器原始结果，因此不伪造或复制此旧回执。新的服务器完整摘要、审计和资源窗口从这里接收。

现有 [Phase 4 只读审计及单项导出手册](../../docs/PROPOSAL_RUNBOOK.md#phase-4-冻结队列只读核查) 保持有效；在新同步检出运行审计或导出，目标改为本收件箱新目录即可。不要改变正在运行的队列、资源参数或冻结快照。
