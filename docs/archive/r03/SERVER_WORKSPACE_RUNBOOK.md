# 服务器目录治理与只读审计

项目根为 `/home/jovyan/zzx/pointcloud`。长期保留主仓库、`runs/`、固定上游、原始数据和已有对外登记的绝对路径。新增项目内部目录如下。

| 位置 | 用途 |
| --- | --- |
| `workspace/recovery/` | 针对一次恢复的独立检出。活跃恢复已在 `20261206/`，使用提交 `5f27cc9` |
| `workspace/worktrees/` | 后续 PR、源码审查、兼容环境试验的独立工作树 |
| `workspace/third_party/` | 固定作者仓与独立上游源码 |
| `workspace/resources/` | 数据登记、模型、缓存、独立环境和预处理产物 |
| `workspace/sync/` | 独立轻量回执发布检出 |
| `workspace/archive/` | 审查通过后保留的历史树、镜像和审计报告 |
| `workspace/tmp/` | 本次工具产生的临时文件、构建临时目录 |

Git 忽略 `/workspace/`、`runs/`、模型权重、数据、完整日志和本地注册表。保留 `/home/jovyan/zzx/` 的其他科研项目。既有 `runs`、锁、环境和数据可以保留原路径，资源注册表引用实际只读位置。

## Windows 工作区治理

Windows 项目根为 `G:/postgraduate/大论文/github_pointcloud/`。主工作树 `pointcloud` 当前属于 Antigravity 本地研究分支，Codex 的 `pointcloud_research_r03`、Claude 恢复目录 `pointcloud_claude_recovered` 及其他研究树共同登记在 Git。当前登记九个工作树，现有树保留原位置。新 worktree 通过 Git 在项目内统一的 `workspace/worktrees/` 建立，名称用负责人和实际分支，如 `codex-core-next`，避免同一分支被多处检出。固定第三方仓、可复用权重、临时日志、旧归档分别放入 `workspace/third_party/`、`workspace/resources/`、`workspace/tmp/`、`workspace/archive/`。同时保持既有数据、已发布权重及排障 Git 快照的原绝对引用。

共同仓库运行 `git worktree list --porcelain` 确认工作树登记，逐树运行 `git --no-optional-locks -C <path> status --short --branch`，与固定远端分支核对再决定后续迁移。Git 自身的 worktree 操作受其注册关系约束；当前只读盘点，其他研究分支由原负责人维护。若准备用主工作树下的 workspace，先在该 checkout 运行 `git check-ignore workspace/worktrees/probe`。尚未包含忽略规则的研究分支可采用同一个 `github_pointcloud/workspace`，保留其它分支的独立文件。

## 只读检查

在最新版 PR #3 的独立检出中执行。以下命令打印到 stdout。活动期先做小额主路径检查，先查看实际终端输出再决定是否扩大样本。运行命令不读取 CUDA、下载文件或扫描其他科研项目。两个 PID 来自 16:32 用户观察，后续以当前回执登记的 PID 替换。

```bash
cd "$lab"                                      # 新的、已核固定版本的独立检出
base=/home/jovyan/zzx/pointcloud
active="$base/runs/phase4_full_20261130_r01"
nice -n 15 ionice -c 3 python -B -m pointcloud_lab.workspace_audit \
  --scope primary --entries 100 --depth 2 \
  --pid 2912476 --pid 2912483 \
  --reference "$active/queue.json" \
  --reference "$base/workspace/recovery/20261206/configs/paths.local.json"
```

全目录调查采用同一入口。放在低 I/O 时间，`--entries` 是每个候选的条目上限，`--depth` 不含候选根。使用 `--cache` 单独登记 shell 中已经查明的 HF、Torch 或资源目录，限定在 `/home/jovyan/zzx/`。对实际已发现的冻结快照、Git 启动入口、资源 JSON、历史恢复脚本追加 `--reference`。此开关可用于本项目 Python/JSON/Shell 等 UTF-8 文本，单文件上限 8 MiB。大型快照只取已知 key/入口，或在低负载时分段离线审查。

```bash
nice -n 15 ionice -c 3 python -B -m pointcloud_lab.workspace_audit \
  --entries 180 --depth 3 --reference "$active/queue.json"
```

遍历中的大小是已见文件逻辑字节，跳过 `.git` 内部、链接目标及超限后代。Git 显示 HEAD、common dir、各工作树、跟踪修改和居于本地的远端跟踪分支差值；上游为空、超时、存在限制均为证据未足。输出包含候选绝对路径引用、软链接和限定环境路径，发布前只把审查过的轻量摘要写进 PR。检查唯一资产时，在低负载窗口对该资产及明确的副本逐个核对文件大小、真实路径、inode 和 SHA-256，并读取训练 provenance 与 checkpoint/optimizer 记录。对待归档 Git 工作树用 `git --no-optional-locks -C "$candidate" status --short --untracked-files=normal` 和 `git ... worktree list --porcelain` 再核未跟踪内容。`git ls-remote` 只能确认指定分支当前远端 SHA；远端已移动时经独立检出拉取比较提交可达性。审计脚本从本地结果无法确认名称所有权、文件唯一性或全部动态引用，缺证据一律保留。

对于 `scripts.audit_frozen_resources`，服务器只有异常文案，原失败命令的 cwd、`sys.path`、`scripts` 来源未留档。同名普通包抢先解析和从仓库外启动都能独立重现类似故障。已给审计加项目命名空间入口；`scripts` 模块和直接文件仍可用。在将来独立检出诊断时可以对比下面输出与所选 `lab`，`python -I` 或指定解释器会有不同的搜索规则。

```bash
cd "$lab"
python -B -c 'import importlib.util,os,sys; spec=importlib.util.find_spec("scripts"); print(os.getcwd(),sys.executable,sys.path); print(spec.origin if spec else None, list(spec.submodule_search_locations or ()) if spec else [])'
python -B -m pointcloud_lab.resource_audit --progress "$receipt" --paths "$paths"
python -B "$lab/scripts/audit_frozen_resources.py" --progress "$receipt" --paths "$paths"
```

其他 `python -m scripts.*` 入口从选定检出根执行，例如 `check_litept_resources`、`check_research_upsamplers`、`prepare_vino` 和 `vino_online`。直接运行这些脚本仍按老接口从检出根使用 `PYTHONPATH="$lab"`；本次只为资源审计增加了可移植的直接文件入口。正在运行的恢复版不需更新。

## 历史路径待审清单

表中简称 `W` 表示 `/home/jovyan/zzx/pointcloud/workspace`，原路径均相对 `/home/jovyan/zzx/`。用途是核查线索。所有目标为讨论草案，只有 105 项自然终态、回执可恢复性确认并与用户讨论后，才考虑实际副本、登记或迁移。

| 原路径 | 建议新位置 | 主要风险／兼容路径 | 验证及回退 |
| --- | --- | --- | --- |
| `pointcloud` | 保留原位 | 主仓、锁、绑定 runs、冻结代码 | 核 Git common dir、原 run 路径与平台启动记录；原位为回退入口 |
| `pointcloud_data` | 先保留原位，若确认为项目独占可登记到 `W/resources/datasets` | 共享磁盘、其他项目、数据和标定绝对路径 | 核挂载、所有权、manifest、点顺序和最小帧；恢复原注册表及原挂载 |
| `pointcloud_continuous_r01` | `W/archive/continuous-r01` | 终态窗口权重、PTv3 与 r02 复用；保留原 checkout 与 run 路径 | 核 run 与上传的终态 ID、最佳权重及缺图条件；恢复原启动引用 |
| `pointcloud_eval_opt` | `W/worktrees/eval-opt` | PR 分支/full gitdir 和旧性能脚本 | 核 clean、upstream、PR HEAD；恢复原树和原 code-root |
| `pointcloud_eval_opt_runs` | `W/archive/eval-opt-runs` | 定位性能比较的独立 run、日志、相同权重 | 对账检查点 SHA、评测统计和输出清单；恢复原 run 路径 |
| `pointcloud_perf` | `W/archive/perf` | profiling 输出及固定性能评测参数 | 核日志、provenance 和独有 trace；保留原目录作回退 |
| `pointcloud_perf_defer` | `W/archive/perf-defer` | 延迟任务与脚本引用 | 核待办、调度依赖和跟踪差异；恢复原环境变量 |
| `pointcloud_ptv3_official` | `W/third_party/ptv3-official` | 官方源码、数据链接、50 轮原协议和权重 | 按作者提交、配置、权重摘要、80.62 回执对账；旧上游路径仍可读 |
| `pointcloud_r03_admission_ab0dd777` | `W/archive/r03/admission-ab0dd777` | 维护准入和失败诊断快照 | 核维护 ID、日志与独有补丁；以旧 snapshot 和原目录恢复 |
| `pointcloud_r03_diagnostic_repair_01` | `W/archive/r03/diagnostic-repair-01` | 首步处理、重复评测源码血缘 | 核实际有效代码、HEAD/dirty 与真帧回执；保留旧源码与配置登记 |
| `pointcloud_r03_hotfix` | `W/archive/r03/hotfix` | 热修复可能含未提交文件 | 查工作区改动、补丁与子进程 code-root；保留原树 |
| `pointcloud_r03_poolfix` | `W/archive/r03/poolfix` | 池化修订、74 个任务中的权重资格 | 核 c17e194 与源码/依赖、配置快照及真正生效版本；保留旧权和原目录 |
| `pointcloud_repro` | `W/worktrees/repro` | Git 关联上游、数据或权重相对链接 | 核 Git common dir、真实目标、权重恢复；恢复原 checkout 引用 |
| `pointcloud_research_r03` | `W/worktrees/research-r03` | Draft PR #3 和本地工作进展 | 核 PR HEAD、tracked 和 untracked、未推提交、测试入口；保留原树 |
| `pointcloud_results_sync` | `W/sync/results` | 可能含未推原始回执、collector 配置 | 逐个比较 GitHub 回执和本地摘要，核清敏感内容；保留旧同步检出 |
| `DITR_diagnostics_f66d1da` | `W/third_party/ditr-f66d1da` | DITR 诊断和训练可能共享固定上游路径 | 核完整版本 `f66d1da…`、实际导入、配置 SHA 和资源解析；保留旧登记 |
| `litept_repro` | `W/third_party/litept`，模型及环境可登记在 `W/resources/litept` | 源码、作者权、PointROPE ABI、缓存和预处理 | 核作者 pin、原生配置和文件哈希；沿用既有资产与旧登记 |
| `receipts-continuous-*` | `W/sync/continuous-*` | 窗口只有本地上传树时不可清 | 核是否存在 remote/main 对应原件且无未推提交；保留原目录 |
| `receipts-dec06-*` | `W/sync/dec06-*` | 可能含 16:32 以后未上传证据 | 按观察时间和 manifest 对账；保留原目录 |
| `receipts-metrics-*` | `W/sync/metrics-*` | 场景混淆矩阵或指标增量 | 核帧集、条件、来源 SHA 及同步状态；保留旧检出路径 |
| `receipt-collector-*.py` | `W/archive/collectors/`，新脚本随仓库 `scripts/` | 内容版本与 cron/脚本绝对引用 | 对比脚本摘要及登记任务；旧路径保留并检查启动者 |

合法边界后的迁移顺序是固定旧路径 → 确认唯一及未推资产 → 复制或新建已核固定工作树 → 在新配置校验解析、原权重 SHA、回执及断点 → 按批准逐项处理旧路径。Git 工作树用 Git 自身命令建立；若已有手工改动，由操作者单独审查 `git worktree repair`。文件兼容别名只有在链接不改写冻结源码、挂载及 `realpath` 断言通过后才可批准，原路径为默认回退。任何不明依赖保持停止迁移状态。

将来新建检出、临时回执和资源可用下列根。示例由操作者在获准写入的时段使用。

```bash
base=/home/jovyan/zzx/pointcloud
mkdir -p "$base/workspace"/{recovery,worktrees,third_party,resources,sync,archive,tmp}
sha='<已核对的完整 PR #3 提交>'
lab="$base/workspace/worktrees/research-$(date -u +%Y%m%d_%H%M%S)"
git -C "$base" worktree add --detach "$lab" "$sha"
export TMPDIR="$base/workspace/tmp"
```

[当前运行观察](../../../records/experiments/phase4_full_20261130_r01/receipts/recovery_20261206.reported.json) · [回执同步](CONTINUOUS_CAMPAIGN_RUNBOOK.md#查询与上传) · [资源与数据准备](RESOURCE_PREPARATION_20261206.md)
