# 下一阶段实验执行计划

本轮只审查与规划。执行须另获批准，使用独立检出及独立运行目录。当前 Phase 4 冻结任务继续执行。现有 Phase 5 训练控制器要求 `--after` 指向实际前序项目批次的终态回执，再按项目锁准入。评测效率专项的授权维护排空适用其自身流程。本计划不使用该专项的权限启动训练。 [复用及锁检查](../pointcloud_lab/phase4_campaign.py#L737) · [PTv3 核验](PTV3_OFFICIAL_PARITY_AUDIT.md)

## P0　基础可靠性

先在 GitHub 复核 DITR 已有 clean 结果。三者均使用自有 10 轮末轮权重、全相机、6,019 帧和一次几何增强。结果是已有正式服务器回执。确认初始化血缘、权重可读性、每帧点序及协议匹配后，才在后续主表中标作配对可复用。

| 任务 | mIoU | 尝试 / 成功 / AMP 跳步 | 处理 |
|---|---:|---:|---|
| `EXP-L1__screen_control_clean` | 82.58% | 46880 / 46861 / 19 | 保留 10 轮项目多模态锚点。 [评测回执](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/jobs/EXP-L1__screen_control_clean.json) · [训练回执](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/jobs/EXP-L1__screen_control_train.json) |
| `EXP-L-RECOVERY__medium_gate_clean` | 82.52% | 46880 / 46861 / 19 | 保留 Gate 现有结果。 [评测回执](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_gate_clean.json) · [训练回执](../records/server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/jobs/EXP-L-RECOVERY__medium_gate_train.json) |
| `EXP-L-RECOVERY__medium_center_select_clean` | 82.40% | 46880 / 46862 / 18 | 保留 Center Select 现有结果。 [评测回执](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/jobs/EXP-L-RECOVERY__medium_center_select_clean.json) · [训练回执](../records/server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/jobs/EXP-L-RECOVERY__medium_center_select_train.json) |

这三个 clean 点估计未给出 Gate 或 Center Select 超过 Control 的证据。后续候选按匹配权重、预算、评测点集及缺模态或边界条件的实际结果选入。当前无需重复训练三组。已归档快照不是当前资源空闲证明。 [冻结结果索引](../records/experiments/phase4_full_20261130_r01/README.md)

| 条目 | 直接对照与唯一主要变化 | 放行证据 |
|---|---|---|
| `STAGE1-DIAG-05` | 共用 Control、`valid_pool` 历史 CSR/当前 masked Max、`valid_both` 历史 CSR/当前 masked Max，共五臂。各方法内部只改变 masked Max 后端 | 记录相同首批样本及输入摘要。见证非空合法视觉与隔离的非法视觉。不接受只有前向成功或全部不可见的空验证。Control 和待放行的当前后端须有有限 loss、AMP unscale 后有限梯度、实际成功更新和可见/无效视觉隔离证据。历史 CSR 臂用于复现及定位，首次失败也作为对照结果如实保留。若唯一问题是覆盖不足或出现一次可解释 AMP 跳步，只为对应配对批准至多三次尝试，按首个成功更新及首个尝试分别记录。冻结两项失败及其阻塞关系留在冻结队列。 |
| `b9_fresh_lidar` 资格 | 固定 DITR 配置下的随机 PTv3，真实训练不接图像及教师。记录冻结源码 SHA、发布配置哈希、实际 split/token、原始点标签对齐 | 复用 legacy info 前先按审计数据清单验明身份。使用现成 `real_ditr_smoke` 检查一个真实帧的点标签、有限 loss、点主干梯度及语义头更新和严格重载。RGB 扰动隔离已有 CPU 模拟证据。真实烟测通过才派发两轮，首个实际 Batch 6 的训练回执要核对初始权重为空、DINO 可训练参数为 0。 |

离线预览和获批后的真实冒烟入口如下。命令在独立 `/home/jovyan/zzx` 检出运行，沿用已经核准的服务端 Python 环境及路径配置。 `prior` 只是首个前序示例，后续使用实际前序正式终态批次。

~~~bash
suite=configs/training/phase5_heterogeneous_suite.json
prior=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01

python -m pointcloud_lab.campaign --plan "$suite" --group STAGE1-DIAG-05 \
  --preview --preview-details
python -m pointcloud_lab.campaign --plan "$suite" --group STAGE2-PT-01 \
  --method b9_fresh_lidar --preview --preview-details

# 获批、前序终态且锁核验后，先执行以下独立任务之一，随后核查回执。
bash scripts/start_campaign.sh phase5_p0_first_update_r01 --plan "$suite" \
  --group STAGE1-DIAG-05 --after "$prior"
# 正式 Phase 5 控制器使用全局项目保护锁，真实冒烟在其释放后执行。
prior="$PWD/runs/phase5_p0_first_update_r01"
python -m pointcloud_lab.unified_runner --mode real_ditr_smoke \
  --paths configs/paths.local.json --protocol configs/training/phase5_autonomous_training.json \
  --method b9_fresh_lidar --gpu 0 --after "$prior" --out "$PWD/runs/phase5_ptv3_smoke_r01"
~~~

冒烟是资格检查，不是二轮结果。若首步诊断有单个失败，先复核是否影响纯点路径。P0 诊断结果仅决定相关视觉机制是否进入 P2。 [有效池化现有手册](PROPOSAL_RUNBOOK.md#视觉候选数值验证)

## P1　独立纯点云

### 2 Epoch 初筛

- **目的**为验证真实流水线、端到端权重血缘和原点分割评测。首轮单独预览 `STAGE2-PT-01 --method b9_fresh_lidar`，只有 1 训、1 评。若官方 LitePT-S 固定源码、扩展 ABI 及真实算子预检都已就绪，可改为 `--method autonomy_lite_only`，自动加入 PTv3 直接对照。两臂都是随机初始化，只换点主干。
- **生效协议**为单卡 Batch 6、Seed 20261101、Workers 16 和 Prefetch 2 请求值、原生训练增强、AdamW 与 OneCycle。H800 间切换或者并行不改变 batch、LR、seed、数据及预算。两轮完整训练使用 6,019 帧原点单增强评测。采集全部采样分片。每轮在 28,130 帧时有 4,688 个尝试机会，两轮 9,376。
- **通过条件**为完成注册训练和评测、所有样本的来源与原点支持相符、`attempts = optimizer_updates + amp_skipped_steps`，更新/梯度和损失证据正常。保存末轮权重，严格重载，以相同 checkpoint 对同帧复核预测及 inverse。记录固定 16 类混淆矩阵、IoU/支持，以及全量 mIoU。每类指标必需有原始点支持记录。对权重已可恢复的短训，获批后可在独立短程测试检查同一协议的中断点续跑，核对下一批次、LR、scaler、成功更新计数和严格重载。80.3% 不是两轮放行阈值。

~~~bash
# prior 更新为符合入口要求的实际前序项目队列。独立 smoke 需完成并释放锁。
bash scripts/start_campaign.sh phase5_ptv3_2ep_r01 --plan "$suite" \
  --group STAGE2-PT-01 --method b9_fresh_lidar --after "$prior"
~~~

### 50 Epoch 充分训练

两轮验收并另获批准后，从新随机初始化建立 50 轮 OneCycle，保持单卡 Batch 6、Seed 20261101 和同样数据增强。两轮 checkpoint 只保留作为短训证据，50 轮的中断只恢复本次 50 轮任务的断点。以 28,130 帧估算 234,400 次尝试，使用实际成功更新数解释训练预算。

| 情况 | 运行方式 | 验证登记 |
|---|---|---|
| LitePT-S 已通过预检、两臂短训齐全 | 预览 `STAGE2-PT-01-FULL --method autonomy_lite_only`，2 训 2 评，经同一控制器分别给两张 H800 各一项 | 两臂末轮分别做等协议的完整 val，唯一主要变量是点主干 |
| LitePT-S 资源仍缺 | 按下方方式生成仅含 `STAGE2-PT-01-FULL-PTV3` 的独立计划。保留原有完整配对定义 | 1 训 1 评，建立项目锚点。日后要配对时先检查其训练与评测协议是否严格匹配，匹配时复用，确认不了才安排独立且明确的新臂 |
| 需要十组尺度/翻转评测 | 固定同一个末轮权重。独立输出目录使用私有评测配置副本，只替换 `data.test.test_cfg.aug_transform` 为官方十组。先在小帧集检查生效配置、`test_aug_count=10`、分片、原点逆映射及混淆矩阵，经原项目锁保护后再评全量 | 记录所用基础配置与改动哈希、PTv3 权重 SHA、数据及点序。保留原项目单增强锚点。用十组 TTA 比较两臂时必须用相同十组，CPU 预览不能证明 GPU 数值等价 |

默认评测继承 DITR 归档的一组零角旋转。此配置可作为完整原点单增强项目基准。50 轮如果采用显式十组 TTA，也应单列成绩，避免和一组增强的线上锚点混写。若两个协议间只对比 TTA，直接复用相同权重，不训练新模型。因现有控制器的 `--paths` 将同一配置同时传给训练和评测，单独批准的十组复评以评测专用路径配置副本连接既有终态训练目录，随调度使用受同等全局锁保护的独立评测步骤。不得替换或覆盖 DITR 配置。

~~~bash
# 只有在选择单臂 50 轮时，才在独立检出生成配置。此段不派发 GPU。
mkdir -p runs/_plans
solo="$PWD/runs/_plans/phase5_ptv3_50ep_r01.json"
python - "$suite" "$solo" <<'PY'
import copy
import json
from pathlib import Path
import sys

suite = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
full = copy.deepcopy(next(stage for stage in suite["stages"] if stage["id"] == "STAGE2-PT-01-FULL"))
full.update(
    id="STAGE2-PT-01-FULL-PTV3",
    protocol_id="autonomous_ptv3_scratch_50ep",
    pairs={"b9_fresh_lidar": "b9_fresh_lidar"},
    require_complete_pairs=False,
)
with Path(sys.argv[2]).open("x", encoding="utf-8") as output:
    json.dump({**suite, "stages": [full]}, output, ensure_ascii=False, indent=2)
    output.write("\n")
PY
python -m pointcloud_lab.campaign --plan "$solo" --group STAGE2-PT-01-FULL-PTV3 \
  --method b9_fresh_lidar --preview --preview-details

# 预览确认 50 轮 1 训 1 评，单独授权后指向最新已终态的前序队列。
bash scripts/start_campaign.sh phase5_ptv3_50ep_r01 --plan "$solo" \
  --group STAGE2-PT-01-FULL-PTV3 --method b9_fresh_lidar --after "$prior"
~~~

配对 50 轮选择 `--plan "$suite" --group STAGE2-PT-01-FULL --method autonomy_lite_only`。首批只使用 20261101。官方 80.3% 仅为外部参照，按 [可比条件](PTV3_OFFICIAL_PARITY_AUDIT.md#数据资格与官方-803-的使用范围) 标记。

## P2　融合与自主架构

P2 从 P0 的真实首步和 P1 的独立基线资格取得放行证据。先前已有的匹配短训、缺图评测和足以判定的单机制结果应先复用。50 轮之后若 GPU 和控制器可用，按以下顺序提交少量配对。每轮复核后再批准后续。

| 次序 | 待选实验 | 直接配对、权重与选择条件 |
|---|---|---|
| 1 | A1 稀疏同步，`STAGE1-A-SYNC --method autonomy_a_sync` | 先查 `STAGE1-DIAG-04` 同权重 A0/A1 对 CPE、梯度、逆索引和严格加载的证据，必要时补真实诊断。之后 `control ↔ autonomy_a_sync` 使用同一兼容 DITR 初始权重及相同 2 轮协议，唯一主要变化是稀疏特征同步。历史十轮 clean 分数用于背景。 |
| 2 | `STAGE2-FUS-01 --method autonomy_b_oneway` | 先比 `autonomy_b_shared ↔ autonomy_b_oneway`，两臂采用等预算的项目随机点初始化协议，只改变交互方向。如果真实回执支持，再以 single-direction 为直接对照测试 bidirectional。已有 shared/oneway 的匹配结果复用。梯度隔离和辅助监督仍各自单列。 |
| 3 | `STAGE4-ARCH-CORE`，然后按需补 `STAGE4-ARCH-MVP` | CORE 的四臂是同预算随机点初始化的 A、B、C、C-Fast。A 使用 `autonomy_a_fresh` 与第 1 步继承初始化分开登记。B 用已验证的单方向对照筛选双向。C 验证纯点输出及可选视觉修正，要求同权重零有效视觉路径与独立点头一致。C-Fast 与 C 公平比较时只更换 LitePT-S 点主干。未通过 LitePT 原件/CUDA 资格时用 `--method autonomy_c` 只选 A/C 或另选 B 的配对。 |
| 4 | 竞争候选组合 | CORE 与 MVP 的共同 4 训、20 评完全复用。只在已完成的单机制配对中选择有实际比较证据的候选，以相同 direct control、seed、训练预算及原点协议先做小规模组合。附加辅助头、梯度保护、图像缺失训练作为独立增量。 |

A/B/C 的训练路径不同，ARCH 组给出架构竞争结果，单机制归因以各自配对为依据。优先从共享控制、单向、双向、零视觉 / 有视觉残差等有可追踪作用链的比较入手。clean 之外另看原始点集上的缺模态、覆盖分层及按类代价。当前不指定最终架构。 [原矩阵](EXPERIMENT_MATRIX.md) · [Phase 5 阶段定义](../configs/training/phase5_heterogeneous_suite.json)

## GPU 0/1 与恢复

- 所有任务都留在同一已获批准的项目队列或经过同一锁约束的预检入口。控制器同时占项目保护锁并对各物理 GPU 独占派发，限定 0/1，每卡至多 1 个训练或评测。当前正式任务自然结束，前序终态和锁检查后才从独立检出启动。GPU 资格检查只限 0、1。
- P0 的五个诊断中两卡可先领 Control 与第一项新后端诊断，完成就领取下一就绪臂。独立真实冒烟使用 1 卡且很短，避免单独启动第二控制器与前一批次竞争。P1 对照齐备时两卡分别执行 PTv3、LitePT。只剩 PTv3 时其评测依赖训练，空闲卡可由**同一获批控制器**领取无依赖且已放行的项目任务。没有合格就绪任务时空闲，避免自动开启 P2。P2 A0/A1、B 的共享/单向、A/C 分批由两卡各执行一臂，训练结束后动态领取依赖满足的评测。计划中卡号可以互换，实际以派发记录为准。
- 记录 `queue.json` 中的 `resources.dispatches`、`progress.json`、各任务 `provenance.json`、`summary.json`、训练 `trajectory.jsonl`、评测 `runtime.json` 及运行 stdout。至少取物理 GPU、候选与并行任务、起止/终态、实际加载资源、峰值显存、秒/step、训练帧/s 与采样点/s、评测原点数和墙钟、成功及跳步。原样保留失败和阻塞记录。混合并行期间关注共享 CPU、内存和 I/O。之后若比较速度，再用相同批量和协议配对换卡，保留单卡参考。
- 中断用 `bash scripts/resume_campaign.sh <run_id>` 读取原运行快照，接管存活进程和可恢复的同协议断点。确认 `model_resume.pth` 与末轮 `model_last.pth` 的用途、哈希及落盘状态。不要用同 ID 创建第二个控制器或把两轮 checkpoint 接成五十轮。所有运行文件保存在 `/home/jovyan/zzx` 内独立目录。 [项目运行恢复](CAMPAIGN_RUNBOOK.md)

## 本地验证与待验收

| 离线预览 | 已验证展开 |
|---|---|
| `STAGE1-DIAG-05` | 5 个 GPU 诊断节点，每臂默认仅做首次尝试 |
| `STAGE2-PT-01 --method b9_fresh_lidar` | 2 Epoch，1 训 1 评，point_only 评测有明确训练依赖，单增强 |
| 原 `STAGE2-PT-01-FULL` | 单臂被现有配对资格拒绝。按 LitePT 臂选择时静态 2 训 2 评，资源可用性留待运行前核验 |
| 建议的 `STAGE2-PT-01-FULL-PTV3` | 50 Epoch，1 训 1 评，评测继承路径配置。示例仅在本地展开，未加入项目默认队列 |
| `STAGE1-A-SYNC --method autonomy_a_sync` 与 `STAGE2-FUS-01 --method autonomy_b_oneway` | 各 2 训 10 评 |
| `STAGE4-ARCH-CORE` | 4 训 20 评，含资源就绪后的 C-Fast |

四套定位用 CPU 测试（`test_autonomous`、`test_phase5_behavior`、`test_competitive`、`test_training`）共 36 项，35 通过、1 项因其指定的独立冻结源码 fixture 目录缺失而跳过。另跑 `pointcloud_lab.unified_runner --mode mock_ditr_e2e --method b9_fresh_lidar` 通过，观察到点主干非零梯度、语义头更新、RGB 扰动无差异和严格重载一致。这些是模块、调度和模拟梯度证据。正式执行仍需用户批准，真实 CUDA、实际资产身份、恢复、十组 TTA 及 2/50 轮结果待真实回执。
