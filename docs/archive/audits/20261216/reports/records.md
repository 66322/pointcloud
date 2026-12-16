# records / 实验记录 / 复现资产盘点 — `records` 报告

> 成员：`records`（task-3）｜完成：2026-12-16 17:40（Asia/Shanghai）
> 范围：main `5e0092f`、r03 `b98446e`、redesign-impl `9c08646` / redesign-mech `0c2fc36`、deepseek/refactor `a4a3a11`、deepseek/full-training `e0406ca`、codex20261213 `d0b0c09`，并核对本地未推送 commits（7283ca2/42036cd/839b0ec）、r01/r02、recovery 两分支的 records。
> 方法：以 `cleanup-staging/refs/<branch>/` 快照做全量文件清单与 MD5（见 `scratch/records/manifest.json`）、跨分支集合 diff；用镜像 git 取 commit/日期/首次引入；用 `records/analyses/*.csv`、`progress.json`、`blocked.json`、`all_job_receipts.csv` 做计数对账；逐份读取主索引与 12-13/14/15 关键文档。**未逐个打开 574 份 job JSON 的正文**（按 run/组/状态与汇总表核对，抽查 PTv3/P1/F0 等）；未访问服务器、未改仓库。
> 资产映射：`cleanup-staging/reports/records-assets.csv`（85 行，UTF-8 BOM，含 34 master_doc / 25 analysis / 20 experiment_record / 6 receipt）。

## 1. 结论先行

1. **main 上的实验/复现主索引已过时**：`docs/EXPERIMENT_MASTER.md`、`EXPERIMENT_MATRIX.md` 最后更新 12-05（`9a6ebda`），仍写“自训十 TTA 待回执”，但 `records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/PTV3-OFFICIAL-NUSCENES__scratch.json` 已含 `80.62 / mAcc 86.63 / OA 94.73 / 6019帧 / tta=10 / completed`（12-05T10:02Z）。main 的 `HANDOFF.md`、`records/experiments/continuous_r01_window/README.md`、`docs/PTV3_OFFICIAL_PARITY_AUDIT.md` 同样是旧文字。
2. **records 的最新最全集合在 `codex20261213`**（676 文件）：它是 main（546）+ `deepseek/refactor` 3 个分析表 + 12-13/14 的 17 个分析 + 12-13 回执 112 文件 + 1 个终端记录；与 `deepseek/full-training` 的 records 逐字节相同。`codex20261213/records/` 应作为统一 records 的底稿，只补 r03/redesign 独有 6 个文件（见 §3）。
3. **统一 EXPERIMENTS 的最佳底稿是 `codex20261213/docs/EXPERIMENTS.md`**（`6000e82d`；12-13 口径 574 回执/535 去重/95 训/271 评/61 诊断/288 评测）；统一 REPRODUCTION 用 `codex20261213/docs/REPRODUCTION.md`（`80f95e57`）并附 `full_training/docs/NEW_BASELINE_QUEUE.md`（R01–R08/A01）。旧式 `EXPERIMENT_MASTER/MATRIX` 已有 r03(12-06)、redesign(12-09) 两版更新，但都缺 12-11/12-13；建议整体归档并保留 r03/redesign 作为历史证据索引。
4. **账目可完全对平**（§2）：服务器 job 回执 **574** = 58 continuous + 354 phase4 + 162 redesign；`all_job_receipts.csv` **595 行** = 574 + 21 条 11 月历史；按 `run_id+id` 去重 **556** = 服务器 **535**（95 训、271 评、61 诊断、101 blocked、4 failed、3 reused）+ 21 历史。`evaluation_evidence_20261214.csv` **288** = 271 + 17 个 11 月补件（11 multi_route + 4 finetune + 2 view_assignment）。
5. **12-13 的 129 项队列已全部终态**：completed 103（训练 30、评测 73）、blocked 23、reused 3、failed 0、running 0；23 项阻塞 = 7 项历史父训练复用未获确认 + 13 项依赖失败被合并标记（无证据表明实际启动报错）+ 3 项 M1 `clean_shift_p4` 未达阈值（一致性−仅增强模糊差 +0.2453 < 0.3，差 0.0547）。73 项评测全部 6019 帧、增强数=1（**单次变换，非十 TTA**）。
6. **证据层级必须分开**：288 条评测中 **284 条来自 2/6/10 轮短训**、3 条作者权重、**仅 1 条完整自训正式评测**（PTv3 50 轮 10-TTA 80.62）；95 个完成训练里 94 个只跑 2/6/10 轮。DITR 只有作者权重复评 82.48（无独立训练）；12-13 的 30 次训练均为 2/6/10 轮短训，**无逐轮验证 mIoU、无逐步实测 LR**，只有 31,915 条抽样损失，不能据此判定最佳轮或作最终结论。
7. **12-15 的“完整训练”均未实跑**：`full_training/experiments/` 24 个方案目录、`full_training/reproduction/` R01–R08/A01 均为“待审/可入队/仅本机语法自检”，没有任何新回执；`full_training/docs/STATUS.md` 的 68 个训练位置是账面清点。唯一新增服务器证据是 H800 上 D0/F0 各 3 次更新 + 2 帧验证的探针（`ditr_pair.2zdNxDBi`），**仅存在于 STATUS 叙述，`probe.json`/`trajectory.jsonl` 未上传**。
8. **关键冲突/风险**：① 12-13 执行快照 `9c08646` 不在 codex/main/refactor 中（在 redesign-impl），`lab_git=c0cdabe` 工作区有改动且差异未上传；② refactor 的 `RESEARCH_PLAN.md`（12-10）与同分支 `REPRODUCTION/EXPERIMENTS`（12-11）互相矛盾；③ refactor `EXPERIMENTS.md` §4.2 仍把已撤回的 `coverage_overlap` 84.40 当结果，codex 版已标“已撤回”；④ codex `EXPERIMENTS.md` 内部 §7 仍写 P1 `pointwise/lss` 初始化“待回执确认”，与 §6“已确认随机初始化”矛盾，且“5 份补齐”与 §4.1“4 条补齐”不一致；⑤ codex 同一分支有新旧两份 STATUS（`docs/STATUS.md` 12-14 vs `full_training/docs/STATUS.md` 12-15）。
9. **r03/redesign 的 records 不是更新版，但有 5 类独有资产**：`phase4_research_20261209.md`、`phase4_l2_24h_20261204.md`、`claude_review_20261205.md`、`core_research_catalog_20261206.csv`，以及 12-06 的 `review_metrics_20261206.json` / `recovery_20261206.reported.json` 和更新过的 `continuous_r01_window/README.md`、`phase4_full/README.md`、`experiment_code_coverage.csv`。r03/redesign 的 server_uploads 是 main 的子集（r03 缺 12-07 的 181 文件与 redesign 12-11/12-13 回执）。
10. **建议**：records 路径/`run_id`/`job_id` 一律不改；以 codex20261213 的 records 为底，把 r03/redesign 独有 6 文件与 2 份 README/recovery 补齐；EXPERIMENTS/REPRODUCTION/STATUS/PROPOSALS 以 codex 版合并重写，旧 MASTER/MATRIX、12-11 前报表进 archive；13-15 的未实跑计划与探针缺口在总表显式标注“planned/unverified”。

## 2. records 盘面与计数对账

| 分支 | records 文件 | 构成/备注 |
|---|---:|---|
| main `5e0092f` | 546 | 25 analyses + 9 个 experiments 批次目录(含 README 共 39 文件) + 480 回执(含 README；60/366/53) + 2 TOOLING |
| r03 `b98446e` | 317 | main − 12-07 phase4(181) − redesign(53) + 4 analyses + 2 experiments 文件 + 2 README 更新（含 recovery 12-06）|
| redesign-impl `9c08646` / mech `0c2fc36` | 499 | main − redesign(53) + 4 analyses + 2 experiments 文件 + 2 README 更新；**两分支 records 完全相同** |
| deepseek/refactor `a4a3a11` | 549 | main + 3 analyses（`all_job_receipts.csv`、`experiment_registry_249.csv`、`redesign_202612_queue_inventory.json`）|
| deepseek/full-training `e0406ca` | 676 | refactor + 127（17 analyses + 112 12-13 redesign 回执 + 1 终端文件）；**与 codex 完全相同** |
| codex20261213 `d0b0c09` | 676 | 同上（逐字节相同）|
| gemini | 546 | 与 main records 相同 |
| r01/r02 | 201 / 202 | 均为 main 子集 + 1 分析差（r02 有 `phase4_l2_24h`），无独有回执 |
| recovery applied/local | 248 / 249 | main 子集；local 独有 `records/recovery/claude_uncommitted_97caeb2.patch`（转 task-6）|
| 本地未推送 7283ca2/42036cd/839b0ec | — | 均未改 `records/`（仅 docs/实验/评测/纯函数代码）；records 无新增 |

**回执对账（codex20261213 / `all_job_receipts.csv` 595 行）**

- 服务器上传 job 文件 574：`continuous_r01_window` 58、`phase4_full_20261130_r01` 354、`redesign_simple_20261210_024032` 162（12-11 的 52 + 12-13 的 110）。
- 去重（`run_id+job_id`）：556；服务器 535 = 训练 95（随机点骨干 24 / 沿用已有权重 71）、评测 271、诊断 61（CPU 22 / GPU 17 / diag_eval 22）、blocked 101、failed 4、reused 3。重复/更新 39 份 = phase4 6 + redesign 33（12-13 目录 110 新/更新 + 19 引用 12-11 + 33 替换旧摘要）。
- 21 条 11 月历史 = multi_route 12 + finetune 4 + view_assignment 2 + coverage 1 + het_d1 1 + het_p2 1；其中评测 17、训练失败 1，另 3 条为 CPU 诊断。
- 288 条评测 = 271 服务器 + 17 历史；273 条有完整 16 类 IoU；`评测变换`：单变换 269、原 TTA 17、10-TTA 2；`本次训练轮数`：2 轮 230、6 轮 15、10 轮 39、50 轮 1、作者权重 2、空 1；`证据用途`：历史短训 284、使用原权重 3、完整自训 1。
- 队列口径：249 设计登记（`experiment_registry_249.csv`）、695 Phase4 规划、184 服务器侧恢复计划（**仓库无清单**）、129 12 月实际注册、574 上传回执、535 去重项、288 评测 ≠ 都可相加。

**各 run 状态**（来自各 run 最后 `progress.json`，非实时）

| run_id | 回执/去重 | 状态 | 观察时刻 |
|---|---|---|---|
| `continuous_r01_window` | 58 / 58 | 完成 56（训 13、评 31、诊断 12），GPU 诊断失败 2 | 12-05/12-06 |
| `phase4_full_20261130_r01` | 354 / 348（6 重复） | 完成 268、失败 2、阻塞 78、待执行 347（队列 695） | 12-01…12-09（最后 12-09 03:20Z）|
| `redesign_simple_20261210_024032` | 162 / 129 | 12-11 快照：完成 26（训 7/评 19）、running 2、pending 75、blocked 23、reused 3；**12-13 终态：完成 103（训 30/评 73）、blocked 23、reused 3** | 12-11 07:02Z；12-13 14:06Z |

## 3. 分支间唯一资产 vs 重复/复用

- **codex20261213 相对 main 的 130 个新增**（17 analyses + 112 12-13 回执 + 1 终端）中，`records/analyses/all_job_receipts.csv` 是唯一覆盖全部 run 的机器总账；`evaluation_evidence_20261214.csv` 是统一评测账；`four_branch_evidence_20261212.csv`（234 项）与 `redesign_20261212_reported.csv` 是 12-12 中间快照，已被 12-13 版本取代（保留历史，不双算）。
- **codex 的 redesign 回执是 main 的严格超集**：12-11 的 53 文件（52 job + progress）与 main 逐字节相同；12-13 新增 112 文件（110 job + progress + blocked）。其余 12-13 的 30 训/73 评与 12-11 的 7 训/19 评重叠 33 项，按 `run_id+job_id` 只计一次。
- **codex 的 phase4 回执（366）是 r03（185）/recovery（183）/r01-r02（138）的超集**；r03 无 phase4 独有文件，只有 4 个 `phase4_full` README/回执更新 + `recovery_20261206.reported.json`。
- **r03/redesign 独有（相对 main/codex）**：`records/analyses/{phase4_research_20261209.md, phase4_l2_24h_20261204.md, claude_review_20261205.md, core_research_catalog_20261206.csv}`；`records/experiments/continuous_r01_window/{review_metrics_20261206.json, README.md(新)}`；`records/experiments/phase4_full_20261130_r01/{receipts/recovery_20261206.reported.json, README.md(新)}`；`records/analyses/experiment_code_coverage.csv`（更新版 `4ff3c791`，codex 为 `ea89546f`）。这些**不应随 r03 归档而丢失**，但 r03/redesign 的旧回执无需重复保留（已在 main/codex）。
- **语义重复**：`all_job_receipts.csv` 与 `evaluation_evidence_20261214.csv` 重叠（前者按回执含 blocked/failed/诊断/训练；后者只评测、补历史 17 项与逐类列），不是二选一，二者各司其职。`four_branch_evidence_20261212.csv` ⊂ 旧 234 项，不能与 288 相加。`redesign_20261213_reported.csv`（73 终端转录）与 `redesign_20261213_evaluations.csv`（73 服务器回执整理）同集合，后者含逐类/场景/耗时，前者含“与 12-12 比/与历史同名”。`reuse_20261211.csv` 的 24 项与 7 项 blocked/13 项 eval 对应，非重复回执。
- **同名跨批记录**：7 项 R02 评测同时出现在旧 `continuous_r01_window` 与 12-13 redesign 批（`redesign_20261213_reported.csv` 的“历史同名批次”=7）；按批保留、不合并计数（RESEARCH_PLAN §21 已说明）。
- **recovery 两分支**：records 全部被 main 覆盖；仅 `recovery/claude-local-20261204:records/recovery/claude_uncommitted_97caeb2.patch` 独有（由 task-6 处理）。

## 4. 12-13/14/15 关键证据（verified vs planned）

**已核实（有原始回执/分析表）**

| 项 | 数值/事实 | 来源 |
|---|---|---|
| 12-13 队列终态 | 完成 103（30 训 73 评）、blocked 23、reused 3；110 新/更新+19 引用+33 替换 | `records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/progress.json`（`total_jobs=129`）；`docs/EXPERIMENTS.md` §3.1 |
| 训练规模 | 30 次训练 = F0/M1 6 轮×5、D1/P1/F2 10 轮×5、B34/VISPROP/区域 2 轮×9、R03/R04 2 轮×9；单卡 Batch6、seed 20261101、AMP、OneCycle；136 模型轮、31,915 采样、训练 81.49h + 评测 74.93h；AMP 跳过 291/637,568（0.046%） | `redesign_20261213_epochs.csv`（136 行）；`docs/RESEARCH_PLAN.md` L636-640；`docs/EXPERIMENTS.md` §3.1 |
| F0 视觉隔离 | valid_both 81.108/74.044/72.469；valid_isolated **81.613/74.171/72.789**（六路 +0.506；前视 +0.127；无图 +0.320 区间覆盖零）| `redesign_20261213_evaluations.csv`（实测行）；`RESEARCH_PLAN.md` L666-679 |
| M1 模糊/一致性 | exposed 82.477/52.039/79.869；clean 82.650/48.895/78.959；consistency **82.801/52.106/80.114**；仅增强−原图：模糊 +0.911、正常 −0.172；一致性−仅增强：模糊 +0.245、正常 +0.324、差值 −0.078 [−0.326,+0.115]；3 项 `clean_shift_p4` 未启动 | `redesign_20261213_evaluations.csv`；`RESEARCH_PLAN.md` L673-677 |
| D1 计票 | point_votes 82.511/48.436/36.656；patch_votes 82.571/48.381/36.208（六路 +0.060、无图 −0.448 [−0.623,−0.267]）| `redesign_20261213_evaluations.csv`；`RESEARCH_PLAN.md` L700 |
| P1 纯点局部结构 | b9_fresh_lidar **73.906/86.541/94.112**；pointwise 74.281；lss 74.223；三组均随机初始化；逐点−原始 +0.375 [−0.426,+0.975]，去高影响场景 `6498fce2f3` 后 −0.159；中心化−逐点 −0.058 | `redesign_20261213_evaluations.csv`；`RESEARCH_PLAN.md` L661-671；`EXPERIMENTS.md` §6 |
| F2 梯度隔离 | joint 79.772/74.926/74.121；isolated 79.499/74.785/74.062；仅前视联合开图：256,270 改对/129,015 改错/净改对 127,255 点 | `redesign_20261213_evaluations.csv`；`RESEARCH_PLAN.md` L685 |
| 区域融合 5 组 | 语义 74.876/56.012/52.782；+逐点细节 75.648/53.310/49.158；均值 75.543/51.514/47.198；亲和度 75.483/50.816/46.527；亲和度+辅助 75.553/45.322/42.734；细节−语义：锥内 +1.222、锥外 −3.554、全场 −2.702 | `redesign_20261213_evaluations.csv`；`RESEARCH_PLAN.md` L687-696 |
| 解码路由 | dense 81.780/71.480；fixed 77.255/70.783；support 81.542/71.566；support 相对 dense 投影行 −86.31%（六路）/−84.82%（前视）；最粗层占 99.48%/99.12%；计时 589.29 vs 589.19 ms/帧（一次，不称加速）| `redesign_20261213_evaluations.csv`；`RESEARCH_PLAN.md` L698 |
| B34 / VISPROP / R03 / R04 | B34 纯点 63.597；VISPROP off/fixed/reliable only_front 64.992/65.516/65.137，none 63.724/64.069/63.733；R03 独立门控 79.263/—/69.281；R03 米制偏移 78.256/77.844/68.722；R04 固定协方差 78.287/77.890/68.721、几何协方差 78.297；R04 均匀像素细化 77.396 | `redesign_20261212_reported.csv`（47 项）；12-13 全部 73 项以 `redesign_20261213_evaluations.csv` 为准 |
| 作者曲线 | PTv3 nuScenes 2/6/10/20/30/40/50 轮 = 57.74/66.88/69.48/75.43/76.74/78.13/78.13，最佳 78.31（48 轮），正式 80.32；DITR nuScenes = 75.56/79.07/79.11/81.10/81.81/82.27/82.22，最佳 82.27（40 轮），正式 83.06；DITR SK = 55.06/61.53/62.98/62.87/65.95/66.09/67.03，最佳 67.03（50 轮），日志未附终评 | `author_training_curves_20261214.csv`（152 行 = 150 轮 + 2 终评）；`RESEARCH_PLAN.md` L736-751（来源为 HF 公开 train.log，**非项目实测**）|
| 288 评测/95 训练分账 | 284 短训（2/6/10 轮）+3 作者权重+1 完整自训；94/95 训练为 2/6/10 轮；短训评价排名会变（Center/Gate/Local：2 轮 82.52/82.24/82.23，10 轮 82.40/82.52/82.42）| `evaluation_evidence_20261214.csv`；`RESEARCH_PLAN.md` L714-734 |
| PTv3 复现 | 作者权重复评 80.31（10 TTA，6019 帧）；自训 50 轮 117,155 更新，普通验证最佳 78.17（用户日志），自训十 TTA **80.62**/86.63/94.73（`PTV3-OFFICIAL-NUSCENES__scratch.json`，12-05T10:02Z，tta=10，completed）；作者日志终评 80.32 | `continuous_r01_window/README.md`（旧文字）；`reproduction/ptv3/README.md`；`RESEARCH_PLAN.md` L742-756 |
| DITR 复现 | 作者权重复评 82.48/90.03/94.63（6019 帧）；未独立训练；作者日志 nuScenes 终评 83.06，项目 82.48 与 83.06 差 −0.62 未解释（82.48 的 TTA 次数无原始配置，不能断言一定单次）| `reproduction/ditr/README.md`；`RESEARCH_PLAN.md` L756；`EXPERIMENTS.md` §1 |

**12-15 仅计划/叙述，无实跑回执**

- `full_training/experiments/` 24 方案（point 11 / image 6 / fusion 5 / alignment 2 / datasets 1）：3 共享底座 + 18 带训练入口 + 3 纯评测；四支 **47 个训练位置 + 2 个依赖 T3 权重的位置**；合计 68 训练位置（含复现 15 默认/21 展开）。**没有正式服务器训练或新回执**（`full_training/docs/STATUS.md` L27, L48-60）。
- `full_training/reproduction/` R01–R08 + A01：15 默认/21 展开训练阶段；状态均“可入队/待审/部分阻塞”；所有包只做本机语法与自检；**没有任何新论文在 H800 实跑**（`NEW_BASELINE_QUEUE.md` L3, L11-24；`STATUS.md` L31-46）。R01 采集器漏带时间戳行、R08 把每轮首条损失当均值（已知待修，`STATUS.md` L76）；权重 SHA 多未回填、6 个待用户确认问题（`NEW_BASELINE_QUEUE.md` §4/§6）。
- **H800 D0/F0 探针**（`full_training/docs/STATUS.md` L86-93；`b35b7f1`/`699587d`/`9dfcff9`）：D0 与 F0 `masked_max_valid_rows` 各 3/3 成功更新、验证 2 帧、单卡 batch 12、seed 24549500、每卡一张 H800；峰值分配 27.92/27.72 GiB、CUDA 保留 28.95/28.78 GiB、验证 CE 2.7394/2.7462、约 265 s（含启动）、仅从历史兼容权重严格载入 343 个冻结 ViT 张量；运行目录 `full_training/runs/ditr_pair.2zdNxDBi`。**原始 `probe.json`/`trajectory.jsonl` 未进仓库**；STATUS 明言“两帧 CE 只记录运行情况，不构成成绩”，50 轮与作者权重正式终评仍待取得。
- 12-15 文档冲突/遗留：R01–R08/A01 队列在 `full-training` 分支 `e0406ca` 新增，codex 的 `49ec79e` 已集成并改 36 个文件且多 7 个文件；`full_training/docs/STATUS.md` 同时称“代码清单以 e0406ca 为准”与“本目录基于 38df2f5 + 12-15 修订”，需在合并时明确以 codex `full_training/` 树为准、以 e0406ca 为代码来源记录。

## 5. 主索引文档：现状、陈旧与最佳底稿

| 文档 | 最新版本 | 状态 | 说明/建议 |
|---|---|---|---|
| `docs/EXPERIMENT_MASTER.md` | main 12-05 (403行)；r03 12-06 (431)；redesign 12-09 (433) | 旧式，全部缺 12-11/12-13 | 三者互异；归档，保留 redesign 12-09 作为 L2 证据索引 |
| `docs/EXPERIMENT_MATRIX.md` | main 12-05 (536)；r03 12-06 (666)；redesign 12-09 (670) | 同上 | 归档 |
| `docs/EXPERIMENTS.md` | refactor 12-11 (196行，464/458/72/217)；**codex 12-13/14 (290行，574/535/95/271/288)** | codex 为当前 | **统一 EXPERIMENTS 底稿**；修正 §7 残留、吸收 r03 独有证据；`deepseek/full-training` 与 codex 同哈希 |
| `docs/REPRODUCTION.md` | refactor 12-11；**codex 12-14** | codex 为当前 | 统一 REPRODUCTION 底稿；补 R01–R08/A01 附录 |
| `docs/STATUS.md` | refactor 12-11；codex root 12-14；**codex `full_training/docs/STATUS.md` 12-15** | 三版 | 合并为一份 STATUS：以 12-15 版为主，保留 12-14 用户决定原文；删除/归档另两份 |
| `docs/RESEARCH_PLAN.md` | refactor 12-10 (63行)；**codex 12-14 (758行)** | refactor 版陈旧且自相矛盾 | codex 版是第 10–24 节证据台账；建议拆出/归档为 `evidence` 文档，避免与当前计划混淆 |
| `docs/FOUR_BRANCH_RESEARCH.md` | full-training/codex 12-13/14 (542行，同哈希) | 讨论稿 | 归档到 `docs/research/` 或 archive；不是结果总表 |
| `docs/EXPERIMENT_PROPOSALS.md` | refactor (旧)；codex root 12-14；**codex `full_training/docs/EXPERIMENT_PROPOSALS.md` 12-15 (471行)** | 12-15 为当前 | 统一 PROPOSALS 用 12-15 版 |
| `full_training/docs/{NEW_BASELINE_QUEUE,BASELINE_REPRODUCTIONS_2026,BASELINE_PAPER_EVIDENCE_2026,EXPERIMENT_EXECUTION_GUIDE,SERVER_BATCH}.md` | 仅 codex 12-15 | 当前计划/说明 | 保留在 `full_training/docs/` 或并入 `docs/reproduction/`；R01–R08/A01 为 planned |
| `records/experiments/README.md` | main/refactor 41行；**codex 12-13 42行** | codex 更新 | 换用 codex 版（链接 STATUS、加 redesign 行）|
| `records/server_uploads/README.md` | 各分支同哈希 98行 | 当前 | 保留；补 `collect_server_receipts.py --research` 与 12-13 采集说明 |

## 6. 缺口、冲突与未核实项（按严重度）

1. **执行快照不可复核（高）**：12-13 回执 103 项 `source_snapshot=9c08646`，`lab_git=c0cdabe` 且工作区有改动，上游 DITR `f66d1da` 102 项有改动（仅 P1 原始组干净）；差异文件未上传；`9c08646` 只在 redesign-impl 分支（`main`/`refactor`/`codex` 不含该执行代码）。→ 不能声称 12-13 结果可由 codex/main 代码逐行复现；合并时保留 `9c08646` 引用并写明限制（`RESEARCH_PLAN.md` L639；`EXPERIMENTS.md` §3.1）。
2. **12-13 短训缺逐轮验证/实测 LR**：`epochs.csv` 只有每 20 步采样的损失（首步/每 20 步/末步），没有每轮验证 mIoU、没有逐步 LR、没有中间 checkpoint 成绩；不能由损失推最佳轮；73 项评测都指向父训练末轮路径（`RESEARCH_PLAN.md` L637-638；`EXPERIMENTS.md` §4.3）。
3. **H800 探针无原件**：`probe.json`、`trajectory.jsonl`、`console.log` 不在仓库；仅 `STATUS.md` 叙述；`ditr_pair.2zdNxDBi` 是服务器路径。不能作为正式训练/方法有效性证据；若保留结论，应标“用户转述/待回传原件”。
4. **R01–R08/A01 未实跑但文档体量大**：9 个包 + 条件项 + 队列表 + 证据表，易被误读为已完成；`NEW_BASELINE_QUEUE.md` 自己标注“没有任何新论文在 H800 上实跑”。`reproduction/` 的 evaluator/权重 SHA/A01 评测器均待接。
5. **PTv3 阶段成绩缺失**：项目自训第 2/6/10/20 轮与最佳轮号无日志证据（原日志在服务器，未上传）；作者曲线不能补项目表（`RESEARCH_PLAN.md` L758；`EXPERIMENTS.md` §1）。
6. **DITR 82.48 的 TTA/评测协议未定**：缺完整旧运行配置，不能认定单次或十次；与作者 83.06 的 −0.62 未解释；DITR SK 作者日志无终评（`RESEARCH_PLAN.md` L756；`REPRODUCTION.md`）。
7. **历史父训练复用 7 项未确认**：B33 绝对/相对、C33 网格、B3 配对对照、R03 `p_asym`、R03 `p_offset`、R04 `p_center`；旧批有同名完成记录但执行提交不同；牵连 13 项评测被合并标记 failed→blocked；`p_offset`/`p_center` 仅前视历史候选未找到。未补跑（`EXPERIMENTS.md` §3.1；`blocked.json`）。
8. **M1 三项偏移评测未达阈值**：一致性相对仅增强的模糊差 +0.2453 < 配置 +0.3（差 0.0547），`clean_shift_p4` 3 项未启动；不能推断偏移效果（`RESEARCH_PLAN.md` L677；`blocked.json`）。
9. **184→129 差额无清单**：服务器恢复计划不在仓库，无法逐条对齐（`EXPERIMENTS.md` §7）。
10. **28/73 评测无场景矩阵**：仅 45 项有 150 场景矩阵；区域融合、路由、VISPROP、B34 共 28 项只做描述性比较；配对区间无跨种子/无多重比较校正（`RESEARCH_PLAN.md` L640, L657）。
11. **11 月历史批次字段缺失**：`finetune_stage1` 仅 mIoU（缺 mAcc/OA/逐类）；`multi_route` 缺相机 4/9、十轮、4px 偏移未回传；`coverage_overlap_range_pilot100` 语义结果因标签映射错误**撤回**（`diagnostic_mapping_correction_20261101.md`），但 refactor `EXPERIMENTS.md` §4.2 仍列 84.40/OA 94.71 等旧值且未标撤回，**合并时以 codex 版“已撤回”为准**；main 的 README 已标更正。
12. **文档间数字冲突**：
    - refactor `STATUS.md` §3.1：464 回执/458 去重，completed 训练“76 份（唯一 72；已有权重 65）”、failed 6；同分支 `EXPERIMENTS.md`：72（从头 11/已有 61）、failed 4；codex 版：95（随机 24/沿用 71）、failed 4。→ 以 codex 版与 `all_job_receipts.csv` 为准（failed 4 = 2 训练 + 2 GPU 诊断；refactor 版 6 疑为把 2 条诊断失败/重复计法混入）。
    - refactor `RESEARCH_PLAN.md`（12-10）“PTv3 十 TTA 待回执”“22 实验/412 job/328 完成” vs `REPRODUCTION.md` 80.62 / `EXPERIMENTS.md` 464 回执。→ 旧稿，归档。
    - main 的 `EXPERIMENT_MASTER/HANDOFF/PTV3_AUDIT/continuous README` 写“自训十 TTA 待回执” vs main 自己的 `scratch.json` 80.62。→ main 文档未随 12-05/12-06 回执更新。
    - codex `EXPERIMENTS.md` 内部：§6 已确认 P1 三组随机初始化 vs §7“P1 pointwise/lss 初始化待回执确认”；§4.1“4 条由早期补件补齐” vs §7“5 份评测回执原缺 mIoU 已补齐”。
    - `full_training/docs/STATUS.md`（12-15，178行，含 H800/68 位置）与 `docs/STATUS.md`（12-14，51行）并存；`docs/REPRODUCTION.md` 与 `full_training/` 的 R01–R08 表述需并成一处。
    - 资源称谓：12-14 用户决定文本写“两张 H100”，12-15 实测写“H800”；以实际服务器回执/实测为准并在文档统一标“H800/H100 混称待核”。
13. **本地未推送 3 commits / recovery patch / redesign 未跟踪文件**：均未改 records；不进入本轮 records 资产，另见 task-2/6 报告。

## 7. 去向建议（不改历史路径/编号）

- **统一 `records/`**：以 `codex20261213/records/`（676 文件）为底；补 r03/redesign 独有 6 个文件及 2 份更新 README/recovery/`experiment_code_coverage` 版本；保留 `records/server_uploads/redesign_simple_20261210_024032/20261211_...` 与 `20261213_...` 两个时间目录，不改 job 文件名/`run_id`。`records/experiments/` 批次目录与 `server_uploads/` 保持现有 run_id 目录名。
- **EXPERIMENTS**：codex `docs/EXPERIMENTS.md` 作底（修正 §7、补 r03 独有结果/表格链接）；r03/redesign 的 4 个分析 + 2 个 experiments 文件并入 `records/analyses`、`records/experiments`（不改名）；旧 `EXPERIMENT_MASTER/MATRIX`（main/r03/redesign 三版）与 refactor 归档版移入 `docs/archive/`，在 `docs/archive/BRANCH_ARCHIVE_INDEX.md` 登记来源 commit。
- **REPRODUCTION**：codex `docs/REPRODUCTION.md` + `full_training/docs/NEW_BASELINE_QUEUE.md`/`BASELINE_*` 作附录；`reproduction/{ptv3,ditr}` 保留；R01–R08/A01 明确标 planned/待审/无回执。
- **STATUS/PROPOSALS/RESEARCH**：STATUS 合并为一份（12-15 + 12-14 用户决定）；PROPOSALS 用 12-15 版；RESEARCH_PLAN 作为证据台账归档（保留 `#evidence-1213`/`#full-evidence` 锚点或迁移链接）；FOUR_BRANCH_RESEARCH 移 `docs/research/` 历史讨论；`full_training/docs/` 其余保留在 `full_training/` 并将其 README/STATUS 链接到统一 STATUS。
- **证据缺口处理**：H800 探针原件、PTv3 阶段日志、184 计划、12-13 执行差异文件均“待用户只读回传”，不重训、不伪造（`RESEARCH_PLAN.md` §8 已给只读命令）。
- **归档副本**：r01/r02/recovery 的重复 server_uploads 不需带入 main（有 main 超集）；recovery/local 的 patch 保留于 `records/recovery/` 或备份，由 task-6 定。
- **不要做**：不要把 12-13 短训/作者曲线写成完整训练结论；不要把 R01–R08/A01 写成已复现；不要用 288 与 234 相加；不要重编号历史 `EXP-*`/`REDESIGN-*`/`R01–R08`。

## 8. 交付物

- 本报告：`D:\大论文\cleanup-staging\reports\records.md`
- 资产映射：`D:\大论文\cleanup-staging\reports\records-assets.csv`（85 行）
- 中间数据/脚本：`D:\大论文\cleanup-staging\scratch\records\manifest.json`、`gen_assets.py`
