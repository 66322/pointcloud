# STATUS — 当前项目状态

> 只写"现在是什么状态、接下来做什么"。历史进度留在 Git 提交与 `records/`，本文件不追加历史段落。
> 最近核对：2026-12-11，服务器回执 `records/server_uploads/redesign_simple_20261210_024032/20261211_070203_087007_UTC/`。

## 1. 当前有效文档（日常只看这几份）

| 文件 | 用途 |
|---|---|
| `AGENTS.md` | 长期科研与 AI 行为规范（方案先审核、权重策略、目录与最小实现） |
| `docs/EXPERIMENTS.md` | 唯一实验总表：复现、12 月方案、129 队列状态、口径与差额、权重索引 |
| `docs/STATUS.md`（本文件） | 当前状态与待办 |
| `docs/EXPERIMENT_PROPOSALS.md` | 下一批待审核科研方案 |
| 各方案 `README.md` | 具体目的、设置、代码、结果、限制 |
| `reproduction/{ptv3,ditr}/README.md` | 论文复现的版本、协议、结果与缺口 |

其余文档（`HANDOFF`/`EXPERIMENT_MATRIX`/`PROPOSAL_RUNBOOK` 等历史规划）只在追溯时查阅，不作为当前指令。

## 2. 代码现状

| 类别 | 状态 |
|---|---|
| 论文复现 | PTv3（50 轮 + 作者权重复评 + 10 TTA 终评 80.62）、DITR（作者权重复评 82.48）**已完成**；执行代码在旧分支，本工作区只有记录与路径 |
| 有真实训练/评测代码的科研方案 | 2 个：`experiments/invalid_visual_feature_isolation/`（视觉有效性隔离）、`experiments/point/local_structure_residual/`（纯点局部结构） |
| 有真实服务器结果、代码仍在旧分支 | M1 外观一致性、D1 视觉投票、R02/R03/R04/VISPROP 复用组；**F2 与区域融合仍 pending，无结果** |
| 其余 `experiments/**` 目录 | mock/占位入口，**不是正式可运行实验**；不再继续按目录逐个迁移 |
| 未迁移机制 | AnchorUp、PMM、`camera_layout`、T1、R03/R04、Visual Placebo/逐场景诊断、语义槽、子块解码、VINO、官方 PTv3 执行器（见 `docs/EXPERIMENTS.md` §5） |

**四种状态口径**（用于一切 README / 汇报）：①机制代码已迁移 ②mock 链路已验证
③真实训练/评测代码已实现 ④服务器实际运行已验证。目前只有"视觉有效性隔离"与"纯点局部结构"
达到 ③（前者 ④ 的训练+评测回执已产出，但本工作区代码与服务器旧快照不是同一份，因此不宣称 ④）。

## 3. 12 月队列（已注册 129 项）

completed 26（训练 7、评测 19）、running 2、blocked 23、pending 75、reused 3（训练 1、评测 2）。
明细见 `docs/EXPERIMENTS.md` §2–§3。

已完成且有指标：F0（2 组 × 3 条件）、M1（3 组 × 3 条件）、D1 point_votes（1 组 × 3 条件）、
P1 `b9_fresh_lidar`（**73.91 / 86.54 / 94.11**；回执 completed、exit 0、6019 帧，
`summary.json` 因 >2MB 未上传，数值由用户提供）。
仍在运行（快照时刻）：D1 `patch_votes`、P1 `pointwise`。F2 与区域融合 28 项 pending，无结果。

## 3.1 历史总账（本轮补全）

`records/server_uploads/**` 共 12 个批次、464 份任务回执（2026-12-01 … 12-11）：
completed 训练 **76** 份（唯一 job_id 72；从头训练 11、从已有权重继续 65）、
completed 评测 **217** 份（带 mIoU 数值 212）、诊断 61、blocked 101、failed 6、reused 3。
逐任务表 `records/analyses/all_job_receipts.csv`（含真实权重路径），
覆盖 DITR 诊断、Phase 4 相机条件、投影偏移、R03/R04、STAGE2、自主 A/B/C、
B1/B2/B3/B4/B7/B9/B15、L1/L2、R02 与论文复现。详见 `docs/EXPERIMENTS.md` §2、§4。

## 4. 待处理（按优先级）

1. **审核下一批方案**：`docs/EXPERIMENT_PROPOSALS.md`（含"哪些历史实验不必继续、哪些补评测、
   哪些可复用权重"）。审核前不实现、不启动。
2. ~~补 P1 `b9_fresh_lidar` 评测~~：**已完成**（服务器回执 completed/6019 帧，指标 73.91/86.54/94.11）。
   若将来需要完整证据，只需从服务器取回原始 `summary.json`，不重跑评测。
3. **F0/P1 最佳权重闭环**（本轮已接通）：训练期每轮验证并原子保存 `model_best.pth`，
   逐轮写 `metrics.jsonl`；续训从检查点恢复 best 的 epoch/成绩；正常完成后先确认最佳权重与记录
   落盘、再删除 `model_resume.pth`；评测用 `--train-out` 读 `model_best.pth`，输出到独立 `eval/` 目录；
   旧运行可用显式 `--checkpoint` 读 `model_resume.pth`（不自动删除历史权重）。
4. **184→129 差额核实**：需要服务器侧恢复计划清单，命令见 `docs/EXPERIMENTS.md` §8。
5. **PTv3 阶段性验证成绩**：历史未留存，按新规则不重训；若服务器日志仍在，只读提取。
6. **P1 初始化（已核实并更正）**：原始版本 `9c08646` 中 `PURE_DETAIL_METHODS`（含 LSS）⊂
   `FRESH_POINT_METHODS`，三组**均为随机初始化**；服务器 provenance 已确认 `b9_fresh_lidar`
   （kind=random），`pointwise`/`lss` 待其回执上传后确认。若要"原生 PTv3 分支改进"需另提方案。
7. **F0 分层评测口径**：本工作区实现在变换点（身份增强）上计算分层，与原版完整原点 + 固定参考区域
   + 相机投影的分层**不完全等价**；已标注差异，未声称等价。

## 5. 不做什么

- 不继续把 18 个 mock 目录逐个迁成真实实现；只按审核通过的方案从真实代码出发。
- 不为实验管理开发平台、审批系统、SHA/资格校验、批量守卫。
- 不覆盖服务器历史权重与回执，不合并 `main`，不擅自动服务器训练。
- 不为了补齐历史表格重新训练已完成实验。
