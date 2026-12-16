> **最新决定（2026-12-16）**：先深入分析历史方案、实际源码、训练过程与评测、记录及文献，再重写科研方案。历史队列仅作待审资产，未授权训练。正常读取和推送自身授权分支允许；main 合入、正式远端清理、服务器与训练须用户单独授权。详见 [当前状态](STATUS.md)。

# 项目长期研究上下文（PROJECT_CONTEXT）

> 面向新接手本项目的 AI / 研究者。本文只保留长期有效的背景、决策、资产与证据边界；当前状态见 [STATUS.md](STATUS.md)，方案深度要求见 [DEPTH_STANDARD.md](DEPTH_STANDARD.md)，实验总表见 [EXPERIMENTS.md](EXPERIMENTS.md)，复现总表见 [REPRODUCTION.md](REPRODUCTION.md)。
>
> 整理日期：2026-12-16。**清理整合状态（当前为独立复检阶段）**：清理候选版本已合入 `codex20261213@d0b0c09`、`deepseek/full-training@e0406ca`（内容以 codex 更新版为准）、`gemini@4fa9a01` 与本地未推送的 3 个提交，暂存在临时审查分支 `cleanup-review-20261216`（Draft PR #4 → `main`，[REVIEW_GUIDE.md](archive/REVIEW_GUIDE.md)），**尚未合入 `main`**；`r01/r02/r03/redesign-*` 未整支合并，其研究文档/配置/分析已并入候选，独有代码与测试以 `archive/pre-cleanup-20261216/<branch>` 标签保存（见 `docs/archive/R03_REDESIGN_SOURCE_INDEX.md`）。远端仍有原 19 个分支与 3 个历史 PR（#1–#3 保持 open，供复检对照）。历史 19 个分支的完整 SHA、归档标签与去向见 `docs/archive/BRANCH_ARCHIVE_INDEX.md`。本文数值证据仍绑定其原始观察版本（`main@5e0092f` 及上述分支），引用历史证据时保留原始 `branch@commit:path`；本轮核对中 `gemini@4fa9a01`、`codex20261213@d0b0c09` 等 SHA 即指上述合并前版本。
>
> 证据用语：**[实测]** 服务器回执或同权重复算；**[源码]** 已读代码事实；**[文献]** 外部论文/调研结论（等级见文献卡 L 字段）；**[推断]** 机制或跨论文分析；**[待核实]** 未取得原件或未验证。数值均带条件，不跨协议比较；短训、作者权重复评、独立完整训练、普通验证、正式评测与 TTA 严格分列。

---

## 1. 研究背景、论文目标与任务定义

- **学位论文目标**：面向自动驾驶室外场景，研究**激光点云为主、图像为辅助**的三维逐点语义分割；以可解释、可验证、有充分直接对照的贡献为目标，SOTA 仅作外部参照，不以“首次提出/全面超越”为准入条件（`AGENTS.md` §1；`main@5e0092f:AGENTS.md` 与 `codex20261213@d0b0c09:AGENTS.md`）。
- **主基准任务**：nuScenes-lidarseg 16 类三维逐点语义分割。点云始终可用，RGB 为辅助；评测覆盖正常六路、固定单前视、相机缺失/临时掉线、图像退化（暗/模糊/稀疏）、外参偏移（±1°/±3° yaw、0.20 m 平移）、有限覆盖与跨库（SemanticKITTI、SemanticSTF）（`docs/research/redesign_202612/`、`codex20261213@d0b0c09:docs/FOUR_BRANCH_RESEARCH.md`）。
- **既有起点与开放范围**：开题三项（图像分支 F1、点云分支 F2、融合 F3；另有对应 A、质量 Q、缺失 M 作为历史索引）与 DITR（冻结 DINOv2-L + PTv3）是起点，**不是最终锁定**。2026-12-02 起规则明确：纯图像、纯点云、融合结构、DITR 内部机制、自主网络均可独立研究；编码器/解码器/采样/池化/特征提取/训练与推理策略均可成为研究对象（`main@5e0092f:AGENTS.md` §1）。
- **总体研究主线（2026-12-13 讨论稿定稿方向）**：把完整纯点预测放在中心；图像有两种可独立验证的价值——训练时教点云学到更好表征、部署时为可靠匹配点修正判断；“训练时学习、部署纯点”“局部视觉修正”“六路深度融合”可分别研究（`codex20261213@d0b0c09:docs/FOUR_BRANCH_RESEARCH.md` §01）。
- **时间与产出边界**：本清理轮（2026-12-16）本地已完成核查、备份、整合与文档整理；**正常推送授权分支与创建 PR 允许；main 合入、正式清理及服务器操作须单独授权，不得删除权重/日志**。目标稳态：远端仅保留 `main`、`codex`、`gemini`、`deepseek`、`claude`；整理后的 main 为唯一正式科研资产与知识来源（用户 2026-12-16 清理要求，见 [STATUS.md](STATUS.md) 与 [PROJECT_CLEANUP_REPORT_20261216.md](archive/PROJECT_CLEANUP_REPORT_20261216.md)）。远端清理待用户集中确认。

### 编号与术语速查（历史索引，保留旧名不改写）

- **研究标签**：F1 图像分支、F2 点云分支、F3 融合、A 跨模态可靠对应、Q 模态质量与互补、M 图像缺失鲁棒性；T 训练期教师/图像监督；HET 异构与覆盖；EFF 效率。新方案以“方向 + 方案名 + 运行编号”为主名，旧 Phase/Stage/B/EXP 编号只作追溯（`AGENTS.md` §5）。
- **实验系列**：`B1–B37`、`C01–C26`、`P201–P248`、`EXP-*`、`REDESIGN-*`、`STAGE*`、`Plan A/B/C`、`D0/D1/D2…`、`F0/F2/F`、`E/U`、`R01–R08`（新基线复现）、`A01`（AnyUp 评测）、`T1–T3`（图像教师三学生）、`O/P/V`（冻结学生三输出）；编号仅在同一批/同一对照内可比，不跨批直接相减。
- **协议缩写**：`2ep/6ep/10ep/50ep` 为实际训练轮数；`clean` 正常六路；`only_front` 固定单前视；`none`/`0-cam` 无图；`blur/dark/sparse/dark_sparse` 图像退化；`yaw ±1°/±3°`、`tx_020` 外参扰动；`L*` 指缺相机/零相机设置（UP-Fuse 语境）。
- **证据文件**：服务器批次 `records/server_uploads/<run_id>/<观察时间UTC>/`（`jobs/`、`progress.json`、`blocked.json`）；跨实验分析 `records/analyses/`；批次总结 `records/experiments/<run_id>/README.md`；代码与方案 `experiments/`、`reproduction/`、`full_training/`（分支版）。**旧 PID/running/Counter/旧回执都不是实时状态**；引用必须带观察时间与来源。

## 2. 研究范围与关键用户要求

长期有效、跨会话必须遵守的要求（完整规则以 `AGENTS.md` 为准，此处只列会影响研究判断的条款）：

1. **科研优先、方案先审核**：新增科研实验或重要修改已有科研设计，必须先提交方案（研究目的、依据、本项目先例、可复用基线、网络改法、改哪些环节、训练/评测协议、直接对照、预算与能回答的问题），经用户确认后再写代码；**不自动启动训练、不擅自加队列、不擅自改已批准配置**。普通 bug 修复、不改变科研计算的迁移、文件整理、工程优化不必逐项审核（`AGENTS.md` §1）。
2. **用户最新明确决定优先于旧文档**；长期要求变化要写回 `AGENTS.md`，不能只留在聊天或旧 STATUS 中。
3. **研究问题与解决方案分离**：不要求创新必须首次提出前人未发现的问题；同一问题允许并行保留多条竞争路线；不以“已有论文/跨领域/非从零原创/属 DITR 局部优化/短训未拉开”等单一理由淘汰方向（取消候选仅限三条硬证据：完全重复、充分匹配协议下实证无效、明确技术不可行）（`AGENTS.md` §1、§3）。
4. **每个分支独立选直接对照**：纯点对纯点；图像、几何对应、融合各自选对应任务基线；不强制统一对照、配置或模型；跨分支组合只在有明确互补假设时提出（2026-12-14 用户决定，见 §14）。
5. **完整训练原则**：2026-12-14 起新训练按所选直接基线完成全部轮次或步数；第 2/6/10/20 轮只作过程观察，**禁止以短训排名提前筛选**；历史 2/6/10 轮结果保留并标实际条件（`codex20261213@d0b0c09:AGENTS.md` §3、`docs/EXPERIMENT_PROPOSALS.md` §1）。
6. **Batch/Seed 不再跨任务强制统一**：历史项目内部实验 Batch 6/seed 20261101 保留其实际条件；论文复现按作者协议（如 PTv3 单卡 12、seed 28024989；DITR 50 轮、seed 24549500）；新任务候选种子/周期/结构逐项审核（`docs/EXPERIMENT_PROPOSALS.md` §2.1）。
7. **权重与记录纪律**：自定义实验长期只保留验证最佳 `model_best.pth`；训练期覆盖式 `model_resume.pth` 仅用于恢复，正常结束且确认最佳权重/记录落盘后删除本次恢复权重；评测读 `model_best.pth`，不读带优化器状态的恢复文件；不默认保存每轮权重/所有断点；不自动删除服务器历史权重。长期记录实际配置、每轮主辅损失与真实 LR、耗时、验证指标与逐类混淆、最佳轮/成绩、终评与逐类、必要参数/显存/吞吐、代码位置、命令、权重路径、结论与局限；不保存逐点预测、大中间特征、重复日志（`AGENTS.md` §4）。
8. **只在自己的工作分支改动**：不得擅自动他人工作区、不合入 main、不做破坏性 Git 操作；正常推送自己的授权分支允许；服务器只用授权 GPU（当前两张 H100，物理 0/1）与授权目录，新建文件限定 `/home/jovyan/zzx/`；不搬数据/权重/凭据（`AGENTS.md` §4、§8、§9）。
9. **不把 AI 行为约束实现成程序**：不做自动审批系统、协议认证、实验准入机制、模拟攻防、多层 SHA 校验等；保留真实训练需要的 loss/梯度有限性、参数更新、断点恢复、标签/维度验证（`AGENTS.md` §1、§7）。
10. **多 AI 独立复检（2026-12-16 用户决定）**：执行 AI 不能仅凭自身检查认定重要任务完成；重要科研任务/成果（实验方案与实现、训练评测结果、分析与审计、文献调研、重要文档整合、项目清理与资产迁移、影响论文结论或 `main` 的变更）须由**未执行该任务的另一 AI**基于实际证据独立复检，再由用户决定是否合入 `main`；复检通过不等于自动合入。执行 AI 提供候选分支/提交、证据入口、可复现命令、已知风险与未验证项；复检 AI 不直接改执行者分支/`main`，以评论/审查文档/自建审查分支提交"阻断/建议/已核实/无法核实"结论；双方意见留档。当前清理候选正处该阶段（`cleanup-review-20261216` / Draft PR #4）；复检与最终授权前不更新 main、不关旧 PR、不删旧分支（`AGENTS.md` §2.1、§9、§10.7）。
10. **记录与报告诚实**：正负结果都保留；未验证不得标完成；不以测试通过数、代码行数、文档数量替代科研进展；写清“改了什么/验证了什么/没验证什么/下一步”（`AGENTS.md` §10）。

## 3. 目标与方案调整历史及原因（只列改变方向的调整）

| 时间 | 调整 | 原因 | 来源 |
|---|---|---|---|
| 2026-11 | 以多路线计划 + Phase 4/5 大矩阵推进开题三问：同跑融合优化、B/C 系列候选、自主 A/B/C、有效池化/质量/传播诊断；统一 Batch 6、seed 20261101 | 开题三项与 DITR 融合基础需同步验证；当时尚无完整充分训练资产 | `main@5e0092f:docs/research/20261101_multi_route_plan.md`、`docs/HANDOFF.md`、`docs/EXPERIMENT_MASTER.md` |
| 2026-12-02 | 研究范围开放：不再预锁 DITR/开题网络/贡献数量；引入 11 维筛选与反误删、15 环节评估、6 档贡献层次；短期训练从探索性走向“不得以短训淘汰” | 前期 2 轮筛选噪声大、部分候选被“非原创/属局部优化”误伤；开题三问被证明是待检验假设 | `main@5e0092f:AGENTS.md`（修订 12-02）、`docs/research/autonomous_baseline_202612/`、`docs/research/redesign_202612/00_evidence_reaudit.md` |
| 2026-12-05 | 论文复现独立成体系：作者协议完整复现、三类比较分账（作者成绩/作者权重复评/自训终评）、同权重双协议、硬件适配登记；内部 Batch 6 不套用到官方复现 | PTv3 单卡 50 轮完成、作者权重 80.31 与自训 78.17 口径不同；避免把内部协议强加给论文 | `main@5e0092f:docs/HANDOFF.md`（12-05）、`AGENTS.md` §2–§3 |
| 2026-12-09 前后 | 用户要求复用已有基线、按作者设置复现；不再铺开末端小模块；启动 redesign 重审与 P1/F0/M1/D1/F2/R03/R04 等有明确对照的组 | 前期 95 次训练中 94 次为短训、多数末端模块仅 ±0.2 pp；需要重审证据强度 | `codex20261213@d0b0c09:docs/STATUS.md`（决定来源）、`docs/research/redesign_202612/00_evidence_reaudit.md`、`docs/RESEARCH_PLAN.md` §23 |
| 2026-12-13 | 明确 **AI 不得自行更换对照**；四支研究讨论稿成形（点云/图像/对应/融合各 10 问 + 2 设计）；12-13 实跑复盘把判断改为“保留什么、暂缓什么” | 129 项队列中 7 项沿用旧训练未获确认、13 项评测牵连；短训与作者权重混用易误判 | `codex20261213@d0b0c09:docs/STATUS.md`、`docs/RESEARCH_PLAN.md` §23、`docs/FOUR_BRANCH_RESEARCH.md` |
| 2026-12-14 | **全程训练 + 四支独立**：两张 H100、时间与方案数量不设上限；撤回“第 6 或第 10 轮收尾”的提议；每轮保留损失/实测 LR/验证 mIoU/类别错误；重写 `EXPERIMENT_PROPOSALS.md` 为完整周期方案（含 D0 独立复现） | 作者曲线显示 PTv3 第 10 轮距最佳仍差 8.83、DITR 差 3.16；2 轮/10 轮排序会翻转；短训只能作线索 | `f134259`（2026-12-14，`deepseek/full-training` 与 `codex20261213` 共同祖先）、`codex20261213@d0b0c09:docs/STATUS.md`、`docs/RESEARCH_PLAN.md` §24、`docs/EXPERIMENT_PROPOSALS.md` |
| 2026-12-15 | 用户要求复用 `codex20261213` 分支，新增内容只放 `full_training/`；DITR 按显卡能力适配卡数/批量（先单卡 12 试跑）；由用户手动服务器实测，不启动正式训练/不排队/不删历史权重；新增基线复现队列 R01–R08/A01 | 两张 H100 实测 DITR 单卡 12 可行；需要 2026 新基线（LitePT-S 等）与可复现对照；代码统一到 `full_training/` | `9dfcff9`（2026-12-15）、`codex20261213@d0b0c09:full_training/docs/STATUS.md` |
| 2026-12-16 | 项目清理：本地核查/备份/分析/整理；明确最终远端只留 `main/codex/gemini/deepseek/claude`；main 为唯一正式资产与知识来源；重要调整需用户确认 | 分支/PR/本地未推送/未同步工作区并存，文档体系多套重叠；需在集中确认后统一 | 2026-12-16 用户清理要求（本轮任务说明；归档到 `docs/archive/`） |

## 4. 重要论文、研究路线与项目关系

按“分支/问题”归组。文献事实以 [docs/literature/](literature/README.md) 的卡与批次为准；**文献结论未经本项目复现/实测，不得写成项目实测**。等级以卡/批次 L 字段为准（L0 仅题名、L1 摘要、L2 部分正文、L3 全文、L4 全文+补充）。

| 方向 | 关键论文/路线 | 与本项目关系 | 当前证据状态 |
|---|---|---|---|
| 多模态基线 | **DITR**（3DV 2026，冻结 DINOv2-L + PTv3，四级解码注入，`2503.18944`） | 主对照与起点；D0 独立 50 轮复现待跑；作者权重本机复评 82.48 | 作者权重复评 [实测]；D0 仅 12-15 三更新探针 [实测]；独立全程训练未完成 |
| 纯点主干 | **PTv3**（46.1 M）；**LitePT-S/S\***（CVPR 2026 Highlight，12.7 M，作者报 82.2 TTA / 80.4 no-TTA）、**PointCNN++**（CVPR 2026，原生连续点卷积）、**VaViT**、**FLARES**、**RangeRet**、**JPT** | PTv3 自训为纯点参照；LitePT-S 列为 R01 首项新基线；PointCNN++ 为浅层算子候选；RangeRet 为 SemanticKITTI 新基线 | PTv3 自训 50 轮 [实测]；LitePT 等仅文献 [文献] + 待审复现计划 |
| 图像分支 | **DINOv2/DINOv3-L**；**AnchorUp/NAF/UPLiFT/AnyUp**（VFM 特征上采样，Value 零投影保流形）；**LoftUp**（流形扭曲反例）；**INSID3**（DINOv3 绝对坐标偏置）；**FreqFusion**（内容感知低通/高频）；**IAL PieAug** | 图像分支高分辨率/上采样/去偏/频率/退化一致性；A01 AnyUp 五种评测方案已列入队列 | 本项目仅有短训/代理实现（B1、B3、M1、R04 等）；官方 AnyUp/AnchorUp 等未在服务器完整跑通 [源码+回执] |
| 跨模态对应 | 几何标定（yaw/平移/时差/可见性/多相机）；学习式匹配（3×7 候选+细偏移；相机系坐标回归+Kabsch）；**PatchFusion**（点-区域抗投影误差，付费墙待查重）；**DRS-VPT**（几何匹配基线）；**GeoFree-CoSeg** | 对应分支已实现几何专项五评测 + 两种学习式匹配（full_training/experiments/alignment）；分割内 9 候选接入 DITR 尚未落实 | 历史 L2 `Offset` 内部 +1.01 [实测·短训]；新实现未见 H800 回执 [源码] |
| 融合/可靠性与缺失 | **UP-Fuse**（相机不确定性闭门门控）；**PanDA**（AMD 非对称丢弃 + 辅助头）；**RobustSeg/IncomSeg**（缺失原型补全）；**IPFP**（5% 反投影、训练多模态推理纯点）；**D-DITR**（蒸馏，纯点部署） | 融合分支核心命题：0-cam 下界、退化/外参/双侧可靠性；现有多级 DITR 融合、F0 有效行、F 独立修正头、尺度分工；训练期图像教师三学生 | 多数为文献 [文献] + 本项目短训线索；50 轮未验 |
| 点云局部/解码 | **LitePT** 层级分工（浅层 SpConv、深层 PointROPE 注意力）；**PT-WNO**、**RaSFNet**；扫描邻域/分频/历史占据/类别平衡 | 点云分支 E（浅层局部+40 cm 区域摘要）、U（父子细节恢复）、扫描邻域四格、束稀疏、类别平衡、占据辅助、EMA、完整纯点整网 | 新实现 [源码]；无 H800 完整结果 |
| 训练期图像辅助 | **IPFP**、**D-DITR**、**2DPASS**、**DeepAlign**（成对相似度关系蒸馏）、**Learn from Color, Deploy without it** | 训练期图像教师三学生 T1/T2/T3（关系蒸馏/错位对照/对齐）；纯点部署 | 方案待审/实现已入 full_training；无结果 |
| 跨库/鲁棒 | SemanticKITTI（16% FOV 级）、SemanticSTF（8.8% FOV 真实雨雪雾）；**Utonia**、**GeoID**（nuScenes-C 测试时适应）、**VINO** | 覆盖率统计已完成（HET 专项）；跨库独立训练与迁移为后续；R06/R07/R08 条件/待审 | 覆盖率 [实测]；跨库分割结果尚无 |

## 5. 数据集、主网络与基线资产

### 5.1 数据集与覆盖（固定参考口径）

| 数据集/样本 | 覆盖事实 | 用途与状态 | 来源 |
|---|---|---|---|
| nuScenes-lidarseg val 6,019 帧 / 150,248,550 有效标注点（12 月批次参考分母） | 六路 76.96%；仅前视 11.20%；多视角重叠占 6.52%；六路均投不到 23.04% | 主基准；正常/前视/缺图/退化/偏移评测 | `codex20261213@d0b0c09:docs/FOUR_BRANCH_RESEARCH.md` §02–§03、`records/analyses/camera_coverage_effects_20261213.csv` |
| SemanticKITTI 序列 08 | 首帧左前视 17,521/116,465 = 15.04%；`main` 旧表记“原始点 16.18%” | 投影/覆盖验证完成；跨库训练评测待 | `FOUR_BRANCH_RESEARCH.md` §03；`main@5e0092f:docs/EXPERIMENT_MASTER.md`（口径/帧差异待核实） |
| SemanticSTF 多模态包 250 帧 | 校正左前视 851,697/9,681,978 = 8.80%（雪 9.71/雨 9.02/轻雾 8.76/浓雾 7.67）；`main` 旧表记 7.91% | 真实恶劣天气与低覆盖验证；数据约 7 GB 待下载（`SERVER_BATCH.md`）；旧口径差异待核实 | `FOUR_BRANCH_RESEARCH.md` §03、`codex20261213@d0b0c09:full_training/docs/SERVER_BATCH.md` |
| 输入与标签 | 单关键帧 XYZI，强度 /255；16 类，忽略 −1；5 cm 训练网格；官方划分与验证点集 | 所有 nuScenes 实验共用；标签映射错误涉及的离线诊断已撤回、原件保留 | `docs/EXPERIMENT_PROPOSALS.md` §2.2；`codex20261213@d0b0c09:docs/STATUS.md` |

### 5.2 网络与基线资产（务必分清来源与证据）

| 资产 | 协议/来源 | 已知数值（证据等级） | 备注 |
|---|---|---|---|
| PTv3 作者权重 | 4 卡×3、50 轮、seed 28024989、10-TTA 官方评测 | 本机复评 80.31 [实测]；作者日志 80.32、论文验证 80.4、模型库 80.3 [文献/公开日志] | 官方协议只作外部参照 |
| PTv3 独立自训（P0） | 单 H800×12、50 轮、seed 28024989、随机初始化 | 普通验证最佳 **78.17**；10-TTA 终评 **80.62** [实测]；逐轮验证/实测 LR 缺，最佳轮号待查日志 | `reproduction/ptv3/README.md#自训权重定位`；第 2/6/10/20 轮与最佳轮不为补表重训 |
| DITR 作者权重 | 载入作者兼容权重，本机复评 | **82.48**（6 路，旧评测变换数未证实）[实测]；作者日志 83.06、论文 83.1 [公开日志/文献]；0-cam 37.5 [文献]；本机 EXP-L1 control 82.58→37.27（10 轮微调）[实测·短训] | 作者配置指向最佳权重 + 一次零角度变换；旧 82.48 是否 1 次或 10 次 TTA 未证实（`docs/RESEARCH_PLAN.md` §24.4） |
| DITR 独立全程 D0 | 空整网初始化、作者真实日志配置、50 轮、seed 24549500、双卡各 6（项目先单卡 12）、10-TTA 终评 + 单次原始点 | **未完成**；12-15 仅 3 更新/2 验证帧探针 [实测] | 作者权重与短程微调不能替代 D0；`docs/REPRODUCTION.md`、`full_training/docs/STATUS.md` |
| 历史短训资产 | 95 次完成训练中 94 次为 2/6/10 轮；288 条评测中 284 条来自短训 | 例：b1_input_518 82.85（2ep）、M1_blur_consistency 82.80/80.11（6ep）、F2 joint 79.77/74.93/74.12（10ep 随机点骨干）、p_center 77.38→p_reject 79.04（2ep）[实测·短训] | 只作趋势/误判模式/代理实现证据；不得与 50 轮或作者权重直接排名 |
| 新基线队列 R01–R08/A01 | LitePT-S、Volt-S、PointCNN++、VaViT-B、RangeViM、GeoID、Utonia、VINO、AnyUp | 均已登记协议/来源/待审；**未核到完训回执**（12-15 前）；服务器可能有未同步结果，先查 `litept_repro` [待核实] | `codex20261213@d0b0c09:full_training/docs/NEW_BASELINE_QUEUE.md`、`BASELINE_REPRODUCTIONS_2026.md` |
| 代码资产 | `main`：`pointcloud_lab/` + `configs/`；`deepseek/refactor`：`experiments/`（18 个 mock 占位 + 2 个真实入口 F0/P1）与 `reproduction/`；`full_training/`：24 个方案目录（3 共享底座 + 18 训练入口 + 3 纯评测），四支 47 训练位置，复现 15/21 阶段，合计 68 位置 | 状态口径：①机制代码已迁移 ②mock 链路验证 ③真实训练/评测代码 ④服务器实际运行验证；不得把目录存在当可运行结果 | `deepseek/refactor@a4a3a11:docs/STATUS.md` §2、`codex20261213@d0b0c09:full_training/docs/STATUS.md` |

## 6. 各研究分支/系列已做的工作

- **main 历史系列（11 月–12 月 11 日）**：多路线/Phase 4（695 冻结项）/Phase 5（1,383 静态节点）/连续窗口；B1–B37、C01–C26、EXP-*、STAGE*、P201–P248 等；自主 Plan A/B/C；DITR 性能诊断；相机覆盖与 HET 专项；有效池化、质量、传播、时序诊断；作者权重 82.48 复评、PTv3 自训 80.62。归档 234 项正式评测、574 份回执（`main@5e0092f:records/`、`docs/EXPERIMENT_MASTER.md`、`docs/HANDOFF.md`）；**HANDOFF/EXPERIMENT_MASTER 停在 12-05，已过时**。
- **r01/r02/r03 与 PR #1–#3**：r01 5 commits、r02 = r01+18、r03 = r02+37（相对 main ahead 50 / behind 4；merge-base `ab9f30e`）；PR #1（r01→main）、#2（r02→r01）、#3（r03→r02）均 open draft、无评论/审查，PR #1 mergeable=dirty。**未整支合并**；r03 含 Claude 恢复工作区（`recovery/*`）、`20261205_methods_r04.md`、`20261206_antigravity_mapping.md`、R04 条件与维护记录、VINO 预检等。研究文档/配置/分析已整合入 main；r02/r03 机制在 `experiments/` 有等价重实现（见 [R03_REDESIGN_SOURCE_INDEX.md](archive/R03_REDESIGN_SOURCE_INDEX.md) §4）；独有代码以 tag 保存。PR 处置建议 close-as-superseded，待用户确认（[PR_HISTORY.md](archive/PR_HISTORY.md)）。
- **redesign 两兄弟分支**：`codex/redesign-202612-implementation`（+3 独有：legacy reuse、DITR 差异与有效优化器、直接运行/科学对照分离）与 `codex/redesign-202612-mechanisms`（+4 独有：语义槽/子块解码等）；共享 r03 全部 50 commits + redesign 文档/代码（`redesign.py`、`anchorup.py`、`subpatch.py`、`proposal_model.py`、`region_correspondence.py`、`local_slots.py` 等）。两者互不为祖先；12-11/12-13 回执记录 `9c08646` 冻结快照，工作区及上游 dirty 差异未附，实际导入内容待核，分析在 `records/analyses/redesign_20261213_*.csv`；**无完整训练结果**，mech 语义槽/子块无回执。`IMPLEMENTATION.md`、`DECEMBER_TASK_IDS.txt`、更新版 README 已并入 `docs/research/redesign_202612/`，独有代码以 tag 保存。
- **deepseek/refactor**：在 `360e7ec` 上 60 个 round2/3 重构 commits（ahead 69、behind main 1）；建立 `experiments/`、`reproduction/`、`docs/STATUS.md`、`EXPERIMENTS.md`、`REPRODUCTION.md`、`RESEARCH_PLAN.md`、`RESEARCH_CHARTER.md`、`EXPERIMENT_PROPOSALS.md`、`EXECUTION_LAYER.md`、`ACCEPTANCE.md`；收录 12 月 13 日 129 项队列分析、历史 535/574 回执总表、F0/P1 真实入口；18 守卫/72 断言、mock 端到端验收（`ACCEPTANCE.md`）。注意：`STATUS` 为 12-11 观察，队列状态已过时；`experiments/` 多数为 mock 占位。
- **deepseek/full-training**：`a4a3a11` + 15 commits（ahead 84、behind main 1）；7 个独有（12-15）：`§4.1/§4.2` 图像（多层等容量+语义细节+块内 RGB/打乱坐标对照）、`§5.2` 对应两解法（3×7 候选+细偏移 / 相机系坐标回归+Kabsch，7 条件验证与截断误差选模）、`§4.4` 深度辅助三组、`§6.1` 粗细分工四组、R01–R08/A01 复现队列、STATUS 第二批；8 个与 `codex20261213` 共享（含 `f134259`、`9dfcff9` 等）。
- **codex20261213**：在共享链上 +13 独有 commits（12-15）：仅本地 ViT 权重的 DITR 探针、H800 单卡探针与 DITR 断点续训修复（`699587d`、`b35b7f1`）、四方向可复现基线计划、作者结果与诊断、训练阶段/服务器输出路径盘点、与完整 DeepSeek 分支对账、假设→服务器就绪映射、整合完整 DeepSeek 实验实现、批量调度与 AnyUp 评测、服务器 preflight、缺资源跳过与重试、后台准备资产与冻结学生依赖修复、排队匹配的单次 DITR 基线评测（`d0b0c09`）。`full_training/docs/` 含 `STATUS`、`EXPERIMENT_PROPOSALS`（12-15 修订）、`EXPERIMENT_EXECUTION_GUIDE`、`NEW_BASELINE_QUEUE`、`BASELINE_REPRODUCTIONS_2026`、`BASELINE_PAPER_EVIDENCE_2026`、`SERVER_BATCH`。
- **gemini**：`main@5e0092f` + 3 commits（12-16）：`docs/literature/` v2.2 体系（RULES/SCHEMA/INDEX/BACKLOG/COVERAGE/24 份卡片文件 + B01–B03 批次 + 6 份综合报告）、`THESIS_IMPROVEMENT_ROADMAP_20261216`、`CODE_EXPERIMENT_FORENSIC_AUDIT_20261216`（与本地 `代码与方案审计/` 同名文件逐字节一致，已 diff）。**其数值/结论基于 main 截至 12-11 的 234 项评测 + 文献**；其“单 seed/Batch 6/2ep 微调”建议部分已过时（见 §12 矛盾项）。
- **survey/\***：7 个分支全为 main 祖先，内容已全部在 main，无独有提交（`branch_graph.md`）。
- **recovery/\***：`recovery/claude-applied-20261204`（1dd9cb9，恢复 Claude 工作区于 97caeb2）与 `recovery/claude-local-20261204`（2b2fb4b，归档补丁未应用），behind main 10；对应 r03 的 Claude 恢复记录。**本地未同步资产处置**：`deepseek/refactor` 本地 3 个未推送 commits（`7283ca2`、`42036cd`、`839b0ec`）已 cherry-pick 合入整理后 main；`github_claude/pointcloud` 的 6 个未提交修改中，5 个代码文件与 `recovery/claude-applied-20261204@1dd9cb9` 相同，**已回补进 main**（`pointcloud_lab/{metrics,phase4_methods,proposal_model,training_protocol}.py` + `tests/test_proposal.py`，测试通过）；`docs/HANDOFF.md` 的 12-09 增量归档为 `docs/archive/HANDOFF_20261209_delta.md`（补丁/文件/zip 在备份；工作区未改动）；redesign worktree 4 个未跟踪文件归档于 `docs/archive/r03/redesign_worktree_untracked/`；主仓库 11 个 unreachable commits 仅保留于本地 `.git` 备份（无独立新成果，见恢复报告）。

## 7. 重要发现与证据范围（先看口径，再看数值）

**口径规则（最重要）**：
- **作者权重复评** ≠ **独立完整训练**；前者不能替代后者的对照；复现必须登记“作者公开成绩 / 作者权重复评 / 自训正式终评”三列。
- **训练期普通验证**（5 cm 采样、单次）≠ **正式评测**（2.5 cm 预采样 + 逆映射、5 cm 分片、原点恢复）≠ **TTA**（作者 nuScenes 为 5 尺度×原向/翻转共 10 组）。PTv3：普通最佳 78.17 vs 10-TTA 80.62；DITR：普通最佳 82.27（第 40 轮，作者日志）vs 终评 83.06；本机 DITR 复评 82.48 的 TTA 数未证实。**不同协议分数不得直接相减归因。**
- **短训（2/6/10 轮）** 只作过程观察、误判模式与代理实现证据；**不得**用于最终排名或淘汰方向；94/95 完成训练、284/288 评测为短训。
- **单种子**：历史内部实验 seed 20261101；不能把同一权重下 150 场景配对区间当作跨训练种子方差；小幅差值（<0.2–0.4 pp 噪声尺度）需谨慎。
- 场景配对区间只反映固定权重下的验证场景组成敏感性；不能替代独立测试或多种子重复。

**已核实、可作长期依据的发现（带范围）**：

1. **DITR 硬加法融合的缺图崩塌是结构性的**：作者权重 0-cam 37.5 [文献]；本机 EXP-L1 control 82.58→37.27；L1 uniform（10 轮）0-cam 37.27→73.29、6-cam 82.58→82.03（−0.55，construction_vehicle −4.00），仍低于纯点 PTv3 78.17/80.62；D1 逐点计票 0-cam 36.2–36.7 [实测·短训]。
2. **纯点底座 + 视觉残差可保住 0-cam**：F2 联合/隔离（10 轮随机点骨干）六路 79.77/79.50、前视 74.93/74.79、无图 74.12/74.06（≥同批 10 轮纯点 73.91）；同权重仅前视比无图全场 +0.805，前视锥内 +7.350，锥外无点改对/改错；点头→融合头净改对 127,255（改对 256,270/改错 129,015）；联合 vs 隔离三项差区间均覆盖零 [实测·短训]。**结论边界**：只证明“当前结构下在线图像有贡献 + 可保住 0-cam”，不能证明联合训练未削弱独立点能力或优于等容量纯点修正（`RESEARCH_PLAN.md` §23.5）。
3. **粗层注入 + 多级 3D 空间传播承担 DITR 大部分视觉增益**：DITR 论文消融“分割头前 82.5 vs 全部解码块 83.1”；本机 B9 `stage_idx=0` 实为最粗 40 cm/256 通道层（参数差核对：drop_dec0 −262,912、drop_dec1 −131,456、only_dec3 +65,728）；only_dec0 81.59、drop_dec0 80.37（−1.86）、drop_dec1 82.54（+0.31）、drop_dec2 82.39（+0.16）、drop_dec3 82.25；b25_route_fixed（仅最细层）77.26 vs dense 81.78；route_support 81.54、投影行 −86.31%、589.29 vs 589.19 ms/帧、≥40 m −2.721 [实测·短训 2 轮，作者权重起点]。**结论边界**：层号命名以实测参数差为准；仅粗层结论需与 `scale` 等容量组配合，不能只凭总分。
4. **有效行隔离修正 BN 盲区污染**：F0 valid_isolated vs original（6 轮、DITR 起点、random_one 训练）六路 81.61 vs 81.11（+0.506）、前视 +0.127、无图 +0.320（区间覆盖零）；两类改动（赋值 + 参与投影行）同时发生，独立作用未识别 [实测·短训]。
5. **视觉空间分辨力是 clean 上限的头号已证信号（短训）**：b1_input_518（2ep，6 路）82.85 vs 2ep control 82.23（+0.62），bicycle +2.50；b1_local_hires_control 82.53（+0.30）；但该组同时改训练/推理尺寸且运行目录有未提交改动（跨历史协议，星号行）；局部重编码 b1_local_hires_dino 82.25 下降源于孤立裁块+硬粘贴实现缺陷，不否定局部高分方向 [实测·短训 + 源码]。
6. **M1 模糊增强/一致性**：6 轮、DITR 起点对照：原图 82.65/78.96/48.90；仅增强 82.48/79.87/52.04；+一致性 82.80/80.11/52.11（clean/blur/front）。仅增强抗模糊净增量 +1.083（区间 [+0.760,+1.520]），正常 −0.172；再加一致性相对仅增强：模糊 +0.245、正常 +0.324、抗模糊差 −0.078（区间 [−0.326,+0.115]）、前视 +0.068（覆盖零）。**保留模糊增强为强参照；一致性作一般正则候选，尚无额外抗模糊证据** [实测·短训；与 gemini“三赢”表述的差异见 §12]。
7. **对应分支 L2 内部单调增益（2 轮、DITR 起点、混合扰动）**：p_center 77.38 → p_offset 78.39（+1.01，16 类全正，±3° 领先 +1.39/+1.41）→ p_geom 78.71 → p_imgdepth 78.76 → p_reject 79.04（±3° 反超 p_center +2.02）→ p_oneway 79.09 → p_asym 79.25；p_distill 78.51（相对 p_prior −0.74）。需以 p_center 为组内基准；与完整 DITR 四层对照 82.32 的差距混合结构/预训练利用/训练过程，不能归因于单模块；p_asym 实为 2D bin 均值回采，不是真正双向交互 [实测·短训 + 源码]。
8. **区域融合与传播诊断**：区域融合 2 轮 scratch：加本点细节 vs 仅语义，仅前视锥内 +1.222、锥外 −3.554、全场 −2.702；辅助损失组点头初始错误多 6,482,100、锥外 −3.918，暂缓 [实测·短训]。VISPROP 固定前视净增 49,453（改对 137,392/改错 87,939），可靠性筛选少改错 21,998 也少改对 31,983；D1 按块去重六路仅 +0.060、无图 −0.448（卡车 −3.94）[实测·短训]。
9. **退化/偏移基线（L2 control 2 轮混合扰动，6 路）**：clean 82.320；dark 81.851（−0.47）；blur 80.547（−1.77）；yaw ±1° −0.54~−0.62；yaw ±3° 78.859/78.656（−3.46/−3.66）；triple −5.27~−6.31；单路 −13.86~−15.18；20–40 m 行人 IoU 69.82→±3° 均值 46.59 [实测·短训]。
10. **短训排序不可靠**：同名中心选相机/门控/局部注意力：2 轮 82.52/82.24/82.23，10 轮 82.40/82.52/82.42，第一名变化；作者 PTv3 第 10 轮距最佳 8.83、DITR 差 3.16；DITR 第 6→10 轮仅 +0.04 但到最佳仍 +3.16；SemanticKITTI 第 10→20 轮还降 0.11、到 50 轮 +4.16 [实测/公开日志]。
11. **P1 逐点残差易受单场景驱动**：10 轮纯点 +0.375（区间 [−0.426,+0.975]），去掉场景 `6498fce2f3` 后 −0.159；LSS 中心化 +0.317；中心化 vs 逐点 −0.058 [实测·短训]。
12. **DITR 新探针**：12-15 H800 单卡（79.18 GiB）D0/F0 各 3/3 更新、2 验证帧；CE 2.7394/2.7462；训练峰值显存 27.92/27.72 GiB；约 265 s 含启动；仅记录运行情况，不代表收敛或精度 [实测·探针，服务器路径 `full_training/runs/ditr_pair.2zdNxDBi`，commit `699587d`]。

完整逐项数值与原始回执见 `docs/RESEARCH_PLAN.md` §23–§24、`records/analyses/`（`evaluation_evidence_20261214.csv`、`redesign_20261213_comparisons.csv`、`redesign_20261213_evaluations.csv`、`redesign_20261213_epochs.csv`、`camera_coverage_effects_20261213.csv`、`branch_class_effects_20261213.csv`、`author_training_curves_20261214.csv`、`all_job_receipts.csv`）。

## 8. 失败方法、错误实现与教训

> 区分“路线被证伪”与“实现/对照写崩”。后者不得当作路线无效。

| 案例 | 表面结果 | 实际原因/定性 | 教训 | 来源 |
|---|---|---|---|---|
| EXP-L2 九组 vs L2 control | 77.38–79.25 vs 82.32，全线 −3.1~−4.9 | 九组拆掉 DITR 四级预训练注入，只训 2 轮随机单级 64 维头；control 保留四级 | 机制对照必须同底座单变量；组内以 p_center 为基准 | `gemini@4fa9a01:docs/literature/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md` §2.4、§3；`docs/RESEARCH_PLAN.md` §23 |
| b15_static_evidential / b15_complement | 69.59/69.79，−12.5 | 拆四级融合 + 随机线性头 + 2 轮 + 0.99 截断/梯度畸变 + 未收敛噪声门控目标 | 证据理论/不确定性方向未被否定；须在强底座/独立点底座重设计 | 同上 §3 悬案 1 |
| b1_local_hires_dino | 82.25 < 自身对照 82.53 | 每相机仅裁 1 块 112×112 孤立送入 DINO 后硬覆盖，丢全局上下文/位置尺度并造接缝 | 局部高分/上采样路线未被否定；需重叠/全图锚点/残差融合对照 | 同上 §3 悬案 3；`docs/audits/RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md` |
| b2_multilayer | 82.03，−0.20 | 仅 2 标量、softmax 初始化 0.5/0.5，首步硬混中层特征休克已适应末层的投影层 | 新增分支应零初始化残差/恒等起步 | 同上 |
| b4 LoRA/Adapter | 82.41/82.35（仅 +0.18/+0.12） | 新模块挂 `img_enc.blocks.*` 被 `img_enc\|block` 正则误压 10× LR（2e-5），只训 2 轮 | 参数分组按实际模块核对；记录每组 LR/模块名/参数量 | 同上 §3 悬案 4、§5.1 |
| local_attention | 82.23 == ctrl | 仅 4 维原始 XYZI 作 Query + `tanh(alpha=0)` 使 Q/K 首步梯度为 0 | 匹配 Query 用含几何邻域语义的浅层点特征；避免死门鞍点（可用中心偏置如 +3 或末层零初始化） | 同上；`研究方案与代码实现一致性复核`（“非零梯度非通用规则”的修正） |
| b3_freqfusion_pair_control / b3_geometry_depth_detail / p_detail_geometry | −0.06 / +0.26 / 0.00 | 真 FreqFusion 因 MMCV CARAFE 算子阻塞未运行；对照实为浅层 RGB 拼接/静态 3×3 DWConv+1 标量/9 维原始 RGB 差分+576 参数 | 不得以代理/未跑通断言频域路线无效；内容自适应算子须完整实现并核验 | 同上 §2.1、§5.2 |
| b7_* / B33 / B34 / P1 LSS | ±0.3 pp 晃，去 1 场景翻转 | 全为解码器 `seg_head` 前 2K–12K 参数末端创可贴；B34 CPU scipy cKDTree 墙钟 +56%；P1 1.0 m 粗格无邻域特征聚合 | 禁止末端微头替代骨干创新；邻域检索用 GPU；机制进入编码/解码内部 | 同上 §2.2；`研究方案与代码实现一致性复核` |
| p_asym“双向交互” | +0.15 pp | 仅把点特征 scatter 到 27×48 网格求均值再采回，无 2D 卷积/注意力、不更新视觉图 | “双向”须有真实 2D 上下文精炼，否则不称双向 | 同上 §2.3 |
| p_offset_cov_constant vs cov_geometry | 78.29 vs 78.30 | 固定 0.5° 先验下半径差 <0.03 token（<0.4 px），近似未改 | 几何先验须能产生可区分覆盖；先测候选命中率/半径分布 | 同上 §2.3 |
| 区域融合（均值/亲和/辅助监督） | 六路/前视/无图均低于逐点细节 | 2 轮 scratch 欠训 + 硬体素混类 + 辅助损失放大点头初始错误 | 暂缓，不作为最终排名；须在充分底座与明确互补假设下重验 | `docs/RESEARCH_PLAN.md` §23.5；`研究方案与代码实现一致性复核` |
| 旧 CSR valid_pool/valid_both | 首步非有限崩溃 | 零填充 MaxPool/空组哨兵与 BN 无效行耦合；旧版另有 B12 无效视觉值传播 | 无效行不参与投影/BN；掩码感知池化；有效行 `LayerNorm`/有效行 BN | `main@5e0092f:docs/HANDOFF.md`、`records/analyses/phase4_invalid_visual_risk_20261203.md` |
| 标签映射错误 | 离线诊断撤回 | 错误标签映射；原始记录保留，不计入模型排名 | 标签/维度校验；撤回记录保留血缘 | `codex20261213@d0b0c09:docs/STATUS.md` |
| 7 项沿用旧训练未确认 | 129 队列阻塞/复用 | 历史复用缺证；牵连 13 项评测；3 项 M1 偏移评测未达原定条件 | 复用须有匹配证据；缺证不补算/不重跑已确认项 | 同上；`docs/EXPERIMENTS.md` |

## 9. 网络设计的重要选择与依据

1. **点云为主、图像为辅**：0-cam/盲区/单前视是真实部署条件；纯点基线（PTv3 80.62、LitePT 文献 82.2/80.4）决定下界与卖点；不把“满相机高上限”当作唯一目标（`FOUR_BRANCH_RESEARCH.md` §01、§06）。
2. **融合位置与层级**：粗层（40 cm/256 通道）注入 + 多级 3D 解码传播；中细层是否重复注入需按 `b9` 与等容量尺度和层号核对；代码 `stage_idx` 与论文 dec 编号方向相反（0 最粗、3 最细）。`scale` 组实现真正“本点 − 40 cm 父格均值”，而 F 的“细两层差异”是解释性假设而非显式差分（`研究方案与代码实现一致性复核`）。
3. **有效行/掩码处理**：仅有效行进入 `proj_image_feat`/BN（F0 方向），隐藏层 `LayerNorm` 或有效行统计；零填充 MaxPool 改为掩码感知有效池化；0-cam 输出严格退化为纯点。F0 的 original/masked_max 两因子与“原池化+全投影后无效置零”尚未完整拆分。
4. **点云分支内部化**：E（5/10 cm 子流形卷积局部 + 40 cm 区域摘要交叉注意力）与 U（20→10、10→5 父子细节残差 + 逐通道门控）进入骨干；E 同时改浅层与区域摘要，若主张区域摘要贡献需另设“只换浅层”对照；E+U 单独组合不能直接用含整束增强/回填的完整整网替代；需 P0′ 同实现对照（`full_training/docs/STATUS.md`、`研究方案与代码实现一致性复核`）。
5. **视觉侧分辨率/上采样分开**：真实高分输入、更密输出网格、对已有特征读得更准是三个因素。b1_input_518 只作上限参照；A01（AnyUp 五种方案：原生、双线性、AnyUp、真高分辨率、放大 RGB 后编码）先做固定 DITR 权重推理对照；内容感知频率算子作为独立候选（`BASELINE_REPRODUCTIONS_2026.md`、`研究方案与代码实现一致性复核` §“两项优先重设计”）。
6. **对应与融合解耦**：对应分支先回答“整幅外参偏差、局部遮挡、跨帧运动”，再回接分割；分割内对应必须保留四级 DITR，仅替换视角内 9 候选采样，真值外参只用于评测、不参与搜索；学习式匹配独立成几何任务（3×7 候选+细偏移；相机系坐标回归+Kabsch，按全点截断平均误差选模）；`p_reject` 的 null-class 显式拒识保留为候选（`docs/EXPERIMENT_PROPOSALS.md` §5、`full_training/docs/STATUS.md`）。
7. **独立点头 + 视觉残差**：`z_fused = z_pt + m·g·δ`，视觉修正只作用于可投影/有效点；全无图时直接输出纯点；训练时联合/隔离需分别报告；F 的视觉头为逐点 2 层 MLP（无 3D 空间传播），故只能按“端部视觉修正”解释；是否升级为 3D 空间残差解码器（F-Spatial 类）属待审候选（`gemini` 审计升级 1、`研究方案与代码实现一致性复核`）。
8. **训练期图像教师**：同一纯点学生，T1 类别关系 / T2 错位图像关系 / T3 对齐图像关系；图像与点相似度温度 0.1，辅助 KL×0.1，仅跨图像块邻点；部署不读图像/投影/相机掩码；须与纯点、类别关系、错位组比较，不能只赢错位组就称视觉有效（`FOUR_BRANCH_RESEARCH.md` §04、`full_training/experiments/image/teacher_relation`）。
9. **鲁棒性/质量**：先用数据暴露与一致性区分“绝对收益”和“抗退化收益”；M1 仅增强作强参照；UP-Fuse 式不确定性门控、AMD 等为候选；门控若声称可信须看可靠/故障/失配输入下的开闭次序与覆盖—错误曲线；双侧可靠性（相机 + LiDAR 自身）为开放方向（`FOUR_BRANCH_RESEARCH.md` §22；`docs/EXPERIMENT_PROPOSALS.md` §6）。
10. **新基线/新底座**：LitePT-S 50 轮作为 E/U 之外轻量系统参照；RangeRet 作 SemanticKITTI 距离图对照；是否替换 PTv3 作融合底座需用户批准（R01）；PointCNN++ 需编译与速度验证后小范围试（`BASELINE_REPRODUCTIONS_2026.md`）。
11. **协议**：新自定义实验按所选直接基线完整周期；机制消融组内匹配（同实现、同初始化规则、同数据/相机曝光/训练/选模/终评）；整网性能比较允许多因素同改，但结论只归给整体；不把短训排名、跨协议差、作者权重与自训差当模块贡献（`AGENTS.md` §3、`docs/EXPERIMENT_PROPOSALS.md` §2）。

## 10. 假设状态：已确认 / 待验证 / 已证伪（按证据范围）

**已确认（在注明条件下成立，不超范围外推）**
- DITR 硬加法融合缺图/盲区崩塌真实存在；仅靠相机 dropout 不能把 0-cam 拉到纯点水平（73.29 vs 78.17/80.62，10 轮）；结构隔离 + 纯点独立监督可保住 0-cam（F2 10 轮 74.12 ≥ 同批纯点 73.91）——[实测·短训/作者权重]。
- 粗层（40 cm/256 通道）视觉注入 + 多级 3D 解码传播是 DITR 现有增益主来源；仅最细层注入显著变差——[实测·短训 + 作者消融]。
- 有效行隔离消除 BN 盲区污染带来组合收益（F0 六路 +0.506）——[实测·短训]；独立归因未识别。
- 视觉空间分辨力提升在短训中对小目标有正信号（b1_input_518 82.85、bicycle +2.50）——[实测·短训，混协议]。
- 模糊增强提升模糊下表现、略伤正常；停止梯度一致性可把正常精度拉回，额外抗模糊未证实——[实测·短训]。
- 解码器层号以参数差/实测为准（`stage_idx=0` 为 40 cm 层）；“解码层号按论文从粗到细”易误读——[源码+实验]。
- 2/6/10 轮短训排序会在 10 轮翻转；不得用短训排名提前淘汰——[实测 + 作者日志]。
- 历史负判中的实现事故（L2 全线、b15、b1_local_hires_dino、b2、b4、local_attention、p_asym、cov_geometry、b3 代理）——[源码+回执]。

**待验证（有依据但未获充分匹配实验；一律标“潜在研究贡献/待审方案”，不得提前写进论文创新）**
- D0 独立 50 轮 DITR 从头复现能否达到/接近作者 82.27（普通）/83.06（终评）；单卡 12 与双卡各 6 的差异。
- 完整周期下 E/U（含 P0′ 与浅层单独对照）对纯点的净收益、对稀疏/薄结构/远距的作用。
- 融合新结构（F-Spatial/受保护双路径、masked valid rows + 零偏置门控、粗细尺度分工、六路教师、冻结学生 O/P/V 修正头）能否同时实现 6-cam 高上限与 0-cam 不退化。
- F-MLP（逐点修正）vs F-Spatial（注入后 3D 空间传播）的差值；现有 F 是否只是端部修正。
- 图像侧：内容自适应频率分解、深度边界阻断、DINOv3-L、INSID3 去偏、AnchorUp/NAF/AnyUp 稀疏/点驱动上采样、真高分教师；**“频率引导放编码前还是编码后/解码后更好”** 属未验证问题（详见 [DEPTH_STANDARD.md](DEPTH_STANDARD.md) §5）。
- 对应：整幅标定纠偏、9 候选接入 DITR、null-class 拒识、深度次序、距离自适应搜索；`p_reject` 在完整 DITR 内是否仍有增量。
- 训练期图像教师（T1/T2/T3）能否让无图部署的纯点学生获得可跨覆盖区迁移的收益。
- 退化/质量：UP-Fuse 式门控、AMD、双侧可靠性、真实 SemanticSTF 天气；门控置信度是否校准。
- 新基线：LitePT-S、RangeRet、PointCNN++、VaViT、Utonia 等复现与公平比较；PointCNN++ 浅层替换收益。
- 跨库：SemanticKITTI（16% FOV）、SemanticSTF（8.8% FOV）迁移与联合训练；IPFP 式训练期反投影（官方代码未定位）。
- “纯点最优无块解码器 vs 多模态盲区传播”角色反转（LitePT-S vs LitePT-S*）——仅跨论文推论。
- 每个关键小幅差值的随机种子重复必要性；场景配对区间只覆盖场景变异。

**已证伪/不可作为结论（限定条件）**
- “用短训（2/6/10 轮）排名即可决定方向/淘汰候选” —— 不成立（排序翻转、作者曲线）。
- “仅最细解码层注入可替代四层/粗层注入” —— b25_route_fixed 77.26，差。
- “均匀相机 dropout 能把 0-cam 追平纯点” —— 73.29 vs 78–80，未达；且 6-cam 掉点。
- “b1_local_hires_dino 证明局部高分无效 / b15 证明证据融合无效 / L2 证明后融合无效 / b3_freqfusion 对照证明频域无效” —— 均为实现或对照缺陷，不能这样推断（见 §8）。
- “p_asym 已实现真正的 3D↔2D 双向交互” —— 源码不支持（仅 2D bin 均值回采）。
- “p_offset_cov_geometry 的几何协方差有实际效应” —— 该实现下半径差 <0.03 token ≈ 未变。
- “直接特征蒸馏 P-Distill 在 2 轮微调期有效” —— 相对 p_prior −0.74（仅短训；不等于关系蒸馏/预训练蒸馏无效）。
- “B33/B34/P1 LSS 等末端小模块可作论文贡献” —— 均在噪声/单场景驱动范围；方向（局部几何/边界/编码内部）本身未被否定。
- “DITR 作者权重 82.48 与 83.1 的差距已解释” —— 未证实（TTA 数/配置缺口）；不能归因于某一模块。

## 11. 未解决的重大问题

1. **DITR 口径缺口**：82.48 与作者 83.06/83.1 的差是否仅由 TTA 数/分片/评测变换造成？需同权重补缺评测，不重训；D0 独立全程训练尚未开始。
2. **完整周期下的真实排序**：所有 50 轮对照（D0、LitePT-S、E/U、F、F-Spatial、图像频率/上采样、对应、教师、跨库）尚无结果；2/6/10 轮只有趋势价值。
3. **“满模态上限 vs 0-cam 下界”能否同时成立**：现有证据分别支持两端，缺少同一完整底座下的联合验证；6-cam 融合上限受“视觉注入后无 3D 空间传播/仅端部 MLP”限制的假设待 F vs F-Spatial 裁决。
4. **归因边界**：E 合改浅层与区域摘要；F0 合改赋值与投影行；b1_input_518 合改训练/推理尺寸；M1 增强 vs 一致性；区域融合辅助损失放大点头错误；均需拆分/等容量对照。
5. **频率/上采样真实收益**：B3/B1 线索、A01 离线对照、FreqFusion 内容核与深度边界阻断尚未形成受控对照；编码前/编码后频率引导无项目实证。
6. **编码前/编码后融合位置**：DITR 论文测过编码前 vs 全解码 vs 末解码（Tab. 5，但含原实现限制）；B9/FUSION-POS 属历史/未完成；新结构下的编码期交互仍开放。
7. **对应接入分割**：§5.3 要求的“融合前点表示查询、只替换赋值、保留四级融合”入口未落实；L2 末端融合与完整 DITR 不可比。
8. **数据与资产缺口**：R01 LitePT 作者日志采集器漏行；R08 VINO 解析首条损失误当轮均值（保留原件重采即可）；服务器 `litept_repro` 旧运行未盘点；SemanticKITTI/SemanticSTF/新基线权重/数据待下载与核对；`184→129` 计划差额需服务器侧恢复计划清单。
9. **历史证据缺口**：PTv3 自训第 2/6/10/20/最佳轮日志缺；12 月短训缺逐轮验证与实测 LR；旧运行环境未提交差异文件未附；28 项评测无场景矩阵；旧 129 队列中 7 项沿用旧训练未确认、3 项 M1 偏移未达条件（不重训补表）。
10. **服务器实时状态未知**：本轮未访问服务器；12-15 后是否有 D0/F0/新队列运行结果、是否有未同步权重/日志未知；所有“运行中/最新”须以新回执为准。
11. **清理与合入决策（本地已完成，远端待用户确认）**：PR #1–#3 建议 close-as-superseded；r01/r02/r03/redesign 未整支合并，文档/配置/分析已并入、代码由 tag 保存；deepseek/refactor 被 codex20261213 包含，codex20261213 与 full-training 已合入；本地 3 个未推送 commits 已合入；Claude 脏补丁/11 个 unreachable/redesign 未跟踪文件已归档或备份；文档体系已统一。普通授权分支 push 允许；正式合入、删分支/关 PR/建五分支待用户集中确认。

## 12. 分支间矛盾与易混点（本轮核对发现，须保留双方来源）

1. **M1 的表述**：gemini 路线图把 M1 概括为“clean/blur/单视角三赢”，并称“抗模糊净增量 +1.083”来自“停止梯度一致性”；codex 12-13 复算与 `RESEARCH_PLAN.md` §23.4 明确：+1.083 是**仅增强**相对原图的抗模糊净增量，一致性相对仅增强的额外抗模糊为 −0.078（区间覆盖零），一致性主要贡献是把正常精度从 82.48 拉回 82.80。**以后者为准**；gemini 表述需修正。
2. **“DITR 点云解码器第 0 步仅剩 37.27%”**：gemini 审计如此表述；本地 `研究方案与代码实现一致性复核_20261216.md` 指正：37.27 是另一模型无图条件成绩，不能写成“替换后第 0 步实测”。**以后者为准**。
3. **“第 1 步非零梯度”红线**：gemini 审计要求新增门控/残差第 1 步非零梯度；本地复核指出零初始化末层同样会使前层首步梯度为零，不能把“所有模块第一步非零梯度”当通用规则，应检查预定的学习顺序、非零输出与更新。**以本地复核的限定为准**。
4. **F 的定位**：gemini 审计建议 F 升级为 F-Spatial（受保护双路径 + 视觉注入后 3D 空间传播），并以“F 缺 3D 空间解码”解释其上限；本地复核认为 F 方案本身规定逐点修正、代码在其范围内遵照方案，“视觉没有传播”是设计假设而非已证原因，且 F 是待验证的端部基准。**两者可共存**：F 作基准、F-Spatial 作待审候选，但不得以 gemini 的归因替代对照。
5. **gemini 路线图的操作建议已部分过时**：其阶段 1/2 写“单 seed 20261101、10ep/50ep 复用 80.62 权重微调、2ep 不做结构重写”，与 2026-12-14 用户“新训练按所选直接基线完成全部轮次或步数、撤回第 6/10 轮收尾”及 12-15 `full_training` 完整周期方案不一致。**后续实验设计以用户 12-14+ 决定与 `docs/EXPERIMENT_PROPOSALS.md` 为准**；gemini 路线图作文献/优先级参考。
6. **状态数字时点**：`deepseek/refactor` STATUS（12-11）：129 队列 completed 26（训 7/评 19）、running 2、blocked 23、pending 75、reused 3；12-14/12-15 口径：129 项完成 30 训/73 评、blocked 23、reused 3。前者是旧观察，不矛盾；引用须带观察时间。
7. **SemanticSTF/SemanticKITTI 覆盖率口径**：`FOUR_BRANCH_RESEARCH.md`/12-13 表（STF 8.80%、SK 首帧 15.04%）与 main 旧 EXPERIMENT_MASTER（STF 7.91%、SK 原始点 16.18%）数值不同；分母/帧范围/校正口径待核实，引用时注明来源。
8. **“82.85 全场最高分”**：gemini 路线图称 b1_input_518 82.85 为“234 项最高”，但这是 2 轮短训且同时改训练/推理尺寸、运行目录有未提交改动；不能与 50 轮/作者权重横向排名。
9. **分支依赖方向**：`codex20261213` 与 `deepseek/full-training` 都从 `360e7ec` 派生并共享 8 commits，之后分叉（`699587d`、`b35b7f1` 在 codex 独有；`83115ba` 等 7 个在 full-training 独有）；`deepseek/refactor` 与 `deepseek/full-training` 不含 main 的 `5e0092f`（behind 1）。合并时必须保留双方修复与记录，不能简单以任一方覆盖。
10. **本地未推送 3 commits** 与远端 `deepseek/refactor@a4a3a11` 不同（本地 `839b0ec` 多 3 个 12-14 提交）；引用“deepseek/refactor”时须写清远端 SHA 还是本地未推送。

## 13. 证据索引（文献 / 实验 / 源码 / 审计）

> 只给入口与用途，不复制回执内容、论文正文、聊天记录或原始数据。引用时带 `branch@commit:path`、`run_id/job_id`、观察时间或文献卡 ID。

| 类别 | 入口（最终 main 布局） | 内容与用法 |
|---|---|---|
| **文献库（现行）** | `docs/literature/`：`README.md`、`RULES.md`、`SCHEMA.md`、`START_HERE.md`、`INDEX.md`、`CANDIDATES.md`、`batches/`（B01–B03，卡在 `batches/*/cards/`）、`EXECUTIVE_SUMMARY.md`、`RESEARCH_SYNTHESIS.md`、`LITERATURE_SURVEY_REPORT.md`、`METHOD_COMPARISON.md`、`BASELINE_CANDIDATES.md`、`RESEARCH_OPPORTUNITIES.md`、`PROTOCOLS.md`、`scripts/` | 唯一活跃文献库（v2.2）；按 `RULES.md` 使用；卡/批次有 L 级与原文定位；引用前核 L 级与 `SCHEMA`；含 2026 新基线候选。旧 `docs/research/literature_202611/` 为历史叙事调研，冻结互链、不合并编号。 |
| **历史调研/专题** | `docs/research/`：`literature_202611/`（2025–2026 综述与机制深挖）、`autonomous_baseline_202612/`（11 维筛选/反误删、DITR 15 环节、A/B/C 与 P201–P248 专题）、`redesign_202612/`（00 证据重审、01–10 设计/协议/风险/实现规格）、`sensor_heterogeneity_202611/`（HET、PHASE5）、`20261126_proposal_experiments.md`、`20261101_multi_route_plan.md`、`ditr_maintenance_20261202.md`、`ditr_performance_20261202.md` | 问题定义、候选、协议与历史判断；已被取代处看 `archive/` 与最新方案。 |
| **实验总表与复盘** | `docs/EXPERIMENTS.md`（唯一实验总表）；`docs/REPRODUCTION.md`（复现总表）；`docs/RESEARCH_PLAN.md` §23（`#evidence-1213` 12-13 复盘）、§24（`#full-evidence` 12-14 短训边界与作者曲线）；`docs/FOUR_BRANCH_RESEARCH.md`；`docs/EXPERIMENT_PROPOSALS.md`；`full_training/docs/{STATUS,EXPERIMENT_EXECUTION_GUIDE,NEW_BASELINE_QUEUE,SERVER_BATCH}.md` | 查“做过什么、对照是什么、结果与限制”；计划看 `EXPERIMENT_PROPOSALS` 与 `full_training/docs`。 |
| **原始回执** | `records/server_uploads/<run_id>/<观察时间UTC>/`（`progress.json`、`jobs/`、`blocked.json`）；`records/experiments/<run_id>/README.md`（批次总结）；旧 main 回执见 `main@5e0092f:records/` | 数值最终依据；`run_id + job_id` 去重；观察时间与终态分开；旧回执非实时。 |
| **跨实验分析/复算** | `records/analyses/`：`all_job_receipts.csv`、`evaluation_evidence_20261214.csv`、`redesign_20261213_evaluations.csv`、`redesign_20261213_comparisons.csv`、`redesign_20261213_epochs.csv`、`camera_coverage_effects_20261213.csv`、`branch_class_effects_20261213.csv`、`author_training_curves_20261214.csv`、`four_branch_evidence_20261212.csv`、`paired_condition_effects_20261212.csv`、`reuse_20261211.csv`；历史 `phase4_*`、`experiment_code_coverage.csv` 等 | 配对区间/留一敏感性/逐类/覆盖/作者曲线；引用时写清“既有回执复算/回顾性”。 |
| **源码与实现** | `main`：`pointcloud_lab/`、`configs/`、`scripts/`、`tests/`；`deepseek/refactor`：`experiments/`、`reproduction/`；`codex20261213@d0b0c09` / `deepseek/full-training@e0406ca`：`full_training/experiments/{point,image,alignment,fusion,datasets}/`、`full_training/reproduction/{R01_litept…R08_vino,A01_anyup}/`、`full_training/scripts/`；`r03`/`redesign`：`pointcloud_lab/` 中 `redesign.py`、`anchorup.py`、`subpatch.py`、`proposal_model.py`、`region_correspondence.py`、`local_slots.py`、`sampling.py` 等 | 核对“方法名 ≠ 实际计算”；状态口径①–④见 `deepseek/refactor@a4a3a11:docs/STATUS.md` §2；`full_training/` 为完整训练实现与队列所在。 |
| **审计与复核** | `docs/audits/`：`CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`（= 本地 `代码与方案审计/` 同名文件，逐字节一致）、`RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md`（本地复核）、`THESIS_IMPROVEMENT_ROADMAP_20261216.md`、`点云144项实验审查与排程_20261216.md`；历史审计在 `docs/archive/audits/{20261210,20261214,20261216}/`；12-10 根目录分析 5 份在 `docs/archive/audits/20261210/`，11-04 早期分析 6 份在 `docs/archive/research/2026-11-04_ditr_and_ideas/` | 取证审计给“同名不同码/实现事故/玩具代理”清单；本地复核给对审计的修正与两项优先重设计；**二者冲突处见 §12**；本轮 7 份专项报告与明细 CSV 在 `docs/archive/audits/20261216/`。历史分析为二次材料，不作为最终数值依据。 |
| **公开论文/模型资源** | 论文与作者日志/权重：DITR（`RWTHVision/ditr`、HF 模型库与 `train.log`）、PTv3（Pointcept / HF）、LitePT、RangeRet、PointCNN++、VaViT、Utonia、VINO 等 | 复现协议、作者曲线、公开成绩；链接见 `REPRODUCTION.md`、`full_training/docs/BASELINE_REPRODUCTIONS_2026.md`；`BASELINE_PAPER_EVIDENCE_2026.md` 为论文数据。 |
| **归档** | `docs/archive/`：`PROJECT_CLEANUP_REPORT_20261216.md`、`BRANCH_ARCHIVE_INDEX.md`、`ASSET_MIGRATION_INDEX.csv`、`PR_HISTORY.md`、`DECISION_LOG.md`、`R03_REDESIGN_SOURCE_INDEX.md`、`MIGRATION_INDEX.md`、`handoff_log.md`（旧 HANDOFF）、旧 `EXPERIMENT_MASTER/MATRIX`、旧 runbook、`archive/r03/`、`archive/audits/`、`archive/meetings/`、`archive/research/` | 历史与失效文档只读追溯；迁移时不改历史 run_id/权重路径/回执路径。 |

## 14. 用户重要决定与来源（原文定位）

| 决定 | 日期 | 来源/引文定位 |
|---|---|---|
| 复用已有基线、按作者设置复现；AI 不得自行更换对照 | 12-09 / 12-13 | `codex20261213@d0b0c09:docs/STATUS.md`：“12 月 9 日用户要求复用已有基线、按作者设置复现，12 月 13 日明确 AI 不得自行更换对照” |
| **全程训练 + 四支独立**：两张 H100，时间和方案数量不设上限；点云可独立对点云；图像/对应/融合各选直接基线；沿各自完整轮次或步数，组内种子一致；**撤回第 6 或第 10 轮收尾的提议**；每轮保留损失、实测 LR、验证 mIoU、类别错误，非分割任务记对应主指标 | 12-14 | 首次写入 `f134259`（2026-12-14）；`deepseek/full-training@e0406ca:docs/STATUS.md` 与 `codex20261213@d0b0c09:docs/STATUS.md`：“**12 月 14 日用户决定**……撤回第 6 或第 10 轮收尾的提议。每轮保留损失、实测学习率、验证 mIoU 和类别错误”；详见 `docs/EXPERIMENT_PROPOSALS.md#reporting`、`AGENTS.md` §3 |
| 协议来源：PTv3 自训 50 轮/seed 28024989；DITR nuScenes 50 轮/24549500、SemanticKITTI 50 轮/32226192；历史 20261101 无跨组通用含义；论文最终成绩与自训正式评测同口径比较 | 12-14 | 同上 `docs/STATUS.md`“协议来源” |
| 12-15 授权：复用已有 `codex20261213` 分支，新增内容只放 `full_training/`；手动服务器实测；不启动正式训练/不排队/不删历史权重；DITR 按显卡适配卡数批量（先单卡 12 试，作者双卡各 6 保留为来源，D0/F0/F 直接比较保持同布局） | 12-15 | `9dfcff9`（2026-12-15）；`codex20261213@d0b0c09:full_training/docs/STATUS.md`：“授权边界”“**12 月 15 日硬件决定**” |
| 清理轮旧边界（原先只读本地、不 push；后经用户授权正常分支协作，仍不访问服务器、不启动训练、不删权重日志）；最终远端仅保留 `main/codex/gemini/deepseek/claude`，四工作分支初始化时与整理后 main 指向同一提交；main 为唯一正式科研资产与知识来源；重要研究方案/设置调整需用户确认；正式远端操作前集中提交审核 | 12-16 | 2026-12-16 用户清理任务说明（本轮本地执行依据；已写入 `docs/archive/PROJECT_CLEANUP_REPORT_20261216.md` 与 `docs/archive/DECISION_LOG.md`；远端清理待用户确认） |
| **新增独立审查阶段 + 多 AI 独立复检原则**：本地整合完成后不直接执行远端清理；创建临时远端审查分支 `cleanup-review-20261216` 并推候选、开 Draft PR #4 → `main` 供其他 AI 独立复检；**复检期间禁止**更新/合并 main、关闭 PR #1–#3、删除/重设旧分支、修改仓库权限/main 保护、删除备份、启动服务器训练；原 19 分支与 3 PR 保留供对照；临时审查分支不属于最终五分支，复检/修复/正式整合后删除；以后重要科研任务均采用多 AI 独立复检（执行 AI 不能仅凭自身检查认定完成；其他 AI 基于实际证据复检；用户决定是否合入 main） | 12-16（18:25 决策） | 2026-12-16 用户指示（本文件 §2 第 10 条、`AGENTS.md` §2.1、`docs/archive/DECISION_LOG.md`、`docs/archive/REVIEW_GUIDE.md`、`docs/STATUS.md`）；旧 PR 最终仍按 superseded 关闭（用户已定原则，待复检后执行）；main 保护最终采用 `enforce_admins=true`（待正式阶段执行） |
| 其他长期原则（研究问题与方案分离、不锁定 DITR/开题网络、参数量/实验数不等于价值、短训不能否定方向、图像/点云/跨模态/融合可独立研究等） | 12-02 起逐步明确 | `main@5e0092f:AGENTS.md` §1、§3；`codex20261213@d0b0c09:AGENTS.md` |

## 15. 新 AI 阅读顺序（建议 60–90 分钟）

1. `AGENTS.md` → `README.md` → [STATUS.md](STATUS.md) → 本文。先知道当前能做什么、不能做什么、最新证据时间。
2. [DEPTH_STANDARD.md](DEPTH_STANDARD.md)：方案深度与训练分析标准（写方案前必读）。
3. [EXPERIMENTS.md](EXPERIMENTS.md)、[REPRODUCTION.md](REPRODUCTION.md)、`docs/RESEARCH_PLAN.md`（先读 §23 12-13 复盘、§24 12-14 短训能告诉什么与作者曲线，再看历史章节）。
4. `docs/FOUR_BRANCH_RESEARCH.md`（四支各 10 问 + 2 设计，12-14 修订）与 `docs/EXPERIMENT_PROPOSALS.md`（唯一现行阅读入口，含 12-15 修订；全部仍待审）。
5. `docs/literature/README.md` → `RULES.md` → `SCHEMA.md` → `EXECUTIVE_SUMMARY.md` → `RESEARCH_SYNTHESIS.md` → 相关主题卡/批次（B01–B03）；再读 `docs/audits/THESIS_IMPROVEMENT_ROADMAP_20261216.md`、`docs/literature/RESEARCH_OPPORTUNITIES.md`、`docs/audits/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`（注意 §12 矛盾项与 12-14 后规则）。
6. `records/analyses/` 的关键 CSV 与 `records/experiments/` 批次 README；需要原始证据时查 `records/server_uploads/` 的 `run_id/观察时间/jobs/`。
7. 代码：`main` 的 `pointcloud_lab/` 与 `configs/`；`full_training/`（`codex20261213@d0b0c09`，与 `deepseek/full-training@e0406ca` 对照）的 `experiments/`、`reproduction/` 与各 README；改动前先读对应 README 与 `EXPERIMENT_EXECUTION_GUIDE.md`。
8. 追溯/归档：`docs/archive/`（清理报告、分支归档索引、PR 历史、资产迁移索引、r03/redesign 源码索引、旧 HANDOFF/MASTER/MATRIX）、`docs/audits/`（现行审计与复核）、`docs/research/`（历史研究设计：`redesign_202612/`、`autonomous_baseline_202612/`、`literature_202611/`、`sensor_heterogeneity_202611/` 及 r03 历史研究记录）、`docs/archive/audits/20261216/`（本轮各专项报告与明细 CSV）。
9. **若你是独立复检 AI**：先读 `AGENTS.md` §2.1、`docs/archive/REVIEW_GUIDE.md`，按其中入口核对候选 `cleanup-review-20261216` / Draft PR #4；不直接改候选/main，以 PR 评论/review 或自建审查分支提交复检结论（阻断/建议/已核实/无法核实 + 证据）。若你是执行 AI：先读 `REVIEW_GUIDE.md` §5–§6，按复检意见逐项回应/修复并留档，再交用户决定是否进入正式清理。
