# 两台电脑的当前交接记录

## December 训练恢复与原队列取证

- 12 月 9 日 19:48（北京时间）用户回执为 2 完成、1 正在评测、15 失败、166 阻塞、3 复用。用户停了旧外层控制器，December 自动交还保留。最后 M0、释放与 T1 状态待服务器实证。
- 新版门禁用实际 Batch 6 训练循环和独立进程断点恢复。源码审计只接受特定数字缓存标记，继续核对固定提交、跟踪文件和导入来源。F0 恢复 Addict 复制后的跳连视觉 Tensor。真实 H800 spconv 与 AMP 首步待独立验收。
- 原授权的失败或阻塞 ID 可从已释放队列生成独立草案。14 个历史父节点先核对实际协议与权重，匹配评测与必要重训逐项处理。 [取证、首步及补充计划命令](CONTINUOUS_CAMPAIGN_RUNBOOK.md#12-月-9-日失败队列的取证和恢复)
- 独立研发版本新增 P1 局部语义槽位和 I1 最细级子块连续解码，两组白名单分别为 4 训 4 评和 5 训 10 评。原 December 和 T1 的准入规模沿用原计划。 [实现、直接对照及逐项追踪](research/redesign_202612/IMPLEMENTATION.md#原始设计逐项追踪)

## December 服务器准入修复

- 用户报告原 DITR 树因 HF 缓存文件被严格审计拒绝。切换到 `/home/jovyan/zzx/DITR_diagnostics_f66d1da` 后通过。原数据、配置、权重及缓存路径继续复用。六份第三方源码已由用户准备，AnchorUp 权重已验，DINOv2-g register 权重仍在下载。
- 真实 221 节点配置复现了旧授权的 Batch 2 全局失败，涉及 7 个历史训练节点及 7 个下游评测节点。新草案仅纳入当前资源和 Batch 6／seed 20261101 合格且依赖闭合的任务，保留排除原因和原协议。已授权队列沿用原摘要与代码。
- 新增固定资源登记、可选代理续传、宿主依赖检查、按两份已审 grant 串接，以及同一 OneCycle 下的 T1 三臂适应曲线。T1 共 3 训 36 评。 [服务器命令](CONTINUOUS_CAMPAIGN_RUNBOOK.md#12-月重设计与已有候选的连续队列) · [资源与算子准备](RESOURCE_PREPARATION_20261206.md#december-服务器资源登记)

## 2026-12-09 重设计研发与连续队列

- 主分支设计和 12 月 9 日原始回执与 Claude 的接续代码从不同分支合入此开发分支。上一轮冻结 Phase 4 的上传观察为 268 完成、78 阻塞、2 失败、347 待执行。官方 PTv3 作者权重和独立 50 轮自训按十组 TTA 为 80.31%、80.62%，继续复用。 [最近回执与分析](../records/analyses/phase4_research_20261209.md)
- 新实现覆盖视觉安慰剂、有效行归一化、退化一致性、逐相机 patch 池化、同帧局部点结构以及梯度隔离的自主残差。所有臂有匹配直接对照，六轮微调与十轮结构训练使用 Batch 6、seed 20261101。 [实现和设计调整](research/redesign_202612/IMPLEMENTATION.md)
- 一次授权的 `december` 白名单含 25 组、221 个静态节点。实际资源缺失和历史复用由启动时检查，条件合格任务继续派发。GPU 首步占用它自己的任务槽。M1 按成对证据决定是否自动补三个平移条件评测。新增 CUDA 尚无服务器回执，冻结 Phase 4 不受此开发分支改动。 [核验、启动、进度、恢复与回执上传](CONTINUOUS_CAMPAIGN_RUNBOOK.md#12-月重设计与已有候选的连续队列)
- 完整本地 CPU 回归为 402 项，385 通过、17 跳过。末次门禁、故障分类和连续执行复验合计 20 项通过。相机 patch 计票入口已与固定版本 `f66d1da` 的上游相机分配函数核对。真实 Linux 锁和 H800 首次更新留在服务器资格回执。

## 2026-12-06 AB 接续与新增网络

- 下一批采用 AB，执行 checkout 固定在 `e319c72`。静态白名单 33 训、55 评、8 个训练父臂必须复用。60 个节点登记同协议直接对照依赖。经摘要核验的 Phase 4 自然停点可读取完成产物，未核过的父权重及直接对照各自阻塞。实际资源、可复用数和 H800 资格以新独立回执为准。 [AB 运行手册](CONTINUOUS_CAMPAIGN_RUNBOOK.md#优先池自然停点的独立接续)
- 新增区域融合 5 训、15 评，独立于 AB。点级语义、局部 token 细节、双尺度区域均值、特征亲和、视觉辅助监督逐项配对。VINO 在同构同初始权重下支持项目端到端 Volt 更新，沿用独立作者运行环境。两者均已做 CPU 接口与控制核对。定向检查 48 项，47 通过、1 跳过；相关手册 98 段 Bash 语法检查通过。等待真实 H800 首步。 [实验配对](EXPERIMENT_MATRIX.md#区域对应与项目-vino-微调) · [VINO 资格](PROPOSAL_RUNBOOK.md#增量资源与真实首步)
- 最新 GitHub 原始回执仍为 main `ab9f30e` 的北京时间 15:35 上传。原窗口 56 完成、2 失败，Phase 5 无启动回执。74 个风险节点最后上传均 pending，`c17e194` 完整回执及源码未到。PTv3 50 轮同权恒等补评已备入口，OPR 增加实际分片覆盖与逆索引检查。当前 105 项活动任务未操作。 [风险与权重](PROPOSAL_RUNBOOK.md#74-项冻结视觉风险的独立验证) · [恒等复评](PTV3_OFFICIAL_PARITY_AUDIT.md#已完成-50-轮权重的恒等复评)

## 2026-12-06 四个核心方向与独立自然停点

- 从 Draft PR #3 的 `0d878fa` 接续。核验 main `ab9f30e`、PR #1 `bb47f39`、PR #2 `a08b953`、Antigravity `26c4891`（已入 main）和 Claude 原样恢复 `1dd9cb9` / 原补丁 `2b2fb4b`。最近正式服务器上传仍是 15:35，16:32 是用户运行观察，未见优先池终态或新的 `c17e194` 证据。
- 四个同级 CORE 方向按实际机制映射到 695 冻结节点及 58 窗口节点，另附 Phase 5 和 r03/r04 并标记未展开。当前 105 项 29 训/76 评，跨模态对应的 34 项评测只对应 2 项训练，下一轮增加单机制对照而减少扰动组合。A/B 合并 33 训/55 评，8 个历史训练必复用，资产未就绪分支独立阻塞。 [投入矩阵](EXPERIMENT_MATRIX.md#四个核心方向的科研投入) · [准入候选池](NEXT_PHASE_EXECUTION_PLAN.md#四个核心方向与-abc-执行池)
- `review_handoff` 可在新的固定检出由用户提前启动等待。验证原 `priority_pool` `paused_for_review`、105 项和 3 依赖、原始释放及完整队列身份；在原 run 及 GPU 0/1 共用锁上核验。授权摘要、选中训练/评测、代表首步、独立增量状态、断点和交还写入独立 run。部署前仍需服务器自然停点及授权回执。 [预检、授权、wait/resume/release 命令](CONTINUOUS_CAMPAIGN_RUNBOOK.md#优先池自然停点的独立接续)
- 新增统一有限目录资源发现、SK/STF 布局审计和完整 STF 验证内容读取。Windows 本地 STF 1,326/250/500 布局通过，250 帧均可读，936,178 个几何可见点。nuScenes OPR 已以冻结 `GridSample` 合成输入核对两种映射、逐场景聚合，真实数据统计仍待服务器。VINO/Volt 各用独立环境继续，MixPT/PhasorPT/DOS 跟踪作者资产。 [资源与数据](RESOURCE_PREPARATION_20261206.md) · [CPU OPR](PTV3_OFFICIAL_PARITY_AUDIT.md#opr-真实数据-cpu-入口)
- 已走通本地真实配置的 AB whitelisting：缺任何外部资源时 54 个节点仍可进入下一步审计，34 个带原因留待。Windows 全套测试 387 项（367 通过、20 跳过），Linux 原生 flock 竞争/释放和 112 段 Bash 语法检查通过。生产 Linux/H800 资格以实际授权窗口的服务器回执为准。
- Windows 主仓及其他八棵工作树均完成只读登记核查，本次只改 PR #3 工作树。当前旧服务器运行、数据和软件环境由原工作流继续。 [目录治理](SERVER_WORKSPACE_RUNBOOK.md#windows-工作区治理)

## 2026-12-06 实际恢复、目录治理与后续准备

- 北京时间 16:24，用户报告 Phase 4 已用 `5f27cc9a61fa18f704c4795b60927e8087c033b4` 在 `/home/jovyan/zzx/pointcloud/workspace/recovery/20261206` 恢复，原批次路径是 `/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01`。实际选择 `priority_pool` 29 训、76 评，105 项后停止，未选首个 18 项后暂停，也未选自动 Phase 5。16:32，GPU 0 L2 Control 到第 380/9,376 步，GPU 1 `b1_input_518` 到第 240/9,376 步，518 已实际更新且 DINO frozen/eval。 [用户回传运行观察](../records/experiments/phase4_full_20261130_r01/receipts/recovery_20261206.reported.json)
- 最近的服务器直接上传仍是 main `ab9f30e` 的 15:35 窗口和冻结回执。窗口 56 完成、2 失败；官方 PTv3 作者与自训同完整十 TTA 为 80.31%/80.62%。74 项冻结视觉风险等 `c17e194` 血缘、有效训练和场景证据。Phase 5 无连续启动证据。 [正式窗口](../records/experiments/continuous_r01_window/README.md) · [最新矩阵](EXPERIMENT_MATRIX.md)
- 后续审计从新的独立检出执行。项目命名入口 `python -B -m pointcloud_lab.resource_audit`，历史模块及直接文件兼容，支持在内存试登路径及 SK/STF 单帧。原失败 cwd/sys.path 未保存；本地覆盖了同名 scripts 包和检出外文件入口。目录只读审计、迁移兼容及回退见下方，历史目录在本次 105 项自然结束后再议。 [只读检查](SERVER_WORKSPACE_RUNBOOK.md)
- 已读 Antigravity 分支两份调研；确认作者 Volt 已公开源码和监督权重，VINO 独立环境，两份户外 SSL 权重各自固定。MixPT/PhasorPT 作者可用资产待查；LFR、AnchorUp、UnsupSeg Bias、CableMoE 先映射已有 B1–B4/B7/B9/B15/B18、A/B/C、r03/r04。 [资源与数据](RESOURCE_PREPARATION_20261206.md) · [研究映射](research/20261206_antigravity_mapping.md) · [候选组与预算](NEXT_PHASE_EXECUTION_PLAN.md#四个核心方向与-abc-执行池)
- 本地全量 375 项，355 通过、20 跳过；六份运行手册共 105 段 Bash 过语法检查，另验证 S/14 脚本。SK/STF 各一帧完成 CPU 点、标签、图像和标定解码。Linux 运行锁、H800 首步与 nuScenes 真实 OPR 数值待服务器证据。
- 当前任务无需热更新。下一步先收严格的 105 项终态与 CPU 路径审计，用已匹配的权重、场景和评测补闭环；独立新批次按实际自然边界、项目锁和用户授权接续。 [原点诊断](PTV3_OFFICIAL_PARITY_AUDIT.md#原始点恢复与-opr-待确认诊断) · [增量接续](CONTINUOUS_CAMPAIGN_RUNBOOK.md#优先池自然停点的独立接续)

## 2026-12-06 窗口终态与恢复入口（部署前记录）

- 原始回执 main `ab9f30e` 已合入 Draft PR #3，确保后续分支携带 main 上的全部有效回执。PR #1 头 `bb47f39`、PR #2 头 `a08b953` 分别保留，原窗口记录以 `a08b953` 执行。工程恢复提交 `74e922c`。本轮仅本地与 GitHub，服务器启动在用户确认后执行。
- 稳定终态为窗口 56 完成、2 失败，PTv3 作者/自训官方十 TTA 80.31/80.62，A/B/C 及真实视觉线性对照已经归档。可靠传播独立训练六路比 Off 高 0.5116 pp，同权重开关净正确点 −15,294。 [按科研问题整理的 58 项报告](../records/experiments/continuous_r01_window/README.md)
- 冻结 Phase 4 163 完成、526 待、2 失败、4 阻塞。74 个风险 ID 按包内登记保护，`c17e194` 完整部署证据及 B23 Attention 有效覆盖仍待。回归更正 D0 编号 0/1/2/3 到 `dec3/dec2/dec1/dec0`，保留 24 帧干预含义和原点 inverse 口径。 [冻结观察与优先级](NEXT_PHASE_EXECUTION_PLAN.md#2026-12-06-恢复后的执行顺序)
- 经真仓 Git 快照复现旧导入错误。新包快照不带 `scripts/` 或 `records/` 也通过保护检查，原 `5154324` 包可构造七个首批就绪命令。Windows CPU 全量 371 项，351 通过、20 跳过。生产 Linux 锁、实际 GPU 与服务器维护状态由获批后的只读入口复核。 [tmux 启动、断点与上传](CONTINUOUS_CAMPAIGN_RUNBOOK.md#2026-12-06-从窗口终态恢复并按科研顺序派发)
- 首选 `first_review`，两卡先 L2 Control 与整图 518，随后穿插 B7、匹配 B9、ImgDepth 同权重平移和 P-Prior 核心评测，累计 6 训、12 评后自然停在 `paused_for_review`。完整优先池 29 训、76 评。r03/r04、VINO、其他外部骨干按已登记资源和 H800 资格进入后续，不新增 Claude/Antigravity 候选网络或锁定论文主线。 [配对与时长](NEXT_PHASE_EXECUTION_PLAN.md#2026-12-06-恢复后的执行顺序)

## 2026-12-05 论文复现与第一轮 Batch 规则（历史补充）

- 仅关键基线或效果突出且有明确科研比较价值的论文考虑完整复现，新增对象先与用户讨论并获同意；调研和协议核查不等于获准训练。已批准 PTv3 原计划继续，其他候选不自动扩展复现任务。
- 自训权重最终必须用作者正式评测协议（含原论文 TTA）评价；训练期验证遵循作者选模流程。为项目内比较或分析 TTA 效果，必要时同权重同验证集补充普通协议，已有匹配成绩复用，不默认双评或重训。PTv3 自训十 TTA 最新仍待回执，78.17% 普通验证非最终论文协议成绩。
- 第一轮已确认项目内部实验统一 Batch6，首轮规划跑完后才讨论增大 batch 与专项；已批准论文原协议复现除外。首轮结束不自动变更，新增批量须获用户认可并设置匹配对照。保持原活动队列、断点、配置和 PR 不变。

## 2026-12-05 论文复现长期规则

选定论文需分别记录公开成绩、作者权重官方复评、按作者代码及原初始化/完整训练/官方评测独立复现。硬件允许在 GPU0/1 调整卡数和 batch，优先保留有效全局 batch；其余科研协议尽量原样，必要偏差逐项登记。不把 Batch6、两轮、默认seed 套入官方复现。PTv3 单卡 Batch12 50轮已完成训练，作者权重80.31%，自训十TTA待回执。详见 [AGENTS](../AGENTS.md#3-固定实验原则不得擅自改变)、[复现记录模板](RECORD_TEMPLATE.md)、[PTv3协议](PTV3_OFFICIAL_PARITY_AUDIT.md)。原活动队列和开发PR不变；下次接手续同步此规范。

## 2026-12-05 15:06:49+08 已归档结果与科研入口

- 证据main ac6b49e、8c1da8e；PR3开发头0d7f779依赖PR2 a08b953（未合并）。服务器活动快照保持PR2。15:01:13+08窗口27完成、2运行、2失败、27待；15:01:05+08 Phase4 163/695完成，526待、2失败、4阻塞；Phase5无启动回执。
- 官方作者80.31%十TTA；自训50轮完成，普通验证78.17%（用户日志），scratch完整评测当时运行。纯点/B33绝对/相对/B34两轮62.99/63.25/62.89/63.04%；A六路79.43、三路64.53、随机一路42.89、前视39.38，none当时运行。旧CSR两臂首步失败。
- [主题实验总表](EXPERIMENT_MASTER.md)、[连续窗口科研报告](../records/experiments/continuous_r01_window/README.md)、[批次目录](../records/experiments/README.md)为科研阅读入口。每次新结果更新主题行和批次分析，不只追加日期。
- 下一步收集scratch、A none及后续结果；四纯点原summary超过2MB，补充已获总体逐类，固定分层需从原summary嵌套结构提取，不重复评测。c17e194与74风险准入仍待。保持单seed、Batch6、GPU0/1；PR3真机验证按已授权自然边界。

## 2026-12-05 真实执行资格与增量接续

- 远端 `main` 仍为 `97caeb2`，PR #2 为 `a08b953`。两条 PR 讨论及远端分支没有更新的原始服务器回执。Phase 4 最后稳定观察为北京时间 **12 月 4 日 14:52:06**，695 项中 163 完成、526 待执行、2 失败、4 阻塞，观察时 running 为 0。官方 PTv3、连续窗口和 Phase 5 的当前阶段未获 GitHub 原件，暂不能确认正在运行、已释放或已完成。 [执行账](EXPERIMENT_MATRIX.md#2026-12-05-执行资格与跨批次复用)
- Draft PR #3 从 `b9925c0` 续做。`263b618` 加入 r03/r04 三种相机可用状态的真实首步入口、固定资源身份的独立 VINO 首步入口及明确的维护接续检查。计划合并为 21 训、98 评，比两套分别展开少 3 训、17 评。VINO 项目仍为 6 训、12 个评测定义。已有 L2 父臂先核运行源码、权重与实际协议，合并计划会阻止未经复用审查的重复训练。 [执行命令与固定资源](PROPOSAL_RUNBOOK.md#增量资源与真实首步)
- 本地 Windows CPU 全库 367 项，347 通过、20 跳过。补齐各相机条件的 loss 回执后，增量执行、连续窗口、VINO 和 r03 四组专项共 21 项复测通过。21 个 DITR 方法的协议、r02 五个视觉恢复臂、两个 runbook 的 Bash 语法及冻结风险的 74 个 ID 均已离线核对。实际 H800、Linux 生产锁、真实资产加载及正式训评等待服务器回执。
- 最早可用机会是在获批且已确认自然收尾的 Phase 4 维护边界。独立计划优先安排已就绪的 H800 资格诊断或单个完整配对，释放后原连续计划恢复同一 Phase 4，再进入保存的 Phase 5。 [边界选择及命令](CONTINUOUS_CAMPAIGN_RUNBOOK.md#优先池自然停点的独立接续)
- 74 个冻结风险节点仍只确认在最后原始快照中待执行。GitHub 对 `c17e194` 返回 422，尚缺完整部署源码、差异和真实数值回执。收到证据后逐项决定直接复用、同权补评或受影响臂补训。匹配的全量旧成绩保留，场景边车缺失时按同权重补齐。当前类型和数值证据不足以授予新方法真实执行资格或确定论文主线。 [风险取证](PROPOSAL_RUNBOOK.md#74-项冻结视觉风险的独立验证)

## 2026-12-05 r04 科研方法增量

- [Draft PR #3](https://github.com/66322/pointcloud/pull/3) 继续沿用 PR #2 的基点和原分支。四个实现提交依次为 `0fcdbd3` 匹配 Token 模板和标定协方差、`d318ee5` 等预算几何细节和可靠性分解、`1b6290c` 距离密度邻域/三个观测状态/逐点注入路由、`f9c944e` VINO 原生 Volt 与在线 RGB。B32 逐点语义层、B23 多视角几何加权、B7/B33 点几何、LitePT-S 已有点云和融合入口直接复用。
- [r04 方案与对照](research/20261205_methods_r04.md) 对 R03 保持原臂并新增同横纵归一、同裁剪的 Token 尺度对照。用相同模板比较 `p_offset_metric`，再比较固定与按点协方差。其他新增组覆盖按需像素级细节、外观质量和几何对应可靠性、原始量程与局部密度、条件缺失码及跨层计数，以及全层/固定最细层/按支持自适应单层注入。
- [r04 执行矩阵](EXPERIMENT_MATRIX.md#2026-12-05-r04-实际新增) 七组预览为 19 训、87 评，其中 15 个新臂和 4 个既有父臂。项目统一用 seed 20261101、Batch 6、两轮。VINO/Volt 原生入口独立登记，三种初始化分别配同骨干纯点和实时 RGB，共 6 个训练与 12 个去重评测定义。作者线性和微调分别按其官方预算保存。全部为未派发定义。
- Windows CPU 全库 363 项，343 通过、20 跳过。12 项新增测试全部通过，15 个新增 DITR 臂经真实入口预览。VINO 作者固定实现的体素、法向投影、采集与合批在合成扫描上通过，两个 fragments 共六行，七通道与原点投影一致。公开 VINO 和 DINO 权重严格加载、真实 H800 更新及显存吞吐仍待验。
- [安全接续、命令、风险恢复计划](PROPOSAL_RUNBOOK.md#2026-12-05-r04-接续与资源) 记录新检出、核对和单独派发。最近稳定上传为北京时间 12 月 4 日 14:52:06，28 训/46 评共 74 个冻结风险节点全部 pending。GitHub 与本地尚无可核对的 `c17e194` 完整对象，等待实际回执验证有效池化血缘。新电脑先拉现有 PR #3 分支和轻量回执。服务器在 PR #2 独立快照运行期间仅离线预览，待已授权空窗再按已有项目锁接续。

## 2026-12-05 Claude 续做接班

- [Draft PR #3](https://github.com/66322/pointcloud/pull/3) 以 Draft PR #2 `a08b953` 为第一父基点，集成 main `97caeb2` 的历史记录。原样恢复提交 `1dd9cb9` 已推送至 `recovery/claude-applied-20261204`，补丁归档仍在 `recovery/claude-local-20261204@2b2fb4b`。
- 新方法为 `p_asym_independent`、`p_offset_metric`、`p_offset_metric_local`。独立门控和固定度量臂进入默认本地预览，局部尺度需要显式选组。三者均待真实 CUDA、AMP 和正式评价。新增场景边车、对照 CLI 及 receipt index，检查原始点、标签、帧、场景和评测协议。 [方案与去重](research/claude_continuation_20261204.md) · [影响复核](../records/analyses/claude_review_20261205.md)
- Windows CPU 全库回归 351 项，331 通过、20 跳过。最后的点逆映射与单组冒烟入口调整后，Proposal 20 项和 Phase 4 执行 22 项复测通过。八个原方法从补丁基点严格加载后，在同一有限输入上逐位相同。SemanticSTF 一张真帧共 111,392 点、8,070 个原尺寸有效投影，验证非等比缩放后焦距，两个度量臂以替代特征完成 CPU 前向。SemanticKITTI 08 真帧 123,389 点经单相机非等比缩放后保留 19,961 个投影，当前证据为数据合同。
- GitHub 可靠快照仍为北京时间 12 月 4 日 14:52:06。官方 PTv3 与连续队列的 16:42 状态来自用户当时观察。下一步先从 GitHub 更新实际回执，核对已完成纯点、L2 父权重与 `c17e194` 的完整血缘，再在适当阶段安排代表 H800 验证。当前研发沿用 seed 20261101 和 Batch 6，作者复现另登记。 [续做命令与资源](PROPOSAL_RUNBOOK.md#r03-独立续做)

## 2026-12-04 双卡连续实验与 L2 分析

- 最近稳定上传为北京时间 14:52:06，Phase 4 共 695 项，163 完成、526 待执行（162 项满足依赖）、2 失败、4 阻塞。严格最近 24 小时新增 4 训、34 评。回执尚无实时维护授权字段，启动时核验 `r03-research-01` 的实际标记和冻结队列指纹。 [24 小时 L2 科研分析及逐类回执](../records/analyses/phase4_l2_24h_20261204.md)
- 连续入口复用原 campaign。维护窗口先连跑官方 PTv3 和可就绪独立研究，然后按显式授权释放并恢复原 Phase 4，最后展开 Phase 5 并查重。用户报告 Valid Pool、Valid Both 当前臂 CUDA 通过，予以去重。冻结 74 个待定视觉风险 ID 保留，未获资格时只登记阻塞。 [启动、进度、上传命令](CONTINUOUS_CAMPAIGN_RUNBOOK.md)
- 用户报告官方 Pointcept 兼容提交 `f3dc35d` 的 CPU 预检、46,159,312 参数严格载入，以及 28,130/6,019 帧与十组 TTA 数据契约已通过。真实 8 批 Batch 12、正式训练、双卡连续派发和维护释放待服务器执行回执。

## 2026-12-04 官方 PTv3 复现简化

- `PTV3-OFFICIAL-NUSCENES` 用 Pointcept v1.5.1 官方代码和同一归档的 nuScenes 配置、发布权重。本地核对了固定权重元数据，用真实官方配置解析器复验从零训练、恢复和匹配评测选项，并用其 legacy reader 和 TTA 变换通过一帧合成输入的标签映射与原点回映。服务器环境兼容、真实 Batch 12 显存和 CUDA 更新待确认。
- GPU 0 先做真实 Batch 12 可行性检查，通过后从零训练 50 轮。GPU 1 评作者权重，训练完成后使用同一程序评自训最佳权重。官方完整 val、16 类映射、十组 TTA，同表列作者公开 80.3%、两个本机 mIoU 和逐类 IoU。原 Phase 4 和项目内纯点 Batch 6 独立保留。 [可执行方案](PTV3_OFFICIAL_PARITY_AUDIT.md#官方复现执行方案)

## 2026-12-04 r03 真实首步诊断失败修复

- 用户报告服务器 `ab0dd777f204965428692b17fa1bc9450e2fa3be` 的 15 项数值诊断失败。有效池化 5 项在构建模型、严格加载权重和构建调度器后，写 `provenance.json` 时报 AdamW 无法序列化。无效视觉 10 项在读取配置前因源码根中的 `.cache/huggingface/.gitignore`、`CACHEDIR.TAG` 被严格审计拒绝。原失败目录及回执保留。
- `train` 和真实冒烟及重载共用独立的优化器、调度器配置副本。Torch 2.5.1 下固定 DITR 会往传入的配置写优化器、参数张量和编译正则。把这些修改留在运行时副本后，真实 JSON 写入仍保留 OneCycleLR 参数和实际步数。B33/B34 及其纯点对照走同一训练入口。
- 本地以部署版本的真实函数复现旧错误。Torch 2.5.1+CPU 和 2.8.0+CPU 均用固定版 DITR 的 nuScenes 配置、真实 AdamW/OneCycleLR、项目 JSON 写入和 checkpoint 恢复验过。参数组学习率逐步一致，恢复后的模型参数逐项相同。CPU 更新使用小型 PyTorch 模型。全量 341 项，330 通过、11 项平台或可选资源跳过。维护配置仍展开诊断 5+10 节点和纯点 4 训 4 评。
- 本地通过固定 DITR 提交干净检出的正式 `audit_upstream()`，也验证未审查路径仍被拒绝。部署把 `ditr_root` 指向用户已准备的干净源码，数据、权重、配置和 HF Cache 继续用原绝对路径。[独立检出、离线审计、代表项门槛与剩余诊断命令](PHASE4_MAINTENANCE_RUNBOOK.md#r03-首步诊断修复后的独立重跑)
- 据用户最新回执，Phase 4 在 `r03-research-01` 安全暂停，163 项完成、2 项失败、4 项阻塞、526 项待执行。获批后使用新 ID 先验证 Control 和 B12 Dynamic Current，两项均取得真实通过回执后再放行余下 13 项。Batch 6、seed 20261101 和原冻结队列继续沿用。服务器真帧、AMP 更新及 CUDA 数值覆盖等回执待补。

## 2026-12-04 r03 执行链路复核

- Draft PR #2 已包含 5 项有效池化和 10 项无效视觉诊断的准入修复。本轮以真实配置从队列 CLI 复验 23 个节点，训练与评测走实际入口直至上游模型加载边界。使用本地替身验证派发和回执，保留已有 CPU 模型更新及严格 checkpoint 回归。主计划仍为 15 训、36 评。
- 修复短训队列派发前未核对完整验证帧数、重复恢复拒绝时覆盖原状态、授权短训第二次中断后未接续和终态维护回执漏归档。维护准入补丁可继续复用满足同执行源码与预算的训练产物。缺 SemanticSTF 根目录时，资源检查直接登记该评测待补。
- Windows CPU 全量 338 项，327 通过、11 跳过。真实配置准入 4 项、执行链路 5 项及新增快照复用回归通过。四份现有计划与上一提交的静态节点、协议和待处理说明一致。r03 手册命令通过 Bash 语法检查。
- [维护手册](PHASE4_MAINTENANCE_RUNBOOK.md#r03-维护准入离线复验)登记 CPU 复验命令。[AGENTS.md](../AGENTS.md#开发与测试验收)补充真实配置、生产节点和入口的长期验收要求。真实 CUDA 算子、训练和评测继续等待获批后的真机回执。

## 2026-12-04 r03 维护准入修复

- 以服务器已部署的 `23c9374977c7437dad81fa9ca1e18d59d910b9bd` 在本地复现。有效池化 5 节点和无效视觉 10 节点展开后带 `/gpu_diag` 子组，旧准入误把它们判为外部实验组。B33/B34 的 8 节点原本已通过。
- 补丁提交至现有 Draft PR #2。真实配置回归验证两组诊断、B33/B34 及四组合计 23 节点均通过。白名单、外部依赖拒绝、两轮 Batch 6、seed 20261101、GPU 锁与维护回执校验继续生效。 [检出后的 CPU 离线复验](PHASE4_MAINTENANCE_RUNBOOK.md#r03-维护准入离线复验)
- Windows CPU 全量 332 项，321 通过、11 跳过。本地 Linux 虚拟机的准入和维护专项 22 项全部通过。另跑的 8 项 pidfd 测试有 7 项通过，真实探针因临时子进程未及时就绪跳过。`git diff --check` 通过。

## 2026-12-03 r03 初始交接

- Draft PR #1 的相机补丁仍为 `bb47f391d0d59e12a7edb88500de66646e0b5a58`。r03 更新 [Draft PR #2](https://github.com/66322/pointcloud/pull/2) 的 `codex/research-model-dev-r02`。PR #2 仍以 PR #1 分支为目标。r02 起点 `354a0ac3887477e2327f11d2f0886e6a6c07f581` 是历史实现提交。
- 纯点、作者视觉恢复、PMM 与传播的真实冒烟入口读取各臂实际训练协议。保留基线共享与外部权重血缘。纯点、自主传播和 C0 PMM 配对的 max LR 为 `0.002`，继承完整 DITR 的两组图像恢复配对为 `0.0002`。所有可比较训练仍使用 Batch 6、seed 20261101、两轮。
- PointOps 仅用于显式真机诊断，正式训练继续使用 cKDTree。专项训练与评测保存轻量计数和原点混淆矩阵。冻结 Phase 4 原记录、服务器和其他评测效率专项均未操作。 [本轮执行命令、资格与资源](CODE_IMPLEMENTATION_ROADMAP.md#r03-研究网络验收与执行) · [配对和复用边界](EXPERIMENT_MATRIX.md#2026-12-03-r03-当前执行口径)
- Windows Torch 2.5.1+CPU 全量 328 项，317 通过、11 按平台或资源跳过。独立 Linux 6.12 本地虚拟机维护专项 7 项全部通过，包括双卡互斥、失效回执、断点接管、重复启动、控制器被杀后孤儿进程持锁至退出。GPU 探针在测试中用占位实现。文档三段命令通过 Bash 语法检查。
- 获批后按维护 ID 排空，再执行单卡冒烟或独立短训。保留 `maintenance_execution.json`。Phase 4 恢复由用户重新批准。AnchorUp NATTEN、FreqFusion CARAFE、匹配 C0、真实数据、AMP 和 PointOps 同输入邻域／梯度仍需 H800 回执。

## 2026-12-03 r02 实际研究网络

- PR #1 相机修正已推到 `bb47f39`，保持 Draft。r02 由此分叉，评审目标为 PR #1 的分支，独立审查时只查看 r02 增量。新计划固定 Batch 6、seed 20261101 和两轮，冻结队列、历史结果及评测效率专项均通过差异保护检查。
- 纯点新增 B34 边界对比和 B33 绝对／相对补偿。图像接入作者 AnchorUp，并在作者 FreqFusion 上添加投影光轴深度门。融合实现 C0-PMM 等容量零损失对照及有限视野关／固定／可靠传播。离线展开 15 训 36 评，主计划外另有原生 KITTI 三种训练和评测入口。 [计划、准确命令和源码](CODE_IMPLEMENTATION_ROADMAP.md#r02-实际网络与执行入口)
- Windows Torch 2.5.1+CPU 全量 312 项，305 通过、7 跳过。r02 新增 16 项全通过，覆盖额外损失、优化步与恢复、作者接口、点序与梯度隔离、真实命令生成。PR #1 相机复核 12 项通过。
- AnchorUp 的官方权重和源码已核验。真实 NATTEN、MMCV CARAFE、PMM 的匹配完成 C0、原生多库资料及全部真实 CUDA 回执仍待验。优先确认纯点的坐标顺序、AMP、CPU 邻域往返，再审查传播的单／六路真帧。 [资源与 CPU 实测](CODE_IMPLEMENTATION_ROADMAP.md#实测代价及资源口径)

## 2026-12-03 r01 相机适配与代码验收

- 开发基准为 `3efd466a7484d3016c9fdb203aed752daebd48bb`，独立分支 `codex/next-stage-code-dev-r01`。新可比较训练固定 Batch 6、共同 seed 20261101。训练 Batch Size 专项暂停。评测 frame/fragment 合批独立记账。正式服务器更新、训练和评测须独立审核批准。 [实施标准](EXPERIMENT_IMPLEMENTATION_STANDARD.md)
- 已接原生相机布局和自主模型训练／评测共用投影张量合同。nuScenes 为六路，SemanticKITTI 为 `image_2`，SemanticSTF 为已标定的左相机 `CAM_FRONT`。投影校验保持点序，无有效视觉时自动走纯点路径。STF 本地一张真帧在 CPU 核对了 111,392 原点与 8,070 有效投影。KITTI/STF 的整条真实模型训评仍待 GPU 验证。 [相机和样本证据](CODE_COVERAGE_AUDIT.md#r01-代码与记录增量)
- Windows Python 3.11、Torch 2.5.1+CPU 全量回归 292 项，285 通过、7 跳过。相机专项 8 项全过，含固定 DITR 源码的提取和赋值合同。跳过项涉及 Linux 锁及 pidfd、Windows 符号链接权限、额外固定源码目录和可选作者模型资源。
- 纯 PTv3 的 2/50 轮单臂各离线展开一训一评，专用 CPU 回归 7 项通过。LitePT-S 官方源码及配置指纹通过，H800 Torch/CUDA ABI 回执待补。先按 r01 路线核对相机真帧及纯点资格，再选图像两项、点云两项或融合三项中证据最匹配的单机制。 [PTv3/LitePT-S 复核](PTV3_OFFICIAL_PARITY_AUDIT.md#r01-训练入口与依赖验收) · [候选路线](CODE_IMPLEMENTATION_ROADMAP.md)
- 本轮仅做本地开发、CPU 检查和 GitHub 分支评审准备。Phase 4 冻结源码、队列、历史实验配置和原始回执的文件内容与开发基准一致。

## 2026-12-04 最新阶段交接（11:06:32+08:00 回执，非实时）

- 最新原始回执上传 `cf99c92`，161完成、2失败4阻塞、2运行526待执行。新增6训35评，已整理[结果、直接对照、分层、训练代价与后续优先级](../records/analyses/phase4_l2_review_20261204.md)。L2 Control、P-Prior、P-Reject未完成，禁止提前因果归因。
- 用户日志维护 `r03-research-01` draining，当前两项 p_distill_none / p_imgdepth_clean 仍在运行；以新查询确认状态，不重复申请维护。独立检出 `/home/jovyan/zzx/pointcloud_r03_admission_ab0dd777`，Draft PR #2 ab0dd777 基于PR #1 bb47f39。CPU真实配置准入4项、pidfd、冻结诊断源码读取已过，尚无本轮CUDA结果。待paused及GPU0/1空闲后，按草稿分支维护手册合并派发 STAGE1-DIAG-05 与 STAGE1-DIAG-05-VISUAL（15节点），分析后安排四种纯点冒烟和共享基线4训4评。Phase4恢复需要明确授权。
- 训练Batch Size专项暂停。新的可比较训练固定Batch6、seed20261101；不擅自更改冻结队列、不扩大科研候选、不重复训练已严格匹配的产物。main只更新结果和计划，未合并草稿PR。下一步取实际诊断及纯点回执。

## 2026-12-03 执行入口与资源准备

- 修复两份手册的纯 PTv3/LitePT-S 真实冒烟协议。独立 50 轮使用 `scripts.prepare_ptv3`；原配对语义保留。真实纯点冒烟记录非零点梯度、点主干和头的有效更新、严格重载和恢复后再更新。CPU 跨断点比较下一步随机采样、损失、参数与优化器/调度。 [命令](NEXT_PHASE_EXECUTION_PLAN.md)
- `STAGE1-DIAG-05` 五臂和 `STAGE1-DIAG-05-VISUAL` 十臂独立复核。74 个冻结风险 ID 在 GitHub 最后归档快照仍均 pending，直接依赖映射在线下复放一致，正式运行需要真回执。没有改冻结代码和活动队列。 [补跑边界](NEXT_PHASE_EXECUTION_PLAN.md#独立数值诊断及后续补跑)
- LitePT-S 已核作者 MIT 源码、配置和可选官方分割权重元数据。从零训练用固定源码和 CUDA 扩展。权重未下载，Torch 2.5.1/cu124 的实际 FlashAttention、spconv、torch-scatter、PointROPE 与 H800 尚待验证。 [资源准备](PROPOSAL_RUNBOOK.md#litept-算子检查与真实单帧冒烟)
- C0 父任务、划分、seed、预算、实际更新和最终 SHA 已绑定。先生产并保留本版纯 PTv3 两轮父回执，再放行冻结/联合两臂。B28 已接原生语义头特征回放的真实模型入口，骨干跳算待后续。独立 RGB 已接像素先验与冻结 DINOv2-S/14 配对，缺真实原生 16 类像素标签。 [代码状态](CODE_IMPLEMENTATION_ROADMAP.md)
- 最终 Windows CPU 全量 284 项，276 通过、8 项按平台/可选资源跳过。12 项新增测试覆盖实际手册 CLI、短训恢复、C0 篡改拒绝、B28 因果隔离、2D 严格重载和同一 epoch 断点续训、LitePT 权重可选。原两项断言固定临时目录的 Windows 长路径后复测通过。离线预览两套诊断共 15 个 GPU 节点，B28 为 1 个排序和 2 个 GPU 节点。
- 两轮资格通过后按依赖放行其他独立任务，50 轮前优先确认训练 Batch Size 专项结果。本轮未访问服务器、未查询 GPU、未触碰评测效率专用代码。正式训练、真实 CUDA 和科研结果均待验证。

## 2026-12-03 官方 PTv3 基线核验与 P0–P2 计划

- `b9_fresh_lidar` 可作为随机初始化、从训练到推理不读 RGB 像素的项目独立纯点 PTv3。官方网络规格相同，固定 DITR 的 Block 稀疏特征赋回与官方历史 tag 有差别。官方 80.3% 归档为 4 卡全局 Batch 12、50 轮、十组 TTA、best checkpoint，项目每个任务单卡 Batch 6、实际更新预算不同，固定配置只继承一次恒等增强并评末轮。正式报告将公开结果列为外部参照。 [逐项核验](PTV3_OFFICIAL_PARITY_AUDIT.md) · [差异 CSV](../records/analyses/ptv3_official_parity.csv)
- P0 先核准真实首步和纯点资产，P1 两轮复用 `STAGE2-PT-01`，独立五十轮可复制成单臂计划。原 `STAGE2-PT-01-FULL` 保留完整配对要求。实际十组 TTA 单独覆盖、核对生效值及原点协议后登记。LitePT-S 等固定源码和 ABI。P2 先做 A0/A1 与融合配对，再按结果选 ARCH-CORE/MVP，二者共同节点复用。 [审批与双卡执行顺序](NEXT_PHASE_EXECUTION_PLAN.md)
- 本地定位回归 36 项，35 通过、1 跳过，纯点替身更新、视觉隔离与严格重载单独通过。两轮计划和隔离五十轮计划均展开 1 训 1 评。真实 CUDA、资产、断点续跑和正式纯点精度待回执。本轮未访问服务器或派发 GPU。

## 2026-12-03 全体系实现覆盖审计

以 `efdfb9a` 审计 2,932 行实验/索引，其中 Phase 4 全组静态 858、Phase 5 全组 1,383、冻结实登记 695。71 个冻结任务有正式训练或评分回执。B28 空间特征缓存仍为原型，C0 转移需补血缘核查。两套静态计划入口、已声明依赖及明确评测对照已核。CPU 264 通过、8 跳过。本轮没有修改实验实现、没有访问服务器。 [审计报告](CODE_COVERAGE_AUDIT.md) · [逐项 CSV](../records/analyses/experiment_code_coverage.csv) · [路线图](CODE_IMPLEMENTATION_ROADMAP.md)

## 2026-12-03 双 GPU 评测效率专项

- 增加独立 `pointcloud_lab.eval_study`。复用现有无附加评测的授权维护排空。只等当前训练和评测自然结束，冻结 695 个任务及原代码照常保留。专项以原派发锁、旧项目锁和两张物理 GPU 锁准入，监督子进程继承锁，任一卡完成后继续领取可运行任务。手动授权释放和恢复原队列。 [完整操作手册](EVAL_STUDY_RUNBOOK.md)
- 代表条件登记 Control、Gate、Local Attention 和 P-Asym clean/only_front/none。200 帧筛选、独立机制、通过后组合、换卡配对和 6019 帧验收。DINO、图像 H2D 和相机裁剪均记录生效范围。固定 DITR 的评测态随机序列化会拦截破坏协议的 Fragment/多帧 Batch。历史预测只比较，必须有同期权重、点序和 TTA 证据。
- 最新 GitHub 冻结回执为北京时间 12 月 3 日 10:23:06，120 完成、2 运行、567 等待、2 失败、4 阻塞。已用该回执映射 6 个条件，P-Asym 全缺评测仍待派发。专项未访问服务器、未查询 GPU、未开维护和未实跑 CUDA。通过正式验收后可按任务选择独立版本并留回退回执，原队列仍使用原冻结软件。 [回执](../records/server_uploads/phase4_full_20261130_r01/20261203_022306_437729_UTC/progress.json)
- Windows CPU 全量 272 项，264 通过、8 跳过。专项 11 项中 10 通过，真实 Linux flock/子进程锁继承 1 项按平台跳过。离线预览覆盖 60 个请求，核验冻结树 63 个文件并拒绝被改动快照。手册 6 段命令通过 Bash 语法检查。

## 2026-12-03 B12 Dynamic 数值安全与最小验证准备

- 开发版在双线性采样前隔离非有限视觉 token，按四点插值邻域和原几何遮罩确定 B12 Dynamic 的有效候选。冻结旧版可复现有限输出和非有限网格/偏移梯度同时出现。CPU 上的 NaN、正负 Inf、部分和全部无效覆盖已通过，全有限时与冻结版本的输出和梯度在浮点容差内一致。 [因果链与证据](../records/analyses/phase4_invalid_visual_risk_20261203.md#本地代表性检查)
- `STAGE1-DIAG-05` 保留五臂，`STAGE1-DIAG-05-VISUAL` 添加五种代表方法的十个可选配对诊断臂。默认每臂只尝试一次更新。必要时只针对覆盖不足的一对扩到最多三次。真实 CUDA、AMP 跳步和实际参数更新待回执。后续获允后在独立检出确认前序终态、预览，并经项目 GPU 0/1 锁派发。 [运行命令与判读](PROPOSAL_RUNBOOK.md#视觉候选数值验证)
- 已准备指定 `queue.json` 的只读审查。回放既有回执中 74 项条件性风险均待执行，最新服务器状态尚未收到新回执。Phase 4 冻结快照、活动队列和历史产物本轮保持原状。是否复核旧产物或补跑，由用户与接续 GPT 根据新证据决定。 [只读入口](PROPOSAL_RUNBOOK.md#只读风险队列检查) · [登记 ID](../records/analyses/phase4_invalid_visual_risk_20261203.md#受影响任务-id-与直接依赖)
- Windows CPU 全套回归 261 项，257 项通过、4 项按平台或可选作者资源条件跳过。离线预览只展开 15 个首步诊断臂。WSL 的现有锁测试通过，覆盖项目共用锁和监督器继承锁。

## 2026-12-03 调研合并与针对性验收

- 合并 `68c0660` 与 `26c4891`，保留此前结果、修复和 Batch Size 入口，以及 P201–P248、C27–C42 和八项研究方案。合并文件和处理方式见验收记录。新研究安排先复用已有对照，组合设计拆成单因素，mIoU 数值仅作阶段参考。 [合并与验收](../records/analyses/integration_acceptance_20261203.md) · [文献对应](research/autonomous_baseline_202612/15_incremental_evidence_20261203.md)
- 最新正式回执仍为北京时间 12 月 2 日 21:00:54。冻结旧视觉路径涉及 74 项，快照中均待执行，含 28 训 46 评，依赖闭包无其他任务。现有 CPU 合成检查定位了 `b12_dynamic` 在无效视角带 NaN 时的剩余梯度风险。后续收到正式产物时按 ID 标注，由用户与接续 GPT 决定复核或补跑。 [风险清单与依赖](../records/analyses/phase4_invalid_visual_risk_20261203.md)
- 最小后续集合先接收 Gate 与 Center Select 的十轮 clean 原件。获批并到达安全边界后，用 `STAGE1-DIAG-05` 看有效池化首步，并对视觉风险做同输入的代表性复核。独立纯点先用既有 PT-01 短训入口。更大 Batch Size 由专项实测后选择，冻结和需匹配的历史对照保持原批量。 [实验总表](EXPERIMENT_MASTER.md) · [Batch Size 验收](BATCH_STUDY_RUNBOOK.md#2026-12-03-专项验收)

## 2026-12-03 阶段整理与后续实验准备

- GitHub 最新正式快照仍为北京时间 12 月 2 日 21:00:54，回执提交 `51ed4c0`。695 项中 104 完成、2 运行、583 等待、2 失败、4 阻塞。Gate / Center Select 十轮训练已完成，两项 clean 等后续正式回执。已复核 110 个终态单项和 31 个匹配差值。 [报告及导出](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-03-逐项证据复核)
- DITR 与自主架构平等保留，硕士论文按匹配证据确定贡献。统一矩阵补充同协议复用、训练预算、初始化与数据差异。资源清单区分可执行、CPU、真实 CUDA、正式训评。阶段首选 `STAGE1-DIAG-05` 和独立纯点，依据后续证据选择 B23、蒸馏、视觉与时序候选。 [去重与优先级](EXPERIMENT_MATRIX.md#2026-12-03-下一批次资格与去重) · [资源](research/autonomous_baseline_202612/13_execution_and_resources_20261202.md)
- 已在开发分支修复无效视觉值在 B12–B14/B23 候选映射和聚合处传播非有限值。冻结 `valid_pool` / `valid_both` 的首次非有限仍按原失败归档，现有 scatter 修补和五臂真实首更新待验证。历史项目结果沿用原执行版本。 [源码与影响范围](../records/analyses/phase4_code_review_20261130.md#2026-12-03-源码复核与修复)
- Batch Size 专项已准备 6/8/12/16/18/24 短窗和同轮数精度队列生成，可验证旧项目锁与 GPU 单卡锁的兼容。第一波自然结束后再开展。旧 DITR 训练性能定位与 Nsight 诊断暂停接续，现有历史日志留档。 [专项手册](BATCH_STUDY_RUNBOOK.md) · [旧性能记录](research/ditr_maintenance_20261202.md)
- 本地 Windows Python 3.13、Torch 2.7.1 CPU 的 254 项中，249 项首次通过，4 项依平台或作者资源跳过。上游配置与优化器的 1 项在改用固定上游指定的 YAPF 0.40.1 后复测通过。固定源码合约使用 CPU 替身。WSL 另验证了 Linux flock 双卡互斥、旧独占锁和监督器继承锁。精度示例离线展开为 3 训、12 评。本机确认 SemanticKITTI 08 smoke 目录及 SemanticSTF 250 帧验证入口。

本轮仅使用本地代码、历史证据与只读资源检查。真实 CUDA/AMP、吞吐、精度和新增架构结果待服务器回执。

## 2026-12-02 21:00:54 冻结回执与自主基线接续

- 同步起点 `51ed4c0`。Phase 4 快照为 **104 完成、2 运行、583 等待、2 失败、4 阻塞**。运行项是 Gate 和 Center Select 的十轮 clean 评测，两臂训练已完成，clean 指标待正式回执。本轮仅做本地研究接续，服务器性能诊断暂缓。 [冻结回执](../records/server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/progress.json) · [批次分析](../records/experiments/phase4_full_20261130_r01/README.md) · [五专题深化与P201–P248撞车审计](research/autonomous_baseline_202612/14_deep_research_five_themes_20261202.md)
- 纯 PTv3 点主干现只接收坐标、体素坐标、点属性及偏移。纯 LitePT-S 修复空视觉编码器在 `train()` 后违反冻结审计的问题。两个从零臂先复用 `STAGE2-PT-01` 两轮短训。两轮真实结果和更新回执通过后，才考虑可选 `STAGE2-PT-01-FULL` 的 50 轮配对和完整 TTA。公开权重、DITR 继承与图像蒸馏有各自初始化条目。
- `STAGE1-DIAG-05` 保持原五臂，记录真实首批指纹、首次前反向和尝试更新、有限梯度及受遮罩的实际边界。不接受 AMP 跳步后的替代更新。旧失败、依赖与原件照存。待项目许可运行独立诊断后，核对 control、同臂指纹和历史 CSR 对照。
- 本地 Windows CPU / Torch 2.5.1 共 247 项，241 通过、6 跳过。已检查作者源码接口和静态预览。未做服务器 CUDA 或新正式科研评测。资源审读脚本从快照提取 30 个配置字段及 8 个设计依赖项。A/B/C 保留各自对照，C-Fast 等官方 LitePT 算子与真实适配。 [成熟度与资源](research/autonomous_baseline_202612/13_execution_and_resources_20261202.md) · [后续执行手册](PROPOSAL_RUNBOOK.md#纯点云两轮与充分训练)

## 2026-12-02 Gate 吞吐 r02：命名空间包审计

- 服务器真实 PyTorch 2.5.1 环境的 8 项来源专项测试通过。r02 再次成功构建 28130 帧、16 workers/prefetch2，动态模块检查已过，但 pointcept.datasets.preprocessing 缺少普通 __file__ 被拒绝，仍未取得吞吐结果。
- 已核对上游 f66d1da 完整 Git tree，preprocessing 及其若干子目录是没有 __init__.py 的合法 PEP 420 命名空间。审计接受且单独登记真实 spec/path 都只指向固定源码树、具有 Git 跟踪后代文件的命名空间；拒绝合并外部路径、缺少跟踪文件及缺少 Pointcept 根入口。新增真实命名空间回归测试。不变更原始模型、数据、权重、冻结队列。保留 r01/r02，专项通过后新 ID r03 重试；服务器实际 CUDA 仍待验证。

## 2026-12-02 首次 Gate 吞吐诊断的运行时导入审计修复

- 服务器 20:27 维护状态 paused，104 完成、585 等待、2 失败、4 阻塞；两项 clean 保持 pending。评测延期专项 3 项服务器测试通过。两卡空闲，独立检出首个吞吐 r01 已完成数据集构建（28130 帧、workers16/prefetch2），但在 verify_imports 将 torch.ops 动态伪造的 __file__ 当作 DITR 文件路径时退出，未取得真实吞吐结果。
- 修复仅使用模块命名空间内实际登记的 __file__，不调用动态 __getattr__。保留 Pointcept 无文件拒绝、真实未跟踪文件及原工作树回退拒绝。新增动态代理和真实 PyTorch 回归测试。保留 r01 失败回执；先运行专项测试，再用新 ID r02 重试。未更改冻结队列、上游源码、权重或训练协议；实际 H800 重试待用户执行。

## 2026-12-02 维护窗口调整：训练结束直接暂停

用户要求推迟尚未启动的 clean 评测。新维护直接省略 --eval；已运行的旧维护进程不会热加载新代码。新增独立 maintenance_defer 入口，通过 pidfd 核验旧维护 CLI 身份、命令、工作目录、原控制器交接及安静派发边界，只替换维护 CLI，不向训练或评测任务发送信号。仅允许原选定评测全部仍为未启动 pending，保留旧请求的审计意图及原队列。原任务自然结束后仍走既有暂停确认与双 GPU 锁。若任何评测已经开始或边界检查不通过，拒绝替换并保留现有流程。服务器实际 pidfd Libc 预检和独立 f66d1da 来源预检已通过；新替换路径尚未在服务器验证。本次未访问服务器或更改活动队列。参见维护手册。

## 2026-12-02 首次维护申请的服务器兼容性

- 用户报告服务器 `a209b3d` 在原 Python 的 PIDFD 接口检查处退出，维护状态为 `{}`，Gate 和 Center Select 继续运行。此报错只能确认原检查未通过，尚无内核、Libc 或容器策略的实际探测回执。现有维护和旧定向暂停共用 pidfd 兼容层。使用同一 Conda，依次检查 Python、Libc 和已审查 ABI 的系统调用，子进程预检成功后才发正式信号。预检只针对本身创建的临时进程。 [预检、errno 判读和受限时的接续流程](PHASE4_MAINTENANCE_RUNBOOK.md#维护前的安全预检)
- 上游仍固定 `f66d1dadb82e97ded7750567a043e4783305b01c`。预检区分被跟踪文件和已识别运行产物。诊断子进程复核实际 Pointcept 导入位置、配置和冻结 checkpoint 真实路径。必要时用新的同提交检出，仅替换源码根目录，沿用原权重和缓存。 [只读上游审查和独立检出命令](DITR_PERFORMANCE_RUNBOOK.md#维护前的上游-ditr-来源检查)
- 用户核实 Gate 为 10 epochs、Batch 6、workers 16、prefetch 2、seed 20261101、AMP 开启、pin memory 和 persistent workers 开启、无训练解码缓存，Torch 2.5.1+cu124。沿用实际条件，无 workers 4 重测。用户确认 Nsight Systems 2025.1.1 和 Nsight Compute 2025.1.0 已安装，采集权限另待真实短窗。
- 本地 Windows 全库 237 项，226 通过、11 跳过。另用真实 f66d1da 本地检出及模拟运行产物核对了源码入口与产物放行。Linux pidfd 实际调用、服务器上游回执及 GPU 采集仍待验证。本轮未访问服务器、请求暂停或运行诊断。

## 2026-12-02 授权维护暂停与 Gate 协议核对

- 已实现独立维护交接。旧冻结控制器缺少协作暂停入口，交接验证 PID 身份和当前派发边界后仅退出旧调度器。登记任务自然完成，指定评测沿用原 DAG，未纳入的待派发任务保留。新诊断须带准确的维护 ID，并在原队列锁、共享 GPU 锁内复核暂停回执、队列指纹、原调度器退场、任务进程及物理 GPU 0/1 空闲。常规诊断继续要求前序队列终态。 [授权、失败重试与恢复操作](PHASE4_MAINTENANCE_RUNBOOK.md)
- Gate 冻结静态模板为 workers 4/prefetch 1，实效协议见上方更新。独立诊断默认按实际 loader、资源派发、任务协议的优先级取值，显式覆盖单列。训练早晚期、保存策略、遗留 Event、缓存和上游版本差异均登记，冻结长训只作背景观测。 [静态协议与需核对项](research/ditr_maintenance_20261202.md)
- Windows 本地模拟测试覆盖派发竞态、原任务自然结束、受控评测、缺终态回执、错误维护 ID/队列变更、GPU 忙碌、手动中断、诊断失败、两层锁与恢复许可。全库 222 项中 212 通过、10 跳过。真实 Linux pidfd 与锁继承、CUDA、Nsight 权限和性能结果待验证。本轮未连接服务器或操作队列。
- 获得授权后先读实际 Gate 配置和工具版本，选择排空及必要评测范围。状态确认后在同一张卡按 Gate 普通吞吐、模块计时、Nsight Systems 顺序取首批数据，仅有定位需要时补 PyTorch Profiler。基于首份回执选择一个变量和相同 checkout 的直接对照。 [Gate 命令](DITR_PERFORMANCE_RUNBOOK.md#独立训练短窗)

## 2026-12-02 DITR 性能诊断专项

- 已核查冻结 `5154324`、开发基点 `9488ff8`、已有 throughput、CUDA Event、资源采集和评测缓存。冻结源代码保留双 `get_scale()` 与每 20 步同步。旧短训可能混用冻结包与新 trainer，新入口明确记录整套 checkout 与上游版本。取数等待约 0.07%。当前低利用率的候选解释为主机同步、动态稀疏算子、DINO/投影及流水线，尚无 GPU 时间线。 [现有能力与判别计划](research/ditr_performance_20261202.md)
- 独立入口支持训练和原权重六路 TTA 的 `throughput`、`modules`、`torch`、`nsys`。每次由项目锁保护，训练记录实效 loader、成功更新和 AMP 跳步，评测记录完整帧/fragment/原始点及缓存使用。模块 inclusive/exclusive、worker CPU、显存和耗时分开记录。稳定吞吐禁用细粒度插桩。 [命令与指标口径](DITR_PERFORMANCE_RUNBOOK.md) · [结果记录格式](RECORD_TEMPLATE.md#ditr-性能诊断记录)
- Windows Python 3.11、PyTorch 2.5.1 CPU 的 8 项专项测试通过，包括嵌套事件及峰值、活动队列拦截、冻结版本差异、CPU AMP 溢出与 LR、TTA 窗口及 CPU Profiler trace。全库 212 项中 202 通过、10 跳过，使用 ASCII 临时路径和 UTF-8 模式复跑。CLI 帮助、Python 编译和 Bash 语法检查通过。Linux CUDA、真实 nuScenes、正式评测精度、CUDA 断点与 Nsight 采集权限尚待核验。未访问服务器、查询 GPU 或启动任务。
- 首批 Gate 诊断接续按上方维护记录执行。后续评测按同序 token 取得分开的 TTA 回执。若 trace 指向明确 kernel 再排 NCU。依据首份回执选择一个改动并执行正确性对照。

## 2026-12-02 17:36 用户 GPU 吞吐观测（非正式回执）

用户短采样每卡40次，平均 GPU 利用率60.35/62.025%，实际训练仍约0.512/0.508s/step；低利用率原因未定位，先复用同协议独立性能试验，不改变活动队列。[统计与限制](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-1736-用户-gpu-吞吐观测非正式回执)。

## 2026-12-02 评价口径补充

用户关注两轮微调局限、单相机永久盲区及总体接近 SOTA 时的专项贡献。RECOVERY/L1 从已有完整 DITR 权重独立微调，常规 DINO 冻结，2/10 轮不是连续断点。Whole Camera Dropout 每样本 p=0.2 屏蔽整组视觉对应掩码，十轮全图 82.27、零图 72.06，差 10.21 pp；不等同真实跳过视觉编码。复用 HET-P1-A/B/C 和独立纯点基准，按实际覆盖率及固定盲区报告。局部类别、鲁棒性、效率等优势均可成为潜在贡献，不要求全面超越 SOTA，须同协议、完整报告及充分验证。仅澄清评价规则，不增加任务或更改冻结队列。

## 2026-12-02 16:56:35 正式回执：两轮缺图与投影偏移

正式原件已上传：695 项中 102 完成（49 诊断、13 训、40 评），2 运行、585 等待、2 失败、4 阻塞。两轮 RECOVERY +4px：control 82.0385、bilinear 82.1887、local_attention 82.0810；双线性净收益 +0.1502 pp 与 clean +0.15 接近，局部注意力弱正 +0.0426 pp，单向弱扰动和不同 clean/stream 指标实现限制结论。两轮 0 路 control/camera/whole=36.3690/61.8755/64.6100；3 路=60.4983/73.0468/73.7980；1 路=48.6607/66.8035/68.2705；6 路=82.23/81.95/82.37。与十轮分预算记录，逐类无图差异指向类别依赖诊断，待独立纯点与解码/融合隔离。当前 gate/center 十轮各至 24320/21780 步（总46880），无新增失败，新池化仍待独立 CUDA/AMP。冻结队列不变。[正式原件](../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/progress.json) · [分析](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-165635-正式回执两轮缺图与投影偏移)。

## 2026-12-02 下午用户回传进度

用户下午约 16:54（北京时间，回传时刻而非精确查询时刻）报告 695 项中 102 完成、0 复用、2 运行、585 等待、2 失败、4 阻塞；其中 49 诊断、13 训练、40 正式评测完成。比上午原件新增 8 评，未提供新增指标。GPU 0/1 分别运行 `EXP-L-RECOVERY__medium_gate_train` 和 `EXP-L-RECOVERY__medium_center_select_train`（十轮），步数未知。原池化失败及依赖状态不变，继续冻结队列；等结构化回执再作同协议结果分析。最新正式上传仍为 10:43:08。 [用户回传记录](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-下午用户回传进度)

## 2026-12-02 研究问题重组与有效池化接续

- F/A/Q/M 改作历史索引，T/HET/EFF 保留专项索引。纯图像、纯点云、融合、DITR 的独立部件和自主架构均可按各自问题开展。现有编号保留，论文范围及贡献数量以实证决定。已记录独立 RGB 密集探针、纯点采样与解码、点云跨传感器训练和整体网络的证据缺口。 [长期规则](../AGENTS.md) · [问题、机制与精读任务](EXPERIMENT_MASTER.md#以研究问题组织实验)
- 逐项核对 B1–B37、C01–C26、独立研究问题及其执行依赖。从上传原件静态重算冻结 695 个 ID、当前 Phase 4 静态 797 个 ID；共有 10 项仅追加 WEATHER 分组，24 项同协议结果差值可复用。Phase 5 以原 1364 项为基线，追加 5 项可选首步诊断，合计 **1369** 个静态 ID，正式训练和评测库存不变。 [矩阵与优先级](EXPERIMENT_MATRIX.md#phase-5-执行优先级与依赖)
- 复核全无效组的 CSR Max 哨兵边界。当前适配器在有效 Max 路径用已有体素索引执行 PyTorch Max，显式令无支持组为零；原点特征仍用原归约。独立 `STAGE1-DIAG-05` 比较同配置的旧 CSR 与新后端，输出首个非有限检查点及真实首个更新。源码证明旧归约有索引未定义边界，首步 loss 根因仍需真机证实。 [CUDA CSR 源码](https://github.com/rusty1s/pytorch_scatter/blob/2.1.2/csrc/cuda/segment_csr_cuda.cu#L55-L84) · [诊断入口](PROPOSAL_RUNBOOK.md#有效池化首步诊断)
- 本地全量测试 204 项，199 通过、5 跳过。另用固定 DITR 源码执行先前跳过的优化器测试并通过。池化极值和无观测 backward、诊断追踪与配对预览通过。四臂 `STAGE4-ARCH-CORE` 完全复用 MVP 的 4 训、20 评，单选缩小首批范围。真实 CUDA/AMP 尚待回执。
- 最新快照仍为北京时间 10:43:08，94 项完成、2 失败、4 受阻、2 运行、593 等待。下一步在独立检出、GPU 0/1 前序终态后取得首步诊断回执，然后复用原直接对照补有效池化和独立纯点。Phase 4 服务器文件未操作。 [服务器原件](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/progress.json)

## 2026-12-02 公开参考基线及失败日志补充

暂用PTv3原论文80.40%、DITR作者复现79.90%作为公开Val参考；D-DITR 80.90%为视觉蒸馏后纯点推理参考。十轮uniform无图73.29%，低于前两者7.11/6.61pp，属跨协议差值，不是同预算因果结果。保留独立纯点云对照计划，实测完成后再比较。用户提供的valid_pool/both两项子日志均为 `Non-finite first training loss`（冻结train.py:252），失败类型已明确，首个异常算子待定位。原回执失败/阻塞状态不变；新批次核验修复，不操作活动队列。[公开来源及日志摘录](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-补充公开纯点云参照及失败日志)

## 2026-12-02 10:43:08 最新服务器回执（北京时间）

695项：94完成、2运行、593等待、2失败、4依赖阻塞；比12月1日新增37完成（9训28评）。十轮L1已收齐6路及四种dropout的3/1/0路：control 82.58/61.53/49.63/37.27，uniform 82.03/77.31/74.62/73.29；half三路77.34。单种子、固定相机子集，独立纯点云对照待测。RECOVERY两轮control82.23、bilinear82.38、center_select82.52、gate82.24、local_attention82.23；两项有效池化训练退出1，四项依赖阻塞，异常原因待子日志。当前Phase4占用65.01 GiB，较此前手工25.73 GiB约增39.28 GiB（非精确日增），可用3.98 TiB。下一步只读查看valid_pool/both日志，核验新实现后独立后续批次补跑；继续冻结队列，保留现有实验及单种子协议。最新静态Phase5库存1364（另见下文），不是已派发任务。

[原始回执](../records/server_uploads/phase4_full_20261130_r01/20261202_024308_180188_UTC/progress.json) · [完整成绩、解释、失败及存储分析](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-104308北京时间第二次服务器结构化回执)

## 2026-12-02 竞争方案接续

- 合并 `4ca7b59`，保留自主基线代码、配置和手册。长期规则覆盖多方案并行、相似研究与机制差异、DITR 内部候选以及多维证据评价。已核对 B1–B37、C01–C26 的代表实现、配置、真实回执和阻塞。 [逐项证据](research/autonomous_baseline_202612/09_candidate_tech_screening_and_conflicts.md#五代码配置及证据逐项核查)
- 9 个点名分组均可静态展开，另加池化和 C1 覆盖分组，并扩展 IMG-02。Phase 5 净增 52 训、218 评。PROP-01 与 HET 初版覆盖曲线完全复用既有同协议节点。 [统一矩阵](EXPERIMENT_MATRIX.md#竞争方案补齐与静态去重)
- 71 项必要微机制和旧路径回归均通过，覆盖遮挡窗、视角加权、几何池化梯度、蒸馏、缺图损失以及静态去重。没有新 CUDA 证据。
- 本轮没有可用服务器会话。最新回执仍为 12 月 1 日 16:18:13 北京时间，695 项里 57 完成、2 运行、636 待做。新增实验由独立检出和已有 GPU 0/1 锁接续，保持 Phase 4 冻结代码和产物。 [原始上传](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/progress.json) · [命令和资源](PROPOSAL_RUNBOOK.md#竞争方案补齐实验)

## 自主基线首批接续

- 正常合入 `03e8cb0`。核对 PTv3 已知 Unpooling 同步问题、DITR Table 6、视觉 patch、LitePT 原测试协议及 CR/CR_rec 分母。历史 B 实验、UNI、HET、EFF 保留。 [审查](research/autonomous_baseline_202612/08_ditr_audit_and_existing_expts.md)
- 新入口含 A1 单处理、B 双专家、C 可选 logits 残差、C-Fast 官方 LitePT-S 接口。自主组静态净增 137 节点，真实 GPU 尚无新回执。最后一次上传为北京时间 2026-12-01 16:18:13，完成 57/695、运行 2 项、待运行 636 项。 [原始上传](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/progress.json)
- 本地回归 193 项，191 通过，官方点云和 S/14 权重相关的两项跳过。固定 DITR 源码测试通过，CPU 模拟的 LitePT 接口不代表作者 CUDA 算子测试。
- 使用独立检出先预览 `STAGE1-DIAG-04` 和 `STAGE4-ARCH-MVP`，通过既有锁接续。核验实际 CUDA、严格恢复、同点 logits 和端到端耗时后再正式比较。C0 转移、官方视觉权重、LitePT 依赖和本地真数据资格在预览中登记。 [命令和资源](PROPOSAL_RUNBOOK.md#自主基础网络实验) · [矩阵](EXPERIMENT_MATRIX.md#自主基础网络竞争实验)

## 单模态调研与 UNI 检查

- 已合入 `a0cafbe`，复核第 19、20 份文档。B32–B37 与以前的层级提取、池化、时序及原型候选统一映射。最新上传仍为 12 月 1 日 16:18:13 的冻结进度，Phase 4 继续原队列。 [新旧机制映射](EXPERIMENT_MATRIX.md#单模态机制和迁移对照)
- UNI 组单独预览 274 节点，加入全部原 Phase 5 组后净增 226。相关回归 68 项，66 通过，两项外部官方权重跳过。在固定上游类体中严格恢复原权重并检查两级支持计数和细点顺序。模拟 DITR 覆盖单次两层提取、条件门梯度、辅助头和恢复头更新、跳过 DINO 及因果帧顺序保护。
- 建议先复用已登记样例并接续 Phase 4 实际终态，验证 `EXP-UNI-2-WEIGHTS` 和单独的 `EXP-UNI-1/2`。真实 CUDA/AMP、资源、实测语义指标及独立充分训练待回执。 [服务器命令与证据条件](PROPOSAL_RUNBOOK.md#单模态迁移实验)

## 存储审查、调研合入与传播续做

- 正常合并调研 `c8ce0ec`。第 18 份文档修正重叠率、冻结梯度、运动状态、四臂交互与 L5 口径。最新服务器队列证据仍是 12 月 1 日 16:18:13 上传的快照。 [调研](research/literature_202611/18_four_track_innovation_and_empirical_synthesis.md)
- 用户报告的 25.73 GiB 已登记为观测时间未知。服务器在独立检出运行 `--disk-snapshot` 和 `--resume-preview`，检查 1.8 GiB 评测目录实际构成。活动批次保持原状。 [存储命令](RESOURCE_EXPERIMENT_RUNBOOK.md#存储快照与断点预览)
- B30/B31 增加 16 个独立训练处理。两轮和十轮合并各净增 16 训、112 评。既有 Phase 4 冻结代码和配置继续执行。Linux 尚需验证真实 CUDA、AMP、端到端调用数、峰值显存及实际输出。SemanticKITTI 和 SemanticSTF 沿用已有真帧证据。 [机制预览](PROPOSAL_RUNBOOK.md#多邻居与多候选原型)

## 2026-12-01 实验执行准备

- 以北京时间 16:18:13 的 GitHub 上传快照逐项核对 695 个冻结 ID，57 完成、2 运行、636 待运行。静态独有 102 项（24 训、77 评、1 CPU 诊断），待取冻结选择及资源证据。四个完成训练均有正式 clean 成绩，49 项诊断有完成产物。本轮没有新服务器观测。[实验矩阵与审计结果](EXPERIMENT_MATRIX.md#2026-12-01-冻结任务和直接对照核查)
- `collect_server_receipts.py` 追加去重回执、数值化训练窗口、可选物理 GPU 0/1 观测。离线索引验证权重与对应关系，汇总历史状态、预算、逐类和有效分层。继续收集 half/uniform clean 及相同视角条件评测，查冻结选择与真实资源窗口。[回执命令](../records/server_uploads/README.md#一键收集推荐)
- SemanticKITTI 真数据清点确认 08 的 4,071 个时间戳齐全，现有示例只有一套点云、标签、左图。待补官方数据、作者权重和 CUDA。SemanticSTF 已用一帧官方数据检查 native19 点序、几何和零历史读入，沿用既有 250 帧覆盖证据。预测须有完整标签空间、顺序和模型来源，才可生成分层成绩。Waymo 等可用数据和 SDK。[数据和运行命令](PROPOSAL_RUNBOOK.md#cpu-几何覆盖和数据准备)
- 本地回归 172 项，170 项通过，官方 S/14 与点云预训练权重依赖的两项跳过。回执索引对真实 GitHub 上传重算，数据接入以本地 CPU 真帧为证。运行手册相关 Bash 块通过语法检查。

## 2026-12-01 16:18:13 北京时间 Phase 4 首次直接上传

- `5bcbf2d` 上传成功，57/695 完成、2 运行、636 待运行，读取期间队列未变化；冻结 source_git `5154324`。不是实时状态。[原始上传](../records/server_uploads/phase4_full_20261130_r01/20261201_081813_942693_UTC/progress.json) · [详细分析](../records/experiments/phase4_full_20261130_r01/README.md#2026-12-01-161813北京时间服务器结构化回执补充)
- 4 个十轮训练均记录 16 workers / prefetch 2 / batch 6，实际少 19–20 次更新为 AMP 跳步；四组 clean 均为 6019 帧。训练稳态取数/GPU 利用率仍缺。
- D0 同批 24 帧：关闭视觉整体 −48.82 pp，固定不可见点 −27.23 pp。D3 缺失感知校准在 0/1/3 路 ECE 最低；D4 静态几何历史新增覆盖 72.47%/39.00%（当前瞬时/持续三路缺失）。TIME-ONLINE 322 帧 EMA 在 1/3 路 +1.82/+2.22 pp，零路近零，Fast weights 略负。均按诊断协议解释，不当全量模型胜负。
- 下一步继续原队列；上传 half/uniform clean 与固定 3/1/0 路结果。获取冻结差额与严格复用审计、真实稳态资源窗口。不重复上传已有单项，不另启动 GPU 队列。

## 服务器实验回执上传入口（2026-12-01）

- 新增 [records/server_uploads](../records/server_uploads/README.md) 作为固定上传入口。服务器从独立同步检出追加经审查的轻量 JSON/CSV、进度和终态单项证据；ChatGPT/Codex 接手先检查新回执，核查后增量更新正式实验记录与分析。旧回执不迁移、不重复提交。本次仅建立入口与操作规范，没有收到新服务器结果，也未操作活动队列。

## 2026 年 12 月 1 日 Phase 4 十轮训练的阶段回执

- `phase4_full_20261130_r01` 回传 695 项中完成 57 项（8.20%），包括 49 项诊断、4 项训练和 4 项普通评测。回执另有运行中 2 项、待运行 636 项，复用、失败和阻塞均为 0。实际查询时间未知。[回执与分析](../records/experiments/phase4_full_20261130_r01/README.md)
- 十轮正常六路 control、mean、camera_dropout、whole_camera_dropout 的 mIoU 为 82.58%、82.70%、82.26%、82.27%。下一次回传重点取余下两组的 clean 与固定 3/1/0 路评测，并按相同相机条件与十轮 control 比较。
- `comparison.csv` 已有阶段结果，整批进入终态后生成 `report.md`。逐项冻结配置、诊断细项和有效 loader 参数仍待服务器原件。Phase 5 的冻结队列审计和终态单项导出见运行手册。[审计与导出](PROPOSAL_RUNBOOK.md#phase-4-冻结队列只读核查)

## 2026 年 12 月 1 日 深化机制与部署效率

- 将 Antigravity `10b3ed5` 合入，订正冻结队列完成口径、相比退化的归因限制、运动状态和边界指标。保留 Phase 5 派发与测试变更。冻结 Phase 4 的 695 节点、208 训和 49 前置诊断均为历史回执。逐项只读审计待服务器。
- `EXP-EFF-1` 独立入口支持同一 DITR 权重的四条路径及独立 PTv3、蒸馏学生。测量批量 1、单次前向、壁钟和 GPU 分段。B26 投影占用诊断和非空视图压缩可选。真实延迟、峰显存及无 TTA 精度等 CUDA 回执。
- `B30` 六种门控/辅助控制、`B31` 全局/在线/去相似度拒配、`B27` 区域内传播均有两轮及十轮独立训练配置。三组每一预算合并 15 训、105 评。`EXP-EFF-5` 四臂 50 轮采用已有 B8 初始化与晚融合。真实 LitePT 和超点效果未测。
- `B1.5` 已在 B1 轨分别登记 S/14 与 L/14 适配，官方权重和固定源已核对。`B28` 有可测的因果空间特征存储与查找，待接入稀疏计算跳过。沿用 SemanticKITTI 首帧及 SemanticSTF 250 帧既有回执。[运行手册](PROPOSAL_RUNBOOK.md#phase-5-深化机制与部署效率) · [证据与阻塞](../records/analyses/phase5_deep_mechanisms_20261201.md)

## 2026 年 12 月 1 日 Phase 5 派发与行为复审

- Phase 5 新队列按 16/2 请求、双卡共享预算派发，支持启动覆盖，记录实际 DataLoader 及断点恢复设置。保留 Batch 6、种子 20261101、原更新预算和 TTA。[资源手册](RESOURCE_EXPERIMENT_RUNBOOK.md#phase-5-常规资源检查)
- 复审修复命名相机与历史读取的 spawn 绑定方式、LaCT 数值衰减及无来源残差、B21 无效历史点云读取、解码缓存的 split 和上游版本核对。原生 SemanticKITTI 的零 worker 入口也已修复。CPU 行为测试覆盖固定盲区 logits、教师冻结、部署零图像和解码器路由。[证据与测试入口](../records/analyses/phase5_phase4_reuse_20261201.md#本地派发与行为复审)
- 两轮 A/B/C 合并 35 训、149 评，十轮 A/C 合并 21 训、39 评。旧 Phase 4 静态仍为 797 项、232 训。尚未取得服务器冻结队列审计、终态诊断列表和双卡窗口。仅从独立检出审计与导出终态单项。GPU 启动要求前序终态和原项目 GPU 0/1 锁。[命令与预期回执](PROPOSAL_RUNBOOK.md#phase-5-异构传感器与有限视觉覆盖)

## 2026 年 12 月 1 日 Phase 5 机制训练和资源续做

- P1-B 固定前视按 12 组直接对照接入，同 P1-A 七个测试条件。P1-C 增加中央半宽与前向三路，计算实际覆盖曲线。固定教师蒸馏学生只用点云推理，CPU 模拟已检查教师损失改变梯度、学生参数更新和严格恢复。[实验协议](research/sensor_heterogeneity_202611/PHASE5.md)
- SemanticKITTI 真数据 `08/000000` 已完成本地 CPU 首帧读取，匹配 123,389 原点及标签、1226×370 RGB、`P2 @ Tr` 和时间表。全点覆盖 16.18%，有效点覆盖 15.04%。完整序列以及正式训练和评测尚无 CUDA 回执。[真实首帧回执](../records/experiments/het_p2_sk_native_frame08_20261201/README.md)
- 增加两卡共享 CPU 派发预算、HET 摘要压缩、分段计时、缓存命中和单项归档。D0/D1 的队列完成摘要契约已补齐，已有 D1 统计维持复用。新 Phase 5 只从独立检出启动。[资源手册](RESOURCE_EXPERIMENT_RUNBOOK.md#phase-5-常规资源检查) · [队列与单项归档](PROPOSAL_RUNBOOK.md#phase-5-机制对照与逐项回执)
- Phase 4 695 项队列、208 训、49 前置诊断均为历史回执。此次无可用服务器会话和实时冻结队列文件。下一步先用只读审计回传状态与依赖，核对复用及 GPU 队列终态，再做新路径的真实单帧和必要的双卡性能观察。

## 2026 年 12 月 1 日 Phase 5 异构传感器接续

- 专项分支 `survey/heterogeneous-sensor-fov` 的 `7c153aa` 已进入 main。七个问题、固定点集和共同测试矩阵见 [Phase 5 协议](research/sensor_heterogeneity_202611/PHASE5.md)。
- EXP-HET-D1 已用本地 SemanticSTF 250 帧实测，全部原始点覆盖 7.91%，有效标签点 8.80%，九共同类 9.62%。[统计与回执](../records/experiments/het_d1_semanticstf_val_20261201/README.md)
- 本地实现了 EXP-HET-D0 CPU、D2 既有权重流式 TTA、P1-A 四组同预算计划和 SemanticKITTI 原生 DITR/PTv3 基准。D0 全量、D2、P1-A 真实 GPU 和 SemanticKITTI 真实数据尚待核验。[执行命令](PROPOSAL_RUNBOOK.md#phase-5-异构传感器与有限视觉覆盖)
- `phase4_full_20261130_r01` 的 695 项、208 项训练和 49 项前置诊断为历史回执。新增只读核查可对比冻结任务、资源选择和每个诊断产物，仍待返回实际服务器 JSON。[核查及复用边界](../records/analyses/phase5_phase4_reuse_20261201.md)

## 2026 年 11 月 30 日 Phase 4 取数等待

- 用户回执为 `phase4_full_20261130_r01` 共 695 项、208 项训练，两张 H800 已暂停。已有第 1,560 步记录，现行约 0.60 秒/步、取数等待 120–200 ms。历史 H100 日志约 0.458–0.463 秒/步，累计取数等待约 13–17 ms。
- 已实现 Batch 6、seed 20261101、16 Workers、Prefetch 2 的真实 Control 短训入口，默认预热 40 步、测量 120 步，无测速权重。已核对旧版与当前共用的数据路径和计时差异，修复 cgroup v1/v2 配额监控，加入资源登记和主动暂停恢复。[证据与分析](../records/analyses/phase4_loader_throughput_20261130.md)
- 下一步按[服务器命令](RESOURCE_EXPERIMENT_RUNBOOK.md#phase-4-暂停后恢复训练吞吐)运行一组。目标约 0.45–0.46 秒/步、取数 10–30 ms；达标即登记资源、恢复原 DAG 并复核两卡真实窗口。服务器原始轨迹、同机缓存状态及新测速结果尚待回执。
- **延伸调研分支同步记录**：多数据集“异构传感器配置与不完整视觉覆盖”专项科研调研已完成并归档于独立分支 `survey/heterogeneous-sensor-fov` 的 [专项调研索引](research/sensor_heterogeneity_202611/README.md)（纯文档调研，零改动/零干扰当前 Phase 4 冻结代码与 695 项队列）。

## 2026 年 11 月 30 日从 2b005de 接续

- 24 轮命令已通过运行手册原文提取、Git Bash 启动脚本和真实控制器参数解析，预览含 4 个训练、33 个评测。正式使用相同控制器，并从原快照恢复。
- 新 Phase 4 训练独立保存评估权重和优化器断点。终态先归档证据，再检查当前和跨批次依赖。权重清理按用途审查，关键对照和未知用途保留。已有完成证明时可复用已清理训练的回执。见 [产物清理说明](PROPOSAL_RUNBOOK.md#大型产物归档和清理)。
- EXP-B-UP-S14 使用冻结 DINOv2-S/14 和等分辨率双线性，分别接入作者 UPLiFT、JAFAR、LoftUp。四组均以公开权重通过 CPU 上的 DITR 模拟前向、投影参数更新及严格重载。EXP-B-FUSION-POS 新增参数量相同的编码前与解码后残差，保留原四级解码路径作为第三组。
- EXP-B-WEATHER 的训练节点可与 EXP-L2 去重，外部验证单独冻结 250 帧，流式输出四种天气和共同类别证据。LitePT 按作者固定提交准备，使用独立算子冒烟再验证真实 DITR。DINOv3 仍需授权 ViT-L/16 权重。
- EXP-B-MM-SAM 比较相同结构的联合训练、MMPareto、普通 SAM 和 M-SAM 任务适配，登记两轮和十轮。普通 SAM 和 M-SAM 已通过参数更新与重载，扰动撤销、缩放梯度和重放状态有独立测试。
- EXP-B-POINT-FM 登记 Sonata-small、Concerto 原论文权重与 Utonia-tiny 的几何探针，并为每个骨干登记同结构随机对照。三个公开权重与三个随机组均通过本地 CPU 模拟。该组依赖 Torch 2.10+ 与重建后的 DITR CUDA 扩展。
- EXP-B-POINT-SSM 新增每帧 Morton、Hilbert 和零时滞对照。对角状态更新与 FFT 核的数值一致性已单测，加入两轮和十轮配置。
- EXP-B-SE3 补齐有合成真值的逐相机六自由度补偿和等容量控制。已验证逆变换、增强后内参与投影、学习分支训练更新及无真值推理。完整组预览包含 6 个训练和 54 个流式评测。详情见 [B12 命令](PROPOSAL_RUNBOOK.md#b12-可学习的相机外参补偿)。
- 本地缺服务器连接配置和真实数据。已补齐的组可逐组预览及冒烟，未准备的外部组记录为阻塞。发布方法、回执范围及待办见 [本批记录](../records/analyses/phase4_continuation_20261130.md)。

## 2026 年 11 月 30 日 B1–B25 接续开发

- 以 f53aba2 为起点。同一控制器已接 EXP-D0/D2/D3/D4 的分割、权重推理、配对统计、视觉审计、场景独立校准和历史覆盖。EXP-D0/D2 使用已有完整六路缓存。详见 [诊断队列](EXPERIMENT_MATRIX.md#诊断队列和回执)。
- 接入真实 ViT 主干 Adapter、全帧严格近邻、双尺度传播、PCA 几何、三维 Fourier 残差、点–体素–范围交互、粗到细对应、全原始点遮挡缓冲及纯几何/纯语义分支。登记了两轮和特定的十轮直接对照。
- 第二批接入官方 AnyUp、真实局部 DINO 重编码、几何高频、原生 PTv3 窗口与序列化、共享/私有分解、等参数单向/双向及冲突门、局部图像遮挡和顺序分数级记忆。AnyUp 的公开权重和 1024 通道接口通过本地实测。其余官方骨干仍按资源声明和真机验证。
- 配置二十四轮后续对照和一帧 DINOv3 权重验证入口。顺序记忆运行在现有队列中，按场景重置并持久化单个断点。
- 第三批加入官方 FreqFusion、作者 Rein 特征模块、任务适配的 QKV 谱衰减和共享位置场、MMPareto、双不确定性折扣、点云强度监督、渐进蒸馏与特征鸿沟对照。CPU 实例尺寸和多视角真实收益进入同一队列。
- 新原生鲁棒性和四像素补评流式保存完整混淆矩阵及逐类指标。续跑会查本项目匹配的历史队列。优先已验证权重及证据，已清理权重不会触发匹配训练重跑。
- B22 支持可选的同轨迹 ID 运动位姿补偿，独立记录移动目标点及其原站位范围的恢复与误伤。使用相同验证帧的因果 LiDAR 跟踪产物可运行。CPU 位移测试已覆盖运动目标找回及原位置错误抑制。
- 新增历史剩余实验的配置、同协议结果复用和证据归档。终态自动清理范围限于证据已归档且无共享引用的登记诊断临时文件；保留训练权重、原始数据和缓存。使用 [Linux 执行命令](PROPOSAL_RUNBOOK.md#linux-服务器从核查到归档)。
- 本地未配置服务器登录。真实 nuScenes、CUDA/AMP、吞吐、正式训练以及外部权重兼容性仍待实际回执。本地每批验证和待完成项见 [续作开发记录](../records/analyses/phase4_continuation_20261130.md)。

## 2026 年 11 月 30 日 Codex 复审与执行准备

- 同步基准 943dc4e，上游固定 f66d1da。旧交接所称 41 实为 43 项，旧模拟只证明整个模型某些参数更新。新验证检查真实图像到预测的依赖、无相机不读取视觉、新参数有非零梯度并更新、严格重载以及两个模型互不污染。
- 复审依据见 [代码与实验设计审查](../records/analyses/phase4_code_review_20261130.md)。已更新 [实验矩阵](EXPERIMENT_MATRIX.md#2026-11-30-第四阶段代码复审) 与 [逐方法登记](../pointcloud_lab/experiment_registry.py)。原轮次、成绩、配置和研究记录保留。单种子 20261101，正式 GPU 任务尚未启动。
- 新增的对应搜索、深度遮挡、双路径及证据融合、视角聚合、缺失独立解码、校准、同环旁路、前帧 LiDAR/相机以及两个外部骨干接口都有对应记录。连续场景在线记忆及多项官方算法尚待实现。所有真实 Linux、CUDA、AMP、显存和精度结论待服务器验证。
- 补齐 B19 固定、EMA 与选择性蒸馏，以及 B23 局部曝光/几何深度、B24 类别/边界/困难点对照。B21 历史输入区分瞬时和持续掉线，TTA 只读取状态固定的前一帧。
- 后续接续使用 [统一队列手册](PROPOSAL_RUNBOOK.md#第四阶段统一队列与验证)，先核实旧控制器和权重，再挑代表性机制执行一帧 smoke。优先验证深度、双路径和缺失解码的真实输入。外部骨干需要核实权重与仓库版本。历史释放卡位之前保留其快照。
- 本地验收为 88 项测试全通过，其中包含固定上游的配置、优化器和调度器接口测试。独立 CPU 模拟逐方法通过 96 项。队列静态预览为 126 个训练、318 个评价、2 个 CPU 覆盖诊断，实际分支按授权外部资源与可复用历史产物收缩。
- 当前 GitHub 无新增训练回执，当前 Windows 未配置 Linux 登录通道。实际确认的旧结果继续引用历史目录。

## 2026 年 11 月 30 日第四阶段续作：真实模型接入与完整调度交接

已针对独立代码审查发现的 8 项问题完成实质性代码修复与真实 DITR 管线接入（**未启动服务器训练，未覆盖历史配置**）：
1. **真实 DITR 管线接入**：新增 [phase4_hooks.py](../pointcloud_lab/phase4_hooks.py) 并接入 [training_protocol.py](../pointcloud_lab/training_protocol.py) 与 [training_models.py](../pointcloud_lab/training_models.py)，将 41 个 `b*` 实验方法直接挂载至真实 `model`（`lab_phase4`）与 `image_module`（`get_image_feat`/`assign_image_feat`/`backbone.dec`/`model.forward`），确保 `train.py` 与 `evaluate.py`（`load_full_state(..., strict=True)`）可完整保存与严格重载。
2. **内存安全与诚实命名**：将 `point_branch.py` 与 `temporal_memory.py` 中的全量 `torch.cdist` 替换为分块最近邻 `chunked_nearest_neighbor`，`LitePTBlock` 改为 `window_size=64` 序列化局部注意力避免 $O(N^2)$ 显存爆炸；将 `sinder_svd_smooth` / `dvt_pe_denoise` 诚实重命名为简化代理 `spatial_smooth_proxy` / `dvt_pe_proxy`，并在 [experiment_registry.py](../pointcloud_lab/experiment_registry.py) 中严格区分简化机制、独立模块、已接入配置与阻塞项（`DINOv3`、`LitePT/Sonata/Concerto/Utonia` 需外部权重/独立重训）。
3. **可执行配置、诊断 CLI 与双卡预览**：新增 `configs/training/b_suite/*.json`（[b1_b4_image_2ep.json](../configs/training/b_suite/b1_b4_image_2ep.json)、[b6_b14_point_fusion_2ep.json](../configs/training/b_suite/b6_b14_point_fusion_2ep.json)、[b15_b25_quality_missing_2ep.json](../configs/training/b_suite/b15_b25_quality_missing_2ep.json)）均通过 `campaign.py` 校验；新增 [run_diagnostics.py](../pointcloud_lab/run_diagnostics.py) 接入真实 `*_pred.npy` 与 nuScenes `infos.pkl`；移除 [run_phase4_suite.sh](../scripts/run_phase4_suite.sh) 中的 `|| true`。
4. **端到端验证（含 ckpt 保存/重载与参数更新）**：升级 [unified_runner.py](../pointcloud_lab/unified_runner.py)，`--mode mock_ditr_e2e` 对全部 41 个 `b*` 方法逐一验证 `install_treatment -> 前向 -> 反向 -> 参数实际更新 -> torch.save -> load_full_state(..., strict=True) -> 推理`；同时提供 `--mode real_ditr_smoke` 供 Linux 服务器加载真实 nuScenes 与 1.7GB DITR 权重验证。

## 2026 年 11 月 30 日第四阶段批次 1–9 代码实现交接

已完成 `B1–B25` 科研实验核心模块、共享诊断工具、14 模型混合配置、统一服务器 smoke 验证入口及全部本地单元测试（**未启动服务器训练，未覆盖历史配置**）：
- **批次 1（历史补齐与共享诊断）**：新增 14 模型混合配置 [proposal_mixed_14.json](../configs/training/proposal_mixed_14.json)、共享诊断与分层评测模块 [diagnostics_suite.py](../pointcloud_lab/diagnostics_suite.py)（`vis/inv`、距离/密度/边界/深度跳变分层、正负融合 `CR/CR_rec`、4 级注入逐层开关、DINO 范数与 Patch 混叠、2D 反事实探针、ECE/NLL）及登记表 [experiment_registry.py](../pointcloud_lab/experiment_registry.py)。
- **批次 2–3（`B1–B8` 图像与点云分支）**：实现 [image_branch.py](../pointcloud_lab/image_branch.py)（`AnyUp/UPLiFT/JAFAR`、SINDER/DVT/高范数抑制、FreqFusion/小波、Adapter/LoRA/FiT3D/Rein、DINOv3 兼容规格）与 [point_branch.py](../pointcloud_lab/point_branch.py)（kNN/几何/`LaCT` 盲区传播、`FRNet 1×3` 激光环旁路、`PointROPE`/`LitePTBlock` 及权重不兼容红线检查）。
- **批次 4–6（`B9–B20` 融合、对应、质量与缺失）**：实现 [fusion_correspondence.py](../pointcloud_lab/fusion_correspondence.py)（`PathFusion`、`MSCR`、`anchors` 预设、`Depth-Splat`、`SEA-RAFT` 双 Laplace 拒止）与 [quality_missing.py](../pointcloud_lab/quality_missing.py)（`UP-Fuse` 漂移场、动态 `Deep Evidential`、`MMPareto` 梯度平衡、真双向交互、`SimMLM L_MoFe`、`AdaMM` 非共享头+`SLKD`、`MMA-LTS` 无损校准）。
- **批次 7–9（`B21–B25` 时空、拓展与统一调度）**：实现 [temporal_memory.py](../pointcloud_lab/temporal_memory.py)（严格因果防泄漏、场景重置、自车位姿对齐、质量写门控、动静分离）、[extensions_b23_b25.py](../pointcloud_lab/extensions_b23_b25.py)（多视角 Top-K、小目标损失、无效点隔离与 Seq-IB）、[unified_runner.py](../pointcloud_lab/unified_runner.py)、[phase4_b1_b25_suite.json](../configs/training/phase4_b1_b25_suite.json) 与 [run_phase4_suite.sh](../scripts/run_phase4_suite.sh)。
- **下一步（Linux 服务器）**：运行 `bash scripts/run_phase4_suite.sh` 执行 CUDA + AMP 冒烟测试，随后按 GPU 0/1 单卡控制器依次推进零训练诊断与正式训练。

## 2026 年 11 月 30 日第三阶段实验方案转化交接

已完成第二阶段文献调研向第三阶段研究问题深化与实验体系的转化，并在 `docs/research/literature_202611/` 下新增 `12`–`15` 四份核心文档，同步更新 [文献导航](research/literature_202611/README.md)、[实验总表](EXPERIMENT_MASTER.md) 与 [实验矩阵](EXPERIMENT_MATRIX.md)：
- **已完成**：① 按四档证据等级梳理 `Q1–Q10` 研究问题及 `B1–B25` 竞争方案总表（[12_research_problems_and_master_table.md](research/literature_202611/12_research_problems_and_master_table.md)）；② 建立图像/点云/跨模态三分支五层方案库与独立机制去重表（[13_branch_and_fusion_solutions.md](research/literature_202611/13_branch_and_fusion_solutions.md)）；③ 完成 `M1–M8` 跨领域迁移 12 问分析与 nuScenes 时空专题 7 项约束核查（[14_cross_domain_transfer_and_temporal_T.md](research/literature_202611/14_cross_domain_transfer_and_temporal_T.md)）；④ 形成统一既有任务与新增 `B1–B25` 的六阶段实验体系、全链路实现状态映射表（问题—方案—实验—配置—记录）、双卡 DAG 计划及未核实台账（[15_unified_experiment_system_and_plan.md](research/literature_202611/15_unified_experiment_system_and_plan.md)）。
- **未改动/未启动**：严格遵守约束，未修改任何训练或模型代码、未覆盖历史配置、未启动服务器运行、未收到新成绩回执。
- **下一步**：① 核查服务器旧队列实际状态与 `valid_pool/both` 修复；② 优先执行零训练/CPU 诊断实验 `EXP-D0`、`EXP-D2`、`EXP-D3`、`EXP-D4`；③ 按 GPU 0/1 单卡控制器推进 `EXP-L1`（10 轮基准）与第二/三阶段独立机制验证。

## 2026 年 11 月 29 日统一实验规划交接

用户希望基础融合/分割优化与开题三项一起跑完。本次已核对原配置、旧回执与现有原型，去重清单见[实验矩阵页首](EXPERIMENT_MATRIX.md#2026-11-29-统一实验盘点与合跑规划)。保留原有实验编号和单种子20261101。下一步：核查服务器实际批次状态、权重与终态结果；补统一执行入口，将当前6训21评合跑、3训9评对应筛查、旧十轮余项、旧补评及现有14模型混合筛查按依赖串联，先完成配置/代码测试和队列预览，不能同时启动多个控制器争用两卡。尚未完整实现的方法保留开发清单，不当作可执行任务。未修改训练代码、未启动服务器、未收到新成绩。

## 2026 年 11 月 29 日管理规范更新

根目录 [AGENTS.md](../AGENTS.md) 已强化为长期 AI 协作管理规范：接手前读取交接与实验依据，初期仅共同单种子，收到实验回执主动归档、总结、更新交接及 GitHub main。此次仅修改管理规范与入口，不改变 11 月 26 日研究计划、训练预算或实验状态；未收到新的服务器结果。下一步仍按下方 11 月 26 日交接和当前计划执行。

## 2026 年 11 月 26 日交接

新批次统一从一个共同种子 20261101 开始。优先补正常六路的十轮 control / mean；如需一起执行 11 月 8 日的五组，合并队列共用 control。另有独立的两轮局部候选对照。训练时间没有硬上限，各预算服务于各自的比较。新批次尚无服务器成绩。

DITR 已读当前六路；原 p_neighbor 的主相机限制会改变能获取证据的点集。同帧比较以所有存活相机为对照，时间邻近只列为待核验的补充观测。换电脑先读[当前计划](research/20261126_proposal_experiments.md)、[运行手册](PROPOSAL_RUNBOOK.md)及[实验总表](EXPERIMENT_MASTER.md)。已有批次按原快照继续，记录每次回执的来源与日期。

## 2026 年 11 月 8 日开发接续

新增可执行入口见 [首批与资源安排](RESOURCE_EXPERIMENT_RUNBOOK.md)。
resource_stage1 先安排 N000/M0/M1/M11/M2 五个十轮配置，共 5 次训练与最多 20 次完整评测，
seed 仍为 20261101。新启动器等待旧 multi_route 终态，复用实际保存的同预算节点，
并按 GPU0/1 各一个进程滚动执行。旧回执尚无更新。

新增共享的增强前解码帧缓存、容器资源快照、运行资源采样和正式训练内的分段计时。
valid_pool/both 已消除负无穷中间值并完成本地有限值测试，CUDA 根因仍待新输出实测。
export_record 按当前 queue 引用导出，避免读取 .interrupted 旧目录。
新相机分布及缓存接口已通过本地 CPU 检查，尚未在服务器启动。
下方全部服务器状态仍限定于原 11 月 2 日回执。

更新日期：2026-11-02，Asia/Shanghai。根据用户回传，最近带时间的完成事件为14:15:23；随后父日志确认新任务START，精确查询时刻未提供。本文件不是实时监控。

## 接手先做

1. git pull --ff-only，读取本文件和[实验总表](EXPERIMENT_MASTER.md)。本地有未提交修改先保留并检查，不覆盖另一台电脑的提交，不force push。
2. 服务器运行由用户手动执行；不要根据本机测试/旧PID宣称当前服务器状态。旧推理r02和四组微调r02已经完成。
3. 保留multi_route_20261101_r01现有队列。其代码/配置已经快照；文档更新不会改变在跑任务，不重复启动整批。

## 最近确认的服务器状态

| 项目 | 最新收到的证据 |
|---|---|
| 原权重推理r02 | completed：mean82.64、first82.55 |
| 四组微调r02 | 11月2日00:50:19 completed：control82.20、gate82.21、mean82.47、dropout82.04 |
| 多路线r01 clean | 11组结果；valid_pool、valid_both首次loss非有限而失败 |
| control缺相机 | 3/1/0路=60.79/49.20/36.80 |
| camera_dropout缺相机 | 3路73.13；1路/0路在最后回执已启动 |
| 恢复父控制器 | PID59334；日志runs/_launch/multi_route_20261101_r01/resume_console.log |
| GPU0最后确认任务 | robust_camera_dropout_cam0，PID100432 |
| GPU1最后确认任务 | robust_camera_dropout_cam1，PID100312 |
| 后续 | 整组dropout缺相机、三项4px、五个可执行十轮训练尚无最终分数；valid_both十轮blocked |

PID只用于识别该回执，不能只凭旧PID操作或终止进程。完整结果见[多路线目录](../records/experiments/multi_route_20261101_r01/README.md)。

## 当前可以写入的观察

- 两轮mean相对训练control +0.27pp，中心top-1 +0.26pp；全部两轮clean结果未超过历史82.48%。
- 三路camera_dropout73.13%相对同条件control60.79%高12.34pp；clean仅低0.16pp。限单seed、固定子集，尚无1/0路和整组dropout最终结论。
- valid_pool/both是执行失败，不是负精度结果；共同有效池化路径待定位，未修复，不自动重试。

## 11 月 2 日回执当时的待办

1. 收到新回执后补camera_dropout 1/0路，再补whole_camera_dropout 3/1/0路，所有条件和control对齐。
2. 保留后续4px和十轮安排；不因两轮没涨点取消预先固定的较长预算任务。
3. 如进行代码修复，优先定位valid_pool/both非有限loss；修复后新批次补跑，不修改已验证上游DITR或运行中快照。
4. 补运行快照commit、有效配置、所有整体/逐类summary、AMP更新/跳步、耗时/显存。未接收字段继续写null。
5. 整批导出前处理归档目录边界：现export_record会遍历jobs下所有带status的子目录，可能碰到.interrupted_旧目录并拒绝导出；应按当前queue引用导出或排除归档。不要删除旧预测来绕过。已完成单项可单独导出。

## 查看 11 月 2 日批次（服务器只读）

~~~bash
cd /home/jovyan/zzx/pointcloud
cat runs/multi_route_20261101_r01/status.json
tail -n 12 runs/_launch/multi_route_20261101_r01/resume_console.log
python - <<'PY'
import json
from pathlib import Path
from collections import Counter, deque
run = Path("runs/multi_route_20261101_r01")
jobs = json.loads((run / "queue.json").read_text())["jobs"]
print(dict(Counter(j["status"] for j in jobs)))
for j in jobs:
    if j["status"] == "running":
        print(j["id"], "GPU", j.get("gpu"), "PID", j.get("pid"))
        with Path(j["log"]).open(errors="replace") as f:
            print("".join(deque(f, maxlen=3)))
PY
~~~

父日志主要记录任务切换，帧进度看子日志。只恢复控制器与整机重启的处理不同，见[恢复记录](../records/analyses/campaign_restart_20261102.md)。不能直接把旧running字段当进程仍存活。

## 更新位置

- docs/EXPERIMENT_MASTER.md：做什么、验证什么、结果与未回答问题。
- docs/EXPERIMENT_MATRIX.md：实现/执行/失败/待验证路线。
- records/experiments/<run_id>/：reported_results.json、CSV、用户原始摘录、逐类JSON、带时间的进度快照。
- records/analyses/：描述性解释、失败与恢复。
- 每次交接同时更新本文件；公开GitHub仅放轻量证据。完整产物留服务器，凭据不进Git。同步步骤见[GITHUB_SYNC](GITHUB_SYNC.md)。

## 2026-12-04 14:52 CST 补充回执

见 [L2 补充复盘](../records/analyses/phase4_l2_followup_20261204.md)。冻结 Phase 4 163 completed / 526 pending / 2 failed / 4 blocked，0 running。Distill none 67.2923%，ImgDepth clean 78.7564%。继续补齐严格匹配对照；官方 PTv3 独立 Batch12 复现优先，但不阻塞其余已就绪任务。统一任务队列尚待 Codex 落地，不变更原冻结队列或既有 Batch6 协议。
