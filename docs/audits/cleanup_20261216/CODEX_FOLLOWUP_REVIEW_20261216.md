# Codex 补充独立审计：95 项训练、17 配置与机制行为

候选 `6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；历史基线 `5e0092fdf52940ffcc8e6f259947505d29c5ddf2`；本次在现有审查分支继续，未改候选代码。详细逐项机器可读证据：[95 项追溯表](CODEX_TRAINING_TRACE_95_20261216.csv)、[17 配置检查表](CODEX_CONFIG_AUDIT_20261216.csv)；生成/测试脚本在 `CODEX_AUDIT_TOOLS_20261216/`。CSV 中空字段表示回执未提供，不能理解为未发生。仓库的同名分析表用于发现和定位，逐项读取了其指向的原始 JSON；不是现场服务器取证。

## 95 项训练逐项对账

从 `records/analyses/all_job_receipts.csv` 选 `kind=train,status=completed,counted=yes`，按 `(run_id,job_id)` 检查唯一，共 95，三批依次 52（Phase4）、12（continuous 中普通任务）+1（PTv3 官方训练）、30（redesign）；95 个原始 JSON 均存在且能解析。对 94 个普通任务比对原始 `experiment.json`/`provenance.json` 中存在的 epoch、batch、seed、max_lr 和总账，未发现可比字段值冲突；不存在的字段不计一致。轮数 2/6/10/50 为 73/5/16/1。逐项索引包含 run/job、原始回执、方法、协议、训练初始权重名称或随机点初始化、snapshot/lab/upstream SHA 与 dirty、首步记录、抽样 loss 行数、AMP 跳步、更新数、耗时、显存和关联评测 ID。

- **源码证据分组**：52 份回执 snapshot 为 `515432451d4eba5c5e5e1a7a4e6df55680294c42`，12 为 `a08b953cd283a02583550ba5bb57b5c316db39ad`，30 为 `9c08646c5c7102ab59e3ab9d1aca6c65ea59a636`；这 94 份各含 protocol、first_step、summary，另有特定字段缺省。95 中 77 条 lab 明确 dirty、13 条 clean、5 条未提供布尔值；89 条上游 dirty（不是说所有 89 条源码必然变化），具体逐行可查。不同仓库和冻结快照的关系、实际 import、未提交 diff 无法仅由这些状态确定。
- **PTv3 独立训练**：`PTV3-OFFICIAL-NUSCENES__train` 不使用上述 snapshot 结构；其 provenance 单独记服务器兼容上游提交 `f3dc35db13adb6048b048129662fa664f107e7d9`，summary 记 50 轮、117155 更新及最佳权重摘要。此提交不在当前项目 Git 对象库，不能把它当 pointcloud 主仓提交；`reproduction/ptv3/README.md:10,59` 记其为 Pointcept 兼容版本，服务器源码及差异未独立核验。其 `__scratch` 依赖训练，十 TTA 80.62；`__author` 十 TTA 80.31 无训练依赖，是作者权重复评。不要把作者曲线或最佳轮数填成自训证据。
- **初始化**：71 条原始 provenance 记录初始权重文件名；23 条记录 PTv3 随机初始化与种子；50 轮单独记载，不能仅因第一类文件名相同就认定权重内容相同，也不能因无路径断言从头训练。原始路径、哈希和来源应从逐行指向的原件及复现说明查验，文件是否仍存在未验证。
- **评测链**：索引中 288 条完成评测中，270 条通过同批 `dependencies` 精确匹配这 95 个训练 job；18 条无该连接（含作者权重复评与 17 个历史补录），不强行匹配或重复计为训练。270 份评测原始 JSON 均可定位，266 含 summary、4 的 summary 被省略；270 条总账都有 mIoU，但四份省略的值需要查记录/用户转述等二次来源，不能称原始 summary 全齐。270 份含 provenance，269 含 runtime，45 有独立 `scene_confusions.json`；这些是文件层统计，不排除其他工件内还有场景信息。对应的具体评测、指标及记录地址可由 CSV 评测 ID 和 `all_job_receipts.csv` 检索。
- **训练过程数据**：94 份普通训练有 first_step、summary 及 AMP 跳步/单次调用耗时/峰值显存字段；这不是全程逐步梯度或实际总耗时的证明。30 个 redesign 训练的 `training_samples.rows` 合计 31,915 行，是采样 loss 而非逐步全量；旧索引 `docs/EXPERIMENTS.md:119,196` 已注明逐轮验证和实测逐步 LR 未附。逐类/场景、模态缺失、偏移、资源指标覆盖因实验而异，不能把没有记录当作清理导致丢失；服务器是否保留完整日志、真实权重和中间特征未经授权核验。
- **补证顺序**：在取得单独服务器授权后只读核验各批冻结目录及 Git diff、启动命令和 import 路径、上游改动、配置/环境、权重哈希及训练日志；对不可获得或历史未采集项保留缺失状态。95 行是回执级追溯清单，不证明从方案到历史结论的每一环都存在，更不等于逐行重现训练。

## 17 份历史配置

以 `docs/archive/R03_REDESIGN_SOURCE_INDEX.md` 明列的 17 项为范围；均能解析且检查过直接 `stages[].config` 文件存在。逐文件比较四个历史 Git 树 blob，来源相同/不同和具体离线入口结果见配置表。16 份训练方案调用候选 `proposal_queue.schedule` 或 `phase4_campaign.expand`，**16/16 抛 ValueError**；剩余 `phase4_research_priority_20261206.json` 是 `phase4_dispatch_priority_v1` 优先级数据，不适用这两种计划入口，不计失败。拒绝发生在不同的首个环节：未注册方法/缺 control、未知 diagnostic stage 或不兼容 protocol keys；这不证明配置的每一个臂都不可用，也不证明旧版无法运行。调用仅离线生成计划、无调度和 GPU。

其中 `research_redesign_202612.json` 与 `9c08646` 相同而不同于 `0c2fc36`，后者另有 I1 和语义槽两阶段；`research_adaptation_202612.json` 也与两个分支不同。按 SHA 保存两个版本与恢复入口，不要用现在的默认入口直接调度；逐项把配置、旧入口、实际执行代码/无回执状态链接起来。此为 A1 的扩展，阻断合入的理由是会误导科研使用，而不是要求将旧实验都改为可运行。

## 新增问题

### A6 / P1：评测入口的 upstream 选项仍使用模拟数据或模拟模型（阻断）
候选 `experiments/fusion/{regional_visual_fusion,vino_online_residual}/evaluate.py`、`experiments/decoder/{semantic_slots,subpatch_decoding}/evaluate.py` 接受 `--backend upstream`，但始终 `build_mock` 和 `mock_batches`；区域融合实际以 mock 训练出的 checkpoint + `--backend upstream --batches 1` 成功运行，输出 87 标签点与明确的 mock 注释，证明参数未控制后端。另 `experiments/{appearance_consistency_under_blur,visual_vote_aggregation,residual_head_gradient_isolation}/evaluate.py` 在 upstream 分支构造上游模型后，仍无条件调用 `rt.mock_batches`，而输出 note 只在 `backend=mock` 时警告；可能因设备/输入不匹配报错，若能执行其数据仍是合成，不能当真实评测。本次未访问真实上游/数据，不断言该分支一定运行成功。这些入口由整理引入；历史没有可直接等价比较的同路径。建议未实现时显式拒绝 upstream，真实实现需按真实 validation 数据、原点恢复与来源字段核验，强制在指标记录 backend/data provenance；避免测试假数据误作科研结论。Antigravity 测试证据未覆盖此行为，是新增发现。

### A7 / P1：同名 `p_asym` 与 `p_offset_metric` 计算路径发生变化（阻断旧结果误关联）
清理前 `5e0092fdf52940ffcc8e6f259947505d29c5ddf2:pointcloud_lab/proposal_model.py` 的双向 `p_asym` 将返回消息先加到 visual 再乘 incoming；候选同路径 221–239 行先乘 incoming 后加 returned，即返回路径不再受 incoming 门影响。`b98446ea3ee096bb32d92601c8fea989f3adbb84:pointcloud_lab/proposal_model.py` 则为普通 `p_asym` 保留旧顺序，只对 `p_asym_independent` 等 independent 方法使用后者顺序。候选吸收 recovery 原型，**不能将其同名 `p_asym` 当成 r03 已跑版本**；若 incoming=0.2、图像视觉项=1、返回项=1，前者 0.4、后者 1.2（只是计算示例，不是实测成绩）。

同一路径中候选 metric 以固定 `METRIC_GAIN=34` 和裁剪比例放缩原始锚点；r03 根据每相机变换后的焦距/patch/depth、归一化锚点计算物理半径。示例：fx=fy=476、patch=14、深度10m、offset=0 时，两者横轴短锚点均 1.7 token，而候选纵轴锚点为 ±3.4 token、r03 为 ±1.7 token；其他焦距/深度及边界还会有裁剪差异。`CODEX_AUDIT_TOOLS_20261216/metric_behavior.py` 从固定历史提交加载真实类并以 CPU 张量复现这两个坐标；同脚本对 `p_asym` 加载完全相同的 state_dict（缺失/多余均 0），样本输出最大绝对差为 0.0063342。是清理选择回补较早实现造成的同名差异，不等于证明任一算法错误。应在方法注册和配置/回执索引中绑定原提交及机制版本、保留旧代码，新增同权重边界与梯度测试，禁止将旧结果作为当前实现成绩。与 Antigravity P1-5 的配置问题相关，但此处为具体计算路径增量。

### A8 / P1：SPCD 本体接近但完整插入结构不等价（阻断错误的迁移等价结论）
`0c2fc36db252a4edf40fca1932ee93b61bbe9565:pointcloud_lab/subpatch.py` 的 `install_subpatch` 保留上游 decoder 的 `original_unpool`，只在最细层之后追加低秩残差；候选 `experiments/decoder/subpatch_decoding/model.py:118-121` 将图像编码器及各层 `proj_image_feat` 替换为 Identity、采用纯点反池化，最后才追加残差。README 已披露注入位置不同，但未清楚说明原有多层视觉注入被移除；候选还在无 `lab_depth` 时用坐标范数模拟深度，不能作为真实相机深度。两个版本均无历史服务器训练回执。建议把候选明确标为仅模拟原型，不称与旧整网等价；保存原入口及依赖，若今后恢复先定义预期模型和真实数据契约，不在本审计中重设网络。`patch_geometry` 和 `SubpatchResidual` 局部对照通过不推导全模型等价。

## 其他机制抽查与界限

- **F0**：`9c08646:pointcloud_lab/validity.py` 与候选 `experiments/invalid_visual_feature_isolation/real_model.py` 比较 isolated（0/1/3 有效行）及 valid_both（1/3）解码器局部模拟：输出及投影参数梯度一致；单行 BN 使用 running stats。老版另有路由、点门和缺失 token 分支，此抽样未覆盖；池化及真实上游训练/推理未重跑。
- **语义槽**：`0c2fc36:pointcloud_lab/local_slots.py` 与候选 `experiments/decoder/semantic_slots/model.py`，同参数下 pointwise/grid/ancestor 三臂输出、辅助正则和输入梯度匹配（8 点模拟）；新接口将属性访问改为映射访问、ancestor 显式检查序列化字段。未覆盖完整上游模型/损失与 16k 分块边界，不视作训练过。
- **区域视觉**：`9c08646:pointcloud_lab/region_correspondence.py` 的四种模块与候选模块在同参数 CPU 样本输出一致；调用方不等价：候选 `regional_visual_fusion/README.md` 已说明旧版只给可见点加残差、有 affinity_aux，原型全点相加且无辅助组，不把旧分数关联原型。无真实模型检查。
- **F2**：局部 `residual_logits` 双臂同输入匹配；`isolated` 对 geometry detach，两个臂可见点 point_logits 都 detach。未证明完整损失和模型梯度一致。
- **图像频率、多层视觉、AnchorUp/FreqFusion/AnyUp**：候选 `pointcloud_lab/image_branch.py` 与实验副本有官方源码/权重入口及代理实现；56 项 CPU 守卫覆盖部分候选副本和共享模块，非作者代码、NATTEN/CARAFE、真实权重或多层 DINO 行为验证。AnchorUp 旧源码仅历史分支，不能把代理当作者结果。
- **VINO**：旧 `b98446e:pointcloud_lab/vino_fusion.py` 与候选 `experiments/fusion/vino_online_residual/model.py` 的残差核心均冻结编码器、零初始化投影、可见视角采样平均；候选 install 实际构造 `MockVisualEncoder`，真实权重入口缺失，未验证作者模型或空间融合，不以原型模拟数据解释原论文。
- **跨模态采样、相机布局**：见 A7；`camera_layout.py` 与测试只保留于 `bb47f391d0d59e12a7edb88500de66646e0b5a58` 等历史树，不表示候选已支持其多库路径。其他点几何、频率与上采样算子的 56 个测试是本地张量样本与模块一致性检查，不是完整实验等价证明。

### A9 / P1：FreqFusion 投影深度保护入口未迁入，不能以同族实现替代（阻断笼统等价声明）
`b98446ea3ee096bb32d92601c8fea989f3adbb84:pointcloud_lab/phase4_hooks.py:235-255` 对 `b3_freqfusion_projection_guard` 在上采样后用 `depth_boundary_gate(..., scale=2, suppress=True)` 限制作者频率残差；同提交 `pointcloud_lab/image_branch.py:473,512` 支持放大到 2 倍格、边界抑制权重和 `detail_gate`。候选 `pointcloud_lab/phase4_hooks.py:189` 仅接普通 control/official 两臂，`image_branch.py:473,509` 没有上述参数，实验副本也是该接口。可复现 CPU 夹具中，旧版 guard 产生 `(1,1,10,10)`，指定深度断层处为 0、远离处为 1；候选同参数直接 TypeError（见 `metric_behavior.py`）。这证明候选不能按旧接口执行保护臂，**不证明作者 FreqFusion 已训练或结果丢失**；原始候选在 r03 历史提交中仍可恢复。历史 `tests/test_r02_freqfusion.py` 为算子替身验证，不是 NATTEN/CARAFE/真实权重训练。应在迁移索引明确列出该保护臂及恢复所需 `phase4_hooks.py`、`image_branch.py` 和版本，标注未迁移/未实训；若以后要迁移，再进行作者算子与数据验证。与 Antigravity P1-5 的历史配置问题有关，是具体机制遗漏的补充。

## 整体结论

仍为 **存在重要阻断问题，暂不建议正式整合**。新增 A6–A9 优先于整理性工作；A7 的同名机制版本和 A8 的插入结构差异应先固定来源与使用边界，不要求在审计中发明新模型。历史回执 95 条已逐项定位和字段比对，但真实代码、服务器权重及部分训练日志不可由现有仓库补足；没有完整 GPU/作者依赖/真实数据实验，不应声称完整复现或全部模型行为已验证。

原始回执独立对账补充：全 `records/server_uploads/**/jobs/*.json` 中 completed train 共 106 个文件，去重后恰为 95 键；与总账 95 键双向差集均为 0。95 份逐条比较 `id/kind/status/run_id/method` 共 475 字段，差异为 0。
