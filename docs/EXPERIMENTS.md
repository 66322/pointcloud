> **逐项追溯入口**：[95 项训练、源码与评测依赖清单](audits/cleanup_20261216/CODEX_TRAINING_TRACE_95_20261216.csv)；[来源分组与缺证](audits/cleanup_20261216/EVIDENCE_GAPS.md)。冻结快照不是 dirty 工作区及上游实际文件的充分证明。

# EXPERIMENTS — 科研实验总表

> [按批次去重的 288 项评测](../records/analyses/evaluation_evidence_20261214.csv) · [训练长度与作者曲线](RESEARCH_PLAN.md#full-evidence) · [四支完整训练设计](EXPERIMENT_PROPOSALS.md)。本表只计项目实跑。
> [main 旧归档](https://github.com/66322/pointcloud/tree/5e0092fdf52940ffcc8e6f259947505d29c5ddf2/records)与[本分支 12 月 13 日服务器提交](https://github.com/66322/pointcloud/commit/55339d462db591d3aaa3e14c749a7c14729fb07c)合并统计，
> 机器汇总见 `records/analyses/all_job_receipts.csv`（逐任务）与
> [本批最终进度](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/progress.json)。原 `redesign_202612_queue_inventory.json` 为早期记录。
> 截至 2026 年 12 月 13 日 22:06（北京时间），含 574 份任务文件，按批次和 ID 去重为 535 项。加上 11 月补充共 288 条评测，273 条有逐类数据。详见[场景与逐点复盘](RESEARCH_PLAN.md#evidence-1213)。

[历史结果与代码差异](RESEARCH_PLAN.md) · [前次归档的 234 项评测明细](../records/analyses/four_branch_evidence_20261212.csv)。筛选 `分组=overall` 查看每项成绩。历史分析第 10–23 节复盘实际执行版本、支持范围、负结果和下一步。分组行不可加总为实验数。

## december_full_01（2026-12-18 新证据）

D0 和 F0 masked_max_valid_rows 均完成 50 轮训练，最佳训练期验证 mIoU 分别为 82.1094（epoch 42）和 81.6657（epoch 43）；原批次两项终评中断，12 月 21 日归档的核心批次补齐了相同权重的三条件单次原始点终评（见下一节）。5 项几何任务调度完成，但 timesync 实际无补偿样本。此前 574 份回执和 95 项训练的历史统计截至 12 月 13 日，不含本批，未重新合计。[实验过程、逐类结果、场景配对与限制](../records/analyses/december_full_01_evidence_analysis_20261218.md)。

## 20261218_core（2026-12-21 新证据）

| 主题 | 实跑协议与对照 | 状态与结果 |
|---|---|---|
| 点云 P0′ 对完整模型 | 随机初始化、50 轮、batch 12、seed 28024989；单次原始点为主，十 TTA 补充 | P0′ 50 轮完成，最佳第 45 轮，训练期验证 78.2045%；单次 78.4536%、十 TTA 80.0176%。完整模型未完成首步（优化器学习率核验失败），终评阻塞。 |
| RGB 原块对 semantic_detail | 50 轮、batch 12、seed 24549500、冻结同指纹 DINOv2，前视稀疏投影点指标 | 原块补跑与组合组均完成，最佳第 22 轮，稀疏 mIoU 59.9990→61.9937，+1.9947 pp；逐轮 50/50 正收益、15/16 类改善。需等容量不分频对照判断频带独立贡献。 |
| D0/F0 视觉隔离 | 复用历史各 50 轮最佳权重，6019 帧、原始点、TTA1；F0 包含越界过滤修订 | clean 82.4053/81.9041；only_front 50.7669/46.8727；none 40.4011/34.1054。缺图下 F0 额外退化；前视外降幅显著。 |
| 局部匹配 | 原计划 40 轮局部匹配 | 模型初始化缓存失败，评测阻塞，无有效学习结果。 |

[分析、逐类、分层与 150 场景配对](../records/analyses/core_batch_observation_20261221.md) · [原始快照](../records/server_uploads/20261218_core/20261221_022518_419395_UTC/)。新增 3 次完整训练与 10 条终评条件记录（D0/F0 6、点云 2、RGB 2）。以上新批次与 december_full_01 历史训练另列，12 月 13 日统计保持历史口径。候选结论待独立复检。

## 0. 统计口径（不能相加）

| 口径 | 数量 | 含义 |
|---|---|---|
| 设计登记 | 249 | 历史 `EXPERIMENT_REGISTRY` 设计条目（含仅设计/仅配置/组合行），归档 `records/analyses/experiment_registry_249.csv` |
| Phase 4 队列 | 695 | 历史批量执行队列规划（大量未执行） |
| December 恢复计划 | 184 | 用户在服务器侧统计的恢复队列；仓库无该清单文件（§7） |
| December 实际注册队列 | 129 | `runs/redesign_simple_20261210_024032/queue.json`（§3） |
| **服务器上传回执** | **574 份** | 535 个不同批次与任务组合，39 份属于重复或更新 |
| **已知真实完成（去重）** | 训练 **95**（点骨干随机 24 / 已有权重继续 71）· 评测 **271** · 诊断 **61** | 另有 blocked 101、failed 4、reused 3 |
| **本批新增** | 训练 23，评测 54 | 相对 12 月 11 日归档，已计入上一行。终端回传的 73 项与服务器逐项相符，271 + 17 = 288 |
| **额外归档** | 11 月评测 **17** · 已撤回 1 份标签诊断 · 失败训练记录 2 组 | 另有 12 月两项跨库 CPU 几何检查，均不与上方重复。既有 DITR 82.48 单列 |

**去重规则**：一个权重 = 一次独立训练；同权重多条件评测 = 多个评测结果；
同一 run_id + job_id 的重复上传只计一次；复用历史权重不算新训练。

## 1. 论文复现（长期资产）

| 项 | PTv3 | DITR |
|---|---|---|
| 目的 | 纯点基线。与融合模型比较时需标注输入差异 | 作者权重复评及同权重推理参照。微调实验另找同组对照 |
| 代码 | Pointcept v1.5.1 @ `72a7993`（服务器兼容 `f3dc35d`） | DITR @ `f66d1da` |
| 训练 | 全局 batch 12（单卡×12 适配）、50 轮、seed 28024989、官方 LR/调度/AMP | D0 自训 50 轮（单卡适配），作者权重复评另计；10 TTA 终评未完成；单次三条件终评已于核心批次补齐 |
| 初始化 | 随机 | 作者权重 `model_best_compat.pth` |
| 评测 | 官方 10 TTA（五尺度×原/翻） | 作者配置全验证 |
| 结果 | 作者权重复评 **80.31**；自训训练期普通验证 **78.17**；自训最佳权重 10 TTA **80.62**（mAcc 86.63 / OA 94.73） | 作者权重复评 **82.48**（mAcc 90.03 / OA 94.63） |
| 差值 | 自训 10 TTA 比作者权重复评 **+0.31 pp**，比论文验证 80.40 高 0.22，比作者模型库 80.30 高 0.32 个百分点 | **−0.62 pp 未解释**（开放问题） |
| 状态 | 已完成（十 TTA 回执已存在） | 已完成（权重复评） |
| 记录 | `reproduction/ptv3/README.md`；回执 `continuous_r01_window/20261206_073559_253797_UTC/jobs/PTV3-OFFICIAL-NUSCENES__scratch.json` | `reproduction/ditr/README.md`；`records/experiments/view_assignment_fullval_20261101_r02/` |
| 权重 | 作者 `e2774d2f…`；自训 `48a47d12…`；[自训实际路径及终评对应关系](../reproduction/ptv3/README.md#自训权重定位) | `model_best_compat.pth`（约 1.7 GB） |

**阶段成绩缺口**：PTv3 50 轮训练的第 2/6/10/20 轮验证成绩在已上传回执中**没有留存证据**；
历史训练日志可能仍在服务器的 `__train` 任务目录，属"尚未取得证据"，
不是"确定不存在"。按新规则不为此重训 50 轮。

### 先找同一组的对照

| 要判断的改动 | 支持该比较的已知记录 | 不能直接推出的结论 |
|---|---|---|
| P1 局部中心化 | [同批原始组训练](../records/server_uploads/redesign_simple_20261210_024032/20261211_070203_087007_UTC/jobs/REDESIGN-P1-LOCAL-STRUCTURE__b9_fresh_lidar_train.json) 73.906。中心化对等容量逐点为 74.223 − 74.281 = −0.058 | 对原始组有增益不能说明中心化起效。后两组已按 §6 核对为随机初始化；与原始组比较仍需保持协议及执行证据边界 |
| 同名纯点模型 | [B33 原始组](../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/EXP-R02-B33-PTV3__b9_fresh_lidar_train.json) 两轮 62.994 与 P1 十轮 73.906 的任务名尾部相同 | 两次独立训练，不能拼为学习曲线，均不能代表 PTv3 官方 50 轮中的一次验证 |
| F0 视觉隔离 | 隔离组对原赋值组，正常 +0.506。两者都用了有效最大池化 | 赋值方式与投影行同时变化，不能分配给单一因素 |
| M1 增强和一致性 | 仅增强对原图，模糊下 +0.911。加一致性对仅增强，模糊下 +0.245 | 两个增量对应不同问题。若量专项保护，还要扣除各自的正常增量 |
| F2 截断梯度 | 同一设计的联合组对阻断组。正常 79.772 对 79.499 | 不能用 F0 的分数证明 F2 梯度有效 |
| B1 高分辨率与 L2 偏移 | 旧筛选参照 82.23，L2 四级混合训练参照 82.320。偏移本身在旧后融合内对中心采样看 | 两个 control 不互换。B1 对旧参照只作跨协议线索 |

差值单位为 mIoU 百分点，采用原始值计算再舍入。查[按批次和任务登记的回执](../records/analyses/all_job_receipts.csv)与[终端补充](../records/analyses/redesign_20261213_reported.csv)。**已经跑过、是否与设计一致、能支持哪项结论**分别判断。论文比较看[复现总表](REPRODUCTION.md)。

## 2. 科研方案（按方向，含真实结果）

### 2.1 12 月 redesign 方案（含 12 月 13 日用户回传）

| 方案 | 目的 | 方法 | 对照 | 设置 | 初始化 | 结果（默认 clean / only_front / none，实跑 6019 帧，一组评测变换。M1 第三列为 blur，P1 为纯点） |
|---|---|---|---|---|---|---|
| 视觉有效性隔离 `experiments/invalid_visual_feature_isolation/` | 无效投影点的视觉特征是否污染融合 | 均用有效池化，比较赋值与投影行处理 | `valid_both` | 6 ep、batch 6、seed 20261101、**lr 0.0002**、block 0.1、`random_one` | DITR 完整权重 | 对照 81.108/74.044/72.469；实验 **81.613/74.171/72.789**（+0.51/+0.13/+0.32 pp） |
| 外观一致性 `experiments/appearance_consistency_under_blur/`（结果保留在回执） | 图像退化下保持外观一致 | 干净训练 / 模糊暴露 / 暴露加一致性 | 增强对原图，一致性对 exposed | 6 ep、batch 6、seed 20261101、**lr 0.0002** | DITR 完整权重 | exposed 82.477/52.039/79.869(blur)；clean 82.650/48.895/78.959；consistency **82.801/52.106/80.114**；`clean_shift_p4` 3 项未启动。模糊增量 +0.245 低于配置 +0.3，未达到后续评测门槛，见 §3.1 |
| 视觉投票 `experiments/visual_vote_aggregation/` | 同一块多点重复投票是否有害 | 逐点 / 按帧、相机、块去重 | point_votes | 10 ep、batch 6、lr 0.0002 | DITR 完整权重 | point_votes 82.511/48.436/36.656，patch_votes 82.571/48.381/36.208。正常收益小，缺图下降 |
| 纯点局部结构 `experiments/point/local_structure_residual/` | 局部中心化有无额外收益 | 逐点 / 帧内体素中心化残差 | 原始及等容量逐点 | 10 ep、batch 6、seed 20261101、lr 0.002 | 实跑均为 PTv3 随机初始化 | 原始 73.906、逐点 74.281、中心化 74.223。中心化比逐点低 0.058 |
| 残差梯度隔离 `experiments/residual_head_gradient_isolation/` | 视觉残差的梯度是否应传回点特征 | 联合 / 隔离 | joint | 10 ep、batch 6、lr 0.002、随机单路 | 点骨干随机、DINOv2-L 预训练（实跑） | joint 79.772/74.926/74.121，isolated 79.499/74.785/74.062。暂保留联合训练 |
| 区域融合 [旧版与原型区别](../experiments/fusion/regional_visual_fusion/) | 邻域视觉上下文是否比逐点图像特征更好 | 语义、细节、均值、亲和度、辅助监督 | 逐步与前一项比 | 实跑 2 ep、batch 6、lr 0.002 | 点骨干随机、DINOv2-L 预训练（实跑） | 语义 74.876/56.012/52.782，加细节 75.648/53.310/49.158。均值与亲和度均未超过加细节组。五组 15 项见[历史分析第 22 节](RESEARCH_PLAN.md) |

P1 原始组大摘要在 12 月 11 日曾被略过，[12 月 13 日回执](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/REDESIGN-P1-LOCAL-STRUCTURE__b9_fresh_lidar_point_only.json)已取得原始分数、16 类 IoU、固定分组及场景混淆矩阵。



### 2.2 历史已完成方案（Phase 4 / L1 / L2 / R02 / STAGE2）

| 线 | 做了什么 | 代表结果（完整评测与小样本诊断分开） |
|---|---|---|
| DITR 预训练诊断（每个评价子集 24 帧） | 注入位置 0–3、逐层丢注入、中心/类别擦除与纹理替换、相机数 0/1/3/6 | 仅保留第 0–3 个注入点（执行序）：74.07→54.27→35.85→36.29；`identity_aug` 80.51；6 相机 80.49；none 31.89 |
| 相机数 / 相机丢弃（2026-12-02 两批） | `control` / `camera_dropout` / `camera_dropout_half` / `whole` / `uniform` / `mean` / `bilinear` / `center_select` / `gate` / `local_attention` | clean 82.23–82.70；camera_3 60.50–77.34；camera_1 48.66–74.62；camera_0 36.37–73.29 |
| 投影偏移（2026-12-02） | `pixel_shift_x` 下的 control / bilinear / local_attention | 82.038 / **82.189** / 82.081（bilinear +0.15 pp） |
| L2 质量与缺图（非 R03 结果） | `p_asym` 多条件（blur/dark/sparse/only_*/triple_*） | clean 79.25；none 67.36；blur 77.59 |
| L2 对应与先验（非 R04 结果） | `p_center`、`p_geom`、`p_offset`、`p_oneway`、`p_distill`、`p_imgdepth`、`p_prior`、`p_reject` + 偏移/降质条件 | clean：p_geom 78.71、p_imgdepth 78.76、p_offset 78.39、p_center 77.38；tx_020：p_geom 78.16 |
| 纯点 B33/B34 与多模态 STAGE2 A/B | `b9_fresh_lidar`、`autonomy_a_fresh`、`autonomy_b_shared` 等 | b9_fresh_lidar 旧短训回执见 `records/analyses`；autonomy_a_fresh clean 79.43；autonomy_b_shared 74.06 |
| 自主多模态（2026-12-06） | `autonomy_c_prop_off/fixed/reliable` 三臂 × 3 条件 | clean 70.41/70.50/70.92；none 63.74/63.61/63.79 |
| B 系列筛选（2026-12-07/09） | B1 输入/局部高分辨、B2 多层、B3 深度细节，另有 R02 频率融合对照、B4 LoRA/全微调/adapter、B7 几何编码、B9 编解码残差与逐层丢弃、B15 证据融合 | 历史 screen control 82.23（非 L2 混合训练 82.32）；b1_input_518 **82.85**；b1_local_hires_control 82.53；b9_decoder_residual_matched 82.39；b3_geometry_depth_detail 82.44；b15 组 69.6–69.8 |
| 恢复批（2026-12-02/07） | `EXP-L-RECOVERY` medium/screen 若干、`valid_both`/`valid_pool` 训练失败 | 失败 4 条（两条诊断涉及 legacy CSR，另两条训练的根因待查），已记录不隐藏 |
| 论文复现 | PTv3 作者权重与自训 10 TTA | 80.31 / **80.62** |

## 3. 12 月队列的终端与服务器证据

### 3.1　12 月 13 日回传与服务器上传

**以[服务器目录](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/)为准。** 22:06（北京时间）采集 110 个新建或内容更新的任务文件，另 19 项引用本批旧文件。新增 23 次训练与 54 条评测，另 33 份替换旧摘要计数。所有 129 项有对应来源。按[训练曲线](../records/analyses/redesign_20261213_epochs.csv)、[73 项评测](../records/analyses/redesign_20261213_evaluations.csv)、[配对差值](../records/analyses/redesign_20261213_comparisons.csv)查看。

[73 项评测明细](../records/analyses/redesign_20261213_reported.csv)逐行保留原始 mIoU、同条件参照、差值和原队列登记的训练依赖。[终端记录](../records/experiments/redesign_simple_20261210_024032/20261213_terminal.txt)中的查询读取 `runs/redesign_simple_20261210_024032/queue.json`，只打印任务计数、运行项和已完成评测的 `summary.json` 中的 `miou_pct`。回传日期不代表实际结束日期。

| 来源 | 完成 | 运行 | 等待 | 阻塞 | 复用 | 已有分数的评测 |
|---|---:|---:|---:|---:|---:|---:|
| 12 月 11 日 [main 归档](../records/server_uploads/redesign_simple_20261210_024032/20261211_070203_087007_UTC/progress.json) | 26 | 2 | 75 | 23 | 3 | 19 |
| 12 月 12 日终端 | 68 | 2 | 33 | 23 | 3 | 47 |
| 12 月 13 日终端 | 103 | 0 | 0 | 23 | 3 | 73 |

**怎样计数**　上次的 47 条原值全部相同。新增 26 条中，协方差 2 条、像素细化 3 条、解码路由 6 条、区域融合 15 条。按批次和任务名去重，234 + 73 − 19 = 288 条评测。73 条在旧队列中对应 30 个不同训练依赖。后补文件确认 103 项完成包含 30 项训练和 73 项评测。该队列没有运行项，不能推断两张卡空闲。

**23 项阻塞的来源**　[逐项原因与依赖](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/blocked.json)已核对。没有任务标为 failed。

| 数量 | 队列原因 | 对应任务及影响 |
|---:|---|---|
| 7 | `Historical parent lacks verified reuse` | B33 绝对与相对编码、C33 网格、B3 配对对照、R03 的 `p_asym` 和 `p_offset`、R04 的 `p_center`。要求沿用历史训练，调度器未确认可复用 |
| 13 | `A required training/validation job failed` | 上述 7 项分别关联 1、1、2、2、2、3、2 项评测。[依赖检查](https://github.com/66322/pointcloud/blob/9c08646c5c7102ab59e3ab9d1aca6c65ea59a636/pointcloud_lab/campaign.py#L110-L114)把上游失败与阻塞合并处理，[写入同一句提示](https://github.com/66322/pointcloud/blob/9c08646c5c7102ab59e3ab9d1aca6c65ea59a636/pointcloud_lab/campaign.py#L541-L543)。没有证据说明这 13 项实际启动后报错 |
| 3 | `Conditional follow-up deferred by registered paired thresholds` | M1 的三项 4 像素偏移评测。[原配置](https://github.com/66322/pointcloud/blob/9c08646c5c7102ab59e3ab9d1aca6c65ea59a636/configs/training/research_redesign_202612.json#L29-L35)要求一致性对仅增强的正常差值至少 −0.5、模糊差值至少 +0.3。实测 +0.3236、+0.2453，后一项低于要求 0.0547 个百分点 |

**先查复用的实际障碍。** [旧调度器](https://github.com/66322/pointcloud/blob/9c08646c5c7102ab59e3ab9d1aca6c65ea59a636/pointcloud_lab/core_pool.py#L130-L135)把以上历史训练指定为必须复用。[自动匹配](https://github.com/66322/pointcloud/blob/9c08646c5c7102ab59e3ab9d1aca6c65ea59a636/pointcloud_lab/phase4_campaign.py#L663-L697)检查投入预算和输入，还会比对[多份运行代码](https://github.com/66322/pointcloud/blob/9c08646c5c7102ab59e3ab9d1aca6c65ea59a636/pointcloud_lab/phase4_campaign.py#L560-L592)。旧批与当前的执行提交不同，不能只凭阻塞提示认定权重已丢失或训练有误。

按方法名称检索，7 项训练在旧批次中都有完成记录。前四项在 `continuous_r01_window`，后三项在 `phase4_full_20261130_r01` 的 L2。按方法与条件检索，13 项关联评测有 11 项历史候选，尚未找到 `p_offset` 与 `p_center` 的仅前视结果。核对方法实现、初始化、权重、视角与评测口径后再判定复用范围。仅凭同名不能补齐本批对照，暂不安排补跑。

**怎样使用新增结果**　[历史分析第 23 节](RESEARCH_PLAN.md#evidence-1213)列出训练来源、选模、配对区间和证据局限。无逐轮验证 mIoU 或逐步实测学习率。不能据旧批次证明重构版已可用。

### 3.2　12 月 12 日用户回传（历史快照）

`redesign_simple_20261210_024032` 共 129 个任务，完成 68、运行 2、等待 33、阻塞 23、复用 3。47 项已完成评测有分数。19 项与上一快照重合，其中 18 项完全相符，P1 基线由 73.91 补到 73.906029。其余 28 项是本批新增成绩。按旧队列依赖可对应 21 项训练，与总数相符，但终端没有逐项列出这些训练。不得按 68 次训练或 68 个独立实验计数。

[回传明细](../records/analyses/redesign_20261212_reported.csv)按用户终端输出转录，含 47 项评测及 2 项运行中任务。训练依赖、方法和条件按此前同一队列的 ID 对应。与 234 项历史明细合读时，按 run_id 和任务名去重共 262 条评测记录，不重复累加 19 项。新增记录只有 mIoU，未把它们写成 main 正式回执。此处记录 12 日当时的证据，13 日已用训练文件复核。

| 新增评测 | 数量 | 正常 / 横移 0.20 m / 仅前视，另有标注除外 |
|---|---:|---|
| D1 / P1 / F2 | 3 / 2 / 6 | 三组已能与各自对照比较，见 §2.1 |
| B34 / VISPROP | 1 / 6 | B34 纯点 63.597。传播关闭、固定、可靠的仅前视为 64.992 / 65.516 / 65.137，无图为 63.724 / 64.069 / 63.733 |
| R03 独立门控 | 2 | 79.263 / — / 69.281 |
| R03 米制偏移 | 3 | 78.256 / 77.844 / 68.722 |
| R04 固定协方差 | 3 | 78.287 / 77.890 / 68.721 |
| R04 逐点几何协方差 | 1 | 78.297 / 回传时 GPU 0 在跑 / 回传时 GPU 1 在跑 |
| R04 均匀像素细化 | 1 | 77.396 / — / — |

七项 R02 评测在旧的 `continuous_r01_window` 已有同名成绩。计算新旧差值只用于发现差异，不能据此推定重复训练或代码异常。详细比较见[研究路线第 20–21 节](RESEARCH_PLAN.md)。

### 3.3　12 月 11 日 main 归档的 progress.json

train 38 / eval 91；completed 26（**训练 7、评测 19**）、running 2、blocked 23、pending 75、reused 3（**训练 1、评测 2**）。

| 组 | train | eval | 合计 | 状态 |
|---|---:|---:|---:|---|
| REDESIGN-F0-ISOLATED | 2 | 6 | 8 | completed 8 |
| REDESIGN-M1-APPEARANCE | 3 | 12 | 15 | 12 completed；3 blocked（clean_shift_p4） |
| REDESIGN-D1-VOTES | 2 | 6 | 8 | point_votes 1+3 completed；patch_votes 1 running + 3 pending |
| REDESIGN-P1-LOCAL-STRUCTURE | 3 | 3 | 6 | b9_fresh_lidar 1+1 completed；pointwise running；lss pending |
| REDESIGN-F2-RESIDUAL | 2 | 6 | 8 | 全部 pending |
| CORE-REGION-FUSION | 5 | 15 | 20 | 全部 pending |
| 历史复用合计（R02 B3 3 / B33 4 / B34 2 / C33 6 / VISPROP 9；R03 GATE 6 / METRIC 8；R04 CALIB 8 / DECODER 9 / PIXEL 9） | 17 | 47 | 64 | C33 control reused 3；其余 blocked/pending |
| **合计** | **38** | **91** | **129** | — |

## 4. 历史总账（服务器上传 574 份 + records/experiments 回传）

### 4.1 服务器上传（13 个含任务回执的日期目录，3 个 run_id）

按各 run 最后一次 progress.json 统计，另有两次只上传进度的快照。下列数值包含尚未生成终态回执的任务。不同批次之间存在同名任务，882 个节点不能当作独立实验数。

| 历史队列 | 完成 | 失败 | 阻塞 | 运行 | 待执行 | 复用 | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| continuous_r01_window | 56 | 2 | 0 | 0 | 0 | 0 | 58 |
| phase4_full_20261130_r01 | 268 | 2 | 78 | 0 | 347 | 0 | 695 |
| redesign_simple_20261210_024032 | 103 | 0 | 23 | 0 | 0 | 3 | 129 |

以下为去重后的任务回执。95 条完成训练均有历史权重路径，94 条末轮和 1 条官方自训最佳。路径不代表服务器目前仍保留权重。

| 项 | 数量 |
|---|---|
| 回执文件 | 574（去重后 535。39 份为同一 run_id 和任务的其他版本） |
| 唯一 completed 训练 | **95**，点骨干随机 **24**，沿用已有权重 **71**。随机点骨干可同时加载预训练视觉编码器 |
| 唯一 completed 评测 | **271**，全部有 mIoU。4 条由[早期逐类补件](../records/analyses/continuous_r01_window_metrics_20261205_070649_791366_UTC.json)及 README 补齐，P1 由本次大摘要补齐（合计 5 条原缺 mIoU） |
| completed 诊断 | 61（CPU 22 / GPU 17 / diag_eval 22） |
| blocked / failed / reused | 101 / 4 / 3 |
| 训练失败 | `EXP-L-RECOVERY__screen_valid_both_train`、`screen_valid_pool_train`（两批重复上传合并为 2 个 job，根因未查实） |
| GPU 诊断失败 | 2（`STAGE1-DIAG-05` legacy CSR） |
| 断点恢复训练 | 上传回执中未见 resume 派发记录（0）；不能代表服务器上不存在恢复运行 |

### 4.2 records/experiments 回传（11 月及诊断，非新评测）

| 批次 | 内容 | 结果 |
|---|---|---|
| `finetune_stage1_20261101_r02` | 同预算微调 4 组（compat 权重初始化、2 ep、batch 6、lr 0.0002、block 0.1、seed 20261101） | control 82.20 / gate 82.21 / mean 82.47 / camera_dropout 82.04（仅回传 mIoU；mAcc/OA 缺失） |
| `multi_route_20261101_r01` | 计划 50 节点；复用 finetune_stage1 的四组（**不重复计数**），新增 9 组两轮 + 6 组十轮 + 27 次验证 | 新增 clean：center_select 82.46、center_weighted 82.42、bilinear 82.36、local_attention 82.21、valid_mask 82.06、local_average 81.86、whole_camera_dropout 82.41。2 组训练失败。缺相机 4/9 回传，原对照三路/一路/零路 60.79/49.20/36.80，逐路丢弃三路 73.13；十轮与 4px 偏移未回传 |
| `view_assignment_fullval_20261101_r02` | 不训练，原权重+6019 帧+原 TTA 的视图赋值对照 | mean 82.64 / mAcc 90.06；first 82.55 / 89.94（基线 82.48） |
| `coverage_overlap_range_pilot100_20261101` | 100 帧固定参考分区诊断 | **已撤回**。仅保留与标签无关的几何点数，视锥覆盖不等于物理可见。 |
| `het_d1_semanticstf_val_20261201` | SemanticSTF 250 帧单前视几何覆盖（CPU） | 7.91% / 8.80% / 9.62%（全点 / 原生有效 / 九共同类） |
| `het_p2_sk_native_frame08_20261201` | KITTI 08 首帧读取与投影核对（CPU） | 左前视覆盖 16.18% / 15.04% |

11 月补充为 4 + 7 + 4 + 2 = 17 项。上版漏了整组相机丢弃正常输入和四项缺相机成绩，本次按 [multi_route 原表](../records/experiments/multi_route_20261101_r01/comparison.csv) 补入分析索引。早期任务名为归档检索别名。与 12 月同名方法不同批，不能互填。

### 4.3 证据缺口

- `finetune_stage1` 的 mAcc/OA/逐类未回传；`multi_route` 的缺相机 4/9、十轮、4px 偏移未回传。
- [映射更正](../records/analyses/diagnostic_mapping_correction_20261101.md) 同时撤回 100 帧与全量离线重算的语义结果。原始标签 20 应忽略，旧程序将其计入 motorcycle。作者流程 82.48 仍有效。
- 12 月 13 日已补 30 次训练的[损失采样](../records/analyses/redesign_20261213_epochs.csv)。逐步实测 LR、逐轮验证未附，不能用调度参数或末轮成绩回填。

## 5. 仅有设计 / 尚未迁移

| 内容 | 现状 |
|---|---|
| AnchorUp（C33 / b1 网格） | 历史回执有（b1_grid_2x_linear clean 82.227、control 82.318）；本批 `b1_grid_2x_linear` blocked |
| PMM（`autonomy_c_pmm*`） | 旧分支实现，本工作区未迁移 |
| `camera_layout` | 旧分支模块，未迁移 |
| T1 训练适应曲线 | 历史版本 `9c08646` 有 20 轮同调度、2/5/10 轮存档的方案，比较 control / p_reject / p_imgdepth。未见完成回执 |
| R03/R04 方法 | 本批共 21 项评测。R03 门控 2、米制偏移 3，R04 协方差 6、像素细化 4、解码路由 6。详见 §3.1。L2 的 p 系列不能代填缺失对照 |
| Visual Placebo / 逐场景诊断 | 旧分支 `redesign.visual_placebo` / `scene_metrics`，未迁移 |
| 语义槽 / 子块解码 | 旧分支实现，未见服务器训练回执；当前有局部迁移的模拟原型，SPCD 整网结构不同 |
| VINO 在线残差 | 旧执行版在历史 `vino_fusion.py`；当前仅有 `experiments/fusion/vino_online_residual` 模拟原型，未完成真实验证 |
| 中间轮次评测 | 历史未留存证据（PTv3 阶段成绩同） |
| 官方 PTv3 执行器 | 历史提交 `9c08646`、`a08b953` 中可查；`pointcloud_lab/official_ptv3.py` 与 `official_ptv3_identity.py` 已回补候选，真实 GPU 与上游待验证 |
| B11/B26/B29 | 无实现 |
| B18 MoFe / B20 校准 / B32 层路由 / B16–B17 | 当前分支仅有部分机制或尚未接线。B34、B7、B15 的历史结果见 §2 |

## 6. P1 初始化更正（本轮）

原始执行版本 `9c08646`：

```python
LSS_METHODS = ("ptv3_redesign_pointwise", "ptv3_redesign_lss")
PURE_DETAIL_METHODS = frozenset({..., *LSS_METHODS})
FRESH_POINT_METHODS = frozenset({..., *PURE_DETAIL_METHODS})   # train.py 对 FRESH 不加载 DITR 权重
```

→ **P1 三组都是随机初始化**。早期迁移误把 FRESH 缩成只有 `b9_fresh_lidar`，导致另外两组被写成
"DITR 权重微调"，已在代码、配置、README、本表与提案中纠正。
服务器证据：`b9_fresh_lidar` provenance 为 `{"kind":"random","family":"ptv3","seed":20261101}`；
`pointwise` 和 `lss` 训练来源均确认点骨干为随机初始化，三组评测帧序和场景点集一致。

**该更正不需要新增实验。** 原始对逐点新增了残差头和坐标信息，逐点对中心化才是等容量的比较。

`9c08646` 的 `phase4_methods.py` 将 F2 和区域融合编入 `AUTONOMOUS_FUSED` 及 `FRESH_POINT_METHODS`。`train.py` 分别记录随机点骨干和预训练视觉编码器。两组实跑均确认点骨干随机初始化、视觉编码器载入 DINOv2-L，不能按完整 DITR 微调解释。

## 7. 口径差额与缺失证据

- **184 → 129**：仓库无 184 项清单，无法逐条对齐。可核对的结构事实：12 月 suite 8 个 stage 中
  3 个完全未注册（M0-Placebo、I1-Subpatch、P1-Semantic-Slots），历史复用组只注册 64/更多。
  需服务器只读导出恢复计划后回传。
- **5 条评测回执原缺 mIoU 已补齐**（`metric_source` 列注明来源）：4 条来自
  `records/experiments/continuous_r01_window/README.md`（62.99/63.25/62.89/63.04），
  1 条为 P1 `b9_fresh_lidar` 早期用户实测，现已有服务器逐类和场景原件。
- **PTv3 阶段成绩**：尚未取得历史日志证据，不宣称服务器上一定不存在。
- **P1 `pointwise`/`lss` 初始化**：已按 §6 更正为随机初始化（与 `b9_fresh_lidar` 同组），不再列为待确认；旧稿“待回执确认”已撤。

## 7.1 历史分支 r03/redesign 独有资产与 12-04 恢复实现

- r03/redesign 独有记录与分析已并入：`records/analyses/claude_review_20261205.md`、`phase4_l2_24h_20261204.md`、`phase4_research_20261209.md`、`core_research_catalog_20261206.csv`；`records/experiments/continuous_r01_window/{review_metrics_20261206.json,README.md}`；`records/experiments/phase4_full_20261130_r01/{receipts/recovery_20261206.reported.json,README.md}`；`records/analyses/experiment_code_coverage.csv`（r03 超集版）。**不重复计入**本表 574 回执/535 去重项/288 评测（多数为同一批回执的补充分析或旧快照）。
- 12-04 Claude 恢复的 5 文件实现已回补 main（`paired_bootstrap_scene_miou`/`paired_scene_scenes`/`p_offset_metric`/返回门修复，见 `tests/test_proposal.py`）；r03 的演进版（`p_offset_metric_local`、协方差、标定焦距等）与其余独有代码在归档标签，索引见 [archive/R03_REDESIGN_SOURCE_INDEX.md](archive/R03_REDESIGN_SOURCE_INDEX.md)。
- 12-11/12-13 实跑回执的 provenance 为 `9c08646`（redesign-impl）与 `lab_git=c0cdabe` dirty（差异未上传）；引用旧结果时保留原 SHA，不声称可由新 main 逐行复现。

## 8. 复用与计算开销（按 12 月 11 日快照）

[同名任务逐项清单](../records/analyses/reuse_20261211.csv) 用旧批次 completed 对齐 129 项快照。ID、方法和条件均相符的有 24 项，含已复用的 C33 三项、阻塞十项、待执行十一项。时间按每个任务的 ended_at 减 started_at 后求和，含启动开销和并行重叠，不等于整批经过时间。

- 12 月 11 日仍待执行的 B34 与 VISPROP 共四次训练、七次评测，在另一批已有记录，旧耗时合计 12.85 任务小时。12 月 12 日已收到本批七项分数，详见[历史分析第 21 节](RESEARCH_PLAN.md)。不要据旧清单再次排队。
- `a08b953` 到 `9c08646` 的 `configs/training/research_model_r02.json` 和 `phase5_autonomous_training.json` 一致，旧路径仍在，共享训练和评测代码有变化。旧成绩可作历史参照。作为严格对照前核对实际输入、初始化、调度、评测口径与文件可用性。不能仅凭同名自动标为复用或重排队。
- 旧 F0 两臂分别训练 3.97 / 4.02 小时，峰值分配 17.4 / 16.6 GiB。M1 三臂 4.12–4.39 小时、19.9–20.0 GiB。P1 纯点 3.12 小时、13.4 GiB。上述每个条件全验证 0.88–0.99 小时。PTv3 官方自训 18.47 小时、最佳十 TTA 6.88 小时。峰值取训练 summary 的 peak_allocated_bytes，不能代表整卡占用。

## 9. 已有结果能支持哪些判断

差值单位为 mIoU 百分点。按相同评测条件配对，分组来自 12 月 [回执](../records/server_uploads/redesign_simple_20261210_024032/20261211_070203_087007_UTC/jobs)。可见指正深度且位于视锥内，未做遮挡过滤。分组间类别构成不同，不能将差值相加或解释为显著性。

| 问题 | 观察 | 对后续研究的约束 |
|---|---|---|
| 提高图像分辨率是否值得 | 518×924 的 b1_input_518 为 82.85，历史 screen control 为 82.23。工程车 +3.73、自行车 +2.28、挂车 +1.49，汽车 −1.24。两轮训练 2.12 对 1.33 小时，全验证 1.22 对 0.88 小时 | 同初始化、帧序和预算，训练与测试分辨率一起变化，B1 运行目录有未提交变更。不能直接归因。优先核实缺失的交叉评测 |
| F0 隔离在什么地方有效 | 相对 valid_both，clean 卡车 +1.197、工程车 +2.212、挂车 +2.267，其他平地 −0.291、地形 −0.172、人行道 −0.067。固定全相机参考可见区 +0.445，未覆盖区 +0.728 | 收益不只在直接取图的点。赋值和解码同时变化，不能把全部收益归于某一个模块 |
| F0 是否专门改善远处或边界 | clean 三维距离 0–20 / 20–40 / ≥40 m 为 +0.542 / +0.904 / +1.071，语义边界 +0.310、内部 +0.584、小目标 +0.164。none 下 ≥40 m 为 −0.053 | 优先研究正常图像下远处证据的传递。不能宣称普遍提升远距或边界 |
| M1 哪一步带来收益 | blur 从 78.959 经暴露到 79.869，再经一致性到 80.114。后一步仅 +0.245，≥40 m 反降 0.129。clean 对应 82.650 / 82.477 / 82.801 | 暴露贡献较大。偏移评测仍阻塞，不能宣称对几何错位有效 |
| 局部对应是否胜过原有融合 | 历史 paired_mixed_14_2ep 中 control 82.320，center / offset / geom / imgdepth 为 77.377 / 78.392 / 78.711 / 78.756。六个共同条件中 offset 相对 center +1.015 至 +1.557，加入图像深度相对 geom 只增 0.003 至 0.091 | 组内改进仍落后同预算 control。不要替换整条强基线路径。p_distill 在十个共同条件均落后 p_prior，暂缓扩展 |
| 掉相机训练能否无代价改善 | 既有十轮均匀丢弃相对其对照，固定零路 +36.017，clean −0.55 | 必须同时报完整和缺图结果。旧两轮纯点 62.99、十轮 73.91 与官方 50 轮十 TTA 80.62 各自比较 |

### 9.1 对应实验同时改了融合位置

按执行快照 `5154324` 的 `training_models.install_treatment` 中，L2 control 保留四层图像投影。`proposal_model.install_proposal` 会冻结这四层，改用纯点上采样，再用新模块做末端融合。故 p 系列相对 control 的差值同时包含结构与适应预算影响。不同目录中的 dec0 也有两种含义，B9 任务编码按执行顺序，编号 0 对应作者模型 dec3。见[研究路线](RESEARCH_PLAN.md)。

### 9.2 查找实验时以 main 的原始记录为准

本次按远端 main 的两个记录目录核对。215 项项目内评测的训练配置、方法、加载路径均与对应训练回执匹配，另两项官方 PTv3 单独按权重摘要区分。执行快照来自 `source_snapshot.source_git`。工作目录的 `lab_git` 以及上传日期不能代替该字段。上游改动未完全归档，不能据此宣称所有操作都符合设计。71 个训练记录用通用文字描述 TTA。实际 215 项评测的 test_aug_count 均为 1，其中 48 项显式单增强，167 项沿用原配置。

| 历史说法 | 读取执行版本后的判断 |
|---|---|
| 仅留最细层 81.59 | `5154324` 按模块注册顺序枚举。第 0 个是 dec3，名义 40 cm。另一端 dec0 为 79.04。原设计稿层次解读反了 |
| 原设计 F0 的均值、M1 的完整质量通道、D1 的独立池化域、P1 的语义槽已验证 | `9c08646` 对应的是有效最大池化上的隔离、局部高斯模糊一致性、逐点与逐图像块计票、局部中心化。后两项 12 月 12 日收到两组比较分数，未验证最初设计的其他机制 |
| L2 稀疏化让基线提升 | 从 clean 的 sparse_support 读取相同点集，82.521 → 82.349，下降 0.172。稀疏输入删掉了 6,402,595 个标注点 |
| 传播普遍有益 | `a08b953` 的可靠传播模型在同权重下六路净改错 15,294 个点，单前视净改对 37,656 个。点数净变化不能替代 mIoU |
| 只要标记 blocked 就是方法失败 | 条件评测未启动、缺前置项、训练首步非有限、测出负收益、标签映射错误撤回，五类需要分开记录 |

## 10. 延续研究时如何记一条结果

在已有方案处补一条即可。记录**研究问题、直接对照及批次、实际改动及设置来源、训练和评测口径、两端成绩、结论与局限、权重及回执**。按实跑值写，和原设计有出入的地方并列说明。没有成绩的任务写清未执行、失败或缺回执。

例如 M1 问的是“已做模糊增强后，再加一致性有什么用”。直接对照是同批仅增强组。六轮末轮权重在同一模糊下由 79.869 到 80.114，正常由 82.477 到 82.801。两者绝对分均升，模糊条件没有显示额外保护。详见[逐条件差值](../records/analyses/paired_condition_effects_20261212.csv)。仅用 80.114 减去干净训练结果，会把增强的作用合并进去。

## 11. 待审核方案

执行设计见[下一批实验方案](EXPERIMENT_PROPOSALS.md)，扩展方向见[四分支研究讨论稿](FOUR_BRANCH_RESEARCH.md)。[早期分析](RESEARCH_PLAN.md)供核对历史依据。[条件对照明细](../records/analyses/paired_condition_effects_20261212.csv)取自已有 48 份回执，分别列出正常与扰动下的绝对分、方法增量和两次增量之差。144 行包含重复分组和方向均值，不增加已有实验数。新方案未审核前不实现、不启动。
