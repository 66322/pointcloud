# 完整路线与实际执行矩阵

> **第三阶段科研深化映射（2026-11-30）**：下述现有路线与 `B1–B25` 拓展方案的统一六阶段实验映射、功能去重及双卡 DAG 执行顺序，详见 [三分支方案库与去重原则](research/literature_202611/13_branch_and_fusion_solutions.md) 与 [统一六阶段实验体系](research/literature_202611/15_unified_experiment_system_and_plan.md)。本表保留既有状态，不覆盖历史记录。

## 2026-11-29 统一实验盘点与合跑规划

用户要求基础融合/正常分割精度和开题三项研究一起规划执行。以下是新增的统一分类索引，不改旧 run_id，不删除历史。状态依据是仓库回执而非服务器实时查询；先复用匹配完成项，待确认项不直接重跑。所有初期配置一个共同 seed=20261101，GPU0/1 单活动控制器，每卡一个独立任务。训练时间不设硬上限。

### 已有与待补的实验

| 分类 | 方法/条件 | 已有证据及待办 |
|---|---|---|
| B 基线 | 原权重 DITR、原权重 mean、first | clean 82.48/82.64/82.55；完成，不重复完整验证 |
| F 基础融合 | 两轮 control、gate、mean、center_select、center_weighted、bilinear、local_average、local_attention、valid_mask | 已有 clean，见总表；两轮不等于收敛 |
| F 有效性 | valid_pool、valid_both | 原首次 loss 非有限，修补已在 CPU 测试，CUDA 未验证；查是否已修复重跑，否则独立新批次补两轮及 clean，各两项 |
| A 像素错位 | 两轮 control/bilinear/local_attention，+4px | 三项最终分数未回传；优先用已有权重评测，非物理外参 |
| M 缺失短训 | control 固定3/1/0路，camera_dropout固定3路 | 已有60.79/49.20/36.80和73.13；不重跑 |
| M 缺失短训待补 | camera_dropout固定1/0路、whole_camera_dropout固定3/1/0路 | 五项最终分数未回传，先核对实际产物 |
| F/M 十轮 | control、mean、camera_dropout、whole_camera_dropout、camera_dropout_half、uniform_camera_dropout | 当前合跑入口 6训21评上限，包含默认2训2评和资源首批5训20评，不叠加计数 |
| F 十轮旧计划余项 | gate、center_select、local_attention、valid_both | 各一训一 clean 评；valid_both 先完成修复后两轮检查。需核对已有中等预算产物；不因早期小收益擅自取消 |
| A 对应筛查 | control、p_center、p_offset，clean及±3° | 现有独立入口3训9评，两轮，50% clean/各25%±3°；不同训练分布，不复用正常融合 control |
| M CPU 诊断 | 历史新增覆盖，triple_a 的瞬时/持续掉线 | 已有 view_coverage.py，合成测试通过，真实全量覆盖待核验；不等于时序模型 |

上述十轮目标去重后共10种方法，最多10训25评（十个clean，原五组各3个缺失条件），其中当前6训21评有配置、余四组需要与旧队列协调，valid_both有前置依赖。两轮历史补项最多2训10评（2个修复方法clean、3个+4px、5个缺失）；均为尚未确认完成的上限。已有对照权重缺失时另行记录补训，不能凭 GitHub 分数当成服务器权重存在。

### 已有开题原型：建议第二批统一混合协议筛查（尚未建立本轮完整配置）

共同建议预算为两轮、单种子、同一 mixed 分布（现有 proposal_data.py：50% clean，15%外参扰动，15%质量退化，20%随机相机缺失）。这是额外的配对矩阵，独立于 alignment-only 和 clean-only；不要合并不同协议的 control。所有14个注册方法一次训练、一次clean评价。

| 研究归属 | 方法 | 直接对照与解释 |
|---|---|---|
| B | control、p_lidar | 原融合结构、图像独立点云原型（非作者独立训练 PTv3 权重） |
| A | p_center、p_offset、p_geom、p_imgdepth、p_reject | 中心→候选→几何→图像深度→拒配逐步比较；原 control 用于整体结构对照 |
| Q | p_oneway、p_shared、p_blind、p_asym | 单向/双向、共享/独立权重、质量线索开关；现有门值不等于显式互补价值监督 |
| M | p_neighbor、p_prior、p_distill | 邻相机、局部点云先验、全视图自蒸馏；p_neighbor 的主视角限制混入恢复输入的收益 |

建议评测分组（待生成配置并做预览，不是已排队任务）：

- A：control、p_center、p_offset、p_geom、p_imgdepth、p_reject × yaw_m1、yaw_p1、yaw_m3、yaw_p3、tx_020（30评）。
- Q：control、p_reject、p_oneway、p_shared、p_blind、p_asym × dark、blur、sparse、dark_sparse（24评）。稀疏对比用相同保留点。
- M：control、p_asym、p_neighbor、p_prior、p_distill × triple_a、triple_b、六个only_*、none（45评）。p_lidar clean 作为相同协议纯点云原型参考，不为相机开关重复无图像模型评价。
- 合计14训113评（含14个clean），全部为新计划上限，不宣称已启动。旧固定索引缺失和新命名相机条件分别记录。完整14模型历史三种子矩阵不直接恢复。

### 未完整实现、必须保留的研究问题

| 分类 | 候选/具体对照 | 前置条件 |
|---|---|---|
| F 基础融合 | 随机单视图/均值/质量top-1/top-K学习聚合；原注入/最细层双线性N08/多级融合；图像语义与细节/分辨率；点云结构和分割头优化 | 先定位现有方法收益与失败点，等预算对照；N08不能用全层bilinear替代；后续教师版本及独立PTv3参照需适配 |
| A 可靠对应 | 固定多候选vs学习偏移、几何/语义独立消融、真实遮挡/时间偏差、局部vs全局纠偏、困难区域高分辨率 | 当前p_offset等是原型，不把五锚点当完整多尺度特征金字塔；视锥不是真实可见性 |
| Q 质量与互补 | 参数匹配普通门、r-only/u-only/r+u、双向drop/keep实际分割收益监督、不同退化强度 | 点云→图像消息须回到3D预测或有明确辅助目标；现有双门不证明学到价值；sigmoid(r*u)不能直接视为可关闭门 |
| M 视觉缺失 | 所有存活相机简单选取/均值vs新路由；过去帧新增覆盖与时序特征融合；纯点云后备、无教师vs蒸馏、选择性蒸馏 | 同一可用相机集合，避免主视角人为限制；先真实覆盖统计，再开发时序模型；仅使用过去帧作在线补偿 |
| J 综合 | 三研究模块组合/必要消融，正常精度与各压力条件，SemanticSTF共同9类真实天气，耗时/显存/参数量/逐类及可视化 | 选择有证据的模块，避免盲目全组合；当前SemanticSTF真实一帧接口测试不等于完整模型验证 |

正常输入 mIoU 与融合能力提升为独立研究主线，不只做退化/缺失。旧研究文档的更宽泛65配置构想与历史多种子安排不是本轮已实现队列；保留其方法候选，具体代码和公平协议需逐项核对。后续正式训练/更多种子仅对必要候选安排，不默认三种子。

### 执行顺序及记录

先盘点服务器旧 runs/ 的实际 queue/status/权重/summary，确认旧活动控制器，复用同协议完成节点。既有合跑配置和对应筛查可按 --after 串联，不能同时争用 GPU0/1；旧十轮余项、修复补项、混合14模型需要补统一入口/验证复用和依赖后再提交启动。当前复用代码仅对部分原生方法开放，不能保证跨所有旧批次自动去重，需要实际产物检查及后续队列实现。CPU覆盖诊断独立。结果按 AGENTS.md 归档、分析、更新总表和交接并提交 GitHub。此次仅盘点/规划，不改变训练代码、已保存运行快照或服务器状态。

## 2026-11-26 当前路线

| 研究路线 | 可执行入口或已有证据 | 状态 |
|---|---|---|
| 正常六路融合 | control / mean；旧 mean、center_select、gate 两轮成绩见总表 | 先做单种子十轮；可并入原四种 dropout |
| 对应误差 | 原 control、固定中心 p_center、局部候选 p_offset，比较 clean 和 ±3° | 独立两轮筛查，旧 +4px 任务仍按原条件解释 |
| 质量变化 | 原型 p_oneway / p_shared / p_asym / p_blind | 后续按单个问题配对；方向性互补收益需要单独的观测 |
| 相机缺失 | 历史固定三路的 dropout 对照；同帧全存活视角是可用信息的基线 | p_neighbor 对 p_asym 只反映主视角受限的内部变化。历史视觉证据先做几何统计，时序模型待实现 |
| 外部天气 | SemanticSTF 读取及原外部评价入口 | 候选确定后按共同类别报告 |

[当前计划](research/20261126_proposal_experiments.md) · [运行手册](PROPOSAL_RUNBOOK.md) · [旧矩阵快照](https://github.com/66322/pointcloud/tree/5a79e3cf2787c6beeb1e1a00b82c35d579ec140b)

**2026-11-08 开发新增。** [资源首批](RESOURCE_EXPERIMENT_RUNBOOK.md)
将 N000、M0、M1、M11、M2 映射为可执行方法。M11 为独立 p=0.5，
M2 为 k=0…6 均匀保留。五组均十轮、单种子，最多 25 个训练/评测节点。
共享解码帧缓存、资源采样和分段计时已接入口，状态为本地检查通过、服务器待执行。
valid_pool/both 的有限填充值修补尚待 CUDA 实测。
旧 bilinear 修改各级输入，N08 最细层改动继续列为待接入。

更新：2026-11-02。最新状态以用户回执为依据，最近带时间的完成事件14:15:23；随后确认camera_dropout单/零相机START。完整数值见[实验总表](EXPERIMENT_MASTER.md)，接手见[HANDOFF](HANDOFF.md)。旧四组和新多路线队列的代码快照分别独立。

## 状态含义

已完成=收到最终分数或状态；运行中=最后一次回执确认START/推进；排队=已有任务定义、尚无运行/最终回执；失败/阻断=执行失败或依赖失败；未实现=只有研究方案。后两种不填假分数，不用本地CPU测试替代H100实跑。

## 已执行和当前任务

| ID / 方法 | 需要验证什么 | 已收到的结果 | 仍需验证 |
|---|---|---|---|
| BASE | 已有DITR复现基准 | 82.48% mIoU | 沿用，不重跑 |
| VIEW-MEAN / FIRST | 原权重视图赋值/聚合 | 82.64 / 82.55%，均completed | 单次推理线索，逐类/OA待回传 |
| T-CTRL | 额外训练预算的对照 | 两轮82.20%，9371成功更新 | 十轮control，完整逐类/耗时 |
| T-GATE | 学习图像注入强度 | 两轮82.21%，+0.01pp | 十轮；不能当作r/u解耦 |
| T-MEAN | 重训适配多视图均值 | 两轮82.47%，+0.27pp | 更充分训练/必要重复，不当历史最佳提升 |
| T-CDROP | 逐相机丢弃的精度与鲁棒性 | clean82.04%；三路73.13 vs60.79，+12.34pp | 一路/零路在最近回执已启动 |
| A-SELECT | 中心质量选择/加权是否优于原选择/均值 | center_select82.46、center_weighted82.42 | 中心top-1十轮；质量只是中心几何代理 |
| A-MASK | 投影后无观测支路是否应零注入 | valid_mask82.06%，−0.14pp | 与成功修复后的pool/both对照；无效点仍参与原BN |
| A-POOL | 无效零向量是否压过有效负特征 | valid_pool首次loss非有限，训练失败 | 定位实现后新批次补跑 |
| A-MASKPOOL | mask与pool组合是否有效 | valid_both同样失败；clean和十轮均blocked | 修复后单项/组合比较，不记成无收益 |
| B-BILINEAR | nearest离散取样是否限制融合 | 两轮82.36%，+0.16pp | 配对4px压力评价 |
| B-LOCAL | 简单局部上下文/学习匹配是否有效 | local_average81.86、local_attention82.21 | 配对4px、注意力十轮、容量匹配；query当前是xyz/strength |
| D-ROBUST | 相同缺失条件下是否更稳健 | control3/1/0路60.79/49.20/36.80；dropout3路73.13 | 其余缺失条件及整组dropout，必要时更多子集/seed |
| D-ALLDROP | 整组缺失训练是否优于逐相机 | whole_camera_dropout clean82.41%，+0.21pp | 固定3/1/0路和十轮 |
| PAIR-PROJ | 对像素对应偏移是否更稳健 | control/bilinear/local_attention +4px已排队，尚无最终回执 | 与同条件control比较；不是SE(3) |
| ENG | 有序预取/冻结DINO缓存是否提升执行效率 | 新训练/评价可执行，已有真实日志 | 无独立等价性/加速倍数证据，不为测速重跑旧val |

## 11 月 2 日各路线的实现边界（后续进展见页首）

| 路线 | 应验证的问题 | 当前状态 |
|---|---|---|
| A-VIS | 深度/表面支持是否改善错误遮挡对应 | 未实现；视锥mask不等于真实可见性 |
| A-SET | 少量候选集合聚合是否优于中心代理/均值 | top-K集合注意力未实现；固定加权已经有结果 |
| B-GEOM | 几何约束能否减少跨表面误匹配 | 未实现；需普通local对照 |
| B-HIRES | 收益来自编码分辨率还是取样策略 | 后置，需相同像素/token预算 |
| C-R / C-U / C-RU | 可信度r、互补价值u及组合能否超过普通门控 | 未实现；必要时参数匹配，不能把gate替代它们 |
| D-DISTILL | 蒸馏是否超过简单dropout增强 | 未实现；无选择/选择性对照与两次前向成本要计入 |
| SE(3)扰动 | 是否改善物理外参误差鲁棒性 | 未实现；4px评价不能替代 |
| TEACHER / TRANSFER | 教师/数据域变化下是否保留收益 | 后置；当前不要求先下载第二数据集 |
| TEMPORAL | 历史扫描是否改善远距离稀疏点 | 未实现，当前仍只读取关键帧 |

## 已固定的较长预算与后续证据

六组十轮预先固定：control、gate、center_select、local_attention、valid_both、whole_camera_dropout。valid_both因短训失败阻断，其余最近完整快照pending；未收到十轮最终分数。只要求短训和正常验证成功，不按两轮分数临时取消。

| 部分 | 两轮/十轮协议 |
|---|---|
| 初始化 | 各组独立从同一原兼容checkpoint开始，重新创建AdamW/OneCycle |
| 更新部分 | PTv3编码器/解码器、图像投影和分类头；新增gate/local模块按方法训练 |
| 图像编码器 | DINOv2-L冻结并eval |
| 预算 | batch6，每轮4688步；两轮9376，十轮46880计划迭代；成功更新/AMP跳步另记 |
| 数据与随机性 | 同train划分、seed20261101、样本/增强/Mix3D协议；dropout独立RNG |
| 验证 | 最终checkpoint一次完整6019帧、原TTA，不逐轮挑best |
| 比较 | 两轮/十轮、clean/缺相机/4px分别用对应control |

最终需要少量候选的充分训练、必要消融和独立训练seed，以及适用的更多缺失子集/泛化验证。6019帧不是6019次独立训练重复。记录包括负结果、失败与重启，完整证据不能只保留最高分。
