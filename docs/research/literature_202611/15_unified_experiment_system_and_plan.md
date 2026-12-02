# 第三阶段：六阶段统一实验体系、双卡执行计划与未核实台账

本页保留第三阶段设计与原实验分类。后续纯视觉、纯点云、融合、各部件和整体架构均可提出独立问题。问题证据及现行执行顺序见[实验总表](../../EXPERIMENT_MASTER.md#以研究问题组织实验)与[实验矩阵](../../EXPERIMENT_MATRIX.md#phase-5-执行优先级与依赖)。

> **规划原则**：
> 1. **完整统一，不丢历史**：将原有正常融合精度实验（`control / mean`）、原有 2 轮与 10 轮实验、原有失败修复（`valid_pool / valid_both`）与补评（`+4px`、`cam1/0`、`whole_dropout` 缺相机）、开题三项及 14 模型混合筛查，与第三阶段拓展实验（`B1–B25`）统一纳入**六阶段科研验证体系**。
> 2. **严格单变量、编码前门禁与单随机种子**：初期统一使用 `seed=20261101`，仅使用 GPU 0 和 GPU 1，单卡单任务运行；任何新加或恢复实验在编码或入队前须明确“研究目的 + 并列竞争假设 + 直接对照”。
> 3. **禁止盲目堆叠，同时禁止误删竞争路线**：阶段 1–4 仅做独立机制验证与公平对照，只有各自取得实证净增益且功能正交的机制才进入阶段 6 组合；并严格保留 **`B1` 全套上采样（含 `AnyUp/UPLiFT/JAFAR/LoftUp/DiveUp`）**、**`QMF/PDF/Deep Evidential`**、**`gate / local_attention (10ep)`**、**`B9` 解耦位置**与 **线性 `D-DITR` 低覆盖控制臂** 并列对比（与 `STAGE1–7` 衔接见 [11_phased_experiment_master_plan.md](../autonomous_baseline_202612/11_phased_experiment_master_plan.md)）。
> 4. **当前文档性质**：本文件为实验规划与执行蓝图，**尚未修改任何训练代码、未启动服务器 `Phase 4 (695)` 活动队列或干扰其运行**。

---

## 一、 统一六阶段实验体系总表

执行层级标签说明：
- `[CPU诊断]`：纯 CPU 几何/统计脚本，零 GPU 训练。
- `[已有权重推理]`：直接加载已有 checkpoint 在 `val`（6019 帧）或退化/反事实条件下推理，零训练。
- `[轻量微调(2ep)]`：单卡 `batch=6`、2 轮（9376 步），用于快速机制筛查与消融。
- `[完整训练(10ep+)]`：单卡 `batch=6`、10 轮（46880 步）或独立主干完整重训，用于确立正式结论。
- `[跨数据集验证]`：在 `SemanticSTF`（共同 9 类真实恶劣天气）或 `SemanticKITTI` 验证泛化性。

### 第一阶段：零训练 / 超低成本诊断实验（证明问题真实存在）

| 实验代号 | 归属 | 为什么做 & 验证假设 | 基线与对照组 | 网络改动与具体计算 | 执行层级 | 数据集与核心指标 | 不同结果如何解释 | 是否与已有重复 |
|---|---|---|---|---|---|---|---|---|
| **EXP-D0** | F/F2 | **基线拆解**：核实全量 `6,019` 帧上真实盲区覆盖（`pilot100` 100 帧全原始点统计约为 `44.45%`）及单遍无 TTA 基线水平 | 原权重 DITR (82.48%) vs 两轮 `control` vs 原生 `b9_lidar_only` | 无改动；按固定参考视野（`reference_full_visible` / `reference_full_invisible`）拆分评估，并分别关闭/开启 TTA | `[已有权重推理]` | nuScenes val 6019 帧：固定口 `mIoU_vis`, `mIoU_inv`, 单遍 vs TTA | 若固定 `mIoU_inv` 远低于 `mIoU_vis` 且与纯雷达接近，证实单帧盲区扩散微弱 | 承接并修正 `phase4_diagnostics` 口径 |
| **EXP-D1** | A (`B12`) | **anchors 消融**：检验垂直先验 `[0,±2]` vs 水平 `[±2,0]` 孰优，及 ±2px 能扛几度外参偏转 | 现行 `p_offset` (`[0,±2]`) vs `[±2,0]` vs `[±1,±1]` | 仅改 `proposal_model.py` L95 `anchors`；推理施加 `±0.5°~3°` 旋转 | `[轻量微调(2ep)]` + 扰动推理 | nuScenes val：分距段 (`0-15/15-35/35m+`) + 偏转衰减曲线 | 若水平优于垂直，支持扫描线假设；若 `1°` 即崩溃，证实需全局粗对齐 | 补充完善现有 `alignment_pilot` |
| **EXP-D2** | F/Q (`B11`) | **反事实幻觉探针**：检验当前融合头是真 3D+2D 推理还是“2D 纹理幻觉” | 原权重 DITR 与两轮 `control` | 无训练；推理时将前景车/人投影区内 RGB 替换为路面像素 | `[已有权重推理]` | nuScenes val：$\Delta\mathrm{IoU}_{\text{visual}}$, `CMS_counterfact`, `CR` | 若替换后 3D 点预测大面积误变为路面，说明存在严重 2D 视觉幻觉 | 全新（现有无反事实评测） |
| **EXP-D3** | M/Q | **缺失与噪声摸底**：量化现行模型在 EMM/RMM/NM 下的崩溃斜率与 `ECE` | 原权重 DITR、两轮 `control`、`camera_dropout`、`whole_camera_dropout` | 无训练；扩充 `eval_conditions.py` 评测 1/3/5 路 RMM 与暗/雾/高噪 NM | `[已有权重推理]` | nuScenes val：`SensorFailureBench` 4 指标 + `ECE` + `CR` | 补齐 1/0 路与 `whole_dropout` 缺失回执，同时确立 `ECE` 基线 | **承接并扩展**现有待补缺相机评测 |
| **EXP-D4** | T | **历史覆盖统计**：核查连续帧到底能为盲区/掉线新增多少几何视锥覆盖 | `triple_a` (`persistent` vs `current-only`) | 无训练；运行 `view_coverage.py` 遍历全量 `val`（含 `sample.prev`） | `[CPU诊断]` | nuScenes val 元数据：新增覆盖率、历史帧年龄分布 | 若新增覆盖率过低，说明 2Hz 关键帧不够，需考虑中间帧或 `LaCT` | 现有 `view_coverage.py` 待全量实跑 |

### 第二阶段：既有遗留修复、基线补齐与最小机制验证

| 实验代号 | 归属 | 为什么做 & 验证假设 | 基线与对照组 | 网络改动与具体计算 | 执行层级 | 数据集与核心指标 | 不同结果如何解释 | 是否与已有重复 |
|---|---|---|---|---|---|---|---|---|
| **EXP-L1** | F/M | **既有 10 轮主线与修复**：验证 `mean` 与四种 `dropout` 在 10 轮下能否保住增益；修复 `valid_pool/both` | 10 轮 `control` (N000) vs `mean` vs `M0/M1/M11/M2`；2 轮修复 `valid_pool/both` | 已在队列配置中定义；`valid_pool` 已修负无穷填充待 CUDA 实测 | `[完整训练(10ep+)]` / `[轻量微调(2ep)]` | nuScenes val：clean + 固定 3/1/0 路 | 确立 10 轮 `control` 与 `mean`、基础 `dropout` 的黄金基准线 | **直接承接**现有 `fusion_with_legacy_10ep` 与修复任务 |
| **EXP-L2** | A/Q/M | **现有补评与 14 模型混合筛查**：完成 `+4px` 补评，运行已有 14 原型在混合协议下的摸底 | `control` vs `p_center/offset/geom/imgdepth/reject/oneway/shared/blind/asym/neighbor/prior/distill/lidar` | 已有 `proposal_model.py` 实现，混合协议 50% clean + 45% 各类退化缺失 | `[轻量微调(2ep)]` + `[已有权重推理]` | nuScenes val：14 训 113 评（A/Q/M 分组压力） | 定位现有 14 原型的真实短板，作为后续精细改造的参照系 | **直接承接**现有 14 模型混合计划 |
| **EXP-M1** | F1 (`B2.1`) | **最小图像去伪影**：验证清除 DINOv2 前层 `434` 高范数斑点能否直接减少 3D 误判 | 原 DINOv2-L vs `SINDER` 奇异值微调权重（同 PTv3 权重） | 仅替换冻结 DINOv2 权重为 SINDER 权重，重训 `proj_image_feat` 或微调 | `[轻量微调(2ep)]` | nuScenes val：高范数斑点投影区 3D IoU + 整体 `mIoU_vis` | 若斑点区误分显著下降，证明高范数伪影确实毒害 3D 分割 | 全新 |
| **EXP-M2** | A (`B13.1`) | **最小防穿孔缓冲**：验证半径扩散深度缓冲能否消除近景遮挡穿孔 | 单像素 `depth_buffer` vs `3×3` 最小池化 vs `1/d` `Depth-Splat` | 仅改投影遮挡缓存计算逻辑，先做零训练推理，再做 2 轮微调对照 | `[已有权重推理]` + `[轻量微调(2ep)]` | nuScenes val：0.5m 深度跳变带背景误判率 + `mIoU_vis` | 若零训练即降低跳变带误判，证明穿孔假说成立 | 全新 |
| **EXP-M3** | Q/F (`B10.1`) | **最小真互补激发**：验证仅在优化层面加 `MMPareto` 或 `MSCR` 能否在不改结构下提升 `CR_rec` | 默认联合 CE vs `MMPareto` vs `M-SAM` vs `MSCR (L_syn+L_dom)` | 零推理结构改动；仅修改训练循环梯度聚合或融合头辅助损失 | `[轻量微调(2ep)]` | nuScenes val：`CR_rec`（条件恢复率）、弱分支 IoU、小目标 IoU | 剥离“结构增益”与“优化平衡增益” | 全新 |

### 第三阶段：独立网络改进（单机制独立验证，严禁相互堆叠）

| 实验代号 | 归属 | 为什么做 & 验证假设 | 基线与对照组 | 网络改动与具体计算 | 执行层级 | 数据集与核心指标 | 不同结果如何解释 | 是否与已有重复 |
|---|---|---|---|---|---|---|---|---|
| **EXP-P1-ImgUp**<br>（对齐 `EXP-B-UP-S14` / `B1`） | F1 (`B1`, 含 `B1.5`) | **流形保持特征超分**：同台对比 `AnyUp` / `UPLiFT` / `DiveUp` / `JAFAR` vs `Bilinear` vs `LoftUp`（负对照） | 复用 `b1_s14_upsamplers_2ep` 与 `b1_b4_image_2ep` 基线，新增 **`B1.5 DiveUp`** 单臂对比 | 在 DINOv2 输出与 `grid_sample` 之间插入对应上采样器（不另建重复独立赛马） | `[轻量微调(2ep)]` $\rightarrow$ `[完整训练(10ep+)]` | `mIoU_vis`, 小目标 (`ped/bike/cone`) IoU, 6 相机 ms 延迟与 Peak VRAM | 验证 `LoftUp` 探针崩塌是否重现；在已有 `B1` 统一协议下选出精度-延迟最优超分器 | **合并原规划 `EXP-EFF-3` 至本组 (`EXP-B-UP-S14`)** |
| **EXP-P1-Freq** | F1 (`B3.1`) | **质量保护高频增强**：验证 `FreqFusion (ALPF+AHPF)` 在晴天与强噪下的双刃剑效应 | `Bilinear` vs 无保护 `FreqFusion` vs 质量门 `(1-U)` 保护 `FreqFusion` | 2D 特征注入前加入高低频解耦与质量门控乘子 | `[轻量微调(2ep)]` | 干净日间 `bIoU` / `mIoU_vis` vs 高斯噪声 NM 精度 | 证明质量门控是高频增强在自动驾驶不崩盘的必要条件 | 对接 `b3_official_freqfusion` 等既有配置 |
| **EXP-P1-AlignUnc** | A (`B14.1`) | **重尾异常值拒止**：验证 `SEA-RAFT` 混合 Laplace 权重 $\alpha_p$ 是否优于 `p_reject` | `p_offset` vs `p_reject` (null logit) vs `SEA-RAFT α_p` | Offset head 旁输出标量 $\alpha_p \in (0,1)$，视觉输出乘 $(1-\alpha_p)$ | `[轻量微调(2ep)]` | clean + `±1.5°` 外参扰动 + `4px` 偏移下精度与 $\alpha_p$ 分布 | 若外参扰动下 $\alpha_p \to 1$ 且精度高于 `p_reject`，证明重尾模型有效 | 升级/对接 `b14_searaft_reject` |
| **EXP-P2-Path** | F (`B9`) | **四级 vs 末端路径正则**：澄清 nuScenes `-0.6 pp` 差异，验证中粗层 `GAA + PathFusion` | 原四级 DITR vs 末端 `p_center` vs 中粗层 `GAA + PathFusion` | 在四级解码器保留细层 3D 独立性，中粗层加变换路径一致性损失 | `[完整训练(10ep+)]` | nuScenes val：`mIoU`, `mIoU_vis`, 小目标与边界 IoU | 回答“到底该保留四级还是末端融合”的架构根本问题 | 对接 `b9_fusion_position_2ep` |
| **EXP-P2-QualEv** | Q (`B15`) | **动态质量与条件证据融合**：验证静态 `Deep Evidential` 在夜间失效，动态 $\beta(x)$ 有效 | `ProposalFusion` 门控 vs 静态 `Deep Evidential` vs `UP-Fuse U(u,v) + B15.4 QMF/PDF` | 用合成退化漂移监督 $U$ 头，动态调节证据折扣 $\beta_k^{\text{img}}(x)$ 与 `DU` 协同排序 | `[轻量微调(2ep)]` $\rightarrow$ `[完整训练(10ep+)]` | Clean + Dark/Fog/Blur/Glare 分项 mIoU + `ECE` + $U$ 相关性 | 证明静态 $\beta$ 对 OOD 退化无效，动态条件折扣显著提升抗退化与 `ECE` | 对接 `b15_*` 既有矩阵并增 `B15.4` |
| **EXP-P2-MissSafe** | M (`B18–B20`) | **缺失安全与事后校准**：检验正常涨点、EMM/RMM 保底、抑制 `CR` 与降低 `ECE` | `ModDrop` vs `MetaBEV+SimMLM` vs `+AdaMM 非共享` vs `+MMA-LTS` | 切换采样 + $\mathcal{L}_{\text{MoFe-3D}}$ + 非共享解码头 + 事后 `VDS` 温度场 | `[完整训练(10ep+)]` + 事后校准 | `SensorFailureBench` 全矩阵 + `CR` + `ECE`（校准前后保持预测类一致） | 逐项剥离切换训练、单调锁、非共享头与事后校准的独立贡献 | 对接 `b18–b20` 既有矩阵 |
| **EXP-P2-BoundaryProp** | 方向三 (`B30`) | **边界感知防溢出扩散**：检验软/硬阻断与几何/语义/不确定性边界在室外稀疏扩散中的净利弊 | `control` vs `b6_knn_prop/b6_geom_prop` vs `b24_boundary_ce` vs `Geo/SemDecouple (Hard/Soft)` vs `UncGate` | 在传播模块挂载解耦边界估计与软/硬边权重门控（详见 [17](./17_deep_mechanisms_propagation_and_open_problems.md) §7.1） | `[轻量微调(2ep)]` $\rightarrow$ `[完整训练(10ep+)]` | 全量 `mIoU`、固定 `mIoU_vis / mIoU_inv`、**物体边界错误率**、**错误传播率 (`CR_inv`)** | 定量检验硬阻断是否因误报边界切断合法内部延展 | **全新单列 (`B30`)**，与 `b24` 区分 |
| **EXP-P2-ProtoMatch** | 方向三 (`B31`) | **低维原型跨区匹配与拒配**：检验在非连通盲区及低覆盖下混合原型匹配是否胜过蒸馏与全局记忆 | `b9_lidar_only` vs `het_lidar_distill` vs `GlobalProto` vs `SceneOnline` vs `HybridSuperReject` | 构建`全局基 + 在线增量 + NTN 超类回退 + n_min/τ_rej 拒配门`（详见 [17](./17_deep_mechanisms_propagation_and_open_problems.md) §7.1） | `[轻量微调(2ep)]` $\rightarrow$ `[完整训练(10ep+)]` + `[跨数据集]` | 固定 `mIoU_inv / mIoU_vis`、**缺席类别错误传播率**、长尾小类 IoU、SemanticSTF | 与 `b6_lact_fast_weight` 对比显式原型 vs 隐式快权重并量化缺类拒配安全性 | **全新单列 (`B31`)**，衔接 `het_lidar_distill` |
| **EXP-P3-TTT** | T/F2 (`B6/B21`) | **快权重破盲区与 4D 记忆**：先单帧内扩盲区，再跨帧 `SAM4D` 对齐控短时黑屏 | 单遍 PTv3 vs 单帧 `LaCT` (`b6_lact_fast_weight`) vs 因果 `3-frame` 序列 `LaCT` vs `EMA / B21.4 LADY` | PTv3 编解码零初始化插入 `LaCT` / `LADY`；序列模式按 `SAM4D` 刚体对齐且严禁未来帧 | `[轻量微调(2ep)]` $\rightarrow$ `[完整训练(10ep+)]` | 严格单遍无 TTA 固定 `mIoU_inv`、1~3 帧黑屏留存率、`NMP`、Peak VRAM | 检验能否突破 DITR Table 8 `+0.2 pp` 观察天花板及是否超越 EMA | 深化现有 `EXP-B-TIME-ONLINE` |

### 第四阶段：公平对照与独立主干换代基准（不可与兼容权重混表）

| 实验代号 | 归属 | 为什么做 & 验证假设 | 基线与对照组 | 网络改动与具体计算 | 执行层级 | 数据集与核心指标 | 不同结果如何解释 |
|---|---|---|---|---|---|---|---|
| **EXP-P3-LiteArch** | F2/F1 (`B8/B5/B7`) | **下一代轻量化主干上限**：评估 `LitePT-S (12.7M)` + `DINOv3` + `FRNet 1×3` / `B7.3 NTN` | 复用/对齐 `b8_cross_{ptv3,litept}_{dinov2,dinov3}` (`50ep`) + `+FRNet/NTN` | 完全独立新主干重训（与 `EXP-EFF-5` 联合对齐 `2×2` 解耦） | `[完整训练(10ep+)]` (`50ep`) | 参数量、单帧延迟 (ms)、严格单遍无 TTA mIoU、远距/SemanticSTF 雨雾 IoU | 确立轻量骨架真实效率边界，与旧权重体系严格隔离汇报 |

### 第五阶段：正常、复杂退化、缺失及跨数据集泛化评测

| 实验代号 | 归属 | 评测对象 | 评测维度 | 执行层级 |
|---|---|---|---|---|
| **EXP-E5** | 全部入选独立模型 | 阶段 1–4 胜出的最佳单机制模型 | ① Clean 6 路（单遍 + TTA）；② `SensorFailureBench` (EMM / RMM 1~5路 / NM)；③ `±0.5°~3°` 外参扰动；④ **SemanticSTF 原生 19 类及共同 9 类真实雨雾雪天气** | `[已有权重推理]` / `[跨数据集验证]` |

### 第六阶段：正交有效机制的受控组合实验

> **准入硬门槛**：仅允许将阶段 3 中**已独立证实净增益且在功能去重表中属于正交互补**的模块进行组合，每次只叠加一个正交模块并做去一法（Leave-one-out）消融：
- **组合路线 A（单帧稳固高精度 + 安全闭环）**：`SINDER (B2.1) + B1 胜出超分` [F1] + `Depth-Splat (B13.1) + SEA-RAFT α (B14.1)` [A] + `UP-Fuse + QMF/PDF (B15.1/4) + MSCR/MMPareto (B10/B16)` [Q] + `MetaBEV+SimMLM+MMA-LTS (B18/B20)` [M]（配 `B29` 物理跳过）。
- **组合路线 B（盲区与时空统一引擎）**：在路线 A 的基础上，依 `EXP-P2-BoundaryProp / ProtoMatch / P3-TTT / EFF-4` 各自实测结果择优组合 `B30` 边界门、`B27/LaCT` 或 `B31` 原型匹配（有连续序列数据时可选叠加 `SpaceCache`/`LADY`）。

### 第七组（第四阶段修订）：高效融合网络与资源受限评测专项（`EXP-EFF-1, 2, 4, 5`；原 `EFF-3` 已并入 `B1 / UP-S14`）

> 详细硬件/指标计算口径与 8 项 Codex 工程交接见 [16](./16_efficient_fusion_and_resource_optimization.md) 第五、六节及 [17](./17_deep_mechanisms_propagation_and_open_problems.md) 第 7.2 节。**与训练期既有 `ForwardPhaseProfile`/`train.py`/`throughput.py`/`resource_monitor.py` 严格去重**；所有推理测速强制单卡 GPU、固定 `batch=1`、关闭 TTA 并明确披露显卡型号。

| 实验代号 | 对应方案与去重定位 | 核心验证任务 | 严格单变量对照臂（不捆绑多机制） | 必测关键指标 | 当前代码与配置状态 |
|---|---|---|---|---|---|
| **`EXP-EFF-1`** | **复用既有剖析钩子并补推理拆解**<br>(对接 `B29`) | **Batch 1 无 TTA 的端到端壁钟与 GPU Event 分阶段测量**（不重做 DataLoader 调优与 `train.py` 训练 `profile_steps`） | ① `control` 6 路；② 逻辑掩膜 `0-cam`（仍在读图并跑 DINOv2）；③ 保留 RGB 读入及传输、复用融合权重并跳视觉编码；④ 同融合权重完全跳过 RGB；⑤ 独立 PTv3；⑥ 蒸馏学生 | `E2E` vs `Model-Only` Latency (ms)、分组件占比、Peak VRAM (`max_memory_allocated`)、Params & FLOPs | **待于 `evaluate.py` 新增 `--profile-single-frame` 及免读图开关** |
| **`EXP-EFF-2`** | **`B26` & `B29` 各自单变量拆解** | **独立检验 5 种视觉 Token 处理及 2 种计算跳过路**（避免多技术捆绑测） | `B26`: 全图 vs ① 无投影硬删 vs ② 2D 浅层合并 (`ALGM CLAP`) vs ③ 粗细编码 vs ④ 投影 ROI 选择；<br>`B29`: ⑤ **融合权重=0 对照** vs ⑥ **物理跳过图像读入/编码/融合路径** | 视觉端与全网 Latency (ms)、Peak VRAM、FLOPs、固定 `mIoU_vis`、小目标 IoU 与边界误报率 | **纯科研规划（待工程配置）** |
| ~~`EXP-EFF-3`~~ | **【已并入既有 `B1 / EXP-B-UP-S14`】** | **取消独立重复赛马**！向既有 `b1_s14_upsamplers_2ep.json` & `b1_b4_image_2ep.json` 直接增补 **`B1.5 DiveUp`** 单臂 | 在现有 `AnyUp/UPLiFT/JAFAR/LoftUp/Bilinear` 同配下并入 `b1_diveup` | 单帧超分耗时 (ms)、VRAM (MiB)、边界错误率、`mIoU_vis` | **`B1` 原配置已有 `AnyUp/UPLiFT/JAFAR/LoftUp`；仅待补 `B1.5 DiveUp`** |
| **`EXP-EFF-4`** | **`B28` (`SpaceCache`) 独立消融** | 按连续 `scene_token` 顺序检验因果空间哈希缓存及四维动态失效治理 | ① 无缓存整序列重算；② 仅缓 Stage 3+4 vs 错缓 Stage 0/1；③ 固定年龄；④ 加置信 $\theta=0.85$；⑤ 叠加按预测类别保护（实际运动状态另报） | Speedup、实际跳算 FLOPs/体素占比、整体 `mIoU`、**分报 `ΔStatic` vs `ΔDynamic`** | **待对接连续序列化评测流**（SemanticSTF 禁用） |
| **`EXP-EFF-5`** | **`2×2` 严格剥离 `B8.1 LitePT` 与 `B27 超点传播`** | 防止将 `LitePT` 的轻量收益误归功于 `B27` 超点传播 | **四格齐跑（同预算独立重训，复用 `b8_cross_backbones_50ep` 基线）**：<br>① 原版 `PT-v3m1`；② 单独 `LitePT`；③ `PT-v3m1 + B27`；④ `LitePT + B27` | Params (M)、FLOPs、无 TTA 单帧 Latency/VRAM、固定 `mIoU_vis / mIoU_inv`、边界错误率与错误传播率 | **`PTv3/LitePT` 无传播基线已有配置；`B27` 待实现** |

---

## 二、 实验依赖关系图（DAG）与双卡（GPU 0 / GPU 1）执行规划

```text
[CPU诊断 / 零训练推理 (随时独立先行)]
  ├── EXP-D0 (vis/inv & 单遍校准) ──┐
  ├── EXP-D2 (HalluSegBench 反事实) ─┼──► 确立论文问题诊断铁证图表
  ├── EXP-D3 (SensorFailureBench) ──┘
  └── EXP-D4 (view_coverage.py 全量) ────► 决定 EXP-P3-TTT 序列帧采样率

[GPU 0 / GPU 1 队列 — 阶段 2 既有承接与最小机制 (单种子 20261101)]
  ├── EXP-L1 (10ep fusion_with_legacy + valid_pool CUDA 修复) ──► 10轮黄金基准
  ├── EXP-L2 (14模型混合筛查 + 4px 补评)
  └── 并行/接续最小筛查：EXP-D1 (anchors) -> EXP-M2 (Splat) -> EXP-M1 (SINDER) -> EXP-M3 (Opt)

[GPU 0 / GPU 1 队列 — 阶段 3 独立机制攻坚]
  ├── 主线 F1/A：EXP-P1-ImgUp -> EXP-P1-Freq -> EXP-P1-AlignUnc
  ├── 主线 F/Q/M：EXP-P2-Path -> EXP-P2-QualEv -> EXP-P2-MissSafe
  └── 主线 T/F2：EXP-P3-TTT (先单帧盲区，再因果序列) ──；独立支线：EXP-P3-LiteArch

[阶段 5 & 6 — 泛化与正交组合]
  └── 胜出单模块 ──► EXP-E5 (SemanticSTF 跨数据集) ──► 阶段 6 正交组合消融
```

**双卡调度纪律**：
1. 严格遵守 `AGENTS.md`：同一时刻仅一个活动控制器管理 GPU 0 和 GPU 1，每卡一个独立进程，新批次通过 `--after` 串接。
2. 所有 `[CPU诊断]` 与 `[已有权重推理]` 任务优先在空闲时段或单卡快速完成，不阻塞 10 轮长训队列。

---

## 三、 尚未核实的文献、技术问题与研究假设台账

为保持科研严谨性，以下事项明确标注为**待核实 / 待实验裁决**，严禁在文档或论文中当作既定事实引用：

1. **文献全文未完全获取项（仅余 5 篇，其余 `93/98` 已精读全文并标记于 [10_literature_index_and_coverage.md](./10_literature_index_and_coverage.md)）**：
   - 此前尚待补查的 `6 篇` CVPR 2025/2026 论文（`P65 CamPoint`, `P69 DAR-TR-PEFT`, `P78 IPFP`, `P94 GeoID`, `P97 SAG-GNN`, `P98 MORE-STEM`）已全部获取 **CVPR OpenAccess 完整 PDF** 并完成硬件、消融与协议核实（同期 `P60` 尝试拉取 OpenReview PDF 返回 `134B` 网关拦截响应）；
   - 当前仅保留 **`5 篇`** 为“仅摘要 / DOI / OpenReview 记录核实”：`P31 UniMamba`（IEEE TGRS 2026）、`P60 Sequential IB (SMSN)`（ICLR 2026 Poster）、`P61 IncomSeg`（ESWA 2026）、`P95 PatchFusion (ISPRS)`（*ISPRS JPRS* 2026）、`P96 DynaFusion`（*IEEE Access* 2025）——**上述 5 篇缺失细节均绝不杜撰填补**。
2. **预印本前沿方法的适用性边界**：
   - `P30 PoinTTT`、`P39 PointGS`、`P41 UP-Fuse`、`P44 MSCR`、`P45 HalluSegBench` 及新增 `P70 DiveUp`、`P75 LRS4Fusion`、`P79 SpaceCache`、`P82 BFANet`、`P85 Mlpfseg`、`P89 PointCSP`、`P90 GAFusion`、`P93 SAL-4D` 均属 arXiv 预印本，其在 nuScenes / SemanticKITTI / SemanticSTF 稀疏点云上的有效性必须由本项目真卡实验裁决。
3. **截至 `68ee126` 的 Phase 4/5 回执与最新实证（严谨区分已上传产物与待跑队列）**：
   - `5bcbf2d` 已正式回传 `phase4_full_20261130_r01` 的阶段性快照：**全量 `695` 队列节点（其中 `208` 训练 + `49` 前置诊断 + `22` CPU 诊断等，对比 `ab5e527` `797` 静态节点差 `102/24`）中，`57/695`（`8.20%`，含 `22` CPU 诊断、`22` 诊断评、`5` GPU 诊断、`4` 训练、`4` 评）已上传**，另有 `2` 项训练中（`camera_dropout_half` GPU1、`uniform_camera_dropout` GPU0），其余 `636` 项待运行；同时 `f2da2df` 已落地 `propagation.py`、`inference_profile.py`、`temporal_memory.py` 等部分 `B26–B31` 新实现（真实 CUDA 回执仍待跑）。
   - 具体 `57/695` 已上传结果（`EXP-L1` 10 轮 `4/6` 组 clean、`EXP-D0/D2/D3` 24 帧子集、`EXP-D4` 6,019 帧、`EXP-B-TIME-ONLINE` 322 帧及 `EXP-B-INSTANCE-SIZE`）的“**实验事实—可能原因—待验证假设**”逐项解剖，已整理于 **[18_four_track_innovation_and_empirical_synthesis.md](./18_four_track_innovation_and_empirical_synthesis.md) §3**，严格不将 `24` 帧或 `322` 帧诊断子集结论外推为完整 `6,019` 帧验证集定论。
4. **待实验裁决的关键科学假设**：
   - `ProposalFusion` 垂直 `anchors [0,±2]` vs 水平 `[±2,0]`（待 `EXP-D1` 裁决）；
   - `valid_pool / valid_both` 修复 CUDA 上是否消除 `Non-finite first training loss`（待 `EXP-L1` 实测）；
   - **`EXP-D0` 全量 `6,019` 帧固定参考 `mIoU_vis / mIoU_inv` 与 `EXP-EFF-1` 真 `0-cam` 跳过读图+DINOv2 前向实测耗时差**；
   - `B26–B31` 各类新机制在 `EXP-EFF-2,4,5`、`EXP-P2-BoundaryProp` 与 `EXP-P2-ProtoMatch` 上的真实净增益与边界退化率（已完成 `EZ-SP / BFANet / IGLOSS / NTN / IPFP / SEPatch3D / ALGM / SpaceCache / DynMM / DiveUp` 官方开源代码与完整论文公式级迁移审计，详见 [16](./16_efficient_fusion_and_resource_optimization.md) §4.5 与 [17](./17_deep_mechanisms_propagation_and_open_problems.md) §3.4）；
   - SemanticSTF 真实雨雾雪全量迁移效果（除已取得 CPU 覆盖统计 [EXP-HET-D1](../../../records/experiments/het_d1_semanticstf_val_20261201/README.md) `7.91%/8.80%/9.62%` 外，GPU 分割训练评测仍待 `EXP-E5` / `Phase 5` 实测）。

---

## 四、 研究问题—技术方案—实验编号—配置文件—结果记录全链路映射与实现状态表

> **说明**：严格区分“已有代码 + 已有配置 + 已有结果”、“历史有回执待核 / 待执行”、“仅有代码原型（缺新单变量配置）”与“仅完成科研设计与交接清单（尚未实现新代码与配置）”。

| 研究问题 | 突破编号与子方案 | 对应实验编号 | 代码实现位置 | 配置文件 | 结果记录位置 | 当前实现与执行状态 |
|---|---|---|---|---|---|---|
| **Q9 / Q6**（重叠聚合、基线赋值） | `B23.1` / `B9` | `BASE`, `VIEW-MEAN`, `VIEW-FIRST` | 上游 DITR / `pointcloud_lab/run_views.py` | [default_assignment.json](../../../configs/experiments/default_assignment.json), [mean_visible_cameras.json](../../../configs/experiments/mean_visible_cameras.json), [first_visible_camera.json](../../../configs/experiments/first_visible_camera.json) | [view_assignment_fullval_20261101_r02](../../../records/experiments/view_assignment_fullval_20261101_r02/README.md) | **已有代码 + 已有配置 + 已有结果** |
| **Q9 / Q3 / Q4 / Q5**（2 轮多路线筛查与修复） | `B23`, `B25.1`, `B12`, `B18` | `control/gate/mean/dropout/bilinear/local_*/valid_*` | `pointcloud_lab/train.py`, `validity.py`, `sampling.py` | [stage1.json](../../../configs/training/stage1.json), [multi_route_queue.json](../../../configs/training/multi_route_queue.json), [shift_horizontal_4px.json](../../../configs/experiments/shift_horizontal_4px.json) | [finetune_stage1_20261101_r02](../../../records/experiments/finetune_stage1_20261101_r02/README.md), [multi_route_20261101_r01](../../../records/experiments/multi_route_20261101_r01/README.md) | **已有代码 + 已有配置 + 部分已有结果**（`valid_pool/both` 待 CUDA 复验；`+4px` 与 `1/0路` 待核） |
| **Q9 / Q3**（10 轮正常融合与旧 dropout 合跑） | `B23.1`, `B18.2` | **`EXP-L1`** (`N000`, `mean`, `M0/M1/M11/M2`) | `pointcloud_lab/campaign.py`, `run_training.py` | [proposal_20261126.json](../../../configs/training/proposal_20261126.json), [fusion_with_legacy_10ep.json](../../../configs/training/fusion_with_legacy_10ep.json), [resource_stage1.json](../../../configs/training/resource_stage1.json) | [phase4_full_20261130_r01](../../../records/experiments/phase4_full_20261130_r01/README.md) (`5bcbf2d`) | **已有代码 + 已有 `4/6` 组 10 轮 clean 结果**（`control 82.58` / `mean 82.70` / `dropout 82.26` / `whole_dropout 82.27`；余 2 组训练中及 3/1/0 路待回传） |
| **Q4**（对应误差 ±3° 筛查） | `B12`, `B14.3` | `alignment_pilot` (`control/p_center/p_offset`) | `pointcloud_lab/proposal_model.py`, `proposal_data.py` | [proposal_alignment_pilot.json](../../../configs/training/proposal_alignment_pilot.json) | 同上待服务器核查 | **已有代码 + 已有配置 + 待核/补齐** |
| **Q4 / Q5 / Q3**（14 模型混合筛查原型） | `B12–B14`, `B15.3`, `B18` | **`EXP-L2`** (`p_lidar/geom/imgdepth/reject/oneway/...`) | `pointcloud_lab/proposal_model.py`, `proposal_data.py`, `eval_conditions.py` | [proposal_mixed_14.json](../../../configs/training/proposal_mixed_14.json) | 待核查 | **已有代码 + 已有配置 + 待核/补齐** |
| **Q8**（历史视锥新增覆盖诊断） | `B21` 前置 | **`EXP-D4`** (`view_coverage`) | `pointcloud_lab/view_coverage.py` | CLI 直传 / `phase4_b1_b25_suite.json` | 百帧几何参照：[coverage_overlap_range_pilot100_20261101](../../../records/experiments/coverage_overlap_range_pilot100_20261101/summary.json)；全量：`phase4_full_20261130_r01` | **已有代码 + 已有全量 `6,019` 帧覆盖统计**（`55.57%` 覆/`4.71%` 重叠/`72.47%` current-only/`39.00%` persistent） |
| **Q1 / Q5 / Q3**（零训练基线与反事实/缺失摸底） | `B11`, `B10.2` | **`EXP-D0`**, **`EXP-D2`**, **`EXP-D3`** | `pointcloud_lab/diagnostic_campaign.py`, `diagnostics_suite.py`, `calibration.py` | [phase4_diagnostics.json](../../../configs/training/phase4_diagnostics.json) | [phase4_full_20261130_r01](../../../records/experiments/phase4_full_20261130_r01/README.md) (`5bcbf2d`) | **已有代码 + 已有 `24` 帧诊断子集回执**（`D0`/`D2`/`D3` `ECE` 与 `dec3` 层消融均已上传；完整 `6,019` 帧待对照） |
| **Q2 / Q4 / Q5 / Q6 / Q3 / Q7 / Q8**（`B1–B25` 注册拓展） | `B1–B25`, `B1.5 DiveUp` (并入 `B1`) | `EXP-B-IMG`, **`EXP-B-UP-S14` (含合并 `EFF-3`)**, `EXP-B-POINT`, `EXP-B-BACKBONE` 等 | `pointcloud_lab/official_upsamplers.py`, `image_branch.py`, `point_branch.py`, `phase4_multimodal.py`, `temporal_memory.py` | [phase4_b1_b25_suite.json](../../../configs/training/phase4_b1_b25_suite.json), [b1_s14_upsamplers_2ep.json](../../../configs/training/b_suite/b1_s14_upsamplers_2ep.json), [b8_cross_backbones_50ep.json](../../../configs/training/b_suite/b8_cross_backbones_50ep.json) | `TIME-ONLINE` (`322` 帧) 与 `INSTANCE-SIZE` (`6,019` 帧) 已上传；其余 GPU 队列待跑 | **已有主要原型与配置 + `TIME-ONLINE`/`INSTANCE-SIZE` 已出；其余 CUDA 训练待跑** |
| **全部主线**（跨数据集异构与真实天气泛化） | `het_b19_shared_decoder`, `het_lidar_distill`, `B7.3 NTN` | `EXP-HET-D*`, `EXP-HET-P1-A/B/C`, **`EXP-E5`** | `pointcloud_lab/semanticstf.py`, `semantic_kitti.py`, `het_coverage.py`, `phase4_multimodal.py` | [phase5_heterogeneous_suite.json](../../../configs/training/phase5_heterogeneous_suite.json), [phase5_view_training.json](../../../configs/training/phase5_view_training.json) | 覆盖统计：[het_d1_semanticstf_val_20261201](../../../records/experiments/het_d1_semanticstf_val_20261201/README.md), [het_p2_sk_native_frame08_20261201](../../../records/experiments/het_p2_sk_native_frame08_20261201/README.md) | **CPU 覆盖统计完成 + GPU 队列已就绪（待 CUDA 实跑）；`B7.3` 待加挂** |
| **效率与传播新增机制** (`B26–B31`) | `B26`, `B27`, `B28`, `B29`, `B30`, `B31` | **`EXP-EFF-1,2,4,5`**, **`EXP-P2-BoundaryProp`**, **`EXP-P2-ProtoMatch`** | 已在 `f2da2df` 阶段性落地：`inference_profile.py` (`EFF-1`)、`propagation.py` (`B27/B30/B31`)、`temporal_memory.py` (`B28` 缓存)、`official_upsamplers.py` (`B1.5`) | 已新增 [b1_diveup_s14_2ep.json](../../../configs/training/b_suite/b1_diveup_s14_2ep.json) / [b1_diveup_l14_2ep.json](../../../configs/training/b_suite/b1_diveup_l14_2ep.json)；[phase4_b1_b25_suite.json](../../../configs/training/phase4_b1_b25_suite.json) 含 `B27/B28/B30/B31` (`2ep`) 与 [b27_cross_regions_50ep.json](../../../configs/training/b_suite/b27_cross_regions_50ep.json)；`B26`/`B29` 门控待补 | 暂无真卡 CUDA 训推回执（仅本地合同测试就绪） | **部分原型代码与配置已落地 (`f2da2df`) + 真实 CUDA 评测待跑；`B26` 合并与 `B29` 门控仍待完善** |
| **单模态迁移与独立机制** (`B32–B37`) | 见 [执行与复用设计](./20_cross_domain_transfer_and_new_research_problems.md) | **EXP-UNI-1..6**、**EXP-UNI-2-WEIGHTS** | 视觉层级、池化、分层监督、恢复、因果历史和原型的首批配置已接入 | [统一 Phase 5 配置](../../../configs/training/phase5_heterogeneous_suite.json) | 本地张量、固定源码类体和静态队列证据 | **真实 CUDA、正式评测及充分训练待服务器回执** |

