# 第三阶段：六阶段统一实验体系、双卡执行计划与未核实台账

> **规划原则**：
> 1. **完整统一，不丢历史**：将原有正常融合精度实验（`control / mean`）、原有 2 轮与 10 轮实验、原有失败修复（`valid_pool / valid_both`）与补评（`+4px`、`cam1/0`、`whole_dropout` 缺相机）、开题三项及 14 模型混合筛查，与第三阶段拓展实验（`B1–B25`）统一纳入**六阶段科研验证体系**。
> 2. **严格单变量与单随机种子**：初期统一使用 `seed=20261101`，仅使用 GPU 0 和 GPU 1，单卡单任务运行。
> 3. **禁止盲目堆叠**：阶段 1–4 仅做独立机制验证与公平对照，只有各自取得实证净增益且功能正交的机制才进入阶段 6 组合。
> 4. **当前文档性质**：本文件为实验规划与执行蓝图，**尚未修改任何训练代码、未启动服务器运行**。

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
| **EXP-D0** | F/F2 | **基线拆解**：证明室外 `44.45%` 盲区是真实瓶颈，且末级融合在 nuScenes 上仅差 `-0.6 pp` | 原权重 DITR (82.48%) vs 两轮 `control` vs 原生 `p_lidar` | 无改动；按 `has_image_proj` 拆分评估，并分别关闭/开启 TTA | `[已有权重推理]` | nuScenes val 6019 帧：`mIoU_vis`, `mIoU_inv`, 单遍 vs TTA | 若 `mIoU_inv` 远低于 `mIoU_vis` 且与纯雷达接近，证实盲区传播失效 | 否（现有均未拆分 vis/inv 与单遍） |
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
| **EXP-P1-ImgUp** | F1 (`B1`) | **流形保持特征超分**：对比 `AnyUp` / `UPLiFT` vs `Bilinear` vs `LoftUp`（负对照） | `Bilinear` vs `AnyUp-v2` vs `UPLiFT_FAST` vs `LoftUp` vs `518px 原图` | 在 DINOv2 输出与 `grid_sample` 之间插入对应上采样器 | `[轻量微调(2ep)]` $\rightarrow$ `[完整训练(10ep+)]` | `mIoU_vis`, 小目标 (`ped/bike/cone`) IoU, 6 相机 ms 延迟 | 验证 `LoftUp` 探针崩塌是否重现；选出精度-延迟最优超分器 | 替代旧粗略 `B-HIRES` 构想 |
| **EXP-P1-Freq** | F1 (`B3.1`) | **质量保护高频增强**：验证 `FreqFusion (ALPF+AHPF)` 在晴天与强噪下的双刃剑效应 | `Bilinear` vs 无保护 `FreqFusion` vs 质量门 `(1-U)` 保护 `FreqFusion` | 2D 特征注入前加入高低频解耦与质量门控乘子 | `[轻量微调(2ep)]` | 干净日间 `bIoU` / `mIoU_vis` vs 高斯噪声 NM 精度 | 证明质量门控是高频增强在自动驾驶不崩盘的必要条件 | 全新 |
| **EXP-P1-AlignUnc** | A (`B14.1`) | **重尾异常值拒止**：验证 `SEA-RAFT` 混合 Laplace 权重 $\alpha_p$ 是否优于 `p_reject` | `p_offset` vs `p_reject` (null logit) vs `SEA-RAFT α_p` | Offset head 旁输出标量 $\alpha_p \in (0,1)$，视觉输出乘 $(1-\alpha_p)$ | `[轻量微调(2ep)]` | clean + `±1.5°` 外参扰动 + `4px` 偏移下精度与 $\alpha_p$ 分布 | 若外参扰动下 $\alpha_p \to 1$ 且精度高于 `p_reject`，证明重尾模型有效 | 升级现有 `p_reject` |
| **EXP-P2-Path** | F (`B9`) | **四级 vs 末端路径正则**：澄清 nuScenes `-0.6 pp` 差异，验证中粗层 `GAA + PathFusion` | 原四级 DITR vs 末端 `p_center` vs 中粗层 `GAA + PathFusion` | 在四级解码器保留细层 3D 独立性，中粗层加变换路径一致性损失 | `[完整训练(10ep+)]` | nuScenes val：`mIoU`, `mIoU_vis`, 小目标与边界 IoU | 回答“到底该保留四级还是末端融合”的架构根本问题 | 完善现有 `normal fusion` |
| **EXP-P2-QualEv** | Q (`B15`) | **动态质量与条件证据融合**：验证静态 `Deep Evidential` 在夜间失效，动态 $\beta(x)$ 有效 | `ProposalFusion` 门控 vs 静态 `Deep Evidential` vs `UP-Fuse U(u,v)` 条件动态证据 $\beta_k^{\text{img}}(x)$ | 用合成退化漂移监督 $U$ 头，动态调节证据折扣 $\beta_k^{\text{img}}(x)$ | `[轻量微调(2ep)]` $\rightarrow$ `[完整训练(10ep+)]` | Clean + Dark/Fog/Blur/Glare 分项 mIoU + `ECE` + $U$ 相关性 | 证明静态 $\beta$ 对 OOD 退化无效，动态条件折扣显著提升抗退化与 `ECE` | 深化现有 `Q` 路线 |
| **EXP-P2-MissSafe** | M (`B18–B20`) | **缺失安全与事后校准**：实现“正常不掉 + EMM/RMM 保底 + CR 砍半 + ECE 告警” | `ModDrop` vs `MetaBEV+SimMLM` vs `+AdaMM 非共享 3 阶段` vs `+MMA-LTS` | 切换采样 + $\mathcal{L}_{\text{MoFe-3D}}$ + 非共享解码头 + 事后 `VDS` 温度场 | `[完整训练(10ep+)]` + 事后校准 | `SensorFailureBench` 全矩阵 + `CR` + `ECE`（校准前后 mIoU 零波动） | 逐项剥离切换训练、单调锁、非共享头与事后校准的独立贡献 | 深化并升级现有 `M` 路线 |
| **EXP-P3-TTT** | T/F2 (`B6/B21`) | **快权重破盲区与 4D 记忆**：先单帧内扩盲区，再跨帧 `SAM4D` 对齐控短时黑屏 | 单遍 PTv3 vs 单帧 `LaCT` (可见 Update $\rightarrow$ 全帧 Apply) vs 因果 `3-frame` 序列 `LaCT` (vs 简单 EMA) | PTv3 编解码零初始化插入 `LaCT` 块；序列模式按 `SAM4D` 刚体对齐且严禁未来帧 | `[轻量微调(2ep)]` $\rightarrow$ `[完整训练(10ep+)]` | 严格单遍无 TTA `mIoU_inv`、1~3 帧黑屏留存率、`NMP`、Peak VRAM | 检验能否打破 DITR Table 8 `+0.2 pp` 盲区上限及是否超越简单 EMA | 深化现有 `temporal` 路线 |

### 第四阶段：公平对照与独立主干换代基准（不可与兼容权重混表）

| 实验代号 | 归属 | 为什么做 & 验证假设 | 基线与对照组 | 网络改动与具体计算 | 执行层级 | 数据集与核心指标 | 不同结果如何解释 |
|---|---|---|---|---|---|---|---|
| **EXP-P3-LiteArch** | F2/F1 (`B8/B5/B7`) | **下一代轻量化主干上限**：评估 `LitePT-S (12.7M)` + `DINOv3` + `FRNet 1×3` | `PTv3 (46.1M) + DINOv2`（同从头重训预算） vs `LitePT-S + DINOv3` vs `+FRNet 1×3` | 完全独立新主干重训（含 `Concerto 0.2% LoRA` 消融） | `[完整训练(10ep+)]` | 参数量、单帧延迟 (ms)、严格单遍无 TTA mIoU、远距/雾天 IoU | 确立 2026 轻量架构前沿面，与旧权重体系严格隔离汇报 |

### 第五阶段：正常、复杂退化、缺失及跨数据集泛化评测

| 实验代号 | 归属 | 评测对象 | 评测维度 | 执行层级 |
|---|---|---|---|---|
| **EXP-E5** | 全部入选独立模型 | 阶段 1–4 胜出的最佳单机制模型 | ① Clean 6 路（单遍 + TTA）；② `SensorFailureBench` (EMM / RMM 1~5路 / NM)；③ `±0.5°~3°` 外参扰动；④ **SemanticSTF 共同 9 类真实雨雾雪天气** | `[已有权重推理]` / `[跨数据集验证]` |

### 第六阶段：正交有效机制的受控组合实验

> **准入硬门槛**：仅允许将阶段 3 中**已独立证实净增益且在功能去重表中属于正交互补**的模块进行组合，每次只叠加一个正交模块并做去一法（Leave-one-out）消融：
- **组合路线 A（单帧稳固高精度 + 安全闭环）**：`SINDER (B2.1) + UPLiFT (B1.2)` [F1] + `Depth-Splat (B13.1) + SEA-RAFT α (B14.1)` [A] + `UP-Fuse 动态证据 (B15.1) + MSCR/MMPareto (B10/B16)` [Q] + `MetaBEV+SimMLM+MMA-LTS (B18/B20)` [M]。
- **组合路线 B（时空统一引擎）**：在路线 A 的优质特征基础上，接入经过 `EXP-P3-TTT` 验证有效的因果 `LaCT` 快权重（用 `1-U` 作为写入门控），并在 `EXP-E5` 全矩阵上对比路线 A 与路线 B。

### 第七组（第四阶段新增）：高效融合网络与资源受限评测专项（`EXP-EFF-1` 至 `EXP-EFF-5`）

> 详细硬件基准协议、学术创新与 DataLoader 调优划界见 [16_efficient_fusion_and_resource_optimization.md](./16_efficient_fusion_and_resource_optimization.md) 第五节；所有测速必须在统一单卡、固定 `batch=1`、关闭 TTA 下测量并明确披露显卡型号与显存峰值。

| 实验代号 | 对应方案 | 核心验证任务 | 对比基线与独立对照组 | 关键指标 | 当前代码与配置状态 |
|---|---|---|---|---|---|
| **`EXP-EFF-1`** | 基线拆解 / `B29` | 拆解现行 DITR 单帧全链路算力占比并验证真 `0-cam`（跳过读图+DINOv2）真实节省延迟 | 现行伪屏蔽 `0-cam` vs 真跳过纯 3D vs 6 路融合（`Batch=1, 无 TTA`） | 单帧 Latency (ms)、Peak VRAM (MiB)、模块分耗时占比 | **待建推理 profiler 脚本** |
| **`EXP-EFF-2`** | `B26` / `B29` | 检验 `Projection-SPSS` 粗细视觉分块与条件视图跳过对 6 路 ViT 的真实加速比与 `mFP` 防护 | 全图 6 路 DINOv2 vs `Cropr` 硬剪对比 vs `Projection-SPSS` vs 浅层 `ALGM` | 视觉端耗时、Token 删减率、`mFP`、`mIoU_vis` | **纯科研规划（待工程配置）** |
| **`EXP-EFF-3`** | `B1.2` / `B1.5` | 同硬件正面赛马：`UPLiFT-FAST` vs `DiveUp` vs `AnyUp-v2` 在 6 路驾驶反投影下的边界收益与延时 | `Bilinear` vs `AnyUp-v2` vs `UPLiFT-FAST` vs `DiveUp` | 超分单帧耗时 (ms)、VRAM (MiB)、边界 `bIoU` | `B1` 部分原型在 `experiment_registry.py`（未全真 CUDA） |
| **`EXP-EFF-4`** | `B28` (`SpaceCache`) | 连续帧上仅缓存 `Stage 3+4` 的加速比与 `ΔSta` / `ΔDyn` 置信驱逐敏感度测试 | 单帧重算 vs Stage 3+4 `SpaceCache`（年龄+置信驱逐 $\theta=0.85$） | Speedup、跳算 FLOPs%、`ΔStatic` vs `ΔDynamic` | **纯科研规划（依赖时序样本流）** |
| **`EXP-EFF-5`** | `B8.1` / `B27` | `LitePT-S (12.7M)` + `EZ-SP (0.39M)` 超点防溢传播头在低显存下的效率-精准前沿（独立重训） | `PT-v3m1 (46.1M)` vs `LitePT-S (12.7M)` vs `+EZ-SP` 超点扩散头 | 参数量、无 TTA 单遍 Latency/VRAM、`mIoU_inv` | `B8` 仅 CPU mock；`EZ-SP` **待设计** |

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

1. **文献全文未完全获取项（11 篇，严格标定于 [10_literature_index_and_coverage.md](./10_literature_index_and_coverage.md)）**：
   - Stage 2 保留 3 篇：`P31 UniMamba`（IEEE TGRS 2026）、`P60 Sequential IB (SMSN)`（ICLR 2026 Poster）、`P61 IncomSeg`（ESWA 2026）；
   - Stage 4 新增 8 篇有限公开摘要/CVF表核实项：`P65 CamPoint` (CVPR'25)、`P69 DAR-TR-PEFT` (CVPR'25)、`P78 IPFP` (CVPR'26)、`P94 GeoID` (CVPR'26)、`P95 PatchFusion (ISPRS)`、`P96 DynaFusion (IEEE Access)`、`P97 SAG-GNN` (CVPR'26)、`P98 MORE-STEM` (CVPR'26)——**内部未见附录消融/缺失显卡均绝不杜撰填补**。
2. **预印本前沿方法的适用性边界**：
   - `P30 PoinTTT`、`P39 PointGS`、`P41 UP-Fuse`、`P44 MSCR`、`P45 HalluSegBench` 及新增 `P70 DiveUp`、`P75 LRS4Fusion`、`P79 SpaceCache`、`P82 BFANet`、`P85 Mlpfseg`、`P89 PointCSP`、`P90 GAFusion`、`P93 SAL-4D` 均属 arXiv 预印本，其在 nuScenes / SemanticKITTI / SemanticSTF 稀疏点云上的有效性必须由本项目真卡实验裁决。
3. **截至 `5be5a35` 尚未回传或仅有 CPU mock 的项目任务**：
   - `phase4_full_20261130_r01` 队列及早先 `multi_route_20261101_r01` 尾部评测仍待服务器收口回传；
   - `pointcloud_lab/experiment_registry.py`（含 `B1–B25` 原型及 `UP-S14` / `WEATHER` / `MM-SAM` / `SE3` / `EXP-B-MOTION-EMA` 等）与 `phase5_heterogeneous_suite.json`（Phase 5 `P1-A/B/C`, 35 训 / 149 评静态扩展）**目前仅完成 CPU 验证/mock，尚无真实 CUDA 训练回执**。
4. **待实验裁决的关键科学假设**：
   - `ProposalFusion` 垂直 `anchors [0,±2]` vs 水平 `[±2,0]`（待 `EXP-D1` 裁决）；
   - `valid_pool / valid_both` 修复 CUDA 上是否消除 `Non-finite first training loss`（待 `EXP-L1` 实测）；
   - **`EXP-D0` `mIoU_inv` 与 `0-cam` 真跳过视觉前向耗时（待 `EXP-EFF-1` 测算）**；
   - SemanticSTF 真实雨雾雪全量迁移效果（除已取得 CPU 覆盖统计 [EXP-HET-D1](../../../records/experiments/het_d1_semanticstf_val_20261201/README.md) `7.91%/8.80%/9.62%` 外，GPU 分割训练评测仍待 `EXP-E5` / `Phase 5` 实测）。

---

## 四、 研究问题—技术方案—实验编号—配置文件—结果记录全链路映射与实现状态表

> **说明**：严格区分“已有代码 + 已有配置 + 已有结果”、“已有代码 + 已有配置 + 待执行”、“仅有代码原型（缺本轮配置）”与“仅完成科研方案设计（尚未实现代码与配置）”。

| 研究问题 | 突破编号与子方案 | 对应实验编号 | 代码实现位置 | 配置文件 | 结果记录位置 | 当前实现与执行状态 |
|---|---|---|---|---|---|---|
| **Q9 / Q6**（重叠聚合、基线赋值） | `B23.1` / `B9` | `BASE`, `VIEW-MEAN`, `VIEW-FIRST` | 上游 DITR / `pointcloud_lab/run_views.py` | [default_assignment.json](../../../configs/experiments/default_assignment.json), [mean_visible_cameras.json](../../../configs/experiments/mean_visible_cameras.json), [first_visible_camera.json](../../../configs/experiments/first_visible_camera.json) | [view_assignment_fullval_20261101_r02](../../../records/experiments/view_assignment_fullval_20261101_r02/README.md) | **已有代码 + 已有配置 + 已有结果** |
| **Q9 / Q3 / Q4 / Q5**（2 轮多路线筛查与修复） | `B23`, `B25.1`, `B12`, `B18` | `control/gate/mean/dropout/bilinear/local_*/valid_*` | `pointcloud_lab/train.py`, `validity.py`, `sampling.py` | [stage1.json](../../../configs/training/stage1.json), [multi_route_queue.json](../../../configs/training/multi_route_queue.json), [shift_horizontal_4px.json](../../../configs/experiments/shift_horizontal_4px.json) | [finetune_stage1_20261101_r02](../../../records/experiments/finetune_stage1_20261101_r02/README.md), [multi_route_20261101_r01](../../../records/experiments/multi_route_20261101_r01/README.md) | **已有代码 + 已有配置 + 部分已有结果**（`valid_pool/both` 待 CUDA 实测；`+4px` 与 `1/0路` 待回传） |
| **Q9 / Q3**（10 轮正常融合与旧 dropout 合跑） | `B23.1`, `B18.2` | **`EXP-L1`** (`N000`, `mean`, `M0/M1/M11/M2`) | `pointcloud_lab/campaign.py`, `run_training.py` | [proposal_20261126.json](../../../configs/training/proposal_20261126.json), [fusion_with_legacy_10ep.json](../../../configs/training/fusion_with_legacy_10ep.json), [resource_stage1.json](../../../configs/training/resource_stage1.json) | 待回传（尚未启动） | **已有代码 + 已有配置 + 待执行** |
| **Q4**（对应误差 ±3° 筛查） | `B12`, `B14.3` | `alignment_pilot` (`control/p_center/p_offset`) | `pointcloud_lab/proposal_model.py`, `proposal_data.py` | [proposal_alignment_pilot.json](../../../configs/training/proposal_alignment_pilot.json) | 待回传（尚未启动） | **已有代码 + 已有配置 + 待执行** |
| **Q4 / Q5 / Q3**（14 模型混合筛查原型） | `B12–B14`, `B15.3`, `B18` | **`EXP-L2`** (`p_lidar/geom/imgdepth/reject/oneway/shared/blind/asym/neighbor/prior/distill`) | `pointcloud_lab/proposal_model.py`, `proposal_data.py`, `eval_conditions.py` | 暂无本轮统一混合队列 JSON | 暂无 | **已有代码原型 + 缺本轮配置 + 待执行** |
| **Q8**（历史视锥新增覆盖诊断） | `B21` 前置 | **`EXP-D4`** (`view_coverage`) | `pointcloud_lab/view_coverage.py` | 无需训练配置（CLI 参数直传） | 旧 100 帧几何参考：[coverage_overlap_range_pilot100_20261101](../../../records/experiments/coverage_overlap_range_pilot100_20261101/summary.json) | **已有代码 + 无需配置 + 待全量 val 执行** |
| **Q1 / Q5 / Q3**（零训练基线与反事实/缺失摸底） | `B11`, `B10.2` | **`EXP-D0`**, **`EXP-D2`**, **`EXP-D3`** | 基于 `evaluate.py` / `eval_conditions.py` 扩展诊断脚本 | 待建轻量推理评测配置 | 暂无 | **部分已有代码 + 待补诊断脚本 + 尚无结果** |
| **Q4**（`anchors` 正交消融） | `B12.1` | **`EXP-D1`** | 需微调 `proposal_model.py` L95 与扰动评测 | 待建 | 暂无 | **已有方案设计 + 尚未实现新配置** |
| **Q2 / Q4 / Q5**（最小机制验证） | `B2.1`, `B13.1`, `B10.1`, `B16` | **`EXP-M1`**, **`EXP-M2`**, **`EXP-M3`** | 尚未实现（需扩展 `sampling.py` / 损失与优化器） | 待建 | 暂无 | **已有方案设计 + 尚未实现代码与配置** |
| **Q2 / Q4 / Q5 / Q6 / Q3 / Q1 / Q8**（独立机制攻坚） | `B1–B7`, `B9`, `B14–B22` | **`EXP-P1-*`**, **`EXP-P2-*`**, **`EXP-P3-TTT`** | 尚未实现 | 待建 | 暂无 | **已有方案设计 + 尚未实现代码与配置** |
| **Q7 / Q2**（独立换代主干基准） | `B8.1`, `B5.1`, `B7.1` | **`EXP-P3-LiteArch`** | 尚未实现（与旧 `PT-v3m1` 权重不兼容） | 待建 | 暂无 | **已有方案设计 + 尚未实现代码与配置** |
| **全部主线**（跨数据集真实天气泛化与正交组合） | `B1–B31` 胜出模块 | **`EXP-E5`**, **阶段 6 组合** | `pointcloud_lab/semanticstf.py`, `semantic_kitti.py`, `het_coverage.py`（Phase 5 CPU 覆盖统计已完成） | [phase5_heterogeneous_suite.json](../../../configs/training/phase5_heterogeneous_suite.json) | 覆盖统计：[het_d1_semanticstf_val_20261201](../../../records/experiments/het_d1_semanticstf_val_20261201/README.md), [het_p2_sk_native_frame08_20261201](../../../records/experiments/het_p2_sk_native_frame08_20261201/README.md) | **CPU 覆盖统计完成 + GPU 队列仅配置/mock（待 CUDA 实跑）** |
| **效率专项 & 传播深化** (`B1.5/B7.3/B26–B31`) | `B1.5`, `B7.3`, `B26–B31` | **`EXP-EFF-1~5`** | `experiment_registry.py` 含 `B1–B25` 原型；`B26–B31` 尚无工程实现 | 详见 [16](./16_efficient_fusion_and_resource_optimization.md) 与 [17](./17_deep_mechanisms_propagation_and_open_problems.md) | 暂无 | **仅科研深化方案规划（尚未实现新模块代码与配置）** |

