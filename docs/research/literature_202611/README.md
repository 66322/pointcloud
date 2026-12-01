# 图像与点云融合语义分割：跨领域深度调研总览与导航（第四阶段深化与效率拓展版）

> **调研进度快照（截至 2026 年 12 月 1 日，已对齐最新 `origin/main` `5be5a35`）**：
> 在第一至第三阶段 **`61` 篇核心文献（`P01–P61`）**与异构传感器专题 **50 篇文献**之上，第四阶段围绕**高效融合网络与资源优化（2024–2026）**及**八大方向深化与 11 类可见向不可见语义传播**，增补核查 **`37` 篇最新/核心文献（`P62–P98`）**，全库 `literature_202611/` 累计登记 **`98` 篇**（其中 **`87` 篇完成 `arXiv HTML5` 正文公式/硬件/消融表精读**，**`11` 篇仅读公开摘要 / CVF 公开表 / DOI 核实且均明确标注**），候选突破路线从 `B1–B25` 深化扩充至 **`B1–B31`** 并配套效率专项实验 **`EXP-EFF-1~5`**。

---

## 一、 文档体系快速导航（全仓库相对路径链接）

| 文件名 | 主题归属 | 核心版本与重点内容 |
|---|---|---|
| **[16_efficient_fusion_and_resource_optimization.md](./16_efficient_fusion_and_resource_optimization.md)** | **🆕 第四阶段：高效融合架构与资源优化专项（2024–2026）** | 严格划界算法效率 vs DataLoader 工程；**8 维实测账本（Params/FLOPs/Train/Latency/HW/VRAM/Acc/公平对比）**；涵盖 `LitePT`/`OA-CNNs`/`CamPoint`/`SEPatch3D`/`ALGM`/`MVPruner`/`DiveUp`/`EZ-SP`/`DynMM`/`SpaceCache`/`LADY` 与 **`EXP-EFF-1~5`** |
| **[17_deep_mechanisms_propagation_and_open_problems.md](./17_deep_mechanisms_propagation_and_open_problems.md)** | **🆕 第四阶段：八方向深化、11 类语义传播与创新挖掘** | 对齐 `5be5a35` 现状审计；`BFANet/NTN/BALViT/Mlpfseg/3D-AVS/IGLOSS/LogoSP/PointCSP/QMF/PDF/SAL-4D` **18 项要素精读**；**11 类可见 $\to$ 不可见传播解剖与 4 条竞争路线**；8 方向 7 档研究问题与 3 条硕士核心创新架构 |
| **[01_fusion_accuracy_F.md](./01_fusion_accuracy_F.md)** | **主线 F：正常场景融合精度** | 按 **DITR Table 5 & 8** 修正 ScanNet200 (`-3.6 pp`) vs nuScenes (`-0.6 pp`) 认知；引入 `PathFusion` 路径正则、`MSCR` 条件恢复 (`4.85%→34.35%`)、`HalluSegBench` 反事实视觉幻觉审计 |
| **[02_image_branch.md](./02_image_branch.md)** | **主线 F1：图像分支深化** | 贯通 `DINOv2 → DINOv3` (`Gram Anchoring`), `SINDER` (6h奇异值消高范数且高兼容), `AnyUp/UPLiFT` vs `LoftUp` (`3.82` 流形漂移陷阱), `FiT3D` 原特征拼接, `FreqFusion` 与 `Rein++ Tab IV` 抗噪盲区 |
| **[03_point_branch.md](./03_point_branch.md)** | **主线 F2：点云分支深化** | 明确标注 `PT-v3m1` 与 `Sonata/Concerto/Utonia/LitePT` 权重**不兼容红线**；深读 `LitePT-S` (`12.7M` 单遍 `80.4`), `CloudMamba/PCM` 极限, `Concerto 0.2% LoRA`, `FRNet 1×3 水平插值` 与 `PoinTTT` (`LaCT`) |
| **[04_correspondence_A.md](./04_correspondence_A.md)** | **主线 A：跨模态对应不可靠** | 纠偏 `proposal_model.py anchors` 为“强垂直 vs 宽水平先验待消融”而非轴互换 Bug；集成 `AlignMiF GAA` 分级对齐、`RoMa v2`、`SEA-RAFT Eq.2` 重尾降权、`BEVCalib` 与极简单步半径深度 Buffer (`Depth-Splat`) |
| **[05_quality_complementarity_Q.md](./05_quality_complementarity_Q.md)** | **主线 Q：动态质量与真实互补** | 揭秘 `Deep Evidential` 原生 $\beta_k^t$ 非条件静态盲区，提出以 **`UP-Fuse` 漂移场 $U(u,v)$ 动态调制 $\beta_k^t(x)$**；对比 `MMPareto`/`ARL`/`MLA`/`M-SAM`/`FastPID` 优化均衡及 `MURTreeFormer` 冲突区重写 |
| **[06_missing_modality_M.md](./06_missing_modality_M.md)** | **主线 M：缺失相机与置信安全** | **彻底清除未核验 `IncomSeg +0.9%` 断言**；建立 `SensorFailureBench (EMM/RMM/NM)` 矩阵；整合 `MetaBEV` 切换、`SimMLM L_MoFe` 单调下界、`AdaMM` 非共享解码与 `MMA-LTS` 无损事后 `ECE` 安全校准 |
| **[11_spatiotemporal_memory_T.md](./11_spatiotemporal_memory_T.md)** | **新增专题 T：时空与记忆引擎** | 综合 **`PoinTTT` (`1MB LaCT` 快权重在 HOI4D `42.6 > Mamba 39.9`)**、`SAM4D` 自车补偿、`SuperFlow` `t=2` 限界与 `Cutie` 对象记忆，一举突破室外 `44.45%` 盲区孤岛与短时相机黑屏困境 |
| **[07_cross_domain_transfer_matrix.md](./07_cross_domain_transfer_matrix.md)** | **十大跨领域自主迁移矩阵** | 坚持“机制演化而非直插拼接”，系统对照每项外域思想的物理成立边界与陷阱 |
| **[08_breakthrough_library.md](./08_breakthrough_library.md)** | **竞争性多假说突破库 (`B1–B22`)** | 为每条主线核心矛盾设计 2–3 套竞争技术假说、诊断判决实验与 22 项清晰编号突破 |
| **[09_expanded_experiments.md](./09_expanded_experiments.md)** | **第二阶段拓展实验路线 (`P0–P3`)** | 对齐 [EXPERIMENT_MASTER.md](../../EXPERIMENT_MASTER.md)，划分零成本诊断 (`P0`)、低阻高兼容 (`P1`)、机理创新 (`P2`) 与架构/时空前瞻 (`P3`) |
| **[10_literature_index_and_coverage.md](./10_literature_index_and_coverage.md)** | **98 篇全索引、出版核实与纠偏台账** | 逐篇给出 `P01–P98` 标识符、客观出版归属、精读/摘要标签、覆盖度盘点与 `C1–C9` 纠偏日志 |
| **[12_research_problems_and_master_table.md](./12_research_problems_and_master_table.md)** | **第三/四阶段：研究问题库与方案总表 (`B1–B31`)** | 按四档证据等级分类 `Q1–Q10` 研究问题，保留 `B1–B25` 并扩充 **`B1.5 / B7.3 / B26–B31`** |
| **[13_branch_and_fusion_solutions.md](./13_branch_and_fusion_solutions.md)** | **第三/四阶段：三分支方案库与去重原则** | 建立图像、点云、跨模态交互五层递进技术方案库，覆盖 `B1–B31` 独立机制隔离与防堆叠去重表 |
| **[14_cross_domain_transfer_and_temporal_T.md](./14_cross_domain_transfer_and_temporal_T.md)** | **第三阶段：跨领域迁移与时空专题 T** | `M1–M8` 跨领域迁移 12 问深度剖析 + nuScenes 时序 7 项硬核约束核查与 `PoinTTT` 预印本边界界定 |
| **[15_unified_experiment_system_and_plan.md](./15_unified_experiment_system_and_plan.md)** | **第三/四阶段：统一实验体系与效率专项规划** | 统一原有实验、`B1–B31` 新实验与 **`EXP-EFF-1~5`**，明确对齐 `5be5a35` CPU mock 现状与真实 CUDA 待测台账 |
| **[sensor_heterogeneity_202611/](../sensor_heterogeneity_202611/README.md)** | **延伸专项（2026-11）：异构传感器与有限视场（50 篇）** | 多数据集传感器配置差异、固定不完整视觉覆盖 (`EXP-HET-D1` SemanticSTF `7.91%` / `EXP-HET-P2-SK` `16.18%`) 与 `Phase 5` 规划 |

---

## 二、 最新科研审视与高效深化决策要点（截至 `5be5a35`）

1. **修正对 DITR 基线“问题本质”的误判，锚定真正的室外瓶颈**：
   - 在 nuScenes 稀疏驾驶数据集上，末级融合对比原四级注入仅差 **$-0.6\text{ pp}$ (`83.1 vs 82.5`, Table 5)**，真正被忽略的瓶颈在于 **DITR Table 8** 披露的“室外不可见区域几乎零信息传播（SemanticKITTI 仅 **`+0.2 pp`**）”以及高达 `44.45%` (nuScenes) / `83.8%` (KITTI `08/000000`) / `92.09%` (SemanticSTF) 点云根本没有当下相机对应。
2. **揭示多项“外域直接拼接与剪枝陷阱”**：
   - 不能把 `LoftUp` 直接插入冻结探针/既有特征（`AnyUp Tab 5` 暴跌至 `4.27` vs `40.83`）；不能直接将 2D `ALGM` 硬搬进稀疏 3D 点云（`SpaceCache Tab 1` 全崩 `>1pt`）；不能直接做 2D Token 硬剪枝（`SEPatch3D Tab 7/9` 致 `mFP` 从 `35.4% -> 53.2%`）；不能忽略 `Rein++` 对传感器高斯噪声脆弱（`Tab IV 6.2%–23.0%`）；不能跨全/缺模态共享解码头权重（`AdaMM`）；不能将现有仅做特征掩膜的伪 `0-cam` 误当零图像部署耗时（[RESOURCE_EXPERIMENT_RUNBOOK.md](../../RESOURCE_EXPERIMENT_RUNBOOK.md) L95）。
3. **确立“真互补 + 防溢出传播 + 学术算力效率”三大深化方向**：
   - 详见 [16_efficient_fusion_and_resource_optimization.md](./16_efficient_fusion_and_resource_optimization.md) 与 [17_deep_mechanisms_propagation_and_open_problems.md](./17_deep_mechanisms_propagation_and_open_problems.md)，围绕 ① **`EZ-SP/BFANet` 边界阻断 + `IGLOSS/NTN/LaCT` 双轨门控盲区传播**、② **“高画质≠高收益”增量价值门 + `Sequential IB / SimMLM / MMA-LTS` 保底**、③ **`Projection-SPSS + UPLiFT-FAST/DiveUp + LitePT-S + Stage 3/4 SpaceCache` 高效引擎** 构建三条竞争验证路线，并在服务器取得实测回执后客观裁判。
4. **代码与实验档案严格隔离声明**：
   - 本文献体系文件均自包含并互链于仓库文档（包括 [BASELINE_AND_DATAFLOW.md](../../BASELINE_AND_DATAFLOW.md)、[EXPERIMENT_MATRIX.md](../../EXPERIMENT_MATRIX.md)、[20261126_proposal_experiments.md](../20261126_proposal_experiments.md) 与 [proposal_model.py](../../../pointcloud_lab/proposal_model.py)）；**本轮调研仅更新 `docs/research/literature_202611/`，零改动 `pointcloud_lab/`、`configs/` 与工程脚本**。
