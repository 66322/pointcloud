# 图像与点云融合语义分割：跨领域深度调研总览与导航（第二阶段深化版）

> **调研进度快照（截至 2026 年 11 月 29 日）**：
> 在第一阶段初步调研框架之上，本阶段对跨 **7 大研究分支/方向（`F` 正常融合、`F1` 图像分支、`F2` 点云分支、`A` 特征对应、`Q` 动态质量与互补、`M` 模态缺失与校准、`T` 时空与快权重记忆）** 的 **61 篇核心文献（其中 `58 篇`已完成 `arXiv HTML5` 正文公式/图表精读，`DITR` 与 `PTv3/Sonata/Concerto/Utonia/LitePT` 均已逐行源码核查；仅 `3 篇`受付费/出版周期限制标注“仅摘要与 DOI/OpenReview 核实”）** 进行了技术演进拆解、陷阱审查与自主机制演化推演，并完成了第一阶段所有已知 factual/归因/路径瑕疵的清理。

---

## 一、 文档体系快速导航（全仓库相对路径链接）

| 文件名 | 主题归属 | 第二阶段核心升级与重点内容 |
|---|---|---|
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
| **[10_literature_index_and_coverage.md](./10_literature_index_and_coverage.md)** | **61 篇全索引与第一阶段纠偏账本** | 逐篇给出 DOI/arXiv 标识符、客观出版归属、精读/摘要深度标签、顶会期刊覆盖度盘点与 `C1–C7` 历史勘误台账 |
| **[12_research_problems_and_master_table.md](./12_research_problems_and_master_table.md)** | **第三阶段：研究问题库与方案总表** | 按四档证据等级分类 `Q1–Q10` 研究问题（含 9 项必答），建立保留 `B1–B22` 并扩展至 `B25` 的 11 列竞争方案总表 |
| **[13_branch_and_fusion_solutions.md](./13_branch_and_fusion_solutions.md)** | **第三阶段：三分支方案库与去重原则** | 建立图像、点云、跨模态交互五层递进技术方案库（含通俗解释），确立独立机制隔离与功能去重表 |
| **[14_cross_domain_transfer_and_temporal_T.md](./14_cross_domain_transfer_and_temporal_T.md)** | **第三阶段：跨领域迁移与时空专题 T** | `M1–M8` 跨领域迁移 12 问深度剖析 + nuScenes 时序 7 项硬核约束核查与 `PoinTTT` 预印本边界界定 |
| **[15_unified_experiment_system_and_plan.md](./15_unified_experiment_system_and_plan.md)** | **第三阶段：统一六阶段实验体系** | 统一原有实验与 `B1–B25` 新实验至六阶段体系，明确执行层级、DAG 依赖、GPU 0/1 计划与未核实台账 |
| **[sensor_heterogeneity_202611/](../sensor_heterogeneity_202611/README.md)** | **延伸专项（2026-11）：异构传感器与有限视场** | 多数据集传感器配置差异、固定不完整视觉覆盖（vs 随机缺失）、DITR 硬编码审计与 `EXP-HET-*` 实验规划 |

---

## 二、 第二阶段最关键的五项科研审视结论（核心决策点）

1. **修正对 DITR 基线“问题本质”的误判，锚定真正的室外瓶颈**：
   - 在 nuScenes 稀疏驾驶数据集上，末级融合对比原四级注入仅差 **$-0.6\text{ pp}$ (`83.1 vs 82.5`, Table 5)**，真正被忽略的瓶颈在于 **DITR Table 8** 披露的“室外不可见区域几乎零信息传播（SemanticKITTI 仅 **`+0.2 pp`**）”以及高达 `44.45%` 点云根本没有当下相机对应。这直接决定了单帧改进极限受封，而引入 **PoinTTT (`LaCT`)**、**FRNet `1×3` 激光旁路** 或 **时序自车位姿补偿** 才具备高区分度学术跃升空间。
2. **揭示多项看似顺理成章的“外域直接拼接陷阱”**：
   - 不能把 `LoftUp` 直接插入冻结探针/既有特征（`AnyUp Tab 11` 暴跌至 `3.82`）；不能忽略 `Rein++` 对传感器高斯噪声的极度脆弱（`Tab IV 6.2%–23.0%`）；不能照搬 `PointGS` 150 视角重构进入单帧实时系统；不能共享全/缺模态解码权重（`AdaMM Sec. 3`）；不能使用未加动态条件的原生 `Deep Evidential` $\beta_k^t$ 应付暗夜。
3. **确立四条绝对必要的“防伪协同与安全诊断标尺”**：
   - 所有后续实验均需从单一 `mIoU` 拓展为 **`mIoU_vis / mIoU_inv`**（拆分盲区）、**单遍无 TTA**（剔除切块投票水分）、**`MSCR` 条件恢复率** 与 **`SimMLM` 反直觉退化率 `CR`**（确保融合绝不劣于单雷达），配合 **`SensorFailureBench (EMM/RMM/NM)` + `MMA-LTS ECE`**。
4. **两条不同风险偏好的高性价比研发进路**：
   - **稳妥高确定性单帧路径**：`SINDER + UPLiFT/AnyUp` (`F1`) + `Depth-Splat + SEA-RAFT 重尾 α` (`A`) + `UP-Fuse 动态条件证据融合 + MSCR/MMPareto` (`Q/F`) + `MetaBEV+MoFe+MMA-LTS` (`M`)——几乎全部**平滑兼容已有 `PT-v3m1` + `DINOv2` 体系**，单变量清晰、消融故事紧密。
   - **高创新度核心统一引擎路径**：在 `PTv3` 编解码零初始化嫁接 **`PoinTTT LaCT` 快权重**（单帧可见块$\rightarrow$全景扩散 + 跨帧 `SAM4D` 补偿 4D 流），同时在独立非兼容分支上对标 **`LitePT-S (12.7M) + DINOv3`** 验证下一代轻量标杆上限。
5. **代码与实验档案隔离保证**：
   - 本文献体系文件均自包含并互链于仓库文档（包括 [BASELINE_AND_DATAFLOW.md](../../BASELINE_AND_DATAFLOW.md)、[EXPERIMENT_MATRIX.md](../../EXPERIMENT_MATRIX.md)、[20261126_proposal_experiments.md](../20261126_proposal_experiments.md) 与 [proposal_model.py](../../../pointcloud_lab/proposal_model.py)）；本轮调研未改动任何仓库代码或训练配置。
