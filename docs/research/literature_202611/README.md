# 图像与点云融合语义分割：跨领域深度调研总览与导航（第四阶段深化与效率拓展版）

> **调研进度快照（截至 2026 年 12 月 1 日，已对齐最新 `origin/main` `68ee126`）**：
> 在第一至第三阶段 **`61` 篇核心文献（`P01–P61`）**、异构传感器专题 **50 篇文献**及第四阶段 **`37` 篇最新/核心文献（`P62–P98`）**（累计 **`98` 篇**，**`93` 篇全文精读 + `5` 篇非全文**，均不刷篇数）之上，已完成**四条核心主线深化与创新空间分析（含 `B1–B31` 五档创新性分级、反“简单组合”五组实验设计、`phase4_full_20261130_r01` `57/695` 已上传实证剖析、`nuScenes / SemanticKITTI / SemanticSTF / Waymo` 八维数据集与固定前视/随机丢相机对比，以及四条可竞争独立技术路线论证）**，并对齐 `68ee126`（`5bcbf2d` 服务器回执 + `f2da2df` `B26–B31` 阶段代码落地：`propagation.py` / `inference_profile.py` / `temporal_memory.py` / `b27_cross_regions_50ep.json`）。

---

## 一、 文档体系快速导航（全仓库相对路径链接）

| 文件名 | 主题归属 | 核心版本与重点内容 |
|---|---|---|
| **[18_four_track_innovation_and_empirical_synthesis.md](./18_four_track_innovation_and_empirical_synthesis.md)** | **🆕 第五阶段：四条主线深化、创新空间与最新实证综合分析** | 对齐 `68ee126`（`5bcbf2d` `57/695` + `f2da2df` 源码）；**四条主线（融合能力/可靠对应/质量感知/缺失保护）**；**`B1–B31` 五档创新性分级 + 五组反“简单组合”对照**；`L1 10ep / D0(dec3) / D2 / D3 / D4 / TIME-ONLINE(EMA vs fast_weights)` 事实-归因-假设严格切分；**四数据集八维机制对比 + 4 条并列竞争性独立技术路线** |
| **[16_efficient_fusion_and_resource_optimization.md](./16_efficient_fusion_and_resource_optimization.md)** | **第四/五阶段：高效融合架构与源码八问迁移审计（2024–2026）** | **五类效率划分**与**五类覆盖/收益比严格区分**；8 维实测账本与跨任务界限；`B26/B28/B29` **11 项剖析** + §4.5 **`SEPatch3D / ALGM / DiveUp / DynMM / SpaceCache` 源码八问迁移审计**；修订 **`EXP-EFF-1,2,4,5`**（`EFF-3` 并入 `B1 / UP-S14`）及交接清单 |
| **[17_deep_mechanisms_propagation_and_open_problems.md](./17_deep_mechanisms_propagation_and_open_problems.md)** | **第四/五阶段：八方向深化、传播机制与源码/PDF 八问迁移审计** | 对齐 `68ee126`（`57/695` 已上传回执 + `636` 待跑 + `f2da2df` 源码）；**11 类传播机制**；`B27/B30/B31` **11 项剖析** + §3.4 **`EZ-SP / BFANet / IGLOSS / NTN / IPFP` 源码与 CVPR 全文八问迁移审计**；`EXP-P2-BoundaryProp/ProtoMatch`、**10 项指标**与交接详表 |
| **[01_fusion_accuracy_F.md](./01_fusion_accuracy_F.md)** | **主线 F：正常场景融合精度** | 按 **DITR Table 5 & 8** 修正 ScanNet200 (`-3.6 pp`) vs nuScenes (`-0.6 pp`) 认知；引入 `PathFusion` 路径正则、`MSCR` 条件恢复 (`4.85%→34.35%`)、`HalluSegBench` 反事实视觉幻觉审计 |
| **[02_image_branch.md](./02_image_branch.md)** | **主线 F1：图像分支深化** | 贯通 `DINOv2 → DINOv3` (`Gram Anchoring`), `SINDER` (6h奇异值消高范数且高兼容), `AnyUp/UPLiFT` vs `LoftUp` (`3.82` 流形漂移陷阱), `FiT3D` 原特征拼接, `FreqFusion` 与 `Rein++ Tab IV` 抗噪盲区 |
| **[03_point_branch.md](./03_point_branch.md)** | **主线 F2：点云分支深化** | 明确标注 `PT-v3m1` 与 `Sonata/Concerto/Utonia/LitePT` 权重**不兼容红线**；深读 `LitePT-S` (`12.7M` 单遍 `80.4`), `CloudMamba/PCM` 极限, `Concerto 0.2% LoRA`, `FRNet 1×3 水平插值` 与 `PoinTTT` (`LaCT`) |
| **[04_correspondence_A.md](./04_correspondence_A.md)** | **主线 A：跨模态对应不可靠** | 纠偏 `proposal_model.py anchors` 为“强垂直 vs 宽水平先验待消融”而非轴互换 Bug；集成 `AlignMiF GAA` 分级对齐、`RoMa v2`、`SEA-RAFT Eq.2` 重尾降权、`BEVCalib` 与极简单步半径深度 Buffer (`Depth-Splat`) |
| **[05_quality_complementarity_Q.md](./05_quality_complementarity_Q.md)** | **主线 Q：动态质量与真实互补** | 揭秘 `Deep Evidential` 原生 $\beta_k^t$ 非条件静态盲区，提出以 **`UP-Fuse` 漂移场 $U(u,v)$ 动态调制 $\beta_k^t(x)$**；对比 `MMPareto`/`ARL`/`MLA`/`M-SAM`/`FastPID` 优化均衡及 `MURTreeFormer` 冲突区重写 |
| **[06_missing_modality_M.md](./06_missing_modality_M.md)** | **主线 M：缺失相机与置信安全** | **彻底清除未核验 `IncomSeg +0.9%` 断言**；建立 `SensorFailureBench (EMM/RMM/NM)` 矩阵；整合 `MetaBEV` 切换、`SimMLM L_MoFe` 单调下界、`AdaMM` 非共享解码与 `MMA-LTS` 无损事后 `ECE` 安全校准 |
| **[11_spatiotemporal_memory_T.md](./11_spatiotemporal_memory_T.md)** | **新增专题 T：时空与记忆引擎** | 综合 **`PoinTTT` (`1MB LaCT` 快权重在 HOI4D `42.6 > Mamba 39.9`)**、`SAM4D` 自车补偿、`SuperFlow` `t=2` 限界与 `Cutie` 对象记忆，应对室外盲区孤岛与短时相机黑屏困境 |
| **[07_cross_domain_transfer_matrix.md](./07_cross_domain_transfer_matrix.md)** | **十大跨领域自主迁移矩阵** | 坚持“机制演化而非直插拼接”，系统对照每项外域思想的物理成立边界与陷阱 |
| **[08_breakthrough_library.md](./08_breakthrough_library.md)** | **竞争性多假说突破库 (`B1–B22`)** | 为每条主线核心矛盾设计 2–3 套竞争技术假说、诊断判决实验与 22 项清晰编号突破 |
| **[09_expanded_experiments.md](./09_expanded_experiments.md)** | **第二阶段拓展实验路线 (`P0–P3`)** | 对齐 [EXPERIMENT_MASTER.md](../../EXPERIMENT_MASTER.md)，划分零成本诊断 (`P0`)、低阻高兼容 (`P1`)、机理创新 (`P2`) 与架构/时空前瞻 (`P3`) |
| **[10_literature_index_and_coverage.md](./10_literature_index_and_coverage.md)** | **98 篇全索引、出版核实与纠偏台账** | 逐篇给出 `P01–P98` 标识符、客观出版归属、精读/摘要标签（`93/5`）、覆盖度盘点与 `C1–C10` 纠偏日志 |
| **[12_research_problems_and_master_table.md](./12_research_problems_and_master_table.md)** | **第三/四阶段：研究问题库与方案总表 (`B1–B31`)** | 按四档证据等级分类 `Q1–Q10` 研究问题，保留 `B1–B25` 并扩充 **`B1.5 / B7.3 / B15.4 / B21.4 / B26–B31`** |
| **[13_branch_and_fusion_solutions.md](./13_branch_and_fusion_solutions.md)** | **第三/四阶段：三分支方案库与去重原则** | 建立图像、点云、跨模态交互五层递进技术方案库，覆盖 `B1–B31` 独立机制隔离与防堆叠去重表 |
| **[14_cross_domain_transfer_and_temporal_T.md](./14_cross_domain_transfer_and_temporal_T.md)** | **第三阶段：跨领域迁移与时空专题 T** | `M1–M8` 跨领域迁移 12 问深度剖析 + nuScenes 时序 7 项硬核约束核查与 `PoinTTT` 预印本边界界定 |
| **[15_unified_experiment_system_and_plan.md](./15_unified_experiment_system_and_plan.md)** | **第三/四阶段：统一实验体系与效率专项规划** | 统一原有实验、`B1–B31` 新实验、**`EXP-EFF-1,2,4,5` (`EFF-3` 并入 `B1`)** 与 `EXP-P2-BoundaryProp/ProtoMatch`，对齐 `695/208/49` 待核历史回执与 Codex 工程现状 |
| **[sensor_heterogeneity_202611/](../sensor_heterogeneity_202611/README.md)** | **延伸专项（2026-11）：异构传感器与有限视场（50 篇）** | 多数据集传感器配置差异、固定不完整视觉覆盖 (`EXP-HET-D1` SemanticSTF `7.91%` / `EXP-HET-P2-SK` `16.18%`) 与 `Phase 5` 规划 |

---

## 二、 最新科研审视、最新实证与四条独立竞争路线（截至 `68ee126`）

1. **修正对 DITR 基线“问题本质”的误判，结合 `5bcbf2d` (`57/695`) 锚定真实瓶颈**：
   - 在 nuScenes 上，DITR 原生全量四级注入与末级融合仅差 **$-0.6\text{ pp}$ (`83.1 vs 82.5`, Table 5)**；而 **`EXP-D0`（`24` 帧诊断子集，非完整验证集）**进一步揭示：**`unpools[0] = dec3` 最粗解码层才是全局不可见区表征支柱**（仅留 `dec3` 守住 `mIoU_inv -0.48 pp`，唯独删掉 `dec3` 致 `inv -26.29 pp`），且点云几何覆盖在异构配置下差异悬殊（nuScenes `EXP-D4` `6,019` 帧原始点 `55.57%` 覆/`4.71%` 重叠；SemanticKITTI 首帧 `16.18%` 原始点；`SemanticSTF 250 帧 7.91%` 原始点——严禁将点覆盖率低偷换为图像像素冗余高）。
2. **揭示多项“外域直接拼接与剪枝陷阱”与最新反事实证据**：
   - 不能把 `LoftUp` 直接插入冻结探针/既有特征（`AnyUp Tab 5` 暴跌至 `4.27` vs `40.83`）；不能直接将 2D `ALGM` 硬搬进稀疏 3D 点云（`SpaceCache Tab 1` 全崩 `>1pt`）；目标检测研究（`SEPatch3D Tab 7/9`）提示粗暴删 Token 易损害背景负样本（检测 `mFP 35.4% -> 53.2%`，密集分割迁移仍待检验）；`Rein++` 对传感器高斯噪声脆弱（`Tab IV 6.2%–23.0%`）；不应跨全/缺模态无区分共享最终解码头（`AdaMM`）；不能将融合权清零误当物理跳过视觉编码（[RESOURCE_EXPERIMENT_RUNBOOK.md](../../RESOURCE_EXPERIMENT_RUNBOOK.md) L95）；**`EXP-D2`（24 帧子集）**实测前景类别替换后 `car` 仍保持 `96.77%` 而 `pedestrian` 跌至 `69.66%`，**`EXP-L1`（10 轮 `6,019` 帧 clean）**显示 `mean` 稳定提至 **`82.70%`（+0.12 pp）** 而旧 `camera_dropout` 对罕见类 `construction_vehicle` 仍付出 **`-4.00 pp` clean 代价**。
3. **确立四条并列竞争的独立技术创新路线（非简单模块叠加）**：
   - 详见 **[18_four_track_innovation_and_empirical_synthesis.md](./18_four_track_innovation_and_empirical_synthesis.md) §5**，围绕 ① **路线 A（粗层锚定结构解耦+边界防护扩散 `dec3` + `B30/B27/B31`）**、② **路线 B（单相机/极窄视场非对称协同与时序/原型记忆 `B21/B22/B31/EXP-HET`）**、③ **路线 C（证据-校准与反直观退化零破坏防线 `B14/B15/B18/B20`）**、④ **路线 D（真跳过与因果状态复用计算预算重构 `B26/B28/B29`）** 构建并列假设与 5 组反“简单组合”独立对照，待 `phase4_full_20261130_r01` 余下 `636` 节点及 `EXP-EFF` 回传后客观裁判。
4. **代码与实验档案严格隔离声明**：
   - 本文献体系文件均自包含并互链于仓库文档（包括 [BASELINE_AND_DATAFLOW.md](../../BASELINE_AND_DATAFLOW.md)、[EXPERIMENT_MATRIX.md](../../EXPERIMENT_MATRIX.md)、[20261126_proposal_experiments.md](../20261126_proposal_experiments.md) 与 [proposal_model.py](../../../pointcloud_lab/proposal_model.py)）；**本轮调研仅更新 `docs/research/literature_202611/`，零改动 `pointcloud_lab/`、`configs/` 与工程脚本**。
