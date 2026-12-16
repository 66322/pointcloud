> **历史专题调研（2026-11，已冻结）**：本目录为 2026 年 11 月的叙事式文献调研（P01–P151、B1–B37、Q1–Q16 等旧编号），仅作历史依据保留，**不再新增或修订记录**。新文献记录、证据等级、查重与检索批次统一使用唯一活跃文献库 [`docs/literature/`](../../literature/README.md)（v2.2，`26-*` 编号，`L0–L4` 阅读等级）。两套编号不合并；旧 P/B/Q 编号在历史文档与 `records/` 中继续有效。编号对照与导航见 [`docs/research/README.md`](../../../README.md)。
>
> 注：本目录内部分链接（如 `../../HANDOFF.md`）指向已停用的旧交接入口；当前状态请看 [`docs/STATUS.md`](../../STATUS.md)，历史交接见 [`docs/archive/handoff_log.md`](../../archive/handoff_log.md)。

# 图像与点云融合语义分割：跨领域深度调研总览与导航（第六阶段单模态与跨领域拓展版）

> **调研进度快照（初稿基于 `95441d5`，Phase 5 实施状态见 [交接](../../HANDOFF.md)）**：
> 在第一至第五阶段 **`98` 篇核心多模态/效率文献（`P01–P98`，`93` 全文 + `5` 摘要/DOI）** 及异构专题 **`50` 篇文献**之上，第六阶段新扩**二维视觉与三维点云单模态前沿 + 跨领域可迁移方法 `53` 篇（`P99–P151`，`52` 全文 + `1` DOI/摘要，累计主池 `151` 篇：`145` 全文 / `6` 非全文）**，并完成 **DITR/PTv3 全链路 `16` 环节源码剖析（实证上游已启用 `dinov2-reg4` 与 `SerializedPooling(image_feat, reduce="max")` 非对称零截断效应）**、六大跨领域迁移十问审核、与 `B1–B31` 严格去重的 **`B32–B37`** 候选项及 **`EXP-UNI-1..6`** 对照设计。

---

## 一、 文档体系快速导航（全仓库相对路径链接）

| 文件名 | 主题归属 | 核心版本与重点内容 |
|---|---|---|
| **[19_unimodal_vision_and_pointcloud_research.md](./19_unimodal_vision_and_pointcloud_research.md)** | **🆕 第六阶段：二维视觉与三维点云单模态深度调研 + DITR/PTv3 `16` 环节源码剖析** | 新增 **`P99–P151`**（`52` 全文 + `1` DOI/摘要）；**2D 九大子领域（`§2.1–2.9`）+ 3D 九大子领域（`§3.1–3.9`，重点深化 `§3.4` 采样/体素/池化/反池化）**；面向初学者术语导读 + 18 列表格；**16 环节源码真实数据流剖析（含 `dinov2-reg4`、`GridSample` 与 `MaxPool` 混合输入的负通道截断）** |
| **[20_cross_domain_transfer_and_new_research_problems.md](./20_cross_domain_transfer_and_new_research_problems.md)** | **🆕 第六阶段：跨领域方法十问迁移评估、`B32–B37` 去重库与验证实验设计** | **六大跨领域十问逐项评估 + 迁移限制与独立对照**；四条主线+三专项 **`Q11–Q16`** 新问题与**六档创新定级**；**`B32–B37`** 与已有子机制的映射；复用既有体系的 **`EXP-UNI-1..6`**（含 **2D vs 3D vs 融合**同预算净收益公平对比） |
| **[18_four_track_innovation_and_empirical_synthesis.md](./18_four_track_innovation_and_empirical_synthesis.md)** | **第五阶段：四条主线深化、创新空间与最新实证综合分析** | 对齐 `phase4_full_20261130_r01` `57/695` 冻结回执；**四条主线**；**`B1–B31` 五档创新性分级 + 五组反“简单组合”对照**；`L1 10ep / D0(dec3) / D2 / D3 / D4 / TIME-ONLINE(EMA vs fast_weights)` 事实-归因-假设严格切分；**四数据集八维机制对比 + 4 条并列竞争路线** |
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
| **[10_literature_index_and_coverage.md](./10_literature_index_and_coverage.md)** | **151 篇全索引、出版核实与纠偏台账** | 逐篇给出 `P01–P151` 标识符、客观出版归属、精读/摘要标签（`145/6`）、覆盖度盘点与 `C1–C11` 纠偏日志 |
| **[12_research_problems_and_master_table.md](./12_research_problems_and_master_table.md)** | **第三至六阶段：研究问题库与方案总表 (`B1–B37`)** | 按四档证据等级分类 `Q1–Q10` + 拓展 `Q11–Q16`，保留 `B1–B31` 并严格去重增补 **`B32–B37`** |
| **[13_branch_and_fusion_solutions.md](./13_branch_and_fusion_solutions.md)** | **第三至六阶段：三分支方案库与去重原则** | 建立图像、点云、跨模态交互五层递进技术方案库，覆盖 `B1–B37` 独立机制隔离与防堆叠去重表 |
| **[14_cross_domain_transfer_and_temporal_T.md](./14_cross_domain_transfer_and_temporal_T.md)** | **第三阶段：跨领域迁移与时空专题 T** | `M1–M8` 跨领域迁移 12 问深度剖析 + nuScenes 时序 7 项硬核约束核查与 `PoinTTT` 预印本边界界定 |
| **[15_unified_experiment_system_and_plan.md](./15_unified_experiment_system_and_plan.md)** | **第三至六阶段：统一实验体系与效率专项规划** | 统一原有实验、`B1–B37`（含 `EXP-UNI-1..6`）、`EXP-EFF-1,2,4,5` 与 `EXP-P2-BoundaryProp/ProtoMatch`，对齐 `695` 冻结队列与工程现状 |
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

## 三、 与 2026-12 自主基线与 2025–2026 扩展文献 (`P152–P200`) 的增量衔接

- 在保留既有 `P01–P151` 与 `B0–B37` 成果原封不动基础上，面向“摆脱 DITR 架构定式、深度审核 2025–2026 新图像/点云骨干与跨领域方法迁移及设计自主网络基线 `Plan A/B/C`”的新一轮延伸专题已建档于：**[docs/research/autonomous_baseline_202612/README.md](../autonomous_baseline_202612/README.md)**（严格去重并补充 **`P152–P200`** 与 **`C01–C26`**）；并在此基础上于 2026-12-02 按五大研究专项再次增补 **`P201–P248`**（`48` 篇 `0` 重复）与 **`C27–C42`**，详见 **[01c 扩展卡片库](../autonomous_baseline_202612/01c_extended_cards_2025_2026_p201_plus.md)** 与 **[五大专题论证](../autonomous_baseline_202612/14_deep_research_five_themes_20261202.md)**。
