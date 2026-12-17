# 新旧科研方案、证据来源与代码位置统一总索引（三层分级管理）

> **更新日期**：2026-12-17（Round 2 深化完成） · **工作分支**：`gemini` · **清理基线**：`3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5`
> **严格分级口径（遵循第二轮 §7 与 `DEPTH_STANDARD.md`）**：
> - **Tier 3（可执行实验库）**：已具备实际模型源码 + 真实底座（`_rgb_base`/`_ptv3_base`/`_ditr_base`）训练与评测入口 + 配置校验通过 + 机制诊断落盘 + 本地双解释器契约回归验证；**但尚未在服务器真实上游/数据/GPU 上执行 `--probe-batch` 或 50 轮训练，严禁将本地契约通过标为真实科研结论**。
> - **Tier 2（完整科研方案库）**：已完成全部 12 问论证、数学与张量流规格、对照/反证与训练过程数据分析规范，**零代码实现，待用户确认后分批编码**。
> - **Tier 1（科研候选机制库）**：已完成问题定位、历史/文献覆盖核查与证据定级，保留于候选池，待前置实验或数据条件触发。

---

## 一、专题研究文档全景导航（`docs/research/redesign_v2_20261217/`）

| 文档 | 所属阶段 | 核心内容与用途 |
|---|---|---|
| [00_historical_experiments_deep_review.md](00_historical_experiments_deep_review.md) | Round 1 | 95 项历史训练 × 288 项评测 × 归档标签真实源码联合复盘与保留/修改/放弃/重构决策 |
| [01_research_problem_registry.md](01_research_problem_registry.md) | Round 1 | 四方向核心研究问题清单与 Round 1 10 项方案编号登记 |
| [02_image_frequency_guidance_design.md](02_image_frequency_guidance_design.md) | Round 1 | 方向一：`IMG-FREQ-01/02/03` 文献核实、信息损失链、多位置对比与数学结构规格 |
| [03_point_local_geometry_and_backbone_design.md](03_point_local_geometry_and_backbone_design.md) | Round 1 | 方向二：`PT-GEOM-01/02/03` 连续协方差调制、边界竞争反池化、纯 GPU 边界损失与独立 `GeoLitePTNet` |
| [04_cross_modal_correspondence_design.md](04_cross_modal_correspondence_design.md) | Round 1 | 方向三：`ALIGN-CORR-01/02` 完整 4 级 DITR 融合前物理尺度区域匹配、遮挡竞争、Null-Class 拒配与多视角聚合 |
| [05_multimodal_fusion_and_robustness_design.md](05_multimodal_fusion_and_robustness_design.md) | Round 1 | 方向四：`FUSE-SPATIAL-01` 受保护 3D 空间残差融合与 `FUSE-QUAL-02` 双侧质量门控 + AMD |
| [08_round1_code_self_audit.md](08_round1_code_self_audit.md) | **Round 2 阶段一** | 上一轮 10 项方案 10 维逐项代码自检报告（全部 **28 项**确定性代码/契约/数值缺陷与 Batch 7 修复明细） |
| [09_design_critique_and_control_gaps.md](09_design_critique_and_control_gaps.md) | **Round 2 阶段二** | 10 项方案科研逻辑批判、多变量混杂拆解、物理失效边界与 **10 项待确认设计修订（`REV-*`）** |
| [10_historical_and_literature_coverage_matrix.md](10_historical_and_literature_coverage_matrix.md) | **Round 2 阶段三** | 历史 95 训/288 评/归档旧码 + `docs/literature/` v2.2 + `full_training/` 统一 **48 项 8 列覆盖矩阵** |
| [11_expanded_research_candidate_library.md](11_expanded_research_candidate_library.md) | **Round 2 阶段四** | **三层管理体系**：22 项 Tier 1 机制池 + 8 项优先扩充 Tier 2 完整 12 问方案 + 全量训练过程数据分析规范 |
| [07_local_verification_report.md](07_local_verification_report.md) | Round 1 + Round 2 | 本地双解释器回归验证报告 + **未完成真实训练链路与服务器风险清单** |

---

## 二、Tier 3 可执行实验库（Round 1 10 项已于 Batch 7 完成真实底座接线修复 + 仓库既有完整底座）

| 方案编号 | 层级 | 方向 | 核心证据来源 | 实际模型源码 | 真实训练 / 评测入口 | 协议配置 JSON | 直接对照与待补 `REV-*` | 诊断输出文件 | 当前验证状态 |
|---|---|---|---|---|---|---|---|---|---|
| **`IMG-FREQ-01`** | **Tier 3** | 图像多位置频率 | `00`/`02`/`09`；E2+E3+E4/E6 | `full_training/experiments/image/frequency_guidance_positions/{operators,models}.py` | 同目录 `train.py` / `evaluate.py`（全接 `_rgb_base`） | `configs/frequency_positions_50ep.json`（过 `_rgb_base:verify_protocol`） | `_rgb_base` + `ctrl_equal_capacity_nofreq`；**待补 `REV-IMG-01`**（无频率 1/4 高分 CNN 对照等） | `mechanism_diagnostics.jsonl` + `metrics.json`（5 项全接入） | 本地 Py3.13 端到端训/存/重载/评 + Py3.9 CUDA 通过；**服务器真实数据未验** |
| **`IMG-FREQ-02`** | **Tier 3** | 图像×3D 深度阻断 | `00`/`02`/`09`；E2+E3+E4/E6 | `full_training/experiments/image/frequency_guidance_positions/{operators,ditr_hook}.py` | 同目录 `ditr_train.py` / `ditr_evaluate.py`（全接 `_ditr_base`） | `configs/ditr_depth_barrier_freq_50ep.json` | D0 + `content_alpf` + `shuffled_depth_alpf`；**待补 `REV-IMG-02`**（`mean_barrier` + 偏航反证） | `freq_diagnostics.jsonl`（跨深度核衰减比/偏移） | 本地实例作用域契约 + 638× 跨深度衰减通过；**真实 DITR 未验** |
| **`IMG-FREQ-03`** | **Tier 3** | 图像去模糊分频 | `00`/`02`/`09`；E1(M1)+E3+E5 | `full_training/experiments/image/frequency_guidance_positions/{operators,ditr_hook}.py` | `ditr_train.py --mode spatial_freq_deblur` / `ditr_evaluate.py` | `configs/ditr_depth_barrier_freq_50ep.json` | M1 仅暴露 + 原 1×1；**待补 `REV-IMG-03`**（5 臂单因素拆因 + 运动模糊） | `freq_diagnostics.jsonl`（低/高频一致性损失） | 本地双前向分频损失梯度与精确暗光通过；**真实退化评测未验** |
| **`PT-GEOM-01`** | **Tier 3** | 点云编码几何 | `00`/`03`/`09`；E2+E4(L3)+E5 | `full_training/experiments/point/geom_modulated_backbone/{geometry_ops,blocks}.py` | `train.py --arch ptv3_geom` / `evaluate.py`（全接 `_ptv3_base`） | `configs/pt_geom_50ep.json`（过 `_ptv3_base:verify_protocol`） | `P0′` & 现有 `E`；**待补 `REV-PT-01`**（等参零几何控制 + 40 cm 窗口诊断） | `geom_diagnostics.jsonl`（三形态门控/RoPE 熵） | 本地 `PointModule`/`PointNorm`/LR 组/Mix3D 隔离通过；**真实 PTv3+spconv 未验** |
| **`PT-GEOM-02`** | **Tier 3** | 点云竞争解码 | `00`/`03`/`09`；E2+E3+E5 | `full_training/experiments/point/geom_modulated_backbone/{geometry_ops,blocks}.py` | `train.py --arch ptv3_geom --mode bc_unpool\|joint_all` / `evaluate.py` | `configs/pt_geom_50ep.json` | `P0′` & 现有 `U`；**待补 `REV-PT-02`**（等参 `U_matched_capacity`） | `geom_diagnostics.jsonl`（混合父格边界损失/显著性） | 本地纯 GPU 边界损失与 Mix3D `-1` 严格归零通过；**真实 nuScenes 未验** |
| **`PT-GEOM-03`** | **Tier 3** | 独立纯点骨干 | `00`/`03`/`09`；E4(L3)+E5 | `full_training/experiments/point/geom_modulated_backbone/standalone_geolitept.py` | `train.py --arch geolitept` / `evaluate.py`（CE+Lovász+边界损失） | `configs/pt_geom_50ep.json` | PTv3 (`80.62`) & `LitePT-S`；**上机前强建议先施 `REV-PT-03`**（Z-order/Hilbert 升级） | `geom_diagnostics.jsonl`（9.24M/11.03M 全网诊断） | 本地 CPU+CUDA 前反向 + Lovász + ignore=255 通过；**真实 50 轮未验** |
| **`ALIGN-CORR-01`** | **Tier 3** | 融合前区域对应 | `00`/`04`/`09`；E1(L2)+E3+E5 | `full_training/experiments/alignment/ditr_prefusion_correspondence/correspondence.py` | `train.py` / `evaluate.py`（全接 `_ditr_base` + 偏航/横移扰动） | `configs/prefusion_correspondence_50ep.json` | D0（完整 4 级 DITR）；**待补 `REV-AL-01`**（真实 `fx`、坡度安全遮挡、`enc[2]` Query） | `correspondence_diagnostics.jsonl`（偏移/中心率/拒配率） | 本地非切片 `enc`、掩码池化与 15× 省显存契约通过；**真实 DITR 未验** |
| **`ALIGN-CORR-02`** | **Tier 3** | 重叠区多视角 | `00`/`04`/`09`；E1(mean)+E5 | 同上 `correspondence.py`（紧凑重叠缓冲 + `view_scorer`） | `train.py --mode regional_geom_reject_multiview` / `evaluate.py` | `configs/prefusion_correspondence_50ep.json` | `ALIGN-CORR-01c` + **待补 `REV-AL-02`**（零参 `mean` 对照） | `correspondence_diagnostics.jsonl`（6.52% 重叠子集） | 本地紧凑重叠缓冲区 + 偏航评测契约通过；**真实 6.52% 重叠区未验** |
| **`FUSE-SPATIAL-01`** | **Tier 3** | 受保护空间融合 | `00`/`05`/`09`；E1(F2/B9/F0)+E5 | `full_training/experiments/fusion/protected_spatial_fusion/{spatial_fusion,ditr_installer}.py` | `train.py` / `evaluate.py`（Stage 1 冻结点 + 6/3/1/0-cam `--skip-vision`） | `configs/protected_spatial_fusion_50ep.json` | `D0`、`F`、`arm_pointwise_mlp`；**待补 `REV-FU-01`**（等参逐点 + 同码 `24549500` 纯点） | `fusion_diagnostics.jsonl`（`net_correction_breakdown`） | 本地可变 `Point` 快照、Mix3D 40 cm 隔离、冻结 BN 与锥外 0 改动通过；**真实 DITR 未验** |
| **`FUSE-QUAL-02`** | **Tier 3** | 双侧质量与 AMD | `00`/`05`/`09`；E1(L1/M1)+E4(L3)+E5 | `full_training/experiments/fusion/protected_spatial_fusion/{quality,spatial_fusion,ditr_installer}.py` | `train.py --arm arm_dual_quality_amd --use-amd` / `evaluate.py` | `configs/protected_spatial_fusion_50ep.json` | 同 AMD 下 `F-Spatial-Strict`；**待补 `REV-FU-02`**（2×2 矩阵 + 四象限门值审计） | `fusion_diagnostics.jsonl`（`gate_calibration_summary`） | 本地精确暗光衰减、锐度/JS/AMD 与诊断落盘通过；**真实退化/偏移未验** |
| *仓库既有完整底座与基准臂* | **Tier 3**（既有） | 四方向基线与子实验 | `EXPERIMENT_PROPOSALS.md` | `full_training/experiments/{image/_rgb_base,image/rgb_feature_variants,image/rgb_depth_aux,image/rgb_quality_consistency,image/teacher_relation,image/large_image_inference,point/_ptv3_base,point/local_global_encoder,point/parent_child_decoder,point/raw_point_head,point/scan_neighborhood,point/beam_sparsify,point/class_balance,point/ema_training,point/occupancy_aux,point/full_point_model,alignment/geometry_calibration,alignment/learned_matching,fusion/_ditr_base,fusion/invalid_visual_isolation,fusion/point_independent_correction,fusion/scale_division,fusion/frozen_student_correction,datasets/cross_dataset_transfer}/` | 各自目录 `train.py` / `evaluate.py` | 各自 `configs/*.json` | 详见 `EXPERIMENT_PROPOSALS.md` | 各自 `epochs.csv`/`summary.json` | 除 D0/F0 12-15 3 步探针外，均无完整 50 轮服务器回执 |

---

## 三、Tier 2 优先扩充完整科研方案库（待用户确认，尚未编写代码）

| 方案编号 | 层级 | 方向 | 设计文档定位 | 证据来源与分级 | 是否依赖 DITR/PTv3 | 拟新增代码位置（获批后） | 前置依赖 / 查重阻塞 |
|---|---|---|---|---|---|---|---|
| **`IMG-UP-05`** | **Tier 2** | 图像稀疏上采样 | [11_expanded_research_candidate_library.md](11_expanded_research_candidate_library.md) §2.1 | `EXP-D2` [E1] + `AnchorUp`/`UPLiFT`/`NAF`/`AnyUp` [E4, L2/L3] + E6 | **否**（独立/任意 3D 底座） | `full_training/experiments/image/sparse_point_upsampling/` | 可先用冻结 `A01_anyup` / `AnchorUp` 作外部标尺 |
| **`IMG-VFM-04`** | **Tier 2** | 图像 VFM 去偏 | [11_expanded_research_candidate_library.md](11_expanded_research_candidate_library.md) §2.2 | `DITR` Tab.6 + `INSID3` [E4, L3] + E6 | **否** | `full_training/experiments/image/dinov3_svd_debias/` | 服务器离线下载 DINOv3-L 权重 |
| **`PT-CONT-04`** | **Tier 2** | 点云原生连续卷积 | [11_expanded_research_candidate_library.md](11_expanded_research_candidate_library.md) §2.3 | `PointCNN++` (`+3.8 pp`) + `LitePT` [E4, L3] + E6 | **完全独立** | `full_training/experiments/point/continuous_hybrid_backbone/` | 须先在 H100 编译测速 `robbyant-research/pointelligence` |
| **`PT-DISTILL-05`** | **Tier 2** | 训练看图纯点推理 | [11_expanded_research_candidate_library.md](11_expanded_research_candidate_library.md) §2.4 | `p_distill` [E1] + `IPFP` (`81.4`/`71.1`) + `DeepAlign` [E4, L3] + E6 | **推理 100% 纯点** | `full_training/experiments/point/vision_distilled_pure_point/` | `Lite-IPFP` 需离线单目深度或稀疏深度插值 |
| **`ALIGN-HYBRID-03`** | **Tier 2** | 全局+局部混合对应 | [11_expanded_research_candidate_library.md](11_expanded_research_candidate_library.md) §2.5 | L2 [E1] + `geometry_calibration` [E3] + `09` 报告 `REV-AL-01` | 可脱离 DITR / 接任意融合 | `full_training/experiments/alignment/hybrid_global_local_corr/` | **先完成 `BK0017 PatchFusion` 付费墙 PDF L3 查重** |
| **`FUSE-ARCH-03`** | **Tier 2** | **独立轻量融合架构** | [11_expanded_research_candidate_library.md](11_expanded_research_candidate_library.md) §2.6 | `B9`/`EXP-D0` [E1] + `LitePT` Tab.4 悖论 O-A [E4, L3] + E6 | **完全脱离 DITR/PTv3！** | `full_training/experiments/fusion/asym_litept_fusion/` | 建议先跑通官方 `R01 LitePT-S` 或 Z-order `GeoLitePTNet` |
| **`FUSE-AUG-04` + `FUSE-CONFLICT-05`** | **Tier 2** | 跨模态粘贴 & 冲突消歧 | [11_expanded_research_candidate_library.md](11_expanded_research_candidate_library.md) §2.7 | `IAL PieAug` [E4, L4] + `UP-Fuse`/`PanDA` [E4, L3] + `09` 报告 JS 盲区 | 任意多模态融合底座 | `full_training/experiments/fusion/pieaug_and_conflict_gate/` | `PieAug` 需验证 nuScenes 3D 框/簇投影掩码质量 |
| **`ALIGN-FOV-04`** | **Tier 2** | 异构 FOV 拐点 & MoE | [11_expanded_research_candidate_library.md](11_expanded_research_candidate_library.md) §2.8 | `HET` 实测 [E1] + `DITR`/`IPFP`/`Point-MoE`/`Utonia` [E4, L3] | **完全独立**（多库统一） | `full_training/experiments/datasets/heterogeneous_fov_moe/` | 阶段二需 SemanticKITTI 全 08 路径与 SemanticSTF (~7 GB) |

---

## 四、Tier 1 科研候选机制池（保留跟踪，待条件触发）

详见 [11_expanded_research_candidate_library.md](11_expanded_research_candidate_library.md) §1 完整总表：`IMG-SEG-06`（Cityscapes 独立稠密分割，数据条件项）、`IMG-DISTILL-07`（518→378 高分教师蒸馏，先跑 `large_image_inference`）、`IMG-WEAK-08`（点提示扩张 / 稀疏深度辅助）、`PT-SPARSE-06`（远距稀疏/长尾难负/束稀疏/占据辅助整合）、`FUSE-STAGE-06`（从零独立底座编码前/中/解码融合位置研究）、`FUSE-COMP-07`（闭门直通 vs `40 cm` 原型补全决胜，**先完成 `BK0018 IncomSeg` 付费墙 PDF L3 查重**）、时序跨帧记忆与真双向 2D 精炼。
