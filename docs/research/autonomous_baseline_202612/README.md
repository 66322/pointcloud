# 2025–2026 新一轮深度文献调研、DITR 架构审查与自主网络基线设计总索引

> **科研专题目录**：`docs/research/autonomous_baseline_202612/`
> 调研由 `26c4891` 补充，已纳入 main。沿用 `fd2b185` 研究基座和 2026-12-02 21:00:54 正式回执。 [增量文献与项目对应](15_incremental_evidence_20261203.md) · [项目验收](../../../records/analyses/integration_acceptance_20261203.md)
> **基准日期**：2026-12-02（保留 2026-12-01 调研基座并增补 `P201–P248` 问题驱动深化专题）

---

## 任务书第九章“全部 18 项科研文档”与本目录精确映射表

| §9 清单项 | 任务书指定交付内容 | 对应文件路径与简要内容覆盖 |
| :---: | :--- | :--- |
| **1** | 新一轮文献调研总体规划 | [00_research_plan_and_synthesis.md](./00_research_plan_and_synthesis.md)（§1 研究触发、七步规划与防偏见原则） |
| **2** | 期刊与会议检索范围及进度记录 | [01_retrieval_progress_and_master_index.md](./01_retrieval_progress_and_master_index.md)（§1 完整 10 大数据源 API/目录检索台账，如实标注 OpenAlex/OpenReview/DBLP 受阻边界；§2 去重统计） |
| **3** | 2025—2026 年完整论文调研总表 | [01_retrieval_progress_and_master_index.md](./01_retrieval_progress_and_master_index.md)（§3 `P152–P200` & §4 `P201–P248` 分类状态总表）+<br>[01b_paper_survey_cards_2025_2026.md](./01b_paper_survey_cards_2025_2026.md)（`P152–P200`，严标 `P198–P200` 仅初步筛选）+<br>[01c_extended_cards_2025_2026_p201_plus.md](./01c_extended_cards_2025_2026_p201_plus.md)（`P201–P248` 48 篇问题驱动零重复全口径精读卡片） |
| **4** | 图像分支优化专题 | [02_track1_image_branch.md](./02_track1_image_branch.md)（主线一 15 细分方向 + 6 问有据裁决：`DINOv3/C-RADIOv4/NAF/ViT-Up/EoMT/INSID3/GeoLoRA`） |
| **5** | 点云分支优化专题 | [03_track2_point_branch.md](./03_track2_point_branch.md)（主线二 16 细分方向 + 6 问；**严分纯结构创新 (`LitePT/VaViT/SPCNet/PT-WNO`) vs 预训练权重红利 (`Utonia/Concerto`) 与 `BN/LN` 冲突**） |
| **6** | 跨模态融合架构专题 | [04_track3_cross_modal_fusion.md](./04_track3_cross_modal_fusion.md)（主线三 20 细分方向 + 7 问：`IAL/DA-FSS/IPFP/GeoFree/CoRiM/DFormerv2/CBC-SLP/MoBaNet`） |
| **7** | 多数据集与传感器适应专题 | [05_track4_dataset_sensor_adaptation.md](./05_track4_dataset_sensor_adaptation.md)（主线四 8 核心集全 16 项口径核查 + **严格区分 7 类非同因受限机制** + 8 问 + **`UnifiedSample`** 统一变视角无 2D GT 契约） |
| **8** | 训练策略与学习机制专题 | [06_track5_training_strategies.md](./06_track5_training_strategies.md)（主线五 19 细分方向 + 7 问：`ConD/RobustSeg/PanDA/MCRM/STARS/CleverDistiller/MuDDoS/HAS-KD/CoLLiS/GeoID/D3CTTA/TTT-KD`） |
| **9** | 其他领域技术迁移专题 | [07_track7_cross_domain_transfer.md](./07_track7_cross_domain_transfer.md)（主线七 RGB-D/遥感/医学/3DGS/整流流/抗噪/局配对 逐条完成 **9 项迁移论证**） |
| **10** | DITR 网络架构与代码审查报告 | [08_ditr_audit_and_existing_expts.md](./08_ditr_audit_and_existing_expts.md)（§1 主线六 **全 25 项设计维度 × 8 问审计**，基于 `DITR v2` & 官方源码 `utils.py/dinov2.py/nuscenes.py/waymo.py/ptv3m1_image.py` 揭示 4 大真实代码 Bug） |
| **11** | 现有实验与新方法对应关系 | [08_ditr_audit_and_existing_expts.md](./08_ditr_audit_and_existing_expts.md)（§2 映射 `pointcloud_lab/`、`Phase 4 (695)`、`EXP-L1/D0/D2/D3/D4/TIME-ONLINE/HET` 与 `B0–B37` 至新体系） |
| **12** | 候选技术总表 | [09_candidate_tech_screening_and_conflicts.md](./09_candidate_tech_screening_and_conflicts.md)（**全部归入 12 类归属**，汇总 `B0–B37` 与 `C01–C26`，附冲突禁忌/重叠冗余/真互补矩阵） |
| **13** | 自主网络基线设计方案 | [10_autonomous_baseline_designs.md](./10_autonomous_baseline_designs.md)（**`Plan A (DITR-Plus)`**、**`Plan B (D²EF 双专家解耦)`**、**`Plan C (PCOI-Net 图像可选统一主干)`** 及 **`Plan C-Fast (室外 VaViT)`**，各配 ASCII 结构图、张量形状流及全 **16 项规格**） |
| **14** | 新一轮实验总体规划 | [11_phased_experiment_master_plan.md](./11_phased_experiment_master_plan.md)（§1–3，§5：`CTRL-01..11`、`14` 控变量、`20` 评估指标绑定假设、预训练泄漏规范） |
| **15** | 分阶段实验规划 | [11_phased_experiment_master_plan.md](./11_phased_experiment_master_plan.md)（§4：`STAGE1-*..STAGE7-*` 共 36 项去重不碰撞实验与晋级判据） |
| **16** | 实验登记及结果管理文件 | [11_phased_experiment_master_plan.md](./11_phased_experiment_master_plan.md)（§6 标准 10 项回执模版与初始去重排队队列台账；执行结果另落 `records/experiments/`） |
| **17** | 研究结论汇总 | [00_research_plan_and_synthesis.md](./00_research_plan_and_synthesis.md)（§2 **第十章全部 16 项终局核心问题**实证裁决与“工程优化 vs 硕士论文创新点”严格划界） |
| **18** | Handoff 交接文档 | [12_handoff_autonomous_baseline_202612.md](./12_handoff_autonomous_baseline_202612.md)（跨机接手六步运行路线与 GPU 0/1 安全规范；并在 [../../HANDOFF.md](../../HANDOFF.md) 建立双向索引） |
| **19** | 自主基线可执行性与资源冻结核查 | [13_execution_and_resources_20261202.md](./13_execution_and_resources_20261202.md)（`51ed4c0` 四层成熟度矩阵、CPU 替身测试 247 项回执及 LitePT/DINOv3/Pointcept 官方资产字节与阻塞清单） |
| **20** | 五大核心研究专题深度论证与撞车审计 | [14_deep_research_five_themes_20261202.md](./14_deep_research_five_themes_20261202.md)（强纯 3D 增量边界、冻结 vs 需训图像优化二分、Plan A–C 撞车新颖性差量、$V=0..N$ 统一公式、8 项 7 要素证伪验证总案） |
