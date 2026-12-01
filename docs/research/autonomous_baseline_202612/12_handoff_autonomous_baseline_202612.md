# 跨机研究交接文档：自主网络基线设计与 2025–2026 文献深化体系（`2026-12-01`）

> **交接定位**：本文件为专题 `docs/research/autonomous_baseline_202612/` 的第 **18 项**核心成果，供后续在本机、另一台研究电脑或自动化执行终端无损无缝接续开展工程实现与 `GPU 0 / GPU 1` 实测。
> **所属分支**：`survey/eval-rules-revision-202612`（继承 `a369567`，已含 `origin/main` `7e6558e`、`03e8cb0` 与 `STAGE1/2/4` 首批执行协议，并按 **2026-12-02 科研评价与筛选新规** 完成反误删复审；严禁覆盖既有科研事实或改动活动 `Phase 4 (695)` 服务器队列与核心训练代码）。

---

## 一、截至本轮结束已完成的确定成果清单

1. **已完成（`100%` 文献、审查、架构与实验蓝图阶段，零修改上游训练运行代码）**：
   - **文献普查与 `P152–P200` 建档**：跨 CVF (`12,205` 条初筛 `1,633`)、PMLR (`3,594` 条初筛 `169`)、Crossref 27 刊、arXiv 3 轮、S2 Citations (`194`) 与 HF Papers (`50`) 严格去重并诚实登记受阻 source（OpenAlex 429、OpenReview 403、DBLP Anubis PoW 人机挑战未绕过）；建成包含 **49 篇 2025–2026 新文献 (`P152–P200`)** 完整 **28 字段 + 9 项重点精读解析** 总集（严格标记 `P198–P200` 为 `仅完成初步筛选(无全文)`），归档于 [01_retrieval](./01_retrieval_progress_and_master_index.md) 与 [01b_cards](./01b_paper_survey_cards_2025_2026.md)。
   - **七条研究主线专论与跨领域迁移评估**：完成主线一图像 (`15` 向 6 问)、主线二点云 (`16` 向 6 问，严分结构 vs 权重与 `BN vs LN` 张力)、主线三融合 (`20` 向 7 问)、主线四多数据集 (`8` 核心集 `16` 项参数+`7` 类因果解耦+`8` 问)、主线五训练策略 (`19` 向 7 问)、主线七跨领域迁移（全部 9 问逐项分析），对应文档 [02](./02_track1_image_branch.md)–[07](./07_track7_cross_domain_transfer.md)。
   - **主线六 DITR 25 项深审与既有代码/实验对应映射**：联合 `ditr_v1_v2_diff.txt`（3DV 2026 `v2`）、上游 `ditr_f66d1da_cpu_contract/`（`utils.py / dinov2.py / nuscenes.py / waymo.py / semantic_kitti.py`）与本项目 [phase4_full_20261130_r01](../../../records/experiments/phase4_full_20261130_r01/README.md) (`57/695`) 揭示 4 处源码 Bug 并与 `B0–B37`、79 个 `EXP-*` 精确对接 -> [08_ditr_audit](./08_ditr_audit_and_existing_expts.md)。
   - **12 类候选技术筛选与禁忌矩阵**：收录既有 `B0–B37` 及新增 `C01–C26`，划定“冲突禁忌 / 重叠冗余 / 真互补”决策红线 -> [09_screening](./09_candidate_tech_screening_and_conflicts.md)。
   - **自主网络基线（Plan A / B / C / C-Fast）全 16 项规格** 与 **Stages 1–7 不重号实验总纲（`STAGE1-*..STAGE7-*`）**：已完成全部设计，无碰撞融入实验注册协议 -> [10_designs](./10_autonomous_baseline_designs.md) 与 [11_plan](./11_phased_experiment_master_plan.md)。
   - **16 项终局回答汇总与论文创新分割**：见 [00_research_plan_and_synthesis.md](./00_research_plan_and_synthesis.md)。

2. **尚未动工且必须紧接核实的事项（明确交接界线）**：
   - 服务器上 **`Phase 4 (695)`** 截止 `2026-12-01 16:18:13` 已报 `57/695` 终态、GPU 0/1 仍有 `uniform_camera_dropout` 与 `camera_dropout_half` 训练及配套 `3/1/0` 路评测待回传 -> **接手时第一步是收集新回执并绝对不可干扰该在跑队列！**
   - **`Stages 1–7` 全部 36 项实验均属已规划待执行态**，本轮特意遵守“先调研方案、不贸然写大批量训练代码”规定，**尚未编写 `LitePT-S / VaViT / Sparse ViT-Up / CoRiM / Plan C` 正式大型 PyTorch 训练代码**（除后续零训练诊断外）。

---

## 二、跨机无缝接手标准化操作步骤（Strictly Ordered Next Execution）

> 在任何机器接手本课题，严格按以下 **Step 1 -> Step 6** 顺序推进：

1. **Step 1：Git 同步与核验基线**
   - 执行 `git fetch origin` 并检查 `survey/autonomous-baseline-202612`（若已合入 `main` 则基于最新 `main` 拉取只读同步）；绝不强制推送 (`--force`)；查看 [../../HANDOFF.md](../../HANDOFF.md) 确认 `Phase 4` 最新服务器回执状态。
2. **Step 2：优先执行零训练低成本诊断（`STAGE1-DIAG-01..03`）**
   - 在 CPU 或单 GPU 0 空闲小窗运行脚本补全：
     - `nuScenes` 全 `6,019` 帧真有效 16 类点覆盖口径 + `3×3 Depth-Splat` 前景穿透率统计；
     - `SemanticKITTI` 验证集序列 `08` (4,071 帧) `image_2` 完整有效覆盖统计（若服务器已有全套 Odometry 数据）；
     - `DINOv3-L` vs `INSID3 SVD 正交消偏` Top-Norm 偏置诊断。
3. **Step 3：按规则先落小步可单测数据契约与 `Plan A` Bug 修复（`STAGE1-DIAG-04`）**
   - 在完全独立的模块路径中构建遵循 `05_track4` 契约的 **`UnifiedSample`** 数据适配器（兼容 $V=0..N$ 相机列表、`cam_valid_mask`、去除硬件 `intensity` 可选槽、Waymo 无砍顶对齐与 SemanticKITTI `R0_rect` 检查）；
   - 修复原 DITR 的 4 个源码 Bug（`mean/weight` 替代后覆盖、`Masked Mean` 替代 0 初始化 `max`、更新 `parent.sparse_conv_feat` 指针、加 `3×3 Depth-Splat`）并跑 2 轮快屏对比 `STAGE1-DIAG-04`。
4. **Step 4：展开 `Stage 2` 单变量受控筛查（严守每次仅变 1 个因子！）**
   - 先跑通 **`STAGE2-PT-01`**（在同机 GPU 0/1 从零实测 `PTv3` vs `LitePT-S 12.7M` vs `VaViT-B` 的 `no-TTA ms / VRAM / mIoU`），确立新一代高效纯点独立主干实证优势；
   - 再逐项单变量检验 `STAGE2-IMG-01/02` (`DINOv3+INSID3` / `C-RADIOv4` / `NAF` / `Sparse ViT-Up+3D门`)、`STAGE2-DATA-01` (`PieAug`)、`STAGE2-FUS-01` (`GTF+SPE` / `DA-FSS stop-grad`)、`STAGE2-QUAL-01` (`CoRiM-FW` vs 噪态/Night/Rain)、`STAGE2-DIST-01` (`CleverDistiller 3-MLP+Occ+PSA`) 与 `STAGE2-MISS-01` (`ConD+AMD+MCRM`)。
5. **Step 5：推进 `Stage 3 -> Stage 4` 完整基线对决与 `Stage 5 -> Stage 6` 异构跨域验收**
   - 基于阶段 2–3 筛出优胜不冲突组件，完整以 **`50 ep`**（室外）正式训练与对决 **`Plan A (DITR-Plus)`、`Plan B (D²EF)`、`Plan C (PCOI-Net)` 与 `Plan C-Fast`**；
   - 必须同时报告 `Clean / Visible / Fixed-Invisible / 0-15-35m+ / Small-Obj / bIoU / 0,1,3,5,6-cam / CR & CR_rec / ECE / no-TTA ms / Peak VRAM`；
   - 依次落跑 `SemanticKITTI`、`Waymo`、`ScanNet200 / ScanNet++`、混合 `Point-MoE/SNAP` 以及核心测试 **`nuScenes -> SemanticSTF`（9 共同类 + `D3CTTA / GeoID`）**。
6. **Step 6：每完结一个实测批次即按 `11_plan §6` 10 字段登记、清理废弃临时权重并提交规范 Git Commit**
   - 实验结果轻量 JSON/CSV 写入 `records/experiments/<run_id>/`，绝不向 Git 提交 `.pth` 模型权重或整包 `.npy` 预测文件。

---

## 三、不可逾越的四条工程与科研纪律红线

1. **GPU 访问红线**：只能调度 **`GPU 0` 与 `GPU 1`**，严禁通过 `nvidia-smi` 操作、探测、抢占或干扰任何处于 GPU 2 及以上卡位的他人进程与正在运行中的既有队列。
2. **科学严谨红线**：
   - 对未重测前的数据口径绝不混乱混写（例如 `nuScenes pilot100 44.45%` 全原始点口径 vs 全 6,019 帧有效标注点口径；`P198–P200` 无全文初筛状态绝不编造内部方程；绝不把 `Utonia` 等大库预训练增益混充纯结构提升）。
   - 不凭 2–10 轮短训负结果草率枪毙需要长周期收敛的方法（如 `CleverDistiller`、`Point-MoE`、`Plan C Stage B`），Stage 4 必须给足 50 ep 对照预算。
3. **禁止无脑模块堆叠**：新增任何模块必须过 [09_screening §3](./09_candidate_tech_screening_and_conflicts.md) 冲突检查（尤其注意 `BN` vs `LN`、`FSKD` vs `CBC-SLP`、`VaViT` 禁用室内等红线）且经单变量消融证明增量后才允许组合。
4. **实验记录可追溯性**：严格按 `11_phased_experiment_master_plan.md §6` 10 项回执规范记录并保留负结果（Negative Results），支撑硕士论文三项核心创新点的扎实实证闭环。
