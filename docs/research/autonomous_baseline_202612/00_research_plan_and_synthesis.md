# 新一轮深度文献调研总体规划与 16 项终局核心结论汇总

> **所属专题**：`docs/research/autonomous_baseline_202612/`
> **对应任务书要求**：第九章第 `1` 项（新一轮文献调研总体规划）& 第 `17` 项（研究结论汇总）& 第十章全部 **`16` 项核心问题逐条作答**（**已按 2026-12-02 科研创新与方向筛选新规修订**）
> **基准仓库**：`https://github.com/66322/pointcloud.git` · 修订分支 `survey/eval-rules-revision-202612`（继承 `a369567`，零改动核心训练代码，零干扰服务器 `Phase 4 (695)` 活动队列）

---

## 一、新一轮文献调研与自主基线设计总体规划（§9 第 1 项）

1. **立项出发点与打破路径依赖**：
   前期工作已围绕 DITR (`DINOv2 + PTv3`) 建立了 `P01–P151` 文献库、`B0–B37` 突破编号与 `Phase 4/5` 实验体系；但一直局限于在 DITR 原有“末端/解码器注入”外壳内打补丁。随着 2025–2026 年图像基础模型（`DINOv3, C-RADIOv4, NAF, ViT-Up`）、点云骨干（`LitePT, VaViT, Utonia, Concerto, SPCNet, FastAdapter`）、跨模态解耦融合（`IAL, DA-FSS, IPFP, CoRiM, DFormerv2`）及缺失/域偏移训练机理（`ConD, RobustSeg, CBC-SLP, STARS, PanDA, MoBaNet, CleverDistiller, MuDDoS, Point-MoE, GeoID, D3CTTA`）密集涌现，必须重审**“DITR 是否还应充当唯一终点架构”**。
2. **七大系统调研与审计工作流**：
   - **第一步（多源去重普查）**：联合遍历 CVF (CVPR25/26, ICCV25, WACV25/26 `12,205` 篇初筛命中 `1,633` 篇)、PMLR (`3,594` 篇命中 `169` 篇)、Crossref 27 刊、arXiv 3 轮 API、Semantic Scholar Citations 与 HF Papers（同时诚实记录 OpenAlex 429、OpenReview 403 及 DBLP Anubis 挑战拦截而不绕过），与已有 `226` arXiv / `78` DOI 严格去重后净新增 `1,334` 候选，精读建档 **`P152–P200`（`49` 篇，含 `45` 篇全文精读、`1` 篇跨文实测核验、`3` 篇付费墙初筛严标）** -> [01_retrieval](./01_retrieval_progress_and_master_index.md) & [01b_cards](./01b_paper_survey_cards_2025_2026.md)。
   - **第二步（七主线专题剖析）**：完成图像分支、点云分支、融合架构、多数据集 16 项口径与 7 类缺失因果模型、训练策略、DITR 25 项代码审查与 7 个跨领域迁移评估 -> [02](./02_track1_image_branch.md)–[08](./08_ditr_audit_and_existing_expts.md)。
   - **第三步（12 维筛选与防堆叠排雷）**：全部方法归入任务书指定 12 维，建立**冲突禁忌 / 重叠冗余 / 真互补矩阵** -> [09_screening](./09_candidate_tech_screening_and_conflicts.md)。
   - **第四步（自主新基线设计）**：构筑 **`Plan A (DITR-Plus)`**、**`Plan B (双专家解耦 D²EF)`**、**`Plan C (图像可选统一点云主干 PCOI-Net)`** 及 **`Plan C-Fast (室外 VaViT-CrossViT)`** -> [10_designs](./10_autonomous_baseline_designs.md)。
   - **第五步（七阶段不重号实验总纲）**：定义 `CTRL-01..11`、`14` 控变量、`20` 评估指标、防预训练泄漏准则及 **`STAGE1-*..STAGE7-*`** 分步执行表 -> [11_plan](./11_phased_experiment_master_plan.md)。
3. **恪守实证原则**：绝不先验认定 DITR 必输或 Plan C 必赢；全员成果受下一轮 **GPU 0 / GPU 1** `Stages 1–7` 可控单变量与多数据集真机分数裁决。

---

## 二、第十章 16 项核心科研问题系统性实证回答（§9 第 17 项 · 研究结论汇总）

### Q1. 2025—2026 年图像特征提取领域发展到了什么程度？
- **回答要点**：已从单纯“缩放单一自监督大模型（DINOv2）”跃迁至**“多教师知识凝聚 + 高分保边界稀疏/隐式解码 + 几何位置偏置修正”**三大演进阶段：
  1. **多教师大一统与高分抗伪影**：`DINOv3`（`P152`）借助 Gram 锚定在 DITR 上将 nuScenes 从 `83.1` 提至 `83.9`、ScanNet200 从 `41.2` 提至 `42.3`；更进一步的 **`C-RADIOv4` (`P153`, 2026.01)** 把 `SigLIP2 + DINOv3 + SAM3` 融进单个支持 ViTDet 局部高分窗口编码器，ADE20k 达 `55.20–57.72`、SPair-71k `60.57`、NAVI 3D `63.44`。
  2. **去重解码极简主义与特征上采样理论突破**：`EoMT` (`P156`, CVPR25) 证实大模型完全不需要沉重 Adapter/Mask2Former 解码器（快 `4.4×`）；`NAF` (`P154`, CVPR26) 以仅 `0.66M / 18 FPS` 打破 AnyUp (`5 FPS`) 的零样本上采样瓶；**`ViT-Up` (`P155`, 2026.06)** 更揭露纯浅层 RGB 引导存在**“视觉相似性跨类泄漏”**，用多中间层 + 坐标条件隐式解码将 Cityscapes 推至 `70.79`（为点云“只查有效投影亚像素坐标”铺平道路）。
  3. **首次量化诊断出 VFM 面向 3D 时的隐蔽缺陷**：`INSID3` (`P157`, CVPR26) 揭露 DINOv3 弱纹理区含强烈**绝对位置偏置**（SPair 跌至 `45.0 < v2 50.5`），但可用噪声 SVD 正交投影零参数消偏恢复；`GeoLoRA (Ehm et al., P158, CVPR26)` 发现 DINOv3 部分三维遮挡下左右手性混淆率近 30% (`acc 70.45%` -> 测地对比 LoRA `91.42%`)；`GeoDINO` (`P186`, *IEEE TGRS* 2026) 与 `MM-DINO` (`P200`) 对比则证实全微调毁泛化（`53.25 < 冻结 58.13`），轻量化几何先验冻结 PEFT（`6.82M -> 73.67`）最优。

### Q2. 2025—2026 年点云特征提取领域发展到了什么程度？
- **回答要点**：在严格剥离**“纯网络架构红利”**与**“海量跨域预训练红利”**后，2025–2026 点云主干取得了两项决定性突破：
  1. LitePT-S 用卷积与注意力混合层级及 PointROPE，纳入 PTv3 的同预算对照。作者效率数据按各自硬件、数据和实现条件解释。
  2. **混合算子规律与抗缺模态自监督成熟**：`SPCNet` (`P164`, ICCV25) `Tab. 3` 与 `ForestMamba` (`P167`) 共同证实**浅层必须留卷积护边界（全 Mamba 致 BR 跌 `-5.86%`），深层才适于放 Mamba/序列化超点**（`+0.24M` 稳涨 `+0.84`）；`FastAdapter` (`P165`, ICCV25) 修复体素降采样高频丢失（PTv3 `+0.5`, RS `+2.4`）；而自监督侧 `Concerto` (`P162`, NeurIPS25) + **`Utonia` (`P161`, ICML26)** 通过 `Granularity Rescale` 与 **`Causal Modality Blinding`** 实现跨域统一编码并防止欠缺 RGB 时崩盘（无色 ScanNet `74.5 > Concerto 42.7` —— 同时提醒大规模多域 137M 预训练在单一专注室外榜单全微调时并不必胜轻结构 `LitePT 82.2`）。

### Q3. 当前有哪些新的网络结构、训练方式和特征建模方法值得借鉴？
- **三大可直接高回报落地体系**：
  - **网络结构与对应机制**：`LitePT-S` 主骨、`VaViT-B`（纯室外）、`C-RADIOv4`、`Sparse ViT-Up + DFormerv2`（3D 距离防泄漏点查）、`IAL GTF+SPE`（全物理点汇聚+8 角尺度）、`DA-FSS` 双专家隔离、`CBC-SLP` (`[Shared, Point-Priv, Masked Img-Priv]`)、`CoRiM-FW`（逐点冲突风控）、`SPCNet` `0.24M` 序列化超点（+ `B30` 边界门）、`DAPL` 3 距离分箱原型及 `D3CTTA / GeoID`（在线自救）。
  - **训练策略与损失重构**：`IAL PieAug`（极坐标同步增广 `+4.4`）、**`ConD` 冻结稳健主干 + 零初始化控制副支（反转适用于点云主任务）**、`RobustSeg` 双师 `FSM` 选择性蒸馏（全模态降仅 `-0.07%`）、`PanDA AMD` 非对称边界/实例遮挡、`MoBaNet MCRM` 仅融合错点辅助惩罚（`0` 测试费用）、`CleverDistiller 3-MLP + 0.05 Occ` 防 `RankMe` 坍塌、`STARS stop-grad + PSA` 护长尾、`Utonia Causal Blinding` 与 `MuDDoS`（去 `intensity` + `LN` + 先蒸馏后冻干训 MLP `+15`）。

### Q4. DITR 原始图像分支是否仍然合理？
- **回答结论**：作为 2025 年低成本基线验证思路合理（冻结提取不爆显存），但**当前设计已存在四项实质性瓶颈**：① `DINOv2-L` + 最后单层丢失中浅层结构；② 固定 `378×672` + `.int()` 向下取整对远距微小车辆/锥桶/行人分辨率严重不足；③ 源码在 [utils.py](../../../../ditr_f66d1da_cpu_contract/pointcept/models/point_transformer_v3/utils.py#L56-L71) 强行使用**末尾遍历相机硬覆盖**（与论文“随机选取”文本自相矛盾，且本库 `EXP-L1` 已证 `mean` 胜 `+0.12 pp`）；④ Waymo 数据硬裁上部 394 行且无任何 3D 距离防视觉相似性泄漏抑制。

### Q5. DITR 原始点云分支是否仍然合理？
- **回答结论**：仅作**历史严格基准对照锚点必须保留**；若作为新基线唯一主干则**已明显落后**：① 继承 `PTv3` 占 67% 参数的冗余 `xCPE`（`46.1M`），严重挤压了留给高清视觉与多视图融合的显存，无 TTA 单遍精度已被 `12.7M LitePT-S` 与 `17ms VaViT-B` 全面超越；② 依靠输入硬件相关 `intensity` + 全网 `BN1d`，在 32 线->64 线跨传感器部署及混入盲区零特征下极为脆弱；③ 解码端 `Unpooling` 修复时未刷新 `sparse_conv_feat`，致使浅编码未融图特征渗入解码 `xCPE`。

### Q6. DITR 跨模态融合机制是否存在结构性不足？
- **回答结论**：**存在显著的结构性缺陷，并非简单加个模块可彻底治愈**：
  1. 解码注入、早期交互与双专家对照研究不同交互位置。EXP-L1 的类别变化提供背景，梯度冲突需直接测量。
  2. **负半轴截断 Bug 与零污染**：[point_transformer_v3m1_image.py L136](../../../../ditr_f66d1da_cpu_contract/pointcept/models/point_transformer_v3/point_transformer_v3m1_image.py#L136) 零初始化 `reduce="max"` 直接清零 DINOv2 负通道语义；无图点填 0 混过 `Linear+BN+GELU` 直接干扰统计分布；
  3. **室外零遮挡剔除与零冲突防御**：`nuscenes.py / semantic_kitti.py` 不传 `depth` 参数导致前景穿透背景误贴（`PointGS`），且遇炫光暴雨与标定漂移没有任何风险仲裁（`CoRiM`）；
  4. **固定 $V$ 刚性维度**：无法动态跳过 `V=0`（伪运行）或支持同批混合分辨率。

### Q7. 哪些设计是 DITR 原论文已经验证过的？还留有哪些待重估和突破的空间？
> *科学界定规则（2026-12-02 修订）：区分“DITR 原文在特定版本/未修 Bug/特定数据集上验证过的现象”与“修复实现限制或新条件下的竞争空间”，绝不以已有论文做过为由封锁后续改进或替代方案！*
- **已在 DITR v1/v2 原文特定协议下测过的设计与仍存边界**：① 对比过冻结 `IN21k ViT-L`, `AIMv2-L`, `SigLIP2-g`, `DINOv2-S/B/L/g` 与 `DINOv3-L`（`v2 Tab. 6`），但**尚未测 `C-RADIOv4`、`INSID3` 消偏、高分辨率 `NAF/Sparse ViT-Up` 或配合 `B2–B4` PEFT 在 3D 稀疏下的对比**；② 对比过编码前/全解码/末解码/`[cls]` 注入位置（`Tab. 5`），但原实现含 `last_overwrite`、零初始化 `max`、解池化 `sparse_conv_feat` 滞后与缺遮挡检查——**修复上述实现限制及接入双向 `PT->Image` 引导后，`B9` 解耦注入位置仍有充足重审价值**；③ `D-DITR` 对比了室内联合与室外三集分库 `BN` 蒸馏（`Tab. 3–4`），但未列出单数据集 `SemanticKITTI` 结果、未克服单线性 `RankMe` 坍塌，且极低覆盖率下线性/MLP 蒸馏与稀疏在线融合的临界优劣仍待实测；④ 验证了 `ScanNet200 (+5.2)` vs `SemKITTI (+0.2)` 盲区差异（`Tab. 8`）及 `nuScenes 6->0` 骤跌（`Tab. 9`），这恰揭示了原架构在大盲区传播和缺失隔离上的核心改善空间。

### Q8. 哪些问题是 DITR 尚未充分解决的？
- ① 室外稀疏雷达无遮挡深度缓冲致使的**前景穿透误采样**与体素中心代表点错配（`GTF+SPE`）；② 恶劣光影/雨雾退化及高跨模态分歧下的**冲突识别与正收益挖掘**（`CoRiM`）；③ 彻底消除“缺失训练必损干净全态性能”的**双态保底结构隔离**（`ConD + CBC-SLP + MCRM`）；④ 脱离固定相机数 $V$ 与硬件反射率 `intensity` 的**跨传感器/跨分辨率统一接口与 `0-cam` 物理免计算短路**；⑤ 室外大跨度固定盲区（`SemKITTI 81% / STF 91%`）有效的**跨空间长程语义-原型扩散机制**；⑥ 线性 `D-DITR` 引起的 **`RankMe` 秩坍塌**与离线/在线统一训练闭环；⑦ `no-TTA` 实时轻量化部署效率。

### Q9. 是否存在比 DITR 更适合当前研究任务的融合架构？
- **回答结论**：**明确存在两大具有扎实 2025–2026 文献证据支撑的候选超越架构方向**，且将在 `Stages 2–4` 中通过严格同条件控制实验裁决：
  1. 若主求**有全图/多视角下的极限融合与抗视觉冲突精度**：**方案 B（`Plan B: D²EF`）** 利用双专家梯度隔离、3D 距衰减防渗漏的稀疏 `ViT-Up`、同步 `PieAug + GTF+SPE` 与 `CoRiM` 逐点冲突优化，在物理和数学机制上全面突破 DITR 的被动加法局限；
  2. 方案 C 研究点云预测恒可用、图像选配，并测量同权重无图路径一致性和有图互补。

### Q10. 是否有必要设计一个独立的新网络基线？
- **回答结论**：**非常有必要！** 单在 PTv3+DINOv2 的 DITR 壳子里打零散补丁存在三项无法绕开的天花板：① `PTv3 (46.1M)` 参数臃肿且绑死全 `BN1d` 与稀疏 `xCPE` 结构；② `assign_image_feat` 和固定 `reshape(B, 6)` 无法在原生范式下干净兼容 `Waymo (5)` / `SemanticKITTI (1)` / `SemanticSTF (1窄)` / `ScanNet++` 异构视觉接口及 `V=0` 物理零计算跳过；③ 解码后盲目叠加使 3D 骨架与 2D 特征深度纠缠无法从机制上确保无图零降分。因此建立脱离 DITR 束缚、按 **`Plan A (强化公平尺) -> Plan B (解耦交互极限) -> Plan C (统一可选点主干)`** 的独立自主基线序列完全具备充分科学必要性。

### Q11. 如何适应不同数据集的图像数量、图像覆盖范围和点云密度？
- 通过 **`05_track4` 设计的全系统三维自适应机制**统一解决，彻底杜绝逐集写硬编码与“把所有情况全当相机缺失”的混乱建模：
  1. **接口统一 (`UnifiedSample`)**：改固定张量为可变长视觉张量 `images: List[V]` + `cam_valid_mask` + `corr_uv_norm` 稀疏坐标表，无论 $V=0, 1, 5, 6$ 或同景异长宽比（Waymo `1280 vs 886`、ScanNet++ DSLR vs iPhone）完全共享同一前向代码，不粗暴砍顶裁图；
  2. **密度与属性归一化无关化**：用 **`Causal Blinding`** 隔离硬件绑定 `intensity` 与室内点色 RGB，核心使用 `LayerNorm`（多源混训可选 **`SNAP` 三大物理域 Norm / `Point-MoE W_o`**）+ **`Granularity Rescale`** + **`IAL GTF+SPE`** 全物理点均值对齐不同线束粗体素密度差 + **`FastAdapter`** 护住下采样损失；
  3. **覆盖率与无 2D GT 自适应**：坚决不做依赖覆盖率比例的全局归一化缩放，仅在真实可见有效点应用视觉增量，且所有视觉适应均仅需 3D 点云标签稀疏反投或跨视角一致自监督（不依赖密集 2D 人工语义真值）；严禁将纯 BEV `VaViT` 滥用进多层室内。

### Q12. 如何提高图像可见区域和不可见区域的语义分割性能？
- **双区正交精准发力（绝不顾此失彼）**：
  - **图像真实可见区域（`mIoU_vis`）提分核心**：① 换强 `C-RADIOv4 / DINOv3(+INSID3)` 骨干；② **`3×3 Depth-Splat Z-buffer`** 阻绝背景穿透前景伪污染；③ **`PieAug` + `GTF+SPE`** 消除增强失配与中心体素漂移；④ **`Sparse ViT-Up + 3D 距离衰减门 (DFormerv2)`** 实现亚像素清晰边框而不产生阴影渗漏；⑤ **`CoRiM-FW + DGFM`** 从分歧冲突样本挖掘纯正视觉增量并自动按权重拦截低质量过曝模糊区。
  - **图像物理不可见盲区（`mIoU_inv`）提分核心**：① 用 **`CleverDistiller (3-MLP + 0.05 Occ) + PSA + IOF/ASD`** 提前锻造不依赖在线照片的强悍独立 **`LitePT-S`** 主支；② `Stage B` 将视觉先验注入点云 **全局序列化 Bottleneck**（而非等到末层散溢）串联全局情境；③ **`SPCNet` 0.24M 序列化超点聚合 + `B30` 边界防溢出门** 安全向近邻无图块外推；④ **`DAPL` 3 段距离分箱在线/基础混合原型 + `τ_rej` 严格低似拒配门** 解决远距非连通同类（卡车/车辆/道路材质）盲区语义跨越传播。

### Q13. 如何保证图像全部缺失时仍具有较强的点云语义分割能力？
- **彻底告别“单阶段暴力 `camera_dropout` 杀敌一千自损八百（`EXP-L1 c_veh -4.00`）”**，依靠 **`Plan C` 四重确定性保障体系**：
  1. 无有效图像时跳过视觉编码及残差。RGB 读取和端到端运行开销独立记录。
  2. **非坍塌蒸馏铸强底**：`Stage A` 联合 `CleverDistiller 3-MLP + 0.05 占用 + PSA + Causal Blinding` 让纯 3D 主支在不看实时图像时具备逼近高秩视觉语义边界的内力；
  3. **冻结/保护主底 + 零初始化可选残差（反转 `ConD`）+ 正交 `CBC-SLP`**：从权重更新链路上彻底锁死全态不降、缺图不沾染 0 值污垢；
  4. **错点辅助约束与无图自愈**：`Stage B` 引入零推理成本的 **`MoBaNet MCRM`（融合判错即重罚纯点分）+ `PanDA AMD`** 消灭主干视觉偷懒惰性；极端雨雪断网部署时附加免反传 **`D3CTTA` / `GeoID`** 维持极佳下限。

### Q14. 当前硕士论文的三个研究问题是否存在更好的解决方案？
- **核对既有开题三大问题（[20261126_proposal_experiments.md](../20261126_proposal_experiments.md#开题提出的三个问题如何继续)）并给出 2026 年跨学科升级答案：是的，全部三个问题均有实质更优解：**
  1. **问题一（跨模态对应的位置可能错 — `对应精准性与对齐问题`）**：原有方案局限于 ±2 px 偏移搜索框与简易深度微调；**更优解**为 **`IAL PieAug`（消除增强错位源头）+ `Depth-Splat Z-buffer`（解决室内有而室外漏的稀疏穿透遮挡）+ `GTF+SPE`（全物理点汇聚而非单体素中心）+ `Sparse ViT-Up (配 3D 距离衰减门)`（防视觉外观渗漏）+ `GeoFree Top-K`（极端大偏转时语义图兜底）**，比盲目扩张 `anchors` 更具可解释物理意义。
  2. **问题二（图像清晰度与帮助量不同 — `局部质量感知与真互补挖掘`）**：原有单标量门控 `gate` 两轮仅 `+0.01 pp`；**更优解**为引入 **`DA-FSS` 双专家/私有隔离（杜绝视觉梯度吞噬）+ `CoRiM-FW`（用 CVPR26 证明的“KL 分歧大处恰蕴含最高潜在融合增益”与 Frank-Wolfe 冲突风控，不仅过滤坏图、更能把冲突转化为精度）+ `DGFM` 差异门控**。
  3. **问题三（失去视觉证据后能否补回来 — `盲区与缺失全场景恢复`）**：原有混合 `camera_dropout` 损全态 `c_veh -4.00 pp`、源码假 `16×16 fast_weights` 负效；**更优解**为 **“7 类缺失因果细分” + `Plan C` 体系（`CleverDistiller 3-MLP+Occ` 内化强点底 + 反转 `ConD` 零初隔离主干 + `MCRM/AMD` 防惰性 + 瓶颈 `SPCNet(B30)` & `DAPL` 分箱原型补盲 + `MMA-LTS ECE` 校准 + `D3CTTA/GeoID` 无图自救）**，并视需要再接入动静隔离的 `SpaceCache` 因果时序补偿。

### Q15. 如何从 15 个系统环节与 6 档贡献层次评估技术价值（破除“工程 vs 创新”机械二分）？
- **2026-12-02 核心评价规则重构（遵循 [AGENTS.md](../../../AGENTS.md) 与 [08_ditr_audit §3](./08_ditr_audit_and_existing_expts.md)）**：
  - **坚决反对两种片面极端**：既不可把“简单改换现成模块名/修补代码拼写错误”夸大成全新独立原创发明，**也绝对不得将所有针对 DITR 的局部优化（特征提取改造、多视角/遮挡对应改善、融合与解码位置解耦、非 `intensity` 几何表征、损失函数与抗缺训法）一律粗暴贬归为“单纯工程改进”**。
  - **客观 6 档贡献层次框架（均标为 `潜在研究贡献` 待实证裁决）**：
    1. *档 1（单纯复现已有实现）* 与 *代码 Bug 修复本身*：如修复 `last_overwrite / zero-max / stale sparse_conv_feat / 缺深度检测 / Waymo 裁顶`，修补行为本身不宣称为原创发现，但作为公平可信研究的前提；
    2. *档 2（简单模块替换作强基线/剥离标尺）*：如 `B1/B5/B8` 直接接入 `NAF / DINOv3 / C-RADIOv4 / LitePT-S / VaViT-B` 建立同协议对照基准（同样是衡量净改进不可或缺的标尺）；
    3. *档 3（针对性机制改造）*：如系统量化上述底层缺陷的多模态错误传播规律后提出置换不变 **`B23` 视角可靠性/一致性加权**、**距离自适应半径 $r(z)$ 遮挡剔除**、**`INSID3` 弱纹理正交消偏**、**去 `intensity` 几何先验 (`ring/PCA/FastAdapter`)**、**跨帧动静隔离 `SpaceCache`**；
    4. *档 4（针对特定问题的新的解决方法）*：如将全图 2D `ViT-Up` 重构为 **3D 几何边界控制（`PT->Image` 双向门）下的稀疏亚像素查询**、为逐点点云设计 **概率校准前置 + `CoRiM-FW` / 对比 `QMF/PDF/Deep Evidential` 冲突风控**、去 `rgb` 改造超点结合均衡边界阻断 (`B30`) 与负原型间隔拒配 (`B31/B37`)；
    5. *档 5（面向点云为主任务的新网络结构设计）*：如在 `Plan A/B/C/C-Fast` 中探索的 **点主支零损伤可短路控制旁路（反转 `ConD`）+ `CBC-SLP` 共享/私有正交解码隔离 + 双专家平行解耦交互 + 室外 BEV ViT 同构交叉**；
    6. *档 6（新的训练、蒸馏或缺失适应机制）*：如探索 **`PieAug + PanDA AMD + Class-Balanced MCRM` 抗惰性无损全态训练**、**低覆盖条件下的在线融合 vs `CleverDistiller+PSA/IPFP` 非坍塌蒸馏** 及条件驱动测试自修 (`D3CTTA / GeoID / TTT-KD`)。
  - **不提前锁定最终论文创新点**：当前所有 `B1–B37`、`C01–C26` 与 `Plan A/B/C/C-Fast` 均按 **11 项独立评估维度**（见 [09_screening §2](./09_candidate_tech_screening_and_conflicts.md)）并行比较，一切最终有效性与创新贡献聚焦均须以 **Stage 1–7 真实受控实验数据** 裁决！

### Q16. 后续最值得优先开展哪些实验？（含恢复方向与新补遗研究方向）
- 任何新增或恢复实验在编码或入队前均先明确 **“研究目的 + 并列竞争假设 + 直接对照（固定单种子 `20261101`）”**。遵循“小代价诊断 $\to$ 恢复与补全单变量对照 $\to$ 四架构并行赛马 $\to$ 跨域和低覆盖验证”推进（不碰 GPU 活动 `Phase 4 695` 队列）：
  1. **`STAGE1-DIAG-01..04`（零训练统计与 Bug 传播量化）**：获取 nuScenes 全 `6,019` 帧双口径覆盖与前景穿透率、SemKITTI `08` 净覆盖、`DINOv3 INSID3` 偏置诊断，以及 `EXP-L1` 同权重下的解池化稀疏同步对比；
  2. **`STAGE2-PT-01/02`（纯 3D 主干与去设备先验对比）**：实测 `PTv3` vs `LitePT-S` vs `VaViT-B (室外)`（区分 `Scratch / 同域蒸馏 / Utonia`），并增补 **`STAGE2-PT-02`** 剥离 `[xyz]`, `[xyz+intensity]`, `[xyz+归一化 ring/PCA/FastAdapter]` 对单域与跨传感的净效应；
  3. **`STAGE2-IMG-01/02/03` & `STAGE2-VIEW-01`（恢复 `B1` 全套上采样 + `B2–B4` PEFT + `B23` 视角一致性）**：同 3D 底座并列比较 `B1` 全部作者上采样器（`AnyUp/UPLiFT/JAFAR/LoftUp/DiveUp`）vs `NAF` vs `Sparse ViT-Up (+PT->Image 3D 几何边界抑制)`；比较 `DINOv2 + B2/B3/B4` 与 `DINOv3+INSID3 / C-RADIOv4`；验证 **`B23` 入射角/跨视角一致性加权** 能否超越 `EXP-L1 mean (82.70)`；
  4. **`STAGE2-CORR-01 / FUS-01 / QUAL-01`（恢复 10 ep `local_attention` & `gate` + `B9/15/17` 全家族PK）**：按 `EXPERIMENT_MATRIX` 约定补跑 `local_attention` (`10 ep` + `±4px`) 与 `gate` (`10 ep`)；重验修复后 `B9` 位置与 **`PT->Image` 双向协同**；Clean 与 Night/Rain 下并列 `gate(10ep) / QMF / PDF / Deep Evidential / DGFM / CoRiM-FW(原与校准增强版)`；
  5. **`STAGE2-DIST-01 / MISS-01 / PROP-01` & `STAGE4–6`（含观测覆盖曲线 `STAGE5-COV-CURVE`）**：保留线性 `D-DITR` 单库控制臂对比 `CleverDistiller 3-MLP+Occ+PSA` 与 `IPFP`，并检验在线残差与离线蒸馏的相对收益是否随覆盖变化；检验 `ConD + AMD + Class-Balanced MCRM`；检验 `SPCNet / 无 RGB 改造 EZ-SP + B30 + DAPL/IGLOSS`；最后由 **`Plan A / B / C / C-Fast`** 四架构全 `50 ep` 并列决赛并按 `Stage 7` 三随机种子确证！

---

### §17. 2026-12-02 五大专项补充调研核心结论衔接（`P201–P248` · `C27–C42`）

- 详细卡片见 **[01c_extended_cards_2025_2026_p201_plus.md](./01c_extended_cards_2025_2026_p201_plus.md)**，五项专题论证及 8 组 7 要素证伪验证总表见 **[14_deep_research_five_themes_20261202.md](./14_deep_research_five_themes_20261202.md)**（所有未实测路线均严格保持 **`潜在研究贡献`** 定性）：
  1. **强纯 3D 标尺与图像净增益定位**：`VINO (nuSc 83.2 / SK 75.2)`、`DOS (81.8 / 73.5 / 73.9)`、`PhasorPT (81.6)` 与 `MixPT-S (14.1M, 19.2ms / 80.6 no-TTA)` 证强纯 3D 已极具冲击力，融合必须精准聚焦强纯 3D 的原理性空白带（`<5%–6%` 低点密度远距带、`Invaria/Polis` 揭示的门窗墙/立面微观纹理混淆类、罕见小目标边界）；
  2. **独立图像支路清晰二分**：仅冻结可用（`AnchorUp 0.167M` + `UnsupSeg_Bias LayerNorm` + `INSID3` + `LFR 选深互补层`，高耗 `GramLoop 1.96×` 限雨雾特用）严分于需训/监督方案（`Dino U-Net` / `ALiBi-Dv2` / `ASG` / `dinov3.seg` / `dino.txt`），同时重新诠释 `EXP-D0` 固定权重层偏科问题；
  3. **撞车审计与 `Plan C` 强制反验**：直面 `CableMoE`（引 DITR/PTv3，证自由点门 `-1.032`、删 gate 微升）与 `UniD-Shift` (`359.8M / 240ms`) 及 `FuseAdapt` (`PMM`)，确认 `Plan C` 单模型零冗余 `V=0` 旁路优势并补充 10ep/50ep 门控必要性证伪对；同时保留 `10ep gate/local_attention`、`B1`、`B2–B4`、`B15` 与 `linear D-DITR` 绝不误删。
