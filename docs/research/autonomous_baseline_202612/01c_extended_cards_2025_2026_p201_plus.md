# 2025–2026 补充深度文献精读卡片库（`P201–P248`，零重复增量核查）

> **所属专题**：[docs/research/autonomous_baseline_202612/](./README.md) · **上接**：[01b_paper_survey_cards_2025_2026.md](./01b_paper_survey_cards_2025_2026.md)（`P152–P200`）
> **综合分析主报告**：[14_deep_research_five_themes_20261202.md](./14_deep_research_five_themes_20261202.md) · **索引台账**：[01_retrieval_progress_and_master_index.md](./01_retrieval_progress_and_master_index.md)
> **硬性核查声明**：
> 1. 本卡片库收录的 **`P201–P248`（共 48 篇）** 已与既定 `P01–P200` 及 [sensor_heterogeneity_202611](../sensor_heterogeneity_202611/) 做过 arXiv ID 与归一化标题逐篇机器去重，`0` 篇重复。
> 2. 论文状态严格区分为 **`[顶会已录用]`**、**`[期刊已录用]`**（仅当全文或元数据明确标注期刊录用；若无正式 DOI 号则明确注明“暂缺正式 DOI”）与 **`[arXiv 预印本]`**（未标注录用通知、仅投递声明或 Under review 一律按 `[arXiv 预印本]` 标记，绝不越级标注）。
> 3. **开源状态**严格区分论文官方发布仓库/项目主页与正文提及的基础依赖库（如 `Pointcept`、`spconv`），无官方代码仓库的一律如实标注，绝不将依赖库当作作者源码。
> 4. 所有**主干参数量、耗时、FPS、显存、训练 Epoch/GPU、外部预训练数据、额外传感器与定量指标**均只写原文已明示或经实测提取的数字；未公开报告的字段明确注明 `原文未公开报告`。

---

## 目录导航（按五大研究问题与技术类别组织）

- **类别 A（`P201–P214`）：强纯点云骨干、多帧聚合与自监督防几何泄露**
  - A.1 新一代强纯 3D 骨干与轻量化边端网络（`P201 PhasorPT`, `P202 MixPT`, `P203 Volt`, `P204 PTX`, `P205 HARP-NeXt`, `P206 HiPFuse`, `P207 NUC-Net`, `P208 MFSeg`）
  - A.2 纯 3D/跨视角强表征预训练与局部缺损对齐（`P209 VINO`, `P210 DOS`, `P211 Invaria`, `P212 Lacuna`, `P213 PAGER`, `P214 Geometry-Aware Point Drop`）
- **类别 B（`P215–P222`）：2D→3D 跨模态蒸馏、几何误差修复与半监督精炼**
  - `P215 HilDA`, `P216 DevilDetails`, `P217 CoHiD`, `P218 SuperFlow++`, `P219 CodebookKD`, `P220 RePL`, `P221 Vernata`, `P222 Casper3D`
- **类别 C（`P223–P231`）：独立视觉分支优化（严格区分“冻结 VFM 可用” vs “需训练/重训/图文监督”）**
  - C.1 冻结 VFM 可直接使用（`P223 AnchorUp`, `P224 UnsupSeg_Bias`, `P225 GramLoop`, `P226 LFR`）
  - C.2 需独立训练/微调或额外监督（`P227 Dino U-Net`, `P228 ALiBi-Dv2`, `P229 ASG`, `P230 dinov3.seg`, `P231 dino.txt`）
- **类别 D（`P232–P239`）：跨模态融合重构、残差路由、模态失衡与近远距投影**
  - `P232 UniD-Shift`, `P233 CableMoE`, `P234 FuseAdapt`, `P235 MWAM`, `P236 MoE3D`, `P237 TriLICT`, `P238 RAHF-Net`, `P239 Contextual Range-View Projection`
- **类别 E（`P240–P248`）：全模态融合、任意相机/传感器覆盖、异常检测与开放词汇 3D**
  - `P240 EmbedAnythingAV`, `P241 LIDO`, `P242 LOSC`, `P243 GeoGuide`, `P244 Cyclops`, `P245 RangeSAM`, `P246 JOPP-3D`, `P247 Mosaic3D`, `P248 Polis`

---

## 类别 A：强纯点云骨干、多帧聚合与部分观察域抗退化（`P201–P214`）

### P201 PhasorPT
- **论文名称**：*PhasorPT: Continuous Geometry for Convolution-Free Point Transformers*（`PhasorPT`）
- **发表时间**：2026-11-27
- **期刊或会议名称**：arXiv（作者标注 Under review）
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2611.37160
- **是否开源**：否（提供项目主页 `https://phasorpt.github.io/`，正文与元数据暂未附独立源码仓库链接；实验基于 `Pointcept` / `spconv` 生态对比）。
- **提出的具体问题**：现有 SOTA 点云网络（如 `PTv3`）仍高度依赖离散体素网格上的稀疏卷积维持局部几何感知，完全卷积化或纯 ViT（如 `Volt`）要么丢失精细邻域形状、要么在单卡长训成本与稀疏室外速度上受限。
- **解决该问题的方法**：提出无稀疏卷积（Conv-free）的连续相位几何 Point Transformer（Phasor Pooling / Unpooling + Value-Rotating Phasor Attention）：将局部相对位移 $\mathbf{u}$ 经多频正余弦波函数 $\big[1,\cos\boldsymbol{\omega}_m^\top \mathbf{u}, \sin\boldsymbol{\omega}_m^\top \mathbf{u}\big]_{m=1}^M$ 连续编码进层级聚散与注意力数值旋转中，实现平滑几何表征。
- **核心网络结构**：
  - **主干参数量**：`22.6M`（ScanNet200 分类头为 `22.7M`）。
  - **耗时/显存**：NVIDIA A40 上测得 ScanNet 验证集 `55 ms`（`bs=1`）、`27 ms`（`bs=8`），峰值显存 **`3.7 GB`**。
  - **训练协议**：**单卡 GPU** 从零训练，ScanNet 训练 **`320` epochs**（显著短于 PTv3/Volt 的 `800` epochs）；最佳变体在训练期辅以稀疏卷积教师蒸馏。
  - **外部预训练数据**：无外部大规模预训练数据（主表为单数据集从零监督训练）。
  - **额外传感器/模态**：无（纯 3D 点云，无需相机图像）。
  - **张量数据流**：点集 $(N, 3+C)$ → 连续 $M=32$ 频相量特征投影 `[1, cos, sin]` 与 $4\text{ cm}$ 层级相量池化 `(N_l, C_l)` → 多层 Value-Rotating 相量自注意力与全局网格流交互 → 相量反池化回到原分辨率 `(N, C_out)` → 语义头。
- **主要实验结果**：
  - `ScanNet val`：`77.5`（无教师纯 Conv-free 从零）/ **`78.3`**（训练期 CNN 教师，单卡 320 轮）。
  - `ScanNet200 val`：`36.1` / **`36.9`**（CNN 教师）。
  - `nuScenes val`：**`81.6`** mIoU（`82.1` EMA）。
  - `SemanticKITTI val`：**`70.6`** mIoU（`71.4` 教师增强）。
- **论文局限性**：原文明确承认三项局限：(1) 仅在单数据集独立训练，未做多数据集联合或大规模预训练扩展；(2) 仅评估语义分割；(3) 最高精度版本在训练期仍依赖稀疏卷积教师（重新引入训练侧稀疏卷积成本），且全局单元对内部 token 共享更新，仍需改进全局-局部融汇。
- **与 DITR 及本项目的差异**：DITR 使用 `PTv3-S (46.2M)` 并重度依赖 DINOv2 四阶段注入；`PhasorPT` 仅 `22.6M` 参数无相机即可达 `nuScenes 81.6 (82.1 EMA)`，参数量不足 DITR 点主干一半，且单卡 320 轮收敛快。
- **可借鉴之处**：**潜在 `Plan C-Fast` 候选纯 3D 基座或无 `spconv` CUDA 冲突高精替代骨干**；其连续相位反池化机制对缓解 DITR 上/下采样离散阶梯伪影亦具启发性。

---

### P202 MixPT
- **论文名称**：*MixPT: Point Transformer with Interleaved Window and Global Attention*（`MixPT`）
- **发表时间**：2026-10-22
- **期刊或会议名称**：arXiv（23 pages, 14 figures, 12 tables）
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2610.31455
- **是否开源**：否（公开项目主页 `https://minkyunseo.github.io/MixPT/`，正文与元数据暂未提供 GitHub 代码链接）。
- **提出的具体问题**：`LitePT` 等序列化窗口注意力骨干每次层间切换均需重排序列化（在 nuScenes 上高达 `10.61 ms`），且单纯局部窗口缺乏场景级全局上下文；而全全局注意力（如 `Volt`）在大场景耗时暴涨。
- **解决该问题的方法**：提出交替混合窗口与池化全局注意力的 `MixPT`：固定采用低开销 `TZ` 序列化消除冗余重排（序列化开销压降至 `1.01 ms`），并以 `WWGWWGWW` 交错编排轻量局部窗口注意力与粗粒度池化全局注意力。
- **核心网络结构**：
  - **主干参数量**：`MixPT-S` 约 **`14.1M`**。
  - **耗时**：NVIDIA A6000 FP16 `bs=1` 体素化前向中位耗时：`nuScenes 19.2 ms`、`SemanticKITTI 28.2 ms`、`Waymo 42.8 ms`、`ScanNet 17.5 ms`，较 `LitePT-S` 降延 **19%–32%**（分割头仅占 `0.04%–0.25%`）。
  - **训练周期**：标准 Pointcept 单数据集全监督协议（具体 epoch 以各基准配置为准）。
  - **外部预训练数据**：无外部预训练（监督从零基准；亦测扩展规格 `MixPT-L`）。
  - **额外传感器/模态**：无（纯 3D 点云）。
  - **张量数据流**：固定 `TZ` 序列化点云 `(N, C)` → 稀疏卷积 Stem → 交替堆叠 Window Attention（高分局部）与 Pooled Global Attention（场景池化全局 token 再广播）(`WWGWWGWW`) → 轻量化解码器输出 `(N, K)`。
- **主要实验结果**：
  - **无 TTA 单前向 mIoU**（`MixPT-S`）：`nuScenes 80.6`、`SemanticKITTI 70.0`、`Waymo 72.1`、`ScanNet 76.0`（全面追平或微胜同配 `LitePT-S` 且速度更快）。
  - 加 TTA 后再升 `+0.8–1.2 mIoU`，`MixPT-S/L` 在 TTA 协议下全面超越 `PTv3`。
- **论文局限性**：`Appendix D Limitations` 承认本研究重点在验证 `W/G` 交替范式有效性，未对所有数据集、任务和规模做穷举式层调度搜索，最优 `W/G` 序列可能随数据集稠密度变化。
- **与 DITR 及本项目的差异**：本项目当前重点评估的轻量化主干为 `LitePT-S`；`MixPT-S` 在序列化延迟（`1.01 ms vs 10.61 ms`）与无 TTA 单帧精度（`nuScenes 80.6`）之间给出更强速度-精度权衡。
- **可借鉴之处**：为本项目 `STAGE2-PT-01` 提供 **`PTv3 / LitePT-S` 之外的第三条强轻量 纯3D 基座候选（`C27`）**，其“全局仅在粗池化尺度交互 + 固定单向序列化”设计可直接降低 `C-Fast` 时延。

---

### P203 Volume Transformer (Volt)
- **论文名称**：*Volume Transformer: Revisiting Vanilla Transformers for 3D Scene Understanding*（`Volt`）
- **发表时间**：2026-04-21（最近更新 2026-08-25）
- **期刊或会议名称**：ECCV 2026（Long Oral）
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2604.19609
- **是否开源**：承诺开源待公布（公开项目页 `https://vision.rwth-aachen.de/Volt`，原文尚依赖 `timm` / `spconv` 数据基建对照，独立代码与权重随项目主页发布）。
- **提出的具体问题**：稀疏卷积 + 窗口化架构（`PTv3`）携带较强局部几何归纳偏置，虽省算力但随数据与算力规模扩大易出现容量天花板（`PTv3` 缩放仅 `+2.3` vs `Volt +9.0`）。
- **解决该问题的方法**：回归极简原生 ViT（`Volume Transformer`）：将 3D 场景划分为非重叠立方体体积块（cubic patches）完成线性化 token 化，直接送入标准 Transformer 编码器执行纯全局自注意力（支持纯 PyTorch 实现，无需自定义稀疏算子）。
- **核心网络结构**：
  - **主干参数量**：`Volt-S` **`23.7M`**，`Volt-B` **`87.7M`**。
  - **耗时**：因采用密集全局自注意力，在超大稀疏室外扫描（A6000）上成为瓶颈：**`SemanticKITTI 140.3 ms`、`Waymo 295.5 ms`**。
  - **训练条件**：`8× NVIDIA A100`，全局 Batch Size `16`；支持单集 CNN 教师加速收敛及多数据集联合（PPT 式多域训练）。
  - **外部预训练数据**：主表支持纯单集监督及多数据集（ScanNet + ScanNet200 + ScanNet++ / 多户外库）联合训练。
  - **额外传感器/模态**：无（纯 3D 点云）。
  - **张量数据流**：原始点云 → 非重叠 3D 立方体分块与线性编码 `(N_v, D)` → $L$ 层标准 Transformer Global Self-Attention + 3D 位置编码 → 线性/轻量解码投影回原体素点 `(N, K)`。
- **主要实验结果**：
  - `Volt-S (23.7M)` CNN 教师单集：`nuScenes 81.0`、`SemanticKITTI 70.5`、`Waymo 71.5`。
  - `Volt-B (87.7M)` 多数据集联合：`nuScenes 82.2`、`SemanticKITTI 75.2`、`Waymo 73.4`；室内测试集 `ScanNet 80.5`、`ScanNet200 41.6`、`ScanNet++ 49.5`。
- **论文局限性**：`Section 6` 与性能测速显式暴露两项约束：(1) 无强稀疏卷积归纳偏置，在极小样本域需较长训练或大容量数据；(2) 纯全局注意力在大规模室外稀疏雷达帧上延迟达 `140–295 ms`，难以直接满足车载实时要求。
- **与 DITR 及本项目的差异**：`DITR` 基于 `PTv3-S` 并在解码器注入图像特征；`Volt-B` 不需图像即可在 `nuScenes (82.2)` / `SemanticKITTI (75.2)` 上直逼或反超 DITR 10 轮有图表现，实证了强纯 3D 主干上限极高。
- **可借鉴之处**：为研究 **“强纯 3D 骨干下视觉模态真实增量空间”** 提供了核心参照上限（同时证明单帧实时主干仍需 `MixPT`/`LitePT-S`/`PhasorPT` 折中，不能直接搬全量 `Volt-B` 上车）。

---

### P204 PointTransformerX (PTX)
- **论文名称**：*PointTransformerX: Portable and Efficient 3D Point Cloud Processing without Sparse Algorithms*（`PTX`）
- **发表时间**：2026-04-27（最近更新 2026-04-29）
- **期刊或会议名称**：IEEE/CVF CVPR Workshops (CVPRW), 2026
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2604.24169
- **是否开源**：否（基于 `Pointcept` 及 `scaled-rope` 构建，原文暂未独立释放 PTX 官方仓库链接）。
- **提出的具体问题**：`PTv3` 约 `67%` 参数集中于依赖 `spconv`/`torch-scatter` 的稀疏卷积算子，导致跨硬件（AMD/ARM/边缘 NPU）移植极其困难且面临环境编译锁死。
- **解决该问题的方法**：完全剔除自定义 CUDA 稀疏卷积与 scatter/gather 核函数，构建纯 PyTorch 原生（PyTorch-native）Point Transformer：采用 Linear / mini-PointNet 点嵌入层与序列化窗口 + 分轴 3D RoPE 注意力。
- **核心网络结构**：
  - **主干参数量**：轻量变体 **`9.6M`**（高配嵌入对照 **`14.2M`**）。
  - **耗时与显存**：H100 推理 **`52.52 ms`**（峰值显存仅 **`253 MB`**），AMD Instinct MI300X **`53.98 ms`**（对比 SpUNet `43.02 ms` 但精度大幅领先），支持 Jetson Orin AGX 与纯 CPU 零改迁移。
  - **外部预训练数据**：无外部预训练（标准监督训练）。
  - **额外传感器/模态**：无（纯 3D）。
  - **张量数据流**：体素序列化点云 `(N, C)` → Linear / mini-PointNet 纯张量嵌入 → 多阶段序列化窗口注意力 + 3D RoPE (`e^{i\theta_t x}, e^{i\theta_t y}, e^{i\theta_t z}`) → 纯 PyTorch 反序列化输出 `(N, K)`。
- **主要实验结果**：
  - `ScanNet val`：完整配置达 **`76.5`** mIoU（表 1/2 中 `14.2M` 轻配置消融为 `0.7232–0.7351` mIoU，推理增大窗口至 `2048` 可提至 `0.741`）。
  - 在无任何专用稀疏 CUDA 算子下跨 NVIDIA H100 / AMD MI300X / Orin / CPU 无缝运行。
- **论文局限性**：目前公开基准主测室内 `ScanNet`（原文室外 `nuScenes/SemanticKITTI` 大规模验证缺失），且纯稠密/线性嵌入的极端室外大半径几何捕获能力待验。
- **与 DITR 及本项目的差异**：本项目当前已在服务器遭遇 `spconv / cumm` CUDA ABI 与环境兼容阻力（见 `13_execution`）；PTX 验证了**零自定义 CUDA 稀疏卷积依赖**的可行性。
- **可借鉴之处**：为工程部署提供 **极低风险跨卡可移植纯 PyTorch 骨干参照**，提示在设计本项目 `Plan C` 融汇层时优先选用纯 PyTorch / Triton 标准化张量原语，避免深嵌脆弱的定制 CUDA 核。

---

### P205 HARP-NeXt
- **论文名称**：*HARP-NeXt: High-Speed and Accurate Range-Point Fusion Network for 3D LiDAR Semantic Segmentation*（`HARP-NeXt`）
- **发表时间**：2025-10-08
- **期刊或会议名称**：IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS 2025)
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2510.06876
- **是否开源**：**是**，https://github.com/SamirAbouHaidar/HARP-NeXt 。
- **提出的具体问题**：3D 点级网络准确但慢，传统距离图像（Range-view）投影快但边界模糊、近远重叠丢点严重，难以兼顾机器人端侧高帧率与分割精度。
- **解决该问题的方法**：提出高速距离图-点双流混合网络：使用极轻量深度可分离 `Conv-SE-NeXt` 块（Hard-Swish 激活）提取多尺度距离图上下文，并通过残差注意力跨多尺度注入回原始 3D 点特征进行点级细化。
- **核心网络结构**：
  - **主干参数量与算力**：仅 **`5.4M`** 参数；`nuScenes` 计算量 `79.1G MACs`（`448 MB` 显存），`SemanticKITTI` `174G MACs`（`872 MB` 显存）。
  - **耗时**：端到端全流程（含 `3 ms` 前处理）在 `nuScenes` 仅 **`10 ms`**（100 FPS），在 `SemanticKITTI` 仅 **`13 ms`**。
  - **外部预训练与额外模态**：无外部预训练，纯 LiDAR 输入（单点云生成距离图与点分支）。
  - **张量数据流**：原始点云 `(N, 4)` → 球面投影距离图 `(H_r, W_r, C)` + 逐点 MLP 支路 `(N, C)` → 多阶段 `Conv-SE-NeXt`（2D）与点云特征残差注意力交互（Range↔Point） → 多尺度特征融合分割头输出 `(N, K)`。
- **主要实验结果**：
  - `nuScenes val`：**`77.1`** mIoU @ **`10 ms`**（显著快于 SalsaNext `58 ms`）。
  - `SemanticKITTI val`：**`65.1`** mIoU @ **`13 ms`**（明显高于同期超实时 Range 基线如 SalsaNext `55.9`）。
- **论文局限性**：`HARP-NeXt` 上限受制于球面距离图投影与极小容量（`5.4M`），在 `nuScenes (77.1)` 与 `SemanticKITTI (65.1)` 上仍比高精 3D 骨干（`PTv3 80.4 / 70.8`、`MixPT-S 80.6 / 70.0`）低 **`3.3–5.5 mIoU`**；且小物体如 `bicycle 37.5` 明显弱于 `PTv3 59.1`。
- **与 DITR 及本项目的差异**：针对极致车载低功耗推理（10ms 级），而本项目当前 `C-Fast` 选择的是保留全 3D 拓扑精度的 `LitePT-S`。
- **可借鉴之处**：如果未来论文在端侧极端算力约束（`<=15ms`）下需要“几何+多视角”超轻基座对照，`HARP-NeXt` 可作边缘极速参照尺；同时其多尺度极轻量残差融合块对极速视觉-点融合门控有结构参考。

---

### P206 HiPFuse
- **论文名称**：*HiPFuse: Real-Time LiDAR Semantic Segmentation for Robotic Perception on Edge Devices*（`HiPFuse`）
- **发表时间**：2026-11-10
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2611.14025
- **是否开源**：**是**，https://github.com/haiyang2022/HiPFuse （正文元数据登记仓库）。
- **提出的具体问题**：单帧 BEV 投影速度快但混淆垂直高度相近物体，现有多表征融合（如 SPVCNN / RPVNet）对 Jetson Orin 等边缘设备仍太重。
- **解决该问题的方法**：复用 `HARP-NeXt` 的 `Conv-SE-NeXt` 与残差注意力融合块，构建**垂直高度分层 BEV 投影（$Z$ 层划分）与点流层级融合**结构，并附加边界与 IoU 辅助监督头强化边缘感知。
- **核心网络结构**：
  - **主干算力与端侧帧率**：在 NVIDIA Orin 上达 **`14.2–22.4 FPS`**（同时亦在 L40 评测，具体实测与传感器分辨率绑定）。
  - **外部预训练与额外模态**：无外部预训练；纯单帧 LiDAR 点云（BEV+点双视图）。
  - **张量数据流**：3D 点集 → 按固定高度划分的 $Z$ 个 BEV 栅格通道 `(Z*C, H_b, W_b)` 与原始点枝 `(N, C_p)` → 4 阶段 Conv-SE-NeXt 多尺度下/上采样 + 跨层级 BEV-Point 残差注意力融合 → 主分割头 + 边界/IoU 辅助损失头。
- **主要实验结果**：
  - `MCD NTU test`：**`62.5`** mIoU。
  - `SemanticKITTI test`：**`63.7`** mIoU。
  - `Semantic-ITC test`：**`71.6`** mIoU；在边缘机载语义里程计与回环检索中表现优异。
- **论文局限性**：原文明确承认：BEV 网格空间配置（高度区间、网格大小与 $Z$ 层数）**高度依赖固定传感器安装高度与环境分布**；且其在室外标准集上的绝对精度（`SemanticKITTI test 63.7`）远低于全 3D 点云骨干（`PTv3` / `MixPT` / `PhasorPT` 的 `>70`）。
- **与 DITR 及本项目 `Plan A / B` 的相似性与差异审计**：`HiPFuse` 与我方 `Plan A/B` 同样使用了“多尺度双分支投影-点残差融合 + 边界辅助头”形式，但本质差异极大：(1) `HiPFuse` 仍是**单模态 LiDAR 内部 2D BEV↔Point** 融合，完全不涉及 DINOv2/v3 大规模视觉基础模型；(2) 其固定 BEV 高度网格无法原生兼容**多相机盲区 / $V=0..N$ 变相机视角 / 异构点云密度**；(3) 其绝对精度在开放驾驶基准明显偏弱。
- **可借鉴之处**：为边缘 BEV-Point 轻融合与边界辅监督提供了直接反面与正面参鉴——证明**单纯叠加层级融合 + 边界头并不能弥补弱几何底座或高度配置僵化带来的性能天花板**。

---

### P207 NUC-Net
- **论文名称**：*NUC-Net: Non-uniform Cylindrical Partition Network for Efficient LiDAR Semantic Segmentation*（`NUC-Net`）
- **发表时间**：2025-05-30（最近更新 2025-06-02）
- **期刊或会议名称**：IEEE Transactions on Circuits and Systems for Video Technology (TCSVT) 2025
- **论文状态**：`[期刊已录用]`（注：arXiv 注释明示 `Accepted at TCSVT in 2025`，元数据尚未收录正式出版 DOI）
- **论文链接**：https://arxiv.org/abs/2505.24634
- **是否开源**：**是**，https://github.com/alanWXZ/NUC-Net 。
- **提出的具体问题**：旋转式激光雷达点云呈“近密远疏”分布，均匀柱体网格（如 Cylinder3D）在近处造成过度细分浪费、在远处过度聚集丢失细节。
- **解决该问题的方法**：提出等差递增柱面体素划分（Arithmetic Progression of Interval, **API**），随径向距离非均匀拉伸网格单元以自适应平衡近远点密度，避免统一分辨率带来的计算与表征失衡。
- **核心网络结构**：
  - **主干参数量与耗时**：**`49.9M`** 参数；单帧耗时 **`56 ms`**。
  - **外部预训练与额外模态**：无外部预训练；纯单帧 LiDAR。
  - **张量数据流**：原始点云 `(N, 4)` → API 非均匀柱面网格量化 `(M_r, M_\theta, M_z)` → 柱面稀疏 UNet 编码/解码（含非均匀局部重标定） → 逆映射逐点输出 `(N, K)`。
- **主要实验结果**：
  - `SemanticKITTI test`：**`73.6`** mIoU；`SemanticKITTI val`：**`70.3`** mIoU。
  - `nuScenes val`：**`78.9`** mIoU（`56 ms`）。
- **论文局限性**：`Limitation` 显式指出固定斜率参数 $a, b, h$ 仍依赖预定义点云扫描范围与线束分布（机械旋转假定强），对非旋转式固态雷达或截然不同量级稠密度（如 32 线→128 线）自适应不足，且在 `nuScenes (78.9)` 略逊于同期前沿 Point Transformer（`80.4+`）。
- **与 DITR 及本项目的差异**：针对 LiDAR **纯点体素划分均匀性**，而非视觉注入；其对“近密远疏导致特征失衡”的物理建模可与相机视锥近远互补对齐机制联合考虑。
- **可借鉴之处**：为研究 **“近距离点过稠 / 远距离点极稀疏下视觉信息权重差异”**（以及 `SemanticKITTI 64 线` vs `nuScenes 32 线` 跨传感器量化误差分析）提供了柱面空间度量基线。

---

### P208 MFSeg
- **论文名称**：*MFSeg: Efficient Multi-frame 3D Semantic Segmentation*（`MFSeg`）
- **发表时间**：2025-05-07
- **期刊或会议名称**：IEEE International Conference on Robotics and Automation (ICRA 2025)
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2505.04408
- **是否开源**：否（明确基于 `Pointcept` 官方 `PTv3` 代码库实现，正文暂未给出独立的 `MFSeg` 官方 GitHub 地址）。
- **提出的具体问题**：多帧点云直接坐标拼接（如 10 帧叠加）能显着提高稀疏区域（`nuScenes` 单帧均值仅 37k 点）分割精度，但点数量按帧数倍增使 PTv3 推理与显存开销线性爆炸。
- **解决该问题的方法**：利用满足交换律、结合律与群同态代数性质（$f(u\oplus v) = f(u)\odot f(v)$）的轻量化**特征级时序聚合器（LFE `[128]*4` + 对称结合三层 FCN `g, h`）**：在历史帧通过同一极简局部提取器后以固定常数代价与当前帧特征累加融合，仅将融合后的紧凑特征体素一次送入重型 `PTv3` 编码器，等效模拟多帧输入拼接。
- **核心网络结构**：
  - **骨干与组成**：以 `PTv3` 为主干编码器（`46.2M` 同族规格）；前置 4 层线性 `LFE [128,128,128,128]`、3 层结合性聚合 FCN（128 维）、及 `[1024,512,256,128,64]` FCN 点解码器；两阶段训练（先多帧拼接预训 LFE 初始化，再启用特征聚合器对齐监督）。
  - **外部预训练与额外模态**：无外部预训练；纯 LiDAR 多帧序列（nuScenes 最长 10 帧，Waymo 最长 5 帧）。
  - **张量数据流**：历史帧坐标逆变换至当前系 $\rightarrow \text{LFE} \rightarrow f(p_\tau)$；逐帧满足 $x\odot y = g(\frac{h(x,y)+h(y,x)}{2})$ 对称结合更新单帧记忆张量 `(N_agg, 128)` → 单次送入 `PTv3` 编码器 → FCN 点解码输出 `(N, K)`。
- **主要实验结果**：
  - `nuScenes val`：无 TTA 达 **`81.3`** mIoU，加 TTA 达 **`82.5`**（其中单帧 `PTv3*` 为 `80.4`，直接 10 帧点云拼接 `PTv3` 也为 `81.3`，但 MFSeg 几乎消除多帧编码增量计算开销；自行车类从单帧 `53.9 -> 59.7/62.1`，摩托车 `52.3 -> 65.1/67.1`）。
- **论文局限性**：`Section VI Limitations` 指出两局限：(1) 特征级聚合局限在局部邻域尺度，丢失极长距跨帧全局结构感知；(2) 需要二阶段输入拼接冷启动和帧间位姿严格对齐（快速移动目标配准误差）。
- **与 DITR 及本项目的差异**：本项目当前主要集中于单帧融合与早期视觉注入探索；`MFSeg` 证明 **仅靠 LiDAR 多帧时序代数聚合就能把 `PTv3` 从 `80.4` 拉至 `81.3`（甚至超越部分无时序视觉融合或极大幅改善动态小目标）**！
- **可借鉴之处**：为研究主线 **T（时序补偿）与主线 M（完全无相机工况 `V=0`）** 贡献极高质量的纯点增量路线——当相机全坏时，可利用历史特征缓存（无需重复跑图像/重型 3D 主干）稳定挽回小目标分割精度。

---

### P209 VINO
- **论文名称**：*VINO: Revisiting 3D Representation Learning with Volume Transformers*（`VINO`）
- **发表时间**：2026-11-04
- **期刊或会议名称**：arXiv（项目主页 `vision.rwth-aachen.de/VINO`）
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2611.07176
- **是否开源**：否（附带项目页 `vision.rwth-aachen.de/VINO`，正文暂未提供公开源码仓与权重下载地址）。
- **提出的具体问题**：现有 3D 自监督表征（`Sonata` / `Concerto`）沿用 `PTv3` 分层架构导致大尺度扩展受阻，且局部遮挡/mask-token 训练产生“几何捷径”泄漏，2D 教师监督若不顾多视角一致性则引入跨帧冲突噪声。
- **解决该问题的方法**：提出基于纯非层级 `Volt-B` 的 3D 基础表示框架 `VINO`：(1) 用 `Volt-B` 替换 `PTv3`，并使用干净无掩码全局视角 EMA 目标 + 解耦 Target Head 消除训练崩塌；(2) 设计**无 Mask-Token 的交叉注意力潜空间预测器**彻底堵死坐标泄漏（比原 mask branch 反升或避免依赖）；(3) 两阶段联合大规模 **DINOv3 视角一致性原型**蒸馏。
- **核心网络结构**：
  - **主干参数量**：`Volt-B` 主干扩展至 **`94.3M`** 参数（对照 `D-DITR` 基于 `PTv3-S 46.2M`）。
  - **训练协议**：大规模多数据集 3D + 多视角 DINOv3 预训练，后接全量或线性探针微调（未详列微调/预训练总卡时于公开文本前段，推理仅需纯点云路径）。
  - **外部预训练数据**：强依赖多场景大规模室内外 3D 点云 + 2D `DINOv3` 多视角图文语义原型对齐（离线训练期使用图像）。
  - **额外传感器/模态**：**训练预训练期需多视角 RGB + DINOv3；推理/微调阶段纯 3D 点云（无需相机）**。
  - **张量数据流**：局部/干净全局体积切片点云 → Student `Volt-B (94.3M)` 编码 ↔ 干净全局 view `EMA Volt Teacher` + 解耦跨注意力预测器 → Stage-2 对齐 `DINOv3` 多视角一致原型聚类分布。
- **主要实验结果**：（纯 3D 推理 mIoU 全面碾压对比）
  - `nuScenes val`：**`83.2`**（对比 `D-DITR` 在其文中同框架指标为 `80.7`；`ScanNet200` 线性探针亦提升 `+5.2 mIoU`）。
  - `SemanticKITTI val`：**`75.2`**（对比 `D-DITR 69.8`，暴增 **`+5.4 mIoU`**！）。
  - `Waymo val`：**`72.9`**（`D-DITR 72.1`）。
  - `ScanNet val / ScanNet200 / ScanNet++`：**`81.8 / 42.7 / 52.6`**（显著压过 `D-DITR 79.2 / 37.7 / —`）。
- **论文局限性**：`Volt-B`（`94.3M`）全局注意力在超大室外激光帧延迟高（见 `P203 Volt` 实测 `140–295 ms`），且性能强烈建立在海量大场景多数据集联合+大规模 DINOv3 预训练算力底座之上，非单数据从零小卡易复现。
- **与 DITR 及本项目的差异**：这是一个极关键的科学警醒——**如果视觉信息仅作粗糙离线对比训练且点云底座较弱（或测试无外挂强 3D 预训练），强纯 3D 预训练架构（VINO 纯点云 inference `nuScenes 83.2 / SK 75.2`）已经能在无需实时相机的前提下正面压制普通多模态 DITR 微调！**
- **可借鉴之处**：确立了本项目评估“视觉实时注入真实增值边界”的绝对标杆：未来我方自主基线必须证明在**匹配更强 3D 预训练初始化（如 VINO/Concerto/Sonata 级别点底座）之上，在线实时图像依然能稳定贡献增量（特别是远距稀疏、语义边界、模糊类别与极端跨传感缺失）**。

---

### P210 DOS
- **论文名称**：*DOS: Distilling Observable Softmaps of Zipfian Prototypes for Self-Supervised Point Representation*（`DOS`）
- **发表时间**：2025-12-12
- **期刊或会议名称**：AAAI Conference on Artificial Intelligence (AAAI 2026)
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2512.11465
- **是否开源**：否（正文与元数据未提供开源仓库地址）。
- **提出的具体问题**：既有 3D MAE 重建被遮挡点必然引入位置坐标捷径，而通用均匀 Sinkhorn-Knopp 均衡聚类违背驾驶场景极度长尾的类别先验，把稀有类（人、锥桶、自行车）硬拽成平均大类。
- **解决该问题的方法**：提出 **DOS（可观测软图蒸馏）**：(1) 仅在**同时可见（unmasked observable）**的点上对教师/学生做语义原型相关性软分布自蒸馏，零重建掩码块彻底杜绝几何捷径；(2) 构建含 `1024` 个原型的 **Zipfian-Sinkhorn** 边缘分布约束，强迫原型集群天然遵循幂律长尾分布。
- **核心网络结构**：
  - **骨干支持**：可插拔适配 `PTv3` 等现代 3D 点骨干（Table 12 跨架构迁移验证）。
  - **训练协议/耗时**：无需跨模态图像或仅结合纯 3D 自监督长尾对齐（外部数据视预训练基准池而定）。
  - **外部预训练与额外模态**：纯 3D 点云自监督表示学习，测试完全无需相机。
  - **张量数据流**：双增广可见子集点云 $\mathbf{X}_1, \mathbf{X}_2 \rightarrow$ Student / Teacher 骨干 → 与 `1024` 个长尾约束原型算余弦相似度经 Zipf-Sinkhorn 生成软标签 $\mathbf{Q}$ → 仅在交集可见点处算交叉熵自蒸馏损失。
- **主要实验结果**：
  - **纯 3D 下游微调 mIoU**：`nuScenes` **`81.8`**、`SemanticKITTI` **`73.5`**、`Waymo` **`73.9`**（在 `SemanticKITTI` 和 `Waymo` 同样全面反超 `D-DITR` 报告的 `69.8` 与 `72.1`）。
- **论文局限性**：未在极端低密度截断跨线束转换下专门评测，且超参数（Zipf 幂律指数、1024 原型规模）对长尾跨库迁移的敏感性仍需调参。
- **与 DITR 及本项目的差异**：不需 DINOv2 也能靠 **Zipfian 长尾原型蒸馏** 把纯点云的弱类特征稳步拉升，而本项目现有融合消融中 `camera_dropout` 对罕见类（如 `c_veh -4.00 pp`）伤害严重。
- **可借鉴之处**：为 **`Plan C` 阶段 A（纯点基础预训练/自蒸馏或防长尾类坍缩原型库）与阶段 B（长尾类别原型对齐）** 提供了比标准均匀 Sinkhorn 更符合 nuScenes 16 类极端不平衡特性的数学先验（候选技术 `C28`）。

---

### P211 Invaria
- **论文名称**：*Invaria: Learning Scale and Density Invariance in Point Clouds via Next-Resolution Prediction*（`Invaria`）
- **发表时间**：2026-05-15（最近更新 2026-11-25）
- **期刊或会议名称**：NeurIPS 2026
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2605.15923
- **是否开源**：仅有项目主页（`https://birdy666.github.io/projects/invaria/`，正文与元数据尚未列出独立 GitHub 源码仓库）。
- **提出的具体问题**：2D 视觉基础模型能在不同分辨率下保持一致语义，而现代 3D 编码器（包括 `PTv3` 与最强 SSL 模型）对点密度和空间分辨率高度敏感——密度一降低或降采样，`mIoU` 立即断崖崩塌！
- **解决该问题的方法**：提出 **下一分辨率预测（Next-Resolution Prediction）**：对同一场景连续构造从精细到极稀疏的 $M$ 级多分辨率下采样金字塔，要求网络在逐级粗糙分辨率预测保持一致密集语义，并通过跨分辨率特征对齐损失 $\mathcal{L}_{\text{align}}$ 与 $\lambda^{(m)}(\mathcal{L}_{\text{CE}}+\mathcal{L}_{\text{LS}})$ 实现尺度/密度解耦。
- **核心网络结构**：
  - **算力训练**：`2× NVIDIA A100 80GB` 训练、`1× A100` 评测；适配 `PTv3` 等体素骨干（多尺度分层输出投影头）。
  - **外部预训练与额外模态**：纯 3D 点云，无额外传感器。
  - **张量数据流**：场景点云构建 $M$ 级粗细递减子采样序列 $\{X^{(1)}, \dots, X^{(M)}\}$ → 骨干同权重提取多级分辨率特征 → 跨层级特征对齐 $\mathcal{L}_{\text{align}}$ + 各分辨率尺度语义监督。
- **主要实验结果**：
  - **灾难性密度退化实证诊断**：原 `PTv3` 在正常密度达 `80.3 / 80.4` mIoU，一旦经历剧烈点云稀疏化（降分辨率）即狂跌至 **`26.4`** mIoU！而 `Invaria` 显著收窄退化幅。
- **论文局限性**：`Section 6 Limitations` 明示：(1) 对大面积平面易混淆物体（门/窗 vs 墙面）仍易误分（这恰好正是**必须依靠 RGB 视觉纹理辅助**的经典难点！）；(2) 当点密度跌破 **`5%–6%`** 极低阈值时，纯 3D 精度依然会骤降；(3) 受限于数据集天然长尾分布。
- **与 DITR 及本项目的差异**：这是理解 **异构线束（16/32/64/128 线）、远距离稀疏盲区与视觉刚需** 最有力的科学证据之一：`Invaria` 连“强 3D 在 `<5–6%` 极低点密度失效及门窗墙平面几何混淆”都无法单靠点云自己解决，反而精准界定了 **DITR / `Plan C` 中图像辅助不可替代的两大物理场景**！
- **可借鉴之处**：(1) 将多分辨率点云密度一致性对齐损失引入 `Plan C` 的纯点骨干训练，可直接改善 `nuScenes (32线)` ↔ `SemanticKITTI (64线)` ↔ `Waymo` 的点密度跨传感泛化；(2) 用作主线 M 与主题四“极稀疏区域图像贡献定量分层”消融标尺。

---

### P212 Lacuna (What Remains and What Is Missing)
- **论文名称**：*What Remains and What Is Missing? Learning Point Cloud Semantic Representations for Partial Observations*（文中简称或常记为部分观察缺失表征 / `Lacuna`）
- **发表时间**：2026-11-27
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2611.37348
- **是否开源**：否（正文提及 `spconv` 依赖及明确因他人未开源未纳入对照的细节，本文自身暂未提供公开仓库链接）。
- **提出的具体问题**：以掩码重建为前置任务的自监督 3D 模型（`Sonata`、`Concerto`、`Utonia`）看似擅长“推理被掩码局部”，但其实在掩码位置**把 mask-token 摆在了真实 3D 点坐标上**——这泄漏了真实缺失区域的精确几何轮廓！一旦遭遇真实机器人遮挡或视场外点云彻底丢失（真正“毫无几何痕迹”），这些 3D SSL 模型性能照样塌方。
- **解决该问题的方法**：彻底删除被遮挡区域的全部点（leaving no geometric trace）后再做部分观察表征预训练，并重构无几何泄密的表征目标。
- **核心网络结构**：
  - **训练条件**：`2× NVIDIA A100 80GB`，`bfloat16` 混合精度（全球批量 8 场景），适配 `spconv / PTv3` 等骨干。
  - **外部预训练与额外模态**：纯 3D 点云预训练与下游迁移（无外部相机输入）。
  - **张量数据流**：完整点云 → 彻底移除真实缺失区点集得真部分云 $X_{\text{rem}}$（不保留任何占位坐标） → 编码残留部分几何特征并与完整教师（或真值语义目标）在剩余区域完成语义对齐。
- **主要实验结果**：
  - 系统揭露当点云经历真正无坐标残留的局部删失时，传统 `mask-token` 占位的 `Sonata / Concerto / Utonia` 表现严重虚假虚高且实测大幅退化，去除几何泄密占位后真实部分观察鲁棒性显著恢复（`ScanNet / ScanNet200 / ScanNet++ / nuScenes / SemanticKITTI` 验证）。
- **论文局限性**：仍需完整全局点云或配对视图提供预训练教师目标，完全缺乏真值几何先验的开放域野外单帧局部语义恢复仍具上限。
- **与 DITR 及本项目的差异**：直接解释了为何很多依赖 `Sonata / Concerto / Utonia` 的纯 3D 方案在跨雷达视场局部截断（或点云丢点雨雾 `SemanticSTF`）时会意外崩坏；也直接警示本项目在做图像/点云 `dropout` 测试时**绝不可把已丢弃模态的位置编码或零矢量掩码特征误泄进融合归一化层**！
- **可借鉴之处**：为 **`STAGE1-DIAG-05 valid_pool / valid_both`** 与 `Plan C` 的无视觉/盲区彻底零算力旁路（Zero-leakage physical bypass，甚至连 BN 统计隔离也要考量）提供了坚实的理论支撑。

---

### P213 PAGER
- **论文名称**：*PAGER: Partial-to-global Alignment via Geometric and Relational Distillation*（`PAGER`）
- **发表时间**：2026-10-01
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2610.01589
- **是否开源**：承诺开源待公布（`L831` 明示 *“we will release our code upon publication”*，当前暂未提供仓库链接）。
- **提出的具体问题**：全局重建预训练 3D 基础编码器（`Sonata`、`Concerto`、乃至 `D-DITR`）都在世界坐标系完整场景下训练，而实际具身或车载系统输入的是**相机坐标系下、仅单视角部分可见**的点云。实验直接隔离出令人震惊的崩溃根因：**坐标系变换不匹配导致高达 `-67 mIoU` 的毁灭性崩塌，远高于纯几何残缺本身的 `-5 mIoU`**！
- **解决该问题的方法**：冻结强全球基础 3D 编码器，仅在其内部嵌入 **`1.3M` 参数轻量几何感知瓶颈适配器 $\phi$（PAGER）**，以**无标注**的方式进行部分视角到全球完整视角的 **余弦几何特征对齐 + KL/采样 Gram 关系结构蒸馏（Partial-to-Global Alignment）**。
- **核心网络结构**：
  - **可训参数量**：仅 **`1.3M`** 适配器参数（主编码器权重全部冻结）。
  - **训练协议**：**`100 epochs`**（遵循 GEM 协议），全程**无需语义标签（label-free）**。
  - **外部预训练与额外模态**：复用预训练 3D 基础模型（`Sonata` / `Concerto`），训练阶段需同一场景下的部分单视角 RGB-D/外参配对观察与全局场景观察，推理纯点云运行。
  - **张量数据流**：冻结 3D 主干各阶段输出 $h_{\text{partial}}$ → 插入轻量瓶颈适配器 $\phi$ ($1.3\text{M}$) 修正相机系局部表征 $\tilde{h}_{\text{partial}}$ → 无标注蒸馏对齐同一物理点对应的世界系全局教师特征与 Sampled Gram 空间关系矩阵。
- **主要实验结果**：
  - **灾难复现**：原冻结 `Sonata` 线性探针在完整 ScanNet 达 `72.47`，切至单帧局部观察仅得 **`2.57`** mIoU（而原文同评测表显示冻结 **`D-DITR` 在 `ScanNet-Partial` 仅得 `1.70` mIoU，`2.5D` 仅得 `1.66` mIoU**！仅修正坐标系就从 `2.57 -> 41.64`）。
  - **无标签修复**：仅加 `1.3M` 无标注 PAGER 适配器，`Concerto` 恢复至 **`74.14` mIoU**；无标签微调即击败全监督 PEFT（`65.46` mIoU），在域偏移测试上碾压全参微调的 `Sonata`（**`53.93 vs 48.09`**）。
- **论文局限性**：`Section 5.3 Limitations` 承认训练仍需成对的局部视角与全球重建参考帧（及相机位姿），在纯单次开环无位姿序列下无法直接构造配对，且仍沿用冻结探针原本标签词表。
- **与 DITR 及本项目的差异**：(1) 极端有力地反驳了“D-DITR 只要换到部分观察/异构坐标系就能直接泛化”的幻觉（`1.70 mIoU` 崩盘）；(2) 与本项目 `heterogeneous sensor`（`39.6° SemanticSTF` 窄角局部截断 vs 全景 `360° nuScenes`）的几何视角偏移高度同构！
- **可借鉴之处**：**立即可迁移设计（`C29`）**：当把预训练权重从全场景或 64 线完整扫描迁往局部 FOV（如 1 相机视锥或窄角 SemanticSTF）时，应显式检查**坐标系规范化与部分-全局特征关系蒸馏适配器（$1.3\text{M}$）**，且 `Sampled Gram` 关系蒸馏无需逐点真值标签！

---

### P214 SourceOnlyWeather (Geometry-Aware Point Drop)
- **论文名称**：*Source-Only Cross-Weather LiDAR via Geometry-Aware Point Drop*（简称 `LPD + Light Geometry Adapter` / `SourceOnlyWeather`）
- **发表时间**：2025-11-03（最近更新 2026-03-31）
- **期刊或会议名称**：IEEE International Conference on Robotics and Automation (ICRA 2026)
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2511.01250
- **是否开源**：否（正文与元数据未公开源码仓库链接）。
- **提出的具体问题**：恶劣天气（雨雪雾，如 `SemanticSTF`）引发激光散射折射与成片丢点，常规天气模拟与通用域随机化往往忽略**物体边界、拐角和稀疏区域**的结构脆弱性。
- **解决该问题的方法**：在源域训练阶段向极简架构注入**轻量几何感知适配器（Light Geometry-aware Adapter）**及结构感知点丢弃（Geometry-Aware Point Drop）：在带水平 $0^\circ\text{--}360^\circ$ 循环填充（circular padding）的局部窗口上计算 KNN 结构敏感信息，专门在边界/高曲率结构施加稳健丢点约束以防恶劣天气崩坏。
- **核心网络结构**：
  - **主干/适配**：基于 LiDAR 点云/距图局部窗口 KNN 适配器；具体参数量与卡时以原文主实验基线为准。
  - **外部预训练与额外模态**：Source-only 单源域（`SemanticKITTI` 晴天训练 → zero-shot 测试 `SemanticSTF` 雨雪雾），纯 LiDAR 无需相机，不用目标域任何标注或数据。
  - **张量数据流**：单帧点云 + 水平循环填充 `0°–360°` 接缝保护 → 局部窗口 KNN 提取边缘/拐角结构描述符 → 几何感知点丢弃扰动训练 → 对抗恶劣天气噪声输出 `(N, K)`。
- **主要实验结果**：
  - 在 `SemanticKITTI → SemanticSTF` 恶劣天气零样本跨天气评测中，显著改善晴天模型在雪/雨/雾下边界与稀疏脆弱区的分割掉点（优于纯混合增强与不确定性基线；详尽类表见 `part5_extras` 提取记录）。
- **论文局限性**：`Section V` 承认窗口大小与近邻数 $K$ 仍靠人工固定设定，未实现随密度/天气自适应选择，且尚未拓展到多传感器协同或三维目标检测。
- **与 DITR 及本项目的差异**：针对 **LiDAR 单模态在恶劣天气下的 $0^\circ\text{--}360^\circ$ 接缝与边角结构丢点崩溃**；而本项目面临的更严峻场景是 `SemanticSTF` **图像也被雨雪污损同时视场只有 `39.6°`**！
- **可借鉴之处**：为研究主线 M / 异构专项 `HET` 提供纯点结构防护机制——利用**局部窗口水平循环填充 KNN 与结构敏感点丢弃训练**提高 `Plan C` 基础纯点路径 `C0` 对恶劣天气丢点的内生抗力。

---

## 类别 B：2D→3D 跨模态蒸馏、几何误差修复与半监督精炼（`P215–P222`）

### P215 HilDA
- **论文名称**：*HilDA: Hierarchical Distillation with Diffusion for Advancing Self-Supervised LiDAR Pre-training*（`HilDA`）
- **发表时间**：2026-06-18（最近更新 2026-06-23）
- **期刊或会议名称**：ECCV 2026
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2606.20189
- **是否开源**：仅有项目主页（`https://maxiuw.github.io/hilda`，正文暂未提供可访问正式源码库）。
- **提出的具体问题**：既有图像→激光跨模态蒸馏（如 SLidR/SuperFlow/ScaLR）普遍只对齐 2D 教师最后一层全局表征，丢失视觉浅中层细粒度空间几何；并且忽略三维连续空间下被遮挡表面与局部历史重建需求。
- **解决该问题的方法**：提出**层次化视觉基础模型蒸馏 + 条件扩散被遮挡局部重建（HilDA）**：将 2D `DINOv2 ViT-L` 多个中间至末层表征及 `[CLS]` 经投影对齐 LiDAR 多级网络特征（$\mathcal{L}_{\text{distill}} + \mathcal{L}_{\text{CLS}}$），并在预训练期间耦合时序历史条件引导的扩散去噪与遮挡补全正则（$\mathcal{L}_{\text{diffusion}}$），**下游微调与推理彻底丢弃图像支路与扩散头**。
- **核心网络结构**：
  - **主干与教师**：LiDAR 主干（如 `MinkUNet / SPVCNN` 等常用 3D SSL 协议主干，对比 `SuperFlow++` 同族设置），教师为 `DINOv2 ViT-L`。
  - **外部预训练与额外模态**：仅预训练阶段使用同步标定的 nuScenes/驾驶相机+LiDAR 与冻结 `DINOv2`；**推理阶段纯 3D 点云**（无图像）。
  - **张量数据流**：3D 编码特征 $\{\mathbf{f}_{i,\ell}\}$ 对齐 2D 多层级超像素/点映射特征 $\{\mathbf{q}_{j,\ell,c}\}$ 与末层 `CLS` → 扩散分支基于历史条件向量重构被遮蔽区域特征 → 推理仅保留 3D 主干。
- **主要实验结果**：
  - **nuScenes & 同族对比**（全面压过 `SuperFlow++` TPAMI’25）：nuScenes 线性探针 **`60.06`**（`SuperFlow++ 49.78`），SemanticKITTI 线性探针 **`62.82`**（`50.92`）；nuScenes 微调 `1% / 5% / 10% / 20%` 分别达 **`70.58 / 72.55 / 75.06 / 79.44`**（`SuperFlow++` `61.83 / 66.30 / 71.07 / 77.63`），`SK 1% 54.48 / Waymo 1% 54.41`。
  - **跨库泛化（Tab. 2）**：Zero-shot 迁至 `ScriKITTI 48.39`、`Rellis-3D 58.22`、**`SemanticSTF 59.49`**、`DAPS-3D 62.88`；`nuScenes-C` 腐蚀评测达 **`85.08 mCE / 67.36 mIoU`**。
- **论文局限性**：`Appendix 0.E` 明确指出该预训练严重依赖精准校准标定的图像-雷达配对数据，跨传感器或无配对未校准数据时无法直接进行多层逐点蒸馏。
- **与 DITR 及本项目的差异**：`DITR` 将 DINOv2 特征留到下游融合解码期，导致缺图即溃（`82.58 -> 37.27`）；`HilDA` 反而在**上游自监督期通过“多层蒸馏 + 扩散掩码重建”把跨层级视觉语义提前烧录进纯 3D 骨架**。
- **可借鉴之处**：**极高迁移价值（`C30`）**！证明 `STAGE2-DIST-01`（当前仅对齐单层特征或线性 logits 蒸馏）可通过**多层 DINOv2 中间-末层对齐 + `[CLS]` 语义正则**大幅增强纯 3D 学生特征质量与跨天气鲁棒性（`SemSTF 59.49`）。

---

### P216 The Devil is in the Details (I2L Remedies)
- **论文名称**：*The Devil is in the Details: Simple Remedies for Image-to-LiDAR Representation Learning*（`DevilDetails`）
- **发表时间**：2025-01-16
- **期刊或会议名称**：ACCV 2024
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2501.09485
- **是否开源**：否（正文注明了项目页方向，源码未独立随元数据公开，文中引用 `patchwork-plusplus` 作地面分离前置库）。
- **提出的具体问题**：前人 I2L 蒸馏性能平平，往往忽视了三个极其底层的基础工程几何缺陷：**笛卡尔坐标大网格量化误差、基于超像素粗平均丢失边界精度、以及浪费海量未同步图像-点云帧**。
- **解决该问题的方法**：提出三项极简直接修正：(1) 将笛卡尔体素切为柱面网格（Cylindrical）或大幅缩小体素消除碰撞混淆（文中表 S1：笛卡尔 10cm 量化误差 `96.5` 仅 `40.8`，改 5cm 为 `48.2 -> 41.2`，柱面进一步显著降错）；(2) 用 **Point-to-Point Matching (PPM)** 精确点对像素对比替代粗超像素池化；(3) 联合利用非同步帧（Synced + Unsynced）扩大蒸馏样本利用。
- **核心网络结构**：
  - **骨干**：标准 3D 稀疏体素编码器 + 2D 教师监督头（无额外推理参数）。
  - **外部预训练与额外模态**：训练期使用同步/非同步图像-雷达，推理纯 3D。
  - **张量数据流**：柱面点投影与非同步时序插值映射 $\mathbf{x}_j^t = T(Z(\mathbf{p}_j^s))$ → 逐点-像素特征对比损失 $\mathcal{L}_{\text{distill}}$（InfoNCE）。
- **主要实验结果**：
  - 仅凭坐标系/体素尺度修正 + PPM + 非同步数据利用，`nuScenes` 线性探针提至 **`45.2`**，`nuScenes 1%` 微调飙至 **`45.8 (+15.5)`**、`5% 55.6 (+7.9)`、`10% 62.9 (+6.3)`、`20% 68.4 (+3.6)`、`100% 75.6 (+1.4)`；`SK 1% 46.6 (+7.1)`。
- **论文局限性**：未在更大体量 ViT-L 教师或强Transformer 点主干（PTv3/Volt）上再复验坐标耦合效应，仍是单层单向像素 InfoNCE。
- **与 DITR 及本项目的差异**：直接解释了为何在图像-点云对齐中 **“像素网格粗糙池化 / 体素量化冲突”会显著钝化视觉梯度监督**；与本项目 `EXP-L-RECOVERY` 发现的 `center_select (+0.29 pp) > bilinear (+0.15 pp)` 现象完美呼应——精细点-像素一一匹配远胜模糊局部平均！
- **可借鉴之处**：警醒本项目在做 `STAGE2-DIST-01` 视觉蒸馏时，**务必按柱面/高细粒度真点映射采样 2D 教师特征，切忌用粗池化超像素做教师软目标**，并可将无标注异步相机帧纳入低成本蒸馏池。

---

### P217 CoHiD
- **论文名称**：*CoHiD: Confidence-Aware Hyperbolic Image-to-LiDAR Distillation for LiDAR Representation Learning*（`CoHiD`）
- **发表时间**：2026-11-26
- **期刊或会议名称**：arXiv（作者标注 Submitted to ICRA 2027）
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2611.38061
- **是否开源**：否（正文与元数据暂未提供公开仓库地址）。
- **提出的具体问题**：欧氏空间下的余弦对比蒸馏难以体现类别天然的“粗父类→细子类”层次树结构，且跨模态教师特征本身在遮挡、强光或跨帧处存在噪声，等权硬拉反而损害 3D 学生。
- **解决该问题的方法**：将 2D（`DINOv2 ViT-L/14 or ViT-B/14`）与 3D（`MinkUNet-34`）表征通过指数映射投影到**庞加莱双曲球 $\mathcal{B}_c^d$** 中度量树状层级距离，并引入**置信度感知权重**自动衰减不可靠跨模态教师监督信号。
- **核心网络结构**：
  - **骨干与教师**：`MinkUNet-34` + 冻结 `DINOv2 ViT-L/B`。
  - **训练条件**：预训练 **`25 epochs`（4× GPUs, bs=8, lr=$10^{-3}$）**；下游线性探针与微调均为 **`50 epochs`（2× GPUs，bs=32 nuScenes / 12 SemanticKITTI）**。
  - **外部预训练与额外模态**：预训练依赖图像+雷达配对与冻结 DINOv2；推理纯 3D。
  - **张量数据流**：2D/3D 欧氏特征投影嵌入 $\mathcal{B}_c^d$（Mobius 加法 $\oplus_c$ 与边界范数裁剪） → 双曲测地距离 $d_{\mathcal{B}}(\mathbf{x}, \mathbf{y})$ × 教师置信度调制对齐损失。
- **主要实验结果**：
  - `nuScenes LP`：**`60.07`**、`SemanticKITTI LP`：**`53.29`**；`nuScenes 1%/5%/10%/20%` 微调：**`65.74 / 70.30 / 73.53 / 78.86`**（显著优于 SuperFlow++）；`SemanticKITTI 1%`：**`57.78`**。
  - **跨数据集 UDA（Tab. II）**：`N→K 47.1`、`K→N 59.8`、`N→W 49.6`、`W→N 60.5`（平均 `54.2`）。
- **论文局限性**：双曲流形计算带数值裁剪边界 $\epsilon$ 稳定风险（需防梯度爆炸），且未在基于 Transformer 的强骨干（PTv3/LitePT）及在线全模态融合架构上验证。
- **与 DITR 及本项目的差异**：DITR 默认无置信度区别、直接在欧氏层对全部投影点等权注图；`CoHiD` 用 **双曲层级几何 + 教师置信度衰减** 直接打中“跨模态冲突污染与层次类别不清”痛点。
- **可借鉴之处**：为研究主线 **Q（冲突感知与蒸馏可靠权重）与跨传感 UDA（`N↔K` / `N↔W`）** 提供直接思路：在进行任何图像特征注入或蒸馏前，**必须按视觉投影局部置信度降权噪声点（`C31`）**。

---

### P218 SuperFlow++
- **论文名称**：*Enhanced Spatiotemporal Consistency for Image-to-LiDAR Data Pretraining*（`SuperFlow++`）
- **发表时间**：2025-03-25（最近更新 2025-12-08）
- **期刊或会议名称**：arXiv（注释标注 IEEE Transactions on Pattern Analysis and Machine Intelligence；元数据未标注录用状态及 DOI）
- **论文状态**：`[arXiv 预印本]`（注明为 TPAMI 投递/扩展版本）
- **论文链接**：https://arxiv.org/abs/2503.19912
- **是否开源**：继承仓库生态 `https://github.com/Xiangxu-0103/SuperFlow`（依托 `PCSeg` / `MMDetection3D`）。
- **提出的具体问题**：单帧图像-雷达蒸馏丢弃了连续驾驶序列中极丰富的时序一致性信息，使稀疏远处点在单帧中既缺图像覆盖又缺跨帧聚合。
- **解决该问题的方法**：利用序列激光扫描建立**稠密到稀疏（D2S）跨视角与时序流一致性约束**：先聚合短时序点形成较稠密参考帧并与多帧视角绑定，再用对比与一致性损失迫使单帧 3D 学生学得跨越帧间遮挡与距离稀疏化的稳定语义。
- **核心网络结构**：
  - **训练协议**：预训练 50 epochs（比初代 SuperFlow 的 150 epochs 大幅提速），常规 `ViT-L` 教师 + 3D 稀疏骨干。
  - **外部预训练与额外模态**：预训练期间使用多帧雷达+相机，推理仅纯单帧 3D。
  - **张量数据流**：时序外参配准多帧点投影 `[u, v, 1]` → 视角一致性对比 $\mathcal{L}_{\text{con}}$ + `D2S` 时空流正则 → 下游微调。
- **主要实验结果**：
  - `nuScenes LP`：`49.78`，`SK LP`：`50.92`；`nuScenes 1/5/10/20%` 微调：`61.83 / 66.30 / 71.07 / 77.63`；`SK 1% 50.33 / Waymo 1% 52.12`。
  - 虽大幅高于初代 ECCV’24 `SuperFlow`（`48.01/49.95/60.72`），但最新 ECCV’26 `HilDA` 与 `CoHiD` 已在其基础上进一步拉开 `+7–10` 线性探针优势。
- **论文局限性**：假设静态主导场景刚体时序配准成立，快速横穿动态目标容易在 D2S 聚合中产生拖影误蒸馏，且已被多层特征+扩散/双曲新工作超越。
- **与 DITR 及本项目的差异**：展示了“单帧→短时序聚合教师反哺单帧”如何显著提升稀疏远处点云的语义表征（与主题 T 相连）。
- **可借鉴之处**：在构建纯点 `C0` 强基准时，若不想增加推理延迟，可用 **多帧离线稠密化/时序视角教师作为训练期软正则（参考 `MFSeg` / `SuperFlow++`）**。

---

### P219 CodebookKD
- **论文名称**：*Codebook-Guided Cross-Modal Knowledge Distillation for Structurally Heterogeneous Features*（`CodebookKD`）
- **发表时间**：2026-09-29（最近更新 2026-10-01）
- **期刊或会议名称**：NeurIPS 2026
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2609.37243
- **是否开源**：否（正文与元数据未公开代码地址）。
- **提出的具体问题**：模态异构的特征（如 2D 连续纹理与另一非同构模态）在空间维度 $L^{(m)}$、通道含义 $D^{(m)}$ 和结构分布上极度不匹配，直接写线性投影强行 L2/余弦对齐往往丢失结构信息或坍塌。
- **解决该问题的方法**：提出以冻结/学习得**离散编码本（Codebook）作结构化跨模态桥梁**：教师提取全局与语义离散码本，学生侧在量化阶段保留一定比例（分割设定固定 `12.5%`，分类 `50%`）的教师核心离散编码并联合预测，从而在无需像素级空间硬对齐的前提下对齐特征几何流形。
- **核心网络结构**：
  - **算力与周期**：单机 `NVIDIA RTX PRO 6000 96GB`，额外对齐训练 stages 均训 `100 epochs`。
  - **外部预训练与额外模态**：主测音频/视频/图像（RAVDESS, VGG-Sound, CrisisMMD, MM-IMDB）及二维 RGB↔Depth 分割（NYU-Depth），**无 3D 点云 LiDAR 实验**。
  - **张量数据流**：异构教师与学生表征 $\mathbf{z}^{(t)}\in\mathbb{R}^{L^{(t)}\times D^{(t)}}, \mathbf{z}^{(s)}\in\mathbb{R}^{L^{(s)}\times D^{(s)}}$ → 共享量化编码本空间离散匹配（固定保留 `12.5%` 教师码本条目）→ 任务微调。
- **主要实验结果**：
  - `NYU-Depth RGB↔Depth 分割`（Tab. 2）：`Depth→RGB` `0.5632 mIoU`，`RGB→Depth` `0.5218`，均胜一般蒸馏与跨模态 Gap-aware 基准。
- **论文局限性**：`Appendix B.4` 坦承代码保留比例（50% / 12.5%）依赖经验固定设定而非自适应调节，且**完全未经 3D 稀疏点云 / 雷达外场检验**。
- **与 DITR 及本项目的差异**：非三维点云任务论文；但其针对 **“空间结构完全异构特征如何跳过硬对齐进行语义共享”** 提供了替代纯几何投影的离散码本视角。
- **可借鉴之处**：仅当面对 **无外参标定或剧烈视点偏差无法点对点映射（`P171 GeoFree-CoSeg` 拓展情景）** 或异构跨传感器对齐时可作离散原型词表桥梁（不直接作为主线首要候选）。

---

### P220 RePL
- **论文名称**：*RePL: Pseudo-label Refinement for Semi-supervised LiDAR Semantic Segmentation*（`RePL`）
- **发表时间**：2026-04-08（最近更新 2026-08-25）
- **期刊或会议名称**：ECCV 2026
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2604.06825
- **是否开源**：否（正文与元数据暂未附源码仓库链接）。
- **提出的具体问题**：半监督或伪标签蒸馏中，教师在罕见小类（如行人、锥桶）与远距离区域的预测含高比例系统性误标，直接用来训练学生会把教师错误固化和放大。
- **解决该问题的方法**：提出两阶段**伪标签精炼器（Pseudo-label Refiner）**：第一阶段误差估计器识别并掩盖高不确定不可靠伪标签点（经阈值置信分位 $\kappa=0.4$ 筛选）；第二阶段基于掩码周围可信上下文，通过混合监督与排斥/置信正则损失（$\mathcal{L}_{\text{rsup}}+\mathcal{L}_{\text{runl}}+\mathcal{L}_{\text{rmix}}$）主动**重建修复被遮盖区域的正确类别标签**。
- **核心网络结构**：
  - **主干与算力**：兼容 `Cylinder3D` / `SphereFormer` 等骨干；训练采用 **`8× NVIDIA RTX 6000 Ada`**，nuScenes `bs=8` / SemanticKITTI `bs=4`，AdamW `lr=5e-3`（余弦退火）。
  - **外部预训练与额外模态**：纯 3D LiDAR 半监督（仅用数据集自身 1%/10% 标注 + 其余无标注扫帧）。
  - **张量数据流**：基础教师预测伪标签 $Y$ → 误差定位模块按阈值 $\kappa=0.4$ 掩盖可疑区 → Refiner 结合局部可信预测和混合上下文精炼生成 $\hat{Q}_j$ → 反馈重训学生分割网络。
- **主要实验结果**：
  - `nuScenes 1% 标注`（Cylinder3D）：从原生自训练 `54.3` 一举跃升至 **`60.0` mIoU**（+5.7 pp）；稀有小类暴涨极其突出——**`traffic cone (0.09% 占比) +7.86 mIoU`、`pedestrian (0.27%) +6.47`、`vegetation +5.35`、`manmade +4.41`**；换用 `SphereFormer 1%` 亦从 `50.7` 提至 **`56.5`**。
  - 完整全量/半监督多比例（1%/10%/20%/50%）分别达 `nuScenes 60.0 / 74.4 / 75.0 / 75.8`、`SemanticKITTI 54.7 / 62.5 / 63.2 / 65.9`。
- **论文局限性**：增设了一个独立伪标签修复网络，增加半监督训练期算力开销；若教师对某未知小类完全盲目（系统全错无上下文线索）则修复失效。
- **与 DITR 及本项目的差异**：针对“教师伪标签有错怎么修”而非多模态实时推理。
- **可借鉴之处**：对本项目 **`STAGE2-DIST-01`（多模态 6 相机 DITR 教师教导纯 3D 学生）与半监督跨域无标注微调（如无标注 `SemanticSTF` 或异步相机帧）** 极有启发：用 DITR 教师教导纯点学生时，**不应全盘照收存在边界误差或高熵的教师 logits，而可按置信阈值分位筛选并精炼后再蒸馏（`C32`）**。

---

### P221 Vernata
- **论文名称**：*Vernata: Self-Supervised Learning of LiDAR Point Representations*（`Vernata`）
- **发表时间**：2026-08-07
- **期刊或会议名称**：IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS 2026)
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2608.06919
- **是否开源**：**是**，https://github.com/rai-opensource/vernata 。
- **提出的具体问题**：室内 `Sonata` 在室外稀疏多变化 LiDAR 数据上存在三座大山：密度变化剧烈、小 Batch 训练不稳定以及缺乏精细开放语义线索，导致从零或少样本微调极脆弱。
- **解决该问题的方法**：在 `Sonata` 框架上叠加三项室外专项改进：(1) **稀疏视角增强（SP）**模拟室外远距丢点变化；(2) **Sinkhorn-Knopp 记忆库（MB）**在小批量下保持原型均衡分布稳定；(3) 引入 `DINOv2` 跨模态蒸馏（**CMD**）补齐语义细节。
- **核心网络结构**：
  - **主干/评估头**：`Sonata (PTv3 骨架)` 自监督编码器 + 轻量线性评估头（`9k–37k` 参数）。
  - **外部预训练与额外模态**：训练期依赖 `DINOv2` 真实图像蒸馏；下游推理纯点云。
  - **张量数据流**：3D 稀疏视角增强视图进入 `Sonata` Student/EMA Teacher ↔ Sinkhorn Memory Bank 稳定分布 + `DINOv2` 特征匹配监督 $\mathcal{L}_{\text{sim}}$。
- **主要实验结果**：
  - 线性探针对比原版 `Sonata`：`TartanGround` **`54.7`**（`+6.0` vs Sonata `48.7`）、`Waymo` **`69.0`**（`+8.4` vs Sonata `60.6`，微调 `63.0 / 69.0`）；消融显示仅靠 `CMD`（`53.4 / 67.4`）和加上 `SP+MB`（`54.7 / 69.0`）缺一不可。
  - **数据规模对比洞见（Tab. III）**：在极小数据（`$n=220$`）中自监督+线性头击败全监督微调基线 `+2.5` mIoU；但在全量大数据（`Waymo n=23,691`）上，配有 **`7.5M` 参数重解码器的全监督 `PTv3` 仍大幅反超 Vernata 线性探针**。
- **论文局限性**：原文坦承两项重要事实：(1) 真实预训练的 `DINOv2` 在合成图数据集 `TartanGround (+4.6)` 上的跨模态助力显著弱于真图 `Waymo (+6.7)`（域差异风险）；(2) 在大样本充足标注场景中，单纯轻量化线性头（9–37k）上限依然远不及全容量端到端解码器（7.5M）。
- **与 DITR 及本项目的差异**：再次证实“小样本少标注时 2D 教师强拉作用巨大，但当全量标注充足时，点云本身重型解码端能力不可低估”；而且公开开源可即插检验 `Sonata`。
- **可借鉴之处**：为本项目正在预检准备的 **`Sonata` 探针试验与跨合成/恶劣域 2D→3D 蒸馏** 提供现成开源室外适配基建（记忆库抗小 Batch 崩溃 + 稀疏视角增强）。

---

### P222 Casper3D (Bayesian Inversion of 2D VFMs)
- **论文名称**：*Lightweight 3D Feature Pretraining by Bayesian Inversion of 2D Foundation Models*（`Casper3D`）
- **发表时间**：2026-06-19
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2606.21292
- **是否开源**：否（正文与元数据暂未公开代码库）。
- **提出的具体问题**：常见 2D-to-3D 升维方法要么直接把多个视角特征简单均值池化（丢失视角相关高频几何与不确定性），要么端到端重训庞大 3D 网络造成显存耗时双高。
- **解决该问题的方法**：将三维规范语义表征的逆向渲染/重投影构建为**变分贝叶斯反演问题（Casper3D）**：设每点的潜在规范 3D 语义遵循高斯分布 $q_\phi(z_i|\mathcal{C}_i)=\mathcal{N}(\mu_i,\mathrm{diag}(\sigma_i^2))$，利用轻量可微编码器与多视角重投影余弦观测似然 $\mathcal{L}_{\text{heldout}}$（不依赖海量 3D 卷积参数）学习既兼容多视角视觉一致性、又显式建模**不确定度方差 $\sigma_i^2$** 的轻量 3D 规范特征。
- **核心网络结构**：
  - **计算与资源**：总参数量参考对照 `35.6M`（表 2b 轻量核心架构推理极低：仅 **`0.64 GFLOPs`、`14.4 ms` 推理耗时、`150 MB` 峰值显存**）；单张 **`NVIDIA RTX A6000`** 训练 **`50 epochs`**（每轮 `10,000` 步，`bs=512`，`lr=5e-5`）。
  - **外部预训练与额外模态**：复用冻结 2D VFM 多视角输出 + 精确已知 3D 场景几何与相机外参进行多视角反投影训练。
  - **张量数据流**：多视角图像特征集合 $\{(\mathbf{x}_{ij}, T_j)\}$ → 轻量聚合得 $e_i, a_i$ → 变分编码高斯分布 $z_i \sim \mathcal{N}(\mu_i, \sigma_i^2)$ → 渲染解码预测留出视角特征 $\hat{x}_{ik}$ 计算 $1 - \cos$ 重投影误差。
- **主要实验结果**：
  - `ScanNet` 分割达 **`64.6`** mIoU，加轻量 3D 蒸馏达 **`65.8`**（室内多视角自监督表征基准上以极小计算代价追近甚至超越重型方案）。
- **论文局限性**：`Limitations` 直言本方法必须依赖训练与部分测试阶段精确真值三维网格/点几何及多视角精确相机姿态来做多视角重投影验证，在缺乏重叠多视角的单摄像头稀疏外场场景下无法直接工作。
- **与 DITR 及本项目的差异**：DITR 采用简单确定性投影读取，多相机交叠区域（如 nuScenes 6 相机边缘接缝）或单相机多帧仅做粗糙池化，**没有任何方差不确定度输出**；Casper3D 为多视角 2D 特征汇聚引入天然的概率均值与方差表征。
- **可借鉴之处**：为 **`Plan C` 处理相邻多相机交叠视觉冗余与视角置信方差加权** 提供了严格概率数学启发——重叠区特征汇聚不仅输出加权期望，还可显式以多视角一致性方差 $\sigma_i^2$ 作**可信度拒配/残差收缩依据**。

---

## 类别 C：独立视觉分支优化（`P223–P231`，严格区分冻结 VFM 可用 vs 需训练）

> **科学门槛前置定义**：针对题目关切的“独立优化图像分支”核心界限，本组严格划分两类机制——**(C.1) 冻结 VFM 可直接加载或微参接入**（不改权重/无需重训全量 ViT，仅换层、零参归一化、重播推理或微参上采样）；**(C.2) 必须重训 ViT 或依赖额外 2D/图文监督**（若套用于冻结 DINOv2/v3，无法仅靠插拔生效）。

### C.1 冻结 VFM 可直接使用（`P223–P226`）

### P223 AnchorUp
- **论文名称**：*AnchorUp: Anchoring Feature Upsampling on a Classical Interpolation*（`AnchorUp`）
- **发表时间**：2026-11-18
- **期刊或会议名称**：WACV 2027
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2611.24296
- **是否开源**：**是**，https://github.com/KotaroHorikawa/AnchorUp 。
- **提出的具体问题**：`AnyUp / JAFAR / FeatUp` 等通用深层可学习特征上采样器参数较重（`AnyUp` 约百万级参数）或速度慢，并且在弱纹理与低分辨率时常发生结构偏移，甚至在多骨干线下探针上不敌最简单的双线性插值（Table 3 实证反超失败例）。
- **解决该问题的方法**：**[冻结 VFM 可直接使用（仅增极轻上采样器）]** 提出以经典插值（Bilinear / Bicubic）为锚基座的残差上采样：在冻结 DINOv2/DINOv3 等主干后接轻量 CNN 细节残差网，并以标量门控参数 $\alpha$（实测稳健在 $\alpha \approx 0.62$）线性合并经典低通插值锚与学到的高频细化残差。
- **核心网络结构**：
  - **参数量与耗时**：新增上采样器仅 **`0.167M`** 参数；推理 **`16.21 ms`**（比 `NAF` 快 **`1.6×`**，投影特征行延迟 `0.07 ms` 级别）。
  - **外部预训练与额外模态**：纯 2D 视觉冻结骨干之上的轻量上采样模块，无需全 ViT 重训；支持跨 7 大主流 VFM（`DINOv3, Franca, CLIP, SigLIP2, PEcore, PEspatial, RADIO`）。
  - **张量数据流**：低分冻结 ViT 特征 $F_{\text{lr}}\in\mathbb{R}^{B\times d\times h\times w}$ ＋ 原图引导 $I_{\text{hr}}$ → 经典插值支路 $\mathrm{Interp}(F_{\text{lr}})$ 与极轻量卷积高通残差 $\Delta(F_{\text{lr}}, I_{\text{hr}})$ 经 $\alpha$ 混合输出高分稠密特征。
- **主要实验结果**：
  - `Cityscapes` 跨 7 骨干线性探针均值为全局领先，`+0.56 mIoU`（7 大骨干中领跑 5 个，含 `DINOv3`、`RADIO`），`VOC linear probing +0.4 mIoU`。
  - **诚实反面例**：在 3 个纯图文对比主干（image-text backbones）上反而掉点高达 `-1.05 mIoU`。
- **论文局限性**：`Section 6 Limitations` 承认两局限：(1) 锚基座依赖人工预选（Bilinear 还是 Bicubic 随基准变化）；(2) 全局共享单标量门控 $\alpha$ 在锚定不可靠的细尖纹理/边界区域无法做空间自适应收缩。
- **与 DITR 及本项目的差异**：DITR 原版直接做粗双线性插值，`EXP-L-RECOVERY` 已证明哪怕 2 轮中将插值点采样从模糊局部改为 `center_select` 也能赢 `+0.29 pp`；本项目已入账 `AnyUp/NAF` 作为上游候选，而 `AnchorUp` 仅需 `0.167M`（约为 `AnyUp 3.38 MB` 一小半且快过 `NAF 1.6x`）。
- **可借鉴之处**：**[优先 `Plan A/B/C` 独立图像支路候补 `C33`]**：在冻结 DINOv2/DINOv3 下替换 `AnyUp` 作高性价比特征超分基准，且可进一步把其标量门 $\alpha$ 改造成空间/点距离条件门控（直接解决原文限制 2）。

---

### P224 UnsupSeg_Bias (LayerNorm Bias Removal)
- **论文名称**：*Unsupervised Semantic Segmentation Facilitates Model Understanding*（本台账简称 `UnsupSeg_Bias / SSL-Rep-Seg`）
- **发表时间**：2026-05-28（最近更新 2026-07-02）
- **期刊或会议名称**：ECCV 2026 (Camera-ready accepted)
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2605.29691
- **是否开源**：**是**，https://github.com/Kainmueller-Lab/ssl-rep-seg 。
- **提出的具体问题**：冻结自监督 ViT（尤其 **`DINOv3`**）最后一层密集 Patch 特征带有严重各向异性通道均值偏移与背景全局漂移（全局主导方向吞没局部几何语义分化）。
- **解决该问题的方法**：**[冻结 VFM 可零参数直接生效]** 验证只需对 **冻结 `DINOv3` 最后一层输出 Patch Tokens 施加极简的 `LayerNorm` 去均值中心化校准（或对照去掉不恰当残差偏置）**，无需重新训练任何骨干权重，即可清洗特征余弦聚类空间。
- **核心网络结构**：
  - **额外参数/训练代价**：**`0` 新增主干重训参数**；仅无参数 `LayerNorm`（论文评测头用固定 5,000 步 Adam `batch-wise k-means` 探测特征可分性）。
  - **外部预训练与额外模态**：直接作用于冻结 `DINOv2 / DINOv3 / 8` 族现有 VFM 权重。
  - **张量数据流**：冻结 ViT 末层 Patch 输出 $F\in\mathbb{R}^{B\times N_p\times D}$ → 逐 token 执行通道中心化 `LayerNorm(F)` → 余弦相似度/线性语义映射。
- **主要实验结果**：
  - 仅通过无参数特征层规范化处理，`DINOv3` 在 Cityscapes 等密集无监督语义分割评测上暴增 **`+15.34 / +15.75 mIoU`**，彻底打破全局通道坍塌。
- **论文局限性**：`Conclusion` 指出该效果在**无监督簇分裂与冻结浅线性探针下最为惊人**，一旦外加高容量有监督重型解码器，直接收益幅度会部分被后续线性/非线性变换吸收；在有监督微调流中的真实边际增效尚待受控隔离测定。
- **与 DITR 及本项目的差异**：`DITR` 将冻结 `DINOv2-L / DINOv3-L` 中多层投影通道直接送进线性层与点特征拼接，从未检验**末端 token 是否存在系统通道偏置**，极可能导致点特征和视觉特征之间被迫用大量学习容积抵消中心漂移。
- **可借鉴之处**：**[零成本零重训即插探针 `C34`]**：接入 **`DINOv3-L`** 或继续深挖 `DINOv2-L` 时，将其加入多尺度特征投射前与 `INSID3 (P157)` SVD 去绝对坐标偏置联合做 A/B 对照。

---

### P225 GramLoop
- **论文名称**：*GramLoop: Training-Free Gram-Gated Replay for Robust Dense Prediction*（`GramLoop`）
- **发表时间**：2026-08-29（最近更新 2026-09-03）
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2608.29113
- **是否开源**：承诺开源待公布（公开宣言 *Code will be released at https://github.com/cheyan9/GramLoop*，正文链接当前尚不可访问）。
- **提出的具体问题**：冻结的 `DINOv3` 面临雨雾模糊、光照失真等图像域腐蚀时，单遍前向产生的稠密特征结构发生空间均匀性坍塌，但重训 VFM 对抗恶劣天气不仅算力高而且破坏清朗域表现。
- **解决该问题的方法**：**[冻结 VFM 免训练推理增强]** 提出免训练**末层 Gram 矩阵门控反馈重播（Training-Free Gram-Gated Replay）**：推理阶段截取 DINOv3 后段若干层窗口执行局部“二次回路重播”，利用末层 Patch 间二阶 Gram 协方差一致性指标作为**逐块空间门控**，选择性将重播细化增量写入置信低落或局部模糊的 Patch 端点，同时绝不修改主干权重。
- **核心网络结构**：
  - **额外参数量**：**`0` 训练参数**（完全免训练推理干预）。
  - **耗时/算力瓶颈**：因执行部分层二次重播窗口与后缀计算，在单卡 `NVIDIA H100 SXM5 64GB`（`bs=1`）上产生约 **`1.96×`** 的额外视觉前向计算代价。
  - **外部预训练与额外模态**：纯视觉冻结 `DINOv3`（ADE20K 及腐蚀域测试）。
  - **张量数据流**：冻结 `DINOv3` 首遍输出末端特征 → 截取局部浅/深交互层回放计算提案 $\Delta F_{\text{replay}}$ → 测算每个 Patch 相对 Gram 一致性漂移权重 $g_i\in[0,1]$ → 选择性更新 $F_i \leftarrow F_i + g_i \Delta F_{\text{replay},i}$。
- **主要实验结果**：
  - 不仅提升分布外与腐蚀鲁棒性，在干净 `ADE20K` 上亦不退化反升 **`+0.165 mIoU`**（同时验证与原网络强耦合端点稳定性）。
- **论文局限性**：`Conclusion` 直言推理代价增至约 **`1.96×`**（在多相机如 nuScenes 6 张高分图上若全图全帧开启将成极严重延迟障碍）；目前未测试对 `SemanticSTF` 真雾雪多模态辅助的价值。
- **与 DITR 及本项目的差异**：DITR 使用单程冻结前向，图像一遇雨雾退化就向点云注入腐败信号；GramLoop 提供了一条“不训练一参数即可原位自我纠错图像特征”的新路线，但代价过高不能全视角盲目开启。
- **可借鉴之处**：**[恶劣天气（SemanticSTF）按需触发推理防线]**：由于代价 `1.96×`，不宜在 6 相机晴天常态开启，仅建议作为 **`Plan C` 极端降质图像分支或教师离线生成高精标签** 备选（或仅对经图像质量门标定为“雾雨模糊”的单相机子图局部触发）。

---

### P226 LFR (Last-Layer-Centric Feature Recombination)
- **论文名称**：*Last-Layer-Centric Feature Recombination: Unleashing 3D Geometric Knowledge in DINOv3 for Monocular Depth Estimation*（`LFR`）
- **发表时间**：2026-04-29
- **期刊或会议名称**：arXiv（18 pages, 6 figures, 6 tables）
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2604.26454
- **是否开源**：否（正文与元数据暂未公布代码地址）。
- **提出的具体问题**：常规多尺度特征抽取习惯均分挑选 Transformer 第 `[6, 12, 18, 24]` 浅至深层特征，然而逐层相关性剖析表明 `DINOv3` **更深层的特征（相邻或靠近末层）虽然看似相似但各自编码了极具互补性的细粒度 3D 立体几何先验**，浅层直接混入反而掺杂低级纹理噪声。
- **解决该问题的方法**：**[冻结 VFM 可搭配轻量适配器直接使用]** 冻结 `DINOv3` 主干，放弃传统浅-深均分抽层，改为挑选**与最后一层余弦相关性最低且靠后的深层作为辅助几何层 $a_k$**，并通过轻量适配器把辅助层三维几何特征直接**以最后一层为核心重组融汇**进末层解码输出。
- **核心网络结构**：
  - **额外参数量**：仅轻量融合适配器（`DINOv3-B: 120M -> 127M` 新增 **`7M`**；`DINOv3-L: 342M -> 350M` 新增 **`8M`**，基于 DPT 协议）。
  - **外部预训练与额外模态**：作用于冻结 `DINOv3-B/L` 权重之上，单目 RGB（NYU Depth v2 / KITTI 深度估计）。
  - **张量数据流**：冻结 `DINOv3` 提取末层特征 $F_{\text{last}}$ + 与之相关性最弱且富含几何差异的深层候选 $\{a_k\}$ → 轻量特征重组适配器投影拼接/门控增强 $F_{\text{last}}$ → 供下游头解码。
- **主要实验结果**：
  - `NYU Depth v2`：`DINOv3-L + LFR` 将 `AbsRel` 从 `0.060` 降至 **`0.057`**、`RMSE` `0.212 -> 0.206`。
  - `KITTI` 驾驶场景：`DINOv3-L + LFR` 将 `AbsRel` 从 `0.046` 降至 **`0.043`**、`RMSE` `1.794 -> 1.711`（`DINOv3-B` 亦有同向提升）。
- **论文局限性**：原文在深度估计上实证有效性，尚未直接迁移验证**三维点云语义分割的图像多尺度提取接口**，且仍增加 `7–8M` 轻量 2D 适配器可训权重（依赖下游训练信号调整适配器）。
- **与 DITR 及本项目的差异**：这正正切中了本项目的 **`EXP-D0` 实际服务器发现——原 DITR 对 4 个注入层级（0/1/2/3）依赖极度不均（仅保留 Stage 0 为 `74.07`，单 Stage 2/3 暴跌至 `35.85/36.29`，而去掉 Stage 2/3 仍剩 `80.39/80.42`）！** DITR 硬取 `[2,5,8,11]` 或均分 4 层的抽层惯例从未检查 `DINOv2/v3` 到底哪几层携带最强互补三维几何语义。
- **可借鉴之处**：**[立刻低成本诊断 + 潜在高价值机制 `C35`]**——在不重训 DINOv3 主干的前提下，把**抽取层级选择（以末层互补深层替代均匀抽层）+ 轻量末层几何重组**接入 **`Plan A / B / C` 的冻结视觉抽取端**，尤其有益于为远距目标提供缺图难学到的单目几何深度辅助！

---

### C.2 需要独立训练、重训骨干或额外图文监督（`P227–P231`）

### P227 Dino U-Net
- **论文名称**：*Dino U-Net: Exploiting High-Fidelity Dense Features from Foundation Models for Medical Image Segmentation*（`Dino U-Net`）
- **发表时间**：2025-08-28（最近更新 2026-05-08）
- **期刊或会议名称**：MICCAI 2026
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2508.20909
- **是否开源**：**是**，https://github.com/yifangao112/DinoUNet 。
- **提出的具体问题**：冻结大型 `DINOv3` 等模型迁往专业细分垂域（医学图像）时，由于其低分 patch 化丢失精细边缘高频细节且缺领域适应度，直连简单解码器边界泛化差。
- **解决该问题的方法**：**[需要下游标注联合训练微参]** 在冻结 `DINOv3` 与传统卷积 UNet 编码器之间搭建**可变形双分支适配器（仅 `0.2–0.5M` 可训参数）+ 保真注意力投影模块（FAPM）**，以多尺度卷积局部细节补偿冻结 VFM 的高频边缘损失，并随任务语义损失端到端联合更新适配头与解码器。
- **核心网络结构**：
  - **可训适配器规模**：仅 **`0.2–0.5M`** 参数（相比重训 ViT 极轻量，但不能零训练生效）。
  - **训练协议**：在 `NVIDIA H100` 上训练 **`200 epochs`（每轮 250 iter，Polynomial LR `1e-3`）**。
  - **外部预训练与额外模态**：基于 `DINOv3` 权重 + 7 个医学 2D 密集分割标注数据集（含 `Kvasir-SEG`、`m2caiSeg` 等，无点云数据）。
  - **张量数据流**：输入图像分两路：主干冻结 `DINOv3` 与轻量空间 CNN 支路 → 跨分支 `Deformable Adapter`（`0.2–0.5M`）注入空间先验 → 经 `FAPM` 高保真投影桥接入 2D U-Net 解码输出密集掩码。
- **主要实验结果**：
  - 在 7 个跨模态医学分割公开数据集上显著超越同级 CNN/Transformer 与基准 DINO 解码策略。
- **论文局限性**：(1) 需要**目标域大量 2D 逐像素真值掩码**充分监督适配器与 U-Net 解码器；(2) 未验证在强纹理室外道路多视角（且仅 3D 语义监督无 2D GT 掩码）场景中仅靠 `0.2–0.5M` 2D CNN 支路反传是否过拟合。
- **与 DITR 及本项目的差异**：和项目现有待测试的 `Rein`（`simple_reins` 微调适配器）思路类似但更重图像侧密集卷积融合；核心障碍在于我方 **`nuScenes` / `SemanticSTF` 主任务只有 3D 点云级语义标签，缺乏稠密 2D 像素全掩码监督**。
- **可借鉴之处**：若本项目日后补充“稀疏点投影 2D 伪标签 / 2D 辅助分支”监督，`Dino U-Net` 的 `0.2–0.5M` 双支高保真边界注入设计可显著弥补纯 ViT 16×16 网格边缘模糊（比全微调 DINOv3 省显存得多）。

---

### P228 ALiBi-Dv2 (What DINO saw)
- **论文名称**：*What DINO saw: ALiBi positional encoding reduces positional bias in Vision Transformers*（`ALiBi-Dv2`）
- **发表时间**：2026-03-17（最近更新 2026-11-12）
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2603.16840
- **是否开源**：**是**，https://github.com/tldr-group/dino-saw （MIT 协议；同时记录了与 `dinov3/issues/17` 的官方讨论追踪）。
- **提出的具体问题**：通过 `(x,y)` 坐标线性探针揭露出一个极关键隐患——`DINOv2-S` 在纯无意义背景噪声上已经存在高达 **`R^2_noise = 0.89`** 的绝对位置泄露，而引入 RoPE 的 **`DINOv3-S+` 更是恶化到高达 `R^2_noise = 0.98`**（局部纹理几乎沦为空间坐标系线性斜坡）。
- **解决该问题的方法**：**[需要微调 ViT 骨干本身]** 将原有绝对可学习位置编码替换为相对线性偏置 **`ALiBi` 注意力偏置**，并在自监督权重上执行**微调改造（ALiBi-Dv2）**，强行抹除绝对空间坐标系寄生特征。
- **核心网络结构**：
  - **操作对象**：直接改造 ViT 自注意力矩阵打分（加 $\mathbf{q}_i\mathbf{K}^\top + m\cdot [-(i-1),\dots,0]$ 相对衰减偏置），并对已有 `DINOv2` checkpoint 开展无监督/自监督再微调。
  - **外部预训练与额外模态**：基于 `DINOv2 / DINOv3` 官方权重，测试图像显微材料及 `ADE20K` 语义分割（非 3D）。
  - **张量数据流**：ViT 注意力计算注入双向距离线性衰减惩罚 → 微调收敛消除像素绝对网格偏置。
- **主要实验结果**：
  - 位置噪声探针泄漏 `R^2_noise` 从 **`DINOv2 (0.89)` / `DINOv3 (0.98)`** 骤降清洗至 **`ALiBi-Dv2 (-0.85)`**，真实语义比例与微结构无偏分割精度上升。
- **论文局限性**：`Section 5` 指出需重写注意力位置接口并**对 VFM 权重进行微调**（否则直接换位置编码无法保持原有特征分布），且未尝试完全从零海量数据预训整个 ViT。
- **与 DITR 及本项目的差异**：这在机制诊断层面补齐了 `INSID3 (P157)` 的证据链——为什么原 `DINOv3` 在室外广角强畸变或多相机旋转视图上可能比 `DINOv2` 带有更强二维网格坐标斜坡偏置（`0.98`）！
- **可借鉴之处**：不建议直接零微调改底层 PE；正确用法是**先借 `INSID3` 零参正交 SVD 与 `UnsupSeg_Bias` LayerNorm 验证冻结下清除坐标斜坡能否增益 3D 分割**，避免盲目破坏 DINOv3 原厂预训练权重。

---

### P229 Active Spatial Guidance (ASG)
- **论文名称**：*Active Spatial Guidance: Eliminating Injected Positional Mechanisms in Vision Transformers*（`ASG`）
- **发表时间**：2026-07-01
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2607.00580
- **是否开源**：**是**，https://github.com/cloudlc/asg 。
- **提出的具体问题**：传统方法强行往输入或注意力层塞入 AbsPE / RoPE / ALiBi 作为被动的空间索引提示，导致特征层被外部固定位置信号混杂；能否让网络完全依靠自身局部/高层语义交互“主动学会空间序”？
- **解决该问题的方法**：**[需要从零重训整个 ViT]** 完全剥除一切注入式位置编码（No-PE），在标准 `DINOv3 ViT` 从零训练过程中引入空间行列位置预测辅助损失 $\mathcal{L}_{\text{spatial}}$ 与极简引导令牌 $N_{\text{sp}}$，迫使网络内部学会干净的功能性空间关联。
- **核心网络结构**：
  - **主干规模**：`DINOv3 ViT-S / ViT-B` 骨干（无 AbsPE/RoPE/ALiBi）。
  - **训练需求**：须**完全从零重训 ViT 主干**（ImageNet-100 分类、ADE20K 分割、Hypersim 单目深度）。
  - **张量数据流**：图像 Patch Tokens + 空间引导 tokens $S=N+N_{\text{sp}}$ → 无 PE 的 ViT 编码得特征 $F$ → 轻量行列解码头 $\hat{T}^{\text{row}}, \hat{T}^{\text{col}}$ 监督优化。
- **主要实验结果**：
  - 同条件从零对比：`ImageNet-100 Top-1` `ViT-S` **`69.80 ± 0.84`**（高于 `RoPE 67.74`、`AbsPE 65.61`），`ViT-B` **`72.26 ± 0.70`**（高于 `RoPE 68.09`）；`ADE20K` 与 `Hypersim` 深度亦超越 `ALiBi`（深度 `+5.9` 相对指标增益）。
- **论文局限性**：**无法应用于已冻结的大型预训练模型（例如无法直接零成本插到官方 `DINOv3-L (LVD-1689M)` 权重上）**，因为从头重训十亿图级自监督大模型超出常规课题组预算。
- **与 DITR 及本项目的差异**：属底层视觉基础架构预训练理论探索，与“基于冻结或微参适配 VFM 辅助 3D 分割”直接工程条件不兼容。
- **可借鉴之处**：科学定位清晰——明确列为**需重训骨干不可直接冻结复用的对比档案**，不耗费有限 H800 算力去从零重训 ViT。

---

### P230 dinov3.seg
- **论文名称**：*dinov3.seg: Open-Vocabulary Semantic Segmentation with DINOv3*（`dinov3.seg`）
- **发表时间**：2026-03-19
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2603.19531
- **是否开源**：否（正文与元数据暂未提供公开源码仓）。
- **提出的具体问题**：即便是 `dinov3.txt` 这类文本对齐视觉模型，依然直接继承全局对齐思维而导致高频像素定位失准（边缘粘连），缺乏面向密集开放词表分割的精细空间-文本对齐。
- **解决该问题的方法**：**[需要额外图文监督与全对齐微调]** 在 `dinov3.txt` 基础上构造**全局与局部双重文本表征协同对齐（Global + Local Textual Embeddings）**以及训练/推理一体局部引导聚合策略（**LGA**），专门加强稠密语义区域定位清晰度。
- **核心网络结构**：
  - **训练条件**：使用 **`4× NVIDIA A100 80GB`** 服务器开展图像-文本语义微调训练。
  - **外部预训练与额外模态**：强依赖视觉基础模型 + 大规模文本标签对齐监督（非纯粹 3D 监督）。
  - **张量数据流**：图像 $I \rightarrow (\phi_{\text{CLS}}, \phi_v)$；文本 $c \rightarrow (\phi_t^g(c), \phi_t^l(c))$ → 局部引导聚合匹配密集语义分布。
- **主要实验结果**：
  - 五大开放词表 2D 分割基准均值达 **`50.44 mIoU`**（`ADE-847 20.09`, `PC-459 27.80`, `ADE-150 42.19`, `PC-59 64.27`, `PAS-20 97.86`）。
- **论文局限性**：必须依托大规模 2D 开放图文对重训/微调多模态对齐头；针对闭合集 `nuScenes 16类` 与冻结 pure-DINOv3 直接注入 3D 点云而言属于不必要额外图文训费。
- **与 DITR 及本项目的差异**：针对 **2D 开放词表分割**，如果直接接入冻结 `dinov3.txt / dinov3.seg` 作点云视觉编码器，需防止其中“为配合文本对比而引入的空间钝化/图文偏置（对照 `AnchorUp` 发现图文模型容易输 `1.05 mIoU`！）”。
- **可借鉴之处**：若本项目后期拓展开放词汇 3D 分割分支（参考 `Mosaic3D` / `LOSC`），可作为 2D 侧强开放教师替换旧 CLIP/OpenSeg。

---

### P231 dino.txt (DINOv2 Meets Text)
- **论文名称**：*DINOv2 Meets Text: A Unified Framework for Image- and Pixel-Level Vision-Language Alignment*（`dino.txt`）
- **发表时间**：2024-12-20
- **期刊或会议名称**：arXiv（Meta AI）
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2412.16334
- **是否开源**：正文引用了 `DINOv2` 生态，本文特定 `dino.txt` 自身未在正文与元数据单列专门独立 GitHub 仓库链接。
- **提出的具体问题**：冻结 `DINOv2` 拥有比 CLIP 强得多的密集像素理解力但完全听不懂语言提示；如果全解冻 DINOv2 进行图文对比（CLIP 式）又极易毁掉精细空间结构。
- **解决该问题的方法**：**[需百万级图文对齐训练额外文本塔与池化适配模块]** 保持 `DINOv2` 视觉骨干主体**冻结**（大幅节省显存并支持大 Batch Size），利用 `LiT (Locked-image Text Tuning)` 范式仅训练**末端额外 1–2 层视觉投影适配 + Patch/Register 均值池化拼合头 $\mathbf{g}=[\mathbf{c}'; \sigma([\mathbf{f}'_1..\mathbf{f}'_N])]$** 及预训练文本编码器，在图像级 `CC12M / curated data` 上一步学得图像级与像素级开放对齐能力。
- **核心网络结构**：
  - **算力与配置**：视觉编码器固定 `DINOv2 ViT-L/14`（主体冻结），文本编码器基于 `BERT-base` 初始化，依托 PyTorch `torch.compile` 在 `NVIDIA A100 80GB` 集群上大批量训练。
  - **外部预训练与额外模态**：必须引入海量图像-文本对数据集（`CC12M` + 数据筛选清洗）。
  - **张量数据流**：冻结 `DINOv2` → 极薄尾部投影 $\psi$ → `[CLS'; mean(Patches')]` 全局联合表示对齐文本向量 → 推理直接支持零样本语义分割热图。
- **主要实验结果**：
  - 零样本 `IN1K` 达 `70.0 / 71.3` 级别并在 `ADE20K` 开放零样本分割上实现显著提升（相对消融在 `ADE20K` 增 `+2.1 mIoU`），但原文 `4.5 Error Analysis` 诚实指出类名 prompt 写法敏感度极高。
- **论文局限性**：(1) 需要 A100 集群级别的 `CC12M+` 图像-文本对齐预训练，**纯闭合 3D 分割不值得为此重训图文头**；(2) `AnchorUp` 已实测证明经过图文对比改造的主干在部分纯视觉稠密几何线性探针中未必超越纯 DINOv3。
- **与 DITR 及本项目的差异**：再次厘清“图像本身更强”究竟是面向 **开放词表文本识别** 还是 **纯视觉稠密几何表征**。本项目闭集 16 类 3D 分割不需要文本语言识别力，真正缺乏的是高精度空间边缘与远距低像素语义区分，因此 **C.1 族纯冻结强化（`AnchorUp + INSID3 + LayerNorm + LFR`）比转去学图文更加对症！**
- **可借鉴之处**：若将来面向开放世界未知物体发现（如结合 `LIDO (P241)` 识别新异物体名称），可直接调现成权重替代 CLIP 作为无模糊伪影的 2D 开放语义查询塔。

---

## 类别 D：跨模态融合重构、专家路由、模态失衡与投影冲突（`P232–P239`）

### P232 UniD-Shift
- **论文名称**：*UniD-Shift: Towards Unified Semantic Segmentation via Interpretable Share-Private Multimodal Decomposition*（`UniD-Shift`）
- **发表时间**：2026-05-08
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2605.07356
- **是否开源**：**是**，https://github.com/shuaizhang69/UniD-Shift 。
- **提出的具体问题**：传统 LiDAR-RGB 融合黑盒拼接两路特征，既未区分跨模态共享语义与模态独占几何/外观线索，导致特征冲突与互扰，又让单网络对域漂移缺乏可解释性与稳定性。
- **解决该问题的方法**：提出可解释的**共享-私有显式特征分解与交错对齐框架（UniD-Shift）**：将 2D（SAM 视觉编码器）与 3D（SPTNet 几何编码器）各自特征线性拆为共享分量与私有分量 $\mathbf{F}^m = \mathbf{S}^m + \mathbf{R}^m$；对共享部分施以**二阶 Gram 矩阵相似对齐损失 $\mathcal{L}_{\mathrm{gram}}$**，对私有部分施以**正交去相关损失 $\mathcal{L}_{\mathrm{diff}}$** 防止冗余泄漏，再用 **`3D→2D` 共享交叉注意力**融合共享分量并与私有 3D 拼接 $[\mathbf{S}; \mathbf{R}^{3D}]$ 解码，外加 $\mathcal{L}_{\mathrm{xm}}$ 交叉 KL 蒸馏。
- **核心网络结构**：
  - **参数量与延迟**：总参数极重达 **`359.8M`**（其中可训参数 **`35.2M`**），单帧推理延迟高达 **`240 ms`**。
  - **外部预训练与额外模态**：同步配准的双模态（RGB 多视角 + 3D LiDAR）＋ 依赖重型 `SAM` 视觉骨干。
  - **张量数据流**：图像/点云独立编码 → $\mathbf{F}^m = \mathbf{S}^m + \mathbf{R}^m$ 分解（512 维）→ 算 $\mathcal{L}_{\mathrm{gram}}(\mathbf{S}^{2D}, \mathbf{S}^{3D})$ 与 $\mathcal{L}_{\mathrm{diff}}(\mathbf{R}^{2D}, \mathbf{R}^{3D})$ → $\mathbf{A}=\mathrm{Softmax}(\mathbf{Q}(\mathbf{S}^{3D})\mathbf{K}(\mathbf{S}^{2D})^\top/\sqrt{d})$ 融合生成 $\mathbf{S}_{1024}$ → 拼接 $[\mathbf{S}_{1024}; \mathbf{R}^{3D}]$ 解码（注：视觉私有 $\mathbf{R}^{2D}$ 亦协同训练但解码端以 3D 为主骨架）。
- **主要实验结果**：
  - `nuScenes val`（Tab. 1）：**`81.0`** mIoU（超越 `PTv3 80.2`、`CSFNet 80.8`、`2DPASS 80.5`；但仍略低于 `PTv3+PPT 81.2` 与 `U2MKD 83.1`；其中行人 `pedestrian 84.5`、建筑 `manmade 91.3`、植被 `88.9`）。
  - `nuScenes test`（Tab. 2）：**`81.2`** mIoU（高于 `MSeg3D 81.1`，低于 `SphereFormer 81.9 / U2MKD 84.2 / TASeg 84.6`）。
  - `SemanticKITTI val`：**`71.8`** mIoU（略胜同期 PTv3 `70.8` 约 +1 pp）。
- **论文局限性**：`Section 5.3 Limitations` **明确承认两大死穴**：(1) **强依赖 LiDAR 与相机间严密标定与同步对应**，跨传感器或失配/缺相机场景受限（完全没有设计 `V=0` 无图退化物理旁路！）；(2) 使用庞大 SAM 视觉编码器导致总参数高达 `359.8M`、**单帧耗时 `240 ms` 无法车载实时**。
- **与 DITR 及本项目 `Plan C (CBC-SLP)` 的撞车与新颖性审计**：`UniD-Shift` 与 `Plan C` 同样使用了“模态共享 + 私有子空间正交解耦”理念，**极易在审稿中遭到“技术相似性”追问**！但我们与它的核心学术差量十分锐利：(1) `UniD-Shift` 将双模态耦合在主干端（且 `nuScenes val` 仅 `81.0` 甚至不如 DITR 10 轮 `82.58` 且耗时 `240 ms`），一旦相机全黑/缺视角即失去核心输入通路；(2) 我方 `Plan C` 采用 **点云主干零损原生基础 Logits `C0` + 严格按点可用性隔离的可信局部视觉残差 `C1`**，共享-私有分解仅作用在残差可信增强层与 Stage A/B 蒸馏端，**`V=0` 物理零视觉调用、非重叠盲区零污染**，速度且面向实时轻量主干。
- **可借鉴之处**：可直接汲取其清晰的 **$\mathcal{L}_{\mathrm{gram}}$（共享通道关系对齐）+ $\mathcal{L}_{\mathrm{diff}}$（私有特征正交防复制）数学公式** 精炼 `Plan C` 中 `CBC-SLP` 候选设计，同时**把 `UniD-Shift` 的“全图依赖 240ms + 缺 V=0 保护”写进对照基线立论矩阵**！

---

### P233 CableMoE
- **论文名称**：*CableMoE: Harm-Regularized Mean-Residual Expert Fusion for Transmission-Corridor Segmentation*（`CableMoE`）
- **发表时间**：2026-11-23
- **期刊或会议名称**：arXiv（作者标注 Submitted to IEEE TPEC 2027）
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2611.30859
- **是否开源**：否（正文与元数据暂未公布代码仓库）。
- **提出的具体问题**：复杂输电走廊三维点云与图像多专家预测做常规概率平均已相当强，而直接引入自由“点级学习门控 MoE（Learned Point-wise MoE）”不仅容易学偏推翻正确基准（导致负优化），而且在个别专家缺席时表现脆弱。
- **解决该问题的方法**：提出**害罚正则化均值残差专家融合（Harm-Regularized Mean-Residual Expert Fusion）**：先明确引用了 **`PTv3` 与 `DITR`**，随后冻结 4 个预训练异构专家模型预测概率，构造严格锚定均值的极简残差输出 $p^* = \bar{p} + \alpha (q - \bar{p})$（其中校准固定 $\alpha = 0.75$，甚至最终版**直接拿掉了点级门控网络**），并在训练损失里加入**非对称害罚损失（Harm Regularization）** $2\cdot\mathbb{1}[\arg\max \bar{p}=y][l - \bar{l}]_+$：**只要残差融合让原本基准预测正确的点失分，立刻施加两倍惩罚**。
- **核心网络结构**：
  - **训练条件**：AdamW 仅微调轻量化路由头 `15 epochs`，`bs = 32,768`（逐点统计）。
  - **外部预训练与额外模态**：需预先训好并冻结 4 个独立分割专家模型（点分支 SPT、图投票、晚融合等）。
  - **张量数据流**：$E=4$ 个冻结专家各自产出完整后验概率 → 计算可得专家均值 $\bar{p}$ → 线性缩放残差 $p^* = \bar{p} + 0.75 (q - \bar{p})$ → 算标准融合交叉熵 + 双倍害罚保护项。
- **主要实验结果**：
  - `t5b5` 跨区输电走廊评价集：**`84.906 ± 0.099`**（超越单强纯点 `PTv3 74.739`、`SPT +9.737`、概率均值 `84.643`；导电线与绝缘子细结构提升明显）。
  - **极震撼的负面实证消融（Section V-B & Table II）**：
    1. 用纯学习 MoE 直接取代均值路由，结果**狂降 `-1.032 mIoU`**！
    2. 在同样门控下加入害罚（Harm Penalty），mIoU 立刻从 `84.513 -> 84.872`（`+0.359`）；
    3. **直接砍掉可学习点级门控（Removing the gate），仅用标量残差均值反而再升 `+0.034 mIoU` 至 `84.906` 且 3 种子方差由 `0.135` 缩至 `0.099`**！（作者坦承“门控无收益故最终结构删除之”！）
    4. **停电（专家缺失）压力测试（Tab. II）**：屏蔽 `ImageVote` 后仍维持均值以上 `+0.556`，但若缺 LateFusion 掉 `-0.244`，若只留 2 个 LiDAR 专家则比均值反跌 `-1.193`（缺乏真无图保护机制）。
- **论文局限性**：`Section V-C/D` 承认：(1) 标量 $\alpha$ 需校准区标定且跨地理泛化非全局最优（事后 $\alpha=0.25$ 更优达 `85.247`）；(2) 依然以**离线完整运行 4 个独立大专家模型**为前提，推理算力 4 倍膨胀且缺乏类敏感残差控制导致土岩类下跌 `-4.628`；(3) 缺专家后即退化。
- **与 DITR 及本项目 `Plan C (C0+C1+MoFe)` 的关键撞车审计**：这是本项目全篇最需要**正面迎战的竞品审计目标**——`CableMoE` 甚至在引言中明确提及 `DITR` 与 `PTv3`，其核心公式“基础 logits/均值 + $\alpha$ 残差 + 防破坏害罚”与我方 `Plan C`（`C0` 基线点特征 + `C1` 残差头 + `L_MoFe` 非对称伤害惩罚）高度近似！同时其消融直接**解释了我方 `EXP-L-RECOVERY` 中 `gate (+0.01)` 在 2 轮几乎无提升的深层机理原因——无约束逐点门控极易自伤！**
- **可借鉴之处**：（我方必须建立的创新差异 Delta 与证伪实验）
  1. `CableMoE` 是**四重 Checkpoint 离线后验路由器**，盲区与图像丢失时仍须跑多份完整骨干，且依赖图像/晚融合联合均值；我方 `Plan C` 是**单网络内生 LiDAR-Centric 解耦架构**——以零视觉调用的强 3D 主干直接担任唯一底座 `C0`，视觉仅作局部稀疏可见点的残差修偏；
  2. 针对 `CableMoE` “删除 gate 反赢”的警告，**不得在没有充分对比验证前盲目弃用门控，也不能迷信点级门控**：必须在 10 轮及充足训练下设计 **`无门残差 (CableMoE-style scalar)` vs `置信校准/空间门控` vs `L_MoFe 害罚系数消融`** 的严格公平配对证伪实验！

---

### P234 FuseAdapt
- **论文名称**：*FuseAdapt: Parameter-Efficient Multimodal Fusion for Semantic Segmentation with Missing Modalities*（`FuseAdapt`）
- **发表时间**：2026-10-15（最近更新 2026-11-03）
- **期刊或会议名称**：NeurIPS 2026
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2610.21779
- **是否开源**：仅有项目主页（`https://devinxzhang.github.io/FuseAdapt-Page/`，正文与元数据未列出源码仓）。
- **提出的具体问题**：多模态缺模态融合要么为每种缺失组合单独重训网络，要么将模态混入同一全参微调适配器，产生严重参数开销与缺模态分布剧烈坍塌。
- **解决该问题的方法**：提出**参数高效冻结适配 + 路由共享/私有分解 + 训练期缺失潜特征预测（FuseAdapt + PMM）**：冻结同一 VFM（如 `DINOv2-B`）用于对齐后各模态 2D 视图；Attention 内部 `Q/V` 插入**模态私有 LoRA**保持特异纹理，FFN 层设计**可路由共享-私有低秩残差**完成跨模态交互；训练期间叠加仅训练使用的 EMA 教师引导**条件缺模态潜特征预测模块（PMM）**补齐缺席模态表征。
- **核心网络结构**：
  - **可训参数量与耗时**：基于冻结 `DINOv2-B`，仅增 **`3.29M`** 可训参数；在单卡 **`NVIDIA H100`（$1024\times 1024$, FP32 bs=1）测得耗时 `21 ms`**（20 轮预热后 100 轮均值）。
  - **外部预训练与额外模态**：复用冻结 `DINOv2-B` / `EVA-CLIP-B` / `NeCo-B`；评测数据集为多传感对齐 2D 密集图像格式 `MCubeS`（RGB-AOLP-DOLP-NIR）与 `MUSES`（RGB-LiDAR投影图-Radar投影图，均已密化至 2D 图像平面）。
  - **张量数据流**：可用模态图像投影 → `Q/V` 模态私有 LoRA 编码 → FFN 路由专家残差交换跨模态特征 → 若遇缺失，仅由 PMM 按完整输入 EMA 教师监督恢复缺失通道潜表示。
- **主要实验结果**：
  - `MCubeS` 全模态 `57.62 mIoU`（均值 **`56.30`**，全面击败 StitchFusion `53.29` / MAGIC `52.43`）。
  - `MUSES` 多天气多传感器均值 **`61.30`**（全模态 `70.62`），仅耗 `3.29M` 可训参数；缺模态均值达 **`52.89`**，遥遥领先普通随机 `Dropout 43.67`（暴胜 `+9.22` pp！）。
- **论文局限性**：`Section 5` 坦承完整输入 EMA 教师并非逐样本完美先知（甚至在一小部分图像上全输入反而劣于最优子集）；更根本的结构局限是 **FuseAdapt 假定所有模态均已投影为同尺寸密集二维平面图像（`H×W`），原生不支持不规则 3D 稀疏点云空间拓扑与单靠 3D 主干无图 100% 稳定运行（`V=0` 仍受限）**。
- **与 DITR 及本项目的差异**：针对二维密集对齐平面设计，不能处理不规则 3D 稀疏拓扑与 `V=0` 纯点稳态基底。
- **可借鉴之处**：(1) 直接解释了本项目 `EXP-L1 uniform_camera_dropout` 为什么在全图工况付出 `-0.55 pp` 代价且在多模态共存时容易拉低上限（纯 `Dropout` 损失有效跨模态互补机制，正如 FuseAdapt 用 PMM 比纯粹 Dropout 高 `9.22 pp`）；(2) 其“注意力 `Q/V` 做私有适应、交互交给共享残差路由 + 仅训练期 PMM 教师潜变量补全”可以平移改造为**3D 点域视锥内的可用-缺失潜向量补偿与 `Q/V` 私有适配**（`C36`）。

---

### P235 MWAM (Modality-Wise Adaptive Modulation)
- **论文名称**：*Plug, Play, and Fortify: A Low-Cost Module for Robust Multimodal Image Understanding Models*（`MWAM`）
- **发表时间**：2026-02-26
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2602.22644
- **是否开源**：**是**，https://github.com/a6103121/MWAM 。
- **提出的具体问题**：多模态联合训练极其普遍地遭遇 **“模态懒惰 / 训练失衡”**：强模态（如清晰主模态或强预训视觉）梯度迅速收敛并抑制弱模态，使得网络表面在联合均值好看但单模态独立能力废掉，一旦强模态缺失即全盘崩溃（论文用频域响应度量 `FRM` 证明多模态模型里单模态退化显著）。
- **解决该问题的方法**：提出即插即用的**基于频域响应懒惰度（FRM）的模态自适应梯度调制模块（MWAM）**：用高低频分量响应追踪每个模态的充分学习程度指标 $T$，据此动态计算自适应模态调制权重 $K_{m_i}$，加权各个独立单模态辅助损失与总融合损失 $\mathcal{L}_{\text{total}} = \sum_i K_{m_i}\mathcal{L}(y, y_{m_i}) + \mathcal{L}(y, y_o)$，强迫抑制快模态偷懒并保护高频细节。
- **核心网络结构**：
  - **额外代价**：极低附加计算，纯损失/梯度统计自适应层（无额外重型推理解码参数）。
  - **外部预训练与额外模态**：应用于 2D RGB+Depth+Thermal+Event（Deliver / 缺失鲁棒分段基准，Tab. 2/3）。
  - **张量数据流**：统计单模态输出特征频域动态指数平滑指标 $\hat{F}_{m_i}^j$ → 算相对不充分度比值 $T$ 与单模态调权系数 $K_{m_i}$ → 反向调制单分支预测辅助监督梯度。
- **主要实验结果**：
  - 接入既有缺模态分割网络（RFNet, mmFormer, GSS）后均显著提高全模态及缺模态综合平均分（Tab. 2 平均由 `85.41 -> 86.41 / 87.56`，全模态由 `90.14 -> 91.35` 并压缩 `FRM` 退化至 `4.44`）。
- **论文局限性**：`Appendix A.14` 坦承对模型训练初始状态依然存在敏感性，尚需探究更好冷启动；且尚未在点云-多相机 3D 分割场景下实证其频率统计指标定义方式。
- **与 DITR 及本项目的差异**：这正中研究主线 **Q（模态训练失衡与双专家互抑）** 的核心痛点！在 `DITR` 中图像 `DINOv2-L` 已自带极强预训练语义，点云编码器从微弱起点学起时极其容易发生 **“图像模态垄断主导 + 点分支懒惰退化（因此无图时掉到 37.27%）”**。
- **可借鉴之处**：**[极低实现成本 `Plan B (B15 / C37)` 直接增益项]**：在 `Plan B / B15` 双专家或点-视觉双向交互分支训练中，无需改动推理结构，直接在单点分支 `y_3D` 与图像分支 `y_2D` 上施加基于特征演化度/频域动态调节的非均等损失权 $K_{3D}$，防止强视觉梯度碾压点主干。

---

### P236 MoE3D
- **论文名称**：*MoE3D: Mixture of Experts meets Multi-Modal 3D Understanding*（`MoE3D`）
- **发表时间**：2025-11-27
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2511.22103
- **是否开源**：否（正文与元数据暂未提供公开仓库链接）。
- **提出的具体问题**：多模态 3D 大理解模型把体素特征、超点分割提案、视觉线索全部塞进单一稠密 FFN 或粗略早期拼接中，推理冗余且不同尺度提示间易出现特征互相排斥。
- **解决该问题的方法**：提出基于多源表示的 **稀疏路由 Mixture-of-Experts（`Top-K = 1`，$e = 4$ 专家）**：把大语言-3D多模态模型内部分交错位置（`[1,3,6]` 层）的 FFN 替换为由路由器调度的稀疏多专家层，并分别以体素、超点、原型和语义编码配置各路注意/专家分工。
- **核心网络结构**：
  - **主干体量与算力**：属 **`6.81B`** 参数量的多模态 3D 大模型（LMM，与 `3D-LLaVA 6.79B` 同量级），启用 `Top-K=1, e=4` 交错层后实测计算量维持恒定 **`144.08 GFLOPs`（对比纯 FFN 基线 `144.95 GFLOPs`）**。
  - **外部预训练与额外模态**：依托 LLM 底座与 `ScanNet / ScanNet200` 3D 指代及问答数据微调。
  - **张量数据流**：点云体素 $\mathcal{F}_v\in\mathbb{R}^{M\times C}$ 与超点特征 $\mathcal{F}_{sp}\in\mathbb{R}^{L\times C}$ 等多表征 → 交错 `[1,3,6]` 层经 softmax 路由器激活 Top-1 专家 FFN → 输出 3D 问答与指代分割结果。
- **主要实验结果**：
  - `ScanRefer val 44.4 mIoU`、`Multi3DRefer val 48.8`、`ScanQA val 92.7 C`、`SQA3D test 56.0 EM / 58.9 EM-R`，胜过 `3D-LLaVA` 等稠密模型；交错布置 `[1,3,6]`（44.4/48.8）显著高于仅浅层 `[1,2,3]`（42.3/47.1）或深层 `[4,5,6]`（39.5/45.3）。
- **论文局限性**：`6.81B` 巨型参数仅面向 **室内 3D 视觉语言大模型（LMM QA/指代）**，**绝无可能直接取代轻量室外 3D 实时分割网络（`PTv3/LitePT-S/MixPT`）**；且点级密集分割仍依赖外挂掩码/提案提取器。
- **与 DITR 及本项目的差异**：与实时车载点云分割主线算力不在同一数量级，但其关键规律——**“交错布置专家路由 `[1,3,6]` 胜过单纯塞在全浅层或全深层，且 `Top-1` 路由几乎零额外 FLOPs”**——极具设计价值。
- **可借鉴之处**：为设计多尺度跨模态融合与轻量动态专家位置排布提供架构先验：**若仅在解码器/编码器关键交错节点设稀疏专家路由，比每一级硬插全联交叉注意力既省算力又少冗余干扰**。

---

### P237 TriLICT
- **论文名称**：*TriLICT: Native LiDAR Image and Camera Fusion for Robust Semantic Segmentation*（`TriLICT`）
- **发表时间**：2026-11-28
- **期刊或会议名称**：arXiv（12 pages）
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2611.38897
- **是否开源**：**是**，https://github.com/Jimmy-Zhang13798/TriLICT （同时承诺发布带白天/黑夜同步数据的自采数据集）。
- **提出的具体问题**：全黑夜或强反光低照度条件下相机近乎致盲，而传统激光仅用三维 xyz 和反射强度丢失了现代数字雷达自带的**原生多通道物理属性（距离 Range、近红外背景环境光 Near-IR、光子信号强度 Signal、校准反射率 Reflectivity）**，未与相机同屏耦合。
- **解决该问题的方法**：采集并与相机同视角配准 Ouster 原生四通道激光图像（组成多组三通道组合 $\mathcal{C}_1/\mathcal{C}_3/\mathcal{C}_4$ 适配现有 ViT 输入接口），构建双流 `ViT-Base / ViT-Large` 联合分割网络融合相机 RGB 与原生数字激光图像通道。
- **核心网络结构**：
  - **主干与算力**：双流 `ViT-Base/16` (`p=16, D=768, L=12`, 提取层 $\{2,5,8,11\}$) 或 `ViT-Large/16` (`D=1024, L=24`, $\{5,11,17,23\}$) + 多尺度转置卷积解码头 $\mathcal{T}_s$；在 **`2× RTX 3090 (24GB)`** 完成全量训练与评估。
  - **外部预训练与额外模态**：需能吐出原生 Near-IR / Signal / Range / Reflectivity 四物理通道的高精度注册雷达图像 + 同步相机（自建白天 `2,071 train / 443 test`、夜间 `3,150 train / 700 test`）。
  - **张量数据流**：配准至相机屏上的多通道雷达图像 + RGB 图 → 并行 双路 ViT 在 4 钩子层提取多尺度表征 → 多尺度卷积融合输出图像平面精细语义分割。
- **主要实验结果**：（极大强化我方科学论据的关键对比！）
  - **晴朗白天（Daytime Tab. III）**：`ViT-Base/16` 纯 RGB 为 **`80.6 ± 0.4`**，加雷达原生多通道融合后反而为 **`80.4（-0.2）`**；`ViT-Large/16` 纯 RGB **`81.6 ± 0.3`** vs 融合 **`81.5（-0.1）`**！
  - **极暗夜间（Nighttime Tab. III）**：`ViT-Base/16` 纯 RGB 跌至 **`52.6 ± 0.9`**，双流融合暴增至 **`74.0（+21.4 mIoU）`**！`ViT-Large/16` 从 `50.9 ± 2.5` 跃至 **`74.1（+23.2 mIoU）`**！
- **论文局限性**：输出空间在 2D 相机视野以内（无法涵盖相机后方及盲区 360° 全 3D 点云），依赖特定品牌数字激光雷达原生近红外信号图，且白天清晰时融汇存在轻微负迁移（`-0.1 / -0.2 mIoU`）。
- **与 DITR 及本项目的差异**：虽然其主任务落点是图像平面（与我方三维点云主任务相反），但它在夜间和白天对比上给出了最干净、最残酷的一组实证：**当主模态本身条件完美（如清晰白天之于相机，或密集高线强 3D 之于激光）时，无差别的硬双模态平均/融合容易带来 `-0.1 ~ -0.5 pp` 干扰（恰好呼应了我方 `EXP-L1 camera_dropout -0.55` 与 `Naive Fusion` 负效应！）——只有当主模态进入局部盲、稀疏、夜暗或弱置信退化时，辅助模态才爆发 `+21 pp` 级决定性价值！**
- **可借鉴之处**：为研究主线 **Q（互补条件价值触发融合）** 与 `Plan C` 非盲目全时全点注入提供极强同行实证支持；同时提示在有丰富反射/红外属性点上保留更多雷达物理特征通道可强化暗光下视觉不可信区域的兜底能力。

---

### P238 RAHF-Net
- **论文名称**：*RAHF-Net: Range-Aware Heterogeneous Fusion for LiDAR-Assisted RGB Semantic Segmentation*（`RAHF-Net`）
- **发表时间**：2026-10-18（最近更新 2026-11-24）
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2610.25400
- **是否开源**：否（正文与元数据未提供源码链接）。
- **提出的具体问题**：`Table 1` 明确划分激光与相机任务方向：与“图像辅助三维分割”相反，本项目聚焦“激光辅助图像分割”在近距离边界准确与远距离无激光点处容易冲突矛盾的难题。
- **解决该问题的方法**：先用**预训练柱面 3D 编码器**提取 LiDAR 结构特征并通过 `C2P` 转投回相机图像平面，再设计**距离感知异构融合（RAHF）**：用软权重开关按物理深度距离平滑调制权重——近处大量注入几何精细点特征修边缘，远距几乎彻底退回纯视觉语境以免稀疏无点区误导图像识别。
- **核心网络结构**：
  - **任务方向**：**LiDAR-assisted 2D RGB 图像分割**（输出在 2D 图像标签空间，非我方 3D 全景任务）。
  - **外部预训练与额外模态**：RGB + LiDAR（KITTI 2D 分割评测）。
  - **张量数据流**：图像主分支特征 $\mathbf{F}_{\mathrm{rgb}}\in\mathbb{R}^{\frac{H}{s}\times\frac{W}{s}\times C}$ + 柱面编码后投影 3D 特征 $\to$ 距离感知软门开关 `RAHF(Near→Geo, Far→RGB)` 输出 2D 分割预测。
- **主要实验结果**：
  - 融合柱面 3D 表征后达 **`65.76 mIoU`**，显著高于笛卡尔体素融合对照的 `63.42 mIoU`（路边牌 `T. Sign 48.40 -> 52.22`，行人 `56.85 -> 59.96`）。
- **论文局限性**：目标任务输出仅限 2D 图像平面内（无法输出图像视场外点云），未考虑多视角盲区及三维点主干完整退化兜底；仅按径向距离一维调制忽视了动态遮挡误差。
- **与 DITR 及本项目的差异**：虽然与我方主客体方向正好倒置（`RAHF-Net`: RGB 为主, LiDAR 辅；我方: 3D 点云为主, RGB 辅），但它提出了一个**完全对称的反问题定理**：在 3D 点云辅助下，当远距离点极为稀疏、激光反射几乎没有轮廓信息（即 `Invaria` 指出的 `<5%` 极低点密度区）时，**3D 点云主干极缺语义纹理支撑，反而是图像融合最应当高置信发力的“远距几何空虚带”；而在近距离强密点云清晰处，应严格防止含标定误差或反光干扰的图像乱改强几何边界！**
- **可借鉴之处**：**[极其干净的对称物理机制迁移 `C38`]**：把 `RAHF` 的“按径向物理距离 + 局部点密度置信软开关”反向移植到 **`Plan C` 的跨模态残差门控中**——令残差强度 $\gamma(d_i, \rho_i)$ 随点距、局部点云稀疏度与视觉像素可靠性自适应调整！

---

### P239 Contextual Range-View Projection (CAP / CWAP)
- **论文名称**：*Contextual Range-View Projection for 3D LiDAR Point Clouds*（`CAP / CWAP`）
- **发表时间**：2026-01-26（最近更新 2026-02-11）
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2601.18301
- **是否开源**：**是**，https://github.com/s110m/Contextual_Range-View_Projection 。
- **提出的具体问题**：无论是将 3D 点投向距离图还是投向 2D 相机图，普遍存在“多对一投影冲突（Many-to-One Conflict）”——即多个三维点撞到同一个像素格里时，传统一律暴力仅保留最小深度（最近点），完全无视像素周围动态小目标或语义上下文被前景杂点吞没的问题。
- **解决该问题的方法**：提出上下文与实例中心加权距离图投影选择策略（`CAP` & `CWAP`）：联合实例中心先验、局部上下文标签及空间分布挑选最有信息量或按语境分层的代表点填入像素，改善下游距离分割保真度。
- **核心网络结构**：
  - **定位**：通用 LiDAR 多对一投影预处理/特征选择机制（在 `SemanticKITTI` 距离分割标准网络上评测验证）。
  - **外部预训练与额外模态**：纯 LiDAR 距离图投影对照（无外部大规模相机/预训练）。
- **主要实验结果**：
  - 在 `SemanticKITTI` 距离投影表示对照基准中，相较传统“盲目取最近深度选点（Standard Depth-based）”，`CAP` 与 `CWAP` 显著减少动态物体/细长柱体边界撕裂与丢点混淆（Table 1）。
- **论文局限性**：`CAP/CWAP` 原文在训练或最优选择阶段借用了实例/类上下文先验且主要评估 2D Range 映射，直接在无真值测试帧上推断跨视线遮挡冲突仍需估计前景实例显著性。
- **与 DITR 及本项目的差异**：本项目 **`EXP-L-RECOVERY`** 观察到 `center_select (+0.29 pp)` 远好于粗双线性，且目前项目中关于“遮挡 Z-buffer 与图像投影冲突（多点落入同一视觉特征网格或前后景串色）”尚缺精细对比实验；`CAP/CWAP` 揭示了“盲目最浅深度覆盖并不总是语义最优”这一隐患。
- **可借鉴之处**：为改善 **`Plan A/C` 中的深度遮挡与多点投同像素语义分配策略**提供参考——在做图像特征回读或反投影（以及避免前景飞点遮挡吞没后面目标像素）时，可检验**“最近点 Z-buffer 严卡阈值过滤” vs “近邻软一致权重读图”**的实际净差值。

---

## 类别 E：全模态自动驾驶表征、异构视场/天气、异常检测与开放词汇 3D（`P240–P248`）

### P240 EmbedAnythingAV
- **论文名称**：*EmbedAnythingAV: Towards Omnimodal Embeddings for Autonomous Driving*（`EmbedAnythingAV`）
- **发表时间**：2026-11-25
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2611.35159
- **是否开源**：仅有项目主页与配套数据声明（`https://jacobson15p.github.io/embedanythingav/`，引用 NVIDIA `PhysicalAI-AV` / `cascade`）。
- **提出的具体问题**：自动驾驶日志包含环视视频、LiDAR、Radar 与自车运动状态四异构模态，传统单模态或仅视觉-文本模型无法跨越不同传感器组合做统一场景理解与检索。
- **解决该问题的方法**：训练轻量模态适配 MLP 映射至共享统一表征空间，以极简**归一化后期线性融合（Weighted Late Linear Fusion）** $e_{\mathrm{fuse}}=\mathrm{norm}(\sum_{m\in\mathcal{M}}\alpha_m \mathrm{norm}(e^{(m)}))$ 把各可得模态任意子集无缝合并（支持从单 LiDAR 到全传感输入）。
- **核心网络结构**：
  - **数据体量**：基于海量 NVIDIA PhysicalAI-AV（`1,700` 小时自动驾驶多传感数据）+ `CASCADE` 与 `nuReasoning` 检索评价集构建。
  - **额外模态**：视频 + LiDAR + Radar + 自车状态（Ego）。
  - **张量数据流**：任意可得模态 $x^{(m)}$ → 各自冻结/轻量适配器 $E_\theta \rightarrow e^{(m)}$ → 按现有可用模态集合 $\mathcal{M}$ 归一化线性加权平均检索输出。
- **主要实验结果**：
  - `nuReasoning` 检索基准：`EmbedAnythingAV-S (Video)` 达 `0.666 MRR / 0.908 R@10`，远超重型 `Qwen3-VL-8B (0.227 MRR)`；`CASCADE` 上单 LiDAR 分支亦稳定工作并在全模态加权融合下进一步互补增强。
- **论文局限性**：`Section 5` 与 `Fusion Ablation` 直言核心瓶颈：(1) 本文任务是 **全帧场景检索（Scene-level Retrieval）** 而非稠密逐点 3D 语义分割；(2) 极简归一化线性求和虽然天然任意视角可用，**无法捕获深层次精细跨模态交互**。
- **与 DITR 及本项目的差异**：再次印证了 **“归一化后期/残差融合原生对传感器个数 $V=0..N$ 具有极佳无痛弹性”**，但也提醒我们在稠密逐点分割任务中绝不可退化到全场景级粗暴向量求和。
- **可借鉴之处**：巩固 `Plan C` **按任意可得传感器/相机子集 $\mathcal{V}_{\text{avail}}$ 执行置信归一化残差融合（无需改动网络结构即可通吃 $V=0, 1, 3, 6$）** 的顶层设计直觉。

---

### P241 LIDO
- **论文名称**：*Learning to Identify Out-of-Distribution Objects for 3D LiDAR Anomaly Segmentation*（`LIDO`）
- **发表时间**：2026-04-26
- **期刊或会议名称**：IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026)
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2604.23604
- **是否开源**：**是**，https://simom0.github.io/lido-page/ （作者公开代码与数据集于项目页）。
- **提出的具体问题**：常规闭合集 LiDAR 分割模型遇到训练集未见的分布外（OOD）路障或异物会强行以高置信错误归入道路或汽车类，产生极其危险的自动驾驶错判。
- **解决该问题的方法**：提出完全在特征空间操作的异常分割架构 `LIDO`：在 `MinkowskiNet` 骨干后分设双线性层头，联合**已知内点类别原型约束 + 异常特征对比学习 + 动态距离度量未知物体异常打分机制**，精准定位 OOD 异常目标同时不损内点主分割精度。
- **核心网络结构**：
  - **主干与耗时显存**：基于 **`MinkowskiNet`** 骨干 + 两层轻量线性头；在 **`NVIDIA A40`** 实测全帧推理仅 **`38 ms`、显存占用仅 `0.6 GB`**。
  - **外部预训练与额外模态**：纯 3D LiDAR 异常与语义分割测试集（`STU`, `SemanticKITTI`, `nuScenes`, `SemanticPOSS`）。
  - **张量数据流**：3D 点特征 → MinkowskiNet 编码 → 内点原型分类头 + OOD 特征度量对比头 → 点级异常置信度评分与闭合分类输出。
- **主要实验结果**：
  - `STU` LiDAR 异常分割基准实测 **`95.05 / 93.67 AUROC`**，在保持主闭合集精度的同时把推理耗时压缩到 **`38 ms / 0.6 GB`** 实时级。
- **论文局限性**：`Section 6` 承认尽管 AUROC 领先，但**平均精度（`AP`）指标仍被极端极稀少未知物体的巨大前景-背景不平衡严重压低**，且纯点特征对长相同却类别异质的静态小障碍物仍具区分上限。
- **与 DITR 及本项目的差异**：针对 **开放未知 OOD 目标辨识**；与本项目在跨模态融合中面临的 **“图像里见到闭合集外新异物或反光干扰/视觉特征极度不确定”** 在可信度拒配数学逻辑上同源。
- **可借鉴之处**：**[可直接改造用于主线 Q 与主线 A/C 的特征空间置信/OOD 拒配评分机制 `C39`]**：借用 `LIDO` 轻量双线性头原型距离指标测算**图像投影特征及 3D 点特征各自“是否脱离正常语义流形（OOD Score）”**，在遭遇雨雪污渍、异质标定偏移或镜头反光涂鸦等异常图像块时自动拒配残差输出！

---

### P242 LOSC
- **论文名称**：*LOSC: LiDAR Open-voc Segmentation Consolidator*（`LOSC`）
- **发表时间**：2025-07-10（最近更新 2026-03-13）
- **期刊或会议名称**：3DV 2026（Oral）
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2507.07605
- **是否开源**：**是**，https://github.com/valeoai/LOSC 。
- **提出的具体问题**：直接把黑盒 2D 开放词汇视觉语言模型（VLM，如 OpenSeg 等）投影到 3D 点云做伪标签极具噪声，单帧透视误差、小改动图片就翻标签以及缺乏 3D 连贯性导致点标签污染。
- **解决该问题的方法**：提出三阶段零标注**2D VLM 标签一致性巩固过滤框架（LOSC）**：(1) 对 2D 图像施加增广一致性约束（$L_{\text{aug}}$），只要微调图像就跳变的标签一律舍弃 `ignore`；(2) 利用连续扫描时序积累跨视角一致投票（$L_{\text{tim}}$）合并为强化掩码 $L_{\text{aug}\otimes\text{tim}}$；(3) 结合强 3D 预训练底座 **`ScaLR`** 仅微调 10 个 epoch 蒸馏得高泛化纯 3D 开放分割模型。
- **核心网络结构**：
  - **骨干与周期**：3D 端依托 `ScaLR` 预训练底座微调 **`10 epochs`**，图像端允许把任意成熟 2D 开放 VLM 当黑盒调用，**推理只需纯 3D 点云**。
  - **外部预训练与额外模态**：`ScaLR` 预训练权重 + 黑盒 2D VLM（仅离线构造伪标签期用图像序列与词表，测试纯 3D）。
  - **张量数据流**：图像集合增广前后进黑盒 VLM → $\forall A\in\mathcal{A}$ 标签完全一致则留，否则置 `ignore` → 联合时序跨帧投票阈值过滤得稳健点级监督 → 训练/微调 3D 主干。
- **主要实验结果**：
  - 零样本开放词汇 3D 分割（无需任何 3D 人工注释）：`nuScenes val` 经增广+时序巩固从 `45.7`（加 ScaLR 后 **`48.0`** mIoU）大幅超越基线（注：加 ScaLR 相比随机初始化分别提升 `nuScenes +3.1` 与 `SemanticKITTI +16.1` 至 **`34.2 mIoU`**）。
- **论文局限性**：严格一致性交集策略虽然净化了精度，但会把大量边界模糊但真实有用的难样本直接剔除成 `ignore`，导致监督信号稀疏；且绝对精度仍受制于无监督黑盒 2D VLM 的上限。
- **与 DITR 及本项目的差异**：针对“无人工 3D 标注”场景；但其**增广/跨视角不一致标签一票否决 `ignore` 过滤器**完美适用于任何有噪声视觉投射蒸馏场景！
- **可借鉴之处**：**[零新增主干参数的视觉投射噪声净化术 `C40`]**：在本项目 `STAGE2-DIST-01`（用多相机教师或图像 VFM 蒸馏纯点学生）乃至训练期构造图像可靠权重掩码时，可对输入图像施加极低成本尺度/颜色微扰或视锥相邻点一致性检验：**凡是在轻微图像微扰或相邻相机视角间自身语义打架跳变的点，直接拒配过滤，只拿高一致性点去蒸馏或残差注入！**

---

### P243 GeoGuide
- **论文名称**：*GeoGuide: Hierarchical Geometric Guidance for Open-Vocabulary 3D Semantic Segmentation*（`GeoGuide`）
- **发表时间**：2026-03-27
- **期刊或会议名称**：CVPR 2026
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2603.26260
- **是否开源**：否（正文与元数据暂未公布独立仓库地址）。
- **提出的具体问题**：传统 2D→3D 知识蒸馏仅拉齐点特征与投影图像像素特征，未利用 3D 点云自带的结构几何关系对“哪些视觉特征值得信、哪些视角的 2D 特征由于透视歪曲已经偏离几何实体”进行加权筛选。
- **解决该问题的方法**：提出**层级几何引导加权池化框架（GeoGuide）**：同时测量 3D 全局几何与局部几何表征差异（$\mathbf{S}_{3d}^G - \mathbf{F}_{3d}^G$）以及 2D 跨视角表征差异，输入轻量 MLP 计算跨视角可靠性权重 $\mathcal{W}\in\mathbb{R}^{N\times 1}$，再执行几何感知加权池化 $\overline{\mathbf{S}}_{2d} = \mathrm{WP}(\mathcal{W}, \mathbf{F}_{2d}, \{Q_i\})$ 指导三维点特征学习。
- **核心网络结构**：
  - **硬件要求**：全流程在单张 **`NVIDIA A6000 GPU`** PyTorch 实现可跑通（低卡门槛）。
  - **外部预训练与额外模态**：多视角 RGB + 点云配对 + 文本词表查询（`ScanNetv2, nuScenes, Matterport3D`）。
  - **张量数据流**：点特征反投影差异与几何先验特征拼接进 $\mathrm{MLP}$ → 输出逐点-视角置信加权矩阵 $\mathcal{W}$ → 经层层加权池化汇集稳健 2D 语义引导三维解码。
- **主要实验结果**：
  - `Open-voc 3D`（OS / LS / SAS* 等设置下 Tab. 1）：`ScanNetv2` 未见新类/整体 **`53.4 / 59.8 / 64.8`**（基类/可见 **`74.8 / 72.5 / 77.3`**）、`nuScenes` **`47.5 / 40.4 / 50.3`**（`SAS* 74.2`）、`Matterport3D` **`47.7 / 47.8 / 51.9`**，并在长尾 $K=40/80/160$ 类别切分（Tab. 2）明显抗长尾崩塌。
- **论文局限性**：以开放词汇 2D→3D 蒸馏评测为主，其跨视角几何-语义联合 MLP 加权机制在 **强闭合全监督全量多相机即时融合（尤其 $V=0/1$ 单视角无重叠视角对比）** 下的效用边界尚未验证。
- **与 DITR 及本项目的差异**：`GeoGuide` 验证了把“**三维结构特征差异与视觉局部特征差异联合算置信度**”不仅能剔除歪曲视角污染，且单卡 `A6000` 即可轻量化运行！
- **可借鉴之处**：为 **`Plan A / B / C` 的跨模态交互置信门控**贡献具体公式原型（`C41`）：计算残差/融合权重时不应只看单模态视觉特征自身概率（`Visual-only Gate`），**务必把 `3D 局部几何结构表征 - 2D 视觉局部表征` 联合不一致性误差向量喂进置信门**！

---

### P244 Cyclops
- **论文名称**：*Cyclops: LiDAR as a Camera That Dreams in Color*（`Cyclops`）
- **发表时间**：2026-08-17（最近更新 2026-10-16）
- **期刊或会议名称**：10th Conference on Robot Learning (CoRL 2026)
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2608.16264
- **是否开源**：**是**，https://github.com/IMRL/Cyclops 。
- **提出的具体问题**：当夜黑或相机完全缺失（`V=0`）时，全模态融合模型通常彻底失能；是否能用极稀疏雷达距离+反射强度“做梦重构出彩色 RGB”来喂给现成相机下游任务（分割、车道线、VLA）？
- **解决该问题的方法**：利用仅 `4` 步（`NFE M=4`）潜扩散模型（LDM）直接将激光点云的距离与强度信息生成高分辨伪彩色图像，形成纯雷达假视觉补路。
- **核心网络结构**：
  - **模块**：多尺度雷达距离+强度编解码器 + `4` 步潜扩散生成模型（测试推理需额外串联扩散去噪步骤与下游相机分割网）。
  - **外部预训练与额外模态**：训练时依赖同步彩色真图像与激光雷达配对；测试时仅输 LiDAR。
  - **张量数据流**：LiDAR Range+Intensity 图像 → 4 步扩散去噪渲染伪彩色图 $\hat{I}_{\text{RGB}}$ → 喂入常规视觉模型下游应用。
- **主要实验结果**：（极具决定性的正反双面科学实证！）
  - **极暗无光照场景（Near Dark）**：相比致盲真实相机，扩散幻觉图把下游感知效果从 **`31.2 -> 64.5` mIoU/Score** 大幅挽回（几乎翻倍）！
  - **明亮正常白天（Bright Camera）**：若用假想生成彩色图替代清晰真实相机，精度则从 **`76.8` 狂跌至 `65.8（-11.0 pp 幻觉失真代价）`**！
- **论文局限性**：`Section 5` 坦率指出了**根本性的信息论不可逆瓶颈**：从单通道强度反推三通道彩色本质上是“一对多（One-to-Many）病态映射”，因此**不同语义材料但共享相似红外反射率的目标必然产生严重的幻觉错误着色（Hallucination）**；且加入多步扩散极大拖累端到端实时性，难以跑在 30Hz。
- **与 DITR 及本项目的差异**：这不仅对本项目直接启发极大，更从反面彻底枪毙了“试图凭空从纯点云幻想生成伪视觉特征去顶替缺失相机”的盲从幻想——**一旦真实图像清晰，虚假幻觉生成甚至要付出 `-11 pp` 的反杀代价！**
- **可借鉴之处**：为研究主线 **M（模态缺失架构选择）** 定立不可动摇的设计铁律：应对 `V=0` 缺相机的**第一优先级架构正路绝非“靠重型扩散/生成器硬造假图特征去喂有图融汇流（如盲用假 `P194/Cyclops` 生成）”**，而必须是 **`Plan C` 原生独立无损纯 3D 基干 `C0` + 训练期蒸馏内化语义（`VINO / HilDA / STAGE2-DIST`）**；生成的伪特征绝不可取代真实清晰视觉特征！

---

### P245 RangeSAM
- **论文名称**：*RangeSAM: On the Potential of Visual Foundation Models for Range-View represented LiDAR segmentation*（`RangeSAM`）
- **发表时间**：2025-09-19（最近更新 2026-02-23）
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2509.15886
- **是否开源**：否（正文与元数据未公开代码地址）。
- **提出的具体问题**：像 `SAM2 (Hiera-tiny)` 这类强大视觉基础模型能否直接通过把激光点云投影成 2D 距离图迁移到纯 LiDAR 分割？无卷积 ViT 在处理极其稀疏孔洞化的距离图时究竟行不行？
- **解决该问题的方法**：系统拆解并改造 **`SAM2 (Hiera-tiny, 63.3M)`** 编码器与解码器使其适配激光距离图：在无卷积层前注入多尺度感受野块（RFB）填补距离图空洞特征并对比不同预训练权迁移效果。
- **核心网络结构**：
  - **参数量**：主干 **`63.3M`**（`Hiera-tiny` 改造版）。
  - **外部预训练与额外模态**：检验 SAM2 原生自然图/Cityscapes 预训练 vs 雷达距图直接微调迁移；单帧 LiDAR（Range-view）。
  - **张量数据流**：点云球面距离/强度图 → RFB 局部感受野补充稀疏空洞 → 改造版 SAM2 `Hiera-tiny` 编码-解码输出。
- **主要实验结果**：
  - `SemanticKITTI` 最高仅达到 **`60.9` val / `61.5` test**（大幅落后当代纯 3D 骨干 `MixPT-S 70.0 / PhasorPT 70.6 / PTv3 70.8` 近 **`10` 个百分点**！）。
  - **关键负结果**：直接用 `Cityscapes` 城市道路分割预训练去初始化距离图分支反而退化：**`59.7 < 61.5`**！
- **论文局限性**：`Section 5 Future Work` 直言两大失败机理：(1) **算力复杂度高**；(2) **无卷积的 VFM 主干（`Hiera`）对点云稀疏极不适应**，全靠叠加局部卷积 `RFB` 勉强救场，仍然打不过原生 3D 空间骨干。
- **与 DITR 及本项目的差异**：这正是一记极其有价值的科学对照哨声：它从另一个角度实证了 **“强视觉 VFM（SAM2 `63.3M`）绝对不能用于直接承担三维几何编码主力，哪怕把 3D 转成图去套 VFM 都会比原生 3D 骨干狂输 10 分，且道路 2D 域预训练还可能负迁移！”**
- **可借鉴之处**：更坚定本项目 **“以原生强 3D 点骨干（PTv3/LitePT/MixPT）为唯一主任务底座，冻结 2D VFM 只做相机图像平面语义辅助”** 的技术主线，坚决不把计算预算耗费在“用 VFM 硬做距离图骨干”。

---

### P246 JOPP-3D
- **论文名称**：*JOPP-3D: Joint Open Vocabulary Semantic Segmentation on Point Clouds and Panoramas*（`JOPP-3D`）
- **发表时间**：2026-03-06（最近更新 2026-10-20）
- **期刊或会议名称**：WACV 2027
- **论文状态**：`[顶会已录用]`
- **论文链接**：https://arxiv.org/abs/2603.06168
- **是否开源**：否（正文与元数据未提供源码链接）。
- **提出的具体问题**：多相机环视或全向全景图（Panoramas）在上下极点与边沿存在剧烈球面透视畸变，同时点云与全景融合长期缺乏统一的无标注开放词汇联调管道。
- **解决该问题的方法**：提出**切平面透视分解（Tangential Perspective Decomposition）**＋ 免特定任务重训协同映射框架：先把高畸变环向全景图按切空间拆解为一组低畸变常规透视局部图送入 2D 开放 VLM 提取纯净局部掩码与语义，再联合三维几何投影与一致性合并同步输出全景和点云联合开放词汇分割。
- **核心网络结构**：
  - **训练协议**：免特定任务重训框架（Training-free pipeline 基于现成 2D VLM + SAM3D 等组件串联）。
  - **外部预训练与额外模态**：RGB-D 全景图 + 3D 点云（室内/城市全景对齐数据集）。
  - **张量数据流**：高畸变等距矩形全景图 → 切平面常规无畸变视角组 → 2D 开放 VLM 解码 → 反投回 3D 点云并合并多切图预测。
- **主要实验结果**：
  - 实现无需重训的 3D 点云 + 全景图联合开放词汇分割，大幅改善原生全景球面畸变直接丢进 VLM 引起的边缘漏检，并验证超出固定标注词表的细粒度物体检索能力。
- **论文局限性**：切分多视角子图显著成倍放大前向计算步数，推理慢；且针对多相机拼接全景图和 RGB-D 几何深度设计，针对稀疏远距室外雷达点（缺近距稠密深度及仅单个窄相机）效率低。
- **与 DITR 及本项目的差异**：针对“广角/全景相机透视畸变毁坏常规针孔预训练 VFM（DINOv2/VLM）表征”问题给出了一种干净的前处理视角重构解耦视角。
- **可借鉴之处**：为研究专题 **HET（异构广角/鱼眼/多视场切分兼容）** 提供新视角：在面对鱼眼、广角或多拼接环视相机图时，直接喂冻结 ViT 会触发边界畸变误解，切分或局部正交重采样透视域是低成本提高单图 VFM 可信度的方法。

---

### P247 Mosaic3D
- **论文名称**：*Mosaic3D: Foundation Dataset and Model for Open-Vocabulary 3D Segmentation*（`Mosaic3D`）
- **发表时间**：2025-02-04（最近更新 2025-04-14）
- **期刊或会议名称**：arXiv（NVIDIA Research，项目主页 `https://nvlabs.github.io/Mosaic3D/`）
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2502.02548
- **是否开源**：仅有项目主页（`https://nvlabs.github.io/Mosaic3D/`；数据管道组装依赖 Pointcept、Grounded-SAM、`ram_plus_swin_large_14m` 等开源基建）。
- **提出的具体问题**：3D 开放词汇理解长期被“缺乏千万级高精度 3D 掩码-文本配对预训练数据”以及推理期必须跑多视角繁重 CLIP 计算所锁死。
- **解决该问题的方法**：利用 `RAM++ + Grounded-SAM + VLM` 自动数据生成管线构建迄今最大规模 **`Mosaic3D-5.6M`**（超 30K 场景、560 万 3D 掩码-富文本描述对，含 29.9K 名词词表），训练单阶段三维开放词汇基础模型 **`Mosaic3D`**，**推理仅用纯 3D 编码器+轻量掩码解码器直接输出点/实例语言对齐表征，完全摆脱推理期 2D VLM 与多视图输入**。
- **核心网络结构**：
  - **训练条件**：`8× NVIDIA A100` 训练 **`128 epochs`**（SGD `lr=0.05`，OneCycleLR）。
  - **外部预训练与额外模态**：依赖海量合成生成的 5.6M 多场景室内 3D 掩码-文本配对；**推理端纯 3D 点云（无需相机）**。
  - **张量数据流**：3D 场景点云 → Mosaic3D 点主干提取点特征 $\mathbf{z}_i^{3D}$ + 轻量 Mask Decoder $\mathbf{Z}^{\text{mask}}$ → 直接与文本编码器 $\mathcal{E}_{\text{text}}$ 做对比点/掩码匹配（跳过耗时的推理期 2D CLIP 投射）。
- **主要实验结果**：
  - 全零样本多基准开放词汇分割（无需目标类微调）：`ScanNet20` **`68.1` / `84.4`**、`ScanNet++ (100)` **`18.0 / 29.0`**、`Matterport3D (160)` **`13.1 / 27.7`**、`ScanNet200 (200)` **`15.7 / 28.3`**；实例分割依托 Mask3D/Segment3D 表现亦显著优于既有纯 3D baseline。
- **论文局限性**：(1) 数据生成引擎严重围绕稠密室内 RGB-D 重建场景（ScanNet, ARKitScenes, Matterport 等），**尚未覆盖稀疏无密深度真值的室外动态车载 LiDAR（nuScenes / SemanticKITTI）**；(2) 数据构建依赖一连串重型 2D VLM 离线打标容易累积长尾幻觉。
- **与 DITR 及本项目的差异**：再次强调了工业与学界前沿共识：**把重型 2D 多视角语义信息在超大规模预训练/蒸馏端全部烧入高效纯 3D 基础架构中，推理端力争不强绑相机**；然而受限于室内/室外巨大领域沟壑，纯室内预训对稀疏车载 32 线雷达尚不足直接替代闭合在线视觉。
- **可借鉴之处**：为理解室内 vs 室外视觉-雷达语义蒸馏规模效应与未来拓展开放词表驾驶基础库提供了数据构建管线模版。

---

### P248 Polis
- **论文名称**：*Polis: 3D Self-Supervision at City Scale*（`Polis`）
- **发表时间**：2026-08-29
- **期刊或会议名称**：arXiv
- **论文状态**：`[arXiv 预印本]`
- **论文链接**：https://arxiv.org/abs/2608.29426
- **是否开源**：否（正文与元数据暂未公布独立开源代码链接；Appendix H 详述了 `spconv-cu124 2.3.8 / cumm-cu124 0.7.11` 超过 32 位字节保护触发 `spconv#706` 需 64 位编译重修的底层大点云算子瓶颈报告）。
- **提出的具体问题**：`Sonata / Concerto / Utonia` 等大 3D 基础模型多从室内桌面/房间扫描（或依托 DINOv2 教师）出发，直接拿来理解百米级大范围城市户外点云尺度严重水土不服。
- **解决该问题的方法**：收集 **22 个室外/城市点云数据集（12.8k 大规模城市场景扫描，按幂律因子 $\alpha=0.15$ 平衡采样）**，完全**无需任何 2D 图像教师（无 DINOv2）与 EMA/Predictors**，直接基于最新 **`LeJEPA`** 思路对 `LitePT-L` 联合优化 **各向同性高斯正则（`SIGReg`，即 256 次随机投影 Epps-Pulley 正态检验 $\mathcal{L}_{\mathrm{SIGReg}}$）+ 局部-全局匹配不变性（$\mathcal{L}_{\mathrm{inv}}$）+ 方差/协方差去冗余正则**，防坍缩同时逼出城市大尺度几何本质表征。
- **核心网络结构**：
  - **骨干与算力**：主干选用 **`LitePT-L`**；在大规模集群训练（**`128 GPUs`, `50 epochs`, 全局 `bs = 512`**, 而 3 种子小库消融同样固定 50 ep）。
  - **外部预训练与额外模态**：纯 3D 城市场景自监督（22 个外部室外/航拍/车载点云池，无 2D 图像）。
  - **张量数据流**：400k 点/262k 体素超大场景 → `LitePT-L` 分别编码全局与局部点云裁剪 → 高斯切片统计分布检验 $\mathcal{L}_{\mathrm{SIGReg}}$ + 局部/全局余弦不变对齐 $\mathcal{L}_{\mathrm{inv}}$ + 防坍塌方差协方差损失。
- **主要实验结果**：
  - `Table 3` 同预算探针（10 轮探针微调）：跨 14 个户外及建筑规模集总平均分 **`16.7`**（击败接入 DINOv2 + 百倍场景训练的 **`Utonia 16.4`**, `Sonata 13.9`, `Concerto 13.1`），其中城市留出域均值 **`17.3 vs Utonia 16.1`**，高容单次探测达 **`City held-out 23.8 vs 16.3 / 15.2`**；而反面对照是在微观精细建筑立面集上仅 `15.1`（弱于依赖图像 DINOv2 的 `Utonia 26.7` / `Concerto 24.6`）。
  - **极大科学消融亮灯（Tab. 2）**：无需复杂 `EMA Teacher + Predictor`，**仅靠 `Encoder-only + SIGReg` 即拿下三种子最高平均 `21.01 / 14.86`（甚至高过引入 predictor `19.53` 与复现 Sonata 式自蒸馏 `14.11` 与无校准 EMA 崩塌至 `4.47`！）**
- **论文局限性**：(1) 需要 **`128 GPUs` 超大规模预训练**才能达头版全域泛化；(2) `Section 5` 明确坦承：**`Polis` 擅长宏观航拍城市场景，但在地面近景精细路边街道与单栋建筑细粒度立面上（`Building mean 15.1`）明显逊于使用 2D `DINOv2` 引导的 `Concerto (24.6) / Utonia (26.7)`**！
- **与 DITR 及本项目的差异**：一针见血印证了两大互补机理：(1) **大尺度户外宏观纯 3D 几何可通过 `SIGReg` 实现极简、无需 EMA 防坍缩预训练（直接支撑 `LitePT` 系列成为强大且可扩展纯 3D 底座）**；(2) **近景精细立面与语义边界（`Building 15.1 vs 26.7`）依然实实在在依赖 2D `DINOv2` 级高分视觉纹理引导！**
- **可借鉴之处**：(1) `SIGReg`（`256` 方向随机投影高斯防坍塌）极轻量且不需要 EMA 教师，可大幅简并 `STAGE2-DIST-01` 或自蒸馏防特征坍塌损失（`C42`）；(2) `Appendix H` 总结的 `spconv 32-bit byte guard (spconv#706)` 工程教训对大点云批处理异常排查具有直接指导意义。

---

## 本卡库总览统计与去重核验结论

- **本批纳入**：`P201–P248` 共 **48** 篇。
- **与既有文献库（`P01–P200` + `sensor_heterogeneity_202611`）重复数**：**`0` 篇**（全部经 `arXiv ID` 与标准化题名双键程序比对确认）。
- **录用/发表状态分布核查**：严格仅以原文首页注释或出版元信息显式标明为准，**顶会已录用 `21` 篇**（`Volt [ECCV'26 Oral], PTX [CVPRW'26], HARP-NeXt [IROS'25], MFSeg [ICRA'25], DOS [AAAI-26], Invaria [NeurIPS'26], SourceOnlyWeather [ICRA'26], HilDA [ECCV'26], DevilDetails [ACCV'24], CodebookKD [NeurIPS'26], RePL [ECCV'26], Vernata [IROS'26], AnchorUp [WACV'27], UnsupSeg_Bias [ECCV'26], Dino U-Net [MICCAI'26], FuseAdapt [NeurIPS'26], LIDO [CVPR'26], LOSC [3DV'26 Oral], GeoGuide [CVPR'26], Cyclops [CoRL'26], JOPP-3D [WACV'27]`）、**期刊已录用 `1` 篇**（`NUC-Net [TCSVT'25, 无元数据DOI]`）、**其余 `26` 篇均如实标注为 `[arXiv 预印本]`**。
- **下一步衔接**：五条主线深化机理、Plan A/B/C/C-Fast 撞车审计及可执行最低公平对照表见主分析文档 [14_deep_research_five_themes_20261202.md](./14_deep_research_five_themes_20261202.md)。
