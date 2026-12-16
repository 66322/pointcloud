# 研究问题清单与重构方案编号索引（Research Problem Registry）

> **创建日期**：2026-12-17 · **工作分支**：`gemini` · **依据**：[历史实验深度复盘](00_historical_experiments_deep_review.md)、[DEPTH_STANDARD.md](../../DEPTH_STANDARD.md) 与现有文献库 `docs/literature/`。  
> **规则**：研究问题与解决方案严格分离；每个方案分配唯一编号，后续逐批补齐深度论证文档、真实模型代码、训练/评测配置、机制诊断工具与本地验证报告。

---

## 一、四大方向核心研究问题清单

### 方向一：图像分支与频率引导（Image Branch & Frequency Guidance）

#### 问题 `Q-IMG-01`：冻结 VFM 粗 Patch 混叠与频率引导的最佳网络位置之争（编码前 vs Patch Embed vs 浅层/中深层 vs 编码后 vs 上采样 vs 融合）
- **发生条件**：DITR 采用 `378×672` 输入与冻结 DINOv2-L/14（`27×48` token 网格），单个 patch 覆盖 `14×14` 像素，在中远距离（20–50 m）足以同时覆盖整个交通锥、自行车骨架、行人躯干与背后建筑/路面。
- **历史实验与代码证据**：
  - `b1_input_518` 在第 0 步（零梯度更新前）即让 loss 从 `0.2257` 降至 `0.2050`，2ep 达 `82.85`（`bicycle +2.50`）`[E1+E3]`；
  - 历史全部频率实验（`b3_uniform`、`b3_geometry`、`region_point`、`rgb_feature_variants`）均位于**编码后 `27×48` 粗特征图**，且均为静态/空间共享 3×3 滤波 `[E3]`；
  - `b4` 实测梯度穿过全部 24 层 ViT-L 使 Batch 6×6 路显存从 `19.7 GiB` 飙升至 `46.9–66.2 GiB` `[E1]`。
- **可能形成机制 `[E5]`**：`14×14` 非重叠 Patch Embedding 的步幅卷积等价于 14× 下采样，按 Nyquist 采样定理，高于 `1/28 cycles/px` 的高频边界/细杆信息若未在 Patch Embedding 之前或经由独立高分旁路保留，则在粗 token 空间中已产生**不可逆混叠**；但另一方面，在冻结预训练 ViT 输入端直接修改像素高频会引发**预训练分布偏移**与高显存回传代价，且原始 RGB 高频混杂阴影/车道线/夜间噪声，不等同于深层语义高频。
- **已支持结论 vs 待验证假设**：已支持“空间分辨率不足与混类 patch 是小目标头号瓶颈”`[E1]`，“编码后深度门控高频有弱正信号（+0.26）”`[E2]`；**“编码前/Patch Embed/浅层频率引导是否优于编码后/上采样/融合处”为待验证核心假设 `[E6]`**。
- **规划方案编号**：
  - `IMG-FREQ-01`：**多位置频率引导受控对照体系**（位置 A 输入前置小波/频带调制 + 位置 B Patch-Embed 频域残差注入 + 位置 C 浅/中层 ViT 频域适配器 + 位置 D 编码后内容自适应 ALPF/AHPF + 位置 E 独立高分小波/Laplacian 细节流跨尺度上采样融合）——在独立 RGB 稀疏分割（单视角显存可控）与 DITR 多模态双轨验证；
  - `IMG-FREQ-02`：**几何边界阻断的内容自适应频域上采样（Pure-PyTorch Depth-Barrier ALPF/AHPF + 2×/稀疏点驱动高频恢复）**——彻底取代历史缺 MMCV 阻塞的 FreqFusion 代理与静态 `avg_pool2d`；
  - `IMG-FREQ-03`：**频带感知空间去模糊一致性模块（Spatial-Freq Token Residual）**——针对历史 `M1` `1×1` 卷积无空间去模糊感受野、≥40 m 退步的升级。

---

### 方向二：点云分支、局部几何与独立纯点骨干（Point Cloud Branch & Local Geometry）

#### 问题 `Q-PT-01`：5 cm 初始体素化与多级下采样中的局部几何退化及同父格多类混叠
- **发生条件**：nuScenes 单关键帧点云在 5 cm 网格采样后仍存在薄结构（`bicycle`/`traffic_cone`）与表面交界（`vegetation`–`motorcycle`、`sidewalk`–`driveable_surface`）的格内混类；PTv3 连续 4 次网格池化（5→10→20→40→80 cm）采用无差别最大池化，且浅层（5/10 cm）用序列化窗口注意力代替连续局部几何卷积，导致几何边界与局部曲率/法向信号在浅层被序列化窗口切碎或下采样抹平。
- **历史实验与代码证据**：
  - 历史 9 组点云实验（`b7_*`、`b33_*`、`b34`、`P1 LSS`）全部外挂于 `seg_head` 前（+2K~12K 参数），10ep `P1` 去单一高杠杆场景 `6498fce2f3` 后翻转为 `−0.159`、`20–40 m / ≥40 m / 边界` 全负 `[E1+E3]`；
  - 作者 PTv3 50ep 普通最佳仅 `78.31`（`bicycle 49.51`、`construction_vehicle 51.85`、`traffic_cone 67.76`），而 CVPR 2026 **LitePT-S**（12.7M，浅层 SpConv + 深层 PointROPE 注意力）报 `82.2 TTA / 80.4 no-TTA`、`PointCNN++`（连续点卷积）同骨架提升 `+3.8 pp` `[E4]`；
  - 现有 `full_training` 的 `E` 仅用标准离散 `SubMConv3d`（未建模体素内连续亚网格几何偏移与局部各向异性结构张量），`U` 仅做标量质心残差（未建模同父格内多子点前景-背景竞争与边界分割）。
- **可能形成机制 `[E5]`**：离散体素卷积把同一 5/10 cm 格内几何位置不同的点视作等权格点，丢失了亚体素偏移与局部各向异性（线性杆状 vs 平面地面 vs 散乱植被）区分能力；解码期同父格上采样把同一父特征广播给所有子点，若缺乏子点间的结构张量对比与竞争注意力，薄物体边缘子点易被大面积邻近背景（地面/植被）淹没。
- **规划方案编号**：
  - `PT-GEOM-01`：**连续几何调制子流形编码器（GeoMod-SpConv + 距离自适应长程区域摘要）**——在 5/10 cm 编码块中引入体素内连续亚网格几何与局部二阶协方差各向异性（线性度/平面度/散度）动态调制卷积通道，并在 40 cm 引入带距离感知先验的区域摘要注意力；同时提供“仅浅层 / 仅深层 / 联合”三臂可拆分消融；
  - `PT-GEOM-02`：**边界竞争父子反池化解码器（Boundary-Competitive Parent-Child Unpooling）**——在 20→10 与 10→5 cm 反池化中显式建模同父格内多子点的成对几何-特征对比（前景/背景竞争权重 + 法向/高度突变门控），与现有 `U` 组同容量对照；
  - `PT-GEOM-03`：**独立紧凑纯点网络（GeoLitePT-Net：纯点无需依赖 DITR）**——融合浅层连续几何稀疏编码、深层 3D PointROPE 序列化注意力、轻量边界竞争解码器与亚体素原点精细头，直接对标 PTv3 (`80.62`) 与 LitePT-S 架构范式。

---

### 方向三：跨模态对应与区域匹配（Cross-Modal Correspondence & Regional Matching）

#### 问题 `Q-ALIGN-01`：投影外参漂移、遮挡深度冲突与物理尺度失配下的不可靠点-像素赋值
- **发生条件**：nuScenes 在 `±3°` 外参偏航下 `L2 control` 暴跌 `−3.46 ~ −3.66 pp`（20–40 m 行人从 `69.82 → 46.59`，暴跌 `−23.23 pp`）；在 `0.20 m` 横移下像素位移均值 `28.28 px`（约 2 个 DINO patch）；多相机重叠区占 `6.52%`，现有 DITR 按固定相机顺序“最后有效视角覆盖”且对前景遮挡背景的错误投影不做深度竞争或拒配。
- **历史实验与代码证据**：
  - `EXP-L2` 组内证明“语义 Query + 局部候选偏移 + 深度一致性 + null-class 显式拒识”单调提升 `+1.66 pp`（clean）与 **`+2.02 pp`（±3° yaw）** `[E1]`，但全部跑在拆除 4 级融合的截肢底座上 `[E3]`；
  - `R04 cov_geometry` 因 `0.5°` 写死先验导致采样半径差 `<0.03` token 数值退化 `[E1+E3]`；
  - `local_attention` 因 4 维原始 XYZI Query + `tanh(0)=0` 死门失效 `[E3]`；
  - 当前 `full_training` 仅有独立几何配准任务 `learned_matching`，**尚未实现接入完整 4 级 DITR 的融合前对应赋值模块（§5.3 空白）** `[E3]`。
- **可能形成机制 `[E5]`**：固定单点 `.int()` 查表在存在外参误差（角误差导致像素位移 `Δu ≈ f·Δθ`，与距离无关；平移误差导致 `Δu ≈ f·Δt/Z`，近处剧增）或前景遮挡时，会把背景像素错误注入前景点（或反之）；必须在**任何视觉特征进入解码器之前**，利用纯点浅层局部几何语义作为 Query，在按物理尺度/外参不确定度构造的真实候选区域内，结合 3×3 深度缓冲竞争（区分前景遮挡与空洞未知）与可学习 null-class 拒配槽完成软对应与跨视角一致性加权。
- **规划方案编号**：
  - `ALIGN-CORR-01`：**完整 4 级 DITR 融合前物理尺度区域对应与显式拒识模块（Pre-Fusion Metric-Scale Regional Correspondence & Null-Rejection）**——填补 §5.3 实现空白：取点云编码器融合前 5 cm 几何点特征为 Query（严防循环依赖），保留全部 4 级 DITR 注入，按距离自适应物理+角度双源候选栅格（覆盖横向 ±3 块 / ±3° 与近距平移）+ 深度缓冲前景遮挡竞争 + 中心偏置 `+3` + 显式 null-class 拒识；
  - `ALIGN-CORR-02`：**跨视角质量加权与深度一致性多相机聚合模块（Reliability-Weighted Multi-View Aggregator）**——替代 DITR 固定顺序“最后有效视角覆盖”，在 `6.52%` 多视角重叠区依据视角入射角、距图像边缘距离、深度一致性与视觉语义一致性进行软加权聚合。

---

### 方向四：多模态融合、有效隔离、质量感知与缺失鲁棒性（Multimodal Fusion & Robustness）

#### 问题 `Q-FUSE-01`：“6-cam 满模态上限”与“0-cam/单前视无退化下界”的结构性两难（空间解码鸿沟 + 模态惰性 + 双侧质量退化）
- **发生条件**：
  - 硬加法 DITR（`control` / `Plan A`）6-cam 高（`82.48–83.1%`），但 0-cam 崩塌至 `30.2–37.5%`，即使均匀相机 dropout（`L1`）也仅拉至 `73.29%` 且反伤 6-cam `−0.55 pp`；
  - 独立纯点 + 末端逐点视觉修正（`Plan C` / `F2` / 现有 `F`）保住 0-cam 零退化（`F2` 10ep `74.12 ≥ 73.91`），但视觉特征注入后**缺乏任何 3D 空间上下文传播**，违背 `B9`/`B25` 证实的“粗层注入 + 多级 3D 空间精炼”规律；
  - `F0` 证实无效行过 BN 会严重污染有效行统计（+0.506 pp），且现有 `F` 未按 Mix3D 原帧分离父格视觉池化，也未显式感知图像模糊/暗光/外参错配与 LiDAR 远距稀疏的**双侧可靠性**。
- **规划方案编号**：
  - `FUSE-SPATIAL-01`：**受保护双路径 3D 空间残差融合解码器（`F-Spatial`: Protected Dual-Path 3D Spatial Residual Fusion）**——主干 100% 独立纯点路径保底（0-cam 零视觉计算、严格退化为纯点）；并行轻量 3D 空间视觉残差解码器在 40 cm（粗语义）与 5 cm（细差异，严格按 `orig_frame` 分组）只对有效行做 LayerNorm 投影，并在粗层注入后执行轻量 3D 稀疏空间残差块 + 条件序列化局部注意力，让视觉语义在 3D 几何邻域内真正完成去噪与上下文补全，再经受控掩码门控（支持“严格锥内”与“受控邻域传播”双臂对照）输出 `z_pt + m_eff · g · δ_spatial`，双头同用 `CE + Lovász`；
  - `FUSE-QUAL-02`：**双侧模态质量感知与非对称致盲鲁棒融合框架（Dual-Sided Uncertainty Gating + Asymmetric Modality Dropout, `DS-QGate`）**——直击 UP-Fuse（不防外参漂移、不防 LiDAR 稀疏退化）与 PanDA（辅助头必须配对非对称丢弃）的文献发现，融合图像外观质量线索（局部模糊/亮度/对比度/token 熵）、跨模态一致性线索（视觉-点云语义余弦/JS 散度）与点云几何可靠性线索（局部点密度/量程/点头熵），并引入“非对称模态丢弃 + 辅助单模态头”成对训练策略，实现 6-cam / 1-cam / 0-cam / blur / dark / yaw 全谱稳健。

---

## 二、分批推进与代码落地路线图（`gemini` 分支）

| 批次 | 范围 | 设计文档 | 实际代码目录（复用 `full_training` 真实基座） | 交付状态 |
|---|---|---|---|---|
| **Batch 1** | 历史 95 训 / 288 评 / 真实源码深度复盘与研究问题清单 | `docs/research/redesign_v2_20261217/{00,01}_*.md` | — | **本批完成并推送** |
| **Batch 2** | **方向一：图像分支与频率引导**（文献核实 + 编码前/Patch/浅层/编码后/上采样深度对比 + 代码 + 诊断） | `docs/research/redesign_v2_20261217/02_image_frequency_guidance_design.md` | `full_training/experiments/image/frequency_guidance_positions/` | 下一批 |
| **Batch 3** | **方向二：点云局部几何、编解码与独立纯点骨干** | `docs/research/redesign_v2_20261217/03_point_local_geometry_and_backbone_design.md` | `full_training/experiments/point/geom_modulated_backbone/` | 待推进 |
| **Batch 4** | **方向三：跨模态对应、物理尺度区域匹配与多视角聚合** | `docs/research/redesign_v2_20261217/04_cross_modal_correspondence_design.md` | `full_training/experiments/alignment/ditr_prefusion_correspondence/` | 待推进 |
| **Batch 5** | **方向四：受保护 3D 空间融合（`F-Spatial`）与双侧质量/缺失鲁棒性** | `docs/research/redesign_v2_20261217/05_multimodal_fusion_and_robustness_design.md` | `full_training/experiments/fusion/protected_spatial_fusion/` | 待推进 |
| **Batch 6** | 总方案-代码映射表、统一消融实验矩阵、全量本地验证报告、更新 `PROJECT_CONTEXT.md` 与 `STATUS.md` | `docs/research/redesign_v2_20261217/{06_experiment_and_code_index,07_local_verification_report}.md` | `tests/test_redesign_v2_*.py` | 待推进 |
