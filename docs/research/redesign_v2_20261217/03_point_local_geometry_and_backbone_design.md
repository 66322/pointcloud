# 方向二深度研究与方案重构：点云局部几何、编解码器与独立纯点骨干（`PT-GEOM`）

> **日期**：2026-12-17 · **分支**：`gemini` · **方案编号**：`PT-GEOM-01`（连续几何各向异性调制编码器与可拆解深层 PointROPE 区域摘要）、`PT-GEOM-02`（边界竞争父子反池化解码器 + 纯 GPU 多尺度边界对比损失）、`PT-GEOM-03`（独立紧凑纯点网络 `GeoLitePT-Net`，不依赖 DITR/PTv3）  
> **对应代码**：[`full_training/experiments/point/geom_modulated_backbone/`](../../../full_training/experiments/point/geom_modulated_backbone/)  
> **遵循标准**：[DEPTH_STANDARD.md](../../DEPTH_STANDARD.md) §3 八问、[AGENTS.md](../../../AGENTS.md) §3 方案 12 项。

---

## 1. 研究问题与历史证据解剖

### 1.1 为什么此前 9 组点云局部几何实验全部卡死在 ±0.3 pp？ `[E1 + E3]`

对历史 9 组点云实验（`b7_local_geom`、`b7_normals_curvature`、`b7_fourier_xyz`、`b7_frnet_1x3_ring`、`b7_point_voxel_range`、`ptv3_b33_absolute`、`ptv3_b33_relative`、`ptv3_b34_boundary`、`ptv3_redesign_lss/pointwise`）逐行取证发现三大结构性根因：

1. **末端创可贴（Tail-Stub）定位失误**：全部 9 组模块均外挂于 **`backbone.dec` 出口（`seg_head` 之前）**，新增参数仅 `+2,272 ~ +12,288`。当点云已历经 `5 cm` 初始体素化与 `5→10→20→40→80 cm` 四级最大池化后再挂微弱坐标 MLP，早已被抹平的局部几何拓扑根本无法挽回 `[E3 + E5]`。
2. **粗格混类与单场景虚假方差**：`P1 LSS` 在 **1.0 m 巨型立方体**内仅计算 5 个标量统计（无邻域特征交互、无二阶协方差/主方向/平面度），10 轮纯点看似 `+0.375 pp`（逐点）/ `+0.317 pp`（LSS），但 95% 场景区间跨零 `[−0.426, +0.975]`，去掉单个场景 `6498fce2f3`（植被→摩托车误报从 11,024 降至 10）后翻转为 **`−0.159 pp`**，且 `20–40 m`（`−0.19`）、`≥40 m`（`−0.36`）和语义边界（`−0.32`）全负 `[E1]`。
3. **算子瓶颈与单尺度边界监督**：`b34_boundary` 虽引入边界对比思想，但在训练前向默认把全帧点云拷回 CPU 串行构建 `scipy.spatial.cKDTree`（`neighbors.py:10`），导致训练墙钟暴增 **`+56%`**，且仅监督最终 64 维单尺度 `k=5` 特征，而非 CBL（CVPR 2022）强调的多尺度层次边界 `[E1 + E3 + E4]`。

### 1.2 文献依据与现有 `full_training` (`E` / `U`) 的精确缺口 `[E3 + E4]`

- **LitePT（CVPR 2026 Highlight, `26-P01`）**：揭示 PTv3（46.1 M）高达 **67%** 参数消耗在深层稀疏卷积位置编码（CPE）；采用“浅层稀疏卷积（局部几何）+ 深层纯注意力（全局语义）+ 零参数 3D **PointROPE**（Cartesian 三轴均分通道旋转编码，移除则 nuScenes 暴跌 **−2.6 pp**）+ 轻量解码器”后，仅 **12.7 M** 参数在 nuScenes 纯点达到 **82.2% TTA / 80.4% no-TTA**，显著超越 PTv3 自训（80.62% TTA / 78.17% 普通）。
- **PointCNN++（CVPR 2026, `26-P09`）**：证实离散体素卷积将体素内点视为等权离散格点会丢失连续几何信息，原生连续点卷积在同骨架下将 nuScenes 从 `74.4%` 拉升至 **`78.2% (+3.8 pp)`**。
- **Contrastive Boundary Learning (CBL, CVPR 2022)**：证明点云语义边界的混叠发生在**多个下采样尺度**，多尺度跨边界特征拉远 + 同类拉近能显著改善细长结构与边界召回。
- **现有 `full_training` 的 `E` 与 `U` 审视 `[E3]`**：
  - `E`（`local_global_encoder/model.py`）将 5/10 cm 注意力替换为标准 `SubMConv3d` 并在 40 cm 增加 4×4×4 区域摘要，是正确方向的迈进，但存在三处缺口：① 浅层离散 `SubMConv3d` **缺乏体素内连续亚网格几何偏移与局部二阶协方差各向异性（线性度/平面度/散度）动态调制**——无法直接区分细杆状 `bicycle`/`traffic_cone`、平面状 `driveable_surface`/`sidewalk` 与散乱 `vegetation`；② 40 cm 区域摘要未采用零参数 3D **PointROPE** 编码几何相对关系；③ 缺乏严格的 `shallow_only` / `deep_only` / `joint` 单变量开关（见一致复核）。
  - `U`（`parent_child_decoder/model.py`）首次使用真实父子索引做子点特征残差，但存在两处缺口：① 仅用子点减**无权父格均值**，当一个 20 cm 父格跨越 70% 背景路面 + 30% 前景交通锥时，均值被背景主导，缺乏**同父格多子点竞争边界注意力**显式识别少数派边界子点；② 未配备零 CPU 开销的纯 GPU 层次边界对比监督。

---

## 2. 三项核心重构方案设计

本轮在 [`full_training/experiments/point/geom_modulated_backbone/`](../../../full_training/experiments/point/geom_modulated_backbone/) 实现以下三个模块（既可无侵入挂载到真实 `_ptv3_base` 形成严格单变量对照，又可组装为**完全独立于 DITR/PTv3 的紧凑纯点新网络 `GeoLitePT-Net`**）：

### 2.1 方案 `PT-GEOM-01`：连续几何各向异性调制稀疏编码器 + 3D PointROPE 区域摘要

#### A. 网络位置与张量数据流
- **浅层（Stage 0: `5 cm, C=32` 与 Stage 1: `10 cm, C=64`）**：替换 PTv3 的序列化自注意力为 **`GeoModLocalBlock`**；
- **过渡层（Stage 2: `20 cm, C=128`）**：保留原序列化块（在独立骨干 `GeoLitePT-Net` 中采用 `GeoModLocalBlock` 对标 LitePT 前三阶段卷积）；
- **深层（Stage 3: `40 cm, C=256` 第 3/6 块）**：在窗口注意力后接入 **`PointROPERegionAttention`**（可独立开关 `mode in {"shallow_only", "deep_only", "joint"}`，解决原 `E` 组无法拆解浅层 vs 深层贡献的归因缺口）。

#### B. 数学表达与实际计算机制
1. **无 CPU 拷贝的纯 GPU 局部几何各向异性描述符（`compute_local_anisotropy`）**：
   在当前网格尺度 $g \in \{0.05, 0.10\}$ m，先按原帧 + `2×2×2`（或 `4×4×4` 粗邻域网格 $2g$）用纯 GPU `torch.unique` + `index_add_` 聚合局部质心 $\bar{\mathbf{p}}_m$ 与局部 **3×3 二阶坐标协方差矩阵**：
   $$\Sigma_m = \frac{1}{|G_m|} \sum_{i \in G_m} (\mathbf{p}_i - \bar{\mathbf{p}}_m)(\mathbf{p}_i - \bar{\mathbf{p}}_m)^\top + \varepsilon I_3 \in \mathbb{R}^{3\times 3}$$
   对所有有效邻域（点数 $\ge 3$）在 GPU 上做批量对称特征值分解 `torch.linalg.eigh` 得升序特征值 $0 < \lambda_1 \le \lambda_2 \le \lambda_3$ 与主法向 $\mathbf{n}_m = \mathbf{v}_1$（最小特征值对应特征向量，确保垂直朝向符号一致 $n_z \ge 0$），构造 **9 维连续几何不变描述符** $\mathbf{d}_i \in \mathbb{R}^{9}$：
   - **亚体素相对偏移**（3 维）：$\Delta \mathbf{p}_i / g = (\mathbf{p}_i - \bar{\mathbf{p}}_{m(i)}) / g$；
   - **三项几何形态不变量**（3 维，全旋转平移不变）：
     $$\text{Linearity} = \frac{\lambda_3 - \lambda_2}{\lambda_3},\quad \text{Planarity} = \frac{\lambda_2 - \lambda_1}{\lambda_3},\quad \text{Sphericity} = \frac{\lambda_1}{\lambda_3}$$
     （物理直觉：电线杆/自行车车架 → 高 Linearity；道路/人行道/墙面 → 高 Planarity；树冠植被 → 高 Sphericity！直接瞄准历史 `vegetation→motorcycle` 与 `bicycle` 误判根源）；
   - **法向垂直度与局部高度/量程特征**（3 维）：$|n_{m,z}|$、$\Delta z_i / g$、$\log(1 + \|\mathbf{p}_i\|_2)$。
2. **连续几何 FiLM 调制子流形卷积（`GeoModLocalBlock`）**：
   先对特征做 3×3×3 子流形稀疏卷积（训练期走 `spconv.SubMConv3d`，CPU/自检支持纯 torch 等价哈希 27 邻域卷积）得 $\mathbf{u}_i = \text{SubMConv3x3}(\text{LN}(\mathbf{x}_i))$；同时将 9 维连续几何描述符 $\mathbf{d}_i$ 经轻量 MLP（`9→32→2C`，输出层零初始化）预测逐点逐通道仿射调制 $(\boldsymbol{\gamma}_i, \boldsymbol{\beta}_i)$：
   $$\mathbf{y}_i = \mathbf{x}_i + \text{DropPath}\Big(W_{\text{mix}}\big(\text{GELU}(\text{BN}(\mathbf{u}_i) \odot (1 + \tanh(\boldsymbol{\gamma}_i)) + \boldsymbol{\beta}_i)\big)\Big)$$
   - **零初始化保障**：$\boldsymbol{\gamma}_i = \boldsymbol{\beta}_i = 0$ 时，模块严格退化为标准 `E` 组 `LocalConvolutionBlock`，从而可在与 `E` 组同容量对照中精准隔离“连续各向异性几何调制”的净贡献！
3. **零参数 3D PointROPE 区域摘要交叉注意力（`PointROPERegionAttention`）**：
   在 40 cm 阶段将同帧点按 `4×4×4` 网格聚合为区域摘要 $(\mathbf{s}_k, \mathbf{c}_k)$（平均特征 + 质心坐标 + 区域点数对数）；将每个点 Query $\mathbf{q}_i$ 与摘要 Key $\mathbf{k}_k$ 的通道沿 $x, y, z$ 三个子空间均分（遵循 LitePT `6:6:6` 消融结论），施加 **3D 旋转位置编码 `apply_point_rope_3d(q, coord)` / `apply_point_rope_3d(k, centroid)`**，并叠加量程自适应偏置（帮助 `≥40 m` 远距稀疏点稳定检索中近处上下文），输出投影零初始化。

### 2.2 方案 `PT-GEOM-02`：边界竞争父子反池化解码器 + 纯 GPU 多尺度边界对比损失

#### A. 解决什么问题？
普通 `U` 组用 `f_i - mean(f)` 恢复同父格细节，但在“大面积背景 + 少点数薄物体”混类父格中，子点彼此的几何差异与前景-背景边界未被显式建模。

#### B. 数学计算机制（`BoundaryCompetitiveUnpool`）
在 20→10 cm 与 10→5 cm 两次反池化（使用真实 `pooling_parent` 与 `pooling_inverse`，严格按 `orig_frame` 分离 Mix3D 跨帧混合）：
1. 对每个父格组 $g$ 内所有子点 $i \in g$，除原 `U` 组的相对均值差异外，额外计算**同父格竞争显著性（Boundary Saliency Weight）**：
   - 每个子点相对父格的**特征偏差模长** $\delta_{i}^{\text{feat}} = \|\mathbf{f}_i - \bar{\mathbf{f}}_g\|_2$ 与**垂直高度/量程突变** $\delta_{i}^{\text{geo}} = \big(|z_i - \bar{z}_g| + |r_i - \bar{r}_g|\big) / \text{grid}$；
   - 在父格 $g$ 内做**组内归一化 softmax 竞争权重**（纯 GPU `scatter` 实现，无循环、无 CPU 拷贝）：
     $$\alpha_i = \frac{\exp\big(\phi([\mathbf{f}_i - \bar{\mathbf{f}}_g,\; \Delta \mathbf{p}_i/\text{grid},\; \delta_i^{\text{geo}}])\big)}{\sum_{j \in g} \exp\big(\phi([\mathbf{f}_j - \bar{\mathbf{f}}_g,\; \Delta \mathbf{p}_j/\text{grid},\; \delta_j^{\text{geo}}])\big)}$$
   - 聚合**竞争聚焦特征** $\mathbf{m}_g^{\text{comp}} = \sum_{j \in g} \alpha_j \mathbf{f}_j$（聚焦于父格内最具边界/少数派特征的子点），形成**双参考对比差异**：
     $$\mathbf{e}_i = \big[\underbrace{\mathbf{f}_i - \bar{\mathbf{f}}_g}_{\text{相对背景均值}},\; \underbrace{\mathbf{f}_i - \mathbf{m}_g^{\text{comp}}}_{\text{相对显著少数派}},\; \Delta \mathbf{p}_i / \text{grid},\; \Delta r_i,\; \log(|g|)\big]$$
   - 经共享小网络 + 父语义条件逐通道门控输出细节残差（末层零初始化，单子点父格严格置零）。
2. **纯 GPU 层次父子边界对比损失（`gpu_multiscale_boundary_loss`，根治 `b34` CPU `+56%` 灾难）**：
   - **完全不需要 KNN / `scipy.cKDTree`！** 直接复用编码器池化生成的真实 `(frame, parent_cell)` 父子分组关系：凡同一父格 $g$ 内同时存在多种有效真值标签的子点，即为**真实多类混合边界父格**（在 10 cm 与 5 cm 两个尺度天然构成多尺度边界！）；
   - 对每个多类混合父格内的每类子点计算类原型特征 $\mathbf{c}_{g,k}$（归一化），直接最小化组内同类方差并拉大同父格内异类余弦距离（margin `m=0.5`）：
     $$\mathcal{L}_{\text{bc}}^{(s)} = \frac{1}{|B_s|} \sum_{i \in B_s} \Big[(1 - \cos(\hat{\mathbf{f}}_i, \hat{\mathbf{c}}_{g(i), y_i})) + \max_{k \ne y_i, k \in \mathcal{Y}_{g(i)}} \max\big(0,\; \cos(\hat{\mathbf{f}}_i, \hat{\mathbf{c}}_{g(i), k}) - 0.2\big)\Big]$$
   - 仅增加 `<0.5 ms` GPU 向量化 `index_add_` 开销（对比旧 `b34` 的 `+56%` 墙钟开销可忽略），且可在 20→10 cm 与 10→5 cm 双尺度监督。

### 2.3 方案 `PT-GEOM-03`：独立紧凑纯点骨干网络（`GeoLitePTNet`，脱离 DITR/PTv3）

为响应“不要求所有方案都基于 DITR / PTv3，可独立设计新纯点骨干”的要求，在 `standalone_geolitept.py` 完整实现端到端可运行的 **`GeoLitePTNet`**：
- **架构蓝图（5 阶段编码 + 双模式可切换解码，对标 LitePT-S / LitePT-S\*）**：
  - Input Embedding：`XYZI (4D) + 局部 9D 各向异性几何 → C0=36`；
  - Encoder Stage 0 (`5 cm`, 36ch, depth 2) / Stage 1 (`10 cm`, 72ch, depth 2) / Stage 2 (`20 cm`, 144ch, depth 2)：全部采用 **`GeoModLocalBlock`**（浅中层零注意力开销 + 连续各向异性调制）；
  - Encoder Stage 3 (`40 cm`, 256ch, depth 4) / Stage 4 (`80 cm`, 384ch, depth 2)：全部采用 **3D PointROPE 序列化局部窗口注意力 + 40 cm 区域摘要交叉注意力**（完全剔除深层笨重稀疏卷积 CPE，参数量压降至 **~10–13 M**，约为 PTv3 `46.1 M` 的 1/4！）；
  - Decoder 可选两种消融配置：
    - `decoder_mode="lite_competitive"`（对标 LitePT-S 轻量解码 + 在 20→10 / 10→5 cm 注入 `BoundaryCompetitiveUnpool`，无笨重解码块）；
    - `decoder_mode="symmetric"`（对标 LitePT-S\* 对称解码块，专门为后续“纯点无块解码最优 vs 多模态盲区传播需解码块”的架构悖论验证做好接口预留！）；
  - 可选开启 `use_boundary_loss=True`（纯 GPU 多尺度父子边界对比损失，权重 `0.1`）。

---

## 3. 实验矩阵、直接对照与机制诊断

| 实验组 | 直接基线 | 协议（遵循 `AGENTS.md` §3） | 机制诊断指标（`diagnostics.py`） | 支持 / 反证判据 |
|---|---|---|---|---|
| `PT-GEOM-01`（PTv3 底座 3 臂：`shallow_geomod` / `deep_rope` / `joint`） | `P0′`（同实现 PTv3 50ep）& 现有 `E`（离散 SubMConv + 非 RoPE 摘要） | 单卡 Batch 12，50 轮，seed `28024989`，单次原点 + 10-TTA 分列 | ① 几何调制门 $(\|\boldsymbol{\gamma}\|, \|\boldsymbol{\beta}\|)$ 按三类形态（Linear/Planar/Spherical）的分层响应；② `≥40 m` 稀疏点与 `bicycle`/`traffic_cone` IoU；③ 植被→摩托车误报数；④ 每帧推理 ms 与显存 | `shallow_geomod > E_shallow` 证实连续各向异性调制有效；`deep_rope > P0′` 证实 3D PointROPE 区域摘要有效；若 `joint` 在去高杠杆场景后 150 场景 CI 仍跨零则标方向未定 |
| `PT-GEOM-02`（PTv3 底座解码 2 臂：`bc_unpool` / `bc_unpool + gpu_bc_loss`） | `P0′` & 现有 `U`（`parent_child_decoder`） | 同上 50 轮 | ① **多类混合父格占比**（10 cm & 5 cm）与混合父格净纠错（错转对 − 对转错）；② 单类父格误改率；③ 竞争权重熵与边界子点高亮比；④ GPU 边界损失墙钟占比（应 `<2%`） | 仅当**多类混合父格**净纠错显著优于 `U` 且不以单类父格大量 FP 为代价时，方支持边界竞争假设 |
| `PT-GEOM-03`（独立网络 `GeoLitePTNet`：`lite_competitive` vs `symmetric`） | `PTv3 50ep (80.62)` & `LitePT-S` 50ep 复现 | 单卡 Batch 12，50 轮，seed `28024989`，纯点 XYZI | 全场单次原点 & 10-TTA mIoU、参数量（~11–13 M）、峰值显存、吞吐（pts/s）、薄结构与远距分层 | 在 `≤1/3` PTv3 参数量下追平或超越 `P0′` 且速度/显存显著占优，即成立独立紧凑纯点贡献 |
