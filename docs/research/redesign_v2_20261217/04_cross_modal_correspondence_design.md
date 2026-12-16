# 方向三深度研究与方案重构：跨模态对应、物理尺度区域匹配与多视角聚合（`ALIGN-CORR`）

> **日期**：2026-12-17 · **分支**：`gemini` · **方案编号**：`ALIGN-CORR-01`（完整 4 级 DITR 融合前物理尺度区域对应与显式拒配，补全并升级 §5.3）、`ALIGN-CORR-02`（多相机重叠区深度-语义可靠性聚合器）  
> **对应代码**：[`full_training/experiments/alignment/ditr_prefusion_correspondence/`](../../../full_training/experiments/alignment/ditr_prefusion_correspondence/)  
> **遵循标准**：[DEPTH_STANDARD.md](../../DEPTH_STANDARD.md) §3 八问、[AGENTS.md](../../../AGENTS.md) §3 方案 12 项。

---

## 1. 研究问题与历史证据解剖

### 1.1 实测标定偏移、遮挡与重叠视角故障画像 `[E1 + E3]`

- **外参旋转剧烈伤害中远距离小目标**：在 `EXP-L2` 混合扰动基线（`L2 control`, 6 路）下，正常 `82.320` → 偏航 `±1°` 降 `−0.54~−0.62` → 偏航 `±3°` 骤降至 **`78.859 / 78.656`（−3.46 / −3.66 pp）**，其中 `20–40 m` 行人 IoU 从 **`69.82 → 46.59`（暴跌 −23.23 pp）** `[E1]`。
- **外参平移产生近距大像素漂移**：`0.20 m` 横移（`tx_020`）在 nuScenes 验证集产生平均 **`28.28 px`**（约 2 个 DINO 14×14 patch）的像素位移 `[E1]`。
- **多相机重叠区固定顺序覆盖缺陷**：nuScenes 验证集有效点中 **`6.52%`** 同时落入 ≥2 路相机视锥，DITR 上游 `assign_image_feat` 按固定相机列表顺序用“最后有效视角”无条件覆盖，既忽略视角边缘畸变，也不检测某一路的前景遮挡 `[E3]`。
- **历史方案的成败根因与核心代码空白 `[E1 + E3]`**：
  1. **`EXP-L2` 组内强正向证明被截肢底座掩盖**：在相同底座内部，`p_center (77.38) → p_offset (78.39, +1.01) → p_geom (78.71, +1.33) → p_reject (79.04, +1.66 clean / +2.02 yaw ±3°)` 呈现极其干净的单调递进；总分落后 `L2 control (82.32)` 纯粹源于 `ProposalFusion` 拆除了 DITR 全部 4 级融合 `[E1 + E3]`。
  2. **`local_attention` 失效原因**：用 4 维原始 XYZI 作 Query 查 1024 维 DINO（无语义）+ `tanh(α=0)` 双线性死门鞍点 `[E3]`。
  3. **`R04 cov_geometry` 数值退化**：固定 `σ_r=0.5°` 仅 `0.33` token，`hypot` 后搜索半径与 `cov_constant` 仅差 `<0.03` token（`<0.4 px`），几乎未变 `[E3]`。
  4. **§5.3 关键代码缺口**：现有 `full_training/experiments/alignment/learned_matching/` 仅覆盖独立 2D/3D 几何配准任务；**在完整 4 级 DITR 中“融合前纯点表示查询 → 物理尺度区域匹配与拒配 → 保留全部 4 级解码注入”的真实下游模块从未编写代码** `[E3]`（一致复核明确指出的缺口）。

---

## 2. 物理尺度投影误差模型与无循环依赖融合前架构

### 2.1 旋转误差与平移误差的双源像素位移规律 `[E5]`

对相机深度为 $Z$、缩放焦距为 $f_x, f_y$、patch 步长为 $p=14$ 的三维点，两类物理错位的像素偏移遵循完全不同的深度缩放律：
- **角标定误差（如偏航 $\Delta\theta_y \in [-3^\circ, +3^\circ]$）**：**与深度无关**，$\Delta u_{\text{rot}} \approx f_x \Delta\theta_y$。nuScenes `378×672` 下 $f_x \approx 530\text{ px}$，$\pm 3^\circ$ 对应约 $\pm 28\text{ px}$（**$\pm 2.0$ 个 patch**，考虑广角边缘拉伸需覆盖到 **$\pm 3$ 个 patch**）。
- **平移/运动时差误差（如 $\Delta t_x = 0.20\text{ m}$ 或 50 ms 时差下 10 m/s 车辆移动 0.5 m）**：**与深度成反比**，$\Delta u_{\text{trans}} \approx f_x \Delta t / Z$。近处 $Z=5\text{ m}$ 时达 $\pm 21\text{ px}$，远处 $Z=40\text{ m}$ 时仅 $\pm 2.6\text{ px}$。

因此，方案 `ALIGN-CORR-01` 构造**双源物理自适应 9 候选模板**（相对原始投影 $(u_0, v_0)$，单位为 patch）：
- 基准 9 锚点覆盖横向 `±3°` 与纵向 `±1` 块：
  $$\mathcal{A}_{\text{base}} = \big\{(0,0),\; (-1,0),\; (1,0),\; (-2,0),\; (2,0),\; (-3,0),\; (3,0),\; (0,-1),\; (0,1)\big\}$$
- 内圈近邻锚点叠加深度反比米制扩张项（仅对 `|Δu|=1, |Δv|=1` 生效，避免远距盲目拉大搜索窗导致背景误匹配）：
  $$s_{\text{metric}}(Z) = 1 + \text{clamp}\!\left(\frac{f_x \cdot d_0}{p \cdot \max(Z, 2.0)},\; 0,\; 1.0\right), \quad d_0 = 0.25\text{ m}$$
- 同时对越界候选采用**严格越界屏蔽（`mask = -inf`）**，严禁 `clamp` 到图像边缘重复计票。

### 2.2 严防循环依赖的融合前查询位置（保留完整 4 级 DITR）

DITR 原始前向在进入 `enc` 前即调用 `assign_image_feat`。若直接取 `dec` 点特征作 Query，则要么破坏 4 级融合（如历史 `L2`），要么构成“用已看过图像的点去查图像”的循环依赖。本设计严格利用 **`backbone.embedding + backbone.enc[0]`（5 cm 浅层纯点编码段）**：

```
原始点云 XYZI ──▶ backbone.embedding + enc[0] (5 cm, C=32, 纯点零视觉!) ──▶ q_5cm [N, 32]
                                                                                  │
6路图像 ──▶ frozen DINOv2-L ──▶ maps [B,6,1024,27,48] ────────────────────────────┼──▶ PreFusionRegionalMatcher
LiDAR深度 ──▶ scatter_reduce(amin) ──▶ 3×3深度缓冲 Z_min [B,6,1,27,48] ───────────┘        (9候选 + 深度竞争 + Null拒配)
                                                                                                   │
                                                                                                   ▼
                                                                             MultiViewReliabilityAggregator (多视角软聚合)
                                                                                                   │
                                                                                                   ▼
                                                  matched image_feat [N,1024] + updated valid_mask ─▶ enc[1..4] 掩码池化 ─▶ dec[0..3] 完整4级DITR融合！
```

### 2.3 数学计算过程（`ALIGN-CORR-01` + `ALIGN-CORR-02`）

1. **3×3 深度缓冲与前景遮挡/空支持分离**：
   在每帧每路 `27×48` 网格上，以同帧全部有效投影点计算每个 token 的最近深度 $Z_{\text{cell}}$、有效点数 $C_{\text{cell}}$，以及 3×3 邻域最近深度 $Z_{\text{min3x3}}$。对每个点 $i$（自身深度 $z_i$）在第 $k$ 个候选位置 $(u_{ik}, v_{ik})$ 读取 5 维几何支持特征 $\mathbf{g}_{ik}$：
   - 相对偏移 $(\Delta u_k / 3,\; \Delta v_k)$（2 维）；
   - 空支持标记 $e_{ik} = \mathbb{I}(C_{\text{cell}}(u_{ik}, v_{ik}) == 0)$（1 维，**明确标示未知而非前景遮挡**）；
   - 遮挡深度差（仅当 $e_{ik}=0$ 时非零）：
     $$\delta_{ik}^{\text{occ}} = (1 - e_{ik}) \cdot \text{clamp}\!\left(\frac{z_i - Z_{\text{min3x3}}(u_{ik}, v_{ik})}{0.30 + 0.01\, z_i},\; -2,\; 4\right)$$
     （当 $\delta_{ik}^{\text{occ}} > 1$ 时说明该像素已被更近的前景物体遮挡！）；
   - 对数支持数 $\log(1 + C_{\text{cell}})$（1 维）。
2. **内容 × 几何双打分 + 中心偏置 + 显式 Null-Class 拒配**：
   - 点查询 $\mathbf{q}_i = W_q(\text{LN}(\mathbf{f}_i^{\text{5cm}})) \in \mathbb{R}^{32}$，候选视觉键 $\mathbf{k}_{ik} = W_k(\text{LN}(\mathbf{v}_{ik})) \in \mathbb{R}^{32}$；
   - 内容相似度 $s_{ik}^{\text{content}} = \frac{\mathbf{q}_i^\top \mathbf{k}_{ik}}{\sqrt{32}}$；
   - 几何打分 $s_{ik}^{\text{geom}} = \text{MLP}_{\text{geom}}(\mathbf{g}_{ik}) - \beta_{\text{dist}} \sqrt{\Delta u_k^2 + \Delta v_k^2}$（末层零初始化）；
   - **中心偏置**：中心候选 $k=0$ 加常量偏置 `+3.0`（确保第 0 步约 82% 权重在中心、且所有 9 候选均有非零梯度，彻底杜绝 `local_attention` 死门！）；
   - **显式 Null-Class 拒配槽（第 10 槽）**：
     $$s_i^{\text{null}} = b_{\text{null}} + \text{MLP}_{\text{null}}\big([\mathbf{q}_i,\; \max_k s_{ik}^{\text{content}},\; \delta_{i0}^{\text{occ}},\; e_{i0}]\big), \quad b_{\text{null}}^{\text{init}} = -3.0$$
     对 9 个有效候选 + 1 个 Null 槽联合 softmax 得 $(w_{i,0}, \dots, w_{i,8}, w_{i,\text{null}})$：
     $$\tilde{\mathbf{v}}_i^{(v)} = \sum_{k=0}^{8} w_{i,k}\, \mathbf{v}_{ik}^{(v)}, \qquad r_i^{(v)} = 1 - w_{i,\text{null}}^{(v)} \in (0, 1)$$
     当某视角被严重遮挡或偏移超出窗口时，$w_{i,\text{null}}^{(v)} \to 1$，自动柔性地将不可靠视觉向量压向零并向融合层传递低置信度 $r_i^{(v)}$！
3. **跨视角可靠性软聚合（`ALIGN-CORR-02`）**：
   对同时落入多路相机（`6.52%` 重叠区）的点 $i$，对所有有效相机 $v \in \mathcal{V}_i$ 构造视角质量特征：
   - 拒配后置信度 $r_i^{(v)}$；
   - 图像边界安全余量 $m_i^{(v)} = \min(u_0/W, 1-u_0/W, v_0/H, 1-v_0/H) \in [0, 0.5]$（靠近广角镜头边缘畸变重、权重应降）；
   - 中心深度遮挡差 $\delta_{i0}^{\text{occ},(v)}$；
   - 跨视角视觉一致性（相对有效视角均值的余弦相似度）。
   经轻量 `view_scorer` 预测各有效视角权重 $\pi_i^{(v)} = \text{softmax}_{v \in \mathcal{V}_i}(\cdot)$，输出聚合特征 $\mathbf{v}_i^{\text{agg}} = \sum_{v \in \mathcal{V}_i} \pi_i^{(v)} \tilde{\mathbf{v}}_i^{(v)}$ 与聚合有效可靠性 $r_i^{\text{agg}} = \max_{v \in \mathcal{V}_i} r_i^{(v)}$。对于仅单视角可见点，$\pi_i^{(v)} \equiv 1$ 零额外改变；对无有效视角点严格置零。

---

## 3. 直接对照、消融矩阵与机制诊断

| 实验臂（均保留完整 4 级 DITR，50ep，seed `24549500`） | 唯一变化 | 机制诊断指标（`diagnostics.py`） | 支持 / 反证判据 |
|---|---|---|---|
| `D0`（直接基线） | 原始中心查表 + 最后有效视角覆盖 | — | 基线锚点 |
| `ALIGN-CORR-01a` (`regional_content_only`) | 仅 9 候选语义内容打分（无几何打分、无拒配、原视角覆盖） | 选中偏移均值（px）、中心保留率、候选权重熵 | 检验纯内容区域搜索在 clean 与 `±3°` / `tx_020` 下的增益 |
| `ALIGN-CORR-01b` (`regional_geom`) | + 3×3 深度缓冲竞争与米制自适应扩张 | 前景遮挡区 vs 非遮挡区的偏移幅值与深度差下降 | 验证几何深度竞争是否减少遮挡跨物体误采 |
| `ALIGN-CORR-01c` (`regional_geom_reject`) | + 显式 Null-Class 拒配槽 | **拒配率（clean vs ±3° vs 遮挡区）**、正常误拒率、错配放行率、20–40 m 行人 IoU | **支持**：`±3°` 拒配率显著高于 clean、`(Δ_±3° − Δ_clean) > 0` 且不以大量正常误拒换分数；**反证**：若靠无差别提高拒配率变相少用图像，须按固定保留率覆核 |
| `ALIGN-CORR-02` (`regional_geom_reject_multiview`) | + 跨视角可靠性软聚合 | 重叠区（6.52%）独立 mIoU、视角权重熵、边缘视角降权比 | 仅看 `6.52%` 多视角重叠子集净纠错，不把非重叠区波动归因给多视角模块 |
