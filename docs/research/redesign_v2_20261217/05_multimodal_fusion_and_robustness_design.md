# 方向四深度研究与方案重构：受保护 3D 空间残差融合与双侧质量鲁棒架构（`FUSE-SPATIAL` & `FUSE-QUAL`）

> **日期**：2026-12-17 · **分支**：`gemini` · **方案编号**：`FUSE-SPATIAL-01`（受保护双路径 3D 空间残差融合解码器 `F-Spatial`）、`FUSE-QUAL-02`（双侧模态质量感知门控 + 非对称致盲训练 `DS-QGate`）  
> **对应代码**：[`full_training/experiments/fusion/protected_spatial_fusion/`](../../../full_training/experiments/fusion/protected_spatial_fusion/)  
> **遵循标准**：[DEPTH_STANDARD.md](../../DEPTH_STANDARD.md) §3 八问、[RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md](../../audits/RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md) 优先重设计 #2。

---

## 1. 研究问题与历史证据解剖

### 1.1 “满模态上限”与“缺图无退化下界”的结构性两难 `[E1 + E3 + E4]`

汇总全部历史多模态融合实跑与 2025–2026 关键文献，可清晰提炼四条硬规律：

1. **硬加法融合的结构性缺图崩塌与模态惰性**：DITR 作者权重 0-cam 仅 `37.5%`，`EXP-L1 control` `82.58% → 37.27%`；`Plan A` 从头训 2 轮靠冻结 DINO 速成 `79.43%` 却彻底饿死纯点分支（0-cam `30.20%`，`bicycle/motorcycle/construction_vehicle/trailer` 四类均为 **`0.0%`**）；均匀相机丢弃 `L1` 虽把 0-cam 拉到 `73.29%`，仍落后 PTv3 50 轮（`78.17/80.62`）且反伤 6-cam `−0.55 pp` `[E1]`。
2. **粗层视觉注入 + 3D 空间解码传播是 6-cam 上限的关键引擎**：`B9`（参数差核实 `stage_idx=0` 为最粗 40 cm 层）证明 `only_dec0 = 81.59%`、`drop_dec0 = 80.37% (−1.86)`、`drop_dec1 = 82.54% (+0.31)`；`b25_route_fixed`（仅 5 cm 最细层注入，无后续 3D 传播）暴跌 **`−4.52 pp`**（`77.26% vs 81.78%`）`[E1 + E3]`。
3. **现有保护方案（`F2` / 现有 `F`）存在“空间解码鸿沟”与 Mix3D 分组隐患**：`REDESIGN-F2` 证明独立纯点底座 + 掩码残差确可实现 0-cam 零退化（10ep `74.12% ≥ 73.91%`，前视净纠错 `127,255` 点），但无论是 `F2` 还是现有 `full_training/experiments/fusion/point_independent_correction`（`F`），视觉分支都是**逐点 2 层 MLP（无任何视觉注入后的 3D 空间卷积/邻域传播）**；此外，一致复核指出当前 `F` 的父格视觉池化未按 Mix3D `orig_frame` 拆帧，而 `region_fusion` 的 `affinity_aux` 因强视觉辅助损失反传共享点骨干导致点头初始错点暴增 `+6.48M` `[E1 + E3]`。
4. **单侧相机质量门控的双重局限（UP-Fuse RSS 2026 & PanDA CVPR 2026） `[E4]`**：`UP-Fuse` 通过相机不确定性闭门门控在全缺相机与夜间显著保底，但作者 §V 坦承两大盲点：**① 不防外参漂移（外观清晰但投影错位）**；**② 不防 LiDAR 自身退化（远距稀疏/雨雪噪点）**。`PanDA` 则证明**仅加辅助单模态头而不配对非对称局部模态丢弃（AMD）会在 OOD 夜间反跌 `−3.3 PQ`**。

---

## 2. 两项核心重构方案的架构设计与数学表达

本轮在 [`full_training/experiments/fusion/protected_spatial_fusion/`](../../../full_training/experiments/fusion/protected_spatial_fusion/) 实现严格对照的 **4 臂统一架构**（既可挂载真实 `_ditr_base` PTv3+DINOv2-L，又支持冻结 T0 点底座快速做机制验证，符合一致复核优先重设计 #2 的递进策略）：

### 2.1 方案 `FUSE-SPATIAL-01`：受保护双路径 3D 空间残差融合解码器（`F-Spatial`）

#### 数据流与双路径隔离设计
```
                  ┌─▶ 纯点解码路径 (40→20→10→5 cm, 100%无图像污染) ──▶ seg_head ──▶ z_pt [N,16]
                  │     (0-cam 时直接跳过右支路，零视觉计算严格输出 z_pt!)
PTv3 编码特征 ─────┤
(40/20/10/5 cm)   │   ┌─ 40 cm 仅有效行 LN 投影 (按 (orig_frame, cell40) 掩码最大池化)
                  │   │   ──▶ 3D 稀疏空间残差块 (Geo-Aware 3×3×3 SubMConv + LN + GELU)
                  │   │   ──▶ 空间去噪后的 40 cm 视觉上下文 u_40 [N_40, 64]
                  └──▶┤
                      ├─ 5 cm 细层差异视觉 (本点向量 − (orig_frame, cell40) 有效均值，仅有效行 LN 投影)
                      │   ──▶ 与上采回 5 cm 的 u_40[to40] + 纯点 5 cm 特征融合
                      │   ──▶ 5 cm 轻量 3D 局部空间精炼块 (支持同容量逐点对照开关!)
                      └─▶ 零初始化修正头 δ_spatial [N,16] × 门控 g [N,1] × 有效掩码 m_eff
                                                              │
                                                              ▼
                                     z_fused = z_pt + m_eff · g · δ_spatial
```

**四个关键工程与数学保障**：
1. **彻底修复 Mix3D 跨帧视觉污染**：在 40 cm 父格掩码最大池化与 5 cm 父格视觉均值差分中，强制以复合键 `key = orig_frame * num_parent + cell40` 分组（复用 `scale_division` 经核验的原帧分组思想），严防 Mix3D 混合帧中 A 帧的相机视觉渗入 B 帧的同格点。
2. **有效行硬隔离 + 逐行 `LayerNorm`**：所有 `1024→64` 视觉投影严格仅在 `observed` 为真的有效行执行（`project_valid_rows`），内部使用 `LayerNorm` 彻底根除 `F0` 暴露的 `BatchNorm1d` 盲区统计污染；无有效行时保留 0 权 keepalive 项避免 DDP 报错。
3. **三臂严格单变量对照（精准裁决“空间传播鸿沟”与“盲区传播利弊”）**：
   - **`arm_pointwise_mlp`（同容量逐点对照）**：共用完全相同的 40 cm 语义 + 5 cm 差异视觉输入、相同原帧分组、相同通道宽度与末层零初始化，但将 40 cm 与 5 cm 空间聚合算子替换为**等容量逐点 `1×1` 线性块（只读自身中心点，零跨点邻域读取）**；
   - **`arm_spatial_strict_cone`（`F-Spatial-Strict`）**：开启 40 cm 与 5 cm 真实 3D 邻域空间残差聚合（让视觉证据在 3D 几何邻域内完成跨遮挡与跨噪声去噪），最终输出仍严格受 `m_eff = own_valid` 约束——**锥外点与 `z_pt` 逐位相等，0-cam 零额外计算严格退化为纯点**；
   - **`arm_spatial_controlled_prop`（`F-Spatial-Prop`）**：在 `F-Spatial-Strict` 基础上，允许 40 cm 空间融合特征以**独立的零初始化盲区传播门 `g_prop`** 温和修正“自身无直接投影、但所属 40 cm 同帧父格有可靠视觉观测且几何连续”的近邻盲点（`m_prop = parent40_observed & (~own_valid)`）。由此可在同一底座下直接量化“受限 40 cm 3D 传播”在盲区的净改对 vs 误传代价！
4. **双头完整监督与防点头退化**：
   - `loss = L_seg(z_fused, y) + λ_pt · L_seg(z_pt, y)`，两项**同时使用 `CE + Lovász`**（修复历史 `F2` 融合头仅用 `0.5 * masked_ce` 无 Lovász 的缺陷）；
   - 同时支持**阶段一冻结点底座（固定 T0 权重，彻底排除联合训练对点骨干的干扰，响应一致复核建议）**与**阶段二联合微调（配对同实现纯点参照检查点头是否被削弱）**。

### 2.2 方案 `FUSE-QUAL-02`：双侧模态质量感知门控与非对称致盲（`DS-QGate`）

在 `arm_dual_quality_amd` 中，将简单条件门升级为显式**双侧可靠性与跨模态一致性门控**（无任何真值标签或退化类别泄漏！）：

1. **三类可观测无泄漏可靠性线索** $\mathbf{q}_i = [\mathbf{q}_i^{\text{cam}},\; \mathbf{q}_i^{\text{xmodal}},\; \mathbf{q}_i^{\text{lidar}}] \in \mathbb{R}^{9}$：
   - **相机外观质量线索 $\mathbf{q}_i^{\text{cam}}$（3 维，由输入图像实时统计）**：
     - 局部锐度代理（归一化 RGB 3×3 Laplacian 能量对数，自动响应运动/高斯模糊！）；
     - 局部亮度与局部对比度标准差（自动响应夜间低照度与过曝！）；
   - **跨模态语义一致性线索 $\mathbf{q}_i^{\text{xmodal}}$（3 维，直击外参漂移盲点！）**：
     - 由独立轻量辅助视觉分类头 `aux_vis_head`（仅在有效视觉行上用 `0.15 * CE` 独立监督，**梯度严格不传回点骨干**，防止重演 `affinity_aux` 事故！）输出视觉概率 $\mathbf{p}_i^{\text{vis}}$；
     - 与停止梯度的纯点头概率 $\mathbf{p}_i^{\text{pt}}$ 计算：**① 对称 JS 散度** $\text{JS}(\mathbf{p}_i^{\text{pt}} \| \mathbf{p}_i^{\text{vis}})$、**② 视觉头归一化熵** $H(\mathbf{p}_i^{\text{vis}})$、**③ 有效视角数比例** $v_i / 6$；
     - 物理含义：当外参偏航 `±3°` 导致图像清清楚楚但投到了错误背景（如行人点投到道路像素），$\mathbf{q}^{\text{cam}}$ 仍高但 $\text{JS}(\mathbf{p}_i^{\text{pt}} \| \mathbf{p}_i^{\text{vis}})$ 飙升，门控据此识别跨模态冲突！
   - **LiDAR 几何可靠性线索 $\mathbf{q}_i^{\text{lidar}}$（3 维，直击 UP-Fuse 另一盲点！）**：
     - 归一化距离 $\log(1 + \|\mathbf{p}_i\|_2) / 4$（远距稀疏点云更需视觉援助）；
     - 同 40 cm 父格支持点密度 $\log(1 + |G_{40}(i)|) / 5$；
     - 停止梯度的纯点头归一化熵 $H(\mathbf{p}_i^{\text{pt}})$（点云不确定度高时放大视觉门）。
2. **双侧质量门控与覆盖-错误可校准性**：
   $$g_i = \sigma\big(\text{MLP}_{\text{ds}}([\mathbf{h}_i^{\text{spatial}},\; \mathbf{q}_i^{\text{cam}},\; \mathbf{q}_i^{\text{xmodal}},\; \mathbf{q}_i^{\text{lidar}}])\big) \in (0, 1)$$
3. **非对称模态丢弃（AMD）训练策略**：
   训练批内按概率配置：① 40% 完整 6 路；② 25% 随机保留 1–5 路相机；③ 15% 全无图（0-cam，纯点路径直通）；④ 20% 图像局部高斯模糊/暗光扰动。因为纯点底座与视觉空间分支解耦，全无图批不会污染视觉 `LayerNorm`，而局部退化批直接教会 `DS-QGate` 压低退化/错配样本的门值。

---

## 3. 实验矩阵、直接对照与机制诊断

| 实验臂 | 直接基线 | 协议（遵循 `AGENTS.md` §3） | 必看机制诊断（`diagnostics.py`） | 支持 / 反证判据 |
|---|---|---|---|---|
| `arm_pointwise_mlp` | 现有 `F` & `D0` | 阶段一冻结点底座 50ep（快速裁决空间传播）；阶段二联合 50ep（seed `24549500`，单卡 12 / 双卡 6 组内一致） | 锥内净纠错、锥外 0 改动硬校验、0-cam 严格等于纯点 | 作为同容量零空间传播基线 |
| `arm_spatial_strict_cone` (`F-Spatial-Strict`) | `arm_pointwise_mlp`（唯一变化：开启 40/5 cm 3D 空间邻域传播） | 同上 | ① 6-cam 全场与边界/小目标净纠错相对 `pointwise_mlp` 增量；② 0-cam 逐位相等验证；③ 空间块额外耗时 ms | **支持空间解码假设**：`F-Spatial-Strict > arm_pointwise_mlp` 且逼近/追平 `D0` 6-cam 同时保持 0-cam 零退化 |
| `arm_spatial_controlled_prop` (`F-Spatial-Prop`) | `arm_spatial_strict_cone` | 同上 | 严格区分**直投区**与**40 cm 邻域盲区**的错转对 / 对转错 / 净改对，及 `g_prop` 均值分布 | 若盲区净改对为正且不以大类（汽车/人行道）大量误传为代价则保留，否则回退 `Strict` |
| `arm_dual_quality_amd` (`DS-QGate`) | `F-Spatial-Strict`（同 AMD 曝光对照！不把增强收益误记给门控） | 同 AMD 曝光完整 50ep，评测 6/3/1/0-cam + blur + dark + `yaw ±3°` | **门值次序审计**：正常清晰区 `g` > 模糊/暗光区 `g` > 外参错配高 JS 区 `g`；高熵远距点 `g` > 低熵近距点 `g`；覆盖—错误曲线 | 只有门控在**同曝光**下相对恒定/无质量门控表现出正确的开闭次序与退化/偏移净保护，才宣称双侧质量感知有效 |
