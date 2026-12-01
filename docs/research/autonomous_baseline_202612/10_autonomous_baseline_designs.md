# 自主网络基线系统设计蓝图（方案 A / B / C / C-Fast 全 16 项工程规格）

> **所属专题**：`docs/research/autonomous_baseline_202612/`
> **对应任务书要求**：第七章（至少三类自主基线 + 允许增加合理分支；**每套方案严格提供全部 16 项规格、ASCII 结构图、精确张量形状流、不预先认定谁必胜 DITR，完全依赖后续 Stages 1–7 对照实证裁决**）& 第九章第 `13` 项
> **前置依据**：[08_ditr_audit_and_existing_expts.md](./08_ditr_audit_and_existing_expts.md)（25 项 DITR 代码/论文实证诊断）与 [09_candidate_tech_screening_and_conflicts.md](./09_candidate_tech_screening_and_conflicts.md)（12 维筛选与冲突禁忌矩阵）。
> **基本设定严格约束**：所有方案均保证 **3D 点云恒定可用**，仅以图像作为可选辅助模态；训练过程**绝对不依赖 2D 密集逐像素语义真值标签**；服务器操作与实测指标均以 **GPU 0 / GPU 1 (单遍 `no-TTA` + 常规 `TTA` 并报)** 实测为准。

---

## 零、四套候选自主网络基线定位全景总览

| 基线代号 | 定位名称 | 核心架构路线与设计哲学 | 核心回答的核心问题 |
| :--- | :--- | :--- | :--- |
| **方案 A (`Plan A: DITR-Plus`)** | DITR 增强型标准对照基线 | **保留 DITR 解码期四级相加整体拓扑**，优先修补 4 处源码 Bug，然后单变量升级图像分支（`DINOv3 + INSID3` / `C-RADIOv4` + `NAF`）、数据同期增广（`PieAug`）及替换强单点主干（`LitePT-S`）。 | “仅各自加强图像支路与点云支路、修复源码缺失 Bug 而不推翻解码注入整体结构，究竟能带来多大上限？DITR 是否只差在旧 VFM 与代码缺陷上？” |
| **方案 B (`Plan B: D²EF`)** | 重新设计的双分支解耦交互融合网络 | **彻底放弃 DITR 解码末期单一加和与单层图像抓取**：改由 **图像多中间层稀疏亚像素 `ViT-Up`（受 3D 物理距离防泄漏门控 `3D->2D` 保护）+ `LitePT-S` 中深层双专家梯度解耦（几何专家 vs 语义专家 `stop-grad` + `GTF/SPE`）+ 瓶颈序列化超点扩散 + 逐点矢量 `CoRiM-FW` 冲突风控融合**。 | “通过编码中后段解耦双向先验协同 + 稀疏高分辨查询 + 物理尺度对齐与冲突博弈，全模态及恶意退化下的精度/信息利用效率能否实质超越增强版 DITR？” |
| **方案 C (`Plan C: PCOI-Net`)** | 图像可选的统一点云主干网络 | **以强点云为恒定唯一主心骨，支持 $V=0\dots N$ 任意相机/分辨率/多数据集**：`Stage A` 先以 `CleverDistiller (3-MLP+Occ) + PSA + Causal Blinding` 锻造独立抗缺色的 `LitePT-S (+ Point-MoE/SNAP)` 主支并保护锁定；`Stage B` 引入 **反转 `ConD` 零初始化条件视觉控制旁路 + `CBC-SLP` `[Shared, 3D-Priv, m·q·Img-Priv]` 路由 + `PanDA AMD` + `MCRM` 辅督 + 距离原型匹配 (`DAPL`) + `MMA-LTS` 校准 + `V=0` 物理跳过**。 | “能否同时彻底兼容单/多/异构数据集，既在全模态高配下追平或超越融合强线，又在局部遮挡、恶劣退化、半失能乃至 **100% 拔除相机（0 额外延迟）** 时稳稳保底不崩？” |
| **方案 C-Fast (`Plan C-Fast`)** *(拓展)* | 室外双 ViT 同构极速基线 | 利用 `P160 VaViT-B (17ms, 无 spconv)` 构建 **3D BEV-ViT 与 2D VFM-ViT 同构扁平双向对接**（**严禁用于多层室内场景！**）。 | “纯室外驾驶场景摆脱稀疏卷积算子与层级 U-Net 后，双原生 ViT 同构对接在实时极低延迟与精度 Pareto 前沿能跑出多强基线？” |

---

## 一、方案 A：DITR 增强型基线 (`Plan A: DITR-Plus`) — 全部 16 项设计规格

### 1. 整体网络结构图
```text
[V 路可变视角图像 List] ───► UnifiedLoader (+可选 PieAug 同步增强 + Z-buffer 3x3 深度遮挡筛)
       │                                      │
       ▼                                      ▼
[冻结 VFM: DINOv3-L (+INSID3 消偏)     [全物理点投影至连续亚像素坐标]
   或 C-RADIOv4-SO400M]                       │
       │                                      ▼
       ▼ (F_img: B, V, C_2d, h, w)     [NAF 0.66M 超轻量特征上采样 4×/8×] (对照 Bilinear / 无上采样)
       └──────────────┬───────────────────────┘
                      ▼ (B23/B33 修复: 置换无关 Masked-Mean / 质量加权，杜绝 0 截断与末尾覆盖)
             X^2D_valid (N_vis, C_2d)  ──► [物理有效点池化金字塔 (替代 0-init max)] ──► {X_l^2D}
                                                                                         │
[完整原始点 P: N×(3+C_attr)]                                                              │
       │                                                                                 ▼
       ▼ (Stages 0..4 编码器)                                            (仅有效点进入 f_l^2D: Linear+LN/BN+GELU)
[点云骨架编码器 E_3D: PTv3 (先修 Bug) / LitePT-S] ──(Skip: X_l^E)──► [解码阶段 Unpooling + 修复 sparse_conv_feat]
                                                                          + mask_l * f_l^2D(X_l^2D)  ──► Dec_l
                                                                                         │
                                                                                         ▼
                                                                             [Seg Head] ──► Logits (N, C_cls)
```

### 2. 各模块功能
- **Bug 修复预处理前端**：将 `nuscenes.py` 的顺序硬覆盖改为置换不变有效均值 `mean`（已于 `EXP-L1` 验证 `+0.12`），将 `utils.py` 无深度检查的室外投影补充 $3\times 3$ 半径深度跳变 `Depth-Splat` 遮挡筛查，允许接收非 `V=6` 输入。
- **强化 2D 分支（冻结 VFM + 高效上采样）**：先以 `DINOv3-L`（可选挂载免训练 `INSID3` 噪声正交投影消偏 `W_orth`）或 `C-RADIOv4-SO400M` 替代旧 `DINOv2`，后端外挂仅 `0.66M / 18 FPS` 的 `NAF` 上采样器恢复小物体锐利边缘。
- **修复型多级特征金字塔与解码注入核心**：把 `point_transformer_v3m1_image.py L136` 破坏负值特征的 `reduce="max"` 零初始化换为基于 `valid_mask` 的 `Masked Mean Pool`；同时严格在 `Unpooling` 修复相加节点 **同步刷新 `parent.sparse_conv_feat` 张量**，避免后续 `xCPE` 读取过期未融合特征；点云主干先控量保持 `PTv3` 对照，并在下游阶段独立替换测试 `LitePT-S`。

### 3. 模块之间的信息流
1. 图像先在冻结 VFM 中一次性算出中低分表征，经 `NAF` 按高分辨率原图本地结构滤波上采样至高清特征图；
2. 3D 原始点通过经深度遮挡清洗的针孔坐标矩阵散射抽取多视图可见点视觉向量，对多视图重复命中点求均值/置信权重得到 `X^2D`；
3. 3D 点云同时穿过无视觉介入的纯点编码器得到多层特征金字塔 $X_l^{\mathcal{E}}$ 与网格下采样映射索引；
4. `X^2D` 按同样层级网格索引仅对每格内部“有效有图点”做 `Masked Mean` 得到对应分辨率特征 $\{X_l^{\text{2D}}\}$；
5. 解码端自最粗瓶颈逐层反池化，将前层解码输出、跳过特征与仅在可见点位激活的线性投影图像残差相加，**刷新 `sparse_conv_feat`** 后交由解码 Block 迭代处理，最终经过单线分割头输出分类概率。

### 4. 输入输出及张量关系
- **输入**：点云坐标 `coord: [ΣN_b, 3]`，点特征 `feat: [ΣN_b, C_pt]`，各视角图像集 `images: List[FloatTensor(3, H_v, W_v)]`（或按相机最大高宽填充批张量 `[B, V_max, 3, H_p, W_p]` + `cam_valid_mask: [B, V_max]`），投影索引与掩码 `corr_uv: [M, 2]`, `corr_pt_idx: [M]`。
- **中间核心张量**：
  - 冻结 VFM 输出：`F_vfm: [(B·V_act), C_2d, h_p, w_p]`（如 DINOv3-L 为 `C_2d=1024`, $378\times 672$ 配 patch 14/16 为 `27×48` 或 `24×42`）；
  - `NAF` 上采样后特征（如 ×4/×8 倍）：`F_hr: [(B·V_act), C_2d, H_hr, W_hr]`；
  - 点级聚合图像特征：`X^2D: [ΣN_b, C_2d]`，附伴随显式可见标志 `mask_vis: [ΣN_b, 1]`；
  - 点云层级第 $l \in \{0,1,2,3\}$ 级特征 `X_l: [M_l, D_l]`（PTv3 下 `D=[64,128,256,512]`；`LitePT-S` 减宽或等效精简维度 `12.7M` 规格）。
- **输出**：逐点语义分割 Logits `Y_hat: [ΣN_b, C_cls]`（`nuScenes 16 / SK 19 / Waymo 22 / ScanNet200 200`）。

### 5. 网络编码器与解码器设计
- **图像编码器**：`DINOv2-L` -> `DINOv3-L (+ INSID3 W_orth)` -> `C-RADIOv4-SO400M`（均完全冻结权重），后接 `NAF`（0.66M 参数双分支引导可微上采样或直接使用预训练零样本权重）。
- **点云编码器与解码器**：先延续 **5 级 U-Net `PT-v3m1`**（修正 `xCPE` skip buffer 不同步，测试移除污染零向量的独立归一化）以实现**单变量对比**；随后在同增强与上采样接口上完整对切至 **`LitePT-S` (`Stages 0–2 SparseConv + Stages 3–4 Serialization Attn + PointROPE`)** 评估纯主干增益。

### 6. 跨模态融合方式
维持 DITR 标志性的 **“多尺度解码器跳跃连接相加融合（Decoder Skip Addition）”**，但修正四大工程错误：**① 重叠视角 `mean/center-weight` 取代后覆盖；② `Masked Mean Pool` 取代负值清零 `0-max`；③ 注入投影层前过滤无图 0 向量不让其掺入归一化统计污染 `BN1d`（`valid_mask` 掩码乘零）；④ 加入 `3×3` 深度差剔除前景透视穿孔。**

### 7. 训练流程
1. 采用 AdamW + `OneCycleLR`，先跑短程控制微验（2 ep / 10 ep）检验 4 个 Bug 修复与单分支换代组件；
2. 数据流加入 **`PieAug` 跨模态极坐标同步切分增强**（单变量对比原异步独立裁剪/缩放）；
3. 损失保留标准 `CrossEntropy + Lovasz`，完全不需要图像语义真值标签（仅依靠 3D 标签直接端到端训融合投影与点云端）。

### 8. 推理流程
1. 读取当前帧点云与任意 $V_{\text{avail}}$ 路可用图像；
2. **新增 `B29` 基础物理跳过支持**：当 $V_{\text{avail}} = 0$ 时跳过图像分支（但因为是单向解码相加结构且主干未按缺失隔离训练，其 0-cam 成绩仍受制约，留待 Plan C 彻底解开！）；
3. 输出并同时记录 **`No-TTA` 单遍 ms 延时** 与传统 **`TTA` 全量验证指标**。

### 9. 图像缺失处理方式
Plan A 本质依然属于“全图齐备主导向的强融合对照组”：依赖 `valid_mask` 在融合入口物理拦住零值污染（优于老 `EXP-L1`），仅在后置测试对比可接 `MMA-LTS` 温度校准。它**不承担极端 `0-cam` 保底冠军任务**，而是专门用于标定“仅在图像端和点云端各自优化+修补 Bug，究竟能在全视角/正常视角推高多高的性能上限”。

### 10. 不同数据集适应方式
通过取消 `np.stack` 硬核长度并引入最小 Padding + 有效高宽归一化，支持 **nuScenes ($V=6$)**、**SemanticKITTI ($V=1$, `R0_rect` 修正)**、**Waymo ($V=5$, 取消 `1280->886` 硬裁切改长宽比维持)** 与 **ScanNet200 (10 等距视角 + 20cm depth filter)** 的单集各自训测独立适配。

### 11. 相关文献设计依据
- 修复源码与基线对照：`DITR v2` (`arXiv:2503.18944v2`, `3DV 2026`)、`EXP-L1 / EXP-D0 / B33`；
- VFM 换代与消偏：`P152 DINOv3`, `P157 INSID3 (CVPR 2026)`, `P153 C-RADIOv4`；
- 高速上采样与点主干对比：`P154 NAF (CVPR 2026)`, `P159 LitePT (CVPR 2026)`；
- 同步增强与遮挡拦截：`P168 IAL (PieAug, ICML 2025)`, `P193 PointGS (穿透问题启发)`。

### 12. 与 DITR 的主要区别
1. 全面清除了 `utils.py` 末尾硬覆盖、`.int()` 截断、`L136 reduce="max"` 零初始化截断负通道及 `L182 parent.sparse_conv_feat` 过期滞后 Bug；
2. 把单调笨重的 `DINOv2 + 双线性` 升级为 `DINOv3(+INSID3)/C-RADIOv4 + NAF`，并补回了此前室外版完全缺失的 Z-buffer 遮挡检查与 `PieAug` 同步增强；
3. 解耦了 Waymo 砍顶与 nuScenes 6 相机死板维度依赖，并可切换轻量高速 `LitePT-S`。

### 13. 可能的创新点（基于 15 环节×6 档框架评估，未实证前标为 **`潜在研究贡献`**）
Plan A 定位为 **“严谨对比与针对性局部机理改造对照路线（Strong Fair Baseline & Targeted-Fix Arm）”**：其中单纯 Bug 修复行为（如代码指针修复本身）与直接替换现成权重不冒充原创发明，但其支撑开展的 **“DITR 多源传播缺陷定量剖析、置换不变可靠性视角加权（`B23`）、距离自适应 `Depth-Splat Z-buffer` 与解码残差位置解耦（`B9/B32`）”** 仍属于有效研究方法优化（在实测证实前均标为 **`潜在研究贡献`**），并与 Plan B、Plan C 与 Plan C-Fast 保持平等入围竞争资格，不得因属 DITR 优化而先验贬低。

### 14. 存在的风险
1. 虽然通过 `Masked` 操作挡住了 0 向量直接注进 `BN`，但由于仍是单向一阶段混合解码相加，遇到 **V=0 完全缺失** 时除非另有专门机制（如 Plan C 蒸馏+冻结主路），否则纯点云保底依然明显低于全模态；
2. 在极粗 `dec3` 解码注入虽助盲区传播少许，仍无法根本突破 `SemKITTI 81%` 长距孤立盲区瓶颈。

### 15. 预计资源开销（参照 RTX 4090 / A100 单卡评估口径）
- **PTv3 骨架分支**：总训练参数约 `~47–49M`（冻结 VFM ~304–412M），Batch=6 时显存约 **`~16–18 GiB`**（因去除了重 `AnyUp` 而用 `0.66M NAF`，控制在 24GB 卡稳妥上限内）；
- **切换 `LitePT-S` 后**：可训参数急降至 **`~14M`**，显存骤降至 **`~9–11 GiB`**，预计推理耗时较原生 DITR `no-TTA` 缩短 >40%。

### 16. 实验验证方案
纳入 **`STAGE1–STAGE2` 控制拆解与 `STAGE4` 完整基线**：① 先跑通 `Bug-Fixed DITR` 验证纯源码纠错增幅；② 单变量逐项测试 `+PieAug`、`+NAF`、`+DINOv3(+INSID3)/C-RADIOv4`、`+PTv3 -> LitePT-S`；③ 在 nuScenes / SemanticKITTI 确立“纯单分支调优天花板”（具体 ID 见 `11_phased_experiment_master_plan.md`）。

---

## 二、方案 B：重新设计双分支解耦融合网络 (`Plan B: Decoupled Dual-Expert Fusion — D²EF`) — 全部 16 项设计规格

### 1. 整体网络结构图
```text
[多/单视角图像 List] ───(PieAug 同步)───► [冻结 VFM: C-RADIOv4 / DINOv3 (+INSID3)]
                                             │  抽取多中间层 {B4, B8, B12, Last} + 原图 FeatX
                                             ▼
[3D 全点坐标 P] ──► [Z-buffer 深度过滤 + IAL 全物理点投影 (u_i,v_i) + 8角尺度 SPE + 局部 Δz_3D]
                         │                                           │
                         │                                           ▼
                         │                     [★ 3D几何距离衰减门控的稀疏坐标 ViT-Up 查询器 ★]
                         │                     (仅对 M 个有效投影点插值查询，加 β^Δp_3D 阻断阴影跨类渗漏)
                         │                                           │
                         ▼ (体素下采样 5cm)                          ▼ (同体素内全真实物理点平均 GTF + SPE)
       ┌────────► [LitePT-S 纯 3D 编码器 Stages 0..4]        [图像语义专家编码/适配分支]
       │           (C-C-C-A-A + PointROPE, 全 LayerNorm)             │
       │                 │                     │                     ▼
       │                 │ (Stages 0..2        └─►[★ 双向 stop-grad 原型对齐 ★]◄──(PSA 每类 N=32 均衡)
       │                 │  纯几何隔离不被篡改!)             │
       │                 ▼ (Stages 3..4 全局瓶颈)             ▼
       │          [Pure Geometric Expert z_geo]      [Cross-Modal Semantic Expert z_sem]
       │                 │       │                           │       │
       │                 │       └────► [p_3D 分支头]         │       └────► [p_2D_vis 辅助头]
       │                 │                    │              │              │
       │                 │                    └──────┬───────┘              │
       │                 │                           ▼                      │
       │                 │      [★ CoRiM 4-step Frank-Wolfe 逐点冲突风险求解 ★]
       │                 │      (求单点融合权重 w_i^* 极小化 H(p_w)+βH_m+γJS_m)
       │                 │                           │                      │
       │                 ▼                           ▼                      ▼
       │        [解码阶段 + 瓶颈 0.24M SPCNet 超点传播 (附 B30 边界阻断门)] ◄── [DGFM 差异门控残差融合]
       │                                             │
       └────────────(FastAdapter P2A/A2P)────────────┴──► [最终仲裁头 SAM] ──► Logits & Calibrated Prob
```

### 2. 各模块功能
1. **3D 物理引导的稀疏亚像素视觉提取器（`Sparse ViT-Up + DFormerv2` 双向先验）**：彻底废除整图上采样浪费算力和“阴影视觉相似性泄露”；抽冻结 VFM 多中间层，**仅对经过深度 Z-buffer 校验通过的 `M` 个有效投影点亚像素坐标执行交叉查询**，且局部注意力/引导聚合权重显式乘以 3D 物理深度/欧氏距离衰减因子 $\beta^{\|p_i - p_j\|_3}$（`3D -> 2D` 轻量双向交互），物理遏制“跨过空气/边缘线糊掉”。
2. **双专家梯度隔离与物理体素对齐模块（`DA-FSS + IAL GTF+SPE`）**：`LitePT-S` Stages 0–2 保持**完全纯粹独立几何演化**（零图像直接加合），从根本上消除 `VFM 语义梯度支配与 3D 可塑性衰减`；有效像素视觉特征并非丢给单个代表点，而是聚合体素内全物理点投影并注入 8 角尺框特征嵌入 **`SPE`**，建立与几何流并列的语义支路，两者间仅靠 **对称 `stop-grad` 原型 + `PSA` 均衡对比约束** 彼此交互校验而不互拽梯度！
3. **冲突驱动动态风控融与瓶颈超点传播（`CoRiM-FW + DGFM + SPCNet`）**：先由几何专家和语义支路各自产出点级软预测分布 $\{p_{\text{3D}}, p_{\text{2D}}\}$，对有效投影点运行 **4 步免投影向量化 `Frank-Wolfe` 算法极小化冲突风险泛函 $\mathcal{R}(w)$** 得到动态最优比重 $w_i^*$，叠加 `DGFM` 特征差异门引导双向混合；再在编码末端瓶颈利用极其轻巧的 `SPCNet` 序列化超点交互头（附 `B30` 边界解耦抑制门）将有图区强语义安全扩散至局部盲区并严格阻断边缘跨物体溢出！

### 3. 模块之间的信息流
- **2D 稀疏上采流 (`3D -> 2D -> 3D`)**：原始物理点先算出精确深度差与邻域三维距阵传给 `2D 稀疏 ViT-Up` 作空间衰减引导 -> 高质稀疏视觉向量经全物理点体素 `GTF+SPE` 汇聚转入**语义专家流**；
- **双专家平行信息流**：几何主支在 `LitePT-S` 浅中层纯净沉淀 3D 表面拓扑 -> 到中深层阶段与语义专家彼此通过 `stop-grad` 校准相互语义对齐 -> 并在 `CoRiM` 仲裁权重与 `DGFM` 差异抑制控制下合流至最终解码与局部超点图扩散传播；
- **盲区与冲突点流**：对落出视锥/被 Z-buffer 拦截掉遮挡点，`p_2D` 设为不可用标志直接跳过 `CoRiM` 求解与视觉通道，百分百路由至纯净几何流及瓶颈超点协同扩散区。

### 4. 输入输出及张量关系
- **核心张量流维度**：
  - VFM 多中间层缓存：`H_2d = {F^{(k)} \in \mathbb{R}^{(B\cdot V_{\text{act}}) \times C_{2d} \times h \times w}\}_{k\in\{4,8,12,\text{last}\}}$ + 浅图像引导 `FeatX: [(B·V), C_g, H/2, W/2]`；
  - 稀疏查询坐标输入：`corr_uv_norm: [M, 2]`, `corr_3d_knn_dist: [M, k_nbr]` -> **输出紧凑稀疏点特征 `F_2d_sparse: [M, C_f]`（告别 `[B,V,C,H,W]` 整张巨型密集超分张量！）**；
  - 同体素聚合特征：`X_sem_vox: [M_l, D_l]`（伴随 8 角投影尺度向量 $\text{SPE} \in \mathbb{R}^{M_l \times 8}$）；
  - 双分支辅助软分布（仅对有效点算冲突，计算极其节省）：`P_3d: [N_vis_l, C_cls]`, `P_2d: [N_vis_l, C_cls]` -> **4 步 Frank-Wolfe 输出单点动态加权 $w^* \in [0, 1]^{N_{\text{vis\_l}} \times 2}$**；
  - 瓶颈超点交互：$M_3 \sim 2000\text{–}4000$ 浓缩点 -> Hilbert 四叉窗分出约 `K` 邻近超点聚类 (`0.24M` 交互头) 精修特征后返回解码头 -> `Logits: [ΣN_b, C_cls]`。

### 5. 网络编码器与解码器设计
- **图像端**：冻结 VFM (`DINOv3-L` 或 `C-RADIOv4-SO400M`) 提取 4 个预设层状态 + 超轻量 2 层 CNN 浅引导 `FeatX` + 3D 距控 `Sparse ViT-Up`；
- **点云双专家编码器**：共享底基层或极浅层 `LitePT-S` (`LayerNorm` + `PointROPE`) 后**并行分支**：`Geometry Expert` 独占纯几何卷积与序列化 Attention 更新（`P_3d` 保护），`Semantic Expert` 专司融合多层级 `GTF+SPE` 视觉特征；
- **解码器**：由融合后特征驱动 `LitePT` 解码块，中粗瓶颈引入 `SPCNet` 0.24M 序列化超点交互传播与 **`B30` 语义边界门控拦截器**，结尾由 `DA-FSS` 式 `SAM` 前景-背景门控仲裁层出最终像素分割头。

### 6. 跨模态融合方式
**打破 DITR “单向死加在解码器后半段”**：实现**“稀疏双向 (`3D->2D` 几何衰减防泄漏 + `2D->3D` 中深双专家解耦 `stop-grad` 对齐) + `CoRiM` 冲突博弈动态裁决”**：
- 当图像高质量且与几何相左于细小物体（典型远距离汽车/行人），`CoRiM` 自动平衡分歧发掘互补最高增益 $\Delta\mathrm{Acc}$；
- 当图像强炫光/遮挡错投影导致无依据离群矛盾，`DGFM` 与 `JS` 风险惩罚当场压低异常图像分支权 $w_{2D}^* \to 0$ 保护正确 3D 判断。

### 7. 训练流程
1. **同步数据准备**：开启 **`IAL PieAug`**（极坐标同步块互换）与 `3×3 Depth-Splat` 预处理清洗；
2. **双专家解耦联合优化**：主干同时运行有监督 `CE + Lovasz`，附带 **双向 `stop-grad` 原型 + `PSA` ($N=32$) 特征对齐损失**（绝不反向压塌 `Geometry Expert`）；叠加 **`PanDA AMD`** 非对称边/实例随机阻断锻炼跨支补齐；以及 **`MCRM`（对主支错点集 $\Omega$ 重点惩罚 `P_3d` 误差）** 令独立几何专家始终维持高锐度判别力；
3. 全程 **零 2D 人工像素标签依赖**。

### 8. 推理流程
1. 批处理输入点云及当前所有可用视角；仅过一次 VFM 取出 4 组特征层；
2. 先做投影矩阵与 Z-buffer 筛选出有效点子集 $M$ 运行 `Sparse ViT-Up` 查表得特征（空白区不浪费一丁点浮点运算！）；
3. 几何流与语义流并行跑至 `CoRiM-FW`（4 步矢量运算 < 1 ms）合流进入超点扩充与最终 `SAM` 仲裁出分；可选叠加无参数 `MMA-LTS` 置信校准。

### 9. 图像缺失处理方式
- **局部遮挡/质量退化（雨雪/炫光/阴影）**：由 `3×3 Z-buffer`、`DFormerv2 3D 距离防漏门`、`DGFM` 与 **`CoRiM-FW`** 在逐点及局部块级别自动降权转向 `Geometry Expert`，具备极佳恶劣天抗毁上限（优于盲目静态融合）；
- **部分相机缺线 / 全黑缺失**：`Geometry Expert` 因训练全程被 `stop-grad + MCRM` 保护从未彻底依赖 2D，所以具备远强于 DITR 的独立恢复力；但**如果目标是极限 0-cam 零多余参数延迟与 100% 不劣于纯点最优点云模型**，**方案 C** 在此维度更具绝对制度优势！

### 10. 不同数据集适应方式
- 依赖 `UnifiedSample` Ragged 接口无视 $V$ 相机数、各相机长宽比及是否全 2D GT；
- 通过 `LitePT-S` 全局 `LayerNorm` 与剥离硬件绑定 `intensity` 支持从 `nuScenes (32线)` 至 `SemanticKITTI (64线)`、`Waymo (5路)` 与 `ScanNet++ (双相机 0.9mm)` 的无缝架构共享（注意多数据集联合同时适配须结合方案 C 的 `Causal Blinding / Point-MoE`）。

### 11. 相关文献设计依据
`P153 C-RADIOv4` / `P155 ViT-Up` / `P173 DFormerv2` (3D 距离引导防漏稀疏查表)；`P168 IAL` (`PieAug + GTF + SPE`)；`P169 DA-FSS` (`双专家 stop-grad 梯度解耦 + SAM`)；`P172 CoRiM` (CVPR26 冲突风险极小化 Frank-Wolfe)；`P185 MoBaNet` (`DGFM + MCRM`)；`P164 SPCNet` (0.24M 超点传播)。

### 12. 与 DITR 的主要区别
1. 抛弃了全图低分采样和末层单一 `DINOv2` -> 改为 **多中间层 + 3D 距离衰减引导的稀疏亚像素查表**；
2. 抛弃了“到解码器才盲目元素相加” -> 改为 **编码中深层双专家 `stop-grad` 解耦协同 + 全物理点 `GTF+SPE` 聚合 + `CoRiM` 逐点冲突风险求解**；
3. 抛弃了死板的 6 相机固定栈 -> 支持可变 $V$ 集合与遮挡 Z-buffer；
4. 抛弃沉重 `46.1M PTv3` -> 改用 `12.7M LitePT-S` 释放资源专攻高质量跨模态交互。

### 13. 可能的创新点（`潜在研究贡献` —— 须经同协议对照组检验，不提前判定）
Plan B 聚焦研究问题一与研究问题三，包含以下两项 **`潜在研究贡献`**（待实证确认）：**① 3D 距离衰减与点引导边界防泄漏的稀疏连续视觉查询（双向几何—视觉导引 $3D\to 2D\to 3D$）**；**② 双专家防梯度坍塌解耦与校准前置逐点化 `CoRiM-FW`（对比 `QMF/PDF/Deep Evidential`）冲突收益挖掘**。

### 14. 存在的风险
1. **显存与调试复杂度上升**：同时抽取 VFM 4 个中间层（即使冻结不反传中间梯度，也需多存 4 份激活图供查询）+ 双并行 expert 分支对优化调参配合（梯度步长与 `CoRiM` 预校准温标）比 Plan A 更敏感；
2. 若在全黑 $V=0$ 仍运行 `Semantic Expert` 分支而未完全物理屏蔽，极少数参数冗余会存在，这正是下面 **方案 C** 直接打通的突破口。

### 15. 预计资源开销（RTX 4090 / A100 估计）
- 因 `LitePT-S` (`12.7M`) 替下 `PTv3` 省下了 `>2 GB` 显存，且 `Sparse ViT-Up` 只算有效投影点而非全图稠密像素（较 `448^2` 整图上采样猛降 FLOPs）；
- 总可训参数估计在 **`~18–22M`** 级别（明显小于原版 PTv3 自身 `46.1M`！），Batch=6 在单卡 `24 GB` 显存内可顺畅调度运行。

### 16. 实验验证方案
纳入 **`STAGE2` 核心模块独立筛选 + `STAGE3` 正交互补组合验证 + `STAGE4` 完整双专家对比基线**：重点验证 ① “双专家+`stop-grad`” vs “无保护直注”；② “`Sparse ViT-Up (+3D门)`” vs “`NAF` / 双线性”；③ “`CoRiM-FW`” vs “`DGFM` / `QMF` / 普通 `Gate`” 在常规 nuScenes 及夜/雨/强噪退化下的真切分离增量。

---

## 三、方案 C：图像可选的统一点云主干网络 (`Plan C: Point-Centric Optional-Image Unified Network — PCOI-Net`) — 全部 16 项设计规格

> **核心架构哲学**：针对本课题核心物理设定——**三维点云是主任务且恒常可用，图像在训练与部署中存在 $0 \sim N$ 个变长相机、异构覆盖、局部遮挡、画质退化及完全拔除等多种状态**——彻底把融合重心反转归位于 **以强点云作为永不倒塌的共享底座 (`CBC-SLP Shared + Point-Private` + `ConD 冻结保护`), 将视觉降本增效地化为“离线内化蒸馏 (`Stage A`) + 在线可旁路零初始化条件残差控制 (`Stage B`) + 盲区原型检索传递”三位一体系统！**

### 1. 整体网络结构图
```text
============================= STAGE A：锻造满血独立点云基座 (支持推理 0-cam 独立兜底) =============================
[3D点 P: coord + 恒定几何 + 可掩蔽传感槽(intensity/RGB)] ──(Causal Blinding 遮盲)──► [LitePT-S 主干 + FastAdapter]
                                                                                     │ (+可选 SNAP 三域 Norm
     (★仅Stage A训练期激活, 推理直接物理拆掉!)                                       │   / 瓶颈 W_o Point-MoE)
[2D VFM: C-RADIOv4/DINOv3] ──(HAS-KD IOF优选)──► [3-layer 2048d MLP + 0.05 Occ] ◄───┴──► [Shared+3D_Private 主解码]
                                                  (+ STARS PSA 类均抽样 + stop-grad)              │
                                                                                                  ▼
                                                                                          p_3d_base (N, C_cls)

============================= STAGE B：零损伤条件图像控制接入 (支持 V = 0..N 任意场景) =============================
[判定路由 B29]: 若 V_avail == 0 (无相机) ─────────────────────────────► ★ 直接物理跳过一切 2D/融合分支! ★ ──► 直出 p_3d_base
                                                                          (延迟 = LitePT 21ms, 0掉分保底!)
                若 V_avail >= 1 (1, 5, 6.. 异分辨率 List):
                    ▼
[冻结 VFM: C-RADIOv4/DINOv3(+INSID3)] ──► [Sparse ViT-Up (3D距门) / NAF] ──► [Z-buffer + IAL GTF+SPE + IPFP5%可选臂]
                                                                                      │
                    (★ConD 反转保护: 锁定 Stage A 纯点主骨干/强正则保护★)              ▼
                    ┌───────────────────────────────────────────► [零初始化控制适配旁路 Conv_0 / Linear_0]
                    │                                              (仅对有效可见点激活: z_img_pr = m_i · q_i · E_ctl(X^2D))
                    ▼                                                                 │
   [Shared z^sh + Point_Priv z^3d] ◄─── (CoRiM-FW 冲突权重 w_i + DGFM 差控残差门) ◄───┘
                    │
                    ▼
   [盲区传递双通路]: (1) 瓶颈 0.24M SPCNet 超点扩散 (附 B30 边界阻断门, SADG 图序可选)
                     (2) 孤立盲区 DAPL 3距离分箱原型字典 + τ_rej 低相似拒配 (不乱匹配!)
                    │
                    ▼
   [融合与单点辅助裁决 + Stage B PanDA AMD/MCRM 联合优化] ──► (推理附加 MMA-LTS 校准 / Stage 6 D3CTTA·GeoID) ──► 最终 Logits
```

### 2. 各模块功能
1. **`UnifiedSample` 异构接口与 `Causal Blinding` 前端**：消除 $V=6$、固定高宽、及硬件绑定 `intensity / point_RGB` 的刚性假定，自动以可屏蔽传感槽与 `Granularity Rescale` 兼容室内毫米扫描与室外 32/64 线激光。
2. **Stage A 强独立 3D 底座（`LitePT-S` + `CleverDistiller` + `HAS-KD`）**：利用 **`3-layer 2048-d MLP` + `0.05 表面占用`** 吸收 2D/3D 投影偏差且预防 `RankMe` 坍塌，叠加 **`STARS PSA`** 拯救长尾小类，联合 **`HAS-KD IOF+ASD`** 在不增任何测试延迟的前提下直接把纯点云单支本身锻造至极高上限；可选挂 `Point-MoE W_o` 或 `SNAP` 3 域 Norm 实现多数据集通吃。
3. **Stage B 反转 `ConD` 零初始化控制旁路与 `CBC-SLP` 隔离流**：彻底**锁死（或极低权重保护）Stage A 最强纯点云核心主支**；仅将有条件可用且未遮挡的视觉高分特征（`Sparse ViT-Up + GTF+SPE` / 可选对照 `IPFP 5% 反投影`）封装进 **`Img-Private`** 通道，经全零初始化线性/卷积接口 `Conv_0` 以残差条件形式稳健并入，确保全模态上限只进不退、全无图绝对保零掉分。
4. **冲突风控与盲区知识传递双引擎**：在有效覆盖区，用逐点 **`CoRiM-FW` + `DGFM`** 遏制夜炫光与错配；在无图大盲区（如 SemanticKITTI 后侧 `81%` / SemanticSTF `91%`），借助全局 Bottleneck 注意力 + **`SPCNet` 0.24M 超点传播 (`B30` 边界防溢出)** + **`DAPL 3 距离分段基原型与低似拒配门 $\tau_{\text{rej}}$ (`B31`)** 双路协同扩散至盲区点云！
5. **物理短路与推理后置校准自愈引擎**：`V=0` 时直接断开所有视觉图元 (`B29` 物理跳过)；输出附加 **`MMA-LTS`** 解决缺失条件下 `ECE` 误报错；Stage 6 在极端未知退化下可选挂载免反传 **`D3CTTA`** 或无图几何内点 **`GeoID`**。

### 3. 模块之间的信息流
- **主任务恒常干流（即使没图像也完整通畅）**：`点云输入 -> Causal Blinding -> LitePT-S (C-C-C-A-A + PointROPE) + FastAdapter -> [z_shared, z_3d_priv] -> 纯 3D 解码/原型检索 -> Logits_3D`；
- **可选图像增量流（按需注入并受重重安检保护）**：`images List[V] -> (若 V==0 直接切断！) -> 冻结 VFM (+INSID3) -> 稀疏亚像素查询 (3D距离衰减保护) -> 3×3 Depth-Splat Z-buffer -> GTF+SPE 物理汇聚 -> z_img_priv = m_i · w_i(CoRiM) · Linear_0(...) -> 残差汇入解码瓶颈及逐层特征 -> 触发超点扩散/原型字典 -> 最终预测`。

### 4. 输入输出及张量关系
- **输入**：遵循 `05_track4` 严格定义的 **`UnifiedSample`**：
  - `coord: [ΣN_b, 3]`, `feat: [ΣN_b, C_base + C_slot]`, `domain_id: [B]`；
  - `images`: `Optional[List[Tensor(3, H_v, W_v)]]`（支持 `V=0, 1, 5, 6..` 变长与混杂长宽比！）；
  - `corr_point_idx: [M]`, `corr_view_idx: [M]`, `corr_uv_norm: [M, 2]`, `corr_geom_meta: [M, 4]`（深度/邻域差/边沿/余弦）；`has_2d_sem_gt: False`。
- **内部潜特征拆分（`CBC-SLP` + `ConD`）**：
  - Stage A 主支输出隐特征：`Z_main = [Z_sh ∈ R^{M_l × d_sh}, Z_3d_pr ∈ R^{M_l × d_pr}]`；
  - Stage B 条件视觉控制信号（仅对有效非零投影位置 $M_{\text{vis}} \le M_l$ 生成）：`Z_ctl = Conv_0(GTF(F_2d_sparse)) ∈ R^{M_vis × (d_sh + d_pr)}`；
  - 可用性与冲突权重门：`gate_i = m_vis_i * (w_{2D,i}^* [from CoRiM-FW]) ∈ [0, 1]`；
  - 汇总送入融合/传播：`Z_fused[vis_idx] = Z_main[vis_idx] + gate * Z_ctl`（`Z_fused[~vis_idx] = Z_main[~vis_idx]` 完全保持原生纯洁零干扰！）；
  - `DAPL 3-Range Prototype Bank`: `Proto ∈ R^{3 × C_cls × d_sh}`（随近 `0-15m` / 中 `15-35m` / 远 `35m+` 独立存放）；
- **输出**：`logits: [ΣN_b, C_cls]`，`logits_3d_fallback: [ΣN_b, C_cls]`，`conf_calibrated_prob: [ΣN_b, C_cls]`（可选）。

### 5. 网络编码器与解码器设计
- **图像分支编码器**：冻结 `C-RADIOv4-SO400M` 或 `DINOv3-L (+ INSID3 W_orth)`，搭配轻量化稀疏坐标点查解耦头（或 Plan A 同款快速 `NAF` 作对照组）；
- **点云主干编解码器**：`LitePT-S` (`C-C-C-A-A` 全内 `LayerNorm`, Stages 0–2 含 `FastAdapter` 几何锚点)；支持多数据集接入 `SNAP` 按 `{OUTDOOR_URBAN, OUTDOOR_ADVERSE, INDOOR_DENSE}` 分组规范或 Stage 3–4 Attention `W_o Point-MoE` 路由；解码阶段保留 `Z_main` 纯 3D 骨架不变质，中粗解码端接入 `0.24M SPCNet` 序列化超点与 `B30` 语义边界门控。

### 6. 跨模态融合方式
实现 **“双重协同统合范式（离线知识内化 + 在线零损增量残差 + 盲区几何原型外延）”**：
1. **离线融合进参数**：在 `Stage A` 利用 `CleverDistiller 3-MLP + 0.05 Occ + PSA + IOF` 把 2D VFM 的高语义知识提前浓缩注入纯 3D 骨干内部；
2. **在线条件残差增量**：在 `Stage B` 把冻结视觉以 **`Conv_0` 零初始化开关** 加在 `Z_main` 上做“只增不减”的精细修正；遇到视角重叠用可信加权汇聚，遇到图点矛盾用 **`CoRiM-FW`** 实时仲裁，遇到完全无图点或无图帧物理断路绕行。

### 7. 训练流程（两阶段优雅解耦，兼顾单/双卡可行性）
- **Stage A（纯点云自力更生与跨模态蒸馏锻造）**：
  - 输入点云与配对图像（仅作为蒸馏离线老师！），开启 **`Causal Modality Blinding`**（随机擦除强度/点 RGB）与 **`PieAug`**；
  - 损失 = `L_seg(CE+Lovasz) + λ_kd * L_CleverDistiller(3-MLP余弦[PSA均采样+stop-grad]) + 0.05 * L_Occupancy`；
  - 末期可选接 **`HAS-KD ASD`** 复用各小类最强 Epoch 快照完成精炼 -> 产物即为**独当一面的强力 0-cam `LitePT-S` 权重**！
- **Stage B（锁定主干+条件图像可控协同微调）**：
  - **冻结（或设定极微 lr = 0.05× + 高正交正则防止飘移）Stage A 得来的 `(E_3D, D_3D)` 主基座**；
  - 挂载全 0 初始化的视觉稀疏查表头、控制残差 `Conv_0`、冲突权重 `CoRiM` 模块及超点/距离分箱原型头；
  - 以 **`{Full(1/3) + PanDA AMD边/实例不对称遮挡(1/3) + 随机部分拔相机(1/3)}`** 配合 **`MCRM` 错点辅损失** 联合优化控制副支 -> 数学及经验上确保全模态绝对不降、`V=0..N` 无缝衔接！

### 8. 推理流程
1. 接收任意样本：`if cam_valid_mask.sum() == 0` -> **直接短路运行 Stage A 主路线 (`LitePT-S 21ms`)**，2D 模型休眠 0 功耗！
2. 当存在 $V_{\text{avail}} \ge 1$ 路正常相机时：动态批量抽出 `cam_valid_mask == True` 的图像过一次冻结 VFM -> 经深度 `Z-buffer` 校验出有效对应集合 $M$ -> 运行控制副支与 `CoRiM-FW` -> 可选启用 `SPCNet/DAPL` 向同景大盲区外推；
3. 经 `MMA-LTS` 输出可靠性标定的分类概率；若部署在极恶劣未知降雨/暴雪流且允许在线适配，按需挂载 `D3CTTA`（无反传）或 `GeoID`（无图几何内点）。

### 9. 图像缺失处理方式（彻底应对 Task #4 & #7 所列 7 类非同因情境！）
| 7 类场景 | Plan C 专属精确应对动作 |
| :--- | :--- |
| **1. 天然视野盲区** (`SemKITTI 81% / STF 91%`) | 盲区点 `m_vis=0` 直通强健 `Stage A`（经 3-MLP+Occ+PSA 蒸馏过）+ 编码瓶颈注意 + `SPCNet(B30边界门)` + `DAPL 3分箱距离原型 (含低似拒配)` 扩散。 |
| **2. 几何透视遮挡穿透** (`PointGS` 病根) | `3×3 Depth-Splat Z-buffer` 一票判定 $\Delta z$ 超界，打标无效遮挡点直接切换 `m_vis=0` 避免前车特征污染后墙。 |
| **3. 图像局部画质退化** (炫光/雨雾/模糊) | 局部特征对比点云分布分歧极大时，`CoRiM-FW + DGFM` 立刻自动调低局部坏块 $w_{\text{2D}}^* \to 0$，绝不粗暴整帧杀光（`MoLAN+` 粒级理念）并稳交点云侧兜底。 |
| **4. 部分相机硬件断流/缺视角** ($0 < V_{\text{avail}} < V$) | 经 `cam_valid_mask` 仅抽取在线清晰相机前向运算，断流区自然平滑并入强 `Z_main` + 超点原语过渡（全无 `reshape(B,6)` 报错！）。 |
| **5. 全部相机彻底缺失** ($V=0$) | 物理触发 `B29` 彻底旁路绕过图像支路，**零额外算力/零推理延时**直出经过 `CleverDistiller + ASD` 锤炼后的满格纯点预测！ |
| **6. 外参标定微偏/漂移** | `GTF+SPE` 体素全物理点平均容忍微错；极高怀疑错位时（无一候选合格）可由 `B14 SEA-RAFT` 重尾似然拒止或回退瓶颈层 `GeoFree-CoSeg` Top-$K$ 语义软配对。 |
| **7. 相机-雷达扫描时间错位** (动态车人边界) | 借助 `CoRiM` 感知动态前景边缘语义撕裂降权，并兼容阶段七扩充的时序静态保护特征记忆（`SpaceCache` 动静分离）。 |

### 10. 不同数据集适应方式
- **单个/多个异构车载集 (`nuScenes 6 cam 32线` / `SemKITTI 1 cam 64线` / `Waymo 5 cam 异分辨率` / `SemanticSTF 39.6° 恶劣天`)**：全部由同一份 **`UnifiedSample`** 格式读入；使用 `LayerNorm` + 去 `intensity Causal Blinding` 确保极强零样本跨传感器泛化；
- **室内高频稠密与双相机异构 (`ScanNet200 / ScanNet++`)**：借 `Granularity Rescale` 与 3D 体素保持（绝不压成 2D BEV！）及 `Causal Blinding` 屏蔽室内顶点自带 RGB 防偷懒，并可对 **`ScanNet++` 双相机（DSLR vs iPhone）做零三维偏移纯粹相机端对比实验**；
- **多数据集共同联合训测**：支持开启 `SNAP` 按三大物理域（室外城市 / 室外恶劣 / 室内）分组 Norm，配合 `GOOSE PPT-LA` 文本嵌入统一类别词表 Head，甚至直接测试无域标 **`Point-MoE W_o`**！

### 11. 相关文献设计依据
- 主体防退化与隔离：`P180 ConD`、`P182 CBC-SLP`、`P169 DA-FSS`；
- 强点云基座与蒸馏：`P159 LitePT`、`P189 CleverDistiller`、`P183 STARS`、`P187 HAS-KD`、`P161 Utonia`、`P165 FastAdapter`；
- 对应、风控与传播：`P168 IAL`、`P153 C-RADIOv4`、`P155 ViT-Up`、`P173 DFormerv2`、`P172 CoRiM`、`P184 PanDA`、`P185 MoBaNet`、`P164 SPCNet`、`P191 D3CTTA (DAPL)`、`P190 GeoID`；
- 多域适应：`P176 Point-MoE`、`P177 MuDDoS`、`P178 SNAP`、`P179 GOOSE ICRA25`。

### 12. 与 DITR 的主要区别
Plan C 在结构上已是对 DITR 的**代际重构**：① 点云不再是配合图像做解码加法的配角，而是经过非坍塌蒸馏增强且逻辑完全独立的 **`LitePT-S` 恒定主角**；② 完全摆脱 6 相机与统一长宽限制，真正支持 $V=0\dots N$ 与无图硬件物理零功耗旁路；③ 把暴力失准的 `0` 填充单线性加和，替换为基于 **反转 `ConD` 零初残差 + `CBC-SLP` 通道隔离 + `CoRiM` 冲突权裁决** 的安全体制。

### 13. 可能的创新点（`潜在研究贡献` —— 须经 Stage 2–6 实证并与 Plan A/B/C-Fast 公平对比，不提前预判定案）
Plan C 围绕主点云恒常可用背景整合以下三项 **`潜在研究贡献`**（均待统一同协议实验裁决有效性，不在实测前认定为最终论文主创新）：
1. **点主导“可控可短路视感协同架构”（`潜在研究贡献`，对应主线 M + Q）**：探索通过反转 `ConD` + `CBC-SLP` 正交私有路由在 3D-2D 分割中兼顾“全模态不掉上限、全缺图物理零算力稳健保底”的可行性与收益边界；
2. **三维距离防泄漏稀疏查询与校准冲突风险融合（`潜在研究贡献`，对应主线 F + A + Q）**：探索在稀疏投影坐标集上引入 3D 距离衰减门（及 3D 反哺 2D 边界抑制）抑制视觉边缘渗漏，再结合前置校准的 Frank-Wolfe 冲突风险最小化发掘分歧区间互补增益；
3. **跨异构视口与大盲区的分箱原型-边界受控传播闭环（`潜在研究贡献`，对应主线 F2 + HET）**：探索在 `LitePT-S` 瓶颈结合边界门保护超点扩散 (`B30`) 与近中远 3 段分箱负边界拒配原型 (`DAPL+τ_rej`)，及极低视觉覆盖率（`<15%`）下的在线残差与离线蒸馏临界相变规律。

### 14. 存在的风险
1. **Stage A -> Stage B 冻结主干时的“融合弹性天花板”约束风险**：如果 Stage A 纯点底座彻底锁死 100% 不微调，在纯平面极其依赖微弱纹理才辨别的特异类（如路面油漆指示字/平镶墙内橱柜）可能受限于 Stage A 解码特征未曾预留多尺度接收余量（*规避预案*：正因 Stage A 已经用 `CleverDistiller 3-MLP` 内化了高秩 DINO 语义方向，且 Stage B 控制残差直接接入**解码多级节点 + 最终轻量融合裁决头**，从而留出充足修正自由度，并立项对照 `全冻结 Stage A` vs `极低 lr=0.05× 解冻解码头`）；
2. **多组件调度复杂性导致代码工程调试成本较高**：必须严格按 Stages 1–4 逐步一个一个组件开关验证加入，严防同时改十个地方却解释不清到底谁涨了分！

### 15. 预计资源开销
- **Stage A 训练**：只有 3D `LitePT-S (12.7M)` + 临时 `3-MLP` 投影（图片提前/异步过冻结 VFM），比传统跑全图解码重训练显存大降（预计 batch=6~8 在 **`8–12 GiB` 级别**！）；
- **Stage B 控制微调**：因 Stage A 主干主体权重锁死无需保留优化器二阶动量及全部中间大激活图，训练显存依然可控（预计单卡 `24GB` 游刃有余）；
- **部署推理开销**：
  - `V = 0`（无图纯雷达）：**`~21 ms / ~2.0 GB VRAM` (`12.7M` 纯 `LitePT-S`)** —— 与原生 `DITR ~76+ ms / 5.6+ GB` 相比大幅瘦身提速！
  - `V >= 1`（满配在线融图）：因省下 PTv3 `67% xCPE` 与采用 `Sparse ViT-Up`，整体单帧 `no-TTA` 延时仍有望显著优于旧 `PTv3 + DINOv2` 体系（具体毫秒值待真机 `GPU 0/1` Stage 4 实测登记）。

### 16. 实验验证方案
Plan C 是 Stage 3–7 的最终系统验证核心：遵循任务书严格步骤，① 先独立训牢与校验 **Stage A (`LitePT-S + CleverDistiller`)** 并测其 `0-cam` 纯点分；② 单变量对比“传统一阶段融合 dropout” vs **Stage B 反转 `ConD` + `CBC-SLP`** 在 6/3/1/0 路表现与 `c_veh` 等敏感类的保底情况；③ 逐项叠加验证 `AMD`、`MCRM`、`CoRiM-FW` 与盲区传播 (`SPCNet / DAPL`) 的独立与互补增量；④ 最后推进 Stage 5（`nuScenes + SemKITTI + Waymo + ScanNet++`）与 Stage 6（`SemanticSTF / nuScenes-C` + 人工降质与 `0/1/3` 掉线 + `ECE` + 实时 TTA/CTTA）。

---

## 四、补充拓展基线：`方案 C-Fast`（室外纯 ViT 同构极速基线 — `VaViT-B + 2D VFM`）

> **立项理由**：任务书明确“允许根据调研结果增加其他更合理的方案”。`P160 VaViT (arXiv:2605.31177v2, Valeo.ai)` 在 2026 年证明**在车载驾驶外景下彻底拔除 `spconv` 与层级 U-Net 的纯非层级 BEV 2D RoPE ViT（仅 `17 ms` 获 `81.3 no-TTA`，快于 LitePT 2.7×、快于 PTv3 3.5×）完全可行！** 当三维端变成扁平 ViT、二维视觉端也是扁平 ViT 时，两模态第一次实现了**架构完全同构（Isomorphic ViT-to-ViT Attention Fusion）**。

- **1–5. 结构、功能与张量流**：`3D 点云 P` -> `4 层 kNN Gated 3D Point Tokenizer`（保留高频局部三维旁路 `Z_local ∈ R^{N × d_loc}`） -> BEV Grid 凝聚为扁平二维 Token 序列 `T_bev ∈ R^{N_bev × d_v}` -> 与经过 `Sparse ViT-Up` 对齐并池化至对应 BEV 网格柱的高分冻结视觉 Token `T_img` 进行**极轻量同构交叉注意力（Isomorphic BEV-to-Image RoPE Cross-Attn，零初始化接入残差门）** -> 经 12 层无层级 `RoPE ViT` 全局推演 -> 回流结合高频直连旁路 `Z_local` 出逐点 logits。
- **6–9. 融合与图像缺失处理**：同承袭 `Plan C` 思想——若 $V=0$ 物理关闭跨视角交叉融合门控，纯 `VaViT-B` 主干以 **`17 ms`** 全速独立运行（训练叠加 `PillarMix+` 混合与 `CleverDistiller` 蒸馏）；有图区高频细节经 `Z_local` 保护不受高层 BEV 粗化抹平。
- **10. 数据集严格适用界限（铁律红线！）**：**严格仅限室外平面路面自动驾驶集 (`nuScenes`, `SemanticKITTI`, `Waymo`, `SemanticSTF`)**！由于 BEV 压缩会在垂向重叠体上产生层间混淆，**绝对禁止将 `Plan C-Fast (VaViT)` 应用于 `ScanNet / ScanNet200 / ScanNet++ / S3DIS` 等多层室内建筑扫描集！**（室内外跨界统一步调仍由 **`Plan C (LitePT-S)`** 扛起）。
- **11–16. 依据、区别、优势、风险与验证**：依据 `P160 VaViT + P153 C-RADIOv4`；区别于 DITR 的地方在于 **零 SparseConv、零 U-Net、100% ViT-ViT 同构**；主要风险是模型参数达 `86M`（重于 `LitePT-S 12.7M`）且在多层立体立交桥/高架垂向极近叠层下须对比测试其 BEV Token 分层表现。直接列为 `STAGE4` 室外极速专用比较臂，用客观速度-精度实测决定是否将其纳为车载端最佳方案之一。

---

## 五、四套自主方案核心工程参数与设计边界 16 维横向总对照

| 对比维度 | 方案 A (`DITR-Plus`) | 方案 B (`D²EF`) | 方案 C (`PCOI-Net`, 主推荐体系) | 方案 C-Fast (`VaViT-CrossViT`) |
| :--- | :--- | :--- | :--- | :--- |
| **定位角色** | 严谨对比及局部机制改造基线（含 `B23/Zbuf` 等 `潜在研究贡献`） | 高全态/对抗冲突交互研究候选 | 图像可选统一主干（跨场景/缺失探索候选） | 室外极速双 ViT 同构专项对比 |
| **2D VFM 主干** | `DINOv3-L(+INSID3)` / `C-RADIOv4` | `C-RADIOv4-SO400M` / `DINOv3` (多层) | `C-RADIOv4` / `DINOv3(+INSID3)` (冻结) | `DINOv3` / `C-RADIOv4` (同构对接) |
| **2D 上采样机制** | `NAF` (`0.66M`, 整图快速) | `Sparse ViT-Up` + 3D 距离防漏门 | `Sparse ViT-Up` (或 `NAF` 轻对照) | `Sparse ViT-Up` -> 柱聚交叉 |
| **3D 核心骨架** | 修 Bug `PTv3` -> `LitePT-S` 对照 | `LitePT-S` (`C-C-C-A-A`, LN) | `LitePT-S` + `FastAdapter` + `MoE/SNAP` | `VaViT-B` (`17ms`, 无 SpConv) |
| **编码期融合与梯度防塌** | 编码无图像；修复解码跳过连接 | **双专家平行解耦 (`stop-grad`+`PSA`)** | **Stage A 非坍塌离线蒸馏；Stage B `ConD` 锁底零初接** | 3D 旁路保留局部 + BEV 同构交叉 |
| **遮挡与冲突处理** | `3×3 Depth-Splat` + `Masked-Mean` | `Depth-Splat` + `DFormerv2门` + **`CoRiM-FW`** | `Depth-Splat` + **`CoRiM-FW`** + `DGFM` + 拒配 | `Depth-Splat` + `CoRiM-FW` |
| **缺失培训机制** | 不强行一阶段降分；可外加 `MMA-LTS` | `PieAug + AMD + MCRM` 辅督 | **`Stage A+B 冻结+0Init` + `AMD + MCRM` + 可选双师 `FSM`** | `PillarMix+` + `ConD` 旁路可控 |
| **$V=0$ 完全无图推断** | 支持物理跳过，但性能仍跌较深 | 仅几何专家兜底（仍有副分支残存） | **100% 彻底物理跳过 2D/融网，`0` 额外算力，稳稳不降！** | 彻底物理旁路直run `VaViT 17ms` |
| **室外大盲区传播机制** | 无专门机构（依靠 `dec3` 残带） | 瓶颈 `0.24M SPCNet` 超点 (`B30` 门) | 蒸馏内化 + 瓶颈 `SPCNet(B30)` + `DAPL` 3段分箱原型 | 全局 12 层无层级 RoPE ViT 自然传播 |
| **可变视角 ($V=0..N$)** | 基础兼容变长（`UnifiedSample`） | 全面支持 `V=0..N` 与异分辨率 | **原生为变长/异分辨率/多数据设计** | 全面支持变长视角（仅室外） |
| **跨室内/室外兼容度** | 兼容全部 8 集（各自独立配适） | 兼容全部 8 集 | **最高（通吃室内外、支持联合混训与零样本迁移）** | **严禁室内多层（ScanNet 等禁用）** |
| **预计可训参数量** | PTv3 `~48M` -> LitePT `~14M` | `~18–22M`（小于原始 PTv3 `46.1M`） | `Stage A 13M / Stage B 副支 ~5-8M` | `~86M`（局部 Tokenizer + ViT） |
| **单帧 `no-TTA` 目标定位（待实证）** | 严谨对称优化对照尺（含局部机制改造） | 全图清晰及对抗强冲突高上限候选 | 全场景通用与缺失兜底候选（待与 A/B/C-Fast 实测角逐） | 室外极端低延时候选（逼近 20ms 级） |
