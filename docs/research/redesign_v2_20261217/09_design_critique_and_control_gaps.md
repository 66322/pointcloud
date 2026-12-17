# 第二阶段重审报告：已有 10 项方案的科研设计批判、控制变量缺陷与对照缺口清单

> **创建日期**：2026-12-17 · **工作分支**：`gemini` · **评审基准提交**：Batch 7（`61ad4d3c66887f8a164f8cc6d24896f3ec3ad693`）  
> **评审原则（遵循第二轮 §3 与 [DEPTH_STANDARD.md](../../DEPTH_STANDARD.md)）**：  
> 1. **禁止为已写代码辩护**：上一轮 10 项方案虽已完成真实底座接线修复，但绝不等于科研逻辑无误或对照完备；本报告专挑**多变量混杂、缺失阴性/等容量对照、边界失效场景、先验失配与结论越界风险**；  
> 2. **区分“已修代码 Bug”与“待审设计修订”**：本报告识别出的所有**改变网络结构、新增对照臂或修改训练协议**的修订建议，均严格登记为 **`待用户确认（Pending User Confirmation）`**，不在本阶段擅自修改已确认机制代码；  
> 3. **证据分级**：沿用 `E1–E6`（项目证据）与 `L0–L4`（文献读级）。

---

## 一、总览：10 项方案核心科研设计隐患与对照缺口速查表

| 方案编号 | 表面主张 | 已识别的核心科研逻辑漏洞 / 控制变量混杂 | 最致命缺失对照组 | 拟议修订处置（待用户确认） |
|---|---|---|---|---|
| **`IMG-FREQ-01`** | 对比编码前/Patch/浅层/编码后/并行旁路 5 个位置的频率引导 | **6 因素同时变动**（位置 × 算子 × 特征源 × 分辨率 × 参数量 × ViT 梯度路径），当前 6 臂只能做“整法系统对比”，不能单独归因给位置或频率 | **`pos_e_nofreq_hires_cnn_ctrl`**（1/4 高分普通 CNN 旁路 + 同 `(r_x,r_y)` + 同深层无分频门控 + 等参数）；纯位置控制组；纯算子控制组；打乱 `(r_x,r_y)` 对照 | 拆分为 4 组独立因子分解表；优先补 `pos_e_nofreq_hires_cnn_ctrl` 与位置 D 算子拆解 |
| **`IMG-FREQ-02`** | 3D 深度阻断 ALPF 在低通前阻断跨边界混合 | ① 稀疏深度空洞引发非对称阻断泄露；② **深度连续但类别不同边界（路面/人行道/地形/路缘石）$|\Delta Z|\approx 0$ 完全失明**；③ 外参偏航 `±1°~±3°` 使深度跳变与 RGB 边界错位 1–2 块反切物体内部；④ 细杆前景 `amin` 阴影遮蔽 | **同分布均值阻断对照**（分离缩小平滑半径效应）+ **外参 `±1°/±3°` 反证评测** + 深度连续异类边界分层统计 | 升级为“外观/语义亲和 + 深度阻断双门”候选修订，并将结论范围收窄至深度跳变边界 |
| **`IMG-FREQ-03`** | 空间频域去模糊残差 + 分频一致性升级历史 M1 | **4 因素捆绑**：50% 模糊暴露 + 3×3 DWConv + ALPF/AHPF 频域分解 + 分频一致性；历史 M1 已证实仅暴露贡献 `+1.083 pp` 而全频一致性抗模糊 `-0.078 pp` | **4 臂单因素拆解**：`1×1 仅暴露` → `3×3 无分频仅暴露` → `3×3+频域仅暴露` → `全频 SmoothL1` vs `分频一致性`；未见退化（运动模糊/暗光）分离 | 强制要求 4 臂完整拆分，严禁将已见高斯模糊增益混报为通用退化鲁棒 |
| **`PT-GEOM-01`** | 连续各向异性 FiLM 调制 + 40 cm PointROPE 区域摘要 | ① `2×2×2` 网格对齐协方差在网格边界截断产生平移非不变性与伪球形退化；② `GeoModLocalBlock` 比 `E` 多出 FiLM 参数容量；③ 若 40 cm 每帧点数 `<1024`（仅 1–2 窗口），“缺跨窗口上下文”动机可能失效 | **等参数零几何/置换几何控制**（`shallow_zero_geom_ctrl`）+ **P0 免费 40 cm 实际窗口数诊断** + `3×3×3` 27 邻域协方差候选 | 先跑 P0 40 cm 窗口统计；增补等参数零几何控制组与 `3×3×3` 邻域协方差修订候选 |
| **`PT-GEOM-02`** | 边界竞争父子反池化 + 纯 GPU 层次边界对比损失 | ① 相对现有 `U` 组输入翻倍（`2C`）且隐宽加宽（48 vs 32），未隔离纯容量红利；② 5 cm 首次体素化丢点无法由 20→10/10→5 cm 恢复；③ 均匀边界对比损失易被 `road`/`sidewalk`/`vegetation` 巨量混合父格主导，稀释小目标梯度 | **等参数非竞争 `U_matched_capacity`**（隐宽 48、无 softmax 竞争）+ 5 cm 格内多类原始点冲突占比诊断 + 前景/类均衡加权边界损失对照 | 补等参数 `U_matched_capacity`；边界损失增加按类逆频/前景加权消融选项 |
| **`PT-GEOM-03`** | 独立紧凑纯点主干 `GeoLitePTNet`（9.2–11.0M） | ① `_simple_serialize` 仅做简单 X-Y-Z 词典序扫描，缺少 PTv3/LitePT 的 **Z-order / Hilbert 空间填充曲线**保邻性，窗口内存在长距空间跳变风险；② 同时改 5 处结构，缺内部纯净 `plain_litept_like` 消融参照 | **Z-order / Hilbert 序列化替换对照** + `GeoLitePTNet` 内部 `plain_litept_like`（去 GeoMod/摘要/竞争）单因素剥离 + 官方 `R01 LitePT-S` 外部标尺 | **高优修订建议**：将 `_simple_serialize` 升级为真实 Z-order/Hilbert 编码后再上机 50 轮 |
| **`ALIGN-CORR-01`** | 完整 4 级 DITR 融合前 5 cm 纯点 Query 区域匹配与拒配 | ① `enc[0]` 5 cm 仅 2 块，感受野仅 ~15–25 cm，**语义贫瘠**难与高层 DINOv2 第 24 层做可靠内容点积；② `nominal_focal_px=530` 硬编码忽略 nuScenes `CAM_BACK`（~340 px）与 `CAM_FRONT`（~532 px）`1.56×` 焦距差；③ `z_3x3_min` 在斜扫路面/墙面上自然深度梯度 `2–5 m` 会把大量无遮挡正常点误判为前景遮挡！④ 缺同保留率简单拒配反证 | **Query 深度消融**（`enc[0]` vs `enc[1]/enc[2]` 纯点回映 5 cm vs 中层 DINO 第 12 层键）+ **真实每相机内参 `fx/fy`** + **同保留率随机/深度阈值拒配离线对照** + **1×1 vs 3×3 / 坡度自适应遮挡判据** | 优先修真实相机 `fx/fy` 与斜坡地面遮挡误判；强制绑定固定保留率拒配对照 |
| **`ALIGN-CORR-02`** | 6.52% 重叠区跨视角可靠性软聚合 | 仅作用于 6.52% 点，参数化 `view_scorer` 是否真能胜过**零参数 `mean`**（历史 `EXP-L1` 已获 `+0.12 pp`、原权重 `+0.16 pp`）尚未设直接对照；视角边缘余量与镜头真实径向畸变不完全等价 | **零参数 `mean` 聚合直接对照**（在相同 `ALIGN-CORR-01c` 之上，对比 `last_valid` vs `unweighted_mean` vs `learned_view_scorer`） | 补零参数 `mean` 臂；严格只在 6.52% 重叠子集内下归因结论 |
| **`FUSE-SPATIAL-01`** | 受保护双路径 3D 空间残差融合（`F-Spatial`） | ① **`arm_pointwise_mlp`（1×1）与 `arm_spatial_strict_cone`（3×3×3 SubMConv）参数量相差 ~3×**，未排除纯参数容量红利；② 联合训练阶段缺同代码同种子 `24549500` 纯点对照（不可借 `28024989` P0 判点头未削弱）；③ `F-Spatial` 仅在 PTv3 验证，未验证 `LitePT-S*` 紧凑底座上的盲区传播悖论 | **`arm_pointwise_matched_params`**（调宽/加深逐点 MLP 使可训练参数与 `F-Spatial-Strict` 严平）+ **`P0_ditr_code_24549500`** 同码同种纯点参照 | 必补等参数逐点臂与同码 `24549500` 纯点参照；Stage 1 冻结点底座优先跑净传播裁决 |
| **`FUSE-QUAL-02`** | 9 维双侧质量门控 `DS-QGate` + AMD | ① **核心语义漏洞**：对称 JS 散度 $\text{JS}(p^{\text{pt}}\|p^{\text{vis}})$ 只能检出“模态分歧”，**不能区分“点错图对（真正互补！）”还是“图错点对（外参漂移/模糊误导！）”**；在未见退化下 `aux_vis_head` 易过自信；② `q_cam` 为手工 Laplacian/亮度统计，缺 `UP-Fuse` 自监督特征不稳定性；③ 当前 AMD 仅做帧/相机级丢弃与矩形模糊，未覆盖 `PanDA` 边界+实例局部非对称丢弃；④ 缺 2×2 因子分解（结构 × AMD） | **冲突区双象限拆解**（`点错图对` 门值应高 vs `点对图错` 门值应低）+ **线索三消融**（去 `q_cam` / 去 `q_xmodal` / 去 `q_lidar`）+ **2×2 矩阵**（`F-Spatial-Strict`/`DS-QGate` × `无AMD`/`有AMD`） | 补 2×2 矩阵与三组线索消融；评估引入 `UP-Fuse` 式微扰特征不稳定性替代/补充手工 `q_cam` |

---

## 二、逐方向深度科学批判与缺失控制变量拆解

### 方向一：图像频率引导（`IMG-FREQ-01 / 02 / 03`）

#### 2.1 `IMG-FREQ-01`：必须把“整法比较”与“单因素位置/算子/高分旁路效应”彻底切开

第一轮在 `frequency_guidance_positions/models.py` 中实现了 6 臂（`ctrl` + 位置 A/B/C/D/E）。逐行审视其实际计算图后，暴露出一个严重的**实验归因陷阱**：

| 变体 | 介入位置 | 频域算子 | 特征来源 | 特征空间尺度 | 穿过 24 层 ViT 梯度？ | 附加几何/空间输入 | 大致可训练参数量 |
|---|---|---|---|---|---|---|---:|
| `ctrl_equal_capacity_nofreq` | 编码后 (D) | 无分频 | DINO 12/18/24 层 | `27×48` | 否 | 无 | ~271k |
| `pos_a_pre_input_wavelet` | 编码前 (A) | 1 级 Haar DWT/IDWT | 原始 RGB | `378×672` | **是** | 无 | **~7k** |
| `pos_b_patch_embed_evp` | Patch 后 (B) | rFFT 径向高通 + 2 级 Haar | 原始 RGB | `27×48`（源自 `378×672`） | **是** | 无 | ~204k |
| `pos_c_shallow_vit_adapter` | 浅中层 (C: blk 2/5/11) | 3×3 内容自适应 ALPF/AHPF | ViT 中间层 token | `27×48` | **是**（自 blk 2） | 无 | ~325k |
| `pos_d_post_alpf_ahpf` | 编码后 (D) | 3×3 内容自适应 ALPF/AHPF + 偏移 | DINO 12/18/24 层 | `27×48` | 否 | 亚像素偏移 | ~285k |
| `pos_e_parallel_hires_wavelet_fusion` | 编码前旁路 + 编码后融合 (E) | 2 级 Haar DWT + 编码后 ALPF/AHPF | **原始 RGB + DINO 12/18/24** | **`95×168` + `27×48`** | 否 | **块内相对坐标 `(r_x, r_y)`** | ~315k |

**四大不可回避的方法学批判**：

1. **当前 6 臂不能证明“编码前频率优于编码后”**：
   - 若实测 `pos_e > pos_d`，由于 `pos_e` 额外获得了 **1/4 分辨率（`95×168`）原始 RGB 旁路**与**块内连续坐标 `(r_x, r_y)`**，这完全可能是“高分辨率 RGB 旁路 + 块内坐标”的红利，与“Haar 小波频率分解”毫无关系！
   - 若实测 `pos_a < pos_d`，由于 `pos_a` 可训练参数仅 ~7k（不到 `pos_d` 的 1/40）且梯度须穿越 24 层冻结 ViT-L，不能因此断言“编码前位置不如编码后”，而可能是容量不足或冻结 ViT 梯度衰减所致！
   - 若实测 `pos_b > pos_c`，前者同时用 rFFT+Haar 且从原图切块前提取，后者用 ALPF 且在切块后提取，无法区分是“切块前提取”还是“rFFT+Haar 算子”起作用！
2. **因此必须建立四张严格独立的对照表（对应第二轮 §3 要求）**：
   - **比较表 1（整法系统比较 — 现有 6 臂）**：结论**严格限定**为“五种代表性完整频率介入范式（输入调制 / EVP 提示 / 浅层适配 / 编码后自适应滤波 / 并行高分小波融合）在各自自然设计下的端到端性能、显存与吞吐对比”，**禁止**跨臂单独归因给位置或算子。
   - **比较表 2（纯高分旁路剥离 — 最优先增补控制组，待确认）**：在位置 E 上增设三臂严格同参数量、同 `95×168` 分辨率对照：
     - `pos_e_nofreq_hires_cnn_ctrl`：把 `ParallelWaveletDetailStem` 的 2 级 Haar DWT 替换为**等参数量普通 2 次 stride-2 `3×3` Conv RGB 旁路**（即与原 `rgb_feature_variants` 的 `intra_patch_rgb` 同源），深层分支换为 `ctrl_equal_capacity_nofreq`（无 ALPF/AHPF），**保留相同 `(r_x, r_y)` 与语义门控**；
     - `pos_e_hires_wavelet_shuffled_subxy`：保留小波旁路但将块内坐标 `(r_x, r_y)` 随机置换（检验块内几何坐标本身是否贡献主要增益）；
     - `pos_e_hires_wavelet_only_no_post_alpf`：保留编码前小波旁路但深层去掉 ALPF/AHPF（拆开“编码前小波旁路”与“编码后 ALPF”两项贡献）。
   - **比较表 3（纯算子比较 — 固定位置 D，同 12/18/24 槽位、同 64 瓶颈、同零初始化，待确认）**：
     - `D0_nofreq`（`ctrl_equal_capacity_nofreq`）vs `D1_static_avg`（静态 3×3 `avg_pool2d`）vs `D2_haar_dwt`（1 级 Haar 低/高频通道重加权）vs `D3_rfft_radial`（2D rFFT 径向带通）vs `D4_alpf_no_offset`（内容自适应 ALPF/AHPF 无偏移）vs `D5_alpf_with_offset`（现 `pos_d`）。由此单独分离“频率分解算子”与“偏移重采样”的净效应。
   - **比较表 4（纯位置比较 — 尽量固定同一算子族与匹配容量，待确认）**：
     - 在 ViT 内部比较 `pos_c_shallow (blocks 2,5,11)` vs `pos_c_deep (blocks 14,18,22)`（相同 `ALPF` 适配器、相同参数量、相同 ViT 冻结策略，纯粹检验“浅层截留 vs 深层修补”！）；
     - 在编码前 vs Patch 后比较等容量 `pos_a_matched_capacity`（扩宽至 ~64 通道，匹配 `pos_b` 参数量）与 `pos_b_dwt_only`（去掉 rFFT 只留与 A 相同的 Haar DWT），真正剥离“改像素输入 vs 改 Patch Token”的差异。

#### 2.2 `IMG-FREQ-02`：深度边界阻断 ALPF 的四大物理失效场景

审视 `ditr_hook.py` 与 `operators.py` 中的公式：
$$b_{ij}^{\text{depth}} = -\lambda_{\text{geo}} \cdot \mathbb{I}(V_i \land V_j) \cdot \text{clamp}\!\left(\frac{|Z_i - Z_j|}{\tau_0 + \tau_1 \min(Z_i, Z_j)},\; 0,\; 4\right),\quad \tau_0=0.6\text{ m},\; \tau_1=0.04$$

必须直面四个真实物理失效条件：

1. **深度连续但类别不同的语义边界（最本质理论局限）**：
   - 在自动驾驶场景中，大量关键语义边界**并不存在显著深度跳变**：例如 `driveable_surface` 与 `sidewalk`（路缘石高差仅 `0.10–0.18 m < τ_0=0.6 m`）、`driveable_surface` 与 `other_flat`、`sidewalk` 与 `terrain`、车辆轮胎与路面接触线、墙体与贴墙标识牌/柱基。在这些位置 $|Z_i - Z_j| \approx 0 \Rightarrow b_{ij}^{\text{depth}} \approx 0$，深度阻断模块**退化为纯内容核且完全无法额外保护此类边界**。
   - **科研收窄与修订建议（待确认）**：① 评测中必须将“语义边界”显式拆分为**深度跳变边界（$|\Delta Z| > \tau_0 + \tau_1 Z$）**与**深度连续异类边界（$|\Delta Z| \le \tau_0 + \tau_1 Z$ 但真值类别不同）**两个子集分别汇报，不得把深度跳变区增益笼统称为“全面边界恢复”；② 候选修订可引入**高分 RGB 颜色/边缘不连续偏置 $b_{ij}^{\text{rgb}}$** 仅在深度连续处补位（需对比以防引入路面阴影/斑马线伪边界）。
2. **稀疏 LiDAR 深度空洞引发的“非对称阻断泄露”**：
   - 在 `27×48` 网格中，图像上半部与近距盲区常无 LiDAR 投影（`V_j=0`）；在 2× 上采样 `54×96` 网格（`parallel_wavelet_depth_barrier`）下，空洞格比例将超过 50%！由于设计规定无深度时 $b_{ij}^{\text{depth}}=0$，当一个前景物体边缘格有深度（$V_i=1$）而相邻背景格恰好无激光回波（$V_j=0$）时，跨界权重反而得不到抑制，导致**高分辨率 2× 网格下深度阻断反而变稀疏、变失效**。
   - **诊断与修订建议（待确认）**：记录 `27×48` 与 `54×96` 下的**有效深度对比例 $\mathbb{E}[V_i \land V_j]$**；若 `54×96` 有效对比例 `<25%`，应先在 `27×48` 计算阻断核或对深度图做 1 格膨胀可见性提示（单独标记膨胀格不确定度）。
3. **薄前景物体最近深度 `amin` 产生的阴影误阻断**：
   - 细交通锥、护栏或电线杆只占一个 `14×14` patch 的 10% 面积，但 `scatter_reduce(amin)` 会把整个 patch 的深度设为前景近深度 $Z_{\text{near}}$，导致落入同 patch 或邻 patch 的真实背景点在低通聚合时被错误阻断（不能与周围同类背景平滑）。
4. **外参偏航（`±1° ~ ±3°`）下深度边界与 RGB 边界的空间错位反噬**：
   - 若标定偏航 `3°`（约 `27 px ≈ 2 tokens`），LiDAR 深度跳变线会整体横向偏移 2 个 token，落到真实物体（如公交车车身或背景墙）内部！此时 `depth_barrier` 会**强行把均匀物体内部切开、却放行真正的 RGB 物体边界**。
   - **必补反证实验与控制组（待确认）**：① 在 `ditr_evaluate.py` 中对 `depth_barrier_alpf` 与 `content_alpf` 增加 `yaw_p1 / yaw_m1 / yaw_p3 / yaw_m3` 压力反证（若偏航下 `depth_barrier` 掉点显著大于 `content_alpf`，说明深度阻断强依赖精确标定，必须置于 `ALIGN-CORR-01` 纠偏之后或受外参可靠性门控！）；② 参照 `FOUR_BRANCH_RESEARCH.md` §16，补入 **`mean_barrier_alpf`（每帧取 $b^{\text{depth}}$ 的空间均值作均匀偏置）** 对照，排除“仅仅因为降低了周围 8 邻域总权重（锐化中心像素）”而带来的表观增益！

#### 2.3 `IMG-FREQ-03`：必须拆开四因素，且区分“已见退化”与“未见退化”

历史 `M1`（`docs/RESEARCH_PLAN.md` §23.4 & `docs/PROJECT_CONTEXT.md` §12.1）给出了极珍贵的反直觉实测：
- 仅加模糊暴露：clean `82.650 → 82.477 (-0.172)`，blur `78.959 → 79.869 (+0.911)`，**抗模糊净增量 `+1.083 pp`（95% CI `[+0.760, +1.520]`）**；
- 再加全频一致性：clean `82.477 → 82.801 (+0.324)`，blur `79.869 → 80.114 (+0.245)`，**额外抗模糊净增量 `-0.078 pp`（CI `[-0.326, +0.115]`，未证额外抗模糊）**！

而 Round 1 的 `IMG-FREQ-03` 把 **① 50% 模糊暴露 + ② 3×3 DWConv + ③ ALPF/AHPF 频率分解 + ④ 分频一致性损失** 四个因素打包在单个模式 `spatial_freq_deblur` 里！如果不拆分，即使它跑赢 M1 原图组，也完全无法判断是哪一项在起作用。

**待用户确认的 5 臂单因素拆分矩阵**：
1. `deblur_ctrl_exposed_1x1`：50% 模糊暴露 + 原 M1 1×1 `TokenResidual`（无一致性）；
2. `deblur_exposed_3x3_nofreq`：50% 模糊暴露 + 等容量 `3×3 DWConv` 残差（无频率分解、无一致性）→ **剥离空间去模糊感受野**；
3. `deblur_exposed_3x3_freq`：50% 模糊暴露 + `SpatialFreqTokenResidual`（无一致性）→ **剥离频率分解算子**；
4. `deblur_3x3_freq_naive_l1`：同上 + 全频 `0.30 * SmoothL1(y_blur, y_clean.detach())` → **作为一致性损失基线**；
5. `deblur_3x3_freq_band_cons`：同上 + `0.15 * LPF_SmoothL1 + 0.15 * HPF_SmoothL1`（现 `IMG-FREQ-03`）→ **严格检验“分频一致性是否优于全频一致性（防低频化坍塌）”**。

评测端必须把**已见退化（训练同分布中央高斯模糊）**与**未见退化（水平运动模糊 `motion_blur`、暗光 `dark`）**严格分表报告！

---

### 方向二：点云局部几何、编解码与独立骨干（`PT-GEOM-01 / 02 / 03`）

#### 2.4 `PT-GEOM-01`：网格对齐协方差截断、容量控制与 40 cm 窗口动机核验

1. **`2×2×2` 网格对齐协方差的平移非不变性与边界截断（`geometry_ops.py:compute_local_anisotropy`）**：
   - 当前实现通过 `cell = torch.div(grid_coord, 2, rounding_mode="floor")` 将点划分进互不重叠的 `10 cm`（stage0）/`20 cm`（stage1）网格并逐格求 3×3 协方差。
   - **几何漏洞**：该划分对平移高度敏感——一根直径 5 cm 的交通锥或自行车车架若恰好横跨偶数体素边界，会被硬切进 2–4 个不同格，每格仅剩 1–2 个点，导致特征值退化为 $(\lambda_1,\lambda_2,\lambda_3)\approx(0,0,0)$、各向异性不变量塌缩为无信息的常量 $(L,P,S)=(0,0,1)$！
   - **诊断与竞争修订（待确认）**：① 在 `geom_diagnostics.jsonl` 新增记录 **`degenerate_cov_cell_ratio`（点数 `<3` 的退化格占比）**，特别是 `bicycle`/`traffic_cone`/`pedestrian` 与 `≥40 m` 稀疏点的退化率；② 候选修订：采用**交错双网格平均（`grid // 2` 与 `(grid + 1) // 2` 各算一次协方差后按有效点数加权平均）**或直接复用 `SubMConv3d` 的 **`3×3×3` 27 邻域索引**计算以中心点为锚的平移不变协方差！
2. **`GeoModLocalBlock` 缺少等参数无几何控制组**：
   - 相对现有 `E`（`LocalConvolutionBlock`），`GeoModLocalBlock` 多出了 `geom_mlp: 9 → 32 → 2C` 的 FiLM 仿射分支（虽然参数增量小，但引入了额外通道缩放自由度）。应补设 **`shallow_zero_geom_ctrl`**（相同 `geom_mlp` 与残差，但输入 9D 几何改为固定零或同帧随机置换的 9D 几何）以证伪“单纯多一层通道仿射门控”的替代解释。
3. **40 cm `PointROPERegionAttention` 的物理动机前置核验**：
   - 如 `EXPERIMENT_PROPOSALS.md` §1（12-15 修订）指出，必须先对 P0 统计真实 nuScenes 40 cm 层每帧点数与序列化窗口数（`patch_size=1024`）。若 nuScenes 40 cm 层平均点数本就 `<1024`（全帧仅 1 个窗口），则 PTv3 自身的 `SerializedAttention` 在 40 cm 已近似全局注意力，此时 `PointROPERegionAttention` 提供的并非“跨窗口长程通信”，而是“多尺度 1.6 m 超体素平滑”。这会直接改写论文的机制解释与诊断重点！

#### 2.5 `PT-GEOM-02`：竞争解码的容量控制、5 cm 丢点上限与混合父格类不平衡

1. **缺失等参数非竞争对照 `U_matched_capacity`**：
   - 现有 `U`（`parent_child_decoder`）输入为 `[f - mean_f, dp, dr, log(cnt)]`（宽度 `C+5`）、隐宽 `32`；而 `BoundaryCompetitiveUnpoolHead` 输入为 `[f - mean_f, f - m_comp, dp, dr, log(cnt)]`（宽度 `2C+5`）、隐宽 `48`，且多一个 `saliency_mlp`（`C+5 → 24 → 1`）。必须增加 **`U_matched_capacity`**（去掉竞争聚焦向量 `f - m_comp`，把隐宽调至使总参数量与 `PT-GEOM-02` 严格相等），否则无法把收益归因于“竞争显著性机制”。
2. **5 cm 首次体素化丢点上限**：
   - 任何 20→10 与 10→5 cm 解码器都只能作用于经过 5 cm `GridSample` 保留下来的代表点；对于同一 5 cm 体素内混入多类原始点的情况（例如薄车把与地面/植被），代表点本身已丢掉了其他原始点。需在评测中联动 `raw_point_head` 统计 5 cm 格内多类冲突占比，明确划定 `PT-GEOM-02` 的可改善上界。
3. **`gpu_multiscale_boundary_loss` 的大类边界主导风险**：
   - 混合父格（同一父格含 `≥2` 有效类别）中，`driveable_surface–sidewalk`、`vegetation–manmade` 占绝大多数，而 `bicycle`/`traffic_cone` 混合父格数量小两个数量级。当前均匀按点平均（`total_loss = (pull + push).mean()`）可能主要在拉大静态大类边界，对真正痛点薄结构推力有限。建议待用户确认后增设**按类逆频/前景加权边界对比损失消融臂**。

#### 2.6 `PT-GEOM-03`（`GeoLitePTNet`）：序列化曲线短板与内部纯消融缺口

1. **核心架构短板 — `_simple_serialize` 缺乏空间填充曲线保邻性（`standalone_geolitept.py:34-46`）**：
   - 当前 `_simple_serialize` 仅使用词典序 `x * stride^2 + y * stride + z`（与 `z, y, x` 交替），在三维空间中沿 X 轴换行时会产生**数十米的非局部跳变**，严重劣化固定 64-token 窗口内的 3D 空间局部性！而正统 PTv3 与 CVPR 2026 `LitePT-S` 均采用 **Z-order（Morton 码位交错）+ Hilbert 空间填充曲线**保证绝大多数相邻 token 在 3D 欧氏空间紧邻。
   - **高优待审修订**：在启动任何 50 轮服务器训练前，强烈建议将 `_simple_serialize` 升级为**纯 PyTorch 位交错 3D Morton (Z-order) + 移位 Z-order**（~20 行零外部依赖位运算代码，或直接调用 Pointcept 原生 `encode(grid_coord, batch, order="z"/"hilbert")`），避免因简化序列化拖垮整个 `GeoLitePTNet` 的真实上限！
2. **缺失内部单因素基线 `plain_litept_like`**：
   - `GeoLitePTNet` 相对 `LitePT-S` 同时改了 4 处（输入 9D 几何 + 浅层 `GeoModLocalBlock` + 40 cm 区域摘要 + `BoundaryCompetitiveUnpool`）。必须在同套代码内保留开关配置 `plain_litept_like`（关闭 9D 几何调制、关闭区域摘要、关闭竞争解码，仅留纯 `SubMConv3d` + `PointROPE` 窗口注意力），才能回答“GeoLitePTNet 相比 LitePT-S 同构基线的净增益来自哪里”。

---

### 方向三：跨模态对应与多视角聚合（`ALIGN-CORR-01 / 02`）

#### 2.7 `ALIGN-CORR-01`：浅层 Query 语义贫瘠、相机内参硬编码与斜坡地面误判遮挡

1. **`enc[0]` 5 cm 纯点 Query 的语义贫瘠风险（核心科学质疑！）**：
   - 为避免循环依赖，`correspondence.py` 取 `embedding + enc[0]`（仅经过 2 个 5 cm 浅层块，名义局部感受野仅 ~15–25 cm）作为 32 维 Query $\mathbf{q}_i$，与冻结 DINOv2-L 第 24 层（高度抽象的物体/场景语义）做内容点积 $\mathbf{q}_i^\top \mathbf{k}_{ik} / \sqrt{32}$。
   - **风险分析**：15–25 cm 的纯几何局部块几乎无法区分“平坦路面”与“公交车光滑侧面”或“人行道”与“低矮花坛”。当 Query 缺乏物体语义而 Key 是高层语义时，内容打分 $s_{ik}^{\text{content}}$ 在正常与偏移下的判别力可能很弱，导致匹配几乎全靠中心偏置 `+3.0` 与几何深度偏置支撑！
   - **两条竞争替代设计（待用户确认）**：
     - **替代方案 A（更深纯点语义 Query — 零循环依赖！）**：由于 `enc[0..4]` 在 DITR 中完全不消耗 `image_feat`（`enc` 仅用 `SerializedPooling` 向下透传 `image_feat` 供 `dec` 使用！），**纯点编码器一直走到 `enc[2]`（20 cm）甚至 `enc[4]`（80 cm）都不存在任何循环依赖**！可以先跑完 `enc[0..2]`（纯点语义感受野扩大 4–8×），把 `enc[2]` 特征沿 `pooling_inverse` 广播回 5 cm 与 `enc[0]` 拼接作 Query，**再在 5 cm 完成 `PreFusionRegionalMatcher` 赋值并一次性向 `enc[1..4]` 掩码池化，依然 100% 保留完整 4 级 DITR 解码融合**！这是一个极其干净的零循环依赖结构升级！
     - **替代方案 B（中层视觉特征作匹配键）**：保持 `enc[0]` 局部几何 Query，但匹配键 $K$ 改用 DINOv2 第 12 层（含更强局部外观/边缘结构）预测候选权重 $w_{ik}$，权重再施加于第 24 层 Value $\mathbf{v}_{ik}$！
2. **硬编码 `nominal_focal_px = 530.0` 与 nuScenes 多相机真实内参失配**：
   - nuScenes 6 路相机并非同焦距：`CAM_FRONT` / `CAM_FRONT_LEFT` / `CAM_FRONT_RIGHT` / `CAM_BACK_LEFT` / `CAM_BACK_RIGHT` 原始焦距约 `1266 px`（缩至 `378×672` 后约 `532 px`），而 **`CAM_BACK` 广角镜头原始焦距仅约 `809 px`（缩至 `378×672` 后仅约 `340 px`）**！
   - 硬编码 `530.0` 会在 `CAM_BACK` 上把物理米制偏移 `metric_dilation_m / depth * focal` 高估 **1.56×**；更严谨的做法是在数据流透传每相机缩放后真实 `fx`（`[B, V]` 张量），待确认后升级接口。
3. **`z_3x3_min` 遮挡判据在斜扫路面与墙面上的系统性误判（高危几何漏洞！）**：
   - `correspondence.py` 中 `occ_diff = (z_i - z_3x3_min) / (0.30 + 0.01 * z_i)`。考虑一辆车前 25 m 处的**完全无遮挡水平路面**：相机高约 1.5 m，俯视向下，相邻 14 px 垂直像素（1 个 patch）对应的水平地面深度跨度很容易达到 **`3–6 m`**！此时 `0.30 + 0.01 × 25 = 0.55 m`，`(z_i - z_3x3_min) / 0.55` 高达 `5.5 → clamp=4.0`！
   - **后果**：大量 100% 无遮挡的正常路面、人行道和斜视角墙面点会被几何特征 $\delta^{\text{occ}}$ 标记为“严重前景遮挡”，可能诱使 Null-Class 拒配槽无差别压低路面/墙面视觉权重，或迫使 `MLP_geom` 学会忽略 $\delta^{\text{occ}}$！
   - **诊断与修订建议（待确认）**：① 在 `correspondence_diagnostics.jsonl` 分层输出**前景物体（`pedestrian/bicycle/car`）vs 地面/静态大面（`driveable_surface/sidewalk/manmade`）的 $\delta^{\text{occ}}$ 均值与拒配率**；② 将 3×3 最小深度拆为 **同格 1×1 深度差 $z_i - Z_{\text{cell}}$**（同一 14×14 patch 内真正的前后层遮挡竞争！）与 **3×3 水平左右邻格深度差**（避免垂直俯仰地面斜率干扰！）。
4. **缺失“固定保留率”反证对照 & `ALIGN-CORR-02` 缺失零参数 `mean` 对照**：
   - 若 `ALIGN-CORR-01c`（带 Null-Class 拒配）在 `±3°` 优于 `ALIGN-CORR-01b`，必须在离线评测中取与 `ALIGN-CORR-01c` **完全相同的保留率**，对比“随机按同比例拒配”与“纯深度差阈值按同比例拒配”，排除“仅仅因为少用了一些错位图像而被动提分”的假象。
   - `ALIGN-CORR-02` 的可学习 `view_scorer` 必须与同底座下**零参数 `unweighted_mean`（6.52% 重叠区等权均值）**直接对照（因为历史 `EXP-L1` 已显示零参数 `mean` 稳定 `+0.12~+0.16 pp`），且归因结论严格限定在 6.52% 重叠子集内。

---

### 方向四：受保护 3D 空间融合与双侧质量鲁棒（`FUSE-SPATIAL-01` & `FUSE-QUAL-02`）

#### 2.8 `FUSE-SPATIAL-01`：3× 参数量失配与联合训练纯点参照缺口

1. **最突出控制变量漏洞 — `arm_pointwise_mlp` 与 `arm_spatial_strict_cone` 参数量不匹配**：
   - 在 `spatial_fusion.py` 中，`arm_pointwise_mlp` 使用 `Linear(width, width)`（`64×64 = 4,096` 参），而 `arm_spatial_strict_cone` 使用 `3×3×3 SubMConv3d(width, width)`（`27 × 64 × 64 = 110,592` 参），单层参数量相差 **27 倍**（模块总参数量差约 **3×–4×**）！
   - 按 [RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md](../../audits/RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md) 的严格要求，若直接比较现有 `arm_pointwise_mlp` 与 `arm_spatial_strict_cone`，无法排除额外 3× 参数容量本身带来的分类头表达力提升！
   - **必补控制组（待用户确认）**：新增 **`arm_pointwise_matched_params`**（通过将逐点路径扩宽为 `width → 4*width → width` 瓶颈或堆叠等参数逐点残差块，使总可训练参数量与 `arm_spatial_strict_cone` 误差 `< 2%`，且零 3D 跨点读取）。只有 `F-Spatial-Strict > arm_pointwise_matched_params`，才能严密宣称“3D 空间邻域传播”成立！
2. **联合训练阶段缺少同实现同种子 `24549500` 纯点参照**：
   - 如 `EXPERIMENT_PROPOSALS.md` §6.2 指出，阶段二（联合微调点骨干）中，即使 `F-Spatial-Strict` 满足 0-cam 逐位等于 `point_head` 且锥外 0 改动，**也绝不能由此证明联合训练没有削弱点骨干的独立能力**！历史 P0 使用的是 PTv3 独立代码 + 种子 `28024989`，不能与 DITR 代码 + 种子 `24549500` 的 `point_head` 直接做归因相减。必须把 **`P0_ditr_code_24549500`**（同 `_ditr_base` 代码关闭视觉分支、同 `24549500` 种子、同批量与卡数 50 轮）列为联合训练阶段的强制配对参照。
3. **单一底座验证局限（未检验 `LitePT-S*` 盲区传播悖论）**：
   - `FUSE-SPATIAL-01` 目前只挂接在 PTv3（46.1M，4 级有块解码器）上；而 `docs/literature/RESEARCH_SYNTHESIS.md` 开放问题 O-A 指出，在新一代轻量底座 `LitePT-S`（12.7M，无解码块）上“纯点最优无块解码器 vs 多模态盲区空间传播”的矛盾更为尖锐。因此需将 `F-Spatial` 向 `LitePT-S / GeoLitePTNet` 迁移列为独立扩展候选（见第四阶段库）。

#### 2.9 `FUSE-QUAL-02`（`DS-QGate`）：JS 散度的方向性盲区、手工质量线索局限与 2×2 因子缺口

1. **最核心科研逻辑漏洞 — 对称 JS 散度无法区分“谁对谁错”**：
   - `quality.py` 用对称散度 $\text{JS}(\mathbf{p}_i^{\text{pt}} \| \mathbf{p}_i^{\text{vis}})$ 衡量跨模态冲突。考虑两种截然相反的真实场景：
     - **情形 1（真正高价值互补 — 必须放大门控 $g_i \to 1$！）**：25 m 处一辆 `bicycle` 或 `construction_vehicle`，纯点云把它误判为 `vegetation`/`truck`（高置信错），而清晰 RGB 图像准确识别出 `bicycle`/`construction_vehicle` → **此时 $\text{JS}(\mathbf{p}^{\text{pt}} \| \mathbf{p}^{\text{vis}})$ 极高**！
     - **情形 2（外参漂移或视觉误导 — 必须关闭门控 $g_i \to 0$！）**：外参偏航 `±3°` 导致前景行人点投到了清晰路面像素，纯点云正确判为 `pedestrian`，而 `aux_vis_head` 高置信输出 `driveable_surface` → **此时 $\text{JS}(\mathbf{p}^{\text{pt}} \| \mathbf{p}^{\text{vis}})$ 同样极高**！
   - **本质诊断**：仅凭对称 JS 散度，两种情形在数值上完全不可区分！而且在情形 2（外参偏航）下，`q_cam`（图像锐度/亮度）也是高的！若网络缺乏区分两者的证据（例如 3D 局部空间一致性、跨邻点 JS 空间聚集度或几何深度遮挡信号），训练于 clean 的 `DS-QGate` 要么学会“高 JS 时放大门控”（导致偏航时放行错配），要么学会“高 JS 时压低门控”（导致 clean 下压死最宝贵的长尾视觉纠错！）！
   - **必补诊断与结构改进（待用户确认）**：
     - 诊断必看 **四象限门值审计**：在 `fusion_diagnostics.jsonl` 与评测中，按真值事后将所有有效点分为 `① 点对图对`、`② 点错图对（真互补！）`、`③ 点对图错（视觉毒药！）`、`④ 双错` 四象限，检查 `DS-QGate` 是否真能在象限 ② 给出高门值而在象限 ③ 给出低门值！
     - 候选结构升级：引入**跨模态冲突消歧线索**——如 `ALIGN-CORR-01` 的前景遮挡深度差 $\delta^{\text{occ}}$、相邻 3D 点的视觉特征空间一致性（外参漂移时物体边界处视觉类别突变与 3D 几何不连续错位）以及 `UP-Fuse` 式微扰特征不稳定性 $\sigma_{\text{cam}}$！
2. **手工外观统计（Laplacian 锐度/亮度/对比度）对语义 OOD 与镜头局部退化覆盖不足**：
   - 夜间强车灯眩光、镜头局部水渍/泥点、雾霾低对比或未见雨雪反射可能仍保留较高高频梯度（高 Laplacian），导致手工 `q_cam` 失效。需与 `UP-Fuse`（RSS 2026）基于特征扰动不稳定性的自监督不确定性估计做竞争比较。
3. **缺少完整的 2×2 因子分解与三线索消融**：
   - 当前配置仅设了 `arm_spatial_strict_cone`（无 AMD）与 `arm_dual_quality_amd`（有 AMD），若不补齐 **`2×2` 因子矩阵**（`{F-Spatial-Strict, DS-QGate}` × `{无 AMD, 同 AMD}`），就会把 AMD 数据增强的鲁棒性红利错误记给 `DS-QGate` 门控结构！同时需对 9 维质量线索做留一消融（`w/o q_cam` / `w/o q_xmodal` / `w/o q_lidar`）。
4. **AMD 粒度差异说明**：
   - 必须如实记录：当前 `quality.py` 实现的 AMD 是**相机级丢弃 + 局部矩形模糊/暗光增强**，与 `PanDA`（CVPR 2026）原文的“源域单向边界 + 实例局部特征丢弃（保留 3D 坐标）”在粒度上不同，不可混称为 `PanDA` 复现。

---

## 三、待用户确认的重大设计/对照修订汇总清单（审批前不改动已有科研代码）

> 按 `AGENTS.md` §1 与第二轮 §2/§7，以下 10 项涉及新增控制组、算子替换或协议修订，汇总提交用户确认后再决定实施批次：

| 修订编号 | 归属方案 | 拟议修订内容 | 解决的控制/科学缺陷 | 优先级 |
|---|---|---|---|---|
| `REV-IMG-01` | `IMG-FREQ-01` | 新增 **`pos_e_nofreq_hires_cnn_ctrl`**（1/4 高分普通 CNN + 同 `(r_x,r_y)` + 无分频门控 + 等参数）与位置 D 算子拆解臂 | 根治位置 E “高分旁路+坐标 vs 小波频率”混杂 | **P0 必补** |
| `REV-IMG-02` | `IMG-FREQ-02` | 增设 `mean_barrier_alpf` 对照、`yaw ±1°/±3°` 反证评测，并分层统计“深度跳变边界 vs 深度连续异类边界” | 防止把平滑半径缩小误当深度阻断，暴露连续深度边界盲区与偏航反噬 | **P0 必补** |
| `REV-IMG-03` | `IMG-FREQ-03` | 拆为 5 臂单因素（1×1 仅暴露 → 3×3 无分频 → 3×3+频域 → 全频 L1 → 分频一致性）并单列未见运动模糊/暗光 | 根治 4 因素捆绑与历史 M1 归因重演 | **P0 必补** |
| `REV-PT-01` | `PT-GEOM-01` | 增补等参数零几何/置换几何控制组；先跑 P0 40 cm 窗口数诊断；评估交错双网格或 `3×3×3` 邻域协方差替代 `2×2×2` 硬分格 | 消除容量混杂与网格边界协方差截断退化 | **P1 建议** |
| `REV-PT-02` | `PT-GEOM-02` | 增补等参数 `U_matched_capacity`（隐宽 48 非竞争）；边界损失增加前景/类均衡加权选项 | 排除容量红利与大类静态边界主导 | **P1 建议** |
| `REV-PT-03` | `PT-GEOM-03` | 将 `GeoLitePTNet` 的 `_simple_serialize` 升级为 **3D Z-order / Hilbert 空间填充曲线**，并增加内部 `plain_litept_like` 开关基线 | 消除词典序扫描窗口长距跳变架构短板，支持内部消融 | **P0 必补（上机前）** |
| `REV-AL-01` | `ALIGN-CORR-01` | 读取每相机真实缩放焦距 `fx`（替换硬编码 `530.0`）；将 `z_3x3_min` 拆为 `1×1 同格深度差 + 水平邻格差` 以消除斜扫路面误判；增补 `enc[2]→5cm` 深层纯点 Query 竞争臂与同保留率拒配对照 | 根治 `CAM_BACK` 1.56× 偏估、斜坡路面大面积误判遮挡与 5 cm Query 语义贫瘠 | **P0 必补** |
| `REV-AL-02` | `ALIGN-CORR-02` | 在 6.52% 重叠区增加零参数 `unweighted_mean` 聚合直接对照 | 验证参数化 `view_scorer` 是否真胜过无参均值 | **P1 建议** |
| `REV-FU-01` | `FUSE-SPATIAL-01` | 新增 **`arm_pointwise_matched_params`**（匹配 `F-Spatial-Strict` 3×3×3 参数量）及阶段二同码同种 **`P0_ditr_code_24549500`** 纯点参照 | 消除 3× 参数容量混杂与跨种子点头评估混淆 | **P0 必补** |
| `REV-FU-02` | `FUSE-QUAL-02` | 补齐 `{F-Spatial-Strict, DS-QGate} × {无 AMD, 有 AMD}` 2×2 矩阵 + 9D 线索留一消融 + 四象限（点错图对 vs 点对图错）门值审计；评估引入 `UP-Fuse` 式自监督不确定性 | 彻底破解“对称 JS 散度无法区分谁对谁错”与 AMD 增强归因混杂 | **P0 必补** |
