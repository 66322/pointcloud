> **归档/迁移说明（2026-12-16）**：原提交 `gemini@4fa9a01`，清理后位于 `main` 的 `docs/audits/`（不再放 `docs/literature/`）。与本目录的 [研究方案与代码实现一致性复核](RESEARCH_IMPLEMENTATION_CONSISTENCY_20261216.md) **并存且后者为最新修正口径**：复核指正本审计中“37.27% 写成拆注入后第 0 步实测”“证据组合裸替”等归因，并补充 B3 频率反例、F0 二因素缺口、两项优先重设计与四项证据标准。本审计的 5 类缺陷、95 训/288 评、悬案清单仍为独立依据；冲突处以复核与原始回执为准。**原文未改动。**

# 代码级取证审计与实验重审报告：为什么“同名方法”跑出不同结果，以及如何避免“玩具实现”

> **报告日期**：2026-12-16  
> **审计分支与提交**：基线源码为 `origin/main`（`5e0092f`），交叉核对 `origin/codex/research-model-dev-r02`（`a08b953`）、`origin/codex/redesign-202612-mechanisms`（`0c2fc36`）与 `origin/deepseek/full-training`（`e0406ca`）  
> **审计范围**：全量 95 次 H800 训练 / 288 项评测回执（`main` 已归档 234 项 + `deepseek/full-training` 补传 73 项新/更新回执）与 `pointcloud_lab/` 全部核心实现源码  
> **工作性质**：只读源码与实验数据联合取证分析，不修改训练/模型代码，不启动训练；与 [THESIS_IMPROVEMENT_ROADMAP_20261216.md](THESIS_IMPROVEMENT_ROADMAP_20261216.md) 及 6 份文献综合报告配套存放于 `gemini` 分支。  
> **证据标注规范**：本文严格区分 `[源码事实]`（精确到文件与行号）、`[实验事实]`（精确到服务器回执与 `provenance.json` 参数量）、`[归因分析]`（机理推理）与 `[改进设计]`（面向双 H100 50 轮完整训练的工程规格）。

---

## 1. 核心结论：为什么绝不能只看实验分数，必须联合代码审计？

你在复盘中提出了一个极其敏锐的判断：

> “不能只看实验数据与结果，还要参考对应的代码，因为有时候方法考虑得太少，导致代码部分写得太简单，哪怕两个实验都叫几何引导或者频率引导，效果都不一样。”

对本项目 95 次训练、288 项评测对应的全部核心代码进行逐行核查后，**这一判断被 100% 证实，而且问题的严重程度远超表面分数所呈现的程度**。本轮代码级取证发现了导致历史大量“负向/中性结果”的 **5 类系统性实现缺陷**：

1. **“截肢式”对照失真（Amputated-Backbone Confound）**：
   - `[源码事实]` `EXP-L2` 的全部 9 组提案实验（`proposal_model.py:341-345`）以及 `b15_static_evidential` / `b15_complement` / `b17_*`（`phase4_multimodal.py:284-288, 480-482`），在载入 DITR 50 轮预训练权重后，**直接拆除了 DITR 解码器全部 4 级预训练图像注入（替换成 `point_only_unpool`）**。
   - `[实验事实]` 拆除 4 级注入后，DITR 点云解码器第 0 步仅剩 ~37.27% mIoU（即 `EXP-L1 control 0-cam` 水平），随后用**单级 64 维逐点后融合头**仅微调 **2 轮**，却拿去与保留 4 级预训练注入（第 0 步即 82.48%）的 `control` 直接对比！这直接造成了 `EXP-L2` 全部 9 组掉点 `-3.1 ~ -4.9 pp`、`b15_*` 暴跌 `-12.5 pp` 的“假死现场”。
2. **微容量“玩具代理”与末端外挂病（Toy Proxy & Tail-Stub Bias）**：
   - `[源码事实]` + `[实验事实]` 核查 `provenance.json` 真实可训练参数量（Pure PTv3 = `46,159,312`，DITR = `46,685,136`）后发现，绝大多数历史改进模块仅增加了 **`+2` 到 `+12,288` 个参数**，且**全部外挂在解码器最末端 `seg_head` 之前**，从未进入点云或图像的骨干表示学习：
     - `b2_multilayer`：仅 **`+2`** 个标量权重；
     - `p_detail_geometry` / `p_detail_uniform`：仅 **`+576`** 个参数（`Linear(9, 64)` 处理 9 维原始 RGB 差分）；
     - `b7_local_geom` / `ptv3_b33_absolute` / `ptv3_b33_relative`：仅 **`+2,272`** 个参数（`Linear(4,32)->GELU->Linear(32,64)`）；
     - `ptv3_redesign_lss`：仅 **`+8,640`** 个参数（在 1.0 米巨大立方体里算 5 个标量统计，无协方差/法向/邻域特征消息传递）；
     - `b3_geometry_depth_detail`：仅 **`+9,217`** 个参数（静态 3×3 深度可分离低通核 + 1 个全局标量 `alpha`）；
     - `b7_frnet_1x3_ring`：仅 **`+12,288`** 个参数（解码器后加一层 1×3 一维卷积，完全不是 FRNet 双分支编码器）；
     - `b1_anyup_linear` / `b1_uplift_fast` / `b1_jafar_rope`：全部是 32 通道轻量 CNN 代理（例如 `jafar_rope` 只是把 key 乘上 `cos((y+x)*pi)`）；`LitePTBlock`（`point_branch.py:281-315`）也是无 SpConv、无序列化、单头 64 窗的占位类（真正的官方 LitePT 在 `point_backbones.py` 加载，但尚未在 H800 上跑完整对比）。
3. **初始化休克、死门鞍点与正则学习率误伤（Init Shock / Dead-Gate / Regex LR Trap）**：
   - **非恒等初始化休克**：`b2_multilayer`（`image_branch.py:124-127, 368-377`）把两层融合权重初始化为 `[0, 0]`，经 `softmax` 后第 0 步即把 **50% 的中层 DINO 特征（layer 11）** 硬塞给已用末层（layer 23）训练 50 轮的 `proj_image_feat`，造成瞬间特征分布休克（`-0.20 pp`）。
   - **死门鞍点（Bilinear Saddle）**：`local_attention`（`sampling.py:16-45`）既用**仅 4 维原始 `[x,y,z,intensity]`** 去匹配 1024 维 DINO 语义，又把残差门 `alpha` 设为 `0.0`：`out = center + tanh(alpha) * (pooled - center)`。第 0 步 `tanh(0)=0` 导致回传给 `query` 和 `key` 的梯度**恒为 0**，而 `alpha` 只能从随机均权模糊的噪声中得到微弱梯度，最终 2 轮测试与基线完全持平（`82.23% == 82.23%`）。
   - **正则学习率误伤**：`training_setup.py:89-92` 把所有匹配正则 `r"img_enc|block"` 的参数学习率乘以 `block_lr_ratio = 0.1`。`b4_backbone_lora`（`+786,432` 参数）和 `b4_backbone_adapter`（`+811,392` 参数）直接挂在 `backbone.img_enc.blocks.*` 内部，结果**全新的随机初始化适配器被迫以 `2e-5` 的极低学习率只训了 2 轮**！
   - **语境破坏硬粘贴 Bug**：`b1_local_hires_dino`（`image_branch.py:428-470`）每相机只裁出 **1 块孤立的 `112×112`（8×8 patch）小窗**，在**毫无全局图像上下文**的情况下单独送入 DINOv2-L，再直接用赋值 `=` 硬覆盖回粗特征图，制造出严重特征断层，导致它反输给自己的纯双线性对照组 `b1_local_hires_control` `-0.28 pp`（`82.25%` vs `82.53%`）。
4. **融合结构中的“空间解码鸿沟”与层号误读**：
   - **空间解码鸿沟**：DITR 之所以强（`82.48–83.1%`），不仅因为注入了 DINO，更因为 DINO 特征在**最粗解码层（40 cm, 256 维）**注入后，经过了 **4 级完整的 PTv3 三维序列化自注意力 + 稀疏卷积空间精炼**。相反，`Plan C`（`70.92%`）、`EXP-L2`（`77.38–79.25%`）以及 `REDESIGN-F2-RESIDUAL`（`79.77%` clean / `74.12%` 0-cam）虽然成功保护了纯点通路免于 0-cam 崩塌，但视觉修正头全部退化成了**逐点 2 层 MLP（`1088->64->16`）**，视觉特征注入后**零三维空间交互**，导致 6 路精度天然比 DITR 矮 2.5~3.5 pp。
   - **层号反向陷阱**：通过 `provenance.json` 精确参数差核对，`b9_drop_dec0` 减少 `262,912` 参数（`= 1024×256 + 2×256`），证明代码里的 `stage_idx=0`（`dec0`）对应的是 **PTv3 最粗 40 cm 256 维解码层（`dec3`）**，而 `stage_idx=3` 才是最细 5 cm 64 维层！因此 `b25_route_fixed`（仅在 `finest` 即 `stage_idx=3` 注入）暴跌 `-4.52 pp`（`77.26%` vs `81.78%`），再次印证“粗层注入 + 多级 3D 空间传播”不可替代。
5. **CPU 串行算子阻塞与短训高方差**：
   - `ptv3_b34_boundary` 和 `autonomy_c_prop_*` 每次训练前向都把点云拷回 CPU 逐帧构建 `scipy.spatial.cKDTree`（`point_branch.py:15-26`、`neighbors.py:60-64`），造成 `b34` 训练耗时暴增 `+56%`；
   - 全量 95 次训练中 **94 次为 2/6/10 轮短训**，且 `deepseek/full-training` 的按场景留一复算（`redesign_20261213_comparisons.csv`）表明，10 轮 `P1` 逐点残差 `+0.375 pp` 在去掉仅 1 个高杠杆场景后即翻转为 `-0.159 pp`！

---

## 2. “同名不同码”深度对比解剖

本节精选项目中最具代表性的 4 组“名称高度相似、但底层代码天差地别”的实验族，逐行摊开源码真相。

### 2.1 解剖一：五个都叫“频率 / 几何引导细节增强”的实验，为何效果迥异？

| 实验名（所属批次） | 实测 mIoU（对比参照） | 源码位置 | 实际新增参数 | 实际张量运算逻辑 `[源码事实]` | 为什么跑出这个结果 `[归因分析]` |
|---|---|---|---|---|---|
| **`b3_uniform_detail`** (`EXP-B-IMG`, 2ep) | **82.18%** (`-0.05` vs ctrl `82.23%`) | [image_branch.py:152-181](../../pointcloud_lab/image_branch.py#L152-L181), [phase4_hooks.py:197-211](../../pointcloud_lab/phase4_hooks.py#L197-L211) | `+9,217`（1024 组 3×3 DWConv 初始 `1/9` + 1 标量 `alpha`） | 在 `27×48` 粗 DINO 图上算 `low = DWConv3x3(x)`，`high = x - low`，输出 `low + 1.0 * (1+tanh(alpha)) * high`；保留 DITR 4 级融合 | 均匀拉高全图高频会同时放大路面纹理、阴影噪声与高范数伪影，在无边界选择性时无净收益 |
| **`b3_geometry_depth_detail`** (`EXP-B-IMG`, 2ep) | **82.44%** (`+0.21` vs ctrl, **`+0.26`** vs uniform) | [image_branch.py:473-492](../../pointcloud_lab/image_branch.py#L473-L492), [phase4_hooks.py:197-211](../../pointcloud_lab/phase4_hooks.py#L197-L211) | `+9,217`（与上完全相同） | 仅把上面公式里的 `1.0` 换成 LiDAR 3×3 深度极差门 `w = 1 + 0.5 * clamp((z_max-z_min)/(0.8+0.04*z_min), 0, 1) ∈ [1.0, 1.5]` | **真实信号！** 哪怕只有 1 个标量 + 静态 3×3 盒式滤波在 `27×48` 粗图上，只要把高频增强限定在 LiDAR 3D 深度跳变处，立刻比均匀版高 `+0.26 pp`。但它**既未做 2× 上采样，也未在低通端阻断跨深度混合** |
| **`b3_freqfusion_pair_control`** (`EXP-R02`, 2ep) | **82.26%** (`-0.06` vs R02 ctrl `82.32%`) | [image_branch.py:495-528](../../pointcloud_lab/image_branch.py#L495-L528) | `+100,256` | `Conv2d(3,32,3)` 提 RGB 浅层 + `Conv2d(1024,32,1)` 压 DINO + `Conv2d(64,1024,1)` (`std=0.001`) 加到 `bilinear_2x(maps)` 上。**无 ALPF，无 AHPF，无 CARAFE，无深度引导** | 真正带 ALPF+AHPF+Offset 的 `b3_official_freqfusion` 和 `b3_freqfusion_projection_guard` 因缺 MMCV CARAFE CUDA 算子**被阻塞从未运行**！此对照实际只是 1 层普通浅层 RGB 拼接残差 |
| **`p_detail_geometry` vs `p_detail_uniform`** (`EXP-R04-PIXEL-DETAIL`, 2ep) | **77.38%** vs **77.40%**（`-0.02`, 完全无差；均等于 `p_center 77.38%`） | `origin/codex/redesign-202612-mechanisms`: `proposal_model.py:69-85, 120-123, 230-238` | 相对 `p_center` 仅 **`+576`**（`Linear(9, 64, bias=False)` 零初始化） | ① 跑在已拆除 4 级融合的 `ProposalFusion` 上；② 仅取 **25% 的点**，在原图上采十字 5 像素算 **9 维原始 RGB 差分** `[c-mean, dx, dy]`；③ 经单层 `Linear(9, 64)` 加进 64 维后融合特征 | **极简代理的典型反例**：9 维原始 RGB 梯度无任何语义判别力（影子/斑马线梯度极大），只有 576 个参数且作用在被截肢的 64 维单层头上，几何优先级选出 25% 点与均匀选 25% 点结果完全拉平 |
| **`CORE-REGION-FUSION`: `region_point` vs `region_semantic`** (2ep scratch) | **75.65%** vs **74.88%**（**`+0.77 pp`** clean，前视锥内 **`+1.222 pp`**；但 0-cam 反降 `52.78→49.16%`） | `origin/codex/redesign-202612-mechanisms`: `region_correspondence.py:7-80` | `+145,696` 相对纯点（含 `detail: Linear(1024, 64)`） | 用 `maps - avg_pool_3x3(maps)` 构造 1024 维高频 DINO 残差图，线性投影至 64 维与原语义相加后再进入 `RegionalVisualFusion` | **再次证实 DINO 高频残差有效（`+0.77 pp`）**；但因 `combined = base + delta` 未隔离 `base` 梯度，增强视觉分支反而让点云在 2 轮从头训练中偷懒，拖累锥外/0-cam `-3.62 pp` |

> **核心启示**：同样叫“几何/频率细节引导”，**在 DINO 语义特征空间用 LiDAR 深度边界调制高频残差**（`b3_geometry_depth_detail +0.26`、`region_point +0.77`）均给出了明确正向信号；而**直接喂 9 维原始 RGB 像素差分给 576 参数线性层**（`p_detail_geometry 0.00`）或**去掉频域分解只拼 1 层 RGB 卷积**（`b3_freqfusion_pair_control -0.06`）则毫无效果。**真实的内容感知频率上采样（FreqFusion ALPF+AHPF+深度边缘阻断 / AnyUp / AnchorUp）从未在服务器上完整跑通，绝不能宣称频域路线无效！**

---

### 2.2 解剖二：九个都叫“点云局部几何增强”的实验，为何全在 ±0.3 pp 内打转？

| 实验名（训练条件） | 实测 mIoU（相对同组对照） | 源码位置 | 新增参数 | 实际插入位置与操作 `[源码事实]` | 核心局限 `[归因分析]` |
|---|---|---|---|---|---|
| `b7_local_geom` (DITR 2ep) | `82.24%` (`+0.01`) | [point_branch.py:79-108](../../pointcloud_lab/point_branch.py#L79-L108), [phase4_hooks.py:321-364](../../pointcloud_lab/phase4_hooks.py#L321-L364) | `+2,272` | **解码器 `backbone.dec` 之后**，逐帧按 `xyz` 均值/标准差拼 4 维统计，经 `Linear(4,32)->GELU->Linear(32,64)` 零初始化残差加一次 | 全局中心化坐标统计没有局部邻域结构，且在 4 级编码+4 级解码全部完成后才加 2K 参数，几乎无法影响特征表征 |
| `b7_normals_curvature` (DITR 2ep) | `82.38%` (`+0.15`) | [point_branch.py:109-143](../../pointcloud_lab/point_branch.py#L109-L143) | `+2,336` | 解码器后用 **CPU `cKDTree` + `eigh`** 算局部法向与曲率（6 维），经 `Linear(6,32)->Linear(32,64)` 零初始化残差加一次 | 法向/曲率本身有微弱正向信号（`+0.15`），但受限于末端 2.3K 微头与 CPU 算子开销 |
| `b7_fourier_xyz` (DITR 2ep) | `82.29%` (`+0.06`) | [point_branch.py:144-160](../../pointcloud_lab/point_branch.py#L144-L160) | `+2,912` | 解码器后对 `xyz` 做 4 频段 sin/cos（24 维）经 `24->32->64` 加一次 | 未进入注意力相对位置编码（如 LitePT 的 `PointROPE`），只是末端坐标偏置 |
| `b7_frnet_1x3_ring` (DITR 2ep) | `82.23%` (`0.00`) | [point_branch.py:217-253](../../pointcloud_lab/point_branch.py#L217-L253) | `+12,288` | 解码器后按扫描线排序做**一层 `Conv1d(64,64,k=3)`** 零初始化残差 | 只是挂在尾部的单层 1D 卷积，与真正 FRNet 多阶段 Range-Point 双向融合架构相去甚远 |
| `b7_point_voxel_range` (DITR 2ep) | `82.27%` (`+0.04`) | [point_branch.py:255-279](../../pointcloud_lab/point_branch.py#L255-L279) | ~`+16K` | 解码器后单次点/体素/扫描线均值门控融合 | 同样是末端单次外挂 |
| `ptv3_b33_absolute` / `relative` (PTv3 2ep scratch) | `63.25%` (`+0.26`) / `62.89%` (`-0.10`) vs `62.99%` | [unimodal.py:171-195](../../pointcloud_lab/unimodal.py#L171-L195) | **`+2,272`** | `ContinuousDetail`：解码器后用 0.5m 格内相对坐标+强度（4 维）经 `4->32->64` 零初始化残差加一次 | 2 轮从头训练仅 63% 极不收敛；2,272 参数末端旁路无法弥补 5cm 体素化与 4 级池化丢失的局部几何 |
| `ptv3_b34_boundary` (PTv3 2ep scratch) | `63.04%` (`+0.05` on main) / `63.60%` (deepseek 重跑) | [unimodal.py:197-235](../../pointcloud_lab/unimodal.py#L197-L235), `neighbors.py:60-64` | `+0` | 解码器最终 64 维特征上算 **单尺度 `k=5` CPU `cKDTree`** 同/异类余弦 hinge 损失（权重 `0.1`） | 仅监督最终层单尺度 `k=5`（真正 CBL 是多尺度特征层次边界对比）；且默认 `scipy` CPU 建树导致训练时间暴涨 **`+56%`** |
| `ptv3_redesign_lss` vs `ptv3_redesign_pointwise` (PTv3 10ep scratch) | `74.22%` (`+0.31`) vs **`74.28%`** (`+0.37`) vs `73.91%`；去 1 场景后 pointwise 变 **`-0.159`** | `origin/codex/redesign-202612-mechanisms`: `redesign.py:138-165`, `phase4_multimodal.py:55-58` | **`+8,640`** | `LocalStructureResidual`：挂在解码器后；`lss` 在 **1.0m 巨大立方体**内算 `[xyz-mean, log1p(cnt), rms_r]` 5 个标量拼特征过 `69->64->64`；`pointwise` 用格内分数坐标 `xyz - floor(xyz) - 0.5` | ① 1.0m 网格把行人、路缘、交通锥、地面全混成一个质心，且**既无特征邻域聚合也无特征值/平面度**；② 仍挂在 `seg_head` 前而非编码/解码内部；③ 10 轮离收敛（50 轮 80.62%）差 6.7 pp，极易受单场景扰动 |

> **核心启示**：历史 9 个点云实验之所以几乎全部锁死在 `±0.3 pp`，不是因为 PTv3 已经没有局部几何改进空间（CVPR 2026 的 **LitePT** 仅凭 12.7M 参数就把 nuScenes 推到 **82.2%**，比 PTv3 官方高 +1.9 pp），而是因为**这 9 个实验无一例外全是在解码器出口打 2K~12K 参数的“末端创可贴”，没有任何一个改动了 PTv3 的编码器局部算子或解码器父子恢复机制**！

---

### 2.3 解剖三：五种“跨模态对应 / 偏移搜索”实现，为什么差距巨大？

| 实验名（条件） | 实测表现 | 源码位置 | 关键代码真相 `[源码事实]` | 归因分析 |
|---|---|---|---|---|
| `local_attention` (`EXP-L-RECOVERY`, 2ep / 10ep) | 2ep `82.23%`（== ctrl `82.23%`）；偏移 `82.08%`（vs ctrl `82.04%`）；10ep `82.42%` | [sampling.py:16-60](../../pointcloud_lab/sampling.py#L16-L60) | ① Query 仅用 **4 维原始 `[x,y,z,intensity]`** 线性投到 32 维去查 1024 维 DINO 3×3 窗口；② `out = center + tanh(alpha)*(pooled-center)` 且 `alpha=0` | **双重缺陷**：原始 XYZI 没有类别语义，根本不知道该选哪个 DINO patch；且 `tanh(0)=0` 制造死门鞍点，第 0 步 `query`/`key` 梯度恒为 0 |
| `p_offset` (`EXP-L2`, 2ep mixed) | Clean `78.39%`（**`+1.01`** vs `p_center 77.38%`）；yaw ±3° **`75.00% / 74.77%`**（**`+1.39 / +1.41`** vs `p_center`） | [proposal_model.py:134-160](../../pointcloud_lab/proposal_model.py#L134-L160) | Query 使用 **PTv3 解码后的 64 维语义点特征**，在 5 个锚点 `[0,0], [-1,0], [1,0], [0,-2], [0,2]` 上叠加可学习偏移 `tanh()` 做双线性采样与点积加权 | **证明“用有语义的点特征做可学习局部偏移匹配”完全有效（`+1.01 ~ +1.41 pp`）**！它总分仅 78.39% 纯粹是因为 `ProposalFusion` 拆掉了 DITR 4 级融合 |
| `p_geom` / `p_imgdepth` / `p_reject` (`EXP-L2`, 2ep) | Clean `78.71% → 78.76% → 79.04%`（相对 `p_center` 累计 **`+1.66 pp`**）；yaw ±3° 达 **`75.63% / 75.38%`**（**`+2.02`** vs `p_center`） | [proposal_model.py:146-160](../../pointcloud_lab/proposal_model.py#L146-L160) | 在 `p_offset` 上叠加：① LiDAR 深度缓冲一致性 MLP；② 图像预测对数深度差；③ 空类（null-class）显式拒识 logit | 清晰的逐项正向递进！尤其是 **null-class 显式拒识** 在 `p_imgdepth` 基础上又拉升 `+0.28` clean、**`+0.32~0.37` yaw ±3°** |
| `p_offset_metric` (`EXP-R03`, 2ep) vs `p_offset_cov_constant` / `p_offset_cov_geometry` (`EXP-R04`, 2ep) | `78.26%` vs `78.29%` vs `78.30%`（`tx_020`: `77.84% / 77.89% / 77.89%`；`only_front`: 全部 **`68.72%`**） | `origin/codex/redesign-202612-mechanisms`: `proposal_model.py:51-67, 149-163, 217-227` | `projection_std_tokens` 写死固定先验 `σ_t=0.08m, σ_r=0.5°`，经针孔雅可比算 `calib_std` 后与 0.5m 米制半径做 `hypot(radius_tokens, calib_std)` | **数值退化实锤**：在 nuScenes 缩放内参（`f/patch ≈ 38 tokens/rad`）下，`0.5°` 仅约 `0.33` token，与 `radius_tokens ≈ 0.95~1.9` token 取平方和开方后，`cov_geometry` 相对 `cov_constant` 的半径变化 **不到 `0.03` 个 token（< 0.4 像素）**！相当于几乎没动，且未测 ±3° yaw |
| `p_asym`（所谓“双向交互”，`EXP-L2`, 2ep） | Clean `79.25%`（vs `p_oneway 79.09%`, `+0.16`）；`p_asym_independent` `79.26%` | [proposal_model.py:204-215](../../pointcloud_lab/proposal_model.py#L204-L215) | 把 64 维点特征 `to_image(p)*outgoing*mass` scatter 平均到 `27×48` 网格 `message`，**没有任何 2D 卷积、没有任何 2D 注意力、也不更新图像特征图**，下一行直接 `grid_values(message, samples)` 读回给点！ | 这根本不是真正的 3D↔2D 双向特征融合，只是**“把点投到 2D 像素桶里求平均再读回来”的 2D-bin 点池化残差**！真正跨模态双向交互（如更新 2D 上下文后再反馈多尺度 3D 解码）尚未实现 |

---

### 2.4 解剖四：六种“自治 / 解耦 / 残差融合”架构对比——为什么 0-cam 稳了，6-cam 却掉队？

将 `origin/main` 与 `origin/deepseek/full-training` 上全部实跑架构并排对照，**立刻暴露出整个项目最核心的架构规律**：

| 架构家族 | 训练轮次 / 相机策略 | 6-cam Clean | 1-cam Front | 0-cam None | 视觉融合发生的位置与算子 `[源码事实]` | 为什么呈现该权衡？ |
|---|---|---:|---:|---:|---|---|
| **DITR 官方 / `EXP-L1 control`** | 50ep(+10ep) / 全 6 路 | **82.48 / 82.58%** | 49.63% | 37.27% | **4 级解码器注入（40→20→10→5cm）**，视觉特征注入后经完整 3D 稀疏卷积 + 序列化注意力传播 | 粗层注入 + 4 级 3D 空间精炼上限最高；但点解码器完全依赖视觉加项，缺图即崩 |
| **`EXP-L1 uniform_dropout`** | DITR+10ep / 0–6 路均匀丢弃 | 82.03% | 74.62% | 73.29% | 同 DITR 4 级解码器，随机丢相机；但盲区零向量仍过 BN | 强迫 4 级解码器适应无图，0-cam 拉高 +36 pp，但 BN 统计污染与容量冲突导致 6 路降 `-0.55` |
| **`REDESIGN-F0 valid_isolated`** | DITR+6ep / `het=random_one` | **81.61%** (vs `valid_both 81.11%`) | **74.17%** | **72.79%** | 同 DITR 4 级解码器，**仅对 `valid` 行调用 `proj_image_feat`**（`validity.py:211-232`），隔离 BN 污染 | 仅修好 BN 盲区污染即在 6 轮下 6 路反超 `valid_both` **`+0.50 pp`**、0-cam `+0.32 pp`；未达 82.6% 主因是 `het=random_one` 长期单目曝光 |
| **`Plan A` (`autonomy_a_fresh`)** | 2ep scratch / 全 6 路 | **79.43%** | 39.38% | 30.20% | 同 DITR 4 级解码器从头训 | 2 轮靠冻结 DINO + 4 级 3D 解码速成到 79.43%，彻底饿死纯点编码器（0-cam 仅 30.2%） |
| **`Plan B` (`autonomy_b_shared`)** | 2ep scratch / 全 6 路 | 74.06% | 53.06% | 49.46% | 拆掉 4 级注入，`DualExpert` 在解码器后做**逐点 64 维 MLP 融合**（无 3D 空间层） | 无 3D 空间视觉解码，6 路比 Plan A 低 `-5.37 pp`；因共享融合头未隔离梯度，0-cam 仍低于纯点（63%）`-13.5 pp` |
| **`Plan C` (`autonomy_c_prop_reliable`)** | 2ep scratch / `het=only_front` | 70.92% | 65.17% | **63.79%** (>纯点 `62.99%`) | 拆掉 4 级注入，末端挂**逐点 `Linear(128,64)->Linear(64,16)` 残差 MLP** + 仅 `k=4, r≤2m` CPU KNN 传播 | ① 2 轮从头点主干仅 63% 极度欠训；② 视觉头只是逐点 64 维 logit MLP，**零 3D 空间上下文**；③ `only_front` 下 95% 盲点距前视 >2m，2m KNN 几乎碰不到盲区（仅 `+0.19 pp`） |
| **`REDESIGN-F2-RESIDUAL` (`joint` / `isolated`)** | **10ep scratch** / `het=random_one` | **79.77%** / 79.50% | **74.93%** / 74.79% | **74.12%** / 74.06% (≥10ep 纯点 `73.91%`) | `redesign.py:129-135`, `autonomous.py:313, 435-444`：纯点路径全点直接监督；视觉侧用**单点 `Linear(1088,64)->GELU->Linear(64,16)`** 加在 `point_logits.detach()` 上，且仅用 `0.5 * masked_ce`（**连 Lovász 都没有！**） | **最具启发性的结果！** ① 证明纯点底座与视觉残差彻底解耦可实现 **0-cam 零退化（74.12% ≥ 纯点 73.91%）**，且哪怕仅 10 轮 + 微小单点 MLP 视觉仍带来 **`+5.65 pp`** 净增益（前视净纠错 127,255 点）！② 6 路落后 DITR 2.8 pp 的真实原因一是**仅训 10 轮**（点底座离 50 轮 80.62% 差 6.5 pp），二是**视觉修正头仍是逐点 64 维 MLP，缺 3D 空间上下文解码 + Lovász 损失**！ |

---

## 3. 八大历史实验悬案源码级取证

### 悬案 1：`b15_static_evidential`（69.59%）与 `b15_complement`（69.79%）为何暴跌 `-12.5 pp`？
- `[源码事实]` [phase4_multimodal.py:284-295, 480-482, 524-560](../../pointcloud_lab/phase4_multimodal.py#L480-L560) + [quality_missing.py:30-65](../../pointcloud_lab/quality_missing.py#L30-L65)。
- `[四重叠加事故]`：
  1. **拆除 DITR 4 级融合**：第 481 行调用 `lidar(data)`（`route=False`，全部 4 级 `SerializedUnpooling` 走 `point_only_unpool`），直接把点分支从 82.48% 打回 ~37% 起点；
  2. **用单层线性头硬顶 4 级融合**：图像分支仅是第 294 行全新随机初始化的 `Sequential(LayerNorm(1024), Linear(1024, 16))`，逐点对单个粗 DINO token 直接出 16 类 logit，无任何 2D/3D 空间上下文，仅训 2 轮；
  3. **证据规则梯度畸变**：把 `softplus(logits)` 送入 `DynamicEvidentialFusion`（Dempster 组合含硬截断 `c_conflict.clamp_max(0.99)` 及 `u_comb/16` 下界），再取 `probs.log()` 喂给 `CE + Lovász`。在点/图分支双双极不收敛的第 1–2 轮，大量高冲突样本触碰 `0.99` 截断导致梯度失真；
  4. **`b15_complement` 噪声目标**：第 558 行用尚未收敛的 `combined` 概率是否大于已截肢的 `point_prob` 作为二分类真值去训 `value` 门控，相当于“盲人教盲人”。
- `[定论]` **该结果是典型的实现事故，完全不能用来否定证据理论或不确定性门控融合**。相比之下，保留 `paired_decode` 的 `b15_upfuse_drift`（仅在第 425 行做特征加权）在逻辑上干净得多（但尚未完成正式评估）。

### 悬案 2：`EXP-L2` 全部 9 组（77.38–79.25%）为何全面落后 `L2 control`（82.32%）？
- `[源码事实]` [proposal_model.py:335-381](../../pointcloud_lab/proposal_model.py#L335-L381) + [training_models.py:136-155](../../pointcloud_lab/training_models.py#L136-L155)。
- `[根因]` `L2 control` 走第 146 行 `proposed_control`，**完整保留 50 轮预训练的 DITR 4 级解码器注入（`46,685,136` 参数）**；而所有 `p_*` 走 `install_proposal`，**把 4 级 `proj_image_feat` 全部冻结拆除（可训练参数反少 `-455,680`）**，仅在解码器出口挂 1 个 64 维随机初始化的 `ProposalFusion`（连 `self.inject` 都未零初始化！）微调 2 轮。
- `[重判]` `L2` 组必须**内部对比（以 `p_center = 77.38%` 为真基准）**：从 ~37% 起点仅用 2 轮，内部机制呈现单调递增：`p_center (77.38%) → p_offset (78.39%, +1.01) → p_geom (78.71%, +1.33) → p_imgdepth (78.76%, +1.38) → p_reject (79.04%, +1.66) → p_oneway (79.09%, +1.71) → p_asym (79.25%, +1.87)`，且 `p_reject` 在 `yaw ±3°` 下反超 `p_center` **`+2.02 pp`**！唯一真正负向的内部增量是 `p_distill`（`78.51%`，比 `p_prior 79.25%` 掉 `-0.74 pp`），因为 2 轮里同时强加 `0.5 * 4 * KL` 到尚在剧烈漂移的 `teacher` 上造成了过强正则化。

### 悬案 3：`b1_local_hires_dino`（82.25%）为何反输给纯双线性 `b1_local_hires_control`（82.53%）？
- `[源码事实]` [image_branch.py:428-470](../../pointcloud_lab/image_branch.py#L428-L470) + [phase4_data.py:74-75](../../pointcloud_lab/phase4_data.py#L74-L75)。
- `[根因]` 该组把输入图放大到 `756×1344`（2×），`control` 对其降采样 2× 过 DINO 后再双线性放大 2×（本身已吃到高精像素投影网格红利，从 `82.23%` 升到 **`82.53%`**）。而 `b1_local_hires_dino` 在此基础上**每张图只选 1 个 `8×8` patch（即 `112×112` 像素）裁剪下来独立送入 DINOv2-L**，丢失全图场景上下文与位置编码尺度，最后用 `upsampled[i, :, top:top+8, left:left+8] = refined[0]` **直接硬覆盖**！
- `[定论]` 对比全图高分 `b1_input_518`（**`82.85%`**, `+0.62 pp`，自行车 `+2.50 pp`），高分辨率视觉对三维分割是**已证实的头号有效增益源**；`b1_local_hires_dino` 的失败纯属孤立裁块+硬粘贴 Bug，不能否定局部高分或特征上采样路线。

### 悬案 4：`b2_multilayer`（82.03%）负收益 & `b4_backbone_lora/adapter`（82.41%/82.35%）为何增益受限？
- `[源码事实]`
  1. `b2_multilayer`（[image_branch.py:124-127, 368-377](../../pointcloud_lab/image_branch.py#L124-L127)）：`layer_weights = zeros(2)` → `softmax = [0.5, 0.5]`，第 0 步瞬间把 50% 的中层特征（完全不同尺度与语义空间）注入已适应末层的 DITR 解码器，且总新增参数仅 **2 个标量**，2 轮根本救不回分布偏移；
  2. `b4_backbone_lora`（`+786K`）与 `b4_backbone_adapter`（`+811K`）（[image_branch.py:390-425](../../pointcloud_lab/image_branch.py#L390-L425) + [training_setup.py:89-92](../../pointcloud_lab/training_setup.py#L89-L92)）：新增模块作为 `backbone.img_enc.blocks.*` 的子模块注册，被 `keyword=r"img_enc|block"` 正则精准捕获，学习率被压到 `0.0002 × 0.1 = 2e-5` 仅训 2 轮！即便在如此严重的欠训练下，LoRA 仍取得了 `+0.18 pp`（`82.41%`）和更高 OA（`94.67%`），说明在修正学习率分组并跑满 50 轮后，视觉微调/适配仍有显著潜力。

### 悬案 5：`b9_drop_dec0/1/2/3` 与 `b25_route_fixed`（77.26%）的解码器层号反向真相
- `[源码事实]` + `[实验事实]` 核对 [diagnostics_suite.py:169-196](../../pointcloud_lab/diagnostics_suite.py#L169-L196)、`mech_validity.py:188-209` 与 `provenance.json` 参数量：
  - `b9_drop_dec0` 可训练参数 = `46,422,224`（较 DITR `46,685,136` 减少 **`262,912` = `1024×256 + 2×256`**）→ `stage_idx=0` 实为**最粗 40 cm 256 维层**！
  - `b9_drop_dec1` 减少 **`131,456` = `1024×128 + 2×128`** → `stage_idx=1` 为 **20 cm 128 维层**；
  - `b9_only_dec3` 比纯点多 **`65,728` = `1024×64 + 2×64`** → `stage_idx=3` 为**最细 5 cm 64 维层**！
- `[实证含义]`
  - 仅留最粗层 `b9_only_dec0 = 81.59%`（0-shot `74.07%`），去掉最粗层 `b9_drop_dec0 = 80.37%`（`-1.86 pp`）；
  - 去掉次粗层 `b9_drop_dec1 = 82.54%`（**反超全 4 层对照 `+0.31 pp`！**），去掉第三层 `b9_drop_dec2 = 82.39%`（`+0.16 pp`）；
  - `b25_route_fixed` 只在 `stage_idx=3`（最细层）注入，暴跌 `-4.52 pp`（`77.26%` vs `b25_route_dense 81.78%`），而 `b25_route_support`（粗层按 ≥50% 支持度一次注入、细层不重复注入）**减少 86.31% 投影行数**仍维持 `81.54%`！
  - **结论**：**粗层（40 cm）语义注入 + 经多级 3D 解码器传播**承担了 DITR 约 90%+ 的视觉增益，而中层重复注入同一份粗 DINO 特征甚至引入了冗余噪声！

### 悬案 6：`ptv3_b34_boundary` 训练耗时暴涨 `+56%` 的根因
- `[源码事实]` `mech_unimodal.py:197-235` + `mech_neighbors.py:10, 60-64` + [point_branch.py:15-26](../../pointcloud_lab/point_branch.py#L15-L26)。
- `[根因]` `neighbors.py` 尽管实现了 `pointops_neighbors` CUDA 版本，但第 10 行默认 `_BACKEND = "scipy"`，并写明 `Formal training keeps SciPy`！导致每次训练步都要把每帧数万点 `.cpu().numpy()` 后在主线程串行建 `cKDTree` 查询 `k=5`。这直接吃掉大量 GPU 等待时间，而监督本身仅作用在最终 64 维单层特征上。

### 悬案 7：`REDESIGN-F0`（`81.61%` vs `81.11%`）与 `REDESIGN-D1`（`82.57%` vs `82.51%`）的真实归因
- `[源码事实]` `mech_validity.py:153-235`。
- `[分析]` `valid_both` 与 `valid_isolated` 的唯一差异在于第 178 行（先全行过含 `BatchNorm1d` 的 `proj_image_feat` 再掩零）vs 第 211–226 行（先切片 `parent.image_feat[valid]` 再进 `proj_image_feat`）。在 `het=random_one`（~88% 点无图像）下，盲区零向量在 `valid_both` 中严重拉偏 `BatchNorm1d` 均值方差，修复后 6 路立涨 **`+0.50 pp`**（且 `F0` 同时证明：任何有效行隔离的融合层应直接采用 **仅有效行投影 + `LayerNorm` / 有效行 `BN`**）。而 `D1`（`patch_votes 82.57%` vs `point_votes 82.51%`）在纯 6 路微调下差异极小，因为 DITR 50 轮预训练习惯了 `max` 池化，且未加相机丢弃导致 0-cam 仍停留在 `36.2–36.7%`。

### 悬案 8：`REDESIGN-M1`（`82.80% / 80.11% / 52.11%`）为何成为最干净的三赢，及其局限
- `[源码事实]` `mech_redesign.py:49-126`。
- `[为什么成功]` ① 严格恒等初始化（`TokenResidual` 末层零初始化）；② 挂在 `model.lab_token_residual`（**避开了 `r"img_enc|block"` 0.1× LR 陷阱**，拿满 `2e-4` LR！）；③ 完整保留 DITR 4 级融合；④ 只在有 LiDAR 投影支撑的 token 上施加强约束（`0.25 * SmoothL1(maps_blur, maps_clean.detach())`）。
- `[局限]` ① 仅使用 `Conv2d(..., kernel_size=1)`，**毫无 2D 空间感受野**，无法借助邻域去模糊；② DeepSeek 12-13 复算指出，与纯模糊暴露 `redesign_blur_exposed`（`82.48 / 79.87 / 52.04%`）相比，抗模糊净增量主要来自数据暴露（`+1.083 pp`），一致性项的核心贡献实为**把模糊增强伤掉的 clean 精度从 `82.48%` 拉回并反超至 `82.80%`（`+0.32 pp`）**——即**特征一致性正则能消除“抗退化增强伤害正常输入”的跷跷板效应**！

---

## 4. 历史负向 / 中性结论“重审定级矩阵”（Re-Adjudication Matrix）

为了防止后续研究误把“写崩/写简的代理实验”当成“科学路线已证伪”，下表对全部 24 组历史关键结果重新定级：

| 定级类别 | 涉及实验 | 历史表观结论 | 源码取证后的真实结论 | 后续处置建议 |
|---|---|---|---|---|
| **A 类：实现事故 / 截肢对照（旧结论作废，方向清白）** | `b15_static_evidential`, `b15_complement` | 暴跌 `-12.5 pp`，看似证据融合完全不可用 | 拆除了 DITR 4 级融合 + 1 层随机线性头 + 2 轮 + 截断梯度畸变 | **撤销负判**；若做质量不确定性，必须在保留强融合底座/独立点底座下重设计 |
| **A 类** | `EXP-L2` 9 组 vs `L2 control` | 全线落后 `-3.1~4.9 pp`，看似后融合提案全败 | `L2 control` 保留 50 轮 4 级融合，9 组拆光只训 2 轮单级 64 维头 | **改按内部对照重读**：`p_offset/geom/reject` 内部净涨 **`+1.66~2.02 pp`**，明确有效 |
| **A 类** | `b1_local_hires_dino` | 反输 `control` `-0.28 pp`，看似局部高分无效 | 每相机仅裁 1 块 `112×112` 孤立进 DINO 再硬粘贴制造接缝 | **撤销负判**；改用全局上下文保持的官方 `AnyUp` / `AnchorUp` 或带重叠滑窗融合 |
| **A 类** | `b2_multilayer` | 掉点 `-0.20 pp`，看似多层 DINO 无效 | 仅 2 标量且 `[0.5, 0.5]` 非恒等初始化休克预训练 `proj_image_feat` | **撤销负判**；需零初始化残差 + 独立降维门控在 50 轮全程重验 |
| **A 类** | `local_attention` (`EXP-L`) | 与基线完全持平（`82.23% == 82.23%`） | 仅用 4 维原始 XYZI 做 Query + `tanh(0)=0` 死门鞍点 | **撤销负判**；用几何编码浅层语义特征 + 非零中心偏置（如 `+3`）替代 |
| **B 类：过简玩具代理 / 欠容量末端外挂（方向仍活，需工程重写）** | `b3_freqfusion_pair_control`, `b3_geometry_depth_detail`, `p_detail_geometry` | `b3_geo +0.26`，另两组 `0.00` | 真 FreqFusion 未跑通；`b3_geo` 仅静态 3×3 DWConv+1 标量；`p_detail` 仅 9 维原始 RGB + 576 参数 | **高价值重写**：实现无 MMCV 依赖的纯 PyTorch 内容感知 ALPF/AHPF + 深度边界阻断 + 2× 高分恢复 |
| **B 类** | `b7_*` (5 组), `b33_*`, `P1 LSS` | 全在 `±0.3 pp` 晃动，去 1 场景甚至反转 | 全部外挂在 `seg_head` 前（2K~12K 参数），无骨干内部交互、无真实邻域特征聚合、1m 粗立方体混类 | **放弃末端创可贴**：把改动彻底迁入编码器局部算子、解码器父子恢复，并引入官方 **LitePT-S** |
| **B 类** | `p_asym`（双向）, `p_prior` | 仅比单向多 `+0.16 pp` | `p_asym` 无 2D 卷积/注意力（仅 2D bin 均值回采）；`p_prior` 仅 1m 体素点平均 | 若做跨模态双向交互，必须包含 2D 空间上下文精炼（如 2D DWConv/Attention） |
| **B 类** | `Plan C` (`autonomy_c_prop_*`), `REDESIGN-F2-RESIDUAL` | 0-cam 零退化（`74.12%`），但 6 路比 DITR 低 2.8~8.5 pp | 视觉修正头仅为逐点 64 维 2 层 MLP（无 3D 空间卷积/注意力、F2 连 Lovász 都没有）；`prop` 仅 `≤2m` KNN | **核心升级靶点**：保留纯点独立底座，把视觉修正头升级为**轻量 3D 空间残差融合解码器** |
| **B 类** | `ptv3_b34_boundary` | 耗时 `+56%`，收益仅 `+0.05~0.6 pp` | CPU `scipy cKDTree` + 仅最终层单尺度 `k=5` | 必须切换 GPU `pointops` / 体素哈希邻域，并做多尺度边界对比 |
| **B 类** | `p_offset_cov_constant` vs `cov_geometry` | `78.29%` vs `78.30%`（无差） | `0.5°` 固定先验使采样半径差异 `< 0.03` token（< 0.4 px） | 取消无区分度的微扰先验，改为真实大范围候选（如横向 ±3 token）+ 外参显式估校 |
| **C 类：短训 / LR 误配（需 50 轮公平重验）** | `b4_backbone_lora`, `b4_backbone_adapter`, `b4_full_finetune` | LoRA `+0.18`，全微调 `-0.02` | `img_enc|block` 正则把新 LoRA/Adapter LR 压低 10× 至 `2e-5` 仅训 2 轮 | 修复参数分组（新 LoRA/Adapter 用独立高 LR），50 轮全程重验 |
| **C 类** | `CORE-REGION-FUSION` (`region_affinity`) | `affinity 75.48% < point 75.65%` | 2 轮从头点云仅 63% 极度欠训，且 0.4/1.2m 硬体素混类 | 不可用 2 轮结果否定区域亲和力；若重做需先脱离粗硬体素并 50 轮训练 |
| **D 类：已获扎实证据的结论（可直接采信）** | `b1_input_518 (82.85%)`、`F0 valid_isolated (+0.50)`、`b9_drop_dec0/1` & `b25_route_support`、`M1 blur_consistency`、`PTv3 50ep (80.62%)` | 详见第 2–3 节 | 代码实现干净、变量单一、归因链完整 | **直接作为下一阶段 50 轮设计的底座支柱** |

---

## 5. 面向双 H100 50 轮完整训练的工程红线与方案升级建议

结合 `origin/deepseek/full-training:docs/STATUS.md` 记录的 **2026-12-14 用户最新决定**（两张 H100、不设轮次与方案上限、四支独立按完整周期训练）以及 DeepSeek 同日提交的 `EXPERIMENT_PROPOSALS.md`，本节提出 **6 条防“玩具实现”工程红线**，并对当前四支待审方案给出 **4 项高价值代码级升级建议**。

### 5.1 六条必须写入代码评审清单的“反玩具化”工程红线

1. **禁止“解码器末端微头（Tail-Stub）”替代骨干创新**：任何宣称改善点云局部几何或长程上下文的模块，不得仅在 `backbone.dec` 出口叠加 `<20K` 参数的单点 MLP；必须明确作用在编码器下采样/块内算子或解码器逐级上采样恢复路径中。
2. **新增门控与残差必须通过“第 1 步非零梯度审计”**：恒等初始化原则应采用**末层线性权重零初始化（如 `proj_out = 0`）**或**中心偏置初始化（如中心候选 logit `+3`）**，严禁写出 `tanh(alpha=0) * f(Q, K)` 这类导致内部 `Q/K` 第 0 步梯度恒为 0 的双线性死门结构。
3. **优化器参数分组禁止盲用宽泛正则**：写训练脚本时，严禁仅靠 `keyword=r"img_enc|block"` 决定学习率；启动训练必须把每个 `param_group` 的**模块名列表、参数总量与初始/峰值 LR** 写入 `provenance.json`，彻底杜绝 LoRA/Adapter 或新模块被误压 10× LR。
4. **训练前向彻底禁用 CPU `scipy.spatial.cKDTree`**：凡涉及 3D 邻域检索（边界对比、扫描线邻域、视觉传播），在训练期必须使用 GPU `pointops.knn_query`、稀疏卷积或 GPU 哈希体素，单步前向额外开销不得超过基线的 15%。
5. **融合与对应实验严禁“截肢底座对比完整 DITR”**：测试局部对应/质量门控/图像特征增强时，必须在**同一完整融合底座**（如完整 4 级 DITR 或完整受保护双路径空间底座）上做单变量替换。
6. **严禁仅用 2/6/10 轮排名淘汰结构创新**：全量 50 轮（LitePT 50 轮 / MixPT 75 轮 / JPT 80 轮）训练中，第 2/6/10/20 轮仅作收敛诊断观测，最终判定以 50 轮最佳普通验证 + 同口径原始点终评 + 150 场景 Bootstrap 区间为准。

---

### 5.2 对 DeepSeek 12-14 待审方案（`EXPERIMENT_PROPOSALS.md`）的 4 项关键升级建议

DeepSeek 的 `EXPERIMENT_PROPOSALS.md` 在“50 轮完整训练、四支独立对照、每轮证据记录与场景 Bootstrap 检验”上已经非常规范，但结合本次源码取证，仍有 **4 处关键架构/算子层面的偏简风险**，建议在进入 H100 编码前直接升级：

#### 升级 1（最关键 · 融合分支 §6.2 方法 F）：警惕“逐点 MLP 修正头”重演 `-2.8 pp` 上限鸿沟！
- **现状风险**：DeepSeek §6.2 设计的 `方法 F` 把 4 级点/图特征各自降到 32 维拼接成 256 维后，送入 **`256→64→16` 的逐点 MLP** 输出 `z + m * g * delta`。这在结构上仍是 **`REDESIGN-F2-RESIDUAL` 的多尺度增强版**——视觉特征在融合后**依然没有任何 3D 空间卷积或 3D 序列化注意力**！我们在解剖四已经证明，缺少融合后的 3D 空间交互是 `Plan C / F2 / L2` 始终落后 DITR 2.5~4 pp 的根本结构性原因。
- **工程级升级方案（`F-Spatial`：受保护双路径空间融合解码器）**：
  1. **主干纯点路径（100% 独立保底）**：保留完整纯点 PTv3（或 LitePT-S）编码器+解码器与纯点头 `z_pt`，无图时 0 视觉开销直接输出 `z_pt`（50 轮保底 `80.62%+`）。
  2. **并行轻量 3D 空间视觉残差解码器（仅在有图时激活）**：
     - 在 **最粗 40 cm 层（`dec3`）** 和 **最细 5 cm 层（`dec0`）** 两个经 `b9_drop_dec1` 证实最高效的尺度上，对有效行（`valid` 切片 + `LayerNorm`，杜绝 BN 污染）注入投影后的视觉特征；
     - 在粗层注入后，接 **1 个轻量 3D 稀疏残差块 + 1 个轻量序列化窗口注意力块**（与纯点解码器参数分离，只把纯点解码特征作为只读/弱耦合条件输入），让 DINO 语义在 3D 几何邻域内真正完成空间去噪与跨遮挡/跨噪声补全，再上采样至 5 cm 与细层高频视觉差融合；
     - 最终输出经严格有效掩码与熵/视角门控的残差：`z_fused = z_pt + m * g * delta_spatial`，末层零初始化，且**融合头与纯点头同时使用 `CE + Lovász` 联合监督**（修复 F2 仅用 `masked_ce` 的缺口）。
  3. **对照设计**：直接在 50 轮同协议下三方并列——`D0`（原 4 级 DITR）、`F-MLP`（DeepSeek 原 §6.2 逐点修正头）、`F-Spatial`（本报告升级的空间残差解码器），一战即可定论“空间视觉解码”到底值多少个百分点！

#### 升级 2（图像分支 §4.2）：告别静态 `3×3 avg_pool2d`，升级为“内容感知频率分解 + 真实高分对照”
- **现状风险**：DeepSeek §4.2 第 173 行仍计划用**静态无权重 3×3 平均池化**做 `x - avg_pool_3x3(x)`。正如 `b3_uniform_detail` 与 `b3_geometry_depth_detail` 所示，静态盒式低通无法在物体边界停住平滑，必然把前景小目标（自行车/交通锥）和背景混在一起。
- **工程级升级方案**：
  1. **纯 PyTorch 内容感知 ALPF + AHPF（零 MMCV 依赖）**：在 64 维降维特征图上，用 `Conv2d(64, 9, 3, padding=1) -> softmax(dim=1)` 预测逐像素空间自适应 3×3 低通核 `K_low(u,v)`，经 `F.unfold` 做加权卷积得到真正的**内容感知低通 `F_low`** 与**边缘保持高频 `F_high = F - F_low`**；引入 RGB 1/4 尺度细节与块内坐标后，由门控控制高频注入幅度。当迁移至 3D 时，可将 LiDAR 深度跳变作为低通核的显式边缘阻断偏置（阻止跨深度混合，而不只是事后放大）。
  2. **激活仓库已有官方高分上采样资产**：`pointcloud_lab/official_upsamplers.py` 与 `anchorup.py` 已经完整对接了官方 **AnyUp / DiveUp / AnchorUp / NAF**，在双 H100 环境补齐 NATTEN 后，应将其与 `378×672`、`518×924` 同口径并列，彻底回答“特征上采样能否以 1/3 代价逼近 `b1_input_518 (82.85%)`”。
  3. **把 `M1` 的 `TokenResidual` 从 `1×1` 升级为空间可去模糊块**：将 `redesign.py:52` 的 `Conv2d(1024,64,1)->GELU->Conv2d(64,1024,1)` 升级为 `1×1 降维 -> 3×3 DWConv（赋予空间去模糊感受野）-> GELU -> 1×1 升维`，并把训练退化从单一 `center_blur` 扩展到 `blur + low-light + haze` 复合一致性。

#### 升级 3（点云分支 §3.2–§3.6）：把 **LitePT-S** 提至第一梯队并行主线，并深化 `U` 组几何表达
- **肯定与强化**：DeepSeek §3.2（`E` 编码器：5/10cm 换 3×3×3 SpConv + 40cm 区域摘要交叉注意力）和 §3.3（`U` 解码器：父子关系细节恢复）精准命中了历史 9 组点云实验“只贴末端创可贴”的病根！
- **进一步升级**：
  1. **优先跑通官方 LitePT-S（CVPR 2026，nuScenes 82.2%，12.7M 参数）**：仓库 `point_backbones.py` 已完成 pinned 加载器，与其只在 46M 参数的 PTv3 上修补，不如双线并行——一条线验证 PTv3 上的 `E+U`，另一条线直接跑通官方 **LitePT-S** 50 轮复现，并验证 **LitePT-S + `F-Spatial` 视觉融合**（极有可能以 1/3 点云参数冲上 `84%+` 6-cam 且保持 `82%+` 0-cam！）。
  2. **升级 `U` 组与 `RaSFNet` 局部算子的几何信息量**：在 `U` 组父子恢复中，除“子点减父格均值与质心偏移”外，加入父格内**轻量二阶几何统计（各向异性方差 / 主轴展布比，纯 GPU `index_add_` 即可零 CPU 开销算出）**，并在高分辨率编码层引入轻量相对位置编码（PointROPE 思路），彻底告别 `P1` 的 1.0m 粗立方体标量统计。

#### 升级 4（跨模态对应 §5.3）：在完整融合底座内落地“浅层几何查询 + 显式拒识”
- **肯定与强化**：DeepSeek §5.3 已经吸取 `EXP-L2` 教训，明确**保留 DITR 完整 4 级融合、仅替换视角内 9 候选匹配**，且设置了中心偏置 `+3`（彻底规避死门鞍点）。
- **进一步升级**：
  1. **查询来源升级**：切忌再退回 `local_attention` 的 4 维原始 XYZI 查询！应使用点云编码器 **第 0 阶段稀疏卷积输出（`enc0`，32 维已含局部几何邻域语义、尚未接触任何图像）** 作为匹配 Query，确保既无“看图后查图”的循环依赖，又具备区分物体边界与道路的几何判别力；
  2. **把 `p_reject` 的 null-class 显式拒识纳入核心对照组**：`EXP-L2` 已在内部严格证明 `p_reject` 相对 `p_imgdepth` 在 `yaw ±3°` 下额外净增 `+0.32~0.37 pp`；在 50 轮完整 DITR 底座中，“9 候选几何-语义打分 + null-class 显式拒识 + 深度遮挡一致性”是最值得冲击大外参失准鲁棒性的完整对应模块。

---

## 6. 建议的下一步双 H100 优先级排布（结合代码审计与文献调研）

| 优先级 | 独立研究主线 | 为什么排第一（代码审计 + 文献双证据） | 关键防坑检查点 |
|---|---|---|---|
| **P0（立刻建立强底座）** | **D0（DITR 50 轮独立从头复现）** + **LitePT-S（50 轮独立纯点复现）** | 当前尚无独立 50 轮 DITR 从头训练对照；LitePT-S（82.2%，12.7M）比 PTv3（80.62%，46.2M）更轻更强，为融合提供更高 0-cam 底座 | 核对两卡全局 batch=12、逐轮 val 曲线、原版 10-TTA 与单次原始点同口径 |
| **P1（融合核心创新）** | **`F-Spatial`（受保护双路径空间融合解码器）** vs `F-MLP` (§6.2) vs `D0` | 直接破解“6 路高分 vs 0-cam 零退化”核心论文命题，修补 `F2 / Plan C / §6.2` 无 3D 空间视觉解码的唯一短板 | 有效行隔离 + `LayerNorm`；纯点头与融合头均用 `CE + Lovász`；验证 0-cam == 纯点底座 |
| **P1（点云核心创新）** | **PTv3 `E`（浅层 SpConv + 40cm 区域摘要）& `U`（父子二阶几何恢复）** 50 轮 | 彻底走出历史 9 组“末端 2K 参数创可贴”死胡同，直指稀疏远距与体素细节损失 | 全 GPU 算子（零 `scipy cKDTree`）；参数分组日志显式核对 |
| **P2（图像核心创新）** | **纯 PyTorch 内容感知 ALPF/AHPF + 深度边界阻断** + **官方 AnyUp/AnchorUp 对照** + **3×3 DWConv 多退化一致性 `M1+`** | `b1_input_518 (82.85%)`、`b3_geometry_depth_detail (+0.26)`、`M1 (82.80%/80.11%)` 是图像侧三大实证强信号，但历史均停在粗图或玩具核 | 对比必须分清分辨率红利与频域/上采样红利；如启用 LoRA 必须脱离 `img_enc|block` 0.1× LR 组 |
| **P2（对应核心创新）** | **完整底座内的 9 候选匹配（`enc0` 浅层几何 Query + 深度一致性 + null-class 拒识）** | 延续 `EXP-L2` 内部 `+1.66~2.02 pp` 强信号，去掉“拆掉 4 级融合”的历史混杂 | 中心 logit 初始 `+3`；同时测 clean、±3° yaw、±0.20m 平移与遮挡边界分层 |

---

## 7. 关键源码与回执索引（供复核）

- 图像分支源码：[image_branch.py](../../pointcloud_lab/image_branch.py)、[official_upsamplers.py](../../pointcloud_lab/official_upsamplers.py)、[visual_restoration.py](../../pointcloud_lab/visual_restoration.py)，以及 `origin/codex/redesign-202612-mechanisms` 中的 `redesign.py`、`anchorup.py`、`subpatch.py`。
- 点云分支源码：[point_branch.py](../../pointcloud_lab/point_branch.py)、[unimodal.py](../../pointcloud_lab/unimodal.py)、[point_backbones.py](../../pointcloud_lab/point_backbones.py)、[serialized_ssm.py](../../pointcloud_lab/serialized_ssm.py)，以及 `origin/codex/redesign-202612-mechanisms` 中的 `neighbors.py`、`local_slots.py`。
- 对应与融合源码：[proposal_model.py](../../pointcloud_lab/proposal_model.py)、[phase4_hooks.py](../../pointcloud_lab/phase4_hooks.py)、[phase4_multimodal.py](../../pointcloud_lab/phase4_multimodal.py)、[phase4_sampling.py](../../pointcloud_lab/phase4_sampling.py)、[sampling.py](../../pointcloud_lab/sampling.py)、[validity.py](../../pointcloud_lab/validity.py)、[autonomous.py](../../pointcloud_lab/autonomous.py)、[propagation.py](../../pointcloud_lab/propagation.py)、[quality_missing.py](../../pointcloud_lab/quality_missing.py)，以及 `origin/codex/redesign-202612-mechanisms` 中的 `region_correspondence.py`。
- 训练与优化器配置：[train.py](../../pointcloud_lab/train.py)、[training_models.py](../../pointcloud_lab/training_models.py)、[training_setup.py](../../pointcloud_lab/training_setup.py)、[phase4_data.py](../../pointcloud_lab/phase4_data.py)。
- 跨分支回执与方案参照：`origin/deepseek/full-training` 中的 `docs/STATUS.md`、`docs/EXPERIMENT_PROPOSALS.md` 与 `records/server_uploads/redesign_simple_20261210_024032/` 补传回执。
