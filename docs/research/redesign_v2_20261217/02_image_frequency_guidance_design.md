# 方向一深度研究与方案重构：图像分支与多位置频率引导体系（`IMG-FREQ`）

> **日期**：2026-12-17 · **分支**：`gemini` · **方案编号**：`IMG-FREQ-01`（多位置频率引导受控对照）、`IMG-FREQ-02`（深度边界阻断内容自适应频域融合）、`IMG-FREQ-03`（空间频域去模糊一致性）  
> **对应代码**：[`full_training/experiments/image/frequency_guidance_positions/`](../../../full_training/experiments/image/frequency_guidance_positions/)  
> **遵循标准**：[DEPTH_STANDARD.md](../../DEPTH_STANDARD.md) §3 八问与 §5 频率工作示例、[AGENTS.md](../../../AGENTS.md) §3 方案 12 项。

---

## 1. 历史频率引导设计溯源：为什么过去放在编码器输出后？

在回答“编码前是否比编码后更有效”之前，必须先基于真实源码 `[E3]` 与训练回执 `[E1]` 查清本项目过去采用频率引导的真实原因：

1. **为什么引入频率引导？**
   - 历史实验显示，nuScenes 3D 语义分割中多模态增益高度集中于细小/稀疏目标（`bicycle` +17.38 pp、`construction_vehicle` +11.52 pp、`motorcycle` +8.19 pp、`traffic_cone` +6.10 pp、`pedestrian` +4.71 pp），而 `b1_input_518` 在第 0 步（零更新前）即让 DITR 损失从 `0.2257 → 0.2050`、2 轮 `bicycle` +2.50 pp `[E1]`，证实 **14×14 粗 patch 边界混叠是冻结 DINOv2-L 的首要瓶颈**。
   - 直接放大 6 路输入到 `518×924` 使 token 数暴增 +89%、训练时间 +58%，因此项目希望借助频率分解在不显著增加 token 数的条件下恢复边界与小目标高频细节。
2. **此前为什么全部设计在图像编码器输出后（`27×48` 粗特征图）？**
   - **源码事实 `[E3]`**：历史 `b3_uniform_detail`、`b3_geometry_depth_detail`（`pointcloud_lab/image_branch.py:152-181`）、`region_point`（`9c08646:region_correspondence.py`）以及现有 `full_training` 的 `rgb_feature_variants`（`full_training/experiments/image/rgb_feature_variants/model.py:182-186`），**全部位于冻结 DINOv2-L 输出的 `27×48` 特征图（或第 12/18 层同分辨率特征图）之后**。
   - **真实原因**：该位置**并非经过位置消融实验筛选**，也**不忠实于原论文 FreqFusion 的设计位置**（FreqFusion 原文作用于编码器浅层高分特征与解码器深层低分特征的跨尺度融合处，而不是单一 `27×48` 粗图）；它本质上是**为了保持 DITR `FrozenDINOv2` 完全在 `torch.no_grad()` 下运行、便于接入并规避回传显存爆炸**而进行的初步尝试 `[E3 + E5]`。
   - **显存硬约束佐证 `[E1]`**：`b4_backbone_lora` / `adapter` / `full_finetune` 实测一旦梯度穿过 24 层 ViT-L（6 路 × Batch 6 = 36 图），峰值显存从 `17.3–19.7 GiB` 飙升至 **`46.9–66.2 GiB`**。这解释了工程上为何习惯把模块挂在冻结编码器后面，但**工程便利不能等同于科研位置最优**。

---

## 2. 文献核实：“编码前频率引导是否优于解码后/编码后？”

针对用户提出的观点，本轮定向核查了 ViT 频谱理论与语义分割关键文献 `[E4]`，结论为：**该观点在单模态图像语义分割与冻结 ViT 适配中具有坚实的理论与部分实验支撑，但存在严格的成立条件；在“冻结 DINOv2 + 六路室外点云融合”任务下不能直接断言“编码前必然优于编码后”，必须区分不同物理机制并通过受控位置对照检验。**

### 2.1 核实的核心文献与实验依据 `[E4]`

| 论文（出处） | 研究问题与核心设计 | 频率介入位置 | 关键理论 / 消融依据 | 对本项目的适用边界与迁移警示 |
|---|---|---|---|---|
| **Park & Kim** (*How Do Vision Transformers Work?*, **ICLR 2022 Spotlight**) | 分析 MSA 与卷积的频谱行为 | ViT 全层（Patch Embed → MSA 堆叠） | 数学与频谱实证：**Multi-Head Self-Attention (MSA) 是空间低通滤波器**（正权重加权平均随深度持续衰减高频），而卷积是高通滤波器 | **直接解释 DINOv2-L/14 高频流失的双重机制**：① 入口 `14×14` 非重叠步幅卷积制造 14× 频谱混叠；② 24 层 MSA 逐层低通平滑 |
| **Explicit Visual Prompting (EVP)** (Liu et al., **CVPR 2023** / **TPAMI 2025**) | 冻结大骨干（ViT / SegFormer）下精细边界/阴影/伪装分割 | **编码前提取 FFT 高频 $F_{hfc}$ + 冻结 Patch Embedding $F_{pe}$**，经轻量适配器注入浅/中层块 | 消融证实：移除编码前提取的高频 $F_{hfc}$ 显著掉点；仅调 ~5.7% 参数超过全量微调与隐式提示 | **极强支撑“编码前提取高频 + 浅层注入”**；但原任务为单张前景/低层结构分割，室外道路 RGB 高频含大量路面纹理/阴影/夜间噪声 |
| **Haar Wavelet Downsampling (HWD)** (Xu et al., **Pattern Recognition 2023**) | 早期编码器步幅卷积/池化导致不可逆空间高频丢失 | **早期编码器下采样处**，用无损 Haar DWT `(LL, LH, HL, HH)` 替代普通步幅下采样 | 语义分割消融：在编码器前端无损折叠高频至通道维，显著减少细长目标与边界误差 | 不能直接替换已预训练冻结的 DINOv2 `patch_embed`，但极适合构建**无损高分并行小波细节分支（位置 E）**或 Patch-Embed 残差（位置 B） |
| **ViT-Adapter** (Chen et al., **ICLR 2023**) | 冻结普通 ViT 缺乏局部空间高频先验 | **并行高分 Spatial Prior Module (SPM)** 从原始 RGB 提取多尺度局部特征，经双向跨注意力注入 ViT 浅/中/深层 | 在 ADE20K 稠密分割大幅超越仅在 ViT 输出接解码器 | 证实**并行高分旁路 + 跨层交互**可弥补冻结 ViT 缺失高频；缺点是跨块回传在 6 路相机下显存大 |
| **FDConv** (Chen et al., **CVPR 2025**) & **Inception Transformer / FDAM** | 各层频率响应同质化与深层高频坍塌 | 编码器浅层→深层全阶段（**频率斜坡 Frequency Ramp**） | 消融表明：**浅层必须保留高频边界，深层应主导低频全局语义**；在深层强塞原始高频会引入噪声，而在浅层丢掉高频则解码器无法还原 | 明确反驳“单一位置全能论”：不同深度需要的频带性质截然不同 |
| **FreqFusion** (Chen et al., **TPAMI 2024**, `arXiv:2408.12879`) | 稠密分割中“类内不一致”与“边界偏移” | **解码器多尺度融合与上采样处**（深层低分 + 浅层高分） | 消融证实三件套协同：ALPF 抑制深层类内高频噪声，Offset 对齐位移边界，AHPF **从浅层高分特征提取高频边界** | **纠偏历史误用**：FreqFusion 生效的前提是存在高分辨率浅层特征源供 AHPF 提取！在单一 `27×48` 粗图上做低通/高通根本没有浅层高分源 |
| **AnyUp / AnchorUp / NAF** (**ICLR 2026 / CVPR 2026**) | 冻结 VFM 粗特征上采样保流形 | **编码后高分 RGB 引导上采样** | 证明 Value 零投影凸组合可在不破坏冻结 VFM 语义流形下恢复亚 patch 清晰边界 | 属于“编码后用全分辨率 RGB 指导特征重构”，无需反传穿过 ViT，显存可控 |

### 2.2 信息损失链剖析：DITR 图像-点云融合中高频究竟丢在哪里？

追踪真实张量在 `378×672` 冻结 DINOv2-L/14 + DITR 中的完整流向：

```
原图 900×1600×3 ─(1.缩放)─▶ 378×672×3 ─(2.Patch Embed 14×14 s=14)─▶ 27×48×1024
  ─(3.24层MSA低通)─▶ 27×48×1024 ─(4.双线性/int查表投影)─▶ N_pt×1024
  ─(5.40cm MaxPool)─▶ N_40cm×1024 ─(6.Linear+BN+3D解码)─▶ N_5cm×16
```

逐环节拆解**四类本质不同的损失**：
1. **不可逆采样混叠（环节 1→2，物理截止频率骤降）**：`14×14` 非重叠 Patch Embedding 的 Nyquist 极限对应 28 像素周期。一辆 25 m 外的自行车在 `378×672` 图像上宽度常不足 `10–18 px`，车架与背景路面/植被在 Patch Embedding 一瞬间即线性叠加为单个 1024 维 token。**这一步丢失的是亚 patch 空间高频，单靠环节 3 之后的粗图滤波器无法逆转 `[E5]`。**
2. **深度语义平滑（环节 2→3，MSA 低通滤波）**：24 层自注意力为构建全局类别不变性，主动压制块间局部差异（第 12 层仍保留较多空间结构，第 24 层高度低频语义化）。**这是“被语义特征抑制”，而非完全丢失——可通过提取中间层（如 6/12/18 层）找回。**
3. **跨边界读取污染（环节 4→5，投影采样与粗体素池化）**：同一 40 cm 3D 体素内或前景/背景深度跳变边缘，若使用固定低通或普通查表，会把前景小目标与背景大面积像素混合。历史 `b3_geometry_depth_detail` 仅在低通后按深度跳变放大高频，**未在低通核计算前阻断跨深度混合** `[E3]`。
4. **噪声与退化放大风险（全链路反面约束）**：原始 RGB 的高频成分 $F_{hfc}^{\text{RGB}}$ 同时包含**① 语义物体边界**与**② 非语义高频干扰（柏油路面颗粒、树影、斑马线、夜间高 ISO 噪点、雨滴）**。如果在冻结 DINOv2 入口盲目放大 RGB 高频，会同时引发**预训练分布偏移**与**非语义伪边缘过拟合**。

---

## 3. 七个候选网络位置 × 频率信息含义 × 算子适配深度对比

不能机械地把同一个卷积块搬到 7 个位置；每个位置面临的张量语义、梯度代价与预训练兼容约束完全不同：

| 位置 | 作用张量与分辨率 | 此处“高频”的物理语义 | 适配的频域算子 | 预训练流形风险 | 反向传播与显存代价（6 路 DITR） | 科学预期与反证条件 |
|---|---|---|---|---|---|---|
| **A. 编码前输入调制** (`Pre-Input`) | RGB `[B,3,378,672]` | 像素级亮度/颜色锐边 + 纹理 + 噪声 | 2D Haar 小波子带重加权 / FFT 径向频带软滤波（零初始化残差 `I + ε·ΔI`） | **高**：直接改变冻结 DINOv2 输入分布 | **极高**（梯度须穿越全部 24 层 ViT，需梯度检查点；单视角 RGB 分支可控） | 若反超编码后且 DINO 余弦漂移小，说明入口频域预增强有效；若在夜间/纹理区误报升高或漂移大，则证伪纯输入调制 |
| **B. Patch Embedding 阶段** (`Patch-Embed EVP`) | Patch Token `[B,1296,1024]`（刚离开 `patch_embed`） | 保留了 `14×14` 切块前的亚 patch 高频统计（EVP 机制） | 全分辨率 Haar DWT 两级无损折叠 + FFT 高频能量编码 → 线性投影至 1024 维零初始化残差加于 `x_pe` | **中高**：保留原 `patch_embed` 输出作恒等锚点，渐进注入 | **高**（梯度穿越 24 层 ViT，需梯度检查点） | 理论上最直接对冲“14×14 切块混叠”且不改动 RGB 像素分布；若优于 A，证明“保原 patch + 补高频提示”优于改原图 |
| **C. 浅/中层 ViT 内部** (`Shallow-Mid Adapter`) | ViT blocks `[2, 5, 11]`（1-based 第 3/6/12 层）`[B,1296,1024]` | 浅层为局部轮廓/边缘，中层为部件结构；尚未被深层 MSA 彻底低通抹平 | 2D 空间瓶颈频域适配器（`1024→r → [LPF, x-LPF] + 3×3 DWConv → 1024` 零初始化），显式独立参数组（修复历史 0.1× LR 误伤） | **中**：恒等起步，局部微调浅层衰减前的特征 | **中高**（从第 3 层回传至末层，略低于 A/B，仍需检查点） | 检验 Park & Kim 的 MSA 低通衰减假设：若 C 优于 D，说明在高频被深层 MSA 抹平前截留/增强更有效 |
| **D. 编码器输出后** (`Post-Enc ALPF/AHPF`) | 对齐的 12/18/24 层特征 `[B,1024,27,48]` | 粗块级语义过渡与类内波动（**无亚 patch 信息**） | **纯 PyTorch 内容自适应 ALPF/AHPF**（逐像素 softmax 3×3 空间自适应核 + 高频残差，修复原 `rgb_feature_variants` 层槽不对称与静态 `avg_pool2d`） | **零**：冻结 ViT 完整不动 | **极低**（不穿 ViT，~18 GiB） | 作为“编码后最强合理基准”；检验内容自适应核相对静态 `avg_pool2d` 与无分频等容量对照的净增量 |
| **E. 独立高分小波细节旁路 + 跨尺度频域融合** (`Parallel Pre-Enc Wavelet + Cross-Scale Fusion`) | **双输入**：原图 `[B,3,378,672]` 无损 Haar 小波金字塔（`1/2` 与 `1/4` 尺度）+ 冻结 DINOv2 末层 `[B,1024,27,48]` | **编码前提取的真实亚 patch 高频边界**，由深层低频语义门控过滤掉非语义纹理/阴影 | ① 前端两级 **Haar DWT** 提取无损 `(LH, HL, HH)` 高频支路（`189×336` → `95×168`）；② 深层 DINO 经 **ALPF + 偏移重采样** 得平滑语义指导；③ 语义-频率交叉门控抑制伪边缘，输出逐像素/逐投影点 1024 维零初始化残差 | **零**（不扰动 DINOv2 输入与内部流形！） | **低**（**零梯度穿过 24 层 ViT！** 仅训练轻量高分小波支路与跨尺度融合，~20 GiB 适配 6 路 DITR 单卡 Batch 12！） | **核心综合候选**：同时兼得“编码前无损截留高频（避开 14×14 混叠）”与“零 ViT 显存回传 + 零预训练流形偏移 + 深层语义滤除伪边缘”！ |
| **F. 3D 跨模态融合与深度边界阻断** (`3D Depth-Barrier FreqFusion`) | 视觉特征图 + LiDAR 稀疏投影深度图 `Z(u,v)` + 40/5 cm 融合注入 | **几何深度跳变确认的真物体边界高频**（天然免疫路面斑马线、阴影等 2D 伪边缘！） | 在 3×3 内容自适应 ALPF 核权重中引入 **显式深度连续性阻断因子** $w_{ij}^{\text{geo}} = \exp(-\frac{|z_i - z_j|}{\tau_0 + \tau_1 \min(z_i,z_j)})$（未知空洞按 1 不误阻断），在低通前即阻断跨深度混合；同步在粗层(40 cm)注入低频语义、细层(5 cm)注入高分高频差异 | **零** | **低**（纯 GPU `scatter_reduce` + `unfold`，零 MMCV 依赖） | 直接回答“3D 几何深度能否过滤 2D RGB 高频噪声”；对照均匀门、打乱深度门与纯内容核 |

---

## 4. 三个落地实现方案的数学表达与网络结构规格

本轮在 [`full_training/experiments/image/frequency_guidance_positions/`](../../../full_training/experiments/image/frequency_guidance_positions/) 下完整实现以下三个直接接入真实 `_rgb_base` 与 `_ditr_base` 的方案族：

### 4.1 方案 `IMG-FREQ-01`：多位置频率引导受控对照体系（独立 RGB 50 轮，6 臂同底座）

**统一底座与直接对照**：复用 `full_training/experiments/image/_rgb_base`（nuScenes `CAM_FRONT` 稀疏投影标签、冻结 DINOv2-L/14、`378×672`、`27×48`、分类头 `1024→128→GELU→16` 共用种子 `24549500` 初值、50 轮、Batch 12、AdamW 峰值 `1e-3` + 余弦退火）。**所有 6 臂在 step 0 均严格满足 `logits ≡ base_logits`（零初始化残差，逐元素等价已由 `smoke.py` 断言）**：

1. **`ctrl_equal_capacity_nofreq`（对齐槽位无分频等容量对照）**：
   - 修复原 `rgb_feature_variants` 中 `multilayer` 用 3 槽而 `semantic_detail` 用 2 槽的混杂！本对照与 `pos_d` 均使用完全一致的 `(12, 18, 24)` 三层，每层降维 `1024→64` 后经同参数量 1×1/3×3 无分频融合，再过 64 维隐层 + 逐通道门控 + 零初始化 `64→1024` 增量。
2. **`pos_a_pre_input_wavelet`（位置 A：编码前输入小波频带调制）**：
   - 对归一化输入图像 $I \in \mathbb{R}^{B \times 3 \times H \times W}$ 做单级正交 Haar 2D 小波变换：
     $$\{I_{LL}, I_{LH}, I_{HL}, I_{HH}\} = \text{HaarDWT}(I) \in \mathbb{R}^{B \times 3 \times \frac{H}{2} \times \frac{W}{2}}$$
   - 构造低频分支 $I_{LL}$ 与三方向高频分支 $I_{HF} = [I_{LH}, I_{HL}, I_{HH}] \in \mathbb{R}^{B \times 9 \times \frac{H}{2} \times \frac{W}{2}}$，由轻量双频带调制器预测空间自适应高频增益门 $G_{HF} \in (0, 2)$ 与残差 $\Delta_{HF}$（末层零初始化），经逆 Haar 小波变换 $\text{HaarIDWT}$ 重构：
     $$\tilde{I} = I + \tanh(\gamma) \cdot \text{HaarIDWT}\big(0,\; \Delta_{HF}\big), \quad \text{step 0: } \Delta_{HF} \equiv 0 \Rightarrow \tilde{I} \equiv I$$
   - 训练期启用 `vit.set_grad_checkpointing(True)`（梯度穿越冻结 ViT，但 ViT 权重严格 `requires_grad=False`，参数组明确记录 0 个 ViT 可训练参数）。
3. **`pos_b_patch_embed_evp`（位置 B：Patch Embedding 阶段显式高频提示，EVP 范式）**：
   - **同时利用频域与空间域编码前高频**（直接来自原图 $I$，早于 14×14 切块）：
     - ① 2D rFFT 径向高频滤波：$I_{\text{fft-hf}} = \mathcal{F}^{-1}\big(M_{\text{high}}(r; r_c) \cdot \mathcal{F}(I)\big)$（保留高于截止半径 $r_c=0.15$ 的高频空间结构）；
     - ② 两级无损 Haar 小波高频金字塔能量图：$[I_{LH}, I_{HL}, I_{HH}]$；
   - 经轻量高频编码器（步幅卷积对齐至 `27×48` 网格，`C=64` 瓶颈）并投影回 `1024` 维（末层零初始化），**在 `vit.patch_embed` + `pos_embed` 之后、第 1 个 Transformer block 之前**注入：
     $$X_0^{\text{patch}} = X_{\text{pe}} + g_{\text{pe}} \odot \Delta_{\text{hfc}}(I_{\text{fft-hf}}, I_{\text{dwt-hf}})$$
   - 原 `patch_embed` 特征 $X_{\text{pe}}$ 保持原样，避免破坏 RGB 像素统计。
4. **`pos_c_shallow_vit_adapter`（位置 C：浅/中层 ViT 内部频域适配器）**：
   - 挂载于 ViT blocks `[2, 5, 11]`（1-based 第 3/6/12 层，正值 Park & Kim 低通衰减前期与中期）；
   - 将空间 token 还原为 `[B, 1024, 27, 48]`，降维至 `r=48` 后经 **纯 PyTorch 内容自适应 ALPF/AHPF** 分离低高频，再分别经独立通道缩放合并升维回 `1024`（末层零初始化）加回该层输出；
   - **工程修复**：适配器注册在外部模块容器 `model.freq_adapters`（而非 `vit.blocks.*` 内部）并通过 hook 调用，彻底隔离 `img_enc|block` 0.1× LR 正则误伤。
5. **`pos_d_post_alpf_ahpf`（位置 D：编码后内容自适应 ALPF/AHPF + 偏移重采样）**：
   - 固定冻结 DINOv2-L（零梯度穿 ViT），提取对齐的第 `(12, 18, 24)` 层特征（与无分频对照同槽位），每层降维至 64 维后应用**纯 PyTorch 内容自适应频率分解器 `ContentAdaptiveFreqFilter`**：
     - 空间自适应 3×3 低通核：$K(u,v) = \text{softmax}\big(\text{Conv}_{3\times 3}(F)(u,v)\big) \in \Delta^8$；
     - 低通：$F_{\text{low}}(u,v) = \sum_{j \in \mathcal{N}_3(u,v)} K_j(u,v)\, F(j)$（通过 `F.unfold` 向量化计算，零 MMCV 依赖）；
     - 高通：$F_{\text{high}} = F - F_{\text{low}}$；
     - 可学习边界偏移重采样：预测亚像素偏移 $\delta u, \delta v \in [-1, 1]$（零初始化），对 $F_{\text{low}}$ 做 `grid_sample` 对齐物体内部一致性；
     - 重组：`merge([F_low_aligned, F_high])` → 经同构 64 维隐层 + 逐通道门控 + 零初始化 `64→1024` 增量。
6. **`pos_e_parallel_hires_wavelet_fusion`（位置 E：编码前高分无损小波旁路 + 深层语义门控跨尺度融合）**：
   - **核心设计动机**：将“编码前截留 14×14 切块前高频”与“编码后深层语义防伪边缘门控”合二为一，**且完全不需要反向传播穿过 24 层冻结 DINOv2！**
   - 计算流：
     - **高分无损小波前端（从原图 `378×672` 直接出发）**：
       1. Level 1 Haar DWT：`378×672 → 189×336`，分离 `LL1 (3ch)` 与 `HF1=[LH1,HL1,HH1] (9ch)`；
       2. Level 2 Haar DWT on `LL1`：`189×336 → 95×168`（约 1/4 尺度，含偶数补边），得 `LL2 (3ch)` 与 `HF2 (9ch)`；同时 `HF1` 经步幅 2 卷积融合至 `95×168`，拼合为 **32 维高分高频特征图 $H_{\text{hi}} \in \mathbb{R}^{B \times 32 \times 95 \times 168}$**；
     - **深层语义低通主干（冻结 DINOv2-L）**：提取第 `(12, 18, 24)` 层，经 `ContentAdaptiveFreqFilter` 得语义一致低频锚点 $S_{\text{low}} \in \mathbb{R}^{B \times 64 \times 27 \times 48}$ 与粗层高频对比 $S_{\text{high}}$；
     - **语义条件高频去噪门控（在投影查询点 $u,v$ 处）**：
       - 在连续坐标 $(u,v)$ 双线性采出高分小波细节 $h(u,v) \in \mathbb{R}^{32}$、块内相对偏移 $(r_x, r_y) \in [-0.5, 0.5]^2$ 与深层语义 $s(u,v) \in \mathbb{R}^{64}$；
       - 用深层语义预测**高频去噪门** $g_{\text{denoise}} = \sigma(W_g [s(u,v), h(u,v), r_x, r_y]) \in (0,1)^{32}$：若当前 patch 语义为平坦道路/天空，门控可主动抑制阴影/纹理高频；若为自行车/交通锥/行人边界，门控放行亚 patch 轮廓高频；
       - 输出逐点 1024 维零初始化残差，加回末层 DINO 特征。

### 4.2 方案 `IMG-FREQ-02`：3D 深度边界阻断内容自适应频域融合（接入真实 4 级 DITR）

在 [`ditr_hook.py`](../../../full_training/experiments/image/frequency_guidance_positions/ditr_hook.py) 中实现 `DepthBarrierFreqFusion` 并通过 `install_ditr_frequency_guidance(model, api, mode=...)` 挂接于 `_ditr_base` 的 `get_image_feat`（不拆除 DITR 4 级解码器，严格同底座单变量对照）：

- **解决历史 `b3_geometry_depth_detail` 的两大缺陷**：
  1. **深度阻断移至低通核归一化之前**：在 `27×48`（或 2× `54×96`）网格上由同帧有效 LiDAR 投影点做 `scatter_reduce(amin)` 得到稀疏最近深度图 $Z(u,v)$ 与有效性掩码 $V(u,v)$；对任意 3×3 邻域偏移 $j \in \{1,\dots,9\}$，计算几何深度不连续阻断对数偏置：
     $$b_{ij}^{\text{depth}} = -\lambda_{\text{geo}} \cdot \mathbb{I}(V_i \land V_j) \cdot \text{clamp}\!\left(\frac{|Z_i - Z_j|}{\tau_0 + \tau_1 \min(Z_i, Z_j)},\; 0,\; 4\right), \quad \tau_0 = 0.6\text{ m},\; \tau_1 = 0.04$$
     其中无深度观测像素（$\neg V_i \lor \neg V_j$）的 $b_{ij}^{\text{depth}} = 0$（未知不当阻断）。然后将其加入内容自适应核 logits 再做 softmax：
     $$K_j^{\text{db}}(i) = \frac{\exp\big(a_j(i) + b_{ij}^{\text{depth}}\big)}{\sum_{m=1}^{9} \exp\big(a_m(i) + b_{im}^{\text{depth}}\big)}$$
     **物理意义**：当相邻像素跨前景小目标（如 15 m 行人）与背景建筑（45 m）时，$|Z_i - Z_j| / (0.6 + 0.04 \times 15) = 25 \to \text{clamp}=4$，$K_j^{\text{db}} \to 0$，**在低通平滑前即严格阻断跨深度前景-背景特征混合**；而在平坦路面或车辆内部 $Z_i \approx Z_j$，$b_{ij}^{\text{depth}} \approx 0$，ALPF 正常平滑类内噪声！
  2. **同初始函数受控对照（消除历史 B3 起点/梯度耦合）**：所有对照臂（`uniform_alpf` / `content_alpf` / `depth_barrier_alpf` / `shuffled_depth_alpf` / `parallel_wavelet_depth_barrier`）统一采用 $y = x + \Delta(F_{\text{low}}, F_{\text{high}}, H_{\text{hi}})$ 且末层零初始化，保证第 0 步所有组输出与基线 DITR 逐位相等。

### 4.3 方案 `IMG-FREQ-03`：空间-频域去模糊残差与分频一致性（升级历史 `M1`）

针对历史 `M1` 中 `TokenResidual`（仅 `1×1` 卷积，无空间去模糊感受野，且 `≥40 m` 模糊下反降 `-0.129`），在 `operators.py` 实现 `SpatialFreqTokenResidual`：
- 结构：`1024 → 64 (1×1)` → 并行双路：① `3×3 Depthwise Conv`（提供 3×3 token 空间去模糊上下文）与 ② `ContentAdaptiveFreqFilter`（分离低频语义与高频轮廓，由空间门控重组）→ `GELU` → `64 → 1024 (1×1, 零初始化)`；
- 损失：在投影支撑 token 上拆分为**低频一致性 + 高频边界一致性**（`0.15 · SmoothL1(LPF(y_blur), LPF(y_clean).detach()) + 0.15 · SmoothL1(HPF(y_blur), HPF(y_clean).detach())`），避免单纯全频 SmoothL1 诱导网络把清晰特征也磨平（低频化坍塌）。

---

## 5. 实验设计、直接对照、消融与反证条件

| 实验组 | 直接基线 | 关键变化（单变量） | 协议（遵循 `AGENTS.md` §3） | 机制诊断必看指标（`diagnostics.py`） | 支持 / 反证判据 |
|---|---|---|---|---|---|
| `IMG-FREQ-01` 六臂（独立 RGB） | `_rgb_base` 原块语义 & `ctrl_equal_capacity_nofreq` | 固定冻结 DINOv2-L、同一分类头初值、同数据增强；仅变频率插入位置（A/B/C/D/E） | 单卡 Batch 12，50 轮，seed `24549500`，CAM_FRONT 稀疏有效像素 mIoU | ① 各层/输出 2D FFT 低/中/高频能量比；② A/B/C 相对原冻结 DINO 的余弦漂移；③ 同 14×14 混类块内点特征方差与分类净纠错；④ 边缘 vs 纹理噪声高频响应比；⑤ 各参数组实测 LR 与梯度范数 | **支持编码前/早阶段**：B 或 E 在同块异类与小目标（`bicycle`/`traffic_cone`）显著优于 D 与 `ctrl_nofreq`，且未放大平坦噪声区误报；**反证**：若 A/B 因流形漂移低于 D，或 E 相对 `intra_patch_rgb` 无频率额外收益，则据实定级 |
| `IMG-FREQ-02`（DITR 接入） | D0（完整 4 级 DITR 50 轮）及 `content_alpf`（无深度阻断） | 保留全部 4 级 DITR，仅替换视觉特征后处理/跨尺度融合：无深度阻断 vs 深度阻断 vs 打乱深度对照 vs 平行小波+深度阻断 | 单卡 Batch 12（或双卡各 6，组内一致），50 轮，seed `24549500`，单次原点 + 10-TTA 分列 | 深度跳变区（`depth_jump`）净纠错、低通核跨深度权重均值（应显著低于无阻断组）、薄结构与 `20–40/≥40 m` IoU、单帧实测 ms 与峰值显存 | **支持深度阻断**：`depth_barrier` 在 `depth_jump` 与 `bicycle/pedestrian/traffic_cone` 优于 `content_alpf` 且显著优于 `shuffled_depth`；若与 `shuffled_depth` 持平，则否定深度几何因果性 |
| `IMG-FREQ-03`（去模糊升级） | M1 仅增强组 & 原 1×1 `TokenResidual` | 同 50% 复合退化暴露，仅将 1×1 换为 `SpatialFreqTokenResidual` + 分频一致性 | DITR 完整周期（或固定权重对比），同暴露分布，分列 clean / blur / motion_blur / dark | 高频能量恢复率（模糊输出相对清晰输出的高频谱比值）、clean 保持度、≥40 m 抗模糊净增量 | 若 ≥40 m 与未见运动模糊下的“退化增量 − 正常增量”高于原 1×1 且不伤 clean，则机制成立 |

**可能失败原因（预先登记，≥2 条）**：
1. **预训练流形敏感性（针对位置 A/B）**：即使零初始化，在 50 轮优化中改变冻结 DINOv2-L 的入口输入可能打破其自监督位置/语义对齐，导致泛化不如固定入口的 E/D。
2. **稀疏投影监督盲区（针对独立 RGB）**：nuScenes 仅 11.2% 前视点提供稀疏标签，物体视觉轮廓处稀疏标签不足可能弱化高分小波支路的边界监督信号（此时需在 3D DITR 或 Cityscapes 稠密标签下复验）。
3. **室外伪高频干扰**：夜间高噪点、树影、斑马线在 RGB 小波高频中能量极高，若语义门控欠拟合可能增加平坦背景误报。
