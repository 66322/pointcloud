# 《DINO in the Room》论文与 ditr 代码实现一致性分析报告

**分析对象**

| 项目 | 内容 |
| --- | --- |
| 论文 | *DINO in the Room: Leveraging 2D Foundation Models for 3D Segmentation*, Knaebel et al., arXiv:2503.18944v2（2025-11-20 版，21 页，含附录 A–C），收录 3DV 2026 |
| 代码 | `https://github.com/RWTHVision/ditr.git`，本地克隆 `D:/大论文/ditr_repo`，浅克隆 HEAD = `f66d1da`（README News：2026-03-16 Code release），基于 Pointcept |
| 本地文件 | `D:/大论文/论文/dino in the room.pdf`（全文文本已抽取至 `D:/大论文/ditr_repo/_paper_text.txt`） |
| 分析方法 | 论文全文逐段解析 + 仓库静态代码审阅（模型/数据/配置/训练器/权重加载），**未实际执行训练或推理**（本机无对应数据集与 GPU 环境） |

**证据标注约定（全文强制使用）**

- **【论文】**：论文正文或附录中的明确文字表述、公式、表格数字。
- **【代码】**：仓库中可定位到具体文件与行号的实现事实。
- **【推断】**：基于上述两类证据的分析、归因或预测，**不是**论文结论，也非运行验证结果。

> 重要前提：代码发布时间（2026-03）晚于本报告所用 PDF 版本（2025-11 v2），且 README 已列出 DINOv3 权重与 3DV 2026 收录信息。因此部分"不一致"更可能是**代码对应更新后的 camera-ready 实验配置，而 PDF 是早期 v2**，而非实现错误。下文逐条区分"实质冲突""配置缺失""版本漂移"三种性质。

---

## 1. 论文要解决的核心问题与任务设定

**【论文】**（p1–p2、§1、§5）

- **问题**：2D 视觉基础模型（VFM，如 DINOv2）在 2D 分割中已是标准范式，但 3D 语义分割的主流方法仍使用**从零训练**的专用 3D backbone（PTv3、MinkUNet 等）。3D 数据集规模比 2D 小若干数量级，尚不存在通用 3D 基础模型；而 3D 点云采集过程（RGB-D 视频重建、车载 LiDAR+相机）**天然附带配准图像**与 2D–3D 对应关系，这一信息源被浪费。
- **任务**：3D 点云语义分割（per-point class logits），同时覆盖**室内**（ScanNet / ScanNet200 / ScanNet++ v2 / S3DIS）与**户外**（nuScenes / SemanticKITTI / Waymo），指标 mIoU。
- **两个子设定**：
  1. **DITR（injection）**：训练与推理均有配准图像可用；只使用**未标注**图像，不使用 2D 分割标签。
  2. **D-DITR（distillation）**：推理时**只有点云**；预训练阶段借用图像，把 2D VFM 知识蒸馏进纯 3D backbone，之后常规微调，推理零额外开销。
- **作者给出的选型建议**（p2）：有图像优先用 injection，否则用 distillation。

**【代码】** 与这一设定完全对应：注入路线由 `PT-v3m1-image` + `DefaultSegmentorV2` 实现，蒸馏路线由 `DefaultDistiller` + 纯 `PT-v3m1` 实现，两者是**互不复用**的两套模型/配置（`pointcept/models/point_transformer_v3/point_transformer_v3m1_image.py:197`；`pointcept/models/default.py:85`；`configs/nuscenes/distill-pt-v3m1-0-distill.py:17-18`）。

---

## 2. 论文的解决思路、关键模块与融合机制

### 2.1 DITR 注入路线（论文 §3.1、Fig. 2）

**【论文】** 数据流为三段：`提取 2D 特征 → 2D-to-3D Mapping → 3D Feature Fusion`。

1. **2D 特征提取**：K 个已标定相机 $\{(I_k,K_k,T_k)\}$，每张图过**冻结**的 DINOv2 ViT，得 patch 级特征图 $F_k \in \mathbb{R}^{H/P \times W/P \times D_{2D}}$。
2. **2D-to-3D Mapping**（p3–p4）：点 $p_i$ 经 $q_i^k=T_k(p_i,1)$、$K_k q_i^k$、透视除法得 $(u_i^k,v_i^k)$；视锥裁剪（$u\in[0,W), v\in[0,H), z>0$）后取 patch 索引 $(\lfloor u/P\rfloor,\lfloor v/P\rfloor)$ 直接取特征（**不做双线性插值**，作者称实测更优）。**多视角可见时随机选一个**；**任何视角都不可见则赋全零向量**。作者还明确说"多视角聚合效果不如随机选择"。
3. **3D Feature Fusion**（p4–p5）：3D backbone 体素化后为 U-Net 层级 $l=1..L$。对 $X_{2D}\in\mathbb{R}^{M\times D_{2D}}$ **反复 max pooling** 得到各层 $X^l_{2D}$；在第 $l$ 个 decoder block 的 skip connection 处做

$$f^D_l(\uparrow X^D_{l+1}) \;+\; f^E_l(X^E_l) \;+\; f^{2D}_l(X^l_{2D})$$

其中每个 $f$ 为 **Linear → BatchNorm → GELU**，`+` 为逐元素相加；最后 $X^D_1$ 接线性分割头。论文强调"在所有 decoder 分辨率上都能拿到 2D 信息"。

4. **附录 A 的额外约束**（p12）：室内用 RGB-D 深度做遮挡剔除（投影深度与传感器深度差 > **20 cm** 剔除），并过滤 < **1 m**、> **4 m** 的点；图像 resize 到与 DINOv2 预训练相近的 token 数；训练随机选 10 帧、验证选 10 帧时间等距帧；图像增强为水平翻转 + color jitter。

### 2.2 D-DITR 蒸馏路线（论文 §3.2、Eq. 1）

**【论文】** 只用点云过 3D backbone，**把最后的线性层改成回归 DINOv2 特征**，在可见点集合 $V$ 上最小化余弦损失：

$$\mathcal L_{\text{cosine}}=\frac{1}{|V|}\sum_{i\in V}\left[1-\frac{x_i^{pred}\cdot x_i^{2D}}{\|x_i^{pred}\|\|x_i^{2D}\|}\right]$$

预训练后**丢弃回归头、换成标准分割头**，在目标数据集上常规微调。多数据集联合预训练时不需任何标注，且"为每个数据集维护独立的 BatchNorm 层"（§3.2 Multi-Dataset Training，沿用 PPT [64] 做法）。

### 2.3 实验配置要点

**【论文】**（§4.2、附录 A）

| 项 | 室内 | 户外 |
| --- | --- | --- |
| 3D backbone | PTv3（保留默认结构与超参） | 同左 |
| 图像骨干 | **ViT-L**（ViT-L 与 ViT-g 相当，省显存） | **ViT-g**（更大模型提升明显） |
| 视角数 | 训练随机 10 / 验证等距 10 | 全视角：Sem.KITTI 1 / Waymo 5 / nuScenes 6 |
| 图像分辨率 | ScanNet 420×560；S3DIS 518×518 | nuScenes 378×672；Sem.KITTI 378×1246；Waymo 308×672 |
| 训练 | bs 12，ScanNet(200) 800 ep / S3DIS 3000 ep / SN++ 400 ep（6 m 瓦片，stride 3 m），AdamW + 1cycle，max lr 6e-3，peak 5% | bs 12，50 ep，max lr 2e-3，peak 4% |
| 体素 | 2 cm | 5 cm |
| 蒸馏 | ScanNet + Structured3D 联合，**160k steps** | nuScenes + Sem.KITTI + Waymo 联合，**350k steps** |
| 开销 | ViT-L + 10 视角：训练 12→15 h（2×H100），推理 41→76 ms/场景，显存 1.4→5.6 GiB | — |

---

## 3. 相对论文引用的先前工作：创新点、优势与局限

**【论文】** 论文把相关工作分为三类并在 p2–p3、p6–p8 做了对照：

| 类别 | 代表工作（论文引用） | 论文指出的差异 / 本文创新 |
| --- | --- | --- |
| 3D 分割 backbone | MinkUNet [9]、PTv1/v2 [73,61]、PTv3 [63]、Sonata [65] | Sonata 把 PTv3 参数量扩 3 倍并做 3D 自监督、扩大 3D 语料；本文**不扩大 3D 模型**，改为直接引入 2D VFM 特征。p6 强调 DITR 用 ViT-S 时（含冻结 DINOv2）总模型量仍只有 Sonata 的一半，却超过 Sonata |
| 2D–3D 融合（室内） | VMVF [28]、BPNet [19]、DVA [46]、ODIN [22]、DMF-Net [67] | 这些方法多用 2D 分割标注（VMVF/ODIN 标注 `*`）、或为单领域设计、或需联合训练 2D/3D 网络；DITR **只用未标注图像**、单一 3D 网络、且**首次同时适用于室内与户外**。Tab 5 直接复现并比较了这些方法的注入位置 |
| 2D–3D 融合（户外） | 2DPASS [66]、MSeg3D [31]、LCPS [72]、4D-Former [2]、EPMF [56] | 多用相机+LiDAR 联合训练或复杂对齐模块；DITR 的 2D 分支是**冻结、无梯度、可替换**的 |
| 2D→3D 蒸馏 | [66]、[32,49]、[8]、[34,35]、ScaLR [40] | 已有方法面向 zero-shot / 少标注 / linear probing，论文称"在 100% 标注数据上微调时常无增益，且达不到 SOTA"；D-DITR 定位为**SOTA 模型的预训练初始化**，且在**稠密室内场景**同样有效 |
| VFM 能力蒸馏 | OpenScene [39]（CLIP）、[20,37]（SAM 掩码伪标签） | 那些方法目标是 zero-shot/开放词汇等特定能力；本文要的是通用的、可迁移到任意 3D 任务的语义点特征 |

**【论文】明确宣称的优势**：SOTA 结果（ScanNet 80.5 / ScanNet200 41.2 test 44.9 / S3DIS 74.1 / SN++ 52.5；nuScenes 84.2 / Waymo 73.3）、ScanNet200 hidden test +7.1 mIoU、nuScenes +2.4、无需 2D 标签、VFM 可替换（Tab 6 显示 DINOv3 ViT-L 在 ScanNet200 达 42.3）、蒸馏在标签稀缺时优势更大（Tab 7：1% 数据 +8.1）、蒸馏对不可见点也有效（Tab 8）。

**【论文】自己承认的局限**：推理需要配准图像 + DINOv2 前向，训练/延迟/显存开销显著（§4.5）；图像覆盖不足时增益受限（Sem.KITTI 单相机只有 18.9% 标注点可见，Tab 2 仅 69.0）；nuScenes 训练时总看全 6 视角，推理缺视角会明显退化（Tab 9）；[cls] token 注入仅有微弱室内增益、户外无效，故放弃。

**【推断】论文未充分讨论、但由代码与实验数据可推出的局限**：

1. 方法收益**强依赖 2D–3D 标定的可得性与质量**。论文把它写作"数据集天然附带"，但代码显示每个数据集的对应关系生成方式都不同（见 §5.2），这实际上是一个不小的工程前置条件。
2. 注入是**可见性稀疏**的：不可见点拿零向量，却仍参与 BatchNorm 统计与相加。Tab 8 中"不可见点也有提升"被解释为全局上下文，**【推断】**另一种解释是 3D 网络通过 BN/attention 间接吸收了 2D 分支带来的分布变化，两种方法学解释在论文中未被分离验证。
3. 所有主结果绑定 PTv3 + DINOv2 这一组合；"generally applicable" 的普适性主张在论文里只用 MinkUNet 蒸馏（Tab 7）间接支撑，**【代码】**注入路线并未在其他 backbone 上实现（§5.4）。

---

## 4. 代码侧的方法重建（模块 → 文件 → 行号）

**【代码】** 从入口往下的数据流：

```
configs/$DATASET/semseg-pt-v3m1-0-image.py
  └─ DefaultSegmentorV2 (models/default.py:44)
       ├─ backbone: PT-v3m1-image (point_transformer_v3m1_image.py:197)
       │    ├─ get_image_feat(img_enc, data_dict)        utils.py:5
       │    │    └─ FrozenDINOv2 (dinov2.py:54)  → feat_map (B,CAM,C,H/P,W/P), cls_token, patch_size
       │    ├─ assign_image_feat(...)                    utils.py:22  → image_feat (N, D2D)
       │    ├─ Embedding → enc (SerializedPooling 同时 max-pool image_feat)  :291-345, :136-139
       │    └─ dec (每层 SerializedUnpooling 注入)       :348-397, :150-194
       └─ seg_head: Linear(64, num_classes)             default.py:54
data_dict: dataset.get_data() → image / image_coord / image_mask / offset
           → transforms (ImageResize / Flip / Jitter / GridSample / Collect)
           → point_collate_fn (mix3d, utils.py:46-58)
```

蒸馏入口：

```
configs/$DATASET/distill-*.py
  └─ DefaultDistiller (models/default.py:85)
       ├─ img_enc = FrozenDINOv2                        :101
       ├─ proj = Linear(backbone_out_channels, D2D)     :110
       ├─ backbone: PT-v3m1 (纯 3D) 或 SpUNet-v1m1-distill
       ├─ target = assign_image_feat(...)               :167
       └─ pred = proj(point.feat); msk = point.image_mask.any(1); CosineLoss :176-185
```

微调入口（README:63-66）：`weight=exp/.../model_last.pth` 加载到 `semseg-pt-v3m1-0-base`；`CheckpointLoader` 默认 `strict=False`（`pointcept/engines/hooks/misc.py:212-242`），因此 `module.backbone.*` 被继承、`module.proj.*` 成为被忽略的 unexpected key、`module.seg_head.*` 为随机初始化的 missing key —— **【代码】这正是论文"丢弃回归头、换分割头"的实际实现方式，并非显式模块替换**。

---

## 5. 一致性核对：逐项对照与差异清单

### 5.1 一致的部分（可作为复现基线信任）

| # | 论文表述 | 代码证据 | 判定 |
| --- | --- | --- | --- |
| C1 | 冻结 DINOv2，只提 patch 特征 | `dinov2.py:72-74` `.requires_grad_(False)` + `.eval()`；`FrozenDINOv2` 甚至不是 `nn.Module`（注释明说为减小 checkpoint）；配置 `dinov2_frozen=True`（`configs/waymo/semseg-pt-v3m1-0-image.py:51` 等） | ✅ 一致 |
| C2 | patch 级直接取值，非双线性插值 | `utils.py:43` `image_coord / patch_size`，`:69-70` `.int()` 索引 gather | ✅ 一致 |
| C3 | 视锥裁剪、不可见点全零 | `datasets/utils.py:79-92`；`utils.py:50-54` `new_zeros(N_i, C)`（默认 `missing_feature_embedding=None`） | ✅ 一致 |
| C4 | 室内遮挡/距离过滤 20 cm、1–4 m | `datasets/scannet.py:140-149`、`structure3d.py:147-155` 传 `min_distance=1.0, max_distance=4.0, error_margin=0.2` | ✅ ScanNet/Structured3D 一致 |
| C5 | 多尺度 max pooling 生成 $X^l_{2D}$ | `point_transformer_v3m1_image.py:136-139` 在 `SerializedPooling` 里用**与 3D 特征相同的 cluster/inverse** 对 `image_feat` 做 `reduce="max"` | ✅ 语义一致（但实现耦合，见 D3） |
| C6 | 三分支 Linear+BN+GELU 相加，注入全部 decoder 层 | `SerializedUnpooling:163-178`（三条 `PointSequential` 各 Linear→BN→GELU），`:190` `parent.feat + point.feat[inverse] + image_feat`；`:354-371` 4 个 decoder stage 均构造注入 | ✅ 一致 |
| C7 | 蒸馏：余弦损失、仅可见点、纯 3D backbone | `losses/misc.py:238-248` `CosineLoss = mean(1 - cos)`；`default.py:178-184` `image_mask.any(1)`；蒸馏配置 backbone 为 `PT-v3m1`（非 image 版） | ✅ 一致 |
| C8 | 图像分辨率、视角数、训练/验证采样策略 | 各 `ImageResize` 与附录 A 逐字吻合；`scannet.py:115-122` val 等距 / train `np.random.choice`；`configs/*/*image*.py` 中 `with_images=10`；户外 `nuscenes.py:94` 遍历全部 cams | ✅ 一致 |
| C9 | 优化超参、体素尺寸、损失 | `configs/scannet200/semseg-pt-v3m1-0-image.py:62-72, 118`（bs 12 / 800 ep / AdamW / 1cycle 6e-3 / pct_start 0.05 / grid 0.02 / CE+Lovasz） | ✅ 一致 |
| C10 | 图像增强（翻转 + color jitter） | `transform.py:1342-1388` + 配置中的 `ImageColorJitter`、`ImageRandomHorizontalFlip`、`ImageNormalize` | ✅ 一致 |

### 5.2 对应不上的部分

> 判定分级：**A = 实质冲突**（实现与文字描述不同，会改变方法含义）；**B = 复现缺口**（论文报告的实验在仓库里没有可运行配置）；**C = 未文档化的实现细节/版本漂移**（论文没写，但不改变主结论）。

| # | 项目 | 【论文】 | 【代码】 | 级 | 对方法理解与复现的影响 |
| --- | --- | --- | --- | --- | --- |
| **D1** | **多视角可见点的特征选择** | p3/p4：「If $p_i$ is visible in multiple images, we **randomly select one** of them」；并称"多视角聚合不如随机选择" | `utils.py:56-71`：按相机序号 `j` 循环，`point_image_feat_i[image_mask_ij] = ...` **反复覆盖 → 最后一个可见视角胜出**（last-wins）。全仓无逐点随机选视角的代码（grep `random` 只命中帧采样、pooling order） | **A** | **训练时**因 `scannet.py:119`/`s3dis.py:90`/`structure3d.py:108` 用 `np.random.choice` 打乱帧序，随机排列下"最后一个可见视角"在分布上近似等价于逐点均匀随机；**但验证/测试**（`scannet.py:115-117` 等距顺序）与**户外**（`nuscenes.py:94` 固定字典序、`waymo.py:80` 固定编号、Sem.KITTI 单视角）是**确定性的"时间最新帧/最后一个相机"优先**。这造成训练—推理选择策略不一致，直接影响 Tab 1/2 数字的复现，也让论文"随机选择优于聚合"的结论无法从代码严格复现（代码既没实现聚合，也没实现逐点随机） |
| **D2** | **"一般适用"的注入架构** | §3.1/§5：DITR 是 "generally applicable approach"，对 U-Net 型 3D backbone 通用；Tab 7 还用 MinkUNet 做蒸馏 | 注入分支**只实现在 `PT-v3m1-image`**。`SpUNet-v1m1-distill`（`spconv_unet_v1m1_distill.py:91-292`）虽调用 `get_image_feat`/`assign_image_feat`，但只把结果存进 `input_dict["image_feat"]` 作蒸馏 target，**没有任何注入卷积/相加分支**；`SpUNet-v1m1` 注入版不存在 | **A/B** | 读者若按"可插拔模块"理解会误判改造成本：注入实际**深度绑定 PTv3 的 serialized pooling / pooling_parent / inverse 索引**，迁移到 MinkUNet/OctFormer 需重写池化索引对齐逻辑。且 MinkUNet 的 DITR（非蒸馏）结果论文未报告、代码也不支持 |
| **D3** | **多尺度 2D 特征的生成方式** | p4：「we **repeatedly apply max pooling to $X_{2D}$**, obtaining $X^l_{2D}$」——读起来像对 2D 特征的独立预处理 | `SerializedPooling:136-139` 把 `image_feat` 挂在 `Point` 上，随 backbone 的 serialized code 聚类一起池化；`SerializedUnpooling:189` 从 `parent.image_feat` 取用 | **C（理解偏差）** | 数值上等价（共享同一分组索引），但**语义上**：2D 特征的层级划分由 3D 序列化顺序（`order=("z","z-trans","hilbert","hilbert-trans")` + `shuffle_orders=True` 随机打乱）决定，而非几何网格。这意味着不同 `order` 选择会改变 2D 特征的空间聚合结果，论文未提及该耦合，复现时必须锁定 PTv3 的 serialization 设置 |
| **D4** | **主干 VFM 型号与论文主结果** | §4.2：户外「we opt for the largest **ViT-g**」；Tab 2 nuScenes 84.2 / 85.1 为 ViT-g 结果；README Model Zoo 列 ViT-S/B/L/g 四档 | 所有注入配置 `dinov2="large"`（`grep dinov2= configs/` 共 18 处，仅 `configs/scannet200/distill-spunet-v1m1-0-st-sc-distill.py:31` 为 `"giant"`） | **B** | 用仓库默认配置训练户外只能得到 Tab 6 中 ViT-L 的 83.1（nuScenes）而非论文主结果 84.2；Tab 6 的 ViT-S/B/g 尺寸消融无配置。`dinov2.py:13-20,58-65` 允许传任意 timm 模型名，所以**可手工改配置**，但仓库没给 |
| **D5** | **Tab 6 的其它 VFM（DINOv3 / SigLIP2 / AIMv2 / IN21k ViT-L）** | p8 Tab 6 报告 5 种预训练；p2/p8 称 VFM 是 "drop-in replacements"；README:75,81 已发布 DINOv3 权重 | 仓库中**没有任何**含 `dinov3`/`siglip`/`aimv2`/`augreg_in21k` 的配置文件（`grep` 仅命中 README 与 `dinov2.py` 注释示例） | **B/C** | `dinov2.py` 用 `timm.create_model(..., global_pool="")` 并统一按 `num_prefix_tokens` 切 patch token，**【推断】**对输出序列结构不同的模型（SigLIP2/AIMv2 的 prefix token 数、是否含 register）需要逐模型验证；论文"drop-in"的可复现性缺少配置级证据 |
| **D6** | **ScanNet++ 图像注入实验** | §4.1/p6 Tab 1：SN++ test 52.5，比次优 +3.0；附录 A 说明 6 m 瓦片训练 400 ep；README:9 称赢下 CVPR 2025 ScanNet++ challenge | `configs/scannetpp/` 8 个配置**全是 3D-only / PPT**；`datasets/scannetpp.py` 完全没有 `with_images` 参数、不加载 `image`/`image_coord`/`image_mask` | **B** | 论文室内最强论据之一在代码中**完全无法复现**；也没有 SN++ 的 2D 数据预处理脚本（README Data 段只讲 ScanNet 与 S3DIS） |
| **D7** | **Tab 5 注入位置消融** | p7 比较 5 种注入位置（encoder 前 / 双 U-Net 之间 / 全部 decoder / 仅最后 decoder / decoder 后）+ `[cls]` token 注入 decoder | 代码中注入位置**硬编码**在 `SerializedUnpooling`（每层都加），无开关、无配置变体；`configs/{semantic_kitti,waymo}/semseg-pt-v3m1-0-image-self-attn-{bottleneck,dec,last}.py` 共 6 个文件引用 `type="PT-v3m1-image-self-attn"`，但 `pointcept/models/point_transformer_v3/` 只注册了 `PT-v3m1` 与 `PT-v3m1-image` 两个类（`grep register_module`） | **B** | 6 个 self-attn 配置是**孤儿配置，运行会抛 `KeyError: PT-v3m1-image-self-attn is not in the models registry`**（`registry.py:41-43`）；`default.py:251,259` 残留 `qkv_cls_token` 字符串，说明该模型曾存在但发布时被移除。**Tab 5 的整组消融与 `[cls]` token 结论无法复现**，而这组消融恰是论文"必须在多层注入"这一核心设计结论的唯一支撑 |
| **D8** | **Tab 9 图像数量/选择策略消融** | p13 Tab 9：0/1/3/6/10 张图、random vs eq.dist.、6 图训练 vs 10 图训练 | `transform.py:1391-1411` 提供了 `ImageRemove`（按索引删视角或保留 1 张全 False 掩码），但 `grep` 显示**没有任何配置引用它**；也没有 `with_images=6` 的训练配置 | **B** | 论文关于"训练看更少图、推理更鲁棒"的结论无配置可复核；复现需自行编写 transform 组合 |
| **D9** | **多数据集蒸馏的 per-dataset BN** | §3.2：「Following prior multi-dataset work [64], we maintain **separate batch-normalization layers per dataset**」 | 主 D-DITR 多数据集配置 `configs/scannet200/distill-pt-v3m1-0-st-sc-distill.py:68` 与 `configs/nuscenes/distill-pt-v3m1-0-nu-sk-wa.py:50` 均为 **`pdnorm_bn=False`**；只有 PPT 对照配置（`*-st-sc-ppt.py:68`、`semseg-pt-v3m1-0-nu-sk-wa-decouple.py:8`）才 `pdnorm_bn=True`。`conditions` 在前者为 `None`，后者设了但 `head_decouple=False` | **A** | 论文的方法描述与发布的主配置**直接冲突**。PDNorm 机制本身存在（`point_transformer_v3m1_base.py:586-604`），但 D-DITR 最终配置未启用。**【推断】**可能是论文写的是早期设置而最终版去掉了，或该描述仅适用于标注微调阶段；无论哪种，按论文文字复现会得到一个不同的模型，且无法判断 +2.4/+2.3 mIoU 增益中有多少来自 per-dataset BN |
| **D10** | **蒸馏训练预算：steps vs epochs** | 附录 A：室内 **160k steps**、户外 **350k steps**，bs 12 | 配置为 `epoch=800`（`st-sc-distill.py:83`）、`epoch=300`（spunet）、`epoch=50`（`nu-sk-wa.py:65`、`nuscenes/distill...:59`）；`default_runtime.py` 只支持 `epoch`/`eval_epoch`，无 `max_steps` | **B/C** | 需按数据集规模与 `MultiDatasetTrainer` 的 `loop` 采样权重自行换算；仓库未提供换算表或等效 step 日志。**【推断】**epoch 数是按各数据集样本量折算过的，但缺日志无法核对，是复现训练量的实质性不确定源 |
| **D11** | **室内距离过滤的统一性** | 附录 A（Indoor 段）笼统写"points closer than 1 m or farther than 4 m are filtered out" | ScanNet/Structured3D 有 1–4 m；**S3DIS 预处理脚本** `preprocessing/s3dis/prepare_raw_data.py:89-97` 为 `min_distance=None, max_distance=None`，只有 `error_margin=0.2`；户外 nuScenes/Sem.KITTI **无任何深度/遮挡检查**（`nuscenes.py:103-105`、`semantic_kitti.py:115-117` 不传 `depth`）；Waymo 用预计算 `image_mask.npy`（`preprocessing/waymo/preprocess_waymo.py:349`） | **A/C** | 论文的"通用规则"实际是**分数据集的三套实现**：在线投影+深度检查（ScanNet/Structured3D）、离线预计算 mask+深度检查（S3DIS）、离线预计算 mask（Waymo）、在线纯视锥投影（nuScenes/Sem.KITTI）。户外未做遮挡剔除意味着**被前景遮挡的背景点可能拿到错误的 2D 特征**；这会影响 Tab 8 可见/不可见点分析与 Tab 2 数字的归因 |
| **D12** | **特征赋值掩码与蒸馏损失掩码的一致性** | Eq.(1) 的 $V$ 定义为"至少在一个相机中可见的点" | `utils.py:60-64` 有注释 `temporary fix`：因增强/缩放产生越界坐标，**临时**用 `logical_and` 收紧 `image_mask_ij`，但**不回写** `data_dict["image_mask"]`；`default.py:178-181` 仍用原始 `point.image_mask.any(1)` 取 $V$ | **A（潜在数值缺陷）** | 被临时剔除的点其 `target` 保持为全零，`CosineLoss` 计算 `1 - cos(pred, 0)`（PyTorch `CosineSimilarity` 加 eps 后约为 0，loss≈1）→ 产生无意义恒定梯度，污染蒸馏。**【推断】**影响幅度取决于越界点比例，通常很小，但会造成复现时的数值不稳定与论文未说明的梯度项 |
| **D13** | **MinkUNet 蒸馏（Tab 7）配置可用性** | p8 Tab 7：ScanNet limited reconstructions，MinkUNet backbone，1%/5%/10%/20%/100% 数据 | `configs/scannet200/distill-spunet-v1m1-0-distill.py:15-29` 与 `distill-spunet-v1m1-0-st-sc-distill.py:23-37` 给 `DefaultDistiller` 传了 `levels` / `image_feature_channels` / `pred_ln`，`backbone_out_channels` 是 tuple，**且缺少必填参数 `dinov2`**；而 `DefaultDistiller.__init__` 签名（`default.py:86-99`）不含前三个参数且要求 `dinov2` 为 int 通道输入 | **B** | 这两份配置与当前代码**不兼容，直接构造会 TypeError**（`pointcept/utils/registry.py:36-56` 的 `build_from_cfg` 是 `obj_cls(**args)`，既不补齐缺省参数也不过滤多余参数）。`distill-spunet-v1m1-0-st-sc-ppt.py:31-40` 才是兼容版本。Tab 7 的 D-DITR 数字无法用发布配置复现。另外 `SpUNet-v1m1-distill.forward:250-253` 内部已跑一次 DINOv2，wrapper `default.py:164-167` 再跑一次，**存在重复前向** |
| **D14** | **推理阶段的特征提取时机** | Fig. 2 与 §3.1 的叙述顺序（"we first extract 2D image features … then inject"）容易被理解为离线预处理；§4.5 报告 41→76 ms、1.4→5.6 GiB | `point_transformer_v3m1_image.py:400-405` 把 `get_image_feat` 放在 **模型 forward 的第一步**，即每个 batch 在线跑 ViT（10 张图）；`dinov2.py:9,54` 用 `torch.compile(fullgraph=True)` 加速但**无缓存层**；`engines/train.py:183` 的 `torch.autocast` 覆盖整个 forward，冻结 ViT 也在 AMP 精度下运行 | **C（但影响性能归因）** | 论文报告的资源开销是"在线 ViT 推理"的成本，而非不可避免的方法成本：验证集固定 10 帧理论上可离线缓存。AMP 精度对 frozen ViT 输出的影响论文未说明，是跨环境复现的隐藏变量 |
| **D15** | **Sem.KITTI 单数据集蒸馏** | p6 Tab 4 注：「Sem.KITTI is **excluded** from single-dataset pretraining due to its single-camera setup」 | 仓库提供 `configs/semantic_kitti/distill-pt-v3m1-0-distill.py`（272 行，含完整 train/val/test 配置） | **C** | 代码提供了论文明确说未做的实验配置；**【推断】**可能是开发期遗留，读者可能误以为 Tab 4 的 "—" 可以以此配置补上 |
| **D16** | **论文未描述的代码能力** | — | `default.py:218-341` `TeacherStudent`（多层特征蒸馏，`distill_decay`）、`with_cls_tokens` 的 cls-token 蒸馏损失（`default.py:187-209`）、`head_decouple`（每数据集独立回归头）、`dinov2_missing_embedding`（可学习"缺失"向量，`point_transformer_v3m1_image.py:242-248`）、`dinov2_drop`（`nn.Dropout1d`，`:166`）、`dinov2_frozen=False` 可训练 ViT、`param_dicts` 里对 `img_enc`/`block` 关键字单独设低学习率、`mix_prob=0.8` 的 Mix3D + `unmix3d_offset`（`utils.py:36-40`） | **C** | 这些选项全部在发布配置中关闭或为默认值（`with_cls_tokens=None`、`head_decouple=False`、`dinov2_missing_embedding=False`、`dinov2_drop=0.0`），因此**不改变主结果**；但它们说明发布代码是**超集**：论文"不可见点赋零"其实是众多选项之一。Mix3D 会合并两个场景的 batch，`assign_image_feat` 需按 `unmix3d_offset` 拆分图像特征——这条数据流在论文中完全未提，却是默认开启的增强（`mix_prob=0.8`） |

### 5.3 差异的性质归类

**【推断】** 按成因分开，可避免把"版本漂移"误判为"实现错误"：

- **实质冲突（需向作者确认或自行实验裁决）**：D1（多视角选择）、D9（per-dataset BN）、D11（过滤规则）、D12（掩码回写）。
- **复现缺口（代码发布了，但论文实验跑不起来）**：D4、D5、D6、D7、D8、D10、D13。这些是**本次核对最有价值的部分**：论文主表（Tab 1 SN++、Tab 2 ViT-g、Tab 5、Tab 6、Tab 7、Tab 9）中至少 6 组数字在仓库里没有一一对应的可运行配置。
- **架构理解偏差 / 未文档化细节**：D2、D3、D14、D15、D16。不改变主结论，但会显著影响"方法能不能照搬"的判断。

---

## 6. 可优化提升方向

每条均给出：依据 → 改进理由 → 预期收益 → 潜在代价 → 证据等级。**收益均为【推断】**，非实测。

### 6.1 网络结构

| 方向 | 依据 | 理由 | 预期收益 | 潜在代价 | 等级 |
| --- | --- | --- | --- | --- | --- |
| **N1 用门控/可见性感知融合替代硬相加** | 【代码】`SerializedUnpooling:190` 三个投影后直接相加，无门控；【论文】Tab 8 显示不可见点也提升，但论文未分离"全局上下文"与"BN 统计被零向量扰动"两种解释 | 约 43%–81% 的点（ScanNet200 10 帧覆盖 56.7%，Sem.KITTI 仅 18.9%，Tab 9/Tab 8）拿零向量，与真实 DINO 特征分布差异极大，却共享同一 BN；注入权重对所有点恒定 | 减少零特征对 BN/特征尺度的污染；让模型按可见性、置信度自适应决定 2D 分支权重；**【推断】**对低覆盖数据集（Sem.KITTI、S3DIS）收益最大 | 额外参数与逐点计算；门控可能退化为恒等；需重做 Tab 5/8 消融才能归因 | 论文+代码 |
| **N2 系统化评估"缺失特征"表征** | 【代码】`dinov2_missing_embedding` 已实现（可学习向量 + `trunc_normal_`）却默认关闭；【论文】明确说赋全零 | 全零是"无信息"但也是一个**特定数值点**，BN/GELU 会把它当成合法输入；可学习向量或 visibility mask 拼接能让网络显式知道"此点无 2D 观测" | 可能提升不可见点的分割（Tab 8 中 ScanNet200 invisible 39.7 vs visible 41.5，仍有 1.8  gap）；与 N1 互补 | 增加一组超参；若论文的全零设计是刻意让 2D 分支"缺席"，改动可能反噬；需要新消融 | 论文+代码 |
| **N3 层级 2D 特征聚合方式** | 【代码】`SerializedPooling:136-139` 用与 3D 相同的 `max` reduce；【论文】p4 "repeatedly apply max pooling" | max 只保留单个最响 patch，丢掉区域内语义分布；且层级划分由序列化顺序（含随机 `shuffle_orders`）决定（D3），不是几何网格 | 改为 max+mean 拼接、可学习跨层聚合或几何网格池化，可提升细粒度类别（ScanNet200 200 类）的区分度，并消除对 serialization order 的隐式依赖 | 破坏与 backbone pooling 索引共享的简洁实现，需自己维护 2D 特征的点索引；显存与计算上升 | 论文+代码+推断 |
| **N4 降低 2D 投影头的冗余** | 【代码】4 个 decoder stage 各自 `Linear(D2D→C_l) + BN + GELU`（`:165-178`）；ViT-g 时 $D_{2D}=1536$ | 同一份 $X_{2D}$ 被 4 次独立投影；共享一个低秩/适配器瓶颈再分发，可显著减参 | 参数与显存下降，对论文 §4.5 报告的 5.6 GiB 有缓解；可能带来轻微正则化收益 | 层级特化能力下降；需验证是否损伤 Tab 5 的"多层注入"优势 | 代码+推断 |
| **N5 把注入做成可插拔模块** | 【论文】"generally applicable"；【代码】只有 PTv3 实现（D2） | 当前注入深度耦合 `pooling_parent`/`inverse`；抽象为"按任意 backbone 的下采样索引对齐 2D 特征"的通用模块，才能真正验证普适性主张 | 可迁移到 MinkUNet/OctFormer/Swin3D，扩大方法适用范围；也便于和 Sonata 等更大 3D backbone 组合 | 工程量大；需要处理不同 backbone 的池化语义 | 论文+代码 |

### 6.2 数据处理流程

| 方向 | 依据 | 理由 | 预期收益 | 潜在代价 | 等级 |
| --- | --- | --- | --- | --- | --- |
| **P1 离线预提取/缓存 DINOv2 patch 特征** | 【代码】D14 在线逐 batch 跑 ViT；【论文】§4.5 训练 12→15 h、推理 41→76 ms、显存 1.4→5.6 GiB | val/test 的 10 帧是**确定性**的（`scannet.py:115-117`），其特征完全可预算；训练帧随机但可先固定候选帧池 | **【推断】**推理阶段可基本消除 ViT 开销，使 DITR 接近 3D-only 的延迟/显存，直接削弱论文自认的最大局限；训练约省 3 h/800 ep 的 ViT 部分 | 磁盘占用（每场景 10 帧 × ~37² patch × 1024 维 fp16 ≈ 数十 MB）；与随机视图增强/在线图像增强不兼容；需重写 dataset 与 transform 管线；缓存与 VFM 版本强绑定 | 代码+论文 |
| **P2 显式逐点随机选视角 + 视角质量加权** | 【代码】D1 last-wins；【论文】"randomly select one" 且称聚合更差 | 消除训练/推理策略不一致；进一步可用深度一致性、入射角、遮挡状态、patch 清晰度给可见视角加权，而非纯随机 | 复现论文描述；减少"时间最后一帧/字典最后一个相机"的系统性偏置；**【推断】**对 nuScenes 多相机重叠区域与 ScanNet 长序列有稳定增益 | 加权需要额外几何信息；随机性需固定种子才可复现；可能推翻论文"随机优于聚合"的结论 | 论文+代码 |
| **P3 户外补遮挡/深度一致性检查** | 【代码】D11 户外只做视锥裁剪；【论文】附录 A 只在室内加了 20 cm 深度检查 | LiDAR 点投影到相机后，若被更近物体遮挡，取到的 patch 特征属于错误物体；Tab 8 显示 SemanticKITTI visible 71.6 vs invisible 68.3，说明可见性质量直接影响增益 | 减少错误特征指派，提升可见点增益上限；让"可见点集合 $V$"在蒸馏中更干净 | 需 z-buffer/射线投射或深度图；户外无稠密深度图时需用 LiDAR 自身投影构造；预处理成本增加 | 代码+推断 |
| **P4 统一并回写可见性掩码** | 【代码】D12 `temporary fix` 不回写；`assign_image_feat` 只检查上界不检查下界 | 消除零 target 进入 cosine loss 的无意义梯度；把所有可见性判定（视锥、深度、距离、边界、增强）收敛到一处维护 | 数值稳定、训练曲线可比、跨数据集一致；几乎零成本 | 需改动 `utils.py` 与 `transform.py` 的接口约定 | 代码 |
| **P5 统一各数据集的 2D 预处理并文档化** | 【代码】D11 三套生成路径；README:24-46 只给了 ScanNet 与 S3DIS 两条命令 | nuScenes/Sem.KITTI 需 Pointcept 原始 pkl/calib，Waymo 需 `image_mask.npy`，S3DIS 需 Redivis 授权下载 + `visibility/*.npy`；SN++ 完全没有脚本（D6） | 大幅降低复现门槛；补上 SN++ 后 Tab 1 结果才可被验证 | 需要原始数据与额外存储；跨数据集标定格式转换工作量大 | 代码+推断 |
| **P6 图像 token 预算自适应** | 【论文】附录 A：Sem.KITTI 用 378×1246 是"为避免垂直分辨率过低"的例外；【代码】配置照此实现 | 378×1246 / 14 ≈ 27×89 = 2403 tokens，约为 DINOv2 预训练 518² 的 1369 的 1.75 倍，是 ViT 计算与显存的主要来源；按场景内容/宽高比分块或动态 token 更经济 | 【推断】降低户外 ViT 开销，同时保留小目标分辨率 | 分块会破坏全局上下文与位置编码一致性；需重新验证精度 | 论文+代码+推断 |

### 6.3 点云–图像融合架构

| 方向 | 依据 | 理由 | 预期收益 | 潜在代价 | 等级 |
| --- | --- | --- | --- | --- | --- |
| **F1 补全注入位置消融的可配置实现** | 【代码】D7 硬编码 + 6 个孤儿 self-attn 配置；【论文】Tab 5 是核心设计依据 | 当前无法在同一代码库里比较 early / mid / all-decoder / last / post-decoder，也无法验证"必须多层注入" | 恢复论文最关键消融的可复现性；为其它 backbone 提供注入位置参考 | 需在 `SerializedUnpooling`/`forward` 里加开关与配置；补齐 `PT-v3m1-image-self-attn` 类 | 论文+代码 |
| **F2 轻量跨模态注意力替代逐点相加** | 【论文】p13 定性案例：cart↔shelf、cabinet↔wall、远处行人↔car，均是"3D 几何相似、2D 外观可分"；【代码】`assign_image_feat` 是硬 gather | 逐点 gather 只拿到一个 patch，无法让 3D 点查询邻域图像上下文；用点作 query、局部 patch 作 key/value 的 cross-attention 可显式做歧义消解 | 【推断】对结构相似类、稀疏远景点提升最直接；也可能是替代"最后一帧优先"的更自然方案 | 计算量与显存显著上升（N×局部 patch）；需处理不可见点的 attention mask；可能丧失当前方案的简洁与低开销优势 | 论文+代码+推断 |
| **F3 系统评估 `[cls]` token 全局上下文** | 【代码】`dinov2.py:35,84` 已返回 cls token，`default.py:187-209` 有 cls-token 蒸馏损失，但配置全为 `with_cls_tokens=None`；self-attn 模型未注册；【论文】Tab 5 只报"室内微弱、户外无效"并放弃 | Tab 8 中不可见点也涨点，论文自己猜测是"全局上下文"；cls token 是该假设最直接的载体，但论文只用一种注入方式试过 | 若与逐点注入互补，可给不可见点提供场景级语义，缓解低覆盖率数据集的瓶颈 | 论文已报告收益有限；需要重新实现被移除的模型类 | 论文+代码+推断 |
| **F4 injection 与 distillation 串联/联合** | 【论文】把两者写成"有图像用 A、否则用 B"的互斥建议；【代码】两套配置完全独立，无联合训练入口 | D-DITR 让 3D backbone 具备"类 DINO"表征，DITR 再提供真实 2D 观测；二者信息源不同，**【推断】**可能叠加（先用 D-DITR 权重初始化 DITR，或蒸馏特征作为 2D 分支的补充输入） | 可能同时拿到两类增益；也可训练一个"有图/无图"都能用的单一模型，减少部署分支 | 训练成本翻倍；两类知识可能高度冗余导致无增益；需新的消融设计 | 论文+代码+推断 |
| **F5 让 2D 分支随任务轻量化适配** | 【代码】`dinov2_frozen=False`、`param_dicts` 里含 `img_enc` 分支的 lr 设置，说明代码预留了微调/分层 lr；【论文】坚持 frozen 且称 VFM 是 drop-in | 冻结大模型是论文开销的主要来源；对 ViT 末端加 LoRA / 少量可训练 adapter，或换成蒸馏出的轻量 2D 学生，可在保留语义先验的同时降低推理成本 | 【推断】 ViT-g→轻量学生可显著降低 §4.5 的 76 ms / 5.6 GiB；LoRA 可能提升领域适配（户外夜景、雨雾） | 违背论文"无需标注、冻结即插即用"的简洁性；需要验证是否会过拟合小数据集 | 代码+推断 |

---

## 7. 结论

### 7.1 三类证据分别能说什么

**【论文】明确表述且代码支持**：核心方法骨架是可信的——冻结 VFM 提 patch 特征、按标定投影到点、生成多尺度特征、在 PTv3 decoder 所有层以 Linear+BN+GELU 三分支相加注入；蒸馏用可见点余弦损失、纯 3D backbone、之后换头微调。主要超参（分辨率、视角数、bs/lr/epoch、体素尺寸、损失）与附录 A 逐项吻合。DITR / D-DITR 的任务设定与两条独立代码路径也一致。

**【代码】实现证据显示的问题**（不依赖推断）：
1. 多视角选择是 last-wins，不是逐点随机（D1）；
2. 注入只实现于 PTv3，且多尺度 2D 特征耦合 serialized pooling 索引（D2/D3）；
3. 主实验配置全是 ViT-L，户外 ViT-g、DINOv3/其它 VFM、ScanNet++、Tab 5/6/7/9 消融均无对应可运行配置（D4–D8、D13）；
4. `PT-v3m1-image-self-attn` 未注册、两份 SpUNet 蒸馏配置与 `DefaultDistiller` 签名不兼容 —— 属于**发布仓库中的死配置**；
5. 主多数据集蒸馏配置 `pdnorm_bn=False`，与论文"每数据集独立 BN"文字冲突（D9）；
6. 可见性掩码临时收紧未回写、S3DIS 无 1–4 m 过滤、户外无遮挡检查（D11/D12）；
7. ViT 特征在线逐 batch 提取且处于 AMP autocast 内（D14）；代码还提供了一批论文未描述的关闭态功能（D16）。

**【推断】**：
- 相当一部分差异（D4–D8、D15）更像是**代码对应 3DV 2026 camera-ready / 后续工作（DINOv3），而本报告 PDF 是 2025-11 v2**，加上"研究原型只发布主配置"的取舍，而不是方法被改错。README 的 Model Zoo 已给出 ViT-g / DINOv3 权重下载链接，说明这些实验确实跑过，只是没附配置。
- D1/D9/D11 则更可能是**实现与文字的演化不同步**：文字描述的是设计意图（随机选视角、per-dataset BN、统一距离过滤），代码是最终简化实现。这类差异不会推翻主结论，但会让"严格按论文复现"得到一个策略略有不同的模型。
- 论文最强的两个主张——"VFM 可即插即用"、"方法一般适用"——在代码层面**证据偏弱**：前者缺多 VFM 配置，后者缺多 backbone 注入实现。
- 论文自认的最大局限（推理开销）**有明确的工程缓解空间**：验证帧固定 + 冻结 ViT ⇒ 离线缓存特征几乎可以消除该项开销（P1），这一点论文未讨论。

### 7.2 对方法理解的影响

- 不要把 DITR 理解成"独立的 2D→3D 预处理模块"：它是**把 ViT 前向嵌进 3D 模型 forward 的紧耦合设计**（D14），且 2D 特征的层级结构由 PTv3 的序列化池化决定（D3）。
- "随机选一个可见视角"这一消融结论在代码中**没有对应实现**，训练时只是被随机帧序近似，验证/户外是确定性优先（D1）。因此论文关于"聚合 vs 选择"的比较应视为作者内部实验结论，不宜直接当作可复现的架构准则。
- "不可见点也涨点"的解释（全局上下文）尚未与"零向量改变 BN 统计"分离验证（N1/N2）。

### 7.3 对复现的影响（按优先级）

| 优先级 | 必须处理 | 说明 |
| --- | --- | --- |
| P0 | 补齐数据准备 | 仓库只给 ScanNet/S3DIS 的 2D 预处理命令；nuScenes/Sem.KITTI/Waymo 依赖 Pointcept 原始 pkl/标定，Waymo 还依赖预处理产出的 `image_mask.npy`；**ScanNet++ 完全没有 2D 通路**（D6） |
| P0 | 明确选型 | 默认配置是 ViT-L；要复现 Tab 2 的 84.2 需手工把 `dinov2` 改为 `"giant"`，且要自行确认显存与 `image_feature_channels` 之类的隐含维度（D4/D13） |
| P0 | 丢弃死配置 | 6 个 `*-self-attn-*.py` 与 2 个 `distill-spunet-*-distill.py` 不可直接运行；Tab 5/7 需自行补实现（D7/D13） |
| P1 | 训练预算换算 | 160k/350k steps ↔ `epoch=800/50` 需按数据集规模与 `MultiDatasetTrainer` 的 `loop` 反推（D10） |
| P1 | 复现微调链路 | 用 `CheckpointLoader(strict=False)` 继承 `backbone.*`、忽略 `proj.*`、随机初始化 `seg_head`（README:63-66），务必确认日志中的 missing/unexpected keys 符合预期 |
| P2 | 数值一致性 | 固定随机种子以控制 `shuffle_orders`、Mix3D（`mix_prob=0.8`）、帧采样；注意 AMP 对冻结 ViT 的精度影响（D14/D16）；修正 D12 的掩码回写 |
| P2 | 消融复现 | Tab 5/6/9 需自行编写注入位置开关、`ImageRemove` 组合、多 VFM 配置（D5/D7/D8） |

### 7.4 一句话总结

**【推断】** 论文的方法主线与开源代码是可对齐的，代码也确实实现了注入与蒸馏两条路线的核心机制；但**代码的实验配置覆盖面明显窄于论文的表格**：ScanNet++、ViT-g 户外主结果、VFM 消融、注入位置消融、图像数量消融、MinkUNet 蒸馏这六组结果在仓库中缺少可运行配置，其中若干配置文件甚至与当前模型接口不兼容。再加上多视角选择策略、per-dataset BN、可见性过滤规则三处文字—实现偏差，若以"逐表复现"为目标，需要按 §7.3 补齐配置并改造少量模块；若以"理解与借鉴方法"为目标，则应以 §5.1 的一致项为准，并把 §6 的 N1/P1/F1 作为优先级最高的改进切入点。

---

## 附录：关键代码证据索引

| 主题 | 文件:行 |
| --- | --- |
| 冻结/可训练 VFM、patch 特征与 cls token | `pointcept/models/point_transformer_v3/dinov2.py:9-100` |
| 2D→3D gather、多视角覆盖、缺失向量、Mix3D | `pointcept/models/point_transformer_v3/utils.py:5-89` |
| 多尺度池化 / decoder 注入 / 三分支相加 | `pointcept/models/point_transformer_v3/point_transformer_v3m1_image.py:38-194, 354-422` |
| 注入模型参数开关 | 同上 `:197-248` |
| 蒸馏 wrapper、可见点掩码、cls-token 损失、TeacherStudent | `pointcept/models/default.py:85-215, 218-341` |
| 余弦损失 | `pointcept/models/losses/misc.py:238-248` |
| 投影与可见性判定 | `pointcept/datasets/utils.py:65-111` |
| 各数据集 2D 加载 | `scannet.py:106-154`、`nuscenes.py:90-111`、`semantic_kitti.py:101-123`、`s3dis.py:75-121`、`structure3d.py:93-165`、`waymo.py:71-98` |
| 图像增强与坐标同步、ImageRemove | `pointcept/datasets/transform.py:1299-1411` |
| S3DIS 可见性离线生成 | `pointcept/datasets/preprocessing/s3dis/prepare_raw_data.py:63-114` |
| 权重加载（strict=False） | `pointcept/engines/hooks/misc.py:212-242` |
| AMP 覆盖整个 forward | `pointcept/engines/train.py:183` |
| 训练配置基线 | `configs/_base_/default_runtime.py` |
| 主注入配置样例 | `configs/scannet200/semseg-pt-v3m1-0-image.py` |
| 主蒸馏配置样例 | `configs/nuscenes/distill-pt-v3m1-0-distill.py`、`configs/scannet200/distill-pt-v3m1-0-st-sc-distill.py` |

*本报告基于静态代码审阅；所有"预期收益"均为推断，需以实际实验验证。*
