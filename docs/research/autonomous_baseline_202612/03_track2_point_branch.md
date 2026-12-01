# 主线二专题报告：点云分支优化（2025–2026 新型骨干、独立能力与体系区分）

> **对应任务书**：第四章主线二（全部 16 个细分方向、6 个核心问题，以及**严格区分“网络结构增益”与“预训练权重增益”**）  
> **核心关联论文**：[PTv3 / Sonata 既有整理](../literature_202611/19_unimodal_vision_and_pointcloud_research.md)、`P159 LitePT`、`P160 VaViT`、`P161 Utonia`、`P162 Concerto`、`P163 PT-WNO`、`P164 SerOverseg (SPCNet)`、`P165 FastAdapter`、`P166 SADG (MambaInContext)`、`P167 ForestMamba`、`P176 Point-MoE`、`P177 MuDDoS`、`P178 SNAP`、`P187 HAS-KD`、`P189 CleverDistiller`。

---

## 一、必须严格前置的科学原则：区分“架构创新收益”与“预训练权重收益”

在评估 2025–2026 年点云主干研究时，仓库及文献中普遍存在一个极易混淆的陷阱：把**“用了 Structure3D + ScanNet + nuScenes + Waymo 海量自监督/联合预训练权重得到的涨点”**直接当成**“新点云网络比 PTv3 结构更强”**。本报告强制拆分为两条正交轴评估：

| 对比维度 | 典型代表方法 (`P-ID`) | 受控无预训练 / 同权重比较实证结果 | 科学结论 |
| :--- | :--- | :--- | :--- |
| **纯网络结构革新（From Scratch / 同等训练条件）** | **LitePT-S (`P159`)** vs **PTv3**；<br>**VaViT-B (`P160`)** vs **LitePT / PTv3**；<br>**PT-WNO (`P163`)** vs **PTv3**；<br>**SerOverseg (`P164`)** vs **3D U-Net / PTv3** | - **LitePT-S (`12.7M`)** from scratch：nuScenes val **`82.2`** > PTv3 **`80.4`**；Waymo val **`73.1`** > PTv3 **`71.3`**；推理速度 **`21 ms / 2.0 GB`**（对比 PTv3 `46.1M` `51 ms / 4.1 GB`，**缩小 3.6×、提速 2.4×**），仅室内 ScanNet 微调微降 (`76.5 vs 77.5`)。<br>- **VaViT-B (`86M`, 无 TTA, 无任何 SpConv)**：nuScenes **`81.3 @ 17 ms`** > LitePT **`80.7 @ 46 ms`** > PTv3 **`78.9 @ 59 ms`**！SemanticKITTI `68.1/68.4` > PTv3 `66.2`；Waymo `70.5/70.9`。<br>- **PT-WNO**：在 ScanNet 上微降 (`-0.17`) 但在 S3DIS (`+1.03`) / 航拍 DALES (`+1.47`) 稳定受益。<br>- **SerOverseg (SPCNet)**：浅层 SpConv + 深层 Mamba 瓶颈 + 序列化交叉注意力超点：ScanNet `77.8 > PTv3 77.5` (`+0.24M` 超点交互头贡献 `+0.84`)，但在极稀疏室外 nuScenes (`80.2 test`) 仍低于 PTv3 (`82.7 test`)。 | **PTv3 并非不可替代**。其 `67%` 参数量浪费在逐层重复的 `xCPE` 稀疏 3×3×3 卷积上（`LitePT` 证实）；且用 `C-C-C-A-A + PointROPE` 或纯非层级 `BEV-Tokenizer + RoPE ViT` 在室外驾驶场景同时在**精度与推理延迟**上全面压倒原始 PTv3！ |
| **自监督 / 跨模态预训练权重增益（相同/相近 PTv3 架构）** | **Sonata** (`literature_202611`) vs **Concerto (`P162`)** vs **Utonia (`P161`)** vs **CleverDistiller (`P189`)** | - **Concerto (`NeurIPS 2025`)**：在 Sonata 基础上加入 2D-3D JEPA 联合自监督，ScanNet 线性探测 **`77.3`** > Sonata `72.5`，全微调 **`80.7`**。<br>- **Utonia (`ICML 2026`, `137M` 编码器)**: 通过视觉感知尺度重缩放（Granularity Rescale）+ **`Causal Modality Blinding`（数据加载端直接抹除颜色/强度）** + `Point3DRoPE (B=10)`：在 ScanNet 无颜色测试上达到 **`74.5`** vs Concerto 从 `74.2` 崩塌至 `42.7`；但在纯单域室外微调上，`Utonia Waymo 71.4 < Sonata 72.9`、`SemKITTI 72.0 < Sonata 72.5`、`nuScenes 82.2 = LitePT-S 82.2`（需警惕大参数预训练在单域室外反被轻量结构反超）。<br>- **CleverDistiller (`P189`)**：同 PTv3 骨干引入 3 层 2048d MLP 投影头 + 表面占用预测，nuScenes 1% 微调 +5.6% mIoU；Waymo/KITTI 显著优于线性蒸馏 ScaLR。 | **“好结构 + 对抗模态缺失的自监督预训练”必须解耦验证**。尤其在缺失 RGB 测试时，未经 `Causal Modality Blinding` 训练的 Concerto 类 2D-3D 模型会灾难性退化；但在多相机正常条件和通用迁移上，联合预训练赋予了更强的线性与少数样本判别力。 |

---

## 二、2025–2026 点云骨干网络五大技术范式全面横向对比

| 范式分类 | 代表工作 | 参数 / 显存 / 速度（论文实测） | 核心局部与全局机制 | 室外驾驶实测 | 室内场景实测 | 工程落地与多模态融合兼容性评估 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. 轻量化卷积-注意力混合层级骨架** | **LitePT-S (`CVPR 2026`)** | **`12.7M`** / `2.0 GB` / `21 ms` (ScanNet), `46 ms` (nuScenes no-TTA) | **Stages 0–2 纯 SparseConv + Stages 3–4 Serialization Attention** + 无参数三维 **`PointROPE` (`b=100`)** 取代重参数 `xCPE`；块内 LN + 池化用 BN | **nuScenes val `82.2`**, **Waymo val `73.1`**（全面超越 PTv3 80.4 / 71.3） | ScanNet `76.5`（略低 PTv3 `77.5` `-1.0`） | **极佳（立即可替 PTv3）**：保留层级 Point 编码-解码接口，可零冲突承接 DITR/新架构融合，并释放出 >50% 显存用于高清图像协同与更大批大小。 |
| **B. 纯非层级 ViT + 局部几何 Token 化（无 SpConv）** | **VaViT-B (`arXiv 2605`)** | `86M` / **`17 ms`** (nuScenes no-TTA，比 LitePT 快 2.7×、比 PTv3 快 3.5×) | **4 层 kNN 门控 3D Point Tokenizer** -> **12 层纯非层级 BEV 2D RoPE ViT** -> 门控 3D+ViT 逐点解码头 + **`PillarMix+`** | **nuScenes `81.3` (no-TTA)** > LitePT `80.7` > PTv3 `78.9`; SemKITTI `68.4`; Waymo `70.9` | 未直接面向室内密集多房间测试（BEV 划分针对驾驶地面场景） | **中高（强推室外单/双分支）**：完全摆脱了 `spconv` 与 `flash_attn` 复杂自定义算子依赖！但注意：(1) 纯 BEV 划分在多层室内（地板/桌子/天花板垂直重叠）需改 3D 体素窗口或用其做室外专用快支；(2) 单域容量饱和，若无 WOD+SK 多域混训仅升幅平缓。 |
| **C. 序列化超点 / 线性状态空间 Mamba 混合体** | **SerOverseg (`SPCNet`, ICCV25)**; **SADG (`CVPR26`)**; **ForestMamba (`2606`)** | SPCNet: **`18.8M + 0.24M`**, `12 ms` (4090) / `61 ms` (3060); SADG: `18.87M` | 关键共同结论：**浅层必须留卷积，深层才放 Mamba/图交互**（SPCNet Tab.3 全 Mamba 导致浅层平滑边界掉分 BR `-5.86%`、mIoU `-0.78%`）；SADG 用 `CDS+GCS` 图谱序列解决 Z-order/Hilbert 在视角旋转与残缺扫描时的顺序漂移 | SPCNet nuScenes test `80.2` < PTv3 `82.7`；SemKITTI `71.9` < PTv3 `74.2` | SPCNet ScanNet `78.0`, S3DIS `72.1` | 适合作为**中层超级区域/超点聚合与盲区图传播插件**（仅 `0.24M` 参数在 ScanNet `+0.84`），不建议整骨全替换为纯 Mamba（对室外大跨度旋转和雷达射线空洞敏感）。 |
| **D. 频域算子增强主干** | **PT-WNO (`SIGSPATIAL 2026`)** | 轻量卷积小波分支 | 在粗化正则三维网格上做共享权重的 **Wavelet Neural Operator（步长 3D 卷积+频谱 `1×1×1` 混合）** + 质心/半径 RPE 并入 PTv3 跳连 | 未报室外大规模驾驶榜单（主攻机载航拍与室内） | S3DIS `+1.03` (71.5->72.5)，DALES `+1.47`，ScanNet `-0.17` | 启发式思路：当图像缺失时，点云解码器通过频谱低频连续结构补充长程上下文（低通几何先验），优于直接全局加噪。 |
| **E. 稀疏卷积 + 门控 / 快速采样适配器** | **FastAdapter (`ICCV 2025`)**; **VPE (`2504`)** | FastAdapter 极轻，`L=100` 锚点使 `PTv3` 增至 `78.0` (ScanNet) | 通过 `L=100` 固定几何锚点做 `P2A` 跨层/空间汇聚与偏移反馈 `A2P`，专门补回快速体素采样/随机降采样的几何丢失 | SemKITTI RandLA/PMB `+0.9~+2.1`; ScanNet PTv3 `+0.5` | ScanNet PTv3 `77.5 -> 78.0`；S3DIS `73.4 -> 73.8` | 极佳的**低参数插件**，可直接补偿 GridSample 在远距离稀疏和细小物体下采样阶段的高频结构丢失。 |

---

## 三、PTv3 结构瓶颈与微调归一化（BN vs LN）的关键冲突发现

结合本仓库对 `PTv3` 源码（`ditr_f66d1da_cpu_contract`）及 2025–2026 新论文的深读，梳理 PTv3 在本作多模态/跨域任务中已暴露的四处明确瓶颈：
1. **底层 `xCPE` 参数冗余与伪过期特征 BUG**：`LitePT` 量化拆解得出 `PTv3` `67%` 参数集中在各阶段每个 Attention block 之前的 SubMConv3d `xCPE`（`xCPE` 是空间局部卷积，而浅层已使用池化下采样，本质职责重叠），导致延迟与显存开销偏高；同时在 DITR `Unpooling` 修复点特征后未同步刷新 `sparse_conv_feat`，更令解码器首层 `xCPE` 直接读取了未融合图像的过期编码器跳过特征！
2. **混合模态均值统计耦合（BN 污染问题）**：当在同一批里既有高视觉覆盖的点（前视相机区）、又有纯点云盲区点（或单模态缺图样本）时，标准 **BatchNorm (`BN1d`)** 在不同密度/不同输入状态间强行共享批次均值方差，严重干扰特征对齐。
3. **`BN` 与 `LN` 在“多域联合训练” vs “零样本跨域泛化”上的核心张力**：
   - **`P176 Point-MoE` (`ICLR 2026`)**：在**同分布多数据集联合混训**（ScanNet+S3DIS+nuScenes 等）的混洗 Minibatch 下，明确实测 **`BatchNorm > LayerNorm >> RMSNorm`**（且多专家设在注意力输出 `W_o` 而非 FFN，`alpha=0` 无负载均衡损失最好，多源混训 `+16.6 mIoU`）；
   - **`P177 MuDDoS` (`BMVC 2025`, Valeo.ai)**：在**跨传感器无监督域适应（nuScenes <-> SemanticKITTI <-> Waymo）** 下，实测 **`LayerNorm > BatchNorm`**（BN 的源域二阶统计在雷达线束切换时成为迁移毒药，甚至连 LiDAR 反射强度 `intensity` 也会伤及迁移！），且**“先 DINOv2 蒸馏微调骨干，再冻结骨干仅用 MLP 头对齐下游语义”**比端到端全量联合微调高出整整 **`+15 mIoU`**；
   - **对本研究的设计裁决**：采用类似 `LitePT` 的 **Block 内 `LayerNorm`**（配合条件域提示或 `Point-MoE W_o` 路由）保留跨域泛化稳定性，同时仅在同尺度体素池化/下采样内部做受控局部归一化或分组域规范化（`SNAP P178` / `GOOSE P179`）。
4. **序列化方向敏感性与远距稀疏孤立问题**：传统 Z-order / Hilbert 曲线在雷达点分布显著不均或目标朝向旋转时出现序列化邻接跳跃（`P166 SADG Fig.2/4`）；且仅靠单帧几何空间，对无图像区域的长程知识传播缺乏显式跨区域原语关联（参见 `B26–B37` 中 `EZ-SP / IGLOSS / NTN` 动机）。

---

## 四、主线二 6 项核心问题逐一作答（严格区分结构与权重）

### Q1. PTv3 是否仍然适合作为当前项目的主要点云骨干？
- **结论：作“严格历史对照与公平消融锚点”必须保留；但作为“自主设计新基线唯一主干”已经不再最优，建议升级为 `LitePT-S`（层级主线首选）并设 `VaViT-B`（纯 ViT 无 SpConv 分支对比）双轨并行。**
- **依据**：`LitePT-S` 仅以 `12.7M` 参数（对比 PTv3 `46.1M` 降 `72%`）在 `nuScenes`（`82.2 vs 80.4`）和 `Waymo`（`73.1 vs 71.3`）反超 PTv3，同时推理提速 `2.4×`、显存减半；保留 `PTv3` 则保证与已跑 Phase 4 (`695/797`) 及 DITR 原文（nuScenes `83.1 / 83.9`）的可比闭环。

### Q2. 是否存在精度更高、效率更好或几何建模能力更强的新网络？
- **结论：三项维度均已出现明确替代者，且有公开代码及可控条件实证：**
  - **效率+精度双优层级架构**：`LitePT-S` (`CVPR 2026`, *From Scratch* 超 PTv3 且 `21 ms / 2.0 GB`)；
  - **纯推理速度极优非层级 ViT**：`VaViT-B` (`2605`, *no-TTA* `17 ms` 达 `81.3` 胜过同条件下 PTv3 `78.9 @ 59 ms`，且零 `spconv` 算子)；
  - **预训练上限最高表征**：`Utonia` (`ICML 2026`, `137M` 跨四域 SSL，ScanNet 线性/解码探测领先且全黑rgb免疫) 与 `Concerto` (`NeurIPS 2025`, 2D-3D JEPA 联合预训练，ScanNet 全微调 `80.7`)——**但这部分高分主要归功于预训练权重而非纯架构胜出**（见上节区分）。

### Q3. PTv3 的哪些模块存在优化空间？
- **明确 4 大可手术部位**：
  1. **位置编码冗余**：用无参数 **`PointROPE`（三维/BEV 旋转位置编码，`P159 / P160 / P161`）** 替换或大幅精简占去 67% 参数的逐层 `xCPE`；
  2. **浅层运算范式**：Stages 0–2 回归高效的局部稀疏卷积（+ `FastAdapter P165` 式下采样补偿），仅在高层压缩点集 Stage 3–4 使用注意力（`LitePT` 已验证）；
  3. **跨数据集适配层**：将 PTv3 的 Attention 输出投影 $W_o$ 替换为 **`Point-MoE` Top-2 路由（$\alpha=0$, `P176`）** 或轻量域条件规范化（`SNAP P178` / `GOOSE P179`），在不依赖人工域标签或较少改动下统吃多数据集；
  4. **下采样与小目标细节损失**：在网格下采样与解码跳连阶段加入细粒度残差/锚点补偿（`FastAdapter` 或 `PT-WNO` 频域补充）及解决 `DITR Unpooling` 导致的 `sparse_conv_feat` 过期 Bug。

### Q4. 点云局部几何建模与全局语义建模之间是否存在不足？
- **结论：存在明显的“多尺度断层”与“高频边界过度平滑”双面问题。**
- **依据**：
  - `SerOverseg (`SPCNet`)` 实证全序列 Mamba 导致浅层高保真边界指标 `BR` 暴跌 `-5.86%`，证明**浅层绝对需要局部卷积/局部邻域几何保持**；
  - `FastAdapter` 在已使用 GridSample 的 PTv3 上仍能通过 `L=100` 几何锚点交互稳涨 `+0.5 mIoU`，说明体素下采样丢弃了关键的亚体素几何offset关系；
  - `VaViT` 则用 4 层局部 kNN 门控特征作为高频 3D 残差旁路直连最后逐点分割头（不经过高层 2D BEV ViT 下采样瓶颈），从架构上防止了高层全球注意力洗白局部几何边界。

### Q5. 是否可以通过更强的点云分支降低模型对图像模态的依赖？
- **结论：不仅可能，而且这是解决“主任务点云始终可用、图像覆盖不足或完全缺失时退化严重”的根本底座！**
- **定量实证**：
  - 仓库已有 `Phase 4` 基线显示，单纯加融合反而容易让网络懒惰依赖于图像特征（`EXP-L1`: `camera_dropout` 使 `c_veh` 掉 `-4.00 pp`）；
  - **`LitePT-S`** 纯点云单模态已达 `nuScenes 82.2 / Waymo 73.1`，距离带图像基线（DITR DINOv2-L `83.1`）差距缩小到不足 `1 mIoU`；
  - **`P161 Utonia`、`P189 CleverDistiller`、`P170 IPFP`** 联合证明：通过训练期强视觉/多模态监督 + `Causal Blinding` / 表面占用任务 / `ConD` 解耦残差，**纯点云分支完全可以在推理脱离相机时保留绝大部分语义判别力，将“图像辅助”从“拐杖”变为“纯增量上限拓展”**。

### Q6. 如何让图像覆盖区域获得的语义知识传播至图像未覆盖区域？
- **2025–2026 研究提供了四条正交且可定量比较的机制路径**（具体对比与消融设计见 [04_track3](./04_track3_cross_modal_fusion.md) 与 [06_track5](./06_track5_training_strategies.md)）：
  1. **编码器早期-中期融合 + 点云全局上下文传播（Plan B/C 主路）**：不像 DITR 等到解码器最末尾才逐级加图（导致编码阶段大范围感受野完全缺失视觉信息），而在点云骨干中/深层直接用图像增益特征参与后续点云全局自注意力与超点交互；
  2. **隐式 3D 物理反投影补盲（`P170 IPFP`, CVPR 2026）**：即使盲区无投影像素，将视锥内聚合的语义集群特征通过深度估计反投影为虚拟 3D 特征点并入联合点云空间，借助点云网络自身邻域聚集向临近区域迁移（但对全后方 $180^\circ$ 纯盲区仍有距离衰减限制）；
  3. **跨几何对齐特征图的无外参语义传递 + 原型空间路由（`P171 GeoFree-CoSeg` + `P166 SADG SGA` + `B26–B31 IGLOSS/NTN`）**：建立全局可学习类别原型字典及图结构关联，令同属于“远距卡车/道路/植被”但处于图像盲区的点，通过纯点云局部几何+光谱形态匹配到在有图区域标定好的同类语义原型；
  4. **训练期多视角知识蒸馏 + 物理非对称掩码（`P187 HAS-KD IOF` + `P184 PanDA DualRefine` + `M23` 无图一致监督）**：利用连续帧时序视角或全视角多模态教师（通过 IOF 选出物体覆盖率最高的帧）对盲区点云单模态特征作 MSE/余弦 + 类原型对齐蒸馏，让纯点云分支“靠几何即能推理出曾见过的视觉语义”。
