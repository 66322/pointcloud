# 第四阶段：高效融合网络架构与资源优化专项调研（2024–2026）

> **文档定位与核心纪律**：
> 1. 本文档专门面向《融合视觉与激光点云信息的协同语义分割方法研究》开展 **2024–2026 年网络计算效率与资源受限优化专项调研**，直面 `DINOv2 (ViT-L/g) × 6 相机 + PTv3 (46.1M)` 在实际训练与部署中的吞吐、显存与扩展性瓶颈。
> 2. **严格区分“学术网络/算子效率创新”与“工程 DataLoader/缓存调度优化”**：后者已在项目既有 [RESOURCE_EXPERIMENT_RUNBOOK.md](../../RESOURCE_EXPERIMENT_RUNBOOK.md) 与训练管道中推进（如 Workers 4 $\rightarrow$ 16 + Prefetch 2 + 解码缓存），本文重点剖析**模型结构、稀疏算子、Token 预算分配、特征上采样复杂度、超点并行与时序状态压缩**层面的方法级创新。
> 3. **零杜撰与缺项透明原则**：所有指标均逐项核对自 `arXiv HTML5` 正文表格或官方公开会议论文页面；**原文未披露之指标一律明确标注 `未报告（论文未披露）`，严禁凭经验估算 FLOPs、Latency 或 VRAM；不同 GPU（H100 / A100 / A6000 / A5000 / A40 / RTX 4090 / RTX 3090 / RTX 2080Ti / Jetson AGX Orin）与是否使用 TTA 之数字绝不混表直比。**

---

## 一、 项目现行效率基准诊断：工程调优与网络冗余划界

### 1.1 已有实测系统基准（工程层，非网络创新）

根据项目既有记录 [RESOURCE_EXPERIMENT_RUNBOOK.md](../../RESOURCE_EXPERIMENT_RUNBOOK.md)（L8–15, L95）及 [HANDOFF.md](../../HANDOFF.md)，当前 `DITR (PT-v3m1 + 冻结 DINOv2-L)` 在 `Batch=6`、`seed=20261101` 单卡短训中呈现两层明确现象：
1. **I/O 与 DataLoader 工程瓶颈可被系统调优消除**：
   - `Workers=4` 时单步约 `0.60 s/step`，阻塞取数达 `120–200 ms`；提升至 `Workers=16, Prefetch=2` 后单步降至 `0.4865 s/step`（阻塞取数降为 `0.29 ms`），GPU 利用率中位数提升至 `~84%`，单卡峰值显存达 **`~20,229 MiB`**。此类优化属于系统工程吞吐调度（连同 `decoded_train` 缓存、pinned memory、非阻塞传输），不属于论文核心模型创新。
2. **模型级算力瓶颈与现有“零路伪跳过”缺陷**：
   - **盲目整图高代价前向**：即便 SemanticSTF 仅 **`7.91%`** 原始点落入相机、SemanticKITTI 第一帧 `08/000000` 仅 **`16.18%`** 点有图像投影（[EXP-HET-D1](../../../records/experiments/het_d1_semanticstf_val_20261201/README.md)、[EXP-HET-P2-SK](../../../records/experiments/het_p2_sk_native_frame08_20261201/README.md)），视觉分支仍对全部像素均摊全量 ViT 自注意力计算。
   - **零相机测试尚无真实部署收益**：如 [RESOURCE_EXPERIMENT_RUNBOOK.md](../../RESOURCE_EXPERIMENT_RUNBOOK.md) L95 明确指出，当前零路评测（`0-cam`）**仅在融合端口屏蔽视觉特征证据，仍完整读取图像并执行 DINOv2 前向编码**，因此**不能据此声称实现零相机轻量化推理时延**。
   - **3D 骨干参数与显存瓶颈**：现行 `PT-v3m1`（`46.1M`）中约 **67%** 可训练参数集中于卷积位置编码 `xCPE`，且前两级高分辨体素注意力拉高显存与单遍推理延迟，使其高度依赖耗时 TTA（去 TTA 掉点显著）。

---

## 二、 2024–2026 高效网络与资源优化分类文献体系及实测账本

> **阅读深度与出处分级说明**：
> - `P05`, `P06`, `P07`, `P15`, `P16`, `P22`, `P23`, `P30`, `P41` 沿用 [10_literature_index_and_coverage.md](./10_literature_index_and_coverage.md) 原编号，本文补充其**完整算力与硬件效率审计列**；
> - 新增高效方法统一按 **`P62`–`P81`** 连续编号并在索引总表登记。

### 2.1 子类 A1：高效 3D 点云骨干（去冗余 PE、线性序列 RNN/SSM 与自适应稀疏卷积）

| 编号 & 论文 | 骨干 / 核心算子 | 参数量 (`Params`) | 计算量 (`FLOPs/MACs`) | 训练代价 | 推理时延 / 吞吐 | 实测硬件与批次 | 峰值显存 (`VRAM`) | 核心精度（数据集 / 协议） | 同硬件/同协议公平对比结论 |
|---|---|---|---|---|---|---|---|---|---|
| **P15 PTv3**<br>(CVPR 2024, `2312.10035`) | 序列化 Patch Attn + 稀疏卷积 `xCPE` | **`46.2M`** (文中表格 `46.1–46.2M`) | ScanNet 对比表含 **26.5G** (见 CloudMamba Tab 4 同台测算) | 训练期 ScanNet `151ms/scene`；nuScenes `119–125ms` (`1024/4096`) | 推理 ScanNet **`61ms`**；nuScenes **`44ms`** (`bs=1`) | **单卡 RTX 4090** (`bs=1` 测速表注) | ScanNet 训练 `6.8G` / 推理 **`5.2G`**；nuScenes 推理 **`1.2G`** | ScanNet val `77.5%` (joint `78.6%`)；nuScenes val `80.4%` (`81.2%`)；Sem.KITTI val `70.8%` | 同台 RTX 4090 下比 PTv2 (`191ms, 18.2G`) 快 `3.1×`、省显存 `3.5×`（但 `xCPE` 占 67% 参数） |
| **P16 LitePT-S / B**<br>(CVPR 2026 Highlight, `2512.13689`) | 前 3 级稀疏卷积 + 后 2 级 Attn (`C-C-C-A-A`) + **零参数 PointROPE** | **`LitePT-S 12.7M`**<br>`LitePT-B 45.1M`<br>`LitePT-L 85.9M` | 未报告（论文未披露总 FLOPs） | ScanNet 训练 (`AMP`): `LitePT-S 72ms` vs `PTv3 110ms` (**-34.5%**) | ScanNet 推理 (**无 AMP**): `LitePT-S 21ms` (`20ms` 含误差) vs `PTv3 51ms` (**-58.8%**); nuScenes `21.5ms` | **单卡 RTX 4090** (ScanNet 全 val 均值) | ScanNet 训练 **`2.3G`** (vs PTv3 `5.8G`, **-60.3%**); 推理 **`2.0G`** (vs PTv3 `4.1G`, **-51.2%**) | `LitePT-S`: nuScenes val **`82.2%`** (无 TTA `80.4%`), Waymo **`73.1%`**, Struct3D `83.6%` (`LitePT-B 85.1%`) | **严格同卡同数据对比**：比 PTv3 参数少 `3.6×` 且精度反超；与 PT-v3m1 权重**不兼容** |
| **P62 OA-CNNs**<br>(CVPR 2024, `2403.14418`) | 零自注意全稀疏 CNN：动态感受野 + 自适应关系卷积 (`ARConv`) | 未报告（正文未按 M 列出总参数量） | 未报告（论文未披露） | 4× RTX 3090 训 100 ep（`bs=16`，限 100k 点/场景） | `OA-CNN(S/B/L)`: **`117 / 190 / 213 ms`** | **RTX 3090**（Tab 9 & Fig. 2 同台评测） | `OA-CNN(S/B/L)`: **`2.1G / 3.3G / 3.6G`** | ScanNet val `76.1%`, nuScenes val `78.9%`, Sem.KITTI val **`70.6%`** | 同台 RTX 3090 下纯卷积方案优于 PTv2 (`75.4%`) 且速度最高可达 Transformer 对照的 $5\times$ |
| **P65 CamPoint**<br>(CVPR 2025, CVF 公开表格) | 虚拟相机可见性排序驱动线性复杂度状态空间模型 | `Tiny: 10.58–11.91M`<br>`Base: 15.78–16.06M` | `Tiny: 1.36–1.47G`<br>`Base: 1.80–3.70G` | 未报告（仅检索 CVF 主表，未取得完整附录训练时长） | `Tiny: 20–27 ms`<br>`Base: 22–28 ms` (vs `PTv3 61–94 ms`) | CVF 表同协议评测 ScanNetV2 / S3DIS（具体卡型号待完整 PDF 核） | 未报告（CVF 主表片段未列 VRAM） | ScanNetV2 `77.7%` (vs PTv3 `77.6%`), S3DIS `77.5%` | 同表对照较 PTv3 参数缩减约 `2.9×`（`15.8–16.1M vs 46.2M`），延迟降低约 `2.8–3.3×` |
| **P22 CloudMamba**<br>(AAAI 2026, `2511.07823`) | X/Y/Z 轴序列展开 + **分组选择性状态空间 (`GS6, g=3`)** | S3DIS **`16.56M`**<br>ModelNet `9.95M` | S3DIS **`4.922G`** (vs `PTv3 26.5G`, `PCM 72.1G`) | 未报告（正文未披露训练 GPU 时） | 未报告（仅汇报理论 FLOPs 与 Params） | **单卡 RTX 4090**（测算 FLOPs/Params） | 未报告（论文未披露） | S3DIS Area5 **`73.6%`** (`PTv3 73.4%`), ScanObjectNN `88.3%` | 同台 RTX 4090 测得计算量仅为 PTv3 的 **18.6%**（`4.922G vs 26.5G`），**缺室外 nuScenes/KITTI 与真实墙上 ms 延迟验证** |
| **P63 LION**<br>(arXiv 2024 预印本+项目主页, `2407.18232`) | 大分组窗口 Linear RNN (`Mamba / RWKV / RetNet / TTT` 支持) + `3D SFD` + 自回归体素生成 | WOD 3D 骨干：`LION-Mamba 1.4M`, `RetNet 2.0M`, `RWKV 3.0M` (vs `DSVT 2.7M`) | WOD Backbone: `Mamba 58.5G`, `RetNet 51.3G`, `RWKV 79.4G` (vs `DSVT-Voxel 100.8G`) | 8× Tesla V100 训 24 ep (`bs=16`) | 正文 Fig. 3 含速度图；Limitations **坦承并行推理速度仍逊于最优窗口 Transformer** | 8× Tesla V100（训练） | 未报告数字级峰值（仅称低于 Transformer） | nuScenes test `73.9 NDS / 69.8 mAP` (LiDAR det); WOD L2 `75.1/73.2` | **线性复杂度可支撑超大组 `(4096, 2048, 1024, 512)`**，但实测因果扫描并行效率限制使其墙上耗时不如 FLOPs 比例降得多 |
| **P64 Voxel Mamba**<br>(arXiv 2024 预印本, `2406.10700`) | **无分组**单序列 Hilbert 扫描 + 双尺度 SSM (`DSB`) + 隐式窗 (`IWP`) | 未报告（正文未列出精确骨干 M 数） | 未报告（论文未披露） | 8× RTX A6000 训 | 正文 Fig. 3 含 FPS-精度曲线（表内未给精确 ms/FPS 数） | **8× RTX A6000**（训练与内存测算） | Tab 5: **`3.7 GB`** (vs `DSVT-Voxel 4.2G`, `SST 6.8G`, `PV-RCNN++ 17.2G`) | nuScenes test `73.0 NDS / 69.0 mAP` (LiDAR det) | 证明取消分组切分减少边界几何割裂且显存低于 `SST/DSVT`，但 **Hilbert 曲线模板随体素分辨率提高占显著显存** |
| **P23 FRNet**<br>(IEEE TIP 2025, `2312.04484`) | 2D Range 视图 + `1×3` 激光束水平插值 + Frustum-Point 交互 | `Fast-FRNet 7.5M`<br>`FRNet 10.0M` | 未报告（论文未披露） | 未披露总 GPU 小时 | `FRNet`: **`29.1 FPS`** (`~34.4ms`); `Fast-FRNet`: **`33.8 FPS`** (vs `PTv3 20.2 FPS`, `MinkUNet 9.1–21.3 FPS`) | **单卡 GeForce RTX 2080Ti**（全表统一基准） | 未报告（论文未披露） | Sem.KITTI val `68.7%`, nuScenes val `79.0%`, nuScenes-C Fog **`69.1%`** | 同台 RTX 2080Ti 下速度比 PTv3 快 **1.44×–1.67×**，且纯 2D 卷积消除 3D kNN 后处理耗时 |

> **关键方法洞察**：`LitePT` 拆除了点云 Transformer 最隐蔽的参数黑洞（PTv3 的 `xCPE` 占 **67%** 参数）与最慢耗时段（浅层密点注意力），用 **`C-C-C-A-A + 零参数 PointROPE`** 确立了 `12.7M` / `21ms` / `2.0GB` 标杆；而 `LION` 的自诚局限提醒：**RNN/SSM 类算子的理论线性 FLOPs 优势在超大规模点云序列扫描下常受制于 GPU 扫描并行度，不能把 FLOPs 下降直接等同于端到端推理延迟同比例下降**，必须如 `LADY` 结合 `Flash Linear Attention` 算子核实机测速。

---

### 2.2 子类 A2：视觉 Token 裁剪 / 合并 / 自适应分块（直击 6 路 ViT 视觉编码冗余）

| 编号 & 论文 | 核心机制 | Params | FLOPs / MACs | 训练代价 | 推理延迟 / 吞吐 | 硬件与批次 | VRAM | 精度对比 | 同硬件/协议结论与对 DITR 启发 |
|---|---|---|---|---|---|---|---|---|---|
| **P66 SEPatch3D**<br>(CVPR 2026, `2604.14563`) | 空间感知补丁重构：**SPSS 尺度缩放 `(18,20)` + 信息熵重要性选择 (IPS) + 跨粒度融合 (CGFE)** | 基线 `316.62M` -> `+SPSS/IPS/CGFE`: **`328.13M`** (`+3.6%`) | 未单独列 FLOPs，以实测骨干与全网耗时为准 | 多阶段微调（沿用 StreamPETR ViT-L 协议） | **640×1600** 整网 `1309.9 -> 554.4 ms` (**-57.7%**), 骨干 `1222.4 -> 507.7 ms` (**-58.5%**); **320×800** `317.0 -> 194.3 ms` (**-38.7%**) | **单卡 RTX 3090**（全表同机实测） | 未报告（论文未披露） | nuScenes `640×1600`: NDS `62.7 -> 62.4`, mAP `55.8 -> 54.2`; Fast 版 **`62.7 -> 62.7` (-48.4% 延迟无损)** | **颠覆认知的诊断发现**：直接 Token 剪枝（如 Cropr r=0.5）虽省算力，却使背景硬负样本大量丢失导致 **`mFP` 从 `35.4%` 飙升至 `53.2%`**；改用“粗粒度大 Patch 保全局上下文 + 细粒度小 Patch 精刻高熵关键区”彻底避开误检塌方 |
| **P67 ALGM**<br>(CVPR 2024, `2406.09936`) | **零新增参数**“先局部窗口聚合 (`CLAP` 第1层) $\rightarrow$ 中层全局二部图合并 (`GBM` 第5/7层)”（支持免训直接部署） | 零新增可训练参数（仅加阈值 `t`） | `Seg-L` ADE20K: `672 -> 438 GFLOPs` (**-34.8%**); Cityscapes: `1620 -> 1265 GFLOPs` | 无额外微调即有效（或按常规 SegViT 训练） | `Seg-L` ADE20K **`10 -> 16 im/s` (+60%)**; Cityscapes `6.2 -> 8.2 im/s`; **最高吞吐增益达 `+100%`** | **单卡 NVIDIA A100**（`bs=32`，50 iter 预热） | 未报告显存数（仅汇报 FLOPs 与吞吐） | `Seg-L`: ADE20K **`51.8 -> 52.7`** (`+0.9`), Cityscapes `79.1 -> 79.6` | **极其重要警示**：当 [SpaceCache (2026)](https://arxiv.org/abs/2610.21207) 把 `ALGM` 硬套进 `LitePT-B` 3D 点云时，**所有设定的精度均跌超 1 点而失效（Table 1 全虚线）**！证明 2D 连续纹理块合并与稀疏 3D 非结构点云不能简单互搬，**`ALGM` 仅适合加速 DITR 的 2D DINOv2 侧前向** |
| **P68 MVPruner**<br>(ECCV 2026 录用, `2606.27660`) | 多视图两阶段动态剪枝：浅层按视角信息多样性分配预算，深层按交叉注意力相关性跨视角动态分配 | 零主干新参数（轻量化评分头，总推理模块仅 `~3.55ms` DRA 等） | 保留 10% Token 时 FLOPs 降至 **`12.7%–20.0%`** (DriveLM/DriveLMM-o1) | 免微调即插即用（基于训练好的 VLM） | Prefill 阶段提速 **`3.80×–4.97×`** (`DriveMM 1968 -> 395.6ms`)；总体 `1.38×–2.69×` | **未报告（正文指向补充材料）** | Peak Mem 略降 (`16.47 -> 15.93 GB`) | 保留 10% Token 仍保持原性能 **`98.0%` / `98.5%` / `94.5%`** | 证明**多视角自动驾驶相机不可均分 Token 剪枝预算**——不同朝向相机的语义复杂度和冗余率剧烈不均，应按视图信息熵动态分配计算量 |
| **P69 DAR-TR-PEFT**<br>(CVPR 2025, OpenAccess CVF + `github.com/AVC2-UESTC/DAR-TR-PEFT`) | 结合 PEFT 适配器解决像素级密集任务 Token 缩减引起的“注意力均质化” (`Diverse Attention Restorer`) | 未报告全参数细节（仅 CVF 摘要与片段核实） | `Ours-0.3/0.5/0.7`: `67.91 / 90.83 / 106.14 GFLOPs` | 仅局部 PEFT 更新 | 显著降低长序列推理延迟（无统一横向 ms 表于片段） | **未报告（未完整下载 CVF 全文 PDF）** | 未报告 | ADE20K 验证精度与效率帕累托前沿 | 提示如果对 DINOv2 引入 Token 压缩，必须监控多层注意力多样性塌缩问题 |

---

### 2.3 子类 A3 & A4：保流形特征超分（同台横评）与 GPU 超点并行加速

#### (1) 流形保持 2D 特征上采样效率实测对比（按两套实测硬件严格分栏，绝不混比）

| 论文与出处 | 核心复杂度降维机制 | `Params (M)` | **协议 I：单卡 RTX A6000 ×16 上采样（来源：DiveUp Tab 5）** | **协议 II：单卡 NVIDIA A5000（来源：UPLiFT Tab 1）** | **训练代价** | 精度标尺（VOC / Cityscapes LP mIoU） | 对 DITR 6 路相机实景的关键意义 |
|---|---|---|---|---|---|---|---|
| **FeatUp** (ICLR 2024) | 联合双边上采样核 / 隐式编码 | `0.17M–0.2M` | `83.0G` FLOPs / `17.5 FPS` (`~57ms`) / **`2.6 GB`** VRAM | `109.6 ms` | **`23.2 h`** (A6000) | VOC `81.08` (A6000) / `83.52` (A5000) | 单图快但隐式版本需按图优化或重训、跨分辨率弱 |
| **JAFAR** (`P07`, NeurIPS 2025, `2506.11136`) | 高分原图 Query + RoPE 空间键 SFT 调制全局交叉注意 | `0.63M–0.7M` | `366.5G` FLOPs / `9.2 FPS` / **`5.3 GB`** VRAM | `111.7 ms` (Tab 12 at $448^2$: `94.0ms`, Fwd `7.7GB` / Bwd **`26.0GB`**) | `2.7 h` (A6000); 原文 `100k steps A100` | VOC `84.24` / Cityscapes `61.47`; SimpleBeV `33.67->36.59` (`+17.1 GFLOPs` BEV) | 全图注意力在 $448^2$ 下反向显存爆炸至 **`26.0 GB`**，不适合 6 路端到端微调 |
| **AnyUp** (`P05`, ICLR 2026 Oral, `2510.12764`) | 局部窗口交叉注意 (`4.2`) + 编码器无关权重对齐 | `0.8M–0.9M` | `328.5G` FLOPs / `5.5 FPS` / **`6.0 GB`** VRAM | `AnyUp-v1 146.7ms` / `AnyUp-v2 153.1ms` | `10.1 h` (A6000); 原文 `5h H100` | VOC `83.85–84.11` / ADE20K `42.25`; **保流形 `40.83` (vs LoftUp `4.27`)** | **保流形零微调接入最优基线之一**，但在 6 相机高分下显存与耗时偏大 (`6.0GB`, `146ms`/图) |
| **UPLiFT / UPLiFT-FAST** (`P06`, CVPR 2026, `2601.17950`) | 极轻量迭代 `2×` Local Attender（消除 $O(H W h w)$ 二次复杂度，近似线性 $O(n T)$） | **`0.8M`** | 未纳入 DiveUp Tab 5 | **`79.4 ms` (`UPLiFT`) / `41.6 ms` (`UPLiFT-FAST`)** | **ImageNet 仅 `1 epoch`** | VOC **`85.21`** / Cityscapes **`65.38`** / ADE20K **`43.00`** | **6 相机实时融核武器**：在单卡 A5000 上比 `AnyUp` 快 **`3.7×`**、比 `LoftUp (223.5ms)` 快 **`5.4×`**，且 Cityscapes 高居第一 |
| **DiveUp** (`P70`, arXiv 2026, `2603.13571`) | **多 VFM 共识局部质心场 `COM` $\mu(p)$**（融合边缘关系并单级免二次精调）+ 峰度滤波 $K(p)$ | **`0.66M`** | **`265.1G` FLOPs / `17.8 FPS` / `1.7 GB` VRAM** | 未测于 A5000 | **`1.5 h`** (单卡 A6000) | VOC **`85.08`** / COCO `62.71` / ADE20K `42.82` / NYUv2 `84.73` | 同台 A6000 上 **比 `AnyUp` 省显存 `3.5×` (`1.7 vs 6.0 GB`)、快 `3.2×` (`17.8 vs 5.5 FPS`)、训练省 `6.7×`**，对 DINOv2-S 尤为亮眼 |

#### (2) GPU 并行超点分区与超轻量图推理（大幅压缩 3D 侧 Token 数）

| 编号 & 论文 | 核心机制 | Params | FLOPs | 训练代价 | 推理耗时 & 吞吐 | 实测硬件 | VRAM | 精度对比 | 核心启示 |
|---|---|---|---|---|---|---|---|---|---|
| **P72 SPT**<br>(ICCV 2023, `2306.08045`) | CPU Parallel Cut Pursuit (PCP) 建层级超点 + 超点图 Transformer | **`0.21M`** (`S3DIS`)<br>`0.777M` (`K-360`) | 未报告（论文未披露） | 单卡 **`3.0 GPU-h`** (S3DIS Fold5; 对比 `Strat.Trans 216.4h`) | S3DIS 全集 `Preproc 12.4m + Inf 2s` | GPU 单卡训练+CPU 分区 | 极低（未给具体 MiB） | S3DIS 6-fold `76.0%` / KITTI-360 val **`63.5%`** | 参数小 `200×`，但依赖 CPU 上做超点切分且依赖手工特征，成为实时障碍 |
| **P71 EZ-SP**<br>(ICRA 2026, `2512.00385`) | **`60k` 稀疏 CNN 学习语义跃迁边嵌入 + 全 GPU 弱连通分量贪心合并** (`124×` 快过 CPU PCP) + `330k` 超点分割网 | **`0.39M`**（权重 `<2 MB`；注：论文另有 0.96M 多级变体注释） | 未报告（论文未披露） | **单卡 RTX A6000 从头 `3 h`** | 吞吐 **`1.7M pts/s`**（超出 64 线激光 `1.3M pts/s` 采集率）；全 S3DIS 总计 `153 GPU-s` (**快于 PTv3 `72×`**) | A6000 (训练), **Jetson Nano** (单帧 `105k pts`), **A40 48GB** (`16M pts`) | 单帧 105k 点仅 **`0.25 GB`** (MinkUNet `0.52 GB`)；79M 点 `29 GB` | S3DIS 6-fold **`76.1%`** (Area5 `69.6%`) / KITTI-360 val `62.0%` / DALES `79.4%` | **用 0.39M 参数和 0.25GB 显存击败 46M PTv3 速度 72 倍**！更重要的是揭示了“学到的语义边界嵌入可作为局部传播的天然硬墙” |

---

### 2.4 子类 A5 & A6：动态计算路由、轻量化跨模态融合与时序增量缓存

| 编号 & 论文 | 核心机制 | Params | FLOPs / MACs | 训练代价 | 推理延迟 / 吞吐 | 实测硬件 | VRAM | 精度对比 | 同硬件/协议公平对比结论 |
|---|---|---|---|---|---|---|---|---|---|
| **P73 DynMM**<br>(CVPRW 2023 MULA, `2204.00102`) | MoE 模态级 + 单元融合级 Gumbel 软硬路由 + 资源感知损失 $\mathcal{L}+\lambda \text{MAdds}$ | 基于 ESANet ResNet50 (未单列增减参数) | NYU-Dv2 `56.9G -> 43.4G` (**Depth 支路省 `55.1%` MAdds**); `DynMM-b 52.2G` (**省 `21.1%`**) | 两阶段联合微调（未报 GPU 时） | 未报告 ms 延迟（以理论 MAdds 度量） | 未报告测速 GPU 型号 | 未报告 | NYU-Dv2 `50.5 -> 51.0%` (`DynMM-b`) / `49.9%` (`DynMM-a`, 省半数深度计算) | **直接证实**：并非所有区域/样本都要启动重模态特征分支，可用 Gumbel 门控硬跳过冗余计算 |
| **P74 SparseLIF**<br>(ECCV 2024, `2403.07284`) | 透视先验 query 生成 (`PAQG`) + 稀疏 RoI 采样 (`RIAS`) 彻底废除稠密 BEV 构建 + 不确定度 `UAF` | 未报告（MMDet3D V2-99+VoxelNet） | 未报告（论文未披露） | 8× A100 训 24 ep (`bs=8`) | SparseLIF-S: **`340 ms`**（全网端到端，1600×640 6相机） | **单卡 NVIDIA A100** | 未报告 | nuScenes test `77.0 NDS` (`L+C+T`); `val 74.6 NDS` | 虽然全稀疏省去稠密 BEV 体积内存，但 `V2-99` 对 `1600×640×6` 全图提取仍占大头致 `340ms` |
| **P75 LRS4Fusion**<br>(arXiv 2025 预印本, `2508.13995`) | 稀疏体素 + **VisionMamba/MGU 稀疏深度补全至 250m**（规避 BEV $O(R^2)$ 随测距平方爆炸） | 未报告精确总 M 数 | 未报告 | 两阶段自监督 + 250m 预训练 | 深度补全分支仅 **`64 ms`** (`63ms` w/ MGU, vs OGNI-DC `364ms`, CF `188ms`) | 正文未单列测速卡名（缺则标未报） | 深度补全仅 **`1.3 GB`** (vs OGNI-DC `2.4G`, CF `2.1G`, ResNet50 `2.9G`) | MAE `3.46m` (降 27%), 250m 检出比 SAMFusion 涨 **`+26.6% mAP`** | **关键超长距效率范式**：250m 稠密 BEV 会触发平方级内存爆炸，稀疏点云直接交互+轻量 Vim MGU 补全是最稳路径 |
| **P41 UP-Fuse**<br>(arXiv 2026, `2602.19349`) | 稀疏补全深度转 $360^\circ$ LiDAR 距离图 + 不确定度引导可变形交互 (`D-CMI`) | 未报告总 Params（基于 Swin-B 双支） | 未报告（论文未披露） | SemKITTI 24ep (`bs=4`) / Pan.nuScenes 80ep (`bs=16`) | **`5.7 FPS`** (`~175 ms`) — 比 `IAL (0.9 FPS)` 快 **`6.3×`**、比 `LCPS (1.7 FPS)` 快 **`3.4×`** | **单卡 NVIDIA A40** (`bs=1`) | 未报告 | Pan.nuScenes val `80.7 PQ` (`PQ_th 83.0`) | 通过可变形稀疏采样和雷达坐标统一度量，在统一 A40 上跑出比同级融合方法快 3–6 倍的吞吐 |
| **P76 UniSeg**<br>(ICCV 2023, `2309.05573`) | 体素+点+距离+RGB 四路融合 (`LMA`) | `0.2× 28.8M`<br>`1.0× 147.6M` | 未报告（论文未披露） | 36 ep 训练 | `0.2×: 84.6 ms`<br>`1.0×: 145.0 ms` (vs `MinkNet 48.4ms`) | 未报告测试卡型号（OpenPCSeg 协议） | 未报告 | Sem.KITTI val `0.2× 67.0% / 1.0× 71.3%` | 反面效率教训：**堆叠四路重分支换取 +2~3 点需要 `147.6M / 145ms` 代价**，工程性价比失衡 |
| **P77 2DPASS** (ECCV'22) & **P78 IPFP** (CVPR'26) | **训练期多模态蒸馏/反投、推理期物理零图像分支** (`2DPASS`: MSFSKD; `IPFP`: depth 2D->3D feature back-proj) | `2DPASS`: `26.5M` (SPVCNN 轻量); `IPFP`: 沿用 `PTv3/SPVCNN` 自身参数 | 未报告 FLOPs | 常规 3D 主干+2D 教师（`IPFP` 免推理侧 2D 教师计算） | `2DPASS` Light: **`40–44 ms`** (vs Multi-branch `2374 ms`! **快 `54×`**); `IPFP` 等价纯 PTv3 | `2DPASS`: **NVIDIA Tesla V100**; `IPFP`: CVF 摘要核实推理全零图像耗时 | 未报告 | `2DPASS` nuScenes val `79.4%` (`80.8%` test); `IPFP` CVPR'26 在 nuScenes/KITTI/Waymo 纯雷达领先 | **解决单相机/无相机推理延迟的天花板路数**：但严格代价是**测试时遇到真新细外观（未知涂装/远距极稀疏行人）无法如在线 DINOv2 一样实时汲取视觉高分辨纹理** |
| **P79 SpaceCache**<br>(arXiv 2026, `2610.21207`) | **免重训跨帧空间块中间特征复用** (`Mask/Reuse/Commit` 3 门 + 自车量哈希查找 + 年龄/置信度驱逐) | **零新增参数**（完全免重训外挂） | Waymo `LitePT-B`: `2392 -> 1226 GFLOPs` (**-48.7%**); nuScenes `683 -> 444 GFLOPs` (**-35.0%**) | **零训练成本**（直接挂接已训好的 `LitePT-B` / `Utonia`） | Waymo `LitePT-B`: `307 -> 186 ms` (**`1.65×`**); nuScenes `98 -> 75 ms` (**`1.31×`**) | **RTX A6000** (室外 Waymo/nuScenes); **Jetson AGX Orin** (室内 ScanNet 核耗时 `43.3 -> 35.5ms`) | 仅轻量哈希缓存（远低于历史特征图全存） | Waymo `72.82 -> 72.11` (`-0.71`); nuScenes `80.04 -> 79.14` (`-0.90`); **静态点 `ΔSta=0.0`** | **极高精度-延迟比实证**：在 `LitePT-B` 上打败 `ToMe` (`1.25×`)、`GitMerge3D` (`1.07×`, ScanNet 反减速 `0.92×`) 与 `ALGM`（崩掉 `>1pt`）！同时验证**只缓存 Stage 3+4** (`-41.1% FLOPs`) 最安全，缓存 Stage 0/1 反掉 `~2pt` |
| **P80 LADY**<br>(IEEE RA-L 2025, `2512.15038`) | 以 **RWKV-7 线性注意力 (`LICA`)** 取代 Transformer 跨模/时序交叉注意力 (`Flash Linear Attention` 核) | 未单列 M 参数（基于 ResNet-34 + BEV 融合） | 时间/显存复杂度从 $\mathcal{O}(T^2 d)$ 降为 **$\mathcal{O}(T d)$ 推理固定 $\mathcal{O}(1)$ 记忆状态** | 4× RTX 4090 (48GB) | `N=10/30/50` 帧输入均恒定 **`187 ms`** (vs Transfuser `419 / 1816 / 5729 ms`! **`30.6×`** 快于 50 帧对照) | **NVIDIA Jetson AGX Orin (32 GB)** 实车边缘平台实测 | `N=10/30/50` 帧显存恒定低位 **`350 / 410 / 480 MB`** (vs Transfuser `673 / 3444 / 8711 MB`) | NAVSIM `90.9 PDMS` (优于多帧 DiffusionDrive `89.3`) | 实车嵌入式验证了**彻底替换交叉注意力为 RWKV-7 线性注意后，时延随时间窗完全不增长** |
| **P30 PoinTTT**<br>(arXiv 2026, `2611.29059`) | 分块 (`Chunk`) **LaCT 大块测试时训练快权重更新**，将激活记忆严格封顶于单块内 | 仅 `1 MB` 级快权重矩阵更新（与 PTv3 共享线性头开销极轻） | 激活复杂度由全场景二次变为块大小有界 | 单卡 A100（森林/HOI4D 分段复训或微调） | 未单列全系统 FPS | **单卡 NVIDIA A100** | ScanNet 峰值显存从 PTv3 **`19 GB` 剧降至 `0.3 GB`**（快权重仅 **`1 MB`**） | HOI4D 300 帧 **`42.6%`** (`> PTv3+Mamba 39.9%`); ScanNet 分块 **`+6.0 pp`** | 实测证明 1MB 快权重比 Mamba 更抗 300 帧长程遗忘，同时把超大点云显存压缩 60 倍 |

*辅助补充（摘要/公开网页级核实，不可引内部具体参数/FLOPs）*：
- **DynaFusion** (*IEEE Access* Vol.13, 2025, Taeho Kim & Joohee Kim, 仅通过学术搜索摘要核实): 提出三阶段**“体素熵难度评分 $\delta$ $\rightarrow$ 仅 Top-$p\%$ 难样本走双视角可变形注意 $\rightarrow$ 仅 Top-$q\%$ 歧义点走局部 $k$-NN 聚合”**动态算力分配架构，在 nuScenes test 达 `82.4 mIoU`、SemanticKITTI test 达 `70.2 mIoU`；因未下载 IEEE Xplore 全文 PDF，其精确 FLOPs/延迟/硬件及 $p,q$ 比例标为 **`未报告（仅检索公开摘要）`**。

---

## 三、 核心效率论文 18 项要素深度精读表

> 按照本项目标准严格列全每篇关键论文的 **18 项要素**（特别拆清张量形状、信息流向、消融反证与在本项目中的工程边界）。

### 表 3.1 高效点云骨干、超点分区与视觉 Token 压缩（`P62–P68, P70, P71`）

| 18 项维度 | P66 **SEPatch3D** | P67 **ALGM** | P71 **EZ-SP** | P70 **DiveUp** | P62 **OA-CNNs** | P68 **MVPruner** |
|---|---|---|---|---|---|---|
| **1. 完整标题** | *Revisiting Token Compression for Accelerating ViT-based Sparse Multi-View 3D Object Detectors* | *ALGM: Adaptive Local-then-Global Token Merging for Efficient Semantic Segmentation with Plain Vision Transformers* | *EZ-SP: Fast and Lightweight Superpoint-Based 3D Segmentation* | *DiveUp: Learning Feature Upsampling from Diverse Vision Foundation Models* | *OA-CNNs: Omni-Adaptive Sparse CNNs for 3D Semantic Segmentation* | *MVPruner: Dynamic Token Pruning for Accelerating Multi-view Vision-Language Models in Autonomous Driving* |
| **2. 作者/年份/出处** | Mingqian Ji, Shanshan Zhang, Jian Yang (2026, **CVPR 2026** 录用) | Narges Norouzi, Svetlana Orlova, Daan de Geus, Gijs Dubbelman (2024, **CVPR 2024** 录用) | Louis Geist, Loic Landrieu, Damien Robert (2025/2026, **ICRA 2026** 录用) | Xiaoqiong Liu, Heng Fan (2026, arXiv 预印本) | Bohao Peng, Xiaoyang Wu 等 (2024, **CVPR 2024** 录用) | Nan Yang, Zhanwen Liu 等 (2026, **ECCV 2026** 录用) |
| **3. 标识符 / 链接** | [arXiv:2604.14563](https://arxiv.org/abs/2604.14563) | [arXiv:2406.09936](https://arxiv.org/abs/2406.09936) | [arXiv:2512.00385](https://arxiv.org/abs/2512.00385) | [arXiv:2603.13571](https://arxiv.org/abs/2603.13571) | [arXiv:2403.14418](https://arxiv.org/abs/2403.14418) | [arXiv:2606.27660](https://arxiv.org/abs/2606.27660) |
| **4. 代码开源** | ✅ `github.com/Mingqj/SEPatch3D` | ✅ 正文公布免训/微调接口 | ✅ 整合入 `superpoint_transformer` 生态 | ✅ `github.com/Xiaoqiong-Liu/DiveUp` | ✅ `github.com/Pointcept/Pointcept` | 暂未见公开 Repo 链接（HTML 未披露） |
| **5. 解决的问题** | 多视角 ViT-L 推理极慢 (`1.3s/帧`)，而现有 Token 剪枝毁掉背景负样本致 `mFP` 飙升 | 密集像素分割 ViT 序列长，单纯局部合并留存全局冗余而全局合并破坏边缘 | 传统 `SPT/SPG` 超点靠 CPU `PCP` 图割且依赖手工几何特征，难端到端与实时运行 | 单一 VFM 特征上采样边缘仍受限且双阶段精调显存重 | 稀疏 3D CNN 缺大感受野与内容自适应，而 3D Transformer 显存与延迟过重 | 多视角驾驶模型采用固定均匀裁剪比例，浪费关键视域算力与丢失细节 |
| **6. 根因分析** | 稀疏检测需要保留完整空间上下文以抑制误报；直接丢 token 会制造空间拓扑空洞 (`mFP 35.4%->53.2%`) | ViT 浅层相邻同质背景（天空/路面）呈高度局部相似，深层存在远距跨区同质语义冗余 | `Cut Pursuit` CPU 求全局极小能量割属串行递归瓶颈，GPU 难以充分并行 | 单一教师特征存在高频偏差与角点伪影，交叉注意全局计算显存大 | $O(K^3)$ 使 $7^3$ 大核参数暴涨至 `465M`，常规 $3^3$ 又无法自适应物体尺度 | 驾驶不同朝向相机信息密度完全非均匀，浅层与深层对视觉 Token 需求动态演变 |
| **7. 解决方案** | **SPSS** 时空异构补丁缩放 (`(18,20)`) + **IPS** 图像信息熵筛选重要补丁 + **CGFE** 跨粒度上采样拼接融合 | **CLAP**（第 1 层小窗相似度均值合并）+ **GBM**（第 5/7 层基于阈值动态确定 $r$ 的全局二部图合并） | **`60k` 稀疏 CNN 学边嵌入** + 全 GPU 平行 **Weakly Connected Components (WCC)** 贪心级联超点合并 | 收集多 VFM 构建局部中心质心 **COM 共识关系场 $\mu(p)$** + 熵 $H(p)$ / 峰度 $K(p)$ 去伪影过滤 | 空间多尺度体素网格金字塔自适应聚合 + 深度可分离自适应关系卷积 (`ARConv`) | **Stage 1** 按视内多样性分预算（保跨层一致 Token）；**Stage 2** 按与主任务/查询相关性动态跨视重配 |
| **8. 结构与张量/信息流** | $\mathbf{I}_{V\times 3\times H\times W} \xrightarrow{\text{SPSS } p=18/20} \mathbf{T}_{N_c}$ 粗 token + IPS 选高熵微块重编码 $\mathbf{T}_{N_f}$ $\xrightarrow{\text{CGFE}}$ 对齐回单一高密特征图送入稀疏检测器 | $\mathbf{X}_{L_1 \times C} \xrightarrow{\text{CLAP }(w\times w)} \mathbf{X}_{L' \times C}$ 进第 2~4 层 $\xrightarrow{\text{GBM}(t)}$ 合并成 $\mathbf{X}_{L'' \times C}$，最终由 unmerge 索引恢复全高分辨网格解码 | $\mathbf{P}_{N\times F} \xrightarrow{60\text{k SparseCNN}} \mathbf{e}_{N\times d}$；计算连边权重 $w_{uv}=\|\mathbf{e}_u-\mathbf{e}_v\| \xrightarrow{\text{GPU WCC 阈值}}$ 得层次化超点图 $\{\mathcal{P}_1,\mathcal{P}_2\}$ $\xrightarrow{330\text{k Transformer}}$ | 多教师 $\{\mathbf{F}^{(k)}\} \rightarrow$ 算局域加权质心位移 $\boldsymbol{\mu}(p)\in\mathbb{R}^2$ 及离散度 $H(p)$、峰度 $K(p)$；学生上采样器接收 $(\mathbf{F}_{\text{lr}}, \mathbf{I}_{\text{hr}})$ 预测邻域亲和权重聚合得 $\mathbf{F}_{\text{hr}}$ | 多级体素 $\mathbf{V}_s \xrightarrow{\text{自适应权重头 } \text{Ctr}}$ 动态加权聚合 $[1,2,3]$ 尺度感受野；`ARConv` 动态产生深度通道卷积权 | $\mathbf{X}^v_{P\times M\times D}$ 在浅层算图内相似方差分配保留量 $M_p^{(1)}$；深层用引导特征计算视角相关性分值重赋 $M_p^{(2)}$ 并丢弃 `90%` |
| **9. 输入 / 处理 / 输出** | **入**：6 路视频图像 $\rightarrow$ **处**：大小 Patch 双路选择融合 $\rightarrow$ **出**：压缩高价值 token 序列 | **入**：2D ViT Patch 序列 $\rightarrow$ **处**：两阶段无参特征合并 $\rightarrow$ **出**：原分辨率特征 | **入**：原始 $(x,y,z,\text{rgb/int})$ 点云 $\rightarrow$ **处**：学边嵌入 + GPU 并行 WCC 聚类 $\rightarrow$ **出**：逐点语义分割标签 | **入**：低分 VFM 特征 + 原高分图 $\rightarrow$ **处**：基于 COM 共识核局部上采样 $\rightarrow$ **出**：高分密集语义特征 | **入**：体素坐标与特征 $\rightarrow$ **处**：无注意自适应尺度卷积 $\rightarrow$ **出**：多任务密集预测 | **入**：多视角视觉 token + 任务查询 $\rightarrow$ **处**：两阶段分层预算裁剪 $\rightarrow$ **出**：精简 10% 多视角视觉序列 |
| **10. 有效原因与机制** | 不丢失背景任何空间格点（只是在非关键区用大 Patch `20×20` 粗编码），关键目标区域保持高分辨且通过 CGFE 补偿分辨率鸿沟 | 先在浅层以 $O(N)$ 极低开销消除邻近同质冗余（如成片路面），大幅瘦身后进中间层再安全消除全局重复冗余 | 将“求语义边界”交给可学习的极小 3D 稀疏 CNN，用无分支全并行的 WCC 替换高开销图割迭代 | $\boldsymbol{\mu}(p)$ 在物理边缘指向质心内部不依赖特定编码器维度，峰度指标 $K(p)=\|z\|_\infty/\|z\|_2$ 直接压制高范数伪影点不致模糊边界 | 不需二次 Pairwise 注意矩阵，通过金字塔多格尺与中心自适应权直接匹配不同几何跨度目标 | 符合“浅层视内冗余特征平滑、深层视角使命分化”客观规律，避免盲目对重要前视或关键区域等比例误删 |
| **11. 数据集** | nuScenes, Argoverse 2 | ADE20K, Cityscapes, COCO-Stuff, Pascal-Context | S3DIS, KITTI-360, DALES, Building-79M | Pascal VOC, COCO, ADE20K, Cityscapes, NYUv2 | ScanNet v2, ScanNet200, S3DIS, nuScenes, SemanticKITTI | DriveLMM-o1, DriveLM, MAPLM |
| **12. 基线模型** | StreamPETR (ViT-B/L), ToC3D, SparseBEV, DETR3D, Sparse4Dv2 | Segmenter (Seg-B/L), ToMe, ATS, EViT | SPT, SPNet, PTv3, MinkowskiNet, KPConv, PointNeXt | FeatUp, LoftUp, JAFAR, AnyUp, NAF | PTv2, OctFormer, SphereFormer, MinkowskiNet, SparseUNet | FastV, SparseVLM, DART, DivPrune, Prune2Drive |
| **13. 量化提升** | `640×1600`: `-57.7%` 延迟 (`1309.9->554.4ms`), NDS `62.7->62.4`; Fast `-48.4%` **零掉点** | Seg-L ADE20K: `438 vs 672 GFLOPs`, `10->16 im/s`, mIoU `51.8->52.7` | S3DIS 全网吞吐 **`1.7M pt/s`** (`72×` 快于 PTv3), `0.39M`, 6-fold `76.1%` | 相比 AnyUp: FLOPs `328.5->265.1G`, `5.5->17.8 FPS`, VRAM `6.0->1.7G`, VOC `83.85->85.08` | ScanNet `76.1%`, nuScenes `78.9%`, Sem.KITTI `70.6%` (`213ms / 3.6G`) | 保留 10% Token 提速 `3.80×–4.97×`, 精保率 `94.5%–98.5%` |
| **14. 核心消融依据** | Tab 4/6/7: 单用 SPSS 仅 `58.8` NDS，加 CGFE 回升至 `60.4`，联合 IPS 达 `60.3`；Cropr 丢 token 令 mFP `35.4->53.2%` | Tab 消融：先 CLAP 后 GBM 显著优于反序或单阶段；无微调仍可提速且近无损 | Tab III: 学边嵌入 (`69.6`, `1.7M pt/s`) 优于手工特征 (`69.5`) 且极快于 CPU PCP (`67.8`, `0.3M pt/s`) | Tab 4: 把 DiveUp `COM` 监督加给 `JAFAR/NAF` 可稳定各自再涨 `+0.79 / +0.63` VOC | Tab 5–8: `ARConv` (`76.1`) > 金字塔池化 (`75.0`) > MSA (`73.5`)；Depthwise > Grouped | Tab 5/6: 两阶段总裁剪开销合计耗时占比较主干极低，且显著跑赢 Prune2Drive |
| **15. 仍存局限** | 粗细 patch 边界需要网格重对齐模块 (`CGFE`)；暂仅在目标检测而非逐点反投影融合验证 | SpaceCache 实验证明将其直接搬去处理稀疏 3D 点云时精度崩溃 | 仍需一定点密度建邻接图，极稀疏单扫描边界下学习嵌入会受点间距跳变制约 | 在原生已自带密集对齐（如 DINOv3）上绝对增益空间小于 DINOv2/SigLIP | 金字塔网格尺度集合靠经验人工选定，极远零星孤立点不如全局注意力 | 文本依赖引导策略用于纯分割时需替换为点云/视锥引导查询 |
| **16. 与 DITR / 本项目关系** | **高价值启发**：可用 **LiDAR 投影占用分布图**取代信息熵充当天然“细 Patch 选择器”，非投影背景用大 Patch，投影聚焦区保留细 Patch | 严厉提示**不可把 2D token 合并乱搬到 3D 点云**，只可用于 2D DINOv2 特征侧加速测试 | 极强兼顾**方向三盲区传播 + 超低显存高效引擎**：`0.25GB` 单帧且边嵌入自带阻断防溢出 | 对现行 `b1_anyup_official` 构成强有力**精度-效率双优平替对照**，且峰度 $K(p)$ 直接助力 `B2` 去伪影 | 证明纯稀疏自适应卷积在低显存与无需注意上界上有实力对标重 Transformer | 直接支撑 DITR 多路相机 **按点云覆盖度/图像质量动态分配视觉算力预算** |
| **17. 对应 B1–B25 状态** | 新增建议：**`B26` (投影引导非均匀视觉编码)**；尚无代码/配置 | 关联 **`B1/B26`** 视觉侧加速对照；未接代码 | 新增建议：**`B27` (GPU 学习边超点传播)**；未接代码 | 直接升级补入 **`B1.5`**（现 `B1` 已接 `AnyUp/UPLiFT/JAFAR/LoftUp` CPU mock） | 对应 **`B7` / `B8`** 高效卷积对比基线；未接 | 直接支撑 **`B26`** 与 `B15/B23` 多路资源分配 |
| **18. 需补实验** | 需建 `EXP-EFF-2` 在 DITR 上测 6 相机“大背景+小投影ROI”加速实测 | 需验证 2D DINOv2 内 `CLAP` 对点反投影边缘 IoU 影响 | 需建 `EXP-EFF-3` 验其在 nuScenes/KITTI 的轻量超点传播增益 | 需建 `EXP-P1-ImgUp` 补充 `DiveUp` 对标 `UPLiFT/AnyUp` | 可作为纯 3D 低成本对比组纳入独立基准 | 需测不同覆盖率视角（前视 vs 后视）不均衡算力预算实验 |

### 表 3.2 动态多模态路由、超长距稀疏融合与时序内存复用（`P63, P64, P73–P75, P79–P80`）

| 18 项维度 | P79 **SpaceCache** | P80 **LADY** | P73 **DynMM** | P75 **LRS4Fusion** | P63 **LION** | P64 **Voxel Mamba** |
|---|---|---|---|---|---|---|
| **1. 完整标题** | *SpaceCache: Intermediate Feature Reuse for Efficient Semantic Segmentation on Point Cloud Streams* | *LADY: Linear Attention for Autonomous Driving Efficiency without Transformers* | *Dynamic Multimodal Fusion* | *Self-Supervised Sparse Sensor Fusion for Long Range Perception* | *LION: Linear Group RNN for 3D Object Detection in Point Clouds* | *Voxel Mamba: Group-Free State Space Models for Point Cloud based 3D Object Detection* |
| **2. 作者/年份/出处** | Dongheon Yang 等 (2026, arXiv 预印本) | Jihao Huang 等 (2025/2026, **IEEE RA-L** 录用) | Zihui Xue, Radu Marculescu (2022/2023, **CVPRW MULA**) | Edoardo Palladin 等 (2025, arXiv 预印本) | Zhe Liu 等 (2024, arXiv 预印本) | Guowen Zhang 等 (2024, arXiv 预印本) |
| **3. 标识符 / 链接** | [arXiv:2610.21207](https://arxiv.org/abs/2610.21207) | [arXiv:2512.15038](https://arxiv.org/abs/2512.15038) | [arXiv:2204.00102](https://arxiv.org/abs/2204.00102) | [arXiv:2508.13995](https://arxiv.org/abs/2508.13995) | [arXiv:2407.18232](https://arxiv.org/abs/2407.18232) | [arXiv:2406.10700](https://arxiv.org/abs/2406.10700) |
| **4. 代码开源** | ✅ `github.com/YangDongHeon/SpaceCache` | 依赖 `flash-linear-attention` (`github.com/fla-org`) | ✅ `github.com/zihuixue/DynMM` | 暂未见公开 Repo | ✅ 项目主页公布 (`happinesslz.github.io/projects/LION/`) | ✅ `github.com/gwenzhang/Voxel-Mamba` |
| **5. 解决的问题** | 点云视频流逐帧在全场景重算中间深层特征极其浪费算力，而 Token Merging 引入高额 gather 开销 | 多帧传感器融合用交叉注意力导致计算随历史帧数 $N$ 二次增长，边缘端 OOM | 传统多模态模型对简单样本和复杂样本运行完全一致的厚重算路 | 超远距 (`250m`) BEV 空间构建触发 $\mathcal{O}(R^2)$ 网格与显存崩溃 | 点云窗口注意力难以扩大分组半径以建立长距连接 | 体素序列化强制切分多组会破坏 3D 物理邻域完整性 |
| **6. 根因分析** | 深层 Stage 3–4 相邻帧空间区域重合率高达 49–88% 且跨帧特征一致度 91–93%，仅微小物流变需重算 | 标准 Softmax QKV 必须缓存全量历史 Key/Value 导致推理时显存随 $T$ 扩张 | 各模态在不同空间点与样本上信息冗余极高 | 稠密体素/BEV随距离平方递增而 250m 外 LiDAR 极稀致海量空格计算浪费 | 注意力按序列点平方耗算，分组只能维持 `~256` 小邻域 | 空间填充曲线即便局部连续，切段成组仍强制在组边界截断联系 |
| **7. 解决方案** | **零训练**空间块特征哈希缓存：**Mask Gate + Reuse Gate + Commit Gate**（世界量化单元索引 + 龄/置信驱逐） | 用 **RWKV-7 线性注意力 (`LICA`)** 替换跨模与时序交叉注意力：`S_t = S_{t-1} + k_t v_t^T` ($\mathcal{O}(1)$ 隐状态增量更新) | 路由门控预测融合元策略 (`O1: x1` 跳过重模 / `O2: x1+x2` / `O3: weighted`) 联同资源约束 $\lambda$ 优化 | **稀疏 Voxel+Image Token 直接交互** + 基于 **Vision Mamba + MGU** 的轻量深度补全 (`64ms`) | 大窗分组线性 RNN（`Mamba/RWKV/RetNet/TTT` 可换）+ 3D 空间描述符 + 自回归前景体素生成 | **无分组全场景单 Hilbert 序列** + 双尺度 SSM (`DSB`) + 隐式窗口相对位置编码 (`IWP`) |
| **8. 结构与张量/信息流** | 当前体素经自车位姿投至全球网格 $\mathbf{v}_{i,t}\in\mathbb{Z}^3 \xrightarrow{\phi}$ 标量哈希查表；命中且龄 $\le L$ 且上帧预测置信 $\ge \theta$ 则跳过计算直接复用缓存特征 $\mathbf{f}$，新/低置信区算后回写 | 每帧多模编码得 $x_t$ 映为 $\mathbf{k}_t,\mathbf{v}_t,\mathbf{q}_t$，仅与有限维度矩阵态 $\mathbf{S}_{t-1}$ 增量乘加后直接输出规划/融合表征，无须重访历史帧张量 | $G(\mathbf{x})\rightarrow \mathbf{g}$ (Gumbel-Softmax 硬开关)；若选纯点云专家 $E_1$ 则零跳过 Depth/Image 编码或跳过复杂交互融合 cell | 稀疏点云体素与多视图 ViT DINOv2 蒸馏后特征直接对齐，补全分支迭代 MGU 精调深度至 250m | 体素分组大小 `(4096,2048,1024,512)` 顺序过 `3D SFD + LinearRNN`；空前景体素填零后经线性 RNN 自回归密化 | 全场景激活体素排成 `L` 长单一条带 $\xrightarrow{\text{前/后向 DSB}}$ 多stride 压缩与隐式窗位置嵌入 |
| **9. 输入 / 处理 / 输出** | **入**：时序点云+自车位姿 $\rightarrow$ **处**：Stage 3/4 局部哈希缓存免算 $\rightarrow$ **出**：高加速语义分割 | **入**：当前帧雷达/相机特征+上刻状态 $\mathbf{S}_{t-1}$ $\rightarrow$ **处**：$\mathcal{O}(1)$ 线性状态交互 $\rightarrow$ **出**：时序融表 | **入**：多模态张量 $\rightarrow$ **处**：逐层条件选择计算路径 $\rightarrow$ **出**：精度与算力平衡输出 | **入**：稀疏 LiDAR + 视觉图 $\rightarrow$ **处**：稀疏补全+双模token自监督交互 $\rightarrow$ **出**：0–250m 检测与深度 | **入**：稀疏体素 $\rightarrow$ **处**：大组双向线性 RNN $\rightarrow$ **出**：BEV 目标检测表 | **入**：全局点云体素 $\rightarrow$ **处**：全场景 Hilbert 无分组 SSM $\rightarrow$ **出**：检测表征 |
| **10. 有效原因与机制** | 静态结构占比高、连续变化小；置信驱逐精确锁定必须重算的边界与运动目标 | RWKV-7 态空间具有矩阵态更新能力且支持通道独立衰减，防止 Mamba 式的早年残余混叠 | Gumbel-Softmax 使离散算力路由端到端可微，配合算力惩罚逼迫模型学会只在必要处激活重支路 | 彻底抛开空间面积二次扩张，且轻量 Vim+MGU 替代笨重 Conv-GRU | 线性扫描使单组容量突破 `4096`，配合 3D 空间局部描述符打破 1D 空间降维损伤 | 消除了人为窗口边界效应；Hilbert 相比随机与 Z-order 在 Tab 6a 保全最好局部性 (`67.5 vs 66.0/67.0`) |
| **11. 数据集** | Waymo, nuScenes, ScanNet | NAVSIM, Bench2Drive | MM-IMDB, CMU-MOSEI, NYU Depth V2 | TruckScenes (长距 250m), KITTI-depth 等 | Waymo, nuScenes, Argoverse V2, ONCE, KITTI | Waymo, nuScenes |
| **12. 基线模型** | LitePT-B, Utonia, ToMe, ALGM, GitMerge3D | Transfuser, DRAMA, DiffusionDrive | ESANet, SA-Gate, CEN, LRTF | OGNI-DC, CompletionFormer, SAMFusion | DSVT, HEDNet, SST, FlatFormer, CenterPoint | DSVT, HEDNet, SST, CenterPoint |
| **13. 量化提升** | `LitePT-B` Waymo **`1.65×`** 加速 (`307->186ms`), GFLOPs `-48.7%`, mIoU 仅 `-0.71` (`72.82->72.11`) | Orin 上 50 帧仅 `187 ms / 480 MB` vs Transfuser `5729 ms / 8711 MB` (`30.6×` 快) | NYU-Dv2 `50.5->51.0%` 同省 `21.1%` 深度编码计算；省 `55.1%` 仅小幅降 `0.6%` | 250m 深度补全仅 **`64ms, 1.3GB`**, MAE 降 27%, 检出 `+26.6% mAP` | nuScenes test `73.9 NDS` (超越 DSVT `72.7`), 骨干 FLOPs 比 DSVT 降约 `42%` | nuScenes test `73.0 NDS`, 内存低于 DSVT (`3.7 vs 4.2G`) |
| **14. 核心消融依据** | Tab 3: **只缓存 Stage 3+4 (-41.1% FLOPs, 66.91)** 远优于缓存 Stage 0/1 (`65.28`); 年龄+置信驱逐使静态零降 (`ΔSta=0.0`) 而纯年龄在动体跌 `-5.3` | Tab IV/V: 验证若退回标准注意力则 `187->1330ms`；20 帧序列 `86.8 -> 90.9 PDMS` | Tab 3/5: 联合微调动态网关比单靠静态架构再多 `0.8–1.5%` | Tab 6/7: MGU 替换 GRU 省时 `364->213ms`; Vim 替换 ResNet50 省半数显存 (`2.9->1.3G`) | Tab 5–8: 大分组+`3D SFD`+体素生成各稳步拉升；RWKV/Mamba/RetNet 均高于 DSVT | Tab 6: Hilbert (`67.5`) > Window (`67.3`) > Z-order (`67.0`) > Random (`66.0`) |
| **15. 仍存局限** | 动态物体（车/人）若复用超期会掉 `-1.8~-3.9`；缓存阶段若选错（如 Stage 1）大跌点 | 原生聚焦于 BEV 决策规划，直接移植为密集逐点解码融合需配合空间交叉查找 | Stage-I 单靠随机丢模微调会掉至 `48.5%`，且原图未演示点云稀疏流上的硬跳过 | 本身做 3D 检测与远距深度补全，未在逐点语义分割直接比 `PTv3` | 序列扫描在 GPUs 上并行度不如短块 FlashAttention，真实延迟不如 FLOPs 比例惊艳 | Hilbert 模板显存随体素加密迅速增大，上采样结构亦偏简陋 |
| **16. 与 DITR / 本项目关系** | **可直接零代价迁移至因果时序分支**：与 `B21/B22` `LaCT` 记忆互补，只在高层语义Stage 3/4复用并设置信驱逐，跳过盲区外静态区域反复前向 | 给时序记忆提供了除 `LaCT` 之外的第二条严格 $\mathcal{O}(1)$ 显存引擎竞争对手（尤其适配多帧长队列） | 提供**“低互补/纯几何高置信区跳过相机前向或重融合头”**的训练可微路由范式 | 证明远距多模态不该走平方 BEV，应保持稀疏体素-点特征路线并可借助轻量深度补全改善遮挡 | 为 `PTv3` 窗口传播不足提供大窗线性状态竞争算子参考，解释为何简单 Mamba 并行跑不快 | 指明无分组全场景序列消除组边界截断的原理，适合改进 `PTv3` 室外切块边界语义断层 |
| **17. 对应 B1–B25 状态** | 建议新增 **`B28` (高层空间特征因果缓存复用)** | 补入 **`B21.4`**（线性注意时序记忆对照） | 建议新增 **`B29` (按覆盖/难度动态计算门控)**；结合 `P15` | 对应 **`B7` / `B13`** 远距稀疏补全参照 | 归入 **`B6` / `B8`** 线性 RNN 点云对照 | 归入 **`B6` / `B8`** 无分组 SSM 点云对照 |
| **18. 需补实验** | 需建 `EXP-EFF-4` 在 nuScenes 序列上测只缓 Stage 3/4 的 `ΔSta/ΔDyn` | 需设计小尺度 `LICA` 时序对比 `LaCT` 在 nuScenes 黑屏 1–5 帧表现 | 需建 `EXP-EFF-2/5` 测难点/盲区跳过或轻融合加速比 | 可作远距 `35m+` 稀疏融合补充对照 | 已可引用作为学术论证对比（非优先重编） | 可作为分析盲区切块问题的参照对照 |

---

## 四、 核心科学问题回答：面向 DITR 有限覆盖与低成本部署的机制抉择

### 4.1 Q-E1：多视角全图视觉编码 vs 按投影 RoI / 双粒度选择编码
1. **不能直接丢弃无投影区域的图像 Token**：`SEPatch3D` (`P66` Table 7/9) 用强实验数据证伪了朴素裁剪（如 `Cropr r=0.5` 直接丢弃半数视觉 token 后，因周围道路/建筑硬负样本与上下文丢失，误报率 **`mFP` 从 `35.4%` 暴涨至 `53.2%`**）。
2. **可行的高效替代机制 —— 投影引导双尺度补丁调度（Projection-Guided SPSS）**：
   - 将多相机原始输入按 `LiDAR 投影覆盖掩码` 切分为两类网格：**有密集点云投影前景/边界区块**保持标准高频小 Patch（如 $14\times 14$）或结合 `UPLiFT/DiveUp` 上采样恢复边缘；**无任何 3D 点落入的大片天空、遥远空白墙面或低熵平坦背景区**在送入 ViT 前合并为更粗粒度大 Patch（如 $20\times 20$ 或 `ALGM` 式浅层局域合块），最后仅对含点云投影区通过轻量化 `CGFE` 对齐采样。
   - **预期效果与条件**：既不破坏 DINOv2 全局自注意力所需的背景负样本拓扑，又能依据 SemanticKITTI (`~84%` 非投影像素/点稀疏) 或 nuScenes 高空/远景冗余削减 **35%–50%** 视觉前向 Token 数量（参考 `SEPatch3D` `-38.7%` 至 `-57.7%` 整网加速边界）。

### 4.2 Q-E2：基于覆盖率、特征不确定度或单模置信度的动态计算分配
1. **单视角/单帧整路级别开关（Coarse Gating, `DynMM` + `MVPruner` 启发）**：
   - 若某台相机在 `UP-Fuse U(u,v)` / 退化监控下整路极端夜间过暗/过曝无效，或全帧只有纯雷达能可靠覆盖大块平滑结构（如 SemanticKITTI 后方 85% 无人点，仅前视 1 路工作），直接把冗余相机从批处理队列硬门控短路 (`gate_cam=0`)，物理跳过对应视角的 DINOv2 前向与 `UPLiFT` 超分，实现真计算节省而非仅融合层掩膜置零。
2. **逐点级难度驱动精调计算（Fine Difficulty Routing, `DynaFusion` 概念参考 + `MSCR`）**：
   - 仅让纯点云分支初步解码不确定度高（如点特征熵高或处于小目标/前景边缘带 `BFANet` 边界分高）的 **Top-$p\%$ 稀疏点** 进入高开销的多候选偏移采样与深层交叉融合，而对几何已极其确凿的路面/建筑内部点直接由纯 3D 残差直通，既省计算又杜绝无益图像干扰污染（与方向五“高画质≠高增益”完美共振）。

### 4.3 Q-E3：多相机特征复用、`SpaceCache` 时序加速与动态鬼影边界
1. **单帧多相机重叠区复用**：`VIEW-MEAN` 已证后视覆写劣于多视图等权均值；在特征编码阶段，若引入多相机的统一 2D 适配器/上采样器，**所有 6 路相机应共享同一组轻量上采样权重（如 `UPLiFT` 单模块多相机并行 batch 推理）**，避免按相机独立实例化大头。
2. **跨帧时序稀疏复用安全准则（`SpaceCache P79` 实证定调）**：
   - **绝不复用底层细粒度 Stage 0–1 特征**（`SpaceCache Table 3b`：Stage 1 缓存虽仅省 `2.1% FLOPs` 却令 Waymo `mIoU` 跌近 `1.9` 分），**严格仅缓存高层 Stage 3–4**（Stage 3+4 命中率高达 `48%–51%`、单项削减 `-41.1%` 编码器 FLOPs 且精度跌落 $<0.3$ 分）。
   - **静态稳态与动态驱逐双保险**：必须联合 **年龄上限 (`L=4~8 帧`) + 上帧语义信心阈值 (`θ=0.85`)** 驱逐动态车辆/行人缓存条目，否则动态类 IoU 会下降 `1.8–5.3` 分。

### 4.4 Q-E4：GPU 超点分区 (`EZ-SP`) vs 序列化注意 (`LitePT`) vs 线性 SSM (`CloudMamba/LION/VoxelMamba`)
1. **参数效率极致（极端轻量边缘端）**：**`EZ-SP` (`0.39M`, `<2MB`, `0.25GB VRAM`)** 凭借学习型边界稀疏卷积 + GPU WCC 并行合并，实现了 `1.7M pt/s` 实时流吞吐，最适合低端机载或超省显存场景，但极端稀疏远距单线小目标受限于能否有效构边成超点。
2. **精度-延迟综合最优（自动驾驶通用主干）**：**`LitePT-S` (`12.7M`, `21ms`, `2.0GB VRAM`, nuScenes `82.2`)** 通过将浅层重注意转为稀疏卷积 (`C-C-C`) 并用零参数 `PointROPE` 消灭 `xCPE` 参数臃肿，无副作用打赢所有同级别 `46M` 以上骨架，是换代 3D 主干第一推荐。
3. **长程序列化 SSM (`LION`/`Voxel Mamba`/`CloudMamba`) 与线性注意 (`LADY`) 的算子警惕**：虽然理论复杂度全为线性 $O(N)$，但 `LION` 论文明确坦承其因果串行扫描在单卡墙上推理速度常落后于充分融合 CUDA 核的局部 FlashAttention；若要引入线性序列引擎处理跨窗盲区传播或长时流，优先选用经 `Flash Linear Attention` 优化并证实恒定 `187ms` 吞吐的 `LADY (RWKV-7)` 路线，或 `1MB` 块级可微快权重 `PoinTTT (LaCT)`。

### 4.5 Q-E5：真纯雷达推理基准修正建议（解决现行 `0-cam` 伪跳过问题）
- 针对 [RESOURCE_EXPERIMENT_RUNBOOK.md](../../RESOURCE_EXPERIMENT_RUNBOOK.md) L95 指出的问题，后续必须将 **`0-cam 逻辑屏蔽评测`** 与 **`0-cam 真跳过视觉 I/O 与 DINOv2 前向的部署延迟实测`** 彻底拆开；同时建立 `2DPASS/IPFP`（零推理视觉分支，0 图像算力）与 **按需稀疏视觉激活系统 (`LitePT + UPLiFT-FAST + 硬短路路由`)** 在完全一致的 **单卡 GPU（无 TTA、batch=1）** 下的端到端 ms 时延与峰值 MiB 显存实测对比表。

---

## 五、 效率专项实验提案（`EXP-EFF-1` 至 `EXP-EFF-5`）与 Codex 交接边界

> **职责边界**：本文档仅规划实验设计、对比自变量与评估指标协议；**严禁在调研分支直接修改 `pointcloud_lab/` 或 `configs/`**，待审定后移交工程分支逐项落地配置。

| 实验代号 | 对应方案编号 | 核心验证问题与竞争对照设置 | 必测效率指标（同卡同 batch=1 无 TTA） | 必测精度指标 | 预计改动量 |
|---|---|---|---|---|---|
| **`EXP-EFF-1`** |基线纠偏 + `P16`/`P06`/`P70`| **全链路真实算力拆解与真 0-cam Profiling**：用 CUDA Events 分解现行 `DITR` 单帧耗时 (`图像I/O` / `DINOv2` / `上采样` / `PTv3编码` / `四级融合解码`)；对比真跳过读图+DINOv2 的真 `0-cam` 延迟 vs 现有假屏蔽 `0-cam` | 单卡推理 Latency (ms)、Peak VRAM (MiB)、模块百分比耗时占比 | Clean 6-cam vs True 0-cam `mIoU` | 极低（纯 inference profiler 脚本，零训练） |
| **`EXP-EFF-2`** | `B26` (Projection-SPSS) + `B29` (动态路由) | **视觉端加速边界验证**：对比 ① 原图 6 路 `DINOv2` 全送；② 基于 LiDAR 覆盖的粗/细双尺度裁剪或浅层 `ALGM` 局部合并；③ 退化/空白视图硬短路开关 (`gate=0`) | 6-cam 视觉分支 Latency (ms)、Token 削减率 (%)、峰值显存 | `mIoU_vis`, 小目标 IoU (`ped/bike/cone`), `mFP`（防虚警飙升） | 中（仅改视觉前处理与批组装包装） |
| **`EXP-EFF-3`** | `B1.2` (`UPLiFT-FAST`) vs `B1.5` (`DiveUp`) vs `B1.1` (`AnyUp-v2`) | **保流形特征超分同卡精准赛马**：在 nuScenes 6 相机与 SemanticKITTI 1 相机稀疏点云反投影下同卡测速，验证究竟 `UPLiFT-FAST` 还是 `DiveUp` 兼顾最低延迟与边缘 IoU | 单帧视觉超分耗时 (ms)、Forward/Backward 显存峰值 (MiB) | 边界带 `bIoU`、`mIoU_vis`、小目标 IoU | 低（模块已于前期接入研究生态） |
| **`EXP-EFF-4`** | `B28` (`SpaceCache`) + `B21` | **因果流缓存加速验证**：在 `PTv3/LitePT` Stage 3 & Stage 4 加零训练 `SpaceCache`（`Mask+Reuse+Commit`, 置信驱逐 $\theta=0.85$），测静态保真与动态安全 | 平均帧加速比 (`Speedup`)、平均跳算 GFLOPs/体素占比 | 全量 mIoU、分拆 `ΔStatic` vs `ΔDynamic` | 中（需序列化按连续场景 sequence 顺序评测） |
| **`EXP-EFF-5`** | `B8.1` (`LitePT-S`) vs `B27` (`EZ-SP` 超点传播头) | **极轻量化 3D 骨架/传播头基准（独立重训）**：对比 `PT-v3m1 (46.1M)` vs `LitePT-S (12.7M)` vs `+EZ-SP (0.39M 边嵌入超点扩散头)` 精度-显存-实时前沿 | 参数量 (M)、无 TTA 单遍 Latency (ms)、Peak VRAM (GiB) | Clean `mIoU`、`mIoU_vis / mIoU_inv`、SemanticSTF 跨域 `mIoU` | 高（独立重训队列，严格隔离兼容实验组） |
