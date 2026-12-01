# 第四阶段：高效融合网络架构与资源优化专项调研（2024–2026）

> **文档定位与核心纪律**：
> 1. 本文档专门面向《融合视觉与激光点云信息的协同语义分割方法研究》开展 **2024–2026 年网络计算效率与资源受限优化专项调研**，直面 `DINOv2 (ViT-L/g) × 6 相机 + PTv3 (46.1M)` 在实际训练与部署中的吞吐、显存与扩展性瓶颈。
> 2. **五类优化与效率维度严禁混同**：必须严格区分 ① **一般工程与系统资源优化**（DataLoader workers、prefetch、decoded cache、pinned memory 等）、② **模型训练效率**（微调参数比、反向显存、梯度步骤倍率、`seconds_per_step`）、③ **单帧推理效率**（无 TTA、`batch=1` 端到端模型算力耗时、Params/FLOPs/Peak VRAM）、④ **连续帧流式推理效率**（跨帧因果缓存复用与恒定隐状态内存）、⑤ **网络/算子算法创新**（轻量 3D 主干、稀疏边界阻断、条件计算门控等）。
> 3. **五类“覆盖率 / 占用率 / 收益比”概念严禁混同**：绝不把点云低相机覆盖率直接等价为“图像里也存在同比例无用像素或冗余 Token”。
> 4. **跨任务迁移边界与零杜撰原则**：所有指标均逐项核对自 `arXiv HTML5` 正文表格或官方公开会议论文页面；**原论文的目标检测（`NDS` / `mAP` / `mFP`）、VLM 预填充（Prefill）加速与室内点云吞吐，均只能作为机制启发或待验证假设，绝不可直接作为 DITR 室外逐点语义分割的预期结果**；未披露指标一律标注 `未报告（论文未披露）`，不同 GPU 与 TTA 配置绝不混表直比。

---

## 一、 项目现行效率与覆盖基准诊断（对齐代码库与实测状态）

### 1.1 五维效率分层账本：工程调优、已有剖析钩子与真实瓶颈

根据 [RESOURCE_EXPERIMENT_RUNBOOK.md](../../RESOURCE_EXPERIMENT_RUNBOOK.md)、[HANDOFF.md](../../HANDOFF.md) 及 `pointcloud_lab/` 现行代码（[training_setup.py](../../../pointcloud_lab/training_setup.py)、[train.py](../../../pointcloud_lab/train.py)、[throughput.py](../../../pointcloud_lab/throughput.py)、[evaluate.py](../../../pointcloud_lab/evaluate.py)、[resource_monitor.py](../../../pointcloud_lab/resource_monitor.py)），必须按五个正交维度拆解现状：

1. **一般工程与系统资源优化（非网络/算法创新）**：
   - 既有 DataLoader 调优实测（`DITR`, `Batch=6`, `seed=20261101`）：`Workers=4` 时单步约 `0.60 s/step`（阻塞取数 `120–200 ms`）；提至 `Workers=16, Prefetch=2` 后单步降至 `0.4865 s/step`（阻塞取数 `0.29 ms`），GPU 利用率中位数提升至 `~84%`，单卡峰值显存约 **`~20,229 MiB`**。此类调优（含 `decoded_train` 缓存、pinned memory、非阻塞 H2D 传输）由工程管线推进，已在 `throughput.py`（`measured_window` / `recorded_training` 读取 `trajectory.jsonl` 与 `train.log`）跟踪，**不计入论文网络创新**。
2. **模型训练效率（代码库已自带部分剖析能力）**：
   - `training_setup.ForwardPhaseProfile` 与 `train.py`（L239, L263–377）已内置第 `20` 至 `20 + profile_steps` 步的短窗口 `CUDA Event` 剖析，输出 `profile_h2d_ms_per_step`、`profile_model_stream_ms_per_step`、`profile_cuda_ms_per_step`、`profile_forward_modules_ms_per_step`（涵盖 `image_encoder`、`point_embedding`、`point_encoder`、`point_decoder`、`fusion_projection_{0..3}` 与 `lab_phase4`）、`samples_per_second`、`sampled_points_per_second` 及 `torch.cuda.max_memory_allocated()`。
   - 工程上需明确：引入双向 SAM/多步前向（如 `M-SAM`、`DVT`/`LoRA`）会直接改变“模型训练效率”，而推理端模块必须同步汇报**训练期额外开销**。
3. **单帧推理效率（当前评测存在“耗时口径盲区”与“0-cam 伪跳过”缺陷）**：
   - 现行 [evaluate.py](../../../pointcloud_lab/evaluate.py)（L409–475）已记录 `peak_allocated_bytes`，但其耗时字段明确标注 `"End-to-end tester wall time, not isolated model latency"`，包含数据加载、碎片整理（TTA `fragment_list`）等总体墙上时间，**尚未独立拆出 `batch=1`、关闭 TTA 下的纯模型前向 `CUDA Event` 分模块耗时及 `Params / FLOPs (MACs)`**。
   - **真假 `0-cam` 路径核实（基于 `phase4_multimodal.py` L218–253 与 `RESOURCE_EXPERIMENT_RUNBOOK.md` L95）**：仅 `b9_lidar_only` 与 `het_lidar_distill` 推理支路在模型侧将 `backbone.img_enc = nn.Identity()`、`proj_image_feat = nn.Identity()` 并跳过图像输入张量（`het_lidar_distill` 仅传 `coord/grid_coord/feat/offset`）；其余依赖 `image_mask` 置零或 `assign_image_feat` 屏蔽的基线/门控方案（即常规 `control` 跑 `0-cam`）**仍在 DataLoader 读取图像并执行完整的 DINOv2-L 前向编码**（DataLoader 若未按条件剔除读图还会产生额外 I/O 浪费），因此绝对不可把逻辑掩膜 `0-cam` 误当“真零图像计算延迟”。
4. **连续帧流式推理效率（尚未建立按场景序贯基准）**：
   - 如 `SpaceCache`（`B28`）通过跨帧体素哈希缓存复用 Stage 3+4、`LADY`（`B21.4`）以线性注意隐状态维持固定显存；此类收益严格依赖 **按连续帧时间序输入 + 可用自车里程计位姿**，对孤立帧（如 `SemanticSTF` 无时序连续流）不成立，且必须与单帧自身效率分别测评。
5. **网络/算子算法创新（`PT-v3m1 46.1M` 与 6 路视觉计算）**：
   - 当前 `PT-v3m1`（`46.1M`）约 **67%** 参数位于 `xCPE`，浅层高分辨体素自注意力主导单帧显存与计算，且高度依赖耗时 TTA。此外 **Phase 4 历史回执状态须客观陈述**：服务器历史曾返回 `695` 项完成（含 `208` 项训练与 `49` 项前置诊断），但与 `ab5e527` 静态全量展开（`797` 节点、`232` 训练、`43` 项 `D0/D2/D3/D4` 诊断）存在 `102 / 24` 口径差异，具体每项执行范围与原始产物仍在服务器核查 `queue.json` / `selection.json` / `reuse.json`，**不可写成全部尚未运行，亦不可直接认定全部已有有效结论**（见 [phase5_phase4_reuse_20261201.md](../../../records/analyses/phase5_phase4_reuse_20261201.md)）。

### 1.2 严正厘清五类“覆盖率 / 占用率 / 收益比”概念（禁止概念偷换）

在评估有限视觉覆盖与视觉编码冗余（如 `B26 / B29`）时，必须将以下五个物理与数学定义彻底隔离：

| 指标概念 | 物理对象与分母 | 已核实项目数字与口径边界 | 常见科学误区纠偏（严禁混同） |
|---|---|---|---|
| **1. 点云几何覆盖率** (`Point Geometric Coverage`) | 分母为全 `360°` LiDAR 扫描点（分全原始点 / 有效标签点 / 共类点），衡量几何上至少落入一台相机成像平面且深度为正的点占比 | • nuScenes **`pilot100`（仅 100 帧）全原始点**盲区 **`44.45%`** / 可见 **`55.55%`**，多相机重叠 **`4.76%`**（**仅百帧几何参考，不代表 6,019 帧有效标签点口径**，旧 `23.06%/6.59%` 已作废）；<br>• **SemanticSTF 验证集 250 帧**：全原始点 **`7.91%`** / 原生有效标签点 **`8.80%`** / 九共同类 **`9.62%`**；<br>• **SemanticKITTI `08/000000`**：原始点 **`16.18%`** / 有效点 **`15.04%`** | **最大认知陷阱**：Point Coverage 低不代表图像本身无用！SemanticKITTI 只有 1 台前视相机（~`90°` HFOV），其余 `270°` 点云当然不在该相机视野内，但前视画面内部并不存在同比例的“无用像素”！ |
| **2. 图像像素投影占用率** (`Image Pixel Projection Occupancy`) | 分母为某路或全部相机的 `2D` 总像素数（$V \times H \times W$），衡量有 LiDAR 投影落入的局部像素/邻域占比 | 尚待用 `het_coverage.py` 扩展实测（与激光线数/分辨率强相关：64 线 vs 32 线、以及相机朝向地面还是仰角天空差异极大） | 一张 2D 路面车辆图中，上方天空/远墙没有 LiDAR 落点，但车道/前车/行人表面几乎占满有效像素与语义上下文，绝不可把“84% 点云不在前方视锥”偷换为“前视图像 84% 像素无用” |
| **3. 视觉 Token 投影占用率** (`Visual Token Projection Occupancy`) | 分母为 ViT patch 网格总 Token 数（如 `DINOv2 27×48 = 1296 / view`），衡量命中至少 1 个（或 $\ge k$ 个）有效 LiDAR 点的 Patch 占比 | [diagnostics_suite.py](../../../pointcloud_lab/diagnostics_suite.py) `visual_patch_diagnostics` 已实现 `active_patches / (V×h×w)` 统计接口（待服务器全量跑出） | Patch 粒度远粗于单像素：即便单图仅有 2,000 个稀疏 LiDAR 点，分散开来也可能占用 `40%–70%` 的 $14\times 14$ Token 格子；且未命中点云的邻近 Patch 仍参与全局自注意力上下文交互 |
| **4. 遮挡过滤后的可靠对应比例** (`Post-Occlusion Reliable Correspondence`) | 剔除深度穿孔透射、外参错配（`SEA-RAFT α`）、图像强退化（`UP-Fuse U`）及高范数斑点/混合边缘 Patch 后的真实可信点占比 | `visual_patch_diagnostics` 已统计 `aliased_multi_class_patches` 与 `points_in_high_norm`；需结合 `EXP-D2/M2` 补齐遮挡与质量过滤前后分母差 | 几何投影成功 (`image_mask=True`) **绝不等于** 图像特征对当前点可靠可用 |
| **5. 实际获得正向分割收益的点比例** (`True Positive-Gain Ratio`) | 与纯 3D 基线逐点配对，统计 `Pred_3D != GT ∧ Pred_Fusion == GT` 占比 `CR_rec`（同时监控反直觉退化率 `CR: Pred_3D == GT ∧ Pred_Fusion != GT`） | [diagnostics_suite.py](../../../pointcloud_lab/diagnostics_suite.py) `fusion_oracle_and_intervention_stats` 已定义对应函数，**尚无真实模型跑出配对数字** | “几何有图 $\neq$ 模型用了图像 $\neq$ 图像帮了忙”——真正获得净收益的点占比远小于几何投影覆盖率 |

---

## 二、 2024–2026 高效网络与资源优化分类文献体系及实测账本

> **阅读深度、出处分级与跨任务换算禁令**：
> - `P05`, `P06`, `P07`, `P15`, `P16`, `P22`, `P23`, `P30`, `P41` 沿用 [10_literature_index_and_coverage.md](./10_literature_index_and_coverage.md) 原编号，本文补充其算力与硬件效率审计列；新增高效方法统一按 **`P62`–`P81`** 连续编号。
> - **严格跨任务警戒**：下表中的 **检测 `NDS / mAP / mFP`、`VLM Prefill` 提速与室内 ScanNet 吞吐，仅作为原论文所属任务的实测记录**，**绝对不能直接当作 DITR 室外逐点语义分割的预期加速比或精度保证**；任何迁移至 DITR 的性能数字，未经过本项目同硬件 CUDA 实测前，均严格列为**待验证假设**。

### 2.1 子类 A1：高效 3D 点云骨干（去冗余 PE、线性序列 RNN/SSM 与自适应稀疏卷积）

| 编号 & 论文 | 骨干 / 核心算子 | 参数量 (`Params`) | 计算量 (`FLOPs/MACs`) | 训练代价 | 推理时延 / 吞吐 | 实测硬件与批次 | 峰值显存 (`VRAM`) | 核心精度（数据集 / 协议） | 同硬件/同协议公平对比结论 |
|---|---|---|---|---|---|---|---|---|---|
| **P15 PTv3**<br>(CVPR 2024, `2312.10035`) | 序列化 Patch Attn + 稀疏卷积 `xCPE` | **`46.2M`** (文中表格 `46.1–46.2M`) | ScanNet 对比表含 **26.5G** (见 CloudMamba Tab 4 同台测算) | 训练期 ScanNet `151ms/scene`；nuScenes `119–125ms` (`1024/4096`) | 推理 ScanNet **`61ms`**；nuScenes **`44ms`** (`bs=1`) | **单卡 RTX 4090** (`bs=1` 测速表注) | ScanNet 训练 `6.8G` / 推理 **`5.2G`**；nuScenes 推理 **`1.2G`** | ScanNet val `77.5%` (joint `78.6%`)；nuScenes val `80.4%` (`81.2%`)；Sem.KITTI val `70.8%` | 同台 RTX 4090 下比 PTv2 (`191ms, 18.2G`) 快 `3.1×`、省显存 `3.5×`（但 `xCPE` 占 67% 参数） |
| **P16 LitePT-S / B**<br>(CVPR 2026 Highlight, `2512.13689`) | 前 3 级稀疏卷积 + 后 2 级 Attn (`C-C-C-A-A`) + **零参数 PointROPE** | **`LitePT-S 12.7M`**<br>`LitePT-B 45.1M`<br>`LitePT-L 85.9M` | 未报告（论文未披露总 FLOPs） | ScanNet 训练 (`AMP`): `LitePT-S 72ms` vs `PTv3 110ms` (**-34.5%**) | ScanNet 推理 (**无 AMP**): `LitePT-S 21ms` (`20ms` 含误差) vs `PTv3 51ms` (**-58.8%**); nuScenes `21.5ms` | **单卡 RTX 4090** (ScanNet 全 val 均值) | ScanNet 训练 **`2.3G`** (vs PTv3 `5.8G`, **-60.3%**); 推理 **`2.0G`** (vs PTv3 `4.1G`, **-51.2%**) | `LitePT-S`: nuScenes val **`82.2%`** (无 TTA `80.4%`), Waymo **`73.1%`**, Struct3D `83.6%` (`LitePT-B 85.1%`) | **严格同卡同数据对比**：比 PTv3 参数少 `3.6×` 且精度反超；与 PT-v3m1 权重**不兼容** |
| **P62 OA-CNNs**<br>(CVPR 2024, `2403.14418`) | 零自注意全稀疏 CNN：动态感受野 + 自适应关系卷积 (`ARConv`) | 未报告（正文未按 M 列出总参数量） | 未报告（论文未披露） | 4× RTX 3090 训 100 ep（`bs=16`，限 100k 点/场景） | `OA-CNN(S/B/L)`: **`117 / 190 / 213 ms`** | **RTX 3090**（Tab 9 & Fig. 2 同台评测） | `OA-CNN(S/B/L)`: **`2.1G / 3.3G / 3.6G`** | ScanNet val `76.1%`, nuScenes val `78.9%`, Sem.KITTI val **`70.6%`** | 同台 RTX 3090 下纯卷积方案优于 PTv2 (`75.4%`) 且速度最高可达 Transformer 对照的 $5\times$ |
| **P65 CamPoint**<br>(CVPR 2025 PDF + `github.com/freekatz/CamPoint`) | 虚拟相机可见性排序驱动线性复杂度状态空间模型 | `Tiny: 10.58–11.91M`<br>`Base: 15.78–16.06M` | `Tiny: 1.36–1.47G`<br>`Base: 1.80–3.70G` | S3DIS `7h` (`100 ep bs=8`); ScanNetV2 `44h` (`200 ep bs=4`) | `Tiny: 20–27 ms`<br>`Base: 22–28 ms` (vs `PTv3 61–94 ms`) | **单卡 RTX 4090** (S3DIS / ScanNetV2) | 未报告（CVPR PDF 未列 VRAM） | S3DIS `Area5 83.3% / 6-fold 94.7%`; ScanNetV2 `77.7% val / 77.5% test` | 同卡 RTX 4090 较 PTv3 参数少 `~2.9×`、延迟降 `~2.8–3.3×`；**Sec. 6 原文坦承“在动态场景下失效”**（强依赖固定 FPS 虚拟相机） |
| **P22 CloudMamba**<br>(AAAI 2026, `2511.07823`) | X/Y/Z 轴序列展开 + **分组选择性状态空间 (`GS6, g=3`)** | S3DIS **`16.56M`**<br>ModelNet `9.95M` | S3DIS **`4.922G`** (vs `PTv3 26.5G`, `PCM 72.1G`) | 未报告（正文未披露训练 GPU 时） | 未报告（仅汇报理论 FLOPs 与 Params） | **单卡 RTX 4090**（测算 FLOPs/Params） | 未报告（论文未披露） | S3DIS Area5 **`73.6%`** (`PTv3 73.4%`), ScanObjectNN `88.3%` | 同台 RTX 4090 测得计算量仅为 PTv3 的 **18.6%**（`4.922G vs 26.5G`），**缺室外 nuScenes/KITTI 与真实墙上 ms 延迟验证** |
| **P63 LION**<br>(arXiv 2024 预印本+项目主页, `2407.18232`) | 大分组窗口 Linear RNN (`Mamba / RWKV / RetNet / TTT` 支持) + `3D SFD` + 自回归体素生成 | WOD 3D 骨干：`LION-Mamba 1.4M`, `RetNet 2.0M`, `RWKV 3.0M` (vs `DSVT 2.7M`) | WOD Backbone: `Mamba 58.5G`, `RetNet 51.3G`, `RWKV 79.4G` (vs `DSVT-Voxel 100.8G`) | 8× Tesla V100 训 24 ep (`bs=16`) | 正文 Fig. 3 含速度图；Limitations **坦承并行推理速度仍逊于最优窗口 Transformer** | 8× Tesla V100（训练） | 未报告数字级峰值（仅称低于 Transformer） | nuScenes test `73.9 NDS / 69.8 mAP` (LiDAR det); WOD L2 `75.1/73.2` | **线性复杂度可支撑超大组 `(4096, 2048, 1024, 512)`**，但实测因果扫描并行效率限制使其墙上耗时不如 FLOPs 比例降得多 |
| **P64 Voxel Mamba**<br>(arXiv 2024 预印本, `2406.10700`) | **无分组**单序列 Hilbert 扫描 + 双尺度 SSM (`DSB`) + 隐式窗 (`IWP`) | 未报告（正文未列出精确骨干 M 数） | 未报告（论文未披露） | 8× RTX A6000 训 | 正文 Fig. 3 含 FPS-精度曲线（表内未给精确 ms/FPS 数） | **8× RTX A6000**（训练与内存测算） | Tab 5: **`3.7 GB`** (vs `DSVT-Voxel 4.2G`, `SST 6.8G`, `PV-RCNN++ 17.2G`) | nuScenes test `73.0 NDS / 69.0 mAP` (LiDAR det) | 证明取消分组切分减少边界几何割裂且显存低于 `SST/DSVT`，但 **Hilbert 曲线模板随体素分辨率提高占显著显存** |
| **P23 FRNet**<br>(IEEE TIP 2025, `2312.04484`) | 2D Range 视图 + `1×3` 激光束水平插值 + Frustum-Point 交互 | `Fast-FRNet 7.5M`<br>`FRNet 10.0M` | 未报告（论文未披露） | 未披露总 GPU 小时 | `FRNet`: **`29.1 FPS`** (`~34.4ms`); `Fast-FRNet`: **`33.8 FPS`** (vs `PTv3 20.2 FPS`, `MinkUNet 9.1–21.3 FPS`) | **单卡 GeForce RTX 2080Ti**（全表统一基准） | 未报告（论文未披露） | Sem.KITTI val `68.7%`, nuScenes val `79.0%`, nuScenes-C Fog **`69.1%`** | 同台 RTX 2080Ti 下速度比 PTv3 快 **1.44×–1.67×**，且纯 2D 卷积消除 3D kNN 后处理耗时 |

> **关键方法洞察**：`LitePT` 拆除了点云 Transformer 最隐蔽的参数黑洞（PTv3 的 `xCPE` 占 **67%** 参数）与最慢耗时段（浅层密点注意力），用 **`C-C-C-A-A + 零参数 PointROPE`** 确立了 `12.7M` / `21ms` / `2.0GB` 标杆；而 `LION` 的自诚局限提醒：**RNN/SSM 类算子的理论线性 FLOPs 优势在超大规模点云序列扫描下常受制于 GPU 扫描并行度，不能把 FLOPs 下降直接等同于端到端推理延迟同比例下降**，必须如 `LADY` 结合 `Flash Linear Attention` 算子核实机测速。

---

### 2.2 子类 A2：视觉 Token 裁剪 / 合并 / 自适应分块（直击 6 路 ViT 视觉编码冗余）

| 编号 & 论文 | 核心机制 | Params | FLOPs / MACs | 训练代价 | 推理延迟 / 吞吐 | 硬件与批次 | VRAM | 精度对比 | 同硬件/协议结论与对 DITR 启发 |
|---|---|---|---|---|---|---|---|---|---|
| **P66 SEPatch3D**<br>(CVPR 2026, `2604.14563` + 源码) | 空间感知补丁重构：**SPSS 整帧单一粗尺度 `(18,20)` + `score_predictor/IPS` 选前景微块 + `CGFE` 拼回单栅格** | 基线 `316.62M` -> `+SPSS/IPS/CGFE`: **`328.13M`** (`+3.6%`) | 未单独列 FLOPs，以实测骨干与全网耗时为准 | 多阶段微调（沿用 StreamPETR ViT-L 协议） | **640×1600** 整网 `1309.9 -> 554.4 ms` (**-57.7%**), 骨干 `1222.4 -> 507.7 ms` (**-58.5%**); Fast 版 `-48.4%` (`320×800` faster `317.0 -> 194.3 ms`) | **单卡 RTX 3090**（全表同机实测） | 未报告（论文未披露） | **3D 目标检测（nuScenes `640×1600`）**：Fast 版 NDS `62.7 -> 62.7`，**mAP `55.8 -> 54.5` (`-1.3`)**；Faster 版 NDS `62.7 -> 62.4`, mAP `55.8 -> 54.2` | **跨任务与源码实审结论**：`Cropr r=0.5` 剪枝令检测 **`mFP` 飙升 (`35.4%->53.2%`)**；源码 `SPSS` 靠时序 `temp_ref_points` 为**整帧**挑唯一 `ps=(18,20)` 再经 `CGFE` 覆写前景，**DITR 需去时序重构选块且实效属待验证假设** |
| **P67 ALGM**<br>(CVPR 2024, `2406.09936` + 源码) | **零新增参数**“先局部窗口聚合 (`CLAP` 第1层) $\rightarrow$ 中层全局二部图合并 (`GBM` 第5/7层)”（支持免训直接部署） | 零新增可训练参数（仅加阈值 `t`） | `Seg-L` ADE20K: `672 -> 438 GFLOPs` (**-34.8%**); Cityscapes: `1620 -> 1265 GFLOPs` | 无额外微调即有效（或按常规 SegViT 训练） | `Seg-L` ADE20K **`10 -> 16 im/s` (+60%)**; Cityscapes `6.2 -> 8.2 im/s`; **最高吞吐增益达 `+100%`** | **单卡 NVIDIA A100**（`bs=32`，50 iter 预热） | 未报告显存数（仅汇报 FLOPs 与吞吐） | 2D 分割 `Seg-L`: ADE20K `51.8 -> 52.7` (`+0.9`), Cityscapes `79.1 -> 79.6` | **两项重大源码与跨模态警示**：① `SpaceCache` 证 `ALGM` 不可搬入 3D（全跌 >1pt）；② 源码 `local_merge.py` **强写 `sqrt(N)` 方阵断言**，DITR `27×48=1296` 恰为 `36^2` 会**静默错折为 `36×36`**，移植必须改写非方阵显式 `(H_p,W_p)` 填充 |
| **P68 MVPruner**<br>(ECCV 2026 录用, `2606.27660`) | 多视图两阶段动态剪枝：浅层按视角信息多样性分配预算，深层按交叉注意力相关性跨视角动态分配 | 零主干新参数（轻量化评分头，总推理模块仅 `~3.55ms` DRA 等） | 保留 10% Token 时 FLOPs 降至 **`12.7%–20.0%`** (DriveLM/DriveLMM-o1) | 免微调即插即用（基于训练好的 VLM） | **VLM Prefill 阶段**提速 **`3.80×–4.97×`** (`DriveMM 1968 -> 395.6ms`)；VLM 生成总提速 `1.38×–2.69×` | **未报告（正文指向补充材料）** | Peak Mem 略降 (`16.47 -> 15.93 GB`) | **多视角 VLM 问答**：保留 10% Token 保持原 VQA 评分 **`98.0%` / `98.5%` / `94.5%`** | **跨任务界限警告**：VLM Prefill 提速与自回归问答保持率**绝不能直接换算为 DITR 密集逐点反投影视觉计算加速比**，仅启发“多相机视角预算应按视角信息复杂度/有效性动态分配，而非均匀切分” |
| **P69 DAR-TR-PEFT**<br>(CVPR 2025 PDF + `github.com/AVC2-UESTC/DAR-TR-PEFT`) | Token 压缩 PEFT 适配：`Diverse Attention Restorer` + `rank-48 TC` + Eq.(9) 后置残差掩膜 `M⊙FFN(X)` | **`Total 87.86M / Trainable 2.57M (2.92%)`** (`DINOv2-B`) | `k=0.3/0.5/0.7`: `67.91 / 90.83–91.54 / 106.14 GFLOPs` | 仅调 `2.92%` 参数 (`DINOv2-B 518×518` ADE20K) | 文中侧重 FLOPs 与帕累托（完整延迟见原表对比） | **单卡 RTX 4060 Ti**（CVPR 2025 PDF 实核） | 未报告 Peak VRAM | ADE20K Token 缩减帕累托前沿优于常规压缩基线 | **公式细节审计**：Eq.(9) 把 mask 放在 `FFN` 后可防 bias 塌缩；但 **Eq.(10) 隐含 `h=w=sqrt(p)` 方阵假设**，接入 DITR `27×48` 须改为显式长宽还原 |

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
| **P77 2DPASS** (ECCV'22) & **P78 IPFP** (CVPR'26 PDF) | **训练期多模态蒸馏/反投、推理期物理零图像分支** (`2DPASS`: MSFSKD; `IPFP`: `0.03M` Conv+深度中心反投进统一 3D 空间 + 异步对齐 Eq.8) | `2DPASS`: `26.5M` (SPVCNN); `IPFP`: **训练 `46.163M` (`+0.03M`) -> 推理纯 `PTv3* 46.160M`** | 未报告总 FLOPs | `2DPASS`: 多分支蒸馏; **`IPFP`: `0.213/0.204 vs 0.196 s/it`, `11.463 GiB`, `N/N_p=5%`, nuScenes 随机 3 图** | `2DPASS` Light: **`40–44 ms`** (vs Multi-branch `2374 ms`! **快 `54×`**); **`IPFP` 推理 0 相机等价纯 `PTv3*` 耗时** | `2DPASS`: **Tesla V100**; **`IPFP`: 单卡 RTX 4090 (`bs=1` 实测)** | `IPFP` 训练 `11.463 GiB` (RTX 4090) | `2DPASS` nuScenes `79.4%` (`80.8%` test); **`IPFP` (PTv3*): SK `68.6->71.1±0.3`, nuScenes `80.3->81.4±0.2`, Waymo `71.2->72.4±0.1`** | **解决无相机推理延迟的天花板路数，但 CVPR PDF 揭示双刃剑**：① Tab 6 证重型预训 2D 骨干 (`MobileNetV3 80.7 / EffNetV2-S 80.6`) 反逊轻量 `0.03M` Conv (`81.4`)；② 推理期零图像致其 nuScenes (`81.4`) 仍低于在线 `DITR 82.48`（缺实时纹理） |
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
| **13. 量化提升** | `640×1600`: `-57.7%` 延迟 (`1309.9->554.4ms`), NDS `62.7->62.4` / mAP `55.8->54.2`; Fast `-48.4%` **NDS 62.7 持平、mAP `55.8->54.5`**（目标检测） | Seg-L ADE20K: `438 vs 672 GFLOPs`, `10->16 im/s`, mIoU `51.8->52.7` | S3DIS 全网吞吐 `1.7M pt/s` (`0.39M`, 6-fold `76.1%`; 属超点架构重设与非同类骨干对标) | 相比 AnyUp (A6000): FLOPs `328.5->265.1G`, `5.5->17.8 FPS`, VRAM `6.0->1.7G`, VOC `83.85->85.08` | ScanNet `76.1%`, nuScenes `78.9%`, Sem.KITTI `70.6%` (`213ms / 3.6G`) | VLM Prefill: 保留 10% Token 提速 `3.80×–4.97×`, 问答精保 `94.5%–98.5%` |
| **14. 核心消融依据** | Tab 4/6/7: 单用 SPSS 仅 `58.8` NDS，加 CGFE 回升至 `60.4`，联合 IPS 达 `60.3`；Cropr 丢 token 令 mFP `35.4->53.2%` | Tab 消融：先 CLAP 后 GBM 显著优于反序或单阶段；无微调仍可提速且近无损 | Tab III: 学边嵌入 (`69.6`, `1.7M pt/s`) 优于手工特征 (`69.5`) 且极快于 CPU PCP (`67.8`, `0.3M pt/s`) | Tab 4: 把 DiveUp `COM` 监督加给 `JAFAR/NAF` 可稳定各自再涨 `+0.79 / +0.63` VOC | Tab 5–8: `ARConv` (`76.1`) > 金字塔池化 (`75.0`) > MSA (`73.5`)；Depthwise > Grouped | Tab 5/6: 两阶段总裁剪开销合计耗时占比较主干极低，且显著跑赢 Prune2Drive |
| **15. 仍存局限** | 源码核实 `SPSS` 依托时序参考点为**整帧选单一尺度 `(18,20)`**（非单图多分辨率分块），粗分块适配 DINOv2 固定 `14×14` 卷积与位置编码开销较大；原文仅验证检测任务 | **源码 `local_merge.py` 强写 `base_grid_H = int(math.sqrt(N))` 平方断言**（DITR `27×48=1296` 误折 `36×36`）；`SpaceCache` 证其直接进 3D 点云崩溃 | 仍需一定点密度建邻接图，极稀疏单扫描边界下学习嵌入会受点间距跳变制约；KITTI-360 源码默认喂入 `rgb` | 强依赖 `natten` (`na2d_qk/av`)；在 `DINOv3` 上增益小于 `DINOv2`；6 路推理仍增 6× 成本且原文承认严重图像噪声下退化 | 金字塔网格尺度集合靠经验人工选定，极远零星孤立点不如全局注意力 | 文本依赖引导策略用于纯分割时需替换为点云/视锥引导查询 |
| **16. 与 DITR / 本项目关系** | **机制启发与待验假设**：需以 `投影占用+边界` 替代信息熵，且先检验硬剪 Token 是否在密集分割同样引发边界误报上升 | 严厉提示**不可把 2D token 合并乱搬到 3D 点云**，只可用于 2D DINOv2 特征侧加速对照 | 极强兼顾**方向三盲区传播 + 超轻量构图**：需通过 `PTv3` vs `LitePT` × `有/无传播` `2×2` 试验剥离骨干与传播净收益 | 直接合入既有 **`B1 / EXP-B-UP-S14`** (`b1_s14_upsamplers_2ep` / `b1_b4_image_2ep`) 与 `AnyUp/UPLiFT/JAFAR` 同台测试 | 证明纯稀疏自适应卷积在低显存与无需注意上界上有实力对标重 Transformer | 仅启发 DITR 多路相机 **按视角覆盖度/图像质量动态分配视觉算力预算** |
| **17. 对应 B1–B25 状态** | 对应新增 **`B26` (投影引导非均匀视觉编码)**；尚无代码/配置 | 关联 **`B1/B26`** 视觉侧加速对照；未接代码 | 对应新增 **`B27` (GPU 学习边超点传播)**；未接代码 | **并入 `B1.5` (`B1` 族群)**（现有 `AnyUp/UPLiFT/JAFAR/LoftUp` 已接入 `official_upsamplers.py` 与 `b1_s14_upsamplers_2ep.json`） | 对应 **`B7` / `B8`** 高效卷积对比基线；未接 | 关联 **`B26` / `B29`** 多路动态路由 |
| **18. 需补实验** | **`EXP-EFF-2`** 单变量拆解硬删除、局部合并、粗细编码与投影区域选择 | **`EXP-EFF-2`** 测试 2D DINOv2 内 `CLAP` 单变量加速比与边缘 IoU | **`EXP-EFF-5`** (`2×2` 严格剥离 `PTv3` vs `LitePT` × 有/无超点传播) | **并入 `B1 / EXP-B-UP-S14`** 同配置补入 `B1.5 DiveUp`（取消独立重复赛马实验） | 可作为纯 3D 低成本对比组纳入独立基准 | 纳入 **`EXP-EFF-2`** 按视角动态预算开关实验 |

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

## 四、 `B26`、`B28`、`B29` 机制深度剖析与核心科学辩析

> 为彻底消除“只谈模块名称与跨任务收益、不写可证伪机理”的问题，下面严格按 **11 项机制要素** 逐一深度拆解效率/路由侧新增候选 `B26 / B28 / B29`（`B27 / B30 / B31` 见 [17](./17_deep_mechanisms_propagation_and_open_problems.md) 第四节）。**任何未在 DITR 室外逐点分割上实测的效果均明确归入“待验证假设”。**

### 4.1 四类视觉 Token 稀疏机制辨析与 `B26`（投影引导的粗细视觉编码）深度 11 问

#### 先厘清四类极易混淆的视觉侧加速机制（绝不可混为一谈）

| 机制类别 | 代表方法 | 对未投影/低熵区处理 | DINOv2 `patch_embed` 兼容方式 | 对全局自注意力上下文影响 | 边缘分辨率保持度 |
|---|---|---|---|---|---|
| **① 无投影 Token 硬删除** (`Hard Deletion`) | 类似 `Cropr` / 朴素 RoI 剪枝 | 按投影掩码直接从序列中剔除未命中 Token | 原生 `14×14` 卷积提特征后按二值掩码切片丢弃，保留对应 `pos_embed` 子集 | **高风险**：大幅破坏空间拓扑连贯性与背景硬负样本参照（`SEPatch3D` 在检测上实测 `mFP 35.4% -> 53.2%`；在逐点分割上需验证是否加剧前景假阳性） | 保留区维持 `1/14`，被误判未落点边缘彻底无视觉支撑 |
| **② 局部 Token 合并** (`Local Token Merging`) | `ALGM CLAP`（第 1 层窗合并）+ 可选中层 `GBM` | 不丢弃空间位置，将纹理均匀邻近 Token 平均合并为代表 Token 并记 unmerge 索引 | 完全使用原生 `14×14` `patch_embed` 与 `pos_embed`，合并发生在 Transformer 第 1 层内部 | 保留完整背景拓扑压缩表示，仅压缩同质天空/空白路面冗余 | 需在末级 unmerge 回 `h×w` 网格供 `grid_sample` 采样，合并区内部粒度变粗 |
| **③ 粗细混合补丁编码** (`Coarse-Fine Encoding`) | 借鉴 `SEPatch3D` (`SPSS + IPS/CGFE`) | 无点云投影平坦区用大尺度粗块保留全局骨架；有投影关键前景/边缘区保留细颗粒编码 | **核心难点**：冻结 DINOv2 `patch_embed` 核固定为 `14×14`，粗块需通过重采样/自适应缩放或权重插值映射，且须重插 `pos_embed` | 最稳妥地保留全局背景低频参考，避免背景真空导致注意分布坍塌 | 通过 `CGFE` 对齐回 `h×w` 后局部保留精细度，但**粗细接缝边界**存在潜在混叠跳变 |
| **④ 投影引导局部区域裁剪编码** (`Projection-Guided RoI`) | 仅裁剪含点云投影包围盒 / 高熵子图送 ViT | 完全切出不含点云的大片区域（如 SemanticSTF 空旷大雪地/远天）独立送入编码 | 子图按 $14$ 整数倍对齐裁剪，原图对应坐标索引截取（或重插）局部 `pos_embed` | **切断远距全局视角关系**，仅保留 RoI 内局部上下文，语义消歧能力可能下降 | 子图内部完整保持，但包围盒外零像素特征且多小框导致 batch 对齐困难 |

#### `B26` 机制 11 项完整剖析
1. **提出了什么问题**：多路高分辨图像经 DINOv2-L（`378×672 × 6` 路）全量密集自注意力编码与 `1024` 维上采样开销极大，而在有限相机或远天场景下（注意：**需严格区分点云覆盖率与视觉 Token 投影占用率，不能因 KITTI 仅 `16.18%` 点入画面就假设图片也有 `84%` 无用像素**），部分背景平滑像素确实缺少细粒度区分需求。
2. **为什么现有 `B1–B25` 不能充分解决**：`B1–B5`（`AnyUp`/`UPLiFT`/`SINDER`/`FiT3D`/`DINOv3`）默认对 6 相机全空间格点无差别执行全套 ViT 与超分计算，未引入视觉侧 Token 空间非均匀计算调度。
3. **核心技术原理（含 DINOv2 底层结构审查）**：
   - **固定 `Patch Embedding` 处理**：DINOv2 `patch_embed.proj` 为 `Conv2d(3, 1024, kernel_size=14, stride=14)`，不支持原生混合尺度卷积核。在粗细路径下若保留冻结 DINOv2 权重，必须二选一：① *无修改权重法*：先对整图按原生 $14\times 14$ 提取浅层 `patch_embed` 后，对无投影平滑区域做 Token 均值聚合（类似 `ALGM` 第 1 层聚合，仅占极小算力，零权重破坏），高覆盖/边界核心区保留原始 $14\times 14$ Token 进后续深层；② *自适应重插法*：对背景粗分块区域降采样像素至统一 $14\times 14$ 输入卷积，但会导致浅层频率特性变化，需轻微调适配器。
   - **位置编码 (`pos_embed`) 对齐**：DINOv2 使用可学习空间栅格 `pos_embed`，执行空间局部聚合、RoI 裁剪或变粒度拼接前，必须通过坐标对应切片或二维双三次插值（`interpolate_pos_encoding`）维持 Token 的准确 2D 几何相对位置，防止自注意力丧失“地面在下、天空在上”的空间先验。
   - **粗细特征对齐 (`CGFE`) 与全局上下文/边界精度**：合并后的 Token 经 ViT 深层后，按反向 unmerge/双线性对齐还原至统一高密网格 `(V, C, h, w)`，再交由既有 `assign_image_feat` 采样。特别注意：**若被裁剪截断的目标轮廓恰好落在“无投影粗块”与“有投影细块”交界带，粗块插值会加剧 $14\times 14$ Patch 边缘混叠**，因此投影核心掩码必须向外适当膨胀（如 $1$ 个 Patch）保护物体边缘。
4. **输入、处理过程与输出**：输入多视图 RGB $\mathbf{I}_{V\times 3\times H\times W}$ 及由 LiDAR 投影得到的有效占位图 $\mathbf{M}^{\text{tok}}_{V\times h\times w}$（及可选点边界热图）$\rightarrow$ 按选定单变量策略生成紧凑 Token 序列 $\mathbf{T}_{N'\times C}$ 与对应对齐索引/位置编码 $\rightarrow$ 送入 DINOv2 Transformer 块计算 $\rightarrow$ 还原回对齐网格 $\mathbf{F}_{V\times C\times h\times w}$ 输出给投影采样模块。
5. **与现有 `B1–B25` 区别**：`B1–B5` 聚焦固定密集视觉特征质量提升（分辨率、伪影、频域、LoRA），`B26` 专注于**视觉编码序列内部的空间计算预算分配**；两者在计算图阶段上正交但共享 `get_image_feat` 接口。
6. **参考论文实际证明了什么**：`SEPatch3D` (`P66`) 证明在 **ViT-L `640×1600` 多视角 3D 目标检测**上，硬删 Token（`Cropr`）会损害背景参考引发 `mFP 35.4% -> 53.2%`，而双粒度粗细重构能在检测上保住 `NDS 62.7`（但 **`Fast` 版 mAP 仍从 `55.8` 降至 `54.5`**）；`ALGM` (`P67`) 证明 `CLAP+GBM` 能在 **2D Seg-L (ADE20K/Cityscapes)** 上降 FLOPs `34.8%` 且小幅涨 mIoU；`MVPruner` (`P68`) 证明多视角 VLM 不同相机存在明显信息量分化。
7. **哪些效果仍然是待验证假设**：① **能否实质性大幅削减 DITR 视觉前向 Token 数量并转化为实测毫秒级加速比，严格列为待验证假设（前期跨任务估算的高缩减幅度并无本项目实测支撑）**——DITR 输入为 `378×672` DINOv2-L（单路仅 `1296` Token），且在 FlashAttention/TensorCore 上非规则变长序列的切分、gather/unmerge 开销极可能抵消 FLOPs 理论降幅；② “硬删无投影 Token 是否同样导致逐点语义分割前沿边缘/远景误报上升”尚未被分割实验证实。
8. **具体实现难点**：变长度异构视觉 batch 在 6 路相机间若每路保留 Token 数 $N'_v$ 不同，需要 `nested tensor`、变长 `cu_seqlens` FlashAttention 或固定补齐填充 `padding mask`，否则反向退化为各相机分别跑 `bs=1` 导致时延反升。
9. **公平对照**：在同权重初始化、相同 `PT-v3m1`、同 `seed=20261101` 与固定 `378×672` 下，按 `EXP-EFF-2` 严格单变量对比：`全图完整编码 (control)` vs `无投影 Token 硬删` vs `2D 浅层局部合并 (ALGM-CLAP)` vs `投影引导粗细编码` vs `投影 RoI 选择编码`。
10. **失败条件**：① `Token 投影占用率`本身很高时（如 64 线密扫且路面/近墙铺满全画面），可合并/粗化比例极低，重排/unmerge 额外耗时超过计算收益；② 粗细切换点落在远距 `pedestrian/traffic_cone` 旁边，造成 1–2 个关键 Patch 语义混叠失真；③ 只剩零星稀疏点时包围盒投影选择会误删重要周围场景上下文。
11. **所需数据与外部依赖**：除现行单帧标定矩阵与点云-像素投影掩码（`point_validity` / `image_mask`）外无额外外部数据依赖；若启用可学习重对齐 (`CGFE`)，需少步微调 `proj_image_feat` 与轻量对齐头。

---

### 4.2 `B28`（因果空间特征缓存）机制 11 项完整剖析

1. **提出了什么问题**：多帧连续自动驾驶场景中，静态路面、路缘石、大型建筑与停靠物体占据大量体积且跨帧外观语义变化极小，逐帧从头跑 `46.1M PTv3` 全尺度体素块造成流式推理高算力冗余。
2. **为什么现有 `B1–B25` 不能充分解决**：`B21/B22`（`temporal_memory.py`: `ema_memory`、`temporal_attn`、`lact_4d_memory`）旨在通过读写历史记忆来**改善精度/抗掉帧**，并没有从算子层面跳过静态体素块前向以换取流式加速；而 `2D Token Merging`（如 `ALGM` / `GitMerge3D`）经 `SpaceCache` 实测搬入 3D 时因不规则 gather 开销精度暴跌且往往负加速。
3. **核心技术原理（四类缓存严格区分）**：
   - **严分四种缓存层次**：① *原始数据缓存*（如工程级 `decoded_train` 点/图缓存，仅省磁盘解码，非模型创新）；② *2D 视觉特征缓存*（跨帧重投影上帧 DINO/上采样特征至本帧新坐标，受相机运动与畸变/遮挡剧变限制）；③ **3D 点云中间特征缓存（`B28 SpaceCache` 核心）**：对连续帧经过自车位姿变换 $\mathbf{T}_{t-1}^t$ 对齐到同一全球量化网格的高层稀疏体素（如 Stage 3+4）进行空间哈希查表，命中且满足准入条件的体素跳过当前帧块前向计算，直接复用前帧高层语义体素特征再与当前未命中/低置信前沿体素融合；④ *历史语义记忆*（`B21/B22 LaCT / LADY RWKV-7 / Cutie` 指针，更新隐式权重或压缩状态，不直接免算骨干特征提取）。
   - **严格因果约束与三大退化防线**：① 绝对禁止使用任何未来帧 $t+1$；② 缓存阶段严格限定于语义抽象度较高的 **深层体素（如 Stage 3+4）**，绝不缓存在几何细节极其敏感的浅层（`SpaceCache` 在 `LitePT-B` 上证实缓存 Stage 0/1 会掉近 `2 pt`）；③ **四维动态失效治理**：
     - **动态目标**：高速车/人穿过固定全局体素会引发“静态位置复用旧动态前景特征”（鬼影拖尾），需引入上帧动态类别先验（预测属 `car/pedestrian/bicycle/motorcycle` 等前景类强制缩短 TTL 至 $L=1$ 或禁止缓存复用）；
     - **定位偏差**：自车位姿噪声 $\Delta\mathbf{T}$ 随跨帧步数累加导致体素错格（跨越物体边沿）；
     - **缓存年龄 (`TTL`)**：无论特征多稳，超过年龄阈值 $L_{\max}$（如 `4–8` 帧）强制到期驱逐重算，截断位姿误差与长期漂移累积；
     - **特征失效**：光照急剧变化（驶入隧道/阴影突发）、或视觉侧新暴露物体边界导致局部特征分布过时，由 **预测置信门 ($\max p \ge \theta$) 与新进视觉观测标识** 联合触发实时失效刷新。
4. **输入、处理过程与输出**：输入当前帧点云 $\mathbf{P}_t$、历史位姿变换矩阵 $\mathbf{T}_{t-1}^t$、以及历史帧在全局量化体素索引上的缓存字典 $\mathcal{C}_{t-1}=\{(\text{key}: \text{hash}(v_x,v_y,v_z), \text{val}: (\mathbf{f}, \text{age}, c_{\text{conf}}, y_{\text{dyn}}))\}$ $\rightarrow$ **Mask Gate**（匹配命中且 `age <= L_max`、`c_conf >= theta` 且非动态实例、且无新相机暴露边界突变）$\rightarrow$ 未命中体素送入深层稀疏卷积/注意计算，**Reuse Gate** 直接回填命中体素特征 $\rightarrow$ **Commit Gate** 更新缓存写回并剔除过期键 $\rightarrow$ 输出当前帧分割特征与日志。
5. **与现有 `B1–B25` 区别**：`B21/B22` 是为了跨时间窗融合更多视觉/时空线索（提升 `mIoU_inv` 或黑屏稳健性），`B28` 核心目标是 **保持精度尽量不掉前提下，减少连续帧深层 3D 重复计算**（与 `B21.4 LADY` 可对比或叠加）。
6. **参考论文实际证明了什么**：`SpaceCache` (`P79`) 证明在 **Waymo / nuScenes 纯点云 `LitePT-B` 与 `Utonia` 连续流**上，免重训仅缓 Stage 3+4 可获得 `1.31×–1.65×` 实测推理加速且保持静态类 `ΔSta=0.0`，但动态点若不加置信驱逐会掉 `-1.8 ~ -5.3`。
7. **哪些效果仍然是待验证假设**：① **`SpaceCache` 从“纯点云 `LitePT-B`”迁移到“DITR 四级多模态视觉注入 `PT-v3m1`”时，若可见区图像本身发生光照/动态遮挡变化，直接复用前帧含图像融合的高层特征是否安全、实际跳算比能达多少**，完全未知；② **`ΔStatic / ΔDynamic` 在带 6 相机同步输入 DITR 上的真实权衡与速度收益**，必须在 nuScenes 连续 `val` 序列实测。
8. **具体实现难点**：`PT-v3m1` 采用 Hilbert/Z-order 序列化和下采样池化，在解码器 `SerializedUnpooling` 与带跨窗口注意力之间局部跳过体素计算会打乱 `point.offset` 与序列化邻域索引；工程上需谨慎决定缓存粒度是**整块体素注意力阶段前后的特征矩阵**还是基于重构的子集索引重写，避免额外 scatter/reindex 耗时反超节省。
9. **公平对照**：按连续 `scene_token` 时间序回放 nuScenes `val` 序列（禁止跨 scene 缓存污染）：① 无缓存逐帧完整模型；② 仅缓存 `Stage 3+4`；③ 错缓 `Stage 0+1`（负对照）；④ 仅固定年龄驱逐；⑤ 加置信阈值驱逐；⑥ 再叠加动态类别强制刷新/禁缓。
10. **失败条件**：① 数据集无连续时间帧与准确自车位姿（**如 `SemanticSTF` 独立随机帧场景彻底不可用**）；② 高密度动态交叉路口（大量运动目标触发高频驱逐）；③ 自车高速剧烈转弯或位姿估计严重漂移。
11. **所需数据与外部依赖**：必须依赖按时间戳严格因果排序的 `sample_token -> prev` 序列元数据、`ego_pose` 齐次变换矩阵（与 `B21/B22` 共用 `view_coverage.py / ordered_memory` 管线），无需外部新增预训练权重。

---

### 4.3 `B29`（动态计算门控）机制 11 项完整剖析

1. **提出了什么问题**：面对跨数据集、不同可见覆盖率（SemanticSTF `7.91%` vs KITTI `16.18%` vs nuScenes）和复杂光照变化，静态系统对所有相机视图与所有点云无条件执行完整高成本图像读取 + ViT 编码 + 超分 + 四级融合，既浪费推理算力，又会在恶劣/全冗余区放大视觉噪声干扰（“高画质 $\neq$ 高收益” + `0-cam 伪跳过` 问题）。
2. **为什么现有 `B1–B25` 不能充分解决**：
   - `phase4_hooks.py` 与 `phase4_multimodal.py` 核实结果显示：现行 `b15_*`（如 `b15_upfuse_drift`、`b15_dynamic_evidential`）及 `control (0-cam)` 等软门控方法，**仅仅把融合残差权重或 `image_feat` 乘零（权重=0），DataLoader 仍然读取 JPEG、GPU 仍然执行 `backbone.img_enc` (`DINOv2-L`) 前向与上采样**；仅 `b9_lidar_only` 与 `het_lidar_distill` 推理端物理置换为 `nn.Identity()`（全静默）。系统尚未建立**条件化、样本自适应的“真计算路径跳过”机制**。
3. **核心技术原理（严格区分“权重=0”与“真正跳过计算”）**：
   - **权重置零 (`Weight Zeroing`, 非真加速)**：仅令融合加法分支 $\gamma \cdot \mathbf{F}_{\text{img}} \to 0$。可防负面特征干扰分割结果，但 `img_enc`、上采样及大部分交叉投影张量计算均已发生，推理延迟与峰值显存 **几乎零下降**。
   - **两级真正跳过计算路径 (`True Compute-Path Skipping`)**：
     1. *视图/帧级粗短路（I/O 与编码真跳过）*：依据相机接入状态掩膜 `active_camera_mask`、先验视角覆盖统计或极轻量前置帧间缩略退化快检（若触发整路 `EMM`/严重暗污关停条件），在输入模型前或 `get_image_feat` 入口**直接剔除无效视角进入 batch（或全路空缺时绕开 `DataLoader` 读图与 `backbone.img_enc`、`upsampler` 调用）**，仅令点云主干独立完赛；
     2. *点/体素级细路由（融合算子稀疏跳过）*：由纯 3D 预备/主分支（`Sequential IB` 后备路径）先产出逐点分类不确定度 $H(\hat{y}^{\text{3D}}_p)$ 与空间边界标识，仅对“具备有效可见图像对应 且 3D 预测高熵模糊”的 **Top-$p\%$ 难样本子集** 提取索引调用高耗多候选采样 `ProposalFusion` / 交互解码，对 3D 已极度笃定且无冲突收益的大片平坦路面点完全跳过交叉融合算子核。
4. **输入、处理过程与输出**：输入点云 $\mathbf{P}$、活跃相机列表及待选图像（条件加载）$\rightarrow$ ① 相机状态/质量粗网关判定哪些视图送入编码；② 仅选定视角经 H2D 与 `DINOv2-L` + 上采样；③ 点云主干产生基础特征与点不确定度分值；④ 仅对筛选子集索引执行图像投影插值与融合残差更新；⑤ 输出融合 logits、各路真实跳过统计率与实际耗用延时。
5. **与现有 `B1–B25` 区别**：`B15/B18/B25` 主要关注特征可靠性权重与纯 3D 下限安全（属表达层）；`B29` 在其安全网关基础上增加 **前置路径开关与算子条件索引调度（属计算图执行层）**。
6. **参考论文实际证明了什么**：`DynMM` (`P73`) 在 **RGB-D `NYU-Dv2`** 上证明 Gumbel 条件跳过深度分支可削减 `21.1%–55.1%` 理论 MAdds 而近乎无损；`DynaFusion` (`P96`, 仅摘要核实) 在点云语义融合概念上提出按体素熵筛选 Top-$p\%$ 难样走双视角注意；本项目 `b9_lidar_only` 已验证静态移除 `img_enc` 接口在工程上可行。
7. **哪些效果仍然是待验证假设**：① 动态点/体素路由按条件索引分流时，额外的条件判断、`nonzero`/`scatter` 索引收集以及非连续内存访存开销，在现代 GPU（尤其是多级 CUDA kernel 下）是否真能产生高于全量向量化运算的端到端毫秒加速，尚属**待验证假设**；② 若前置图质量检测本身仍需加载原图并跑局部卷积，**必须在 `EXP-EFF-1/2` 下精算其自身开销并验证“真跳过（含不读图 vs 仅跳 `img_enc`）”相对于整套全开的实际端到端毫秒盈亏**！
8. **具体实现难点**：① `PyTorch` 多视角张量常假定 `V=6` 固定形状，按帧内不同活跃相机数跳过视图会打破固定 `B×6` batch 维度，需展平有效相机视图索引 `(sum_V_active, 3, H, W)` 编码后再按偏移还原；② 在训练阶段使用硬阈值跳过可能使门控梯度断开，需要 `Gumbel-Softmax / Straight-Through Estimator` 或联合 `B25` 纯 3D 辅助损失稳住路由训练。
9. **公平对照**：必须拆出三条直接对照：`control`（全开 6 路）vs `权重置零软门控`（测纯精度屏蔽效果，验证算力无降）vs `B29 真计算路径跳过`（先测仅跳 `img_enc` + `proj_image_feat` 计算，再测连同跳过无效相机 DataLoader 读图与 H2D），在同一张 GPU、固定 `batch=1` 无 TTA 下汇报毫秒时延。
10. **失败条件**：① 低质检测延迟自身过大；② 每帧活跃相机频繁在 `{4,5,6}` 间抖动导致 `cuDNN`/显存缓存反复重分配拖慢吞吐；③ 阈值设定过高错把本需视觉拯救的远距小目标当作“3D 已饱和”跳过融合。
11. **所需数据与外部依赖**：依赖纯 3D 辅助头输出与每帧相机状态掩膜；若需连带优化读图 I/O，需要 DataLoader 支持按条件掩膜延迟读图（lazy camera decoding）或分相机按需加载接口。

### 4.4 `B28` vs 线性状态记忆及 `LitePT` vs `SSM` 实测警戒结论

1. **序列 SSM 算子效率警醒 (`LION P63` & `CloudMamba P22`)**：虽理论上 `Mamba/SSM` 对 $N$ 个点呈线性复杂度 $O(N)$，但 `LION` 原文 Limitations 明确指出因果序列化扫描的 GPU 并行度受限，端到端推理墙上耗时往往不如充分融合 CUDA 核的局部窗口 FlashAttention；因此任何线性序列路线必须用同机实测 `batch=1` 墙上毫秒定音，而非单看理论 FLOPs（`LADY P80` 借助 `Flash Linear Attention` 核实现 Jetson Orin 恒定 `187ms` 可作参照，属规划控制框架需适配迁移）。
2. **`0-cam` 真实部署加速衡量底线**：真纯雷达（`b9_lidar_only` / `2DPASS` / `IPFP`）与按需跳过视觉系统（`B29 + B26`）必须在完全一致的硬件、单帧 `batch=1`、关闭 TTA 条件下同时记录端到端毫秒时延与峰值 MiB 显存，严禁将融合层 `mask=0` 冒充零图像开销。

---

### 4.5 核心效率算法开源源码级实现解剖与 DITR 八问工程迁移审计（`SEPatch3D` / `ALGM` / `DiveUp` / `DynMM` / `SpaceCache`）

> 本节直接依据五个核心仓库官方源码逐行核查其真实张量流、隐藏前提与 Bug 陷阱，严格逐一回答八项迁移工程问题，严禁以论文文字示意图代替真实代码实现。

#### (1) `SEPatch3D`（`Mingqj/SEPatch3D` —— `B26` 粗细视觉编码核心参照）
- **原论文实测边界核查**：nuScenes `640×1600` 多视角 3D 目标检测（StreamPETR `EVA-ViT-L` 基线 `316.62M -> 328.13M`），单卡 **RTX 3090** 上整网 `1309.9 -> 554.4 ms (-57.7%)`、骨干 `1222.4 -> 507.7 ms (-58.5%)`，Fast 版 `-48.4%` (`NDS 62.7->62.7`, `mAP 55.8->54.5`)；直接 `Cropr r=0.5` 剪枝令检测 `mFP 35.4% -> 53.2%`。**跨任务迁移严禁直接按检测 `mFP/NDS` 推算 DITR 分割表现**。
1. **实际工作机制与核心公式**：精读 `light_eva_flexivit.py`（L726–896）与 `toc3d_utils.py`（L489–613）表明：**`SPSS`（`AdaptivePatchSelector.update_patch_size`）实际上每时间步按时序参考点深度 `temp_ref_points` 为整帧选定唯一标量 `ps`（`18` 或 `20`），并不在单张图像内部混排多尺寸 Patch**；实际前向中仍先用 `patch=16` 提取浅层 `x_s` 喂给时序 `score_predictor`，再用 `FlexiPatchEmbed`（权重插值 `patch_embed`）按 `adaptive_ps` 算粗特征，将筛出的少量高分细前景与全图粗背景经 `GlobalTokenEnhancement` 做交叉注意增强后，调用 `batch_index_fill` 写回背景槽位，最终整张图以更粗分辨率 `(H//ps, W//ps)` 走完 24 层 ViT Block，并以 2D `gt_bboxes` 计算 `TokenSelectionLoss`。
2. **核心张量形状与 DITR 数据流对齐**：在 DITR (`V=6`, `378×672`, `DINOv2-L` `14×14`, `C=1024`) 下若仿写 `light_eva_flexivit.py`：输入 $\mathbf{I} \in \mathbb{R}^{6\times 3\times 378\times 672}$；细分支 `patch=14` 输出 $(6, 1296, 1024)$；粗分支若取 `ps=21/28`（见第 6 条整除重构）得粗栅格 `N_c`（如 `ps=28` 仅 $\sim 13\times 24=312$）；`GlobalTokenEnhancement` 执行 $(B, N_c, 1024) \times (B, N_f, 1024)$ 交叉注意；`batch_index_fill` 回填后输入 ViT-L 24 层再反还原为 $(6, 1024, 27, 48)$ 交 `assign_image_feat` 插值。
3. **如何迁移至 DITR**：挂接在 `pointcloud_lab/image_branch.py`（`_wrap_get_image_feat` 包装 `DINOv2-L` 前向），仅作为 `EXP-EFF-2` 中 `b26_coarse_fine` 单变量臂，**严禁私自改写原 `DITR` 默认前向**。
4. **可直接复用的机制**：`FlexiPatchEmbed` 权重双线性重采思想（针对 `DINOv2 patch_embed.proj Conv2d(3,1024,14,14)` 与 `interpolate_pos_encoding`）、`GlobalTokenEnhancement` 粗背景-细前景交叉融合模块思路。
5. **必须重新设计的组件**：① **完全删去时序参考点与 2D 框监督**：DITR 单帧无 `temp_ref_points` 且点云语义数据集不总提供 2D `gt_bboxes`，必须以 `point_validity / image_mask` 投影占用图（加 1-patch 边缘膨胀）+ 深度跃变/边界热图替代 `score_predictor` 与 `TokenSelectionLoss`；② **重选粗 Patch 步长**：原 `(18, 20)` 不能整除 `378×672`（`672/18=37.33`，`378/20=18.9`），必须换为能与 $14$ 或画面尺度整除协调的步长（如 `ps=28` 需补齐至 `392×672` 得 `14×24=336` 或直接基于 `patch=14` 先聚合 `2×2` 再精补）。
6. **源码隐含问题与实装风险**：`light_eva_flexivit.py` L762–763 使用 `pad_sequence(..., padding_value=0)` 对齐 batch 内不同视图选中微块数 `N_f`，**全零填充若未严格配 `key_padding_mask` 会向自注意力注入零向量偏置**；更重要的是 DITR 原输入仅 `1296` token（远小于 StreamPETR `640×1600` 的 `4000–6400` token），再同时跑“细 embed + 粗 embed + CGFE”极易导致额外核发射抵消 ViT 计算节省。
7. **竞争性技术路线**：① `ALGM CLAP`（无需 `FlexiPatchEmbed` 重算，原生 `14×14` 后浅层直接局部合并，更契合冻结 DINOv2）；② 投影引导 RoI 局部子图编码（`b26_proj_roi`）；③ `MVPruner` 式按视角重要度剪枝。
8. **独立对照与验证**：在 `EXP-EFF-2` 同协议（`DINOv2-L + PT-v3m1`, `378×672`, 单卡 `bs=1` 无 TTA）单独运行 `b26_coarse_fine` 对标 `control`、`b26_hard_drop` 与 `b26_local_merge`，实测 `img_enc` 毫秒、Peak VRAM、边缘错误率与 `mIoU_vis`。

#### (2) `ALGM`（`tue-mps/algm-segmenter` —— `B26` 零参数 2D 局部合并核心参照）
- **原论文实测边界核查**：ADE20K / Cityscapes / COCO-Stuff / Pascal-Context 2D 分割（`Segmenter Seg-B/L`，单卡 **NVIDIA A100**, `bs=32`, 50 iter 预热）：`Seg-L` ADE20K `-34.8% FLOPs` (`672->438G`)、`10->16 im/s` (`+60%`)、`51.8->52.7`。`SpaceCache Tab 1` 实证将 `ALGM` 硬搬入 `LitePT-B` 3D 点云导致全部设定精度跌 >1 pt。
1. **实际工作机制与源码路径**：`local_merge.py`（`conditional_pooling`, `CLAP` 第 1 层 `2×2` 窗口局部余弦相似度聚合）+ `global_merge.py`（`GBM` 中深层基于固定/动态相似度阈值的二部图全局合并），全程**不引入可训练权重**，维护合并源索引 `source` 供解码前 unmerge 复原空间栅格。
2. **核心张量形状与 DITR 数据流**：DITR `DINOv2-L` 输出浅层块张量 $(B\cdot 6, 1296, 1024)$（忽略 CLS/Register 后空间序列 $N=27\times 48=1296$）；经改写后的非方阵 `CLAP`（`2×2` 合并）按内容相似度动态缩为 $(B\cdot 6, N', 1024)$（带 `unmerge` 源映射矩阵），走完深层 ViT 后按 `source` unmerge 还原回 $(B\cdot 6, 1296, 1024) \to (B, 6, 1024, 27, 48)$，与 `grid_sample` 完全无缝对接。
3. **如何迁移至 DITR**：严格限制在 **2D `DINOv2-L` 编码器内部第 1 层（`CLAP`）及可选中层（`GBM`）**，通过 `image_branch.py` 挂钩注册为 `EXP-EFF-2` `b26_local_merge`；**绝对禁止迁移进 PTv3 3D 主干**。
4. **可直接复用的机制**：余弦相似局部窗口合并阈值判别逻辑、`source` 索引跟踪与末级 unmerge 回填几何栅格逻辑、零新增训练参数免重训特性。
5. **必须重新设计的组件**：① **改写方阵假设**：必须把 `conditional_pooling` 中的隐式正方形反推替换为显式传入 `(H_p, W_p) = (27, 48)`；② **奇数高度边界安全填充**：由于 $H_p=27$ 为奇数，需先将网格填充 1 行零相似哑元补齐至 $(28, 48)$ 再做 `2×2` 分窗（确保哑元行永不与真图像行合并），输出 unmerge 后裁回 $(27, 48)$；③ **处理 DITR 注册 Token (`CLS` / `Register`)**：合并只针对 $1296$ 空间 Patch，`CLS`/Register Token 必须跳过合并直接透传；④ **变长对齐**：6 视角同一帧内合并后长度 $N'_v$ 不同，需对批次统一按 $\max_v N'_v$ 补 `attn_mask` 或改写变长注意力。
6. **源码致命静默 Bug 发现（重点高亮）**：`local_merge.py` L29–33 原文代码为 `base_grid_H = int(math.sqrt(N)); base_grid_W = base_grid_H` 并断言 `base_grid_H * base_grid_W == N and base_grid_H % ws_h == 0`。**在 DITR nuScenes 输入 `378×672`（`27×48`）下，$N = 1296$ 恰好等于 $36^2$ 且 $36 \bmod 2 = 0$！这意味着直接调用官方 `ALGM` 不仅不会报错，还会安静地通过断言并把一张 `27×48` 的横幅街景图像强行错折为紊乱的 `36×36` 方阵，彻底破坏上下左右邻接空间拓扑**！（同时 `DAR-TR-PEFT` `CVPR 2025` Eq.(10) `h = w = sqrt(p)` 亦存在同等非方阵陷阱，移植时一并修复。）
7. **竞争性技术路线**：① `SEPatch3D`（粗细重编码）；② `b26_proj_roi`（投影引导裁剪）；③ `AnyUp / DiveUp / UPLiFT`（保持原 ViT 分辨率不变，仅压缩特征超分阶段计算）。
8. **独立对照与验证**：`EXP-EFF-2` 中单跑 `b26_local_merge` vs `control` vs `b26_hard_drop`，检验**仅开 `CLAP` 第 1 层**与**叠加中层 `GBM`** 在 `bs=1` 下真实墙上提速比及对远距小目标 `IoU` 的影响。

#### (3) `DiveUp`（`Xiaoqiong-Liu/DiveUp` —— `B1.5` 并入 `B1 / EXP-B-UP-S14`）
- **原论文实测边界核查**：VOC / COCO / ADE20K / Cityscapes / NYUv2；**单卡 RTX A6000 ×16 上采样协议（Tab 5）**：`0.66M`、`265.1G FLOPs`、`17.8 FPS`、`1.7 GB VRAM`，训练 `25K iter` 仅 **`1.5h` (A6000)**，VOC `85.08`（优于 `AnyUp 6.0 GB, 5.5 FPS, 328.5G, 83.85`）；在已原生具备高清特征的 `DINOv3` 上提升幅度小于 `DINOv2-S/L`；论文 Limitations 指出在严重图像噪声场景下上采样表现会明显退化。
1. **实际工作机制与源码内核**：精读 `naf.py`（L1–121）、`attentions.py`（L1–95）、`rope.py`（L1–120）确认：推理结构核心为高分辨率灰度/RGB 经 `ImageEncoder`（含 `kernel=1` 与 `kernel=3` 双支路及 `2D RoPE`）产出 $C_{qk}=256$ 维空间 `Q, K`，再用 `natten` 邻域注意力算子 **`na2d_qk` + `na2d_av`（或新版 `na2d / cutlass-fna`）** 对低分辨 VFM 特征 `V` 做局部加权超分（条件约束 **`dim_v % 4 == 0`**，DITR `DINOv2-L 1024`-d 天然满足）；而多 VFM **质心共识场 `COM` 与峰度 $K(p)$ 只用于 `1.5h` 训练期监督，不增加推理侧教师骨干**。
2. **核心张量形状与 DITR 数据流**：输入 HR 图 $(B\cdot 6, 3, 378, 672)$ 与低分 `DINOv2-L` 特征 $(B\cdot 6, 1024, 27, 48)$；`ImageEncoder` 抽出多尺 `(Q, K)` 维度 `256`，局部窗口邻域注意直接聚集 `V` 并输出上采样至目标栅格（如 $2\times \to (54, 96)$ 或全图尺度 $(378, 672)$）的 `1024`-d 特征，直接接入 `official_upsamplers.py` 与 `proj_image_feat`。
3. **如何迁移至 DITR**：在 `pointcloud_lab/official_upsamplers.py` 新增 `DiveUp` 官方加载器并注册 `b1_diveup` / `b1_diveup_s14_official` 钩子，**彻底取消单独 `EXP-EFF-3`、直接并入既有 `b1_s14_upsamplers_2ep.json` / `b1_b4_image_2ep.json`** 同台对决。
4. **可直接复用的机制**：官方轻量 `0.66M` 推理器与预训练权重、局部 RoPE 邻域交叉注意、不依赖多 VFM 在线教师的纯推理特征保流形迁移。
5. **必须重新设计的组件**：若把 LiDAR 深度不连续掩码进一步引入“防跨边缘超分（方向四破局设想）”，需将纯 RGB `ImageEncoder` 输入扩展拼接稀疏深度阶跃图并重训邻域核（须先作为基线测完官方冻结版 `B1.5`，再建子消融验证深边引导版）。
6. **源码隐含问题与实装风险**：① **CUDA 算子强依赖**：直接依赖编译匹配的 **`natten`（`na2d_qk/av` / `cutlass-fna`）** 与 PyTorch/CUDA 版本；② **6 路批量显存放大陷阱**：论文 `1.7 GB` 系单图 A6000 上采样测定，DITR 端到端微调 `batch=6 × 6 views = 36` 张特征图同时上采样 $378\times 672 \times 1024$ 仍可触发显存激增（必须以真卡 `max_memory_allocated` 实测为准，必要时先将 `1024->256` 降维后超分或仅升 $2\times$）。
7. **竞争性技术路线**：同入 `B1 / EXP-B-UP-S14` 的 **`UPLiFT / UPLiFT-FAST`（无需 `natten` 高危 C++ 扩展、A5000 `41.6ms` 线性迭代）**、`AnyUp-v2`、`JAFAR`。
8. **独立对照与验证**：并入 `b1_s14_upsamplers_2ep` 与 `b1_b4_image_2ep`，严格同卡、同 `batch=1` 推理剖析输出 `DiveUp` vs `UPLiFT` vs `AnyUp` vs `Bilinear` 的边界错误率与 `Peak VRAM`。

#### (4) `DynMM`（`zihuixue/DynMM` —— `B29` 动态计算门控核心参照）
- **原论文实测边界核查**：`NYU Depth V2` RGB-D 分割（`ESANet ResNet50`）：`56.9G -> 43.4G MAdds`（Depth 分支 `-55.1%` 理论 MAdds, mIoU `50.5->49.9%`）或 `52.2G`（`-21.1%` MAdds, `50.5->51.0%`）；两阶段微调；原文主要汇报理论 MAdds 与模型参数，未提供端到端 CUDA 墙上 ms 表。
1. **实际工作机制与源码审查真相**：精读 `model_skip_mod_globalgate.py`（L255–395）发现极重要的工程事实——**`SkipGateESANet.forward` 在实际前向中仍然同时执行 RGB 与 Depth 两条主干的所有 Stem 与全部 4 个编码层**，只做权重软硬加权 `w * branch0 + (1 - w) * branch1`（文中统计的省计算出自纯计数模拟分支 `forward_flop`，并非真跳图前向）！
2. **核心张量形状与 DITR 数据流**：在 `pointcloud_lab/phase4_multimodal.py` 中，`encode_views` 已实现**按 `keep` 掩码在进入 `DINOv2` 前将有效视图从 `(B*V, 3, H, W)` 压紧为 `(N_active, 3, H, W)`** 的机制；而现有 `control`（0-cam `image_mask=0`）与 `b15_*` 软门控仍传输完整 `(B, 6, 3, 378, 672)` 执行读图与 ViT；扩展点级 `B29` 细跳过还须仅提取满足 `valid_mask & (H_3d > tau)` 的 $M' \ll M$ 稀疏点集送入多候选投影采样。
3. **如何迁移至 DITR**：沿 `phase4_multimodal.py`、`phase4_hooks.py`、`validity.py` 构建两级真跳过开关：① 视图级用已有 `encode_views` 式视图压紧配合 DataLoader 条件懒加载；② 点级对 `assign_image_feat` / `ProposalFusion` 按动态下标索引收集子集点运算后再散射加回残差，接入 `EXP-EFF-2` `b29_weight_zero` vs `b29_true_skip` 对照。
4. **可直接复用的机制**：`encode_views` 活跃视角张量压紧回填代码路径、`b9_lidar_only` 物理置空分支、Gumbel-Softmax / 直通估计 (`STE`) 可微二值网关训练公式与资源惩罚损失 $\mathcal{L}_{\text{seg}} + \lambda \mathcal{C}_{\text{compute}}$。
5. **必须重新设计的组件**：必须把 `DynMM` 的“伪跳过（权重=0 仍双向全算）”彻底重构为**两级真计算短路**：DataLoader 层按 `active_cam_mask` 免读无效 JPG，模型入口层免跑非活跃相机 `DINOv2-L` 与超分，融合头仅对高熵有效点索引算投影交互。
6. **源码隐含问题与实装风险**：① 若门控前置图像检测仍须先加载全套 `6×3×378×672` RGB 跑卷积，则读图 I/O 与 H2D 均已发生，必须在 `EXP-EFF-1/2` 单独扣出前哨计算耗时检验盈亏；② 帧间活跃相机数从 `6` 动态抖动至 `{0,2,4,5}` 会引发不同 shape batch 触发 `torch.compile`/显存分配器碎片化；③ 点级切片 `nonzero()` 同步引发 CPU-GPU 隐式同步点，可能令极小点数场景下的稀疏融算比全量矩阵乘更慢。
7. **竞争性技术路线**：① 全量离线知识蒸馏路线（`2DPASS` / `IPFP` / `het_lidar_distill`：推理永远 zero-camera、无任何动态分叉调度开销）；② `B26 ALGM/SEPatch3D` 固定计算流内部 Token 压缩。
8. **独立对照与验证**：`EXP-EFF-2` 必须把 **`b29_weight_zero`（权重置零但不跳分支）** 与 **`b29_true_skip`（先测仅跳 `DINOv2`，再测连同免读 JPG）** 并排跑在同张单卡 `bs=1` 无 TTA 下，同时校验 `SensorFailureBench` 与 `SemanticSTF`。

#### (5) `SpaceCache`（`YangDongHeon/SpaceCache` —— `B28` 因果空间特征缓存核心参照）
- **原论文实测边界核查**：Waymo / nuScenes 连续流（`2Hz`, 单卡 **RTX A6000**）及 ScanNet（**Jetson AGX Orin** 核延时 `43.3->35.5ms`）；**零重训外挂**于 `LitePT-B`（与 `Utonia`）：Waymo `307->186 ms` (`1.65×`), `2392->1226 GFLOPs (-48.7%)`, mIoU `72.82->72.11`；nuScenes `98->75 ms` (`1.31×`), `683->444 GFLOPs (-35.0%)`, mIoU `80.04->79.14`。**Tab 3(a) 揭露动态类隐患**：静态点 `ΔSta = 0.0`，但动态点即便加置信阈值 `θ=0.85` 在 `L=8` 下仍掉 **`ΔDyn = -1.8`**（`L=4: -1.1`，无置信门 `L=8` 暴跌 `-5.3`）。
1. **实际工作机制与源码钩子**：精读 `spacecache/policies/spacecache.py`、`stage_cache.py`、`region_key.py`、`helpers.py`、`litept_block.py`：`SpaceCache` 外挂钩住骨干 **`enc{DEPTH}.down`（`mask_gate` 计算全局量化体素命中掩码）** 与编码阶段末块（**`reuse_gate` 回填缓存特征 + `commit_gate` 写回新算高置信键并按年龄/置信驱逐**），主实验只缓 **Stage 3+4**（在 `voxel_size=0.05` 下对应 `0.4m / 0.8m` 粗体素层，论文验证缓 Stage 0/1 降 `~2 pt`）。
2. **核心张量形状与 DITR 坐标精度要求**：体素全局哈希将自车位姿变换 $\mathbf{p}_{\text{world}} = \mathbf{R}\mathbf{p}_{\text{ego}} + \mathbf{t}$ 量化为世界整数键 $\mathbf{v}\in\mathbb{Z}^3$；缓存字典按 `key` 存 `(feat [N_stage3/4 × C], age, conf)`；在 `PT-v3m1-image` Stage 3 (`C=256`) / Stage 4 (`C=512`) 处与点特征形状对齐。
3. **如何迁移至 DITR**：仅允许挂入 `temporal_memory.py` + `evaluate.py` `--ordered-memory-config` 的**按 `scene_token` 严格因果序贯评测流**（`EXP-EFF-4`），严禁用于 `SemanticSTF` 等无时间序随机帧数据集。
4. **可直接复用的机制**：全局量化网格哈希与 `RegionKey` 坐标对齐（含重要 `float64` 精度约束）、`Mask/Reuse/Commit` 三门与年龄 `TTL` + 置信度 $\theta$ 驱逐算法结构。
5. **必须重新设计的组件（DITR 多模态核心冲突）**：① **`PT-v3m1-image` 跨层图像流耦合冲突**：`SpaceCache` 原先运行在**纯点云** `LitePT-B` 上；而 DITR 中 `point.image_feat` 会经编码器 `SerializedPooling`（`max_pool`）向下压并送入 `SerializedUnpooling` 与 `4× proj_image_feat`。若某静止路口车辆或阴影体素在第 `t` 帧复用第 `t-2` 帧特征，则其携带的视觉语义也被静默锁定在旧光照/旧遮挡上——**必须为有“新相机可见性突变 / 新动态前沿暴露”的体素强制触发 `Commit` 失效重算**；② **解除 `batch_size=1` 硬编码并重写 `PTv3` 池化父子索引映射**：`PTv3` `SerializedPooling` 依赖完备 `point.pooling_parent` 与 `point.pooling_inverse` 供 `dec` 上采样还原，跳过 Stage 3/4 部分体素注意块时必须保持所有体素 `pooling_inverse` 索引连续不断链！
6. **源码致命实现陷阱发现（`helpers.py` & `spacecache.py`）**：① **`helpers.py` L106–113 明确注释必须使用 `float64` 做坐标全局变换且把 `+ t` 写在矩阵乘之外**——因为全局里程计平移坐标 `~10^3–10^5 m` 在 `float32 / TF32` 下直接丢失亚体素 `0.4m` 尾数精度导致跨帧哈希全未命中！② **`policies/spacecache.py` L308 源码硬写 `pose = pose[0]`，仅支持 `batch_size = 1`**（若错误用于大 batch 训练或并发评测将静默全错用第 0 样本位姿）。
7. **竞争性技术路线**：① `LADY P80` (`RWKV-7` 恒定状态显存跨帧记忆，同时增强时序分割而非仅跳算)；② `PoinTTT` 分块快权重更新；③ 无序单帧 `B27/B29`。
8. **独立对照与验证**：按 `EXP-EFF-4` 严格因果回放 nuScenes `val` scenes（同单卡 A6000/4090、`bs=1` 无 TTA），依次运行：`无缓存基线` vs `仅 Stage 3+4` vs `错缓 Stage 0+1` vs `仅 TTL` vs `+置信 θ` vs `+动态类保护 + 视觉突变失效`，强拆 **`ΔStatic` vs `ΔDynamic`** 与实测耗时比。

---

## 五、 效率与传播专项实验修订规划（`EXP-EFF` 去重修订版 + 正式指标体系）

> **去重与职责边界铁律**：
> 1. **与 Codex 已有系统严格去重**：不重复开发已实现的训练 `CUDA Event` 剖面与吞吐解析脚本；**`EXP-EFF-3`（保流形上采样同台对比）直接并入既有 `B1 / EXP-B-UP-S14` (`b1_s14_upsamplers_2ep.json` & `b1_b4_image_2ep.json`)，仅向该既有队列补充注册 `B1.5 DiveUp`**。
> 2. **单变量与物理隔离**：每个待比对子机制独立成组，禁止将多个效率策略捆绑为单个“黑箱改进”实验；**`LitePT-S (12.7M)` 与 `PT-v3m1 (46.1M)` 权重生态严格不兼容，必须按 `2×2` 正交矩阵与旧兼容支路分开汇报**。
> 3. **工程界限**：本文仅定实验协议与指标口径，严禁在调研分支直接修改 `pointcloud_lab/` 或 `configs/`。

### 5.1 修订后的 `EXP-EFF` 实验矩阵（`EXP-EFF-1, 2, 4, 5`；原 `EFF-3` 已并入 `B1`）

| 实验编号 | 状态与去重关系 | 严格单变量对照臂（独立运行，不捆绑） | 核心验证问题与评测协议（同一单卡、固定 `batch=1`、无 TTA、统一 `seed=20261101`） |
|---|---|---|---|
| **`EXP-EFF-1`** | **复用已有剖析钩子并补齐推理拆解缺口**<br>直接调用 `training_setup.ForwardPhaseProfile`、`train.py` (`profile_steps`)、`throughput.py`、`resource_monitor.py`（保持零 Torch 依赖）与 `evaluate.py --profile` (`peak_allocated_bytes`)；**仅补充目前缺失的 `batch=1` 无 TTA 单帧推理阶段拆解与理论复杂度核算** | ① `DITR control`（完整 6 路融合）；<br>② 逻辑屏蔽 `0-cam`（`control + image_mask=0`，验证仍在读图与执行 `DINOv2`）；<br>③ 仅模型跳过 `img_enc`（`b9_lidar_only` 路径，但 DataLoader 仍读图像或空占位）；<br>④ 完全跳过图像读图、H2D 与视觉网络计算（真物理纯雷达部署基线） | 拆解 `DataLoader/I/O`、`H2D`、`img_enc (DINOv2)`、`upsampler`、`PTv3 embedding/enc/dec` 与 `4×proj_image_feat` 各段毫秒耗时占比，汇总 `Params`（总/可训）、`FLOPs/MACs`、单帧推理延迟 `Latency (ms)` 与 `Peak VRAM (MiB)` |
| **`EXP-EFF-2`** | **新增（独立拆解 `B26` 与 `B29` 各个子机制）**<br>同一 `DINOv2-L + PT-v3m1` 底座、同 2 轮/10 轮配方、`378×672` 输入 | **视觉侧 `B26` 五组严格独立对比**：<br>① 全图 6 路完整编码（基线）；<br>② 无投影点图像块**硬删除** (`b26_hard_drop`)；<br>③ **2D 浅层局部合并** (`b26_local_merge`, 类似 `ALGM CLAP`)；<br>④ **投影引导粗细编码** (`b26_coarse_fine`, 含位置编码对齐与重对齐融合)；<br>⑤ **投影引导局部区域裁剪选择** (`b26_proj_roi`)；<br>**条件跳过 `B29` 两组对比**：<br>⑥ **融合权重置零对照组** (`b29_weight_zero`, 精度屏蔽对照)；<br>⑦ **真跳过计算路径组** (`b29_true_skip`, 物理跳过无覆盖/低质路图像读取、编码或算子) | 验证 Token 真实缩减率对 `DINOv2` 与端到端延迟、`Peak VRAM`、`FLOPs`、`mIoU_vis`、小目标 IoU 与前景误报率的影响；**检验“权重=0”与“真跳过路径”的耗时/显存剪刀差** |
| ~~`EXP-EFF-3`~~ | **【已并入既有 `B1 / EXP-B-UP-S14`】**<br>不另建重复上采样测试！既有 `configs/training/b_suite/b1_s14_upsamplers_2ep.json` 与 `b1_b4_image_2ep.json` 已覆盖 `AnyUp` / `UPLiFT` / `JAFAR` / `LoftUp` (`S/14` 与 `L/14`) | 仅向既有 `b1_s14_upsamplers_2ep` 与 `b1_b4_image_2ep` **新增并入单一臂 `b1_diveup` (`B1.5`)**（保留 `AnyUp/UPLiFT/JAFAR/LoftUp/Bilinear` 现有基线不重跑浪费算力） | 在完全一致的 `B1` 训练/评测条件及 CUDA 剖面参数下，直接同台输出 `B1.5 DiveUp` 的 `mIoU_vis`、小目标 IoU、物体边界错误率及单帧显存/延迟差值 |
| **`EXP-EFF-4`** | **新增（按连续场景序列测评 `B28` 因果空间缓存）**<br>依托 `ordered_memory / view_coverage` 按时间序遍历 nuScenes `val` scenes | 严格拆开以下独立消融对比：<br>① **无缓存**逐帧完整模型推理（序列基线）；<br>② **分阶段缓存**：仅缓 `Stage 3+4` vs 错缓 `Stage 0/1`（负对照）；<br>③ 仅启用 **固定年龄驱逐** (`age <= L_max`)；<br>④ 叠加 **预测置信度驱逐** ($\max p \ge \theta$)；<br>⑤ 叠加 **动态目标保护**（动态类高优先/每帧必重算） | 连续流端到端加速比 `Speedup`、实际跳算体素/FLOPs 占比、全量 `mIoU`、严格拆分的 **静态类 `ΔStatic` vs 动态类 `ΔDynamic`**（重点观察动态车辆/行人是否因缓存过期掉点） |
| **`EXP-EFF-5`** | **新增（`2×2` 严格剥离 `B8.1 LitePT` 与 `B27 超点传播`）**<br>在既有 `configs/training/b_suite/b8_cross_backbones_50ep.json`（含 `b8_cross_ptv3_dinov2`, `b8_cross_litept_dinov2`）基础上对齐扩展独立重训对照 | **必须同时跑齐四格 `2×2` 实验**（完全统一重训轮次、学习率与单末端融合配置）：<br>① **原版 `PT-v3m1`（无超点传播）**（对应/对齐 `b8_cross_ptv3_dinov2`）；<br>② **单独 `LitePT`（无超点传播）**（对应/对齐 `b8_cross_litept_dinov2`）；<br>③ **原版 `PT-v3m1` + `B27 超点传播`**（剥离出超点传播对 `PTv3` 自身净增益）；<br>④ **`LitePT` + `B27 超点传播`**（验证超点传播在轻量化线性骨干上的叠加或交互效应） | **绝不把 `LitePT` 的轻量收益误归功于 `B27`！** 分别记录四格的 `Params`、`FLOPs`、无 TTA 单帧 Latency/VRAM、整体 `mIoU`、**固定口 `mIoU_vis` vs `mIoU_inv`**、物体边界错误率与错误传播率 |

### 5.2 核心效率与安全性指标严格口径定义（含公式、分母与适用范围）

> 精确指标汇总定义同步锚定于 [17_deep_mechanisms_propagation_and_open_problems.md](./17_deep_mechanisms_propagation_and_open_problems.md) 第 5.3 节；本节给出效率类核心指标之强制计算范围：

- **整体 `mIoU` / 固定可见域 `mIoU_vis` / 固定不可见域 `mIoU_inv` / 逐类 `IoU`**：
  - 严格复用 [metrics.py](../../../pointcloud_lab/metrics.py) 与 [het_coverage.py](../../../pointcloud_lab/het_coverage.py) `fixed_strata`：对全数据集累计 Confusion Matrix $\mathbf{C}\in\mathbb{Z}^{K\times K}$（忽略 `target == -1` 原始无效标签），$\mathrm{IoU}_c = \frac{C_{cc}}{\sum_j C_{cj} + \sum_i C_{ic} - C_{cc}}$，$\mathrm{mIoU} = \frac{1}{K}\sum_{c=1}^{K}\mathrm{IoU}_c$（nuScenes $K=16$ 固定口；跨 `SemanticSTF` 为原生 $19$ 类或映射共同 $9$ 类并标明）。
  - **重要统计口径规定**：跨条件或跨模型对比可见/盲区表现时，**必须额外锁定固定参考集合掩码**（如 `reference_full_visible` 全部 6 相机覆盖参考点 与 `reference_full_invisible` 对应参考盲区点，或 `reference_front_*`），不可只汇报随条件变化分母的 `condition_visible`，防止不同稀疏方法因掩码筛选改变了样本集合而造成假性精度对比。
- **训练吞吐 (`Training Throughput`)**：沿用 [throughput.py](../../../pointcloud_lab/throughput.py) 排除前 20 步冷启动预热后的稳定滑动窗口：`samples/sec` $= B / \bar{t}_{\text{step}}$、`sampled_points/sec` $= \bar{N}_{\text{pts}} / \bar{t}_{\text{step}}$，分列含 I/O 全步壁钟耗时与 `ForwardPhaseProfile` 纯 CUDA 前反传耗时。
- **单帧推理时延 (`Inference Latency`)**：必须在 `batch_size=1`、**关闭 TTA**、执行 $\ge 20$ 帧 CUDA 预热后，使用成对 `torch.cuda.Event(enable_timing=True)` + `torch.cuda.synchronize()` 统计有效步数中位数与均值（单位 ms），显式拆分：① `End-to-End`（含 DataLoader/H2D）；② `Model-Only Forward`（零 I/O）；③ 分组件占比（`img_enc` / `upsampler` / `point_enc_dec` / `fusion`）。
- **显存峰值 (`Peak VRAM`)**：每组训练及推理独立调用 `torch.cuda.reset_peak_memory_stats()` 后，读取 `torch.cuda.max_memory_allocated()`（以精确字节转为 `MiB`，严格区分静态 `allocated` 与驱动缓存 `reserved`）。
- **参数量 (`Params`) 与理论计算量 (`FLOPs / MACs`)**：分列总参数量与可训练参数量（单位 `M`，含 `img_enc` 与 `point` 各分部）；FLOPs 按标准输入规模（nuScenes `378×672 × 6 相机` + 典型帧点云体素/点数并实报均值样本点数）计乘加运算次（1 MAC = 2 FLOPs，表内固定标注单位是 MACs 还是 FLOPs），动态稀疏算子则同时报告实测帧均值活跃点数/体素数上的算力。

---

## 六、 工程交接清单（`B26` / `B28` / `B29` / `B1.5` 与 `EXP-EFF` 落地指引）

> 下表为向工程分支交接 `B26 / B28 / B29`、`B1.5 DiveUp` 及 `EXP-EFF` 的具体施工边界，严格对齐现有 `pointcloud_lab/` 结构与单测体系。

| 目标方案 / 实验 | 建议修改/接入目标位置 | 可复用的现有代码 | 需新增模块 / 函数 | 直接对照基线 | 最小单元测试建议 (`tests/`) | 正式评测条件 | 与 Phase 4 / Phase 5 既有任务去重 | 当前核心阻塞条件 |
|---|---|---|---|---|---|---|---|---|
| **`EXP-EFF-1`**<br>(全链路推理拆解 & 真 `0-cam`) | [evaluate.py](../../../pointcloud_lab/evaluate.py)<br>[training_setup.py](../../../pointcloud_lab/training_setup.py)<br>[phase4_multimodal.py](../../../pointcloud_lab/phase4_multimodal.py) | `ForwardPhaseProfile`、`throughput.py`、`resource_monitor.py`（保持零 Torch）、`evaluate.py --metrics-only / --camera-count` | 在 `evaluate.py` 新增 `--profile-single-frame` 统计 `batch=1` 无 TTA `CUDA Event` 分段耗时 + `torch.cuda.max_memory_allocated()`；补 `0-cam` 真实免读图 Dataset 开关与 Params/FLOPs 核计工具 | ① `control` 6 路；② `control` (`0-cam` 假跳过)；③ `b9_lidar_only` 跳过 `img_enc`；④ 免读图真纯 3D | `tests/test_eff_profiling.py`：mock 模型下验证分段事件累加键名与 `0-cam` 免读图数据集确实不读取图像张量 | nuScenes `val` 子集测速 + 全量 `6019` 帧精度核验（明确披露单卡 GPU 型号） | 不再重做 DataLoader tuning 与已有 `train.py` 训练期 `profile_steps` | 需在服务器实际单卡 CUDA 上运行（无 Torch/CUDA 环境无法出实测 ms） |
| **`B1.5` (`DiveUp`)**<br>合并入 `B1 / UP-S14` | [official_upsamplers.py](../../../pointcloud_lab/official_upsamplers.py)<br>[phase4_methods.py](../../../pointcloud_lab/phase4_methods.py)<br>[b1_s14_upsamplers_2ep.json](../../../configs/training/b_suite/b1_s14_upsamplers_2ep.json) | `DinoV2Small` / `DINOv2-L`、`load_upsampler`、`upsample_grid`、`b1_anyup_official` / `b1_uplift_s14_official` hooks | 参考 `official_upsamplers.py` 新增 `diveup` 外部权重适配器（`COM` 局部质心核 + 峰度 $K(p)$ 去伪影过滤），注册 `b1_diveup_s14_official` / `b1_diveup` 并入既有 `b1_s14` / `b1_b4` 队列 | `b1_dinov2s_grid_2x`、`b1_uplift_s14_official`、`b1_jafar_s14_official`、`b1_anyup_official` | `tests/test_phase4_external.py` 扩展：CPU 模拟下 `DiveUp` 输出 shape、梯度反传至投影头及峰度过滤抑制高范数单点测试 | 同 `b1_s14_upsamplers_2ep` / `b1_b4_image_2ep` 协议（同 batch/ep/seed + `peak_allocated_bytes`） | **彻底取消独立 `EXP-EFF-3`**：100% 合并入 Phase 4 既有 `EXP-B-UP-S14` 与 `EXP-B-IMG` | 需固定克隆与下载 `Xiaoqiong-Liu/DiveUp` 官方源码及与 `S/14`/`L/14` 匹配权重 |
| **`B26` & `EXP-EFF-2`**<br>(投影粗细视觉编码) | [image_branch.py](../../../pointcloud_lab/image_branch.py)<br>[phase4_hooks.py](../../../pointcloud_lab/phase4_hooks.py) | `_wrap_get_image_feat`、`visual_patch_diagnostics` (`diagnostics_suite.py`) | 新增 `ProjectionGuidedViTWrapper`：含 ① Patch 掩码映射；② 4 种独立模式 (`hard_drop`, `local_merge`, `coarse_fine`, `proj_roi`)；③ DINOv2 `interpolate_pos_encoding` 适配与网格复原 | `control` 全图编码 + 互相独立的 4 组 `B26` 单变量对照 | `tests/test_b26_visual_sparsity.py`：检验 `pos_embed` 尺寸插值前后等价性、Token 重建回 `(V,C,h,w)` 维度精确对应原投影像素、硬删除前后索引对齐 | nuScenes `2ep` 快速筛查 $\to$ `10ep`；分报 Token 削减率、视觉延迟、边界错误率与 `mIoU_vis` | 补充 `EXP-B-IMG`（此前 `B1–B4` 无 Token 空间稀疏裁剪或粗细重编码条目） | 非均匀粗细/变长序列需要适配 `xFormers`/FlashAttention 变长接口或验证 batch 打包不反慢 |
| **`B28` & `EXP-EFF-4`**<br>(因果空间特征缓存) | [temporal_memory.py](../../../pointcloud_lab/temporal_memory.py)<br>[phase4_multimodal.py](../../../pointcloud_lab/phase4_multimodal.py) | `ego_motion_align`、`evaluate.py` `--ordered-memory-config`、既有按 scene 排序评估循环 | 新增 `CausalSpaceCacheManager`（全局量化坐标哈希表、`Mask/Reuse/Commit` 三门、年龄 TTL + 上帧置信 $\theta$ + 动态类剔除钩子），精确挂接在 `PTv3` Stage 3/4 | ① 无缓存序贯推理；② 仅 Stage 3+4；③ Stage 0/1 负对照；④ 无/有置信+动态保护对比 | `tests/test_b28_space_cache.py`：mock 连续两帧偏移场景，校验静态体素命中零误差复填、超 TTL 帧强制过期、动态前景掩码不被复用、scene 边界自动清空缓存防泄漏 | nuScenes 按 `scene_token` 严格因果序贯推理（禁止未来帧与跨 scene 污染），输出 `ΔStatic / ΔDynamic` 与 Speedup | 与 `EXP-B-TIME-ONLINE` / `B21` 共用连续帧评测流，但专注“免重算加速”而非“历史特征记忆增精” | ① **必须先确认可获取带连续时间戳与稳定 `ego_pose` 排序接口**；② 不可在无序单帧 `SemanticSTF` 运行；③ `PTv3` 序列化跳过体素重索引工程难度较高 |
| **`B29` & `EXP-EFF-2`**<br>(动态计算门控) | [phase4_multimodal.py](../../../pointcloud_lab/phase4_multimodal.py)<br>[phase4_hooks.py](../../../pointcloud_lab/phase4_hooks.py)<br>[validity.py](../../../pointcloud_lab/validity.py) | `install_isolated_injection`、`point_validity`、`MSCRSynergyLoss`、`UPFuseDriftHead`、`b9_lidar_only` | ① 相机粗网关 `batch_active_view_forward`（按活跃相机下标压紧视图 batch 进 `img_enc`，跳过空视角）；② 困难度细融合路由器 `sparse_utility_route`（仅 Top-$p\%$ 高熵点执行 `assign_image_feat` 交叉融合）；③ DataLoader 条件跳过读图标记 | `control` 全量 vs **`b29_weight_zero` 仅乘零对比** vs **`b29_true_skip` 真跳过路径** | `tests/test_b29_dynamic_gating.py`：mock 统计当所有点 `gate=0` 或某路相机被关停时，`img_enc` 实际接收的视图数量减少且输出完全不受关闭视图像素值影响 | nuScenes clean + `SensorFailureBench` + SemanticSTF 低覆盖率单相机情景，同卡 `batch=1` 实测 ms 差 | 直接弥补既有 `B15/B18/B25` 只能乘零遮掩、不能真实省算力的工程缺口 | 动态活跃视图数量在不同 batch 间不一致，需避免频繁显存碎片或 CUDA graph/kernel 重复编译 |
| **`B27` (`EZ-SP`) & `EXP-EFF-5`** | 见 [17](./17_deep_mechanisms_propagation_and_open_problems.md) 第 5.4 节详表（含 `LitePT` `2×2` 解耦设计） | 现有 `b8_cross_ptv3_dinov2` / `b8_cross_litept_dinov2` (`b8_cross_backbones_50ep.json`)、`point_backbones.py` (`load_litept`)、`BlindZonePropagator` | `Lazy/GPU Superpoint EdgeNet + WCC Graph Propagator` | `PTv3` vs `LitePT` × 有/无 `B27` **四格全矩阵** | `tests/test_b27_superpoint_prop.py`（边界边权置零不溢出测试） | `50ep` 同预算独立重训，严格与兼容权重组隔离 | 直接复用 `b8_cross_backbones_50ep` 中两个无传播基线 | **外部 `LitePT` 依赖 FlashAttention + `spconv` + `torch-scatter`；`EZ-SP` WCC 需自定义或引入 GPU 并行连通分量算子** |
