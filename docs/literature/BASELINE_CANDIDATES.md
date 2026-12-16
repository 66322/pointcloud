# 基线候选与开源仓库审计清单（BASELINE_CANDIDATES）

> **审计日期**：2026-12-15（全部 GitHub 元数据、仓库根目录结构、README 权重/nuScenes 支持信号与 License 均通过只读 GitHub API 实测核验，**严格遵守执行边界：未克隆/未执行任何未经审核的外部脚本，未触发服务器训练**）。
> **复现审批纪律（遵循 `pointcloud/AGENTS.md §3`）**：本清单仅作为科研讨论与选型准备，**任何新增完整论文复现均须先经用户讨论并明确同意后才可进入执行队列**；当前仅区分三类定位：**① 已有复现（已获本机回执）**、**② 建议新增复现（高价值直接对照/潜在底座）**、**③ 仅借鉴机制/暂不整包复现**。

---

## 一、开源仓库全景审计总表（17 个核心仓库实测核验）

| 论文 / ID | GitHub 仓库 | Stars | License | 最近推送 | 目录完整度（API 实查） | nuScenes 支持 | 官方权重 | 定位分类 |
|---|---|---:|---|---|---|---|---|---|
| **PTv3** (`H04`) | `Pointcept/PointTransformerV3` / `Pointcept/Pointcept` | `2037` / `3337` | `NOASSERTION` / **MIT** | `2026-10-31` / `2026-11-03` | 完整 Pointcept 框架 | **是**（原生） | **有** | **① 已有复现** |
| **DITR** (`26-F01`) | `RWTHVision/ditr` | `117` | **AGPL-3.0** *(学术无碍，商用受限)* | `2026-05-18` | 完整（Pointcept 派生 `f66d1da`） | **是**（原生） | **有**（HF `rwthvision/ditr`） | **① 已有复现** |
| **LitePT** (`26-P01`, CVPR 26 Highlight) | `prs-eth/LitePT` | **`471`** | **MIT** | `2026-09-07` | 完整（`configs/datasets/engines/libs/litept/metrics`） | **是**（原生 50ep） | **有**（HF `prs-eth/LitePT`） | **② 建议新增复现（P0 最高优）** |
| **NAF** (`B03-0001`, CVPR 26) | `valeoai/NAF` | `123` | **Apache-2.0** | `2026-04-10` | 完整（`hubconf.py/config/evaluation/denoising.py`） | 2D 通用即插即用 | **有**（torch.hub / 权重） | **② 建议接入标尺（图像 P0）** |
| **AnchorUp** (`B03-0008`, Preprint 26) | `KotaroHorikawa/AnchorUp` | `1` *(新发布)* | **Apache-2.0** | `2026-10-26` | 完整（`hubconf.py/config/evaluation/examples`） | 2D 通用即插即用 | **有**（README 含权重） | **② 建议接入标尺（图像 P0）** |
| **UPLiFT** (`B03-0002`, CVPR 26) | `mwalmer-umd/UPLiFT` | `92` | **MIT** | `2026-07-27` | 完整（`hubconf.py/FAST_MODE.md/sample_inference.py`） | 2D 需核 ViT-L 权重 | **有**（含 S/14 等） | **② 图像第二梯队 / 机制借鉴** |
| **AnyUp** (`B03-0007`, ICLR 26 Oral) | `wimmerth/anyup` | **`598`** | **CC-BY-4.0** | `2026-04-17` | 完整（高维护） | 2D 通用即插即用 | **有** | **② 图像对照备选** |
| **PointCNN++** (`26-P09`, CVPR 26) | `robbyant-research/pointelligence` | `81` | **Apache-2.0** | `2026-08-13` | 完整（`benchmarks/docs/examples/Dockerfile`） | **是**（ResUNet2） | **有** | **② 算子验证 / 潜在浅层升级（P1）** |
| **VaViT** (`B03-0009`, WACV 27) | `valeoai/VaViT` | `16` | **Apache-2.0** | `2026-06-01` | 完整（`configs/datasets/train.py/save_nuscenes_predictions.py`） | **是**（原生无 TTA） | **有** | **② 室外纯点无 SpConv 强对照（P1）** |
| **Utonia** (`26-P02`, ICML 26) | `Pointcept/Utonia` | **`804`** | **Apache-2.0** | `2026-10-30` | 编码器包（微调接入 `Pointcept`） | 经 Pointcept 支持 | **有**（官方预训练） | **② 后期跨库/低标注对照（P2）** |
| **Point-MoE** (`26-P03`, ICLR 26) | `UVA-Computer-Vision-Lab/point_moe` | `15` | **MIT** | `2026-10-02` | 完整 Pointcept 分支（`configs/libs/pointcept/tools`） | **是**（多库开放词表） | **有** | **③ 后期多库泛化参照 / 机制借鉴** |
| **IAL** (`B03-0004`, ICML 25) | `IMPL-Lab/IAL` | `32` | **无 License** *(法务风险)* | `2026-08-26` | 完整（MMDet3D + `Grounding_SAM_Main.py`） | **是**（PanSeg） | **有** | **③ 仅抽取 `PieAug`/`GTF` 机制，不整包复现** |
| **PatchFusion** (`26-F02`, JPRS 26) | `sssssyf/PatchFusion` | `2` | **无 License** | `2026-05-20` | **残缺！仅 `README.md` + `demo`（无训练代码）** | README 提及 | **无** | **③ 代码残缺暂不可复现，先取 PDF 查重** |
| **MFINet** (`26-P04`, AAAI 26) | `anonymous-ai26/MFINet` | `5` | **无 License** | `2026-10-08` | 匿名审稿遗留态 | 待核 | 待核 | **③ 不复现（信息与许可均不足）** |
| **Superpoint Transformer** | `drprojects/superpoint_transformer` | `1081` | **MIT** | `2026-11-25` | 完整 | 区域/超点参考 | **有** | **③ 区域传播机制参考** |
| **GeoID** (`B02-0008`, CVPR 26) | `hskim617/GeoID` | `3` | **MIT** | `2026-06-06` | 独立 TTT 仓库 | 抗退化 TTT 参考 | 待核 | **③ 后期测试时适应参照** |
| **IPFP / UP-Fuse / PanDA / INSID3 / PointINS / RobustSeg / DeepAlign / IncomSeg** | 无公开仓库或仅项目主页（`upfuse.cs.uni-freiburg.de`, `visinf.github.io/INSID3`） | — | — | — | `C0`（未发布可用完整代码仓库） | — | — | **③ 纯机制借鉴 / 自主轻量化实现** |

---

## 二、分层复现与接入决策建议（逐类详析）

### 2.1 类别一：已有复现基线（直接复用，禁止重复跑）

1. **`26-F01` DITR（PTv3 + 冻结 DINOv2-L）**：
   - **当前实测**：本地固定上游 `f66d1da` 严格复评 6019 帧 nuScenes Val 达 **`82.48%`**（`mAcc 90.03%`, `OA 94.63%`，与原文 ViT-L `83.1%` 差 `-0.62 pp` 留档）；`EXP-L1` 10ep Control 6/3/1/0-cam = `82.58 / 61.53 / 49.63 / 37.27%`，`uniform` = `82.03 / 77.31 / 74.62 / 73.29%`；`Phase 4 L2` 已完成 Center/Offset/Geom/ImgDepth/Oneway/Asym/Distill 七臂 2ep 初筛。
   - **定位**：继续作为**旧代多模态注入起点对照基线**，但**不再视为论文最终默认网络底座**。
2. **`H04` Point Transformer V3（纯点 46.1M）**：
   - **当前实测**：作者官方权重本机 10-TTA 复评 **`80.31%`**（完美对齐论文 `80.30/80.40%`）；本机单卡 H800 Batch 12 50 轮独立从零训练已完成（18h28m），普通单次验证 **`78.17%`**（对齐 LitePT Table 22 公布的 PTv3 no-TTA `78.3%`），自训最优权重 10-TTA 等待收尾回执。
   - **定位**：作为**纯点云经典对照基线**与 `LitePT-S` 升级前后的直接标尺。

### 2.2 类别二：建议优先讨论并新增复现/接入的高价值候选

#### 优先级 P0（最高性价比、最直接决定论文新底座上限）

1. **`26-P01` LitePT-S / LitePT-S*（CVPR 2026 Highlight，`prs-eth/LitePT`, MIT, 471★）** — **第一推荐新增纯点基线与潜在新融合底座！**
   - **复现理由**：① 仅 **12.7M 参数**（PTv3 27.5%），nuScenes 纯点 `82.2%`（TTA）/ `80.4%`（no-TTA）几乎追平双模态 DITR（`82.48%`）；② **训练显存降 60%、推理快 2.4×**，释放的显存空间正好用来承载 DINOv3-L + 上采样器/融合模块；③ 与 Pointcept / 本项目 `pointcloud_lab/point_backbones.py` 生态天然兼容，仓库内已有 `autonomy_lite_only` 与 `C-Fast` 适配入口，仅待 H800 上验证固定源码与 `PointROPE`/CUDA 依赖；④ 50ep nuScenes 训练配方（BS=12, CE+Lovász, OneCycleLR）与本项目刚跑通的 PTv3 官方复现完全一致，预计单张 H800 训练耗时仅 **~8–11 小时**（显著快于 PTv3 的 18.5 小时）。
   - **复现协议要点**：须严格遵守 `AGENTS.md §3` 三账分列——① 作者权重官方复评（同时记 `no-TTA` 与 `TTA`）；② 50ep 独立从零训练官方复评；③ 与 PTv3 在项目内部 `STAGE2-PT-01`（Batch 6, seed `20261101`）下配对，并进一步验证 `LitePT-S`（无解码块）vs `LitePT-S*`（16.0M 有解码块）接入 2D 视觉注入的差异。
2. **`B03-0008` AnchorUp（Apache-2.0）与 `B03-0001` NAF（CVPR 2026, Apache-2.0, 123★）** — **第一推荐图像分支即插即用冻结标尺**
   - **接入理由**：均提供 `hubconf.py` 与公开预训练权重、**零样本支持任意 VFM（DINOv2-L / DINOv3-L 无需重训）**、Value 零投影保流形不崩塌；`AnchorUp(bilinear)` 仅 **`0.167M`** 参数、速度比 NAF 快 `1.6×`、比 AnyUp 快 `3.0×` 且 Cityscapes 7 骨干均值第一（`60.77`）。
   - **工程前置核验**：须先在 H800 环境检查 `NATTEN` CUDA 扩展与 PyTorch 2.5.1+cu124 的兼容性；若 `NATTEN` 编译顺畅，直接接入 `STAGE2-IMG-02` 对照 DITR 的 `.int()` 查表与纯双线性插值（训练成本极低，仅冻结前向特征上采样）。

#### 优先级 P1（中短期关键竞争对照与算子探索）

3. **`26-P09` PointCNN++（CVPR 2026, `robbyant-research/pointelligence`, Apache-2.0, 81★）** — **浅层局部几何算子升级候选**
   - **定位**：不急于整包复现其纯卷积 ResUNet2（上限 `78.2% < LitePT 82.2%`），核心价值是**先在 H800 上验证 `pointelligence` 的 `MVMR/VVOR` CUDA/Triton 内核编译与单层速度基准**；一旦编译通过，即可用于检验“用原生连续点卷积替换 `LitePT-S` 浅层 `E0–E1` 体素 SpConv”这一高原创性架构假设！
4. **`B03-0009` VaViT-B（WACV 2027, `valeoai/VaViT`, Apache-2.0, 16★）** — **室外纯点单次前向 & 鲁棒性标尺**
   - **复现理由**：仓库含完整 `train.py`、`configs`、`save_nuscenes_predictions.py` 与官方权重，**零稀疏卷积纯 GPU**，单次无 TTA 前向 `81.3%`（仅 `17 ms`）且为 **Robo3D nuScenes-C 鲁棒性 SOTA**。
   - **定位**：适合在完成 `LitePT-S` 后，优先用其**官方权重直接跑本机无 TTA 评测（低成本）**，作为硕士论文“单次前向部署效率与恶劣天气/退化鲁棒性”章节的强外部标尺（因不适用室内 3D 场景，不建议作为跨场景通用主干底座）。
5. **`B03-0002` UPLiFT（CVPR 2026, `mwalmer-umd/UPLiFT`, MIT, 92★）与 `B03-0007` AnyUp（ICLR 2026 Oral, `wimmerth/anyup`, CC-BY-4.0, 598★）**
   - **定位**：若 `NATTEN` 环境受阻，`UPLiFT_FAST` 的纯 Triton 融合核（不依赖 NATTEN！）是极佳备选；`AnyUp` 因社区最成熟（598★）适合作为 `AnchorUp/NAF` 的跨上采样器对照。

#### 优先级 P2（论文后期跨数据集/低标注扩展章节）

6. **`26-P02` Utonia（ICML 2026, `Pointcept/Utonia`, Apache-2.0, 804★）**：
   - **策略**：绝对不从头复现预训练（64×H20 不可行），但在论文后期做 **SemanticKITTI / SemanticSTF / ScanNet 跨域泛化或 nuScenes 1%–10% 低标注实验** 时，直接下载官方 Apache-2.0 权重做微调/线性探测对照，成本低且说服力极强（157.7M 显存占用大，不作日常高频消融底座）。

### 2.3 类别三：仅借鉴机制、不建议整包复现的论文及原因

| 论文 | 不整包复现的硬证据 | 应精准抽取的核心机制 |
|---|---|---|
| **IAL** (`B03-0004`, ICML 25) | ① **无开源 License**；② 重型 `PQG`（Grounding DINO + SAM）增 `778M` 参数把推理拖垮至 `0.9 FPS` 却仅涨 `+0.4 mIoU`；③ 底座为 MMDet3D 圆柱体素体系，与本项目 Pointcept/PTv3/LitePT 不一致 | 单独在 Pointcept 数据管线中实现简化版 **`PieAug`（零推理开销跨模态深度有序粘贴）** 与 **`GTF+SPE` 盲区全局融合思想** |
| **UP-Fuse** (`B02-0034`, RSS 26) | 基于 IAL 全景体系，且公开代码可用性尚待跟进 | 精准抽取 **Eq. (1)–(12) 相机特征不稳定性自监督不确定性头 + 零偏置恒等直通残差门控**，直接移植到 `LitePT-S* / DITR` 解码器并补齐外参偏航与 LiDAR 退化双短板 |
| **PanDA** (`B03-0005`, CVPR 26) | `C0` 未开源，且主框架绑定 UDA 目标域数据与重型 IAL | 精准抽取源域 **`AMD`（单向边界+实例局部特征丢弃，保留 3D 坐标）**（约 50 行数据增强代码）与本项目整相机丢弃结合 |
| **IPFP** (`26-F03`, CVPR 26) | `C0` 未开源，且满相机上限（`81.4`）低于多模态融合 | 借鉴 **`0.03M` 轻卷积 + 5% 深度约束未对齐聚类反投影 + 随机丢弃**，作为低 FOV（SemanticKITTI/SemanticSTF）与 0-cam 纯点下界抬升机制 |
| **INSID3** (`B03-0003`) / **DeepAlign** (`B03-0006`) / **RobustSeg** (`B02-0005`) / **GeoFree-CoSeg** (`Q02`) | 原任务为 2D 1-shot / 2D MLLM / 2D RGB-X / 物体级二分类，非 3D 室外语义分割直接基线 | 分别抽取：**5 行离线噪声 SVD 去偏置**（配 DINOv3-L）、**局部窗口成对关系矩阵蒸馏**（替代直接蒸馏 `P-Distill`）、**最粗层 `dec3` 原型补全对照**、**粗层 Top-$K$ 无几何语义先验交叉注意力** |
| **PatchFusion** (`26-F02`) / **IncomSeg** (`26-F04`) / **MFINet** (`26-P04`) | `PatchFusion` 仓库实查仅 `README+demo` 无训练代码；`IncomSeg` 无公开仓库；`MFINet` 为匿名低星无 License 且仅纯点多视图 | `PatchFusion` 与 `IncomSeg` 列为 **P1 级全文获取与查重对象（`BK0017/BK0018`）**，拿到校园网 PDF 后再评估是否需自实现对照 |
| **PointINS** (`26-P05`) / **FLARES** (`26-P08`) / **Point-MoE** (`26-P03`) | `PointINS` 未开源且纯语义全微调微跌；`FLARES` 精度天花板仅 `76.8` 且 `motorcyclist` 腰斩；`Point-MoE` 主打开放词表多库联合 | 分别抽取：轻量几何质心辅助正则、`NNRI` 随距离指数深度容差公式、**$W_o$ 位置 + 禁用负载均衡 $\alpha=0$ + BN** 的 3D 路由经验定律 |
