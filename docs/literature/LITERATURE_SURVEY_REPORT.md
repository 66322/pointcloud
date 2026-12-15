# 图像与点云协同语义分割：2025–2026 综合文献调研报告

> **工作区**：`G:\postgraduate\大论文\github_pointcloud`（文献体系根目录：`docs/literature/`；项目代码与实验根目录：`pointcloud/`）
> **论文背景**：硕士学位论文暂定题目《融合视觉与激光点云信息的协同语义分割方法研究》（三维点云逐点语义分割为主任务，RGB 为辅助模态，主基准 `nuScenes-lidarseg` 16 类，后续拓展室外/恶劣天气/室内跨数据集验证）
> **报告日期**：2026-12-15（整合 DeepSeek `B01`/`B02`、Antigravity 历史 `pointcloud/docs/research/` 与本轮 `2026-12-15-B03` 补充检索及 22 张全文精读/核验卡）
> **证据边界声明**：本文严格区分 `[原文事实]`、`[本项目实测]`、`[跨论文分析]` 与 `[待验证假设]`；结构校验通过（`validate.py PASS`）不代表事实核验或全领域覆盖完成；受付费墙/反爬限制的论文一律诚实标定 `L1 / FT_UNAVAILABLE`，绝不以摘要充当全文。

---

## 一、历史调研成果整合与交叉核验清单

### 1.1 多源历史资产盘点（明确已存证与缺失范围）

本轮严格遵循不覆盖原始成果的原则，对工作区内所有可见历史调研成果进行了逐项盘点与交叉去重：

| 来源主体 | 存储位置 | 实际存证规模 | 证据深度与核验结论 |
|---|---|---|---|
| **DeepSeek v2.2 核心规范与基准表** | `docs/literature/INDEX.md`、`CANDIDATES.md`、`COVERAGE.csv`、`RECALL_TEST_SET.csv` | 正式索引 25 条（`26-F01..06`, `26-P01..12`, `26-X01..07`）；候选/历史线索 15 条（`Q01..Q07`, `H01..H08`）；召回测试集 21 条 | 继承自 v2.0 初筛，原表多为 `M1/L0`；经 B03 交叉核查后已在 [B03 patches.md](batches/2026-12-15-B03/patches.md) 提出 13 条正式表升级与 2 条候选表升级（不自动改写规范表，待用户审核） |
| **DeepSeek B01 / B02 试跑批次** | `docs/literature/batches/2026-12-15-B01/`、`2026-12-15-B02/` | B02 落盘目录题名 5,417 条（CVPR 2026 4,042 + ISPRS JPRS 2026 540 + INFFUS 2026 834 + 1 差异项）；暂存正式 49 条 + 候选 8 条；2 张 Pass2 全文精读卡（`RobustSeg`、`UP-Fuse`） | B02 纠正了 B01 的 5 处越级断言与 1,552 条误排；**B03 独立重读 B02 两篇原文后发现 B02 两张精读卡存在实质性抄错与遗漏**（详见 §1.2），已在 B03 独立存证纠偏卡而不覆盖 B02 原件 |
| **Antigravity 历史项目调研** | `pointcloud/docs/research/`（3 个专题子目录 + 4 份根文档，共 **56 个文档**） | `literature_202611/`（21 篇，F/A/Q/M 主线）；`sensor_heterogeneity_202611/`（12 篇，异构视野与跨数据集）；`autonomous_baseline_202612/`（19 篇，含 `P01–P248` 索引、自主基线 A/B/C/C-Fast 与 11 维防误删台账） | 覆盖约 300 个唯一 arXiv ID 与 115 个唯一 DOI，与本项目 `B1–B37`、`C01–C26`、`Phase 4/5` 实验设计高度耦合；但其中部分 2026 论文当时仅基于摘要或早期预印本，B03 对核心代表作进行了全文实读与版本号对齐 |
| **本轮补充检索与深度精读（B03）** | `docs/literature/batches/2026-12-15-B03/` | 新增目录全量枚举 **6,403 条**（CVPR 2025 2,871 + ICCV 2025 2,701 + WACV 2026 831）；12 种 P0 期刊 Crossref 2025–2026 首页回补 300 条；**22 张阅读/核验卡**（15 张 L3/L4 深度精读含 2 张 B02 重核卡 + 5 张 L2 常规全文卡 + 2 份 L1 付费墙核验卡）；17 个 GitHub 仓库只读审计 | `validate.py batches/2026-12-15-B03` 结构校验 `PASS`，`test_validate.py` 15/15 通过；`RECALL_TEST_SET.csv` 实现 **21/21 全召回** |
| **无法访问 / 缺失范围（透明登记）** | 见 `docs/literature/BACKLOG.csv`（BK0001–BK0019） | ① OpenAlex API 在 B03 全线 `HTTP 429`（已自动切换至 Crossref + CVF 官方目录 + arXiv API，12 条失败均记入 `query_log.csv`）；② Elsevier/IEEE 付费墙且无 OA 预印本的 6 篇论文（`PatchFusion`、`IncomSeg`、`TransSeg`、`MSCD`、`Evidential Cross-Modal Latent Generation`、`BCAFNet`）及 AAAI 2026 受 Anubis PoW 门控阻断的 `MFINet`；③ 历史对话之外未落盘到工作区的外部记录（若有）无法核查，未凭记忆补造 | 严守 `ACCESS_POLICY.md`，不绕过付费墙或 PoW 门控；所有缺失全文均标 `L1 / FT_UNAVAILABLE` 并入 `BACKLOG.csv` 待高校图书馆合法获取 |

### 1.2 B02 精读卡交叉核验的重大事实纠偏

本轮重读 `batches/2026-12-15-B02/_work/fulltext/` 中的原始全文文本，发现两处必须纠正的事实错误（均保留 B02 原件，在 B03 独立存证）：

1. **`TMP-2026-12-15-B02-0005`（RobustSeg, CVPR 2026）** — 详见 [B03 重核卡](batches/2026-12-15-B03/cards/TMP-2026-12-15-B02-0005_B03_REVERIFY.md)：
   - **表格张冠李戴**：B02 原卡将 **MCubeS Table 1(d)** 的数值（`31.92 / 39.78 / 15.88 / 29.19`）误抄至 **MUSES Table 1(c)**；原文真实 MUSES Table 1(c) 为 **`37.47 / 38.65 / 21.62 / 32.58`**（对比 `Any2Seg [52]` `26.20`，提升 **`+6.38%`**）。
   - **基线对象混淆**：原文 Table 1(a) DeLiVER（MiT-B0）的对比基线是 `AnySeg [54]`（`+2.40%`），而 Table 1(c)–(d) MUSES/MCubeS（MiT-B2）的对比基线是 `Any2Seg [52]`，二者并非同一基线。
   - **关键参数补齐**：补全了多尺度原型维度 $d \in \{32, 64, 160, 256\}$（line 468）及总损失超参 $\lambda=50, \alpha=100, \beta=12$（§5.4）。
2. **`TMP-2026-12-15-B02-0034`（UP-Fuse, RSS 2026）** — 详见 [B03 重核卡](batches/2026-12-15-B03/cards/TMP-2026-12-15-B02-0034_B03_REVERIFY.md)：
   - **公式与代码误报**：B02 原卡误称公式丢失且无代码链接；实际全文完整包含 **Eq. (1)–(14)** 清晰 LaTeX 以及官方项目/发布页 `http://upfuse.cs.uni-freiburg.de`。
   - **关键证据与局限补齐**：补全 Table I 全缺相机 `L*` 掉点对比（Panoptic-FusionNet `-5.0`、LCPS `-4.2`、IAL `-4.6`、**UP-Fuse 仅 `-1.2` 至 `73.7 PQ` vs 纯 LiDAR `74.9`**）、Table VI OOD Day→Night（**UP-Fuse `+0.1` vs IAL `-2.1`**）、Table VIII 不确定性与退化强度 Pearson 相关系数（dropout `0.9595`、OOD `0.7802`、fog `0.7258`），以及 **§V 作者明示两大局限（固定外参假设、未建模 LiDAR 自身退化）**。

---

## 二、检索渠道覆盖、召回验证与当前阅读分层现状

### 2.1 2025–2026 渠道覆盖总览（整合 B01 + B02 + B03）

详细机器可核数据见 [COVERAGE_METRICS.csv](COVERAGE_METRICS.csv) 与 [BACKLOG.csv](BACKLOG.csv)：

| 渠道类别 | 已覆盖具体渠道与年份 | 落盘枚举 / 命中规模 | 覆盖层级 | 未完成项与断点 |
|---|---|---|---|---|
| **顶会官方目录全量枚举（CVF OA）** | **CVPR 2026**（B02: 4,042）、**CVPR 2025**（B03: 2,871）、**ICCV 2025**（B03: 2,701）、**WACV 2026**（B03: 831） | 累计全量枚举 **10,445 条** 正式会议录题名 | `TOC_CHECKED`（全量 T 路入池 + M/NONE 分层抽样） | T 路未读摘要及 M/NONE 积压分批记于 `BK0001–BK0004`, `BK0013–BK0015` |
| **顶刊全量目录枚举（OpenAlex）** | **ISPRS JPRS 2026**（B02: 540）、**Information Fusion 2026**（B02: 834） | 累计全量枚举 **1,374 条** 题名 | `TOC_CHECKED` | Elsevier 摘要未开放（L0 项入 `BK0002/0003`） |
| **12 种 P0 期刊回补（Crossref 2025–2026）** | **TPAMI、IJCV、TIP、TGRS、T-ITS、T-RO、RA-L、PR、ESWA、TCSVT、TMM、TII** | 每刊首页前 25 条，合计 **300 条**（总池 4,818 条） | `PARTIAL`（成功补齐 `26-F05 TransSeg` 与 `26-P07 MSCD` DOI） | 剩余分页与 OpenAlex 429 恢复补扫入 `BK0016` |
| **其他顶会与预印本跨渠道** | **3DV 2026、ICML 2025/2026、ICLR 2026、RSS 2026、AAAI 2026、NeurIPS 2025、arXiv 2025–2026** | arXiv 专题 4 路查询 + 已知论文精准核验 + GitHub 17 仓库只读审计 | 核心代表作均已定向 M2/L3 核验 | NeurIPS/ICML/ICLR/ICRA/IROS 全量目录待后续批次按需补齐 |

- **召回测试集验证（[RECALL_TEST_SET.csv](RECALL_TEST_SET.csv)）**：21 篇代表性真实论文全部实现 **`21/21` 命中**（B02 曾缺的 `RC20 MSCD` [PR 2026] 与 `RC21 FLARES` [WACV 2026] 在 B03 中双双由对应渠道成功召回）。
- **门控分层抽样复核**：B03 在 ICCV 2025 + WACV 2026 未命中 T 路的 `M-only`（抽 10 条）发现 1 篇机制高相关论文（`Dynamic-DINO`, ICCV 2025）；`NONE` 层（抽 10 条）0/10 相关（按三分法 95% 置信漏检率上界约 30%，未读目录诚实留存 `BACKLOG`，不宣称已排除）。

### 2.2 已有文献证据分级清单（三分支均衡配置）

本轮共完成 **22 份独立精读/核验卡**，严格避免资源全部堆砌在“缺失模态”单一方向，实现了 **图像分支（6 篇）、点云分支（7 篇）、融合与鲁棒性分支（9 篇 + 6 篇受限全文透明建档）** 的均衡布局：

| 证据层级 | 论文 ID 与简称（按研究分支） | 状态说明 |
|---|---|---|
| **L4（全文+源码+跨论文对照）** | 融合：`TMP-2026-12-15-B03-0004` (**IAL**, ICML 2025) | 通读 17 页含 Supp + 仓库核查 + 与 UP-Fuse/PanDA 跨论文冲突调和 |
| **L3（完整全文深度精读，含结构/公式/实验/反证）** | **图像（3）**：`B03-0001` (**NAF**, CVPR 2026)、`B03-0002` (**UPLiFT**, CVPR 2026)、`B03-0003` (**INSID3**, Preprint 2026)<br>**点云（5）**：`26-P01` (**LitePT**, CVPR 2026 Highlight)、`26-P02` (**Utonia**, ICML 2026)、`26-P03` (**Point-MoE**, ICLR 2026)、`26-P05` (**PointINS**, CVPR 2026)、`26-P09` (**PointCNN++**, CVPR 2026)<br>**融合/鲁棒（6）**：`26-F01` (**DITR**, 3DV 2026)、`26-F03` (**IPFP**, CVPR 2026)、`B03-0005` (**PanDA**, CVPR 2026)、`B03-0006` (**DeepAlign**, CVPR 2026 跨领域)、`B02-0034` (**UP-Fuse**, RSS 2026 B03重核)、`B02-0005` (**RobustSeg**, CVPR 2026 B03重核) | 全部直接读取正式 PDF 或 arXiv HTML5 全文，独立提取公式、维度、主表与消融，所有卡片均存于 `batches/2026-12-15-B03/cards/` |
| **L2（完整全文常规阅读卡）** | **图像（2）**：`B03-0007` (**AnyUp**, ICLR 2026 Oral)、`B03-0008` (**AnchorUp**, Preprint 2026)<br>**点云（2）**：`26-P08` (**FLARES**, WACV 2026)、`B03-0009` (**VaViT**, Preprint / WACV 2027)<br>**融合（1）**：`Q02` (**GeoFree-CoSeg**, CVPR 2026) | 已读全文，重点提炼核心机制、关键数值、边界反例与本项目定位 |
| **L1（摘要+元数据 M2/仓库核验，`FT_UNAVAILABLE`）** | `26-F02` (**PatchFusion**, ISPRS JPRS 2026)、`26-F04` (**IncomSeg**, ESWA 2026)、`26-F05` (**TransSeg**, IEEE TII 2026)、`26-P04` (**MFINet**, AAAI 2026)、`26-P07` (**MSCD**, PR 2026)、`B02-0035` (**Evidential Cross-Modal Latent Generation**, IEEE TCSVT 2026)、`B02-0036` (**BCAFNet**, IEEE TGRS 2026)、`B03-0010` (**Dynamic-DINO**, ICCV 2025) | 受出版商付费墙或 AAAI Anubis PoW 门控限制，无合法 OA 全文；其中 `PatchFusion` 与 `IncomSeg` 已标为 **P1 级 `BACKLOG`** 待校园网下载全文后查重与升格 |
| **L0（仅题名/元数据）** | `B03-0011` (`LoftUp`, ICCV 2025，经 AnyUp Table 5 揭示流形畸变反证)、B02 其余 Elsevier L0 记录、及 `INDEX.md` 中部分外围综述/数据集（`26-X01..07`, `26-P06/10/11/12`） | 仅登记线索，不作机制断言 |

---

## 三、2025–2026 技术发展态势与核心研究发现

综合本轮 20 篇全文阅读与跨论文交叉分析，2025–2026 年图像与激光点云协同语义分割领域发生了**四次深刻的技术范式跃迁**，直接改写了我开题时的若干默认前提：

### 发现 1（点云分支颠覆）：纯点云主干迎来“轻量化结构革命”，死守旧版 PTv3 做融合底座已明显过时
- **`[原文事实]`**：**LitePT（`26-P01`, CVPR 2026 Highlight）** 解剖发现 PTv3（46.1M）高达 **67% 参数堆积在深层条件位置编码（CPE）的 `3×3×3` 稀疏卷积中**，而浅层注意力延迟极高。通过“浅层 `E0–E2` 仅用 `3×3×3` SpConv 提取局部几何 + 深层 `E3–E4` 仅用纯注意力配零参数 3D `PointROPE` + 精简解码器”，仅 **12.7M 参数（PTv3 的 27.5%）** 的 `LitePT-S` 就在 nuScenes Val 上取得了 **`82.2%`（TTA）/ `80.4%`（no-TTA）**，以 **2.4× 推理提速、-60% 训练显存**全面超越 46.1M PTv3（`80.4% / 78.3%`）。
- **`[原文事实]`**：同期 **PointCNN++（`26-P09`, CVPR 2026）** 通过融合内核 `MVMR/VVOR` 消除邻域张量物化，使原生连续点卷积在 nuScenes 同构 ResUNet2 上以 **`78.2% vs 74.4%`（+3.8 pp）** 且更低显存/更快步速反超体素稀疏卷积（MinkowskiEngine）；**VaViT（`B03-0009`, WACV 2027）** 则证明室外场景彻底抛弃稀疏卷积、用非空 BEV 柱 + Vanilla ViT 即可在单次无 TTA 前向（17 ms）拿到 **`81.3%`** 并在 Robo3D 鲁棒性上登顶，同时揭露 PTv3/LitePT 论文最高分依赖 92–96 次暴力 TTA（4.2–5.7 s/帧）的行业评测隐患。
- **`[对本项目的冲击]`**：本项目当前本地 50 轮 PTv3 纯点无 TTA 仅 `78.17%`（作者权重 10-TTA `80.31%`），而带 6 路相机和 304M DINOv2-L 的 DITR 为 `82.48%`。`12.7M` 纯点 `LitePT-S` 已经几乎追平了 `350M` 双模态 `DITR`！这表明硕士论文必须认真评估**升级点云主干（如 LitePT-S / LitePT-S*，或以 PointCNN++ 升级浅层几何）**，而不应将网络锁死在旧版 PTv3（尤其是带有 `#149 Unpooling` 不同步缺陷的 `PT-v3m1`）上。

### 发现 2（图像分支突破）：VFM 上采样进入“零样本+流形保真+残差锚定”时代，同时暴露出 DINOv3 位置偏置陷阱
- **`[原文事实]`**：针对冻结 VFM（DINOv2/DINOv3）patch=14/16 导致的粗边界问题，2026 年三大顶会工作给出了清晰演进链：
  - **AnyUp（`B03-0007`, ICLR 2026 Oral）** 首次实现 VFM 无关上采样，并揭示了一个致命坑：**基于亲和矩阵蒸馏的 `LoftUp`（ICCV 2025）会严重扭曲原 VFM 特征流形**（用冻结原 LR 线性探针测试 ADE20K 时从 Bilinear 的 `39.73` **灾难性崩塌至 `4.27`**），证明必须保持 Value 零投影的凸组合保真。
  - **NAF（`B03-0001`, CVPR 2026）** 去掉了 Key 侧的 LR 特征卷积，仅用高分辨 RGB 双分支编码 + 2D RoPE + AvgPool Key 驱动局部邻域注意力（`0.66M`, 18 FPS vs AnyUp 5 FPS），在 DINOv3-B Cityscapes 达 `64.98`（vs AnyUp `60.35`）。
  - **AnchorUp（`B03-0008`, Preprint 2026）** 进一步发现 NAF 把大部分容量浪费在低频平滑区，只需将学习核锚定在双线性插值残差上（$\hat{F}=F_{\text{anchor}}+\alpha(F_{\text{learn}}-F_{\text{anchor}})$），参数压至 **`0.167M`**（NAF 的 1/4）、单阶段训练、提速 `1.6×` 且 Cityscapes 7 骨干均值反超 NAF（`60.77 vs 60.61`），修正能量严格集中于 `0.065–0.289 cycles/px` 轮廓频带。
  - **UPLiFT（`B03-0002`, CVPR 2026）** 则证明连 QKV 和 RoPE 都可以去掉：仅用单个 `1×1` 卷积预测星形 17 点局部凸组合权重（`Local Attender`），配合 Triton 融合核速度达 `41.6 ms` 且在 DINOv2-S Cityscapes 达 `65.38`。
- **`[原文事实]`**：**INSID3（`B03-0003`, Preprint 2026）** 揭露了 **DINOv3 存在比 DINOv2 强 15–20 倍的系统性“绝对二维坐标偏置”**（在 SPair-71k 上用单张高斯噪声图做离线 SVD 正交投影去偏置，DINOv3-B 暴涨 **`+6.6 PCK@0.20`**，而 DINOv2-B 仅 `+0.3`）。这对计划从 DINOv2-L（`83.1`）升级到 DINOv3-L（DITR Table 6 `83.9`）的 3D 融合研究是极关键的预警：多相机交叠区与跨相机外参迁移时，2D 绝对坐标偏置可能成为域伪相关。
- **`[原文事实]`**：**IPFP（`26-F03`, CVPR 2026）** 回答了“未与激光点直接对应的 90%+ 图像像素如何利用”：用仅 **`0.03M`** 的两层卷积提取图像特征，仅将 **5%** 深度约束的未对齐图像聚类中心反投影为伪 3D 点并入单分支 PTv3，配合随机丢弃实现**纯点推理零额外开销**，在 nuScenes（`80.3→81.4`）、SemanticKITTI（`68.6→71.1`）、Waymo（`71.2→72.4`）全面超越 D-DITR（`80.9 / 69.8 / 72.1`），且反直觉地发现 `0.03M` 轻卷积打赢预训练 MobileNet/EfficientNet！

### 发现 3（融合分支核心机理）：跨论文证据彻底揭示了“纯相关性融合”在 OOD 与缺失下的结构性死穴，并分化出三条抗退化路线
- **`[跨论文实证调和]`**：本轮打通了 **IAL（ICML 2025）→ UP-Fuse（RSS 2026）→ PanDA（CVPR 2026）** 与 **DITR（3DV 2026）** 的完整证据链：
  1. **数据增强被严重低估**：IAL 消融证明同步跨模态实例粘贴增强 **`PieAug` 单独贡献 `+4.4 mIoU`**（零推理开销），远超 `GTF+SPE`（`+2.0`），而重型 `PQG`（Grounding DINO+SAM）凭空加了 `778M` 参数、把速度从 `4.0 FPS` 拖垮到 `0.9 FPS`，却仅换来 `+0.4 mIoU`！
  2. **“分布内夜间 +7.3 PQ”与“OOD 夜间 -2.1 PQ”的统一解释**：IAL 在分布内夜间有效（Supp Table 10 `+7.3 PQ`），但在 UP-Fuse 独立评测的 **OOD Day→Night（白天训夜间测）** 中反输纯 LiDAR `-2.1 PQ`，在全缺相机 `L*` 下暴跌 `-4.6 PQ`（同理 DITR 0-cam 在官方 Table 9 与本项目 `EXP-L1` 中双双从 `83.1/82.58%` 崩塌至 **`37.5% / 37.27%`**）。根源在于：**缺乏显式可靠性门控的纯相关性融合/硬加法注入，在遇到未见退化或零填充时会发生灾难性负迁移与分布偏移**。
  3. **三条竞争性抗缺失/抗退化路线浮现**：
     - **路线 A（结构减法 / 显式不确定性闭门直通）**：**UP-Fuse（`B02-0034`）** 不需退化增强，靠自监督特征不稳定性估计不确定性（与退化强度 Pearson $\rho=0.73\sim 0.96$）在融合门控处自动衰减相机残差、平滑退回纯 LiDAR（`L*` 仅掉 `-1.2 PQ`，OOD 夜间唯一保持 `+0.1 PQ`）；但作者 §V 明示**未防外参偏航误差、未防 LiDAR 自身退化**。
     - **路线 B（训练期精准非对称致盲）**：**Utonia（`26-P02`）** 证明**入口级因果模态致盲**能把 `nuScenes w/o color` 线性探测从 `42.7` 拉到 `74.5`（`+31.8`）；**PanDA（`B03-0005`）** 证明**非对称边界+实例局部特征丢弃（`AMD`，保留 3D 坐标）**必须与辅助单模态头联合使用（单加辅助头反而使 Day→Night 暴跌 `-3.3 PQ`，三者协同才飙升至 `73.1 PQ`）。
     - **路线 C（结构加法 / 缺失视觉原型补全）**：**RobustSeg（`B02-0005`, 2D）** 与 **IncomSeg（`26-F04`, 3D ESWA 2026，待取全文）** 尝试用可用模态特征检索/生成缺失视觉原型；但在 3D 纯点本身已高达 `80–82%` 的场景下，加法补全面临“数据加工不等式瓶颈与错类幻觉放大”风险，必须与路线 A/B 做同协议对照才能定夺。
  4. **跨模态负迁移与视觉细节耗竭（跨领域迁移）**：**DeepAlign（`B03-0006`, CVPR 2026）** 在 2D MLLM 中证实主任务交叉熵会在融合深层不断耗竭视觉局部结构细节，提出用**成对相似度矩阵结构蒸馏（Structure-Induced Distillation）**而非直接特征回归来保住细粒度空间关系——这直接为本项目 `Phase 4 L2` 中直接特征蒸馏 `P-Distill` 反降 `-0.74 pp` 提供了极具针对性的机制解释与替代方案！

### 发现 4（开放新方向与跨数据集视角）：3D 基础模型与稀疏 MoE 为多数据集扩展提供清晰抓手
- **`[原文事实]`**：当硕士论文从 nuScenes 拓展至 SemanticKITTI、SemanticSTF、Waymo 或室内 ScanNet 时，**Utonia（`26-P02`, 157.7M, Apache-2.0）** 提供了已开源的跨全领域自监督预训练底座（`nuScenes w/o color` 微调 `81.1`），但在 100% 标注 nuScenes 上性价比远低于 `12.7M` 从零训练的 `LitePT-S`（同为 `82.2`），其真正价值在于**低标注与跨域泛化对照**；**Point-MoE（`26-P03`, ICLR 2026）** 给出 4 条反直觉 3D MoE 实证定律（**替换注意力输出投影 $W_o$ 优于 FFN、禁用负载均衡损失 $\alpha=0$、BN 碾压 LN 远胜 RMSNorm、0 共享专家**），在零数据集 ID 依赖下大幅提升未见域零样本泛化（`35.0 vs PPT 20.3`）。
- **`[原文事实]`**：**PointINS（`26-P05`, CVPR 2026）** 揭示了语义紧致与局部实例边界分离之间的张力；**FLARES（`26-P08`, WACV 2026）** 提供了随距离自适应指数深度截断公式（`NNRI`）并警示点云稀释对极稀缺类（`motorcyclist` 腰斩）的隐性杀伤；**GeoFree-CoSeg（`Q02`, CVPR 2026）** 虽为 2048 点物体级二值协同分割，但其 Top-$K$ 稀疏无几何语义先验交叉注意力在粗体素层（如 `dec3`）抗极端外参失配方向具有迁移启发。

---

## 四、调研局限性与待办清单（诚实边界）

1. **付费墙/受限全文缺口（高优查重项）**：`26-F02 PatchFusion`（ISPRS JPRS 2026，点-区域抗投影误差融合，其 GitHub 仓库 `sssssyf/PatchFusion` 实查目前仅含 `README.md` 和 `demo` 无完整训练代码）与 `26-F04 IncomSeg`（ESWA 2026，缺失模态伪视觉补全）为**最高重叠预警文献**，已列 `BK0017/BK0018`，在正式定稿相关创新主张前须经校园网下载正式 PDF 完成 L3 精读。
2. **渠道覆盖深度边界**：CVPR 2025/2026、ICCV 2025、WACV 2026、ISPRS JPRS 2026、INFFUS 2026 已完成全量官方/索引目录枚举，但 T 路未读摘要与 M/NONE 积压仍大；12 种 P0 期刊 Crossref 仅完成了 2025–2026 首页各 25 条回补（受 OpenAlex 429 限制）；ICRA/IROS/NeurIPS/中文核心期刊尚未系统枚举。所有未覆盖单元已诚实记录于 [COVERAGE_METRICS.csv](COVERAGE_METRICS.csv) 与 [BACKLOG.csv](BACKLOG.csv)。
3. **正式规范文件等待用户审核合入**：按 v2.2 纪律，本轮未直接覆盖 `INDEX.md`、`CANDIDATES.md`、`COVERAGE.csv` 及 `B01`/`B02` 历史文件，所有新增正式记录、预印本候选与 15+ 条核验修订提议均已规范暂存于 `batches/2026-12-15-B03/` 的 `staged_index.md`、`staged_candidates.md` 与 `patches.md`。

---

## 五、配套综合文档导航

- 跨论文问题与技术路线深度剖析：[RESEARCH_SYNTHESIS.md](RESEARCH_SYNTHESIS.md)
- 代表性方法结构、协议与成绩总对比：[METHOD_COMPARISON.md](METHOD_COMPARISON.md)
- 开源仓库审计与基线复现优先级清单：[BASELINE_CANDIDATES.md](BASELINE_CANDIDATES.md)
- 结合当前 `pointcloud/` 项目的候选科研机会与实验规划：[RESEARCH_OPPORTUNITIES.md](RESEARCH_OPPORTUNITIES.md)
- 面向快速阅读的通俗中文核心总结：[EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md)
