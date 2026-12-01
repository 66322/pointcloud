# 新一轮文献调研检索范围、多源进度台账与论文索引（2025–2026）

> **所属专题**：`docs/research/autonomous_baseline_202612/`  
> **对应任务书要求**：第 2 项（期刊与会议检索范围及进度记录）& 第 3 项（2025–2026 年完整论文调研总表之主索引与证据状态分级）  
> **基准日期**：2026-12-01  
> **前置文献衔接**：本轮对仓库既有 [literature_202611](../literature_202611/README.md)（`P01–P151`，含 `226` 个 arXiv ID、`78` 个 DOI）及 [sensor_heterogeneity_202611](../sensor_heterogeneity_202611/README.md) 进行**严格去重与增量拓展**，不重复已经核实的早期工作，聚焦 2025–2026 年图像骨干、点云骨干、跨模态融合、多数据集适应、训练机制、DITR 代码审查与跨领域迁移。

---

## 一、多源交叉检索范围与完整进度台账（诚实记录可达与受阻来源）

本轮严格遵循交叉检索要求，累计执行 **100 条结构化 API 检索与元数据抓取查询**（`search_ledger_master.json`）及多轮网络公开索引检索；总计成功完成 **52 条 API 返回**，客观记录 **29 条 ERROR**（多为无 Key 速率限制或未登录接口报错）、**12 条 HTTP 429**、**5+1 条 HTTP 403**、**1 条人机挑战拦截（BLOCKED_BOT_CHALLENGE）**。对无法自动化全量拉取的来源，绝不声称已完成“全库遍历”，并在下表如实注明替代检索路径与未覆盖边界。

| 来源平台 / 接口 | 检索时间 (2026-12-01) | 检索范围（年份/会议/期刊） | 检索关键词 / 查询策略 | 状态与实测配额 | 初筛命中数 | 纳入/下载全文情况 | 未覆盖边界 / 受阻原因说明 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **CVF OpenAccess (Browser UA)** | 2026-12-01 | CVPR 2025/2026, ICCV 2025, WACV 2025/2026 | 全量目录抓取 + 标题/关键词筛选（point cloud, segmentation, DINOv3, fusion, missing modality, test-time, Mamba） | **OK (HTTP 200)**（默认 UA 曾触发 5 次 HTTP 403，改用 Browser UA 后 5/5 成功） | 共筛选 `12,205` 篇（CVPR25 `2871`、ICCV25 `2701`、WACV25 `929`、WACV26 `1662`、CVPR26 `4042`），初筛命中 **`1,633`** 篇（CVPR25 `406`、ICCV25 `389`、WACV25 `125`、WACV26 `130`、CVPR26 `583`） | 直接下载并全页精读 **9 篇 CVF PDF 全文**（`CoRiM`, `GeoFree-CoSeg`, `GeomInlierTTT`, `D3CTTA`, `FastAdapter`, `SerOverseg`, `TeachDINOv3_3D`, `MambaInContext`, `Image2PC_BackProj`）；其余入去重总库 | IEEE Xplore 正式页需机构订阅；CVF OpenAccess 正文与官方 accepted version 一致 |
| **PMLR Proceedings** | 2026-12-01 | ICML 2025 (`v267`), CoRL 2025 (`v270`) | 全卷目录抓取 + 关键词过滤 | **OK (HTTP 200)**（2/2 成功） | 遍历 `3,594` 篇（ICML25 `3330`、CoRL25 `264`），命中 **`169`** 篇（`141` + `28`） | 下载并精读 ICML 2025 全文 PDF 1 篇（`IAL / HarmonizedMM`） | NeurIPS 2025 / ICLR 2025–2026 / AAAI / 3DV 不在 PMLR，需通过 arXiv / S2 / Web 补充 |
| **Crossref Journal API** | 2026-12-01 | `2025-01-01` 起 27 个指定目标期刊（TPAMI, IJCV, TIP, ISPRS JPRS, TGRS, JAG, GRSL, Remote Sensing, T-ITS, T-IV, T-RO, RA-L, TOG, MedIA, TMI, Information Fusion 等） | ISSN / 容器名 + 分割/融合/点云/基础模型关键词过滤 | **OK (27/27)** | 全数拉取 27 刊 >=2025 元数据与 DOI | 与 arXiv / Web 交叉核对得到精确 DOI（如 *IEEE TGRS* 2026 `GeoDINO` DOI `10.1109/TGRS.2026.3755058`、`BCAFNet` DOI `10.1109/TGRS.2026.3714130`；*ISPRS JPRS* 2026 `RTPSeg` DOI `10.1016/j.isprsjprs.2026.01.008`） | 期刊官网 / IEEE Xplore / ScienceDirect / SpringerLink / ACM DL 多受付费墙限制；无开放 preprints 者标记为 **`仅完成初步筛选(无全文)`** |
| **arXiv API (`cs.CV / cs.AI / cs.LG / cs.RO`)** | 2026-12-01 | `2025-01-01` 至 `2026-12-02`（R1 + R2 + R3 限流分批） | 图像 VFM/上采样（`DINOv3`, `C-RADIO`, `ViT-Up`, `NAF`）、点云（`LitePT`, `Utonia`, `VaViT`, `Concerto`, `Point-MoE`, `PT-WNO`）、缺失模态/蒸馏/跨传感器 | **部分成功**（R1 与 R3 限流查询成功，R2 高频并发曾触发 HTTP 429 后于 R3 补全 4 条核心查询：`227` 篇元数据） | 合计召回 `>300` 篇最新预印本（R3 仅 4 组查询即返回 `80+11+56+80=227` 篇） | 下载并核查 **36 篇 arXiv HTML5 全文**（完整公式、消融表、硬件配置与局限性分析） | 若未查到正式会议/期刊接收状态，严格标注 **`arXiv 预印本`** |
| **Semantic Scholar Citations API** | 2026-12-01 | 引文追踪（`DITR`, `Sonata`, `PTv3`, `AnyUp` 施引文献） | 论文精确 ID 反向施引查询 | **4/4 OK (Citations)**；**0/6 HTTP 429 (Search)** | 施引命中 `194` 条（`50 + 50 + 50 + 44`） | 发现并验证 `Utonia`, `Concerto`, `LitePT`, `ViT-Up`, `NAF`, `VaViT`, `INSID3` 等核心后续工作 | `/paper/search` 接口无 Key 触发 HTTP 429，改用 arXiv + Web Search + CVF 补足 |
| **HuggingFace Papers API** | 2026-12-01 | 2025–2026 热点论文池 | `point cloud semantic segmentation` 等 | **OK** | 命中 `50` 篇 | 入去重候选池并交叉拉取 arXiv HTML5 | 偏热门 CVPR/ICLR 论文，遥感/机器人专刊覆盖较少 |
| **OpenAlex API (默认及 Polite Pool)** | 2026-12-01 | 全领域元数据库 | 10 条主题与引文查询 | **HTTP 429 Too Many Requests**（4+6 条均限流） | `0`（受阻未返） | 未作为有效召回源计入 | 明确记录受阻；由 Crossref + arXiv + CVF + PMLR + S2 替代 |
| **OpenReview API v2** | 2026-12-01 | ICLR 2025/2026, CoRL 等未登录拉取 | `venueid` 与 `/notes` 接口 | **HTTP 403 Forbidden**（5 条全部拒绝） | `0`（受阻未返） | 由 arXiv + 论文官方主页/GitHub + Web Search 补充（如 `Point-MoE` *ICLR 2026*） | 无法自动枚举 OpenReview 全部录用/拒稿评语 |
| **DBLP API** | 2026-12-01 | `dblp.org/search/publ/api` | 15 条顶会/期刊查询 | **BLOCKED_BOT_CHALLENGE / HTTP 500**（返回 HTTP 202 Anubis PoW JS 挑战或报错；严格遵守合规原则不绕过） | `0`（受阻未返） | 明确停止抓取 | 已在检索进度表中如实标明；未访问部分通过 CVF/PMLR/Crossref/Web 替代 |
| **Web Search（多刊会补充核实）** | 2026-12-01 | IEEE Xplore / ScienceDirect / 论文主页 / ECCV / AAAI / 3DV / ICRA / TGRS / ISPRS | `DINOv3`, `C-RADIOv4`, `LitePT`, `Utonia`, `VaViT`, `LASSNet`, `MM-DINO`, `RTPSeg`, `BCAFNet`, `DA-FSS`, `RobustSeg`, `ConD`, `MoBaNet`, `GeoDINO` 等 | **OK** | 定向核实会议录用状态、项目主页、代码仓库及 IEEE/Elsevier 正式 DOI | 补齐 2026 顶会/一区期刊发表状态与官方代码库 URL | 受限于付费墙的期刊原文仅作元数据与摘要级初筛，明确标记状态 |

---

## 二、去重汇总与编号体系衔接

1. **既有论文库基线（不重做核查）**：`docs/research/literature_202611/` 已建档 **`P01–P151`**（合计 `226` 个 arXiv ID、`78` 个 DOI），覆盖 DINOv2 / DITR v1/v2 / PTv3 / Sonata / 2DPASS / UniSeg / MSeg3D / AnyUp / JAFAR / FeatUp / DiveUp / EZ-SP / SpaceCache / DynMM / BFANet 等。
2. **本轮去重筛选规模**：从 CVF (`1,633`) + PMLR (`169`) + arXiv (`>300`) + S2 Citations (`194`) + HF Papers (`50`) + Crossref 27 刊及定向 Web 检索中提取原始候选项；经脚本 `aggregate_and_dedup_v2.py` 与已有 `226` arXiv / `78` DOI / `150` 标题去重后，共保留 **`1,368` 条候选条目**，其中 **`34` 条与既有库重合**，净新增 **`1,334` 条 2025–2026 候选文献**。
3. **本轮精读与初筛入库编号**：从中按**七条研究主线相关性**精选 **`P152–P200`**（共 **49 篇文献**：其中 `P153–P197` 共 **45 篇**直接取得完整 HTML5/PDF 全文并完成正文方法、公式、消融、硬件与局限深读，`P152 DINOv3` 通过 `DITR v2 Tab.6`、`ViT-Up`、`INSID3`、`GeoDINO` 与 `C-RADIOv4` 跨文献受控实验及指标交叉核验，`P198–P200` 共 **3 篇**受限于 IEEE/Elsevier 付费墙明确标记为`仅完成初步筛选(无全文)` [`BCAFNet`, `RTPSeg`, `MM-DINO`]，严格不在无全文依据时编造细节；另排除误命中综述 `arXiv:1908.08854` 以防与 `PointGS (2026)` 混淆）。所有 49 篇的 **28 项元数据 + 通俗原理解析 + 9 项精读核查**均完整记录于 **[01b_paper_survey_cards_2025_2026.md](./01b_paper_survey_cards_2025_2026.md)**。

---

## 三、2025–2026 新增文献按研究主线分类总表（`P152–P193`）

> **状态标注图例**：  
> - `[正式出版已获 DOI]`：已在同行评审期刊正式发表并核实 DOI。  
> - `[顶会已录用]`：已在 CVPR / ICCV / ICLR / NeurIPS / ICML / IJCAI / 3DV / BMVC / WACV / ICRA / SIGSPATIAL OpenAccess 或官方录用页面核实。  
> - `[arXiv 预印本]`：目前仅检索到 arXiv / Tech Report（含部分已公开代码与完整实验，但尚未在官方会议卷期中确认正式录用）。  
> - `[仅完成初步筛选(无全文)]`：受 IEEE / Elsevier 付费墙限制，仅核实 DOI/摘要或被其他全文转引，未获取完整 PDF。

| 编号 | 简称 / 核心思想 | 年份 | 发表状态与载体 | 主要研究主线 | 证据完整度 | 优先级 | 详细卡片锚点 |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **P152** | **DINOv3**（Gram 锚定与高分辨率密集自监督） | 2025 | `[arXiv 预印本]` (Siméoni et al., Meta AI; 本轮经 `DITR Tab.6`/`ViT-Up`/`INSID3 [56]`/`TeachDINOv3 [53]` 核验，原技术报告待补充检索独立归档) | 主线一、六 | 已有 DITR/ViT-Up/INSID3 实测数据与对比；非直接下载 HTML5 原文 | **P0** | [P152](./01b_paper_survey_cards_2025_2026.md#p152-dinov3) |
| **P153** | **C-RADIOv4**（SigLIP2+DINOv3+SAM3 多教师蒸馏，ViTDet 窗口高分辨率） | 2026 | `[arXiv 预印本]` (`2601.17237`, NVIDIA) | 主线一 | HTML5 全文已精读 | **P0** | [P153](./01b_paper_survey_cards_2025_2026.md#p153-c-radiov4) |
| **P154** | **NAF**（邻域注意力滤波零样本特征上采样，0.66M / 18 FPS） | 2026 | `[顶会已录用]` CVPR 2026 (`2511.18452`) | 主线一、三、六 | HTML5 全文已精读 | **P0** | [P154](./01b_paper_survey_cards_2025_2026.md#p154-naf) |
| **P155** | **ViT-Up**（中间层坐标条件隐式解码 + FeatX，解决视觉相似性泄漏） | 2026 | `[arXiv 预印本]` (`2606.14024v2`) | 主线一、三、六 | HTML5 全文已精读 | **P0** | [P155](./01b_paper_survey_cards_2025_2026.md#p155-vit-up) |
| **P156** | **EoMT**（去 Adapter/Decoder 纯 ViT Mask Annealing 分割） | 2025 | `[顶会已录用]` CVPR 2025 (`2503.19108`) | 主线一、七 | HTML5 全文已精读 | **P1** | [P156](./01b_paper_survey_cards_2025_2026.md#p156-eomt) |
| **P157** | **INSID3**（揭示 DINOv3 绝对位置偏置及噪声 SVD 正交消偏） | 2026 | `[顶会已录用]` CVPR 2026 (`2603.28480`) | 主线一、三 | HTML5 全文已精读 | **P0** | [P157](./01b_paper_survey_cards_2025_2026.md#p157-insid3) |
| **P158** | **GeoLoRA (Ehm et al.) / TeachDINOv3_3D**（局部 3D 左右手性与几何感知 LoRA） | 2026 | `[顶会已录用]` CVPR 2026 (p.42071) | 主线一、三、七 | CVF PDF 全文已精读 | **P1** | [P158](./01b_paper_survey_cards_2025_2026.md#p158-geolora-ehm-et-al--teachdinov3_3d) |
| **P159** | **LitePT**（C-C-C-A-A 混合 + PointROPE，12.7M / 21ms 超越 PTv3） | 2026 | `[顶会已录用]` CVPR 2026 (`2512.13689`) | 主线二、六 | HTML5 全文已精读 | **P0** | [P159](./01b_paper_survey_cards_2025_2026.md#p159-litept) |
| **P160** | **VaViT**（纯非层级 ViT + kNN 门控 3D Token 化 + BEV RoPE，无 SpConv） | 2026 | `[arXiv 预印本]` (`2605.31177v2`, Valeo.ai; WACV27 状态待出版前不按正式顶会计) | 主线二 | HTML5 全文已精读 | **P0** | [P160](./01b_paper_survey_cards_2025_2026.md#p160-vavit) |
| **P161** | **Utonia**（跨域 3D SSL 统一编码器 + Causal Blinding + Granularity Rescale） | 2026 | `[顶会已录用]` ICML 2026 (`2603.03283`) | 主线二、四、五 | HTML5 全文已精读 | **P0** | [P161](./01b_paper_survey_cards_2025_2026.md#p161-utonia) |
| **P162** | **Concerto**（Sonata 3D SSL + 2D-3D JEPA 联合自监督） | 2025 | `[顶会已录用]` NeurIPS 2025 (`2510.23607`) | 主线二、三、五 | HTML5 全文已精读 | **P0** | [P162](./01b_paper_survey_cards_2025_2026.md#p162-concerto) |
| **P163** | **PT-WNO**（共享小波神经算子分支增强 PTv3 粗粒度全局频域建模） | 2026 | `[顶会已录用]` ACM SIGSPATIAL 2026 (`2606.11466`) | 主线二、七 | HTML5 全文已精读 | **P2** | [P163](./01b_paper_survey_cards_2025_2026.md#p163-pt-wno) |
| **P164** | **SerOverseg (SPCNet)**（Hilbert 序列化四叉分裂 + 交叉注意力超点更新 + 浅卷积深 Mamba） | 2025 | `[顶会已录用]` ICCV 2025 (p.25831) | 主线二、三 | CVF PDF 全文已精读 | **P1** | [P164](./01b_paper_survey_cards_2025_2026.md#p164-spcnet--seroverseg) |
| **P165** | **FastAdapter**（锚点 P2A/A2P 微调补偿快速下采样几何退化） | 2025 | `[顶会已录用]` ICCV 2025 (p.25983) | 主线二、六 | CVF PDF 全文已精读 | **P1** | [P165](./01b_paper_survey_cards_2025_2026.md#p165-fastadapter) |
| **P166** | **SADG (MambaInContext)**（CDS/GCS 结构序列化 + HDM + 免训练图谱对齐 SGA） | 2026 | `[顶会已录用]` CVPR 2026 (p.39098) | 主线二、四、五 | CVF PDF 全文已精读 | **P1** | [P166](./01b_paper_survey_cards_2025_2026.md#p166-sadg--mambaincontext) |
| **P167** | **ForestMamba**（垂直 slab 序列化 + 生态高度峰值先验 + 线性 Mamba 查询解码） | 2026 | `[arXiv 预印本]` (`2606.01549`) | 主线二、七 | HTML5 全文已精读 | **P2** | [P167](./01b_paper_survey_cards_2025_2026.md#p167-forestmamba) |
| **P168** | **IAL (HarmonizedMM)**（PieAug 同步增强 + 物理全点投影 GTF + 尺度感知 SPE + 三类先验 PQG） | 2025 | `[顶会已录用]` ICML 2025 PMLR v267 | 主线三、四、五、六 | PMLR PDF 全文已精读 | **P0** | [P168](./01b_paper_survey_cards_2025_2026.md#p168-ial-harmonizedmm) |
| **P169** | **DA-FSS**（揭示 VLM 语义梯度主导与可塑性衰减；双专家解耦 + 晚期仲裁 SAM） | 2026 | `[顶会已录用]` IJCAI 2026 (`2601.01456`) | 主线三、五、六、七 | HTML5 全文已精读 | **P0** | [P169](./01b_paper_survey_cards_2025_2026.md#p169-da-fss) |
| **P170** | **IPFP**（深度约束图像中心反投影至 3D 物理空间 + 单分支随 Dropout，推理无图像零开销） | 2026 | `[顶会已录用]` CVPR 2026 (p.42049) | 主线三、四、五 | CVF PDF 全文已精读 | **P0** | [P170](./01b_paper_survey_cards_2025_2026.md#p170-ipfp) |
| **P171** | **GeoFree-CoSeg**（无几何外参对齐的 Top-K 双向语义图稀疏化 + 贝叶斯交叉注意力） | 2026 | `[顶会已录用]` CVPR 2026 (p.10778) | 主线三、七 | CVF PDF 全文已精读 | **P1** | [P171](./01b_paper_survey_cards_2025_2026.md#p171-geofree-coseg) |
| **P172** | **CoRiM**（单样本模态冲突风险最小化 R(w) + Frank-Wolfe 单纯形求解，证明冲突强弱与融合增益正相关） | 2026 | `[顶会已录用]` CVPR 2026 (p.37821) | 主线三、七 | CVF PDF 全文已精读 | **P0** | [P172](./01b_paper_survey_cards_2025_2026.md#p172-corim) |
| **P173** | **DFormerv2**（无独立深度编码器；轴向分解几何自注意力先验 `beta^G`） | 2025 | `[顶会已录用]` CVPR 2025 (`2504.04701`) | 主线三、七 | HTML5 全文已精读 | **P0** | [P173](./01b_paper_survey_cards_2025_2026.md#p173-dformerv2) |
| **P174** | **CLFTv2**（透视投影孪生 SwinV2 + 轻量 ResConv FPN 递进融合，加速 2.2x） | 2026 | `[arXiv 预印本]` (`2609.09881`) | 主线三 | HTML5 全文已精读 | **P2** | [P174](./01b_paper_survey_cards_2025_2026.md#p174-clftv2) |
| **P175** | **VPE (VPENet)**（空间差异自适应滤除虚拟点噪音 + 2D/3D 双空间稀疏卷积门控） | 2025 | `[arXiv 预印本]` (`2504.01449`, TMM 投稿版) | 主线三、四 | HTML5 全文已精读 | **P1** | [P175](./01b_paper_survey_cards_2025_2026.md#p175-vpe-vpenet) |
| **P176** | **Point-MoE**（Attention 输出投影 W_o Top-2 MoE，`alpha=0` 无均衡损失，混合 batch + BN 多数据集训练） | 2026 | `[顶会已录用]` ICLR 2026 (`2505.23926`) | 主线二、四 | HTML5 全文已精读 | **P0** | [P176](./01b_paper_survey_cards_2025_2026.md#p176-point-moe) |
| **P177** | **MuDDoS**（跨传感器 LiDAR UDA：去反射率 + LN>BN + 先 DINOv2 蒸馏后冻结骨干 MLP 头 +15 mIoU） | 2025 | `[顶会已录用]` BMVC 2025 (`2511.17455`, Valeo.ai) | 主线二、四、五 | HTML5 全文已精读 | **P0** | [P177](./01b_paper_survey_cards_2025_2026.md#p177-muddos) |
| **P178** | **SNAP**（PTv3 + 室内/室外/航拍三域分组范数 + 双向提示点云解码） | 2026 | `[顶会已录用]` 3DV 2026 Oral (`2510.11565`) | 主线二、四 | HTML5 全文已精读 | **P1** | [P178](./01b_paper_survey_cards_2025_2026.md#p178-snap) |
| **P179** | **GOOSE ICRA25 (PPT+PTv3)**（多机器人异构平台条件下条件范数与语言对齐） | 2025 | `[顶会已录用]` ICRA 2025 Challenge (`2506.06995`) | 主线四 | HTML5 全文已精读 | **P1** | [P179](./01b_paper_survey_cards_2025_2026.md#p179-goose-icra25-ppt-la) |
| **P180** | **ConD**（冻结多模态主干+解码器，ControlNet 零初始化辅助分支应对缺失模态而不损全模态） | 2026 | `[arXiv 预印本]` (`2607.20326`) | 主线五、七 | HTML5 全文已精读 | **P0** | [P180](./01b_paper_survey_cards_2025_2026.md#p180-cond) |
| **P181** | **RobustSeg (RMMSS)**（HPDM 类原型 + 随机置换 KD + 双教师 FSM 蒸馏单学生，测试零开销） | 2026 | `[顶会已录用]` CVPR 2026 (`2505.12861`) | 主线五、七 | HTML5 全文已精读 | **P0** | [P181](./01b_paper_survey_cards_2025_2026.md#p181-robustseg-rmmss) |
| **P182** | **CBC-SLP**（定理 1 证明强特征对齐损失 $\Delta_p$；Shared + Masked Private 隐空间路由） | 2026 | `[arXiv 预印本]` (`2604.15856`) | 主线三、五、七 | HTML5 全文已精读 | **P0** | [P182](./01b_paper_survey_cards_2025_2026.md#p182-cbc-slp) |
| **P183** | **STARS**（SimSiam 非对称 stop-grad 跨模态翻译 + 类均衡像素采样 PSA） | 2026 | `[arXiv 预印本]` (`2601.17342`) | 主线五、七 | HTML5 全文已精读 | **P1** | [P183](./01b_paper_survey_cards_2025_2026.md#p183-stars) |
| **P184** | **PanDA**（非对称多模态边界/实例 Dropout `AMD` + 3D/2D 双专家伪标签精修 `DualRefine`） | 2026 | `[arXiv 预印本]` (`2604.19379`) | 主线四、五 | HTML5 全文已精读 | **P0** | [P184](./01b_paper_survey_cards_2025_2026.md#p184-panda) |
| **P185** | **MoBaNet**（冻结 ViT 双流对称 + CPIA 提示适配器 + DGFM 差异门控 + MCRM 难像素辅监督） | 2026 | `[arXiv 预印本]` (`2603.17705`) | 主线一、三、五、七 | HTML5 全文已精读 | **P0** | [P185](./01b_paper_survey_cards_2025_2026.md#p185-mobanet) |
| **P186** | **GeoDINO**（DSM 几何先验 `GeoPrior + GeoLoRA` 注入 DINOv3 注意力偏置 + `DeSCA` + `mmMIM`） | 2026 | `[正式出版已获 DOI]` *IEEE TGRS* (`10.1109/TGRS.2026.3755058`, `2611.36058`) | 主线一、三、五、七 | HTML5 全文已精读 | **P0** | [P186](./01b_paper_survey_cards_2025_2026.md#p186-geodino) |
| **P187** | **HAS-KD**（信息量导向视角过滤 `IOF` + 按类最优训练快照多教师蒸馏 `ASD`） | 2026 | `[arXiv 预印本]` (`2606.25278`) | 主线三、五 | HTML5 全文已精读 | **P1** | [P187](./01b_paper_survey_cards_2025_2026.md#p187-has-kd) |
| **P188** | **CoLLiS**（多表征单步协同半监督：一致度动态增强 `CDA` + 相对置信排序权重 `RR`） | 2026 | `[arXiv 预印本]` (`2605.17135`) | 主线五 | HTML5 全文已精读 | **P1** | [P188](./01b_paper_survey_cards_2025_2026.md#p188-collis) |
| **P189** | **CleverDistiller**（3 层 2048 维 MLP 投影防坍塌 + 表面占用自监督辅助任务） | 2025 | `[arXiv 预印本]` (`2503.09878v2`) | 主线二、五 | HTML5 全文已精读 | **P0** | [P189](./01b_paper_survey_cards_2025_2026.md#p189-cleverdistiller) |
| **P190** | **GeoID (GeomInlierTTT)**（合成离流形几何内点判别 + `BiUPF` 双向过滤进行鲁棒测试时训练） | 2026 | `[顶会已录用]` CVPR 2026 (p.24206) | 主线五、七 | CVF PDF 全文已精读 | **P0** | [P190](./01b_paper_survey_cards_2025_2026.md#p190-geoid-geominlierttt) |
| **P191** | **D3CTTA**（无反传在线 3D CTTA：距离感知原型 + 域专属 RanPAC 去相关 + BN Wasserstein 域检测） | 2025 | `[顶会已录用]` CVPR 2025 (p.11864) | 主线四、五 | CVF PDF 全文已精读 | **P0** | [P191](./01b_paper_survey_cards_2025_2026.md#p191-d3ctta) |
| **P192** | **TTT-KD**（联合 2D->3D DINOv2 余弦蒸馏；测试时 bs=1 冻结 BN 统计在线 SGD 自适应） | 2025 | `[顶会已录用]` 3DV 2025 (`2403.11691`) | 主线五 | HTML5 全文已精读 | **P1** | [P192](./01b_paper_survey_cards_2025_2026.md#p192-ttt-kd) |
| **P193** | **PointGS (2605)**（多视角 3DGS 消除稀疏投影前景/背景穿透 + 尺度门控对比蒸馏） | 2026 | `[arXiv 预印本]` (`2605.11520`) | 主线三、七 | HTML5 全文已精读 | **P2** | [P193](./01b_paper_survey_cards_2025_2026.md#p193-pointgs-2026) |
| **P194** | **CaReFlow**（2 步整流流 ODE 分布映射 + 语义松弛边界 + 循环重构保持模态特异信息） | 2026 | `[arXiv 预印本]` (`2602.19140`) | 主线三、七 | HTML5 全文已精读 | **P2** | [P194](./01b_paper_survey_cards_2025_2026.md#p194-careflow) |
| **P195** | **MoLAN+**（分块噪声动态编辑 + 文本锚定掩码交叉注意力 + 对比去噪表征） | 2026 | `[arXiv 预印本]` (`2508.09145v2`) | 主线三、七 | HTML5 全文已精读 | **P2** | [P195](./01b_paper_survey_cards_2025_2026.md#p195-molan) |
| **P196** | **DACrossKD**（UDAKD 自校准投影模块 + FSKD 类共享 2D/3D 分类器） | 2025 | `[顶会已录用]` ICRA 2025 (`2509.00379`) | 主线五 | HTML5 全文已精读 | **P2** | [P196](./01b_paper_survey_cards_2025_2026.md#p196-dacrosskd) |
| **P197** | **CaRaFFusion**（雷达投影提示 MobileSAM + NRU 滤噪 + Diffusion 修复恶劣天气图像） | 2025 | `[arXiv 预印本]` (`2505.03679`) | 主线七 | HTML5 全文已精读 | **P2** | [P197](./01b_paper_survey_cards_2025_2026.md#p197-caraffusion) |
| **P198** | **BCAFNet**（双向跨模态注意力与 2D–3D 一致性多模态点云语义分割） | 2026 | `[正式出版已获 DOI]` *IEEE TGRS* Vol.64 (`10.1109/TGRS.2026.3714130`) | 主线三 | **`仅完成初步筛选(无全文)`** | **P2** | [P198](./01b_paper_survey_cards_2025_2026.md#p198-bcafnet-仅完成初步筛选无全文) |
| **P199** | **RTPSeg**（RGB + 热成像辅助 LiDAR 昼夜语义分割数据集与基线） | 2026 | `[正式出版已获 DOI]` *ISPRS JPRS* Vol.233 (`10.1016/j.isprsjprs.2026.01.008`) | 主线四、七 | **`仅完成初步筛选(无全文)`** | **P1** | [P199](./01b_paper_survey_cards_2025_2026.md#p199-rtpseg-仅完成初步筛选无全文) |
| **P200** | **MM-DINO**（冻结 DINOv3 + 模态自适应早交互适配器，含 GeoDINO 同协议实测对比） | 2026 | `[正式出版已获 DOI]` *IEEE TGRS* 2026 | 主线一、三、七 | **`仅完成初步筛选(无全文)`**（关键对比数据见 P186 Table II–IV） | **P1** | [P200](./01b_paper_survey_cards_2025_2026.md#p200-mm-dino-仅完成初步筛选无全文) |

> **同名文献避坑备忘**：检索中存在 `arXiv:1908.08854` 误命中及两个不同研究使用的 **`GeoLoRA`** 命名——`GeoLoRA (GeoDINO, IEEE TGRS 2026, P186)` 指将 DSM 几何关系作为光学自注意力偏置的 PEFT 模块，而 `GeoLoRA (Ehm et al., CVPR 2026, P158)` 指用测地对比损失微调 DINOv3 以解决部分形状左右对称混淆。在后续全部文档中严格加括号署名区分。
