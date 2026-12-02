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
3. **本轮精读与初筛入库编号**：从中按**七条研究主线相关性**精选 **`P152–P200`**（共 **49 篇文献**……详记于 [01b_paper_survey_cards_2025_2026.md](./01b_paper_survey_cards_2025_2026.md)）。
4. **2026-12-02 问题驱动补充深化入库（`P201–P248`）**：围绕“强纯点云骨干 vs 视觉真实增益、独立图像分支冻结/重训二分、Plan A–C 外部撞车审计、$V=0..N$ 跨传感器通用设计”五大专项，再从 arXiv API / CVF / NeurIPS / ECCV / AAAI / 3DV / CoRL / IROS / WACV 公开 HTML5 全文补录 **`48` 篇零重复新文献（`P201–P248`）**，经双键脚本核查与 `P01–P200` 重复数为 **`0`**。全口径 13 字段卡片载于 **[01c_extended_cards_2025_2026_p201_plus.md](./01c_extended_cards_2025_2026_p201_plus.md)**，五专题深度论证载于 **[14_deep_research_five_themes_20261202.md](./14_deep_research_five_themes_20261202.md)**。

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

---

## 四、研究问题与解决方案分离演化链 & 核心论文“8 问”深度对比矩阵（§2 & §7 增补）

> **方法论规则**：按项目新修订原则，将**研究问题与解决方案彻底分离管理**（绝不因“已有论文提出过某种解法”就终止同一问题下的新机制或改进探索）。对每个核心问题均建立 **研究问题 → 已有解决方案 → 各方案局限 → 竞争性解决方案 → 已有/潜在改进空间 → 实验验证 → 科研结论** 链条，并对各类别核心论文补齐 **§7 要求的 8 项深度对比问题**。

### 4.1 核心研究问题—多竞争解决方案演化总链

| 核心科研问题 | 已有主流解决方案 | 各既有方案已揭示局限 | 并列保留的多条竞争性解决方案 | **深入改进空间（还能怎么改，标“潜在研究贡献”）** | 对应实验验证与结论口径 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Q-A. ViT 低清分块与特征上采样边缘渗漏问题** | 双线性插值 / `FeatUp` / `AnyUp` / `UPLiFT` / `JAFAR` / `LoftUp` / `DiveUp` / `NAF` / `ViT-Up` | 双线性糊；`AnyUp` 全图重（`5 FPS`）且缺三维距离；`NAF` 仍顺 2D 纹理跨深度边界平滑；`ViT-Up` 原版依赖全图 2D `FeatX`；`LoftUp` 仅零样本 2D 探针低分未经 3D 微调 | ① `B1` (`AnyUp/UPLiFT/JAFAR/LoftUp/DiveUp`)；② `NAF`；③ **稀疏亚像素 `ViT-Up + 3D 距离衰减门`**；④ `B2–B4` (`SINDER/DVT/FiT3D/FreqFusion/Rein`) | ① 将 `ViT-Up` 全图解码改造为 **仅对有效 3D 投影坐标点的稀疏隐式查询**；② 注入 **3D 深度跳变+法线权重 (`PT->Image`)** 抑制 2D 相似纹理跨物体泄漏 | `STAGE2-IMG-01/02/03` & `EXP-B-UP-S14`（待测后下结论） |
| **Q-B. 稀疏点云骨干冗余、高频丢失与传感器差异** | `PT-v3m1` / `LitePT-S` / `VaViT-B` / `FastAdapter` / `MuDDoS` / `Point-MoE` / `SNAP` / `Utonia` | `PTv3` 67% 参数耗于 `xCPE` 且全 `BN1d` 脆弱；`VaViT` 室内多层 BEV 坍塌；`Point-MoE BN` 与跨传感 `MuDDoS LN` 对立；`DITR` 丢 `ring` 用设备 `intensity` | ① `PTv3`；② `LitePT-S (+FastAdapter)`；③ `VaViT-B` (纯室外)；④ `Utonia/Concerto` 预训练尺；⑤ `Point-MoE/SNAP` vs `MuDDoS LN` | 探索 **去硬件 `intensity` 过拟合的缩放不变几何通道（归一化 `ring` 俯仰 + 局部 PCA + `FastAdapter` 亚体素微调 `B33`）** 及 **条件领域范数调度** | `STAGE2-PT-01/02` & `STAGE5-MULTI`（分列架构 vs 预训练榜单） |
| **Q-C. 跨模态投影遮挡、外参漂移、同步增强与多视角权重** | 中心取样 `.int()` / `utils.py` 末尾硬覆盖 / `B23.1 mean` / `±2px offset` / `B12 SE(3)` / `IAL PieAug + GTF + SPE` / `PointGS` | `.int()` 与 0 初始化 `max` 截断负通道；`EXP-L1` `mean` 仅等权未判各相机畸变/模糊度；固定 `3×3 Depth-Splat` 远距过遮细物体；`PointGS` 4 分钟/景不可在线用 | ① `Masked Mean` (`B23.1`)；② **`B23.2–4` 入射角/一致性加权**；③ **`local_attention (10ep)` + `SE(3)`**；④ **`PieAug + GTF + SPE`**；⑤ `Depth-Splat` vs **自适应半径 $r(z)$ Z-buf** | 将 `B23` 均值扩展为 **入射余弦角 + 局部投影密度 + 跨视角语义一致率联合加权**；Z-buffer 由定窗改为 **$r(z)$ 距离反比半径**，减少细长物误遮 | `STAGE1-DIAG-04`、`STAGE2-CORR-01`、`STAGE2-VIEW-01`、`STAGE2-DATA-01` |
| **Q-D. 模态质量感知、冲突对抗与梯度主导问题** | 标量 `gate` / `B15 QMF & PDF & Evidential` / `MMPareto` / `MoBaNet DGFM` / `DA-FSS` / `CoRiM-FW` | `gate` 原仅 2 ep `+0.01 pp`；`CoRiM-FW` **在原论文从未验证三维点云**且假设双流概率均已校准；`QMF/PDF` 亦仅偏重 2D 样本级权重；传统融合易让 3D 头懒惰 | ① `gate (10ep)`；② **`QMF / PDF / Deep Evidential (3D 逐点化)`**；③ **`DGFM + DA-FSS` 梯度隔离**；④ **`CoRiM-FW`（原生 vs 校准增强版）** | 先经 **`MMA-LTS` / 证据理论对独立 2D/3D 辅头完成温度概率校准**，再以 Frank-Wolfe 最小化逐点冲突风险边界（**`Calibrated CoRiM-FW`**），并作用于逐点而非仅整景 | `STAGE2-QUAL-01`（Clean 与 Night/Rain 同场实测对比） |
| **Q-E. 图像部分/全部缺失与极低视觉覆盖鲁棒性** | 恒 6 图强训 / `camera_dropout` / `ValidPool` / `D-DITR` / `CleverDistiller` / `ConD` / `CBC-SLP` / `RobustSeg FSM` / `PanDA AMD` / `MCRM` / `IPFP` | 无隔离 `dropout` 损 `EXP-L1 c_veh -4.00 pp`；线性 `D-DITR RankMe=1.89`；`ConD` 原版推理翻倍；`MCRM` 未区分罕见难类长尾；`<15%` 极低覆盖临界条件尚未实测澄清 | ① 单阶段隔离 (`ValidPool / CBC-SLP`)；② **`PanDA AMD + MCRM`**；③ **两阶段 `ConD` 反转主点旁路**；④ **`RobustSeg` 双师 `FSM`**；⑤ **纯点底座 (`D-DITR / CleverDistiller / IPFP`)** | ① **反转 `ConD`** 使 `V=0` 零算力短路；② 为 `MCRM` 引入 **类别敏感错点加权 (`Class-Balanced MCRM`)**；③ 绘制 **`5%–15%–55%` 覆盖率下在线融 vs 离线蒸馏相变临界点** | `STAGE2-MISS-01`、`STAGE2-DIST-01`、`STAGE5-COV-CURVE` (`HET-P1-C`) |
| **Q-F. 室外极端大盲区空间传播、类原型检索与因果时序** | `dec3` 隐式传播 / `B6 KNN/LaCT` / `EZ-SP` / `SPCNet` / `BFANet (B30)` / `DAPL / IGLOSS / NTN (B31)` / `SpaceCache (B28)` / `EMA (B22)` | `EZ-SP` 强依赖图像 `rgb` 划分超点；`BFANet` 存 $K=1$ 退化且需严防边界门误堵内部；`DAPL` 仅建当帧可见原型且易误配缺失远类；`TIME-ONLINE EMA` 造成 `1066` 动体误差 | ① `KNN/几何传播`；② **`SPCNet` 超点** vs **去 `rgb` 改造 `EZ-SP`**；③ **`B30 BFANet` 多尺度边界门**；④ **`B31 DAPL+IGLOSS+NTN` 距离与负原型拒配**；⑤ **`SpaceCache + 动静隔离 EMA`** | 构筑 **去图像颜色依赖的可微超点图 (`B27`) + 防过阻断均衡边界门 (`B30`) + 距离分箱与易混负类原型边界拒配 (`B31/B37`) + 深层动体驱逐 `SpaceCache` (`B28`)** 协同 | `STAGE2-PROP-01`、`EXP-P2-BoundaryProp/ProtoMatch`、`STAGE7-TEMP-OPT` |

### 4.2 代表性前沿核心论文“8 项深度比较问询”汇总（§7 增量增补）

> 下表依据 **§7 补充要求**，对各类别最具代表性的论文集中展开 **8 问（具体问题 / 核心机制与前提 / 与本库方法异同 / 原任务增益原因 / 迁移至“点云为主+有限覆盖+可缺失”局限 / 改进空间 / 未测竞争思路 / 接入改造与直接对照）** 比较分析：

| 核心论文簇 | 1. 实际边界问题 | 2. 核心机制与有效前提 | 3. 与 `DITR/B1-37/A-C` 异同 | 4. 原任务受益原因 | 5. 迁至“点云为主/有限覆盖/缺失”的局限与失效风险 | 6. 针对性改进空间 | 7. 未测竞争性思路 | 8. 接入与公平直接对照设置 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`P152 DINOv3` + `P157 INSID3` + `P153 C-RADIOv4`** | 2D VFM 高清空间粒度与弱纹理位置偏置 | Gram 锚定 / 噪声 SVD 正交投影 `W_orth` / `SigLIP2+DINOv3+SAM3` 聚合（需保留原特征结构） | `B5` 与 `Plan A–C` 仅换接口；`INSID3` 为无参数消偏改造 | `C-RADIOv4` 兼顾细节边界与语义；`INSID3` 去除了 DINOv3 `patch=16` 位置编码干扰 | `INSID3` 仅消除弱纹理平面坐标误匹配，无法自行修复多视角遮挡或雨雾图像退化；`C-RADIOv4` 对显存压力略高于 `ViT-B` | 结合 **`GeoLoRA (Ehm)`** 处理三维对称手性混淆，或引入 **3D 稀疏 ROI 裁剪前向**减显存 | `B2/B3/B4`（`SINDER / DVT / FiT3D / FreqFusion + PEFT`）改造旧 `DINOv2` 能否逼近新 VFM | 同 `PTv3` / `LitePT-S` 与相同上采样器下，对比 `DINOv2` vs `+B2/B4` vs `DINOv3` vs `DINOv3+INSID3` vs `C-RADIOv4` (`STAGE2-IMG-01/03`) |
| **`P154 NAF` vs `P155 ViT-Up` vs `P17/B1 AnyUp/DiveUp/LoftUp`** | ViT $14\times$ / $16\times$ 下采样后高频空间结构与边缘重建 | `NAF` 轻卷积/邻域注意力 (`0.66M`)；`ViT-Up` 坐标隐式解码多中间层 + `FeatX`；`LoftUp/AnyUp` 注意力迁移上采样 | `B1` 原均重算全图，`C22` 将 `ViT-Up` 改为仅在 3D 有效投影坐标点查询 | `ViT-Up` 揭露浅 RGB 引入跨类“相似外观泄漏”并通过深中层语义缓解；`NAF` 凭轻计算在 2D 更快 | 全图上采样在 `SemKITTI(81% 盲)` / `STF(91% 盲)` 对极高比例空背景白做计算；`ViT-Up` 仍用纯 2D 引导无法区分相同纹理的前后遮挡物体 | 构造 **3D 深度跳变/法线引导门（`PT->I`）** 嵌入隐式采样器核，拦截跨三维表面的 2D 边缘涂抹 | 固定相同 3D 融合底座下重测 `AnyUp / UPLiFT / JAFAR / LoftUp / DiveUp` 配合联合微调之真实 3D 增益 | 固定 `DINOv3-L` 与 `LitePT-S`：平行比较双线性 vs `AnyUp/UPLiFT/JAFAR/LoftUp/DiveUp` vs `NAF` vs `Sparse ViT-Up (+3D门)` (`STAGE2-IMG-02`) |
| **`P159 LitePT-S` + `P160 VaViT-B` + `P165 FastAdapter` + `P161 Utonia`** | `PTv3` 计算冗重、`GridSample` 高频损失与多源属性迁移退化 | `C-C-C-A-A + PointROPE + LN` / 扁平 BEV ViT / `P2A` 锚点 / `Causal Blinding` | `C03/C04/C07/C18` 对接 `B8` 与 `B33`；区别于旧 `PTv3+BN1d+intensity` | 去除 67% `xCPE` 冗余并保留浅层 3D 卷积护细小边缘；去强依赖提升泛化 | `VaViT` 在多层立体室内必定垂向压叠坍塌；`Utonia 137M` 跨多库无标签预训易混充架构增益；`LitePT` 丢弃 `ring` 先验 | 给 `LitePT-S` 接入 **缩放无关几何通道（归一化 `ring` + PCA + 改进 `FastAdapter`）**；多域混训研究 **`LN` vs `SNAP` 动态条件切换** | 不改 `PTv3` 仅减通道或结合 **`PT-WNO` 小波全局支** / `B7` 点体素 range 增强 | 三榜单严格分离（`Scratch` vs `同域蒸馏` vs `外部热启动`），增设 `STAGE2-PT-02` 验证 `intensity/ring/PCA` |
| **`P168 IAL` (`PieAug+GTF+SPE`) + `P173 DFormerv2` + `B13 Depth-Splat`** | 跨模态增强撕裂、体素中心误差、深度遮挡与 2D 外观泄漏 | 极坐标扇区同步变换 / 全物理点汇聚与角尺度先验 / `beta^G` 轴向几何先验 / 遮挡 Z-buffer | `C11/C22/C23` 针对 `DITR` 中心体素与异步增强改造；从 Cylinder3D/RGB-D 迁至稀疏体素 | `IAL` 单项 `PieAug` 与 `GTF+SPE` 消除异步对应错位并对齐远近尺度 | 原 `IAL` 绑定稠密柱网，`DFormerv2` 假定全图稠密深度；定窗 `3×3 Depth-Splat` 在远距稀疏目标（>35m 锥桶）误遮较多 | 用 **半径随距自适应缩窄函数 $r(z)$** 替代固定 `3×3` 窗口，在稀疏有效坐标集实现 **非规则点集上的 `beta^G` 3D 欧氏距离-角度门** | 延续恢复后的 **`local_attention (10ep)` + `SE(3)` 可微补偿 (`B12`)** 与 **`GeoFree Top-K`** | 同一 `LitePT-S + DINOv3` 上独立切换 `异步 vs PieAug`、`中心单点 vs GTF+SPE`、`无遮挡 vs r(z) Depth-Splat`、`local_attn 10ep` |
| **`P172 CoRiM-FW` + `P185 DGFM/MCRM` + `P169 DA-FSS` (`QMF/PDF` 家族)** | 融合时视觉坏质污染、模态分歧矛盾与主模态可塑性塌陷 | Frank-Wolfe 最小化样本冲突泛化界 $R(w)$；双专家梯度隔离；错点集合 $\Omega$ 单模辅 CE | `B15–B17` 与 `C08/C09/C14/C25`；核心区别在于用“解耦+冲突利用”替代静态降权 | 理论证得单模错误与交互权需强负相关且 JS 冲突最高区正含最多互补潜力 | **`CoRiM-FW` 在 CVPR26 仅测 2D 分类与 RGB-D 场景，无 3D 点云实证**；对未校准单分支强偏置 logits 计算 JS 散度易被虚假高自信误导！ | 构造 **先经过温度/证据校准的逐点辅头 + 4 步 `Calibrated CoRiM-FW`**；并将 `MCRM` 的等权损失升级为 **类别长尾加权 `Class-Balanced MCRM`** | 传统标量 **`gate (10ep)`**、证据融合 **`B15.2 Deep Evidential`**、以及图像/全局基准优胜的 **`QMF` & `PDF`**（同样应在 3D 上实测而非空想覆盖！） | Clean 与真实/合成退化（Night/Rain/Noise）下，同一主干并排对比：`无门` vs `gate(10ep)` vs `QMF` vs `PDF` vs `Deep Evidential` vs `DGFM` vs `CoRiM-FW(原/校准版)` |
| **`P180 ConD` + `P182 CBC-SLP` + `P184 PanDA` + `P189 CleverDistiller` (+ `D-DITR`)** | 训练时抗缺失反而拖垮干净输入、全盲时特征塌陷及纯点基座太弱 | 冻结主支+0 初可控旁路 / `[Shared, Priv_pt, Masked Priv_img]` / 非对称边实例遮挡 / 3-MLP+Occ 蒸馏 | 对接 `B18–B20/B25`、`C15/C16/C25`；关键将 `ConD` 从双流平等反转为主点可控旁路 | 解除共同权重与统一丢包间的负干扰，借非对称与 3-MLP 防特征低秩坍塌 | `ConD` 原版推断两路并走使功耗翻倍；高盲区极小 FOV（`<15%`）时在线残差头是否总能胜过强纯点离线蒸馏仍缺实证边界！ | **反转 `ConD` 在 $V=0$ 完全短路**；在 `Shared/Priv` 下严格禁止 `V_inv` 点穿共享 `BN`；界定 **5%–55% 覆盖率临界相变点** | 单阶段隔离 (`B25/ValidPool`)、一阶段 `dropout` 基准、`RobustSeg` 双师 `FSM`、`IPFP` 深度反投早融蒸馏 | `STAGE2-DIST-01`（含线性 `D-DITR` 对照）、`STAGE2-MISS-01` & `STAGE5-COV-CURVE`（全覆盖曲线同协议对比） |
| **`P164 SPCNet` + `EZ-SP (P71)` + `BFANet` + `P191 DAPL` (`IGLOSS/NTN`) + `SpaceCache`** | `SemKITTI (81%)` / `STF (91%)` 永久盲区远距语义延拓与时序错位 | 序列化四叉分裂超点 / 可学习边超点 / 边界语义解耦 / 距离分箱动态原型 / 深层特征缓存 | 对接 `B27/B30/B31/B28`、`C10/C26`；改造适配无 RGB、$K=1$ 退化及稀疏室外点距漂 | 超点大幅延拓感受野、边界防止跨物涂染、分箱抗远近尺度偏差、深层缓存避几何细节损伤 | `EZ-SP` KITTI 版依赖图像 `rgb`；`BFANet` 过紧阻断门反而掐断盲区合法内部扩展；`DAPL` 若遇当帧不存在该类别易错误强制吸附；`SpaceCache` 遇动态穿行车辆必误复 | **去 `rgb` 可微几何超点 + 内部连通保通/跨界阻断均衡门 (`B30`) + 结合易混负类原型间隔 $\tau_{\text{rej}}$ (`B31/B37`) + 动体驱逐 `SpaceCache`** | 仅 `B6 KNN/LaCT`、纯离线 `IPFP/CleverDistiller` 无传播基线、`B32` 多尺度隐式扩展 | 固定同一 `LitePT-S` 基底拆解 `2×2`（`B8×B27`）与单因素 `无传播 vs B6 vs +超点 vs +B30边界门 vs +B31原型`（`STAGE2-PROP-01` & `STAGE7-TEMP`） |

---

## 四、2026-12-02 问题驱动深化增补总表（`P201–P248`，48 篇零重复 · 全数已读全文）

| 编号 | 简称 / 核心思想 | 时间 | 发表状态与载体 | 关联专题 | 开源现状 | 详细卡片锚点 |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| **P201** | **PhasorPT**（Conv-free 连续相量频域池化+旋转注意力，22.6M，nuSc 81.6） | 2026-11-27 | `[arXiv 预印本]` (`2611.37160`, Under review) | 强纯 3D 基座 | 本轮未核实代码或权重 | [P201](./01c_extended_cards_2025_2026_p201_plus.md#p201-phasorpt) |
| **P202** | **MixPT**（固定 TZ 序列化 + `WWGWWGWW` 窗口/池化全局交错，14.1M / 19.2ms） | 2026-10-22 | `[arXiv 预印本]` (`2610.31455`) | 强纯 3D 基座 | 作者页列代码待更新 | [P202](./01c_extended_cards_2025_2026_p201_plus.md#p202-mixpt) |
| **P203** | **Volume Transformer (Volt)**（纯全局 3D ViT，Volt-B 82.2/75.2，稀疏室外 140–295ms） | 2026-04-21 | `[顶会已录用]` **ECCV 2026 Long Oral** (`2604.19609`) | 强纯 3D 基座 | 作者页已列代码及权重 | [P203](./01c_extended_cards_2025_2026_p201_plus.md#p203-volume-transformer-volt) |
| **P204** | **PointTransformerX (PTX)**（零定制 CUDA 核纯 PyTorch 点网络，9.6M/14.2M） | 2026-04-27 | `[顶会已录用]` **CVPRW 2026** (`2604.24169`) | 强纯 3D 基座 | 基于 Pointcept(待释) | [P204](./01c_extended_cards_2025_2026_p201_plus.md#p204-pointtransformerx-ptx) |
| **P205** | **HARP-NeXt**（极速 Range-Point 融，5.4M / 10ms，nuSc 77.1） | 2025-10-08 | `[顶会已录用]` **IROS 2025** (`2510.06876`) | 边端轻量化 3D | **已开源** | [P205](./01c_extended_cards_2025_2026_p201_plus.md#p205-harp-next) |
| **P206** | **HiPFuse**（高度分层 BEV-Point 融合 + 边界/IoU 辅头，Orin 14.2 FPS） | 2026-11-10 | `[arXiv 预印本]` (`2611.14025`) | 边缘融 / Plan A 对比 | **已开源** | [P206](./01c_extended_cards_2025_2026_p201_plus.md#p206-hipfuse) |
| **P207** | **NUC-Net**（API 非均匀柱面网格应对近密远疏，49.9M / 56ms） | 2025-05-30 | `[期刊已录用]` **TCSVT 2025** (`2505.24634`, 缺 DOI 元) | 强纯 3D / 密度适应 | **已开源** | [P207](./01c_extended_cards_2025_2026_p201_plus.md#p207-nuc-net) |
| **P208** | **MFSeg**（群同态结合性 LFE+FCN 10 帧时序聚对，nuSc 81.3 / 82.5 TTA） | 2025-05-07 | `[顶会已录用]` **ICRA 2025** (`2505.04408`) | 时序 `T` / 纯 3D | 基于 Pointcept | [P208](./01c_extended_cards_2025_2026_p201_plus.md#p208-mfseg) |
| **P209** | **VINO**（Volt-B 94.3M + 无 Mask-token 交叉预测 + DINOv3 原型，纯3D nuSc 83.2/SK 75.2） | 2026-11-04 | `[arXiv 预印本]` (`2611.07176`) | 强纯 3D 预训标尺 | 项目页(待开源码) | [P209](./01c_extended_cards_2025_2026_p201_plus.md#p209-vino) |
| **P210** | **DOS**（仅可见点自蒸馏 + 1024 Zipf-Sinkhorn 长尾原型，nuSc 81.8/SK 73.5） | 2025-12-12 | `[顶会已录用]` **AAAI-26** (`2512.11465`) | 纯 3D SSL / 长尾 | 暂未公开仓库 | [P210](./01c_extended_cards_2025_2026_p201_plus.md#p210-dos) |
| **P211** | **Invaria**（下一分辨率预测防降采样崩塌；证 PTv3 从 80.4 跌至 26.4 与 <5% 密度极限） | 2026-05-15 | `[顶会已录用]` **NeurIPS 2026** (`2605.15923`) | 密度异构 / 视觉空白 | 项目页(待开源码) | [P211](./01c_extended_cards_2025_2026_p201_plus.md#p211-invaria) |
| **P212** | **Lacuna (What Remains and What Is Missing)**（去 mask-token 位置泄密部分观测） | 2026-11-27 | `[arXiv 预印本]` (`2611.37348`) | 部分视野 / 零泄漏 | 暂未公开仓库 | [P212](./01c_extended_cards_2025_2026_p201_plus.md#p212-lacuna-what-remains-and-what-is-missing) |
| **P213** | **PAGER**（揭露 D-DITR 局部仅 `1.70 mIoU`；1.3M 无标适配器部分→全球对齐恢复至 74.14） | 2026-10-01 | `[arXiv 预印本]` (`2610.01589`) | 局部观察 / HET 跨域 | 承诺录用发布代码 | [P213](./01c_extended_cards_2025_2026_p201_plus.md#p213-pager) |
| **P214** | **SourceOnlyWeather**（循环填充局部 KNN 边界适配器+结构感知点丢弃跨天气） | 2025-11-03 | `[顶会已录用]` **ICRA 2026** (`2511.01250`) | 恶劣天气 `HET/M` | 暂未公开仓库 | [P214](./01c_extended_cards_2025_2026_p201_plus.md#p214-sourceonlyweather-geometry-aware-point-drop) |
| **P215** | **HilDA**（多层 DINOv2 蒸馏 + 条件扩散被遮重建；nuSc LP 60.06, SemSTF 59.49） | 2026-06-18 | `[顶会已录用]` **ECCV 2026** (`2606.20189`) | `STAGE2-DIST` / 缺失 | 训练源码已公开，作者权重待发布 | [P215](./01c_extended_cards_2025_2026_p201_plus.md#p215-hilda) |
| **P216** | **DevilDetails**（柱面量化 + 精密点-像素 PPM + 异步帧大幅提分，LP 45.2） | 2025-01-16 | `[顶会已录用]` **ACCV 2024** (`2501.09485`) | I2L 量化 / 采样对齐 | 暂未公开仓库 | [P216](./01c_extended_cards_2025_2026_p201_plus.md#p216-the-devil-is-in-the-details-i2l-remedies) |
| **P217** | **CoHiD**（双曲 Poincaré 球 + 教师置信度衰减 I2L 蒸馏，nuSc 1% 65.74 / LP 60.07） | 2026-11-26 | `[arXiv 预印本]` (`2611.38061`, Sub. ICRA'27) | `STAGE2-DIST` / UDA | 暂未公开仓库 | [P217](./01c_extended_cards_2025_2026_p201_plus.md#p217-cohid) |
| **P218** | **SuperFlow++**（时序流 D2S 致密→稀疏对齐蒸馏，nuSc LP 49.78） | 2025-03-25 | `[arXiv 预印本]` (`2503.19912`, TPAMI 稿) | 时序预训蒸馏 | **生态已开源** (`SuperFlow`) | [P218](./01c_extended_cards_2025_2026_p201_plus.md#p218-superflow) |
| **P219** | **CodebookKD**（离散码本留 12.5% 教师码桥梁对齐结构异构模态） | 2026-09-29 | `[顶会已录用]` **NeurIPS 2026** (`2609.37243`) | 异构空间非硬对齐 KD | 暂未公开仓库 | [P219](./01c_extended_cards_2025_2026_p201_plus.md#p219-codebookkd) |
| **P220** | **RePL**（双阶伪标签误差定位 $\kappa=0.4$ + 掩码重构精炼，cone +7.86） | 2026-04-08 | `[顶会已录用]` **ECCV 2026** (`2604.06825`) | 蒸馏教师伪标过滤 | 暂未公开仓库 | [P220](./01c_extended_cards_2025_2026_p201_plus.md#p220-repl) |
| **P221** | **Vernata**（Sonata + 稀疏增强 + Sinkhorn 记忆库 + DINOv2，Waymo LP +8.4） | 2026-08-07 | `[顶会已录用]` **IROS 2026** (`2608.06919`) | 室外 SSL / 数据量界 | **已开源** | [P221](./01c_extended_cards_2025_2026_p201_plus.md#p221-vernata) |
| **P222** | **Casper3D**（变分贝叶斯反演多视角 2D 特征含高斯方差，`14.4 ms / 150 MB`） | 2026-06-19 | `[arXiv 预印本]` (`2606.21292`) | 多视角方差置信汇聚 | 暂未公开仓库 | [P222](./01c_extended_cards_2025_2026_p201_plus.md#p222-casper3d-bayesian-inversion-of-2d-vfms) |
| **P223** | **AnchorUp**（古典插值为锚 + 标量残差超分，`0.167M / 16.21ms` 快 NAF 1.6×） | 2026-11-18 | `[顶会已录用]` **WACV 2027** (`2611.24296`) | **冻结 VFM 可用** | **已开源** | [P223](./01c_extended_cards_2025_2026_p201_plus.md#p223-anchorup) |
| **P224** | **UnsupSeg_Bias**（零参 `LayerNorm` 消偏 DINOv3 通道漂移，Cityscapes `+15.34/+15.75`） | 2026-05-28 | `[顶会已录用]` **ECCV 2026** (`2605.29691`) | **冻结 VFM 可用** | **已开源** | [P224](./01c_extended_cards_2025_2026_p201_plus.md#p224-unsupseg_bias-layernorm-bias-removal) |
| **P225** | **GramLoop**（免训练末层 Gram 漂移门控局窗回路重播，`+0.165`，代价 `1.96×`） | 2026-08-29 | `[arXiv 预印本]` (`2608.29113`) | **冻结 VFM 免训(高耗)** | 作者仓已公开源码 | [P225](./01c_extended_cards_2025_2026_p201_plus.md#p225-gramloop) |
| **P226** | **LFR**（选相关性最低互补深层重组进末层释出 3D 几何，`KITTI AbsRel 0.046->0.043`） | 2026-04-29 | `[arXiv 预印本]` (`2604.26454`) | **冻结 VFM 选层重组** | 暂未公开仓库 | [P226](./01c_extended_cards_2025_2026_p201_plus.md#p226-lfr-last-layer-centric-feature-recombination) |
| **P227** | **Dino U-Net**（双支可变形适配器 `0.2–0.5M` + FAPM 需密集 2D 分割端到端训） | 2025-08-28 | `[顶会已录用]` **MICCAI 2026** (`2508.20909`) | 需 2D 督微参适配 | **已开源** | [P227](./01c_extended_cards_2025_2026_p201_plus.md#p227-dino-u-net) |
| **P228** | **ALiBi-Dv2**（证 DINOv3-S+ 噪声坐标泄露 `0.98 > v2 0.89`，微调 ALiBi 至 `-0.85`） | 2026-03-17 | `[arXiv 预印本]` (`2603.16840`) | 需微调 ViT / 机制诊断 | **已开源 (MIT)** | [P228](./01c_extended_cards_2025_2026_p201_plus.md#p228-alibi-dv2-what-dino-saw) |
| **P229** | **Active Spatial Guidance (ASG)**（删 PE 加行列坐标损失从零重训 DINOv3） | 2026-07-01 | `[arXiv 预印本]` (`2607.00580`) | 需从零重训 ViT | **已开源** | [P229](./01c_extended_cards_2025_2026_p201_plus.md#p229-active-spatial-guidance-asg) |
| **P230** | **dinov3.seg**（全局+局部文本对齐与 LGA，OVSS 五集均值 `50.44`，需图文训练） | 2026-03-19 | `[arXiv 预印本]` (`2603.19531`) | 需图文监督 | 暂未公开仓库 | [P230](./01c_extended_cards_2025_2026_p201_plus.md#p230-dinov3seg) |
| **P231** | **dino.txt**（冻结 DINOv2 + LiT 文本对齐 + 池化头，`CC12M` 训练 `+2.1 ADE`） | 2024-12-20 | `[arXiv 预印本]` (`2412.16334`) | 需大规模图文训练 | DINOv2 官方仓有推理与权重 | [P231](./01c_extended_cards_2025_2026_p201_plus.md#p231-dinotxt-dinov2-meets-text) |
| **P232** | **UniD-Shift**（`F=S+R` 共享-私有分解 + Gram/正交对齐，重型 `359.8M/240ms`） | 2026-05-08 | `[arXiv 预印本]` (`2605.07356`) | **Plan C CBC 撞车审计** | **已开源** | [P232](./01c_extended_cards_2025_2026_p201_plus.md#p232-unid-shift) |
| **P233** | **CableMoE**（引 DITR/PTv3，均值+残差+两倍害罚，证自由点门 `-1.032` 反负） | 2026-11-23 | `[arXiv 预印本]` (`2611.30859`, Sub. TPEC'27) | **Plan C MoFe 核心撞车** | 暂未公开仓库 | [P233](./01c_extended_cards_2025_2026_p201_plus.md#p233-cablemoe) |
| **P234** | **FuseAdapt**（私有 `Q/V` LoRA + 路由 FFN + EMA 缺模态潜预测 `PMM`，`52.89 > 43.67`） | 2026-10-15 | `[顶会已录用]` **NeurIPS 2026** (`2610.21779`) | 缺模态对比 Dropout | 作者页有论文，未核实代码及权重 | [P234](./01c_extended_cards_2025_2026_p201_plus.md#p234-fuseadapt) |
| **P235** | **MWAM**（基于频域响应指标 `FRM` 抑制强模态懒惰、`K_{m_i}` 动态赋权） | 2026-02-26 | `[arXiv 预印本]` (`2602.22644`) | `Plan B` 模态梯衡 | **已开源** | [P235](./01c_extended_cards_2025_2026_p201_plus.md#p235-mwam-modality-wise-adaptive-modulation) |
| **P236** | **MoE3D**（6.81B LMM 交错 `[1,3,6]` 位置 `Top-K=1` 稀疏 MoE 零增 FLOPs） | 2025-11-27 | `[arXiv 预印本]` (`2511.22103`) | 专家排布结构启示 | 暂未公开仓库 | [P236](./01c_extended_cards_2025_2026_p201_plus.md#p236-moe3d) |
| **P237** | **TriLICT**（Ouster 四通雷达图+RGB，夜间 `+21.4/+23.2` vs 晴天白天微跌 `-0.2`） | 2026-11-28 | `[arXiv 预印本]` (`2611.38897`) | 互补价值触发铁证 | **已开源** | [P237](./01c_extended_cards_2025_2026_p201_plus.md#p237-trilict) |
| **P238** | **RAHF-Net**（激光辅 2D 分割按物理距离软调制；对称启发 3D 近密远疏门） | 2026-10-18 | `[arXiv 预印本]` (`2610.25400`) | 近密远疏物理门控 | 暂未公开仓库 | [P238](./01c_extended_cards_2025_2026_p201_plus.md#p238-rahf-net) |
| **P239** | **Contextual Range-View**（CAP/CWAP 解决多对一投影最近点深度吞噬动态小目标） | 2026-01-26 | `[arXiv 预印本]` (`2601.18301`) | 投影冲突 / 中心选择 | **已开源** | [P239](./01c_extended_cards_2025_2026_p201_plus.md#p239-contextual-range-view-projection-cap--cwap) |
| **P240** | **EmbedAnythingAV**（1700h AV 全模态检索，验证可变模态归一化集合加权） | 2026-11-25 | `[arXiv 预印本]` (`2611.35159`) | 变模态集合融合参照 | 项目页与数据集 | [P240](./01c_extended_cards_2025_2026_p201_plus.md#p240-embedanythingav) |
| **P241** | **LIDO**（特征空间双头异常检测 `38ms/0.6GB`, STU `95.05 AUROC`） | 2026-04-26 | `[顶会已录用]` **CVPR 2026** (`2604.23604`) | 视觉 OOD 异常拒配 | **已开源** | [P241](./01c_extended_cards_2025_2026_p201_plus.md#p241-lido) |
| **P242** | **LOSC**（增广跳变 `ignore` 过滤与跨帧时序巩固 2D→3D 标签，nuSc `48.0` OV） | 2025-07-10 | `[顶会已录用]` **3DV 2026 Oral** (`2507.07605`) | 视觉蒸馏去噪过滤 | **已开源** | [P242](./01c_extended_cards_2025_2026_p201_plus.md#p242-losc) |
| **P243** | **GeoGuide**（联合 3D 结构差异与 2D 视觉差异算 MLP 置信加权池化，1×A6000） | 2026-03-27 | `[顶会已录用]` **CVPR 2026** (`2603.26260`) | 双模结构-视觉差门 | 暂未公开仓库 | [P243](./01c_extended_cards_2025_2026_p201_plus.md#p243-geoguide) |
| **P244** | **Cyclops**（4 步扩散激光生RGB；夜暗 `+33.3` 但**晴白反杀 `-11.0 pp` 幻觉失真**） | 2026-08-17 | `[顶会已录用]` **CoRL 2026** (`2608.16264`) | 禁用扩散假图防线 | **已开源** | [P244](./01c_extended_cards_2025_2026_p201_plus.md#p244-cyclops) |
| **P245** | **RangeSAM**（SAM2 `Hiera-tiny 63.3M` 套距图仅 61.5，Cityscapes 预训反跌 `59.7`） | 2025-09-19 | `[arXiv 预印本]` (`2509.15886`) | 2D VFM 禁当 3D 主干 | 暂未公开仓库 | [P245](./01c_extended_cards_2025_2026_p201_plus.md#p245-rangesam) |
| **P246** | **JOPP-3D**（全景切平面透视分解无重训协同开放分割，去畸变） | 2026-03-06 | `[顶会已录用]` **WACV 2027** (`2603.06168`) | `HET` 畸变广角切分 | 暂未公开仓库 | [P246](./01c_extended_cards_2025_2026_p201_plus.md#p246-jopp-3d) |
| **P247** | **Mosaic3D**（5.6M 3D 掩码-文本预训单阶段纯 3D 推理，ScanNet20 `68.1`） | 2025-02-04 | `[arXiv 预印本]` (`2502.02548`) | 推理脱图预训范式 | 项目页(待开源码) | [P247](./01c_extended_cards_2025_2026_p201_plus.md#p247-mosaic3d) |
| **P248** | **Polis**（`LitePT-L` 无 DINOv2 `SIGReg` 城市自监督，精细建筑立面仍弱于 `Utonia`） | 2026-08-29 | `[arXiv 预印本]` (`2608.29426`) | 城市 3D 边界 / SIGReg | 暂未公开仓库 | [P248](./01c_extended_cards_2025_2026_p201_plus.md#p248-polis) |
