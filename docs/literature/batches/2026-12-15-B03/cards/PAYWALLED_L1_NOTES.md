# [B03 受限全文论文 L1 核验汇总笔记] — 严格遵循 `ACCESS_POLICY.md`，拒绝以摘要代精读

以下 6 篇用户点名重点关注或 B01/B02 遗留的 2026 年高质量期刊/会议论文，在 B03 中均已逐一通过 **Crossref API（M2 元数据核验）**、**arXiv API（核查是否存在合法 OA 预印本）** 与 **公开摘要检索** 进行了合法访问核查。由于出版商付费墙（Elsevier / IEEE / AAAI Anubis Proof-of-Work 反爬机制）且目前无合法公开预印本，**全部诚实标定为 `FT_UNAVAILABLE` / `L1`**，绝不编造内部公式、网络维度或表格数字。其中多篇与本硕士论文高度直接相关，已列入 `BACKLOG.csv` 待用户通过高校图书馆合法下载 PDF 后补充 L3 精读。

---

## 1. [26-F04] IncomSeg — Incomplete multi-modal 3D semantic segmentation for robust autonomous driving
- **正式出处与核验状态**：Xin Ma 等 / **Expert Systems with Applications (ESWA)**, Vol. 324, 132891, 2026 / DOI: `10.1016/j.eswa.2026.132891`（Crossref M2 核验通过） / arXiv: 无公开预印本 / `P-FORMAL / M2 / L1 / C0` / `FT_UNAVAILABLE`。
- **公开摘要核实内容**：直指自动驾驶不完整多模态 3D 语义分割（缺失相机、视场外点），提出跨模态对齐矩阵、缺失图像特征补全以及面向视场外点的伪视觉特征生成；作者声明将公开代码，实际仓库可用性尚未定位。
- **与本项目关系与重叠预警**：与本项目 `EXP-L1`（缺失相机）、`EXP-D0`（视场外盲区）及 `RobustSeg` 缺失原型补全路线**直接重叠**！在正式主张“缺失/盲区伪视觉特征补全”创新前，**必须先通过校园网获取该文 PDF 核查细节**。

## 2. [26-F05] TransSeg — 3-D Semantic Segmentation Based on 2D–3D Trans-Modal Fusion for Autonomous Driving
- **正式出处与核验状态**：**IEEE Transactions on Industrial Informatics (TII)**, 2026 / **DOI: `10.1109/tii.2026.3680762`**（**[B03 Crossref 期刊回补成功补齐 DOI！]** 对应 IEEE 文档 `11489053`） / arXiv: 无公开预印本 / `P-FORMAL / M2 / L1 / C0` / `FT_UNAVAILABLE`。
- **公开摘要核实内容**：结合 2D-3D 跨模态融合与知识蒸馏；公开摘要报告在 SemanticKITTI 达 `70.9`、nuScenes 达 `80.4`（注：具体划分/TTA/推理是否需图像因无全文暂无法核验，不可直接混比）。
- **与本项目关系**：若为纯点推理（类似 2DPASS/IPFP），其 `80.4 / 70.9` 略逊于 CVPR 2026 的 `IPFP`（`81.4 / 71.1`）；若为双模态推理则低于 `DITR`（`83.1/84.2`）。已记录至 `patches.md` 补齐 DOI，优先级低于 `PatchFusion` 与 `IncomSeg`。

## 3. [26-P04] MFINet — Multi-view Fusion and 2D–3D Interaction Enhancement for Real-Time LiDAR Semantic Segmentation
- **正式出处与核验状态**：Nan Ma 等 / **AAAI 2026** (Vol. 40, No. 10) / DOI: `10.1609/aaai.v40i10.37723` / 官方页：`https://ojs.aaai.org/index.php/AAAI/article/view/37723`（受 Anubis Proof-of-Work 门控阻断，严格按规范不绕过） / 代码线索：`https://github.com/anonymous-ai26/MFINet`（5★，无 License，匿名审稿遗留仓库状态） / `P-FORMAL / M1 / L1 / C1` / `FT_UNAVAILABLE`。
- **公开摘要核实内容**：针对**纯 LiDAR 点云内部多视图表示（如 Range/BEV/Voxel 2D-3D 交互）**而非独立 RGB 相机融合，主打实时效率与多视图信息互补。
- **与本项目关系**：属点云分支多视图表示交互参考（类似 `FLARES` 与 `UniSeg` 纯点部分），因 AAAI 原文受限且代码仓库为低星匿名遗留，当前优先级低于开源完整且指标更强的 `LitePT` 与 `PointCNN++`。

## 4. [26-P07] MSCD — Multi-step conditional diffusion for cross-view LiDAR point cloud semantic segmentation
- **正式出处与核验状态**：**Pattern Recognition (PR)**, Vol. 180, 114162, 2026 / **DOI: `10.1016/j.patcog.2026.114162`**（**[B03 Crossref PR 期刊检索成功召回并补齐 `RECALL_TEST_SET` 的 `RC20` 及正式 DOI！]**） / `P-FORMAL / M2 / L1 / C0` / `FT_UNAVAILABLE`。
- **公开摘要核实内容**：针对距离图投影信息损失，提出多步条件扩散与双向跨视图 Token 路由以改善纯 LiDAR 点云语义分割。
- **与本项目关系**：扩散迭代通常带来推理延迟代价，且面向纯点跨视图（非 RGB 融合）；当前保留为点云多视图对比备选。

## 5. [TMP-2026-12-15-B02-0035] Evidential Cross-Modal Latent Generation for Reliable 3D Semantic Segmentation
- **正式出处与核验状态**：Wenhao Dou 等 / **IEEE TCSVT**, 2026（源自 B02 检索记录）/ arXiv: 检索未见公开预印本 / `P-FORMAL / M1 / L1 / C0` / `FT_UNAVAILABLE`。
- **公开摘要核实内容**：利用证据深度学习（Evidential Deep Learning）与跨模态潜空间生成，对缺失或退化的跨模态特征进行可靠性评估与生成补全。
- **与本项目关系**：与 `UP-Fuse`（不确定性门控）和 `IncomSeg`/`RobustSeg`（缺失特征补全）同属 **R05/R06 不确定性与模态缺失赛道**；若校园网可下载全文，应重点核查其证据不确定性公式及是否产生额外生成延迟。

## 6. [TMP-2026-12-15-B02-0036] BCAFNet — Bidirectional Cross-Modal Attention Fusion Network
- **正式出处与核验状态**：Huchen Li 等（武汉大学） / **IEEE TGRS**, 2026（源自 B02 检索记录）/ arXiv: 检索未见公开预印本 / `P-FORMAL / M1 / L1 / C0` / `FT_UNAVAILABLE`。
- **公开摘要核实内容**：面向遥感/测绘多模态点云-影像分割的双向跨模态注意力融合网络，强调图像与点云之间的双向交互而非单向注入。
- **与本项目关系**：与本项目 `Phase 4 L2` 已实测的 `P-Asym`（双向）vs `P-Oneway`（单向，差异仅 `+0.15 pp` 且无额外抗退化优势）高度呼应！提示我们在评估双向交叉注意力时，必须结合具体任务场景（航测遥感正射影像 vs 车载斜视稀疏 LiDAR）检验其性价比，待获取全文后核对数据集与效率。
