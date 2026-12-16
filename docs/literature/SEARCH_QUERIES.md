# 检索词与入口 v2.2

## 0. 三路召回契约

每批必须同时执行三类检索；缺任一类视为覆盖不完整，需在 notes 说明。

| 路线 | 检索对象 | 目的 | 典型式 |
|---|---|---|---|
| **T 任务召回** | 任务词 × 3D/点云 | 直接相关论文 | `("point cloud" OR LiDAR) AND ("semantic segmentation" OR "3D scene parsing")` |
| **M 机制召回** | 方法机制词，弱耦合 3D | 找到题目里没有任务词的方法论文 | `("native point convolution" OR "local geometry" OR "feature enhancement" OR "dynamic fusion" OR "gating" OR "uncertainty" OR "distillation" OR "alignment") AND ("3D" OR "point" OR "segmentation")` |
| **S 开放语义筛选** | 不预设机制词的问题式检索 + 目录全量枚举 | 发现新问题/新网络/基础模型 | `("missing modality" OR "negative transfer" OR "modality conflict" OR "reliability" OR "calibration") AND (segmentation OR fusion OR perception)`；以及"正式目录全量题名 + 语义判读" |

**门控禁令**：不得只用 `point cloud / LiDAR / segmentation / fusion` 做唯一门控。`PointCNN++: Performant Convolution on Native Points`、`VaViT: Vanilla ViT for Automotive Point Cloud Segmentation`（含任务词）与 `DeepAlign: Mitigating Modality Conflict…`（无任务词）都必须能被至少一条路线召回。

## 1. 方向与主题词

| 方向 | 英文检索词（可交叉组合） |
|---|---|
| 基础任务 | point cloud semantic segmentation; LiDAR semantic segmentation; 3D scene parsing; point-wise classification; per-point prediction |
| 图像点云融合 | LiDAR-camera fusion; image-point cloud fusion; 2D-3D fusion; RGB-LiDAR; image-assisted point cloud segmentation; point painting |
| 图像分支 | vision foundation model; DINOv2; DINOv3; dense visual feature; feature adaptation; multiscale visual feature; feature upsampling; image encoder |
| 点云主干 | point transformer; point convolution; sparse convolution; point cloud backbone; serialization; point cloud foundation model; native point convolution |
| 局部几何 | local geometry; relative position encoding; density-aware aggregation; neighborhood modeling; geometric equivariance; boundary-aware |
| 融合结构 | cross-attention; gated fusion; residual fusion; adaptive fusion; bidirectional interaction; modality complementarity; conflict-aware |
| 可靠对应 | cross-modal correspondence; geometric misalignment; calibration error; point-patch matching; deformable sampling; occlusion-aware |
| 质量与冲突 | modality reliability; uncertainty-aware; modality quality; negative transfer; modality imbalance; gradient conflict; corruption robustness |
| 缺失 | missing modality; incomplete multimodal; camera dropout; missing view; field of view; feature completion; modality hallucination; condition dropout |
| 泛化 | domain generalization; domain adaptation; cross-dataset; cross-sensor; adverse weather; nighttime |
| 难点 | long-range perception; sparse point cloud; small object; boundary-aware; class imbalance; rare classes |
| 训练与效率 | cross-modal distillation; multimodal pretraining; self-supervised; mixture of experts; lightweight; real-time; test-time adaptation/training |
| 频率 | frequency-aware; spectral fusion; frequency decomposition; wavelet; high-frequency detail |
| 生成/扩散 | diffusion segmentation; conditional generation; latent generation; evidential |
| 关联任务 | 3D object detection; semantic scene completion; occupancy prediction; RGB-D segmentation; optical-DSM fusion; missing-modality medical segmentation; panoptic segmentation |

## 2. 查询族

- **Q-TASK**：无预设机制的任务检索（point cloud semantic segmentation / LiDAR semantic segmentation / 3D scene parsing；再查 2D-3D / RGB-LiDAR / image-assisted）。
- **Q-MECH**：机制检索。原生点卷积、局部几何、特征增强、动态/门控融合、注意力、蒸馏、对齐、不确定性、频域、序列化、MoE、扩散、Mamba、基础模型适配。
- **Q-OPEN**：不限制发表渠道的问题式检索；相邻任务（detection / occupancy / RGB-D / medical multimodal / remote sensing）仅作迁移分流。
- **Q-IMAGE / Q-POINT / Q-FUSION / Q-MISSING**：分别为图像分支、点云分支、融合结构、缺失与鲁棒性的定向扩展。
- **Q-VENUE**：渠道全称/正式目录 + 年份 + 宽泛任务词；目录页按段补扫，记录范围。
- **Q-CITE**：种子论文的参考文献、被引、同团队工作、代码项目关联论文；记录种子与方向。
- **Q-CN**：中文数据库；用中文与英文摘要词检索。无授权时整段标 NOT_ACCESSED。

## 3. 各平台语法与注意事项

| 平台 | 语法要点 | 已知问题 |
|---|---|---|
| OpenAlex | `filter=field:value,...`；`title_and_abstract.search:` 支持 `AND/OR`，但括号与短语组合可能被弱化；`per-page` 上限 200 | 无 key 有共享日额度；会议收录常滞后于官方目录 |
| Crossref | `filter=from-pub-date:…,until-pub-date:…`；`rows` 上限 1000；多个 `doi:` 过滤为 OR | Elsevier 摘要通常为空；early access 页码为 `1-1` |
| arXiv API | `search_query=all:"…" AND all:"…"`；按 `submittedDate` 排序 | `OR` 易被弱化，需拆成多次查询 |
| CVF Open Access | 目录 `/<VENUE><YEAR>?day=all`；论文页含摘要；PDF 在 `/content/<VENUE><YEAR>/papers/` | 无 DOI；会议年份与 IEEE 卷号可能不同 |
| Semantic Scholar | Graph API `paper/search` | 无 key 常 429，需降级 |
| DBLP | `search/publ/api?...&format=json` | 偶发返回非 JSON，需重试或降级 |

## 4. 检索式登记要求

每次请求写入 `query_log.csv`，包含：平台、**实际查询式原文**、过滤条件、时间窗、页码/游标、可见条数、平台报告总数、状态、错误原文。notes.md 的查询表由 query_log 汇总，两者不得矛盾。

搜索结果为零不意味着领域没有论文；被限流/拒绝访问要记为 FAIL/BLOCKED，不得记为无命中。
