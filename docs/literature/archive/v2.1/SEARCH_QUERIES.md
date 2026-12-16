# 检索词与入口

| 方向 | 英文检索词（可交叉组合） |
|---|---|
| 基础任务 | point cloud semantic segmentation; LiDAR semantic segmentation; 3D scene parsing; point-wise classification |
| 图像点云融合 | LiDAR-camera fusion; image-point cloud fusion; 2D-3D fusion; RGB-LiDAR; image-assisted point cloud segmentation |
| 图像分支 | vision foundation model; DINOv2; DINOv3; dense visual feature; feature adaptation; multiscale visual feature; feature upsampling |
| 点云主干 | point transformer; point convolution; sparse convolution; point cloud backbone; serialization; point cloud foundation model |
| 局部几何 | local geometry; relative position encoding; density-aware aggregation; neighborhood modeling; geometric equivariance |
| 融合结构 | cross-attention; gated fusion; residual fusion; adaptive fusion; bidirectional interaction; modality complementarity |
| 可靠对应 | cross-modal correspondence; geometric misalignment; calibration error; point-patch matching; deformable sampling; occlusion-aware |
| 质量与冲突 | modality reliability; uncertainty-aware; modality quality; negative transfer; modality imbalance; gradient conflict; corruption robustness |
| 缺失 | missing modality; incomplete multimodal; camera dropout; missing view; field of view; feature completion; modality hallucination |
| 泛化 | domain generalization; domain adaptation; cross-dataset; cross-sensor; adverse weather; nighttime |
| 难点 | long-range perception; sparse point cloud; small object; boundary-aware; class imbalance; rare classes |
| 训练与效率 | cross-modal distillation; multimodal pretraining; self-supervised; mixture of experts; lightweight; real-time |
| 频率 | frequency-aware; spectral fusion; frequency decomposition; wavelet; high-frequency detail |
| 关联任务 | 3D object detection; semantic scene completion; occupancy prediction; RGB-D segmentation; optical-DSM fusion; missing-modality medical segmentation |

示例检索式（按平台支持的语法调整）：

```text
("point cloud" OR LiDAR) AND "semantic segmentation" AND (camera OR RGB OR image OR multimodal)
("point cloud" OR LiDAR) AND (segmentation OR "scene understanding") AND (backbone OR transformer OR convolution OR "foundation model")
("missing modality" OR "modality reliability" OR misalignment OR "negative transfer") AND (fusion OR segmentation)
("LiDAR" OR "point cloud") AND ("domain generalization" OR "adverse weather" OR "cross-sensor") AND segmentation
```

不要要求所有关键词同时出现在标题；先按任务检索，再按问题检索。按正式出版记录核查，不单凭搜索引擎发布日期。每次调研需登记实际查过的渠道、查询语句、年份范围和未覆盖渠道。搜索结果为零并不意味着领域没有论文。

### 3.1 检索入口

| 平台 | URL | 用途 |
|---|---|---|
| CVF Open Access | https://openaccess.thecvf.com/ | CVPR、ICCV、WACV 正式论文 |
| ECVA | https://www.ecva.net/papers.php | ECCV |
| OpenReview | https://openreview.net/ | ICLR、NeurIPS、投稿及决定 |
| PMLR | https://proceedings.mlr.press/ | ICML、CoRL 等会议录 |
| NeurIPS Proceedings | https://proceedings.neurips.cc/ | NeurIPS |
| AAAI Proceedings | https://ojs.aaai.org/ | AAAI |
| IEEE Xplore | https://ieeexplore.ieee.org/ | IEEE 期刊与会议 |
| ScienceDirect | https://www.sciencedirect.com/ | Elsevier 期刊 |
| Springer Nature Link | https://link.springer.com/ | Springer 期刊会议 |
| ACM DL | https://dl.acm.org/ | ACM 会议与期刊 |
| Wiley | https://onlinelibrary.wiley.com/ | Wiley 期刊 |
| ISPRS Annals | https://isprs-annals.copernicus.org/ | ISPRS 同行评审会议论文 |
| ISPRS Archives | https://isprs-archives.copernicus.org/ | ISPRS 会议论文，注意审稿类别 |
| RSS | https://roboticsconference.org/ | 机器人会议 |
| DBLP | https://dblp.org/ | 发表元数据核对 |
| Crossref | https://search.crossref.org/ | DOI 与出版信息 |
| OpenAlex | https://openalex.org/ | 扩展检索与引用网络 |
| Semantic Scholar | https://www.semanticscholar.org/ | 相关文献、引文 |
| Google Scholar | https://scholar.google.com/ | 综合检索 |
| arXiv | https://arxiv.org/ | 预印本与版本追踪 |
| GitHub | https://github.com/ | 作者代码、复现材料 |
| Web of Science | https://www.webofscience.com/ | 综合与引文（授权时） |
| Scopus | https://www.scopus.com/ | 综合与引文（授权时） |
| Engineering Village | https://www.engineeringvillage.com/ | Compendex 工程索引（授权时） |
| CNKI | https://www.cnki.net/ | 中文期刊、硕博学位论文 |
| 万方 | https://www.wanfangdata.com.cn/ | 中文期刊、学位论文 |
| 维普 | https://www.cqvip.com/ | 中文期刊 |

## 查询族（每次记录实际查询式而非只写族名）

- Q-TASK: 无预设机制的任务检索，分别检索 point cloud semantic segmentation / LiDAR semantic segmentation / 3D scene parsing；再检索 2D-3D / RGB-LiDAR / image-assisted 等融合词。
- Q-IMAGE: dense visual features, image semantic segmentation, feature upsampling, vision foundation model, depth estimation；与 3D 或任务词交叉。
- Q-POINT: point transformer, point convolution, sparse convolution, local geometry, density-aware, point cloud foundation model。
- Q-FUSION: cross-modal interaction, alignment, complementarity, reliability, missing modality, negative transfer；与不同任务词交叉。
- Q-OPEN: 不限制发表渠道的任务级搜索；相邻任务 detection / occupancy / RGB-D / medical multimodal / remote sensing 仅作迁移分流。
- Q-CN: 点云语义分割、激光雷达语义分割、图像点云融合、跨模态对齐、多传感器融合、模态缺失、局部几何、视觉基础模型、恶劣天气；用中文数据库检索中文与英文摘要。
- Q-CITE: 已有种子论文的参考文献、被引、同研究团队工作、代码项目关联论文；记录种子与方向。
- Q-VENUE: 渠道全称/正式会议录 + 年份 + 宽泛任务词；按可访问目录页段补扫，记录筛查到的范围。

同义词使用 OR，任务词与机制词使用 AND，避免把所有机制同时设为必要条件。分开查正式记录与预印本。查询失败降级至其他来源；不以搜索结果截断为穷尽。
