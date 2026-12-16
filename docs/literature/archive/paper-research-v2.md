# 图像与点云协同语义分割：文献调研总档案

> 版本：v2.0 ｜ 初建：2026-12-15 ｜ 本次修订：2026-12-15 ｜ 建议存放：`docs/literature/LITERATURE_SURVEY.md`
>
> 用途：长期文献索引、研究问题追踪、基线选择、网络改进与实验规划。本文不是论文正文，也不是 Agent Skill；目前保持独立 Markdown，兼顾人类阅读与 Agent 执行；规则稳定后再提炼 Skill。原 v1 文献记录保留，本次未逐篇重新验证出版记录。

## 1. 研究目标与收录范围

硕士论文暂定题目：《融合视觉与激光点云信息的协同语义分割方法研究》。以三维点云逐点语义分割为核心任务，RGB 图像为辅助模态。nuScenes 为第一轮实验验证数据集，后续会使用其他数据集进行方法验证。

**研究范围开放，不将开题时提出的问题或 DITR 结构作为不可变约束。** 允许分别改进图像分支、点云分支、融合分支，也允许重新设计整体网络。优先寻找有明确问题、可验证机制与实验依据的工作，而非只寻找论文中宣称的创新。

| 编号 | 研究方向 | 重点问题 |
|---|---|---|
| R01 | 图像分支 | 视觉基础模型、密集特征、细节保留、尺度适应、预训练与微调 |
| R02 | 点云分支 | 局部几何、点密度、远距离、小目标、边界、编码器与解码器 |
| R03 | 融合分支 | 融合位置、跨模态交互、互补信息、残差、频域融合、计算开销 |
| R04 | 跨模态对应 | 标定误差、遮挡、时间偏差、区域匹配、对应拒绝 |
| R05 | 模态质量 | 局部退化、质量评估、不确定性、负迁移、模态冲突 |
| R06 | 模态缺失 | 部分/全部相机缺失、视场外点云、特征补全、独立点云路径 |
| R07 | 泛化 | 跨数据集、跨传感器、天气、不同相机数量与视场 |
| R08 | 训练与效率 | 多模态预训练、蒸馏、自监督、MoE、轻量化、实时性 |

### 1.1 任务关系分类（与发表质量独立）

- **A：直接对比候选。** RGB+LiDAR → 逐点语义标签，或纯点云 → 逐点语义标签。还须确认监督方式、数据集与推理输入一致，才可进行数值对比。
- **B：可迁移方法。** 视觉/点云基础模型、多模态训练后纯点推理、少样本/开放词汇/域适应、RGB-D、三维检测、占据预测、场景补全、实例分割、医学/遥感分割等。可借鉴机制，不能直接混作同一排行榜。多模态训练后纯点推理若与对应纯点协议匹配，也可进入 A 类对照，但须单列训练资源。
- **C：支撑材料。** 数据集、评测协议、综述、标定与传感器分析。

### 1.2 三条检索主线与开放发现

- 图像分支：视觉特征质量、分辨率、密集表征、基础模型、特征上采样与适配。允许检索纯图像分割、深度估计等工作。
- 点云分支：点/体素/距离图表示、局部几何、全局上下文、编码器/解码器、训练和预训练。
- 融合分支：对应、选择、交互、互补、质量、缺失、模态冲突、监督与推理协议。
- 开放发现：不要求与 R01–R08 完全匹配；新增问题用 `R-new` 临时标注，月度回顾后决定是否创建正式标签。每轮安排不带既有模块关键词的任务级检索，防止只寻找支持已有设计的文献。
- 当前主任务仅将图像作为可能缺失的模态；点云缺失、其他传感器及跨任务工作可作迁移参考，不自动扩大当前实验边界。

## 2. 发表渠道与质量筛选

优先检索 2026 年，回溯 2025 年和关键历史基线；此后滚动覆盖新年份。期刊以首次正式在线发表日期和卷期年份分别登记；会议以正式会议录年份为准。预印本首次上传年份不能替代发表年份。

质量判断同时考虑领域认可度、同行评审、论文任务匹配度、方法证据、代码与实验可复核性。下列 P0/P1/P2 是**检索优先级，不是官方评级或投稿推荐**。CCF 参考[第七版官方发布说明（2026）](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml)，实际引用或成果认定时逐项核对正式目录及学校政策；本文不填未经逐条核实的等级、影响因子和分区。ECCV、3DV、RSS、IROS、ISPRS JPRS、Information Fusion 等不应因 CCF 非 A 或未收录而被排除。

### 2.1 国际会议监测清单

| 领域 | 简称 | 英文全称 | 优先级 | 重点 |
|---|---|---|---|---|
| 视觉 | CVPR | IEEE/CVF Conference on Computer Vision and Pattern Recognition | P0 | 2D/3D 主干与融合 |
| 视觉 | ICCV | IEEE/CVF International Conference on Computer Vision | P0 | 视觉与三维理解 |
| 视觉 | ECCV | European Conference on Computer Vision | P0 | 分割、表征、融合 |
| 三维视觉 | 3DV | International Conference on 3D Vision | P0 | 三维语义与几何 |
| 视觉 | WACV | IEEE/CVF Winter Conference on Applications of Computer Vision | P0 | 应用视觉、LiDAR |
| 视觉 | BMVC | British Machine Vision Conference | P1 | 视觉方法 |
| 视觉 | ACCV | Asian Conference on Computer Vision | P1 | 分割与三维视觉 |
| 模式识别 | ICPR | International Conference on Pattern Recognition | P1 | 模式识别与分割 |
| 图像 | ICIP | IEEE International Conference on Image Processing | P1 | 图像增强、融合 |
| 视觉 | PRCV | Chinese Conference on Pattern Recognition and Computer Vision | P2 | 补充检索 |
| 机器学习 | NeurIPS | Conference on Neural Information Processing Systems | P0 | 基础模型、训练 |
| 机器学习 | ICML | International Conference on Machine Learning | P0 | 表征、泛化 |
| 机器学习 | ICLR | International Conference on Learning Representations | P0 | 表征、网络结构 |
| 人工智能 | AAAI | AAAI Conference on Artificial Intelligence | P0 | 分割与多模态 |
| 人工智能 | IJCAI | International Joint Conference on Artificial Intelligence | P1 | 多模态学习 |
| 人工智能 | ECAI | European Conference on Artificial Intelligence | P2 | 通用学习方法 |
| 机器学习 | UAI | Conference on Uncertainty in Artificial Intelligence | P1 | 不确定性 |
| 机器学习 | AISTATS | International Conference on Artificial Intelligence and Statistics | P2 | 概率与学习 |
| 机器人 | ICRA | IEEE International Conference on Robotics and Automation | P0 | 传感器、SLAM、感知 |
| 机器人 | IROS | IEEE/RSJ International Conference on Intelligent Robots and Systems | P0 | 机器人感知、退化 |
| 机器人 | RSS | Robotics: Science and Systems | P0 | 前沿机器人方法 |
| 机器人 | CoRL | Conference on Robot Learning | P1 | 机器人表征与学习 |
| 自动驾驶 | IV | IEEE Intelligent Vehicles Symposium | P1 | 车载感知 |
| 交通 | ITSC | IEEE International Conference on Intelligent Transportation Systems | P1 | 道路场景、传感器 |
| 机器人 | FSR | Field and Service Robotics | P2 | 户外感知 |
| 机器人 | ISER | International Symposium on Experimental Robotics | P2 | 实验机器人 |
| 多媒体 | ACM MM | ACM International Conference on Multimedia | P0 | 跨模态交互 |
| 多媒体 | ICME | IEEE International Conference on Multimedia and Expo | P1 | 多模态特征 |
| 多媒体 | ICMR | ACM International Conference on Multimedia Retrieval | P2 | 跨模态匹配 |
| 多媒体 | MMM | International Conference on Multimedia Modeling | P2 | 多模态建模 |
| 信号处理 | ICASSP | IEEE International Conference on Acoustics, Speech and Signal Processing | P1 | 信号质量、频域 |
| 图形学 | SIGGRAPH | ACM SIGGRAPH Conference | P1 | 几何与三维表示 |
| 图形学 | SIGGRAPH Asia | ACM SIGGRAPH Asia | P1 | 三维表示 |
| 图形学 | Eurographics | Annual Conference of the European Association for Computer Graphics | P1 | 几何处理 |
| 图形学 | SGP | Symposium on Geometry Processing | P1 | 局部几何与结构 |
| 图形学 | GMP | Geometric Modeling and Processing | P2 | 几何计算 |
| 图形学 | SMI | Shape Modeling International | P2 | 形状理解 |
| 视觉计算 | CVM | Computational Visual Media Conference | P2 | 视觉与几何 |
| 可视化 | IEEE VIS | IEEE Visualization Conference | P2 | 三维数据分析 |
| 混合现实 | ISMAR | IEEE International Symposium on Mixed and Augmented Reality | P1 | RGB-D 与场景理解 |
| 遥感 | IGARSS | IEEE International Geoscience and Remote Sensing Symposium | P1 | LiDAR、遥感融合 |
| 测绘 | ISPRS Congress | ISPRS Congress | P1 | 摄影测量、点云 |
| 测绘 | ISPRS GSW | ISPRS Geospatial Week | P1 | 移动测量、城市点云 |
| 测绘 | ISPRS TC Symposia | ISPRS Technical Commission Symposia | P1 | 专题测绘、点云处理 |
| 医学影像 | MICCAI | International Conference on Medical Image Computing and Computer-Assisted Intervention | P2 | 模态缺失、分割借鉴 |

注：ICCV 与 ECCV 通常交替举办，2026 年应关注 ECCV；不能把旧年份论文误记为当年发表。会议 Workshop、主会、期刊展示分别登记。

### 2.2 国际期刊监测清单

| 领域 | 简称 | 英文全称 | 优先级 |
|---|---|---|---|
| 视觉 | TPAMI | IEEE Transactions on Pattern Analysis and Machine Intelligence | P0 |
| 视觉 | IJCV | International Journal of Computer Vision | P0 |
| 图像 | TIP | IEEE Transactions on Image Processing | P0 |
| 多媒体 | TMM | IEEE Transactions on Multimedia | P0 |
| 模式识别 | PR | Pattern Recognition | P0 |
| 视觉 | TCSVT | IEEE Transactions on Circuits and Systems for Video Technology | P1 |
| 视觉 | CVIU | Computer Vision and Image Understanding | P1 |
| 视觉 | MIR | Machine Intelligence Research | P1 |
| 视觉计算 | CVMJ | Computational Visual Media | P1 |
| 视觉 | IVC | Image and Vision Computing | P1 |
| 模式识别 | PRL | Pattern Recognition Letters | P1 |
| 视觉 | MVA | Machine Vision and Applications | P2 |
| 图像 | JVCIR | Journal of Visual Communication and Image Representation | P2 |
| 融合 | INFFUS | Information Fusion | P0 |
| 人工智能 | NMI | Nature Machine Intelligence | P1 |
| 机器学习 | TNNLS | IEEE Transactions on Neural Networks and Learning Systems | P0 |
| 机器学习 | JMLR | Journal of Machine Learning Research | P1 |
| 人工智能 | AI | Artificial Intelligence | P2 |
| 机器学习 | NN | Neural Networks | P1 |
| 控制 | TCYB | IEEE Transactions on Cybernetics | P1 |
| 人工智能 | INS | Information Sciences | P1 |
| 人工智能 | KBS | Knowledge-Based Systems | P1 |
| 人工智能 | ESWA | Expert Systems with Applications | P1 |
| 工程 AI | EAAI | Engineering Applications of Artificial Intelligence | P1 |
| 机器学习 | Neurocomputing | Neurocomputing | P1 |
| 人工智能 | TAI | IEEE Transactions on Artificial Intelligence | P2 |
| 模糊系统 | TFS | IEEE Transactions on Fuzzy Systems | P2 |
| 人工智能 | APIN | Applied Intelligence | P2 |
| 机器学习 | NCA | Neural Computing and Applications | P2 |
| 遥感测绘 | ISPRS JPRS | ISPRS Journal of Photogrammetry and Remote Sensing | P0 |
| 遥感 | TGRS | IEEE Transactions on Geoscience and Remote Sensing | P0 |
| 遥感 | RSE | Remote Sensing of Environment | P1 |
| 遥感 | JAG/IJAEOG | International Journal of Applied Earth Observation and Geoinformation | P0 |
| 遥感 | JSTARS | IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing | P1 |
| 遥感 | GRSL | IEEE Geoscience and Remote Sensing Letters | P1 |
| 遥感 | RS | Remote Sensing | P1 |
| 遥感 | IJRS | International Journal of Remote Sensing | P2 |
| 测绘 | PE&RS | Photogrammetric Engineering & Remote Sensing | P2 |
| 测绘 | PFG | PFG – Journal of Photogrammetry, Remote Sensing and Geoinformation Science | P2 |
| 测绘 | TPR | The Photogrammetric Record | P2 |
| 地理信息 | IJGIS | International Journal of Geographical Information Science | P2 |
| 地理信息 | GRS | GIScience & Remote Sensing | P1 |
| 机器人 | T-RO | IEEE Transactions on Robotics | P0 |
| 机器人 | IJRR | The International Journal of Robotics Research | P1 |
| 机器人 | RA-L | IEEE Robotics and Automation Letters | P0 |
| 交通 | T-ITS | IEEE Transactions on Intelligent Transportation Systems | P0 |
| 自动驾驶 | T-IV | IEEE Transactions on Intelligent Vehicles | P0 |
| 机器人 | Science Robotics | Science Robotics | P1 |
| 机器人 | JFR | Journal of Field Robotics | P1 |
| 机器人 | RAS | Robotics and Autonomous Systems | P1 |
| 自动化 | T-ASE | IEEE Transactions on Automation Science and Engineering | P1 |
| 工业信息 | TII | IEEE Transactions on Industrial Informatics | P1 |
| 机器人 | T-Mech | IEEE/ASME Transactions on Mechatronics | P2 |
| 机器人 | AuRo | Autonomous Robots | P2 |
| 交通 | IET ITS | IET Intelligent Transport Systems | P2 |
| 图形学 | TOG | ACM Transactions on Graphics | P1 |
| 图形学 | TVCG | IEEE Transactions on Visualization and Computer Graphics | P1 |
| 图形学 | CGF | Computer Graphics Forum | P1 |
| 几何 | CAGD | Computer Aided Geometric Design | P1 |
| 几何 | CAD | Computer-Aided Design | P2 |
| 图形学 | C&G | Computers & Graphics | P2 |
| 图形学 | GMOD | Graphical Models | P2 |
| 视觉 | TVC | The Visual Computer | P2 |
| 信号 | TSP | IEEE Transactions on Signal Processing | P1 |
| 信号 | SPL | IEEE Signal Processing Letters | P1 |
| 系统 | TSMC | IEEE Transactions on Systems, Man, and Cybernetics: Systems | P1 |
| 传感器 | TIM | IEEE Transactions on Instrumentation and Measurement | P1 |
| 传感器 | JSEN | IEEE Sensors Journal | P1 |
| 信号 | SP | Signal Processing | P1 |
| 图像 | SIIMS | SIAM Journal on Imaging Sciences | P2 |
| 图像 | SPIC | Signal Processing: Image Communication | P2 |
| 传感器 | Measurement | Measurement | P2 |
| 传感器 | Sensors | Sensors | P2 |
| 建筑 | AUTCON | Automation in Construction | P1 |
| 工程 | AEI | Advanced Engineering Informatics | P1 |
| 土木 | CACAIE | Computer-Aided Civil and Infrastructure Engineering | P1 |
| 城市 | CEUS | Computers, Environment and Urban Systems | P2 |
| 农业 | CEA | Computers and Electronics in Agriculture | P2 |
| 物联网 | IoTJ | IEEE Internet of Things Journal | P2 |
| 医学 | MedIA | Medical Image Analysis | P1 |
| 医学 | TMI | IEEE Transactions on Medical Imaging | P1 |
| 综合 | NC | Nature Communications | P2 |
| 综合 | SA | Science Advances | P2 |
| 综合 | Engineering | Engineering | P2 |

P2 并不代表低质量；例如医学、综合与图形学顶级发表渠道仅因与当前任务直接相关性较低而设置较低检索频率。Remote Sensing、Sensors 等按单篇证据判断，不与顶刊统一评级。

## 3. 检索关键词与执行方式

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

不要要求所有关键词同时出现在标题；先按任务检索，再按问题检索。2026 年按正式出版记录核查，不单凭搜索引擎发布日期。每次调研需登记实际查过的渠道、查询语句、年份范围和未覆盖渠道。搜索结果为零并不意味着领域没有论文。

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

### 3.2 可执行检索流程（不是仅列关键词）

| 阶段 | 执行动作 | 必须留存的证据 |
|---|---|---|
| S0 定义范围 | 确定任务、时间窗、目标数据集、正式发表与预印本策略；区分全量回溯/增量监测/专题查重 | 批次 ID、日期、纳排标准 |
| S1 广搜 | 任务级关键词与问题级关键词分开检索；覆盖 2D、3D、融合三条主线 | 平台、实际查询式、过滤器、结果页数、命中量或未知 |
| S2 渠道补扫 | P0 按会议录或期刊目录逐年检查标题/摘要，P1 按主题补扫，P2 按机制或引文扩展 | 渠道×年份覆盖状态、目录范围、未读页及失败原因 |
| S3 引文滚雪球 | 对直接相关工作查参考文献、被引论文、同作者/项目更新及相似论文；新增术语重新搜索 | 种子论文 ID、方向、发现 ID |
| S4 核验去重 | 出版记录、DOI 与元数据交叉核对；版本合并；记录排除 | 核验来源、版本链、差异、去重前后数量 |
| S5 筛选分流 | 全部符合范围者入索引；分为直接比较、方法迁移、支撑材料；只对优先项精读 | 分流标签、排序依据、纳排原因 |
| S6 阅读综合 | 摘要初筛→正文/图表/附录→源码；跨论文比较与待验证问题 | 精读卡、证据矩阵、协议表、研究假设 |
| S7 归档交接 | 更新索引、检索覆盖、错误与待办；保留历史 ID | 更新日志、变更摘要、未完成项 |

来源按职责而非单一可信度排序：

- 发现：OpenAlex、Semantic Scholar、DBLP、Crossref、学术搜索、arXiv，按实际可用性并行使用。需要时补 Web of Science / Scopus（有授权才使用）。
- 核验：优先出版社、正式会议录、DOI 注册元数据；项目页、机构库与作者主页用于补充。OpenReview 必须检查最终决定，不把投稿当录用。DBLP 与 Crossref 等索引可能来自同一出版记录，并非真正独立实验验证。
- 全文：出版社 OA、会议录、作者公开版本、合法机构访问；标明版本差异。无全文则记为摘要级，禁止把访问受限算作已读或静默跳过。
- 降级：某来源不可用时记录失败及替代来源；不得伪造工具返回、命中数或检索完成情况。无结果时扩大同义词、任务、时间窗及引文路径；不由零结果直接推断研究空白。
- 增量：分别登记出版日期与首次发现日期；默认回看最近 30 天以补索引滞后，每月回顾遗漏。2025–2026 为首次回溯重点，随后滚动扩展，不以 arXiv ID 年份或 DOI 字符串年份直接认定发表年份。

补充查询词（按任务和机制分开运行）：`3D semantic scene understanding`, `LiDAR scene segmentation`, `point-wise semantic labeling`, `camera-guided LiDAR`, `image-enhanced 3D perception`, `RGB-D feature fusion`, `multimodal learning with missing modalities`, `modality collapse`, `cross-modal contamination`, `feature normalization`, `point-wise residual`, `dense feature upsampling`, `visibility-aware`, `partial overlap`, `sensor field of view`, `multi-camera`, `asynchronous sensors`, `cross-modal calibration`, `point cloud corruption`, `open-vocabulary 3D segmentation`。最后一项属于扩展任务，须区分闭集监督协议。

### 3.3 阅读优先级评分（仅用于排序，不评价学术创新性）

参考 nature-literature-pipeline 的分维度评分，针对本研究重新分配权重，不使用作者名气或机构关系打分。

| 维度 | 满分 | 判定依据 |
|---|---:|---|
| 任务与研究问题相关性 | 30 | 是否直接处理目标任务或明确可迁移问题 |
| 方法借鉴价值 | 25 | 有可解释的机制，能够与已有设计区分 |
| 证据可审计性 | 15 | 目前能获取的实验/消融/正文证据，非论文真实性评分 |
| 发表渠道认可度 | 10 | 同行评审状态、领域认可度，不以 CCF 单独决定 |
| 复现及实验可行性 | 10 | 代码、权重、数据、算力、工程代价 |
| 长期参考价值 | 10 | 基线、基础模型、数据集、综述、新研究方向 |

每项给分理由，未知写 `NA` 而非假设为 0；只有六项都有依据时计算总分，否则展示已知分/已评满分并标为暂定，不与完整评分直接排序。摘要阶段不推断消融质量；无代码不等同论文质量差。建议 80+ 优先精读、65–79 候补、其余保留索引或按问题选择；阈值初始建议，执行 2–3 轮再校准。直接竞争方法、疑似创新重叠、关键历史基线和新问题可不受阈值限制。分数不作为排除门槛；不设置固定 30→5 数量上限，以免漏掉直接相关论文。未实际评分的既有条目不补造分数。

## 4. 首批文献索引（2026）

**继承说明：** 以下 v1 条目原标为 V1（定位发表来源），本次修订未重新访问每篇出版页，不把其自动升级为已交叉核验。保留原 ID、链接及初筛描述；逐项待复核。代码列的“待核”不代表未开源。

新的记录采用四个独立状态，避免把有 DOI、读完全文与复现成功混为一谈：

| 维度 | 状态 |
|---|---|
| 出版状态 P | 未知 / 预印本 / 已接受（录用证据） / 正式在线或 Early Access / 正式卷期或会议录 / 撤回或更正 |
| 元数据 M | M0 未核；M1 单来源定位；M2 出版方与补充来源逐字段核对；MX 有冲突待解 |
| 阅读 L | L0 仅元数据；L1 摘要；L2 部分正文（列范围）；L3 正文及主图表完整；L4 补充材料亦已核对（未提供则注明） |
| 代码与复现 C | C0 未核；C1 仓库可访问；C2 训练/评测配置及权重审计；C3 本地运行或复现（附日志及条件） |

原 V0/V1/V2/V3 仅作历史标记；旧 V1 最多映射为 M1 线索，L/C 按真实证据填写，未知不补造。正式引用前应达 M2 或注明无法交叉核验的原因。

### 4.1 图像与点云融合 / 多模态训练

| ID | 论文 | 出处与来源 | 类别/方向 | 主要价值（初筛） | 代码 |
|---|---|---|---|---|---|
| 26-F01 | DINO in the Room: Leveraging 2D Foundation Models for 3D Segmentation (DITR) | 3DV 2026；[DOI](https://doi.org/10.1109/3DV69130.2026.00178)；[机构记录](https://publications.rwth-aachen.de/record/1045596/) | A / R01,R03 | 将二维基础模型特征注入三维分割模型；当前基线 | 已有项目复现记录，版本需对账 |
| 26-F02 | PatchFusion: Resilient LiDAR-camera fusion for point cloud semantic segmentation in autonomous driving | ISPRS JPRS 2026；[DOI](https://doi.org/10.1016/j.isprsjprs.2026.09.008) | A / R03,R04,R05 | 点-区域融合、投影与图像退化鲁棒性 | 待核 |
| 26-F03 | Image-to-Point Cloud Feature Back-Projection for Multimodal Training of 3D Semantic Segmentation (IPFP) | CVPR 2026；[CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Han_Image-to-Point_Cloud_Feature_Back-Projection_for_Multimodal_Training_of_3D_Semantic_CVPR_2026_paper.pdf) | B / R01,R03,R08 | 利用未与激光点直接对应的图像特征，通过估计深度反投影 | 待核 |
| 26-F04 | IncomSeg: Incomplete multi-modal 3D semantic segmentation for robust autonomous driving | ESWA 2026；[DOI](https://doi.org/10.1016/j.eswa.2026.132891) | A / R04,R06 | 跨模态对齐矩阵、缺失图像特征补全、视场外伪视觉特征 | 作者声明将公开，实际发布待核 |
| 26-F05 | TransSeg: 3-D Semantic Segmentation Based on 2D–3D Trans-Modal Fusion for Autonomous Driving | IEEE TII 2026；[IEEE](https://ieeexplore.ieee.org/abstract/document/11489053/) | A候选 / R03,R08 | 跨模态融合与知识蒸馏；推理输入需核对 | 待核 |
| 26-F06 | MCPF-Net: Multi-Stage LiDAR-Image Collaborative Perception Fusion Network for Point Cloud Semantic Segmentation of Urban Scenes | Remote Sensing 2026；[DOI](https://doi.org/10.3390/rs18132218) | A候选 / R03 | 多阶段 LiDAR-图像协同感知；数据协议待核 | 待核 |

### 4.2 纯点云、点云主干与预训练

| ID | 论文 | 出处与来源 | 类别/方向 | 主要价值（初筛） | 代码 |
|---|---|---|---|---|---|
| 26-P01 | LitePT: Lighter Yet Stronger Point Transformer | CVPR 2026 Highlight；[项目](https://litept.github.io/)；[作者机构](https://robots.ox.ac.uk/~vgg/publications/2026/Yue26/) | A候选 / R02,R08 | 重新分配卷积与注意力计算，降低 PTv3 开销 | [作者仓库](https://github.com/prs-eth/LitePT) |
| 26-P02 | Utonia: Toward One Encoder for All Point Clouds | ICML 2026；[PMLR](https://proceedings.mlr.press/v306/zhang26gs.html) | B / R02,R07,R08 | 跨领域通用点云编码器 | [作者仓库](https://github.com/Pointcept/Utonia)；[Pointcept](https://github.com/Pointcept/Pointcept) |
| 26-P03 | Point-MoE: Large-Scale Multi-Dataset Training with Mixture-of-Experts for 3D Semantic Segmentation | ICLR 2026；[会议录](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2f7001684feb23ca6569352eda963f39-Abstract-Conference.html) | A候选 / R02,R07,R08 | 多数据集训练、专家路由，推理时不依赖数据集标签 | [项目](https://point-moe.cs.virginia.edu/)；代码细节待核 |
| 26-P04 | MFINet: Multi-view Fusion and 2D–3D Interaction Enhancement for Real-Time LiDAR Semantic Segmentation | AAAI 2026；[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/37723) | A候选 / R02,R03,R08 | 点云不同表示间的交互；不是独立 RGB 相机融合 | 待核 |
| 26-P05 | Towards Foundation Models for 3D Scene Understanding: Instance-Aware Self-Supervised Learning for Point Clouds (PointINS) | CVPR 2026；[CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Towards_Foundation_Models_for_3D_Scene_Understanding_Instance-Aware_Self-Supervised_Learning_CVPR_2026_paper.pdf) | B / R02,R08 | 实例感知自监督，提升几何/实例区分 | 待核 |
| 26-P06 | PointCSP: Cross-Sample Semantic Propagation and Stability Preservation in Self-Supervised Point Cloud Learning | CVPR 2026；[CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_PointCSP_Cross-Sample_Semantic_Propagation_and_Stability_Preservation_in_Self-Supervised_Point_CVPR_2026_paper.pdf) | B / R02,R08 | 跨样本语义传播与稳定表征 | 待核 |
| 26-P07 | MSCD: Multi-step conditional diffusion for cross-view LiDAR point cloud semantic segmentation | Pattern Recognition 2026；[出版社](https://www.sciencedirect.com/science/article/abs/pii/S0031320326011271) | A候选 / R02,R03 | 条件扩散和双向 Token 路由，缓解距离图投影的信息损失 | 待核 |
| 26-P08 | FLARES: Fast and Accurate LiDAR Multi-Range Semantic Segmentation | WACV 2026；[CVF](https://openaccess.thecvf.com/content/WACV2026/papers/Yang_FLARES_Fast_and_Accurate_LiDAR_Multi-Range_Semantic_Segmentation_WACV_2026_paper.pdf) | A候选 / R02,R08 | 多距离图表示及效率优化 | 待核 |
| 26-P09 | PointCNN++: Performant Convolution on Native Points | CVPR 2026；[CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_PointCNN_Performant_Convolution_on_Native_Points_CVPR_2026_paper.pdf) | B / R02,R08 | 原生点卷积，几何精度与效率权衡；下游协议待核 | 待核 |
| 26-P10 | GFE-Net: Geometry-Enhanced Feature Extraction Network for Semantic Segmentation of Large-Scale LiDAR Point Clouds | Remote Sensing 2026；[DOI](https://doi.org/10.3390/rs18172990) | A候选 / R02 | 密度自适应、局部全局交互、边界约束 | 待核 |
| 26-P11 | Source-Free Domain Adaptation for LiDAR Point Cloud Semantic Segmentation via Spatially Aware Prototype Learning | IEEE TIP 2026；[DOI](https://doi.org/10.1109/TIP.2026.3729463)；[PubMed](https://pubmed.ncbi.nlm.nih.gov/42704798/) | B / R07 | 空间感知原型与无源域适应 | 待核 |
| 26-P12 | Point-plane projections for accurate LiDAR semantic segmentation in small data scenarios | CVIU 2026；[出版社](https://www.sciencedirect.com/science/article/pii/S1077314226002699) | B / R02,R08 | 点-平面投影与小数据学习 | 待核 |

### 4.3 数据集、综述与跨领域借鉴

| ID | 论文 | 出处与来源 | 类别/方向 | 参考价值 |
|---|---|---|---|---|
| 26-X01 | RTPSeg: A multi-modality dataset for LiDAR point cloud semantic segmentation assisted with RGB-thermal images in autonomous driving | ISPRS JPRS 2026；[DOI](https://doi.org/10.1016/j.isprsjprs.2026.01.008) | C / R05,R07 | RGB、热红外与 LiDAR；照明退化与数据集设计，不与双模态结果混比 |
| 26-X02 | A Comprehensive Survey on Deep Learning-Based Semantic Segmentation of 3D Point Clouds: Technologies, Challenges, and Future Directions | IET Computer Vision 2026；[DOI](https://doi.org/10.1049/cvi2.70079) | C | 用于补充方法分类及引文回溯 |
| 26-X03 | From clear to adverse: a survey of all-weather LiDAR semantic segmentation for autonomous driving | Artificial Intelligence for Transportation 2026；[DOI](https://doi.org/10.1016/j.ait.2026.100061) | C / R05,R07 | 恶劣天气与鲁棒性评测 |
| 26-X04 | Frequency domain-enhanced spectral-spatial fusion transformer for semantic segmentation of remote sensing images | Information Fusion 2026；[出版社](https://www.sciencedirect.com/science/article/pii/S1566253526001272) | B / R03 | 频率子带、多尺度细节；不等同 RGB-LiDAR 点云分割 |
| 26-X05 | EAFNet: Efficient attentive fusion with spatiotemporal alignment for 3D object detection and occupancy prediction | Image and Vision Computing 2026；[DOI](https://doi.org/10.1016/j.imavis.2026.106029) | B / R04 | 空间与时间对齐；任务是检测及占据预测 |
| 26-X06 | Learning to Identify Out-of-Distribution Objects for 3D LiDAR Anomaly Segmentation | CVPR 2026；[CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Mosco_Learning_to_Identify_Out-of-Distribution_Objects_for_3D_LiDAR_Anomaly_Segmentation_CVPR_2026_paper.pdf) | B / R05,R07 | 未知物体异常分割，参考置信度与拒识 |
| 26-X07 | TerraSeg: Self-Supervised Ground Segmentation for Any LiDAR | CVPR 2026；[CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Lentsch_TerraSeg_Self-Supervised_Ground_Segmentation_for_Any_LiDAR_CVPR_2026_paper.pdf) | B / R07,R08 | 跨传感器地面分割；不是全类别分割 |

以上 25 条为 v1 继承的 V1 初筛记录（本轮未重新核验）（6 融合 + 12 点云 + 7 扩展），未完成逐篇实验数值与代码审计。LitePT 的发表信息由作者项目和机构页面支持。对仅有索引记录的论文单列如下。

### 4.4 待核候选 / 预印本（不计入 V1 正式发表数量）

| ID | 论文/线索 | 状态 | 下一步 |
|---|---|---|---|
| Q01 | Enhancing point cloud semantic segmentation through frequency-aware LiDAR-image fusion | [Scilit 出版索引](https://www.scilit.com/publications/b645d771ef50c745e8dc99c5b589e35a)；候选 IVC 2026 | 核查出版社与全文、频域具体机制 |
| Q02 | GeoFree-CoSeg: Unsupervised Point Cloud-Image Cross-Modal Co-Segmentation Without Geometric Alignment | 上轮调研候选 | 核查 CVF 正式出处、输出任务与评测 |
| Q03 | Analytic Bayesian Uncertainty for LiDAR Segmentation: A Single-Pass Generative Approach | 上轮调研候选 | 核查 ECCV 正式会议录及不确定性建模 |
| Q04 | RePL: Pseudo-label Refinement for Semi-supervised LiDAR Semantic Segmentation | [arXiv](https://arxiv.org/abs/2604.06825) 线索 | 核查正式会议录 |
| Q05 | TriLICT: Native LiDAR Image and Camera Fusion for Robust Semantic Segmentation | [arXiv](https://arxiv.org/abs/2611.38897)；预印本线索 | 核查输出是图像还是点云、正式发表状态 |
| Q06 | Collaborative Learning for Semi-Supervised LiDAR Semantic Segmentation | 上轮调研候选 | 核查 PMLR 正式记录、监督协议 |
| Q07 | Point Cloud Semantic Segmentation via Transformer-Mamba Fusion: A Hierarchical Approach for Collapsed Building Detection | 上轮调研候选 | 核查 Information Fusion 正式出处、建筑场景协议 |

### 4.5 历史基线与关键工作（待逐条完善）

| ID | 方法 | 年份/出处（历史索引） | 角色 |
|---|---|---|---|
| H01 | PMF | ICCV 2021 | 图像与点云融合 |
| H02 | 2DPASS | ECCV 2022 | 图像先验蒸馏，纯点推理 |
| H03 | UniSeg | ICCV 2023 | 多模态、多视图分割 |
| H04 | Point Transformer V3 | CVPR 2024 | 当前纯点主干与独立基线 |
| H05 | JoSS | 2024，出处待核 | 协同语义分割 |
| H06 | CoSEG | 2025，MIR 线索待核 | 跨模态协同分割 |
| H07 | Sonata | CVPR 2025，[Pointcept](https://github.com/Pointcept/Pointcept) | 点云自监督预训练 |
| H08 | Concerto | NeurIPS 2025，[Pointcept](https://github.com/Pointcept/Pointcept) | 2D-3D 表征学习 |

历史索引来自既有研究路线，不计入 2026 文献数量。本次未独立核验每条历史论文的正式出处及实验结果；后续补充 DOI、作者、代码版本和全文分析。

### 4.6 2025 年正式发表文献回溯（待系统补扫）

先以 H06–H08 及 DITR 首次预印本作为线索（DITR 正式归 2026，不重复计数）。本轮未执行新的 2025 年检索，不将历史线索自动计为已核实文献。按以下表追加，保持跨年度稳定 ID。

| ID | 完整题目 | 出版方/DOI | 首次预印本/正式在线/卷期 | 类别/方向 | P/M/L/C | 一句话问题与价值 |
|---|---|---|---|---|---|---|
| 待检索 | — | — | — | — | — | — |

### 4.7 元数据核验与版本登记

对有 DOI 的条目先解析 DOI，再对照标题、作者顺序、年份、卷期、页码/文章号、会议主会/Workshop。链接能打开但指向另一篇论文仍是错误。无 DOI 用完整标题与作者查询正式会议录/出版方；Crossref 无结果不能单独判定虚假。区分首次公开、录用、在线、卷期日期；优先保留出版方现值并注明索引差异。检查更正或撤回状态。相同 DOI、arXiv ID、OpenAlex ID 或标准化标题+作者是去重线索；近似标题须人工检查，会议扩展期刊版若有实质不同则分别记录并关联。RA-L 与会议展示同文只计一次。

| ID | 字段 | 原值 | 来源 A/值 | 来源 B/值 | 核验日期 | 差异级别与处理 |
|---|---|---|---|---|---|---|
| 待核 | DOI/标题/作者/日期等 | — | — | — | — | — |

差异级别：关键（错文、DOI错配、作者或正式录用错误，暂停引用）；待核（在线/卷期差异、页码、来源冲突）；格式（大小写、缩写等）。不得静默修正；原记录和修订来源均保存。

## 5. 优先精读卡片与可验证研究问题

以下为初步阅读方向，不是对原论文创新性或实验优势的最终定论。详细网络图、公式与定量结果待全文核验后补充。

### 5.1 DITR（26-F01）：视觉信息怎样影响点云主干？

- 现有问题：纯几何点云的语义识别可能缺少颜色、纹理等信息；2D 基础模型中已有丰富表征。
- 方法概要：从图像基础模型提取特征，建立与三维点的关联，并注入三维分割模型。投影坐标的计算方向（3D 点到 2D）与视觉特征传递方向（2D 到 3D）不能混淆。
- 本项目问题：有效图像点与无图像点如何进入归一化和融合？细粒度视觉注入与深层注入分别有何贡献？视觉特征是否真的提升同权重下的预测？
- 验证建议：同权重正常/遮蔽/错配视觉对照；独立纯点模型；逐层注入；视场内外及不同距离分层。具体已有实验结果以仓库真实记录为准。

### 5.2 PatchFusion（26-F02）：点-区域融合与可信对应

- 现有问题：单像素匹配对精确投影依赖较强，且视觉上下文利用有限。
- 方法概要：使用局部区域的视觉信息，并构造投影噪声、图像退化评测。细节及蒸馏方向待全文核查。
- 重叠风险：仅扩大采样窗口或增加交叉注意力不足以证明本项目有新的贡献。
- 验证建议：固定窗口、可学习偏移、可信度加权、拒绝槽分别控制变量；比较边界点、遮挡点和不同投影误差等级。记录正常输入与退化输入的性能变化。

### 5.3 IPFP（26-F03）：未对应激光点的视觉信息能否利用？

- 现有问题：只采样投影位置可能浪费其他图像区域的语义信息。
- 方法概要：对未直接对应激光点的图像特征聚合，并利用估计深度回投到三维特征集合。
- 研究价值：将问题从“采样正确的像素”扩展至“利用更多有效的图像信息”。
- 验证建议：对比真实点位置采样与反投影辅助特征，控制深度估计误差、额外训练数据及计算成本。训练和推理模态须分别确认。

### 5.4 IncomSeg（26-F04）：补全还是拒绝缺失信息？

- 现有问题：相机缺失与视场外点造成视觉特征不可用。
- 方法概要：通过最优传输学习跨模态对齐关系，利用可用点云特征生成缺失的视觉表征，再执行融合。
- 研究价值：与自主点云后备路径形成两种可比较路线。预测视觉特征是否有净收益是待验证问题，不应假定补全必然有效。
- 验证建议：真实视觉、零填充、补全视觉、纯点独立路径；区分自然视场外与人工相机失效；报告 0–6 路图像与各缺失位置。

### 5.5 LitePT（26-P01）与 PointCNN++（26-P09）：局部几何是否需要昂贵注意力？

- 研究价值：对比原生点卷积、稀疏卷积和序列注意力的局部几何表达与成本，而非仅增加新的注意力模块。
- 验证建议：固定训练协议先比较纯点主干，再固定图像分支及融合位置比较融合模型。参数量、显存、延迟、逐类和边界 mIoU 一并报告；单独区分预训练与从头训练。

### 5.6 Utonia（26-P02）与 Point-MoE（26-P03）：跨数据集泛化

- 研究价值：不同场景、传感器、密度与标签体系的差异可能影响共享编码器。
- 验证建议：预训练模型与同结构随机初始化比较；训练数据重叠、标签映射及数据集身份是否可用必须登记；测试跨域泛化时不将目标域验证数据用于训练调参。

### 5.7 第一批阅读与实验优先级（建议，非已确认实验计划）

| 优先 | 精读论文 | 预期产出 |
|---|---|---|
| 1 | PatchFusion、IncomSeg | 核查现有创新重叠；建立可靠性/缺失对照协议 |
| 2 | IPFP、DITR | 明确视觉信息提取、对应和注入的替代方案 |
| 3 | LitePT、PointCNN++、MFINet | 点云主干可替换性与效率对照 |
| 4 | Utonia、Point-MoE、PointINS | 预训练、跨域、专家机制与局部几何 |
| 5 | TransSeg、MSCD、TIP 域适应工作 | 新融合结构、跨视图和泛化研究 |

不直接修改当前实验队列；先审计已有实验，再决定新增最小可区分对照。

### 5.8 跨论文研究空白与反证分析（避免只给模块拼接建议）

每个候选问题按 `现象 → 已有证据 → 可能原因 → 已有解决路线 → 尚未区分的机制 → 可检验假设` 组织。对相似方法既记录支持证据，也记录无效、下降和未报告的情况。不同领域已有相同机制时，应讨论迁移难点与任务差异，不能仅因未在 nuScenes 使用便认定创新。

| 问题 | 已有方法/ID | 同机制或相邻任务 | 证据及协议差异 | 尚未回答的具体问题 | 反例/可能失败 | 查重状态 |
|---|---|---|---|---|---|---|
| 示例：缺失视觉特征应补全还是不注入？ | 26-F04、26-F01（初筛线索） | 缺失模态补全、纯点云推理 | 尚待正文核验 | 补全是否在固定点云主干和预算下优于独立点云路径？ | 伪特征污染；训练资源不匹配 | 待专题检索 |

查重：至少覆盖正式出版入口、综合学术索引和预印本/引用追踪三类路径（无法访问则记录）。先搜问题原词，再拆分机制、任务、输入/输出、约束，查同义词及相邻领域，记录命中及排除。输出 `已有直接重叠 / 部分重叠 / 暂未检得直接重叠 / 证据不足`，注明检索边界；不使用“无人研究”“首次提出”“确认空白”等绝对结论。零检索结果仅说明此次查询未检得。

## 6. 统一论文分析模板

采用分层阅读而不是要求所有候选都写长报告。索引初筛只记题目、出处、任务、问题、机制、相关性及证据范围；优先论文建立结构化精读卡；核心竞争方法或准备复现的工作再做深度解析与代码追踪。建议先保持单文件，精读数量增加后使用 `papers/<ID>.md`，总档案仅保留索引和跨论文结论。

#### 6.0.1 摘要初筛卡

| ID | 来源范围 | 一句话问题 | 方法（仅可见内容） | 作者报告的结果（如可见） | 对本研究价值 | 下一步 |
|---|---|---|---|---|---|---|
| 待填 | 元数据/摘要/部分正文 | — | — | — | — | — |

#### 6.0.2 完整精读卡（适用于重点方法论文）

```markdown
# [ID] 论文简称 — 完整英文题目

- 作者 / 出版方 / 年份 / DOI / 正式全文 / arXiv 版本：
- 项目页 / 仓库 / commit / License / 权重 / 环境：
- P/M/L/C / 阅读日期 / 任务类别 / 研究方向 / 可访问范围：
- 论文类型：算法方法 / 数据资源 / 综述 / 其他；背景核查：仅原文 / 定向外查 / 多来源核查
- 定位方式：PDF 文件页码 / 章节-图表-公式 / 摘要或元数据

## 01 一句话读懂论文
输入是什么，解决什么具体失败，做了什么，输出什么？先用通俗中文，后给准确术语。

## 02 问题从何而来
具体场景、原方法流程、失败现象、证据。区分作者展示的现象与作者提出的解释；不能推测作者真实实验历史或动机。

## 03 相关研究与真实差异
按解决机制比较最接近的工作，而非只列引用；分别写论文自己的定位与外部核查结果。

## 04 任务定义与假设
训练/推理的模态、标签、坐标系、相机数量、视场外点、输入输出、监督方式、是否有额外数据。

## 05 整体网络和数据流
按原图解释每条主要连线；从输入、预处理、编码、融合、解码到逐点预测；训练和推理分别说明。注明原文图号。

## 06 模块逐个拆解
每模块：设计针对的问题 → 输入及形状 → 操作及参数 → 输出及形状 → 下一模块 → 梯度/损失 → 预期作用 → 已有证据。
列出坐标投影、采样、点索引、有效掩码、归一化范围、残差路径、融合位置。未公开维度或细节写未报告，必要时用符号。

## 07 关键公式与数值小例子
符号含义及维度、公式要解决的实际问题、计算顺序。选择核心公式做小规模手算（明确为教学示例，非论文结果），说明边界情况；区分原公式、等价推导和自行解释。

## 08 训练目标与策略
损失函数各项、权重、监督来源、优化器、预训练、冻结、训练与推理差异、数据增强、是否多阶段训练。

## 09 实验协议与主结果
按数据集/划分/类别/FOV/模态/TTA/训练预算登记；原文表号、页码、数值，不混用官方报告与本地验证。

## 10 消融与关键设计
每个模块是否有独立控制变量的实验？移除模块是否改变参数量、训练策略、预训练或计算预算？哪些设计有直接证据，哪些只是同时变化？无对照不得声称必要性。

## 11 图表、失败案例与边界
主图表逐一说明想支持何种主张、实际展示什么、例外与反证。记录负面结果、边界/远距/稀疏/遮挡类别、无图等条件，未报告不等于无问题。

## 12 论点—证据矩阵
| 论点 | 类型 | 支持证据及定位 | 对照与混杂 | 证据力度/适用范围 | 尚缺证据 |
|---|---|---|---|---|---|
| 待填 | 原文/分析 | — | — | — | — |

## 13 公平性、成本与可复现性
核查数据泄漏、额外训练资源、测试集调参、种子/方差、baseline 来源、TTA、速度硬件、显存、权重与代码配置。记录论文、附录、代码不一致及解决状态。

## 14 局限性与反证
作者明示局限与调研者推断分别写；结论不外推到未评估场景。列至少一个可改变判断的反证条件。

## 15 与本项目的关系
对应图像/点云/融合分支及开放研究问题；与 DITR、PTv3、现有工作、已跑实验的差异（仓库记录待查则注明）；区分直接对比、可迁移机制和暂不采用。

## 16 候选研究假设与最小实验
源证据 → 可证伪假设 → 相对已有工作的明确变化 → 对照组与固定变量 → 数据集/指标/预算 → 预期现象 → 失败判据 → 至少两个潜在失败原因 → 查重状态。若没有可靠启发，写暂不提出。

## 阅读质量自检
阅读范围是否真实；关键结论是否有出处；数字是否一致；正文与附录冲突是否保留；原文/推断/假设是否分离；是否把摘要当全文；是否有不当创新断言。
```

#### 6.0.3 证据标记与定位规范

- `[原文]`：作者明确陈述或展示，附 PDF 文件页码及图/表/公式号；HTML 用章节及结构定位。
- `[外部]`：独立来源支持，附原始链接与核验日期。
- `[分析]`：调研者从证据推导的解释，明确推理及其局限。
- `[假设]`：尚待实验验证的研究想法，必须含可证伪条件。
- `[项目]`：本地实验或代码证据，附路径、commit、run ID/日志；未实际访问不得声称已查。

文件页码与印刷页码不要混用；定位不可靠时退回章节、图表或公式编号；只有摘要时仅引用摘要，不编造页码或未看到的实验。图表需要实际查看，不能仅从抽取文本猜测曲线或结构。原文和附录/代码冲突时保留双方出处及数值，不自动选对本研究有利者。精读可保留关键术语中英对照，但不默认全文翻译；仅在用户需要时制作独立阅读材料。

### 6.1 统一性能对账表（模板，不填未核数据）

| ID | 模型 | 数据集 / split | 全场或 FOV | 训练输入 | 推理输入 | 预训练 | TTA | mIoU (%) | 权重来源 | 表号/日志 |
|---|---|---|---|---|---|---|---|---|---|---|
| 示例待填 | — | nuScenes val | 全场 | — | — | — | — | — | — | — |

作者报告值、官方权重本地验证、自训结果分别占一行。禁止将 val/test、普通验证/TTA、全场/FOV、单模态/多模态推理或外部预训练条件不同的数字直接解释为模型改进收益。点云独立主干与同一融合网络的无图消融不是同一概念。计算开销需报告硬件、输入尺寸、batch、测量口径。差值使用百分点（pp）。

鲁棒性记录：相机缺失数量及位置、自然 FOV、图像退化类型及强度、投影扰动、各条件 mIoU、mCE/mRR 定义与归一化基准。初筛训练可采用项目当前单种子与 Batch 6 协议；正式结论再做多种子与方差验证，具体以项目最新实验规范为准。

### 6.2 科研假设与实验对接登记（调研不等于执行）

| 假设 ID | 源论文及证据 | 项目现状证据 | 单一变化与对照 | 固定条件 | 指标及预期 | 证伪条件 | 可能失败原因 | 查重/审批/实验状态 |
|---|---|---|---|---|---|---|---|---|
| 待填 | — | — | — | — | — | — | — | — |

先核对历史实验，避免重复执行；必须将“已有结果”“新提议”“已批准实验”“实际运行结果”分开。若只改一个融合模块，同时固定主干、权重来源、输入、训练轮次、数据划分、评测协议；确有必要联动变化时使用因子对照或注明归因局限。初筛不以短训的微小提升作最终结论；正式结论依据项目最新规范。研究价值与创新性均不得仅由 mIoU 单项提升推出。

## 7. 持续维护规则

1. 从 P0 渠道按研究方向执行检索，再扩大到 P1/P2；不能只搜 CVPR 或只搜包含 fusion 的标题。
2. 先核对出版社/会议录与正式年份，再读摘要、方法图、正文实验表和附录；区分作者结论与调研者推断。
3. 对 DOI、arXiv ID、标准化标题去重；预印本与正式发表合并为一条，保留版本链。RA-L 与会议展示不重复统计。
4. 新论文追加稳定 ID；原有条目若修订，应保留变更记录，候选转正时注明原 Q 编号。
5. 源码可用性必须检查仓库是否真实存在、训练/评测代码是否齐全、是否提供权重、依赖和 License，记录 commit。不把项目主页或“将公开”当作完整开源。
6. 不以引用数或影响因子单独排除新工作，不将期刊或会议的整体声望作为单篇论文正确性的证据。
7. 每次形成摘要：新增论文、优先精读、直接对比候选、方法可借鉴项、与既有创新重叠项、建议实验、未核查/检索盲区。
8. 论文调研仅产生建议；未经确认不修改实验代码、不启动服务器任务、不改变论文研究主线。

建议频率：每周增量检索，月度回顾与去重，主要会议录发布后集中补扫。本文不包含已创建的定时任务。

### 7.1 每次调研的交付与质量门槛

一次常规调研输出：批次范围、所有新纳入条目、优先精读项、修订/排除原因、跨论文发现、待验证假设、未覆盖渠道及下一次计划。对于基线选择、研究空白、论文写作等任务，先核验相应证据再形成结论；不把“摘要初筛”交付称为“精读完成”。

检查项：

- [ ] 所有新增条目具有稳定 ID、来源链接、出处状态与实际访问范围。
- [ ] 核对 DOI 指向的论文标题、作者及年份；冲突条目不进入正式引用。
- [ ] 搜索、初筛、去重、全文检查及排除数量按实际记录；无法计数时写未知。
- [ ] 核心结论具有原文定位或明确标注为推断；无正文不填未知结构及指标。
- [ ] 直接对比方法的训练/推理模态、数据划分和评测条件已核对或显式待核。
- [ ] 既有论文不被无依据地删除或升级；保留版本与改动日志。
- [ ] 创新候选有查重记录、反证和失败判据，而非仅推荐组合模块。
- [ ] 未经用户确认不修改代码、实验队列、研究主线或启动定时任务。

## 8. 检索覆盖记录与更新日志

### 8.1 2026-12-15 初始建档

- 实际执行：围绕 DITR、LitePT、Utonia、PatchFusion、IncomSeg、IPFP、Point-MoE、TransSeg、RTPSeg 等定向检索，并扩展 2026 年点云分割、融合、预训练、域适应、鲁棒性及频率等关键词。
- 已定位的来源包括 CVF、PMLR、ICLR 会议录、AAAI、IEEE、ScienceDirect、MDPI、Wiley、PubMed 和作者机构/项目页面。
- 建立：45 个会议渠道、84 个期刊渠道（实际数量以表格为准）；25 条 2026 V1 论文/数据/综述记录，7 条待核线索，8 条历史索引。
- 覆盖限制：没有逐期遍历上述所有会议和期刊，尤其 ICRA/IROS/RSS、ECCV、TGRS、RA-L、T-ITS、T-IV、TPAMI/IJCV、NeurIPS、ACM MM 仍需系统补扫。未执行完整全文、数值和代码审计；未填写未经核实的指标。当前不是穷尽性系统综述。
- 下次：先补扫上述 P0 渠道，完成 5.7 所列核心论文的 V2 精读与代码 V3 审计；再结合仓库实际实验进度制定对照。

### 8.2 后续更新日志模板

| 日期 | 检索平台/渠道 | 检索式/年份 | 新增 ID | 修订/排除 ID 与原因 | 未覆盖范围 | 下一步 |
|---|---|---|---|---|---|---|
| 待填 | — | — | — | — | — | — |

---

### 8.3 渠道×年份覆盖表（初始状态，后续逐批扩展至全清单）

状态：未开始 / 定向检索（非全量） / 部分目录浏览 / 目录范围已检查 / 访问失败 / 当年无主会（核实后填）。完成指实际检查的范围，不意味着不存在遗漏。优先级 P0 不等同已覆盖。

| 渠道 | 年份 | 状态 | 已查范围/查询式 | 结果数量/纳入/排除 | 证据与缺口 | 更新日期 |
|---|---|---|---|---|---|---|
| CVPR | 2026 | 定向检索（v1 记录） | 部分题名与任务关键词 | 未记录完整数量 | 需逐目录补扫 | 2026-12-15 |
| 3DV | 2026 | 定向检索（v1 记录） | DITR 等 | 未记录完整数量 | 需逐目录补扫 | 2026-12-15 |
| ICRA/IROS/RSS | 2026 | 待系统补扫 | — | 未知 | 分别建行后执行 | — |
| ECCV/NeurIPS/ACM MM | 2026 | 待系统补扫 | — | 未知 | 分别建行后执行 | — |
| TPAMI/IJCV/TGRS/RA-L/T-ITS/T-IV | 2026 | 待系统补扫 | — | 未知 | 分别建行，核查在线与卷期 | — |
| 所有 P0 | 2025 | 待回溯 | — | 未知 | 按渠道逐行建立 | — |

### 8.4 检索批次与排除登记模板

| 批次 ID | 平台/渠道 | 原始查询式 | 时间窗与筛选条件 | 实查页数/目录范围 | 命中/去重后/纳入/排除/待定 | 失败及补扫计划 |
|---|---|---|---|---|---|---|
| 待填 | — | — | — | — | — | — |

| 批次 ID | 候选题名/ID | 排除或待定原因 | 依据 | 可重新纳入条件 |
|---|---|---|---|---|
| 待填 | — | 任务不符/重复/证据不足/非正式状态等 | — | — |

### 8.5 2026-12-15 v2.0 修订记录

- 保留 v1 的 45 个会议、84 个期刊、25 条正式来源线索、7 条待核候选、8 条历史索引及既有初步分析；未进行新的逐篇出版元数据与实验数字复核，不将其升级为 M2/L3/C2。
- 新增三主线开放发现、分阶段检索、可解释筛选、独立 P/M/L/C 状态、2025 回溯入口、逐字段元数据核验、研究空白查重、分层阅读、16 节精读卡、证据标记、可证伪假设登记及质量检查。
- 参考 nature-skills 实际读取的文件（main 分支，读取日期 2026-12-15；括号为文件 blob SHA，不是仓库 commit）：
  - [nature-academic-search/SKILL.md](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-academic-search/SKILL.md) (`9f0b745754a7370de70ae2c82d56ea89702b22ab`)；[多源检索流程](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-academic-search/references/workflows/wf1-multi-source-search.md)。
  - [nature-literature-pipeline/SKILL.md](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-literature-pipeline/SKILL.md) (`54fd9b9ef43c60da2ce8d32e09dfc4cc348a898b`)；[评分](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-literature-pipeline/references/scoring-system.md)、[空白分析](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-literature-pipeline/references/gap-analysis.md)。
  - [nature-paper-card/SKILL.md](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-paper-card/SKILL.md) (`a44c5873cd466369d7521060fda4ec1c6d6c805d`)；[证据溯源](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-paper-card/references/evidence-and-provenance.md)、[研究想法门槛](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-paper-card/references/research-idea-gates.md)。
  - [nature-paper-xray/SKILL.md](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-paper-xray/SKILL.md) (`c73da81a7f3c545a186c317fd11193cf27229899`)；[证据边界](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-paper-xray/references/evidence-boundary.md)。
  - [nature-ref-verifier/SKILL.md](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-ref-verifier/SKILL.md) (`8d0216f4de9d641e265fb07194929fd41b66fbe0`)。
  - [nature-reader/SKILL.md](https://github.com/Yuan1z0825/nature-skills/blob/main/skills/nature-reader/SKILL.md) (`cf8d3cbe6917d962fbb43de9218d4fad5c01e89f`)。
- 适配决策：不照搬固定每日 Top5、研究关系评分、自动 cron、强制双语全文或脚本依赖；不采用“零结果即确认空白”。仅参考流程与证据规范，尚未安装、执行或测试这些 Skill，也未调用其审核脚本。上述权重、阈值、检索频率为建议，不是用户已确认的实验约束。

维护说明：先保持单文件，规模扩大后再拆分年度索引、精读卡及实验对照；未来 Skill 只存执行规则，文献事实保留在知识库。本文未对 GitHub 仓库进行任何写入。
