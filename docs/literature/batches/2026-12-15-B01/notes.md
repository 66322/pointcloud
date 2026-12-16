# 批次实际执行记录

- raw_count: 1655
- screened_count: 1655
- include_count: 49
- candidate_count: 8
- duplicate_count: 46
- exclude_count: 1552
- stop_code: PLAN_DONE
- 执行日期 / 批次ID / 模式：2026-12-15 / 2026-12-15-B01 / PASS1
- 计划与实际预算、实际覆盖单元：计划 3 渠道×年份单元（CVPR 2026、ISPRS JPRS 2026、Information Fusion 2026）+ 1 个不限渠道开放单元；实际全部执行。实际请求 52 次（上限 60），实际用时约 30 分钟（15:56–16:26，上限 45 分钟），单元页数 U1=6、U2=4、U3=6、U4=9（上限 10/单元），引文扩展 0 轮（Pass1 不做滚雪球），Pass2 精读 0 篇。工具：OpenAlex、Crossref、arXiv API、CVF Open Access；Semantic Scholar 限流不可用，DBLP 返回非 JSON 不可用，CNKI/万方/WoS/Scopus/IEEE Xplore/ScienceDirect 本会话无授权。

## 查询日志（实际检索式与真实返回）

| query_id | 来源 | 实际查询式 | 时间窗/过滤条件 | 实际页/范围/游标 | 工具报告命中数或NA | 错误/补扫 |
|---|---|---|---|---|---|---|
| q_cvpr2026_toc | CVF Open Access | https://openaccess.thecvf.com/CVPR2026?day=all（CVPR 2026 官方全量目录，单页 12.1MB） | CVPR 2026 全量，Day1–3 会议录 | 1 页，解析出 4042 条题名；机械主题门 300 条进入判读 | 4042 | 全程可用；OpenAlex 同年仅索引 2753 条，故以 CVF 为准 |
| q_cvpr26_pc | OpenAlex | filter: source S4210176548 + publication_year:2026 + title_and_abstract.search:"point cloud" | 2026 全年，CVPR 主会 | 第 1 页（200/页），可见 114 | 114 | 无 |
| q_cvpr26_lidar | OpenAlex | 同上 + title_and_abstract.search:lidar | 同上 | 第 1 页，可见 50 | 50 | 无 |
| q_cvpr26_mmseg | OpenAlex | 同上 + title_and_abstract.search:multimodal AND segmentation | 同上 | 第 1 页，可见 24 | 24 | 无 |
| q_cvpr26_3dscene | OpenAlex | 同上 + title_and_abstract.search:(occupancy OR "scene completion" OR "3D segmentation") | 同上 | 第 1 页，可见 27 | 27 | 括号 OR 在该过滤器下等价性未验证，命中偏少，已由 TOC 门控补扫 |
| q_cvpr26_robust | OpenAlex | 同上 + title_and_abstract.search:("missing modality" OR misalignment OR "negative transfer" OR "modality imbalance") | 同上 | 第 1 页，可见 90 | 90 | 无 |
| q_jprs2026_toc | OpenAlex | filter: source S173339282（ISSN 0924-2716）+ publication_year:2026，全量题名+摘要 | 2026-01-01 至 2026-12-15 | 3 页（200/页），540/540 全部取回 | 540 | 无 |
| q_inffus2026_toc | OpenAlex | filter: source S7560371（ISSN 1566-2535）+ publication_year:2026，全量题名+摘要 | 同上 | 5 页（200/页），834/834 全部取回 | 834 | 无 |
| q_open26_pcseg | OpenAlex | title_and_abstract.search:"point cloud" AND "semantic segmentation"（不限渠道） | 2026 | 第 1 页，可见 100（按预算封顶） | 总计 990，可见 100 | 总集 990 远超单次 100 条浏览上限，其余留待接续 |
| q_open26_fusion | OpenAlex | ("LiDAR-camera" OR "image-assisted" OR "2D-3D fusion" OR "camera-LiDAR") AND segmentation | 2026 | 第 1 页，可见 100 | 总计 128，可见 100 | 无 |
| q_open26_missing | OpenAlex | ("missing modality" OR "incomplete multimodal") AND segmentation | 2026 | 第 1 页，可见 100 | 总计 159，可见 100 | 无 |
| q_open26_align | OpenAlex | (misalignment OR "modality reliability" OR "negative transfer" OR "cross-modal correspondence") AND ("point cloud" OR segmentation) | 2026 | 第 1 页，可见 100 | 总计 847，可见 100 | 总集过大，相关度被稀释，留待接续 |
| q_open26_backbone | OpenAlex | ("point transformer" OR "point cloud foundation model" OR "dense visual feature" OR "feature upsampling") AND ("point cloud" OR "3D") | 2026 | 第 1 页，可见 100 | 总计 233，可见 100 | 无 |
| q_open26_freq | OpenAlex | (frequency OR wavelet OR spectral) AND ("point cloud" OR "LiDAR") AND segmentation | 2026 | 第 1 页，可见 100 | 总计 200，可见 100 | 无 |
| q_arxiv26_pcseg | arXiv API | all:"point cloud" AND all:"semantic segmentation"，按提交日期降序 | 2026-01-01 起 | 60 条 | 返回 60，其中 2026 年 60 | 无 |
| q_arxiv26_fusion | arXiv API | all:"LiDAR-camera fusion" OR all:"image-assisted point cloud" | 同上 | 60 条 | 返回 60，其中 2026 年 4 | OR 语法在 arXiv 上被弱化，命中偏少 |
| q_arxiv26_missing | arXiv API | all:"missing modality" AND all:"segmentation" | 同上 | 60 条 | 返回 60，其中 2026 年 37 | 无 |
| q_crossref_journal_sweep | Crossref | /journals/0924-2716/works 与 /journals/1566-2535/works，from-pub-date 2026-01-01 | 2026 | JPRS 498 条、INFFUS 1000 条 | 1498 | Crossref 未存 Elsevier 摘要（with_abstract=0），故未能提升 L 级 |
| q_crossref_verify | Crossref | filter=doi:…（14 个 DOI 一次批量核验） | 2026 | 1 页 | 14/14 命中 | 无；用于 M1→M2 |
| q_cvpr26_cvf_abstract | CVF Open Access | 4 篇 CVPR 论文页取摘要（VIAFormer、RobustSeg、NeuroSeg-DINOv3、3D sans 3D Scans） | — | 4 页 | 4/4 成功 | 无 |

失败与不可用来源（真实记录，不虚构覆盖）：
- Semantic Scholar Graph API：HTTP 429 限流（probe_s2），未取得任何结果，本批未作为第二索引。
- DBLP 检索 API：返回非 JSON（JSONDecodeError），未取得会议录元数据补扫。
- OpenAlex 无 API key（共享每日 $0.10 免费额度），全部请求均成功但存在额度风险。
- 出版社全文（IEEE Xplore、ScienceDirect、Springer、ACM DL）本会话无订阅访问；所有 L1 均基于公开摘要，未做任何全文精读，L2/L3/L4 为 0。

## 计数（来自 raw_hits.csv / screened.csv 实际行数）

- raw_hits 行数 / screened 行数：1655 / 1655（一命中一行，重复命中保留）
- INCLUDE / CANDIDATE / DUPLICATE / EXCLUDE：49 / 8 / 46 / 1552
- EXCLUDE 细分（重要，避免把"未判读"说成"无关"）：
  - DEFER 309 条：题名显示与 R01–R08 相关，但本批判读/登记吞吐已满，未做 A/B/C 判读；原始命中已留存，属下一批接续对象，不是无关判定。
  - 弱相关 530 条：仅命中点云/分割/融合等通用词，未达判读门槛，未读摘要。
  - 明确不相关 711 条：题名不涉及点云/3D 分割或可迁移机制（机械门排除，未读摘要）。
  - 未映射 2 条：题名/DOI 归一化失败，未纳入筛选范围。
- DUPLICATE 46 条 = 与现有记录重复 30 条（涉及 19 个现有 ID：26-F01、26-F02、26-F03、26-F04、26-P01、26-P02、26-P03、26-P04、26-P05、26-P06、26-X01、26-X02、26-X04、26-X06、26-X07、Q01、Q02、Q06、Q07）+ 批内同文献重复命中 16 条（涉及 13 条新记录）。
- 唯一新增：49 条建议进入 INDEX（staged_index.md）+ 8 条候选（staged_candidates.md），合计 57 条新记录，均使用 TMP-2026-12-15-B01-xxxx 临时 ID。
- 修订建议：patches.md 共 31 处字段级建议，涉及 8 个现有 ID（26-P01、26-F02、26-X01、26-X04、Q01、Q02、Q06、Q07）。

## 机器结构校验外的口径说明

1. 渠道单元的"原始命中"口径：raw_hits.csv 记录的是**通过本批书面机械主题门**的全部可见命中（CVPR 300/4042、JPRS 125/540、INFFUS 224/834 的门控结果），以及开放检索每式前 100 条可见结果与 arXiv 2026 年结果；未通过门控的题名（如 CVPR 其余 3742 条）未逐条写入 raw_hits，但完整枚举原文保存在 `_work/cvf_cvpr2026_parsed.json`、`_work/enum_jprs2026.json`、`_work/enum_inffus2026.json`、`_work/open_search.json` 可复核。门控词表与判定逻辑见 `_work/gate.py`。这是本批最重要的一处口径妥协，已如实披露。
2. 阅读等级：57 条新记录中 L1=41 条（读到完整摘要）、L0=16 条（仅题名/元数据）；46 条重复记录不重复计级。全部为摘要级，无全文精读；不得据本批声称任何论文的方法细节、数值、消融已被核实。
3. M 级：M2 只代表 OpenAlex 与 Crossref 两份**元数据**逐字段一致（题名/DOI/卷期/年份），不代表全文或实验可复现。
4. 部分 INF FUS/JPRS 论文（2026-10 之后上线）Crossref 尚未收录，M 只能到 M1；Elsevier 未向 Crossref 提供摘要，OpenAlex 对部分条目也无摘要，故这些条目 L0，方法描述仅由题名推断并已在备注标注。

## 覆盖矩阵建议（COVERAGE.csv，待批准后由单一写入者更新）

| venue | year | status | query_ids | scope | raw | screened | 缺口 |
|---|---|---|---|---|---|---|---|
| CVPR | 2026 | SEARCHED | q_cvpr2026_toc, q_cvpr26_pc/lidar/mmseg/3dscene/robust | CVF 官方全量目录 4042 条题名机械门控 + OpenAlex 主题检索 305 条 | 300+305 | 见 raw_hits | CVPRW 2026（968 条）未扫；报告类/Findings 类未区分；IEEE DOI 未逐篇核 |
| ISPRS JPRS | 2026 | SEARCHED | q_jprs2026_toc, q_crossref_journal_sweep | OpenAlex 540 条全量（题名+摘要）+ Crossref 498 条元数据 | 125 | 见 raw_hits | Elsevier 摘要缺失导致多数条目 L0 |
| INFFUS | 2026 | SEARCHED | q_inffus2026_toc, q_crossref_journal_sweep | OpenAlex 834 条全量 + Crossref 1000 条元数据 | 224 | 见 raw_hits | 同上；另有 23 条 2026-11 之后上线条目未被 Crossref 收录 |
| 其他 P0 渠道 | 2026 | NOT_STARTED | — | 未检索 | — | — | 本批按用户指定范围，未扩展 |

## 优先精读建议（Pass2 候选，按阅读价值）

1. TMP-0035 Evidential Cross-Modal Latent Generation（TCSVT）：唯一明确"训练用图像、推理纯点"且用证据理论处理错位的工作，与本课题图像缺失主线同构，优先级最高。
2. TMP-0034 UP-Fuse（RSS）：图像退化/失效下的融合可靠性，直接给出"相机不可靠时降权"的具体做法。
3. TMP-0036 BCAFNet（TGRS）：2D-3D 结构错配 + 双向跨模态注意力 + 一致性约束，可作为融合结构参照。
4. TMP-0005 RobustSeg（CVPR）：缺失模态教师-学生 + 混合原型蒸馏。
5. TMP-0002 Anchor-Guided Gradient Alignment / TMP-0004 BALM（CVPR）：模态缺失下的梯度失衡与不平衡缺失率，属训练策略层可直接移植的机制。
6. TMP-0012 VIAFormer（CVPR）：图像索引式 3D 空间接地，针对 2D-3D 对应不可靠。
7. TMP-0010 Multi-modal Frequency Decomposition（CVPR）：频域融合，对应 R03 频域线。
8. TMP-0026（INFFUS，RGB-D 参数高效融合）/ TMP-0015（JPRS，可靠性感知超点）/ TMP-0027（INFFUS，HSBNet 边界）：三篇 A 类候选，需先读全文确认数据协议再决定是否进对照组。
9. TMP-0044 UASP（ICEE）：Soft PointPainting + 熵门控，投影残差下的低成本稳健做法，适合作为工程对照。
10. TMP-0018（JPRS，融合何时有害）：负迁移证据，可用于论证"图像并非总是有益"。

## 跨论文发现与可能的选题方向（Pass1 观察，未做创新性查重）

- "图像缺失"已从"补全缺失特征"分出两条更细的路线：(a) 训练期蒸馏/证据式潜在生成，推理期不依赖图像（TMP-0035、TMP-0041、TMP-0037）；(b) 训练期用条件 dropout / 梯度对齐 / 不平衡缺失率建模直接提升缺失鲁棒（TMP-0002、TMP-0004、TMP-0005）。后者在 2D 多模态分割里已相当成熟，点云侧仍少见，是可迁移空档。
- "可靠性/冲突"正在成为跨模态融合的独立设计维度：不确定性门控（TMP-0034、TMP-0044、TMP-0011）、冲突感知融合（TMP-0019）、退化感知（TMP-0024）、冲突下去噪与审计（TMP-0029）。目前点云-图像侧多为"按不确定性降权"，尚少"显式冲突建模"。
- 频域方向在两个渠道都出现了强相关工作（TMP-0010 CVPR、TMP-0023 JPRS），可作为 R03 的独立子方向跟踪。
- "图像分支基础模型 → 点云"的迁移已出现多种范式：DINOv3 通胀初始化（TMP-0006）、图像预训练主干再微调（TMP-0041）、SAM 知识蒸馏（TMP-0046）、图像伪标签（candidate TMP-0055）。
- 需要警惕的负面证据：多模态融合并非总有益（TMP-0018），且类不平衡下简单基线常有竞争力（本批 EXCLUDE 中收录的 ICIP 研究，未入库）；本课题若声称融合收益，需要固定条件与失败判据。

## 待核问题 / 下一步（建议下一批接续）

1. DEFER 的 309 条 + 开放检索未浏览的 700+ 条可见命中需要下一批（2026-12-15-B02 起）继续判读与登记；q_open26_pcseg 总集 990、q_open26_align 总集 847 的剩余分页需按游标接续。
2. 补齐 CVPR 2026 的 IEEE DOI 交叉核验（Crossref container 过滤），把 CVPR 条目从 M1 提到 M2。
3. CVPRW 2026（968 条）、3DV/WACV/ICCV/ECCV 2026、RA-L/T-RO/TGRS 等 P0 渠道本批未扫，不能宣称覆盖。
4. Elsevier 摘要缺口：需在有授权的检索环境（Scopus/WoS 或出版社订阅）补摘要，才能把 JPRS/INFFUS 多数条目从 L0 升到 L1。
5. 中文库（CNKI/万方/维普）本批完全未检索，属明确未覆盖范围。
6. Pass2 建议先做上面"优先精读建议"的前 5 篇，每篇目标 M2+L2/L3，按 PROTOCOLS 做协议检查后再谈数值对比。

## 校验结果

在文献根目录执行 `python scripts/validate.py batches/2026-12-15-B01`，实际输出：

```
Canonical: 25 index, 15 candidates, 80 coverage units
Batch: 1655 raw, 1655 screened, 49 staged index, 8 staged candidates;
       {'EXCLUDE': 1552, 'INCLUDE': 49, 'DUPLICATE': 46, 'CANDIDATE': 8}
PASS (structural checks only; no claim of factual verification)
```

结构校验仅检查字段/格式/引用一致性，**不核验文献真伪**；本批的文献事实核验范围以 notes 与各记录备注为准。

### 校验过程中发现的两处执行障碍（如实记录，未改动规则文件）

1. `scripts/validate.py` 第 74 行 `(ROOT/'VENUES.md').read_text()` 未指定 `encoding='utf-8'`。在 Windows 中文环境下 Python 默认 GBK，直接运行会抛 `UnicodeDecodeError` 并退出，导致校验完全无法执行。本次以 `PYTHONUTF8=1` 环境变量绕过，未修改脚本。
2. `screened.csv` 表头中 `topic,method,evidence` 三列在 `validate.py` 里按**数值分数**校验（上限 30/25/15），而 SCHEMA.md §2 的文字叙述容易被读成"研究主题/方法"文本字段。本次首次生成时按文本填入随即被校验拒绝，改为分数后通过；研究问题与方法文本因此只能落在本 notes 附录A（`_work/staged_meta.json` 同源）。建议在 SCHEMA 中给这三列加一句"数值评分，非文本"的说明。

## 附录A：新记录的研究问题与方法要点（逐条）

字段来源：`topic`/`method` 为编者在本次执行中依据**实际读到的摘要**（L1）或**仅题名**（L0）写成，L0 条目已标注"标题级"，不得当作方法已核。

| 临时ID | 读级 | 类别/方向 | 研究问题 | 方法要点 | 精读优先级 |
|---|---|---|---|---|---|
| TMP-2026-12-15-B01-0001 | L1 | B／R03,R07 | LiDAR+相机 3D 全景分割在真实域偏移下的无监督域适应；既有伪标签策略在全景/多模态设置下失效 | 首个 mm-3DPS 的 UDA 研究：分析伪标签 + 多模态骨架的失效原因，构建适配全景多模态的域适应流程 | P1 |
| TMP-2026-12-15-B01-0002 | L1 | B／R05,R08 | 严重模态缺失下视觉-语言预训练模型的学习失衡：优化被"重建样本"主导，缺失模态贡献被压制 | 锚点引导的梯度对齐，在缺失条件下重新平衡各模态梯度贡献，而非仅重建缺失模态 | P1 |
| TMP-2026-12-15-B01-0003 | L1 | B／R05 | 多模态大模型中视觉-文本模态错配：模态特有表示错位与特有细节耗散 | 模态特定对齐（modality-specific alignment）在保留特有信息的同时缓解模态冲突 | P2 |
| TMP-2026-12-15-B01-0004 | L1 | B／R05,R08 | 各模态缺失概率不同（imbalanced missing rates）导致表示学习与梯度动态失衡 | 模型无关的训练过程框架，按缺失率重新平衡各模态贡献 | P1 |
| TMP-2026-12-15-B01-0005 | L1 | B／R06,R08 | 多模态语义分割在传感器数据不完整/退化/缺失时的鲁棒性下降 | RobustSeg：反馈式自蒸馏两阶段教师-学生框架 + 混合原型蒸馏（跨模态与模态特有知识）+ 主导模态选择 | P1 |
| TMP-2026-12-15-B01-0006 | L1 | B／R01 | 缺少 3D 视觉基础模型时，如何把 2D 自监督视觉先验用于 3D 体素分割 | 通胀式（inflation）适配把 DINOv3 的 2D 表征迁入 3D 分割模型，实现数据高效与形态保真 | P1 |
| TMP-2026-12-15-B01-0007 | L1 | B／R08 | 3D 扫描采集昂贵，能否仅用无 3D 传感器的视频重建点云做 3D 自监督预训练 | LAM3C（拉普拉斯感知多层 3D 聚类 + Sinkhorn-Knopp）在视频生成点云上自监督；发布 RoomTours（约 49,219 场景） | P2 |
| TMP-2026-12-15-B01-0008 | L1 | B／R05,R07 | 传感器与环境损坏下 LiDAR 语义分割的鲁棒性 | 几何内点判别驱动的测试时训练，作为伪标签/归一化统计类 TTA 的补充 | P2 |
| TMP-2026-12-15-B01-0009 | L1 | B／R01,R07 | 开放词表 3D 语义分割中几何信息利用不足 | 分层几何引导把几何先验注入开放词表 3D 分割流程 | P2 |
| TMP-2026-12-15-B01-0010 | L1 | B／R03 | 语义场景补全中图像与点云的多模态频域分解融合 | 频域分解多模态网络，按频带分别建模细节与结构并融合 | P1 |
| TMP-2026-12-15-B01-0011 | L1 | B／R03,R05 | 点云分析中如何按模态可靠性自适应融合多模态信息 | 以贝叶斯分布建模模态特征并按不确定性自适应加权 | P2 |
| TMP-2026-12-15-B01-0012 | L1 | B／R03,R04 | 用已标定多视图图像修复不完整/含噪体素（多视图条件体素精化） | Image Index 为 2D token 提供显式 3D 空间接地；Correctional Flow 学体素精化轨迹；Hybrid Stream Transformer 做跨模态融合 | P1 |
| TMP-2026-12-15-B01-0013 | L1 | B／R02 | 查询驱动的 3D/4D 点云分割中的长短期记忆与时空一致性 | 长短期记忆召回 + 时空一致性模型 | P3 |
| TMP-2026-12-15-B01-0014 | L1 | B／R08 | 预训练点云模型的测试时训练适配成本 | 低秩测试时训练，仅更新低秩子空间以适配新域 | P3 |
| TMP-2026-12-15-B01-0015 | L0 | A／R02,R05 | 大规模点云语义分割中超级点图的分割质量差异引入图噪声，影响聚合可靠性 | 可靠性感知的超级点图学习，并在室内/移动/机载三类 benchmark 上评测（摘要未获取，细节未核） | P1 |
| TMP-2026-12-15-B01-0016 | L0 | B／R02,R08 | 类别部分监督（partially category-supervised）下的点云分割统一框架 | 统一的部分类别监督分割框架（仅标题级，方法细节未核） | P2 |
| TMP-2026-12-15-B01-0017 | L0 | B／R07 | 机载 LiDAR 点云语义分割在持续变化的域下的测试时适应 | 持续测试时适应（continual TTA）框架（仅标题级） | P2 |
| TMP-2026-12-15-B01-0018 | L0 | B／R05 | 多模态融合何时有益、何时有害：模态协同与跨场景可迁移性（红树林树种制图） | 系统性实验分析模态协同与负迁移的条件（仅标题级） | P1 |
| TMP-2026-12-15-B01-0019 | L0 | B／R03,R05 | 多模态遥感语义分割中的模态冲突与可靠性差异 | 冲突感知 + 语言先验的模态可靠性融合（仅标题级） | P1 |
| TMP-2026-12-15-B01-0020 | L1 | C／R04,R05 | 地面点云分割标注昂贵，如何用 LiDAR 视角的特征增强与不确定性做半自动标注 | 特征增强 + 不确定性感知的标注流水线（人机协同标注） | P3 |
| TMP-2026-12-15-B01-0021 | L1 | C／R02 | 城市级建筑立面点云语义与实例分割的数据规模与标注缺失 | 发布城市级建筑立面点云数据集并给出语义/实例分割评测 | P3 |
| TMP-2026-12-15-B01-0022 | L1 | B／R05 | LiDAR 点云分割的分布外检测中能量分数不可靠 | 相对能量学习，改善 OOD 分数的可分性 | P2 |
| TMP-2026-12-15-B01-0023 | L0 | B／R01,R03 | 多模态遥感语义分割中如何参数高效地利用 SAM2 等基础模型与频域先验 | 协作 LoRA + 频域先验的 SAM2 适配（仅标题级） | P2 |
| TMP-2026-12-15-B01-0024 | L0 | B／R03,R05 | 退化环境下 LiDAR-惯性-视觉多传感器融合的退化感知 | 退化感知的多传感器融合权重选择（仅标题级） | P3 |
| TMP-2026-12-15-B01-0025 | L0 | B／R03 | 遥感影像细粒度多模态全景感知中的跨模态一致性 | 自适应一致性学习（仅标题级） | P3 |
| TMP-2026-12-15-B01-0026 | L0 | A／R01,R03 | RGB-D 语义分割中如何以参数高效方式引入点云几何与位置编码 | 点云几何 + 位置编码的参数高效 RGB-D 分割（仅标题级） | P1 |
| TMP-2026-12-15-B01-0027 | L0 | A／R02 | 点云分割的边界模糊与语义-几何各向异性融合 | 语义与各向异性热扩散场融合的边界感知分割（仅标题级） | P1 |
| TMP-2026-12-15-B01-0028 | L0 | B／R08 | 标注有限时用扩散模型做点云分割的自适应语义信息融合 | 扩散模型中的自适应语义信息融合（仅标题级） | P2 |
| TMP-2026-12-15-B01-0029 | L0 | B／R05 | 多信号流式 LiDAR 分割的可信度审计与错误修复 | 反事实审计 + 修复的信任感知框架（仅标题级） | P2 |
| TMP-2026-12-15-B01-0030 | L0 | B／R02,R03 | 点云的双空间（欧氏/双曲）特征表示与融合 | Gromov 双曲性引导的双空间融合网络（仅标题级） | P3 |
| TMP-2026-12-15-B01-0031 | L0 | B／R03,R04 | CT 与点云两种模态之间的空间对应与对齐（骨转移瘤分割） | 最优传输引导的跨模态对齐（仅标题级） | P2 |
| TMP-2026-12-15-B01-0032 | L0 | B／R03,R06 | 模态不对称/缺失条件下的高效 3D 肿瘤分割融合 | CT 辅助 PET 的非对称融合网络（仅标题级） | P2 |
| TMP-2026-12-15-B01-0033 | L0 | B／R07 | 跨站点少样本 3D 医学点云分割 | 跨站点少样本分割网络（仅标题级） | P3 |
| TMP-2026-12-15-B01-0034 | L1 | B／R03,R05,R06 | LiDAR-相机融合 3D 全景分割在相机退化/失效时可靠性骤降（融合引入新的失效模式） | 在 2D 距离视图中做不确定性感知融合，按相机可靠性降低其贡献 | P1 |
| TMP-2026-12-15-B01-0035 | L1 | A／R06,R03 | 既有融合需推理时同步多模态；如何在不使用相机时保留跨模态互补 | 证据式跨模态潜在生成：训练期把图像先验迁入潜在空间，推理仅用 LiDAR；用证据理论处理跨模态错位 | P1 |
| TMP-2026-12-15-B01-0036 | L1 | A／R03,R04 | 稀疏 3D 点云与稠密 2D 图像网格的结构错配阻碍跨模态融合 | 跨结构对齐 + 双向跨模态注意力 + 2D-3D 一致性约束 | P1 |
| TMP-2026-12-15-B01-0037 | L1 | B／R01,R08 | 跨模态自监督预训练中 2D-3D 交互不足、上下文信息丢失 | 面向 LiDAR 点云的跨模态自监督学习，利用图像的细粒度语义与远距离信息 | P1 |
| TMP-2026-12-15-B01-0038 | L1 | B／R02 | 密度尺度与位姿变化使点云局部特征提取不稳定 | 数据域归一化（DDNorm）稳定局部特征 | P2 |
| TMP-2026-12-15-B01-0039 | L1 | B／R07 | 3D 点云分割测试时适应中的域差与类不平衡导致的训练不稳定 | 显式几何桥的测试时适应框架 | P2 |
| TMP-2026-12-15-B01-0040 | L1 | B／R03 | 大规模 3D 场景中尺度差异与 LiDAR 稀疏非均匀采样下的多模态几何融合 | 自适应几何融合，按几何/尺度调整融合方式 | P2 |
| TMP-2026-12-15-B01-0041 | L1 | B／R01,R08 | 3D 标注数据规模有限时，预训练-微调范式在点云上的收益未被充分挖掘 | 用大规模渲染图像预训练点云主干，再微调到 3D 任务 | P1 |
| TMP-2026-12-15-B01-0042 | L1 | B／R08 | 扩散模型用于点云语义分割时逆向扩散步数过多、推理慢 | 双条件扩散 + 噪声标签嵌入加速去噪，把扩散用于生成点标签 | P3 |
| TMP-2026-12-15-B01-0043 | L1 | B／R02,R08 | 点云不规则稀疏与全局上下文计算代价高 | 动态图卷积 + 线性复杂度核化注意力（kernelized graph transformer） | P2 |
| TMP-2026-12-15-B01-0044 | L1 | B／R04,R05 | 把图像语义以硬标签注入点云时，对投影残差与误分过度敏感 | Soft PointPainting（邻域语义概率聚合）+ 熵门控融合，按不确定性降权 | P1 |
| TMP-2026-12-15-B01-0045 | L1 | B／R04 | 无标定 LiDAR-相机外参标定中，固定体素下采样导致结构信息损失与优化代价高 | 用图像实例掩码引导自适应体素尺寸 | P3 |
| TMP-2026-12-15-B01-0046 | L1 | B／R01,R02 | LiDAR 点云过分割中语义类别与几何结构不对齐 | 用 SAM 构造大规模过分割数据集并做知识蒸馏，把 2D 分组知识迁到点云 | P2 |
| TMP-2026-12-15-B01-0047 | L1 | B／R02,R08 | 距离视图方法在全分辨率下获取全局上下文的计算代价 | 轻量混合 Vision Mamba 主干做全分辨率距离图分割 | P3 |
| TMP-2026-12-15-B01-0048 | L1 | B／R03 | 道路分割中 CNN 上下文关系建模不足与 LiDAR-相机模态鸿沟 | 高分辨率早期层融合的 LiDAR-相机网络 | P3 |
| TMP-2026-12-15-B01-0049 | L1 | B／R03,R05 | 投影式 LiDAR-相机融合对稀疏回波、遮挡与位姿不确定性的脆弱 | 图像空间语义不确定性约简 + 标定对齐 + 稠密多帧表示生成 | P3 |
| TMP-2026-12-15-B01-0050 | L1 | B／R03,R08 | 自动驾驶语义分割中弱势道路使用者检出与类别不平衡 | 分层相机-LiDAR 融合：Swin 多尺度编码 + 轻量 FPN 残差解码，2D 透视域多尺度几何线索融合 | P2 |
| TMP-2026-12-15-B01-0051 | L1 | B／R02 | 点云语义分割主流仍是卷积+局部/窗口注意力的 U-Net 结构，缺少统一骨干 | 证明非层次化原生 ViT 可用于车载点云语义分割，并给出关键适配设计 | P2 |
| TMP-2026-12-15-B01-0052 | L1 | B／R02 | 点云分割需同时刻画细粒度局部几何与全局场景结构，而全局上下文仅靠跳连传递不足 | 把点 Transformer 与小波神经算子结合以在编码解码中传递全局上下文 | P3 |
| TMP-2026-12-15-B01-0053 | L1 | B／R01,R07 | 3D LiDAR 分割在域偏移下同时做广义类别发现与测试时适应（GCD-TTA）易发生特征坍塌 | 引入 2D 基础模型先验缓解特征坍塌（仅摘要级） | P2 |
| TMP-2026-12-15-B01-0054 | L1 | B／R05 | 数据多维不确定性使 LiDAR 分割在开放场景出现高置信误判 | 不确定性量化 + OOD 感知的分割框架（摘要级） | P2 |
| TMP-2026-12-15-B01-0055 | L1 | B／R01,R08 | 训练点云分割同时缺场景、缺点级标注、且缺对应 2D 图像序列的三重数据不足 | 用开放词表图像分割生成伪标签，实现 3D 点云分割的数据高效训练（摘要级） | P2 |
| TMP-2026-12-15-B01-0056 | L1 | B／R02,R03 | 投影式点云分割在投影时聚合多点遮蔽几何差异，且局部特征限制跨扫描空间关系建模 | 射线对齐 + 扫描感知的融合网络（摘要级） | P2 |
| TMP-2026-12-15-B01-0057 | L1 | C／R04,R08 | 点云逐点标注昂贵，能否用语料/图像标注迁移为 3D 伪标签 | 把 2D 图像注释迁移为点云伪真值并评估（学位论文，DiVA 公开版） | P3 |
