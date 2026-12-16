# 批次实际执行记录

- raw_count: 1830
- screened_count: 1830
- include_count: 62
- candidate_count: 11
- duplicate_count: 30
- exclude_count: 0
- defer_count: 616
- need_abstract_count: 1111
- need_fulltext_count: 0
- decided_count: 103
- undecided_count: 1727
- stop_code: BUDGET
- 执行日期 / 批次ID / 模式：2026-12-15 / 2026-12-15-B02 / PASS1（revision）
- 计划与实际预算、实际覆盖单元：新增网络请求 20（上限 25）；无分页抓取；用时约 40 分钟；单元 = CVPR 2026、ISPRS JPRS 2026、INFFUS 2026 三单元复核 + 开放渠道未判读项入队。
- 本批工具集与实际降级路径（ACCESS_POLICY §5）：OpenAlex / Crossref / CVF Open Access 可用；Semantic Scholar 仍 429、DBLP 仍非 JSON（沿用 B01 结论，本批未重试，记为已知不可用）；出版社全文未访问。
- 来源路由记录（SOURCE_ROUTING §5）：CVPR 以 CVF 官方目录为准（4042，OpenAlex 同年 2753，采 CVF）；JPRS/INFFUS 以 OpenAlex 全量枚举 + Crossref 元数据；Crossref 无 Elsevier 摘要这一约束未变。
- 五级覆盖（目录/题名/摘要/元数据/全文）：见 `coverage_metrics.csv` 与 §覆盖分层。

## 一、本批做了什么（与 B01 的差异）

1. **把目录题名全量落盘**：`enumerated_titles.csv` 5417 行 = CVPR 4042 + JPRS 540 + INFFUS 834 + 1 条"OpenAlex 有、CVF OA 目录无"的题名（独立 source 组）。每条都有 `route_flags`（T/M/S）与 `disposition`，不存在"未记录即消失"。
2. **七种处置状态**：新增 DEFER / NEED_ABSTRACT / NEED_FULLTEXT，且**不计入已完成筛选**。B01 里 1552 条 EXCLUDE 中，凡未读摘要的按 v2.2 重新归入 DEFER 或 NEED_ABSTRACT —— 因此本批 `exclude_count=0`，这不是"没有排除"，而是"没有一条已读摘要的排除"。
3. **T 路补录**：从 B01 已下载的目录缓存中补录 175 条此前被单关键词门控挡掉的 T 路题名（来源为缓存文件，无新请求，见 §证据链）。
4. **门控分层抽样复核**：对 M 层与 NONE 层各抽 10 条，真实取 CVF 论文页摘要判读（20 次请求），结果见 §抽样复核。
5. **召回回归测试**：对 21 条已知真实论文跑 `RECALL_TEST_SET.csv`，量化 v2.1 gate 与 v2.2 三路召回的差异。
6. **31 处字段修订逐项复核**：见 `patches.md`（VERIFIED 24 / PARTIAL 6 / NOT_VERIFIED 1）。

## 二、查询日志（汇总；明细见 query_log.csv）

| query_id | 来源 | 范围 | 可见数/报告总数 | 状态 |
|---|---|---|---|---|
| q_cvpr2026_toc | CVF | CVPR2026?day=all | 4042/4042 | OK |
| q_cvpr26_pc / q_cvpr26_lidar / q_cvpr26_mmseg / q_cvpr26_3dscene / q_cvpr26_robust | OpenAlex | CVPR2026 渠道×主题 | 114/50/24/27/90 | OK |
| q_jprs2026_toc | OpenAlex | S173339282 全量 | 540/540 | OK |
| q_inffus2026_toc | OpenAlex | S7560371 全量 | 834/834 | OK |
| q_open26_pcseg | OpenAlex | 不限渠道：point cloud ∧ semantic segmentation | 100（总集 990） | OK（仅第 1 页） |
| q_open26_fusion | OpenAlex | 不限渠道：LiDAR-camera/image-assisted/2D-3D ∧ segmentation | 100（总集 128） | OK |
| q_open26_missing | OpenAlex | 不限渠道：missing modality/incomplete multimodal ∧ segmentation | 100（总集 159） | OK |
| q_open26_align | OpenAlex | 不限渠道：misalignment/reliability/negative transfer ∧ (点云∨分割) | 100（总集 847） | OK（相关度稀释） |
| q_open26_backbone | OpenAlex | 不限渠道：point transformer/点云基础模型/密集视觉特征/特征上采样 | 100（总集 233） | OK |
| q_open26_freq | OpenAlex | 不限渠道：frequency/wavelet/spectral ∧ 点云/LiDAR ∧ segmentation | 100（总集 200） | OK |
| q_arxiv26_pcseg | arXiv | all:"point cloud" ∧ all:"semantic segmentation" | 60 | OK |
| q_arxiv26_fusion | arXiv | all:"LiDAR-camera fusion" ∨ all:"image-assisted point cloud" | 4（2026 年内） | OK（OR 被弱化） |
| q_arxiv26_missing | arXiv | all:"missing modality" ∧ all:"segmentation" | 37 | OK |
| q_crossref_jprs_sweep / q_crossref_inffus_sweep | Crossref | 2026 年卷期 | 498 / 1000（总 1023） | OK |
| q_crossref_verify | Crossref | 14 个 DOI 批量 | 14/14 | OK |
| q_b02_sample_gate | CVF | 分层抽样 20 篇 | 20/20 取到摘要 | OK |
| q_b02_recover_cvpr | 缓存重扫 | CVPR 目录 T 路补录（无新请求） | 0/4042 | OK（cache） |
| q_b02_recover_jprs | 缓存重扫 | ISPRS JPRS 枚举 T 路补录（无新请求） | 0/540 | OK（cache） |
| q_b02_recover_inffus | 缓存重扫 | INFFUS 枚举 T 路补录（无新请求） | 0/834 | OK（cache） |
| q_probe_s2 | Semantic Scholar | — | 0 | FAIL（HTTP 429） |
| q_probe_dblp | DBLP | — | 0 | FAIL（非 JSON） |

## 三、计数与处置

- raw_hits 1830 行 = B01 继承 1655 + T 路补录 175（补录来源：B01 `cvf_cvpr2026_parsed.json` 与 `enum_jprs2026.json` / `enum_inffus2026.json`，均已在 B01 落盘）。
- screened 1830 行，七状态分布：INCLUDE 62 / CANDIDATE 11 / DUPLICATE 30 / EXCLUDE 0 / DEFER 616 / NEED_ABSTRACT 1111 / NEED_FULLTEXT 0。
- **已筛选 103 条（5.6%），未完成 1727 条（94.4%）**。这一比例本身就说明：在 v2.2 口径下，B01 当时宣称的"1552 条 EXCLUDE"里有 1727 条其实是**尚未筛选**。
- INCLUDE 62 条命中对应 **49 条唯一记录**（同一文献被多条查询命中）；CANDIDATE 11 条对应 **8 条唯一候选**。唯一记录数与 B01 一致（49+8），本批未新增收录结论，只做重分类与证据收敛。
- DUPLICATE 30 条均指向现有 19 个正式记录（题名归一化一致）。
- 未完成项已按单元×路线聚合进 `BACKLOG.csv`（12 项，含开放检索分页续扫与全文获取队列）。

## 四、门控分层抽样复核（本批唯一新增的网络取证）

方法：从 CVPR 2026 的 4042 条题名中，用固定种子 `20261215` 随机抽取 **M 层（仅机制路命中）10 条** 与 **NONE 层（三路皆不命中）10 条**，逐篇打开 CVF 官方论文页读取摘要后人工判读（20/20 取到摘要）。

| 层 | 样本 | 与 R01–R08 严格相关 | 弱相关（3D 方法但不属点云分割/图像点云融合） | 无关 |
|---|---|---|---|---|
| M 层（v2.1 gate 会挡掉、v2.2 M 路能召回） | 10 | 0 | 2（SCE-SLAM 单目 SLAM 场景坐标；3DGS 任意分辨率） | 8 |
| NONE 层（连 v2.2 三路都不命中） | 10 | 0 | 1（Faster-GS 高斯泼溅优化） | 9 |

**结论（有边界）**：
1. NONE 层 10 条全部与本研究范围无关 → 按 rule-of-three，NONE 层的严格相关率 95% 上界约 26%，即"三路都不命中的 1399 条 CVPR 题名"里仍可能藏着少量相关论文，**不能宣称已排除**，只能记为 BACKLOG。
2. M 层严格相关率在本样本为 0/10，但 **PointCNN++ 正落在 M 层**（召回回归测试 RC03），说明 M 路的价值是"不漏掉机制型题名"，代价是精度低（约 0–10%）。因此 v2.2 把 M 层定为 NEED_ABSTRACT/DEFER 而非直接判读，并在 BACKLOG 中把 T 路遗留项排在 M/NONE 之前。
3. 两个分层都无法证明"门控安全"，只能给出漏检风险区间。这正是 v2.2 取消"仅凭标题排除"的原因。

## 五、召回回归测试（RECALL_TEST_SET.csv，21 条已知真实论文）

| 指标 | 结果 |
|---|---|
| 在 B01 实际枚举的来源中被找到 | 19/21 |
| v2.1 单关键词门控会放行 | 18/19（**漏掉 PointCNN++**） |
| v2.2 三路召回会捕获 | 19/19 |
| 未被找到的 2 条 | MSCD（Pattern Recognition 2026）、FLARES（WACV 2026）——**这两个渠道本批根本没枚举**，属覆盖缺口而非门控问题 |

复现命令：`python batches/2026-12-15-B02/_work/build_recall.py`（读 B01 缓存，不联网）。

## 六、证据链（补录与缓存）

- 补录题名全部来自 B01 已落盘的 `cvf_cvpr2026_parsed.json`（CVF 全量目录解析结果）、`enum_jprs2026.json`、`enum_inffus2026.json`；本批**没有**为凑数发起新检索。
- 20 次抽样请求的响应缓存在 `_work/raw/`，日志在 `_work/_sample_log.json`。
- 本批 `_work/` 体积约 0.3 MB（不含 HTML 缓存）。

## 七、覆盖分层

| 单元 | 目录总数 | 已落盘枚举 | T 路 | M 路 | 已判读 | 未完成 | M2 核验 | 全文阅读 |
|---|---|---|---|---|---|---|---|---|
| CVPR 2026 | 4042 | 4042 | 328 | 2098 | 见 coverage_metrics.csv | 1727（三单元合计） | 见文件 | 0 |
| ISPRS JPRS 2026 | 540 | 540 | 95 | 373 | 同上 | 同上 | 同上 | 0 |
| INFFUS 2026 | 834 | 834 | 74 | 728 | 同上 | 同上 | 同上 | 0 |

（具体数值以 `coverage_metrics.csv` 为准，本表不重复抄写以免与机器可核文件冲突。）

## 八、对 B01 结论的更正

1. B01 的"EXCLUDE 1552 条"在 v2.2 口径下不成立：其中 616 条应为 DEFER、1111 条应为 NEED_ABSTRACT（本批已改判），剩余为重复/未映射。
2. B01 报告中"唯一明确训练用图像、推理纯点云且处理错位的工作""缺失鲁棒训练在点云侧仍是空档""点云侧尚少显式冲突建模""UP-Fuse 给出可复现的降权机制""TMP-0018 证明图像可能有害" —— 这五处表述**全部撤销**，理由：无全领域查重、L0 条目不足以构成证据、未核全文与源码。相关记录备注已在 `staged_index.md` 中加注更正说明。
3. B01 中 A 类判定过宽（如把 RGB-D 分割列为 A 类直接对照）已按 v2.2 收紧：**L0 条目一律改 U**，A1/A2/A3 只给读了摘要且任务确属逐点语义分割/多模态训练纯点推理的记录（本批 A1=1、A3=1，其余降级）。

## 九、停止代码与断点

- stop_code = **BUDGET**：不是请求预算触顶（20/25），而是**判读吞吐**无法在本轮内完成 1727 条未完成项；继续硬判会造成新的越级结论。
- 断点：`BACKLOG.csv` 12 项（BK0001–BK0012），含 q_open26_pcseg 第 2–10 页、q_open26_align 第 2–9 页、INFFUS Crossref 第 2 页、以及 3 篇 Pass2 全文获取。
- 下一批建议：B03 = T 路遗留 NEED_ABSTRACT 批量取摘要 + Pass2 精读卡；B04 = M 层按优先级抽判 + P0 其他渠道。

## 十、校验结果

见 `scripts/validate.py batches/2026-12-15-B02` 输出（记录于仓库 `VALIDATION.md`）。结构校验只保证字段/计数/引用一致，**不核验文献真伪，也不代表覆盖完成**。

## 十一、Pass 2 全文精读试跑（本批附带，回答"能不能真读懂一篇论文"）

本批在复核之外，实际获取并阅读了 **2 篇全文**，卡片存放在本批 `cards/`（批准前不写入正式 `cards/`）：

| 临时 ID | 论文 | 全文来源 | 读级 | 卡片 |
|---|---|---|---|---|
| TMP-2026-12-15-B02-0005 | RobustSeg（CVPR 2026） | CVF 正式 PDF（11 页，52,021 字符，本地缓存） | **L3** | `cards/TMP-2026-12-15-B02-0005.md` |
| TMP-2026-12-15-B02-0034 | UP-Fuse（RSS 2026） | arXiv:2602.19349 HTML 全文（92,149 字符，含附录） | **L3** | `cards/TMP-2026-12-15-B02-0034.md` |

- 第三篇（Evidential Cross-Modal Latent Generation）在 arXiv 按标题检索 **0 命中**，正式版在付费墙后 → 记 `FT_UNAVAILABLE`，保留在 BACKLOG（BK0008），**不伪造阅读**。
- 两张卡片都写明了"没读到的部分"：RobustSeg 的补充材料、超参逐值、成本/延迟未核；UP-Fuse 的正式 RSS 版排版与公式（HTML 提取后公式为占位）未核、局限章节原文未逐条抄录。
- **卡片真实产生了两个发现**（写进卡 §09/§12，而不是摘要复述）：
  1. RobustSeg 摘要称 MUSES 稳健性 +4.46%，但正文表 1(c)(d) 可读到的 MIT-B2 Mean 差值约 +5.12%，**摘要与表格口径不一致**，卡片因此拒绝引用该数字作为结论 —— 这类冲突只有在读全文时才会暴露。
  2. UP-Fuse 给出了对融合文献的**负面证据**：只优化"相关性"的融合在推理移除相机（L\*）时 PQ 反而比纯 LiDAR 低 4.2–5.0%，即"融合不是免费收益"；这直接支撑本课题"需要应缺失的融合设计"的问题设定，而不是我上一轮那种无证据的概括。
- 阅读质量自检（两卡共同）：未把摘要当全文、未编造公式、未声称可复现、未做"首次/唯一"类断言。
