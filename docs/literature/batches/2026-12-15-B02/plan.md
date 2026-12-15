# 批次计划

- batch_id: 2026-12-15-B02
- batch_role: revision
- schema_version: 2.2
- execution_date: 2026-12-15
- mode: PASS1
- 任务性质：v2.2 修订后的 **B01 补充复核批次**。不重新检索已覆盖单元，不制造新命中；把 B01 已下载的真实目录/枚举数据按 v2.2 三路召回重新处置，修复 B01 中"未判读却记 EXCLUDE""目录 4042 条只落 300 条"等问题。
- 时间窗、渠道×年份、检索来源、纳排标准：沿用 B01 的三个单元（CVPR 2026、ISPRS JPRS 2026、INFFUS 2026）+ 开放渠道；来源为 B01 已落盘的 CVF 官方目录（4042）、OpenAlex JPRS（540）、OpenAlex INFFUS（834）、B01 原始命中（1655）与检索日志。本轮**新增网络请求仅用于门控分层抽样复核（20 次 CVF 论文页取摘要）**。
- 预算（请求、页、单元、时间、引文轮次、Pass2篇数）：新增请求上限 25（实际 20）；页数不计（无分页抓取）；引文扩展 0 轮；Pass2 另起批次（本批只登记 FULLTEXT 队列）。
- 三路召回计划（T 任务 / M 机制 / S 开放语义）：对三个单元的每一条目录题名计算 T/M/S 标记，结果写入 `enumerated_titles.csv` 的 `route_flags`；T 路命中且未在 B01 落盘的题名补录进 `raw_hits.csv`（来源为 B01 缓存文件，非新请求）。
- 目录枚举计划（渠道、年份、权威源、预计条数）：CVPR 2026 / CVF Open Access / 4042；ISPRS JPRS 2026 / OpenAlex S173339282 / 540；INFFUS 2026 / OpenAlex S7560371 / 834。
- 计划查询族、初始 query_id 与范围：沿用 B01 的 17 个检索式（q_cvpr2026_toc、q_cvpr26_pc/lidar/mmseg/3dscene/robust、q_jprs2026_toc、q_inffus2026_toc、q_open26_pcseg/fusion/missing/align/backbone/freq、q_arxiv26_pcseg/fusion/missing），另加三个缓存重扫 query_id（q_b02_recover_cvpr/jprs/inffus）与一个抽样复核 query_id（q_b02_sample_gate）。
- 召回自检（RECALL_TEST_SET 用法与通过标准）：用仓库根 `RECALL_TEST_SET.csv` 21 条已知真实论文检验；通过标准为"在已枚举来源中出现的已知论文必须被三路召回捕获"，并单独报告未枚举渠道导致的失败。
- 执行边界及写入目录（见 ACCESS_POLICY.md）：仅写 `batches/2026-12-15-B02/`、`BACKLOG.csv`、`COVERAGE_METRICS.csv`、`RECALL_TEST_SET.csv`；不修改 INDEX/CANDIDATES/COVERAGE/CHANGELOG 记录行，不修改 B01 原始文件，不做任何权限或系统设置变更。
