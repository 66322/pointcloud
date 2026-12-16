# 批次计划

- batch_id: 2026-12-15-B01
- execution_date: 2026-12-15
- mode: PASS1
- 时间窗、渠道×年份、检索来源、纳排标准: 时间窗 2026-01-01 至 2026-12-15（正式出版年份 2026）；另对 2025 年高相关基线仅作线索记录不系统补扫。计划渠道×年份单元：U1 = CVPR 2026；U2 = ISPRS Journal of Photogrammetry and Remote Sensing（ISPRS JPRS）2026；U3 = Information Fusion（INFFUS）2026；U4 = 不限渠道开放任务检索（含 arXiv 预印本）。检索来源：OpenAlex（主索引，ISSN/venue 过滤 + 主题检索）、Crossref（DOI 注册与正式出处核验）、Semantic Scholar（第二独立索引，若可用）、DBLP（会议录元数据）、arXiv API（预印本）、CVF Open Access（CVPR 正式论文页）。纳排标准：主题须落在 RULES §1 的 R01–R08 或 R-new 内（图像辅助/纯点云逐点语义分割及可迁移机制）；不限制出版机构、CCF 等级、作者或引用量；A/B/C 分流，不以 CCF A 作门槛；元数据无法核验者进 CANDIDATES 或 EXCLUDE 并写明理由。
- 预算（请求、页、单元、时间、引文轮次、Pass2篇数）：请求上限 60 次实际检索/获取；每单元最多浏览 100 条可见命中或 10 页（先到为准）；引文扩展本轮不做（0 轮，Pass1 不滚雪球）；时间预算 45 分钟；本批不做 Pass2 精读，0 篇全文精读。
- 计划查询族、初始 query_id 与范围: Q-VENUE(U1) q_cvpr26_pc、q_cvpr26_mm；Q-VENUE(U2) q_jprs26_pc、q_jprs26_mm；Q-VENUE(U3) q_inffus26_pc、q_inffus26_mm；Q-TASK/Q-FUSION/Q-IMAGE/Q-POINT 开放检索 q_open26_pcseg、q_open26_fusion、q_open26_missing、q_open26_align、q_open26_backbone、q_open26_freq、q_open26_general、q_open26_found、q_open26_distill、q_open26_other；预印本 q_arxiv26_pcseg；核验 q_crossref_verify。实际执行以 notes.md 查询日志为准（含失败与替代）。
- 执行边界及写入目录: 仅写入 `docs/literature/batches/2026-12-15-B01/`（含辅助脚本与原始响应的 `_work/` 子目录）；不修改 INDEX.md、CANDIDATES.md、COVERAGE.csv、CHANGELOG.md；不安装 nature-skills；不启动训练或服务器实验；不访问 GitHub 推送；不创建定时任务。外部不可访问的来源如实记为失败，不虚构命中。
- 检索工具说明: 本会话可用工具为受限 HTTP 抓取（web_fetch）与本地 PowerShell/Python 发起 HTTPS 请求（无机构订阅、无 Web of Science/Scopus/CNKI 授权）。因此以 OpenAlex/Crossref/DBLP/arXiv/CVF 公开接口为主，出版社全文页（ScienceDirect/IEEE Xplore）大概率只能取到元数据或摘要，且不作为必读精读来源。本轮仅做 L0/L1 级阅读，不声称 L2 及以上。
