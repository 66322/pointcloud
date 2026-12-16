# 文献库变更日志

## 2026-12-15 B03 与 2026-12-16 综合报告/审计（清理整合时补记）

- 新增 B03 批次：CVPR 2025 / ICCV 2025 / WACV 2026 全量目录枚举 6,403 条；12 刊 Crossref 回补 300 条；646 raw/screened，staged 8+3；13+2 条 patches 待用户批准（未改 INDEX/CANDIDATES/COVERAGE）。
- 新增 22 文件阅读/核验卡（15 张 L3/L4、5 张 L2、2 份 L1；含 B02 两张重核卡，B02 原件保留）；新增 6 份综合报告（EXECUTIVE_SUMMARY、LITERATURE_SURVEY_REPORT、RESEARCH_SYNTHESIS、METHOD_COMPARISON、BASELINE_CANDIDATES、RESEARCH_OPPORTUNITIES）。
- `THESIS_IMPROVEMENT_ROADMAP_20261216`（`60d841f`）与 `CODE_EXPERIMENT_FORENSIC_AUDIT_20261216`（`4fa9a01`）：清理后在 `main` 中移至 `docs/audits/`，与本目录分离；本地新增《研究方案与代码实现一致性复核_20261216》同目录并存。
- 验收：`validate.py` 全 PASS、`test_validate.py` 15/15、召回 21/21。


## 2026-12-15 v2.2

- v2.1 全量快照保留于 `archive/v2.1/`（23 个文件，含 RULES/SCHEMA/VENUES/SEARCH_QUERIES/validate.py/模板/索引）。本次未改动 INDEX、CANDIDATES、COVERAGE 与 B01 批次原始文件。
- 依据 B01 真实试跑暴露的问题修订：新增三路召回（T/M/S）并禁止单关键词门控排除；新增 `DEFER / NEED_ABSTRACT / NEED_FULLTEXT` 未完成状态且不计入已筛选；新增 `enumerated_titles.csv`（目录全量逐条处置）与 `query_log.csv`（可机核请求日志）；Pass1 初筛评分与 Pass2 精读评分分离并改用 `score_*` 数值列；类别细分为 A1–A3/B1–B5/C1/C2/U 且 L0 只能填 U；新增 L0–L4 输出内容约束与断言禁令；M2 明确为仅元数据交叉核验。
- 新增文件：`SOURCE_ROUTING.md`（渠道权威源路由）、`ACCESS_POLICY.md`（操作边界 + 2026-12-15 ACL 变更只读核查）、`RECALL_TEST_SET.csv`（已知论文召回回归集）、`BACKLOG.csv`（未完成筛选与分页队列）、`COVERAGE_METRICS.csv`（五级覆盖）、`KB_VERSION`。
- `scripts/validate.py` 重写为 v2.2：校验查询日志与枚举完整性、七种处置状态与计数、评分列数值性、覆盖指标与 notes 声明一致性；对无 `schema_version` 的历史批次按 v2.1 契约只读校验。新增 `scripts/test_validate.py` 正反测试。
- 本轮未合并任何索引、未改实验代码、未启动训练、未创建定时任务；未再执行任何权限变更。

## 2026-12-15 v2.1

- 原 v2.0 原样保留 archive/paper-research-v2.md；拆分规则、渠道、关键词、字段契约、索引、协议、覆盖、精读模板、批次记录。旧 ID 不重编号，新ID与年份独立。迁移25+7+8条；历史 H 与 Q 均进入候选；未重新验证其余元数据，既有L/C未知保守降为L0/C0，不把初筛描述当全文证据。
- 补51个国际会议/106个国际期刊/19个中文期刊清单；P0 40，2025/2026共80个初始覆盖单元；新增渠道为监测候选，未逐一核查评级与届次。
- 定向复核 DITR 的 arXiv、机构、项目、作者仓库与模型权重页（模型许可证 AGPL-3.0；代码许可证仍待审计）；LitePT 多个作者来源指向 prs-eth/LitePT，补arXiv、权重、CVF补充材料；主文CVF页未定位。IPFP 从CVF摘要片段明确支持纯LiDAR推理，仍不声称完整摘要阅读。MFINet DOI 10.1609/aaai.v40i10.37723 解析失败，仅保留线索；不改成已核值。DITR本地复现证据本轮未查仓库具体路径/commit/run，不宣称C3。
- 引用 nature-skills 的流程思想已转化为本地独立规则；历史参考链接和 blob SHA 在原版 archive 保留，仅溯源，不是运行依赖。未安装、执行第三方代码。无联网脚本依赖。
- 不创建虚假raw_hits；本次只建设文献库和结构校验，不声称完成新一轮系统检索。已有 CVPR/3DV 定向查找记录标 PARTIAL，其余P0覆盖待启动。新增数据集基线卡的协议须按论文实际使用核对。
