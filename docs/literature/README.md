# 图像与点云语义分割文献调研 v2.2

这是可直接交给 AI Agent 的科研文献库（不是已安装 Skill）。规则、渠道、数据、模板、批次日志分离。原 v2.0 在 `archive/paper-research-v2.md`，v2.1 完整快照在 `archive/v2.1/`，两者都不在常规执行时加载。研究主线开放：图像辅助与纯点云逐点语义分割，可借鉴其他领域。

## 按需读取

| 任务 | 必读文件 | 输出 |
|---|---|---|
| Pass1 广搜 | RULES、SCHEMA、VENUES、SOURCE_ROUTING、SEARCH_QUERIES、COVERAGE；读 INDEX/CANDIDATES 去重；跑 RECALL_TEST_SET | 目录枚举、查询日志、原始命中、筛选（含未完成状态）、暂存与日志 |
| Pass2 常规/精读 | RULES、SCHEMA、目标 ID 记录、PROTOCOLS、对应模板；必要时查真实论文与项目 | cards/ID.md（批准前放批次目录）、字段修订建议 |
| 专题创新查重 | RULES §6、SEARCH_QUERIES、相关卡片/原文、RESEARCH_NOTES | 证据矩阵与可证伪假设，不执行实验 |
| 合并 | SCHEMA §3、两索引、覆盖与分层指标、日志、已批准批次 | 稳定 ID、可审阅 diff、校验 |

## v2.2 相对 v2.1 的关键变化

1. **三路召回**（任务 T / 机制 M / 开放语义 S）取代单一关键词门控；**禁止**仅凭标题缺任务词就排除论文（RULES §2.1）。
2. **未完成筛选显式化**：`DEFER / NEED_ABSTRACT / NEED_FULLTEXT` 三种状态，不计入"已完成筛选"，并进入 `BACKLOG.csv`（RULES §3.1、SCHEMA §2.6）。
3. **目录全量落盘**：`enumerated_titles.csv` 必须逐条记录正式目录题名及其处置，杜绝"未记录即消失"（SCHEMA §2.4）。
4. **查询可机核**：`query_log.csv` 记录每次真实请求、页码/游标、可见数与平台报告总数（SCHEMA §2.3）。
5. **两阶段评分**：Pass1 初筛（40/30/15/15）与 Pass2 精读（30/25/20/15/10）分离，字段改为 `score_*` 数值列；L0 不强制打满（RULES §5.1）。
6. **类别细分**：A1/A2/A3/B1–B5/C1/C2/U；L0 只能填 U（RULES §1.2）。
7. **证据输出约束**：L0–L4 各级允许写什么、禁止写什么（RULES §6.1）；禁止"唯一/首次/空白"类断言（RULES §6.2）。
8. **M2 明确为元数据交叉核验**，不代表内容核验（SCHEMA §1）。
9. **来源路由**：会议/期刊按 `SOURCE_ROUTING.md` 选权威源。
10. **安全边界**：`ACCESS_POLICY.md` 为硬约束（禁改 ACL/系统设置、禁扩容、禁绕访问限制），并含 2026-12-15 ACL 变更的只读核查记录。
11. **覆盖分层**：`COVERAGE_METRICS.csv` 分别记录目录覆盖、题名筛选、摘要筛选、元数据核验、全文阅读五级。
12. **validator 扩展**：校验查询日志、枚举完整性、处置状态、计数、覆盖指标与声明的一致性，并附正反测试。

## 当前状态

- 25 条正式出处初筛（M1 为主，不等同独立双源验证）、7 条待核、8 条历史基线（v2.1 迁移，原 ID 保留）。
- 176 个监测渠道（51 会议 + 106 国际期刊 + 19 中文期刊），P0 40 个，初始覆盖矩阵 80 行；名单为开放监测，不是固定白名单。
- 已完成 1 次真实 Pass1 试跑（`batches/2026-12-15-B01`，v2.1 契约）与 1 次 v2.2 修订复核批次（`batches/2026-12-15-B02`）。**均未合并进正式索引**。

## 工具最小集与降级

- 可用：OpenAlex、Crossref、arXiv API、CVF Open Access 等公开接口；需授权：Web of Science、Scopus、CNKI/万方/维普；常不可用：Semantic Scholar（限流）、DBLP（偶发非 JSON）。
- 无订阅/无 key 是**已知约束**，按 `ACCESS_POLICY.md` §5 逐级降级并记录，不得因此少报范围。
- 启动提示词见 `START_HERE.md`。
