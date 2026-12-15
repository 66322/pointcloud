# 图像与点云语义分割文献调研 v2.1

这是可直接交给 AI Agent 的科研文献库（不是已安装 Skill）。规则、渠道、数据、模板、批次日志分离。原 v2.0 完整保留在 archive，不在常规执行时加载。研究主线开放，核心是图像辅助与纯点云逐点语义分割；可借鉴其他领域。

## 按需读取

| 任务 | 必读文件 | 输出 |
|---|---|---|
| Pass1 广搜 | RULES、SCHEMA、VENUES、SEARCH_QUERIES、COVERAGE；读取 INDEX/CANDIDATES 去重 | 单独批次原始命中、筛选、建议新增与日志 |
| Pass2 常规阅读/精读 | RULES、SCHEMA、目标ID记录、PROTOCOLS、对应模板；必要时查真实论文和项目 | cards/ID.md（批准前放批次目录）、字段修订建议 |
| 专题创新查重 | RULES §6、SEARCH_QUERIES、相关卡片/原文、RESEARCH_NOTES | 证据矩阵与可证伪假设，不执行实验 |
| 合并 | SCHEMA §4、两索引、覆盖、日志、批准的批次 | 稳定ID、可审阅diff、校验 |

首次建议试跑：2026年 CVPR、ISPRS JPRS、Information Fusion 三个渠道单元 + 开放式任务检索。不限制录入数量；按 RULES 的单元/请求预算停下，保存所有可见命中及游标，先不写正式索引。默认只做Pass1；用户确认后再做Pass2。运行 `python scripts/validate.py` 检查现有数据，也可 `python scripts/validate.py batches/YYYY-MM-DD-Bnn` 检查批次格式。脚本不联网、不安装依赖、不写索引，不能替代科研事实审查。

## 当前状态

- 已迁移原25条正式出处初筛记录（M1，不等同独立双源验证）、7条待核、8条历史基线，保留原ID；未完成2025/2026系统检索。
- 51个国际会议、106个国际期刊、19个中文期刊，共176个渠道；P0 40个、初始覆盖矩阵80行。名单为开放监测，不是固定白名单，不宣称全部高质量同一等级。
- 直接启动用 `START_HERE.md` 的提示词。批次模板位于 templates/batch；不把空模板或测试数据算作真实检索结果。
