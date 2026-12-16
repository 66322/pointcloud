# v2.2 修订与校验记录

修订时间：2026-12-15。本记录只证明结构契约与流程可执行，**不是**文献真伪核验或覆盖完成声明。

## 1. 版本与快照

| 检查 | 结果 |
|---|---|
| v2.1 全量快照 | `archive/v2.1/`（23 个文件：README/RULES/SCHEMA/VENUES/SEARCH_QUERIES/VALIDATION/PROTOCOLS/CHANGELOG/COVERAGE/INDEX/CANDIDATES/RESEARCH_NOTES + templates + validate.py） |
| v2.0 原版 | 仍在 `archive/paper-research-v2.md`，未动 |
| B01 批次原始文件 | 未改动（`batches/2026-12-15-B01/` 1655 行 raw/screened 与 49+8 暂存记录保持原样） |
| 正式索引 | `INDEX.md`、`CANDIDATES.md`、`COVERAGE.csv` **未改动**；本批未合并 |
| 当前版本号 | `KB_VERSION` = 2.2 |

## 2. validator v2.2 变更与测试

新增/加强的检查：

- 批次版本识别：`plan.md schema_version`；缺失或非 2.2 按 **legacy (v2.1)** 契约只读校验（B01 仍可通过）。
- 必需文件：`plan.md / query_log.csv / enumerated_titles.csv / raw_hits.csv / screened.csv / staged_index.md / staged_candidates.md / patches.md / notes.md`。
- `query_log.csv`：状态枚举（OK/FAIL/BLOCKED/EMPTY）、`FAIL` 必须带原始错误、可见数/报告总数为整数、raw_hits 引用的每个 query_id 必须存在。
- `enumerated_titles.csv`：ordinal 连续、`disposition` 枚举、`route_flags` 非空、directory 来源的 raw 命中必须在该目录中标记 `RECORDED`。
- 七种处置状态与计数：`raw_count/screened_count/include_count/candidate_count/duplicate_count/exclude_count/defer_count/need_abstract_count/need_fulltext_count` 必须与 CSV 行数一致；`DEFER/NEED_*` 不得带 record_id 与分数；**不计入已筛选**。
- 评分列数值性与总分一致性（`score_topic≤40`、`score_method≤30`、`score_venue≤15`、`score_longterm≤15`；有 NA 则 total 必须 NA）。
- 分类合法性：A1–A3/B1–B5/C1/C2/U 与旧 A/B/C 并存；**L0 记录类别只能 U**。
- 证据等级门：Pass1 批次中 `L≥L2` 只有在批次 `cards/<record_id>.md` 真实存在时才接受（本次两篇精读卡通过此门）。
- 根目录：`COVERAGE_METRICS.csv` 整数与层级单调性、`BACKLOG.csv` kind 枚举、`RECALL_TEST_SET.csv` matched∈{Y,N,NA}。

自动化测试（`scripts/test_validate.py`，合成批次写在 `scripts/_selftest/`，用后删除，**不触碰真实批次**）：

```
15/15 cases behaved as expected
```

覆盖用例：v2.2 正确批次通过；notes 计数错、DEFER 带分数、L0 使用具体类别、枚举 disposition 非法、raw 引用未知 query_id、FAIL 无错误文本、目录命中未标 RECORDED、暂存记录无 INCLUDE 来源、raw/screened hit_id 不一致、score_total 不一致、L3 无卡片 → 均被拒绝；L3 有卡片 → 通过；v2.1 legacy 正确批次通过、legacy Pass1 出现 L2 → 拒绝。

## 3. 真实批次校验结果

| 对象 | 结果 |
|---|---|
| 规范库（canonical） | PASS（25 index / 15 candidates / 80 coverage / 18 coverage-metrics / 19 backlog / 21 recall-set） |
| `batches/2026-12-15-B01`（legacy v2.1） | PASS，输出标注 `schema_version=2.1 (legacy)` |
| `batches/2026-12-15-B02`（v2.2 revision） | PASS；1830 raw / 1830 screened；decided=103、undecided=1727；49 staged index + 8 candidates |
| `batches/2026-12-15-B03`（v2.2 pass1） | PASS；646 raw / 646 screened；decided=53、undecided=593；8 staged index + 3 candidates；13 条 WARN（12 FAIL OpenAlex 429 + 1 OK 无 raw hit） |

复现命令（UTF-8 模式，Windows 中文环境必需）：

```
set PYTHONUTF8=1
python scripts/validate.py
python scripts/validate.py batches/2026-12-15-B01
python scripts/validate.py batches/2026-12-15-B02
python scripts/test_validate.py
```

## 4. 召回回归测试（`RECALL_TEST_SET.csv`）

- B01 时点：21 条已知真实论文中 19 条在 B01 枚举来源中找到；B03 补齐后当前回归集为 21/21。
- v2.1 单关键词门控会放行 18/19（**漏 PointCNN++: Performant Convolution on Native Points**）；v2.2 三路召回 19/19。
- 未找到的 2 条（MSCD/PR 2026、FLARES/WACV 2026）是因为**这两个渠道没被枚举**，属覆盖缺口，不是门控问题 —— 已写入 BACKLOG。
- 复现：`python batches/2026-12-15-B02/_work/build_recall.py`（读 B01 缓存，不联网）。

## 5. 明确未验证的事项

- 未做任何全文级的"创新性查重"；两篇精读卡的假设均标注"未查重"。
- `COVERAGE.csv` 状态未更新（仍为 B01 前的 80 行）；覆盖数字只新增在 `COVERAGE_METRICS.csv`，且是**单批口径**。
- 未合并任何记录；`patches.md` 31 处建议仍待用户逐项批准（VERIFIED 24 / PARTIAL 6 / NOT_VERIFIED 1）。
- 校验器不能发现"论文题名与内容不符"或"编造引用"；本批所有文献事实仍依赖所列来源链接人工复核。


## 2026-12-16 复跑记录（清理整合时）

- 在副本上复跑：`validate.py` canonical、B01(legacy)、B02、B03 全部 PASS；`test_validate.py` 15/15。
- 未合并 B03 patches；`COVERAGE.csv` 状态未更新；仅结构校验，不代表事实核验或覆盖完成。
