# 固定输出契约 v2.2

## 1. 统一记录（INDEX / CANDIDATES / staged_*）

同一 Markdown 表头、单记录单行，位于 `<!-- RECORDS:START -->` 与 `<!-- RECORDS:END -->` 之间。单元格不得出现裸竖线（替换为全角｜）、换行或空值；未知统一 `NA`，不把推断值填成已核数据。

| ID | 标题 | 第一作者 | 正式年份 | 渠道 | DOI | 正式链接 | arXiv ID | 类别 | 方向 | P | M | L | C | 代码链接 | 核验日期 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

- ID：原 26-F/P/X、Q、H 永久保留；新记录批次内用 `TMP-批次ID-0001`，批准合并后分配 `L000001` 起的全局流水号；候选转正保留原稳定 ID。ID 不得复用。标题为原始完整标题。
- DOI：裸 DOI（`10.xxxx/…`），不填猜测；正式链接为出版方或正式会议录/正式机构记录 URL；预印本写 arXiv ID（无版本后缀用于去重，版本链写备注）。
- **类别**：主类别取 `A1 A2 A3 B1 B2 B3 B4 B5 C1 C2 U`（定义见 RULES §1.2）；多标签写 `A1+B4`，首个为主类别。**L0 条目只能填 `U`**。
- 方向：以逗号分隔的 R01–R08 或 R-new；未知 NA。
- P：P-UNKNOWN / P-PREPRINT / P-ACCEPTED / P-ONLINE / P-FORMAL / P-WITHDRAWN / P-CORRECTED；继承值不等于本轮确认。
- **M**：M0 未核；M1 单来源定位；**M2 = 出版元数据交叉核验**（两独立来源在题名/DOI/渠道/年份/卷期上一致，**不代表内容、方法或数值已核实**）；MX 冲突。正式引用前需 M2 或明确说明不能交叉核验。INDEX 仅收 P-ONLINE/P-FORMAL/P-CORRECTED 且 M1/M2、有正式年份且正式链接或 DOI。
- L：L0 元数据或未读完摘要；L1 完整摘要；L2 部分正文（须给范围）；L3 全文及主图表；L4 补充材料亦核查。**各级允许输出的内容见 RULES §6.1，越级描述视为契约违规。**
- C：C0 未核；C1 仓库可访问且归属有据；C2 训练/评测配置与权重/许可证审计；C3 经授权实际运行（须有日志）。
- 备注：只写具体信息、来源与待核原因；须包含全文获取状态（`FT_NOT_TRIED / FT_OBTAINED_UNREAD / FT_PARTIAL / FT_READ / FT_UNAVAILABLE`）中的至少一项，或写明未评估。

## 2. 批次目录与文件

批次目录 `batches/YYYY-MM-DD-Bnn/`（Bnn 为当天序号；修订批次同样占一个序号，并在 plan 写 `batch_role: revision`）。

**必需文件**：

```
plan.md  query_log.csv  enumerated_titles.csv  raw_hits.csv  screened.csv
staged_index.md  staged_candidates.md  patches.md  notes.md
```

**按需文件**：`cards/`（Pass2 卡片）、`_work/`（缓存与脚本，需在 notes 登记体积与清理方式）、`coverage_metrics.csv`（本批覆盖分层，可并入根目录同名文件）。

### 2.1 plan.md 固定键

`batch_id`（=目录名）、`batch_role`（pass1 / pass2 / topic / revision）、`schema_version`（2.2）、`execution_date`（YYYY-MM-DD）、`mode`（PASS1/PASS2/TOPIC）。

### 2.2 notes.md 固定键

`raw_count, screened_count, include_count, candidate_count, duplicate_count, exclude_count, defer_count, need_abstract_count, need_fulltext_count, stop_code`。前六个按 CSV 实际行数；`stop_code` 取 RULES §4 枚举。另有 `decided_count`（=前四项之和）与 `undecided_count`（=后三项之和）可选但推荐。

### 2.3 query_log.csv

`query_id,platform,query_string,filters,time_window,page_or_cursor,visible_count,reported_total,status,error,retrieved_at,unit,notes`

- 每次**真实请求**一行；失败请求同样登记（`status=FAIL`，`error` 写原始错误码/异常名）。
- `reported_total` 为平台报告的总命中数（无则 NA），`visible_count` 为本次实际返回条数。二者差异是覆盖率的直接依据。
- query_id 必须在 raw_hits/screened/notes 中出现一致。

### 2.4 enumerated_titles.csv

`venue,year,source,ordinal,title,first_author,url,route_flags,disposition,record_id,notes`

- **目录全量题名**必须逐条落盘，`ordinal` 从 1 连续编号。
- `route_flags`：实际命中的召回路线，取值含 `T`/`M`/`S` 的组合如 `T+M`，未命中写 `NONE`。
- `disposition`：`RECORDED`（已写入 raw_hits）、`BACKLOG`（进待处理队列）、`EXCLUDED_READ`（已读摘要后排除）、`NOT_APPLICABLE`（如更正/勘误）。**不得留空**。
- `record_id`：已判读并落到记录时的 ID，否则 NA。

### 2.5 raw_hits.csv

`hit_id,query_id,source,venue,year,title,first_author,doi,arxiv_id,url,retrieved_at,source_excerpt`

- 每条可见命中一行，重复不删；`source_excerpt` 用短摘要或原始可见文本（遵守版权）。
- 继承自其它批次的真实命中允许复用，但必须在 `notes.md` 写明来源批次与缓存文件路径（含哈希），且**禁止**为了凑数制造命中。

### 2.6 screened.csv

`hit_id,record_id,decision,reason,category,directions,p,m,l,c,score_topic,score_method,score_venue,score_longterm,score_total,score_reason,ft_status,source_locator`

- 每个 raw hit 恰好一行。`decision ∈ INCLUDE / CANDIDATE / DUPLICATE / EXCLUDE / DEFER / NEED_ABSTRACT / NEED_FULLTEXT`。
- `EXCLUDE` 的 `record_id=NA` 且 `reason` 必须写明依据与读级（L0/L1）。`DEFER/NEED_*` 的 `record_id=NA`，并须在 BACKLOG 有对应项或聚合项。
- **评分列一律为数值**（不是文本）：`score_topic`≤40、`score_method`≤30、`score_venue`≤15、`score_longterm`≤15；`score_total` 仅在四项齐全时填写且等于四项之和，否则 `NA`。文字说明放 `score_reason`。
- `ft_status ∈ FT_NOT_TRIED / FT_OBTAINED_UNREAD / FT_PARTIAL / FT_READ / FT_UNAVAILABLE / NA`。
- Pass1 不得新声称 L2/L3/L4 或 C2/C3。

### 2.7 根目录累进文件

| 文件 | 字段 | 说明 |
|---|---|---|
| `COVERAGE.csv` | venue,year,status,batch_id,query_ids,scope,raw_count,screened_count,updated_at,notes | 状态 NOT_STARTED/PARTIAL/SEARCHED/TOC_CHECKED/BLOCKED/NO_EVENT/NOT_RELEASED；只表示"计划查询范围已执行"，不代表筛选完成 |
| `COVERAGE_METRICS.csv` | venue,year,batch_id,directory_total,enumerated_recorded,task_route_hits,mechanism_route_hits,title_screened,abstract_screened,metadata_verified_m2,fulltext_read,screened_decided,deferred,needs_abstract,needs_fulltext,updated_at,notes | 五级覆盖拆分，数字来自实际文件行数 |
| `BACKLOG.csv` | item_id,batch_id,kind,venue,year,query_id,cursor_or_page,subject,status_needed,next_action,priority,created_at,notes | 未完成筛选与分页续扫队列；kind ∈ PAPER / PAGINATION / FULLTEXT / VERIFY |
| `RECALL_TEST_SET.csv` | recall_id,existing_id,title,expected_year,expected_venue,task_type,expected_routes,matched,matched_via,evidence,mismatch_reason,tested_at | 已知真实论文的召回回归集 |

- 每个文件 UTF-8、逗号分隔、RFC4180 引号转义、未知 `NA`、非空。
- 覆盖状态由实际检查范围决定；零结果只在 notes 记录，不能标 TOC_CHECKED。

## 3. 安全合并

1. 合并前读取两个正式表与已批准批次；按 DOI（大小写归一、剥离 URL）→ arXiv 基础 ID → Unicode NFKC/去标点/大小写归一标题+第一作者+年份匹配；标题或作者缺失只作人工复查线索；会议扩展期刊版非同一研究版本需关联并单列。冲突不自动合并。
2. 用户确认后只允许一个写入者；同一时间其他批次只写自己的目录。先备份 INDEX、CANDIDATES、COVERAGE、COVERAGE_METRICS、CHANGELOG（或独立分支）；提交前检查是否有他人改动。禁止并发覆盖，禁止自动提交远端。
3. 新记录仅追加于 `RECORDS:END` 前，不改表头、不重排历史；已有字段修正/晋升/撤回经 patches 审批，保留稳定 ID 和历史快照；迁移时源表移除同一 ID 并写日志，不能两表重复。分配新全局 ID 并记录 TMP→ID 映射。
4. 更新覆盖与 CHANGELOG；运行 validator；校验错误先修复，不以绕过校验完成合并。用户可审阅 diff 后再提交。批次原始文件应保留（即使排除），不覆盖；后续更正用新批次或补丁。

## 4. 版本与兼容

- 根目录 `KB_VERSION` 文件记录当前版本号；批次 `plan.md` 必须写 `schema_version`。
- validator 对缺少 `schema_version` 或无新列的**历史批次**（v2.1 及更早）按旧契约只读校验，并在输出中标注 `legacy batch`，不强制补字段。
- 正式表（INDEX/CANDIDATES）在 v2.2 期间保持 17 列不变；类别字段允许旧值 `A/B/C/NA` 与新分类共存，合并时逐步迁移，迁移需 patch。
