# 固定输出契约 v2.1

## 1. 统一记录

INDEX.md、CANDIDATES.md、staged_index.md、staged_candidates.md 使用同一 Markdown 表头、单记录单行，位置在 `<!-- RECORDS:START -->` 与 `<!-- RECORDS:END -->` 之间。单元格不得出现裸竖线（替换为全角｜）、换行或空值；未知统一 `NA`，不把推断值填成已核数据。

| ID | 标题 | 第一作者 | 正式年份 | 渠道 | DOI | 正式链接 | arXiv ID | 类别 | 方向 | P | M | L | C | 代码链接 | 核验日期 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

- ID：原26-F/P/X、Q、H 均永久保留；新记录批次内用 `TMP-批次ID-0001`，批准合并后分配 `L000001` 起的全局流水号，不绑定年份；候选转正保留原稳定ID。ID不得复用。新记录标题应为原始完整标题；历史H简称暂保留，补齐后用patch。第一作者为正式作者名；正式年份为YYYY，未正式出版写NA。渠道用VENUES简称或核实后的全称，未核NA；历史H年份线索保留于备注，待核后才填正式年份。
- DOI：裸DOI（10.xxxx/…），不填猜测；正式链接为出版方或正式会议录/正式机构记录 URL；预印本写 arXiv ID（无版本后缀用于去重，版本链写备注）。只有候选发现链接时写入备注及 raw_hits，不将其当正式链接。
- 类别 A/B/C/NA；方向以逗号分隔 R01–R08 或 R-new，未知NA。A候选仍需协议核查；暂定原因写备注。
- P：P-UNKNOWN 未知、P-PREPRINT 预印本、P-ACCEPTED 有录用证据、P-ONLINE 正式在线/Early Access、P-FORMAL 正式卷期或会议录、P-WITHDRAWN 撤回、P-CORRECTED 更正；继承的 P 值是先前来源定位状态，不等于本轮确认。
- M：M0 未核、M1 单来源定位、M2 出版记录及补充来源逐字段一致、MX 冲突。正式引用前 M2 或明确说明不能交叉核验。INDEX 仅 P-ONLINE/P-FORMAL/P-CORRECTED 且 M1/M2、有正式年份和正式链接或DOI；未达条件进 CANDIDATES，撤回保留原ID并记状态/迁移，不算有效正式文献。
- L：L0 仅元数据或未完整阅读摘要、L1 完整摘要、L2 部分正文（范围）、L3 全文及主图表、L4 补充材料亦核查。C：C0 未核、C1 仓库可访问且作者归属有依据、C2 训练/评测配置与权重/许可证审计、C3 经授权实际运行（须有日志）。代码链接独立，C0可有待核链接，C1+必须有来源。核验日期仅填真实本轮实际检查日期，继承未知NA；各维核验日期与证据写备注或卡片。备注只写具体信息、来源及待核原因，不能替代结构字段；在线/卷期/首次发现日期、作者列表、版本及权重、许可证在记录备注或卡片保留。

## 2. 批次目录与 CSV

批次目录 `batches/YYYY-MM-DD-Bnn/`（按当天序号分配），必须包含 `plan.md, raw_hits.csv, screened.csv, notes.md, staged_index.md, staged_candidates.md, patches.md`。文件头模板见 templates/batch。plan.md 必须填写固定键 `batch_id`（同目录名）、`execution_date`（YYYY-MM-DD）、`mode`（PASS1/PASS2/TOPIC）；notes.md 必须填写固定键 `raw_count, screened_count, include_count, candidate_count, duplicate_count, exclude_count, stop_code`，六个计数按CSV实际行数，stop_code 采用 RULES §4 的枚举。即使零命中也保留实际查询日志。CSV 为 UTF-8、逗号分隔、RFC4180引号转义；未知NA，非空；不把工具未返回的记录伪造为原始命中。

raw_hits.csv：`hit_id,query_id,source,venue,year,title,first_author,doi,arxiv_id,url,retrieved_at,source_excerpt`

- hit_id 批内唯一 H0001 起，query_id 对应 plan/notes 的实际检索式，来源、原始URL、日期、题名或原始可见文本必留。每条原始命中独立保留，重复亦不删除；原文片段只记必要短摘要，遵守版权。分页截断或未知总量记录 notes，raw_hits行数只代表实际可见命中。

screened.csv：`hit_id,record_id,decision,reason,category,directions,p,m,l,c,topic,method,evidence,venue_score,feasibility,archival,total,score_reason,source_locator`

- 每个 raw hit 恰好一行；decision=INCLUDE/CANDIDATE/DUPLICATE/EXCLUDE；INCLUDE/CANDIDATE 关联 staged 或现有记录，DUPLICATE 指向主记录，EXCLUDE 的 record_id=NA 且明确理由。类别及状态沿用统一枚举，排除项允许 NA；分数 30/25/15/10/10/10，未知NA，总分仅在全部可计时填写。证据定位含实际来源 URL 或结构定位；评分理由写逐维依据。重复条目不增加唯一纳入数。Pass1 不能新声称高级阅读或代码审计。

notes.md：批次ID、执行日期、模式、计划与实际请求/页/单元预算、查询日志（query_id/平台/实际式/时间窗/范围/返回数或NA/失败/游标）、原始行数与逐decision数、唯一新增/继承/修订数、停止代码与范围、覆盖更新建议、阅读建议、缺口与下一步。数字来自真实文件及工具返回，不补造。原始检索失败也要写查询日志。patches.md 记录现有ID逐字段旧值→新值、原因、证据、日期，候选晋升与撤回必须注明目标文件。

## 3. 覆盖矩阵

COVERAGE.csv 固定字段 `venue,year,status,batch_id,query_ids,scope,raw_count,screened_count,updated_at,notes`。状态 NOT_STARTED / PARTIAL / SEARCHED（计划查询范围已执行，不是全目录） / TOC_CHECKED（明确目录范围已实际检查） / BLOCKED / NO_EVENT（正式证据表明当年无该会议） / NOT_RELEASED（正式证据表明会议录未发布）。状态以实际检查范围决定；零结果只在 notes 记录，不能标TOC_CHECKED。每行渠道×年唯一。P0 先建立初始2025/2026矩阵，此后执行时追加当前年；P1/P2按真实补扫新增。批次仅建议覆盖变化，批准合并后更新；禁止将前期定向检索当全量检查。

## 4. 安全合并

1. 合并前读取两个正式表与已批准批次；按 DOI（大小写归一、剥离URL）→ arXiv基础ID → Unicode NFKC/去标点/大小写归一标题+第一作者+年份匹配；标题或作者缺失只作人工复查线索；会议扩展期刊版非同一研究版本需关联并单列。冲突不自动合并。
2. 用户确认后只允许一个写入者；同一时间其他批次只写自己的目录。先 git diff 并备份 INDEX、CANDIDATES、COVERAGE、CHANGELOG（或使用独立分支）；提交前检查是否有其他人改动。禁止并发覆盖。禁止自动提交远端。
3. 新记录仅追加于 RECORDS:END 前，不改表头、不重排历史；已有字段修正/晋升/撤回经 patches 审批，保留稳定ID和历史快照；迁移时源表移除同一ID并写日志，不能两个表重复。分配新全局ID并记录 TMP→ID映射；同时修复批次引用和卡片路径，不改变 raw_hits 原始文本。
4. 更新覆盖与 CHANGELOG；运行 validator；校验错误先修复，不以绕过校验完成合并。用户可审阅 diff 后再提交。批次原始文件应保留（即使排除），不覆盖；后续更正用新批次或补丁。
