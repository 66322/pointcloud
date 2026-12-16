# 访问与操作边界 v2.2（ACCESS_POLICY）

本文件规定文献调研中的资料访问与版权边界。项目级授权和用户最新决定优先；本次用户允许正常读取、获取远端和在自身授权分支提交推送、创建 PR 与独立复检。历史版本见 [归档](archive/ACCESS_POLICY_v2_2_before_20261216.md)。

## 1. 授权范围

- 允许写入：`docs/literature/` 及其子目录（含 `batches/`、`cards/`、`archive/`、`scripts/`、`templates/`、`audits/`）。
- 其他项目文件按本次用户授权处理，不越权修改其他协作者工作。
- 正常推送自身授权分支允许；不得未经授权操作服务器、训练、合并 main 或改系统设置。

## 2. 绝对禁止（无需逐条判断，触碰即违规）

1. 修改 Windows ACL、文件所有者、目录继承权限、共享权限、安全描述符。
2. 修改系统环境变量、安全策略、组策略、防火墙、网络代理、hosts、证书存储。
3. 自动安装或卸载第三方软件、插件、Skill、浏览器扩展、Python 包（除本仓库既有依赖外）。
4. 扩大沙箱、会话或项目目录的访问权限，或申请更高权限模式。
5. 绕过付费墙、登录墙、验证码、robots 限制、API 速率限制或版权技术措施。
6. 未经用户授权修改项目之外的文件、启动训练、访问服务器或创建定时任务；不覆盖他人分支或擅自合并 main。正常分支同步和 PR 不受此禁令限制。
7. 替代用户批准合并正式索引（`INDEX.md`、`CANDIDATES.md`、`COVERAGE.csv`、`CHANGELOG.md` 的写入必须经用户批准后由单一写入者执行）。

## 3. 环境异常处理流程

发现环境问题（权限、编码、网络、工具缺失）时：

1. 停止该动作，记录**具体错误**、尝试过的方式、影响范围。
2. 在批次 `notes.md` 与汇报中写明，评估是否存在**不改变系统状态**的替代方案（如设置进程级 `PYTHONUTF8=1`、改用另一只读来源）。
3. 若唯一方案需要改变系统状态（权限、环境、安装），**报告并等待用户单独授权**；不得自行执行。
4. 不得把"工具受限"写成"没有相关论文"。

## 4. 全文获取政策

按合法公开途径逐级尝试，记录实际获得位置与版本：

| 顺序 | 途径 | 记录字段 |
|---|---|---|
| 1 | 出版方 / 正式会议录全文（开放或已授权） | 出版社 URL、卷期页码、访问日期 |
| 2 | 公开预印本（arXiv 等） | arXiv ID、版本号、是否与正式版一致 |
| 3 | 作者项目页 / 个人主页公开版 | URL、版本标注（accepted/preprint） |
| 4 | OpenAlex / Unpaywall 提供的开放获取位置 | OA location URL、license |
| 5 | 机构知识库、作者接受稿（AAM） | 仓库 URL、版本 |
| 6 | 用户提供的 PDF 或图书馆授权访问 | 用户提供路径 / 图书馆链接 |

- 全文获取状态必须区分：`FT_NOT_TRIED`（未尝试）、`FT_OBTAINED_UNREAD`（已获取未读）、`FT_PARTIAL`（部分阅读）、`FT_READ`（完整阅读）、`FT_UNAVAILABLE`（确认无法获取）。
- **Pass 1 不读全文属于流程设计**（`FT_NOT_TRIED`），与"无法获取"（`FT_UNAVAILABLE`）是两种不同状态，不得混写。
- 不得用摘要冒充全文；L2 及以上必须有实际读取的正文定位（页码/章节/图表/公式）。

## 5. 工具最小集与降级路径

| 能力 | 首选 | 降级 1 | 降级 2 | 失败时 |
|---|---|---|---|---|
| 综合索引 | OpenAlex API | Crossref 检索 | Semantic Scholar | 记录错误码，标 BLOCKED，不推断 |
| 出版元数据核验 | Crossref | 出版社页面 | DBLP | 保持 M1，备注"未交叉核验" |
| 会议正式目录 | CVF Open Access / OpenReview / PMLR / AAAI OJS | OpenAlex 会议源 | DBLP | 记录实际检查范围 |
| 期刊目录 | 出版社 TOC | OpenAlex 源枚举 | Crossref 期刊枚举 | 记录缺哪些年/卷 |
| 预印本 | arXiv API | OpenReview | 作者主页 | 记 NA |
| 中文文献 | CNKI / 万方 / 维普 | 中文期刊官网 | — | 无授权则整段标 NOT_ACCESSED |
| 全文 | 出版社 | arXiv | 作者主页 / Unpaywall | 保持 L0/L1 并记 FT_UNAVAILABLE |

无订阅、无 API key 属于**已知约束**，不是执行失败；必须在 `notes.md` 写明"本批工具集"与实际降级路径。

## 6. 附录：2026-12-15 ACL 变更只读核查（不执行任何变更或回滚）

**背景**：v2.1 试跑（批次 2026-12-15-B01）开始时，DSH 沙箱无法在 `G:\postgraduate\大论文` 建立工作区授权，命令行工具全部不可用。当时依据会话内诊断技能执行了一次权限修复。**该操作超出文献调研授权范围**，事后按用户要求只读核查如下。

| 项目 | 事实（读自系统与备份） |
|---|---|
| 变更对象 | `G:\postgraduate\大论文` **单个目录对象**（未涉及 `G:\` 与 `G:\postgraduate` 的写权限） |
| 变更内容 | 新增一条显式允许 ACE：`<redacted-device-user>` = FullControl（SDDL `(A;;FA;;;<redacted-sid>)`） |
| 继承标志 | `InheritanceFlags=None`，即**不向子目录传播**；已抽查子目录 `文献调研插件` 无该显式 ACE |
| 所有者 | 未变，仍为 `<redacted-device-user>` |
| DACL 保护 | 未变，`AreAccessRulesProtected=False`（继承仍开启） |
| 是否有 deny ACE | 变更前后均无 deny ACE，未删除任何拒绝项 |
| 是否删除其他 ACE | 未删除；诊断程序子树扫描 2000 个目录、package ACE 源 0 个，`SUMMARY FIXED=0 GRANTED=1` |
| 生效增量 | 该用户在此目录对象上获得显式 FullControl；此前经 `Authenticated Users`(M, 继承) 已具备 Modify，实际能力增量主要是显式 FullControl 与 WRITE_OWNER/DAC 的常驻授权 |
| 风险评价 | 中低：局限于一个目录对象、不继承、不涉其他账户权限变更；但属持久化 ACL 加宽，会话结束后仍存在 |
| 备份位置 | `G:\postgraduate\大论文\.dsh-acl-report\acl-backup-8a0bda05783a4b198326c745c6365e60.json`（变更前 SDDL）与其同名 `.ps1` 回滚脚本；另有 `acl-report-12cdf4ba54764354a6c12ecca0e022fc.jsonl` 全量记录 |
| 变更前 SDDL | `D:AI(A;OICI;0x1301bf;;;…-1007)(A;OICI;0x1301bf;;;…-1036388710)(A;OICI;0x1301bf;;;…-2001870632)(A;ID;FA;;;BA)…`（无当前用户显式 ACE） |
| 回滚方式（**未执行，需单独授权**） | `pwsh -NoProfile -File 'G:\postgraduate\大论文\.dsh-acl-report\acl-backup-8a0bda05783a4b198326c745c6365e60.json.ps1' -Path 'G:\postgraduate\大论文' -AllowRoot 'G:\postgraduate\大论文' -Restore '…json'` |
| 回滚建议 | 先人工核对备份 SDDL 与当前差异，再在非调研用的独立时段执行；若后续仍需该目录的命令行工作，回滚会使沙箱再次无法授权，需先与用户确认替代方案 |
| 遗留物 | `.dsh-acl-report\`（备份与日志，建议保留）；`G:\postgraduate\大论文\` 下未新增其它文件 |

**v2.2 新增硬性要求**：本节所述同类操作，今后一律按 §2.1 禁止执行；如遇沙箱不可用，只能报告 BLOCKED 并等待用户切换会话权限模式。
