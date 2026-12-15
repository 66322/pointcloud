# 来源路由 v2.2（SOURCE_ROUTING）

目的：为每类发表渠道指定**权威来源优先级**，避免"OpenAlex 没有就当没有""CVF 与 IEEE 谁为准"这类口径混乱。本文件是检索入口与核验口径，不是质量评级。

## 1. 通用原则

1. **正式目录 > 综合索引**：会议以官方会议录站点为准，期刊以出版社 TOC 为准；综合索引（OpenAlex/Crossref/DBLP）用于补齐元数据、跨渠道发现、引用网络，不能用来否定正式目录里的存在。
2. **两个注册源核验 M2**：DOI 类元数据以 Crossref 为注册权威，OpenAlex 作第二源；两者一致记 M2，只在一处出现记 M1 并写明原因。
3. **索引覆盖率必须实测**：同一渠道在同一年的记录数在不同源可能差 30% 以上（例：CVPR 2026 官方目录 4042 条 vs OpenAlex 2753 条）。每单元必须记录"源 A 条数 / 源 B 条数 / 采用哪个为准"。
4. **预印本不替代正式版**：arXiv 用于早期发现与全文获取；正式发表后 P 与渠道按正式记录填，arXiv ID 保留在字段中。

## 2. 会议类

| 渠道类型 | 首选权威源 | 第二源 | 备注 |
|---|---|---|---|
| CVPR / ICCV / WACV | CVF Open Access（`openaccess.thecvf.com/<VENUE><YEAR>?day=all`） | OpenAlex 会议源、DBLP | 主会与 Workshop（CVPRW 等）分开；CVF 目录含 pdf/html 双链接 |
| ECCV | ECVA（`ecva.net/papers.php`） | Springer LNCS、OpenAlex | 双年制，先确认当年是否举办 |
| NeurIPS / ICLR / ICML | OpenReview（看最终决定）、NeurIPS Proceedings、PMLR | OpenAlex、DBLP | 投稿≠录用，必须查录用决定 |
| AAAI | AAAI OJS（`ojs.aaai.org`） | OpenAlex | DOI 形式近年变化，逐年核 |
| IJCAI / ACM MM / ICME | 主办方会议录 / ACM DL | OpenAlex、DBLP | |
| ICRA / IROS / RSS / CoRL | 会议官网 proceedings、RSS（`roboticsconference.org`） | OpenAlex、DBLP | RA-L 论文与会议展示需去重 |
| ISPRS 系列 | ISPRS Archives/Annals（Copernicus） | OpenAlex | 注意 Archives 与 Annals 审稿类别不同 |
| FUSION / MFI / IEEE SENSORS | IEEE Xplore | OpenAlex | 与 Information Fusion **期刊**严格分开 |

## 3. 期刊类

| 渠道类型 | 首选权威源 | 第二源 | 备注 |
|---|---|---|---|
| Elsevier（ISPRS JPRS、INFFUS、PR、CVIU、ESWA、JAG 等） | ScienceDirect TOC（卷/期） | OpenAlex + Crossref | **Crossref 常无 Elsevier 摘要**；DOI 与卷期齐全即可判 P-FORMAL；摘要缺失则 L0 |
| IEEE 期刊（TPAMI、TIP、TGRS、TITS、TCSVT、TIM、SPL 等） | IEEE Xplore | Crossref（`early access` 会显示 `page: 1-1`）+ OpenAlex | early access 记 P-ONLINE，正式卷期后改 P-FORMAL |
| MDPI（RS、Sensors、IJGI 等） | 期刊官网 TOC | Crossref + OpenAlex | 文章号即页码 |
| Springer / Wiley / Taylor & Francis | 出版社 TOC | Crossref + OpenAlex | |
| 中文期刊 | CNKI / 万方 / 维普 | 期刊官网 | 无授权时整段标 NOT_ACCESSED，不得声称已覆盖 |

## 4. 预印本与全文

| 用途 | 首选 | 备选 |
|---|---|---|
| 早期发现 / 版本链 | arXiv API（`export.arxiv.org/api/query`） | OpenReview、作者主页 |
| 全文获取 | 出版方（开放或授权） | arXiv PDF / ar5iv HTML → 作者主页 → OpenAlex/Unpaywall OA 位置 → 机构知识库 |
| 代码与权重 | 作者仓库 / 项目页 | Papers with Code、Hugging Face |

## 5. 每单元的强制记录

在每个批次 `notes.md` 的"来源路由"小节写明：

1. 本单元使用的首选源与实际访问 URL；
2. 各源记录数（官方目录 / OpenAlex / Crossref）；
3. 采用哪个为准及理由；
4. 降级发生在哪一步（无授权、限流、非 JSON、缺摘要等）；
5. 未能核验的字段清单。
