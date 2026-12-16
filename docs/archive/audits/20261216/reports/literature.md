# 文献 / 调研资产核查与统一布局报告（literature）

> 成员：`literature`（task-4）｜完成：2026-12-16 17:45（Asia/Shanghai）
> 范围：`gemini` 分支 `docs/literature/`；`main` 的 `docs/research/*`；7 个 `survey/*` 分支；本地 `代码与方案审计/`、根目录 12 份分析 md、`组会/`、`pointcloud分析/`。
> 只读核查：未改任何仓库文件、未做远端写/网络抓取；校验脚本在 `cleanup-staging/scratch/literature/kb` 副本中运行。
> 快照/镜像：`cleanup-staging/refs/{gemini,main,...}`；`pointcloud-backup-20261216/mirror/pointcloud.git`。
> 配套：`cleanup-staging/reports/literature-assets.csv`（69 行）；`cleanup-staging/scratch/literature/`（复跑副本、生成脚本、草稿 patch）。

---

## 一、结论先行

1. **`gemini` 的 `docs/literature/` 是完整、自洽、可校验的 v2.2 文献知识库，应作为唯一 canonical KB 合入 main。** 121 个文件（27,373 行，7.7 MB），`KB_VERSION=2.2`，由 3 个提交构成：`8f1056a`（KB+批次+22 卡+6 综合报告，119 文件）、`60d841f`（THESIS roadmap）、`4fa9a01`（取证审计）。2026-12-16 复跑校验：canonical、B01(legacy)、B02、B03 全部 **PASS**，`test_validate.py` **15/15 通过**；仅用 Python 标准库、离线只读，无网络/重依赖。
2. **它是“结构化 KB”，与 main 旧 `docs/research/literature_202611/` 不是同一数据库，互不覆盖，不应合并编号。** 旧调研是 2026-11 的 21 文件叙事调研（P01–P151、B1–B37、Q1–Q16；139 个 arXiv ID/46 个 DOI）；gemini 是 25 条正式索引 + 15 条候选 + 80 覆盖单元 + 18 行覆盖指标 + 19 条 backlog + 21 条召回集，批次/卡片/规则/校验分离。标识符重叠很低：旧调研与 gemini 根文档仅 **1 个 arXiv / 2 个 DOI** 相同，与 22 张卡仅 **6 个 arXiv / 2 个 DOI** 相同；B03 综合报告已把旧 56 份调研（248 个 P 编号）作为历史输入逐项盘点。**结论：`docs/literature/` 为唯一活跃文献库；`docs/research/{literature_202611,autonomous_baseline_202612,sensor_heterogeneity_202611,redesign_202612}` 冻结为 2026-11/12 历史专题调研，保留原位并互链；不另建第二套卡片/索引库。**
3. **7 个 `survey/*` 分支全部是 main 祖先，内容零丢失。** 逐支核验：`merge-base(tip, main)==tip`、`main..tip` ahead=0；对 main tip 做 `diff --diff-filter=D` 均为 **0 个被删文件**（只有 `M` 表示 main 后续更新）。`docs/research` 中对应主题内容已在 main；分支本身无需 cherry-pick，保留 `archive/pre-cleanup-20261216/survey/*` 标签即可（删分支由用户批准）。
4. **本地取证审计与 gemini 同名文件是字节级同一文件，不是新旧两版。** `代码与方案审计/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md` 与 `gemini@4fa9a01:docs/literature/…` 的 sha256 均为 `f1d47953e0fc87ab620413e439276a2b2537dd6b75f217f99912024010b4803f`（50,360 B）；本地 mtime 11:12 只是副本落盘时间。**真正未入库的本地新增是两份**：`研究方案与代码实现一致性复核_20261216.md`（11:34，19,024 B）与 `pointcloud分析/点云144项实验审查与排程_20261216.md`（11:16，35,271 B）——在 main/gemini/deepseek/full-training 均无对应文件，**必须集成进 main**。
5. **`复核` 是对 `审计` 的最新修正与补充，二者都要保留（不可只留其一）。** 审计基于 `e0406ca`；复核按 `5e0092f`/`0c2fc36` 历史与 `codex20261213@2449f40`（服务器启动版；`d0b0c09` 后为 145 项）核对，明确指出审计中“37.27% 写成拆注入后第 0 步实测”“证据组合裸替”等归因不成立，并补充 B3 频率反例、F0 二因素缺口、两项优先重设计（图像频率受控对照、融合空间注入后传播对照）与四项证据标准。集成时应保留两份原文，在审计头部加一行指针到复核（草稿见 scratch）。
6. **建议统一去向（与 docs 队友 `docs.md` 基本对齐）：**
   - `docs/literature/`：gemini 121 文件整体合入（canonical KB + 6 份综合报告 + 模板/脚本/archive/批次/卡片）；**审计与 roadmap 迁出**到 `docs/audits/`。
   - `docs/audits/`：`CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`、`THESIS_IMPROVEMENT_ROADMAP_20261216.md`（二者同目录互链）、`研究方案与代码实现一致性复核_20261216.md`、`点云144项实验审查与排程_20261216.md`。
   - `docs/archive/audits/20261210/`：5 份 2026-12-10 分析（AGENTS 规则差异对照、Claude 方案评审、现状核查与优化建议、改造计划、梳理方案占位）；`docs/archive/audits/20261214/`：codex20261213 分支精读报告；`docs/archive/research/2026-11-04_ditr_and_ideas/`：6 份 2026-11-04 早期 DITR/创新分析；`docs/archive/meetings/`：2 份组会记录。
   - `docs/research/`：四个专题 + 4 份根文档保留原位并冻结；`docs/research/literature_202611/README.md` 加“已被 `docs/literature/` 取代、不再新增记录”的迁移横幅（**首选原位保留**，理由见 §4.3）。
   - `pointcloud分析/.wiscode`（241 MB 第三方 PDF/PPT 缓存）、`开题PPT/`、`开题V2/`（含他人开题材料）**不进 main**，仅保留备份。
7. **合入前必须修正的“陈旧/自相矛盾”文本（不改变证据与编号）：** `README.md`“当前状态”仍只写 B01/B02 与 25/7/8；`VALIDATION.md` 写 canonical“3 coverage-metrics / 12 backlog”而实际为 **18 / 19**、且只列 B01/B02 未列 B03；`CHANGELOG.md` 未记 B03/22 卡/6 综合报告/roadmap/audit；`batches/README.md`“当前尚无新执行批次”、`cards/README.md`“目前未新增全文精读”与实际 B01–B03、24 张卡直接矛盾；`COVERAGE.csv` 80 行状态仍为 B01 前（VALIDATION §5 已自认未更新）。
8. **编号体系冲突必须显式对照，不得重编号：** 旧 `B1–B37`（突破方向库）vs gemini `B01/B02/B03`（批次）vs `B03-000x/B02-0005`（卡片简写，= `TMP-2026-12-15-B03-000x`）；旧 `P01–P248`（论文池）vs gemini `26-F/P/X`（记录 ID；而 `P` 列又是出版状态）、`Q01–Q07`（候选）vs 旧 `Q1–Q16`（研究问题）、`H01–H08`（历史基线）；gemini `M1/M2`（元数据核验）vs 项目主线 `M`（缺失模态）；文献 `L0–L4` vs 实验 `L1 uniform/L2`；`C0–C3` vs `C01–C42`；`B02/B03` 批次 vs `B1–B37` 方向。建议在 `docs/literature/README.md` 或 `docs/research/README.md` 增设“编号对照与防混淆”表。
9. **证据/负结果规则完整保留：** `RULES.md §6.1` 的 L0–L4 输出约束、§6.2 禁止“唯一/首次/空白”绝对断言、`SCHEMA.md` 的 M2=仅出版元数据交叉核验/FT_* 全文状态/C0–C3；B03 以独立重核卡纠正 B02 两卡而**不覆盖原件**；`METHOD_COMPARISON`/`RESEARCH_SYNTHESIS` 保留“关键限制与反例/相互矛盾证据”；审计/复核保留失败与负结果（P-Distill −0.74、IE/频率/对应等）。这些是合并时不可删改的核心资产。
10. **待核实/风险：** 旧 P 编号与 26-* 无映射表（无需强行映射）；`survey/*` 分支的 `docs/research` 文件为 main 的旧版本（M 而非 D，内容未丢但旧版差异未逐文件审）；组会 2 份数字与 `records/analyses` 同源但未逐项对账（按汇报摘要归档，非原始证据）；`.wiscode` 含第三方 PDF/PPT 版权与 241 MB 体积；`复核`/`144 项` 引用 `codex20261213@2449f40`（镜像中存在，可达）与 `d0b0c09`（该分支 HEAD）。

---

## 二、证据

### 2.1 `gemini:docs/literature/` 资产构成（121 文件 = 28 根 + 24 archive + 53 batches + 1 cards + 2 scripts + 13 templates）

| 分组 | 内容 | 关键数字 |
|---|---|---|
| 根规范/入口 | README、START_HERE、RULES、SCHEMA、PROTOCOLS、VENUES、SEARCH_QUERIES、SOURCE_ROUTING、ACCESS_POLICY、KB_VERSION(2.2)、CHANGELOG、VALIDATION | 规则 v2.2；176 渠道 / P0 40 / 80 覆盖单元 |
| 正式表/累进表 | INDEX 25 条（26-F01..06、26-P01..12、26-X01..07）；CANDIDATES 15 条（Q01–Q07 + H01–H08）；COVERAGE 80 行；COVERAGE_METRICS 18 行；BACKLOG 19 条（BK0001–BK0019）；RECALL_TEST_SET 21 条 | 全部 M1/L0 继承（正式引用前须再核验）；B03 patches 提 13 条 INDEX + 2 条 CANDIDATES 升级，**待用户批准，未合并** |
| 综合报告 | EXECUTIVE_SUMMARY、LITERATURE_SURVEY_REPORT、RESEARCH_SYNTHESIS（195 行/11 问题）、METHOD_COMPARISON、BASELINE_CANDIDATES（17 仓库审计）、RESEARCH_OPPORTUNITIES（O1–O6）、RESEARCH_NOTES | 声明：STRUCTURAL PASS ≠ 事实核验/覆盖完成 |
| 审计/规划 | THESIS_IMPROVEMENT_ROADMAP_20261216（234 项 H800 回放）、CODE_EXPERIMENT_FORENSIC_AUDIT_20261216（95 训/288 评，5 类缺陷） | 均 2026-12-16，基于 `5e0092f`/`e0406ca` |
| batches | B01：7 文件（legacy v2.1；1655 raw/screened，49+8 暂存）；B02：13 文件（枚举 5,417；1830 raw/screened；33 查询 31 OK/2 FAIL；49+8 暂存；2 卡）；B03：32 文件（枚举 6,403；646 raw/screened；34 查询 22 OK/12 FAIL=OpenAlex 429；staged 8+3；22 文件卡） | B02 decided=103/undecided=1,727；B03 decided=53/undecided=593（DEFER/NEED_* 不计已筛）；均未合并正式表 |
| cards | B02：RobustSeg、UP-Fuse（原卡）；B03：22 文件 = 15 张 L3/L4（含 2 张 B02 重核）+ 5 张 L2（FLARES/Q02/AnyUp/AnchorUp/VaViT）+ 2 份 L1（PatchFusion 卡 + 6 篇付费墙汇总 `PAYWALLED_L1_NOTES`） | 24 文件；21 篇有专卡 + 6 篇付费墙；Dynamic-DINO/LoftUp 仅 staged_index；B03-000x 简写对应 `TMP-2026-12-15-B03-000x` |
| 脚本/模板/归档 | `scripts/validate.py`(468 行)、`test_validate.py`(268 行)；13 模板；`archive/paper-research-v2.md` + `archive/v2.1/`(23 文件) | `archive/v2.1` 23 文件核对一致（对象=12 根 + validate.py + 10 模板） |

### 2.2 轻量校验复跑（不联网；副本 `scratch/literature/kb`，Py3.11.9，`PYTHONUTF8=1`）

| 对象 | 结果 | 关键输出 |
|---|---|---|
| `python scripts/validate.py` | **PASS** | Canonical: 25 index, 15 candidates, 80 coverage units, **18** coverage-metric rows, **19** backlog, 21 recall-set |
| `... batches/2026-12-15-B01` | **PASS**（INFO schema_version=2.1 legacy） | 1655 raw / 1655 screened / 49 staged index + 8 candidates；EXCLUDE 1552/INCLUDE 49/DUPLICATE 46/CANDIDATE 8 |
| `... batches/2026-12-15-B02` | **PASS** | 1830/1830；62 INCLUDE、11 CANDIDATE、30 DUPLICATE；decided=103、undecided=1727；13 条 WARN（0 raw hit 查询：11 OK + 2 FAIL） |
| `... batches/2026-12-15-B03` | **PASS** | 646/646；8 INCLUDE、3 CANDIDATE、9 DUPLICATE、33 EXCLUDE；decided=53、undecided=593；13 条 WARN（12 FAIL OpenAlex 429 + 1 OK 的 crossref_verify） |
| `python scripts/test_validate.py` | **15/15** | 合成批次写在 `scripts/_selftest/` 用后删除；未触碰真实批次；副本无残留 |

说明：validator 仅结构校验，不验证文献真伪；`WARN: query produced no raw hit` 对 FAIL/EMPTY 是预期，但仍建议 B04 前人工确认 11 条 OK-but-zero 的 B02 查询（probe/sweep/test/recon 类，语义上应为 0 或探针）。`scripts/validate.py` 无第三方依赖、无网络调用；`test_validate.py` 会临时写 `scripts/_selftest/`，在只读快照里不能直接跑（本次在副本跑）。

### 2.3 与 main 旧调研/其他分支的关系

- **旧调研** `main:docs/research/literature_202611/`：21 文件 3,382 行；README 自述 P01–P151（145 全文/6 摘要）、异构 50 篇、B1–B37、Q1–Q16、C1–C11 纠偏、EXP-UNI/EFF 设计；`autonomous_baseline_202612/01_retrieval_progress_and_master_index.md:6,31` 记 P01–P151 含 226 arXiv/78 DOI（B03 报告按 56 文档统计为 248 个 P 编号、300 唯一 arXiv/115 DOI——口径不同，均取自各自索引，**待核**）。
- **标识符重叠**（本报告脚本统计）：`literature_202611` 139 arXiv/46 DOI；gemini 根+CSV 仅 3 arXiv/13 DOI（26-* 多为正式链接/DOI）；24 卡 14 arXiv/7 DOI。交集：旧∩根 = 1 arXiv（2602.19349 UP-Fuse）+2 DOI（IncomSeg/PatchFusion）；旧∩卡 = 6 arXiv（2503.18944 DITR、2510.12764 AnyUp、2512.13689 LitePT、2601.17950 UPLiFT、2602.19349 UP-Fuse、2603.03283 Utonia）+2 DOI；全部 `docs/research` 252 arXiv/82 DOI ∩ 卡 = 12。**即：旧调研覆盖 2024–2025 及 2026 上半年方法面（151+248 篇），gemini 聚焦 2025–2026 顶会 27 篇精读/核验 + 结构库；重叠只是少量关键论文，不是重复库。**
- **gemini 独有、旧调研未含的已核内容**：LitePT/PointCNN++/VaViT/Utonia/Point-MoE/PointINS/NAF/UPLiFT/AnchorUp/AnyUp/INSID3/IAL/UP-Fuse/PanDA/DeepAlign/GeoFree-CoSeg 等的 L2–L4 卡，以及 B02 纠偏、6 份综合报告、核查规则/校验器。旧调研独有：更广的 2024–2025 方法、B1–B37 突破库、Q1–Q16、EXP-UNI/EFF、P 编号谱系与 C1–C11 纠偏。
- **分支布局差异（重要）**：`deepseek/refactor`/`full-training`/`codex20261213` 已把 `docs/EXPERIMENT_MASTER.md`、`EXPERIMENT_MATRIX.md`、`HANDOFF.md` 移入 `docs/archive/`（`EXPERIMENT_MASTER.md`、`EXPERIMENT_MATRIX.md`、`handoff_log.md`），但 `docs/research/*` 未动、`docs/literature/` 不存在（仅 gemini）。这些分支的 archive 文档里 14 个链接仍写 `research/literature_202611/…`，从 `docs/archive/` 解析会指向不存在的 `docs/archive/research/…`（**既有断链，非本次引入；见 §4.3**）。

### 2.4 `survey/*` 分支（7/7 祖先，零丢失）

| 分支 | tip | ahead main | main tip 中 D 文件 | 贡献主题（落点） |
|---|---|---|---|---|
| survey/autonomous-baseline-202612 | `03e8cb0` | 0 | 0 | 2025–2026 调研 + DITR 审计 + Plan A/B/C（`docs/research/autonomous_baseline_202612/`） |
| survey/deep-fusion-efficiency-202612 | `b94398d` | 0 | 0 | B26–B31 源码审计/CVPR PDF（`literature_202611/16,17` 等） |
| survey/eval-rules-revision-202612 | `4ca7b59` | 0 | 0 | 评测规则修订、DITR 15 方面、B1–B37 对照（`literature_202611/13–15` 等） |
| survey/four-track-fusion-202612 | `c8ce0ec` | 0 | 0 | 四轨融合创新、B1–B31 分级、68ee126 回执（`literature_202611/18`） |
| survey/heterogeneous-sensor-fov | `7c153aa` | 0 | 0 | 异构传感器/有限 FOV 核查（`sensor_heterogeneity_202611/`） |
| survey/research-deepening-20261202 | `26c4891` | 0 | 0 | P201–P248 卡 + 五专题（`autonomous_baseline_202612/{01c,14}`） |
| survey/unimodal-transfer-202612 | `a0cafbe` | 0 | 0 | P99–P151、B32–B37、EXP-UNI（`literature_202611/{19,20}` 等） |

核验命令：`merge-base main survey/$b` = tip；`rev-list --count main..survey/$b`=0；`diff --name-status --diff-filter=D survey/$b main` 计数 0；`diff main -- docs/research` 仅 M（main 后续修改）无 D。→ 内容全部在 main 历史；无需 cherry-pick；建议保留 archive tag，删分支待用户批准。

### 2.5 本地审计 vs gemini（同 hash；复核为新增且修正）

| 文件 | 大小/mtime | 归属 | 结论 |
|---|---|---|---|
| `代码与方案审计/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md` | 50,360 B / 12-16 11:12 | 与 `gemini@4fa9a01:docs/literature/…` **字节相同**（sha256 `f1d47953…`） | 同一文件；无版本差异；本地为副本 |
| `代码与方案审计/研究方案与代码实现一致性复核_20261216.md` | 19,024 B / 12-16 11:34 | 本地独有（未入库；备份 `local-work/root-analysis-docs/代码与方案审计/`） | **集成**；修正/补充审计（见下） |
| `pointcloud分析/点云144项实验审查与排程_20261216.md` | 35,271 B / 12-16 11:16 | 本地独有（未入库；已备份） | **集成**；服务器 2449f40 队列 144 项（d0b0c09 后 145 项）归类与排程 |
| `gemini:docs/literature/THESIS_IMPROVEMENT_ROADMAP_20261216.md` | 185 行 / `60d841f` | gemini 独有 | **集成**（`docs/audits/`）；与 6 份综合报告不同层（实测复盘+规划） |

`复核` 对 `审计` 的关键修正（两者并存，复核为最新口径）：
- 审计称“拆 4 级注入后解码器第 0 步仅剩 ~37.27%”——复核：**37.27% 源自另一个无图条件，不能写成替换后第 0 步实测**；L2 差距是结构+预训练模块利用+训练过程的混合。
- 复核指出“证据组合裸替”等历史归因不能单独归给证据组合；B3 频率反例（`y=L+w(1+tanh α)(x−L)`，均匀组 w=1 初始梯度乘数 1−w=0，深度组 w>1 起点不同）；F0 四组缺“原池化+全行投影后掩无效残差”完整二因素交互；U 组缺逐点对照 `--reference-weight`；跨库 78.17 是训练期普通验证（80.62 才是 10-TTA），不能作单次原始点可比；A01 与大图组重叠。
- 复核以 `codex20261213@2449f40`（服务器启动版；`git cat-file` 验证存在，镜像可达，HEAD `d0b0c09`）核对当前实现，并引用 `d0b0c09` 终评定义；审计基于 `e0406ca`（full-training 远端 tip）。
- 审计的 5 类缺陷、95 训/288 评、`provenance.json` 参数量等仍是独立证据；**不得用复核替换审计**，应双份保留并互链。

### 2.6 本地根分析 / 组会 / `pointcloud分析/`

- 根目录 12 份 md（均不在 main/gemini/deepseek/full-training；逐项 `git grep` 特征词命中 0；已在 `local-work/root-analysis-docs/` 备份）：
  - 2026-11-04 早期 DITR/创新分析 6 份：`DITR_论文与代码一致性分析报告`(45 KB)、`DITR_跨模态特征对齐瓶颈与结构优化方案`(43 KB)、`点云图像融合语义分割_多视角创新框架`(20 KB)、`…结构性创新机会分析`(40 KB)、`跨领域可移植方法…`(28 KB)、`优化方案汇总索引`(11 KB)。主题与旧调研/方案有重叠，但为独立早期版本；**归档为历史分析，不并入 canonical**。
  - 2026-12-10 5 份：`AGENTS规则差异对照表`(10.5 KB，五版本逐条差异，**task-5/统一 AGENTS 的直接输入**)、`Claude方案评审`(10.8 KB)、`点云项目现状核查与优化建议`(27.9 KB)、`改造计划`(13.7 KB，改造方向后由 deepseek/refactor 文档重构部分实现，待 docs 队友核对)、`点云论文项目梳理与重构方案`(278 B 占位，指向现状核查)。
  - 2026-12-14：`codex20261213分支精读报告`(37.7 KB，读 `871b7fd`；当前分支 HEAD `d0b0c09`，需 task-1 注意版本差)。
- `组会/` 2 份：`20261215组会.md`（M1 模糊一致性 6ep、F0 隔离 6ep）、`组会-实验-20261207.md`（PTv3/DITR 复现、多视角、B33/B34 2ep）。数值在 `records/analyses`（full-training `all_job_receipts.csv`、`continuous_r01_window_metrics…json` 等）可追溯 → **属汇报摘要（derivative）**，按会议记录归档，不作为原始证据；结论口径与复核/144 项审查一致（保留增强为参照、一致性有潜力；F0 组合效应尚不能拆分）。
- `pointcloud分析/`：1 GB；`.wiscode/` 241 MB/50 文件（第三方 PDF/PPTX/JPG 缓存）、`outputs/` 24 个空目录、`c.py/extract*.py/t.py`、`overall_network_schematic.svg`、`tmp/`（含 `github_records_20261102` 仓库快照、开题文本、`pdfspages.py` 等）、`开题PPT/`与`开题V2/`（含**他人**答辩 PPT 与个人讲稿）。→ 除 144 项审查 md 外均**不进 main**；仅保留备份；开题材料含第三方/个人内容，严禁提交 public 仓库。

### 2.7 引用/链接现状（`literature_202611` 被谁引用）

main/gemini（工作）与 deepseek/full-training（新布局）中，指向 `literature_202611` 的引用：
- `docs/EXPERIMENT_MASTER.md`（5 链接：README、18、17#锚点、12、15）——新布局为 `docs/archive/EXPERIMENT_MASTER.md`（链接 `research/…` 当前断）；
- `docs/EXPERIMENT_MATRIX.md`（3：20#锚点、13、15）——新布局为 `docs/archive/EXPERIMENT_MATRIX.md`（断）；
- `docs/HANDOFF.md`（6：18、README、12、13、14、15）——新布局为 `docs/archive/handoff_log.md`（断）；
- `docs/research/autonomous_baseline_202612/{01:6,31; 02:4; 03:4,15}`（`../literature_202611/…`，工作）；
- `docs/research/sensor_heterogeneity_202611/{08_…:5; PHASE5:3; README:7}`（`../literature_202611/…`，工作）；
- `records/analyses/phase5_deep_mechanisms_20261201.md:5`（`../../docs/research/literature_202611/17…#锚点`）、`records/analyses/experiment_code_coverage.csv` 6 行路径串（`docs/research/literature_202611/15_…:27/38/39/40/46/66`）、`records/analyses/integration_acceptance_20261203.md:13`（文字提及）；
- `docs/RESEARCH_PLAN.md:241`（仅 full-training/codex20261213 新体系；`research/literature_202611/13`，工作）。
- gemini `docs/literature/` 内部无任何 `literature_202611` 链接；gemini 之外也无任何 `docs/literature` 引用（main/gemini 全树 grep 为 0）→ 合入后需在 `docs/research/README.md`、`README.md`、`AGENTS.md`、`HANDOFF/STATUS` 增补入口（由 docs 队友统一落）。

---

## 三、资产清单与去向（细节见 `literature-assets.csv`，69 行）

| 组 | 行数 | 去向 | 动作 |
|---|---|---|---|
| LIT-001..036（gemini KB/规范/表/报告/批次/卡/脚本/模板/archive） | 36 | `docs/literature/…` | 整体合入；README/VALIDATION/CHANGELOG/batches+cards README 修陈旧文案；INDEX/CANDIDATES/COVERAGE 保持不动待批准 patches |
| LIT-026/027（roadmap、forensic audit） | 2 | `docs/audits/` | 从 `docs/literature/` 迁出（成组，保持互链） |
| RES-001..007（旧调研 4 专题 + 根 4 文档） | 7 | `docs/research/…` 原位 | 冻结 + 横幅互链；不合并/不重编号 |
| SUR-001..007（survey 分支） | 7 | 内容已在 `docs/research/…` | 保留 archive tag；不 cherry-pick；删分支待批准 |
| AUD-001（本地 forensic 副本） | 1 | 与 LIT-027 同一 blob | 不双份入库；保留备份 |
| AUD-002/003（复核、144 项审查） | 2 | `docs/audits/` | **新增集成**（最高优先） |
| AUD-004..009（2026-11-04 六份） | 6 | `docs/archive/research/2026-11-04_ditr_and_ideas/` | 归档，保留索引链接 |
| AUD-010..014（2026-12-10 五份） | 5 | `docs/archive/audits/20261210/` | 归档；AGENTS 对照表转 task-5 |
| AUD-015（codex 精读） | 1 | `docs/archive/audits/20261214/` | 归档；与 task-1 互引 |
| AUD-016/017（组会） | 2 | `docs/archive/meetings/` | 归档（汇报摘要，非原始证据） |
| AUD-018/019（pointcloud分析缓存/开题材料） | 2 | 仅备份 | 不进 main；开题含他人材料 |
| LIT/其他 | — | — | 见 CSV |

---

## 四、统一布局建议与精确链接改动

### 4.1 目标树（文献/审计相关部分）

```
docs/
  literature/                 # 唯一活跃文献 KB（gemini 121 文件，除去迁出的 roadmap+audit = 119 文件）
    README.md START_HERE.md RULES.md SCHEMA.md ... INDEX.md CANDIDATES.md
    COVERAGE.csv COVERAGE_METRICS.csv BACKLOG.csv RECALL_TEST_SET.csv
    EXECUTIVE_SUMMARY.md LITERATURE_SURVEY_REPORT.md RESEARCH_SYNTHESIS.md
    METHOD_COMPARISON.md BASELINE_CANDIDATES.md RESEARCH_OPPORTUNITIES.md RESEARCH_NOTES.md
    batches/ cards/ templates/ scripts/ archive/ KB_VERSION CHANGELOG.md VALIDATION.md
  research/                   # 历史专题调研（冻结、互链、不新增记录）
    literature_202611/        # P01–P151（加迁移横幅）
    autonomous_baseline_202612/ sensor_heterogeneity_202611/ redesign_202612/
    20261101_multi_route_plan.md 20261126_proposal_experiments.md ditr_*.md
    README.md                 # 新建：文献/调研导航 + 编号对照 + 唯一 KB 声明
  audits/                     # 2026-12-16 现行审计/规划（四件套）
    CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md
    研究方案与代码实现一致性复核_20261216.md
    点云144项实验审查与排程_20261216.md
    THESIS_IMPROVEMENT_ROADMAP_20261216.md
  archive/
    audits/20261210/… audits/20261214/…
    research/2026-11-04_ditr_and_ideas/…
    meetings/…
```

### 4.2 `docs/literature/` 必做修改（草稿见 `scratch/literature/README_status_patch.md`）

1. `README.md`：更新“当前状态”为 B01–B03 实况（25 正式 / 15 候选 / 80 覆盖 / 18 指标 / 19 backlog / 21 召回；B01 legacy、B02 1830、B03 646 + 6,403 枚举 + 22 卡 + 13+2 patches 待批）；“v2.2 相对 v2.1 变化”后加一段“12-15/16 增量”；新增“综合报告 / 审计 / 路线图 / 编号对照”导航；给 `archive/`、`batches/*/_work` 的加载边界。
2. `VALIDATION.md`：canonical 数改为 `18 coverage-metric rows / 19 backlog`；补 B03 行（646/646，decided=53，WARN 说明）与 2026-12-16 复跑记录；保留原 B01/B02 记录。
3. `CHANGELOG.md`：追加 2026-12-15 B03 与 2026-12-16 综合报告/roadmap/audit 条目（注明未合并正式表；`4fa9a01` 审计现迁 `docs/audits/`）。
4. `batches/README.md`：改“当前尚无新执行批次”为 B01(v2.1)/B02(v2.2 revision)/B03 现状与“原始批次不可改”；`cards/README.md`：说明经批准卡将按稳定 ID 放 `cards/`，当前 24 张卡在 `batches/*/cards/`，`B03-000x` 是 `TMP-2026-12-15-B03-000x` 简写。
5. `COVERAGE.csv`：不静默改；若更新状态（CVPR25/ICCV25/WACV26→TOC_CHECKED 等）走单独 patch/CHANGELOG，避免与 COVERAGE_METRICS 单批口径混淆。
6. `INDEX/CANDIDATES/COVERAGE/B01/B02` 原件：**不动**；B03 的 13+2 条升级由用户逐条批准后按 `SCHEMA §3` 单写者合并，TMP→L 映射留日志。
7. 迁出 `THESIS_IMPROVEMENT_ROADMAP_20261216.md`、`CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md` 到 `docs/audits/`：审计头部“与 THESIS…配套存放于 gemini 分支”改为“原提交 gemini@4fa9a01；main 中位于 docs/audits/”，并链到复核；`LITERATURE_SURVEY_REPORT`/`EXECUTIVE_SUMMARY` 不加审计链接（现无），在 `docs/audits/` 加 `README.md` 索引即可。若 lead 决定不迁，则保持 `docs/literature/` 原位亦可（零改动，但“审计在文献目录”语义略差）。

### 4.3 旧 `docs/research/literature_202611/`：首选**原位保留 + 横幅**；备选移动需改的链接

**首选（推荐，和 docs 队友 `docs.md:135` 一致）**：物理位置不动，仅：
- 在 `docs/research/literature_202611/README.md` 顶部加横幅（草稿）：说明该目录是 2026-11 历史叙事调研（P01–P151），**不再新增/修订记录**；新文献记录/证据等级/查重统一走 `docs/literature/`（v2.2，26-* ID）；两套编号不合并；历史 P 编号在旧文档/记录中仍有效。
- 新建 `docs/research/README.md`：导航四个专题 + 根文档；声明 `docs/literature/` 为唯一活跃 KB；给编号对照表（B1–B37 vs B01–B03 vs B03-000x；P01–P248 vs 26-*；Q/H；L/C/M 冲突）。
- 修正 deepseek 新布局下 `docs/archive/{EXPERIMENT_MASTER,EXPERIMENT_MATRIX,handoff_log}.md` 中 **14 个** `research/literature_202611/…` 链接为 `../research/literature_202611/…`（或统一改为 `../research/` 前缀；这 14 个链接在新布局中已断，属既有问题）。
- 优点：main 与 full-training 中 20+ 处工作链接（research 内部相对链接、records、RESEARCH_PLAN）**零改动**；避免 1 个“两套数据库”观感的关键在 README/横幅声明唯一 KB + 旧库冻结，而非搬目录。

**备选（若用户要求把所有历史调研移入 archive）**：移到 `docs/archive/research/literature_202611/`。需同步改：
- `docs/RESEARCH_PLAN.md:241` → `archive/research/literature_202611/13_branch_and_fusion_solutions.md`；
- `docs/research/autonomous_baseline_202612/01:6,31`、`02:4`、`03:4,15` → `../../archive/research/literature_202611/…`（相对链接 4 处 + 2 处文字路径）；
- `docs/research/sensor_heterogeneity_202611/08_…:5`、`PHASE5:3`（2 链接）、`README:7` → 同上；
- `records/analyses/phase5_deep_mechanisms_20261201.md:5` → `../../docs/archive/research/…`；`experiment_code_coverage.csv` 6 行 `docs/research/literature_202611/15_…` → `docs/archive/research/literature_202611/15_…`；
- `docs/EXPERIMENT_MASTER/MATRIX/HANDOFF`（main 布局）5+3+6 链接若仍留在 `docs/` 需 `archive/research/…`；若按 deepseek 布局已在 `docs/archive/`，其 `research/…` 链接**此时恰好变成正确**（14 链接免改）；
- `docs/research/{autonomous,sensor}` 与旧文献同属保留在 research 的 2026-11/12 专题，拆开反而制造“哪些 research 在 archive”的不一致，**因此不推荐**。
- 不建议移到 `docs/research/archive/`（同样要改 20+ 处，且 archive 根已有 docs/archive/ 约定）。

### 4.4 审计与历史归档

- `docs/audits/` 四件套同目录，保证相对链接（审计 ↔ roadmap；复核 ↔ 审计/144 项；144 项 ↔ 审计/B03 notes）。文件名保留原名（中文原名可追溯；不建议改英文，若要英文可在 `docs/audits/README.md` 加别名）。
- 2026-12-10/12-14/11-04 及组会进 `docs/archive/…`（见 4.1）；`AGENTS规则差异对照表_20261210.md` 同时交给 task-5（docs 队友报告已引用它）；`codex20261213分支精读报告` 交给 task-1 核对（其读的是 `871b7fd`，当前 HEAD `d0b0c09`）。

### 4.5 路径分歧（需 lead 定夺）

- **KB 路径**：本报告按用户建议布局与 gemini 现状推荐 `docs/literature/`（`README/START_HERE/ACCESS_POLICY/LITERATURE_SURVEY_REPORT/METHOD_COMPARISON` 5 处写死该路径，零改动）。docs 队友 `docs.md` 建议 `docs/research/literature/`。若采纳后者：仅需改 `START_HERE.md:3,5`、`ACCESS_POLICY.md:7`、`LITERATURE_SURVEY_REPORT.md:3,18-22`、`METHOD_COMPARISON.md:4` 的路径文案（约 4 文件 10 处），内部相对链接随目录整体迁移不变；并同步 `docs/research/README.md`/AGENTS 引用。两者都不影响校验。**建议 lead 在总装时二选一并全库统一；本 CSV/报告默认 `docs/literature/`。**
- **审计路径**：本报告按 docs 队友 `docs/audits/`（及历史 `docs/archive/audits/`）；若改为 `docs/research/audits/`，只需把 CSV 中 `docs/audits/` 前缀替换为 `docs/research/audits/`（5 行：LIT-026/027、AUD-001/002/003），并在 `docs/research/README.md` 加审计入口。

---

## 五、风险与未核实项

1. 旧调研 `P01–P151` 与 `autonomous_baseline` `P152–P248` 无到 `26-*` 的映射；B03 报告“56 文档/248 P 编号/300 arXiv/115 DOI”由 gemini 统计，本报告仅独立统计到 `docs/research/**/*.md` 252 个 arXiv/82 DOI（可能含 `references.bib`/表格差异），**口径待核**，不影响“互补非重复”的结论。
2. `复核`/`144 项` 引用的 `2449f40` 在镜像中存在且可达（`codex20261213` 历史提交），`d0b0c09` 为该分支 HEAD（BRIEFING 已列 `d0b0c09`）；但 `复核` 中“E/U 当前批次”的未来结果与“145 项”差异需 task-1/records 队友复核（不在本任务范围）。
3. 组会数字（82.650/78.959/81.108 等）与 records 同源但未逐项对账；按摘要归档。
4. `COVERAGE.csv` 状态、B03 `staged_index` 8 条/`staged_candidates` 3 条、15+2 条 patches 均**未合入正式表**——这是 v2.2 纪律下的预期状态，不是缺陷；合入需用户批准。
5. `.wiscode` 内含第三方 PDF/PPTX（241 MB）、开题 PPT 含他人材料——备份已有，**切勿进 public main**。
6. `survey/*` 分支的 `docs/research` 旧版本与 main 现行版本的逐文件差异未逐篇审（仅确认无 D 文件）；B03 全文重读只覆盖 20 篇代表论文，旧调研 151+248 篇未被逐篇重核——历史“L2/L3”标注不等于本轮已核。
7. `gemini` 之外没有 `docs/literature` 引用，合入后 README/AGENTS/STATUS 的入口需 docs 队友补，否则新 AI 不会发现该库（本报告不写仓库文件）。

---

## 六、建议后续动作（按优先级）

1. **集成审计四件套到 `docs/audits/`**：gemini 的 audit+roadmap + 本地复核 + 144 项审查；audit 头加复核指针；保留双份（不复核替换审计）。
2. **合入 `docs/literature/`（v2.2）并做 §4.2 的 6 处文案修正**（README 状态、VALIDATION、CHANGELOG、batches/cards README、可选 COVERAGE 更新）；保持 INDEX/CANDIDATES 不动。
3. **加 `docs/research/README.md`（导航+编号对照+唯一 KB 声明）与 `literature_202611/README.md` 迁移横幅**；修复 `docs/archive` 14 处旧链接（若采用 deepseek 新布局）；全库 grep 验证 `docs/literature` 入口与 `literature_202611` 链接无断。
4. **历史归档**：2026-11-04/12-10/12-14 md、组会按 §4.1 入 `docs/archive/`；AGENTS 对照表交 task-5，codex 精读交 task-1。
5. **用户审批 B03 patches（13+2）** 后单写者合并 INDEX/CANDIDATES，TMP→L 映射与 CHANGELOG；同时决定 `COVERAGE.csv` 状态更新与 B04 续扫（BK0016/BK0017/BK0018 优先）。
6. **分支清理**：7 个 survey 分支保留 archive tag 后再删（用户批准）；gemini 合并后保留 tag。
7. 删除/忽略：`pointcloud分析/.wiscode`、`outputs` 空目录、开题材料不进仓库；保留 `overall_network_schematic.svg` 可选。
8. 后续文献：以 `docs/literature/` 为唯一入口续做 B04；优先付费墙全文（PatchFusion/IncomSeg）与 12 刊分页；不得把旧调研 P 编号写入新 KB（或须显式映射）。

---

**交付物**：本报告；`reports/literature-assets.csv`（69 行）；草稿 `scratch/literature/README_status_patch.md`、`scratch/literature/gen_csv.py`、复跑副本 `scratch/literature/kb/`。
**成员**：`literature`｜**完成**：2026-12-16 17:45。
