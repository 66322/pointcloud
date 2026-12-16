# context 报告：长期上下文 / 状态 / 深度标准草案

- **成员**：`context`（teammate）
- **完成时间**：2026-12-16 17:35（Asia/Shanghai）
- **任务**：`task-7`；交付 `cleanup-staging/drafts/PROJECT_CONTEXT.md`（265 行）、`STATUS.md`（117 行）、`DEPTH_STANDARD.md`（217 行）；本报告。
- **约束遵守**：只读仓库/分支/镜像与备份；只写 `drafts/`、`reports/context.md`；未访问服务器、未启动训练、未做任何远端写、未改任何仓库文件。

## 1. 结论先行

1. 三份文档已交付，均按最终 main 布局使用相对链接（`../AGENTS.md`、`EXPERIMENTS.md`、`REPRODUCTION.md`、`literature/`、`research/`、`archive/`、`../records/`）。**注意**：`EXPERIMENTS.md`、`REPRODUCTION.md`、`docs/literature/`、`docs/archive/` 目前不在 `main@5e0092f`，需在整合时落位，否则这些链接失效；`docs/literature/` 与 docs 成员 `AGENTS.md` 草案中的 `docs/research/literature/` 不一致（见 §4）。
2. `PROJECT_CONTEXT.md` 覆盖用户 §8.2 的 14 项：背景/目标/任务定义；范围与要求；目标调整历史；论文/路线；数据集/主网络/基线；各分支工作；发现与证据口径；失败/误实现/教训；网络设计选择；确认/待定/被否假设；开放问题；证据索引（新增独立 §13）；用户决定与来源；阅读顺序。
3. `STATUS.md` 只写当下：研究阶段（待启动完整周期）、可用版本与 SHA、最新服务器证据观察时间、清理轮任务/完成/未完成、现行决定、待审计划、真实阻塞、下一步；明确“旧回执非实时、本轮无实时服务器核验、12-15 三更新探针不是训练结果”。
4. `DEPTH_STANDARD.md` 给出 E1–E6 证据分级（与文献 L0–L4 独立）、网络设计 8 问、证据充足度 I–IV、频率引导六位置工作示例（明确“编码前频率优于编码后”是 **E6 未验证问题**，并给受控检验设计，未实现/未启动）、训练过程分析 15 项标准与固定诊断样本/轻量摘要规范、提案/结题清单；明确本轮只定标准。
5. 核对出 10 组跨分支矛盾/易混点，已在 `PROJECT_CONTEXT.md` §12 与本文 §4 记录；其中 M1 表述、37.27 的误用、gemini 路线图过时操作建议、`docs/literature` 路径四处需 lead 优先裁决/订正。

## 2. 使用来源（均只读）

**统筹与分支图**
- `cleanup-staging/BRIEFING.md`（环境事实、备份、用户关键决定、统一文档目标）。
- `cleanup-staging/branch-analysis/branch_graph.md`（19 分支、290 commits、独有提交、包含关系）。
- 镜像 `pointcloud-backup-20261216/mirror/pointcloud.git` 的 `show --stat`/`log`（核实 `f134259`、`9dfcff9`、`2449f40`、`d0b0c09`、`699587d` 的日期、改动与分支包含关系）。
- 备份目录、`cleanup-staging/{refs,gh-api,reports,drafts}` 列表（17:16–17:22 观察）。

**main@5e0092f**：`README.md`、`AGENTS.md`、`docs/HANDOFF.md`（1–100 行）、`docs/EXPERIMENT_MASTER.md`（页首）、`docs/research/redesign_202612/00_evidence_reaudit.md`、`docs/research/autonomous_baseline_202612/00_…`、`09_…`、`11_…`、`docs/research/literature_202611/17_…`、`19_…`（grep 定位）。

**codex20261213@d0b0c09**：`docs/STATUS.md`（全）、`docs/FOUR_BRANCH_RESEARCH.md`（全 542 行）、`docs/EXPERIMENT_PROPOSALS.md`（1–85 行）、`docs/RESEARCH_PLAN.md`（614–758 行，§23–§24）、`AGENTS.md`（随文件注入）、`full_training/docs/STATUS.md`（全 178 行）、`full_training/docs/SERVER_BATCH.md`、`full_training/docs/BASELINE_REPRODUCTIONS_2026.md`；`codex20261213/docs/archive/handoff_log.md`、`docs/PROPOSAL_RUNBOOK.md`（仅 grep 频率/编码前相关）。

**deepseek/refactor@a4a3a11**：`docs/STATUS.md`（全）、`docs/ACCEPTANCE.md`（1–50 行）、`AGENTS.md`。

**deepseek/full-training@e0406ca**：`docs/STATUS.md`（全）、`AGENTS.md`；与 codex20261213 的共享/独有 commit 用 mirror 校验。

**gemini@4fa9a01**：`docs/literature/{README,RULES,EXECUTIVE_SUMMARY,RESEARCH_SYNTHESIS,THESIS_IMPROVEMENT_ROADMAP_20261216,RESEARCH_OPPORTUNITIES,CODE_EXPERIMENT_FORENSIC_AUDIT_20261216,INDEX(前 25 行)}.md`。

**r03/redesign**：`codex/claude-research-continuation-r03@b98446e:docs/research/claude_continuation_20261204.md`（1–60 行）；`redesign-mech` 提交 `0c2fc36` 的 stat；redesign 两分支 `docs/research/` 文件列表；`codex20261213/full_training/experiments/**/README.md` 目录清单。

**本地**：`代码与方案审计/CODE_EXPERIMENT_FORENSIC_AUDIT_20261216.md`（与 gemini 同名文件 `diff -q` 结果：**SAME**）、`代码与方案审计/研究方案与代码实现一致性复核_20261216.md`（全 72 行）、`优化方案汇总索引.md`（前 40 行，仅作二次线索）。根目录其余 12 篇分析 md **未逐篇精读**，仅 grep“频率/编码前”确认无“编码前 vs 编码后频率”证据；它们属二次材料，未作为数值/结论依据。

**草稿协同**：`cleanup-staging/drafts/AGENTS.md`（docs 成员，随文件注入的 3 个版本；用于对齐文件职责、`DEPTH_STANDARD` 定位与“标准改变”入口）。

**未做**：未独立从原始混淆矩阵复算任何 mIoU/区间；数值采用“分支文档间交叉核对 + CSV 文件存在性/名称核对”，未逐行读 574 份回执；未访问服务器/远端 API（沿用 BRIEFING 16:40 复查结果与本地 gh-api JSON 清单）。

## 3. 找到的关键决定/引文（file + commit/日期）

| 决定 | 原文/定位 | 备注 |
|---|---|---|
| 2026-12-14 全程训练 + 四支独立 | `deepseek/full-training@e0406ca:docs/STATUS.md:13`（= `codex20261213@d0b0c09:docs/STATUS.md:13`）：“**12 月 14 日用户决定** 两张 H100，时间与方案数量不设上限。点云可独立对点云，比图像、几何对应、融合时各选相应任务的直接基线。沿各自完整轮次或步数，组内种子保持一致。撤回第 6 或第 10 轮收尾的提议。每轮保留损失、实测学习率、验证 mIoU 和类别错误，非分割任务记录对应主指标。” | 首次落入仓库的提交：`f134259`（2026-12-14，“Plan independent full training studies for point clouds, images, alignment and fusion”），在 `deepseek/full-training` 与 `codex20261213` 均为祖先（mirror 校验）。`AGENTS.md` 另见 `f134259` 修改。 |
| 12-09 / 12-13 决定来源 | `codex20261213@d0b0c09:docs/STATUS.md:17`：“12 月 9 日用户要求复用已有基线、按作者设置复现，12 月 13 日明确 AI 不得自行更换对照，12 月 14 日明确全程训练与四支独立。” | 与 `FOUR_BRANCH_RESEARCH.md`、`EXPERIMENT_PROPOSALS.md` 一致。 |
| 12-15 授权与硬件 | `codex20261213@d0b0c09:full_training/docs/STATUS.md`：“授权边界 开发与单卡适配。用户要求复用已有 `codex20261213` 分支，新增内容只放在 `full_training/`。由用户手动在服务器实测，不启动正式训练、不排队、不删历史权重。”；“**12 月 15 日硬件决定** DITR 根据显卡实际能力适配卡数与批量。nuScenes 先单卡试 12，另一张卡可独立开发验证。作者双卡各 6 保留为来源与可选布局。D0、F0、F 直接比较时保持同一布局。” | 提交 `9dfcff9`（2026-12-15，“Add reviewed full-cycle experiments and single-GPU DITR probe under full_training”）首次写入；`699587d`（12-15）仅本地 ViT 权重探针与 D0/F0，**只在 codex20261213，不在 deepseek/full-training**；`b35b7f1` 记录 H800 探针与续训修复。 |
| 12-15 探针数据 | `full_training/docs/STATUS.md`：“D0 与 F0 各用一张 H800（79.18 GiB），每批 12 帧，种子 24549500……3/3、2 帧、CE 2.7394/2.7462、27.92/27.72 GiB、约 265 秒包含启动开销”；运行目录 `full_training/runs/ditr_pair.2zdNxDBi`（服务器路径，仅保留该级别引用）。 | 仅文档记录，未在 `records/` 核到原始回执文件 → 文档中按“探针/文档记录”表述，未当完整证据。 |
| 12-02 研究范围开放/反误删 | `main@5e0092f:AGENTS.md` §1（修订 2026-12-02）：“不预锁架构”“不要求创新必须首次提出/非从零原创”“短训不能单凭负结果淘汰”“11 维评价与三条硬证据” | 原文仍在 main；`docs/RESEARCH_CHARTER.md` 已由 docs 成员归档（其草稿说明）。 |
| 12-05 论文复现规则 | `main@5e0092f:docs/HANDOFF.md:3-11`：“自训权重最终必须用作者正式评测协议……不同论文的协议互不通用；不把内部历史 Batch 6 / Seed 20261101 强加给论文复现” | 后被 12-14 的“Batch/Seed 不再跨任务强制”进一步扩展；历史文档措辞保留。 |
| 2026-12-16 清理边界 | `cleanup-staging/BRIEFING.md`（用户关键决定）+ 本轮 lead 任务说明 | **不在仓库内**；`PROJECT_CONTEXT.md` §14 标注“待归档”；建议写入 `docs/archive/PROJECT_CLEANUP_REPORT_20261216.md` 与 `AGENTS.md`。 |
| 原型数字：PTv3/DITR 协议 | `docs/RESEARCH_PLAN.md` §24.4：“PTv3 自训 50 轮、seed 28024989；DITR nuScenes 50 轮、24549500；SemanticKITTI 50 轮、32226192；本项目 82.48 缺完整旧运行配置，不能认定一定是一次变换” | `REPRODUCTION.md`/`EXPERIMENT_PROPOSALS.md` §2.1 一致。 |
| 12-13 关键复算 | `docs/RESEARCH_PLAN.md` §23.4–§23.5：M1 仅增强抗模糊净增量 +1.083 [0.760,1.520]，一致性额外 −0.078 [−0.326,0.115]；F0 六路 +0.506、无图 +0.320 区间覆盖零；F2 净改对 127,255；区域融合锥内 +1.222/锥外 −3.554 | 已与 `FOUR_BRANCH_RESEARCH.md` §07–§08、§02 交叉一致。 |

## 4. 分支间矛盾/易混点（建议 lead 裁决）

1. **M1 的归因表述（高优先）**：gemini `THESIS_IMPROVEMENT_ROADMAP_20261216.md` §1.3 把 M1 概括为“clean + blur + 单视角三赢”，且上下文易被读成“一致性带来 +1.083 抗模糊”；`RESEARCH_PLAN.md` §23.4 与 `FOUR_BRANCH_RESEARCH.md` §08 明确 +1.083 是**仅增强**的净增量、一致性额外抗模糊为 −0.078（区间跨零）、一致性主要把 clean 从 82.48 拉回 82.80；`CODE_EXPERIMENT_FORENSIC_AUDIT` 悬案 8 也承认“抗模糊净增量主要来自数据暴露”。→ `PROJECT_CONTEXT.md` §7/§12 以后者为准，并标注 gemini 需修正。
2. **“DITR 解码器第 0 步仅剩 37.27%”**：gemini 审计 §1 如此写；本地 `研究方案与代码实现一致性复核_20261216.md` 表格明确指正：37.27 是**无图条件**成绩，不能写成“替换后第 0 步实测”。→ 以后者为准；`PROJECT_CONTEXT.md` §8/§12 记录。
3. **“首步非零梯度”红线**：gemini 审计 §5.1 第 2 条要求新增门控/残差“第 1 步非零梯度审计”；本地复核指出零初始化末层同样会让前层首步梯度为零，不能当通用规则，应查学习顺序/非零输出/参数更新。→ `DEPTH_STANDARD.md` §6.1 采用限定版；报告提示。
4. **F 的定位与归因**：gemini 审计 §5.2 升级 1 以“F 缺 3D 空间解码”解释 F/Plan C/L2 上限并建议 F-Spatial；本地复核指 F 方案本就规定逐点修正、代码在范围内遵照方案，“没有空间传播是否造成满图下降”是设计假设，不能当已证原因，且 F 作端部基准、F-Spatial 作候选。→ `PROJECT_CONTEXT.md` §9、§12；`DEPTH_STANDARD` 不裁决，只要求对照。
5. **gemini 路线图的操作建议与 12-14+ 决定冲突**：其阶段 1/2 写“遵循单 seed 20261101/Batch 6”“复用 80.62 权重 10ep 微调”“不再做 2ep 结构重写”，与 12-14“新训练按所选基线完整周期、撤回 6/10 轮收尾”及 12-15 `full_training` 完整周期方案不一致。→ `PROJECT_CONTEXT.md` §12、`STATUS.md` §2/§8 已标注“过时”；其零训练诊断（D-1 bootstrap/M0/CORR-UPC-0/A01 补评）可保留为候选但需按新规则重写。
6. **`docs/literature/` vs `docs/research/literature/`（需 lead 与 docs/literature 成员统一）**：lead 本轮目标写 `docs/literature/`；docs 成员 `AGENTS.md` 草案 §0 的目录树写 `docs/ ... literature/`，但 §5/§8 又写 `docs/research/literature/`（草案内部不一致）。三份交付按 lead 目标用 `docs/literature/` 相对链接（`literature/README.md`、`literature/RULES.md`）；若最终改为 `docs/research/literature/`，需批量改 `PROJECT_CONTEXT.md` §4/§12–§15、`DEPTH_STANDARD.md` 开头与 §8、`STATUS.md` §12。
7. **SemanticSTF/SemanticKITTI 覆盖率**：`FOUR_BRANCH_RESEARCH.md` §03 记 STF 8.80%、SK 首帧 15.04%；`main@5e0092f:docs/EXPERIMENT_MASTER.md` 记 STF 7.91%、SK 原始点 16.18%。分母/帧范围/校正口径不同，已在 `PROJECT_CONTEXT.md` §5.1/§12 标“待核实”，引用需带来源。
8. **82.85“全场最高分”**：gemini 路线图把 `b1_input_518`（2ep、同时改训练/推理尺寸、运行目录有未提交改动）称 2ep 全场最高；`FOUR_BRANCH_RESEARCH.md` §07 标星号“跨历史协议”，`RESEARCH_PLAN.md` §24 强调短训不作最终判断。→ 文档按“短训/混协议上限参照”表述，不作 50 轮排名。
9. **deepseek/full-training 与 codex20261213 分叉**：`f134259`、`9dfcff9` 共同祖先（both）；`699587d`（探针+续训修复）仅在 codex20261213；`83115ba` 等 7 个 12-15 实验实现仅在 full-training。合并时若以任一方覆盖会丢修复或丢实验实现（`branch_graph.md` + mirror 校验）。
10. **同名不同文件/时点**：`docs/STATUS.md` 在 deepseek/refactor 为 12-11 状态（129 队列 completed 26、running 2），在 codex20261213/deepseek/full-training 为 12-14/12-15 状态（30 训/73 评）；不是矛盾但引用必须带分支/时间。`docs/research/literature_202611` 与 gemini `docs/literature` 是两套文献资产，需去重/合并策略（literature 成员负责）。

## 5. 未验证/不确定项（已写入文档为“待核实”）

- **未独立复算**：全部 mIoU/区间/逐类数值来自分支文档交叉核对与 CSV 名称/存在性核对，未从 `records/analyses/*.csv` 与原始混淆矩阵逐项复算；`all_job_receipts.csv` 574 份、288 条等计数来自 `RESEARCH_PLAN.md` §24 / `STATUS.md`，未重数。
- **12-15 探针**：文档记录了 `full_training/runs/ditr_pair.2zdNxDBi` 与数值，但 `records/` 未核到对应原始回执文件；标注为“文档记录的探针”。
- **12-15 后服务器状态**：D0/F0 是否正式开跑、轮数、R01–R08 是否有未同步结果、`litept_repro` 旧运行内容均未知；本轮无服务器授权、未查询。
- **DITR 82.48 的 TTA 数**：可能 1 次或 10 次（作者配置指向 1 次零角度变换；作者日志终评 83.06 为 10 组）；`RESEARCH_PLAN.md` §24.4 明确未认定，文档保留“待核实”。
- **PTv3 自训第 2/6/10/20/最佳轮**、**12 月短训逐轮验证与实测 LR**、**旧运行未提交差异文件**、**28 项无场景矩阵**、**184→129 差额**、**7 项沿用旧训练/3 项 M1 偏移**：均为既有记录明示缺口，未补。
- **R01/R08 采集器 bug**：`full_training/docs/STATUS.md` 自述（R01 行首匹配漏行、R08 首条损失误当轮均值）；未跑代码验证，文档按“待修后从原件重采”。
- **新基线复现/模型信息**：R01–R08/A01 的论文数值、协议经 `BASELINE_REPRODUCTIONS_2026`/`BASELINE_PAPER_EVIDENCE_2026` 与 `docs/literature` 卡；我未逐篇读原文，文档中标 E4/待审，具体进度以用户与回执为准。
- **“编码前频率优于编码后”**：在 main/codex/deepseek/gemini 文档与本地根目录/审计中 grep，**未找到项目直接对照或明确结论**；仅找到：B9/HANDOFF 的“编码前 vs 解码后”融合位置（非频率）、B3/区域融合的“编码后 DINO 特征频率细节”、R04 的输入细节 vs 放大网格、`literature_202611` 中 AlignMiF 浅层高频风险的文献讨论。文档据此定为 E6 未验证问题，并在 `DEPTH_STANDARD.md` §5.4 给出可检验设计（未实现/未启动）。
- **用户 §8.2/§8.5 原文**：我依据 lead 的任务说明（14 项、训练分析清单、频率示例）与 BRIEFING 执行，未见到用户原始任务全文；如原文有额外条目，请 lead 对照补入。
- **根目录 12 篇分析 md**：未逐篇精读，仅作次要线索；`DITR_论文与代码一致性分析报告` 等可能含与后续修复不一致的旧结论，未纳入数值依据。
- **清理轮其他成员进度**：17:16–17:22 时 `reports/` 为空、`drafts/` 仅 `AGENTS.md` 与本任务文件；`STATUS.md` 中“其他 6 份报告在建/待汇总”为当时快照，若已产出请 lead 汇总更新。

## 6. 对整合的建议

1. 先裁决 §4 的 1–6：尤其 `docs/literature/` 最终路径、M1 与 37.27 的订正用语、gemini 路线图“过时操作建议”的标注。
2. 合入前把 `EXPERIMENTS.md`、`REPRODUCTION.md`、`docs/literature/`、`docs/archive/`、`full_training/`、`records/audits/`（或 `docs/archive/`）的落位定下，再统一跑一次相对链接检查（本任务未做链接存在性全量校验，因目标文件尚不在 main）。
3. 将本地两份审计（`代码与方案审计/`；FORENSIC 与 gemini 相同、一致性复核仅本地）与根目录分析归档到 `docs/archive/` 或 `records/audits/`，保留来源标注“审计/二次材料”。
4. `docs/archive/DECISION_LOG.md`（AGENTS 草案拟建）应纳入本报告 §3 的决定与引文（含 2026-12-16 用户清理要求），使 `PROJECT_CONTEXT.md` §14 与 `STATUS.md` §7 有单一可追溯来源。
5. 合入 main 前由 lead 对 `PROJECT_CONTEXT.md` §7 的关键数字与 `STATUS.md` §3 的时间表再做一次“回执/文档”抽检（本任务未做原始回执级复算）。
