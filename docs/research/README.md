# Research — 历史专题研究导航

> 本目录保存 2026-11 至 2026-12-16 的**专题研究、设计稿、历史调研与方案依据**；它们记录“当时考虑过什么”，不替代 `docs/STATUS.md`（现在）、`docs/EXPERIMENTS.md`（实跑证据）、`docs/REPRODUCTION.md`（复现分账）与 `records/`（原始回执）。
>
> **唯一活跃文献库是 [`docs/literature/`](../literature/README.md)**（v2.2，`26-*` 编号，`L0–L4` 阅读等级）。本目录下的 `literature_202611/` 是 2026-11 的历史叙事调研（`P01–P151`、`B1–B37`、`Q1–Q16` 等旧编号），已冻结、不再新增记录；两套编号**不合并**，旧编号在历史文档与 `records/` 中继续有效。新文献检索/卡片/查重/证据等级一律走 `docs/literature/`。

## 目录

| 目录/文件 | 时间 | 内容 | 状态 |
|---|---|---|---|
| [`literature_202611/`](literature_202611/README.md) | 2026-11 | 跨领域深度调研（P01–P151、B1–B37、Q1–Q16、异构 50 篇、EXP-UNI/EFF、DITR/PTv3 16 环节源码剖析） | **冻结**；历史依据；新记录走 `docs/literature/` |
| [`autonomous_baseline_202612/`](autonomous_baseline_202612/README.md) | 2026-12-01–03 | 2025–2026 自主基线专项：11 维筛选/反误删、DITR 15 环节/6 档贡献、Plan A/B/C、P201–P248 卡、五主题深化 | 历史调研/设计；部分结论已被后续实验与 12-14 决定更新 |
| [`sensor_heterogeneity_202611/`](sensor_heterogeneity_202611/README.md) | 2026-11 | 异构传感器与有限 FOV：数据集/标定对比、论文总表、深度精读、PHASE5 协议、覆盖统计 | 历史调研/协议；覆盖统计已被 `records/analyses/camera_coverage_effects_20261213.csv` 等更新 |
| [`redesign_202612/`](redesign_202612/README.md) | 2026-12-09/10 | 证据重审（00）、图像/点云/对应/融合设计（01–04）、Plan D（05）、协议与预算（06）、证伪与风险（07）、代码/台账核对（08）、wave2（09）、实现规格（10）、**实际实现记录 [IMPLEMENTATION.md](redesign_202612/IMPLEMENTATION.md)**、任务白名单 `DECEMBER_TASK_IDS.txt` | 设计 + 实际实现记录；**12-09/12-10 设计稿与 12-13 实际执行有差异，以 IMPLEMENTATION 与回执/分析为准**；弱于 12-14 新方案者按新规则 |
| [`h100_50ep_master_plan_20261223/`](h100_50ep_master_plan_20261223/README.md) | 2026-12-23 | **双 H100（2×80GB）单卡满全局 Batch 全量 50 轮实验总规划（`nuScenes` 主战场先行版）**：总纲与硬件映射（[README.md](h100_50ep_master_plan_20261223/README.md)）、4 类轻量过程数据采集与无效实验精准归因规范（`01`）、`nuScenes` 单库 53 训 + 5 诊断包具体方案详表 `G00–G10`（`02`）、确证有效后条件触发的跨数据集泛化阶段 `G11`（`03`）、**图像缺失零退化专项 6 套方案 `MM-01–MM-06`（`04`，有图更强、缺图/无图追平乃至反超纯点云）** | **当前最新规划（`gemini` 分支，待独立 AI 复检与用户授权上机）** |
| [`redesign_v2_20261217/`](redesign_v2_20261217/06_experiment_and_code_index.md) | 2026-12-17 | 清理基线 `3e973c7` 后的 Round 1+2 深度科研重构：95 训/288 评联合复盘（`00–01`）、四方向 10 项方案设计与真实底座接线修复/28 项缺陷自检（`02–05, 08`）、设计批判与 `REV-*` 对照缺口（`09`）、48 项历史与文献覆盖矩阵（`10`）、三层分级 22 项机制池 + 8 项扩充 Tier-2 完整 12 问方案与过程分析规范（`11`）、统一索引与本地验证/未完成链路风险清单（`06–07`） | **活跃底座与机制资产（已被 12-23 总规划整合并扩展）** |
| [`20261101_multi_route_plan.md`](20261101_multi_route_plan.md)、[`20261126_proposal_experiments.md`](20261126_proposal_experiments.md) | 2026-11 | 早期多路线计划与基于 DITR 的实验计划 | 历史方案；Batch6/两轮/seed 约定已失效 |
| [`ditr_maintenance_20261202.md`](ditr_maintenance_20261202.md)、[`ditr_performance_20261202.md`](ditr_performance_20261202.md) | 2026-12-02 | DITR 维护/性能诊断方案 | 历史；性能结论以 `records/` 与 `RESEARCH_PLAN` 为准 |
| [`claude_continuation_20261204.md`](claude_continuation_20261204.md) | 2026-12-04 | Claude 恢复与后续机制对照（P-Asym/P-Offset/场景配对） | 历史研究记录（来自 r03）；旧协议失效，机制设计仍有参考价值 |
| [`20261205_methods_r04.md`](20261205_methods_r04.md) | 2026-12-05 | r04 模型增量与配对协议（7 组） | 历史研究记录；Batch6/两轮/seed 已失效 |
| [`20261206_antigravity_mapping.md`](20261206_antigravity_mapping.md) | 2026-12-06 | Antigravity 48 篇扩展调研与项目映射 | 历史调研映射；文献新记录走 `docs/literature/` |

## 编号对照与防混淆（重要）

仓库历史较长，存在多套编号；**不要跨体系重编号或直接比较**：

| 记号 | 含义 | 出现位置 | 注意 |
|---|---|---|---|
| `B1–B37` | 2026-11 突破方向库（候选机制编号） | `literature_202611/`、`EXPERIMENT_MASTER/MATRIX`（归档）、`experiments/` 目录 README | 与文献库批次 `B01/B02/B03` **无关**；`B03-000x` 是 `TMP-2026-12-15-B03-000x` 的简写 |
| `B01/B02/B03` | 文献库检索批次（2026-12-15） | `docs/literature/batches/` | 不是方向编号；不是实验编号 |
| `P01–P151`、`P201–P248` | 旧调研论文池编号 | `literature_202611/`、`autonomous_baseline_202612/` | 与 `docs/literature/` 的 `26-F/P/X` 记录 ID 无映射；`P` 列在文献库 CSV 中又是出版状态，注意上下文 |
| `Q1–Q16` | 旧研究问题编号 | `literature_202611/12` | 与文献库候选 `Q01–Q07` **无关** |
| `H01–H08` | 文献库历史基线 | `docs/literature/CANDIDATES.md` | 与实验 `H*` 历史批次/`HET` 无对应 |
| `M1/M2`（文献） | 元数据核验等级（M1 继承、M2 交叉核验） | `docs/literature/SCHEMA.md` | 与实验主线 `M`（缺失模态）/`M1`（退化一致性）**无关** |
| `L0–L4`（文献） | 阅读等级（L0 题名/元数据 … L4 全文+补充） | `docs/literature/RULES.md` §6 | 与实验 `L1 uniform` / `L2` 批次/`EXP-L*` **无关**；与 `docs/DEPTH_STANDARD.md` 的 E1–E6 证据等级也是两套维度 |
| `C0–C3`（文献） | 代码/复现核验等级 | `docs/literature/SCHEMA.md` | 与 `C01–C42` 历史候选编号**无关** |
| `C01–C26`、`C27–C42` | 历史候选/机制编号 | `EXPERIMENT_MASTER/MATRIX`（归档）、`literature_202611/` | 历史索引；新方案不用作主名 |
| `Phase4/5/6`、`STAGE*`、`EXP-*`、`REDESIGN-*`、`R01–R08`、`A01`、`T1–T3`、`D0/D1/D2`、`F0/F2/F`、`E/U`、`P1` | 历史/新实验系列与运行编号 | `docs/EXPERIMENTS.md`、`records/`、`full_training/` | 各编号只在同批/同对照内可比；`R01–R08` 指 2026 新基线复现队列，**不是** r01–r03 分支或旧的 `R03/R04` 研究组；引用时写明全称 |

## 使用规则

- 历史方案中的 Batch 6 / seed 20261101 / 两轮初筛 / 第 6·10 轮收尾等约定，已被 2026-12-14 用户决定取代；除非是复做历史实验（查该批实际设置），否则按 `docs/EXPERIMENT_PROPOSALS.md` 与 `AGENTS.md` §3 的完整训练原则。
- 历史调研结论（`L0–L4`）不等于本项目实测；项目实测只在 `records/`/`docs/EXPERIMENTS.md`。
- 历史文档中的分支/提交引用（如 `9c08646`、`b98446e`）在清理后通过 `docs/archive/BRANCH_ARCHIVE_INDEX.md` 的归档标签与备份追溯；`r01/r02/r03/redesign` 独有代码见 `docs/archive/R03_REDESIGN_SOURCE_INDEX.md`。
- 新增专题研究放本目录（新的日期/主题目录），不建第二套文献索引；文献记录/批次放 `docs/literature/`。
