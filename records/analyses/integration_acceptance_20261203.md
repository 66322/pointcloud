# 调研合并与针对性验收

验收日期为北京时间 2026-12-03。远端核对后的合并父提交为 main 的 `68c066051688b6e3cdb6fdef5ace9e7f5f66ad1d` 与调研的 `26c489100016e1b26a6839e2b203cefd38b97583`，共同祖先为 `fd2b185010eeb73d7cc9191565135a2571437ee1`。

## 合并文件与冲突处理

| 文件 | 处理 |
|---|---|
| `docs/HANDOFF.md`、`docs/EXPERIMENT_MASTER.md` 和 `docs/EXPERIMENT_MATRIX.md` | Git 自动合并原有结果、对照与调研链接。逐项统一 Phase 4 状态、候选资格和后续 Batch 规则，保留原日期记录 |
| 自主基线的 `00_research_plan_and_synthesis.md`、`10_autonomous_baseline_designs.md`、`11_phased_experiment_master_plan.md` | Git 自动合并。保留 main 的证据原则和调研附录的机制差异，改为假设和单因素比较，保留四架构和两个独立分支的资格 |
| 自主基线的 `12_handoff_autonomous_baseline_202612.md` | 唯一文本冲突。保留 main 的硕士目标、证据层级和资源入口，将调研的来历、作者成果与现行 main 入口合入同一交接段 |
| 自主基线的 `01_retrieval_progress_and_master_index.md`、`01c_extended_cards_2025_2026_p201_plus.md`、`09_candidate_tech_screening_and_conflicts.md`、`14_deep_research_five_themes_20261202.md` | 保留全部 48 论文 ID、16 候选 ID 和五专题八方案。更正部分作者资源，把跨协议指标及 0.5/0.8/1.0/1.5 pp 作为外部或阶段参考 |
| 自主基线 README、既有 `literature_202611` README | 保留原调研导航和新增入口，补实施与验收索引 |
| `AGENTS.md`、`docs/BATCH_STUDY_RUNBOOK.md` | 明确新批量选择、历史对照、更新数、有效样本和资源记账 |
| 自主基线 `15_incremental_evidence_20261203.md`、风险及本验收记录 | 单列 64 项对应关系、74 个冻结任务和本地结论 |

main 的实验结果 CSV、代码修复、Batch Size 配置、双 GPU 锁和成熟度来源记录保留。合并结果相对于 main 父提交未改生产 Python、测试、配置、冻结回执或历史评测数据。

## 本地结果

- Windows Python 3.13、Torch 2.7.1 CPU、固定上游源码和 YAPF 0.40.1 环境跑完 `python -m unittest discover -s tests -v`。共 254 项，250 通过、4 跳过，零失败。跳过为 POSIX flock、Linux pidfd 和两类可选作者权重路径。
- WSL 单独验证旧全局锁、双卡可并发、同卡互斥及继承锁。Batch 24 双卡命令只做参数生成，Batch 6/8/12 的精度样例预览为 3 训、12 评。计时、实际资源和正式精度仍需服务器结果。
- 归档提取冻结 `5154324`，运行只读静态展开，候选风险集合的 74 项逐项匹配 ID、方法、类型和依赖。以六个代表方法在 CPU 比较旧/新有限输入和无效相机带 NaN 的合成输入。B23 的均值、注意力及 B14 的语义评分在该例得到修复，B12 dynamic 的偏移梯度边界仍存在。 [风险与完整 ID](phase4_invalid_visual_risk_20261203.md)
- 未查询实时服务器、运行 GPU、修改任何冻结任务。正式状态以北京时间 12 月 2 日 21:00:54 快照为准。论文作者入口抽核与项目资源状态见增量记录。 [增量对应](../../docs/research/autonomous_baseline_202612/15_incremental_evidence_20261203.md)

## 尚待解决与最小后续集合

1. 先等待 Gate 与 Center Select 十轮 clean 结果，复用历史短训和 +4px 评测。
2. 到达安全边界并获用户授权后，使用现有 `STAGE1-DIAG-05` 查看有效池化首更新。视觉旧路径另以同输入复核 B23 attention/mean、B14 semantic-only 与 B12 dynamic。已有权重证据充分时先做同 checkpoint 补评，观察到训练污染才最小补训。
3. 用现有 `STAGE2-PT-01` 建立独立纯点短训锚点；LitePT 资源满足后再补匹配臂。Batch Size 先测短窗，再以新 Batch 6 对照吞吐合格的候选。真实吞吐、CUDA 稀疏算子、正式精度和作者可运行权重的适配仍缺证据。
4. 等现有结果后，从八项候选按信息增益选择一个独立变量。保留原编号和资源缺口，组合、服务器改动与补跑交用户和接续 GPT 决定。
