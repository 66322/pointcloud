# 自主基线专题交接

- 已合入 `03e8cb0`，并基于 `fd2b185`（`2026-12-02 21:00:54` 快照）补充 `P201–P248` 与五大专项论证，全部归档于本专题分支 `survey/research-deepening-20261202`。[调研导航](README.md) · [总体协议](11_phased_experiment_master_plan.md) · [新增文献卡片 `P201–P248`](01c_extended_cards_2025_2026_p201_plus.md) · [五大研究专题论证](14_deep_research_five_themes_20261202.md) · [资源与可执行核查](13_execution_and_resources_20261202.md)
- A1 只处理已知的 Unpooling 稀疏同步。其他池化、聚合和深度缓冲沿用 B25/B33、B23、B13。固定权重和同初始化微调分别登记。
- B 采用解码末端独立专家头，C 使用有图 logits 修正，C-Fast 首版使用官方 LitePT-S。独立实验先检验各自贡献，再考虑远期蓝图中的结构组合。
- 看实际服务器进度时优先读 [项目交接](../../HANDOFF.md) 和 `records/server_uploads/`。Phase 4 冻结文件及运行队列保持原状。
- 静态节点数、复用与阻塞看 [统一实验矩阵](../../EXPERIMENT_MATRIX.md#自主基础网络竞争实验)。启动、资源、数据及只读回执遵循 [统一运行手册](../../PROPOSAL_RUNBOOK.md#自主基础网络实验)。正式结果持续写回已有总表和回执体系。
