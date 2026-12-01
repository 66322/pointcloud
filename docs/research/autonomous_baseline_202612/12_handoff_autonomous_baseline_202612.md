# 自主基线专题交接

- 已合入 `03e8cb0`，保留上游调研及分阶段候选。[调研导航](README.md) · [总体协议](11_phased_experiment_master_plan.md)
- A1 只处理已知的 Unpooling 稀疏同步。其他池化、聚合和深度缓冲沿用 B25/B33、B23、B13。固定权重和同初始化微调分别登记。
- B 采用解码末端独立专家头，C 使用有图 logits 修正，C-Fast 首版使用官方 LitePT-S。独立实验先检验各自贡献，再考虑远期蓝图中的结构组合。
- 看实际服务器进度时优先读 [项目交接](../../HANDOFF.md) 和 `records/server_uploads/`。Phase 4 冻结文件及运行队列保持原状。
- 静态节点数、复用与阻塞看 [统一实验矩阵](../../EXPERIMENT_MATRIX.md#自主基础网络竞争实验)。启动、资源、数据及只读回执遵循 [统一运行手册](../../PROPOSAL_RUNBOOK.md#自主基础网络实验)。正式结果持续写回已有总表和回执体系。
