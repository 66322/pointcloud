# Phase 4 维护窗口及 Gate 版本审查

维护窗口只回答独立诊断能否在活动批次的两次派发之间安全开展。当前服务器的冻结实现没有协作暂停入口，现有信号暂停同时停止任务进程。新入口复用 PID 身份核验、Linux pidfd、冻结命令构建器、依赖状态、原子回执和两层锁。只对原派发控制器进行经授权的交接。继续观察已登记的任务，并且只可派发显式指定、来自原 DAG 的评测和必要评测祖先。空白评测列表表示只排空当前任务。暂停确认后才开放带维护 ID 的诊断，默认仍要求终态。原队列恢复沿用原目录和冻结任务。

Gate 排查沿用现有并列假设和同方法对照。先在同一物理 GPU 上采普通吞吐、模块事件和 Nsight Systems，只有定位需要时补 PyTorch Profiler。第一组统一 Batch 6、seed 20261101、40 步预热，训练保留已登记的 epoch/LR 调度及原始初始化。详细的冻结差异及实际配置核对列入本页。 [专项设计](ditr_performance_20261202.md)

## Gate 冻结训练与完整 checkout 的差异

静态基准为冻结 `515432451d4eba5c5e5e1a7a4e6df55680294c42` 和上一版诊断 `de9eb44`。服务器实际任务可用只读 `throughput --audit-frozen --job EXP-L-RECOVERY__medium_gate_train` 核实。用户已核实实际 Gate 的十轮、Batch 6、workers 16、prefetch 2、AMP、pin memory、persistent workers、无训练解码缓存及 Torch 2.5.1+cu124。第一组沿用实效设置。 [用户回报与续作](../HANDOFF.md#2026-12-02-首次维护申请的服务器兼容性) · [历史观测](../../records/experiments/phase4_full_20261130_r01/README.md)

| 项目 | 冻结 Gate | 诊断入口及需核验内容 |
| --- | --- | --- |
| 训练协议 | Gate 十轮从兼容 checkpoint 初始化。RECOVERY 静态模板为 workers 4、prefetch 1、早期 20 步 Event、seed 20261101、max LR 0.0002、block LR 比率 0.1 | 默认优先取实效 loader、派发记录或任务协议。使用已核实的 16/2，省略静态 4/1 条件。窗口单独关闭早期 Event |
| 样本和数据 | 逐 epoch 固定 sampler，按 seed、epoch、行号固定增强。drop-last、NumPy pipe、pinned memory、非阻塞 H2D | checkout 保留这些结构，DataLoader 构造改为公共函数。解码缓存适配、命中统计、训练数据和方法路由已扩展，需对照实际 paths、缓存和增强后的输入 |
| Gate 与优化器 | DINO 冻结，Gate 四处残差注入，从相同 seed 初始化。原训练采用 AMP、梯度裁剪、成功更新后 OneCycle，以及每 20 步同步 | 源码比对保留原 Gate 路径和两次 `get_scale()`。checkout 重构了 optimizer 配置和 OneCycle 的 Torch 签名兼容，扩展了其他方法路由与数据配置。有效 dtype、Torch/上游、更新与点序以真实回执核对 |
| 计时和断点 | 长训中后段包含实际日志、训练调度及原存盘策略 | 诊断为新进程的早期短窗，40 步预热后测量，短训在首 epoch 停止并保留原总调度步数。窗口边界单列 CUDA 排空，默认省略权重保存，模块与时间线的额外插桩分别采集 |
| 正式评测 | 已训练 Gate 权重上的完整六路 clean，走冻结 SemSegTester 及预测缓存 | 独立 TTA 诊断使用原始兼容权重、有序短窗口及既有流式聚合。固定点、TTA、写盘和权重口径后才能量化工程变化 |

先将 `protocol_comparison.json`、`loader.json`、`provenance.json` 与冻结回执并列登记，标出实际证据缺项。正式晚期训练与独立 checkout 短训有代码、取样时段和记录口径差异。性能收益要从同一 checkout 基线和只改一个因素的配对得到。需要量化冻结到 checkout 的迁移差异时，另做匹配时段且一致仪器的桥接对照。
