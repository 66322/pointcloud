# DITR 训练与评测性能诊断计划

## 证据与版本审查

- 2026-12-02 北京时间 17:36 的用户观测中，Gate / Center Select 为 0.512 / 0.508 s/step，GPU 利用率短采样均值约 60% / 62%，近千步变异系数为 1.93% / 1.49%，阻塞取数约 0.35–0.38 ms/step，早期 H2D 约 2.5 ms。显存约 23 GiB，CPU、内存及 I/O 压力为 0。阻塞取数占约 0.07%，本窗口不优先扫 workers 或缓存。单次 SM 采样及早期 CUDA Event 无法测量实际 kernel 活跃占比或确定根因。[Phase 4 已登记观测](../../records/experiments/phase4_full_20261130_r01/README.md#2026-12-02-1736-用户-gpu-吞吐观测非正式回执)
- 正式回执记录冻结 source_git 为 `515432451d4eba5c5e5e1a7a4e6df55680294c42`。开发审查基点为 `9488ff871e0c4d9a26f40718c704d7bd1fe4004b`。两者的训练、模型策略、数据、评测及配置适配均有差异。服务器冻结文件及上游实际加载版本待逐项确认。[冻结回执](../../records/server_uploads/phase4_full_20261130_r01/20261202_085635_757129_UTC/progress.json)
- 比较冻结/开发时需登记整套 adapter 及上游 commit、实际协议、配置/初始化、缓存和 GPU。旧短训复制冻结包并覆盖当前 trainer，只登记为混合短训。新模式使用一个完整检出。原冻结队列的历史观测是线索。若需要量化代码漂移，须在独立目录中以等价仪器和协议重测冻结代码，单独登记差异。本轮不运行该对照。

| 现成能力 | 用途及口径 |
| --- | --- |
| `throughput.py` / `start_throughput.sh` | 重用冻结方法协议、显式 GPU、项目锁、预热/稳定时间窗口、无需保存训练权重及资源采样。旧入口为暂停后的历史协议。 |
| `train.py` / `training_setup.py` | 真实训练、AMP 有效更新、OneCycle 调度和断点。原 Event 采训练尝试 21 步起的短窗口，报告 H2D、前后向、optimizer 及前向模块均值。不同层级范围重叠，且 Event 区间包含流上的空档。AMP scale 两次读取、每 20 步同步、低频日志及实际保存分开看。 |
| `training_data.py` / `resource_monitor.py` | 样本与 epoch 键控增强、固定顺序、NumPy pipe、主进程 pin、非阻塞拷贝。取数等待是主进程暴露的停顿。worker 工作量可以并行。复用显式 GPU 0/1 资源采样及 affinity、cgroup、压力字段。 |
| `training_models.py` / 固定上游 | DINO 冻结，按方法采样，对点云做 serialization、sparsify、Embedding、逐层 Encoder/Decoder、Pooling、Unpool 和视觉注入。实际涉同步还包括深度/网格推断、动态 attention padding 与索引。以算子 trace 对照模块区间。 |
| `evaluate.py` / `data_pipeline.py` / `calibration.py` | 常规 On-disk TTA 测总时长、等待与缓存调用。已存在流式 TTA 和独立 calibration shard 写盘。图像缓存按帧、encoder、autocast 和精确输入相等复用，GPU `torch.equal` 自身可能形成同步。 |
| `inference_profile.py` | EXP-EFF-1 无 TTA 部署口径，单次体素代表点 forward、事件、读图/编码调用、点位与预测校验。独立于完整 TTA。 |
| `first_update.py` | 可重用真实首步有限数、DINO 冻结与梯度连接审计。首步开销归入预热。 |

## 直接对照与判据

| 并列假设 | 支持或反证 | 唯一变量的后续对照 |
| --- | --- | --- |
| 主机同步或 launch 饥饿 | 对齐 cuda runtime 的阻塞调用、kernel 结束和次一 launch。对照每 20 步与普通步。找 `aten::item`、GradScaler、索引标量转换。若 kernel 持续排队且主机读数很短，降低优先级。 | 单独改 AMP 状态获取，或单独改日志同步。有效更新、注入溢出、Scheduler 与断点必须实证。 |
| 算子或碎片化 launch | 看 sort/unique、稀疏 indice 生成与卷积、scatter/gather、FlashAttention/GEMM 累计和尾延迟。把实际场景点数、各层点数及可用 attention 路径关联到每步。热点稳定后用 NCU 取少量代表 kernel。 | 一次只处理一个已证实热点。保持点序、掩码、梯度及训练语义。 |
| 图像编码或跨模态采样占比高 | 对照 DINO 编码、投影/采样、Decoder 各级注入。评测比较真实 DINO 调用、缓存 hit 和 GPU 精确比较成本。训练需先核对随机增强后的输入。 | 评测先做缓存开关等价对照。训练在实际输入等价时才做缓存对照。 |
| 数据链或评测 TTA/指标/写盘 | 在训练和评测分别拆 raw/get_data、CPU 预处理、取数、H2D、TTA 合并、指标。有写盘的常规评测另计存档。若实际等待下降却吞吐未变，优先沿模型链路排查。 | 单独对比 prefetch/解码缓存或指标流式路径。保留增强、原始点顺序和评价协议。 |

采用同一完整 nuScenes 数据、兼容权重、配置/方法、seed 20261101、GPU 及实际 workers/prefetch，记录点数、吞吐、延迟、显存、同步、成功更新和跳步。训练默认 Batch 6、workers 16、prefetch 2，40 步预热后先测 120–200 步普通吞吐，随后分次用 5–20 步采阶段、算子、时间线。一组对照先锁定 Gate 或 Center Select。跨方法对比单独报告。按相同初始批次对照 A/B，查看窗口波动再决定是否补做，前两次顺序相反可查热缓存偏差。短 TTA 评测按同序 token 取 40 个预热帧及后续 120–200 个测量帧。采样性能的单位为完整帧，保留每帧 fragment 数和重复进入模型的点数。科研精度仍按完整、同口径验证集判断。

任何候选合并前对照输入/增强、forward、loss、未缩放梯度、参数更新、成功更新与溢出、LR 轨迹、恢复对照、完整同点预测及 mIoU。BLAS 精度、视觉分辨率、点数预算、有效 Batch 或训练预算变化单独登记。Batch 8/12/16 的吞吐探索需记录 LR/预算/显存与科学解释。服务器有授权且活动队列终态后才执行，本轮无 GPU 结果。
