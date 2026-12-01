# Phase 5 深化机制与部署效率的本地证据

## 执行范围与回执

合入 Antigravity 专项提交 `10b3ed5`。科研文档保留论文引用的统计条件和历史计划，实验执行以[本轮分组协议](../../docs/research/literature_202611/17_deep_mechanisms_propagation_and_open_problems.md#本轮实现协议)为准。原 Phase 4 保留静态 797 项（232 训）与冻结 695 项（208 训）的两套口径。49 项前置诊断完成仍为历史回执，本轮无实际服务器会话。实际差额、当前运行状态、资格和终态产物以 [独立只读审计](../../docs/PROPOSAL_RUNBOOK.md#phase-4-冻结队列只读核查) 取证。

| 注册选择 | 训练 | 评测 | 直接对照及合并 |
|---|---:|---:|---|
| EXP-P2-BoundaryProp | 10 | 70 | DITR、B6 KNN/几何、B24 边界 CE、B30 几何软/硬、语义软/硬及同辅助控制、不确定性。 |
| EXP-P2-ProtoMatch | 6 | 42 | DITR、B6 KNN/LaCT、全局、在线、在线无相似度拒配。独立 PTv3 与匹配的教师蒸馏另从 P1-A/P1-C 查验，避免建立重复训练。 |
| EXP-P2-RegionProp | 4 | 28 | DITR、B6 KNN/几何、项目网格区域内可见均值。 |
| 上述三组分别合并两轮及十轮，每个预算 | 15 | 105 | 相同条件合并 5 个训练和 35 个评测登记。两轮与原 P1-B 合并为 29 训、203 评。 |
| EXP-EFF-5 50 轮 | 4 | 4 | 既有 B8 DINOv2 晚融合 PTv3/LitePT 两基线与各自区域臂。需要确认历史权重、输入、50 轮预算、共同头及执行版本。 |
| B1 S/14、L/14 DiveUp | 4 | 4 | 各尺寸一个同尺度线性直接对照，沿用 S/14 Batch 4 与 L/14 Batch 6 的原协议。纳入现有 B1，EFF-3 不开独立赛马。 |

队列预览给出静态节点，与历史兼容产物或外部依赖确认后的实际派发区分。阶段证据包括配置、有效初始权重、种子、TTA、原始点序、掩码、软件和数据版本。只有匹配记录才能复用。在实际部署前优先检查 B8、P1-A/B/C 和 B1 的完成回执。固定参考点退化和恢复是同点预测转移，另报基线正确点条件退化率，传播路径归因由边干预回答。

## 实现及测试

- EXP-EFF-1 用 [inference_profile.py](../../pointcloud_lab/inference_profile.py) 与原评测入口共享模型加载和 CUDA 剖析，锁住实际上一阶段终态。记录 Batch 1 无 TTA、实际读取与编码调用、H2D、子模块和端到端墙钟、显存、参数以及 Linear/Conv2d MACs 子集。通过三个同权重无视觉观测路径的 CPU logits 一致性测试。潜在热缓存效果以反序配对复核。正负结果和单卡真实 ms、精度均待回执。
- B30 经真实模型挂接，不用推理标签。B6 邻域上比较门控的唯一主要变化。测试区分跨边门控、无源恒等、特征和 logits 更新，以及标签扰动不进入推理。B31 训练软门使模拟低置信初始化获得梯度，同帧硬拒配防止缺席类借用其他原型。B27 区域内传播经模拟模型前向和严格重载。实验全程仅验证参与预测，正式收益由 TTA 判断。
- B26 分别统计准备后像素、patch 和点覆盖，并可选只编码仍有投影的视图。视图索引压缩仍需读图，真实 token 数、固定分辨率以及路由开销按运行产物分别报告。局部 token 合并、ROI 与粗细编码尚待 DINOv2 位置对齐验证。B29 学习型提前门尚无真实模型集成结果。B28 实现了独立的过去帧世界坐标缓存及场景、TTL、动态掩码测试，未改写任何实际稀疏层跳算。
- Windows CPU 回归包括 11 项新增测试，固定版本 DITR 源码契约继续验证。全套 167 项，165 通过，2 项缺官方 S/14 与点云探针资源跳过。Phase 4 静态复核及原始点对齐通过。本轮复用真实 SemanticKITTI 首帧、SemanticSTF 250 帧覆盖记录，无新增 GPU 或服务器精度值。[测试文件](../../tests/test_deep_mechanisms.py)

## 外部资源及剩余验证

| 资源 | 准备情况 | 下一项实际验证 |
|---|---|---|
| DiveUp | 已取得固定作者源码 `14710442dd9eeecd2dd37f933ca9a23674f0eb4f` 及发布 `model_25000steps.pth`，SHA256 `2e8eea1f5e8234d3733cae91ce5d7f553833fdd6b592dec276a7553ef49cddf4`。作者结构使用 662,528 参数，发布权重两次严格 CPU 加载通过。导入测试用禁止调用的 NATTEN 占位，未执行其算子。 | 核对真实 Torch/CUDA ABI、NATTEN 和 S/14 权重，跑 S/14/L/14 单帧以及分组正式验证。权重目录留本机或授权服务器。 [作者源码](https://github.com/Xiaoqiong-Liu/DiveUp/tree/14710442dd9eeecd2dd37f933ca9a23674f0eb4f) · [发布权重](https://github.com/Xiaoqiong-Liu/DiveUp/releases/tag/v1.0) · [NATTEN](https://natten.org/install/) |
| EZ-SP | 核对作者实现及公开数据集的分区/分类权重。作者官方仓库已核对提交 `8519525674c1606efdbc98f52ea23aa671f7cbb6`，保持独立准备。 | 项目网格传播无需该资源。若选官方对照，取匹配权重并验证库内标签、点密度、运动与编译依赖。作者公开的 S3DIS、KITTI-360、DALES 权重不作为 nuScenes 既有结果。 [作者实现](https://github.com/drprojects/superpoint_transformer/tree/8519525674c1606efdbc98f52ea23aa671f7cbb6) · [论文](https://arxiv.org/abs/2512.00385) |
| LitePT 与多数据集 | LitePT 沿用已登记的正式提交和接口。SemanticKITTI 首帧、SemanticSTF 250 帧沿用旧证据。 | 真 CUDA、spconv、FlashAttention、torch-scatter，以及匹配 B8 终态产物。按原手册继续完整 SemanticKITTI、SemanticSTF、Waymo 扩展。 [LitePT 作者代码](https://github.com/prs-eth/LitePT) · [下载与服务器命令](../../docs/PROPOSAL_RUNBOOK.md#phase-5-深化机制与部署效率) |
