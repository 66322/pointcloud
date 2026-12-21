# 20261218_core 实验状态分析

## 数据来源和状态

2026-12-21 10:25 CST 服务器观察结果及两批 259 份文件归档于 [20261221 快照](../server_uploads/20261218_core/20261221_022518_419395_UTC/)。上传提交 09737b1d18bea99a88588ffbfe9b9631cf50ec7d。执行检出在导出时为 ad4188ab180c3edbd7b400c5c0e94687d5110717，任务进程可能启动于更早版本，代码版本须按具体任务核对。权重和断点未上传，清单未报告缺少的批次或大文件。观察时 GPU 0 为 0%，GPU 1 正运行 VLLM::Worker_TP0_EP0（另有一个 Python 进程）。不能据此断定整台机器停止。

原批次 12 项调度状态为 completed 6、failed 3、blocked 3。原 RGB 训练因 NameError 失败，后续独立补跑批次的 RGB 训练和评测均 completed。补跑状态命令列出的其他 pending 属于生成的完整队列视图，补跑实际只选择了 RGB 训练及评测，不能算新出现的未完成任务。

最近一条已归档的任务结束回执为 RGB 补跑评测 completed，updated_at 对应 12 月 20 日 16:46:30 CST。原批次在 11:43:17 CST 报告最后一项匹配训练失败后无其他待执行任务。观察时相关训练和调度进程查询无匹配；现有证据支持两批结束，无法仅凭这些日志确定服务器平台事件或其它进程的状态。

## 已完成的主要结果

| 实验 | 结果 |
|---|---|
| P0′ 点云基线 | 50 轮完成，最佳第 45 轮，普通验证 78.2045%；clean 原始点终评 TTA 1 为 78.4536%，TTA 10 为 80.0176% |
| RGB 原块 | 补跑完成 50 轮，最佳第 22 轮，前视稀疏投影点评测 mIoU 59.9990%，6019 帧、16801600 点 |
| RGB semantic_detail | 50 轮完成，最佳第 22 轮，相同统计口径下 mIoU 61.9937%，6019 帧、16801600 点 |
| D0/F0 融合 | 两组历史最佳权重均完成 clean、only_front、none 的单次终评，均为 6019 帧 |

RGB 两组相差 +1.9947 个百分点。两组为单次训练的组合方案比较，不能单独归因于其中某个组件。图像稀疏投影点 mIoU 不应与全场点云 mIoU 混比。已上传训练曲线和逐场景数据，进一步比较需核查评测样本、完整实现与训练随机性。

| 融合评测条件 | D0 mIoU % | F0 mIoU % | F0 − D0，百分点 |
|---|---:|---:|---:|
| clean | 82.4053 | 81.9041 | -0.5012 |
| only_front | 50.7669 | 46.8727 | -3.8942 |
| none | 40.4011 | 34.1054 | -6.2957 |

这两组各为单次训练，评估条件均为 TTA 1。F0 是旧权重在当前包含额外越界过滤的实现下重评，不能当成该过滤规则下重新训练的效果。none 不跳过视觉编码。指标和数据来自 [主批次汇总](https://github.com/66322/pointcloud/blob/09737b1d18bea99a88588ffbfe9b9631cf50ec7d/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/core_results_observed_20261221_102504.csv) 与 [RGB 补跑汇总](https://github.com/66322/pointcloud/blob/09737b1d18bea99a88588ffbfe9b9631cf50ec7d/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core_rgb_retry/core_results_observed_20261221_102504.csv)。

## 失败任务

- [点云整网日志](https://github.com/66322/pointcloud/blob/09737b1d18bea99a88588ffbfe9b9631cf50ec7d/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/job_records/point-full_point_model-full/batch.log)显示 12 月 20 日 06:38:17 左右退出，尚未出现第一批更新。日志显示优化器组学习率为 0.0002、0.00002，而检查要求新层为 0.002。代码先构建调度器，再检查当前学习率，OneCycle 的 div_factor 设为 10，导致检查比较预热起点和期望峰值。当前证据支持这是误检查的直接原因，仍需核对参数实际分组与完整调度再修复，不能据此断定训练效果。
- [局部匹配日志](https://github.com/66322/pointcloud/blob/09737b1d18bea99a88588ffbfe9b9631cf50ec7d/records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/job_records/matching-local/batch.log)显示 12 月 20 日 11:43:17 左右失败，在创建 DINOv2 特征提取器时出现 LocalEntryNotFoundError。需核对该启动入口实际使用的缓存路径、模型标识和离线环境，以及权重文件可用性。图像分支后来成功加载不能证明该入口读取了相同环境。
- 原 RGB 基线因 offline_env 作用域错误在首步前失败，补跑已完成。不应将原批次的 failed 当成最终 RGB 结果。

这些任务的评测受训练失败阻塞。后续修复与补跑应保留已有结果和输出，按检查后的协议决定；本分析未启动任何服务器训练。
