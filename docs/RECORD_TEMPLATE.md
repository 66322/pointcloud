# 实验名称 / run_id

首轮用一个共同种子配对候选与直接对照。先写已有的匹配 run_id 和本次新增的比较，再决定需要启动哪些任务。正常六路和各个缺失、扰动条件分别填写同条件的 mIoU 差值（百分点）。

- 更新时间与时区；最新观测事件时间（未知写未知）：
- 来源：用户服务器回执 / 直接服务器产物 / 本地合成测试 / 独立重跑：
- 状态及适用时刻：pending / running / completed / failed / blocked / inconclusive：
- 目的、可证伪假设和唯一变化因素：
- 对照run_id、训练预算、评价条件（clean / 相机子集 / 偏移）：
- 实际执行代码commit、有效配置、快照来源（与记录提交commit分开）：
- 数据划分、train/val帧数、帧清单来源、类别/标签定义：
- 初始checkpoint来源、严格加载与DINO冻结审计：
- seed / epoch / 单模型batch / 优化器与调度 / GPU（仅0/1）/ TTA：
- 精确命令、nohup父PID/日志、独立输出目录：
- 最终mIoU/mAcc/OA、逐类与分组；未知字段为null：
- 计划迭代、成功更新、AMP跳步；推算项标明推算：
- 耗时/显存及计时范围；未知不估造：
- 失败与依赖阻断、重启/重排、旧输出保留位置：
- 能支持的观察、尚不能支持的结论：
- 下一步与仍需验证的问题：
- 证据文件链接及尚缺文件：

按records/experiments/<run_id>/归档，分析放records/analyses/，同时更新docs/HANDOFF.md、EXPERIMENT_MASTER.md和必要的路线状态。没有完整服务器原件时使用reported_results.json、summary.reported.json等明确名称，不伪造export_record的status/provenance。

不例行要求数据/权重/点数组SHA；不把6019帧当6019次独立训练重复；不以训练loss取代最终验证结果。新模型/特征/投影/TTA设置使用新输出目录。

## DITR 性能诊断记录

| 字段 | 填写内容 |
| --- | --- |
| 对照 | 两个 run ID、唯一变量、假设与反证、各自执行 commit、冻结及上游 commit、权重标识、同卡序号及硬件/软件版本 |
| 协议 | 时间和时区、真实数据 split、顺序配置/token、seed、方法、Batch、实际 workers/prefetch、有效更新预算、精度、增强/TTA/缓存、预热及稳定/插桩窗口 |
| 吞吐 | 秒/步或秒/完整帧、帧/s、进入模型的点/s、原始点/fragment 数、host 平均/P50/P95、窗口末 GPU 排空、数据等待 |
| 资源 | Torch allocated/reserved 峰值、NVML 采样显存和 GPU 利用率、样本数、CPU 预算及各类压力 |
| 细节 | 阶段调用数、流内与 host 的 inclusive/exclusive、模块显存、实际点数、周期/退出同步、AMP 成功/跳步、缓存 hit/compute、checkpoint 计时 |
| 时间线 | trace 窗口及工具版本和权限、关键 CPU launch/GPU 空窗、关注算子、自耗时、可复现位置、失败原因 |
| 正确性 | 输入/增强、forward、Loss、梯度、更新、溢出、LR、断点、同点预测、完整 mIoU/逐类及各自证据 |
| 结论 | 观察及误差、支持或反证哪条假设、未验证项、下一组唯一变量、轻量回执链接 |

优先归档脱敏后的 summary、采样简表和对照分析。完整 trace、权重、预测及机器绝对路径留服务器；GPU 实测缺失时根因、收益、精度写待验证。
