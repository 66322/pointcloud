# 实验轻量证据与回执

完整服务器输出留在runs/；这里按run_id保存可随Git同步的小型依据。两台电脑接手先读[交接记录](../../docs/STATUS.md)和[实验总表](../../docs/EXPERIMENTS.md)。

## 服务器直接上传入口

本分支的同步范围及采集方式见[当前状态](../../docs/STATUS.md#github-轻量记录同步)。新服务器轻量回执先放 [server_uploads](../server_uploads/README.md)，按 run_id 与观察时间追加。本目录保留正式实验记录与分析摘要，引用已上传证据，不重复复制原件。接手时同时检查收件箱新内容。

## 当前结果入口

优先从[按研究问题组织的实验总表](../../docs/EXPERIMENTS.md)查看目的、结果和分析；本页按批次查证据。Phase4及连续窗口已收到正式回执。普通队列与开题原型的导出方式见[运行手册](../../docs/PROPOSAL_RUNBOOK.md)。原 14 模型矩阵的历史本地验证见[开发记录](../analyses/proposal_validation_20261126.md)。

| 目录 | 已归档的证据 |
|---|---|
| [gemini_gpu0_next_stage_20261228_r02](gemini_gpu0_next_stage_20261228_r02/README.md) | [12 月 31 日终端摘录](gemini_gpu0_next_stage_20261228_r02/receipts/20261231_1026_CST_terminal.txt)含 19 项队列状态、GPU 0 读数和 S6_01 前 10 轮。S3_01 已完成，终评分数待回传 |
| [redesign_simple_20261210_024032](redesign_simple_20261210_024032/20261213_terminal.txt) | 12 月 13 日收到的终端查询与输出，去除主机与用户提示符，保留状态计数和 73 条 mIoU。[逐项对照](../analyses/redesign_20261213_reported.csv)另列。已收到[原始进度及 129 项索引](../server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/progress.json) |
| [continuous_r01_window](continuous_r01_window/README.md) | 2026-12-05：27/58完成，官方PTv3、四个纯点模型、Autonomy A及数值诊断；逐类和分析 |
| [phase4_full_20261130_r01](phase4_full_20261130_r01/README.md) | 2026-12-05：163/695完成，23训91评49诊断；L1/L2、缺图、偏移、层级、时序与风险 |
| [het_d1_semanticstf_val_20261201](het_d1_semanticstf_val_20261201/README.md) | 本地 CPU 实测 250 帧原图几何覆盖，按天气、原始标签和九共同类分层 |
| [het_p2_sk_native_frame08_20261201](het_p2_sk_native_frame08_20261201/README.md) | 官方 SemanticKITTI 验证首帧，真实 CPU 原点、标签、单前视投影及时间表检查 |
| [view_assignment_fullval_20261101_r02](view_assignment_fullval_20261101_r02/README.md) | 原权重mean82.64、first82.55；完成回执与结果表 |
| [finetune_stage1_20261101_r02](finetune_stage1_20261101_r02/README.md) | 四组两轮微调最终mIoU、成功更新、completed回执 |
| [multi_route_20261101_r01](multi_route_20261101_r01/README.md) | 11组clean、4项缺相机结果、2组失败、分时进度和重启接续；两份完整逐类JSON |
| env_baseline_audit_20261101 | 历史环境核查；不是新方法结果 |
| coverage_overlap_range_pilot100_20261101 | 历史诊断，标签相关数值受映射错误影响，[更正](../analyses/diagnostic_mapping_correction_20261101.md) |

## 文件含义

- reported_results.json / comparison.csv：根据用户回传整理；未知为null或CSV空白。
- jobs/<job_id>/summary.reported.json：用户直接粘贴的完整最终JSON，原值保留，来源由该批README说明。
- receipts/：短小原始报告/日志摘录，不含完整大日志。
- progress_snapshots.json：每份状态的观察时刻/来源；旧Counter不冒充最新计数。
- README：目的、对照、已观察结果、限制、故障和下一步。

以上reported文件不是完整export_record产物，不生成虚假的原始status.json/provenance.json/queue.json。证据层级保持“用户服务器回执”，不声称助手直接查看服务器、完成独立重跑或具备多seed支持。

## 追加服务器产物

已有目录放回执后，export_record要求目标目录不存在。将后续真实导出放入同一批次下全新的server_export_日期时间子目录，保留已有记录；不要覆盖回执或删除目录。

只允许冻结已结束的run/单项。11 月 2 日回执当时曾有任务在跑。按实际队列终态导出，11 月 8 日以后导出器按当前 queue 引用选择作业，旧归档保留。

保留配置/执行commit、指标/逐类、必要日志摘录、更新与运行成本；不提交权重、逐点预测、原始数据、凭据和大日志。不例行计算文件/权重SHA；新大下载或实际疑似损坏时才按需核对。
