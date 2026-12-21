# STATUS — 当前状态（2026-12-21）

## 20261218_core 与 RGB 补跑已归档

12 月 21 日 10:25 CST 的服务器快照包含两批 259 份文件，全部与清单 SHA-256 一致。原批次 12 项中 6 completed、3 failed、3 blocked，RGB 原块及终评在补跑批次完成，按原 12 项计划合并后 **8 完成、2 失败、2 阻塞**（5 次训练完成 3 次，7 个评测任务完成 5 个，共 10 条终评条件成绩）。最后一次补跑终评于 12 月 20 日 16:46:30 CST 结束；观察时 GPU 0 空闲，GPU 1 有其他进程。执行检出 ad4188a，原始回执 [上传快照](../records/server_uploads/20261218_core/20261221_022518_419395_UTC/)，详见 [训练与评测分析](../records/analyses/core_batch_observation_20261221.md)。

| 方向 | 最新结果及状态 |
|---|---|
| 点云 | P0′ 50 轮，最佳第 45 轮普通验证 78.2045%；单次原点评测 78.4536%，十 TTA 80.0176%。完整点云模型首步前失败，相关终评阻塞。 |
| 图像 | RGB 原块补跑和 semantic_detail 各满 50 轮，稀疏 mIoU 59.9990/61.9937%，+1.9947 pp；50 轮逐轮差均为正，15/16 类提升。组合收益待等容量不分频对照。 |
| 融合 | D0/F0 旧训练权重同条件单次原点评测 clean 82.4053/81.9041，only_front 50.7669/46.8727，none 40.4011/34.1054。缺视角退化加剧；F0 重评包含越界过滤修订。 |
| 对应 | matching-local 在初始化冻结 DINOv2 时缺缓存或权重失败，终评阻塞。 |

场景重采样区间、完整逐类和距离/边界结果见详细分析。最新核心计划来源 [codex 分支](https://github.com/66322/pointcloud/blob/10a9c2b71ebde3c48f1caee93ec7e31b000a20c2/docs/CORE_EXECUTION_PLAN_20261218.md)。本批权重路径已登记，服务器实际文件存续需按需核查。

## december_full_01 历史批次

12 月 18 日归档的 144 项调度状态为历史快照（7 completed、2 running、80 pending、54 blocked、1 failed）。D0/F0 50 轮完整训练保留，核心批次已经补齐同权重三条件单次终评，历史 D0 十 TTA 的终评仍缺。yaw、translation、visibility、multicam 已有全帧几何回执；timesync 实际补偿为零。原始停机事件和 8 小时负载分析见 [批次分析](../records/analyses/december_full_01_evidence_analysis_20261218.md)。

`main` 是正式科研资产入口，当前候选记录与结论在 [草稿 PR #6](https://github.com/66322/pointcloud/pull/6) 等待独立复检；项目 [审计入口](audits/cleanup_20261216/README.md)。

## 下一项科研任务

核查完整点云模型的 OneCycle 学习率检查与分组；核对 matching-local 的实际缓存环境及首步，之后按批准的原协议补跑失败项。RGB 已获得正向组合效果，优先考虑等容量不分频对照；F0 缺视角评测显著退化，机制解释需独立验证。下一阶段研究安排由用户决定。保留两批回执和最佳权重，实验结论待另一 AI 独立复检。

## 资产与缺口

- [实验与 95 项训练追溯](EXPERIMENTS.md)；[论文复现](REPRODUCTION.md)；[方案唯一入口](EXPERIMENT_PROPOSALS.md)。
- `source_snapshot`、工作区 SHA/dirty、上游与当前迁移代码分别登记；缺失的工作区 diff、日志、数据与权重不能由整理恢复，见 [缺证清单](audits/cleanup_20261216/EVIDENCE_GAPS.md)。
- 历史 PR 与分支保全依据见 [远端归档清单](audits/cleanup_20261216/REMOTE_ARCHIVE_MANIFEST.tsv)；四个本机独有历史版本见 [本机资产](audits/cleanup_20261216/LOCAL_ONLY_ASSETS.md)。后续不得擅自删除历史标签和备份。
- 正常获取远端、在自身授权分支提交推送、创建 PR 和复检允许；服务器操作和训练仍须单独授权。

旧状态原文见 [历史快照](archive/STATUS_before_integration_20261216.md)。
