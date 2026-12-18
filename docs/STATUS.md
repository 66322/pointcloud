# STATUS — 当前状态（2026-12-18）

## december_full_01 中断与已归档证据

2026-12-18 12:12 CST 的服务器快照已上传：144 个调度任务中 7 completed、2 running、80 pending、54 blocked、1 failed；running 是落盘标记，11:25 观察未发现相关进程，不能当作活跃任务。D0、F0 各 50 轮训练完成，最佳普通验证 mIoU 分别为 82.1094 / 81.6657；两项终评未完成。五项几何任务调度完成，但 timesync 实际补偿为零，不能算有效评测。RGB 因 DINOv2 缓存文件未找到失败。原始文件、原因、分析和恢复边界见 [批次分析](../records/analyses/december_full_01_evidence_analysis_20261218.md)。

当前工作是保存并核实已有结果；不要直接按旧 running/failed 状态重启整批。是否补评、修复资源或调整实验协议另按用户决定执行。该分析待另一 AI 独立复检。


`main` 是正式科研资产入口；两轮审查、修复和历史恢复记录见 [审计入口](audits/cleanup_20261216/README.md)。实时分支、保护和 PR 状态以 GitHub 实况为准。历史服务器数字不是实时状态；清理工作未访问服务器，也未训练。

## 下一项科研任务

系统重读历史方案、实际执行源码、训练过程与评测结果、科研记录及文献，分析每个网络设计的问题、位置、算子、证据、竞争方案和可验证机制，再重写研究方案。四个方向可独立研究；不预锁 DITR。E/U/F、D0 及既有队列是历史或候选，不代表新训练授权。

## 资产与缺口

- [实验与 95 项训练追溯](EXPERIMENTS.md)；[论文复现](REPRODUCTION.md)；[方案唯一入口](EXPERIMENT_PROPOSALS.md)。
- `source_snapshot`、工作区 SHA/dirty、上游与当前迁移代码分别登记；缺失的工作区 diff、日志、数据与权重不能由整理恢复，见 [缺证清单](audits/cleanup_20261216/EVIDENCE_GAPS.md)。
- 历史 PR 与分支保全依据见 [远端归档清单](audits/cleanup_20261216/REMOTE_ARCHIVE_MANIFEST.tsv)；四个本机独有历史版本见 [本机资产](audits/cleanup_20261216/LOCAL_ONLY_ASSETS.md)。后续不得擅自删除历史标签和备份。
- 正常获取远端、在自身授权分支提交推送、创建 PR 和复检允许；服务器操作和训练仍须单独授权。

旧状态原文见 [历史快照](archive/STATUS_before_integration_20261216.md)。
