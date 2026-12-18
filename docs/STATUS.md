# STATUS — 当前状态（2026-12-18）

`main` 是正式科研资产入口；两轮审查、修复和历史恢复记录见 [审计入口](audits/cleanup_20261216/README.md)。实时分支、保护和 PR 状态以 GitHub 实况为准。历史服务器数字不是实时状态；清理工作未访问服务器，也未训练。

## 当前实验调整（2026-12-18）

服务器重启后的数据快照与中断训练分析见
[实验调整与执行计划](EXPERIMENT_EXECUTION_PLAN_20261218.md)。当前 `codex` 分支已加入：

- 批调度器的 stale `running` → `interrupted` 恢复和 heartbeat 记录；
- RGB 的 `vit_large_patch14_reg4_dinov2` 离线模型统一与 `preflight.py` 门禁；
- F0 严格 2×2 的 `masked_max_all_rows` 组、真实上游路径的原始反池化装配和 patch 特征图边界检查（真实 DITR 单 batch 契约仍待预检确认）；
- 阶段 B 的完整周期训练、正式终评和记录字段安排。

数据驱动调整原件见
[`records/analyses/experiment_adjustment_20261218.md`](../records/analyses/experiment_adjustment_20261218.md)。

尚未启动新训练，也没有访问或操作服务器。D0/F0 训练期验证结果不能替代 clean/only_front/none 正式终评；timesync 仍因 `previous_pose`/tracking 链缺失而不可判定。

## 下一项科研任务

系统重读历史方案、实际执行源码、训练过程与评测结果、科研记录及文献，分析每个网络设计的问题、位置、算子、证据、竞争方案和可验证机制，再重写研究方案。四个方向可独立研究；不预锁 DITR。E/U/F、D0 及既有队列是历史或候选，不代表新训练授权。

## 资产与缺口

- [实验与 95 项训练追溯](EXPERIMENTS.md)；[论文复现](REPRODUCTION.md)；[方案唯一入口](EXPERIMENT_PROPOSALS.md)。
- `source_snapshot`、工作区 SHA/dirty、上游与当前迁移代码分别登记；缺失的工作区 diff、日志、数据与权重不能由整理恢复，见 [缺证清单](audits/cleanup_20261216/EVIDENCE_GAPS.md)。
- 历史 PR 与分支保全依据见 [远端归档清单](audits/cleanup_20261216/REMOTE_ARCHIVE_MANIFEST.tsv)；四个本机独有历史版本见 [本机资产](audits/cleanup_20261216/LOCAL_ONLY_ASSETS.md)。后续不得擅自删除历史标签和备份。
- 正常获取远端、在自身授权分支提交推送、创建 PR 和复检允许；服务器操作和训练仍须单独授权。

旧状态原文见 [历史快照](archive/STATUS_before_integration_20261216.md)。
