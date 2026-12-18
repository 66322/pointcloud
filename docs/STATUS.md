# STATUS — 当前状态（2026-12-18）

`main` 是正式科研资产入口；两轮审查、修复和历史恢复记录见 [审计入口](audits/cleanup_20261216/README.md)。实时分支、保护和 PR 状态以 GitHub 实况为准。历史服务器数字不是实时状态；清理工作未访问服务器，也未训练。

## 当前实验调整（2026-12-18）

服务器重启后的数据快照与中断训练分析见
[实验调整与执行计划](EXPERIMENT_EXECUTION_PLAN_20261218.md)。当前服务器执行优先使用
[精简核心队列](CORE_EXECUTION_PLAN_20261218.md)。当前 `codex` 分支已加入：

- 核心调度与汇总入口 `full_training/scripts/run_core_batch.sh`。五次新训练为点云基线和整网、图像原块和语义细节、局部匹配。七个评测任务含历史 D0/F0 的三条件补评。
- RGB 离线预检和训练共用冻结编码器，同步翻转图像和稀疏坐标。点云和图像记录采样梯度，匹配修正梯度范数计算，F0 修正视觉投影统计。
- 启动时检查旧心跳与进程，中断的核心训练按原目录断点恢复。完整消融和复现仍保留独立入口。

数据驱动调整原件见
[`records/analyses/experiment_adjustment_20261218.md`](../records/analyses/experiment_adjustment_20261218.md)。

尚未启动新训练，也没有访问或操作服务器。D0/F0 训练期验证结果不能替代 clean/only_front/none 正式终评；timesync 仍因 `previous_pose`/tracking 链缺失而不可判定。严格 2×2 和单机制拆分已经降为按结果触发的扩展任务，不再阻塞核心队列。

## 下一项科研任务

由用户在服务器查看 `plan`，核实前一批最佳权重和离线缓存。按核心计划执行并回收普通验证、正式终评及训练轨迹。CPU 自检和历史回执复算已经通过，真实卡、数据与外部依赖尚待服务器实测。项目阅读和方案审查已有记录，后续对具体结果补查。

## 资产与缺口

- [实验与 95 项训练追溯](EXPERIMENTS.md)；[论文复现](REPRODUCTION.md)；[方案唯一入口](EXPERIMENT_PROPOSALS.md)。
- `source_snapshot`、工作区 SHA/dirty、上游与当前迁移代码分别登记；缺失的工作区 diff、日志、数据与权重不能由整理恢复，见 [缺证清单](audits/cleanup_20261216/EVIDENCE_GAPS.md)。
- 历史 PR 与分支保全依据见 [远端归档清单](audits/cleanup_20261216/REMOTE_ARCHIVE_MANIFEST.tsv)；四个本机独有历史版本见 [本机资产](audits/cleanup_20261216/LOCAL_ONLY_ASSETS.md)。后续不得擅自删除历史标签和备份。
- 正常获取远端、在自身授权分支提交推送、创建 PR 和复检允许；服务器操作和训练仍须单独授权。

旧状态原文见 [历史快照](archive/STATUS_before_integration_20261216.md)。
