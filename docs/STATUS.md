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

2026-12-18 用户在服务器检出 `codex@e72cfa6`，启动 `20261218_core`。据用户提供的终端和 `job_records/rgb-_rgb_base/batch.log`，GPU 0 上 DINOv2 预检通过（指纹 `4d0f934599f344f6`，输出 1×1296×1024）。RGB 原块在写入配置时因 `offline_env` 未定义退出，尚未读取数据，关联评测阻塞。调度器原有的 `GPU=1` 字段表示申请卡数，实际启动卡为 0。

服务器已快进到 `codex@ad4188a`，修复了 RGB 共用入口的变量作用域。新增的启动自检在修复前复现同一异常，修复后底座与特征变体的 `smoke.py` 均通过。用 CPU 替代编码器和合成帧验证了两组各一次参数更新、验证、权重回读和评测。用 Linux 模拟调度器验证了补跑等待和任务选择。服务器已发出 `retry-rgb` 命令（PID 182035），尚未看到等待日志及真实 RGB 更新回执。

### PTv3 基线首轮实测

来源为用户贴出的 `20261218_core/job_records/point-_ptv3_base/batch.log` 节选（GPU 0，PID 166279）。进程启动时检出 `e72cfa6`，更新至 `ad4188a` 未改动点云代码。

- 16:45:51 完成第 1/50 轮。训练 1239.5 秒，验证 410.0 秒。平均总损失 1.222008，主交叉熵 0.568465，轮末两组学习率 0.00109849 和 0.00010985。训练期普通验证 mIoU 为 48.3742%，尚无原始点或 TTA 终评。日志报告已保存 `model_best.pth` 和 `model_resume.pth`。
- 首轮 2344 次尝试中更新 2342 次，按训练器计数 AMP 跳过 2 次（0.085%）。16:47:12 第 2 轮第 196 批累计尝试 2540 次、更新 2538 次，第二轮截至该处未新增跳步。

## 下一项科研任务

保留当前队列，跟踪点云后续验证和 AMP 跳步。查看 `retry-rgb.log` 核实[补跑](CORE_EXECUTION_PLAN_20261218.md#rgb-启动失败后的补跑)进度，分别回收原批次与补跑批次的结果。D0/F0 三种相机条件下的终评待回收。timesync 仍缺 `previous_pose` 和 tracking 链。

## 资产与缺口

- [实验与 95 项训练追溯](EXPERIMENTS.md)；[论文复现](REPRODUCTION.md)；[方案唯一入口](EXPERIMENT_PROPOSALS.md)。
- `source_snapshot`、工作区 SHA/dirty、上游与当前迁移代码分别登记；缺失的工作区 diff、日志、数据与权重不能由整理恢复，见 [缺证清单](audits/cleanup_20261216/EVIDENCE_GAPS.md)。
- 历史 PR 与分支保全依据见 [远端归档清单](audits/cleanup_20261216/REMOTE_ARCHIVE_MANIFEST.tsv)；四个本机独有历史版本见 [本机资产](audits/cleanup_20261216/LOCAL_ONLY_ASSETS.md)。后续不得擅自删除历史标签和备份。
- 正常获取远端、在自身授权分支提交推送、创建 PR 和复检允许；服务器操作和训练仍须单独授权。

旧状态原文见 [历史快照](archive/STATUS_before_integration_20261216.md)。
