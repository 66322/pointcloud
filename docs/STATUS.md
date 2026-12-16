# 当前决定与项目进度

## 2026 年 12 月 14 日 · 接手先读

**先读[完整训练方案](EXPERIMENT_PROPOSALS.md)与[95 次训练和 288 项评测复盘](RESEARCH_PLAN.md#full-evidence)。** 四支各选直接对照。用户计划审核具体方案后由 DeepSeek 编写代码。目前没有授权实现、服务器训练或排队。此前[12 月 13 日复盘](RESEARCH_PLAN.md#evidence-1213)与[研究讨论稿](FOUR_BRANCH_RESEARCH.md)作依据。

| 要继续的工作 | 对照从哪里取 | 当前边界 |
|---|---|---|
| 复现论文或沿论文做改进 | [复现总表](REPRODUCTION.md)及各论文原配置 | 复用 PTv3 的完整训练。DITR 现有成绩来自作者权重。独立训练待审 |
| 续做某组历史实验 | [实验总表](EXPERIMENTS.md)中的同组参照和对应回执 | 12 月 13 日服务器补件已对应全部 129 项。P1、F0、M1 等按各组初始化和训练条件比较 |
| 比较新结构 | [待审实验设计](EXPERIMENT_PROPOSALS.md)列出实际参照与候选设置 | 先确认比较关系、训练和评测预算，有改动先写明原因再请用户决定 |

**12 月 14 日用户决定**　两张 H100，时间与方案数量不设上限。点云可独立对点云，比图像、几何对应、融合时各选相应任务的直接基线。沿各自完整轮次或步数，组内种子保持一致。撤回第 6 或第 10 轮收尾的提议。每轮保留损失、实测学习率、验证 mIoU 和类别错误，非分割任务记录对应主指标。详见[记录约定](EXPERIMENT_PROPOSALS.md#reporting)。

**协议来源**　[PTv3 自训](REPRODUCTION.md)为 50 轮、种子 28024989。DITR 按作者实跑，nuScenes 50 轮、24549500，SemanticKITTI 50 轮、32226192。其他模型用各自协议。新任务的候选种子、周期和结构尚待逐项审核。历史 20261101 没有跨组通用含义。论文最终成绩和自训正式评测按同口径比较。

**决定来源**　12 月 9 日用户要求复用已有基线、按作者设置复现，12 月 13 日明确 AI 不得自行更换对照，12 月 14 日明确全程训练与四支独立。后续决定更新在此，实际结果填回原记录。

## 服务器记录范围

先查 [main 的服务器回执](https://github.com/66322/pointcloud/tree/5e0092fdf52940ffcc8e6f259947505d29c5ddf2/records)，其最近归档为 12 月 11 日 15:02（北京时间）。再查本分支 12 月 13 日 22:06 的[原始进度与回执索引](../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/progress.json)，用户已用提交 [55339d4](https://github.com/66322/pointcloud/commit/55339d462db591d3aaa3e14c749a7c14729fb07c) 上传。进度仅代表采集时的旧队列。

## 已核实的历史进展

- [历史总表](EXPERIMENTS.md)汇总 [574 份任务回执](../records/analyses/all_job_receipts.csv)。按批次和任务去重后有 535 项，完成 95 次训练、271 次评测、61 次诊断，另有 101 项阻塞、4 项失败、3 项复用。11 月另补 17 次评测，合计[288 条](../records/analyses/evaluation_evidence_20261214.csv)。94 次训练和 284 条评测来自 2、6、10 轮。错误标签映射涉及的离线诊断已撤回，原始记录保留。
- PTv3 已完成自训和十 TTA 终评，普通验证最佳 78.17、终评 80.62。DITR 作者权重复评 82.48，尚未独立训练。权重位置见[复现记录](../reproduction/ptv3/README.md#自训权重定位)。
- 用户回传的 73 项成绩与服务器上传全部一致。129 项中完成 30 次训练与 73 次评测，阻塞 23 项，复用 3 项。7 项沿用旧训练未获确认，牵连 13 项评测，另 3 项 M1 偏移评测未达原定条件。[逐项原因](EXPERIMENTS.md)已核对。无需重启队列。
- [按场景配对复算](../records/analyses/redesign_20261213_comparisons.csv)显示，P1 逐点残差增加 0.375，去掉一个高影响场景后变为 −0.159。F0 隔离组合在六路提高 0.506。M1 模糊增强在模糊下增加 0.911，一致性的额外抗模糊收益尚不明确。差值单位为 mIoU 百分点。
- 在前视条件下，F2 联合组开图后净改对 127,255 点。区域融合加本点细节后比仅语义组在前视锥内 +1.222，锥外 −3.554。支持度路由投影行数减少 86.31%，六路计时基本不变。结论及局限见[第 23 节](RESEARCH_PLAN.md#evidence-1213)。
- 重构版 [F0](../experiments/invalid_visual_feature_isolation/) 和 [P1](../experiments/point/local_structure_residual/) 有数据入口，尚无该版本的 H800 训练验证。本分支以 `deepseek/refactor` 的 `a4a3a11` 为起点，只同步研究记录与说明。其他本地分支的代码修复不在本次同步范围。

## GitHub 轻量记录同步

服务器记录同步到 [codex20261213](https://github.com/66322/pointcloud/tree/codex20261213)。[终端记录](../records/experiments/redesign_simple_20261210_024032/20261213_terminal.txt)和[当时的对照](../records/analyses/redesign_20261213_reported.csv)保留供追溯。实际来源、时间和训练设置以服务器原件为准。

**本批已经上传，无需重新采集。** 下列为后续同类采集的示例。从独立同步副本读取相邻项目的目标运行目录。[采集脚本](../scripts/collect_server_receipts.py)只用 CPU 和 Python 标准库，写入同步副本的 `records/server_uploads/<run_id>/<UTC 时间>/`，不写原运行目录。

```bash
dest=$(python scripts/collect_server_receipts.py --research --run ../pointcloud/runs/redesign_simple_20261210_024032) &&
git status --short -- "$dest"
```

- `progress.json` 的 `research_counts` 汇总实际收到的配置、轨迹、逐类评测及阻塞原因数量。`terminal_evidence` 按任务定位原件，未变化的回执可引用之前的时间目录。只将本次生成的目录推到 `codex20261213`。
- `blocked.json` 单列阻塞说明、依赖状态、原条件和已有的按场景判断结果。原因取队列或任务状态的脱敏摘录，未提供时留空。查看是否有未通过阈值、历史复用缺证或依赖未完成等情况，区分实际运行异常。
- `jobs/` 中的 `planned_protocol` 来自批次配置，实际训练看 `experiment.json` 和 `provenance.json`。`training_samples` 保存 `trajectory.jsonl` 中已记录的轮次、步数、损失及可用的学习率等字段。旧版通常每 20 步采样。没有记录的学习率或验证成绩不反推，采样损失均值不视为全轮均值。
- 评测保留已有的逐类 IoU、混淆矩阵、分组、同权重点头对比、投影行数、耗时和场景混淆矩阵。大于 2 MB 的汇总只提取统计字段，纯点参考视角保留六路与仅前视。数据、权重、逐点预测和整份训练日志留在服务器。收到新回执后按 `run_id + job_id` 对照，不重复累计。

## 仍缺的历史证据

- 若能找到 PTv3 自训原日志，补第 2、6、10、20 轮和最佳轮。12 月短训缺逐轮验证和实测 LR。旧运行环境有未提交改动，差异文件未附。28 项评测没有场景矩阵。均不为补表重训。
- [固定点集的相机覆盖对照](../records/analyses/camera_coverage_effects_20261213.csv)是旧回执复算。六路外分数变化的具体原因还需分离，不能直接归因于某个模块。
