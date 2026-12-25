# 当前实验状态　2026 年 12 月 25 日

[实验手册](EXPERIMENTS.md) · [E01 结果与分析](../records/experiments/v3_stage1_20261221_r02/README.md) · [修订后的研究规划](EXPERIMENT_PROPOSALS.md#revision-1225) · [统一评测规则](EXPERIMENT_PROPOSALS.md#evaluation-1225)

## 首阶段目前能确认什么

批次 `v3_stage1_20261221_r02`，按 [84390cb](https://github.com/66322/pointcloud/tree/84390cb6ac9500e3cc4e03c7f56032135e3152bf/full_training/experiments) 首阶段协议在 GPU 0 串行安排。以下分开列已上传文件和用户提供的终端记录，均非服务器实时查询。

| 任务 | 已完成训练 | 已完成终评 | 证据和边界 |
|---|---:|---:|---|
| E01 · D0-V3 | 50/50 轮 | 9/9 次 | [数据提交 7984faa](https://github.com/66322/pointcloud/tree/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01)，北京时间 12 月 25 日 18:21:44 提交。每次 6,019 帧、150 场景，独立状态和摘要齐全 |
| E02 · F05a-V3 | 0/50 轮 | 0/6 次 | 12 月 25 日 18:07:11 北京时间的用户日志显示第 1 轮运行中。最近输出尝试 2,300 步、更新 2,298 步。该提交不含 E02，后续进度未知 |

E01 旧协议以末轮单次为主，六路、仅前视、全屏蔽的 mIoU 依次为 **81.2581、52.3705、42.2774**。训练目录的 `eval_status=pending` 已滞后，独立回执确认九项均完成。12 月 23 日的五项回传和 12 月 24 日的七项进度已由完整原件更新。无需重跑或补评本批 E01。

## 下一步及暂缓事项

1. **优先复用 E02 记录。** 回传时按 `E02_s1_f05a_v3_r01` 检查实际代码、配置、轮次、权重身份及各评测头的状态。先对齐 E01 同条件结果，再查 `point_head → fused` 的改对、改错和净改对。`closed_vision` 共用点头预测。缺少按有效视角数分组的转换计数时注明缺项。详见[第二章](EXPERIMENTS.md#running)。
2. **下一项纯点基线优先考虑 LitePT-S。** 两处作者权重已登记，文件一致性、可加载性和项目评测尚未确认。先与已有 PTv3 统一评估，整帧可行性待 H800 实测。
3. **后续研究按点的视觉覆盖、图像质量与错误来源组织。** 先验证完整方法，观察到收益再做针对性消融和多种子复核。后续项目主评测改用固定规则选出的最佳权重和单次无增强推理，论文协议另列。E01/E02 原协议和旧数据不回写。
4. **暂缓整批接续。** V3 剩余名额、FSC 八项、GSRC 十次训练及 124 项评测均不作为新队列。原[运行说明](../full_training/docs/V3_RUNBOOK.md)和[旧控制器](../full_training/experiments/v3/continuation_queue.py)保留旧行为，尚未实施新协议。未改变服务器任务、训练或权重。

## 资源和记录入口

- [服务器资源清单](../records/server_uploads/resources/20261223/README.md) · [路径 JSON](../records/server_uploads/resources/20261223/inventory.json) · [存放规范](DATASET_STORAGE.md)。截至 12 月 23 日，SemanticSTF 已见 250 对验证点云与标签和三划分 ZIP，S3DIS、ScanNet 已核对分区和首样本。旧 SemanticKITTI 路径缺失，WHU 未见实际点云，Volt 主权重和 VaViT 压缩包下载不全。
- [复现总表](REPRODUCTION.md) · [阶段复盘](RESEARCH_PLAN.md#review-1225) · [历史审计](audits/cleanup_20261216/README.md) · [缺证清单](audits/cleanup_20261216/EVIDENCE_GAPS.md)。原始回执优先于旧状态说明，实际执行快照与文档提交分开。
- 正式入口为 `main`。按[协作规范](../AGENTS.md)在工作分支提交和独立复检。合入主分支、服务器操作或新训练另按授权执行。
