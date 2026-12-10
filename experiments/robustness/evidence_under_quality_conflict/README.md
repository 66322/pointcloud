# 图像质量不确定性与跨模态冲突的证据式处理（evidence under quality conflict）

## 状态：**机制已实现，尚未接线到训练入口**

本目录从 `robustness/quality_conflict_and_missing` 拆出（2026-12-10），只保留"图像质量不确定性
如何进入跨模态融合决策"这一条线的机制。**这些模块目前没有被任何训练入口调用**，因此不构成
已验证结论，也没有配置与训练/评测入口 —— 不要把它当成一个可以跑的实验。

## 包含的机制（`quality_evidence.py`）

| 模块 | 研究问题 | 需要的对照条件 |
|---|---|---|
| `UPFuseDriftHead` | 图像特征在退化（模糊/过曝）下的局部漂移能否被预测 | 合成退化 + 干净特征目标（训练期） |
| `DynamicEvidentialFusion` | 用 Dirichlet 证据融合时，图像证据的折扣系数该是常数还是随质量动态变化 | 合成漂移强度 + 静态 β 对照 |
| `dirichlet_uncertainty` | 认知/偶然不确定性的分解是否正确 | 需要证据输出 |
| `TrueBidirectionalInteraction` | 让 2D token 与 3D 特征真正互相更新，是否优于单向注入 | 单向/双向对照 |
| `mmpareto_grad_balance` | 主/辅任务梯度冲突时，用 MMPareto 无害范数重标定 | 双损失训练 + 梯度冲突场景 |
| `SimMLMMoFeLoss` | 单调下界惩罚 `max(0, L_fused − sg(L_lidar))` | 需要同时训练的两条分支 |
| `MMALTSCalibrator` | 缺失模态感知的局部温度缩放能否改善校准而保持 argmax 不变 | 后处理评测（ECE/NLL，不是 mIoU） |
| `check_trainable_branches` | 检查分支是否真的有可训练参数（防止冻结 DINO 的"梯度幻觉"） | 诊断工具，不是机制 |

## 为什么没有接线

上面每个机制都需要**与现有已接线实验不同的数据条件**：合成退化强度、双分支梯度冲突、
证据输出、后处理校准评测。把它们硬塞进一个训练入口，会得到"多个变量同时变化"的伪对照。
正确做法是为每条线单独建实验，各自定义唯一变量与直接对照。

## 下一步

按价值排序，建议先做 `DynamicEvidentialFusion`（有静态 β 的天然对照，且能复用 B8 的合成退化）
与 `MMALTSCalibrator`（后处理、不需要重训，成本最低）。
