# B9 融合正则：路径一致性（fusion regularization: path consistency）

## 为什么做

融合模型除了逐点交叉熵，还常加一个正则：**让融合预测不要偏离纯点云预测太远**。
PathFusion 的思路是：纯 3D 分支已经很稳，融合分支不该把它带跑偏。但如果加得太狠，
融合就退化成纯 3D，图像白给。所以这是个需要实测的权衡。

## 研究问题与两臂

| 臂 | 训练目标 | 角色 |
|---|---|---|
| `ce_only` | 逐点交叉熵 | 对照 |
| `path_consistency` | 逐点交叉熵 + **0.1 ×** 路径一致性 KL（纯 3D 侧 detach） | 候选 |

实现：同一批数据跑两遍骨干 —— 一遍带图像特征（融合 logits），一遍把图像投影全部置零
（纯 3D logits，作为 KL 的教师）。两臂的骨干、数据、种子完全相同，**唯一变量是目标函数**。

## 代码分工

| 文件 | 职责 |
|---|---|
| `objectives.py` | `PathConsistencyLoss`（B9）、`MSCRSynergyLoss`（B10，未接线）、`validate_fusion_layers`、`install_position_matched_fusion`（未接线，见下） |
| `install.py` | 两臂接线：同批双跑骨干，融合 logits + 纯 3D logits |
| `configs/b9_fusion_regularization_2ep.json` | 2 轮、Batch 2、seed 20261101、一致性权重 0.1 |
| `train.py` / `evaluate.py` | 经 `experiments/_runtime.py` 的循环 |

## 如何运行

```bash
# 本机链路验证（CPU、无数据）：两臂各 2 步
for arm in ce_only path_consistency; do
  python experiments/fusion/fusion_regularization/train.py \
    --config experiments/fusion/fusion_regularization/configs/b9_fusion_regularization_2ep.json \
    --backend mock --steps 2 --arm $arm --out runs/_b9f_$arm
done
python experiments/fusion/fusion_regularization/evaluate.py \
  --checkpoint runs/_b9f_path_consistency/checkpoint.pth --backend mock --out runs/_b9f_eval
```

本机实测（mock，2 步 `loss_last`）：`ce_only` 3.200483 / `path_consistency` 3.208774
（`path_consistency` 的 loss 里含一致性项，所以数值偏高是预期的，不能直接比较绝对值）。

## 已实现但**未接线**的部分（不要当成已验证）

| 机制 | 为什么没接线 |
|---|---|
| `MSCRSynergyLoss`（B10） | 需要 lidar-only 与 img-only 两路 logits；mock 没有独立的"仅图像"分支，硬造会得到验证不了的假对照 |
| `install_position_matched_fusion` | 用 `register_forward_pre_hook` 挂在 `backbone.enc` / `backbone.dec` 上，并全局改写 `api.assign_image_feat`；mock 的骨干是逐层调用，hook 不触发。真实 DITR 上可用，需服务器验证 |

## 已有结果

**尚无真实训练结果**：本仓库 `records/` 内没有该实验的服务器回执；mock 数字只证明链路连通，
不是科研结果。

## 限制

- 一致性权重固定 0.1，未做敏感性分析；这是本实验的次要变量，若要研究需要单独一组对照。
- 纯 3D 教师用"图像投影全置零"模拟，与"完全移除图像分支"略有差异（前者保留零特征注入路径）。
- `path_consistency` 臂的 loss 绝对值不可与 `ce_only` 直接比较（多了正则项），应比较评测指标与分类别表现。

## 迁移来源

`PathConsistencyLoss` / `MSCRSynergyLoss` / `validate_fusion_layers` / `install_position_matched_fusion`
逐字迁移自 `pointcloud_lab/fusion_correspondence.py` 与 `phase4_multimodal.py`（2026-12-10）。
