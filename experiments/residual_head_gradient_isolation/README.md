# F2 残差头的梯度隔离（residual head gradient isolation）

## 为什么做

晚期融合常见做法：点云分支出**点头部 logits**，再用一个残差头
`head([几何特征, 视觉特征])` 给**可见点**一个修正量。这里有个容易被忽略的设计选择：

**残差头的误差要不要回传给几何分支？**

- 回传（joint）：两个分支联合优化，视觉信号能"矫正"几何特征；
- 不回传（isolated）：残差头只学"如何修正"，几何分支只被自己的逐点目标驱动，
  不会被视觉分支拖着走（避免视觉退化时污染几何表达）。

## 研究问题与两臂

```
logits                 = point_logits                          # 全部点，同一目标（两臂相同）
logits[visible]        = point_logits[visible].detach() + delta # 修正只加在可见点
delta                  = head(concat(conditioning[visible], visual[visible]))

conditioning = geometry.detach()   # isolated 臂
conditioning = geometry            # joint 臂
```

| 臂（12 月编号） | 几何特征 | 角色 |
|---|---|---|
| `autonomy_redesign_residual_joint` | 带梯度 | 对照 |
| `autonomy_redesign_residual_isolated` | `detach()` | 候选 |

12 月协议：`REDESIGN-F2-RESIDUAL`，**10 轮**，
`pairs={isolated: joint}`，测试条件 `clean / only_front / none`。

## 判据（本机可精确验证）

只对**可见点的融合 logits** 反传，看几何分支收到多少梯度：

| 臂 | 融合路径 → 几何分支梯度 |
|---|---|
| `joint` | **35.890614** |
| `isolated` | **0.000000**（精确为零，不是"很小"） |

这比"看总 loss 有没有差别"严格得多：它直接证明了"信息不回传"这件事在计算图上成立。

## 代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | `residual_logits`（逐字迁移自分支）、`point_only_unpool`、`install(model, api, arm, ...)`。只依赖 torch |
| `configs/f2_10ep.json` | 10 轮、Batch 2、seed 20261101、mock 视角数 2（见下方限制） |
| `train.py` | 训练 + **梯度探针**（`fused_path_backbone_grad` / `visible_points`），回执里记录 |
| `evaluate.py` | 16 类指标 |

## 如何运行

```bash
# 本机链路验证（CPU、无数据）
for arm in autonomy_redesign_residual_joint autonomy_redesign_residual_isolated; do
  python experiments/residual_head_gradient_isolation/train.py \
    --config experiments/residual_head_gradient_isolation/configs/f2_10ep.json \
    --backend mock --steps 2 --arm $arm --out runs/_f2_$arm
done

# 服务器真实训练
python experiments/residual_head_gradient_isolation/train.py \
  --config experiments/residual_head_gradient_isolation/configs/f2_10ep.json \
  --paths configs/paths.local.json --backend upstream \
  --arm autonomy_redesign_residual_isolated --out runs/f2_iso
```

## 已有结果

**尚无真实训练结果。** 事实状态：

- 12 月 `research_redesign_202612.json` 定义了 `REDESIGN-F2-RESIDUAL`，但本仓库 `records/` 内
  **没有该 stage 的回执**，因此没有 mIoU 可报。
- 本机已精确验证机制：`joint` 融合路径几何梯度 35.89，`isolated` 为 **0**（见上表）。
- mock 的 mIoU 无意义（随机数据），不是科研结果。

## 限制

- mock 只用 **2 个视角**：否则"所有视角都无效"的点只占约 3%，可见点占 97%，
  两臂几乎无差别、判据失效。真实训练是 6 视角，比例由投影决定。
- 残差头对**全部点**都参与 CE（`logits` 其余部分保留点 logits），所以 isolated 臂的
  几何分支仍会从**不可见点**收到梯度；"零梯度"只针对融合路径。
- `head` 的隐藏宽度 64 是固定值，未做容量敏感性分析。
- 两臂共享同一份 `point_logits` 目标；若改成"可见点也参与点目标"就不再是这对对照。
- 本机没有 DITR 源码与 nuScenes 数据，`--backend upstream` 未验证。

## 迁移来源

`residual_logits` 逐字迁移自
`origin/codex/redesign-202612-implementation:pointcloud_lab/redesign.py`（2026-12-10）；
`point_only_unpool` 与 `install` 按本实验 `api` 契约重写。
