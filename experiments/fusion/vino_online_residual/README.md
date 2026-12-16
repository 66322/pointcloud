# VINO 在线视觉残差（online visual residual）

## 来源与状态

迁移自 `origin/codex/redesign-202612-implementation` 的 `pointcloud_lab/vino_fusion.py`
（提交 4a32aff「Enable matched project VINO fine-tuning with a Batch-6 gate」，2026-12-06）。
`OnlineVisualResidual` 的计算逻辑**逐字迁移**；改动只有两处，都是为了可测：

- 图像边长 `SIZE` 与视角数改为构造参数（默认 224 / 6，与原实现一致）
- 编码器由外部注入（原实现内部用 timm 加载 DINOv2 权重）

**权重加载不在本实验**：`load_visual_encoder` / `strict_author_backbone` 需要 timm 与真实
VINO/DINOv2 权重，属服务器侧。本实验只验证"残差通路真的接在计算图上、真的会更新"。

## 研究问题

native 点云模型（Volt/PTv3）训练好后，部署时想用**实时 RGB** 补细粒度信息。VINO 的做法：
冻结点云骨干与视觉编码器，只学一个**零初始化投影**，把"该点在各相机里采样到的视觉 token"
加到点特征上。零初始化保证起点与 native **完全等价**，因此可以安全地在线微调。

| 臂 | 内容 | 角色 |
|---|---|---|
| `native_only` | 只用 native 点特征，**不创建残差模块**（参数 0） | 对照 |
| `vino_online_residual` | 点特征 + 冻结编码器采样残差（零初始化投影，512 参数） | 候选 |

## 代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | `OnlineVisualResidual`（迁移主体）、`MockVisualEncoder`（mock 编码器）、`install` |
| `configs/vino_online_2ep.json` | 2 轮、Batch 2、seed 20261101、图像 224、视觉特征 32 |
| `train.py` / `evaluate.py` | 经 `experiments/_runtime.py` 的循环 |

## 如何运行

```bash
# 本机链路验证（CPU、无数据）：两臂各 3 步
for arm in native_only vino_online_residual; do
  python experiments/fusion/vino_online_residual/train.py \
    --config experiments/fusion/vino_online_residual/configs/vino_online_2ep.json \
    --backend mock --steps 3 --arm $arm --out runs/_vino_$arm
done
```

本机实测（mock，3 步）：两臂首步 loss **完全相同**（`2.746386`，零初始化投影的必然结果），
第 3 步分化（`native_only` 2.931057 / `vino_online_residual` 2.931165）；
对照臂投影参数 0，处理臂 512。测试把"首步相同、后续分化"固定成断言。

## 已有结果

**尚无真实训练结果**：本仓库 `records/` 内没有该实验的服务器回执；mock 数字只证明链路连通，
不是科研结果。

## 限制（重要）

- **mock 没有真实 RGB/uv/visible**：用随机 `uint8` 图像、由投影坐标缩放的 uv、以及 `image_mask`
  当可见性。因此 mock 上的视觉 token 没有任何语义，残差差异极小（1e-4 量级）属预期。
- **mock 编码器是小卷积**（`MockVisualEncoder`），不是 DINOv2；真实语义必须用服务器权重。
- 真实训练需要：VINO/Volt 作者权重（`strict_author_backbone`）、DINOv2 权重（`load_visual_encoder`）、
  6 相机数据。这些都不在本机，未验证。
- `grid_sample` 的 `padding_mode="border"` 与 align_corners 设置沿用上游实现；换采样器会改变边界行为。
- 本实验只覆盖"残差通路存在且可训练"这一层，不涉及 Batch-6 门控、在线微调步数、学习率等协议细节。
