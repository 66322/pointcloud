# SPCD 子块解码（subpatch decoding）

## 来源与状态

迁移自 `origin/codex/redesign-202612-mechanisms` 分支的 `pointcloud_lab/subpatch.py`
（提交 269f855，与语义槽同一提交），逐字迁移 `patch_geometry` 与 `SubpatchResidual`，
`install` 改为本实验的 `api` 契约。

本仓库 `records/` 内**没有该实验的服务器回执**，因此没有任何 mIoU 可报。

## 研究问题

DITR 在解码器最细一级注入图像特征，但一个点落到哪个 patch 是**硬取整**的：patch 内部的
小数坐标、以及该 patch 的**投影深度结构**（深度矩、拟合平面斜率）都被丢掉。SPCD 用低秩残差
把这些信息补回特征：

```
系数 = MLP([patch 内容特征, 小数坐标, 投影深度几何])     # 16 + 2 + 6 -> 64 -> rank=32
残差 = basis(系数)                                        # 32 -> 通道数
```

`patch_geometry` 对每个相机 patch 拟合 `z = a·x + b·y`（带 1e-3 正则的最小二乘），并给出
深度均值/离散度/覆盖率/极差 —— 全部来自点云自身几何，不需要语义标签。

## 三臂（唯一变量是"补什么"，参数量完全相同）

| 臂 | patch 内容 | 小数坐标 | 投影深度几何 |
|---|---|---|---|
| `i1_spcd_patch`（对照） | ✅ | ❌ | ❌ |
| `i1_spcd_geom` | ✅ | ❌ | ✅ |
| `i1_spcd_subpatch`（完整） | ✅ | ✅ | ✅ |

## 代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | `patch_geometry`、`SubpatchResidual`（逐字迁移）、`install(model, api, arm, ...)` |
| `configs/spcd_subpatch_2ep.json` | 2 轮、Batch 2、seed 20261101、rank 32 |
| `train.py` / `evaluate.py` | 经 `experiments/_runtime.py` 的循环 |

## 如何运行

```bash
# 本机链路验证（CPU、无数据）：三臂各 2–6 步
for arm in i1_spcd_patch i1_spcd_geom i1_spcd_subpatch; do
  python experiments/decoder/subpatch_decoding/train.py \
    --config experiments/decoder/subpatch_decoding/configs/spcd_subpatch_2ep.json \
    --backend mock --steps 6 --arm $arm --out runs/_spcd_$arm
done
```

本机实测（mock，6 步 `loss_last`，残差参数均 4464）：
`i1_spcd_patch` 2.79713869 / `i1_spcd_geom` 2.79704285 / `i1_spcd_subpatch` 2.79706836。

**为什么必须跑 6 步**：残差系数末层零初始化，**首步三臂输出完全相同**是设计。
测试里用 forward hook 直接检查"喂进系数 MLP 的信息"不同（小数坐标、几何分量都非零），
而不是只看 loss —— 否则会把"首步相同"误判成机制没生效。

## 已有结果

**尚无真实训练结果**：mock 数字只证明链路连通与三臂计算不同，不是科研结果。

## 限制

- **mock 没有真实相机系深度**：用坐标范数当 stand-in（`lab_depth`），这与真实投影深度的分布不同，
  几何分量（拟合平面斜率）在 mock 上没有物理意义。真实训练必须用数据管道提供的逐点深度。
- 残留差异很小（1e-4 量级）：随机数据上没有可学的深度结构，这符合预期，不能据此判断方法优劣。
- 原分支把残差注入 `proj_image_feat` 的输出；本实验注入到解码后特征的对应行（`index_add`），
  语义相近但不是同一位置。严格复现需要真实上游的注入钩子。
- 只处理"最后一个有效相机"的投影，不做多视角融合（与原实现一致）。
