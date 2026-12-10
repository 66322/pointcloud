# F0 无效视觉特征隔离（invalid visual feature isolation）

## 为什么做

DITR 把六路相机的 DINOv2 特征按投影赋到点上，再在解码器跳连处注入。
但一个点在某相机里**不可见**（落在图像外、被遮挡、`image_mask` 为假）时，图像特征位是
占位值。直接注入等于把噪声灌进点特征 —— 而城市街景里这种点占相当比例。

## 研究问题

**把"只在有效观测点上注入"和"掩码池化 + 投影后掩码"做配对比较：**
无效点是否应该彻底不进入投影层？

| 处理 | 机制 | 角色 |
|---|---|---|
| `plain` | 朴素注入：不区分有效/无效点 | 基线 |
| `valid_both` | 掩码池化 + 投影后掩码（无效点仍过投影层，再被掩掉） | **直接对照**（12 月协议 `pairs={valid_isolated: valid_both}`） |
| `valid_isolated` | 隔离注入：无效点残差恒为 0，**完全不进入投影** | 候选 |
| `valid_isolated_gate` | 隔离注入 + 点-图门控（`lab_point_gate`） | 变体 |
| `valid_isolated_token` | 隔离注入 + 可学习 missing token | 变体 |

## 这是一个真正独立的实验

| 项 | 位置 |
|---|---|
| 模型代码（F0 机制） | `model.py`（`install()` + 两个 forward），**不导入 `pointcloud_lab`** |
| 对照组 | `control.py`（`valid_both`） |
| 后端 | `backends.py`：`mock`（本机 CPU 可跑通）+ `upstream`（固定 DITR 源码，服务器） |
| 训练配置 | `configs/f0_6ep.json`：**6 轮 / Batch 6 / seed 20261101 / lr 0.002 都是本实验自己的**，不受全局两轮协议限制 |
| 训练入口 | `train.py`：读本目录配置 → 构建后端 → 装 F0 → 训练 → 存权重与回执 |
| 评测入口 | `evaluate.py`：本实验 checkpoint → 16 类混淆矩阵 → mIoU/mAcc/OA + 逐类 IoU |
| 一键脚本 | `run.sh` |

`pointcloud_lab` **不参与本实验**：不经过全局方法注册表、不经过套件展开、不需要 `--protocol` 训练协议。

## 如何运行

```bash
# 1) 本机链路验证（CPU、无数据、无 GPU）：训练 2 步 + 评测
python experiments/invalid_visual_feature_isolation/train.py \
  --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \
  --backend mock --steps 2 --out runs/_f0_smoke
python experiments/invalid_visual_feature_isolation/evaluate.py \
  --checkpoint runs/_f0_smoke/checkpoint.pth --backend mock --out runs/_f0_smoke/eval

# 2) 服务器真实训练（需要 paths.local.json 里的 ditr_root / data_root 与真实数据）
python experiments/invalid_visual_feature_isolation/train.py \
  --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \
  --paths configs/paths.local.json --backend upstream --gpu 0 --out runs/f0_$(date +%m%d)

# 3) 配对对照（同一权重、同一数据，只换处理）
python experiments/invalid_visual_feature_isolation/train.py ... --treatment valid_both --out runs/f0_control_$(date +%m%d)
```

## 已有结果

**尚无真实训练结果。** 事实状态：

- 12 月 `research_redesign_202612.json` 里定义了 `REDESIGN-F0-ISOLATED`（6 轮、Batch 6、
  `pairs={valid_isolated: valid_both}`），但本仓库 `records/` 内**没有该 stage 的回执**
  （`grep REDESIGN-F0 records/` 无命中），因此不能给出任何 mIoU。
- 本机已验证的只是**链路连通**（mock 后端）：训练 2 步 loss 2.9916 → 2.9297、34 个参数更新、
  生成 `checkpoint.pth` 与 `receipt.json`；评测输出 mIoU/mAcc/OA 与逐类 IoU。
  mock 的数字**不是科研结果**。

## 已知性质（避免误读）

- `valid_both` 与 `valid_isolated` 在**推理模式**下数值等价：掩码池化把无效簇的图像特征置零，
  投影 `proj(0)=bias`，再被掩掉，与"残差恒 0"结果相同。两者的差别只能出现在**训练动力学**：
  无效点是否参与投影层的 BatchNorm 统计与梯度。这正是保留这对直接对照的原因，也是必须
  跑真实训练才能回答的原因。
- `plain` 与两者不同（本机实测：`plain` 2.991595 vs 隔离 2.956359，固定种子只换处理）。

## 限制

- mock 后端只用于链路验证，不含真实场景、真实 DINOv2、真实 spconv 算子。
- 上游 DITR 的 `SerializedPooling/Unpooling` 必须正好 4+4 级；换骨干要改 `install()`，
  这是刻意保留的硬约束（不静默降级）。
- 单行 BatchNorm 的训练态无法估方差，代码用 running stats 且不更新；该分支只在极稀疏帧触发。
- 真实训练需要 `paths.local.json` 与 nuScenes-lidarseg 数据；本机没有，未验证。
