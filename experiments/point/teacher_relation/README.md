# 训练期图像教师（T0–T3）的点对与关系损失

**研究问题**：同类的点几何未必相似、异类也可能相邻。图像特征给出的**局部相似关系**能否在类别标签之外改善纯点预测？部署时学生只读点云。

依据 [12-14 版实验设计](../../../docs/EXPERIMENT_PROPOSALS.md) §3（本分支的该文件是 12-11 版，以 `codex20261213@871b7fd` 为准）。

## 本目录已落地（本地可验证）

`pairs.py` 是 §3.2 五条规则唯一实现，纯 numpy/torch，不读图像、不建模型：

| 规则 | 函数 | 约束 |
|---|---|---|
| 原始投影 | `front_view_projection` | 未增强坐标 + 原标定；返回深度、像素、在图内 |
| 遮挡近似 | `depth_buffer` / `minimum_filter` / `supervised_mask` | 3×3 像素最小深度；超 `0.30 m + 0.01·z` 剔除 |
| 块与深度档 | `patch_ids` / `depth_bands` | 块 = 14 px 图像块；档宽 5 m |
| T2 块置换 | `block_permutation` | 每帧每档循环移位；**不得原地映射**；单块档不用 |
| 点对 | `build_pairs` | 同帧 2 m 内、其他块、每块最近一点、≤8 块、平距按点号；<2 块不计 |
| 目标与损失 | `target_scores` / `relation_loss` | 温度 0.1、权重 0.1、q 不回传、同块取均值再按"帧、块"平均、空集取零 |

自检：

```bash
python experiments/point/teacher_relation/pairs.py          # 合成数据自检
python -m pytest -q tests/test_teacher_relation_pairs.py     # 4 项回归
```

## 未落地（写之前必须先定的两件事）

1. **N2 采样要带点号**：Pointcept 的 `GridSample` 只维护 `grid_coord/inverse/min_coord/displacement`，不透传自定义逐点字段。要满足 §3.2 第 1 条（"依原采样索引同步保留帧 ID 与点号"），必须在 `Pointcept_T` 里补一个自定义采样 transform，而不是在配置里加 `keys`。
2. **教师前向的数据路径**：训练时要读 `CAM_FRONT` 原图并跑冻结 DINOv2-L（或预先按帧算好块向量）。前者需要数据集侧新增图像+标定读取；后者需要一份按帧缓存（27×48×1024 fp16 ≈ 1.3 MB/帧）。两条路都要在服务器 checkout 上验证，本地无法证伪。

这两个缺口决定 `train.py` 怎么写，所以本目录暂不提供训练入口——写一个跑不起来的 50 轮循环比不写更贵。

## 训练口径（照抄，不得自改）

单卡全局批量 12、50 轮、seed `28024989`、AdamW(wd 0.005, lr 0.002 / block 0.0002)、
OneCycleLR(50 轮, `pct_start=0.04`, `div_factor=10`, `final_div_factor=100`)、Mix3D 0.8、AMP；
观察第 2/6/10/20/50 轮，按全场验证 mIoU 选 `model_best.pth`。T1/T2/T3 三组只差 `arm`。
