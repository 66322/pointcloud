# 实例规模分层评测（instance size stratified evaluation）

## 为什么做

总体 mIoU 会把小目标和大地物混在一起平均：可行驶面、植被占点数极多，行人和锥桶很少。
改进若只在大面积类上有效，总体分数照样好看，但课题关心的"小目标/边界"没有变好。
本实验用 **nuScenes 真实三维标注框的体积**把点分成 4 档，分别计算语义指标，用来回答：
**某次改进是在小目标上真的有效，还是只在大面积类上摊平。**

## 研究问题与用法

- 问题：给定同一帧、同一预测，不同体积档的 mIoU / mAcc / OA 差多少？
- 用法：作为**评测分层工具**服务其它实验的结论归因（不需要训练）。
- 对照：同一预测在不同体积档之间比较；或两个实验的同一档比较（协议必须一致）。

## 实现

1. 读 nuScenes 标注（`category.json` / `instance.json` / `sample_annotation.json`），
   按 lidarseg 标签映射把实例映射到 16 类 train ID，忽略类（-1）跳过。
2. 点云用 `ref_from_car @ car_from_global` 逆变换到世界系，与标注框同系。
3. 逐框把点分配给**标签兼容**且落在有向框内的点；重叠框按**体积更小者优先**
   （小目标被大地物包围时不被吞掉）。
4. 体积分档：`<1`、`1–4`、`4–12`、`≥12` m³（右闭）。
5. 每档累计混淆矩阵 → mIoU / mAcc / OA；同时给逐类×分档的框观测数、唯一实例数、体积中位数。

## 代码分工

| 文件 | 职责 |
|---|---|
| `audit.py` | 全部实现：标签映射、框分配、体积分档、分层指标。**只依赖 numpy + scipy，不导入 `pointcloud_lab`** |
| `smoke_test.py` | 合成数据冒烟：框内外、标签不兼容、体积边界、重叠优先级、混淆矩阵、标签映射口径 |

## 如何运行

```bash
# 1) 合成冒烟（无需数据、无需 GPU）
python experiments/analysis/instance_size/smoke_test.py
# 期望输出：OK: instance_size smoke passed (16 classes, 4 volume bins)

# 2) 真实数据：调用 audit(paths, tokens)
#    paths 需要：data_root / info / baseline_predictions，
#    可选：nuscenes_samples、nuscenes_annotation_root
```
`paths` 的键与 `configs/paths.server.example.json` 同名；**真实数据运行需在服务器或已部署数据的机器上验证**（本机无 nuScenes 数据），此处不给未核实的一行命令。

## 已有结果

- 回执侧登记：`EXP-B-INSTANCE-SIZE` 有 1 个 job 状态为 completed（见 `records/server_uploads/`）。
- **具体指标尚未从回执中提取回填**；本实验当前状态 = 工具可用 + 冒烟通过，**不等于**已产出科研结论。

## 限制

- 只统计落在**标签兼容框内**的点，框外点不参与分层；因此各档 `labelled_points` 之和小于全帧点数。
- 遮挡：只用几何框内判定，没有做可见性/遮挡推理；被遮挡但几何在框内的点仍算入。
- 分档阈值（1/4/12 m³）是课题设定的固定口径，改动阈值等于改变实验协议，需登记。

## 迁移说明

本目录由 `pointcloud_lab/instance_audit.py` 复制而来（2026-12-10，逻辑未改）。
迁移期由 `tests/test_instance_size_consistency.py` 守卫两处同口径；旧模块删除后该守卫一并移除。
