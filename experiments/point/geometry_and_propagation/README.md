# B6–B7 点云几何表达与邻域传播

## 为什么做

点云是本课题的主模态：即使图像不可用（遮挡、夜间、标定失效），点云分支也必须能独立工作。
这条研究线问两个问题：

1. **B6 邻域与传播**：点云算子取哪些邻居？可见区的特征能不能传播到相机看不到的盲区？
2. **B7 几何编码**：点云自身的几何量（局部起伏、法向、距离、朝向）怎么编码进特征？

内部协议：Batch 6、单种子 `20261101`、两轮初筛；与官方复现分账。

## 研究问题与方法

| 组 | 方法（历史编号） | 机制 |
|---|---|---|
| B6 邻域 | `b6_exact_knn` | 精确 kNN（`exact_neighbors`） |
| | `b6_knn_prop` / `b6_geom_prop` | kNN 传播 / 几何一致传播（`BlindZonePropagator`） |
| | `b6_lact_fast_weight` / `b6_multiscale_knn` | 快速权重 / 多尺度 kNN |
| | `b6_window_256` / `b6_window_512` | 窗口化邻域 |
| | `b6_hilbert_fixed` / `b6_morton_fixed` | 序列化顺序（Hilbert / Morton） |
| | `b6_ssm_*` | 状态空间替代注意力 |
| B7 几何 | `b7_local_geom` | 局部几何统计 |
| | `b7_normals_curvature` | 法向 / 曲率代理 |
| | `b7_fourier_xyz` | 坐标傅里叶编码 |
| | `b7_frnet_1x3_ring` | FRNet 1×3 水平环插值 |
| | `b7_point_voxel_range` | 点-体素-距离三路交互 |

## 代码分工

| 文件 | 职责 |
|---|---|
| `branch.py` | 全部实现：`POINT_BACKBONE_SPECS` 规格表、`exact_neighbors` / `chunked_nearest_neighbor` / `surface_descriptors` 辅助函数、`ExactGeometryPropagation` / `BlindZonePropagator` / `PointVoxelRangeInteraction` / `SparseGeometryEnhancer` / `PointROPE` / `LitePTBlock`。**只依赖 torch，不导入 `pointcloud_lab`** |

关键实现细节：

- `chunked_nearest_neighbor`：分块 `cdist` 避免 O(N×M) 显存爆；key 超过 8192 时按步长降采样并映射回原索引。
- `BlindZonePropagator`：只从**可见点**取上下文，向盲区传播；`visible_mask` 之外的更新被限制为几何一致的方向。
- `PointROPE`：三维位置编码，LitePT 用它替代 xCPE（见 `POINT_BACKBONE_SPECS` 的 `pe` 字段）。

## 如何运行

**本目录是独立实验**：机制在 `branch.py`，接线在 `install.py`，配置在 `configs/`，入口是本目录的 `train.py` / `evaluate.py`（用 `experiments/_runtime.py` 的循环，不经过 pointcloud_lab）。

```bash
# 本机链路验证（CPU、无数据、无图像特征）：三个臂各 3 步
for arm in none local_knn_prop geom_consistent_prop; do
  python experiments/point/geometry_and_propagation/train.py     --config experiments/point/geometry_and_propagation/configs/b6_propagation_2ep.json     --backend mock --steps 3 --arm $arm --out runs/_b6_$arm
done

# 服务器真实训练
python experiments/point/geometry_and_propagation/train.py   --config experiments/point/geometry_and_propagation/configs/b6_propagation_2ep.json   --paths configs/paths.local.json --backend upstream --arm geom_consistent_prop --out runs/b6_geom
```

本机实测（mock，3 步，传播模块 2513 参数、对照 0 参数）：
`none` 3.089523 / `local_knn_prop` 3.089140 / `geom_consistent_prop` 3.089369 —— 传播真的改变了计算。
零初始化残差使**首步 loss 三臂相同**，这是设计（与 P1 同理），不能当作机制没生效。

## 已有结果


- 回执侧：`EXP-B-POINT` 有 26 个 job 完成、**64 个阻塞**（见 `records/server_uploads/`）；
  另有 `STAGE2-PT-01`（点云骨干对比）12 个完成。
- **本目录尚未从回执中提取逐方法 mIoU 回填**，不给结论数字。
- 已知瓶颈：64 个阻塞集中在需要额外权重的骨干替换（`b8_*` 系列），属资源阻塞而非算法失败。

## 限制

- `chunked_nearest_neighbor` 的 8192 降采样是**近似**：超大规模点云上邻居不是精确最近邻，做精度归因时要注意。
- `PointROPE` 与 `LitePTBlock` 绑定 LitePT_S 规格（12.7M 参数、LN、PointROPE）；换骨干需重新对齐。
- 盲区传播只在**单帧内**传播，不跨帧；跨帧时序属另一条研究线（B21–B22）。

## 迁移说明

`branch.py` 由 `pointcloud_lab/point_branch.py` 逐字复制（2026-12-10，逻辑未改）；
迁移期由 `tests/test_point_branch_consistency.py` 与旧实现逐项比对。

**借道项**：`POINT_BACKBONE_SPECS` 与 `LitePTBlock` 实际属**架构/骨干对比组**（B8），
暂放本目录，待架构组建立后迁走（迁移债 D7）。
