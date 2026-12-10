# 点云局部几何编码（local geometry encoding）

## 状态：**机制已实现，尚未接线到训练入口**

从 `point/geometry_and_propagation/branch.py` 拆出（2026-12-10）。本目录只保留
"点云自身几何信息怎么进入特征"这一问（B7），**没有配置与训练/评测入口**，
因此不构成已验证结论。

## 包含的机制（`geometry_encoding.py`）

| 模块 | 做什么 | 依赖 |
|---|---|---|
| `surface_descriptors` | k 邻域表面描述子（法向/曲率类统计） | `exact_neighbors`（从 `../blind_zone_propagation/propagation.py` 复用） |
| `SparseGeometryEnhancer` | 稀疏几何增强：局部几何统计 / 法向曲率 / 傅里叶三种模式 | 同上 |
| `PointROPE` | 三维旋转位置编码（LitePT 使用） | 无 |
| `LitePTBlock` | 序列化局部注意力块（替代 O(N²) 全局注意力） | 无 |
| `POINT_BACKBONE_SPECS` | 各点云骨干的规格表（用于骨干对比） | 无 |
| `check_cross_backbone_pair` | 点/图骨干配对检查（权重不兼容红线） | 规格表 |

## 为什么没有接线

B6 传播实验（`../blind_zone_propagation/`）的变量是"**怎么把可见区特征传到盲区**"；
B7 的变量是"**点云局部的几何量本身是否可分**"。两者的直接对照、数据条件与评价方式都不同：
前者看盲区类别恢复，后者看几何描述子对类别/边界的可分性。合并进一个入口会让两个变量同时变化。

## 下一步

若要独立化 B7，建议的最小实验：`SparseGeometryEnhancer` 三模式（local_geom / normal_curvature / fourier）
对同一纯点骨干，唯一变量是几何增强方式；`POINT_BACKBONE_SPECS` 与 `check_cross_backbone_pair`
属于 B32 骨干对比线的辅助工具，应随 `architecture/backbone_comparison` 一起处理。
