# B27 / B30 / B31 / B37 可见→盲区受控传播

## 为什么做

相机只看得到自车周围一小块区域，**大部分点云没有任何图像信息**。如果图像分支只服务
"看得见的点"，等于放弃了 70% 以上的场景。所以核心问题是：
**能否把可见区的语义可靠地传播到盲区，并且传播错了能被发现？**

## 研究问题与方法

| 组 | 方法（历史编号） | 实现 | 机制 |
|---|---|---|---|
| B27 区域传播 | `b27_grid_region` / `b27_cross_ptv3_dinov2` / `b27_cross_litept_dinov2` | `RegionPropagation` | 按空间格（`cell_size`）聚合可见点语义再广播，而不是逐点传播；降低逐点噪声 |
| B30 边界与 k 邻域 | `b30_geo_soft/hard`、`b30_sem_soft/hard`、`b30_k8_*`、`b30_knn1/4/8/16`、`b30_k8_radius`、`b30_uncertainty` | `BoundaryPropagation`、`BoundaryKPropagation` | 先用语义边界判定"不可靠点"，再用 kNN / 半径 / 语义相似度选邻居；`geo_*` 用几何、`sem_*` 用语义、`sem_aux_control` 是**等容量对照** |
| B31 原型传播 | `b31_online`、`b31_online_top3`、`b31_online_all`、`b31_online_super`、`b31_online_no_reject`、`b31_online_support1`、`b31_global`、`b31_global_online` | `PrototypePropagation` | 每类维护原型（cluster center），盲区点按最近原型赋语义；在线更新 / Top-3 / 支持度 / 超类约束 / 拒止各是一个变量 |
| B37 跨域 | `b37_negative` / `b37_distance` / `b37_region` / `b37_reliable_source` | `PrototypeCandidatePropagation` | 换原型来源考察跨域（SemanticSTF / SemanticKITTI）稳定性 |

## 骨架依赖（真实的科研关系，不是重复代码）

`BoundaryPropagation` / `BoundaryKPropagation` 都是 **B6 `BlindZonePropagator` 的子类**，
`PrototypeCandidatePropagation` 是 `PrototypePropagation` 的子类。
即"边界传播"和"原型传播"都是在"盲区传播"骨架上加判据 —— 这个继承关系本身就是要研究的内容。
本目录因此依赖已迁移的 B6 实验实现（`experiments/point/geometry_and_propagation/branch.py`）。

## 关键常量

- `NUSCENES_SUPERCLASSES`：16 类 → 6 个超类（超类约束传播用）
- `PROTOTYPE_SOURCE_RULES`：`b37_*` 各自的原型来源（negative / distance / region / reliable_source）
- `PROTOTYPE_CANDIDATES`：候选原型筛选策略

## 代码分工

| 文件 | 职责 |
|---|---|
| `propagation.py` | 5 个传播模块 + `propagate_frames`（按扫描 offset 分帧，**绝不跨扫描混点**）+ `install_decoder_propagation`。约 430 行 |

## 如何运行

**本目录是独立实验**：机制在 `propagation.py`，接线在 `install.py`，原语副本在 `primitives.py`，
配置在 `configs/`，入口是本目录的 `train.py` / `evaluate.py`（经 `experiments/_runtime.py`，不 import `pointcloud_lab`）。

```bash
# 本机链路验证（CPU、无数据）：三个臂各 4 步
for arm in b27_grid_region b30_sem_soft b31_online; do
  python experiments/propagation/visible_to_blind/train.py     --config experiments/propagation/visible_to_blind/configs/b27_propagation_2ep.json     --backend mock --steps 4 --arm $arm --out runs/_vtb_$arm
done

# 服务器真实训练
python experiments/propagation/visible_to_blind/train.py   --config experiments/propagation/visible_to_blind/configs/b27_propagation_2ep.json   --paths configs/paths.local.json --backend upstream --arm b27_grid_region --out runs/vtb_region
```

本机实测（mock，4 步，机制参数）：`b27_grid_region` 2.818384（256）/ `b30_sem_soft` 2.817762（2034）/
`b31_online` 2.818508（256）—— 三种传播走不同计算路径。零初始化残差使**前两步三臂相同**，属设计。

## 已有结果


- 回执侧：`EXP-R02-HET-VISPROP`（异构视觉传播）12 个完成；`EXP-D4`（CPU 历史视锥覆盖统计）2 个完成。
- **本目录尚未从回执中提取逐方法 mIoU 回填**，不给结论数字。
- 历史结论：原型传播的收益对 `minimum`（最少可见支持）与拒止开关极其敏感，
  关掉拒止（`b31_online_no_reject`）在长尾类上掉点更多 —— 这是保留拒止机制的依据。

## 限制

- `propagate_frames` 按 `offsets` 分帧，**跨扫描绝不混点**；offsets 未覆盖全部点会直接报错。
- 传播依赖可见区的语义质量：可见区本身预测错，传播只会放大错误（误差传播未建模）。
- 超类约束会掩盖细类混淆（如 bus/truck 在超类里同类），**看总体 mIoU 会高估**。
- 跨域（B37）只在原型来源层面变化，未改动骨干/数据协议。

## 迁移说明

`propagation.py` 由 `pointcloud_lab/propagation.py` 逐字复制（2026-12-10，逻辑未改）。
迁移期由 `tests/test_propagation_consistency.py` 保证同口径；原模块仍被 `phase4_hooks` 等引用。
