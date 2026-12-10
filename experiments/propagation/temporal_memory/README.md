# B21–B22 时序与空间记忆

## 为什么做

nuScenes 是连续扫描序列，但单帧模型每帧都从头算。人类看街景会"记得刚才那块墙"，
模型不会 —— 于是本帧未扫到的区域只能靠网络外推，容易糊。
这条线问：**能不能在不破坏因果性的前提下，把历史帧信息带进当前帧？**

## 研究问题

| 子问题 | 实现 | 机制 |
|---|---|---|
| 自车运动补偿 | `ego_motion_align` | 用 SE(3) 把上一帧点云刚体变换到当前帧；不做的话历史帧对不齐，记忆全是错的 |
| 历史特征怎么留（B21） | `CausalTemporalMemory` | 逐场景维护记忆状态；模式 `single_frame` / `ema_memory` / `temporal_attn` / `lact_4d_memory` |
| 写入要不要门控 | `write_quality` | 退化帧（雨雾、低照度）不写入记忆，避免污染后续所有帧 |
| 动的还是静的 | `is_dynamic` | 静止物可跨帧复用特征；动态物不能复用（位置已变） |
| 空间缓存（B21） | `CausalSpatialCache` | 体素格缓存（`cell_size=0.4m`、`max_age=1s`、`max_cells` 上限），让"上帧见过而这帧没扫到"的点仍有特征 |

**因果性硬约束**：只能使用 t−1 及更早的帧；缓存按 `max_age` 过期淘汰；
`lookup` 要求同一场景内时间戳**严格递增**，否则直接报错（不静默接受乱序）。

## 代码分工

| 文件 | 职责 |
|---|---|
| `memory.py` | `ego_motion_align`、`CausalTemporalMemory`（4 种模式）、`CausalSpatialCache`（`lookup` / `commit` / `discard`）。依赖 torch + 共享原语 `chunked_nearest_neighbor` |

## 如何运行

```bash
# 该机制只由 Phase 4/5 套件展开，没有独立训练协议文件。
# 不要用 train --protocol 传套件或计划文件（协议必须含 methods/epochs/batch_size/seed/max_lr）。
python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> \
  --plan configs/training/phase5_heterogeneous_suite.json --group <stage> --preview
```

**未在本机验证**（无数据/GPU）。本地可验证：`pytest tests/test_temporal_memory_consistency.py`（6 项：
SE(3) 变换、4 种模式参数结构、3 种模式两帧前向、空间缓存命中与取值、非递增时间戳报错）。

## 已有结果

- 回执侧：`EXP-B-TIME-ONLINE` 5 个完成；`EXP-R02-HET-VISPROP` 12 个完成（含视觉传播）。
- **本目录尚未从回执中提取逐方法 mIoU 回填**，不给结论数字。
- 历史结论：时序记忆的收益高度依赖写入门控；不门控时退化帧会拉低后续帧（负迁移），
  这与 `write_quality` 的设计动机一致。

## 限制

- 记忆是**逐场景**的，跨场景必须重置（`scene_token` 变化即清空）；用错会静默产生垃圾记忆。
- `CausalSpatialCache` 用体素格近似"同一位置"，`cell_size=0.4m` 是固定超参，改它等于改协议。
- `max_age=1s` 对应约 10 帧（10Hz），超过即过期；长时停车场景此设定不适用。
- 动态物用 `is_dynamic` 显式排除，**没有**做自动动静态判别 —— 自动判别属另一条线。
- `lookup`/`commit` 必须成对（提交上一帧后才能查下一帧），忘记 `commit` 会报错，这是刻意设计。

## 迁移说明

`memory.py` 由 `pointcloud_lab/temporal_memory.py` 逐字复制（2026-12-10，逻辑未改）。
迁移期由 `tests/test_temporal_memory_consistency.py` 保证同口径；
原模块仍被 `spatial_feature_eval.py` 与两组测试引用。
