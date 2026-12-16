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

**本目录是独立实验**：机制在 `memory.py`，接线在 `install.py`，原语副本在 `primitives.py`，
配置在 `configs/`，入口是本目录的 `train.py` / `evaluate.py`。

```bash
# 本机链路验证（CPU、无数据）：四个臂各 4 步
for arm in single_frame ema_memory temporal_attn lact_4d_memory; do
  python experiments/propagation/temporal_memory/train.py     --config experiments/propagation/temporal_memory/configs/b21_memory_2ep.json     --backend mock --steps 4 --arm $arm --out runs/_mem_$arm
done

# 服务器真实训练
python experiments/propagation/temporal_memory/train.py   --config experiments/propagation/temporal_memory/configs/b21_memory_2ep.json   --paths configs/paths.local.json --backend upstream --arm ema_memory --out runs/mem_ema
```

本机实测（mock，4 步，记忆参数）：`single_frame` 2.818384（0）/ `ema_memory` 2.819387（0）/
`temporal_attn` 2.816603（1552）/ `lact_4d_memory` 2.818379（1793）—— 记忆读取真的影响计算。

**两个 mock 限制（README 已在上文说明）**：① mock 无真实帧间位姿，传入单位阵代表"两帧同坐标"，
只为验证读取链路；② `lact_4d_memory` 的快速权重 `fast_w` 跨步保留计算图，训练第二步会报
"backward through the graph a second time"，实验侧在每步结束后 `detach()` 兜底 —— **这是模块缺陷**，
真实训练同样会遇到，应在上游修复而不是长期靠实验侧兜底。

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
