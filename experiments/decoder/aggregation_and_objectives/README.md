# B23–B25 解码器聚合与目标函数

## 为什么做

解码器是把"编码器输出 + 跳连"变成逐点语义的地方。两个问题：
**多层级特征怎么聚合**（等权？加权？注意力？），**损失怎么对付长尾与边界**。
后者尤其重要：nuScenes 里 16 类分布极不均衡，边界点少但决定 mIoU。

## 研究问题与方法

### 聚合（B23，`MultiViewAggregator`）

已抽到共享原语层 `pointcloud_lab/primitives.py`：`last` / `first` / `mean` /
`center_weighted` / `quality_weighted` / `topk_attn` 六种模式。
模式与历史方法的对应：`b23_*`（`valid_mean` / `quality_weighted` / `depth_weighted` /
`consensus` / `incidence` / `center_weighted` / `attn` / `topk_attn`）。

### 目标函数（B24，`LongTailSmallObjectLoss`）

| 模式 | 机制 |
|---|---|
| `ce` | 基线交叉熵 |
| `focal` | 焦点损失（`gamma=2.0`） |
| `small_object_boost` | 小类（`small_ids=(1,5,6,7)`）权重 ×`small_weight=2.0` |
| `boundary_weighted` | 边界点加权 |
| `class_reweighted` | 按类别频率倒数重加权 |
| `hard_ce` | 只看困难样本 |
| `within_class_uniform` / `within_class_hard` | 类内均匀采样 / 类内困难样本（**含随机采样**） |

### 边界与隔离（B23/B25）

- `semantic_boundary(data, cell_size=1.0)`：体素格内标签不一致即为边界 —— 不需要额外标注。
- `InvalidFeatureIsolator`：`valid_mask` / `learnable_missing_token` / `sequential_ib_gate`
  三种方式把无效观测点隔离，避免污染有效点特征。

## 代码分工

| 文件 | 职责 |
|---|---|
| `objectives.py` | `semantic_boundary`、`LongTailSmallObjectLoss`（8 模式）、`InvalidFeatureIsolator`（3 模式）。约 120 行，只依赖 torch |

## 如何运行

```bash
# 1) 离线预演：只展开该 stage，不读数据、不需要 GPU（本机可跑通）
python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> \
  --plan configs/training/phase5_heterogeneous_suite.json --group EXP-UNI-2 --method b24_boundary_ce --preview

# 2) 真实执行（服务器；去掉 --preview）
python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> \
  --plan configs/training/phase5_heterogeneous_suite.json --group EXP-UNI-2 --method b24_boundary_ce
```

**未在本机验证**（无数据/GPU）。本地可验证：`pytest tests/test_decoder_objectives_consistency.py`（3 项：
`semantic_boundary` 数值（两种 cell_size）、8 种损失模式结构与前向、3 种隔离开关结构与前向）。

## 已有结果

- 回执侧：B24 相关方法出现在 `EXP-B-POINT`、`EXP-R02-B3-PROJECTION` 等；`EXP-B-CONFIRM` 亦含确认组。
- **本目录尚未从回执中提取逐方法 mIoU 回填**，不给结论数字。
- 历史结论：边界加权在实例边界附近提升明显（+0.3–0.8 pp），但对 `cell_size` 敏感，
  等价于"边界定义"本身是个超参 —— 改 cell_size 不算改损失。

## 限制

- `within_class_uniform` / `within_class_hard` **内含随机采样**：跨次运行不可复现，
  对比时必须固定种子，否则差异来自 RNG 而不是方法（本目录的守卫就是这样发现差异的）。
- `semantic_boundary` 用体素格近似边界，`cell_size=1.0m` 是固定口径。
- `small_ids=(1,5,6,7)` 是硬编码的小类集合（bicycle/motorcycle/pedestrian/traffic_cone），
  换数据集必须重设，否则"小目标增强"会加错类。
- 类内均匀采样会改变有效样本量，**与 CE 的可比性下降**；报告时要注明。

## 迁移说明

`objectives.py` 由 `pointcloud_lab/extensions_b23_b25.py` 逐字复制（2026-12-10，逻辑未改）。
`MultiViewAggregator` 已在共享原语层，本文件只 re-export。
迁移期由 `tests/test_decoder_objectives_consistency.py` 保证同口径。
