# B32–B36 单模态迁移与部署

## 为什么做

论文主线是"图像辅助点云"，但真实部署里图像**可能完全没有**（隧道、雨雾、相机故障）。
如果所有改进都依赖图像，那系统在最需要它的时候恰好失效。
这条线问：**改进能不能落在点云侧或解码器侧，从而在纯点模式下依然有效？**

## 研究问题与方法

### B32 分层路由与分级分类头

| 方法（历史编号） | 机制 |
|---|---|
| `b32_visual_mid` | 只在中段解码层注入视觉残差 |
| `b32_visual_equal` | 各级等权注入（对照） |
| `b32_scale_layer` | 每级可学习尺度 |
| `b32_static_mix` | 静态混合权重 |
| `b32_cond_layer` | 条件层（按输入调节） |
| `b32_fdr` | 特征深度路由（Feature Depth Routing）：多层分类头结果按深度加权 |
| `b32_deep_ce` | 深层监督（多层级 CE） |
| `b32_self_kd` / `b32_selective_kd` | 用最终层当教师蒸馏中间层 / 只蒸馏选择性层 |

### B33 旁路细节

`b33_point_bypass` / `b33_subvoxel_bypass`：在解码器旁路引入**连续细节特征**
（`ContinuousDetail`），并加边界对比约束（`boundary_contrast`）。
注意与 `decoder/visual_pooling` 的 `b33_*` 区分：**同一 B 编号下是两类不同机制**
（那边是视觉池化的有效性，这边是点侧细节旁路）。

### B34–B36

| 编号 | 内容 | 状态 |
|---|---|---|
| B34 | 边界对比（`b34_boundary_contrast`）与解码器噪声（`b34_decoder_noise`） | 边界对比在本目录；噪声项在调度器内 |
| B35 | 图像修复（`b35_rgb_restore` / `b35_feature_restore` / `b35_depth_filter`） | **实现不在本目录**，在 `pointcloud_lab/visual_restoration.py`（待迁） |
| B36 | `causal_history` + `motion_reference` + `feature_cache` | **组合行，无独立实现**：分别对应 B21/B22/B28 已有机制的组合 |

## 代码分工

| 文件 | 职责 |
|---|---|
| `unimodal.py` | `decoder_stages`、`install_layers`、`layer_routed_unpool`、`StageClassifier`、`install_stage_heads`、`ContinuousDetail`、`boundary_contrast`、`install_point_detail`、`install_unimodal`。约 280 行 |

依赖：torch + 已迁移的图像实验（`frozen_layer_maps`）+ 共享原语层（`model_result`、`exact_neighbors`）。

## 如何运行

```bash
# 1) 离线预演：只展开该 stage，不读数据、不需要 GPU（本机可跑通）
python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> \
  --plan configs/training/phase5_heterogeneous_suite.json --group EXP-UNI-1 --method b32_visual_mid --preview

# 2) 真实执行（服务器；去掉 --preview）
python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> \
  --plan configs/training/phase5_heterogeneous_suite.json --group EXP-UNI-1 --method b32_visual_mid
```

**未在本机验证**（无数据/GPU）。本地可验证：`pytest tests/test_unimodal_consistency.py`（5 项：
三个模式常量表、4 种分级头参数结构、连续细节前向（相对/绝对两种）、边界对比数值、解码层级校验）。

## 已有结果

- 回执侧：`EXP-R02-B33-PTV3` 6 个完成、`EXP-R02-C33-ANCHORUP` 6 个完成、`EXP-B-BACKBONE` 等。
- **本目录尚未从回执中提取逐方法 mIoU 回填**，不给结论数字。
- 历史结论：`b32_visual_mid`（中段注入）优于各级等权，说明"不是越深/越多越好"；
  但该结论只在两轮协议下得到，未做 50 轮复核。

## 限制

- `ContinuousDetail` 要求输入是 **XYZ + strength 共 4 维**（DITR 原始布局）；喂 6 维会直接报错，
  这是刻意的（避免把别的布局误当原始输入）。
- 分级头的层宽 `widths` 必须与解码器实际层宽一致，写错不会报错而是静默降维。
- B33 在两条研究线里重名（视觉池化 / 点侧旁路），读结果时必须看 module 字段而不是 method 名。
- 无图模式（image 缺失）必须显式走部署开关，不能靠"传空图像" —— 那会命中无效投影掩码。

## 迁移说明

`unimodal.py` 由 `pointcloud_lab/unimodal.py` 逐字复制（2026-12-10，逻辑未改）。
迁移期由 `tests/test_unimodal_consistency.py` 保证同口径。
B35 的实现留待 `visual_restoration.py` 迁移时并入本目录或新建 `robustness/visual_restoration`。
