# B9 纯点部署路径（lidar-only deployment）

> **目录改名说明（2026-12-10）**：原名 `training/unimodal_transfer_and_deployment` 由三个词拼成，
> 但本目录真正接线的是**相机不可用时的纯点部署**（B9）。B32 层路由/阶段分类头/自蒸馏与 B34 边界对比
> 需要真实 ViT 分层特征或双分支梯度，mock 无法诚实构造，已在下方标注“未接线”。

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

**本目录是独立实验**（当前独立化的是 B9 纯点部署路径这一问）：机制在 `unimodal.py`，
接线在 `install.py`，原语副本在 `primitives.py`，配置在 `configs/`，入口是本目录的
`train.py` / `evaluate.py`。

```bash
# 本机链路验证（CPU、无数据）：四臂各 3 步
for arm in multimodal lidar_only lidar_only_point_bypass lidar_only_subvoxel_bypass; do
  python experiments/training/lidar_only_deployment/train.py     --config experiments/training/lidar_only_deployment/configs/b9_lidar_only_2ep.json     --backend mock --steps 3 --arm $arm --out runs/_b9_$arm
done

# 服务器真实训练
python experiments/training/lidar_only_deployment/train.py   --config experiments/training/lidar_only_deployment/configs/b9_lidar_only_2ep.json   --paths configs/paths.local.json --backend upstream --arm lidar_only_subvoxel_bypass --out runs/b9_sub
```

本机实测（mock，3 步 `loss_last` / 旁路参数）：`multimodal` 2.919231（0）/ `lidar_only` 3.089523（0）/
`lidar_only_point_bypass` 3.079227（688）/ `lidar_only_subvoxel_bypass` 3.079923（688）。

**三点必须知道**：
- `multimodal` 是**上界参照，不是同条件对照**；真正的对照是三个 `lidar_only` 臂（它们条件完全相同）。
- 两条旁路的参数量刻意相同（688），只换几何口径（绝对坐标 vs 相对半米格心）。
- mock 里 `data["feat"]` 是 16 维特征，而 `ContinuousDetail` 要求输入是真实 DITR 的
  `(XYZ, 强度)` 四维；实验用坐标 + 常数强度重建该口径。真实训练用原始点特征，无需重建。
- 本目录其它机制（B32 层路由/阶段分类头/自蒸馏、B34 边界对比）**尚未独立接线**，未在本实验运行。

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
