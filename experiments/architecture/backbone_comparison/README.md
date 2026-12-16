# B8 架构与骨干对比

## 为什么做

前面每条研究线都在"改机制"，这一组改的是**底座**：点云骨干和图像骨干能不能自由组合？
组合之后是热插拔（可复用已有权重），还是必须完整重训？

这个问题直接决定后面所有实验的成本：如果能热插拔，一个新骨干只要跑评测；不能，就得重训 50 轮。

## 研究问题与方法

| 方法（历史编号） | 组合 |
|---|---|
| `b8_cross_ptv3_dinov2` / `b8_cross_ptv3_dinov3` | PTv3 × DINOv2 / DINOv3 |
| `b8_cross_litept_dinov2` / `b8_cross_litept_dinov3` | LitePT-S × DINOv2 / DINOv3 |
| `b8_sonata_small_pretrained` / `_random` | Sonata（预训练 / 随机初始化对照） |
| `b8_concerto_pretrained` / `_random` | Concerto（同上） |
| `b8_utonia_tiny_pretrained` / `_random` | U-Tonia（同上） |

**实现要点**（`install_backbone_comparison`）：

1. 四种交叉组合臂共用**同一个晚期共同头**：`point_projection` 与 `vision_projection` 各映到 128 维，
   再统一走 `seg_head`（`128 → 16`）。这样"点骨干差异"不会被分类头差异污染。
2. 四层解码器的 `proj_image_feat` 全部替换为恒等，`forward` 换成纯点 unpool —— 即**图像不参与解码**。
3. 方法名以 `b27_` 开头时额外挂 `RegionPropagation`（区域传播，B27 与本组交叉）。
4. `_litept_` 系列换用 LitePT-S 点骨干（`load_litept`），通道数 72。

**预训练 vs 随机**的配对是本组的核心对照：能区分"骨干更好"与"预训练权重更好"。

## 代码分工

| 文件 | 职责 |
|---|---|
| `comparison.py` | `install_backbone_comparison(model, api, method, resources)`，约 75 行 |

依赖：`validate_fusion_layers`（fusion 实验）、`point_only_unpool`（proposal_model）、
`load_litept`（point_backbones）、`RegionPropagation`/`propagate_frames`（propagation 实验）。

## 如何运行

```bash
# 该机制只由 Phase 4/5 套件展开，没有独立训练协议文件。
# 不要用 train --protocol 传套件或计划文件（协议必须含 methods/epochs/batch_size/seed/max_lr）。
python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> \
  --plan configs/training/phase5_heterogeneous_suite.json --group <stage> --preview
```

**未在本机验证**：本模块需要真实 DITR 骨干（`backbone.img_enc`、4 级解码器）与分配器 `api`，
本机既无数据也无上游权重；只能做签名级检查（`pytest tests/test_backbone_comparison_consistency.py`）。
**真实前向必须在服务器验证**。

## 已有结果

- 回执侧：`EXP-B-BACKBONE`、`EXP-B-POINT`（64 个阻塞大多在这一组，缺额外预训练权重）；
  `EXP-R02-C33-ANCHORUP` 6 个完成。
- **本目录尚未从回执中提取逐方法 mIoU 回填**，不给结论数字。
- 已知事实：`POINT_BACKBONE_SPECS` 里只有 `ptv3_m1_image` 标记 `compatible_with_ditr=True`，
  其余四个（LitePT-S / Sonata / Concerto / U-Tonia）都需要完整重训 —— 这就是 64 个阻塞的来源。

## 限制

- 交叉组合是否"热插拔"取决于**归一化层类型**（BN1d vs LN）与位置编码（xCPE vs PointROPE），
  只换骨干名不看这两项会得到误导性结论。
- 共同晚期头把两侧都压到 128 维，信息瓶颈可能掩盖骨干差异。
- 预训练/随机配对的随机种子必须一致，否则把初始化噪声当成骨干差异。
- 该组依赖大量外部权重（HF 下载），**缺资源时的正确行为是显式失败**，不是静默降级。

## 迁移说明

`comparison.py` 由 `pointcloud_lab/phase4_multimodal.py` 的 `install_backbone_comparison`
逐字复制（2026-12-10，逻辑未改）；两处函数内相对导入已改为显式绝对导入
（`from .point_backbones`、`from .propagation`，见迁移陷阱说明）。
随本目录建立，迁移债 **D7**（`POINT_BACKBONE_SPECS` + `LitePTBlock` 借道 point 组）具备解除条件。
