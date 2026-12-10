# install_multimodal 拆分映射（阶段五依据）

> 2026-12-10 自动扫描 `pointcloud_lab/phase4_multimodal.py` 的 `install_multimodal`
> （第 192–631 行，共 440 行）生成。**这不是一个实验，是横跨 B9–B22 共 8 条研究线的调度器。**
> 阶段五要把每个分支迁到对应实验目录，本表给出「研究线 → 常量 → 分支行号 → 目标目录」。
> 注：B15–B18 的机制代码大多已存在于 `pointcloud_lab/quality_missing.py`（已整组迁入
> `experiments/robustness/quality_conflict_and_missing/mechanisms.py`），调度器里的这些分支主要是**接线**，拆分时优先复用已迁实现。

| 研究线 | 常量 | 方法数 | 分支行号 | 目标目录 |
|---|---|---:|---|---|
| B9 路径融合 | `PATH` | 6 | 215 | `experiments/fusion/structure_and_interaction` |
| B10 协同 | `SYNERGY` | 2 | 293, 295 | `experiments/fusion/structure_and_interaction` |
| B10 共享-私有 | `FACTORIZED` | 2 | 297, 562 | `experiments/fusion/structure_and_interaction` |
| B16 帕累托/SAM 配对 | `PARETO_PAIR` | 4 | 306, 414, 583 | `experiments/robustness/quality_conflict_and_missing` |
| B15 证据/质量 | `EVIDENCE` | 8 | 312, 480, 524 | `experiments/robustness/quality_conflict_and_missing` |
| B15 退化输入 | `DARKENED` | 4 | （未直接分支，随下游使用） | `experiments/robustness/quality_conflict_and_missing` |
| B15 点质量 | `POINT_QUALITY` | 2 | 314, 535 | `experiments/robustness/quality_conflict_and_missing` |
| B15 消融 | `DIRICHLET_ABLATIONS` | 2 | 530 | `experiments/robustness/quality_conflict_and_missing` |
| B17 双向冲突 | `BIDIRECTIONAL` | 5 | 320, 483 | `experiments/robustness/quality_conflict_and_missing` |
| B18 缺失模态 | `MISSING` | 22 | 274, 428 | `experiments/robustness/quality_conflict_and_missing` |
| B18 局部缺失 | `LOCAL_MISSING` | 3 | 444 | `experiments/robustness/quality_conflict_and_missing` |
| B19 教师蒸馏 | `TEACHERS` | 3 | 200, 459 | `experiments/training/unimodal_transfer_and_deployment` |
| B19 EMA 教师 | `EMA_TEACHERS` | 2 | 210 | `experiments/training/unimodal_transfer_and_deployment` |
| B19 独立解码器 | `INDEPENDENT_DECODERS` | 8 | 332 | `experiments/training/unimodal_transfer_and_deployment` |
| B22 历史图像 | `PAST_IMAGE_METHODS` | 3 | 328, 435 | `experiments/propagation/temporal_memory` |

`METHODS` 常量合计 **51** 个方法进入该调度器。

## 非实验职责（不迁入实验目录）

- `install_backbone_comparison`（第 631 行起）：属 **B8 架构/骨干对比** → `experiments/architecture/`。
- `model_result` / `masked_ce` / `preserve_rng` / `point_only_context` / `paired_decode` /
  `partial_camera_data` / `local_image_condition` / `point_quality_features` /
  `feature_gap_loss` / `update_teacher`：**通用运行时辅助**，留共享底盘或原语层。
