# STATUS — 当前状态（2026-12-17 · `gemini` 分支）

> 基线：`main` / `baseline/post-cleanup-20261216`（`3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5`）。两轮清理审查与历史恢复见 [审计入口](audits/cleanup_20261216/README.md)。历史服务器数字非实时状态；本轮未访问服务器，未启动任何正式训练，未修改 `main` 或其他 AI 工作分支。

## 本轮已完成成果（`gemini` 分支，待独立多 AI 复检）

已完成 **Batch 1–6** 历史实验深度复盘、四方向 10 项科研方案重构、真实 PyTorch 模型/配置/机制诊断实现与本地 CPU+CUDA 验证（**严禁将本地验证标记为真实 nuScenes 精度结论**）：

1. **历史实验深度复盘与问题清单**：[00_historical_experiments_deep_review.md](research/redesign_v2_20261217/00_historical_experiments_deep_review.md) · [01_research_problem_registry.md](research/redesign_v2_20261217/01_research_problem_registry.md)（结合 95 训、288 评、首步损失/显存/AMP 动力学与归档标签源码重判保留/修改/放弃/重构决策）。
2. **方向一（图像多位置频率引导 `IMG-FREQ-01/02/03`）**：[设计文档](research/redesign_v2_20261217/02_image_frequency_guidance_design.md) · 代码 `full_training/experiments/image/frequency_guidance_positions/`（核实 EVP/Park&Kim/HWD/ViT-Adapter/FDConv/FreqFusion 文献依据，实现位置 A/B/C/D/E + 对齐槽位无分频对照 + 纯 PyTorch 3D 深度阻断 ALPF/AHPF + 空间频域去模糊一致性）。
3. **方向二（点云局部几何与独立骨干 `PT-GEOM-01/02/03`）**：[设计文档](research/redesign_v2_20261217/03_point_local_geometry_and_backbone_design.md) · 代码 `full_training/experiments/point/geom_modulated_backbone/`（纯 GPU 3×3 协方差各向异性调制 SpConv、3D PointROPE 区域摘要、边界竞争父子反池化 + 纯 GPU 多尺度边界损失、9.24M/11.03M 独立紧凑纯点网络 `GeoLitePTNet`）。
4. **方向三（跨模态对应与多视角聚合 `ALIGN-CORR-01/02`）**：[设计文档](research/redesign_v2_20261217/04_cross_modal_correspondence_design.md) · 代码 `full_training/experiments/alignment/ditr_prefusion_correspondence/`（填补 §5.3 实现空白：5 cm 融合前纯点 Query、双源物理尺度 9 候选、3×3 深度缓冲遮挡竞争、显式 Null-Class 拒配与重叠区多视角软聚合，完整保留 DITR 4 级解码注入）。
5. **方向四（受保护 3D 空间融合与双侧质量鲁棒 `FUSE-SPATIAL-01` / `FUSE-QUAL-02`）**：[设计文档](research/redesign_v2_20261217/05_multimodal_fusion_and_robustness_design.md) · 代码 `full_training/experiments/fusion/protected_spatial_fusion/`（`F-Spatial` 40/5 cm 3D 空间残差融合、Mix3D 原帧隔离、0-cam 零视觉快通与锥外严格不变、受控盲区传播对照、9 维无泄漏双侧质量门控 `DS-QGate` + AMD）。
6. **总映射索引与本地验证**：[方案-代码总索引](research/redesign_v2_20261217/06_experiment_and_code_index.md) · [本地验证报告](research/redesign_v2_20261217/07_local_verification_report.md) · 统一测试 `tests/test_redesign_v2_suite.py`。

## 下一步与当前阻塞边界

- **第一步（独立复检）**：依据 `AGENTS.md` §2.1，将 `gemini` 分支本轮全部设计、源码、配置与可复现验证命令提交独立 AI 复检。
- **第二步（用户审核与服务器授权）**：复检并经用户确认拟优先启动的方案组与卡数布局后，再在 H100 服务器上验证真实 nuScenes / 离线 DINOv2-L / `spconv` 吞吐并开展完整 50 轮训练（本轮未授权任何服务器操作或合入 `main`）。

## 固定资产与缺口入口

- [实验与 95 项训练追溯](EXPERIMENTS.md) · [论文复现](REPRODUCTION.md) · [历史待审方案](EXPERIMENT_PROPOSALS.md) · [证据缺口清单](audits/cleanup_20261216/EVIDENCE_GAPS.md) · [历史快照](archive/STATUS_before_integration_20261216.md)。
