# STATUS — 当前状态（2026-12-17 · `gemini` 分支 · Round 2 完成待确认与 Codex 独立审计）

> 基线：`main` / `baseline/post-cleanup-20261216`（`3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5`）。两轮清理审查与历史恢复见 [审计入口](audits/cleanup_20261216/README.md)。历史服务器数字非实时状态；本轮未访问服务器，未启动任何正式训练，未修改 `main` 或其他 AI 工作分支。

## 本轮已完成成果（Round 1 Batch 1–6 + Round 2 Batch 7–9，待用户确认与 Codex 独立复检）

### 第一阶段（Batch 7 `61ad4d3`）：上一轮 10 项方案逐项代码自检、28 项缺陷修复与真实底座回归

- **逐项自检报告**：[08_round1_code_self_audit.md](research/redesign_v2_20261217/08_round1_code_self_audit.md)（10 方案 × 10 维全查，登记用户指出 7 项 + 新捕获 21 项 = **28 项**确定性代码/契约/数值缺陷，含可变 `Point` 字典原地覆写 `BUG-FU-08`、ImageNet 归一化空间暗光误算 `BUG-FU-02`、8.85 GiB 多视角 OOM 风险 `BUG-AL-04`、`PointSequential` 切片崩溃 `BUG-AL-02`、`nn.Sequential` 误压 LR `BUG-PT-03`、验证期 ViT 构图泄漏 `BUG-IMG-03` 等）。
- **全部 4 个实验包真实底座接线完成**：修复全部 28 项不改变已确认科研设计的工程缺陷；补齐 `IMG-FREQ-02/03` 真实 `_ditr_base` 入口（`ditr_train.py` / `ditr_evaluate.py`）以及 `PT-GEOM` / `ALIGN-CORR` / `FUSE-SPATIAL` 完整真实 `train.py` 与 `evaluate.py`（消除非 dry-run 退出空壳）；全量接入机制诊断落盘与协议 JSON 校验。
- **双解释器本地回归验证全部通过**（[07_local_verification_report.md](research/redesign_v2_20261217/07_local_verification_report.md)）：新增真实底座契约回归测试 `tests/test_redesign_v2_interfaces.py`；Base Python `3.13.5` **12/12 OK**、文献库验证 **15/15 OK**、Conda `dl` Python `3.9.23` CUDA **9/9 OK**（**明确声明：本地契约通过 ≠ 服务器真实上游/数据/GPU 50 轮验证**）。

### 第二至第四阶段（Batch 8–9）：设计批判、覆盖矩阵与三层科研候选扩充

1. **已有 10 项方案深度科研批判与对照缺口**：[09_design_critique_and_control_gaps.md](research/redesign_v2_20261217/09_design_critique_and_control_gaps.md)（直面多变量混杂与物理盲区，登记 **10 项待用户确认的设计/对照修订 `REV-IMG-01..REV-FU-02`**，如无频率 1/4 高分 CNN 旁路对照、深度连续异类边界盲区、去模糊 5 臂拆因、`GeoLitePTNet` Z-order/Hilbert 升级、`CAM_BACK` 真实焦距与斜坡路面误判遮挡、`F-Spatial` 等参数逐点对照、`DS-QGate` 对称 JS 散度方向性盲区与 2×2 AMD 矩阵）。
2. **历史实验与文献成果统一覆盖矩阵**：[10_historical_and_literature_coverage_matrix.md](research/redesign_v2_20261217/10_historical_and_literature_coverage_matrix.md)（贯通 95 训、288 评、归档旧码、两轮审计、`full_training/` 24 包与 `docs/literature/` v2.2，按 8 列统一评估 **48 项**独立历史发现与前沿文献机制，识别 6 大科研空白）。
3. **三层扩充科研候选机制库与训练过程数据分析规范**：[11_expanded_research_candidate_library.md](research/redesign_v2_20261217/11_expanded_research_candidate_library.md)（严格区分 **Tier 1 22 项机制池 / Tier 2 8 项优先扩充完整 12 问方案 / Tier 3 本地契约可执行实验库**，并建立覆盖全部 18 项方案的轻量训练过程数据分析规范）。
4. **统一新旧方案-证据-代码总索引**：[06_experiment_and_code_index.md](research/redesign_v2_20261217/06_experiment_and_code_index.md)。

## 下一步与当前门禁边界

1. **Codex 独立科研审计（第一门禁，`AGENTS.md` §2.1）**：本轮执行者自检与修复不替代最终验收；推送完成后由 **Codex** 独立核查本分支代码修复、对照逻辑、三层定级与未验证边界。
2. **用户确认重大设计修订与新扩充方案（第二门禁）**：在用户确认拟采纳的 **`REV-*` 对照补臂** 与 **Tier 2 扩充方案（如独立轻量底座 `FUSE-ARCH-03`、稀疏点上采样 `IMG-UP-05`、训练期视觉赋能纯点 `PT-DISTILL-05`、非对称冲突消歧 `FUSE-CONFLICT-05` 等）** 之前，不擅自编码或更改已确认机制；并优先通过高校机构获取 `BK0017 PatchFusion` 与 `BK0018 IncomSeg` 正式 PDF 完成 L3 查重。
3. **服务器首次核验（待明确授权）**：经复检与用户批准后，先在 H100 用 `--probe-batch` 实核真实 `Pointcept`/`DITR`/`spconv`/离线 DINOv2-L 链路，再开展完整 50 轮训练。

## 固定资产与缺口入口

- [实验与 95 项训练追溯](EXPERIMENTS.md) · [论文复现](REPRODUCTION.md) · [历史待审方案](EXPERIMENT_PROPOSALS.md) · [证据缺口清单](audits/cleanup_20261216/EVIDENCE_GAPS.md) · [历史快照](archive/STATUS_before_integration_20261216.md)。
