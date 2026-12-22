# STATUS — 当前状态（2026-12-23 · `gemini` 分支 · 双 H100 单卡满 Batch 50 轮总规划已交付，待独立复检）

> 基线：`main` / `baseline/post-cleanup-20261216`（`3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5`），已只读拉通核查远端 `origin/main@84390cb6ac9500e3cc4e03c7f56032135e3152bf`（V3 遥测与断点框架）、`origin/exp-december-full-observation-20261218@8708038c44df25fec3a41cee26f3166089ae1d53`（12 月 17–21 日 50 轮 `D0/F0/P0′/RGB` 实测回执）与 `origin/codex@10a9c2b71ebde3c48f1caee93ec7e31b000a20c2`。本轮未访问服务器、未启动任何训练、未修改 `main` 或其他 AI 工作分支。

## 2026-12-23 用户最新明确决定

1. **初步实验 100% 聚焦单一 `nuScenes` 数据集，确证有效后再扩展其他数据集**：第一阶段全部探索、对照、少样本（`1%/10%`）、永久单前视（`88.8%` 盲区）、原生夜雨/退化/偏航与 `10-Sweep` 时空异步实验均只在 `nuScenes-lidarseg` 上完成；跨数据集（`SemanticKITTI`、`SemanticSTF`、`nuScenes-C`、`Cityscapes`、`Waymo`）列为满足定量门槛后才按需下载触发的第二阶段。
2. **不限制实验方案数量，全部直接跑满 50 轮**：取消 2/6/10 轮短训筛选；所有竞争方案与主线模块均可并行推进并跑满 50 Epochs（`1%/10%` 极少标注统一锁定最小有效更新步数）。
3. **双 H100（2×80GB）单卡直接使用原论文总 `Global Batch Size`**：不再因旧论文 24GB 显卡限制拆多卡 DDP；常规 `Global BS = 12` 任务全部由单张 H100 独占直跑（`GPU 0` 与 `GPU 1` 作为两条独立流水线同时并行跑 2 个独立实验）。
4. **强制记录 50 轮全过程诊断数据**：每个实验落盘标准化轻量过程遥测（`<10 MB/run`），确保不涨点或掉点时可直接定量归因。

## 本轮已交付成果

### 1. 双 H100 单卡满 Batch 全量 50 轮实验总规划（[docs/research/h100_50ep_master_plan_20261223/](research/h100_50ep_master_plan_20261223/README.md)）

- **总纲、跨分支 50 轮实测纠偏与单卡满 Batch 硬件规划**：[README.md](research/h100_50ep_master_plan_20261223/README.md)（复用已完成 `P0/P0′/D0/RGB` 50 轮资产；吸取 `F0` 第 6 轮 `+1.53 pp` 到第 50 轮 `-0.50 / -6.30 pp` 模态成瘾教训；纠偏 `nuscenes.py` 单关键帧 `ring_index` 读取、对称余弦/JS 门控方向性盲区及双卡 `<50%` 均功耗停机隐患）。
- **50 轮过程数据采集与无效实验归因规范**：[01_PROCESS_TELEMETRY_AND_DIAGNOSIS_SPEC.md](research/h100_50ep_master_plan_20261223/01_PROCESS_TELEMETRY_AND_DIAGNOSIS_SPEC.md)（规定 `<2.5 min/轮` GPU `bincount` 极速验证器、`first_updates.jsonl`、`epochs.csv`、`val_slices_epochs.csv` 五维正交切片、`mechanism_probes.jsonl` 四象限门控与双头梯度余弦探针，以及 6 步失败排查矩阵）。
- **第一阶段 `nuScenes` 全量具体实验详表（`G00`–`G10`，53 训 + 5 诊断/压测包）**：[02_NUSCENES_PRIMARY_50EP_EXPERIMENTS.md](research/h100_50ep_master_plan_20261223/02_NUSCENES_PRIMARY_50EP_EXPERIMENTS.md)（涵盖 `G00` 零训练探针、`G01` 2026 标尺复现 `LitePT/Utonia/Sonata/PointCNN++/D0-DINOv3`、`G02` 纯点几何内化与 `LitePT` 盲区传播悖论 `Asym-D3-LiteFuse`、`G03` `504×896` 点驱动稀疏上采样与 `enc[2]` 可变形软对齐、`G04` 真 `10-Sweep` 时空异步解耦融合、`G05` 非对称冲突门控 + EMA 在线自蒸馏 + 闭门 vs 幻觉双臂决胜、`G06` 编码中期注入与 Top-20% 熵引导精修、`G07` DINOv3 噪声 SVD 去偏 + 末 4 层 LoRA + Z-buffer 2D 辅损 + 解耦原型对比、`G08` 激光深度锚定 `256×256` BEV 全局桥接、`G09` `Feat-PieAug` 与两阶段抗惰性课程、`G10` `Window-RKD/Lite-IPFP` 纯点部署 + 永久单前视 + `1%/10%` 少样本 + `A1~A4` 反向大消融与五大主图压测）。
- **第二阶段条件触发跨数据集验证方案（`G11`）**：[03_CONDITIONAL_CROSS_DATASET_STAGE.md](research/h100_50ep_master_plan_20261223/03_CONDITIONAL_CROSS_DATASET_STAGE.md)（定义 `nuScenes` 晋级定量门槛与触发后 `SemanticKITTI / SemanticSTF / nuScenes-C / Cityscapes / Waymo` 按需实验规格）。
- **图像缺失零退化专项方案（`MM-01`–`MM-06`，“有图显著更强、无图追平/反超纯点云”）**：[04_MISSING_MODALITY_ZERO_DEGRADATION_PLAN.md](research/h100_50ep_master_plan_20261223/04_MISSING_MODALITY_ZERO_DEGRADATION_PLAN.md)（针对硬断线 `6→0 Cam` 与黑屏/过曝/死机卡帧软失效，设计冻结纯点多尺度空间残差、单阶段单向梯度阻断阀、深层逐点 `Dual-Mode Norm` + 可开关模态 LoRA、满→缺视角在线 EMA 自蒸馏、3D 确定度调制类别原型凸包补全及软硬故障统一自回退 6 套可并行单卡 H100 `BS=12` 50 轮方案及 5 项缺图专属过程监控曲线）。

### 2. 本分支既有代码与三层机制资产（保留有效）

- Round 1–2 四方向 10 项真实底座接线代码、28 项契约修复与三层候选库详见 [06_experiment_and_code_index.md](research/redesign_v2_20261217/06_experiment_and_code_index.md) 与 [07_local_verification_report.md](research/redesign_v2_20261217/07_local_verification_report.md)。

## 当前门禁、阻塞与下一步具体动作

1. **多 AI 独立复检（`AGENTS.md` §2.1）**：本版 `h100_50ep_master_plan_20261223` 实验规划已推送 `gemini` 分支，处于“候选科研规划 / 待另一 AI 独立复检”状态；未经独立复检与用户明确同意不合入 `main`。
2. **上机前统一工程底座接线（待用户确认启动代码准备后执行）**：
   - 基于 `origin/main@84390cb` V3 检查点与遥测框架，接入 `01` 规范要求的 **多进程预取 + GPU `bincount` `<2.5 min/轮` 验证器** 与 **四类过程遥测落盘钩子**，修复 12-20 暴露的 OneCycle `div_factor` 预检误报与 `matching-local` 离线 `HF_HUB_CACHE` 绑定；
   - 按 `Wave 1`（`G00` 零训补评探针 + `G01 LitePT-S/S*/D0-DINOv3` + `G03` 高速 2D 对照 + `G02 Asym-D3-LiteFuse`）生成单卡满 `BS=12` 启动配置与服务器只读预检脚本（核查 `nuScenes` `raw/sweeps/LIDAR_TOP` 与离线 `LitePT/DINOv3` 权重）。

## 固定资产与追溯入口

- [实验总表](EXPERIMENTS.md) · [论文复现](REPRODUCTION.md) · [方案入口](EXPERIMENT_PROPOSALS.md) · [深度与过程标准](DEPTH_STANDARD.md) · [清理审计与缺证入口](audits/cleanup_20261216/README.md)。
