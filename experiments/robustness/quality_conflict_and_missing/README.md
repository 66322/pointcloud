# B15–B20 鲁棒性：质量漂移、证据融合、冲突交互、缺失与校准

## 为什么做

课题设定"图像为辅、可缺失、可退化"。所以真正的问题不是"融合得更好"，
而是**模态不可靠时系统怎么不崩、怎么知道自己不可靠**。这条线有六个子问题，共用一个机制模块。

## 研究问题与方法

| 组 | 方法（历史编号） | 代码 | 机制 |
|---|---|---|---|
| B15 漂移 | `b15_upfuse_drift` / `b15_corrupt_control` | `UPFuseDriftHead` | 2D 漂移预测 U(u,v)，用合成特征漂移 `‖F_clean−F_corrupt‖` 做 MSE 监督；对照是同样的退化但不做补偿 |
| B15 证据 | `b15_static_evidential` / `b15_dynamic_evidential` / `b15_static_evidential_dark` | `DynamicEvidentialFusion` | Dirichlet 证据融合：图像证据按 `β(x)` 折扣后与激光做 Dempster 组合；静态 β vs 动态 β 是核心对照 |
| B15 分解/消融 | `b15_aleatoric_discount` / `b15_epistemic_discount` | `dirichlet_uncertainty` | 用 aleatoric / epistemic 分别决定折扣强度（消融） |
| B15 点质量 | `b15_point_quality` / `b15_intensity_control` | — | 用点云自身强度/质量代理当可靠性（调度器接线） |
| B15 互补 | `b15_complement` | — | 证据互补式融合（调度器接线） |
| B16 优化平衡 | `b16_mmpareto` | `mmpareto_grad_balance` | 多模态帕累托梯度平衡，避免一个模态梯度压死另一个 |
| B17 冲突 | `b17_oneway_matched` / `b17_bidirectional` / `b17_conflict_suppress` / `b17_conflict_reconstruct` / `b17_conflict_reject` | `TrueBidirectionalInteraction` | 点→图、图→点双向交互；冲突时三档处理（抑制 / 重建 / 拒止） |
| B18 缺失 | `b18_mofe` / `b18_metabev_mofe` / `b18_switch_dropout` / `b18_isolated_control` … | `SimMLMMoFeLoss` | 训练期模拟模态缺失的混合专家损失；对照为等容量隔离控制 |
| B19 缺失解码 | `b19_unshared` / `b19_unshared_slkd` | `UnsharedMissingDecoder` | 缺失帧专用解码头 + MST-KDNet Z-score 标准化 SLKD |
| B20 校准 | `b20_mma_lts_calibration` | `MMALTSCalibrator` | 按相机难度与保留掩码做后验温度校准，`softplus(raw)+0.25` 保证**不改变 argmax** |

## 关键公式

```
Dirichlet 不确定性：
  α = e + 1,  p = α/Σα
  aleatoric  = ψ(Σα+1) − Σ p·ψ(α+1)
  epistemic  = (−Σ p·log p) − aleatoric
证据折扣（上下文折扣）：
  α_img' = 1 + β(x) · (α_img − 1),   β = sigmoid(MLP(1 − u))
SLKD（蒸馏，Z-score 标准化后再做温度 KL）：
  KL( log_softmax(z(student)/T) ‖ softmax(z(teacher).detach()/T) ) · T²
```

## 代码分工

| 文件 | 职责 |
|---|---|
| `mechanisms.py` | 全部实现（约 210 行）：6 个 `nn.Module` + 3 个函数。**只依赖 torch，零内部依赖** |
| `isolated_injection.py` | **B18 隔离注入**：`isolated_unpool_forward`（按有效掩码注入，无效点零残差）+ `install_isolated_injection`（可挂点-图门控 / 缺失 token）。复用 `decoder/visual_pooling` 的 `validity_pool_forward`（真实依赖） |
| `README.md` | 本文件：研究问题、方法表、公式、限制 |

B18 的两部分在不同文件：`mechanisms.py` 的 `SimMLMMoFeLoss`（损失）、`isolated_injection.py`（注入路径）。

`TrueBidirectionalInteraction` 的 `forward(point_feat, img_grid, pix_xy, valid_mask, bidirectional=True)`
需要真实投影网格，本机无数据，守卫只比对参数结构（已在 README 与测试注释中说明）。

## 如何运行

**本目录是独立实验**（当前独立化的是 B19 缺失模态解码这一问）：机制在 `mechanisms.py`，
接线在 `install.py`，配置在 `configs/`，入口是本目录的 `train.py` / `evaluate.py`。

```bash
# 本机链路验证（CPU、无数据）：三臂各 4 步（缺失批每 3 批一次，需 ≥4 步才能看到蒸馏生效）
for arm in shared unshared unshared_slkd; do
  python experiments/robustness/quality_conflict_and_missing/train.py     --config experiments/robustness/quality_conflict_and_missing/configs/b19_missing_decoder_2ep.json     --backend mock --steps 4 --arm $arm --out runs/_b19_$arm
done

# 服务器真实训练
python experiments/robustness/quality_conflict_and_missing/train.py   --config experiments/robustness/quality_conflict_and_missing/configs/b19_missing_decoder_2ep.json   --paths configs/paths.local.json --backend upstream --arm unshared --out runs/b19_unshared
```

本机实测（mock，4 步 `loss_last`）：`shared` 2.778149 / `unshared` 2.782696 / `unshared_slkd` 2.783115，
且只有 `unshared_slkd` 带 `lab_slkd_loss = 0.000419`。

**两个必须知道的前提**：
- 蒸馏在**首步恒为 0**：两个头都从同一个预训练头复制，教师=学生时 KL 恰为 0。必须跑到下一个缺失批
  （本配置是第 4 步）才能看到非零蒸馏项 —— 不能拿"首步没差别"当作蒸馏没生效。
- 本目录的**质量（B15 漂移头/证据融合）、冲突（B17 双向交互、B16 梯度平衡）、校准（B20 温度缩放）**
  模块尚未独立接线：它们的对照需要不同的数据条件（合成漂移、双分支梯度、后处理评测），
  与缺失模态这一问不是同一组直接对照。已实现但**未在本实验运行**，不能当作已验证。

## 已有结果


- 回执侧：`EXP-B-QUALITY` 4 个完成 / **10 个阻塞**；`EXP-D3`（TTA 温度校准）10 个完成；
  `EXP-B-CONFIRM`、`EXP-R02-HET-VISPROP` 等也在这条线上。
- **本目录尚未从回执中提取逐方法 mIoU 回填**，不给结论数字。
- 历史分析：`EXP-D3` 的校准收益在 0.1–0.2 pp 量级，且不改变 argmax —— 与 `MMALTSCalibrator` 的设计一致。

## 限制

- 漂移头的监督信号是**合成**特征漂移，真实退化（雨雾/夜间）下的映射关系未验证。
- Dirichlet 证据要求网络输出非负证据；换损失函数会破坏这个前提。
- `MMALTSCalibrator` 保证 argmax 不变，因此**只能改善概率质量，不能改预测**；用它提 mIoU 是错的期待。
- 缺失模拟（switch dropout / MoFe）是训练期行为，评测期缺失需显式传掩码，否则两边协议不一致。

## 迁移说明

`mechanisms.py` 由 `pointcloud_lab/quality_missing.py` 逐字复制（2026-12-10，逻辑未改）。
原模块被 `phase4_hooks`、`phase4_multimodal`、`calibration` 引用，迁移期两边并存；
由 `tests/test_quality_missing_consistency.py` 保证同口径。

调度器（`install_multimodal`）里 B15–B18 的分支主要是**接线**，拆分时优先复用本目录实现，
见 `fusion/structure_and_interaction/DISPATCHER_MAP.md`（债 D8）。
