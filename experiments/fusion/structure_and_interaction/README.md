# B9–B10 融合结构：路径一致性与 MSCR 协同

## 为什么做

图像特征注入点云网络时，三个问题互相纠缠：**在哪儿融**（编码器前 / 解码器后 / 哪一级跳连）、
**怎么融**（加残差 / 门控 / 位置匹配）、**融什么监督信号**（是否约束融合结果不能偏离纯点预测）。
本实验把这几件事拆成可对照的机制。

## 研究问题与方法

### B9 路径融合

| 方法（历史编号） | 机制 |
|---|---|
| `b9_path_consistency` | 同时走"纯点直接预测"与"2D 融合预测"，用 `PathConsistencyLoss`（温度缩放 KL）约束两条路一致 |
| `b9_lidar_only` / `b9_fresh_lidar` | 纯点对照（不注入图像） |
| 位置匹配融合 | `install_position_matched_fusion`：在**编码器前**或**解码器后**加同一个"可见点视觉残差"，用于对照注入位置（`encoder=True/False`） |

### B10 结构交互

| 方法 | 机制 |
|---|---|
| `b10_mscr_synergy` | `MSCRSynergyLoss`：融合结果应**优于单模态加性平均**（synergy），且不被单模态主导（dominance）；权重由"加性平均是否已够好"自适应 |
| `b10_shared_private` / `b10_factorized_control` | 共享-私有分解及**等容量对照**（实现仍在调度器内，见 D8） |

损失定义（`MSCRSynergyLoss`）：
```
ce_f = CE(融合), ce_l = CE(激光), ce_i = CE(图像)   # 后两者 detach
additive = CE((lidar+image)/2)
weight   = sigmoid(additive - 0.5)                  # 加性已够好时降权
synergy  = relu(ce_f - additive + 0.05)
dominance= relu(ce_f - min(ce_l, ce_i))
loss     = mean(weight * (synergy + 0.5 * dominance))
```

## ⚠️ 重要结构发现

B9–B19 的融合机制**没有独立模块**，而是混在一个 **440 行的 `install_multimodal` 调度器**里
（`pointcloud_lab/phase4_multimodal.py:192-631`，`METHODS` 合计 51 个方法）。
本目录只抽出**可分离**的部分；调度器的逐行拆分见 [`DISPATCHER_MAP.md`](DISPATCHER_MAP.md)：

| 研究线 | 方法数 | 应迁往 |
|---|---:|---|
| B9 路径 / B10 协同·共享私有 | 6 / 2·2 | **本目录** |
| B15 证据质量 / 退化输入 / 点质量 / 消融 | 8 / 4 / 2 / 2 | `robustness/quality_and_conflict` |
| B16 帕累托·SAM 配对 | 4 | 同上 |
| B17 双向冲突 | 5 | 同上 |
| B18 缺失模态 / 局部缺失 | 22 / 3 | `robustness/missing_modality` |
| B19 教师蒸馏 / EMA / 独立解码器 | 3 / 2 / 8 | `training/unimodal_transfer_and_deployment` |
| B22 历史图像 | 3 | `propagation/temporal_memory` |

## 代码分工

| 文件 | 职责 |
|---|---|
| `fusion.py` | `PathConsistencyLoss`、`MSCRSynergyLoss`、`model_result`、`masked_ce`、`validate_fusion_layers`、`install_position_matched_fusion`。依赖 torch + 共享原语 `point_validity`；上游 API 参数注入 |
| `DISPATCHER_MAP.md` | 调度器逐分支行号 → 研究线 → 目标目录（阶段五拆分依据） |

## 如何运行

```bash
# 1) 离线预演：只展开该 stage，不读数据、不需要 GPU（本机可跑通）
python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> \
  --plan configs/training/phase5_heterogeneous_suite.json --group EXP-HET-P1-B --method b9_path_consistency --preview

# 2) 真实执行（服务器；去掉 --preview）
python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> \
  --plan configs/training/phase5_heterogeneous_suite.json --group EXP-HET-P1-B --method b9_path_consistency
```

**未在本机验证**（无数据/GPU）。本地可验证：`pytest tests/test_fusion_consistency.py`（5 项：
两个损失数值、`validate_fusion_layers`、`model_result`/`masked_ce`、位置匹配融合安装结果）。

## 已有结果

- 回执侧：`EXP-B-FUSION-POS` 10 个完成；`EXP-L2`（14 模型混合协议筛查）102 个完成，含 `p_*` 融合对照。
- **本目录尚未从回执中提取逐方法 mIoU 回填**，不给结论数字。
- 历史分析（`records/analyses/phase4_l2_review_20261204.md`）：融合注入位置对结果影响大于融合方式本身，
  但该结论需在本实验协议下复核。

## 限制

- `PathConsistencyLoss` 的温度 `temp=2.0` 是固定超参，改动等于改协议。
- `MSCRSynergyLoss` 的 `+0.05` 与 `sigmoid(additive-0.5)` 阈值都是经验常数，未做敏感性分析。
- 位置匹配融合的投影宽度 `min(16, seg_head.in_features)`，极窄头会退化到 16 维以下。
- 融合收益与注入层级强耦合，单看"融合方式"对照会漏掉层级效应。

## 迁移说明

`fusion.py` 由 `pointcloud_lab/fusion_correspondence.py`（两个损失）与
`pointcloud_lab/phase4_multimodal.py`（辅助函数与位置匹配安装）**逐字复制**（2026-12-10）。
迁移期由 `tests/test_fusion_consistency.py` 守护。
**迁移债 D8**：`b10_*` 其余分支及其它 7 条研究线的实现仍在调度器里，按 `DISPATCHER_MAP.md` 逐步迁出。
