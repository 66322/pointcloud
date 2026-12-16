# 2026-12 重设计专题：从 105 项实验的证据重审到 Plan D

> **编写日期**：2026-12-09（同日完成输入几何重核修订，见 §5）
> **定位**：本轮不是"再加一批模块"，而是先判定**过去 105 项优先实验能支撑什么结论**，再据此重新设计四个方向并给出可实现的完整网络。
> **读者**：后续执行者（Codex / 其他 AI / 本人）。本目录是**设计文档**，不是实验回执；所有数字若未标注"实测"均属估算或引用，实现后必须用实测替换。
> **纪律**：遵守 [AGENTS.md](../../../AGENTS.md)。凡未获匹配实验证实的构想与模块，一律标注为"潜在研究贡献"；本目录中不存在已验证的创新点。

---

## 1. 阅读顺序

实际开发、真实对照、与设计的差异及仍需证据的后续路径见 [实现记录](IMPLEMENTATION.md)。

| 顺序 | 文件 | 解决什么问题 | 是否可直接开工 |
|:---:|---|---|---|
| ① | [00_evidence_reaudit.md](./00_evidence_reaudit.md) | 105 项实验的**结论强度分级**；三个结论 + 一个反结论；7 个"无法得出结论"的原因；**§0.7 输入几何重核** | 是（§0.7 是全部数值的依据） |
| ② | [01_image_branch_designs.md](./01_image_branch_designs.md) | 图像分支：I1 SPCD 子块解码 / I2 CVCR 跨视角一致性加权 / I3 SDLR 层级分工 | 先做 I3 的零成本诊断 |
| ③ | [02_point_branch_designs.md](./02_point_branch_designs.md) | 点云分支：P1 LSS 局部槽位头 / P2 RVS 距离图像流 / P3 DPA 传感器位置编码 | 是（纯点可独立评测） |
| ④ | [03_correspondence_designs.md](./03_correspondence_designs.md) | 跨模态对应：C1 UPC 不确定度传播 / C2 VPR 视觉探针 / C3 DCM 局部匹配 | 先做 C1 的离线 `CORR-UPC-0` |
| ⑤ | [04_fusion_designs.md](./04_fusion_designs.md) | 融合：F0 前置修复 / F1 FSF 功能—频带分化 / F2 GFB 公平提升 / F3 CM-IB / F4 CDE 覆盖编码 | F0 阻塞全部 |
| ⑥ | [05_plan_D_unified_architecture.md](./05_plan_D_unified_architecture.md) | 把 ①–⑤ 组装成 GAF-Net，含张量形状、目标函数、参数量、D0–D5 分阶段放行 | 否（依赖门禁） |
| ⑦ | [06_experiment_protocol_and_budget.md](./06_experiment_protocol_and_budget.md) | 什么叫"证据"：配对 bootstrap、适应曲线、安慰剂视觉、分层指标、预注册模板、预算 | **D-1 立即可做** |
| ⑧ | [07_falsification_and_risks.md](./07_falsification_and_risks.md) | 每个设计的杀死条件、实现风险、科学风险、本轮自身局限 | 是（写实现前必读） |
| ⑨ | [08_reconciliation_with_code_and_ledger.md](./08_reconciliation_with_code_and_ledger.md) | **第二轮自我审计**：与 `pointcloud_lab/` 已实现代码、B1–B37/C01–C26/UNI/PROP 台账逐条对照；3 处陈述须改写、1 项撤销、1 项降级、1 项对照须替换 | **必读，优先于 01–07** |
| ⑩ | [09_wave2_designs.md](./09_wave2_designs.md) | 三个不新增模块的方案：M0 视觉安慰剂（零训练）、M1 退化一致性训练、D1 模态独立池化域；含一个被数字否掉的候选 | 是 |
| ⑪ | [10_codex_implementation_spec.md](./10_codex_implementation_spec.md) | 接口/形状/测试/放行条件；明确列出**不要实现**的项 | 是（Codex 入口） |

**若只有一天**：读 `00` §0.3 + §0.7 与 `06` §6.1。它们决定其余七份文件是否值得投入。

---

## 2. 本轮的三个核心判断（详见 `00`）

1. **变量量级极度不对称。** 相机覆盖 14–15 pp、相机子集 6 pp、外参 3° 3.5 pp、关掉最细注入层 1.8 pp；而过去十余轮投入的"门控/注意力/聚合"改动 ≤0.05–0.3 pp。优先级必须按**实测摆幅**排序，不按模块新颖度排序。
2. **两轮筛选协议按"适应速度"排序，而不是按"方法上限"排序。** 所有 2 轮筛选臂的 Δ 与"偏离原 DITR 推理路径的程度"近乎单调相关（mean +0.16 → b15 −12.4）。因此此前对结构性改动的负结论**不可解释**，需用 `D-2`（3 臂 × 2/5/10/20 轮）一次性区分 H-A（机制有害）与 H-B（协议测不出）。
3. **图像依赖是表征层面的信息泄漏，不是 dropout 技巧缺陷。** 关图 37.27（冻结）/73.29（dropout 十轮）对比纯点独立训练 80.3，说明视觉信息进入了点特征本体。这直接否定"继续加 dropout 变体"的路线，并把 `F2`/`F3` 提升为核心。

---

## 3. 第一件该做的事

**`D0`（零 GPU、零训练）**，不是写代码训练：

| 任务 | 产出 | 决定什么 | 状态（第二轮核对后） |
|---|---|---|---|
| `D-1` 场景级配对 bootstrap | 全部历史差值的 95% 区间 | 哪些历史结论可保留（`06` §6.1） | **工具已实现、未接线**：`metrics.paired_bootstrap_scene_miou` / `paired_scene_scenes` 无调用者；成本降为接线 + 补测试（`10` §10.2） |
| `CORR-UPC-0` 离线推理 | "把对应做对"值多少分 | `03` 整条线是否值得做 | 未执行；对照须用 `p_offset_metric`（`08` §8.2.2） |
| 视觉探针离线可分性 | `Acc_vis` 上界 | 图像路线的前提是否成立 | 未执行；与 M0 合并做（`09` M0） |
| 层级共线诊断（主角度/CCA/梯度范数/BN 统计） | 四层注入是否共线 | `01`/I3 是改形式还是直接删 | 未执行 |
| `R1` BN 污染量化 | running stats 漂移曲线 | `F0` 的修法（`b33_*` vs 改 LayerNorm） | 未执行；`10` §10.4 给出规格 |
| 门禁等价性测试 | 零初始化模块 step 0 逐元素等于基线 | 防止"收益来自初始化扰动" | 未执行；`10` §10.8 列为第 1 项 |
| **新增** patch 复用率统计 | 每级 `n_valid/n_patch` | `01`/I1 与 `09`/D1 的前提（此前只有几何推算，无实测） | 未执行；`10` §10.3 |

`D0` 的六个（现为七个）答案会**重新排序**全部后续优先级。在它们出来之前启动大规模训练，等于重复过去 105 项实验的模式。

---

## 4. 编号与既有体系的关系

本目录使用 `I1–I3 / P1–P3 / C1–C3 / F0–F4 / D-1–D-3` 作为**设计编号**，与历史编号（`B1–B37`、`C01–C26`、`p_*`、`STAGE*`、`EXP-*`）是映射关系而非替代：

- `I1 SPCD` 对应并改造 `B1 local_hires` 的意图（但用 39k 参数代替逐点 ViT 前向）；**`b1_local_hires_control/dino` 已实现且两轮分 82.53（同批最高）**，应先取延迟实测（`08` §8.2.3）；
- `I2 CVCR` 与 `B23`（valid_mean / attn / center / **一致性**）同族，差异在**用特征空间逐视角一致性而非标量启发式**（`08` §8.2.3 列出必须写清的三点）；
- `I3 SDLR` 与 `B12/B13/B14` 是**互补**：前者管层级职责，后者管单层内的取样；
- `C1 UPC` 与 `B12 Dynamic` 的对照关系必须写清：B12 学每点 2 个自由参数，UPC 学一个受限的物理核；**但直接对照必须是 `p_offset_metric`（`METRIC_RADIUS_M=0.5`），它已实现"按物理半径重采样"**（`08` §8.2.2）；
- `F0` 不是新修复，是 **B33 家族（`validity.visual_mean`，5 个变体）** 的验收 + **B25 障碍**的排障（`08` §8.2.1）；
- `F2 GFB` 是 `Plan C` 零初始化残差的强化版（用显式掩码 `m` 保证**任意时刻** `m=0` 逐元素等于基线，而不只是 step 0）；直接对照须含 `B19`；
- `F4 CDE` 与 `p_prior`/`view_coverage.coverage_counts` 同族，差异在引入 `d_vis`（到可见边界的距离）与距离条件均值 `μ_k`；
- `P3 DPA` 与 `b7_fourier_xyz` 同族（后者 ±0.15 pp），**建议不立项**（`08` §8.2.3）；
- `M0/M1/D1` 在台账中**无对应**（`B33` 只登记了"缺……不同模态池化域"，未实现）（`09`）。

设计与历史的逐条对应见各文件末尾的"与既有编号关系"或"与既有方案的定位关系"。

---

## 5. 修订记录

| 日期 | 修订 | 依据 |
|---|---|---|
| 2026-12-09 | 初版 `00`–`07` 写入 | 20261209 批次回执 + `EXPERIMENT_MASTER`/`HANDOFF` |
| 2026-12-09 | **输入几何重核**：全部像素/token 数值改按 378×672 / 特征图 27×48 / `f_x=531.9` 重算；3° 偏航位移由"4.7–8.1 token"修正为"2.0–2.8 token"；UPC 金字塔 σ 网格改为 `{0.25,0.5,1,2,4}`；C1 成本由 5.5 GFLOP 改为 0.8 GFLOP/帧 | `configs/nuscenes/semseg-pt-v3m1-0-image.py`、`docs/BASELINE_AND_DATAFLOW.md:58`、`pointcloud_lab/proposal_data.py:207`；推导见 `00` §0.7 |
| 2026-12-09 | **R1 从"待确认"升级为"已核实"**：`bn_layer` = `nn.BatchNorm1d`（`pdnorm_bn=False`），盲点零向量进入批统计 | `point_transformer_v3m1_image.py:267–277, 165–173` |
| 2026-12-09 | **第二轮：与代码/台账核对（`08`）**。F0→B33/B25；C1 对照→`p_offset_metric`；I1→`b1_local_hires` 已实现；P3→建议撤销；D-1 工具已实现但未接线。改写 `01`/`03`/`04` 的三处陈述，撤销 SUF 候选（足迹 0.004–0.03 token） | `pointcloud_lab/validity.py`、`proposal_model.py`（`METRIC_RADIUS_M`）、`image_branch.py`、`metrics.py`、`EXPERIMENT_MATRIX.md` |
| 2026-12-09 | **第二轮：新增 `09`（M0/M1/D1）与 `10`（Codex 规格）**。三项均不新增模块：零训练对照族、退化一致性训练、模态独立池化域 | `09`/`10` 内的推导与 `pointcloud_lab/` 代码路径 |

> 修订只改数值与措辞，**不动任何历史回执**。`00` §0.6 中"对既有判断的修正建议"仍待用户裁定，未自动改写 `EXPERIMENT_MASTER` 的历史行。

---

## 6. 本目录明确**没有**做的事

1. 没有运行任何训练、推理或性能测量；所有 GFLOP/延迟/显存均为按几何与配置的估算。
2. 没有逐条重读 105 项实验的原始回执；更早批次（multi_route、finetune_stage1）沿用文档中的二手数值。
3. 没有复用此前对话中的 `SSD / OPR / DRE / ECF / CAF` 五个缩写。第二轮以 `grep -rl -E "\b(SSD|OPR|DRE|ECF|CAF)\b"` 在 `D:\大论文` 全树的 `.md`/`.py` 上重查，命中仅为无关内容（`SSD` 作存储介质、`VSSD` 一篇视觉 Mamba 文献、mmdetection 的 `ssd` 配置目录），**无任何一处给出这五个缩写的定义**。因此从证据重新推导；若它们确有已实现代码或此前的落盘设计，应在下一轮并入本框架作对照，避免重复。
4. 没有给出选点/实例分割的上游改进（nuScenes-lidarseg 无实例标签），`P1 LSS` 的"实例"是软分组。
5. 没有讨论多数据集联合训练（属 HET 方向，另有专门文档）；`P2 RVS` 与 `F4 CDE` 隐含单数据集统计，跨库需重标定。

---

## 7. 相关入口

- 实验总表：[docs/EXPERIMENT_MASTER.md](../../EXPERIMENT_MASTER.md)
- 路线状态：[docs/EXPERIMENT_MATRIX.md](../../EXPERIMENT_MATRIX.md)
- 当前交接：[docs/HANDOFF.md](../../HANDOFF.md)
- 上一轮深度调研（2026-12-02，P152–P248）：[autonomous_baseline_202612](../autonomous_baseline_202612/README.md)
- 数据流与形状核对：[BASELINE_AND_DATAFLOW.md](../../BASELINE_AND_DATAFLOW.md)
- 记录模板：[RECORD_TEMPLATE.md](../../RECORD_TEMPLATE.md)
