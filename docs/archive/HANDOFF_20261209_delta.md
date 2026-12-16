# HANDOFF 2026-12-09 增量（仅存于 github_claude 脏工作区与备份补丁）

归档日期：2026-12-16。来源：`D:\大论文\github_claude\pointcloud`（HEAD `360e7ec`）的未提交 `docs/HANDOFF.md` 修改（相对 `1dd9cb9`/`97caeb2` 版 +31 行）；已备份于 `pointcloud-backup-20261216/local-work/github_claude-pointcloud/` 与 `github_claude-pointcloud-20261204.zip`。
说明：这是交接状态快照，其科研/待办结论已由 `docs/research/redesign_202612/` 的 00/01/02/07/08/09/10/README 覆盖；仅作历史交接记录保存，不再更新。原文片段如下（完整文件见备份）：

```markdown

## 2026-12-09 第二轮方案设计（与代码/台账核对 + 三个不新增模块的方案，未训练）

- **当前任务**：接续同日 14:54 的 `redesign_202612` 专题。本轮身份为独立科研设计者，**未运行任何训练、推理或性能测量**，未触碰冻结队列、活动队列与已归档回执。
- **已完成（3 个新文件 + README 修订）**：
  - [08_reconciliation_with_code_and_ledger.md](../research/redesign_202612/08_reconciliation_with_code_and_ledger.md)：把 `01`–`07` 的每个设计与 `pointcloud_lab/` 的实际实现、`EXPERIMENT_MATRIX` 的 B1–B37/C01–C26/UNI/PROP/EFF 台账逐条对照。
  - [09_wave2_designs.md](../research/redesign_202612/09_wave2_designs.md)：M0 视觉安慰剂对照族（零训练）、M1 退化一致性训练、D1 模态独立池化域；附一个被数字否掉的候选（SUF）。
  - [10_codex_implementation_spec.md](../research/redesign_202612/10_codex_implementation_spec.md)：接口、张量形状、验收测试、放行顺序，以及**明确列出不要实现**的 8 项。
- **本轮的可核实发现（均改动此前判断）**：
  1. **F0 不是新修复**：掩码均值池化已作为 B33 实现（`pointcloud_lab/validity.py` 五个变体），两次首步非有限已登记为 B25 障碍并有独立诊断入口。F0 的性质从"约 30 行新代码"改为"验收 B33 + 排障 B25"。
  2. **C1 的对照必须换成 `p_offset_metric`**：`proposal_model.py` 已实现"按 0.5 m 物理半径逐深度重采样"（`METRIC_RADIUS_M`、`METRIC_GAIN`），与 C1 的平移项同源。用 `p_offset` 作对照会把物理半径的收益算进"不确定度传播"。
  3. **I1 的可行性问题已被绕过**：`b1_local_hires_control/dino` 已实现且两轮分 82.53（同批最高），`00` §0.7.4 的"待重估"只需一次延迟实测即可结算。
  4. **D-1 工具已存在但未接线**：`metrics.paired_bootstrap_scene_miou` 与 `paired_scene_scenes` 在全仓库无调用者，`diagnose.py` 只用单臂 `bootstrap_scene_miou`，无配对测试。D-1 的成本从"写代码"降为"接线 + 补测试 + 让 `evaluate.py` 输出 per-scene 混淆"。
  5. **撤销两个候选**：SUF 面元足迹积分（按 `f=531.9`/patch 14 重算，足迹 0.004–0.03 token，比一个 token 小 30–80 倍）；DPA 传感器位置编码（与已被证伪的 `b7_fourier_xyz` 同族）。
  6. **`SSD/OPR/DRE/ECF/CAF` 复检**：以 `grep -rl -E` 在 `D:\大论文` 全树重查，五者均无定义（命中仅为存储介质、`VSSD` 文献、mmdetection `ssd` 目录）。此前结论维持。
- **未完成 / 阻塞**：`10` 中的 T0-A（配对 bootstrap 接线）、T0-B（patch 复用率）、T0-C（BN 污染量化）、T1（M0）、T2（M1）、T3（D1）**均未实现、未执行**。其中 T0-A 与 T0-B 不占 GPU，应最先做。
- **与既有队列的关系**：不改变 Phase 4 / Phase 5 冻结队列、Batch 6、seed 20261101、GPU 0/1 独占。新实验须独立 run_id 与输出目录。`00` §0.6 的历史行改写建议**仍待用户裁定**，本轮未改 `EXPERIMENT_MASTER`。
- **本地未提交状态**：`docs/research/redesign_202612/` 全部 11 个文件仍为未跟踪（untracked），HANDOFF 已修改未提交；另有 2026-12-04 遗留的 5 个代码文件修改（`metrics.py` 配对 bootstrap 工具、`proposal_model.py` 的 `p_offset_metric` 与双向门修正、`training_protocol.py` 注册、`phase4_methods.py` 对照表、`tests/test_proposal.py` 两条新测试），**仍未提交、未验证**。另一台电脑接手时先 `git status`，不要覆盖。
- **具体下一步**：按 `10` §10.0 的顺序做 `T0-A`（最高优先级，零 GPU，决定 105 项结论去留）→ `T0-B`（决定 D1 与 I1 是否成立）→ `T0-C`（决定 M0 的 E/F 臂可用性）。

## 2026-12-09 14:54+08 方案重设计专题（上一轮，未训练）

- **当前任务**：按用户要求，以独立科研设计者身份重做四条路线（图像分支 / 点云分支 / 跨模态对应 / 跨模态融合）与统一网络，产出可供 Codex 直接实现的设计文档。**本轮没有运行任何训练、推理或性能测量**，也没有改动冻结队列、活动队列或已归档回执。
- **已完成**：[docs/research/redesign_202612/](../research/redesign_202612/README.md) 共 9 个文件。`00` 证据重审（105 项实验的结论强度分级 + 输入几何重核）、`01` 图像分支（I1/I2/I3）、`02` 点云分支（P1/P2/P3）、`03` 对应（C1/C2/C3）、`04` 融合（F0–F4）、`05` Plan D 统一架构（GAF-Net）、`06` 实验协议与预算、`07` 证伪条件与风险、`README` 索引。
- **本轮新增的可核实发现**（两条，均改动数值/结论）：
  1. **输入几何**：全部像素/token 推导原按 1600×900，实际模型输入为 378×672（`ImageResize`，内参同步 ×0.42），特征图 **27×48**、前视 `f_x=531.9`。3° 偏航位移由"4.7–8.1 token"修正为 **2.0–2.8 token**；`+4 px` 压力测试实际只相当于 0.43°（3° 的 1/7）。UPC 金字塔 σ 网格改为 `{0.25,0.5,1,2,4}`，成本由 5.5 GFLOP 降为 **0.8 GFLOP/帧**、显存 78 MB/帧。依据与推导见 `00` §0.7。
  2. **R1 定论**：`pdnorm_bn=False` ⇒ `bn_layer = nn.BatchNorm1d`（`point_transformer_v3m1_image.py:267–277`），`SerializedUnpooling` 把它加在 `proj_image_feat` 的 Linear 之后。**盲点零向量经 Linear 得到常数后进入 BN 批统计**，不是待查风险而是已核实缺陷。
- **未完成 / 阻塞**：`D0` 六项零 GPU 任务（配对 bootstrap、`CORR-UPC-0` 离线推理、视觉探针可分性、层级共线诊断、BN 污染量化、门禁等价性测试）**均未执行**，它们是所有后续训练的前置门禁。`F0` 尚未实现。无服务器回执，本轮不涉及。
- **与既有队列的关系**：不改变 Phase 4 / Phase 5 冻结队列、Batch 6、seed 20261101、GPU 0/1 独占。新实验须用独立 run_id 与输出目录。`00` §0.6 中"对既有判断的修正建议"（如 `gate +0.01` 改写为"与 identity 不可区分"、`b15` 标注为执行异常）**需用户裁定后才改写 EXPERIMENT_MASTER 历史行**，本轮未改。
- **本地未提交状态（非本轮产生）**：工作区存在 2026-12-04 遗留的 5 个代码文件修改（`metrics.py` 的配对 bootstrap 工具、`proposal_model.py` 的 `p_offset_metric` 与双向门修正、`training_protocol.py` 注册、`phase4_methods.py` 对照表、`tests/test_proposal.py` 两条新测试），尚未提交、未在本轮验证。另一台电脑接手时先 `git status` 确认，不要覆盖。
- **具体下一步**：执行 `D0`；先做 `D-1` 配对 bootstrap（决定历史结论去留）与 `CORR-UPC-0`（决定对应路线去留）。两者都不占 GPU 训练预算。

## 2026-12-05 论文复现与第一轮 Batch 规则（用户补充，优先）

- 仅关键基线或效果突出且有明确科研比较价值的论文考虑完整复现，新增对象先与用户讨论并获同意；调研和协议核查不等于获准训练。已批准 PTv3 原计划继续，其他候选不自动扩展复现任务。
- 自训权重最终必须用作者正式评测协议（含原论文 TTA）评价；训练期验证遵循作者选模流程。为项目内比较或分析 TTA 效果，必要时同权重同验证集补充普通协议，已有匹配成绩复用，不默认双评或重训。PTv3 自训十 TTA 最新仍待回执，78.17% 普通验证非最终论文协议成绩。
- 第一轮已确认项目内部实验统一 Batch6，首轮规划跑完后才讨论增大 batch 与专项；已批准论文原协议复现除外。首轮结束不自动变更，新增批量须获用户认可并设置匹配对照。保持原活动队列、断点、配置和 PR 不变。

## 2026-12-05 论文复现长期规则

选定论文需分别记录公开成绩、作者权重官方复评、按作者代码及原初始化/完整训练/官方评测独立复现。硬件允许在 GPU0/1 调整卡数和 batch，优先保留有效全局 batch；其余科研协议尽量原样，必要偏差逐项登记。不把 Batch6、两轮、默认seed 套入官方复现。PTv3 单卡 Batch12 50轮已完成训练，作者权重80.31%，自训十TTA待回执。详见 [AGENTS](../AGENTS.md#3-固定实验原则不得擅自改变)、[复现记录模板](RECORD_TEMPLATE.md)、[PTv3协议](PTV3_OFFICIAL_PARITY_AUDIT.md)。原活动队列和开发PR不变；下次接手续同步此规范。

## 2026-12-05 15:06:49+08 已归档结果与科研入口

- 证据main ac6b49e、8c1da8e；PR3开发头0d7f779依赖PR2 a08b953（未合并）。服务器活动快照保持PR2。15:01:13+08窗口27完成、2运行、2失败、27待；15:01:05+08 Phase4 163/695完成，526待、2失败、4阻塞；Phase5无启动回执。
- 官方作者80.31%十TTA；自训50轮完成，普通验证78.17%（用户日志），scratch完整评测当时运行。纯点/B33绝对/相对/B34两轮62.99/63.25/62.89/63.04%；A六路79.43、三路64.53、随机一路42.89、前视39.38，none当时运行。旧CSR两臂首步失败。
- [主题实验总表](EXPERIMENT_MASTER.md)、[连续窗口科研报告](../records/experiments/continuous_r01_window/README.md)、[批次目录](../records/experiments/README.md)为科研阅读入口。每次新结果更新主题行和批次分析，不只追加日期。
- 下一步收集scratch、A none及后续结果；四纯点原summary超过2MB，补充已获总体逐类，固定分层需从原summary嵌套结构提取，不重复评测。c17e194与74风险准入仍待。保持单seed、Batch6、GPU0/1；PR3真机验证按已授权自然边界。
```
