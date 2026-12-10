# experiments/ — 独立科研实验

以**一个科研问题或一组直接对照**为独立单元，不是每次训练/评测一个项目。
研究线索引见 [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md)：
第二节是 249 项历史实验登记，**第六节是 22 个服务器回执 ID → 研究线 → 本目录的映射表**
（查"某个历史实验到底属于哪条线、结果在哪"就看那张表）。

## 两类形态

| 形态 | 目录里放什么 | 判据 | 现状 |
|---|---|---|---|
| **独立实验**（目标形态） | 自己的模型代码 + 训练配置 + 训练入口 + 评测入口 + README，**不经过 pointcloud_lab 的注册表/套件** | `pytest tests/test_f0_experiment_entry.py`：入口调用自己的模型、配置被真实读取、改机制会改变自身 loss | `invalid_visual_feature_isolation/`（F0） |
| **迁移副本**（过渡形态） | 机制代码 + README + 迁移守卫，入口仍是 pointcloud_lab | 守卫证明与旧实现等价 | 其余 13 个目录，待按 F0 形态改造 |

为什么钩子型不复制训练入口：实测共享底盘被引用次数为 `common` 81 次、`training_models` 23、
`phase4_methods` 22 次，复制它等于把 750 行训练循环抄十几遍，违背"最小完整实现"。

## 目录规范

```
experiments/<area>/<experiment>/
├── README.md      必填：为什么做 / 研究问题 / 对照与方法 / 实现 / 代码分工 / 如何运行 / 已有结果 / 限制
├── <机制>.py      本实验特有代码（钩子型放 hook.py / pure.py）
└── configs/       （按需）实验自己的训练/评测协议
```

`<area>` 取值：`image` / `point` / `alignment` / `fusion` / `decoder` / `propagation` / `robustness` / `architecture` / `training` / `analysis`。
**不预建空目录**；没有实际内容就不建。

## 当前索引

| 目录 | 历史编号 | 形态 | 本地可验证 |
|---|---|---|---|
| `_runtime.py` | — | 共享运行时（训练循环 + mock/upstream 后端 + 16 类指标） | 被 F0/M1 的入口使用 |
| `invalid_visual_feature_isolation/` | `REDESIGN-F0-ISOLATED` | **独立实验（样板）** | 训练/评测入口实跑 + 4 项验收测试 |
| `appearance_consistency_under_blur/` | `REDESIGN-M1-APPEARANCE`（12 月分支迁移） | **独立实验** | 三臂实跑 + 3 项验收测试（一致性项只在该臂生效） |
| `visual_vote_aggregation/` | `REDESIGN-D1-VOTES`（12 月分支迁移） | **独立实验** | 两臂实跑 + 3 项验收测试（逐点/去重投票 loss 不同；混批必须报错） |
| `local_structure_residual/` | `REDESIGN-P1-LOCAL-STRUCTURE`（12 月分支迁移） | **独立实验（纯点，无图像）** | 两臂实跑 + 3 项验收测试（等参数量 2448、零初始化首步相同、第二步分化） |
| `residual_head_gradient_isolation/` | `REDESIGN-F2-RESIDUAL`（12 月分支迁移） | **独立实验** | 两臂实跑 + 3 项验收测试（isolated 融合路径梯度精确为 0，joint 为 35.89） |
| `analysis/instance_size/` | `EXP-B-INSTANCE-SIZE`（B24 分层） | 自足工具 | 冒烟 `OK` + 守卫 3 |
| `decoder/visual_pooling/` | B33（`b33_*`、`valid_*`） | **独立实验**（第二轮升级） | 自带 config + train/evaluate；守卫 5 + 入口验收 3（三臂 loss 互不相同） |
| `alignment/projection_correspondence/` | B12–B14 | **部分独立**（第二轮改名：B12 搜索已独立；B13 遮挡/B14 拒止需逐点深度，mock 不构造） | 自带 config + train/evaluate + 原语副本；守卫 3+4 + 入口验收 3（三臂 loss 互不相同） |
| `point/blind_zone_propagation/` | B6 | **独立实验**（第二轮改名+拆分，纯点+传播） | 自带 config + `install.py` + train/evaluate；守卫 4 + 入口验收（none vs 传播 3 步后分化） |
| `point/local_geometry_encoding/` | B7 | **机制库（未接线）** | 无入口；README 说明为什么不能并入 B6（变量不同） |
| `image/feature_upsampling/` | B1/B8 | **部分独立**（第二轮：B8 上采样已独立；其它模块未接线） | config + install + train/evaluate；入口验收 3 项（七臂 loss 互不相同） |
| `fusion/fusion_regularization/` | B9–B10 | **部分独立**（第二轮改名+接线 B9） | config + install + train/evaluate；守卫 5 + 入口验收（两臂 loss 不同）；B10 协同损失与注入位置 hook 未接线 |
| `fusion/vino_online_residual/` | VINO 在线微调（实现分支 4a32aff 迁移） | **独立实验（mock 链路）** | config + train/evaluate；入口验收 3 项（对照臂 0 参数、零初始化首步相同、后续分化） |
| `fusion/regional_visual_fusion/` | 12 月 mechanisms 分支 `CORE-REGION-FUSION` 迁移 | **独立实验** | config + train/evaluate；入口验收 4 项（四臂等容量、loss 互不相同、sibling_mean 排除自己且孤点无效） |
| `robustness/missing_modality_decoding/` | B19 | **独立实验**（第二轮拆分） | config + install + train/evaluate；入口验收 3 项（三臂 loss 互不相同、蒸馏仅在缺失批） |
| `robustness/evidence_under_quality_conflict/` | B15/B16/B17/B20 | **机制库（未接线）** | 无入口；README 列明每个机制需要的对照条件与未接线原因 |
| `propagation/temporal_memory/` | B21–B22 | **独立实验**（第二轮升级） | config + install + 原语副本 + train/evaluate；入口验收（四臂 4 步后分化） |
| `propagation/visible_to_blind/` | B27/B30/B31/B37 | **独立实验**（第二轮升级） | config + install + 原语副本 + train/evaluate；入口验收（三臂 4 步后分化） |
| `robustness/visual_restoration/` | B35 | **独立实验**（第二轮升级） | config + install + train/evaluate；入口验收 3 项（四臂 loss 互不相同，修复正则只在修复臂生效） |
| `training/lidar_only_deployment/` | B9/B32/B33 | **部分独立**（第二轮：B9 纯点部署已独立） | config + install + 原语副本 + train/evaluate；入口验收 3 项（四臂 loss 互不相同、两臂旁路等参数量） |
| `decoder/subpatch_decoding/` | 12 月 `REDESIGN-SPCD`（mechanisms 分支迁移） | **独立实验** | config + train/evaluate；入口验收 4 项（等参数量、三臂 6 步后分化、hook 验证喂入信息不同） |
| `decoder/semantic_slots/` | 12 月 `REDESIGN-SLOTS`（mechanisms 分支迁移） | **独立实验** | config + train/evaluate；入口验收 4 项（等参数量、分组改变计算、ancestor 必须报错） |
| `decoder/loss_objectives/` | B23–B25 | **独立实验**（第二轮升级） | config + install + train/evaluate；入口验收 4 项（八臂 loss 互不相同、边界点存在） |
| `architecture/backbone_comparison/` | B8 | 钩子（需真实骨干） | 守卫 2（签名一致/失败类型一致）；真实前向须服务器验证 |

## 迁移债（登记在案，不静默丢失）

| 债 | 内容 | 状态 / 解除条件 |
|---|---|---|
| ~~D1~~ | `CorrespondenceAssignment`（~260 行）仍在 `pointcloud_lab/phase4_sampling.py` | ✅ **已解除（2026-12-10）**：逐字迁入 `alignment/projection_correspondence/assignment.py`，守卫覆盖常量、26 个方法参数结构、4 个方法前向输出 |
| ~~D2~~ | 4 个原语 `get_anchors` / `splat_depth_buffer` / `MultiViewAggregator` / `point_validity` 散在业务模块 | ✅ **已解除（2026-12-10）**：抽到 `pointcloud_lab/primitives.py`，原位置改为 re-export（身份一致，非副本）；实验直接导入该模块 |
| D3 | 训练/评测入口仍是 `pointcloud_lab.train` / `evaluate` | 阶段五执行层简化后确定最终形态 |
| D4 | 各实验 README 的"已有结果"尚未从回执回填 | 阶段六回执回填 |
| D5 | `SEARAFTOutlierRejector`（B14 双 Laplace 拒止）仍在 `pointcloud_lab/fusion_correspondence.py` | 随 B14 完整迁移时并入 `alignment/` |
| D6 | B23 多视角聚合（`VIEWS`）借道 `CorrespondenceAssignment` | 随 B23 组迁入 `decoder/` |
| D7 | `POINT_BACKBONE_SPECS` 与 `LitePTBlock` 借道 `point/geometry_and_propagation/` | ✅ **已具备解除条件（2026-12-10）**：`architecture/backbone_comparison/` 已建；正式搬家待阶段七清理时执行（避免现在改动 point 组守卫） |
| D8 | `install_multimodal`（440 行）横跨 B9–B22 共 8 条研究线、51 个方法；`b10_factorized` 等分支仍在调度器内 | 逐分支迁出到各自实验目录（阶段五主工作量）；原 `DISPATCHER_MAP.md` 已删（内容属盘点账本，按审查意见不再维护） |

## 迁移顺序（按直接对照密度）

1. `alignment/`（B12–B14）— 进行中
2. `image/feature_upsampling`（B1–B5，`image_branch.py` 567 行）
3. `point/geometry_and_propagation`（B6–B7，`point_branch.py` 315 行）
4. `fusion/fusion_regularization`（B9–B11，`phase4_multimodal.py`）
5. `robustness/quality_and_conflict`（B15–B17）、`robustness/missing_modality`（B18–B20）
6. `propagation/`（B21–B22 时序、B27/B30–B31/B37 传播）
7. `decoder/loss_objectives`（B23–B25）
8. `training/lidar_only_deployment`（B32–B36）
