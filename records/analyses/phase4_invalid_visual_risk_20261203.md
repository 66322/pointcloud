# Phase 4 冻结队列的无效视觉候选风险登记

复核日期为北京时间 2026-12-03。依据仓库最新稳定快照 2026-12-02 21:00:54，原件提交 `51ed4c0`，实际执行源码 `515432451d4eba5c5e5e1a7a4e6df55680294c42`。冻结计划离线展开 737 个静态节点，实际回执为 695 项。以下 74 个任务全部与冻结计划中的 ID、方法、类型和依赖一致，划入范围以实际队列为准。 [正式回执](../server_uploads/phase4_full_20261130_r01/20261202_130054_162070_UTC/progress.json) · [冻结源码](https://github.com/66322/pointcloud/tree/515432451d4eba5c5e5e1a7a4e6df55680294c42)

## 范围与风险

- 冻结 `phase4_hooks.install_phase4_treatment` 对 B12 候选搜索、B13 遮挡组（含 unchecked）、B14 拒配组和 B23 视角聚合使用 `CorrespondenceAssignment`。B23 还会进入 `MultiViewAggregator`。旧路径在归约前只把无效候选或视角的权重置零，原值为 NaN/Inf 时，乘零仍可能产生非有限值。学习分支也可能在屏蔽之前接收非有限输入，使梯度受污染。
- 这是条件性风险。仅有越界、不可见或相机遮蔽且采样值有限时，当前 CPU 试例没有出现非有限输出或梯度。若所有候选缺失，最终 fallback 可能遮盖输出异常，训练梯度仍需另查。不能凭一次 finite mIoU 排除潜在污染，也不能凭旧版本自动判废。
- **快照中的 74 项全部为待执行。** 28 项训练、46 项评测，完成、运行、失败、阻塞、复用各为 0。包含 46 个评测依赖和 5 个较长训练的前置短训成对依赖。没有集合外的直接或传递队列后继。若训练受影响，其下游 clean、+4px 及较长训练的派发资格或评测解释可能受影响。较长训练的依赖仅作调度证据，权重是否继承以各自训练产物为准。
- 历史 L1 Mean、RECOVERY 的 Gate/Center/Bilinear/Local 和 D0 视觉停注走独立实现，当前无需针对该缺陷标注其已回传指标。`valid_pool/both` 已报告的两次非有限首损属于独立待验证问题。开发版增加的 B13 自适应深度与 B23 共识、入射角、中心加权臂未出现在冻结队列。
- 后续若收到下表任务的产物，保留源码和原件，追加标签“冻结旧路径，条件性非有限风险”。对已完成结果优先查日志、AMP 跳步、有限 logits/梯度和 checkpoint 证据。双臂证据充分时再修订科研引用。是否合并风险标注、在安全边界换版本或补跑由用户与接续 GPT 决定。

## 本地代表性检查

本地以冻结 `5154324` 原始类与当前类、相同参数种子、两点两相机做 CPU 前后向检查。一点仅有效相机可见，另一点全遮蔽。分别输入全有限特征和遮蔽相机的 NaN 特征。合成输入只定位触发边界。

| 无效相机含 NaN | 冻结现象 | 当前实现 |
|---|---|---|
| `b23_valid_mean` | 可见点输出非有限 | 输出有限 |
| `b23_attn` | 输出及参数梯度非有限 | 输出及参数梯度有限 |
| `b14_semantic_only` | 输出有限，参数梯度非有限 | 输出及参数梯度有限 |
| `b12_dynamic` | 输出有限，插值网格及偏移参数梯度非有限 | 新开发版的无效 NaN、正 Inf、负 Inf、部分无效和全部无效 CPU 回归通过 |
| `b12_center`、`b13_unchecked` | 本例输出有限 | 本例输出有限 |

上次开发版 `ca98e82` 已把候选值与视角归约的遮罩提前到学习模块之前，但 B12 Dynamic 仍在 `grid_sample` 内读取原始视觉图的污染像素。原始特征图已有 NaN/Inf，旧路径的候选值在双线性采样处首次引入污染。`anchors + 2*tanh(offset(raw))` 叠加到投影坐标，所得归一化网格控制各相机的插值。偏移跨相机共享。采样之后的掩码可使下游输出有限，插值反传计算坐标梯度时仍读相邻像素差值，零上游梯度乘非有限差值会污染网格 VJP，再传到 `offset.weight` 和 `offset.bias`。

新开发版在每帧先保存各 token 的逐通道有限性，再把有坏值的 token 清零以隔离插值反传。仅 B12 Dynamic 追加四邻域有效性与原几何掩码的交集。邻域按 `align_corners=False` 和 border padding 计算，零插值权重的邻点也纳入检查。被拒候选的坐标在采样前断开，且仍由下游掩码置零或走缺失回退。CPU 对照验证全有限图上的输出、特征图梯度和参数梯度与冻结实现满足相对容差 1e-5、绝对容差 1e-7。无效视角有污染时，有效视角的数值和梯度也满足同一容差。真实 CUDA 尚待运行，冻结任务仍使用原源码。 [前次源码审查](phase4_code_review_20261130.md#2026-12-03-源码复核与修复)

## 最小后续验证与补跑条件

1. 已准备 `STAGE1-DIAG-05-VISUAL`，复用原首步诊断和项目 GPU 锁。B12 Dynamic、B13 Min Pool 3×3、B14 Semantic Only、B23 Valid Mean 和 B23 Attention 各比较同真实 batch、同初始权重、同相机遮罩下的冻结和当前实现。只做首尝试，支持不足时才针对相应配对扩到最多三次。与原 `STAGE1-DIAG-05` 的 Control、valid_pool、valid_both 证据各自解读。 [命令与读回执方法](../../docs/PROPOSAL_RUNBOOK.md#视觉候选数值验证)
2. 若旧训练已完成、权重与梯度证据有保障，先对同 checkpoint 的旧/新推理配对补评。若训练出现首个非有限、异常跳步或权重污染，才补该候选最短同初始化训练与必要 eval。只有结果会影响路线判断时再扩大预算。若缺少原权重或日志，标注证据缺口，避免把新短训当成历史复现。
3. 保留已完成的不相关对照。优先处理有下游依赖且出现实证异常的 ID，等待用户选择未来安全边界。现有队列、冻结文件与运行产物均按原状态保留。

脚本 `scripts.check_visual_risk_queue` 直接读取本表 74 个 ID。它按指定快照列出风险任务各状态、当前任务、风险候选的依赖就绪情况和已完成产物可用性。仓库回执的离线回放仍为 74 项待执行，其中 23 项依赖就绪、51 项等待依赖。快照两项运行记录均在本表之外。服务器当前状态尚无新回执。 [只读检查命令](../../docs/PROPOSAL_RUNBOOK.md#只读风险队列检查)

## 受影响任务 ID 与直接依赖

每行在最新快照中均为待执行。B12/B13/B14 走旧 `CorrespondenceAssignment`，B23 同时走旧 `MultiViewAggregator`。表中依赖均由原始回执读取。

| 任务 ID | 类型 | 直接依赖 ID |
|---|---|---|
| `EXP-B-POINT__projection_b12_anchors_horiz_shift` | eval | `EXP-B-POINT__screen_b12_anchors_horiz_train` |
| `EXP-B-POINT__screen_b12_anchors_horiz_clean` | eval | `EXP-B-POINT__screen_b12_anchors_horiz_train` |
| `EXP-B-POINT__screen_b12_anchors_horiz_train` | train | — |
| `EXP-B-POINT__projection_b12_anchors_iso_shift` | eval | `EXP-B-POINT__screen_b12_anchors_iso_train` |
| `EXP-B-POINT__screen_b12_anchors_iso_clean` | eval | `EXP-B-POINT__screen_b12_anchors_iso_train` |
| `EXP-B-POINT__screen_b12_anchors_iso_train` | train | — |
| `EXP-B-POINT__projection_b12_anchors_ring9_shift` | eval | `EXP-B-POINT__screen_b12_anchors_ring9_train` |
| `EXP-B-POINT__screen_b12_anchors_ring9_clean` | eval | `EXP-B-POINT__screen_b12_anchors_ring9_train` |
| `EXP-B-POINT__screen_b12_anchors_ring9_train` | train | — |
| `EXP-B-POINT__projection_b12_anchors_vert_shift` | eval | `EXP-B-POINT__screen_b12_anchors_vert_train` |
| `EXP-B-POINT__screen_b12_anchors_vert_clean` | eval | `EXP-B-POINT__screen_b12_anchors_vert_train` |
| `EXP-B-POINT__screen_b12_anchors_vert_train` | train | — |
| `EXP-B-POINT__medium_b12_center_clean` | eval | `EXP-B-POINT__medium_b12_center_train` |
| `EXP-B-POINT__medium_b12_center_train` | train | `EXP-B-POINT__screen_b12_center_clean` |
| `EXP-B-POINT__projection_b12_center_shift` | eval | `EXP-B-POINT__screen_b12_center_train` |
| `EXP-B-POINT__screen_b12_center_clean` | eval | `EXP-B-POINT__screen_b12_center_train` |
| `EXP-B-POINT__screen_b12_center_train` | train | — |
| `EXP-B-POINT__medium_b12_coarse_to_fine_clean` | eval | `EXP-B-POINT__medium_b12_coarse_to_fine_train` |
| `EXP-B-POINT__medium_b12_coarse_to_fine_train` | train | `EXP-B-POINT__screen_b12_coarse_to_fine_clean` |
| `EXP-B-POINT__projection_b12_coarse_to_fine_shift` | eval | `EXP-B-POINT__screen_b12_coarse_to_fine_train` |
| `EXP-B-POINT__screen_b12_coarse_to_fine_clean` | eval | `EXP-B-POINT__screen_b12_coarse_to_fine_train` |
| `EXP-B-POINT__screen_b12_coarse_to_fine_train` | train | — |
| `EXP-B-POINT__projection_b12_dynamic_shift` | eval | `EXP-B-POINT__screen_b12_dynamic_train` |
| `EXP-B-POINT__screen_b12_dynamic_clean` | eval | `EXP-B-POINT__screen_b12_dynamic_train` |
| `EXP-B-POINT__screen_b12_dynamic_train` | train | — |
| `EXP-B-POINT__projection_b13_depth_splat_shift` | eval | `EXP-B-POINT__screen_b13_depth_splat_train` |
| `EXP-B-POINT__screen_b13_depth_splat_clean` | eval | `EXP-B-POINT__screen_b13_depth_splat_train` |
| `EXP-B-POINT__screen_b13_depth_splat_train` | train | — |
| `EXP-B-POINT__projection_b13_min_pool_3x3_shift` | eval | `EXP-B-POINT__screen_b13_min_pool_3x3_train` |
| `EXP-B-POINT__screen_b13_min_pool_3x3_clean` | eval | `EXP-B-POINT__screen_b13_min_pool_3x3_train` |
| `EXP-B-POINT__screen_b13_min_pool_3x3_train` | train | — |
| `EXP-B-POINT__projection_b13_raw_depth_3x3_shift` | eval | `EXP-B-POINT__screen_b13_raw_depth_3x3_train` |
| `EXP-B-POINT__screen_b13_raw_depth_3x3_clean` | eval | `EXP-B-POINT__screen_b13_raw_depth_3x3_train` |
| `EXP-B-POINT__screen_b13_raw_depth_3x3_train` | train | — |
| `EXP-B-POINT__projection_b13_single_pixel_shift` | eval | `EXP-B-POINT__screen_b13_single_pixel_train` |
| `EXP-B-POINT__screen_b13_single_pixel_clean` | eval | `EXP-B-POINT__screen_b13_single_pixel_train` |
| `EXP-B-POINT__screen_b13_single_pixel_train` | train | — |
| `EXP-B-POINT__projection_b13_unchecked_shift` | eval | `EXP-B-POINT__screen_b13_unchecked_train` |
| `EXP-B-POINT__screen_b13_unchecked_clean` | eval | `EXP-B-POINT__screen_b13_unchecked_train` |
| `EXP-B-POINT__screen_b13_unchecked_train` | train | — |
| `EXP-B-POINT__medium_b14_geometry_only_clean` | eval | `EXP-B-POINT__medium_b14_geometry_only_train` |
| `EXP-B-POINT__medium_b14_geometry_only_train` | train | `EXP-B-POINT__screen_b14_geometry_only_clean` |
| `EXP-B-POINT__projection_b14_geometry_only_shift` | eval | `EXP-B-POINT__screen_b14_geometry_only_train` |
| `EXP-B-POINT__screen_b14_geometry_only_clean` | eval | `EXP-B-POINT__screen_b14_geometry_only_train` |
| `EXP-B-POINT__screen_b14_geometry_only_train` | train | — |
| `EXP-B-POINT__projection_b14_null_shift` | eval | `EXP-B-POINT__screen_b14_null_train` |
| `EXP-B-POINT__screen_b14_null_clean` | eval | `EXP-B-POINT__screen_b14_null_train` |
| `EXP-B-POINT__screen_b14_null_train` | train | — |
| `EXP-B-POINT__projection_b14_searaft_reject_shift` | eval | `EXP-B-POINT__screen_b14_searaft_reject_train` |
| `EXP-B-POINT__screen_b14_searaft_reject_clean` | eval | `EXP-B-POINT__screen_b14_searaft_reject_train` |
| `EXP-B-POINT__screen_b14_searaft_reject_train` | train | — |
| `EXP-B-POINT__medium_b14_semantic_only_clean` | eval | `EXP-B-POINT__medium_b14_semantic_only_train` |
| `EXP-B-POINT__medium_b14_semantic_only_train` | train | `EXP-B-POINT__screen_b14_semantic_only_clean` |
| `EXP-B-POINT__projection_b14_semantic_only_shift` | eval | `EXP-B-POINT__screen_b14_semantic_only_train` |
| `EXP-B-POINT__screen_b14_semantic_only_clean` | eval | `EXP-B-POINT__screen_b14_semantic_only_train` |
| `EXP-B-POINT__screen_b14_semantic_only_train` | train | — |
| `EXP-B-POINT__projection_b14_sigmoid_shift` | eval | `EXP-B-POINT__screen_b14_sigmoid_train` |
| `EXP-B-POINT__screen_b14_sigmoid_clean` | eval | `EXP-B-POINT__screen_b14_sigmoid_train` |
| `EXP-B-POINT__screen_b14_sigmoid_train` | train | — |
| `EXP-B-POINT__medium_b14_softmax_clean` | eval | `EXP-B-POINT__medium_b14_softmax_train` |
| `EXP-B-POINT__medium_b14_softmax_train` | train | `EXP-B-POINT__screen_b14_softmax_clean` |
| `EXP-B-POINT__projection_b14_softmax_shift` | eval | `EXP-B-POINT__screen_b14_softmax_train` |
| `EXP-B-POINT__screen_b14_softmax_clean` | eval | `EXP-B-POINT__screen_b14_softmax_train` |
| `EXP-B-POINT__screen_b14_softmax_train` | train | — |
| `EXP-B-QUALITY__screen_b23_attn_clean` | eval | `EXP-B-QUALITY__screen_b23_attn_train` |
| `EXP-B-QUALITY__screen_b23_attn_train` | train | — |
| `EXP-B-QUALITY__screen_b23_depth_weighted_clean` | eval | `EXP-B-QUALITY__screen_b23_depth_weighted_train` |
| `EXP-B-QUALITY__screen_b23_depth_weighted_train` | train | — |
| `EXP-B-QUALITY__screen_b23_quality_weighted_clean` | eval | `EXP-B-QUALITY__screen_b23_quality_weighted_train` |
| `EXP-B-QUALITY__screen_b23_quality_weighted_train` | train | — |
| `EXP-B-QUALITY__screen_b23_topk_attn_clean` | eval | `EXP-B-QUALITY__screen_b23_topk_attn_train` |
| `EXP-B-QUALITY__screen_b23_topk_attn_train` | train | — |
| `EXP-B-QUALITY__screen_b23_valid_mean_clean` | eval | `EXP-B-QUALITY__screen_b23_valid_mean_train` |
| `EXP-B-QUALITY__screen_b23_valid_mean_train` | train | — |
