# EXPERIMENTS — 科研实验总表

> 本文件是**唯一的实验总表**：负责导航与汇总；具体方案的细节在各自 README 与原始回执里。
> 历史 Phase/Stage/B 编号只作追溯，不再作为方案主名。
> 最近核对：2026-12-11（服务器回执 `records/server_uploads/redesign_simple_20261210_024032/20261211_070203_087007_UTC/`）。

## 0. 统计口径（先分清，不能相加）

| 口径 | 数量 | 含义 | 本文件位置 |
|---|---|---|---|
| 设计登记 | 249 | 历史 `EXPERIMENT_REGISTRY` 设计条目（含仅设计、仅配置、组合行） | §7 归档 CSV |
| Phase 4 队列 | 695 | 历史批量执行队列（诊断/训练/评测混排，大量未执行） | 不在本文件展开 |
| December 恢复计划（用户报告） | 184 | 用户在服务器侧统计的恢复队列 | §6 差额说明 |
| December 实际注册队列 | 129 | `runs/redesign_simple_20261210_024032/queue.json` 实际注册任务 | §3 明细 |
| 本轮真实独立训练（12 月批次） | 见 §3 | 一个权重 = 一次独立训练；同权重的多条件评测不重复计 | §3 |
| 论文复现训练 | 1（PTv3 50 轮） | DITR 只有作者权重复评，不是独立训练 | §1 |

**去重规则**：同一权重在 clean / blur / only_front / none / TTA 等条件下评测 = 多个评测结果；
不同批次上传的同一 job_id 只计一次；重命名、代码迁移、复用历史权重都不产生新的独立训练。

## 1. 论文复现（长期资产）

| 项 | PTv3 | DITR |
|---|---|---|
| 研究目的 | 官方纯点基线复现，作为纯点分支与融合分支的上界/参照 | 多模态基线，作为所有图像-点云方案的直接对照 |
| 基础网络 | PointTransformerV3（Pointcept v1.5.1 @ `72a7993`） | DITR @ `f66d1da`（冻结 DINOv2-L + PTv3） |
| 方法 | 官方代码原样，单卡硬件适配 | 官方代码 + 权重兼容适配（strict 加载 859 项） |
| 对照 | 作者公布 80.3% | 作者公布 83.1% |
| 训练设置 | 全局 batch 12（单卡×12）、50 轮、seed 28024989、官方 LR/调度/AMP | 未从头训练（复现为权重复评） |
| 初始化 | 随机 | 作者权重 `model_best_compat.pth` |
| 评测 | 官方 10 TTA（五尺度×原/翻）；6019 帧 | 单次前向全验证 6019 帧 |
| 结果 | 作者权重复评 **80.31**；自训训练期普通验证 **78.17**；自训最佳权重 10 TTA **80.62** / mAcc 86.63 / OA 94.73 | 作者权重复评 **82.48** / mAcc 90.03 / OA 94.63 |
| 差值 | 自训终评 −0.32 pp 对作者权重（同 10 TTA 协议） | **−0.62 pp 未解释**（开放问题） |
| 状态 | 已完成（阶段性验证仅 78.17 这一条留存） | 已完成（权重复评） |
| 科研结论 | 单卡适配可达到甚至略超作者公布；阶段验证与 TTA 终评口径不同，不可直接比 | 复现差距保留为开放问题 |
| 代码/记录 | `reproduction/ptv3/README.md`、回执 `continuous_r01_window/20261206_073559_…/PTV3-OFFICIAL-NUSCENES__scratch.json` | `reproduction/ditr/README.md`、`records/experiments/view_assignment_fullval_20261101_r02/` |
| 权重 | 作者权重 SHA `e2774d2f…`；自训 `48a47d12…`（服务器路径待核实，见 §8） | 兼容权重 `model_best_compat.pth`（约 1.7 GB） |

**阶段成绩缺口**：PTv3 50 轮训练的第 2/6/10/20 轮验证成绩没有留存到回执，只有 78.17（训练期最佳普通验证）
与 80.62（终评）。按新规则**不为补表重训**，标注缺失。历史训练日志若仍在服务器可只读提取（§8 命令）。

## 2. 12 月科研方案（真实执行，已产出结果）

| 方案（现名） | 研究目的 | 方法 | 对照 | 训练设置 | 初始化 | 评测 | 状态 |
|---|---|---|---|---|---|---|---|
| 视觉有效性隔离 `experiments/invalid_visual_feature_isolation/`（原 F0） | 无效投影点的视觉特征是否污染融合 | 有效性掩码池化 + 两种解码注入（隔离注入 / 投影后掩码） | `valid_both`（同池化，后置掩码） | 6 ep、batch 6、seed 20261101、lr 0.0002、block 0.1、`random_one` | DITR 完整权重 | clean / only_front / none，6019 帧 | 训练+评测**已完成** |
| 外观一致性 `experiments/image/appearance_consistency_under_blur/`（原 M1） | 图像退化下如何保持外观一致 | 模糊暴露 / 模糊干净 / 一致性损失三臂 | `redesign_blur_exposed` | 6 ep、同 F0 协议，4 条件评测 | DITR 完整权重 | clean / blur / only_front / clean_shift_p4 | 训练+3×3 评测完成；`clean_shift_p4` 3 项**blocked** |
| 视觉投票聚合 `experiments/image/feature_upsampling/`… → `experiments/fusion/visual_vote_aggregation/`（原 D1） | 多点投票 vs 单点赋值 | `redesign_point_votes` / `redesign_patch_votes` | point_votes ↔ patch_votes | 10 ep、batch 6、seed 20261101、lr 0.002 | DITR 完整权重 | clean / only_front / none | point_votes 训练+3 评测完成；patch_votes 训练**仍在运行**，3 评测 pending |
| 纯点局部结构 `experiments/point/local_structure_residual/`（原 P1） | 无图像时点云局部几何编码是否有用 | pointwise / 帧内体素中心化局部结构残差 | `b9_fresh_lidar` | 10 ep、batch 6、seed 20261101、lr 0.002 | 见 §4 说明（**初始化不同**） | point_only（纯点，6019 帧） | b9_fresh_lidar 训练完成但**评测未产出指标**；pointwise 训练**仍在运行**；lss pending |
| 残差梯度隔离 `experiments/point/residual_head_gradient_isolation/`（原 F2） | 在线残差头是否与主支梯度冲突 | 隔离 / 联合两臂 | joint | 10 ep、batch 6、lr 0.002 | DITR 完整权重 | clean / only_front / none | **全部 pending（未执行）** |
| 区域融合 `experiments/fusion/regional_visual_fusion/`（CORE-REGION-FUSION） | 区域级视觉对应是否优于逐点 | 5 臂 | 组内对照 | 见回执 | DITR 完整权重 | 15 项评测 | **全部 pending（未执行）** |

### 2.1 已有数值（真实回执，6019 帧）

视觉有效性隔离（6 ep）：

| 组别 | clean | only_front | none |
|---|---|---|---|
| `valid_both`（对照） | 81.108 | 74.044 | 72.469 |
| `valid_isolated` | **81.613** | **74.171** | **72.789** |
| 差值 (pp) | +0.506 | +0.127 | +0.320 |

外观一致性（6 ep，mIoU）：

| 组别 | clean | redesign_blur | only_front | clean_shift_p4 |
|---|---|---|---|---|
| `redesign_blur_exposed` | 82.477 | 79.869 | 52.039 | blocked |
| `redesign_blur_clean` | **82.650** | 78.959 | 48.895 | blocked |
| `redesign_blur_consistency` | **82.801** | **80.114** | **52.106** | blocked |

视觉投票（10 ep，`redesign_point_votes`）：clean **82.511** / only_front 48.436 / none 36.656。

**结论边界**：这些都是 6–10 轮短训、单种子、项目内部协议的结果；与论文数字不可直接比较；
`clean_shift_p4` 因投影偏移评测缺失，M1 的"偏移鲁棒性"结论暂不成立。

## 3. 12 月队列登记与执行状态（129 项）

来源：`progress.json`（2026-12-11 07:02 UTC 快照）：`total_jobs=129`，
train 38 / eval 91；状态 completed 26、running 2、blocked 23、pending 75、reused 3。

| 组 | train | eval | 状态 |
|---|---|---|---|
| REDESIGN-F0-ISOLATED | 2 | 6 | 全部 completed |
| REDESIGN-M1-APPEARANCE | 3 | 12 | 12 completed，3 blocked（clean_shift_p4） |
| REDESIGN-D1-VOTES | 2 | 6 | point_votes 4 completed；patch_votes 1 running、3 pending |
| REDESIGN-P1-LOCAL-STRUCTURE | 3 | 3 | b9_fresh_lidar 2 completed；pointwise 1 running；其余 3 pending |
| REDESIGN-F2-RESIDUAL | 2 | 6 | 全部 pending |
| CORE-REGION-FUSION | 5 | 15 | 全部 pending |
| 历史复用 EXP-R02-B3/B33/B34/C33、R03、R04、VISPROP | 17 | 34 | 仅 C33 `control` 3 项 reused；其余 blocked/pending（父权重或回执未就绪） |

**独立训练计数**：本批次真正完成的独立训练 = F0 2 + M1 3 + D1 1 + P1 1 = **7**；
加上仍在运行的 2 个（D1 patch_votes、P1 pointwise）→ 9 次训练被启动。评测 19 completed（含 3 reused）。

## 4. P1 的设计边界（必须如实记录）

服务器 `provenance.json` 确认：`b9_fresh_lidar` = `{"kind": "random", "family": "ptv3", "seed": 20261101}`，
即**随机初始化从头训练**；`ptv3_redesign_pointwise` / `ptv3_redesign_lss` 是从 DITR 完整权重微调后
移除图像分支。因此：

- "有局部结构残差 vs `b9_fresh_lidar`" 的差异同时包含**初始化**差异，不能归因于局部结构。
- `pointwise` vs `lss` 初始化相同、参数量相同，是干净的局部结构对照。
- 该方案**不是**"原生 PTv3 + 点云分支改进"。若要做原生 PTv3 分支研究，需另提方案（§9）。

## 5. 仅有设计 / 尚未迁移（如实登记，不擅自实现）

| 内容 | 现状 | 位置 |
|---|---|---|
| AnchorUp（C33 及 b1 网格分支） | 代码在旧分支，本批 `b1_grid_2x_linear` blocked；control 复用历史回执 | 待迁移 |
| PMM（自主多模态） | 旧分支 `autonomous.py`，依赖旧全局注册表，未迁 | 待评估 |
| `camera_layout`（相机布局/元数据） | 旧分支模块，未迁 | 待评估 |
| T1 域适应完整计划 | 仅设计 | 待方案 |
| R03/R04 方法（p_offset / p_asym / p_center 等） | 历史实现 + 本批 blocked（父权重未就绪） | 待核实父权重 |
| Visual Placebo + 逐场景诊断 | 旧分支 `redesign.visual_placebo` / `scene_metrics`，未迁 | 待评估 |
| 语义槽 / 子块解码（P1-SEMANTIC-SLOTS、I1-SUBPATCH） | 旧分支真实实现，未迁入本工作区；12 月队列未注册 | 待评估 |
| VINO 在线残差 | 旧分支 `vino_fusion.py`，未迁 | 待评估 |
| 中间轮次评测（2/6/10/20 ep） | 本批未做；PTv3 历史也未留存 | 需方案 |
| 官方 PTv3 执行代码（10 TTA 复评运行器） | 仅在 `codex/redesign-202612-mechanisms`，本机无法验证 | 待迁移 |
| B11/B26/B29 | 无实现 | — |
| B32 层路由 / B34 边界对比 / B18 MoFe / B20 校准 / B7 几何编码 / B15–B17 | 机制库（有真实代码，无配置化训练入口） | 见各目录 README |

## 6. 口径差额：184 → 129 的 55 项

**事实**：`184` 是用户此前报告"恢复队列共 184 项"（见 `origin/codex/redesign-202612-implementation:docs/HANDOFF.md`），
仓库内**没有**这 184 项的清单文件；`129` 是 `runs/redesign_simple_20261210_024032/queue.json`
实际注册数（`progress.json.total_jobs`）。两者不是同一口径，不能直接相减当作"遗漏"。

**可核对的结构性差异**（来自 12 月 suite 配置 `research_redesign_202612.json`，8 个 stage）：

- 已注册进 129 的 redesign stage：F0、M1、D1、P1、F2（5/8）。
- **完全未注册**的 3 个 stage：`REDESIGN-M0-PLACEBO`（诊断）、`REDESIGN-I1-SUBPATCH`、
  `REDESIGN-P1-SEMANTIC-SLOTS`；按各自条件数估算约 20–30 项。
- 历史复用组（EXP-R02/R03/R04/VISPROP）在本批只注册了 64 项，恢复计划中的其余父臂/条件未注册。

**结论**：55 项的准确构成需要服务器侧恢复计划清单才能逐条对齐，**标注待核实，不猜测**。
用户可执行只读命令（§8）回传后，我补齐逐条对照。

## 7. 历史 249 项设计登记（追溯用归档）

- 归档 CSV：`records/analyses/experiment_registry_249.csv`（`legacy_id, group, kind, status, code, config`）。
- 生成方式（只读）：`python -c "from pointcloud_lab.experiment_registry import EXPERIMENT_REGISTRY as R; print(len(R))"`。
- 说明：249 项中大量为"仅设计/仅配置/组合行"，**不等于已执行实验**；是否继续执行由 §9 方案决定。

## 8. 权重与记录索引（服务器路径待核实项）

仓库只记录路径，不上传权重。约定（本批回执 `resources.paths_file` 显示项目根为
`<project_root>/pointcloud`）：

```
runs/redesign_simple_20261210_024032/<PHASE>/model/model_last.pth        # 历史旧策略
runs/redesign_simple_20261210_024032/<PHASE>/<exp>.json                  # 实验记录
```

新策略实验（F0/P1 起）改为 `<run out>/model/model_best.pth` + `model_resume.pth`。

**只读核对命令（用户执行后回传）**：

```bash
cd /home/jovyan/zzx/pointcloud
# 1) 本批实际权重与记录
ls -lh runs/redesign_simple_20261210_024032/*/model/ 2>/dev/null | head -50
# 2) 恢复计划清单（用于 184→129 逐条对齐）
python - <<'PY'
import json,glob
q=json.load(open('runs/redesign_simple_20261210_024032/queue.json'))['jobs']
reg={j['id'] for j in q}; print('registered',len(reg))
for p in glob.glob('runs/**/*recover*.json',recursive=True)+glob.glob('runs/**/*plan*.json',recursive=True):
    try: d=json.load(open(p))
    except Exception: continue
    ids={j.get('id') for j in (d.get('jobs') or d.get('plan') or []) if isinstance(j,dict)}
    print(p,'jobs',len(ids),'not in queue',len(ids-reg))
PY
# 3) PTv3 50 轮训练日志里的阶段性验证（补历史阶段成绩，不重训）
grep -rn "Val result" --include='*.log' <ptv3_run_dir> | head -20
```

## 9. 待审核的下一批方案

见 `docs/EXPERIMENT_PROPOSALS.md`（未审核前不实现、不启动）。
