# EXPERIMENTS — 科研实验总表

> 唯一实验总表：负责导航与汇总；细节在方案 README 与原始回执。
> 数据来源：`records/server_uploads/**` 全部 464 份任务回执（12 个批次，2026-12-01 … 12-11），
> 机器汇总见 `records/analyses/all_job_receipts.csv`（逐任务）与
> `records/analyses/redesign_202612_queue_inventory.json`（12 月批次）。
> 最近核对：2026-12-11。

## 0. 统计口径（不能相加）

| 口径 | 数量 | 含义 |
|---|---|---|
| 设计登记 | 249 | 历史 `EXPERIMENT_REGISTRY` 设计条目（含仅设计/仅配置/组合行），归档 `records/analyses/experiment_registry_249.csv` |
| Phase 4 队列 | 695 | 历史批量执行队列规划（大量未执行） |
| December 恢复计划 | 184 | 用户在服务器侧统计的恢复队列；仓库无该清单文件（§7） |
| December 实际注册队列 | 129 | `runs/redesign_simple_20261210_024032/queue.json`（§3） |
| **历史回执中的真实执行** | **464 份回执** | 训练 76 completed / 评测 217 completed / 诊断 61 completed / blocked 101 / failed 6 / reused 3 |

**去重规则**：一个权重 = 一次独立训练；同权重多条件评测 = 多个评测结果；
不同批次上传同一 job_id 只计一次；复用历史权重不算新训练。

## 1. 论文复现（长期资产）

| 项 | PTv3 | DITR |
|---|---|---|
| 目的 | 官方纯点基线复现，作为纯点/融合分支参照 | 多模态基线，所有图像-点云方案的直接对照 |
| 代码 | Pointcept v1.5.1 @ `72a7993`（服务器兼容 `f3dc35d`） | DITR @ `f66d1da` |
| 训练 | 全局 batch 12（单卡×12 适配）、50 轮、seed 28024989、官方 LR/调度/AMP | 未从头训练（复现为作者权重复评） |
| 初始化 | 随机 | 作者权重 `model_best_compat.pth` |
| 评测 | 官方 10 TTA（五尺度×原/翻） | 单次前向全验证 |
| 结果 | 作者权重复评 **80.31**；自训训练期普通验证 **78.17**；自训最佳权重 10 TTA **80.62**（mAcc 86.63 / OA 94.73） | 作者权重复评 **82.48**（mAcc 90.03 / OA 94.63） |
| 差值 | 自训 10 TTA 比作者权重复评 **+0.31 pp**，比论文 80.30 **+0.32 pp** | **−0.62 pp 未解释**（开放问题） |
| 状态 | 已完成（十 TTA 回执已存在） | 已完成（权重复评） |
| 记录 | `reproduction/ptv3/README.md`；回执 `continuous_r01_window/20261206_073559_253797_UTC/jobs/PTV3-OFFICIAL-NUSCENES__scratch.json` | `reproduction/ditr/README.md`；`records/experiments/view_assignment_fullval_20261101_r02/` |
| 权重 | 作者 `e2774d2f…`；自训 `48a47d12…`；运行器实际路径 `<project_root>/pointcloud_repro/DITR/_weights/…` | `model_best_compat.pth`（约 1.7 GB） |

**阶段成绩缺口**：PTv3 50 轮训练的第 2/6/10/20 轮验证成绩在已上传回执中**没有留存证据**；
历史训练日志可能仍在服务器（`<project_root>/pointcloud_repro/...`），属"尚未取得证据"，
不是"确定不存在"。按新规则不为此重训 50 轮。

## 2. 科研方案（按方向，含真实结果）

### 2.1 12 月 redesign 方案（已产出结果）

| 方案 | 目的 | 方法 | 对照 | 设置 | 初始化 | 结果（clean/only_front/none，6019 帧） |
|---|---|---|---|---|---|---|
| 视觉有效性隔离 `experiments/invalid_visual_feature_isolation/` | 无效投影点的视觉特征是否污染融合 | 有效性掩码池化 + 两种解码注入 | `valid_both` | 6 ep、batch 6、seed 20261101、**lr 0.0002**、block 0.1、`random_one` | DITR 完整权重 | 对照 81.108/74.044/72.469；实验 **81.613/74.171/72.789**（+0.51/+0.13/+0.32 pp） |
| 外观一致性 `experiments/image/appearance_consistency_under_blur/`（结果保留在回执） | 图像退化下保持外观一致 | 模糊暴露 / 模糊干净 / 一致性损失 | exposed | 6 ep、batch 6、**lr 0.0002** | DITR 完整权重 | exposed 82.477/52.039/79.869(blur)；clean 82.650/48.895/78.959；consistency **82.801/52.106/80.114**；`clean_shift_p4` 3 项 blocked |
| 视觉投票 `experiments/fusion/visual_vote_aggregation/`（结果保留在回执） | 多点投票 vs 单点赋值 | `point_votes` / `patch_votes` | 互为对照 | 10 ep、batch 6、**lr 0.0002** | DITR 完整权重 | point_votes **82.511/48.436/36.656**；patch_votes 训练当时运行中 |
| 纯点局部结构 `experiments/point/local_structure_residual/` | 无图像时局部几何编码是否有用 | pointwise / 帧内体素中心化残差 | `b9_fresh_lidar` | 10 ep、batch 6、seed 20261101、**lr 0.002** | **三组均随机初始化**（`9c08646`：`PURE_DETAIL_METHODS`⊂`FRESH_POINT_METHODS`） | `b9_fresh_lidar` **73.91 / mAcc 86.54 / OA 94.11**（见下）；pointwise 训练当时运行中；lss 未执行 |
| 残差梯度隔离 `experiments/point/residual_head_gradient_isolation/` | 残差头是否与主支梯度冲突 | 隔离 / 联合 | joint | 10 ep、batch 6、lr 0.002 | DITR 完整权重 | **未执行（pending）**，无结果 |
| 区域融合 `experiments/fusion/regional_visual_fusion/` | 区域级对应是否优于逐点 | 5 臂 | 组内 | — | DITR 完整权重 | **未执行（pending）**，无结果 |

`b9_fresh_lidar` 结果来源：`records/server_uploads/redesign_simple_20261210_024032/20261211_070203_087007_UTC/jobs/REDESIGN-P1-LOCAL-STRUCTURE__b9_fresh_lidar_point_only.json`
（status=completed、exit_code=0、6019 帧；`summary.json` 因 >2,000,000 字节被收集脚本省略，
数值 73.91/86.54/94.11 由用户从服务器原始 summary 提供）。

### 2.2 历史方案（Phase 4 / L1 / L2 / R02–R04 / STAGE2，均有真实回执）

| 线 | 做了什么 | 代表结果（clean，6019 帧） |
|---|---|---|
| DITR 预训练诊断（2026-12-01） | 注入位置 0–3、逐层丢注入、中心/类别擦除与纹理替换、相机数 0/1/3/6 | 无图注入 0–3：74.07→54.27→35.85→36.29；`identity_aug` 80.51；6 相机 80.49；none 31.89 |
| 相机数 / 相机丢弃（2026-12-02 两批） | `control` / `camera_dropout` / `camera_dropout_half` / `whole` / `uniform` / `mean` / `bilinear` / `center_select` / `gate` / `local_attention` | clean 82.23–82.70；camera_3 60.50–77.34；camera_1 48.66–74.43；camera_0 36.37–73.08 |
| 投影偏移（2026-12-02） | `pixel_shift_x` 下的 control / bilinear / local_attention | 82.038 / **82.189** / 82.081（bilinear +0.15 pp） |
| R03（2026-12-03） | `p_asym` 多条件（blur/dark/sparse/only_*/triple_*） | clean 79.25；none 67.36；blur 77.59 |
| R04（2026-12-03/04/09） | `p_center`、`p_geom`、`p_offset`、`p_oneway`、`p_distill`、`p_imgdepth`、`p_prior`、`p_reject` + 偏移/降质条件 | clean：p_geom 78.71、p_imgdepth 78.76、p_offset 78.39、p_center 77.38；tx_020：p_geom 78.16 |
| STAGE2 纯点（2026-12-05/06） | `b9_fresh_lidar`、`autonomy_a_fresh`、`autonomy_b_shared` 等 | b9_fresh_lidar 旧短训回执见 `records/analyses`；autonomy_a_fresh clean 79.43；autonomy_b_shared 74.06 |
| 自主多模态（2026-12-06） | `autonomy_c_prop_off/fixed/reliable` 三臂 × 3 条件 | clean 70.41/70.50/70.92；none 63.74/63.61/63.79 |
| B 系列筛选（2026-12-07/09） | B1 输入/局部高分辨、B2 多层、B3 深度细节与 freqfusion、B4 LoRA/全微调/adapter、B7 几何编码、B9 编解码残差与逐层丢弃、B15 证据融合 | control 82.32；b1_input_518 **82.85**；b1_local_hires_control 82.53；b9_decoder_residual 82.39；b3_geometry_depth_detail 82.44；b15 组 69.6–69.8 |
| 恢复批（2026-12-02/07） | `EXP-L-RECOVERY` medium/screen 若干、`valid_both`/`valid_pool` 训练失败 | 失败 4 条（legacy CSR），已记录不隐藏 |
| 论文复现 | PTv3 作者权重与自训 10 TTA | 80.31 / **80.62** |

## 3. December 队列（129 项）

来源 `progress.json`（2026-12-11 07:02 UTC）：train 38 / eval 91；
completed 26（**训练 7、评测 19**）、running 2、blocked 23、pending 75、reused 3（**训练 1、评测 2**）。

| 组 | train | eval | 状态 |
|---|---|---|---|
| F0 视觉有效性隔离 | 2 | 6 | 全部 completed |
| M1 外观一致性 | 3 | 12 | 12 completed；3 blocked（clean_shift_p4） |
| D1 视觉投票 | 2 | 6 | point_votes 4 completed；patch_votes 训练 running，3 评测 pending |
| P1 纯点局部结构 | 3 | 3 | b9_fresh_lidar 训练+评测 completed；pointwise running；lss 未执行 |
| F2 残差梯度隔离 | 2 | 6 | pending（无结果） |
| 区域融合 | 5 | 15 | pending（无结果） |
| 历史复用（R02/R03/R04/VISPROP） | 17 | 34 | 仅 C33 `control` 3 项 reused；其余 blocked/pending |

**独立训练计数（12 月批次）**：新增训练 7 次（F0 2、M1 3、D1 1、P1 1）+ 运行中 2；
新增评测 19 次；复用历史权重 1 训 / 2 评。

## 4. 历史总账（基于 464 份回执，去重后）

| 项 | 数量 |
|---|---|
| 回执批次 | 12（2026-12-01 … 12-11） |
| completed 训练回执 | 76（唯一 job_id 72；4 份是同 id 在不同批次重复登记） |
| 其中从头训练 / 从已有权重继续 | 11 / 65（`initial_checkpoint` 为空/非空） |
| completed 评测回执 | 217（job_id 唯一） |
| 评测回执中带 mIoU 数值 | 212（其余 5 份 summary 被省略或格式不同，见 §7） |
| completed 诊断 | 61（CPU 22 / GPU 17 / diag_eval 22） |
| blocked / failed / reused | 101 / 6 / 3 |
| 训练失败 | 4 条（`EXP-L-RECOVERY` 的 `valid_both` / `valid_pool` legacy CSR，两批各 2） |
| GPU 诊断失败 | 2 条（`STAGE1-DIAG-05` legacy CSR） |

**覆盖的批次**（按实际执行内容）：DITR 预训练诊断；Phase 4 相机条件与丢弃；投影偏移；
R03/R04 多条件；STAGE2 纯点；自主多模态 A/B/C；B1/B2/B3/B4/B7/B9/B15 筛选与延续；
L1/L2 屏幕与恢复；R02（B3/B33/B34/C33/VISPROP）；论文复现（PTv3 作者/自训 TTA）；12 月 redesign。

**权重路径**（回执 `summary.json.checkpoint` 直接给出，不是推测）：

```
<project_root>/pointcloud/runs/<run_id>/jobs/<job_id>/model/model_last.pth
<project_root>/pointcloud/runs/<run_id>/jobs/<job_id>/model/model_resume.pth
```

例如 `EXP-R02-B33-PTV3__b9_fresh_lidar_train` →
`<project_root>/pointcloud/runs/continuous_r01/continuous_r01_window/jobs/EXP-R02-B33-PTV3__b9_fresh_lidar_train/model/model_last.pth`。
`<project_root>` = 服务器项目根（`paths_file` 中的 `/home/jovyan/zzx/pointcloud` 同级）。
逐任务权重路径见 `records/analyses/all_job_receipts.csv` 的 `weight_path` 列。

## 5. 仅有设计 / 尚未迁移

| 内容 | 现状 |
|---|---|
| AnchorUp（C33 / b1 网格） | 历史回执有（b1_grid_2x_linear clean 82.227、control 82.318）；本批 `b1_grid_2x_linear` blocked |
| PMM（`autonomy_c_pmm*`） | 旧分支实现，本工作区未迁移 |
| `camera_layout` | 旧分支模块，未迁移 |
| T1 域适应 | 仅设计 |
| R03/R04 方法 | 历史实现与回执齐全（§2.2），本工作区未迁移 |
| Visual Placebo / 逐场景诊断 | 旧分支 `redesign.visual_placebo` / `scene_metrics`，未迁移 |
| 语义槽 / 子块解码 | 旧分支真实实现；12 月队列未注册 |
| VINO 在线残差 | 旧分支 `vino_fusion.py`，未迁移 |
| 中间轮次评测 | 历史未留存证据（PTv3 阶段成绩同） |
| 官方 PTv3 执行器 | 仅 `codex/redesign-202612-mechanisms` 分支 |
| B11/B26/B29 | 无实现 |
| B18 MoFe / B20 校准 / B32 层路由 / B34 边界对比 / B7 几何编码 / B15–B17 | 机制库或未接线 |

## 6. P1 初始化更正（本轮）

原始执行版本 `9c08646`：

```python
LSS_METHODS = ("ptv3_redesign_pointwise", "ptv3_redesign_lss")
PURE_DETAIL_METHODS = frozenset({..., *LSS_METHODS})
FRESH_POINT_METHODS = frozenset({..., *PURE_DETAIL_METHODS})   # train.py 对 FRESH 不加载 DITR 权重
```

→ **P1 三组都是随机初始化**。早期迁移误把 FRESH 缩成只有 `b9_fresh_lidar`，导致另外两组被写成
"DITR 权重微调"，已在代码、配置、README、本表与提案中纠正。
服务器证据：`b9_fresh_lidar` provenance 为 `{"kind":"random","family":"ptv3","seed":20261101}`；
`pointwise`/`lss` 回执尚未上传（运行中/未执行），按同版本代码应相同，**待回执确认**。

**该更正不需要新增实验**；三组对照关系因此比之前更干净（同随机初始化，只差局部结构模块）。

## 7. 口径差额与缺失证据

- **184 → 129**：仓库无 184 项清单，无法逐条对齐。可核对的结构事实：12 月 suite 8 个 stage 中
  3 个完全未注册（M0-Placebo、I1-Subpatch、P1-Semantic-Slots），历史复用组只注册 64/更多。
  需服务器只读导出恢复计划后回传（命令见 §8）。
- **5 份评测回执无 mIoU 数值**：其中 `REDESIGN-P1-LOCAL-STRUCTURE__b9_fresh_lidar_point_only`
  的 `summary.json` 因 >2,000,000 字节被收集脚本省略（回执 `omitted` 字段写明），指标由用户提供；
  其余 4 份需逐份核对（`records/analyses/all_job_receipts.csv` 中 `miou` 为空的行）。
- **PTv3 阶段成绩**：尚未取得历史日志证据，不宣称服务器上一定不存在。
- **P1 `pointwise`/`lss` 初始化**：待回执 provenance 确认。

## 8. 服务器只读核对命令（用户执行后回传）

```bash
cd /home/jovyan/zzx/pointcloud
# 1) 各 job 权重与记录是否存在（示例）
ls -lh runs/redesign_simple_20261210_024032/jobs/REDESIGN-P1-LOCAL-STRUCTURE__b9_fresh_lidar_point_only/model/ 2>/dev/null
# 2) P1 两组的 provenance（确认随机初始化）
python - <<'PY'
import json,glob
for p in glob.glob('runs/redesign_simple_20261210_024032/jobs/REDESIGN-P1-*/provenance.json'):
    d=json.load(open(p)); print(p, d.get('point_initialization'), d.get('initial_checkpoint'))
PY
# 3) 恢复计划清单（用于 184→129 逐条对齐）
python - <<'PY'
import json,glob
reg={j['id'] for j in json.load(open('runs/redesign_simple_20261210_024032/queue.json'))['jobs']}
print('registered', len(reg))
for p in glob.glob('runs/**/*recover*.json',recursive=True)+glob.glob('runs/**/*plan*.json',recursive=True):
    try: d=json.load(open(p))
    except Exception: continue
    ids={j.get('id') for j in (d.get('jobs') or d.get('plan') or []) if isinstance(j,dict)}
    print(p,'jobs',len(ids),'not in queue',len(ids-reg))
PY
# 4) PTv3 50 轮阶段验证日志（若存在）
grep -rn "Val result" <ptv3_run_dir>/*.log | head -20
```

## 9. 待审核方案

见 `docs/EXPERIMENT_PROPOSALS.md`（本轮已按历史总账重写；未审核前不实现、不启动）。
