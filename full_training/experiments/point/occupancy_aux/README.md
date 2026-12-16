# 单帧能否学到补密度的几何（`occupancy_aux`）

`docs/EXPERIMENT_PROPOSALS.md` §3.4 第五行的三组实现。**只写本目录**，不改其它目录、不提交、不训练。

**研究问题**：单帧点云能否学到「补密度」的几何？若能，就不必依赖历史帧。三组同一协议（§2 纯点：
单卡 12、50 轮、seed 28024989、CE + Lovász、每轮普通验证选模）：

| 组 | 训练期附加任务 | 状态 | 入口 |
|---|---|---|---|
| `p0` | 无 —— 原始单帧，复用已有自训权重 | **不训练**，只复评 | `evaluate.py --method p0` |
| `self` | 重建**本帧被遮挡体素**：同帧内按射线/视线遮挡近似构造未知体素，只把**已知被遮挡**的体素当正例 | 需训练 | `train.py --method self` |
| `history` | 重建**过去三帧配准占据**：自车位姿把历史帧变到当前帧，历史点只给目标，**未知空间不当负例** | 需训练 | `train.py --method history` |

后两组**同一个占据头、同一查询数（1024/帧）、同一 0.1 倍占据 BCE**；主损失仍是配置自带的
`CrossEntropyLoss(1.0) + LovaszLoss(1.0)`；**推理不使用占据头**（评测的分割结果永远只来自 `seg_logits`）。

判读口径（§3.4 原文）：报单帧终评、静态表面、移动目标拖影、历史读取成本；**若本帧重建（`self`）
与历史重建（`history`）同样有效，免去历史依赖**。

## 与已有资产的关系

| 项 | 内容 |
|---|---|
| 训练/记录/评测底座 | `experiments/point/_ptv3_base/`（只 import 它的 `paths`/`pipeline`/`setup`/`checkpoint`/`record`，不复制协议常量；评测复用它的片段前向、分层与 TTA 函数） |
| P0 | 项目历史单卡 50 轮复现（普通验证最佳 78.17、十组 TTA 80.62）；本目录不重训 P0，`--method p0` 只是复评 |
| 历史帧/位姿实现 | `pointcloud_lab/phase4_data.py`（`previous_in_scene`、`PastFrameReader` 的 Δt<1.5 s 与 `memmap.reshape(-1,5)` 读取惯例）、`pointcloud_lab/view_coverage.py`（`previous_coordinates` 自车位姿配准）——**复用，不重写** |
| 数据侧接线惯例 | 照 `experiments/point/scan_neighborhood/`（`RawScanFields` / `register_*_keys` / 包装器在网格采样后、Mix3D 前构造 / collate 前后取出拼回），该组已核对「上游 Mix3D 只合并 `offset`、不改点序」 |
| 跟踪框 | **未接入** `tracked_motion`（需要 LiDAR-only tracking 导出，见「缺失条件」） |

## 口径（逐条落实在 `model.py::build_targets`，不是口头约定）

1. **坐标用自车位姿**。所有几何换算到**当前帧自车坐标系**：历史帧用
   `ref_from_car`/`car_from_global` 位姿链配准到当前帧（直接调 `previous_coordinates`，不累乘）；
   查询的坐标编码是**相对代表点的偏移**（÷ 体素 0.2 m）+ 两个量程，不含全局坐标。
   训练期还会经过上游三维增强（旋转/缩放/翻转/抖动），因此用**未增强坐标**拟合 `raw→aug` 仿射，
   把传感器原点与配准后的历史点搬到同一坐标系（拟合残差 `affine_rms_m` 逐帧记录，抖动下约 9 mm）。
2. **已知空格按射线采样**。从传感器原点沿**已观测方向**（从代表点里按固定 RNG 抽 1024 条射线）
   以 0.2 m 步进 150 步（30 m），命中第一个占据体素之前的格子再退 `free_margin_voxels=1` 格 → 已知空。
3. **未知空间不当负例**。命中之后的更深空间是未知：既不进正例也不进负例，只统计 `unknown_ratio`
   （按射线样本估计，深层样本按固定步长降采样到 ≤ 5 万，见「需决策偏差 5」）；`valid=False` 的查询不进 BCE。
4. **正例来源随方法变，其余全同**：
   - `self`：命中体素之后 `1..shadow_depth_voxels(=2)` 格（遮挡阴影）、且**未被本帧观测** → 正例；
   - `history`：过去三帧配准后的占据体素中，本帧**既未观测也未判空**的部分 → 正例；
   - 负例（两组同池）：射线已知空体素；
   - **自由空间优先**：本帧已判空、历史却说占据的格子 = 目标已离开，只作为**拖影探针**统计，**不进训练**
     （否则等于教模型在已判空处输出占据，即人为制造拖影）。
5. **固定查询数 / 固定正负比 / 确定性 RNG**。每帧固定 1024 个训练查询：先按 `positive_ratio=0.5`
   分正负，**池子不足时从另一侧补齐并记录实际值**（`occ_pos_ratio`、`stats.positive_ratio`）。
   锚点取「到最近池体素最近」的**不重复代表点**（同距离用固定 RNG 打破），查询 = 该锚点最近的池体素中心，
   因此 head 看到的代表点特征紧邻查询位置（实测 `rel_mean_m≈0.19`）。RNG 由
   `pipeline.sample_seed(seed, epoch, index, stream=7717)` 派生，跨进程可复现、逐 epoch 变化。
6. **动态区域单列**。按**当前帧语义类别**近似：查询到最近已标注代表点 ≤ `tag_radius_m=1.0 m` 时按其类别
   分动态/静态，否则 `unclassified`；动态 8 类 / 静态 8 类见协议 `occupancy.dynamic_split`。
   拖影探针全部按该规则打标（无跟踪框，缺过去帧语义标签，见「缺失条件」）。

## 网络与损失（`model.py`）

- **占据头**（`self`/`history` 完全同结构）：输入 = 代表点解码特征（`seg_head` 的输入，经 forward pre-hook
  捕获，不复制骨干）+ 5 维查询编码；`Linear(C+5→128) → GELU → Linear(128→64) → GELU → Linear(64→1)`，
  末层**零初始化** ⇒ 初始占据概率 0.5、`seg_logits` 与未安装时**逐位相同**。
- **损失**：`total = 配置自带 criteria(CE + Lovász) + 0.1 × 占据 BCE(valid 查询)`；只加在训练损失上。
- **不参与推理**：`model.forward` 只在批里出现占据键时才算占据项；没有这些键（评测/推理路径）时
  输出与原模型逐位相同（冒烟里 `torch.equal` 断言）。
- **新增层 LR**：头参数不在 `block` 关键字组 ⇒ 落在「其余参数组」（0.002），入口逐项核对并写进 summary。

## 数据侧接线（`model.py`）

```
dataset.get_data                       ← RawOccupancyFields 挂 lab_occ_raw_xyz（增强之前的坐标）
  → 上游 transform（旋转/缩放/翻转/抖动 + GridSample 5 cm + Collect；keys 已登记 raw 坐标）
  → OccupancyDataset     （在 Mix3D 之前按帧构造查询：射线/遮挡/历史配准 + 固定采样）
     逐点键 6 个：lab_occ_mask / _rel / _label / _valid / _probe / _dyn（长度 = 代表点数）
  → pipeline.PairedDataset（按 (seed, epoch, index) 隔离 RNG）
  → OccupancyCollator    （上游 collate 前取出这些键，按批顺序拼回，Mix3D 不影响点序）
```

逐帧统计（未知占比、历史读取耗时、正负池规模、`rel` 距离、仿射残差）随批回到训练循环，
每轮聚合成 `occ_stats.jsonl` 与 `epochs.csv` 的 `occ_*` 列。

## 文件

| 文件 | 行数 | 职责 |
|---|---|---|
| `model.py` | 1249 | 占据头 + 查询采样 + 射线空格/遮挡构造 + 自车位姿配准 + 数据接线 + 逐轮统计 |
| `train.py` | 567 | 训练入口（`--method self|history`；沿用底座训练循环与协议核对） |
| `evaluate.py` | 445 | 评测入口（`--method p0|self|history`；全场/静态/动态/分层 + 拖影探针 + 历史成本） |
| `smoke.py` | 512 | 纯 CPU 结构自检（9 项，见下） |
| `configs/occupancy_50ep.json` | 130 | 协议 + 三组登记 + 占据口径 + `protocol_source` |
| `run.sh` | 66 | train/resume/eval/smoke 四条命令 |

## 命令（服务器，仓库根目录）

```bash
# 1) 训练 self（或 history）：50 轮完整训练，第 2/6/10/20/50 轮只作观察，禁止提前结束
python experiments/point/occupancy_aux/train.py --method self \
  --paths configs/paths.local.json --config experiments/point/occupancy_aux/configs/occupancy_50ep.json \
  --gpu 0 --out runs/occupancy_self_r01

# 2) 评测三组（p0 复用已有自训权重；self/history 读各自 model_best.pth）
python experiments/point/occupancy_aux/evaluate.py --method p0 \
  --paths configs/paths.local.json --config experiments/point/occupancy_aux/configs/occupancy_50ep.json \
  --weight runs/<p0_run>/model/model_best.pth --tta 1 --gpu 0 --out runs/occupancy_p0_eval

python experiments/point/occupancy_aux/evaluate.py --method self \
  --paths configs/paths.local.json --config experiments/point/occupancy_aux/configs/occupancy_50ep.json \
  --weight runs/occupancy_self_r01/model/model_best.pth --tta 1 --gpu 0 \
  --occ-frames 30 --out runs/occupancy_self_r01/eval \
  --compare-to runs/occupancy_p0_eval/summary.json

# 3) 十组 TTA（与单次对比）
python experiments/point/occupancy_aux/evaluate.py --method history ... --tta 10 \
  --out runs/occupancy_history_r01/eval_tta10 --compare-to runs/occupancy_history_r01/eval/summary.json

# 等价脚本
bash experiments/point/occupancy_aux/run.sh train self runs/occupancy_self_r01 0
bash experiments/point/occupancy_aux/run.sh eval  self runs/occupancy_self_r01/model/model_best.pth \
  runs/occupancy_self_r01/eval 0 1 runs/occupancy_p0_eval/summary.json 30

# 4) 本机结构自检（纯 CPU，不需要数据/GPU）
python experiments/point/occupancy_aux/smoke.py
```

## 产物

| 文件 | 内容 |
|---|---|
| `epochs.csv` | 底座全部列（每轮一行）+ **`occ_*` 20 列**：占据 BCE 原值/加权值、正负样本数/正比、动态/静态/未分类查询数、拖影探针占据率（总体/动态/静态）、未知占比、历史读取秒/帧、历史帧数 |
| `occ_stats.jsonl` | 每轮一行：占据头统计（BCE、正负、动态/静态/未分类拆分、探针）+ 数据集统计（未知占比、正负池、`rel` 距离、仿射残差、历史帧数/读取耗时） |
| `trajectory.jsonl` | 每 20 步一行（含当步占据查询数与 BCE） |
| `first_step.json` | 首步检查（loss 有限、参数确实更新、当步占据查询数/BCE） |
| `summary.json` | 最佳轮/验证、占据安装明细、参数量（新增头）、历史帧来源、总耗时、峰值显存、命令；`inference_uses_occupancy_head=false` |
| `eval/summary.json` | 全场 mIoU/mAcc/OA、逐类 IoU/TP/FP/FN、**静态表面**与**动态目标**子集指标、距离/边界分层、场景矩阵、`occupancy_diagnostic`（占据 BCE、正负、未知占比、拖影探针占据率、历史读取耗时）、与 `--compare-to` 的差值、耗时与峰值显存 |
| `model/model_best.pth` / `model_resume.pth` | 同底座：只留验证最佳；`model_resume.pth` 训练期覆盖式、正常结束后删除（AGENTS §4） |

## 本机已验证（Python 3.13.3 / torch 2.7.1+cpu / numpy 2.2.6 / scipy 1.15.3，无 GPU、无数据、无 pointcept）

```text
$ python -m py_compile experiments/point/occupancy_aux/{model,train,evaluate,smoke}.py
ok（4 个文件全部通过，无输出）

$ python experiments/point/occupancy_aux/smoke.py
[ok] 每帧固定查询数 + 锚点不重复 + 固定 RNG 可复现 — self/history 都是 1024 个；history 另有 192 个拖影探针（不进损失）
[ok] 未知空间不当负例 — 两种方法共 2048 个查询：负例 ⊆ 射线已知空、正例 ⊆ 各自来源池、本帧已判空的体素不当正例、未知与探针不进损失
[ok] 正负比与补齐规则 — 池子充足：512:512；单帧正例上限时得到 858:166（实际正比 0.838，按实际记录）
[ok] 自车位姿配准往返 + 3 跳历史帧 + memmap 读取 — 往返误差 8.9e-16 m；链路 p1/p2/p3；年龄 [0.5, 1.0, 1.5]；缺位姿键时点名报错
[ok] 动态拆分按类别近似 + 缺省 unclassified — 16 类拆成动态 8 / 静态 8；全未标注帧 100% unclassified；正常帧 动态 224 / 静态 800
[ok] 占据 BCE 手算一致 + 未知行不进损失 — valid=3 时 raw=0.493495（目标第 3 项为未知，改它的标签结果不变）
[ok] 零初始化 ⇒ 头输出恒 0、seg_logits 逐位不变、BCE=log2、0.1×加权、梯度可用 — 参数量 10113（解析式一致）
[ok] collate 先取出后拼回、逐点键按批顺序对齐 — 3 帧 → coord=5700 行，6 个逐点键长度一致
[ok] 协议 JSON 与代码一致 + 数据侧接线 — treatment=occupancy_aux 三组=['history','p0','self']；keys 命中 {'GridSample': 1, 'Voxelize': 0, 'Collect': 1}；未增强坐标已挂上
自检通过：9 项（纯 CPU、合成帧；不代替真实训练/评测）
```

另在本机量到（12000 点合成帧，单帧构造耗时）：`build_targets` 约 **74 ms（self）/ 94 ms（history）**
（未优化前 266/210 ms；KD 树复用 + 二分命中判定 + 深层样本降采样后）。**这只是 CPU 构造开销的参考值，
不等于真实数据上的每轮耗时**，见「未验证」。

`smoke.py` 覆盖的 7 项硬要求：查询数固定、未知不当负例、正负比、配准矩阵往返、动态拆分缺省打分、
占据 BCE 手算、零初始化；另加 collate 逐点对齐与「协议 JSON ↔ 代码」一致两项。

## 未验证（服务器上必须逐项核对）

1. **自车位姿来源**。本实现只读 `PastFrameReader` 出现过的键：`dataset.data_list` 的
   `token`/`prev`/`scene_token`/`lidar_path`/`timestamp` 与帧位姿 `ref_from_car`/`car_from_global`。
   真实 DITR/Pointcept 索引里这些键是否齐全、`ref_from_car` 是否就是 nuScenes 的「自车→当前 keyframe」
   位姿（`previous_coordinates` 的输入约定）、以及 `timestamp` 是否为秒，均未在本机核对（无数据）。
   缺键时 `_require` 会点名报错，不会静默跳过。
2. **射线空格采样在稀疏帧上的可行性**。30 m 内 1024 条射线 × 0.2 m 体素是**建议值**：nuScenes 稀疏处
   （远处、无回波方向）射线打不到东西 ⇒ 那些射线整条算已知空，`free_voxels` 会偏多；
   `unknown_ratio` 与正负池规模在真实数据上的分布未测。阈值（0.2 m 体素、30 m、margin 1 格、阴影 2 格）
   都是本次建议，不是论文验证过的最优值。
3. **动态标记可用性**。只用**当前帧语义类别近似**（8 动态 / 8 静态），无跟踪框、无过去帧语义标签：
   - 过去帧 `.bin` 只有 XYZI（`PastFrameReader` 也只读前三维），历史点的类别不可知；
   - 拖影探针所在体素本帧已被判空，没有本帧点，只能按 `tag_radius_m=1.0 m` 内最近已标注点近似；
   - 因此**动态/静态拖影拆分可能偏向静态或大量 `unclassified`**，严格拆分需要 tracking 导出（缺）。
   `tracked_motion.py` 的 `read_tracking/owners/motion_neighbors` 未接入（它要求 LiDAR-only tracking
   导出的 `meta.use_lidar=true` 与逐 sample 的 box，当前仓库没有这样的文件）。
4. **显存与耗时**。占据头参数 10,113（`feature_channels=64` 时）对显存影响可忽略，但：
   - 每帧 CPU 构造约 0.07–0.09 s（本机合成帧 12000 点），16 workers 下每轮额外约 2–3 分钟（估算）；
   - `history` 每帧要读 3 个原始 `.bin`（约 60 万点/帧原始，抽稀到 6 万），**I/O 是主要风险**；
     真实读取耗时写进 `occ_history_seconds`（每秒/帧），本机无法测量；
   - 单卡 batch 12 的峰值显存、每轮墙钟（方案预算 18.47 卡时/50 轮 + 方法开销）未测。
5. **上游接口假设**：`model.seg_head` 存在且其输入是解码后的代表点特征（占据头的输入）、
   `seg_logits` 行与 `coord` 行一一对齐（底座训练循环已隐含依赖）、`point_collate_fn` 只处理它认识的键
   （`OccupancyCollator` 先取出后拼回已按 `scan_neighborhood` 的经验写，但本机没有上游源码）。
   任一条不成立时入口会报错并点名（不做字段猜测），需在服务器核对后再跑。
6. **`raw_root` 布局**：历史帧原始点按 `raw_root/<lidar_path>` 或 `raw_root/raw/<lidar_path>` 两种布局找，
   `sample.json` 取 `paths.nuscenes_samples` 或 `raw_root/v1.0-trainval/sample.json`。
   真实服务器上 `data_root`（DITR 处理数据）与原始 nuScenes 根目录是两个路径，本实现**不改公共配置**，
   需要在你本地 `paths.local.json` 里补 `raw_root`（见「缺失条件」）。
7. **真实训练曲线/选模轮次/三组终评**：本机无数据/GPU，全部未验证。三组只能按同一协议跑完后比较。

## 缺失条件（缺了就明确报错，不降级、不编造）

| 条件 | 影响 | 不满足时 |
|---|---|---|
| `paths.local.json` 的 `raw_root`（原始 nuScenes 根目录） | `history` 组读原始 `.bin` 与 `sample.json` | `train.py --method history` / `evaluate.py --method history --occ-frames>0` 直接 `SystemExit` 并说明加哪个键；`self` 与 `p0` 不需要 |
| `sample.json`（`paths.nuscenes_samples` 或 `raw_root/v1.0-trainval/sample.json`） | 沿 `prev` 链取过去三帧 | 同上报错 |
| `data_list` 的 `token`/`prev`/`timestamp`/`lidar_path` + 帧位姿 `ref_from_car`/`car_from_global` | 历史帧配对与配准 | `_require` 点名缺哪个键并停止 |
| 过去帧语义标签 / tracking 框 | 动态/静态精确拆分、拖影探针的动态归属 | 标 `unclassified` 并在 summary 里注明（本实现的做法） |
| 上游 `seg_head` 与 `point_collate_fn` 的键规则 | 占据头输入、逐点键拼接 | `find_feature_module` / `OccupancyCollator` 报错点名 |
| 数据侧 `GridSample`/`Voxelize` 在变换链里 | 承载未增强坐标 | `register_occupancy_keys` 报错 |

## 需决策偏差（请确认后再实跑）

1. **`history` 组的实际正负比可能明显偏离 0.5**。正例池 = 过去三帧占据且本帧既未观测也未判空的体素，
   数量取决于自车运动与遮挡；池子不足时按规则用负例补齐（查询数仍固定 1024，实际正比写进
   `occ_pos_ratio`）。这样「同数量查询」成立、但两组的 pos:neg 分布可能不同（`self` 通常够 1:1）。
   若要求严格等比例，需改为**对负例做子采样并把查询数降到 min(池)**（会破坏「固定查询数」），或给
   BCE 加 `pos_weight`（会破坏「同 0.1 倍 BCE」）。本次按前者不改、只如实记录。
2. **自由空间优先**：本帧已判空的体素即使被历史判为占据也不当正例（只做拖影探针）。若你希望
   「历史占据覆盖自由空间」（部分时序补全工作的口径），需要显式改协议——本次按 §3.4「按射线采样已知空格」
   的字面口径取自由空间优先。
3. **查询锚点策略**：查询不是「空间里均匀随机点」，而是「离池体素最近的不重复代表点」+ 该锚点最近的池体素中心。
   好处是 head 看到的代表点特征紧邻查询；代价是负例集中在地表前的已知空（不是空旷随机区）。
   若希望均匀随机查询，需要允许同一代表点承载多个查询（逐点键要加一个 K 维槽位），本次未做。
4. **验证集不构造占据目标**：每轮验证用官方 `data.val` 原样（与 P0 完全同口径），因此 `val_mIoU` 可
   直接与 P0 比较；占据 BCE 只在训练批上统计（`occ_bce_raw` 是训练期值，不是验证值）。若要在验证集上
   也报占据 BCE，需要给 val 也装数据包装器（会让验证变慢并引入历史 I/O），本次按「训练期附加任务」定位未做。
5. **未知占比的估计方式**：按射线样本统计（深层样本按固定步长降采样到 ≤5 万），不是逐体素去重后的精确比例
   （逐体素去重在 12000 点帧上单帧就要多花约 80 ms）。数值可作趋势参考，不是精确体素占比。
6. **`self` 组的正例定义**是「命中体素后 1–2 格且未被观测」。这正是 §3.4 允许的「同帧内按射线/视线遮挡
   近似构造未知体素」；它不是真值——若 `self` 与 `history` 同样有效，结论是「历史依赖可免」，反之不能
   声称 `self` 学到了真实补密度。
7. **`p0` 复用权重的 treatment 核对**：`--method p0` 默认只接受底座 `ptv3_base` 权重；复用历史 P0
   权重（`runs/continuous_r01/...`）时需显式 `--allow-foreign-weight`（脚本用 `P0_FOREIGN=1`），
   来源写进 `eval/summary.json` 的 `weight_treatment`/`weight_is_foreign`。

## 目录纪律

本目录之外没有任何写入；未做 git 提交；未启动训练（本机无 GPU/数据/pointcept）。`__pycache__` 是
`py_compile`/自检的副产物。
