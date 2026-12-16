# 整束 / 等点数均匀回波稀疏（`beam_sparsify`）

**只改数据侧的稀疏增强，不改网络、损失、优化、选模、评测口径。** 依据
`docs/EXPERIMENT_PROPOSALS.md` §3.4 第三行（“增强能否改善换雷达后的鲁棒性”：以 0.5 概率移除约
20% 训练回波，比较按扫描束整束移除与同帧等点数均匀移除，另报不移除的 P0；真线号从原始点读取，
只有角度时另记近似）与 §3.6 第 1 条（整网里也只以 0.5 概率做整束稀疏、保留其余原增强、
稀疏化以后再建立 5 cm 网格原点逆索引、推理不依赖线号）。训练/评测骨架与协议
**完全复用同组底座** `experiments/point/_ptv3_base/`（入口只 import 它的
`paths`/`pipeline`/`setup`/`checkpoint`/`record`，评测函数直接用它的 `evaluate.py`）。

## 1. 三组与直接对照

| 组 | treatment | 训练时改动 | 是否需要训练 |
|---|---|---|---|
| `p0` | 底座原版 / 项目自训 P0 | 无（原增强、不稀疏） | **否**：复用现有自训 P0（普通验证最佳 78.17、十组 TTA 80.62、117,155 次更新，见 `reproduction/ptv3/README.md`） |
| `beam` | `beam_sparsify_beam` | 0.5 概率按**扫描束整束**移除约 20% 回波 | 是（50 轮） |
| `uniform` | `beam_sparsify_uniform` | 0.5 概率随机移除**同帧等点数** | 是（50 轮） |

三组的模型初始权重、数据、增强、损失、优化器/LR、每轮验证选模、终评口径全部相同；
唯一差别是“训练时是否少看 20% 回波、以及按什么结构少看”。结论分工：

- `beam − p0` = 整束稀疏增强的净变化（换雷达鲁棒性的候选）；
- `beam − uniform` = **结构性**（按束、含跨环几何规律）相对同数量随机缺点的差异；
- `uniform − p0` = 纯粹“少看一些点”的一般正则化效应。
若 `uniform` 也涨、且 `beam ≈ uniform`，只能记为一般正则化，不能声称扫描结构有效。

## 2. 稀疏化插在哪里、为什么

**插入点：`dataset.get_data(index)` 的返回值处**（`augmentation.SparseReader` 覆盖实例的
`get_data`，与项目既有做法同一手法：`pointcloud_lab/train.py` 的
`dataset.get_data = PointMetadataReader(...)`、`pointcloud_lab/raw_cache.py::attach_raw_cache`）。
上游 `__getitem__` 随后照原样跑官方 transform 链，于是：

```
get_data(原始点 + 真实 ring)      ← 稀疏在这里发生（掩码 + 裁逐点字段）
   ↓
RandomRotate / RandomScale / RandomFlip / RandomJitter   ← 几何增强（在稀疏后）
   ↓
GridSample(grid_size=0.05)                               ← 5 cm 体素抽样
   ↓
Collect
   ↓
point_collate_fn（Mix3D p=0.8）                          ← 稀疏早已完成
```

理由（逐条对应“位置要求”）：

1. **必须在几何增强前**：线号来自原始点（`PointMetadataReader` 读 nuScenes `ring` 列），
   只有在原始点集上才能把“束”定义清楚；旋转/缩放/抖动之后看不出束的物理含义。
2. **必须随采样索引同步**：稀疏作用在原始点上，之后上游自己建立的 `index`/`inverse`/
   `grid_coord` 全部基于稀疏后的点集 —— **不存在过期索引**（这比“先体素化再去点”更安全，
   后者会让 `inverse` 指回被删掉的点）。
3. **保留点的“帧内原始点号”不重编**：掩码只做子集、原序保留，`sparse_origin_index`
   就是保留点在帧内的原始点号（严格递增）。该键被追加到训练 transform 的
   `GridSample`/`Collect` 的 `keys`（与 `pointcloud_lab/phase4_data.py::configure_phase4_data`
   给 `lab_ring` 加 keys 是同一机制），因此它按**同一采样索引**一起被抽样；Mix3D 在
   collate 内发生，两帧各自的原始点号在混批前就已固定、互不串号。
   `SparseView` 在 collate 之前把该键摘下并核对：严格递增、范围合法、长度等于增强后点数。
4. **必须在 Mix3D 之前**：Mix3D 把两帧拼成一个批，先混后删就无法保证“整束”属于哪一帧。
5. **失效即报错，不静默**：若上游 `__getitem__` 不走 `get_data`、或增强链把点号键丢掉，
   训练/评测会立刻 `RuntimeError`，而不是静默退化成“没稀疏”或“未同步”。

**不改变**：网络结构（无新参数）、损失、优化器、LR、增强概率、Mix3D、验证集（每轮普通验证
**不稀疏**，否则选模口径会被条件污染）、评测的片段累加/逆映射/分层逻辑。

## 3. RNG 与移除比例

- 种子：`28024989`（§2.1）。逐帧 RNG 由 `(seed, epoch, index, tag)` 派生，`numpy PCG64`；
  `tag` 三路独立，互不消耗：`coin=11`（该帧是否稀疏）、`beam=12`（整束前缀）、
  `uniform=13`（等点数随机点）。派生混合式与底座 `pipeline.sample_seed` 逐位相同（smoke 核对）。
- 稀疏判定与增强 RNG **分离**：稀疏用独立 `Generator`，不受 `isolated_seed` 内上游 transform
  消耗随机数顺序的影响，因此同一帧的稀疏结果只取决于 `(seed, epoch, index)`。
- 帧级概率 0.5：`coin < 0.5` 才稀疏，否则该帧完全不动（smoke 验证未命中帧一点不改）。
- 比例 0.2，**按线号分层**：
  - `beam`：随机束序，**按束上点数累加**，取前缀中使移除点数最接近 `0.2×N` 的那个前缀
    （并列取更少点）；所以移除的都是**整条束**，移除比≈0.2 但不是精确 0.2（受每束点数限制，
    smoke 实测 mean=0.2015、min=0.1752、max=0.2244）。
  - `uniform`：用**同一帧、同一 coin、同一移除点数**，从该帧点里无放回随机抽点。
    两组注入点数逐帧完全相同（smoke 断言），差别只剩“结构性”。
- 记录（每轮一行 `sparsity.jsonl`）：`points`、`removed_points`、`removed_fraction`、
  `sparse_frame_fraction`、`frame_removed_ratio{mean,min,p05,p50,p95,max}`、
  `frame_removed_ratio_hist`（0–0.40 分桶）、`whole_beams_removed{mean,min,max,p50}`、
  `beams_touched_mean`、`ring_sources`（raw/approx 帧数）、`origin_index_synced_frames`。
  注意两个比例的分母不同：`removed_fraction = removed_points / points` 是**全体帧**的注入量
  （约 0.5 × 0.2 ≈ 0.10）；`frame_removed_ratio` 只统计**被抽中稀疏的帧**（约 0.20）。

## 4. 线号：真实列优先，近似必须标记

- 读取方式以项目既有的 `pointcloud_lab/phase4_data.py::PointMetadataReader` 为准：
  `dataset.data_root/raw/<info["lidar_path"]>` 的 5 列 `<f4`，`NUSCENES.ring_column=4`、
  `NUSCENES.lidar_lines=32`（`pointcloud_lab/sensor_profile.py`）。协议 JSON 里的
  `sparsity.lidar_lines/ring_column` 与它逐项核对（不一致直接拒绝）。
- 该读取器同时校验：原始 ring 长度必须等于 `get_data` 的 `coord` 点数、ring 为
  `[0, 32)` 的整数；不满足就报错（不会猜列、不会错位对齐）。
- `ring_source=auto`（默认）：先读真实 ring；失败（缺 raw 文件、列数不符、ring 越界等）
  **记录失败原因**后逐帧退回近似：按俯仰角 `atan2(z, hypot(x,y))` 在本帧 `[min,max]` 内
  等宽分 32 带（相邻俯仰带），并写 `approx_ring=true`、`ring_source=approx`。
- `ring_source=raw`：只认真实列，读不到直接报错；`ring_source=approx`：强制近似。
- **近似不当真实束序**：`summary.json.sparsity.ring_sources` 与 `sparsity.jsonl` 逐轮给出
  raw/approx 帧数；若全部近似，结论只能写成“俯仰带稀疏”，不能写成“扫描束稀疏”。

## 5. 评测稀疏度与指标口径

`evaluate.py` 支持 `--sparsity 0|0.2|0.5|0.7 --sparsity-mode beam|uniform`，稀疏同样插在
`get_data`（体素化/分片/增强之前），因此片段 `index` 累加与 2.5 cm `inverse` 回原始点
完全沿用底座逻辑。条件是预先登记在协议 JSON 里的，临时加条件会被拒绝。

| 条件 | 含义 | 用途 |
|---|---|---|
| `clean`（`--sparsity 0`） | 正常全点 | 主结果；p0 直接复用底座 `evaluate.py` 的同口径数字 |
| `beam_0.2` / `uniform_0.2` | 训练见过的稀疏度 | 条件内表现 |
| `beam_0.5` / `uniform_0.5` | **未参与训练**的稀疏度 | 目标雷达零适配 |
| `beam_0.7` / `uniform_0.7` | 更极端零适配 | 退化速度对照 |

- 评测时 `--sparsity-prob`（默认取协议 `eval_prob=1.0`）对**全部 6019 帧**施加稀疏，
  使条件成为“每帧都稀疏”；训练期仍是 0.5 概率（见第 7 节偏差 1）。
- **只在保留点上算指标**：被移除的点既没有输入也没有预测，`support` 必然低于 clean，
  所以稀疏条件的 mIoU/mAcc/OA 不能与 clean 直接横比绝对点数，只作同权重跨条件差值。
  `summary.json.sparsity.stats` 给出每帧移除比、整束数、raw/approx 帧数以便核对注入量。
- 十组 TTA 口径不变（五尺度 0.9/0.95/1/1.05/1.1 × 原向/翻转）；稀疏在几何增强前施加，
  同一帧的稀疏点集对十个几何组一致。

## 6. 协议（与底座/§2 逐项一致，不得改）

| 项 | 值 |
|---|---|
| 模型/数据 | 官方 PTv3 base 配置（`paths.ptv3_config`）+ `paths.data_root`，单帧 XYZI，5 cm 训练网格 |
| 初始化 | 随机，不加载任何权重 |
| 周期 / batch / seed | 50 轮完整训练 / 单卡全局 12 / 28024989 |
| 优化 | AdamW，wd 0.005，AMP；OneCycleLR 以 50 轮总步数构建（pct_start 0.04、div 10、final 100、cos），block 0.0002，其余 0.002 |
| 损失 | 配置自带 `criteria`：CE(1.0) + Lovász(multiclass, 1.0)，`ignore_index=-1` |
| 增强 | 官方原样（z 旋转 ±π p=0.5、缩放 0.9–1.1、翻转 p=0.5、抖动 σ=0.005/clip=0.02、Mix3D p=0.8）+ 本组回波稀疏（在其之前） |
| 选模 | 每轮普通验证（`data.val` 采样口径）全场 mIoU 最高 → `model/model_best.pth` |
| 终评 | 6019 帧原始点、批量 1、单次恒等（`--tta 1`）为主，十组 TTA 另列 |
| 观察点 | 第 2/6/10/20/50 轮只作过程观察，**禁止提前结束** |

## 7. 命令（服务器，仓库根目录）

```bash
# 训练（beam / uniform 各一次；GPU 0/1 二选一，单卡即全局 batch 12）
bash experiments/point/beam_sparsify/run.sh train  beam    runs/beam_sparsify_beam_r01 0
bash experiments/point/beam_sparsify/run.sh train  uniform runs/beam_sparsify_uniform_r01 1

# 续训（同一 --out、同一 --method；意外中断后才用）
bash experiments/point/beam_sparsify/run.sh resume beam    runs/beam_sparsify_beam_r01 0

# 评测：clean + 0.2/0.5/0.7 × beam/uniform（每次约一次 6019 帧前向）
bash experiments/point/beam_sparsify/run.sh eval-grid runs/beam_sparsify_beam_r01    0 1
bash experiments/point/beam_sparsify/run.sh eval-grid runs/beam_sparsify_uniform_r01 1 1
# 单条件（例如十组 TTA 的 clean / 0.5 整束）
bash experiments/point/beam_sparsify/run.sh eval runs/beam_sparsify_beam_r01 0 10 0
bash experiments/point/beam_sparsify/run.sh eval runs/beam_sparsify_beam_r01 0 10 0.5 beam

# p0 对照：不训练，直接用底座评测同一权重/同口径
python experiments/point/_ptv3_base/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/_ptv3_base/configs/ptv3_50ep.json \
  --weight runs/ptv3_base_r01/model/model_best.pth --tta 1 --gpu 0 --out runs/ptv3_base_r01/eval

# 本机结构自检（纯 CPU）
python experiments/point/beam_sparsify/smoke.py
```

等价的直接命令（不经脚本）：

```bash
python experiments/point/beam_sparsify/train.py --paths configs/paths.local.json \
  --config experiments/point/beam_sparsify/configs/beam_50ep.json \
  --method beam --gpu 0 --out runs/beam_sparsify_beam_r01
python experiments/point/beam_sparsify/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/beam_sparsify/configs/beam_50ep.json \
  --weight runs/beam_sparsify_beam_r01/model/model_best.pth \
  --sparsity 0.2 --sparsity-mode beam --tta 1 --gpu 0 \
  --out runs/beam_sparsify_beam_r01/eval_beam_0.2
```

## 8. 产物

训练目录与底座一致（`epochs.csv`/`trajectory.jsonl`/`scene_confusion.npz`/`summary.json`/
`status.json`/`config.py`/`first_step.json`/`train.log`/`model/model_best.pth`，正常结束后删除
`model_resume.pth`），另加：

| 文件 | 内容 |
|---|---|
| `sparsity.jsonl` | 每轮一行：总点数、总移除点数、稀疏帧比例、每帧移除比分布（mean/min/p05/p50/p95/max + 直方图）、整束移除数分布、ring 来源计数、原点号同步帧数 |
| `summary.json.sparsity` | 方法/概率/比例/线号来源/插入点描述/RNG 派生方式/透传报告/全轮汇总（`over_all_epochs`）/每轮记录路径 |

评测目录：`summary.json`（总体、逐类 IoU/TP/FP/FN、距离与语义边界分层、场景矩阵、耗时、
峰值显存、`test_aug_count`、`sparsity` 条件与注入量）+ `eval_config.py`（含被扩展的
transform keys）+ `status.json`。目录按条件分（`eval_clean`、`eval_beam_0.2`…），不建
每 epoch/每 seed 子目录。

## 9. 本机已验证（Python 3.13.3 / torch 2.7.1+cpu / numpy 2.2.6，无 GPU、无数据、无上游 pointcept）

```text
$ python -m py_compile experiments/point/beam_sparsify/{augmentation,train,evaluate,smoke}.py
ok（4 个文件全部通过，无输出）

$ python experiments/point/beam_sparsify/smoke.py
整束/均匀回波稀疏自检（Python 3.13.3，numpy 2.2.6，CPU）
[ok] 协议与常量 — epochs=50 batch=12 seed=28024989 prob=0.5 ratio=0.2 lines=32 ring_column=4
[ok] RNG 派生与底座一致 — sample_seed 混合式与 _ptv3_base/pipeline.sample_seed 逐位相同
[ok] 整束抽样确定性 — 同 (seed, epoch, index) 逐位相同；不同 epoch 抽样不同
[ok] 移除比例≈20% 与帧级 0.5 概率 — 稀疏帧 64/120=0.533；每帧移除比 mean=0.2015 min=0.1752 max=0.2244
[ok] 束内一致性 — 整束组每个束的移除比例只有 0 或 1（无束内部分移除）
[ok] 均匀组等点数 — 逐帧与 beam 组点数完全相同；整束移除为 0 的帧占 1.00
[ok] 未抽中帧不改点 — 0.5 概率未命中的帧保留全部原始点
[ok] 近似线号（俯仰带） — bands=32/32，越界检查通过；缺真实 ring 时使用并写 approx_ring=true
[ok] get_data 插入 + 原点号透传 + pickle — 原始 1500 点 → 稀疏保留 1221 → 增强后 296 点；点号严格递增、与 coord 等长，pickle 往返后仍生效
[ok] 插入点/透传失效时显式报错 — 上游绕过 get_data、或增强链丢掉点号键，都直接抛错
[ok] 缺真实 ring 时 auto 回退 — ring_source=approx approx_ring=True raw_error=FileNotFoundError...
[ok] 批处理与每轮记录 — 统计键在 Mix3D 之前摘掉；每轮记录含总移除数/每帧移除比分布/整束数
[ok] 与底座 PairedCollator 组合 — 底座照原样拿到 mix_prob=0.8 的批；稀疏统计随后挂回批对象
自检通过：13 项（合成点云与替身，不代替真实训练/评测）
```

另已核对：`train.py --help` / `evaluate.py --help` 参数表完整（`--method beam|uniform`、
`--sparsity 0|0.2|0.5|0.7 --sparsity-mode beam|uniform`）。

还用替身数据集把**训练期阶段数据链**跑通了一次（`beam` 与 `uniform` 各 3 个 batch / 6 帧）：
`FakeDataset → get_data 覆盖 → 透传 keys → 底座 pipeline.PairedDataset + EpochSampler +
PairedCollator + SparseCollator → DataLoader → 每批统计累加 → 每轮记录`，
两组注入点数逐帧相同（`removed=1252/12000`，全体帧注入量 0.1043 = 0.5×0.2，被抽中帧约 0.20；
`ring_sources={'raw':6}`、`synced=6`；beam 组 `whole_beams_removed` mean 6.33、uniform 组为 0）。
该链路只证明**本目录与底座的拼接**成立，不证明上游 pointcept 的真实数据路径。
**以上都不是真实训练/评测证据**，不含任何 mIoU 数字。

## 10. 未验证 / 需服务器核对

1. **nuScenes 原文件里 ring 列是否可用**：本机没有数据。`PointMetadataReader` 假定
   `data_root/raw/<lidar_path>` 是 5 列 `<f4`（ring 在第 4 列）且点序与 `get_data` 的 `coord`
   一一对应；若服务器处理数据不是这个布局、或缺 `raw/`，`auto` 会逐帧退回俯仰带近似
   （`approx_ring=true`，见 `sparsity.jsonl.ring_sources`）。**先跑 1 个 epoch 看
   `ring_sources` 是否全是 `raw` 再决定是否采信“整束”结论。**
2. **稀疏在 pipeline 中的实际插入点**：本实现依赖“上游 `__getitem__` 通过 `self.get_data(idx)`
   取原始点”。若上游改成别的方法名/直接读缓存，`SparseView` 会立刻报错（不会静默）；
   但**该路径本身未在上游真实源码上核对**（本机无 pointcept）。
3. **上游 transform 对新增键的透传**：`sparse_origin_index` 依赖 `GridSample`/`Collect` 的
   `keys` 机制按同一采样索引抽样（项目已在 `configure_phase4_data` 用同一机制透传
   `lab_ring`，但那是 DITR 分支的配置）。若上游该版本 `keys` 语义不同，训练会在首步报
   “透传键丢失/长度不一致”——此时只能显式关闭 `sparsity.passthrough_origin_index`，
   并接受“只按原始点号抽样、不再逐点透传”的弱化版本（须在记录里注明）。
4. **worker 序列化**：`get_data` 覆盖后的数据集要经 `spawn` 送进 16 个 worker。smoke 只用
   替身做了 `pickle` 往返；真实 `NuScenesDataset`（含 `data_list`、compose transform）的
   可 pickle 性与 `PointMetadataReader(dataset, ...)` 的 `partial(type(dataset).get_data, ...)`
   在 spawn 下的行为需服务器确认（项目其它入口用过同类 reader，但仍属未在本组验证）。
5. **每帧耗时/显存/吞吐**：5 cm 网格下点数约降 20%，显存与每轮耗时可能略降；未实测。
   方案预算按 §3.4 的 18.47 卡时/50 轮 + 6.88 卡时终评，本组未复核；每个稀疏条件评测
   各约一次 6019 帧前向（7 个条件 ≈ 7 次终评开销）。
6. **原始 ring 的读取成本**：每帧多一次 raw `.bin` 读（未做缓存）。若 I/O 成为瓶颈，应先用
   `pointcloud_lab/raw_cache.py` 建解码缓存再跑，而不是改稀疏逻辑。
7. **P0 数字**：78.17 / 80.62 是项目历史自训，不是本组实跑；本组 beam/uniform 与 P0 的差值
   也只能在服务器跑完后才成立。
8. **稀疏条件的评测点集**：只在保留点上算指标（`support` 低于 clean）。若审稿要求“同一原始点
   集上比较”，需要一个额外的“移除点用最近邻/零填充”的补充口径，本版**未实现**。
9. **近似线号的物理含义**：俯仰带等宽分带与真实 32 线的角间隔（nuScenes 约 0.4°–1.6° 不等）
   不一致，只能当“相邻俯仰带少看”近似；用它做的整束结论不得写成真实束序结论。
10. **十组 TTA 与稀疏的交互**：稀疏在几何增强前施加，十组共用同一稀疏点集；但 5 cm 训练网格
    与 2.5 cm 评测预采样的相互影响未实测。

## 11. 需确认的偏差（请确认后再实跑）

1. **评测的逐帧概率**：训练 0.5 概率稀疏，评测用 `eval_prob=1.0`（每帧都稀疏），以便把
   “稀疏点条件”定义清楚。若要严格复现训练期分布（一半帧干净），用
   `--sparsity-prob 0.5`；两者结论口径不同，必须在记录里写明用哪个。
2. **“整束”取随机束序前缀**（每轮每帧随机挑约 20% 的束），不是“连续的相邻束带”。
   后者更像“雷达线数变少”，但会与俯仰位置强相关；本版选了更接近“随机丢束”的设定。
   若要连续束带，需另加一个 `beam_band` 模式并重跑。
3. **uniform 组沿用 beam 组的帧级移除点数**（同帧等点数），以保证两组唯一差别是结构；
   若希望 uniform 独立抽样点数（可能略偏 20%），需明确说明并改一行代码。
4. **validation 不稀疏**：每轮普通验证保持 clean 口径（选模与 P0 可比）。若要“按稀疏验证选模”，
   属于另一个研究问题，本版未做。
5. **treatment 命名**：权重里写 `beam_sparsify_beam` / `beam_sparsify_uniform`（便于区分两组）；
   因此**不能用底座 `evaluate.py` 评本组权重**（底座要求 `treatment=ptv3_base`）。
   clean 条件的 p0 对照仍用底座自己的权重与入口。
6. **不建新网络、不新增参数**：`augmentation.py` 只做数据侧；若后续把它并入 §3.6 整网，
   稀疏仍应留在 `get_data` 这一层（§3.6 第 1 条的“稀疏化以后再建立 5 cm 网格原点逆索引”）。
