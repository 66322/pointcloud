# 扫描稀疏与三维近邻（`scan_neighborhood`）

按 `docs/EXPERIMENT_PROPOSALS.md` §3.4 第二行（"扫描稀疏和三维近邻跨物体"）实现的四格：**保留原 PTv3
的输入、五阶段尺度、通道、解码器、损失、优化器与增强，只在 32 维首阶段编码完成后、第一次池化前**
加一层邻域残差，用 2×2 对照比较「三维欧氏邻接 vs 传感器方向夹角邻接」×「常规残差 vs 均值/细节分路」。
直接对照是 P0（[`reproduction/ptv3/README.md`](../../../../reproduction/ptv3/README.md)），训练/评测入口
共用同组底座 [`_ptv3_base`](../_ptv3_base/README.md)。**p0 直接复用既有自训 P0，不训练。**

## 研究问题

1. **邻接按什么找邻居更合适？** 5 cm 网格上，同一物体的点在三维欧氏空间里近；但 32 线旋转扫描的
   稀疏方向沿"回波方向"成扇面。方案要求分别用欧氏距离与传感器方向夹角排序取邻域，比较哪种邻接
   更贴合物体的真实表面（判别证据：孤点率、跨真值类别边比例、薄结构 IoU）。
2. **邻域均值该怎么用于中心点？** 常规残差直接把"邻域均值"和"中心"两支合并（`e0`/`s0`）；分路调节
   让第二支只看"中心 − 邻域均值"（`e1`/`s1`），检验"均值表示共同语义、残差表示细节"的分工是否有效。
3. 四格 × P0 给出三个可加性效应量：邻域方向偏好、分路调节、交互。

| 邻接 | 常规残差 | 分路调节 |
|---|---|---|
| 三维欧氏距离优先（`euclid`） | `e0` | `e1` |
| 回波方向角距优先（`direction`） | `s0` | `s1` |

## 机制（文字图）

```
输入 单帧 XYZI（5 cm 网格）→ embedding(C=32) → 序列化
  └─ enc0：2×[ 原 PTv3 块 ]（32 维，不动）
       ↓   ★ 唯一插入位置：32 维首阶段编码完成后、第一次池化前（f66d1da: backbone.enc.enc1.down）
       │   h = 当前 32 维特征（中心点）
       │   u = 有效邻居特征均值（邻域由数据侧原始坐标预先给出，最多 8 个；无邻居时 u = h）
       │   a = GELU_u(W u)       b = GELU_c(W (h 或 h−u))     ← 组内共享同一个 W；非线性各自独立
       │   feat = h + mask · W_out [a ‖ b]（64→32，零初始化；mask = 有邻居）
       ↓
  ─ enc1.down：原 SerializedPooling(32→64) 照原样执行（第一个池化没有被替换）
    enc1..enc4 → 原 4 级解码 → 线性头 64→16
```

- **容量匹配（按方案 §3.4 原文）**：原文要求"**同一 32 维投影作用于中心与邻域均值**，再比较独立非线性
  调节均值与中心残差"。因此同一格内 `u` 与中心输入（`h` 或 `h−u`）经过的是**同一个 `32→32` Linear
  实例**（四格各自一套，格与格之间不共享）；随后合并前的非线性保持**各自独立**（两个不同 `nn.GELU`
  实例，无参数）；拼接 64 维经 `64→32` 线性加回 `h`，最后一层权重与偏置零初始化（训练第 0 步残差
  恒为 0，与未安装完全相同）。**不是**把两种输入拼接后只接一个线性映射；"分路"只改中心输入
  （`h` → `h−u`），不改参数形状。
- 无邻居的点残差恰为 0（保留原特征）；邻域只有自身时 `u=h`（本实现中"无邻居"与"邻域只有自身"
  是同一情形，方案要求保留原特征，故按 mask 屏蔽）。
- `mask` 让"残差 = 0"与"梯度 = 0"同时成立，避免无邻居点在训练中被额外拉走。
- 邻接方式只影响数据侧邻居表，**四格参数量与实际前向完全一致**（本机实测各 3136 参数）。

## 邻接规则（同帧内，方案 §3.4 第二行）

| 项 | 值 |
|---|---|
| 同帧 | 在网格采样之后、**Mix3D 之前**按帧建图（Mix3D 只合并 offset，不改点序） |
| 坐标 | **未做增强的传感器坐标**（`get_data` 时快照 `scan_raw_xyz`，随 GridSample 与点同步采样） |
| 排除自身 | 候选对为 `i<j`，不含 `(i,i)` |
| 距离上限 | 三维距离 ≤ 1.0 m |
| 量程差 | `\|‖x_j‖ − ‖x_i‖\| ≤ 0.30 + 0.02 × ‖x_i‖`（中心点量程） |
| 最多 8 点 | `euclid` 按（距离，帧内原始点号）升序；`direction` 按（单位方向夹角，距离，点号）升序 |
| 原点 | 传感器原点（‖x‖≈0）上的点方向未定义：既不作为中心也不作为邻居 |
| 方向来源 | `coord / ‖coord‖`；上游 `NuScenesDataset.get_data` 把 N×5 `.bin` 的第 5 列 ring 丢掉，故**是方向近似，不能声称真实束序** |

"在混合场景前建邻接"的落地方式：`ScanDataset` 对每个样本（一帧）建图 → `ScanCollator` 在 collate 时把
每帧的局部邻居号加上批内起始偏移（`join_neighbors`）→ 批内全局行号。因此**训练期不需要 Mix3D 之后
再推断帧号**；上游 f66d1da 的 `point_collate_fn` 里 Mix3D 只做
`unmix3d_offset=offset.clone(); offset=cat([offset[1:-1:2], offset[-1:]])`，不改变点序。评测侧片段自带
`scan_raw_xyz`，每帧按 2.5 cm 代表点建一次图，再按片段 `index` 限制到片段内（一个片段一次前向，
看不到其它片段/增强组的点，与训练"按帧建图"语义一致）。

## 与 P0 的具体差异（逐条）

| # | 位置 | P0（原版 PTv3 base） | 本组 |
|---|---|---|---|
| 1 | 32 维首阶段编码后、第一次池化前 | 无 | 四格之一：邻域均值调节中心特征（零初始化残差） |
| 2 | `enc1.down` 第一次池化 | 原 `SerializedPooling(32→64)` | **原样执行**，只是前面多一步邻域残差 |
| 3 | 其余编码块、四阶段池化、解码、线性头 | 原版 | **完全相同** |
| 4 | 输入/增强/损失/优化器/调度/选模/评测 | 原版 | **完全相同**（来自底座，未改） |
| 5 | 初始化 | 随机 | 随机（**不加载 P0 权重**；结构不同，strict 载入会报错） |
| 6 | 数据侧 | `GridSample`/`Collect` 原 keys | 只**追加** `scan_raw_xyz`/`scan_raw_index` 两个键（不重写任何变换） |
| 7 | 学习率分组 | block 组 0.0002 / 其余 0.002 | 新增邻域投影参数名不含 `block` → **0.002** 组 |
| 8 | 记录 | 底座每轮字段 | 另加 `summary.json.mechanism`（邻接/合并/插入模块路径/参数量/规则）；评测另加邻接统计与误报 |

## 参数量

四格每格固定 **3136** 参数：组内共享的 `32→32` 投影（32×32+32 = 1056）+ 合并后的 `64→32`
（64×32+32 = 2080）= **3136**；两支非线性是两个 `nn.GELU` 实例（无参数）。四格之差只来自邻接方式
（无参数）与中心输入（`h` / `h−u`，无参数）。整网 = P0 总参数 **+3136**。
安装后 `train.py` 打印 `参数量：P0 总 X → 本组总 X+3136`，评测 `summary.json.mechanism.capacity.params`
记录同一值（本机 smoke 实测每格 3136）。

## 效应量（四格跑完用 `evaluate.py --compare-runs` 算）

主指标为全场 mIoU（6019 帧原始点，单次恒等 `test_aug_count=1`），同一套公式也用于各项次要指标：

| 效应量 | 定义 |
|---|---|
| 邻域方向偏好 | `[(S0−E0)+(S1−E1)]/2` |
| 分路调节 | `[(E1−E0)+(S1−S0)]/2` |
| 交互 | `(S1−S0)−(E1−E0)` |

次要指标：行人/自行车/交通锥 IoU 宏均值、20–40 m 与 ≥40 m 分层、原点语义边界 mIoU、
植被→摩托车误报、背景→小目标误报（背景=可行驶面/其它平面/人行道/地形，小目标=行人/自行车/
交通锥/摩托车，来自混淆矩阵）、邻接跨真值类别边比例与孤点率（按帧从原始坐标与真值算）。

## 协议（严格，不得改）

| 项 | 值 | 出处 |
|---|---|---|
| 模型/数据 | 官方 PTv3 base 配置（`paths.ptv3_config`）+ 本目录的邻域残差；数据 `paths["data_root"]` | 方案 §2.1、§3.4 |
| 初始化 | 随机，不加载任何权重 | 方案 §2.1 |
| 周期 / batch / seed | 50 轮 / 单卡全局 12 / 28024989 | 方案 §2.1 |
| 优化器 | AdamW，weight_decay 0.005，AMP 开 | 方案 §2.2；作者配置 |
| 损失 | 配置自带 CrossEntropyLoss(1.0) + LovaszLoss(multiclass, 1.0)，ignore −1 | 方案 §2.2；代码不另拼损失 |
| LR | OneCycleLR 以 50 轮总步数构建：`pct_start=0.04`、`div=10`、`final=100`、cosine；block 组 0.0002，其余 0.002（含新增层） | 方案 §2.2 |
| 增强 | 官方 base 配置原样（z 旋转 ±π p=0.5、缩放 0.9–1.1、翻转 p=0.5、抖动 σ=0.005/clip=0.02、Mix3D 0.8） | 方案 §2.2 |
| 验证 | 每轮普通验证（官方 `data.val` 口径），按全场 mIoU 选最佳 → `model/model_best.pth` | 方案 §2.2、§10.2 |
| 评测 | 6019 帧原始点，批量 1，单次恒等（`test_aug_count=1`）为默认，另提供十组 TTA | 方案 §2.2、§10.2 |
| 短训 | 禁止；第 2/6/10/20/50 轮只作过程观察 | 方案 §10.2；AGENTS §3 |

`configs/scan_50ep.json` 的 `protocol` 段与底座 `paths.py` 常量逐项一致（`smoke.py` 与 `--self-check`
都会核对），四格与邻接参数在 `mechanism` 段。改协议必须两边同时改，否则拒绝训练。

## 代码分工：哪些来自底座，哪些是本组新增

| 文件 | 来源 | 说明 |
|---|---|---|
| `model.py` | **本组新增** | 邻接构建/统计、数据侧接线（`RawScanFields`/`register_scan_keys`/`ScanDataset`/`ScanCollator`）、四格模块、`install_scan` |
| `train.py` | **复制底座 `train.py` 骨架并替换三处** | 数据/增强/优化器/调度/AMP/每轮验证/选模/断点/首步校验/轨迹/summary 全部照抄；改动=数据侧接线 + `ScanDataset`/`ScanCollator` + `install_scan` + 机制字段 |
| `evaluate.py` | **复制底座 `evaluate.py` 评测循环 + 复用底座指标函数** | `apply_test_augments`/`strata_masks`/`accumulate_strata`/`iter` 口径全部 import 复用；自己写的是片段邻接注入、邻接统计、误报与效应量；另含训练用的 `validation_miou` |
| `smoke.py` | **本组新增** | 纯 CPU 合成点：邻接规则与暴力参考逐位一致、零初始化、四格容量、安装、数据侧接线、帧级回填 |
| `configs/scan_50ep.json` | 协议照抄底座 + 四格/邻接段 | `protocol` 与底座 `ptv3_50ep.json` 同值 |
| `paths/pipeline/setup/checkpoint/record` | **直接 import 底座** | 不改一行 |
| `run.sh` | 仿 `scripts/run_ptv3_base.sh` | smoke / check / train / resume / eval / effects |

## 命令（服务器，仓库根目录）

```bash
# 纯 CPU 冒烟（本机可跑；不读数据、不训练、不产生科研结论）
python experiments/point/scan_neighborhood/smoke.py
python -m experiments.point.scan_neighborhood.train --self-check

# 四格训练（每格一条命令；GPU 0/1 二选一，单卡即全局 batch 12）
for m in e0 e1 s0 s1; do
  python experiments/point/scan_neighborhood/train.py --paths configs/paths.local.json \
    --config experiments/point/scan_neighborhood/configs/scan_50ep.json \
    --method $m --gpu 0 --out runs/scan_neighborhood_${m}_r01
done

# 续训（同一 --out、同一 --method；意外中断后才用）
python experiments/point/scan_neighborhood/train.py --paths configs/paths.local.json \
  --config experiments/point/scan_neighborhood/configs/scan_50ep.json \
  --method e0 --gpu 0 --out runs/scan_neighborhood_e0_r01 --resume

# 评测（单次恒等，6019 帧原始点；读 model_best.pth）
python experiments/point/scan_neighborhood/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/scan_neighborhood/configs/scan_50ep.json --method e0 \
  --weight runs/scan_neighborhood_e0_r01/model/model_best.pth --tta 1 --gpu 0 \
  --out runs/scan_neighborhood_e0_r01/eval

# 十组 TTA（五尺度 0.9/0.95/1/1.05/1.1 × 原向/翻转，与单次对比）
python experiments/point/scan_neighborhood/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/scan_neighborhood/configs/scan_50ep.json --method e0 \
  --weight runs/scan_neighborhood_e0_r01/model/model_best.pth --tta 10 --gpu 0 \
  --out runs/scan_neighborhood_e0_r01/eval_tta10 \
  --compare-to runs/scan_neighborhood_e0_r01/eval/summary.json

# 四格效应量（只读四份 eval summary，不读数据/不训练）
python experiments/point/scan_neighborhood/evaluate.py --out runs/scan_neighborhood_effects \
  --compare-runs e0=runs/scan_neighborhood_e0_r01/eval/summary.json,\
e1=runs/scan_neighborhood_e1_r01/eval/summary.json,\
s0=runs/scan_neighborhood_s0_r01/eval/summary.json,\
s1=runs/scan_neighborhood_s1_r01/eval/summary.json

# 等价入口脚本（会先 cd 到仓库根目录）
bash experiments/point/scan_neighborhood/run.sh smoke
bash experiments/point/scan_neighborhood/run.sh train   runs/scan_neighborhood_e0_r01 e0 0
bash experiments/point/scan_neighborhood/run.sh eval    runs/scan_neighborhood_e0_r01 e0 0 1
bash experiments/point/scan_neighborhood/run.sh effects runs/scan_neighborhood_effects \
  runs/scan_neighborhood_e0_r01/eval/summary.json runs/scan_neighborhood_e1_r01/eval/summary.json \
  runs/scan_neighborhood_s0_r01/eval/summary.json runs/scan_neighborhood_s1_r01/eval/summary.json
```

`configs/paths.local.json` 需要 `ditr_root`/`data_root`（与底座相同，可选 `ptv3_config`/`hf_cache`/`info`/
`nuscenes_samples`），见 [`_ptv3_base` README](../_ptv3_base/README.md)。本组额外**需要 scipy**
（`scipy.spatial.cKDTree`）：点数 > 2048 且没有 scipy 时训练/评测直接报错退出，不静默改用 O(N²)。

## 产物与记录

底座的全部产物不变（`epochs.csv`、`trajectory.jsonl`、`scene_confusion.npz`、`summary.json`、
`status.json`、`config.py`、`first_step.json`、`train.log`、`model/model_best.pth`；正常结束后删除
`model_resume.pth`）。本组另加：

| 文件 / 字段 | 内容 |
|---|---|
| `summary.json.method` / `.treatment` | `e0|e1|s0|s1` 与 `scan_neighborhood_<method>`（评测按它核对权重来源） |
| `summary.json.mechanism` | 邻接方式、合并方式、容量（各支形状/参数量）、邻接规则、插入模块路径与类型、池化 in/out 通道 |
| `summary.json.data_keys` | train/val 的 keys 登记命中数（GridSample/Voxelize/Collect） |
| `summary.json.params_baseline_total` / `.params_total` / `.params_new` | P0 总参数、本组总参数、新增 3136 |
| `first_step.json.neighbor_points/columns` | 首步批内邻居表形状（点数与列数=8） |
| `eval/summary.json.neighborhood` | 邻接统计：总表 + 距离带 `[0,20)/[20,40)/[40,∞)` 的孤点率、邻居数、跨真值类别边比例 |
| `eval/summary.json.small_target_macro` | 行人/自行车/交通锥 IoU 宏均值 |
| `eval/summary.json.false_positive` | 植被→摩托车、背景→小目标误报（计数、每万点率、占小目标 FP 比例） |
| `eval/summary.json.neighbor_rules` / `.neighbor_source` | 邻接规则与坐标来源（方向近似声明） |
| `effect_sizes.json` | 四格效应量：`values`（四格各指标）+ `effects`（方向偏好/分路/交互） |

`epochs.csv` 字段与底座完全一致（不往里塞新列，避免破坏 base 记录口径）；机制/邻接字段单独成字段或文件。

## 本机已验证（Python 3.13.3 / torch 2.7.1+cpu / numpy 2.2.6 / scipy 1.15.3，无 GPU / 无数据）

```text
$ python -m py_compile experiments/point/scan_neighborhood/{model,train,evaluate,smoke}.py
ok（4 个文件全部通过，exit code 0）

$ python experiments/point/scan_neighborhood/smoke.py
扫描近邻冒烟（Python 3.13.3，torch 2.7.1+cpu，CPU）
[ok] 协议常量与 configs/scan_50ep.json 一致 — epochs=50 batch=12 seed=28024989 lr=0.002/0.0002 wd=0.005 frames=6019
[ok] 四格登记（邻接×合并）与方案表格一致 — {'e0': ('euclid','residual'), …}；改坏后拒绝运行
[ok] 邻接实现与逐点暴力参考逐位一致 — 80 点；euclid 与 direction 两种排序
[ok] 规则逐条 — 排除自身；1 m 距离上限；量程差 0.30+0.02×中心量程；8 点上限；欧氏/方向/点号排序；原点不参与
[ok] 同帧限制 — 两帧各自建图后邻居号只落在本帧；collate 偏移后仍不跨帧
[ok] 零初始化 = 原特征 — 四格最后一层零初始化；无邻居点残差恰为 0
[ok] 四格容量/共享投影/独立非线性/公式 — 参数量各 3136；同一格内 u 与 h(−u) 共用同一个 Linear 实例（两支梯度都落在它上面）；两支 GELU 是不同实例；常规用 h、分路用 h−u，逐位一致
[ok] 局部邻居号 → 批内全局号 — 第二帧 +2；越界邻居号报错
[ok] 邻接统计 — 2 点互邻 ⇒ 跨类边 100%；无邻居 ⇒ 孤点率 100%
[ok] install_scan — 包住 backbone.enc.1.0；零初始化=未安装；重复安装/缺 enc/通道不符/缺 PointModule 均报错
[ok] 数据侧接线 — register_scan_keys 只扩 GridSample/Collect keys（train 1/1、test 2/0）；ScanDataset 输出邻居表并弹出原始字段
[ok] 评测帧级回填/片段限制 — 4 个代表点由两个片段回填；跨片段邻居被置 -1；缺口报错
[ok] treatment 命名 — scan_neighborhood_e0 … scan_neighborhood_s1
[ok] 端到端接线 — 两帧样本 → ScanDataset 建图 → collate 加偏移 → 安装后的池化前前向；邻居号 [0,0]=1、[2,0]=3，输出与手写期望逐位一致
冒烟通过：14 项（纯 CPU 合成点，不读真实数据、不训练、不产生科研结论）

$ python -m experiments.point.scan_neighborhood.train --self-check
扫描近邻入口自检（…，CPU）
[ok] 协议常量与 _ptv3_base/paths.py 一致 — epochs=50 batch=12 seed=28024989 lr=0.002/0.0002 wd=0.005 frames=6019
[ok] 四格登记 — 邻接×合并={…}；通道=32；规则 半径=1.0 m 最多=8 点 量程差≤0.3+0.02×中心量程
[ok] 安装位置 — 32 维首阶段编码完成后、第一次池化前；最后一层零初始化
自检通过：3 项（只做协议/四格登记核对，不代替真实训练；邻接规则见 smoke.py）
```

另有本机一次性核对（不写进产物、不代替真实训练）：

- **上游源码核对**：本机有 DITR f66d1da 的 pointcept 检出
  （`github_pointcloud/ditr_f66d1da_cpu_contract`），据此确认：`self.enc.add(module=enc, name=f"enc{s}")`、
  stage≥1 的第一个子模块是 `SerializedPooling`（`name="down"`，`enc1.down` = 32→64）；`GridSample` 在
  训练模式按 `data_dict[key][idx_unique]` 同步采样 `keys`、测试模式按 `data_dict[key][idx_part]` 采样；
  `point_collate_fn` 的 Mix3D 只合并 `offset`、不改点序；`NuScenesDataset.get_data` 只取 `.bin` 前 3 列、
  第 5 列 ring 被丢掉。
- **数据侧接线的 pickle 通路**：`RawScanFields.install`（实例方法替换 `dataset.get_data`）经
  `pickle.dumps/loads` 往返后，`ScanDataset` 仍能取到未增强坐标并产出邻居表（`spawn` worker 需要它）。
- **效应量公式**：用四份合成 summary（mIoU 70.0/70.2/70.4/70.7）跑 `--compare-runs`，得到
  方向偏好 +0.450、分路调节 +0.250、交互 +0.100，与手算一致；该合成数只验证公式，不作科研结果。

## 未验证 / 需服务器核对（逐条）

1. **代表点追踪方式**：本实现假设服务器 checkout 与 f66d1da 相同，即 `GridSample` 按登记的 `keys`
   同步采样 `scan_raw_xyz`/`scan_raw_index`、`Collect` 按 `keys` 收集。若服务器的训练/验证/测试变换链
   与 f66d1da 不同（键名、是否含 `Collect`、`GridSample` 是否先于增强），字段可能缺失或错位；入口在
   读不到字段时会**明确报错**（不静默补零），`summary.json.data_keys` 记录实际命中数供核对。
2. **上游首个池化的实际对象**：本机按 f66d1da 源码确认是 `enc1.down`；服务器若使用别的 PTv3 版本
   （例如 `enc0` 末尾带池化、或池化命名不同），`install_scan` 会按类名 `SerializedPooling` 找**第一个**
   池化并核对 `in_channels=32/out_channels=64`，不符即报错；实际包装路径写进 `mechanism.insertion`。
3. **Mix3D 后帧号来源**：本实现**不需要**它——邻接在 collate 前按帧建立，collate 时把局部邻居号加批内
   起始偏移；该做法依赖"Mix3D 不改变点序/点数"（f66d1da 的 `point_collate_fn` 只合并 offset）。若服务器
   的 Mix3D 版本还旋转/平移/重排点，邻居号会错位：本组在扫描模块里核对邻居表行数 = 当前特征点数、
   列数 = 8，不满足即报错，但**不核对点序**（无法在模型内验证）。
4. **显存与耗时**：邻接构建在 CPU/DataLoader worker 内完成（cKDTree 建树 + 成对过滤 + 排序），
   单帧成本随 5 cm 代表点数与 1 m 内点数增长；评测每帧建一张帧级图（十组 TTA 共用），
   训练每步 12 帧在 16 workers 内并行。H100 上的每轮耗时、CPU 内存峰值、worker 是否成为瓶颈**全部未测**，
   方案预算（50 轮 ≈18.47 卡时）未计入这项开销。本机在 40k 点**合成**帧上测得 `euclid` 0.26 s /
   `direction` 0.34 s（CPU 单线程），只作量级参考，真实 nuScenes 5 cm 密度未测。另外扫描模块的
   `feat[邻居]` 会临时物化 `(N, 8, 32)` 张量（AMP 下 fp16 约 N×512 B），批内点数大时的显存峰值未测。
   若首轮明显变慢，需决定是否放宽为 KD 近邻近似（见「需要决策的偏差」1）。
5. **scipy 依赖**：本机有 scipy 1.15.3；服务器需确认 `scipy.spatial.cKDTree` 可用。缺失且点数 > 2048 时
   入口直接报错退出（不静默降级）。
6. **测试模式片段结构**：本实现不假设"一组增强 = 一个片段"，按"一个片段一次前向"处理，把
   `fragments_per_frame` 与 `aug_groups` 都写进 summary（`fragment_group_ratio_verified`）。
   f66d1da 的 test `GridSample` 会在同一 5 cm 体素内给出多个分片；实际是 1 段还是多段、片段 `index`
   是否恰好覆盖每个 2.5 cm 代表点一次，需在服务器核对（不覆盖时帧级回填直接报错）。
7. **上游 `Point` 是否保留未知键**：本组把邻居表放进批（`Point` 是 dict 子类，正常应带到编码器）；若某版本
   `Point` 过滤未知键，`install_scan` 注册的 forward pre-hook 会用同一批的邻居表兜底（点序在编码器内保持），
   但这条兜底路径未在真实上游前向里验证过。
8. **AMP/fp16 数值**：GELU/线性与邻居 gather、均值在 autocast 下的数值稳定性未验证；最后一层零初始化
   在 fp16 下仍严格为 0。
9. **学习率分组实际结果**：本机只核对参数名不含 `block`（归 0.002 组）；底座 `setup.enforce_optimizer`
   假定 `param_dicts` 只有 `keyword="block"` 一组，与上游 `build_optimizer` 的对应关系未在服务器核对
   （与底座 README 未验证第 6 条同一问题）。
10. **真实数值**：四格训练曲线、选模轮次、6019 帧指标、效应量、邻接统计、误报计数全部未验证
    （本机无数据/GPU）。P0 的 78.17/80.62 是历史自训值，不是本入口复跑值。

## 需要决策的偏差（请确认后再实跑）

1. **邻接构建放在 DataLoader（训练）而不是模型内**：这样"混合前建图"是字面实现、且不必在每步前向里
   做 CPU/GPU 近邻搜索；代价是每帧邻居表占 `8×4 B/点` 的批内张量，并把 CPU 成本放进 worker。
   若希望改成模型内按 `offset` 建图（每步都算），需要重写 `ScanDataset`/`ScanCollator`。
2. **方向用 `coord/‖coord‖`（方向近似）**：上游读盘丢弃 ring，无法取真实束序。若希望改用真实 ring 或
   仰角分带（例如 `atan2(z, r)` 量化到 32 带），需要数据侧先保留 ring，属另一套改动。
3. **"分路"格的中心输入用 `h−u`**：方案原文"独立非线性调节均值与中心残差"，本实现取"中心减均值"
   （`h−u`）作中心输入（共享投影不变）。若希望改为"只调节均值"（中心输入仍用 `h`、另加一支处理 `u`），
   需改 `ScanNeighborhood.forward` 的输入并重报参数量。
4. **无邻居与"邻域只有自身"合并处理**：方案两句要求在本实现中对应同一情形（排除自身后邻域为空 ⇒
   `u=h`，且残差被 mask 置零）。若要求"邻域只有自身"时仍让两支算一次（不屏蔽），需改 mask 语义。
5. **评测用帧级图限制到片段**：一个片段看不到其它片段的点，故把帧级图按片段 `index` 截断；若上游实际是
   "一个增强组只产出一个片段"，该截断等价于整帧图；若希望每个片段独立建图（重复建图，十组 TTA 成本 ×10），
   可改 `_main`。
6. **误报类别对事先固定**：背景 4 类、小目标 4 类写在配置 `evaluation` 段（与方案"植被→摩托车、
   背景→小目标"一致），不按验证集动态挖例。若希望换类别对，改配置即可。

## 结论范围

- 本目录只交付**代码与记录通路**；没有任何真实训练/评测数值，不构成科研结论。
- 按方案 §3.4 判读：主看全场 mIoU 与预登记的分层/误报/邻接统计；E/S 两列的差异只有在四格都完成
  50 轮后才能解释，短训（第 2/6/10 轮）只作过程观察，不得用于排名或提前淘汰。
- 方向邻接是**方向近似**，不能据此声称"真实扫描束序"有效；若将来要回答束序问题，必须先拿到真实 ring。
