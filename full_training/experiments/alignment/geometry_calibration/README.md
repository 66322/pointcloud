# 跨模态几何标定：五项无需训练的几何研究（geometry calibration）

## 为什么做

论文主线是"点云为主、图像为辅"，而图像只以**像素**形式参与：每个点先被外参投影到某台相机的像素上，
再取那块图像特征。这个等式有三类现实破坏：

1. **标定偏航**：外参微小角度误差 → 整幅图横向错位；
2. **平移**：外参横向位移 → 近处错得多、远处错得少，且**看起来像偏航**；
3. **遮挡 / 时差 / 多相机重叠**：点投影落在图像上，但那个像素看到的不是这个点。

本目录把这五件事拆成五个**纯几何**研究（§5.1），全部不需要训练、不需要 GPU、
不输出任何语义 mIoU，只回答"几何上错多少、哪种估计/代理更稳、什么时候该放弃修正"。

上游依据：`docs/EXPERIMENT_PROPOSALS.md` §5.1（全部参数原文）、§10.1 / §10.3（记录字段与固定分母口径）。

## 研究问题与五项研究

固定设置：nuScenes-lidarseg **完整 val 6019 个 keyframe、六路相机、批量 1**，逐帧逐相机独立处理。
估计器**只看到扰动后的标定与图像边缘**；注入角、真实扰动、真值类别、评测结果在结构上不进估计器
（`yaw.estimate_camera` / `translation.estimate_camera` 的签名里没有这些参数，`smoke.py` 会断言）。

| 研究 | 原始对照 | 候选方法 | 报告 |
|---|---|---|---|
| `yaw` | 保留给定标定 | 边缘拟合后**总是**修正；或**留出核对**后才修正 | 正常误修率（应为 0 修正）、±1°/±3° 残余角、像素中位数/P90、回退率、接受率 |
| `translation` | 输入横移 ±0.20 m 不修正 | 仅旋转模型（只纠偏航）；偏航×横移联合（沿相机 x 轴 −0.30~+0.30，步长 0.025 m） | 近/中/远横向重投影残差，**旋转模型对平移的误补偿** |
| `visibility` | 正深度、在图内 | 像素最近点、3×3 深度竞争、软置信度（`0.30 m + 0.01·z`） | 保留率、近远冲突率、固定覆盖率下的差异 |
| `timesync` | 按同一时刻外参投影 | 自车运动补偿（相邻关键帧位姿外推） | 静态/动态分开；缺轨迹的点另列 |
| `multicam` | 最后有效 / 中心 / 均值 | 视角夹角 + 邻域深度支持 | 只在原始重叠区；相机身份切换次数、各类样本数 |

### 1. `yaw`（整幅偏航）算法

1. 灰度图 Canny 50/150，`cv2.distanceTransform`（L2）得到"到最近边缘像素的距离"；
2. 沿扫描线找量程**断点**：同一扫描线按方位角 `atan2(x, z)` 排序后相邻、方位间隔 ≤1°、
   量程跳变 > `max(0.5 m, 3% × 较近量程)`，取跳变两侧**较近**的那个点；
   扫描线号用点云第 5 列（nuScenes 32 线，`sensor_profile.NUSCENES.ring_column = 4`）；
   缺真线号时退化为**预先分好的 8 条竖条**分区并标 `approx=true`；
3. 偏航 −4°~+4°、步长 0.5°（17 个候选）逐个把断点重投影，
   取**截断 8 px** 的平均距离（>8 px 或移出图外记 8）；
4. 拟合集 = 扫描线号**奇**，留出集 = **偶**；拟合集最小者为准，平局取 |角度| 更小；
5. 留出核对：两半**各 ≥30 点**、各跨 **≥3 个横向八分区**（共 8 个）、
   留出平均距离**改善 ≥0.25 px**，否则回退到输入标定（0 修正）。
6. 三个口径都报告：`input`（不修正）、`always`（拟合集最小者直接用）、`holdout`（核对通过才用）。

### 2. `translation`（平移）

- `input`：横移原样投影；
- `rotation`：把 `yaw` 的**只纠偏航**估计器用在横移输入上（这就是"旋转模型误补偿平移"的机制来源）；
- `joint`：17 个偏航 × 25 个横移（−0.30~+0.30 m，步长 0.025 m）= 425 组合网格，
  在拟合集上取最小（平局取 |偏航|、|横移| 更小），留出判据与 `yaw` **完全一致**（不过则回退）；
- 横向残差 = 修正后 `u` 与未扰动参考 `u` 之差（图像右方向为正），按
  `[0,20) / [20,40) / [40,∞) m` 三档分别报中位数、P90、均值与 2D 误差；
  `miscompensation` 字段给出各档 `rotation − joint` 与 `rotation − input` 的 |横向| 差。

### 3. `visibility`（可见性，几何代理）

四个代理，全部只用到**点云自身在该相机里的稀疏深度**：

| 代理 | 判据 | 连续分数（用于固定覆盖率排序） |
|---|---|---|
| `positive_depth` | 正深度且投影像素在图内 | 常数 1 |
| `pixel_nearest` | `z − min_depth(同像素) ≤ 0.001 m` | `1/(1+间隙)` |
| `depth_competition_3x3` | `z − min_depth(3×3) ≤ 0 m` | `1/(1+间隙)` |
| `soft_confidence` | `1 − 间隙/(0.30 + 0.01·z) > 0` | 该置信度 |

**这不是遮挡真值。** 报告口径：保留率、近远冲突率（保留点中 3×3 邻域存在更近 >0.5 m 的点的比例）、
**固定覆盖率比较**（每 (帧,相机) 内按连续分数取前 50%，在完全相同覆盖率下比跨视角判定冲突率与两两
Jaccard 一致率）。不做"既用它拒绝点、又称它是真值遮挡"的事。

### 4. `timesync`（时差）

- 相机时刻 − 激光时刻 → 逐相机 `offset_ms`；超过 `0.2 s` 记 `offset_exceeded`（不猜）；
- 补偿：`ref_from_car @ car_from_global` 得到 global→lidar（与 `view_coverage.py` 同款），
  用**相邻关键帧**的相对运动按 `offset/dt` 线性外推（旋转用 axis-angle 线性缩放、平移线性缩放）；
- 残差没有真值对应，因此用**同一批扫描线断点**在补偿前后的截断 Canny 距离均值刻画
  （`improvement_px = 同时刻 - 补偿后`，正数 = 补偿把边缘对齐了）；
- 静态/动态：给了 `--tracking`（nuScenes tracking 导出，`tracked_motion.read_tracking` + `owners`）
  才拆分：动态类别框内 = `dynamic`，其余 = `static`；**没给就全部记 `unclassified`，不假装静态**。

### 5. `multicam`（重叠相机）

只在**未扰动标定的原始重叠区**（≥2 路可投影）比较四种选择：

| 策略 | 含义 |
|---|---|
| `last_valid` | 六路里通道号最大且可投影的那一路 |
| `center` | 归一化中心距最小（与 `camera_geometry` 的 `lab_primary` 同一公式，即项目原赋值口径） |
| `mean` | 不做单一选择（全部可投影视角等权聚合），无身份/切换计数 |
| `angle_depth` | 先要求该视角 3×3 邻域深度支持（该点是局部最近点），再取视角夹角余弦最大；无支持时退回纯夹角 |

报告：重叠点数、重叠视角数直方图、各策略下每台相机被选中点数、
**相机身份切换**（与 3D 最近邻点所选相机不同的点数与比例）、所选视角的深度支持率与平均夹角余弦、
以及与 `center` 的一致率。跨视角**语义**一致性需要图像特征，不在本包范围（只报几何量）。

## 参数与出处

| 参数 | 值 | 出处 |
|---|---|---|
| 帧数 / 批量 | 6019 keyframe / 1 | §5.1「以完整 val 的 6,019 帧为样本，六路分别处理」 |
| Canny | 灰度 50/150，aperture 3，L2gradient=false | §5.1「灰度图用 Canny 50/150 的距离变换」 |
| 截断 | 8 px（>8 或移出图外记 8） | §5.1「超过 8 px 或移出图外记 8」 |
| 偏航候选 | −4°~+4°，步长 0.5°（17 个） | §5.1「偏航 −4° 至 +4°、步长 0.5°」 |
| 断点 | 方位间隔 ≤1°；跳变 > max(0.5 m, 3%×较近量程)；取近端点 | §5.1 原文 |
| 拟合/留出 | 奇线拟合、偶线核对 | §5.1「奇数扫描线拟合，偶数线核对」 |
| 接受判据 | 两侧各 ≥30 点、各跨 ≥3 个横向八分区、留出改善 ≥0.25 px | §5.1 原文 |
| 横移枚举 | 相机 x 轴 −0.30~+0.30 m、步长 0.025 m（25 个） | §5.1「沿相机 x 轴 −0.30 到 +0.30 每 0.025 m」 |
| 软置信度阈值 | `0.30 m + 0.01 × 点深` | §5.1「局部最小深度加 0.30 m + 0.01 × 点深」 |
| 距离档 | [0,20) / [20,40) / [40,∞) m（激光系欧氏距离） | §10.3 |
| 固定分母三组 | 前视内 / 仅其他相机可投影 / 全部无投影（互斥） | §10.3 |
| 种子 20261101 | **只**用于 `--limit` 调试子集的稳定哈希抽样 | §5.2「候选种子 20261101 …与原论文种子无关」；本包全量时不使用 |
| 网络输入尺寸 | 378×672（报告像素空间） | §5.1「保留原始像素和 378×672 两套坐标」 |

配置文件：`configs/geometry_50.json`（不做配置继承；改阈值等于改协议，需登记）。

## 指标口径（写清分母，否则不可比）

1. **全部像素指标属于 378×672 网络输入像素。** 内参按
   `K[0] *= W_net/W_native`、`K[1] *= H_net/H_native` 缩放（与 `prepare_frame` 同口径），
   Canny 也在缩放后的图上做。nuScenes 原生 1600×900 → 378×672 是等比 0.42，
   因此 **原生像素 = 网络像素 ÷ 0.42**：8 px ↔ 19.05 px，0.25 px ↔ 0.60 px。
   要换回原生口径就乘 1/0.42（该换算只在等比缩放时成立，`summary.json` 的 `pixel_space` 有记录）。
2. **固定分母**：修正前后都用**同一批点**——未扰动标定下图内的点（`reference_mask`）。
   修正把点移出图外时不从分母里删除，而按 §5.1 **记 8 px**；图内点的未截断误差另报中位数/P90。
   因此"接受点数变少导致误差降低"这类口径不会出现。
3. **分位数**用固定分箱直方图累计（保留可复算的分辨率字段），不保存逐点值；
   分箱宽度：像素误差 0.02 px、2D 误差 0.05 px、角度 0.05°、横移 0.005 m。
4. **空分母返回 `null`**，不把"无样本"当 0 分（`Accumulator.rate` 的约定）。
5. 三项附注：`out_of_frame_rate` 与误差分开报；重叠区指标只在原始重叠区算；
   可见性全部是**几何代理**，没有独立遮挡标签。

## 代码分工

| 文件 | 职责 |
|---|---|
| `paths.py` | `paths` 解析：必需 `data_root` / `info`，可选 `nuscenes_samples` / `tracking`；不补默认值 |
| `projection.py` | **薄封装**：复用 `camera_geometry` 做主投影，只加内参缩放、任意 (yaw,tx) 扰动、候选向量化重投影 |
| `edges.py` | Canny + 距离变换 + 双线性采样 + 扫描线号 + 量程断点提取 |
| `yaw.py` | 17 候选搜索、拟合/留出核对、`accounted_error`（固定分母像素误差口径） |
| `translation.py` | 25 个横移 × 17 个偏航网格、分距离档横向残差、误补偿量 |
| `visibility.py` | 稀疏深度缓冲 + 四档代理 + 固定覆盖率比较 |
| `timesync.py` | 时间戳换算、相邻关键帧位姿外推、静态/动态分组、补偿前后边缘距离 |
| `multicam.py` | 四种视角选择、身份切换计数、重叠区样本数 |
| `evaluate.py` | 主入口：`Frame`（逐帧共享量 + 懒加载）、`Accumulator`/`Histogram`（五研究共用口径）、`--study` |
| `smoke.py` | 纯 CPU 自检：合成扫描线 + 方框图 + 两平面 + 合成位姿 |
| `configs/geometry_50.json` | 帧数/相机顺序/角度/平移/阈值/分区/种子 |

投影没有重写：`projection.py` 只是把 `pointcloud_lab/proposal_data.py::camera_geometry`
的输出（`lab_camera_xyz` / `image_coord` / `lab_depth` / `image_mask`）再做扰动与重投影，
`smoke.py` 逐值核对本模块的 `(yaw, tx)` 与库内 `yaw_p3` / `yaw_m3` / `tx_020` 结果相同（< 1e-4 px）。

## 如何运行

```bash
# 0) 纯 CPU 自检（无需 nuScenes、无需 GPU）：首先跑这个
python experiments/alignment/geometry_calibration/smoke.py
#   → OK: geometry_calibration smoke passed (projection 口径, 断点, 17 候选, 留出回退, 残差口径, ...)

# 1) 服务器全量：五项各跑一遍（建议每项一个进程；它们互不依赖）
cd <repo>
for study in yaw translation visibility timesync multicam; do
  python experiments/alignment/geometry_calibration/evaluate.py \
    --study "$study" --paths configs/paths.local.json \
    --out "runs/geometry_50/$study"
done

# 2) 或一次跑完：同一遍逐帧循环，图像按需解码
python experiments/alignment/geometry_calibration/evaluate.py --study all \
  --paths configs/paths.local.json --out runs/geometry_50/all

# 3) timesync 要静态/动态拆分时给 tracking 导出
python experiments/alignment/geometry_calibration/evaluate.py --study timesync \
  --paths configs/paths.local.json --tracking <tracking_export.json> \
  --out runs/geometry_50/timesync_tracking

# 4) 调试只跑前 20 帧（--limit 必须显式配 --allow-subset，否则直接退出）
python experiments/alignment/geometry_calibration/evaluate.py --study yaw \
  --paths configs/paths.local.json --limit 20 --allow-subset --out runs/_geom_debug
```

`paths.local.json`：必需 `data_root`（含 `raw/` 与 `info/`）、`info`（DITR 验证集 pickle）；
可选 `nuscenes_samples`（v1.0-trainval/sample.json，`timesync` 需要 prev 链接）、
`tracking`（可用 `--tracking` 覆盖）。键名与 `configs/paths.server.example.json` 一致。

产物：`summary.json`（五项按 `--study` 选，含分母、口径、缺失计数与 `execution`）、
`config_used.json`、`status.json`。不写权重、不写逐点结果。

## 本机已验证

- 全部 9 个 `.py` 通过 `python -m py_compile`；
- `python experiments/alignment/geometry_calibration/smoke.py` 纯 CPU 通过，覆盖：
  ① 扰动+重投影与库内 `yaw_p3`/`yaw_m3`/`tx_020` 逐点一致（掩码相同、像素最大偏差 6.1e-05 px）；
  ② 合成扫描线 32 线各 2 个量程断点，断点全部取近端点、像素落在方框图竖线上、奇偶各 32 点；
  ③ 17 个候选的截断平均距离在真值处为 0、真值 ±1° 内单调；
  ④ 注入 ±1°/±1.5°/±3° 后残余角 ≤ 半格（实际 0.000°），正常输入 0 修正（回退）；
  ⑤ 常数距离图 → `holdout_improvement` 回退；点数不足 → 点数原因回退；无图内点 → `no_breaks`；
  ⑥ 固定分母/截断口径（命中=0、超 8 px=8、移出图外=8）与直方图中位数/P90 对齐 numpy；
  ⑦ 两平面合成场景：基线保留 800/800、最近点与 3×3 只留近平面 400、基线近远冲突 400、
     两个深度代理冲突 0、远平面软置信度 ≈ 0；
  ⑧ 视角选择不变量（`last_valid` = 最大可投影通道、`center` = `lab_primary` 口径、`mean` = −1）、
     身份切换数与暴力最近邻一致；自车补偿矩阵解析解（0.05 s 偏移 → 点后移 0.4 m）、
     `fraction 0/1` 边界、缺 tracking → 全 `unclassified`、有 tracking → 动态/静态正确、
     tracking 框按**全局系**匹配（点先经 `inv(ref_from_car @ car_from_global)` 变到全局系）。
- `evaluate.py` 端到端跑通：用**本机合成的 nuScenes 形状 fixture**（4 帧 × 6 路、23,040 点、
  1600×900 JPEG、`info` pickle 只有本包用到的键）跑
  `--study all --limit 2~4 --allow-subset`，五项研究都产出可读 `summary.json`：
  分母三组互斥（`front_in` / `other_only` / `no_view` 之和 = 总点数）、
  `yaw` 正常输入 `always` 误修（截断均值 2.67 px、1,040 个点被推出画面）而 `holdout` 为 0、
  `translation` 横移 0.20 m 在近/中档产生 10.9/3.8 px 横向残差、
  `timesync` 缺 tracking 时 `unclassified` 才有点数、`multicam` 重叠区 2 视角占比 100%。
  **该 fixture 只证明"入口→逐帧→累计→写盘"连通与口径自洽，不代表任何真实数值。**

## 未验证（需服务器 + 真实 nuScenes）

- 真实 6019 帧全量运行、真实断点/边缘密度下的接受率与回退率（合成 fixture 的断点太少，大量回退）；
- 真实 nuScenes 图像边缘质量、Canny 50/150 在该分辨率下的实际对齐信号强度；
- 真实 `tracking` 导出下的静态/动态拆分与缺轨迹点数；
- 真实 ego 运动下的补偿符号与量级（本机 fixture 的世界不自洽，补偿只会变差）；
- 单进程吞吐：本机合成 fixture 实测约 **0.9–1.1 s/帧**（`--study all`，含 6 张 1600×900 JPEG 解码 +
  ~170 次全点重投影），折算 6019 帧 **≈1.8 h/进程**；单项（如 `visibility`/`multicam`）显著更快。
  该数字来自合成数据，真实磁盘与 JPEG 质量会影响结果，仅供安排并行进程用。

## 待核对的上游键（不假设已验证）

| 键 | 来源 / 现状 | 缺项时的行为（fallback） |
|---|---|---|
| `info["cams"]` 顺序 | 与 `eval_conditions.RING` 相同（`view_coverage.py` 已断言） | 集合不符直接报错，不猜顺序 |
| `cams[*]["sensor2lidar_rotation" / "sensor2lidar_translation" / "camera_intrinsics" / "data_path"]` | `geometry.project` / `camera_geometry` 同款读取 | 缺键直接报错 |
| `cams[*]["timestamp"]`（µs） | `view_coverage.py` 里与 µs 截止时刻直接比较 → 按 µs 用 | 缺键 → `timesync/missing_timestamp` |
| `info["timestamp"]`（秒） | `view_coverage.py` 里 ×1e6 转 µs → 按秒用 | 缺键 → `timesync/missing_timestamp` |
| `info["ref_from_car"]` / `info["car_from_global"]` | `view_coverage.py` / `instance_audit.py` 同款 | 缺键 → `timesync/missing_previous_pose` |
| 点云第 5 列 = 线号（32 线） | `sensor_profile.NUSCENES`（`point_columns=5`、`ring_column=4`、`lidar_lines=32`） | 列数不足直接报错；线号语义若不符，改 `configs` 的 `scanline.ring_column`，或删该键退回竖条近似（会标 `approx=true`） |
| `info["token"]` 唯一、可作 sample token | `view_coverage.py` 的 `by_sample` 同款 | 重复直接报错 |
| `prev` 链接 | 优先 `nuscenes_samples` 的 `sample.json`，其次 `info["prev"]` | 都没有 → `timesync` 只报缺失，不做补偿 |
| 相机 `width`/`height` 字段 | **未使用**：原生尺寸从图像文件头读（PIL） | 读不到图时用 `native_fallback_hw = [900,1600]` 并计入 `frames/missing_image` |
| 真值 `ego_pose` 插值（`sample_data.json` / `ego_pose.json`） | **未接**；当前用相邻关键帧位姿线性外推（近似） | 需要时另接，属待决策项 |
| lidarseg 标签（类别近似动态目标用） | **未用**；动态拆分只走 tracking 导出 | 无 tracking 时动态记缺失，不按类别假装 |

## 限制

- **没有遮挡真值。** `visibility` 四档全部是几何代理；本包不构造、不伪造、也不读取遮挡标注。
  要真值遮挡需另找有深度真值的数据或人工抽样（§5.1 的边界说明）。
- **时差补偿是近似**：相邻关键帧位姿线性外推（含旋转的 axis-angle 线性缩放），不是 se(3) 精确插值，
  也不是真值 ego_pose 插值；相机外参本身仍按关键帧时刻使用。
- **身份切换是几何定义**（与 3D 最近邻所选相机不同），不是跨帧 track 连续性；
  后者需要 tracking 导出与跨帧点关联，本包不做。
- **`mean` 策略无单一相机身份**，因此不参与切换计数，只报平均聚合视角数。
- 扫描线号缺失时的竖条近似是**人为预分区**，与真实线号不等价，输出已标 `approx`。
- 断点在相机视锥边界与方位角 ±π 环绕处会漏检（排序后跨环绕的相邻对被间隔判据排除），
  对每相机影响只在画面两侧极窄条带。
- 单进程串行；五研究互不依赖，服务器上建议各起一个进程并行。
- 只输出几何指标；**不填语义 mIoU**，也不据此宣称分割收益（那是 §5.3 下游验证的事）。
