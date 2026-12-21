# §5.2 学习式局部匹配与全局姿态估计（learned matching）

> **2026-12-21 核心批次实测更新**　核心队列中 local 在构建冻结 DINOv2-L/14 reg4 时出现 LocalEntryNotFoundError，训练首步未完成，终评阻塞。核对实际缓存环境及权重来源后再补跑，尚无匹配收益结论。 [完整证据及候选结论](../../../../records/analyses/core_batch_observation_20261221.md)。

同一份数据、同一份冻结 DINOv2 特征、同一个末端 Kabsch 求解器下，比较两种**估计目标**：

- **方法 A（local）**：局部像素目标——预测失准投影该往哪个像素走（3×7 候选 + ±7 px 细偏移 + 拒绝头）。
- **方法 B（coords）**：相机坐标目标——预测相机系三维坐标残差（米），再重投影。

研究问题是「同一组点与图像信息，用像素目标还是坐标目标，最终**像素误差**和**旋转/平移误差**哪个更低」。
位置误差有独立评测意义，不依赖语义类别。本包**不是论文复现**：π²（NeurIPS 2026）与 DPA-I2P 是 §5.2
的方法参考，本项目的数据划分、任务与训练长度与它们不同，不能拿本包数字与论文表格相比。

## 两种解法（共享部分）

| 项 | 内容 | 实现 |
|---|---|---|
| 视觉特征 | 冻结 DINOv2-L/14，378×672 → 27×48×1024 → 线性 128 | `features.FeatureExtractor` |
| 几何特征 | 稀疏深度/强度/掩码 3×378×672 → 四层 3×3 卷积（步幅 2,2,2,1；通道 32/64/96/128）→ 128×48×84 | `features.SparseGeometryNet` |
| 逐点特征 | 在**失准投影位置**双线性回采两路特征（`grid_sample`，`align_corners=False`，`padding_mode="border"`） | `features.sample_at` |
| 末端求解器 | `solve.robust_fit`：由 `(q_obs, q_pred)` 做刚体最小二乘 SVD（Kabsch），截断重加权保留 80% 内点、3 轮、少于 3 点返回单位变换并记失败 | `solve.py` |
| 帧级输出 | 把拟合出的共同姿态作用到**该帧全部抽样点**再投影 | `solve.corrected_pixels` |

方法 A 的 `q_pred` 由「预测像素 + 观测深度」反投得到（`solve.unproject`），因此 A 和 B 进求解器的都是
同一组 `(q_obs, q_pred)` 三维对应；**两种方法共用同一个求解器**，符合 §5.2「若只研究匹配，固定同一个
末端求解器」。

### 方法 A：局部像素目标（`model_local.py`）

- 3×7 候选、间隔 14 px（横 −42…42、纵 −14…14），候选位置取视觉特征与点描述子做缩放点积，
  softmax 权重得到加权候选；再叠加 tanh 限幅在 **±7 px** 内的细偏移；
- 参考像素 Smooth L1（β=2 px），只在 `ref_valid & obs_valid` 的点上（名义参考在图内且失准投影也在图内）；
- **图外点单列拒绝目标**：`reject_target = ~obs_valid`，0.1 倍 BCE 加在主损失上；
- 直接投影是 `input` 变体（不修正基线）；初始化时候选权重均匀、细偏移为 0，网络输出也等于不修正
  （smoke 核对）；
- 搜索窗口 = 最外圈候选 + 细偏移 = **±49 px（横）/ ±21 px（纵）**，`beyond_search_window_pct` 报超窗比例。

### 方法 B：相机坐标目标（`model_coords.py`）

- 逐点 MLP 预测相机系三维坐标残差 Δq（米），`q_pred = q_obs + Δq`，用同一内参重投影；
- 米制 Smooth L1（β=0.5 m），在所有正深度的真实点上（覆盖名义参考在图外的点——这是两种问题形式本身的差异）；
- 末层零初始化 → 初始化即「不修正」；
- **没有拒绝头**（§5.2 只把拒绝目标分给 A），所以 B 的拒绝率记 `null`，不是 0%。

## 数据与监督（`data.py`）

- 帧：nuScenes 官方 train / val 的 info 索引（`paths.train_info` / `paths.val_info`），**不混 SemanticKITTI**；
- 每帧每轮**均匀抽一台相机**，由 `(seed, epoch, frame)` 唯一确定（两方法、两次运行拿到同一批点与同分布扰动）；
- 以 **20%** 概率用原标定，其余在**相机系 y 轴 ±4°、x 轴 ±0.30 m** 内连续采样；
- 每帧取至多 **2,048 个按距离分层的点**：距离档 `[0,20) / [20,40) / [40,∞) m`，配额 683/683/682，
  档内不足不从别档补；
- 输入只有失准投影、点云、RGB（`sample["inputs"]`）；名义投影只提供训练目标与事后误差
  （`sample["targets"]`），模型 `forward(inputs)` 签名里没有 targets（结构上读不到）；
- 增强只做颜色（亮度 0.4 / 对比度 0.4 / 饱和度 0.2 / 色调 0.1），**关闭几何增强**（不翻转、不抖动点云，
  像素坐标与监督严格同步）。

几何全部复用既有实现，不重写投影：`pointcloud_lab.proposal_data.camera_geometry`（相机系点）、
`experiments/alignment/geometry_calibration/projection.py`（内参缩放 / 扰动 / 投影）、
`pointcloud_lab.sensor_profile.NUSCENES.read_points`（5 列原始点）。

## 验证：7 条件 + 未训练泛化

固定验证帧（官方 val 全量）上，每帧一台相机按帧号轮换六路（`index % 6`），7 种条件按帧号平衡分配
（`index % 7`）：正常、yaw ±1°、yaw ±3°、tx ±0.20 m。train.py **每轮**跑这一整套（逐帧一次前向，
之后按 `meta["condition"]` 分组）。

另单列**训练分布之外**的泛化条件（俯仰 ±1°/±2° 与组合），只能据实报告失配，不能当训练分布成绩。

## 指标与计分防偏

固定分母：**原始参考点集合**（名义标定下图内且正深度的抽样点），修正前后同一批点。修正把点推出画面
**不从分母删除**。

| 指标 | 口径 |
|---|---|
| 投影成功率 | 有输出且输出在图内的参考点比例 |
| 截断误差中位 / P90 | 单点误差上限 **64 px**；拒绝、无输出、图外一律记 64 |
| 命中率 2/5/10 px | 有输出、在图内且误差 ≤ 阈值的参考点比例（单位：378×672 网络输入像素） |
| 拒绝率 / 图外率 / 超窗率 | 分母同上；方法 B 的拒绝率记 `null`（无拒绝头） |
| 接受样本未截断统计 | 另报 `accepted_error`（mean/median/P90）——不替代全点计分 |
| 姿态误差 | 帧级旋转角误差（度）、平移误差（米）、拟合成功率 |
| 正常误修率 | `clean` 条件下**成功拟合的帧**里姿态偏离单位变换（>0.5° 或 >0.05 m）的占比 |

三条对照并排：`input`（失准投影不修正）、`pointwise`（网络逐点输出）、`fitted`（共享求解器拟合共同姿态
后作用到全帧点）。**不**只在「两方法都接受的点」上宣称总体改进；接受样本统计与全点截断统计同时给出。

## 协议表（逐项出处）

| 项 | 值 | 出处 |
|---|---|---|
| 数据 | nuScenes 官方 train / val；28,130 / 6,019 帧；不混 SemanticKITTI | §5.2「数据与监督」；`paths.TRAIN_FRAMES/VALIDATION_FRAMES` |
| 每帧相机 | 每轮均匀抽一台；验证按帧号轮换六路 | §5.2；`data.training_episode` / `data.evaluation_episode` |
| 扰动 | 20% 原标定；其余 y 轴 ±4°、x 轴 ±0.30 m 连续采样；训练不采样俯仰 | §5.2；`paths.CLEAN_PROBABILITY/YAW_MAX_DEG/TX_MAX_M` |
| 输入 | 只有失准投影 + 点云 + RGB；名义投影只给目标与事后误差 | §5.2；`data.build_sample` 的三段式结构 |
| 特征 | 冻结 DINOv2-L/14 378×672→27×48→线性 128；稀疏深度/强度/掩码四层卷积（32/64/96/128；步幅 2,2,2,1）；双线性采样 | §5.2「两种可选解法」；`paths.py` + `features.py` |
| 点数 | 每帧至多 2,048，按距离分层 `[0,20)/[20,40)/[40,∞)` | §5.2；§10.3；`data.stratified_indices` / `band_of` |
| 方法 A | 3×7 候选、间隔 14 px、softmax 权重、±7 px 细偏移、参考像素 Smooth L1、图外拒绝目标 + 0.1 BCE、报超窗比例 | §5.2「局部像素目标」；`model_local.py` |
| 方法 B | 相机系三维坐标残差、米制 Smooth L1、全有效点刚体最小二乘 SVD | §5.2「相机坐标目标」；`model_coords.py` |
| 共享末端求解器 | 同一个 Kabsch（A 反投成三维对应后与 B 同一入口） | §5.2「若只研究匹配，固定同一个末端求解器」；`solve.robust_fit` |
| 训练 | 单卡 batch 4、40 轮、Adam lr 2e-4、wd 1e-6、余弦到 2e-6、seed 20261101（候选种子，非作者种子） | §5.2「训练计划」；`configs/matching_40ep.json`；`train.py` |
| 增强 | 仅颜色，关闭几何增强 | §5.2；`paths.AUGMENTATION` |
| 验证 | 固定验证帧、每帧一台相机、7 条件均衡分配 | §5.2「训练计划」；`data.evaluation_episode` |
| 选模 | 全点**截断平均可重投影误差**最小（上限 64 px，拒绝/无输出记 64），同分保留较早轮；同时列正常误修率 | §5.2「训练计划」；§10.2-2；`train.selection_value/is_better` |
| 计分 | 原始参考点集合上的成功率、中位/P90、2/5/10 命中率、拒绝率、图外率；另报接受样本未截断统计；不得只在双方都接受的点上宣称改进 | §5.2「计分防偏」；`evaluate.Board` |
| 记录 | epochs.csv 每轮一行（含第一和最后一轮）、trajectory.jsonl 每 20 步、实测 LR/耗时/显存、最佳轮与实际验证结果 | §10.1；AGENTS §4/§7 |
| 权重 | 只长期保留 `model/model_best.pth`；训练期覆盖式 `model/model_resume.pth`，正常结束删；评测只读 best | §10.2-4；AGENTS §4 |

`configs/matching_40ep.json` 与 `paths.py` 常量由 `pathmod.verify_protocol` 逐项核对，改协议必须两边同时改。

## 文件分工

| 文件 | 作用 |
|---|---|
| `paths.py` | 协议常量、paths.local.json 解析、复用模块加载、协议核对 |
| `data.py` | 帧遍历、抽相机/扰动、分层取点、张量化、候选网格、collate、`PairDataset.metas()` |
| `features.py` | 冻结 DINOv2 特征 + 1×1 投影 + 稀疏几何卷积 + 双线性采样 |
| `model_local.py` | 方法 A：候选打分、细偏移、拒绝头、损失、权重接口 |
| `model_coords.py` | 方法 B：坐标残差、米制损失、权重接口 |
| `solve.py` | 投影/反投影、Kabsch、截断重加权、姿态误差、修正后重投影 |
| `evaluate.py` | 7 条件 / 泛化评测、三变体并排、固定分母指标、分距离/分相机、权重加载 |
| `train.py` | 训练入口：每轮 7 条件验证、选模、全部记录与权重落盘、续训 |
| `smoke.py` | 纯 CPU 自检（不读真实数据、不建真实 DINOv2） |

## 如何运行

```bash
cd full_training          # 命令以 repo/full_training 为工作目录（paths.py 用 cwd 解析相对路径）

# 0) 纯 CPU 自检（先跑这个；不需要 nuScenes / GPU / HF 缓存）
python experiments/alignment/learned_matching/smoke.py

# 1) 训练（服务器单卡；方法与输出目录各自一条）
python experiments/alignment/learned_matching/train.py --method local \
  --paths configs/paths.local.json \
  --config experiments/alignment/learned_matching/configs/matching_40ep.json \
  --gpu 0 --out runs/matching_local_r01
python experiments/alignment/learned_matching/train.py --method coords \
  --paths configs/paths.local.json \
  --config experiments/alignment/learned_matching/configs/matching_40ep.json \
  --gpu 1 --out runs/matching_coords_r01

# 2) 中断续训（同一 --out；协议/方法/子集必须一致）
python experiments/alignment/learned_matching/train.py --method local ... --resume

# 3) 最终评测：验证 7 条件 + 未训练泛化条件，读 model/model_best.pth
python experiments/alignment/learned_matching/evaluate.py --method local \
  --paths configs/paths.local.json \
  --config experiments/alignment/learned_matching/configs/matching_40ep.json \
  --checkpoint runs/matching_local_r01/model/model_best.pth \
  --device cuda:0 --out runs/matching_local_r01/eval --conditions all

# 4) 或走入口脚本
./experiments/alignment/learned_matching/run.sh smoke
./experiments/alignment/learned_matching/run.sh train local 0 runs/matching_local_r01
./experiments/alignment/learned_matching/run.sh resume local 0 runs/matching_local_r01
./experiments/alignment/learned_matching/run.sh eval local 0 runs/matching_local_r01
```

调试子集：`--limit 50 --allow-subset`（必须显式确认；子集结果不得当协议成绩）。

产物（`--out` 下）：`model/model_best.pth`（只含可训练参数 + 验证信息）、
`model/model_resume.pth`（覆盖式，正常结束后删除）、`epochs.csv`、`trajectory.jsonl`、
`summary.json`、`status.json`、`config.py`、`first_step.json`、`train.log`。

`epochs.csv` 的训练损失是「每个成功更新批次的批内均值」再对更新次数取算术平均（分项同口径；
加权项 `pixel×1`、`reject×0.1` 单列）；每行都写明分母（真实点数、监督点数、参考点数）。
`run.sh` 若提示无执行权限，`chmod +x run.sh` 即可（或直接用 `bash run.sh ...`）。

## 本机已验证（2026-12-15，纯 CPU，Python 3.13 / torch 2.7.1+cpu / numpy 2.2.6）

- `python -m py_compile` 对 9 个 .py 全部通过；
- `python smoke.py` → `OK: learned_matching smoke passed (126 checks, ~2s)`，覆盖：
  协议 JSON 与常量逐项一致；扰动范围/20% 原标定比例/确定性/六路均匀/训练不采样俯仰；
  候选网格（3×7、间隔 14 px、中心对称、搜索窗口 49/21 px）；分层取点（≤2048、683/683/682、升序、
  确定性、距离档边界）；合成帧的输入/目标分离、clean 恒等、拒绝标签 = 图外、
  真值像素偏移 = `uv_ref − uv_obs`；真值修正口径与 Kabsch（已知 R,t 复原、10% 外点截断重加权、
  少于 3 点不猜姿态）；截断 64 px 与 2/5/10 命中率手算、接受样本统计、拒绝记 64、B 拒绝率 null；
  7 条件与六路相机按帧号分配、42 帧覆盖 42 个组合；两个模型的**前向形状**、初始化等于不修正、
  细偏移 tanh 限幅 ±7 px、损失分项与梯度、`forward` 只收 inputs；余弦调度端点/单调、选模同分保留较早轮、
  `epochs.csv` 列名唯一且表头/行可写；权重只含可训练参数且存取往返一致；
  `collate` 变长补零/`point_mask`/`PairDataset.metas()`。
- `train.py --help` / `evaluate.py --help` 可运行（参数解析不依赖数据与 GPU）。

DINO 部分用**形状相同的替身编码器**（3→8 通道 stride-14 卷积 + 1×1 到 1024），没有构造真实 FrozenDino。

## 未验证（需服务器 + 真实 nuScenes + HF 缓存）

- 真实帧上的任何数值：本机**未训练、未跑评测**；
- DINOv2-L/14 从 `hf_cache` 离线加载（本机没有 timm / HF 缓存）、`FrozenDino` 的 27×48 token 形状；
- H100 上的吞吐、显存峰值与 40 轮实际耗时（每轮 = 28,130 帧训练 + 6,019 帧全量验证）；
- AMP（仅冻结编码器 bf16 autocast）的数值与加速效果；
- 真实数据下「6,019 帧官方 val」是否与 `paths.val_info` 完全一致（运行时会按登记值核对，不一致直接退出）；
- 真实帧上 `beyond_search_window_pct`、拒绝率、正常误修率的量级（只有 smoke 的合成帧口径）。

## 待核对的上游键（按仓库其它包与文档口径写，未在本包实测）

- info 索引每帧的 `lidar_path`、`lidar_token`、`cams[camera]`；
- 相机字典的 `sensor2lidar_rotation`、`sensor2lidar_translation`、`camera_intrinsics`、`data_path`；
- 原始点 5 列 = XYZ + 强度 + 线号，且**强度按仓库口径除以 255**（§2「单关键帧 XYZI，强度除以 255」；
  `PTV3_OFFICIAL_PARITY_AUDIT.md` 同口径）。若上游实际强度已归一化到 0–1，`rasterize` 的深度/强度通道
  会偏小，需要改 `data.rasterize` 的除数——本条未在真实数据上核对。

## 实现选择与已知偏差（不是协议原文，写清以便复核）

1. **末层零初始化**：A 的打分末层、拒绝头、细偏移末层与 B 的残差末层零初始化，起点 = 不修正。
   §5.2 只写「新层随机初始化」；零初始化是让「直接投影 = 零偏移对照」在初始化时成立的可复核选择，
   其余新层仍随机初始化。smoke 核对初始化输出等于 `uv_obs`。
2. **深度通道归一化除数 80 m**、A 的 Smooth L1 β=2 px、B 的 β=0.5 m、B 的 mlp 宽度：协议未给具体值，
   `paths.py` 标注为设计选择。
3. **搜索窗口**按「最外圈候选 42/14 px + 细偏移 7 px」= 49/21 px 定义；超窗比例用参考点的
   `|uv_ref − uv_obs|` 与该窗口比较。
4. **拒绝率**：方法 B 没有拒绝头 → `null`；`input` 变体不拒绝，其 0% 是定义而非能力（`evaluate` 里写明）。
   被拒绝/无输出的点在 `Board` 里一律按无输出记 64 px（smoke 核对）。
5. **AMP**：协议 `"amp": true` 解释为冻结编码器前向 bf16 autocast，像素/坐标回归头保持 fp32，
   无 GradScaler（与仓库图像实验同口径）。若要求整网 bf16，需要重跑并记录差异。
6. **验证轮次**：每轮都跑完整 6,019 帧 × 7 条件（不做子集抽样），选模只看 `fitted` 变体的全点截断均值；
   第 2/6/10/20/40 轮只是观察点，不提前结束。
7. **权重路径**：`model/model_best.pth` 与 `model/model_resume.pth` 都放在 `model/` 子目录（与仓库其它包
   一致）；评测只读 `model_best.pth`。权重**只存可训练参数**，冻结 DINOv2-L 约 1.2 GB 不重复存。
8. **`clean` 条件的拒绝目标**：原标定下 `obs_valid == ref_valid`，落在画面外的点仍被标为拒绝目标
   （图外点单列拒绝，§5.2 原文口径）。这一点让 A 的拒绝头在 clean 帧也有正样本。

## 能证明 / 不能证明什么

**能**：在同一数据、同一冻结特征、同一末端求解器与同一固定分母下，比较两种估计目标的最终像素误差与
姿态误差；给出 7 条件与未训练俯仰条件下的分表；给出正常条件下「没有被扰动却仍然修正」的误修率；
给出拒绝/图外/超窗比例，说明改进不是靠少算点得来的。

**不能**：不代表 π² / DPA-I2P 的复现结果，不能与它们的论文数字直接相比；不能当作语义分割或下游精度收益；
名义标定只是**重投影参照**，不是真实物理可见真值（§5.1），所以不能把误差全归给标定偏差；单种子运行
不能讨论初始化稳定性；不宣称「只在双方都接受的点上」的改进。
