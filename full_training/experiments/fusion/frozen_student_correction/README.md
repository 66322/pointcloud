# 冻结学生修正头（fusion / frozen_student_correction）—— 六路 FSC 包链

## 研究问题与当前版本

论文主线是「点云独立完成全场分割，相机只在可靠区域提供**可关闭**的局部修正」。本组把 T0 纯点
学生完全冻结，只加两个**等容量**分类头：P 吃纯点上下文，V 吃六路局部视觉上下文，回答：

- 同一位置多一个纯点分类头（O+P − O）是不是已经够用？
- 同参数量下，图像内容相对纯点上下文还有增量吗（O+V − O+P，**主比较**）？
- 打开相机的实际部署收益（O+V − O）是多少？多视角/多层特征/质量系数分别带来什么？
- 在六路均不可见的盲区，O+P / O+V / O+P+V 是否与 O **逐点逐位相同**，0-Cam 是否**物理跳过**图像？

**当前实现（2026-12-24，六路包链）**在原有单 CAM_FRONT FSC（v2 配置，已升级为 v3）上扩展：

1. 六路相机（规范列序 `CAM_FRONT, CAM_FRONT_RIGHT, CAM_BACK_RIGHT, CAM_BACK, CAM_BACK_LEFT,
   CAM_FRONT_LEFT`）与 `keep_names` 条件；`views=[0]` 仍是单路前视回归。
2. `raw6_uv / raw6_depth / raw6_mask`：**clean 六路原始几何**（目标分辨率 uv、相机深度、原始
   可见掩码），条件无关，用于 front/other/outside 分区；`raw6_mask` 不叠加深度遮挡过滤。
3. **逐视角**深度一致性掩码（每个视角各自 3×3 最小原始深度参考，`0.30 + 0.01*z`），不借用
   其它视角深度。
4. `frozen.front_tokens` 返回 `[B,V,C,h,w]`；支持 DINOv2 第 **12/18/24** 层（第 12/18 层 forward
   hook 取空间 token、去特殊 token、`vit.norm`；末层沿用 `get_image_feat` 的归一化输出），
   按 `image.layers` 顺序沿通道拼接。`token_at` 支持 `floor` 与 `bilinear`。
5. `heads.aux_v` 多视角**只在同一原始点的合法视角上平均**；逐视角在块上做 PCA 投影后累加
   （等价于先对合法视角 token 求均值再做一次 PCA，避免 `[N,V,C]` 大张量），**不加入 valid_count**。
6. `merge_origin` **只**把代表点的平均概率与 h 沿 `inverse` 回填到原始点；原始点**自己的**
   mask/uv/depth/coord/局部质量统计由 `LabFrontMask` 快照单独保存并直接用于修正，不复制代表点属性。
7. 输出四列：**O、O+P、O+V、O+P+V**。条件：`clean`、六个单相机（`only_front`,
   `only_front_right`, `only_back_right`, `only_back`, `only_back_left`, `only_front_left`）、
   `zero_cam`（物理 0-Cam）、`blur`、`dark`、`exposure`（过曝）、`yaw_m1/p1/m3/p3`；可选
   `block_permute`（视觉特征上做）。
8. `0-Cam 不读图像`：reader 只走点云读取路径（临时 `with_images=False`），不打开图像文件；
   evaluation 用 `configure_point_data` 去掉全部 `Image*` 变换/image* 键；mask 全空时不调用
   `front_tokens`、不加载 PCA/质量归一化/DINO cache（只评 0-Cam 时图像编码器用无参数占位构造，
   纯点路径不使用它）。`none` 只关 `image_mask` 仍跑视觉编码器，**`none` ≠ 0-Cam**，FSC 不把
   `none` 当 0-Cam 条件。
9. **质量系数 g**：只用该点**自己投影位置**周围的原生图像窗统计亮度、255 饱和率、Laplacian
   锐度（不读取/不聚合同体素其它点的视觉统计）；归一化 mean/std **只在训练集**拟合
   （`train.py --fit-pca` 与 PCA 同批训练帧），评测/训练只读该文件。g 在 `CorrectionHead` 输出
   delta **之后**调制 V：`score = z + m·δ_P + m·g·δ_V`；P 只用点上下文，不受图像质量影响。
10. `C5` 训练只从 **1–6 路相机子集**抽样（`training.camera_subsets`）；P/V 使用同一 seed/epoch/index
    与同一 `PairedDataset` 随机流，因此看到同一子集、同一增强顺序。
11. 训练只使用 `0 <= label < 16`（-1/255 等不参与损失、可统计/计数）；空有效点批次跳过更新、
    backward 与 scheduler。
12. 每个 run 保存并保留 **best / last / resume** 三份（`model_best.pth`、`model_last.pth`、
    `model_resume.pth`）；不再在正常结束后删除 resume。选模规则仍是每轮固定六路 clean 全场验证
    mIoU 最高（同分保留较早轮），P 头验证 O+P、V 头验证 O+V。

**保持不变的研究口径**：冻结同一 T0 学生与归一化统计；`CorrectionHead` `128→64→16` 两层线性 +
GELU + 偏置、末层权重/偏置零初始化、**9,296 参数**（代码断言）；P/V 输入仍是 `[h 64 ‖ context 64]`；
损失仍只在合法修正点上的交叉熵、权重 1.0；50 轮 / 单卡全局 12 / seed 28024989 / AdamW lr 0.001、
wd 0.005 / 前 5% 更新预热再余弦到 1e-5；关闭 Mix3D、保留 §2.2 成对点增强与原始投影；数据划分
（train/val，6,019 帧验证）与 T0 权重不变。**不改 P/V 参数量、损失、数据划分、T0 权重、选模规则。**

## 配置与 g=1 消融

| 配置 | 用途 | 质量 | 相机子集 |
|---|---|---|---|
| `configs/correction_50ep.json` | 主配置（C5 Final） | `enabled=true`, `mode=local_image_zscore` | 1–6 路均匀抽 k + 无放回选相机 |
| `configs/correction_50ep_g1.json` | **g=1 消融** | `enabled=false`, `mode=g1`；除质量恒为 1 外逐项同主配置 | 同主配置 |
| `configs/correction_6ep.json` | 首版 6 轮，已撤回仅存档；`check_protocol` 拒绝 | — | — |

主配置关键字段：`cameras`（六路）、`projection.views=[0..5]`（`[0]` 即单路回归）、
`image.layers=[12,18,24]`、`image.sampling="bilinear"`、`pca.feature_dims=3072`（`1024×3`）、
`pca.dims=64`、`quality.stats=["brightness","saturation","sharpness"]`、`quality.window_px=15`、
`training.camera_subsets={enabled:true,k_min:1,k_max:6}`、`training.label_filter="0 <= label < 16"`。

质量系数公式（逐点、逐合法视角）：

```
z_k = (s_k - mean_k) / std_k                  k ∈ {brightness, saturation, sharpness}
q_v = mean_k z_k^2
g_v = exp(-0.5 * lambda * max(q_v - tail, 0))  lambda=1.0, tail=1.0
g_i = mean_{v: mask[i,v]} g_v                无合法视角时取 1（δ 不会作用到该点）
```

`mean_k/std_k` 来自训练集拟合的 `quality_norm.json`；`g=1` 配置直接返回全 1，且不需要 norm 文件。

## 代码分工

| 文件 | 职责 |
|---|---|
| `paths.py` | `paths.local.json` 解析（必需 `t0_weight/ditr_root/data_root/config/hf_cache`，可选 `t3_weight/nuscenes_samples`）；`require_hf_cache=False` 仅用于纯 0-Cam |
| `pipeline.py` | `condition_spec`（六单相机/0-Cam/blur/dark/exposure/yaw/block_permute）；`FrontFrameReader`（点云只走点路径、按 keep_names 读图并计数、规范列序 raw6、局部质量统计、C5 子集抽样）；`LabFrontMask`（逐视角深度掩码、views 回归、原始点 lab 快照）；`configure_front_data` / `configure_point_data`；RNG 隔离与确定性 DataLoader |
| `frozen.py` | 冻结学生 fp32 前向；`front_tokens`（第 12/18/24 层、单次前向、统计编码调用次数）；`token_at`（floor/bilinear，逐视角不串）；`image_batch`；`build_student(with_image_encoder=False)` 0-Cam 占位构造；`neighbor_mean` |
| `heads.py` | `CorrectionHead`（9,296、末层零初始化）；`aux_p`；`aux_v`（多视角合法均值、无 valid_count）；`apply_delta`/`corrected_scores`（质量在 delta 之后调制、空掩码返回 z 本身）；`merge_origin`（只 probability/h）；`correction_counts` / `mask_statistics`（只 0..15） |
| `quality.py` | 局部图像统计 `local_stats/camera_stats`；训练集拟合/加载/校验 `fit/fit_moments/save/load`；系数 `coefficients`（g=1 恒等、缺训练集 norm 报错） |
| `pca.py` | 训练集固定 PCA（不白化）、npz 保存/加载；**绑定层号/层数、input_hw、token_hw、token_dims、采样方式、feature_dims、代码 SHA**；`contract_from_protocol` |
| `checkpoint.py` | 头断点：`model_best.pth`、`model_last.pth`、`model_resume.pth`（原子写入；resume 保留） |
| `train.py` | 真实训练入口（含 `--fit-pca` 同时拟合训练集 PCA + 质量归一化）：协议断言、C5 子集、同随机流、标签过滤、空批跳过、预热+余弦、配对初始化、§10.1 逐轮记录、best/last/resume |
| `evaluate.py` | 真实评测入口：O/OP/OV/OPV × 多条件；0-Cam 纯点 split 物理跳过；raw6 front/other/outside；逐 scene_token 16×16 混淆；图像读取与编码调用计数；配对初始化核对 |
| `smoke.py` | 纯 CPU 自检（协议、调度、参数量、多视角折叠、逐视角掩码、raw6/0-Cam、token、质量 g=1、PCA 绑定、块置换、条件） |
| `configs/correction_50ep.json` | 主协议（v3 六路 C5 Final） |
| `configs/correction_50ep_g1.json` | g=1 消融配置 |

## 运行命令（服务器，仓库根目录）

```bash
# 0) 一次训练集拟合：PCA（仅训练集 1024 帧 × 最多 128 块）+ 质量归一化（仅训练集局部统计）
./experiments/fusion/frozen_student_correction/run.sh pca

# 1) P/V 两条独立训练（各 50 轮；同 seed/epoch/index → 同相机子集/同随机流；配对初始化指纹核对）
./experiments/fusion/frozen_student_correction/run.sh train t0 v
./experiments/fusion/frozen_student_correction/run.sh train t0 p

# 2) 评测：O / O+P / O+V / O+P+V × 配置 conditions（clean、六个单相机、zero_cam、blur、dark、exposure、yaw ±3°）
./experiments/fusion/frozen_student_correction/run.sh eval t0
# 只评 0-Cam（不读图、不调图像编码器、不加载 PCA/质量归一化/DINO cache）
./experiments/fusion/frozen_student_correction/run.sh eval-zero t0
# 可选：仅 yaw 曲线
./experiments/fusion/frozen_student_correction/run.sh eval-yaw t0

# 3) 中断续训（同一输出目录；best/last/resume 均保留）
./experiments/fusion/frozen_student_correction/run.sh resume t0 v

# 4) g=1 消融（不加载质量归一化，V delta 不调制）
./experiments/fusion/frozen_student_correction/run.sh g1 train t0 v
./experiments/fusion/frozen_student_correction/run.sh g1 eval t0

# 5) 本机纯 CPU 自检
./experiments/fusion/frozen_student_correction/run.sh smoke
python -B full_training/tests/test_fsc_sixview.py
```

等价原始命令（`GPU` 用 0/1）：

```bash
python experiments/fusion/frozen_student_correction/train.py --fit-pca \
    --paths configs/paths.local.json --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \
    --out runs/fsc_pca --gpu 0
python experiments/fusion/frozen_student_correction/train.py \
    --paths configs/paths.local.json --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \
    --student t0 --head v --pca runs/fsc_pca/dino_pca_1024_64.npz --gpu 0 --out runs/fsc_t0/v
python experiments/fusion/frozen_student_correction/evaluate.py \
    --paths configs/paths.local.json --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \
    --student t0 --student-out runs/fsc_t0 --pca runs/fsc_pca/dino_pca_1024_64.npz \
    --gpu 0 --out runs/fsc_t0/eval
```

`configs/paths.local.json` 需要：`ditr_root`、`data_root`、`config`（DITR 图像配置）、`hf_cache`、
`t0_weight`；可选 `t3_weight`、`nuscenes_samples`（缺省在 `data_root/v1.0-trainval/sample.json`
或 `data_root/raw/v1.0-trainval/sample.json` 找 sample.json，用于逐场景混淆矩阵）。

## 产物

| 路径 | 内容 |
|---|---|
| `runs/fsc_pca/dino_pca_1024_64.npz` | PCA 均值/基/解释方差 + 绑定（层号、层数、input_hw、token_hw、token_dims、采样方式、feature_dims、代码 SHA） |
| `runs/fsc_pca/quality_norm.json` | 训练集局部统计 mean/std、count、fit_split=train、来源 provenance |
| `runs/fsc_t0/<p\|v>/model/model_best.pth` | 验证最佳头权重（评测读取） |
| `runs/fsc_t0/<p\|v>/model/model_last.pth` | 最后一轮头权重 + 该轮验证（保留） |
| `runs/fsc_t0/<p\|v>/model/model_resume.pth` | 覆盖式完整训练状态（优化器/调度/AMP/RNG/进度；正常完成后保留） |
| `runs/fsc_t0/<p\|v>/initial_parameters.json` | 配对初始化指纹（P/V 必须相同） |
| `runs/fsc_t0/<p\|v>/metrics.jsonl` | 每轮一行：步数/成功更新/AMP 跳过/空批/损失/实测 LR/验证 mIoU/mAcc/OA/逐类 TP-FP-FN/最佳轮/耗时/显存/PCA 解释方差/质量开关/层号/采样 |
| `runs/fsc_t0/eval/summary_<condition>.json` | 条件级：variants `o/op/ov/opv` × groups `all/inside/outside/raw6_front/raw6_other/raw6_outside` 的 mIoU/mAcc/OA/逐类；`changes`/`delta_*`；`projection` 覆盖率对账；`raw6.counts`；`io`（image_reads / image_encoder_calls / encoded_images）；`scene_confusion`（每 variant 每 scene_token 的 16×16 整数矩阵） |
| `runs/fsc_t0/eval/summary.json` | 汇总：权重、PCA/质量摘要、配对初始化、条件报告、协议与口径说明 |

## 本机已验证 / 未验证

**已验证（纯 CPU，合成输入；不代表真实 GPU/数据结论）**

- `python -m py_compile` 全部 FSC 源码与测试通过。
- `python full_training/experiments/fusion/frozen_student_correction/smoke.py` 通过：协议常量与
  g=1 配置一致、调度端点、9,296 参数、配对初始化、零等价/质量后调制/g=1 逐位、概率基准、
  merge_origin 只回填 probability/h、逐视角深度掩码与 views=[0] 回归、六路 reader raw6/单相机读 1 张/
  0-Cam 读 0 张、floor/bilinear 采样与不串视角、多视角折叠、局部质量统计与训练集拟合、增强/Mix3D、
  transform 配置（六路 + 纯点）、1 m 邻域、PCA 绑定（层号/采样/分辨率/代码 SHA 不一致均拒绝）、
  块置换、标签过滤、条件集合（zero_cam 物理跳过；`none` 不在 FSC 允许条件内）。
- `python -B full_training/tests/test_fsc_sixview.py`（21 项，含 T1–T16）通过：零初始化、掩码外不变、
  空掩码返回 z 本身、视角折叠、不串视角、inverse 回填与原始点自身属性、0-Cam 物理跳过与不依赖
  hf_cache、锥外/raw6_outside 逐格相等、覆盖率对账、盲区点数、相机子集单调、配对初始化与 P/V
  同子集、确定性、标签过滤与空批跳过（含源码接线检查）、质量 g=1/局部统计/训练集归一化、
  scene_confusion、多层 DINO 第 12/18/24 层、checkpoint best/last/resume、fp32 与 AMP 接线。

**未验证（必须服务器）**

- 真实 nuScenes 读盘、六路图像路径、上游 `ImageResize`/`ImageRandomHorizontalFlip` 对六列
  `image_coord` 的实际跟踪、`ToTensor`/`collect` 在六路图像下的批形状与内存。
- 真实 DINOv2-L/14 的 forward hook 取第 12/18 层 token、`vit.norm` 口径与 `get_image_feat` 末层
  形状（27×48×1024）；`torch.compile` 与 forward hook 的兼容性。
- T0 官方 Pointcept 纯点权重加载进 DITR 点算子壳的逐键校验；`--only-zero-cam` 且无头权重时的
  占位构造与纯点前向数值等价。
- 真实 GPU/AMP 下修正头数值、`quality_norm.json` 的实际数值分布与 g 对 blur/dark/exposure 的
  行为、CUDA 显存/吞吐（质量局部统计与多层 3072 维 token 采样的开销）。
- 全量 6,019 帧 × 多条件 × 四列 × 逐场景混淆的运行与真实覆盖率对账（预期六路 raw6 覆盖接近
  76.96%、FSC 掩码覆盖率 ≤ raw6 覆盖率；实际数待服务器回执）。
- `--student t3`：仍按配置显式报错，待 T3 权重就绪。

## 判读规则（沿用 §6.3，扩展四列）

1. 同学生 **O+P − O**（多一个纯点头够不够）→ **O+V − O+P**（主比较，图像相对纯点上下文的增量）
   → **O+V − O**（打开相机的部署收益）；`O+P+V − O` 为整包总增量。
2. 读 raw6 三区：`front` = clean 六路中 CAM_FRONT 可见；`other` = 任一路可见但前视不可见；
   `outside` = clean 六路全不可见（盲区）。raw6 是 clean 几何；yaw 下当前条件视锥可能与 clean
   raw6 不同，报告同时给出当前条件 `outside`（掩码全空点）与 raw6 三区。
3. 锥外/盲区若出现 O 与 O+V/O+P+V 预测变化 → 先查掩码/原始点属性回填；T8 断言要求当前锥外与
   clean raw6_outside 混淆矩阵逐格相等。
4. 0-Cam：`image_reads=0`、`image_encoder_calls=0`，所有 variant 与 O 逐位相同；`none` 不作为
   FSC 条件、也不当作 0-Cam 结果。
5. g=1 消融与主配置只差质量系数；主配置退化条件下 g 下降、clean 下 g 接近 1 的数值需真实回执
   核实，不能由本机合成测试推断。

## 与历史/其它实验的关系

- 旧 F2（`experiments/residual_head_gradient_isolation`）的改对/改错/净改对口径仅是报法来源，
  不是本组对照；本组 V−P 只在同学生内部比较，不把 T0/T3 差异算作修正头收益。
- `full_training/experiments/fusion/_ditr_base` 是 D0 六路复现基线（其 `none` 仍跑视觉编码），
  本包只复用其六路场景累积口径，不把 D0 `none` 当 0-Cam。
- 顶层 `experiments/fusion/frozen_student_correction/` 是早期骨架（旧 API）；生产实现只在本
  `full_training/.../frozen_student_correction/` 目录，`tests/test_frozen_student_heads.py` 仍只
  覆盖旧骨架，本包的回归由 `smoke.py` 与 `full_training/tests/test_fsc_sixview.py` 保护。

## 需决策/待确认的偏差

1. **质量包口径**：本实现按 2026-12-24 要求使用「局部图像窗统计 + 训练集 z-score + delta 后
   标量调制」，**没有**采用 09 计划里「4 个质量标量拼进 CorrectionHead context」的方案（那会
   改变 P/V 输入维度与参数量，违背等容量 9,296 约束）。质量只调制 V，P 不调制。
2. **多层特征**：主配置拼接第 12/18/24 层（3×1024→PCA 64），P/V 输入仍 128、参数 9,296 不变；
   若服务器显存/吞吐不足，可只改 `image.layers` 并重新拟合 PCA（contract 会强制一致）。
3. **`exposure` 强度**：增益 3.0 + 偏移 20.0、截断 [0,255]（整图，原生分辨率、归一化前），
   是本包对「过曝」的明确合成口径；若需更贴近夜间/眩光分布需另行预注册。
4. **walkers/prefetch** 沿用 16/2；六路多层与质量统计下的吞吐未实测，服务器先短链路确认。
