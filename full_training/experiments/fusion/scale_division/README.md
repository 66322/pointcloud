# 逐尺度分工｜同一有效行处理下的四组注入方案（50 轮 DITR D0 协议）

对应 [实验方案](../../../docs/EXPERIMENT_PROPOSALS.md) §6.1 **第二行**
「粗层和细层如何分工」：

> 同一有效行处理下比较原四层、固定最粗、粗层语义加最细层差异。40 cm 父格按原帧和相机分开，
> 有效子点跨至少两个块时，5 cm 层注入本点向量减父格均值。与相同投影容量直接注入本点的组对照。
> 记录每尺度投影行、薄结构、远距与吞吐。不能把历史最粗路由误读为最细。

- 直接对照：`experiments/fusion/_ditr_base`（D0）。四组各自**完整 50 轮**、互不共享权重，
  同一数据顺序、同一增强分布、同一初始化来源，评测口径一致。
- 只包含第 6 节这一行的四组；不引入第 3、4、5 节的方法，不改上游模型结构、数据读取、
  损失、优化器与评测口径。
- 历史层号（[实跑层号](../../../../docs/RESEARCH_PLAN.md)：最粗 40 cm 仅留一层 **81.59**、
  最细 5 cm 仅留一层 **79.04**）说的是「保留哪一层注入」，不能读成「最细层语义最好」。
  本组把它重写成显式注入计划，并在同一有效行处理下各自从空整网权重重训，不拿旧权重拼消融。

## 四组（`--treatment`）

| 组别 | 注入层（cm） | 最细 5 cm 层注入什么 | 40 cm 层 |
|---|---|---|---|
| `four_layer` | 40/20/10/5 | 本点赋值向量（上游原语义） | 池化到 40 cm 的图像特征 |
| `coarsest_only` | 40 | ——（不注入，残差恒 0） | 同上 |
| `coarse_semantic_fine_detail` | 40/5 | **本点向量 − 40 cm 父格均值**（父格按原帧+相机分开；跨 ≥2 视觉效果块才注入） | 同上 |
| `same_capacity_point` | 40/5 | **本点赋值向量**（与上一组**同一批**跨块有效行） | 同上 |

**能回答哪两句。** `X − coarsest_only`（X 为后两组）混有「多一次注入」的容量效应；
`coarse_semantic_fine_detail − same_capacity_point` 同行、同层、同参数量，只差送进投影的张量，
因此单独承担「差异项」的净效应。四组都保留全部四个 `proj_image_feat` 模块（未注入层输出恒零），
总参数量逐位相同；`install` 返回 `projection_parameters_total` / `projection_parameters_active`
（真正接数据的层），差量记进 `summary.json`。

**同容量对照的行口径（与 §6.1 文字的一处取舍，见「待决策偏差」）。** 同容量组只在
`coarse_semantic_fine_detail` **同样的跨块有效行**上注入本点向量，而不是在全部有效行上注入。
理由：若两组投影行数不同，`detail − point` 会同时混入行数差异，无法隔离差异项；smoke 逐位核对了
这一条（`same-capacity-input − detail-input ≡ 父格均值`）。

## 有效行处理（四组共用，可对照 F0′）

1. **池化侧（掩码最大池化）。** 图像特征只对**有效**子点做 max 归约；完全没有有效子点的父格
   图像特征置零。无效点不再把缺失向量带进父格。
2. **注入侧（仅有效行投影）。** 只有有效行进入 `proj_image_feat`；无效行残差恒为 0，
   不参与该层 BN 统计与梯度。空集合一律置零。
3. **单行 BN。** 恰好一行有效时用 running stats 前向且不更新统计量（沿用 F0′ 的写法；
   也避免 1 行 BN 在训练态抛异常）。
4. **有效性定义。** `image_mask & isfinite(coord) & 0 ≤ coord/patch < 特征图`。
   这一条与 F0′（只用 `image_mask` + 有限性）**有意不同**：本组要用「有效子点跨 ≥2 块」与
   「父格均值」，所以取「该点在自身相机里真正拿到图像特征」的口径；`image_mask` 是否已含边界
   检查未核实，见「未验证」。

## 40 cm 父格：按原帧 + 相机分开

- **父格**由真实父子索引链恢复：5→10、10→20、20→40 cm 三次池化的 `pooling_inverse` 逐级复合
  （与 `point_independent_correction/model.py:ancestor_cells` 同一假设与越界核对）。
- **分组键** = `(40 cm 父格, 原帧, 本点自身有效相机)`：
  - 原帧：有 `unmix3d_offset` 用 `unmix3d_offset`，否则 `offset` 分段，与上游 `assign_image_feat`
    划分点集的方式一致。Mix3D 会把两帧点云混进同一批，同一 40 cm 格可能横跨两帧，不能共用均值。
  - 相机：取**最后有效**的那一路（上游按相机列序覆盖赋值，第 6 路优先；§6.2「按上游代码最后
    有效相机赋值」）。同一父格、同一帧下不同相机的子点分别求均值。
- **跨块条件**：同一 `(父格, 原帧, 相机)` 内的有效子点必须落在 ≥2 个不同**视觉块**
  （`coord/patch` 取整后的 `row * W + col`）才注入；只有一块时本点向量与父格均值相同、
  差异项 ≡ 0，置零。
- 差异项 = `本点赋值向量 − 该组均值`，投影后加到 5 cm 层解码特征上。

## 记录什么

- **训练（每轮一行 `epochs.csv`）**：epoch、步数、更新数/AMP 跳过、训练总损失（上游只有一个
  CE+Lovász 总损失，分项未拆分）、实际 LR、验证 loss/mIoU/mAcc/OA、逐类 IoU/TP/FP/FN/支持数、
  最佳轮、训练/验证秒、每卡显存峰值，以及**逐层视觉统计**：
  - `enc{0..3}_{valid_ratio, contaminated_ratio, empty_ratio}`：进入该级池化的有效占比、
    污染簇（部分子点无效）、空洞簇（全部无效）；
  - `dec{0..3}_{rows, valid_rows, proj_rows, valid_ratio, res_norm, input_norm, gate_ratio,
    diff_norm}`：该层点数、有效行数/占比、**真正进入投影的行数**、注入残差范数、投影输入范数、
    跨块门控通过率、差异项范数。
  - `trajectory.jsonl` 每 20 步写当步数值；`first_step.json` 记录首步的逐层数值与装配审计。
- **评测**：三条件 × 单次恒等变换 + 原始点；总体与逐类指标、分层（全点、0–20/20–40/≥40 m、
  语义边界/内部、**薄结构类/其余**、视锥内/外）、逐帧耗时（均值/中位/P95、帧/秒）、
  峰值显存、`level_stats`（逐帧快照汇总的逐尺度投影行等）、150 场景混淆矩阵。
- **对比表**：`--compare` 把四组 × 三条件的 mIoU / 薄结构 / ≥40 m / 锥内 / 锥外 / 中位耗时 /
  逐层投影行数拼成 `comparison.json` + `.md`。

## 代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | 四组装配（`install`）、掩码最大池化、仅有效行投影、父格链与按帧/相机分组、差异项注入、逐层统计 |
| `train.py` | `--treatment` 训练入口；底座 `_ditr_base` 的循环薄封装（协议常量一个字不改） |
| `evaluate.py` | 三条件评测 + 逐尺度统计 + 薄结构/远距/锥内外 + 同协议对比表 |
| `smoke.py` | 纯 CPU 自检（15 项）：四组语义、父格分组、跨块条件、同容量对照、零初始化等价、参数量 |
| `configs/scale_division_50ep.json` | 协议常量、四组定义、父格/行数口径、逐层统计字段、评测分层、来源 |
| `run.sh` | 四组训练/续训、三条件评测、对比表、自检 |

## 命令（服务器，工作目录为仓库根）

```bash
# 0) 自检（无数据/GPU）：py_compile + 15 项 CPU 语义自检
bash experiments/fusion/scale_division/run.sh self-check

# 1) 四组各自 50 轮（单卡 12；双卡各 6 用 NPROC=2）
./experiments/fusion/scale_division/run.sh train four_layer
./experiments/fusion/scale_division/run.sh train coarsest_only
./experiments/fusion/scale_division/run.sh train coarse_semantic_fine_detail
./experiments/fusion/scale_division/run.sh train same_capacity_point

# 2) 中断后续训（同一 --out；每轮末覆盖 model/model_resume.pth）
./experiments/fusion/scale_division/run.sh resume coarse_semantic_fine_detail

# 3) 三条件评测（单次恒等 + 原始点）与对比表
./experiments/fusion/scale_division/run.sh eval four_layer
./experiments/fusion/scale_division/run.sh compare
```

等价原始命令（单组）：

```bash
torchrun --standalone --nproc_per_node=1 --master_port=29533 \
  experiments/fusion/scale_division/train.py --paths configs/paths.local.json \
  --config experiments/fusion/scale_division/configs/scale_division_50ep.json \
  --treatment coarsest_only --out runs/scale_division_50ep/coarsest_only

python experiments/fusion/scale_division/evaluate.py --paths configs/paths.local.json \
  --config experiments/fusion/scale_division/configs/scale_division_50ep.json \
  --treatment coarsest_only --condition clean --tta 1 --gpu 0 \
  --weight runs/scale_division_50ep/coarsest_only/model/model_best.pth \
  --out runs/scale_division_50ep/eval
```

`paths.local.json` 需要 `ditr_root`、`config`、`data_root`、`hf_cache`、`info`（与 D0 相同，
不需要 `weight`）。

## 协议对照（逐项照抄 D0，未改动）

| 项 | 值 |
|---|---|
| 上游 / 配置 | DITR `f66d1da` + 作者 nuScenes image 配置，不覆盖模型结构 |
| 卡与批量 | 优先单卡 12；`NPROC=2` 时双卡各 6，全局 12；组内统一布局 |
| 种子 | 24549500 |
| 初始化 | 整网空权重；DINOv2 ViT-L/14 从 `hf_cache` 离线加载后冻结 |
| 周期 | 50 轮，每轮普通验证（六路正常、恒等增强，每卡 1 帧，合并混淆矩阵） |
| 优化 | AdamW wd 0.005；OneCycleLR 50 轮总步数，pct_start 0.04 / div 10 / final_div 100 / cos；block 0.0002、其余 0.002；AMP 与 FlashAttention 用上游配置；不开 SyncBN |
| 增强 | 上游点/图像增强原样，Mix3D 0.8 |
| 损失 | 上游 CE + 多类 Lovász 各 1，不加辅助项 |
| 选模 | 六路正常输入普通验证全场 mIoU 最高（同分保留较早轮）→ `model/model_best.pth` |
| 权重留存 | 只留 `model_best.pth`；`model_resume.pth` 覆盖式，正常结束后删除 |
| 终评 | 6019 帧、批量 1、原始点回填；三条件各单次恒等，十组 TTA 另列 |

## 本机已验证（无数据、无 GPU、无上游源码）

```bash
$ cd experiments/fusion/scale_division
$ python -m py_compile model.py train.py evaluate.py smoke.py     # 通过
$ python smoke.py
smoke 通过（15 项）：
  - protocol-constants-and-four-treatments
  - treatment-plans-match-config
  - install-validation
  - masked-max-and-empty-zero
  - single-row-batch-norm
  - injection-semantics-per-treatment
  - parent-cell-frame-camera-cross-block
  - cross-block-gate-off-when-single-block
  - zero-projection-equals-point-path
  - parameter-accounting
  - level-stats-per-treatment
  - level-stat-columns-and-merge
  - install-forward-validity-and-grouping
  - coarsest-cell-chain
  - evaluate-strata-and-comparison
$ python train.py --self-check      # 同一套 15 项
$ python evaluate.py --self-check   # 同一套 15 项
```

`smoke.py` 用**最小 DITR 替身**（4 级两两合并的池化/反池化 + 带 BatchNorm 的
`proj_image_feat` + 分割头）验证语义，不验证真实精度。它逐位核对了：

- 四组「哪些层真的投影了行」：`four_layer` 四层都投、`coarsest_only` 只投 40 cm 层、
  `detail`/`point` 投 40 cm + 5 cm 层；
- 一个跨帧、跨相机、跨块的 40 cm 父格：注入行 = `{0,1,2,3} ∪ {8,9,10,11}`，
  差异项 = `本点向量 − 同 (父格,原帧,相机) 组均值`（帧或相机不同不会被并进同一个均值）；
- 同块子点（不跨块）在两组都**不注入**（空集合置零）；
- `same_capacity_point` 与 `coarse_semantic_fine_detail` 注入**同一批行**，两者输入之差恰好等于
  父格均值；四组投影参数量逐位相同，`detail`/`point` 的 active 参数为 `four_layer` 的一半、
  `coarsest_only` 为四分之一；
- 逐层统计：`four_layer` 的 `dec*_proj_rows = [4,8,16,32]`（全部有效行）、`coarsest_only` 为
  `[4,0,0,0]`、`detail`/`point` 为 `[4,0,0,8]` 且 `gate_ratio = 8/32`；
- **零初始化等价**：四个 `proj_image_feat` 线性层清零后，四组输出与「纯点反池化」的上游前向
  逐位相同（未注入层的死支路不产生任何旁路）；
- 单行 BN 用 running stats 且 `running_*` / `num_batches_tracked` 不变；
- `install_forward` 的有效性（有限性、图内边界、相机开关）、自身相机（最后有效）、
  视觉块编号（无相机 -1）、原帧分组（优先 `unmix3d_offset`，点数不符报错）；
- 40 cm 父格链的越界/缺索引报错。

## 未验证（需服务器核对）

| 项 | 现状与核对方法 |
|---|---|
| **真实上游契约** | `SerializedPooling`（`.reduce`、`pooling_parent`、`pooling_inverse`）与 `SerializedUnpooling`（`.proj`、`.proj_skip`、`.proj_image_feat`、`.traceable`）的字段名与语义**沿用了 F0′/F 两个参考实现**，上游源码不在本仓库，本机无法核对。核对：真实骨干上 `install` 不报「期望 4 级池化/反池化」、首步 `first_step.json` 的逐层统计量级合理。 |
| 池化/反池化层数与 dec 顺序 | 「4 次池化 + 4 次反池化、dec 顺序 40/20/10/5」沿用 F 组对 `f66d1da` 的核对结论；若真实骨干层数或顺序不同，`install`/`_coarsest_cells` 会报错而不是静默错配。 |
| `img_enc` 是否自报 `patch_size` | 协议 JSON 显式传 `image.patch_size = 14`（§2.2 的「14 像素图像块、27×48 网格」）；若编码器也暴露 `patch_size` 会**交叉核对**、不一致直接报错。真实 `FrozenDINOv2` 是否暴露该属性未核实（不暴露时只用协议值）。 |
| `data["image"]` 的形状 | `install_forward` 要求 5 维 `(B,V,3,H,W)`（`get_image_feat` 返回 `(B,V,1024,H,W)` 暗示输入是 5 维）。若上游实际给的是 `(B*V,3,H,W)`，会在第一步直接报错，需要按实际形状改 `install_forward` 的一处取值；未在真实数据上核对。 |
| `image_coord` 的单位 | 按**像素**处理（除以 `patch_size` 得到视觉特征图坐标），与 F 组 `point_validity` 的写法一致。若上游 `image_coord` 已经是特征图单位，边界检查与视觉块编号都会差一个 `patch` 因子；核对：`lab_block` 的最大值不应超过 27×48。 |
| `image_mask` 是否已含「图内」检查 | 本组的有效性多了一道 `0 ≤ coord/patch < 特征图`。若上游 `image_mask` 已含边界检查，这道检查是 no-op；若没含，少数 `image_mask=True` 但落在图外的点会被判无效。核对：首轮 `vis_valid_ratio` 与 F0′/历史六路覆盖口径（约 76.96%）比较；差异只影响这少数点，四组同口径。 |
| Mix3D 下的原帧分组 | 假设 `unmix3d_offset` 记录混合前各原始帧点数、且 `image_mask`/`image_coord` 与 `coord` 同序拼接。**未逐键核对上游 collate**，也未核实 Mix3D 是否同时混合图像。核对：首轮 `dec*_valid_ratio` 与验证集 clean 口径一致；若 `unmix3d_offset` 缺失则退回 `offset`（同一混合样本会被当作一帧，父格均值可能跨原帧，属口径退化，日志会体现）。 |
| 三个辅助键在真实 `Point` 里的处理 | `lab_own_camera` / `lab_frame_group` / `lab_block` 作为额外通道写进 data（与 F0′ 写 `lab_image_valid` 同一机制），只在最细层**未池化的父级**上读取。若上游对通道 dtype（int64）或序列化有额外限制，需要在 `install_forward` 改写；本机只验证了替身。 |
| 「最后有效相机」的覆盖顺序 | 按 §6.2「按上游代码最后有效相机赋值」实现为「相机列序中最后一个 mask=True 的视角」。真实 `assign_image_feat` 的循环方向未核实；若相反，父格分行会按第一有效相机，只影响跨相机子点的均值分组。 |
| BN 语义 | 单行投影用 running stats 且不更新，沿用 F0′；上游 `proj_image_feat` 是否就是 `Sequential(Linear, BatchNorm1d)`、`momentum/eps` 具体值未核对（代码只按 `isinstance(..., nn.BatchNorm1d/SyncBatchNorm)` 识别）。 |
| dec0 的父级图像特征来自哪次池化 | smoke 替身假设「dec0 的父级是 40 cm 层、其图像特征来自 20→40 cm 的掩码最大池化；dec3 的父级是最细层、图像特征是最细层原赋值」。真实骨干靠 `backbone.modules()` 的注册顺序推断（`enc` 在前、`dec` 在后），未在真实骨干上打印核对。 |
| DDP 与死支路 | `coarsest_only` 后三层、`detail`/`point` 的 10/20 cm 层用的是零输出死支路（`_keepalive`，训练态把参数留在计算图里）。这样在 `find_unused_parameters=False` 下不会报未使用参数；**未在真实 DDP 上实测**。核对：首轮无 "Expected to have finished reduction" 报错，`first_step.json.updated_parameters` 里能看到这些层的参数。 |
| AMP 下的数值 | 差异项与均值在 fp32 下算，投影仍走 autocast；视觉特征是 fp16。数值影响未测（参考 F 组的同类处理）。核对：首轮 `dec3_diff_norm` 与 `res_norm` 量级、`loss` 有限。 |
| 薄结构口径 | `thin_object` 按真值类（bicycle/motorcycle/pedestrian/traffic_cone/barrier）定义，**本项目口径、不是作者口径**；另保留 1 m 体素语义边界 `boundary`/`interior` 作补充。若审核要求几何口径（如局部 PCA 厚度），需要另加一层分层。 |
| 时间与资源 / 峰值显存 | 50 轮 + 每轮 6019 帧验证的实际墙钟、显存峰值、吞吐未知。请以首轮 `epochs.csv` 的 `train_seconds`/`val_seconds`/`peak_bytes_rank*` 与评测 `timing` 外推。**显存要按 D0 之上单独核对**：①「仅有效行投影」会把有效行的图像特征按行拷一份（与 F0′ 的 `valid_rows` 同源，`four_layer` 的 5 cm 层最贵）；②差异项与父格均值只在**跨块目标行**上升 fp32（非整张 N×1024），范数统计按 4096 行上限采样。若单卡 12 装不下，按 §2.1 用双卡各 6（全局 12 不变），不要改全局批量。 |
| 训练/评测未跑过 | 本机只有 CPU、无数据、无上游源码，`train.py`/`evaluate.py` 的完整路径**未实跑**；只做了 `py_compile` 与纯 CPU 语义自检。所有科研结论必须来自服务器实跑。 |

## 待决策偏差（需用户确认）

1. **同容量对照的行口径**：§6.1 写「与相同投影容量直接注入本点的组对照」。本实现让
   `same_capacity_point` 在**同一批跨块有效行**上注入本点向量（与 `detail` 组逐行相同），
   而不是在全部有效行上注入。理由：只有行相同，`detail − point` 才只含差异项；否则会混入
   "哪些行被注入"的差异。若审核要求「全部有效行直接注入」，改一行即可（`model.py` 里
   `_cross_block_unpool_forward` 的 `MODE_POINT` 分支改为 `target = keep`），但那时两组差值
   不再等价于差异项净效应，需要在 README 标注。
2. **有效性定义**比 F0′ 多了「图内」边界检查（用于「有效子点」与父格均值口径）。若希望与
   F0′ 完全同口径（只 `image_mask` + 有限性），去掉 `view_validity` 里的 `inside` 即可。
3. **薄结构**按类别定义（见「未验证」）。若希望几何口径，需要另加一层。

## 未实现 / 限制

- `--skip-vision`（none 条件下真跳过视觉编码）未实现，`none` 仍走上游 `get_image_feat`（与 D0 一致）。
- 不实现相机掉线增强、传播、生成、门控——本组只比较「哪几层注入、最细层注入什么」。
- 同一份权重不能跨组解释：评测按权重里记录的 `run_id`/组别校验，不符直接拒绝。
- `evaluate.py` 默认要求 6019 帧；子集调试需显式 `--allow-subset`，结果不可作科研结论。
- 本目录不产生任何科研结论；四组对照的价值取决于服务器实跑是否满足「协议对照」全部项目。
