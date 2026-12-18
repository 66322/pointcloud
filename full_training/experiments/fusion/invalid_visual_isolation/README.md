# F0′　无效视觉特征隔离（50 轮 DITR D0 协议，严格 2×2 + 历史组）

> **12 月 15 日硬件调整**　作者原记录为两卡各 6，项目优先单卡试 12。正式 D0、F0 与 F 直接对照保持相同卡数、每卡批量、全局 12 及种子。实测用训练入口的 `--probe-batch 12`，只做 3 次更新和 2 帧验证，最多 5 批。正式运行不要传此参数。

DITR 把六路相机的 DINOv2-L 特征按投影赋到点上，再在解码器跳连处逐层注入。一个点在某相机里
不可见（落在图像外、被遮挡、无掩码）时拿的是**占位（missing）向量**；这些无效行既可能污染
池化后的视觉特征（赋值侧），也可能污染解码层投影的 BatchNorm 统计与梯度（注入侧）。
本目录按 [EXPERIMENT_PROPOSALS §6.1](../../../docs/EXPERIMENT_PROPOSALS.md) 把两处拆成严格 2×2，
另保留历史 `masked_max` 组供回溯。主结论只使用 `original`、`masked_max_all_rows`、
`valid_rows`、`masked_max_valid_rows` 四个组；它们在同一条 50 轮 D0 协议下从头训练、互不共享权重，
并直接对照同协议 D0（`../_ditr_base`）。

## 一、五个组别

| 组别 | 池化（赋值侧） | 注入（解码器投影侧） | 空集合 | 无效行进 proj_image_feat / BN |
|---|---|---|---|---|
| `original` | 上游原赋值（无效点占位向量参与 max） | 全部行投影，残差加到所有点 | 不适用 | 是 |
| `masked_max` | 有效掩码最大池化 | 全部行投影后按有效掩码置零 | 置零 | 是（置零发生在投影之后） |
| `valid_rows` | 上游原赋值 | 只有有效行进入 `proj_image_feat`，无效点残差恒 0 | 不适用 | 否 |
| `masked_max_valid_rows` | 有效掩码最大池化 | 只有有效行进入 `proj_image_feat` | 置零 | 否 |
| `masked_max_all_rows` | 有效掩码最大池化 | 全部行投影，残差加到所有点 | 置零 | 是 |

`masked_max` 是历史组：有效掩码最大池化 + 全行投影后无效置零。它不属于严格 2×2 主效应。

- **"赋值"只指池化时图像特征的归约方式。** 五组的**逐点图像赋值**（`image_mask` + 上游
  missing 嵌入）完全相同，只改池化与注入两条轴 —— 这是与历史 F0 `valid_isolated` 的关键区别
  （后者还换了 `image_mask` 并去掉 missing）。
- 池化层要求上游 `reduce == "max"`，否则报错：用掩码 + 非 max 归约改的就不只是"掩码"了。
- 所有组别都会包一层池化/注入（对照组也要记录逐层统计）：`original` 组的池化和反池化都**直接
  调用上游 `forward`**，只从真实前后张量差异记录统计；数值等价已在 `smoke.py` 的最小替身上
  验证。真实服务器仍需核对上游字段契约。
- 真实安装路径按 `image_coord / patch` 检查特征图边界；缺少图像尺寸或 patch 元数据直接失败，
  不把 `grid_sample(padding_mode="border")` 的边界值当作有效视觉证据。
- 单行送 BatchNorm（`valid_rows` 组某级只有 1 个有效点、且处于训练态）时用 running stats
  前向且**不更新**统计量（沿用 F0 写法）；0 行时整层跳过投影。
- 4 级池化 / 4 级反池化**必须全部替换**，数量不符立即报错；对照组的池化保留上游 `forward`。
- **最粗一级池化的输出不会进入任何解码注入**：PTv3 解码从最粗层开始反池化，每级注入用的是
  "上一级池化的输出"（最细层用原始赋值），所以 `pool3 → L4` 的图像特征不会被注入，它的掩码
  差异只出现在逐层统计与赋值诊断表里（诊断表的 `injection.source` 会直接标出哪一级来自哪次
  池化，`raw` 表示最细层）。这不影响四组设计，但读表时不要把"4 级都替换了"误读成"4 级都起作用"。

## 二、与历史 F0（6 轮）的差异

| 项 | 历史 F0（`experiments/invalid_visual_feature_isolation/`，6 轮） | 本目录（F0′，50 轮） |
|---|---|---|
| 周期 / 协议 | 6 轮、seed 20261101、项目内部批次 | **50 轮 D0 协议**：单卡优先、全局 12、seed 24549500、空整网权重 + DINOv2-L 冻结、每轮普通验证、OneCycle 50 轮总步数 |
| 组数 / 权重 | 2 组（`valid_both` / `valid_isolated`），改了两处 | **4 组严格 2×2 + 1 个历史组**，主组各自完整 50 轮、互不共享权重，单变量可归因 |
| 逐点图像赋值 | `valid_isolated` 换 `image_mask`、去 missing（多改了一处） | 四组都保持原赋值，只动池化/注入 |
| 结果使用 | 历史六路 +0.506、13 类上升、20–40 m 与 ≥40 m 约 +0.90/+1.07、前视 +0.127、无图 +0.320 区间覆盖零（[RESEARCH_PLAN §23.4](../../../../docs/RESEARCH_PLAN.md)）。**两处同时改 + 6 轮**，不能把 +0.506 全归给 BN | 只用于设计参照；新对照全部同周期、同选模重建，不做"旧末轮 + 新最佳"拼消融，不用短训排名筛组 |
| 记录 | 每轮基本损失 | 每轮 + 每 20 步记录**逐层**进入投影行数、有效行占比、无效残差范数、投影输入均值/方差、池化污染簇/空洞簇比例 |
| 诊断 | 无（直接开训） | 先有 `--audit-assignment` 同权重重放：确认修正赋值是否真的改变有效点的有效特征（§6.1 第二步），**不分歧不出结论** |

历史 +0.506 的 95% 场景区间、以及"同时改两处"的局限按 §23.4 原样保留为历史事实，本目录不重算。

## 三、代码分工（不复制底座、不修改底座）

| 文件 | 职责 |
|---|---|
| `model.py` | 四组 `install`；池化（原赋值 / 掩码最大）与注入（全行 / 全行后置零 / 仅有效行）实现；逐点有效性；`LevelStats` 逐层统计 |
| `audit.py` | `--audit-assignment`：同权重、固定 150 帧、两次前向（原/修正赋值）比较掩码分歧、池化后差异、**有效特征不同数**；结论规则 |
| `train.py` | 单卡优先的 `torchrun` 训练入口：照抄 `_ditr_base/train.py` 骨架，只替换 `install` 与记录字段；`--treatment` 选组 |
| `evaluate.py` | 三条件评测（单次原始点）+ 逐层有效行 + `--pairs` 净改对（错转对/对转错、视锥内外、逐类）+ `--compare` 同协议对比表 |
| `smoke.py` | 纯 CPU 自检：四组语义、空集合置零、单行 BN 不更新、只有有效行进 BN、赋值诊断、净改对、协议常量 |
| `configs/f0_50ep.json` | 协议常量（逐项照抄 D0，不改）+ 四组定义 + 逐层统计字段 + 评测/诊断口径 |
| `run.sh` | 训练 / 续训 / 三条件 / 净改对 / 对比表 / 赋值诊断 / 自检 |

共享底座 **import 而不复制**：`paths.py` / `pipeline.py` / `setup.py` / `checkpoint.py` /
`record.py` 直接用 `../_ditr_base/` 的模块（同名模块以本目录优先，见各文件顶部 `sys.path`
顺序说明）。底座改了会影响本目录，反之不成立。

**底座接缝（静态核对，未改底座）**：`_ditr_base/setup.py` 的 `build_config` 读的是**协议体**的
顶层键（`seed`/`epochs`/`max_lr`/`weight_decay`/`param_group_keyword`/`mix_prob`/`block_lr`/
`scheduler`），这些键在 config JSON 的 `"protocol"` 下面，而底座自己的 `train.py`/`evaluate.py`
调用时传的是整份 JSON。本目录三个入口一律传 `protocol["protocol"]`（`train.py` 传 `body`，
`evaluate.py`/`audit.py` 传 `protocol["protocol"]`），因此不继承这个接缝；如果底座以后改成在
函数内部取 `protocol["protocol"]`，本目录的调用仍然成立（多传一层只影响取键位置，需要时同步）。

## 四、协议（取自 D0，一个字不改）

| 项 | 值 |
|---|---|
| 上游 / 配置 | DITR `f66d1da` + 作者 nuScenes image 配置（`paths.config`） |
| 物理卡 / 批量 | 项目优先单卡 12。作者双卡各 6 可显式指定 `NPROC=2`。组内统一布局 |
| 种子 | 24549500（每 rank 同 seed，数据顺序由 `DistributedSampler` 决定） |
| 初始化 | 整网初始权重为空；DINOv2 ViT-L/14 由 `hf_cache` 离线加载后冻结（eval、无梯度） |
| 周期 / 选模 | 50 轮、每轮普通验证（恒等增强、六路正常）；按普通验证全场 mIoU 选模 |
| 优化 | AdamW wd 0.005；OneCycleLR 以 50 轮总步数构建（pct_start 0.04 / div 10 / final_div 100 / cos）；`img_enc\|block` 组 0.0002、其余 0.002；AMP |
| 损失 / 增强 | 上游 CE + Lovász 各 1；点/图像增强全部用上游；Mix3D 0.8；关闭同步 BN |
| 验证 / 终评 | 每轮 `data.val` 普通验证。终评按 `clean` / `only_front` / `none` 分列，批量 1，原始点回填计分 |

`smoke.py` 与 `train.py/evaluate.py --self-check` 逐项核对上表常量；改协议会直接失败。

## 五、赋值诊断（`--audit-assignment`）

**要回答的**：修正赋值（掩码最大池化）会不会改变**有效点**拿到的有效特征？如果不会，把历史
F0 的差异归给赋值就没有先验依据，单独拆赋值不必再排训练；如果会，四组 2×2 才必须分开训练。

**做法**：同一份已有权重（默认 `paths.weight` 的作者兼容权重，也可 `--weight` 指 D0 或本目录
任一组的最佳权重）；`eval()` + `inference_mode`，**不训练、不改权重**；固定 `cfg.data.test`
数据集顺序的**前 150 帧**（不随机、不按结果挑选）；每个片段跑两次前向，唯一差别是池化归约
（图像编码器只跑一次，第二遍复用第一遍已算的 `img_enc` 输出），池化索引只依赖坐标，两次按
调用顺序、按张量对象对齐（层级对应不猜）。逐级记录：

- 有效行比例；原始与修正**掩码分歧数**（污染簇 = 部分子点无效；空洞簇 = 全部子点无效）；
- **池化后差异**（行数、比例、平均/最大绝对差）；
- **有效特征不同数**：有效点在两种赋值下注入残差不同的个数；
- 无效点残差范数；"全行投影"与"只投影有效行"在 eval 下的口径一致性检查。

**结论规则**：全级"有效特征不同数"为 0 → 明确写"赋值修正不改变有效点的有效特征，在此权重上
把差异归给赋值无依据"，不输出其它结论；否则报告受影响有效点数与占比。结论只对本次权重与
150 帧成立，不外推。产物：`<$RUNS/audit>/summary.json`、`levels.csv`、`status.json`。

## 六、记录字段

**训练**（`epochs.csv`，每轮一行；`trajectory.jsonl` 每 20 步一行）在 D0 全部字段（100 列）
之外新增 41 列（合计 141 列，逐列校验唯一）：

| 组 | 字段（4 级 ×） | 含义 |
|---|---|---|
| batch | `vis_valid_ratio` | 每个 batch 逐点视觉有效占比 |
| enc（池化侧） | `valid_ratio` / `contaminated_ratio` / `empty_ratio` | 进入该级池化的点有效比例；部分子点无效的簇比例（原赋值下这些簇的池化值含占位向量）；全部子点无效的簇比例（修正赋值下置零） |
| dec（注入侧） | `rows` / `proj_rows` / `valid_ratio` / `invalid_res_norm` / `invalid_proj_norm` / `proj_in_mean` / `proj_in_var` | 该级细层点数；**真正进入 `proj_image_feat` 的行数**；有效行占比；**加到无效点上的残差范数均值**（掩码/隔离组构造为 0）；置零前无效行投影结果范数（只有全行投影组有值）；**投影层输入张量的均值/方差**（判 BN 统计是否被污染） |

`summary.json` 另记：组别定义、`install` 审计（4/4 层级、两条轴取值）、最佳轮与验证指标、
末轮逐层统计、协议与来源、`*_note`（训练损失只有上游总损失、验证 loss 不是训练目标）。首批真实 batch 的 `image`/`image_coord`/`image_mask` 形状与 patch 网格边界比例另写入 `input_audit.json`。

**评测**（`<$out>/<treatment>/<condition>/summary.json`）：D0 口径的全部指标 + `level_stats` +
`strata`（含 `frustum_in/out`）。**净改对**（`<$out>/<treatment>/pairs/summary.json`）：
`pairs` 里每个 `A:B` 有 `wrong_to_right` / `right_to_wrong` / `net`，并按 `frustum_in/out`、
逐真值类分列；同一权重、同一原始点、同一次前向。

## 七、命令（服务器，工作目录为仓库根）

`paths.local.json` 需要 `ditr_root`、`config`、`data_root`、`hf_cache`、`info`；`weight` 只在
赋值诊断的默认权重里用到（本组训练不加载任何整网权重）。

```bash
S=experiments/fusion/invalid_visual_isolation/run.sh

# 0) 自检（无数据 / GPU）
$S self-check

# 1) 四组主组训练（各自完整 50 轮，互不共享权重；可以按 GPU 排队顺序逐组启动）
$S train original
$S train masked_max_all_rows
$S train valid_rows
$S train masked_max_valid_rows
# 中断后续训（同一 RUNS/<treatment>，每轮末覆盖 model_resume.pth）
$S resume valid_rows

# 2) 三条件评测（单次恒等变换 + 原始点，符合 §2 口径）
$S eval original
$S eval masked_max_all_rows
$S eval valid_rows
$S eval masked_max_valid_rows
# 任意一组单独条件 / 十组 TTA（另列，不进主表）
$S eval-one valid_rows clean 1
$S eval-one valid_rows only_front 10

# 3) 净改对（同权重、同原始点；clean:none 与 only_front:none）
$S pairs valid_rows

# 4) 四组同协议对比表（读已有的 summary.json，不重跑）
$S compare        # -> $RUNS/eval/comparison.json / comparison.md

# 5) 赋值诊断（默认 paths.weight；也可指定权重与帧数）
$S audit
$S audit runs/f0_isolated_50ep/valid_rows/model/model_best.pth 150
```

等价的原始命令（单组）：

```bash
torchrun --standalone --nproc_per_node=1 --master_port=29532 \
  experiments/fusion/invalid_visual_isolation/train.py --paths configs/paths.local.json \
  --config experiments/fusion/invalid_visual_isolation/configs/f0_50ep.json \
  --treatment valid_rows --out runs/f0_isolated_50ep/valid_rows

python experiments/fusion/invalid_visual_isolation/evaluate.py --paths configs/paths.local.json \
  --config experiments/fusion/invalid_visual_isolation/configs/f0_50ep.json \
  --treatment valid_rows --condition clean --tta 1 --gpu 0 \
  --weight runs/f0_isolated_50ep/valid_rows/model/model_best.pth \
  --out runs/f0_isolated_50ep/eval

python experiments/fusion/invalid_visual_isolation/audit.py --audit-assignment \
  --paths configs/paths.local.json \
  --config experiments/fusion/invalid_visual_isolation/configs/f0_50ep.json \
  --gpu 0 --out runs/f0_isolated_50ep/audit
```

链路验证可用 `--epochs 1`（调度仍按协议 50 轮总步数构建，`summary.status` 写
`completed_short_run`、`full_protocol=false`，**不能当科研结果**）。

## 八、本机已验证（无数据、无 GPU、无上游源码）

```bash
$ cd experiments/fusion/invalid_visual_isolation && \
  python -m py_compile model.py audit.py train.py evaluate.py smoke.py smoke.py   # 通过
$ python smoke.py
smoke 通过：
  - protocol-constants-and-four-treatments
  - treatment-axes-2x2
  - install-validation
  - original-is-numeric-identity
  - masked-max-and-empty-zero
  - level-stats-per-treatment
  - single-row-batch-norm
  - only-valid-rows-enter-bn
  - install-forward-validity
  - level-stat-columns-and-merge
  - audit-assignment-replay
  - evaluate-pipelines-strata-net-correction-compare
共 12 项（纯 CPU，无 GPU / 数据 / 上游源码）
$ python train.py --self-check      # 同一套 12 项通过
$ python evaluate.py --self-check   # 同一套 12 项通过
```

`smoke.py` 用最小 DITR 替身（4 级池化/反池化 + 带 BatchNorm 的 `proj_image_feat`）验证了：

1. 协议常量与 D0 一致（50/6/2/12/24549500/6019/0.002/0.0002/0.04-10-100-cos/wd 0.005/Mix3D 0.8/关 SyncBN/空初始权重/DINOv2-L 冻结/三条件/十组 TTA/4 组/逐层统计列）。
2. 四组 2×2 取值与 config 一致；未知组别、层级数≠4、`reduce != max`、重复装配都报错。
3. `original` 组与未改动的上游前向**数值一致**（对照组真走原路径，只多记录）；其余三组与它不同（机制确实生效）。
4. 掩码最大池化只在有效子点取 max、**空集合置零**；原赋值在同一份特征上会被无效点主导。
5. 逐层统计自洽：全行组 `proj_rows == rows`、隔离组 `proj_rows == round(valid_ratio × rows)`；隔离/掩码组无效残差为 0、原注入组 > 0；只有全行组有 `invalid_proj_norm`。
6. **单行送 BN**：训练态不抛异常、running stats 与 `num_batches_tracked` 都不变；全行组即使只有 1 个有效点也会把全部行送进 BN。
7. **只有有效行进入 BN**：隔离组 running stats 只反映有效行（与按有效行算出的期望值一致）；全行组被无效行污染。
8. `install_forward` 从 `image_mask`/`image_coord` 写有效性；缺字段、形状不符、非有限投影坐标的处理符合预期。
9. 赋值诊断：两次前向的层级对应正确（`source = {0:2, 1:1, 2:0, 3:raw}`，按张量对象匹配）；全有效数据下池化差异与有效特征不同数都为 0、结论规则给出"缺少依据"；含无效点时两者都 > 0、最细层仍为 0；`injection_inconsistent == 0`。
10. 评测：三条件 TTA 管道、分层掩码互斥完备、净改对计数（含视锥内外/逐类）、`--compare` 读取拼表。

## 九、未验证（需服务器核对，逐条）

| 项 | 现状与核对方法 |
|---|---|
| 上游 `SerializedPooling` 是否独立归约 `image_feat` | 本实现沿用历史 F0 的做法（池化前 `pop("image_feat")`、之后还原），F0 在真实 DITR 上跑过 6 轮是间接证据，**本次未在服务器核对**。核对：`masked_max` 组首轮 `dec*_proj_in_mean` 与 `original` 组不同、且不报 `KeyError: image_feat`。 |
| 上游 `Point` 对未知键 `lab_image_valid` 的处理与序列化 | 依赖"由 data 字典构造 Point、未知键随序列化一起置换"。F0 实跑是间接证据；**未核对上游是否逐键校验**。核对：首轮 `vis_valid_ratio` 应约等于六路投影覆盖（历史参考 76.96%），若接近 0 或 1 说明键丢失/错位。 |
| 池化结果里 `pooling_inverse` / `pooling_parent` 的字段名与语义 | 与 F0 一致；未逐字段核对上游（`masked_max`/`original` 池化包装都依赖它）。报错会直接抛出，不静默降级。 |
| `SerializedUnpooling` 注入公式与 `traceable` | 本实现对 `original` 组**重写**了与上游逐行等价的注入（`parent.feat + point.feat[inverse] + proj_image_feat(image_feat)`）以附加统计；`smoke` 用替身证明了等价，**真实上游是否还有别的项未核对**。核对：`original` 组首轮 loss 应与同协议 D0 同量级、`dec*_proj_rows == rows`。 |
| `proj_image_feat` 的实际结构 | 实现兼容 `nn.Sequential` 与单层；若含跨行运算（非 BN 的跨行统计），赋值/注入分离不严格——赋值诊断会给出 `injection_inconsistent > 0` 警告。 |
| `image_mask` 是否已含"落在特征图内" | 有效性定义为 `image_mask.any(-1) & isfinite(image_coord).all(-1)`，没有再用特征图尺寸做边界检查（那需要额外跑一次图像编码器）。与历史 F0 的定义可能差少数点；核对：`paths.weight` 权重下跑 `audit`，`vis_valid_ratio` 与历史六路覆盖 76.96% 对比。 |
| Mix3D 下有效掩码语义 | Mix3D 在 collate 内混合两帧；假设 `image_mask`/`image_coord` 与 `coord` 同序拼接（同一 collate 对逐点键一致处理）。**未逐键核对上游 collate**。核对：首轮 `vis_valid_ratio` 与验证集 clean 下的比例一致（Mix3D 只是拼接，不改变比例）。 |
| 单行 BN 在 DDP / AMP 下的行为 | 单行分支用 `F.batch_norm(..., training=False)`（fp32 running stats），且不更新统计量。两卡各自独立、无 SyncBN；**未实测**。核对：`trajectory.jsonl` 里出现 `dec*_proj_rows == 1` 的步、训练不报 BN 错误、`assert_replicas_consistent` 不触发。 |
| 显存 | 训练比 D0 多：逐层统计每步约 8–20 次张量标量同步（~1–2% 步时）；赋值诊断每片段两次前向并缓存 4 级池化图像特征（1024 通道、150 帧）。**均未在服务器实测**，按首步 `peak_gpu_bytes` 与诊断 `peak_gpu_bytes` 记录。 |
| 兼容权重加载 | 诊断默认读 `paths.weight`：`load_weight_state` 兼容 `state_dict`/`model`/直接 state_dict 三种文件并去 `module.` 前缀、`strict=True`。历史运行用兼容权重是 859 项 strict 匹配，但那是另一条加载路径，**本次未核对键数**。 |
| 十组 TTA 的 transform 语义 | 沿用底座写法（`RandomScale` 固定尺度 + `RandomFlip`），作者 `test_cfg.aug_transform` 的实际写法与图像/像素同步细节同 D0 一样**未核实**；主表用 `--tta 1`，不受影响。 |
| 跨目录对比 D0 | `--compare` 只汇总本目录四组（同协议、同评测代码）。与 D0 的对比需把 `../_ditr_base` 的同条件 summary 人工并表；`none` 条件不是独立纯点头（视觉编码仍前向、点上走 missing），净改对只回答"同一权重下图像注入的净纠错量"。 |
| 数据划分与点数 | 沿用上游 `data_root` 与作者配置；本仓库未在服务器核对 train/val 帧数、逐轮实际数据量与有效点数（`epochs.csv` 记每卡步数与验证点数，训练侧点数见 `trajectory.jsonl`）。 |

## 十、未实现 / 不做

- 不做框架化：没有方法注册表、动态补丁拼装、配置继承；四组就是四个函数与一个 `install` 分派。
- 不保存每轮权重、不保存逐点预测；只留 `model_best.pth`（覆盖式 `model_resume.pth` 正常结束后删除）。
- 不做 `--skip-vision`（D0 也没有）；不做组别间共享权重、不做"旧末轮 + 新最佳"拼消融。
- 本目录不产生科研结论：结论取决于服务器实跑是否满足全部协议项，以及赋值诊断在真实权重上是否出现分歧。
