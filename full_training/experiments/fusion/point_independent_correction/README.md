# F 组｜点云始终给出完整预测，图像只修正自己看得到的点

> 2026-12-25 更新　V3 的 E02 已见训练启动日志，成绩待回传。[按原协议比较 E01](../../../../docs/EXPERIMENTS.md#running)。先查同一次前向的 `comparison.transitions` 与 `comparison.hard_checks`。`closed_vision` 与 `point_head` 共用预测。后续研究按[修订方案](../../../../docs/EXPERIMENT_PROPOSALS.md#revision-1225)另行设计。

> **12 月 15 日硬件调整**　作者原记录为两卡各 6，项目优先单卡试 12。正式 D0、F0 与 F 直接对照保持相同卡数、每卡批量、全局 12 及种子。实测用训练入口的 `--probe-batch 12`，只做 3 次更新和 2 帧验证，最多 5 批。正式运行不要传此参数。

**对应 `docs/EXPERIMENT_PROPOSALS.md` §6.2（F 组五步）**，直接对照是 **D0**
（`experiments/fusion/_ditr_base`，同一协议、同一 seed、同一数据与评测口径）。
本目录只实现 F，**不改**上游 DITR、不改 D0 的协议常量、不训练、不提交 git。

---

## 1　研究问题

DITR 把图像特征直接加到四级解码点特征上（`SerializedUnpooling.proj_image_feat`）。这样：
没有图像的点/区域也会被同一套融合头改写。历史证据（`docs/RESEARCH_PLAN.md` §23.5）：

- F2：同一次前向里图像净改对 **127,255** 点（改对 256,270、改错 129,015）——图像确实在起作用；
- 区域融合在仅前视下：前视锥内 +1.222、**锥外 −3.554**、全场 −2.702——融合会削弱覆盖外能力。

F 组要回答三个**分开**的问题（§6.2 表）：

| 问题 | 直接比较 | 本目录提供的数据 |
|---|---|---|
| 系统是否更好 | F − D0（正常 / 仅前视 / 无图） | `outputs.fused` 三条件；D0 用同协议评测 |
| 打开图像本身有多少价值 | 同一 F 权重、同一次点前向：修正后 vs 点头 | `comparison.transitions`、`comparison.changes` |
| 点云是否被联合训练削弱 | F 点头 vs 独立纯点参照 | `outputs.point_head`；严格归因需另训同种子纯点 |

---

## 2　方法（§6.2 五步逐条）

1. **纯点决策路径。** 4 个 `SerializedUnpooling` 的 `proj_image_feat` 换成 `nn.Identity()`、
   `forward` 换成纯点 unpool（`proj + proj_skip + feat[inverse]`，**不读 image_feat**）；
   完整保留纯点解码路径得到 16 类点预测 `z = seg_head(feat_5cm)`。编码/解码参数一起训练。
   没有图像时可直接只跑这条路径（`forward_point_only` / `--skip-vision`）。
2. **四层视觉证据。** 从解码器 40/20/10/5 cm 四层取点特征（通道 **256/128/64/64**，
   来自上游 `dec_channels=(64,64,128,256)+[512]` 与 `for s in reversed(range(num_stages-1))`）；
   按原帧与原始点对应收集**逐点**视觉特征（上游 `get_image_feat` + `assign_image_feat`，
   1024 维；无图点严格取 0，不引入可达的 missing 嵌入），保留逐点支持（有效视角数）；
   父格用**掩码最大池化**（只用有效子点，空集合为 0）；各层点/图各投影到 **32 维**，
   投影层是 `LayerNorm + Linear`、**只对有效行做投影**（逐行 LN，缺图样本不进任何批统计）；
   按真实父子索引 `to40 = inv2[inv1[inv0]]`、`to20 = inv1[inv0]`、`to10 = inv0` 映回最细层。
3. **修正头 + 门控。** 四对 32 维（点 32 + 图 32）× 4 = **256** → `256→64→16`（GELU）得 `δ`，
   末层零初始化；单点门控 `g = sigmoid(Linear([64 维隐向量, 点头熵(stop-grad), 有效视角数/6]))`，
   偏置初始 0。**不含**传播、生成/补全、相机掉线增强。
4. **逐点修正。** `F = z + m · g · δ`，`m` 取**本点自身**有效掩码（`image_mask & 坐标有限 & 图内`；
   父格有图不等于子点有图）；修正后不跨点传播。分片/原始点回填时**先各自保留 F 与 z 的概率**，
   回填后按原点自身掩码选择（十组 TTA 每组同样约束），原始锥外点永远取点头。
5. **双损失。** `loss = criteria(F_logits, seg) + w × criteria(z_logits, seg)`，两项均为上游
   **CE + Lovász**（`model.criteria`，各权重 1），`w` 默认 **0.5**（候选权重，可配，
   在 config/README 同步标注）。epochs.csv 分别记录融合项、纯点项、加权纯点项与总损失。

### 关键张量形状

| 张量 | 形状 | 说明 |
|---|---|---|
| 输入点 | `N5 × 3` / `N5 × 4` | 5 cm 网格点，`N5 = len(data["coord"])` |
| 解码四层点特征 | `N40×256, N20×128, N10×64, N5×64` | 40/20/10/5 cm |
| 逐点视觉特征 | `N5 × 1024` | 上游"最后有效相机"赋值；无图点 0 |
| 四层池化视觉 | `N40/N20/N10/N5 × 1024` | 掩码最大池化，空集合 0 |
| 修正头输入 | `N5 × 256` | 4×(点 32 + 图 32) |
| 隐向量 / δ / g | `N5×64` / `N5×16` / `N5×1` | δ 末层零初始化 |
| 输出 | `N5 × 16` ×3 | `seg_logits`(F) / `point_logits`(z) / m=0 即 z |

**修正头参数量 = 174,483**（点投影 17,536 + 图投影 139,392 + 隐层 16,448 + δ 1,040 +
门控 67）。相对 D0 同时**去掉** 4 个 `proj_image_feat`（约 525,824 参数），整网可训练参数
在启动日志与 `summary.parameters.trainable_total` 记录（服务器实测）；`smoke.py` 用合成骨干
交叉核对参数公式。

---

## 3　与 D0 的差异（只列影响计算的）

| 项 | D0 | F |
|---|---|---|
| 解码图像注入 | 4 级 `proj_image_feat` 加法 | 去掉（Identity + 纯点 unpool） |
| 图像→点 | 每级直接加到解码特征 | 只进修正头，作用于**有图的本点** |
| 损失 | CE+Lovász（融合） | CE+Lovász(F) + 0.5×CE+Lovász(z) |
| 掩码 | 无 | 本点自身有效掩码 `m`；锥外零改动 |
| 选模 | 普通验证全场 mIoU（F 的预测） | 同（协议不变） |
| 协议常量 | 50 轮 / 单卡优先 / 全局 12 / seed 24549500 / DINOv2-L 冻结 / AdamW wd .005 / block 2e-4 其余 2e-3 / OneCycle .04-10-100-cos / Mix3D .8 / 关闭 SyncBN / 每轮验证 / 终评 6019 帧 | **逐项沿用，未改** |

本机用脚本逐字段比较过：`configs/f_group_50ep.json` 的 `protocol` 与 `eval` 块和 D0 配置
**完全相同**，`validation_frames=6019` 相同；只有 `id`、`baseline.note` 与新增 `fusion` 块不同；
`train.py --self-check` 会断言 50/6/2/12/24549500/6019/2e-4/2e-3/0.04/10/100/cos/0.8/空权重/
`vit_large_patch14_dinov2` 冻结/十组 TTA 与 D0 一致。

---

## 4　三项输出与三张比较表

同一次点前向同时返回（`model(batch)`）：

- `seg_logits` = **修正后 F**；
- `point_logits` = **点头 z**；
- **关闭视觉（m=0）** 与 `point_logits` **是同一张量**：`m=0` 时 `z + 0·g·δ` 逐位等于 z，
  不需要第二次前向，也不靠"δ 恰好很小"。评测会断言三条输出的混淆矩阵逐元素一致。

评测（`evaluate.py`）产出：

1. **F − D0**：`outputs.fused` 三条件的 overall/逐类/分层指标，与 D0 同条件评测相减；
2. **F vs z**：`outputs.point_head` + `comparison.transitions`（错转对 / 对转错 / 错转另一错 /
   错保持错 / 净纠错）+ `comparison.changes`（锥内/锥外改动点数，锥外**必须为 0**，否则直接失败）；
3. **z vs 独立纯点参照**：`outputs.point_head`（另需 P0/纯点同协议成绩；本目录不训练纯点，
   严格归因需要同种子同数据纯点训练，只能作系统参考）。

另记录：每层 `rows / valid_rows / valid_row_ratio`（有效行占比）、门控 10 箱直方图（m=1 点）、
门控均值、F 与 z 的分层 mIoU 差、逐场景混淆矩阵、耗时与显存。
`layers` 与 `gate` 在十组 TTA 上**累加统计**（有效行占比按行加权、直方图给归一化版本），
单次恒等评测（`--tta 1`）时就是该条件下的一次统计。

**归因限制**（§6.2/§10.3）：

- F 同时改了融合位置、有效行处理、归一化与点头监督，**F − D0 只能支持整个设计**；
  要分离原因需按同一 F 结构做 50 轮消融（去掉点头额外监督 / g 固定 1 / 等容量几何修正替代图像）；
- 视觉开关是**同权重即时贡献**，不能说明图像是否帮助了训练（那要用同条件纯点参照）；
- 历史 82.48 是作者兼容权重复评、作者 83.1/83.06 是作者结果，三者都不替代 D0；
- 短训/中断（`--epochs`）只能验证链路，不能当科研结果。

---

## 5　产物与记录

训练（`--out` 下）：`model/model_best.pth`（验证最佳，只留它）、`model/model_resume.pth`
（覆盖式，正常结束后删除）、`epochs.csv`、`trajectory.jsonl`、`scene_confusion.npz`、
`summary.json`、`status.json`、`config.py`、`first_step.json`、`train.log`。

`epochs.csv` 在 D0 列的基础上新增：
`train_fused_loss / train_point_loss / train_point_loss_weighted`
（`train_total_loss` = 真实优化目标，`train_main_loss` = 融合项，两者不再同值）、
`val_point_miou / val_point_macc`（同一次前向的点头验证，不额外前向）、
`layer_rows_* / layer_valid_*`（四层行数与有效行数）、`gate_mean / corrected_points / outside_changes`
（`outside_changes` 每个 epoch 都应为 0；模型内部也硬校验）。

评测（`<out>/<condition>/`）：`summary.json`（`outputs.fused / point_head / closed_vision`、
`comparison`、`layers`、`gate`、`frustum`、分层、逐类、逐场景、耗时/显存/参数）、
`status.json`、`eval_config.py`。

---

## 6　命令（服务器，仓库根目录）

```bash
# 0) 本机/服务器自检（纯 CPU，无需数据与 GPU）
bash experiments/fusion/point_independent_correction/run.sh self-check
#    等价：python -m py_compile {model,evaluate,train,smoke}.py
#          python smoke.py
#          python train.py --self-check
#          python evaluate.py --self-check

# 1) 双卡训练（50 轮，每轮验证；需要 configs/paths.local.json）
bash experiments/fusion/point_independent_correction/run.sh \
  train runs/ditr_f_point_independent_correction_r01

# 2) 中断续训（同一 --out）
bash experiments/fusion/point_independent_correction/run.sh \
  resume runs/ditr_f_point_independent_correction_r01

# 3) 三条件评测（默认十组 TTA；clean / only_front / none）
bash experiments/fusion/point_independent_correction/run.sh \
  eval runs/ditr_f_point_independent_correction_r01 10

# 4) 单条件；以及 none 下"直接只跑纯点路径"（应与全前向的 z 数值一致）
bash experiments/fusion/point_independent_correction/run.sh \
  eval-one runs/ditr_f_point_independent_correction_r01 only_front 1
bash experiments/fusion/point_independent_correction/run.sh \
  eval-none-point runs/ditr_f_point_independent_correction_r01 1
```

等价的原始命令：

```bash
torchrun --standalone --nproc_per_node=1 --master_port=29532 \
  experiments/fusion/point_independent_correction/train.py --paths configs/paths.local.json \
  --config experiments/fusion/point_independent_correction/configs/f_group_50ep.json \
  --out runs/ditr_f_point_independent_correction_r01

python experiments/fusion/point_independent_correction/evaluate.py \
  --paths configs/paths.local.json \
  --config experiments/fusion/point_independent_correction/configs/f_group_50ep.json \
  --weight runs/ditr_f_point_independent_correction_r01/model/model_best.pth \
  --condition clean --tta 10 --gpu 0 \
  --out runs/ditr_f_point_independent_correction_r01/eval
```

`paths.local.json` 与 D0 共用同一份（`ditr_root`、`config`、`data_root`、`hf_cache`、`info`），
**不需要** `weight`：F 从头训练，评测读 `model_best.pth`。链路验证可加 `--epochs 1`
（调度仍按协议 50 轮构建，`summary.status=completed_short_run`、`full_protocol=false`）。

---

## 7　本机已验证（无数据、无 GPU）

```bash
$ cd experiments/fusion/point_independent_correction
$ python -m py_compile model.py evaluate.py train.py smoke.py          # 通过
$ python smoke.py
F 组纯 CPU 自检：
  - delta-zero-init-and-fused-equals-point
  - gate-range-and-bias-init
  - no-image-fused-equals-z-and-point-only
  - outside-zero-change-with-random-delta
  - level-shapes-and-parameter-count
  - masked-max-pooling-and-ancestor-composition
  - only-valid-rows-projected-and-row-layernorm
  - dual-loss-fused-plus-half-point
  - evaluation-select-and-transition-helpers
  - frame-outputs-backfill-and-mask-selection
全部通过（10 项）
$ python train.py --self-check       # 协议常量 + 上述 10 项
$ python evaluate.py --self-check    # 上述 10 项
```

`smoke.py` 用**合成的层级 Point**（16→8→4→2→1 五级编码、四级解码、假的 `get_image_feat` /
`assign_image_feat` / `Point` / `SerializedUnpooling`）验证：δ 零初始化 ⇒ F 逐位等于 z；
m=0 批次 F 等于 z 且 `forward_point_only` 也等于 z；随机化 δ 后改动只落在 m=1 的点、锥外
改动为 0 且锥外 logits 逐位相同；门控在 (0,1) 且偏置为 0；四层行数 `[2,4,8,16]` 与通道
`(32,16,8,8)`、修正头 256→64→16、参数量与手算一致；掩码池化空集合为 0、祖先索引组合与
手算一致；未观测行喂 NaN 不影响输出（证明"只对有效行投影"）；总损失 = 融合项 + 0.5×纯点项；
评测的 `select_by_mask / transition_counts / change_counts` 口径正确；`frame_outputs` 的
分片 → 质量归一化 → `inverse` 回填 → 按原点掩码选择的整条链路（用假 collate 与假模型）。

---

## 8　未验证（需服务器逐条核对）

1. **四层点特征在解码阶段的真实变量名。** 本实现按上游 `f66d1da` 快照
   （`pointcept/models/point_transformer_v3/point_transformer_v3m1_image.py`）取
   `backbone.enc` 各 stage 输出点（用于 `pooling_inverse`）与 `backbone.dec` 各级输出
   `point["feat"]`（40/20/10/5 cm）。**未在真实 GPU/真实数据上核对**这些点对象的
   `feat` 行序、`sparsify()` 之后 `pooling_inverse` 是否仍与解码器 pop 的是同一对象。
   运行时会做长度/顺序/范围硬检查（`ancestor_cells`、最细层点数），对不上直接报错而不静默。
2. **祖先索引在 Mix3D 后的语义。** 组合 `to40 = inv2[inv1[inv0]]` 假设每个池化级
   的 `pooling_inverse` 索引的是**该级输入行序**，且 5 cm 行序 = `data["coord"]` 行序。
   上游 `Point` / `serialize` / `sparsify` 在服务器版本上的行为未逐行核对；Mix3D 拼接后
   是否仍按原帧分组（本实现只用索引组合，不额外按帧分组）只在合成数据上验证。
3. **逐行 LayerNorm 与 AMP 的数值。** 投影层是 `LayerNorm + Linear`，CUDA autocast 下
   `layer_norm` 通常升到 fp32，但**未实测**：需看首轮 loss/梯度是否有限、与纯点项量级是否正常。
   门控输入里的熵在 fp32 计算后 detach，未核对半精度下的门值分布。
4. **`FrozenDINOv2` 与 D0 的冻结入口。** 作者配置 `dinov2_frozen=True` 时上游 `img_enc`
   是 `FrozenDINOv2`（**不是 nn.Module**），而 D0 的 `_ditr_base/pipeline.freeze_vision`
   只接受 nn.Module，会在 `vision_encoder()` 处 `raise`。F 组自带兼容两种实现的
   `freeze_vision / verify_vision_frozen`（`model.py`），**未在服务器核对**作者 config
   实际取值；若 D0 入口也需修，属 D0 目录，本组未改。
5. **显存 / 速度。** 修正头增加约 4 段 1024→32 投影与四层回溯（对 N×1024 池化），
   峰值显存、每轮时间、评测每帧耗时**未测**；`evaluate.py` 会记录 `peak_gpu_bytes` 与
   均值/中位/P95 耗时。修正分支的精度安排是：视觉/点特征按 AMP 的 dtype 做投影（省显存），
   投影输出升 **float32** 后拼 256 维、修正头与门控在 **fp32** 下算；`N5×1024` 的视觉特征
   （fp16）与 `N5×256` 的拼接（fp32）是潜在显存大头，**未实测**。若显存不够，先降 `N5`
   （batch 或分片）而不是改协议，并把改动登记。
6. **DDP `find_unused_parameters=False`。** 某批若某层没有任何有效行，该层图投影的
   梯度为 0（实现里用乘 0 保持参数在图中），但**未实测**两卡真实 batch 的 m 分布；
   若仍报未使用参数，按报错改 protocol.distributed 并记录（不静默）。
7. **`--skip-vision` 与全前向 z 的数值一致。** 只在合成数据上验证；服务器上 `none`
   条件的两种路径应给出同一 z（本次同时跑 `eval` 与 `eval-none-point` 对比）。
8. **十组 TTA 的 transform 与分片口径。** 沿用 D0 的 `tta_pipelines`（`RandomScale` 固定尺度、
   `RandomFlip p=1`）与 `fragment_list` 加法；上游 transform 名与图像/像素坐标同步细节未核实。
   `frame_outputs` 只要求每个变换点至少被一个片段覆盖（与上游一致），不检查重复覆盖次数。
9. **无图条件仍需跑视觉编码。** 默认 `none` 与 D0 一样不跳过视觉前向（只让掩码全 0）；
   `--skip-vision` 才是真跳过。两者都应给同一 z，但未在真实权重上比对。
10. **选模口径。** 按协议用六路正常验证的 **F** mIoU 选模；点头 z 的验证 mIoU 同时记录
    （`val_point_miou`）但不参与选模。

---

## 9　需用户决策的偏差（相对 §6.2 文字或 D0 实现）

1. **纯点损失权重 0.5 可配置**：`configs/f_group_50ep.json → fusion.point_loss_weight`。
   改它需要显式改配置并记录，不静默。
2. **逐点视觉特征的取值口径**：沿用上游 `assign_image_feat` 的"**最后有效相机**"语义
   （不是多视角均值）；文档里写"有效视觉特征"，本实现的解释是上游赋值 + 仅有效视角写入。
   若要求多视角均值，需要另写一个 assignment 并重训。
3. **LayerNorm 同时用在点投影与图投影**（§6.2 只点名"层内用逐行 LayerNorm"）。点特征
   是稠密的，用 LN 不影响批统计；若只想给图投影用 LN，改 `row_projection` 一处即可。
4. **`--skip-vision` 是额外开关**（§6.2 要求"无图可直接输出 z"）；默认评测仍走全前向，
   以便与 D0 同路径比较。
5. **冻结入口偏离 D0**：F 自带 `freeze_vision/verify_vision_frozen` 兼容
   `FrozenDINOv2`（非 nn.Module）。若确认 D0 的 `pipeline.freeze_vision` 在服务器可用
   （即 `img_enc` 是 nn.Module），F 也兼容，无需改回。
6. **`eval-none-point` 输出目录**是 `eval-point-only`，与主 `eval` 分开，避免覆盖。

---

## 10　代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | 纯点解码路径、四层视觉收集/掩码池化/逐行 LN/投影、修正头、门控、`z+m·g·δ`、双损失、兼容冻结 |
| `train.py` | D0 训练骨架 + F 装配 + 双损失分量/层有效行/门控记录 |
| `evaluate.py` | 三输出（F / z / m=0）、原点掩码选择、纠错计数、锥外零改动硬校验、层与门控统计 |
| `smoke.py` | 纯 CPU 合成层级 Point 自检（9 项） |
| `run.sh` | 训练/续训/评测入口 |
| `configs/f_group_50ep.json` | D0 协议常量（未改）+ F 组结构/损失参数与来源 |
