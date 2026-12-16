# E 组｜局部-全局编码器（`local_global_encoder`）

按 `docs/EXPERIMENT_PROPOSALS.md` §3.2（E 组）实现：**保留原 PTv3 的输入、五阶段尺度、通道、
解码器、损失与训练策略，只改编码器**——5 cm / 10 cm 阶段把自注意力分支换成本地 3×3×3 子流形稀疏卷积，
40 cm 阶段第 3、6 个块在原窗口注意力之后加同帧区域摘要交叉注意力。直接对照是 P0
（[`reproduction/ptv3/README.md`](../../../../reproduction/ptv3/README.md)），训练/评测入口共用
同组底座 [`_ptv3_base`](../_ptv3_base/README.md)。

## 研究问题

1. **浅层注意力是否划算？** 5/10 cm 阶段点最密、注意力窗口最碎；LitePT 一类设计在这两层用卷积。
   本组把它换成 3×3×3 子流形稀疏卷积 + 逐点通道混合，检验"浅层用局部几何算子"是否等价或更好。
2. **深层是否需要更大的访问范围而不是窗口？** 40 cm 阶段第 3、6 个块之后接同帧区域摘要交叉注意力：
   用 4×4×4 粗分组摘要把访问规模压到"每帧几十个摘要"，避免在全分辨率上做平方级全局注意力。
3. E − P0 是**整个编码器方案的净变化**。若有效益，方案 §3.2 的判读要求再加"只换浅层""只加深层摘要"
   各 50 轮，与 E、P0 构成四格；本目录只实现 E 本身。

## 机制（文字图）

```
输入 单帧 XYZI（5 cm 网格）→ embedding(C=32) → 序列化
  ├─ stage0  5 cm , C=32 , 2 块 │ 2×[ SubMConv3x3 → BN → GELU → 1×1 通道投影 ] + 原残差 + 原 MLP   ← 替换
  │   ↓ 池化
  ├─ stage1 10 cm , C=64 , 2 块 │ 2×[ 同上 ]                                                       ← 替换
  │   ↓ 池化
  ├─ stage2 20 cm , C=128, 2 块 │ 2×[ 原 PTv3 序列化块 ]（局部/长程过渡，不动）
  │   ↓ 池化
  ├─ stage3 40 cm , C=256, 6 块 │ 6×[ 原窗口注意力 ]；第 3、6 个块之后再叠加：                      ← 增加
  │        ┌──────────────────────────────────────────────────────────────────────────┐
  │        │ grid_coord ─floor(/4)─> 同帧 4×4×4 粗分组 ─平均池化─> 摘要 S（保留质心）  │
  │        │ 每点 feat ─q(64)─> 打分 = q·kᵀ/√16 + offset_bias(abs(grid−质心)/4)        │
  │        │       摘要 ─k(64)/v(64)─> softmax（只对本帧摘要）─> Σ α·v(64)             │
  │        │       ─out(64→256, 零初始化)─> feat = feat + 残差                         │
  │        └──────────────────────────────────────────────────────────────────────────┘
  │   ↓ 池化
  └─ stage4 80 cm , C=512, 2 块 │ 2×[ 原窗口注意力 ]（不动）
       ↓ 原 4 级解码 → 线性头 64→16
```

- 浅层局部路径严格按 §3.2 第 1 条顺序：**卷积 → 归一化（BatchNorm1d）→ GELU → 1×1 通道投影**；
  `channel_mix`（1×1）就是"逐点通道混合"，与 3×3×3 空间混合分开。原块的 `norm1/norm2/mlp/drop_path`
  能取到就**原样复用**（等价于"只换混合算子"，参数不丢），取不到才按 `channels`/`mlp_ratio=4` 新建。
- 40 cm 摘要注意力只用 torch（手写 softmax）：`kv_dim=64`、`heads=4`、4³ 粗分组、打分含相对质心偏移、
  输出投影权重与偏置**零初始化**（训练第 0 步该残差恒为 0，与原窗口注意力块完全等价）。
  **每帧单独成块**：Mix3D 拼起来的帧之间不互相注意，访问规模是 O(N_f × S_f × heads)。
- 20 cm 与 80 cm 阶段不动。不引入历史帧、法线、RGB。

## 与 P0 的具体差异（逐条）

| # | 位置 | P0（原版 PTv3 base） | E 组 |
|---|---|---|---|
| 1 | 5 cm 阶段（stage0）2 个编码块 | `SerializedAttention`：自注意力分支（qkv+proj）+ MLP | 自注意力分支 → 3×3×3 子流形稀疏卷积 + BN + GELU + 1×1 逐点通道混合；残差与 MLP 保留 |
| 2 | 10 cm 阶段（stage1）2 个编码块 | 同上 | 同上 |
| 3 | 20 cm 阶段（stage2） | 原序列化块 | **不变**（局部与长程的过渡） |
| 4 | 40 cm 阶段（stage3）第 3、6 块 | 原窗口注意力 | 原窗口注意力照跑，之后**追加**同帧区域摘要交叉注意力（kv 64、4 头、4³ 分组、零初始化出口） |
| 5 | 80 cm 阶段（stage4） | 原块 | **不变** |
| 6 | 输入/输出、五阶段尺度、通道、编码块数 | 5/10/20/40/80 cm，32/64/128/256/512，2/2/2/6/2 | 完全相同 |
| 7 | 解码器 / 线性头 / 损失 / 优化器 / 调度 / 增强 / 选模 | — | 完全相同（配置与代码都来自底座，未改） |
| 8 | 初始化 | 随机 | 随机（**不加载 P0 权重**；块结构不同，strict 载入会报错） |
| 9 | 稀疏卷积后端 | 无 | `spconv.pytorch.SubMConv3d`；缺失时训练入口报错退出（不静默降级） |
| 10 | 学习率分组 | block 组 0.0002 / 其余 0.002 | 替代编码块参数名含 `block` → 0.0002；区域摘要模块（`lab_encoder_region.*`）名不含 `block` → 0.002 |
| 11 | 记录 | 底座每轮字段 | 另加 `encoder_stats.jsonl`：每轮局部卷积/区域注意力/前向耗时与占比、每帧摘要数、替换块数与参数量 |

## 参数量

- 浅层替换整个 Block，复用两次归一化、MLP 和 drop path。统计净变化时要同时扣除原注意力和原 CPE。旧的简化模型参数差不能作为真实增量。
- 区域摘要每块有 q/k/v、输出投影和逐轴打分权重。Mix3D 后沿池化索引追踪原帧，只对仍有单一来源的格汇总并回写。
- 实际值在训练启动时打印并写入 `summary.json`（`params_baseline_total`、`mechanism.params.*`），
  评测 `summary.json.mechanism` 同样带一份。**注意**：3×3×3 卷积的参数是自注意力分支的 6.75 倍，
  浅层点最密处的 FLOPs 可能上升，不属于"效率改进"的自动结论（见「需要决策的偏差」1）。

## 稀疏卷积后端

| 后端 | 实现 | 用途 |
|---|---|---|
| `spconv` | `spconv.pytorch.SubMConv3d`，按帧把 `grid_coord` 平移到非负后送 `SparseConvTensor` | **训练/评测唯一允许的后端** |
| `torch` | `TorchSubmanifold3x3`：体素哈希表（unique + sort + searchsorted）+ 27 个相对偏移聚合，逐偏移权重 `(27, C_in, C_out)`，同体素多点先均值合并再广播 | 纯 CPU 自检与语义保底，**不用于训练** |

- `--self-check` 与 `smoke.py` 都会**探测并打印** spconv 可用性；训练入口调用 `model.require_spconv()`，
  缺失时明确报错退出（提示 spconv 与 torch/CUDA 版本匹配问题），**不静默降级**。
- 本机（Python 3.13.3 / torch 2.7.1+cpu）没有 spconv，因此本机所有验证都走 `torch` 后端；
  CUDA 下的 `SubMConv3d` 未验证（见「未验证」）。

## 协议（严格，不得改）

| 项 | 值 | 出处 |
|---|---|---|
| 模型/数据 | 官方 PTv3 base 配置（`paths.ptv3_config`）+ 本目录的编码器替换；数据 `paths["data_root"]` | 方案 §2.1、§3.2 |
| 初始化 | 随机，不加载任何权重 | 方案 §2.1 |
| 周期 / batch / seed | 50 轮 / 单卡全局 12 / 28024989 | 方案 §2.1 |
| 优化器 | AdamW，weight_decay 0.005，AMP 开 | 方案 §2.2；作者配置 |
| 损失 | 配置自带 CrossEntropyLoss(1.0) + LovaszLoss(multiclass, 1.0)，ignore −1 | 方案 §2.2；代码不另拼损失 |
| LR | OneCycleLR 以 50 轮总步数构建：`pct_start=0.04`、`div=10`、`final=100`、cosine；block 组 0.0002，其余 0.002 | 方案 §2.2 |
| 增强 | 官方 base 配置原样（z 旋转 ±π p=0.5、缩放 0.9–1.1、翻转 p=0.5、抖动 σ=0.005/clip=0.02、Mix3D 0.8） | 方案 §2.2 |
| 验证 | 每轮普通验证（官方 `data.val` 口径），按全场 mIoU 选最佳 → `model/model_best.pth` | 方案 §2.2、§10.2 |
| 评测 | 6019 帧原始点，批量 1，单次恒等（`test_aug_count=1`）为默认，另提供十组 TTA | 方案 §2.2、§10.2 |
| 短训 | 禁止；第 2/6/10/20/50 轮只作过程观察 | 方案 §10.2；AGENTS §3 |

`configs/encoder_50ep.json` 的 `protocol` 段与底座 `paths.py` 常量逐项一致（`smoke.py` 与
`--self-check` 都会核对），机制参数在 `mechanism` 段。改协议必须两边同时改，否则拒绝训练。

## 代码分工：哪些来自底座，哪些是本组新增

| 文件 | 来源 | 说明 |
|---|---|---|
| `model.py` | **本组新增** | `LocalConvolutionBlock`、`RegionSummaryAttention`、`install_encoder`、后端探测、机制计时 |
| `train.py` | **复制底座 `train.py` 骨架并替换模型构建** | 数据/增强/优化器/调度/AMP/每轮验证/选模/断点/首步校验/轨迹/summary 全部照抄；改动=模型建好后 `install_encoder` + `require_spconv` + 每轮 `encoder_stats.jsonl` + summary 里的机制字段 |
| `evaluate.py` | **薄封装底座 `evaluate.py`** | 指标函数（`frame_probabilities`/`strata_masks`/`accumulate_strata`/`original_coords`/`apply_test_augments`/`identity_group_index`/`parse_args`）全部 import 复用；只有"`build_model` 之后安装编码器 + 报告加 mechanism/encoder_stats"是自己写的 |
| `smoke.py` | **本组新增** | 纯 CPU 合成点：后端探测、3×3×3 子流形语义、形状、零初始化等价、替换计数与参数量、LR 分组意图 |
| `configs/encoder_50ep.json` | 协议照抄底座 + 机制段 | `protocol` 与底座 `ptv3_50ep.json` 同值，`mechanism` 为本组参数 |
| `paths/pipeline/setup/checkpoint/record` | **直接 import 底座** | 不改一行 |
| `run.sh` | 仿 `scripts/run_ptv3_base.sh` | smoke / check / train / resume / eval |

## 命令（服务器，仓库根目录）

```bash
# 纯 CPU 冒烟（本机可跑；不读数据、不训练、不产生科研结论）
python experiments/point/local_global_encoder/smoke.py
python -m experiments.point.local_global_encoder.train --self-check

# 训练（50 轮完整训练；GPU 0/1 二选一，单卡即全局 batch 12）
python experiments/point/local_global_encoder/train.py --paths configs/paths.local.json \
  --config experiments/point/local_global_encoder/configs/encoder_50ep.json \
  --gpu 0 --out runs/local_global_encoder_r01

# 续训（同一 --out，协议必须一致；意外中断后才用）
python experiments/point/local_global_encoder/train.py --paths configs/paths.local.json \
  --config experiments/point/local_global_encoder/configs/encoder_50ep.json \
  --gpu 0 --out runs/local_global_encoder_r01 --resume

# 评测（单次恒等，6019 帧原始点；读 model_best.pth）
python experiments/point/local_global_encoder/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/local_global_encoder/configs/encoder_50ep.json \
  --weight runs/local_global_encoder_r01/model/model_best.pth --tta 1 --gpu 0 \
  --out runs/local_global_encoder_r01/eval

# 十组 TTA（五尺度 0.9/0.95/1/1.05/1.1 × 原向/翻转）
python experiments/point/local_global_encoder/evaluate.py --paths configs/paths.local.json \
  --config experiments/point/local_global_encoder/configs/encoder_50ep.json \
  --weight runs/local_global_encoder_r01/model/model_best.pth --tta 10 --gpu 0 \
  --out runs/local_global_encoder_r01/eval_tta10 \
  --compare-to runs/local_global_encoder_r01/eval/summary.json

# 等价入口脚本（会先 cd 到仓库根目录）
bash experiments/point/local_global_encoder/run.sh smoke
bash experiments/point/local_global_encoder/run.sh train  runs/local_global_encoder_r01 0
bash experiments/point/local_global_encoder/run.sh eval   runs/local_global_encoder_r01 0 1
```

`configs/paths.local.json` 需要 `ditr_root`/`data_root`（与底座相同，可选 `ptv3_config`/`hf_cache`/`info`/
`nuscenes_samples`），见 [`_ptv3_base` README](../_ptv3_base/README.md)。

## 产物与记录

底座的全部产物不变（`epochs.csv`、`trajectory.jsonl`、`scene_confusion.npz`、`summary.json`、
`status.json`、`config.py`、`first_step.json`、`train.log`、`model/model_best.pth`；
正常结束后删除 `model_resume.pth`）。本组另加：

| 文件 / 字段 | 内容 |
|---|---|
| `encoder_stats.jsonl` | **每轮一行**：`local_blocks`、`region_blocks`、`params_installed`、`params_delta`、局部卷积/区域注意力/前向秒数与**占前向的比例**、每帧摘要数（帧数/总/均值/最小/最大） |
| `summary.json.mechanism` | 安装信息：后端、替换块数（按阶段）、40 cm 块序号、kv/heads/分组/零初始化、原块复用计数（`norm1/norm2/mlp/drop_path/cpe`）、被替换 P0 参数与安装参数、模型总参数 |
| `summary.json.params_baseline_total` / `params_delta_vs_baseline` | P0 总参数与本组总参数的差 |
| `eval/summary.json.mechanism` / `.encoder_stats` | 同一份机制信息 + 推理期每帧摘要数与计时 |

`epochs.csv` 的字段与底座完全一致（不往里塞新列，避免破坏 base 记录口径）；机制字段单独成文件。

## 本机已验证（Python 3.13.3 / torch 2.7.1+cpu / numpy 2.2.6，无 GPU / 无 spconv / 无数据）

```text
$ python -m py_compile experiments/point/local_global_encoder/{model,smoke,train,evaluate}.py
ok（4 个文件全部通过，无输出；exit code 0）

$ python experiments/point/local_global_encoder/smoke.py
E 组合成冒烟（Python 3.13.3，torch 2.7.1+cpu，CPU）
[探测] spconv: available=False — ModuleNotFoundError: No module named 'spconv'
[探测] torch: available=True — 纯 torch 体素哈希 + 27 邻域聚合（CPU 自检/保底，不用于训练）
[ok] 稀疏卷积后端探测 — spconv=False；冒烟使用 torch 后端
[ok] 协议常量与 configs/encoder_50ep.json 一致 — epochs=50 batch=12 seed=28024989 lr=0.002/0.0002 wd=0.005 frames=6019
[ok] 纯 torch 3×3×3 子流形卷积语义 — 中心偏移=单位 → 恒等；随机权重 → 非恒等；27 邻域聚合
[ok] LocalConvolutionBlock 前向与复用 — 输出 (4096, 32)；复用原块 norm1/norm2/mlp（参数不丢）
[ok] RegionSummaryAttention 形状/摘要数/零初始化 — 每帧摘要 [1599, 1615]；kv=64 heads=4 grid=4³；零初始化时与原块等价
[ok] install_encoder 替换与参数量 — 局部块 {'0': 2, '1': 2} → 4 个；区域块 stage3[3, 6] → 2 个；被替换 P0 参数 125376 → 安装 503128（+377752）；模型 11748496 → 12126248
[参数] 机制总差 +377752；局部块 371136，区域块 131992
[参数] 每个 stage 替换块数 {'0': 2, '1': 2}；40 cm 块序号 [3, 6]（1 起始）
[ok] 学习率分组意图 — 替代块参数名含 block → 0.0002；区域摘要参数名不含 block → 0.002
[ok] 机制统计可读 — 局部卷积 0.3864s / 区域注意力 0.6630s / 前向 0.0000s
[ok] 配置与安装一致 — local_stages=[0, 1] region_stage=3 blocks=[3, 6] kv=64 heads=4
冒烟通过：9 项（纯 CPU 合成点，不读真实数据、不训练、不产生科研结论）

$ python -m experiments.point.local_global_encoder.train --self-check
E 组入口自检（Python 3.13.3，torch 2.7.1+cpu，CPU）
[探测] spconv: available=False — ModuleNotFoundError: No module named 'spconv'
[探测] torch: available=True — 纯 torch 体素哈希 + 27 邻域聚合（CPU 自检/保底，不用于训练）
[提示] spconv 不可用：真实训练入口会明确报错退出（不静默降级到纯 torch 后端）
[ok] 协议常量与 _ptv3_base/paths.py 一致 — epochs=50 batch=12 seed=28024989 lr=0.002/0.0002 wd=0.005 frames=6019
[ok] 机制参数 — 阶段 [5, 10, 20, 40, 80]，局部阶段 [0, 1]（3×3×3 子流形卷积），区域阶段 3 的第 [3, 6] 块，摘要网格 4³，kv=64，heads=4，零初始化=True
[ok] 训练要求后端：spconv（缺失即报错退出）
自检通过：3 项（只做后端探测/协议与机制参数核对，不代替真实训练）
```

冒烟里的 `[1599, 1615]` 是 **4096 点合成随机网格**的摘要数，只证明分组与计数通路，**不代表真实
nuScenes 密度**；真实每帧摘要数由 `encoder_stats.jsonl` 在服务器记录。
输出的绝对秒数（`0.3864s` 等）每次运行不同，只作通路证据，不作性能结论。

## 未验证 / 需服务器核对（逐条）

1. **上游 enc 结构的具体属性名**：本机没有上游 pointcept/DITR 源码。`install_encoder` 只依赖
   `model.backbone.enc`（底座与 `experiments/invalid_visual_feature_isolation/real_model.py` 中出现过的写法），
   其余靠运行时发现：阶段顺序、注意块类名是否恰为 `SerializedAttention`、`norm1/norm2/mlp/drop_path/cpe`
   是否在块内、`Point` 的 `feat/grid_coord/offset` 键、`Point` 是否 dict 子类。任一处与假设不符会在
   安装/首次前向时报明确错误（不会静默算错），但具体报错位置需要在服务器核对。
2. **spconv 版本与 ABI**：本机无 spconv，未验证 `spconv.pytorch.SubMConv3d` 的构造、`SparseConvTensor`
   的 indices 列序/spatial_shape 约定（3×3×3 对称核下不影响语义，但未实测）、`indice_key` 复用行为、
   以及同帧重复体素坐标的处理。
3. **CUDA 下的子流形卷积数值与速度**：纯 torch 后端只在 CPU 上核对过"中心偏移=单位 ⇒ 恒等"的
   子流形语义；`SubMConv3d` 在 H100/AMP 下的数值、显存、与纯 torch 后端是否数值一致，均未验证。
4. **40 cm 块索引对应的实际网格**：本实现把 `grid_coord` 当作"当前阶段网格单位"，4×4×4 粗分组即
   4 个当前体素边长（40 cm 阶段 ≈ 1.6 m 粗格），质心与相对偏移都在该单位下。上游 `Block` 是否每阶段
   重算 `grid_coord`、其原点/单位是否与 `coord` 对齐，未核对；"第 3、6 个块"是按模块注册顺序定位的，
   注册顺序是否等于前向执行顺序未核对。
5. **学习率分组实际结果**：本机只验证了参数**名字**（替代块含 `block`、区域摘要不含）。底座
   `setup.enforce_optimizer` 假定 `param_dicts` 只有 `keyword="block"` 一组且组序为"其余→block"，
   与 `scheduler.max_lr=[0.002, 0.0002]` 的对应关系依赖上游 `build_optimizer` 实现，未在服务器核对
   （底座 README 未验证第 6 条已登记同一问题）。
6. **AMP/fp16 数值**：卷积后 `BatchNorm1d`、区域注意力 softmax 已强制在 float32 上算分数，但
   autocast 下的整体数值稳定性（尤其 BN 统计）未验证。
7. **显存与耗时**：单卡 batch 12 的 H100 显存峰值、每轮用时、每帧真实摘要数、区域注意力与局部卷积
   占前向的比例均未测。方案预算（50 轮 ≈18.47 卡时）没有计入 3×3×3 卷积的额外开销。
8. **权重兼容**：本组块结构与 P0 不同，`strict=True` 无法载入 P0 权重（也不应载入，协议是随机初始化）。
9. **真实数值**：训练曲线、选模轮次、78.17/80.62 的可比性、E − P0 的净变化，全部未验证（本机无数据/GPU）。
10. 上游 Block 的 CPE 随浅层块一同替换。需检查实际模型每个浅层块只有一套局部卷积和一套 MLP。
11. **纯 torch 后端不用于训练**：它在 1.3M 点（12 帧 × 5 cm）规模的显存/时间未评估，只做自检。

## 需要决策的偏差（请确认后再实跑）

1. **参数量与 FLOPs 上升**：局部块净增 ≈ +0.378M（复用原 MLP）或 ≈ +0.461M（不复用），主要来自
   3×3×3 核的 27C² 参数（自注意力分支是 4C²）。浅层点最密，FLOPs 可能反而上升——若本组的目标包含
   "效率"，这一版**不能**自动算作速度改进；要不要改成深度可分离 3×3×3（参数 27C+…）或
   "1×1 + 邻域均值"，请定。
2. **归一化类型**：方案只写"归一化"。本实现用卷积后 `BatchNorm1d`（稀疏卷积网常规）、块内预归一化
   默认 `LayerNorm`（若上游块有 `norm1/norm2` 则复用它们）。要改成 LayerNorm/GroupNorm 请定。
3. **"保留原 MLP"的实现方式**：能发现就复用（参数不丢、等价于只换混合算子），发现不到就新建
   `channels→4C→channels` 的 MLP。若上游 `SerializedAttention` 不含 MLP/norm，这一版实际是"新块"
   而非"只换混合算子"，参数差也随之变化（安装时会打印并记录，实际值以服务器为准）。
4. **40 cm 分组口径**：用当前阶段 `grid_coord` 整数除 4 分组、质心在网格单位、打分偏置除 4。
   若审阅希望用米制 `coord` 或别的粗格（例如 3×3×3、对齐到全局原点），需改 `RegionSummaryAttention`。
5. **区域摘要的学习率分组**：按 §2.2"其余新投影、打分器用 0.002"，模块名刻意避开 `block`
   （`lab_encoder_region.stage3_region3/6`）。若希望它跟随 block 组 0.0002，把 key 改名含 `block` 即可。
6. **评测入口是薄封装**：底座 `evaluate.py` 没有"模型构建后注入"的钩子，所以本目录 `evaluate.py`
   复制了底座 `_main` 的评测循环（指标函数全部 import 复用）。若要求零重复，需给共享底座加一个
   `build_model` 钩子参数——那会改同组共享文件，本组没有改。

## 结论范围

- 本目录只交付**代码与记录通路**；没有任何真实训练/评测数值，不构成科研结论。
- 按方案 §3.2 判读：主看 mIoU、20–40 m 行人及 ≥40 m 小目标、每类误报、每秒处理点数；
  E − P0 是整方案的净变化，单靠 E 不能说明"深层摘要有效"或"浅层卷积有效"，需要"只换浅层"
  "只加深层摘要"两个 50 轮消融（本目录未实现，改 `mechanism.local_stages` / `region_blocks=[]`
  即可复用同一套代码，但按 AGENTS §1 要先报方案）。
