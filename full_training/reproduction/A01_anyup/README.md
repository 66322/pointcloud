# A01 AnyUp — 图像特征上采样五方案同权重推理对照

> **状态：已登记、未实现。** 本目录只做「可行性核对 + 队列登记 + 评测入口骨架」。
> 不实现 AnyUp 模型内部（也不许自写插值冒充 AnyUp）、不下载权重、不训练、不产生任何科研成绩。
> `run.sh eval-*` 默认打印「待接评测器」并退出 3。

这是**项目模块移植实验**，不是 AnyUp 作者的原生 nuScenes 复现：同一已验证 DITR checkpoint、
同一冻结 DINOv2-L/14、同一投影口径下，只改图像特征这一路（分辨率 / 插值 / 内容引导），
冻结骨干做无训练评测。任何结论都只属于本固定权重与项目输入协议，不能外推成 AnyUp 论文结论。

规划出处：`20261215_新增基线复现与科研诊断计划.md` §3 A01，指标与条件口径见 §6.2 / §6.3。

---

## 1　五方案表

| ID | 具体方式 | 图像输入 | 特征网格 | 特征来源 | 后端/落点 | 目标 |
|---|---|---|---|---|---|---|
| A01-NATIVE | 原始 378×672 输入、27×48 特征、原始采样 | 378×672 | 27×48 | 冻结 DINOv2-L/14 末层 token | 既有 `large_image_inference` 变体 `a_baseline` | 基准 |
| A01-BILINEAR | 同一 27×48 特征双线性插值到 37×66 | 378×672 | 37×66 | 同上 → `F.interpolate(size=(37,66), bilinear)` | **待接**（见 §5） | 分辨率/插值对照 |
| A01-ANYUP | 作者预训练 AnyUp，RGB 引导上采样到 37×66 | 378×672（guide） | 37×66 | 同一 27×48 特征 → `AnyUp(anyup_paper.pth, output_size=(37,66))` | **待接**（见 §5） | 内容引导是否优于普通插值 |
| A01-HIGHRES | 原图直接 resize 到 518×924 过 DINOv2-L | 518×924 | 37×66 | 冻结 DINOv2-L/14 末层 token | 既有变体 `c_direct` | 真实更细粒度参照 |
| A01-UPRGB | 原 378×672 图像双三次放大到 518×924 再编码 | 518×924（归一化前放大） | 37×66 | 同上（先 378×672 再双三次） | 既有变体 `b_upsampled` | 区分「输入信息」与「Token 数量」 |

- 采样坐标空间：NATIVE 在 378×672 像素空间、patch 14；BILINEAR/ANYUP/HIGHRES/UPRGB 统一在
  518×924 像素空间、patch 14（37×66 网格）。**坐标口径必须与网格一致，不能混用**。
- ANYUP 与 BILINEAR 共用同一 27×48 特征，但 AnyUp 按设计必须输入图像，因此二者差异**包含
  RGB 引导这一额外输入**；报告里不得把差值全部归因于「内容引导算子」。
- 以上五案都依赖图像特征，**不设无图条件**。

## 2　统一目标网格 37×66 的可行性结论（已核实）

**结论：AnyUp 官方 API 支持 37×66（任意整数 `output_size`），可行性与限制不在 AnyUp 侧。**
真正卡住的是**项目既有适配层只支持整数倍率**。

官方核对（commit `351807a9c4287368732cc247f26c7c81c9139af4` 的源码与 README）：

1. `anyup/model.py` → `forward(image, features, output_size=None, vis_attn=False, q_chunk_size=None)`；
   `output_size` 默认等于 `image` 的 (H,W)，可显式传任意 `(H',W')`。README 明确给出该参数与
   `q_chunk_size`（省显存）。
2. `upsample()` 用 `F.adaptive_avg_pool2d(..., output_size=out_size)` 生成 Q、`output_size=(h,w)`
   生成 K，V = 输入特征；**输出通道数 = 输入特征通道数**。
3. `anyup/layers/attention/attention_masking.py` 的 `compute_attention_mask(high_res_h, high_res_w,
   low_res_h, low_res_w, window_size_ratio)` 直接按高/低网格尺寸构造 `(q,k)` 布尔 mask；
   `chunked_attention.py` 用 `q.shape[-2:]`、`k.shape[-2:]` 计算。**无 patch 网格整除/对齐断言**。
4. 特征通道数无硬编码：`LearnedFeatureUnification` 先 depthwise 卷积、再在 out_channels 维
   softmax、最后对通道取均值，`key_features_encoder` 输入通道由运行时特征决定 → 1024 维
   DINOv2-L 可机械运行。**但权重是在 DINOv2 ViT-S/14（384 维）上训练的**，属分布外输入，
   结论中必须标注为跨骨干外推。

需要注意的两点（不是阻塞，是口径）：

- `window_ratio=0.1` 的窗口语义按高/低网格相对位置定义；37×66 对应约 0.1×37≈3.7 个 query 格，
  属于论文设置之外的几何，报「外推使用」。
- 项目侧：`37/27 = 1.3704`、`66/48 = 1.3750`，**非整数倍率**。`phase4_hooks._wrap_get_image_feat`
  要求 `patch % scale == 0`（patch=14，只允许整数 scale）；`image_branch.official_anyup_grid`
  把目标硬编码成 `features.shape[-2]*2`（27×48 → 54×96）。→ 37×66 需要**新的网格适配层**
  （见 §5），不是 AnyUp 限制。

### 官方事实汇总（本次联网核对）

| 项 | 核对结果 | 来源 |
|---|---|---|
| 仓库 / HEAD | `https://github.com/wimmerth/anyup` @ `351807a9c4287368732cc247f26c7c81c9139af4`（`git ls-remote`） | 本次实测；与项目 `scripts/audit_frozen_resources.py`、`docs/PROPOSAL_RUNBOOK.md:625` 登记值一致 |
| 论文版权重 | `anyup_paper.pth`，3.38 MB，2025-10-14 | [releases/expanded_assets/checkpoint](https://github.com/wimmerth/anyup/releases/expanded_assets/checkpoint) |
| 权重 URL | `https://github.com/wimmerth/anyup/releases/download/checkpoint/anyup_paper.pth` | 同上 |
| 权重 SHA-256 | `9d035c0f27114a6f32bdd3d8ed93b6cd39dad4b8f8bf94e69fddbfbf022901b2` | 发布页给出的 sha256，与 `docs/PROPOSAL_RUNBOOK.md:636` 已登记值**独立一致**；本机未下载权重 |
| 多骨干权重（另一条路） | `anyup_multi_backbone.pth`，SHA `b6cc407d…aac59`，2025-11-25 | 同上；训练于 DINOv2(S)/DINOv2-R(S)/CLIP(B)/SigLIP(B)/ViT-B，**不含 ViT-L** |
| 加载 API | `torch.hub.load('wimmerth/anyup', 'anyup', use_natten=False, pretrained=True)`；项目内本地等价：`pointcloud_lab/image_branch.py:399 load_anyup()` | `hubconf.py`、项目源码 |
| 前向 API | `upsampler(hr_image, lr_features, output_size=(H',W'), q_chunk_size=None)`；`hr_image` 需 ImageNet mean/std | `README.md`、`anyup/model.py` |
| 支持的输入分辨率 | 任意：Q/K 用 adaptive_avg_pool2d，无 patch 对齐要求；输出网格任意整数 | `anyup/model.py`、`attention_masking.py` |
| 依赖 | Python ≥3.10；代码用 `torch.nn.RMSNorm`（PyTorch ≥2.4 提供）；README 示例 `torch==2.9.0 / torchvision==0.24.0`；其余 `timm/numpy/matplotlib/einops/hydra-core/rich/scikit-learn/tensorboard`；NATTEN **可选**（A01 走 `use_natten=False`） | `pyproject.toml`、`README.md`、`chunked_attention.py` |
| 许可证 | CC-BY-4.0（AnyUp 代码/权重）；Note: 项目现有 AnyUp 路仍按 `b1_anyup_official` 登记 | `pyproject.toml` |

## 3　与已有资产/入口的复用点

| 用途 | 复用对象 | 说明 |
|---|---|---|
| AnyUp 加载（含 commit 干净度/权重校验） | `pointcloud_lab/image_branch.py:399 load_anyup(resources, initialize)` | `torch.hub.load(local repo)` + `strict=True` 加载；要求 `anyup_repo` 干净且 `sha == anyup_commit` |
| AnyUp 调用形式 | `pointcloud_lab/image_branch.py:418 official_anyup_grid(model, features, rgb)` | 现为 `output_size=(2h,2w)`、`q_chunk_size=1024`、逐样本 `float()`；A01 只改目标网格（不再改模型） |
| 图像特征出口挂钩 | `pointcloud_lab/phase4_hooks.py:27 _wrap_get_image_feat(image_module, fn, scale)` | 把 `get_image_feat` 返回的 maps（含 `image` 引导）替换；**只支持整数 scale**（见 §2） |
| B1 原有对照 | `pointcloud_lab/phase4_methods.py`: `b1_grid_2x_linear`（2× 双线性）、`b1_anyup_official`（官方 AnyUp，直接对照 `b1_grid_2x_linear`） | 2× 网格（54×96）路线；**历史回执显示 `b1_anyup_official` 从未真实跑过**：`records/server_uploads/**/progress.json` 多处记「缺少本地资源 anyup_repo, anyup_commit, anyup_paper_weight」 |
| 图像级三变体 + 37×66 几何 | `experiments/image/large_image_inference/{evaluate.py,paths.py,preprocess.py,configs/large_image_inference.json}` | `a_baseline`/`b_upsampled`/`c_direct`；含 37×66 内参换算投影（`camera_geometry`）、偏航 ±3°、距离分层、覆盖率、计时、`diagnostics.mixed_patch`（仅 27×48） |
| 投影口径 | `pointcloud_lab/proposal_data.py` 的 `camera_geometry` + `LargeImageReader` | 内参按目标/原始比例换算；偏航只改坐标不改图；A01 不得另写投影 |
| DINOv2-L/14 缓存 | `configs/paths.local.json` 的 `hf_cache`，`HF_HUB_OFFLINE=1` | 与 `image/_rgb_base`、`fusion/_ditr_base`、`large_image_inference` 同一口径 |
| DITR 固定 checkpoint | 候选：作者权重 `model_best_compat.pth`（已复评 82.48）或 `EXP-L2` control 末轮（82.320） | **需 lead 指定**（见 §7） |
| 共享工具 | `full_training/reproduction/_shared`（`record`/`write_json`/`git_head`/`sha256_file`） | `prepare.py` 已复用 |

## 4　命令

```bash
# 0) 离线可行性核对（本机/服务器都能跑；缺件记为 verified=false，退出 0；写 provenance.json）
bash full_training/reproduction/A01_anyup/run.sh prepare --dry-run

# 1) 真实核对（服务器；缺任一必需项退出 1，不进入评测）
bash full_training/reproduction/A01_anyup/run.sh prepare

# 2) 评测入口骨架（当前全部“待接评测器”，退出 3，不产生科研成绩）
bash full_training/reproduction/A01_anyup/run.sh eval-native
bash full_training/reproduction/A01_anyup/run.sh eval-bilinear
bash full_training/reproduction/A01_anyup/run.sh eval-anyup
bash full_training/reproduction/A01_anyup/run.sh eval-highres
bash full_training/reproduction/A01_anyup/run.sh eval-uprgb

# 3) 显式转调既有图像级入口（仅 NATIVE/HIGHRES/UPRGB 的 clean|yaw_m3|yaw_p3；
#    仍不是 A01 协议结果，只作接入前冒烟；必须显式给出固定 checkpoint）
A01_DELEGATE=1 A01_WEIGHT=/abs/path/to/model_best_compat.pth \
  bash full_training/reproduction/A01_anyup/run.sh eval-native clean 0
```

环境变量：`PATHS`（默认 `configs/paths.local.json`）、`PYTHON`、`OUT_ROOT`（默认本目录 `runs/`）、
`A01_DELEGATE`、`A01_WEIGHT`。服务器上 `paths.local.json` 需含 `ditr_root`/`config`/`weight`/
`data_root`/`hf_cache`，以及 AnyUp 资源 `anyup_repo`/`anyup_commit`/`anyup_paper_weight`
（安装步骤见 `docs/PROPOSAL_RUNBOOK.md:618-651`；权重下载后按上表 SHA 校验）。

产物：`prepare.py` 写 `provenance.json`（环境 + 全部检查项 + 固定 pin）与 `prepare_report.json`。

## 5　尚未实现部分（不产生科研成绩；缺件清单）

**当前没有任何 A01 指标。** 五方案共用同一评测器与共同有效点集，但 A01 依赖项目已有评测入口，
以下都是**缺件**，不得用近似实现顶替：

1. **五方案共同评测器（最大缺口）**：现有 `large_image_inference/evaluate.py` 按「单方案 × 单条件」
   写 `summary.json`，README 明说「本实验不落预测缓存」；A01 需要同一批原始点上五方案的可比结果
   与**共同有效点集**（逐方案 `image_mask` 交集 + 逐方案覆盖率）。需要新实现（至少落逐点 mask
   或直接在五案循环内求交集），不能事后从 `summary.json` 反推。
2. **37×66 网格适配层**：`_wrap_get_image_feat` 仅整数 scale、`official_anyup_grid` 硬编码 2×；
   需要新的 `get_image_feat` 包装：目标网格可配、`patch` 改为「按像素空间/patch 14 采样」的
   坐标映射；并保证 `image_coord` 在 518×924 空间（复用 `LargeImageReader`/`LabLargeImageGeometry`）。
3. **BILINEAR / ANYUP 接入**：BILINEAR 直接 `F.interpolate` 27×48→37×66；ANYUP 调 `load_anyup`
   + `AnyUp(...)`（`output_size=(37,66)`, `use_natten=False`；`q_chunk_size` 需按显存实测选定）。
   **不得**用任何自写插值/自训模块冒充 AnyUp 权重。
4. **条件接入**：现有入口只有 `clean`/`yaw_m3`/`yaw_p3`。A01 还要求
   **模糊**（中心高斯，`experiments/image/rgb_quality_consistency/model.py` 的 31×31、σ=8、
   中央半宽半高——接入前读取并冻结同一实现）、**固定参考前视掩码**（复用项目既有
   `first_visible_camera`/`eval_conditions.py` 口径）。运动模糊/弱光、tx 0.2 m 是否纳入待定。
5. **37×66 patch 混类率**：现有 `diagnostics.mixed_patch` 只算 27×48 原生网格；各方案网格不同，
   需按方案网格分别统计并定义分母（建议：每个网格内「多类点 patch 数 / 有标注点 patch 数」，
   写进报告）。
6. **边界/几何分层**：项目边界定义在 378×672 网络像素空间（`geometry_calibration/edges.py`）；
   37×66 各方案的边界点如何对齐到原始点需固定为同一原始点定义，再分方案统计。
7. **效率专项**：需单独计时「图像编码 / AnyUp 上采样 / 点网络 / 对应」各自耗时与峰值显存
   （现有 `timeline` 只区分读盘/图像编码/点网络/对应/端到端；AnyUp 会增加一段独立开销）。
8. **固定 checkpoint 未定**：协议要求五方案共用同一 DITR checkpoint，需 lead 指定并写入
   `provenance.json`（路径 + SHA-256）。

需要接的既有函数（供实现时定位）：`large_image_inference/evaluate.py` 的 `configure_image_input`、
`LargeImageReader`、`LabLargeImageGeometry`、`frame_probabilities`、`_main`；
`pointcloud_lab/image_branch.py` 的 `load_anyup`、`official_anyup_grid`；
`pointcloud_lab/phase4_hooks.py` 的 `_wrap_get_image_feat`；
`pointcloud_lab/proposal_data.py` 的 `camera_geometry`。

## 6　已验证 / 未验证 / 阻塞

**已验证（本机可复现）**

- `python -m py_compile prepare.py` 通过。
- `bash -n run.sh` 通过（Git bash 5.2.37 / msys）。
- `python full_training/reproduction/A01_anyup/prepare.py --dry-run` 退出 0：本机无 `configs/paths.local.json`，
  8/15 必需项 MISS（`anyup_repo`/`anyup_paper_weight`/`ditr_root`/`config`/`weight`/`data_root`/`hf_cache`/`paths_file`），
  网格与 pin 检查 OK：`target_grid=(37, 66) native_grid=(27, 48) patch=14`；
  `target_is_integer_scale_of_native=False`（scale 1.3704 / 1.3750）。
- `protocol.json` 为合法 JSON；`grids.target.feature_grid` 与算术核对一致。
- 门槛行为实测：不带 `--dry-run` 的 `prepare.py` 退出 **1**（缺必需项不进入评测）；
  `run.sh eval-anyup` / `eval-native` 退出 **3**（待接评测器）；
  `A01_DELEGATE=1` 但缺 `A01_WEIGHT` 时 `eval-native` 退出 **3** 并列出缺前提。
- 官方 commit/权重 URL/SHA/API/网格约束由 `git ls-remote` + 源码 raw 读取 + 发布页核对（见 §2 表）。

**未验证（需服务器）**

- 37×66 下 DINOv2-L/14 位置编码插值规则、显存与时延（六路同批前向可能吃紧）。
- AnyUp 在 1024 维 DINOv2-L 特征上的实际数值行为与耗时（跨骨干外推）；`q_chunk_size` 取值。
- 五方案在真实 6019 帧上的任何指标、覆盖率、边界/远距/小目标分层。
- 上游 DITR `get_image_feat` 返回契约（`maps, aux, patch`）与 `image_coord` 覆盖是否被测试流水线接受
  （沿用 `large_image_inference` README 未验证 1–5 条，本机无 DITR 源码/数据/GPU）。

**阻塞**

1. 五方案共同评测器未实现（§5 第 1 条）——当前没有可产出 A01 成绩的代码路径。
2. 固定 DITR checkpoint 未指定（§5 第 8 条）。
3. AnyUp 资源未就位：本机无 `external/anyup` 与 `anyup_paper.pth`；服务器 `paths.local.json` 是否已写入
   三个 AnyUp 键未核实（历史回执显示一直缺）。
4. 本机无 nuScenes / DITR 源码与权重 / GPU，所有真实前向均未执行。

## 7　需决策问题（lead）

1. **固定 checkpoint**：A01 五方案共用作者权重（82.48 口径）还是 EXP-L2 control 末轮（82.320 口径）？
2. **ANYUP 的 guide 分辨率**：协议默认 guide=378×672（与 NATIVE 同一 RGB，且与 518×924/14 坐标空间
   解耦自洽）；若要用 518×924 作为 guide 需单列并改批内图像张量。选哪个？
3. **目标网格 37×66 是否坚持**：官方 API 支持；若为省显存/少改代码改走整数 2×（54×96），
   BILINEAR/ANYUP 可复用 `b1_grid_2x_linear`/`official_anyup_grid` 现有路径，但 37×66 与
   518×924 的 HIGHRES/UPRGB 几何须一并调整并重新登记。
4. **条件范围**：A01 是否纳入运动模糊/弱光与 tx 0.2 m？固定前视用项目哪个既有掩码定义？
5. **任务顺序**：A01 与 H06（Concerto，同为点云基础模型下游）是否共享评测器工作；
   `b1_anyup_official`（2×、训练路线）是否要与 A01 合并还是分开登记。

## 8　文件分工

| 文件 | 职责 |
|---|---|
| `protocol.json` | 固定资产（DITR/DINOv2/AnyUp pin+SHA）、官方 API 核实、五方案定义、条件、指标、复用点、阻塞与未实现清单 |
| `prepare.py` | 离线只读可行性核对；`--dry-run` 永远退出 0；写 `provenance.json`/`prepare_report.json` |
| `run.sh` | `prepare` 与五个 `eval-*` 骨架；默认「待接评测器」退出 3；显式 `A01_DELEGATE=1` 才转调既有图像级入口 |
| `README.md` | 本文件 |
| `provenance.json` / `prepare_report.json` | 本机 `--dry-run` 产物（**非服务器结果**；服务器重跑会覆盖） |
