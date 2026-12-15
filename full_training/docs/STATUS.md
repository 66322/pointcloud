# 当前决定与项目进度

## 2026 年 12 月 15 日 · 接手先读

**先读[完整训练方案](EXPERIMENT_PROPOSALS.md)与[95 次训练和 288 项评测复盘](../../docs/RESEARCH_PLAN.md#full-evidence)。** 四支各选直接对照。本机已有部分实现。新增实验继续按方案审核，尚未启动服务器训练或排队。此前[12 月 13 日复盘](../../docs/RESEARCH_PLAN.md#evidence-1213)与[研究讨论稿](../../docs/FOUR_BRANCH_RESEARCH.md)作依据。

| 要继续的工作 | 对照从哪里取 | 当前边界 |
|---|---|---|
| 复现论文或沿论文做改进 | [复现总表](../../docs/REPRODUCTION.md)及各论文原配置 | 复用 PTv3 的完整训练。DITR 现有成绩来自作者权重。独立训练待审 |
| 续做某组历史实验 | [实验总表](../../docs/EXPERIMENTS.md)中的同组参照和对应回执 | 12 月 13 日服务器补件已对应全部 129 项。P1、F0、M1 等按各组初始化和训练条件比较 |
| 比较新结构 | [待审实验设计](EXPERIMENT_PROPOSALS.md)列出实际参照与候选设置 | 先确认比较关系、训练和评测预算，有改动先写明原因再请用户决定 |

**12 月 14 日用户决定**　两张 H100，时间与方案数量不设上限。点云可独立对点云，比图像、几何对应、融合时各选相应任务的直接基线。沿各自完整轮次或步数，组内种子保持一致。撤回第 6 或第 10 轮收尾的提议。每轮保留损失、实测学习率、验证 mIoU 和类别错误，非分割任务记录对应主指标。详见[记录约定](EXPERIMENT_PROPOSALS.md#reporting)。

**协议来源**　[PTv3 自训](../../docs/REPRODUCTION.md)为 50 轮、种子 28024989。DITR 按作者实跑，nuScenes 50 轮、24549500，SemanticKITTI 50 轮、32226192。其他模型用各自协议。新任务的候选种子、周期和结构尚待逐项审核。历史 20261101 没有跨组通用含义。论文最终成绩和自训正式评测按同口径比较。

**决定来源**　12 月 9 日用户要求复用已有基线、按作者设置复现，12 月 13 日明确 AI 不得自行更换对照，12 月 14 日明确全程训练与四支独立。后续决定更新在此，实际结果填回原记录。

## 12 月 15 日 · 全量实验代码开发（DeepSeek）

**授权边界**　开发与单卡适配。用户要求复用已有 `codex20261213` 分支，新增内容只放在 `full_training/`。由用户手动在服务器实测，不启动正式训练、不排队、不删历史权重。按 [EXPERIMENT_PROPOSALS.md](EXPERIMENT_PROPOSALS.md) 已给出目的/算法/对照/协议的方案实现；仅提出研究角度的留在 FOUR_BRANCH_RESEARCH.md 作候选。

**12 月 15 日硬件决定**　DITR 根据显卡实际能力适配卡数与批量。nuScenes 先单卡试 12，另一张卡可独立开发验证。作者双卡各 6 保留为来源与可选布局。D0、F0、F 直接比较时保持同一布局。首测见 [D0 说明](../experiments/fusion/_ditr_base/README.md)。目前没有新服务器成绩。

**后续开发**　从本交接分支继续，先做 §4.1 剩余的 RGB 对照和 §5.2 已明确的匹配方案。不要用旧底座覆盖当前修复。F0 的 `original` 与 `masked_max` 同时改变池化与无效行残差，现有四组不能作为严格的双因素消融。新增“原池化、全投影后无效置零”组仍待审核。

### 本地代码范围与审阅结果

基于本机 `deepseek` 的 `38df2f5`，本次修订位于 `codex20261213` 的 `full_training/` 目录。下表记录 19 个已有目录，其中包括共享底座和无需训练的入口。目录存在不代表方案内的每组都已实现。旧的开发自检只覆盖部分逻辑，没有任何新增 H100 训练结果。对照选择和历史结果的解释以[本轮修订](EXPERIMENT_PROPOSALS.md#review-1215)为准。

- **训练与选模**　修正训练态 PTv3 只返回 loss 时取不到 logits、DDP 入口缺引用及统计汇总。D0、无效视觉隔离及独立修正沿作者 `data.val` 选模。`data.test` 分片回填的原始点成绩另列。实际学习率在调度前读取。点云底座与 RGB 底座按轮保存 `scenes/epoch_NNN.npz`，保留最新 `scene_confusion.npz`。
- **机制**　E 复用原 MLP，避免重复计算，按点与每个摘要质心的逐轴绝对偏移打分。E 的摘要和 U 的分组从 `unmix3d_offset` 和实际池化映射恢复原帧，已混帧的格不再追加相应残差。这不能消除原骨干已混入的上下文。回填训练使用原始逆映射与批内偏移，评测两头使用相同增强和全部分片。
- **验证边界**　CPU 检查了上游采样/拼批函数的小样本、原帧分组、零初始化回填与反向、区域打分梯度、分片分组和逐轮文件。真实标签与投影、全部稀疏卷积、双卡同步、显存和断点恢复仍待服务器确认。没有据此判定任何新方法有效。
- **下一次复用**　先查 P0 和作者 DITR 终评。需要归因时再审同实现 P0′、浅层单独对照及 F 的等覆盖、纯点对照。未另建训练或改历史回执。跨数据集入口仅表示有代码，各库可用模态、标签映射与实际覆盖需要分别核对。

| 目录 | 内容 | 对照 |
|---|---|---|
| `experiments/point/_ptv3_base` | 纯点 PTv3 训练+单次/十组 TTA 评测底座 | P0（78.17 / 80.62 复用） |
| `experiments/fusion/_ditr_base` | DITR D0 单卡优先 torchrun 50 轮 + clean/only_front/none 评测 | 作者日志 83.06 / 旧权重复评 82.48 |
| `experiments/image/_rgb_base` | RGB 稀疏监督图像分割底座（DINOv2 冻结+线性头） | 自建 RGB 基线 |
| `experiments/point/local_global_encoder` | E：5/10cm 子流形卷积局部 + 40cm 区域摘要交叉注意力 | P0 |
| `experiments/point/parent_child_decoder` | U：20→10/10→5 两级细节残差 + 逐通道门控 | P0 |
| `experiments/point/raw_point_head` | 原点回填头：附加通道置零 vs 格内偏移/强度差 | P0；两组互比 |
| `experiments/point/scan_neighborhood` | 扫描邻域四格（共享 32 维投影 × 欧氏/方向 × 常规/分路） | 四格互比 + P0 |
| `experiments/point/beam_sparsify` | 整束稀疏增强 vs 等量均匀丢弃（0.5/20%） | P0 + 两臂互比 |
| `experiments/point/class_balance` | 类频加权 CE、固定类别对背景误报抑制 | P0 |
| `experiments/point/occupancy_aux` | 占据辅助：本帧遮挡重建 vs 过去三帧配准占据 | P0 |
| `experiments/point/ema_training` | PTv3 EMA 0.999（仅成功更新递推，双曲线双权重） | 原参数曲线 |
| `experiments/fusion/invalid_visual_isolation` | 无效视觉隔离 2×2 四组（原赋值/掩码池化 × 全行/仅有效行） | 四组互比（原版为对照） |
| `experiments/fusion/point_independent_correction` | F 组：`z + m·g·δ` 独立点头 + 四层视觉 + 双损失 | D0 |
| `experiments/alignment/geometry_calibration` | 几何专项五项（偏航/平移/可见性/时差/多相机），无训练 | 输入标定 |
| `experiments/datasets/cross_dataset_transfer` | 冻结源模型 → SK 08 / STF（共同九类 + 原生类） | 只用九类表跨库比 |
| `experiments/point/full_point_model` | §3.6 完整纯点整网（整束增强+E+U+回填头+格内均衡损失）+ 四个完整 50 轮消融 | P0；消融互比 |
| `experiments/fusion/frozen_student_correction` | §6.3 冻结学生 O/P/V 三输出（已改 50 轮/28024989/预热+余弦/关 Mix3D；旧 6 轮配置标撤回） | P−O、V−P、V−O；T0 冻结 |
| `experiments/image/teacher_relation` | §7 训练期图像教师三学生（T1 类别关系 / T2 错位 / T3 对齐；已关图像增强、p0 对照） | p0 自训 PTv3 |
| `experiments/image/large_image_inference` | §8.1 插值大图与真实大图在正常及 ±3° 条件下补评 | 同权重原分辨率 |

### 12 月 15 日第二批开发（DeepSeek 续写）

先做 §4.1 剩余三组与 §5.2 两种学习式匹配，再按下表把 §4.2–§4.4、§5.3、§6.1 的剩余具体方案分出「可直接实现」与「缺关键条件」。新代码只写 `full_training/experiments/`，不改底座文件、不动 docs 以外内容。

| 方案 | 位置 | 状态 | 缺什么 |
|---|---|---|---|
| §4.1 多层等容量 / 语义与细节 / 块内 RGB（+打乱块内坐标对照） | `experiments/image/rgb_feature_variants` | **已完成**（四组同构，可训练 363,952；step 0 与底座逐位相等） | — |
| §4.2 中间层 12/18/24、3×3 低通局部差异、34 维块内 RGB、64 维隐层+逐通道门控、1024 维零初始化增量 | 同上（与 §4.1 三组是同一批模型） | **已完成** | — |
| §4.2 特征上采样（AnyUp 对照） | — | 缺条件 | 第三方实现与权重；本仓库无该依赖 |
| §4.2 输入超分对照组 | — | 缺条件 | 冻结超分模型权重（未授权下载） |
| §4.3 Cityscapes 稠密分割（SegFormer-B2、160k 步） | — | 缺条件 | mmsegmentation 库与 Cityscapes 数据均未确认 |
| §4.4 语义与深度几何（深度辅助头） | `experiments/image/rgb_depth_aux` | **已完成**（main / 等容量辅助头 / 训练期稀疏深度头 0.1×log SmoothL1，推理去深度） | — |
| §4.4 小目标与边界辅助 | 待开发 | 可直接实现（框来自 nuScenes 3D box） | 实例/框标注来源需确认走真实 box 而非伪造 |
| §4.4 模糊/一致性/生成天气 | `experiments/image/rgb_quality_consistency` | **已完成**（clean / blur / blur+一致性三组，clean/已见模糊/未见运动模糊/未见暗光四条件） | 生成天气需外部生成模型，单列缺条件 |
| §4.4 弱监督（点监督扩张、掩码扩张） | 待开发 | 可直接实现 | — |
| §4.4 基础模型适配（LoRA/全量/冻结） | 待开发 | LoRA/全量可实现 | DINOv3 需权重与缓存，单列缺条件 |
| §5.2 局部像素匹配 + 相机坐标回归 + 刚体求解 | `experiments/alignment/learned_matching` | **已完成**（两解法共用数据/特征/Kabsch，7 条件验证，截断 64 px 选模） | — |
| §5.3 九候选接入 DITR | 待开发 | 可直接实现（基于 `_ditr_base`） | 需先确认 D0 单卡/双卡布局后同布局训练 |
| §6.1 粗层与细层分工（原四层/固定最粗/粗语义+细差异/同容量本点） | `experiments/fusion/scale_division` | **已完成**（四组，父格按原帧+最后有效相机分组） | — |
| §6.1 覆盖与质量（六路/随机掉线/固定前视 + 质量门控） | 待开发 | 可直接实现 | 质量门控输入须来自图像与点分歧，禁用退化标签 |
| §6.1 缺失时是否需要生成（教师特征回归 0.1 余弦） | 待开发 | 可直接实现 | — |

**本轮同时修掉的底座缺陷**：`_rgb_base/train.py` 日志把 `frozen_parameters` 误从 `setup.audit_frozen()` 读取（该键在 `model.describe()` 里），会在开训前 KeyError；已改为 `describe["frozen_parameters"]`，底座 29 项自检仍通过。

**本轮验证边界**：五个新包均只做 `py_compile` + 纯 CPU 结构自检（合计 29/126/13/19/15 项），未读真实数据、未建真实 DINOv2、未上 GPU。每包 README 的「未验证」逐条列了需服务器核对的上游键名、显存与耗时。

### 尚缺的主要对照与实现（12 月 15 日更新）

1. 点云 E+U 单独组合仍缺：整网不能代替纯 E+U。
2. 图像剩余项：§4.4 小目标/边界、弱监督、LoRA/全量适配；§4.2 超分与特征上采样缺第三方权重。
3. 对应 §5.3 九候选接入 DITR、融合 §6.1 覆盖与质量、§6.1 缺失生成仍待实现。
4. 跨库独立训练、LitePT-S 作者协议仍待审。

### 已知开放决策（需用户拍板，不自行决定）

1. EMA 的 `model_best_raw.pth`：终评后是否删除（§3.6 说"临时保留到评测完成"）。
2. 回填头当前按普通验证代表点选模，原始点做终评。若改为每轮原始点选模需另审。
3. LitePT-S 配对种子（拟 28024989）是否可用；MixPT/JPT/PCE 缺公开源码或完整配置，标注待确认。
4. 开跑前核对服务器的 `ptv3_config` 和历史占据所需的 `raw_root`，不上传本地路径文件。

### 12 月 15 日晚 · 新增基线复现与科研诊断队列

依据 `基线论文复现/20261215_新增基线复现与科研诊断计划.md`，在 `full_training/reproduction/` 下为 R01–R08、A01 建立独立复现包（每包 `README.md` / `protocol.json` / `prepare.py` / `collect.py` / `run.sh`），R09/R10/H01–H08 登记在 `reproduction/conditional/`。队列总表、前置依赖、资源估算与未决问题见 **[NEW_BASELINE_QUEUE.md](NEW_BASELINE_QUEUE.md)**。

- 官方事实按 `git ls-remote` 的固定 commit 联网核对（R01 `436d048`、R02 `8dcd608`、R03 `e8a078e`、R04 `8eddcd0`、R05 `3c6deb7`、R06 `55b117f`、R07 Pointcept `77f87ab`、R08 `16c0c5c`、A01 `351807a`），逐项 `verified` 写入各 `protocol.json`；与计划文件不一致处已按官方文件更正并记录。
- 本机只做语法与离线自检：`py_compile` 全部通过；各 `collect.py --self-check`、`prepare.py --dry-run`、`run.sh` 语法通过；**没有任何新论文在 H800 上实跑**。
- 权重、独立 CUDA 环境（mamba-ssm、MinkowskiEngine、CUDA12.6 overlay）、panoptic/10sweeps 预处理、nuScenes-C、A01 公共评测器均登记为前置依赖或阻塞，见队列文档 §4。
- 尚未做的：通用「预测→原点→16 类公共诊断」评测器（A01 与各论文自训权重需要），待用户确认后再加，不在本批自行实现。

**并在合并的套件中未决定**：A01 固定 checkpoint/目标网格（37×66 或 54×96）、各论文两卡 batch 适配方式（每卡减半+梯度累积 vs 减小全局 batch）、R08/H06 非商业许可、R10 下游配置 404、H04 优先级。

## 服务器记录范围

先查 [main 的服务器回执](https://github.com/66322/pointcloud/tree/5e0092fdf52940ffcc8e6f259947505d29c5ddf2/records)，其最近归档为 12 月 11 日 15:02（北京时间）。再查本分支 12 月 13 日 22:06 的[原始进度与回执索引](../../records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/progress.json)，用户已用提交 [55339d4](https://github.com/66322/pointcloud/commit/55339d462db591d3aaa3e14c749a7c14729fb07c) 上传。进度仅代表采集时的旧队列。

## 已核实的历史进展

- [历史总表](../../docs/EXPERIMENTS.md)汇总 [574 份任务回执](../../records/analyses/all_job_receipts.csv)。按批次和任务去重后有 535 项，完成 95 次训练、271 次评测、61 次诊断，另有 101 项阻塞、4 项失败、3 项复用。11 月另补 17 次评测，合计[288 条](../../records/analyses/evaluation_evidence_20261214.csv)。94 次训练和 284 条评测来自 2、6、10 轮。错误标签映射涉及的离线诊断已撤回，原始记录保留。
- PTv3 已完成自训和十 TTA 终评，普通验证最佳 78.17、终评 80.62。DITR 作者权重复评 82.48，尚未独立训练。权重位置见[复现记录](../../reproduction/ptv3/README.md#自训权重定位)。
- 用户回传的 73 项成绩与服务器上传全部一致。129 项中完成 30 次训练与 73 次评测，阻塞 23 项，复用 3 项。7 项沿用旧训练未获确认，牵连 13 项评测，另 3 项 M1 偏移评测未达原定条件。[逐项原因](../../docs/EXPERIMENTS.md)已核对。无需重启队列。
- [按场景配对复算](../../records/analyses/redesign_20261213_comparisons.csv)显示，P1 逐点残差增加 0.375，去掉一个高影响场景后变为 −0.159。F0 隔离组合在六路提高 0.506。M1 模糊增强在模糊下增加 0.911，一致性的额外抗模糊收益尚不明确。差值单位为 mIoU 百分点。
- 在前视条件下，F2 联合组开图后净改对 127,255 点。区域融合加本点细节后比仅语义组在前视锥内 +1.222，锥外 −3.554。支持度路由投影行数减少 86.31%，六路计时基本不变。结论及局限见[第 23 节](../../docs/RESEARCH_PLAN.md#evidence-1213)。
- 重构版 [F0](../../experiments/invalid_visual_feature_isolation/) 和 [P1](../../experiments/point/local_structure_residual/) 有数据入口，尚无该版本的 H800 训练验证。本分支以 `deepseek/refactor` 的 `a4a3a11` 为起点，只同步研究记录与说明。其他本地分支的代码修复不在本次同步范围。

## GitHub 轻量记录同步

服务器记录同步到 [codex20261213](https://github.com/66322/pointcloud/tree/codex20261213)。[终端记录](../../records/experiments/redesign_simple_20261210_024032/20261213_terminal.txt)和[当时的对照](../../records/analyses/redesign_20261213_reported.csv)保留供追溯。实际来源、时间和训练设置以服务器原件为准。

**本批已经上传，无需重新采集。** 下列为后续同类采集的示例。从独立同步副本读取相邻项目的目标运行目录。[采集脚本](../../scripts/collect_server_receipts.py)只用 CPU 和 Python 标准库，写入同步副本的 `records/server_uploads/<run_id>/<UTC 时间>/`，不写原运行目录。

```bash
dest=$(python scripts/collect_server_receipts.py --research --run ../pointcloud/runs/redesign_simple_20261210_024032) &&
git status --short -- "$dest"
```

- `progress.json` 的 `research_counts` 汇总实际收到的配置、轨迹、逐类评测及阻塞原因数量。`terminal_evidence` 按任务定位原件，未变化的回执可引用之前的时间目录。只将本次生成的目录推到 `codex20261213`。
- `blocked.json` 单列阻塞说明、依赖状态、原条件和已有的按场景判断结果。原因取队列或任务状态的脱敏摘录，未提供时留空。查看是否有未通过阈值、历史复用缺证或依赖未完成等情况，区分实际运行异常。
- `jobs/` 中的 `planned_protocol` 来自批次配置，实际训练看 `experiment.json` 和 `provenance.json`。`training_samples` 保存 `trajectory.jsonl` 中已记录的轮次、步数、损失及可用的学习率等字段。旧版通常每 20 步采样。没有记录的学习率或验证成绩不反推，采样损失均值不视为全轮均值。
- 评测保留已有的逐类 IoU、混淆矩阵、分组、同权重点头对比、投影行数、耗时和场景混淆矩阵。大于 2 MB 的汇总只提取统计字段，纯点参考视角保留六路与仅前视。数据、权重、逐点预测和整份训练日志留在服务器。收到新回执后按 `run_id + job_id` 对照，不重复累计。

## 仍缺的历史证据

- 若能找到 PTv3 自训原日志，补第 2、6、10、20 轮和最佳轮。12 月短训缺逐轮验证和实测 LR。旧运行环境有未提交改动，差异文件未附。28 项评测没有场景矩阵。均不为补表重训。
- [固定点集的相机覆盖对照](../../records/analyses/camera_coverage_effects_20261213.csv)是旧回执复算。六路外分数变化的具体原因还需分离，不能直接归因于某个模块。
