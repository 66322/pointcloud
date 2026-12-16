# PTv3 复现（Pointcept / PointTransformerV3）

PointTransformerV3 官方 nuScenes 单帧语义分割（纯点 XYZI、16 类 mIoU）。[论文表 22](https://arxiv.org/html/2312.10035v2)验证 80.4、测试 82.7。[作者模型库](https://github.com/Pointcept/Pointcept/blob/72a799353c568c29a3365c02a15129ebe7fe637a/README.md)验证 **80.3%**（4 GPU、全局 batch 12、50 轮、无额外数据、十组 TTA）。

## 固定版本

| 项 | 值 |
|---|---|
| 官方源码 | Pointcept `v1.5.1` @ `72a799353c568c29a3365c02a15129ebe7fe637a` |
| 服务器实际兼容提交 | `f3dc35d`（在 v1.5.1 基础上做运行兼容，见下"差异"） |
| 官方配置归档 | `5e25cfaf759289b03db1f90f143b3dc5172929d3`，`nuscenes-semseg-pt-v3m1-0-base/config.py`，SHA-256 `e76714db…edb68804` |
| 项目内纯点探针 pin | `POINTCEPT_PTV3_PIN = 4e277e68…`（供 point-foundation 探针用，**与本次复现不是同一用途**） |
| DITR 侧点算子来源 | DITR `f66d1da` 的 `point_transformer_v3`（官方 tag 的 AST 已对照） |

## 本次实际执行协议（登记为「官方协议的单卡硬件适配复现」）

| 项 | 官方 | 本次 |
|---|---|---|
| 卡数 / 每卡 batch | 4 卡 × 3 | **单卡 × 12** |
| 全局 batch | 12 | 12（一致） |
| 轮数 | 50 | 50 |
| seed | 28024989 | 28024989 |
| 初始化 | 官方随机初始化 | 同 |
| AMP / FlashAttention | 启用 | 对齐 |
| TTA | 十组（五尺度 × 原/翻转） | 自训最佳权重终评 **80.62%** |

> 单卡每卡 12 与四卡每卡 3 即使全局 batch 相同，**非同步 BN、Mix3D 局部组批、DDP 采样与随机流仍可能不同**；因此这是硬件适配复现，不是逐细节等价的四卡复现。发布配置的历史执行 Git SHA 未完全公开，不能声称重建了作者环境。

## 结果

| 项 | 数字 | 证据 |
|---|---|---|
| 作者公布 | 论文验证 80.4%，模型库 80.3% | [作者训练日志](https://huggingface.co/Pointcept/PointTransformerV3/blob/5e25cfaf759289b03db1f90f143b3dc5172929d3/nuscenes-semseg-pt-v3m1-0-base/train.log)第 48 轮普通验证 78.31，十组终评 80.32。与项目自训记录分列 |
| 作者权重 + 十 TTA 复评 | **80.31%** | 2026-12-05 稳定回执 |
| 自训 50 轮 | 117,155 有效更新 | 训练回执 |
| 自训训练期最佳普通验证 | **78.17%** | 用户日志 |
| **自训最佳权重 + 官方十 TTA 终评** | **80.62%** mIoU / 86.63% mAcc / 94.73% OA | `records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/PTV3-OFFICIAL-NUSCENES__scratch.json`（6019 帧，tta=10，completed，2026-12-05 10:02 UTC） |

**自训十组终评 80.62%。** 比同项目作者权重复评 80.31 高 0.31 个百分点，比论文验证 80.4 高 0.22，比模型库 80.3 高 0.32。作者完整曲线见[来源比较](../../docs/RESEARCH_PLAN.md#full-evidence)。
逐类 IoU 见回执 `summary.json.per_class`。

### 自训权重定位

训练回执 [__train](../../records/server_uploads/continuous_r01_window/20261205_070113_254149_UTC/jobs/PTV3-OFFICIAL-NUSCENES__train.json) 的 `summary.json.best_weight` 指向

`<project_root>/pointcloud/runs/continuous_r01/continuous_r01_window/jobs/PTV3-OFFICIAL-NUSCENES__train/model/model_best.pth`

摘要的权重哈希与 [__scratch](../../records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/jobs/PTV3-OFFICIAL-NUSCENES__scratch.json) 终评一致。`provenance.weight` 记录的默认作者路径不能用来定位自训文件。路径来自历史回执，当前文件是否仍在需服务器确认。作者与自训终评均已有结果，无需重评。

### 固定版本与原运行器

上面两个权重复评都由**官方复现运行器**执行，该运行器的代码和它强制的校验常量如下
（历史提交 `9c08646` 与 `a08b953` 可查：
`pointcloud_lab/official_ptv3.py` 与 `pointcloud_lab/official_ptv3_identity.py`；
**已回补当前候选分支**；完整运行仍需固定 Pointcept 源码、GPU 与权重，本机无法验证）：

| 项 | 值 |
|---|---|
| 上游基线 commit | `72a799353c568c29a3365c02a15129ebe7fe637a`（Pointcept v1.5.1） |
| 官方配置 SHA-256 | `e76714dbd93b7eed2e436df0cc2041072d17b1225ef0fd9897283d47edb68804` |
| 作者权重 SHA-256 | `e2774d2fa1dd33e640a514afe0bd1e5af94eb08be19d08d1f9402f20dfd6db94` |
| 自训权重 SHA-256 | `48a47d123a78c488f9e3767113b078e3bd7b8845e2cd4d9d9d36f3a7254e7400` |
| 运行器强制的训练配置 | batch **12**、epoch **50**、seed **28024989**、`data.test.split == "val"`、**10** 组 TTA |
| 运行器强制的规模校验 | 模型参数 **46,159,312**；训练输入 **28,130** 帧；验证 **6019** 帧 |
| 指标解析口径 | 必须恰好一组 `Val result: mIoU/mAcc/allAcc` + 16 行 `Class_i` 逐类结果，否则报错 |

这些常量是"结果可追溯"的一部分：改动任一项都不再是同一个复现。
分支另有一个 `official_ptv3_identity.py`（单张 identity 增强的再评测），
用于把"训练期普通验证"和"十 TTA 终评"之间的距离量化；它已回补当前候选分支，尚未在本轮真实环境验证。

**78.17% 是训练期普通验证（单次前向），不能与 80.62% 的十 TTA 终评作同协议差距。**
若要量化这一差距，应使用分支上的 `official_ptv3_identity.py` 做"单张 identity 增强"再评测，
而不是直接比较两个不同口径的数字。
详细记录：[`records/experiments/continuous_r01_window/README.md`](../../records/experiments/continuous_r01_window/README.md)

## 协议差异（13 维度，逐项登记）

完整对照见 [`docs/PTV3_OFFICIAL_PARITY_AUDIT.md`](../../docs/PTV3_OFFICIAL_PARITY_AUDIT.md) 与
[`records/analyses/ptv3_official_parity.csv`](../../records/analyses/ptv3_official_parity.csv)。

下列对照中的 batch 6、末轮权重和单次推理属于历史项目短训。官方自训采用单卡 batch 12、最佳权重和十 TTA。

1. **Block 与稀疏特征**：官方 tag 在 `Block.forward` 末尾调用 `replace_feature`；DITR 显式接回返回值，并引入 LayerScale（当前 `init_values=None` 即 Identity）。未在 CUDA 上做逐层差分。
2. **Mix3D**：概率 0.8 一致，但单卡每批 6 帧与 4 卡每 rank 3 帧的混合组成不同。
3. **Scheduler**：OneCycleLR 规则相同，但 batch 与总尝试数不同 → LR 随数据进度的有效轨迹不等价。
4. **Epoch 与更新**：官方 4 卡名义 2,344 次/轮；项目同帧数下 4,688 次/轮（batch 6），本次单卡 12 为 2,344 次/轮。两种协议每轮都是 28,128 帧输入。
5. **验证选权重**：官方 `eval_epoch=50` + `PreciseEvaluator(test_last=False)` 选 `model_best`；历史项目短训读末轮 `model_last.pth`。
6. **TTA**：官方十组；若登记十组 TTA 必须显式配置并核对 `test_aug_count=10`（已按"必须修复"处理）。

## 与项目内部纯点基线的关系

`b9_fresh_lidar`（项目 Batch 6、2 轮、单 TTA）得到 **62.99%**，属**项目独立纯点筛选**，不是官方复现，不能与 80.3% 直接比较。
网络规格一致（Embedding 4 输入、5 级编码 / 4 级解码、stride 2×4、线性头 64→16），点算子来自固定 DITR 分支。

## 待办

1. 若要与作者结果做严格同协议对照，还需补：4-rank 每 rank batch 3 的条件、官方选模流程、原点指标核验。
2. 仓库未收到第 2/6/10/20 轮普通验证成绩；按新规则**不为此重训 50 轮**，
   若服务器日志仍在可只读提取。
3. 十组 TTA 终评回执已存在（80.62 / mAcc 86.63 / OA 94.73，6019 帧，tta=10，completed）。
