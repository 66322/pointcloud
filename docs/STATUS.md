# STATUS — 实验进度（2026-12-31）

**最新服务器回执为 2026 年 12 月 31 日北京时间 15:12。** Codex 补充队列已经接管 GPU 0，S6_01 从第 15 轮断点恢复并完成第 16/50 轮，当前最佳验证 mIoU 为 **79.7510**（第 16 轮）。其中 `E02P_full_multiview_50ep` 已通过三次更新的小批启动探针，另外三组 E02+ 已加入队列但没有单独的 GPU 探针回执。SAM2 已通过单帧真实数据加载和区域提取。S6_01 尚未完成 50 轮和三种输入条件的正式终评，E02+ 也尚未开始完整 50 轮训练。详见[下午服务器终端回传](../records/experiments/gemini_gpu0_next_stage_20261228_r02/receipts/20261231_1512_CST_supplement.txt)。

上午 10:26–10:27 的[原始 Gemini 队列回传](../records/experiments/gemini_gpu0_next_stage_20261228_r02/receipts/20261231_1026_CST_terminal.txt)保留为历史快照，不再作为当前队列状态。

[实验手册](EXPERIMENTS.md#running) · [本批结果与只读查询](../records/experiments/gemini_gpu0_next_stage_20261228_r02/README.md) · [E01/E02 有图点与无图点复算](../records/analyses/v3_e01_e02_comparison_20261228.md#coverage) · [论文复现](REPRODUCTION.md) · [历史审计](audits/cleanup_20261216/README.md)

<a id="gpu0"></a>

## GPU 0 · LitePT 和相机失效实验

| 任务 | 训练进度 | 目前能报告的 mIoU |
|---|---|---|
| S2_01 · 项目版 LitePT-S 纯点云 | 已完成 50 轮 | 最佳权重单次终评 **77.3807** |
| S2_02 · 项目版 LitePT-S* 纯点云 | 已完成 50 轮 | 最佳权重单次终评 **78.1991** |
| S3_01 · LitePT-S + DITR 融合 | 已完成 50 轮，最佳第 49 轮 | 最佳权重正常六路单次终评 **81.5069**（mAcc 88.6656，OA 94.3791）。[轻量回执](../records/server_uploads/gemini_gpu0_next_stage_20261228_r02/litept_50ep/README.md) |
| S6_01 · 相机失效训练 | 运行中，16/50 轮，断点恢复 | 第 16 轮正常六路验证 **79.7510**，当前最佳。缺相机效果待评 |
| E02+ 四组补充实验 | `E02P_full_multiview` 探针通过，四组均已入队，尚未开始完整训练 | 探针 `origin_miou=2.5349` 不是正式成绩 |

S6_01 让模型在训练时遇到相机掉线或画面损坏，检验它还能否靠点云分清物体。第 16 轮回执记录 data=214.0 秒、训练计算 2623.6 秒、验证 471.3 秒，当前没有新的完整结束时间估计。训练完成后还要评测正常六路、仅前相机和无相机三种输入。

- **已复用的 3 项**是 S2_01、S2_02、S3_01，不会重复训练。
- **当前运行的 1 项**是 S6_01，使用 `model_resume.pth` 从第 15 轮恢复。
- **已加入补充队列的 4 项 E02+**是 `E02P_ab1_grad_isolation_50ep`、`E02P_ab2_multiview_boundary_50ep`、`E02P_ab3_blind_diffusion_50ep` 和 `E02P_full_multiview_50ep`。只有 `E02P_full_multiview_50ep` 有三次更新探针通过回执。四项均为 50 轮、batch 12、训练 workers 16、验证 workers 8，保持 Gemini 的 `WARMSTART=none`，尚未产生正式训练成绩。
- **SAM2** 已通过单帧测试并生成 333 个区域，但全量 28,130 帧缓存的 `manifest.json` 尚未核验。S3_02、S3_03、S4、S5 相关任务仍不能写成已启动或已完成。
- 上午原始队列记录的“3 完成、1 运行、5 等待、10 跳过”只描述 10:27 的旧控制器，不能直接套用到当前补充队列。
- **累计完成 11 次 50 轮训练**，包括[早期 8 次](EXPERIMENTS.md#long)和本批 3 次。S6_01 尚未计入。训练、复现、准备缓存、诊断和条件任务分开统计。

批次为 `runs/gemini_gpu0_next_stage_20261228_r02/`。12 月 28 日的[启动记录](https://github.com/66322/pointcloud/blob/7216472b960ac07436db57ffc87f6339b435b4e9/docs/STATUS.md#gpu0)保留当时的预检与配置。上午原始批次使用 `codex-next-stage-review-20261228` 的[队列配置](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/configs/training/gemini_gpu0_master_queue_20261227.json)、[调度逻辑](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/full_training/experiments/next_stage/gpu0_queue.py)和[启动脚本](https://github.com/66322/pointcloud/blob/46c137077579e324c65b1db9ac1c21b4c6fab30a/scripts/start_gemini_gpu0_queue.sh)。下午当前控制器是 [Codex 补充队列提交 `1b2c021`](https://github.com/66322/pointcloud/blob/1b2c021065971161ae9f22c30a92db6f00e14a0a/scripts/gpu0_supplement.py)。

## V3 首阶段，12 月 28 日回执与 29 日复算

- E01 `E01_s1_d0_v3_r01` 已完成 50/50 轮训练，最佳轮为第 32 轮。完整轻量回执已写入 `main` 的 `v3_stage1_20261221_r02/E01_s1_d0_v3_r01/`。原始来源提交为 `7984faa594197ed561c08f698fc4dcf58bb96def`，本次同步提交以本页顶部的最新 main 提交为准。E01 共完成 9 项评测，其中 6 项为 TTA1，3 项为末轮 TTA10。
- E02 `E02_s1_f05a_v3_r01` 已完成 50/50 轮训练，最佳轮为第 36 轮。`best / clean / tta1` 的 `fused` mIoU 为 **81.1739**，`point_head` 和 `closed_vision` 均为 **77.5481**。完整指标和配对统计见[批次总结](../records/experiments/v3_stage1_20261221_r02/README.md)与[跨实验分析](../records/analyses/v3_e01_e02_comparison_20261228.md)。
- **两份最佳权重的比较。** E01 `best/clean/tta1` 为 **82.5635**，E02 为 **81.1739**，低 **1.3896 个百分点**。按同一原始相机覆盖分区，有图点低 **0.8366**，无图点低 **8.5714**。该分区可由现有矩阵复算。无图点指原本投不到任何相机的点，与人为关闭相机的实验不同。
- **V3 末轮比较仍缺一项。** [原协议](https://github.com/66322/pointcloud/blob/84390cb6ac9500e3cc4e03c7f56032135e3152bf/full_training/experiments/v3/v3_protocol.json#L110-L111)指定 `last` 为主、`best` 为辅。E01 `last/clean/tta1` 为 **81.2581**，E02 同项未归档。不能用第 50 轮训练期普通验证或最佳权重代填，也不能据此触发依赖末轮差值的名额。
- E02 `fused` 相对 `point_head` 错误改正确 1,024,275 个点，正确改错误 514,002 个点，净改正确 510,273 个点。在不允许图像修正的点上，改动为 0。`closed_vision` 与 `point_head` 数值相同，但这项回执尚未证明物理跳过图像编码。
- E02 回执已直接上传 `main`，提交为 [`2b8bd67`](https://github.com/66322/pointcloud/commit/2b8bd675b16b7224427e9d14492b4893ab9f8108)。本次上传为 13 个轻量结构化文件，权重、点云、逐点预测和完整日志仍保留在服务器。作业 JSON 虽列出 `evaluation/eval_config.py`，该文件不在本次提交中，已登记为证据缺口。
- `main` 当前允许在授权范围内直接推送实验回执和文档，不要求 PR 审查。禁止强制推送和删除分支的规则仍保留。

## 2026-12-23 服务器资源清单

[数据集、权重和源码路径](../records/server_uploads/resources/20261223/README.md) · [JSON 清单](../records/server_uploads/resources/20261223/inventory.json)。资源清单已补记 SAM2 权重、单帧实测和 Utonia/Open3D 等已知问题。旧配置中的 SemanticSTF、SemanticKITTI 及其彩色图像路径均缺失。SemanticSTF 另有 250 对验证点云与标签，已有 ZIP 包含三套划分。S3DIS 和 ScanNet 已核对分区数量和首个样本字段。WHU 未见实际点云，Volt 主权重和 VaViT 压缩包只见部分下载。见[统一存放规范和手动命令](DATASET_STORAGE.md)。

## 2026-12-24 历史快照：实验综合台账

- [实验与 95 项训练追溯](EXPERIMENTS.md) 已增加当前综合台账，统一记录已完成训练、当前服务器队列、V3 名额、已写代码但未执行的 FSC/GSRC 候选、实验反馈、去重规则和后续队列。
- 仓库已有 docs/EXPERIMENTS.md 作为唯一实验索引。历史总账、V3 名额和外层 FSC 计划属于不同统计口径，不能相加。
- 这是 12 月 24 日的历史快照。其时服务器状态为 E01 训练完成、评测进行中，E02 等待排队。12 月 28 日的完成状态以本文件顶部的 E01/E02 更新和仓库回执为准。
- 当时推荐先收齐 E01、核验 E02 并做三头分析。该阶段现已完成，E03–E08、C01/C02、V01/V02 和 GSRC 大矩阵仍没有新的真实训练回执。

## 2026-12-21 历史记录：V3 后续实验接续

- 用户回执显示修复版 `84390cb` 首阶段在 `runs/v3_stage1_20261221_r02` 启动，E01 已通过首次真实参数更新并持续训练，GPU 0 利用率 100%。该回执未包含 50 轮训练完成或正式评测结果。
- 后续条件模型、前视专训、真实残余证据采集和名额选择接入训练及评测，采用单独代码快照和输出根目录。GPU 0 接续控制器等待原 E01/E02 锁自然释放，并核实正式回执后调度；GPU 1 继续由现有任务使用。详见 [V3 运行说明 §5.2](../full_training/docs/V3_RUNBOOK.md#52-v3-后续名额接续)。
- 2026-12-21 用户明确确认 F05a-G 判据为至少两次固定批深检的双头梯度余弦为负。V3 其他已登记阈值、完整 50 轮和 s1/s2 名额执行规则沿用。
- 后续模型的真实 CUDA 训练与评测尚待接续服务器运行。新条件和前视训练先用固定全局 batch 12 做独立三次成功更新和普通验证实测，通过后开始正式 50 轮训练。

## 2026-12-21 历史记录：V3 首阶段启动准备

- 用户在服务器启动 `main@8661b2a` 的首阶段队列。GPU 0 空闲，NCCL 单卡初始化成功，E01 在模型构建阶段因 DINOv2-L/14 Reg4 本地缓存缺失退出，尚未进入训练更新。用户随后以同一 timm 模型在 CPU 成功准备作者预训练缓存（`DINOv2 loaded: 1024`）。修复了后续会触发的 V3 布局哈希问题，队列增加缓存路径绑定及只读预检。重试使用新运行根目录，保留首次失败记录。
- 用户授权审查、修复并同步 V3 到 `main`，服务器由用户手动启动；当前 GPU 1 有其他任务，本次 E01/E02 使用 GPU 0 串行训练与评测（均单卡 batch 12，50 轮，s1）。
- 独立 AI 比对本地 DITR 测试采样源码，发现并复检通过 F05a 重叠分片回退修复。新增单卡执行队列，检查所选卡占用及训练/评测完成回执。见 [运行说明](../full_training/docs/V3_RUNBOOK.md) §5.1 和 [复检记录](../full_training/docs/V3_IMPLEMENTATION_REPORT.md) §7。
- 在 2026-12-21 这一历史时点，尚无真实 GPU 训练、正式评测或科研结论。随后 E01 和 E02 均取得完整训练与评测回执。E03/E04 等后续名额仍需真实机制证据，未接线模块及 V01/V02 仍待开发。

## 2026-12-20 历史更新：V3 实现候选

- DeepSeek 在独立工作区 `pointcloud_deepseek` 的 `deepseek` 分支实现第三版三分支分割实验代码（基点 `3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5`）：V3 有效配置/名额与静态端点 dry-run、五个训练入口的双权重 `best/last/resume` 与幂等收尾、显式角色/TTA 评测与隔离输出、掩码/深度与 F04b/F05a 修正、F05a 设备端遥测与首 5 梯度/双头深检、三张底表、同点配对/残余交叉/六报表/固定决策规则、条件模块与压力/TTA 工具。
- 已做本地 CPU 自检/合成与入口边界测试；**未连接服务器、未训练、未读写已有权重或数据、未开跑/排队、未 push、未合并 main**，没有新增实验成绩或科研结论。运行说明与逐项证据见 [V3 运行说明](../full_training/docs/V3_RUNBOOK.md) 与 [V3 实现报告](../full_training/docs/V3_IMPLEMENTATION_REPORT.md)。
- 主要待办：另一 AI 独立复检；授权后进行 E01/E02 的真实 GPU 短测与完整训练、E01/E02 三条件双权重评测、真实配对/残余/成本报表；除 F05a-G 外的条件模块尚未接入训练主循环，未接线前不得启动相应名额。

## 下一步需要的证据

1. [读取 S3_01 终评和三份错误日志](../records/experiments/gemini_gpu0_next_stage_20261228_r02/README.md#read)。S6_01 完成后核对同一权重的三种输入评测。先确认 SAM2 全量缓存 `manifest.json`，再决定依赖任务如何接续。
2. 若沿用原 V3 末轮判据，先查 E02 末轮终评是否已在服务器生成。若没有，所缺的是第 50 轮权重的原始点评测，无需为此重训。研究相机失效时再单列仅前视、关闭对应等控制条件。
3. 先检查无图区域的类别误报与漏检。当前结果能定位差距，尚不能证明跨点传播受限、联合训练或实现错误是主因。

## 资产与缺口

- [实验与 95 项训练追溯](EXPERIMENTS.md)；[论文复现](REPRODUCTION.md)；[方案唯一入口](EXPERIMENT_PROPOSALS.md)。
- `source_snapshot`、工作区 SHA/dirty、上游与当前迁移代码分别登记；缺失的工作区 diff、日志、数据与权重不能由整理恢复，见 [缺证清单](audits/cleanup_20261216/EVIDENCE_GAPS.md)。
- 历史 PR 与分支保全依据见 [远端归档清单](audits/cleanup_20261216/REMOTE_ARCHIVE_MANIFEST.tsv)；四个本机独有历史版本见 [本机资产](audits/cleanup_20261216/LOCAL_ONLY_ASSETS.md)。后续不得擅自删除历史标签和备份。
- 正常获取远端、在授权范围内直接推送 `main`、提交文档和复检允许。服务器操作和训练仍须单独授权。

旧状态原文见 [历史快照](archive/STATUS_before_integration_20261216.md)。
