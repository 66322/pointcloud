# STATUS — 当前状态（2026-12-26）

[实验手册](EXPERIMENTS.md) · [已完成的七次完整训练](EXPERIMENTS.md#long) · [E02 最近进度](EXPERIMENTS.md#running) · [下一阶段做什么](EXPERIMENTS.md#next)

## 2026-12-26 更新　实验综合台账

**E01 已完成。E02 已于 12 月 26 日 23:49:42（北京时间）主动中断。** E02 最后完整完成第 38/50 轮，旧调度器、`torchrun` 和实际训练进程均已退出。两项属于 `v3_stage1_20261221_r02`，E02 的恢复仍必须使用原冻结代码和原输出目录。证据见[中断回执](../records/server_uploads/v3_stage1_20261221_r02/20261226_234942_CST/e02_interrupt_observation.md)。

| 任务 | 目前能确认的进度 | 接下来需要什么 |
|---|---|---|
| E01 · 原版 DITR | 50 轮训练、9 次终评全部完成。[12 月 25 日上传的原件](https://github.com/66322/pointcloud/tree/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01)已补齐 12 月 24 日尚缺的成绩 | 九份评测状态和摘要齐全。训练目录里的 `eval_status=pending` 已滞后。本批原定评测已齐，后续另按新规则补测最佳权重 |
| E02 · 点云先判断，再用图像修正 | 已完成第 38/50 轮。第 38 轮普通验证为融合 81.2179%、修正前 77.2109%。23:41:46 保存 `model_resume.pth`，23:49:42 停止。旧六项终评均没有回执 | 新队列第 1 项从第 38 轮恢复到第 50 轮，第 2 项只做 `best/tta1/clean`。原五项评测暂不启动 |

**E01 最值得记住的结果。** 原定第 50 轮单次评测，六路正常时 mIoU 为 **81.26**，仅保留前视对应时为 **52.37**，屏蔽全部图像对应时为 **42.28**。只保留前视后，原本六台相机都投不到的点也下降了 **21.76 个百分点**。这提示要追踪图像信息在点之间如何传递。屏蔽对应时图像编码器仍在运行，42.28 不能当作纯点模型成绩。

[手册中的主要结果与分区对比](EXPERIMENTS.md#fusion50) · [E01 详细记录、训练曲线、误判类别与复算方法](../records/experiments/v3_stage1_20261221_r02/README.md)

**收到 E02 终评后先看两件事。** 第一，在相同权重角色和相机条件下，按场景比较 E02 和 E01，看看正常输入有没有损失。第二，在 E02 同一次推理中数点云原先认错而图像改对的点，也数原先认对却被改错的点。优先看车身边缘、卡车和小汽车、路面和人行道。关闭视觉的输出复用了点云预测，不能额外算一份独立纯点实验。详见[第二章](EXPERIMENTS.md#running)。

## 下一项科研任务

**12 月 27 日更新。[下一阶段完整计划](EXPERIMENTS.md#next)按实际研究顺序展开。** E02 已停止，断点已保留。新的队列已经登记，顺序是 E02 恢复、E02 精简终评、LitePT、VINO、Utonia，再进入 LitePT-DITR、点对区域和训练期图像教师研究。具体网络结构、损失、诊断和服务器命令见[下一阶段具体实验方案](../full_training/docs/NEXT_STAGE_DETAILED_PLAN_20261227.md)。队列文件见 [`next_stage_queue_20261226.json`](../configs/training/next_stage_queue_20261226.json) 和[队列说明](../full_training/docs/NEXT_STAGE_QUEUE_20261226.md)。 连续入口是 [`next_stage_queue.py`](../full_training/experiments/v3/next_stage_queue.py)。它不会把尚未实现的 N1、N2、N3 当成可运行实验。本次没有替用户在服务器执行启动命令。仓库已经补上连续调度入口，用户启动一次后，队列会自动完成可运行任务，失败任务会保留日志并转到不依赖它的下一项。

**12 月 27 日启动故障记录。** 首次队列使用裸 `python` 和 `torchrun`，服务器 `bash -lc` 将任务切回 base Python 3.7，导致 E02 在导入阶段报 `:=` 语法错误。改用项目环境后，E02 又在 DINOv2 初始化时发现离线 HF 缓存未被正确传入。该问题属于队列接入层的环境传递缺陷，不代表原 E02 断点损坏。队列入口现已固定子任务解释器、禁用登录 shell 对 PATH 的改写，并从 `paths.local.json` 传递 `hf_cache`。重新启动前仍需核对服务器缓存目录确实包含 `timm/vit_large_patch14_reg4_dinov2.lvd142m`。

**启动故障复盘与修复。** 上一阶段已经登记了 DINOv2 的固定缓存位置 `/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache`。后来用 `find -type f` 检查时没有跟随 Hugging Face 快照下的符号链接，因而把“没有显示实体文件”误写成“缓存没有下载完成”。服务器资源清单实际记录了 `snapshots/.../model.safetensors` 指向 `blobs/c893d72294d4c327e631ff92f428dbc14c4f93cb5581b6c5f9d89bb5d17def27`。真正的第一次失败是新连续队列没有把 `paths.local.json` 的 `hf_cache` 传给子进程，子进程回到默认缓存并触发了离线下载请求，这不是 E02 断点或原训练代码损坏。现已在 `next_stage_queue.py` 中复用旧 `stage1_queue.py` 的缓存装配，显式传递 `HF_HOME`、`HF_HUB_CACHE`、`HF_HUB_OFFLINE`，并在预检中跟随快照符号链接。缺少权重时会在 CPU 预检阶段记录 `blocked_preflight`，不会初始化 NCCL 或占用 GPU。修复后的队列使用新的运行目录 `next_stage_20261226_r02`，旧的失败回执保留不覆盖。另一个容易忽略的问题是当前队列分支包含 E02 之后的开发修改，登记提交号本身不能锁住实际代码。现在队列会先从 `84390cb6ac9500e3cc4e03c7f56032135e3152bf` 生成独立代码归档，再运行 E02 训练和精简终评，避免误用新分支文件。

**第一轮新网络暂定三个模型。** N1 只替换 LitePT-S 点云骨干，作为强纯点与原 DITR 融合的桥接基线。N2 在 N1 上加入多候选点对区域对应、深度遮挡软判断、相机级和局部级选择、null 拒绝、四层门控残差和边界辅助监督。N3 使用 LitePT-S 主干，训练期借助 DINOv2 与 SAM2 的区域关系，推理期完全删除图像分支。三者都按完整周期训练，N2 和 N3 的组件收益只有在整套模型有效后才做消融。

**为什么优先查交界位置？** 用 E01 第 32 轮最佳权重看正常六路，1 米格内有多个真实类别的点只占 17.00%，却占全部错点的 43.51%。先查车身和路面、车道和人行道在哪一步混在了一起。还要单看远处行人与自行车，避免被大量近处点掩盖。[补算依据](../records/experiments/v3_stage1_20261221_r02/README.md#priority-1226)

| 什么时候 | 建议先做什么 | 要拿到什么答案 |
|---|---|---|
| 等 E02 回传时 | 核对 E01、PTv3 和 LitePT-S 的现有权重，缺统一成绩的先补评。固定原始点编号，准备训练图像里的车辆轮廓 | 老模型在相同条件下谁更好？点云一开始就认错了，还是照片把它带错了？后一个问题等 E02 回传后逐点查 |
| 首批新训练 | 缺少同条件完整训练时，优先补纯点 LitePT-S。同时准备 [VINO 和 Utonia 的配对实验](EXPERIMENTS.md#papers-next) | 点云自己能认准哪些物体，还缺哪些信息？ |
| 第一套 | [LitePT-S 替换 DITR 的 PTv3](EXPERIMENTS.md#lite-in-ditr)，保留四层融合。训练时用轮廓教它选位置，使用时在附近找车身，找不到允许不用图 | 错投能找回多少？原本正确的点又被改错了多少？ |
| 第二套 | [只在训练时看照片](EXPERIMENTS.md#mask-training)，学同一物体的轮廓和外观，实际使用只给点云 | 与同条件纯点 LitePT-S 比，拿掉照片还能保留多少收益？ |

若 E02 显示点云初判偏弱，第二套可以提前。若问题集中在遮挡或重叠视角，优先第一套。两套都允许多个改进一起跑完整周期。根据[剩余错误](EXPERIMENTS.md#extensions)再拓展，不限实验数量，有收益后才拆开验证、换种子复核。

**新实验怎么评。** 长期保留按验证 mIoU 选出的最佳权重。主评测用正常完整输入、单次无增强、固定 5 厘米代表点、全部有效原始点计分。论文原评测另列。H800 整帧能否放下仍待实测。[计分方法](EXPERIMENTS.md#new-eval) · [具体训练设计](EXPERIMENT_PROPOSALS.md#experiments-1225)

原 V3 余下名额、FSC 八项、GSRC 十次训练和 124 项评测，以及 Gemini 旧排程都不再是下一批任务。可借用的思路已写入手册。[原接续程序](../full_training/experiments/v3/continuation_queue.py)仍按旧规则保留，但不再作为新队列入口。新队列只登记可复用的 E02 和经预检后才可执行的论文复现与新模型方案。

**Utonia 选模更正（12 月 26 日）。** [分割程序](../full_training/reproduction/R07_utonia/README.md)按验证 mIoU 保留最佳权重。旧说明误用了分类的总体准确率。用作者格式构造的日志测试发现，现有解析器会漏掉每类成绩。首批数据回传时要用原日志核对。

## 2026-12-23 服务器资源清单

[数据集、权重和源码路径](../records/server_uploads/resources/20261223/README.md) · [JSON 清单](../records/server_uploads/resources/20261223/inventory.json) · [统一存放规范](DATASET_STORAGE.md)

- **已登记的文件。** LitePT-S 有两处同大小文件，VINO 有第一、二阶段室外权重，Utonia 有 Stage V2 和 Tiny。尚需核对版本与实际加载情况。Tiny 不能直接替代大模型，两份 VINO 也要查清阶段。VINO 还要核对数据索引和全景标注，Utonia 要核对六路图像读取和颜色处理。
- **其他资源。** 旧配置中的 SemanticSTF、SemanticKITTI 及其彩色图像路径缺失。SemanticSTF 另有 250 对验证点云与标签，ZIP 含三套划分。S3DIS、ScanNet 已核对分区和首样本。WHU 未见实际点云，Volt 主权重和 VaViT 压缩包下载不全。

## 资产与缺口

- [论文复现](REPRODUCTION.md) · [历史实验复盘](RESEARCH_PLAN.md#review-1225) · [缺证清单](audits/cleanup_20261216/EVIDENCE_GAPS.md)。作者报告、权重复评、项目自训和新提案分开记录。
- [12 月 24 日台账原文](https://github.com/66322/pointcloud/blob/677a410e8a0c41fb92a19e52de28b8b126e8317f/docs/STATUS.md)保留了 12 月 20–21 日实现、首次启动失败与接续经过。[V3 运行说明](../full_training/docs/V3_RUNBOOK.md)只用于查旧任务。更早记录见[历史快照](archive/STATUS_before_integration_20261216.md)。
- [审计入口](audits/cleanup_20261216/README.md) · [远端归档](audits/cleanup_20261216/REMOTE_ARCHIVE_MANIFEST.tsv) · [本机资产](audits/cleanup_20261216/LOCAL_ONLY_ASSETS.md)。正式入口为 `main`。用户日志与回传只说明当时的状态，本次未连接服务器。
