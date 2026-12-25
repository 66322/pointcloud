# STATUS — 当前状态（2026-12-26）

[实验手册](EXPERIMENTS.md) · [已完成的七次完整训练](EXPERIMENTS.md#long) · [正在跑的 E02](EXPERIMENTS.md#running) · [下一阶段做什么](EXPERIMENTS.md#next)

## 2026-12-25 更新　实验综合台账

**E01 已完成，E02 仍在运行。** 两项属于 `v3_stage1_20261221_r02`，按[首阶段代码](https://github.com/66322/pointcloud/tree/84390cb6ac9500e3cc4e03c7f56032135e3152bf/full_training/experiments)在 GPU 0 串行执行。新规划不改变这两项的训练和评测。

| 任务 | 目前能确认的进度 | 接下来需要什么 |
|---|---|---|
| E01 · 原版 DITR | 50 轮训练、9 次终评全部完成。[12 月 25 日上传的原件](https://github.com/66322/pointcloud/tree/7984faa594197ed561c08f698fc4dcf58bb96def/v3_stage1_20261221_r02/E01_s1_d0_v3_r01)已补齐 12 月 24 日尚缺的成绩 | 九份评测状态和摘要齐全。训练目录里的 `eval_status=pending` 已滞后。本批无需补跑 |
| E02 · 点云先判断，再用图像修正 | 12 月 25 日用户确认仍在跑。最近有步数的日志来自北京时间 18:07 的记录，当时第 1 轮尝试 2,300 步、更新 2,298 步 | 最新轮数和成绩待回传。上面的数据提交只含 E01。待收训练汇总、逐轮记录和 6 次终评的各路输出，不重复启动 |

**E01 最值得记住的结果。** 原定第 50 轮单次评测，六路正常时 mIoU 为 **81.26**，仅保留前视对应时为 **52.37**，屏蔽全部图像对应时为 **42.28**。只保留前视后，原本六台相机都投不到的点也下降了 **21.76 个百分点**。这提示要追踪图像信息在点之间如何传递。屏蔽对应时图像编码器仍在运行，42.28 不能当作纯点模型成绩。

[手册中的主要结果与分区对比](EXPERIMENTS.md#fusion50) · [E01 详细记录、训练曲线、误判类别与复算方法](../records/experiments/v3_stage1_20261221_r02/README.md)

**收到 E02 后先看两件事。** 第一，在相同权重角色和相机条件下，按场景比较 E02 和 E01，看看正常输入有没有损失。第二，在 E02 同一次推理中数点云原先认错而图像改对的点，也数原先认对却被改错的点。优先看车身边缘、卡车和小汽车、路面和人行道。关闭视觉的输出复用了点云预测，不能额外算一份独立纯点实验。详见[第二章](EXPERIMENTS.md#running)。

## 下一项科研任务

**E02 运行期间即可准备下面三组工作。** 它们回答不同问题，可以并行准备。具体训练、配置和用卡仍待确定。

1. **点云网络能不能做得更好？** 核对旧的 LitePT 运行、作者权重和 PTv3 原权重，先用同一规则评估。再做 LitePT-S 完整训练、VINO 两阶段下游比较、Utonia 无颜色与带颜色的下游比较。每组都交代它解决了哪些旧错误，还漏掉了哪些点。[怎样比较三种新模型](EXPERIMENTS.md#papers-next)
2. **把 PTv3 换成 LitePT 后，图像怎样帮得更准？** 参考 PatchFusion，第一套建议同时换点云骨干、保留 DITR 四层融合、让点在图像邻域内选择可信位置。对投在路面上的车身边缘点，检查能否找回车身，找不到时能否放弃这张图。[怎么找区域](EXPERIMENTS.md#point-region)
3. **能否只在训练时借助图像？** 参考 SAM2-AMML，用可信物体轮廓约束车身内部预测，防止把车和地面抹成同一类。再根据错误分布决定是否与在线区域选择结合。[怎么用轮廓](EXPERIMENTS.md#mask-training)

**已经改掉的安排。** 不限实验数量。探索时允许多项改进共同训练，先跑完整周期，有收益再拆模块、换种子。后续项目长期留最佳权重，主评测只做正常输入、单次无增强，按原始点计分。原论文评测另列。H800 整帧能否放下仍需实测。[新评测办法](EXPERIMENTS.md#new-eval) · [技术方案](EXPERIMENT_PROPOSALS.md#experiments-1225)

原 V3 余下名额、FSC 八项、GSRC 十次训练和 124 项评测，以及 Gemini 旧排程都不再是下一批任务。可借用的思路已写入手册。[原接续程序](../full_training/experiments/v3/continuation_queue.py)仍按旧规则工作。本次只更新规划，没有修改服务器队列或启动新实验。

**Utonia 选模更正（12 月 26 日）。** [分割程序](../full_training/reproduction/R07_utonia/README.md)按验证 mIoU 保留最佳权重。旧说明误用了分类的总体准确率。用作者格式构造的日志测试发现，现有解析器会漏掉每类成绩。首批数据回传时要用原日志核对。

## 2026-12-23 服务器资源清单

[数据集、权重和源码路径](../records/server_uploads/resources/20261223/README.md) · [JSON 清单](../records/server_uploads/resources/20261223/inventory.json) · [统一存放规范](DATASET_STORAGE.md)

- **已登记的文件。** LitePT-S 有两处同大小文件，VINO 有第一、二阶段室外权重，Utonia 有 Stage V2 和 Tiny。尚需核对版本与实际加载情况。Tiny 不能直接替代大模型，两份 VINO 也要查清阶段。VINO 还要核对数据索引和全景标注，Utonia 要核对六路图像读取和颜色处理。
- **其他资源。** 旧配置中的 SemanticSTF、SemanticKITTI 及其彩色图像路径缺失。SemanticSTF 另有 250 对验证点云与标签，ZIP 含三套划分。S3DIS、ScanNet 已核对分区和首样本。WHU 未见实际点云，Volt 主权重和 VaViT 压缩包下载不全。

## 资产与缺口

- [论文复现](REPRODUCTION.md) · [历史实验复盘](RESEARCH_PLAN.md#review-1225) · [缺证清单](audits/cleanup_20261216/EVIDENCE_GAPS.md)。作者报告、权重复评、项目自训和新提案分开记录。
- [12 月 24 日台账原文](https://github.com/66322/pointcloud/blob/677a410e8a0c41fb92a19e52de28b8b126e8317f/docs/STATUS.md)保留了 12 月 20–21 日实现、首次启动失败与接续经过。[V3 运行说明](../full_training/docs/V3_RUNBOOK.md)只用于查旧任务。更早记录见[历史快照](archive/STATUS_before_integration_20261216.md)。
- [审计入口](audits/cleanup_20261216/README.md) · [远端归档](audits/cleanup_20261216/REMOTE_ARCHIVE_MANIFEST.tsv) · [本机资产](audits/cleanup_20261216/LOCAL_ONLY_ASSETS.md)。正式入口为 `main`。用户日志与回传只说明当时的状态，本次未连接服务器。
