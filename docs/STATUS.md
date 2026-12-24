# STATUS — 当前状态（2026-12-21）

`main` 是正式科研资产入口；两轮审查、修复和历史恢复记录见 [审计入口](audits/cleanup_20261216/README.md)。实时分支、保护和 PR 状态以 GitHub 实况为准。历史服务器数字不是实时状态；清理工作未访问服务器，也未训练。

## 2026-12-24 更新：FSC 六路包链实现（本地，待独立复检）

- 在 DeepSeek 工作分支 `deepseek/gsrc-v3` 的 `full_training/experiments/fusion/frozen_student_correction/` 完成六路 FSC 包链源码候选：六路相机与 keep_names、raw6_uv/raw6_depth/raw6_mask、逐视角深度一致掩码、0-Cam 物理跳过（不读图/不调图像编码器/不依赖 PCA 与 DINO cache）、DINO 第 12/18/24 层与 floor/bilinear 采样、多视角合法均值（无 valid_count）、原始点自身 mask/uv/depth/coord 单独保留（merge_origin 只回填 probability/h）、O/O+P/O+V/O+P+V 四列、局部图像质量系数 g（训练集归一化、head 输出 delta 之后调制 V）与 g=1 消融配置、按 scene_token 的 16×16 混淆矩阵、图像读取/编码调用计数、C5 1–6 路相机子集配对抽样、标签 0..15 过滤、空批跳过 scheduler、best/last/resume 三份保留、PCA 绑定层数/分辨率/采样方式/代码 SHA、学生与 DINO 显式 fp32、AMP 只作用于修正头。
- 已做本地 CPU/合成验证：`python -m py_compile`、`smoke.py`、`full_training/tests/test_fsc_sixview.py`（21 项，含 T1–T16）、`git diff --check`。**未访问服务器、未训练、未排队、未下载权重/数据、未修改 main、未 push/merge**；真实 GPU/数据/权重、六路图像与 DINO hook、6019 帧评测均未验证，候选待独立 AI 复检。`none` 仍不等同物理 0-Cam；P/V 参数量 9296、损失、数据划分、T0 权重与选模规则未改。
- 入口与口径见 [六路 FSC README](../full_training/experiments/fusion/frozen_student_correction/README.md)。

## 2026-12-21 更新：GSRC 候选实现（本地，待独立复检）

- DeepSeek 在自有工作分支（基点 `origin/main@84390cb`）新增 GSRC 跨模态局部对应候选实现：B0/F9/F5/D5/D5-MidKey/D5-J 模型、10 run×seed 50 轮训练与 124 逻辑终评配置、验证/终评可选加速与精确保底、双 GPU 独立连续队列（暂停/恢复/重试/导出/报表）、GSRC-Probe 与统一分析报表、本地 CPU 合成测试与 dry-run。候选提交已按用户 2026-12-23 要求整理并上传至 GitHub `origin/deepseek`（fast-forward，未 force、未合并 `main`）；独立审查报告指出的 P0/P1/P2 问题已在本地修复并追加测试，修复提交继续推送至同一 `deepseek` 分支，仍待再次独立复检。
- 仅在本地 CPU/合成/假驱动环境验证；**未访问服务器、未启动或停止任何真实训练/队列、未删除历史权重/日志、未合并 main**。真实 GPU 前向、真实数据/权重、6019 帧终评、实际加速收益与服务器连续恢复均待验证；候选代码待独立 AI 复检，上传不等于验收，不构成训练完成或科研结论。
- 文档：[GSRC 实现报告](../full_training/docs/GSRC_IMPLEMENTATION_REPORT.md)、[GSRC 服务器运行说明](../full_training/docs/GSRC_RUNBOOK.md)、[GSRC 设计说明](../full_training/experiments/alignment/gsrc/README.md)。

## 2026-12-21 更新：V3 首阶段启动准备

- 用户在服务器启动 `main@8661b2a` 的首阶段队列。GPU 0 空闲，NCCL 单卡初始化成功，E01 在模型构建阶段因 DINOv2-L/14 Reg4 本地缓存缺失退出，尚未进入训练更新。用户随后以同一 timm 模型在 CPU 成功准备作者预训练缓存（`DINOv2 loaded: 1024`）。修复了后续会触发的 V3 布局哈希问题，队列增加缓存路径绑定及只读预检。重试使用新运行根目录，保留首次失败记录。
- 用户授权审查、修复并同步 V3 到 `main`，服务器由用户手动启动；当前 GPU 1 有其他任务，本次 E01/E02 使用 GPU 0 串行训练与评测（均单卡 batch 12，50 轮，s1）。
- 独立 AI 比对本地 DITR 测试采样源码，发现并复检通过 F05a 重叠分片回退修复。新增单卡执行队列，检查所选卡占用及训练/评测完成回执。见 [运行说明](../full_training/docs/V3_RUNBOOK.md) §5.1 和 [复检记录](../full_training/docs/V3_IMPLEMENTATION_REPORT.md) §7。
- 尚无真实 GPU 训练、正式评测或科研结论。首阶段结束后需采集真实机制证据，才能依照原协议确定 E03/E04 等后续名额；未接线模块及 V01/V02 仍待开发。

## 2026-12-20 历史更新：V3 实现候选

- DeepSeek 在独立工作区 `pointcloud_deepseek` 的 `deepseek` 分支实现第三版三分支分割实验代码（基点 `3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5`）：V3 有效配置/名额与静态端点 dry-run、五个训练入口的双权重 `best/last/resume` 与幂等收尾、显式角色/TTA 评测与隔离输出、掩码/深度与 F04b/F05a 修正、F05a 设备端遥测与首 5 梯度/双头深检、三张底表、同点配对/残余交叉/六报表/固定决策规则、条件模块与压力/TTA 工具。
- 已做本地 CPU 自检/合成与入口边界测试；**未连接服务器、未训练、未读写已有权重或数据、未开跑/排队、未 push、未合并 main**，没有新增实验成绩或科研结论。运行说明与逐项证据见 [V3 运行说明](../full_training/docs/V3_RUNBOOK.md) 与 [V3 实现报告](../full_training/docs/V3_IMPLEMENTATION_REPORT.md)。
- 主要待办：另一 AI 独立复检；授权后进行 E01/E02 的真实 GPU 短测与完整训练、E01/E02 三条件双权重评测、真实配对/残余/成本报表；除 F05a-G 外的条件模块尚未接入训练主循环，未接线前不得启动相应名额。

## 下一项科研任务

系统重读历史方案、实际执行源码、训练过程与评测结果、科研记录及文献，分析每个网络设计的问题、位置、算子、证据、竞争方案和可验证机制，再重写研究方案。四个方向可独立研究；不预锁 DITR。E/U/F、D0 及既有队列是历史或候选，不代表新训练授权。

## 资产与缺口

- [实验与 95 项训练追溯](EXPERIMENTS.md)；[论文复现](REPRODUCTION.md)；[方案唯一入口](EXPERIMENT_PROPOSALS.md)。
- `source_snapshot`、工作区 SHA/dirty、上游与当前迁移代码分别登记；缺失的工作区 diff、日志、数据与权重不能由整理恢复，见 [缺证清单](audits/cleanup_20261216/EVIDENCE_GAPS.md)。
- 历史 PR 与分支保全依据见 [远端归档清单](audits/cleanup_20261216/REMOTE_ARCHIVE_MANIFEST.tsv)；四个本机独有历史版本见 [本机资产](audits/cleanup_20261216/LOCAL_ONLY_ASSETS.md)。后续不得擅自删除历史标签和备份。
- 正常获取远端、在自身授权分支提交推送、创建 PR 和复检允许；服务器操作和训练仍须单独授权。

旧状态原文见 [历史快照](archive/STATUS_before_integration_20261216.md)。
