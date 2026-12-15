# 四个分支的完整训练实验

本目录位于 `codex20261213` 分支，基于本机 DeepSeek 提交 `38df2f5` 的新实验，包含 12 月 15 日的代码修订。原有实验和历史记录仍在外层。新增或修改本批代码时只在本目录工作，保留仓库根目录的 `pointcloud_lab`、`configs` 和记录供读取。保留整个仓库，用本目录作为下面命令的工作目录。

[实验方案与判断依据](docs/EXPERIMENT_PROPOSALS.md) · [实现范围与待开发项](docs/STATUS.md) · [DITR 入口说明](experiments/fusion/_ditr_base/README.md)

## 服务器实测

两张卡空闲时，在 `full_training/` 执行 `bash scripts/run_ditr_d0.sh probe-pair 12`。GPU 0 运行 D0，GPU 1 运行 F0 的 `masked_max_valid_rows`。各自独立启动，结果写到新建的 `runs/ditr_pair.*/` 目录。两项结束后自动打印各自的 `probe.json` 或错误日志。只想运行 D0 时用下方单卡命令。

实测优先从 `paths.weight` 指定的本地可信兼容权重中仅提取 DINOv2 ViT，并冻结它。没有配置 `weight` 时使用本地 HF 缓存。正式训练继续要求作者预训练来源，不能用本次实测代替其核对。

### 单卡 D0

先确认哪张卡空闲。在仓库根目录执行 `cd full_training`，下例选择物理卡 0。若 1 空闲就把 0 换成 1。脚本只使用指定卡，不停止已有进程。

```bash
bash scripts/run_ditr_d0.sh probe 0 12
```

若有配置文件，可在命令前指定 `PATHS=/绝对路径/paths.json`。未指定时依次查找本目录和仓库根目录的 `configs/paths.local.json`，最后读取仓库内的[服务器路径示例](../configs/paths.server.example.json)。配置需指向真实 DITR 源码、作者配置、nuScenes 数据和 DINOv2 缓存。全程不下载权重。

- 本次只验证 D0 的真实六路数据、反向更新、普通验证和显存。3 次成功更新后停止取训练批，最多尝试 5 批，随后验证 2 帧。若未完成 3 次更新则退出并保留错误。不会进入正式 50 轮训练或生成模型权重。
- 结果在 `runs/ditr_probe.*/result/probe.json`，逐批损失与峰值在同目录的 `trajectory.jsonl`。失败时查看上一级的 `console.log`。实测数据不报作分割成绩。显存容纳少量批次不能保证整轮都能容纳。
- 正式 nuScenes DITR、F0 与独立点头直接对照优先单卡 12，显式指定 `NPROC=2` 才会双卡各 6。单卡与双卡的局部归一化和混帧配对有差异。正式训练前先确认同组布局，保持各自原协议的种子和周期。

## 交给 DeepSeek

先读仓库根目录的 [AGENTS.md](../AGENTS.md) 和本目录的[进度](docs/STATUS.md)。只续写已明确的 §4.1 RGB 多层、语义与细节对照及 §5.2 学习式对应。沿用同组已修订的入口。没有明确数据、网络或对照的项目先补方案。不要自行改变种子、缩短训练、添加重复测试、启动服务器任务或推送。对照组缺项、实际改动和待实测内容写回同一份进度表。
