# R06 GeoID（CVPR 2026）— LiDAR 退化下的测试时训练

**性质**：论文复现（源域 clean 训练）+ 条件适配（nuScenes-C 测试时适应）。
**不是**本项目的融合主线；它的用途是给「跨模态可靠性/退化判断」提供外部参照。

## 1 来源与固定版本

| 项 | 值 |
|---|---|
| 仓库 | <https://github.com/hskim617/GeoID> |
| 固定 commit | `55b117f8788efe435d1236b9684d1bec9317b05d`（`git ls-remote … HEAD` @ 2026-12-15） |
| 论文 | CVPR 2026，*Test-Time Training for LiDAR Semantic Segmentation under Corruption via Geometric Inlier Discrimination* |
| 入口 | `run_train_nusc.sh` → `main_geoid.py`；适应 `run_adapt_nusc.sh` |
| 源训练配置 | `configs/geoid/config_train_nusc_source.yaml` |
| 许可 | 见仓库 LICENSE（未在本轮核对条款细节，登记待核） |

## 2 协议（照计划 §2 R06；作者值，不做适配）

| 项 | 值 |
|---|---|
| 模型 | MinkUNet34_geoid，1 维输入，16 类 |
| 体素 | 0.2 m |
| batch | 4 |
| 训练步数 | **400,000**（不得改写成 50 轮） |
| 优化器 / LR | SGD 或作者配置为准，LR .01，CE（见配置；以官方文件为准） |
| 初始化 | 从零训练 |
| 环境 | MinkowskiEngine 0.5.4 / Python 3.8 / CUDA 11.1（作者环境，H800 兼容性未验证） |
| 评测 | 源域 clean val；nuScenes-C 8 类退化 × 3 强度（有数据时） |

## 3 阶段与产物

1. **source**：clean 源训练 400k 步 → 最佳权重（作者协议保存策略）。
2. **adapt（条件）**：nuScenes-C 测试时适应。必须有官方 nuScenes-C；**没有就只跑 source，不把自制退化等同官方 benchmark**。
3. 评测与诊断：`collect.py` 把官方 `metric.txt` 解析成 `metrics.csv`（逐块验证记录、逐类 IoU）；适应前后差用 `collect.py --compare`。

## 4 命令（服务器，工作目录 `full_training`）

```bash
export GEOID_REPO=/home/jovyan/zzx/geoID          # 官方检出，已 checkout 到固定 commit
export NUSCENES_DATA=/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR
export WORK=runs/R06_geoid

bash reproduction/R06_geoid/run.sh prepare          # 核对 commit/配置/数据/环境，写 provenance.json
bash reproduction/R06_geoid/run.sh train-source     # 官方 run_train_nusc.sh（400k 步）
bash reproduction/R06_geoid/run.sh collect source_train
# 有 nuScenes-C 时：
export NUSCENES_C=/path/to/nuScenes-C
bash reproduction/R06_geoid/run.sh prepare-adapt
bash reproduction/R06_geoid/run.sh train-adapt
bash reproduction/R06_geoid/run.sh collect adapt
bash reproduction/R06_geoid/run.sh compare
```

`prepare.py` 的 `--stage source|adapt|all`、`--emit-config eval|adapt --ckpt <pl ckpt>`、`--strict` 见 `python prepare.py --help`。

## 5 前置依赖与风险

- **MinkowskiEngine 0.5.4 + cu111 在 H800（sm_90）上大概率不可用**：不与现有 DITR 环境混装，必须独立环境；先跑一次小样本前向再入队。
- nuScenes-C 是否已有：无则 adapt 阶段阻塞（README 与 `protocol.json.blockers` 已登记）。
- 400k 步的资源开销需按实际 step 时间实测后更新（`protocol.json` 里为估算）。
- 适应协议必须满足：不读验证真值、写明是否跨帧积累与重置（`collect.py` 的适应行只做诊断，不作训练信号）。

## 6 专项诊断（计划 §2 R06）

clean mIoU、每类退化/强度 mIoU（有 nuScenes-C 时）、适应前后差、适应时间与更新次数、GeoID 分数与实际退化/预测错误的关联（若官方代码可读）。

## 7 本机已验证 / 未验证

- 已验证：`prepare.py --dry-run`（协议摘要与阻塞清单）、`collect.py --self-check`（源训练块、噪声块、适应单文件、聚合表、前后差、异常输入的解析与失败路径）、`py_compile`、`bash -n run.sh`。
- 未验证：H800 上 MinkowskiEngine 编译与数值、官方脚本真实参数（`prepare.py` 会按配置逐项比对并写 `mismatch`）、真实数据读取、400k 步耗时与显存、nuScenes-C 可用性。
