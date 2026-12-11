# 纯点局部结构残差（local structure residual, lidar-only）

## 历史编号

原 12 月 `REDESIGN-P1-LOCAL-STRUCTURE`（历史 P1 / B9 纯点线）。原目录
`experiments/training/lidar_only_deployment/` 保留 mock 测试工具，真实代码在本目录。

## 研究问题

论文主线是"图像辅助点云"，但真实部署里图像可能完全没有（隧道、雨雾、相机故障）。
**没有图像时，点云侧的局部几何编码能不能补回一部分精度？** 本实验把 DITR 的图像分支整个移除，
只在点骨干上做文章，因此结论不依赖任何视觉输入。

## 实验组与对照方法

12 月 `REDESIGN-P1-LOCAL-STRUCTURE` 的三组（全部纯点）：

| 组别 | 点骨干初始化 | 局部结构残差 | 角色 |
|---|---|---|---|
| `b9_fresh_lidar` | **随机初始化**（seed 20261101，PTv3 结构，不加载任何预训练权重） | 无 | 对照方法（纯 PTv3 基线） |
| `ptv3_redesign_pointwise` | **随机初始化**（同上） | pointwise 几何编码（体素内分数坐标 + 平方和 + 常数） | 实验组 1 |
| `ptv3_redesign_lss` | **随机初始化**（同上） | **帧内体素中心化**的局部结构编码（位移 + log 点数 + 半径） | 实验组 2 |

**初始化（已按原始执行版本 `9c08646` 纠正）**：`PURE_DETAIL_METHODS`（含 `LSS_METHODS`）属于
`FRESH_POINT_METHODS`，`train.py` 对 FRESH 组不加载 DITR 权重 —— 因此**三组都是随机初始化从头训练**。
组间差异只剩"是否加局部结构残差"与"pointwise / lss 几何口径"，是干净对照。

服务器证据：`b9_fresh_lidar` 的 provenance 记录 `point_initialization={"kind":"random","family":"ptv3",
"seed":20261101}`；`pointwise` / `lss` 回执在 2026-12-11 快照时尚未上传（训练运行中/待执行），
按同版本代码应同为随机初始化，待其回执上传后确认。

**已取得的服务器结果（`b9_fresh_lidar`，10 ep，6019 帧）**：mIoU **73.91** / mAcc **86.54** / OA **94.11**。
来源：`records/server_uploads/redesign_simple_20261210_024032/20261211_070203_087007_UTC/jobs/REDESIGN-P1-LOCAL-STRUCTURE__b9_fresh_lidar_point_only.json`
（status=completed、exit_code=0、6019 帧；该回执的 `summary.json` 因超过 2,000,000 字节被收集脚本省略，
指标由用户从服务器原始 summary 提供）。

## 状态（四种状态分开记）

| 状态 | 结论 |
|---|---|
| ① 机制代码已迁移 | ✅ `real_model.py`：`LocalStructureResidual` / `frame_index` / `point_only_unpool` / `lidar_only` 前向 / `model_result`，逐字来自分支 `redesign.py` 与 `phase4_multimodal.py` |
| ② mock 链路已验证 | ✅ `smoke_train.py` / `smoke_evaluate.py`（合成批 + 模拟骨干，经 `experiments/_runtime`；只证明接线） |
| ③ 真实训练/评测代码已实现 | ✅ `train.py` / `evaluate.py` / `pipeline.py` / `setup.py` / `checkpoint.py` |
| ④ 服务器实际运行已验证 | ❌ **未验证**（本机无 nuScenes、H800、DITR 源码与权重） |

## 真实协议（逐项核对）

| 项 | 值 | 来源 |
|---|---|---|
| epochs | 10 | stage 覆盖基础配置的 2 |
| batch_size / seed | 6 / 20261101 | `phase5_autonomous_training.json` + suite |
| max_lr | **0.002** | 该基础配置（与 F0 用的 `phase5_view_training.json` 不同，注意别混） |
| block_lr_ratio | 0.1 | 同上，`img_enc\|block` 参数组 lr×0.1（纯点下只有 block 组有参数） |
| workers / prefetch | 16 / 2 | 同上 |
| 图像输入 | **关闭** | `pipeline.configure_point_only`：剔除 Image* 变换与 `image*` 键 |
| 评测条件 | `clean` | 纯点模型对相机条件不敏感，其余条件不适用 |
| 验证集 | **6019 帧** | suite `validation_frames` |

**非生效字段**：`camera_dropout=0.2`、`gate_hidden=32` 属基础协议但与纯点路径无关，
在 `configs/local_structure_10ep.json` 的 `non_effective_fields` 注明。

## 代码分工

| 文件 | 职责 |
|---|---|
| `real_model.py` | 三个组别的真实实现：移除图像分支、4 级纯点反池化、局部结构残差、loss/logits 返回 |
| `pipeline.py` | 纯点数据集配置（`configure_point_only`）、按 epoch 确定性增强、批处理、DataLoader |
| `setup.py` | 上游配置覆盖、优化器（含 block 参数组）、OneCycleLR、AMP、DINO 结构初始化 |
| `checkpoint.py` | 训练检查点（模型+优化器+调度器+AMP+进度+RNG） |
| `train.py` / `evaluate.py` | 真实训练 / 评测入口 |
| `smoke_train.py` / `smoke_evaluate.py` + `install.py` / `unimodal.py` / `primitives.py` | mock 链路检查工具（B32–B36 机械实现仅作测试工具，不产科研结论） |

## 如何运行

```bash
# 训练（三组各一次，GPU 0/1）
./experiments/point/local_structure_residual/run.sh train runs/p1_fresh  b9_fresh_lidar            0
./experiments/point/local_structure_residual/run.sh train runs/p1_pw     ptv3_redesign_pointwise   1
./experiments/point/local_structure_residual/run.sh train runs/p1_lss    ptv3_redesign_lss         0

# 续训（复用原目录）
./experiments/point/local_structure_residual/run.sh resume runs/p1_lss ptv3_redesign_lss 0

# 评测（读 <训练目录>/model/model_best.pth；clean，6019 帧，含距离/密度/边界分层）
./experiments/point/local_structure_residual/run.sh eval runs/p1_lss 0

# 本机链路检查
./experiments/point/local_structure_residual/run.sh smoke
```

`paths.local.json` 需要：`ditr_root`、`data_root`、`config`（用 `phase5_autonomous_training.json`
对应的 DITR 配置）、`weight`（DITR 完整权重；`b9_fresh_lidar` 不加载它）。

产物：`model/model_best.pth`（验证最佳权重，评测读取）、`model/model_resume.pth`（训练期覆盖式断点，
**正常完成后自动删除**）、`metrics.jsonl`（逐轮 loss/LR/耗时/验证指标）、`trajectory.jsonl`、`train.log`、
`config.py`、`first_step.json`、`summary.json`（含 best_epoch / best_validation / initialization）、
`status.json`；评测输出 `eval/summary.json` + `eval/eval_config.py`。

## 本机已验证

- 机制：`LocalStructureResidual` 零初始化（残差恰为 0）、pointwise 与 centered 参数量相同
- 安装：三组都移除 `img_enc` 图像分支、4 级注入换 `point_only_unpool`、只有 redesign 组带残差模块
- 真实协议常量（epochs 10 / batch 6 / max_lr 0.002 / block_lr_ratio 0.1 / seed 20261101 /
  clean / 6019 帧 / 各组初始化说明）
- 真实入口契约（构造真实数据集与模型、无 `DataLoader=None`、无主动退出、评测不回落到合成批）
- mock 链路（合成批跑通，各组回执正确）
- 注意：局部结构残差的真实效果、三组指标差异、6019 帧评测均**未验证**

## 未验证（需服务器）

真实 nuScenes 纯点读取、DITR 权重严格加载（含图像分支丢弃）、PTv3 真实前向、AMP 数值行为、
10 epoch 训练、6019 帧评测、三组 mIoU 差异、分层指标数值。

## 限制

- `b9_fresh_lidar` 的随机初始化依赖 `set_seed(20261101)` 后的构造顺序，服务器上需与历史实现
  比较首步 loss 才能确认完全一致（本机无权重无法核对）。
- 评测只做 `clean`；如果将来要报告"相机退化条件下纯点模型不变"这一事实，可直接用同一 checkpoint
  在任意条件重跑——但纯点模型不读图像，结果必然完全相同，因此不设条件维度。
- 历史 mock 时期的 B32/B33/B36 机械实现保留为测试工具，未迁入真实训练路径。
