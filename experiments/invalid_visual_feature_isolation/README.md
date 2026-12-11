# F0 无效视觉特征隔离（invalid visual feature isolation）

## 研究问题

DITR 把六路相机的 DINOv2 特征按投影赋到点上，再在解码器跳连处注入。但一个点在某相机里
**不可见**（落在图像外、被遮挡、`image_mask` 为假）时，图像特征位是占位值。直接注入等于把
噪声灌进点特征，而城市街景里这种点占比很高。

配对比较（12 月 `REDESIGN-F0-ISOLATED` 的 `pairs`）：

| 治疗 | 池化侧 | 解码侧注入 | 角色 |
|---|---|---|---|
| `valid_both` | 有效性掩码池化 | 正常注入，**投影之后**再按有效性掩掉（无效点仍过投影层） | **直接对照** |
| `valid_isolated` | 同样的掩码池化 | **无效点完全不进投影层**，残差恒为 0 | 候选 |

两臂共享池化侧改动，唯一差别是解码侧注入方式。差别体现在**无效点是否参与投影层
BatchNorm 统计与梯度**，所以必须真实训练才能回答（推理模式下二者数学等价）。

## 状态（四种状态分开记，不要混谈）

| 状态 | 结论 | 证据 |
|---|---|---|
| 1 机制代码已迁移 | ✅ | `real_model.py`：`visual_mean` / `masked_visual_max` / `validity_pool_forward` / `validity_unpool_forward` / `isolated_unpool_forward` / `install`，逐字来自 `origin/codex/redesign-202612-implementation:pointcloud_lab/validity.py` |
| 2 mock 链路已验证 | ✅ | `smoke_train.py` / `smoke_evaluate.py`（合成批 + 模拟骨干）：两种治疗装的是不同注入函数、4+4 级覆盖。**mock 上两臂 loss 相同是数学等价，不是缺陷**（mock 的投影层是 Linear，无 BatchNorm） |
| 3 真实训练/评测代码已实现 | ✅ | `train.py` / `evaluate.py` + `pipeline.py`（真实数据/批处理/相机条件）、`setup.py`（优化器/OneCycleLR/AMP/严格载权）、`checkpoint.py`（模型+优化器+调度器+AMP+进度+RNG） |
| 4 服务器实际运行已验证 | ❌ **未验证** | 本机无 nuScenes 数据、无 H800、无 DITR 源码与权重 |

## 真实协议（逐项核对，不凭默认值猜）

来源：`configs/training/research_redesign_202612.json` 的 `REDESIGN-F0-ISOLATED`
+ 基础协议 `configs/training/phase5_view_training.json`。

| 项 | 值 | 来源 |
|---|---|---|
| epochs | 6 | stage `epochs` |
| batch_size | 6 | 基础协议 |
| seed | 20261101 | suite 级 seed |
| max_lr | **0.0002** | 基础协议（历史服务器日志一致） |
| block_lr_ratio | 0.1 | 基础协议；**实际用于优化器**：`img_enc\|block` 参数组 lr×0.1 |
| workers / prefetch | 16 / 2 | 基础协议 |
| camera_dropout | 0.2 | 基础协议（本治疗在有效性分支提前返回，实际不触发相机丢弃） |
| training_condition | `random_one` | stage `training_condition` |
| single_augmentation | true | stage |
| 评测条件 | `clean` / `only_front` / `none` | stage `tests` |
| 验证集 | **6019 帧** | suite `validation_frames` |

配置见 `configs/f0_6ep.json`；测试 `tests/test_f0_real_experiment.py::test_real_protocol_matches_the_original_experiment`
把这些值固定住，防止再次被"默认值"悄悄改掉。

## 代码分工

| 文件 | 职责 |
|---|---|
| `real_model.py` | F0 两种治疗的真实 DITR 实现（池化掩码 + 解码注入） |
| `pipeline.py` | 数据/批处理（`PairedDataset`/`EpochSampler`/`PairedCollator`）、相机条件（`NamedCameraReader`）、骨干前向、DINO 冻结、严格载权、有效性赋值 |
| `setup.py` | 上游配置覆盖、优化器（含 block 参数组）、OneCycleLR、AMP、DINO 结构初始化 |
| `checkpoint.py` | 训练检查点保存/恢复（模型+优化器+调度器+AMP+epoch/batch/attempts/updates+RNG） |
| `train.py` | **真实训练入口** |
| `evaluate.py` | **真实评测入口**（三种相机条件，16 类混淆矩阵） |
| `smoke_train.py` / `smoke_evaluate.py` | 本机链路检查工具（合成批，不产科研结论） |
| `backends.py` | 模拟骨干（供 `smoke_*` 使用） |

## 如何运行（服务器）

```bash
# 训练（两个治疗各跑一次；--out 不同目录）
python experiments/invalid_visual_feature_isolation/train.py \
  --paths configs/paths.local.json \
  --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \
  --treatment valid_isolated --gpu 0 --out runs/f0_valid_isolated

python experiments/invalid_visual_feature_isolation/train.py \
  --paths configs/paths.local.json \
  --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \
  --treatment valid_both --gpu 1 --out runs/f0_valid_both

# 断点续训（同一条命令加 --resume，读 <out>/model/model_resume.pth）
python experiments/invalid_visual_feature_isolation/train.py ... --resume

# 评测（三种相机条件，完整 6019 帧）
python experiments/invalid_visual_feature_isolation/evaluate.py \
  --paths configs/paths.local.json \
  --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \
  --checkpoint runs/f0_valid_isolated/model/model_resume.pth \
  --treatment valid_isolated --gpu 0 --out runs/f0_valid_isolated/eval
```

产物：`model/model_resume.pth`、`trajectory.jsonl`、`train.log`、`config.py`、
`first_step.json`（首步数值检查）、`summary.json`、`status.json`；评测 `eval/summary.json`
（三种条件的 mIoU/mAcc/OA/逐类 IoU 与帧数）。

## 本机可验证 / 不可验证

**可验证（已做）**：模块导入、治疗安装覆盖 4+4 级、真实协议常量、真实入口代码契约
（构造真实数据集/模型、无 `DataLoader=None`、无主动退出、评测不回落合成数据）、
检查点往返（含优化器/调度器/进度/RNG 与协议不一致时报错）、mock 链路。

**不可验证（需服务器）**：真实 nuScenes 读取与 16 类标签映射、DITR/PTv3 真实前向、
严格权重加载、AMP 数值行为、6019 帧评测、三种相机条件下两治疗的指标差异。

## 限制

- 单行 BatchNorm 的训练态无法估方差：`isolated_unpool_forward` 用 running stats 前向且不更新，
  该分支只在极稀疏帧触发。
- 训练日志与轨迹字段沿用原实现的必要项（loss/points/attempts/updates/wall/peak GPU），
  未迁原实现里的性能剖析与审计工具（与科研结论无关）。
- `evaluate.py` 默认要求验证帧数为 6019；子集调试需显式 `--allow-subset`。
