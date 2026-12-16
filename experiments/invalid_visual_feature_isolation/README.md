# F0 无效视觉特征隔离（invalid visual feature isolation）

## 研究问题

DITR 把六路相机的 DINOv2 特征按投影赋到点上，再在解码器跳连处注入。一个点在某相机里
**不可见**时，图像特征位是占位值，直接注入等于把噪声灌进点特征。

## 实验组与对照方法

12 月 `REDESIGN-F0-ISOLATED` 的配对：

| 组别 | 图像赋值 | 池化 | 解码侧注入 |
|---|---|---|---|
| `valid_both`（对照方法） | **保持原赋值**：完整 `image_mask` + 上游 missing 嵌入 | 有效性掩码池化 | 正常注入，**投影之后**按有效性掩掉（无效点仍过投影层） |
| `valid_isolated`（实验组） | **换成逐点有效掩码**，且 `missing=None` | 同样的掩码池化 | **无效点完全不进投影层**，残差恒为 0 |

**注意：这不是严格的单变量对照。** 两组除"解码注入方式"外，图像赋值方式也不同（对照组沿用
原版赋值含 missing 嵌入，实验组换成掩码赋值并把 missing 置空）。这是原版 `AssignmentPolicy`
对 `valid_*` 分支的真实行为，本轮按要求**如实保留、不静默改动**；因此解读指标差异时必须同时
考虑赋值差异，不能宣称"唯一变量是注入方式"。若将来需要严格单变量对照，应作为**新协议**另行
登记，不复用本协议的历史结果。

## 状态（四种状态分开记）

| 状态 | 结论 |
|---|---|
| ① 机制代码已迁移 | ✅ `real_model.py`（逐字来自分支 `validity.py`） |
| ② mock 链路已验证 | ✅ `smoke_train.py` / `smoke_evaluate.py`（合成批；**mock 上两臂 loss 相同是数学等价**：mock 投影层无 BN） |
| ③ 真实训练/评测代码已实现 | ✅ `train.py` / `evaluate.py` / `pipeline.py` / `setup.py` / `checkpoint.py` / `strata.py` |
| ④ 服务器实际运行已验证 | ❌ **未验证**（本机无 nuScenes、H800、DITR 源码与权重） |

## 真实协议（逐项核对）

| 项 | 值 | 来源 |
|---|---|---|
| epochs / batch / seed | 6 / 6 / 20261101 | stage + 基础协议 |
| max_lr | **0.0002** | `phase5_view_training.json`（与历史服务器日志一致） |
| block_lr_ratio | 0.1 | 基础协议，**真正用于优化器**：`img_enc\|block` 组 lr×0.1，OneCycleLR max_lr=[0.0002, 0.00002] |
| workers / prefetch | 16 / 2 | 基础协议 |
| training_condition | `random_one` | stage |
| single_augmentation | true | stage |
| tests | `clean` / `only_front` / `none` | stage |
| validation_frames | **6019** | suite |
| scene_confusions | true | stage（已实现：lidar_token→sample_token→scene_token） |

**非生效字段（如实保留）**：`camera_dropout=0.2` 属基础协议，但有效性赋值分支提前返回，不触发
相机丢弃；`gate_hidden=32` 只用于 gate 方法。二者在 `configs/f0_6ep.json` 的
`non_effective_fields` 注明。原配置里的 `profile_steps`（性能剖析）本实验未实现，已删除。

## 本轮修复的实现点

| 项 | 实现 |
|---|---|
| 路径解析顺序 | 所有外部输入（`paths.json` 内各项、`--checkpoint`）与 `--out` 都在 `os.chdir(ditr_root)` **之前**转成绝对路径；`status.json` 也写同一个已解析目录 |
| scene confusions | 帧名是 lidar_token：用 `paths["info"]` 建 lidar_token→sample_token，再由 `sample.json` 取 scene_token；**不直接用帧名查 sample.json**；缺映射直接报错 |
| 几何分层 | `strata.py`：可见/盲区、cam_0/1/multi、dist_0_15/15_35/35_plus、density_sparse/medium/dense、boundary/interior（定义对齐原版 `group_masks`/`compute_strata_masks`）；**不实现** depth_jump 与传播前后对照（输出注明） |
| AMP 与数值检查 | 保留正常跳步；每步检查 loss 有限（标量，代价可忽略）；全模型梯度扫描只在首步；**训练结束若有效更新为 0 则抛错**，不会标记 completed |
| 标签检查 | 只允许 0..15 与 -1/255，异常类别直接报错；`origin_segment`/`inverse` 长度与范围、原始点标签与概率数量一致性都校验 |
| 评测配置留档 | 评测同样 `default_setup` + `set_seed(protocol["seed"])`，并 `cfg.dump(eval_config.py)` 保存实际生效配置 |
| 首步快照 | `snapshot_parameters` 在 `optimizer.step`/`scaler.step` **之前**取，更新后比对 |
| DITR 源码接入 | 导入 `pointcept` 前 `sys.path.insert(0, ditr_root)` + `os.chdir(ditr_root)`，无源码认证/SHA |
| 测试数据结构 | 逐 `fragment_list` 前向 → `index` 累加 → 总质量归一化 → `origin_segment`/`inverse` 还原原始点；未覆盖点报错 |
| 相机条件 | `random_one` = `random.Random(f"{SEED}:{epoch}:{token}").choice(sorted(names))`（与原版一致） |
| DataLoader | 独立 `Generator(seed+503)` + spawn context + `persistent_workers`/`prefetch_factor` |
| 运行目录 | 新运行 `mkdir(exist_ok=False)` 拒绝覆盖；只有 `--resume` 复用 |
| 评测组别 | 默认取检查点 `lab.treatment`；显式 `--treatment` 不一致直接报错 |
| 状态记录 | 训练与评测都写 `status.json`：running / completed / failed；GPU 只允许物理 0/1 |

## 代码分工

| 文件 | 职责 |
|---|---|
| `real_model.py` | 两种组别的真实 DITR 实现（掩码池化 + 两种解码注入） |
| `pipeline.py` | 批处理（`PairedDataset`/`EpochSampler`/`PairedCollator`）、相机条件、骨干前向、DINO 冻结、严格载权、有效性赋值 |
| `setup.py` | 上游配置覆盖、优化器（含 block 参数组）、OneCycleLR、AMP、DINO 结构初始化 |
| `checkpoint.py` | 训练检查点（模型+优化器+调度器+AMP+进度+RNG） |
| `strata.py` | 评测几何分层（可见性/相机数/距离/密度/语义边界）与标签检查 |
| `train.py` / `evaluate.py` | 真实训练 / 评测入口 |
| `smoke_train.py` / `smoke_evaluate.py` / `backends.py` | 本机链路检查工具（不产科研结论） |
| `run.sh` | train / resume / eval / smoke 统一入口 |

## 如何运行

```bash
# 训练（两组各一次，GPU 0/1；每轮验证并把最佳权重写 model/model_best.pth）
./experiments/invalid_visual_feature_isolation/run.sh train runs/f0_valid_isolated valid_isolated 0
./experiments/invalid_visual_feature_isolation/run.sh train runs/f0_valid_both     valid_both     1

# 续训（复用原目录）
./experiments/invalid_visual_feature_isolation/run.sh resume runs/f0_valid_isolated valid_isolated 0

# 评测（组别取检查点记录；三条件，6019 帧，含分层与 scene confusions）
./experiments/invalid_visual_feature_isolation/run.sh eval runs/f0_valid_isolated 0

# 本机链路检查（合成批）
./experiments/invalid_visual_feature_isolation/run.sh smoke
```

`paths.local.json` 需要：`ditr_root`、`data_root`、`config`、`weight`、`info`（scene 映射用）、
可选 `hf_cache`、`nuscenes_samples`（默认 `data_root/v1.0-trainval/sample.json`）。

产物：`model/model_best.pth`（验证最佳权重，评测读取）、`model/model_resume.pth`（训练期覆盖式断点，
**正常完成后自动删除**）、`metrics.jsonl`（逐轮 loss/LR/耗时/验证 mIoU/mAcc/OA/逐类）、
`trajectory.jsonl`、`train.log`、`config.py`、`first_step.json`、`summary.json`（含 best_epoch/best_validation）、
`status.json`；评测输出目录 `eval/summary.json` + `eval/eval_config.py`。

## 本机已验证（`tests/test_f0_fixes.py` 16 项 + `tests/test_f0_real_experiment.py` 5 项）

- 首步快照顺序（正确顺序能观测变化，旧顺序必然观测不到）
- AMP 跳步：溢出不抛异常、优化器未被调用、调度器不推进；成功时调度器恰好推进一次
- loss 有限性每步检查；**有效更新为 0 时拒绝标记完成**
- 片段级评测：同一点两次覆盖 → 0.5/0.5；归一化；`inverse` 还原原始点；未覆盖点报错
- 标签范围检查（16/-1/255 通过，16 以上与 -2 报错）
- 几何分层：可见/盲区、相机数、距离区间、密度、语义边界（含同体素异类 → 边界）
- 路径解析：相对 `--out`/`--checkpoint` 以调用者目录为准，切换 cwd 后不受影响
- scene 映射：lidar_token→sample_token→scene_token 正确；直接用 sample_token 查询会失败
- 赋值语义：对照组不替换掩码且 missing 原样；实验组换逐点掩码 + None
- DataLoader 参数、运行目录保护、评测组别解析、`random_one` 逐值一致
- 真实协议常量、真实入口契约、4+4 级安装、检查点往返

## 未验证（需服务器）

真实 nuScenes 读取与 16 类标签映射、PTv3 真实前向、严格载权、AMP 数值行为、6019 帧评测、
两组在三种相机条件下的指标差异、scene confusions 的 sample.json 映射、分层指标的实际数值。

## 限制

- 单行 BatchNorm 训练态无法估方差：`isolated_unpool_forward` 用 running stats 前向且不更新（仅极稀疏帧触发）。
- 分层按变换点（身份增强时与原始点一致）计算；原版的 depth_jump 与传播前后对照未实现（F0 管线无逐点相机深度、组别不产生传播支撑标记）。
- 本实验的指标差异同时包含"图像赋值"与"注入方式"两个差异，解读时不能当成单变量结论。
- `evaluate.py` 默认要求 6019 帧；子集调试需显式 `--allow-subset`。
