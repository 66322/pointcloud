# F0 无效视觉特征隔离（invalid visual feature isolation）

## 研究问题

DITR 把六路相机的 DINOv2 特征按投影赋到点上，再在解码器跳连处注入。一个点在某相机里
**不可见**时，图像特征位是占位值，直接注入等于把噪声灌进点特征。

12 月 `REDESIGN-F0-ISOLATED` 的配对：

| 治疗 | 池化侧 | 解码侧注入 | 角色 |
|---|---|---|---|
| `valid_both` | 有效性掩码池化 | 正常注入，**投影之后**再按有效性掩掉（无效点仍过投影层） | 直接对照 |
| `valid_isolated` | 同样的掩码池化 | **无效点完全不进投影层**，残差恒为 0 | 候选 |

差别体现在**无效点是否参与投影层 BatchNorm 统计与梯度**，只能靠真实训练回答。

## 状态（四种状态分开记）

| 状态 | 结论 |
|---|---|
| ① 机制代码已迁移 | ✅ `real_model.py`（逐字来自分支 `validity.py`） |
| ② mock 链路已验证 | ✅ `smoke_train.py` / `smoke_evaluate.py`（合成批；**mock 上两臂 loss 相同是数学等价**：mock 投影层无 BN） |
| ③ 真实训练/评测代码已实现 | ✅ `train.py` / `evaluate.py` / `pipeline.py` / `setup.py` / `checkpoint.py` |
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
| scene_confusions | true | stage（已实现：逐场景混淆导出） |

**非生效字段（如实保留）**：`camera_dropout=0.2` 属基础协议，但 F0 的有效性赋值分支提前返回，
不触发相机丢弃；`gate_hidden=32` 只用于 gate 方法。二者在 `configs/f0_6ep.json` 的
`non_effective_fields` 里注明。原配置里的 `profile_steps`（性能剖析）本实验未实现，已删除。

## 与原版对齐的关键实现点（本轮修复）

| 项 | 现在的实现 |
|---|---|
| 首步参数快照 | 在 `optimizer.step`/`scaler.step` **之前**取（`train.snapshot_parameters`），更新后比对 |
| AMP 溢出 | 正常跳步：`successful = before_scale <= after_scale`，不抛异常；**无 AMP 时**非有限梯度才报错；全模型梯度扫描只在首步检查时进行 |
| DITR 源码接入 | 导入 `pointcept` **之前** `sys.path.insert(0, ditr_root)` + `os.chdir(ditr_root)`（保留作者相对路径行为），不做源码认证/SHA |
| 测试数据结构 | 逐 `fragment_list` 前向 → `index` 累加概率 → 总质量归一化 → `origin_segment`/`inverse` 还原**原始点**后计算指标；未覆盖点直接报错 |
| `valid_both` 赋值 | 保持原赋值（完整 image_mask + 上游 missing）：只有 `valid_isolated` 换成逐点有效掩码 + `missing=None` |
| `random_one` 相机 | 与原版一致：`random.Random(f"{SEED}:{epoch}:{token}").choice(sorted(names))` |
| DataLoader | 独立 `Generator(seed+503)` + `multiprocessing_context=spawn` + `persistent_workers`/`prefetch_factor` |
| 运行目录 | 新运行 `mkdir(exist_ok=False)`，拒绝覆盖；只有 `--resume` 复用原目录 |
| 评测治疗 | 默认取检查点 `lab.treatment`；显式 `--treatment` 与之不一致直接报错 |
| 状态记录 | 训练与评测都写 `status.json` = running / completed / failed；GPU 只允许物理 0/1 |
| propagation strata | F0 治疗不产生 `lab_*_support` 标记，`summary.json` 如实写 `not_emitted_by_treatment`（不伪造） |

## 代码分工

| 文件 | 职责 |
|---|---|
| `real_model.py` | F0 两种治疗的真实 DITR 实现（掩码池化 + 两种解码注入） |
| `pipeline.py` | 批处理（`PairedDataset`/`EpochSampler`/`PairedCollator`）、相机条件、骨干前向、DINO 冻结、严格载权、有效性赋值 |
| `setup.py` | 上游配置覆盖、优化器（含 block 参数组）、OneCycleLR、AMP、DINO 结构初始化 |
| `checkpoint.py` | 训练检查点（模型+优化器+调度器+AMP+进度+RNG） |
| `train.py` | 真实训练入口 |
| `evaluate.py` | 真实评测入口（片段级 → 原始点级，三条件，scene confusions） |
| `smoke_train.py` / `smoke_evaluate.py` / `backends.py` | 本机链路检查工具（不产科研结论） |
| `run.sh` | 训练/续训/评测/链路检查的统一入口 |

## 如何运行

```bash
# 训练（两治疗各一次，GPU 0/1）
./experiments/invalid_visual_feature_isolation/run.sh train runs/f0_valid_isolated valid_isolated 0
./experiments/invalid_visual_feature_isolation/run.sh train runs/f0_valid_both     valid_both     1

# 续训（复用原目录）
./experiments/invalid_visual_feature_isolation/run.sh resume runs/f0_valid_isolated valid_isolated 0

# 评测（治疗取检查点记录；三条件，6019 帧）
./experiments/invalid_visual_feature_isolation/run.sh eval runs/f0_valid_isolated 0

# 本机链路检查（合成批）
./experiments/invalid_visual_feature_isolation/run.sh smoke
```

`paths.local.json` 需要：`ditr_root`（DITR 源码）、`data_root`、`config`（上游配置）、`weight`、
可选 `hf_cache`、`nuscenes_samples`（scene confusions 用）。

产物：`model/model_resume.pth`、`trajectory.jsonl`、`train.log`、`config.py`、`first_step.json`、
`summary.json`、`status.json`；评测 `eval/summary.json`。

## 本机已验证（`tests/test_f0_fixes.py` + `tests/test_f0_real_experiment.py`，15 项）

- 首步快照顺序：**正确顺序能观察到参数变化，旧顺序（step 后快照）必然观察不到**
- AMP 溢出：跳步不抛异常、优化器不被调用、调度器不推进；成功时调度器恰好推进一次
- 测试片段：按 `index` 累加（同一点被两次覆盖 → 概率为 0.5/0.5）、归一化、`inverse` 还原原始点、未覆盖点报错
- 赋值语义：`valid_both` 不替换 image_mask 且 missing 原样；`valid_isolated` 换成逐点掩码 + `None`
- DataLoader 参数：Generator 种子 = seed+503、spawn context、workers=0 时无 prefetch
- 运行目录保护、`--resume` 复用、治疗解析（不一致/未记录都报错）
- `random_one` 与原版算法逐值一致
- 治疗安装覆盖 4 池化 + 4 反池化；真实协议常量逐项锁定

## 未验证（需服务器）

真实 nuScenes 读取与 16 类标签映射、PTv3 真实前向、严格载权、AMP 数值行为、6019 帧评测、
三种相机条件下两治疗的指标差异；scene confusions 的 sample.json 映射未在真实数据上跑过。

## 限制

- 单行 BatchNorm 训练态无法估方差：`isolated_unpool_forward` 用 running stats 前向且不更新（仅极稀疏帧触发）。
- 训练日志保留必要项（loss/points/attempts/updates/wall/peak GPU），未迁原实现的性能剖析与审计工具。
- `evaluate.py` 默认要求 6019 帧；子集调试需显式 `--allow-subset`。
