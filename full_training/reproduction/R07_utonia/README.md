# R07 Utonia — 官方点云基础模型在 nuScenes-lidarseg 的下游复现

计划文件：[`20261215_新增基线复现与科研诊断计划.md`](../../../../../基线论文复现/20261215_新增基线复现与科研诊断计划.md) §2 R07。
本目录只做**下游三阶段（线性探测 / 冻结编码器训解码器 / 全量微调）**与纯点/缺模态对照；
不重新预训练 Utonia，不改官方 Pointcept 代码与配置。本任务**未启动训练、未下载权重**。

## 1. 来源与许可

| 项 | 值 | 核对 |
|---|---|---|
| 论文 | Utonia: Toward One Encoder for All Point Clouds（arXiv 2603.03283） | https://arxiv.org/abs/2603.03283 |
| 官方仓库 | https://github.com/Pointcept/Pointcept | `git ls-remote ... HEAD` → `77f87abe69bf098ebccf3e9b08400963954af6ac`（2026-12-15） |
| 固定 commit | `77f87abe69bf098ebccf3e9b08400963954af6ac` | 已写进 `protocol.json`，`prepare.py` 用 `_shared.require_pinned` 同规则校验 |
| 训练代码 README | `pointcept/models/utonia/README.md` @ 该 commit | 入口、配置列表、CheckpointLoader 替换规则均取自此处 |
| 代码许可 | Pointcept `LICENSE`（Utonia 代码基于 Sonata，Apache-2.0） | 仓库根有 `LICENSE` |
| **权重许可** | **CC-BY-NC-4.0（非商业）** | utonia README §License 与 HF model card `license:cc-by-nc-4.0` |
| 权重主页 | https://huggingface.co/Pointcept/Utonia | HF API（`blobs=true`）取得大小与 LFS sha256 |

## 2. 官方入口与固定配置

```bash
# 官方 README 的 nuScenes 三阶段（8 卡）
sh scripts/train.sh -m 1 -g 8 -d utonia -c semseg-utonia-v1m1-4a-nuscenes-lin -n semseg-utonia-v1m1-4a-nuscenes-lin -w exp/utonia/pretrain-utonia-v1m1-0-base_stagev2/model/model_last.pth
sh scripts/train.sh -m 1 -g 8 -d utonia -c semseg-utonia-v1m1-4b-nuscenes-dec -n ...
sh scripts/train.sh -m 1 -g 8 -d utonia -c semseg-utonia-v1m1-4c-nuscenes-ft  -n ...
```

| 阶段 | 配置 | 作用 |
|---|---|---|
| R07-LIN | `configs/utonia/semseg-utonia-v1m1-4a-nuscenes-lin.py` | 冻结整个骨干，只训 `seg_head(1386→16)` |
| R07-DEC | `configs/utonia/semseg-utonia-v1m1-4b-nuscenes-dec.py` | 冻结 encoder（embedding+enc），训 decoder + head |
| R07-FT | `configs/utonia/semseg-utonia-v1m1-4c-nuscenes-ft.py` | 全量微调 |
| R07-LIN-NOCOLOR / DEC / FT | `...-4d/4e/4f-nuscenes-nocolor-{lin,dec,ft}.py` | **纯点对照**（作者原配置，不是自改） |
| R07-LIN-NONORMAL / DEC / FT | `...-4g/4h/4i-nuscenes-nonormal-{lin,dec,ft}.py` | 无 normal 的额外参照，单独登记 |

## 3. 逐项核实（`verified`，URL 均为固定 commit 原文）

| 项 | 作者真实值 | 来源 |
|---|---|---|
| 全局 batch | `batch_size = 64`（注释 `total bs in all gpus`） | 三份配置 |
| `num_worker` / AMP / mix | `112` / `enable_amp=True` / `mix_prob=0.8` | 三份配置 |
| LIN 优化器 | AdamW `lr=0.002`、`wd=0.005`；OneCycle `max_lr=[0.002,0.0002]`、`pct_start=0.04`、cos、`div_factor=10`、`final_div_factor=100` | 4a |
| DEC/FT 优化器 | AdamW `lr=0.001`、`wd=0.05`；OneCycle `max_lr=[0.001,0.00002]`、`pct_start=0.05`、cos、`div=10`、`final_div=1000` | 4b/4c |
| LR 分组 | `param_dicts=[dict(keyword="block", lr=0.0002)]`（LIN）/`0.00002`（DEC/FT）；`build_optimizer` 按参数名是否含 `block` 分组，**只收 `requires_grad` 参数** | `pointcept/utils/optimizer.py` |
| 冻结方式 | LIN：`model.freeze_backbone=True` → `DefaultSegmentorV2` 把整个 backbone `requires_grad=False`；DEC：`backbone.freeze_encoder=True` → PT-v3m3 只冻结 `embedding`+`enc`；FT：都不冻结 | `models/default.py:59-61`、`point_transformer_v3m3_utonia.py:902-906` |
| 骨干规格 | `PT-v3m3`，`in_channels=9`，`enc_depths=(3,3,3,12,3)`，`enc_channels=(54,108,216,432,576)`，`enc_num_head=(3,6,12,24,32)`，`drop_path=0.3`，`enable_flash=True` | 4a/4b/4c；与 `pretrain-utonia-v1m1-0-base_stagev1.py` 完全一致 |
| 输出头 | LIN `enc_mode=True`、`backbone_out_channels=1386`（=54+108+216+432+576，编码器各层拼接）；DEC/FT `enc_mode=False`、`dec_depths=(2,2,2,2)`、`dec_channels=(54,108,216,432)`、`backbone_out_channels=54` | 配置 + `DefaultSegmentorV2.forward` 的 concat |
| 损失 | `CrossEntropyLoss(1.0, ignore_index=-1)` + `LovaszLoss(multiclass, 1.0, ignore_index=-1)` | 三份配置 |
| 训练长度 | `epoch=50`、`eval_epoch=50` | 三份配置 |
| 数据类 | `NuScenesImagePointDataset`，`data_root="data/nuscenes"`，`if_sweep=False`、`if_img=False` | 三份配置 |
| 训练/验证几何 | 训练：`RandomScale[0.2,0.2]`→`RandomRotate(z,±1 rad,p=.5)`→`RandomScale[.9,1.1]`→`RandomFlip(p=.5)`→`RandomJitter(σ=.0025,clip=.01)`→`GridSample(0.01,fnv,train,return_grid_coord)`→`NormalizeColor`；验证：`RandomScale[0.2,0.2]`→`GridSample(0.01,train,return_inverse)` | 4a `data.train/val.transform` |
| 测试 | `GridSample(0.005)` 预降采样 + `test_cfg` 里 `voxelize GridSample(0.01, mode=test)` + **10 组 `aug_transform`**（5 个 scale × 2 flip） | 4a `data.test` |
| 权重加载 | `CheckpointLoader(keywords="module.student.backbone", replacement="module.backbone")`，`strict=False`，日志打印 `Missing keys` | `hooks` + `hooks/misc.py:230-274` |
| 精测 | `PreciseEvaluator(test_last=False)` → 训练后用 **`model_best.pth`** 跑 `data.test` | `hooks/misc.py:278-309` |
| 选模指标 | **普通验证 mIoU**。严格超过此前最高值时才更新最佳权重，并列保留先达到的轮次 | [语义分割评测器](https://github.com/Pointcept/Pointcept/blob/77f87abe69bf098ebccf3e9b08400963954af6ac/pointcept/engines/hooks/evaluator.py#L322-L327) · [保存逻辑](https://github.com/Pointcept/Pointcept/blob/77f87abe69bf098ebccf3e9b08400963954af6ac/pointcept/engines/hooks/misc.py#L169-L216) |

### 3.1 输入到底是什么（不能把 4a/4b/4c 称纯点）

`pointcept/datasets/nuscenes.py`（`NuScenesImagePointDataset.get_data`）里：

- **color**：`lidar_colors = zeros` → 对 6 路相机逐点 `project_lidar_to_image_with_color` 取 RGB，落在图外的点保持 0，随后 `NormalizeColor` 除 255。`if_img=False` **只跳过图像特征分支，不跳过颜色投影**。→ **4a/4b/4c 的输入含相机颜色**。
- **normal**：`get_normals()` 用 `open3d.geometry.PointCloud.estimate_normals()`（默认 KNN PCA）估计法向，再按 `dot(normal, coord) > 0` 翻转朝向 LiDAR 原点；预训练阶段同样是 Open3D 估法向（论文附录 A.1）。
- **coord**：关键帧 xyz（米），最后乘 `car_from_ref=inv(ref_from_car)`。
- **strength**：dataset 返回 `intensity/255`，但 `Collect.feat_keys=("coord","color","normal")` → 模型**不接收强度**；`in_channels=9=3+3+3` 与之一致。
- **多扫**：`if_sweep=False`，只读关键帧；info 仍按 `sweeps_max=10` 命名（`nuscenes_infos_10sweeps_*.pkl`）。
- **mix**：`mix_prob=0.8` 在 `point_collate_fn` 里做 Mix3D 式配对拼接（偶数样本保留、奇数样本按 offset 并入），并非 transform。

### 3.2 体素：计划写「0.01 m grid」，实际有效体素是 **0.05 m**

`RandomScale(scale=[0.2,0.2])` 先把坐标乘 0.2（`transform.py:329-335`），`GridSample` 用 `scaled_coord = coord / grid_size` 再 `floor`（`transform.py:862-865`）。
所以训练/验证体素 = `0.01 / 0.2 = 0.05 m`；测试 = `0.005/0.2` 预降采样到 0.025 m，再 `0.01/0.2` 体素化到 0.05 m。与 PTv3 nuScenes 的 0.05 m 口径一致。
**这是对计划文字的必要更正**：配置字面是 0.01，物理栅格是 0.05 m；写论文/对比时按 0.05 m 表述。

## 4. 纯点对照：已核实「不能省算」

`Compare-Object` 逐行 diff 九个配置，4d/4e/4f 与 4a/4b/4c 的**唯一差异**是 train/val/test 三个 transform 开头各加：

```python
dict(type="RandomDropColor", drop_ratio=1.0, drop_application_ratio=1.0),
```

`RandomDropColor`：`random.random() < 1.0` 恒真 → `idx = choice(n, int(n*1.0))` 覆盖全部点 → `color[:] = 0.0`（`transform.py:739-756`）。
因此**原配置 color 不是常量零**，4a/4b/4c 不能当纯点基线，**4d/4e/4f 必须独立跑**（计划里「如确认原配置 color 已是常量零，先验证等价」的检查结论就是：不等价，不能省）。
4g/4h/4i 同理是 +`RandomDropNormal(1.0,1.0)`（`transform.py:760-775`），属于「有相机颜色、无 normal」，登记为额外参照，不混入纯点对照。

> 代价提醒：4d/4e/4f 仍然走 `NuScenesImagePointDataset`，每帧照样读 6 张 JPEG 并做投影，只是投影结果被丢弃 → 与 4a 的 I/O 成本相同。

## 5. 作者参考成绩（nuScenes **val**，mIoU / mAcc / allAcc）

| 阶段 | 配置 | mIoU | mAcc | allAcc | 表号 |
|---|---|---|---|---|---|
| Utonia (lin.) | 4a | 75.5 | 84.8 | 93.7 | Table 4 |
| Utonia (dec.) | 4b | 78.2 | 87.1 | 94.3 | Table 4 |
| Utonia (f.t.) | 4c | 82.2 | 88.3 | 94.8 | Table 4 |
| Utonia (lin.) w/o color | 4d | 74.5 | 83.7 | 93.6 | Table 6 |
| Utonia (dec.) w/o color | 4e | 77.2 | 85.5 | 94.0 | Table 6 |
| Utonia (f.t.) w/o color | 4f | 81.1 | 87.3 | 94.6 | Table 6 |
| Utonia (lin.) w/o normal | 4g | 75.7 | 84.3 | 93.7 | Table 6 |
| Utonia (dec.) w/o normal | 4h | 79.2 | 86.6 | 94.2 | Table 6 |
| Utonia (f.t.) w/o normal | 4i | 82.1 | 88.4 | 94.8 | Table 6 |

参数量：lin `<0.2M（<0.2%）`、dec `20.5M（13%）`、f.t. `157.7M（100%）`（Table 4）。
来源：https://arxiv.org/html/2603.03283v1 的 Table 4 / Table 6。

## 6. 与计划不一致 / 需登记处

1. **体素**：计划写「0.01 m grid」；实际有效体素 0.05 m（§3.2）。
2. **纯点等价**：计划留了「若 color 已常量零可省算」的可能；核实为否，4d/4e/4f 必须跑。
3. **LIN 的 `pct_start`/`final_div_factor` 与 DEC/FT 不同**（0.04/100 vs 0.05/1000），计划只写了 LR/WD；这是作者原配置差异，不能抹平。
4. **基础权重两份**：`pretrain-utonia-v1m1-0-base_stagev2.pth`（7.0 GB，原预训练权重，默认 loader 直接可用）与 `utonia.pth`（549 MB，推理简化版，需把 `keywords` 从 `module.student.backbone` 改成 `module`）。计划只说「完整权重」；本复现**以 stagev2 为主**，`utonia.pth` 作备选并单独登记 loader 改动。
5. **选模更正（2026-12-26）。** 旧版误引了分类评测器 `ClsEvaluator` 的第 146–147 行。[4d 分割配置](https://github.com/Pointcept/Pointcept/blob/77f87abe69bf098ebccf3e9b08400963954af6ac/configs/utonia/semseg-utonia-v1m1-4d-nuscenes-nocolor-lin.py#L248-L250)和本组 4a–4f 都使用 `SemSegEvaluator`。其中 `model_best.pth` 按 mIoU 选，mAcc 和 allAcc 一并报告。
6. **分数是否含 10 组 aug**：配置有 `PreciseEvaluator` + 10 组 `aug_transform`，但论文正文没写表 4/6 是否用 TTA 得到 → 列为未验证，复评时普通验证与精测分列。
7. **预训练域泄漏**（§10）：Utonia 预训练数据表包含 nuScenes 全量 40,157 扫描，需在结论里显式限定。

## 7. 预算与 epoch/eval_epoch 语义

引擎语义（`pointcept/engines/defaults.py:122`、`train.py:131,342-346`）：

- `data.train.loop = epoch // eval_epoch`（`__len__ = len(data_list) * loop`，见 `datasets/defaults.py:199`）
- `trainer.max_epoch = eval_epoch`，即**外层轮数 = eval_epoch**，每外层轮把训练集重复 `loop` 遍
- `scheduler.total_steps = len(train_loader) * eval_epoch // gradient_accumulation_steps`
- `assert epoch % eval_epoch == 0`

所以 4a/4b/4c 的 `epoch=50, eval_epoch=50` → `loop=1`，**50 个外层轮、每轮 1 遍数据、每轮验证一次**：

| 量 | 值 |
|---|---|
| 训练帧 28,130；全局 batch 64；`drop_last=True`（`len(train)>batch`） | 439 步/外层轮（每轮丢尾部 34 帧，0.12%） |
| 外层轮 50 | **21,950 次优化更新**（三阶段相同；论文未公布更新数，此处由配置+引擎推出，`prepare.py` 实算校验） |
| 验证 | 50 次，每次 6,019 帧（2 卡分片） |
| 精测 | 训练结束后 1 次，`model_best.pth`，10 组 aug |

`prepare.py` 在真实官方配置上推出的 `data_loop=1`、`steps_per_outer_epoch=439`、`optimizer_updates_total=21950` 已与 `protocol.json` 对齐。

## 8. 两卡 H800 适配（必须登记的差异）

| 项 | 作者 | 本项目（两卡） | 是否协议差异 |
|---|---|---|---|
| GPU 数 | 8 卡 | 2 卡 | 是（但 global batch 可保 64） |
| 每卡 batch | 8 | **32** | 是 |
| global batch | 64 | 64 | 否 |
| 优化器更新数（主路径） | 21,950 | 21,950 | 否 |
| **Mix 配对粒度** | 每 rank 8 帧一组 | **每 rank 32 帧一组**（`point_collate_fn` 在 rank 内 collate 后混合） | **是**（Mix3D 配对集合变大，统计上不等价） |
| 验证分片 | 8 卡各 1 帧 | 2 卡各 1 帧后归并混淆矩阵 | 是（分母相同） |
| 精度 | AMP(fp16) | AMP(fp16)（官方默认） | 否 |
| 随机流/DDP | 8 rank | 2 rank | 是 |

**OOM 回退（`ADAPT=accum`）**：`--options batch_size=32 gradient_accumulation_steps=2`
→ global batch 仍 64，但每卡前向 16 帧；`len(train_loader)=floor(28130/32)=879`，`total_steps = 879*50//2 = 21,975`
→ **有效更新数 21,975 vs 21,950（+25，+0.11%）**，OneCycleLR 的 total_steps 也跟着变；
且 mix 配对粒度变为每 rank 16 帧一组。**必须作为适配差异登记，不能称与作者完全等价**。

## 9. 日志格式与逐轮解析（`collect.py`）

以下数字是合成示例，格式参照[普通验证](https://github.com/Pointcept/Pointcept/blob/77f87abe69bf098ebccf3e9b08400963954af6ac/pointcept/engines/hooks/evaluator.py#L255-L274)、[各轮最佳](https://github.com/Pointcept/Pointcept/blob/77f87abe69bf098ebccf3e9b08400963954af6ac/pointcept/engines/hooks/misc.py#L175-L191)及[最终评测](https://github.com/Pointcept/Pointcept/blob/77f87abe69bf098ebccf3e9b08400963954af6ac/pointcept/engines/test.py#L339-L350)。

```
Set random seed to <n>
Train: [1/50][1/439] loss: 2.5000 loss_ce: 1.6000 loss_lovasz: 0.9000 Lr: 0.00040
Train result: loss: 2.0000 loss_ce: 1.3000 loss_lovasz: 0.7000
>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>
Val result: mIoU/macroF1/mAcc/mPrecision/allAcc 0.7550/0.8000/0.8480/0.8600/0.9370.
Class_0-barrier Metrics: IoU=0.1234, accuracy=0.5678, precision=0.9012, F1=0.3456
Currently Best mIoU: 0.7550
...
>>>>>>>>>>>>>>>> Start Precise Evaluation >>>>>>>>>>>>>>>>
Val result: mIoU/mAcc/allAcc 0.7600/0.8500/0.9380
```

**解析限制。** [现有采集器](collect.py)的合成用例使用旧式 `Class_… Result:` 和 `Best allAcc:`。固定版分割日志的 `Metrics:`、`Currently Best mIoU:` 和带空格的精测类别行可能被漏掉。先保留原日志并核对分组字段，采集器适配后再采信逐类表。12 月 26 日用两轮合成日志复查，第一轮 mIoU 更高，第二轮 allAcc 更高。解析器正确保留了第一轮，却漏掉了 `Class_0-barrier Metrics:` 行的逐类结果。核对最佳轮时只用普通验证行，排除精测行。

`collect.py` 逐轮写 `metrics.csv`（表头来自 `_shared.EpochCSV`）：
`stage, epoch, step, updates, train_loss, loss_parts, lr, val_miou, val_macc, val_oa, extra, source_log`；
`lr` 记该外层轮首/末次打印的 LR（`{"first":..,"last":..}`，OneCycleLR 逐步变化，作者日志只打印 group0）；
`loss_parts` 为 `loss_ce/loss_lovasz`；已匹配格式的每类 IoU 进 `extra.classes`；精测单独一行 `epoch=precise`、`extra.eval=precise_10aug`。
**官方日志不打印**逐轮耗时/峰值显存/验证 loss/AMP 跳步/更新计数 → 这些列留空（不填 0）；`step`/`updates` 由迭代行位置推出（`accum=1` 时两者相等；`ADAPT=accum` 时 `updates` 实际为 `step/2`，解析时需人工降级，见 `extra` 说明）。
格式异常（未知 `Val result:` 表头、空日志）→ 非零退出，不猜。

## 10. 预训练域泄漏风险（高）

论文 **Table 12「Pretraining data」** 把 nuScenes 列为 `train 28,130 / val 6,019 / test 6,008 / all 40,157`，附录 A.1 说 Stage2 在完整混合语料上继续预训练 100 轮。
若按 `all` 使用，**下游评测用的 6,019 个 val 帧已在预训练语料中出现**。正文没有明确写「只用 train split」，所以：
- 结论必须写成「发布权重 + 官方下游配置下的复现」，**不可**当作无泄漏纯点基线；
- 与自训 PTv3（无外部预训练）的差距不能归因为网络结构优势；
- 附录 A.1 还说明 outdoor 预训练用标定投影图像颜色、Open3D 估法向 → 该「基础模型」本身吃过图像信息。

## 11. 命令

```bash
# 0) 预检（离线可跑）
python prepare.py --dry-run
python prepare.py --dry-run --official-root /path/to/Pointcept        # 核对 commit + 9 份配置 32 项/份
python prepare.py --official-root /path/to/Pointcept \
    --data-root /path/to/data/nuscenes --weights-dir /path/to/weights --hash-weights

# 1) 数据（若服务器尚无 --with_camera 版 info）
python pointcept/datasets/preprocessing/concerto/nuscenes/preprocess_nuscenes_info.py \
    --dataset_root <NUSCENES_DIR> --output_root /path/to/data/nuscenes --max_sweeps 10 --with_camera
ln -s <NUSCENES_DIR> /path/to/Pointcept/data/nuscenes/raw

# 2) 三阶段（在官方仓库内；run.sh 会 cd 过去）
export POINTCEPT_ROOT=/path/to/Pointcept
export UTONIA_WEIGHT=/path/to/weights/pretrain-utonia-v1m1-0-base_stagev2.pth
DRY_RUN=1 bash run.sh lin                      # 先看命令
bash run.sh lin                                # 主路径：官方 scripts/train.sh，2 卡
bash run.sh dec
bash run.sh ft
ADAPT=accum bash run.sh ft                     # 仅在每卡 32 帧 OOM 时

# 3) 纯点对照 / 无 normal 参照
bash run.sh lin_nocolor; bash run.sh dec_nocolor; bash run.sh ft_nocolor
bash run.sh lin_nonormal; bash run.sh dec_nonormal; bash run.sh ft_nonormal

# 4) 解析
python collect.py --log logs/lin.log --stage lin --out metrics.csv
python collect.py --self-check
```

## 12. 诊断挂接（计划 §2 R07 专项）

| 专项量 | 怎么取（不重复前向） |
|---|---|
| 冻结参数数 / 可训练参数数 | 启动日志 `Params Group i -... Params: [...]`（`utils/optimizer.py` 逐组列名）+ `tools/train.py` 的 `Num params`；LIN 预期可训练 1386×16+16=22,192 |
| 各层特征维度 | `enc_channels=(54,108,216,432,576)`、LIN 拼接 1386、DEC 输出 54；与 `backbone.feature_channels` 交叉核对 |
| 输入信息来源 | 见 §3.1（color=相机投影、normal=Open3D、strength 未用）；4d/4g 对照给「去掉哪一路」的因果 |
| 类内/类间距离 | 复用同一固定帧集抽 `backbone` 输出（LIN 的 1386 维、DEC/FT 的 54 维），按 GT 类算类中心距离/类内方差；只抽固定训练或验证帧，不写大特征图 |
| 线性探测 vs 全微调收益 | 4a−4c、4d−4f 的 mIoU/allAcc 差；再配合 §5 的 lin/dec/ft 训练量（可训练参数 <0.2M/20.5M/157.7M） |
| 推理显存与速度 | 用 `data.test` 单帧/固定批测 forward 峰值显存与吞吐（含 10 组 aug 与不含分开计时）；与 PTv3 同机同 batch |
| 预训练域泄漏 | §10；报告里显式标注 |

## 13. 复用点：`pointcloud_lab/point_foundation.py` 审计结论

- 现有 `point_foundation.py` 是**探针**，不是官方下游入口：它从独立 `point_transformer_v3` 推理 API（`api.prepare/preset/load`）建冻结编码器，`color` 用常量（127.5 或 0）、`normal` 全零、`scale=0.2`、`pick="first"`，且 `POINT_PROBE_PRESETS` 只有 `sonata_small/concerto_origin/utonia_tiny`。
- 因此 **不能**直接支撑 R07-LIN：R07 要求官方数据类（相机颜色 + Open3D 法向）、0.01 缩放网格、1386 维拼接、官方 AdamW/OneCycle 50 轮、官方评测器、mIoU 选模与 10 组 aug 精测、base 权重（不是 tiny）；探针也没有训练器/损失/评测。
- **实际复用**：① `_shared/provenance.require_pinned` 做官方 commit 锁定（与 `point_foundation.pointcept_api` 相同的「clean 且等于登记 commit」规则）；② 探针里「冻结编码器 + 只训头」的构造约定（`requires_grad_(False)`、`eval()`、权重加载后不落盘骨干）作为 R07-LIN 的检查参照。
- 保持两套资产分开：**探针结果**（utonia_tiny，零 color/normal）与 **R07 官方下游**口径不同，不可互相替代或拼接。

## 14. 已验证 / 未验证 / 阻塞

**已验证**（`protocol.json` 的 `verified` 段，共 13 项）：commit、9 份配置原文、batch/epoch/LR/WD/分组、冻结方式、色/法向来源、if_sweep、0.05 m 有效体素、4d=4a+DropColor 的 diff、mIoU 选模、两份权重 size+SHA-256、Table 4/6 参考成绩。

**未验证**：作者成绩是否含 10 组 aug；Utonia 预训练实际取样范围是否含 val/test；作者 seed；作者实际每卡 batch（由 64/8 反推）。

**阻塞 / 前置依赖**：
1. `info/nuscenes_infos_10sweeps_{train,val}.pkl` 必须是 `--with_camera` 版本（每帧 6 路 JPEG + `cams` 字段），且 `raw` 软链到 nuScenes v1.0-trainval；服务器是否有该产物**未核实** → 无则本阶段不可启动。项目现有 PTv3/DITR 的旧版 info 不含 `cams`，不能直接复用。
2. `pretrain-utonia-v1m1-0-base_stagev2.pth`（7,011,276,672 B）已见[12 月 23 日清单](../../../records/server_uploads/resources/20261223/README.md)，实跑前核对 `protocol.json` 登记的指纹和加载情况。
3. 权重许可 CC-BY-NC-4.0：仅非商业研究使用；不得上传。
4. 2 卡 × 32 帧是否 OOM 未实测（本任务不训练）；OOM 时按 §8 切 `ADAPT=accum` 并登记更新数变化。

## 15. 交付物

| 文件 | 作用 |
|---|---|
| `README.md` | 本文件 |
| `protocol.json` | 固定 commit、9 阶段配置期望、权重、参考成绩、泄漏、适配、验证状态 |
| `prepare.py` | 离线预检：commit/配置/权重/数据 → provenance；`--dry-run` 无参数可跑 |
| `collect.py` | 日志 → `metrics.csv`；`--self-check` 合成日志自检 |
| `run.sh` | 官方入口封装（`DRY_RUN=1`、`ADAPT=accum`、`WANDB_MODE=disabled`） |
