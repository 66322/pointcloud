# DITR 复现

DITR：冻结 DINOv2 + PTv3 的多模态（六路相机 + LiDAR）语义分割。发表于 3DV 2026（DOI `10.1109/3DV69130.2026.00178`，arXiv `2503.18944`）。

## 固定版本与资产

| 项 | 值 |
|---|---|
| 上游源码 | `RWTHVision/ditr` @ `f66d1dadb82e97ded7750567a043e4783305b01c` |
| 作者配置归档 | HF `rwthvision/ditr` @ `0a84ac16213afb3ad7a922240e75c0aade84c446`，`nuscenes/semseg-ptv3_dino-L/config.py`，SHA-256 `2f642d2f…bd19fe` |
| 权重 | 兼容版 `model_best_compat.pth`（约 1.7 GB） |
| 项目内路径键 | `ditr_root` / `config` / `weight` / `data_root` / `info`（见 `configs/paths.server.example.json`） |

> 上游 checkout 与权重**不在本仓库**，通过 `configs/paths.local.json` 引用；本仓库只放适配代码与记录。

## 权重适配（已核实）

- `strict=True` 加载匹配 859 项；
- 4 个 `proj_image_feat` 共 28 个编号条目做过适配；
- **不使用 `strict=False` 掩盖失败**；
- DINO 以 `nn.Module` 注册（为支持权重加载），不代表已冻结；评测适配器显式 `requires_grad_(False)` + `eval()` 并输出审计。

## 结果

| 项 | 数字 | 来源 |
|---|---|---|
| 作者公布 | **83.1%** mIoU | 论文/作者 |
| 本机作者权重复评 | **82.48%** mIoU / 90.03% mAcc / 94.63% OA | 6019 帧全验证，`records/experiments/view_assignment_fullval_20261101_r02/` |
| 差值 | −0.62 pp（**未解释**） | 保留为开放问题，不修饰 |

**性质**：这是"预训练检查点评测复现"，**不是**按作者流程从头训练的复现。逐类 IoU 见
[`docs/BASELINE_AND_DATAFLOW.md`](../../docs/BASELINE_AND_DATAFLOW.md)。

## 逐类（作者权重复评，舍入值仅供参考）

barrier 80.20 · bicycle 66.68 · bus 96.05 · car 94.11 · construction_vehicle 60.33 · motorcycle 92.63 ·
pedestrian 86.47 · traffic_cone 75.33 · trailer 73.88 · truck 86.69 · driveable_surface 96.75 ·
other_flat 77.40 · sidewalk 75.56 · terrain 76.70 · manmade 91.37 · vegetation 89.57

## 数据流与关键函数

见 [`docs/BASELINE_AND_DATAFLOW.md`](../../docs/BASELINE_AND_DATAFLOW.md)（上游入口、形状、核对事项逐行登记）。
要点：六路相机 → `points2image` 投影 → 冻结 DINOv2-L 特征 → `assign_image_feat` 点级赋值（**后视图覆盖前视图**，无对应补零）→ PTv3 编码 → 解码器跳连处注入。

## 项目自训与复现缺口

1. [D0 和 E01](../../docs/EXPERIMENTS.md#fusion50)均用单卡批量 12、种子 24549500 训练 50 轮，冻结预训练图像编码器。最佳权重六路单次原始点终评为 82.4053 和 82.5635。E01 末轮六路单次为 81.2581，十次为 82.3263。E02 改动了融合方式，单列在[改进实验](../../records/analyses/v3_e01_e02_comparison_20261228.md)。
2. 两次项目训练与作者双卡训练的硬件布局不同。E01 十次增强只评末轮，不能据此认定复现了作者的选模与终评条件。
3. 上游固定提交的 `Point.serialization` / `Embedding` / `SerializedAttention` 与官方 tag 的 AST 一致性已核对；`Block.forward` 的 `replace_feature` 边界属"可能影响精度"，见 PTv3 审计的同类条目。

## 公开训练日志对照（2026 年 12 月 14 日）

[作者 nuScenes 日志](https://huggingface.co/rwthvision/ditr/blob/a656b4385aa28060b30152676023903a923b4a17/nuscenes/semseg-ptv3_dino-L/train.log)记录中整网初始权重为空、种子 24549500、双卡各 6、全局批量 12、50 轮，第 40 轮更新普通验证最佳 82.27。十组变换正式终评 83.06。[同目录配置](https://huggingface.co/rwthvision/ditr/blob/a656b4385aa28060b30152676023903a923b4a17/nuscenes/semseg-ptv3_dino-L/config.py)指向最佳整网权重，评测只设一次零角度变换。直接沿用该配置会混淆从头训练和载入权重。82.48 的实际变换数量未核实，详见[作者曲线与项目回执](../../docs/RESEARCH_PLAN.md#full-evidence)。该日志只作作者对照。
