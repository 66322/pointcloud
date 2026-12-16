# 跨库冻结迁移：nuScenes 源模型 → SemanticKITTI 08 / SemanticSTF val

方案来源：`docs/EXPERIMENT_PROPOSALS.md` §9「冻结源模型直接迁移」「共同类」、§10.1 记录字段、§10.3 固定分母与分层。
状态登记：`docs/STATUS.md`「数据 | `experiments/datasets/cross_dataset_transfer` | §9 冻结源模型 → SK / STF（共同类） | 每批1帧」。

**只做评测，不训练。** 目标库不调阈值、PCA、BN 或权重；源模型全程 `eval()` + `no_grad`。
本目录代码只写自己的目录，不改其它实验、不动历史回执、不做 Git 提交。

---

## 1. 源模型与目标库

| 项 | 值 |
|---|---|
| 源模型 | 官方 Pointcept v1.5.1 nuScenes 16 类**纯点 PTv3** 的自训最佳权重（T0），`paths.t0_weight` |
| 权重 SHA-256 | `48a47d12…a7254e7400`（`reproduction/ptv3/README.md`「固定版本与原运行器」），运行时会校验 |
| 网络壳 | DITR `f66d1da` 的 `point_transformer_v3m1_image` 点算子壳；图像编码器**只建结构、不加载、不参与前向**，做法见 `experiments/fusion/frozen_student_correction/frozen.py` |
| 源模型 nuScenes val | 训练期普通验证、单次前向、原始点：**78.17 mIoU**（复用回执，不重跑）；十组 TTA 80.62 另记，不作同协议对照 |
| 目标库 1 | SemanticKITTI，序列 08（官方 val），4,071 帧，每帧单扫 |
| 目标库 2 | SemanticSTF，官方 val 250 帧（雪 78 / 雨 16 / 轻雾 78 / 浓雾 78），沿用已核实的校正左相机 |
| 评测协议 | 每批 1 帧、单帧、原始点一次、`test_cfg.aug_transform=[[]]`（单次恒等变换，无 TTA）、种子 **28024989** |
| 相机 | **不使用**。源模型是纯点（XYZ+强度四通道），推理不读图；目标库图像只用于逐帧对齐核对 |

## 2. 共同九类与三张映射表

共同九类定义沿用旧 SemanticSTF 九类（`pointcloud_lab/semanticstf.py` `COMMON`），顺序即 nuScenes 训练 ID 顺序：

| 共同类 | car | bicycle | motorcycle | truck | person | road | sidewalk | vegetation | terrain |
|---|---|---|---|---|---|---|---|---|---|
| nuScenes 训练 ID | 3 | 1 | 5 | 9 | 6 | 10 | 12 | 15 | 13 |
| SemanticSTF 原始 ID | 1 | 2 | 3 | 4 | 6 | 9 | 11 | 15 | 17 |

**源 16 类 → 目标原生 19 类**（按类名做语义对应，**不是官方跨库映射**，可在 `transfer.json#source_to_native19` 改）：

| 源类 | 目标原生类 | 说明 |
|---|---|---|
| car / bicycle / motorcycle / truck / pedestrian | car / bicycle / motorcycle / truck / person | 同名 |
| driveable_surface / sidewalk / vegetation / terrain | road / sidewalk / vegetation / terrain | 同名 |
| bus / construction_vehicle / trailer | other-vehicle | KITTI 体系里非卡车车辆都落在 other-vehicle |
| manmade | building | 人造结构 |
| barrier / traffic_cone / other_flat | **「其他」** | 目标库无对应类，不硬塞到 pole / other-ground |

**目标库真值映射**（两边都复用现成实现，不重写）：

- SemanticKITTI：raw → 原生 19 类走官方 learning map（`pointcloud_lab.semantic_kitti.LEARNING_MAP`），
  **运动点按 §9 合并**：raw 252→car、253→bicyclist、254→person、255→motorcyclist；raw 0/1/52/99 忽略。
- SemanticSTF：raw 1..19 → 原生 0..18，raw 0/20 忽略（`pointcloud_lab.semanticstf.train_labels`）；
  共同类用已核实的原始 ID 表 `RAW_TO_COMMON`，并在 `check_contract()` 中与「原生 19 类按类名反查」双向核对。
- 原生 19 类 → 共同九类：按类名（`metrics.NATIVE_TO_COMMON`），`other-vehicle/bicyclist/motorcyclist/parking/
  other-ground/building/fence/trunk/pole/traffic-sign` 不在共同类内。

## 3. 计分口径

1. **先全类预测再映射。** 模型先在全部 16 个源类上 `argmax`，然后把预测号映射到目标原生类与共同类；
   不把输出提前收窄到九类（`smoke.py` 用 barrier/manmade 断言这一点）。
2. **集合外记为「其他」并计漏检。** 映射表外的预测进混淆矩阵最后一列 `OTHER`：
   对该真值类计一次 FN，不摊到别的类当 FP。
3. **共同九类只在共同类真值点上计分。** 真值不在九类的点不进九类表（其上的预测也不产生九类 FP）。
4. **原生表**在该库全部原生有效标签点上计分。源类空间到不了的 8 个原生类
   （bicyclist/motorcyclist/parking/other-ground/fence/trunk/pole/traffic-sign）逐类标
   `reachable_from_source=false`，有真值时 IoU 必然 0——这是**源类空间缺类**，不是普通分类错误。
   因此原生 mIoU 有两个读数：`native_table`（含缺类，项目「有支持类取均值」口径）与
   `native_reachable_only`（缺类不进均值）。两者分开列，**不相减**。
5. **mIoU 分母** = 有真值支持的类（与 `pointcloud_lab.metrics.scores` 的项目口径一致）；
   `macc`、`oa` 同样只在支持类上取。逐类给 IoU / accuracy / TP / FP / FN / support / predicted。
6. **去掉道路的敏感性**：`common9_without_road` 只改均值集合（剩 8 类），不改任何逐类数字。
7. **距离分层**：传感器原始坐标欧氏距离 `[0,20)`、`[20,40)`、`[40,∞)` m（§10.3；历史 15/35 m 口径不混排）。
8. **保留点比例**：原始点 → 原生有效标签点 → 共同类真值点，三个分母都写进 `retention`。
9. **分组**：SemanticSTF 按 `val.txt` 的天气字段分组报告与样本量；雨组只有 16 帧，标注标准误更大，
   不与其它天气组并列排序。SemanticKITTI 没有分组维度（`groups.not_applicable`）。
10. **混淆矩阵**：逐帧累加整数矩阵，落盘 `confusions.npz`（整体 + 分层 + 分组），不保存逐点预测。

## 4. 强度量纲（逐库核实，已归一化的不再除 255）

| 库 | 列 | 规则 | 实测断言 | 来源 |
|---|---|---|---|---|
| SemanticKITTI | 第 4 列 | 已是 float 反射率 **[0,1]，直接使用，不再除 255** | 超出 [0,1] 立即报错，不就地缩放 | `pointcloud_lab/semantic_kitti.py:166`；`docs/research/autonomous_baseline_202612/08_ditr_audit_and_existing_expts.md:50`；`docs/research/sensor_heterogeneity_202611/05_DITR多数据集实现与局限分析.md:155` |
| SemanticSTF | 第 4 列 | 原始 **0–255，÷255** 到源域 [0,1] | >255 或「最大 ≤1（看起来已归一化）」都报错 | `pointcloud_lab/semanticstf.py:119`；`docs/research/sensor_heterogeneity_202611/09_多数据集适配规划.md`（intensity_divisor=255.0） |
| nuScenes（源域口径） | 第 4 列 | 源数据集自己 ÷255 | — | DITR `nuscenes.py`；`docs/PTV3_OFFICIAL_PARITY_AUDIT.md` |

除读取规则的断言外，`source_model.predict` 还会在**送入网络的第一帧**复核第 4 通道实测范围：
超出 [0,1] 或最大只有千分之几（说明又除了一次 255）都直接报错。实测 min/max 写进
`summary.json#protocol.intensity_channel_probe`。

## 5. 文件

```
experiments/datasets/cross_dataset_transfer/
├── README.md              # 本文件
├── configs/transfer.json  # 目标库、源权重与哈希、共同类表、强度规则、批量 1、seed 28024989、分层、三库表
├── paths.py               # paths.local.json 解析（复用已有键，缺键即退出）
├── kitti_target.py        # SK 08：原始点/标签/强度、原生 19↔共同 9、逐帧 image_2+标定+时间表核对
├── stf_target.py          # STF val：原始点/标签/强度、标定、共同 9、天气分组与帧数校验
├── source_model.py        # 源权重严格加载（缺键/多键/形状/哈希不符即报错）+ 纯点前向
├── metrics.py             # 共同 9 与原生 19 两套混淆矩阵、TP/FP/FN、OTHER、分层、保留比例
├── evaluate.py            # 主入口 --target --limit --out（另 --paths --config --gpu）
└── smoke.py               # 纯 CPU 自检（不读真实数据、不用 GPU、不 import pointcept）
```

`paths.local.json` 需要的键（复用项目已有键名，不新增别名）：

| 键 | 必需 | 用途 |
|---|---|---|
| `ditr_root` | 是 | DITR 源码（pointcept 从这里 import） |
| `config` | 是 | 源模型所在 DITR nuScenes 16 类配置：模型壳与**测试期变换的唯一来源** |
| `hf_cache` | 是 | DINOv2 权重缓存（只建结构、离线、不加载） |
| `t0_weight` | 是 | 源纯点权重（与 `experiments/fusion/frozen_student_correction/paths.py` 同键同产物） |
| `semantickitti_root` | 是 | SemanticKITTI 根 |
| `semantickitti_color_root` | 否 | `image_2` / `times.txt` 在单独颜色目录时给出 |
| `semanticstf_root` | 是 | SemanticSTF 根（`val/val.txt`、`val/velodyne`、`val/labels`、`calib`） |

## 6. 命令（服务器原文）

```bash
# 0) 语法检查与纯 CPU 自检（本机已跑）
python -m py_compile experiments/datasets/cross_dataset_transfer/{metrics,paths,kitti_target,stf_target,source_model,evaluate,smoke}.py
python experiments/datasets/cross_dataset_transfer/smoke.py

# 1) SemanticKITTI 序列 08 全部 4,071 帧
python experiments/datasets/cross_dataset_transfer/evaluate.py \
    --paths configs/paths.local.json \
    --target semantickitti --gpu 0 --out runs/xfer_sk08

# 2) SemanticSTF 验证集 250 帧
python experiments/datasets/cross_dataset_transfer/evaluate.py \
    --paths configs/paths.local.json \
    --target semanticstf --gpu 0 --out runs/xfer_stf_val

# 冒烟（真实前缀、输出 subset=true，不可当科研结论）
python experiments/datasets/cross_dataset_transfer/evaluate.py \
    --paths configs/paths.local.json \
    --target semanticstf --limit 4 --gpu 0 --out runs/xfer_stf_smoke
```

输出：`summary.json`（两套表 + 分层 + 分组 + 保留比例 + provenance + 三库表）、`confusions.npz`、
`status.json`；另在命令行打印每库/每组一行 mIoU。

## 7. 三库对照（同协议单次前向；**跨库不可相减**）

| 库 | 类空间 | 协议 | mIoU | 来源 |
|---|---|---|---|---|
| nuScenes-lidarseg val | 16 类 | 单次前向、原始点 | **78.17** | 复用回执，不重跑（`reproduction/ptv3/README.md`） |
| SemanticKITTI 08 | 原生 19 类 | 单次前向、原始点、每批 1 帧 | 待服务器评测填充 | 本目录 |
| SemanticSTF val | 原生 19 类 | 单次前向、原始点、每批 1 帧 | 待服务器评测填充 | 本目录 |

**三库类别空间不同（16 类 vs 原生 19 类，且原生 19 类里有 8 个源模型不可达），这些数字不能相减、
不能互相换算、不能当作同一把尺子上的高低。** 跨库比较只用各自的**共同九类表**。

## 8. 已验证 / 未验证

**已验证（本机 x86 + CPU，2026-12-15）**

- 7 个 `.py` 全部 `python -m py_compile` 通过。
- `smoke.py` 通过并逐项打印：映射表双向一致（协议 JSON / 代码表 / 两库类名 / STF raw ID）、
  共同类计分与「其他」漏检、手算混淆矩阵（IoU/mAcc/OA）、20/40 m 分层边界与保留比例、
  强度规则（SK 拒绝 0–255、STF 拒绝已归一化）、严格加载四类拒绝（缺键/多键/形状/哈希）、
  paths 缺键退出、SK 与 STF 的**假数据读取接线**（强度、raw→原生→共同类、image_2 尺寸、标定、天气分组、
  非完整序列/异常天气计数必须报错）、入口参数面。
- 这些只证明接线与口径，**不产生科研结论**。

**未验证（只能上服务器，不要拿本机自检代替）**

1. `pointcept`/DITR 壳的真实构建：`point_transformer_v3m1_image`、`SerializedUnpooling`、
   纯点前向 `Point/serialization/sparsify` 是否与该 DITR 版本一致（本机没装 pointcept，只按
   `frozen.py` 的既有做法接线）。
2. 源配置 `paths.config` 的测试期 `Collect.feat_keys` 实际键名（strength/color/intensity）、
   `test_cfg.voxelize/post_transform` 字段与 `in_channels=4` 是否与本代码假设一致（代码按配置动态读取，
   读不到就报错）。
3. `dataset[index]` 是否给出 `fragment_list` / `origin_segment` / `inverse`（沿用原项目评测入口的约定）。
4. 真实权重 SHA-256、真实数据（本机没有 SK/STF/nuScenes 数据与权重）、CUDA 前向数值、4,071 / 250 帧全量跑、
   耗时与显存。
5. 源模型在本协议下的真实成绩：表中 nuScenes 78.17 是**复用已有回执**，本次没有重跑。
6. 这点尤其注意：本方案的原生 19 类 mIoU 含 8 个源类空间不可达的类（有支持时必然为 0），
   与其它论文「原生 19 类」数字直接对比会偏低；跨库比较请用共同九类表与 `native_reachable_only`。

**缺失条件（已知，不猜）**

- STF 只用到官方 val 名单与标签；**STF 训练标签与原生训练配置未核实**——本方案不训练，所以不需要，
  但若以后要在 STF 上自训，必须先核实这两项。
- SK 的 `image_2`/`times.txt` 是否与 `velodyne`/`labels` 在同一个序列目录，本机无法核实；不在同一目录时
  必须显式给 `semantickitti_color_root`，否则 `Reader` 直接报缺图。
- 服务器上 `configs/paths.local.json` 是否存在、六个必需键是否就位，本机看不到（仓库里只有
  `configs/paths.server.example.json`）。
- 源权重哈希若与登记值不同，会**报错退出**；确认是同一权重的新副本后，改 `transfer.json#source.weight_sha256`
  再跑，不要跳过校验。
- §9 的相机覆盖率（SK 首帧 15.04%、STF 8.80%）本方案不重算，只引用
  `records/experiments/het_p2_sk_native_frame08_20261201/`、`records/experiments/het_d1_semanticstf_val_20261201/`。
- 未做场景级 bootstrap 区间、未做逐帧 CSV、未做 TTA：按 §10.1 只保留混淆矩阵与汇总。

## 9. 需要确认的口径选择（本次实现做的决定）

1. **源 16 类 → 原生 19 类映射**（`bus/construction_vehicle/trailer→other-vehicle`、`manmade→building`、
   `barrier/traffic_cone/other_flat→其他`）是按类名做的语义对应，不是官方映射；换映射会改原生表分数，
   协议里可改，改完需重跑。
2. **原生表给两个读数**（含缺类 / 只留可达类），因为「原生 19 类 mIoU」在本协议下必然被缺类拉低；
   两者都不与其它库相减。
3. **距离分层用 20/40 m**（§10.3 现行口径），不沿用历史 15/35 m。
