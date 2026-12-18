# 训练期图像教师 · 点对关系（image teacher relation）

## 研究问题与章节

**纯点部署时，训练期从冻结图像教师学到的「局部视觉相似关系」还能留下来吗？**
出处：`docs/EXPERIMENT_PROPOSALS.md` §7（训练看图、推理无图），判读见 §7「判断」与
`docs/RESEARCH_PLAN.md` §23.4；学生协议见 §2.1（纯点 PTv3 系列）与 §2.2（具体设置）。

四组共用 §2.1 的**完整 PTv3 原生点学生**（随机初始化）。推理期学生只有原生点网络：
「训练有图、部署无图」。本目录只实现该组，不改仓库其它文件、不启动训练。

## 四组对照

| 组 | 训练信号 | 训练量 | 角色 | 权重来源 |
|---|---|---:|---|---|
| `p0` | 仅原语义损失（CE + Lovász） | 复用，不重训 | 外部性能基线（不训练） | `reproduction/ptv3/README.md` 的自训 p0：`runs/continuous_r01/continuous_r01_window/jobs/PTV3-OFFICIAL-NUSCENES__train/model/model_best.pth`（训练期普通验证最佳 78.17，十次测试增强 80.62；两者不可混用） |
| `t1` | 同帧 2 m 邻点：同类 = 1，异类 = 0 | 新增 50 轮 | 控制「多一次前视监督 / 局部约束 / 标签平滑」 | 本目录 `train.py --method t1` |
| `t2` | 同帧同相机、相近深度**块循环置换**后的视觉关系 | 新增 50 轮 | 保留图像特征分布、破坏局部对应 | 本目录 `train.py --method t2` |
| `t3` | 原位置冻结视觉特征的余弦关系（**主比较 T3−T1**） | 新增 50 轮 | 局部视觉关系能否转入点学生 | 本目录 `train.py --method t3` |

并列比较：`T3−p0`（跨版本描述）、`T3−T2`、`T1−p0`。
`p0` 是历史官方复现的自训权重，与三组新学生的主干/增强/选模**并非严格同实现**，
所以 `T3−p0` 只作性能参照，正式消融是 `T3−T1`（同批点、同训练协议）。

## 协议逐项核对（出处 → 落地位置）

| 项 | 值 | 出处 | 落地位置 |
|---|---|---|---|
| 学生 | 官方 PTv3 base，纯点 4 通道 / 16 类，**随机初始化** | §2.1 初始化行 + §7 首段「用原 PTv3 … 从头训练」 | `setup.build_point_model`、`train.py`（`set_seed` 后先建数据集再建模型，三组顺序相同） |
| batch / 轮数 / seed | 单卡全局 **12** / **50 轮** / **28024989** | §2.1 表格 + §7 首段 | `configs/teacher_50ep.json` + `train.py` |
| 优化器 / 调度 | AdamW wd 0.005；峰值 0.002、block 组 0.0002；OneCycleLR 50 轮余弦，`pct_start=0.04`、`div=10`、`final_div=100`，仅成功更新步进 | §2.2「优化」 | `setup.build_optimizer` / `build_scheduler` + `train.apply_optimizer_step` |
| 主损失 | CE + Lovász（各 1，上游 `model.criteria`，缺失即报错） | §2.2「损失」+ §7「总损失 = 原语义目标 + 0.1×关系损失」 | `model.main_loss` |
| 关系损失 | 学生 **64 维**解码特征余弦；两侧温度 **0.1**；`KL(目标‖学生)` 逐锚点 → 同块平均 → 有效（帧,块）平均；权重 **0.1**；空集合只用语义损失 | §7「构造的损失段」（温度/权重为 §7 给出的值） | `model.relation_loss` / `training_output` |
| 关系目标 | T1 同类 1 / 异类 0；T2 同帧同相机相近深度块循环置换后的视觉余弦；T3 原位置视觉余弦 | §7 表格 + 「构造」段 | `model._target_blocks` / `_teacher_cosine` / `pairs.build` |
| 候选集合 | T1/T2/T3 **逐点相同**；只有锚点用哪个块号查目标不同 | §7「构造」段（"三组候选集合相同"要求） | `model.relation_pairs`（唯一来源）+ `smoke` 检查 8 |
| 构造 | 前视原投影 + §5.1 的 3×3 深度筛选（`0.30 m + 0.01·z`）；块中位深度每 **5 m** 分档；在**采样后原始三维坐标**同帧 2 m 内找其他块最近点，每块一个、最多 **8** 个、少于两个候选不计；Mix3D **前**确定点对；索引抗 Mix3D | §7「构造」段 + §5.1 遮挡评价边界 | `reader.py`（投影/筛选）、`pairs.py`（分档/置换/点对）、`pipeline.PairedDataset`（采样后、collate 前）、`model.point_keys`（slot 键） |
| 教师 | 只 **CAM_FRONT**、378×672、冻结 DINOv2-L/14 **末层 patch token**（27×48=1296，去特殊 token）、按预训练归一化、特征**不落盘** | §7 首段 + 表格 | `teacher.BlockTeacher`、`setup.set_pretraining_normalization` |
| 教师开销 | 训练步内对当前 batch 前视图像做一次冻结前向；T1 不读图像像素 | §7 首段「辅助侧只使用前视原图」+ 条目 6 | `model.training_output`（仅 T2/T3）、`setup.configure_data`（T1 训练集 `with_images=False`） |
| 图像增强 | 辅助侧**不用**图像增强（DITR 继承的 `ImageColorJitter` 与水平翻转在数据侧关闭，只留 `ImageResize` + 归一化），实际生效值写进回执 | §7 首段「图像归一化按预训练配置，不用图像增强」 | `setup.configure_auxiliary_image` |
| 点增强 | 绕 z 轴 ±π p=0.5、缩放 0.9–1.1、翻转 p=0.5、抖动 σ=0.005/截断 0.02、5 cm 网格采样、Mix3D p=0.8 | §2.2「点增强」 | 上游配置原样保留，`setup.audit_augmentation` 只登记实际值 |
| 验证 / 选模 | 每轮**普通验证**（6019 帧、单增强、批量 1、原点号回填、纯点）全场 mIoU 最高，同分取较早轮 | §2.1 选模行 + §2.2「验证」+ §10.1 | `evaluate.validation_miou` + `train.record_epoch` |
| 主评测 | 单次原始点全场 mIoU（6019 帧、批量 1、原点号回填、恒等变换、seed 28024989） | §2.2「验证」+ §10.1 | `evaluate.py` |
| 推理只读点 | 数据集 `with_images=False`，不加载视觉编码器；分区在预测之后按原点号附加 | §7 首段「推理、普通验证、终评时模型只读点」 | `setup.configure_data`（验证/终评纯点）、`evaluate.py` |

## 代码分工

| 文件 | 职责 |
|---|---|
| `configs/teacher_50ep.json` | 协议唯一真值：轮数/批量/种子/优化器/损失/配对/教师/图像口径/判读与出处 |
| `paths.py` | `paths.local.json` 解析 + 离线环境 + `sys.path`/`chdir`（`ptv3_config`、`teacher_hf_cache`） |
| `reader.py` | 包装 `dataset.get_data`：**未增强**坐标 + 原标定 → 前视 z/像素/块号 → `lab_*` 字段；3×3 像素遮挡近似与丢弃率统计 |
| `keys.py` | 把 `lab_` 键登记进 `GridSample`/`Collect`；核对图像链路仍在 |
| `pairs.py` | 5 m 深度分档 + T2 循环置换表 + 锚点→候选块最近点（原始坐标、2 m、≤8 块、帧内、单块档三组共同排除） |
| `teacher.py` | 冻结 DINOv2-L/14 前向 → `(S,1296,1024)` 逐块 L2 归一化；恒 eval、`requires_grad=False` 断言、特征不落盘 |
| `model.py` | 纯点学生前向（64 维解码特征）+ `relation_pairs`（三组逐点点对）+ 关系损失（温度 0.1、KL、0.1 权重、`searchsorted` 映射） |
| `pipeline.py` | RNG 隔离三件套、按 (epoch,index) 派生增强、点对构造、collate 守卫、DataLoader |
| `setup.py` | 双配置装配 + **数据侧图像口径**（关图像增强 / 预训练归一化 / T1 与验证纯点）+ 优化器/OneCycleLR/AMP + 增强登记 |
| `record.py` | 逐轮字段口径（各损失、有效锚点、目标熵、每类曝光）与终态 summary |
| `checkpoint.py` | `model_resume.pth`（正常完成删除）+ `model_best.pth`（原子写） |
| `train.py` / `evaluate.py` | 真实训练 / 评测入口（本机只做 `py_compile` 与纯 CPU 自检） |
| `smoke.py` | 纯 CPU 自检：常量、映射、置换、点对、KL、图像口径、教师口径。**不产科研结论** |
| `run.sh` | 训练/续训/评测/p0 补评/自检入口 |

**为什么两份配置分别 parse（刻意分工）**：§7 的学生是官方 PTv3 原生点网络，模型必须取
`semseg-pt-v3m1-0-base.py` 的真值；教师要从 `image` 拿前视图，训练数据必须取 DITR 图像
配置的真实变换链。`setup.load_configs` 分别 parse，**不做配置继承、不拼接**（AGENTS §6）。

## 数据对齐与图像口径

1. `reader.FrameReader` 包装 `dataset.get_data`（在 `transform` **之前**被调用），用原始
   `coord` + `info["cams"]` 的原标定算前视深度、目标分辨率 378×672 像素、块号（`v*48+u`，
   patch 14），并把 `lab_raw_index`、`lab_block`、`lab_visible`、`lab_depth`、
   `lab_origin_xyz`（**未增强**坐标）挂在同一个数据字典上；
2. `keys.py` 把这些点级键登记进 `GridSample` 与 `Collect` 的 `keys`，点被怎么采样，字段
   就跟着怎么被采样；
3. 深度筛选（§5.1）：正深度、有限、在图内 → 目标分辨率 3×3 像素最小原始深度为参考，
   超出 `0.30 + 0.01·z` 按遮挡剔除；丢弃率按 0–20 / 20–40 / ≥40 m 分档写进回执；
4. **点对在 Mix3D 之前建**（`pipeline.PairedDataset`，网格采样之后、collate 之前），
   用 `lab_origin_xyz` 找同帧 2 m 内其它块的点，距离与旋转/缩放无关。

**图像侧三条口径**（`setup.configure_data`）：

| 组 | 训练集图像 | 验证/终评 |
|---|---|---|
| `p0`（只评测） | 不读（`with_images=False`，剔除 `Image*` 与 `image*` 键） | 纯点 |
| `t1` | 不读（同上，§7「T1 不读图像像素」） | 纯点 |
| `t2` / `t3` | 只读前视图，**无任何图像增强**：只留 `ImageResize`(378×672) + `ImageNormalize`(预训练口径) | 纯点 |

**为什么必须关掉图像增强**：DITR 图像配置的训练链继承 `ImageColorJitter`（亮度/对比度 0.4、
饱和度 0.2、色调 0.1）与水平翻转。我们的块号来自**未翻转**的原始投影，水平翻转会把图像
与块号错位；§7 首段也要求辅助侧不用图像增强。`setup.configure_auxiliary_image` 在数据侧
删除这些步骤并记录「删除清单 + 实际生效的归一化 mean/std」，写进
`first_step.json.image_aux` / `summary.json.image_aux`。

**为什么归一化要显式固定**：§7 要求「图像归一化按预训练配置」。`setup.set_pretraining_normalization`
把上游 `ImageNormalize` 的 mean/std 固定为 DINOv2/ImageNet 口径（255 尺度
`[123.675,116.28,103.53]/[58.395,57.12,57.375]`，若配置是 0–1 尺度则自动 /255），
教师内部不再二次归一化，并在回执里写明改前值与是否被改写。

## raw index + slot：索引为什么抗 Mix3D

数据集侧只保存**帧内原始点号**（`lab_raw_index`）与块号，**不保存采样后行号**。训练侧：

```
sizes  = diff(offset)                       # 每帧槽位的点数
slot   = repeat_interleave(arange(#slot), sizes)      # 每个点属于哪个槽位
key    = slot * 2**32 + raw_index           # 64 位键，整批唯一
rows   = order[searchsorted(sorted(key), query_key)]  # 候选原始点号 → 批内行号
```

Mix3D 把 batch 与自身的一个排列拼起来，同一帧出现两个槽位、行号整体平移；但 `slot`
跟着变、`raw_index` 不变，所以「锚点 → 候选」的键始终指向**同一帧的同一批内行**。
`train.py` 首步检查映射覆盖率（应 = 1.000），不达标直接报错。

## 与最新方案（2026-12-14 改写版）的差异与修正记录

| 项 | 旧实现（首版提交 86b7c57） | 现实现 | 依据 |
|---|---|---|---|
| 章节引用 | 全篇按 §3 / §3.1–3.3 | 全部改为 §7 + §2.1/§2.2 + §5.1 + §10.1 | 方案改写 |
| 对照组命名 | `t0` | `p0`（`evaluate.py --method p0`、`run.sh eval-p0`） | §2.1「对照 P0」、§7「P0 只用原语义损失」 |
| 图像增强 | 继承 DITR 的 `ImageColorJitter` + 水平翻转（与块号可能错位） | 数据侧删除，只留 `ImageResize`+`ImageNormalize`；删除清单与生效值写回执 | §7「不用图像增强」 |
| 图像归一化 | 直接沿用上游 `ImageNormalize`，不核对是否预训练口径 | 显式固定为 DINOv2/ImageNet 口径并记录改前/改后 | §7「图像归一化按预训练配置」 |
| T1 / 验证 / 终评读图 | 图像随批读入（T1 只是不搬上 GPU） | T1 训练集与验证/终评一律 `with_images=False`（不读图像像素） | §7「T1 不读图像像素」「推理、普通验证、终评只读点」 |
| 教师解冻风险 | 只 `eval()` + `requires_grad_(False)` | 另把 `train()` 覆盖为恒 eval；断言 tokens=1296、通道=1024、输入浮点（未归一化即报错） | §7 表格「冻结 DINOv2-L」 |
| 每类曝光 | 未记录 | 逐轮写 `class_exposure` / `anchor_class_exposure`（16 类累计） | §7「记录…每类曝光」 |
| 锚点/候选统计 | 只有 anchors / anchor_ratio / candidates_mean / mapping_coverage | 另加 `pairs`、`eligible_ratio`、`singleton_bin_points`（单块档被排除的点数） | §7「构造」段 |
| 候选块号兜底 | `block_ids.clamp(min=0)` 静默兜底 | `relation_pairs` 断言锚点/候选块号有效，无效直接报错 | §7「三组候选集合相同」 |
| 三组候选集合 | 只能靠 `pairs.build` 一处构造，无断言 | `relation_pairs` 是三组唯一来源，并新增 smoke 断言逐点相同 | 同上 |
| 逐轮字段口径 | 写在 `train.py` 里 | 集中到 `record.py`（字段与 §7 记录项对照） | 交付要求 |

**无冲突项**：学生结构/batch/轮数/seed/优化器/调度/主损失/温度 0.1/关系权重 0.1/5 m 分档/
2 m/≤8 块/<2 块不计/Mix3D 前建点对/单块深度档三组共同排除，旧实现与最新原文一致。

**配置文件名**：首版提交时即名为 `configs/teacher_50ep.json`（git `86b7c57`），
**没有旧配置文件名需要改名或存档**；若其它分支另有旧名，本目录不再使用。

## 需要服务器核对的项

| 编号 | 待核对 | 现在怎么处理 | 核对方法 |
|---|---|---|---|
| A | `GridSample` / `Collect` 是否透传自定义点级键，`point_collate_fn` 是否按**点**拼接 | `keys.register` 只登记「此刻已存在的键」；`pipeline.finalize_sample` 检查长度；`pipeline.check_collated` 检查拼接后等长；不满足直接报错（信息带「待核对项 A」） | 首步 `first_step.json.lab_keys` |
| B | Mix3D 语义：`offset` 是否为拼接后每槽位点数前缀和；`image` 是否随 Mix3D 变成 2B 槽 | 用 `offset` 推槽位；`model.training_output` 断言教师槽位数 == `len(offset)` | 首步 `first_step.json.slots` / `image_shape` |
| C | 上游 `Image*` 变换的键名与顺序（`ImageResize` 是否为 378×672；`ImageNormalize` 是否在 `ImageResize` 之后） | `setup.configure_auxiliary_image` 直接核对并报错；教师断言输入恰为 378×672 | 首步 `image_shape`；`image_aux.kept` |
| D | 批内 `image` 布局是否为 `[S,V,3,H,W]`、`CAM_FRONT` 在第几路 | `reader.camera_slot` 用索引 `cams` 的键顺序定位并校验全库一致 | 首步 `front_camera_slot` |
| E | `offset` 是否就是「每帧点数前缀和」 | `model.frame_slots` 用 `diff(prepend=0)`；覆盖率必须 = 1.000 | 首步 `mapping_coverage` |
| F | `vit_large_patch14_reg4_dinov2` 是否给出 `(S,1296,1024)` | `teacher.py` 四条提取路径依次尝试，形状不符即报错 | 首步 `teacher` 段 + 训练日志 |
| G | 上游 `ImageNormalize` 的 mean/std 是否就是预训练口径 | `setup.set_pretraining_normalization` 固定并记录 `original` / `effective` / `changed` | 首步 `image_aux.normalization` |
| H | PTv3 base 是否自带 `criteria`（CE + Lovász） | 优先 `model.criteria`，否则从配置构建；都没有就报错 | `summary.json.criteria` |
| I | `image_native_hw`（CAM_FRONT 原图 900×1600）与训练时实际形状 | 训练优先用原始图像形状；评测分区用配置登记值 | 首步丢弃率与投影覆盖 |
| J | p0 权重与本学生 `state_dict` 是否严格同名同形 | `evaluate.py --method p0` 严格加载；失败即报错，不静默跳过 | 评测启动日志 |
| K | T2/T3 与 T1 的点侧增强是否**逐字节相同**（T1 不读图，T2/T3 读前视图；图像侧已无随机增强） | 三组都按 `sample_seed(seed, epoch, index)` 隔离随机流；图像侧留下的 `ImageResize/ImageNormalize` 不消耗随机数 | 首步在同一 (epoch,index) 上比对 `coord/segment/offset` 是否一致 |

其它实现口径（不是待核对项）：

- **T2 置换作用在两侧块特征上**（锚点块与候选块都用置换后的块号查教师向量），这样
  「图像块特征表被置换」与「关系目标按置换后的表计算」是同一件事；点位置、邻域、标签不变。
- **只有一个块的深度档**内的点在三组里**都不使用**：锚点与候选都只从「可用点集合」
  （可见 & 块号有效 & 标签有效 & 所在档至少两块）里出，所以 T2 的置换块号对候选一定有定义。
- 候选块用 cKDTree 最近 `probe_neighbors=128` 个点聚合「每块最近一点、至多 8 块」：
  2 m 内候选远多于 128 时可能少于 8 块（`max_blocks` 是上界），每块取的仍是半径内最近一点。
- 锚点与候选都要求「可见 + 块号有效 + 标签有效 + 所在档至少两块」：原文只说「其他块最近点」，
  这里额外要求候选可见/有标签，是为了 T1 的 0/1 目标有定义且三组集合严格相同（已记录）。
- 锥外分区只用几何视锥（正深度 + 在图内）定义，不做遮挡近似；`front_visible_filtered`
  单列「通过深度筛选」的子集。

## 本机已验证 / 未验证

**已验证（本机、纯 CPU）**

- `python -m py_compile` 全部 13 个 `.py` 通过；配置 JSON 可解析；
- `python experiments/image/teacher_relation/smoke.py` **10 项全通过**：
  1) 网格 27×48 / patch 14 / token 1296 / 特征 64 维 / 温度 0.1 / 权重 0.1 / block 比率 0.1；
  2) 深度分档 + 置换：只在同档内、双射、无不动点、单块档不参与、同种子可复现；
  3) 点对构建与逐锚点暴力实现**逐项一致**（2 m 闭区间、距离+原点号排序、≤8 块、<2 块丢弃）；
  4) Mix3D 拼接（槽位 `[s0,s1,s1,s0]`）后 64 位键唯一、候选命中率 **1.000**、
     取回特征等于按槽位直接算的特征，并演示「用采样后行号」会串到另一帧；
  5) 关系损失与独立暴力实现的 KL 一致（t1/t2/t3，回执打印 KL/锚点/配对/熵/候选均值）、
     温度确实影响、空候选集合关系项恰为 0 且可反传、3:1 分组验证「同块均值→组均值」、
     T2 目标随置换块号改变、每类曝光字段齐备、非 64 维解码特征直接报错；
  6) 模拟「增强 + 5 cm 网格下采样」后 `finalize_sample`：`lab_origin_xyz` 仍是未增强坐标、
     `lab_` 字段随采样索引同步保留、候选只引用保留下来的点、拼批后覆盖率 **1.000**；
  7) collate 守卫能挡住「按样本堆叠」；
  8) **三组候选集合逐点相同**（锚点行号/候选行号/掩码全等）、T2 点级置换无不动点、
     单块深度档的点在三组里既不做锚点也不做候选；
  9) 辅助侧图像口径：`ImageColorJitter`/水平翻转被删除、只留 `ImageResize`+`ImageNormalize`、
     归一化固定为预训练值并写回上游变换、T1 训练集与验证链路剔除全部 `Image*`/`image*`；
  10) 教师口径（1296 token / 1024 通道 / 冻结 / 特征不落盘 / 只 CAM_FRONT）。
- 训练/评测入口契约：真实数据集与真实模型（无 mock 分支）、不主动退出、评测不回落到合成批、
  评测严格读 `model_best.pth`。

**未验证（需服务器）**：真实 nuScenes/DITR 数据读取与 `lab_` 键透传（A）、Mix3D 槽位与
`image` 同步（B）、上游 `Image*` 变换顺序（C）、相机顺序（D）、DINOv2-L 本地缓存加载与
token 形状（F）、`ImageNormalize` 实际参数（G）、CE+Lovász 的 `criteria` 来源（H）、
三组点侧增强逐字节一致（K）、AMP/FlashAttention 数值行为、50 轮训练、6019 帧评测、
三组 mIoU 差异与分层指标。

## 判读规则（§7「判断」+ §23.4）

1. **主比较 `T3−T1`**：只有视觉关系超过同一批点的标签关系，才说明图像带来了类别标签之外的
   局部信息。
2. **`T3` 只赢 `T2`**：说明错位/匹配错误本身可能有害，不能把视觉教师的收益当成「有图就好」。
3. **`T1` 与 `T3` 接近**：优先保留成本更低的类别关系（不读图像、不跑教师）。
4. **`T3−p0`**：p0 是历史复现权重，主干/增强/选模无法完全对齐，只按跨版本描述，不当严格消融。
5. **锥外（固定前视不可见区）有收益**，才有证据讨论训练知识跨覆盖区迁移；只在锥内就据实写。
6. 同时看**有效锚点比例、目标熵与每类曝光**：若差异主要伴随目标熵/曝光差，下一步先对齐这些
   量，不能把差额都解释成视觉语义。
7. 单种子单次训练：不编造场景区间；分层结果按探索性处理（§10.2）。

## 预算（§7 量级）

§7 首段给每个新学生 **18.47 纯点等效卡时**，三组 150 轮约 **55.4 卡时**，另加 T2/T3
共 100 轮的前视教师前向
（DINOv2-L/14 在 378×672、bf16、每步 24 张前视图量级 ≈ 0.1 s/步，首轮实测后据实更新）；
逐轮 6019 帧纯点验证另计（每组 50 次全场验证，`with_images=False` 后不读图像 I/O）；
三份新权重单次终评约 **2.6 卡时**，若缺 p0 同口径结果再加约 0.9。十 TTA 留给入选方法。

## 运行命令（服务器，手动执行）

```bash
# 0) 自检（纯 CPU，无需 GPU/nuScenes/DITR）
./experiments/image/teacher_relation/run.sh smoke

# 1) 三组训练（两张卡各跑一组；p0 复用权重不训练）
./experiments/image/teacher_relation/run.sh train t3 runs/teacher_relation/t3 0
./experiments/image/teacher_relation/run.sh train t1 runs/teacher_relation/t1 1
./experiments/image/teacher_relation/run.sh train t2 runs/teacher_relation/t2 0

# 2) 三条评测（读各自 <out>/model/model_best.pth；彼此无依赖）
./experiments/image/teacher_relation/run.sh eval runs/teacher_relation/t3 0
./experiments/image/teacher_relation/run.sh eval runs/teacher_relation/t1 1
./experiments/image/teacher_relation/run.sh eval runs/teacher_relation/t2 0

# 3) 若缺 p0 同口径单次原始点结果，用同一评测器补一次（显式 --method p0）
./experiments/image/teacher_relation/run.sh eval-p0 \
  runs/continuous_r01/continuous_r01_window/jobs/PTV3-OFFICIAL-NUSCENES__train/model/model_best.pth \
  runs/teacher_relation/p0_eval 1

# 4) 续训 / 短跑核对（仍是 50 轮调度，只训练 2 轮后正常收尾）
./experiments/image/teacher_relation/run.sh resume t3 runs/teacher_relation/t3 0
python experiments/image/teacher_relation/train.py --paths configs/paths.local.json \
  --config experiments/image/teacher_relation/configs/teacher_50ep.json \
  --method t1 --gpu 1 --out runs/teacher_relation/t1_dry --epochs 2
```

`paths.local.json` 新增键（相对既有键）：

```json
{
  "ptv3_config": "/home/jovyan/zzx/pointcloud_repro/DITR/configs/nuscenes/semseg-pt-v3m1-0-base.py",
  "teacher_hf_cache": "/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache"
}
```

**本组不涉及 PCA**；三组训练与三次评测分别独立，无计算依赖。

## 产物

训练目录 `<out>/`：`model/model_best.pth`（验证最佳，评测读取）、`model/model_resume.pth`
（覆盖式断点，**正常完成后自动删除**）、`metrics.jsonl`（逐轮：`mean_train_loss` /
`main_loss` / `relation_loss` / `relation_weighted` / `anchors` / `pairs` / `anchor_ratio` /
`eligible_ratio` / `candidates_mean` / `mapping_coverage` / `target_entropy` /
`class_exposure` / `anchor_class_exposure` / `learning_rates` / `train_seconds` / 验证指标 /
`discard_rates`）、`trajectory.jsonl`、`train.log`、`config_data.py` + `config_ptv3.py`
（两份上游配置快照）、`first_step.json`（首步核对：批形状、Mix3D 槽位数、`lab_` 形状、
映射覆盖率、教师口径、**图像口径 `image_aux`**、增强登记）、`summary.json`（best_epoch /
best_validation / 初始化 / 参数 / 丢弃率 / 教师 / 图像口径）、`status.json`。

评测目录 `<out>/eval/`：`summary.json`（全场 mIoU/mAcc/OA、逐类 IoU、`strata`：
`dist_0_20` / `dist_20_40` / `dist_40_plus` / `front_in_frustum` / `front_out_of_frustum` /
`front_visible_filtered` / `boundary` / `interior` / 密度分档、`image_aux`）、
`eval_data_config.py`、`eval_ptv3_config.py`、`status.json`。
