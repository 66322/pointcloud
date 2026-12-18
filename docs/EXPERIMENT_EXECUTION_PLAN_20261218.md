# 2026-12-18 实验调整与服务器执行计划

数据与决策的轻量记录原件：[`records/analyses/experiment_adjustment_20261218.md`](../records/analyses/experiment_adjustment_20261218.md)。

本计划根据数据分支 `origin/exp-december-full-observation-20261218`（commit
`43c20ee`）、当前运行代码 `2449f4075367e06851934cefa8dcab0eace1a37b` 以及本仓库已有
历史回执制定。它是下一轮执行入口；旧队列中的 `running`、短训成绩和阻塞项不自动视为新任务授权。

## 1. 这次数据改变了什么

| 方向 | 观察 | 研究判断 | 执行调整 |
|---|---|---|---|
| D0 / F0 | 50 轮同协议下 D0 最佳验证 mIoU 82.1094（epoch 42），F0 `masked_max_valid_rows` 81.6657（epoch 43），差 −0.4438 pp；F0 有 11/50 轮高于 D0，bootstrap 区间 `[-1.061,+0.362]` pp | 不能淘汰 F0；当前组同时改变池化、注入和梯度/BN 路径，差值不可归因 | 保留 D0/F0；补齐严格 2×2 的 `original`、`masked_max_all_rows`、`valid_rows`、`masked_max_valid_rows`；所有组完整 50 轮，统一终评 |
| 视觉有效性 | F0 只检查 `image_mask` 与有限坐标；越界点可能被 `grid_sample(padding_mode="border")` 当作有效 | 机制证据可能偏乐观 | 真实安装路径增加 image/patch 特征图边界检查；缺少边界元数据直接失败 |
| RGB | 原块基线失败于 timm 离线模型名/缓存不匹配（`vit_large_patch14_dinov2` 的 `LocalEntryNotFoundError`），不是方法负结果 | RGB 方向尚未获得有效训练证据 | 统一使用 DITR 实际缓存可构建的 `vit_large_patch14_reg4_dinov2`；训练前先跑 `preflight.py` |
| 几何 | yaw clean 接受率约 8.89%，always 修正干净误修约 60.01%；translation 只在近距受益；timesync `cameras_compensated=0`、`previous_pose` 缺失 36,114 | yaw 是压力测试，translation 不能全局修正，timesync 尚未形成有效实验 | 加拒识/越界/距离/相机分层；translation 改为距离门控与 fallback；先修 timesync 数据链 |
| 多相机 | `angle_depth` 平均 cosine 0.8835、深度支持率 0.9995，优于 `last_valid`/`center` | 目前只证明几何视角选择，不证明语义下游收益 | 保留；补语义一致性和下游点云收益 |

训练期普通验证只作选模与过程记录。D0/F0 现有回执停在 `Totally 6019 x 1 samples in val set.`，没有统一 clean/only_front/none 的正式终评，因此不能写成正式终评成绩。

## 2. 各方案的科研审计与取舍

评级含义：高/中/低是当前证据状态，不是方法潜力的最终排名。完整周期前不以一次短训结果取消重要方向。

| 方案 | 研究价值 | 证据强度 | 数学合理性 | 可辨识性 | 当前实现正确性 | 资源代价 | 主要失败原因 | 决定 |
|---|---|---|---|---|---|---|---|---|
| P0/P0′ 纯点基线 | 高：给 E/U/F 的独立下界 | 高（PTv3 50 轮已有锚点；P0′需统一训练器） | 高 | 中（旧/新协议需分账） | 高，需正式原始点选模 | 中 | 上游依赖、原始点回填和选模口径 | 保留，先完成 P0′ |
| E 局部/全局编码器 | 高：直接回答点云层级与上下文问题 | 中，历史短训仅作线索 | 高 | 中；需只换浅层/只加区域摘要 | 可运行，但等容量对照不足 | 中 | 容量、池化、解码同时变化 | 修改后保留 |
| U 父子解码细节恢复 | 高：回答解码器是否保留细节 | 中 | 高 | 低→中；需同容量非中心化对照 | 可运行，真实完整回执不足 | 中 | 解码器参数量/skip 路径混淆 | 修改后保留 |
| RGB 原块基线 | 高：独立测量冻结视觉表征在稀疏投影监督上的能力 | 当前为零（原训练被离线模型名阻断） | 高 | 高（同一投影点集） | 修复前阻断，修复后可运行 | 高，50 轮 | HF cache、timm 名称、投影标签覆盖 | 优先保留 |
| RGB 多层等容量 | 中高：区分空间先验/中间层信息与末层 | 文献中等；无本项目有效全周期 | 中高 | 高，前提是同层槽/容量/初始化一致 | 已有入口，仍需真实 hook 核验 | 高 | 中间层 hook、token 顺序、有效容量 | RGB 底座后完整训练 |
| RGB 分频/块内 RGB | 中高：可研究频带与 patch 内混类 | EVP/FreqFusion/HWD/FDConv 只提供候选机制；没有“编码前优于编码后/解码后”的直接证据 | 条件性 | 当前低，算子/分辨率/梯度路径混杂 | 部分实现，配对不足 | 高 | 频率定义混淆、容量/分辨率差异、伪边缘 | 修正配对后再做 |
| RGB 退化/一致性 | 中高：验证外观退化下的稳定性 | 仅有短训线索 | 高 | 高（clean/blur/consistency 可成对） | 入口可运行，需独立消融 | 高 | 一致性损失与增强同时改变、正常输入受损 | 完整周期保留 |
| F0 无效视觉隔离 | 高：直接定位无效视觉污染位置 | 中：50 轮组合结果，但非单因素 | 高（修正后） | 修正前低，严格 2×2 后高 | 原实现存在越界检查和原路径问题；本次已修 | 高，4 组约 100 H800 卡时量级 | 上游池化/反池化契约、AMP、边界、BN | 优先完整训练 |
| F 纯点预测+可见点修正 | 高：分开点头基线与视觉残差 | 中，短训显示方向线索 | 高 | 中；需同协议纯点参照与冻结/联合两组 | 入口可运行；点头与修正损失需独立记录 | 高 | 视觉信息已泄漏到点特征、修正头退化 | F0/P0′ 后保留 |
| 几何 yaw | 中：对应压力测试与拒识问题 | 中 | 高 | 高（扰动已固定） | 可运行 | 低 | clean 误修、越界、距离偏差 | 保留，加入拒识 |
| 几何 translation | 中 | 中低：距离分层相反 | 高 | 中 | 可运行 | 低 | 全局平移在中远距恶化 | 改为门控/fallback |
| 几何 visibility | 中：几何遮挡代理 | 中低，非真实遮挡真值 | 中高 | 低→中 | 可运行 | 低 | 判据与统计自相关、稀疏深度空洞 | 作为代理，补真值/边界 |
| 几何 timesync | 高潜力但依赖数据链 | 当前无效（所有点 unclassified） | 高 | 低 | 当前不可判定 | 中 | previous pose/info/tracking 缺失 | 暂停，先修数据链 |
| 多相机视角选择 | 中高 | 中：angle_depth 几何指标明确 | 高 | 中 | 几何部分正确，下游收益缺失 | 低中 | 语义不一致、深度支持率过于宽松 | 补语义与下游评测 |
| 学习式对应 | 高：对应误差直接影响跨模态融合 | 中低，尚未完成匹配修复后的成对全周期 | 中高 | 中；local 还混入拒识机制 | 入口存在，完整回执不足 | 高 | 真实姿态/特征缓存、拒识与目标耦合 | 保留，匹配修复后整组运行 |

## 3. 执行阶段

### 阶段 A：零训练门禁

1. 拉取 `codex` 分支后确认提交 SHA、Python/PyTorch/timm/Pointcept 版本。
2. 运行 F0 CPU 自检和 RGB 离线模型预检。
3. 运行 RGB 标签覆盖审计；若训练/验证信息键、相机标定或 16 类覆盖不符，停止该线并保留报告。
4. 检查 D0/F0 中断回执，统一记录 `model_best.pth` 是否存在；无权重只登记为 interrupted，不补写成绩。

### 阶段 B：最小完整基线

| 任务 | 周期 | 直接对照 | 主要产物 |
|---|---:|---|---|
| P0′ | 50 轮 | P0′ 同训练器 | `model_best.pth`、原始点/代表点双轨终评 |
| RGB 原块 | 50 轮 | RGB 原块自身固定协议 | 稀疏 mIoU、逐类/场景/覆盖、编码器指纹 |
| D0 | 50 轮 | 作者协议 | clean/only_front/none 单次恒等终评，另列 TTA |
| F0 `original` | 50 轮 | D0 同协议 | 同上 + 逐层有效/投影/残差统计 |
| F0 `valid_rows` | 50 轮 | F0 `original` | 只改变注入有效行 |
| F0 `masked_max_all_rows` | 50 轮 | F0 `original` | 只改变池化归约 |
| F0 `masked_max_valid_rows` | 50 轮 | 两个单变量组 | 池化×注入交互 |

同组必须保持相同数据、初始化、batch、seed、epoch、优化器、调度、增强、选模、GPU 布局和终评。F0 历史 `masked_max`（全行投影后无效置零）保留为历史机制，不混入严格 2×2 主效应结论。

### 阶段 C：机制对照

只有阶段 B 的 RGB 原块、P0′、D0/F0 完成并有可用权重后，才执行：

- RGB：`multilayer_equal_capacity` → `semantic_detail` → `intra_patch_rgb` → `intra_patch_shuffled`；另补同层同槽无分频对照。频率研究分别标注像素级、Patch Token、特征空间和几何边界，不把它们合并为“频率”。
- 点云：E 的浅层替换/区域摘要、U 的同容量非中心化对照、F 的同协议纯点头参照。
- 退化：clean / blur / blur+consistency 分开完整训练和未见退化终评；去模糊结构、增强和一致性损失分别消融。

### 阶段 D：几何与对应

- yaw：报告接受率、拒识率、越界率、平均/95 分位像素误差，并按距离、相机和边界分层。
- translation：比较全局修正、距离门控、置信度拒识和投影 fallback；不采用统一全局平移。
- visibility：明确“几何可见性代理”，加入真实物体边界、稀疏深度空洞和遮挡分层。
- timesync：先修 `previous_pose` 链、info token、位姿和 tracking 计数，再运行正负时差成对实验。
- multicam：在 `angle_depth`/`last_valid`/`center` 后接固定点云下游，报告语义一致性与分割收益。

### 暂缓

大规模论文复现队列、教师学生扩展、跨数据集扩展、尚未完成算子/容量/分辨率配对的复杂频率组合。暂缓不等于否定，待阶段 B 结果和资源实测后恢复。

## 4. 服务器执行命令

以下命令只创建运行目录和记录，不覆盖旧目录。`PROJECT` 是服务器上仓库绝对路径，`PATHS` 是服务器本地路径文件；不要把 `paths.local.json` 或权重提交回 Git。

```bash
cd "$PROJECT/full_training"
git fetch origin
git checkout codex
git pull --ff-only origin codex

# A0：自检和 RGB 离线权重门禁
python experiments/fusion/invalid_visual_isolation/train.py --self-check
python experiments/image/_rgb_base/preflight.py --paths "$PATHS" \
  --config experiments/image/_rgb_base/configs/rgb_sparse_50ep.json --gpu 0
python experiments/image/_rgb_base/labels.py --paths "$PATHS" --split train \
  --out runs/preflight_rgb/label_coverage_train.json
python experiments/image/_rgb_base/labels.py --paths "$PATHS" --split val \
  --out runs/preflight_rgb/label_coverage_val.json

# B1：RGB 原块，门禁通过后再开始完整 50 轮
python experiments/image/_rgb_base/train.py --paths "$PATHS" \
  --config experiments/image/_rgb_base/configs/rgb_sparse_50ep.json \
  --gpu 0 --out runs/20261218_rgb_base_50ep
python experiments/image/_rgb_base/evaluate.py --paths "$PATHS" \
  --config experiments/image/_rgb_base/configs/rgb_sparse_50ep.json \
  --weight runs/20261218_rgb_base_50ep/model/model_best.pth \
  --out runs/20261218_rgb_base_eval --gpu 0

# B2：严格 F0 2×2；四组每组独立权重，可在两张卡上分别启动
for treatment in original masked_max_all_rows valid_rows masked_max_valid_rows; do
  CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
    experiments/fusion/invalid_visual_isolation/train.py \
    --paths "$PATHS" --config experiments/fusion/invalid_visual_isolation/configs/f0_50ep.json \
    --treatment "$treatment" --out "runs/20261218_f0/$treatment"
done

# B3：F0 三条件正式终评（每个权重都要做 clean/only_front/none）
for treatment in original masked_max_all_rows valid_rows masked_max_valid_rows; do
  for condition in clean only_front none; do
    python experiments/fusion/invalid_visual_isolation/evaluate.py \
      --paths "$PATHS" --config experiments/fusion/invalid_visual_isolation/configs/f0_50ep.json \
      --treatment "$treatment" --condition "$condition" --tta 1 --gpu 0 \
      --weight "runs/20261218_f0/$treatment/model/model_best.pth" \
      --out "runs/20261218_f0_eval/$treatment/$condition"
  done
done
```

若使用批调度器，先只规划阶段 B：

```bash
python scripts/launch_batch.py plan --batch runs/20261218_batch \
  --paths "$PATHS" --gpus 0 1 \
  --include point-_ptv3_base D0 F0-original F0-valid_rows \
            F0-masked_max_all_rows F0-masked_max_valid_rows rgb-_rgb_base
python scripts/launch_batch.py run --batch runs/20261218_batch \
  --paths "$PATHS" --gpus 0 1 \
  --include point-_ptv3_base D0 F0-original F0-valid_rows \
            F0-masked_max_all_rows F0-masked_max_valid_rows rgb-_rgb_base \
  --stale-after-minutes 60
```

服务器重启后先查看 `job_records/*/batch_status.json`。调度器会将进程已退出且超过阈值的旧 `running` 标记改成 `interrupted`，保留原状态和命令；只有 `interrupted` 任务会被重新派发。不要手工把 `running` 改成 `completed`。

## 5. 记录与判定

每个完整训练目录必须保留：`config.py`、`status.json`、`summary.json`、`epochs.csv`、`trajectory.jsonl`、`train.log`、`first_step.json`、最佳权重和恢复状态。阶段 B 的分析至少读取：

- 训练 loss、实测学习率、梯度/参数更新首步与持续轨迹、AMP 跳步、峰值显存、吞吐和 wall time；
- F0：逐层有效比例、污染簇/空洞簇、真正投影行数、无效残差、投影输入均值/方差；
- RGB：冻结编码器指纹、稀疏监督覆盖、逐类/场景结果；变体再记录中间层/分频/门控增量；
- 终评：clean、only_front、none，距离 0–20/20–40/≥40 m，边界/内部，遮挡/缺失/退化与模态贡献分层；
- 关键反证：若 F0 池化主效应不改变有效点视觉特征，不能把收益归给池化；若 `none` 仍前向图像编码，不能称“纯点推理”；若 RGB 变体只改善正常输入而不改善未见退化，不能称鲁棒性。

所有结果按“训练期普通验证 / 同权重正式终评 / TTA / 服务器中断”分账。完成后将 `records/experiments/<new_run_id>/` 的轻量回执和分析提交到 `codex` 分支，再由另一 AI 独立复检。
