# 下一阶段具体实验方案与服务器指令（2026-12-27）

本文件把 `next_stage_queue_20261226_r01` 展开成可以执行和分析的实验。它只登记计划和命令，不会自动启动服务器任务。服务器仍由用户手动执行。

## 1. 先说明第一轮到底要回答什么

第一轮不是把所有分支混成一个大实验，而是先建立三个可以互相解释的参照。

1. **LitePT-S 纯点基线**回答点云骨干本身能做到什么。
2. **LitePT-DITR 区域融合**回答更强的点云骨干配合更可靠的图像对应是否能改善跨模态分割。
3. **LitePT 训练期图像教师**回答图像知识能否迁移到点云，使推理时完全不读图。

三个模型都完成完整训练周期。只有其中某个模型出现有意义的结果，才拆消融和第二随机种子。这样可以先看完整方案是否值得继续，同时保留可解释的纯点参照。

主评测固定为 `model_best.pth`、正常六路、单次 `tta1`、全部有效原始点。论文原始 TTA 另列，不把两个协议的分数相减后当作模块收益。

## 2. 实验安排

### 2.1 已有代码，先执行的实验

| 编号 | 实验 | 它在干什么 | 直接对照 | 产出 |
|---|---|---|---|---|
| E02-01 | E02 恢复到第 50 轮 | 接着已完成的第 38 轮训练，不改变代码、配置和输出目录 | E02 第 38 轮断点 | 完整 50 轮曲线和 `model_best.pth` |
| E02-02 | E02 最佳权重精简终评 | 只跑 `best/clean/tta1`，一次前向同时保存融合、点头和关闭视觉三个结果 | E01 同条件结果 | 整体、逐类、距离、边界和同点改对/改错 |
| R01-A | LitePT 作者权重复评 | 先用作者权重跑普通评测，再跑作者规定的精测，确认公开分数到底对应哪种口径 | LitePT 官方报告值 | 作者权重指纹和两种评测口径 |
| R01-B | LitePT-S 完整自训 | 按 LitePT 官方配置完成 50 轮，从头训练点云模型 | PTv3 纯点自训 | 纯点 mIoU、效率、距离和小目标分层 |
| R08-1 至 R08-4 | VINO 四阶段 | 第一、第二发布阶段各做线性探测和全量微调，观察二维知识进入点云后的变化 | 各自发布阶段权重 | `s1_lin`、`s1_ft`、`s2_lin`、`s2_ft` 四套曲线和评测 |
| R07-1 至 R07-6 | Utonia 六版本 | LIN、DEC、FT 各做有颜色和无颜色，分清颜色、解码器和全量微调的作用 | Utonia 对应官方配置 | 六套模型的 mIoU、颜色收益、推理成本 |

R01、R08、R07 先完成环境、权重、数据和单帧真实冒烟。预检未通过时不训练，避免把环境错误写成方法失败。

### 2.2 新网络第一轮

#### N1 LitePT-DITR-BASE

**目的**　只把 DITR 的 PTv3 点云骨干替换成 LitePT-S，保留 DITR 的图像编码器、四级图像融合和原始点到图像的对应方式。它是后面区域融合实验的必要参照。

**具体结构**

- 继续使用 5 cm 代表点和原始点回填，不能把 LitePT 的点序直接当成 PTv3 的点序。每个 LitePT 输出层都保存本层点坐标、父子索引和原帧索引。
- LitePT 的四个可用层分别接到 DITR 的 40、20、10、5 cm 融合位置。每个位置使用一个“局部邻域适配器”，先对每个点找固定半径内的 16 个邻点，编码相对坐标、距离和强度差，再用距离偏置的注意力聚合邻点。
- 聚合后再经过 `LayerNorm → 两层 MLP → 残差缩放` 对齐 DITR 需要的通道数。残差缩放参数从零开始，避免适配器在训练第一步破坏 LitePT 的纯点表示。
- 四个层级采用从粗到细的逐级融合。粗层传递物体范围，细层传递车身边缘和小目标细节。每一级都保留原点云 skip connection，不能只把四个特征拼接后接一个线性层。
- 图像侧保持 DITR 原来的冻结 DINOv2-L 和四层图像注入。这样 N1 的结果只回答“点云骨干换成 LitePT 后，原融合结构能否受益”。

**损失和训练**　沿用 DITR 的 CE 加 Lovász，50 轮、每轮验证、普通验证 mIoU 选模。N1 不加入区域候选、遮挡门和教师损失。

**重点检查**　每一级点数、父子索引、有效图像行比例、各级显存和融合前后特征范数。若索引映射错误，直接停止该实验，不能用错误的点序继续训练。

#### N2 LitePT-DITR-REGION-FULL

**目的**　让点先判断“附近哪一片图像更可能属于这个点”，再把视觉信息送回点云。它是第一套真正的网络改进，不是把点映射到一个像素后加一层线性层。

**网络数据流**

1. **点查询**　使用图像注入前的 LitePT 5 cm 点特征作为 query。这样候选选择不会先看过错误的图像特征。
2. **候选生成**　每个点在每台有效相机产生中心位置、水平和垂直各两个邻位，共 9 个局部候选。候选距离按 `像素偏移 × 深度 / 焦距` 换算，近点搜索半径小，远点搜索半径大。越界候选直接屏蔽，不把边界像素重复复制成有效候选。
3. **候选内容**　每个候选同时取 DINOv2 最后一层语义 token、中间层局部差异 token、候选位置的 RGB 和块内相对坐标。中间层局部差异用 3×3 低通后的残差表示，防止只用平滑语义向量。
4. **几何支持**　从当前帧稀疏深度图取候选位置的 3×3 最近深度、最小深度、支持点数、点深度差、视线夹角和是否为空。未知支持只记为未知，不能当作遮挡。
5. **遮挡判断**　对候选使用软遮挡分数。候选深度比局部最近深度大于 `0.30 m + 0.01 × 点深度` 时降低权重。这个阈值只作为几何先验，不能称作真实遮挡标签。
6. **两阶段选择**　先在相机之间用一个相机级注意力决定哪些相机值得看，再在每台相机的 9 个候选之间做局部注意力。局部注意力使用点 query 与候选 key 的多头缩放点积，并把偏移、深度差、支持数、图像质量送入几何 MLP。最后加入一个可学习的 `null` 候选，允许模型拒绝所有图像。
7. **区域聚合**　保留权重最高的前 3 个候选，用温度加权平均得到区域视觉特征。训练时使用软权重，推理时仍使用软聚合，避免硬选一个像素造成不可导和跳变。
8. **四层融合**　40、20 cm 层使用区域语义，10、5 cm 层使用区域语义加局部细节。每级使用 `FiLM 门控残差块`，由点特征生成缩放和偏移参数，再调节图像特征。融合输出同时保留纯点 logits 和融合 logits。
9. **点云安全路径**　融合输出写成 `z_fused = z_point + m × gate × delta`。`m` 只表示该原始点自身至少有一个可信候选，父格有图不能替代子点有图。没有可信候选时逐点回到纯点预测，禁止区域信息跨物体传播。

**训练目标**

- `L_fused`　融合输出的 CE 加 Lovász。
- `L_point`　纯点输出的 CE 加 Lovász，权重从 0.5 开始，保证点云分支不因图像错误而整体变弱。
- `L_region`　候选选择损失。训练图像上用 SAM2 区域 ID、稀疏深度和几何一致性构造软目标。候选和点属于同一可见区域且深度一致时目标权重较高，跨区域或明显被遮挡时权重较低。没有可靠目标的点跳过该项。
- `L_boundary`　点云边界辅助损失。用 5 cm 邻域中真实标签变化生成边界目标，训练一个边界头。边界头只辅助训练，推理时不参与分类。
- `L_consistency`　同一 3D 区域内的点特征保持相近，区域边界两侧保持间隔。区域由 3D 距离、深度和 SAM2 mask 共同决定，不能只按 3D 格等权平均。

起始总损失为 `L_fused + 0.5 L_point + 0.2 L_region + 0.1 L_boundary + 0.05 L_consistency`。这些是第一轮登记值，不在训练中临时调权重。所有分项原值、有效样本数和跳过原因写入 `epochs.csv`。

**训练扰动**　训练时 50% 原始投影、25% 随机像素平移、25% 小幅外参旋转。扰动符号不提供给网络。另随机关闭一台相机，但主评测仍使用正常六路。这样可以测试区域搜索是否真正学到位置容错，而不是只记住中心候选。

**必须输出的诊断**　候选偏移、相机选择、候选熵、null 接受率、遮挡拒绝率、区域支持点数、边界改对/改错、锥外改动数、远距离和小目标收益。正常和扰动条件使用同一份最佳权重。

#### N3 LitePT-POINT-TEACHER

**目的**　训练时使用图像和区域信息，推理时完全不读取图像，检验图像知识能否迁移成点云表示。

**网络结构**

- 主干是 LitePT-S。推理路径只包含点云 embedding、局部卷积、深层注意力、层级解码和点分类头。
- 训练期增加一个冻结的 DINOv2 图像教师和 SAM2 区域缓存。教师只在训练 dataloader 中读取，不能挂在正式推理模块上。
- 点云学生在 5 cm 层建立区域图。每个点连接同一 SAM2 区域内的近邻、同一 3D 局部区域内的近邻和跨区域的困难负样本。边由相对坐标、深度差和表面法向差编码，再用两层边网络更新点特征。这样学习的是区域关系，不是一次线性投影。
- 教师特征由区域内 DINO token 的注意力池化得到，另保留区域边界附近的局部差异。学生和教师都投影到 128 维关系空间，但只在训练期计算教师投影。
- 训练目标包含语义分割、同区域关系、跨边界关系和区域原型对比。区域原型使用 EMA 更新，避免把单帧图像噪声直接当成固定类别中心。

**训练目标**

- `L_seg`　点云 CE 加 Lovász。
- `L_same`　同区域点对的关系 KL 和余弦一致性。
- `L_boundary`　真实语义边界和 SAM2 边界共同约束的边界辅助损失。两者冲突时以真实标签边界为准，SAM2 只作为区域提示。
- `L_contrast`　同区域正样本和近距离跨区域困难负样本的 InfoNCE。负样本不从远处随机取，避免任务退化成场景级分类。

起始总损失为 `L_seg + 0.10 L_same + 0.10 L_boundary + 0.05 L_contrast`。每个 batch 记录有效点对数量、教师熵、正负样本数和区域冲突数。没有可靠区域关系时只计算 `L_seg`。

**推理硬约束**

- dataloader 不返回图像路径和图像张量。
- 模型构造时不加载 DINOv2 和 SAM2。
- `state_dict` 中不保留教师分支参数。
- 运行日志写出读图次数、图像编码次数和 GPU 显存，三者必须为零。

**直接对照**　同一 LitePT-S 配置、同一种子和同一 50 轮预算的纯点模型。重点看点云锥外、远距离、边界和小目标，不能只看图像覆盖区域。

#### N4 LitePT-DITR-REGION-TEACHER

N4 是组合实验，不在第一轮服务器队列中自动启动。只有 N2 和 N3 都显示互补收益时才做。它把 N2 的区域候选融合用于训练和有图部署，同时把 N3 的关系教师作为点云辅助目标。推理可以选择 `fused` 或 `point_only` 两种模式，同一份权重分别评测。若 N2 与 N3 的改善集中在同一批点，N4 不再优先，先做消融确认是否重复计算。

## 3. 什么时候做消融

只有 N1、N2、N3 完整结果和逐点诊断齐全后，才从有效模型中选择消融。优先顺序如下。

1. `N2-no-region`　把 9 候选替换为原始中心位置，保留其他结构。
2. `N2-no-geometry`　去掉深度、遮挡和支持数，只保留视觉内容注意力。
3. `N2-no-null`　禁止拒绝图像，检验收益是否来自更少的错误传播。
4. `N2-no-boundary`　去掉边界头和边界损失，保留区域选择。
5. `N3-no-relation`　去掉区域关系监督，只保留点云语义损失。
6. `N3-no-mask`　用几何邻域替代 SAM2 区域，判断复杂区域标注是否值得成本。
7. `N2-seed2`、`N3-seed2`　只给真正有收益的完整模型和直接对照换第二随机种子。

每个消融仍完成完整周期。不能用第 10 轮结果代替完整消融，也不能把 N2 的组合收益写成某一个组件的独立收益。

## 4. 服务器命令

服务器不需要用户逐项盯着下发。推荐启动连续队列入口，由它先做快速检查，再自动执行正式训练和评测。任务正常结束后立即进入下一个可独立执行的任务。任务中途失败时保留日志并继续，依赖失败输出的任务会标成 `blocked_dependency`。命令不会自动提交 GitHub。下面的单项命令作为需要单独重跑时的备用方式。

### 4.0 连续队列入口

```bash
cd /home/jovyan/zzx/pointcloud/full_training
export PATHS=/home/jovyan/zzx/pointcloud/configs/paths.local.json
mkdir -p /home/jovyan/zzx/pointcloud/runs/next_stage_20261226_r01
nohup python -u -m experiments.v3.next_stage_queue run \
  --queue-file /home/jovyan/zzx/pointcloud/configs/training/next_stage_queue_20261226.json \
  --run-root /home/jovyan/zzx/pointcloud/runs/next_stage_20261226_r01 \
  --paths "$PATHS" --gpu 0 --watch --poll-seconds 60 \
  > /home/jovyan/zzx/pointcloud/runs/next_stage_20261226_r01/queue.log 2>&1 &
echo $! > /home/jovyan/zzx/pointcloud/runs/next_stage_20261226_r01/queue.pid
```

快速检查只负责早期发现明显的路径、权重和入口问题。它失败时也会写入日志，队列继续寻找下一个可运行任务。正式训练或评测中途失败时，行为相同。只有依赖失败结果的后续任务会停止，避免产生没有依据的结果。

### 4.1 E02 恢复和精简终评

```bash
cd /home/jovyan/zzx/pointcloud
export PATHS=/home/jovyan/zzx/pointcloud/configs/paths.local.json
export E02=/home/jovyan/zzx/pointcloud/runs/v3_stage1_20261221_r02/E02_s1_f05a_v3_r01

# 先确认没有旧队列和旧 torchrun
ps -ww -eo pid,ppid,pgid,stat,etime,args | \
  grep -E '[e]xperiments\\.v3\\.(stage1_queue|continuation_queue)|[t]orchrun' || true

# 核对断点、配置和冻结代码
test -f "$E02/model/model_resume.pth"
test -f "$E02/configs/E02_s1_f05a_v3_r01.json"
git rev-parse HEAD

# 从第 38 轮恢复到第 50 轮
torchrun --nnodes=1 --node_rank=0 --nproc_per_node=1 \
  --master_addr=127.0.0.1 --master_port=29531 \
  experiments/fusion/point_independent_correction/train.py \
  --paths "$PATHS" \
  --config "$E02/configs/E02_s1_f05a_v3_r01.json" \
  --out "$E02" --resume

# 训练完成后只做一项正式终评
python -B experiments/fusion/point_independent_correction/evaluate.py \
  --paths "$PATHS" \
  --config "$E02/configs/E02_s1_f05a_v3_r01.json" \
  --weight "$E02/model/model_best.pth" \
  --weight-role best \
  --out "$E02/eval" \
  --condition clean --head fused --tta 1 --gpu 0
```

一次前向会写出 `fused`、`point_head`、`closed_vision` 三个头的目录。旧的六项 `last/best × clean/only_front/none` 评测仍然不启动。

### 4.2 论文复现预检和命令

```bash
cd /home/jovyan/zzx/pointcloud

# LitePT
export LITEPT_REPO=/home/jovyan/zzx/pointcloud_repro/LitePT
export NUSCENES_DATA=/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR
export PYTHON=/home/jovyan/envs/pointcloud_litept_t251/bin/python
python full_training/reproduction/R01_litept/prepare.py --dry-run
bash full_training/reproduction/R01_litept/run.sh status
bash full_training/reproduction/R01_litept/run.sh prepare

# 预检通过并确认作者权重指纹后
AUTHOR_WEIGHT=/home/jovyan/zzx/litept_reference/nuscenes_litept_s_best.pth \
  bash full_training/reproduction/R01_litept/run.sh eval-author
bash full_training/reproduction/R01_litept/run.sh train
bash full_training/reproduction/R01_litept/run.sh eval-selftrain

# VINO
export VINO_REPO=/home/jovyan/zzx/VINO
export WEIGHTS_DIR=/home/jovyan/zzx/vino_weights
export WORK=/home/jovyan/zzx/pointcloud/full_training/reproduction/R08_vino/runs/next_stage_20261227
bash full_training/reproduction/R08_vino/run.sh prepare
bash full_training/reproduction/R08_vino/run.sh train s1_lin
bash full_training/reproduction/R08_vino/run.sh train s1_ft
bash full_training/reproduction/R08_vino/run.sh train s2_lin
bash full_training/reproduction/R08_vino/run.sh train s2_ft
bash full_training/reproduction/R08_vino/run.sh eval s1_lin
bash full_training/reproduction/R08_vino/run.sh eval s1_ft
bash full_training/reproduction/R08_vino/run.sh eval s2_lin
bash full_training/reproduction/R08_vino/run.sh eval s2_ft

# Utonia
export POINTCEPT_ROOT=/home/jovyan/zzx/Pointcept
export UTONIA_WEIGHT=/home/jovyan/zzx/utonia_weights/pretrain-utonia-v1m1-0-base_stagev2.pth
export GPUS=2
export WORK=/home/jovyan/zzx/pointcloud/full_training/reproduction/R07_utonia/runs/next_stage_20261227
for stage in lin dec ft lin_nocolor dec_nocolor ft_nocolor; do
  DRY_RUN=1 bash full_training/reproduction/R07_utonia/run.sh "$stage"
done
for stage in lin dec ft lin_nocolor dec_nocolor ft_nocolor; do
  bash full_training/reproduction/R07_utonia/run.sh "$stage"
done
```

VINO 和 Utonia 的 `prepare` 或 `DRY_RUN` 失败时不要改成近似配置继续训练。先记录缺少的权重、数据字段或官方 commit，再回传状态。

### 4.3 新网络代码完成后的命令模板

下面三组目录只有在代码实现、自检和服务器单帧真实冒烟通过后才使用。当前仓库已登记方案，但 N1、N2、N3 的服务器入口尚未接通，因此不能现在直接执行。

```bash
cd /home/jovyan/zzx/pointcloud
export PATHS=/home/jovyan/zzx/pointcloud/configs/paths.local.json

# 统一做 CPU 自检和配置检查
python experiments/fusion/ditr_litept/train.py --self-check
python experiments/fusion/ditr_litept_region/train.py --self-check
python experiments/fusion/litept_point_teacher/train.py --self-check

# 单帧真实冒烟，确认点序、父子索引、候选和无图路径
python experiments/fusion/ditr_litept/train.py --paths "$PATHS" \
  --config experiments/fusion/ditr_litept/configs/n1_50ep.json \
  --out runs/_smoke_n1 --probe-batch 1
python experiments/fusion/ditr_litept_region/train.py --paths "$PATHS" \
  --config experiments/fusion/ditr_litept_region/configs/n2_50ep.json \
  --out runs/_smoke_n2 --probe-batch 1
python experiments/fusion/litept_point_teacher/train.py --paths "$PATHS" \
  --config experiments/fusion/litept_point_teacher/configs/n3_50ep.json \
  --out runs/_smoke_n3 --probe-batch 1

# N1，保留原 DITR 图像取法，只换点云骨干
torchrun --standalone --nproc_per_node=1 --master_port=29532 \
  experiments/fusion/ditr_litept/train.py --paths "$PATHS" \
  --config experiments/fusion/ditr_litept/configs/n1_50ep.json \
  --out runs/n1_ditr_litept_r01
python experiments/fusion/ditr_litept/evaluate.py --paths "$PATHS" \
  --config experiments/fusion/ditr_litept/configs/n1_50ep.json \
  --weight runs/n1_ditr_litept_r01/model/model_best.pth \
  --condition clean --tta 1 --gpu 0 --out runs/n1_ditr_litept_r01/eval

# N2，区域候选、遮挡、null 拒绝、边界监督的完整模型
torchrun --standalone --nproc_per_node=1 --master_port=29533 \
  experiments/fusion/ditr_litept_region/train.py --paths "$PATHS" \
  --config experiments/fusion/ditr_litept_region/configs/n2_50ep.json \
  --out runs/n2_ditr_litept_region_r01
python experiments/fusion/ditr_litept_region/evaluate.py --paths "$PATHS" \
  --config experiments/fusion/ditr_litept_region/configs/n2_50ep.json \
  --weight runs/n2_ditr_litept_region_r01/model/model_best.pth \
  --condition clean --tta 1 --gpu 0 --out runs/n2_ditr_litept_region_r01/eval

# N3，训练期读取图像，推理期完全点云
torchrun --standalone --nproc_per_node=1 --master_port=29534 \
  experiments/fusion/litept_point_teacher/train.py --paths "$PATHS" \
  --config experiments/fusion/litept_point_teacher/configs/n3_50ep.json \
  --out runs/n3_litept_point_teacher_r01
python experiments/fusion/litept_point_teacher/evaluate.py --paths "$PATHS" \
  --config experiments/fusion/litept_point_teacher/configs/n3_50ep.json \
  --weight runs/n3_litept_point_teacher_r01/model/model_best.pth \
  --condition clean --tta 1 --gpu 0 --out runs/n3_litept_point_teacher_r01/eval
```

自检命令中若发现 `parent index`、`candidate out of range`、`outside_changes`、`teacher image calls` 或 `finite loss` 任何一项失败，就不要开始 50 轮训练。

## 5. 训练结束后必须先看什么

1. 先确认训练是否真的完成 50 轮，最佳权重是哪一轮，是否有 AMP 跳步和断点恢复。
2. 比较主 mIoU 之外的 16 类 IoU、距离分层、边界分层、小目标和场景区间。
3. N2 先看候选是否真的离开中心位置，null 拒绝是否发生，遮挡错误是否下降。若候选始终选中心，说明区域模块没有工作，不能把分数写成区域收益。
4. N3 先看推理是否零读图和零图像编码，再看锥外、远距和边界是否提高。只在前视内提高，不能称为可部署的点云迁移。
5. N1、N2、N3 都要与自己的直接对照配对比较。不同论文协议、不同输入和不同 TTA 不直接相减。

## 6. 本批完成标准

本批不以“跑过几个命令”作为完成。至少要有 E02 终评、LitePT 纯点基线和 N1/N2/N3 的完整训练或明确阻塞记录。每个结果都要同步到 `docs/STATUS.md`、`docs/EXPERIMENTS.md` 和对应 `records/experiments/`。没有服务器回执的任务只写计划或阻塞，不能写成已完成。
