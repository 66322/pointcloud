# 新增基线复现与科研诊断队列（2026-12-15）

依据 `基线论文复现/20261215_新增基线复现与科研诊断计划.md` 落地。**每篇论文独立目录、独立配置、独立入口、独立记录**；官方代码不复制进本仓库，只在服务器上以固定 commit 检出，本仓库提供核对、协议、启动与逐轮采集。所有包只在本机做了语法与自检，**没有任何新论文在 H800 上实跑**。

> 工作目录：`full_training`。公共工具在 `full_training/reproduction/_shared/`（来源记录、逐轮 `metrics.csv`、官方命令启动）；不封装网络、不覆盖官方配置。

这份表保存初次核对时的状态。当前两卡启动方式与资源键见[服务器批次](SERVER_BATCH.md)。A01 已接入五方案同点集评测，服务器实跑仍取决于固定权重、AnyUp 资源和数据。

## 1 队列总表

| ID | 论文 | 官方仓库 @ 固定 commit | 入口 / 配置 | 协议要点（作者值） | 阶段（训练任务） | 状态 |
|---|---|---|---|---|---|---|
| R01 | LitePT (CVPR'26 H) | prs-eth/LitePT @ `436d048` | `scripts/train.sh`；`configs/nuscenes/semseg-litept-small-v1m1.py` | LitePT-S，50 轮，全局 12，AdamW .002/.0002，WD .005，OneCycle .04/10/100，CE+Lovász | 作者权重普通+精测；自训 50 轮；最佳普通+精测 | 可入队（复用 `pointcloud_lab/point_backbones.py` 固定提交与 `scripts/check_litept_resources.py` 的 config/权重 SHA） |
| R02 | Volt (ECCV'26 Oral) | YilmazKadir/Volt @ `8dcd608` | `scripts/train.sh`；`semseg-volt-distill.py` | Volt-S 单数据集，50 轮，全局 16，AdamW .002，WD .05，OneCycle，作者 UNet 教师蒸馏 | 作者权重复评；自训（含教师） | 可入队；依赖 `teacher_weights/nuscenes_unet_teacher.pth` 与 panoptic 预处理 |
| R03 | PointCNN++ (CVPR'26) | robbyant-research/pointelligence @ `e8a078e` | `overlays/Pointcept/build.sh`；`msc-pointcnnpp-base` / `semseg-pointcnnpp-base` | MSC 5 轮全局 24；FT 50 轮全局 48，CE+Focal+Lovász，15 TTA（5 scale × 2 翻转） | MSC 自监督 → FT-SELF / FT-AUTHOR；公开权重普通+15 TTA | 可入队；**独立 CUDA 12.6/PyTorch 2.6 环境 + 子模块/overlay 编译**，H800 未验证 |
| R04 | VaViT (预印本) | valeoai/VaViT @ `8eddcd0` | `train.py --dataset nuscenes`；`VaViT_B-drop_0.3.yaml` | ViT-B/768/12 层，drop .3，45 轮，batch 8（入口语义按作者），LR .001，WD .003，warmup 4，BF16，81.3 | 作者权重 last/best；自训 45 轮 | 可入队；需按入口核对全局/每卡 batch |
| R05 | RangeViM (KES'26) | winprn/rangevim @ `3c6deb7` | `main.py` + `config_nusc_tinyvim_full.yaml` | TinyViM + ImageNet 权重，120 轮，作者 4×6，AdamW .0003，WD .01，warmup 10，FP16，76.88 | 自训 120 轮；作者权重（若有） | 可入队；**mamba-ssm / selective_scan_cuda 独立环境**，H800 未验证 |
| R06 | GeoID (CVPR'26) | hskim617/GeoID @ `55b117f` | `run_train_nusc.sh`；`config_train_nusc_source.yaml` | MinkUNet34_geoid，0.2 m voxel，batch 4，400,000 步，LR .01，CE，从零 | clean 源训练；nuScenes-C 适应（条件） | 可入队；**MinkowskiEngine 0.5.4/cu111 老旧环境**；nuScenes-C 缺则只做源训练 |
| R07 | Utonia (ICML'26) | Pointcept @ `77f87ab` | `configs/utonia/semseg-utonia-v1m1-4a/4b/4c-nuscenes-{lin,dec,ft}.py` | LIN/DEC/FT 各 50 轮，全局 64，coord+color+normal，0.01 m grid | LIN、DEC、FT（3 训练）；补纯点用 `4d/4e/4f-nocolor-*` | 可入队；依赖 Utonia 完整权重（约 7 GB，HF revision 待定）与 `--with_camera` 预处理 |
| R08 | VINO (2026-11 预印本) | AdrianKruse/VINO @ `16c0c5c` | `scripts/train.sh`；`semseg-vino-lin.py` / `semseg-vino-ft.py` | LIN：epoch 5/eval_epoch 1/global 4/.002/.005；FT：epoch 3/eval_epoch 1/global 16/.001/backbone .00005/.1；两发布权重 stage1/stage2 | s1_lin、s2_lin、s1_ft、s2_ft（4 训练） | 可入队；需 panoptic+10sweeps；权重非商业许可；**不改 epoch/eval_epoch 语义** |
| A01 | AnyUp (ICLR'26 Oral) | wimmerth/anyup @ `351807` | 模块移植（非原生 nuScenes 复现） | 五方案：NATIVE / BILINEAR / ANYUP / HIGHRES / UPRGB；统一目标网格 37×66 | 无训练，仅评测 | **部分阻塞**：AnyUp 权重 `anyup_paper.pth`（3.38 MB，SHA 已核）与 API 支持 37×66；项目侧需 37×66 适配与共同评测器 |
| R09 | HilDA (ECCV'26) | KTH-RPL/HilDA | 预训练 100 轮，全局 12，LR .001，三扫蒸馏 | 预训练 + 下游 | 条件 | 预训练配置存在；**权重 README 标待发布**；下游加载入口未核实 |
| R10 | LOSC (3DV'26 Oral) | valeoai/LOSC | `ScaLR/finetune.py`；`WI_768_pretrain.yaml` | OpenSeeD 伪标签 + 时空一致性 + WaffleIron | 伪标签→训练 | 条件：计划所指下游配置 `WI_768_finetune_full.yaml` 在固定 commit **404**（需作者确认路径） |
| H01–H08 | 历史融合/蒸馏补充 | 2DPASS / U2MKD / OpenPCSeg / PMF / NCLR / Concerto / MuDDoS / Sonata | 见 `reproduction/conditional/` | — | — | 条件项，逐条核验结果见 `reproduction/conditional/STATUS.json` 与 README |

**核验口径**：表内 commit 来自 `git ls-remote`，配置值与入口来自对应 commit 的官方文件（`protocol.json` 的 `verified`/来源 URL 逐项记录）；计划文件草稿中与官方文件不符处已按实际更正（如 H02 实为教师 25 轮 / 学生 50 轮 / 2 sweeps；H04 实际存在 nuScenes 训练配置）。

## 2 每包结构与命令

每个 `full_training/reproduction/<ID>_<name>/` 固定含：

```
README.md      来源/许可/固定 commit/协议表/阶段/命令/逐轮解析/公共诊断挂接/已验证/未验证/阻塞
protocol.json  仓库、commit、入口、超参（含 verified 与来源）、权重 URL/SHA、预期成绩、阶段、资源估算、blockers
prepare.py     核对官方检出 commit、配置关键超参、权重、数据路径；写 provenance.json（--dry-run 离线可跑）
collect.py     把官方日志解析为 metrics.csv（_shared.EpochCSV 公共列 + 论文专项列）；--self-check 用合成日志验证
run.sh         prepare / eval-author / train / eval-selftrain / collect / status
```

```bash
cd full_training
export NUSCENES_DATA=/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR
export WORK=runs/R01_litept
bash reproduction/R01_litept/run.sh prepare
bash reproduction/R01_litept/run.sh eval-author
bash reproduction/R01_litept/run.sh train
bash reproduction/R01_litept/run.sh collect train
bash reproduction/R01_litept/run.sh status
```

各包环境变量与子命令以各自 `run.sh -h`/README 为准；官方仓库路径、权重目录、卡数均通过环境变量传入，**不 clone、不下载、不修改官方仓库**。

## 3 逐轮记录与科研诊断落点

- **逐轮记录（强制）**：每个训练阶段用对应 `collect.py` 从官方日志产 `metrics.csv`（epoch、step/更新数、AMP 跳步、训练损失与分项、实测 LR、验证 mIoU/mAcc/OA、逐类 IoU、耗时、显存、最佳轮、专项 JSON）。官方日志格式已按固定 commit 的打印代码核实（见各 `collect.py --self-check` 的注释与 README）；R08 的日志格式未取得真实样本，按 Pointcept 风格正则实现并在 README 标「首次运行核对」。
- **作者结果与公共诊断分开**：作者权重原协议复评、自训普通验证、作者 TTA/投票各占一列，不混算；16 类公共诊断（mIoU/mAcc/OA、逐类 IoU/TP-FP-FN、距离 0–20/20–40/≥40 m、语义边界、固定前视/其他相机/六路盲区、150 场景混淆矩阵、场景配对 bootstrap、参数量/显存/吞吐）在自训权重产出后由项目已有评测器补做，登记在各 `protocol.json.queue`；本批没有重复造评测器。
- **专项诊断**：每篇 README 第 2 节写清字段、分母与阶段（R01 stage 点数/Conv-Attention 参数与耗时/逐层可分性；R02 Token 数/混杂度/蒸馏损失；R03 邻域与空邻域/格内离散/MSC 曲线；R04 Token 稀疏度/merge 耗时/drop 分层；R05 投影碰撞/有效像素/后处理前后；R06 退化×强度/适应前后；R07 冻结特征/输入来源/类内类间距离；R08 Stage2−Stage1 逐类/距离/边界/覆盖外）。

## 4 前置依赖与阻塞（开跑前必须清零或确认）

| 依赖 | 涉及 | 现状 |
|---|---|---|
| 官方仓库检出 + 固定 commit | R01–R08 | 本机未 clone；`prepare.py` 会核对 commit 与关键超参 |
| 权重下载（含 SHA 回填） | R01 作者权重、R02 教师、R03 作者 MSC/下游、R04 作者、R07 Utonia（~7 GB）、R08 stage1/stage2 | 仅登记 URL；SHA 未回填的不得进正式记录 |
| nuScenes 预处理产物 | R02/R08（panoptic + 10sweeps）、R03（nuscenes_pretrain）、R07（--with_camera） | 服务器未核实 |
| 独立 CUDA 环境 | R03（CUDA 12.6/PyTorch 2.6 + overlay 编译）、R05（mamba-ssm/selective_scan_cuda）、R06（MinkowskiEngine 0.5.4/cu111） | 未建；**不改现有 DITR 环境** |
| nuScenes-C | R06 adapt | 未确认；缺则只跑 clean 源训练 |
| OpenSeeD / SwiftNet 教师 | R10 / H02 | 未核实 |
| 项目侧评测器 | A01（共同有效点集 + 逐点预测缓存）；各包公共诊断 | 待接，`A01_anyup` 目前 `eval-*` 明确退出「待接评测器」 |

## 5 资源估算（H800 两卡，仅量级，开训后按首轮实测更新）

| 任务 | 依据 | 估算 |
|---|---|---|
| R01 自训 50 轮 + 两次评测 | 与 PTv3 50 轮同量级，LitePT-S 12.7 M | 约 15–25 卡时 |
| R02 自训 50 轮（全局 16）+ 教师 | Volt-S + 蒸馏教师前向 | 约 30–45 卡时 |
| R03 MSC 5 轮 + 两条 FT 50 轮 | 作者 8×6（全局 48）；两卡需梯度累积，有效更新数变化登记 | 约 120–200 卡时 |
| R04 自训 45 轮（ViT-B，batch 8） | 0.1 m voxel、16 邻居、BF16 | 约 40–70 卡时 |
| R05 自训 120 轮（4×6） | 两卡则每卡 12 或累积；120 轮较长 | 约 80–140 卡时 |
| R06 clean 源训练 400k 步（batch 4） | 0.2 m voxel；旧环境，步时未测 | 约 60–120 卡时（未含适应） |
| R07 LIN/DEC/FT 各 50 轮（全局 64） | 全局 64 → 两卡需每卡 32 或累积；冻结阶段省反向 | 约 80–120 卡时 |
| R08 四组（LIN 5×2 + FT 3×2） | 数据重复语义由 `epoch/eval_epoch` 决定 | 约 20–35 卡时 |
| A01 五方案评测（无训练） | 固定 DITR 权重 + DINOv2-L | 约 4–6 卡时 |
| **合计（R01–R08 + A01）** | 不含 R09/R10/H*、作者权重复评与公共诊断 | **约 450–760 卡时**（两卡并行墙钟约 1–2 周，取决于环境就绪） |

## 6 尚未解决的问题（需用户/作者确认）

1. **A01 固定 checkpoint 与网格**：取作者权重（82.48）还是 EXP-L2 末轮（82.320）？目标网格坚持 37×66（需要项目 37×66 适配层）还是退回整数 2×（54×96，可复用已有 `b1_grid_2x_linear`）？ANYUP 用 378×672 还是 518×924？
2. **两卡适配的 batch 语义**：R03（48）、R07（64）、R05（24）、R08（16/4）全局 batch 远大于单卡可容时，采用「每卡减半 + 梯度累积」还是「减小全局 batch」——前者保持有效全局 batch 但改变更新数；需逐篇拍板并写入 `protocol.json.adaptation`。
3. **R08 权重许可**（Waymo 非商业）与 **H06 Concerto**（cc-by-nc-4.0）是否可用于本项目。
4. **R10 下游配置 404**：是否按 README 指向的 `ScaLR` 其他配置或等作者更新再入队。
5. **H04 新事实**：`tasks/pmf/config_server_nus.yaml` 与 `main.py` 存在（旧结论「仅评测配置」不成立），是否提升优先级；H03 重定向后无 UniSeg/nuScenes 实现，维持条件项。
6. **公共诊断评测器**：A01 与各论文自训权重需要「预测→原点→16 类公共指标」的统一入口；现有 `pointcloud_lab` 评测器绑定 DITR 壳，是否允许新增一个通用器（需用户确认，不在本批自行实现）。

## 7 建议执行顺序

1. 先做轻且环境现成的：**R08**（4 个短训练）→ **R01**（复用已有 LitePT 资产）→ **R07**（LIN/DEC 冻结阶段先出结果）。
2. 再建独立环境：**R02/R04**（主环境 + 教师/数据准备）→ **R05/R06/R03**（mamba / MinkowskiEngine / CUDA12.6 overlay，风险最高，先各做一次小样本前向）。
3. 任何运行前先 `prepare`（`--dry-run` 预检，正式运行写 `provenance.json`）；每阶段训练结束 `collect` 产 `metrics.csv`。
