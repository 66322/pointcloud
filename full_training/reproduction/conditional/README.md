# conditional — 条件任务登记（R09 / R10 / H01–H08）

来源规划：`G:/postgraduate/大论文/基线论文复现/20261215_新增基线复现与科研诊断计划.md`
（§1 表格 R09/R10、§2 R09/R10 说明、§4 H01–H08、§7 队列与交付要求、§8 核验说明）。

**本目录只做登记与核验，不做实现**：不写训练入口、不写协议 JSON、不伪造配置与权重路径。
结构化版本见同目录 [`STATUS.json`](STATUS.json)（供队列总表按 `id` 引用；
其中每个结论都带 `verified` 与证据来源，核不到的写 `false` + 「待核实」）。

判定原则沿用规划 §0/§8：**以真实公开代码为准，不把论文承诺开源当成已开源**；
配置/权重/入口任一项核不到，该条就不具备入队资格，只登记阻塞原因与放行条件。

---

## 0　核验方法与范围

| 手段 | 用途 |
|---|---|
| `git ls-remote <repo> HEAD` | 固定各仓库 HEAD（本文件所有 `repo_head` 均为本次实测值） |
| `raw.githubusercontent.com/<repo>/<sha>/<path>` 探测（HTTP 200/404） | 逐文件确认配置/入口是否存在，并把真实文件名与 README 写法对照 |
| `data.jsdelivr.com/v1/packages/gh/<repo>@<sha>?structure=flat` | 拿仓库**完整文件树**（用于证明「某目录下确实没有某配置」，比逐个 404 更可靠） |
| HuggingFace `api/models/<org>/<name>` 与卡面 `raw/main/README.md` | 核对权重文件是否存在、其语义与许可证 |
| GitHub releases `expanded_assets/<tag>` | 核对权重文件名与发布方给出的 sha256（A01 用；本目录权重大多为 Drive/网盘，拿不到 SHA） |

固定 HEAD（2026-12-15 实测）：

| ID | 仓库 | HEAD |
|---|---|---|
| R09 | `KTH-RPL/HilDA` | `ea4f396568e3f8d474997cecd56b519faec27767` |
| R10 | `valeoai/LOSC` | `26698c1bc3f3427da6f32f01d00cb0abd38eab74` |
| H01 | `yanx27/2DPASS` | `80b8646bbb0dd46ddcee31f531d6f1c45baf35fe` |
| H02 | `isunLt/U2MKD` | `d8dfa691b936ab60feaeeac4c6cfb366825829bc` |
| H03 | `PJLab-ADG/PCSeg` → `BAI-Yeqi/OpenPCSeg` | `305e5f7cdc80d1b51564124f28348f922be3fe63`（两个 URL 的 HEAD 相同，即重定向成立） |
| H04 | `ICEORY/PMF` | `73dc74e57109c3439965761d137ee1e76cd03503` |
| H05 | `Eaphan/NCLR` | `40de8eea555ffce1d47374fdac8c0b2659455a4d` |
| H06 | `Pointcept/Pointcept`（与 R07 Utonia 同一 checkout） | `77f87abe69bf098ebccf3e9b08400963954af6ac` |
| H07 | `valeoai/muddos` | `f6c2bac61763b8bb9a8e59b7005303be2bae4377` |
| H08 | `Pointcept/Pointcept`（同上） | `77f87abe69bf098ebccf3e9b08400963954af6ac` |

本次**未做**：未 clone 任何仓库、未下载任何权重、未核 license 全文本（除 H06 卡面明示 cc-by-nc-4.0 外）、
未在 GPU 上跑任何前向、未查本地服务器资产（`configs/paths.local.json` 本机不存在）。

---

## 1　总表

| ID | 论文/出处 | 计划任务与协议摘要 | 当前核验状态 | 阻塞类型 |
|---|---|---|---|---|
| **R09** | HilDA, ECCV 2026 | 三扫多层跨模态预训练 100 轮 global12 → SpUNet 下游适配 | 预训练配置**存在且已读**；权重**未发布**（README：Weights will be released soon）；下游加载入口**未核实** | 缺权重、缺下游协议 |
| **R10** | LOSC, 3DV 2026 Oral | OpenSeeD 伪标签 → 时空/增强一致性 → ScaLR 初始化 WaffleIron 迭代训练 | 主流程/`ScaLR/finetune.py`/`WI_768_pretrain.yaml`**存在**；README 给的下游配置路径在该 commit **404**；权重 URL 有但无 SHA | 缺下游配置定位、缺教师权重、环境不可用 |
| **H01** | 2DPASS, ECCV 2022 | `config/2DPASS-nuscenes.yaml` 原版 + `--baseline_only` 对照；作者权重 + num_vote 评测 | 配置文件**存在且已读**（README 文件名拼写 `nuscenese` 为笔误）；`main.py` 存在（`--baseline_only`/`--num_vote`）；权重仅 Drive 文件夹 | 缺权重 SHA、环境不可用 |
| **H02** | U2MKD, TPAMI 2024 | SphereFormer 教师 → 跨模态学生；25ep/4sweeps/seed123 命名 | 两个 yaml + `train_spformer.py` **存在且已读**；命名与 yaml **不一致**（yaml：教师 25ep、学生 50ep、2 sweeps）；SwiftNet 权重仅 Drive/网盘 | 缺权重 SHA、环境不可用、硬编码路径 |
| **H03** | UniSeg / OpenPCSeg（原 PJLab-ADG/PCSeg 重定向） | 先确认历史 commit 的真实 UniSeg nuScenes 训练入口与权重 | 重定向后仓库**完整文件树已核**：无 UniSeg 实现、无 nuScenes 数据集模块/配置；README 把 nuScenes 列为「coming soon」 | 缺源码 |
| **H04** | PMF / EPMF, ICCV 2021 / TPAMI 2024 | nuScenes 训练配置 + 已公开 EPMF ResNet34 nuScenes 权重优先复评 | **`tasks/pmf/config_server_nus.yaml` 与 `main.py` 均存在**（推翻计划中「仅发现评测配置」的旧结论）；权重仅 Drive | 缺权重 SHA、环境不可用 |
| **H05** | NCLR, TPAMI 2025 | 2D–3D 校准预训练 + nuScenes 下游（30ep/val5/skip1） | 预训练 `cfgs/pretrain_ns_minkunet.yaml`、下游 `downstream/train_downstream_semseg.py` + `downstream/configs/cfg/nuscenes_torchsparse.yaml` **均存在**；**预训练权重全部是 `(todo)`** | 缺权重、环境不可用、协议口径 |
| **H06** | Concerto, NeurIPS 2025（Pointcept） | `configs/concerto/*nuscenes-5a-lin.py` + withcolornormal 版；官方权重做下游线性探测 | 两个配置**均存在**；HF `Pointcept/Concerto` 权重文件**存在**；但**哪个 .pth 匹配 5a-lin 的 CheckpointLoader 键未核实**；license **cc-by-nc-4.0（非商业）** | 权重-配置匹配未核实、非商业许可 |
| **H07** | MuDDoS, BMVC 2025 | 先核对纯 nuScenes 条件是否有论文对应指标 | nuScenes **源域训练**配置存在（10ep、linear probing）；论文主线是**跨域 UDA**（ns→sk 等），纯 nuScenes 无对应表项 | 论文口径不符、环境不可用 |
| **H08** | Sonata（Pointcept） | 已有基础模型权重；本轮未核实原生 nuScenes 下游配置 | HF `Pointcept/Sonata` 权重**存在**（`sonata.pth`/`sonata_20251024.pth`，MIT）；`configs/sonata/` **无任何 nuScenes 配置** | 缺下游接口 |

---

## 2　逐条登记

### R09　HilDA（ECCV 2026）— `KTH-RPL/HilDA@ea4f3965`

**已核实（verified）**

1. 预训练配置 `configs/distillation/spunet_vits_2layers_noocc_005.py` **真实存在**，内容与计划一致的部分：
   `epoch=100`、`batch_size=12`（注释写明 total bs in all gpus）、`lr=0.001`、`AdamW(weight_decay=0.005)`、
   `OneCycleLR(pct_start=0.04, cos, div_factor=10, final_div_factor=100)`、`enable_amp=True`。
   backbone `SpUNet-v1m2_distiller_diffuser3_samples`（`base_channels=32`，`channels=(32,64,128,256,256,128,96,96)`），
   `img_backbone=ViT_dino_multi / images_encoder='dinov2_vit_small_p14' / use_cls=True / n=2`，
   `head_3d=mlp(96→384)`，`losses=dict(scalr='scalr', diffusion=1.0, cls=5)`；
   数据集 `NuScenesDataset_distill_3samples`（`sweep_1/2` 的 local+global 两套 0.05 m 网格），
   `data.num_classes=32` 与 16 类 `names` 并存（**待核对**：是否为蒸馏头内部宽度而非评测类数）。
2. README 明确写 **“Weights will be released soon”**（2026-07-05 “Code released”），**没有权重链接**。
3. README 要求先跑 `pointcept/datasets/preprocessing/nuscenes/preprocess_nuscenes_3sweeps_info.py
   --max_sweeps 10 --with_camera` 生成三扫缓存；教师权重 `dinov2_weights/dinov2_vits14_pretrain.pth` 需另行取得。
4. 下游基础配置 `configs/nuscenes/semseg-spunet-v1m1-0-base.py` **存在**：`SpUNet-v1m1`、`epoch=50`、
   `batch_size=12`、`lr=0.002`、`weight_decay=0.005`、CE、0.05 m grid、10 组 TTA（5 scale × 2 flip）；
   **但该文件没有任何加载 HilDA 预训练骨干的入口**（无 `weight=`、无 checkpoint hook、无键映射说明）。
5. 骨干命名不一致：预训练是 `SpUNet-v1m2_distiller_diffuser3_samples`（`base_channels=32`，
   channels `(32,64,128,256,256,128,96,96)`），下游是 `SpUNet-v1m1`（同 channels 但不同 `type`）→
   **参数名映射未核实**，不能假定 `state_dict` 直接可加载。

**阻塞**

- 权重未发布（无 URL、无 SHA、无文件名）。
- 无官方下游"加载 HilDA 骨干"的入口/键映射说明。
- 三扫预处理缓存与 DINOv2-S/14 教师权重都要额外取得（前者需要原始 sweeps 完整并与 train split 对齐）。
- 本机未逐文件探测 `preprocess_nuscenes_3sweeps_info.py`（README 给出命令，文件本身待核）。

**放行条件（需证据）**

1. 官方发布预训练权重（或明确"不发布"）→ 若发布：登记文件名/URL/SHA 与 backnone 键结构。
2. 给出（或本项目审计出）`v1m2_distiller → v1m1` 的显式键映射 + 缺失/多余键记录；若是项目自定加载，
   必须标注为**项目下游实验**，不能称精确官方复现。
3. 三扫缓存可生成（磁盘/时间预算）与 DINOv2-S/14 权重就位，且单帧前向 + 首个更新可跑通。

### R10　LOSC（3DV 2026 Oral）— `valeoai/LOSC@26698c1b`

**已核实（verified）**

1. README 给出完整四段流水线：OpenSeeD 零样本 2D 伪标签（`demo/nuscenes_semseg.py`，需把 `OpenSeed_files/`
   拷进 OpenSeeD `demo/`）→ `auto_annotation.py` 提升到 3D → `augmentation_based_consolidation.py` 与
   时空累积（`accumulate_nuscenes.py`、`annotate_from_accumulation_nuscenes.py`，nuScenes 分 10 片）→
   `annotate_from_mix.py` 合并 → ScaLR 迭代微调。
2. 下游入口 `ScaLR/finetune.py` **存在**（HTTP 200）且已读：参数含 `--dataset`、`--path_dataset`、
   `--config_downstream`、`--config_pretrain`、`--pretrained_ckpt`、`--path_to_labels`、`--linprob`、`--fp16`、
   `--multiprocessing-distributed`；运行时把 `config_pretrain.point_backbone` 的字段合并进 downstream 配置
   （`size_input/input_features/num_neighbors/voxel_size/depth/dim_proj/nb_channels/nb_class/layernorm/
   grid_shape/fov`），并支持 `dataloader.new_grid_shape` / `new_fov` 覆盖。
3. 预训练配置 `ScaLR/configs/pretrain/WI_768_pretrain.yaml` **存在**：WI 768 通道、`depth=48`、
   `dim_proj=[2,1,0]`、`grid_shape=[[256,256],[256,32],[256,32]]`、`fov=[[-64,-64,-8],[64,64,8]]`、
   `num_neighbors=16`、`voxel_size=0.1`、`max_points=20000`、输入 `intensity/xyz/radius`、`nb_class=1024`。
4. 权重：LOSC README 与 ScaLR README 共同给出 ScaLR 预训练权重
   `https://github.com/valeoai/ScaLR/releases/download/v0.1.0/WI_768-DINOv2_ViT_L_14-NS_KI_PD-pretrained.tar.gz`，
   期望落在 `logs/pretraining/WI_768-DINOv2_ViT_L_14-NS_KI_PD/model.pth`；**本次未取得 SHA-256（未下载）**。
5. 仓库**没有 `.gitmodules`**，`ScaLR/` 是树内目录（不是子模块），`ScaLR/finetune.py` 可直接读到。

**未核实 / 矛盾（blocker 证据）**

- README 指向 `ScaLR/configs/downstream/nuscenes/WI_768_finetune_full.yaml` —— **该 commit 下 404**；
  同时试了 `WI_768_finetune.yaml`、上游 ScaLR 的真实命名 `WI_768_finetune_100p.yaml`、`WI_768_linprob.yaml`
  ——**全部 404**。即 README 与冻结 commit 的仓库内容不一致，下游配置的**真实文件名/路径尚未定位**
  （需在服务器 checkout 里 `ls ScaLR/configs/downstream/nuscenes/`）。
  > 顺带证据：上游 `valeoai/ScaLR` 的命名是 `configs/downstream/<dataset>/WI_768_finetune_100p.yaml`，
  > 因此 LOSC 里很可能是改名后的文件，不能凭 README 直接写命令。
- 外部依赖：OpenSeeD + detectron2（编译扩展）+ 教师权重 `model_state_dict_swint_51.2ap.pt`；
  DINOv2 ViT-L/14 权重 `dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth`。
- 环境：ScaLR 要求 `pytorch==1.11.0 + cudatoolkit=11.3` + 外置 `valeoai/WaffleIron`（`pip install -e`）+
  `ScaLR/releases v0.1.0/info_datasets.tar.gz`；与 H100/H800（需 cu118+）不兼容，属**环境不可用**。
- 伪标签生成成本：28130 张训练帧 × 多种增强 + 10 分片时空累积，算力/存储大，且需先确认
  `3D_labels` 的类别映射到 nuScenes 16 类后的评测可比性（开放词汇协议**不与**全监督 16 类直接排名）。

**放行条件**

1. 在冻结 commit 的 checkout 内定位并登记真实 `config_downstream` 路径（或修正 README 差异），附文件内容摘要。
2. 登记 ScaLR 预训练权重与 OpenSeeD 教师权重的 URL + SHA-256（至少预训练权重）。
3. 明确两段的算力/存储预算与本项目授权目录，且给出「伪标签 → 训练」是否全量跑还是子集试点的决定
   （子集 ≠ 论文协议，必须标注）。
4. 独立环境（或确认 cu113 轮子在目标 GPU 上可跑）与首帧伪标签 + 首个训练更新冒烟。
5. 评测口径单独登记（开放词汇 / 16 类映射），不与全监督成绩同表排名。

### H01　2DPASS（ECCV 2022）— `yanx27/2DPASS@80b8646b`

**已核实**

1. 真实配置文件是 `config/2DPASS-nuscenes.yaml`（**存在**）；README 命令写的是
   `config/2DPASS-nuscenese.yaml`（多一个 e）→ **404，属 README 笔误**；规划已预警「文件名拼写差异，以真实文件为准」，本次确认。
2. 配置已读：`max_num_epochs=80`、`SGD lr=0.24`（momentum .9、nesterov、`weight_decay=1e-4`）、
   `batch_size=8`、`num_classes=17`、2D `resize=[400,240]`（ImageNet 归一化）、`lambda_xm=0.05`、
   `lambda_lovasz=1`、`spatial_shape=[1000,1000,70]`、`scale_list=[2,4,8,16,16,16]`、`backbone_2d=resnet34`
   （`pretrained2d=False`）、点范围 `[-50,-50,-4]~[50,50,3]`、`training_size=28130`。
3. `main.py` **存在**且已读：pytorch_lightning + ddp；含 `--baseline_only`（“training without 2D”）、
   `--num_vote`（TTA 票数，>1 时打开 val 的 rotate/transform 增强）、`--test`、`--pretrain2d`、`--fine_tune`；
   test 只支持单卡（`assert num_gpu == 1`）。
4. 参考成绩（README 表）：nuScenes `6scale-128` 76.7 / TTA 79.6；`6scale-256` 78.0 / TTA 80.5
   （作者注明含 val 一起训练 + instance augmentation）。

**阻塞**

- 权重只有 Google Drive **文件夹**链接（无逐文件 URL/文件名/SHA）→ 权重未核实。
- 环境：`spconv-cu111==2.1.16`、`pytorch_lightning==1.3.8`、`torchmetrics==0.5`、torch-scatter、
  `torch>=1.8` ——老 CUDA 栈，H100/H800 需独立环境验证（不能降级现有环境）。
- `SCENE` 级 instance augmentation 与「训练含 val」的口径若沿用，必须与拟合成绩对照时显式标注。

**放行条件**

1. Drive 内权重文件名 + SHA-256 登记（或确认无作者权重，只做自训）。
2. 独立环境冒烟：单帧前向 + 首个 optimizer 更新 + `--num_vote 1` 验证一次。
3. 明确本组对照：原版 vs `--baseline_only`，以及是否启用 instance augmentation / 训练含 val（影响可比性）。

### H02　U2MKD（TPAMI 2024）— `isunLt/U2MKD@d8dfa691`

**已核实**

1. `configs/nuscenes/train/spformer.yaml` **存在**：`train.seed=123`、`num_epochs=25`、`batch_size=3`、
   `dataset.multisweeps.num_sweeps=2`、`in_channel=4`、`model.name=spvcnn_spformer`、`inst_pkl_path` 为硬编码绝对路径。
2. `configs/nuscenes/train/spformer_tsd_full_ours_star.yaml` **存在**：`num_epochs=50`、`batch_size=4`、
   `num_sweeps=2`、`im_drop=3`、`im_cr=0.4`、`criterion=lovasz+kl+mse`（`w_kl=w_feat=1.0`）、
   `model.cr=1.0 / cr_t=2.0`、`teacher_pretrain` 与 `imagenet_pretrain` 均为硬编码绝对路径
   （`/data2/stf/...`、`/data/stf/.../resnet18-5c106cde.pth`）。
3. `train_spformer.py` **存在**且已读：torchpack `dist-run`、`builder.make_*`、`NuScenesTrainer`、
   `MaxSaver('iou/val/vox')`、`Saver(max_to_keep=1)`。
4. **命名与配置不一致已确认**：README/run-dir 用 `ep25 / multisweeps4 / seed123`，但 yaml 是
   **教师 25ep、学生 50ep、2 sweeps**（seed 只在教师 yaml 里为 123）→ 与规划预判一致，「实际超参以 yaml 为准」。
5. 依赖步骤：`prepare_nusc_inst_database.py` 生成 instance 库；SwiftNet ImageNet 权重（Google Drive / 百度网盘）。

**阻塞**

- SwiftNet ImageNet 权重无 SHA、只有网盘（需人工）。
- 学生训练依赖教师产物（`teacher_pretrain` 指向自训 run），属**派生依赖**，必须串行。
- 硬编码绝对路径必须改写（属工程适配，不改协议，但要在记录里写清差异）。
- 环境重：`torch==1.12.1+cu113`、`torchsparse@v1.4.0`、`torchpack`+openmpi/mpi4py、
  `spconv-cu114==2.3.6`、`torch_scatter==2.1.2`、`torch_geometric==1.7.2`、`third_party/SparseTransformer`（sptr）编译。

**放行条件**

1. SwiftNet 权重文件名 + SHA 登记；instance 库可生成。
2. 教师 25ep 训练 → 学生 50ep 的串行计划与产物路径（学生直接读教师 `max-iou-val-vox.pt`）。
3. 独立环境冒烟（sptr/torchsparse 编译通过、单帧前向 + 首个更新）。
4. 与 R02 Volt、其它 2026 任务**互不阻塞**（依赖隔离，规划 §7 第 1 条）。

### H03　UniSeg / OpenPCSeg — `PJLab-ADG/PCSeg` → `BAI-Yeqi/OpenPCSeg@305e5f7c`

**已核实（负结论，证据为完整文件树）**

1. `git ls-remote` 显示 `PJLab-ADG/PCSeg` 与 `BAI-Yeqi/OpenPCSeg` 的 HEAD **完全相同**
   （`305e5f7c…`）→ 重定向成立，两个 URL 是同一个仓库。
2. 用 jsDelivr 包清单拿到**完整文件树**：
   - 数据集模块只有 `pcseg/data/dataset/{semantickitti,waymo,scribblekitti}` —— **没有 nuScenes 数据集类**；
     `pcseg/data/split/nuscenes/*.txt` 只是标签比例划分表。
   - 模型只有 `minkunet / cylinder3d / spvcnn / rpvnet / cenet / fidnet / rangenet / salsanext` —— **没有 UniSeg**。
   - `tools/cfgs/` 下只有 semantic_kitti / waymo 配置，**没有 nuScenes 配置**。
3. README：Supported Methods 列表不含 UniSeg；Supported Benchmark 中 nuScenes 为未勾选；
   Upcoming Features 明确写 “Support NuScenes Dataset”。

**阻塞**：缺源码（重定向后的仓库不含 UniSeg 实现），缺 nuScenes 入口/配置/权重；
历史 commit（重定向前的老分支）未核到含 UniSeg 的版本。

**放行条件**：找到真实含 UniSeg 训练代码的仓库/历史 commit，且该 commit 内有 nuScenes 配置与权重入口
（附文件树证据）。否则维持**不入队**，不用论文名称推定实现存在。

### H04　PMF / EPMF — `ICEORY/PMF@73dc74e5`

**已核实（含对旧结论的修正）**

1. **`tasks/pmf/config_server_nus.yaml` 存在**（HTTP 200）——这**推翻**了规划里
   「本轮实际目录核查仅发现 nuScenes 评测配置」的旧结论：nuScenes **训练**配置确实在仓库里。
   已读参数：nuScenes、`n_epochs=50`、`batch_size=[3,3]`、`lr=0.001`、`lr_decay=0.99`、`warmup_epochs=1`、
   `AdamW(weight_decay=1e-5)`、`base_channels=32`、`img_backbone=resnet34`（`imagenet_pretrained=true`）、
   `nclasses=17`、`gamma=0.5`（perception-aware loss）、`tau=0.7`（置信阈值）、`seed=1`、
   投影 `proj_h/w=896/1600 → proj_ht/wt=512/640`。
2. `tasks/pmf/main.py` **存在**且已读：`PMFNet(pcd_channels=5, img_channels=3, ...)`、`init_distributed_mode`、
   `best_{metric}_model.pth` 保存逻辑（按验证指标逐项存）。
3. 权重：README 给出 **nuScenes-EPMF-ResNet34** 与 SemanticKITTI-PMF-ResNet34 的 Google Drive 文件链接
   （有 URL，但无文件名/SHA）。
4. 参考成绩（README 表）：PMF-ResNet34 nuScenes 76.9、PMF-ResNet50 nuScenes 79.4。

**阻塞**

- Drive 权重无 SHA/文件名；EPMF 与 PMF 的权重语义差异（EPMF 是扩展版）需确认后再当作者权重复评。
- 环境：`python=3.8` + `torch==1.13.1+cu116`（**无 sm_90 内核**）→ H100/H800 不能直接用；
  需独立环境或换 CUDA 轮子（变化必须记录，不能把硬件适配说成协议相同）。
- 输入通道 `pcd_channels=5` 的具体含义（xyz + ？）需按 dataset 代码核对，避免与 DITR 的四通道混淆。

**放行条件**：Drive 权重文件名 + SHA + 与 config 的对应关系；环境冒烟（单帧前向 + 首个更新）；
`tasks/pmf/run.sh` 与 `trainer.py` 的实际入口核对（README 提到但本次未逐文件读）。

### H05　NCLR（TPAMI 2025）— `Eaphan/NCLR@40de8eea`

**已核实**

1. 预训练配置 `cfgs/pretrain_ns_minkunet.yaml` **存在**：`NuscenesDataset`、`IMG 224×416`、
   `POINT_CLOUD_RANGE=±51.2 / -3~1`、`VOXEL_SIZE=0.1`、`MinkUNet34`、`COLLATE=collate_torchsparse`、
   `IN_CHANNELS=1`、`BATCH_SIZE_PER_GPU=10`、`NUM_EPOCHS=50`、`AdamW(lr=0.001, wd=0.001)`；
   另有 `pretrain_ns_spconv.yaml`、`pretrain_ns_spvcnn.yaml`。
2. 下游入口 `downstream/train_downstream_semseg.py` **存在**；配置在
   **`downstream/configs/cfg/nuscenes_torchsparse.yaml`** 与 `nuscenes_minkowski.yaml`
   （裸写 `downstream/cfgs/...` 会 404；hydra 入口是 `downstream/configs/config.yaml`）。
3. README 的下游命令：100% 用 `cfg.downstream.max_epochs=30 val_interval=5 skip_ratio=1`；
   另有 50%/10%/1%/0.1% 标签比例（论文主线是**标签效率**），100% 行 NCLR 72.7 vs Random init 71.2。
4. **权重缺失已确认**：README「Pre-trained models」三处链接全为 `(todo)`
   （nuScenes SR-UNet / SemanticKITTI SR-UNet / SPconv VoxelNet），TODO 列表 “Add pre-trained weights” 未勾选。

**阻塞**：无预训练权重；MinkowskiEngine / torchsparse（仓库带 `Dockerfile`，含 `spconv`、`kitti360` 数据集等）；
下游是标签效率协议，与「全监督 16 类排名」口径必须分开登记；预训练用图像（2D–3D 校准），下游纯点，
输入口径需分账。

**放行条件**：权重发布（或明确自训预训练预算）；环境冒烟；协议登记（100% 全监督 vs 标签效率分表）。

### H06　Concerto（NeurIPS 2025，Pointcept）— `Pointcept/Pointcept@77f87abe`

**已核实**

1. `configs/concerto/semseg-ptv3-large-v1m1-nuscenes-5a-lin.py` **存在**且已读：`PT-v3m2` 骨干、
   `in_channels=9`、`freeze_backbone=True`、`epoch=50`、`batch_size=64`、`AdamW(lr=0.002, block 0.0002)`、
   `weight_decay=0.005`、`OneCycle(pct_start=0.04, div10, final_div100)`、`grid_size=0.01`、
   `NuScenesColorNormalDataset`（**color + normal**）、10 组 TTA；hook
   `CheckpointLoader(keywords="module.student.backbone", replacement="module.backbone")`。
2. `configs/concerto/semseg-ptv3-large-v1m1-nuscenes-5a-withcolornormal-lin.py` **存在**
   （计划提到的 withcolornormal 版本属实，二者并存）。
3. 权重：HF `Pointcept/Concerto` **存在**，文件含 `concerto_tiny/small/base/large.pth`、
   `concerto_base_origin.pth`、`concerto_base_siglip.pth`、`concerto_large_outdoor.pth`、
   `concerto_large_linear_prob_head_sc.pth`、`pretrain-concerto-v1m1-2-large-video.pth`；
   卡面说明：**默认 large/base/small/tiny 是下一工作 Utonia 的预发布版**（可在缺 color/normal 时置零使用），
   **原始 Concerto 是 `concerto_base_origin.pth`**；`concerto_large_outdoor.pth` 为「户外配方」权重；
   license **cc-by-nc-4.0（非商业）**。

**未核实 / 阻塞**

- 哪个 `.pth` 与 `5a-lin` 的 `CheckpointLoader` 键（`module.student.backbone`）匹配 → **未核实**；
  若用 `concerto_large.pth`（Utonia 预发布版）就不是 Concerto 原模型，属**误标风险**。
- 预训练语料是否包含 nuScenes/户外数据（`concerto_large_outdoor`）→ **泄漏风险需分账**。
- **cc-by-nc-4.0 非商业**：本项目使用范围需确认。
- 输入含 color+normal，不能称「纯点」；与 DITR 的点云输入口径不同。

**放行条件**：逐文件核对 checkpoint 键结构与 5a-lin 期望（写缺失/多余键记录）；写明该权重的训练域；
确认非商业许可可用于本项目；决定 5a-lin 与 withcolornormal 两版各跑哪一组。

### H07　MuDDoS（BMVC 2025）— `valeoai/muddos@f6c2bac6`

**已核实**

1. README：任务是**域迁移（UDA）**——联合多模态蒸馏（`--dataset merged_datasets_ns_sk` 等）→
   源域训练（`configs/source_training/$DATASET_NAME/WI_768_linprob_no_intensity.yaml`）→
   自训练（`self_training.py --setting ns2sk`）。
2. `configs/source_training/nuscenes/WI_768_linprob_no_intensity.yaml` **存在**：`classif.nb_class=16`、
   `batch_size=8`、`max_points=20000`、`lr=.001`、`wd=.003`、`max_epoch=10`、`epoch_warmup=1`、
   `layer_decay=null`、`lovasz=1.0`；入口带 `--mlp_classif --linprob`。
3. 权重：WI-48-768（DINOv2 ViT-L/14 蒸馏，ns+SemKITTI 训练）Google Drive 链接（无 SHA）；
   教师 DINOv2 ViT-L/14 从 `dl.fbaipublicfiles.com` 下载。
4. README 要求 `git clone https://github.com/valeoai/muddos_dev` —— 而当前仓库是 `valeoai/muddos`，
   两处命名不一致（README 可能未更新，需要核）。

**阻塞**：论文口径是跨域（ns→sk 等四种 setting），**纯 nuScenes 无对应表项** → 不能当全监督 16 类基线复现；
环境 `torch==1.11.0 + cudatoolkit=11.3` + 外置 WaffleIron + `info_datasets.tar.gz`；权重无 SHA。

**放行条件**：从论文正文确认是否有 nuScenes-only 表项；若只做「nuScenes 源域全监督」，必须登记为
**项目自定任务**（不是论文复现）；环境与权重 SHA 就位。

### H08　Sonata（Pointcept）— `Pointcept/Pointcept@77f87abe`

**已核实**

1. 权重：HF `Pointcept/Sonata` **存在**（`sonata.pth`、`sonata_20251024.pth`，license MIT）→
   计划所说「已有基础模型权重可用」属实。
2. **配置否定（完整文件树）：`configs/sonata/` 下全部是 scannet / scannet200 / scannetpp / s3dis / aeo
   的 `pretrain-`/`semseg-`/`insseg-` 配置，没有任何 nuScenes 配置**；`configs/nuscenes/` 也没有 sonata 项；
   仅有 `configs/scannet/semseg-pt-v3m2-0-sonata-scratch.py` 与 `pointcept/models/sonata/README.md`。

**阻塞**：缺原生 nuScenes 下游配置/协议（本轮未核实到）；只能做项目自定下游。

**放行条件**：官方（或 `models/sonata/README.md`）给出 nuScenes 下游配置与选模/评测协议；否则若要用，
必须新建配置并明确标注「项目自定下游实验，非 Sonata 官方复现」，且与 R07 Utonia 的输入口径分开登记。

---

## 3　阻塞原因归类（供队列总表过滤）

| 类型 | ID | 说明 |
|---|---|---|
| 缺权重（未发布） | R09, H05 | 论文承诺开源但当前 commit 无权重（HilDA “will be released soon”；NCLR 全为 `(todo)`） |
| 缺权重（仅网盘/Drive，无 SHA） | H01, H02, H04, H07 | 有下载入口但拿不到文件名+SHA，无法在服务器固定版本 |
| 缺下游配置/入口定位 | R10, H08, H06(部分) | R10 README 配置路径 404；H08 无 nuScenes 配置；H06 权重与配置键的匹配未核实 |
| 缺源码（重定向后无实现） | H03 | 重定向仓库不含 UniSeg，也不含 nuScenes |
| 论文口径不符 | H07 | 主线是跨域 UDA，纯 nuScenes 无对应指标 |
| 环境不可用（老 CUDA 栈） | R10, H01, H02, H04, H05, H07 | cu111/cu113/cu116 轮子 + 老 torch/lightning + 自定义算子编译，H100/H800 需独立环境 |
| 数据/预处理额外成本 | R09（三扫缓存）、R10（伪标签全量+10 分片累积）、H02（instance 库） | 都要先产出中间数据 |
| 许可限制 | H06 | cc-by-nc-4.0 非商业 |

**共同前提（任何一条放行都要满足）**：固定 commit（本文件已给）+ 权重 URL/SHA + 环境冒烟（单帧前向 +
首个 optimizer 更新）+ 真实数据读取冒烟；缺一不启动，失败时记录具体错误而不是绕过（规划 §7 第 3 条）。

---

## 4　`STATUS.json`

结构化登记，字段：`id / paper / venue / repo / repo_head / plan_task / plan_protocol_summary /
verified_facts[{claim, evidence, url, verified}] / blockers[{code, detail}] / release_conditions[] /
queue_state`。`verified: false` 的条目即「待核实」，不得在队列总表里当成已具备条件。

维护方式：本文件与 `STATUS.json` 同步更新；**不放训练入口、不放协议 JSON、不写未核实的配置值**。
本目录不产生任何科研成绩。
