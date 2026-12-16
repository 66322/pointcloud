# 外部资源与数据准备

基线使用 [官方 PTv3 完整复现](../../../PTV3_OFFICIAL_PARITY_AUDIT.md) 的 80.62%（作者 50 轮协议、完整分片、十组 TTA）。内部两轮 Batch 6 与作者权重结果分别记账。优先从 `litept_repro`、`pointcloud_ptv3_official`、`pointcloud_data`、共享 HF/Torch 缓存和已登记 `paths.json` 定位实际可用资产。`unset` 只表示当时未登记。运行了小额路径探查后，再决定需要下载的条目。

## 一次发现资源与检查登记

在独立检出根执行下列命令。它扫描固定项目目录和已登记的项目内缓存，限制深度和每个根的条目。默认 stdout 为精简候选，`--json` 为详细根、路径、大小及可核仓库 HEAD。发现结果只说明候选或已登记路径，联网、下载、权重 SHA、环境、CPU 接口、真实 GPU、训练和正式评测分别由相应证据更新。即使某个候选未出现在预算内，也优先报告未发现并按已知路径再查。

```bash
cd "$lab"
base=/home/jovyan/zzx/pointcloud
paths="$base/runs/phase4_full_20261130_r01/paths.json"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 15 ionice -c 3 python -B -m pointcloud_lab.resource_discovery --registry "$paths"
# 可选保存详细元数据，仅写新 workspace 文件。
mkdir -p "$base/workspace/tmp"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 15 ionice -c 3 python -B -m pointcloud_lab.resource_discovery --registry "$paths" --json \
  >"$base/workspace/tmp/resources_$(date -u +%Y%m%d_%H%M%S).json"
```

输出候选后，将经过检查的实际路径只登记在下一轮独立 `paths` 副本，已有原位资产优先复用。SHAs、许可和隔离环境按下表及下载命令逐个核。资产或 ABI 未找到时留作资源阻塞。当前 Conda 与运行中的注册表继续服务原队列。CV CUDA 编译、VINO panoptic 法向预处理和大批权重下载留到单独批准的低负载窗口。

## 点云主干

| 资源 | 固定源码、权重与成本 | 数据和接入边界 |
| --- | --- | --- |
| PTv3 原协议 | Pointcept `72a799353c568c29a3365c02a15129ebe7fe637a`；作者权重/配置和自训权重各有 SHA 和终态。点主干约 46.2M。 | nuScenes keyframe 原始 Nx5，训练读取 XYZ＋强度，Torch 2.5.x/cu124 + spconv/FlashAttention/torch-scatter。官方复现与 DITR 点＋RGB 有各自配置。 [协议和资产](../../../PTV3_OFFICIAL_PARITY_AUDIT.md) |
| LitePT-S | `prs-eth/LitePT@436d04801c8151faebe66a1b2d368a9711e7e6aa`，独立官方 nuScenes 权重 152,723,619 bytes、SHA `95f151f6edcfbf315cd06df6afd261f2a2fde300d3c693dd26b1305d642ecc30`。参数和延迟在选定输入及尺度实测；作者 nuScenes 表约 13–14M。 | 当前同协议从零的纯点、RGB 晚融合和 C-Fast 已有配置。XYZ＋强度四通道。作者 Torch 2.4.1/cu124，项目 ABI 候选 2.5.1/cu124；查 spconv/cumm、FlashAttention、torch-scatter、PointRoPE 和 sm_90。作者权重留给独立复评。 [资源核验与下载](../../../PROPOSAL_RUNBOOK.md#litept-算子检查与真实单帧冒烟) · [作者仓库](https://github.com/prs-eth/LitePT) |
| Volt 作者实现，P203 | `YilmazKadir/Volt@8dcd608a4d9e75e17005b85c65f8517f2cf9be50`。S/B 约 23.7M/87.7M，较大帧全局注意力必须测端到端延迟、最大 token 与峰值显存。官方 nuScenes 监督 checkpoint 已列于下文。 | 作者 nuScenes 单集蒸馏配置 XYZ＋强度四通道、16 类；独立按作者 `uv.lock`、Python 3.12/CUDA 12.6 和 Pointcept 扩展做 ABI 验证。作者原协议复评候选，项目尚无独立监督 Volt 在线融合臂。与 VINO 的七通道预训练资产分开。 [作者源码与配置](https://github.com/YilmazKadir/Volt/tree/8dcd608a4d9e75e17005b85c65f8517f2cf9be50) |
| VINO，P209 | `AdrianKruse/VINO@16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2`。两份户外 checkpoint 各 343,119,145 bytes，stage1/stage2 的 SHA 不同。全局注意力随帧 token 增加有明显代价。 | 原生索引需要 nuScenes LiDARSeg、panoptic 和作者法向预处理。项目 XYZ 作为空间坐标，七维特征为强度＋法向外积的六个分量。独立 Python 3.12、Torch 2.8.0/cu126、FlashAttention、spconv-cu126、torch-scatter、pointops、pointgroup_ops、pointseg；复用作者 lock。项目三对先用冻结 Volt，随机也是同构冻结，RGB 用独立冻结 DINOv2-S/14。项目新增同构微调继续使用原权重和独立环境，需同臂 Batch 6 H800 首步。作者原生线性探针、作者原生端到端与项目在线对照分别登记。 [SHA、预处理及命令](../../../PROPOSAL_RUNBOOK.md#vino-环境数据和已核验发布摘要) · [作者仓库](https://github.com/AdrianKruse/VINO/tree/16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2) |
| Sonata-S、Concerto Base、Utonia Tiny | 统一入口 `Pointcept/PointTransformerV3@4e277e6802eb3a6299fd71f707394d918b96f5fc`。预训练分别 154,699,705 / 433,990,557 / 37,390,848 bytes，合计约 626 MB。参数量以加载后的 encoder 计数，文件大小用于估计 I/O。 | B8 使用其作者变换和 inverse，输入几何 XYZ，RGB/normal 位置目前填中性值，项目不使用强度、真实法向或在线 RGB。每个 preset 配同结构同种子冻结随机臂、只训练读出头。Python ≥3.10、Torch ≥2.10 和匹配 Triton/CUDA，依实际 preset 核扩展，使用独立环境。 [作者 preset](https://github.com/Pointcept/PointTransformerV3/blob/4e277e6802eb3a6299fd71f707394d918b96f5fc/src/point_transformer_v3/presets.py) |
| MixPT-S，P202 | 作者项目页 Code TBU。外部约 14.1M，固定 TZ 序列、窗口/池化全局交替；论文 nuScenes 无 TTA 80.6、A6000 体素化整模型前向约 19.2 ms。暂无可固定作者资产。 | 对应 `STAGE2-PT-01` 和 C-Fast。待公布源码、nuScenes 配置、许可、PointRoPE/FlashAttention/spconv ABI 再登记真实输入和 H800 配对。 [作者项目](https://minkyunseo.github.io/MixPT/) |
| DOS，P210 | AAAI 论文确认可见点软图与 Zipf 原型蒸馏，未核到可固定的作者代码和 nuScenes 权重。 | 先保留 B8 冻结对照与跨域预训练研究映射，待公开资产才登记 ABI 和输入通道。 [原论文](https://ojs.aaai.org/index.php/AAAI/article/download/39030/42992) |
| PhasorPT，P201 | 论文约 22.6M，连续相位池化、反池化和 value-rotating attention。未核验到可固定官方代码/权重。 | 对应 B7 的几何表达、B9 强纯点和 OPR 的采样问题。作者非卷积骨干及可选稀疏卷积教师与本项目小几何分支不同。等作者配置再核点属性、注意力后端和训练代价。 [作者预印本](https://arxiv.org/abs/2611.37160) |

B8 权重固定复查清单。Sonata 使用 `facebook/sonata`，按模型库许可和访问条件；Concerto 与 Utonia 按各自非商业及研究条款。

| Preset | 发布修订 / 文件 | SHA-256 |
| --- | --- | --- |
| `sonata_small` | `facebook/sonata@df99897472c09f91ba9288da0a034aacffc0b010` / `sonata_small.pth` | `ee5dae277dde1d164499579a6b17d0bd38df4e4286b0f1ba21a82f8cc14270d1` |
| `concerto_origin` | `Pointcept/Concerto@efc130718a564eba0ce4899318f3c20b19d9c752` / `concerto_base_origin.pth` | `734ec9cfa7924e9d268c4af697e39dcd22469aa64205b448a9d79634e78c2a89` |
| `utonia_tiny` | `Pointcept/Utonia@9457f025e36c7001ee962a542f0d27a5b600e1e7` / `utonia_tiny.pth` | `e49a1944403d4ec3df459537fb7d5b132326736d0ebdb7c5a74868f3fa50d137` |

Volt 发布修订 `KadirYilmaz/Volt@89bd38832843a99c18b37a7c6a4d20183809a645`。以下是包含分割权重的作者实验产物，按对应的作者配置严格加载。先核已有缓存，按需要只准备一份。 [作者发布元数据](https://huggingface.co/api/models/KadirYilmaz/Volt/revision/89bd38832843a99c18b37a7c6a4d20183809a645?blobs=true)

| 作者 nuScenes 实验 | 路径前缀（后缀 `/nuscenes/model/model_last.pth`） | 字节 / SHA-256 |
| --- | --- | --- |
| Volt-S 单集 | `Volt_experiments/single_dataset` | 377,786,589 / `c7b33977cc5e32b931faf32997b974bf9387152831f563e333620ee2e89af5ef` |
| Volt-S 多集 | `Volt_experiments/joint_training_small` | 377,967,245 / `be15ccf68b71e1705c46203e52a11d4163dd88ada8a1fe2aa5f9d51c8c38b4e6` |
| Volt-B 多集 | `Volt_experiments/joint_training_base` | 1,502,192,863 / `64448e0f659330e034086817ef426727bd2a58087145e2fc7b6f3d6e2f63d72c` |

## 视觉与增强

| 资源 | 身份、输入输出与许可 | 依赖及本项目对照 |
| --- | --- | --- |
| DINOv2 | `facebookresearch/dinov2@7764ea0f912e53c92e82eb78a2a1631e92725fc8`。官方下载 S/B/L/g patch14，通道 384/768/1024/1536；有无 register 的架构严格区分。权重见作者模型表，DINOv2-L 以现有项目兼容文件的 SHA 和键名为准。HF `facebook/dinov2-large@47b73eefe95e8d44ec3623f8890bd894b6ea2d6c`/`model.safetensors` SHA `399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23` 属 Transformers 键名，导入当前 DITR 须显式核对。 | 优先复用 DINOv2-L 的同权 Control；S14 另有已固定 timm 权重；g/14-register 在 `STAGE2-IMG-01`。 [作者权重目录](https://github.com/facebookresearch/dinov2#pretrained-models) · [固定加载器与各尺寸官方下载规则](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/hub/backbones.py) |
| DINOv3 | `facebookresearch/dinov3@6876159a11b4df116f30f667f8c9888617df0751`。目标 L/16 输出 1024 通道，原始 patch16，授权后选作者校验和真实文件。 | 既有适配按各架构实际 patch 及网格换算，冻结比较用匹配尺寸和投影预算。授权及 SHA 留在独立注册。 [作者访问入口](https://github.com/facebookresearch/dinov3) |
| AnchorUp | `KotaroHorikawa/AnchorUp@8e899109dab1d6f09577b9c81923a34eac4633f2`，发布 `anchorup-bilinear-d128-25k.pth`，683,236 bytes、SHA `5f0deb4d14bab3088bde642c8649eb2a36b92e6d0d346d2ee4f5d1375441805c`。本项目 L/14 特征 1024→1024，378×672 图像、2× 后 54×96 网格。 | 先在隔离环境验 NATTEN 导入及真实后传；原 DITR、等网格线性已完成，方法待真机。 [发布](https://github.com/KotaroHorikawa/AnchorUp/releases/tag/weights) · [预检](../../../PROPOSAL_RUNBOOK.md#增量资源与真实首步) |
| FreqFusion | `Linwei-Chen/FreqFusion@3fb0c70637a3c194fb74294d3ce4681958b26241`，模块接收高低分辨率输入、本项目按协议桥接 1024 通道。任务模块使用随机初始化与项目监督，不需要作者其他任务 checkpoint。 | MMCV CARAFE 与实际 Torch/CUDA/SM90 ABI；作者模块、作者模块加投影光轴深度保护、双线性双路对照分别保留。匹配线性已完成。 [源码](https://github.com/Linwei-Chen/FreqFusion/tree/3fb0c70637a3c194fb74294d3ce4681958b26241) |
| AnyUp | `wimmerth/anyup@351807a9c4287368732cc247f26c7c81c9139af4`，项目固定论文 release 权重。架构经图像引导恢复输入特征通道，保留 1024 通道 DINOv2-L。 | 核论文发布件摘要、Python/Torch 和该版本窗口注意力依赖。官方 AnyUp 和项目近似不同。 [固定版本、URL 与 SHA](../../../PROPOSAL_RUNBOOK.md#官方-anyup-与-dinov3-资源) |
| Rein | `w1oves/Rein@38b688ea7236b0aa58d1186dcaf37a240816bd81`，作者 `simple_reins` 1024→1024；现臂以同 DINOv2-L 训练适配器。 | 项目简化 token Adapter 单列；作者域适配任务整权重不作为当前臂初始化。 [官方 Rein 及版本](../../../PROPOSAL_RUNBOOK.md#官方-freqfusion-与-rein-资源) |
| UPLiFT、JAFAR、LoftUp | 固定源码和权重在 `scripts/prepare_s14_upsamplers.sh`。三项现成匹配权重用 DINOv2-S/14 384→384；通过相同冻结 384→1024 接口桥接 DITR，保持特征网格 16→32。 | 脚本固定 HF revision 或发布资产 SHA，走各自 Torch/NATTEN/PyTorch 接口；缺正式 L/14 权重、未严格加载的实验不得记为 L/14。直接对照同 S/14 encoder 和同网格线性。 [匹配上采样协议](../../../PROPOSAL_RUNBOOK.md#upliftjafar-和-loftup-的匹配上采样对照) · [固定清单](../../../../scripts/prepare_s14_upsamplers.sh) |

## 数据路径登记与小额 CPU 预检

| 数据 | 最小检查及划分 | 全量验收证据 |
| --- | --- | --- |
| nuScenes | 根须含 `info/nuscenes_infos_10sweeps_{train,val}.pkl`，`raw/samples/LIDAR_TOP`、六个相机、`raw/lidarseg/v1.0-trainval` 和官方元数据。VINO 额外 `panoptic/v1.0-trainval`。 | 固定项目 28,130 train / 6,019 val keyframe，用 LiDAR token 核对点数和原序、时间戳标定、笛卡尔投影、label 映射与相机条件。相机监督的点投影只覆盖对应可见点，其来源是逐点人工语义标签；新缓存按该映射验明。 [nuScenes 官方](https://www.nuscenes.org/nuscenes) |
| SemanticKITTI | 注册 `semantickitti_root` 与有必要时独立 `semantickitti_color_root`，支持 `dataset/sequences`、`sequences` 或数字序列根；`08` 需 `velodyne`、`labels`、`calib.txt`、左 `image_2`。 | 00–07、09–10 train 19,130、08 val 4,071、11–21 test 20,351；测试标签密封。原始 Nx4；标签低 16 位语义/高 16 位实例，按原生 19 类或另审跨库映射。检查 `times.txt` 数量与 point/label 对应，不以图像数代替验证完整性。 [作者数据](http://www.semantic-kitti.org/dataset.html) · [项目完整目录检查](../../../PROPOSAL_RUNBOOK.md#自主基础网络实验) |
| SemanticSTF | 注册 `semanticstf_root`，官方名单、`val/velodyne`、`val/labels`、`val/images` 与 `calib` 左相机内外参。 | train 1,326 / val 250 / test 500；用实际官方验证名单天气分组、Nx5（读取 XYZ 与强度）、原点 label 长度、左图尺寸与原始点序。原生 19 类与 STF→nuScenes 共同 9 类分别报可映射点数；边界和覆盖记录原点分母。 [发布源](https://github.com/xiaoaoran/SemanticSTF) · [项目命令](../../../PROPOSAL_RUNBOOK.md#semanticstf-真实天气验证) |
| 其他数据 | 目录、缓存、license、split 与资产所有权先审。 | 明确相机数、原点和时序，建立可比较映射后才入项目。Waymo 当前未有本机合格数据证据。 |

已实现的异构入口支持固定六相机 nuScenes，以及原生单左相机 KITTI/STF；各批次审 `cam_valid_mask`、投影有效性、原点顺序和类别映射。不要把一张图重复六次。已登记硬编码六相机的候选（尤其 VINO 六相机项目臂）须过单相机真实接口检查再扩库。

```bash
cd "$lab"
frozen=/home/jovyan/zzx/pointcloud/runs/phase4_full_20261130_r01
receipt=records/server_uploads/phase4_full_20261130_r01/20261206_073551_472107_UTC/progress.json
# 用目录审计找到并核实的绝对路径填写下列两个变量。
sk='/home/jovyan/zzx/pointcloud_data/<已核实的 SemanticKITTI 根>'
stf='/home/jovyan/zzx/pointcloud_data/<已核实的 SemanticSTF 根>'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  nice -n 15 ionice -c 3 python -B -m pointcloud_lab.resource_audit \
  --progress "$receipt" --paths "$frozen/paths.json" \
  --candidate "semantickitti_root=$sk" --candidate "semanticstf_root=$stf" --sample-datasets
```

SK 图像单独归档时再传 `--candidate "semantickitti_color_root=$sk_color"`。输出有路径状态、实际点数、已映射标签数和几何覆盖。本地 Windows 已从已授权数据解码 SK `08_000000`（123,389 点、116,465 有效标签、19,961 点覆盖，16.18%）和 STF `2018-02-04_11-20-41_00000`（111,392 点、34,459 common9 有效标签、8,070 点覆盖，7.24%）。这是两帧的输入验证；整库服务器数据仍按官方清单核验。

对于只读的 SK 全目录验收，保留独立注册表并在低负载时运行 `python -B -m pointcloud_lab.semantic_kitti_benchmark inventory --paths "$paths"`，同时审输出的 `ready` 与细项，不以文件名数量替代点序验收。配置修改只在后续独立检出的本地注册表复制后进行。完整 inventory、tar 解包、VINO 法向预处理、下载和扩展编译等可能显著占磁盘、CPU 与内存带宽，放到低负载或优先池结束后经用户确认执行。可先做本地目录元数据、单帧和固定版本校验。

## 整库验收与准备命令

SemanticKITTI 使用已有官方序列 inventory，SemanticSTF 工具验证官方 train/val/test 清单、标定、尺寸、点记录／标签字节数。附加 `--contents` 才读取 STF 点、标签内容并校验 PNG，报告有效 9 类及几何覆盖。FPS 或异构模型资格以独立真帧和正式 GPU 回执判断。

```bash
nice -n 15 ionice -c 3 python -B -m pointcloud_lab.dataset_inventory semantickitti --root "$sk"
nice -n 15 ionice -c 3 python -B -m pointcloud_lab.dataset_inventory semanticstf --root "$stf"
# 大量内容检查适合较空闲时段。先做官方 val 250 帧。
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' nice -n 15 ionice -c 3 \
  python -B -m pointcloud_lab.dataset_inventory semanticstf --root "$stf" --split val --contents
```

Windows 本地 STF 已通过 1,326/250/500 全布局检查，250 帧验证集另通过内容检查。共 11,830,742 原始点、7,330,002 共同类别有效标签、936,178 点在左相机几何视野（7.91%）。SK 本地样本仅用于 08 首帧接口，全库验收需服务器真实路径。

```bash
base=/home/jovyan/zzx/pointcloud
cd "$lab"
# 优先验证原位资产。已有权重时可加 --author-weight "$litept_weight"。
python -B -m scripts.check_litept_resources --repo "$litept_repo"
python -B -m scripts.check_research_upsamplers anchorup --paths "$paths"
python -B -m scripts.check_research_upsamplers freqfusion --paths "$paths"
# 使用独立 Pointcept 解释器，已有文件只计算摘要。
"$pointcept_python" -B -m pointcloud_lab.prepare_point_probe \
  --repo "$pointcept_repo" --preset sonata_small --existing-weight "$sonata_weight"
# 只有缺失时才下载，固定缓存与工作空间，打印新注册项。
"$pointcept_python" -B -m pointcloud_lab.prepare_point_probe \
  --repo "$pointcept_repo" --preset concerto_origin --workspace "$base/workspace"
bash scripts/prepare_s14_upsamplers.sh dinov2
bash scripts/prepare_s14_upsamplers.sh uplift
bash scripts/prepare_s14_upsamplers.sh jafar
bash scripts/prepare_s14_upsamplers.sh loftup
```

如确需下载 Volt-S 单集，用下列固定文件和摘要。`hf` 通过已授权的独立环境执行，保留旧文件、只对匹配文件计算摘要，配置同一发布实验目录的配置后才做作者协议预检。

```bash
base=/home/jovyan/zzx/pointcloud
dst="$base/workspace/resources/volt/single_dataset"
file=Volt_experiments/single_dataset/nuscenes/model/model_last.pth
mkdir -p "$dst" "$base/workspace/tmp"
if test ! -f "$dst/$file"; then
  HF_HOME="$base/workspace/resources/volt/hf" TMPDIR="$base/workspace/tmp" \
    hf download KadirYilmaz/Volt "$file" --revision 89bd38832843a99c18b37a7c6a4d20183809a645 --local-dir "$dst"
fi
printf '%s  %s\n' c7b33977cc5e32b931faf32997b974bf9387152831f563e333620ee2e89af5ef "$dst/$file" | sha256sum -c -
```

VINO 源码、缓存、环境统一沿 [隔离安装和权重命令](../../../PROPOSAL_RUNBOOK.md#vino-环境数据和已核验发布摘要)，先只读发现原位源码、权重和已处理索引，并检查独立解释器。CUDA 安装和首步分别立回执。当前 DITR Conda 的锁定环境供活动任务继续使用。后续真正派发须经 [自然调度边界](../../../CONTINUOUS_CAMPAIGN_RUNBOOK.md#优先池自然停点的独立接续) 和候选组门槛。
## December 服务器资源登记

使用 [连续队列独立检出](../../../CONTINUOUS_CAMPAIGN_RUNBOOK.md#12-月重设计与已有候选的连续队列) 中的解释器。注册入口可以发现 `workspace/third_party` 中的六份固定源码。仅已通过固定提交或权重摘要检查的资产进入新的注册表。宿主检查分别报告 LitePT/PointROPE、AnchorUp/NATTEN 和 FreqFusion 的 MMCV CARAFE 导入状态。H800 前后向由独立队列的真实首步验证。

- LitePT 从零训练用作者源码及当前 Torch ABI 的 spconv、FlashAttention、torch-scatter、PointROPE。记录 Python 回退与 CUDA 扩展的实际区别。`litept_author_weight` 仅用于独立复评。
- `research_resources` 原位核验 `sonata_small_weight`、`concerto_origin_weight`、`utonia_tiny_weight` 和 `litept_author_weight` 的登记大小与 SHA-256。上述文件来自已准备资源，登记过程复用原位权重。点基础模型保持独立的 Torch ≥2.10 环境及冻结预训练/随机匹配臂。Batch 2 公平对照与实际显存、有效更新和调度验收在独立授权中完成。
- AnchorUp 固定作者权重走 CPU 严格加载，再用登记的 CUDA NATTEN 运行首步。FreqFusion 在宿主检查需要实际解析到编译的 CARAFE。项目深度保护臂和作者模块各自走现有入口。
- DINOv2-g/14 使用作者 register 版下载 URL。项目记录的 4,546,140,349 字节及 SHA-256 由两份相同的 LFS 元数据交叉核对。DINOv3 权重需登记用户取得的授权资产路径和可信完整 SHA-256。PointTransformerV3 源码齐全不代表旧 Batch 2 探针已获得本轮授权。 [DINOv2 作者仓](https://github.com/facebookresearch/dinov2#pretrained-models) · [LFS 元数据一](https://huggingface.co/WiserZhou/DINOv2/commit/28222eebc783f9b7a6fa4fb044cf689b62e5f05d) · [LFS 元数据二](https://huggingface.co/jaychempan/dinov2/blob/15e2a2c64852ecb14bb4fc28470bc9472bc9bd39/dinov2_vitg14_reg4_pretrain.pth)

正在进行的 DINOv2-g 下载先让原下载进程完成，再用注册入口验收。若后续需要用项目入口下载，用新注册表并显式加 `--fetch dinov2_vitg14_reg_weight`。入口对同目录的 `.part` 续传，摘要匹配后才写最终文件名。正式目标已有文件时保留其字节。代理可通过当前命令的 `HTTPS_PROXY` 或 `--proxy` 提供，按服务器已获准的出口选择。可用 `--asset KEY=/绝对路径` 登记已经在原位的资源。本流程不安装或升级依赖。若宿主导入失败，将相关方法留到与作者算子匹配的独立解释器，再重跑 CPU 审计和出具 H800 回执。
