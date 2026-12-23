# 数据集存放与按需补齐

2026-12-23 起按本页约定放置新增数据。先查 [服务器清单](../records/server_uploads/resources/20261223/README.md) 和 [补查结果](../records/server_uploads/resources/20261223/checks.json)。已有训练路径和链接保留原位，路径变化只写入独立的本机配置，不覆盖运行中的配置或改动历史回执。

## 统一位置

下文从服务器上包含 `pointcloud/` 和 `pointcloud_data/` 的目录起算。后者是唯一新增数据集根目录。项目代码仓库、实验 runs、模型缓存和用户家目录均不作为新的数据集目录。

| 用途 | 数据根下的路径 | 使用约定 |
|---|---|---|
| 下载与解包中 | `staging/<数据集>/<版本或子集>/` | 断点用 .part，解压到独立临时目录。 |
| 发布包 | `archives/<数据集>/<版本或子集>/` | 优先复用已有同版压缩包。压缩包存在不等于通过解压检查。 |
| 原始数据 | `raw/<数据集>/<版本或子集>/` | 完成检查后提供给加载器。保留 nuScenes 原有大小写及链接。 |
| 预处理结果 | `processed/<数据集>/<方法或版本>/` | 新的 Pointcept 转换结果放这里。既有 S3DIS_Pointcept、ScanNet_Pointcept 保留。 |
| 数据说明 | `manifests/<数据集>/<版本或子集>/` | 记录来源、文件大小、发布校验值、划分与检查日期。不要保存账号、临时签名或令牌。 |

新增第三方权重使用 `pointcloud/external/weights/<模型>/`。保留已有 workspace/resources、HF 缓存和各复现目录，训练产物留在各自 runs。旧批处理入口 `prepare_batch_assets.py --semanticstf` 还会准备其他资源，且按历史路径仅提取验证集和标定。新增数据请用下文的独立命令。

## 服务器手动执行

在有权限的服务器终端运行。只需一份 [脚本](../scripts/complete_server_resources.py)，使用 Python 3.9+ 标准库和 curl，不依赖训练环境。若在独立检出下运行，先将下方 `S` 改为脚本绝对路径。默认只显示可用空间。单次选一个任务，避免多个进程写同一断点，大包请避开训练 I/O 高峰。

```bash
cd /home/jovyan/zzx
S="$PWD/pointcloud/scripts/complete_server_resources.py"
python -B "$S" status
```

| 按需执行 | 输入与输出 |
|---|---|
| `python -B "$S" volt` | 续传 Volt 主权重，校验 377786589 字节及 SHA-256，得到 `pointcloud/external/weights/Volt/model_best.pth`。无需另下教师。 |
| `python -B "$S" vavit` | 续传 VaViT 包，核对 637386490 字节、gzip 完整性，提取唯一的 ckpt_best.pth 和 ckpt_last.pth 到 `pointcloud/external/weights/VaViT/`。项目没有发布方 SHA-256。 |
| `python -B "$S" stf` | 可选。仅用已有 `pointcloud/data/archives/SemanticSTF.zip`，按项目 SHA-256 校验后解压、核对三划分和标定，写入 `pointcloud_data/raw/SemanticSTF/2023/`。2023 是本项目归档标签。单做验证可先沿用现有 val。 |
| `python -B "$S" kitti` | 获取并解压 SemanticKITTI 所需四包，检查 22 个序列的时间表、标定关键字段、逐帧点云与左彩色图，以及 00–10 的标签长度。输出到 `pointcloud_data/raw/SemanticKITTI/odometry/`。 |
| `python -B "$S" whu-mls` 或 `python -B "$S" whu-als` | 选择车载 MLS 或机载 ALS 的官方单 ZIP。分别解压到 `pointcloud_data/raw/WHU-Urban-3D/MLS/` 或 `ALS/`。仅检查 ZIP 完整性和候选文件，仍需按官方划分核实。 |

### ROADVIEW5k（可选，按需下载）

仅检查了授权分享包首尾及 ZIP 中央目录。未在服务器下载整包，未确认单个样本内容。链接只在终端隐藏提示中粘贴，脚本不会保存链接或会话。使用项目自定目录标签 v1。

```bash
python -B "$S" roadview
# 仅需解压时再执行
python -B "$S" roadview-unpack
```

- 第一个命令只下载，输入原 SharePoint 文件分享链接后回车。临时会话支持分段请求。若中断，重新执行相同命令并输入原链接。首次下载检查文件名和 ZIP 文件头，所有分段检查响应类型与字节范围，登录页不会追加到断点。若需要网页登录或权限已过期，改用正常浏览器下载后放入下述归档位置。不要关闭 TLS 校验。
- 断点为 `pointcloud_data/staging/ROADVIEW5k/v1/ROADVIEW5k.zip.part`，完成后归档为 `pointcloud_data/archives/ROADVIEW5k/v1/ROADVIEW5k.zip`。已下载的相同版本可直接放到归档位置再运行第一个命令核对。文件为 48947157838 字节，59877 个 ZIP 条目，含 train、val、test、SplitTxt 等。目录计数包含文件夹，不能当作样本数。
- 第二个命令读取已有 ZIP，逐项核验 CRC，解压到 `pointcloud_data/raw/ROADVIEW5k/v1/`。包约 45.6 GiB，解压内容约 86.6 GiB（93022328967 字节），保留两者建议至少预留 140 GiB，另计训练空间和配额。

### SemanticKITTI

1. 从 [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) 登录并取得 calibration、Velodyne、color 的授权链接。按 [SemanticKITTI 官方说明](https://semantic-kitti.org/dataset.html#download)另取点级标签。当前项目验证序列 08 的 [读取器](../full_training/experiments/datasets/cross_dataset_transfer/kitti_target.py) 也核对左彩色图。含点云和彩色图的下载量约 145 GB，另需解压空间与训练预留。先检查文件系统和个人配额。
2. 运行 kitti，依次按提示输入缺失的标定、点云、彩色图 HTTPS 文件直链。标签使用官网地址。只接受无需额外 cookie 的有效文件直链，不粘贴账号、密码或网页登录页。
3. 如只支持浏览器下载，可先用下方目录接收授权文件，再执行 kitti。固定文件名分别为 `data_odometry_calib.zip`、`data_odometry_velodyne.zip`、`data_odometry_color.zip`、`data_odometry_labels.zip`。已放好的包优先复用。测试序列 11–21 无公开点级真值。
4. 成功后本机配置 `semantickitti_root` 指向输出目录。图像与点云同根，移除独立配置副本中的过时 `semantickitti_color_root`，或将它也指向该目录。不要改动正在运行的配置。

### WHU-Urban-3D

先从[官方页面](https://whu3d.com/download.html)申请，并核对 ALS、MLS 子集及许可。单 ZIP 可在提示时输入授权 HTTPS 直链。若为网盘分享页，先用官方渠道下载单包，放到 `pointcloud_data/archives/WHU-Urban-3D/MLS/WHU-MLS.zip` 或 `ALS/WHU-ALS.zip`（同一数据集目录下）。分卷包、非 ZIP 或多文件发布请保留原名和目录，在 staging 下按发布方说明合并或解压核验，不能简单改后缀。申请链接和访问凭据不上 Git。

```bash
mkdir -p pointcloud_data/archives/SemanticKITTI/odometry
mkdir -p pointcloud_data/archives/WHU-Urban-3D/{MLS,ALS}
```

### 中断与复核

- 下载断开后重跑相同命令。若直链过期，重新取得同一版本文件的链接。若服务器不支持续传、返回网页或校验失败，先确认没有写入进程，再将异常文件留在隔离目录，使用新断点或已下载的官方文件。不得把未校验的 .part 直接改名投入使用。
- 归档目录和临时目录应在同一文件系统，支持硬链接和重命名。已存在的正式目录只检查、不覆盖。清单与脚本不会自动修改训练配置或启动训练。
- [Volt 协议](../full_training/reproduction/R02_volt/protocol.json)、[VaViT 协议](../full_training/reproduction/R04_vavit/protocol.json)、[SemanticSTF 固定摘要](../full_training/scripts/prepare_batch_assets.py) 是本次校验依据。文件检查和模型成功加载是两项不同的证据。
