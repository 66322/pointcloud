# 服务器数据集、权重和源码目录 · 2026-12-23

从服务器 **pointcloud 项目目录的上一级** 拼接下列路径。已有训练脚本优先读取服务器的 `pointcloud/configs/paths.local.json`。新代码可按 [inventory.json](inventory.json) 查找文件，先确认本次任务需要的文件可读，再选择配置。

本次对照了用户提供的 5 份配置路径检查结果、目录列表和权重文件清单。共列出 **15 个普通权重文件、1 个缓存符号链接、2 个未完成下载**。仅记录路径和元数据，未校验文件哈希、模型加载或数据集完整性。未扫描全部自训权重。未收录的文件仍可能存在于其他位置。

## nuScenes 和跨数据集配置

| 配置键或用途 | 路径与注意事项 |
|---|---|
| `data_root` | `pointcloud_data/processed/nuScenes_DITR`。加载器会自己追加 `info/` 和 `raw/`。 |
| `raw` 链接 | `pointcloud_data/processed/nuScenes_DITR/raw` 指向 `pointcloud_data/raw/nuScenes`。小写 `nuscenes` 是另一个目录。 |
| `train_info` | `info/nuscenes_infos_10sweeps_train.pkl`，约 491 MiB，基于 data_root。 |
| `info`、`val_info` | `info/nuscenes_infos_10sweeps_val.pkl`，约 102 MiB，基于 data_root。 |
| 测试索引 | `info/nuscenes_infos_10sweeps_test.pkl`，约 53 MiB，基于 data_root。 |
| `semanticstf_root` | 旧路径 `pointcloud_data/SemanticSTF` 缺失。已列出 `pointcloud/data/SemanticSTF`，接入前检查 `val/val.txt`、点云、标签和标定。 |
| `semantickitti_root`、`semantickitti_color_root` | 旧路径 `pointcloud_data/SemanticKITTI` 和 `pointcloud_data/SemanticKITTI_color` 均缺失，本次没有确认替代位置。 |

原始目录 `pointcloud_data/raw/` 还列出了 `S3DIS_Pointcept`、`ScanNet_Pointcept`、`WHU-Urban-3D` 等。预处理目录 `pointcloud_data/processed/` 还列出了 `S3DIS_SQFI_legacy`、`corruptions`、`nuscenes_lidarseg`、`open_vocab`、`scannet200`。目录名不能证明已备齐可训练样本。

## 权重文件

按字节记录服务器返回的文件大小。清单 ID 用于查表，训练入口接受的键名以各自代码为准。LitePT 两个路径大小相同，未核实内容相同。Utonia Tiny 和预训练大文件分别登记。

| 资源 | 清单 ID | 文件大小（字节） | 相对路径 |
|---|---|---:|---|
| AnchorUp | `anchorup_weight` | 683,236 | `pointcloud/workspace/resources/r03_r04/anchorup-bilinear-d128-25k.pth` |
| LitePT-S 参考 | `litept_author_weight` | 152,723,619 | `pointcloud/workspace/resources/litept/reference/nuscenes_litept_s_best.pth` |
| DINOv2 ViT-g/14 Reg4 | `dinov2_vitg14_reg_weight` | 4,546,140,349 | `pointcloud/workspace/resources/pretrained/dinov2_vitg14_reg4_pretrain.pth` |
| Utonia Tiny | `utonia_tiny_weight` | 37,390,848 | `pointcloud/workspace/resources/pointcept/pretrained/utonia_tiny.pth` |
| Sonata Small | `sonata_small_weight` | 154,699,705 | `pointcloud/workspace/resources/pointcept/pretrained/sonata_small.pth` |
| Concerto Base | `concerto_origin_weight` | 433,990,557 | `pointcloud/workspace/resources/pointcept/pretrained/concerto_base_origin.pth` |
| LitePT 作者权重 | `LITEPT_AUTHOR_WEIGHT` | 152,723,619 | `pointcloud/external/weights/LitePT/model_best.pth` |
| Utonia Stage V2 | `UTONIA_WEIGHT` | 7,011,276,672 | `pointcloud/external/weights/Utonia/pretrain-utonia-v1m1-0-base_stagev2.pth` |
| Volt 教师 | `VOLT_TEACHER_WEIGHT` | 470,152,666 | `pointcloud/external/weights/Volt/nuscenes_unet_teacher.pth` |
| AnyUp | `anyup_paper_weight` | 3,540,612 | `pointcloud/external/weights/anyup/anyup_paper.pth` |
| VINO Stage 1 | `vino_stage1` | 343,119,145 | `pointcloud/external/weights/VINO/vino_outdoor_stage1.pth` |
| VINO Stage 2 | `vino_stage2` | 343,119,145 | `pointcloud/external/weights/VINO/vino_outdoor_stage2.pth` |
| DITR 兼容版 | `weight` | 1,778,408,760 | `pointcloud_repro/DITR/_weights/compatible/model_best_compat.pth` |
| DITR 原版 | `ditr_original` | 1,778,497,018 | `pointcloud_repro/DITR/_weights/ditr_hf/nuscenes/semseg-ptv3_dino-L/model/model_best.pth` |
| PTv3 作者权重 | `ptv3_author` | 554,519,016 | `pointcloud_ptv3_official/_weights/nuscenes/model_best.pth` |

### 缓存和未完成文件

- DINOv2-L/14 Reg4 的 `hf_cache` 为 `pointcloud_repro/DITR/_weights/hf_cache`，Hub 缓存在其 `hub/` 下。模型 `timm/vit_large_patch14_reg4_dinov2.lvd142m` 的 `model.safetensors` 是符号链接。76 字节仅为链接长度，目标文件大小与可读性待查。JSON 的 `symlinks` 保留原始相对目标，按链接所在目录解析。
- Volt 的 `pointcloud/external/weights/Volt/model_best.pth.part`（241,567,018 字节）和 VaViT 的 `pointcloud/external/weights/VaViT/nuscenes.tgz.part`（262,144,000 字节）只列在 `incomplete`，不得当成完整权重使用。Volt 教师权重另见上表。

## 源码与配置

| 根目录 | 已列出的子目录 |
|---|---|
| `pointcloud/external/` | `GeoID`、`LitePT`、`Pointcept-77f87ab`、`RangeViM`、`VINO`、`VaViT`、`Volt`、`anyup`、`pointelligence` |
| `pointcloud/workspace/third_party/` | `anchorup`、`dinov2`、`dinov3`、`freqfusion`、`litept`、`official_ptv3` |
| `pointcloud_repro/` | `DITR`、`SQFI`、`attMPTI` |

已核对的 DITR 源码根为 `pointcloud_repro/DITR`。在该目录下，融合配置 `config` 对应 `_weights/ditr_hf/nuscenes/semseg-ptv3_dino-L/config.py`，纯点配置 `ptv3_config` 对应 `configs/nuscenes/semseg-pt-v3m1-0-base.py`。第三方源码只核对了目录名，未验证提交版本、环境和编译依赖。

## 从代码读取

在包含本清单的仓库根运行示例。通过服务器现有配置解析根目录，独立检出时请将 `local` 改为服务器主项目的配置文件路径。脚本只读，不修改配置，不加载模型。

```python
import json
from pathlib import Path

local = Path("configs/paths.local.json").resolve()
root = local.parents[2]  # <root>/pointcloud/configs/paths.local.json
inventory = json.loads(Path("records/server_uploads/resources/20261223/inventory.json").read_text(encoding="utf-8"))
settings = json.loads(local.read_text(encoding="utf-8"))
data = Path(settings["data_root"])
model = root / inventory["weights"]["LITEPT_AUTHOR_WEIGHT"]["path"]
for file in (data / "info/nuscenes_infos_10sweeps_train.pkl", model):
    print(file, file.is_file())
```

`checked_paths` 汇总 5 份配置中存在的绝对路径，并统一转换为相对路径。`local_keys` 只列本次主配置检查输出中的路径键。历史配置中缺失的路径单列在 `missing_configured_paths`。不要用清单覆盖本地配置。接入细节见 [DITR 加载代码](../../../../full_training/experiments/fusion/_ditr_base/paths.py) 和 [批次资源准备脚本](../../../../full_training/scripts/prepare_batch_assets.py)。
