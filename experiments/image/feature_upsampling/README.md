# B8 图像特征上采样（feature upsampling）

> **目录改名说明（2026-12-10）**：原名 `image/upsampling_and_visual_quality` 把“上采样分辨率”与“视觉质量”并列，
> 但本目录真正接线的是**上采样方式**（B8）。去噪/频域增强/低秩/谱衰减/位置伪影/AnyUp 官版权重加载
> 需要不同的退化条件与外部权重，未在本实验运行（见下）。

## 为什么做

DITR 的图像侧是**冻结的 DINOv2-L**：patch 14、无高分辨率细节，且在多相机拼接、
低照度、压缩伪影下特征分布会退化。但本课题的设定是"点云为主、图像为辅"——
图像可以退化、可以缺失，所以图像分支的改进目标**不是把图像变好看**，
而是让退化条件下的特征仍然可用、可对齐、不塌。

## 研究问题与方法

### B1 上采样：14×14 patch 特征怎么放大到像素级

| 方法（历史编号） | 机制 |
|---|---|
| `b1_bilinear` / `b1_grid_2x_linear` | 双线性 / 网格 2× 线性（基线） |
| `b1_anyup_official` / `b1_anyup_linear` | 官方 ANYUP（隐式神经上采样） |
| `b1_loftup_s14_official` / `b1_uplift_s14_official` / `b1_uplift_fast` | LoftUp / UPLift 系列 |
| `b1_jafar_s14_official` / `b1_jafar_rope` | JAFAR（RoPE 对齐） |
| `b1_diveup_l14_official` / `b1_diveup_s14_official` | DiVeUp |
| `b1_hard_hires` / `b1_input_518` | 直接高分辨率输入（对照） |
| `b1_local_hires_dino` / `b1_local_hires_control` / `b1_rgb_refine` | 局部高分辨率 token / RGB 精修 |
| `b1_dinov2s_grid_2x` | DINOv2-S 网格 2× |

### B2 视觉质量：退化条件下特征怎么不塌

| 方法 | 机制 |
|---|---|
| `b2_multilayer` | 逐层同时裁剪 |
| `b2_high_norm_suppress` | 高范数通道抑制 |
| `b2_spatial_smooth_proxy` | 空间平滑代理（低质量区降权） |
| `b2_spectral_qkv` | 谱域 QKV 重标定 |
| `b2_position_field` | 位置伪影场（`PositionalArtifactField`，输入是多视角 5 维） |
| `b2_dvt_pe_proxy` | DVT 位置编码代理 |

### B3 频域与多尺度融合

`b3_ahpf` / `b3_alpf` / `b3_haar_wavelet` / `b3_uniform_detail` / `b3_geometry_depth_detail`
（细节增强）、`b3_freq_fusion` / `b3_official_freqfusion` / `b3_freqfusion_pair_control`
（`PyramidalImageFusion` + `load_freqfusion`）、`b3_quality_gated_ahpf`（质量门控）。
另有 `depth_boundary_gate`：按点云深度边界门控图像注入。

### B4 冻结骨干下的适配器

`b4_adapter` / `b4_backbone_adapter` / `b4_backbone_lora` / `b4_lora`（LoRA）、
`b4_rein_token` / `b4_official_rein`（官方 REIN token，`install_official_rein`）、
`b4_fit3d_concat`、`b4_full_finetune`（解冻对照）。
辅助件：`LowRankWeight`、`SpectralWeightAttenuation`、`VisualAdapterSuite`。

### B5 骨干规格与封装

`IMAGE_BACKBONE_SPECS`：`dinov2_vitl14`（1024 通道 / patch 14，**兼容 DITR 权重**）、
`dinov3_vitl16`（1024 / 16）、`dinov3_vitb16`（768 / 16）——后两者都需要完整重训。
`DinoV3Encoder` + `load_dinov3` 负责封装与权重加载。

## 代码分工

| 文件 | 职责 |
|---|---|
| `image.py` | 全部实现（约 590 行）：规格表、7 个 `nn.Module`、官方组件加载与安装函数、高分辨率 token、深度边界门控。**只依赖 math/torch**；上游编码器实例、资源路径、API 类全部**参数注入**，模块内不 import 上游 |

## 如何运行

**本目录是独立实验**（当前独立化的是 B8 特征上采样这一问）：机制在 `image.py` 的
`ImageFeatureUpsampler`，接线在 `install.py`，配置在 `configs/`，入口是本目录的
`train.py` / `evaluate.py`。

```bash
# 本机链路验证（CPU、无数据）：七臂各 2 步
for arm in nearest bilinear anyup_linear uplift_fast jafar_rope rgb_guided_refine hard_region_hires; do
  python experiments/image/feature_upsampling/train.py     --config experiments/image/feature_upsampling/configs/b8_upsampling_2ep.json     --backend mock --steps 2 --arm $arm --out runs/_b8_$arm
done

# 服务器真实训练
python experiments/image/feature_upsampling/train.py   --config experiments/image/feature_upsampling/configs/b8_upsampling_2ep.json   --paths configs/paths.local.json --backend upstream --arm anyup_linear --out runs/b8_anyup
```

本机实测（mock，2 步 `loss_last` / 上采样参数）：`bilinear` 2.728790（0）/ `anyup_linear` 2.729317（13104）/
`uplift_fast` 2.733534（12560）/ `rgb_guided_refine` 2.729641（12560）。

**两点必须知道**：
- 学习式上采样的残差末层零初始化，**首步与 `bilinear` 完全相同**是设计（`uplift_fast` 因结构不同而不同），
  第二步才分化。
- mock 没有真实 RGB，用图像前 3 通道当引导；真实训练必须用真实相机图像验证。
- 本目录的其它机制（`VisualFeatureDenoiser`、`FrequencyDetailEnhancer`、`VisualAdapterSuite`、
  `LowRankWeight`、`SpectralWeightAttenuation`、`PositionalArtifactField`、AnyUp 官方权重加载等）
  **尚未独立接线**，不属本实验的直接对照，未在本实验运行。

## 官方 AnyUp 路径（未迁入，需服务器资源）

分支 `origin/codex/redesign-202612-mechanisms` 上有 `pointcloud_lab/anchorup.py`：
它把**作者官方 AnchorUp** 接进 DITR 的 2× token 几何，并强制校验

| 项 | 值 |
|---|---|
| 作者源码 commit | `8e899109dab1d6f09577b9c81923a34eac4633f2`（要求 checkout 干净且 sha 一致） |
| 权重 SHA-256 | `5f0deb4d14bab3088bde642c8649eb2a36b92e6d0d346d2ee4f5d1375441805c` |
| 权重内部配置 | `dim=128, heads_attn=4, heads_rope=4, kernel_size=9, use_encoder=True, img_layers=2, rope_base=100., base_mode="bilinear"` |
| checkpoint 格式 | `checkpoint_format_version == 2` |

**没有迁入本实验**：它需要固定版本的作者仓库、官方权重与 GPU，本机无法验证；而且它会
`sys.path` 注入作者的 `src` 包（拒绝与其他 `src` 共存），属于服务器侧的隔离环境要求。

因此本实验的 `anyup_linear` 是**本地近似实现**，不能声称与官方 AnchorUp 等价。
要做官方对照，必须在服务器上用上述 pinned 资源跑 `b1_anyup_official` 这一路。

## 已有结果


- 回执侧：`EXP-B-IMG` 有 18 个 job 完成；`EXP-R02-B3-PROJECTION` 3 个；`EXP-R02-B33-PTV3` 6 个。
- **本目录尚未从回执中提取逐方法 mIoU 回填**，不给结论数字。
- 历史结论（`records/analyses/`）：上采样方法之间差异在 0.1–0.3 pp 量级，多数未超过种子噪声；
  官方权重系列（ANYUP / LoftUp / UPLift / JAFAR / DiVeUp）需要额外下载资源，属资源阻塞。

## 限制

- 上采样改进的收益依赖下游注入方式（跳连哪一级、是否门控），单看特征相似度会高估。
- 官方组件需要下载资源（`resources` 参数），本机没有；缺资源时必须显式失败，不静默降级。
- `b1_input_518` 改变输入分辨率 = 改变协议，与其它方法**不可直接比较**。
- `PositionalArtifactField` 的输入是多视角 5 维 `(B, V, C, H, W)`，与其它单视角模块不同，易错。

## 迁移说明

`image.py` 由 `pointcloud_lab/image_branch.py` 逐字复制（2026-12-10，逻辑未改）；
迁移期由 `tests/test_image_branch_consistency.py` 与旧实现逐项比对（规格表、7 模块参数结构、
`SpectralWeightAttenuation` 与 4 个模块前向输出、`PositionalArtifactField` 5 维前向）。
