# 本地验证报告（`redesign_v2_20261217` · `gemini` 分支）

> **验证日期**：2026-12-17 · **测试环境**：Windows 本地 `E:\Anaconda\miniconda\envs\dl\python.exe`（Python `3.9.23`、PyTorch `2.4.1+cu118`、本地 CUDA GPU `available=True`）及 Base Python `3.13.5`  
> **口径声明**：本报告全部测试均为**本地静态语法 / 配置解析 / 合成张量 CPU+CUDA 前反向 / 初始化恒等性 / 梯度与权重更新 / 机制诊断契约验证**，**严禁冒充服务器真实 nuScenes 50 轮训练或真实精度结论**。

---

## 1. 可复现验证命令清单

在仓库根 `pointcloud/` 下执行：

```powershell
# 1) 四方向统一 unittest 守卫（AST 语法 + 5 份 JSON 配置与文档链接 + 全 4 套 CPU+CUDA smoke）
python -m unittest tests/test_redesign_v2_suite.py -v

# 2) 各方向独立 smoke 与 dry-run 入口
python full_training/experiments/image/frequency_guidance_positions/smoke.py
python full_training/experiments/image/frequency_guidance_positions/train.py --variant pos_e_parallel_hires_wavelet_fusion --out scratch/dry_img --dry-run

python full_training/experiments/point/geom_modulated_backbone/smoke.py
python full_training/experiments/point/geom_modulated_backbone/train.py --arch geolitept --mode lite_competitive --out scratch/dry_pt --dry-run

python full_training/experiments/alignment/ditr_prefusion_correspondence/smoke.py
python full_training/experiments/alignment/ditr_prefusion_correspondence/train.py --mode regional_geom_reject_multiview --out scratch/dry_align --dry-run

python full_training/experiments/fusion/protected_spatial_fusion/smoke.py
python full_training/experiments/fusion/protected_spatial_fusion/train.py --arm arm_dual_quality_amd --use-amd --out scratch/dry_fuse --dry-run

# 3) 仓库既有核心回归测试抽检（确保零回归破坏）
python -m unittest tests/test_historical_plan_guard.py tests/test_mock_eval_boundary.py -v
python docs/literature/scripts/test_validate.py
```

---

## 2. 分方向实测验证结果摘要（CPU + CUDA 双设备）

### 2.1 方向一：`IMG-FREQ-01/02/03`（`frequency_guidance_positions/smoke.py`）
- **Haar 2D DWT / IDWT**：Parseval 能量守恒与偶数/奇数分辨率无损重构全部通过（`atol=1e-5`）；2D rFFT 低/高频严格加和还原。
- **3D 深度阻断 ALPF（`IMG-FREQ-02`）**：在 10 m→40 m 深度跳变处，跨深度低通核权重均值被压制至 **`0.000181`**，对比同深度邻点权重 **`0.115655`**（**衰减 638×**），实证低通前即严格阻断前景/背景跨界混合。
- **6 臂多位置受控对照（`IMG-FREQ-01`）**：
  - 全部 6 臂（`ctrl_equal_capacity_nofreq`、位置 A/B/C/D/E）**step-0 与底座 `OriginalPatchHead` 最大绝对误差严格 `0.0`**；
  - 经过 3 步真实优化器更新后，**100% 冻结 ViT 参数零梯度、零变动**，而全部新频率参数组实现 **100% 非零梯度唤醒**（`ctrl: 22/22`, `pos_a: 7/7`, `pos_b: 10/10`, `pos_c: 33/33`, `pos_d: 40/40`, `pos_e: 56/56`）；
  - 机制诊断明确捕获位置 B/C 对预训练特征的余弦漂移（`0.858–0.938`）与位置 D/E 的零漂移（`1.000`），验证了预训练流形漂移监测器的灵敏度。
- **DITR 5 模式挂接 + 分频一致性损失（`IMG-FREQ-02/03`）**：全部 5 种模式 `step0_diff = 0.0`、2× 上采样正确折半 `eff_patch: 14.0 → 7.0`、反向传播有限且非零。

### 2.2 方向二：`PT-GEOM-01/02/03`（`geom_modulated_backbone/smoke.py`）
- **纯 GPU 局部 3×3 协方差各向异性不变量**：合成细杆 `Linearity = 0.9981`、水平路面 `Planarity = 0.9981` & `|n_z| = 1.0000`、各向同性树冠 `Sphericity = 0.6809`（修复了早期 `1e-4*I` 过度正则化 cm 级协方差的问题，改为 `1e-6*I`）。
- **3D PointROPE**：L2 范数守恒误差 `4.77e-7`。
- **零初始化与边界约束**：`GeoModLocalBlock` 相对离散控制 `step0_diff = 0.0`；`PointROPERegionAttention` `step0_diff = 0.0`；`BoundaryCompetitiveUnpoolHead` `step0_diff = 0.0` 且激活后单子点父格残差**严格为 `0.0`**；纯 GPU 层次边界对比损失无 CPU 拷贝，混合父格检出并产生有效梯度。
- **独立纯点骨干 `GeoLitePTNet`（`PT-GEOM-03`）**：完整 nuScenes 通道规模下，参数量 **`9.235 M`**（`lite_competitive`）与 **`11.026 M`**（`symmetric`），不足 PTv3（`46.159 M`）的 1/4；3 步前反向损失平滑下降（CUDA `3.0185 → 2.7819 → 2.6126`）。

### 2.3 方向三：`ALIGN-CORR-01/02`（`ditr_prefusion_correspondence/smoke.py`）
- **零循环依赖与完整 4 级保留验证**：挂接后实际执行顺序严格为 `serialization → sparsify → embedding → enc0 → get_image_feat → enc1..4 → dec_all_4_stages`，100% 保留 DITR 全部 4 级解码注入。
- **全部 4 消融模式**：`regional_content_only`（`6/6`）、`regional_geom`（`11/11`）、`regional_geom_reject`（`15/15`）、`regional_geom_reject_multiview`（`19/19`）全部参数张量更新，无相机有效点特征与可靠性严格为 `0.0`，遮挡点拒配率（`0.0040`）高于清晰点（`0.0029`），完整 1024 维下新增参数仅 **`37,412`**。

### 2.4 方向四：`FUSE-SPATIAL-01` & `FUSE-QUAL-02`（`protected_spatial_fusion/smoke.py`）
- **无泄漏双侧质量线索**：清晰 vs 模糊锐度指标 `0.9172 vs 0.0022`（417× 区分度）、亮 vs 暗亮度指标 `0.50 vs 0.10`、跨模态一致 vs 冲突 JS 散度 `0.0000 vs 0.9992`、Mix3D 跨帧父格均值完全隔离、AMD 覆盖全部 5 种训练退化/丢相机模态。
- **4 臂严格保护与更新**：全部 4 臂（`pointwise_mlp 44/44`、`spatial_strict_cone 40/40`、`spatial_controlled_prop 44/44`、`dual_quality_amd 48/48`）**step-0 误差 `0.0`、训练后 0-cam 零视觉快通误差严格 `0.0`**；三支严格锥内臂训练后锥外改动数严格为 **`0`**；`spatial_controlled_prop` 仅在观测 40 cm 父格的未观测子点产生受控残差，远距未观测父格严格为 **`0.0`**。完整 1024 维 `DS-QGate` 模块仅 **`479,425`** 参数。

---

## 3. 未验证项与后续行动边界

1. 真实 nuScenes 数据加载、真实冻结 DINOv2-L/14 HF 离线权重前向、`spconv` CUDA 算子吞吐、50 轮收敛曲线与 10-TTA 正式评测均**未在本地执行**（待多 AI 独立复检及用户授权服务器后开展）。
2. 本轮未修改 `main` 及其他 AI 工作分支，未触碰服务器或任何历史权重。
