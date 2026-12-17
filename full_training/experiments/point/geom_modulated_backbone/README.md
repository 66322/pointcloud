# `geom_modulated_backbone` — 点云连续几何各向异性编码、边界竞争解码与独立纯点骨干（`PT-GEOM-01/02/03`）

> 详细研究论证、文献对比与数学表达见：[`docs/research/redesign_v2_20261217/03_point_local_geometry_and_backbone_design.md`](../../../../docs/research/redesign_v2_20261217/03_point_local_geometry_and_backbone_design.md)。  
> 状态：**代码与本地 CPU+CUDA PyTorch 验证已完成；服务器 50 轮正式训练尚未授权启动。**

## 模块结构

| 文件 | 职责 |
|---|---|
| `geometry_ops.py` | 纯 GPU 局部 3×3 协方差特征值分解 `compute_local_anisotropy`（9 维不变量：亚体素偏移 + Linearity/Planarity/Sphericity + `|n_z|` + 相对高度 + 对数量程）、零参数 3D `apply_point_rope_3d`（LitePT 均分三轴）、纯 GPU 层次父子边界对比损失 `gpu_multiscale_boundary_loss`（零 CPU `cKDTree`） |
| `blocks.py` | `GeoModLocalBlock`（3×3×3 SubMConv + 零初始化几何各向异性 FiLM）、`PointROPERegionAttention`（40 cm 区域摘要 + 3D PointROPE）、`BoundaryCompetitiveUnpoolHead`（同父格竞争显著性 softmax + 双参考对比细节残差）及 PTv3 单变量安装器 `install_ptv3_geom_backbone` |
| `standalone_geolitept.py` | **完全独立于 DITR/PTv3 的紧凑纯点骨干 `GeoLitePTNet`**（浅中层 `GeoModLocalBlock` + 深层 `PointROPEWindowBlock` + 40 cm 摘要 + 可切换 `lite_competitive`/`symmetric` 解码器，完整 nuScenes 通道规模约 11–13 M 参数，不足 PTv3 1/3） |
| `train.py` / `evaluate.py` / `configs/pt_geom_50ep.json` | 完整接入 `_ptv3_base` 的 50 轮训练与单次/10-TTA 原始点评测入口（同时支持 `ptv3_geom` 5 模式 + 边界损失与独立 `geolitept` 2 模式 + CE+Lovász，含 `geom_diagnostics.jsonl` 落盘与 `--dry-run` 核查） |
| `smoke.py` | 本地 CPU + CUDA 全量验证（几何不变量真实形态区分度、PointROPE 范数守恒、step-0 严格恒等、纯 GPU 边界损失梯度、`GeoLitePTNet` 完整前反向更新） |
