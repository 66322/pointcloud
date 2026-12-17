# `frequency_guidance_positions` — 多位置图像频率引导与 3D 深度阻断频域融合（`IMG-FREQ-01/02/03`）

> 详细研究论证、文献核实与数学推导见：[`docs/research/redesign_v2_20261217/02_image_frequency_guidance_design.md`](../../../../docs/research/redesign_v2_20261217/02_image_frequency_guidance_design.md)。  
> 状态：**代码与本地 PyTorch 验证已完成；服务器 50 轮正式训练尚未授权启动。**

## 模块结构

| 文件 | 职责 |
|---|---|
| `operators.py` | 纯 PyTorch 频域算子（零 MMCV 依赖）：正交 `HaarWavelet2D` / `InverseHaarWavelet2D`、`FFTBandDecomposer`、内容自适应 `ContentAdaptiveFreqFilter`（3×3 softmax ALPF + 3D 深度阻断偏置 + AHPF + 亚像素偏移重采样）、`SpatialFreqTokenResidual` 与分频一致性损失 |
| `models.py` | `IMG-FREQ-01` 6 臂受控多位置模型（直接复用 `_rgb_base` 冻结 DINOv2-L、同种子分类头与回采接口）：`ctrl_equal_capacity_nofreq`、位置 A `pos_a_pre_input_wavelet`、位置 B `pos_b_patch_embed_evp`、位置 C `pos_c_shallow_vit_adapter`、位置 D `pos_d_post_alpf_ahpf`、位置 E `pos_e_parallel_hires_wavelet_fusion` |
| `ditr_hook.py` | `IMG-FREQ-02/03` 真实 DITR 3D 多模态挂接：`project_sparse_depth_map`（纯张量 `scatter_reduce`）、`DepthBarrierFreqFusion`、`install_ditr_frequency_guidance`（保留 DITR 全部 4 级解码器，注册于 `model.lab_freq_fusion` 规避 `img_enc\|block` 0.1× LR 陷阱） |
| `diagnostics.py` | 机制诊断工具：2D FFT 径向低/中/高频能量谱、预训练 DINO 余弦/L2 漂移、同 14×14 混类块内概率分离度、边缘 vs 噪声高频选择性探针、逐参数组梯度与更新审计 |
| `train.py` / `evaluate.py` | 复用 `_rgb_base` 真实接口（`cls`/`mask` 键、原子检查点与续训、`sparse_miou_pct` 选模与 5 项全量机制诊断落盘）的 `IMG-FREQ-01` 50 轮训练与评测入口 |
| `ditr_train.py` / `ditr_evaluate.py` | 复用 `_ditr_base` 真实接口（兼容 `FrozenDINOv2` 冻结、50% 模糊暴露与分频一致性双前向损失、clean/blur/motion_blur/dark/only_front/none 评测）的 `IMG-FREQ-02/03` 完整 4 级 DITR 训练与评测入口 |
| `configs/` | `frequency_positions_50ep.json`（独立 RGB 6 臂，通过 `_rgb_base:verify_protocol`）与 `ditr_depth_barrier_freq_50ep.json`（完整 4 级 DITR 5 臂，对齐 `_ditr_base`） |
| `smoke.py` | 本地 CPU / CUDA 全量契约、step-0 恒等性、step-1/2 梯度与权重更新、深度阻断衰减与频谱诊断测试 |

## 本地验证命令

```powershell
python full_training/experiments/image/frequency_guidance_positions/smoke.py
python full_training/experiments/image/frequency_guidance_positions/train.py --variant pos_e_parallel_hires_wavelet_fusion --out /tmp/dry --dry-run
```
