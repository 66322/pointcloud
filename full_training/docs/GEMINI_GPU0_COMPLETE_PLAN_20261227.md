# 下一阶段七阶段完整实验代码架构、GPU 0 高吞吐优化与串行容错队列手册（2026-12-27 · `gemini` 分支）

本文档对应《下一阶段完整实验计划》（第一阶段至第七阶段全覆盖）在 `gemini` 分支的完整代码落地说明。所有模型均按深度协同机制实现（杜绝单线性层占位），统一锁定在物理 **`GPU 0`（80GB H100/H800）** 上以**单卡满全局批量（`Global Batch Size = 12`；Utonia 自动采用 `micro_bs=16 × accum=4` 对齐 `Global BS = 64`）**运行完整 50 轮，并由容错调度器串行推进（**任一任务预检不满足或运行异常退出时自动记录日志并跳过，立即启动下一个独立实验**）。

---

## 一、针对历史“GPU 利用率低且大幅波动”的六项底层工程优化

代码位于 [`full_training/experiments/next_stage/runtime/`](../experiments/next_stage/runtime/)：

1. **消除 Python 逐点标签映射瓶颈**：用预编译 C 数组 `LEARNING_LUT = int64[256]` 替代上游 `np.vectorize(dict.__getitem__)`（单帧 3.5 万点提速约 `500×`）。
2. **高速 SIMD JPEG 半尺度 DCT 解码**：对 `378×672` 输入自动启用 OpenCV `cv2.IMREAD_REDUCED_COLOR_2`，在 `libjpeg-turbo` DCT 解码阶段直接输出 `450×800` 再双线性缩放，避免解码 6 张完整 `1600×900` 大图；对 `504×896` 高分实验自动切回全分辨率解码。
3. **纯矩阵向量化相机坐标与内参变换**：彻底废除上游 Albumentations 将每帧 ~2.5 万可见激光点包装成 Python `Keypoint` 元组列表的循环（历史单帧耗时 `150~300 ms`），直接用向量化矩阵运算同步更新 `(u, v)` 与缩放翻转后的真实相机内参 `K_scaled (6, 3, 3)`（耗时 `<0.05 ms`），同时精确输出相机系真实深度 $Z_{\text{cam}}$ 与归一化前原图四通道物理活性图 `image_vitality`（亮度/255 饱和度/局部对比度/Laplacian 锐度）。
4. **CUDA 独立侧流异步预取（`CUDAPrefetcher`）+ `forkserver` 多进程持久队列**：在专用 CUDA Stream 中异步将下一批 `channels_last` 图像与点云 DMA 拷贝至显存，与当前步 GPU TensorCore 计算重叠。
5. **活跃相机打包微块 `bf16` 多层 DINOv2 提取器（`MultiLayerFrozenDINOv2`）**：单次前向同时提取 DINOv2-L 第 `12 / 18 / 24` 层特征并分解 `3×3` 低通语义与高频边缘残差；仅对当前存活相机编码（`0-Cam` 时 **0 次 ViT 调用**；`504×896` 自动按 `chunk_size=24` 微块无梯度运行，彻底消除显存尖峰与分配器抖动），且冻结 ViT 不写入模型 `state_dict`（单个检查点从 `1.8 GB` 降至 `~140 MB`）。
6. **`<2 min/轮` 多进程预取 + 纯 GPU `torch.bincount` 14 切片与四象限验证器（`GPUBincountSliceEvaluator`）**：彻底解决历史单线程逐帧 `.cpu().numpy()` 验证耗时 `20~35 分钟/轮` 导致 GPU 长时间 0% 空转的问题；在 GPU 显存内一次完成全部 `150,248,550` 原始点在 14 个物理切片、150 个场景混淆矩阵及点云→融合四象限同点转换（`保持正确 / 错→对 / 对→错 / 错→错`）的累加，6,019 帧结束仅做 **1 次** `.cpu()` 同步。

---

## 二、七阶段完整代码目录映射总表

| 规划阶段 | 任务与科学目标 | 实现代码路径 | 关键多模块深度机制 |
|---|---|---|---|
| **第一阶段** | E02 续训/单次终评、四象限同点转换表与基线统一对比 | [`stage1_analysis/e02_and_baseline_audit.py`](../experiments/next_stage/stage1_analysis/e02_and_baseline_audit.py) | 自动输出全场/16类/距离/1m交界/相机覆盖的 `对→对、错→对、对→错、错→错` 四象限表、Top 误改/救回类别对及 150 场景 Bootstrap 95% CI |
| **第二阶段** | `LitePT-S` / `LitePT-S*`、`VINO` V1–V4、`Utonia` U1–U6（GPU 0 单卡） | [`common/litept_backbone.py`](../experiments/next_stage/common/litept_backbone.py)<br>[`stage2_backbones/train_litept_variants.py`](../experiments/next_stage/stage2_backbones/train_litept_variants.py)<br>[`stage2_backbones/vino_grid_shift_audit.py`](../experiments/next_stage/stage2_backbones/vino_grid_shift_audit.py)<br>[`reproduction/R01_litept/run.sh`](../reproduction/R01_litept/run.sh) · [`R07_utonia`](../reproduction/R07_utonia/run.sh) · [`R08_vino`](../reproduction/R08_vino/run.sh) | 全批单次排序 `BatchedPointROPEWindowBlock`（消除 12 帧 Python 循环）+ 跨层累积真实原始回波数与质心；同时支持 `LitePT-S` 轻解码与 `LitePT-S*` 对称空间解码；修复 Utonia `mIoU` 选模与 `GPUS=1, 16×4=64` 累积 |
| **SAM2 预备** | GPU 0 离线批量 SAM2 物体轮廓提取与深度跳变切分缓存 | [`sam2_contours/extract_sam2_cache.py`](../experiments/next_stage/sam2_contours/extract_sam2_cache.py) | 激光前景深度连续聚类质心提示 + 图像边缘排除 + **掩码内双峰深度跳变切分**（防车窗透墙/前后车粘连）；**严格校验真实 `sam2_checkpoint`，缺权重自动跳队绝不伪造** |
| **第三阶段** | **第一套核心模型**：`LitePT + DITR + 点对区域匹配 + SAM2 轮廓指导 + 传播追踪` | [`stage3_litept_region_ditr/models.py`](../experiments/next_stage/stage3_litept_region_ditr/models.py)<br>[`stage3_litept_region_ditr/train.py`](../experiments/next_stage/stage3_litept_region_ditr/train.py)<br>[`stage3_litept_region_ditr/evaluate_propagation.py`](../experiments/next_stage/stage3_litept_region_ditr/evaluate_propagation.py) | ① `S3-Base` 四层 16 邻域距离偏置适配器桥接基线；② `S3-Region-SAM2`：浅+深层+各向异性纯点 Query、DINO 12/18/24 层高频边缘分解、**真实缩放焦距 `(fx,fy)` 与相机深度 $Z_{\text{cam}}$ 自适应 9 候选搜索**、**坡度安全 `1×3` 水平 Z-buffer 遮挡判别**、视角级仲裁与可学习 `Null` 拒识、四层 `FiLM` 门控残差、受保护纯点安全路径及跨尺度传播切断诊断 |
| **第四阶段** | **第二套核心模型**：`LitePT + SAM2 轮廓 + VINO 图像知识蒸馏`（推理 100% 纯点） | [`stage4_point_teacher_distill/models.py`](../experiments/next_stage/stage4_point_teacher_distill/models.py)<br>[`stage4_point_teacher_distill/train.py`](../experiments/next_stage/stage4_point_teacher_distill/train.py) | 训练期构建 **SAM2 + 三维空间深度连通区域图**（面积均衡停止梯度区域概率一致性 + 双层几何边关系图与近距跨轮廓困难负样本 InfoNCE）+ **VINO 跨视角一致性筛选的 256 原型在线 EMA 中心化抗坍缩蒸馏**；推理期 **0 读图、0 视觉模块、`state_dict` 零教师参数**，并支持热启动接入第三阶段（`S3_from_S4_warmstart`） |
| **第五阶段** | 复合拓展 ① 细小目标细节+受控盲区传播；② `504` 高分稀疏上采样+`IPFP` 反投影 | [`stage5_6_expansions/models_stage5.py`](../experiments/next_stage/stage5_6_expansions/models_stage5.py)<br>[`stage5_6_expansions/train.py`](../experiments/next_stage/stage5_6_expansions/train.py) | ① **`E5-1`**：父子竞争反池化 + **逐原始点 `(dx,dy,dz,dI)` 傅里叶子体素几何细化头**（打破 5cm 同格同类上限）+ 非对称 40cm 曲面连续性屏障盲区传播；<br>② **`E5-2`**：`504×896` `<2%` 投影点稀疏流形保真 $3\times 3$ 凸组合上采样 + **训练期 SAM2 掩码内激光锚定深度反投影虚拟点致密化（含留出锚点深度误差自检，虚拟点不计分、推理关闭）** |
| **第六阶段** | 复合拓展 ③ 软硬相机失效保护；④ `10-Sweep` 多帧异步；⑤ `BEV`+`Top-K` 动态精修；以及少标注/单前视 | [`stage5_6_expansions/models_stage6.py`](../experiments/next_stage/stage5_6_expansions/models_stage6.py)<br>[`stage5_6_expansions/configs/`](../experiments/next_stage/stage5_6_expansions/configs/) | ③ **`E6-1`**：单向梯度阻断阀 + `Dual-Mode LN` & 可开关多模态 LoRA + **双侧固有活性与整相机全局冲突率非对称门控 `Asym-ConflictGate`（识破无告警全黑/过曝/异帧死机旧画面）** + 满→缺视角在线 EMA 自蒸馏；<br>④ **`E6-2`**：读取 9 帧历史 `sweeps/LIDAR_TOP` + 扫描线方位角快门微时差 + **4D `Time-PointROPE` 与运动目标 $\Delta t$ 速度偏移/信任衰减解耦**（仅关键帧计分）；<br>⑤ **`E6-3`**：激光精确深度锚定 `256×256` 多膨胀 `7×7` `BEV` 道路拓扑桥接（高度解耦门防树冠路面串类）+ **定长预算 `Top-20% (≤8192点)` 熵/边/冲突引导重型精修**；外加 `1%/10%` 少标注与永久单前视专训 |
| **第七阶段** | 条件消融与第二随机种子 (`24549501`) 复核 | [`stage7_ablations/run_ablations.py`](../experiments/next_stage/stage7_ablations/run_ablations.py) | 默认标记 `conditional` 不抢占前期算力；完整模型见效后加 `--enable-conditional` 一键拆解去轮廓/去遮挡拒绝/去原型及双种子复核 |

---

## 三、服务器 `paths.local.json` 配置键说明与一键启动指令

### 1. `configs/paths.local.json` 常用键（按服务器实际路径填写）

```json
{
  "data_root": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_DITR",
  "hf_cache": "/home/jovyan/zzx/pointcloud_repro/DITR/_weights/hf_cache",
  "sam2_checkpoint": "/home/jovyan/zzx/pointcloud/external/weights/SAM2/sam2_hiera_large.pt",
  "sam2_config": "sam2_hiera_l.yaml",
  "sam2_mask_cache": "/home/jovyan/zzx/pointcloud_data/processed/nuScenes_SAM2_contours",
  "litept_repo": "/home/jovyan/zzx/pointcloud/external/LitePT",
  "litept_author_weight": "/home/jovyan/zzx/pointcloud/workspace/resources/litept/reference/nuscenes_litept_s_best.pth",
  "vino_repo": "/home/jovyan/zzx/pointcloud/external/VINO",
  "vino_weights": "/home/jovyan/zzx/pointcloud/external/weights/VINO",
  "utonia_repo": "/home/jovyan/zzx/pointcloud/external/Pointcept-77f87ab",
  "utonia_weight": "/home/jovyan/zzx/pointcloud/external/weights/Utonia/pretrain-utonia-v1m1-0-base_stagev2.pth",
  "e02_run_dir": "/home/jovyan/zzx/pointcloud/runs/v3_stage1_20261221_r02/E02_s1_f05a_v3_r01"
}
```

> **容错保障**：若暂时未放置 `sam2_checkpoint` 或未同步某个外部复现仓库，队列预检会将需要该资源的子任务标为 `skipped_preflight`，**自动跳过去跑不依赖它的 `S2_NATIVE_LITEPT_S/STAR`、`S3_LITEPT_DITR_BASE`、`E6_1`（相机失效自蒸馏）、`E6_2`（10-Sweep 多帧异步）、`E6_3`（BEV+TopK 精修）与 `1%/10%/单前视` 等全部就绪任务**；后续补放 SAM2 权重后加 `--retry-skipped` 重启即可无缝补跑被跳过的 SAM2 任务，已完成的实验绝不重训。

### 2. 服务器 GPU 0 后台一键启动与监控

```bash
cd /home/jovyan/zzx/pointcloud
git checkout gemini && git pull origin gemini

# 一键后台启动 GPU 0 串行容错总队列
ENV=/home/jovyan/miniconda3/envs/pointcept-torch2.5.0-cu12.4 \
PATHS=/home/jovyan/zzx/pointcloud/configs/paths.local.json \
bash scripts/start_gemini_gpu0_queue.sh

# 随时查看 21 项实验实时状态（无需中断队列）
/home/jovyan/miniconda3/envs/pointcept-torch2.5.0-cu12.4/bin/python \
  full_training/experiments/next_stage/gpu0_queue.py status \
  --paths /home/jovyan/zzx/pointcloud/configs/paths.local.json \
  --run-root /home/jovyan/zzx/pointcloud/runs/gemini_gpu0_next_stage_20261227_r01
```
