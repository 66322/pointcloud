# 50 轮全周期训练过程数据采集与无效实验精准归因规范

> **设计目标**：探索性科研方案在 50 轮满训后未必一定涨点。本规范确保**哪怕某个实验总 mIoU 零提升甚至掉点，也能在 5 分钟内通过已落盘的结构化过程数据精确定位物理/优化死因**，同时做到**训练墙钟额外开销 `<2%`、单次 50 轮全部诊断文件总大小 `<10 MB`**（严格遵守 [AGENTS.md](../../../AGENTS.md) §7 与 [DEPTH_STANDARD.md](../../DEPTH_STANDARD.md) §6：绝不保存逐点预测全量、大中间特征张量或数 GB 冗余文本）。

---

## 一、工程前置：GPU 端极速验证与防低功耗停机硬规范

在采集任何科研指标前，所有 50 轮训练入口必须满足以下 3 条运行保障（复用并扩展远端 `origin/main@84390cb6ac9500e3cc4e03c7f56032135e3152bf` 的 `full_training/experiments/v3/telemetry.py` 与 `checkpoint.py`）：

1. **多进程预取 + GPU 原地 `bincount` 混淆矩阵验证（必配）**：
   - 验证 DataLoader 固定启用 `batch_size = 2~4`（纯点 `4`、6 路多模态 `2`）、`num_workers = 8`、`pin_memory = True`、`persistent_workers = True`；
   - 每帧预测与固定切片掩码在 GPU 上直接通过一维编码 `code = slice_id * 256 + gt * 16 + pred` 调用 `torch.bincount(..., minlength=S*256)` 累加到驻留显存的 `int64` 计数器中，**仅在整个验证集（6,019 帧）跑完后做一次 `.cpu()` 同步导出**；
   - **效果**：把历史 `_ditr_base` 每轮 `26~35 分钟` 的 CPU 阻塞验证压缩至 **`<2.5 分钟/轮`**，消除 8 小时平均功耗 `<50% (350W)` 触发的平台自动停机，同时每轮零额外成本顺带算出全部五维切片指标！
2. **双口径选模与原子检查点（`CheckpointLifecycle`）**：
   - 每轮同时计算 `5cm 代表点验证 mIoU` 与 `原始点逆映射（origin）验证 mIoU`；
   - 长期保留三份检查点（正常收尾后自动清理临时 `model_resume.pth`）：
     - `model_best_origin.pth`：按 `origin_raw_miou` 严格最高（同分取较早轮）保存，消除“按代表点选模、按原始点终评”的目标错位；
     - `model_best_rep.pth`（若与 `best_origin` 同轮则仅写软链/元数据引用，不占双份磁盘）；
     - `model_last.pth`：真实第 50 轮权重（对齐 V3 主评估角色 `last` 与 `best` 双轨校核）。
3. **固定离线随机性与环境预检**：
   - 训练目录创建前强制校验 `HF_HOME` / `HF_HUB_CACHE` 下目标视觉权重可离线加载、核对 `OneCycleLR` 各参数组峰值 `max_lr`（而非预热起点 `max_lr / div_factor`），并记录 `provenance.json`（完整 Git commit SHA、`git status --porcelain`、GPU 型号、PyTorch/CUDA/spconv/flash_attn 版本）。

---

## 二、每个 50 轮实验强制落盘的 4 类轻量过程文件规格

所有实验在 `<run_dir>/telemetry/` 下统一写出以下 4 份标准化文件：

### 2.1 文件一：`first_updates.jsonl`（Step 0 静态契约 + 前 5 次真实更新体检）

在训练启动后 **2 分钟内**写完，用于第一时间拦截实现 Bug、学习率分组错误和初始化休克：

| 字段组 | 具体键名 | 含义与合格判据 |
| :--- | :--- | :--- |
| **Step-0 保底与恒等核验** | `step0_0cam_max_logit_diff` | 在首个诊断 Batch 上，受保护融合架构输入 `0-Cam` 时的 `fused_logits` 与 `point_head_logits` 最大绝对差（闭门旁路架构必须 `== 0.0`） |
| | `step0_outside_fov_changed_pts` | 单前视 `only_front` 输入下，视锥外盲区被融合分支改动的点数（严格限制锥内修正的架构必须 `== 0`） |
| | `step0_residual_norm_ratio` | 零初始化残差分支输出范数与主干特征范数之比（Step 0 应 `== 0.0` 或设计预期极小值，防止历史 `b2_multilayer` 首步 loss 从 `0.22→0.53` 休克底座） |
| **参数组与学习率审计** | `param_groups` | 列表记录每个组：`{name, num_params, trainable, init_lr, configured_max_lr, weight_decay}`（直接杜绝历史 `b4` 因名字含 `block` 被正则误压 10× LR） |
| **前 5 步真实更新梯度** | `update_1..5` | 前 5 次**未发生 AMP 溢出跳步**的真实更新中，各关键子模块（`backbone_3d_enc`, `backbone_3d_dec`, `vision_adapter_lora`, `sparse_upsampler`, `deform_align`, `halluc_head`, `conflict_gate`, `bev_bridge`, `fusion_head`）unscale 后的 `grad_norm_l2`、`param_delta_l2` 及是否有 `nan/inf`（杜绝历史 `local_attention` `tanh(0)` 乘性死门零梯度） |

### 2.2 文件二：`epochs.csv` + `trajectory.jsonl`（第 1～50 轮完整优化动力学）

`trajectory.jsonl` 每 50 次优化步写一行轻量标量；`epochs.csv` **第 1～50 轮每轮一行全量汇总（严禁用抽样步均值冒充全轮均值）**：

- **时间、吞吐与功耗列**：`epoch`, `global_step`, `attempted_steps`, `real_updates`, `amp_skipped_steps`, `data_time_sec`, `train_compute_sec`, `val_sec`, `peak_allocated_gib`, `peak_reserved_gib`, `avg_gpu_power_w`。
- **真实学习率列**：`lr_3d_block`, `lr_3d_head`, `lr_new_fusion`, `lr_2d_peft`（取每轮首末步优化器对象内的真实值）。
- **全分项损失列（同时记录 `raw_*` 未加权原值与 `weighted_*` 加权值）**：
  - 主任务：`loss_total`, `raw_ce_fused`, `raw_lovasz_fused`；
  - 独立纯点监督（若有）：`raw_ce_point`, `raw_lovasz_point`, `weight_point`；
  - 专项辅助项（未启用写 `null`）：`raw_halluc_cos`（3D→2D 幻觉余弦损失）、`raw_ema_kl`（全视角→缺视角自蒸馏 KL）、`raw_ema_feat`、`raw_2d_sparse_ce`、`raw_2d_sparse_lovasz`、`raw_proto_infonce`（跨模态原型对比）、`raw_boundary_contrast`、`raw_bev_bce`、`raw_rkd_kl`。
- **子模块每轮参数相对更新率（判断模块“在真学、已收敛还是躺平”）**：
  $$\rho_m^{(e)} = \frac{\lVert \boldsymbol{\theta}_m^{(e)} - \boldsymbol{\theta}_m^{(e-1)} \rVert_2}{\lVert \boldsymbol{\theta}_m^{(e-1)} \rVert_2 + 10^{-8}}$$
  按子模块分别输出 `rel_update_3d_enc`, `rel_update_3d_dec`, `rel_update_align`, `rel_update_gate`, `rel_update_halluc`, `rel_update_2d_peft`, `rel_update_fusion`。

### 2.3 文件三：`val_slices_epochs.csv` + `scenes/epoch_EEE.npz`（每轮五维正交验证切片）

每轮验证在一次 GPU 前向中，使用**未扰动原始标定预先确定的固定点集分母**（跨所有实验组 100% 一致，绝不因某方法拒配了部分点而改变评测分母！），输出以下完整指标：

1. **全场与 16 逐类明细**：
   - `origin_miou`, `rep_5cm_miou`, `origin_macc`, `origin_oa`；
   - 16 类各自的 `iou_<cls>`, `recall_<cls>`, `precision_<cls>`（直接监控如 `construction_vehicle` 是漏检 `FN` 还是误报 `FP` 爆炸）；
   - `scenes/epoch_EEE.npz`：保存 150 个验证场景各自的 `16×16` `int64` 原始点混淆矩阵（每文件仅 `~33 KB`，50 轮共 `1.6 MB`！支持任意两个实验随时做 2,000 次场景配对 Bootstrap 95% CI 与单场景留一敏感性检验）。
2. **维度一：相机视野覆盖切片（固定几何视锥定义，总和 = 150,248,550 有效标注点）**
   - `miou_fov_front`：前视 `CAM_FRONT` 可投影点（占 `11.20%`）；
   - `miou_fov_other5`：仅其余 5 台环视相机可投影点（占 `65.76%`）；
   - `miou_fov_blind23`：6 台相机均投不到的永久几何盲区点（占 `23.04%`，检验 3D 空间跨盲区传播与点骨干健康度）；
   - `miou_fov_overlap6`：至少落入 2 台相机重叠视野的点（占 `6.52%`，专门检验多视角加权聚合与 DINOv3 去偏置）。
3. **维度二：三维欧氏距离切片（按传感器中心距离 $r = \sqrt{x^2+y^2+z^2}$）**
   - 精细四段：`miou_dist_0_15m`, `miou_dist_15_35m`, `miou_dist_35_50m`, `miou_dist_gt50m`；
   - 兼容历史三段：`miou_dist_0_20m`, `miou_dist_20_40m`, `miou_dist_ge40m`（与 12-21 `D0/P0'` 历史回执无缝对齐）。
4. **维度三：物理边界与粗 Patch 混叠切片**
   - `miou_bnd_depth_jump`：邻域内同时存在异类标签且径向深度跳变 $|\Delta z| > 0.30 + 0.02z$ 的三维前景-背景边界点；
   - `miou_bnd_coplanar`：邻域内存在异类标签但深度连续（$|\Delta z| \le 0.30 + 0.02z$，如 `driveable_surface` vs `sidewalk / other_flat / terrain`）的共面语义边界点；
   - `miou_interior`：非边界物体内部点；
   - `miou_mixed_patch14`：投影落入同一 `14×14` 图像块内含有 $\ge 2$ 种真值语义类别的混叠点子集（专门检验高分稀疏上采样、频域抗混叠与软对齐！）。
5. **维度四：`nuScenes` 原生真实环境切片（零外部数据，解析官方 `scene.description`）**
   - `miou_env_day_clear`（日间晴/多云场景）；
   - `miou_env_night`（官方 `Night` 夜间低照度与车灯眩光场景）；
   - `miou_env_rain`（官方 `Rain` 雨天路面反光与水雾遮挡场景）。
6. **维度五：同前向双头净纠错与单帧在线缺图快照（凡带独立点头架构必出）**
   - `point_head_origin_miou`：同一次骨干前向中独立纯点头的全场原始点 mIoU；
   - `w2r_count`（点头错→融合改对点数）、`r2w_count`（点头对→融合改错点数）、`net_correction_pts = w2r_count - r2w_count`；
   - 每 5 轮（第 `5, 10, 15, 20, 25, 30, 35, 40, 45, 50` 轮）顺带在验证集跑一次极速 `0-Cam` 验证（仅 `<1.5 分钟`），记录 **`val_0cam_miou` 随轮次演化曲线**（一眼看穿模型是从第几轮开始发生模态成瘾掉 0-Cam 的！）。

### 2.4 文件四：`mechanism_probes.jsonl`（特定轮次内部机理探针）

在第 `1, 5, 10, 15, 20, 30, 40, 50` 轮结束时，在预先固定的 **32 帧分层诊断集**（含 12 帧日间复杂路口、8 帧夜间、6 帧雨天、6 帧远距稀疏小目标，且额外在无梯度模式下跑 `clean` / `synth_blur` / `synth_dark` / `yaw_+2deg` 四种受控输入）及 **1 个固定有图训练 Batch** 上采集：

1. **双头共享 3D 骨干梯度冲突探针**（隔离 BN 与优化器状态）：
   - 分别反传 $\mathcal{L}_{\text{fused}}$ 与 $\mathcal{L}_{\text{pt}}$，计算共享 3D 编码器与解码器各 Stage 参数梯度的余弦相似度 $\cos(\mathbf{g}_{\text{fused}}, \mathbf{g}_{\text{pt}})$ 与范数比 $\lVert\mathbf{g}_{\text{fused}}\rVert / \lVert\mathbf{g}_{\text{pt}}\rVert$。
2. **四象限可靠性门控校准审计（所有带门控 $g_i \in [0,1]$ 的模型必测）**：
   - 依据真值 $y_i$、纯点预测 $\hat{y}_i^{\text{pt}}$ 与独立视觉辅助分类预测 $\hat{y}_i^{\text{vis}}$，将可投影有效点划分为互斥四象限：
     - **象限 Q1（双对：$\hat{y}^{\text{pt}}=y,\; \hat{y}^{\text{vis}}=y$）**：记录门值均值 $\bar{g}_{Q1}$；
     - **象限 Q2（点错图对·真互补增益源：$\hat{y}^{\text{pt}}\neq y,\; \hat{y}^{\text{vis}}=y$）**：记录门值均值 $\bar{g}_{Q2}$（**理想门控必须高开！**）；
     - **象限 Q3（点对图错·脏图/错配毒药：$\hat{y}^{\text{pt}}=y,\; \hat{y}^{\text{vis}}\neq y$）**：记录门值均值 $\bar{g}_{Q3}$（**理想门控必须压低关门！**）；
     - **象限 Q4（双错：$\hat{y}^{\text{pt}}\neq y,\; \hat{y}^{\text{vis}}\neq y$）**：记录门值均值 $\bar{g}_{Q4}$；
   - 核心判别指标：**非对称消歧裕度 $\Delta g_{\text{asym}} = \bar{g}_{Q2} - \bar{g}_{Q3}$**（对称冲突门控该值接近 `0` 甚至为负；合格的非对称门控在 `clean` 与 `yaw_+2deg / blur` 下均应满足 $\Delta g_{\text{asym}} > +0.10$！），以及四条件门值排序 $\bar{g}_{\text{clean}} > \bar{g}_{\text{blur/dark/yaw2}}$。
3. **按方案自动挂载的专项张量统计**：
   - *高分稀疏上采样 & Deformable 对齐（`G03`）*：边界点 vs 内部点 vs 暗光点的上采样残差门均值 $\bar{\alpha}$；可变形偏移均值 $\mathbb{E}[|\Delta u|], \mathbb{E}[|\Delta v|]$（px）、采样权重香农熵、**地面类 vs 前景类的 Null-Reject 拒配比例**；
   - *10-Sweep 时空异步（`G04`）*：按时间戳分桶（$\Delta t = 0$、`0~0.15s`、`0.15~0.30s`、`0.30~0.45s`）分别统计 **6 大动态类** 与 **静态背景类** 的直接 2D 投影门控权重 $\bar{g}_{\text{time}}$ 及运动补偿偏移模长；
   - *3D→2D 特征幻觉与自蒸馏（`G05`）*：幻觉余弦距离 $d_{\cos} = 1 - \cos(\hat{\mathbf{f}}_{2D}, \mathbf{f}_{2D})$ 在 `Day-Clear`、`Night`、`Synth-Blur`、`Yaw+2°` 下的均值与 AUROC（检验幻觉残差能否可靠检出异常图像）；
   - *选择性 Top-K% 精修（`G06`）*：粗预测熵 Top-20% 选点对真实粗预测错分点的**召回率 `Recall@Top20%`** 与精修前后净纠错；
   - *VFM 适配与原型对比（`G07`）*：重叠视野区跨相机 DINO 特征余弦相似度、2D 稀疏辅助头 mIoU、16 类跨模态原型最近异类余弦裕度；
   - *BEV 全局桥接（`G08`）*：BEV 特征在无激光落点空洞区的有效激活占比、回注门控按距离（`<20m` vs `>40m`）的权重均值比。

---

## 三、50 轮实验失败/无增益时的标准化定量归因矩阵

当某组 50 轮实验跑完未能显著超越直接对照（例如 $\Delta\text{mIoU} < +0.20\text{ pp}$ 或 150 场景 95% CI 跨零）时，严格按以下 6 步定量排查表出具实验分析报告，决定**修复重跑、机制迭代还是果断证伪止损**：

| 排查顺序 | 观测到的日志特征 | 定性归因结论 | 具体改进或止损对策 |
| :---: | :--- | :--- | :--- |
| **Step 1** | `first_updates.jsonl` 中新模块 `grad_norm == 0` 或 `epochs.csv` 中全程 $\rho_m < 10^{-5}$ | **实现断路 / 死门鞍点 / 学习率漏绑**（实验本身无效，不代表路线无效） | 修复计算图断连、去掉双零乘积死门、核对 `param_groups` 真实 `max_lr` 后重跑 |
| **Step 2** | `epochs.csv` 中 `amp_skipped_steps > 500` 或中期出现 `loss` 尖峰、特征范数指数膨胀 | **混合精度数值不稳定**（常见于小温度 $\tau\le 0.07$ InfoNCE、未裁剪深度比值或指数核） | 将该子模块内部强制切为 `fp32`（`torch.amp.autocast('cuda', enabled=False)`）并加 logit `clamp` |
| **Step 3** | 第 15～25 轮验证切片已领先 `+0.5 pp` 以上，但第 30～50 轮 `train_loss` 续降而 `val_miou` 回落、某几类 `FP` 翻倍 | **长尾/适配层后期过拟合**（典型如 2D LoRA 或原型头在固定训练集上死记背景上下文） | 先评 `model_best_origin.pth` 确认峰值真实性；改进版增加 2D 侧 `DropPath/WeightDecay`、第 25 轮冻结 2D 适配层或叠加 `Feat-PieAug` |
| **Step 4** | `miou_fov_front/other5` 上升，但 `miou_fov_blind23` 与 `val_0cam_miou` 下跌，且**双头共享骨干梯度余弦 `< -0.1`** | **双模态梯度拉扯 / 3D 骨干模态成瘾**（如 12-21 `F0` 满训退化根因） | 物理启用 `F05a-G`（切断视觉修正支路向 3D 编码特征的反向梯度）+ `Dual-Mode LN` + 前 15 轮高比例 `0-Cam` 课程 |
| **Step 5** | 目标局部子集（如 `miou_mixed_patch14`、`miou_dist_gt50m`、`miou_env_night` 或 `6.52%` 重叠区）**显著涨 `+1.0~+3.0 pp`**，但因占全场点数比例小或平坦路面微降 `-0.2 pp` 导致全场总分仅 `+0.15 pp` | **局部机制确实成立，但全场摊薄或存在平坦区轻微副作用**（绝不可盲目判无效！） | ① 保留局部切片正结论写进机理分析；② 增加几何平坦面/高置信区安全阀（如高 `planarity` 路面压制高频/偏移）消除 `-0.2 pp` 副作用，即可转化为全场净涨点 |
| **Step 6** | Step 1–4 全部健康（梯度充沛、收敛平稳、无梯度冲突），且**连该模块专门瞄准的目标物理切片与专项探针（如 $\Delta g_{\text{asym}}$ 或混块净纠错）也相对等参数控制组无改善（`< +0.15 pp`）** | **该路线在 `nuScenes` 32 线稀疏点云条件下被充分匹配协议实证证伪 `[E1 负结果]`** | **果断止损，不再微调超参**！将完整的 50 轮对照曲线与过程探针归档为论文宝贵的反面实证（排除竞争假设同样是高含金量科研贡献） |
