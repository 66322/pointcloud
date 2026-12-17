# 第一阶段自检报告：上一轮 10 项方案逐项代码审计（Round 1 `a4938d36`）

> **审计基准提交**：`gemini@a4938d3664f34ebe0a4dd8bc828f490c21693994`  
> **审计日期**：2026-12-17  
> **审计范围**：上一轮新增的 4 个实验包、10 项候选方案（`IMG-FREQ-01/02/03`、`PT-GEOM-01/02/03`、`ALIGN-CORR-01/02`、`FUSE-SPATIAL-01`、`FUSE-QUAL-02`）及其全部模块、训练/评测入口、配置 JSON、诊断函数与测试。  
> **审计底线**：按 `AGENTS.md` §2.1 与第二轮 §2，本报告仅作执行者自查与缺陷登记，**不替代 Codex 独立科研复检**；严禁用合成/mock 测试宣称真实上游训练链路可用。

---

## 1. 总体结论（直面问题）

上一轮（`a4938d36`）虽然完成了 10 项方案的 PyTorch 核心子模块数学编写与合成张量冒烟测试，但在**真实上游底座接口对接、完整训练/评测入口、诊断落地与配置驱动执行**四个工程关键链路上存在严重缺口：

- **可确认的阻断级/高危级缺陷共 28 项**（含用户已指出的 7 项 + 本轮逐行比对 `_rgb_base` / `_ptv3_base` / `_ditr_base` 及既有同级完整实现并运行真实底座契约回归测试后新发现的 **21 项**真实上游契约、可变对象别名与数值缺陷）。
- 按三层管理口径（第二轮 §7），上一轮在 `a4938d36` 提交时的真实状态实际上均**未达到**“第三层：可执行实验库”，只能定级为“模块原型 + 合成单测”；其中 3 个方向的 `train.py` 存在直接 `SystemExit` 的空壳，`IMG-FREQ-01` 的 `train.py`/`evaluate.py` 调用了不存在的底座函数与错误批次键名，`IMG-FREQ-02/03` 根本未编写 DITR 训练/评测入口。
- 本轮第一阶段将**优先且完整地修复全部 28 项不改变已确认科研设计的实现/接口缺陷**，并编写针对真实底座契约（批次键、协议校验、检查点原子读写/续训、诊断落盘、混合精度与冻结审计、无图等价、Mix3D 隔离、可变 `Point` 字典快照与模块命名隔离）的回归测试；涉及科研设计/对照变量/算子替换的改动登记至第二阶段报告 [09_design_critique_and_control_gaps.md](09_design_critique_and_control_gaps.md)，待用户确认后再动结构。

---

## 2. 逐项方案 10 维审计总览

> 审计维度（对应第二轮 §2）：① 数学实现与设计文档一致性 ② 真实上游接口匹配 ③ 数据/增强/标签键 ④ 模型构建与预训练加载 ⑤ 损失/优化器/参数组/调度 ⑥ 梯度/更新/冻结策略 ⑦ 权重保存/恢复/评测 ⑧ 配置实际控制执行 ⑨ 机制诊断与原始结果归档 ⑩ 单卡/多卡/AMP/显存风险。  
> 标记：`PASS`=本机已核实与设计一致；`BUG-FIX`=发现确定缺陷且本阶段直接修复；`UNVERIFIED-SERVER`=需服务器真实上游/数据/GPU 核验（已登记）。

| 方案编号 | 包路径 | ①数学 | ②上游接口 | ③数据/标签 | ④构建/权重 | ⑤损失/优化/LR | ⑥梯度/冻结 | ⑦存盘/续训/评测 | ⑧配置控制 | ⑨诊断归档 | ⑩AMP/DDP/显存 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `IMG-FREQ-01` | `image/frequency_guidance_positions/` | PASS | **BUG-FIX** (调用不存在函数) | **BUG-FIX** (`labels/valid`→`cls/mask`) | **BUG-FIX** (缺 `load_trainable_state`) | **BUG-FIX** (空批/调度/选模口径) | **BUG-FIX** (验证期强开 `enable_grad`!) | **BUG-FIX** (缺原子 ckpt/resume/身份) | **BUG-FIX** (缺 `_rgb_base` 校验键) | **BUG-FIX** (`patch_sep` 丢弃; 缺 drift/edge) | **BUG-FIX** (评估显存泄漏) |
| `IMG-FREQ-02` | `image/frequency_guidance_positions/ditr_hook.py` | PASS | **BUG-FIX** (全局覆写 `api.get_image_feat`) | **BUG-FIX** (无真实 DITR 入口) | **BUG-FIX** (缺 `FrozenDINOv2` 兼容) | **BUG-FIX** (缺 DITR 训练循环) | **BUG-FIX** (缺冻结审计) | **BUG-FIX** (完全缺失 `ditr_train`/`ditr_evaluate`) | **BUG-FIX** (JSON 不符 `_ditr_base` 协议) | **BUG-FIX** (未落盘) | **BUG-FIX** (AMP fp16/fp32 混算风险) |
| `IMG-FREQ-03` | `image/frequency_guidance_positions/` (`SpatialFreqTokenResidual`) | PASS | **BUG-FIX** (同上) | **BUG-FIX** (缺退化增强接入) | **BUG-FIX** (同上) | **BUG-FIX** (`frequency_band_consistency_loss` 从未被调用!) | **BUG-FIX** (缺双前向教师 detach 链路) | **BUG-FIX** (完全缺失训练/评测入口) | **BUG-FIX** (同上) | **BUG-FIX** (未落盘) | **BUG-FIX** (双前向显存/AMP 需守卫) |
| `PT-GEOM-01` | `point/geom_modulated_backbone/` (`GeoModLocalBlock`, `PointROPERegionAttention`) | PASS | **BUG-FIX** (未继承 `PointModule`; `norm1` 假定裸 LN) | **BUG-FIX** (`source_frame` 在真 PTv3 不存在，须用 `source_frames.py`) | **BUG-FIX** (非 dry-run 直接退出) | **BUG-FIX** (`nn.Sequential` 把 RoPE 区域注意力锁死在 `0.1× block` LR!) | **BUG-FIX** (缺首步更新/梯度审计) | **BUG-FIX** (`train.py` L65 退出; 无 `evaluate.py`) | **BUG-FIX** (JSON 不符 `_ptv3_base` 协议) | **BUG-FIX** (未接入每轮/终评落盘) | UNVERIFIED-SERVER (`spconv` CUDA 吞吐) |
| `PT-GEOM-02` | `point/geom_modulated_backbone/` (`BoundaryCompetitiveUnpoolHead`, `gpu_multiscale_boundary_loss`) | PASS | **BUG-FIX** (裸闭包改 `forward`, 缺 `proj_image_feat` 守卫) | **BUG-FIX** (Mix3D `frames=-1` 分组冲突!) | **BUG-FIX** (同上) | **BUG-FIX** (`gpu_multiscale_boundary_loss` 未接入 `ptv3_geom` 损失!) | **BUG-FIX** (同上) | **BUG-FIX** (同上; 无 `evaluate.py`) | **BUG-FIX** (同上) | **BUG-FIX** (未落盘) | PASS (fp32 守卫已开) |
| `PT-GEOM-03` | `point/geom_modulated_backbone/standalone_geolitept.py` | **BUG-FIX** (缺 Lovász 损失，与配置声明不一致) | **BUG-FIX** (未接入 `_ptv3_base` 数据/验证/TTA 接口) | **BUG-FIX** (缺 `255` 忽略保护 & `source_frames`) | **BUG-FIX** (非 dry-run 退出) | **BUG-FIX** (缺完整 CE+Lovász+边界损失 + 参数组) | **BUG-FIX** (缺首步审计) | **BUG-FIX** (`train.py` 退出; 无 `evaluate.py`) | **BUG-FIX** (JSON 未驱动 `decoder_mode`/backend/loss 权重) | **BUG-FIX** (未落盘) | **BUG-FIX** (BN/fp16 需核查) |
| `ALIGN-CORR-01` | `alignment/ditr_prefusion_correspondence/` | **BUG-FIX** (设计要求 `enc[1..4]` 掩码池化，代码只写了死键 `lab_image_valid` 未挂钩!) | **BUG-FIX** (`self.enc[1:]` 切片会破坏 `PointSequential`; 猜 `enc_channels=32`) | **BUG-FIX** (非 dry-run 退出) | **BUG-FIX** (缺 `FrozenDINOv2` 兼容) | **BUG-FIX** (缺真实 DITR 训练入口) | **BUG-FIX** (缺首步/冻结审计) | **BUG-FIX** (`train.py` L45 退出; 无 `evaluate.py` 及偏航/平移扰动评测) | **BUG-FIX** (JSON 不符 `_ditr_base` 协议) | **BUG-FIX** (未落盘) | **BUG-FIX** (`(N,6,1024)` fp32 分配 ~8.85 GiB OOM 风险!) |
| `ALIGN-CORR-02` | `alignment/ditr_prefusion_correspondence/` (`MultiViewReliabilityAggregator`) | PASS | **BUG-FIX** (同上) | **BUG-FIX** (同上) | **BUG-FIX** (同上) | **BUG-FIX** (同上) | **BUG-FIX** (同上) | **BUG-FIX** (同上; 缺 6.52% 重叠区独立分层统计) | **BUG-FIX** (同上) | **BUG-FIX** (未落盘) | **BUG-FIX** (只对重叠点物化多视角特征可降 15× 显存!) |
| `FUSE-SPATIAL-01` | `fusion/protected_spatial_fusion/` | PASS | **BUG-FIX** (缺 `forward_point_only`, 缺 `correction_mask` 键, 40 cm 池化未剔除 Mix3D 混帧格) | **BUG-FIX** (非 dry-run 退出) | **BUG-FIX** (`freeze_point_backbone=True` 时未冻结 BN `eval()` 态; 缺 `--init-point-weight`) | **BUG-FIX** (缺真实 DITR 训练入口与分项损失记录) | **BUG-FIX** (缺 `FrozenDINOv2` 兼容与冻结复核) | **BUG-FIX** (`train.py` L49 退出; 无 `evaluate.py` 及 6/3/1/0-cam 评测) | **BUG-FIX** (JSON 不符 `_ditr_base` 协议) | **BUG-FIX** (`diagnostics.py` 完全未接入训练/评测) | **BUG-FIX** (缺 `spconv` 后端切换与 DDP `keepalive` 核查) |
| `FUSE-QUAL-02` | `fusion/protected_spatial_fusion/quality.py` | **BUG-FIX** (`view_t * 0.25` 在 ImageNet 归一化空间是拉向灰均值，不是暗光!) | **BUG-FIX** (同上) | **BUG-FIX** (同上) | **BUG-FIX** (同上) | **BUG-FIX** (同上) | **BUG-FIX** (同上) | **BUG-FIX** (同上; 缺 blur/dark/yaw 评测) | **BUG-FIX** (同上) | **BUG-FIX** (`gate_calibration_summary` 未接入) | PASS (fp32 守卫已开) |

---

## 3. 全部 28 项已确认代码缺陷明细与本阶段修复动作

### A. 图像分支：`frequency_guidance_positions/`（`IMG-FREQ-01/02/03`）

1. **`BUG-IMG-01`（CRITICAL，用户已指出 #4）`train.py` L85–106 & `evaluate.py` L43–60 调用不存在的 `_rgb_base` 函数**：
   - 原代码调用 `pathmod.resolve_paths()`、`pathmod.configure_hf_offline()`、`base_setup.seed_everything()`、`base_pipeline.build_loaders()` 及错误签名的 `base_setup.build_scheduler(optimizer, proto, total_steps)`。
   - 真实 `_rgb_base` 契约（核对 `_rgb_base/{paths,pipeline,setup,train,evaluate}.py`）：`pathmod.load(args.paths)`、`pathmod.prepare_output`、`pathmod.check_subset`、`pipeline.FrameDataset` + `EpochSampler` + `collate` + `isolated_seed`、`setup.build_scheduler(optimizer, total_steps, values)`。
   - **修复**：完全重写 `train.py` 与 `evaluate.py`，直接按真实 `_rgb_base` 函数与签名装配，并与 `_rgb_base` 共享同一数据划分、增强、稀疏标签生成、选模口径与原子检查点格式。
2. **`BUG-IMG-02`（CRITICAL，用户已指出 #5）错误批次键名 `batch["labels"]` / `batch["valid"]`**：
   - `_rgb_base/pipeline.py:collate` L190 实际输出键为 `batch["cls"]` 与 `batch["mask"]`。
   - **修复**：全部改为读取 `batch["cls"]` 与 `batch["mask"]`，并在回归测试中直接走 `_rgb_base/pipeline.py:collate` 生成的真实批次验证。
3. **`BUG-IMG-03`（CRITICAL，本轮新发现）`models.py` L345 验证/评测期强制开启 `torch.enable_grad()` 导致显存爆炸**：
   - 原代码 `ctx = torch.enable_grad() if requires_grad else torch.no_grad()` 在 `eval()` / `with torch.no_grad():` 外层下仍强开 autograd，使变体 A/B/C 在验证与评测期缓存全部 24 层 ViT-L 激活图。
   - **修复**：改为 `effective_grad = bool(requires_grad and torch.is_grad_enabled())`，确保 `no_grad`/`inference_mode` 严格零计算图；并删除 L296–306 死代码 `make_patch_hook`。
4. **`BUG-IMG-04`（CRITICAL，本轮新发现）`models.py` 缺失 `load_trainable_state()` 与 `_rgb_base/checkpoint.py` 不兼容**：
   - `_rgb_base/checkpoint.py` 续训/评测调用 `model.load_trainable_state(state["trainable"])`，且校核 `identity`（treatment/protocol/encoder_fingerprint/head_seed）。
   - **修复**：在 `FrequencyPositionSegmentor` 实现 `load_trainable_state(state_dict)`（严格校验非编码器可训练键），并在 `train.py`/`evaluate.py` 完整接入 `_rgb_base/checkpoint.py` 的 `model_best.pth` + `model_resume.pth` + `--resume`。
5. **`BUG-IMG-05`（HIGH，本轮新发现）训练损失、空批跳步与选模口径偏离 `_rgb_base`**：
   - 原 `train.py` L59 空批返回 0 损失后仍 `optimizer.step()` + `scheduler.step()`，且选模用 `all16` 均值而非 `_rgb_base` 的 `sparse_miou_pct`（仅对有真值支持的类平均），亦缺少非有限 loss 守卫与 `epochs.csv` / `trajectory.jsonl` / `scene_confusion.npz` / `first_step.json` / `status.json` / `summary.json`。
   - **修复**：直接调用 `pipeline.pixel_ce` + `pipeline.image_mean_ce` + `pipeline.per_image_ce` 与 `record.*`，完整对齐 `_rgb_base` 协议与落盘产物。
6. **`BUG-IMG-06`（HIGH，用户已指出 #6）机制诊断未真正接通并归档**：
   - `train.py` L181 计算 `patch_sep_acc` 后从未写入 JSONL；`pretrained_feature_drift` 和 `edge_vs_noise_selectivity` 从未被训练/评测调用。
   - **修复**：在 `train.py`（按 `config["diagnostics"]["snapshot_epochs"]`）与 `evaluate.py` 完整落盘 `mechanism_diagnostics.jsonl` / `diagnostics` 字段：radial FFT 频带比、混合 patch 类间概率散度 vs 纯 patch、相对未改冻结 ViT 的余弦相似度/相对 L2 漂移、阶跃边缘 vs 高斯噪声选择比、以及各参数组首步与周期梯度/权重更新审计。
7. **`BUG-IMG-07`（HIGH，本轮新发现）`configs/frequency_positions_50ep.json` 不兼容 `_rgb_base/paths.py:verify_protocol`**：
   - 补齐 `_rgb_base` 全部必需协议块（`data`、`labels`、`model`、`augmentation`、`variants.deferred`、`protocol.optimizer`/`scheduler`/`amp`），使 `verify_protocol` 逐项严格通过，且配置字段真实控制训练/诊断行为。
8. **`BUG-IMG-08`（CRITICAL，用户已指出 #7）`IMG-FREQ-02/03` 缺失真实 DITR 训练/评测入口且 `ditr_hook.py` 存在全局污染与 AMP 风险**：
   - `ditr_hook.py` L263 覆写模块级全局 `api.get_image_feat`（同一进程存在多个模型时会串扰）；`DepthBarrierFreqFusion` 未在 `autocast(enabled=False)` 或统一 dtype 下保护卷积与插值；`IMG-FREQ-03` 的 `frequency_band_consistency_loss` 从未被任何训练循环调用。
   - **修复**：
     1. 将 `install_ditr_frequency_guidance` 改为**实例级**绑定（包装 `model.backbone.forward` 或在 `img_enc` 外层做实例绑定，不污染全局 `api.get_image_feat`！）；对 `DepthBarrierFreqFusion` 加 float32/dtype 守卫并支持 `data.get("image")` 5D/4D 校验。
     2. 编写完整 `_ditr_base` 接线入口 **`ditr_train.py`** 与 **`ditr_evaluate.py`**（含 `torchrun` 单/双卡 DDP、`FrozenDINOv2` 兼容冻结、OneCycleLR、AMP、断点续训、`IMG-FREQ-03` 50% 退化暴露 + `frequency_band_consistency_loss` 双前向监督、6/1/0 相机及 blur/motion/dark 退化评测、机制诊断落盘）。
     3. 更新 `configs/ditr_depth_barrier_freq_50ep.json` 对齐 `_ditr_base/setup.py` 全部必需字段。

### B. 点云分支：`geom_modulated_backbone/`（`PT-GEOM-01/02/03`）

9. **`BUG-PT-01`（CRITICAL，用户已指出 #1）`train.py` L65–68 非 dry-run 直接退出且缺失 `evaluate.py`**：
   - **修复**：编写完整 `_ptv3_base` 接线 `train.py` 与 `evaluate.py`，同时支持 `--arch ptv3_geom`（全部 5 个消融模式）与 `--arch geolitept`（`lite_competitive` / `symmetric`），复用 `_ptv3_base` 真实数据、Mix3D、OneCycleLR、AMP、断点恢复、逐轮普通验证与 6019 帧原始点 1-pass / 10-TTA 评测及分层指标。
10. **`BUG-PT-02`（CRITICAL，本轮新发现）`blocks.py:install_ptv3_geom_backbone` 与真实 PTv3 `PointSequential` / `Block` 不兼容**：
    - 真实 PTv3 `PointSequential` 只对 `api.PointModule` 子类传 `Point` 对象；`GeoModLocalBlock` 与区域注意力包装块未继承 `api.PointModule`。
    - 真实 PTv3 `Block.norm1` 可能是 `PointSequential`（吃 `Point` 不是 `Tensor`）或 `nn.LayerNorm`；`stage.named_children()` 在嵌套 `PointSequential` 下漏检块；`child.norm1.normalized_shape[0]` 在 `PointSequential` / `BatchNorm1d` 上直接崩溃。
    - **修复**：参照已验证的 `local_global_encoder/model.py` L455–555，动态继承 `(GeoModLocalBlock, api.PointModule)` / `(RegionPointBlock, api.PointModule)`，通过 `SerializedAttention` 发现并定位父 `Block`，安全提取通道数与 `norm1/norm2/mlp/drop_path`（仅复用接受 `Tensor` 的归一化层，否则按通道构造，绝不把 `PointSequential` 当 `Tensor` 调）。
11. **`BUG-PT-03`（CRITICAL，本轮新发现）`PointROPERegionAttention` 被 `nn.Sequential` 误锁进 `0.1× block` LR 组**：
    - 原 `blocks.py` L373 把 `rope_mod` 塞进 `stage3.block{k}`，导致路径含 `block` 子串，被 `_ptv3_base` `keyword="block"` 压到 `0.0002` LR。
    - **修复**：参照 `local_global_encoder/model.py` L422–443，将所有 `PointROPERegionAttention` 统一注册在 `model.lab_geom_region`（路径不含 `block` → 准确拿到 `0.002` 峰值 LR！），并在 `train.py` 启动时强制做参数组 LR 审计断言！
12. **`BUG-PT-04`（HIGH，本轮新发现）Mix3D 真实原帧隔离未接通 `_ptv3_base/source_frames.py` 且 `frames=-1` 存在分组碰撞**：
    - 原 `blocks.py` L100/L397 读 `point.get("source_frame")`（真实 PTv3 中无此键），且 `PointROPERegionAttention` 按 `offset` 分帧未按 Mix3D 原帧分开；`BoundaryCompetitiveUnpoolHead` 未隔离 `frames < 0`（混帧格）导致多个 `-1` 格错拼进同一组。
    - **修复**：统一调用 `_ptv3_base/source_frames.py:source_frames(point)`（无 `unmix3d_offset` 时回退 `point.get("source_frame")` 或 `offset`），在 `BoundaryCompetitiveUnpoolHead` 对 `frames < 0` 分配互异负索引使其严格落入 `support == 1` 并置零残差，与 `parent_child_decoder/model.py` L93 一致。
13. **`BUG-PT-05`（HIGH，本轮新发现）`BoundaryCompetitiveUnpoolHead` 安装包装与 `gpu_multiscale_boundary_loss` 断链**：
    - 原安装直接把闭包赋给 `st.forward`，且 `gpu_multiscale_boundary_loss` 未接入 `ptv3_geom` 训练损失。
    - **修复**：用 `BoundaryCompetitiveUnpoolWrapper(nn.Module)` 挂载至 `st.lab_bc_unpool`（不含 `block` → 获 `0.002` LR），记录最新 5 cm 特征与 `pooling_inverse` 供 `train.py` 在启用 `boundary_loss_weight > 0` 时真正计算并反传 `gpu_multiscale_boundary_loss`（同时记录分项损失与诊断 JSONL）。
14. **`BUG-PT-06`（HIGH，本轮新发现）`GeoLitePTNet` 缺失多类 Lovász 损失、val loss 与 `255` 忽略保护**：
    - 配置声称 `CE + multi-class Lovasz (+ 0.1x boundary)`，但代码仅算 `F.cross_entropy`。
    - **修复**：在 `geometry_ops.py` 实现纯 PyTorch 精确多类 `multiclass_lovasz_softmax_loss`（与 Pointcept `LovaszLoss(mode="multiclass")` 数学一致），并在 `GeoLitePTNet.forward` 中计算 `CE + Lovasz (+ boundary_loss)`（同时支持 `ignore_index=-1` 与 `255`、训练和验证期均返回 `loss`），并更新 `configs/pt_geom_50ep.json` 通过 `_ptv3_base/paths.py:verify_protocol` 逐项核对。

### C. 跨模态对应分支：`ditr_prefusion_correspondence/`（`ALIGN-CORR-01/02`）

15. **`BUG-AL-01`（CRITICAL，用户已指出 #2）`train.py` L45 非 dry-run 直接退出且缺失 `evaluate.py`**：
    - **修复**：编写完整 `_ditr_base` 接线 `train.py` 与 `evaluate.py`（支持 `clean` / `only_front` / `none` 及可控外参偏航 `yaw_p1`/`yaw_m1`/`yaw_p3`/`yaw_m3` 与平移 `tx_020` 评测，含 6.52% 重叠区独立分层指标与机制诊断落盘）。
16. **`BUG-AL-02`（CRITICAL，本轮新发现）`correspondence.py` L444/L458 对 `PointSequential` 执行切片 `self.enc[1:]` 会在真实 DITR 崩溃**：
    - **修复**：改为 `for idx, stage in enumerate(self.enc):` 逐级调用，并在 `idx == 0` 之后执行融合前匹配；解码循环改为 `for stage in self.dec: point = stage(point)`。
17. **`BUG-AL-03`（CRITICAL，本轮新发现）设计要求 `enc[1..4]` 掩码池化与有效行隔离，代码写了死键 `lab_image_valid` 却未挂钩 `SerializedPooling` / `SerializedUnpooling`**：
    - **修复**：在 `install_ditr_prefusion_correspondence` 中复用 `scale_division`/`invalid_visual_isolation` 经验证的掩码最大池化与有效行投影（保留完整 4 级 DITR 注入），确保 `lab_image_valid` 真正隔离无效点与空簇。
18. **`BUG-AL-04`（HIGH，本轮新发现）`pt_ch` 硬猜默认 32 且 `per_view_feat` 全量 `(N, 6, 1024)` fp32 分配 ~8.85 GiB 存在 OOM 风险**：
    - **修复**：动态检查 `backbone.embedding` / `enc0` 真实输出通道（绝不静默硬猜）；**仅对同时落入 ≥2 路相机的重叠点（~6.52%）物化多视角缓冲区**，单视角点直接累加至 `(N, C)`，将多视角特征峰值显存降低约 **15×** 且数学完全等价；消除 `matched_feat[m_v] = ...` 原地写冲突，确保 autograd 安全。
19. **`BUG-AL-05`（HIGH，本轮新发现）`configs/prefusion_correspondence_50ep.json` 不符合 `_ditr_base` 协议字段**：
    - **修复**：补齐完整 `_ditr_base` 协议字段与 `correspondence` 配置块（`mode`、`query_dim`、`center_bias`、`null_init_bias`、`metric_dilation_m`、`nominal_focal_px`），并保证配置字段真正传入安装函数。

### D. 融合与鲁棒分支：`protected_spatial_fusion/`（`FUSE-SPATIAL-01`, `FUSE-QUAL-02`）

20. **`BUG-FU-01`（CRITICAL，用户已指出 #3）`train.py` L49 非 dry-run 直接退出且缺失 `evaluate.py`**：
    - **修复**：编写完整 `_ditr_base` 接线 `train.py` 与 `evaluate.py`（完整复用 `point_independent_correction` 架构契约：兼容 `FrozenDINOv2` 冻结、双输出 `fused` + `point_head` + `closed_vision`、锥外零改动硬校验、6/3/1/0 相机 + blur/dark 评测、`--skip-vision` 0-cam 零视觉快通、支持 Stage 1 `--init-point-weight` + `--freeze-point-backbone`）。
21. **`BUG-FU-02`（CRITICAL，本轮新发现）`quality.py` L126 暗光退化在 ImageNet 归一化空间直接乘 `0.25` 实际生成灰图而非暗图**：
    - 在 ImageNet 归一化空间 $z = (x - \mu)/\sigma$ 中直接乘 0.25 会把像素拉向均值 $\mu \approx 0.45$（低对比灰图），不是暗光 $0.25x$。
    - **修复**：改为精确归一化空间暗光公式 $z' = \alpha z + (\alpha - 1)\mu/\sigma$（与 `rgb_quality_consistency/model.py` L31 同口径！），并在回归测试中断言反归一化后严格等于原图像素 × $\alpha$。
22. **`BUG-FU-03`（CRITICAL，本轮新发现）`ditr_installer.py` 缺失 `forward_point_only` 与 `correction_mask` / `correction_gate` 键**：
    - **修复**：挂载 `model.forward_point_only(data)`（直接走纯点路径跳过视觉编码与融合分支），并在前向返回中同时提供 `correction_mask` / `correction_gate` 与 `own_valid` / `gate`。
23. **`BUG-FU-04`（HIGH，本轮新发现）`freeze_point_backbone=True` 时未锁定 `backbone`/`seg_head` 为 `eval()` 态**：
    - 训练循环调用 `model.train()` 会把冻结的点云骨干 `BatchNorm1d` 切回训练态并污染 running stats。
    - **修复**：在 `freeze_point_backbone=True` 时覆盖 `backbone.train` 与 `seg_head.train` 强制保持 `eval()` 并提供 `verify_frozen_state()` 复核。
24. **`BUG-FU-05`（HIGH，本轮新发现）`frame_safe_parent_pool` 的 40 cm `pooled_max` 未剔除 Mix3D 跨帧合并格**：
    - `fine_diff` 按 `(orig_frame, cell40)` 分组已安全，但 `pooled40_max` 直接按 `cell40` 聚合，若 Mix3D 两帧在同一 40 cm 格碰撞会混入跨帧图像特征。
    - **修复**：对每个 40 cm 格检查 `min(orig_frame) == max(orig_frame)`，对跨帧碰撞格置 `observed40 = False` 与 `pooled_max = 0`，做到 40 cm 与 5 cm 双尺度严格 Mix3D 帧隔离。
25. **`BUG-FU-06`（HIGH，用户已指出 #6）`diagnostics.py` 完全未接入训练与评测流程**：
    - **修复**：在 `train.py` 与 `evaluate.py` 完整接入 `net_correction_breakdown`（锥内/锥外错转对、对转错、净纠错）与 `gate_calibration_summary`（门控分位与覆盖-准确率分箱），每轮写入 `fusion_diagnostics.jsonl` 并在评测写入 `summary.json`。
26. **`BUG-FU-07`（HIGH，本轮新发现）`configs/protected_spatial_fusion_50ep.json` 不符 `_ditr_base` 协议且配置参数未驱动实际执行**：
    - **修复**：补齐 `_ditr_base` 完整协议字段与 `fusion` 参数块（`width`、`conv_backend`、`point_loss_weight`、`aux_vis_loss_weight`、`amd` 概率），并由 `train.py` / `evaluate.py` 真正读取控制执行。
27. **`BUG-FU-08`（CRITICAL，本轮契约回归测试直接捕获）`ditr_installer.py` 保存可变 `Point` 字典引用导致 40 cm 特征被后续解码层原地覆写**：
    - 在真实 Pointcept/DITR 中，`SerializedUnpooling` 会对同一个可变 `Point` 字典执行原地 `pt["feat"] = ...`。`dec_pts.append(pt)` 保存的是同一字典引用而非张量快照，导致 `dec[1]` 执行后 `dec_pts[0]["feat"]` 被覆盖成 20 cm/32 通道张量，引发 `LayerNorm` 维度崩溃（本轮新写的 `test_fuse_spatial_darken_mix3d_freeze_bn_and_forward_point_only` 首跑即精准抓出此隐藏致命 Bug）。
    - **修复**：在 `_run_pure_point_backbone` 每级 `dec_s(pt)` 后立即快照 `{"feat": pt["feat"], "grid_coord": ..., "offset": ..., "coord": ...}`，确保 `dec_snaps[0]` 永远指向真实 40 cm 解码张量。
28. **`BUG-HYG-01`（MEDIUM，本轮契约回归测试直接捕获）跨包裸 `import model` 造成 `sys.modules["model"]` 命名污染**：
    - 多个实验包均含同名 `model.py`（`_rgb_base/model.py` 与 `local_global_encoder/model.py`），在同进程导入时裸 `import model` 会相互覆盖 `sys.modules["model"]`。
    - **修复**：在 `frequency_guidance_positions/models.py`、`geom_modulated_backbone/{blocks,train}.py`、`protected_spatial_fusion/{spatial_fusion,train}.py` 改用 `importlib.util.spec_from_file_location` 配合包前缀唯一模块名加载底座 `model.py`。

---

## 4. 本阶段未解决且受本地环境限制的服务器侧风险清单

即使完成上述 28 项修复并通过本地真实底座契约回归测试，**以下事项在本机无服务器环境/数据/权重下无法验证，严禁宣称“服务器一次通过”**：

1. **真实 Pointcept / DITR `f66d1da` 与 `spconv` CUDA ABI**：本机未安装 Pointcept 与 `spconv` CUDA 扩展；`GeoModLocalBlock`、`Spatial3DResidualBlock` 的 `spconv` 后端及 `PointTransformerV3` 真实属性名（`norm1`、`proj_image_feat`、`FrozenDINOv2`、`unmix3d_offset`）仍需在 H100 服务器首次用 `--probe-batch`（DITR 组）或短程 1-batch 冒烟核验。
2. **离线 DINOv2-L/14 HF 缓存与多卡 DDP 显存/吞吐**：`IMG-FREQ-01` 变体 A/B/C（开启 ViT 梯度检查点但需反传 24 层 ViT-L）在单卡 H100 `batch=12` 下的真实峰值显存与吞吐、以及 `ALIGN-CORR` / `FUSE-SPATIAL` 在 `torchrun --nproc_per_node=1` 与 `2` 下的 DDP `find_unused_parameters` / AMP 跳步一致性尚未实测。
3. **真实 nuScenes `info.pkl` 键名与 6019 帧原始点评测**：`pointcloud_lab` 的相机外参扰动与 `labels.frame_targets` 稀疏投影在真实 `info.pkl` 下的覆盖统计需服务器首帧核查。
4. **科研设计本身的对照缺口**：上述修复严格不改动已确认科研机制；机制层面的控制变量缺陷（例如无频率高分旁路对照、深度连续异类边界失效等）已单列于 [09_design_critique_and_control_gaps.md](09_design_critique_and_control_gaps.md)，待用户审定。
