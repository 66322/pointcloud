# 本地验证报告与未完成真实训练链路风险清单（Round 1 + Round 2 · `gemini` 分支）

> **更新日期**：2026-12-17（Batch 7 修复复验完成）
> **双本地验证环境**：
> 1. **Base Python `3.13.5`**（`E:\Anaconda\miniconda\python.exe`，支持 `pointcloud_lab` Py3.10+ 类型注解，完整执行 `_rgb_base` 端到端训/存/重载/评、全部 4 套 smoke、仓库历史计划守卫、mock 评测边界与文献 v2.2 校验器）；
> 2. **Conda `dl` Python `3.9.23` + PyTorch `2.4.1+cu118`（CUDA `available=True`）**（`E:\Anaconda\miniconda\envs\dl\python.exe`，执行真实本地 GPU CUDA 前反向与契约回归）。
>
> **诚实边界声明（严禁越界）**：本报告全部测试均为**本地静态语法 / 协议 JSON 校验 / 真实共享底座接口契约回归 / 合成张量 CPU+CUDA 前反向 / 初始化恒等性 / 梯度与参数更新 / 诊断落盘验证**；**绝不等同于服务器真实 nuScenes 数据、真实离线 DINOv2-L、真实 Pointcept/DITR `f66d1da`、`spconv` CUDA 或 50 轮正式训练验收**！

---

## 一、Round 2 Phase 1（Batch 7 `61ad4d3`）全量实测通过记录

### 1.1 可复现命令

```powershell
# 1) Base Python 3.13.5 全量回归（接口契约 + 4 套 smoke + AST/配置 + 历史计划守卫 + mock 边界）
E:\Anaconda\miniconda\python.exe -m unittest `
  tests\test_redesign_v2_interfaces.py `
  tests\test_redesign_v2_suite.py `
  tests\test_historical_plan_guard.py `
  tests\test_mock_eval_boundary.py -v

# 2) 活跃文献库 v2.2 验证脚本
E:\Anaconda\miniconda\python.exe docs\literature\scripts\test_validate.py

# 3) Conda dl Python 3.9.23 + CUDA GPU 回归（接口契约 + 4 套 CPU+CUDA smoke + AST/配置）
E:\Anaconda\miniconda\envs\dl\python.exe -m unittest `
  tests\test_redesign_v2_interfaces.py `
  tests\test_redesign_v2_suite.py -v
```

### 1.2 实测结果总览（0 失败 / 0 报错）

| 测试套 | 解释器与设备 | 覆盖内容 | 实测结果 |
|---|---|---|---|
| `tests/test_redesign_v2_interfaces.py`（6 项）+ `tests/test_redesign_v2_suite.py`（3 项）+ 既有守卫（3 项） | Base Python `3.13.5` (CPU) | 全部 28 项 Bug 回归契约（含 `_rgb_base` 端到端训/原子 ckpt/重载/评与 5 项诊断落盘）+ 4 套 smoke + AST/配置链接 + 既有守卫 | **`Ran 12 tests in 105.698s — OK`** |
| `docs/literature/scripts/test_validate.py` | Base Python `3.13.5` | 文献库 v2.2 / v2.1 15 项正向与负向校验用例 | **`15/15 cases behaved as expected`** |
| `tests/test_redesign_v2_interfaces.py`（6 项）+ `tests/test_redesign_v2_suite.py`（3 项） | Conda `dl` Python `3.9.23` (PyTorch `2.4.1+cu118`, **CUDA GPU**) | 全部 28 项 Bug 回归契约 + 4 套 CPU+CUDA smoke + AST/配置链接 | **`Ran 9 tests in 94.382s — OK`** |

### 1.3 新增 6 项真实底座接口契约回归测试（`tests/test_redesign_v2_interfaces.py`）覆盖清单

1. **`test_img_freq_01_rgb_base_contract_train_eval_ckpt_and_no_grad_eval`**（验证 `BUG-IMG-01..07`）：
   - 协议 JSON 通过真实 `_rgb_base/paths.py:verify_protocol`；
   - 真实 `cls`/`mask` 批键（非 `labels`/`valid`）；
   - `BUG-IMG-03` 回归：ViT-grad 变体 `pos_b_patch_embed_evp` 在 `torch.no_grad()` 验证下 `requires_grad == False`（零显存泄漏）；
   - 在 Py3.13 上跑通真实 `run_training_loop` → 原子写入 `model/model_best.pth` + `epochs.csv` + `first_step.json` + `mechanism_diagnostics.jsonl` → 用 `_rgb_base/checkpoint.py:load_best` 经 `load_trainable_state()` 重载 → 跑通 `run_evaluation_loop` 写入 `metrics.json` 与 `per_class.csv`，并断言 5 项机制诊断键全部落盘！
2. **`test_img_freq_02_03_ditr_instance_scoping_deblur_consistency_and_darken`**（验证 `BUG-IMG-08` 与 `IMG-FREQ-03`）：
   - 断言安装后全局 `api.get_image_feat` 未被污染（实例作用域 `try/finally`）；
   - 验证 `compute_deblur_step` 50% 模糊暴露与低/高频分频一致性损失产生有限梯度；
   - 验证归一化空间暗光公式反归一化后严格等于 `orig * alpha`。
3. **`test_pt_geom_ptv3_contract_lr_groups_mix3d_and_geolitept_lovasz`**（验证 `BUG-PT-01..06`）：
   - 协议 JSON 通过真实 `_ptv3_base/paths.py:verify_protocol`；
   - 验证含 `PointNorm` 与 `PointModule` 门禁的模拟 `PointSequential` 前向与 5 cm 边界打包采集；
   - 验证 `lab_geom_region` 与 `lab_bc_unpool` 参数名**均不含 `"block"` 子串**（避免被 `0.1×` LR 分组捕获）；
   - 验证 Mix3D `frames == -1` 混帧格残差严格为 `0.0`；
   - 验证 `GeoLitePTNet` 精确多类 `lovasz_loss > 0`、`ignore_index=255/-1` 防护及验证期返回 `loss`。
4. **`test_align_corr_non_sliceable_enc_masked_pooling_and_compact_overlap`**（验证 `BUG-AL-02..05`）：
   - 模拟不可切片 `PointSequential`（访问 `enc[1:]` 直接报错）验证逐级迭代通过；
   - 验证 `lab_image_valid` 掩码池化挂钩与紧凑仅重叠点多视角缓冲区（降 15× 峰值显存）；
   - 验证 `perturb_projection_coords` 偏航 `yaw_p3` 投影扰动函数。
5. **`test_fuse_spatial_darken_mix3d_freeze_bn_and_forward_point_only`**（验证 `BUG-FU-02..08`）：
   - 精准捕获并验证已修复的 **`BUG-FU-08`（`SerializedUnpooling` 原地覆写可变 `Point` 字典导致 40 cm 特征维度崩溃）**；
   - 验证精确归一化空间暗光 `darken_normalized_image`、Mix3D 40 cm 跨帧格严格隔离、冻结 `backbone`/`seg_head` 调用 `model.train()` 后 BN 仍锁定 `eval()` 态、`forward_point_only` 与 `0-cam` 逐位相等（误差 `0.0`）、锥外 0 改动以及 `diagnostics.py` 两项函数输出。
6. **`test_all_cli_dry_run_entrypoints`**：验证全部 5 个真实训练 CLI 入口（`frequency_guidance_positions/{train,ditr_train}.py`、`geom_modulated_backbone/train.py`、`ditr_prefusion_correspondence/train.py`、`protected_spatial_fusion/train.py`）均能正常解析对应更新后 JSON 配置并零退出码返回。

### 1.4 历史模块级合成指标复核（4 套 `smoke.py` 仍 100% 通过）

- `IMG-FREQ`：Haar DWT/IDWT 无损重构（`atol=1e-5`）、3D 深度阻断跨深度权重衰减 **638×**、6 臂 step-0 误差 `0.0`、冻结 ViT 零更新、全部新频率张量 100% 非零梯度唤醒；
- `PT-GEOM`：细杆 `Linearity=0.9981` / 平面 `Planarity=0.9981, |n_z|=1.0000` / 树冠 `Sphericity=0.6809`、PointROPE 范数守恒 `4.77e-7`、`GeoLitePTNet` 参数 `9.235M / 11.026M`、CUDA 3 步损失平滑下降；
- `ALIGN-CORR`：4 级 DITR 全保留、1024 维仅增 `37,412` 参、4 消融模式全部参数更新；
- `FUSE-SPATIAL`：锐度 417× 区分度、JS 一致/冲突 `0.0000 vs 0.9992`、0-cam 误差 `0.0`、严格锥外改动 `0`、`DS-QGate` 参数 `479,425`。

---

## 二、当前未完成的真实训练链路与服务器侧剩余风险登记（严禁瞒报）

> 遵循第二轮 §9 第 8 项要求，明确登记**尚未完成真实训练链路验证的所有风险与未实现项**：

| 风险 / 缺口类别 | 具体涉及方案与路径 | 当前真实状态 | 必须完成的前置动作（服务器/用户审批） |
|---|---|---|---|
| **1. 真实上游 `Pointcept` / `DITR@f66d1da` 与 `spconv` CUDA ABI 未实测** | 全部 10 项 Tier 3 方案（尤其是 `ditr_hook.py`、`blocks.py`、`correspondence.py`、`ditr_installer.py`） | 本机未安装 `Pointcept` 与 `spconv` CUDA 扩展；仅用贴合真实行为的本地契约桩（含 `FrozenDINOv2`、`PointNorm`、不可切片 `PointSequential`、可变 `Point` 字典）通过回归，**`spconv` 后端未在本地执行** | 获用户授权上机后，每套方案必须先跑 **`--probe-batch 4`（或 1-batch/2-frame 短程冒烟）** 实核真实属性名、真实 `spconv.SubMConv3d` 速度/显存与首步梯度 |
| **2. 离线 DINOv2-L/14 权重与 ViT 梯度检查点显存未实测** | `IMG-FREQ-01`（位置 A/B/C 穿过 24 层 ViT-L）及全部 DITR 视觉方案 | 本地未挂载 HF 离线权重缓存；位置 A/B/C 在 H100 单卡 `batch=12`（1 路前视 `CAM_FRONT` = 12 图）开启 `--grad-checkpointing` 的真实峰值显存与每轮时长尚未实测 | 首轮实测记录峰值显存与耗时；若单卡 12 显存吃紧，提前向用户申报硬件适配方案 |
| **3. 多卡 DDP（`torchrun --nproc_per_node=2`）与 AMP `GradScaler` 跳步未实测** | `IMG-FREQ-02/03`、`ALIGN-CORR-01/02`、`FUSE-SPATIAL-01`、`FUSE-QUAL-02` | 本机无多卡 H100；DDP 下 `find_unused_parameters`（例如 0-cam AMD 批中视觉分支零激活时）与梯度规约同步尚未在真实双卡上验证 | 双卡启动前需在服务器验证 `keepalive` 零权重项（已预留）在全无图 batch 下不触发 DDP reducer 挂死 |
| **4. 第二阶段暴露的 10 项 `REV-*` 控制组补臂尚未编码** | `REV-IMG-01/02/03`、`REV-PT-01/02/03`、`REV-AL-01/02`、`REV-FU-01/02`（见 [09_design_critique_and_control_gaps.md](09_design_critique_and_control_gaps.md)） | **仅完成批判与修订方案登记**（因涉及改动科研结构/新增控制组，按规须用户先确认）；特别是 `GeoLitePTNet` 的 `_simple_serialize` 尚未升级 Z-order/Hilbert、`ALIGN-CORR-01` 尚未接入真实每相机 `fx` 与坡度安全遮挡 | **待用户确认 `REV-*` 优先级后立即按批次补齐源码与配置** |
| **5. 第四阶段扩充的 8 项 Tier 2 方案均未编码** | `IMG-UP-05`、`IMG-VFM-04`、`PT-CONT-04`、`PT-DISTILL-05`、`ALIGN-HYBRID-03`、`FUSE-ARCH-03`、`FUSE-AUG-04`+`FUSE-CONFLICT-05`、`ALIGN-FOV-04` | **严格处于 Tier 2（仅设计文档，零占位代码）**；其中 `PT-CONT-04` 强依赖 H100 编译 `pointelligence`，`IMG-VFM-04` 依赖离线 DINOv3-L，`ALIGN-FOV-04` 阶段二依赖下载 SemanticSTF (~7 GB) 与 SemanticKITTI 序列 08 | 待用户确认拟投入编码的 Tier 2 清单后分批实现 |
| **6. 付费墙高危查重与直接基线空缺** | `BK0017 PatchFusion`、`BK0018 IncomSeg`；`D0` 独立 50 轮、`P0′` 同实现纯点、`R01 LitePT-S` 复现 | 两篇 2026 顶刊仅 L1 摘要核验；`D0` 与 `P0′` 尚无 50 轮服务器完训回执 | 校园网下载 PDF 补齐 L3 查重；经用户批准后确立 50 轮直接基线 |
| **7. 独立多 AI 复检尚未完成** | `gemini` 分支本轮全部提交（Batch 1–9） | 本报告系执行者（Gemini）自检产物，按 `AGENTS.md` §2.1 **不可作为最终验收** | 推送完成后交由 **Codex 独立科研审计** |
