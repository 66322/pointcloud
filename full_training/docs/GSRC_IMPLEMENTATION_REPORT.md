# GSRC 候选实现报告（本地 CPU 验证；待独立 AI 复检）

日期：2026-12-21 实现；2026-12-23 上传并按独立审查报告修复。分支：本地工作分支 `deepseek/gsrc-v3` 按提交规范整理后推送至远端 `origin/deepseek`（GitHub `deepseek` 分支；本地因既有 `deepseek/refactor` 分支占用命名空间而保留 `deepseek/gsrc-v3` 名称并跟踪 `origin/deepseek`）。远端 `origin/deepseek` 为 fast-forward，未 force、未合并 `main`。基线提交：`84390cb6ac9500e3cc4e03c7f56032135e3152bf`（`origin/main` = `codex-v3-complete` = `codex-v3-runtime-fix`）。候选实现提交：`be086cfb36df40285968c6644b69417edb99e821`；2026-12-23 审查修复提交：本报告所在提交（完整 SHA 见最终交付回复与 `git log -1 --format=%H`；未改写任何远端历史）。

> **证据等级**：本报告只有本地 CPU/合成测试、配置/dry-run/plan/状态/导出/报表的本地验证。**没有**访问服务器、启动/暂停/停止任何真实训练或队列、运行真实 GPU 前向/评测、读取服务器权重/日志或合并 `main`。2026-12-23 仅按用户明确要求把候选提交上传至 `origin/deepseek`，不改变验证等级。历史 D0/F0/P0′/RGB 数字只作背景，不是 GSRC 结果；本章不声称任何训练完成、性能提升或加速比。真实服务器运行与独立 AI 复检均待完成。

## 1. 实现前核对（基点、工作区、依赖与数据前提）

| 项 | 结果 |
|---|---|
| 起点 | 旧 `deepseek/refactor@a4a3a11` 不是本轮基线；从 `origin/main@84390cb` 新建 `deepseek/gsrc-v3`（上传时保留本地分支名并跟踪 `origin/deepseek`，远端 `origin/deepseek` 由 `3e973c7` fast-forward 到候选提交）。`main` 本地旧指针 `70624ef` 未使用。起点工作区无已跟踪改动（`git diff` 为空）；候选实现全部为本轮新增/文档，集中在 `full_training/experiments/alignment/gsrc/` 与 `full_training/docs/GSRC_*`。 |
| 上游参考（只读） | `D:\大论文\ditr_repo@f66d1dadb82e97ded7750567a043e4783305b01c`：DITR 数据集/图像/点增广、PTv3 图像版、F05a 模型与参考评测、V3 生命周期/遥测/诊断/配对/掩码。未修改上游或已有 V3 文件。 |
| 本地环境 | Windows，Python 3.11.9；`torch 2.15.0+cpu`、`numpy 2.4.6`、`pytest 9.2.0`、`huggingface_hub 2.4.0`；**缺少** `timm`、`pointcept`/DITR CUDA 栈、`albumentations`、`einops`、CUDA、nuScenes 数据、真实 DINOv2/权重；无 server 路径访问。 |
| 服务器依赖 | 已在用的 DITR/Pointcept CUDA 环境与上游检出版本、`configs/paths.local.json`、离线 `timm vit_large_patch14_reg4_dinov2`（1024 维）缓存与 `info`/nuScenes 真值、torchrun/torch/numpy/albumentations/huggingface_hub。GSRC 不引入新的第三方包；额外模块仅用标准库+NumPy+torch。 |
| 数据/历史证据 | 历史仅有 D0/F0/P0′/RGB 指标；本机或归档中没有可复用的真实 E02/F05a-V3 权重、三头回执或新 GSRC 结果。E02 可在服务器完成后按 `configgen.discover_baseline` 规则复用；未验证/运行中的 E02 不会被假定完成。 |
| 既有安全资产 | V3 `CheckpointLifecycle`、`train_state`、`telemetry`、`diagnostics`、`benchmark`、`pairing`、`route`、`depth`、`masks`、`protocol_hash`、`validate_weight_for_eval` 复用；V3 `stage1_queue` 与本实现互不替代、共享同项目 GPU 诊断锁。未删除任何旧权重/日志/回执/运行目录；未改动历史运行。 |

## 2. 交付物（对应用户要求）

| # | 要求 | 交付物/位置 |
|---|---|---|
| 1 | GSRC 模型与全部变体 | `experiments/alignment/gsrc/model.py`：B0/B0-J（完整 F05a）、F9（9 固定）、F5（5 固定）、D5（动态 5 锚点偏移）、D5-MidKey（12/18/24 中间层键，一次 DINO 前向）、D5-J（动态+J）；几何/位置/语义联合打分、独立深度 Top2（排除自身）、可靠性 λ 门控、F05a Δ·gate、零初始化 `gate_increment`、中心特征保底、严格无支持点保活。 |
| 2 | 10 run×seed 完整训练配置 | `configgen.py` + `configs/gsrc_protocol.json` + `configs/gsrc_base_50ep.json`：10 个有效配置可按 `--run-root` 生成；50 epoch、global batch 12、s1/s2 种子、TTA1 124 逻辑终评矩阵；均由 `experiments.v3.protocol.protocol_hash` 绑定身份。 |
| 3 | 普通验证/终评优化与回退 | `train.py`：`--val-io-workers`/`--val-prefetch-depth`/`--val-device-stats|--no-val-device-stats`；`evaluate.py`：`--eval-io-workers`/`--eval-prefetch-depth`/`--dino-cache|--no-dino-cache`/`--device-stats|--no-device-stats`/`--skip-vision`；`data.py` 顺序预取/raw I/O；设备端整数混淆/OA 与参考逐位一致，浮点 CE 只差 fp32 求和顺序（本地实测 <1e-6）。全部开关默认关闭/可回退；真实加速未测。 |
| 4 | 双 GPU 独立连续队列 | `controller.py`：plan/dry-run/preflight/benchmark/run/pause/stop-dispatch/resume/retry/status/export/report；单 controller 锁、单卡 GPU 锁+nvidia-smi 计算进程判忙、忙卡等待/改派、静态端口、优先级、中断恢复、失败分类/人工重试、E02 复用与回退、导出/报表。 |
| 5 | GSRC-Probe 与统一机制/分析报告 | `probe.py` 第 1–9 节 + RGB 严格预检（不支持则 pending）；`analysis.py` 生成 17 个 CSV/JSON/Markdown（runs/eval_matrix/research_effects/class/regions/strata/special_scenes/pairs_transitions/mechanism/performance/unified_report）。 |
| 6 | 测试、自检、dry-run、服务器说明与文档 | `experiments/alignment/gsrc/tests/`（8 个测试文件+夹具）、`smoke.py`、本文、`GSRC_RUNBOOK.md`、`experiments/alignment/gsrc/README.md`；状态入口增补。 |

## 3. 研究设计与关键实现口径

完整公式、候选/深度/几何/λ/MidKey/J 与矩阵见 [GSRC README](../experiments/alignment/gsrc/README.md)。要点：

- **中心保底**：中心候选权重对应值严格取上游 `assign_image_feat`（raw 相机列序最后有效相机）；候选值仅做双线性邻域采样；`F_corr=Fc+λ(Fm-Fc)` FP32。强制 `λ=0` 时 `F_corr==Fc`，与未修改 F05a 宿主在合成测试中输出一致。
- **严格零改变**：Δ 与 `gate_increment` 零初始化；首步 fused==point；随机化 Δ/λ 后 `own=false` 的 logits 仍逐位等于点分支；无图像/无支持点时 GSRC 参数仍经零图保活且 fused 精确等于 point；`image_mask` 全零时 `correction_mask` 无 true。
- **最终修正头/门控（以代码与冻结协议为准）**：F05a 基础 gate 仍由 `gate(hidden64, stop-grad point entropy, valid-view ratio)` 产生 logit `g_base`；GSRC 可靠性分支另产生零初始化 `gate_increment`，**加在 gate logit 上**：`g = sigmoid(g_base + gate_increment)`，`fused = z + Δ·g·own`。因此初始 `inc=0` 时与 F05a 完全一致，训练后最终 `g`/`correction_gate` 是融合 gate，而非 F05a 原 gate；它不是独立于 `Δ·g` 之外的第二加性修正项。Δ、点分支与 F05a 一致；`own=false` 严格用点 logits。
- **动态 D5**：锚点 = `(-7,0),(7,0),(0,-7),(0,7)`；初始真实偏移精确等于锚点；预测残差经 `14*tanh(atanh(anchor/14)+r)` 严格限幅 <14 px；偏移头独立低学习率 2e-4 组。D5、D5-MidKey、D5-J 都是动态偏移头，因此均为 3 个优化器组。
- **MidKey**：冻结 ViT 单次前向；在 12/18/24 层 tap 后各自 1×1 投影/差分拼接 64 维键，不重跑编码器；值图仍用最终层 1024 维。合成 fake encoder 实测 DINO 调用 +1、三 tap 各 1 次。
- **J 训练**：种子/epoch/帧/相机私有确定性 PCG64；clean .50 / yaw ±1° .35 / camera-x ±0.10 m .15；不改变点坐标、验证与 EMA；B0-J 与 D5-J 同种子同扰动。
- **优化器审计**：`optimizer_audit.json` 记录每组真实参数名/数量/峰值、OneCycle 初始化后的**初始 LR**（峰值/10，而非误把峰值当初始）与 dummy AdamW 模拟的首步/末步/峰值 LR；B0/B0-J/F9/F5 两组与历史 F05a 对齐；**D5、D5-MidKey、D5-J 均为三组**且偏移头峰值 2e-4（`[0.002, 0.0002, 0.0002]`）；首步 LR 记录于 `epochs.csv lr_g*`；复位后总步数按计划 50×steps 计算，短跑不改变调度。

## 4. 本地验证记录

环境：Windows CPU；为绕开本机 C 盘已满，pytest 的 `TEMP/TMP/TMPDIR/--basetemp` 指向 `full_training/runs/_gsrc_lead_tmp/...`（D 盘）；不影响仓库代码。以下为本地最终复跑/负责人验证结果（全部在相关实现者停止修改文件后复跑；实现者自报数字也列出）：

| 检查 | 最终干净复跑结果 | 实现者自报 |
|---|---|---|
| `smoke.py`（模型/几何/深度/首步/MidKey/B0==F05a/Mix3D） | `python -B -m experiments.alignment.gsrc.smoke` → 10 项全部通过，exit 0 | — |
| `train.py --self-check`（D5-J 新配置） | `python -B experiments/alignment/gsrc/train.py --self-check --config runs/_gsrc_local_test/configs/GSRC-D5-J-s1.json` → 10 项通过（含 protocol-hash-c064d3ab0780），exit 0 | 7 个生成配置自检通过 |
| `evaluate.py --self-check` | 6 项通过（纯函数/分层/重叠片段 F05a 一致性/none-skip-vision 等价/GSRC 统计与 forced λ/eval_state 恢复），exit 0 | 同 6 项 |
| `probe.py --self-check` | 110 项通过（CPU 合成），exit 0 | 同 110 项 |
| `tests/test_gsrc_train.py` | 6 passed, exit 0（含新增新进程首步损失检查与预取内存估计） | — |
| `tests/test_gsrc_data.py` | 48 passed, 68 subtests passed, exit 0（124.48 s） | 48 passed, 68 subtests（120.16 s） |
| `tests/test_gsrc_config.py` | **52 passed, 48 subtests passed, exit 0（新增合法非 E02 显式基线拒绝）** | 51 passed, 48 subtests（审查修复前） |
| `tests/test_gsrc_eval.py` | 17 passed, exit 0（新增反事实输出目录隔离守卫） | 16 passed（审查修复前） |
| `tests/test_gsrc_probe.py` | 35 passed, exit 0（13.28 s） | 35 passed（32.65 s） |
| `tests/test_gsrc_analysis.py` | 12 passed, exit 0（44.52 s） | 12 passed（71.70 s） |
| `tests/test_gsrc_controller.py` | **46 passed, 7 subtests passed, exit 0（新增中途基线扩展、导出哈希、λ=0/skip-vision 验收回归）** | 43 passed（审查修复前） |
| `tests/test_gsrc_benchmark.py` | **15 passed, exit 0（新增 GPU 逻辑映射与评测身份/限制测试）** | 13 passed（审查修复前） |
| 旧 V3 回归 | `python -B -m experiments.v3.configgen check` exit 0（13 名额/19 模型/阶段计数/协议 sha 不变）；`pytest tests/test_v3_stage1_queue.py` → 4 passed, exit 0 | — |
| GSRC 全套合并（2026-12-23 审查修复后） | `pytest experiments/alignment/gsrc/tests -q -p no:cacheprovider --tb=short` → **231 passed, 123 subtests passed, exit 0（394.20 s）** | — |

说明：pytest 运行期间曾出现 `TEMP` 被其他实现者清理/测试文件正被并发编辑导致的假失败；上述最终复跑均在实现者完成并停止写文件后、使用独立 `runs/_gsrc_lead_tmp` 临时目录完成。

全套合并首次运行还暴露并修复了两个**测试隔离/模块解析**问题（不是模型/队列逻辑失败）：① 全套收集时 `test_gsrc_train.py` 会提前导入真实 `gsrc.train`，`test_gsrc_benchmark` 仅 patch `sys.modules` 不能覆盖父包属性；② 控制器 `cmd_report` 与 benchmark 的 `from . import ...` 在真实模块已被导入时绕过 `sys.modules` 注入的假对象。已将 `cmd_report`/benchmark 的训练/分析委托改为 `importlib.import_module(...)`（优先 `sys.modules`，生产行为等价）并让 benchmark 测试同时 patch 父包属性；随后全套 222 passed。实现者在“benchmark+controller”干净子集自报 56 passed, 7 subtests，与分析/eval/probe/data/config 各自通过一致。2026-12-23 按独立审查报告修复后最终全套为 **231 passed, 123 subtests passed**（见 §9）。

除 pytest 外已执行的只读/结构验证：

- `configgen show`：矩阵 10 run、种子/角色/J 标志符合协议；`configgen generate-configs --run-root runs/_gsrc_local_test` 生成 10 个配置，exit 0；`configgen plan ... --gpus 0,1`（`paths.server.example.json`）exit 0，`counts = train 10 + eval 124 + analysis 11 + probe 1 = 146` 节点、124 逻辑终评、E02 基线 `absent` 时 other 9 独立；plan 不写 state/run 目录（仅配置写入是单独显式步骤）。计划内 GPU 小时为名义估计（未实测）。
- `train.py --self-check --config runs/_gsrc_local_test/configs/GSRC-D5-s1.json`（以及 D5-J）exit 0；包含 protocol_hash 校验。
- `smoke.py` 10 项自检（见下）通过；`python -B experiments/alignment/gsrc/train.py --self-check` 以脚本方式可运行（已处理包/脚本路径与 F05a smoke 的模块名遮蔽）。
- `evaluate.py --self-check` 6 项、`probe.py --self-check` 110 项通过（实现者与本地复跑记录见测试表）。
- `controller.py`/`benchmark.py` 只有 `python -B -m experiments.alignment.gsrc.controller|benchmark ...` 作为正式 CLI；Windows 上真实 `run` 被明确拒绝（仅 Linux 服务器可真实运行），本地只驱动 `QueueController`/`--test-mode`/假 hooks。
- 未生成/写入任何正式运行目录或权重；`runs/_gsrc_local_test` 为本地配置/dry-run 临时根（非正式 run），后续可保留或清理；`runs/_gsrc_tmp` 为测试临时区。

### 4.1 合成自检验证的精确性质

`smoke.py` 覆盖：几何 yaw 0°/±1° 方向与 translation 方向、flip 内参与 ray；Top2 同点去重/不同点并列/排除自身/空窗/边界；7 维几何特征 FP32；F9/F5/D5 初始 fused==point、λ 初值 σ(-3)、D5 锚点；GSRC 关闭与 F05a 宿主 state_dict/输出/loss 逐位一致；三步唤醒（首步仅 F05a 头，GSRC 梯度全 0；第四步前全唤醒）；无支持点保活与最后有效相机；Mix3D 两 original frame 的深度支持隔离（frame0 有支持、frame1 不借支持）与最后有效相机列选择；MidKey 单次 DINO 前向与三中间层键；随机化 Δ/λ 后 own=false logits 不变与偏移半径。`tests/test_gsrc_train.py` 验证优化器三组/峰初末 LR/冻结参数拒绝/设备端验证与参考矩阵/指标精确一致。

**未验证的数值**：真实 DINO 特征图上 F9/F5/D5/MidKey 的正向/反向、真实 Top2 深度图与 0° 数据层还原（合成测试只证明公式与接口）、真实 GPU 上 AMP/DDP 首步与唤醒（本地为 CPU/无 AMP）、真实加速比/显存。必须按 §6 在服务器做首步与对照验证后才能下科研结论。

## 5. 真实服务器首次运行核对清单（未在本机执行）

1. **提交与配置身份**：服务器检出的候选提交 SHA 与 `git status`；`configgen show/plan` 中 `protocol_hash`、seed、run_id 正确；有效配置由 `controller run` 生成，不用 `gsrc_base_50ep.json` 直接训练。
2. **预检**：`controller preflight` 通过（paths/数据/info/离线 DINOv2 缓存/GPU 计算进程/磁盘/run_root）；E02 状态按实际显示，不把运行中/缺失当 reusable。
3. **首步与优化器**：训练启动后检查 `model/first_step.json`、`first_updates.jsonl`、`optimizer_audit.json`、`epochs.csv`：
   - **D5、D5-MidKey、D5-J 均为 3 组**（MidKey 也有动态 `offset_predictor`），峰值 `[0.002, 0.0002, 0.0002]`，初始化后首步实际 LR `[0.0002, 0.00002, 0.00002]`；**B0、B0-J、F9、F5 为 2 组**，峰值 `[0.002, 0.0002]`；`epochs.csv` 的 `lr_g0..g2` 对应出现；
   - 首次成功更新后至少一个参数改变；首步 Δ/gate 更新，GSRC 新参数梯度首步为 0、后续按预期唤醒；冻结视觉编码器始终无梯度/无优化器参数；
   - `epochs.csv` 的真实 `lr_g*` 从初值升至峰值（约 4% 计划步）后余弦下降，最后约为峰值的 1/1000；不要只看 scheduler 初始化后的当前 LR 误判“峰值为 0.0002”。
   - **宿主配置前置**：确认 `paths["config"]` 实际产生非 `nn.Module` 的 `FrozenDINOv2`（`dinov2_frozen=True`），且 host 没有其他冻结注册参数；否则 `_build_optimizer` 的覆盖审计会在首步前以明确错误终止（上游 optimizer 不筛 `requires_grad`）。另建议先用一个小 batch 验证 D5-MidKey 首次真实前向：真实 `FrozenDINOv2` 带编译装饰，需确认三 tap 调用/最终图 reshape/梯度（`midkey_reduce12/18`、`midkey_sem24`）正常后再进行完整 MidKey 训练；用 `configure_dataset` 跑一个真实 train/val batch，确认作者变换无前置 `RandomDropout`、flip/resize 检测通过、`gsrc_*` 经 `Collect`/Mix3D 保留，且 B0 验证批经过未修改 F05a host 正常。
4. **普通验证**：核对 `val_frames=6019`，整数混淆/每类指标与 `--no-val-device-stats` 参考路径对照一致（整数逐位；浮点 loss 只允许 fp32 求和顺序差）；`best` 仅在 fused mIoU 严格提高时更新，`last` 只在真实第 50 轮。
5. **生产加速阶梯**：先串行参考；再单开 `--val-io-workers/--val-prefetch-depth`；再设备端统计；终评先 `--eval-io-workers/--eval-prefetch-depth`，再 `--dino-cache`，`none` 另测 `--skip-vision` 等价。每阶梯用同一权重/条件/数据/轮次，记录整数矩阵与浮点误差、墙钟/等待/峰值显存；收益只认真实 `benchmark.json` 与正式对照，不用本报告的估计代替。
6. **终评口径**：三头同写（`fused/point_head/closed_vision`）；`closed_vision` 与 `point_head` 同张量，不是独立证据；`outside_changes==0`；TTA1 才允许，TTA10 保留未排程；E02 复用必须回执/身份/三头校验通过；缺失 yaw 条件补评写入 GSRC 输出目录；E02 压力条件补评需确认 `--config` 指向 E02 配置、`--weight-role` 对应 E02 权重、身份 marker 使用 E02 run_id，且与 controller `verify_eval_run` 匹配。
7. **机制探针**：Probe 真实数据路径需权重/GPU；输出到新 `probes/...` 目录；`--allow-subset` 仅调试且 `full_val_claim=false`；RGB 仅预检，没有 RGB 数字；无权重/无 GPU 保持 pending。
8. **队列/恢复**：先单卡或双卡 dry-run/preflight；真实连续运行、pause 后不杀子进程、resume、断点续训、终评场景块续评、人工 retry、export/report 都在服务器实测并保留日志/回执；本机只用假 hooks/临时目录验证逻辑。

## 6. 已知限制与边界

- **真实 GPU 全路径未执行**：pointcept/DITR 数据集真实构建、albumentations 增广、真实 DINOv2/FrameImageCache、真实权重加载与严格校验、GPU AMP/DDP/NCCL、真实 6019 帧/150 场景布局、真实 E02 回执布局与压力条件，均待服务器。
- **TTA10**：协议保留 `final_tta=10`，但 `tta10_roles` 为空，未排程/不允许；本候选只交付 TTA1 124 终评。
- **closed_vision**：F05a 合同下与 `point_head` 恒等，仅作回退口径/核对，不当作独立第二头；`--head` 参数接受但不改变“一次写三头”。
- **MidKey 缓存**：一次 raw encoder tap 无法复用仅 Wrap 最终图的 F05a 缓存，eval 中如实标记不可用并回退；Probe 的单帧缓存是独立实现，真实收益未测。
- **RGB**：probe 仅严格兼容性预检，适配器未实现；不会伪造 RGB 指标或与 GSRC 的交叉结论。
- **J 采样的跨进程传播**：训练用共享 `multiprocessing.Value` epoch 盒；本地合成 spawn DataLoader 测试确认 persistent worker 能读到父进程更新的 epoch 值（`test_spawn_dataloader_with_shared_epoch_value`），但真实 pointcept DataLoader 路径仍待服务器首次 J 运行核对：每个 epoch 的扰动应随 epoch 改变且 epoch1 为 clean（J 键以 1-based epoch 进入 `j_perturbation`），可通过 `gsrc_epochs`/诊断或小样本检查；若继承异常需按 `data.py` 文档处理（重建 loader/worker=0）。当前 J 仅扩展 B0-J/D5-J，不影响核心 6 run。
- **评估统计口径**：λ 为 20 bin [0,1]；gate 直方图仅 own 行（与 F05a 参考的全行直方图差异已注明）；offsets 仅移动候选，p90 为 200 bin [0,20]px 直方图线性插值估计；score 均值同时给含非法位置(0)与仅合法；未观测到文件/回执的指标保持 pending/null，不推断。
- **口径/文档勘误（独立审阅发现，已核对代码/协议）**：① 最终 gate 是 `sigmoid(g_base_logit + gate_increment)`（logit 加性），不是 `Δ·g + gate_increment`；README 已更正，代码与冻结协议不变。② 深度差为线性 `(z_q−z_ind)/(0.30+0.01z_q)`，非对数比；README 已更正。③ 冻结 `gsrc_protocol.json` 的 `depth_maps` 描述遗留 `gsrc_depth_span` 字样，但数据层仅产出 `gsrc_cam_z/gsrc_original_id/gsrc_intrinsics/gsrc_depth_min/gsrc_depth_src`，跨度在模型内计算；为保持 hash 绑定未改协议 JSON 文本，以 README §8/本报告为准。④ gate 直方图 GSRC own-row 口径与 F05a 全行口径不可直接比较。
- **底层默认值陷阱**：`normalize_gsrc_config({})` 默认启用 D5（与 `DEFAULT_GSRC` 一致）；train/eval/benchmark 均在缺失块时显式回退 `{"enabled": false, "variant": "B0"}`，`install(gsrc=None)` 为 B0。直接调用底层接口做基线时必须显式禁用；`train.py` 末尾兜底也已改为显式 B0。真实 MidKey 首次前向、真实 DINO 编译 wrapper 与 hooks 兼容性、真实 host `FrozenDINOv2` 类型须服务器验证（审阅建议列为服务器首查项）。
- **跨模型配对**：只接受 `v3_pairing_v1` 真实同点 PairAccumulator 证据；不从混淆矩阵反推跨模型救回/误伤；同权重 fused vs point 四格来自 `comparison.transitions`；closed_vision 不作为独立模型配对。
- **统计推断**：bootstrap 为场景抽样探索性区间（PCG64 seed 20261221 / 2000 次，五块排列 seed 20261101），不是多种子显著性；扩展 F5/MidKey/B0-J/D5-J 只有 s1，压力只有 B0/F9/D5 s1-last；无新增真实结果。
- **基线复用**：仅当 E02 完成、三头回执/身份匹配且权重齐全才复用；缺失条件用 E02 config/weights 补评到 GSRC 输出根；若 E02 运行中/不完整/repair_needed，B0-s1 被阻塞而其余 9 run 独立。实现按假定 E02 目录/回执布局本地合成验证，真实服务器布局需首次运行核对。
- **本机环境**：C 盘已满，测试临时目录在 D 盘；与代码交付无关。
- **数据层支持边界**：为不改上游，`data.py` 在首个 `GridSample` 前仅支持 `ImageResize(378,672)` + 可选逐相机 `ImageRandomHorizontalFlip`；测试 `test_cfg.crop` 必须为 None；TTA `aug_transform` 必须为点专用（RandomScale/RandomFlip，协议 GSRC_TTA=1）。前置图像子阶段出现其他变换会 `NotImplementedError` 而非静默错位；真实上游配置首次运行须确认满足这些条件。`GsrsFrameReader` 的属性仅最后一次调用有效，预取/并行时必须使用每帧 `gsrc_meta`/`item["meta"]`（测试已覆盖）。

## 7. 安全边界声明与复检状态

- 实现与验证阶段仅本地文件/测试/文档；**未访问服务器**、未启动/排队/停止/暂停任何真实训练或评测、未删除任何历史权重或日志、未合并 `main`、未读取或修改真实数据/权重。未执行 `configgen generate-configs` 到正式 run 根；仅本地 `runs/_gsrc_local_test` 临时测试根。2026-12-23 经用户明确要求，将候选提交 fast-forward 推送至 `origin/deepseek`（未 force、未覆盖他人分支、未创建/合并 PR）；此前未推送的本地提交按 Conventional Commits 规范整理为一个 `feat(gsrc)` 提交，未改写任何远端历史。
- 队列真实运行被限定在 Linux 服务器；本机 Windows 调用真实 `run` 会被明确拒绝，仅供用户服务器执行。
- **独立 AI 复检：待进行（用户组织/确认）。** 本报告是候选实现自检，不构成独立验收或科研结论；复检应重点核对真实 pointcept/DINOv2/数据接口、GPU 首步/梯度唤醒、验证/终评等价与加速收益、E02 复用/队列连续恢复，以及本报告 §6 的未验证项。

## 8. 本轮辅助只读审阅记录（非用户组织的最终独立复检）

提交候选前，另请一个不参与实现的只读审阅子代理（`independent-reviewer`）检查核心源码；其覆盖：完整读 `model.py`、`geometry.py`、`data.py`、`train.py`、`eval_state.py`；读 `evaluate.py` 核心（`frame_outputs`、累加器、`build_summary`、`run_evaluation`、CLI）、`configgen.py` 矩阵/配置/评测计划；`controller.py` 仅 `verify_eval_run`/head 路径/E02 节点字段。**未覆盖**：`probe.py`、`analysis.py`、`benchmark.py`、`controller.py` 大部分运行时/锁/重试逻辑、`smoke.py` 与全部测试；这是辅助审阅，不是用户组织的最终独立验收。

审阅结论（源码级）：未发现已确认的首步阻断运行时 bug；正面核对 λ=0/outside 严格相等、候选合法性/中心回退、D5 锚点公式、独立深度自排除/Mix3D frame slots、DDP 保活、MidKey 图拼接（单次前向/tap/reshape）、评测 fallback 代数等价与相机序、eval_state 身份/分片/恢复、E02 复用路径（E02 配置/权重→GSRC 输出/身份）、优化器分组/OneCycle 初值/峰值探测、V3 生命周期使用、J 设计、评测缓存/skip-vision 限制。

已采纳并修复的问题：

1. **High — gate 公式文档与代码/协议不一致**：原 README 写 `fused=z+(Δ·g+inc)⊙own`；实际代码与冻结协议是 `g=sigmoid(g_base_logit+inc)`、`fused=z+Δ·g⊙own`。已更正 README §2/§8 与本报告 §3（代码/协议未改，保持 hash 与行为不变）。
2. **High — D5-MidKey 优化器组数验收口径错误**：MidKey 同为动态偏移头，应为 **3 组**；已更正 README §4、本报告 §3/§5 与审阅发现；`_build_optimizer` 按 `offset_predictor` 实际存在检测，D5/D5-MidKey/D5-J 均三组，B0/B0-J/F9/F5 两组。
3. **Medium — 深度特征公式文档不一致**：实际与协议为线性 `d=(z_q−z_ind)/(0.30+0.01z_q)`；已更正 README §2。
4. **Medium — 宿主冻结前置未文档化**：已在报告 §5/§6、README §8 说明 `dinov2_frozen=True` 非 `nn.Module` 的 `FrozenDINOv2` 前置；`_build_optimizer` 对冻结注册参数进入 optimizer 的情况给出更明确的错误信息（仍 fail-fast，不静默把它放入优化器）。
5. **Medium — MidKey 首次真实前向/编译 wrapper 风险**：已在 §5/§6、README §8 列为服务器首查项（三 tap 调用、final map reshape、梯度路径），正式 MidKey 全训前先做小批真实前向。
6. **Medium — 数据层对作者变换的硬前置**：`RandomDropout` 在首个 GridSample 之前会显式报错；flip/resize 容差检测明确；真实作者配置须服务器先跑一个 batch 核对（§6/README §8）。
7. **Low — `normalize_gsrc_config({})` 默认启用 D5**：训练/评测/基准调用点均显式兜底 B0，`install(None)` 为 B0，`train.py` 末尾兜底已改为显式 B0；README §8 警示直接底层调用者。
8. **Low — 协议 JSON 描述出现 `gsrc_depth_span`**：数据层实际不产出该键，模型内计算跨度；为保持绑定哈希稳定未改 JSON 文本，已在 README §8/本报告 §6 勘误。
9. **Low — gate 直方图 own-row vs F05a 全行口径**：已在 README §6/§8、本报告 §6 标注不可直接对比。

审阅建议的服务器必查项已合入 §5，尤其：MidKey 真实首次前向；host 配置/冻结类型；真实 train/val batch 的变换/Collect/Mix3D；D5-MidKey `lr_g2`；E02 复用与压力补评的 config/权重/身份 marker；真实 AMP/DDP 首步（尤其 F9/F5 无 `offset_predictor` 时 `GradientProbe` 可选 `watched` 标签缺失容忍）；真实 albumentations 1.4.21 keypoint 数学；MidKey 禁用 DINO cache 的记录与非 MidKey cache 收益。这些仍待服务器实测。

## 9. 2026-12-23 独立审查报告修复（提交后追加，待再次独立复检）

用户转来的独立审查报告指出 P0/P1/P2 问题；本轮逐项复现、修复并补测试，未访问服务器、未训练、未动真实数据/权重。

| 级别 | 问题 | 修复位置与要点 | 本地回归 |
|---|---|---|---|
| P0 | 正式训练首批 `check_finite_loss` 读全局 `torch` 可 `NameError` | `train.py:check_finite_loss` 函数内导入 `torch`；不影响 benchmark 路径 | `test_gsrc_train.py::FreshProcessLossCheckTests`：新进程独立验证正常损失、NaN 拒绝、首次反向与 SGD 更新，并断言模块无全局 `torch` |
| P1 | `benchmark eval` 对同一 dataset 二次 `configure_dataset` 失败/复用已改写 reader | `benchmark.py:_default_eval_driver` 每模式 `_new_dataset(tag)` 重建 cfg/dataset/reader/transform，`set_seed` 复位，核对每帧 token/分片身份摘要后才返回计时；报告记录身份与限制 | 新增 `GpuBindingTests`、eval 报告身份/限制测试；真实点云 driver 仍只能在 GPU 服务器验证 |
| P1 | E02 运行中转 reusable 时 `compact_baseline` 删掉 `config`，`expand_plan` 报错→`repair_needed` | `controller.py`: `_apply_baseline_state`/`_adopt_baseline` 保留原始完整 info 供扩展；`_persist` 落盘时再 `compact_baseline` | 新增 `test_midrun_baseline_expansion_keeps_full_config_and_persists_compact`（运行中转 reusable、缺 yaw 终评、验证 raw config 传入、落盘无 config、不重训基线）；原有 external-baseline 测试保留 |
| P1 | 导出记录把 E02 哈希借给非复用/未确认运行 | `controller.py:build_results_manifest`: 仅确认 `reused` 且 `baseline_run_id`/`reused_from` 匹配的 train 节点继承 E02 哈希；普通节点不读 baseline/已采纳节点哈希；eval 源要求 `weight_run_id` 与 baseline/run 身份一致且 B0 复用已确认，否则 `null`；复用来源 eval 统一标 `e02_reused` | 新增 `test_export_never_borrows_e02_hashes_for_non_reused_or_mismatched_runs`（D5 失败无产物→哈希 null；B0 复用→E02 哈希；篡改 train 身份后 B0 run/eval 全部 null）；更新 yaw 补评 source 期望为 `e02_reused` |
| P1 | λ=0 消融可能被正式验收接收 | `evaluate.py` 强制 `--force-lambda-zero` 只能写 `<run_dir>/counterfactual/forced_lambda_zero/eval`，正常评测不能写该目录；`controller.py:verify_eval_run` 逐头核对 `forced_lambda_zero`/`skipped_vision`、角色/条件/帧数/权重/协议，正式节点请求开关本身即拒绝；E02 旧 receipt 缺少开关字段时仅对 reuse_receipt 容忍缺省 | 新增 `test_counterfactual_and_skip_vision_flags_never_accepted_as_formal`（旧消融、skip-vision、节点请求开关、6018 帧、错误 weight_run_id、单头过期 flag 全部拒绝）；`test_gsrc_eval.py::test_counterfactual_output_directory_is_isolated_from_formal_eval` 验证路径守卫 |
| P1 | 显式错误基线（合法非 E02 运行）可被当 B0-s1 复用 | `configgen.py:_baseline_identity_projection/_baseline_identity_problems`：要求 run dir/id/config id/v3.run_id 为 E02，且投影等于当前规范 E02（F05a-V3、family、seed s1、empty init、1×12、优化器/学习率/调度、融合字段、E02 评测条件/TTA/角色/分层、validation_frames）；不匹配→`repair_needed` | `DiscoverBaselineTests` 新增 `test_legal_non_e02_explicit_baseline_rejected`（E01/D0-V3 s1 自洽权重仍拒绝）；更新不同 seed/不同 run_id 两个用例期望为 `repair_needed` |
| P2 | `data_wait_s` 恒 0 | `train.py` 训练循环改为显式 `iter(loader)`/`next(...)` 计时，把真实阻塞等待传入 `DeviceAccumulator` | 代码路径；真实 DataLoader 等待值待服务器/日志确认 |
| P2 | benchmark 在 CUDA 探测后才绑定设备；仅暴露物理 1 时逻辑 0 处理错误 | `benchmark.py:resolve_cuda_visible_gpu` 在导入 torch/CUDA 前绑定 env 并映射物理/逻辑；eval driver 与 `train.build_benchmark_context` 均使用逻辑 index；超范围清晰报错 | 新增 `test_resolve_cuda_visible_gpu_physical_and_logical_mapping`（env 未设绑定；`1`/`0`、`0,1`、`1,2` 映射；越界报错） |
| P2 | benchmark eval 不含逐帧统计/分块写盘，不能外推端到端 | 报告 `notes`/`limitations` 明示“只测前向/分片路径，排除统计累加、状态写盘、checkpoint/导出，不可外推端到端”；文档同步 | 新增 eval 报告备注测试 |
| P2 | 深度张量主机预取内存约 13.1 GiB 风险 | `data.py` 增加 `depth_buffer_bytes_per_frame`/`estimate_train_prefetch_host_bytes`；训练日志/`summary.json` 记录估计；`controller.py:run_preflight` 增加 `memory.gsrc_prefetch_estimate` warning（读 Linux MemAvailable，>50% 时警告）；文档要求服务器实测主存/共享内存/拷贝耗时后再定预取深度 | 新增 `PrefetchMemoryEstimateTests`（34.8838 MiB/帧，16×2×12≈13.08 GiB，workers=0→0） |

**未在本机验证/仍待服务器**：真实 `benchmark eval` 的 fresh dataset 每模式重建与真实 DINO/H2D 计时；真实 `benchmark train` 与 GPU 绑定（仅 helper 单测）；真实 DataLoader `data_wait_s` 非零与训练遥测；真实预检内存读取与主机内存压力；真实 E02 配置投影（本地仅用 V3 configgen 规范 E02 合成运行验证）；真实 `--force-lambda-zero` 隔离目录评测仍可运行（路径守卫只验证拒绝分支）；真实 E02 复用/导出与压力补评。上述修复不改变冻结协议哈希、不声称真实 GPU 性能或训练结果。
