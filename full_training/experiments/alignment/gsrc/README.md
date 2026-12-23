# GSRC：门控语义—几何局部对应（候选实现）

> **状态（2026-12-21 实现；2026-12-23 上传并按独立审查报告修复后更新）**：候选代码，等待独立 AI 复检。本目录只完成本地 CPU/合成实现、测试、dry-run 与文档；**未连接服务器、未启动/停止任何训练、未读写服务器权重或日志、未合并 main**。候选提交已按用户 2026-12-23 指示上传至 GitHub `origin/deepseek`（fast-forward，未 force）；上传不等于独立复检或验收。真实 GPU 训练、DINOv2 前向、6019 帧正式评测、显存/吞吐收益都尚未实测，本文所有速度/收益表述均为待验证目标或协议估计，不是结果。

本目录在已有 V3/F05a 基础上实现下一阶段跨模态局部对应研究 **GSRC**：

- 复用 F05a 点分支、DINOv2-L/14 Reg4 视觉特征、冻结策略与“点独立修正”宿主；
- 在最终视觉特征图上做**候选偏移局部对应**，以几何、位置、语义联合打分，用独立深度/可靠性门控 λ 把匹配特征融入中心特征；
- 保留 F05a 的 Δ·gate 修正头与内部 `gate increment`，零初始化保证首步只唤醒 F05a 头、第二步起唤醒 GSRC；
- 提供 7 个变体、10 个 run 的 50 轮完整训练与 124 个终评配置、双 GPU 独立连续队列、GSRC-Probe、统一分析报表。

文本记号：\(F_c\) 为中心采样视觉特征（F05a `assign_image_feat` 的最近邻、raw 相机列序最后有效相机获胜），\(F_m\) 为匹配聚合特征，\(z\) 为点分支 logits，\(\Delta\) 为 F05a 修正增量，\(g\) 为 F05a gate，\(\lambda\) 为 GSRC 可靠性门控。

## 1. 目录与入口

| 文件 | 作用 |
|---|---|
| `protocol.py` | 冻结常量与矩阵：10 runs、条件规格、J 参数、默认关闭的性能开关、124 终评计数 |
| `geometry.py` | 纯 NumPy：相机投影/扰动、每相机独立深度 Top2、自点排除的深度窗口、7 维几何特征、J 扰动确定性采样 |
| `model.py` | GSRC 网络与 `install()`：候选生成（F9/F5/D5/动态 D5）、MidKey、打分、可靠性 λ、特征聚合、诊断与 DDP 零图保活 |
| `data.py` | 包装上游数据集：raw 相机几何、Top2 深度图、条件/压力/J、元数据快照、顺序预取与 raw I/O 预取（不改上游文件） |
| `train.py` | 单卡 torchrun 50 轮训练：V3 生命周期/遥测/首步与深检、best/last、优化器分组审计、可选验证加速、benchmark 训练步上下文 |
| `evaluate.py`、`eval_state.py` | 正式终评：F05a 兼容原始点口径、三头同写、GSRC 机制统计、场景块原子续评；参考实现 `experiments/fusion/point_independent_correction/evaluate.py` |
| `configgen.py` | 有效配置生成（只写显式 run root）、单 run dry-run、E02 基线发现/复用、10 run 全矩阵只读计划 |
| `controller.py` | 双 GPU 独立队列：plan/dry-run/preflight/benchmark/run/pause/stop-dispatch/resume/retry/status/export/report |
| `benchmark.py` | 训练步与评测路径的真实测量入口（`off/old/new`、`reference/optimized`），本地只做 dry-run/假驱动测试 |
| `probe.py` | GSRC-Probe 第 1–9 节＋RGB 预检；缺失权重/GPU/RGB 明确 `pending` |
| `analysis.py` | 统一汇总/统计/报表：`runs.csv`、`eval_matrix.csv`、`research_effects.csv`、类/区域/分层/特殊场景、配对转移、机制/首步、性能、`unified_report.md` |
| `smoke.py` | 纯 CPU 自检：几何、Top2、变体、B0==F05a、λ=0 中心、唤醒、MidKey、Mix3D 隔离等 |

运行说明（可直接复制到服务器终端）见 [GSRC_RUNBOOK.md](../../../docs/GSRC_RUNBOOK.md)；设计/证据/未验证项见 [GSRC_IMPLEMENTATION_REPORT.md](../../../docs/GSRC_IMPLEMENTATION_REPORT.md)。

## 2. GSRC 数学定义

对每个有至少一个合法视角的点 \(p\)（否则严格回退 F05a 点输出，修正严格为零）：

1. **键图**：最终 DINOv2 特征图 \(K\in\mathbb{R}^{B\times V\times 1024\times27\times48}\)。
   - 非 MidKey：`Conv1x1(1024→64)` 得 64 维键；值图为原始 1024 维特征。
   - MidKey：一次冻结 ViT 前向，在第 12/18/24 层用既有 `DinoIntermediateTap` 取中间 token；12/18 层做 \(H=R-\mathrm{AvgPool}_{3\times3}(R)\) 后各 `Conv1x1(1024→16)`，24 层 `Conv1x1(1024→32)`，拼接 64 维。**每帧只跑一次 DINO 前向**，这是 D5-MidKey 的核心对照。
2. **中心候选与偏移**：候选偏移在 378×672 网络像素空间。
   - F9：中心 +(±14,0),(0,±14),(±14,±14) 共 9；
   - F5：中心 +(±7,0),(0,±7) 共 5；
   - D5：中心 + 4 锚点 `(-7,0),(7,0),(0,-7),(0,7)` 共 5；
   - 动态 D5（D5/D5-MidKey/D5-J）：锚点作为初始/位置先验，预测残差经
     \(\text{offset}=14\tanh(\operatorname{atanh}(\text{anchor}/14)+\hat r)\)，半径严格 <14 px；
     残差头最后一层零初始化，因此训练开始时动态偏移**精确等于 D5 锚点**，位置项从锚点先验开始；
   - B0/B0-J：不启用 GSRC，完整走 F05a。
3. **独立深度**：原始全量 LiDAR 回报（含未标注点）按每个网络像素保留最近的两个**不同原始点**深度与源 ID（同像素同点去重，并列不同点可并列）。对查询点 \(q\) 的候选邻域 3×3，用源 ID 排除 \(q\) 自身后取最小深度；0° 与 clean 使用上游原生投影再 resize/flip 的坐标，深度由原始相机帧几何得到。缺失为 `inf/-1`，几何特征中 `known=0` 且深度项置 0，不制造伪深度。
4. **7 维几何特征**：`[du/14, dv/14, log(1+z), d, |d|, known, ray_angle]`，其中 \(z\) 为查询点相机深度（非正/缺失按 0 处理），\(\tau(z)=0.30+0.01z\)，实现与冻结协议均为**线性**归一化深度差
   \[
   d=\frac{z_q-z_{\text{ind}}}{\tau(z_q)}\quad(\text{已知时}),\qquad d=0\ (\text{独立深度缺失时}),
   \]
   \(|d|\) 为绝对值，`known` 显式区分“深度一致”和“未知”；相机射线角由网络内参计算。注意：不是对数差。
5. **三项打分**：候选 \(c\)
   \[
   S(c)=\underbrace{\frac{q\cdot k_c}{8}}_{\text{语义}}\;+\;\underbrace{\mathrm{MLP}_{7\to32\to1}(\text{geom}_c)}_{\text{几何}}\;-\;\underbrace{\operatorname{softplus}(\beta)\frac{\|o_c\|^2}{196}}_{\text{位置，}\beta\text{ 初值使系数}=1}.
   \]
   非法候选置 \(-\infty\)；中心候选强制合法；仅中心合法时 one-hot 回退。权重对候选 softmax，中心权重为 \(w_0\)。
6. **匹配值**：\(F_m=w_0 F_c+\sum_{c\ge1}w_c\,\mathrm{bilinear}(V,o_c)\)；中心项严格用上游最近邻中心值，候选值用边界夹取的双线性采样，FP32 聚合。
7. **可靠性门控**：从 `[z/40, 最优-中心分数差, 归一化熵/log C, 独立深度支持率, 深度差跨度, 1-cos(Fc,Fm)]`（全部 detach）经 6→32→1 得
   \(\lambda=\sigma(\text{logit}_\lambda)\)，`lambda_head` 权重零初始化、bias=-3，初值 \(\lambda=\sigma(-3)\approx0.04743\)。完整条件 `protocol.gsrc.force_lambda_zero=true` 时强制 \(\lambda=0\)，输出必须等于中心特征（反事实/退化开关，仅用于 probe/评测开关）。
8. **特征与 logits**：
   \[
   F_{\text{corr}}=F_c+\lambda(F_m-F_c)\quad(\text{FP32，再转回视觉 dtype}),\qquad
   g=\sigma\!\left(g_{\text{base}}(\text{hidden},H_{\text{point}},\text{views})+g_{\text{inc}}\right),\qquad
   \text{fused}=z+\big(\Delta\cdot g\big)\odot\text{own}.
   \]
   其中 \(g_{\text{base}}\) 为 F05a 原 gate 线性层输出（输入 `[hidden64, point-head entropy(stop-grad), valid-view ratio]`）；`gate_increment`（\(g_{\text{inc}}\)）是零初始化的可靠性分支输出，**加在 gate 的 logit 上再 sigmoid**，不是加在 Δ·g 之外。因此初始 \(g_{\text{inc}}=0\) 时 fused gate 与 F05a 原 gate 完全一致；训练后 F05a 原 gate 的“线性层输出”不变，但最终 `correction_gate=g` 会随 \(g_{\text{inc}}\) 改变——这是本实现的真实定义，切勿按“Δ·g + inc 独立相加”理解。Δ、点分支与 F05a 一致；`own=false` 的点 `seg_logits` 与 `point_logits` 严格相等（`torch.where`），`correction_mask/views` 口径沿用 F05a；`fused` 中 `correction_gate` 统计的是最终 \(g\)。
9. **首步梯度性质**：Δ 与 `gate_increment` 零初始化 → 第 1 次更新所有 GSRC 参数梯度为 0，仅 F05a Δ/gate 被唤醒；第 2 步起 GSRC 键/打分/可靠性路径获得梯度；少数一阶层（如可靠性首层、D5 偏移首层）在第 3 步唤醒。`smoke.py` 与首步遥测逐参数记录此过程。
10. **零支持点的 DDP 保活**：没有合法视角/点的 batch 仍返回 `0*sum(params)` 图，保证 DDP 不报未使用参数且不改变输出；所有图像无效时 fused 精确等于 point。

## 3. 训练时几何扰动 J 与压力条件

- **clean**：完全沿用上游 UV/mask/图像增广与相机投影。
- **物理重投影**（非 clean 压力）：从刚体公式 `(p-t)@R` 出发，yaw 绕 ego z（相机中心固定）；translation 沿相机 x（历史 `tx_020` 方向）；0° 时按每相机固定偏移 `q_upstream_clean - q_rigid` 回补，使 0° 逐位/数值还原上游 clean；像素压力 `pixel_*`/J 直接加在网络像素 UV。相机内参随 flip 镜像 `cx'=(W'-1)-cx`。
- **标准 5 条件**：`clean`, `only_front`（仅前视相机有效）, `none`（无图像；点分支/closed-vision 口径）, `yaw_p1`, `yaw_m1`。
- **扩展 8 压力**（仅 B0/F9/D5 的 s1 三个 run 的 **last** 权重）：`yaw_p3`, `yaw_m3`, `trans_p020`, `trans_m020`, `pixel_u_p7`, `pixel_u_m7`, `pixel_v_p7`, `pixel_v_m7`。
- **J-training**（仅 B0-J、D5-J）：训练期按 `(seed, epoch, frame_key, camera_name)` 的私有确定性 PCG64 每相机独立采样：clean 0.50、yaw 均匀 ±1° 0.35、translation 相机 x ±0.10 m 0.15；只改 `image_coord/image_mask`，不改点坐标、不修改 EMA/验证。J 控制/处理共享同一扰动，每 epoch 由共享值传给 worker；验证始终 clean。

## 4. 10 run 矩阵

| # | run_id | 变体 | 模型族 | seed | 角色/层级 | J |
|---|---|---|---|---|---|---|
| 1 | `GSRC-B0-s1` | B0 | GSRC-B0（F05a 原样） | 24549500 | 直接基线/core | 否 |
| 2 | `GSRC-F9-s1` | F9 | GSRC-F9（固定 9 候选） | 24549500 | core | 否 |
| 3 | `GSRC-D5-s1` | D5 | GSRC-D5（动态 5 候选） | 24549500 | core | 否 |
| 4 | `GSRC-B0-s2` | B0 | GSRC-B0 | 24549501 | 第二 seed/core | 否 |
| 5 | `GSRC-F9-s2` | F9 | GSRC-F9 | 24549501 | 第二 seed/core | 否 |
| 6 | `GSRC-D5-s2` | D5 | GSRC-D5 | 24549501 | 第二 seed/core | 否 |
| 7 | `GSRC-F5-s1` | F5 | GSRC-F5（固定 5 候选） | 24549500 | 扩展 | 否 |
| 8 | `GSRC-D5-MidKey-s1` | D5-MidKey | GSRC-D5-MidKey（12/18/24 中间键） | 24549500 | 扩展 | 否 |
| 9 | `GSRC-B0-J-s1` | B0-J | GSRC-B0-J（F05a + J 数据） | 24549500 | J 控制 | 是 |
| 10 | `GSRC-D5-J-s1` | D5-J | GSRC-D5-J（动态 D5 + J） | 24549500 | J 处理 | 是 |

训练协议：50 epoch，单卡 global batch 12，AdamW wd 0.005；param group 数取决于是否存在偏移预测头：B0/B0-J/F9/F5 为 **2 组**（默认 max_lr 2e-3、block lr 2e-4，`^(?!.*img_enc).*block`）；**D5、D5-MidKey、D5-J 均为 3 组**，其 `offset_predictor` 额外 2e-4（三组峰值 `[0.002, 0.0002, 0.0002]`，初始化后首步实际 LR `[0.0002, 0.00002, 0.00002]`）。OneCycleLR `pct_start=.04, div_factor=10, final_div_factor=100`，`total_steps=50*steps_per_rank`；AMP 沿用上游；best 以每轮普通验证 fused 全场 mIoU 严格提高更新（同分取早），last 仅真实第 50 轮。首步/梯度探针/诊断见训练报告。

**终评**：每 run 2 权重（`last` 主、`best` 次）× 5 标准条件 = 100 个逻辑终评；三个 s1 run 另加 8 压力 × last = 24；合计 **124 逻辑终评**。每次 `evaluate.py --head fused` 一次点前向同时写 `fused/point_head/closed_vision` 三头；`closed_vision` 与 `point_head` 同张量（关闭视觉回退口径）。所有计划终评 TTA=1；TTA10 仅在 role policy 中保留、未排程、`validate_weight_for_eval` 拒绝非计划 TTA。

**E02 基线复用规则**：`GSRC-B0-s1` 可复用服务器已完成的 E02/F05a-V3（`E02_s1_f05a_v3_r01`）的权重与已通过校验的 E02 回执；缺失的 `yaw_p1/yaw_m1` 等条件用 E02 config/weight 补评，但输出写入 GSRC run root。只有完成/三头齐全/身份匹配的回执可复用；运行中/不完整/repair_needed/仅权重 分别按 `blocked_external`/不完整处理，其余 9 run 独立继续，不会自动复用未验证数字。所有逻辑以 `configgen.discover_baseline`/`matrix_plan` 为准。

## 5. 双 GPU 队列语义（`controller.py`）

- 一次只允许一个 controller 持锁（`run_root` 级）；每 GPU 同时最多一个作业；空闲判断使用项目 GPU 锁 + `nvidia-smi` 计算进程，**不用利用率**；忙碌卡只等待/改派可改派作业，**从不终止或占用他人进程**。
- 训练按计划优先卡，忙时可改派到另一空闲授权卡，并采用该卡静态端口（GPU0=29531、GPU1=29532）；`--gpus` 明确授权卡列表，默认 `0,1`。
- 优先级：恢复/重排的中断作业 → 核心里程训练与核心 TTA1 终评 → 扩展 run → 压力终评 → 声明型 probe/analysis 节点（`command=None`，队列不执行，需单独运行 probe / `report`）。终评默认并发 1（I/O 重，训练可同时占两卡）。
- 作业完成必须通过 V3 训练完成回执（50 轮、best/last、epochs.csv、场景混淆、身份/哈希、可验证 resume 删除条件）与三头终评回执；exit code 0 本身不算完成。
- `pause`/`stop-dispatch` 只写暂停标志：不再派发，已运行子进程继续并持续监控，全部结束后 controller 退出 `paused`；`resume` 清标志，若锁空闲则前台拉起 controller，否则只清标志由现有 controller 继续；`retry` 仅人工重排失败/中断节点，保留历史与产物，不覆盖既有输出。机器重启/断电后不会自动跨重启拉起，需要人工重新执行 `resume` 或 `run`（同 run_root）。
- 与已有 V3/stage1_queue 并存时共享项目 GPU 锁；不要另起两个 GSRC controller 指向同一 run_root。

## 6. 性能开关（默认全关，精确保底）

| 开关 | 默认 | 作用 | 回退 |
|---|---|---|---|
| `--val-io-workers N` | 0 | 验证 raw `get_data` 的 `OrderedRawReader` 并行 I/O | 0=原串行读取 |
| `--val-prefetch-depth D` | 0 | 训练内普通验证单生产者顺序预取 | 0=不预取 |
| `--val-device-stats` / `--no-val-device-stats` | 开（训练入口默认设备端）；评测 `--device-stats` 默认关，见 `--help` | 在设备端累积混淆/CE，单次 D2H；整数矩阵逐元素等同参考 | `--no-val-device-stats` 回退逐帧 host 累积 |
| `--eval-io-workers N` / `--eval-prefetch-depth D` | 0/0 | 终评 raw I/O 与有序预取 | 0=参考串行路径 |
| `--dino-cache` | 关 | 终评单帧 DINO 特征缓存：`assign_image_feat` / 同帧 active/forced 复用；换帧失效；autocast/encoder/stride 不匹配退避 | 关=每片段/每条件重算 |
| `--skip-vision` | 关 | 仅 `none` 条件跳过视觉编码器；输出点分支/全回退；数值等价性在合成测试中检查 | 关=完整前向 |

约束：任何加速不得改变点采样、候选、数据顺序、RNG、优化器/调度、权重选择与终评口径；整数混淆/OA 必须逐位一致，浮点仅在求和顺序差范围内给出最大绝对误差。真实收益必须在服务器由 `benchmark.py`/正式对照记录，本机无 GPU 不宣称加速比。MidKey 因需一次 raw encoder tap，不复用仅包 `get_image_feat` 的最终图缓存（可在 probe 内用专用单帧缓存），已在 eval 中标记 cache 不可用并如实回退。

## 7. 本地验证范围

已做（CPU/合成/假对象）：`smoke.py`、`tests/test_gsrc_*.py`、configgen 生成/矩阵 dry-run、controller plan/status/export/report 本地路径、probe `--self-check` 与 pending 路径、旧 V3 回归。**未做**：真实 pointcept/albumentations/DINOv2 前向、真实 nuScenes 数据读取、GPU AMP/DDP/NCCL、真实权重加载/终评、6019 帧×124 终评、实际加速比/显存收益、服务器队列连续运行。详见实现报告的逐项“已验证/未验证”。

## 8. 独立审阅后补充的定义澄清与运行前置

- **最终 gate 定义以 `model.py`/`gsrc_protocol.json` 为准**：`g = sigmoid(g_base_logit + gate_increment)`，`fused = z + Δ·g·own`；`gate_increment` 不是独立于 Δ·g 的加性修正项。`correction_gate`/`lab_gate_mean` 记录最终 `g`；初始 `gate_increment=0` 时与 F05a gate 相同，训练后不等同于 F05a 原 gate。此前 README 曾把公式误写为 `Δ·g + inc`，已按代码与冻结协议更正（代码/协议未改）。
- **深度差为线性**：`d=(z_q−z_ind)/τ(z_q)`，不是对数比；此前 README 公式笔误已更正。`gsrc_protocol.json` 的 `depth_terms` 与 `geometry.depth_geometry_terms` 的实现一致。
- **协议 JSON 描述遗留**：冻结的 `configs/gsrc_protocol.json` 在 `gsrc.geometry.depth_maps` 说明里出现 `gsrc_depth_span` 字样，但数据层实际只产出 `gsrc_cam_z, gsrc_original_id, gsrc_intrinsics, gsrc_depth_min, gsrc_depth_src`；深度跨度是模型内从独立深度图计算的统计，不是 batch 键。该 JSON 原始字节绑定到配置 `protocol_json_sha256`，为保持哈希稳定未改此说明文字，以本段为准。
- **`normalize_gsrc_config({})` 默认等于启用的 D5**（`DEFAULT_GSRC`，与协议默认一致）；训练/评测/基准的调用点都在缺少 `gsrc` 块时显式传入 `{"enabled": false, "variant": "B0"}`，`install(gsrc=None)` 也按 B0 处理。直接调用底层接口做 B0/E02 基线时必须显式传 `enabled=false`，不要传空块。
- **宿主冻结前置**：上游 `build_optimizer` 把 `model.named_parameters()` 中所有参数（不筛 `requires_grad`）放入组。GSRC 优化器审计要求可训练命名参数与优化器覆盖集合完全相等且无冻结注册参数；这成立于服务器配置 `dinov2_frozen=True` 时 `img_enc` 是非 `nn.Module` 的 `FrozenDINOv2`。若服务端 paths 配置改用 `dinov2_frozen=False` 或注册了其他冻结 `nn.Module` 参数，训练会在首步前以明确错误终止；请先核对 `paths.json` 指向的配置。
- **MidKey 首次真实前向优先核对**：MidKey 为单次前向挂 `vit.blocks` hooks 并绕过 `get_image_feat`；本地只用 fake encoder 验证。服务器 `FrozenDINOv2` 带编译装饰，正式 MidKey 全训前应先用一个小 batch/短跑确认真实 Vit 的 tap 调用/最终图 reshape/梯度路径正常（`last_tap_calls`、`last_maps_source`、`midkey_reduce12/18`、`midkey_sem24` 梯度），再进行昂贵训练。
- **gate 直方图口径**：GSRC `evaluate.py` 的 `gate` 直方图只统计 own 有效行（`filtered_to_own=True`）；F05a 参考统计全部行。不要把 GSRC 的 gate 分布与 F05a/E02 的 gate 直方图直接对比；分析报表如引用需注明口径差异。

## 9. 2026-12-23 独立审查报告修复（P0/P1/P2）

- **P0 首步损失检查**：`check_finite_loss` 内部导入 `torch`，不再依赖 benchmark 初始化产生的模块全局；新进程验证正常损失、非有限损失、首次反向与 SGD 更新。
- **P1 评测测速**：`benchmark eval` 的每个模式重建独立数据集/reader/transform，复位 RNG，核对每帧 token/分片身份后才接受计时；报告新增身份摘要、fresh-dataset 记录与“只测前向路径、非端到端”限制。
- **P1 E02 中途完成**：`_adopt_baseline` 保留含 `config` 的原始对象用于 `expand_plan`，`_persist` 才压缩 `baseline`；覆盖运行中转 reusable 与缺部分 yaw 终评，不重训 B0-s1。
- **P1 导出哈希**：只有身份确认的 E02 复用 train 节点及其 eval 条目可继承 E02 权重哈希；普通/失败/未确认复用节点无自证时保留 `null`，并校验 `weight_run_id`/`baseline_run_id`。
- **P1 λ=0 验收**：`--force-lambda-zero` 只能写 `<run_dir>/counterfactual/forced_lambda_zero/eval`；controller 逐头核对 `forced_lambda_zero`/`skipped_vision`、角色/条件/帧数/权重/协议，旧消融或 skip-vision 回执留在正式目录会被拒绝。
- **P1 错误基线**：`discover_baseline` 对显式/自动候选做 E02/F05a-V3/s1/empty-init/1×12/E02 评测协议投影比对；合法但非 E02 运行（如 E01/D0）标记 `repair_needed`，不借用其权重。
- **P2 计时/设备/内存**：训练 telemetry 的 `data_wait_s` 实测 `next(loader)` 阻塞等待；benchmark 评测与训练测速在 CUDA 初始化前把物理卡（如仅暴露物理 1）映射到逻辑 device；预检/训练日志给出深度张量主机预取估计（约 34.9 MiB/帧；默认 16×2×12 约 13.1 GiB），仅作 warning，需服务器实测后再决定预取深度。
