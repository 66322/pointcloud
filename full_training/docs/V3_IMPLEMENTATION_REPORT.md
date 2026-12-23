# V3 三分支分割第三版实验：实现与本地验收报告（候选，待独立复检）

日期：2026-12-20（Asia/Shanghai）。执行者：DeepSeek。本报告只陈述本地实际完成的代码、CPU 合成/结构测试与仍待真机验证的项目；**没有训练、没有连接服务器、没有读写已有权重/数据、没有排队作业、没有合并 main 或 push**。科研结论与训练成绩仍为空，本实现不构成任何收益证据。

## 1. 基点、工作区与实际差异

- 原仓库 `G:\postgraduate\大论文\20261219点云实验规划\pointcloud`：`HEAD = 3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5`（`main`，与 `origin/main` 同步），`git status` 干净，只有 main worktree。本任务未改原仓库。
- 独立 DeepSeek 工作区：`G:\postgraduate\大论文\20261219点云实验规划\pointcloud_deepseek`，本地分支 `deepseek`，基点同为 `3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5`；未 push。提交 SHA 见最终回复/`git log -1`。
- 有效配置生成器只写 `runs/v3/configs/`（已忽略），不改五个旧配置；`v3_protocol.json` 副本 sha256 与规划原件一致 `fe2f95f7a3a0642645ba40dd942a8d72645e9e763faff587995a905a90fe21c6`。
- 实际代码差异：17 个旧文件修改（均在 `full_training/experiments/`，约 `+2024/-275`），`full_training/experiments/v3/` 新增共享包、条件模块、测试、文档。静态检查：所有改动/新增 Python `py_compile` exit 0；`git diff --check` exit 0。

### 修改的旧文件（旧配置/默认入口保持兼容）

| 文件 | 改动要点 |
|---|---|
| `fusion/_ditr_base/train.py` | `v3.enabled` 时走 `CheckpointLifecycle`（best/last/resume、同分取早、末轮重建、幂等收尾、`eval_status=pending`）；旧路径不变；V3 自检分支；`--self-check` 旧配置仍走 `record.self_check` |
| `fusion/_ditr_base/evaluate.py` | V3 必填 `--weight-role`/真实 `--weight`、显式 `--tta`；角色/身份/完成状态校验；`<out>/<role>/tta<tta>/<condition>/main/`；不二次覆盖已选卡；写 `v3_weight`、`regions`；旧默认不变 |
| `fusion/_ditr_base/pipeline.py` | `NamedCameraReader` 保留旧 `original` 三件套语义，另存未切换规范列序 `raw6`、原点身份/坐标/标签/可用/legal 视角；`condition_dataset(..., attach_extras=False)` 兼容旧调用 |
| `fusion/point_independent_correction/train.py` | V3 生命周期/双权重接线；设备端遥测 `DeviceAccumulator`、首 5 成功更新 `GradientProbe`、第 5/15/30/50 轮固定有图训练批双头梯度深检（隔离前向，失败只记不中止）、`first_updates/events/telemetry_epochs/diagnostics.jsonl`；F05a-G 真实接入；旧 `--probe-batch` 保留；旧路径不变 |
| `fusion/point_independent_correction/model.py` | `point_validity` 委托 V3 逐视角 legal；非法坐标安全化并只让合法视角写入；输出逐视角 `correction_views`；F05a-G 仅对送入 `point_proj` 的四级点特征 `detach`（前向不变，保留经 z 回传与修正头更新）；锥外统计保留必要非法写入安全检查，其余改设备标量，去掉每批 Python 标量转换；旧替身退化为旧行为 |
| `fusion/point_independent_correction/evaluate.py` | 逐票回退（票=TTA 组；原点自身合法视角 ∩ 代表点该票合法视角为空则改用同一票同代表行点头概率，不借代表点）；`fallback` 统计；V3 role/输出/三头（fused、point_head、closed_vision 一次前向同时写）；输出 `regions/regions_point_head`、`scene_confusion_point_head`；不二次覆盖卡；旧路径保留 |
| `fusion/invalid_visual_isolation/model.py` | `view_validity/point_validity` 逐视角 mask&finite&图内；`_tensor_summary(空)` 数值 `None`；全空统计 null；`masked_visual_max` 非有限拒绝；整空分支 `_keepalive` 连图；`install_forward` 将 legal 视角作为赋值 mask 并安全化坐标；`protocol_patch_size` |
| `fusion/invalid_visual_isolation/train.py` | V3 生命周期/双权重/自检分支；`require_finite_json`（`allow_nan=False`）；install 传真实 patch_size；`vision_init` 真实来源；旧默认不变 |
| `fusion/invalid_visual_isolation/evaluate.py` | V3 role/输出隔离/不二次覆盖卡/校验；写 `v3_weight`、`regions`；旧 `--compare/--pairs` 仍为旧协议 |
| `fusion/scale_division/model.py` | `view_validity` 委托 V3 legal；图像维度同时接受 5 维 `(B,V,C,H,W)` 与真实 collate 扁平 `(B*V,C,H,W)`，核 `B==unmix3d_offset/offset` 与帧归属，拒绝含糊 reshape/3 维；legal 真正进入赋值与块定位；旧计划不变 |
| `fusion/scale_division/train.py` | V3 生命周期/双权重/自检分支；`finish_probe` 使用 `setup.build_training_model` 的真实 `vision_init` 并按 8 参调用；旧默认不变 |
| `fusion/scale_division/evaluate.py` | V3 role/输出隔离/不二次覆盖卡/校验；写 `v3_weight`、`regions`；旧默认不变 |
| `fusion/{invalid_visual_isolation,scale_division}/smoke.py` | 仅 V3 生成配置放宽旧常量断言（批次布局 1×12/2×6、s1/s2、V3 TTA=1 声明）；旧配置断言不变 |
| `point/_ptv3_base/paths.py` | `protocol_values/verify_protocol` 增设 V3 分支：T0-new 只允许 C03/`t0_new`/s1=24549500/none/point_only、TTA 1/10；旧 T0 28024989 与旧自检不变 |
| `point/_ptv3_base/train.py` | V3 T0-new 生命周期（含中段 `save_resume`、轮末 `commit_epoch`、独立 `scenes/epoch_EEE.npz` 归档）；旧 T0 入口/旧自检默认不变；`--self-check --config` 支持 V3 |
| `point/_ptv3_base/evaluate.py` | V3 `--weight-role`/显式 TTA/真实权重校验；写 `<out>/<role>/tta<tta>/none/main/`；不二次覆盖卡；旧 T0 默认不变 |

旧五个训练配置、旧 `run_ditr_d0.sh`/`run_ptv3_base.sh`/A–C `run.sh` 未改写：它们仍是旧协议入口（D/A 默认 TTA=10 best，`--standalone`）；**V3 一律使用 `configgen dry-run` 打印的静态端点命令与显式 role/tta**，不要用旧脚本启动 V3。

## 2. 新增模块（`full_training/experiments/v3/`）

| 模块 | 职责 |
|---|---|
| `v3_protocol.json`、`protocol.py`、`slots.json`、`configgen.py` | 规划契约副本、13 名额/19 模型登记、白名单校验（E01–E08/C03/V01/V02 仅 s1；C01/C02 仅 s2；旧 28024989 拒；第九次探索拒；无触发/锁定/已关闭回填拒）、有效配置生成、静态端点 dry-run、评测矩阵、身份/协议哈希 |
| `selfcheck.py`、`checkpoint.py`、`train_state.py` | V3 配置自检；原子权重/恢复 payload 与严格评估校验；`CheckpointLifecycle` 幂等收尾、短跑/中断/末轮半写/缺旧 best 修复规则、DDP RNG 集合采集与广播 |
| `masks.py`、`depth.py` | 逐视角 `raw6→available→legal→write_views`、front/other/outside 互斥+overlap 独立、3×3 最小正深度（含无标签回波）、gap/τ=0.30+0.01z、unknown 单列不按 0、仅显式过滤；六点样例 `[1,0,0,0,1,0]` |
| `telemetry.py`、`diagnostics.py`、`benchmark.py`、`benchmark_f05a.py` | 设备端 detached 累计；首 5 成功更新梯度探针；固定有图训练批双头梯度隔离深检；10+50 成功更新基准（old/new/off 模式真机入口，dry-run 仅打印）；JSON 严格无 NaN |
| `tables.py` | ①分割覆盖表（场景×条件×区域×头，16×16 int64、TP/FP/FN、mIoU/mAcc/OA）②父链几何表（raw→rep→5→10→20，真实/proxy/unknown 分账，不把代理当真实链）③14×14 块混类与深度表（near/jump/mid/unknown，含无标签回波只参与深度） |
| `pairing.py`、`route.py`、`decision.py`、`reports.py` | 同点四格/逐类/分区（cc/wc/cw/ww、净数=两迹差、禁止矩阵反推）；A/B/C/D `(known,hit)` 位交叉与 unknown、切片 S/U 与触发线；精确有理数 L/B、留一、固定五组 PCG64(20261101)、2000 次同场景 bootstrap、重点类保护、晋级/专项/退回/无效；六份 CSV+场景矩阵+决策 JSON+CLI |
| `conditions/point_conditions.py`、`visual_conditions.py`、`stress.py` | F05a-Z/G、P10c、C0 原点恢复、D2、F07a、B3；连续浅层 RGB、I08a/分层语义及同宽/同参数首对照、PI 组合、F04b 组合入口；TTA 显式清单、临时掉线/连续 5 帧掉 2 路、yaw ±1/±0.5、前视中心 50% 模糊/过曝、真实调用计时。默认全关；独立 CPU 测试 |
| `../scripts/run_v3.sh` | 纯转发 `configgen`；强制 UTF-8 输出；不训练/不排队/不连服务器 |
| `../tests/test_v3_*.py` | 新单测与集成边界（见下） |

## 3. 验证结果（全部本地实际执行）

环境：Windows Python 3.13.3、torch 2.7.1+cpu、numpy 2.2.6；无 CUDA、无 pointcept 源码/数据/权重。以下均为 cwd=`full_training`（除特别说明），日志保存于 `%TEMP%\v3_final_tests\*.log`（本机临时，未入库）。

| 命令 | 退出码 | 结果 |
|---|---:|---|
| 五个旧 `train.py --self-check`（默认旧配置，逐个运行） | 0 ×5 | 旧自检全部保持通过 |
| 生成配置 V3 自检：E01/E02/E03/E04/C03 的 `train.py --self-check --config ...`（9 条，含 D/A/B/C 四个 `evaluate.py`） | 0 ×9 | V3 身份/名额/布局/TTA 与旧结构 smoke 通过 |
| `python -B -m unittest discover -s tests -p test_v3_protocol.py -v` | 0 | 57 tests OK |
| `... -p test_v3_checkpoint.py -v` | 0 | 24 tests OK；另由队友本地 2-rank gloo CPU 冒烟 fresh→resume→completed（脚本临时未入库） |
| `... -p test_v3_masks.py -v` | 0 | 32 tests OK；含六点样例、乱序/两有效相机/缺一路/全空/单行 BN/null JSON、A 逐票回退、C 扁平输入、深度 unknown/τ/无标签回波 |
| `... -p test_v3_telemetry.py -v` | 0 | 43 tests OK；含设备端累计、AMP 跳步、首 5 成功更新、监控开关逐位一致、双头隔离前向、基准窗口 |
| `... -p test_v3_reporting.py -v` | 0 | 37 tests OK；T09 cc=70/wc=15/cw=5/ww=10、T10 固定样例（0.20 边界、B=0、保护类、无胜者、第九次拒绝等）、六表/矩阵/CLI |
| `... -p test_v3_conditions_point.py -v` | 0 | 39 tests OK |
| `python -B tests/test_v3_conditions_visual.py` | 0 | 38/38 passed（直接运行脚本；非 unittest 类） |
| `... -p test_v3_integration.py -v` | 0 | 5 tests OK；F05a-G 前向相同/反向不同/经 z 回传、未接线条件显式报错、benchmark dry-run、错误角色权重拒绝、评测目录冲突 |
| `python -B -m experiments.v3.configgen check` | 0 | 13 名额/19 模型/阶段上限一致 |
| `python -B -m experiments.v3.configgen dry-run --slot E02 --run-id E02_s1_f05a_v3_r01 --json` | 0 | 输出训练命令+6 条评测计划；`launched=false`；不建 run 目录 |
| E01 dry-run `--seed s2`；E09 dry-run | 2；2 | 明确拒绝错种子与第九次探索 |
| V3 D 评测缺 `--weight-role` | 1 | 明确要求显式角色（在未读数据前失败） |
| `python -B -m experiments.v3.benchmark_f05a ... --dry-run` | 0 | 只打印计划，不读数据/不更新 |
| 全改动/新增 `python -B -m py_compile`；`git diff --check` | 0；0 | 无语法/空白错误 |

这些测试证明的是本地计算契约、身份/生命周期、合成反例与入口边界；**不是 GPU 证据，也不是训练/精度结果**。不把现有仓库旧测试（未涉及本次改动）的通过归为本次成效。

## 4. 待真机验证 / 已知缺口（不得当作已完成）

1. **上游接口缺失（本机）**：无 pointcept/DITR、DINOv2 权重、nuScenes 数据、CUDA。五个 V3 trainer 主循环、图像真实 collate 形状（C 的 `[B*V,3,H,W]`）、真实前向/反向/AMP/DDP/BN/worker/恢复均未运行；仅 CPU 结构自检、合成替身和通用生命周期/DDP(gloo) 小模型验证。
2. **崩溃恢复/末轮**：`CheckpointLifecycle` 的 best=17/50、同分、49 中断、末轮半写、resume 重建等由 CPU 合成测试覆盖；尚未经真实 50 轮训练演练。V3 续训 DITR 系必须带 `--resume`（读回历史 `scene_epochs`）。
3. **F05a 遥测/深检**：`DeviceAccumulator`、`GradientProbe`、`DualHeadGradientProbe` 已接入 A 的 V3 分支，但依赖真实 `base.backbone.dec` 的 `SerializedUnpooling` 层级/共享参数筛选、固定有图批捕获、DDP 下只 rank0 调用的行为；真实 GPU 未跑。固定诊断批为“第一个有图支持的训练批”；协议还建议稀疏批，该第二固定批未实现。深检失败被捕获记 `diagnostics.jsonl` 而不中止训练，因此不能把缺记录当成“无冲突”。
4. **F05a-Z、P10c、C0、D2、F07a、B3、浅层 RGB、I08a/分层语义、PI、压力/过曝/掉线**：模块、开关、零增量/梯度/边界/无真值推理单测已完成；**除 F05a-G 外尚未接入旧训练器主循环/优化器/真实数据管线**。E04 F05a-Z 或 E05–E08 条件模型即使配置生成成功，F05a `install` 也会对未接线条件明确报错；在这些条件完成宿主接线与真机验证前不得启动这些名额。F04b 仅提供 `coarse_semantic_fine_detail` 组合入口，未改旧 F04b 主前向；PI 与 `PointConditions` 容器真实联调未做。
5. **F05a 逐票回退**：TTA=1 语义完整；TTA=10 下原点在各尺度/翻转票内的合法性未按变换重算，当前以原始合法视角与代表点该票视角求交，属保守近似；不能排除代表点由原点看不到的相机带入的成分。真实模型/TTA 逐票行为待核。
6. **F04b probe**：`finish_probe` 已改为真实 `vision_init` 与 8 参；仅在 CPU 做 AST/签名检查与旧结构测试，未实际 `--probe-batch`。
7. **报表/配对**：同点四格、残余交叉、U、五组/留一/bootstrap/决策规则已由合成样例验证；真实 150 场景回执、两模型在线逐帧配对流式运行未执行，且不落逐点预测。`reports.py` 的 `pairs/residuals/cost` 需真实采集证据；缺时只写表头/pending。V3 D/A/B/C 评测器已写 `regions`，但尚未在真实评测中核对三区矩阵和=全场；纯点 T0-new 只有全场。`cost` 需同机 batch1、50 预热+≥500 帧交错的真实计时，本地无。
8. **GPU 基准/压力**：`benchmark_f05a.py` 仅 dry-run 与 `benchmark.py` CPU 工具测试；未执行真实 10+50 成功更新基准，不声称速度、显存、日志体积或吞吐数字。真实 6,019 帧压力（单路掉线、连续掉线、yaw、模糊、过曝）、前视专训 V01/V02 评测、T0-new 真实回填均待授权/资源。本轮未执行 V01/V02 训练；配置与名额已登记，训练入口复用 D0/F05a 的 `only_front` 配置校验，但尚无从头前视专训的真实演练。
9. **D0-V3**：公共 `NamedCameraReader` 只新增字段，旧 `original`、缺失向量、池化、投影与旧优化路径未改，因此不标为改变数值的 D0 变体；`treatment=d0_v3` 只是 V3 名额身份。旧 D/A 每批标量日志未迁移到设备端累计（仅 F05a 按要求迁移），旧脚本仍默认 TTA=10/best。
10. **独立复检**：本报告与测试是执行者自查候选材料；按 AGENTS 须由未执行本任务的另一 AI 基于本分支提交、源码、测试日志与实际差异复核，之后由用户决定是否合入 main。本轮未合入、未 push、未创建 PR。

## 5. 复检入口

- 代码：本地分支 `deepseek` 最新提交（`git -C pointcloud_deepseek log -1 --stat`），基点 `3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5`。
- 运行说明：[V3_RUNBOOK.md](V3_RUNBOOK.md)；逐项改动可 `git diff 3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5 -- full_training`。
- 最低复检：按 V3_RUNBOOK 第 3、4、10 节运行旧五自检、生成 E01–E04/C03 配置并跑 V3 自检、跑 `test_v3_*.py` 与 visual 脚本、核对旧配置哈希/只读规划、检查 dry-run 不生成 run 目录/不执行命令，再抽查 checkpoint 目录隔离与报告中未验证项是否如实。

## 6. 独立复核后的修复补记（2026-12-21，Asia/Shanghai）

以上为 2026-12-20 候选实现的历史记录。独立复核在本机 CPU 上实测并修复了以下问题；细节见 `docs/V3_RUNBOOK.md` 及仓库外复核记录：

- **F05a 评测的原始帧尺寸**：`_ditr_base/pipeline.py` 曾把上游 `get_data` 的 `(CAM,H,W,3)` 当 `(V,C,H,W)`，把原始宽度读成 3，几乎全部合法视角被判越界。现按通道位置识别，原始 VHWC 与合成 VCHW 均有回归测试；影响仅限 F05a 评测，不涉及训练权重或 D0/F01a/F04b 指标。
- **F05a 逐票回退的相机列序**：模型 `correction_views` 是数据原始相机列序，`origin_legal_views` 是规范列序。现由 `evaluate.frame_outputs(..., camera_names=reader.camera_names)` 按相机名重排后再求交；可同时防止错误回退与错误接受。上游预处理顺序与 `CAMERA_ORDER` 不同时这是真机必现问题，仍待服务器读 `info['cams']` 顺序确认。
- **评测权重只读一次**：五个 V3 evaluator 原先对同一权重读盘/哈希 3–4 次；新增 `checkpoint.load_weight_for_eval_with_report`，外层一次读盘并校验，内部复用 payload 与元数据。
- **守卫补齐**：`selfcheck` 的主角色检查修正为始终要求 `eval.primary == "last"`；F01a/F04b 补上 `CUDA_VISIBLE_DEVICES` 与 `--gpu` 不一致即拒绝；四个融合训练器对尚未接线数据的 `train_view != six`（V01/V02 `only_front`）启动前 fail-fast，dry-run 加警告。
- **证据类型收紧**：`protocol.py` 不再用 `bool()` 把字符串 `"false"/"0"` 当作已触发/已确认的锁；`triggered/passed/confirmed/locked` 必须是真正的 bool，否则 `ProtocolError`（exit 2）。
- **文档更正**：第 4 节 2×6 示例改用独立 run_id（布局参与 `protocol_hash`，不能与已生成的 1×12 共用）；E03/C03 自检配置需先生成；证据参数为调用方声明、不是程序独立核验；V01/V02 当前不可实际训练。

最终验证：`python -B -m unittest discover -s tests -p test_v3_*.py` → **Ran 240 tests in 194.918s，OK**（新增 3 条回归；`test_v3_checkpoint.py` 仍 24、`test_v3_masks.py` 34、`test_v3_protocol.py` 58）。仍**未运行任何 GPU 训练、真实评测、服务器操作、权重读写或正式训练结论**；未合入、未 push。

## 7. 主分支同步前独立复检（2026-12-21）

用户要求核查 V3 方案和实现、修复问题并同步 `main`，随后由用户在服务器手动启动。另一 AI 独立检查实际候选源码和本地 DITR `pointcept/datasets/transform.py` 的 `GridSample(test)`，确认了首阶段评测阻断：不同测试分片可能重复覆盖帧点，原 F05a 评测按互斥片段推断 TTA 组会抛出重复覆盖异常。修复后按片段的实际代表点预测分别累计，每一票依据原点与该票代表视角的交集选择 F 或同一代表行的点头 z，因此可以接受真实上游的重复采样。新增的重叠分片回归包含一帧两次覆盖同一代表点，验证两票的不同视角与回退概率。独立复检再次检查修复代码与新增用例，确认首阶段未发现其他源码级阻断。

`experiments/v3/stage1_queue.py` 新增 E01/E02 单卡串行队列，复用 `configgen` 生成 1×12、50 轮、s1 的真实启动/评测命令。默认仅使用物理 GPU 0；每次启动使用现有 `gpu_idle` 查询所选卡，识别外部已有计算进程，显式绑定训练及评测的 `CUDA_VISIBLE_DEVICES`。E01 9 次评测，E02 6 次三头评测；本轮不启动有触发条件或未接线的后续名额。队列支持现有断点续训、完整回执跳过和失败保留，配置记录实际 Git SHA。

在 Windows CPU 环境独立检出远端 `main@3e973c7b26438f50b5fb0ed4d88e75eb3e3637a5` 并与候选工作目录逐文件比较后，只迁移 V3 的 19 个修改文件和 33 个新增源码/文档/测试文件；被复制的 `.git` 指向不存在的旧电脑 worktree，未用于提交。2026-12-21 本地验证：V3 unittest 244 项通过（含新增 1 项重叠采样和 3 项队列测试）；视觉模块独立脚本 38/38 通过；E01/E02 V3 训练入口自检与协议登记检查均通过。队列测试模拟已完成权重/回执与断点，不涉及真实训练。

仍待验证：实际 CUDA/AMP、真实 nuScenes 数据及 50 轮完整流程；续训保存模型、优化器、调度器、AMP 和主进程 RNG，但不保存 DataLoader worker 的随机状态，不能保证中断前后增强序列逐位一致；真实配对、残余、深度和成本报表及后续条件实验仍须依赖实际证据和接线。服务器其他未使用本项目单卡锁的调度器需继续避开 GPU 0。无真实 GPU 成绩。服务器命令见 [V3_RUNBOOK.md](V3_RUNBOOK.md) §5.1。

## 8. 首次服务器启动故障与修复（2026-12-21）

用户回传 `main@8661b2a02dc58d529f99d13b39c8a454e0fd5c79` 的 `runs/v3_stage1_20261221/queue.log`。12:17 启动时物理 GPU 0 仅占 4 MiB、无计算进程，NCCL 单 rank 初始化成功，12:18 E01 因 `huggingface_hub.errors.LocalEntryNotFoundError` 缺少 `timm/vit_large_patch14_reg4_dinov2.lvd142m` 预训练缓存退出，未进入训练更新。用户随后按原 timm 调用在 CPU 成功准备权重，输出 `DINOv2 loaded: 1024`。

队列现在绑定路径配置中的 `HF_HOME`、`HF_HUB_CACHE`，并在训练目录创建前检查本地作者权重。独立复检还通过生成的 E01/E02 配置复现了后续阻断：旧 `training_layout` 会改写有效配置中的 `distributed.launcher`，使 V3 配置哈希在 `CheckpointLifecycle` 构造时不一致。四个融合训练入口现使用完整协议调用共同布局函数，V3 仅校验哈希、world、batch，旧协议保留原适配逻辑。新增集成回归覆盖 E01/E02 单卡及双卡布局、错误布局、固定批量探针及检查点身份；队列新增离线缓存命中/缺失回归。重试用新运行根目录，保留第一次失败的输出和日志。下一次真实训练/评测状态待用户服务器回执。

## 9. 后续条件方法与接续队列（2026-12-21 至 2026-12-23）

用户明确要求补齐 V3 的 13 个剩余条件方法、永久前视训练和后续队列，接续已运行的 E01/E02，固定物理 GPU 0。新增 `host_conditions.py`、`condition_data.py`、`data_wiring.py` 接入真实编码/解码、逐视角与原点采样路径，按照锁定的 H/R3 结构保留实际宿主。所有新增条件及永久前视任务在正式 50 轮前由同一协议的独立 GPU 探针检查 3 次成功更新与有限普通验证损失。旧代码快照和已有运行目录由原队列持有。

接续控制器读取真实完成与评测回执，而后按 V3 阈值调度 E03–E08、C01–C03、V01–V02，关闭未触发名额。用户明确确认 F05a-G 至少两次固定批深检余弦为负；未明确的可见碎裂与组合细节见 [V3 运行说明 §5.2](V3_RUNBOOK.md#52-v3-后续名额接续)。新增真实原点残余重放、同场景同点配对、13 项真实压力评测入口及配对计时，形成最终报告的数据来源。

独立源码复检发现并修复了 C0 的实际逆映射边界和原点分片票数、普通验证中恢复头的选择、F04b 跨块选择的最后有效相机、F05a 深检辅助损失、重放权重身份、E02 重启身份、首对照容量匹配和锁定候选重启重复 TTA10 等问题。实际 DITR 原始 GridSample、RandomScale、RandomFlip 的 CPU 合成抽查覆盖 4,001 原始点及 0.9/1.0/1.1 三种尺度。`python -B -m unittest discover -s tests -p 'test_v3*.py' -q` 在本机通过 278 项；协议登记自检确认 19 个模型身份及 13 个正式名额。修复锁定候选重启重复 TTA10 后接续队列 9 项回归再通过。真实 CUDA 训练、真实评测与实际结果仍待服务器接续，以上结论仅覆盖源码、局部上游 CPU 兼容和合成回归。
