# STATUS — 重构进度与当前状态

更新: 2026-12-10 · 覆盖式重写，不要追加

## 重构进度（八阶段）

| 阶段 | 状态 | 说明 |
|---|---|---|
| 一 现状冻结与盘点 | ✅ | 791 文件（排除缓存）；`pointcloud_lab` 91 模块 / 22,610 行；docs 89、configs 43、records 493、tests 51；无 CLAUDE.md/GEMINI.md/.cursorrules |
| 二 规则、命名与目标结构 | ✅ 规则与入口 | AGENTS.md 按计划 §13.3 重写；入口收敛为 `docs/STATUS.md` + `docs/EXPERIMENTS.md`；`docs/EXPERIMENTS.md` 由 registry 权威导出 249 项实验（含研究线→目标目录迁移草案）。目录本身随迁移逐步建立，不预建空目录 |
| 三 论文复现迁移 | ✅ | `docs/REPRODUCTION.md` 总表 + `reproduction/ditr/README.md`、`reproduction/ptv3/README.md`。只登记已实际发生的复现：DITR 作者权重复评 82.48%（独立训练未做）、PTv3 作者权重 80.31% + 自训 50 轮 + 十 TTA 终评 80.62%。作者源码/权重不搬运，仅固定版本引用 |
| 四 科研实验独立化 | 🔄 第二轮进行中（四态区分） | **状态**：①机制代码已迁移 ②mock 链路已验证 ③真实训练/评测代码已实现 ④服务器实际运行已验证。
当前 **①②③**：`invalid_visual_feature_isolation`（F0 视觉有效性隔离）、`training/lidar_only_deployment`（P1 纯点局部结构残差，含 b9_fresh_lidar 对照）。
其余 18 个目录 = **①②**（upstream 分支仍是占位，不得称为正式可运行）。
下一步：按 F0/P1 模板逐个迁移其余实验真实训练代码，并补 AnchorUp / PMM / camera_layout / T1 / R03/R04 / Visual Placebo / 逐场景诊断 / 中间轮次评测 / 官方 PTv3 执行代码。未接线机制目录：`point/local_geometry_encoding`、`robustness/evidence_under_quality_conflict`、`architecture/backbone_comparison`、`analysis/instance_size`。**B11/B26/B29 无实现；B36 组合行；B28 仅配置** |
当前：`invalid_visual_feature_isolation`（F0）= **①②③**（真实 nuScenes+DITR 训练/评测/续训已实现，服务器运行未验证）；其余 19 个目录 = **①②**（只有 mock 链路，`train.py` 的 upstream 分支仍是占位），**不得再称为正式可运行**。下一步按 F0 为参考逐个迁移真实训练代码。未接线机制目录：`point/local_geometry_encoding`、`robustness/evidence_under_quality_conflict`、`architecture/backbone_comparison`、`analysis/instance_size`。**B11/B26/B29 无实现；B36 组合行；B28 仅配置** |
| 五 执行层简化 | ✅ 两半均完成 | 前半：`campaign.py`/`phase4_campaign.py` 不再解析方法内部结构 —— 4 处前缀分支 + 2 张方法白名单迁入数据表 `pointcloud_lab/method_facts.py`，`--preview` 对 4 个计划与改动前逐字一致。后半：去掉 `medium` 训练对 `screen` 评测的执行依赖（计划里 medium 方法是预先声明、不按 screen 得分筛选），任务数与 ID 不变、仅依赖清空，golden 受控更新。同时核对 de-bloat 提交 `9c08646`：资格验收/review 链/共享错误暂停/core_pool 在 HEAD 本就不存在，仅上述依赖一项仍有效 |
| 六 历史资产与文档整理 | ✅ | **`docs/RESEARCH_PLAN.md` 新建**（主线、9 条研究线现状、已确认 vs 未验证、下一步 5 项）。`docs/EXPERIMENTS.md` 新增**第六节：22 个回执 ID → 研究线 → 实验目录映射**（完成 328 / 阻塞 78 / 失败 6 个 job），补上"两套 ID 宇宙"的桥（债 D4 部分解除）。归档 7 个被取代文档到 `docs/archive/`（EXPERIMENT_MASTER / EXPERIMENT_MATRIX / NEXT_PHASE_EXECUTION_PLAN / CODE_COVERAGE_AUDIT / CODE_IMPLEMENTATION_ROADMAP / RECORD_TEMPLATE / GITHUB_SYNC），docs 根 21→14 个 md，全部链接复查 `broken_links: 0` |
| 七 清理与端到端验证 | ✅ | 迁移守卫仍在（18 个文件）；端到端 `unified_runner --mode mock_ditr_e2e` 11/12 通过（`b21_ema_memory` 协议显式阻断）。第二轮新增：19 个实验目录冷启动烟测 19/19 通过；全量测试 408 passed / 14 skipped / 0 failed |
| 八 本地验收 | 🔄 待用户审核 | [`docs/ACCEPTANCE.md`](ACCEPTANCE.md) 已给出：等价性账本、端到端证据、未验证清单、**生产切换建议（建议不切换）**。等用户审核后决定是否上传/切服务器 |

## 现在能跑（均为本机实测）

- **python**：`C:\Users\zhaizexin\AppData\Local\Programs\Python\Python311\python`（3.11.9，torch 2.15.0+cpu，pytest）；bundled python 另装有 PyYAML 6.0.4
- **测试基线（必须带线程上限，否则 spawn worker 会 OpenBLAS OOM 假失败）**：
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q`
  → **352 passed, 14 skipped, 0 failed, 226 subtests, 120.62s**（2026-12-10 18:35，含 82 项迁移契约守卫 + 计划展开锁定）
- **golden 快照**：`tests/golden/expansion_ids.json` 7 个计划 / 1080 个任务（编排等价性基准）
- **第一个真正独立的实验（第二轮）**：`experiments/invalid_visual_feature_isolation/`（F0 无效视觉特征隔离）
  - 自有 `model.py` / `control.py` / `backends.py` / `configs/f0_6ep.json` / `train.py` / `evaluate.py` / `run.sh`，**不经过 `pointcloud_lab` 注册表与套件**
  - 实测：`train.py --backend mock --steps 2` → loss 2.991595 → 2.929698，34 参数更新，产出 `checkpoint.pth` + `receipt.json`；`evaluate.py` → 16 类 mIoU/mAcc/OA
  - 机制影响实测：固定种子只换处理，`plain` 2.991595 ≠ `valid_isolated` 2.956359
  - 验收：`pytest tests/test_f0_experiment_entry.py` → **4 passed**
- **服务器**：未验证。唯一入口 `python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> --plan configs/training/<plan>.json`

## 什么坏了 / 待处理

1. **两套 ID 宇宙（本轮对账结论）**：`experiment_registry` 是**设计/配置登记表**（249 项，仅 4 项带 `record` 链接，3 项标「训练与评测完成」）；服务器回执记录的是**另一套实验 ID**（22 个实验 / 412 个 job），其中 **14 个不在 registry**。详见 [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) 第五节。迁移命名必须同时映射两套 ID。
2. 本机 PowerShell 被策略拦截（rc=126），已改走 Git Bash（profile 层面），不影响项目代码。
3. `opencv` 原未在任何 requirements 声明（4 处数据管道惰性调用），已补声明；**服务器是否有 cv2 未核实**。
4. `events` 中 5 处旧链接仍指向已归档手册（位于历史日志），按"历史不改写"保留。
5. 计划 §11 点名的 `review_handoff.py` / `review_chain.py` / `continuous_campaign.py` / `research_window.py` / `resource_audit.py` / `dispatch_priority.py` / `core_pool.py` **不在本克隆**（在 codex 分支），本树只需审查 `maintenance.py`、`maintenance_defer.py`、`receipt_index.py`、`phase4_campaign.py`、`campaign.py`。

## 下一步 3 件事

1. **阶段四**：迁第一批实验目录（建议先点云几何 B6–B7 或跨模态对应 B12–B14，二者直接对照最多），产出 `experiments/<area>/<experiment>/` + 中文 README。
2. **交叉核对**：registry 登记 249 项中仅 3 项标"训练与评测完成"，需与 `records/server_uploads` 实际回执核对，避免把"配置完成"误当"实验完成"。
3. **阶段五准备**：对 `campaign` / `phase4_campaign` / `maintenance` / `receipt_index` 按真实调用关系列出"保留 / 简化 / 归档 / 删除"，不按行数判断。

## 本次重构的硬约束

- 只在本克隆写；codex / Claude 工作区只读。
- 本地分阶段 commit，**不 push、不合 main、不动服务器活动队列与权重**。
- 历史 `run_id`、回执、权重路径、冻结代码不改；已确认协议不静默变更。

- **"T1 适应 / 区域融合 / 自主网络"核对结论（第二轮，2026-12-11）**：
  - **T1 适应**（`REDESIGN-T1-ADAPTATION`，方法 `p_imgdepth` / `p_reject`）：**HEAD 已实现**。
    `pointcloud_lab/proposal_model.py` 已含 `IMAGE_DEPTH`、`QUALITY_GATES`、`image_statistics`
    与 `p_reject` 分支；`training_protocol.py` 也已有对应协议校验。**无需迁移**。
  - **区域融合**（`CORE-REGION-FUSION`）：**已迁成独立实验** `experiments/fusion/regional_visual_fusion/`
    （四臂等容量：point / semantic / mean / affinity）。
  - **自主网络**：HEAD 已有 `pointcloud_lab/autonomous.py`（369 行）与 13 个 `AUTONOMOUS_*` 方法注册；
    分支额外加了 `camera_layout.py`（179 行投影/有限性检查）与 `autonomous.py` 的 `missing_visual_loss`
    （PMM：在学生 RGB 缺失的点上预测 detach 的完整输入 DINO 目标）。**均未迁**：它们绑定
    `phase4_methods` 的全局方法注册表（正是要淘汰的机制），且需要真实相机数据与服务器环境才能验证。
  - **R03/R04 研究方法**（independent gate、factored gate、observation state、range context、
    RGB detail、token template、metric offset、covariance offset、calibration 扩展；对应
    `configs/training/r03_*.json` / `r04_*.json`）：**未迁**。同样只经 proposal 方法框架执行、
    需服务器数据；若要保留应重建为独立实验，而不是把全局方法表搬回来。
- **两个分支的独有内容核对（第二轮，2026-12-11）**：逐项判定"迁 / 不迁 / 已等价"。已迁：F0、M1、D1、P1、F2
  （implementation 分支 `redesign.py`）、语义槽与 SPCD（mechanisms 分支 `local_slots.py`/`subpatch.py`）、
  VINO 在线残差（implementation 分支 `vino_fusion.py`）。**不迁但已记录常量与原因**：
  - `anchorup.py`（官方 AnchorUp）：需固定作者仓库 commit + 权重 sha256 + 隔离 `src` 包，本机无法验证；
    常量已写入 `experiments/image/feature_upsampling/README.md`，并注明本地 `anyup_linear` 只是近似实现
  - `official_ptv3.py` / `official_ptv3_identity.py`（官方 PTv3 复现运行器与单 TTA 再评测）：需固定 Pointcept
    源码、GPU 与权重；其**强制校验常量**（batch 12 / epoch 50 / seed 28024989 / 10 TTA / 6019 帧 /
    46,159,312 参数 / 28,130 训练帧）与两个权重的完整 sha256 已补进 `reproduction/ptv3/README.md`
  - `evaluate.py` 的 `--scene-confusions` / `--checkpoint-epoch` / `--visual-placebo`（逐场景混淆导出、
    中间快照评测、视觉安慰剂条件）：与分支独有的方法注册表耦合，且需要真实数据才能验证，未合并
  - `autonomous.py` 增量、`camera_layout.py`、`visual_risk_registry.py`、`scene_metrics.py`：属自主/风控线，
    与当前主线实验无直接依赖，未合并
  - 管理框架类（`workspace_audit.py`、`core_catalog.py`、`dispatch_priority.py`、`continuous_campaign.py`、
    review/qualification 系列）：**按审查意见明确不合并**
- **分支执行改造核对（第二轮，2026-12-10）**：`9c08646`（"Run experiments directly and separate scientific
  controls from dependencies"）中仍有意义的部分逐项核对结果：
  - 资格验收（`qualification.py`、`--qualification-frame`、`scripts/qualify_december_recovery.py`）：**HEAD 已无**
  - review 链（`review_handoff.py` / `review_first_update.py` / `review_controls` 依赖）：**HEAD 已无**
  - 共享运行时错误暂停（`pause_shared_errors` / `shared_runtime_failure` / `sparse_tuner_failure`）：**HEAD 已无**
  - `core_pool.py` 简化：**HEAD 无该文件**
  - **`medium` 训练不再依赖 `screen` 评测**：本轮已应用（`campaign.make_jobs`）。依据是计划里中等预算方法
    为预先声明、不按 screen 得分筛选，因此科学对照不构成执行依赖。验证：三个含 medium 的计划
    任务数不变（40/50/56），仅 medium 训练依赖由 `[screen_*_clean]` 变为空。
  - VINO 在线微调（`4a32aff`：`vino_fusion.py` 188 行 + `scripts/vino_online.py` + `test_vino_online.py`）：
    **尚未迁移**。它需要真实 VINO 权重与 GPU 才能验证；其中 `OnlineVisualResidual` 是一个自足模块
    （冻结编码器 + 零初始化投影 + grid_sample），可作为独立实验在 mock 上验证链路，权重加载留在服务器。
- **执行层不再解析方法内部结构（第二轮，2026-12-10）**：`campaign.py` / `phase4_campaign.py` 原先有
  4 处按方法名前缀写的分支（`b8_cross_` 别名、`b18_/b19_` 追加对照、`b1_diveup_` 需 NATTEN、
  `b21_/b22_` 需样本路径）与 2 张方法白名单（可复用 / 历史兼容），现已全部迁入数据表
  `pointcloud_lab/method_facts.py`；执行代码只查表，不再含方法名分支。
  验证：`--preview` 对 4 个计划（含 1080 任务的 phase4_b1_b25_suite）与改动前**逐字一致**（仅 traceback 行号变化）；
  `pytest tests/test_execution_layer_method_facts.py` 3 项通过。
