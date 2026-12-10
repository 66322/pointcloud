# STATUS — 重构进度与当前状态

更新: 2026-12-10 · 覆盖式重写，不要追加

## 重构进度（八阶段）

| 阶段 | 状态 | 说明 |
|---|---|---|
| 一 现状冻结与盘点 | ✅ | 791 文件（排除缓存）；`pointcloud_lab` 91 模块 / 22,610 行；docs 89、configs 43、records 493、tests 51；无 CLAUDE.md/GEMINI.md/.cursorrules |
| 二 规则、命名与目标结构 | ✅ 规则与入口 | AGENTS.md 按计划 §13.3 重写；入口收敛为 `docs/STATUS.md` + `docs/EXPERIMENTS.md`；`docs/EXPERIMENTS.md` 由 registry 权威导出 249 项实验（含研究线→目标目录迁移草案）。目录本身随迁移逐步建立，不预建空目录 |
| 三 论文复现迁移 | ✅ | `docs/REPRODUCTION.md` 总表 + `reproduction/ditr/README.md`、`reproduction/ptv3/README.md`。只登记已实际发生的复现：DITR 作者权重复评 82.48%（独立训练未做）、PTv3 作者权重 80.31% + 自训 50 轮（十 TTA 终评待回执）。作者源码/权重不搬运，仅固定版本引用 |
| 四 科研实验独立化 | ✅ 13 个实验目录 | 全部有实现的 B 组都已落到 `experiments/<area>/<experiment>/`：instance_size / visual_pooling / correspondence_and_occlusion / geometry_and_propagation / upsampling_and_visual_quality / structure_and_interaction / quality_conflict_and_missing（含 isolated_injection）/ temporal_memory / visible_to_blind / visual_restoration / unimodal_transfer_and_deployment / aggregation_and_objectives / backbone_comparison。每个目录 = README（为什么/问题/对照/实现/代码分工/运行/结果/限制）+ 代码 + 迁移守卫。**B11/B26/B29 无实现；B36 组合行；B28 仅配置** |
| 五 执行层简化 | 🔄 取证完成，1 项已执行 | 12 个候选机制按真实 import 图/测试/文档/回执取证，结论见 [`docs/EXECUTION_LAYER.md`](EXECUTION_LAYER.md)。已删：`select_tokens.py`（24 行，全库零引用）。**保留**：`campaign`（唯一入口）、`phase4_campaign`、`queue_resources`（GPU 互斥）、`artifact_cleanup`、`diagnostic_campaign`、`proposal_queue`、`unified_runner`、`pidfd_compat`。**待用户拍板**：编排合并 A/B、运维 CLI（`maintenance_defer`/`preflight`/`receipt_index`）去留 |
| 六 历史资产与文档整理 | ⬜ | 新旧名称映射、实验总表、复现总表、研究规划 |
| 七 清理与端到端验证 | ⬜ | 按实际调用关系删无用代码；代表性数值验证 |
| 八 本地验收与部署准备 | ⬜ | 交用户审核后再决定上传 |

## 现在能跑（均为本机实测）

- **python**：`C:\Users\zhaizexin\AppData\Local\Programs\Python\Python311\python`（3.11.9，torch 2.15.0+cpu，pytest）；bundled python 另装有 PyYAML 6.0.4
- **测试基线（必须带线程上限，否则 spawn worker 会 OpenBLAS OOM 假失败）**：
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q`
  → **342 passed, 14 skipped, 0 failed, 226 subtests, 155.12s**（2026-12-10 18:16，含 72 项迁移与契约守卫）
- **任务清单对账**：`python scripts/check_manifest.py` → `declared=33 present=0 completed=0 missing=33 unverified_cmd=2`（本机无 `runs/`）
- **批量执行**：`python scripts/run_all.py` → 未核实 `cmd` 一律 `SKIP`，`exit=0`
- **golden 快照**：`tests/golden/*.txt` 7 个 plan（重构前后等价性基准）
- **服务器**：未验证。唯一入口 `python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> --plan configs/training/<plan>.json`

## 什么坏了 / 待处理

1. **两套 ID 宇宙（本轮对账结论）**：`experiment_registry` 是**设计/配置登记表**（249 项，仅 4 项带 `record` 链接，3 项标「训练与评测完成」）；服务器回执记录的是**另一套实验 ID**（22 个实验 / 412 个 job），其中 **14 个不在 registry**。详见 [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) 第五节。迁移命名必须同时映射两套 ID。
2. `EXPERIMENTS.yaml` 两条 `cmd` 仍是 TODO —— 只能由用户填"本地跑通过一次"的命令。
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
