# 执行层审查（阶段五）

> 2026-12-10。**只记录取证与决策，不新增机制。** 依据：真实 import 图 + 测试引用 + 配置/文档引用 + 回执侧实际使用。
> 判定口径：能否被真实调用链到达 > 是否被文档提及 > 行数。**行数不是删除理由。**

## 一、候选机制与取证

| 模块 | 行数 | 生产 import | 测试引用 | 配置/文档引用 | 实际角色 |
|---|---:|---:|---:|---:|---|
| `campaign.py` | 752 | 34 | 14 | 19 | **唯一对外入口**（`python -m pointcloud_lab.campaign`），计划展开 + 派发 + 锁 + 续跑 |
| `phase4_campaign.py` | 871 | 18 | 14 | 7 | Phase4/5 计划构造与逐阶段执行，被 campaign/maintenance/phase4_audit/receipt_index 依赖 |
| `maintenance.py` | 345 | 9 | 3 | 6 | 维护暂停/恢复派发（被 campaign/eval_study/queue_resources 依赖） |
| `maintenance_defer.py` | 133 | **0** | 1 | 3 | 薄封装 CLI（`-m pointcloud_lab.maintenance_defer --run`），仅运行手册与自身测试使用 |
| `receipt_index.py` | 624 | **0** | 3 | 4 | 只读索引生成器（`-m pointcloud_lab.receipt_index`），从登记+回执生成对照表 |
| `queue_resources.py` | 517 | 10 | 4 | 1 | GPU 互斥与队列资源（**必须保留**，计划要求保留 GPU 互斥） |
| `artifact_cleanup.py` | 529 | 5 | 3 | 2 | 大产物清理与保留策略（被 phase4_campaign/export_record 依赖） |
| `diagnostic_campaign.py` | 282 | 3 | 1 | 3 | 诊断任务构造，由 phase4_campaign 派发 |
| `proposal_queue.py` | 208 | 4 | 2 | 0 | proposal 协议任务构造，由 campaign/phase4_campaign 使用 |
| `unified_runner.py` | 680 | 10 | 9 | 4 | 方法级本地验证（mock DITR CPU 集成测试）——147 条 registry 状态"本地模拟集成测试通过"的来源 |
| `pidfd_compat.py` | 249 | 0 | 0 | 2 | 进程收养兼容层，运行手册直接调用（`-m pointcloud_lab.pidfd_compat`） |
| `preflight.py` | 65 | 0 | 0 | 1 | 训练前检查，由 `scripts/run_stage1.sh` 调用 |

**本树无零引用死代码，除已删除的 1 个**：`select_tokens.py`（24 行，全库零引用，2026-12-10 删除）。

计划 §11 点名的 `review_handoff.py` / `review_chain.py` / `continuous_campaign.py` /
`research_window.py` / `resource_audit.py` / `dispatch_priority.py` / `core_pool.py`
**不在本克隆**（属 codex 分支），本树不涉及。

## 二、决策

| 对象 | 决策 | 理由 / 前置条件 |
|---|---|---|
| `campaign.py` | **保留为唯一入口** | 与 AGENTS「单一入口」一致；不新增第二套执行器 |
| `phase4_campaign.py` | **保留**（不拆分线路） | 18 个生产依赖 + 14 个测试；拆分收益不及风险，且需服务器验证 |
| `queue_resources.py` | **保留** | 计划明确要求保留 GPU 互斥（§9.6） |
| `artifact_cleanup.py` | **保留** | 大产物与保留策略是科研资产保护的一部分（§10.1） |
| `diagnostic_campaign.py` / `proposal_queue.py` | **保留** | 是 `campaign` 的任务构造器，不是并行入口 |
| `unified_runner.py` | **保留** | 提供真实的本地方法验证能力；registry 里 147 条"本地模拟通过"依赖它 |
| `pidfd_compat.py` | **保留** | 后台任务与终端隔离（§9.6），运行手册在用 |
| `maintenance_defer.py` | ⏳ **待用户确认后删除** | 删除即取消"授权维护暂停"这一运维能力；当前服务器是否需要该能力未知，**不擅自删** |
| `preflight.py` | ⏳ **待用户确认** | 属计划 §11「独立训练资格验收」的候选；但它被 `scripts/run_stage1.sh` 实际调用 |
| `receipt_index.py` | ⏳ **待用户确认** | 只读审计工具，无生产依赖；属计划 §11「多套实验状态记录」。删它等于放弃"从回执反查实验身份"的能力 |

## 三、编排合并（已定：B 方案，2026-12-10 用户拍板）

**结论：B 的架构在本仓库其实已经存在，本轮只补齐验收判据与文档，不改执行逻辑。**

| 事实 | 证据 |
|---|---|
| 展开已是纯适配器 | `phase4_campaign.expand(suite, root, output) -> (named_nodes, jobs, pending)`、`proposal_queue.schedule(plan, output) -> (protocols, jobs)`、`campaign.make_jobs(plan, output) -> jobs` |
| 执行只有一处 | `phase4_campaign.py:857` 调用 `campaign.execute_queue(...)`；锁/复用/续跑/进程收养都在 `campaign` |
| 扁平形态可用 | `phase5_heterogeneous_suite` 展开出 **7 个任务、全部零依赖** |
| 任务 ID 集合已锁 | `tests/golden/expansion_ids.json`（7 个计划 / 1080 个任务）+ `tests/test_plan_expansion_ids.py`（10 项断言） |

**新计划的写法**：`stages[*].deps = []`，即"无 DAG、任何空闲 GPU 直接领取"。既有 DAG 计划保持不变（ID 集合锁定，diff 必须为 0）。

**验收命令**（改动编排后必须跑）：
```bash
python -m pytest -q tests/test_plan_expansion_ids.py
```

原 7 个无人消费的文本快照（277 KB）已删除，替换为可读的 `expansion_ids.json`（121 KB，含每个任务的 ID/依赖/kind）。

## 四、需要用户拍板的剩余事项

~~编排 A/B~~ → **已定 B**（见上）。
~~运维 CLI~~ → **都保留**（用户 2026-12-10 决定：`maintenance_defer` / `preflight` / `receipt_index` 均不删）。

## 五、本轮已执行的删除

| 文件 | 行数 | 证据 |
|---|---:|---|
| `pointcloud_lab/select_tokens.py` | 24 | 全库零 import、零测试、零文档、零脚本引用；功能可由 `common.select_infos` 直接替代 |
| `tests/golden/*.txt`（7 个） | 10,184 行 / 277 KB | 无任何测试或脚本消费，且生成命令未记录；已由 `expansion_ids.json` 取代 |
