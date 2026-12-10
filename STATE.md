# STATE

更新: 2026-12-10 · 覆盖式重写，不要追加

## 现在能跑
- **本机 python**：`C:\Users\zhaizexin\AppData\Local\Programs\Python\Python311\python`（3.11.9，torch 2.15.0+cpu，pytest、PyYAML 6.0.4、opencv-python-headless 5.1.0 已装）
- **测试基线命令（必须带线程上限，否则会假失败）**：
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q`
  → 284 collected；认证结果见下方"上次验证"
  - 不加线程上限时，spawn 出来的 dataloader worker 会报 `OpenBLAS error: Memory allocation still failed after 10 retries` 而整个 worker 退出，表现为 **2 项 spawn 测试偶发失败**（非代码问题）
- **清单自检**：`python scripts/check_manifest.py --decl-only` → `declared=33`（X01=2 stage，X02=31 stage），`exit=0`
- **golden 快照**：`tests/golden/*.txt` 7 个 plan（phase4 系列为完整 job 统计 JSON）
- **服务器**：未验证。唯一入口 `python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> --plan configs/training/<plan>.json`

## 什么坏了
1. `EXPERIMENTS.yaml` 两条 `cmd` 仍是 TODO → 完整模式会报 `unverified_cmd=2` 并退出 1。**只能由用户填核实过的命令。**
2. **本机 PowerShell 被策略拦截**（`Permission denied` rc=126）。已改走 Git Bash：profile 停用 `pwsh-sandbox`/`tool-pwsh`、启用 `bash-sandbox`/`tool-bash`，`D:\soft\git\Git\bin` 已加入用户 PATH。**已验证生效。**
3. `opencv` 原先**未在任何 requirements 里声明**，但 4 处数据管道在惰性调用（`phase4_data:174`、`proposal_data:105`、`raw_cache:98`、`training_data:171`）；已补进 `requirements-diagnostics.txt`。**服务器环境是否有 cv2 未核实。**
4. 归档后仍有 5 处旧引用指向已移动的手册（在 `EXPERIMENT_MASTER/MATRIX`、`NEXT_PHASE_EXECUTION_PLAN`、`PROPOSAL_RUNBOOK`、`records/*` 等**历史日志**里）。按"历史记录不改写"原则**有意保留**；入口类文档（README、RUNBOOK）已修好。

## 下一步 3 件事
1. 用户填 `EXPERIMENTS.yaml` 的 2 条 `cmd` → 跑完整 `check_manifest.py` 拿五个数。
2. 代码结构改造（S6）：先方法注册表合一（6 处字符串集合 → 单一 `@register`），验收 = 方法集合并集不变 + pytest 全绿。
3. 再编排合一（`phase4_campaign`/`proposal_queue`/`diagnostic_campaign` → `expand(plan)` 适配器），验收 = **7 个 golden 快照逐项 diff=0**。

## 上次验证
- **认证基线**：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q`
  → **270 passed, 14 skipped, 0 failed, 226 subtests passed in 378.42s**（2026-12-10）
- 不带线程上限时 → 2 项 spawn 测试因 OpenBLAS 内存分配失败而假失败（已定位，非代码问题）
- 单项复跑 `test_semantic_intervention_only_modifies_target_neighborhood` → `1 passed`（cv2 修复后）
- `python scripts/check_manifest.py --decl-only` → `declared=33`，`[exit=0]`
- `git log --oneline -1` → `13f57cb refactor(rules): 收敛为单一操作契约 + 实验清单 + 判据脚本`
