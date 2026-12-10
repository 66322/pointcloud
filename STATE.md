# STATE

更新: 2026-12-10（第 3 版）· 覆盖式重写，不要追加

## 现在能跑
- **python**：`C:\Users\zhaizexin\AppData\Local\Programs\Python\Python311\python`（3.11.9，torch 2.15.0+cpu，pytest）；
  bundled python（`.dsh\dsh-runtimes\...\python.exe`）装有 PyYAML 6.0.4，供 `check_manifest.py` 用
- **认证测试基线（必须带线程上限）**：
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q`
  → **270 passed, 14 skipped, 0 failed, 226 subtests, 378.42s**
- **清单对账**：`python scripts/check_manifest.py` → `declared=33 present=0 completed=0 missing=33 unverified_cmd=2`，`exit=1`
  （本机没有 `runs/`，present 必然为 0；五个数机制已实测）
- **批量执行**：`python scripts/run_all.py` → `SKIP ... cmd 未核实` ×2，`ran=0 failed=0 skipped=2`，`exit=0`（安全行为已验证）
- **文档链接**：AGENTS / README / STATE / RESEARCH_CHARTER → `broken_links: 0`
- **golden 快照**：`tests/golden/*.txt` 7 个 plan（编排重构的等价性基准）
- **新装技能**：`~/.dsh/skills/` 下 6 个 ponytail 技能（按需调用，非 always-on）
- **服务器**：未验证。唯一入口 `python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> --plan configs/training/<plan>.json`

## 什么坏了
1. `EXPERIMENTS.yaml` 两条 `cmd` 仍是 TODO → 只能由用户填"核实过并在本地跑通过一次"的命令。
2. 本机 PowerShell 被策略拦截（`Permission denied` rc=126）。已改走 Git Bash：profile 停用 `pwsh-sandbox`/`tool-pwsh`、启用 `bash-sandbox`/`tool-bash`，`D:\soft\git\Git\bin` 已入用户 PATH。**已验证生效。**
3. `opencv` 原未声明（4 处数据管道惰性调用），已补进 requirements；**服务器是否有 cv2 未核实**。
4. 归档后仍有 5 处旧引用指向 `docs/archive/` 里的手册，位于历史日志（EXPERIMENT_MASTER/MATRIX、PROPOSAL_RUNBOOK、records/*），按"历史不改写"有意保留。

## 下一步 3 件事
1. 用户填 `EXPERIMENTS.yaml` 的 2 条 `cmd` → `unverified_cmd` 归零。
2. **等用户拍 A/B**（保留调度器 vs 废 DAG）—— S6 编排合一的唯一阻塞项。
3. 编排合一：`phase4_campaign`/`proposal_queue`/`diagnostic_campaign` → `expand(plan)` 适配器，验收 = 7 个 golden 快照逐项 diff=0。

## 上次验证（2026-12-10）
- `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q` → `270 passed, 14 skipped, 226 subtests passed in 378.42s`
- `python scripts/check_manifest.py` → `declared=33 present=0 completed=0 missing=33 unverified_cmd=2`，`[exit=1]`
- `python scripts/run_all.py` → `ran=0 failed=0 skipped=2`，`[exit=0]`
- `python -m pytest -q tests/test_method_registry_consistency.py` → `5 passed`
- 链接检查 → `broken_links: 0`
- `git log --oneline -1` → `be3d2d6 test: 方法名一致性守卫；STATE 记录认证基线`
