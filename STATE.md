# STATE

更新: 2026-12-10 · 覆盖式重写，不要追加

## 现在能跑
- **本机 python**：`C:\Users\zhaizexin\AppData\Local\Programs\Python\Python311\python`（3.11.9，torch 2.15.0+cpu，已装 pytest）
- **测试基线**：`python -m pytest -q` → 284 collected → **269 passed / 14 skipped / 1 failed**（481s，2026-12-10 实测）
  - 唯一失败 `test_phase4_execution.py::test_semantic_intervention_only_modifies_target_neighborhood`：`ModuleNotFoundError: No module named 'cv2'`（环境缺 OpenCV，非代码回归）
- **清单自检**：`python scripts/check_manifest.py --decl-only` → `declared=33`（X01=2 stage，X02=31 stage），退出码 0
- **golden 快照**：`tests/golden/*.txt` 7 个 plan 已生成（phase4 系列 10076 行完整 job 统计；proposal/screen 类为计数+分组摘要）
- **服务器**：未验证。唯一入口 `python -m pointcloud_lab.campaign --paths configs/paths.local.json --out runs/<run_id> --plan configs/training/<plan>.json`

## 什么坏了
1. `EXPERIMENTS.yaml` 两条 `cmd` 仍是 TODO → `check_manifest.py` 完整模式会报 `unverified_cmd=2` 并退出 1。**必须由用户填核实过的命令。**
2. 缺 `cv2` → 1 项测试失败（环境问题；装 opencv-python 可消除，未装）。
3. **本机 PowerShell 被策略拦截**（`powershell.exe` 在 Git Bash 里也是 `Permission denied` rc=126）。已放弃 pwsh 通道，改用 Git Bash：profile 里停用 `pwsh-sandbox`/`tool-pwsh`、启用 `bash-sandbox`/`tool-bash`，并把 `D:\soft\git\Git\bin` 加入用户 PATH。**已验证生效。**
4. `docs/` 里 3 份过期手册（CAMPAIGN/RESOURCE_EXPERIMENT/TRAINING_RUNBOOK）尚未迁移到 `docs/archive/`；HANDOFF 391 行尚未归档为 `handoff_log.md`。

## 下一步 3 件事
1. 用户填 `EXPERIMENTS.yaml` 的 2 条 `cmd` → 跑完整 `check_manifest.py` 拿到五个数。
2. 文档/证据瘦身（S5）：过期手册 → `docs/archive/`；HANDOFF → `archive/handoff_log.md`；`server_uploads` 每 run 只留最新快照。
3. 代码结构改造（S6）：先方法注册表合一，再编排合一（验收 = 7 个 golden 快照逐项 diff=0）。

## 上次验证
- `python -m pytest -q` → `1 failed, 269 passed, 14 skipped, 226 subtests passed in 481.34s`
- `python scripts/check_manifest.py --decl-only` → `declared=33`，`[exit=0]`
- `git status -sb` → `## main...origin/main`，2 modified + 5 untracked（提交前）
