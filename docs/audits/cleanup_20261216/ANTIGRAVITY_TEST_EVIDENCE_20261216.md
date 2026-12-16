# Antigravity 独立复检脱敏测试与静态校验统计明细（2026-12-16）

> **审查对象（固定完整 SHA）**：`6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`（`cleanup-review-20261216` / Draft PR #4）
> **对照基点（清理前 `main`）**：`5e0092fdf52940ffcc8e6f259947505d29c5ddf2`
> **配套主报告**：[ANTIGRAVITY_INDEPENDENT_REVIEW_20261216.md](ANTIGRAVITY_INDEPENDENT_REVIEW_20261216.md)
> **诚实口径声明**：本机现有 Python 环境均未安装 `pytest`，且存在 `PIL` 缺失（Py 3.13.5）及历史遗留 Python 3.9 PEP 604 类型注解不兼容（Py 3.9.23），因此 **`tests/` 套件未达到“全部测试通过”状态**；以下仅如实记录实际已执行项目的通过、失败、错误、跳过与未执行范围，并已清除全部本机用户名/临时路径。

---

## 1. 汇总统计表

| 编号 | 检查 / 测试项 | 执行环境 | 总计 / 发现 | 实际通过 | 逻辑失败 (FAIL) | 环境/依赖错误 (ERROR) | 跳过 (SKIP) | 退出码 | 结论口径 |
|:-:|---|---|---:|---:|---:|---:|---:|:-:|---|
| T1 | `docs/literature/scripts/validate.py`（canonical + B01 + B02 + B03） | Python 3.13.5 | 4 次调用 | **4** | 0 | 0 | 0 | 0 | 全部通过（B02/B03 含既有空命中 `WARNING`） |
| T2 | `docs/literature/scripts/test_validate.py`（隔离副本） | Python 3.13.5 | 15 | **15** | 0 | 0 | 0 | 0 | 全部通过 |
| T3 | `full_training/reproduction/R01..R08/collect.py --self-check` | Python 3.13.5 | 8 | **8** | 0 | 0 | 0 | 0 | 8/8 通过 |
| T4 | 全仓 Python AST 语法解析 + 删除/标签态模块导入检查 | Python 3.13.5 | 452 `.py` | **452** | 0 | 0 | 0 | 0 | 0 语法错 / 0 悬空导入 |
| T5 | 全仓 Markdown 相对链接校验 | Python 3.13.5 | 2,425 链接 | **2,418** | 7 断链 | 0 | 0 | — | 7 处均为已披露历史/外部链接；另人工核出 1 处活链错指（P2-5） |
| T6 | 独立执行 3 份核心 `def test_*` 守卫文件 | Conda `dl` Py 3.9.23 + `torch 2.4.1` + `PIL 11.3.0` | 9 | **9** | 0 | 0 | 0 | 0 | 全部通过（见 §2） |
| T7 | `python -m unittest discover -s tests -p "test_*.py" -v`（环境 A） | Base Py 3.13.5（无 `PIL`、无 `pytest`） | Ran **212** | **179** | **0** | **20** | **13** | **1** | **未全量通过**（20 ERROR 均为环境缺包） |
| T8 | `python -m unittest discover -s tests -p "test_*.py" -v`（环境 B） | Conda `dl` Py 3.9.23 + `torch 2.4.1` + `PIL 11.3.0`（无 `pytest`） | Ran **173** | **142**（注） | **0** | **22** | **9** | **1** | **未全量通过**（22 ERROR 为缺 `pytest` 与 Py 3.9 历史注解不兼容） |
| T9 | 其余 38 份 pytest 风格文件（5 份 `import pytest` + 33 份纯 `def test_*`） | 未运行 | 38 文件 | — | — | — | — | — | 未安装 `pytest`，未运行（不计入通过） |

> 注：环境 B `unittest` 原生汇总输出为 `Ran 173 tests in 132.771s` / `FAILED (errors=22, skipped=9)`；其中 `test_batches_7_8_9` 含 1 项 subTest 级 ERROR，按顶层统计净通过 142 项，逻辑失败 `FAIL = 0`。

---

## 2. `tests/` 文件分类明细（共 84 个 `test_*.py`）

- **`unittest.TestCase` 文件**：43 个（由 `unittest discover` 收集）
- **显式 `import pytest` 文件**：5 个（`test_evaluate_image_resize.py`、`test_f0_fixes.py`、`test_f0_real_experiment.py`、`test_plan_expansion_ids.py`、`test_teacher_relation_pairs.py`）
- **纯 `def test_*`（无 `TestCase`、无 `import pytest`）文件**：36 个（不被 `unittest discover` 自动收集）
  - 其中已独立执行通过的 3 份核心守卫（9/9 通过）：
    - `tests/test_method_registry_consistency.py`（5/5：`test_dispatch_tables_only_reference_known_methods`、`test_each_phase_lists_no_duplicate_names`、`test_native_methods_are_all_allowed_by_the_protocol`、`test_phase4_and_phase5_method_sets_do_not_overlap`、`test_visual_pool_names_match_across_modules`）
    - `tests/test_experiment_entry_args.py`（1/1：`test_every_used_argument_is_registered`）
    - `tests/test_frozen_student_heads.py`（3/3：`test_correction_only_touches_masked_points`、`test_head_parameter_budget_and_identity_at_init`、`test_neighbor_mean_uses_same_frame_radius_and_falls_back_to_self`）
  - 其余 33 份纯 `def test_*` 文件未执行，不宣称通过。

---

## 3. `unittest` 错误与跳过项完整分类（已脱敏）

### 3.1 环境 A（Base Python 3.13.5，无 `PIL`、无 `pytest`）

- **总计**：`Ran 212 tests in 141.906s` → `实际通过 179` / `逻辑失败 0` / `错误 20` / `跳过 13`
- **20 项 ERROR 根因分类**：
  - `ModuleNotFoundError: No module named 'PIL'`：**15 项**
    - 模块导入期 `_FailedTest`（10 项）：`test_competitive`、`test_deep_mechanisms`、`test_diagnostics`、`test_execution_preparation`、`test_independent_next_stage`、`test_phase4_execution`、`test_phase5_behavior`、`test_phase5_heterogeneous`、`test_storage_propagation_review`、`test_view_coverage`
    - 用例运行期导入 `PIL`（5 项）：`test_phase4_external.ExternalArmsTest.test_streamed_weather_scores_match_original_point_predictions`、`test_phase4_retention.RetentionAndLaunchTest.test_reuses_closed_success_without_weights_and_blocks_extra_evaluation`、`test_proposal.ProposalInputs.test_matched_sparse_support_and_missing_strata_in_original_order`、`test_proposal.ProposalInputs.test_nine_class_transfer_counts_out_of_scope_predictions_as_errors`、`test_visual_numeric.VisualNumericPreparationTest.test_stage_is_opt_in_with_one_control_and_paired_commands`
  - `ModuleNotFoundError: No module named 'pytest'`：**5 项**
    - `test_evaluate_image_resize`、`test_f0_fixes`、`test_f0_real_experiment`、`test_plan_expansion_ids`、`test_teacher_relation_pairs`
- **13 项 SKIP 根因分类**：
  - 缺本地缓存的上游源码/Torch/官方权重资源：10 项（`Needs Torch and cached pinned upstream source` 6、`Needs the cached pinned DITR source checkout` 1、`Configured upstream Python sources/Torch required` 1、`Official point resources are optional` 1、`Official S/14 resources are optional` 1）
  - Windows 平台缺少 Linux 系统调用：3 项（`Requires POSIX flock file descriptors` 1、`Linux flock and subreaper required` 1、`kernel pidfd preflight requires Linux` 1）

### 3.2 环境 B（Conda `dl` Python 3.9.23 + `torch 2.4.1+cu118` + `PIL 11.3.0`，无 `pytest`）

- **总计**：`Ran 173 tests in 132.771s` → `净通过 142` / `逻辑失败 0` / `错误 22` / `跳过 9`
- **22 项 ERROR 根因分类**：
  - Python 3.9 不兼容 PEP 604 `X | None`（无 `from __future__ import annotations`，经 `git diff 5e0092f 6ed4e3ef` 确认属 `main@5e0092f` 既有历史遗留）：**17 项**
    - 触发于 `pointcloud_lab/sensor_profile.py:14`（14 项）：`test_batches_7_8_9`（1 subTest）、`test_deep_mechanisms`、`test_eval_study`、`test_execution_preparation`、`test_extrinsic_calibration`、`test_phase4_execution`、`test_phase4_external`、`test_phase4_retention`（1 用例）、`test_phase5_behavior`、`test_phase5_heterogeneous`、`test_proposal`、`test_storage_propagation_review`、`test_view_coverage`、`test_visual_numeric`（1 用例）
    - 触发于 `pointcloud_lab/autonomous.py:24`（3 项）：`test_autonomous`、`test_competitive`、`test_pure_point_execution`
  - `ModuleNotFoundError: No module named 'pytest'`：**5 项**
    - `test_evaluate_image_resize`、`test_f0_fixes`、`test_f0_real_experiment`、`test_plan_expansion_ids`、`test_teacher_relation_pairs`
- **9 项 SKIP 根因分类**：Linux `flock`/`pidfd` 与缺上游缓存源码/权重资源。

---

## 4. 数据与回执全量核验命令摘要

- 原始服务器 JSON 解析（开启 Windows 长路径前缀）：`records/server_uploads/` 下 **590** 份 JSON（574 份 `jobs/*.json` + 16 份汇总/进度文件，含 15 份 `progress.json`）解析成功 **590 / 590**（0 损坏）；去重后 535 项（427 完成 / 101 阻塞 / 4 失败 / 3 复用）。
- 15 份 `progress.json` 的 `source_snapshot.source_git.sha` 祖先核验：
  - `515432451d4eba5c5e5e1a7a4e6df55680294c42`（`phase4_full_20261130_r01`，268 完成项）：`is-ancestor 6ed4e3ef = True`
  - `a08b953cd283a02583550ba5bb57b5c316db39ad`（`continuous_r01_window`，56 完成项）：`is-ancestor 6ed4e3ef = False`
  - `9c08646c5c7102ab59e3ab9d1aca6c65ea59a636`（`redesign_simple_20261210_024032`，103 完成项）：`is-ancestor 6ed4e3ef = False`
