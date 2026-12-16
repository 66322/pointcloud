# r03 / recovery 归档补丁

| 文件 | 来源 | 说明 |
|---|---|---|
| `claude_uncommitted_97caeb2.patch` | `archive/pre-cleanup-20261216/recovery/claude-local-20261204`（`2b2fb4b`）的 `records/recovery/claude_uncommitted_97caeb2.patch`；SHA-256 `bd262a78e5a89db39cc231f2f6fcc8f2e8440f8a15b83dfa4a7b09f4f7f29716` | 2026-12-04 Claude 本地脏工作区 5 个代码文件的补丁（244 行，相对 `97caeb2`）。其内容已由 `recovery/claude-applied-20261204@1dd9cb9` 恢复，**5 文件已回补进整理后 main**（`pointcloud_lab/{metrics,phase4_methods,proposal_model,training_protocol}.py` + `tests/test_proposal.py`）；r03 的演进版（`p_offset_metric_local`、协方差、标定焦距等）在 r03/redesign 归档标签。 |
| `github_claude-uncommitted-20261209.patch` | 本地 `github_claude/pointcloud`（HEAD `360e7ec`）未提交修改的完整补丁（285 行；SHA-256 `8b071ffa4ee7f16f…`，见 `docs/archive/audits/20261216/backup-manifest/backup_files.tsv`） | 含 5 个代码文件（= 上表，已回补 main）与 `docs/HANDOFF.md` 的 12-09 增量（已归档为 `docs/archive/HANDOFF_20261209_delta.md`）。备份中另有逐文件副本与 `github_claude-pointcloud-20261204.zip`。 |

说明：补丁仅作可审查/可恢复归档；工作区与标签仍保留原始状态。恢复时从本目录或备份 apply，勿直接覆盖整理后 main 的新实现。
