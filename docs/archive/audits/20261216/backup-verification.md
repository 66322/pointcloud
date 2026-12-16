# 备份恢复验证日志（2026-12-16）

> 说明：原文件名为 `backup-verification.log`；仓库 `.gitignore` 忽略 `*.log`，为纳入审查分支改为 `.md`，内容为执行记录原文（保留 `/d/大论文/...` 本地路径）。配套清单见 [backup-manifest/](backup-manifest/)。

```text
=== backup verification 2026-12-16T17:24:19+08:00 ===

## 1. Mirror fsck
fsck_exit=0

## 2. All 19 branch SHAs resolvable in restored remote bundle
OK branch codex/claude-research-continuation-r03 b98446ea3ee096bb32d92601c8fea989f3adbb84
OK tag codex/claude-research-continuation-r03
OK branch codex/next-stage-code-dev-r01 bb47f391d0d59e12a7edb88500de66646e0b5a58
OK tag codex/next-stage-code-dev-r01
OK branch codex/redesign-202612-implementation 9c08646c5c7102ab59e3ab9d1aca6c65ea59a636
OK tag codex/redesign-202612-implementation
OK branch codex/redesign-202612-mechanisms 0c2fc36db252a4edf40fca1932ee93b61bbe9565
OK tag codex/redesign-202612-mechanisms
OK branch codex/research-model-dev-r02 a08b953cd283a02583550ba5bb57b5c316db39ad
OK tag codex/research-model-dev-r02
OK branch codex20261213 d0b0c092b6af996beab51f22cfff232c5c41eba5
OK tag codex20261213
OK branch deepseek/full-training e0406ca9b578c82aec59b0dd980eae8791e4d161
OK tag deepseek/full-training
OK branch deepseek/refactor a4a3a11edc051c700285addaa6ba6b68d5711743
OK tag deepseek/refactor
OK branch gemini 4fa9a01b138b2fff53a3cea258d57dbdd1db4ac1
OK tag gemini
OK branch main 5e0092fdf52940ffcc8e6f259947505d29c5ddf2
OK tag main
OK branch recovery/claude-applied-20261204 1dd9cb9445a9dc3f0fac7113ec22a8649e78a7bf
OK tag recovery/claude-applied-20261204
OK branch recovery/claude-local-20261204 2b2fb4b34c961199c36eef385c699444f901db3f
OK tag recovery/claude-local-20261204
OK branch survey/autonomous-baseline-202612 03e8cb03712d198f4cdb6206b3705735f39a4227
OK tag survey/autonomous-baseline-202612
OK branch survey/deep-fusion-efficiency-202612 b94398da3a2eb7a38e8ba2b9caabeee85f9b2bfa
OK tag survey/deep-fusion-efficiency-202612
OK branch survey/eval-rules-revision-202612 4ca7b596619cb52e895320182d09b350bf6c828b
OK tag survey/eval-rules-revision-202612
OK branch survey/four-track-fusion-202612 c8ce0ec6584b5dd2fae168f60fecb2a665d52b9e
OK tag survey/four-track-fusion-202612
OK branch survey/heterogeneous-sensor-fov 7c153aa4dc3f5c3ce661e390df7aaa73a91c6a2d
OK tag survey/heterogeneous-sensor-fov
OK branch survey/research-deepening-20261202 26c489100016e1b26a6839e2b203cefd38b97583
OK tag survey/research-deepening-20261202
OK branch survey/unimodal-transfer-202612 a0cafbe27793b93dcadd101c0c7a70c53001f86e
OK tag survey/unimodal-transfer-202612
branch_restore_fail=0

## 3. Restored remote bundle: counts, PR refs
heads=19 tags=19 pull_refs=6
refs/pull/1/head bb47f391d0d59e12a7edb88500de66646e0b5a58
refs/pull/1/merge a9fc9f5eca88b6692afb68d85ff99a396679b9a5
refs/pull/2/head a08b953cd283a02583550ba5bb57b5c316db39ad
refs/pull/2/merge 5b659d7f462d4474a571f318ab353aa403e8b26f
refs/pull/3/head b98446ea3ee096bb32d92601c8fea989f3adbb84
refs/pull/3/merge ff46a7077afa8aa560b772e65a2299bae3242307

## 4. Key historical files readable from restore
READABLE refs/heads/main:AGENTS.md (24505 bytes)
READABLE refs/heads/main:docs/EXPERIMENT_MASTER.md (64550 bytes)
READABLE refs/heads/main:records/experiments/README.md (3817 bytes)
READABLE refs/heads/gemini:docs/literature/START_HERE.md (3791 bytes)
READABLE refs/heads/gemini:docs/literature/INDEX.md (14068 bytes)
READABLE refs/heads/codex/next-stage-code-dev-r01:AGENTS.md (20022 bytes)
READABLE refs/heads/codex/research-model-dev-r02:pointcloud_lab/research_window.py (5898 bytes)
READABLE refs/heads/codex/claude-research-continuation-r03:pointcloud_lab/vino_fusion.py (9497 bytes)
READABLE refs/heads/codex/redesign-202612-implementation:pointcloud_lab/redesign.py (7947 bytes)
MISSING refs/heads/codex/redesign-202612-mechanisms:pointcloud_lab/semantic_slots.py
READABLE refs/heads/codex20261213:full_training/docs/STATUS.md (24919 bytes)
READABLE refs/heads/deepseek/full-training:full_training/reproduction/R01_litept/run.sh (6761 bytes)
READABLE refs/heads/deepseek/refactor:docs/STATUS.md (5662 bytes)
READABLE refs/heads/recovery/claude-applied-20261204:docs/HANDOFF.md (64869 bytes)
READABLE refs/heads/survey/autonomous-baseline-202612:docs/research/autonomous_baseline_202612/README.md (5255 bytes)

## 5. Local repo bundle restore (unpushed 839b0ec)
deepseek/refactor=839b0ec7483fc70e695a5ab7eb80246ce78f36ba
COMMIT OK 7283ca2d75c011e1b7fb746c4e9fedacafc5a37e
COMMIT OK 42036cd3b2d9299b2d0366132908033781f8630a
COMMIT OK 839b0ec7483fc70e695a5ab7eb80246ce78f36ba
files in 839b0ec:
839b0ec feat(round3): 教师点对/关系损失与冻结学生修正头的纯函数件（含自检与回归）
 docs/EXEC_20261214.md                              |   3 +
 .../fusion/frozen_student_correction/README.md     |  46 +++++
 .../fusion/frozen_student_correction/heads.py      |  98 ++++++++++
 experiments/point/teacher_relation/README.md       |  38 ++++
 experiments/point/teacher_relation/pairs.py        | 197 +++++++++++++++++++++
 tests/test_frozen_student_heads.py                 |  57 ++++++
 tests/test_teacher_relation_pairs.py               |  66 +++++++
 7 files changed, 505 insertions(+)
READABLE 839b0ec:docs/EXEC_20261214.md (17149 bytes)
READABLE 839b0ec:experiments/point/teacher_relation/pairs.py (9757 bytes)
READABLE 839b0ec:experiments/fusion/frozen_student_correction/heads.py (4332 bytes)
READABLE 42036cd:pointcloud_lab/official_ptv3.py (12552 bytes)
READABLE 839b0ec:tests/test_teacher_relation_pairs.py (2367 bytes)

## 6. Unpushed bundle restore
refs: refs/heads/deepseek/refactor 839b0ec7483fc70e695a5ab7eb80246ce78f36ba 

## 7. Unreachable commits preserved in local .git tar
untarred .git present: yes
unreachable_commits_in_backup=11
UNREACHABLE OK e61912aeba2214449d5791baf465e1f2695eae81
UNREACHABLE OK f7db49f8b955d66bc9610c248c5629e89b014ac1
UNREACHABLE OK 3d670810aa6419414daa4c4b3388392637b199f6

## 8. github_claude uncommitted patch apply check against 360e7ec
PATCH_APPLY_CHECK=OK

## 9. Untracked redesign files archive check
AGENTS.new.md
EXPERIMENTS.yaml
scripts/check_manifest.py
scripts/run_all.py

## 10. Unreachable commit subjects in backup
1dc4e0f 2026-12-03 18:26:27 +0800 docs: reconcile coverage and verify pure-point experiment paths
b612a63 2026-11-27 11:26:59 +0800 Run matched clean, dropout and alignment screens and audit past-view coverage
9559860 2026-12-03 18:26:25 +0800 docs: establish the next-stage experiment implementation standard
e61912a 2026-12-14 11:20:04 +0800 docs: 12-14 首批三项的具体执行（教师 T/O-P-V 头/大图×偏航）与四个前置缺口
f7db49f 2026-12-09 20:54:22 +0800 Capture historical DITR differences and effective optimizer settings
3d67081 2026-12-03 18:25:38 +0800 feat: validate native camera layouts and isolate unsupported views
326e729 2026-11-30 11:30:49 +0800 Repair DITR experiment paths and unify Phase 4 execution
b5f6157 2026-12-03 18:25:42 +0800 docs: reconcile coverage and verify pure-point experiment paths
b7f654b 2026-12-03 18:25:40 +0800 docs: establish the next-stage experiment implementation standard
8538f6f 2026-12-03 18:26:29 +0800 docs: prioritize next-stage research candidates and update handoff
33fa4f5 2026-12-03 18:25:44 +0800 docs: prioritize next-stage research candidates and update handoff

=== verification end ===
RESULT: FAIL=0

```
