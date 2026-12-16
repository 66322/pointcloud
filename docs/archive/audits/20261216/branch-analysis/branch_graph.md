## main
- sha: `5e0092fdf52940ffcc8e6f259947505d29c5ddf2`
- ahead main: 0 | behind main: 0
- contains branch tips: survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 0

## gemini
- sha: `4fa9a01b138b2fff53a3cea258d57dbdd1db4ac1`
- ahead main: 3 | behind main: 0
- contains branch tips: main, survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 3
  - `8f1056a6d6` 2026-12-16 00:15 docs(literature): add v2.2 survey system, B01-B03 batches, 22 reading cards, and 6 synthesis reports
  - `60d841f496` 2026-12-16 00:26 docs(literature): add data-backed thesis improvement roadmap (234 H800 evals + 2025-2026 literature)
  - `4fa9a01b13` 2026-12-16 07:50 docs(literature): add code-to-experiment forensic audit and anti-toy upgrade specs

## codex20261213
- sha: `d0b0c092b6af996beab51f22cfff232c5c41eba5`
- ahead main: 90 | behind main: 1
- contains branch tips: deepseek/refactor, survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 13
  - `699587d4f7` 2026-12-15 16:17 Use only local ViT weights in DITR runtime probes and run D0/F0 independently
  - `b35b7f12fc` 2026-12-15 16:37 Record H800 single-card probes and fix DITR checkpoint resume
  - `4d4ccb7144` 2026-12-15 16:46 Plan reproducible 2026 paper baselines across four research directions
  - `b97b8b5466` 2026-12-15 19:39 Document author results and diagnostics for added baselines
  - `76c131c1dd` 2026-12-15 19:49 Inventory training stages and consolidate server output paths
  - `7bc67acc0c` 2026-12-15 19:55 Reconcile inventory with the complete DeepSeek training branch
  - `3cd09c52f2` 2026-12-15 19:59 Map experiment hypotheses to server readiness
  - `49ec79e206` 2026-12-15 20:05 Integrate complete DeepSeek experiment implementations
  - `a6491b0676` 2026-12-15 21:07 Wire full experiment batch scheduling and AnyUp evaluation
  - `96efc94c59` 2026-12-15 21:12 Finish server preflight and tighten reproduction job outputs
  - `65fa7d35ef` 2026-12-15 21:14 Skip jobs missing datasets or weights and retry blocked work
  - `2449f40753` 2026-12-15 21:30 Prepare batch assets in background and fix frozen student dependencies
  - `d0b0c092b6` 2026-12-15 21:40 Queue matched single-pass DITR baseline evaluations

## deepseek/refactor
- sha: `a4a3a11edc051c700285addaa6ba6b68d5711743`
- ahead main: 69 | behind main: 1
- contains branch tips: survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 0

## deepseek/full-training
- sha: `e0406ca9b578c82aec59b0dd980eae8791e4d161`
- ahead main: 84 | behind main: 1
- contains branch tips: deepseek/refactor, survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 7
  - `83115ba627` 2026-12-15 19:05 feat(fusion): §6.1 粗细分层四组（原四层/固定最粗/粗语义+细差异/同容量本点），父格按帧+相机分组
  - `f91344e971` 2026-12-15 19:05 feat(image): 模糊/一致性三组+四条件评测；fix(rgb-base): 冻结参数日志误读 audit 键
  - `acc2030126` 2026-12-15 19:05 feat(image): §4.4 深度辅助三组（主头/等容量辅助头/训练期稀疏深度头 0.1x log SmoothL1），推理去深度
  - `ea3067fb7c` 2026-12-15 19:05 feat(image): §4.1/§4.2 多层等容量+语义细节+块内RGB(+打乱坐标对照)，共用底座头初值与评测点
  - `8c443552bd` 2026-12-15 19:05 feat(alignment): §5.2 学习式匹配两解法（3x7候选+细偏移 / 相机系坐标回归+Kabsch），7条件验证与截断误差选模
  - `a7a58129cb` 2026-12-15 19:05 docs(STATUS): 第二批完成（§4.1三组/§5.2两解法/§4.4深度与模糊/§6.1粗细分工），更新剩余清单
  - `e0406ca9b5` 2026-12-15 19:05 feat(reproduction): 新增基线复现队列 R01-R08/A01（独立协议/来源核对/逐轮采集）+ 条件项登记 + 队列总表

## codex/next-stage-code-dev-r01
- sha: `bb47f391d0d59e12a7edb88500de66646e0b5a58`
- ahead main: 5 | behind main: 14
- contains branch tips: survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 0

## codex/research-model-dev-r02
- sha: `a08b953cd283a02583550ba5bb57b5c316db39ad`
- ahead main: 23 | behind main: 14
- contains branch tips: codex/next-stage-code-dev-r01, survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 0

## codex/claude-research-continuation-r03
- sha: `b98446ea3ee096bb32d92601c8fea989f3adbb84`
- ahead main: 50 | behind main: 4
- contains branch tips: codex/next-stage-code-dev-r01, codex/research-model-dev-r02, survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 0

## codex/redesign-202612-implementation
- sha: `9c08646c5c7102ab59e3ab9d1aca6c65ea59a636`
- ahead main: 64 | behind main: 1
- contains branch tips: codex/claude-research-continuation-r03, codex/next-stage-code-dev-r01, codex/research-model-dev-r02, survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 3
  - `5cf2abf1d1` 2026-12-09 21:00 Preserve legacy same-checkout training reuse
  - `035505e350` 2026-12-09 21:00 Capture historical DITR differences and effective optimizer settings
  - `9c08646c5c` 2026-12-10 10:27 Run experiments directly and separate scientific controls from dependencies

## codex/redesign-202612-mechanisms
- sha: `0c2fc36db252a4edf40fca1932ee93b61bbe9565`
- ahead main: 65 | behind main: 1
- contains branch tips: codex/claude-research-continuation-r03, codex/next-stage-code-dev-r01, codex/research-model-dev-r02, survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 4
  - `269f8556bf` 2026-12-09 20:48 Implement matched PTv3 semantic slots and subpatch decoding
  - `8daf782011` 2026-12-09 20:57 Capture historical DITR differences and effective optimizer settings
  - `10da15710a` 2026-12-09 21:00 Preserve legacy same-checkout training reuse
  - `0c2fc36db2` 2026-12-09 21:00 Verify semantic-slot gradients in the pinned smoke path

## recovery/claude-applied-20261204
- sha: `1dd9cb9445a9dc3f0fac7113ec22a8649e78a7bf`
- ahead main: 1 | behind main: 10
- contains branch tips: survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 1
  - `1dd9cb9445` 2026-12-04 23:50 Recover Claude working tree verbatim at 97caeb2

## recovery/claude-local-20261204
- sha: `2b2fb4b34c961199c36eef385c699444f901db3f`
- ahead main: 1 | behind main: 10
- contains branch tips: survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/research-deepening-20261202, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 1
  - `2b2fb4b34c` 2026-12-04 23:40 Archive recovered Claude local WIP patch without applying it

## survey/autonomous-baseline-202612
- sha: `03e8cb03712d198f4cdb6206b3705735f39a4227`
- ahead main: 0 | behind main: 48
- contains branch tips: survey/deep-fusion-efficiency-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 0

## survey/deep-fusion-efficiency-202612
- sha: `b94398da3a2eb7a38e8ba2b9caabeee85f9b2bfa`
- ahead main: 0 | behind main: 67
- contains branch tips: survey/heterogeneous-sensor-fov
- truly-unique commits (not reachable from any other branch tip): 0

## survey/eval-rules-revision-202612
- sha: `4ca7b596619cb52e895320182d09b350bf6c828b`
- ahead main: 0 | behind main: 46
- contains branch tips: survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 0

## survey/four-track-fusion-202612
- sha: `c8ce0ec6584b5dd2fae168f60fecb2a665d52b9e`
- ahead main: 0 | behind main: 57
- contains branch tips: survey/deep-fusion-efficiency-202612, survey/heterogeneous-sensor-fov
- truly-unique commits (not reachable from any other branch tip): 0

## survey/heterogeneous-sensor-fov
- sha: `7c153aa4dc3f5c3ce661e390df7aaa73a91c6a2d`
- ahead main: 0 | behind main: 74
- contains branch tips: (none)
- truly-unique commits (not reachable from any other branch tip): 0

## survey/research-deepening-20261202
- sha: `26c489100016e1b26a6839e2b203cefd38b97583`
- ahead main: 0 | behind main: 23
- contains branch tips: survey/autonomous-baseline-202612, survey/deep-fusion-efficiency-202612, survey/eval-rules-revision-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov, survey/unimodal-transfer-202612
- truly-unique commits (not reachable from any other branch tip): 0

## survey/unimodal-transfer-202612
- sha: `a0cafbe27793b93dcadd101c0c7a70c53001f86e`
- ahead main: 0 | behind main: 54
- contains branch tips: survey/deep-fusion-efficiency-202612, survey/four-track-fusion-202612, survey/heterogeneous-sensor-fov
- truly-unique commits (not reachable from any other branch tip): 0
