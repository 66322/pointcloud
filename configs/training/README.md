# 历史训练定义与当前入口

下表的 16 份历史训练计划保留原内容，当前 `pointcloud_lab.campaign` 禁止直接运行；preview 可用于只读检查但未保证能够展开。它们依赖不同历史代码、注册和环境，不能将当前原型与历史成绩视为同一实现。最后一项是优先级数据，不是训练计划。用户未授权服务器运行与新训练。详情见 [原始逐项检查表](../../docs/audits/cleanup_20261216/CODEX_CONFIG_AUDIT_20261216.csv)、[历史源码恢复入口](../../docs/archive/R03_REDESIGN_SOURCE_INDEX.md) 与 [运行证据缺口](../../docs/audits/cleanup_20261216/EVIDENCE_GAPS.md)。

历史提交：`a08b953cd283a02583550ba5bb57b5c316db39ad`（r02）、`b98446ea3ee096bb32d92601c8fea989f3adbb84`（r03）、`9c08646c5c7102ab59e3ab9d1aca6c65ea59a636`（impl）、`0c2fc36db252a4edf40fca1932ee93b61bbe9565`（mech）。示例：`git show <历史SHA>:configs/training/<文件名>`；若需还原可复现实验，应以整个快照及依赖、实际回执、工作区差异为依据，而不是只复制一个 JSON。历史 runbook 位于 `docs/archive/r03/impl-9c08646/`，其命令与审批、硬件设置不是当前授权。

| 文件 | 内容相同的历史提交前缀 | 当前离线入口结果 |
|---|---|---|
| `research_model_r02.json` | a08b953;b98446e;9c08646;0c2fc36 | ValueError: Unique known methods required, beginning with their registered control |
| `research_continuation_r03.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `research_methods_r04.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `research_region_fusion.json` | b98446e;9c08646;0c2fc36 | ValueError: Unique known methods required, beginning with their registered control |
| `r03_independent_gate.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `r03_metric_local.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `r03_metric_offset.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `r04_calibration_covariance.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `r04_factored_gate.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `r04_observation_state.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `r04_pixel_detail.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `r04_range_context.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `r04_token_template.json` | b98446e;9c08646;0c2fc36 | ValueError: Invalid proposal methods or missing matched DITR control |
| `phase4_research_priority_20261206.json` | b98446e;9c08646;0c2fc36 | NOT_APPLICABLE priority document; not a campaign schema |
| `research_redesign_202612.json` | 9c08646 | ValueError: Unknown diagnostic stage REDESIGN-M0-PLACEBO |
| `research_adaptation_202612.json` | 9c08646 | ValueError: Training protocol keys must be ['batch_size', 'block_lr_ratio', 'camera_dropout', 'epochs', 'gate_hidden', 'id', 'max_lr', 'methods', 'prefetch_factor', 'seed', 'workers'] |
| `research_adaptation_proposal_202612.json` | 9c08646;0c2fc36 | ValueError: Training protocol keys must be ['batch_size', 'block_lr_ratio', 'camera_dropout', 'epochs', 'gate_hidden', 'id', 'max_lr', 'methods', 'prefetch_factor', 'seed', 'workers'] |
