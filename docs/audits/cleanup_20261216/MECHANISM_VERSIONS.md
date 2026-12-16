# 历史机制版本与恢复

下列历史源码按完整提交或 [归档标签清单](REMOTE_ARCHIVE_MANIFEST.tsv) 恢复；示例：`git show archive/pre-cleanup-20261216/codex/redesign-202612-mechanisms:pointcloud_lab/subpatch.py`。整树运行需同时恢复其依赖、配置和环境，且 dirty 运行差异另行确认。

| 机制 | 历史源码及状态 | 候选中的对应内容与边界 |
|---|---|---|
| p_asym 双向门 | `b98446ea3ee096bb32d92601c8fea989f3adbb84:pointcloud_lab/proposal_model.py`；r03 普通臂返回消息再乘 incoming，`p_asym_independent` 分开 | `pointcloud_lab/proposal_model.py` 现为返回消息不受 incoming，不能用相同方法名把 r03 的成绩绑定当前实现。原实现及依赖保留在 r03 标签；不判断哪个算法更优 |
| p_offset_metric | r03 `proposal_model.py` 利用 fx/fy、深度、patch 算尺度；历史回执仅支持登记 snapshot 并保留 dirty 缺口 | 候选同名版本使用固定 gain 和不同锚点缩放；[张量对照](CODEX_FOLLOWUP_REVIEW_20261216.md)记录差异，不将旧分数归属新版本 |
| SPCD | `0c2fc36db252a4edf40fca1932ee93b61bbe9565:pointcloud_lab/subpatch.py`，原 decoder 视觉注入保留再加残差；无真实训练回执 | `experiments/decoder/subpatch_decoding` 是模拟原型，禁用旧视觉注入；不是整网等价。旧配置两版本归档在 `docs/archive/r03/mechanisms-0c2fc36/` |
| FreqFusion 深度保护 | `b98446e:pointcloud_lab/{phase4_hooks,image_branch}.py` 与 `tests/test_r02_freqfusion.py`；原版需作者仓库、MMCV CARAFE 等依赖，尚无作者版训练回执 | 当前只接普通上采样/代理入口，未接保护臂；不称等价。历史测试用 stand-in，非真实作者 CUDA 验证 |
| 语义槽 | `0c2fc36:pointcloud_lab/local_slots.py`；仅旧版 smoke 梯度证据，无训练回执 | `experiments/decoder/semantic_slots` 本体有局部张量比对，非上游全模型验证 |
| AnchorUp | `b98446e:pointcloud_lab/anchorup.py`、`configs/training/research_model_r02.json`；作者 NATTEN、真实数据和训练未验证 | 普通 feature upsampling 不是 AnchorUp 本体；以原提交整树恢复 |
| AnyUp | `full_training/reproduction/A01_anyup/`及其固定作者依赖/权重清单 | 未以真实权重完成全套评测；代理上采样不能当作作者结果 |
| 区域视觉 | `9c08646:pointcloud_lab/{region_correspondence,autonomous}.py` 相关回执记录该 snapshot | 候选 `experiments/fusion/regional_visual_fusion` 是模拟原型；可见范围/细节/辅助损失与旧版不同，见其 README |
| VINO | `b98446e:pointcloud_lab/vino_fusion.py` 与 `scripts/vino_*.py`，无真实训练回执 | `experiments/fusion/vino_online_residual` 注入 mock 编码器；不是作者实时视觉模型验证 |
| 相机布局 | `bb47f391d0d59e12a7edb88500de66646e0b5a58:pointcloud_lab/camera_layout.py` 与对应测试 | 留历史标签，候选未接线；多库能力须单独验证 |

`pointcloud_lab` 是共享代码及历史入口；`experiments` 含独立方案和模拟原型；`full_training` 是完整训练候选框架（需另行批准与真实验证）；`reproduction` 保存已发生的论文复现记录与入口。历史结果、已迁代码和待审方案分账。
