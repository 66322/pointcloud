# ACCEPTANCE — 重构验收（阶段七/八）

更新: 2026-12-10 · 本地已完成，**未 push、未动服务器**

## 一、等价性总账（迁移守卫）

**18 个守卫文件 / 72 项断言**，全部与重构前的旧实现逐项比对，当前全绿。

| 守卫 | 项数 | 证明什么 | 证明强度 |
|---|---:|---|---|
| `test_primitives_layer.py` | 6 | 8 个共享原语是**同一对象**（re-export 非副本）+ 行为正确 | 强（同一性） |
| `test_plan_expansion_ids.py` | 4 | 7 个计划 / 1080 个任务的 **ID 集合、依赖边、kind 完全不变** | 强（B 方案验收） |
| `test_correspondence_assignment_consistency.py` | 4 | 26 个方法的参数结构 + 4 个方法前向输出 + 报错行为 | 强 |
| `test_quality_missing_consistency.py` | 6 | 6 模块结构 + Dirichlet/漂移/SLKD/缺失解码/校准前向 | 强 |
| `test_point_branch_consistency.py` | 4 | 规格表 + 4 辅助函数数值 + 6 模块结构 + 3 模块前向 | 强 |
| `test_image_branch_consistency.py` | 5 | 规格表 + 7 模块结构 + 谱权重与 4 模块前向 + 5 维位置场 | 强 |
| `test_propagation_consistency.py` | 5 | 5 模块结构 + 区域传播前向 + 分帧 + offsets 校验 | 强 |
| `test_temporal_memory_consistency.py` | 5 | SE(3) 补偿 + 4 模式结构 + 3 模式两帧前向 + 缓存命中 | 强 |
| `test_unimodal_consistency.py` | 5 | 3 常量表 + 4 分级头 + 连续细节 + 边界对比 + 层校验 | 强 |
| `test_fusion_consistency.py` | 5 | 两损失数值 + 层校验 + 辅助函数 + 安装结果（两种注入位置） | 强 |
| `test_visual_pooling_consistency.py` | 5 | 8 个方法的**安装等价** + 三种归约数值 | 强（钩子型） |
| `test_decoder_objectives_consistency.py` | 3 | 语义边界数值 + 8 种损失 + 3 种隔离 | 强 |
| `test_correspondence_consistency.py` | 3 | 3 个纯函数数值 | 强 |
| `test_instance_size_consistency.py` | 3 | 标签映射 + 指标 + 框分配 | 强 |
| `test_isolated_injection_consistency.py` | 2 | 3 种 treatment 安装 + 层数校验 | 强（钩子型） |
| `test_visual_restoration_consistency.py` | 4 | 退化模拟 + 差异度量 + 距离掩码 + 空掩码 | 强 |
| `test_backbone_comparison_consistency.py` | 2 | 签名 + 失败类型一致 | **弱**（需真实骨干，前向须服务器验证） |
| `test_method_registry_consistency.py` | 5 | 方法名闭包（跨表无遗漏、无重复、Phase4∩Phase5 为空） | 强 |

**弱项明示**：B8 架构组只有签名级验证；`TrueBidirectionalInteraction.forward` 因需要真实投影网格也只在参数结构层验证。

## 二、端到端验证（真实执行，非仅单元测试）

命令：`python -m pointcloud_lab.unified_runner --mode mock_ditr_e2e --method <name>`
（CPU mock DITR：真实安装机制 → 前向 → 反向 → 严格权重重载）

| 方法 | 结果 | loss | strict_reload | 机制生效 |
|---|---|---:|---|---|
| `b33_mean` | ✅ | 2.192 | true | true |
| `b12_center` | ✅ | — | true | — |
| `b1_bilinear` | ✅ | — | true | — |
| `b6_knn_prop` | ✅ | — | true | — |
| `b9_path_consistency` | ✅ | — | true | — |
| `b15_dynamic_evidential` | ✅ | — | true | — |
| `b18_mofe` | ✅ | — | true | — |
| `b30_sem_soft` | ✅ | — | true | — |
| `b32_visual_mid` | ✅ | — | true | — |
| `b35_feature_restore` | ✅ | — | true | — |
| `b27_grid_region` | ✅ | — | true | — |
| `b21_ema_memory` | ⛔ 协议阻断 | — | — | — |

**11 / 12 通过**。`b21_ema_memory` 是**设计上的显式阻断**：
`requires chronological scene batches, per-frame poses, and exactly one update per frame` ——
mock 环境无法提供按时间顺序的场景批次，属正确行为，不是回归。

**已知 mock 限制**：`--method all` 会在 `b33_learned_geometry_mean` 处中断，因为它用
`next(layer.parameters())` 初始化几何增益，而 mock 的池化层没有参数（真实 DITR 的 `SerializedPooling` 有）。
属 mock 覆盖面限制，不影响真实路径。

## 三、死代码收网

对 91 个 `pointcloud_lab` 模块做全库引用扫描（生产 import / 测试 import / 实验目录引用 / 文档提及）：

| 类别 | 数量 |
|---|---:|
| 彻底孤立（四处都不引用） | **0** |
| 仅被实验目录引用（生产已不再需要） | **0** |
| 本轮之前删除的零引用模块 | 1（`select_tokens.py`，24 行） |

**结论**：代码库没有死模块。删不动的原因不是"舍不得"，而是它们都还在真实调用链上 ——
这正是把 `campaign`/`phase4_campaign`/`queue_resources` 全部保留的依据。

## 四、生产路径切换建议（只写不做，交用户决定）

**建议：不切换。生产继续走 `pointcloud_lab`，实验目录作为阅读与修改入口。**

理由：

1. 服务器上有**冻结队列**与历史 `run_id`，切换入口会改变命令形态，风险大于收益；
2. 实验目录与生产实现的等价性只在 **CPU mock + 参数结构** 层面被证明，**没有 H800 实机验证**；
3. 计划要求"历史实验完整保留、正负结果不丢"，同一份代码两处并存反而是最安全的过渡状态；
4. 后续若要切换，建议路径：先让某个单一实验目录独跑一次真实 2 轮 → 对比同一 `run_id` 旧产物 → 再逐步扩大。

阶段七因此**不做代码删除式清理**，只做验证与证据固化。

## 五、本地已完成 / 服务器未验证

| 已完成（本地可复现） | 未验证（必须服务器） |
|---|---|
| 352 项测试通过 / 14 skipped / 0 failed | 任何真实 CUDA 前向/反向 |
| 18 个迁移守卫全绿 | 真实 nuScenes 数据读取与标签映射 |
| 11 个方法 mock 端到端 | 真实 50 轮训练与十 TTA 评测 |
| 7 个计划 1080 个任务 ID 锁定 | 冻结队列在新代码下的行为 |
| 链接检查 `broken_links: 0` | 权重严格加载（1.7GB 兼容权重） |

## 六、仓库现状

| 指标 | 值 |
|---|---|
| 本地提交（未 push） | 30 |
| 实验目录 | 13（代码 3,365 行） |
| 迁移守卫 | 18 文件 / 72 断言 |
| `pointcloud_lab` 模块 | 91 |
| `docs/` 根 md | 15（archive 11） |
| `records/` | 493 个文件（未改动） |
