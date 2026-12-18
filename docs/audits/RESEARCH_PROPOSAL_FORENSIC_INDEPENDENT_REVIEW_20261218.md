# 研究方案与代码取证复审：独立复检记录

**日期：2026-12-18（Asia/Shanghai）**  
**复检对象：`codex@cea26bcb`**  
**复检性质：另一 AI 独立复检；不构成 `main` 合入批准**

## 复检范围

独立复检重新检查了审计文档、最新 `raw_point_head` smoke 修复、类别均衡 smoke、相对链接、频率专项证据边界和 Draft PR 的未验证项。复检没有启动服务器、真实训练或官方评测。

## 已核实

- 远端 `codex` 与本地 `cea26bcb` 一致，工作区干净。
- `PYTHONIOENCODING=utf-8 python full_training/experiments/point/raw_point_head/smoke.py` 通过 14 项。
- `PYTHONIOENCODING=utf-8 python full_training/experiments/point/class_balance/smoke.py` 通过 10 项。
- 审计文档的 5 个相对链接均可解析。
- 审计文档已把临时 `source_text/` 引用改为作者公开仓库入口；HWD 论文全文表格和具体论文数值仍明确标为待核。
- “编码前频率引导优于编码后/解码后”仍标为 E6 假设；EVP、FreqFusion、ViT-Adapter、HWD 和 FDConv 没有被混称为同一机制。
- 文档明确区分 CPU smoke、源码/配置事实、历史实测、文献证据和真实训练缺口。

## 阻断或重大未解决项

1. **F0 与学习式匹配的边界有效性仍阻断机制结论**：当前路径没有把特征图边界纳入有效性判断，却使用 `grid_sample(..., padding_mode="border")`。越界点可能取到边界视觉特征并被算作有效点。修复前不能把覆盖率、拒识或无效视觉隔离结果写成已证实机制。
2. **原始点回填选模口径**：训练/验证仍主要按代表点 mIoU 选择 `model_best`。如果论文主指标是原始点回填，应增加 `best_origin` 或明确双轨选模规则。
3. **`none` 条件的部署含义**：普通 `forward` 可能仍运行视觉编码器；只有 `forward_point_only()` 才真正跳过视觉前向。两者必须分别计时和报告。
4. **学习式匹配尚未接入完整 DITR 下游**：当前结果不能宣称已经改善四级融合后的三维语义分割，只能作为对应误差、接受率、拒绝率和越界率的独立研究。

## 真实训练前的待核风险

- 需要在真实 Pointcept 配置中确认 `GridSample` 后是否还有坐标或强度变换。若存在，`origin_coord`/`origin_strength` 可能没有同步更新，回填几何通道会失真。
- `PairedCollator` 仅在样本同时含 `origin_index` 与 `origin_segment` 时递增 offset。训练入口应在 collator 前强制原点字段完整，或增加混合字段样本的断言，避免后续索引偏移。
- 真实 nuScenes、DINO/HF 权重、CUDA/AMP、完整周期训练、pytest 和 HWD 论文全文表格仍未核实。

## 复检结论

没有发现需要阻止 Draft PR 创建或继续保留的新增问题。Draft PR 可以保持开放，等待用户安排进一步独立复检；在用户明确批准前不得合入 `main`，也不能把本审计标记为最终验收。
