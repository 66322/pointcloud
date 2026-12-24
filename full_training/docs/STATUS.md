# 状态入口

当前状态以 [docs/STATUS.md](../../docs/STATUS.md) 为准。原子目录状态保留为 [历史快照](../../docs/archive/FULL_TRAINING_STATUS_20261215.md)，其中旧日期、服务器和待训队列不是当前授权。

## FSC 六路包链（2026-12-24，本地，待独立 AI 复检）

- `experiments/fusion/frozen_student_correction/` 已按六路包链完成源码候选：六路/keep_names/raw6、逐视角深度掩码、0-Cam 物理跳过、DINO 12/18/24 层与 floor/bilinear、多视角合法均值、原始点自身属性、O/OP/OV/OPV、局部图像质量 g 与 g=1 消融、逐 scene_token 混淆、图像读取/编码计数、C5 1–6 路相机子集、标签过滤、空批跳过 scheduler、best/last/resume、PCA 契约与 fp32/AMP 口径。P/V 参数量 9296、损失、数据划分、T0 权重与选模规则未改。
- 本地 CPU/合成验证：`py_compile`、`smoke.py`、`tests/test_fsc_sixview.py`（21 项，T1–T16）、`git diff --check`。未访问服务器、未训练/排队/下载/修改 main/push/merge；真实 GPU/权重/数据、DINO hook 与 6019 帧评测待独立复检。详见 [FSC README](../experiments/fusion/frozen_student_correction/README.md)。下方 GSRC/V3 记录为历史或前序候选。

## GSRC 候选实现（2026-12-21，本地，待独立 AI 复检）

- 新增 GSRC 跨模态局部对应研究候选实现（基点 `origin/main@84390cb`；候选提交已按用户 2026-12-23 要求整理并上传至 GitHub `origin/deepseek`，fast-forward，未 force、未合并 `main`）：模型与几何/深度/门控/MidKey/J（`experiments/alignment/gsrc/` 下 `model.py`、`geometry.py`、`data.py`）、单卡 50 轮训练与首步/优化器审计（`train.py`）、正式终评与场景块续评（`evaluate.py`、`eval_state.py`）、10 run 配置与只读矩阵计划（`configgen.py`、`configs/`）、双 GPU 独立连续队列与基准（`controller.py`、`benchmark.py`）、GSRC-Probe（`probe.py`）与统一分析报表（`analysis.py`）。
- 已做本地 CPU/合成测试、配置生成、dry-run/plan/状态/导出/报表验证；**未连接服务器、未启动/停止真实训练或队列、未删除历史权重/日志、未合并 main**。真实 GPU/数据/权重/6019 帧终评与加速收益均未验证，候选代码待独立 AI 复检，上传不等于验收。2026-12-23 独立审查报告指出的 P0 首步损失检查、P1 测速数据集复用/E02 中途复用/导出哈希/λ=0 验收/错误基线身份与 P2 计时/设备绑定/预取内存提示已在本地修复并追加测试，详见实现报告 §9；修复提交继续上传 `origin/deepseek`，仍待再次独立复检。
- 详见 [GSRC 实现报告](GSRC_IMPLEMENTATION_REPORT.md)、[GSRC 运行说明](GSRC_RUNBOOK.md) 与 [GSRC 设计说明](../experiments/alignment/gsrc/README.md)。本文下方 V3 首阶段状态与历史快照保持不变。

## V3 首阶段启动准备（2026-12-21）

- 第三版三分支分割实验代码、CPU 自检、dry-run、双权重/恢复生命周期、遥测/底表/配对报表、条件模块与本地测试见 [V3 实现报告](V3_IMPLEMENTATION_REPORT.md) 与 [V3 运行说明](V3_RUNBOOK.md)。
- 2026-12-21 独立复检与修复后，首阶段由用户手动启动，使用 GPU 0 串行队列完成 E01/E02 的完整训练及登记评测。命令见 [V3 运行说明 §5.1](V3_RUNBOOK.md#51-gpu-0-串行队列2026-12-21)。**无新增训练、无 GPU 实测、无科研结论**。后续条件模块（除 F05a-G）及前视专训尚未接入实际训练主循环。
