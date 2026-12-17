# `ditr_prefusion_correspondence` — 完整 4 级 DITR 融合前物理尺度区域对应与多视角聚合（`ALIGN-CORR-01/02`）

> 详细研究论证与数学表达见：[`docs/research/redesign_v2_20261217/04_cross_modal_correspondence_design.md`](../../../../docs/research/redesign_v2_20261217/04_cross_modal_correspondence_design.md)。  
> 状态：**代码与本地 CPU+CUDA 验证已完成；服务器 50 轮正式训练尚未授权启动。**

## 核心特性

1. **填补 §5.3 代码缺口**：取点云骨干 `embedding + enc[0]`（5 cm 纯点特征，零视觉输入，严格无循环依赖）作 Query，在 `enc[1..4]` 池化之前完成区域对应赋值，**100% 保留完整 4 级 DITR 解码注入**（根治历史 EXP-L2 截肢对照问题）。
2. **双源物理尺度 9 候选**：横向 ±3 块覆盖 `±3°` 角漂移 + 内圈深度反比米制扩张覆盖近距 `0.20 m` 横移，越界严格 `-inf` 屏蔽，中心偏置 `+3.0` 杜绝死门鞍点。
3. **3×3 深度缓冲竞争 + 显式 Null-Class 拒配**：显式区分前景遮挡与空洞未知支持，遮挡/错配点柔性衰减并输出逐点可靠性。
4. **跨视角可靠性软聚合（`ALIGN-CORR-02`）**：仅对 `6.52%` 多相机重叠点物化紧凑多视角缓冲区（降 15× 峰值显存），替代 DITR 固定顺序“最后有效视角覆盖”。
5. **完整 `_ditr_base` 接线入口**：`train.py` 与 `evaluate.py`（支持 `clean`/`only_front`/`none` 与可控外参偏航 `yaw_p1/m1/p3/m3`、横移 `tx_020` 及 6.52% 重叠区独立分层统计与 `correspondence_diagnostics.jsonl` 落盘）。
