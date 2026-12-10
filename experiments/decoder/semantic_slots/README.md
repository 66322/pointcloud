# 12 月语义槽解码（semantic slots）

## 来源与状态

迁移自 `origin/codex/redesign-202612-mechanisms` 分支的 `pointcloud_lab/local_slots.py`
（提交 269f855「Implement matched PTv3 semantic slots and subpatch decoding」，2026-12-09），
逐字迁移机制本体，`install` 改成本实验的 `api` 契约。

该分支 tip（0c2fc36）的提交信息是「Verify semantic-slot gradients in the pinned smoke path」——
说明这条线在分支上有过梯度验证。**但本仓库 `records/` 内没有它的服务器训练回执**，
因此没有任何 mIoU 可报。

## 研究问题

PTv3 解码器输出逐点特征后直接线性分类。如果把**局部点组**压成若干语义槽（slot），
再按槽位分配权重回填到每个点，能否让组内点共享上下文，同时保持逐点可分？

三种分组（**唯一变量是分组方式**）：

| 臂 | 分组 | 状态 |
|---|---|---|
| `pointwise` | 每个点自成一组（**等参数容量对照**：参数完全相同，只是没有组内共享） | ✅ 可跑 |
| `grid` | 同一帧、同一 1 m 体素内的点成一组 | ✅ 可跑 |
| `ancestor` | 用 PTv3 序列化码的高位祖先单元成组 | ⚠️ **需要真实序列化码**，mock 上直接 `ValueError`（不静默退化） |

槽位内部：2 轮 GRU 更新（槽位 query 对点 key 软分配 → 加权聚合 value → GRUCell），
槽位分类结果按分配权重回填到点，并附两个正则：槽位质量均衡（0.05）+ 分配熵（0.01）。

## 代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | `LocalSlotHead`（逐字迁移）、`frame_index`、`install(model, api, arm, ...)` |
| `configs/semantic_slots_2ep.json` | 2 轮、Batch 2、seed 20261101、4 个槽、宽度 32 |
| `train.py` / `evaluate.py` | 经 `experiments/_runtime.py` 的循环 |

## 如何运行

```bash
# 本机链路验证（CPU、无数据）：两臂各 2 步
for arm in pointwise grid; do
  python experiments/decoder/semantic_slots/train.py \
    --config experiments/decoder/semantic_slots/configs/semantic_slots_2ep.json \
    --backend mock --steps 2 --arm $arm --out runs/_slots_$arm
done

# ancestor 臂：本机会直接报错（需要 PTv3 序列化码），服务器上才可用
python experiments/decoder/semantic_slots/train.py \
  --config experiments/decoder/semantic_slots/configs/semantic_slots_2ep.json \
  --paths configs/paths.local.json --backend upstream --arm ancestor --out runs/slots_ancestor
```

本机实测（mock，2 步，槽位头参数 10096，两臂完全相同）：
`pointwise` 2.878354 → 2.858923 / `grid` 2.853708 → 2.844781。

## 已有结果

**尚无真实训练结果。** mock 数字只证明链路连通与"分组方式真的改变计算"，
不是科研结果；本仓库无该实验的服务器回执。

## 限制

- `grid` 分组用 1 m 体素；改变格子大小等于改变"局部"的定义，需重新登记协议。
- `pointwise` 对照按 16384 点分块 + checkpoint 以控制显存，与一次性前向在数值上等价但不是同一条计算图。
- 只有组内点数 ≥ 槽数的组参与槽位计算（其余点保持逐点 logits），因此小场景覆盖不完整。
- 槽位头是**残差叠加**在逐点 logits 上：这不是原分支的用法（原实现返回槽位 logits 本体），
  迁移时为了让逐点损失对所有点都有定义而改成残差；若要严格复现分支行为，需要真实上游的
  分组/掩码流程（记录在 README 的"限制"里，不在本机假装验证）。
- 序列化码（`ancestor`）与深度（`subpatch`）依赖真实上游，未在 mock 构造。
