# D1 视角投票聚合（visual vote aggregation）

## 为什么做

图像特征汇到池化簇上时，"一票"该按什么单位计？
近距离地面和墙面会被**很多点**踩到同一个像素 patch —— 如果按点投票，这些区域的图像特征
被重复放大；按 patch 去重投票，则每个真实像素观测等权。这直接影响"点密集区 vs 稀疏区"
的特征平衡，而 nuScenes 里点密度差异极大。

## 研究问题与两臂

| 臂（12 月编号） | 投票单位 | 机制 |
|---|---|---|
| `redesign_point_votes` | **点**（对照） | 每个观测点投一票，权重 = 该点观测支撑度（同 patch 被多点命中会重复计） |
| `redesign_patch_votes` | **camera-patch**（候选） | 先取每点"最后一个有效相机"的像素键 `(帧, 相机, y, x)`；池化时对每簇去重 `(簇, 键)` 对，再对去重后的 patch 特征取平均 |

```
去重投票（unique_patch_mean）：
    incoming = inverse[selected]                 # 点 → 新的簇
    pairs    = unique(stack(incoming, key))      # 每个簇 + 每个 patch 只留一条
    feat     = mean(bank[key] for (簇, key) in pairs)
```

12 月协议：`REDESIGN-D1-VOTES`，**10 轮**，`pairs={redesign_patch_votes: redesign_point_votes}`，
测试条件 `clean / only_front / none`；要求**帧隔离序列化**（`unmix3d_offset` 存在时直接报错，不静默退化）。

## 代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | `frame_index` / `visual_mean`（逐点）/ `assign_patch_votes` + `unique_patch_mean`（去重）/ `vote_pool_forward`（池化适配）/ `install(model, api, arm, ...)`。只依赖 torch |
| `configs/d1_10ep.json` | 10 轮、Batch 2、seed 20261101、两臂与测试条件 |
| `train.py` / `evaluate.py` | 复用 `experiments/_runtime.py`（属于 experiments，不依赖 pointcloud_lab） |

## 如何运行

```bash
# 本机链路验证（CPU、无数据）：两臂各 2 步
for arm in redesign_point_votes redesign_patch_votes; do
  python experiments/visual_vote_aggregation/train.py \
    --config experiments/visual_vote_aggregation/configs/d1_10ep.json \
    --backend mock --steps 2 --arm $arm --out runs/_d1_$arm
done

# 服务器真实训练
python experiments/visual_vote_aggregation/train.py \
  --config experiments/visual_vote_aggregation/configs/d1_10ep.json \
  --paths configs/paths.local.json --backend upstream --arm redesign_patch_votes --out runs/d1_patch
```

## 已有结果

**尚无真实训练结果。** 事实状态：

- 12 月 `research_redesign_202612.json` 定义了 `REDESIGN-D1-VOTES`，但本仓库 `records/` 内
  **没有该 stage 的回执**（`grep redesign_patch_votes records/` 无命中），因此没有 mIoU 可报。
- 本机已验证链路（mock）：两臂各 2 步，首步 loss **2.625746（逐点）vs 2.585676（去重）** ——
  两种投票方式确实产生不同的特征聚合与不同的计算路径。
- mock 的 mIoU 无意义（随机数据），不是科研结果。

## 限制

- 去重投票要求**帧隔离序列化**：`unmix3d_offset`（Mix3D 混批）存在时直接报错。真实训练必须关掉 Mix3D，
  这意味着两臂的训练协议都要相应调整（不是"只换一行"）。
- "最后一个有效相机"是 12 月协议的选择；换成"第一个"或"最中心"会改变票的分布，需重新登记。
- 去重只在**同一池化簇内**进行；跨簇不去重（不同簇本来就会各自投票）。
- patch bank 是把整张特征图摊平后按线性键索引，内存随视角数×分辨率线性增长。
- 本机没有 DITR 源码与 nuScenes 数据，`--backend upstream` 未验证。

## 迁移来源

`frame_index` / `visual_mean` / `assign_patch_votes` / `unique_patch_mean` 逐字迁移自
`origin/codex/redesign-202612-implementation:pointcloud_lab/validity.py`（2026-12-10），
`install` 改为本实验自有 forward 与 `api` 契约。
