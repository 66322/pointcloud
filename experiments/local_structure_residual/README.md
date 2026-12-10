# P1 点云局部结构残差（local structure residual）

## 为什么做

只用点云时（图像缺失、夜间、相机故障），网络怎么知道"局部形状"？
PTv3 的 xCPE 给的是位置编码，每个点感受到的仍只是自己的位置。P1 给每个点补一份
**簇内相对结构**，让"我在这簇点的哪里、周围有多密、有多大范围"直接进入特征。

## 研究问题与两臂（参数量刻意相同）

| 臂（12 月编号） | 几何输入（5 维） | 角色 |
|---|---|---|
| `ptv3_redesign_pointwise` | 点在自己 1 m 体素内的**小数坐标**(3) + 平方范数(1) + 常数(1) | **等参数量对照** |
| `ptv3_redesign_lss` | 相对**簇中心**的位移(3) + 局部点数 log1p(1) + RMS 半径(1) | 候选 |

两臂都过同一个 `Linear(C+5, 64) → GELU → Linear(64, C)`（末层零初始化），
所以**参数量相同（本机实测各 2448 个）、只换几何输入**，差异只能来自几何量本身。

12 月协议：`REDESIGN-P1-LOCAL-STRUCTURE`，**10 轮**，
`pairs={ptv3_redesign_pointwise: b9_fresh_lidar, ptv3_redesign_lss: ptv3_redesign_pointwise}`。

## 纯点路径（这是"图像不可用"的部署形态）

`install()` 做三件事，与 12 月设计一致：

1. `backbone.img_enc = nn.Identity()` —— 图像编码器完全不参与；
2. 每个解码层的 `proj_image_feat = nn.Identity()`；
3. 反池化换成 `point_only_unpool`（`proj + proj_skip + 点特征上采样`，**不做图像注入**）。

因此本实验不依赖任何图像数据/权重，是本仓库第一个**纯点**独立实验。

## 代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | `frame_index`、`LocalStructureResidual`（两臂几何）、`point_only_unpool`、`install(model, api, arm, ...)`。只依赖 torch |
| `configs/p1_10ep.json` | 10 轮、Batch 2、seed 20261101、`cell_size=1.0`、`"image": false` |
| `train.py` / `evaluate.py` | 复用 `experiments/_runtime.py`；回执里记录 `local_structure_parameters` 供等参数量核对 |

## 如何运行

```bash
# 本机链路验证（CPU、无数据、无图像）：两臂各 2 步
for arm in ptv3_redesign_pointwise ptv3_redesign_lss; do
  python experiments/local_structure_residual/train.py \
    --config experiments/local_structure_residual/configs/p1_10ep.json \
    --backend mock --steps 2 --arm $arm --out runs/_p1_$arm
done

# 服务器真实训练
python experiments/local_structure_residual/train.py \
  --config experiments/local_structure_residual/configs/p1_10ep.json \
  --paths configs/paths.local.json --backend upstream --arm ptv3_redesign_lss --out runs/p1_lss
```

## 已有结果

**尚无真实训练结果。** 事实状态：

- 12 月 `research_redesign_202612.json` 定义了 `REDESIGN-P1-LOCAL-STRUCTURE`，但本仓库
  `records/` 内**没有该 stage 的回执**，因此没有 mIoU 可报。
- 本机已验证链路（mock，2 步）：两臂参数量均为 **2448**；首步 loss 相同（残差零初始化，
  符合设计），**第二步开始分化**（2.889168 vs 2.889059）—— 证明几何输入真的进入计算。
- mock 的 mIoU 无意义（随机数据），不是科研结果。

## 限制

- 簇 = 同一帧内同一 1 m 体素格；**不跨帧**（跨帧结构属时序线）。
- `cell_size=1.0` 是固定口径；改它等于改"局部"的定义，需重新登记协议。
- RMS 半径在极稀疏簇上退化，代码用 `clamp_min(1e-8)` 兜底，未做敏感性分析。
- 残差末层零初始化：**首步输出与对照完全相同**是预期行为，不能拿"首步相同"当作机制没生效的证据。
- 本机没有 DITR 源码与 nuScenes 数据，`--backend upstream` 未验证。

## 迁移来源

`LocalStructureResidual` 与 `frame_index` 逐字迁移自
`origin/codex/redesign-202612-implementation:pointcloud_lab/redesign.py`（2026-12-10）；
`point_only_unpool` 与 `install` 按本实验的 `api` 契约重写（原实现在 `phase4_multimodal.py` 里与调度器耦合）。
