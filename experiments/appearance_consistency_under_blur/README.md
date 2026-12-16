# M1 退化图像下的外观一致性（appearance consistency under blur）

## 为什么做

真实行车数据里图像会局部退化：运动模糊、失焦。冻结的 DINOv2 只在清晰图像上训练过，
模糊一来特征分布就漂移，而点云侧并不知道"这一块图像不可信"。
M1 的思路是：**训练时主动把中心区域弄糊，并要求模糊特征在对应 patch 上逼近清晰特征**，
让模型学会在退化下保持"同一点、同一特征"。

## 研究问题与三个臂

| 臂（12 月编号） | 做什么 | 角色 |
|---|---|---|
| `redesign_blur_clean` | 不做模糊（干净图像训练） | 基线 |
| `redesign_blur_exposed` | 50% 批次把中心 31×31 区域高斯模糊 | **直接对照**（暴露于退化但不做一致性） |
| `redesign_blur_consistency` | 同 exposed + 外观一致性正则（权重 0.25，SmoothL1） | 候选 |

12 月协议给出的配对与判据（`research_redesign_202612.json` 的 `REDESIGN-M1-APPEARANCE`）：

```
pairs   = {redesign_blur_exposed: redesign_blur_clean,
           redesign_blur_consistency: redesign_blur_exposed}
followup = clean_shift_p4 条件
判据     = clean 下降不超过 0.5 pp，且 blur 提升至少 0.3 pp
```

## 安慰剂对照（防止"任何扰动都变好"）

`model.py` 里的 `visual_placebo` 保留掩码、坐标与特征多重集不变，只破坏与点的对应关系：

- `shuffle`：每个视角各自打乱 token 顺序（同一帧、同一组特征值）；
- `camera_mean`：把每个视角压成均值。

如果某个"改进"在安慰剂上也变好，说明收益来自噪声而不是机制。

## 代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | `center_blur`（31×31 高斯）、`TokenResidual`（零初始化 1×1 残差）、`appearance_consistency`（只对齐命中 patch）、`supported_tokens`/`frame_index`、`visual_placebo`、`install(model, api, arm, ...)`。只依赖 torch |
| `configs/m1_6ep.json` | 6 轮、Batch 2、seed 20261101、模糊概率 0.5、一致性权重 0.25、判据阈值 |
| `train.py` / `evaluate.py` | 用 `experiments/_runtime.py` 的训练/评测循环（运行时属于 experiments，不依赖 pointcloud_lab） |

上游契约（由 `_runtime` 的 mock 或真实 DITR 提供）：`get_image_feat` / `assign_image_feat` /
`run_point_backbone` / `Point`；图像特征是 5 维 `(B, V, C, H, W)`。

## 如何运行

```bash
# 本机链路验证（CPU，无数据）：三臂各跑 3 步
for arm in redesign_blur_clean redesign_blur_exposed redesign_blur_consistency; do
  python experiments/appearance_consistency_under_blur/train.py \
    --config experiments/appearance_consistency_under_blur/configs/m1_6ep.json \
    --backend mock --steps 3 --arm $arm --out runs/_m1_$arm
done

# 服务器真实训练（每臂一次，同一权重/数据，只换臂）
python experiments/appearance_consistency_under_blur/train.py \
  --config experiments/appearance_consistency_under_blur/configs/m1_6ep.json \
  --paths configs/paths.local.json --backend upstream --arm redesign_blur_consistency --out runs/m1_consistency
```

## 已有结果

**尚无真实训练结果。** 事实状态：

- 12 月 `research_redesign_202612.json` 定义了 `REDESIGN-M1-APPEARANCE`，但本仓库
  `records/` 内**没有该 stage 的回执**（`grep redesign_blur records/` 无命中），因此没有 mIoU 可报。
- 本机已验证链路（mock）：三臂各 3 步，`clean`/`exposed` 无额外损失，
  `consistency` 臂产生 `lab_appearance_loss = 0.0130`、覆盖 20 个 patch —— 证明一致性项
  只在该臂生效、且真的进了反传。
- mock 的 mIoU/mAcc 无意义（随机噪声数据），不是科研结果。

## 限制

- 模糊是**合成**退化（中心 31×31 高斯，σ²=64），与真实运动模糊/失焦分布不同；
  结论只能说明"对这种退化有效"，不能外推到真实雨雾。
- 一致性只在"命中投影的 patch"上计算，遮挡/无效投影不参与；覆盖率随场景变化（本机 20/32 点）。
- 三个臂共享同一份 `TokenResidual` 结构；若换成更大容量，需要重新确认判据阈值。
- 上游 `maps` 必须是 5 维 `(B, V, C, H, W)`；mock 只支持单帧批，真实训练由 DITR 数据加载器保证。
- 本机没有 DITR 源码与 nuScenes 数据，`--backend upstream` 未验证。

## 迁移来源

`center_blur` / `TokenResidual` / `appearance_consistency` / `frame_index` / `supported_tokens` /
`visual_placebo` 逐字迁移自 `origin/codex/redesign-202612-implementation:pointcloud_lab/redesign.py`
（2026-12-10）；`install` 改写为使用本实验的 `api` 契约，不再依赖 `pointcloud_lab` 的方法注册表。
