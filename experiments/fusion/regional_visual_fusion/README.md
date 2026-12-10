# 区域视觉融合（regional visual fusion）

## 来源与状态

迁移自 `origin/codex/redesign-202612-mechanisms` 的 `pointcloud_lab/region_correspondence.py`
（2026-12-09），逐字迁移 `local_visual_detail` / `sibling_mean` / `RegionalVisualFusion`。
该分支上它服务于 `research_region_fusion` 计划（评估 `CORE-REGION-FUSION`，
方法 `autonomy_region_point/semantic/mean/affinity`）。

本仓库 `records/` 内**没有该实验的服务器回执**，因此没有任何 mIoU 可报。

## 研究问题

晚期融合只把"该点自己投影到的那个像素 token"注入点特征。但相邻点往往落在同一块 3D 区域、
看到同一片纹理 —— **是否该把同区域其他已观测点的视觉证据也拿来用？按什么权重拿？**

| 臂 | 区域对应方式 | 角色 |
|---|---|---|
| `point` | 用**点特征**当上下文（不给图像语义，只给几何） | 等容量对照 |
| `semantic` | 只用该点自己的图像 token（不给邻居） | 直接对照 |
| `mean` | 自 token + 同 3D 格其他已观测点（0.4 m 细格 / 1.2 m 粗格）**等权平均** | 候选 A |
| `affinity` | 同样的候选集，按**点特征与候选特征的余弦亲和度** softmax 加权 | 候选 B |

四臂共用同一模块与同一参数量（本机实测均 13600），唯一变量是区域对应方式。

两个关键实现细节（都有测试固定）：
- `sibling_mean` 计算时**排除自己**（点 0 看到的是点 1 的特征，反之亦然）
- 同格内只有自己时该候选**标记无效**，不会用零值污染加权结果

## 代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | `local_visual_detail`（掩码 3×3 邻域残差）、`sibling_mean`、`RegionalVisualFusion`、`install` |
| `configs/regional_fusion_2ep.json` | 2 轮、Batch 2、seed 20261101、hidden 64 |
| `train.py` / `evaluate.py` | 经 `experiments/_runtime.py` 的循环 |

## 如何运行

```bash
# 本机链路验证（CPU、无数据）：四臂各 2 步
for arm in point semantic mean affinity; do
  python experiments/fusion/regional_visual_fusion/train.py \
    --config experiments/fusion/regional_visual_fusion/configs/regional_fusion_2ep.json \
    --backend mock --steps 2 --arm $arm --out runs/_region_$arm
done

# 服务器真实训练
python experiments/fusion/regional_visual_fusion/train.py \
  --config experiments/fusion/regional_visual_fusion/configs/regional_fusion_2ep.json \
  --paths configs/paths.local.json --backend upstream --arm affinity --out runs/region_affinity
```

本机实测（mock，2 步首步 loss）：`point` 2.879795 / `semantic` 2.891818 /
`mean` 2.886276 / `affinity` 2.886410。

## 已有结果

**尚无真实训练结果**：mock 数字只证明链路连通与四种对应方式计算不同，不是科研结果。

## 限制

- `point` 臂的上下文是**点特征本身**（`detach` 后当图像语义的位置），这是原实现的等容量对照思路；
  它回答的是"把几何信息放到语义位置会怎样"，不是"没有图像会怎样"。
- 3D 格尺寸固定 0.4 m / 1.2 m（原实现取值），改变尺寸等于改变"区域"的定义，需重新登记协议。
- 只按**同一源帧**聚合；跨帧区域对应属时序线（见 `propagation/temporal_memory`）。
- `affinity` 的余弦温度 0.2 是原实现固定值，未做敏感性分析。
- mock 的 96 点、坐标尺度 2.0 是为了让同格多点在统计上出现；真实场景的邻居密度由数据决定。
