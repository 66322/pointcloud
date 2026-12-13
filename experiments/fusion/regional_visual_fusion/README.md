# 区域视觉融合（regional visual fusion）

## 先区分两个版本

**旧服务器实验已回传五组共 15 个 mIoU。** [结果与逐步对照](../../../docs/RESEARCH_PLAN.md#redesign-fusion)和[原始分数](../../../records/analyses/redesign_20261213_reported.csv)按 `CORE-REGION-FUSION` 查询。旧批[实跑回执](../../../docs/RESEARCH_PLAN.md#evidence-1213)指向 `9c08646` 执行快照，实际工作区差异未附。本目录是四组合成数据原型，未在服务器验证。

| 差异 | 旧队列登记的服务器实现 | 本目录合成原型 |
|---|---|---|
| `semantic` | 图像语义，不加局部细节 | 图像语义和局部细节 |
| `point` | 图像语义和局部细节 | 分离梯度后的点特征作上下文，仍加图像细节 |
| 输出范围 | 只给可见点加残差，无图返回点预测 | 全部点直接加残差 |
| 辅助监督 | 有 `affinity_aux` 组 | 无该组 |

参见旧版[提取细节](https://github.com/66322/pointcloud/blob/9c08646c5c7102ab59e3ab9d1aca6c65ea59a636/pointcloud_lab/autonomous.py#L405-L415)、[融合与监督](https://github.com/66322/pointcloud/blob/9c08646c5c7102ab59e3ab9d1aca6c65ea59a636/pointcloud_lab/autonomous.py#L445-L466)与本地 [model.py](model.py#L136-L163)。旧 `point` 的六路 75.648 不能当作纯点基线，也不能用于验证当前原型。

## 本地原型的研究问题

晚期融合只把"该点自己投影到的那个像素 token"注入点特征。但相邻点往往落在同一块 3D 区域、
看到同一片纹理 —— **是否该把同区域其他已观测点的视觉证据也拿来用？按什么权重拿？**

| 臂 | 区域对应方式 | 角色 |
|---|---|---|
| `point` | 分离梯度后的点特征加图像细节 | 等容量对照 |
| `semantic` | 本点图像语义加图像细节 | 直接对照 |
| `mean` | 自 token + 同 3D 格其他已观测点（0.4 m 细格 / 1.2 m 粗格）**等权平均** | 候选 A |
| `affinity` | 同样的候选集，按**点特征与候选特征的余弦亲和度** softmax 加权 | 候选 B |

四臂共用同一模块与同一参数量（本机实测均 13600），四组都使用图像细节。

两个关键实现细节（都有测试固定）：
- `sibling_mean` 计算时**排除自己**（点 0 看到的是点 1 的特征，反之亦然）
- 同格内只有自己时该候选**标记无效**，不会用零值污染加权结果

## 代码分工

| 文件 | 职责 |
|---|---|
| `model.py` | `local_visual_detail`（掩码 3×3 邻域残差）、`sibling_mean`、`RegionalVisualFusion`、`install` |
| `configs/regional_fusion_2ep.json` | 2 轮、Batch 2、seed 20261101、hidden 64 |
| `train.py` / `evaluate.py` | 经 `experiments/_runtime.py` 的循环 |

## 本地合成数据示例

```bash
# 本机链路验证（CPU、无数据）：四臂各 2 步
for arm in point semantic mean affinity; do
  python experiments/fusion/regional_visual_fusion/train.py \
    --config experiments/fusion/regional_visual_fusion/configs/regional_fusion_2ep.json \
    --backend mock --steps 2 --arm $arm --out runs/_region_$arm
done
```

本机实测（mock，2 步首步 loss）：`point` 2.879795 / `semantic` 2.891818 /
`mean` 2.886276 / `affinity` 2.886410。

这些数值只反映合成数据的计算过程。旧队列的实际成绩见本页开头。

## 限制

- 3D 格尺寸固定 0.4 m / 1.2 m（原实现取值），改变尺寸等于改变"区域"的定义，需重新登记协议。
- 只按**同一源帧**聚合；跨帧区域对应属时序线（见 `propagation/temporal_memory`）。
- `affinity` 的余弦温度 0.2 是原实现固定值，未做敏感性分析。
- mock 的 96 点、坐标尺度 2.0 是为了让同格多点在统计上出现；真实场景的邻居密度由数据决定。
