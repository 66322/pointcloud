"""B12–B14 跨模态对应与遮挡 —— 纯函数部分（独立实验实现）。

研究问题：LiDAR 点投影到相机平面后，**对齐偏移、遮挡、视角选择**会让"取到的图像特征"
与"该点真实观测"不一致。本实验研究三件事：

  B12 搜索与聚合：单点坐标 vs 多锚点（垂直/水平/各向同性/环形 9），
      中心偏移是否可学习、是否粗到细；
  B13 遮挡判定：单像素 vs 3×3 min-pool vs 深度 splat 深度缓冲，用点云深度残差判定遮挡；
  B14 可靠性/拒止：softmax、sigmoid、混双 Laplace（SEA-RAFT）三种拒止方式，
      以及只用几何 / 只用语义的消融。

本文件只放**可脱离模型单独验证的纯函数**（依赖 torch，不导入 pointcloud_lab）：

  - `adaptive_depth_surface`：按目标距离自适应决定深度搜索半径（光学轴深度）
  - `view_consensus`：留一视角余弦一致性，缺失视角不投票也不被赋权
  - `finite_bilinear_support`：要求双线性模板四个角**都有限**（含零权邻居）

迁移债（尚未解耦，登记在案）：
  - `CorrespondenceAssignment`（约 260 行，搜索/遮挡/拒止主逻辑）仍在
    `pointcloud_lab/phase4_sampling.py`；它与下列 4 个原语一起迁：
    `get_anchors` / `splat_depth_buffer`（fusion_correspondence）、
    `MultiViewAggregator`（extensions_b23_b25）、`point_validity`（sampling）。
  - 待"共享原语层"抽出后，本文件补齐类实现并删除对旧模块的依赖。

迁移来源：`pointcloud_lab/phase4_sampling.py`（2026-12-10，逻辑未改）。
"""
import torch
from torch.nn import functional as F


def adaptive_depth_surface(depth, view, x, y, distance):
    """光学轴深度决定重采样后的搜索半径：远处点允许更大像素半径。"""
    axis = torch.arange(-3, 4, device=x.device)
    dy, dx = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack((dx, dy), -1).reshape(-1, 2)
    radius = (30 / distance.float().clamp_min(1)).ceil().clamp(1, 3)
    nx = x[..., None] + offsets[:, 0]
    ny = y[..., None] + offsets[:, 1]
    allowed = ((offsets.abs().amax(-1) <= radius[..., None, None])
               & (nx >= 0) & (nx < depth.shape[-1]) & (ny >= 0) & (ny < depth.shape[-2]))
    gathered = depth[view[..., None], ny.clamp(0, depth.shape[-2] - 1), nx.clamp(0, depth.shape[-1] - 1)]
    return gathered.masked_fill(~allowed, float("inf")).amin(-1)


def view_consensus(features, support):
    """留一视角余弦一致性；缺失视角既不投票也不被赋权。"""
    votes = F.normalize(features.float().masked_fill(~support[..., None], 0), dim=-1)
    other = votes.sum(1, keepdim=True) - votes
    agreement = F.cosine_similarity(votes, other, dim=-1)
    neutral = (support.sum(-1, keepdim=True) < 2) | (other.square().sum(-1) < 1e-10)
    return (2 * agreement.masked_fill(neutral, 0)).exp().masked_fill(~support, 0)


def finite_bilinear_support(grid, pixel_finite, view):
    """双线性模板的四角必须都有限（即使权重为 0 的邻居也参与反传）。"""
    _, height, width = pixel_finite.shape
    with torch.no_grad():
        x = (((grid[..., 0] + 1) * width - 1) / 2).clamp(0, width - 1)
        y = (((grid[..., 1] + 1) * height - 1) / 2).clamp(0, height - 1)
        left, top = x.long(), y.long()
        right, bottom = (left + 1).clamp_max(width - 1), (top + 1).clamp_max(height - 1)
        return (pixel_finite[view, top, left] & pixel_finite[view, top, right]
                & pixel_finite[view, bottom, left] & pixel_finite[view, bottom, right])
