"""冻结学生的修正头：O/P/V 三组头的最小实现与纯函数件。

对应 codex20261213@871b7fd `EXPERIMENT_PROPOSALS.md` §4（冻结同一学生，再问相机还值不值得开）。
本文件只放与"头"有关的逻辑，便于在本机（CPU）验证；数据侧与训练循环见同目录 README 的未落地说明。

口径（不得自改）：
- 两个头均为 128→64→16、GELU、含偏置、末层零初始化，共 9,296 个可训练参数。
- 输入 = L2 归一化后的 64 维点解码特征 h 与 64 维辅助上下文（P 用邻域 h 均值，V 用 PCA 压缩的视觉块向量）。
- 输出 = z + m × δ，m 是合格投影掩码；无相机/无合格投影直接返回 z。
"""
import torch
from torch import nn

IN_DIM = 128
HIDDEN = 64
CLASSES = 16
PARAMETERS = IN_DIM * HIDDEN + HIDDEN + HIDDEN * CLASSES + CLASSES  # 9,296


class CorrectionHead(nn.Module):
    """两层 MLP；末层零初始化，所以训练起点处 V/P 与 O 逐点相同。"""

    def __init__(self, in_dim=IN_DIM, hidden=HIDDEN, classes=CLASSES):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, classes))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, point_feature, context):
        x = torch.cat((nn.functional.normalize(point_feature, dim=-1),
                       nn.functional.normalize(context, dim=-1)), dim=-1)
        return self.layers(x)


def neighbor_mean(features, coords, offsets, *, radius=1.0, k=8):
    """同帧内 1 m 内至多 k 个最近其他点的特征均值；空邻域返回自身。"""
    out = features.clone()
    start = 0
    for end in offsets.tolist():
        frame_feature, frame_coord = features[start:end], coords[start:end]
        frame_out = out[start:end]
        if len(frame_coord) > 1:
            distance = torch.cdist(frame_coord.float(), frame_coord.float())
            distance.fill_diagonal_(float("inf"))
            distance.masked_fill_(distance > radius, float("inf"))
            nearest = distance.topk(min(k, len(frame_coord) - 1), dim=1, largest=False)
            valid = torch.isfinite(nearest.values)
            weights = valid.to(features.dtype)
            gathered = frame_feature[nearest.indices] * weights[..., None]
            count = weights.sum(-1, keepdim=True)
            frame_out.copy_(torch.where(count > 0, gathered.sum(1) / count.clamp(min=1), frame_feature))
        out[start:end] = frame_out
        start = end
    return out


def pca_basis(vectors, dim=64):
    """PCA 1024→dim，不白化；返回 (mean, basis)。禁止在验证集拟合。"""
    mean = vectors.mean(0, keepdim=True)
    centered = (vectors - mean).float()
    _, _, basis = torch.pca_lowrank(centered, q=dim + 8)
    return mean, basis[:, :dim].contiguous()


def pca_project(vectors, mean, basis):
    return (vectors.float() - mean) @ basis


def apply_correction(logits, delta, mask):
    """z + m × δ；mask 为逐点布尔（合格投影）。"""
    return logits + delta * mask.to(delta.dtype)[..., None]


def head_parameters():
    return sum(parameter.numel() for parameter in CorrectionHead().parameters())


def _selftest():
    torch.manual_seed(20261101)
    head = CorrectionHead()
    assert head_parameters() == PARAMETERS == 9296
    points, classes = 5, CLASSES
    logits = torch.randn(points, classes)
    delta = head(torch.randn(points, 64), torch.randn(points, 64))
    assert torch.equal(delta, torch.zeros_like(delta)), "末层零初始化后 δ 必须恒为零"
    assert torch.equal(apply_correction(logits, delta, torch.ones(points, dtype=torch.bool)), logits)
    coords = torch.tensor([[0.0, 0, 0], [0.5, 0, 0], [3.0, 0, 0]])
    features = torch.tensor([[1.0, 0], [0.0, 1.0], [5.0, 5.0]])
    context = neighbor_mean(features, coords, torch.tensor([3]))
    assert torch.allclose(context[0], torch.tensor([0.0, 1.0])), "1 号点是唯一 1 m 内邻居"
    assert torch.allclose(context[2], features[2]), "无邻居时退回自身"
    basis_mean, basis = pca_basis(torch.randn(256, 1024))
    assert pca_project(torch.randn(4, 1024), basis_mean, basis).shape == (4, 64)
    print("frozen_student_correction heads self-check ok")


if __name__ == "__main__":
    _selftest()
