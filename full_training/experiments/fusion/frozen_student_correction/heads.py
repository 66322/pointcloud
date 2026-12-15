"""修正头：O/P/V 三种输出、原始点聚合与概率基准。

结构（docs/EXPERIMENT_PROPOSALS.md §6.3）：``128 → 64 → 16`` 两层线性，中间 GELU，含偏置，
**末层权重与偏置零初始化**，可训练参数正好 **9,296**（代码里 assert）。

输入：归一化后的 64 维点解码特征 ``h`` 与归一化后的 64 维辅助上下文拼接：
- P 的上下文：同帧 1 m 内至多 8 个最近其他点的 ``h`` 均值（空邻域取 ``h`` 本身）。
- V 的上下文：对应 DINOv2-L/14 块向量经训练集固定 PCA 1024→64（不白化）。

输出：``z + m × δ``，``m`` 是合格投影掩码；无相机或无合格投影直接返回 ``z``。修正后不再池化、
传播、归一化或回写点特征。一个原始点出现在多个片段时，先按原始点号聚合原点预测与特征，
再按统一原始掩码修正一次；若主评测沿用概率累加，用**平均概率的对数**作基准分数并保留原预测。

配对初始化（§6.3「每个学生的 P/V 两头顶层独立训练、配对初始化」）：同一次 ``--student`` 的 P 与 V
必须从**完全相同**的初始头参数出发（同 seed、同构造顺序）。``state_fingerprint`` 给出可核对的指纹，
训练入口把它写进 ``initial_parameters.json``，评测入口比对两份指纹。
"""
import hashlib

import numpy as np
import torch
from torch import nn

import frozen
import pca

FEATURE_DIMS = 64
HIDDEN = 64
CLASSES = 16
PARAMETERS = 9296          # 128*64+64 + 64*16+16


def l2_normalize(value, eps=1e-8):
    return value / value.norm(dim=-1, keepdim=True).clamp_min(eps)


class CorrectionHead(nn.Module):
    """两层线性 + GELU + 零初始化末层；只在合格投影点上产生增量。"""

    def __init__(self, feature_dims=FEATURE_DIMS, hidden=HIDDEN, classes=CLASSES):
        super().__init__()
        self.feature_dims, self.hidden, self.classes = feature_dims, hidden, classes
        self.first = nn.Linear(2 * feature_dims, hidden)
        self.activation = nn.GELU()
        self.last = nn.Linear(hidden, classes)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
        count = sum(parameter.numel() for parameter in self.parameters())
        if count != PARAMETERS:
            raise ValueError(f"修正头参数量应为 {PARAMETERS}，实际 {count}")

    def forward(self, feature, context):
        stacked = torch.cat((l2_normalize(feature), l2_normalize(context)), dim=-1)
        return self.last(self.activation(self.first(stacked)))


def build_head(feature_dims=FEATURE_DIMS, hidden=HIDDEN, classes=CLASSES):
    head = CorrectionHead(feature_dims, hidden, classes)
    if sum(parameter.numel() for parameter in head.parameters()) != PARAMETERS:
        raise ValueError("修正头参数量不符")
    return head


def state_fingerprint(head):
    """头参数的确定性指纹：同一初始化的 P/V 两指纹相同，用来核对配对初始化。"""
    digest = hashlib.sha256()
    for name, tensor in sorted(head.state_dict().items()):
        array = np.ascontiguousarray(tensor.detach().cpu().numpy())
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(str(array.shape).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def head_parameters(head):
    return sum(parameter.numel() for parameter in head.parameters())


def aux_p(feature, coord, offsets, *, radius, neighbors):
    """P 的纯点上下文：同帧 1 m 内至多 8 个最近其他点的 h 均值。"""
    return frozen.neighbor_mean(feature, coord, offsets, radius=radius, k=neighbors)


def aux_v(state, front, uv, offsets, *, patch, token_hw, dims=FEATURE_DIMS):
    """V 的图像上下文：块向量按训练集固定 PCA 降到 64 维（设备侧，不白化）。"""
    tokens = frozen.token_at(front, uv, offsets, patch=patch, token_hw=token_hw)
    mean, components = pca.to_torch(state, device=tokens.device)
    return (tokens.float() - mean) @ components.transpose(0, 1)


def corrected_scores(z, head, feature, context, mask):
    """最终分数 ``z + m × δ``；返回 (scores, delta, 被修正点下标)。"""
    index = mask.reshape(-1).nonzero(as_tuple=True)[0]
    if index.numel() == 0:
        return z, None, index
    delta = head(feature[index], context[index])
    scores = z.clone()
    scores.index_add_(0, index, delta.to(scores.dtype))
    return scores, delta, index


def baseline_scores(probability, eps=1e-12):
    """概率累加基准：平均概率的对数（argmax 与原预测一致）。"""
    mass = probability.sum(-1)
    if not bool((mass > 0).all()):
        raise ValueError("存在没有被任何片段覆盖的点，无法建立概率基准")
    return torch.log(probability.clamp_min(eps))


def merge_origin(probability, feature, mask, uv, inverse):
    """片段累加后的逐点量按原始点号聚合（``inverse`` 来自 test voxelize）。"""
    inverse = torch.as_tensor(inverse, dtype=torch.long)
    return {"probability": probability[inverse], "feature": feature[inverse],
            "mask": mask.reshape(-1)[inverse], "uv": uv.reshape(-1, 2)[inverse]}


def correction_counts(baseline_prediction, corrected_prediction, label):
    """改对 / 改错 / 净改对（docs/RESEARCH_PLAN.md §23.5 口径）与改变点数。"""
    baseline = np.asarray(baseline_prediction).reshape(-1)
    corrected = np.asarray(corrected_prediction).reshape(-1)
    target = np.asarray(label).reshape(-1)
    if not (len(baseline) == len(corrected) == len(target)):
        raise ValueError("基准/修正/标签点数不一致")
    valid = target >= 0
    changed = (baseline != corrected) & valid
    fixed = changed & (corrected == target) & (baseline != target)
    broken = changed & (corrected != target) & (baseline == target)
    drifted = changed & (baseline != target) & (corrected != target)
    return {"baseline_wrong_points": int(((baseline != target) & valid).sum()),
            "changed_points": int(changed.sum()),
            "corrected_points": int(fixed.sum()), "harmed_points": int(broken.sum()),
            "net_corrected_points": int(fixed.sum() - broken.sum()),
            "wrong_to_other_wrong_points": int(drifted.sum())}


def mask_statistics(mask, label):
    """锥内（合格投影）/ 锥外（无合格投影）与可修正点数。"""
    mask = np.asarray(mask).reshape(-1).astype(bool)
    target = np.asarray(label).reshape(-1)
    valid = target >= 0
    return {"correctable_points": int((mask & valid).sum()),
            "correctable_points_all": int(mask.sum()),
            "outside_points": int((~mask & valid).sum()),
            "projection_coverage_pct": float(100.0 * (mask & valid).sum() / max(int(valid.sum()), 1))}
