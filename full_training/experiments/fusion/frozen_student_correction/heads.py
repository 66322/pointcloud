"""修正头：O / O+P / O+V / O+P+V 输出、多视角合法均值、原始点聚合与质量后调制。

结构（§6.3；六路包链不改参数量）：``128 → 64 → 16`` 两层线性，中间 GELU，含偏置，
**末层权重与偏置零初始化**，可训练参数正好 **9,296**（代码里 assert）。P/V 输入仍是
``[feature 64 ‖ context 64]``，**不拼接 valid_count** 或质量标量（质量只在 head 输出 delta 之后乘）。

输入：
- P 的上下文：同帧 1 m 内至多 8 个最近其他点的 ``h`` 均值（空邻域取 ``h`` 本身）。
- V 的上下文：六路 DINOv2 块向量（第 12/18/24 层可拼接）经训练集固定 PCA 降到 64 维；
  多视角只在**同一原始点的合法视角**上取平均：逐视角采样 → 只累加该点 mask=True 的视角 →
  除以合法视角数。不加入 ``valid_count`` 输入，固定视角/缺相机时输入维度都不变。

输出：``z + m × δ``（O 为 ``z``；O+P 加 ``δ_P``；O+V 加 ``g ⊙ δ_V``；O+P+V 加
``δ_P + g ⊙ δ_V``）。``g`` 是局部图像质量系数（标量/点），**在 head 输出 delta 之后**调制；
P 只用点上下文，不受图像质量影响。无相机/无合格投影时直接返回 ``z``。修正后不再池化、
传播、归一化或回写特征。

原始点聚合：``merge_origin`` 只把代表点的平均概率与 h 沿 ``inverse`` 回填到原始点；原始点
**自己的** mask/uv/depth/coord 由数据侧单独保存并直接用于修正（不再复制代表点属性）。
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
    if head.first.in_features != 2 * FEATURE_DIMS:
        raise ValueError(f"修正头输入维度应为 {2 * FEATURE_DIMS}，实际 {head.first.in_features}")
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


def aux_v(state, front, uv, mask, offsets, *, patch, token_hw, dims=FEATURE_DIMS,
          sampling="floor", chunk=frozen.TOKEN_CHUNK):
    """V 的图像上下文：多视角合法均值 → 训练集 PCA 降维（不白化），返回 ``[N, dims]``。

    ``front [B,V,C,h,w]``、``uv [N,V,2]``、``mask [N,V]``（该点在该视角是否合法）。只对
    ``mask[:,v]`` 为真的视角采样/累加；逐一视角在块上做 PCA 投影后累加再除以合法视角数，
    利用 PCA 的仿射线性等价于“先对合法视角 token 求均值、再做一次 PCA”，同时避免分配
    ``[N,V,C]`` 大张量。**不返回也不拼接 valid_count**；没有任何合法视角的点 context 为 0
    （其 mask 为 False，δ 本来不会被加回）。
    """
    if front.ndim == 4:
        front = front.unsqueeze(0)
    if uv.ndim == 2:
        uv = uv[:, None, :]
    if mask.ndim == 1:
        mask = mask[:, None]
    if front.ndim != 5:
        raise ValueError(f"front 应为 [B,V,C,h,w]，实际 {tuple(front.shape)}")
    if uv.ndim != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv 应为 [N,V,2]，实际 {tuple(uv.shape)}")
    mask = torch.as_tensor(mask, dtype=torch.bool, device=uv.device if torch.is_tensor(uv) else None)
    if tuple(mask.shape) != tuple(uv.shape[:2]):
        raise ValueError(f"mask 形状 {tuple(mask.shape)} 与 uv {tuple(uv.shape[:2])} 不一致")
    if uv.shape[1] != front.shape[1]:
        raise ValueError(f"uv 视角数 {uv.shape[1]} 与块向量视角数 {front.shape[1]} 不一致")
    feature_dims = int(front.shape[2])
    if int(np.asarray(state["mean"]).shape[0]) != feature_dims:
        raise ValueError(f"PCA 输入维度 {np.asarray(state['mean']).shape[0]} 与块向量通道 "
                         f"{feature_dims} 不一致（层数/PCA 契约不符，需重新拟合 PCA）")
    if int(state.get("dims", dims)) != int(dims):
        raise ValueError(f"PCA 输出维度 {state.get('dims')} 与请求 {dims} 不一致")
    count = int(uv.shape[0])
    device = front.device
    mean_param, components = pca.to_torch(state, device=device)
    total = torch.zeros((count, int(dims)), dtype=torch.float32, device=device)
    valid_count = torch.zeros(count, dtype=torch.float32, device=device)
    if count == 0:
        return total
    offsets_tensor = torch.as_tensor(offsets).reshape(-1)
    uv_cpu = uv.detach().cpu().float() if torch.is_tensor(uv) else torch.as_tensor(uv, dtype=torch.float32)
    mask_cpu = mask.detach().cpu()
    for view in range(int(front.shape[1])):
        valid = mask_cpu[:, view]
        if not bool(valid.any()):
            continue
        safe_uv = torch.where(valid[:, None], uv_cpu[:, view], torch.zeros_like(uv_cpu[:, view]))
        view_front = front[:, view:view + 1]
        for start, end, tokens in frozen.iter_token_chunks(
                view_front, safe_uv[:, None, :], offsets_tensor, view=0, patch=patch,
                token_hw=token_hw, sampling=sampling, chunk=chunk):
            block_valid = valid[start:end]
            if not bool(block_valid.any()):
                continue
            selected = tokens.float() - mean_param
            projected = selected @ components.transpose(0, 1)
            block_total = total[start:end]
            block_total[block_valid] = block_total[block_valid] + projected[block_valid]
            block_count = valid_count[start:end]
            block_count[block_valid] += 1.0
    return total / valid_count.clamp_min(1.0).unsqueeze(-1)


def apply_delta(z, delta, index, quality=None):
    """把 head 输出 delta 加到 z 的 mask 行；质量系数在 delta 之后逐点缩放（P 不传 quality）。

    ``quality`` 为 ``[N]``（原始点数）或 None；只有 ``index`` 指向的行被修改。空 index 返回
    ``z.clone()``（``corrected_scores`` 的空掩码语义仍是直接返回 ``z`` 本身）。
    """
    scores = z.clone()
    index = torch.as_tensor(index, dtype=torch.long, device=z.device).reshape(-1)
    if index.numel() == 0:
        return scores
    if delta is None:
        raise ValueError("非空 index 但 delta 为 None")
    applied = delta.to(scores.dtype)
    if quality is not None:
        q = torch.as_tensor(quality, device=scores.device, dtype=scores.dtype).reshape(-1)
        if q.numel() != z.shape[0]:
            raise ValueError(f"质量系数长度 {q.numel()} 与点数 {z.shape[0]} 不一致")
        applied = applied * q[index].unsqueeze(-1)
    scores.index_add_(0, index, applied)
    return scores


def corrected_scores(z, head, feature, context, mask, quality=None):
    """最终分数 ``z + m × δ``（V 头传 ``quality=g`` 时在 δ 之后乘 g）；返回 (scores, δ, 下标)。

    ``mask`` 可为 ``[N]`` 或 ``[N,V]``（后者取任一路合法）。空掩码直接返回 ``(z, None, index)``。
    """
    mask = torch.as_tensor(mask, dtype=torch.bool, device=z.device)
    if mask.ndim > 1:
        mask = mask.reshape(mask.shape[0], -1).any(-1)
    mask = mask.reshape(-1)
    if mask.numel() != z.shape[0]:
        raise ValueError(f"mask 长度 {mask.numel()} 与点数 {z.shape[0]} 不一致")
    index = mask.nonzero(as_tuple=True)[0]
    if index.numel() == 0:
        return z, None, index
    delta = head(feature[index], context[index])
    scores = apply_delta(z, delta, index, quality=quality)
    return scores, delta, index


def baseline_scores(probability, eps=1e-12):
    """概率累加基准：平均概率的对数（argmax 与原预测一致）。"""
    mass = probability.sum(-1)
    if not bool((mass > 0).all()):
        raise ValueError("存在没有被任何片段覆盖的点，无法建立概率基准")
    return torch.log(probability.clamp_min(eps))


def merge_origin(probability, feature, inverse):
    """只把代表点的平均概率与 h 沿 ``inverse`` 回填到原始点。

    原始点**自己的** mask / uv / depth / coord 由 ``evaluate.frame_outputs`` 从数据侧单独保存的
    原始点快照读取，绝不在这里用代表点属性沿 inverse 复制。
    """
    inverse = torch.as_tensor(inverse, dtype=torch.long)
    if probability.ndim != 2 or feature.ndim != 2:
        raise ValueError(f"probability/feature 应为二维，实际 {tuple(probability.shape)}/{tuple(feature.shape)}")
    if inverse.ndim != 1:
        raise ValueError(f"inverse 应为一维原始点映射，实际 {tuple(inverse.shape)}")
    return {"probability": probability[inverse], "feature": feature[inverse]}


def correction_counts(baseline_prediction, corrected_prediction, label, classes=CLASSES):
    """改对 / 改错 / 净改对（docs/RESEARCH_PLAN.md §23.5 口径）与改变点数；只用 0<=label<16。"""
    baseline = np.asarray(baseline_prediction).reshape(-1)
    corrected = np.asarray(corrected_prediction).reshape(-1)
    target = np.asarray(label).reshape(-1)
    if not (len(baseline) == len(corrected) == len(target)):
        raise ValueError("基准/修正/标签点数不一致")
    valid = (target >= 0) & (target < int(classes))
    changed = (baseline != corrected) & valid
    fixed = changed & (corrected == target) & (baseline != target)
    broken = changed & (corrected != target) & (baseline == target)
    drifted = changed & (baseline != target) & (corrected != target)
    return {"baseline_wrong_points": int(((baseline != target) & valid).sum()),
            "changed_points": int(changed.sum()),
            "corrected_points": int(fixed.sum()), "harmed_points": int(broken.sum()),
            "net_corrected_points": int(fixed.sum() - broken.sum()),
            "wrong_to_other_wrong_points": int(drifted.sum())}


def mask_statistics(mask, label, classes=CLASSES):
    """锥内（任一合法视角）/ 锥外（无合法视角）与可修正点数；只用 0<=label<16。"""
    mask = np.asarray(mask).reshape(len(np.asarray(mask)), -1).astype(bool)
    mask_any = mask.any(-1)
    target = np.asarray(label).reshape(-1)
    if len(mask_any) != len(target):
        raise ValueError(f"mask 点数 {len(mask_any)} 与标签点数 {len(target)} 不一致")
    valid = (target >= 0) & (target < int(classes))
    return {"correctable_points": int((mask_any & valid).sum()),
            "correctable_points_all": int(mask_any.sum()),
            "outside_points": int((~mask_any & valid).sum()),
            "valid_view_pairs": int(mask.sum()),
            "projection_coverage_pct": float(100.0 * (mask_any & valid).sum() / max(int(valid.sum()), 1))}
