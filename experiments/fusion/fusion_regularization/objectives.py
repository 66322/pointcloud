"""B9–B10 融合结构：路径一致性与 MSCR 协同 —— 独立实验实现。

研究问题：图像特征注入点云网络时，"在哪儿融、怎么融、融什么"三件事互相纠缠：

  **B9 路径融合**（`b9_path_consistency`）：同时走"纯点直接预测"和"2D 融合预测"两条路，
      用路径一致性正则（`PathConsistencyLoss`，KL 散度）约束两者不跑偏；
      另有位置匹配融合（`install_position_matched_fusion`）——在编码器前或解码器后
      加同一个"可见点视觉残差"，用来对照注入位置的影响。
  **B10 结构交互**（`b10_mscr_synergy`）：MSCR 的协同损失（`MSCRSynergyLoss`）。
      直觉是：融合结果应当**好于单模态的加性平均**（synergy），且不应被单一模态主导（dominance）。
      另含 `b10_shared_private` / `b10_factorized_control`（共享-私有分解及等容量对照），
      其实现仍在调度器里（见迁移债 D8）。

**依赖**：torch + 共享原语层 `pointcloud_lab/primitives.py`（`point_validity`）。
上游编码器 API（`api.assign_image_feat`、`api.SerializedUnpooling`）通过参数注入。

⚠️ **重要结构发现**：B9–B19 的融合类机制**并没有独立模块**，而是混在一个 440 行的
`install_multimodal` 调度器里（`pointcloud_lab/phase4_multimodal.py:192-631`）。
本目录只抽出**可分离**的部分；调度器的逐行拆分见 `DISPATCHER_MAP.md`（阶段五依据）。

迁移来源：`pointcloud_lab/fusion_correspondence.py` 与 `phase4_multimodal.py`（2026-12-10，逐字复制）。
迁移期由 `tests/test_fusion_consistency.py` 守护。
"""
import torch
from torch import nn
from torch.nn import functional as F

try:  # 脚本方式（experiments/ 在 sys.path）
    from _runtime import point_validity
except ImportError:  # 包方式
    from experiments._runtime import point_validity


def masked_ce(logits, targets, mask):
    """按掩码计算交叉熵（本实验自带）。"""
    valid = mask & (targets >= 0)
    return (F.cross_entropy(logits[valid].float(), targets[valid])
            if valid.any() else logits.float().sum() * 0)


def model_result(model, logits, data, extra_loss=None):
    """统一的输出与损失组装（与训练入口的损失口径一致）。"""
    output = {"seg_logits": logits}
    if "segment" in data:
        targets = data["segment"].reshape(-1)
        loss = masked_ce(logits, targets, torch.ones_like(targets, dtype=torch.bool))
        output["loss"] = loss if extra_loss is None else loss + extra_loss
    return output


class PathConsistencyLoss(nn.Module):
    """B9: PathFusion-inspired path consistency regularization between direct 3D and 2D-fused predictions."""

    def __init__(self, temp=2.0):
        super().__init__()
        self.temp = temp

    def forward(self, logits_fused, logits_3d_aux, valid_mask):
        if not valid_mask.any():
            return logits_fused.sum() * 0.0
        p = F.log_softmax(logits_fused[valid_mask].float() / self.temp, dim=-1)
        q = F.softmax(logits_3d_aux[valid_mask].detach().float() / self.temp, dim=-1)
        return (self.temp ** 2) * F.kl_div(p, q, reduction="batchmean")

class MSCRSynergyLoss(nn.Module):
    """B10: MSCR gradient-detached synergy loss (L_syn) + dominance loss (L_dom) on fusion head."""

    def __init__(self):
        super().__init__()

    def forward(self, logits_fused, logits_lidar, logits_img, targets, observed=None):
        valid = targets >= 0
        if observed is not None:
            valid = valid & observed
        if not valid.any():
            return logits_fused.sum() * 0.0
        lf, ll, li, y = logits_fused[valid].float(), logits_lidar[valid].detach().float(), logits_img[valid].detach().float(), targets[valid]
        ce_f = F.cross_entropy(lf, y, reduction="none")
        ce_l = F.cross_entropy(ll, y, reduction="none")
        ce_i = F.cross_entropy(li, y, reduction="none")
        additive = F.cross_entropy((ll + li) / 2, y, reduction="none")
        weight = torch.sigmoid(additive - .5)
        synergy = torch.relu(ce_f - additive + .05)
        dominance = torch.relu(ce_f - torch.minimum(ce_l, ce_i))
        return (weight * (synergy + .5 * dominance)).mean()

def validate_fusion_layers(backbone, api):
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"Expected four DITR decoder injection stages, found {len(stages)}")
    return stages


def install_position_matched_fusion(model, api, *, encoder):
    """Add the same visible-point visual residual before the encoder or after the decoder."""
    backbone = model.backbone
    width = min(16, model.seg_head.in_features)
    projection = nn.Sequential(nn.LayerNorm(backbone.img_enc.output_channels),
                               nn.Linear(backbone.img_enc.output_channels, width, bias=False))
    nn.init.normal_(projection[1].weight, std=.001)
    model.add_module("lab_phase4", projection)
    original_assign = api.assign_image_feat

    def assign(data, maps, patch, missing=None):
        data["lab_position_support"] = point_validity(data, maps, patch).any(1)
        return original_assign(data, maps, patch, missing)

    def inject(point):
        values, features = point.image_feat, point.feat
        residual = projection(values).masked_fill(~point["lab_position_support"][:, None], 0)
        point.feat = features + F.pad(residual.to(features.dtype), (0, features.shape[-1] - width))
        if "sparse_conv_feat" in point:
            point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point

    api.assign_image_feat = assign
    if encoder:
        backbone.enc.register_forward_pre_hook(lambda _, inputs: (inject(inputs[0]),))
    else:
        backbone.dec.register_forward_hook(lambda _, _inputs, point: inject(point))
