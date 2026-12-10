"""B15–B20 鲁棒性：质量漂移、证据融合、冲突交互、缺失模态与校准 —— 独立实验实现。

研究问题：多模态系统在"模态不可靠"和"模态缺失"两类退化下怎么不崩。这条线有六个子问题：

  **B15 质量与证据**：`UPFuseDriftHead`（2D 漂移预测，用合成特征漂移做监督）、
      `DynamicEvidentialFusion`（Dirichlet 证据融合：aleatoric/epistemic 分解）、
      `dirichlet_uncertainty`（不确定性换算）。
  **B16 优化平衡**：`mmpareto_grad_balance`（多模态帕累托梯度平衡，
      避免一个模态的梯度压死另一个）、`check_trainable_branches`（可训练分支核对）。
  **B17 双向冲突**：`TrueBidirectionalInteraction`（点→图、图→点双向交互，
      冲突时重建/抑制/拒止三档）。
  **B18 缺失鲁棒**：`SimMLMMoFeLoss`（缺失模态混合专家损失，训练期模拟缺失）。
  **B19–B20 缺失解码与校准**：`UnsharedMissingDecoder`（缺失帧专用解码头）、
      `MMALTSCalibrator`（按相机难度与保留掩码做多模态自适应温度校准）。

**只依赖 torch**，不导入 `pointcloud_lab` —— 本模块零内部依赖，整条线可一次性迁完。

迁移来源：`pointcloud_lab/quality_missing.py`（2026-12-10，逐字复制，计算逻辑未改）。
迁移期由 `tests/test_quality_missing_consistency.py` 守护（参数结构、辅助函数数值、
代表性前向输出、缺失帧分支）。
"""
import torch
from torch import nn
import torch.nn.functional as F

class UPFuseDriftHead(nn.Module):
    """B15: Lightweight 2D drift predictor U(u,v) supervised by synthetic feature drift ||F_clean - F_corrupt||."""

    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 1),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, feat):
        return self.net(feat)

    @staticmethod
    def drift_loss(pred_u, feat_clean, feat_corrupt):
        with torch.no_grad():
            diff = torch.linalg.norm(feat_clean.float() - feat_corrupt.float(), dim=1, keepdim=True)
            target = (diff / (diff.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4) + 1.0)).clamp(0.0, 1.0)
        return F.mse_loss(pred_u.float(), target)


class DynamicEvidentialFusion(nn.Module):
    """B15: Subjective Logic Dirichlet fusion comparing static scalar beta vs UP-Fuse dynamic beta(x)."""

    def __init__(self, num_classes=16, dynamic=True):
        super().__init__()
        self.num_classes = num_classes
        self.dynamic = dynamic
        if dynamic:
            self.beta_net = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 1))
        else:
            self.static_beta = nn.Parameter(torch.tensor(0.0))

    def forward(self, e_lidar, e_img, quality_u=None):
        """e_lidar, e_img: non-negative evidence (N, K)."""
        alpha_l = e_lidar.clamp_min(0.0) + 1.0
        alpha_i = e_img.clamp_min(0.0) + 1.0
        if self.dynamic:
            if quality_u is None:
                raise ValueError("Dynamic evidence fusion requires predicted drift")
            beta_i = torch.sigmoid(self.beta_net(1.0 - quality_u.float()))
        else:
            beta_i = torch.sigmoid(self.static_beta).expand(len(e_img), 1)
        # Contextual discounting on image evidence before Dempster combination
        alpha_i_disc = 1.0 + beta_i * (alpha_i - 1.0)
        s_l = alpha_l.sum(dim=-1, keepdim=True)
        s_i = alpha_i_disc.sum(dim=-1, keepdim=True)
        b_l, u_l = (alpha_l - 1.0) / s_l, self.num_classes / s_l
        b_i, u_i = (alpha_i_disc - 1.0) / s_i, self.num_classes / s_i
        # Simplified Dempster rule
        c_conflict = (b_l.sum(dim=-1, keepdim=True) * b_i.sum(dim=-1, keepdim=True) - (b_l * b_i).sum(dim=-1, keepdim=True)).clamp_max(0.99)
        denom = (1.0 - c_conflict).clamp_min(1e-4)
        b_comb = (b_l * b_i + b_l * u_i + b_i * u_l) / denom
        u_comb = (u_l * u_i) / denom
        probs = b_comb + u_comb / self.num_classes
        probs = probs / probs.sum(-1, keepdim=True)
        return probs, u_comb, beta_i


def check_trainable_branches(model):
    """B16: Verify which branches actually have trainable parameters (preventing frozen-DINO gradient illusion)."""
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    dino_trainable = [n for n in trainable if "img_enc" in n]
    return {"total_trainable_tensors": len(trainable), "dino_trainable_tensors": len(dino_trainable)}


def mmpareto_grad_balance(g_main, g_aux):
    """B16: MMPareto harmless-norm gradient rescaling when main & auxiliary gradients conflict."""
    dot = (g_main * g_aux).sum()
    if dot >= 0:
        return g_main + g_aux
    proj = g_aux - (dot / g_main.square().sum().clamp_min(1e-12)) * g_main
    return g_main + 0.5 * proj


class TrueBidirectionalInteraction(nn.Module):
    """B17: True bidirectional fusion updating BOTH 2D image tokens and 3D point features."""

    def __init__(self, channels, image_channels=None):
        super().__init__()
        image_channels = channels if image_channels is None else image_channels
        self.p2i = nn.Linear(channels, image_channels, bias=False)
        self.i2p = nn.Linear(image_channels, channels, bias=False)
        self.img_refine = nn.Conv2d(image_channels * 2, image_channels, 1)
        nn.init.zeros_(self.i2p.weight)

    def forward(self, point_feat, img_grid, pix_xy, valid_mask, *, bidirectional=True):
        """point_feat: (N, C), img_grid: (C, H, W), pix_xy: (N, 2) token coords."""
        _, h, w = img_grid.shape
        msg_grid = torch.zeros_like(img_grid)
        if not bidirectional:
            channels = self.p2i.in_features
            index = torch.arange(channels, device=img_grid.device) % img_grid.shape[0]
            msg_grid = self.p2i(img_grid[index].permute(1, 2, 0)).permute(2, 0, 1)
        elif valid_mask.any():
            px = pix_xy[valid_mask, 0].round().long().clamp(0, w - 1)
            py = pix_xy[valid_mask, 1].round().long().clamp(0, h - 1)
            cells = py * w + px
            vals = self.p2i(point_feat[valid_mask]).float()
            summed = vals.new_zeros(h * w, vals.shape[1]).index_add(0, cells, vals)
            cnt = torch.bincount(cells, minlength=h * w).clamp_min(1).float()[:, None]
            msg_grid = (summed / cnt).T.reshape_as(img_grid).to(img_grid.dtype)
        updated_img = self.img_refine(torch.cat((img_grid, msg_grid), dim=0).unsqueeze(0)).squeeze(0)
        # Read updated image grid back to valid points
        updated_point = point_feat.clone()
        if valid_mask.any():
            px = pix_xy[valid_mask, 0].round().long().clamp(0, w - 1)
            py = pix_xy[valid_mask, 1].round().long().clamp(0, h - 1)
            sampled = updated_img[:, py, px].T
            updated_point[valid_mask] = point_feat[valid_mask] + self.i2p(sampled).to(point_feat.dtype)
        return updated_point, updated_img


class SimMLMMoFeLoss(nn.Module):
    """B18: Monotonic lower-bound penalty L_MoFe-3D = max(0, L_fused - sg(L_lidar))."""

    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = weight

    def forward(self, logits_fused, logits_lidar, targets):
        valid = targets >= 0
        if not valid.any():
            return logits_fused.sum() * 0.0
        ce_f = F.cross_entropy(logits_fused[valid].float(), targets[valid], reduction="none")
        with torch.no_grad():
            ce_l = F.cross_entropy(logits_lidar[valid].float(), targets[valid], reduction="none")
        return self.weight * torch.relu(ce_f - ce_l).mean()


def dirichlet_uncertainty(evidence):
    """Expected conditional entropy and mutual information of the Dirichlet predictive."""
    alpha = evidence.float() + 1
    concentration = alpha.sum(-1, keepdim=True)
    probabilities = alpha / concentration
    total = -(probabilities * probabilities.log()).sum(-1, keepdim=True)
    aleatoric = torch.digamma(concentration + 1) - (probabilities * torch.digamma(alpha + 1)).sum(-1, keepdim=True)
    return aleatoric.clamp_min(0), (total - aleatoric).clamp_min(0)


class UnsharedMissingDecoder(nn.Module):
    """B19: AdaMM-style unshared missing-modality decoder head + MST-KDNet Z-score SLKD."""

    def __init__(self, in_channels, num_classes=16):
        super().__init__()
        self.head_full = nn.Linear(in_channels, num_classes)
        self.head_missing = nn.Linear(in_channels, num_classes)

    def forward(self, feat, is_missing_frame=False):
        return self.head_missing(feat) if is_missing_frame else self.head_full(feat)

    @staticmethod
    def slkd_loss(student_logits, teacher_logits, temp=2.0):
        """MST-KDNet Z-score standardized logit KL distillation."""
        def _zscore(x):
            mu = x.mean(dim=-1, keepdim=True)
            sd = x.std(dim=-1, keepdim=True).clamp_min(1e-5)
            return (x - mu) / sd

        s = F.log_softmax(_zscore(student_logits.float()) / temp, dim=-1)
        t = F.softmax(_zscore(teacher_logits.detach().float()) / temp, dim=-1)
        return (temp ** 2) * F.kl_div(s, t, reduction="batchmean")


class MMALTSCalibrator(nn.Module):
    """B20: Post-hoc missing-aware local temperature scaling (preserves argmax predictions 100%)."""

    def __init__(self, num_cams=6):
        super().__init__()
        self.cam_emb = nn.Linear(num_cams, 16)
        self.film = nn.Sequential(nn.Linear(17, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def temperatures(self, vds_difficulty, cam_keep_mask):
        """vds_difficulty: (N, 1), cam_keep_mask: (N, 6) or (1, 6)."""
        if cam_keep_mask.shape[0] == 1 and len(vds_difficulty) > 1:
            cam_keep_mask = cam_keep_mask.expand(len(vds_difficulty), -1)
        c = self.cam_emb(cam_keep_mask.float())
        # Scalar positive temperature >= 0.25 -> strictly preserves argmax!
        raw = self.film(torch.cat((vds_difficulty.float(), c), dim=-1))
        return F.softplus(raw) + 0.25

    def forward(self, logits, vds_difficulty, cam_keep_mask):
        temp = self.temperatures(vds_difficulty, cam_keep_mask)
        return logits.float() / temp
