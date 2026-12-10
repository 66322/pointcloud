"""缺失模态解码（B19）：AdaMM 式不共享解码头 + MST-KDNet 式 Z-score 蒸馏。

从原 mechanisms.py 拆出（2026-12-10）：本文件只负责"缺失帧怎么解码"这一问，
对应独立实验 ../missing_modality_decoding/（有自己的配置与训练/评测入口）。
"""
from torch import nn
from torch.nn import functional as F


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
