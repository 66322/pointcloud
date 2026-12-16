"""Mechanism diagnostic metrics for FUSE-SPATIAL-01 & FUSE-QUAL-02 (DEPTH_STANDARD §6.2 #6, #12, #13)."""
from __future__ import annotations

from typing import Dict

import torch


@torch.no_grad()
def net_correction_breakdown(
    point_logits: torch.Tensor,
    fused_logits: torch.Tensor,
    labels: torch.Tensor,
    own_valid: torch.Tensor,
    *,
    ignore_index: int = -1,
) -> Dict[str, int]:
    """Count exact wrong->right, right->wrong, and net corrections inside vs outside visual cone."""
    valid_lbl = (labels != int(ignore_index)) & (labels >= 0)
    pt_pred = point_logits.argmax(dim=-1)
    fu_pred = fused_logits.argmax(dim=-1)
    pt_ok = pt_pred == labels
    fu_ok = fu_pred == labels

    def _stats(mask: torch.Tensor) -> Dict[str, int]:
        m = valid_lbl & mask
        w2r = int(((~pt_ok) & fu_ok & m).sum())
        r2w = int((pt_ok & (~fu_ok) & m).sum())
        return {"wrong_to_right": w2r, "right_to_wrong": r2w, "net": w2r - r2w, "points": int(m.sum())}

    in_s = _stats(own_valid)
    out_s = _stats(~own_valid)
    return {
        "in_cone_w2r": in_s["wrong_to_right"],
        "in_cone_r2w": in_s["right_to_wrong"],
        "in_cone_net": in_s["net"],
        "out_cone_w2r": out_s["wrong_to_right"],
        "out_cone_r2w": out_s["right_to_wrong"],
        "out_cone_net": out_s["net"],
        "total_net": in_s["net"] + out_s["net"],
    }


@torch.no_grad()
def gate_calibration_summary(
    gate: torch.Tensor,
    own_valid: torch.Tensor,
    point_logits: torch.Tensor,
    fused_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_bins: int = 5,
    ignore_index: int = -1,
) -> Dict[str, object]:
    """Summarize gate quantiles and accuracy across gate confidence bins (coverage-error audit)."""
    m = own_valid.bool() & (labels != int(ignore_index)) & (labels >= 0)
    if not bool(m.any()):
        return {"valid_count": 0, "gate_mean": 0.0, "bins": []}
    g = gate.reshape(-1)[m].float()
    fu_ok = (fused_logits.argmax(dim=-1)[m] == labels[m]).float()
    pt_ok = (point_logits.argmax(dim=-1)[m] == labels[m]).float()
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=g.device)
    bins = []
    for i in range(num_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        bm = (g >= lo) & (g <= hi if i == num_bins - 1 else g < hi)
        cnt = int(bm.sum())
        bins.append({
            "range": [round(lo, 2), round(hi, 2)],
            "count": cnt,
            "fused_acc": float(fu_ok[bm].mean()) if cnt else None,
            "point_acc": float(pt_ok[bm].mean()) if cnt else None,
        })
    return {
        "valid_count": int(m.sum()),
        "gate_mean": float(g.mean()),
        "gate_p10": float(torch.quantile(g, 0.10)),
        "gate_p90": float(torch.quantile(g, 0.90)),
        "bins": bins,
    }
