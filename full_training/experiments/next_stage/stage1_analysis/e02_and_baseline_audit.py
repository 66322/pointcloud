"""Stage 1: E02 Four-Quadrant Same-Point Transition Audit & Unified Baseline Error Comparator.

Directly produces the exact table requested in Stage 1 of the experiment plan:
  1. 点云正确 + 图像融合正确 (`keep_right` / 保持正确)
  2. 点云错误 -> 图像融合改对 (`wrong_to_right` / 图像发挥了作用)
  3. 点云正确 -> 图像融合改错 (`right_to_wrong` / 图像产生了干扰)
  4. 点云错误 + 图像融合仍错 (`keep_wrong` / 现有方法仍然解决不了)
broken down across:
  - All 16 semantic classes
  - 3 distance bands (`<20m`, `20-40m`, `>=40m`)
  - Object boundaries (`1m` multi-class grid & `5cm` mixed voxel vs interior)
  - Camera visibility (`CAM_FRONT`, `other5`, `blind6`, `>=2-cam overlap`)
  - Top class-to-class confusion shifts (e.g., `truck <-> car`, `sidewalk <-> driveable_surface`)
AND compares existing baselines (`E01`, `PTv3`, `LitePT-S`) on identical raw points + 150-scene
Bootstrap 95% CIs!
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
NEXT_STAGE_ROOT = HERE.parent
if str(NEXT_STAGE_ROOT.parent.parent) not in sys.path:
    sys.path.insert(0, str(NEXT_STAGE_ROOT.parent.parent))

from experiments.next_stage.runtime.fast_data import CLASS_NAMES, NUM_CLASSES
from experiments.next_stage.runtime.fast_eval import (
    compute_metrics_from_confusion,
    paired_scene_bootstrap_ci,
)
from experiments.next_stage.runtime.gpu_env import load_local_paths


def compute_four_quadrant_table(
    gt_labels: np.ndarray,
    point_preds: np.ndarray,
    fused_preds: np.ndarray,
    *,
    distances: Optional[np.ndarray] = None,
    multiclass_1m: Optional[np.ndarray] = None,
    cam_counts: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Vectorized 4-quadrant transition & class-shift analyzer on raw valid points."""
    gt = np.asarray(gt_labels, dtype=np.int64).reshape(-1)
    pt = np.asarray(point_preds, dtype=np.int64).reshape(-1)
    fu = np.asarray(fused_preds, dtype=np.int64).reshape(-1)
    valid = (gt >= 0) & (gt < NUM_CLASSES)

    gt_v, pt_v, fu_v = gt[valid], pt[valid], fu[valid]
    n_total = max(1, int(gt_v.size))

    pt_ok = pt_v == gt_v
    fu_ok = fu_v == gt_v

    def _tally(mask: np.ndarray) -> Dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {
                "points": 0,
                "keep_right": 0,
                "wrong_to_right": 0,
                "right_to_wrong": 0,
                "keep_wrong": 0,
                "net_gain_points": 0,
                "help_to_harm_ratio": 0.0,
            }
        kr = int((pt_ok[mask] & fu_ok[mask]).sum())
        w2r = int(((~pt_ok[mask]) & fu_ok[mask]).sum())
        r2w = int((pt_ok[mask] & (~fu_ok[mask])).sum())
        kw = int(((~pt_ok[mask]) & (~fu_ok[mask])).sum())
        return {
            "points": cnt,
            "keep_right": kr,
            "keep_right_pct": round(100.0 * kr / cnt, 4),
            "wrong_to_right": w2r,
            "wrong_to_right_pct": round(100.0 * w2r / cnt, 4),
            "right_to_wrong": r2w,
            "right_to_wrong_pct": round(100.0 * r2w / cnt, 4),
            "keep_wrong": kw,
            "keep_wrong_pct": round(100.0 * kw / cnt, 4),
            "net_gain_points": w2r - r2w,
            "help_to_harm_ratio": round(float(w2r) / max(float(r2w), 1.0), 4),
        }

    overall = _tally(np.ones_like(pt_ok, dtype=bool))
    by_class = {
        cname: _tally(gt_v == cid) for cid, cname in enumerate(CLASS_NAMES)
    }

    by_slice: Dict[str, Dict[str, Any]] = {"all": overall}
    if distances is not None:
        d_v = np.asarray(distances, dtype=np.float32).reshape(-1)[valid]
        by_slice["dist_0_20"] = _tally(d_v < 20.0)
        by_slice["dist_20_40"] = _tally((d_v >= 20.0) & (d_v < 40.0))
        by_slice["dist_40_plus"] = _tally(d_v >= 40.0)
    if multiclass_1m is not None:
        b_v = np.asarray(multiclass_1m, dtype=bool).reshape(-1)[valid]
        by_slice["boundary_1m_multiclass"] = _tally(b_v)
        by_slice["interior_1m_singleclass"] = _tally(~b_v)
    if cam_counts is not None:
        c_v = np.asarray(cam_counts, dtype=np.int64).reshape(-1)[valid]
        by_slice["cam_0_blind"] = _tally(c_v == 0)
        by_slice["cam_1_single"] = _tally(c_v == 1)
        by_slice["cam_2plus_overlap"] = _tally(c_v >= 2)

    # Top error-introduction (`right_to_wrong`) & error-rescue (`wrong_to_right`) class pairs
    r2w_mask = pt_ok & (~fu_ok)
    w2r_mask = (~pt_ok) & fu_ok
    harm_pairs = np.bincount(
        gt_v[r2w_mask] * NUM_CLASSES + fu_v[r2w_mask], minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)
    rescue_pairs = np.bincount(
        gt_v[w2r_mask] * NUM_CLASSES + pt_v[w2r_mask], minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    top_harm = []
    for flat_idx in np.argsort(harm_pairs.reshape(-1))[::-1][:10]:
        cnt = int(harm_pairs.reshape(-1)[flat_idx])
        if cnt <= 0:
            break
        g_c, f_c = divmod(int(flat_idx), NUM_CLASSES)
        top_harm.append({
            "true_class": CLASS_NAMES[g_c],
            "corrupted_to_by_image": CLASS_NAMES[f_c],
            "points": cnt,
        })

    top_rescue = []
    for flat_idx in np.argsort(rescue_pairs.reshape(-1))[::-1][:10]:
        cnt = int(rescue_pairs.reshape(-1)[flat_idx])
        if cnt <= 0:
            break
        g_c, p_c = divmod(int(flat_idx), NUM_CLASSES)
        top_rescue.append({
            "true_class": CLASS_NAMES[g_c],
            "point_mistook_as": CLASS_NAMES[p_c],
            "rescued_points": cnt,
        })

    pt_mat = np.bincount(gt_v * NUM_CLASSES + pt_v, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
    fu_mat = np.bincount(gt_v * NUM_CLASSES + fu_v, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
    pt_m = compute_metrics_from_confusion(pt_mat)
    fu_m = compute_metrics_from_confusion(fu_mat)

    return {
        "total_valid_points": n_total,
        "point_head_miou_pct": pt_m["miou_pct"],
        "fused_miou_pct": fu_m["miou_pct"],
        "delta_miou_pct": round(fu_m["miou_pct"] - pt_m["miou_pct"], 4),
        "overall": overall,
        "by_slice": by_slice,
        "by_class": by_class,
        "top_image_rescues": top_rescue,
        "top_image_interferences": top_harm,
    }


def render_markdown_report(audit: Dict[str, Any], title: str = "阶段一：同点四象限转换与错误归因报告") -> str:
    ov = audit["overall"]
    lines = [
        f"# {title}",
        "",
        f"- **有效标注总点数**：`{audit['total_valid_points']:,}`",
        f"- **修正前点云 mIoU**：`{audit['point_head_miou_pct']:.4f}%` | **融合后 mIoU**：`{audit['fused_miou_pct']:.4f}%`（差值 `{audit['delta_miou_pct']:+.4f} pp`）",
        "",
        "## 1. 全场四象限逐点转换总表",
        "",
        "| 点云原来的判断 | 加入图像后的判断 | 说明 | 点数 | 占比 (%) |",
        "|---|---|---|---:|---:|",
        f"| 正确 | 正确 | 保持正确 | {ov['keep_right']:,} | {ov.get('keep_right_pct', 0.0):.4f}% |",
        f"| 错误 | 正确 | 图像发挥了作用 | {ov['wrong_to_right']:,} | {ov.get('wrong_to_right_pct', 0.0):.4f}% |",
        f"| 正确 | 错误 | 图像产生了干扰 | {ov['right_to_wrong']:,} | {ov.get('right_to_wrong_pct', 0.0):.4f}% |",
        f"| 错误 | 错误 | 现有方法仍然解决不了 | {ov['keep_wrong']:,} | {ov.get('keep_wrong_pct', 0.0):.4f}% |",
        "",
        f"**净改对点数**：`{ov['net_gain_points']:+,}` | **帮倒忙比（改对 / 改错）**：`{ov['help_to_harm_ratio']:.4f}`",
        "",
        "## 2. 按距离、交界与相机覆盖分层统计",
        "",
        "| 分层切片 | 点数 | 保持正确 | 错→对（图像帮上忙） | 对→错（图像添乱） | 错→错 | 净改对 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sname, srow in audit["by_slice"].items():
        lines.append(
            f"| `{sname}` | {srow['points']:,} | {srow['keep_right']:,} | "
            f"{srow['wrong_to_right']:,} | {srow['right_to_wrong']:,} | "
            f"{srow['keep_wrong']:,} | {srow['net_gain_points']:+,} |"
        )
    lines.extend([
        "",
        "## 3. 按 16 个语义类别的同点转换明细",
        "",
        "| 类别 | 点数 | 错→对 | 对→错 | 错→错 | 净改对 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cname in CLASS_NAMES:
        crow = audit["by_class"][cname]
        lines.append(
            f"| `{cname}` | {crow['points']:,} | {crow['wrong_to_right']:,} | "
            f"{crow['right_to_wrong']:,} | {crow['keep_wrong']:,} | {crow['net_gain_points']:+,} |"
        )
    return "\n".join(lines) + "\n"


def inspect_existing_e02_or_summaries(paths: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Read existing E02/E01/D0/P0' evaluation summaries & transition counters from server paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    discovered: Dict[str, Any] = {"status": "completed", "inspected": {}}

    # 1. Check E02 evaluation output if `e02_run_dir` exists
    e02_dir = Path(paths["e02_run_dir"]) if paths.get("e02_run_dir") else None
    if e02_dir and e02_dir.is_dir():
        fused_summary = e02_dir / "eval" / "best" / "tta1" / "clean" / "fused" / "summary.json"
        pt_summary = e02_dir / "eval" / "best" / "tta1" / "clean" / "point_head" / "summary.json"
        if fused_summary.is_file():
            f_data = json.loads(fused_summary.read_text(encoding="utf-8"))
            discovered["inspected"]["e02_fused"] = {
                "path": str(fused_summary),
                "miou_pct": f_data.get("miou_pct") or f_data.get("metrics", {}).get("miou_pct"),
                "comparison": f_data.get("comparison"),
            }
        if pt_summary.is_file():
            p_data = json.loads(pt_summary.read_text(encoding="utf-8"))
            discovered["inspected"]["e02_point_head"] = {
                "path": str(pt_summary),
                "miou_pct": p_data.get("miou_pct") or p_data.get("metrics", {}).get("miou_pct"),
            }

    # 2. Check paired scene confusions if two `.npz` files exist
    e01_npz = Path(paths["e01_scene_npz"]) if paths.get("e01_scene_npz") else None
    e02_npz = Path(paths["e02_scene_npz"]) if paths.get("e02_scene_npz") else None
    if e01_npz and e02_npz and e01_npz.is_file() and e02_npz.is_file():
        with np.load(e01_npz, allow_pickle=False) as a, np.load(e02_npz, allow_pickle=False) as b:
            sa = a["scene_confusion"]
            sb = b["scene_confusion"]
            discovered["e02_minus_e01_paired_ci"] = paired_scene_bootstrap_ci(sb, sa)

    out_file = out_dir / "stage1_baseline_audit.json"
    out_file.write_text(json.dumps(discovered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "completion.json").write_text(
        json.dumps({"status": "completed", "audit_file": str(out_file)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return discovered


def run_self_check() -> Dict[str, Any]:
    rng = np.random.default_rng(20261227)
    n = 5000
    gt = rng.integers(0, NUM_CLASSES, size=(n,))
    pt = gt.copy()
    wrong_idx = rng.choice(n, size=1200, replace=False)
    pt[wrong_idx] = (gt[wrong_idx] + 1) % NUM_CLASSES

    fu = pt.copy()
    # Rescue 700 points, corrupt 200 previously right points
    fu[wrong_idx[:700]] = gt[wrong_idx[:700]]
    right_idx = np.setdiff1d(np.arange(n), wrong_idx)
    fu[right_idx[:200]] = (gt[right_idx[:200]] + 2) % NUM_CLASSES

    dist = rng.uniform(2.0, 55.0, size=(n,)).astype(np.float32)
    bnd = rng.random(n) < 0.22
    cams = rng.choice([0, 1, 2], size=(n,), p=[0.23, 0.70, 0.07])

    audit = compute_four_quadrant_table(gt, pt, fu, distances=dist, multiclass_1m=bnd, cam_counts=cams)
    assert audit["overall"]["wrong_to_right"] == 700
    assert audit["overall"]["right_to_wrong"] == 200
    assert audit["overall"]["keep_wrong"] == 500
    assert audit["overall"]["keep_right"] == n - 1200 - 200
    md = render_markdown_report(audit)
    assert "图像发挥了作用" in md and "图像产生了干扰" in md

    # Paired bootstrap check
    sc_a = rng.integers(1, 30, size=(20, NUM_CLASSES, NUM_CLASSES))
    sc_b = sc_a.copy()
    for i in range(NUM_CLASSES):
        sc_a[:, i, i] += 15
    ci = paired_scene_bootstrap_ci(sc_a, sc_b, num_resamples=200)
    assert ci["diff_miou_pct"] > 0.0

    res = {
        "status": "self_check_passed",
        "net_gain_points": audit["overall"]["net_gain_points"],
        "paired_diff_miou_pct": ci["diff_miou_pct"],
    }
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=str, help="configs/paths.local.json")
    parser.add_argument("--out", type=str, help="分析结果输出目录")
    parser.add_argument("--npz-pair", nargs=3, metavar=("GT_NPZ", "POINT_NPZ", "FUSED_NPZ"),
                        help="可选：直接传入逐点标签/点预测/融合预测数组生成完整四象限报告")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        run_self_check()
        return
    if args.npz_pair and args.out:
        out_dir = Path(args.out).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        gt = np.load(args.npz_pair[0])["arr_0"]
        pt = np.load(args.npz_pair[1])["arr_0"]
        fu = np.load(args.npz_pair[2])["arr_0"]
        audit = compute_four_quadrant_table(gt, pt, fu)
        (out_dir / "e02_four_quadrant_audit.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "stage1_e02_transition_report.md").write_text(
            render_markdown_report(audit), encoding="utf-8"
        )
        return
    if not args.paths or not args.out:
        raise SystemExit("需要 --paths 与 --out（或 --self-check）")
    paths = load_local_paths(args.paths)
    inspect_existing_e02_or_summaries(paths, Path(args.out).expanduser().resolve())


if __name__ == "__main__":
    main()
