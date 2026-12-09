"""Compare paired diagnostics using tokens, mapping version and label counts."""
import argparse
import csv
from pathlib import Path
from .common import fresh_dir, read_json, timestamp, write_json
from .scene_metrics import SCENE_CONFUSIONS, paired_scene_summary


def suite_scene_comparisons(jobs):
    """Read admitted direct controls from the queue and compare only matching scene evidence."""
    cells = {}
    for job in jobs:
        if not job.get("scene_confusions"):
            continue
        comparisons = {**job.get("proposal_comparisons", {}), **job.get("het_comparisons", {})}
        for group in job["groups"]:
            pair = comparisons.get(group, {})
            method = pair.get("method", job["method"])
            control = pair.get("control", method)
            cells[group, job["condition"], job.get("checkpoint_epoch"), method] = (job, control)
    placebo = {job["visual_placebo"]: job for job in jobs if job.get("visual_placebo")}
    requests = [(candidate, cells.get((group, condition, epoch, control), (None, None))[0])
                for (group, condition, epoch, method), (candidate, control) in cells.items() if control != method]
    requests.extend((job, placebo.get("real")) for name, job in placebo.items() if name != "real")
    reports = []
    for candidate, reference in requests:
        row = {"candidate": candidate["id"], "reference": reference["id"] if reference else None}
        if not reference or any(job["status"] not in {"completed", "reused"} for job in (reference, candidate)):
            reports.append(dict(row, status="unavailable"))
            continue
        try:
            payloads = [read_json(Path(job["output"]) / SCENE_CONFUSIONS) for job in (reference, candidate)]
            metrics = paired_scene_summary(*payloads)
            reports.append(dict(row, status="paired", **metrics))
        except (OSError, ValueError, KeyError, TypeError) as error:
            reports.append(dict(row, status="invalid_evidence", error=str(error)))
    return reports


def compare(reference, candidate, out, *, scenes=False, permutations=0):
    reference, candidate = Path(reference), Path(candidate)
    for folder in (reference, candidate):
        if read_json(folder / "status.json")["status"] != "completed":
            raise ValueError("Comparison needs two completed diagnostics")
    if scenes:
        result = paired_scene_summary(
            read_json(reference / SCENE_CONFUSIONS), read_json(candidate / SCENE_CONFUSIONS),
            permutations=permutations)
        output = fresh_dir(out)
        write_json(output / "summary.json", {"kind": "paired_scene_comparison", **result})
        write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
        return output
    ref_meta, can_meta = [read_json(x / "provenance.json") for x in (reference, candidate)]
    for field in ("label_mapping_version", "selected_tokens"):
        if ref_meta.get(field, "legacy_mapping_raw20motorcycle") != can_meta.get(
                field, "legacy_mapping_raw20motorcycle"):
            raise ValueError(f"Paired comparison mismatch: {field}")
    ref, can = [read_json(x / "summary.json") for x in (reference, candidate)]
    if ref["groups"].keys() != can["groups"].keys():
        raise ValueError("Group definitions differ")
    rows = []
    for name, old in ref["groups"].items():
        new = can["groups"][name]
        if old["target_support"] != new["target_support"] or old["all_points"] != new["all_points"]:
            raise ValueError(f"Label/group support changed: {name}")
        rows.append({
            "group": name, "labelled_points": old["labelled_points"],
            "reference_miou_fixed16_pct": old["miou_fixed16_pct"],
            "candidate_miou_fixed16_pct": new["miou_fixed16_pct"],
            "delta_miou_pp": new["miou_fixed16_pct"] - old["miou_fixed16_pct"],
        })
    output = fresh_dir(out)
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "summary.json", {
        "kind": "paired_diagnostic_comparison", "frames": ref["frames"], "groups": rows,
        "note": "No trained-method/novelty claim; inspect per-class support and full validation.",
    })
    lines = ["# Paired diagnostic comparison", "",
             f"Frames: {ref['frames']}. Same tokens, mapping version and label support.", "",
             "| Group | Reference mIoU % | Candidate mIoU % | Delta pp |",
             "|---|---:|---:|---:|"]
    lines += [f"| {r['group']} | {r['reference_miou_fixed16_pct']:.4f} | "
              f"{r['candidate_miou_fixed16_pct']:.4f} | {r['delta_miou_pp']:+.4f} |" for r in rows]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scene-confusions", action="store_true", help="Use verified per-scene original-point evidence")
    p.add_argument("--permutations", type=int, default=0, help="Optional paired scene-swap test")
    args = p.parse_args()
    if args.permutations and not args.scene_confusions:
        p.error("--permutations requires --scene-confusions")
    compare(args.reference, args.candidate, args.out, scenes=args.scene_confusions, permutations=args.permutations)


if __name__ == "__main__":
    main()
