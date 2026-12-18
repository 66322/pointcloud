#!/usr/bin/env python3
"""Collect recorded validation, evaluation and failure data without loading weights."""
import argparse
import csv
import json
from pathlib import Path


FIELDS = (
    "job", "batch_status", "summary_status", "condition", "tta", "frames",
    "best_epoch", "best_miou", "best_sparse_miou", "best_selection_px",
    "miou", "macc", "oa", "head_off_miou", "sparse_miou",
    "input_error_px", "fitted_error_px", "rejection_pct", "wall_seconds",
    "peak_gpu_mb", "summary_path", "model_best", "error",
)


def read_json(path):
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"error": f"{path}: {error}"}


def find_jobs(batch):
    """Group summaries by launcher job, including exports without job_records."""
    records = batch / "job_records"
    jobs = {p.name: [] for p in records.glob("*") if p.is_dir()}
    for run in sorted(batch.iterdir()):
        if not run.is_dir() or run == records:
            continue
        summary = run / "summary.json"
        if summary.is_file():
            jobs[run.name] = [summary]
        elif (run / "status.json").exists() or (run / "model").is_dir():
            jobs.setdefault(run.name, [])
        for folder in sorted(run.glob("eval*")):
            if folder.is_dir():
                # Both point-cloud TTA settings are produced by the same eval job.
                suffix = "-eval-single" if folder.name == "eval_single" else "-eval"
                jobs.setdefault(run.name + suffix, []).extend(sorted(folder.rglob("summary.json")))
    for name, paths in sorted(jobs.items()):
        record = records / name
        if not paths:
            paths = sorted(record.rglob("summary.json"))
        yield name, read_json(record / "batch_status.json"), paths or [None]


def result_rows(batch, job, status, path):
    run = batch / job.removesuffix("-eval-single").removesuffix("-eval")
    folder = path.parent if path else batch / job
    summary = read_json(path) if path else {}
    state = read_json(folder / "status.json")
    validation = summary.get("best_validation") or summary.get("weight_validation") or {}
    model = summary.get("weight") or summary.get("checkpoint") or summary.get("best_checkpoint")
    if not model:
        for root in (run, batch / "job_records" / job):
            model = next(root.glob("**/model_best.pth"), None)
            if model:
                break
    metrics = summary.get("origin_head_on") or summary.get("overall") or summary
    if (folder / "metrics.json").is_file():
        metrics = read_json(folder / "metrics.json")
    frames = summary.get("frames")
    reason = status.get("error") or state.get("error") or summary.get("error") or metrics.get("error")
    if not reason and status.get("status") == "blocked":
        reason = ", ".join(status.get("missing", []) + status.get("dependencies", [])) or "blocked"
    row = {
        "job": job, "batch_status": status.get("status", "missing"),
        "summary_status": summary.get("status", state.get("status")),
        "condition": summary.get("condition"), "tta": summary.get("test_aug_count"),
        "frames": frames.get("selected") if isinstance(frames, dict) else frames,
        "best_epoch": summary.get("best_epoch", summary.get("weight_epoch")),
        "best_miou": summary.get("best_validation_miou", validation.get("miou_pct")),
        "best_sparse_miou": validation.get("sparse_miou_pct"),
        "best_selection_px": summary.get("best_selection_px"),
        "miou": metrics.get("miou_pct"), "macc": metrics.get("macc_pct"), "oa": metrics.get("oa_pct"),
        "head_off_miou": summary.get("origin_head_off", {}).get("miou_pct"),
        "sparse_miou": metrics.get("sparse_miou_pct"),
        "wall_seconds": summary.get("wall_seconds", summary.get("seconds", summary.get("timing", {}).get("total_seconds"))),
        "peak_gpu_mb": summary.get("peak_gpu_mb"), "summary_path": str(path) if path else None,
        "model_best": str(model) if model else None, "error": reason,
    }
    if not summary.get("evaluation"):
        yield row
        return
    for split, group in summary["evaluation"].items():
        for condition, result in group["conditions"].items():
            variants = result["variants"]
            yield {
                **row, "condition": f"{split}/{condition}", "frames": result.get("frames"),
                "input_error_px": variants["input"]["truncated_error"]["mean"],
                "fitted_error_px": variants["fitted"]["truncated_error"]["mean"],
                "rejection_pct": variants["fitted"].get("rejection_rate_pct"),
            }


def collect(batch):
    return [row for job, status, paths in find_jobs(batch)
            for path in paths for row in result_rows(batch, job, status, path)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="CSV destination, default <batch>/core_results.csv")
    args = parser.parse_args()
    batch = args.batch.expanduser().resolve()
    if not batch.is_dir():
        parser.error(f"找不到批次目录 {batch}")
    rows = collect(batch)
    out = (args.out or (batch / "core_results.csv")).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    json_out = out.with_suffix(".json")
    json_out.write_text(json.dumps({"batch": str(batch), "rows": rows},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"collected={len(rows)} csv={out} json={json_out}")


if __name__ == "__main__":
    main()
