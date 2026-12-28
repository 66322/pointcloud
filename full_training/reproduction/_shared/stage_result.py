"""Validate a single official training/evaluation stage before reusing its outputs."""
from __future__ import annotations

import csv
from pathlib import Path
import sys


def ready(directory: Path) -> bool:
    path = directory / "metrics.csv"
    if not path.is_file():
        return False
    stage = directory.name
    if stage == "eval":
        stage = f"eval_{directory.parent.name}"
    utonia = directory.parent.name == "R07_utonia"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(r.get("stage") != stage for r in rows):
        return False
    epochs = set()
    for row in rows:
        try:
            score = float(row.get("val_miou") or row.get("precise_miou"))
        except (TypeError, ValueError):
            return False
        if not 0 <= score <= (1 if utonia else 100):
            return False
        epochs.add(row.get("epoch"))
    if stage.startswith("eval_"):
        return bool(epochs.intersection({"precise", "final"}))
    best = directory / "model/model_best.pth"
    if not best.is_file() or not best.stat().st_size:
        return False
    if utonia:
        return all(f"{i}/50" in epochs for i in range(1, 51)) and "precise" in epochs
    if stage in ("train", "train_star"):
        return all(str(i) in epochs for i in range(1, 51))
    # VINO repeats the dataset within one outer epoch.
    return "1" in epochs


def next_action(directory: Path) -> str:
    if ready(directory):
        return "reuse"
    if (directory / "metrics.csv").exists() or any((directory / "model").glob("*.pth")):
        raise RuntimeError(f"已有部分官方结果，请核对日志和断点，拒绝覆盖: {directory}")
    return "run"


if __name__ == "__main__":
    print(next_action(Path(sys.argv[1])))
