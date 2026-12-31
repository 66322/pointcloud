"""Synthetic files only. The export must not need the dataset, a checkpoint, or a GPU."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import export_litept_results as lite


def fixture_run(root):
    classes = [f"c{i}" for i in range(16)]
    n = 150248550
    for i, (name, miou) in enumerate(zip(lite.JOBS, (77.3807, 78.1991, 81.1234))):
        d = root / name
        (d / "eval/clean").mkdir(parents=True)
        (d / "telemetry").mkdir()
        for path in lite.FILES:
            (d / path).write_text("{}\n", encoding="utf-8")
        gt = np.full(16, n // 16, dtype=np.int64)
        gt[:n % 16] += 1
        tp = np.rint(gt * 2 * miou / (100 + miou)).astype(np.int64)
        mat = np.diag(tp) + np.roll(np.diag(gt - tp), 1, axis=1)
        rest = np.diag(np.full(16, 1000, dtype=np.int64))
        mats = np.broadcast_to(rest, (150, 16, 16)).copy()
        mats[0] = mat - rest * 149
        offset = np.roll(np.arange(150), i)
        np.savez(d / "eval/clean/confusion_matrices.npz", scenes=offset.astype(str),
                 scene_confusion=mats[offset], overall_confusion=mat)
        errors = n - int(tp.sum())
        slices, trans = {}, {}
        for key, count, err in (("fov_front", 100, 25), ("fov_other5", 100, 20),
                                ("fov_blind6", n - 200, errors - 45)):
            slices[key] = dict(labelled_points=count, error_points=err, miou_pct=55.0)
            trans[key] = dict(keep_right=count - err - 7, keep_wrong=err - 2,
                              wrong_to_right=7, right_to_wrong=2)
        m = dict(frames=6019, labelled_points=n, per_class=dict.fromkeys(classes), slices=slices,
                 origin_miou=miou, origin_macc=round(float(100 * np.mean(tp / gt)), 4),
                 origin_oa=round(100 * (n - errors) / n, 4))
        if i == 2:
            m.update(point_head_origin_miou=72.0, transitions=dict(by_slice=trans, overall={
                k: sum(x[k] for x in trans.values()) for k in lite.QUADS}))
        e = dict(experiment_id=name, weight="model_best.pth", metrics=m, condition="clean", tta=1)
        c = dict(experiment_id=name, epochs_completed=50, config=dict(id=name), status="completed",
                 best_weight=e["weight"], best_epoch=50, total_updates=50, best_val_origin_miou=50.0,
                 final_clean_tta1_miou=miou)
        for path, obj in (("eval/clean/summary.json", e), ("summary.json", dict(c, final_eval=e)),
                          ("completion.json", c), ("status.json", {"status": "completed"}),
                          ("eval/clean/status.json", {"status": "completed", "origin_miou": miou}),
                          ("run_config.json", dict(config=c["config"], environment={"device_uuid": "private"},
                                                   train_frames=28130))):
            (d / path).write_bytes(lite.encode(obj))
        header = "epoch,updates,origin_miou," + ",".join("iou_" + k for k in classes)
        rows = [f"{j},{j},{j}" + ",0" * 16 for j in range(1, 51)]
        (d / "epochs.csv").write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")


def test_cpu_export(tmp_path):
    fixture_run(tmp_path)
    (tmp_path / "E6_1_camera_failure_50ep").mkdir()
    (tmp_path / lite.JOBS[0] / "model_best.pth").write_bytes(b"not a model")
    files, s, delta = lite.export(tmp_path)
    assert delta == pytest.approx(3.7427)
    assert s["with_image"]["miou"] is None
    assert s["with_image"]["oa"] == 77.5
    assert s["with_image"]["net_gain_points"] == 10
    assert s["without_image"]["miou"] == 55.0
    assert len(json.loads(files[Path("cpu_metrics.json")])) == 3
    assert all("E6_1" not in str(p) and p.suffix not in (".npz", ".pth") for p in files)
    assert b"private" not in b"".join(files.values())


def test_inconsistent_final_score(tmp_path):
    fixture_run(tmp_path)
    path = tmp_path / lite.JOBS[0] / "completion.json"
    c = json.loads(path.read_bytes())
    c["final_clean_tta1_miou"] = 50
    path.write_bytes(lite.encode(c))
    with pytest.raises(ValueError, match="CPU"):
        lite.export(tmp_path)
