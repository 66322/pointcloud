"""Recompute E01 from pinned Git receipts, without loading a model or contacting a server."""

import csv
import io
import json
import subprocess
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "records/analyses/e01_20261225"
E01 = "7984faa594197ed561c08f698fc4dcf58bb96def"
D0 = "8708038c44df25fec3a41cee26f3166089ae1d53"
CODE = "84390cb6ac9500e3cc4e03c7f56032135e3152bf"
RUN = "E01_s1_d0_v3_r01"
CONDITIONS = ("clean", "only_front", "none")
REGIONS = ("front", "other", "outside")
LABELS = ("barrier bicycle bus car construction_vehicle motorcycle pedestrian "
          "traffic_cone trailer truck driveable_surface other_flat sidewalk terrain "
          "manmade vegetation").split()


def require(ok, where):
    if not ok:
        raise ValueError(f"Inconsistent receipt at {where}")


def receipts(commit, prefix):
    # Read tracked files only. No working-tree checkout or archive extraction.
    data = subprocess.check_output(["git", "archive", "--format=tar", f"{commit}:{prefix}"], cwd=ROOT)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for entry in archive:
            if entry.isfile():
                raw = archive.extractfile(entry).read().decode("utf-8")
                files[entry.name] = json.loads(raw) if entry.name.endswith(".json") else raw
    return files


def metrics(m):
    tp = m.diagonal(axis1=-2, axis2=-1)
    actual, predicted = m.sum(-1), m.sum(-2)
    # V3 keeps 16 classes including a zero if the union is empty.
    iou = 100 * tp / np.maximum(1, actual + predicted - tp)
    return (iou.mean(-1), (100 * tp / np.maximum(1, actual)).mean(-1),
            100 * tp.sum(-1) / m.sum((-2, -1)), iou)


def validate(m, report, name):
    miou, macc, oa, iou = metrics(m)
    require(m.sum() == report["labelled_points"], name)
    np.testing.assert_allclose([miou, macc, oa], [report[k] for k in
                               ("miou_pct", "macc_pct", "oa_pct")], atol=1e-8, rtol=0, err_msg=name)
    for i, label in enumerate(LABELS):
        c = report["per_class"][label]
        require(c["tp"] == m[i, i] and c["support"] == m[i].sum()
                and c["predicted"] == m[:, i].sum() and abs(iou[i] - c["iou_pct"]) < 1e-8, name + label)


def training(files):
    done, train = files["completion.json"], files["summary.json"]
    require(done["status"] == train["training_status"] == files["status.json"]["status"]
            == "completed" and done["run_id"] == train["run_id"] == RUN
            and done["identity"]["code_commit"] == CODE and done["model"] == "D0-V3"
            and done["seed"] == 24549500 and done["completed_epochs"] == 50
            and done["protocol_hash"] == train["protocol_hash"], "training")
    epochs = list(csv.DictReader(io.StringIO(files["epochs.csv"])))
    require([int(e["epoch"]) for e in epochs] == list(range(1, 51)), "epochs")
    for e in epochs:
        require(int(e["val_frames"]) == 6019 and int(e["global_updates"]) + int(e["amp_skipped"])
                == int(e["epoch"]) * 2344, e["epoch"])
    best = max(epochs, key=lambda e: float(e["val_miou"]))
    for role, e in [("best", best), ("last", epochs[-1])]:
        require(done[role + "_epoch"] == int(e["epoch"]) and
                done[role + "_validation"]["miou_pct"] == float(e["val_miou"])
                and done[role + "_weight_hash"] == train[role + "_weight_hash"], role)
    trajectory = [json.loads(row) for row in files["trajectory.jsonl"].splitlines()]
    require(files["first_step.json"]["status"] == "passed" and
            trajectory[-1]["updates"] == done["updates"] == int(epochs[-1]["global_updates"])
            and trajectory[-1]["attempts"] == done["attempts"] == 117200
            and all(np.isfinite(step["loss"]) for step in trajectory), "trajectory")
    print("Epochs, best, updates, sampled steps:", len(epochs), best["epoch"], done["updates"], len(trajectory))
    print("Train/validation hours, peak GiB:", *(sum(float(e[k]) for e in epochs)/3600
          for k in ("train_seconds", "val_seconds")), max(int(e["peak_bytes_rank0"]) for e in epochs)/2**30)
    return done


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def main():
    files = receipts(E01, f"v3_stage1_20261221_r02/{RUN}")
    old = receipts(D0, "records/server_uploads/20261218_core/20261221_022518_419395_UTC/20261218_core/D0/eval_single")
    done = training(files)
    scenes, regions, summary, classes = {}, {}, [], []
    tokens = None
    for role, tta in [("last", 1), ("best", 1), ("last", 10), ("D0_best", 1)]:
        for view in CONDITIONS:
            key = f"{role}/tta{tta}/{view}"
            if role == "D0_best":
                d = old[view + "/summary.json"]
                require(d["run_id"] == "ditr_d0_nuscenes_50ep" and d["best_epoch"] == 42, key)
            else:
                base = f"eval/{key}/main/"
                d, status = files[base+"summary.json"], files[base+"status.json"]
                w = d["v3_weight"]
                require(status["status"] == "completed" and status["condition"] == view
                        and status["head"] == d["head"] == "main" and status["tta"] == tta
                        and status["role"] == d["role"] == d["weight_role"] == w["role"] == role
                        and status["test_aug_count"] == w["tta"] == tta
                        and w["weight_hash"] == done[role+"_weight_hash"]
                        and w["epoch"] == d["epoch"] == done[role+"_epoch"]
                        and d["run_id"] == w["run_id"] == RUN and w["seed"] == done["seed"]
                        and d["protocol"]["v3"]["code_commit"] == CODE
                        and w["protocol_hash"] == done["protocol_hash"] and d["skipped_vision"] is False, key)
            require(d["frames"] == d["timing"]["frames"] == 6019 and d["scenes"] == 150 and d["condition"] == view
                    and len(d["tta_pipelines"]) == d["test_aug_count"] == d["tta"] == tta, key)
            tokens = tokens or sorted(d["scene_confusion"])
            require(sorted(d["scene_confusion"]) == tokens and len(tokens) == 150, key)
            scene = np.asarray([d["scene_confusion"][t] for t in tokens]).reshape(150, 16, 16)
            require(scene.dtype.kind in "iu" and (scene >= 0).all(), key)
            scenes[key] = scene
            np.testing.assert_array_equal(scene.sum(-1), scenes["last/tta1/clean"].sum(-1))
            total = scene.sum(0)
            require(total.sum() == 150248550, key)
            validate(total, d["overall"], key)
            parts = {"all": total}
            if role != "D0_best":
                reg = np.asarray([d["regions"][x] for x in REGIONS])
                require(reg.shape == (3, 16, 16) and reg.dtype.kind in "iu" and (reg >= 0).all(), key)
                np.testing.assert_array_equal(reg.sum(0), total)
                regions[key] = reg
                np.testing.assert_array_equal(reg.sum(-1), regions["last/tta1/clean"].sum(-1))
                parts.update(zip(REGIONS, reg))
            for group, m in parts.items():
                miou, macc, oa, iou = metrics(m)
                row = dict(setting=key, group=group, points=m.sum(), miou=miou, macc=macc, oa=oa,
                           correct=m.trace(), seconds="", peak_bytes="")
                if group == "all":
                    row.update(seconds=d["timing"]["total_seconds"], peak_bytes=d["peak_gpu_bytes"])
                summary.append(row)
                for i, label in enumerate(LABELS):
                    classes.append(dict(setting=key, group=group, label=label, iou=iou[i],
                                        tp=m[i,i], fp=m[:,i].sum()-m[i,i], fn=m[i].sum()-m[i,i],
                                        support=m[i].sum(), scenes_with_gt=(scene[:,i,:].sum(-1)>0).sum()
                                        if group == "all" else ""))
            for groups in [("dist_0_20", "dist_20_40", "dist_40_plus"), ("boundary", "interior")]:
                for i, label in enumerate(LABELS):
                    items = [d["strata"][g]["per_class"][label] for g in groups]
                    require(sum(r["support"] for r in items) == total[i].sum()
                            and sum(r["tp"] for r in items) == total[i,i]
                            and sum(r["predicted"] for r in items) == total[:,i].sum(), key + label)
            for group in ("dist_0_20", "dist_20_40", "dist_40_plus", "boundary", "interior"):
                r = d["strata"][group]
                summary.append(dict(setting=key, group=group, points=r["labelled_points"],
                                    miou=r["miou_pct"], macc=r["macc_pct"], oa=r["oa_pct"],
                                    correct=sum(c["tp"] for c in r["per_class"].values())))
    # Match V3 decision.py. Use the same scene multiplicities for all comparisons.
    draws = np.random.Generator(np.random.PCG64(20261101)).integers(0, 150, size=(2000, 150))
    weights = np.stack([np.bincount(draw, minlength=150) for draw in draws])
    scores = {}
    for key, scene in scenes.items():
        total = scene.sum(0)
        boot = (weights @ scene.reshape(150, -1)).reshape(-1, 16, 16)
        scores[key] = metrics(total)[0], metrics(boot)[0], metrics(total - scene)[0]
    pairs = []
    for role in ["last/tta1", "best/tta1", "last/tta10"]:
        for left, right in [("only_front","clean"), ("none","clean"), ("only_front","none")]:
            pairs.append((f"{role}/{left}", f"{role}/{right}"))
    for view in CONDITIONS:
        for left, right in [("best/tta1","last/tta1"), ("last/tta10","last/tta1"), ("best/tta1","D0_best/tta1")]:
            pairs.append((f"{left}/{view}", f"{right}/{view}"))
    paired = []
    for left, right in pairs:
        delta, boot, loo = [x-y for x,y in zip(scores[left], scores[right])]
        low, high = np.quantile(boot, [.025, .975])
        paired.append(dict(left=left, right=right, delta_pp=delta, low95=low, high95=high,
                           loo_min=loo.min(), loo_max=loo.max()))
    # Largest absolute increases in off-diagonal counts. No individual point pairing.
    errors = []
    left, right = "last/tta1/clean", "last/tta1/only_front"
    for group, clean, front in [
        ("all", scenes[left].sum(0), scenes[right].sum(0)),
        ("outside", regions[left][2], regions[right][2]),
    ]:
        changes = front - clean
        np.fill_diagonal(changes, 0)
        for pos in np.argsort(-changes.ravel(), kind="stable")[:10]:
            i, k = np.unravel_index(pos, changes.shape)
            errors.append(dict(group=group, truth=LABELS[i], prediction=LABELS[k],
                               clean=clean[i, k], only_front=front[i, k], increase=changes[i, k]))
    OUT.mkdir(parents=True, exist_ok=True)
    write("errors.csv", errors)
    write("metrics.csv", summary)
    write("classes.csv", classes)
    write("paired.csv", paired)
    print("Validated 9 E01 and 3 historical D0 evaluations. Wrote", len(paired), "contrasts.")


if __name__ == "__main__":
    main()
