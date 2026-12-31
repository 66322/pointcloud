"""CPU-only export of the three completed LitePT runs. No training imports or checkpoints."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

RUN = "gemini_gpu0_next_stage_20261228_r02"
ARCHIVE = Path("records/server_uploads") / RUN / "litept_50ep"
BATCH = Path("records/experiments") / RUN / "README.md"
JOBS = ("S2_litept_s_pure_50ep", "S2_litept_star_pure_50ep", "S3_litept_ditr_base_50ep")
FILES = ("completion.json", "summary.json", "status.json", "epochs.csv",
         "eval/clean/summary.json", "eval/clean/status.json",
         "telemetry/val_slices_epochs.csv", "telemetry/first_updates.jsonl",
         "telemetry/mechanism_probes.jsonl", "telemetry/trajectory.jsonl")
QUADS = ("keep_right", "wrong_to_right", "right_to_wrong", "keep_wrong")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def coverage(metrics, parts):
    slices = metrics["slices"]
    n = sum(slices[p]["labelled_points"] for p in parts)
    errors = sum(slices[p]["error_points"] for p in parts)
    check(n > 0 and 0 <= errors <= n, f"无效的覆盖分区 {parts}")
    out = dict(points=n, errors=errors, oa=round(100 * (n - errors) / n, 4),
               miou=slices[parts[0]]["miou_pct"] if len(parts) == 1 else None)
    if "transitions" in metrics:
        t = metrics["transitions"]["by_slice"]
        q = {k: sum(t[p][k] for p in parts) for k in QUADS}
        check(sum(q.values()) == n and q["keep_wrong"] + q["right_to_wrong"] == errors,
              f"两路预测变化和错误数不一致 {parts}")
        out.update(q, net_gain_points=q["wrong_to_right"] - q["right_to_wrong"])
    return out


def collect(folder, files):
    name = folder.name
    for rel in FILES:
        path = folder / rel
        check(path.is_file() and 0 < path.stat().st_size <= 5_000_000, f"缺少或异常的轻量文件 {path}")
        files[Path(name) / rel] = path.read_bytes().replace(b"\r\n", b"\n")
    def read(rel):
        return json.loads(files[Path(name) / rel])
    c = read("completion.json")
    e = read("eval/clean/summary.json")
    m = e["metrics"]
    status = read("eval/clean/status.json")
    check(c["status"] == read("status.json")["status"] == status["status"] == "completed"
          and c["experiment_id"] == e["experiment_id"] == c["config"]["id"] == name
          and c["epochs_completed"] == 50 and e["condition"] == "clean" and e["tta"] == 1
          and e["weight"] == c["best_weight"] and read("summary.json")["final_eval"] == e,
          f"{name} 训练、权重或终评未对齐")
    rows = list(csv.DictReader(files[Path(name) / "epochs.csv"].decode("utf-8-sig").splitlines()))
    check([int(r["epoch"]) for r in rows] == list(range(1, 51)), f"{name} 训练轮次不连续")
    best = max(rows, key=lambda r: float(r["origin_miou"]))
    check(int(best["epoch"]) == c["best_epoch"] and float(best["origin_miou"]) == c["best_val_origin_miou"]
          and int(rows[-1]["updates"]) == c["total_updates"], f"{name} 逐轮记录与完成记录不符")
    cfg = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    check(cfg["config"] == c["config"], f"{name} 配置不一致")
    # Preserve reproducibility fields, excluding machine identifiers, paths and the training scene list.
    env = cfg["environment"]
    keys = ("seed", "device_name", "torch_version", "cuda_version", "amp_dtype", "total_vram_gib")
    files[Path(name) / "training_environment.json"] = encode({
        "train_frames": cfg["train_frames"], "environment": {k: env[k] for k in keys if k in env}})
    with np.load(folder / "eval/clean/confusion_matrices.npz", allow_pickle=False) as z:
        scenes = z["scenes"].astype(str)
        mats, mat = z["scene_confusion"], z["overall_confusion"]
    check(scenes.shape == (150,) and len(set(scenes)) == 150 and mats.shape == (150, 16, 16)
          and mat.shape == (16, 16) and mats.dtype.kind in "iu" and mat.dtype.kind in "iu"
          and (mats >= 0).all() and np.array_equal(mats.sum(0), mat)
          and m["frames"] == 6019 and mat.sum() == m["labelled_points"] == 150248550,
          f"{name} 场景、帧、点数或混淆矩阵不一致")
    tp = np.diag(mat)
    gt, pred = mat.sum(1), mat.sum(0)
    scores = [100 * np.mean(tp / np.maximum(gt + pred - tp, 1)),
              100 * np.mean(tp[gt > 0] / gt[gt > 0]), 100 * tp.sum() / mat.sum()]
    miou, macc, oa = (round(float(x), 4) for x in scores)
    check((miou, macc, oa) == (m["origin_miou"], m["origin_macc"], m["origin_oa"])
          and miou == c["final_clean_tta1_miou"] == status["origin_miou"], f"{name} CPU 复算与终评不符")
    classes = [key[4:] for key in rows[0] if key.startswith("iou_")]
    check(len(classes) == 16 and set(classes) == set(m["per_class"]), f"{name} 类别不一致")
    files[Path(name) / "eval/clean/confusion_matrices.json"] = encode({
        "classes": classes, "scenes": scenes.tolist(), "scene_confusion": mats.tolist(),
        "overall_confusion": mat.tolist()})
    visible = coverage(m, ("fov_front", "fov_other5"))
    blind = coverage(m, ("fov_blind6",))
    check(visible["points"] + blind["points"] == int(mat.sum())
          and visible["errors"] + blind["errors"] == int(mat.sum() - tp.sum()),
          f"{name} 分区与全场统计不符")
    result = dict(experiment_id=name, best_epoch=c["best_epoch"], best_val=c["best_val_origin_miou"],
                  miou=miou, macc=macc, oa=oa, with_image=visible, without_image=blind)
    if name == JOBS[2]:
        total = m["transitions"]["overall"]
        check(all(visible[k] + blind[k] == total[k] for k in QUADS), "S3 两组变化之和与全场不符")
        result["point_head_miou"] = m["point_head_origin_miou"]
    return result, mats[scenes.argsort()].sum(2), sorted(scenes.tolist()), classes


def export(run):
    files, results = {}, []
    for name in JOBS:
        row, counts, scenes, classes = collect(run / name, files)
        if not results:
            ref = counts, scenes, classes
        check(np.array_equal(counts, ref[0]) and (scenes, classes) == ref[1:],
              f"{name} 逐场景真值或类别顺序不同")
        results.append(row)
    a, b, s = results
    check([a["miou"], b["miou"]] == [77.3807, 78.1991], "两项纯点终评与本批已回传数值不符")
    delta = s["miou"] - a["miou"]
    lines = [
        "# LitePT 两项纯点训练与 DITR 融合终评", "",
        f"批次 `{RUN}`，训练快照 `46c137077579e324c65b1db9ac1c21b4c6fab30a`。",
        "三项各训练 50 轮，使用最佳权重正常输入、单次预测。每项 150 个场景、6,019 帧、150,248,550 个有效点。",
        "下表由服务器 CPU 对已有终评混淆矩阵求和复算，结果与终评摘要核对到小数点后四位。", "",
        "| 实验 | 最佳轮 | 验证 mIoU | 终评 mIoU | mAcc | OA |",
        "|---|---:|---:|---:|---:|---:|"]
    for label, r in zip(("S2_01 LitePT-S", "S2_02 LitePT-S*", "S3_01 LitePT-S + DITR"), results):
        lines.append(f"| [{label}]({r['experiment_id']}/eval/clean/summary.json) | {r['best_epoch']} | "
                     f"{r['best_val']:.4f} | {r['miou']:.4f} | {r['macc']:.4f} | {r['oa']:.4f} |")
    lines += ["", f"S3_01 相对独立训练的 S2_01 为 **{delta:+.4f} 个百分点**。"
              f"S3_01 自身点云头的终评为 {s['point_head_miou']:.4f}，与融合输出共享骨干。", "",
              "## 按原始相机覆盖分组", "",
              "| 实验 | 分组 | 点数 | 错误数 | OA (%) | mIoU (%) | 错改对 | 对改错 | 净增正确点数 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, r in zip(("S2_01", "S2_02", "S3_01"), results):
        for group, g in (("有图像点", r["with_image"]), ("无图像点", r["without_image"])):
            score = "缺矩阵" if g["miou"] is None else f"{g['miou']:.4f}"
            transitions = " | ".join(f"{g[k]:,}" if k in g else "—"
                                     for k in ("wrong_to_right", "right_to_wrong", "net_gain_points"))
            lines.append(f"| {label} | {group} | {g['points']:,} | {g['errors']:,} | "
                         f"{g['oa']:.4f} | {score} | {transitions} |")
    lines += ["", "只要原始投影落在至少一台相机范围内，就算有图像点。纯点模型只按覆盖范围分组，推理不读图像。",
              "有图像点合并两个互斥分区的点数和错误数，再计算准确率。缺少分区混淆矩阵，无法从两项 mIoU 还原合并值。"
              "无图像点 mIoU 取自终评摘要的 `fov_blind6`。纠错统计比较 S3_01 同一权重的点云头和融合输出。", "",
              "[分组数据](cpu_metrics.json) · 每项的 `completion.json` 含训练配置，`epochs.csv` 含逐轮验证。"
              "`eval/clean/confusion_matrices.json` 保留场景和全场计数，行是真值，列是预测。"
              "只提取训练环境摘要，未上传权重、原始数据或逐点预测。", ""]
    files[Path("README.md")] = "\n".join(lines).encode()
    files[Path("cpu_metrics.json")] = encode(results)
    return files, s, delta


def publish(sync, files, s3, delta):
    def git(*args, capture=False):
        p = subprocess.run(["git", *args], cwd=sync, check=True, text=True, stdout=subprocess.PIPE if capture else None)
        return p.stdout.strip() if capture else None

    check(Path(git("rev-parse", "--show-toplevel", capture=True)).resolve() == sync.resolve()
          and git("branch", "--show-current", capture=True) == "main", "请核对结果同步目录的 main 分支")
    remote = git("remote", "get-url", "--push", "origin", capture=True).removesuffix(".git")
    check(remote in ("https://github.com/66322/pointcloud", "git@github.com:66322/pointcloud"),
          "结果同步目录的推送地址与目标仓库不符")
    check(not git("status", "--porcelain", capture=True), "结果同步目录有未提交内容，本次没有覆盖")
    git("fetch", "--quiet", "--no-tags", "--refmap=", "origin", "refs/heads/main")
    git("merge-base", "--is-ancestor", "HEAD", "FETCH_HEAD")
    git("merge", "--ff-only", "FETCH_HEAD")
    if (sync / ARCHIVE).exists():
        check(all((sync / ARCHIVE / rel).read_bytes() == data for rel, data in files.items()),
              "已有不同内容的回执，保留原件")
        print("main 已有相同的三份回执，无需重复上传。")
        return
    changes = {ARCHIVE / rel: data for rel, data in files.items()}
    marker = "待回传<!-- litept-final -->"
    for doc in (Path("docs/EXPERIMENTS.md"), Path("docs/STATUS.md"), BATCH):
        text = (sync / doc).read_text(encoding="utf-8")
        if text.count(marker) == 1:
            link = os.path.relpath(ARCHIVE / "README.md", doc.parent).replace("\\", "/")
            result = (f"[**{s3['miou']:.4f}**]({link})（最佳第 {s3['best_epoch']} 轮，"
                      f"相对 S2_01 {delta:+.4f} 个百分点）")
            changes[doc] = text.replace(marker, result).encode()
        else:
            print(f"{doc} 已变化，保留原文，请核对该页的 S3_01 行。")
    for rel, data in changes.items():
        path = sync / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    names = [rel.as_posix() for rel in changes]
    git("add", "--", *names)
    git("diff", "--cached", "--check", "--", *names)
    git("diff", "--cached", "--stat", "--", *names)
    git("commit", "-m", "Archive S2_01, S2_02 and S3_01 final metrics with CPU checks", "--", *names)
    head = git("rev-parse", "HEAD", capture=True)
    git("push", "origin", head + ":refs/heads/main")
    check(git("ls-remote", "origin", "refs/heads/main", capture=True).split()[0] == head,
          "远端 main 已变化，请核对上传的提交")
    print("三项终评已上传并核对 main", head)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--publish", action="store_true", help="同步至结果工作树的 main 并直接推送")
    args = parser.parse_args()
    try:
        payload, s3, delta = export(args.project / "runs" / RUN)
        print(payload[Path("README.md")].decode(), flush=True)
        if args.publish:
            publish(args.project / "pointcloud_results_sync", payload, s3, delta)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
