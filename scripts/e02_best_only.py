"""Read the E02 training receipts. Only --eval runs best/clean/tta1 on GPU 0.

Run from the server repository root. Never launch a trainer or edit queue state.
The evaluation copy is built from the original Git object, independent of HEAD.
"""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import zipfile

SOURCE = "84390cb6ac9500e3cc4e03c7f56032135e3152bf"
RUN = "E02_s1_f05a_v3_r01"
ENTRY = "full_training/experiments/fusion/point_independent_correction/evaluate.py"
HEADS = ("fused", "point_head", "closed_vision")
# frame_outputs constructs these three statistics as CPU float64 tensors.
# Leave its predictions, vote selection, masks and metrics untouched.
CHANGES = (
    ('outputs["layer_rows"].astype(np.int64)', 'outputs["layer_rows"].detach().cpu().numpy().astype(np.int64)'),
    ('outputs["layer_valid"].astype(np.int64)', 'outputs["layer_valid"].detach().cpu().numpy().astype(np.int64)'),
    ('gate_hist += outputs["gate_hist"]', 'gate_hist += outputs["gate_hist"].detach().cpu().numpy()'),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixed_source(original):
    text = original
    for old, new in CHANGES:
        require(text.count(old) == 1, f"冻结源码与预期不符，停止处理 {old}")
        text = text.replace(old, new)
    compile(text, ENTRY, "exec")
    return text


def inspect_training(run, config):
    c, cfg = read(run / "completion.json"), read(config)
    v3, body = cfg["v3"], cfg["protocol"]
    require(c["status"] == "completed" and c["full_protocol"] is True
            and c["completed_epochs"] == 50, "未确认完整 50 轮，禁止补评")
    require(c["run_id"] == cfg["id"] == v3["run_id"] == RUN and v3["enabled"]
            and v3["slot"] == "E02" and v3["train_view"] == "six"
            and c["protocol_hash"] == v3["protocol_hash"] and c["protocol_hash"],
            "训练回执、配置或六路协议不匹配")
    best = c["roles"]["best"]
    weight = run / "model/model_best.pth"
    require(best["weight_hash"] and best["epoch"] == c["best_epoch"]
            and weight.is_file() and weight.stat().st_size > 0, "最佳权重或选模记录缺失")
    print("训练 50/50，最佳轮次", best["epoch"], "普通验证 mIoU", best["validation"].get("miou_pct"))
    print("原配置", {k: body.get(k) for k in ("batch_size", "gpus", "global_batch_size", "seed", "amp")})
    with (run / "epochs.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require([int(row["epoch"]) for row in rows] == list(range(1, 51)), "轮次记录有缺失、重复或乱序")
    for lo, hi in ((1, 38), (27, 38), (39, 50)):
        block = rows[lo - 1:hi]
        peaks = [int(x["peak_bytes_rank0"]) / 2**30 for x in block]
        steps = sorted({x["steps_per_rank"] for x in block})
        print(f"第 {lo}–{hi} 轮，分配峰值 GiB 最小/中位/最大 "
              f"{min(peaks):.3f}/{statistics.median(peaks):.3f}/{max(peaks):.3f}，每轮步数 {steps}")
    for i in (38, 39, 50):
        row = rows[i-1]
        print(f"ep{i}", {k: row.get(k) for k in ("global_updates", "amp_skipped", "lr_g0",
                                                "val_miou", "val_point_miou", "peak_bytes_rank0")})
    require((body["epochs"], body["gpus"], body["batch_size"], body["global_batch_size"],
             body["seed"]) == (50, 1, 12, 12, 24549500), "与 E02 原单卡配置不一致，先核对")
    return c


def verify_outputs(directory, completion):
    best = completion["roles"]["best"]
    scores = {}
    for head in HEADS:
        st = read(directory / head / "status.json")
        report = read(directory / head / "summary.json")
        meta = report["v3_weight"]
        require(st.get("status") == "completed" and st["head"] == report["head"] == head
                and st["condition"] == report["condition"] == "clean"
                and st["role"] == report["role"] == meta["role"] == "best"
                and st["tta"] == report["tta"] == meta["tta"] == 1
                and report["test_aug_count"] == 1 and report["frames"] == 6019
                and report["scenes"] == 150 and meta["run_id"] == report["run_id"] == RUN
                and meta["epoch"] == best["epoch"] and meta["weight_hash"] == best["weight_hash"]
                and meta["protocol_hash"] == completion["protocol_hash"], f"{head} 评测身份或覆盖不全")
        checks = report["comparison"]["hard_checks"]
        require(checks["outside_changes_zero"] and checks["closed_equals_point"], f"{head} 硬约束失败")
        scores[head] = report["outputs"][head]["overall"]["miou_pct"]
        require(math.isfinite(scores[head]) and 0 <= scores[head] <= 100, f"{head} 指标无效")
        if head == "fused":
            transitions = report["comparison"]["transitions"]
            n = transitions["labelled_points"]
            require(n == report["outputs"]["fused"]["overall"]["labelled_points"]
                    == report["outputs"]["point_head"]["overall"]["labelled_points"] and n == 150248550,
                    "未达到 E01 同验证集的 150,248,550 个有效原始点")
            require(sum(report["gate"]["histogram"]) == report["gate"]["count"], "门控统计计数不一致")
    require(scores["point_head"] == scores["closed_vision"], "关闭视觉与点头结果不一致")
    print("6019 帧，150 场景，三头 mIoU (%)", scores)
    print("同点纠错", transitions)
    print("回执目录", directory)


def prepare_source(repo, dest):
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=zip", SOURCE, "full_training"])
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        z.extractall(dest)
    script = dest / ENTRY
    original = script.read_text(encoding="utf-8")
    with script.open("w", encoding="utf-8", newline="\n") as f:
        f.write(fixed_source(original))
    return script


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", action="store_true", help="仅补评最佳权重，默认只读检查")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, help="新的独立补评目录，不复用旧评测目录")
    args = parser.parse_args()
    repo = args.repo.resolve()
    runs = repo / "runs"
    stage = runs / "v3_stage1_20261221_r02"
    run = stage / RUN
    config = stage / "configs" / (RUN + ".json")
    paths = repo / "configs/paths.local.json"
    out = (args.output or runs / "e02_best_clean_tta1_fix_20261227_r01").resolve()
    c = inspect_training(run, config)
    key = Path("eval/best/tta1/clean")
    for parent in (run, out):
        target = parent / key
        st = target / "fused/status.json"
        if st.is_file():
            state = read(st)
            print(target, state.get("status"), str(state.get("error", ""))[:180])
            if state.get("status") == "completed":
                verify_outputs(target, c)
                return
            require(state.get("status") == "failed", "存在未确认退出的评测，先查进程")
        require(not any((target / h / "summary.json").exists() for h in HEADS),
                "已存在部分评测结果，保留并核对")
    cfg = read(paths)
    hf = Path(cfg["hf_cache"]).expanduser()
    require(hf.is_absolute() and (hf / "hub").is_dir(), "请核对原 hf_cache 目录")
    for field in ("ditr_root", "data_root", "config", "info"):
        p = Path(cfg[field]).expanduser()
        require(p.is_absolute() and p.exists(), f"请核对路径 {field}")
    source = subprocess.check_output(["git", "-C", str(repo), "show", SOURCE + ":" + ENTRY])
    fixed_source(source.decode("utf-8"))
    print("已核对冻结提交", SOURCE, "和三处统计转换。实际权重校验由原 V3 加载器执行。")
    if not args.eval:
        queue = runs / "next_stage_20261226_r02/queue_state.json"
        if queue.is_file():
            print("旧队列记录", {k:v.get("status") for k,v in read(queue).get("tasks", {}).items()})
        try:
            gpu = subprocess.check_output(["nvidia-smi", "-i", "0",
                                           "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                                           "--format=csv,noheader"], text=True)
            print("GPU 0 当前读数", gpu.strip())
        except (OSError, subprocess.CalledProcessError):
            print("未取得 GPU 0 当前读数")
        print("只读检查结束。未启动评测或训练。")
        return
    require(not out.exists(), "补评目录已存在，保留原件。核实后可用 --output 指定新目录")
    running = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                                       "--format=csv,noheader,nounits"], text=True).strip()
    require(not running, f"GPU 0 有计算进程，未启动补评。PID {running}")
    out.mkdir(parents=True, exist_ok=False)
    entry = prepare_source(repo, out / "source")
    cmd = [sys.executable, "-B", "-u", str(entry), "--paths", str(paths), "--config", str(config),
           "--weight", str(run / "model/model_best.pth"), "--weight-role", "best",
           "--out", str(out / "eval"), "--condition", "clean", "--head", "fused", "--tta", "1", "--gpu", "0"]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0",
               HF_HOME=str(hf), HF_HUB_CACHE=str(hf / "hub"), HF_HUB_OFFLINE="1",
               NO_ALBUMENTATIONS_UPDATE="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    record = dict(training_source=SOURCE, evaluation_copy=str(entry), replacements=CHANGES, command=cmd)
    (out / "invocation.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print("仅执行 E02 best/clean/tta1，独立目录", out, flush=True)
    subprocess.run(cmd, cwd=out / "source/full_training", env=env, check=True)
    verify_outputs(out / key, c)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as err:
        sys.exit(f"E02 核查或补评未完成：{err}")
