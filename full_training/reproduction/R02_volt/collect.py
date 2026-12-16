"""R02 Volt：把官方日志解析成逐轮 ``metrics.csv``（公共列 + Volt 专项列）。

格式来自固定 commit 的官方代码（2026-12-15 联网核对，与 R01 同一套 Pointcept 训练/评测框架）：

- 每个迭代一行（``pointcept/engines/hooks/misc.py`` InformationWriter + IterationTimer）::

    Train: [1/50][1/1758] Data 0.123 (0.123) Batch 0.456 (0.456) Remain 06:12:33 loss: 2.3456 Lr: 0.00020

- 每轮一行::

    Train result: loss: 2.0123

- 每轮验证（``pointcept/engines/hooks/evaluator.py``，EMA 权重）::

    >>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>
    Test: [1/100] Loss 1.2345
    Val result: mIoU/mAcc/allAcc 0.7000/0.8000/0.9000.
    Class_0-barrier Result: iou/accuracy 0.5000/0.6000
    <<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<
    Best validation mIoU updated to: 0.7000

- 训练结束精测（``PreciseEvaluator`` + ``test_cfg`` 的 10 组 TTA）::

    >>>>>>>>>>>>>>>> Start Precise Evaluation >>>>>>>>>>>>>>>>
    ... Val result: mIoU/mAcc/allAcc 0.8110/0.9000/0.9500.

- 作者权重/自训权重单独评测（``tools/test.py`` 或 ``scripts/test.sh``）只有第二/第三种行，没有 Train 行。

约定：mIoU/mAcc/OA 一律转成百分数；官方训练 forward 只返回总 loss（蒸馏损失没有单独输出），
因此 ``loss_parts`` 与 ``distill_loss`` 留空，不填 0 冒充；``updates`` 是名义优化步 = 轮次 × 每轮迭代数，
EMA 每优化步更新一次，AMP 跳步官方不记录，``amp_skipped`` 留空；``train_seconds`` 是由日志内平均
data+batch 时间 × 迭代数的**估计值**（官方日志无时间戳）；``peak_memory_mib`` 留空（需 RuntimeProfiler
钩子或外部 nvidia-smi，属后续诊断）。Token 数/每 Token 点数/Token 尺寸/注意力耗时/解码前后边界误差需在
官方 forward 上另建诊断入口，本包只保留列名，不虚构数值。
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # full_training/reproduction

from _shared import EpochCSV  # noqa: E402

STAGES = ("train", "eval_author", "eval_selftrain")
# Volt 专项列：前三列由本解析器填；其余为后续独立诊断入口写入（本包保持空白）。
EXTRA_COLUMNS = ("run_seed", "num_params", "precise_miou", "precise_macc", "precise_oa",
                 "frame_tokens", "points_per_token", "token_size_m", "attn_ms",
                 "boundary_error_pre_m", "boundary_error_post_m", "distill_loss")

TRAIN_HEADER = re.compile(r"^Train: \[(\d+)/(\d+)\]\[(\d+)/(\d+)\]")
PAIRS = re.compile(r"([A-Za-z_][A-Za-z0-9_/]*): (-?[0-9.]+)")
VAL_RESULT = re.compile(r"Val result: mIoU/mAcc/allAcc (-?[0-9]+(?:\.[0-9]+)?)/(-?[0-9]+(?:\.[0-9]+)?)/(-?[0-9]+(?:\.[0-9]+)?)")
CLASS_RESULT = re.compile(r"^Class_(\d+)-(.+?) Result: iou/accuracy (-?[0-9]+(?:\.[0-9]+)?)/(-?[0-9]+(?:\.[0-9]+)?)")
TEST_LOSS = re.compile(r"^Test: .*?Loss (-?[0-9.]+)")
SEED_LINE = re.compile(r"^\s*seed\s*=\s*(\d+)\s*$")
PARAMS_LINE = re.compile(r"Num params: (\d+)")
LOSS_INLINE = re.compile(r"\bloss: (-?[0-9.]+)")
LR_INLINE = re.compile(r"Lr: (-?[0-9.eE+]+)")
DATA_AVG = re.compile(r"Data [0-9.]+ \(([0-9.]+)\)")
BATCH_AVG = re.compile(r"Batch [0-9.]+ \(([0-9.]+)\)")
TTA_COUNT = 10  # config test_cfg.aug_transform：5 尺度 × {原向, RandomFlip(p=1)}


def _row(stage, source_log):
    return {name: "" for name in ("stage", "epoch", "step", "updates", "amp_skipped", "train_loss",
                                  "loss_parts", "lr", "train_seconds", "val_loss", "val_miou", "val_macc",
                                  "val_oa", "val_seconds", "peak_memory_mib", "best_epoch", "best_val_miou",
                                  "extra", "source_log")} | {name: "" for name in EXTRA_COLUMNS} | {"stage": stage, "source_log": source_log}


def parse_log(text, stage, source_log):
    """返回逐轮行（dict，键为 metrics.csv 列）。格式不符时返回空列表，由调用方显式失败。"""
    rows = []
    seed = params = None
    epoch = max_epoch = last_iter = iters = 0
    run_loss = lr = data_avg = batch_avg = None
    in_eval = in_precise = False
    val_losses = []
    active = None
    for raw in text.splitlines():
        line = re.sub(r"^\[[^\]]+\s+(?:INFO|DEBUG|WARNING|ERROR)\]\s*", "",
                      raw.strip().lstrip(chr(0xFEFF)))
        if not line:
            continue
        match = SEED_LINE.match(line)
        if match:
            seed = int(match.group(1))
            continue
        match = PARAMS_LINE.search(line)
        if match:
            params = int(match.group(1))
            continue
        if "Start Precise Evaluation" in line:
            in_precise = True
            continue
        if "Start Evaluation" in line:
            in_eval, val_losses = True, []
            continue
        if "End Evaluation" in line:
            if in_eval and active is not None and not in_precise and val_losses:
                active["val_loss"] = round(sum(val_losses) / len(val_losses), 4)
            in_eval = False
            continue
        match = TRAIN_HEADER.match(line)
        if match:
            epoch, max_epoch = int(match.group(1)), int(match.group(2))
            last_iter, iters = int(match.group(3)), int(match.group(4))
            found = LOSS_INLINE.search(line)
            if found:
                run_loss = float(found.group(1))
            found = LR_INLINE.search(line)
            if found:
                lr = float(found.group(1))
            found = DATA_AVG.search(line)
            if found:
                data_avg = float(found.group(1))
            found = BATCH_AVG.search(line)
            if found:
                batch_avg = float(found.group(1))
            continue
        if line.startswith("Train result:"):
            parts = {key: float(value) for key, value in PAIRS.findall(line)}
            total = parts.pop("loss", run_loss)
            row = _row(stage, source_log)
            row.update({
                "epoch": epoch,
                "step": last_iter,
                "updates": epoch * iters if iters else "",
                "train_loss": round(total, 4) if total is not None else "",
                "loss_parts": json.dumps(parts, ensure_ascii=False, sort_keys=True) if parts else "",
                "lr": round(lr, 6) if lr is not None else "",
            })
            if data_avg is not None and batch_avg is not None and iters:
                row["train_seconds"] = round((data_avg + batch_avg) * iters, 1)
            rows.append(row)
            active = row
            continue
        match = TEST_LOSS.match(line)
        if match and in_eval:
            val_losses.append(float(match.group(1)))
            continue
        match = VAL_RESULT.search(line)
        if match:
            miou, macc, oa = (round(100.0 * float(value), 4) for value in match.groups())
            if in_precise:
                row = _row(stage, source_log)
                row.update({"epoch": "precise", "precise_miou": miou, "precise_macc": macc, "precise_oa": oa,
                            "extra": json.dumps({"test_aug_count": TTA_COUNT, "eval": "precise_tta10"},
                                                ensure_ascii=False, sort_keys=True)})
                rows.append(row)
                active = row
            else:
                if active is None:  # tools/test.py 单独评测：没有 Train 行
                    active = _row(stage, source_log)
                    active["epoch"] = "final"
                    rows.append(active)
                active.update({"val_miou": miou, "val_macc": macc, "val_oa": oa})
            continue
        match = CLASS_RESULT.match(line)
        if match:
            index, name, iou, acc = match.groups()
            if active is not None:
                classes = active.get("_class_iou", {})
                classes[name] = {"index": index, "iou": round(100.0 * float(iou), 4),
                                 "macc": round(100.0 * float(acc), 4)}
                active["_class_iou"] = classes
            continue
    if not rows:
        return []

    for row in rows:
        if seed is not None:
            row["run_seed"] = seed
        if params is not None:
            row["num_params"] = params
        classes = row.pop("_class_iou", None)
        extra = json.loads(row["extra"]) if row["extra"] else {}
        if classes:
            extra["class_iou"] = classes
        if extra:
            row["extra"] = json.dumps(extra, ensure_ascii=False, sort_keys=True)

    best, best_epoch = None, ""
    for row in rows:
        if row["epoch"] == "precise" or row["val_miou"] == "":
            continue
        if best is None or float(row["val_miou"]) > best:
            best, best_epoch = float(row["val_miou"]), row["epoch"]
        row["best_val_miou"] = round(best, 4)
        row["best_epoch"] = best_epoch
    return rows


def write_rows(out_dir, stage, rows):
    """同 stage 重跑时先移除旧行（按 stage 覆盖），再追加；其余 stage 保留。"""
    path = Path(out_dir) / "metrics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = EpochCSV(path, EXTRA_COLUMNS)
    if path.is_file():
        keep = [row for row in writer.rows() if row.get("stage") != stage]
        path.unlink()
        for row in keep:
            writer.append(**{name: row.get(name, "") for name in writer.columns})
    for row in rows:
        writer.append(**{name: row.get(name, "") for name in writer.columns})
    return path


def self_check():
    train_log = """seed = 12345
Num params: 50000000
Train: [1/2][1/2] Data 10.000 (10.000) Batch 20.000 (20.000) Remain 00:00:10 loss: 2.0000 Lr: 0.00020
Train: [1/2][2/2] Data 10.000 (10.000) Batch 20.000 (20.000) Remain 00:00:09 loss: 1.8000 Lr: 0.00040
Train result: loss: 1.9000
>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>
Test: [1/2] Loss 1.5000
Test: [2/2] Loss 1.3000
Val result: mIoU/mAcc/allAcc 0.7000/0.8000/0.9000.
Class_0-barrier Result: iou/accuracy 0.5000/0.6000
<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<
Best validation mIoU updated to: 0.7000
Currently Best mIoU: 0.7000
Train: [2/2][1/2] Data 10.000 (10.000) Batch 20.000 (20.000) Remain 00:00:05 loss: 1.7000 Lr: 0.00060
Train: [2/2][2/2] Data 10.000 (10.000) Batch 20.000 (20.000) Remain 00:00:04 loss: 1.5000 Lr: 0.00080
Train result: loss: 1.6000
>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>
Test: [1/2] Loss 1.2000
Test: [2/2] Loss 1.0000
Val result: mIoU/mAcc/allAcc 0.7200/0.8200/0.9100.
Class_0-barrier Result: iou/accuracy 0.5200/0.6200
<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<
Best validation mIoU updated to: 0.7200
Currently Best mIoU: 0.7200
>>>>>>>>>>>>>>>> Start Precise Evaluation >>>>>>>>>>>>>>>>
>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>
Test: [1/2] Loss 1.1000
Val result: mIoU/mAcc/allAcc 0.8110/0.8500/0.9300.
<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<
Best mIoU: 0.7200
"""
    test_log = """seed = 999
Num params: 50000000
>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>
Test: [1/2] Loss 1.1000
Test: [2/2] Loss 0.9000
Val result: mIoU/mAcc/allAcc 0.8100/0.8600/0.9400.
Class_0-barrier Result: iou/accuracy 0.5500/0.6500
<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<
"""
    rows = parse_log(train_log, "train", "self-check")
    assert len(rows) == 3, f"逐轮行数应为 3（2 轮 + 1 精测），实际 {len(rows)}"
    first, second, precise = rows
    assert first["epoch"] == 1 and second["epoch"] == 2 and precise["epoch"] == "precise"
    assert first["train_loss"] == 1.9 and second["train_loss"] == 1.6, "训练损失解析错误"
    assert first["val_miou"] == 70.0 and second["val_miou"] == 72.0, "验证 mIoU 应为百分数"
    assert first["val_loss"] == 1.4, f"验证平均损失应为 1.4，实际 {first['val_loss']}"
    assert second["best_epoch"] == 2 and second["best_val_miou"] == 72.0, "最佳轮次跟踪错误"
    assert precise["precise_miou"] == 81.1 and precise["val_miou"] == "", "精测行应只填 precise_* 列"
    assert first["run_seed"] == 12345 and first["num_params"] == 50000000
    assert json.loads(first["extra"])["class_iou"]["barrier"]["iou"] == 50.0
    assert first["train_seconds"] == 60.0 and first["updates"] == 2 and first["step"] == 2
    assert first["distill_loss"] == "" and first["loss_parts"] == "", "官方日志无分项/蒸馏损失，必须留空"
    test_rows = parse_log(test_log, "eval_author", "self-check")
    assert len(test_rows) == 1 and test_rows[0]["epoch"] == "final", "单独评测应只产生一行"
    assert test_rows[0]["val_miou"] == 81.0 and test_rows[0]["val_loss"] == 1.0
    assert parse_log("nothing matching\n", "train", "self-check") == [], "未知格式应返回空行让调用方失败"
    print("collect.py --self-check 通过：训练逐轮行、EMA 验证行、精测行、单独评测行、逐类/最佳轮次/名义更新数均可解析；"
          "蒸馏损失与分项损失列按官方日志事实保持空白。")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", help="官方日志（train.log / console.log / test log）")
    parser.add_argument("--stage", choices=STAGES, help="阶段标识：写入 metrics.csv 的 stage 列")
    parser.add_argument("--out", help="输出目录（写 metrics.csv）")
    parser.add_argument("--self-check", action="store_true", help="用合成日志验证解析器，不需要真实日志")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return 0
    if not (args.log and args.stage and args.out):
        parser.error("需要 --log/--stage/--out，或用 --self-check")
    log_path = Path(args.log)
    if not log_path.is_file():
        raise SystemExit(f"日志不存在：{log_path}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    rows = parse_log(text, args.stage, str(log_path))
    if not rows:
        raise SystemExit(
            "未识别到任何官方日志行。已核实格式见本文件 docstring；若官方仓库版本变化，"
            "先核对新格式与本包登记 commit 的差异再改解析器，不要用猜测格式继续。")
    path = write_rows(args.out, args.stage, rows)
    print(f"[R02] stage={args.stage} 解析 {len(rows)} 行 → {path}")
    for row in rows:
        print(f"  epoch={row['epoch']:>7} train_loss={row['train_loss'] or '-':>8} "
              f"lr={row['lr'] or '-':>8} val_mIoU={row['val_miou'] or '-':>7} "
              f"precise_mIoU={row['precise_miou'] or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
