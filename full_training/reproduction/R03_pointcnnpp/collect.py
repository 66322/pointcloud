#!/usr/bin/env python
"""R03 PointCNN++：把官方 Pointcept train.log / test.log 解析成统一 metrics.csv。

日志格式来源（pinned commit，代码已读）：
- Pointcept v1.7.0 `pointcept/engines/train.py` + `hooks/misc.py` + `hooks/evaluator.py`：
  训练进度行 `Train: [epoch/max_epoch][iter/max_iter] loss: x Lr: y`；
  每 epoch 结束 `Train result: loss: x ...`、`Val result: mIoU/mAcc/allAcc a/b/c.`、
  `Best validation mIoU updated to: x`、`Currently Best mIoU: x`。
- `tools/test.py`（SemSegTester）最终打印同一格式 `Val result: mIoU/mAcc/allAcc a/b/c`。
- `tools/train.py` 不打印逐轮耗时/峰值显存/AMP 跳步 → 对应列留空（不填 0 冒充）。

指标单位为百分数（Pointcept 日志为 0–1 小数，这里 ×100 后写入，README 已注明）。

用法：
    python collect.py --log <train.log> --stage ft_self --out metrics.csv --grad-accum 4
    python collect.py --log <test.log> --stage eval_author_tta --out metrics.csv
    python collect.py --self-check
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_DIR.parent))
from _shared import EpochCSV, record  # noqa: E402

# 论文专项列：TTA/普通 test 单独成列，避免与逐轮 val 混算
EXTRA_COLUMNS = ("tta_miou", "tta_macc", "tta_allacc")

PROGRESS = re.compile(r"Train:\s*\[(\d+)/(\d+)\]\[(\d+)/(\d+)\](.*)$")
PAIR = re.compile(r"([A-Za-z_][A-Za-z0-9_]*):\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
LR_RE = re.compile(r"Lr:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
TRAIN_RESULT = re.compile(r"Train result:\s*(.*)$")
VAL_RESULT = re.compile(r"Val result:\s*mIoU/mAcc/allAcc\s+(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)")
BEST_UPDATED = re.compile(r"Best validation mIoU updated to:\s*(-?\d+(?:\.\d+)?)")
CURRENTLY_BEST = re.compile(r"Currently Best mIoU:\s*(-?\d+(?:\.\d+)?)")


def to_percent(value):
    """Pointcept 打印 0–1 小数（mIoU 0.7613）；统一成百分数。"""
    if value is None:
        return None
    return value * 100.0 if value <= 1.5 else value


def fmt(value, digits=4):
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def parse_pairs(text):
    return {
        key: float(value)
        for key, value in PAIR.findall(text)
        if key not in ("Lr", "iter", "max_iter", "epoch", "max_epoch")
    }


def parse_train_log(text, stage, grad_accum=1):
    """解析 Pointcept train.log；返回逐 epoch 行（按 epoch 升序）。"""
    epochs = {}
    last_epoch = None
    best_epoch = None
    best_val = None

    def slot(epoch):
        if epoch not in epochs:
            epochs[epoch] = {
                "iters": None,
                "lr": None,
                "batch_keys": {},
                "train_result": None,
                "val": None,
                "best_epoch": None,
                "best_val": None,
            }
        return epochs[epoch]

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = PROGRESS.search(line)
        if match:
            epoch = int(match.group(1))
            last_epoch = epoch
            rec = slot(epoch)
            rec["iters"] = int(match.group(4))
            rest = match.group(5)
            lr_match = LR_RE.search(rest)
            if lr_match:
                rec["lr"] = float(lr_match.group(1))
            rec["batch_keys"] = parse_pairs(rest)
            continue
        match = TRAIN_RESULT.search(line)
        if match and last_epoch is not None:
            slot(last_epoch)["train_result"] = parse_pairs(match.group(1))
            continue
        match = VAL_RESULT.search(line)
        if match:
            epoch = last_epoch
            if epoch is None:
                continue
            rec = slot(epoch)
            rec["val"] = tuple(float(x) for x in match.groups())
            continue
        match = BEST_UPDATED.search(line)
        if match:
            best_epoch = last_epoch
            if last_epoch is not None:
                slot(last_epoch)["best_epoch"] = last_epoch
            continue
        match = CURRENTLY_BEST.search(line)
        if match:
            best_val = float(match.group(1))
            if last_epoch is not None:
                slot(last_epoch)["best_val"] = best_val
            continue

    rows = []
    updates = 0
    for epoch in sorted(epochs):
        rec = epochs[epoch]
        iters = rec["iters"]
        per_epoch_updates = (iters // grad_accum) if iters else 0
        updates += per_epoch_updates
        train_result = rec["train_result"] or {}
        loss_keys = {key: value for key, value in train_result.items()}
        val = rec["val"]
        rows.append(
            dict(
                stage=stage,
                epoch=epoch,
                step=updates if updates else "",
                updates=updates if updates else "",
                amp_skipped="",  # Pointcept 日志不打印 AMP 跳步，不填 0
                train_loss=fmt(train_result.get("loss")),
                loss_parts=json.dumps(loss_keys, ensure_ascii=False, sort_keys=True) if loss_keys else "",
                lr=fmt(rec["lr"], 6),
                train_seconds="",  # 官方日志只打印剩余时间，没有逐轮耗时
                val_loss="",
                val_miou=fmt(to_percent(val[0])) if val else "",
                val_macc=fmt(to_percent(val[1])) if val else "",
                val_oa=fmt(to_percent(val[2])) if val else "",
                val_seconds="",
                peak_memory_mib="",
                best_epoch=rec["best_epoch"] if rec["best_epoch"] is not None else (best_epoch if best_epoch is not None else ""),
                best_val_miou=fmt(to_percent(rec["best_val"])) if rec["best_val"] is not None else (
                    fmt(to_percent(best_val)) if best_val is not None else ""),
                extra=json.dumps(
                    {"iters": iters, "grad_accum": grad_accum,
                     "batch_keys": sorted(rec["batch_keys"])},
                    ensure_ascii=False, sort_keys=True,
                ) if iters else "",
                source_log="",
                tta_miou="", tta_macc="", tta_allacc="",
            )
        )
    return rows


def parse_test_log(text, stage):
    """解析 SemSegTester 最终 `Val result`；返回单行（TTA/普通单独成列）。"""
    matches = []
    for raw in text.splitlines():
        match = VAL_RESULT.search(raw.strip())
        if match:
            matches.append(tuple(float(x) for x in match.groups()))
    if not matches:
        return []
    miou, macc, allacc = matches[-1]
    return [
        dict(
            stage=stage,
            epoch="",
            step="",
            updates="",
            amp_skipped="",
            train_loss="",
            loss_parts="",
            lr="",
            train_seconds="",
            val_loss="",
            val_miou="",
            val_macc="",
            val_oa="",
            val_seconds="",
            peak_memory_mib="",
            best_epoch="",
            best_val_miou="",
            extra=json.dumps({"val_result_lines": len(matches)}, ensure_ascii=False),
            source_log="",
            tta_miou=fmt(to_percent(miou)),
            tta_macc=fmt(to_percent(macc)),
            tta_allacc=fmt(to_percent(allacc)),
        )
    ]


def classify(text):
    """根据日志内容判断是逐轮训练日志还是单次评测日志。"""
    if TRAIN_RESULT.search(text) or PROGRESS.search(text):
        return "train"
    if VAL_RESULT.search(text):
        return "test"
    return "unknown"


def emit(rows, out, source_log):
    csv_writer = EpochCSV(out, extra_columns=EXTRA_COLUMNS)
    for row in rows:
        row["source_log"] = source_log
        csv_writer.append(**row)
    return csv_writer


def register_blocker(reason, log, stage):
    record(
        PACKAGE_DIR,
        collect_blockers=[
            {
                "stage": stage,
                "log": str(log),
                "reason": reason,
                "action": "核对官方日志格式或代码版本；不要改日志/编造指标；联系维护者更新 collect.py 后再采集",
            }
        ],
    )


def fail(message, log, stage):
    register_blocker(message, log, stage)
    raise SystemExit(f"[collect] 显式失败：{message}（日志 {log}；已登记 blocker 到 provenance.json）")


# ---------------------------------------------------------------------------
# self-check：合成日志，验证解析逻辑（不依赖真实训练）
# ---------------------------------------------------------------------------
SYNTH_TRAIN = """\
2026-12-15 10:00:00,000 INFO Train: [1/50][1/586] loss: 2.1000 Lr: 0.00018
2026-12-15 10:00:01,000 INFO Train: [1/50][586/586] loss: 1.1000 Lr: 0.00036
2026-12-15 10:10:00,000 INFO Train result: loss: 1.2345
2026-12-15 10:20:00,000 INFO Val result: mIoU/mAcc/allAcc 0.5500/0.7000/0.9000.
2026-12-15 10:20:01,000 INFO Best validation mIoU updated to: 0.5500
2026-12-15 10:20:02,000 INFO Currently Best mIoU: 0.5500
2026-12-15 10:30:00,000 INFO Train: [2/50][586/586] loss: 0.9000 Lr: 0.00054
2026-12-15 10:40:00,000 INFO Train result: loss: 0.9500
2026-12-15 10:50:00,000 INFO Val result: mIoU/mAcc/allAcc 0.7613/0.8400/0.9400.
2026-12-15 10:50:01,000 INFO Best validation mIoU updated to: 0.7613
2026-12-15 10:50:02,000 INFO Currently Best mIoU: 0.7613
"""
SYNTH_TEST = """\
2026-12-15 12:00:00,000 INFO >>>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>>>
2026-12-15 12:10:00,000 INFO Val result: mIoU/mAcc/allAcc 0.7784/0.8377/0.9385
2026-12-15 12:10:01,000 INFO Class_0 - barrier Result: iou/accuracy 0.7000/0.8000
"""


def self_check():
    train_rows = parse_train_log(SYNTH_TRAIN, "ft_self", grad_accum=4)
    assert len(train_rows) == 2, train_rows
    first, second = train_rows
    assert first["epoch"] == 1 and second["epoch"] == 2
    assert first["updates"] == 146, first["updates"]  # 586 // 4
    assert second["updates"] == 292, second["updates"]
    assert abs(float(first["train_loss"]) - 1.2345) < 1e-9
    assert abs(float(first["val_miou"]) - 55.0) < 1e-6
    assert abs(float(second["val_miou"]) - 76.13) < 1e-6
    assert abs(float(second["val_macc"]) - 84.0) < 1e-6
    assert abs(float(second["val_oa"]) - 94.0) < 1e-6
    assert abs(float(second["best_val_miou"]) - 76.13) < 1e-6
    assert second["best_epoch"] == 2
    assert abs(float(second["lr"]) - 0.00054) < 1e-12
    assert json.loads(second["loss_parts"]) == {"loss": 0.95}

    test_rows = parse_test_log(SYNTH_TEST, "eval_author_tta")
    assert len(test_rows) == 1, test_rows
    row = test_rows[0]
    assert abs(float(row["tta_miou"]) - 77.84) < 1e-6
    assert abs(float(row["tta_macc"]) - 83.77) < 1e-6
    assert abs(float(row["tta_allacc"]) - 93.85) < 1e-6
    assert row["val_miou"] == ""

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        train_log = tmp / "train.log"
        train_log.write_text(SYNTH_TRAIN, encoding="utf-8")
        test_log = tmp / "test.log"
        test_log.write_text(SYNTH_TEST, encoding="utf-8")
        out = tmp / "metrics.csv"
        emit(parse_train_log(train_log.read_text(encoding="utf-8"), "ft_self", 4), out, "train.log")
        emit(parse_test_log(test_log.read_text(encoding="utf-8"), "eval_author_tta"), out, "test.log")
        rows = EpochCSV(out, extra_columns=EXTRA_COLUMNS).rows()
        assert len(rows) == 3, rows
        assert rows[0]["source_log"] == "train.log" and rows[2]["stage"] == "eval_author_tta"
        header = out.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert header[: len(EpochCSV(out, extra_columns=EXTRA_COLUMNS).columns)] == list(
            EpochCSV(out, extra_columns=EXTRA_COLUMNS).columns)
    print("self-check OK：train.log（2 epoch，grad_accum=4→updates 146/292，val 55.0→76.13）"
          " + test.log（TTA 77.84）解析与 metrics.csv 落盘通过")


# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description="R03 PointCNN++ 日志采集（EpochCSV）")
    parser.add_argument("--log", help="官方 train.log 或 test.log 路径")
    parser.add_argument("--stage", default="auto",
                        help="阶段名（如 pretrain/ft_self/ft_author/eval_author_tta/eval_selftrain_tta）；auto=按日志内容判断")
    parser.add_argument("--out", help="metrics.csv 路径")
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="该次运行的 gradient_accumulation_steps（更新数=迭代数//累积；默认 1）")
    parser.add_argument("--self-check", action="store_true", help="用合成日志自检解析逻辑")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.self_check:
        self_check()
        return 0
    if not args.log or not args.out:
        raise SystemExit("用法：collect.py --log <log> --stage <stage> --out metrics.csv（或 --self-check）")
    log = Path(args.log)
    if not log.is_file():
        raise SystemExit(f"[collect] 日志不存在：{log}")
    text = log.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        raise SystemExit(f"[collect] 日志为空：{log}")
    kind = classify(text)
    stage = args.stage
    if kind == "unknown":
        fail("无法识别的官方日志格式（既无 'Train result:' 也无 'Val result:'）", log, stage)
    if stage == "auto":
        stage = "train" if kind == "train" else "test"
    rows = parse_train_log(text, stage, args.grad_accum) if kind == "train" else parse_test_log(text, stage)
    if not rows:
        fail(f"日志含关键字但未解析出任何指标行（kind={kind}）", log, stage)
    emit(rows, args.out, log.name)
    print(f"[collect] {log} -> {args.out}：{len(rows)} 行（stage={stage}, kind={kind}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
