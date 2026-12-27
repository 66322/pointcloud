"""把 R07 Utonia 官方训练日志解析成统一 metrics.csv。

只按官方 Pointcept 引擎**实际打印**的格式解析（源码位置见 README §9）：
    Train: [{epoch}/{max_epoch}][{iter}/{max_iter}] loss: .. loss_ce: .. loss_lovasz: .. Lr: ..
    Train result: loss: .. loss_ce: .. loss_lovasz: ..
    Val result: mIoU/macroF1/mAcc/mPrecision/allAcc a/b/c/d/e.
    Class_{idx}-{name} Result: iou/acc/precision/f1 a/b/c/d
    Best allAcc: ..
    >>>> Start Precise Evaluation >>>> ... Val result: mIoU/mAcc/allAcc a/b/c.（10 组 aug 精测，单独一行）
    Set random seed to <n>
未核实的行不做猜测：出现未知的 `Val result:` 表头、或整份日志没有任何可识别结果，直接非零退出。
官方日志不打印的字段（逐轮耗时、峰值显存、AMP 跳步、验证 loss）留空，不填 0。

用法：
    python collect.py --log <train.log> --stage lin --out metrics.csv
    python collect.py --self-check
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from _shared import EpochCSV  # noqa: E402

NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
TRAIN_ITER = re.compile(rf"^Train: \[(\d+)/(\d+)\]\[(\d+)/(\d+)\] (.*)$")
TRAIN_EPOCH = re.compile(r"^Train result: (.*)$")
VAL = re.compile(r"^Val result: (\S+) (.*)$")
CLS = re.compile(r"^Class_(\d+)\s*-\s*(.+?)\s+(?:Result|Metrics):\s*(\S+)\s+(.*)$")
BEST = re.compile(rf"^(?:Currently\s+)?Best\s+(\w+):\s*({NUM})")
SEED = re.compile(r"Set random seed to (\d+)")
KV = re.compile(rf"([A-Za-z][\w/]*): ({NUM})")
LR = re.compile(rf"Lr: ({NUM})")
NUM_PARAMS = re.compile(r"Num params: (\d+)")
PRECISE = "Start Precise Evaluation"

VAL_TRAIN_HEADER = ("mIoU", "macroF1", "mAcc", "mPrecision", "allAcc")
VAL_TEST_HEADER = ("mIoU", "mAcc", "allAcc")
BLANK_ON_PURPOSE = ("val_loss", "val_seconds", "train_seconds", "peak_memory_mib",
                    "amp_skipped", "best_epoch", "best_val_miou")


def _kv(text):
    return {key: float(value) for key, value in KV.findall(text)}


def _split_values(text):
    """'0.7550/0.8480/0.9370.' -> [0.755, 0.848, 0.937]（精测行末尾带句号）。"""
    return [float(item) for item in text.strip().rstrip(".").split("/")]


def _attach(row, key, value):
    extra = json.loads(row.get("extra") or "{}")
    extra[key] = value
    row["extra"] = json.dumps(extra, sort_keys=True)


def parse_log(text, stage="unknown", log="<memory>"):
    """返回 (rows, problems, meta)。rows 为 metrics.csv 行字典。"""
    rows, problems = [], []
    meta = {"seed": None, "num_params": None, "precise_rows": 0}
    epoch_key, step, precise = None, None, False
    lr_first = lr_last = None
    class_iou, seen_any = {}, False
    stage_label = stage

    def add(**row):
        row.setdefault("stage", stage_label)
        row.setdefault("source_log", str(log))
        rows.append(row)
        return rows[-1]

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if PRECISE in line:
            precise, class_iou = True, {}
            continue
        if meta["seed"] is None and (match := SEED.search(line)):
            meta["seed"] = int(match.group(1))
            continue
        if match := NUM_PARAMS.search(line):
            meta["num_params"] = int(match.group(1))
            continue
        if match := TRAIN_ITER.match(line):
            seen_any = True
            epoch, max_epoch, it, max_it = (int(match.group(i)) for i in range(1, 5))
            epoch_key = f"{epoch}/{max_epoch}"
            step = (epoch - 1) * max_it + it
            found = LR.search(match.group(5))
            lr = float(found.group(1)) if found else None
            if it == 1:
                lr_first = lr
            lr_last = lr
            continue
        if match := TRAIN_EPOCH.match(line):
            fact = _kv(match.group(1))
            add(epoch=epoch_key, step=step, updates=step, train_loss=fact.get("loss"),
                loss_parts=json.dumps({k: v for k, v in fact.items() if k != "loss"},
                                      sort_keys=True),
                lr=json.dumps({"first": lr_first, "last": lr_last}, sort_keys=True)
                if lr_last is not None else "")
            continue
        if match := VAL.match(line):
            header = tuple(match.group(1).split("/"))
            values = _split_values(match.group(2))
            if len(header) != len(values):
                problems.append(f"Val result 列数不符：{header} vs {values}")
                continue
            if header not in (VAL_TRAIN_HEADER, VAL_TEST_HEADER):
                raise SystemExit(f"未核实的 'Val result:' 表头 {header}，先核对官方引擎再扩展解析：{line}")
            fact = dict(zip(header, values))
            seen_any = True
            if precise:
                meta["precise_rows"] += 1
                add(epoch="precise", val_miou=fact.get("mIoU"), val_macc=fact.get("mAcc"),
                    val_oa=fact.get("allAcc"),
                    extra=json.dumps({"eval": "precise_10aug", "classes": class_iou},
                                     sort_keys=True))
                continue
            if rows and rows[-1].get("epoch") == epoch_key:
                rows[-1].update({"val_miou": fact.get("mIoU"), "val_macc": fact.get("mAcc"),
                                 "val_oa": fact.get("allAcc")})
                if "macroF1" in fact:
                    _attach(rows[-1], "macro_f1", fact["macroF1"])
            else:
                add(epoch=epoch_key, val_miou=fact.get("mIoU"), val_macc=fact.get("mAcc"),
                    val_oa=fact.get("allAcc"),
                    extra=json.dumps({"macro_f1": fact.get("macroF1"),
                                      "m_precision": fact.get("mPrecision")}, sort_keys=True))
            class_iou = {}
            continue
        if match := CLS.match(line):
            header, values = match.group(3).split("/"), _split_values(match.group(4))
            if len(header) != len(values):
                problems.append(f"Class 行列数不符：{header} vs {values}")
                continue
            name, fact = match.group(2), dict(zip(header, values))
            class_iou[name] = fact.get("iou")
            if rows:
                extra = json.loads(rows[-1].get("extra") or "{}")
                extra.setdefault("classes", {})[name] = fact.get("iou")
                rows[-1]["extra"] = json.dumps(extra, sort_keys=True)
            continue
        if match := BEST.match(line):
            if rows and not precise:
                _attach(rows[-1], "best", {"metric": match.group(1),
                                           "value": float(match.group(2))})
            continue

    if not seen_any:
        raise SystemExit(f"日志里没有可识别的 Pointcept 训练/验证行：{log}（先核对格式，不填 0）")

    best = None
    for row in rows:
        for key in BLANK_ON_PURPOSE:
            row.setdefault(key, "")
        value = row.get("val_miou")
        if row.get("epoch") != "precise" and isinstance(value, float) and (best is None or value > best[0]):
            best = (value, row["epoch"])
        if best is not None:
            row["best_val_miou"] = best[0]
            row["best_epoch"] = best[1]
    return rows, problems, meta


def write_csv(rows, path):
    table = EpochCSV(path)
    for row in rows:
        table.append(**row)
    return table


def self_check():
    """合成一份含 2 轮训练 + 5 列验证 + 10 组 aug 精测的日志，验证解析值；再验证异常格式必须报错。"""
    log = """Set random seed to 240514
Train: [1/2][1/2] loss: 2.5000 loss_ce: 1.6000 loss_lovasz: 0.9000 Lr: 0.00040
Train: [1/2][2/2] loss: 1.5000 loss_ce: 1.0000 loss_lovasz: 0.5000 Lr: 0.00080
Train result: loss: 2.0000 loss_ce: 1.3000 loss_lovasz: 0.7000
>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>
Val result: mIoU/macroF1/mAcc/mPrecision/allAcc 0.5000/0.6000/0.7000/0.6500/0.8000.
Class_0-barrier Result: iou/acc/precision/f1 0.1000/0.2000/0.3000/0.4000
Best allAcc: 0.8000
Train: [2/2][1/2] loss: 1.0000 loss_ce: 0.7000 loss_lovasz: 0.3000 Lr: 0.00020
Train: [2/2][2/2] loss: 0.8000 loss_ce: 0.5000 loss_lovasz: 0.3000 Lr: 0.00010
Train result: loss: 0.9000 loss_ce: 0.6000 loss_lovasz: 0.3000
>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>
Val result: mIoU/macroF1/mAcc/mPrecision/allAcc 0.5500/0.6500/0.7500/0.7000/0.8500.
Best allAcc: 0.8500
>>>>>>>>>>>>>>>> Start Precise Evaluation >>>>>>>>>>>>>>>>
Saving checkpoint to: exp/utonia/R07-LIN/model/model_last.pth
Val result: mIoU/mAcc/allAcc 0.6000/0.8000/0.9000.
"""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        rows, problems, meta = parse_log(log, "lin", "synthetic.log")
        assert not problems, problems
        assert meta["seed"] == 240514, meta
        assert len(rows) == 3, rows
        first, second, precise = rows
        assert first["epoch"] == "1/2" and first["step"] == 2 and first["updates"] == 2, first
        assert abs(first["train_loss"] - 2.0) < 1e-9, first
        assert json.loads(first["loss_parts"]) == {"loss_ce": 1.3, "loss_lovasz": 0.7}, first
        assert json.loads(first["lr"]) == {"first": 0.0004, "last": 0.0008}, first
        assert abs(first["val_miou"] - 0.5) < 1e-9 and abs(first["val_oa"] - 0.8) < 1e-9, first
        assert json.loads(first["extra"])["classes"]["barrier"] == 0.1, first
        assert json.loads(first["extra"])["best"]["metric"] == "allAcc", first
        assert second["step"] == 4 and abs(second["val_miou"] - 0.55) < 1e-9, second
        assert second["best_val_miou"] == 0.55 and second["best_epoch"] == "2/2", second
        assert precise["epoch"] == "precise" and abs(precise["val_miou"] - 0.6) < 1e-9, precise
        assert json.loads(precise["extra"])["eval"] == "precise_10aug", precise
        assert precise["amp_skipped"] == "" and precise["peak_memory_mib"] == "", precise
        csv_path = folder / "metrics.csv"
        write_csv(rows, csv_path)
        header = csv_path.read_text(encoding="utf-8").splitlines()[0]
        assert header.startswith("stage,epoch,step,updates,amp_skipped,train_loss"), header

        for bad_log in ("Val result: unexpected 0.5\n", "nothing useful here\n"):
            try:
                parse_log(bad_log, "lin", "bad.log")
            except SystemExit:
                continue
            raise AssertionError(f"异常格式未报错：{bad_log!r}")
    print("collect.py --self-check OK：2 轮训练 + 5 列验证 + 精测行 + 2 个异常格式用例")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="R07 Utonia 日志 → metrics.csv")
    parser.add_argument("--log", help="官方 train.sh 的 stdout 日志")
    parser.add_argument("--stage", default="unknown", help="阶段名（lin/dec/ft/lin_nocolor/...）")
    parser.add_argument("--out", help="metrics.csv 路径（追加写）")
    parser.add_argument("--self-check", action="store_true", help="合成日志自检")
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()
    if not (args.log and args.out):
        parser.error("需要 --log 和 --out（或 --self-check）")
    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    rows, problems, meta = parse_log(text, args.stage, args.log)
    if problems:
        for item in problems:
            print(f"!! {item}", file=sys.stderr)
        raise SystemExit(f"解析到 {len(problems)} 处不一致，先人工核对日志")
    table = write_csv(rows, args.out)
    print(f"{len(rows)} 行 → {args.out}；表头 {len(table.columns)} 列；"
          f"seed={meta['seed']} num_params={meta['num_params']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
