"""GSRC unified mechanism / performance analysis (CPU only, no torch/training imports).

Reads the queue/export results manifest (``gsrc_results_manifest_v1``) and/or
discovers completed receipts under ``<run_root>/<run_id>/eval/<role>/tta1/<condition>/``
and turns them into a fixed set of CSV/JSON/Markdown tables under ``--out``:

``runs.csv``, ``eval_matrix.csv``, ``eval_heads.csv``, ``research_effects.csv``,
``class_effects.csv``, ``regions.csv``, ``strata.csv``, ``special_scenes.csv``,
``pairs_transitions.csv``, ``conditional_rates.csv``, ``mechanism_training.csv``,
``mechanism_first_updates.csv``, ``mechanism_diagnostics.csv``,
``mechanism_summary.json``, ``performance.csv`` and ``unified_report.md``.

Scientific rules implemented here
---------------------------------
- The 124 logical evaluations are exactly ``protocol.all_eval_keys()`` (100
  standard + 24 stress).  Missing / pending receipts stay ``pending`` (or
  ``missing`` when a manifest claims completion without a readable receipt);
  nothing is imputed.  Reused E02 receipts are only accepted through the
  manifest paths and are flagged ``reused`` + ``source=e02_reused``.
- Fused and point_head are real outputs of the same forward; closed_vision is a
  copy of point_head and is NEVER counted as independent evidence.
- Metrics are recomputed from the 150-scene integer 16x16 confusion matrices with
  the F05a ``record.scores`` formula.  Reported summary values are only a
  cross-check (and a fallback when matrices are incomplete).
- Paired effects: exact rational mIoU difference from the summed 150-scene
  matrices; paired scene bootstrap (150 scenes with replacement, shared indices,
  2000 draws, fresh ``numpy.random.Generator(PCG64(20261221))``, 2.5/97.5
  percentiles); leave-one-scene-out minimum; 5 fixed blocks of 30 scenes after
  sorting tokens and shuffling with a fresh ``PCG64(20261101)``.  The interval
  describes scene-sampling uncertainty only, not multi-seed significance.
- Same-weight four cells come only from ``comparison.transitions`` (fused vs
  point_head, same forward).  Cross-model candidate-vs-baseline and
  active-vs-forced-center four cells come only from real ``v3_pairing_v1``
  PairAccumulator evidence; they are never inferred from confusion matrices.
- No single aggregate score is formed across clean / robustness / missing-image
  conditions.  Report them separately.

CLI::

    python -m experiments.alignment.gsrc.analysis \
        [--run-root DIR] [--results-manifest FILE] \
        [--pairs FILE ...] [--probe FILE ...] [--out DIR] [--json]
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Mapping, Sequence
import copy
import csv
from datetime import datetime
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from . import protocol as GSRC

try:  # F05a metric definition is the single source of truth when available.
    from experiments.fusion._ditr_base import record as _f05a_record
except Exception:  # pragma: no cover - fallback only when torch/F05a tree is absent
    _f05a_record = None


# --------------------------------------------------------------------------- constants
ANALYSIS_VERSION = "gsrc_analysis_v1"
SUMMARY_SCHEMA = "gsrc_analysis_summary_v1"
MECHANISM_SCHEMA = "gsrc_mechanism_summary_v1"
MANIFEST_SCHEMA = "gsrc_results_manifest_v1"
PAIR_SCHEMA = "v3_pairing_v1"

BOOTSTRAP_SEED = 20261221
BLOCK_SHUFFLE_SEED = 20261101
RNG_GENERATOR = "PCG64"
BOOTSTRAP_REPEATS = int(GSRC.BOOTSTRAP_REPEATS)  # 2000
BOOTSTRAP_QUANTILES = (2.5, 97.5)
BLOCKS = 5
SCENES_PER_BLOCK = 30
EXPECTED_SCENES = int(GSRC.VALIDATION_SCENES)  # 150
EXPECTED_FRAMES = int(GSRC.VALIDATION_FRAMES)  # 6019
CLASSES = int(GSRC.CLASSES)
CLASS_NAMES = tuple(GSRC.CLASS_NAMES)
FOCUS_CLASSES = tuple(GSRC.FOCUS_CLASSES)
HEADS = ("fused", "point_head", "closed_vision")
REAL_HEADS = ("fused", "point_head")
STANDARD_CONDITIONS = tuple(GSRC.STANDARD_CONDITIONS)
STRESS_CONDITIONS = tuple(GSRC.STRESS_CONDITIONS)
ALL_CONDITIONS = tuple(GSRC.ALL_CONDITIONS)
STRESS_RUNS = tuple(GSRC.STRESS_RUNS)

REQUIRED_STRATA = (
    "all", "dist_0_20", "dist_20_40", "dist_40_plus",
    "boundary_3d_mixed", "depth_jump_2d", "boundary_intersect_depth_jump",
    "depth_unknown_independent", "mixed_patch", "front", "other", "outside",
    "overlap",
)
STRATUM_ALIASES = {
    "dist_0_20": ("dist_0_20", "dist_0_20m", "dist_lt20", "dist_lt_20"),
    "dist_20_40": ("dist_20_40", "dist_20_40m", "dist_20_to_40"),
    "dist_40_plus": ("dist_40_plus", "dist_ge40", "dist_40plus", "dist_40_up"),
    "boundary_3d_mixed": ("boundary_3d_mixed", "boundary"),
}
REGIONS = ("front", "other", "outside")


class AnalysisError(ValueError):
    """Analysis input is malformed in a way that cannot be represented as pending."""


class PairEvidenceError(ValueError):
    """Pair evidence is not a valid v3_pairing_v1 same-point PairAccumulator result."""


# --------------------------------------------------------------------------- generic utils
def _now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _is_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_))


def _finite_float(value):
    """Return a finite Python float or None; never NaN/Inf/bool/string-coerced."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        return float(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _int_or_none(value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and math.isfinite(float(value)) \
            and float(value).is_integer():
        return int(value)
    return None


def _str_or_none(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _safe_div(numerator, denominator):
    if numerator is None or denominator is None or denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _json_safe(value):
    """Recursively make a value strict-JSON serialisable (non-finite -> None)."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Fraction):
        return _finite_float(float(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return str(value)


def _strict_dumps(payload, *, indent=1):
    safe = _json_safe(payload)
    text = json.dumps(safe, ensure_ascii=False, allow_nan=False, indent=indent)
    json.loads(text)  # round-trip guard: strict JSON only
    return text + "\n"


def _atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=str(path.parent),
        prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return path


def _write_json(path, payload):
    return _atomic_write_text(path, _strict_dumps(payload))


def _csv_cell(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return ""
        return repr(0.0 if number == 0 else number)
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(_json_safe(value), ensure_ascii=False, allow_nan=False,
                          separators=(",", ":"))
    return str(value)


def _write_csv(path, columns, rows):
    """Atomic UTF-8 CSV write.  Keys not listed in ``columns`` are appended at the end."""
    columns = list(columns)
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_csv_cell(row.get(column)) for column in columns])
    _atomic_write_text(path, buffer.getvalue())
    return columns


def _read_json_file(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path):
    """Lenient JSONL reader: returns (records, errors, present). Bad/truncated lines are errors."""
    path = Path(path)
    if not path.is_file():
        return [], [], False
    records, errors = [], []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        return [], [f"unreadable: {type(error).__name__}: {error}"], True
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except Exception as error:
            errors.append(f"line {number}: {type(error).__name__}: {error}")
            continue
        if isinstance(item, dict):
            records.append(item)
        else:
            errors.append(f"line {number}: JSON value is not an object")
    return records, errors, True


def _read_csv_table(path):
    """Lenient CSV reader: returns (header, rows_as_dicts, errors, present)."""
    path = Path(path)
    if not path.is_file():
        return [], [], [], False
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
            rows = []
            for number, row in enumerate(reader, start=2):
                if row is None:
                    continue
                if any(value is None for value in row.values()):
                    rows.append({"__line__": number, **{k: v for k, v in row.items() if k},
                                 "__bad__": "column count mismatch"})
                    continue
                rows.append(row)
        return header, rows, [], True
    except Exception as error:
        return [], [], [f"unreadable: {type(error).__name__}: {error}"], True


def _maybe_float(value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return _finite_float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in ("none", "null", "nan", "pending", "n/a"):
            return None
        try:
            return _finite_float(float(text))
        except ValueError:
            return None
    return None


def _maybe_int(value):
    number = _maybe_float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _natural_key(text):
    import re
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


# --------------------------------------------------------------------------- matrix / metric core
def _as_count_matrix(value, name="matrix"):
    """16x16 non-negative integer count matrix from flat-256 or nested lists."""
    array = np.asarray(value)
    if array.dtype.kind not in "iu":
        raise ValueError(f"{name} 必须是整数计数（实际 dtype={array.dtype}）")
    if array.shape == (CLASSES * CLASSES,):
        array = array.reshape(CLASSES, CLASSES)
    if array.shape != (CLASSES, CLASSES):
        raise ValueError(f"{name} 必须是 16x16 或长度 256（实际 shape={array.shape}）")
    if array.size and int(array.min()) < 0:
        raise ValueError(f"{name} 含负计数")
    return array.astype(np.int64, copy=True)


def _scores_fallback(matrix):
    """Exact copy of F05a ``record.scores`` (used only if the F05a module cannot be imported)."""
    matrix = np.asarray(matrix, dtype=np.int64)
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    tp = matrix.diagonal()
    fp = predicted - tp
    fn = support - tp
    union = support + predicted - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, tp / np.maximum(support, 1), 0.0)
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "iou_pct": float(100 * iou[index]) if union[index] > 0 else None,
            "tp": int(tp[index]), "fp": int(fp[index]), "fn": int(fn[index]),
            "support": int(support[index]), "predicted": int(predicted[index]),
        }
    return {"miou_pct": float(100 * iou.mean()), "macc_pct": float(100 * accuracy.mean()),
            "oa_pct": float(100 * tp.sum() / max(int(support.sum()), 1)),
            "labelled_points": int(support.sum()), "classes": len(CLASS_NAMES),
            "per_class": per_class}


def _scores(matrix):
    """Metrics from a 16x16 integer matrix, using F05a ``record.scores`` when importable."""
    matrix = _as_count_matrix(matrix, "matrix")
    if _f05a_record is not None:
        return _f05a_record.scores(matrix)
    return _scores_fallback(matrix)


def _miou_fraction(matrix):
    """Exact rational mIoU in percentage points (same convention as pairing.miou_fraction)."""
    matrix = _as_count_matrix(matrix, "matrix")
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = np.diagonal(matrix)
    union = support + predicted - tp
    total = Fraction(0)
    for index in range(CLASSES):
        if int(union[index]) > 0:
            total += Fraction(int(tp[index]), int(union[index]))
    return Fraction(100, CLASSES) * total


def _miou_batch(matrices):
    """Vectorised float mIoU (percentage points) for a stack of integer matrices."""
    support = matrices.sum(axis=2)
    predicted = matrices.sum(axis=1)
    diagonal = np.arange(CLASSES)
    tp = matrices[:, diagonal, diagonal]
    union = support + predicted - tp
    ratio = np.where(union > 0, tp / np.maximum(union, 1), 0.0)
    return (100.0 / CLASSES) * ratio.sum(axis=1)


def _scene_blocks_150(tokens):
    """Sorted tokens shuffled by a fresh PCG64(20261101); 5 blocks of 30 (decision.scene_blocks)."""
    ordered = sorted(str(token) for token in tokens)
    if len(set(ordered)) != len(ordered):
        raise ValueError("场景 token 重复")
    if len(ordered) != BLOCKS * SCENES_PER_BLOCK:
        raise ValueError(f"场景数 {len(ordered)} != {BLOCKS}x{SCENES_PER_BLOCK}")
    rng = np.random.Generator(np.random.PCG64(BLOCK_SHUFFLE_SEED))
    permutation = [int(value) for value in rng.permutation(len(ordered))]
    shuffled = [ordered[index] for index in permutation]
    return [shuffled[start:start + SCENES_PER_BLOCK]
            for start in range(0, len(shuffled), SCENES_PER_BLOCK)]


def paired_scene_effect(candidate_matrices, reference_matrices, *, scene_tokens=None,
                        n_bootstrap=BOOTSTRAP_REPEATS, bootstrap_seed=BOOTSTRAP_SEED,
                        block_seed=BLOCK_SHUFFLE_SEED, quantiles=BOOTSTRAP_QUANTILES):
    """Paired scene-level effect of candidate minus reference on 16x16 count matrices.

    ``candidate_matrices`` / ``reference_matrices`` may be mappings ``token -> matrix``
    or sequences aligned with ``scene_tokens``.  Matrices are aligned by sorted token.
    For a non-150-scene input (unit tests with e.g. two scenes) the exact delta,
    bootstrap and leave-one-out are still computed; the fixed 5x30 block statistic
    is only defined for exactly 150 scenes and is returned as ``None`` otherwise.
    """
    if isinstance(candidate_matrices, Mapping) or isinstance(reference_matrices, Mapping):
        if not (isinstance(candidate_matrices, Mapping)
                and isinstance(reference_matrices, Mapping)):
            raise ValueError("candidate/reference 要么都是 {token: matrix} 映射，要么都是序列")
        cand_tokens = sorted(str(token) for token in candidate_matrices)
        ref_tokens = sorted(str(token) for token in reference_matrices)
        if len(set(cand_tokens)) != len(cand_tokens) or len(set(ref_tokens)) != len(ref_tokens):
            raise ValueError("场景 token 重复")
        if cand_tokens != ref_tokens:
            missing = sorted(set(ref_tokens) - set(cand_tokens))
            extra = sorted(set(cand_tokens) - set(ref_tokens))
            raise ValueError(f"候选/参照场景 token 集合不一致（缺 {len(missing)}，多 {len(extra)}）")
        tokens = cand_tokens
        cand = np.stack([_as_count_matrix(candidate_matrices[token], f"candidate[{token}]")
                         for token in tokens])
        ref = np.stack([_as_count_matrix(reference_matrices[token], f"reference[{token}]")
                        for token in tokens])
    else:
        if scene_tokens is None:
            raise ValueError("序列矩阵必须提供 scene_tokens")
        tokens = [str(token) for token in scene_tokens]
        if len(set(tokens)) != len(tokens):
            raise ValueError("scene_tokens 重复")
        order = sorted(range(len(tokens)), key=lambda index: tokens[index])
        tokens = [tokens[index] for index in order]
        cand_list = list(candidate_matrices)
        ref_list = list(reference_matrices)
        if len(cand_list) != len(tokens) or len(ref_list) != len(tokens):
            raise ValueError("矩阵数与 scene_tokens 数量不一致")
        cand = np.stack([_as_count_matrix(cand_list[index], "candidate")
                         for index in order])
        ref = np.stack([_as_count_matrix(ref_list[index], "reference")
                        for index in order])
    n = len(tokens)
    if n < 2:
        raise ValueError("至少需要 2 个场景才能做留一与重采样")
    repeats = int(n_bootstrap)
    if repeats < 1:
        raise ValueError("n_bootstrap 必须 >= 1")

    cand_total = cand.sum(axis=0)
    ref_total = ref.sum(axis=0)
    delta_exact = _miou_fraction(cand_total) - _miou_fraction(ref_total)

    # Leave-one-scene-out: recompute mIoU after subtracting that scene from both totals.
    loo = []
    for index in range(n):
        loo.append(_miou_fraction(cand_total - cand[index])
                   - _miou_fraction(ref_total - ref[index]))
    worst_index = min(range(n), key=lambda index: (loo[index], tokens[index]))
    worst_value = loo[worst_index]

    # Paired bootstrap: shared scene indices for candidate and reference, fresh PCG64 seed.
    rng = np.random.Generator(np.random.PCG64(int(bootstrap_seed)))
    draws = rng.integers(0, n, size=(repeats, n))
    flat_cand = cand.reshape(n, CLASSES * CLASSES)
    flat_ref = ref.reshape(n, CLASSES * CLASSES)
    rows = np.repeat(np.arange(repeats, dtype=np.int64), n)
    cols = draws.reshape(-1).astype(np.int64)
    counts = np.zeros((repeats, n), dtype=np.int64)
    np.add.at(counts, (rows, cols), 1)
    boot_cand = (counts @ flat_cand).reshape(repeats, CLASSES, CLASSES)
    boot_ref = (counts @ flat_ref).reshape(repeats, CLASSES, CLASSES)
    deltas = _miou_batch(boot_cand) - _miou_batch(boot_ref)
    boot_mean = float(np.mean(deltas))
    low, high = np.percentile(deltas, [float(quantiles[0]), float(quantiles[1])])
    low, high = float(low), float(high)

    blocks_positive = None
    block_deltas = None
    block_tokens = None
    if n == BLOCKS * SCENES_PER_BLOCK:
        if block_seed != BLOCK_SHUFFLE_SEED:
            rng_block = np.random.Generator(np.random.PCG64(int(block_seed)))
            permutation = [int(value) for value in rng_block.permutation(n)]
            shuffled = [tokens[index] for index in permutation]
            block_tokens = [shuffled[start:start + SCENES_PER_BLOCK]
                            for start in range(0, n, SCENES_PER_BLOCK)]
        else:
            block_tokens = _scene_blocks_150(tokens)
        token_index = {token: index for index, token in enumerate(tokens)}
        block_deltas = []
        for group in block_tokens:
            indices = [token_index[token] for token in group]
            value = (_miou_fraction(cand[indices].sum(axis=0))
                     - _miou_fraction(ref[indices].sum(axis=0)))
            block_deltas.append(float(value))
        blocks_positive = int(sum(1 for value in block_deltas if value > 0))

    return {
        "n_scenes": int(n),
        "n_bootstrap": int(repeats),
        "bootstrap_seed": int(bootstrap_seed),
        "bootstrap_generator": RNG_GENERATOR,
        "block_shuffle_seed": int(block_seed),
        "delta_pp": float(delta_exact),
        "delta_exact": delta_exact,
        "candidate_miou": float(_miou_fraction(cand_total)),
        "reference_miou": float(_miou_fraction(ref_total)),
        "boot_mean": boot_mean,
        "ci_low": low,
        "ci_high": high,
        "ci_contains_zero": bool(low <= 0.0 <= high),
        "loo_min_delta_pp": float(worst_value),
        "loo_min_scene": tokens[worst_index],
        "worst_scene": tokens[worst_index],
        "loo_values": [float(value) for value in loo],
        "blocks_positive": blocks_positive,
        "blocks_total": (len(block_deltas) if block_deltas is not None else None),
        "block_deltas": block_deltas,
        "block_tokens": block_tokens,
    }


# --------------------------------------------------------------------------- transition / pair evidence
def map_transition_counts(transitions, changes=None):
    """Map F05a ``comparison.transitions`` to cc/wc/cw/ww + conditional rates.

    Returns a dict with integer counts and rates; raises ``ValueError`` for
    missing / negative / non-integer counts or when cc+wc+cw+ww != labelled_points.
    """
    if not isinstance(transitions, Mapping):
        raise ValueError("transitions 缺失或不是映射")
    def _count(key):
        if key not in transitions or transitions[key] is None:
            raise ValueError(f"transitions 缺少 {key}")
        value = transitions[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"transitions.{key} 必须是整数，实际 {value!r}")
        value = int(value)
        if value < 0:
            raise ValueError(f"transitions.{key} 为负：{value}")
        return value
    valid = _count("labelled_points")
    wc = _count("wrong_to_right")
    cw = _count("right_to_wrong")
    wrong_to_other = _count("wrong_to_other_wrong")
    wrong_stays = _count("wrong_stays_wrong")
    ww = wrong_to_other + wrong_stays
    cc = valid - wc - cw - ww
    if cc < 0:
        raise ValueError(
            f"四格与非负校验失败：valid={valid} wc={wc} cw={cw} ww={ww} -> cc={cc}")
    if cc + wc + cw + ww != valid:
        raise ValueError("四格和 != labelled_points")
    reported_net = transitions.get("net_correction")
    if reported_net is not None and _int_or_none(reported_net) != wc - cw:
        raise ValueError(f"net_correction={reported_net!r} 与 wc-cw={wc - cw} 不一致")
    reported_changed = transitions.get("changed_points")
    changed_note = None
    if reported_changed is not None and _int_or_none(reported_changed) is not None:
        implied = wc + cw + wrong_to_other
        if int(reported_changed) != implied:
            changed_note = (f"changed_points={reported_changed} 与 wc+cw+wrong_to_other_wrong={implied} 不一致")
    changed_inside = None
    changed_outside = None
    if isinstance(changes, Mapping):
        changed_inside = _int_or_none(changes.get("changed_inside"))
        changed_outside = _int_or_none(changes.get("changed_outside"))
    rescue_den = wc + ww
    harm_den = cc + cw
    net = wc - cw
    return {
        "valid": int(valid), "cc": int(cc), "wc": int(wc), "cw": int(cw), "ww": int(ww),
        "net": int(net),
        "net_rate": (net / valid) if valid > 0 else None,
        "reference_correct": int(cc + cw), "candidate_correct": int(cc + wc),
        "rescue_denominator": int(rescue_den),
        "rescue_rate": (wc / rescue_den) if rescue_den > 0 else None,
        "harm_denominator": int(harm_den),
        "harm_rate": (cw / harm_den) if harm_den > 0 else None,
        "changed_inside": changed_inside, "changed_outside": changed_outside,
        "changed_points_reported": _int_or_none(reported_changed),
        "note": changed_note,
    }


def _pair_counts_from_mapping(counts, name):
    """Validate one pairing counts mapping; reject booleans/floats/negatives/identity breaks."""
    if not isinstance(counts, Mapping):
        raise PairEvidenceError(f"{name} 必须是四格计数字典")
    values = {}
    for key in ("cc", "wc", "cw", "ww"):
        if key not in counts:
            raise PairEvidenceError(f"{name} 缺少 {key}")
        value = counts[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise PairEvidenceError(f"{name}.{key} 必须是整数，实际 {value!r}")
        value = int(value)
        if value < 0:
            raise PairEvidenceError(f"{name}.{key} 为负：{value}")
        values[key] = value
    total = sum(values.values())
    net = values["wc"] - values["cw"]
    for key, expected in (("valid", total), ("net", net),
                          ("reference_correct", values["cc"] + values["cw"]),
                          ("candidate_correct", values["cc"] + values["wc"])):
        if key in counts and counts[key] is not None:
            actual = counts[key]
            if isinstance(actual, (bool, np.bool_)) or not isinstance(actual, (int, np.integer)):
                raise PairEvidenceError(f"{name}.{key} 必须是整数")
            if int(actual) != expected:
                raise PairEvidenceError(
                    f"{name}.{key}={actual} 与四格不一致（应为 {expected}）")
    for key, expected in (("rescue_rate", (values["wc"] / (values["wc"] + values["ww"]))
                           if (values["wc"] + values["ww"]) > 0 else None),
                          ("harm_rate", (values["cw"] / (values["cc"] + values["cw"]))
                           if (values["cc"] + values["cw"]) > 0 else None)):
        if key in counts and counts[key] is not None:
            actual = _finite_float(counts[key])
            if actual is None or expected is None or abs(actual - expected) > 1e-9:
                raise PairEvidenceError(f"{name}.{key}={counts[key]!r} 与四格不一致")
    return values


def _extract_pair_result(payload, *, wrapper_meta=None):
    """Locate and validate a v3_pairing_v1 result inside ``payload`` (direct or wrapper)."""
    meta = dict(wrapper_meta or {})
    if not isinstance(payload, Mapping):
        raise PairEvidenceError("配对证据必须是 JSON 对象（v3_pairing_v1 PairAccumulator 结果）")
    # Explicit rejection of confusion-matrix-derived material.  A genuine
    # PairAccumulator.result() never has these top-level keys (its per-scene
    # matrices live inside scenes[].confusion_reference/candidate).
    for forbidden in ("scene_confusion", "scene_confusion_point_head", "outputs",
                      "comparison", "matrix", "confusion_matrix", "derived_from",
                      "fused_minus_point_miou_pct"):
        if forbidden in payload:
            raise PairEvidenceError(
                f"配对证据含 {forbidden!r} 且不是 {PAIR_SCHEMA}；禁止由混淆矩阵/摘要推导四格")
    if payload.get("schema") == PAIR_SCHEMA:
        result = payload
    else:
        result = None
        for key in ("pair", "pairing", "pair_result", "pair_evidence",
                    "active_vs_forced_center", "result", "evidence"):
            nested = payload.get(key)
            if isinstance(nested, Mapping) and nested.get("schema") == PAIR_SCHEMA:
                result = nested
                for meta_key in ("run_id", "candidate_run", "reference_run", "role",
                                 "condition", "tta", "candidate", "reference",
                                 "evidence_type"):
                    if meta_key in payload and meta_key not in meta:
                        meta[meta_key] = payload[meta_key]
                break
        if result is None:
            raise PairEvidenceError(
                f"不是 {PAIR_SCHEMA} 配对结果（缺少 schema 或 counts）；"
                "四格只能来自真实同点 PairAccumulator 证据，不能由混淆矩阵推导")
    if "counts" not in result:
        raise PairEvidenceError("v3_pairing_v1 结果缺少 counts；疑似由矩阵拼凑，拒绝")
    for key in ("pair_method",):
        if key in result and result[key] is not None and str(result[key]) != "same_point_predictions":
            raise PairEvidenceError(f"pair_method={result[key]!r} 不是 same_point_predictions")
    for key in ("derived_from", "derived_from_confusion", "from_confusion_matrix",
                "source_schema"):
        if key in result and result[key] not in (None, "", PAIR_SCHEMA):
            raise PairEvidenceError(f"配对证据 {key}={result[key]!r} 表明不是真实同点证据")
    if result.get("source") in ("confusion_matrix", "summary", "confusion_matrices"):
        raise PairEvidenceError("source 表明四格来自混淆矩阵，拒绝")
    counts = _pair_counts_from_mapping(result.get("counts"), "counts")
    total = sum(counts.values())
    for key in ("n_valid", "valid"):
        if key in result and result[key] is not None:
            actual = result[key]
            if isinstance(actual, (bool, np.bool_)) or not isinstance(actual, (int, np.integer)):
                raise PairEvidenceError(f"{key} 必须是整数")
            if int(actual) != total:
                raise PairEvidenceError(f"{key}={actual} != cc+wc+cw+ww={total}")
    partitions = {}
    raw_partitions = result.get("partitions")
    if raw_partitions is not None:
        if not isinstance(raw_partitions, Mapping):
            raise PairEvidenceError("partitions 必须是映射")
        for slot, block in raw_partitions.items():
            slot_name = str(slot)
            if slot_name == "overlap":
                continue
            if not isinstance(block, Mapping):
                raise PairEvidenceError(f"partitions.{slot_name} 必须是映射")
            block_counts = block.get("counts", block)
            partitions[slot_name] = _pair_counts_from_mapping(
                block_counts, f"partitions.{slot_name}.counts")
        if "all" in partitions and partitions["all"] != counts:
            raise PairEvidenceError("partitions.all 与顶层 counts 不一致")
        regions_present = [name for name in REGIONS if name in partitions]
        if len(regions_present) == len(REGIONS):
            for key in ("cc", "wc", "cw", "ww"):
                if sum(partitions[name][key] for name in REGIONS) != counts[key]:
                    raise PairEvidenceError(
                        f"互斥分区 front+other+outside 的 {key} 之和不等于 all")
    elif isinstance(result.get("regions"), Mapping):
        for slot, block in result["regions"].items():
            slot_name = str(slot)
            if slot_name not in REGIONS:
                continue
            block_counts = block.get("counts", block) if isinstance(block, Mapping) else block
            partitions[slot_name] = _pair_counts_from_mapping(
                block_counts, f"regions.{slot_name}")
        if len([name for name in REGIONS if name in partitions]) == len(REGIONS):
            for key in ("cc", "wc", "cw", "ww"):
                if sum(partitions[name][key] for name in REGIONS) != counts[key]:
                    raise PairEvidenceError(
                        f"互斥分区 front+other+outside 的 {key} 之和不等于 all")
    overlap_counts = None
    raw_overlap = result.get("overlap")
    if isinstance(raw_overlap, Mapping):
        raw_overlap_counts = raw_overlap.get("counts", raw_overlap)
        try:
            overlap_counts = _pair_counts_from_mapping(raw_overlap_counts, "overlap.counts")
        except PairEvidenceError:
            if "cc" in raw_overlap_counts:
                raise
    for key in ("run_id", "candidate_run", "reference_run", "role", "condition", "tta",
                "candidate", "reference", "evidence_type"):
        if key in result and key not in meta and result[key] is not None:
            meta[key] = result[key]
    conditions = result.get("conditions")
    if isinstance(conditions, Mapping):
        meta.setdefault("conditions", dict(conditions))
    for key in ("n_frames", "n_scenes", "n_raw", "n_ignored", "n_valid"):
        if key in result:
            meta[key] = result[key]
    return {"counts": counts, "partitions": partitions, "overlap": overlap_counts,
            "meta": meta, "raw": result}


def _pair_row_from_counts(*, evidence_type, counts, candidate, reference,
                          candidate_run, reference_run, run_id, role, condition, tta,
                          partition, exclusive, evidence_source, evidence_path,
                          weight_hash=None, status="completed", note=None,
                          n_frames=None):
    cc, wc, cw, ww = counts["cc"], counts["wc"], counts["cw"], counts["ww"]
    valid = cc + wc + cw + ww
    net = wc - cw
    rescue_den = wc + ww
    harm_den = cc + cw
    return {
        "evidence_type": evidence_type,
        "run_id": run_id,
        "candidate_run": candidate_run,
        "reference_run": reference_run,
        "candidate": candidate,
        "reference": reference,
        "role": role,
        "condition": condition,
        "tta": tta,
        "partition": partition,
        "partition_exclusive": exclusive,
        "valid": int(valid),
        "cc": int(cc), "wc": int(wc), "cw": int(cw), "ww": int(ww),
        "net": int(net),
        "net_rate": (net / valid) if valid > 0 else None,
        "reference_correct": int(cc + cw),
        "candidate_correct": int(cc + wc),
        "rescue_denominator": int(rescue_den),
        "rescue_rate": (wc / rescue_den) if rescue_den > 0 else None,
        "harm_denominator": int(harm_den),
        "harm_rate": (cw / harm_den) if harm_den > 0 else None,
        "changed_inside": None, "changed_outside": None,
        "changed_points_reported": None,
        "n_frames": _int_or_none(n_frames),
        "evidence_source": evidence_source,
        "evidence_path": str(evidence_path) if evidence_path is not None else None,
        "weight_hash": weight_hash,
        "status": status,
        "note": note,
    }

def ingest_pair_evidence(payload, *, evidence_type="cross_model_candidate_vs_baseline",
                         candidate=None, reference=None, candidate_run=None,
                         reference_run=None, role=None, condition=None, tta=None,
                         source_path=None, weight_hash=None):
    """Validate real ``v3_pairing_v1`` evidence and return normalized transition rows.

    One row is emitted for ``partition="all"`` and one per available exclusive
    region (front/other/outside); ``overlap`` is emitted separately as a
    non-exclusive diagnostic when present.  Raises :class:`PairEvidenceError`
    for negative/non-integer counts, identity breaks, missing schema, or any
    object that looks like it was derived from confusion matrices.
    """
    parsed = _extract_pair_result(payload)
    meta = parsed["meta"]
    conditions = meta.get("conditions") if isinstance(meta.get("conditions"), Mapping) else {}
    eff_evidence = evidence_type or meta.get("evidence_type") or "cross_model_candidate_vs_baseline"
    if meta.get("evidence_type"):
        eff_evidence = str(meta["evidence_type"])
    eff_candidate = candidate or meta.get("candidate")
    eff_reference = reference or meta.get("reference")
    if not eff_candidate:
        eff_candidate = "active" if eff_evidence == "active_vs_forced_center" else "candidate"
    if not eff_reference:
        eff_reference = "forced_center" if eff_evidence == "active_vs_forced_center" else "reference"
    eff_candidate_run = candidate_run or meta.get("candidate_run")
    eff_reference_run = reference_run or meta.get("reference_run")
    eff_run = meta.get("run_id")
    eff_role = role or meta.get("role")
    eff_condition = condition or meta.get("condition")
    if eff_condition is None and conditions:
        ref_cond, cand_cond = conditions.get("reference"), conditions.get("candidate")
        if ref_cond is not None and cand_cond is not None and ref_cond == cand_cond:
            eff_condition = str(ref_cond)
        elif ref_cond is not None or cand_cond is not None:
            eff_condition = f"{ref_cond}->{cand_cond}"
    eff_tta = _int_or_none(tta if tta is not None else meta.get("tta"))
    if eff_tta is None:
        eff_tta = 1
    eff_weight = weight_hash if weight_hash is not None else meta.get("weight_hash")
    eff_frames = meta.get("n_frames")
    rows = []
    partitions = parsed["partitions"]
    all_counts = parsed["counts"]
    rows.append(_pair_row_from_counts(
        evidence_type=eff_evidence, counts=all_counts, candidate=eff_candidate,
        reference=eff_reference, candidate_run=eff_candidate_run,
        reference_run=eff_reference_run, run_id=eff_run or eff_candidate_run,
        role=eff_role, condition=eff_condition, tta=eff_tta, partition="all",
        exclusive=True, evidence_source="v3_pairing_v1.PairAccumulator",
        evidence_path=source_path, weight_hash=eff_weight, status="completed",
        n_frames=eff_frames,
        note=("same-point PairAccumulator counts; never derived from confusion matrices"
              + (f"; regions present: {', '.join(REGIONS)}"
                 if all(name in partitions for name in REGIONS) else ""))))
    for name in REGIONS:
        if name in partitions:
            rows.append(_pair_row_from_counts(
                evidence_type=eff_evidence, counts=partitions[name],
                candidate=eff_candidate, reference=eff_reference,
                candidate_run=eff_candidate_run, reference_run=eff_reference_run,
                run_id=eff_run or eff_candidate_run, role=eff_role,
                condition=eff_condition, tta=eff_tta, partition=name,
                exclusive=True, evidence_source="v3_pairing_v1.partitions",
                evidence_path=source_path, weight_hash=eff_weight, status="completed",
                n_frames=eff_frames,
                note="exclusive fixed-origin region (raw6 front/other/outside)"))
    if parsed["overlap"] is not None:
        rows.append(_pair_row_from_counts(
            evidence_type=eff_evidence, counts=parsed["overlap"],
            candidate=eff_candidate, reference=eff_reference,
            candidate_run=eff_candidate_run, reference_run=eff_reference_run,
            run_id=eff_run or eff_candidate_run, role=eff_role,
            condition=eff_condition, tta=eff_tta, partition="overlap",
            exclusive=False, evidence_source="v3_pairing_v1.overlap",
            evidence_path=source_path, weight_hash=eff_weight, status="completed",
            n_frames=eff_frames,
            note="overlap=sum(raw6)>=2, non-exclusive diagnostic, not a fourth region"))
    return rows


def _iter_pair_payloads(node):
    """Yield (pairing_result_dict, wrapper_meta) from arbitrary probe/pair JSON."""
    if isinstance(node, list):
        for item in node:
            yield from _iter_pair_payloads(item)
        return
    if not isinstance(node, Mapping):
        return
    if node.get("schema") == PAIR_SCHEMA and "counts" in node:
        yield dict(node), {}
        return
    if node.get("schema") == "gsrc_pair_file_v1" or (
            isinstance(node.get("conditions"), Mapping)
            and node.get("pair_schema") == PAIR_SCHEMA):
        wrapper_meta = {key: node[key] for key in (
            "run_id", "candidate_run", "reference_run", "role", "tta",
            "candidate", "reference", "evidence_type", "weight_hash",
            "subset", "ability_frames") if key in node}
        conditions = node.get("conditions") if isinstance(node.get("conditions"), Mapping) else {}
        for cond, result in conditions.items():
            if isinstance(result, Mapping) and result.get("schema") == PAIR_SCHEMA \
                    and "counts" in result:
                meta = dict(wrapper_meta)
                meta.setdefault("condition", str(cond))
                yield dict(result), meta
        return
    wrapper_meta = {key: node[key] for key in (
        "run_id", "candidate_run", "reference_run", "role", "condition", "tta",
        "candidate", "reference", "evidence_type", "weight_hash") if key in node}
    for key, value in node.items():
        if isinstance(value, (Mapping, list)):
            for payload, inner_meta in _iter_pair_payloads(value):
                merged = dict(wrapper_meta)
                merged.update(inner_meta)
                yield payload, merged


# --------------------------------------------------------------------------- inputs: manifest / runs
def _resolve_path(value, bases):
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidates = []
    for base in bases:
        if base is None:
            continue
        candidates.append((Path(base) / path).resolve())
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if candidates:
        return candidates[0]
    return path.resolve()


def _normalize_manifest_status(value):
    text = str(value).strip().lower() if value is not None else ""
    if text in ("completed", "complete", "done", "success", "succeeded"):
        return "completed"
    if text in ("reused", "reuse"):
        return "reused"
    if text in ("pending", "queued", "waiting", "not_started", "missing"):
        return "pending"
    if text in ("failed", "failure", "error"):
        return "failed"
    if text in ("running", "in_progress"):
        return "pending"
    return text or "pending"


def _load_manifest(manifest_path):
    path = Path(manifest_path)
    try:
        payload = _read_json_file(path)
    except Exception as error:
        raise AnalysisError(f"无法读取 results manifest：{path}（{type(error).__name__}: {error}）")
    if not isinstance(payload, dict):
        raise AnalysisError(f"results manifest 不是 JSON 对象：{path}")
    schema = payload.get("schema")
    if schema != MANIFEST_SCHEMA:
        raise AnalysisError(
            f"results manifest schema={schema!r}，期望 {MANIFEST_SCHEMA!r}：{path}")
    for key in ("runs", "evals", "pairs", "probe"):
        if key in payload and payload[key] is not None and not isinstance(payload[key], list):
            raise AnalysisError(f"results manifest.{key} 必须是列表：{path}")
    return payload


def _normalize_path_entries(raw, *, kind, bases, notes):
    """Normalize manifest pairs/probe entries (string or {path,...metadata}) to [{path,meta}]."""
    entries = []
    if raw is None:
        return entries
    if isinstance(raw, (str, Path)):
        raw = [raw]
    if not isinstance(raw, list):
        notes.append(f"manifest.{kind} 不是列表，已忽略")
        return entries
    for item in raw:
        if isinstance(item, (str, Path)):
            path = _resolve_path(item, bases)
            entries.append({"path": path, "meta": {}, "original": str(item)})
        elif isinstance(item, Mapping):
            value = None
            for key in ("path", "file", "json", "summary_path", "evidence_path"):
                if item.get(key) is not None:
                    value = item[key]
                    break
            if value is None:
                notes.append(f"manifest.{kind} 条目缺少路径，已忽略：{item!r}")
                continue
            path = _resolve_path(value, bases)
            meta = {str(k): v for k, v in item.items()
                    if k not in ("path", "file", "json", "summary_path", "evidence_path")}
            entries.append({"path": path, "meta": meta, "original": str(value)})
        else:
            notes.append(f"manifest.{kind} 条目类型不支持，已忽略：{type(item).__name__}")
    return entries


def _expected_run_specs():
    specs = OrderedDict()
    for item in GSRC.RUNS:
        variant = item["variant"]
        spec = {
            "run_id": item["run_id"],
            "variant": variant,
            "model": GSRC.VARIANTS[variant]["model"],
            "seed_name": item["seed_name"],
            "seed": int(GSRC.SEEDS[item["seed_name"]]),
            "role": item["role"],
            "tier": item["tier"],
            "j_training": bool(item["j_training"]),
        }
        specs[item["run_id"]] = spec
    return specs


def prepare_inputs(run_root=None, manifest_path=None, pairs=None, probe=None):
    """Resolve run dirs, manifest entries and CLI evidence paths without touching receipts."""
    notes = []
    run_root_path = Path(run_root).expanduser().resolve() if run_root is not None \
        else Path(GSRC.DEFAULT_RUN_ROOT).resolve()
    manifest = _load_manifest(manifest_path) if manifest_path is not None else None
    manifest_path = Path(manifest_path).expanduser().resolve() if manifest_path is not None else None
    manifest_dir = manifest_path.parent if manifest_path is not None else None
    specs = _expected_run_specs()

    run_entries = {}
    if manifest is not None:
        for raw in manifest.get("runs") or []:
            if not isinstance(raw, Mapping):
                notes.append("manifest.runs 含非对象条目，已忽略")
                continue
            run_id = _str_or_none(raw.get("run_id"))
            if run_id is None:
                notes.append("manifest.runs 条目缺少 run_id，已忽略")
                continue
            if run_id in run_entries:
                notes.append(f"manifest.runs 重复 run_id={run_id}；保留首条")
                continue
            run_entries[run_id] = dict(raw)

    runs = OrderedDict()
    for run_id, spec in specs.items():
        raw = run_entries.get(run_id)
        if raw is not None:
            run_dir = _resolve_path(raw.get("run_dir"), [manifest_dir, run_root_path]) \
                if raw.get("run_dir") is not None else (run_root_path / run_id)
        else:
            run_dir = run_root_path / run_id
        runs[run_id] = {**spec, "run_dir": Path(run_dir), "manifest_run": raw}
    for run_id in run_entries:
        if run_id not in specs:
            notes.append(f"manifest.runs 含未知 run_id={run_id}，未纳入 10 行 runs.csv")

    eval_entries = {}
    if manifest is not None:
        for raw in manifest.get("evals") or []:
            if not isinstance(raw, Mapping):
                notes.append("manifest.evals 含非对象条目，已忽略")
                continue
            key = _str_or_none(raw.get("key"))
            parts = key.split("|") if key else []
            run_id = _str_or_none(raw.get("run_id")) or (parts[0] if len(parts) > 0 else None)
            role = _str_or_none(raw.get("role")) or (parts[1] if len(parts) > 1 else None)
            condition = _str_or_none(raw.get("condition")) or (parts[3] if len(parts) > 3 else None)
            tta = _int_or_none(raw.get("tta"))
            if tta is None and len(parts) > 2 and str(parts[2]).lower().startswith("tta"):
                tta = _int_or_none(str(parts[2])[3:])
            head = _str_or_none(raw.get("head")) or (parts[4] if len(parts) > 4 else None) or "fused"
            head = head.lower()
            if tta is None:
                tta = 1
            if run_id not in specs or role not in ("last", "best") or condition not in ALL_CONDITIONS:
                notes.append(f"manifest.evals 含非 GSRC 124 逻辑评测的条目，已忽略：key={key!r}")
                continue
            if tta != 1:
                notes.append(f"manifest.evals tta={tta} != 1，GSRC 仅 TTA1，已忽略：{key!r}")
                continue
            if head not in HEADS:
                notes.append(f"manifest.evals head={head!r} 未知，已忽略：{key!r}")
                continue
            status = _normalize_manifest_status(raw.get("status"))
            source = _str_or_none(raw.get("source")) or ("e02_reused" if status == "reused" else "gsrc")
            entry = {
                "key": key, "run_id": run_id, "role": role, "tta": 1,
                "condition": condition, "head": head, "status": status,
                "summary_path_raw": raw.get("summary_path"),
                "source": source,
                "weight_hash": _str_or_none(raw.get("weight_hash")),
                "protocol_hash": _str_or_none(raw.get("protocol_hash")),
                "raw": dict(raw),
            }
            bases = [manifest_dir, run_root_path]
            if entry["summary_path_raw"] is not None:
                entry["path"] = _resolve_path(entry["summary_path_raw"], bases)
            else:
                entry["path"] = None
            slot = (run_id, role, 1, condition, head)
            if slot in eval_entries:
                notes.append(f"manifest.evals 重复 key/head：{slot}；保留首条")
                continue
            eval_entries[slot] = entry

    pair_entries = _normalize_path_entries(
        (manifest or {}).get("pairs"), kind="pairs",
        bases=[manifest_dir, run_root_path], notes=notes)
    probe_entries = _normalize_path_entries(
        (manifest or {}).get("probe"), kind="probe",
        bases=[manifest_dir, run_root_path], notes=notes)
    for path in pairs or []:
        pair_entries.append({"path": _resolve_path(path, [Path.cwd()]), "meta": {},
                             "original": str(path)})
    for path in probe or []:
        probe_entries.append({"path": _resolve_path(path, [Path.cwd()]), "meta": {},
                              "original": str(path)})
    # De-duplicate resolved paths while keeping order.
    def _dedupe(entries):
        seen, out = set(), []
        for entry in entries:
            key = str(entry["path"])
            if key in seen:
                continue
            seen.add(key)
            out.append(entry)
        return out
    pair_entries = _dedupe(pair_entries)
    probe_entries = _dedupe(probe_entries)
    return {
        "run_root": run_root_path,
        "manifest_path": manifest_path,
        "manifest_dir": manifest_dir,
        "manifest": manifest,
        "runs": runs,
        "eval_entries": eval_entries,
        "pair_entries": pair_entries,
        "probe_entries": probe_entries,
        "notes": notes,
    }


# --------------------------------------------------------------------------- eval receipt parsing
def _reported_overall(overall):
    if not isinstance(overall, Mapping):
        return {"miou_pct": None, "macc_pct": None, "oa_pct": None, "labelled_points": None}
    def _pick(*keys):
        for key in keys:
            if key in overall:
                value = _finite_float(overall[key])
                if value is not None:
                    return value
        return None
    labelled = None
    for key in ("labelled_points", "valid_points", "n_valid"):
        if key in overall:
            labelled = _int_or_none(overall[key])
            if labelled is not None:
                break
    return {
        "miou_pct": _pick("miou_pct", "miou", "mIoU_pct", "mIoU"),
        "macc_pct": _pick("macc_pct", "macc", "mAcc_pct"),
        "oa_pct": _pick("oa_pct", "oa", "OA_pct"),
        "labelled_points": labelled,
    }


def _normalise_per_class(raw):
    """Flexible per-class IoU: {class: {iou_pct}|float} or list of dicts/16 floats."""
    result = {}
    if isinstance(raw, Mapping):
        for name, value in raw.items():
            name = str(name)
            if name not in CLASS_NAMES:
                continue
            if isinstance(value, Mapping):
                iou = None
                for key in ("iou_pct", "iou", "IoU_pct", "IoU"):
                    if key in value:
                        iou = _finite_float(value[key])
                        if iou is not None:
                            break
                entry = {"iou_pct": iou}
                for key in ("tp", "fp", "fn", "support", "predicted"):
                    if key in value:
                        entry[key] = _int_or_none(value[key])
                result[name] = entry
            else:
                result[name] = {"iou_pct": _finite_float(value)}
    elif isinstance(raw, (list, tuple)):
        if raw and all(isinstance(item, Mapping) for item in raw):
            for index, item in enumerate(raw):
                name = item.get("class_name") or item.get("name")
                if name is None and index < len(CLASS_NAMES):
                    name = CLASS_NAMES[index]
                if name not in CLASS_NAMES:
                    continue
                iou = None
                for key in ("iou_pct", "iou", "IoU_pct", "IoU"):
                    if key in item:
                        iou = _finite_float(item[key])
                        if iou is not None:
                            break
                entry = {"iou_pct": iou}
                for key in ("tp", "fp", "fn", "support", "predicted"):
                    if key in item:
                        entry[key] = _int_or_none(item[key])
                result[str(name)] = entry
        elif len(raw) == len(CLASS_NAMES):
            for name, value in zip(CLASS_NAMES, raw):
                result[name] = {"iou_pct": _finite_float(value)}
    return result


def _parse_scene_matrices(raw, name="scene_confusion"):
    """Parse {token: 16x16 | 256 list} into {token: int64 matrix}; returns (dict|None, error|None)."""
    if raw is None:
        return None, f"{name} missing"
    try:
        if isinstance(raw, Mapping):
            out = {}
            for token, value in raw.items():
                token_text = str(token)
                if token_text in out:
                    raise ValueError(f"duplicate scene token {token_text}")
                if isinstance(value, Mapping):
                    value = value.get("matrix", value.get("counts", value.get("confusion")))
                out[token_text] = _as_count_matrix(value, f"{name}[{token_text}]")
            return out, None
        if isinstance(raw, (list, tuple)):
            out = {}
            for index, item in enumerate(raw):
                if not isinstance(item, Mapping):
                    raise ValueError("scene_confusion 列表元素必须带 scene_token/token 的对象")
                token = item.get("scene_token") or item.get("token") or item.get("scene")
                if token is None:
                    raise ValueError(f"scene_confusion 列表第 {index} 项缺少 scene_token")
                token_text = str(token)
                if token_text in out:
                    raise ValueError(f"duplicate scene token {token_text}")
                value = item.get("matrix", item.get("counts", item.get("confusion")))
                out[token_text] = _as_count_matrix(value, f"{name}[{token_text}]")
            return out, None
        return None, f"{name} 类型不支持：{type(raw).__name__}"
    except Exception as error:
        return None, f"{name} 非法：{type(error).__name__}: {error}"


def _matrices_complete(matrices):
    if not isinstance(matrices, Mapping) or len(matrices) != EXPECTED_SCENES:
        return False
    try:
        total = 0
        for token, matrix in matrices.items():
            if not str(token):
                return False
            if not isinstance(matrix, np.ndarray) or matrix.shape != (CLASSES, CLASSES):
                return False
            if matrix.dtype.kind not in "iu" or int(matrix.min()) < 0:
                return False
            total += int(matrix.sum())
        return total > 0
    except Exception:
        return False


def _total_matrix(matrices):
    if not matrices:
        return None
    total = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    for matrix in matrices.values():
        total += matrix
    return total


def _normalise_strata(raw):
    """Strata name -> mIoU pct (or None); recompute from an embedded matrix when present."""
    result = {}
    if not isinstance(raw, Mapping):
        return result
    for name, value in raw.items():
        name = str(name)
        if isinstance(value, Mapping):
            miou = None
            for key in ("miou_pct", "miou", "mIoU_pct", "value"):
                if key in value:
                    miou = _finite_float(value[key])
                    if miou is not None:
                        break
            if miou is None and isinstance(value.get("overall"), Mapping):
                miou = _finite_float(value["overall"].get("miou_pct"))
            for key in ("matrix", "confusion", "counts"):
                if isinstance(value.get(key), (list, tuple)):
                    try:
                        miou = float(_scores(_as_count_matrix(value[key], f"strata[{name}]"))["miou_pct"])
                    except Exception:
                        pass
                    break
            result[name] = miou
        else:
            result[name] = _finite_float(value)
    for canonical, aliases in STRATUM_ALIASES.items():
        if canonical not in result:
            for alias in aliases[1:]:
                if alias in result:
                    result[canonical] = result[alias]
                    break
    return result


def _parse_regions(raw, name="regions"):
    """Parse region matrices; returns ({front,other,outside: matrix|None}, error|None)."""
    if raw is None:
        return None, f"{name} missing"
    if not isinstance(raw, Mapping):
        return None, f"{name} 不是映射"
    out, errors = {}, []
    for region in REGIONS:
        value = raw.get(region)
        if value is None:
            out[region] = None
            errors.append(f"{name}.{region} missing")
            continue
        if isinstance(value, Mapping):
            value = value.get("matrix", value.get("counts", value.get("confusion")))
        try:
            out[region] = _as_count_matrix(value, f"{name}.{region}")
        except Exception as error:
            out[region] = None
            errors.append(f"{name}.{region} 非法：{error}")
    return out, ("; ".join(errors) if errors else None)


def _regions_consistent(regions, total):
    if regions is None or total is None:
        return None
    if any(regions.get(region) is None for region in REGIONS):
        return False
    try:
        summed = regions["front"] + regions["other"] + regions["outside"]
        return bool(np.array_equal(summed, total))
    except Exception:
        return False


def _head_specificity(summary, path, head):
    """True if this summary is the head-specific copy for ``head``, False if another, None unknown."""
    declared = str(summary.get("head") or "").strip().lower()
    parent = Path(path).parent.name.strip().lower() if path is not None else ""
    if declared in HEADS:
        return declared == head
    if parent in HEADS:
        return parent == head
    return None


def _extract_head_payload(summary, head, path):
    """Extract raw head fields from an F05a-V3 summary (multi-head or single-head copy)."""
    if not isinstance(summary, Mapping):
        return None
    outputs = summary.get("outputs")
    multi = isinstance(outputs, Mapping) and any(item in outputs for item in HEADS)
    specific = _head_specificity(summary, path, head)
    declared = str(summary.get("head") or "").strip().lower()
    parent = Path(path).parent.name.strip().lower() if path is not None else ""
    payload = {"overall": None, "per_class": None, "strata": None,
               "scene_raw": None, "regions_raw": None}
    if multi:
        if head == "fused":
            if specific is False:
                return None
            block = outputs.get("fused") if isinstance(outputs.get("fused"), Mapping) else {}
            payload["overall"] = block.get("overall")
            if payload["overall"] is None and specific is not False:
                payload["overall"] = summary.get("overall")
            payload["per_class"] = block.get("per_class")
            payload["strata"] = block.get("strata")
            if payload["strata"] is None and specific is True:
                payload["strata"] = summary.get("strata")
            if specific is True:
                payload["scene_raw"] = summary.get("scene_confusion",
                                                    summary.get("scene_matrices"))
                payload["regions_raw"] = summary.get("regions")
            else:
                payload["scene_raw"] = block.get("scene_confusion", block.get("scene_matrices"))
                payload["regions_raw"] = block.get("regions")
        elif head in ("point_head", "closed_vision"):
            if specific is True:
                # Head-specific copy: top-level fields were overridden for this head.
                alias = head if head in outputs else "point_head"
                block = outputs.get(alias) if isinstance(outputs.get(alias), Mapping) else {}
                payload["overall"] = summary.get("overall") or block.get("overall")
                payload["per_class"] = summary.get("per_class") or block.get("per_class")
                payload["strata"] = summary.get("strata")
                if payload["strata"] is None:
                    payload["strata"] = block.get("strata")
                payload["scene_raw"] = summary.get("scene_confusion",
                                                    summary.get("scene_matrices"))
                payload["regions_raw"] = summary.get("regions")
            else:
                block = outputs.get("point_head")
                if not isinstance(block, Mapping):
                    return None
                payload["overall"] = block.get("overall")
                payload["per_class"] = block.get("per_class")
                payload["strata"] = block.get("strata")
                if head == "point_head":
                    payload["scene_raw"] = summary.get(
                        "scene_confusion_point_head", summary.get("scene_matrices_point_head"))
                    payload["regions_raw"] = summary.get(
                        "regions_point_head", summary.get("regions_point_head"))
                else:
                    payload["scene_raw"] = summary.get("scene_confusion_point_head")
                    payload["regions_raw"] = summary.get("regions_point_head")
        else:
            return None
    else:
        # Single-head F05a/D0-style summary.
        if head == "fused":
            if specific is False:
                return None
            payload["overall"] = summary.get("overall")
            payload["per_class"] = summary.get("per_class")
            payload["strata"] = summary.get("strata")
            payload["scene_raw"] = summary.get("scene_confusion", summary.get("scene_matrices"))
            payload["regions_raw"] = summary.get("regions")
        elif head in ("point_head", "closed_vision"):
            allowed = specific is True or (
                specific is None and parent not in HEADS and declared not in HEADS)
            if not allowed:
                return None
            payload["overall"] = summary.get("overall")
            payload["per_class"] = summary.get("per_class")
            payload["strata"] = summary.get("strata")
            payload["scene_raw"] = summary.get("scene_confusion", summary.get("scene_matrices"))
            payload["regions_raw"] = summary.get("regions")
        else:
            return None
    return payload


def _make_head_data(payload, path, *, head, status, independent=True, evidence="real",
                    note=None):
    """Turn an extracted head payload into matrices + recomputed metrics + strata + regions."""
    if payload is None:
        return None
    reported = _reported_overall(payload.get("overall"))
    per_class_raw = payload.get("per_class")
    if per_class_raw is None and isinstance(payload.get("overall"), Mapping):
        per_class_raw = payload["overall"].get("per_class")
    reported_per_class = _normalise_per_class(per_class_raw)
    matrices, matrix_error = _parse_scene_matrices(payload.get("scene_raw"))
    matrix_complete = _matrices_complete(matrices)
    total = _total_matrix(matrices) if matrices else None
    computed = _scores(total) if total is not None else None
    notes = []
    if note:
        notes.append(note)
    if matrix_error:
        notes.append(matrix_error)
    metrics = None
    metric_source = None
    consistent = None
    if matrix_complete and computed is not None:
        metrics = computed
        metric_source = "recomputed_scene_matrices"
        if reported.get("miou_pct") is not None:
            diffs = [abs(float(computed[key]) - float(reported[key]))
                     for key in ("miou_pct", "macc_pct", "oa_pct")
                     if reported.get(key) is not None]
            consistent = bool(max(diffs or [0.0]) <= 1e-6)
            if not consistent:
                notes.append("reported metrics differ from scene-matrix recomputation "
                             f"(reported mIoU={reported.get('miou_pct')}, recomputed={computed['miou_pct']})")
    elif reported.get("miou_pct") is not None:
        metrics = {
            "miou_pct": reported["miou_pct"], "macc_pct": reported["macc_pct"],
            "oa_pct": reported["oa_pct"], "labelled_points": reported["labelled_points"],
            "classes": CLASSES,
            "per_class": reported_per_class or (computed["per_class"] if computed else {}),
        }
        metric_source = "summary_reported"
        if matrices is not None and not matrix_complete:
            notes.append(f"scene matrices incomplete ({len(matrices)} scenes); metrics from summary")
    elif computed is not None:
        metrics = computed
        metric_source = "recomputed_partial_matrices"
        notes.append(f"scene matrices incomplete ({len(matrices)} scenes); metrics recomputed from partial matrices")
    per_class = {}
    if computed is not None and matrix_complete:
        per_class = computed["per_class"]
    elif reported_per_class:
        per_class = {name: {"iou_pct": entry.get("iou_pct")}
                     for name, entry in reported_per_class.items()}
    elif computed is not None:
        per_class = computed["per_class"]
    strata = _normalise_strata(payload.get("strata"))
    regions, region_error = _parse_regions(payload.get("regions_raw"))
    if region_error:
        notes.append(region_error)
    regions_consistent = _regions_consistent(regions, total) if regions is not None else None
    if regions_consistent is False:
        notes.append("regions(front+other+outside) != full-fused matrix")
    available = metrics is not None or matrices is not None
    return {
        "head": head, "available": bool(available), "status": status,
        "independent": bool(independent), "evidence": evidence,
        "summary_path": str(path) if path is not None else None,
        "matrices": matrices, "matrix_error": matrix_error,
        "matrix_complete": bool(matrix_complete),
        "scene_count": len(matrices) if matrices is not None else None,
        "metrics": metrics, "metric_source": metric_source,
        "metric_consistent": consistent,
        "reported": reported,
        "per_class": per_class,
        "strata": strata,
        "regions": regions, "regions_error": region_error,
        "regions_consistent": regions_consistent,
        "note": "; ".join(item for item in notes if item) or None,
    }


def _pending_head(head, status="pending", note=None, path=None, independent=True,
                  evidence="real"):
    return {
        "head": head, "available": False, "status": status,
        "independent": bool(independent), "evidence": evidence,
        "summary_path": str(path) if path is not None else None,
        "matrices": None, "matrix_error": None, "matrix_complete": False,
        "scene_count": None, "metrics": None, "metric_source": None,
        "metric_consistent": None,
        "reported": {"miou_pct": None, "macc_pct": None, "oa_pct": None, "labelled_points": None},
        "per_class": {}, "strata": {}, "regions": None, "regions_error": None,
        "regions_consistent": None, "note": note,
    }


def _discover_eval_receipt(run_dir, role, condition):
    if run_dir is None:
        return None
    base = Path(run_dir) / "eval" / role / "tta1" / condition
    for candidate in (base / "fused" / "summary.json", base / "summary.json"):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _sibling_head_summary(fused_path, head):
    if fused_path is None:
        return None
    fused_path = Path(fused_path)
    if fused_path.parent.name == "fused":
        candidate = fused_path.parent.parent / head / "summary.json"
        if candidate.is_file():
            return candidate.resolve()
    return None


def _compare_heads(left, right):
    """True if two head views carry the same metrics and matrices; None if not comparable."""
    if left is None or right is None:
        return None
    if left.get("metrics") is None or right.get("metrics") is None:
        return None
    for key in ("miou_pct", "macc_pct", "oa_pct"):
        a, b = _finite_float(left["metrics"].get(key)), _finite_float(right["metrics"].get(key))
        if a is None or b is None or abs(a - b) > 1e-6:
            return False
    lm, rm = left.get("matrices"), right.get("matrices")
    if isinstance(lm, Mapping) and isinstance(rm, Mapping) and lm and rm:
        if set(lm) != set(rm):
            return False
        for token in lm:
            if not np.array_equal(lm[token], rm[token]):
                return False
    return True


def _build_logical_eval(run_spec, role, condition, inputs):
    """Load/resolve one logical evaluation and its three head views."""
    run_id = run_spec["run_id"]
    run_dir = run_spec["run_dir"]
    key = f"{run_id}|{role}|tta1|{condition}"
    entries = inputs["eval_entries"]
    fused_entry = entries.get((run_id, role, 1, condition, "fused"))
    point_entry = entries.get((run_id, role, 1, condition, "point_head"))
    closed_entry = entries.get((run_id, role, 1, condition, "closed_vision"))
    notes = []
    fused_path = None
    fused_status = "pending"
    source = None
    if fused_entry is not None:
        source = fused_entry.get("source")
        declared_status = fused_entry.get("status") or "pending"
        if declared_status in ("pending", "failed"):
            fused_status = declared_status
            notes.append(f"manifest 状态为 {declared_status}，不视为完成")
        else:
            path = fused_entry.get("path")
            if path is None or not Path(path).is_file():
                discovered = _discover_eval_receipt(run_dir, role, condition)
                if discovered is not None:
                    path = discovered
                    notes.append("manifest 路径缺失，使用 run_root 发现的 receipt")
                else:
                    fused_status = "missing"
                    fused_path = Path(path) if path is not None else None
                    notes.append("manifest 声明完成但 receipt 缺失")
            if fused_status not in ("missing",):
                fused_path = Path(path).resolve()
                fused_status = "reused" if (
                    declared_status == "reused" or source == "e02_reused") else "completed"
    else:
        discovered = _discover_eval_receipt(run_dir, role, condition)
        if discovered is not None:
            fused_path = discovered
            fused_status = "completed"
            source = "gsrc"
        else:
            fused_status = "pending"

    record = {
        "key": key, "manifest_key": fused_entry.get("key") if fused_entry else None,
        "run_id": run_id, "variant": run_spec["variant"], "seed_name": run_spec["seed_name"],
        "role": role, "tta": 1, "condition": condition, "status": fused_status,
        "source": source, "fused_path": str(fused_path) if fused_path is not None else None,
        "point_path": None, "closed_path": None,
        "weight_hash": (fused_entry or {}).get("weight_hash"),
        "protocol_hash": (fused_entry or {}).get("protocol_hash"),
        "evidence_run_id": None, "protocol_id": None,
        "frames": None, "test_aug_count": None, "scenes_reported": None,
        "timing": None, "peak_gpu_bytes": None, "transitions": None, "changes": None,
        "hard_checks": None, "comparison": None,
        "fused": None, "point_head": None, "closed_vision": None,
        "closed_receipt_present": False, "closed_matches_point": None,
        "closed_verification": "unavailable",
        "notes": notes,
    }
    summary = None
    if fused_path is not None and fused_status in ("completed", "reused"):
        try:
            summary = _read_json_file(fused_path)
            if not isinstance(summary, dict):
                raise ValueError("summary 不是 JSON 对象")
        except Exception as error:
            summary = None
            notes.append(f"fused summary 不可读：{type(error).__name__}: {error}")
            record["status"] = "missing"
            fused_status = "missing"
    if summary is not None:
        record["status"] = fused_status
        record["evidence_run_id"] = _str_or_none(summary.get("run_id"))
        record["protocol_id"] = _str_or_none(summary.get("protocol_id"))
        record["frames"] = _int_or_none(summary.get("frames"))
        record["test_aug_count"] = _int_or_none(summary.get("test_aug_count"))
        record["scenes_reported"] = _int_or_none(summary.get("scenes"))
        record["timing"] = summary.get("timing") if isinstance(summary.get("timing"), Mapping) else None
        record["peak_gpu_bytes"] = _int_or_none(summary.get("peak_gpu_bytes"))
        v3_weight = summary.get("v3_weight") if isinstance(summary.get("v3_weight"), Mapping) else {}
        if record["weight_hash"] is None:
            record["weight_hash"] = _str_or_none(v3_weight.get("weight_hash"))
        if record["protocol_hash"] is None:
            record["protocol_hash"] = _str_or_none(v3_weight.get("protocol_hash"))
        comparison = summary.get("comparison") if isinstance(summary.get("comparison"), Mapping) else {}
        record["comparison"] = comparison or None
        record["transitions"] = comparison.get("transitions") if isinstance(
            comparison.get("transitions"), Mapping) else None
        record["changes"] = comparison.get("changes") if isinstance(
            comparison.get("changes"), Mapping) else None
        record["hard_checks"] = comparison.get("hard_checks") if isinstance(
            comparison.get("hard_checks"), Mapping) else None
        payload = _extract_head_payload(summary, "fused", fused_path)
        fused_head = _make_head_data(payload, fused_path, head="fused", status=fused_status,
                                     independent=True, evidence="same_forward_fused_matrices")
        if fused_head is None or not fused_head["available"]:
            notes.append("fused receipt 存在但缺少 fused 指标/矩阵")
            fused_head = _pending_head("fused", status="pending",
                                       note="receipt lacks fused metrics/matrices",
                                       path=fused_path)
            record["status"] = "pending"
            fused_status = "pending"
        record["fused"] = fused_head

    # ---- point_head: prefer real outputs.point_head + scene_confusion_point_head from fused summary
    derived_point = None
    if summary is not None:
        derived_payload = _extract_head_payload(summary, "point_head", fused_path)
        if derived_payload is not None:
            derived_point = _make_head_data(
                derived_payload, fused_path, head="point_head", status=fused_status,
                independent=True, evidence="same_forward_point_head_matrices")
    point_path = None
    point_declared_status = None
    point_source = None
    if point_entry is not None:
        point_source = point_entry.get("source")
        point_declared_status = point_entry.get("status") or "pending"
        if point_declared_status not in ("pending", "failed"):
            candidate = point_entry.get("path")
            if candidate is not None and Path(candidate).is_file():
                point_path = Path(candidate).resolve()
            elif _sibling_head_summary(fused_path, "point_head") is not None:
                point_path = _sibling_head_summary(fused_path, "point_head")
            else:
                notes.append("manifest 声明 point_head 完成但 receipt 缺失")
    else:
        point_path = _sibling_head_summary(fused_path, "point_head")
    receipt_point = None
    if point_path is not None and point_declared_status not in ("pending", "failed"):
        try:
            point_summary = _read_json_file(point_path)
            if isinstance(point_summary, dict):
                point_payload = _extract_head_payload(point_summary, "point_head", point_path)
                if point_payload is not None:
                    p_status = "reused" if (point_declared_status == "reused"
                                            or point_source == "e02_reused"
                                            or fused_status == "reused") else "completed"
                    receipt_point = _make_head_data(
                        point_payload, point_path, head="point_head", status=p_status,
                        independent=True, evidence="same_forward_point_head_matrices")
        except Exception as error:
            notes.append(f"point_head summary 不可读：{type(error).__name__}: {error}")
    if point_entry is not None and point_declared_status in ("pending", "failed"):
        point_head = _pending_head("point_head", status=point_declared_status,
                                   note="manifest 声明该头未完成", path=point_entry.get("path"))
    elif derived_point is not None and derived_point["available"]:
        point_head = derived_point
        if receipt_point is not None and not _compare_heads(derived_point, receipt_point):
            notes.append("point_head receipt 与 fused summary 内的 point_head 字段不一致")
        if receipt_point is not None and receipt_point["available"]:
            point_head["summary_path"] = str(point_path)
    elif receipt_point is not None and receipt_point["available"]:
        point_head = receipt_point
    else:
        point_head = _pending_head("point_head", status="pending",
                                   note="receipt 缺少 point_head 矩阵/指标",
                                   path=point_entry.get("path") if point_entry else None)
    record["point_path"] = str(point_path) if point_path is not None else None
    record["point_head"] = point_head

    # ---- closed_vision: ALWAYS mirror point_head; own receipt is only verification, never independent
    closed_path = None
    if closed_entry is not None and closed_entry.get("status") not in ("pending", "failed"):
        candidate = closed_entry.get("path")
        if candidate is not None and Path(candidate).is_file():
            closed_path = Path(candidate).resolve()
    if closed_path is None:
        closed_path = _sibling_head_summary(fused_path, "closed_vision")
    record["closed_path"] = str(closed_path) if closed_path is not None else None
    receipt_closed = None
    if closed_path is not None:
        record["closed_receipt_present"] = True
        try:
            closed_summary = _read_json_file(closed_path)
            if isinstance(closed_summary, dict):
                closed_payload = _extract_head_payload(closed_summary, "closed_vision", closed_path)
                if closed_payload is not None:
                    receipt_closed = _make_head_data(
                        closed_payload, closed_path, head="closed_vision", status="completed",
                        independent=False, evidence="copy_of_point_head_not_independent")
        except Exception as error:
            notes.append(f"closed_vision summary 不可读：{type(error).__name__}: {error}")
    if point_head is not None and point_head["available"]:
        closed_head = copy.copy(point_head)
        closed_head.update({
            "head": "closed_vision", "independent": False,
            "evidence": "copy_of_point_head_not_independent",
            "status": point_head["status"],
            "summary_path": str(closed_path) if closed_path is not None else point_head["summary_path"],
            "note": "closed_vision == point_head by construction (m=0); copy, not independent evidence",
        })
        record["closed_vision"] = closed_head
        record["closed_matches_point"] = _compare_heads(receipt_closed, point_head) \
            if receipt_closed is not None else None
        if receipt_closed is None:
            record["closed_verification"] = "mirrored_no_receipt"
        elif record["closed_matches_point"] is True:
            record["closed_verification"] = "receipt_equal"
        elif record["closed_matches_point"] is False:
            record["closed_verification"] = "receipt_mismatch"
            notes.append("closed_vision receipt 与 point_head 不一致；按设计 closed_vision 视为 point_head 副本")
        else:
            record["closed_verification"] = "mirrored_uncomparable"
    else:
        record["closed_vision"] = _pending_head(
            "closed_vision", status=point_head["status"] if point_head else "pending",
            note="point_head 不可用，closed_vision 副本也不可用", independent=False,
            evidence="copy_of_point_head_not_independent")
        record["closed_verification"] = "unavailable"

    # Integrity warnings (do not fabricate values).
    if record["frames"] is not None and record["frames"] != EXPECTED_FRAMES:
        notes.append(f"frames={record['frames']} != 协议 {EXPECTED_FRAMES}")
    if record["test_aug_count"] is not None and record["test_aug_count"] != GSRC.GSRC_TTA:
        notes.append(f"test_aug_count={record['test_aug_count']} != TTA1")
    if record["scenes_reported"] is not None and record["scenes_reported"] != EXPECTED_SCENES:
        notes.append(f"summary.scenes={record['scenes_reported']} != {EXPECTED_SCENES}")
    if record["status"] == "reused":
        notes.append("reused E02 baseline receipt; evidence_run_id="
                     f"{record['evidence_run_id']}")
    return record


def load_eval_receipts(inputs):
    """Return the 124 logical evaluation records in protocol order."""
    records = []
    for run_id, role, condition in GSRC.all_eval_keys():
        records.append(_build_logical_eval(inputs["runs"][run_id], role, condition, inputs))
    return records


# --------------------------------------------------------------------------- table: runs.csv
JUDGMENT_CATEGORY = {}
for _condition in ALL_CONDITIONS:
    if _condition == "clean":
        JUDGMENT_CATEGORY[_condition] = "normal_accuracy"
    elif _condition in ("only_front", "none"):
        JUDGMENT_CATEGORY[_condition] = "missing_image_safety"
    else:
        JUDGMENT_CATEGORY[_condition] = "robustness"


def _condition_tier(condition):
    return "standard" if condition in STANDARD_CONDITIONS else "stress"


def _abs_weight_path(value, run_dir):
    if value is None:
        return None
    path = Path(str(value))
    if not path.is_absolute() and run_dir is not None:
        path = Path(run_dir) / path
    return str(path)


def _expected_fused_count(run_id):
    return (len(STANDARD_CONDITIONS) * 2
            + (len(STRESS_CONDITIONS) if run_id in STRESS_RUNS else 0))


def _sum_epochs_csv(epoch_rows):
    train_values = [_maybe_float(row.get("train_seconds")) for row in epoch_rows]
    val_values = [_maybe_float(row.get("val_seconds")) for row in epoch_rows]
    train = [value for value in train_values if value is not None]
    val = [value for value in val_values if value is not None]
    return (float(sum(train)) if train else None, float(sum(val)) if val else None,
            len(train), len(val))


def build_runs_table(inputs, evals):
    """One row per protocol run (10 rows) with training receipt fields and eval coverage."""
    by_run = {}
    for record in evals:
        by_run.setdefault(record["run_id"], []).append(record)
    rows = []
    for run_id, spec in inputs["runs"].items():
        raw_run = spec.get("manifest_run") or {}
        training = raw_run.get("training") if isinstance(raw_run.get("training"), Mapping) else {}
        run_dir = Path(spec["run_dir"])
        notes = []
        manifest_status_raw = training.get("status")
        manifest_status = _normalize_manifest_status(manifest_status_raw) \
            if manifest_status_raw is not None else None
        completion = None
        completion_path = None
        if training.get("completion_path") is not None:
            completion_path = _resolve_path(
                training.get("completion_path"), [inputs["manifest_dir"], inputs["run_root"]])
        else:
            completion_path = run_dir / "completion.json"
        if completion_path is not None and Path(completion_path).is_file():
            try:
                completion = _read_json_file(completion_path)
                if not isinstance(completion, dict):
                    completion = None
                    notes.append("completion.json 不是 JSON 对象")
            except Exception as error:
                notes.append(f"completion.json 不可读：{type(error).__name__}: {error}")
        summary = None
        summary_path = run_dir / "summary.json"
        if summary_path.is_file():
            try:
                loaded = _read_json_file(summary_path)
                summary = loaded if isinstance(loaded, dict) else None
            except Exception as error:
                notes.append(f"summary.json 不可读：{type(error).__name__}: {error}")
        completion_status = _normalize_manifest_status(completion.get("status")) \
            if completion is not None and completion.get("status") is not None else None
        if manifest_status is not None:
            training_status = manifest_status
            if manifest_status in ("completed", "completed_short_run", "reused") \
                    and completion is None:
                notes.append("manifest 声明训练完成但 completion receipt 缺失")
            if manifest_status == "pending" and completion_status in (
                    "completed", "completed_short_run", "reused"):
                notes.append("manifest 状态为 pending，但存在 completion；按 pending 处理，不视为完成")
        elif completion_status is not None:
            training_status = completion_status
        else:
            training_status = "pending"
            if summary is not None and summary.get("training_status") is not None:
                notes.append("仅见 summary.json，无 completion receipt；不视为训练完成")
        complete = training_status in ("completed", "completed_short_run", "reused")
        epoch_header, epoch_rows, epoch_errors, epoch_present = _read_csv_table(
            run_dir / "epochs.csv")
        if epoch_present:
            epoch_rows = [row for row in epoch_rows if row.get("__bad__") is None]
        train_seconds_sum, val_seconds_sum, n_train_sec, n_val_sec = _sum_epochs_csv(epoch_rows)
        best_epoch = best_val = last_epoch = attempts = updates = amp_skipped = None
        full_protocol = None
        best_hash = last_hash = None
        best_weight = last_weight = None
        if complete:
            comp = completion or {}
            roles = comp.get("roles") if isinstance(comp.get("roles"), Mapping) else {}
            best_role = roles.get("best") if isinstance(roles.get("best"), Mapping) else {}
            last_role = roles.get("last") if isinstance(roles.get("last"), Mapping) else {}
            weights = training.get("weights") if isinstance(training.get("weights"), Mapping) else {}
            w_best = weights.get("best") if isinstance(weights.get("best"), Mapping) else {}
            w_last = weights.get("last") if isinstance(weights.get("last"), Mapping) else {}
            best_epoch = _first_not_none(
                _int_or_none(training.get("best_epoch")), _int_or_none(comp.get("best_epoch")),
                _int_or_none(best_role.get("epoch")),
                _int_or_none((comp.get("best_validation") or {}).get("epoch"))
                if isinstance(comp.get("best_validation"), Mapping) else None)
            best_validation = comp.get("best_validation") \
                if isinstance(comp.get("best_validation"), Mapping) else {}
            role_validation = best_role.get("validation") \
                if isinstance(best_role.get("validation"), Mapping) else {}
            best_val = _first_not_none(
                _finite_float(training.get("best_miou_pct")),
                _finite_float(best_validation.get("miou_pct")),
                _finite_float(role_validation.get("miou_pct")))
            last_epoch = _first_not_none(
                _int_or_none(training.get("last_epoch")), _int_or_none(comp.get("last_epoch")),
                _int_or_none(last_role.get("epoch")))
            attempts = _first_not_none(_int_or_none(training.get("attempts")),
                                       _int_or_none(comp.get("attempts")))
            updates = _first_not_none(_int_or_none(training.get("updates")),
                                      _int_or_none(comp.get("updates")))
            amp_skipped = _first_not_none(_int_or_none(training.get("amp_skipped")),
                                          (attempts - updates)
                                          if attempts is not None and updates is not None else None)
            full_protocol = _first_not_none(
                training.get("full_protocol") if isinstance(training.get("full_protocol"), bool)
                else None,
                comp.get("full_protocol") if isinstance(comp.get("full_protocol"), bool) else None)
            if full_protocol is None and training_status == "completed":
                full_protocol = True
            if full_protocol is None and training_status == "completed_short_run":
                full_protocol = False
            best_hash = _first_not_none(_str_or_none(training.get("best_weight_hash")),
                                        _str_or_none(w_best.get("hash")),
                                        _str_or_none(comp.get("best_weight_hash")),
                                        _str_or_none(best_role.get("weight_hash")))
            last_hash = _first_not_none(_str_or_none(training.get("last_weight_hash")),
                                        _str_or_none(w_last.get("hash")),
                                        _str_or_none(comp.get("last_weight_hash")),
                                        _str_or_none(last_role.get("weight_hash")))
            best_weight = _first_not_none(
                _str_or_none(w_best.get("path")), _str_or_none(training.get("best_weight_path")),
                _str_or_none(comp.get("best_weight")), _str_or_none(best_role.get("file")))
            last_weight = _first_not_none(
                _str_or_none(w_last.get("path")), _str_or_none(training.get("last_weight_path")),
                _str_or_none(comp.get("last_weight")), _str_or_none(last_role.get("file")))
            best_weight = _abs_weight_path(best_weight, run_dir)
            last_weight = _abs_weight_path(last_weight, run_dir)
            if best_epoch is None and epoch_rows:
                best_epochs = [_maybe_int(row.get("best_epoch")) for row in epoch_rows]
                best_epochs = [value for value in best_epochs if value is not None]
                best_epoch = max(best_epochs) if best_epochs else None
                notes.append("best_epoch 从 epochs.csv 回填")
            if best_val is None and best_epoch is not None and epoch_rows:
                for row in epoch_rows:
                    if _maybe_int(row.get("epoch")) == best_epoch:
                        candidate = _maybe_float(row.get("val_miou"))
                        if candidate is not None:
                            best_val = candidate
                            notes.append("best_val_miou 从 epochs.csv 该轮 val_miou 回填")
                        break
        wall_seconds = _finite_float(training.get("wall_seconds")) if complete else None
        if complete and wall_seconds is None and summary is not None:
            wall_seconds = _finite_float(summary.get("wall_seconds"))
        receipts = by_run.get(run_id, [])
        available = [item for item in receipts if item["status"] in ("completed", "reused")]
        standard_available = [item for item in available if item["condition"] in STANDARD_CONDITIONS]
        stress_available = [item for item in available if item["condition"] in STRESS_CONDITIONS]
        new_completed = [item for item in available if item["status"] == "completed"]
        reused = [item for item in available if item["status"] == "reused"]
        rows.append({
            "run_id": run_id, "variant": spec["variant"], "model": spec["model"],
            "seed_name": spec["seed_name"], "seed": spec["seed"],
            "role": spec["role"], "tier": spec["tier"], "j_training": spec["j_training"],
            "training_status": training_status, "full_protocol": full_protocol,
            "best_epoch": best_epoch, "best_val_miou": best_val, "last_epoch": last_epoch,
            "attempts": attempts, "updates": updates, "amp_skipped": amp_skipped,
            "wall_seconds": wall_seconds, "train_seconds": train_seconds_sum,
            "val_seconds": val_seconds_sum,
            "train_seconds_epochs": n_train_sec, "val_seconds_epochs": n_val_sec,
            "best_weight_hash": best_hash, "last_weight_hash": last_hash,
            "best_weight_path": best_weight, "last_weight_path": last_weight,
            "completion_path": str(completion_path) if completion is not None else (
                str(completion_path) if training.get("completion_path") is not None else None),
            "completion_receipt_present": bool(completion is not None),
            "run_dir": str(run_dir), "run_dir_exists": bool(run_dir.is_dir()),
            "eval_fused_completed": len(available),
            "eval_fused_expected": _expected_fused_count(run_id),
            "eval_fused_new_completed": len(new_completed),
            "eval_fused_reused": len(reused),
            "eval_fused_pending": len(receipts) - len(available),
            "eval_standard_completed": len(standard_available),
            "eval_standard_expected": len(STANDARD_CONDITIONS) * 2,
            "eval_stress_completed": len(stress_available),
            "eval_stress_expected": len(STRESS_CONDITIONS) if run_id in STRESS_RUNS else 0,
            "eval_fused_coverage": f"{len(available)}/{_expected_fused_count(run_id)}",
            "baseline_resolution": (
                "reused_e02:" + ",".join(sorted({str(item['evidence_run_id']) for item in reused}))
                if reused else ("e02_reused" if any(
                    (inputs["eval_entries"].get((run_id, role, 1, cond, "fused")) or {}).get("source")
                    == "e02_reused" for role in ("last", "best") for cond in ALL_CONDITIONS)
                    else "gsrc_direct")),
            "note": "; ".join(notes) or None,
        })
    return rows


def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


# --------------------------------------------------------------------------- tables: eval_matrix / eval_heads
EVAL_MATRIX_COLUMNS = [
    "key", "run_id", "variant", "seed_name", "role", "tta", "condition",
    "condition_tier", "judgment_category", "status", "source",
    "evidence_run_id", "protocol_id", "frames", "scenes_reported",
    "weight_hash", "protocol_hash",
    "fused_status", "fused_miou", "fused_macc", "fused_oa", "fused_labelled_points",
    "fused_metric_source", "fused_metric_consistent", "fused_matrix_complete",
    "fused_summary_path",
    "point_head_status", "point_head_miou", "point_head_macc", "point_head_oa",
    "point_head_labelled_points", "point_head_metric_source",
    "point_head_metric_consistent", "point_head_matrix_complete",
    "point_head_summary_path",
    "closed_vision_status", "closed_vision_miou", "closed_vision_macc",
    "closed_vision_oa", "closed_vision_equals_point_head",
    "closed_vision_independent", "closed_vision_evidence",
    "closed_vision_summary_path", "closed_receipt_present", "closed_matches_point",
    "fused_minus_point_miou_pp", "reported_fused_minus_point_miou_pp", "note",
]

EVAL_HEADS_COLUMNS = [
    "key", "run_id", "variant", "seed_name", "role", "tta", "condition",
    "condition_tier", "judgment_category", "head", "status", "source", "independent",
    "evidence_kind", "miou", "macc", "oa", "labelled_points", "metric_source",
    "metric_consistent", "matrix_complete", "evidence_run_id", "frames", "scenes",
    "summary_path", "weight_hash", "protocol_hash", "equals_point_head", "note",
]


def _head_metric(head, key):
    if head is None or head.get("metrics") is None:
        return None
    return _finite_float(head["metrics"].get(key))


def build_eval_tables(evals):
    matrix_rows, head_rows = [], []
    for record in evals:
        fused = record.get("fused")
        point = record.get("point_head")
        closed = record.get("closed_vision")
        fused_ok = bool(fused and fused["available"])
        point_ok = bool(point and point["available"])
        overall_status = record["status"]
        fused_miou = _head_metric(fused, "miou_pct")
        point_miou = _head_metric(point, "miou_pct")
        matrix_rows.append({
            "key": record["key"], "run_id": record["run_id"],
            "variant": record["variant"], "seed_name": record["seed_name"],
            "role": record["role"], "tta": record["tta"], "condition": record["condition"],
            "condition_tier": _condition_tier(record["condition"]),
            "judgment_category": JUDGMENT_CATEGORY[record["condition"]],
            "status": overall_status, "source": record["source"],
            "evidence_run_id": record["evidence_run_id"],
            "protocol_id": record["protocol_id"], "frames": record["frames"],
            "scenes_reported": record["scenes_reported"],
            "weight_hash": record["weight_hash"], "protocol_hash": record["protocol_hash"],
            "fused_status": fused["status"] if fused else "pending",
            "fused_miou": fused_miou,
            "fused_macc": _head_metric(fused, "macc_pct"),
            "fused_oa": _head_metric(fused, "oa_pct"),
            "fused_labelled_points": _head_metric(fused, "labelled_points"),
            "fused_metric_source": fused["metric_source"] if fused else None,
            "fused_metric_consistent": fused["metric_consistent"] if fused else None,
            "fused_matrix_complete": fused["matrix_complete"] if fused else False,
            "fused_summary_path": record["fused_path"],
            "point_head_status": point["status"] if point else "pending",
            "point_head_miou": point_miou,
            "point_head_macc": _head_metric(point, "macc_pct"),
            "point_head_oa": _head_metric(point, "oa_pct"),
            "point_head_labelled_points": _head_metric(point, "labelled_points"),
            "point_head_metric_source": point["metric_source"] if point else None,
            "point_head_metric_consistent": point["metric_consistent"] if point else None,
            "point_head_matrix_complete": point["matrix_complete"] if point else False,
            "point_head_summary_path": point["summary_path"] if point else None,
            "closed_vision_status": closed["status"] if closed else "pending",
            "closed_vision_miou": _head_metric(closed, "miou_pct"),
            "closed_vision_macc": _head_metric(closed, "macc_pct"),
            "closed_vision_oa": _head_metric(closed, "oa_pct"),
            "closed_vision_equals_point_head": (
                bool(point_ok and closed is not None and closed["available"]
                     and point_miou is not None
                     and _head_metric(closed, "miou_pct") == point_miou)
                if point_ok else None),
            "closed_vision_independent": False,
            "closed_vision_evidence": "copy_of_point_head_not_independent",
            "closed_vision_summary_path": closed["summary_path"] if closed else None,
            "closed_receipt_present": record["closed_receipt_present"],
            "closed_matches_point": record["closed_matches_point"],
            "fused_minus_point_miou_pp": (
                fused_miou - point_miou
                if fused_miou is not None and point_miou is not None else None),
            "reported_fused_minus_point_miou_pp": (
                _finite_float(record["comparison"].get("fused_minus_point_miou_pct"))
                if isinstance(record.get("comparison"), Mapping) else None),
            "note": "; ".join(record["notes"]) or None,
        })
        for head_name in HEADS:
            head = record.get(head_name)
            if head is None:
                head = _pending_head(head_name)
            is_closed = head_name == "closed_vision"
            if is_closed:
                exists = bool(closed and closed["available"])
                hstatus = closed["status"] if exists else (closed["status"] if closed else "pending")
            else:
                exists = bool(head["available"])
                hstatus = head["status"]
            head_rows.append({
                "key": record["key"], "run_id": record["run_id"],
                "variant": record["variant"], "seed_name": record["seed_name"],
                "role": record["role"], "tta": record["tta"], "condition": record["condition"],
                "condition_tier": _condition_tier(record["condition"]),
                "judgment_category": JUDGMENT_CATEGORY[record["condition"]],
                "head": head_name, "status": hstatus,
                "source": record["source"] if exists else None,
                "independent": False if is_closed else True,
                "evidence_kind": head["evidence"],
                "miou": _head_metric(head, "miou_pct") if exists else None,
                "macc": _head_metric(head, "macc_pct") if exists else None,
                "oa": _head_metric(head, "oa_pct") if exists else None,
                "labelled_points": _head_metric(head, "labelled_points") if exists else None,
                "metric_source": head["metric_source"] if exists else None,
                "metric_consistent": head["metric_consistent"] if exists else None,
                "matrix_complete": head["matrix_complete"] if exists else False,
                "evidence_run_id": record["evidence_run_id"],
                "frames": record["frames"], "scenes": head["scene_count"] if exists else None,
                "summary_path": head["summary_path"],
                "weight_hash": record["weight_hash"],
                "protocol_hash": record["protocol_hash"],
                "equals_point_head": True if is_closed and exists else None,
                "note": head.get("note") if exists else (head.get("note") or "未完成/未执行"),
            })
    return matrix_rows, head_rows


# --------------------------------------------------------------------------- tables: research_effects / class_effects
RESEARCH_COMPARISONS = (
    {"comparison": "F9_vs_B0", "candidate_variant": "F9", "reference_variant": "B0",
     "seed_name": "s1", "candidate": "F9", "reference": "B0"},
    {"comparison": "F9_vs_B0", "candidate_variant": "F9", "reference_variant": "B0",
     "seed_name": "s2", "candidate": "F9", "reference": "B0"},
    {"comparison": "D5_vs_B0", "candidate_variant": "D5", "reference_variant": "B0",
     "seed_name": "s1", "candidate": "D5", "reference": "B0"},
    {"comparison": "D5_vs_B0", "candidate_variant": "D5", "reference_variant": "B0",
     "seed_name": "s2", "candidate": "D5", "reference": "B0"},
    {"comparison": "D5_vs_F9", "candidate_variant": "D5", "reference_variant": "F9",
     "seed_name": "s1", "candidate": "D5", "reference": "F9"},
    {"comparison": "D5_vs_F9", "candidate_variant": "D5", "reference_variant": "F9",
     "seed_name": "s2", "candidate": "D5", "reference": "F9"},
    {"comparison": "F5_vs_B0", "candidate_variant": "F5", "reference_variant": "B0",
     "seed_name": "s1", "candidate": "F5", "reference": "B0"},
    {"comparison": "D5MidKey_vs_D5", "candidate_variant": "D5-MidKey",
     "reference_variant": "D5", "seed_name": "s1", "candidate": "D5-MidKey",
     "reference": "D5"},
    {"comparison": "B0J_vs_B0", "candidate_variant": "B0-J", "reference_variant": "B0",
     "seed_name": "s1", "candidate": "B0-J", "reference": "B0"},
    {"comparison": "D5J_vs_D5", "candidate_variant": "D5-J", "reference_variant": "D5",
     "seed_name": "s1", "candidate": "D5-J", "reference": "D5"},
    {"comparison": "D5J_vs_B0J", "candidate_variant": "D5-J", "reference_variant": "B0-J",
     "seed_name": "s1", "candidate": "D5-J", "reference": "B0-J"},
)

EFFECT_COLUMNS = [
    "comparison", "candidate", "reference", "candidate_run", "reference_run",
    "candidate_variant", "reference_variant", "seed_name", "role", "condition",
    "condition_tier", "judgment_category", "status",
    "candidate_miou", "reference_miou", "delta_pp", "boot_mean", "ci_low", "ci_high",
    "ci_contains_zero", "loo_min_delta_pp", "worst_scene",
    "blocks_positive", "blocks_total", "n_scenes", "n_bootstrap",
    "bootstrap_seed", "block_shuffle_seed", "candidate_receipt_status",
    "reference_receipt_status", "note",
]

CLASS_EFFECT_COLUMNS = [
    "comparison", "candidate", "reference", "candidate_run", "reference_run",
    "seed_name", "role", "condition", "condition_tier", "judgment_category",
    "class_index", "class_name", "is_focus_class", "candidate_iou", "reference_iou",
    "delta_pp", "candidate_support", "reference_support", "status", "note",
]


def _comparison_specs():
    for item in RESEARCH_COMPARISONS:
        seed_name = item["seed_name"]
        candidate_run = f"GSRC-{item['candidate_variant']}-{seed_name}"
        reference_run = f"GSRC-{item['reference_variant']}-{seed_name}"
        for role in ("last", "best"):
            conditions = list(STANDARD_CONDITIONS)
            if role == "last" and seed_name == "s1" \
                    and candidate_run in STRESS_RUNS and reference_run in STRESS_RUNS:
                conditions += list(STRESS_CONDITIONS)
            for condition in conditions:
                yield {
                    **item, "candidate_run": candidate_run, "reference_run": reference_run,
                    "role": role, "condition": condition,
                }


def _effect_state(candidate_eval, reference_eval):
    """Return (status, candidate_fused, reference_fused, note) for a comparison."""
    c_fused = candidate_eval.get("fused") if candidate_eval is not None else None
    r_fused = reference_eval.get("fused") if reference_eval is not None else None
    c_ok = bool(c_fused and c_fused.get("available"))
    r_ok = bool(r_fused and r_fused.get("available"))
    if not c_ok and not r_ok:
        return "pending", c_fused, r_fused, "candidate 与 reference 均无可用 receipt"
    if not c_ok:
        return "pending", c_fused, r_fused, "candidate 无可用 receipt（pending）"
    if not r_ok:
        return "pending", c_fused, r_fused, "reference 无可用 receipt（pending）"
    c_complete = bool(c_fused.get("matrix_complete"))
    r_complete = bool(r_fused.get("matrix_complete"))
    if not (c_complete and r_complete):
        return "partial", c_fused, r_fused, (
            f"场景矩阵不完整/缺失（candidate {c_fused.get('scene_count')}，"
            f"reference {r_fused.get('scene_count')}；需要 150 个唯一场景）")
    c_mats, r_mats = c_fused.get("matrices"), r_fused.get("matrices")
    if set(c_mats) != set(r_mats):
        return "partial", c_fused, r_fused, (
            f"候选/参照场景 token 集合不一致（仅一侧 {len(set(c_mats) - set(r_mats))}，"
            f"仅另一侧 {len(set(r_mats) - set(c_mats))}）")
    return "completed", c_fused, r_fused, None


def build_effects_tables(evals):
    by_key = {(item["run_id"], item["role"], item["condition"]): item for item in evals}
    effect_rows, class_rows = [], []
    for spec in _comparison_specs():
        candidate_eval = by_key.get((spec["candidate_run"], spec["role"], spec["condition"]))
        reference_eval = by_key.get((spec["reference_run"], spec["role"], spec["condition"]))
        state, c_fused, r_fused, note = _effect_state(candidate_eval, reference_eval)
        base = {
            "comparison": spec["comparison"], "candidate": spec["candidate"],
            "reference": spec["reference"], "candidate_run": spec["candidate_run"],
            "reference_run": spec["reference_run"],
            "candidate_variant": spec["candidate_variant"],
            "reference_variant": spec["reference_variant"],
            "seed_name": spec["seed_name"], "role": spec["role"],
            "condition": spec["condition"], "condition_tier": _condition_tier(spec["condition"]),
            "judgment_category": JUDGMENT_CATEGORY[spec["condition"]],
            "candidate_receipt_status": candidate_eval["status"] if candidate_eval else None,
            "reference_receipt_status": reference_eval["status"] if reference_eval else None,
        }
        row = {**base, "status": state, "candidate_miou": None, "reference_miou": None,
               "delta_pp": None, "boot_mean": None, "ci_low": None, "ci_high": None,
               "ci_contains_zero": None, "loo_min_delta_pp": None, "worst_scene": None,
               "blocks_positive": None, "blocks_total": None,
               "n_scenes": EXPECTED_SCENES if state == "completed" else None,
               "n_bootstrap": BOOTSTRAP_REPEATS if state == "completed" else None,
               "bootstrap_seed": BOOTSTRAP_SEED, "block_shuffle_seed": BLOCK_SHUFFLE_SEED,
               "note": note}
        candidate_iou = reference_iou = None
        if state == "completed":
            try:
                effect = paired_scene_effect(c_fused["matrices"], r_fused["matrices"])
                candidate_iou = _scores(_total_matrix(c_fused["matrices"]))
                reference_iou = _scores(_total_matrix(r_fused["matrices"]))
                row.update({
                    "candidate_miou": effect["candidate_miou"],
                    "reference_miou": effect["reference_miou"],
                    "delta_pp": effect["delta_pp"], "boot_mean": effect["boot_mean"],
                    "ci_low": effect["ci_low"], "ci_high": effect["ci_high"],
                    "ci_contains_zero": effect["ci_contains_zero"],
                    "loo_min_delta_pp": effect["loo_min_delta_pp"],
                    "worst_scene": effect["worst_scene"],
                    "blocks_positive": effect["blocks_positive"],
                    "blocks_total": effect["blocks_total"],
                    "n_scenes": effect["n_scenes"], "n_bootstrap": effect["n_bootstrap"],
                    "note": ("bootstrap=paired scene resampling (exploratory scene interval, "
                             "not multi-seed significance); blocks=sorted tokens, fresh PCG64("
                             f"{BLOCK_SHUFFLE_SEED}), 5x30"),
                })
            except Exception as error:
                row["status"] = "partial"
                row["note"] = f"effect 计算失败：{type(error).__name__}: {error}"
                row["n_scenes"] = None
                row["n_bootstrap"] = None
                candidate_iou = reference_iou = None
        effect_rows.append(row)

        for class_index, class_name in enumerate(CLASS_NAMES):
            candidate_value = reference_value = delta_value = None
            c_support = r_support = None
            if candidate_iou is not None and reference_iou is not None:
                c_entry = candidate_iou["per_class"][class_name]
                r_entry = reference_iou["per_class"][class_name]
                c_support, r_support = c_entry["support"], r_entry["support"]
                candidate_value = c_entry["iou_pct"]
                reference_value = r_entry["iou_pct"]
                # Empty-union IoU is null in record.scores but counts as 0 in mIoU;
                # the per-class delta follows the same zero convention.
                delta_value = float(candidate_value if candidate_value is not None else 0.0) \
                    - float(reference_value if reference_value is not None else 0.0)
            class_rows.append({
                **{key: base[key] for key in (
                    "comparison", "candidate", "reference", "candidate_run", "reference_run",
                    "seed_name", "role", "condition", "condition_tier", "judgment_category")},
                "class_index": class_index, "class_name": class_name,
                "is_focus_class": class_name in FOCUS_CLASSES,
                "candidate_iou": candidate_value, "reference_iou": reference_value,
                "delta_pp": delta_value,
                "candidate_support": c_support, "reference_support": r_support,
                "status": row["status"],
                "note": ("delta_pp=candidate-reference; empty-union IoU(null) treated as 0 "
                         "for the delta" if class_name in CLASS_NAMES else None),
            })
    return effect_rows, class_rows


# --------------------------------------------------------------------------- tables: regions / strata / special scenes
REGION_COLUMNS = [
    "run_id", "variant", "seed_name", "role", "tta", "condition", "condition_tier",
    "judgment_category", "head", "region", "miou", "labelled_points",
    "delta_vs_B0_pp", "reference_run", "reference_miou", "regions_consistent",
    "status", "delta_status", "note",
]

STRATA_COLUMNS = [
    "run_id", "variant", "seed_name", "role", "tta", "condition", "condition_tier",
    "judgment_category", "head", "stratum", "miou", "delta_vs_B0_pp",
    "reference_run", "reference_miou", "status", "delta_status", "note",
]

SPECIAL_SCENE_COLUMNS = [
    "scene_token", "scene_index", "run_id", "variant", "seed_name", "role", "tta",
    "condition", "condition_tier", "judgment_category", "head", "status",
    "scene_miou_fused", "scene_miou_point_head", "fused_minus_point_scene_miou_pp",
    "delta_vs_B0_pp", "reference_run",
    "truck_iou", "construction_vehicle_iou",
    "truck_to_construction_vehicle", "construction_vehicle_to_truck",
    "truck_support", "construction_vehicle_support",
    "truck_iou_point_head", "construction_vehicle_iou_point_head",
    "truck_to_construction_vehicle_point_head",
    "construction_vehicle_to_truck_point_head",
    "note",
]


def _b0_reference_run(seed_name):
    return f"GSRC-B0-{seed_name}"


def build_regions_table(evals):
    by_key = {(item["run_id"], item["role"], item["condition"]): item for item in evals}
    rows = []
    for record in evals:
        fused = record.get("fused") or {}
        ref_run = _b0_reference_run(record["seed_name"])
        reference = by_key.get((ref_run, record["role"], record["condition"]))
        ref_fused = reference.get("fused") if reference is not None else None
        for region in REGIONS:
            region_rows = fused.get("regions")
            matrix = region_rows.get(region) if isinstance(region_rows, Mapping) else None
            miou = None
            labelled = None
            if matrix is not None:
                try:
                    scored = _scores(matrix)
                    miou = float(scored["miou_pct"])
                    labelled = int(scored["labelled_points"])
                except Exception:
                    miou = None
            ref_miou = None
            if ref_fused is not None and isinstance(ref_fused.get("regions"), Mapping):
                ref_matrix = ref_fused["regions"].get(region)
                if ref_matrix is not None:
                    try:
                        ref_miou = float(_scores(ref_matrix)["miou_pct"])
                    except Exception:
                        ref_miou = None
            if miou is not None and ref_miou is not None:
                if record["run_id"] == ref_run:
                    delta, delta_status = 0.0, "self"
                else:
                    delta, delta_status = miou - ref_miou, "completed"
            else:
                delta, delta_status = None, "pending"
            status = (record["status"] if miou is not None
                      and record["status"] in ("completed", "reused") else
                      ("completed" if miou is not None else "pending"))
            note_parts = []
            if fused.get("note"):
                note_parts.append(fused["note"])
            if miou is None:
                note_parts.append("regions/该区矩阵缺失或未完成")
            if delta_status == "pending" and miou is not None:
                note_parts.append("B0 同 seed/role/condition 的该区结果 pending")
            rows.append({
                "run_id": record["run_id"], "variant": record["variant"],
                "seed_name": record["seed_name"], "role": record["role"], "tta": 1,
                "condition": record["condition"], "condition_tier": _condition_tier(record["condition"]),
                "judgment_category": JUDGMENT_CATEGORY[record["condition"]],
                "head": "fused", "region": region, "miou": miou,
                "labelled_points": labelled, "delta_vs_B0_pp": delta,
                "reference_run": ref_run, "reference_miou": ref_miou,
                "regions_consistent": fused.get("regions_consistent"),
                "status": status, "delta_status": delta_status,
                "note": "; ".join(note_parts) or None,
            })
    return rows


def build_strata_table(evals):
    by_key = {(item["run_id"], item["role"], item["condition"]): item for item in evals}
    # Union of required strata and any extra keys actually emitted by receipts.
    strata_names = list(REQUIRED_STRATA)
    for record in evals:
        strata = (record.get("fused") or {}).get("strata") or {}
        for name in strata:
            if name not in strata_names:
                strata_names.append(name)
    rows = []
    for record in evals:
        fused = record.get("fused") or {}
        strata = fused.get("strata") if isinstance(fused.get("strata"), Mapping) else {}
        ref_run = _b0_reference_run(record["seed_name"])
        reference = by_key.get((ref_run, record["role"], record["condition"]))
        ref_fused = reference.get("fused") if reference is not None else None
        ref_strata = ref_fused.get("strata") if ref_fused is not None and isinstance(
            ref_fused.get("strata"), Mapping) else {}
        for stratum in strata_names:
            present = stratum in strata and strata.get(stratum) is not None
            miou = _finite_float(strata.get(stratum)) if present else None
            ref_miou = _finite_float(ref_strata.get(stratum)) if stratum in ref_strata else None
            if miou is not None and ref_miou is not None:
                if record["run_id"] == ref_run:
                    delta, delta_status = 0.0, "self"
                else:
                    delta, delta_status = miou - ref_miou, "completed"
            else:
                delta, delta_status = None, "pending"
            status = (record["status"] if miou is not None
                      and record["status"] in ("completed", "reused") else
                      ("completed" if miou is not None else "pending"))
            note_parts = []
            if not fused.get("available"):
                note_parts.append("fused receipt pending")
            elif not present:
                note_parts.append("summary outputs.fused.strata 未提供该层（null/pending）")
            if delta_status == "pending" and miou is not None:
                note_parts.append("B0 同 seed/role/condition 的该层结果 pending")
            rows.append({
                "run_id": record["run_id"], "variant": record["variant"],
                "seed_name": record["seed_name"], "role": record["role"], "tta": 1,
                "condition": record["condition"], "condition_tier": _condition_tier(record["condition"]),
                "judgment_category": JUDGMENT_CATEGORY[record["condition"]],
                "head": "fused", "stratum": stratum, "miou": miou,
                "delta_vs_B0_pp": delta, "reference_run": ref_run,
                "reference_miou": ref_miou, "status": status,
                "delta_status": delta_status, "note": "; ".join(note_parts) or None,
            })
    return rows


def _scene_scores(matrix):
    scored = _scores(matrix)
    return scored, scored["per_class"]


def build_special_scenes_table(evals):
    by_key = {(item["run_id"], item["role"], item["condition"]): item for item in evals}
    truck_index = CLASS_NAMES.index("truck")
    cv_index = CLASS_NAMES.index("construction_vehicle")
    rows = []
    for record in evals:
        fused = record.get("fused") or {}
        point = record.get("point_head") or {}
        f_mats = fused.get("matrices") if isinstance(fused.get("matrices"), Mapping) else {}
        p_mats = point.get("matrices") if isinstance(point.get("matrices"), Mapping) else {}
        ref_run = _b0_reference_run(record["seed_name"])
        reference = by_key.get((ref_run, record["role"], record["condition"]))
        ref_fused = reference.get("fused") if reference is not None else None
        ref_mats = ref_fused.get("matrices") if ref_fused is not None and isinstance(
            ref_fused.get("matrices"), Mapping) else {}
        for scene_index, token in enumerate(GSRC.SPECIAL_SCENES):
            row = {
                "scene_token": token, "scene_index": scene_index,
                "run_id": record["run_id"], "variant": record["variant"],
                "seed_name": record["seed_name"], "role": record["role"], "tta": 1,
                "condition": record["condition"],
                "condition_tier": _condition_tier(record["condition"]),
                "judgment_category": JUDGMENT_CATEGORY[record["condition"]],
                "head": "fused", "status": "pending", "reference_run": ref_run,
            }
            notes = []
            f_matrix = f_mats.get(token)
            p_matrix = p_mats.get(token)
            f_scene_miou = p_scene_miou = None
            if isinstance(f_matrix, np.ndarray):
                f_scored, f_pc = _scene_scores(f_matrix)
                f_scene_miou = float(f_scored["miou_pct"])
                row.update({
                    "scene_miou_fused": f_scene_miou,
                    "truck_iou": f_pc["truck"]["iou_pct"],
                    "construction_vehicle_iou": f_pc["construction_vehicle"]["iou_pct"],
                    "truck_to_construction_vehicle": int(f_matrix[truck_index, cv_index]),
                    "construction_vehicle_to_truck": int(f_matrix[cv_index, truck_index]),
                    "truck_support": int(f_pc["truck"]["support"]),
                    "construction_vehicle_support": int(f_pc["construction_vehicle"]["support"]),
                })
            else:
                notes.append("fused 缺少该特殊场景矩阵")
            if isinstance(p_matrix, np.ndarray):
                p_scored, p_pc = _scene_scores(p_matrix)
                p_scene_miou = float(p_scored["miou_pct"])
                row.update({
                    "scene_miou_point_head": p_scene_miou,
                    "truck_iou_point_head": p_pc["truck"]["iou_pct"],
                    "construction_vehicle_iou_point_head": p_pc["construction_vehicle"]["iou_pct"],
                    "truck_to_construction_vehicle_point_head": int(p_matrix[truck_index, cv_index]),
                    "construction_vehicle_to_truck_point_head": int(p_matrix[cv_index, truck_index]),
                })
            if f_scene_miou is not None:
                row["status"] = record["status"] if record["status"] in (
                    "completed", "reused") else "completed"
                if p_scene_miou is not None:
                    row["fused_minus_point_scene_miou_pp"] = f_scene_miou - p_scene_miou
                ref_matrix = ref_mats.get(token)
                if isinstance(ref_matrix, np.ndarray):
                    ref_scene_miou = float(_scores(ref_matrix)["miou_pct"])
                    row["delta_vs_B0_pp"] = 0.0 if record["run_id"] == ref_run \
                        else f_scene_miou - ref_scene_miou
                else:
                    notes.append("B0 同条件特殊场景结果 pending")
            else:
                if not fused.get("available"):
                    notes.append("fused receipt pending")
            row["note"] = "; ".join(notes) or None
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- table: pairs_transitions / conditional_rates
PAIR_COLUMNS = [
    "evidence_type", "run_id", "candidate_run", "reference_run", "candidate", "reference",
    "role", "condition", "tta", "partition", "partition_exclusive", "status",
    "valid", "cc", "wc", "cw", "ww", "net", "net_rate",
    "reference_correct", "candidate_correct",
    "rescue_denominator", "rescue_rate", "harm_denominator", "harm_rate",
    "changed_inside", "changed_outside", "changed_points_reported",
    "n_frames", "evidence_source", "evidence_path", "weight_hash", "note",
]


def _empty_pair_row(evidence_type, *, candidate, reference, status, note,
                    candidate_run=None, reference_run=None, run_id=None, role=None,
                    condition=None, tta=None, evidence_source=None, evidence_path=None,
                    weight_hash=None):
    return {
        "evidence_type": evidence_type, "run_id": run_id,
        "candidate_run": candidate_run, "reference_run": reference_run,
        "candidate": candidate, "reference": reference,
        "role": role, "condition": condition, "tta": tta,
        "partition": "all", "partition_exclusive": True, "status": status,
        "valid": None, "cc": None, "wc": None, "cw": None, "ww": None, "net": None,
        "net_rate": None, "reference_correct": None, "candidate_correct": None,
        "rescue_denominator": None, "rescue_rate": None,
        "harm_denominator": None, "harm_rate": None,
        "changed_inside": None, "changed_outside": None,
        "changed_points_reported": None, "n_frames": None,
        "evidence_source": evidence_source, "evidence_path": evidence_path,
        "weight_hash": weight_hash, "note": note,
    }


def _pair_file_targets(entry, default_evidence_type):
    """Resolve manifest/CLI pair or probe entries to concrete JSON files."""
    path = Path(entry["path"])
    if path.is_dir():
        if default_evidence_type == "active_vs_forced_center":
            candidate = path / "pairs_active_vs_forced_center.json"
            return [candidate] if candidate.is_file() else []
        return sorted(item for item in path.glob("*.json")
                      if item.name not in ("probe.json", "probe_report.md"))
    if path.name == "probe.json" and default_evidence_type == "active_vs_forced_center":
        sibling = path.parent / "pairs_active_vs_forced_center.json"
        return [sibling] if sibling.is_file() else []
    return [path]


def _collect_pair_evidence(entries, *, default_evidence_type, notes):
    rows, rejected = [], []
    seen_targets = set()
    for entry in entries:
        meta = dict(entry.get("meta") or {})
        targets = _pair_file_targets(entry, default_evidence_type)
        if not targets:
            if default_evidence_type != "active_vs_forced_center":
                rejected.append(_empty_pair_row(
                    str(meta.get("evidence_type") or default_evidence_type),
                    candidate=meta.get("candidate") or "candidate",
                    reference=meta.get("reference") or "reference",
                    candidate_run=meta.get("candidate_run"), reference_run=meta.get("reference_run"),
                    run_id=meta.get("run_id"), role=meta.get("role"),
                    condition=meta.get("condition"), tta=_int_or_none(meta.get("tta")),
                    status="rejected", evidence_source="manifest_or_cli",
                    evidence_path=str(entry["path"]), note="pair/probe 文件或目录不存在/无可用 JSON"))
            continue
        for target in targets:
            target = Path(target)
            try:
                target_key = str(target.resolve())
            except OSError:
                target_key = str(target)
            if not target.is_file():
                if default_evidence_type != "active_vs_forced_center" or not str(
                        entry["path"]).lower().endswith("probe.json"):
                    rejected.append(_empty_pair_row(
                        str(meta.get("evidence_type") or default_evidence_type),
                        candidate=meta.get("candidate") or "candidate",
                        reference=meta.get("reference") or "reference",
                        candidate_run=meta.get("candidate_run"),
                        reference_run=meta.get("reference_run"), run_id=meta.get("run_id"),
                        role=meta.get("role"), condition=meta.get("condition"),
                        tta=_int_or_none(meta.get("tta")), status="rejected",
                        evidence_source="pair_file", evidence_path=str(target),
                        note="配对证据文件不存在"))
                continue
            if target_key in seen_targets:
                continue
            seen_targets.add(target_key)
            try:
                payload = _read_json_file(target)
            except Exception as error:
                rejected.append(_empty_pair_row(
                    str(meta.get("evidence_type") or default_evidence_type),
                    candidate=meta.get("candidate") or "candidate",
                    reference=meta.get("reference") or "reference",
                    candidate_run=meta.get("candidate_run"),
                    reference_run=meta.get("reference_run"), run_id=meta.get("run_id"),
                    role=meta.get("role"), condition=meta.get("condition"),
                    tta=_int_or_none(meta.get("tta")), status="rejected",
                    evidence_source="pair_file", evidence_path=str(target),
                    note=f"配对证据不可读：{type(error).__name__}: {error}"))
                continue
            payloads = list(_iter_pair_payloads(payload))
            if not payloads:
                if default_evidence_type != "active_vs_forced_center":
                    rejected.append(_empty_pair_row(
                        str(meta.get("evidence_type") or default_evidence_type),
                        candidate=meta.get("candidate") or "candidate",
                        reference=meta.get("reference") or "reference",
                        candidate_run=meta.get("candidate_run"),
                        reference_run=meta.get("reference_run"), run_id=meta.get("run_id"),
                        role=meta.get("role"), condition=meta.get("condition"),
                        tta=_int_or_none(meta.get("tta")), status="rejected",
                        evidence_source="pair_file", evidence_path=str(target),
                        note=(f"文件中没有 {PAIR_SCHEMA} PairAccumulator 结果；"
                              "不能由混淆矩阵/摘要推导四格")))
                continue
            for pair_payload, wrapper_meta in payloads:
                merged = dict(wrapper_meta)
                merged.update(meta)
                evidence_type = str(merged.get("evidence_type") or default_evidence_type)
                if default_evidence_type == "active_vs_forced_center":
                    ref_label = merged.get("reference")
                    if evidence_type == "active_vs_forced_center" and ref_label not in (
                            None, "forced_center"):
                        notes.append(f"{target.name}: reference={ref_label!r} 不是 forced_center，未计入 active_vs_forced_center")
                        continue
                    if ref_label == "forced_center":
                        evidence_type = "active_vs_forced_center"
                candidate_label = merged.get("candidate") or (
                    "active" if evidence_type == "active_vs_forced_center" else "candidate")
                reference_label = merged.get("reference") or (
                    "forced_center" if evidence_type == "active_vs_forced_center"
                    else "reference")
                try:
                    rows.extend(ingest_pair_evidence(
                        pair_payload, evidence_type=evidence_type,
                        candidate=candidate_label, reference=reference_label,
                        candidate_run=merged.get("candidate_run"),
                        reference_run=merged.get("reference_run"),
                        role=merged.get("role"), condition=merged.get("condition"),
                        tta=_int_or_none(merged.get("tta")),
                        source_path=target, weight_hash=merged.get("weight_hash")))
                except PairEvidenceError as error:
                    rejected.append(_empty_pair_row(
                        evidence_type, candidate=candidate_label, reference=reference_label,
                        candidate_run=merged.get("candidate_run"),
                        reference_run=merged.get("reference_run"),
                        run_id=merged.get("run_id"), role=merged.get("role"),
                        condition=merged.get("condition"), tta=_int_or_none(merged.get("tta")),
                        status="rejected", evidence_source="v3_pairing_v1",
                        evidence_path=str(target),
                        weight_hash=merged.get("weight_hash"),
                        note=f"配对证据被拒绝：{error}"))
    return rows, rejected


def build_pairs_table(evals, inputs, notes):
    rows = []
    for record in evals:
        fused = record.get("fused") or {}
        base = {
            "evidence_type": "same_weight_fused_vs_point_head",
            "run_id": record["run_id"], "candidate_run": record["run_id"],
            "reference_run": record["run_id"], "candidate": "fused",
            "reference": "point_head", "role": record["role"],
            "condition": record["condition"], "tta": 1, "partition": "all",
            "partition_exclusive": True, "n_frames": record["frames"],
            "evidence_source": "summary.comparison.transitions",
            "evidence_path": record["fused_path"], "weight_hash": record["weight_hash"],
        }
        if not fused.get("available"):
            rows.append({**_empty_pair_row(
                "same_weight_fused_vs_point_head", candidate="fused", reference="point_head",
                status=record["status"] if record["status"] in ("pending", "missing", "failed")
                else "pending", candidate_run=record["run_id"], reference_run=record["run_id"],
                run_id=record["run_id"], role=record["role"], condition=record["condition"],
                tta=1, evidence_source="summary.comparison.transitions", evidence_path=None,
                weight_hash=record["weight_hash"],
                note="fused receipt pending/missing；transitions 未提供")})
            continue
        transitions = record.get("transitions")
        if not isinstance(transitions, Mapping):
            rows.append({**_empty_pair_row(
                "same_weight_fused_vs_point_head", candidate="fused", reference="point_head",
                status="pending", candidate_run=record["run_id"],
                reference_run=record["run_id"], run_id=record["run_id"],
                role=record["role"], condition=record["condition"], tta=1,
                evidence_source="summary.comparison.transitions",
                evidence_path=record["fused_path"], weight_hash=record["weight_hash"],
                note="summary 缺少 comparison.transitions；不估算、不推断")})
            continue
        try:
            mapped = map_transition_counts(transitions, record.get("changes"))
        except Exception as error:
            rows.append({**_empty_pair_row(
                "same_weight_fused_vs_point_head", candidate="fused", reference="point_head",
                status="rejected", candidate_run=record["run_id"],
                reference_run=record["run_id"], run_id=record["run_id"],
                role=record["role"], condition=record["condition"], tta=1,
                evidence_source="summary.comparison.transitions",
                evidence_path=record["fused_path"], weight_hash=record["weight_hash"],
                note=f"transitions 未通过四格校验：{error}")})
            continue
        note_bits = ["same-weight fused vs point_head from the same forward; four cells from "
                     "comparison.transitions (never from confusion matrices)",
                     "rescue_rate denominator=wc+ww (baseline wrong); harm_rate denominator=cc+cw "
                     "(baseline right); denominators differ and are never subtracted"]
        if mapped.get("note"):
            note_bits.append(str(mapped["note"]))
        rows.append({
            **base, "status": "completed",
            "valid": mapped["valid"], "cc": mapped["cc"], "wc": mapped["wc"],
            "cw": mapped["cw"], "ww": mapped["ww"], "net": mapped["net"],
            "net_rate": mapped["net_rate"],
            "reference_correct": mapped["reference_correct"],
            "candidate_correct": mapped["candidate_correct"],
            "rescue_denominator": mapped["rescue_denominator"],
            "rescue_rate": mapped["rescue_rate"],
            "harm_denominator": mapped["harm_denominator"],
            "harm_rate": mapped["harm_rate"],
            "changed_inside": mapped["changed_inside"],
            "changed_outside": mapped["changed_outside"],
            "changed_points_reported": mapped["changed_points_reported"],
            "note": "; ".join(note_bits),
        })

    cross_rows, cross_rejected = _collect_pair_evidence(
        inputs["pair_entries"], default_evidence_type="cross_model_candidate_vs_baseline",
        notes=notes)
    rows.extend(cross_rows)
    rows.extend(cross_rejected)
    if not inputs["pair_entries"]:
        rows.append(_empty_pair_row(
            "cross_model_candidate_vs_baseline", candidate="candidate", reference="reference",
            status="pending", evidence_source="none",
            note=("未提供真实同点配对证据（manifest pairs / --pairs 的 v3_pairing_v1 "
                  "PairAccumulator 结果）；不从混淆矩阵推导")))
    elif not cross_rows and not cross_rejected:
        rows.append(_empty_pair_row(
            "cross_model_candidate_vs_baseline", candidate="candidate", reference="reference",
            status="pending", evidence_source="none",
            note="已提供 pairs 路径但没有可用 PairAccumulator 结果；pending"))

    probe_rows, probe_rejected = _collect_pair_evidence(
        inputs["probe_entries"], default_evidence_type="active_vs_forced_center",
        notes=notes)
    rows.extend(probe_rows)
    rows.extend(probe_rejected)
    if not inputs["probe_entries"]:
        rows.append(_empty_pair_row(
            "active_vs_forced_center", candidate="active", reference="forced_center",
            status="pending", evidence_source="none",
            note=("未提供 probe 同权重 active_vs_forced_center 的 PairAccumulator 证据"
                  "（manifest probe / --probe）；pending")))
    elif not probe_rows and not probe_rejected:
        rows.append(_empty_pair_row(
            "active_vs_forced_center", candidate="active", reference="forced_center",
            status="pending", evidence_source="none",
            note="已提供 probe 路径但没有 active_vs_forced_center 配对证据；pending"))
    return rows


CONDITIONAL_RATE_COLUMNS = [
    "evidence_type", "run_id", "candidate_run", "reference_run", "candidate", "reference",
    "role", "condition", "partition", "cc", "wc", "cw", "ww", "valid", "net",
    "net_rate", "rescue_denominator", "rescue_rate", "harm_denominator", "harm_rate",
    "status", "evidence_path",
]


def build_conditional_rates(pair_rows):
    rows = []
    for row in pair_rows:
        if row.get("status") != "completed" or row.get("valid") is None:
            continue
        rows.append({key: row.get(key) for key in CONDITIONAL_RATE_COLUMNS})
    return rows


# --------------------------------------------------------------------------- mechanism: training / first updates / diagnostics
GSRC_SCALAR_NAMES = (
    "gsrc_valid_points", "gsrc_lambda_mean", "gsrc_lambda_std",
    "gsrc_center_weight_mean", "gsrc_center_weight_std",
    "gsrc_entropy_mean", "gsrc_entropy_std", "gsrc_depth_support_rate_mean",
    "gsrc_depth_span_mean", "gsrc_feature_diff_mean", "gsrc_gap_mean",
    "gsrc_gate_increment_mean", "gsrc_valid_candidates_mean",
    "gsrc_sem_scale_mean", "gsrc_geo_scale_mean", "gsrc_pos_scale_mean",
    "gsrc_offset_abs_mean", "gsrc_offset_abs_p90", "gsrc_offset_saturation_rate",
    "gsrc_pairwise_distance_mean", "gsrc_pairwise_distance_min",
    "gsrc_overlap_rate", "gsrc_candidates_mean", "gsrc_candidate_valid_ratio",
    "gsrc_beta", "gsrc_forced_lambda_zero",
)
EXTRA_MECH_SCALARS = ("gate_mean", "valid_points", "corrected_points", "outside_changes")
ALL_MECH_SCALARS = GSRC_SCALAR_NAMES + EXTRA_MECH_SCALARS
_SCALAR_BARE_ALIASES = {
    "lambda_mean": "gsrc_lambda_mean", "lambda_std": "gsrc_lambda_std",
    "center_weight_mean": "gsrc_center_weight_mean",
    "center_weight_std": "gsrc_center_weight_std",
    "entropy_mean": "gsrc_entropy_mean", "entropy_std": "gsrc_entropy_std",
    "depth_support_rate_mean": "gsrc_depth_support_rate_mean",
    "depth_span_mean": "gsrc_depth_span_mean", "feature_diff_mean": "gsrc_feature_diff_mean",
    "gap_mean": "gsrc_gap_mean", "gate_increment_mean": "gsrc_gate_increment_mean",
    "valid_candidates_mean": "gsrc_valid_candidates_mean",
    "sem_scale_mean": "gsrc_sem_scale_mean", "geo_scale_mean": "gsrc_geo_scale_mean",
    "pos_scale_mean": "gsrc_pos_scale_mean",
    "offset_abs_mean": "gsrc_offset_abs_mean", "offset_abs_p90": "gsrc_offset_abs_p90",
    "offset_saturation_rate": "gsrc_offset_saturation_rate",
    "pairwise_distance_mean": "gsrc_pairwise_distance_mean",
    "pairwise_distance_min": "gsrc_pairwise_distance_min",
    "overlap_rate": "gsrc_overlap_rate", "candidates_mean": "gsrc_candidates_mean",
    "candidate_valid_ratio": "gsrc_candidate_valid_ratio", "beta": "gsrc_beta",
    "forced_lambda_zero": "gsrc_forced_lambda_zero",
}
TELEMETRY_LOG_NAMES = (
    "telemetry_epochs.jsonl", "events.jsonl", "first_updates.jsonl",
    "diagnostics.jsonl", "gsrc_epochs.jsonl", "gsrc_telemetry.jsonl",
    "epochs.csv", "summary.json",
)
DEEP_CHECK_DUE_EPOCHS = (5, 15, 30, 50)


def _canonical_scalar_key(key):
    name = str(key)
    if name.startswith("lab_"):
        name = name[4:]
    if name.startswith("gsrc_"):
        return name
    if name in EXTRA_MECH_SCALARS:
        return name
    if name in _SCALAR_BARE_ALIASES:
        return _SCALAR_BARE_ALIASES[name]
    return name


def _scalar_map_from_record(record):
    """Extract scalar means from a telemetry/gsrc epoch record (lab_* or bare keys)."""
    out = {}
    scalars = record.get("scalars")
    if isinstance(scalars, Mapping):
        for key, value in scalars.items():
            if isinstance(value, Mapping):
                number = _finite_float(value.get("mean"))
                if number is None:
                    number = _finite_float(value.get("value"))
            else:
                number = _finite_float(value)
            if number is not None:
                out[_canonical_scalar_key(key)] = number
    for key, value in record.items():
        if key == "scalars":
            continue
        if str(key).startswith("lab_") or str(key).startswith("gsrc_"):
            number = _finite_float(value)
            if number is not None:
                out[_canonical_scalar_key(key)] = number
    return out


def _loss_map_from_record(record):
    out = {}
    losses = record.get("losses")
    if isinstance(losses, Mapping):
        for key, value in losses.items():
            if isinstance(value, Mapping):
                number = _finite_float(value.get("mean"))
            else:
                number = _finite_float(value)
            if number is None:
                continue
            name = str(key).removeprefix("train_")
            out[name] = number
    for key, value in record.items():
        if str(key).startswith("train_") and str(key).endswith("_loss"):
            number = _finite_float(value)
            if number is not None:
                out[str(key).removeprefix("train_")] = number
    return out


def _read_run_logs(run_dir):
    run_dir = Path(run_dir)
    logs = {}
    for name in TELEMETRY_LOG_NAMES:
        path = run_dir / name
        info = {"path": str(path), "present": path.is_file(), "records": 0, "errors": [],
                "bytes": None}
        if name.endswith(".jsonl"):
            records, errors, present = _read_jsonl(path)
            info.update({"present": present, "records": len(records), "errors": errors,
                         "records_list": records})
        elif name == "epochs.csv":
            header, rows, errors, present = _read_csv_table(path)
            good_rows = [row for row in rows if row.get("__bad__") is None]
            info.update({"present": present, "records": len(good_rows), "errors": errors,
                         "header": header, "rows": good_rows})
        elif name == "summary.json":
            payload = None
            if path.is_file():
                try:
                    loaded = _read_json_file(path)
                    payload = loaded if isinstance(loaded, dict) else None
                    if payload is None:
                        info["errors"].append("summary.json 不是对象")
                except Exception as error:
                    info["errors"].append(f"unreadable: {type(error).__name__}: {error}")
            info.update({"records": 1 if payload is not None else 0, "payload": payload})
        logs[name] = info
    return logs


def _lr_cells(lr_values):
    values = [_finite_float(item) for item in (lr_values or [])]
    values = [item for item in values if item is not None]
    if not values:
        return None, None
    groups = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return (values[0] if len(values) == 1 else groups), groups


def _module_grad(modules, key, field="grad_l2"):
    if not isinstance(modules, Mapping) or key is None:
        return None
    entry = modules.get(key)
    if not isinstance(entry, Mapping):
        return None
    return _finite_float(entry.get(field))


def _match_module(parameter_name, keys):
    if parameter_name in keys:
        return parameter_name
    matches = [key for key in keys if parameter_name.startswith(key + ".")]
    if matches:
        return max(matches, key=len)
    return None


FIRST_UPDATE_COLUMNS = [
    "run_id", "update", "attempt", "epoch", "batch", "row_kind", "parameter",
    "grad_scope", "grad_pre_l2", "grad_post_l2", "grad_clipped_l2",
    "grad_pre_finite", "grad_post_finite", "grad_clipped_finite",
    "update_l2", "parameter_l2_before", "parameter_l2_after", "relative_update",
    "changed", "lr", "lr_groups", "frozen_passed", "frozen_params",
    "frozen_with_grad_count", "frozen_trainable_in_frozen_count",
    "status", "source_path", "note",
]

DIAGNOSTIC_COLUMNS = [
    "run_id", "epoch", "batch", "update", "kind", "status", "mode",
    "fused_norm", "point_norm", "dot", "cosine",
    "norm_ratio_point_over_fused", "norm_ratio_fused_over_point", "zero_norm",
    "fused_loss", "point_loss", "weighted_point", "weighted_sum",
    "reference_loss", "reference_checked", "matches_reference",
    "optimizer_touched", "shared_param_count", "shared_numel",
    "per_parameter_count", "per_parameter_cosine_min",
    "max_abs_fused_minus_point", "any_correction_mask", "outside_changes",
    "isolation_applied", "error", "note", "source_path",
]


def _parse_first_updates(records, *, run_id, path):
    rows = []
    for record in records:
        update = _int_or_none(record.get("update"))
        attempt = _int_or_none(record.get("attempt"))
        epoch = _int_or_none(record.get("epoch"))
        batch = _int_or_none(record.get("batch"))
        lr_values = record.get("lr")
        if not isinstance(lr_values, (list, tuple)):
            lr_values = []
        lr_cell, lr_groups = _lr_cells(lr_values)
        gradients = record.get("gradients") if isinstance(record.get("gradients"), Mapping) else {}
        pre = gradients.get("pre_unscale") if isinstance(gradients.get("pre_unscale"), Mapping) else {}
        post = gradients.get("post_unscale") if isinstance(gradients.get("post_unscale"), Mapping) else {}
        clip = gradients.get("post_clip") if isinstance(gradients.get("post_clip"), Mapping) else {}
        pre_modules = pre.get("modules") if isinstance(pre.get("modules"), Mapping) else {}
        post_modules = post.get("modules") if isinstance(post.get("modules"), Mapping) else {}
        clip_modules = clip.get("modules") if isinstance(clip.get("modules"), Mapping) else {}
        frozen = record.get("frozen") if isinstance(record.get("frozen"), Mapping) else {}
        common = {
            "run_id": run_id, "update": update, "attempt": attempt, "epoch": epoch,
            "batch": batch, "lr": lr_cell, "lr_groups": lr_groups,
            "frozen_passed": frozen.get("passed") if isinstance(frozen.get("passed"), bool) else None,
            "frozen_params": _int_or_none(frozen.get("params")),
            "frozen_with_grad_count": _int_or_none(frozen.get("with_grad_count")),
            "frozen_trainable_in_frozen_count": _int_or_none(
                frozen.get("trainable_in_frozen_count")),
            "source_path": str(path), "status": "available",
        }
        watched = record.get("watched") if isinstance(record.get("watched"), Mapping) else {}
        module_keys = list(dict.fromkeys(list(post_modules) + list(pre_modules) + list(clip_modules)))
        matched_modules = set()
        for parameter, stats in watched.items():
            stats = stats if isinstance(stats, Mapping) else {}
            module_key = _match_module(str(parameter), module_keys)
            if module_key is not None:
                matched_modules.add(module_key)
            rows.append({
                **common, "row_kind": "watched", "parameter": str(parameter),
                "grad_scope": (f"module:{module_key}" if module_key is not None else None),
                "grad_pre_l2": _module_grad(pre_modules, module_key),
                "grad_post_l2": _module_grad(post_modules, module_key),
                "grad_clipped_l2": _module_grad(clip_modules, module_key),
                "grad_pre_finite": pre_modules.get(module_key, {}).get("finite")
                if isinstance(pre_modules.get(module_key), Mapping) else None,
                "grad_post_finite": post_modules.get(module_key, {}).get("finite")
                if isinstance(post_modules.get(module_key), Mapping) else None,
                "grad_clipped_finite": clip_modules.get(module_key, {}).get("finite")
                if isinstance(clip_modules.get(module_key), Mapping) else None,
                "update_l2": _finite_float(stats.get("update_l2")),
                "parameter_l2_before": _finite_float(stats.get("parameter_l2_before")),
                "parameter_l2_after": _finite_float(stats.get("parameter_l2_after")),
                "relative_update": _finite_float(stats.get("relative_update")),
                "changed": stats.get("changed") if isinstance(stats.get("changed"), bool) else None,
                "note": ("grad_*_l2 = matching module bucket (first_update has no per-param grad norm)"
                         if module_key is not None else
                         "no matching module bucket for this watched parameter; grad norms null"),
            })
        for module_key in module_keys:
            if module_key in matched_modules:
                continue
            pre_entry = pre_modules.get(module_key) if isinstance(pre_modules.get(module_key), Mapping) else {}
            post_entry = post_modules.get(module_key) if isinstance(post_modules.get(module_key), Mapping) else {}
            clip_entry = clip_modules.get(module_key) if isinstance(clip_modules.get(module_key), Mapping) else {}
            rows.append({
                **common, "row_kind": "module", "parameter": str(module_key),
                "grad_scope": f"module:{module_key}",
                "grad_pre_l2": _finite_float(pre_entry.get("grad_l2")),
                "grad_post_l2": _finite_float(post_entry.get("grad_l2")),
                "grad_clipped_l2": _finite_float(clip_entry.get("grad_l2")),
                "grad_pre_finite": pre_entry.get("finite") if isinstance(pre_entry.get("finite"), bool) else None,
                "grad_post_finite": post_entry.get("finite") if isinstance(post_entry.get("finite"), bool) else None,
                "grad_clipped_finite": clip_entry.get("finite") if isinstance(clip_entry.get("finite"), bool) else None,
                "update_l2": None, "parameter_l2_before": None, "parameter_l2_after": None,
                "relative_update": None, "changed": None,
                "note": "per-module gradient norms (module_depth group); update_l2 only exists for watched parameters",
            })
    return rows


def _parse_diagnostics(records, *, run_id, path):
    rows = []
    for record in records:
        kind = str(record.get("kind") or record.get("table") or "unknown")
        row = {"run_id": run_id, "epoch": _int_or_none(record.get("epoch")),
               "batch": _int_or_none(record.get("batch")),
               "update": _int_or_none(record.get("update")), "kind": kind,
               "source_path": str(path)}
        if kind == "dual_head_gradient" or record.get("table") == "dual_head_gradient":
            grad = record.get("grad") if isinstance(record.get("grad"), Mapping) else {}
            losses = record.get("losses") if isinstance(record.get("losses"), Mapping) else {}
            per_param = record.get("per_parameter") if isinstance(record.get("per_parameter"), list) else []
            cosines = [_finite_float(item.get("cosine")) for item in per_param
                       if isinstance(item, Mapping)]
            cosines = [value for value in cosines if value is not None]
            isolation = record.get("isolation")
            row.update({
                "kind": "dual_head_gradient", "status": "recorded",
                "mode": record.get("mode"),
                "fused_norm": _finite_float(grad.get("fused_norm")),
                "point_norm": _finite_float(grad.get("point_norm")),
                "dot": _finite_float(grad.get("dot")),
                "cosine": _finite_float(grad.get("cosine")),
                "norm_ratio_point_over_fused": _finite_float(grad.get("norm_ratio_point_over_fused")),
                "norm_ratio_fused_over_point": _finite_float(grad.get("norm_ratio_fused_over_point")),
                "zero_norm": grad.get("zero_norm") if isinstance(grad.get("zero_norm"), bool) else None,
                "fused_loss": _finite_float(losses.get("fused")),
                "point_loss": _finite_float(losses.get("point")),
                "weighted_point": _finite_float(losses.get("point_weighted")),
                "weighted_sum": _finite_float(losses.get("weighted_sum")),
                "reference_loss": _finite_float(losses.get("reference")),
                "reference_checked": losses.get("reference_checked")
                if isinstance(losses.get("reference_checked"), bool) else None,
                "matches_reference": losses.get("matches_reference")
                if isinstance(losses.get("matches_reference"), bool) else None,
                "optimizer_touched": record.get("optimizer_touched")
                if isinstance(record.get("optimizer_touched"), bool) else None,
                "shared_param_count": _int_or_none(record.get("shared_param_count")),
                "shared_numel": _int_or_none(record.get("shared_numel")),
                "per_parameter_count": len(per_param) if per_param else _int_or_none(record.get("shared_param_count")),
                "per_parameter_cosine_min": min(cosines) if cosines else None,
                "isolation_applied": isinstance(isolation, Mapping),
                "note": ("fixed-batch read-only dual-head gradient diagnostic; not a training step"
                         + (f"; per_parameter_cosines={json.dumps([_finite_float(item.get('cosine')) for item in per_param if isinstance(item, Mapping)], separators=(',', ':'))}"
                            if per_param else "")),
            })
        elif kind == "no_image_identity":
            passed = record.get("passed")
            row.update({
                "status": ("passed" if passed is True else "failed" if passed is False else "recorded"),
                "max_abs_fused_minus_point": _finite_float(record.get("max_abs_fused_minus_point")),
                "any_correction_mask": record.get("any_correction_mask")
                if isinstance(record.get("any_correction_mask"), bool) else None,
                "outside_changes": _finite_float(record.get("outside_changes")),
                "note": "m=0 no-image identity probe: fused==point_head and no correction mask",
            })
        elif kind in ("deep_check_failed",):
            row.update({"status": "failed", "error": _str_or_none(record.get("error")),
                        "note": "deep check failed; training continues (diagnostic only)"})
        elif kind in ("deep_check_missing",):
            row.update({"status": "missing", "error": _str_or_none(record.get("reason")),
                        "note": "deep check due but no supported fixed training batch captured"})
        else:
            row.update({"status": "recorded", "note": "unrecognized diagnostic kind; raw record retained in mechanism_summary.json"})
        rows.append(row)
    return rows


def _epoch_telemetry_rows(records, *, source_name):
    """Extract per-epoch telemetry records; accepts v3 `kind=epoch` and generic epoch records."""
    out = []
    for record in records:
        epoch = _int_or_none(record.get("epoch"))
        if epoch is None:
            continue
        if not any(key in record for key in ("losses", "scalars", "updates", "attempts", "lr",
                                             "learning_rates")):
            continue
        out.append((epoch, record, source_name))
    return out


def build_mechanism(inputs, run_rows, notes):
    """Read training logs and return (training_rows, first_update_rows, diagnostic_rows, summary)."""
    runs_by_id = {row["run_id"]: row for row in run_rows}
    training_rows, first_rows, diag_rows = [], [], []
    summary_runs = OrderedDict()
    max_lr_groups = 3
    for run_id, spec in inputs["runs"].items():
        run_dir = Path(spec["run_dir"])
        logs = _read_run_logs(run_dir)
        training_status = runs_by_id.get(run_id, {}).get("training_status")
        epoch_map = OrderedDict()
        duplicates = {}
        sources_used = set()

        def ensure(epoch):
            if epoch not in epoch_map:
                epoch_map[epoch] = {
                    "epoch": epoch, "lr_values": None, "scalars": {},
                    "train_total_loss": None, "train_fused_loss": None,
                    "train_point_loss": None, "train_point_loss_weighted": None,
                    "val_miou": None, "val_macc": None, "val_oa": None,
                    "val_point_miou": None, "val_point_macc": None, "val_loss": None,
                    "val_frames": None, "val_labelled_points": None,
                    "best_epoch": None, "best_miou": None,
                    "train_seconds": None, "val_seconds": None,
                    "peak_bytes": None, "updates": None, "attempts": None,
                    "amp_skipped": None, "global_updates": None,
                    "samples": None, "data_wait_s": None,
                    "telemetry_present": False, "gsrc_present": False, "csv_present": False,
                    "csv_updates_cum": None, "csv_skipped_cum": None,
                    "notes": [],
                }
            return epoch_map[epoch]

        # 1) telemetry_epochs.jsonl (v3 epoch summary), then optional gsrc_telemetry.jsonl
        for source_name in ("telemetry_epochs.jsonl", "gsrc_telemetry.jsonl"):
            for epoch, record, _ in _epoch_telemetry_rows(
                    logs[source_name]["records_list"], source_name=source_name):
                entry = ensure(epoch)
                if epoch in epoch_map and entry.get("_seen_telemetry"):
                    duplicates[epoch] = duplicates.get(epoch, 0) + 1
                entry["_seen_telemetry"] = True
                entry["telemetry_present"] = True
                sources_used.add(source_name)
                losses = _loss_map_from_record(record)
                mapping = {
                    "total": "train_total_loss", "loss": "train_total_loss",
                    "total_loss": "train_total_loss",
                    "fused": "train_fused_loss", "fused_loss": "train_fused_loss",
                    "point": "train_point_loss", "point_loss": "train_point_loss",
                    "point_loss_weighted": "train_point_loss_weighted",
                }
                for name, value in losses.items():
                    target = mapping.get(name)
                    if target is not None:
                        entry[target] = value
                for key, target in (("updates", "updates"), ("attempts", "attempts"),
                                    ("skipped", "amp_skipped"), ("samples", "samples"),
                                    ("data_wait_s", "data_wait_s")):
                    value = _int_or_none(record.get(key)) if key != "data_wait_s" else _finite_float(record.get(key))
                    if value is not None:
                        entry[target] = value
                lr_values = record.get("lr", record.get("learning_rates"))
                if isinstance(lr_values, (list, tuple)) and entry["lr_values"] is None:
                    entry["lr_values"] = [_finite_float(item) for item in lr_values]
                entry["scalars"].update(_scalar_map_from_record(record))

        # 2) gsrc_epochs.jsonl (scalar/histogram subset; epoch + scalars)
        for record in logs["gsrc_epochs.jsonl"]["records_list"]:
            epoch = _int_or_none(record.get("epoch"))
            if epoch is None:
                continue
            scalar_map = _scalar_map_from_record(record)
            if not scalar_map and not isinstance(record.get("histograms"), Mapping):
                continue
            entry = ensure(epoch)
            entry["gsrc_present"] = True
            sources_used.add("gsrc_epochs.jsonl")
            for key, value in scalar_map.items():
                entry["scalars"].setdefault(key, value)
            if isinstance(record.get("lr"), (list, tuple)) and entry["lr_values"] is None:
                entry["lr_values"] = [_finite_float(item) for item in record["lr"]]

        # 3) epochs.csv (committed per-epoch row): fills missing fields; CSV-only runs use cumulative deltas.
        csv_rows = logs["epochs.csv"]["rows"]
        for row in csv_rows:
            if row.get("__bad__"):
                continue
            epoch = _maybe_int(row.get("epoch"))
            if epoch is None:
                continue
            entry = ensure(epoch)
            entry["csv_present"] = True
            sources_used.add("epochs.csv")
            for target in ("train_total_loss", "train_fused_loss", "train_point_loss",
                           "train_point_loss_weighted", "val_miou", "val_macc", "val_oa",
                           "val_point_miou", "val_point_macc", "val_loss",
                           "train_seconds", "val_seconds", "best_miou"):
                if entry[target] is None:
                    value = _maybe_float(row.get(target))
                    if value is not None:
                        entry[target] = value
            for target in ("val_frames", "val_labelled_points", "best_epoch", "global_updates"):
                if entry[target] is None:
                    value = _maybe_int(row.get(target))
                    if value is not None:
                        entry[target] = value
            if entry["peak_bytes"] is None:
                peak = _maybe_int(row.get("peak_bytes"))
                if peak is None:
                    peak_keys = sorted(
                        [key for key in row if key.startswith("peak_bytes_rank")],
                        key=_natural_key)
                    for key in peak_keys:
                        peak = _maybe_int(row.get(key))
                        if peak is not None:
                            break
                entry["peak_bytes"] = peak
            amp_cum = _maybe_int(row.get("amp_skipped"))
            if amp_cum is not None:
                entry["csv_skipped_cum"] = amp_cum
            global_updates = _maybe_int(row.get("global_updates"))
            if global_updates is not None:
                entry["csv_updates_cum"] = global_updates
            for key in row:
                if key.startswith("lr_g"):
                    index = _maybe_int(key[4:])
                    value = _maybe_float(row.get(key))
                    if index is not None and value is not None:
                        if entry["lr_values"] is None:
                            entry["lr_values"] = []
                        while len(entry["lr_values"]) <= index:
                            entry["lr_values"].append(None)
                        if entry["lr_values"][index] is None:
                            entry["lr_values"][index] = value
                elif key not in ("epoch",):
                    canonical = _canonical_scalar_key(key)
                    if canonical in ALL_MECH_SCALARS and canonical not in entry["scalars"]:
                        value = _maybe_float(row.get(key))
                        if value is not None:
                            entry["scalars"][canonical] = value
        # CSV-only update/amp delta reconstruction (CSV stores cumulative counters).
        prev_upd, prev_skip = 0, 0
        for epoch in sorted(epoch_map):
            entry = epoch_map[epoch]
            if entry.get("csv_updates_cum") is not None or entry.get("csv_skipped_cum") is not None:
                cum_upd = entry.get("csv_updates_cum")
                cum_skip = entry.get("csv_skipped_cum")
                if cum_upd is not None:
                    delta_upd = max(cum_upd - prev_upd, 0)
                    last_upd = prev_upd
                else:
                    delta_upd, last_upd = None, prev_upd
                if cum_skip is not None:
                    delta_skip = max(cum_skip - prev_skip, 0)
                    last_skip = prev_skip
                else:
                    delta_skip, last_skip = None, prev_skip
                if entry["updates"] is None and delta_upd is not None:
                    entry["updates"] = delta_upd
                if entry["amp_skipped"] is None and delta_skip is not None:
                    entry["amp_skipped"] = delta_skip
                if entry["attempts"] is None and entry["updates"] is not None \
                        and entry["amp_skipped"] is not None:
                    entry["attempts"] = entry["updates"] + entry["amp_skipped"]
                if cum_upd is not None:
                    prev_upd = cum_upd
                if cum_skip is not None:
                    prev_skip = cum_skip
            if entry["global_updates"] is None:
                entry["global_updates"] = entry.get("csv_updates_cum")
        # If only telemetry exists, global_updates is the cumulative sum of per-epoch successful updates.
        running = 0
        for epoch in sorted(epoch_map):
            entry = epoch_map[epoch]
            if entry["updates"] is not None:
                running += int(entry["updates"])
            if entry["global_updates"] is None:
                entry["global_updates"] = running
            if entry["lr_values"] is not None:
                entry["lr_values"] = [value for value in entry["lr_values"] if value is not None]
                if entry["lr_values"]:
                    max_lr_groups = max(max_lr_groups, len(entry["lr_values"]))
        # First updates can provide actual LR groups for early epochs when CSV/telemetry lacks them.
        first_records = logs["first_updates.jsonl"]["records_list"]
        for record in first_records:
            epoch = _int_or_none(record.get("epoch"))
            lr_values = record.get("lr")
            if epoch in epoch_map and isinstance(lr_values, (list, tuple)) \
                    and epoch_map[epoch]["lr_values"] is None:
                values = [_finite_float(item) for item in lr_values]
                values = [value for value in values if value is not None]
                if values:
                    epoch_map[epoch]["lr_values"] = values
                    max_lr_groups = max(max_lr_groups, len(values))
            if epoch in epoch_map and epoch_map[epoch]["scalars"].get("valid_points") is None:
                pass
        for epoch in sorted(epoch_map):
            entry = epoch_map[epoch]
            if entry["val_frames"] is None and entry["val_miou"] is not None:
                entry["val_frames"] = None
            if entry["notes"] or duplicates.get(epoch):
                pass
            has_loss = entry["train_total_loss"] is not None or entry["train_fused_loss"] is not None
            has_val = entry["val_miou"] is not None
            status = "available" if (has_loss or has_val) else "partial"
            note_bits = []
            if not has_loss:
                note_bits.append("loss missing")
            if not has_val:
                note_bits.append("validation missing")
            if duplicates.get(epoch):
                note_bits.append(f"duplicate telemetry records for epoch ({duplicates[epoch]} extra); last kept")
            if entry["telemetry_present"] and entry["csv_present"]:
                # cross-check telemetry loss vs CSV when both exist
                pass
            if training_status not in ("completed", "completed_short_run", "reused"):
                note_bits.append(f"training_status={training_status} (not completed) — process log only, not final result")
            lr_out = entry["lr_values"] or []
            row = {
                "run_id": run_id, "variant": spec["variant"], "seed_name": spec["seed_name"],
                "role": spec["role"], "training_status": training_status,
                "epoch": epoch, "status": status,
                "train_total_loss": entry["train_total_loss"],
                "train_fused_loss": entry["train_fused_loss"],
                "train_point_loss": entry["train_point_loss"],
                "train_point_loss_weighted": entry["train_point_loss_weighted"],
                "val_miou": entry["val_miou"], "val_macc": entry["val_macc"],
                "val_oa": entry["val_oa"],
                "val_point_miou": entry["val_point_miou"],
                "val_point_macc": entry["val_point_macc"],
                "val_loss": entry["val_loss"], "val_frames": entry["val_frames"],
                "val_labelled_points": entry["val_labelled_points"],
                "best_epoch": entry["best_epoch"], "best_miou": entry["best_miou"],
                "train_seconds": entry["train_seconds"], "val_seconds": entry["val_seconds"],
                "peak_bytes": entry["peak_bytes"],
                "updates": entry["updates"], "attempts": entry["attempts"],
                "amp_skipped": entry["amp_skipped"], "global_updates": entry["global_updates"],
                "samples": entry["samples"], "data_wait_s": entry["data_wait_s"],
                "gate_mean": entry["scalars"].get("gate_mean"),
                "source": "+".join(sorted(sources_used)),
                "note": "; ".join(note_bits) or None,
            }
            for name in ALL_MECH_SCALARS:
                row[name] = entry["scalars"].get(name)
            row["_lr_values"] = lr_out
            training_rows.append(row)

        if not epoch_map:
            training_rows.append({
                "run_id": run_id, "variant": spec["variant"], "seed_name": spec["seed_name"],
                "role": spec["role"], "training_status": training_status,
                "epoch": None, "status": "pending",
                "note": ("未发现 telemetry_epochs.jsonl / gsrc_epochs.jsonl / gsrc_telemetry.jsonl / "
                         "epochs.csv 的可用轮记录（未执行、未完成或未同步）；不填充任何过程数值"),
                "source": None, "_lr_values": [],
            })

        # first_updates
        run_first = _parse_first_updates(first_records, run_id=run_id,
                                         path=logs["first_updates.jsonl"]["path"])
        if not run_first:
            run_first = [{
                "run_id": run_id, "status": "pending", "row_kind": None,
                "source_path": logs["first_updates.jsonl"]["path"],
                "note": "未发现 first_updates.jsonl 记录（前 5 次成功更新探针未执行/未同步）",
            }]
        first_rows.extend(run_first)
        # diagnostics
        diag_records = logs["diagnostics.jsonl"]["records_list"]
        run_diag = _parse_diagnostics(diag_records, run_id=run_id,
                                      path=logs["diagnostics.jsonl"]["path"])
        if not run_diag:
            run_diag = [{
                "run_id": run_id, "kind": "pending", "status": "pending",
                "source_path": logs["diagnostics.jsonl"]["path"],
                "note": "未发现 diagnostics.jsonl（深检/双头梯度诊断未执行或未同步）",
            }]
        diag_rows.extend(run_diag)

        # per-run mechanism summary
        epoch_numbers = sorted(epoch_map)
        usable_epochs = [epoch for epoch in epoch_numbers
                         if (epoch_map[epoch]["train_total_loss"] is not None
                             or epoch_map[epoch]["val_miou"] is not None
                             or epoch_map[epoch]["train_fused_loss"] is not None)]
        missing_epochs = [epoch for epoch in range(1, int(GSRC.EPOCHS) + 1)
                          if epoch not in epoch_map]
        scalar_series = {name: [epoch_map[epoch]["scalars"].get(name) for epoch in epoch_numbers]
                         for name in ALL_MECH_SCALARS}
        scalar_means = {}
        for name, values in scalar_series.items():
            finite = [value for value in values if value is not None]
            scalar_means[name] = (float(sum(finite) / len(finite)) if finite else None)
        latest_epoch = epoch_numbers[-1] if epoch_numbers else None
        gate_values = [epoch_map[epoch]["scalars"].get("gate_mean") for epoch in epoch_numbers]
        gate_finite = [value for value in gate_values if value is not None]
        deep_status = {}
        for due in DEEP_CHECK_DUE_EPOCHS:
            matches = [record for record in diag_records
                       if _int_or_none(record.get("epoch")) == due]
            kinds = [str(record.get("kind") or "") for record in matches]
            if any(kind == "dual_head_gradient" for kind in kinds):
                noimg = [record for record in matches if record.get("kind") == "no_image_identity"]
                deep_status[str(due)] = (
                    "recorded" if (not noimg or all(record.get("passed") is True for record in noimg))
                    else "recorded_no_image_mismatch")
            elif any(kind == "deep_check_failed" for kind in kinds):
                deep_status[str(due)] = "failed"
            elif any(kind == "deep_check_missing" for kind in kinds):
                deep_status[str(due)] = "missing"
            else:
                deep_status[str(due)] = "pending"
        dual_records = [record for record in diag_records
                        if record.get("kind") == "dual_head_gradient"]
        frozen_values = [row.get("frozen_passed") for row in run_first
                         if row.get("row_kind") in ("watched", "module")]
        summary_runs[run_id] = {
            "variant": spec["variant"], "seed_name": spec["seed_name"],
            "training_status": training_status, "run_dir": str(run_dir),
            "logs": {name: {key: value for key, value in info.items()
                            if key not in ("records_list", "rows", "payload", "header")}
                     for name, info in logs.items()},
            "telemetry_present": bool(logs["telemetry_epochs.jsonl"]["present"]),
            "gsrc_epochs_present": bool(logs["gsrc_epochs.jsonl"]["present"]),
            "epochs_available": epoch_numbers, "epochs_with_loss_or_val": usable_epochs,
            "epochs_missing": missing_epochs, "epochs_expected": int(GSRC.EPOCHS),
            "train_seconds_sum": (float(sum(epoch_map[epoch]["train_seconds"] for epoch in epoch_numbers
                                             if epoch_map[epoch]["train_seconds"] is not None))
                                  if any(epoch_map[epoch]["train_seconds"] is not None for epoch in epoch_numbers) else None),
            "val_seconds_sum": (float(sum(epoch_map[epoch]["val_seconds"] for epoch in epoch_numbers
                                           if epoch_map[epoch]["val_seconds"] is not None))
                                if any(epoch_map[epoch]["val_seconds"] is not None for epoch in epoch_numbers) else None),
            "peak_bytes_max": (max(epoch_map[epoch]["peak_bytes"] for epoch in epoch_numbers
                                   if epoch_map[epoch]["peak_bytes"] is not None)
                               if any(epoch_map[epoch]["peak_bytes"] is not None for epoch in epoch_numbers) else None),
            "gsrc_scalar_means": scalar_means,
            "gsrc_scalar_latest": {name: (scalar_series[name][-1] if epoch_numbers else None)
                                   for name in ALL_MECH_SCALARS},
            "gate_mean": {
                "latest": gate_finite[-1] if gate_finite else None,
                "mean_over_epochs": (float(sum(gate_finite) / len(gate_finite)) if gate_finite else None),
                "epochs_with_value": len(gate_finite),
            },
            "first_updates": {
                "records": len(first_records),
                "updates": sorted({row["update"] for row in run_first
                                   if row.get("row_kind") in ("watched", "module")
                                   and row.get("update") is not None}),
                "watched_parameters": sorted({row["parameter"] for row in run_first
                                              if row.get("row_kind") == "watched"}),
                "modules": sorted({row["parameter"] for row in run_first
                                   if row.get("row_kind") == "module"}),
                "frozen_all_passed": (all(frozen_values) if frozen_values
                                      and all(value is not None for value in frozen_values) else None),
                "alarms": [record for record in first_records if record.get("alarms")],
            },
            "diagnostics": {
                "records": len(diag_records),
                "deep_check_status_by_due_epoch": deep_status,
                "dual_head": [{
                    "epoch": _int_or_none(record.get("epoch")),
                    "batch": _int_or_none(record.get("batch")),
                    "mode": record.get("mode"),
                    "fused_norm": _finite_float((record.get("grad") or {}).get("fused_norm"))
                    if isinstance(record.get("grad"), Mapping) else None,
                    "point_norm": _finite_float((record.get("grad") or {}).get("point_norm"))
                    if isinstance(record.get("grad"), Mapping) else None,
                    "dot": _finite_float((record.get("grad") or {}).get("dot"))
                    if isinstance(record.get("grad"), Mapping) else None,
                    "cosine": _finite_float((record.get("grad") or {}).get("cosine"))
                    if isinstance(record.get("grad"), Mapping) else None,
                    "optimizer_touched": record.get("optimizer_touched"),
                    "matches_reference": (record.get("losses") or {}).get("matches_reference")
                    if isinstance(record.get("losses"), Mapping) else None,
                } for record in dual_records],
                "no_image_identity": [{
                    "epoch": _int_or_none(record.get("epoch")),
                    "passed": record.get("passed"),
                    "max_abs_fused_minus_point": _finite_float(record.get("max_abs_fused_minus_point")),
                } for record in diag_records if record.get("kind") == "no_image_identity"],
                "events": [record for record in diag_records
                           if record.get("kind") in ("deep_check_failed", "deep_check_missing")],
            },
            "events_progress_events": len(logs["events.jsonl"]["records_list"]),
        }

    # finalize LR columns and row order
    lr_columns = [f"lr_g{index}" for index in range(max_lr_groups)]
    for row in training_rows:
        values = row.pop("_lr_values", []) or []
        for index, column in enumerate(lr_columns):
            row[column] = values[index] if index < len(values) else None
    training_rows.sort(key=lambda row: (_natural_key(row["run_id"]),
                                         row["epoch"] if row["epoch"] is not None else 10 ** 9))
    columns = (
        ["run_id", "variant", "seed_name", "role", "training_status", "epoch", "status",
         "train_total_loss", "train_fused_loss", "train_point_loss",
         "train_point_loss_weighted", "val_miou", "val_macc", "val_oa",
         "val_point_miou", "val_point_macc", "val_loss", "val_frames",
         "val_labelled_points"]
        + lr_columns
        + ["train_seconds", "val_seconds", "peak_bytes", "updates", "attempts",
           "amp_skipped", "global_updates", "samples", "data_wait_s",
           "best_epoch", "best_miou"]
        + list(ALL_MECH_SCALARS)
        + ["source", "note"]
    )
    mechanism_summary = {
        "schema": MECHANISM_SCHEMA, "generated_at": _now_iso(),
        "constants": {
            "epochs_expected": int(GSRC.EPOCHS),
            "deep_check_due_epochs": list(DEEP_CHECK_DUE_EPOCHS),
            "gsrc_scalar_columns": list(ALL_MECH_SCALARS),
            "notes": [
                "training rows come only from telemetry_epochs.jsonl / gsrc_epochs.jsonl / "
                "gsrc_telemetry.jsonl / epochs.csv; missing logs -> pending, no values invented",
                "updates/attempts/amp_skipped are per-epoch when telemetry is available; "
                "for CSV-only runs they are deltas of the CSV cumulative counters",
                "first_updates grad_*_l2 for watched parameters are the matching module bucket; "
                "per-parameter gradient norms are not present in v3_telemetry_v1",
                "deep checks are read-only fixed-batch diagnostics, not training steps",
            ],
        },
        "runs": summary_runs,
    }
    return training_rows, first_rows, diag_rows, mechanism_summary, columns


# --------------------------------------------------------------------------- table: performance.csv
PERFORMANCE_COLUMNS = [
    "scope", "run_id", "role", "condition", "head", "mode", "switch", "phase",
    "frames", "updates", "wall_seconds", "fps", "p50_ms", "p95_ms",
    "peak_allocated_bytes", "peak_reserved_bytes", "cache_hits", "computations",
    "source", "status", "notes",
]


def _perf_row(**values):
    row = {column: None for column in PERFORMANCE_COLUMNS}
    row.update(values)
    return row


def _first_value(mapping, keys):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            value = mapping[key]
            if isinstance(value, (bool, np.bool_)):
                continue
            if isinstance(value, (int, float, np.integer, np.floating)):
                number = _finite_float(value)
                if number is not None:
                    return number
            elif isinstance(value, str):
                number = _maybe_float(value)
                if number is not None:
                    return number
    return None


def _first_int(mapping, keys):
    value = _first_value(mapping, keys)
    if value is None or not float(value).is_integer():
        return None
    return int(value)


def _generic_benchmark_row(item, *, path, default_scope):
    meta = item.get("meta") if isinstance(item.get("meta"), Mapping) else {}
    frames = _first_int(item, ("frames", "timed_frames", "total_frames", "samples", "n_frames"))
    updates = _first_int(item, ("updates", "successful_updates", "optimizer_updates"))
    wall = _first_value(item, ("wall_seconds", "wall_s", "total_seconds", "seconds", "wall",
                               "elapsed_s", "time_s"))
    fps = _first_value(item, ("fps", "frames_per_s", "samples_per_s"))
    if fps is None and frames is not None and wall not in (None, 0):
        fps = float(frames) / float(wall)
    p50 = _first_value(item, ("p50_ms", "median_ms", "p50", "med_ms"))
    p95 = _first_value(item, ("p95_ms", "p95"))
    peak_alloc = _first_int(item, ("peak_allocated_bytes", "peak_gpu_bytes",
                                   "peak_allocated", "peak_bytes", "max_memory_allocated"))
    peak_res = _first_int(item, ("peak_reserved_bytes", "peak_reserved",
                                 "max_memory_reserved"))
    cache_hits = _first_int(item, ("cache_hits", "cache_hit", "hits", "dino_cache_hits"))
    computations = _first_int(item, ("computations", "cache_computations",
                                     "cache_misses", "dino_computations", "dino_encoder_calls"))
    scope = item.get("scope") or item.get("stage") or meta.get("scope") or default_scope
    run_id = (item.get("run_id") or item.get("run") or meta.get("run_id")
              or meta.get("run"))
    mode = (item.get("mode") or item.get("logging_mode") or meta.get("mode")
            or meta.get("logging"))
    if isinstance(mode, bool):
        mode = "logging=on" if mode else "logging=off"
    switch = item.get("switch") or item.get("name") or meta.get("switch") or meta.get("name")
    if isinstance(switch, bool):
        switch = "on" if switch else "off"
    notes_parts = []
    for key in ("purpose", "note", "notes", "evidence_scope", "device", "table"):
        value = item.get(key, meta.get(key))
        if value is not None and not isinstance(value, (Mapping, list, tuple)):
            notes_parts.append(f"{key}={value}")
    if isinstance(item.get("cache"), Mapping):
        notes_parts.append("cache=" + json.dumps(_json_safe(item["cache"]),
                                                 ensure_ascii=False, separators=(",", ":")))
    return _perf_row(
        scope=str(scope), run_id=str(run_id) if run_id is not None else None,
        role=item.get("role") or meta.get("role"),
        condition=item.get("condition") or meta.get("condition"),
        head=item.get("head"), mode=str(mode) if mode is not None else None,
        switch=str(switch) if switch is not None else None,
        phase=item.get("phase"), frames=frames, updates=updates, wall_seconds=wall,
        fps=fps, p50_ms=p50, p95_ms=p95, peak_allocated_bytes=peak_alloc,
        peak_reserved_bytes=peak_res, cache_hits=cache_hits, computations=computations,
        source=str(path), status="completed", notes="; ".join(notes_parts) or None)


def _benchmark_rows_from_payload(payload, path, *, default_scope="training"):
    rows = []
    if isinstance(payload, list):
        for item in payload:
            rows.extend(_benchmark_rows_from_payload(item, path, default_scope=default_scope))
        return rows
    if not isinstance(payload, Mapping):
        return rows
    meta = payload.get("meta") if isinstance(payload.get("meta"), Mapping) else {}
    if payload.get("table") == "update_benchmark":
        run_id = meta.get("run_id") or payload.get("run_id") or meta.get("run")
        logging_value = payload.get("logging")
        mode = meta.get("mode") or (
            f"logging={'on' if logging_value else 'off'}" if isinstance(logging_value, bool)
            else (str(logging_value) if logging_value is not None else None))
        for phase_name in ("timed", "warmup", "first_updates"):
            phase = payload.get(phase_name)
            if not isinstance(phase, Mapping):
                continue
            frames = _int_or_none(phase.get("samples"))
            updates = _int_or_none(phase.get("updates"))
            wall = _finite_float(phase.get("wall_s"))
            fps = _finite_float(phase.get("frames_per_s"))
            if fps is None and frames is not None and wall not in (None, 0):
                fps = frames / wall
            notes = [f"table=update_benchmark", f"phase={phase_name}"]
            for key in ("evidence_scope", "device", "purpose"):
                value = payload.get(key, meta.get(key))
                if value is not None and not isinstance(value, (Mapping, list, tuple)):
                    notes.append(f"{key}={value}")
            notes.append("p50/p95 not reported by update_benchmark")
            rows.append(_perf_row(
                scope=str(meta.get("scope") or "training"), run_id=str(run_id) if run_id else None,
                role=meta.get("role"), condition=meta.get("condition"), head=meta.get("head"),
                mode=str(mode) if mode is not None else None,
                switch=meta.get("switch") or f"update_benchmark:{phase_name}",
                phase=phase_name, frames=frames, updates=updates, wall_seconds=wall,
                fps=fps, p50_ms=None, p95_ms=None,
                peak_allocated_bytes=_int_or_none(phase.get("peak_allocated_bytes")),
                peak_reserved_bytes=_int_or_none(phase.get("peak_reserved_bytes")),
                cache_hits=None, computations=None, source=str(path),
                status="completed", notes="; ".join(notes)))
        return rows
    # Generic wrappers: {"phases": {...}} / {"modes": {...}} / {"benchmarks": [...]} / {"rows": [...]}
    for key in ("benchmarks", "rows", "results"):
        value = payload.get(key)
        if isinstance(value, list) and value and all(isinstance(item, Mapping) for item in value):
            for index, item in enumerate(value):
                merged = {**{k: v for k, v in payload.items() if k not in ("benchmarks", "rows", "results")},
                          **item}
                rows.extend(_benchmark_rows_from_payload(
                    merged, path, default_scope=default_scope))
            return rows
    for key in ("phases", "modes", "switches"):
        value = payload.get(key)
        if isinstance(value, Mapping) and value and all(
                isinstance(item, Mapping) for item in value.values()):
            for name, item in value.items():
                merged = {k: v for k, v in payload.items() if k != key}
                merged.update(item)
                merged.setdefault("switch", str(name))
                rows.extend(_benchmark_rows_from_payload(
                    merged, path, default_scope=default_scope))
            return rows
    # A plain probe.json is handled by _probe_performance_rows; skip it here.
    if payload.get("schema") == "gsrc_probe_v1":
        return rows
    rows.append(_generic_benchmark_row(payload, path=path, default_scope=default_scope))
    return rows


def _probe_performance_rows(payload, path):
    rows = []
    if not isinstance(payload, Mapping):
        return rows
    sections = payload.get("sections") if isinstance(payload.get("sections"), Mapping) else {}
    section = sections.get("9_memory_throughput")
    if not isinstance(section, Mapping):
        return rows
    if str(section.get("status") or "").lower() in ("pending", "not_applicable", "skipped"):
        return rows
    cache = section.get("cache") if isinstance(section.get("cache"), Mapping) else {}
    cache_hits = _int_or_none(cache.get("hits"))
    computations = _int_or_none(cache.get("computations"))
    dino_cache = section.get("dino_cache")
    mode = f"dino_cache={'on' if dino_cache else 'off'}" if dino_cache is not None else "probe"
    common_notes = []
    for key in ("status", "device", "gpu_claimed", "formal_benchmark", "subset"):
        if key in section:
            common_notes.append(f"{key}={section[key]}")
    if cache:
        common_notes.append("cache=" + json.dumps(_json_safe(cache), ensure_ascii=False,
                                                  separators=(",", ":")))

    def add_conditions(block, mode_label, prefix=""):
        if not isinstance(block, Mapping):
            return
        conditions = block.get("conditions") if isinstance(block.get("conditions"), Mapping) else None
        if conditions is None:
            conditions = {prefix or "clean": block}
        for condition, data in conditions.items():
            if not isinstance(data, Mapping):
                continue
            frames = _int_or_none(data.get("timed_frames", data.get("frames")))
            fps = _finite_float(data.get("frames_per_s"))
            wall = (float(frames) / fps) if (frames is not None and fps not in (None, 0)) else None
            notes = list(common_notes)
            for key in ("mean_ms", "max_ms", "event_ms_all", "memory_probe_peak_allocated_bytes",
                        "memory_probe_peak_reserved_bytes", "fragments", "points",
                        "dino_encoder_calls", "dino_calls_per_frame"):
                if data.get(key) is not None:
                    notes.append(f"{key}={data[key]}")
            rows.append(_perf_row(
                scope="probe", run_id=None, role=None, condition=str(condition),
                head=None, mode=str(mode_label), switch=str(condition), phase="timed",
                frames=frames, updates=None, wall_seconds=wall, fps=fps,
                p50_ms=_finite_float(data.get("p50_ms")),
                p95_ms=_finite_float(data.get("p95_ms")),
                peak_allocated_bytes=_int_or_none(data.get("peak_allocated_bytes")),
                peak_reserved_bytes=_int_or_none(data.get("peak_reserved_bytes")),
                cache_hits=cache_hits, computations=computations, source=str(path),
                status="completed", notes="; ".join(notes) or None))
    add_conditions(section, mode)
    if isinstance(section.get("baseline"), Mapping):
        add_conditions(section["baseline"], "baseline",
                       prefix="baseline")
    return rows


def _discover_benchmark_files(inputs):
    files = []
    run_root = inputs["run_root"]
    bench_dir = run_root / "benchmarks" if run_root is not None else None
    if bench_dir is not None and bench_dir.is_dir():
        files.extend(sorted(bench_dir.rglob("*.json")))
    for run_id, spec in inputs["runs"].items():
        run_dir = Path(spec["run_dir"])
        for candidate in (run_dir / "benchmark.json",):
            if candidate.is_file():
                files.append(candidate)
        for sub in ("benchmarks", "probe"):
            directory = run_dir / sub
            if directory.is_dir():
                files.extend(sorted(directory.glob("*benchmark*.json")))
    seen, out = set(), []
    for path in files:
        key = str(Path(path).resolve())
        if key in seen:
            continue
        seen.add(key)
        out.append(Path(path).resolve())
    return out


def build_performance_table(evals, run_rows, inputs, notes):
    rows = []
    runs_by_id = {row["run_id"]: row for row in run_rows}
    # ---- training / validation timing from epochs.csv + telemetry samples
    for run_id, spec in inputs["runs"].items():
        run_dir = Path(spec["run_dir"])
        run_row = runs_by_id.get(run_id, {})
        _, epoch_rows, _, _ = _read_csv_table(run_dir / "epochs.csv")
        epoch_rows = [row for row in epoch_rows if row.get("__bad__") is None]
        train_seconds = [_maybe_float(row.get("train_seconds")) for row in epoch_rows]
        val_seconds = [_maybe_float(row.get("val_seconds")) for row in epoch_rows]
        train_seconds = [value for value in train_seconds if value is not None]
        val_seconds = [value for value in val_seconds if value is not None]
        val_frames = [_maybe_int(row.get("val_frames")) for row in epoch_rows]
        val_frames = [value for value in val_frames if value is not None]
        peaks = []
        for row in epoch_rows:
            peak = None
            for key in sorted([key for key in row if key.startswith("peak_bytes_rank")],
                              key=_natural_key):
                peak = _maybe_int(row.get(key))
                if peak is not None:
                    break
            if peak is not None:
                peaks.append(peak)
        telemetry_records, _, _ = _read_jsonl(run_dir / "telemetry_epochs.jsonl")
        samples = [_int_or_none(record.get("samples")) for record in telemetry_records
                   if _int_or_none(record.get("epoch")) is not None]
        samples = [value for value in samples if value is not None]
        status = "completed" if run_row.get("training_status") in (
            "completed", "completed_short_run", "reused") else "partial"
        if train_seconds:
            wall = float(sum(train_seconds))
            frames = int(sum(samples)) if samples else None
            rows.append(_perf_row(
                scope="training", run_id=run_id, mode="train", switch="train",
                phase="all_epochs", frames=frames, updates=run_row.get("updates"),
                wall_seconds=wall,
                fps=((frames / wall) if frames is not None and wall > 0 else None),
                p50_ms=None, p95_ms=None,
                peak_allocated_bytes=(max(peaks) if peaks else None),
                peak_reserved_bytes=None, cache_hits=None, computations=None,
                source=str(run_dir / "epochs.csv"),
                status=status,
                notes=(f"wall=sum(train_seconds) over {len(train_seconds)} epochs; "
                       "validation excluded; peak= max(peak_bytes_rank0); "
                       f"training_status={run_row.get('training_status')}")))
        if val_seconds:
            wall = float(sum(val_seconds))
            frames = int(sum(val_frames)) if val_frames else None
            rows.append(_perf_row(
                scope="training", run_id=run_id, mode="validation", switch="val",
                phase="all_epochs", frames=frames, updates=None, wall_seconds=wall,
                fps=((frames / wall) if frames is not None and wall > 0 else None),
                p50_ms=None, p95_ms=None, peak_allocated_bytes=None,
                peak_reserved_bytes=None, cache_hits=None, computations=None,
                source=str(run_dir / "epochs.csv"), status=status,
                notes=(f"wall=sum(val_seconds) over {len(val_seconds)} epochs; "
                       "ordinary validation timing (not final eval)")))

    # ---- final eval timing / peak from fused receipts
    for record in evals:
        fused = record.get("fused") or {}
        if not fused.get("available"):
            continue
        timing = record.get("timing") if isinstance(record.get("timing"), Mapping) else {}
        frames = _int_or_none(timing.get("frames"))
        if frames is None:
            frames = record.get("frames")
        wall = _finite_float(timing.get("total_seconds"))
        p50 = _finite_float(timing.get("median_ms"))
        if p50 is None:
            p50 = _finite_float(timing.get("p50_ms"))
        p95 = _finite_float(timing.get("p95_ms"))
        mean_ms = _finite_float(timing.get("mean_ms"))
        status = record["status"] if wall is not None else "partial"
        note_bits = [f"tta={record['tta']}", "scope=eval fused receipt timing"]
        if mean_ms is not None:
            note_bits.append(f"mean_ms={mean_ms}")
        if record["status"] == "reused":
            note_bits.append("reused E02 baseline receipt timing")
        if wall is None:
            note_bits.append("summary.timing missing")
        rows.append(_perf_row(
            scope="eval", run_id=record["run_id"], role=record["role"],
            condition=record["condition"], head="fused", mode="tta1", switch="tta1",
            phase="eval", frames=frames, updates=None, wall_seconds=wall,
            fps=((frames / wall) if frames is not None and wall not in (None, 0) else None),
            p50_ms=p50, p95_ms=p95,
            peak_allocated_bytes=record.get("peak_gpu_bytes"),
            peak_reserved_bytes=None, cache_hits=None, computations=None,
            source=record["fused_path"], status=status,
            notes="; ".join(note_bits)))

    # ---- probe.json section 9 (from manifest probe paths / --probe)
    probe_benchmark_count = 0
    for entry in inputs["probe_entries"]:
        meta = entry.get("meta") or {}
        path = Path(entry["path"])
        targets = []
        if path.is_dir():
            candidate = path / "probe.json"
            if candidate.is_file():
                targets.append(candidate)
            targets.extend(sorted(path.glob("*benchmark*.json")))
        elif path.is_file():
            targets.append(path)
        for target in targets:
            try:
                payload = _read_json_file(target)
            except Exception:
                continue
            if isinstance(payload, Mapping) and payload.get("schema") == "gsrc_probe_v1":
                probe_rows = _probe_performance_rows(payload, target)
                for row in probe_rows:
                    if not row.get("run_id"):
                        row["run_id"] = meta.get("run_id")
                    if not row.get("role"):
                        row["role"] = meta.get("role")
                rows.extend(probe_rows)
                probe_benchmark_count += len(probe_rows)
            else:
                bench_rows = _benchmark_rows_from_payload(
                    payload, target,
                    default_scope="probe" if "probe" in target.name.lower() else "training")
                for row in bench_rows:
                    if row.get("run_id") is None:
                        row["run_id"] = meta.get("run_id")
                rows.extend(bench_rows)
                probe_benchmark_count += len(bench_rows)

    # ---- optional benchmark.json files under run_root/benchmarks and run dirs
    for path in _discover_benchmark_files(inputs):
        try:
            payload = _read_json_file(path)
        except Exception as error:
            notes.append(f"benchmark 文件不可读 {path}: {type(error).__name__}: {error}")
            continue
        if isinstance(payload, Mapping) and payload.get("schema") == "gsrc_probe_v1":
            continue
        default_scope = "probe" if "probe" in str(path).lower() else "training"
        bench_rows = _benchmark_rows_from_payload(payload, path, default_scope=default_scope)
        for row in bench_rows:
            if not row.get("run_id"):
                # derive run_id only from an exact run_id equal to a directory name on the path
                for part in path.parts:
                    if part in inputs["runs"]:
                        row["run_id"] = part
                        break
        rows.extend(bench_rows)
        probe_benchmark_count += len(bench_rows)

    # ---- pending placeholders so absent scopes are explicit, never silent
    scopes_present = {row["scope"] for row in rows}
    if "training" not in scopes_present:
        rows.append(_perf_row(
            scope="training", mode="train", status="pending", source=None,
            notes="未发现 epochs.csv 的 train_seconds/val_seconds；训练性能 pending（未执行或未同步）"))
    if "eval" not in scopes_present:
        rows.append(_perf_row(
            scope="eval", mode="tta1", status="pending", source=None,
            notes="无已完成 fused receipt 的 timing/peak；终评性能 pending"))
    if not any(row["scope"] == "probe" for row in rows) and probe_benchmark_count == 0:
        rows.append(_perf_row(
            scope="probe", mode="probe", status="pending", source=None,
            notes="未发现 benchmark.json / probe.json 的吞吐缓存统计；probe/benchmark 性能 pending"))
    return rows


# --------------------------------------------------------------------------- report helpers
def _fmt(value, digits=3, signed=False):
    number = _finite_float(value)
    if number is None:
        return "—"
    return f"{number:+.{digits}f}" if signed else f"{number:.{digits}f}"


def _fmt_rate(value):
    number = _finite_float(value)
    return "—" if number is None else f"{number:.3f}"


def _fmt_int(value):
    number = _int_or_none(value)
    return "—" if number is None else str(number)


def _md_table(headers, rows):
    def clean(cell):
        return str(cell).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(clean(item) for item in headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(clean(item) for item in row) + " |")
    return "\n".join(lines)


def _status_text(status):
    return {
        "completed": "completed", "reused": "reused（复用 E02）", "pending": "pending/未执行",
        "missing": "missing（回执缺失）", "failed": "failed", "partial": "partial（不完整）",
        "rejected": "rejected（被拒绝）", "available": "available",
    }.get(str(status), str(status))


def _coverage(evals, head_rows, run_rows):
    status_counts = {}
    for record in evals:
        status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1
    matrix_complete_fused = sum(1 for record in evals
                                if (record.get("fused") or {}).get("matrix_complete"))
    matrix_complete_point = sum(1 for record in evals
                                if (record.get("point_head") or {}).get("matrix_complete"))
    fused_consistent = [record["key"] for record in evals
                        if (record.get("fused") or {}).get("metric_consistent") is False]
    point_consistent = [record["key"] for record in evals
                        if (record.get("point_head") or {}).get("metric_consistent") is False]
    frames_warnings = [record["key"] for record in evals
                       if record.get("frames") is not None and record["frames"] != EXPECTED_FRAMES]
    closed_present = [record["key"] for record in evals if record["closed_receipt_present"]]
    closed_mismatch = [record["key"] for record in evals
                       if record["closed_matches_point"] is False]
    reused_keys = [record["key"] for record in evals if record["status"] == "reused"]
    fused_available = status_counts.get("completed", 0) + status_counts.get("reused", 0)
    point_available = sum(1 for row in head_rows
                          if row["head"] == "point_head" and row["status"] in ("completed", "reused"))
    closed_available = sum(1 for row in head_rows
                           if row["head"] == "closed_vision"
                           and row["status"] in ("completed", "reused"))
    return {
        "logical_expected": len(evals),
        "logical_standard_expected": int(GSRC.EXPECTED_STANDARD_EVALS),
        "logical_stress_expected": int(GSRC.EXPECTED_STRESS_EVALS),
        "logical_completed": int(status_counts.get("completed", 0)),
        "logical_reused": int(status_counts.get("reused", 0)),
        "logical_available": int(fused_available),
        "logical_pending": int(status_counts.get("pending", 0)),
        "logical_missing": int(status_counts.get("missing", 0)),
        "logical_failed": int(status_counts.get("failed", 0)),
        "logical_standard_available": sum(
            1 for record in evals if record["condition"] in STANDARD_CONDITIONS
            and record["status"] in ("completed", "reused")),
        "logical_stress_available": sum(
            1 for record in evals if record["condition"] in STRESS_CONDITIONS
            and record["status"] in ("completed", "reused")),
        "head_rows": len(head_rows),
        "head_rows_expected": len(evals) * len(HEADS),
        "fused_available": int(fused_available),
        "point_head_available": int(point_available),
        "closed_vision_mirrored_available": int(closed_available),
        "closed_vision_independent": False,
        "closed_vision_receipts_present": len(closed_present),
        "closed_vision_receipt_mismatches": closed_mismatch,
        "matrix_complete_fused": matrix_complete_fused,
        "matrix_complete_point_head": matrix_complete_point,
        "metric_inconsistent_fused": fused_consistent,
        "metric_inconsistent_point_head": point_consistent,
        "frames_mismatch": frames_warnings,
        "reused_keys": reused_keys,
        "per_run": {row["run_id"]: {
            "eval_fused_completed": row["eval_fused_completed"],
            "eval_fused_expected": row["eval_fused_expected"],
            "eval_fused_new_completed": row["eval_fused_new_completed"],
            "eval_fused_reused": row["eval_fused_reused"],
            "eval_standard_completed": row["eval_standard_completed"],
            "eval_standard_expected": row["eval_standard_expected"],
            "eval_stress_completed": row["eval_stress_completed"],
            "eval_stress_expected": row["eval_stress_expected"],
        } for row in run_rows},
    }


def _effect_category_table(effect_rows, categories, title, generated_at=None):
    subset = [row for row in effect_rows if row["judgment_category"] in categories]
    table_rows = []
    for row in subset:
        ok = row["status"] == "completed"
        table_rows.append([
            row["comparison"], row["seed_name"], row["role"], row["condition"],
            _fmt(row["candidate_miou"]) if ok else "—",
            _fmt(row["reference_miou"]) if ok else "—",
            _fmt(row["delta_pp"], signed=True) if ok else "—",
            _fmt(row["boot_mean"], signed=True) if ok else "—",
            (f"[{_fmt(row['ci_low'], signed=True)}, {_fmt(row['ci_high'], signed=True)}]"
             if ok and row["ci_low"] is not None else "—"),
            _fmt(row["loo_min_delta_pp"], signed=True) if ok else "—",
            (str(row["worst_scene"])[:10] if ok and row["worst_scene"] else "—"),
            (f"{row['blocks_positive']}/{row['blocks_total']}"
             if ok and row["blocks_positive"] is not None else "—"),
            _status_text(row["status"]),
        ])
    headers = ["比较", "seed", "role", "condition", "候选 mIoU", "参照 mIoU", "Δpp",
               "bootstrap 均值", "95% CI（pp）", "LOO 最小 Δpp", "最差场景", "正块",
               "状态"]
    if not table_rows:
        return f"### {title}\n\n（无对应比较行）\n"
    return f"### {title}\n\n" + _md_table(headers, table_rows) + "\n"


def build_report(*, inputs, evals, run_rows, effect_rows, class_rows, region_rows,
                 strata_rows, special_rows, pair_rows, mech_training, first_rows, diag_rows,
                 mech_summary, perf_rows, coverage, generated_at, notes, outputs):
    lines = []
    add = lines.append
    add("# GSRC 统一机制 / 性能分析报告")
    add("")
    add(f"- 生成时间：{generated_at}；分析版本：`{ANALYSIS_VERSION}`。")
    add(f"- 输入：`--run-root` = `{inputs['run_root']}`；`--results-manifest` = "
        f"`{inputs['manifest_path'] if inputs['manifest_path'] is not None else '（未提供）'}`。")
    add(f"- pairs 证据路径 {len(inputs['pair_entries'])} 个；probe 证据路径 "
        f"{len(inputs['probe_entries'])} 个。")
    add("- 本报告只读取本地回执/日志；不启动训练、评测、服务器或网络操作。"
        "所有缺失项保持 `pending/未执行` 或空值，不作推断。")
    add("")
    add("## 1. 覆盖与回执完整性")
    add("")
    add(f"- 逻辑评测（run × role × tta1 × condition）：预期 **{coverage['logical_expected']}** "
        f"（标准 {coverage['logical_standard_expected']} + 压力 {coverage['logical_stress_expected']}）。"
        f"可用 fused receipt **{coverage['logical_available']}/{coverage['logical_expected']}**："
        f"新完成 `completed` {coverage['logical_completed']}，复用 E02 `reused` "
        f"{coverage['logical_reused']}，`pending` {coverage['logical_pending']}，"
        f"`missing` {coverage['logical_missing']}，`failed` {coverage['logical_failed']}。")
    add(f"- 其中标准条件可用 {coverage['logical_standard_available']}/"
        f"{coverage['logical_standard_expected']}，压力条件可用 "
        f"{coverage['logical_stress_available']}/{coverage['logical_stress_expected']}。")
    add(f"- 头级表 `eval_heads.csv`：{coverage['head_rows']}/{coverage['head_rows_expected']} 行；"
        f"fused 可用 {coverage['fused_available']}，point_head 可用 "
        f"{coverage['point_head_available']}；closed_vision 为 point_head 的副本"
        f"（镜像 {coverage['closed_vision_mirrored_available']} 行，"
        f"**独立证据=false，不计入独立证据**）。")
    add(f"- 场景矩阵完整（150 个唯一场景、非负整数 16×16）：fused "
        f"{coverage['matrix_complete_fused']}/{coverage['logical_available']}，point_head "
        f"{coverage['matrix_complete_point_head']}/{coverage['point_head_available']}。"
        "指标由场景矩阵按 F05a `record.scores` 重算；与回执 reported 值不一致的 fused 条数 "
        f"{len(coverage['metric_inconsistent_fused'])}，point_head 条数 "
        f"{len(coverage['metric_inconsistent_point_head'])}。")
    if coverage["frames_mismatch"]:
        add(f"- 警告：以下回执 `frames != {EXPECTED_FRAMES}`：" +
            "、".join(f"`{key}`" for key in coverage["frames_mismatch"]))
    if coverage["closed_vision_receipt_mismatches"]:
        add("- 警告：以下 closed_vision 回执与 point_head 不一致（仍按设计视为副本）：" +
            "、".join(f"`{key}`" for key in coverage["closed_vision_receipt_mismatches"]))
    add("")
    run_table = []
    for row in run_rows:
        run_table.append([
            row["run_id"], row["variant"], row["seed_name"],
            _status_text(row["training_status"]),
            f"{row['eval_fused_completed']}/{row['eval_fused_expected']}",
            f"{row['eval_standard_completed']}/{row['eval_standard_expected']}",
            f"{row['eval_stress_completed']}/{row['eval_stress_expected']}",
            row["best_epoch"] if row["best_epoch"] is not None else "—",
            _fmt(row["best_val_miou"], 3),
            row["updates"] if row["updates"] is not None else "—",
            row["baseline_resolution"] or "—",
        ])
    add(_md_table(["run", "variant", "seed", "训练状态", "fused 可用/预期", "标准", "压力",
                   "best_epoch", "best val mIoU", "updates", "基线解析"], run_table))
    add("")
    add("## 2. 基线解析")
    add("")
    baseline_rows = []
    for row in run_rows:
        if row["variant"] != "B0":
            continue
        reused = [record for record in evals if record["run_id"] == row["run_id"]
                  and record["status"] == "reused"]
        evidence_ids = sorted({str(record["evidence_run_id"]) for record in reused})
        baseline_rows.append([
            row["run_id"], row["seed_name"], _status_text(row["training_status"]),
            "是" if row["completion_receipt_present"] else "否",
            row["best_weight_hash"][:12] + "…" if row["best_weight_hash"] else "—",
            f"{row['eval_fused_completed']}/{row['eval_fused_expected']}",
            f"{len(reused)} 条 reused" + (f"；evidence_run_id={','.join(evidence_ids)}"
                                          if evidence_ids else ""),
        ])
    add(_md_table(["B0 run", "seed", "训练状态", "completion 回执", "best 权重哈希前 12 位",
                   "fused 可用", "终评来源"], baseline_rows))
    add("")
    add("- B0 为直接基线；`reused` 的 E02 回执仅通过 manifest 的 `summary_path` 读取，并逐行标记 "
        "`source=e02_reused`。`B0-J` 是 J 训练对照，不当作直接基线。")
    add("- clean 是正常精度判断；yaw_p1/yaw_m1（以及压力扰动）是鲁棒性判断；"
        "only_front/none 是缺图安全判断。**三类不合并为单一总分。**")
    add("")
    add("## 3. 预定义配对效应（fused 主头）")
    add("")
    add(f"- 统计口径：150 场景整数矩阵；Δpp 为候选减参照的精确有理数 mIoU 差；逐场景配对 "
        f"bootstrap 使用新 `numpy.random.Generator(PCG64({BOOTSTRAP_SEED}))`，共享场景索引，"
        f"2000 次有放回抽 150 场景，取 2.5/97.5 百分位；LOO 为总和矩阵减去该场景后重算的"
        f"最小 Δpp；5 个固定块为 token 排序后以新 `PCG64({BLOCK_SHUFFLE_SEED})` 重置排列、"
        "依次 30 个场景。")
    add("- bootstrap 区间只描述**场景抽样不确定性**（探索性），不是多种子训练显著性检验；"
        "所有比较均为单次训练权重。")
    effect_status = {}
    for row in effect_rows:
        effect_status[row["status"]] = effect_status.get(row["status"], 0) + 1
    standard_effect_rows = sum(1 for row in effect_rows
                               if row["condition"] in STANDARD_CONDITIONS)
    stress_effect_rows = sum(1 for row in effect_rows
                             if row["condition"] in STRESS_CONDITIONS)
    add(f"- 比较行共 {len(effect_rows)}（标准 11 组比较 × 2 角色 × 5 条件 = "
        f"{standard_effect_rows}；压力 24；其中 11 组 = F9/D5 对 B0 的 s1,s2、D5 对 F9 的 s1,s2、"
        f"F5 对 B0、D5MidKey 对 D5、B0J 对 B0、D5J 对 D5、D5J 对 B0J）。状态：" + "，".join(
        f"{_status_text(key)} {value}" for key, value in sorted(effect_status.items())) + "。")
    add("- `blocks_positive` 仅对 150 场景完整比较计算（5 块中 Δ>0 的块数）；"
        "`partial` / `pending` 行所有统计量为空，不编造。")
    add("")
    add(_effect_category_table(effect_rows, {"normal_accuracy"},
                               "3.1 正常精度（clean）"))
    add(_effect_category_table(effect_rows, {"missing_image_safety"},
                               "3.2 缺图安全（only_front / none）"))
    add(_effect_category_table(effect_rows, {"robustness"},
                               "3.3 鲁棒性（yaw_p1 / yaw_m1 及压力条件；压力仅 s1-last B0/F9/D5）"))
    add("## 4. 重点类逐类效应（clean，候选−参照；pp）")
    add("")
    focus_order = list(FOCUS_CLASSES)
    class_lookup = {}
    for row in class_rows:
        class_lookup[(row["comparison"], row["candidate_run"], row["role"],
                      row["condition"], row["class_name"])] = row
    focus_keys = []
    seen_focus = set()
    for row in effect_rows:
        if row["condition"] != "clean":
            continue
        key = (row["comparison"], row["candidate_run"], row["role"], row["seed_name"])
        if key not in seen_focus:
            seen_focus.add(key)
            focus_keys.append((key, row))
    focus_table = []
    for (comparison, candidate_run, role, seed_name), effect in focus_keys:
        values = []
        any_value = False
        for class_name in focus_order:
            entry = class_lookup.get((comparison, candidate_run, role, "clean", class_name))
            if entry is not None and entry["delta_pp"] is not None and effect["status"] == "completed":
                values.append(_fmt(entry["delta_pp"], signed=True))
                any_value = True
            else:
                values.append("—")
        focus_table.append([
            comparison, seed_name, role, *values,
            _status_text(effect["status"]),
        ])
    add(_md_table(["比较", "seed", "role", *focus_order, "状态"], focus_table))
    add("")
    add("- 空并集类 IoU 记 null，逐类 Δ 按 mIoU 的 0 约定计算；全部 16 类 × 所有比较/条件的"
        "逐类 IoU 与 Δ 见 `class_effects.csv`。重点类仅作描述，不在此处替代决策/保护规则。")
    add("")
    add("## 5. 特殊场景混淆（两个 token 永不剔除；全场 mIoU 仍为 150 场景）")
    add("")
    add("特殊 token：`afd73f70ff7d46d6b772d341c08e31a5`、"
        "`01452fbfbf4543af8acdfd3e8a1ee806`。下表为 clean 的 fused 场景结果"
        "（`truck→construction_vehicle` 为场景混淆矩阵行 truck、列 construction_vehicle 的计数）；"
        "全部条件（含 only_front/none/yaw/stress）见 `special_scenes.csv`。")
    add("")
    special_table = []
    for row in special_rows:
        if row["condition"] != "clean":
            continue
        special_table.append([
            row["run_id"], row["role"], row["scene_token"][:10],
            _fmt(row.get("scene_miou_fused")), _fmt(row.get("scene_miou_point_head")),
            _fmt(row.get("delta_vs_B0_pp"), signed=True),
            _fmt(row.get("truck_iou"), 2), _fmt(row.get("construction_vehicle_iou"), 2),
            _fmt_int(row.get("truck_to_construction_vehicle")),
            _fmt_int(row.get("construction_vehicle_to_truck")),
            _status_text(row["status"]),
        ])
    add(_md_table(["run", "role", "特殊场景", "fused 场景 mIoU", "point_head 场景 mIoU",
                   "Δ vs B0", "truck IoU", "constr. veh. IoU", "truck→CV", "CV→truck",
                   "状态"], special_table))
    add("")
    add("## 6. 同点改判四格与条件率")
    add("")
    add("- 口径：`wc=wrong_to_right`，`cw=right_to_wrong`，"
        "`ww=wrong_to_other_wrong+wrong_stays_wrong`，`cc=valid−wc−cw−ww`，"
        "`valid=labelled_points`；硬校验为非负整数且 `cc+wc+cw+ww==valid`。"
        "`net=wc−cw`，`net_rate=(wc−cw)/valid`；"
        "`rescue_rate=wc/(wc+ww)`（基线错的条件救回率），"
        "`harm_rate=cw/(cc+cw)`（基线对的条件误伤率）。**两个分母不同，分别报告，绝不相减。**")
    add("- 同权重 fused_vs_point_head 的 `cc/wc/cw/ww` 只来自回执 `comparison.transitions`"
        "（同一次前向的真实逐点计数）；不能由混淆矩阵反推。")
    add("")
    same_rows = [row for row in pair_rows
                 if row["evidence_type"] == "same_weight_fused_vs_point_head"
                 and row["condition"] == "clean"]
    same_table = []
    for row in same_rows:
        ok = row["status"] == "completed"
        same_table.append([
            row["run_id"], row["role"], row["condition"],
            _fmt_int(row["cc"]) if ok else "—", _fmt_int(row["wc"]) if ok else "—",
            _fmt_int(row["cw"]) if ok else "—", _fmt_int(row["ww"]) if ok else "—",
            _fmt_int(row["valid"]) if ok else "—", _fmt_int(row["net"]) if ok else "—",
            _fmt_rate(row["net_rate"]) if ok else "—",
            (f"{_fmt_rate(row['rescue_rate'])}（{row['rescue_denominator']}）" if ok else "—"),
            (f"{_fmt_rate(row['harm_rate'])}（{row['harm_denominator']}）" if ok else "—"),
            _status_text(row["status"]),
        ])
    add("### 6.1 同权重 fused vs point_head（clean；全部条件见 CSV）")
    add("")
    add(_md_table(["run", "role", "condition", "cc", "wc", "cw", "ww", "valid", "net",
                   "net_rate", "rescue_rate（wc+ww）", "harm_rate（cc+cw）", "状态"],
                  same_table))
    add("")

    def _pair_evidence_section(title, evidence_type, placeholder_note):
        rows = [row for row in pair_rows if row["evidence_type"] == evidence_type]
        completed = [row for row in rows if row["status"] == "completed"]
        rejected = [row for row in rows if row["status"] == "rejected"]
        add(f"### {title}")
        add("")
        if not completed:
            add(f"- 状态：**pending/未执行**（{placeholder_note}）。" +
                (f" 被拒绝证据 {len(rejected)} 条。" if rejected else ""))
            add("")
            return
        table = []
        for row in completed:
            table.append([
                f"{row['candidate_run'] or row['candidate']} vs "
                f"{row['reference_run'] or row['reference']}",
                row["role"] or "—", row["condition"] or "—", row["partition"],
                _fmt_int(row["cc"]), _fmt_int(row["wc"]), _fmt_int(row["cw"]),
                _fmt_int(row["ww"]), _fmt_int(row["valid"]), _fmt_int(row["net"]),
                _fmt_rate(row["net_rate"]),
                f"{_fmt_rate(row['rescue_rate'])}（{row['rescue_denominator']}）",
                f"{_fmt_rate(row['harm_rate'])}（{row['harm_denominator']}）",
                Path(str(row["evidence_path"] or "")).name if row["evidence_path"] else "—",
            ])
        add(_md_table(["候选 vs 参照", "role", "condition", "partition", "cc", "wc", "cw",
                       "ww", "valid", "net", "net_rate", "rescue_rate（wc+ww）",
                       "harm_rate（cc+cw）", "证据文件"], table))
        if rejected:
            add("")
            add(f"- 被拒绝的证据 {len(rejected)} 条：" + "；".join(
                f"`{Path(str(row['evidence_path'] or '')).name}`: {row['note']}"
                for row in rejected))
        add("")
    _pair_evidence_section(
        "6.2 跨模型 candidate vs baseline（同点配对）",
        "cross_model_candidate_vs_baseline",
        "未提供真实 `v3_pairing_v1` PairAccumulator 证据；不从混淆矩阵推导")
    _pair_evidence_section(
        "6.3 active vs forced_center（同权重 probe 反事实）",
        "active_vs_forced_center",
        "未提供 probe 的 active_vs_forced_center PairAccumulator 证据")
    add("- 条件率单独汇总见 `conditional_rates.csv`；按分区（all/front/other/outside/overlap）"
        "的完整四格见 `pairs_transitions.csv`。`overlap` 非互斥、不是第四个区域。")
    add("")
    add("## 7. 机制训练证据")
    add("")
    mech_table = []
    any_mech = False
    for run_id, run_summary in mech_summary["runs"].items():
        logs = run_summary["logs"]
        epoch_available = len(run_summary["epochs_available"])
        if epoch_available:
            any_mech = True
        deep = run_summary["diagnostics"]["deep_check_status_by_due_epoch"]
        deep_text = "；".join(f"e{k}:{v}" for k, v in deep.items())
        first_info = run_summary["first_updates"]
        mech_table.append([
            run_id, _status_text(run_summary["training_status"]),
            f"{epoch_available}/50",
            _fmt(run_summary["train_seconds_sum"], 1) if run_summary["train_seconds_sum"] is not None else "—",
            _fmt_int(run_summary["peak_bytes_max"]),
            str(first_info["records"]) + (f"（updates={','.join(map(str, first_info['updates']))}）"
                                          if first_info["updates"] else ""),
            ({True: "passed", False: "FAILED", None: "—"}[first_info["frozen_all_passed"]]
             if first_info["frozen_all_passed"] in (True, False, None) else "—"),
            deep_text,
            _fmt(run_summary["gate_mean"]["latest"], 4),
            _fmt(run_summary["gsrc_scalar_latest"].get("gsrc_lambda_mean"), 4),
            _fmt(run_summary["gsrc_scalar_latest"].get("gsrc_center_weight_mean"), 4),
            _fmt(run_summary["gsrc_scalar_latest"].get("gsrc_entropy_mean"), 4),
        ])
    add(_md_table(["run", "训练状态", "轮记录可用", "train_seconds 合计", "peak bytes",
                   "first_updates 条数", "冻结审计", "深检状态（epoch 5/15/30/50）",
                   "gate 均值(最新轮)", "λ 均值(最新轮)", "中心权重(最新轮)", "熵(最新轮)"],
                  mech_table))
    add("")
    if not any_mech:
        add("- **机制训练日志 pending/未执行**：10 个 run 均未发现可用的逐轮 telemetry/epochs 记录；"
            "不填充 loss、LR、验证指标或 GSRC 标量。")
    else:
        add("- 逐轮表 `mechanism_training.csv` 只写入实际存在的轮记录；缺失轮不补值。"
            "损失均值来自 `telemetry_epochs.jsonl`（缺失时回退 `epochs.csv`），验证指标/耗时/峰值来自 "
            "`epochs.csv`（若存在）；LR 为各参数组实际值 `lr_g*`。")
        add("- GSRC 标量（lambda、center weight、entropy、depth support、offset abs mean/p90、"
            "saturation、pairwise distance、overlap、valid candidates、sem/geo/pos scales、"
            "gate increment 等）逐轮均值见 `mechanism_training.csv` 与 `mechanism_summary.json`。"
            "`gate_mean` 是 F05a 修正掩码内门的均值。")
    add("- `mechanism_first_updates.csv`：前 5 次成功更新的 pre/post-unscale 梯度范数（逐模块，"
        "`row_kind=module` 或被 watched 参数匹配的模块桶）、参数 `update_l2`/`changed`（仅 watched 参数）、"
        "实际 LR 组、冻结审计；首更探针本身不含逐参数梯度范数，故 watched 行的 grad_*_l2 为匹配模块桶值"
        "（`grad_scope=module:…`），无匹配则 null。")
    add("- `mechanism_diagnostics.csv`：固定 epoch 深检的双头梯度范数/点积/余弦、加权和核对、"
        "冻结/隔离只读标记、失败或缺失原因，以及 no-image 恒等探针结果。")
    deep_counts = {}
    for run_summary in mech_summary["runs"].values():
        for status in run_summary["diagnostics"]["deep_check_status_by_due_epoch"].values():
            deep_counts[status] = deep_counts.get(status, 0) + 1
    add("- 深检到期 epoch（5/15/30/50）状态合计：" + "，".join(
        f"{key} {value}" for key, value in sorted(deep_counts.items())) +
        "（每个 run 4 个到期点，共 40 个）。")
    add("")
    add("## 8. 性能 / 资源")
    add("")
    perf_training = [row for row in perf_rows if row["scope"] == "training"
                     and row["status"] != "pending"]
    perf_eval = [row for row in perf_rows if row["scope"] == "eval"
                 and row["status"] in ("completed", "reused")]
    perf_other = [row for row in perf_rows if row["scope"] not in ("training", "eval")
                  and row["status"] != "pending"]
    add(f"- 训练/验证耗时行 {len(perf_training)}；终评 timing/peak 行 {len(perf_eval)}；"
        f"probe/benchmark 行 {len(perf_other)}。")
    if perf_training:
        add("")
        add(_md_table(["run", "mode", "phase", "frames", "updates", "wall s", "fps",
                       "peak bytes", "状态", "备注"],
                      [[row["run_id"], row["mode"], row["phase"], _fmt_int(row["frames"]),
                        _fmt_int(row["updates"]), _fmt(row["wall_seconds"], 2),
                        _fmt(row["fps"], 2), _fmt_int(row["peak_allocated_bytes"]),
                        row["status"], row["notes"]] for row in perf_training]))
    else:
        add("- 训练/验证性能：**pending/未执行**（未发现 `epochs.csv` 的 train_seconds/val_seconds）。")
    if perf_eval:
        wall_values = [_finite_float(row["wall_seconds"]) for row in perf_eval]
        wall_values = [value for value in wall_values if value is not None]
        peak_values = [_int_or_none(row["peak_allocated_bytes"]) for row in perf_eval]
        peak_values = [value for value in peak_values if value is not None]
        add("")
        add(f"- 终评 timing 来自 fused receipt 的 `timing`：有 wall 的 {len(wall_values)} 条，"
            f"wall 合计 {_fmt(sum(wall_values), 1) if wall_values else '—'} s；"
            f"峰值显存最大 {_fmt_int(max(peak_values) if peak_values else None)} bytes"
            "（`peak_gpu_bytes`，allocated）。逐条见 `performance.csv`（fps、p50=median_ms、p95）。")
    else:
        add("- 终评性能：**pending/未执行**（无可用 fused receipt timing/peak）。")
    if perf_other:
        add("")
        add(_md_table(["scope", "run", "mode/switch", "condition", "frames", "wall s", "fps",
                       "p50 ms", "p95 ms", "peak alloc", "cache hits", "computations", "来源"],
                      [[row["scope"], row["run_id"] or "—",
                        f"{row['mode'] or '—'}/{row['switch'] or '—'}",
                        row["condition"] or "—", _fmt_int(row["frames"]),
                        _fmt(row["wall_seconds"], 3), _fmt(row["fps"], 2),
                        _fmt(row["p50_ms"], 2), _fmt(row["p95_ms"], 2),
                        _fmt_int(row["peak_allocated_bytes"]),
                        _fmt_int(row["cache_hits"]), _fmt_int(row["computations"]),
                        Path(str(row["source"] or "")).name] for row in perf_other]))
    else:
        add("- probe / benchmark 性能：**pending/未执行**（未发现 `benchmark.json`、"
            "`probe.json` 的第 9 节吞吐/缓存统计，或 `run_root/benchmarks` 下的基准文件）。")
    add("")
    add("## 9. 限制与未验证项")
    add("")
    completed_count = coverage["logical_available"]
    if completed_count == 0:
        add("- **无任何已完成的 GSRC 终评回执（0/124）**：所有精度、鲁棒性、缺图安全、逐类、"
            "区域、分层与特殊场景数值均为空/pending；不声称训练成功或性能提升。")
    else:
        add(f"- 当前可用终评回执 {completed_count}/124；未完成/缺失条件对应的数值为空/pending，"
            "结论只覆盖有回执的条件。")
    add("- 场景配对 bootstrap 区间只是场景抽样不确定性（探索性），**不能替代多种子训练显著性**；"
        "对照组均为单次训练。主比较只有 s1/s2 两个种子用于 B0/F9/D5；"
        "F5、D5-MidKey、B0-J、D5-J 为单种子 s1 扩展，不能单独作为稳健结论。")
    add("- 压力条件只有 B0/F9/D5 s1 的 last 权重 24 个逻辑评测；其余 run/角色/best 无压力回执。"
        "所有评测为 TTA1，无 TTA10 结果。")
    add("- `closed_vision` 是 `point_head` 的同张量副本（m=0 构造恒等），只作核对，**不是独立证据**；"
        "`fused` 与 `point_head` 也是同权重同一次前向的两个输出，不是两次独立训练。")
    add("- 同权重 fused_vs_point_head 的四格来自 `comparison.transitions`；跨模型 candidate_vs_baseline "
        "与 active_vs_forced_center 的四格只接受真实 `v3_pairing_v1` PairAccumulator 证据，"
        "**绝不从混淆矩阵推断**。缺失时保持 pending。")
    add("- 指标由场景混淆矩阵重算；reused E02 回执的具体权重/协议以 manifest 与回执中的 "
        "`evidence_run_id`/`weight_hash`/`protocol_hash` 为准，本分析不重新校验权重文件。")
    add("- 分层 mIoU 取回执 `outputs.<head>.strata`（若嵌入矩阵则重算）；回执未提供的分层"
        "（如 depth_jump_2d、mixed_patch、overlap 等）保持 null/pending，不推断。")
    add("- 默认 fused 主头用于效应/区域/分层/特殊场景；区域与分层对 B0 的差值按同 seed、同 role、"
        "同 condition 对齐；B0 自身 Δ 记为 0，缺失参照时为 null。")
    add("- 训练机制日志只作为过程回执读取；缺失的 telemetry/first_updates/diagnostics/benchmark "
        "均标记 pending，不反推 LR、损失、梯度或吞吐。CPU 合成测试不能替代 GPU 实跑结果。")
    if notes:
        add("")
        add("### 输入/解析备注")
        add("")
        for note in dict.fromkeys(notes):
            add(f"- {note}")
    add("")
    add("## 10. 输出文件")
    add("")
    for name in outputs:
        add(f"- `{name}`")
    add("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- orchestration / CLI
OUTPUT_FILES = (
    "runs.csv", "eval_matrix.csv", "eval_heads.csv", "research_effects.csv",
    "class_effects.csv", "regions.csv", "strata.csv", "special_scenes.csv",
    "pairs_transitions.csv", "conditional_rates.csv", "mechanism_training.csv",
    "mechanism_first_updates.csv", "mechanism_diagnostics.csv", "mechanism_summary.json",
    "performance.csv", "unified_report.md", "analysis_summary.json",
)


def _build_summary(*, generated_at, inputs, coverage, run_rows, effect_rows, pair_rows,
                   mech_summary, perf_rows, notes, outputs, out_dir):
    effect_status = {}
    for row in effect_rows:
        effect_status[row["status"]] = effect_status.get(row["status"], 0) + 1
    pair_status = {}
    for row in pair_rows:
        key = f"{row['evidence_type']}:{row['status']}"
        pair_status[key] = pair_status.get(key, 0) + 1
    perf_status = {}
    for row in perf_rows:
        key = f"{row['scope']}:{row['status']}"
        perf_status[key] = perf_status.get(key, 0) + 1
    mech_runs_with_epochs = sum(1 for run in mech_summary["runs"].values()
                                if run["epochs_available"])
    mech_runs_with_first = sum(1 for run in mech_summary["runs"].values()
                               if run["first_updates"]["records"] > 0)
    mech_runs_with_diag = sum(1 for run in mech_summary["runs"].values()
                              if run["diagnostics"]["records"] > 0)
    return {
        "schema": SUMMARY_SCHEMA,
        "analysis_version": ANALYSIS_VERSION,
        "generated_at": generated_at,
        "out_dir": str(Path(out_dir).resolve()),
        "inputs": {
            "run_root": str(inputs["run_root"]),
            "results_manifest": str(inputs["manifest_path"]) if inputs["manifest_path"] else None,
            "pairs": [str(entry["path"]) for entry in inputs["pair_entries"]],
            "probe": [str(entry["path"]) for entry in inputs["probe_entries"]],
        },
        "constants": {
            "logical_evals": int(GSRC.EXPECTED_STANDARD_EVALS + GSRC.EXPECTED_STRESS_EVALS),
            "standard_evals": int(GSRC.EXPECTED_STANDARD_EVALS),
            "stress_evals": int(GSRC.EXPECTED_STRESS_EVALS),
            "scenes": EXPECTED_SCENES, "frames": EXPECTED_FRAMES,
            "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_generator": RNG_GENERATOR,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "bootstrap_quantiles_pct": list(BOOTSTRAP_QUANTILES),
            "block_shuffle_seed": BLOCK_SHUFFLE_SEED,
            "blocks": BLOCKS, "scenes_per_block": SCENES_PER_BLOCK,
            "focus_classes": list(FOCUS_CLASSES),
            "special_scenes": list(GSRC.SPECIAL_SCENES),
            "heads": list(HEADS),
            "independent_heads": list(REAL_HEADS),
            "closed_vision_independent": False,
        },
        "outputs": {name: str((Path(out_dir) / name).resolve()) for name in outputs},
        "coverage": coverage,
        "runs": [{key: row.get(key) for key in (
            "run_id", "variant", "model", "seed_name", "seed", "role", "tier",
            "j_training", "training_status", "full_protocol", "best_epoch",
            "best_val_miou", "last_epoch", "attempts", "updates", "amp_skipped",
            "wall_seconds", "train_seconds", "best_weight_hash", "last_weight_hash",
            "completion_path", "eval_fused_completed", "eval_fused_expected",
            "baseline_resolution")} for row in run_rows],
        "research_effects": {
            "rows": len(effect_rows),
            "status_counts": effect_status,
            "completed": [{
                "comparison": row["comparison"], "candidate_run": row["candidate_run"],
                "reference_run": row["reference_run"], "role": row["role"],
                "condition": row["condition"], "judgment_category": row["judgment_category"],
                "delta_pp": row["delta_pp"], "boot_mean": row["boot_mean"],
                "ci_low": row["ci_low"], "ci_high": row["ci_high"],
                "loo_min_delta_pp": row["loo_min_delta_pp"],
                "worst_scene": row["worst_scene"],
                "blocks_positive": row["blocks_positive"],
            } for row in effect_rows if row["status"] == "completed"],
        },
        "pairs_transitions": {"rows": len(pair_rows), "status_counts": pair_status},
        "mechanism": {
            "schema": MECHANISM_SCHEMA,
            "runs_with_epoch_records": mech_runs_with_epochs,
            "runs_with_first_updates": mech_runs_with_first,
            "runs_with_diagnostics": mech_runs_with_diag,
            "summary_path": str((Path(out_dir) / "mechanism_summary.json").resolve()),
        },
        "performance": {"rows": len(perf_rows), "status_counts": perf_status},
        "notes": list(dict.fromkeys(notes)),
        "limitations": [
            "no receipts -> pending/null; no training success or improvement claimed without receipts",
            "scene-level paired bootstrap is exploratory scene-sampling uncertainty, not multi-seed significance",
            "single-seed s1 for extensions F5 / D5-MidKey / B0-J / D5-J; stress only B0/F9/D5 s1 last",
            "closed_vision is a copy of point_head and never independent evidence; fused/point_head share one forward",
            "cross-model and active-vs-forced-center four cells only from real v3_pairing_v1 PairAccumulator evidence",
            "normal accuracy / robustness / missing-image safety are reported separately, never as one aggregate score",
            "TTA1 only; metrics recomputed from 150-scene integer matrices; reported summary values are cross-checks",
        ],
    }


def analyze(*, run_root=None, results_manifest=None, pairs=None, probe=None, out_dir=None):
    """Run the full analysis, write all outputs atomically, and return the strict-JSON summary."""
    if out_dir is None:
        raise AnalysisError("必须提供 out_dir（--out）")
    outputs = list(OUTPUT_FILES)
    generated_at = _now_iso()
    inputs = prepare_inputs(run_root=run_root, manifest_path=results_manifest,
                            pairs=pairs, probe=probe)
    notes = list(inputs["notes"])
    evals = load_eval_receipts(inputs)
    run_rows = build_runs_table(inputs, evals)
    matrix_rows, head_rows = build_eval_tables(evals)
    effect_rows, class_rows = build_effects_tables(evals)
    region_rows = build_regions_table(evals)
    strata_rows = build_strata_table(evals)
    special_rows = build_special_scenes_table(evals)
    pair_rows = build_pairs_table(evals, inputs, notes)
    conditional_rows = build_conditional_rates(pair_rows)
    mech_training, first_rows, diag_rows, mech_summary, mech_columns = build_mechanism(
        inputs, run_rows, notes)
    perf_rows = build_performance_table(evals, run_rows, inputs, notes)
    coverage = _coverage(evals, head_rows, run_rows)
    summary = _build_summary(
        generated_at=generated_at, inputs=inputs, coverage=coverage, run_rows=run_rows,
        effect_rows=effect_rows, pair_rows=pair_rows, mech_summary=mech_summary,
        perf_rows=perf_rows, notes=notes, outputs=outputs, out_dir=out_dir)
    report = build_report(
        inputs=inputs, evals=evals, run_rows=run_rows, effect_rows=effect_rows,
        class_rows=class_rows, region_rows=region_rows, strata_rows=strata_rows,
        special_rows=special_rows, pair_rows=pair_rows, mech_training=mech_training,
        first_rows=first_rows, diag_rows=diag_rows, mech_summary=mech_summary,
        perf_rows=perf_rows, coverage=coverage, generated_at=generated_at,
        notes=notes + list(inputs["notes"]), outputs=outputs)

    out = Path(out_dir).expanduser().resolve()
    if out.exists() and not out.is_dir():
        raise AnalysisError(f"--out 已存在且不是目录：{out}")
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "runs.csv", list(run_rows[0].keys()) if run_rows else [
        "run_id", "variant", "model", "seed_name", "seed", "role", "tier", "j_training",
        "training_status", "full_protocol", "best_epoch", "best_val_miou", "last_epoch",
        "attempts", "updates", "amp_skipped", "wall_seconds", "train_seconds",
        "best_weight_hash", "last_weight_hash", "completion_path",
        "eval_fused_completed", "eval_fused_expected"], run_rows)
    _write_csv(out / "eval_matrix.csv", EVAL_MATRIX_COLUMNS, matrix_rows)
    _write_csv(out / "eval_heads.csv", EVAL_HEADS_COLUMNS, head_rows)
    _write_csv(out / "research_effects.csv", EFFECT_COLUMNS, effect_rows)
    _write_csv(out / "class_effects.csv", CLASS_EFFECT_COLUMNS, class_rows)
    _write_csv(out / "regions.csv", REGION_COLUMNS, region_rows)
    _write_csv(out / "strata.csv", STRATA_COLUMNS, strata_rows)
    _write_csv(out / "special_scenes.csv", SPECIAL_SCENE_COLUMNS, special_rows)
    _write_csv(out / "pairs_transitions.csv", PAIR_COLUMNS, pair_rows)
    _write_csv(out / "conditional_rates.csv", CONDITIONAL_RATE_COLUMNS, conditional_rows)
    _write_csv(out / "mechanism_training.csv", mech_columns, mech_training)
    _write_csv(out / "mechanism_first_updates.csv", FIRST_UPDATE_COLUMNS, first_rows)
    _write_csv(out / "mechanism_diagnostics.csv", DIAGNOSTIC_COLUMNS, diag_rows)
    _write_json(out / "mechanism_summary.json", mech_summary)
    _write_csv(out / "performance.csv", PERFORMANCE_COLUMNS, perf_rows)
    _atomic_write_text(out / "unified_report.md", report)
    _write_json(out / "analysis_summary.json", summary)
    return summary


def _flatten_cli_paths(value):
    out = []
    for item in value or []:
        if isinstance(item, (list, tuple)):
            out.extend(str(entry) for entry in item)
        else:
            out.append(str(item))
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m experiments.alignment.gsrc.analysis",
        description="GSRC 统一机制/性能分析：只读本地回执与日志，CPU-only，原子写出 CSV/JSON/Markdown。")
    parser.add_argument("--run-root", default=None,
                        help="GSRC run 根目录（默认 full_training/runs/gsrc）")
    parser.add_argument("--results-manifest", default=None,
                        help="gsrc_results_manifest_v1 JSON 路径（可选；与 run-root 发现互补）")
    parser.add_argument("--pairs", nargs="+", action="append", default=[],
                        help="跨模型同点配对证据文件（v3_pairing_v1 PairAccumulator JSON，可多个）")
    parser.add_argument("--probe", nargs="+", action="append", default=[],
                        help="probe 证据文件/目录（probe.json、pairs_active_vs_forced_center.json 或基准 JSON）")
    parser.add_argument("--out", required=True, help="输出目录（必须；所有文件原子写出）")
    parser.add_argument("--json", action="store_true", help="stdout 只输出严格 JSON 分析摘要")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    # Redirected Windows consoles default to a legacy code page; force UTF-8 so
    # --json is always UTF-8 machine-readable and Chinese report lines do not fail.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        summary = analyze(
            run_root=args.run_root, results_manifest=args.results_manifest,
            pairs=_flatten_cli_paths(args.pairs), probe=_flatten_cli_paths(args.probe),
            out_dir=args.out)
    except AnalysisError as error:
        print(f"analysis error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(_json_safe(summary), ensure_ascii=False, allow_nan=False, indent=1))
    else:
        coverage = summary["coverage"]
        print(f"GSRC analysis -> {summary['out_dir']}")
        print(f"logical evals available: {coverage['logical_available']}/{coverage['logical_expected']} "
              f"(completed={coverage['logical_completed']}, reused={coverage['logical_reused']}, "
              f"pending={coverage['logical_pending']}, missing={coverage['logical_missing']})")
        print("effect status: " + json.dumps(summary["research_effects"]["status_counts"],
                                             ensure_ascii=False))
        print("pair status: " + json.dumps(summary["pairs_transitions"]["status_counts"],
                                           ensure_ascii=False))
        print("outputs: " + ", ".join(sorted(summary["outputs"])))
        for note in summary["notes"]:
            print(f"note: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ANALYSIS_VERSION", "SUMMARY_SCHEMA", "MECHANISM_SCHEMA", "MANIFEST_SCHEMA",
    "PAIR_SCHEMA", "BOOTSTRAP_SEED", "BLOCK_SHUFFLE_SEED", "BOOTSTRAP_REPEATS",
    "AnalysisError", "PairEvidenceError", "paired_scene_effect", "map_transition_counts",
    "ingest_pair_evidence", "prepare_inputs", "load_eval_receipts", "build_runs_table",
    "build_eval_tables", "build_effects_tables", "build_regions_table",
    "build_strata_table", "build_special_scenes_table", "build_pairs_table",
    "build_conditional_rates", "build_mechanism", "build_performance_table",
    "build_report", "analyze", "main",
]
