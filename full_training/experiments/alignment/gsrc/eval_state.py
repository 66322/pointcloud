"""Scene-block atomic checkpoint / resume for the GSRC formal evaluator.

This module is deliberately free of torch / pointcept imports: it only needs
NumPy and the standard library (and *optionally* reuses the V3 checkpoint
``atomic_write_bytes`` when ``experiments.v3.checkpoint`` happens to be
importable; otherwise an equivalent local implementation is used).

Design
------
* The evaluation is split into **blocks**: maximal contiguous runs of frames
  that belong to one scene.  For the nuScenes validation split this is 150
  blocks over 6019 frames.  A block is the atomic commit unit.
* Every block shard stores *all additive sufficient statistics* of the block
  plus a small JSON metadata record (identity digest, ordinal, block token
  digest and the exact frame-token slice).  Shards are compressed ``.npz``
  files written atomically (same-directory temp file + fsync + ``os.replace``).
* ``<out>/_eval_state/<role>/tta1/<condition>/identity.json`` binds the state
  directory to exactly one evaluation identity (weight, protocol, condition,
  flags, frame-token sequence, scene/block layout, evaluator version).  A
  mismatching identity is refused, never overwritten or mixed.
* On resume the valid shard prefix is loaded, the first missing / corrupt /
  truncated / schema-inconsistent shard sets the start block, and later stale
  shards are ignored and recomputed (overwritten atomically).
* ``finalize()`` re-reads every shard, verifies the full frame-token sequence
  (no duplicates, no missing frames, exact order) and writes
  ``finalized.json``.  Only after finalization may the evaluator publish
  ``summary.json``.
* Min/max style statistics are merged with explicit reducers supplied by the
  evaluator; everything else defaults to element-wise sum.

The class is generic over the accumulator layout; see ``evaluate.ACCUMULATOR_SPEC``
for the GSRC layout and ``tests/test_gsrc_eval.py`` for torch-free unit tests.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

STATE_SCHEMA = "gsrc_eval_state_v1"
SHARD_SCHEMA = "gsrc_eval_shard_v1"
FINALIZED_SCHEMA = "gsrc_eval_finalized_v1"
EVALUATOR_VERSION = "gsrc_eval_v1"
META_KEY = "__meta_json__"


class EvalStateError(RuntimeError):
    """Generic evaluation-state failure (corrupt state, bad commit order, ...)."""


class StateIdentityMismatch(EvalStateError):
    """Existing state directory belongs to a different evaluation identity."""


# --------------------------------------------------------------------------- JSON / hashing helpers
def canonical_json(value):
    """Canonical compact JSON (sorted keys, no NaN) used for digests."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def canonical_bytes(value):
    return canonical_json(value).encode("utf-8")


def sha256_hex(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def frame_tokens_digest(tokens):
    return sha256_hex(canonical_bytes([str(token) for token in tokens]))


def blocks_digest(blocks):
    return sha256_hex(canonical_bytes(blocks))


def identity_digest(identity):
    """Digest of the complete identity dictionary (order-independent keys)."""
    return sha256_hex(canonical_bytes(identity))


def json_safe(value):
    """Recursively convert to strict JSON types; non-finite floats become ``None``.

    ``json.dumps(..., allow_nan=False)`` is applied afterwards so a missed NaN /
    infinity raises instead of silently producing non-standard JSON.
    """
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


# --------------------------------------------------------------------------- atomic writers
def _fallback_atomic_write_bytes(path, data):
    """Same-directory temp file + fsync + ``os.replace`` (fallback when v3 is absent)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp",
                                             dir=str(target.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return target


def _resolve_writer(writer=None):
    if writer is not None:
        return writer
    try:  # reuse V3's atomic writer when the repository package is importable
        from experiments.v3.checkpoint import atomic_write_bytes as v3_writer
    except Exception:  # noqa: BLE001 - optional dependency by design
        return _fallback_atomic_write_bytes
    return v3_writer


def atomic_write_bytes(path, data, writer=None):
    """Atomically write bytes to ``path`` (V3 writer when available, local fallback)."""
    return _resolve_writer(writer)(str(path), bytes(data))


def atomic_write_text(path, text, writer=None):
    return atomic_write_bytes(path, str(text).encode("utf-8"), writer=writer)


def write_json_atomic(path, payload, *, writer=None, indent=1):
    """Strict JSON (``allow_nan=False``) written atomically; returns the target path."""
    text = json.dumps(json_safe(payload), ensure_ascii=False, indent=indent,
                      allow_nan=False) + "\n"
    atomic_write_text(path, text, writer=writer)
    return Path(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- layout / identity
def build_block_specs(frame_tokens, scene_rows, scene_tokens):
    """Split the frame sequence into contiguous scene runs.

    Returns a list of dicts with ``ordinal, scene_row, scene_token, start, end,
    frames, tokens_digest``.  Raises ``ValueError`` on inconsistent inputs.
    """
    tokens = [str(token) for token in frame_tokens]
    rows = [int(row) for row in scene_rows]
    scenes = [str(token) for token in scene_tokens]
    if len(tokens) != len(rows):
        raise ValueError(f"frame tokens ({len(tokens)}) and scene rows ({len(rows)}) disagree")
    if len(set(tokens)) != len(tokens):
        raise ValueError("frame tokens are not unique; token sequence cannot be verified")
    for row in rows:
        if row < 0 or row >= len(scenes):
            raise ValueError(f"scene row {row} out of range for {len(scenes)} scenes")
    blocks = []
    if not tokens:
        return blocks
    start = 0
    for position in range(1, len(tokens) + 1):
        if position == len(tokens) or rows[position] != rows[start]:
            chunk = tokens[start:position]
            blocks.append({
                "ordinal": len(blocks),
                "scene_row": rows[start],
                "scene_token": scenes[rows[start]],
                "start": start,
                "end": position,
                "frames": position - start,
                "tokens_digest": frame_tokens_digest(chunk),
            })
            start = position
    return blocks


def compose_identity(*, run_id, protocol_hash, weight_hash, epoch, role, tta, condition,
                     skip_vision, force_lambda_zero, config_data_identity, frames,
                     frame_tokens, scene_tokens, scene_rows,
                     evaluator_version=EVALUATOR_VERSION, schema=STATE_SCHEMA):
    """Build the canonical evaluation identity dictionary (including block layout)."""
    tokens = [str(token) for token in frame_tokens]
    rows = [int(row) for row in scene_rows]
    scenes = [str(token) for token in scene_tokens]
    if int(frames) != len(tokens):
        raise ValueError(f"frames={frames} != len(frame_tokens)={len(tokens)}")
    blocks = build_block_specs(tokens, rows, scenes)
    return {
        "schema": schema,
        "evaluator_version": evaluator_version,
        "run_id": run_id,
        "protocol_hash": protocol_hash,
        "weight_hash": weight_hash,
        "epoch": epoch,
        "role": role,
        "tta": int(tta),
        "condition": condition,
        "skip_vision": bool(skip_vision),
        "force_lambda_zero": bool(force_lambda_zero),
        "config_data_identity": config_data_identity,
        "frames": int(frames),
        "frame_tokens": tokens,
        "frame_tokens_digest": frame_tokens_digest(tokens),
        "scene_tokens": scenes,
        "scene_rows": rows,
        "blocks": blocks,
        "blocks_digest": blocks_digest(blocks),
    }


def _identity_diff(stored, expected):
    """Top-level keys whose values differ (for an actionable mismatch message)."""
    if not isinstance(stored, dict) or not isinstance(expected, dict):
        return ["<not-a-dict>"]
    keys = sorted(set(stored) | set(expected))
    return [key for key in keys if stored.get(key, "<missing>") != expected.get(key, "<missing>")]


def _schema_of(arrays):
    return {str(key): (tuple(value.shape), str(value.dtype)) for key, value in arrays.items()}


def _schema_diff(left, right):
    keys = sorted(set(left) | set(right))
    return [key for key in keys if left.get(key) != right.get(key)]


# --------------------------------------------------------------------------- EvalState
class EvalState:
    """Atomic per-scene-block accumulator with identity-checked resume.

    Parameters
    ----------
    directory : state directory (``<out>/_eval_state/<role>/tta1/<condition>``)
    identity : canonical identity dict (see :func:`compose_identity`)
    blocks, frame_tokens : optional overrides; by default taken from ``identity``
        (``identity["blocks"]`` / ``identity["frame_tokens"]``) and cross-checked.
    resume : if False, ignore any existing shards and recompute from block 0
        (the identity is still validated; a mismatching identity is refused).
    reducers : optional ``{array_key: "sum" | "min" | "max"}``; default ``sum``.
    writer : optional ``callable(path, bytes)``; defaults to the V3 atomic
        writer when importable, else a local equivalent.
    """

    def __init__(self, directory, identity, *, blocks=None, frame_tokens=None,
                 resume=True, reducers=None, writer=None):
        if not isinstance(identity, dict):
            raise TypeError("identity must be a dict")
        self.directory = Path(directory)
        self.identity = json.loads(canonical_json(json_safe(identity)))
        self.identity_digest = identity_digest(self.identity)
        if blocks is None:
            blocks = self.identity.get("blocks")
        if frame_tokens is None:
            frame_tokens = self.identity.get("frame_tokens")
        if blocks is None or frame_tokens is None:
            raise ValueError("EvalState requires blocks and frame_tokens "
                             "(directly or inside identity)")
        self.blocks = [dict(block) for block in blocks]
        self.frame_tokens = [str(token) for token in frame_tokens]
        self._validate_blocks()
        self.resume = bool(resume)
        self.reducers = {str(key): str(value) for key, value in (reducers or {}).items()}
        for key, operation in self.reducers.items():
            if operation not in ("sum", "min", "max"):
                raise ValueError(f"unknown reducer {operation!r} for {key!r}")
        self.writer = writer
        self.blocks_dir = self.directory / "blocks"
        self.identity_path = self.directory / "identity.json"
        self.finalized_path = self.directory / "finalized.json"
        # runtime state
        self.merged = {}
        self.schema = None
        self.block_metas = {}
        self.loaded_ordinals = []
        self.committed_ordinals = []
        self.next_ordinal = 0
        self.start_block = 0
        self.finalized = False
        self.prior_finalized = False
        self.finalized_meta = None
        self._started = False

    # -- layout checks
    def _validate_blocks(self):
        total = 0
        for position, block in enumerate(self.blocks):
            if int(block.get("ordinal", -1)) != position:
                raise ValueError(f"block ordinal mismatch at position {position}: {block}")
            start, end = int(block["start"]), int(block["end"])
            if start != total or end <= start or end > len(self.frame_tokens):
                raise ValueError(f"blocks are not a contiguous partition at ordinal {position}")
            if int(block["frames"]) != end - start:
                raise ValueError(f"block {position} frames != end-start")
            if block.get("tokens_digest") != frame_tokens_digest(self.frame_tokens[start:end]):
                raise ValueError(f"block {position} token digest does not match frame tokens")
            total = end
        if self.blocks and total != len(self.frame_tokens):
            raise ValueError(f"blocks cover {total} frames, frame tokens have {len(self.frame_tokens)}")
        if not self.blocks and self.frame_tokens:
            raise ValueError("non-empty frame tokens but no blocks")

    # -- naming
    def block_hash(self, ordinal):
        block = self.blocks[ordinal]
        return sha256_hex(f"{self.identity_digest}:{ordinal}:{block['tokens_digest']}")[:16]

    def shard_path(self, ordinal):
        return self.blocks_dir / f"{int(ordinal):05d}_{self.block_hash(int(ordinal))}.npz"

    def shard_name_pattern(self, ordinal):
        return f"{int(ordinal):05d}_*.npz"

    def _expected_tokens(self, ordinal):
        block = self.blocks[ordinal]
        return self.frame_tokens[int(block["start"]):int(block["end"])]

    # -- identity / loading
    def _write_identity_if_missing(self):
        if self.identity_path.is_file():
            try:
                stored = read_json(self.identity_path)
            except Exception as error:  # noqa: BLE001
                raise StateIdentityMismatch(
                    f"existing eval state identity is unreadable: {self.identity_path} ({error}); "
                    "refusing to overwrite or mix state") from error
            if not isinstance(stored, dict) or not isinstance(stored.get("identity"), dict):
                raise StateIdentityMismatch(
                    f"existing eval state identity has an unexpected format: {self.identity_path}; "
                    "refusing to overwrite or mix state")
            stored_identity = stored["identity"]
            stored_digest = stored.get("identity_digest") or identity_digest(stored_identity)
            if stored_identity != self.identity or stored_digest != self.identity_digest:
                differing = _identity_diff(stored_identity, self.identity)
                raise StateIdentityMismatch(
                    "existing eval state belongs to a different evaluation identity "
                    f"({', '.join(differing[:12])}{'...' if len(differing) > 12 else ''}); "
                    f"state={self.directory} stored_digest={stored_digest} "
                    f"expected_digest={self.identity_digest}. Refusing to overwrite or mix; "
                    "use a new --out directory or remove this state directory explicitly.")
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.identity_path, {
            "schema": STATE_SCHEMA,
            "evaluator_version": self.identity.get("evaluator_version", EVALUATOR_VERSION),
            "identity": self.identity,
            "identity_digest": self.identity_digest,
            "blocks": len(self.blocks),
            "frames": len(self.frame_tokens),
            "created_at": _utc_now(),
        }, writer=self.writer)

    def _read_finalized_marker(self):
        if not self.finalized_path.is_file():
            return None
        try:
            marker = read_json(self.finalized_path)
        except Exception:  # noqa: BLE001 - corrupt marker is ignored (blocks are re-verified)
            return None
        if not isinstance(marker, dict):
            return None
        if marker.get("schema") != FINALIZED_SCHEMA:
            return None
        if marker.get("identity_digest") != self.identity_digest:
            return None
        if int(marker.get("blocks", -1)) != len(self.blocks):
            return None
        if int(marker.get("frames", -1)) != len(self.frame_tokens):
            return None
        if marker.get("frame_tokens_digest") != frame_tokens_digest(self.frame_tokens):
            return None
        if marker.get("blocks_digest") != blocks_digest(self.blocks):
            return None
        return marker

    def _load_shard(self, ordinal):
        """Return ``(arrays, meta)`` for a valid shard, else ``None`` (never raises)."""
        path = self.shard_path(ordinal)
        if not path.is_file():
            return None
        try:
            data = path.read_bytes()
            with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                if META_KEY not in archive.files:
                    return None
                meta_array = archive[META_KEY]
                meta_text = str(meta_array.item()) if meta_array.ndim == 0 \
                    else str(meta_array.reshape(-1)[0])
                meta = json.loads(meta_text)
                arrays = {}
                for key in archive.files:
                    if key == META_KEY:
                        continue
                    array = np.array(archive[key])
                    if array.dtype.kind not in "iuf":
                        return None
                    arrays[key] = array
        except Exception:  # noqa: BLE001 - truncated / corrupt / unreadable shard -> invalid
            return None
        block = self.blocks[ordinal]
        if not isinstance(meta, dict) or meta.get("schema") != SHARD_SCHEMA:
            return None
        if meta.get("identity_digest") != self.identity_digest:
            return None
        if meta.get("ordinal") != ordinal or meta.get("block_digest") != block["tokens_digest"]:
            return None
        if (meta.get("start") != block["start"] or meta.get("end") != block["end"]
                or meta.get("frames") != block["frames"]):
            return None
        if meta.get("tokens") != self._expected_tokens(ordinal):
            return None
        return arrays, meta

    def _merge(self, arrays):
        for key, value in arrays.items():
            if key not in self.merged:
                self.merged[key] = np.array(value, copy=True)
                continue
            current = self.merged[key]
            if current.shape != value.shape or current.dtype != value.dtype:
                raise EvalStateError(
                    f"accumulator {key!r} got shape/dtype {value.shape}/{value.dtype}, "
                    f"expected {current.shape}/{current.dtype}")
            operation = self.reducers.get(key, "sum")
            if operation == "sum":
                current += value
            elif operation == "min":
                np.minimum(current, value, out=current)
            elif operation == "max":
                np.maximum(current, value, out=current)
            else:  # pragma: no cover - validated in __init__
                raise EvalStateError(f"unknown reducer {operation!r} for {key!r}")

    def _validate_arrays(self, arrays, where):
        if not isinstance(arrays, dict) or not arrays:
            raise EvalStateError(f"{where}: accumulators must be a non-empty dict")
        clean = {}
        for key, value in arrays.items():
            if not isinstance(key, str) or not key:
                raise EvalStateError(f"{where}: accumulator key must be a non-empty str")
            array = np.asarray(value)
            if array.dtype.kind not in "iuf":
                raise EvalStateError(f"{where}: accumulator {key!r} has non-numeric dtype {array.dtype}")
            # ``np.ascontiguousarray`` promotes 0-d scalars to shape (1,); keep 0-d as 0-d.
            if array.ndim == 0:
                clean[key] = array.copy()
            else:
                clean[key] = array.copy(order="C")
        return clean

    def start(self):
        """Create/validate the state directory and load the valid shard prefix."""
        if self._started:
            return self.status()
        self._started = True
        self._write_identity_if_missing()      # may raise StateIdentityMismatch
        self.blocks_dir.mkdir(parents=True, exist_ok=True)
        prior_marker = self._read_finalized_marker()
        self.prior_finalized = prior_marker is not None
        self.merged = {}
        self.schema = None
        self.block_metas = {}
        self.loaded_ordinals = []
        self.committed_ordinals = []
        if not self.resume:
            self.start_block = 0
            self.next_ordinal = 0
            self.finalized = False
            self.finalized_meta = None
            return self.status()
        start = len(self.blocks)
        for ordinal in range(len(self.blocks)):
            loaded = self._load_shard(ordinal)
            if loaded is None:
                start = ordinal
                break
            arrays, meta = loaded
            shard_schema = _schema_of(arrays)
            if self.schema is None:
                self.schema = shard_schema
            elif shard_schema != self.schema:
                start = ordinal
                break
            self._merge(arrays)
            self.loaded_ordinals.append(ordinal)
            self.block_metas[ordinal] = meta
        self.start_block = start
        self.next_ordinal = start
        self.finalized = bool(prior_marker is not None and start == len(self.blocks))
        self.finalized_meta = prior_marker if self.finalized else None
        return self.status()

    # alias: start and load are interchangeable
    def load(self):
        return self.start()

    def status(self):
        return {
            "directory": str(self.directory),
            "identity_digest": self.identity_digest,
            "blocks_total": len(self.blocks),
            "frames_total": len(self.frame_tokens),
            "start_block": int(self.start_block),
            "loaded_blocks": len(self.loaded_ordinals),
            "loaded_ordinals": list(self.loaded_ordinals),
            "committed_blocks": len(self.committed_ordinals),
            "next_ordinal": int(self.next_ordinal),
            "resumed": bool(len(self.loaded_ordinals) > 0),
            "prior_finalized": bool(self.prior_finalized),
            "finalized": bool(self.finalized),
            "all_blocks_loaded": bool(self.start_block == len(self.blocks)
                                      and len(self.loaded_ordinals) == len(self.blocks)),
        }

    # -- commit
    def commit(self, ordinal, arrays, meta=None):
        """Atomically persist one block shard and merge it into the in-memory totals."""
        if not self._started:
            raise EvalStateError("EvalState.start() must be called before commit()")
        ordinal = int(ordinal)
        if ordinal != self.next_ordinal:
            raise EvalStateError(f"block commit out of order: got ordinal {ordinal}, "
                                 f"expected {self.next_ordinal}")
        if ordinal < 0 or ordinal >= len(self.blocks):
            raise EvalStateError(f"block ordinal {ordinal} out of range 0..{len(self.blocks) - 1}")
        clean = self._validate_arrays(arrays, f"commit block {ordinal}")
        clean_schema = _schema_of(clean)
        if self.schema is None:
            self.schema = clean_schema
        elif clean_schema != self.schema:
            differing = _schema_diff(self.schema, clean_schema)
            raise EvalStateError(
                f"accumulator schema mismatch at block {ordinal}: {differing[:8]}; "
                "refusing to mix incompatible shards")
        block = self.blocks[ordinal]
        shard_meta = {
            "schema": SHARD_SCHEMA,
            "identity_digest": self.identity_digest,
            "ordinal": ordinal,
            "block_digest": block["tokens_digest"],
            "scene_token": block["scene_token"],
            "start": int(block["start"]),
            "end": int(block["end"]),
            "frames": int(block["frames"]),
            "tokens": self._expected_tokens(ordinal),
            "committed_at": _utc_now(),
        }
        if meta:
            if not isinstance(meta, dict):
                raise EvalStateError("block meta must be a dict")
            for key, value in meta.items():
                if key in shard_meta:
                    raise EvalStateError(f"block meta key {key!r} collides with shard metadata")
                shard_meta[key] = json_safe(value)
        meta_text = json.dumps(shard_meta, ensure_ascii=False, allow_nan=False, sort_keys=True)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **{META_KEY: np.array(meta_text)}, **clean)
        path = self.shard_path(ordinal)
        atomic_write_bytes(path, buffer.getvalue(), writer=self.writer)
        # Only update in-memory totals after the shard is durably on disk.
        if not self.merged:
            self.merged = {key: np.array(value, copy=True) for key, value in clean.items()}
        else:
            self._merge(clean)
        self.block_metas[ordinal] = shard_meta
        self.committed_ordinals.append(ordinal)
        self.next_ordinal = ordinal + 1
        self.finalized = False
        self.finalized_meta = None
        return path

    # -- finalize
    def finalize(self):
        """Verify every shard + the full token sequence, then write ``finalized.json``."""
        if not self._started:
            raise EvalStateError("EvalState.start() must be called before finalize()")
        missing = [ordinal for ordinal in range(len(self.blocks))
                   if ordinal not in self.block_metas]
        if self.next_ordinal != len(self.blocks) or missing:
            raise EvalStateError(
                f"cannot finalize: {self.next_ordinal}/{len(self.blocks)} blocks committed; "
                f"missing {missing[:8]}")
        all_tokens = []
        for ordinal in range(len(self.blocks)):
            loaded = self._load_shard(ordinal)
            if loaded is None:
                raise EvalStateError(
                    f"cannot finalize: shard for block {ordinal} is missing or invalid: "
                    f"{self.shard_path(ordinal)}")
            arrays, meta = loaded
            if self.schema is not None and _schema_of(arrays) != self.schema:
                raise EvalStateError(f"cannot finalize: block {ordinal} shard schema differs")
            tokens = meta.get("tokens")
            if tokens != self._expected_tokens(ordinal):
                raise EvalStateError(f"cannot finalize: block {ordinal} token slice mismatch")
            all_tokens.extend(tokens)
        if all_tokens != self.frame_tokens:
            raise EvalStateError(
                f"cannot finalize: token sequence mismatch ({len(all_tokens)} shard tokens vs "
                f"{len(self.frame_tokens)} expected)")
        if len(set(all_tokens)) != len(all_tokens):
            raise EvalStateError("cannot finalize: duplicate frame tokens in shard sequence")
        total_frames = sum(int(block["frames"]) for block in self.blocks)
        if total_frames != len(self.frame_tokens):
            raise EvalStateError(
                f"cannot finalize: blocks cover {total_frames} frames, expected {len(self.frame_tokens)}")
        for position, block in enumerate(self.blocks):
            if int(block["ordinal"]) != position:
                raise EvalStateError(f"cannot finalize: block ordinal mismatch at {position}")
            if position and int(block["start"]) != int(self.blocks[position - 1]["end"]):
                raise EvalStateError(f"cannot finalize: block {position} is not contiguous")
        if self.blocks and (int(self.blocks[0]["start"]) != 0
                            or int(self.blocks[-1]["end"]) != len(self.frame_tokens)):
            raise EvalStateError("cannot finalize: blocks do not cover the full frame sequence")
        if "frames" in self.merged and int(self.merged["frames"]) != len(self.frame_tokens):
            raise EvalStateError(
                f"cannot finalize: accumulated frame count {int(self.merged['frames'])} != "
                f"{len(self.frame_tokens)}")
        marker = {
            "schema": FINALIZED_SCHEMA,
            "identity_digest": self.identity_digest,
            "blocks": len(self.blocks),
            "frames": len(self.frame_tokens),
            "frame_tokens_digest": frame_tokens_digest(self.frame_tokens),
            "blocks_digest": blocks_digest(self.blocks),
            "token_sequence_verified": True,
            "shards": [self.shard_path(ordinal).name for ordinal in range(len(self.blocks))],
            "finalized_at": _utc_now(),
        }
        write_json_atomic(self.finalized_path, marker, writer=self.writer)
        self.finalized = True
        self.finalized_meta = marker
        return marker

    # -- accessors
    @property
    def blocks_computed(self):
        return len(self.committed_ordinals)

    @property
    def frames_timed_total(self):
        return sum(int(block["frames"]) for block in self.blocks)

    def merged_arrays(self):
        """Merged additive arrays of the valid prefix (read-only by convention)."""
        return self.merged

    def load_block_meta(self, ordinal):
        """Read a shard's metadata without merging (``None`` when invalid/missing)."""
        loaded = self._load_shard(int(ordinal))
        return None if loaded is None else loaded[1]

    def __repr__(self):
        return (f"EvalState(dir={str(self.directory)!r}, blocks={len(self.blocks)}, "
                f"loaded={len(self.loaded_ordinals)}, next={self.next_ordinal}, "
                f"finalized={self.finalized})")


__all__ = [
    "STATE_SCHEMA", "SHARD_SCHEMA", "FINALIZED_SCHEMA", "EVALUATOR_VERSION",
    "EvalStateError", "StateIdentityMismatch", "EvalState",
    "canonical_json", "canonical_bytes", "sha256_hex", "identity_digest",
    "frame_tokens_digest", "blocks_digest", "build_block_specs", "compose_identity",
    "json_safe", "atomic_write_bytes", "atomic_write_text", "write_json_atomic",
    "read_json",
]
