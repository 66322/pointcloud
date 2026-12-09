"""Audit the pinned DITR source and the frozen experiment's external inputs."""
from importlib.machinery import PathFinder
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

from .common import sha256


KNOWN_OUTPUTS = {"_eval", "_logs", "_weights"}
IGNORED_OUTPUTS = {"data", "image", "exp", "weights", "log", "outputs", "wandb", ".idea", ".vscode"}
ENTRY_MODULE = "pointcept/__init__.py"


def _git(root, *args):
    # Inspect the nominated worktree even if a caller inherited Git path overrides.
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    command = ["git", "--no-optional-locks", "-C", str(root), "-c", "core.fsmonitor=false", *args]
    return os.fsdecode(subprocess.run(command, env=env, capture_output=True, check=True, timeout=30).stdout)


def _entries(root, *args):
    return _git(root, args[0], "-z", *args[1:]).split("\0")[:-1]


def _artifact(root, entry, ignored):
    path = PurePosixPath(entry)
    if entry == "hub/version.txt":
        marker = root / entry
        return (not marker.is_symlink() and marker.resolve() == marker and marker.is_file()
                and marker.stat().st_size <= 16 and re.fullmatch(rb"[0-9]+\s*", marker.read_bytes()) is not None)
    if path.parts[0] in KNOWN_OUTPUTS and entry.endswith("/"):
        return True
    if entry == "core":
        return True
    return ignored and (path.parts[0] in IGNORED_OUTPUTS or "__pycache__" in path.parts)


def _input(path, *, digest=False):
    resolved = Path(path).resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"Frozen diagnostic input is not a regular file: {resolved}")
    stat = resolved.stat()
    record = {"path": str(resolved), "bytes": stat.st_size, "device": stat.st_dev,
              "inode": stat.st_ino, "mtime_ns": stat.st_mtime_ns}
    if digest:
        record["sha256"] = sha256(resolved)
    return record


def audit_upstream(paths, *, root_override=None, hash_weight=False):
    root = Path(root_override or paths["ditr_root"]).resolve(strict=True)
    expected = paths.get("expected_upstream_commit", "")
    if not re.fullmatch(r"[a-f0-9]{40}", expected) or _git(root, "rev-parse", "--verify", "HEAD").strip() != expected:
        raise ValueError("DITR upstream HEAD does not match the full registered commit")
    if Path(_git(root, "rev-parse", "--show-toplevel").strip()).resolve() != root:
        raise ValueError("DITR path is not the audited Git worktree root")
    tracked = _entries(root, "ls-files", "-v")
    hidden = [entry[2:] for entry in tracked if entry[0].islower() or entry[0] == "S"]
    if hidden:
        raise ValueError(f"DITR index hides tracked paths from status: {hidden[:8]}")
    tracked_status = _entries(root, "status", "--porcelain=v1", "-uno", "--ignore-submodules=none")
    if tracked_status:
        raise ValueError(f"DITR has tracked changes against its registered checkout: {tracked_status[:8]}")
    known, unexpected = [], []
    for ignored in (False, True):
        mode = ("--ignored",) if ignored else ()
        entries = _entries(root, "ls-files", "--others", "--exclude-standard", "--directory", *mode)
        if "hub/" in entries:
            entries.remove("hub/")
            entries.extend(entry for entry in _entries(root, "ls-files", "--others", "--exclude-standard", *mode,
                                                       "--", "hub/") if entry.startswith("hub/"))
        for entry in entries:
            (known if _artifact(root, entry, ignored) else unexpected).append(entry)
    if unexpected:
        raise ValueError(f"DITR has unreviewed untracked or ignored paths: {sorted(unexpected)[:8]}")
    tracked_paths = {entry[2:] for entry in tracked}
    spec = PathFinder.find_spec("pointcept", [str(root)])
    if (ENTRY_MODULE not in tracked_paths or spec is None or not spec.origin
            or Path(spec.origin).resolve(strict=True) != root / ENTRY_MODULE):
        raise ValueError("Pointcept would not import from the tracked DITR package entry")
    inputs = {"config": _input(paths["config"], digest=True), "weight": _input(paths["weight"]),
              "hf_cache": str(Path(paths["hf_cache"]).resolve(strict=True))}
    if not Path(inputs["hf_cache"]).is_dir():
        raise ValueError("Frozen HF cache path is not a directory")
    receipt = {"root": str(root), "sha": expected, "tracked_clean": True,
               "known_artifact_count": len(known), "known_artifact_paths": sorted(known)[:32],
               "pointcept_entry": ENTRY_MODULE, "inputs": inputs}
    if hash_weight:
        receipt["weight_sha256"] = sha256(inputs["weight"]["path"])
        if _input(paths["weight"]) != inputs["weight"]:
            raise ValueError("Frozen weight changed while computing its SHA-256")
    return receipt, tracked_paths


def configure_hf_cache(paths):
    # Resolve the registered cache before changing into the source directory.
    cache = str(Path(paths["hf_cache"]).resolve(strict=True))
    os.environ["HF_HOME"] = cache
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE",
                 "PYTORCH_PRETRAINED_BERT_CACHE"):
        if location := os.environ.get(name):
            location = Path(location).expanduser()
            os.environ[name] = str(location.resolve() if location.is_absolute() else Path(cache) / "hub")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def runtime_audit(paths, output):
    """The child rechecks provenance before config parsing or model loading."""
    sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"] = str(output / "isolated-pycache")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    sys.dont_write_bytecode = True
    receipt, tracked = audit_upstream(paths)
    if receipt["inputs"] != paths.get("diagnostic_input_identity", receipt["inputs"]):
        raise ValueError("Frozen config, checkpoint or cache path changed since launch")
    receipt["frozen_root"] = paths.get("diagnostic_frozen_upstream_root", receipt["root"])
    return receipt, tracked


def _namespace_origin(name, namespace, root, tracked):
    """Accept a PEP 420 package only from its pinned, tracked source directory."""
    spec = namespace.get("__spec__")
    locations = namespace.get("__path__")
    declared = getattr(spec, "submodule_search_locations", None)
    if (name == "pointcept" or spec is None or spec.name != name
            or spec.origin is not None or locations is None or declared is None):
        return None
    relative = name.replace(".", "/")
    expected = root / relative
    if (not expected.is_dir() or expected.resolve() != expected
            or relative + "/__init__.py" in tracked
            or not any(path.startswith(relative + "/") for path in tracked)):
        return None
    # Both the actual search path and the import spec must name exactly this
    # directory; never allow a merged namespace from the original checkout.
    try:
        for entries in (locations, declared):
            if [Path(entry).resolve(strict=True) for entry in entries] != [expected]:
                return None
    except (OSError, TypeError, ValueError):
        return None
    return relative


def verify_imports(audit, modules=None):
    receipt, tracked = audit
    root = Path(receipt["root"])
    frozen_root = Path(receipt.get("frozen_root", root))
    modules = sys.modules if modules is None else modules
    verified = {}
    verified_namespaces = {}
    for name, module in tuple(modules.items()):
        pointcept = name == "pointcept" or name.startswith("pointcept.")
        if module is None:
            continue
        # Dynamic module proxies (torch.ops, torch.classes) synthesize
        # arbitrary attributes via __getattr__, including a fake __file__.
        # Audit actual import metadata, not a dynamically manufactured name.
        try:
            namespace = vars(module)
        except TypeError:
            namespace = {}
        origin = namespace.get("__file__")
        if not origin:
            if pointcept:
                relative = _namespace_origin(name, namespace, root, tracked)
                if relative is None:
                    raise ValueError(f"Pointcept package has no tracked file origin or valid tracked namespace: {name}")
                verified_namespaces[name] = relative
            continue
        source = Path(origin).resolve()
        if root != frozen_root and not source.is_relative_to(root) and source.is_relative_to(frozen_root):
            raise ValueError(f"Import fell back to the original DITR worktree for {name}: {source}")
        if not pointcept and not source.is_relative_to(root):
            continue
        if not source.is_relative_to(root) or source.relative_to(root).as_posix() not in tracked:
            raise ValueError(f"Untracked or external import origin for {name}: {source}")
        if pointcept:
            verified[name] = source.relative_to(root).as_posix()
    if verified.get("pointcept") != ENTRY_MODULE:
        raise ValueError("Loaded Pointcept did not come from the registered package entry")
    receipt["loaded_pointcept_files"] = verified
    receipt["loaded_pointcept_namespaces"] = verified_namespaces
    return receipt
