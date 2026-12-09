"""Inspect registered project paths using bounded metadata reads. Print JSON to stdout."""
import argparse
from itertools import islice
import json
import os
from pathlib import Path
import re
import subprocess

LEGACY = (
    "pointcloud", "pointcloud_data", "pointcloud_continuous_r01", "pointcloud_eval_opt",
    "pointcloud_eval_opt_runs", "pointcloud_perf", "pointcloud_perf_defer",
    "pointcloud_ptv3_official", "pointcloud_r03_admission_ab0dd777",
    "pointcloud_r03_diagnostic_repair_01", "pointcloud_r03_hotfix", "pointcloud_r03_poolfix",
    "pointcloud_repro", "pointcloud_research_r03", "pointcloud_results_sync",
    "DITR_diagnostics_f66d1da", "litept_repro",
)
GLOBS = ("receipts-continuous-*", "receipts-dec06-*", "receipts-metrics-*", "receipt-collector-*.py")
ARTIFACTS = {".pth", ".pt", ".ckpt", ".safetensors", ".bin", ".log", ".pkl", ".npy", ".npz"}
RESOURCE_NAMES = ("nuscenes", "semanticstf", "semantickitti", "semantic_kitti", "dinov", "vino",
                  "litept", "anchorup", "freqfusion", "anyup", "rein", "sonata", "concerto",
                  "utonia", "jafar", "loftup", "uplift", "model.safetensors")
RUNTIME_NAMES = ("queue.json", "controller.json", "progress.json", "resource_snapshot.json",
                 "paths.json", "paths.local.json", "metadata.json", "run.json", "manifest.json")
MAX_REF_BYTES = 8 * 1024 * 1024


def git(path, *args):
    try:
        completed = subprocess.run(
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false",
             "-c", "core.untrackedCache=false", "-C", str(path), *args],
            capture_output=True, encoding="utf-8", errors="replace", timeout=5, check=True,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_info(path):
    if path.is_symlink() or not (path / ".git").exists():
        return None
    common = git(path, "rev-parse", "--path-format=absolute", "--git-common-dir")
    git_dir = git(path, "rev-parse", "--absolute-git-dir")
    upstream = git(path, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}")
    tracked = git(path, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")
    diff = git(path, "rev-list", "--left-right", "--count", "HEAD...@{upstream}") if upstream else None
    return {
        "kind": ("directory_git_repo" if (path / ".git").is_dir() else
                 "linked_worktree" if common and git_dir and common != git_dir else "gitfile_repo"),
        "head": git(path, "rev-parse", "HEAD"), "git_dir": git_dir, "common_dir": common,
        "worktrees": git(path, "worktree", "list", "--porcelain"),
        "tracked_dirty": bool(tracked) if tracked is not None else None,
        "tracked_status_sample": (tracked or "").splitlines()[:10],
        "untracked_state": "untracked contents are sampled separately",
        "upstream": upstream, "cached_ahead_behind": [int(n) for n in diff.split()] if diff else None,
    }


def symlink(path):
    is_junction = getattr(path, "is_junction", None)
    return path.is_symlink() or bool(is_junction and is_junction())


def children(path):
    with os.scandir(path) as entries:
        yield from (Path(entry.path) for entry in entries)


def inspect(path, limit, depth, references):
    stack = [(iter((path,)), 0)]
    count = size = files = errors = 0
    truncated = False
    assets, links, observed = [], [], []
    while stack and count < limit:
        iterator, level = stack[-1]
        try:
            item = next(iterator, None)
        except OSError:
            errors += 1
            stack.pop()
            continue
        if item is None:
            stack.pop()
            continue
        count += 1
        try:
            if symlink(item):
                links.append({"path": str(item), "target": os.readlink(item)})
                continue
            if item.is_dir():
                if any(name in item.name.lower() for name in RESOURCE_NAMES):
                    observed.append(str(item))
                if level < depth and item.name not in {".git", "__pycache__"}:
                    stack.append((children(item), level + 1))
                else:
                    truncated = True
            elif item.is_file():
                stat = item.stat()
                size += stat.st_size
                files += 1
                if item.suffix.lower() in ARTIFACTS or any(n in item.name.lower() for n in RESOURCE_NAMES):
                    if len(assets) < 30:
                        assets.append({"path": str(item), "bytes": stat.st_size})
                if item.name in RUNTIME_NAMES or item.name.endswith(("_snapshot.py", "_snapshot.json")):
                    references.add(item)
        except OSError:
            errors += 1
    return {"entries_seen": count, "files_seen": files, "visible_logical_bytes": size,
            "sample_complete": not (stack or truncated or errors), "read_errors": errors,
            "artifact_sample": assets, "named_resources": observed[:30], "links": links[:30]}


def contained(path, root):
    try:
        return path.resolve().is_relative_to(root)
    except (OSError, RuntimeError):
        return False


def referenced_paths(source, root):
    if not contained(source, root):
        return []
    try:
        if not source.is_file() or source.stat().st_size > MAX_REF_BYTES:
            return []
        content = source.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    pattern = re.escape(root.as_posix() + "/") + r"""[^\s"'<>;,|\\{}\[\]]+"""
    return sorted({match.rstrip("):") for match in re.findall(pattern, content)})


def evidence_hits(entries, refs):
    matches = {str(path): [] for path in entries}
    for source, names in refs.items():
        for name in names:
            for path in entries:
                root = path.as_posix()
                if (name == root or name.startswith(root + "/")) and source not in matches[str(path)]:
                    matches[str(path)].append(source)
    return matches


def processes(pids, root):
    output = []
    for pid in pids:
        row = {"pid": pid}
        try:
            cwd = (Path("/proc") / str(pid) / "cwd").resolve(strict=True)
            row["project_cwd"] = str(cwd) if cwd.is_relative_to(root) else None
        except (OSError, RuntimeError):
            row["project_cwd"] = None
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/jovyan/zzx"))
    parser.add_argument("--entries", type=int, default=180, help="Maximum entries per candidate")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--scope", choices=("primary", "all"), default="all")
    parser.add_argument("--pid", type=int, action="append", default=[])
    parser.add_argument("--reference", type=Path, action="append", default=[],
                        help="Additional known config, queue, source or snapshot file under root")
    parser.add_argument("--cache", type=Path, action="append", default=[],
                        help="Sample an additional known asset/cache directory under root")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir() or args.entries < 1 or args.depth < 0 or any(pid < 1 for pid in args.pid):
        parser.error("expected an existing root, positive entries/PIDs, and nonnegative depth")
    entries = [root / name for name in (LEGACY if args.scope == "all" else LEGACY[:2])]
    if args.scope == "all":
        for pattern in GLOBS:
            entries.extend(islice(root.glob(pattern), 50))
    for cache in args.cache:
        if not cache.is_absolute() or not contained(cache, root):
            parser.error(f"cache must be absolute and under root: {cache}")
        if cache not in entries:
            entries.append(cache)
    for reference in args.reference:
        if not reference.is_absolute() or not contained(reference, root):
            parser.error(f"reference must be absolute and under root: {reference}")
    project = root / "pointcloud"
    active = project / "runs/phase4_full_20261130_r01"
    references = set(args.reference)
    references.update(active / name for name in RUNTIME_NAMES)
    recovery = project / "workspace/recovery/20261206"
    references.add(recovery / "configs/paths.local.json")
    caches = {}
    for key in ("CONDA_PREFIX", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME",
                "XDG_CACHE_HOME", "PYTHONPATH", "TMPDIR"):
        values = [value for value in os.environ.get(key, "").split(os.pathsep) if value]
        caches[key] = [value if contained(Path(value), root) else "<outside root>" for value in values]
    rows = []
    refs = {"env:" + key: values for key, values in caches.items() if values}
    for entry in entries:
        linked = symlink(entry)
        present = linked or entry.exists()
        git_data = git_info(entry) if present and not linked else None
        if git_data:
            references.add(entry / "configs/paths.local.json")
            refs[f"git:{entry.name}"] = [value for value in (git_data["git_dir"], git_data["common_dir"])
                                        if value]
            refs[f"git:{entry.name}"].extend(line[9:] for line in (git_data["worktrees"] or "").splitlines()
                                               if line.startswith("worktree "))
        local = inspect(entry, args.entries, args.depth, references) if present and (linked or contained(entry, root)) else None
        if local:
            refs[f"symlink:{entry.name}"] = [
                (Path(link["path"]).parent / link["target"]).as_posix() for link in local["links"]
            ]
        rows.append({"path": str(entry), "present": present, "git": git_data, "sample": local,
                     "purpose_and_ownership": "verify with provenance/owner",
                     "unique_artifacts": "unverified", "disposition": "retain pending review"})
    inherited = processes(args.pid, root)
    for row in inherited:
        if row["project_cwd"]:
            refs[f"pid:{row['pid']}"] = [row["project_cwd"]]
    for path in sorted(references):
        refs[str(path)] = referenced_paths(path, root)
    hits = evidence_hits(entries, refs)
    for row in rows:
        row["known_reference_sources"] = hits[row["path"]]
    print(json.dumps({
        "root": str(root), "entries": rows, "selected_process_cwds": inherited, "environment_paths": caches,
        "reference_files_checked_or_absent": sorted(map(str, references)),
        "scope": "local metadata sample; skips symlink targets and .git traversal; Git upstream refs are cached",
        "limitations": "No content hashes, full size totals, proof of uniqueness or proof of safe removal.",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
