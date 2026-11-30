"""Read-only host/container inventory and two-GPU telemetry, without Torch."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import time

from .common import timestamp, write_json


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, PermissionError):
        return None


def cgroup_dirs(controller):
    """Resolve the process's cgroup in its mount namespace, leaf first."""
    paths = {}
    for line in (read_text("/proc/self/cgroup") or "").splitlines():
        _, names, group = line.split(":", 2)
        paths.update((name, PurePosixPath(group)) for name in names.split(","))
    for line in (read_text("/proc/self/mountinfo") or "").splitlines():
        left, right = line.split(" - ", 1)
        fs, _, options = right.split()[:3]
        v1 = fs == "cgroup" and controller in options.split(",")
        if not v1 and fs != "cgroup2":
            continue
        group = paths.get(controller if v1 else "")
        if group is None or ".." in group.parts:
            continue
        def unescape(value):
            return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)
        fields = left.split()
        root, mount = PurePosixPath(unescape(fields[3])), Path(unescape(fields[4]))
        if group.is_relative_to(root):
            relative = group.relative_to(root)
        elif root != PurePosixPath("/"):
            # cgroup namespace may report / for a subtree-mounted root.
            relative = group.relative_to("/")
        else:
            continue
        leaf = mount.joinpath(*relative.parts)
        for directory in (leaf, *leaf.parents):
            yield (1 if v1 else 2), directory
            if directory == mount:
                break


def group_locations(controller):
    return list(cgroup_dirs(controller)) or [
        (2, Path("/sys/fs/cgroup")), (1, Path(f"/sys/fs/cgroup/{controller}"))]


def memory_info():
    text = read_text("/proc/meminfo") or ""
    info = {}
    for line in text.splitlines():
        key, value = line.split(":", 1)
        info[key] = int(value.split()[0]) * 1024
    available = info.get("MemAvailable")
    limits = []
    for version, directory in group_locations("memory"):
        limit_file, current_file = (("memory.max", "memory.current") if version == 2 else
                                    ("memory.limit_in_bytes", "memory.usage_in_bytes"))
        cap = read_text((directory / limit_file).as_posix())
        usage = read_text((directory / current_file).as_posix())
        # v1 represents unlimited with a PAGE-aligned value near LONG_MAX.
        if cap and cap.isdigit() and int(cap) < 2**60 and usage is not None:
            limits.append((int(cap), int(usage), str(directory)))
    limit, current, group = min(limits, key=lambda item: item[0] - item[1]) if limits else (None, None, None)
    if limits:
        available = min(available if available is not None else limit, max(0, limit - current))
    return {"host_total_bytes": info.get("MemTotal"), "host_available_bytes": info.get("MemAvailable"),
            "cgroup_limit_bytes": limit, "cgroup_current_bytes": current,
            "limiting_cgroup": group,
            "conservative_available_bytes": available, "host_cached_bytes": info.get("Cached")}


def cpu_info():
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quotas, statistics = [], []
    for version, directory in group_locations("cpu"):
        if version == 2:
            amount, period = (read_text((directory / "cpu.max").as_posix()) or "max 0").split()
        else:
            amount = read_text((directory / "cpu.cfs_quota_us").as_posix()) or "-1"
            period = read_text((directory / "cpu.cfs_period_us").as_posix()) or "0"
        if amount != "max" and int(amount) > 0 and int(period) > 0:
            quotas.append({"version": version, "path": str(directory),
                           "quota_us": int(amount), "period_us": int(period),
                           "cores": int(amount) / int(period)})
        stats = read_text((directory / "cpu.stat").as_posix())
        if stats:
            statistics.append({"path": str(directory), "version": version,
                               **{key: int(val) for key, val in
                                  (line.split() for line in stats.splitlines())}})
    budget = min([affinity, *(quota["cores"] for quota in quotas)])
    return {"affinity_cpus": affinity, "budget": budget, "quotas": quotas, "cgroup_stats": statistics}


def cpu_count():
    return cpu_info()["budget"]


def gpu_info():
    fields = "index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu"
    try:
        result = subprocess.run(["nvidia-smi", "--id=0,1", "--query-gpu=" + fields,
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        return {"fields": fields.split(","), "rows": result.stdout.strip().splitlines(),
                "error": result.stderr.strip() if result.returncode else None}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def inventory(*, include_gpu=True, data_paths=()):
    memory, cpu = memory_info(), cpu_info()
    cores = int(cpu["budget"])
    loader_workers = 4 if cores >= 12 else 2 if cores >= 6 else 1
    idle_cores = max(0, cores - 2*loader_workers - 4)
    available = memory["conservative_available_bytes"]
    gib = 1024**3
    reserve = max(16*gib, available*.25) if available is not None else None
    cache = max(0, min(available*.5, available-reserve)) if available is not None else None
    storage = {}
    for source in data_paths:
        path = Path(source).resolve(strict=True)
        usage = shutil.disk_usage(path if path.is_dir() else path.parent)
        storage[str(path)] = {"device_id": path.stat().st_dev, "total_bytes": usage.total,
                              "used_bytes": usage.used, "free_bytes": usage.free}
    return {"at": timestamp(), "cpu_budget": cpu["budget"], "cpu": cpu, "memory": memory,
            "gpus": gpu_info() if include_gpu else None, "storage": storage,
            "shm": dict(zip(("total", "used", "free"), shutil.disk_usage("/dev/shm")))
                if Path("/dev/shm").exists() else None,
            "recommendation": {
                "gpu_jobs": 2, "loader_workers_per_gpu": loader_workers,
                "loader_prefetch_factor": 1, "cpu_threads_per_worker": 1,
                "cache_build_processes_when_idle": min(4, max(1, cores // 4)),
                "cache_build_processes_during_training": min(4, idle_cores),
                "combined_decoded_cache_target_bytes": int(cache) if cache is not None else None,
                "reserve_bytes": int(reserve) if reserve is not None else None,
                "note": "Starting budget only; inspect actual data wait, CPU quota, memory pressure and throughput"},
            "loadavg": read_text("/proc/loadavg"),
            "cpu_pressure": read_text("/proc/pressure/cpu"),
            "io_pressure": read_text("/proc/pressure/io"),
            "memory_pressure": read_text("/proc/pressure/memory"),
            "cpu_stat": (read_text("/proc/stat") or "").splitlines()[:1],
            "vm_stat": [line for line in (read_text("/proc/vmstat") or "").splitlines()
                        if line.split()[0] in {"pgmajfault", "pswpin", "pswpout", "pgpgin", "pgpgout"}]}


def process_identity(pid):
    text = read_text(f"/proc/{pid}/stat")
    if text:
        # comm is parenthesized and can contain spaces or parentheses.
        fields = text.rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    try:
        os.kill(pid, 0)
        return str(pid)
    except ProcessLookupError:
        return None
    except PermissionError:
        return str(pid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--cpu-only", action="store_true", help="Skip GPU sampling")
    parser.add_argument("--data-path", action="append", default=[], help="Optional registered data/cache filesystem")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("Positive sampling interval required")
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.pid is None:
        write_json(output, inventory(include_gpu=not args.cpu_only, data_paths=args.data_path))
        print(output)
        return
    identity = process_identity(args.pid)
    with output.open("x", encoding="utf-8", buffering=1) as stream:
        while identity is not None and process_identity(args.pid) == identity:
            stream.write(json.dumps(inventory(include_gpu=not args.cpu_only, data_paths=args.data_path),
                                    ensure_ascii=False) + "\n")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
