#!/usr/bin/env python3
"""Fetch registered author assets while the experiment batch is running."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import pickle
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile


FULL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FULL.parent))
from pointcloud_lab.common import sha256


REPOS = {
    "R01_litept": ("LITEPT_REPO", "LitePT"),
    "R02_volt": ("VOLT_REPO", "Volt"),
    "R03_pointcnnpp": ("R03_POINTELLIGENCE_DIR", "pointelligence"),
    "R04_vavit": ("R04_VAVIT_DIR", "VaViT"),
    "R05_rangevim": ("RANGEVIM_REPO", "RangeViM"),
    "R06_geoid": ("GEOID_REPO", "GeoID"),
    "R07_utonia": ("POINTCEPT_ROOT", "Pointcept-77f87ab"),
    "R08_vino": ("VINO_REPO", "VINO"),
}


def read_protocol(name):
    return json.loads((FULL / "reproduction" / name / "protocol.json").read_text(encoding="utf-8"))


def unique_path(root, keys):
    with tempfile.NamedTemporaryFile(prefix=keys, dir=root, delete=False) as handle:
        return Path(handle.name)


def publish(config, updates):
    if not updates:
        return
    settings = json.loads(config.read_text(encoding="utf-8"))
    for key, value in updates.items():
        previous = settings.get(key)
        if previous and ((key.endswith("_commit") and previous != value) or Path(previous).is_absolute() and Path(previous).exists()):
            continue
        settings[key] = str(value)
    temporary = unique_path(config.parent, config.stem + ".")
    temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(config)


def git(repo, *args):
    return subprocess.check_output(("git", "-C", str(repo), *args), text=True).strip()


def checkout(root, name, url, pin, *, submodules=False):
    repo = root / name
    if not (repo / ".git").exists():
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "remote", "add", "origin", url)
    has_head = subprocess.run(("git", "-C", str(repo), "rev-parse", "--verify", "HEAD"),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not has_head and git(repo, "remote", "get-url", "origin") == url and not git(repo, "status", "--porcelain"):
        git(repo, "fetch", "--depth=1", "origin", pin)
        git(repo, "checkout", "--detach", "FETCH_HEAD")
    if git(repo, "rev-parse", "HEAD") != pin or git(repo, "status", "--porcelain"):
        raise ValueError(f"Expected the clean author checkout at {pin}: {repo}")
    if submodules:
        git(repo, "submodule", "update", "--init", "--recursive", "--depth=1")
    return repo


def fetch(output, *, url=None, digest=None, size=None, huggingface=None, drive=None):
    def verify(path):
        if size and path.stat().st_size != size:
            raise ValueError(f"Unexpected size for {path}")
        actual = sha256(path)
        if digest and actual != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Empty file {path}")
        return actual

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        print(f"[reuse] {output} SHA-256={verify(output)}", flush=True)
        return output
    partial = output.with_name(output.name + ".part")
    if size and shutil.disk_usage(output.parent).free < size - (partial.stat().st_size if partial.exists() else 0):
        raise OSError(f"Not enough disk space to fetch {output} ({size} bytes)")
    if huggingface:
        stage = output.parent / ".hf-download"
        env = os.environ | {"HF_HUB_OFFLINE": "0"}
        subprocess.run(("hf", "download", huggingface, output.name, "--local-dir", str(stage)), env=env, check=True)
        partial = stage / output.name
    elif drive:
        subprocess.run(("gdown", "--fuzzy", "--continue", drive, "-O", str(partial)), check=True)
    else:
        subprocess.run(("curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "20",
                        "--continue-at", "-", "--output", str(partial), url), check=True)
    if output.suffix == ".pth":
        with partial.open("rb") as handle:
            header = handle.read(2)
            if header != b"PK" and not header.startswith(b"\x80"):
                raise ValueError(f"Downloaded file does not look like a PyTorch checkpoint: {partial}")
    actual = verify(partial)
    partial.replace(output)
    print(f"[ready] {output} SHA-256={actual}", flush=True)
    return output


def read_val_zip(archive, destination):
    """Install only evaluation files needed by the current SemanticSTF experiment."""
    if (destination / "val/val.txt").is_file():
        return destination
    with zipfile.ZipFile(archive) as source:
        wanted = []
        for member in source.infolist():
            parts = PurePosixPath(member.filename).parts
            if member.is_dir() or not parts or parts[0] == "/" or ".." in parts or "\\" in member.filename:
                continue
            if parts[0].casefold() == "semanticstf":
                parts = parts[1:]
            if parts and parts[0] in {"val", "calib"}:
                wanted.append((Path(*parts), member))
        listing = {entry.as_posix() for entry, _ in wanted}
        mandatory = {"val/val.txt", "calib/calib_cam_stereo_left.json", "calib/calib_tf_tree_full.json"}
        if not mandatory.issubset(listing):
            raise ValueError(f"Official archive is missing evaluation files: {sorted(mandatory - listing)}")
        if sum(name.startswith("val/velodyne/") and name.endswith(".bin") for name in listing) != 250 or sum(name.startswith("val/labels/") and name.endswith(".label") for name in listing) != 250:
            raise ValueError("Expected all 250 SemanticSTF validation scans and labels")
        if shutil.disk_usage(destination.parent).free < sum(member.file_size for _, member in wanted):
            raise OSError("Not enough disk space to unpack SemanticSTF validation")
        staged = Path(tempfile.mkdtemp(prefix="semanticstf-val.", dir=destination.parent))
        for relative, member in wanted:
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as read, target.open("wb") as write:
                shutil.copyfileobj(read, write, 1024 * 1024)
        staged.rename(destination)
    return destination


def assets(project, config, include_stf):
    external = project / "external"
    weights = external / "weights"
    external.mkdir(exist_ok=True)
    initial = json.loads(config.read_text(encoding="utf-8"))
    correction = json.loads((FULL / "experiments/fusion/frozen_student_correction/configs/correction_50ep.json").read_text(encoding="utf-8"))
    large_image = json.loads((FULL / "experiments/image/large_image_inference/configs/large_image_inference.json").read_text(encoding="utf-8"))
    t0 = project / correction["students"]["t0"]["weight"]
    l2 = project / large_image["reuse_weights"]["relative_path"]
    if t0.is_file():
        if sha256(t0) == correction["students"]["t0"]["weight_sha256"]:
            publish(config, {"t0_weight": t0})
        else:
            print(f"[skip] T0 SHA-256 mismatch: {t0}", flush=True)
    if l2.is_file():
        publish(config, {"l2_control_weight": l2})
    existing_data = initial.get("data_root")
    if existing_data:
        data = Path(existing_data)
        raw = data / "raw"
        if (raw / "v1.0-trainval/sample.json").is_file() and (raw / "samples/LIDAR_TOP").is_dir():
            publish(config, {"raw_root": raw, "NUSCENES_RAW": raw})
        # Only inspect the server's existing project indices, never a downloaded pickle.
        indices = {}
        try:
            for split, expected in (("train", 28130), ("val", 6019)):
                with (data / "info" / f"nuscenes_infos_10sweeps_{split}.pkl").open("rb") as stream:
                    records = pickle.load(stream)
                    if len(records) == expected:
                        indices[split] = records[0]
        except (OSError, pickle.UnpicklingError, EOFError, TypeError) as error:
            print(f"[skip] existing nuScenes indices: {error}", flush=True)
        if len(indices) == 2:
            def has_files(*keys):
                return all(row.get(key) and (raw / row[key]).is_file()
                           for row in indices.values() for key in keys)
            if has_files("lidar_path", "gt_segment_path"):
                reuse = {"LITEPT_DATA": data}
                if has_files("gt_panoptic_path"):
                    reuse.update(VOLT_DATA=data, VINO_DATA=data)
                publish(config, reuse)

    anyup = read_protocol("A01_anyup")["fixed_assets"]["anyup"]
    yield "AnyUp code", lambda: {"anyup_repo": checkout(external, "anyup", anyup["repo"], anyup["commit"]),
                                 "anyup_commit": anyup["commit"]}
    yield "AnyUp weights", lambda: {"anyup_paper_weight": fetch(weights / "anyup/anyup_paper.pth",
                                                                url=anyup["weight_url"], digest=anyup["weight_sha256"])}
    for package, (key, name) in REPOS.items():
        source = read_protocol(package)
        source = source.get("official") or source.get("repository") or source
        url = source.get("repo") or source["url"]
        pin = source["commit"]
        yield name + " code", lambda key=key, name=name, url=url, pin=pin: {
            key: checkout(external, name, url, pin, submodules=key == "R03_POINTELLIGENCE_DIR")}

    def registered(package, index, key, output):
        item = read_protocol(package)["weights"][index]
        return {key: fetch(weights / output, url=item["url"], digest=item["expected_sha256"],
                           size=item["expected_bytes"])}

    yield "LitePT author weights", lambda: registered("R01_litept", 0, "LITEPT_AUTHOR_WEIGHT", "LitePT/model_best.pth")
    yield "Volt teacher weights", lambda: registered("R02_volt", 0, "VOLT_TEACHER_WEIGHT", "Volt/nuscenes_unet_teacher.pth")
    yield "Volt author weights", lambda: registered("R02_volt", 1, "VOLT_AUTHOR_WEIGHT", "Volt/model_best.pth")

    for item, filename in zip(read_protocol("R03_pointcnnpp")["weights"], ("msc_model_last.pth", "finetune_model_best.pth")):
        folder = weights / "PointCNN++"
        def pointcnn(item=item, filename=filename, folder=folder):
            fetch(folder / filename, drive=item["url"])
            return {"R03_WEIGHTS_DIR": folder}
        yield "PointCNN++ " + filename, pointcnn

    def vavit():
        folder = weights / "VaViT"
        release = read_protocol("R04_vavit")["weights"][0]
        archive = fetch(folder / "nuscenes.tgz", url=release["url"], size=release["size_bytes"])
        with tarfile.open(archive) as source:
            for name in ("ckpt_last.pth", "ckpt_best.pth"):
                output = folder / name
                if output.is_file():
                    continue
                options = [m for m in source.getmembers() if m.isfile() and PurePosixPath(m.name).name == name]
                if len(options) != 1:
                    raise ValueError(f"Expected one {name} in the VaViT archive")
                pending = output.with_suffix(".pth.part")
                with source.extractfile(options[0]) as source_file, pending.open("wb") as target:
                    shutil.copyfileobj(source_file, target, 1024 * 1024)
                pending.replace(output)
        return {"R04_AUTHOR_RUN_DIR": folder}

    yield "VaViT author weights", vavit
    item = read_protocol("R07_utonia")["weights"][0]
    yield "Utonia author weights", lambda: {"UTONIA_WEIGHT": fetch(weights / "Utonia" / item["file"],
            url=item["url"].replace("/blob/", "/resolve/", 1), size=item["bytes"], digest=item["sha256"])}

    for stage in ("stage1", "stage2"):
        def vino(stage=stage):
            folder = weights / "VINO"
            fetch(folder / f"vino_outdoor_{stage}.pth", huggingface="adrkruse/VINO")
            return {"VINO_WEIGHTS_DIR": folder}
        yield "VINO " + stage, vino

    if include_stf:
        def semanticstf():
            data = project / "data"
            data.mkdir(exist_ok=True)
            folder = data / "SemanticSTF"
            ready = initial.get("semanticstf_root")
            if ready and (Path(ready) / "val/val.txt").is_file():
                return {}
            output = data / "archives/SemanticSTF.zip"
            partial = output.with_name(output.name + ".part")
            if not output.exists() and shutil.disk_usage(data).free < 7_000_000_000 - (partial.stat().st_size if partial.is_file() else 0):
                raise OSError("Not enough disk space for the approximately 7 GB SemanticSTF archive")
            archive = fetch(output,
                            url="https://huggingface.co/datasets/AR-X/SemanticSTF/resolve/main/SemanticSTF.zip",
                            digest="636a3c36c25fafc1a3d84e871c21c48c35336bd6fddeea1099ae346badc40d6a")
            return {"semanticstf_root": read_val_zip(archive, folder)}
        yield "SemanticSTF validation", semanticstf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--semanticstf", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    config = args.paths.resolve(strict=True)
    if not config.is_relative_to(project):
        parser.error("The server configuration must be inside the project directory")
    failed = []
    for name, action in assets(project, config, args.semanticstf):
        print(f"[start] {name}", flush=True)
        try:
            publish(config, action())
        except (OSError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile, tarfile.TarError) as error:
            print(f"[skip] {name}: {error}", flush=True)
            failed.append(name)
    if failed:
        print(f"[missing] {', '.join(failed)}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
