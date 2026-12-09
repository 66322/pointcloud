"""Check, fetch, or register fixed research assets in an independent workspace."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from .campaign import controller_lock
from .common import read_json, sha256
from .diagnostic_upstream import audit_upstream
from .resource_audit import DITR_PIN, PINS, check


PROJECT = Path("/home/jovyan/zzx/pointcloud")
SOURCES = dict(litept_repo="prs-eth/LitePT", anchorup_repo="KotaroHorikawa/AnchorUp",
               freqfusion_repo="Linwei-Chen/FreqFusion", dinov2_repo="facebookresearch/dinov2",
               dinov3_repo="facebookresearch/dinov3", pointcept_ptv3_repo="Pointcept/PointTransformerV3")
WEIGHTS = {
    "anchorup_weight": (
        "r03_r04/anchorup-bilinear-d128-25k.pth",
        "https://github.com/KotaroHorikawa/AnchorUp/releases/download/weights/anchorup-bilinear-d128-25k.pth",
        683236, "5f0deb4d14bab3088bde642c8649eb2a36b92e6d0d346d2ee4f5d1375441805c"),
    "dinov2_vitg14_reg_weight": (
        "pretrained/dinov2_vitg14_reg4_pretrain.pth",
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_reg4_pretrain.pth",
        4546140349, "746ecb8c6301c645c5c855be91687d274587d6e48fdaec4a729753160b34a283"),
    "dinov3_vitl16_weight": ("pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", None, None, None),
    "sonata_small_weight": (
        "pointcept/pretrained/sonata_small.pth", None, 154699705,
        "ee5dae277dde1d164499579a6b17d0bd38df4e4286b0f1ba21a82f8cc14270d1"),
    "concerto_origin_weight": (
        "pointcept/pretrained/concerto_base_origin.pth", None, 433990557,
        "734ec9cfa7924e9d268c4af697e39dcd22469aa64205b448a9d79634e78c2a89"),
    "utonia_tiny_weight": (
        "pointcept/pretrained/utonia_tiny.pth", None, 37390848,
        "e49a1944403d4ec3df459537fb7d5b132326736d0ebdb7c5a74868f3fa50d137"),
    "litept_author_weight": (
        "litept/reference/nuscenes_litept_s_best.pth", None, 152723619,
        "95f151f6edcfbf315cd06df6afd261f2a2fde300d3c693dd26b1305d642ecc30"),
}


def weight_matches(path, size, digest):
    if not path.is_file() or not digest:
        return False
    before = path.stat()
    if not before.st_size or size is not None and before.st_size != size:
        return False
    actual = sha256(path)
    after = path.stat()
    return actual == digest and (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)


def transport_env(proxy):
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    if proxy:
        env.update(https_proxy=proxy, HTTPS_PROXY=proxy)
    return dict(env, GIT_TERMINAL_PROMPT="0")


def fetch_weight(target, url, size, digest, env):
    if target.exists() or target.is_symlink():
        if weight_matches(target, size, digest):
            return
        raise ValueError("Existing target is incomplete or differs from its expected digest")
    if not url or not digest:
        raise ValueError("A published URL and an expected SHA-256 are needed for download")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if partial.is_symlink():
        raise ValueError("The download staging path must be a local file")
    if not weight_matches(partial, size, digest):
        subprocess.run(["curl", "--disable", "--fail", "--silent", "--show-error", "--location",
                        "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "30",
                        "--continue-at", "-", "--output", str(partial), url], env=env, check=True)
    if not weight_matches(partial, size, digest):
        raise ValueError("Download retained as .part because its size or digest did not match")
    # An exclusive hard link publishes verified bytes without replacing anything.
    os.link(partial, target)
    partial.unlink()


def fetch_source(target, remote, pin, env):
    target.mkdir(parents=True, exist_ok=False)
    for args in (("init", "--quiet"), ("fetch", "--depth", "1", f"https://github.com/{remote}.git", pin),
                 ("checkout", "--detach", "--quiet", pin)):
        subprocess.run(["git", "-C", str(target), *args], env=env, check=True)


def registry(project, base, assets, digests, fetch, proxy):
    third = project / "workspace/third_party"
    resources = project / "workspace/resources"
    wanted = dict(base, **assets)
    paths = dict(base)
    report = {}
    locks = project / "workspace/tmp/resource-locks"
    if fetch:
        if not all(folder.resolve().is_relative_to(project) for folder in (third, resources, locks)):
            raise ValueError("Download destinations must stay within the registered project")
        locks.mkdir(parents=True, exist_ok=True)
    env = transport_env(proxy)
    for key, remote in SOURCES.items():
        target = third / remote.rsplit("/", 1)[-1]
        candidates = [Path(wanted[key])] if key in wanted else [target]
        if key not in wanted and third.is_dir():
            candidates.extend(p for p in sorted(third.iterdir()) if p != target and (p / ".git").exists())
        pin_key = key.removesuffix("_repo") + "_commit"
        paths.pop(key, None)
        paths.pop(pin_key, None)
        pin = PINS[key]
        try:
            found = next((p for p in candidates if check(key, {key: str(p), pin_key: pin})["status"] == "repo_checked"), None)
            if found is None and key in fetch and key not in wanted:
                if not target.resolve().is_relative_to(third.resolve()):
                    raise ValueError("Source destination escapes workspace/third_party")
                with controller_lock(locks, key + ".lock"):
                    if not target.exists():
                        fetch_source(target, remote, pin, env)
                    if check(key, {key: str(target), pin_key: pin})["status"] == "repo_checked":
                        found = target
            if found is None:
                raise ValueError("No clean checkout at the reviewed commit")
            paths.update({key: str(found.resolve()), pin_key: pin})
            report[key] = {"status": "verified", "path": paths[key], "commit": pin}
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            report[key] = {"status": "unavailable", "detail": str(error)}
    for key, (relative, url, size, published) in WEIGHTS.items():
        paths.pop(key, None)
        default = resources / relative
        target = Path(wanted.get(key, default))
        digest = published or digests.get(key)
        try:
            if not target.is_absolute():
                raise ValueError("Registered asset path must be absolute")
            verified = weight_matches(target, size, digest)
            if not verified and key in fetch:
                if target != default or not target.resolve().is_relative_to(resources.resolve()):
                    raise ValueError("Downloads only write the registered workspace resource destination")
                with controller_lock(locks, key + ".lock"):
                    fetch_weight(target, url, size, digest, env)
                verified = True
            if not verified:
                raise ValueError("Missing complete checkpoint or matching trusted SHA-256")
            paths[key] = str(target.resolve())
            report[key] = {"status": "verified", "path": paths[key], "bytes": target.stat().st_size, "sha256": digest}
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            report[key] = {"status": "unavailable", "detail": str(error)}
    return paths, report


def inspect_environment(paths, out):
    # Import each optional backend in a clean child process of the current interpreter.
    commands = {
        "litept": [sys.executable, "-B", "-c",
                   "import json,sys; from pointcloud_lab.point_backbones import load_litept; "
                   "model=load_litept(json.load(open(sys.argv[1], encoding='utf8')), in_channels=4); "
                   "from libs.pointrope import PointROPE; print(type(model).__name__, PointROPE.__module__)", str(out)],
        **{name: [sys.executable, "-B", "-m", "scripts.check_research_upsamplers", name, "--paths", str(out)]
           for name in ("anchorup", "freqfusion")},
    }
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    results = {}
    for name, command in commands.items():
        if name + "_repo" not in paths or name == "anchorup" and "anchorup_weight" not in paths:
            results[name] = {"status": "missing_verified_asset"}
            continue
        try:
            run = subprocess.run(command, env=env, text=True, capture_output=True, timeout=90)
            results[name] = {"status": "host_checked" if run.returncode == 0 else "host_check_failed",
                             "output": (run.stdout + run.stderr)[-3000:], "cuda_verified": False}
        except subprocess.TimeoutExpired:
            results[name] = {"status": "host_check_timed_out"}
    return results


def entries(values, keys, parser):
    result = {}
    for item in values:
        key, sep, value = item.partition("=")
        if not sep or key not in keys or key in result or not value:
            parser.error(f"Expected a distinct registered key in {item!r}")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-paths", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--ditr-root", type=Path)
    parser.add_argument("--asset", action="append", default=[], metavar="KEY=PATH")
    parser.add_argument("--sha256", action="append", default=[], metavar="KEY=DIGEST")
    parser.add_argument("--fetch", action="append", default=[], choices=tuple(SOURCES) + tuple(WEIGHTS))
    parser.add_argument("--proxy", help="Optional HTTPS proxy, or use HTTPS_PROXY from the environment")
    parser.add_argument("--check-env", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("Write a new registry path")
    base = read_json(args.base_paths)
    if args.ditr_root:
        base["ditr_root"] = str(args.ditr_root.resolve(strict=True))
    if base.get("expected_upstream_commit") != DITR_PIN:
        parser.error("Expected the registered DITR source pin")
    audit, _ = audit_upstream(base)
    assets = entries(args.asset, SOURCES.keys() | WEIGHTS.keys(), parser)
    digests = entries(args.sha256, {"dinov3_vitl16_weight"}, parser)
    if any(not re.fullmatch("[0-9a-f]{64}", digest) for digest in digests.values()):
        parser.error("Expected a full lowercase SHA-256")
    paths, report = registry(args.project.resolve(), base, assets, digests, set(args.fetch), args.proxy)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(paths, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"registry": str(args.out), "ditr": audit, "assets": report,
                      "environment": inspect_environment(paths, args.out) if args.check_env else None},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
