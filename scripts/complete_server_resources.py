"""Manual server-side downloads. Run from the directory containing pointcloud/."""
import argparse
import csv
import getpass
import hashlib
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import urlsplit
import zipfile


WEIGHT_BYTES = {"volt": 377786589, "vavit": 637386490}
VOLT = "https://huggingface.co/KadirYilmaz/Volt/resolve/main/Volt_experiments/single_dataset/nuscenes/model/model_best.pth"
VAVIT = "https://github.com/valeoai/VaViT/releases/download/v0.1.0/nuscenes.tgz"
LABELS = "https://semantic-kitti.org/assets/data_odometry_labels.zip"
STF_SHA = "636a3c36c25fafc1a3d84e871c21c48c35336bd6fddeea1099ae346badc40d6a"
VOLT_SHA = "ea30225795465cf46e135ac86ee7cd7fdd6cd29d6f4dbed3335550bab90f1dbb"
KITTI_COUNTS = (4541, 1101, 4661, 801, 271, 2761, 1101, 1101, 4071, 1591, 1201,
                921, 1061, 3281, 631, 1901, 1731, 491, 1801, 4981, 831, 2721)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_hash(path, expected):
    print("核对 SHA-256", path, flush=True)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    require(h.hexdigest() == expected, f"哈希不符，原件已保留，请核对版本：{path}")


def free_space(folder, needed):
    free = shutil.disk_usage(folder).free
    require(free > needed + 2**30, f"空间不足：{folder} 可用 {free/2**30:.1f} GiB，另需写入 {needed/2**30:.1f} GiB")


def download(part, url, size=None):
    require(not part.is_symlink(), f"拒绝写入符号链接：{part}")
    part.parent.mkdir(parents=True, exist_ok=True)
    if size:
        have = part.stat().st_size if part.exists() else 0
        require(have <= size, f"断点过大：{part}")
        if have == size:
            return
        free_space(part.parent, size - have)
    print(f"下载或续传 {part}", flush=True)
    if not url:
        require(sys.stdin.isatty(), "请在交互终端输入官方 HTTPS 文件直链，或先按说明放入压缩包")
        url = getpass.getpass("粘贴该文件的官方 HTTPS 直链（输入隐藏，不要粘贴账号密码或网页地址）：")
    u = urlsplit(url)
    require(u.scheme == "https" and u.hostname and not u.username and not u.password
            and not any(c in url for c in '"\\') and url.isprintable() and ' ' not in url,
            "需要 HTTPS 文件直链")
    # Keep signed URLs out of argv, logs and shell history. Ignore any local curl config.
    result = subprocess.run(["curl", "-q", "--fail", "--location", "--proto", "=https",
                             "--retry", "3", "--connect-timeout", "30", "--continue-at", "-",
                             "--output", str(part), "--config", "-"],
                            input=f'url = "{url}"\n', text=True)
    require(result.returncode == 0, f"下载中断（curl {result.returncode}），保留断点 {part}")


def weights(folder, kind):
    volt = kind == "volt"
    final = folder / ("Volt/model_best.pth" if volt else "VaViT/nuscenes.tgz")
    size = WEIGHT_BYTES[kind]
    require(not final.is_symlink(), f"请先检查已有链接：{final}")
    source = final if final.exists() else final.with_name(final.name + ".part")
    if source != final:
        download(source, VOLT if volt else VAVIT, size)
    require(source.stat().st_size == size, f"大小不符：{source}")
    if volt:
        check_hash(source, VOLT_SHA)
    else:
        # No published digest in the project protocol. Copy only the two regular files.
        import gzip
        with gzip.open(source) as f:
            while f.read(4 << 20):
                pass
        with tarfile.open(source, "r:gz") as tar:
            for name in ("ckpt_best.pth", "ckpt_last.pth"):
                matches = [m for m in tar if m.isfile() and Path(m.name).name == name and m.size > 0]
                require(len(matches) == 1, f"归档成员缺失或重名：{name}")
                target = final.parent / name
                free_space(final.parent, matches[0].size)
                with tempfile.TemporaryDirectory(dir=final.parent) as tmp:
                    new = Path(tmp) / name
                    with tar.extractfile(matches[0]) as src, new.open("xb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    if target.exists():
                        import filecmp
                        require(filecmp.cmp(new, target, shallow=False), f"已有同名不同权重：{target}")
                    else:
                        os.link(new, target)
    if source != final:
        os.link(source, final)  # exclusive publication, never replace a previous result
        source.unlink()
    print("VOLT_AUTHOR_WEIGHT" if volt else "R04_AUTHOR_RUN_DIR", final if volt else final.parent)


def archive(data, dataset, version, name, url=None, members=None):
    target = data / "archives" / dataset / version / name
    part = data / "staging" / dataset / version / (name + ".part")
    require(not part.is_symlink(), f"拒绝使用符号链接断点：{part}")
    source = target if target.exists() else part
    if source == part and not (part.is_file() and zipfile.is_zipfile(part)):
        download(part, url)
    require(zipfile.is_zipfile(source), f"不是有效 ZIP。核对下载权限和直链，检查 {source}")
    with zipfile.ZipFile(source) as z:
        require(any(not m.is_dir() and m.file_size and (not members or members(m.filename))
                    for m in z.infolist()), f"请检查压缩包种类：{source}")
    if source != target:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(part, target)
        part.unlink()
    return target


def extract(packs, data, dataset, version, validate, prefix=""):
    dest = data / "raw" / dataset / version
    if dest.exists():
        validate(dest)
        print("已存在，未写入", dest)
        return
    stage = data / "staging" / dataset / version
    stage.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    required = 0
    for pack in packs:
        with zipfile.ZipFile(pack) as z:
            required += sum(f.file_size for f in z.infolist())
    free_space(stage, required)
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        temp = Path(tmp)
        for pack in packs:
            print("解压并核对 CRC", pack, flush=True)
            with zipfile.ZipFile(pack) as z:
                for member in z.infolist():
                    path = PurePosixPath(member.filename)
                    require(not path.is_absolute() and ".." not in path.parts
                            and "\\" not in member.filename and ":" not in member.filename,
                            "ZIP 含不安全路径")
                    if member.is_dir():
                        continue
                    if prefix and path.parts[0].lower() == prefix.lower():
                        path = path.relative_to(path.parts[0])
                    out = temp.joinpath(*path.parts)
                    out.parent.mkdir(exist_ok=True, parents=True)
                    with z.open(member) as src:
                        if out.exists():
                            # KITTI archives can repeat the same timestamps and calibration.
                            with out.open("rb") as previous:
                                while True:
                                    block = src.read(1 << 20)
                                    require(previous.read(1 << 20) == block, f"压缩包内容冲突：{path}")
                                    if not block:
                                        break
                        else:
                            with out.open("xb") as dst:
                                shutil.copyfileobj(src, dst, 1 << 20)
        validate(temp)
        require(not dest.exists() and not dest.is_symlink(), f"目标已存在：{dest}")
        temp.rename(dest)
    print("目录", dest)


def validate_stf(folder):
    for split, count in (("train", 1326), ("val", 250), ("test", 500)):
        root = folder / split
        listing = root / (split + ".txt")
        if listing.exists() or split == "val":
            with listing.open(encoding="utf-8-sig") as f:
                rows = [r[0] for r in csv.reader(f) if r]
        else:
            rows = [p.stem for p in (root / "velodyne").glob("*.bin")]
        require(len(rows) == len(set(rows)) == count, f"划分不符：{split}")
        for kind, pattern in (("velodyne", "*.bin"), ("labels", "*.label"), ("images", "*")):
            stems = {p.stem for p in (root / kind).glob(pattern) if p.is_file() and p.stat().st_size}
            require(stems == set(rows), f"帧配对不符：{split}/{kind}")
    for name in ("calib_cam_stereo_left.json", "calib_tf_tree_full.json"):
        require((folder / "calib" / name).stat().st_size, name)


def validate_kitti(folder):
    for seq, count in enumerate(KITTI_COUNTS):
        root = folder / "sequences" / f"{seq:02d}"
        calibration = (root / "calib.txt").read_text()
        require("P2:" in calibration and "Tr:" in calibration, f"缺少 P2 或 Tr：{root}")
        times = list(map(float, (root / "times.txt").read_text().split()))
        require(len(times) == count and all(map(math.isfinite, times))
                and all(a < b for a, b in zip(times, times[1:])), f"时间表错误：{root}")
        for i in range(count):
            scan = (root / "velodyne" / f"{i:06d}.bin").stat().st_size
            require(scan > 0 and scan % 16 == 0, f"点云异常：{root}/{i}")
            require((root / "image_2" / f"{i:06d}.png").stat().st_size, f"缺图：{root}/{i}")
            if seq <= 10:
                label = (root / "labels" / f"{i:06d}.label").stat().st_size
                require(label * 4 == scan, f"标签长度不符：{root}/{i}")


def validate_whu(folder):
    suffixes = {".las", ".laz", ".ply", ".txt", ".h5", ".npy", ".pcd", ".xyz", ".bin"}
    require(any(p.is_file() and p.suffix.lower() in suffixes and p.stat().st_size > 1024
                and not p.name.lower().startswith("readme") for p in folder.rglob("*")),
            "未找到候选点云文件，请核实官方包格式")
    print("WHU 仅检查压缩包及候选文件，使用前请对照官方划分查验内容。")


def run(action, root):
    project, data = root / "pointcloud", root / "pointcloud_data"
    require(project.is_dir() and data.is_dir(), "请在同时包含 pointcloud 和 pointcloud_data 的目录运行")
    if action in ("volt", "vavit"):
        weights(project / "external/weights", action)
    elif action == "stf":
        installed = data / "raw/SemanticSTF/2023"
        if installed.exists():
            validate_stf(installed)
            print("已存在", installed)
            return
        source = project / "data/archives/SemanticSTF.zip"
        check_hash(source, STF_SHA)
        extract([source], data, "SemanticSTF", "2023", validate_stf, "SemanticSTF")
    elif action == "kitti":
        name, version = "SemanticKITTI", "odometry"
        dest = data / "raw" / name / version
        if dest.exists():
            validate_kitti(dest)
            print("已存在", dest)
            return
        # Refuse an oversized transfer before requesting any URLs. After
        # reading the ZIP directories, extract() checks exact expanded size.
        remaining = 145_200_000_000
        for kind in ("velodyne", "color", "calib", "labels"):
            filename = f"data_odometry_{kind}.zip"
            candidates = (data / "archives" / name / version / filename,
                          data / "staging" / name / version / (filename + ".part"))
            remaining -= max((p.stat().st_size for p in candidates if p.is_file()), default=0)
        free_space(data, max(0, remaining))
        packs = []
        for kind, member in (("calib", "calib.txt"), ("velodyne", "velodyne/000000.bin"),
                             ("color", "image_2/000000.png"), ("labels", "labels/000000.label")):
            packs.append(archive(data, name, version, f"data_odometry_{kind}.zip",
                                 LABELS if kind == "labels" else None,
                                 lambda p: p.endswith("sequences/08/" + member)))
        extract(packs, data, name, version, validate_kitti, "dataset")
    elif action.startswith("whu-"):
        name, version = "WHU-Urban-3D", action[4:].upper()
        if (data / "raw" / name / version).exists():
            validate_whu(data / "raw" / name / version)
            print("已存在", data / "raw" / name / version)
            return
        pack = archive(data, name, version, "WHU-" + version + ".zip")
        extract([pack], data, name, version, validate_whu)
    else:
        for folder in (data, project / "external/weights"):
            print(folder, "可用 GiB", round(shutil.disk_usage(folder if folder.exists() else project).free / 2**30, 2))
        print("只读预览。按需单独指定 volt、vavit、stf、kitti、whu-als 或 whu-mls。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "volt", "vavit", "stf", "kitti", "whu-als", "whu-mls"),
                        nargs="?", default="status")
    try:
        run(parser.parse_args().action, Path.cwd())
    except (OSError, ValueError, zipfile.BadZipFile, tarfile.TarError, EOFError) as error:
        sys.exit(f"停止，请检查文件或授权：{error}")
