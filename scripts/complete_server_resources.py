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
    result = subprocess.run(["curl", "-q", "--globoff", "--fail", "--location", "--proto", "=https",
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


# Only public file metadata. The sharing URL and temporary session stay in memory.
ROAD_BYTES = 48947157838
ROAD_ENTRIES = 59877
ROAD_EXPANDED = 93022328967


def road_session(url):
    import http.cookiejar
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    with opener.open(urllib.request.Request(url, headers={"Range": "bytes=0-1023"}), timeout=60) as page:
        page.read(1024)
    return opener


def road_error(exc):
    """Do not include URLs, response bodies, cookies or signed query strings."""
    import socket
    import ssl
    reason = getattr(exc, "reason", exc)
    if isinstance(reason, ssl.SSLCertVerificationError):
        return f"TLS 证书校验失败（{reason.verify_code}），请检查服务器 CA 和网络"
    if isinstance(reason, socket.gaierror):
        return f"DNS 解析失败（{reason.errno}）"
    if isinstance(reason, TimeoutError):
        return "请求超时"
    if getattr(exc, "code", None):
        return f"HTTP {exc.code}"
    if isinstance(exc, RoadResponseError):
        return str(exc)
    return f"{type(reason).__name__} errno={getattr(reason, 'errno', None)}"


class RoadResponseError(OSError):
    pass


class RoadCurl:
    """Fallback transport using the server's curl TLS stack. One private session per retry."""
    def __init__(self, url, tmp):
        self.tmp = Path(tmp)
        self.cookies = self.tmp / "session"
        self.request(url, "0-1023", os.devnull, 4 * 2**20)

    def request(self, url, byte_range, output, limit):
        import email
        require(not any(ch in url for ch in '"\\') and url.isprintable(), "链接含有无效字符")
        cmd = ["curl", "-q", "--http1.1", "--globoff", "--proto", "=https", "--silent",
               "--location", "--connect-timeout", "25", "--max-time", "240",
               "--user-agent", "Mozilla/5.0", "--cookie", str(self.cookies),
               "--cookie-jar", str(self.cookies), "--range", byte_range, "--max-filesize", str(limit),
               "--dump-header", "-", "--output", str(output), "--config", "-"]
        proc = subprocess.run(cmd, input=('url = "' + url + '"\n').encode(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode:
            why = {5: "代理解析", 6: "DNS", 7: "无法连接", 18: "传输不完整", 28: "超时",
                   35: "TLS 握手", 60: "证书校验", 63: "响应超过分段大小", 56: "连接中断"}
            raise RoadResponseError(f"curl {proc.returncode} {why.get(proc.returncode, '请求失败')}")
        headers = proc.stdout.replace(b"\r\n", b"\n").strip().split(b"\n\n")[-1]
        status, _, fields = headers.partition(b"\n")
        parts = status.split()
        if len(parts) < 2 or not parts[1].isdigit():
            raise RoadResponseError("curl 未收到 HTTP 响应头")
        code = int(parts[1])
        if code >= 400:
            raise RoadResponseError(f"HTTP {code}")
        return code, email.message_from_bytes(fields)

    def open(self, req, timeout):
        from contextlib import contextmanager
        from types import SimpleNamespace

        @contextmanager
        def response():
            span = req.get_header("Range").partition("=")[2]
            lo, hi = map(int, span.split("-"))
            target = self.tmp / "chunk"
            code, headers = self.request(req.full_url, span, target, max(hi - lo + 1, 2**20))
            if not target.is_file() or (code == 206 and target.stat().st_size != hi - lo + 1):
                raise RoadResponseError("curl 分段长度异常")
            with target.open("rb") as f:
                yield SimpleNamespace(status=code, headers=headers, read=f.read)
        return response()



def road_transfer(part, url):
    import re
    url = url.strip().strip("<>").replace("&amp;", "&")
    md = re.fullmatch(r"\[[^\]]*\]\((https://[^\s]+)\)", url)
    if md:
        url = md.group(1)
    u = urlsplit(url)
    require(u.scheme == "https" and u.hostname and u.hostname.endswith(".sharepoint.com")
            and not u.username and not u.password and not u.fragment,
            "请粘贴原始 SharePoint HTTPS 文件分享链接")
    require("onedrive.aspx" not in u.path.lower(), "这是 OneDrive 预览页，请粘贴最初的 /:u:/g/ 文件分享链接")
    require(url.isprintable() and not any(c in url for c in ('"', chr(92), ' ')), "请粘贴纯文本链接")
    direct = url if "download=1" in u.query.split("&") else url + ("&" if u.query else "?") + "download=1"
    offset = part.stat().st_size if part.exists() else 0
    with tempfile.TemporaryDirectory(prefix="roadview-") as tmp:
        _road_chunks(part, url, direct, offset, tmp)


def _road_chunks(part, url, direct, offset, tmp):
    import http.client
    import time
    import urllib.request
    use_curl = False
    opener, failures = None, 0
    while offset < ROAD_BYTES:
        chunk = (8 if use_curl else 16) * 2**20
        stop = min(offset + chunk, ROAD_BYTES) - 1
        stage = "打开分享页"
        transport = "curl" if use_curl else "Python"
        try:
            if opener is None:
                print(f"{transport} 建立会话，断点 {offset} 字节", flush=True)
                opener = RoadCurl(url, tmp) if use_curl else road_session(url)
            stage = "请求 ZIP 分段"
            req = urllib.request.Request(direct, headers={"Range": f"bytes={offset}-{stop}"})
            with opener.open(req, timeout=120) as resp:
                if (resp.status != 206 or resp.headers.get("Content-Range") != f"bytes {offset}-{stop}/{ROAD_BYTES}"
                        or resp.headers.get_content_type() in ("text/html", "application/json")):
                    kind = resp.headers.get_content_type()
                    if kind == "text/html":
                        raise RoadResponseError(f"HTTP {resp.status} 返回登录或预览网页，未写入")
                    raise RoadResponseError(f"HTTP {resp.status} 类型={kind}，分段范围或文件总长不匹配")
                if offset == 0:
                    require("roadview5k" in resp.headers.get("Content-Disposition", "").lower(),
                            "文件名与 ROADVIEW5k 不符，未写入")
                stage = "读取或写入 ZIP 分段"
                with part.open("ab") as f:
                    require(f.tell() == offset, "断点已变化，请勿并发下载")
                    while offset <= stop:
                        block = resp.read(min(2**20, stop - offset + 1))
                        if not block:
                            raise RoadResponseError("响应提前结束")
                        if offset == 0:
                            require(block.startswith(b"PK\x03\x04"), "响应不是 ZIP，未写入")
                        f.write(block)
                        offset += len(block)
            failures = 0
            print(f"ROADVIEW5k {offset/2**30:.2f} GiB / {ROAD_BYTES/2**30:.2f} GiB ({offset/ROAD_BYTES:.1%})", flush=True)
        except (OSError, http.client.HTTPException) as e:
            failures += 1
            opener = None
            print(f"{transport} {stage}：{road_error(e)}，已保留 {offset} 字节", flush=True)
            use_curl = failures % 2 == 1 and shutil.which("curl") is not None
            if failures >= 4:
                raise ValueError("请检查网络、剩余空间和分享权限，再用同一命令续传") from None
            time.sleep(2 ** failures)


def road_layout(root):
    for name in ("train", "val", "test", "SplitTxt"):
        require((root / name).is_dir(), f"ROADVIEW5k 缺少 {name}")


def roadview(data, unpack):
    dest = data / "raw/ROADVIEW5k/v1"
    if unpack and dest.exists():
        road_layout(dest)
        print("已存在", dest)
        return
    final = data / "archives/ROADVIEW5k/v1/ROADVIEW5k.zip"
    part = data / "staging/ROADVIEW5k/v1/ROADVIEW5k.zip.part"
    require(not part.is_symlink(), "请先检查断点路径")
    src = final if final.exists() else part
    if src == part:
        require(not unpack, "请先执行 roadview 下载或放入已有压缩包")
        part.parent.mkdir(parents=True, exist_ok=True)
        size = part.stat().st_size if part.exists() else 0
        require(size <= ROAD_BYTES, "已有断点超过预期大小")
        if size:
            with part.open("rb") as f:
                require(f.read(4) == b"PK\x03\x04", "已有断点不是 ZIP，请隔离后重试")
        free_space(part.parent, ROAD_BYTES - size)
        if size < ROAD_BYTES:
            require(sys.stdin.isatty(), "请在交互终端运行")
            url = getpass.getpass("粘贴最初的 /:u:/g/ 文件分享链接（不要复制预览页地址），输入隐藏：").strip()
            road_transfer(part, url)
    require(src.stat().st_size == ROAD_BYTES, "ROADVIEW5k 长度与记录不符")
    with zipfile.ZipFile(src) as z:
        require(len(z.infolist()) == ROAD_ENTRIES and sum(m.file_size for m in z.infolist()) == ROAD_EXPANDED,
                "ROADVIEW5k ZIP 目录与已知版本不符")
        require(all(m.filename.startswith("ROADVIEW5k/") for m in z.infolist()), "压缩包根目录不符")
    if src == part:
        final.parent.mkdir(parents=True, exist_ok=True)
        os.link(part, final)
        part.unlink()
    print("已核对字节数与 ZIP 目录", final)
    if unpack:
        extract([final], data, "ROADVIEW5k", "v1", road_layout, "ROADVIEW5k")




def run(action, root):
    project, data = root / "pointcloud", root / "pointcloud_data"
    require(project.is_dir() and data.is_dir(), "请在同时包含 pointcloud 和 pointcloud_data 的目录运行")
    if action in ("volt", "vavit"):
        weights(project / "external/weights", action)
    elif action in ("roadview", "roadview-unpack"):
        roadview(data, action == "roadview-unpack")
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
        print("只读预览。按需单独指定 volt、vavit、stf、kitti、whu-als、whu-mls、roadview 或 roadview-unpack。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "volt", "vavit", "stf", "kitti", "whu-als", "whu-mls",
                                                "roadview", "roadview-unpack"),
                        nargs="?", default="status")
    try:
        run(parser.parse_args().action, Path.cwd())
    except (OSError, ValueError, zipfile.BadZipFile, tarfile.TarError, EOFError) as error:
        sys.exit(f"停止，请检查文件或授权：{error}")
