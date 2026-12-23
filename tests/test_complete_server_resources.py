"""Offline fixtures only. Never read server files or use the network."""
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import complete_server_resources as assets


class ServerAssets(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.data = self.root / "pointcloud_data"
        self.weights = self.root / "pointcloud/external/weights"
        self.weights.mkdir(parents=True)
        self.data.mkdir()
        curl = patch.object(assets.subprocess, "run", side_effect=AssertionError("offline"))
        capacity = patch.object(assets.shutil, "disk_usage")
        self.disk = capacity.start()
        self.disk.return_value.free = 500 * 2**30
        self.addCleanup(capacity.stop)
        self.curl = curl.start()
        self.addCleanup(curl.stop)

    def archive(self, filename, contents):
        f = self.data / filename
        f.parent.mkdir(exist_ok=True, parents=True)
        with zipfile.ZipFile(f, "w") as z:
            for name, value in contents.items():
                z.writestr(name, value)
        return f

    def test_archive_failures_never_publish(self):
        a = self.archive("a.zip", {"../escape": b"x"})
        b = self.archive("b.zip", {"data": b"x"})
        c = self.archive("c.zip", {"data": b"y"})
        for packs in ([a], [b, c], [b]):
            with self.assertRaises((ValueError, FileNotFoundError)):
                assets.extract(packs, self.data, "T", "v", assets.validate_kitti)
        self.assertFalse((self.data / "raw/T/v").exists())

    def test_kitti_all_packages_repeated_calibration_and_bad_label(self):
        base = "archives/SemanticKITTI/odometry/data_odometry_"
        for kind, path, content in (("calib", "calib.txt", "P2: a\nTr: b"),
                                    ("color", "image_2/000000.png", b"rgb"),
                                    ("velodyne", "velodyne/000000.bin", bytes(16)),
                                    ("labels", "labels/000000.label", bytes(4))):
            items = {f"dataset/sequences/{i:02d}/{path}": content for i in range(9)}
            items.update({f"dataset/sequences/{i:02d}/times.txt": "0\n" for i in range(9)})
            self.archive(base + kind + ".zip", items)
        with patch.object(assets, "KITTI_COUNTS", (1,) * 9), patch.object(assets, "free_space"):
            assets.run("kitti", self.root)
            assets.run("kitti", self.root)
            (self.data / "raw/SemanticKITTI/odometry/sequences/08/labels/000000.label").write_bytes(b"x")
            with self.assertRaises(ValueError):
                assets.run("kitti", self.root)

    def test_whu_reuse(self):
        self.archive("archives/WHU-Urban-3D/MLS/WHU-MLS.zip", {"a.las": bytes(2048)})
        assets.run("whu-mls", self.root)
        assets.run("whu-mls", self.root)
        self.assertTrue((self.data / "raw/WHU-Urban-3D/MLS/a.las").is_file())

    def test_stf_wrong_hash(self):
        path = self.root / "pointcloud/data/archives/SemanticSTF.zip"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            assets.run("stf", self.root)
        self.assertFalse((self.data / "raw").exists())

    def test_resume_keeps_url_out_of_argv(self):
        path = self.data / "w.part"
        path.write_bytes(b"old")
        self.curl.side_effect = None
        self.curl.return_value.returncode = 0
        assets.download(path, "https://example.invalid/file?fixture=private", 10)
        args = self.curl.call_args.args[0]
        self.assertIn("--continue-at", args)
        self.assertNotIn("fixture", str(args))
        self.assertEqual(path.read_bytes(), b"old")

    def test_low_space_stops_before_download(self):
        self.disk.return_value.free = 512
        for action in ("roadview", "volt", "kitti"):
            with self.assertRaisesRegex(ValueError, "空间不足"):
                assets.run(action, self.root)
        self.curl.assert_not_called()

    def test_roadview_preview_rejected(self):
        with self.assertRaisesRegex(ValueError, "预览页"):
            assets.road_transfer(self.data / "a.part", "https://example.sharepoint.com/_layouts/15/onedrive.aspx?id=x")

    def test_roadview_curl_fallback(self):
        from unittest.mock import Mock
        part = self.data / "z.part"
        url = "https://example.sharepoint.com/:u:/g/fixture?e=private"
        payload = b"PK\x03\x04aaa"

        def fake(cmd, **kwargs):
            self.assertNotIn("private", " ".join(cmd))
            self.assertIn("--http1.1", cmd)
            if b"download=1" not in kwargs["input"]:
                return Mock(stdout=b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n", returncode=0)
            Path(cmd[cmd.index("--output")+1]).write_bytes(payload)
            headers = (b"HTTP/1.1 302 Found\r\n\r\nHTTP/1.1 206 Partial Content\r\n"
                       b"Content-Type: application/zip\r\nContent-Range: bytes 0-6/7\r\n"
                       b"Content-Disposition: attachment; filename=ROADVIEW5k.zip\r\n\r\n")
            return Mock(stdout=headers, returncode=0)

        self.curl.side_effect = fake
        with patch.object(assets, "ROAD_BYTES", len(payload)), patch.object(assets, "road_session", side_effect=TimeoutError), \
                patch("time.sleep"), patch.object(assets.shutil, "which", return_value="curl"):
            assets.road_transfer(part, url)
        self.assertEqual(part.read_bytes(), payload)


    def test_roadview_resume_and_extract(self):
        from email.message import Message
        from unittest.mock import Mock
        original = self.archive("source.zip", {"ROADVIEW5k/" + d + "/a": b"abc"
                                               for d in ("train", "test", "val", "SplitTxt")})
        raw = original.read_bytes()
        part = self.data / "staging/ROADVIEW5k/v1/ROADVIEW5k.zip.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(raw[:20])
        op = Mock()
        stream = io.BytesIO(raw[20:])
        stream.status = 206
        stream.headers = Message()
        stream.headers["Content-Range"] = f"bytes 20-{len(raw)-1}/{len(raw)}"
        stream.headers["Content-Type"] = "application/zip"
        op.open.return_value = stream
        with patch.multiple(assets, ROAD_BYTES=len(raw), ROAD_ENTRIES=4, ROAD_EXPANDED=12), \
                patch.object(assets.sys.stdin, "isatty", return_value=True), \
                patch.object(assets.getpass, "getpass", return_value="https://example.sharepoint.com/file"), \
                patch.object(assets, "road_session", return_value=op):
            assets.run("roadview", self.root)
            self.assertFalse(part.exists())
            self.assertEqual(op.open.call_args.args[0].get_header("Range"), stream.headers["Content-Range"].split("/")[0].replace(" ", "="))
            self.assertFalse((self.data / "raw").exists())
            assets.run("roadview-unpack", self.root)
            self.assertEqual((self.data / "raw/ROADVIEW5k/v1/train/a").read_bytes(), b"abc")

    def test_roadview_rejects_login(self):
        from email.message import Message
        from unittest.mock import Mock
        op = Mock()
        def login(*args, **kwargs):
            stream = io.BytesIO(b"login")
            stream.status = 200
            stream.headers = Message()
            stream.headers["Content-Type"] = "text/html"
            return stream
        op.open.side_effect = login
        part = self.data / "x.part"
        with patch.object(assets, "road_session", return_value=op), patch("time.sleep"), patch.object(assets.shutil, "which", return_value=None), self.assertRaises(ValueError):
            assets.road_transfer(part, "https://example.sharepoint.com/file")
        self.assertFalse(part.exists())

    def test_weight_promotion(self):
        for kind in ("volt", "vavit"):
            path = self.weights / ("Volt/model_best.pth.part" if kind == "volt" else "VaViT/nuscenes.tgz.part")
            path.parent.mkdir()
            if kind == "volt":
                path.write_bytes(b"example")
            else:
                with tarfile.open(path, "w:gz") as t:
                    for name in ("ckpt_best.pth", "ckpt_last.pth", "../irrelevant"):
                        m = tarfile.TarInfo("release/" + name)
                        m.size = 3
                        t.addfile(m, io.BytesIO(b"abc"))
            with patch.object(assets, "VOLT_SHA", hashlib.sha256(path.read_bytes()).hexdigest()), \
                    patch.object(assets, "WEIGHT_BYTES", {kind: path.stat().st_size}):
                assets.run(kind, self.root)
                assets.run(kind, self.root)
            self.assertTrue(path.with_suffix("").is_file())
            self.assertFalse(path.exists())
        self.assertEqual((path.parent / "ckpt_best.pth").read_bytes(), b"abc")
        self.assertFalse((path.parent / "irrelevant").exists())


if __name__ == "__main__":
    unittest.main()
