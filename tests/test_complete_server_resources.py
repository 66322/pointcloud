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
