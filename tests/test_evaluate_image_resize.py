"""评测侧大图入口：--image-resize / --image-upsample 的行为。

对应 docs/EXEC_20261214.md §3.2：直接改 ImageResize 尺寸 = 真实大图；
在配置尺寸后再追加一次双三次 = 插值大图。两种路径的投影坐标都必须同比缩放。
"""
import numpy as np
import pytest

from pointcloud_lab.evaluate import BicubicUpsample, apply_image_resize


def pipeline(size=(378, 672)):
    return {"pipeline": [{"type": "ImageLoad"},
                         {"type": "ImageResize", "size": list(size)},
                         {"type": "Collect"}]}


def test_direct_resize_replaces_size():
    config = pipeline()
    apply_image_resize(config, "518x924")
    assert config["pipeline"][1]["size"] == [518, 924]
    assert len(config["pipeline"]) == 3


def test_bicubic_keeps_original_resize_and_appends_second_pass():
    config = pipeline()
    apply_image_resize(config, "518x924", "bicubic")
    assert config["pipeline"][1]["size"] == [378, 672]
    assert isinstance(config["pipeline"][2], BicubicUpsample)
    assert (config["pipeline"][2].height, config["pipeline"][2].width) == (518, 924)
    assert config["pipeline"][3]["type"] == "Collect"


def test_bicubic_rejects_request_not_larger_than_configured():
    with pytest.raises(ValueError):
        apply_image_resize(pipeline(), "378x672", "bicubic")


def test_requires_exactly_one_resize_step():
    with pytest.raises(ValueError):
        apply_image_resize({"pipeline": [{"type": "Collect"}]}, "518x924")
    with pytest.raises(ValueError):
        apply_image_resize({"pipeline": [{"type": "ImageResize", "size": [378, 672]},
                                         {"type": "ImageResize", "size": [448, 672]}]}, "518x924")


def test_rejects_bad_size_string():
    with pytest.raises(ValueError):
        apply_image_resize(pipeline(), "518")


def test_upsample_scales_image_and_projection_coordinates():
    pytest.importorskip("cv2")
    data = {"image": np.zeros((2, 378, 672, 3), dtype=np.uint8),
            "image_coord": np.array([[[100.0, 200.0]]], dtype=np.float32),
            "image_mask": np.ones((1, 1), dtype=bool)}
    out = BicubicUpsample(518, 924)(data)
    assert out["image"].shape == (2, 518, 924, 3)
    assert out["image_coord"].dtype == np.float32
    np.testing.assert_allclose(
        out["image_coord"][0, 0], [100.0 * 924 / 672, 200.0 * 518 / 378], rtol=1e-6)
    assert out["image_mask"].shape == (1, 1)


def test_upsample_is_a_no_op_without_images():
    data = {"coord": np.zeros((4, 3), dtype=np.float32)}
    assert "image" not in BicubicUpsample(518, 924)(data)
