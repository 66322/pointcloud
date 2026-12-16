"""纯 CPU 自检：映射双向一致、共同类计分与「其他」漏检、强度规则、混淆矩阵、严格加载、读取接线。

只证明代码接线与口径，**不产生任何科研结论**：不读真实数据、不用 GPU、不 import pointcept/DITR。
真实数据、源权重、CUDA 前向与全量帧评测只能上服务器验证。

    python experiments/datasets/cross_dataset_transfer/smoke.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))

import numpy as np
import torch

import evaluate
import kitti_target
import metrics
import paths as paths_module
import source_model
import stf_target


def check_mapping_tables():
    """映射表双向一致：协议 JSON、代码表、两库原生 19 类与共同九类必须彼此吻合。"""
    transfer = json.loads((HERE / "configs/transfer.json").read_text(encoding="utf-8"))
    common = transfer["common9"]
    assert tuple(common["names"]) == metrics.COMMON9
    assert tuple(common["nuscenes_train_ids"]) == metrics.COMMON9_NUSCENES_TRAIN_ID
    assert transfer["source_to_native19"] == metrics.SOURCE_TO_NATIVE_NAME
    assert set(transfer["source_other_classes"]["classes"]) == {
        name for index, name in enumerate(metrics.SOURCE16)
        if metrics.SOURCE_TO_NATIVE[index] == metrics.OTHER}
    # 源类到「其他」时，共同类表也必须是「其他」。
    for index, name in enumerate(metrics.SOURCE16):
        if metrics.SOURCE_TO_NATIVE[index] == metrics.OTHER:
            assert metrics.SOURCE_TO_COMMON[index] == metrics.OTHER, name
    # 两库原生 19 类同序，且共同九类都落在其中。
    assert tuple(kitti_target.NATIVE) == tuple(stf_target.NATIVE) == metrics.NATIVE19
    assert set(metrics.COMMON9) <= set(metrics.NATIVE19)
    # SemanticSTF 原始 ID ↔ 共同类下标：协议 JSON、stf.COMMON、按类名推出的表三者一致。
    assert set(common["semanticstf_raw_ids"]) == set(stf_target.stf.COMMON)
    for raw in sorted(stf_target.stf.COMMON):
        name = metrics.COMMON9[stf_target.RAW_TO_COMMON[raw]]
        assert common["semanticstf_raw_ids"][stf_target.RAW_TO_COMMON[raw]] == raw
        assert metrics.COMMON9.index(name) == stf_target.RAW_TO_COMMON[raw]
        assert metrics.NATIVE_TO_COMMON[raw - 1] == stf_target.RAW_TO_COMMON[raw]
    # SemanticKITTI 运动点合并与 19 类覆盖。
    for raw, name in kitti_target.MOVING.items():
        assert kitti_target.sk.LEARNING_MAP[raw] == kitti_target.sk.CLASSES.index(name)
    assert {value for value in kitti_target.sk.LEARNING_MAP.values() if value >= 0} == set(range(19))
    # 每个共同类都能在原生 19 类里找到，且反查表指向同一个下标。
    for index, name in enumerate(metrics.COMMON9):
        native_index = metrics.NATIVE19.index(name)
        assert metrics.NATIVE_TO_COMMON[native_index] == index
    assert set(np.flatnonzero(metrics.NATIVE_TO_COMMON >= 0).tolist()) == {
        metrics.NATIVE19.index(name) for name in metrics.COMMON9}
    # 原生 19 类里每个共同类都能从源类到达。
    assert all(metrics.REACHABLE_COMMON)
    return {"common9": len(metrics.COMMON9), "native19": len(metrics.NATIVE19),
            "source_mapped": int((metrics.SOURCE_TO_NATIVE != metrics.OTHER).sum()),
            "source_other": [name for index, name in enumerate(metrics.SOURCE16)
                             if metrics.SOURCE_TO_NATIVE[index] == metrics.OTHER]}


def sample_frame():
    """10 个点的评测帧：覆盖 TP/FP/FN、集合外预测、共同类之外的真值。"""
    native = np.asarray([0, 0, 8, 8, 10, 14, 16, 4, 6, 1], dtype=np.int64)
    common = np.where(native >= 0, metrics.NATIVE_TO_COMMON[np.maximum(native, 0)], -1)
    source = np.asarray([3, 9, 10, 10, 0, 15, 14, 2, 6, 1], dtype=np.int64)
    coords = np.zeros((len(native), 3), dtype=np.float64)
    coords[:, 0] = np.linspace(1.0, 10.0, len(native))
    predicted_native = metrics.map_predictions(source, metrics.SOURCE_TO_NATIVE, 16)
    predicted_common = metrics.map_predictions(source, metrics.SOURCE_TO_COMMON, 16)
    return coords, native, common, source, predicted_native, predicted_common


def check_common_scoring():
    """共同类计分：集合外预测记「其他」并计漏检；共同类之外的真值不进九类表。"""
    coords, native, common, source, predicted_native, predicted_common = sample_frame()
    # 先证明没有把输出提前限制在九类：barrier/manmade 这类源类必须记「其他」。
    assert predicted_common[4] == metrics.OTHER and predicted_common[6] == metrics.OTHER
    assert predicted_common[0] == metrics.COMMON9.index("car")

    tally = metrics.Tally().add_frame(coords, native, predicted_native, common, predicted_common)
    result = tally.result()
    native_table, common_table = result["native"], result["common9"]

    assert result["retention"]["raw_points"] == 10
    assert result["retention"]["native_label_points"] == 10
    assert result["retention"]["common9_label_points"] == 8       # other-vehicle / bicyclist 不计
    # 共同九类逐类：car 2 点中 1 对；road 2 点全对；sidewalk/terrain 的预测是「其他」。
    assert common_table["per_class"]["car"]["support"] == 2
    assert common_table["per_class"]["car"]["tp"] == 1
    assert common_table["per_class"]["car"]["fn"] == 1
    assert common_table["per_class"]["road"]["iou_pct"] == 100.0
    assert common_table["per_class"]["sidewalk"]["tp"] == 0
    assert common_table["other_predictions"] == 2
    # 真值在共同类之外的点（bicyclist 上的 person 预测）不能进九类表。
    assert common_table["per_class"]["person"]["predicted"] == 0
    expected_common = 100 * np.mean([0.5, 1.0, 1.0, 0.0, 1.0, 0.0])
    assert abs(common_table["miou_pct"] - expected_common) < 1e-9, common_table["miou_pct"]
    assert common_table["n_classes_scored"] == 6
    # 去掉道路只改均值集合，不改逐类数字。
    expected_without_road = 100 * np.mean([0.5, 1.0, 0.0, 1.0, 0.0])
    assert abs(result["common9_without_road"]["miou_pct"] - expected_without_road) < 1e-9
    assert result["common9_without_road"]["per_class"]["road"]["iou_pct"] == 100.0

    # 原生 19 类：bicyclist 与部分 sidewalk/terrain 是漏检；「其他」来自 barrier 预测。
    assert native_table["per_class"]["bicyclist"]["iou_pct"] == 0.0
    assert native_table["per_class"]["bicyclist"]["fn"] == 1
    assert native_table["other_predictions"] == 1
    assert native_table["per_class"]["truck"]["fp"] == 1            # 车上的 truck 预测
    assert native_table["per_class"]["building"]["predicted"] > 0   # manmade -> building
    expected_native = 100 * np.mean([0.5, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    assert abs(native_table["miou_pct"] - expected_native) < 1e-9, native_table["miou_pct"]
    assert result["native_unreachable_with_support"] == ["bicyclist"]
    # 缺类不进均值时的读数：bicyclist 被排除，其余 7 个有支持的类取均值。
    expected_reachable = 100 * np.mean([0.5, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    assert abs(result["native_reachable_only"]["miou_pct"] - expected_reachable) < 1e-9
    assert result["native_reachable_only"]["n_classes_scored"] == 7
    for name in ("parking", "fence", "trunk", "pole", "traffic-sign"):
        assert native_table["per_class"][name]["reachable_from_source"] is False
    # 逐类 TP/FP/FN 自洽：tp+fn=support，tp+fp=predicted。
    for name, entry in native_table["per_class"].items():
        assert entry["tp"] + entry["fn"] == entry["support"], name
        assert entry["tp"] + entry["fp"] == entry["predicted"], name
    return {"common9_miou": common_table["miou_pct"],
            "common9_without_road": result["common9_without_road"]["miou_pct"],
            "native19_miou": native_table["miou_pct"],
            "other_predictions": common_table["other_predictions"]}


def check_confusion_scores():
    """混淆矩阵手算核对：IoU、mAcc、OA、others 列各是多少。"""
    matrix = np.zeros((len(metrics.COMMON9), len(metrics.COMMON9) + 1), dtype=np.int64)
    car, bicycle = metrics.COMMON9.index("car"), metrics.COMMON9.index("bicycle")
    matrix[car, car] = 3
    matrix[car, bicycle] = 1
    matrix[bicycle, bicycle] = 2
    matrix[bicycle, len(metrics.COMMON9)] = 1        # 真值是 bicycle，预测是「其他」
    scored = metrics._score(matrix, metrics.COMMON9, metrics.REACHABLE_COMMON)
    assert scored["per_class"]["car"]["iou_pct"] == 75.0        # 3/(3+0+1)
    assert scored["per_class"]["bicycle"]["iou_pct"] == 50.0    # 2/(2+1+1)
    assert abs(scored["miou_pct"] - 62.5) < 1e-9
    assert abs(scored["oa_pct"] - 100 * 5 / 7) < 1e-9
    assert scored["other_predictions"] == 1
    return {"miou": scored["miou_pct"], "oa": scored["oa_pct"]}


def check_strata_and_retention():
    """20/40 m 分层边界与保留点比例分母。"""
    coords = np.asarray([[10.0, 0, 0], [20.0, 0, 0], [-39.99, 0, 0], [0, 0, -40.0],
                         [1.0, 0, 0]], dtype=np.float64)
    native = np.asarray([8, 8, 8, 8, -1], dtype=np.int64)
    common = np.asarray([5, 5, 5, 5, -1], dtype=np.int64)
    prediction = np.asarray([8, 8, 8, 8, 0], dtype=np.int64)
    prediction_common = np.asarray([5, 5, 5, 5, 0], dtype=np.int64)
    result = metrics.Tally().add_frame(coords, native, prediction, common,
                                      prediction_common).result()
    assert result["strata"]["range_0_20m"]["raw_points"] == 2      # 1 m 与 10 m
    assert result["strata"]["range_20_40m"]["raw_points"] == 2
    assert result["strata"]["range_ge40m"]["raw_points"] == 1
    assert result["retention"]["raw_points"] == 5
    assert result["retention"]["native_label_points"] == 4
    assert abs(result["retention"]["native_retained_pct"] - 80.0) < 1e-9
    assert abs(result["retention"]["common9_retained_of_native_pct"] - 100.0) < 1e-9
    return {name: result["strata"][name]["raw_points"]
            for name in ("range_0_20m", "range_20_40m", "range_ge40m")}


def check_intensity_rules():
    """强度量纲：SK 已是 [0,1] 不得再除 255；STF 是 0–255 必须除 255。"""
    assert kitti_target.INTENSITY["divisor"] == 1.0
    assert stf_target.INTENSITY["divisor"] == 255.0
    kitti_target.check_intensity(np.asarray([0.0, 0.5, 1.0], dtype=np.float32), "smoke")
    for bad in (np.asarray([0.0, 128.0, 255.0], dtype=np.float32),):
        try:
            kitti_target.check_intensity(bad, "smoke")
        except ValueError as error:
            assert "不得再除 255" in str(error)
        else:
            raise AssertionError("SemanticKITTI 的 0–255 强度必须被拒绝")
    stf_target.check_intensity(np.asarray([0.0, 128.0, 255.0], dtype=np.float32), "smoke")
    for bad, need in ((np.asarray([0.0, 0.5, 1.0], dtype=np.float32), "不能再除以 255"),
                      (np.asarray([0.0, 300.0], dtype=np.float32), "超出")):
        try:
            stf_target.check_intensity(bad, "smoke")
        except ValueError as error:
            assert need in str(error), (need, str(error))
        else:
            raise AssertionError("SemanticSTF 的异常强度必须被拒绝")
    # 进入网络后的第 4 通道复核：正常 [0,1] 通过；二次除 255 / 未归一化都必须报错。
    assert source_model.check_feature_channel(0.0, 1.0) == {"min": 0.0, "max": 1.0}
    assert source_model.check_feature_channel(0.0, 0.83)["max"] == 0.83
    for low, high, needle in ((0.0, 0.0035, "又除了一次 255"),
                              (0.0, 255.0, "超出 [0,1]"),
                              (-1.0, 1.0, "超出 [0,1]")):
        try:
            source_model.check_feature_channel(low, high)
        except ValueError as error:
            assert needle in str(error), (needle, str(error))
        else:
            raise AssertionError(f"强度通道复核没有拒绝：{low}, {high}")
    return {"kitti_divisor": 1.0, "stf_divisor": 255.0, "feature_channel": True}


class _DummyShell(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Module()
        self.backbone.embedding = torch.nn.Linear(4, 4)
        self.backbone.img_enc = torch.nn.Linear(3, 3)
        self.seg_head = torch.nn.Linear(4, 16)


def check_strict_loading():
    """源权重严格加载：缺键、多键、形状不符、哈希不符都必须报错。"""
    folder = Path(tempfile.mkdtemp(prefix="xfer_smoke_load_"))
    try:
        model = _DummyShell()
        state = {name: value for name, value in model.state_dict().items()
                 if source_model.is_point_parameter(name)}
        assert state and not any("img_enc" in name for name in state)
        path = folder / "model_best.pth"

        def attempt(payload, sha256=None):
            torch.save(payload, path)
            fresh = _DummyShell()
            return source_model.load_point_state(fresh, path, sha256=sha256)

        info = attempt({"state_dict": state, "epoch": 12})
        assert info["point_parameters"] == len(state) and info["epoch"] == 12
        missing = dict(state)
        missing.pop("seg_head.weight")
        for payload, needle in (({"state_dict": missing}, "缺少"),
                                ({"state_dict": {**state, "backbone.extra.weight":
                                                 torch.zeros(1)}}, "多出"),
                                ({"state_dict": {**state, "seg_head.bias":
                                                 torch.zeros(3)}}, "形状不符")):
            try:
                attempt(payload)
            except ValueError as error:
                assert needle in str(error), (needle, str(error))
            else:
                raise AssertionError(f"严格加载没有拒绝：{needle}")
        try:
            attempt({"state_dict": state}, sha256="0" * 64)
        except ValueError as error:
            assert "SHA-256" in str(error)
        else:
            raise AssertionError("SHA-256 不符必须被拒绝")
        assert source_model.is_image_parameter("backbone.img_enc.blocks.0.weight")
        assert not source_model.is_point_parameter("backbone.img_enc.blocks.0.weight")
        assert source_model.is_point_parameter("seg_head.weight")
        return {"point_parameters": info["point_parameters"], "rejections": 4}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_paths_module():
    """paths 解析：必需键缺一个就退出，正常时按绝对路径返回。"""
    folder = Path(tempfile.mkdtemp(prefix="xfer_smoke_paths_"))
    try:
        for name in ("ditr_root", "hf_cache", "semantickitti_root", "semanticstf_root"):
            (folder / name).mkdir()
        (folder / "config.py").write_text("# pinned config\n", encoding="utf-8")
        (folder / "model_best.pth").write_bytes(b"x")
        values = {name: str(folder / name) for name in
                  ("ditr_root", "hf_cache", "semantickitti_root", "semanticstf_root")}
        values["config"] = str(folder / "config.py")
        values["t0_weight"] = str(folder / "model_best.pth")
        source = folder / "paths.json"
        source.write_text(json.dumps(values), encoding="utf-8")
        loaded = paths_module.load(source)
        assert all(Path(loaded[key]).is_absolute() for key in paths_module.REQUIRED)
        broken = dict(values)
        broken.pop("semantickitti_root")
        source.write_text(json.dumps(broken), encoding="utf-8")
        try:
            paths_module.load(source)
        except SystemExit as error:
            assert "semantickitti_root" in str(error)
        else:
            raise AssertionError("缺必需键必须退出")
        return {"required": list(paths_module.REQUIRED)}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _write_scan(path, points):
    np.ascontiguousarray(points, dtype=np.float32).tofile(str(path))


def _write_labels(path, raw):
    np.ascontiguousarray(raw, dtype="<u4").tofile(str(path))


def write_kitti_fixture(root):
    """两帧假 SemanticKITTI：强度已是 [0,1]，标签用 raw 40（road）与 raw 10（car）。"""
    from PIL import Image

    sequence = root / "sequences" / "08"
    for folder in ("velodyne", "labels", "image_2"):
        (sequence / folder).mkdir(parents=True, exist_ok=True)
    (sequence / "calib.txt").write_text(
        "P2: 7.215377e+02 0.0 6.095593e+02 0.0 0.0 7.215377e+02 1.728540e+02 0.0 "
        "0.0 0.0 1.0 0.0\n"
        "Tr: 1.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 1.0 0.0\n", encoding="ascii")
    (sequence / "times.txt").write_text(
        "\n".join(f"{index / 10:.6f}" for index in range(kitti_target.EXPECTED_FRAMES)) + "\n",
        encoding="ascii")
    image = np.zeros((370, 1226, 3), dtype=np.uint8)
    for index, raw in enumerate((40, 10)):
        stem = f"{index:06d}"
        _write_scan(sequence / "velodyne" / f"{stem}.bin",
                    [[1.0, 2.0, 3.0, 0.25], [4.0, 5.0, 6.0, 0.5]])
        _write_labels(sequence / "labels" / f"{stem}.label", [raw, raw])
        Image.fromarray(image).save(sequence / "image_2" / f"{stem}.png")
    return root


def check_kitti_reader():
    """SK 读取接线：强度不除 255、raw 40→road、raw 10→car、共同类表一致。"""
    folder = Path(tempfile.mkdtemp(prefix="xfer_smoke_sk_"))
    try:
        root = write_kitti_fixture(folder / "SemanticKITTI")
        loaded = {"semantickitti_root": str(root)}
        reader = kitti_target.Reader(loaded, limit=2)
        handles = reader.handles()
        assert len(handles) == 2
        frame = reader.read(handles[0])
        assert np.allclose(frame["strength"].reshape(-1), [0.25, 0.5])   # 不再除 255
        assert np.array_equal(frame["native"], [8, 8])                   # raw 40 -> road
        assert np.array_equal(frame["common"], [5, 5])                   # road
        assert frame["image_hw"] == (370, 1226) and frame["weather"] is None
        second = reader.read(handles[1])
        assert np.array_equal(second["native"], [0, 0])                  # raw 10 -> car
        assert np.array_equal(second["common"], [0, 0])
        provenance = reader.provenance()
        assert provenance["intensity"]["divisor"] == 1.0
        assert provenance["intensity"]["observed_max"] == 0.5
        assert provenance["image_2_alignment"]["image_hw"] == [(370, 1226)]
        try:
            kitti_target.Reader(loaded)                                  # 全量校验
        except ValueError as error:
            assert "4071" in str(error)
        else:
            raise AssertionError("两帧假数据不能被当成完整序列 08")
        return {"frames": len(handles), "image_hw": provenance["image_2_alignment"]["image_hw"]}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def write_stf_fixture(root):
    """假 SemanticSTF：官方名单结构 + 校正左相机标定 + 两帧 0–255 强度的扫描。"""
    (root / "calib").mkdir(parents=True, exist_ok=True)
    (root / "val").mkdir(parents=True, exist_ok=True)
    weights = {"snow": 78, "rain": 16, "light_fog": 78, "dense_fog": 78}
    # 前四帧各一种天气（便于核对分组），其余补齐到官方帧数。
    weathers = list(weights)
    weathers += [weather for weather, count in weights.items() for _ in range(count - 1)]
    rows = [f"{index:06d},{weather}" for index, weather in enumerate(weathers, start=1)]
    (root / "val" / "val.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "calib" / "calib_cam_stereo_left.json").write_text(json.dumps({
        "R": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "P": [700.0, 0.0, 960.0, 0.0, 0.0, 700.0, 512.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "height": 1024, "width": 1920}), encoding="utf-8")
    (root / "calib" / "calib_tf_tree_full.json").write_text(json.dumps([
        {"child_frame_id": name, "header": {"frame_id": "body"},
         "transform": {"rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                       "translation": {"x": offset, "y": 0.0, "z": 0.0}}}
        for name, offset in (("cam_stereo_left_optical", 0.0), ("lidar_hdl64_s3_roof", 1.0))
    ]), encoding="utf-8")
    for split in ("velodyne", "labels"):
        (root / "val" / split).mkdir(parents=True, exist_ok=True)
    for name, raw_ids in (("000001", [4, 9]), ("000002", [1, 17])):
        _write_scan(root / "val" / "velodyne" / f"{name}.bin",
                    [[1.0, 0.0, 0.0, 200.0, 0.0], [2.0, 0.0, 0.0, 100.0, 0.0]])
        _write_labels(root / "val" / "labels" / f"{name}.label", raw_ids)
    return root


def check_stf_reader():
    """STF 读取接线：强度 ÷255、raw 1..19→原生 0..18、raw→共同类、天气分组。"""
    folder = Path(tempfile.mkdtemp(prefix="xfer_smoke_stf_"))
    try:
        root = write_stf_fixture(folder / "SemanticSTF")
        loaded = {"semanticstf_root": str(root)}
        reader = stf_target.Reader(loaded, limit=2)
        handles = reader.handles()
        assert len(handles) == 2
        assert [reader.group(token) for token in handles] == ["snow", "rain"]
        frame = reader.read(handles[0])
        assert np.allclose(frame["strength"].reshape(-1), [200.0 / 255.0, 100.0 / 255.0])
        assert np.array_equal(frame["native"], [3, 8])       # raw 4 -> truck, raw 9 -> road
        assert np.array_equal(frame["common"], [3, 5])       # truck, road
        second = reader.read(handles[1])
        assert np.array_equal(second["native"], [0, 16])     # raw 1 -> car, raw 17 -> terrain
        assert np.array_equal(second["common"], [0, 8])      # car, terrain
        provenance = reader.provenance()
        assert provenance["intensity"]["divisor"] == 255.0
        assert provenance["weather_frames_read"] == {"snow": 1, "rain": 1}
        assert provenance["camera"]["rectified_left_image_hw"] == [1024, 1920]
        full = stf_target.Reader(loaded)                     # 完整名单校验
        assert len(full.handles()) == stf_target.EXPECTED_FRAMES
        # 天气计数被改动时必须报错，而不是照跑（四种天气都在，只是帧数不对）。
        wrong = {"snow": 100, "rain": 16, "light_fog": 78, "dense_fog": 56}
        rows, index = [], 1
        for weather, count in wrong.items():
            for _ in range(count):
                rows.append(f"{index:06d},{weather}")
                index += 1
        (root / "val" / "val.txt").write_text(
            "\n".join(rows) + "\n", encoding="utf-8")
        try:
            stf_target.Reader(loaded)
        except ValueError as error:
            assert "天气计数" in str(error), str(error)
        else:
            raise AssertionError("天气计数不符必须报错")
        return {"weather": ["snow", "rain"], "native": frame["native"].tolist()}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_cli():
    """入口参数面：--target/--limit/--out 可用，默认协议文件存在。"""
    original = sys.argv
    try:
        sys.argv = ["evaluate.py", "--target", "semanticstf", "--out", "runs/xfer", "--limit", "5"]
        args = evaluate.parse_args()
    finally:
        sys.argv = original
    assert args.target == "semanticstf" and args.limit == 5 and args.gpu == "0"
    assert Path(args.config).is_file()
    assert set(evaluate.TARGETS) == {"semantickitti", "semanticstf"}
    return {"targets": sorted(evaluate.TARGETS)}


def main():
    print("== 跨库冻结迁移 · 纯 CPU 自检 ==")
    mapping = check_mapping_tables()
    print(f"[映射] {mapping}")
    print(f"[共同类计分] {check_common_scoring()}")
    print(f"[混淆矩阵] {check_confusion_scores()}")
    print(f"[距离分层/保留比例] {check_strata_and_retention()}")
    print(f"[强度规则] {check_intensity_rules()}")
    print(f"[严格加载] {check_strict_loading()}")
    print(f"[paths] {check_paths_module()}")
    print(f"[SK 读取] {check_kitti_reader()}")
    print(f"[STF 读取] {check_stf_reader()}")
    print(f"[入口参数] {check_cli()}")
    print("全部自检通过（只证明接线与口径，不产生科研结论）")


if __name__ == "__main__":
    main()
