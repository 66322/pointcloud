"""Native sensor metadata shared by Phase 5 readers and geometry diagnostics."""
from dataclasses import dataclass

import numpy as np

from .camera_layout import CameraLayout
from .eval_conditions import RING


@dataclass(frozen=True)
class SensorProfile:
    name: str
    point_columns: int
    cameras: tuple[str, ...]
    front: str | None = None
    neighbors: tuple[tuple[str, str], ...] = ()
    lidar_lines: int | None = None
    ring_column: int | None = None
    calibration_source: str = ""

    @property
    def camera_layout(self):
        return CameraLayout(self.name, self.cameras, self.front, self.calibration_source)

    def read_points(self, path):
        raw = np.fromfile(path, dtype="<f4")
        if not raw.size or raw.size % self.point_columns:
            raise ValueError(f"{path}: expected nonempty {self.point_columns}-column scan")
        points = raw.reshape(-1, self.point_columns)
        if not np.isfinite(points[:, :4]).all():
            raise ValueError(f"{path}: nonfinite XYZ or intensity")
        return points


# Tensor order in the pinned DITR info generator. Physical adjacency still follows RING.
NUSCENES = SensorProfile("nuScenes", 5,
                        ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"),
                        "CAM_FRONT", tuple(zip(RING, (*RING[1:], RING[0]))), 32, 4, "info['cams'][name]")
SEMANTICSTF = SensorProfile("SemanticSTF", 5, ("CAM_FRONT",), "CAM_FRONT", lidar_lines=64,
                           calibration_source="calib/calib_cam_stereo_left.json + calib/calib_tf_tree_full.json")
SEMANTICKITTI = SensorProfile("SemanticKITTI", 4, ("image_2",), "image_2", lidar_lines=64,
                             calibration_source="sequence/calib.txt (P2, Tr)")
