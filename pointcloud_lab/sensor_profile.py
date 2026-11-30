"""Native sensor metadata shared by Phase 5 readers and geometry diagnostics."""
from dataclasses import dataclass

import numpy as np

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

    def read_points(self, path):
        raw = np.fromfile(path, dtype="<f4")
        if not raw.size or raw.size % self.point_columns:
            raise ValueError(f"{path}: expected nonempty {self.point_columns}-column scan")
        points = raw.reshape(-1, self.point_columns)
        if not np.isfinite(points[:, :4]).all():
            raise ValueError(f"{path}: nonfinite XYZ or intensity")
        return points


NUSCENES = SensorProfile("nuScenes", 5, RING, "CAM_FRONT", tuple(zip(RING, (*RING[1:], RING[0]))), 32, 4)
SEMANTICSTF = SensorProfile("SemanticSTF", 5, ("CAM_FRONT",), "CAM_FRONT", lidar_lines=64)
SEMANTICKITTI = SensorProfile("SemanticKITTI", 4, ("image_2",), "image_2", lidar_lines=64)
