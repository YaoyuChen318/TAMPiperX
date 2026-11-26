"""Point-cloud helpers and the object-perception front end used by the task layer."""

from typing import Dict, Optional, Sequence

import numpy as np

from piperx_tamp.perception.mujoco_camera import MujocoCamera
from piperx_tamp.scenes.builder import FIXED_CAMERAS, WRIST_CAMERA


def voxel_downsample(points: np.ndarray, voxel: float = 0.003) -> np.ndarray:
    keys = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(idx)]


def remove_below(points: np.ndarray, z: float, margin: float = 0.002) -> np.ndarray:
    """Drop points on or below the plane z (e.g. table points leaking into an object mask)."""
    return points[points[:, 2] > z + margin]


def remove_outliers(points: np.ndarray, k_sigma: float = 3.0) -> np.ndarray:
    if len(points) < 10:
        return points
    d = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    return points[d < np.median(d) + k_sigma * d.std()]


class ObjectPerception:
    """Segmented object clouds from the fixed cameras, optionally plus the wrist camera."""

    def __init__(self, env, cameras: Sequence[str] = FIXED_CAMERAS, table_z: float = 0.0,
                 width: int = 640, height: int = 480):
        self.env = env
        self.camera = MujocoCamera(env, width, height)
        self.cameras = [c for c in cameras if c in env.sensors.cameras]
        self.table_z = table_z

    def object_clouds(self, include_wrist: bool = False, max_points: int = 3000) -> Dict[str, np.ndarray]:
        cams = list(self.cameras)
        if include_wrist and WRIST_CAMERA in self.env.sensors.cameras:
            cams.append(WRIST_CAMERA)
        clouds = self.camera.multi_camera_segmented(cams, max_points=max_points)
        out = {}
        for name, (pts, _) in clouds.items():
            pts = remove_outliers(remove_below(pts, self.table_z))
            if len(pts):
                out[name] = pts
        return out

    def object_cloud(self, name: str, **kw) -> Optional[np.ndarray]:
        return self.object_clouds(**kw).get(name)

    def close(self):
        self.camera.close()
