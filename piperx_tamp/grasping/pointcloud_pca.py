"""Grasps from a segmented point cloud: fit an oriented box, then use the geometric planner.

Ported from TAMPanda's PointCloudGraspPlanner.  Two box fits:

* ``upright=True`` (default, objects resting on the table): box Z = world Z;
  the horizontal axes come from the minimum-area rectangle around the XY
  projection (exact for boxes, unlike PCA, whose axes are arbitrary for
  cube-like objects); the bottom is extended to the table, which the
  cameras cannot see.
* ``upright=False``: plain PCA box (TAMPanda behaviour), for tilted objects.
"""

from typing import List, Optional

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from piperx_tamp.grasping.candidate import GraspCandidate
from piperx_tamp.grasping.geometric import GeometricGraspPlanner
from piperx_tamp.ik import mat_to_quat

MIN_POINTS = 20


def _min_area_rect(xy: np.ndarray):
    """(centre (2,), half extents (2,), yaw) of the minimum-area rectangle around xy."""
    try:
        hull = xy[ConvexHull(xy).vertices]
    except QhullError:
        hull = xy
    best = None
    edges = np.diff(np.vstack([hull, hull[:1]]), axis=0)
    for e in edges:
        n = np.linalg.norm(e)
        if n < 1e-9:
            continue
        yaw = np.arctan2(e[1], e[0])
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        local = hull @ R
        lo, hi = local.min(0), local.max(0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, R @ ((lo + hi) / 2), (hi - lo) / 2, yaw)
    return best[1], best[2], best[3]


def fit_obb(points: np.ndarray, table_z: Optional[float] = None, upright: bool = True):
    """(centre, half_size, quat) of a box around ``points``."""
    if upright:
        c_xy, half_xy, yaw = _min_area_rect(points[:, :2])
        z_lo = points[:, 2].min() if table_z is None else min(points[:, 2].min(), table_z)
        z_hi = points[:, 2].max()
        centre = np.array([c_xy[0], c_xy[1], (z_lo + z_hi) / 2])
        half = np.array([half_xy[0], half_xy[1], (z_hi - z_lo) / 2])
        return centre, half, np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])

    c = points.mean(axis=0)
    _, _, Vt = np.linalg.svd(points - c, full_matrices=False)
    axes = Vt.T
    k = int(np.argmax(np.abs(axes[2])))             # most vertical axis -> box z
    z = axes[:, k] * np.sign(axes[2, k])
    rest = [axes[:, i] for i in range(3) if i != k]
    x = rest[0] - z * np.dot(rest[0], z)
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    local = (points - c) @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    if table_z is not None and abs(z[2]) > 0.95:
        lo[2] = min(lo[2], (table_z - c[2]) / z[2])
    return c + R @ ((lo + hi) / 2), (hi - lo) / 2, mat_to_quat(R)


class PointCloudGraspPlanner:
    def __init__(self, geometric: Optional[GeometricGraspPlanner] = None, upright: bool = True,
                 **kwargs):
        self.geometric = geometric or GeometricGraspPlanner(**kwargs)
        self.upright = upright

    def generate_candidates(self, points: np.ndarray) -> List[GraspCandidate]:
        if len(points) < MIN_POINTS:
            return []
        pos, half, quat = fit_obb(points, self.geometric.table_z, self.upright)
        return self.geometric.generate_candidates(pos, half, quat)
