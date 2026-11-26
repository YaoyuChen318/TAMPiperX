"""MuJoCo camera rendering: RGB, depth, segmentation and world-frame point clouds.

Ported from TAMPanda.  Works for fixed and robot-mounted (wrist) cameras,
since the camera pose is read from the simulation at render time.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from piperx_tamp.robot import piperx_spec as spec

# MuJoCo cameras look along -Z with +Y up; vision convention is +Z forward, +Y down.
_CV_TO_GL = np.diag([1.0, -1.0, -1.0])
DEFAULT_EXCLUDES = (*spec.ROBOT_BODIES, "world", "table")


class MujocoCamera:
    def __init__(self, env, width: int = 640, height: int = 480,
                 exclude_bodies: Sequence[str] = DEFAULT_EXCLUDES):
        self.env = env
        self.width, self.height = width, height
        self._renderer: Optional[mujoco.Renderer] = None
        m = env.model
        excl = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in exclude_bodies}
        self._geom_body = m.geom_bodyid.copy()
        self._excluded_bodies = {b for b in excl if b >= 0}

    def _r(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.env.model, height=self.height, width=self.width)
        return self._renderer

    # ---- images -----------------------------------------------------------------
    def render_rgb(self, camera: str) -> np.ndarray:
        r = self._r()
        r.update_scene(self.env.data, camera=camera)
        return r.render().copy()

    def render_depth(self, camera: str) -> np.ndarray:
        r = self._r()
        r.enable_depth_rendering()
        r.update_scene(self.env.data, camera=camera)
        depth = r.render().copy()
        r.disable_depth_rendering()
        return depth

    def render_segmentation(self, camera: str) -> np.ndarray:
        """(H, W) geom ids, -1 for background."""
        r = self._r()
        r.enable_segmentation_rendering()
        r.update_scene(self.env.data, camera=camera)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        ids = seg[:, :, 0].astype(np.int64)
        ids[seg[:, :, 1] != mujoco.mjtObj.mjOBJ_GEOM] = -1
        return ids

    def save_rgb(self, camera: str, path: str):
        import cv2
        cv2.imwrite(path, cv2.cvtColor(self.render_rgb(camera), cv2.COLOR_RGB2BGR))

    # ---- geometry ---------------------------------------------------------------
    def intrinsics(self, camera: str) -> Tuple[float, float, float, float]:
        """(fx, fy, cx, cy) in pixels."""
        fovy = np.deg2rad(self.env.model.cam_fovy[self.env.model.camera(camera).id])
        fy = self.height / (2.0 * np.tan(fovy / 2.0))
        return fy, fy, self.width / 2.0, self.height / 2.0

    def pose(self, camera: str) -> Tuple[np.ndarray, np.ndarray]:
        """Camera position and rotation (OpenGL convention) in the world frame."""
        cid = self.env.model.camera(camera).id
        return self.env.data.cam_xpos[cid].copy(), self.env.data.cam_xmat[cid].reshape(3, 3).copy()

    def _unproject(self, camera, depth, mask):
        fx, fy, cx, cy = self.intrinsics(camera)
        v, u = np.nonzero(mask)
        z = depth[v, u]
        pts_cv = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
        pos, R = self.pose(camera)
        return (R @ _CV_TO_GL @ pts_cv.T).T + pos, (v, u)

    def pointcloud(self, camera: str, min_depth: float = 0.03, max_depth: float = 3.0):
        """Full point cloud (points (N,3), colours (N,3) uint8) in the world frame."""
        rgb, depth = self.render_rgb(camera), self.render_depth(camera)
        mask = (depth > min_depth) & (depth < max_depth)
        pts, (v, u) = self._unproject(camera, depth, mask)
        return pts.astype(np.float32), rgb[v, u]

    def segmented_pointcloud(self, camera: str, min_depth: float = 0.03, max_depth: float = 3.0
                             ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Per-object point clouds {body name: (points, colours)}; robot/table/floor excluded."""
        rgb, depth, seg = self.render_rgb(camera), self.render_depth(camera), self.render_segmentation(camera)
        valid = (depth > min_depth) & (depth < max_depth) & (seg >= 0)
        body = np.full(seg.shape, -1)
        body[seg >= 0] = self._geom_body[seg[seg >= 0]]
        out = {}
        for b in np.unique(body[valid]):
            if b in self._excluded_bodies:
                continue
            pts, (v, u) = self._unproject(camera, depth, valid & (body == b))
            out[self.env.model.body(int(b)).name] = (pts.astype(np.float32), rgb[v, u])
        return out

    def multi_camera_segmented(self, cameras: List[str], max_points: int = 3000,
                               rng: Optional[np.random.Generator] = None, **kw):
        """Merge segmented clouds of several cameras, then subsample each object to max_points."""
        rng = rng or np.random.default_rng(0)
        merged: Dict[str, List] = {}
        for cam in cameras:
            for name, (p, c) in self.segmented_pointcloud(cam, **kw).items():
                merged.setdefault(name, []).append((p, c))
        out = {}
        for name, parts in merged.items():
            p = np.vstack([x[0] for x in parts])
            c = np.vstack([x[1] for x in parts])
            if len(p) > max_points:
                idx = rng.choice(len(p), max_points, replace=False)
                p, c = p[idx], c[idx]
            out[name] = (p, c)
        return out

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
