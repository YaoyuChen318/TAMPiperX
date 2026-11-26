"""Shared IK machinery: robot-only model, base-frame conversion, multi-seed search.

IK runs on its own copy of the robot model (``piper_x.xml`` without the
scene), so it never touches the simulation state.  Targets come in the world
frame and are converted to the robot base frame with the base pose from the
scene, so the robot can be mounted anywhere.
"""

from typing import List, Optional, Sequence

import mujoco
import numpy as np

from piperx_tamp.core.base import BaseIK
from piperx_tamp.robot import piperx_spec as spec


def quat_to_mat(quat) -> np.ndarray:
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, float))
    return mat.reshape(3, 3)


def mat_to_quat(mat) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(mat, float).ravel())
    return quat


class RobotIKBase(BaseIK):
    """Subclasses implement ``_solve_local(pos_b, R_b, seed) -> q or None``."""

    def __init__(self, base_pos=(0, 0, 0), base_quat=(1, 0, 0, 0),
                 pos_tol: float = 1e-3, ori_tol: float = 5e-3, rng_seed: int = 0):
        self.model = mujoco.MjModel.from_xml_path(str(spec.ROBOT_XML))
        self.data = mujoco.MjData(self.model)
        self.site_id = self.model.site(spec.TCP_SITE).id
        self.qadr = np.array([self.model.joint(j).qposadr[0] for j in spec.ARM_JOINTS])
        self.dofadr = np.array([self.model.joint(j).dofadr[0] for j in spec.ARM_JOINTS])
        jids = [self.model.joint(j).id for j in spec.ARM_JOINTS]
        self.lower = self.model.jnt_range[jids, 0].copy()
        self.upper = self.model.jnt_range[jids, 1].copy()
        self.pos_tol, self.ori_tol = pos_tol, ori_tol
        self.rng = np.random.default_rng(rng_seed)
        self.set_base_pose(base_pos, base_quat)

    def set_base_pose(self, pos, quat):
        self.base_pos = np.asarray(pos, float)
        self.base_R = quat_to_mat(quat)

    # ---- forward kinematics ---------------------------------------------
    def fk(self, q: np.ndarray):
        """World-frame TCP pose (pos, quat) for arm joints q."""
        self.data.qpos[:] = 0
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        p = self.base_pos + self.base_R @ self.data.site_xpos[self.site_id]
        R = self.base_R @ self.data.site_xmat[self.site_id].reshape(3, 3)
        return p, mat_to_quat(R)

    def pose_error(self, q, pos, quat):
        p, qt = self.fk(q)
        dpos = np.linalg.norm(pos - p)
        r = np.zeros(3)
        mujoco.mju_subQuat(r, np.asarray(quat, float), qt)
        return dpos, np.linalg.norm(r)

    # ---- solving ----------------------------------------------------------
    def _to_base(self, pos, quat):
        pos_b = self.base_R.T @ (np.asarray(pos, float) - self.base_pos)
        R_b = self.base_R.T @ quat_to_mat(quat)
        return pos_b, R_b

    def _solve_local(self, pos_b, R_b, seed) -> Optional[np.ndarray]:
        raise NotImplementedError

    def solve(self, pos, quat, seed=None) -> Optional[np.ndarray]:
        seed = spec.READY_Q if seed is None else np.asarray(seed, float)
        pos_b, R_b = self._to_base(pos, quat)
        q = self._solve_local(pos_b, R_b, np.clip(seed, self.lower, self.upper))
        if q is None or np.any(q < self.lower - 1e-6) or np.any(q > self.upper + 1e-6):
            return None
        return q

    def default_seeds(self, first=None, n_random: int = 8) -> List[np.ndarray]:
        seeds = [] if first is None else [np.asarray(first, float)]
        seeds += [spec.READY_Q, spec.HOME_Q]
        seeds += list(self.rng.uniform(self.lower, self.upper, size=(n_random, spec.NDOF)))
        return seeds

    def solve_multi(self, pos, quat, seeds: Optional[Sequence[np.ndarray]] = None,
                    max_solutions: int = 4, min_separation: float = 0.3) -> List[np.ndarray]:
        seeds = self.default_seeds() if seeds is None else list(seeds)
        ref = seeds[0]
        found: List[np.ndarray] = []
        for s in seeds:
            q = self.solve(pos, quat, s)
            if q is None or any(np.linalg.norm(q - f) < min_separation for f in found):
                continue
            found.append(q)
            if len(found) >= max_solutions:
                break
        found.sort(key=lambda q: np.linalg.norm(q - ref))
        return found
