"""Damped least-squares IK on MuJoCo Jacobians (no extra dependencies).

    dq = J^T (J J^T + lambda^2 I)^-1 e,   e = [position error; rotation error]

Each step is capped in size and clamped to the joint limits.  This is the
same law that is easy to run on the real arm, so it doubles as a reference
for the Mink solver.
"""

from typing import Optional

import mujoco
import numpy as np

from piperx_tamp.ik.base_ik import RobotIKBase, mat_to_quat


class DLSIK(RobotIKBase):
    def __init__(self, *args, damping: float = 0.05, max_step: float = 0.2,
                 max_iters: int = 300, **kwargs):
        super().__init__(*args, **kwargs)
        self.damping = damping
        self.max_step = max_step
        self.max_iters = max_iters
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))

    def _solve_local(self, pos_b, R_b, seed) -> Optional[np.ndarray]:
        m, d = self.model, self.data
        quat_t = mat_to_quat(R_b)
        q = seed.copy()
        lam2 = self.damping ** 2
        for _ in range(self.max_iters):
            d.qpos[:] = 0
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)

            e_pos = pos_b - d.site_xpos[self.site_id]
            R_cur = d.site_xmat[self.site_id].reshape(3, 3)
            r_local = np.zeros(3)
            mujoco.mju_subQuat(r_local, quat_t, mat_to_quat(R_cur))
            e_rot = R_cur @ r_local
            if np.linalg.norm(e_pos) < self.pos_tol and np.linalg.norm(e_rot) < self.ori_tol:
                return q

            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self.site_id)
            J = np.vstack([self._jacp[:, self.dofadr], self._jacr[:, self.dofadr]])
            e = np.concatenate([e_pos, e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > self.max_step:
                dq *= self.max_step / n
            q = np.clip(q + dq, self.lower, self.upper)
        return None
