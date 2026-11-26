"""Differential IK with Mink (Kevin Zakka), as in TAMPanda, plus joint-limit constraints."""

from typing import Optional

import mink
import numpy as np

from piperx_tamp.ik.base_ik import RobotIKBase, mat_to_quat
from piperx_tamp.robot import piperx_spec as spec


class MinkIK(RobotIKBase):
    def __init__(self, *args, dt: float = 0.05, max_iters: int = 300,
                 solver: str = "daqp", posture_cost: float = 1e-3, **kwargs):
        super().__init__(*args, **kwargs)
        self.dt = dt
        self.max_iters = max_iters
        self.solver = solver
        self.configuration = mink.Configuration(self.model)
        self.ee_task = mink.FrameTask(frame_name=spec.TCP_SITE, frame_type="site",
                                      position_cost=1.0, orientation_cost=1.0, lm_damping=1.0)
        self.posture_task = mink.PostureTask(model=self.model, cost=posture_cost)
        self.limits = [mink.ConfigurationLimit(self.model)]

    def _solve_local(self, pos_b, R_b, seed) -> Optional[np.ndarray]:
        q0 = np.zeros(self.model.nq)
        q0[self.qadr] = seed
        self.configuration.update(q0)
        self.posture_task.set_target(q0)
        target = mink.SE3.from_rotation_and_translation(mink.SO3(wxyz=mat_to_quat(R_b)), pos_b)
        self.ee_task.set_target(target)
        tasks = [self.ee_task, self.posture_task]
        for _ in range(self.max_iters):
            vel = mink.solve_ik(self.configuration, tasks, self.dt, self.solver,
                                damping=1e-3, limits=self.limits)
            self.configuration.integrate_inplace(vel, self.dt)
            err = self.ee_task.compute_error(self.configuration)
            if np.linalg.norm(err[:3]) < self.pos_tol and np.linalg.norm(err[3:]) < self.ori_tol:
                return self.configuration.q[self.qadr].copy()
        return None
