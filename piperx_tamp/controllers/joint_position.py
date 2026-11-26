"""Joint position controller for the 6 arm joints.

The PiPER X actuators are position servos (PD) with gravity compensation in
the model, so the controller only has to stream joint targets: a path is
time-parameterised once (trapezoidal profile, one target per physics step)
and fed to ``ctrl`` step by step.  After the last target the controller
waits until the arm has converged (or a settle timeout) before reporting
IDLE.  This matches the real arm's joint position mode.
"""

from typing import List, Optional

import numpy as np

from piperx_tamp.core.base import BaseController, ControllerStatus
from piperx_tamp.planners.path_utils import time_parameterize


class JointPositionController(BaseController):
    def __init__(self, env, max_vel: float = 1.0, max_acc: float = 2.0,
                 tolerance: float = 0.005, accept_tolerance: float = 0.02,
                 settle_time: float = 1.5):
        self.env = env
        self.max_vel = max_vel
        self.max_acc = max_acc
        self.tolerance = tolerance                # stop waiting once this close
        self.accept_tolerance = accept_tolerance  # reached, if within this after settling
        self.settle_steps = int(settle_time / env.model.opt.timestep)
        self._queue: List[np.ndarray] = []
        self._target = env.arm_q.copy()
        self._prev_target = self._target.copy()
        self._settle = 0
        self._status = ControllerStatus.IDLE
        self.last_converged = True
        self.last_error = 0.0
        # feedforward added to the command (payload compensation), ramped
        self._offset = np.zeros(len(self._target))
        self._offset_goal = np.zeros(len(self._target))
        self._offset_rate = 0.0

    # ---- commands -------------------------------------------------------
    def follow_path(self, path: List[np.ndarray], max_vel: Optional[float] = None,
                    max_acc: Optional[float] = None):
        """Execute a joint path starting near the current target."""
        path = [self._target.copy()] + [np.asarray(p, float) for p in path]
        self._queue = time_parameterize(path, self.env.model.opt.timestep,
                                        max_vel or self.max_vel, max_acc or self.max_acc)
        self._settle = 0
        self._status = ControllerStatus.MOVING

    def follow_trajectory(self, targets: List[np.ndarray]):
        """Stream precomputed joint targets, one per physics step (e.g. tcp_limited_trajectory)."""
        self._queue = [np.asarray(q, float) for q in targets]
        self._settle = 0
        self._status = ControllerStatus.MOVING

    def decelerate(self, max_acc: float = 2.0):
        """Replace the remaining trajectory by a stop with at most ``max_acc`` [rad/s^2] per joint."""
        dt = self.env.model.opt.timestep
        v = (self._target - self._prev_target) / dt
        T = max(np.abs(v).max() / max_acc, dt)
        n = int(np.ceil(T / dt))
        q0 = self._target.copy()
        t = np.arange(1, n + 1) * dt
        self._queue = [q0 + v * (ti - ti ** 2 / (2 * T)) for ti in t]
        self._settle = 0
        self._status = ControllerStatus.MOVING

    def set_offset(self, offset: np.ndarray, ramp_time: float = 0.3):
        """Ramp a joint-command offset (e.g. payload gravity feedforward) over ramp_time."""
        self._offset_goal = np.asarray(offset, float).copy()
        dt = self.env.model.opt.timestep
        self._offset_rate = np.abs(self._offset_goal - self._offset).max() * dt / max(ramp_time, dt)

    def move_to(self, q: np.ndarray, **kwargs):
        self.follow_path([np.asarray(q, float)], **kwargs)

    def hold(self, q: Optional[np.ndarray] = None):
        """Hold q (default: the current joint positions)."""
        self._queue = []
        self._target = (self.env.arm_q if q is None else np.asarray(q, float)).copy()
        self._prev_target = self._target.copy()
        self.env.data.ctrl[self.env.arm_ctrl] = self._target
        self._status = ControllerStatus.IDLE

    def stop(self):
        self.hold()

    # ---- per-step update ----------------------------------------------
    def update(self):
        self._prev_target = self._target
        if self._queue:
            self._target = self._queue.pop(0)
        if self._offset_rate > 0:
            self._offset += np.clip(self._offset_goal - self._offset, -self._offset_rate, self._offset_rate)
        self.env.data.ctrl[self.env.arm_ctrl] = self._target + self._offset
        if self._status is ControllerStatus.MOVING and not self._queue:
            err = np.max(np.abs(self.env.arm_q - self._target))
            self._settle += 1
            if err < self.tolerance or self._settle >= self.settle_steps:
                # With a payload the position servos keep a small steady-state
                # error (0.6 kg mustard bottle: 0.008 rad on joint 4, ~1 mm at the TCP).
                self.last_converged = err < self.accept_tolerance
                self.last_error = err
                self._status = ControllerStatus.IDLE

    def status(self) -> ControllerStatus:
        return self._status

    @property
    def target(self) -> np.ndarray:
        return self._target.copy()
