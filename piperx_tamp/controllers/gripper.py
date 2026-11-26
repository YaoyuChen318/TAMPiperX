"""AgileX parallel gripper: position mode for opening, force mode for grasping.

``actuator7`` drives finger 1; finger 2 follows through the joint equality.

* position mode (open / pre-shape): ctrl = half the opening in [0, 0.05],
  PD servo from piper_x.xml.
* force mode (grasp): the actuator is switched to a pure force source,
  force = ctrl - kd * qdot, and commanded to close with ``2 * F``; since one
  actuator drives both fingers, each finger presses with ``F`` [N] (clamping
  force).  Limited to the real gripper's 50 N.
"""

import numpy as np

from piperx_tamp.robot import piperx_spec as spec
from piperx_tamp.scenes import physics


class GripperController:
    def __init__(self, env, stop_vel: float = 2e-3, kd: float = 20.0):
        self.env = env
        self.stop_vel = stop_vel
        self.kd = kd                         # [N s/m] damping in force mode (gentle contact)
        a = env.gripper_ctrl
        m = env.model
        self._position_params = (m.actuator_gainprm[a].copy(), m.actuator_biasprm[a].copy(),
                                 m.actuator_ctrlrange[a].copy(), m.actuator_forcerange[a].copy())
        self.mode = "position"
        self.force = 0.0
        self._force_now = 0.0
        self._ramp = 0.0

    # ---- state ------------------------------------------------------------------
    @property
    def width(self) -> float:
        return 2.0 * float(self.env.data.qpos[self.env.finger_qadr[0]])

    @property
    def speed(self) -> float:
        return abs(float(self.env.data.qvel[self.env.finger_dofadr[0]]))

    # ---- position mode ----------------------------------------------------------
    def _position_mode(self):
        if self.mode != "position":
            a, m = self.env.gripper_ctrl, self.env.model
            (m.actuator_gainprm[a], m.actuator_biasprm[a],
             m.actuator_ctrlrange[a], m.actuator_forcerange[a]) = (x.copy() for x in self._position_params)
            self.mode, self.force, self._force_now = "position", 0.0, 0.0

    def set_width(self, width: float):
        self._position_mode()
        self.env.data.ctrl[self.env.gripper_ctrl] = np.clip(width / 2.0, 0.0, spec.FINGER_CTRL_MAX)

    def open(self, width: float = spec.MAX_OPENING):
        self.set_width(width)

    def close(self):
        """Position-mode close (no force control); prefer ``grasp(force)``."""
        self.set_width(0.0)

    # ---- force mode ----------------------------------------------------------------
    def grasp(self, force: float, close_speed: float = 0.05, contact_force: float = 0.2,
              max_time: float = 2.0) -> bool:
        """Close until both pads touch, then squeeze with ``force`` newtons per finger.

        Phase 1 closes in position mode at ``close_speed`` [m/s, opening rate];
        a pure force command from the open position would accelerate the light
        fingers so much that they tunnel through the object (observed above
        ~20 N).  Phase 2 switches to force mode.  Blocking; returns whether
        both pads made contact.
        """
        env, dt = self.env, self.env.model.opt.timestep
        self._position_mode()
        target = self.width
        touched = False
        for _ in range(int(max_time / dt)):
            target = max(0.0, target - close_speed * dt)
            env.data.ctrl[env.gripper_ctrl] = target / 2.0
            env.step()
            if env.sensors.touch is not None:
                touched = min(env.sensors.touch.read()) > contact_force
            if touched or target <= 0.0:
                break
        self.squeeze(force)
        return touched

    def squeeze(self, force: float, ramp_time: float = 0.2):
        """Force mode: ramp the per-finger clamping force to ``force`` over ``ramp_time`` s.

        Non-blocking; the ramp runs in ``update()`` (called every physics step).
        """
        force = float(np.clip(force, 0.0, physics.GRIPPER_MAX_FORCE))
        a, m = self.env.gripper_ctrl, self.env.model
        if self.mode != "force":
            fmax = 2 * physics.GRIPPER_MAX_FORCE
            m.actuator_gainprm[a] = 0
            m.actuator_gainprm[a, 0] = 1.0
            m.actuator_biasprm[a] = 0
            m.actuator_biasprm[a, 2] = -self.kd
            m.actuator_ctrlrange[a] = [-fmax, fmax]
            m.actuator_forcerange[a] = [-fmax, fmax]
            # start from the force the position servo was applying
            self._force_now = min(max(-self.env.data.actuator_force[a] / 2.0, 0.0), force)
            self.mode = "force"
        self.force = force
        dt = self.env.model.opt.timestep
        self._ramp = max(abs(force - self._force_now), 1e-6) * dt / max(ramp_time, dt)
        self.env.data.ctrl[a] = -2.0 * self._force_now          # negative = closing

    def release(self, ramp_time: float = 0.2, open_width: float = spec.MAX_OPENING):
        """Ramp the grip force to zero, then open (blocking)."""
        if self.mode == "force":
            self.squeeze(0.0, ramp_time)
            self.env.step(int((ramp_time + 0.05) / self.env.model.opt.timestep))
        self.open(open_width)
        self.wait()

    def update(self):
        """Force mode: advance the force ramp."""
        if self.mode == "force" and self._force_now != self.force:
            step = np.clip(self.force - self._force_now, -self._ramp, self._ramp)
            self._force_now += step
            self.env.data.ctrl[self.env.gripper_ctrl] = -2.0 * self._force_now

    def wait(self, max_time: float = 1.5, min_time: float = 0.1) -> float:
        """Step until the fingers stop moving; returns the final width."""
        dt = self.env.model.opt.timestep
        for i in range(int(max_time / dt)):
            self.env.step()
            if i * dt > min_time and self.speed < self.stop_vel:
                break
        return self.width

    def is_holding(self, min_width: float = 0.004, min_force: float = None) -> bool:
        """Fingers stopped on something: not fully closed and both pads in contact."""
        if self.width < min_width:
            return False
        touch = getattr(self.env.sensors, "touch", None)
        if touch is None:
            return True
        if min_force is None:
            min_force = 0.3 * self.force if self.mode == "force" else 0.5
        left, right = touch.read()
        return left > min_force and right > min_force
