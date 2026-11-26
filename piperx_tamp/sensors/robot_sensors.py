"""Robot-mounted sensors: joint state, wrist F/T, fingertip touch.

Cameras (3 fixed + wrist) are rendered through perception.MujocoCamera;
their names are listed in ``RobotSensors.cameras``.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

from piperx_tamp.scenes import builder as names


def _sensor_slice(model, name: str) -> Optional[slice]:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sid < 0:
        return None
    adr, dim = model.sensor_adr[sid], model.sensor_dim[sid]
    return slice(adr, adr + dim)


@dataclass
class JointState:
    q: np.ndarray          # arm joint positions [rad]
    dq: np.ndarray         # arm joint velocities [rad/s]
    tau: np.ndarray        # actuator torques on the arm joints [Nm]
    gripper_width: float   # [m]


class JointStateSensor:
    def __init__(self, env):
        self.env = env

    def read(self) -> JointState:
        d, e = self.env.data, self.env
        return JointState(q=d.qpos[e.arm_qadr].copy(), dq=d.qvel[e.arm_dofadr].copy(),
                          tau=d.qfrc_actuator[e.arm_dofadr].copy(),
                          gripper_width=2.0 * float(d.qpos[e.finger_qadr[0]]))


class WristFTSensor:
    """6-axis wrench at the gripper mounting face, in the ft_site frame.

    The raw reading includes the gripper's own weight and changes with
    orientation; call ``tare()`` while the gripper is free (and not moving)
    to zero it in the current pose before measuring contacts.
    """

    def __init__(self, env):
        self.env = env
        self._f = _sensor_slice(env.model, names.WRIST_FORCE)
        self._t = _sensor_slice(env.model, names.WRIST_TORQUE)
        self._site = env.model.site(names.FT_SITE).id
        self._offset = np.zeros(6)

    def raw(self) -> np.ndarray:
        d = self.env.data.sensordata
        return np.concatenate([d[self._f], d[self._t]])

    def tare(self):
        self._offset = self.raw()

    def read(self, world_frame: bool = False) -> np.ndarray:
        w = self.raw() - self._offset
        if world_frame:
            R = self.env.data.site_xmat[self._site].reshape(3, 3)
            w = np.concatenate([R @ w[:3], R @ w[3:]])
        return w


class FingertipTouchSensor:
    """Normal contact force on the left / right finger pads [N]."""

    def __init__(self, env):
        self.env = env
        self._slices = [_sensor_slice(env.model, n) for n in names.TOUCH_SENSORS]

    def read(self) -> Tuple[float, float]:
        d = self.env.data.sensordata
        return tuple(float(d[s][0]) for s in self._slices)


class RobotSensors:
    """All sensors of the scene; missing ones are None."""

    def __init__(self, env):
        m = env.model
        self.joints = JointStateSensor(env)
        self.wrist_ft = WristFTSensor(env) if _sensor_slice(m, names.WRIST_FORCE) else None
        self.touch = (FingertipTouchSensor(env)
                      if all(_sensor_slice(m, n) for n in names.TOUCH_SENSORS) else None)
        self.cameras = [m.camera(i).name for i in range(m.ncam)]

    def snapshot(self) -> Dict:
        out = {"joints": self.joints.read()}
        if self.wrist_ft is not None:
            out["wrist_wrench"] = self.wrist_ft.read()
        if self.touch is not None:
            out["touch"] = self.touch.read()
        return out
