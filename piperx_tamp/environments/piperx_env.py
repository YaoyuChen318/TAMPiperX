"""PiPER X MuJoCo environment.

* simulation: ``step()`` runs the controllers and ``mj_step``; with a viewer
  attached it also syncs and paces to real time.  Held objects are carried by
  friction only (``kinematic_attach=False``, default); the old TAMPanda-style
  kinematic attachment is kept as a debugging switch.  While an object is held
  its slip and rotation relative to the TCP are recorded.
* collision queries run on a *separate* MjModel/MjData copy whose robot geoms
  carry a safety margin, so planning never disturbs the simulation and the
  margin does not change the physical contacts.
* objects are free bodies with a ``<name>_freejoint``.
"""

import copy
import time
from pathlib import Path
from typing import Iterable, Optional, Union

import mujoco
import numpy as np

from piperx_tamp.controllers import GripperController, JointPositionController
from piperx_tamp.core.base import BaseEnvironment, ControllerStatus
from piperx_tamp.ik import make_ik, mat_to_quat
from piperx_tamp.robot import piperx_spec as spec
from piperx_tamp.scenes.builder import collision_vertices
from piperx_tamp.sensors import RobotSensors


class PiperXEnv(BaseEnvironment):
    def __init__(self, model: Union[mujoco.MjModel, str, Path], ik: str = "mink",
                 collision_margin: float = 0.004, check_self_collision: bool = True,
                 edge_resolution: float = 0.03, kinematic_attach: bool = False):
        self.model = model if isinstance(model, mujoco.MjModel) else \
            mujoco.MjModel.from_xml_path(str(model))
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.arm_qadr = np.array([m.joint(j).qposadr[0] for j in spec.ARM_JOINTS])
        self.arm_dofadr = np.array([m.joint(j).dofadr[0] for j in spec.ARM_JOINTS])
        self.finger_qadr = np.array([m.joint(j).qposadr[0] for j in spec.FINGER_JOINTS])
        self.finger_dofadr = np.array([m.joint(j).dofadr[0] for j in spec.FINGER_JOINTS])
        self.arm_ctrl = np.array([m.actuator(a).id for a in spec.ARM_ACTUATORS])
        self.gripper_ctrl = m.actuator(spec.GRIPPER_ACTUATOR).id
        jids = [m.joint(j).id for j in spec.ARM_JOINTS]
        self.lower, self.upper = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()
        self.tcp_site = m.site(spec.TCP_SITE).id
        self.edge_resolution = edge_resolution
        self.kinematic_attach = kinematic_attach

        # collision bookkeeping
        self.robot_body_ids = {m.body(b).id for b in spec.ROBOT_BODIES}
        self._ignored_self_pairs = {frozenset(m.body(b).id for b in pair)
                                    for pair in spec.SELF_COLLISION_IGNORE}
        self.check_self_collision = check_self_collision
        self._exceptions: set = set()
        self._held: Optional[dict] = None          # kinematic attachment

        self._cmodel = copy.deepcopy(m)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in self.robot_body_ids:
                self._cmodel.geom_margin[g] = collision_margin
        self._cdata = mujoco.MjData(self._cmodel)

        self.viewer = None
        self.realtime = False
        self._wall_start = None

        self.reset()
        mujoco.mj_forward(m, self.data)
        base = m.body(spec.BASE_BODY).id
        self.ik = make_ik(ik, base_pos=self.data.xpos[base].copy(),
                          base_quat=self.data.xquat[base].copy())
        self.controller = JointPositionController(self)
        self.gripper = GripperController(self)
        self.sensors = RobotSensors(self)
        self.controller.hold(spec.READY_Q)
        self.gripper.open()

    # ---- state -------------------------------------------------------------
    @property
    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    def tcp_pose(self):
        R = self.data.site_xmat[self.tcp_site].reshape(3, 3)
        return self.data.site_xpos[self.tcp_site].copy(), mat_to_quat(R)

    def reset(self, q: Optional[np.ndarray] = None):
        mujoco.mj_resetData(self.model, self.data)
        q = spec.READY_Q if q is None else q
        self.data.qpos[self.arm_qadr] = q
        self.data.qpos[self.finger_qadr] = [spec.FINGER_CTRL_MAX, -spec.FINGER_CTRL_MAX]
        self.data.ctrl[self.arm_ctrl] = q
        self.data.ctrl[self.gripper_ctrl] = spec.FINGER_CTRL_MAX
        self._held = None
        self._exceptions.clear()
        mujoco.mj_forward(self.model, self.data)
        if hasattr(self, "controller"):
            self.controller.hold(q)

    # ---- simulation ----------------------------------------------------------
    def step(self, n: int = 1):
        for _ in range(n):
            self.controller.update()
            self.gripper.update()
            if self._held is not None and self.kinematic_attach:
                self._apply_held(self.model, self.data, self._held["rel_pos"], self._held["rel_mat"])
            mujoco.mj_step(self.model, self.data)
            if self._held is not None:
                self._track_held()
            if self.viewer is not None:
                self._sync_viewer()

    def run_until_idle(self, timeout: float = 30.0, monitor=None) -> bool:
        """Step until the arm controller is idle; returns whether the arm converged.

        ``monitor()`` is called every step; when it returns False the motion is
        stopped with a bounded deceleration and False is returned.
        """
        aborted = False
        for _ in range(int(timeout / self.model.opt.timestep)):
            if self.controller.status() is ControllerStatus.IDLE:
                return self.controller.last_converged and not aborted
            self.step()
            if monitor is not None and not aborted and not monitor():
                aborted = True
                self.controller.decelerate()
        return False

    def execute(self, path, monitor=None, **kwargs) -> bool:
        self.controller.follow_path(path, **kwargs)
        return self.run_until_idle(monitor=monitor)

    def execute_trajectory(self, targets, monitor=None) -> bool:
        self.controller.follow_trajectory(targets)
        return self.run_until_idle(monitor=monitor)

    def rest(self, duration: float):
        self.step(int(duration / self.model.opt.timestep))

    def launch_viewer(self, realtime: bool = True):
        import mujoco.viewer
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data,
                                                   show_left_ui=False, show_right_ui=False)
        self.realtime = realtime
        self._wall_start, self._sim_start = time.perf_counter(), self.data.time
        return self.viewer

    def _sync_viewer(self):
        if not self.viewer.is_running():
            self.viewer = None
            return
        # sync at ~60 Hz, sleep to keep real time
        if int(self.data.time / self.model.opt.timestep) % 8 == 0:
            self.viewer.sync()
        if self.realtime:
            ahead = (self.data.time - self._sim_start) - (time.perf_counter() - self._wall_start)
            if ahead > 0:
                time.sleep(ahead)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    # ---- collision checking ------------------------------------------------
    def add_collision_exception(self, *bodies: str):
        for b in bodies:
            self._exceptions.add(self.model.body(b).id)

    def remove_collision_exception(self, *bodies: str):
        for b in bodies:
            self._exceptions.discard(self.model.body(b).id)

    def clear_collision_exceptions(self):
        self._exceptions.clear()

    def _robot_ids(self):
        if self._held is None:
            return self.robot_body_ids
        return self.robot_body_ids | {self._held["body_id"]}

    def _contacts_ok(self, m, d) -> bool:
        robot = self._robot_ids()
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 in self._exceptions or b2 in self._exceptions:
                continue
            r1, r2 = b1 in robot, b2 in robot
            if r1 and r2:
                if not self.check_self_collision or frozenset((b1, b2)) in self._ignored_self_pairs:
                    continue
                if self._held is not None and self._held["body_id"] in (b1, b2):
                    continue                                    # held object vs fingers
                return False
            if r1 or r2:
                return False
        return True

    def is_collision_free(self, q: np.ndarray) -> bool:
        m, d = self._cmodel, self._cdata
        d.qpos[:] = self.data.qpos
        d.qpos[self.arm_qadr] = q
        mujoco.mj_kinematics(m, d)
        if self._held is not None:
            rel_pos, rel_mat = self._held_rel_now()
            self._apply_held(m, d, rel_pos, rel_mat)
            mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        return self._contacts_ok(m, d)

    def is_edge_collision_free(self, q1: np.ndarray, q2: np.ndarray) -> bool:
        n = max(1, int(np.ceil(np.max(np.abs(q2 - q1)) / self.edge_resolution)))
        # check the far end first, then bisect towards the start
        order = [n] + [k for k in range(1, n)]
        return all(self.is_collision_free(q1 + (q2 - q1) * (k / n)) for k in order)

    def in_limits(self, q: np.ndarray) -> bool:
        return bool(np.all(q >= self.lower) and np.all(q <= self.upper))

    # ---- objects ---------------------------------------------------------------
    def object_names(self) -> list:
        m = self.model
        return [m.body(m.jnt_bodyid[j]).name for j in range(m.njnt)
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]

    def _free_joint(self, name: str):
        j = self.model.joint(f"{name}_freejoint")
        return j.qposadr[0], j.dofadr[0]

    def object_pose(self, name: str):
        b = self.model.body(name).id
        return self.data.xpos[b].copy(), self.data.xquat[b].copy()

    def set_object_pose(self, name: str, pos, quat=(1, 0, 0, 0)):
        qa, va = self._free_joint(name)
        self.data.qpos[qa:qa + 3] = pos
        self.data.qpos[qa + 3:qa + 7] = quat
        self.data.qvel[va:va + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def object_bbox(self, name: str):
        """Box around all collision geoms, aligned with the body frame: (centre_world, half, body_quat).

        For YCB objects the body origin is not the geometric centre, so use this
        centre rather than the body position for grasping.
        """
        v = collision_vertices(self.model, name)
        lo, hi = v.min(axis=0), v.max(axis=0)
        b = self.model.body(name).id
        R = self.data.xmat[b].reshape(3, 3)
        return self.data.xpos[b] + R @ ((lo + hi) / 2), (hi - lo) / 2, self.data.xquat[b].copy()

    def object_half_size(self, name: str) -> np.ndarray:
        """Half extents of the body-aligned box around all collision geoms."""
        return self.object_bbox(name)[1]

    def object_lowest_z(self, name: str) -> float:
        """World z of the lowest collision vertex in the current pose."""
        b = self.model.body(name).id
        v = collision_vertices(self.model, name)
        return float((self.data.xpos[b] + v @ self.data.xmat[b].reshape(3, 3).T)[:, 2].min())

    def payload_offset(self, mass: float, point: np.ndarray) -> np.ndarray:
        """Joint-command offset that makes the position servos carry ``mass`` at ``point``.

        tau = -J(point)^T [0, 0, -m g]  (torque the payload's weight demands),
        offset = tau / kp per joint (kp of the arm's position actuators).  The
        arm's own weight is already compensated in the model (actuatorgravcomp).
        """
        m, d = self.model, self.data
        jacp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, None, np.asarray(point, float), m.body("gripper_base").id)
        J = jacp[:, self.arm_dofadr]
        tau = -J.T @ np.array([0.0, 0.0, -mass * 9.81])
        kp = m.actuator_gainprm[self.arm_ctrl, 0]
        return tau / kp

    def support_bodies(self) -> list:
        """Fixed bodies an object can be put on: the table and place zones."""
        m = self.model
        free = set(self.object_names())
        robot = set(spec.ROBOT_BODIES)
        return [m.body(i).name for i in range(1, m.nbody)
                if m.body(i).name not in free | robot and m.body_parentid[i] == 0]

    # ---- kinematic attachment --------------------------------------------------
    def attach(self, name: str):
        """Mark ``name`` as held: planning carries it with the TCP, and slip is recorded.

        Only with ``kinematic_attach=True`` is it also forced to follow the TCP
        in the simulation; otherwise friction alone holds it.
        """
        qa, va = self._free_joint(name)
        b = self.model.body(name).id
        self._held = {"name": name, "body_id": b, "qadr": qa, "vadr": va,
                      "max_slip": 0.0, "max_rot": 0.0, "tcp": []}
        self._held["rel_pos"], self._held["rel_mat"] = self._held_rel_now()

    def detach(self):
        self._held = None

    @property
    def held_object(self) -> Optional[str]:
        return None if self._held is None else self._held["name"]

    def held_offset(self):
        """Pose of the held object in the TCP frame at the moment it was grasped."""
        return (None, None) if self._held is None else (self._held["rel_pos"], self._held["rel_mat"])

    def held_motion(self):
        """(max slip [m], max rotation [deg]) of the held object relative to the TCP so far."""
        return (0.0, 0.0) if self._held is None else (self._held["max_slip"], self._held["max_rot"])

    def _held_rel_now(self):
        b = self._held["body_id"]
        p_ee, R_ee = self.data.site_xpos[self.tcp_site], self.data.site_xmat[self.tcp_site].reshape(3, 3)
        return R_ee.T @ (self.data.xpos[b] - p_ee), R_ee.T @ self.data.xmat[b].reshape(3, 3)

    def held_tcp_accel(self, window: float = 0.02) -> float:
        """Peak TCP acceleration [m/s^2] while holding (moving average over ``window`` s)."""
        if self._held is None or len(self._held["tcp"]) < 5:
            return 0.0
        X = np.array(self._held["tcp"])
        dt = self.model.opt.timestep
        A = np.linalg.norm(np.diff(X, 2, axis=0), axis=1) / dt ** 2
        k = max(1, int(window / dt))
        return float(np.convolve(A, np.ones(k) / k, mode="valid").max()) if len(A) >= k else float(A.max())

    def _track_held(self):
        h = self._held
        h["tcp"].append(self.data.site_xpos[self.tcp_site].copy())
        rel_pos, rel_mat = self._held_rel_now()
        h["max_slip"] = max(h["max_slip"], float(np.linalg.norm(rel_pos - h["rel_pos"])))
        c = np.clip((np.trace(h["rel_mat"].T @ rel_mat) - 1) / 2, -1.0, 1.0)
        h["max_rot"] = max(h["max_rot"], float(np.degrees(np.arccos(c))))

    def _apply_held(self, m, d, rel_pos, rel_mat):
        h = self._held
        p_ee, R_ee = d.site_xpos[self.tcp_site], d.site_xmat[self.tcp_site].reshape(3, 3)
        qa = h["qadr"]
        d.qpos[qa:qa + 3] = p_ee + R_ee @ rel_pos
        d.qpos[qa + 3:qa + 7] = mat_to_quat(R_ee @ rel_mat)
        if d is self.data:
            d.qvel[h["vadr"]:h["vadr"] + 6] = 0


def make_env(builder=None, ik: str = "mink", **kwargs) -> PiperXEnv:
    """Build the scene (default: configs/blocks_tabletop.json) and return its env."""
    from piperx_tamp.scenes.builder import default_tabletop
    return (builder or default_tabletop()).build_env(ik=ik, **kwargs)


def iter_contacts(env: PiperXEnv) -> Iterable[tuple]:
    """(body1, body2, dist) of the current simulation contacts, for debugging."""
    m, d = env.model, env.data
    for c in d.contact[:d.ncon]:
        yield m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name, c.dist
