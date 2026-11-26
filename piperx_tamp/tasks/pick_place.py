"""Pick and place for the PiPER X with grip-force control and acceleration-limited transport.

The object is carried by friction only.  State machine:

    PRESHAPE  open to object width + 3 cm                     (position mode)
    APPROACH  plan to the pre-grasp pose                      (free motion)
    DESCEND   straight line to the grasp pose                 (DESCENT limits)
    CLOSE     close at 5 cm/s until both pads touch           (position mode)
    SQUEEZE   ramp to N_cmd = S * N_req(m, mu, h, a)          (force mode, 0.2 s)
    TEST LIFT lift 2 cm, hold 0.3 s, measure the mass with the wrist F/T
              -> re-plan force / acceleration with the measured mass;
                 infeasible -> put back, next candidate
    LIFT      straight up                                     (LIFT limits)
    TRANSPORT up to the carry height, straight across, down   (CARRY limits)
              (RRT* only if the straight moves are blocked)
              slip monitor: finger opening change > 1 mm or a pad force
              below half the command -> 1st time: +30 % force and half the
              acceleration; 2nd time: stop and set the object down
    PLACE     straight down, stopping early on contact (F/T), release the
              force over 0.2 s, open, retreat

Grip force model: controllers/grip_force.py.  TCP limits are enforced on
every segment by planners.path_utils.tcp_limited_trajectory (quintic,
jerk-bounded, rest-to-rest).

Grasp sources (``grasp_source``):
    "geometric"  object pose and size from the simulator (ground truth)
    "pointcloud" segmented multi-camera cloud -> box fit -> geometric grasps
    "graspgen"   segmented cloud -> GraspGen server (needs a GraspGenPlanner)
"""

from dataclasses import dataclass, field, replace
from typing import List, Optional

import numpy as np

from piperx_tamp.controllers.grip_force import G, GripPlan, plan_grip
from piperx_tamp.grasping import (
    GeometricGraspPlanner, GraspCandidate, PointCloudGraspPlanner, filter_reachable, fit_obb,
)
from piperx_tamp.ik import mat_to_quat, quat_to_mat
from piperx_tamp.perception import ObjectPerception
from piperx_tamp.planners import RobustPlanner, linear_path
from piperx_tamp.planners.path_utils import tcp_limited_trajectory
from piperx_tamp.robot import piperx_spec as spec
from piperx_tamp.scenes import physics


@dataclass(frozen=True)
class MotionLimits:
    """TCP speed [m/s], acceleration [m/s^2], jerk [m/s^3]; joint speed [rad/s], acceleration [rad/s^2]."""
    v: float
    a: float
    j: float
    qd: float = 0.5
    qdd: float = 1.0


DESCENT = MotionLimits(v=0.05, a=0.2, j=1.0, qd=0.5, qdd=1.0)
TEST_LIFT = MotionLimits(v=0.02, a=0.1, j=0.5, qd=0.2, qdd=0.5)
PLACE_DESCENT = MotionLimits(v=0.05, a=0.2, j=0.5, qd=0.3, qdd=0.5)
RETREAT = MotionLimits(v=0.1, a=0.5, j=2.0, qd=0.5, qdd=1.0)


def carry_limits(accel: float, arm: float, v: float = 0.2) -> MotionLimits:
    """Limits while carrying.  The acceleration ramp lasts at least one pendulum
    period of the held object (f_p = sqrt(g/h) / 2pi), which keeps the residual
    swing small: jerk <= a * f_p."""
    f_p = np.sqrt(G / max(arm, 0.01)) / (2 * np.pi)
    return MotionLimits(v=v, a=accel, j=float(np.clip(accel * f_p, 0.3, 5.0)), qd=0.3, qdd=0.5)


@dataclass
class PickPlaceResult:
    success: bool
    stage: str                         # "grasp", "pick", "lift", "transport", "slip_abort", "place", "misplaced", "done"
    grasp: Optional[GraspCandidate] = None
    place_error: Optional[float] = None    # final object position error [m]
    grip_force: Optional[float] = None     # final clamping force per finger [N]
    carry_accel: Optional[float] = None    # TCP acceleration limit while carrying [m/s^2]
    measured_mass: Optional[float] = None  # from the wrist F/T test lift [kg]
    peak_accel: Optional[float] = None     # measured TCP acceleration while held [m/s^2]
    slip_events: int = 0
    max_slip: Optional[float] = None       # object motion relative to the TCP while held [m]
    max_rotation: Optional[float] = None   # [deg]
    log: List[str] = field(default_factory=list)


def _yaw_mat(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class PickPlaceExecutor:
    def __init__(self, env, planner: Optional[RobustPlanner] = None,
                 perception: Optional[ObjectPerception] = None,
                 graspgen=None, table_z: float = 0.0,
                 move_vel: float = 1.0, grip_safety: float = 2.0, carry_accel: float = 0.5,
                 carry_speed: float = 0.2, max_candidates: int = 6, verbose: bool = True):
        self.env = env
        self.planner = planner or RobustPlanner(env)
        self.perception = perception
        self.graspgen = graspgen
        self.table_z = table_z
        self.geometric = GeometricGraspPlanner(table_z=table_z)
        self.pointcloud = PointCloudGraspPlanner(self.geometric)
        self.move_vel = move_vel                 # free (empty-gripper) joint motion [rad/s]
        self.grip_safety = grip_safety           # S
        self.carry_accel = carry_accel           # design TCP acceleration while carrying [m/s^2]
        self.carry_speed = carry_speed           # TCP speed while carrying [m/s]
        self.max_candidates = max_candidates
        self.verbose = verbose
        self.log: List[str] = []
        self._fk = lambda q: self.env.ik.fk(q)[0]

    def _say(self, msg):
        self.log.append(msg)
        if self.verbose:
            print(f"[pick_place] {msg}")

    # ---- motion primitives --------------------------------------------------------------
    def move_to_q(self, q, vel=None) -> bool:
        """Free joint-space motion (empty gripper)."""
        path = self.planner.plan(self.env.arm_q, q)
        if path is None:
            return False
        if not self.env.execute(path, max_vel=vel or self.move_vel):
            self._say(f"  move: arm did not reach the target (error {self.env.controller.last_error:.3f} rad)")
            return False
        return True

    def _execute_segments(self, segments, limits: MotionLimits, what: str, monitor=None) -> bool:
        traj, _ = tcp_limited_trajectory(segments, self._fk, self.env.model.opt.timestep,
                                         limits.v, limits.a, limits.j, limits.qd, limits.qdd)
        if not self.env.execute_trajectory(traj, monitor=monitor):
            if not (monitor is not None and getattr(monitor, "aborted", False)):
                self._say(f"  {what}: arm did not reach the target "
                          f"(error {self.env.controller.last_error:.3f} rad)")
            return False
        return True

    def move_linear(self, pos, quat=None, limits: MotionLimits = DESCENT, monitor=None,
                    what: str = "linear move") -> bool:
        # start from the last commanded target, not the measured joints: the
        # servo lags a little and restarting from the measurement would step
        # the command backwards (an acceleration spike at every segment start)
        path = linear_path(self.env, self.env.controller.target, pos, quat)
        if path is None:
            return False
        return self._execute_segments([path], limits, what, monitor)

    # ---- grasp candidates ---------------------------------------------------------------
    def candidates(self, name: str, source: str = "geometric"):
        """(reachable candidates, estimated object box (centre, half, quat) in the world)."""
        env = self.env
        if source == "geometric":
            box = env.object_bbox(name)
            cands = self.geometric.generate_candidates(*box)
        else:
            if self.perception is None:
                self.perception = ObjectPerception(env, table_z=self.table_z)
            self._say("moving out of the camera view")
            self.move_to_q(spec.OBSERVE_Q)
            env.rest(0.2)
            cloud = self.perception.object_cloud(name)
            if cloud is None:
                self._say(f"{name} not seen by the cameras")
                return [], None
            box = fit_obb(cloud, self.table_z)
            if source == "pointcloud":
                cands = self.pointcloud.generate_candidates(cloud)
            elif source == "graspgen":
                if self.graspgen is None:
                    raise ValueError("grasp_source='graspgen' needs a GraspGenPlanner")
                cands = self.graspgen.generate_candidates(cloud)[:60]
            else:
                raise ValueError(f"unknown grasp source '{source}'")
        for c in cands:                       # pendulum arm w.r.t. the box centre (COM estimate)
            R = quat_to_mat(c.quat)
            r = box[0] - (c.grasp_pos + R[:, 2] * spec.CONTACT_OFFSET)
            c.pendulum_arm = float(np.linalg.norm(r - np.dot(r, R[:, 1]) * R[:, 1]))
        reachable = filter_reachable(cands, env, self.max_candidates, ignore=(name,))
        self._say(f"{len(cands)} grasp candidates, {len(reachable)} reachable ({source})")
        return reachable, box

    # ---- grip force -------------------------------------------------------------------------
    def object_mass_friction(self, name: str):
        """Prior (mass [kg], pad-object sliding friction): YCB mass and the effective
        MuJoCo friction of a finger/object contact (element-wise max, scenes/physics.py)."""
        m = self.env.model
        b = m.body(name).id
        finger = m.geom_friction[[g for g in range(m.ngeom)
                                  if m.body(m.geom_bodyid[g]).name == spec.FINGER_BODIES[0]][0], 0]
        obj = max(m.geom_friction[g, 0] for g in range(m.ngeom)
                  if m.geom_bodyid[g] == b and m.geom_contype[g])
        return float(m.body_subtreemass[b]), float(max(finger, obj))

    def _grip_plan(self, mass, mu, arm) -> GripPlan:
        return plan_grip(mass, mu, arm, self.grip_safety, a_design=self.carry_accel)

    def _measure_mass(self) -> float:
        """Held mass from the wrist F/T (tared before the lift), world z."""
        return float(self.env.sensors.wrist_ft.read(world_frame=True)[2] / G)

    # ---- pick ---------------------------------------------------------------------------------
    def pick(self, name: str, candidates: List[GraspCandidate], box=None):
        """Try candidates in order.  Returns (candidate, GripPlan) or (None, None)."""
        env = self.env
        mass, mu = self.object_mass_friction(name)
        for i, c in enumerate(candidates):
            plan = self._grip_plan(mass, mu, c.pendulum_arm)
            self._say(f"candidate {i + 1}/{len(candidates)} {c.grasp_type.value}: arm h={c.pendulum_arm * 100:.1f} cm, "
                      f"m={mass:.3f} kg, mu={mu:.2f} -> N_req={plan.required:.2f} N @ a={plan.accel:.2f} m/s2, "
                      f"command {plan.force:.2f} N (S={self.grip_safety})")
            if not plan.feasible:
                self._say("  needs more than the rated gripper force even at a_min; skipped")
                continue
            env.gripper.open(min(spec.MAX_OPENING, c.width + 0.03))
            if not self.move_to_q(c.q_approach):
                self._say("  approach: no path")
                continue
            # Tare the wrist F/T here, with nothing touching the gripper and the
            # fingers already at the object width: the F/T baseline depends on the
            # finger positions (their gravity compensation acts through their
            # joints), and taring after closing would absorb part of the weight
            # the fingers already carry.
            env.gripper.set_width(c.width)
            env.gripper.wait()
            env.rest(0.2)
            env.sensors.wrist_ft.tare()
            env.gripper.open(min(spec.MAX_OPENING, c.width + 0.03))
            env.gripper.wait()
            env.add_collision_exception(name)
            try:
                if not self.move_linear(c.grasp_pos, c.quat, DESCENT, what="descent"):
                    self._say("  descent: no straight-line path")
                    self.move_linear(c.approach_pos, c.quat, RETREAT)
                    continue
                env.gripper.grasp(plan.force)
                env.gripper.wait()
                env.rest(0.25)                                  # force ramp
                if not env.gripper.is_holding():
                    self._say(f"  grasp failed (width {env.gripper.width * 1000:.1f} mm)")
                    env.gripper.release()
                    self.move_linear(c.approach_pos, c.quat, RETREAT)
                    continue
                env.attach(name)
                self._remember_bottom(box)

                # test lift: measure the mass, re-plan force and acceleration.
                # Payload feedforward (prior mass) ramps in while the object is
                # still supported, so the load transfer does not jolt the arm.
                com = box[0] if box is not None else env.object_bbox(name)[0]
                env.controller.set_offset(env.payload_offset(mass, com), ramp_time=0.5)
                ok = self.move_linear(c.grasp_pos + np.array([0, 0, 0.02]), c.quat, TEST_LIFT,
                                      what="test lift")
                env.rest(0.3)
                m_meas = self._measure_mass()
                self._measured_mass = m_meas
                if ok and m_meas > 0.2 * mass:
                    plan = self._grip_plan(m_meas, mu, c.pendulum_arm)
                    self._say(f"  test lift: measured {m_meas:.3f} kg -> command {plan.force:.2f} N, "
                              f"carry accel {plan.accel:.2f} m/s2")
                    env.gripper.squeeze(plan.force)
                    env.controller.set_offset(env.payload_offset(m_meas, com), ramp_time=0.2)
                    env.rest(0.25)
                if not ok or not plan.feasible or not env.gripper.is_holding():
                    self._say("  test lift failed or grip infeasible; putting it back")
                    self.move_linear(c.grasp_pos, c.quat, PLACE_DESCENT)
                    env.detach()
                    env.gripper.release(open_width=min(spec.MAX_OPENING, c.width + 0.03))
                    env.controller.set_offset(np.zeros(spec.NDOF))
                    self.move_linear(c.approach_pos, c.quat, RETREAT)
                    continue
                self._plan, self._arm = plan, c.pendulum_arm

                # lift: tall objects are grasped high up; lift less if the wrist cannot go higher
                lim = carry_limits(plan.accel, c.pendulum_arm, v=0.08)
                lifts = [c.lift_pos] + [c.grasp_pos + np.array([0, 0, h]) for h in (0.06, 0.03)]
                monitor = self._slip_monitor()
                if not any(self.move_linear(p, c.quat, lim, monitor, "lift") for p in lifts):
                    self._say("  lift: no straight-line path")
                    self.move_linear(c.grasp_pos, c.quat, PLACE_DESCENT)
                    env.detach()
                    env.gripper.release()
                    env.controller.set_offset(np.zeros(spec.NDOF))
                    continue
            finally:
                env.remove_collision_exception(name)
            return c, plan
        return None, None

    # ---- slip monitor -------------------------------------------------------------------------
    def _slip_monitor(self):
        """Per-step check: finger opening change > 1 mm or a pad force below half the command.

        1st event: +30 % grip force (up to the rated force), half the carry
        acceleration for the remaining moves.  2nd event: abort (decelerate).
        """
        env = self.env
        debounce = int(0.04 / env.model.opt.timestep)       # condition must last 40 ms
        state = {"w0": env.gripper.width, "n": 0}

        def monitor() -> bool:
            width_change = abs(env.gripper.width - state["w0"]) > 0.001
            touch = env.sensors.touch.read() if env.sensors.touch else (np.inf, np.inf)
            weak = min(touch) < 0.5 * env.gripper.force
            state["n"] = state["n"] + 1 if (width_change or weak) else 0
            if state["n"] < debounce:
                return True
            state["n"] = 0
            self._slip_events += 1
            state["w0"] = env.gripper.width
            if self._slip_events == 1:
                new = min(1.3 * env.gripper.force, physics.GRIPPER_RATED_FORCE)
                self._say(f"  slip detected (opening change {width_change}, pad {np.round(touch, 1)} N): "
                          f"force {env.gripper.force:.1f} -> {new:.1f} N, acceleration halved")
                env.gripper.squeeze(new, ramp_time=0.05)
                self._plan = replace(self._plan, force=new, accel=self._plan.accel / 2)
                return True
            self._say("  slip detected again: stopping")
            monitor.aborted = True
            return False

        monitor.aborted = False
        return monitor

    # ---- place --------------------------------------------------------------------------------
    def _remember_bottom(self, box):
        """Store the object's bottom centre (box estimate) in the TCP frame; fixed while held."""
        if box is None:
            box = self.env.object_bbox(self.env.held_object)
        centre, half, quat = box
        half_z = float(np.abs(quat_to_mat(quat)[2]) @ half)       # vertical half extent
        bottom = np.array([centre[0], centre[1], centre[2] - half_z])
        p_tcp, q_tcp = self.env.tcp_pose()
        self._bottom_in_tcp = quat_to_mat(q_tcp).T @ (bottom - p_tcp)

    def _transport_segments(self, ee_above, quat):
        """Straight moves: up to the carry height, across at constant orientation, down."""
        env = self.env
        p_now, _ = env.tcp_pose()
        carry_z = max(p_now[2], ee_above[2])
        waypoints = [np.array([p_now[0], p_now[1], carry_z]),
                     np.array([ee_above[0], ee_above[1], carry_z]), ee_above]
        q, segments = env.controller.target, []
        for w in waypoints:
            if np.linalg.norm(w - env.ik.fk(q)[0]) < 1e-3:
                continue
            seg = linear_path(env, q, w, quat)
            if seg is None:
                return None
            segments.append(seg)
            q = seg[-1]
        return segments

    def _set_down_here(self, surface_z):
        """After an aborted transport: lower the object straight down and release it."""
        env = self.env
        p, quat = env.tcp_pose()
        bottom = p + quat_to_mat(quat) @ self._bottom_in_tcp
        target = p - np.array([0, 0, bottom[2] - (surface_z + 0.004)])
        self._say("  setting the object down here")
        self.move_linear(target, quat, PLACE_DESCENT, self._contact_monitor())
        self._held_motion = env.held_motion()
        self._final_force = env.gripper.force
        env.detach()
        env.gripper.release()
        env.controller.set_offset(np.zeros(spec.NDOF))
        self.move_linear(p, quat, RETREAT)

    def _contact_monitor(self):
        """Stop the place descent once the support carries half the object's weight (F/T)."""
        env = self.env
        m = max(getattr(self, "_measured_mass", 0.0), 0.05)

        def monitor() -> bool:
            if env.sensors.wrist_ft.read(world_frame=True)[2] < 0.5 * m * G:
                monitor.aborted = True
                return False
            return True

        monitor.aborted = False
        return monitor

    def escape(self, released: str) -> bool:
        """Move the open gripper clear of the object it just let go.

        Backing off along the approach is not always possible: when the object
        was put down high up (a stack), the wrist-pitch limit allows only a
        short retreat and the fingers still straddle the object, so every later
        plan would start in collision.  Try straight moves back along the
        approach, diagonally back-and-sideways, then sideways (normal to the
        finger axis, where the open fingers slide off a round object); the
        object may be touched on the way, but the end pose must be fully clear.
        """
        env = self.env
        p, quat = env.tcp_pose()
        R = quat_to_mat(quat)
        back, side = -R[:, 2], R[:, 0]
        directions = [back, back + side, back - side, side, -side]
        env.add_collision_exception(released)
        try:
            for d in directions:
                d = d / np.linalg.norm(d)
                for dist in (0.10, 0.07, 0.05):
                    path = linear_path(env, env.controller.target, p + d * dist, quat)
                    if path is None:
                        continue
                    env.remove_collision_exception(released)
                    clear = env.is_collision_free(path[-1])
                    env.add_collision_exception(released)
                    if clear and self._execute_segments([path], RETREAT, "escape"):
                        return True
        finally:
            env.remove_collision_exception(released)
        self._say(f"  could not move the gripper clear of {released}")
        return False

    def place(self, place_xy, surface_z: Optional[float] = None, clearance: float = 0.004,
              approach_height: float = 0.10) -> bool:
        """Put the held object centred over ``place_xy`` with its bottom on ``surface_z``."""
        env = self.env
        name = env.held_object
        if name is None:
            raise RuntimeError("place() called without a held object")
        surface_z = self.table_z if surface_z is None else surface_z
        bottom_target = np.array([place_xy[0], place_xy[1], surface_z + clearance])
        _, quat_now = env.tcp_pose()
        R_now = quat_to_mat(quat_now)

        options = [(yaw, h) for h in (approach_height, approach_height / 2, 0.02)
                   for yaw in (0.0, np.pi, np.pi / 2, -np.pi / 2)]
        for yaw, height in options:
            R = _yaw_mat(yaw) @ R_now
            quat = mat_to_quat(R)
            ee_place = bottom_target - R @ self._bottom_in_tcp
            ee_above = ee_place + np.array([0, 0, height])
            segments = self._transport_segments(ee_above, quat) if yaw == 0.0 else None
            how = "straight moves"
            if segments is None:
                path = self.planner.plan_to_pose(ee_above, quat, start=env.controller.target)
                if path is None:
                    continue
                segments = [[a, b] for a, b in zip(path[:-1], path[1:])]   # rest-to-rest edges
                how = f"{self.planner.last_method}"
            lim = carry_limits(self._plan.accel, self._arm, v=self.carry_speed)
            self._say(f"transport ({how}, yaw {np.degrees(yaw):.0f} deg, approach {height * 100:.0f} cm): "
                      f"a <= {lim.a:.2f} m/s2, j <= {lim.j:.2f} m/s3, v <= {lim.v:.2f} m/s")
            monitor = self._slip_monitor()
            ok = self._execute_segments(segments, lim, "transport", monitor)
            if monitor.aborted:
                self._set_down_here(self.table_z)
                self._aborted = True
                return False
            if not env.gripper.is_holding():
                self._say("  object dropped during transport")
                return False
            if not ok:
                continue
            # touching the support is expected here: it is a collision exception,
            # and the F/T contact monitor stops the descent
            support = env.support_bodies()
            env.add_collision_exception(*support)
            path = linear_path(env, env.controller.target, ee_place, quat)
            if path is not None:
                self._execute_segments([path], PLACE_DESCENT, "place descent", self._contact_monitor())
            env.remove_collision_exception(*support)
            if path is None:
                self._say("  place descent: no straight-line path; keeping the object")
                continue
            self._held_motion = env.held_motion()
            self._peak_accel = env.held_tcp_accel()
            self._final_force = env.gripper.force
            env.detach()
            env.gripper.release()
            env.controller.set_offset(np.zeros(spec.NDOF))
            self.escape(name)
            env.rest(0.3)
            return True
        self._say("place: no reachable pose above the target")
        return False

    # ---- full task ------------------------------------------------------------------------------
    def pick_and_place(self, name: str, place_xy, surface_z: Optional[float] = None,
                       grasp_source: str = "geometric", return_ready: bool = True) -> PickPlaceResult:
        self.log, self._slip_events, self._aborted = [], 0, False
        self._held_motion, self._peak_accel, self._measured_mass = None, None, None
        self._final_force = None
        env = self.env
        cands, box = self.candidates(name, grasp_source)
        if not cands:
            return PickPlaceResult(False, "grasp", log=self.log)
        grasp, plan = self.pick(name, cands, box)

        def result(ok, stage, err=None):
            slip, rot = self._held_motion or env.held_motion()
            force = self._final_force if self._final_force is not None else env.gripper.force
            return PickPlaceResult(ok, stage, grasp, err, force if plan else None,
                                   plan.accel if plan else None, self._measured_mass,
                                   self._peak_accel if self._peak_accel is not None else env.held_tcp_accel(),
                                   self._slip_events, slip, rot, self.log)

        if grasp is None:
            self._say("all candidates failed")
            return result(False, "pick")
        if not env.gripper.is_holding():
            self._say("object lost during the lift")
            r = result(False, "lift")
            env.detach()
            return r
        if not self.place(place_xy, surface_z):
            r = result(False, "slip_abort" if self._aborted else
                       ("transport" if not env.gripper.is_holding() else "place"))
            env.detach()
            return r
        if return_ready and not self.move_to_q(spec.READY_Q):
            self._say("  could not plan back to the ready pose")
        centre, _, _ = env.object_bbox(name)
        bottom = np.array([centre[0], centre[1], env.object_lowest_z(name)])
        target = np.array([place_xy[0], place_xy[1], self.table_z if surface_z is None else surface_z])
        err = float(np.linalg.norm(bottom - target))
        r = result(err < 0.03, "done" if err < 0.03 else "misplaced", err)
        self._say(f"done: error {err * 1000:.1f} mm, slip {r.max_slip * 1000:.1f} mm, rotation "
                  f"{r.max_rotation:.1f} deg, peak TCP accel {r.peak_accel:.2f} m/s2 while held")
        return r


# ---- stacking ----------------------------------------------------------------------------------------

@dataclass
class StackResult:
    success: bool                 # top object rests on the base, both upright, after settling
    pick_place: PickPlaceResult
    on_base: bool = False         # top touches the base and not the table
    offset: float = 0.0           # horizontal distance between the two centres [m]
    top_tilt: float = 0.0         # [deg]
    base_tilt: float = 0.0        # [deg]
    log: List[str] = field(default_factory=list)


def _tilt_deg(quat) -> float:
    return float(np.degrees(np.arccos(np.clip(quat_to_mat(quat)[2, 2], -1.0, 1.0))))


def stack(ex: PickPlaceExecutor, top: str, base: str, grasp_source: str = "geometric",
          settle: float = 3.0, max_tilt: float = 5.0) -> StackResult:
    """Put object ``top`` centred on the upper face of object ``base``.

    The base's top face (centre xy, height) comes from the simulator box
    ("geometric") or from a box fit to its camera point cloud ("pointcloud").
    After releasing, the scene settles for ``settle`` s and the stack is
    checked: top touches the base and not the table, both within ``max_tilt``.
    """
    env = ex.env
    if grasp_source == "geometric":
        centre, half, quat = env.object_bbox(base)
    else:
        if ex.perception is None:
            ex.perception = ObjectPerception(env, table_z=ex.table_z)
        ex.move_to_q(spec.OBSERVE_Q)
        env.rest(0.2)
        cloud = ex.perception.object_cloud(base)
        if cloud is None:
            return StackResult(False, PickPlaceResult(False, "perception"), log=[f"{base} not seen"])
        centre, half, quat = fit_obb(cloud, ex.table_z)
    base_top = float(centre[2] + np.abs(quat_to_mat(quat)[2]) @ half)
    ex._say(f"stack {top} on {base}: base top face at {np.round(centre[:2], 3)}, z = {base_top:.3f}")
    r = ex.pick_and_place(top, centre[:2], surface_z=base_top, grasp_source=grasp_source)
    env.rest(settle)

    m, d = env.model, env.data
    bt, bb, table = m.body(top).id, m.body(base).id, m.body("table").id
    touching = {frozenset((m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])) for c in d.contact[:d.ncon]}
    on_base = frozenset((bt, bb)) in touching and frozenset((bt, table)) not in touching
    tc, _, tq = env.object_bbox(top)
    bc, _, bq = env.object_bbox(base)
    res = StackResult(False, r, on_base, float(np.linalg.norm(tc[:2] - bc[:2])),
                      _tilt_deg(tq), _tilt_deg(bq), ex.log)
    res.success = bool(r.success and on_base and res.top_tilt < max_tilt and res.base_tilt < max_tilt)
    ex._say(f"stack {'OK' if res.success else 'FAILED'}: on base {on_base}, centre offset "
            f"{res.offset * 1000:.1f} mm, tilt top {res.top_tilt:.1f} / base {res.base_tilt:.1f} deg "
            f"after {settle:.0f} s")
    return res
