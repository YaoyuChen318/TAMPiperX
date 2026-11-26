"""Action feasibility for the tabletop symbolic domain (ported from TAMPanda, MIT).

``check(action, state, cylinder_name, target_cell) -> (feasible, info)``

* **pick**: a grasp candidate exists whose approach and grasp poses have IK
  solutions, a collision-free path leads from the ready pose to the approach
  pose, the straight descent to the grasp and the straight lift with the
  object in hand are collision-free (TAMPanda: IK + RRT* for approach, grasp
  and transport).
* **put** (object held, target cell): the reverse of a pick at the target
  cell -- with the object standing in the cell, can it be reached and left
  there (approach path, straight descent, straight retreat)?  The cell must
  be empty.  (TAMPanda also plans the put with grasp candidates at the
  target position.)
* **drop**: feasible whenever something is held.

Unlike TAMPanda's checker, nothing is executed in the simulation: the checks
are kinematic (IK, collision checks, path planning), so they are fast and
deterministic, and the simulation state is restored afterwards.
"""

import time
from contextlib import contextmanager
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

from piperx_tamp.grasping import GeometricGraspPlanner, filter_reachable
from piperx_tamp.planners import RobustPlanner, linear_path
from piperx_tamp.robot import piperx_spec as spec
from piperx_tamp.symbolic.domains.tabletop.state_manager import StateManager


class ActionFeasibilityChecker:
    def __init__(self, env, state_manager: StateManager, planner: Optional[RobustPlanner] = None,
                 grasp_planner: Optional[GeometricGraspPlanner] = None, max_candidates: int = 4,
                 lift_heights=(0.12, 0.06, 0.03)):
        self._env = env
        self._sm = state_manager
        self._planner = planner or RobustPlanner(env, rrt_star_iters=300, rrt_connect_iters=1500)
        self._grasp_planner = grasp_planner or GeometricGraspPlanner(table_z=state_manager.grid.table_height)
        self.max_candidates = max_candidates
        self.lift_heights = lift_heights

    # ---- public ---------------------------------------------------------------------------------
    def check(self, action_name: str, state_dict: Dict, cylinder_name: Optional[str] = None,
              target_cell: Optional[str] = None) -> Tuple[bool, Dict]:
        if action_name == "pick":
            if cylinder_name is None:
                raise ValueError("cylinder_name is required for 'pick'")
            return self._check_pick(state_dict, cylinder_name)
        if action_name == "put":
            if cylinder_name is None or target_cell is None:
                raise ValueError("cylinder_name and target_cell are required for 'put'")
            return self._check_put(state_dict, cylinder_name, target_cell)
        if action_name == "drop":
            ok = state_dict.get("holding") is not None
            return ok, {"total_ms": 0.0, "reason": "ok" if ok else "not_holding"}
        raise ValueError(f"Unknown action '{action_name}'")

    def verify_reachability(self, test_cylinder: Optional[str] = None, verbose: bool = True) -> Dict[str, bool]:
        """Which cells are kinematically reachable (a grasp candidate with IK at approach and grasp)."""
        name = test_cylinder or self._sm.objects[0]
        out = {}
        with self._preserved():
            for cell in self._sm.grid.cells:
                self._sm.set_from_grounded_state({"cylinders": {name: [cell]}, "gripper_empty": True,
                                                  "holding": None})
                out[cell] = bool(self._candidates(name, 1))
        if verbose:
            print(f"{sum(out.values())}/{len(out)} cells reachable (test object {name})")
        return out

    # ---- internals ------------------------------------------------------------------------------------
    @contextmanager
    def _preserved(self):
        """Run checks on the live env and put everything back afterwards."""
        env, d, m = self._env, self._env.data, self._env.model
        saved = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.time, env.controller.target,
                 env._held, set(env._exceptions), m.body_gravcomp.copy(), self._sm.gripper_holding)
        try:
            yield
        finally:
            (qpos, qvel, ctrl, t, target, held, exc, grav, holding) = saved
            d.qpos[:], d.qvel[:], d.ctrl[:], d.time = qpos, qvel, ctrl, t
            m.body_gravcomp[:] = grav
            env._held, env._exceptions = held, exc
            self._sm.gripper_holding = holding
            env.controller.hold(target)
            d.ctrl[:] = ctrl
            mujoco.mj_forward(m, d)

    def _candidates(self, name: str, k: int):
        box = self._env.object_bbox(name)
        cands = self._grasp_planner.generate_candidates(*box)
        return filter_reachable(cands, self._env, k, ignore=(name,))

    def _reach_and_leave(self, name: str, timing: Dict, carry: bool) -> Tuple[bool, str, Optional[object]]:
        """Approach path from the ready pose, straight descent, straight lift/retreat."""
        env = self._env
        t0 = time.perf_counter()
        cands = self._candidates(name, self.max_candidates)
        timing["ik_ms"] = (time.perf_counter() - t0) * 1000
        if not cands:
            return False, "no_reachable_grasp", None
        reason = "rrt_approach_fail"
        for c in cands:
            t0 = time.perf_counter()
            path = self._planner.plan(spec.READY_Q, c.q_approach)
            timing["rrt_approach_ms"] = timing.get("rrt_approach_ms", 0) + (time.perf_counter() - t0) * 1000
            if path is None:
                continue
            env.add_collision_exception(name)
            try:
                descent = linear_path(env, c.q_approach, c.grasp_pos, c.quat)
                if descent is None:
                    reason = "descent_fail"
                    continue
                q_grasp = descent[-1]
                if carry:                                   # lift with the object in hand
                    env.data.qpos[env.arm_qadr] = q_grasp
                    mujoco.mj_forward(env.model, env.data)
                    env.attach(name)
                ok = any(linear_path(env, q_grasp, c.grasp_pos + np.array([0, 0, h]), c.quat) is not None
                         for h in self.lift_heights)
                if carry:
                    env.detach()
                if not ok:
                    reason = "lift_fail" if carry else "retreat_fail"
                    continue
                return True, "ok", c
            finally:
                env.remove_collision_exception(name)
        return False, reason, None

    def _check_pick(self, state: Dict, name: str) -> Tuple[bool, Dict]:
        t_total, timing = time.perf_counter(), {}
        if not state.get("gripper_empty", True) or name not in state.get("cylinders", {}):
            return False, {"total_ms": 0.0, "reason": "precondition"}
        with self._preserved():
            self._sm.set_from_grounded_state(state)
            ok, reason, cand = self._reach_and_leave(name, timing, carry=True)
        timing.update(total_ms=(time.perf_counter() - t_total) * 1000, reason=reason)
        if cand is not None:
            timing.update(grasp_pos=cand.grasp_pos, grasp_quat=cand.quat)
        return ok, timing

    def _check_put(self, state: Dict, name: str, cell: str) -> Tuple[bool, Dict]:
        t_total, timing = time.perf_counter(), {}
        occupied = {c for cs in state.get("cylinders", {}).values() for c in cs}
        if cell in occupied:
            return False, {"total_ms": 0.0, "reason": "cell_occupied"}
        target = {k: v for k, v in state.get("cylinders", {}).items() if k != name}
        target[name] = [cell]
        with self._preserved():
            self._sm.set_from_grounded_state({"cylinders": target, "gripper_empty": True, "holding": None})
            ok, reason, cand = self._reach_and_leave(name, timing, carry=False)
        timing.update(total_ms=(time.perf_counter() - t_total) * 1000, reason=reason)
        if cand is not None:
            timing.update(place_pos=cand.grasp_pos, place_quat=cand.quat)
        return ok, timing
