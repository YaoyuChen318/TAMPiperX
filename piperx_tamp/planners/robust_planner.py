"""Planner cascade: direct edge -> RRT* -> RRT-Connect -> via READY, then shortcut smoothing.

``plan_to_pose`` turns a TCP pose into joint goals with multi-seed IK and
tries the goals nearest to the current configuration first.
"""

from typing import List, Optional

import numpy as np

from piperx_tamp.planners.path_utils import shortcut
from piperx_tamp.planners.rrt_connect import RRTConnect
from piperx_tamp.planners.rrt_star import RRTStar
from piperx_tamp.robot import piperx_spec as spec


class RobustPlanner:
    def __init__(self, env, rrt_star_iters: int = 1500, rrt_connect_iters: int = 3000,
                 smooth_iters: int = 80, seed: Optional[int] = 0, verbose: bool = False):
        self.env = env
        rng = np.random.default_rng(seed)
        self.rrt_star = RRTStar(env, max_iterations=rrt_star_iters, rng=rng)
        self.rrt_connect = RRTConnect(env, max_iterations=rrt_connect_iters, rng=rng)
        self.smooth_iters = smooth_iters
        self.rng = rng
        self.verbose = verbose
        self.last_method: Optional[str] = None

    def _log(self, *a):
        if self.verbose:
            print("[planner]", *a)

    def plan(self, start, goal) -> Optional[List[np.ndarray]]:
        env = self.env
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        if not env.is_collision_free(goal):
            self._log("goal in collision")
            return None
        if env.is_edge_collision_free(start, goal):
            self.last_method = "direct"
            return [start, goal]
        for name, planner in (("rrt_star", self.rrt_star), ("rrt_connect", self.rrt_connect)):
            path = planner.plan(start, goal)
            if path is not None:
                self.last_method = name
                self._log(name, len(path), "nodes")
                return shortcut(path, env.is_edge_collision_free, self.smooth_iters, self.rng)
        via = spec.READY_Q
        a = self.rrt_connect.plan(start, via)
        b = self.rrt_connect.plan(via, goal) if a is not None else None
        if a is not None and b is not None:
            self.last_method = "via_ready"
            return shortcut(a + b[1:], env.is_edge_collision_free, self.smooth_iters, self.rng)
        self.last_method = None
        self._log("all planners failed")
        return None

    def goals_for_pose(self, pos, quat, max_goals: int = 4) -> List[np.ndarray]:
        q_now = self.env.arm_q
        sols = self.env.ik.solve_multi(pos, quat, seeds=self.env.ik.default_seeds(q_now),
                                       max_solutions=max_goals)
        return [q for q in sols if self.env.is_collision_free(q)]

    def plan_to_pose(self, pos, quat, start=None) -> Optional[List[np.ndarray]]:
        start = self.env.arm_q if start is None else start
        for goal in self.goals_for_pose(pos, quat):
            path = self.plan(start, goal)
            if path is not None:
                return path
        self._log("no reachable collision-free goal for pose", np.round(pos, 3))
        return None
