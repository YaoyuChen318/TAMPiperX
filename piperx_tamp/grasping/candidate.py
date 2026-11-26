"""Grasp candidate representation and reachability filtering.

All poses are TCP-site poses in the world frame (TCP frame: +Z approach,
+Y finger closing axis, see robot/piperx_spec.py).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np

from piperx_tamp.ik import mat_to_quat, quat_to_mat


class GraspType(Enum):
    TOP_DOWN = "top_down"     # approach from above (optionally tilted)
    SIDE = "side"             # horizontal approach along the base->object direction
    SIX_DOF = "six_dof"       # arbitrary pose (GraspGen)


@dataclass
class GraspCandidate:
    grasp_type: GraspType
    quat: np.ndarray            # TCP orientation (w, x, y, z)
    grasp_pos: np.ndarray       # TCP at the grasp
    approach_pos: np.ndarray    # TCP pre-grasp, backed off along -approach
    lift_pos: np.ndarray        # TCP after lifting
    width: float                # object width between the fingers [m]
    score: float = 0.0
    pendulum_arm: float = 0.0   # distance centre of mass -> finger axis [m]
    q_grasp: Optional[np.ndarray] = field(default=None, repr=False)
    q_approach: Optional[np.ndarray] = field(default=None, repr=False)


def frame_to_quat(x_axis, y_axis, z_axis) -> np.ndarray:
    return mat_to_quat(np.column_stack([x_axis, y_axis, z_axis]))


def make_candidate(gtype: GraspType, R: np.ndarray, grasp_pos: np.ndarray, width: float,
                   approach_dist: float, lift_height: float, score: float = 0.0) -> GraspCandidate:
    return GraspCandidate(
        grasp_type=gtype, quat=mat_to_quat(R), grasp_pos=grasp_pos,
        approach_pos=grasp_pos - R[:, 2] * approach_dist,
        lift_pos=grasp_pos + np.array([0.0, 0.0, lift_height]),
        width=width, score=score)


def filter_reachable(candidates: List[GraspCandidate], env, max_candidates: Optional[int] = None,
                     check_collisions: bool = True, ignore=(),
                     approach_dists=(0.10, 0.06, 0.04, 0.025)) -> List[GraspCandidate]:
    """Keep candidates whose approach and grasp poses have IK solutions.

    The grasp config is checked with ``ignore`` (usually the target object) as a
    collision exception, the approach config without.  If the pre-grasp pose
    is out of reach the approach distance is shortened (far / tall objects).
    The IK solutions are stored on the candidate.
    """
    out = []
    for c in candidates:
        q_g = env.ik.solve_multi(c.grasp_pos, c.quat, max_solutions=2)
        if check_collisions:
            env.add_collision_exception(*ignore)
            q_g = [q for q in q_g if env.is_collision_free(q)]
            env.remove_collision_exception(*ignore)
        if not q_g:
            continue
        z = quat_to_mat(c.quat)[:, 2]
        for d in approach_dists:
            approach = c.grasp_pos - z * d
            q_a = env.ik.solve_multi(approach, c.quat, seeds=env.ik.default_seeds(q_g[0]), max_solutions=2)
            q_a = [q for q in q_a if not check_collisions or env.is_collision_free(q)]
            if q_a:
                c.approach_pos, c.q_approach, c.q_grasp = approach, q_a[0], q_g[0]
                out.append(c)
                break
        if max_candidates is not None and len(out) >= max_candidates:
            break
    return out
