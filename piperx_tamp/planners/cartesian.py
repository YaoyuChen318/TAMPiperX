"""Straight-line TCP motion: interpolate the pose, solve IK at each step seeded by the previous one."""

from typing import List, Optional

import numpy as np


def _slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = np.dot(q0, q1)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(dot)
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)


def linear_path(env, q_start: np.ndarray, pos_goal, quat_goal=None, step: float = 0.01,
                max_joint_jump: float = 0.25, check_collisions: bool = True
                ) -> Optional[List[np.ndarray]]:
    """Joint path that moves the TCP on a straight line from FK(q_start) to pos_goal.

    Orientation is slerped to ``quat_goal`` (default: keep the start orientation).
    Returns None if IK fails, the arm would jump (branch switch) or collide.
    """
    p0, quat0 = env.ik.fk(q_start)
    quat_goal = quat0 if quat_goal is None else np.asarray(quat_goal, float)
    pos_goal = np.asarray(pos_goal, float)
    n = max(1, int(np.ceil(np.linalg.norm(pos_goal - p0) / step)))
    path, q = [q_start.copy()], q_start.copy()
    for k in range(1, n + 1):
        t = k / n
        q_new = env.ik.solve(p0 + t * (pos_goal - p0), _slerp(quat0, quat_goal, t), seed=q)
        if q_new is None or np.max(np.abs(q_new - q)) > max_joint_jump:
            return None
        if check_collisions and not env.is_edge_collision_free(q, q_new):
            return None
        path.append(q_new)
        q = q_new
    return path

