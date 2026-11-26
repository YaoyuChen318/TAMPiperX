import numpy as np
import pytest

from piperx_tamp.planners import RRTConnect, RRTStar, RobustPlanner, linear_path, time_parameterize
from piperx_tamp.robot import piperx_spec as spec

DOWN = np.array([0.0, 0.0, 1.0, 0.0])


def _start_goal(env):
    qa = env.ik.solve_multi([0.25, -0.15, 0.10], DOWN)[0]
    qb = env.ik.solve_multi([0.25, 0.15, 0.10], DOWN)[0]
    return qa, qb


def _valid(env, path, start, goal):
    assert np.allclose(path[0], start) and np.allclose(path[-1], goal)
    assert all(env.is_edge_collision_free(a, b) for a, b in zip(path[:-1], path[1:]))


@pytest.mark.parametrize("planner_cls", [RRTStar, RRTConnect])
def test_rrt_around_wall(wall_env, planner_cls):
    qa, qb = _start_goal(wall_env)
    assert not wall_env.is_edge_collision_free(qa, qb)
    path = planner_cls(wall_env, rng=np.random.default_rng(0)).plan(qa, qb)
    assert path is not None
    _valid(wall_env, path, qa, qb)


def test_robust_planner(wall_env):
    qa, qb = _start_goal(wall_env)
    p = RobustPlanner(wall_env)
    path = p.plan(qa, qb)
    assert path is not None and p.last_method != "direct"
    _valid(wall_env, path, qa, qb)


def test_goal_in_collision(wall_env):
    q = wall_env.ik.solve_multi([0.25, 0.0, 0.12], DOWN)
    assert all(not wall_env.is_collision_free(x) for x in q)


def test_linear_path_is_straight(env):
    q0 = spec.READY_Q
    p0, quat = env.ik.fk(q0)
    goal = p0 + np.array([0.0, 0.05, -0.08])
    path = linear_path(env, q0, goal, quat)
    assert path is not None
    for q in path:
        p, _ = env.ik.fk(q)
        t = np.dot(p - p0, goal - p0) / np.dot(goal - p0, goal - p0)
        assert np.linalg.norm(p - (p0 + t * (goal - p0))) < 2e-3


def test_time_parameterize_limits():
    path = [np.zeros(6), np.full(6, 0.5), np.array([1.0, 0, 0, 0, 0, 0])]
    dt, vmax = 0.002, 1.0
    traj = np.array(time_parameterize(path, dt, max_vel=vmax, max_acc=2.0))
    np.testing.assert_allclose(traj[-1], path[-1])
    assert np.max(np.abs(np.diff(traj, axis=0))) / dt <= vmax * 1.01
