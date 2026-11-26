import numpy as np
import pytest

from piperx_tamp.controllers.grip_force import allowed_accel, plan_grip, required_force
from piperx_tamp.planners import linear_path
from piperx_tamp.planners.path_utils import tcp_limited_trajectory
from piperx_tamp.robot import piperx_spec as spec


def test_required_force_static_is_coulomb():
    # no acceleration, no arm: two friction contacts carry the weight
    assert required_force(0.5, 0.5, 0.0, 0.0) == pytest.approx(0.5 * 9.81 / (2 * 0.5))


def test_allowed_accel_inverts_required_force():
    m, mu, h, S = 0.6, 0.4, 0.07, 2.0
    a = allowed_accel(20.0, m, mu, h, S)
    assert S * required_force(m, mu, h, a) == pytest.approx(20.0, rel=1e-3)


def test_plan_grip_reduces_accel_when_force_is_short():
    # heavy, slippery, long pendulum arm: the rated force cannot afford 0.5 m/s^2
    p = plan_grip(1.0, 0.25, 0.1, safety=2.0, a_design=0.5)   # needs 43 N at 0.5 m/s^2
    assert p.accel < 0.5 and p.force <= 40.0 and p.feasible


def test_tcp_limits_hold(env):
    fk = lambda q: env.ik.fk(q)[0]
    q0 = spec.READY_Q
    p0, quat = env.ik.fk(q0)
    path = linear_path(env, q0, p0 + np.array([0.0, -0.12, -0.05]), quat)
    dt, v, a = 0.002, 0.2, 0.3
    traj, peaks = tcp_limited_trajectory([path], fk, dt, v_max=v, a_max=a, j_max=1.0)
    X = np.array([fk(q) for q in traj])
    V = np.diff(X, axis=0) / dt
    A = np.diff(V, axis=0) / dt
    assert np.linalg.norm(V, axis=1).max() <= v * 1.05
    assert np.linalg.norm(A, axis=1).max() <= a * 1.1
    assert env.execute_trajectory(traj)
