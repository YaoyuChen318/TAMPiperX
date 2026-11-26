import numpy as np
import pytest

from piperx_tamp.ik import make_ik
from piperx_tamp.robot import piperx_spec as spec


@pytest.mark.parametrize("name", ["mink", "dls"])
def test_round_trip(name):
    """FK of random configurations -> IK -> same TCP pose."""
    ik = make_ik(name)
    rng = np.random.default_rng(1)
    solved = 0
    for _ in range(15):
        q = rng.uniform(ik.lower * 0.8, ik.upper * 0.8)
        pos, quat = ik.fk(q)
        sols = ik.solve_multi(pos, quat)
        if sols:
            solved += 1
            dp, dr = ik.pose_error(sols[0], pos, quat)
            assert dp < 2e-3 and dr < 1e-2
            assert np.all(sols[0] >= ik.lower) and np.all(sols[0] <= ik.upper)
    assert solved >= 12


@pytest.mark.parametrize("name", ["mink", "dls"])
def test_unreachable(name):
    ik = make_ik(name)
    assert ik.solve_multi([1.5, 0.0, 0.2], [0, 0, 1, 0]) == []


def test_ready_pose():
    ik = make_ik("dls")
    pos, quat = ik.fk(spec.READY_Q)
    np.testing.assert_allclose(pos, [0.30, 0.0, 0.15], atol=2e-3)
    R = np.zeros(9)
    import mujoco
    mujoco.mju_quat2Mat(R, quat)
    np.testing.assert_allclose(R.reshape(3, 3)[:, 2], [0, 0, -1], atol=1e-3)
