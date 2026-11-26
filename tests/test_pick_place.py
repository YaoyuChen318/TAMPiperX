import numpy as np
import pytest

from piperx_tamp.grasping import GraspGenPlanner
from piperx_tamp.grasping.graspgen import _RZ_NEG90, _RZ_POS90, FRANKA_CONTACT_DEPTH
from piperx_tamp.ik import quat_to_mat
from piperx_tamp.robot import piperx_spec as spec
from piperx_tamp.tasks import PickPlaceExecutor

PLATE_XY, PLATE_TOP = [0.18, -0.28], 0.005


@pytest.mark.parametrize("source", ["geometric", "pointcloud"])
def test_pick_and_place(env, source):
    ex = PickPlaceExecutor(env, verbose=False)
    r = ex.pick_and_place("green_block", PLATE_XY, surface_z=PLATE_TOP, grasp_source=source)
    assert r.success, r.log
    assert r.place_error < 5e-3


def _franka_top_down(centre, yaw):
    """GraspGen-style Franka grasp: fingers along hand X, pad centre at the object centre."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = centre - z * FRANKA_CONTACT_DEPTH
    return T


class FakeGraspGen:
    """Stands in for the GPU server: top-down grasps on the object's faces.

    Like a trained model, it proposes fingers aligned with the object's faces
    (yaw from a box fit of the cloud), not across its edges: with friction-only
    carrying, an edge grasp on a cube does not hold.
    """

    def metadata(self, timeout_ms=None):
        return {"gripper_name": "franka_panda"}

    def infer(self, points, **_):
        from piperx_tamp.grasping import fit_obb
        centre, _, quat = fit_obb(points, table_z=0.0)
        yaw = 2 * np.arctan2(quat[3], quat[0])
        centre[2] = points[:, 2].max() - 0.012     # pads on the upper part, tips clear the table
        yaws = [yaw + k * np.pi / 2 for k in range(4)]
        grasps = np.array([_franka_top_down(centre, y) for y in yaws])
        return grasps, np.linspace(0.9, 0.6, len(grasps))


def test_graspgen_frame_mapping():
    planner = GraspGenPlanner(client=FakeGraspGen(), table_z=None)
    centre = np.array([0.3, 0.0, 0.02])
    T = _franka_top_down(centre, 0.0)
    for Rz in (_RZ_POS90, _RZ_NEG90):
        c = planner.to_piperx(T, Rz, 1.0)
        R = quat_to_mat(c.quat)
        # TCP sits CONTACT_OFFSET before the pad centre, fingers along the Franka finger axis (X)
        np.testing.assert_allclose(c.grasp_pos + R[:, 2] * spec.CONTACT_OFFSET, centre, atol=1e-9)
        assert abs(abs(R[:, 1] @ T[:3, 0]) - 1.0) < 1e-9
        np.testing.assert_allclose(R[:, 2], T[:3, 2], atol=1e-9)


def test_pick_and_place_graspgen(env):
    gg = GraspGenPlanner(client=FakeGraspGen())
    ex = PickPlaceExecutor(env, graspgen=gg, verbose=False)
    r = ex.pick_and_place("red_block", PLATE_XY, surface_z=PLATE_TOP, grasp_source="graspgen")
    assert r.success, r.log
    assert r.place_error < 5e-3


@pytest.mark.parametrize("name", ["tomato_soup_can", "sugar_box"])
def test_ycb_pick_and_place(name):
    from piperx_tamp.environments import make_env
    from piperx_tamp.scenes.builder import ycb_tabletop
    env = make_env(ycb_tabletop(), ik="dls")
    env.rest(0.5)
    r = PickPlaceExecutor(env, verbose=False).pick_and_place(
        name, [0.18, -0.30], surface_z=PLATE_TOP, grasp_source="pointcloud")
    assert r.success, r.log
    # tall YCB objects rest ~4 deg tilted (uneven CoACD bottoms), so allow 2 cm
    assert r.place_error < 0.02


def test_mug_tight_fit():
    """9.4 cm rim in a 10 cm gripper: graspable across the body, away from the handle."""
    from piperx_tamp.environments import make_env
    from piperx_tamp.scenes.builder import ycb_tabletop
    env = make_env(ycb_tabletop(), ik="dls")
    env.rest(0.5)
    r = PickPlaceExecutor(env, verbose=False).pick_and_place(
        "mug", [0.18, -0.30], surface_z=PLATE_TOP, grasp_source="geometric")
    assert r.success, r.log
    assert r.max_slip < 0.005


def test_tennis_ball_into_box():
    from piperx_tamp.environments import make_env
    from piperx_tamp.scenes import physics
    from piperx_tamp.scenes.builder import tennis_box_tabletop
    env = make_env(tennis_box_tabletop(), ik="dls")
    env.rest(0.5)
    centre, half, _ = env.object_bbox("paper_box")
    r = PickPlaceExecutor(env, verbose=False).pick_and_place(
        "tennis_ball", centre[:2], surface_z=physics.CARDBOARD_THICKNESS)
    assert r.success, r.log
    ball, _ = env.object_pose("tennis_ball")
    assert np.all(np.abs(ball[:2] - centre[:2]) < half[:2] - physics.CARDBOARD_THICKNESS)
    assert ball[2] < 0.05                                    # resting on the box floor
    assert np.linalg.norm(env.object_bbox("paper_box")[0][:2] - centre[:2]) < 0.005   # box not pushed


def test_stack_mug_on_can():
    from piperx_tamp.environments import make_env
    from piperx_tamp.scenes.builder import ycb_tabletop
    from piperx_tamp.tasks import stack
    env = make_env(ycb_tabletop(), ik="dls")
    env.rest(0.5)
    res = stack(PickPlaceExecutor(env, verbose=False), "mug", "tomato_soup_can")
    assert res.success, res.log
    assert res.offset < 0.01
