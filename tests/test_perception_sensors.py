import numpy as np

from piperx_tamp.grasping import fit_obb
from piperx_tamp.perception import ObjectPerception
from piperx_tamp.robot import piperx_spec as spec
from piperx_tamp.tasks import PickPlaceExecutor


def test_box_fit_from_cameras(env):
    env.reset(spec.OBSERVE_Q)
    env.rest(0.2)
    clouds = ObjectPerception(env).object_clouds()
    for name in env.object_names():
        centre, half, _ = fit_obb(clouds[name], table_z=0.0)
        pos, _ = env.object_pose(name)
        assert np.linalg.norm(centre - pos) < 3e-3
        assert abs(half[2] - env.object_half_size(name)[2]) < 3e-3
        # horizontal extents may come out swapped
        assert np.allclose(sorted(half[:2]), sorted(env.object_half_size(name)[:2]), atol=3e-3)


def test_sensors_while_lifting(env):
    ex = PickPlaceExecutor(env, verbose=False)
    cands, _ = ex.candidates("green_block")
    c = cands[0]
    env.gripper.open(0.07)
    assert ex.move_to_q(c.q_approach)
    assert env.sensors.touch.read() == (0.0, 0.0)
    env.gripper.set_width(0.04)                  # tare free, fingers at the block width
    env.gripper.wait()
    env.rest(0.2)
    env.sensors.wrist_ft.tare()
    env.gripper.open(0.07)
    env.gripper.wait()

    env.add_collision_exception("green_block")
    assert ex.move_linear(c.grasp_pos, c.quat)
    env.gripper.grasp(3.0)                       # force control: 3 N per finger
    env.gripper.wait()
    env.rest(0.3)
    assert env.gripper.is_holding()
    left, right = env.sensors.touch.read()
    assert abs(left - 3.0) < 0.5 and abs(right - 3.0) < 0.5

    # lift on friction alone: the F/T sensor sees the 50 g block
    env.attach("green_block")
    assert ex.move_linear(c.approach_pos, c.quat)
    env.rest(0.5)
    assert env.object_pose("green_block")[0][2] > 0.08
    fz = env.sensors.wrist_ft.read(world_frame=True)[2]
    assert abs(fz - 0.05 * 9.81) < 0.05
