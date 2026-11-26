"""Put a tennis ball into a 20 x 20 cm open cardboard box.

    python examples/07_tennis_ball_box.py                       # ground-truth poses
    python examples/07_tennis_ball_box.py --grasp pointcloud    # ball AND box located by the cameras
    mjpython examples/07_tennis_ball_box.py --viewer
    python examples/07_tennis_ball_box.py --box-height 0.15

Physical parameters (ITF ball, B-flute cardboard) are in piperx_tamp/scenes/physics.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp import ObjectPerception, PickPlaceExecutor, make_env, piperx_spec  # noqa: E402
from piperx_tamp.grasping import fit_obb  # noqa: E402
from piperx_tamp.scenes import physics  # noqa: E402
from piperx_tamp.scenes.builder import tennis_box_tabletop  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--grasp", choices=["geometric", "pointcloud"], default="geometric")
ap.add_argument("--ik", choices=["mink", "dls"], default="mink")
ap.add_argument("--box-height", type=float, default=0.10)
ap.add_argument("--viewer", action="store_true")
args = ap.parse_args()

env = make_env(tennis_box_tabletop(box_height=args.box_height), ik=args.ik)
if args.viewer:
    env.launch_viewer()
env.rest(0.5)

# where is the box?  centre of its footprint; the floor's top is one wall thickness up
if args.grasp == "pointcloud":
    env.execute([piperx_spec.OBSERVE_Q])
    env.rest(0.2)
    cloud = ObjectPerception(env).object_cloud("paper_box")
    centre, half, quat = fit_obb(cloud, table_z=0.0)
    box_xy, box_half = centre[:2], half[:2]
    print(f"box from the point cloud: centre {np.round(box_xy, 3)}, "
          f"size {np.round(2 * half * 100, 1)} cm")
else:
    centre, half, _ = env.object_bbox("paper_box")
    box_xy, box_half = centre[:2], half[:2]
floor_z = physics.CARDBOARD_THICKNESS          # box stands on the table (z = 0)

ex = PickPlaceExecutor(env)
r = ex.pick_and_place("tennis_ball", box_xy, surface_z=floor_z, grasp_source=args.grasp)

ball, _ = env.object_pose("tennis_ball")
box_now, _, _ = env.object_bbox("paper_box")
inner = box_half - physics.CARDBOARD_THICKNESS
inside = bool(np.all(np.abs(ball[:2] - box_now[:2]) < inner) and ball[2] < args.box_height)
moved = np.linalg.norm(box_now[:2] - box_xy) * 1000
print(f"\nball at {np.round(ball, 3)} -> {'INSIDE' if inside else 'NOT inside'} the box "
      f"(box moved {moved:.1f} mm); grip {r.grip_force} N, slip "
      f"{(r.max_slip or 0) * 1000:.1f} mm, peak TCP accel {r.peak_accel or 0:.2f} m/s2")
while env.viewer is not None:
    env.step()
