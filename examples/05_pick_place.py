"""Pick every block and put it on the grey plate.

    python examples/05_pick_place.py                       # ground-truth grasps, headless
    python examples/05_pick_place.py --grasp pointcloud    # grasps from the camera point clouds
    mjpython examples/05_pick_place.py --viewer --ik dls
    python examples/05_pick_place.py --grasp graspgen --graspgen-host <gpu-host>

GraspGen needs a running server (NVlabs/GraspGen, Franka weights) on a CUDA machine.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp import GraspGenPlanner, PickPlaceExecutor, make_env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--grasp", choices=["geometric", "pointcloud", "graspgen"], default="geometric")
ap.add_argument("--ik", choices=["mink", "dls"], default="mink")
ap.add_argument("--viewer", action="store_true")
ap.add_argument("--graspgen-host", default="localhost")
ap.add_argument("--graspgen-port", type=int, default=5556)
args = ap.parse_args()

env = make_env(ik=args.ik)
graspgen = None
if args.grasp == "graspgen":
    graspgen = GraspGenPlanner(host=args.graspgen_host, port=args.graspgen_port)
    print("GraspGen server:", graspgen.check_server())
if args.viewer:
    env.launch_viewer()
env.rest(0.5)

ex = PickPlaceExecutor(env, graspgen=graspgen)
plate_xy, plate_top = [0.18, -0.28], 0.005
results = []
# green on the plate, red stacked on green, blue next to the plate on the table
r = ex.pick_and_place("green_block", plate_xy, surface_z=plate_top, grasp_source=args.grasp)
results.append(("green_block", r))
top = env.object_pose("green_block")[0][2] + env.object_half_size("green_block")[2] if r.success else plate_top
results.append(("red_block", ex.pick_and_place("red_block", plate_xy, surface_z=top,
                                                grasp_source=args.grasp)))
results.append(("blue_box", ex.pick_and_place("blue_box", [0.30, -0.22], surface_z=0.0,
                                               grasp_source=args.grasp)))

print("\nsummary")
for name, r in results:
    err = "" if r.place_error is None else f", error {r.place_error * 1000:.1f} mm"
    print(f"  {name:12s} {'OK ' if r.success else 'FAIL'} ({r.stage}{err})")
while env.viewer is not None:
    env.step()
