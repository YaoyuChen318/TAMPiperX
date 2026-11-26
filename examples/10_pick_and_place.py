"""Pick an object in a scene and put it into a box or onto another object.

    mjpython examples/10_pick_and_place.py --object mustard_bottle --target paper_box --viewer
    mjpython examples/10_pick_and_place.py --object tennis_ball --target paper_box --viewer
    mjpython examples/10_pick_and_place.py --object red_block --target place_plate --viewer
    mjpython examples/10_pick_and_place.py --object mug --target tomato_soup_can --viewer
    python  examples/10_pick_and_place.py --object gelatin_box --target paper_box --grasp pointcloud

--config  scene in piperx_tamp/scenes/configs/ (default mixed_tabletop) or a JSON path
--target  an open box (e.g. the bin "paper_box"): the object goes in, onto its floor;
          anything else (plate, can, ...): the object goes on top of it
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp import PickPlaceExecutor  # noqa: E402
from piperx_tamp.scenes import load_config  # noqa: E402
from piperx_tamp.tasks import stack  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="mixed_tabletop")
ap.add_argument("--object", required=True, help="object to pick")
ap.add_argument("--target", required=True, help="open box to put it in, or object to put it on")
ap.add_argument("--grasp", choices=["geometric", "pointcloud"], default="geometric")
ap.add_argument("--ik", choices=["mink", "dls"], default="dls")
ap.add_argument("--viewer", action="store_true")
args = ap.parse_args()

env = load_config(args.config).build_env(ik=args.ik)
m = env.model
for name in (args.object, args.target):
    if name not in env.object_names() + env.support_bodies():
        sys.exit(f"'{name}' is not in the scene; objects: {env.object_names() + env.support_bodies()}")
if args.viewer:
    env.launch_viewer()
env.rest(0.5)
ex = PickPlaceExecutor(env)

floor = f"{args.target}_part0"           # open boxes (bin template / add_open_box) have a floor part
if floor in [m.geom(i).name for i in range(m.ngeom)]:
    g = m.geom(floor)
    centre, _, _ = env.object_bbox(args.target)
    floor_top = float(env.data.geom_xpos[g.id][2] + g.size[2])
    print(f"putting {args.object} into {args.target} (floor at z = {floor_top:.3f})")
    r = ex.pick_and_place(args.object, centre[:2], surface_z=floor_top, grasp_source=args.grasp)
    ok = r.success
    pos = env.object_bbox(args.object)[0]
    inside = np.all(np.abs(pos[:2] - env.object_bbox(args.target)[0][:2])
                    < env.object_bbox(args.target)[1][:2])
    print(f"\n{args.object} {'is INSIDE' if inside else 'is NOT inside'} {args.target}; "
          f"grip {r.grip_force} N, slip {(r.max_slip or 0) * 1000:.1f} mm ({r.stage})")
else:
    res = stack(ex, args.object, args.target, grasp_source=args.grasp)
    ok = res.success
    print(f"\n{args.object} on {args.target}: {'OK' if ok else 'FAILED'} "
          f"(centre offset {res.offset * 1000:.1f} mm, tilt {res.top_tilt:.1f} deg)")

if args.viewer:
    print("close the viewer window to quit")
while env.viewer is not None:
    env.step()
