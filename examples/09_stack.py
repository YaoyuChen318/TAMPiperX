"""Stack one YCB object on another, e.g. the mug on the tomato soup can.

    python examples/09_stack.py                                   # mug on tomato_soup_can
    python examples/09_stack.py --grasp pointcloud                # base located by the cameras
    python examples/09_stack.py --top gelatin_box --base potted_meat_can
    mjpython examples/09_stack.py --viewer

The top object is placed centred on the base's upper face; after 3 s the stack
is checked (top rests on the base, not on the table; both upright).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp import PickPlaceExecutor, make_env  # noqa: E402
from piperx_tamp.scenes.builder import ycb_tabletop  # noqa: E402
from piperx_tamp.tasks import stack  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--top", default="mug")
ap.add_argument("--base", default="tomato_soup_can")
ap.add_argument("--grasp", choices=["geometric", "pointcloud"], default="geometric")
ap.add_argument("--ik", choices=["mink", "dls"], default="mink")
ap.add_argument("--viewer", action="store_true")
args = ap.parse_args()

env = make_env(ycb_tabletop(), ik=args.ik)
if args.viewer:
    env.launch_viewer()
env.rest(0.5)
res = stack(PickPlaceExecutor(env), args.top, args.base, grasp_source=args.grasp)
print(f"\n{args.top} on {args.base}: {'OK' if res.success else 'FAILED'} "
      f"(centre offset {res.offset * 1000:.1f} mm, tilt {res.top_tilt:.1f} deg)")
while env.viewer is not None:
    env.step()
