"""Plan around a wall with RRT*, RRT-Connect and the robust cascade, then execute.

    python examples/03_rrt.py
    mjpython examples/03_rrt.py --viewer
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp import RRTConnect, RRTStar, RobustPlanner, TabletopSceneBuilder, make_env  # noqa: E402
from piperx_tamp.planners import path_length  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--viewer", action="store_true")
args = ap.parse_args()

b = TabletopSceneBuilder()
b.add_box("wall", [0.12, 0.01, 0.12], [0.25, 0.0, 0.12], mass=5.0, rgba=[0.7, 0.7, 0.7, 1])
env = make_env(b)
down = np.array([0.0, 0.0, 1.0, 0.0])
qa = env.ik.solve_multi([0.25, -0.15, 0.10], down)[0]
qb = env.ik.solve_multi([0.25, 0.15, 0.10], down)[0]

for planner in (RRTStar(env), RRTConnect(env)):
    t = time.perf_counter()
    path = planner.plan(qa, qb)
    print(f"{type(planner).__name__:10s}: {len(path)} nodes, length {path_length(path):.2f} rad, "
          f"{(time.perf_counter() - t) * 1e3:.0f} ms")

robust = RobustPlanner(env, verbose=True)
path = robust.plan(qa, qb)
print(f"robust ({robust.last_method}): {len(path)} nodes after smoothing")

if args.viewer:
    env.launch_viewer()
env.reset(qa)
for _ in range(3 if args.viewer else 1):
    env.execute(path)
    env.execute(path[::-1])
print("done")
