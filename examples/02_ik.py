"""Compare the two IK solvers on top-down poses over the table, then move to one of them.

    python examples/02_ik.py            # headless
    mjpython examples/02_ik.py --viewer
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp import make_env  # noqa: E402
from piperx_tamp.ik import make_ik  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--viewer", action="store_true")
args = ap.parse_args()

down = np.array([0.0, 0.0, 1.0, 0.0])
targets = [np.array([x, y, z]) for x in (0.25, 0.32, 0.40) for y in (-0.15, 0.0, 0.15) for z in (0.05, 0.12)]
for name in ("mink", "dls"):
    ik = make_ik(name)
    t = time.perf_counter()
    sols = [ik.solve_multi(p, down, max_solutions=1) for p in targets]
    dt = (time.perf_counter() - t) / len(targets)
    print(f"{name:4s}: {sum(map(bool, sols))}/{len(targets)} top-down poses reachable, {dt * 1e3:.1f} ms/pose")

env = make_env()
q = env.ik.solve_multi([0.32, 0.10, 0.08], down)[0]
print("joint solution:", np.round(q, 3))
if args.viewer:
    env.launch_viewer()
env.execute([q])
print("TCP reached:", np.round(env.tcp_pose()[0], 4))
while env.viewer is not None:
    env.step()
