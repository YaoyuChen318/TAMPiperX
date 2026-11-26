"""Render all cameras, fuse segmented clouds, fit boxes and compare with ground truth.

Writes camera images and a point-cloud plot to --out (default: examples/output).

    python examples/04_pointcloud.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp import ObjectPerception, make_env, piperx_spec  # noqa: E402
from piperx_tamp.grasping import fit_obb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).parent / "output"))
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

env = make_env()
env.reset(piperx_spec.OBSERVE_Q)          # arm out of the fixed cameras' view
env.rest(0.3)
per = ObjectPerception(env)
for cam in env.sensors.cameras:
    per.camera.save_rgb(cam, str(out / f"{cam}.png"))

clouds = per.object_clouds()
for name, pts in clouds.items():
    centre, half, quat = fit_obb(pts, table_z=0.0)
    line = f"{name:12s} {len(pts):5d} pts  centre {np.round(centre, 3)}  half {np.round(half, 3)}"
    if name in env.object_names():
        pos, _ = env.object_pose(name)
        line += f"  centre error {np.linalg.norm(centre - pos) * 1000:.1f} mm"
    print(line)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(projection="3d")
for name, pts in clouds.items():
    ax.scatter(*pts.T, s=1, label=name)
ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
ax.legend(markerscale=8)
fig.savefig(out / "object_clouds.png", dpi=120)
print("images written to", out)
