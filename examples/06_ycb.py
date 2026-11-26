"""Grasp benchmark on YCB objects: pick each object and put it on the grey plate.

Every object gets a fresh scene (6 YCB objects, scenes/configs/ycb_tabletop.json).

    python examples/06_ycb.py                          # ground-truth boxes and point clouds
    python examples/06_ycb.py --grasp pointcloud --ik dls
    mjpython examples/06_ycb.py --viewer --only sugar_box
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp import PickPlaceExecutor, make_env  # noqa: E402
from piperx_tamp.scenes.builder import ycb_tabletop  # noqa: E402

PLATE_XY, PLATE_TOP = [0.18, -0.30], 0.005

ap = argparse.ArgumentParser()
ap.add_argument("--grasp", nargs="+", choices=["geometric", "pointcloud"],
                default=["geometric", "pointcloud"])
ap.add_argument("--ik", choices=["mink", "dls"], default="dls")
ap.add_argument("--only", nargs="*", help="object names to test")
ap.add_argument("--viewer", action="store_true")
ap.add_argument("--quiet", action="store_true")
args = ap.parse_args()

objects = args.only or [o.name for o in ycb_tabletop().objects
                         if o.type_name not in ("table", "place_plate")]
rows = []
for source in args.grasp:
    for name in objects:
        env = make_env(ycb_tabletop(), ik=args.ik)
        if args.viewer:
            env.launch_viewer()
        env.rest(0.5)
        ex = PickPlaceExecutor(env, verbose=not args.quiet)
        print(f"\n=== {name} ({source}) ===")
        t = time.perf_counter()
        r = ex.pick_and_place(name, PLATE_XY, surface_z=PLATE_TOP, grasp_source=source)
        rows.append((source, name, r, time.perf_counter() - t))
        env.close()

print("\nfriction-only carrying, grip force S=2, acceleration-limited transport")
print(f"{'source':10s} {'object':16s} {'result':6s} {'stage':10s} {'grasp':8s} {'force':>6s} {'m_FT':>6s} "
      f"{'a_lim':>5s} {'a_peak':>6s} {'slip':>6s} {'rot':>5s} {'error':>7s} {'time':>5s}")
for source, name, r, dt in rows:
    g = r.grasp.grasp_type.value if r.grasp else "-"
    f = lambda x, fmt: format(x, fmt) if x is not None else "-"
    print(f"{source:10s} {name:16s} {'OK' if r.success else 'FAIL':6s} {r.stage:10s} {g:8s} "
          f"{f(r.grip_force, '5.1f'):>5s}N {f(r.measured_mass, '.3f'):>6s} {f(r.carry_accel, '.2f'):>5s} "
          f"{f(r.peak_accel, '.2f'):>6s} {f(None if r.max_slip is None else r.max_slip * 1000, '4.1f'):>4s}mm "
          f"{f(r.max_rotation, '4.1f'):>4s}° {f(None if r.place_error is None else r.place_error * 1000, '5.1f'):>5s}mm "
          f"{dt:4.1f}s")
ok = sum(r.success for _, _, r, _ in rows)
print(f"\n{ok}/{len(rows)} succeeded")
