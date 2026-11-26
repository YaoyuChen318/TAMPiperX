"""Physics sanity check: pick the tennis ball, lift it, let go in mid-air, watch it fall and roll.

    python examples/08_ball_drop_test.py                        # static release from 20 cm
    python examples/08_ball_drop_test.py --speed 0.2            # release while moving at 0.2 m/s
    python examples/08_ball_drop_test.py --height 0.25 --speed 0.15
    mjpython examples/08_ball_drop_test.py --viewer --speed 0.2 # watch it (real time)
    python examples/08_ball_drop_test.py --speed 0.2 --params tampanda   # TAMPanda's ball.xml values

Compares the simulation with physics:
  * free fall:  t = sqrt(2 h / g), impact speed sqrt(2 g h)
  * bounce:     a real tennis ball rebounds 135-147 cm from 254 cm (ITF), i.e. a
                coefficient of restitution e = sqrt(rebound / drop) ~ 0.73-0.76
  * rolling:    after landing with horizontal speed the ball first slides, then
                rolls without slipping (|w| * r = |v|), then slows down by
                rolling resistance until it stops
Writes a plot (height, speed, w*r over time) to --plot.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp import PickPlaceExecutor, make_env  # noqa: E402
from piperx_tamp.planners import linear_path  # noqa: E402
from piperx_tamp.planners.path_utils import tcp_limited_trajectory  # noqa: E402
from piperx_tamp.scenes import physics  # noqa: E402
from piperx_tamp.scenes.builder import TabletopSceneBuilder  # noqa: E402
from piperx_tamp.tasks.pick_place import DESCENT, RETREAT  # noqa: E402

G = 9.81
R = physics.TENNIS_BALL_RADIUS

ap = argparse.ArgumentParser()
ap.add_argument("--height", type=float, default=0.20, help="ball bottom above the table at release [m]")
ap.add_argument("--speed", type=float, default=0.0, help="horizontal TCP speed at release [m/s]")
ap.add_argument("--params", choices=["physical", "tampanda"], default="physical",
                help="ball contact/inertia: measured-value based (default) or TAMPanda's ball.xml")
ap.add_argument("--viewer", action="store_true")
ap.add_argument("--plot", default=str(Path(__file__).parent / "output" / "ball_drop.png"))
args = ap.parse_args()

b = TabletopSceneBuilder()
b.add_object("tennis_ball", [0.30, 0.12])          # templates/objects/tennis_ball.xml, on the table
env = make_env(b, ik="dls")
m, d = env.model, env.data
ball = m.body("tennis_ball").id
if args.params == "tampanda":
    # TAMPanda scenes/templates/objects/ball.xml: friction="4.0 1.0 0.1",
    # solref="0.01 1", solimp="0.999 0.999 0.001", diaginertia 6e-5 (r = 2.5 cm, 60 g);
    # inertia scaled to this ball's size and mass (same ratio to the solid-sphere value)
    g = m.geom("tennis_ball_geom").id
    m.geom_friction[g] = [4.0, 1.0, 0.1]
    m.geom_solref[g] = [0.01, 1.0]
    m.geom_solimp[g, :3] = [0.999, 0.999, 0.001]
    m.body_inertia[ball] = 6e-5 / 1.5e-5 * 0.4 * m.body_mass[ball] * R ** 2
    m.pair_solref[:] = [0.01, 1.0]
    m.pair_solimp[:, :3] = [0.999, 0.999, 0.001]
    m.pair_friction[:] = [4.0, 4.0, 1.0, 0.1, 0.1]
    print("using TAMPanda's ball parameters")
if args.viewer:
    env.launch_viewer()
env.rest(0.5)

# ---- pick the ball and lift it to the release height ---------------------------------------
ex = PickPlaceExecutor(env, verbose=False)
cands, _ = ex.candidates("tennis_ball")
c = cands[0]
env.gripper.open(min(0.1, c.width + 0.03))
ex.move_to_q(c.q_approach)
env.add_collision_exception("tennis_ball")
ex.move_linear(c.grasp_pos, c.quat, DESCENT)
env.gripper.grasp(3.0)
env.gripper.wait()
env.attach("tennis_ball")                      # bookkeeping only: no kinematic attachment
# a vertical gripper cannot go very high here (wrist-pitch limit of joint 4):
# lower the release height in 1 cm steps until the straight lift is reachable
for h in np.arange(args.height, 0.03, -0.01):
    lift = c.grasp_pos + np.array([0, 0, h + R - d.xpos[ball][2]])
    if ex.move_linear(lift, c.quat, RETREAT):
        break
else:
    sys.exit("could not lift the ball")
if h < args.height - 1e-6:
    print(f"note: {args.height * 100:.0f} cm is out of reach for a vertical gripper here; using {h * 100:.0f} cm")
env.remove_collision_exception("tennis_ball")
env.rest(0.5)
print(f"holding the ball, bottom {d.xpos[ball][2] - R:.3f} m above the table, "
      f"pads {np.round(env.sensors.touch.read(), 1)} N, kinematic attachment: {env.kinematic_attach}")

# ---- release ---------------------------------------------------------------------------------
released = {"t": None}


def let_go():
    env.detach()
    env.gripper.open()
    released["t"] = d.time


if args.speed > 0:
    # move 25 cm sideways at constant speed and open the fingers in the middle
    p, q = env.tcp_pose()
    for dist in (0.25, 0.20, 0.15, 0.10):
        path = linear_path(env, env.controller.target, p + np.array([0.0, -dist, 0.0]), q)
        if path is not None:
            break
    else:
        sys.exit("no straight sideways move available at this height")
    traj, _ = tcp_limited_trajectory([path], lambda x: env.ik.fk(x)[0], m.opt.timestep,
                                     v_max=args.speed, a_max=1.0, j_max=10.0, qd_max=2.0, qdd_max=4.0)
    n_open = len(traj) // 2
    env.controller.follow_trajectory(traj)
    for k in range(len(traj)):
        if k == n_open:
            v_tcp = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, env.tcp_site, v_tcp, 0)
            print(f"opening while the TCP moves at {np.linalg.norm(v_tcp[3:]):.3f} m/s")
            let_go()
            break
        env.step()
else:
    let_go()

# ---- record the ball ------------------------------------------------------------------------------
rec = []
for _ in range(int(3.0 / m.opt.timestep)):
    env.step()
    v = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, ball, v, 0)   # (ang, lin), world
    on_table = any(ball in (m.geom_bodyid[cn.geom1], m.geom_bodyid[cn.geom2])
                   and m.body("table").id in (m.geom_bodyid[cn.geom1], m.geom_bodyid[cn.geom2])
                   for cn in d.contact[:d.ncon])
    rec.append((d.time - released["t"], d.xpos[ball].copy(), v[3:].copy(), v[:3].copy(), on_table))
t = np.array([r[0] for r in rec])
P = np.array([r[1] for r in rec])
V = np.array([r[2] for r in rec])
W = np.array([r[3] for r in rec])
touch = np.array([r[4] for r in rec])

# ---- analysis ------------------------------------------------------------------------------------
h0 = P[0, 2] - R                                    # drop height of the ball bottom
i_hit = int(np.argmax(touch))
t_fall, v_imp = t[i_hit], abs(V[max(i_hit - 1, 0), 2])
after = slice(i_hit, None)
bounce_rise = max(0.0, (P[after, 2] - R).max())
e_sim = np.sqrt(bounce_rise / h0) if h0 > 0 else 0.0
vh = np.linalg.norm(V[:, :2], axis=1)
wr = np.linalg.norm(W[:, :2], axis=1) * R           # rolling speed |w_horizontal| * r
moving = vh > 0.005
i_stop = (i_hit + int(np.argmax(~moving[i_hit:]))) if np.any(~moving[i_hit:]) else len(t) - 1
roll_dist = np.linalg.norm(P[i_stop, :2] - P[i_hit, :2])
rolling = (np.abs(vh - wr) < 0.1 * np.maximum(vh, 1e-6)) & moving & touch
i_roll = (i_hit + int(np.argmax(rolling[i_hit:]))) if np.any(rolling[i_hit:]) else None

print(f"\n{'quantity':38s} {'simulation':>14s} {'expected':>22s}")
print(f"{'drop height of the ball bottom':38s} {h0 * 100:12.1f}cm")
print(f"{'fall time':38s} {t_fall * 1000:12.0f}ms {np.sqrt(2 * h0 / G) * 1000:18.0f} ms (sqrt(2h/g))")
print(f"{'impact speed':38s} {v_imp:11.2f}m/s {np.sqrt(2 * G * h0):17.2f} m/s (sqrt(2gh))")
print(f"{'first bounce height':38s} {bounce_rise * 100:12.1f}cm {0.73 ** 2 * h0 * 100:9.1f}-{0.76 ** 2 * h0 * 100:.1f} cm (real ball)")
print(f"{'coefficient of restitution':38s} {e_sim:14.2f} {'0.73-0.76 (ITF)':>22s}")
print(f"{'horizontal speed at landing':38s} {vh[i_hit]:11.3f}m/s {'= TCP speed at release':>22s}")
if i_roll is not None:
    print(f"{'pure rolling (|w| r = |v|) reached after':38s} {(t[i_roll] - t[i_hit]) * 1000:12.0f}ms "
          f"{'slide then roll':>22s}")
else:
    print(f"{'pure rolling':38s} {'not reached':>14s}")
print(f"{'rolled before stopping':38s} {roll_dist * 100:12.1f}cm")
print(f"{'stopped after landing':38s} {(t[i_stop] - t[i_hit]):13.2f}s")
print(f"{'final position (xy)':38s} {str(np.round(P[-1, :2], 3)):>14s}")

Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
ax[0].plot(t, (P[:, 2] - R) * 100)
ax[0].set_ylabel("ball bottom [cm]")
ax[1].plot(t, vh, label="|v| horizontal")
ax[1].plot(t, wr, "--", label="|w| r (rolling speed)")
ax[1].set_ylabel("speed [m/s]")
ax[1].legend()
ax[2].plot(t, V[:, 2])
ax[2].set_ylabel("vertical speed [m/s]")
ax[2].set_xlabel("time after release [s]")
for a in ax:
    a.axvline(t[i_hit], color="grey", lw=0.8)
fig.suptitle(f"tennis ball released at {h0 * 100:.0f} cm, TCP speed {args.speed} m/s")
fig.tight_layout()
fig.savefig(args.plot, dpi=110)
print(f"\nplot written to {args.plot}")
while env.viewer is not None:
    env.step()
