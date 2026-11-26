"""Grip-force model for a two-finger friction grasp.

Per-finger normal force N needed so that the object neither slides nor swings
about the finger axis (soft-finger contact, elliptic friction cone: sliding
and torsional friction share one budget, (f_t/mu)^2 + (tau/gamma)^2 <= N^2):

    N_req = (m/2) * sqrt( (|g + a| / mu)^2 + (h * a / gamma)^2 )

    m      object mass [kg]
    mu     pad/object sliding friction
    gamma  torsional friction [m] (scenes/physics.py)
    h      pendulum arm: distance from the centre of mass to the finger axis [m]
    a      design acceleration of the TCP [m/s^2]; the vertical part adds to g
           (worst case), the horizontal part acts on the arm h

    N_cmd = clamp(S * N_req, N_min, F_rated)

S = 2 follows common gripper sizing practice for friction grips in normal
transport (KTU / IAI / Firgelli guidelines; Parker suggests up to 4).
``allowed_accel`` inverts the model: the largest design acceleration a grip
force can sustain with safety factor S.
"""

from dataclasses import dataclass

import numpy as np

from piperx_tamp.scenes import physics

G = 9.81


def required_force(mass: float, mu: float, arm: float, accel: float,
                   gamma: float = physics.TORSIONAL_FRICTION) -> float:
    """Per-finger normal force [N] that just holds the object at TCP acceleration ``accel``."""
    return 0.5 * mass * float(np.hypot((G + accel) / mu, arm * accel / gamma))


def allowed_accel(force: float, mass: float, mu: float, arm: float, safety: float,
                  gamma: float = physics.TORSIONAL_FRICTION, a_cap: float = 10.0) -> float:
    """Largest acceleration [m/s^2] with ``safety * required_force(a) <= force`` (0 if none)."""
    if safety * required_force(mass, mu, arm, 0.0, gamma) > force:
        return 0.0
    lo, hi = 0.0, a_cap
    if safety * required_force(mass, mu, arm, hi, gamma) <= force:
        return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if safety * required_force(mass, mu, arm, mid, gamma) <= force:
            lo = mid
        else:
            hi = mid
    return lo


@dataclass
class GripPlan:
    force: float          # commanded clamping force per finger [N]
    accel: float          # TCP acceleration limit while carrying [m/s^2]
    required: float       # N_req at that acceleration [N]
    feasible: bool        # False if even a_min needs more than the rated force


# Floor on the grip force.  Light objects need little force by the model, but
# with 2 N per finger a 50 g block slid ~15 mm out of the fingers in 2 of 6
# simulated transports (0 of 6 at 3 N); a real gripper also has a minimum
# usable force.  Objects heavier than ~0.1 kg are above the floor anyway.
F_MIN = 3.0


def plan_grip(mass: float, mu: float, arm: float, safety: float = 2.0, a_design: float = 0.5,
              a_min: float = 0.1, f_min: float = F_MIN,
              f_max: float = physics.GRIPPER_RATED_FORCE) -> GripPlan:
    """Grip force and carry acceleration: use a_design if the gripper can afford it,
    otherwise the largest acceleration the rated force allows (down to a_min)."""
    a = min(a_design, allowed_accel(f_max, mass, mu, arm, safety))
    feasible = a >= a_min
    a = max(a, a_min)
    req = required_force(mass, mu, arm, a)
    return GripPlan(force=float(np.clip(safety * req, f_min, f_max)), accel=a,
                    required=req, feasible=feasible)
