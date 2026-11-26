"""Physical parameters of the tabletop scene, with sources.

Everything that decides whether a grasp holds lives here, so it can be
calibrated against measurements in one place.

Friction in MuJoCo
------------------
For two touching geoms MuJoCo uses the element-wise MAXIMUM of their friction
vectors (unless ``priority`` or an explicit ``<pair>`` is set; MuJoCo docs,
Modeling > Contact parameters).  To get the real finger-pad/object value, the
finger geoms carry a low friction (FINGER_FRICTION) and each object carries
the rubber-pad/material value, so max() picks the object's value.  Object vs
table then also uses the object's value (slightly high for wood; minor).

    friction = (sliding mu, torsional [m], rolling [m])

Torsional friction bounds the moment about the contact normal, |tau| <= gamma * f_n
(soft-finger model, Stanford CS237B "Fundamentals of Grasping").  For a
circular patch of radius a with uniform pressure gamma = 2/3 * mu * a; a rubber
pad pressed on a flat face gives a ~ 1 cm, so gamma ~ 0.004 m (MuJoCo default 0.005).
This is the quantity that keeps an object from swinging about the finger axis.
"""

# --- sliding friction, rubber gripper pad vs object surface -----------------
# cardboard 0.54-0.58, plastic 0.37-0.41: parallel gripper on a UR10, arXiv 2410.19660
# metal: high-friction (rubber) finger on aluminium 0.69 (Spiers et al., IEEE ToH 2019),
#        rubber on stainless steel 0.64 (Engineering ToolBox)
# ceramic, painted wood: no measured value found -> estimates, calibrate if needed
PAD_FRICTION = {
    "cardboard": 0.55,
    "paper_label": 0.55,    # paper label wrapped around a can
    "plastic": 0.40,
    "metal": 0.60,
    "ceramic": 0.50,        # estimate
    "wood": 0.50,           # estimate
    "felt": 0.60,           # tennis-ball felt: no measured value found -> estimate
}
TORSIONAL_FRICTION = 0.004   # [m], gamma = 2/3 * mu * a, a ~ 1 cm
ROLLING_FRICTION = 0.0001    # [m], MuJoCo default
FINGER_FRICTION = (0.1, 0.0, 0.0)   # low, so the object's (pad-pair) value wins
TABLE_FRICTION = (0.3, 0.0, 0.0)    # low, objects carry their own value


def object_friction(material: str, rolling: float = ROLLING_FRICTION):
    return (PAD_FRICTION[material], TORSIONAL_FRICTION, rolling)


# --- tennis ball (ITF type 2) -------------------------------------------------------
# diameter 6.54-6.86 cm, mass 56.0-59.4 g (ITF ball rules / approval tests).
# Rolling resistance: no measured value found; ~0.015 * r is used so the ball
# does not roll forever on the table (MuJoCo rolling friction is a length).
# The real ball is deformable (rebound 135-147 cm from 254 cm); in MuJoCo it is
# a rigid sphere, so bounces are not reproduced.
TENNIS_BALL_RADIUS = 0.0335
TENNIS_BALL_MASS = 0.058
TENNIS_BALL_ROLLING = 0.0005
# Bounce.  The default critically damped contact (dampratio 1) gives e = 0: the
# ball "sticks" to the table.  ITF rebound 135-147 cm from 254 cm means
# e = sqrt(rebound / drop) = 0.73-0.76.  A scan of an isolated ball-on-table
# model gave e = 0.76 / 0.84 / 0.74 from 0.15 / 0.5 / 1.0 m with
# solref (0.02, 0.1) and max 7 mm compression; time constants <= 0.01 s with
# low damping were numerically unstable (e > 1).  In the full scene, releases
# from 8-14 cm gave e = 0.68-0.82 (mean ~0.73): soft-contact restitution in
# MuJoCo scatters by ~+-0.1 with how the impact aligns with the time step.  Applied only to the ball's
# contacts with the table, floor, place zones and boxes (explicit <pair>s),
# not to the fingers, so the grasp is unaffected.
TENNIS_BALL_IMPACT_SOLREF = (0.02, 0.10)
TENNIS_BALL_IMPACT_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)

# --- corrugated cardboard box --------------------------------------------------------
# single-wall B flute ~3.2 mm thick; a C-flute board example totals ~560 g/m^2
# (liners + fluting).  A 20 x 20 x 10 cm open box: 0.12 m^2 -> ~70 g.
CARDBOARD_THICKNESS = 0.0032
CARDBOARD_AREAL_DENSITY = 0.56     # kg/m^2


# --- contact solver -----------------------------------------------------------
# Defaults (pyramidal cone, impratio 1, no noslip) let grasped objects creep:
# a 97 g box held with 5 N per finger rotated 50 deg during a 3 cm/s lift.
# Elliptic cones are "a better model of the physical reality"; impratio makes
# friction stiffer relative to the normal direction; the noslip post-processing
# "suppresses the contact slip that is inherent to soft-constraint models"
# (MuJoCo docs: Computation, Modeling).
# multiccd: several contact points for convex-convex collisions.  Without it a
# finger touching a flat face gets ONE point, the two points end up diagonally
# offset and a 50 g block held with 2-5 N crept out at 3.4-4.6 mm/s; with it,
# 0.17 mm/s at no measurable cost.
SOLVER = dict(cone="elliptic", impratio=10.0, noslip_iterations=3, multiccd=True)

# Contact stiffness for fingers and objects.  MuJoCo averages solref/solimp of
# the two geoms; with the default finger values (0.02, 0.9-0.95) a 10 N grip
# sank 3.8 mm per side into a 50 g block and 20 N squeezed it out.  With these
# a 40 N grip sinks 0.5 mm per side (measured).
CONTACT_SOLREF = [0.004, 1.0]
CONTACT_SOLIMP = [0.99, 0.999, 0.0005, 0.5, 2.0]

# --- AgileX gripper (PiPER / PiPER X) ------------------------------------------
# 0-100 mm stroke, rated 40 N / max 50 N gripping force, rubber contact surface,
# 0.5 kg (AgileX PiPER gripper product page, roboticscenter.ai).
GRIPPER_RATED_FORCE = 40.0
GRIPPER_MAX_FORCE = 50.0

# --- PiPER X arm -------------------------------------------------------------------
# 1.5 kg payload including the gripper (~0.5 kg) -> ~1 kg for objects.
ARM_PAYLOAD = 1.5


# --- YCB objects ---------------------------------------------------------------------
# Masses: published YCB values (Calli et al., IEEE RAM 2015 / ICAR 2015; mug from
# secondary sources).  YCB publishes no inertia: it comes from the CoACD
# collision meshes at uniform density scaled to these masses.
YCB_MASSES = {
    "a_cups": 0.013, "foam_brick": 0.028, "gelatin_box": 0.097, "mug": 0.118,
    "mustard_bottle": 0.603, "potted_meat_can": 0.370, "pudding_box": 0.187,
    "sugar_box": 0.514, "tomato_soup_can": 0.349, "wood_block": 0.729,
    "master_chef_can": 0.414, "cracker_box": 0.411, "banana": 0.066,
    "bleach_cleanser": 1.131, "bowl": 0.147, "tuna_fish_can": 0.171,
}
# surface touched by the fingers -> pad friction (PAD_FRICTION)
YCB_MATERIALS = {
    "tomato_soup_can": "paper_label", "potted_meat_can": "metal", "master_chef_can": "paper_label",
    "tuna_fish_can": "metal", "mustard_bottle": "plastic", "bleach_cleanser": "plastic",
    "sugar_box": "cardboard", "gelatin_box": "cardboard", "pudding_box": "cardboard",
    "cracker_box": "cardboard", "mug": "ceramic", "bowl": "ceramic", "wood_block": "wood",
    "foam_brick": "plastic", "a_cups": "plastic", "banana": "plastic",
}
# official dimensions [mm] for reference (RAM 2015 table)
YCB_DIMENSIONS_MM = {
    "tomato_soup_can": (66, 66, 101), "mustard_bottle": (58, 95, 190),
    "sugar_box": (38, 89, 175), "gelatin_box": (28, 85, 73), "potted_meat_can": (50, 97, 82),
}
