"""PiPER X constants: joint layout, postures and gripper geometry.

Gripper numbers are measured from ``piper_x_mj/piper_x.xml`` in the
``gripper_base`` frame, which is also the frame of the TCP site:

    +Z  approach direction (towards the fingertips)
    +Y  finger closing axis (finger 1 moves along -Y, finger 2 along +Y)
    +X  Y x Z

    TCP site (attachment_site)  z = 0.120
    finger pad (inner face)     z = 0.115 .. 0.138, inner face at y = -/+ q
    fingertip                   z = 0.138
    opening width               = 2 * q,  q in [0, 0.05]  ->  0 .. 0.10 m
"""

from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
MODEL_DIR = REPO_ROOT / "piper_x_mj"
ROBOT_XML = MODEL_DIR / "piper_x.xml"
GENERATED_DIR = MODEL_DIR / "generated"      # written by the code; safe to delete

NDOF = 6
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
FINGER_JOINTS = ("gripper_joint1", "gripper_joint2")
ARM_ACTUATORS = tuple(f"actuator{i}" for i in range(1, 7))
GRIPPER_ACTUATOR = "actuator7"

BASE_BODY = "base_link"
TCP_SITE = "attachment_site"
ROBOT_BODIES = (
    "base_link", "link1", "link2", "link3", "link4", "link5", "link6",
    "flange_link", "gripper_base", "gripper_link1", "gripper_link2",
)
FINGER_BODIES = ("gripper_link1", "gripper_link2")

# Grandparent link pairs whose mesh convex hulls overlap around the joint
# between them (base/link2 and link4/flange in 100 % of 2000 random postures,
# link4/link6 in 62 %); they are not treated as self-collisions.  Parent/child
# pairs are already filtered by MuJoCo.
SELF_COLLISION_IGNORE = frozenset({
    frozenset({"base_link", "link2"}),
    frozenset({"link4", "flange_link"}),
    frozenset({"link4", "link6"}),
})

# Keyframe "home" of scene.xml: arm folded, gripper pointing forward.
HOME_Q = np.array([0.0, 0.5, -0.5, 0.0, 0.0, 0.0])
# Gripper pointing straight down, TCP at (0.30, 0, 0.15) in the base frame.
# Joints 2-4 are all pitch axes and joint 4 is the wrist pitch, so pointing
# straight down drives joint 4 towards its +1.553 limit; top-down grasps close
# to the base or high above the table are out of reach.
READY_Q = np.array([0.0, 1.5302, -1.2795, 1.4071, 0.0, 0.0])
# Arm raised up and back behind the base (all links at x <= 0), out of the fixed cameras' view.
OBSERVE_Q = np.array([0.0, 0.85, -2.8, 0.0, 0.0, 0.0])

# --- gripper geometry (metres, gripper_base / TCP frame) -------------------
MAX_OPENING = 0.10           # 2 * finger joint upper limit
FINGER_CTRL_MAX = 0.05       # ctrl of actuator7 = half the opening
CONTACT_OFFSET = 0.005       # pad centre (z = 0.125) beyond the TCP
FINGERTIP_BELOW = 0.018      # fingertip (z = 0.138) beyond the TCP
PAD_HALF_LENGTH = 0.0115     # pad spans z = 0.115 .. 0.138
GRIPPER_HALF_THICKNESS = 0.045  # gripper_base extent along TCP X
PALM_DEPTH = 0.06            # pad centre (z = 0.125) -> palm face (z = 0.065)
