"""Base robot model for scenes: ``piper_x.xml`` + sensors + finger pads + contact physics.

This plays the role of TAMPanda's ``base_panda.xml``: the scene XML written
by the builder ``<include>``s it.  It is written to ``piper_x_mj/generated/``.  It is generated from the unchanged robot
description (``piper_x_mj/piper_x.xml``) and the parameters in
``scenes/physics.py``, and rewritten only when its content changes.

Added to the robot:
* contact solver options (elliptic cone, impratio, noslip, multiccd)
* finger geoms: low friction (the object's pad value wins), condim 4,
  stiff contacts, finger force limit raised to the real gripper's
* flat rubber pads on the inner finger faces
* wrist F/T sensor (site at the gripper mounting face)
* touch sensors covering the inner finger faces
* wrist camera on the gripper
"""

from pathlib import Path

import mujoco
import numpy as np

from piperx_tamp.robot import piperx_spec as spec
from piperx_tamp.scenes import physics

PIPERX_BASE_XML = spec.GENERATED_DIR / "piper_x_tamp.xml"

# sensor / camera names (used by sensors/ and perception/)
FT_SITE = "ft_site"
WRIST_FORCE = "wrist_force"
WRIST_TORQUE = "wrist_torque"
TOUCH_SENSORS = ("touch_left", "touch_right")
WRIST_CAMERA = "wrist_camera"
FIXED_CAMERAS = ("top_camera", "front_camera", "side_camera")


def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Quaternion of a MuJoCo camera at ``pos`` looking at ``target`` (cameras look along -Z)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    up = np.asarray(up, float)
    if abs(np.dot(f, up)) > 0.99:
        up = np.array([1.0, 0.0, 0.0])
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    z = -f
    y = np.cross(z, x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, y, z]).ravel())
    return quat


def build_base_spec(wrist_camera: bool = True) -> mujoco.MjSpec:
    s = mujoco.MjSpec.from_file(str(spec.ROBOT_XML))
    s.modelname = "piper_x_tamp"

    # contact solver (see physics.SOLVER)
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = physics.SOLVER["impratio"]
    s.option.noslip_iterations = physics.SOLVER["noslip_iterations"]
    if physics.SOLVER["multiccd"]:
        s.option.enableflags |= mujoco.mjtEnableBit.mjENBL_MULTICCD

    for finger in spec.FINGER_BODIES:
        for g in s.body(finger).geoms:
            g.friction = list(physics.FINGER_FRICTION)
            g.condim = 4
            g.solref = list(physics.CONTACT_SOLREF)
            g.solimp = list(physics.CONTACT_SOLIMP)
    # piper_x.xml limits the finger joint to 10 N of actuator force (~5 N per
    # finger); the real gripper is rated 40 N / max 50 N.  Finger 1's actuator
    # drives both fingers through the equality: twice the clamping force.
    for j in spec.FINGER_JOINTS:
        s.joint(j).actfrcrange = [-2 * physics.GRIPPER_MAX_FORCE, 2 * physics.GRIPPER_MAX_FORCE]

    gb = s.body("gripper_base")
    # wrist F/T: wrench between gripper_base and the flange, at the mounting face
    gb.add_site(name=FT_SITE, pos=[0, 0, 0], size=[0.004, 0, 0], group=4)
    s.add_sensor(name=WRIST_FORCE, type=mujoco.mjtSensor.mjSENS_FORCE,
                 objtype=mujoco.mjtObj.mjOBJ_SITE, objname=FT_SITE)
    s.add_sensor(name=WRIST_TORQUE, type=mujoco.mjtSensor.mjSENS_TORQUE,
                 objtype=mujoco.mjtObj.mjOBJ_SITE, objname=FT_SITE)

    # Touch sites and rubber pads, given in the gripper_base frame and
    # converted to each finger frame.
    robot = mujoco.MjModel.from_xml_path(str(spec.ROBOT_XML))
    data = mujoco.MjData(robot)
    mujoco.mj_forward(robot, data)
    gb_id = robot.body("gripper_base").id
    R_gb, p_gb = data.xmat[gb_id].reshape(3, 3), data.xpos[gb_id]
    q_finger = abs(data.qpos[robot.joint(spec.FINGER_JOINTS[0]).qposadr[0]])
    for touch, finger, side in zip(TOUCH_SENSORS, spec.FINGER_BODIES, (-1.0, 1.0)):
        fid = robot.body(finger).id
        R_f, p_f = data.xmat[fid].reshape(3, 3), data.xpos[fid]
        local_quat = np.zeros(4)
        mujoco.mju_mat2Quat(local_quat, (R_f.T @ R_gb).ravel())

        def local(p_in_gb):
            return list(R_f.T @ (p_gb + R_gb @ np.asarray(p_in_gb) - p_f))

        # touch site over the inner face (z = 0.07 .. 0.14): contacts on cans
        # and tall boxes land anywhere in z = 0.10 .. 0.138, |x| <= 0.02
        site_name = f"{touch}_site"
        s.body(finger).add_site(name=site_name, type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=[0.028, 0.006, 0.035],
                                pos=local([0.0, side * (q_finger + 0.002), 0.105]),
                                quat=list(local_quat), rgba=[0.2, 0.9, 0.2, 0.3], group=4)
        s.add_sensor(name=touch, type=mujoco.mjtSensor.mjSENS_TOUCH,
                     objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site_name)
        # Flat rubber pad.  The finger mesh is tapered (inner face at y = q at
        # the tip, q + 2 mm lower down): without a pad a grasp 8 mm higher
        # touched only along the fingertip edge and a block swung 36 deg.
        # Pad: z = 0.105 .. 0.138, |x| <= 11 mm, 0.5 mm proud of the tip.
        s.body(finger).add_geom(
            name=f"{finger}_pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.011, 0.001, 0.0165],
            pos=local([0.0, side * (q_finger + 0.0005), 0.1215]), quat=list(local_quat),
            mass=0.002, rgba=[0.15, 0.15, 0.15, 1], friction=list(physics.FINGER_FRICTION),
            condim=4, solref=list(physics.CONTACT_SOLREF), solimp=list(physics.CONTACT_SOLIMP))

    if wrist_camera:
        cam_pos = [0.05, 0.0, 0.05]
        gb.add_camera(name=WRIST_CAMERA, pos=cam_pos, fovy=75.0,
                      quat=list(look_at_quat(cam_pos, [0.0, 0.0, 0.22], up=(1.0, 0.0, 0.0))))
    return s


def ensure_base_xml(path: Path = PIPERX_BASE_XML, wrist_camera: bool = True) -> Path:
    """Write the base robot XML (piper_x_mj/generated/) if missing or out of date."""
    xml = build_base_spec(wrist_camera).to_xml()
    # This file and the scenes that include it live in piper_x_mj/generated/,
    # and MuJoCo resolves meshdir relative to the main model file.  (Exporting
    # compiles the spec relative to piper_x_mj/, so the path is changed after.)
    xml = xml.replace('meshdir="assets/"', 'meshdir="../assets/"', 1)
    assert 'meshdir="../assets/"' in xml
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != xml:
        path.write_text(xml)
    return path
