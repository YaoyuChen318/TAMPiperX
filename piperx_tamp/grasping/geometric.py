"""Grasp candidates for objects with known pose and size (box / cylinder on a table).

Adapted from TAMPanda's GraspPlanner for the AgileX gripper (0.10 m opening,
pad centre 5 mm beyond the TCP, fingertip 18 mm beyond the TCP).

Candidates per object: the finger axis is one of the object's horizontal
axes (both signs: they differ in joint-6 reach) and is kept HORIZONTAL, so
both pads touch the object at the same height.  (With a tipped finger axis
one pad landed 4.5 cm above the other on the mustard bottle, which swung
11 deg when lifted.)  The approach direction lies in the plane normal to the
finger axis, at elevations 90 deg (top-down) ... 0 deg (horizontal side
grasp), leaning to either side.  Tilted approaches matter on the PiPER X:
a vertical approach drives the wrist pitch (joint 4) to its limit near the base.

Contact height: at the centre-of-mass height, but for top-down-ish grasps no
deeper than ``grasp_depth`` below the object's top, so the palm stays 8 mm
above it (pad centre -> palm = 6 cm).  A round object (tennis ball) is thus
held at its equator; a contact above the equator would squeeze it out.  The gripper is raised if it would
touch the table.

Scoring prefers a short pendulum arm h (distance from the centre of mass to
the finger axis; see controllers/grip_force.py) and steeper approaches.
"""

from typing import List, Optional, Sequence

import numpy as np

from piperx_tamp.grasping.candidate import GraspCandidate, GraspType, make_candidate
from piperx_tamp.ik import quat_to_mat
from piperx_tamp.robot import piperx_spec as spec


def _rot_about(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class GeometricGraspPlanner:
    def __init__(self, table_z: float = 0.0, approach_dist: float = 0.10, lift_height: float = 0.12,
                 table_clearance: float = 0.008, width_margin: float = 0.004,
                 elevations_deg: Sequence[float] = (90, 75, 60, 45, 30, 0),
                 grasp_depth: float = spec.PALM_DEPTH - 0.008):
        self.table_z = table_z
        self.grasp_depth = grasp_depth
        self.approach_dist = approach_dist
        self.lift_height = lift_height
        self.table_clearance = table_clearance
        self.width_margin = width_margin
        self.elevations = np.deg2rad(elevations_deg)

    def generate_candidates(self, pos, half_size, quat=(1, 0, 0, 0)) -> List[GraspCandidate]:
        """``pos`` = box centre, used as the centre-of-mass estimate."""
        pos, half_size = np.asarray(pos, float), np.asarray(half_size, float)
        R_obj = quat_to_mat(quat)
        top_z = pos[2] + abs(R_obj[2]) @ half_size        # highest point of the box
        out: List[GraspCandidate] = []
        for axis_idx in (0, 1):
            finger = R_obj[:, axis_idx].copy()
            finger[2] = 0.0
            if np.linalg.norm(finger) < 1e-6:
                continue
            finger /= np.linalg.norm(finger)
            width = 2.0 * float(np.abs(R_obj.T @ finger) @ half_size)
            if width > spec.MAX_OPENING - self.width_margin:
                continue
            side = np.cross(np.array([0.0, 0.0, 1.0]), finger)     # horizontal, normal to the fingers
            for sign in (1.0, -1.0):
                y = sign * finger
                for elev in self.elevations:
                    for lean in ((1.0,) if elev > np.deg2rad(89) else (1.0, -1.0)):
                        # approach direction: down at `elev`, leaning towards lean*side
                        z = -np.sin(elev) * np.array([0, 0, 1.0]) + np.cos(elev) * lean * side
                        z /= np.linalg.norm(z)
                        R = np.column_stack([np.cross(y, z), y, z])
                        c = self._candidate(R, pos, top_z, width, elev, R_obj, half_size)
                        if c is not None:
                            out.append(c)
        out.sort(key=lambda c: c.score, reverse=True)
        return out

    def _candidate(self, R, com, top_z, width, elev, R_obj, half) -> Optional[GraspCandidate]:
        z = R[:, 2]
        contact = com.copy()
        if elev >= np.deg2rad(45):
            contact[2] = max(com[2], top_z - self.grasp_depth)
        # keep the palm off the object: the pad centre may sit at most
        # PALM_DEPTH - 8 mm behind the object's near face (a sugar-box side grasp
        # at the centre pushed the palm into the box)
        # (side-ish approaches only; top-down ones are limited by grasp_depth).
        # The palm is small, so only the object's horizontal thickness along the
        # horizontal part of the approach matters.
        if elev < np.deg2rad(45):
            zh = np.array([z[0], z[1], 0.0]) / np.linalg.norm(z[:2])
            near_face = float(np.abs(R_obj.T @ zh) @ half) / np.cos(elev)   # along z
            max_depth = spec.PALM_DEPTH - 0.008
            if near_face > max_depth:
                contact = contact - z * (near_face - max_depth)
        grasp = contact - z * spec.CONTACT_OFFSET
        # lowest gripper point: fingertip, or the palm edge on tilted approaches
        def lowest(g):
            palm = g - z * 0.06
            return min((g + z * spec.FINGERTIP_BELOW)[2],
                       g[2] - abs(R[2, 0]) * spec.GRIPPER_HALF_THICKNESS,
                       palm[2] - abs(R[2, 0]) * spec.GRIPPER_HALF_THICKNESS)
        floor = self.table_z + self.table_clearance
        if lowest(grasp) < floor:
            grasp = grasp + np.array([0, 0, floor - lowest(grasp)])
        # the pads (centre CONTACT_OFFSET beyond the TCP) must still be on the object
        pad_z = (grasp + z * spec.CONTACT_OFFSET)[2]
        if pad_z > top_z - 0.008:
            return None
        c = make_candidate(GraspType.TOP_DOWN if elev >= np.deg2rad(45) else GraspType.SIDE,
                           R, grasp, width, self.approach_dist, self.lift_height)
        # pendulum arm: distance from the centre of mass to the finger axis
        r = com - (grasp + z * spec.CONTACT_OFFSET)
        c.pendulum_arm = float(np.linalg.norm(r - np.dot(r, R[:, 1]) * R[:, 1]))
        # 1 cm of pendulum arm weighs as much as ~40 deg of approach elevation;
        # tight fits (< 7.5 mm per side between the open fingers and the object,
        # e.g. the 9.4 cm mug in the 10 cm gripper) rank lower: they leave little
        # room for pose errors
        clearance = (spec.MAX_OPENING - width) / 2
        c.score = 3.0 * elev - 200.0 * c.pendulum_arm - 400.0 * max(0.0, 0.0075 - clearance)
        return c
