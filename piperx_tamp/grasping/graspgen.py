"""Grasp candidates from a remote GraspGen server (NVlabs/GraspGen, Murali et al. 2025).

GraspGen needs a CUDA GPU, so it runs as a ZMQ server (same msgpack protocol
as TAMPanda's client).  There are no released weights for the AgileX
gripper, so by default the server runs the Franka Panda model
(``graspgen_franka_panda.yml``) and the grasps are mapped to the PiPER X:

    GraspGen Franka frame: origin at the hand base, +Z approach, fingers along +X,
                           finger-pad centre 0.1037 m along +Z, opening 0.08 m.
    PiPER X TCP frame:     +Z approach, fingers along +Y, pad centre 0.005 m beyond the TCP.

    R_tcp = R_gg @ Rz(+/-90 deg)       (both signs kept: they differ in joint-6 reach)
    p_tcp = p_gg + z * (0.1037 - 0.005)

The Franka opening (0.08 m) is smaller than the PiPER X's (0.10 m), so every
grasp GraspGen proposes is wide enough.  If you train or obtain a model for
the AgileX gripper, set ``gripper`` and ``contact_depth`` accordingly.

GraspGen's code and weights are licensed for non-commercial use only.
"""

from typing import List, Optional

import numpy as np

from piperx_tamp.grasping.candidate import GraspCandidate, GraspType, filter_reachable, make_candidate
from piperx_tamp.robot import piperx_spec as spec

FRANKA_CONTACT_DEPTH = 0.1037      # hand base -> pad centre (TAMPanda: 0.09 + 0.0137)
FRANKA_MAX_OPENING = 0.08

_RZ_POS90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_RZ_NEG90 = _RZ_POS90.T


class GraspGenClient:
    """Minimal ZMQ REQ client for the GraspGen inference server (msgpack protocol)."""

    def __init__(self, host: str = "localhost", port: int = 5556, timeout_ms: int = 60_000):
        try:
            import msgpack
            import msgpack_numpy
            import zmq
        except ImportError as e:
            raise ImportError("GraspGenClient needs pyzmq, msgpack and msgpack-numpy") from e
        self._zmq, self._msgpack = zmq, msgpack
        self._encode, self._decode = msgpack_numpy.encode, msgpack_numpy.decode
        self._addr = f"tcp://{host}:{port}"
        self._timeout_ms = timeout_ms
        self._ctx = zmq.Context()
        self._socket = None

    def request(self, payload: dict, timeout_ms: Optional[int] = None) -> dict:
        zmq = self._zmq
        if self._socket is None:
            self._socket = self._ctx.socket(zmq.REQ)
            self._socket.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.connect(self._addr)
        self._socket.setsockopt(zmq.RCVTIMEO, timeout_ms or self._timeout_ms)
        try:
            self._socket.send(self._msgpack.packb(payload, default=self._encode, use_bin_type=True))
            response = self._msgpack.unpackb(self._socket.recv(), object_hook=self._decode, raw=False)
        except zmq.error.Again as e:
            self._socket.close()            # a REQ socket is unusable after a timeout
            self._socket = None
            raise TimeoutError(f"GraspGen server at {self._addr} did not respond") from e
        if "error" in response:
            raise RuntimeError(f"GraspGen server error: {response['error']}")
        return response

    def metadata(self, timeout_ms: Optional[int] = None) -> dict:
        return self.request({"action": "metadata"}, timeout_ms)

    def infer(self, points: np.ndarray, **params):
        """(grasps (M, 4, 4), confidences (M,)) in the frame of ``points``."""
        payload = {"action": "infer", "point_cloud": np.asarray(points, dtype=np.float32), **params}
        r = self.request(payload)
        return (np.asarray(r["grasps"], dtype=np.float64).reshape(-1, 4, 4),
                np.asarray(r["confidences"], dtype=np.float64).reshape(-1))

    def close(self):
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        self._ctx.term()


class GraspGenPlanner:
    """Same interface as PointCloudGraspPlanner: ``generate_candidates(points)``."""

    def __init__(self, host: str = "localhost", port: int = 5556, num_grasps: int = 200,
                 topk_num_grasps: int = 100, grasp_threshold: float = -1.0,
                 approach_dist: float = 0.10, lift_height: float = 0.12,
                 table_z: Optional[float] = 0.0, table_clearance: float = 0.008,
                 gripper: str = "franka_panda", contact_depth: float = FRANKA_CONTACT_DEPTH,
                 client=None):
        self.num_grasps, self.topk_num_grasps = num_grasps, topk_num_grasps
        self.grasp_threshold = grasp_threshold
        self.approach_dist, self.lift_height = approach_dist, lift_height
        self.table_z, self.table_clearance = table_z, table_clearance
        self.gripper, self.contact_depth = gripper, contact_depth
        self._client = client or GraspGenClient(host, port)
        self._checked = False

    def check_server(self, timeout_ms: int = 5000) -> dict:
        try:
            meta = self._client.metadata(timeout_ms=timeout_ms)
        except TimeoutError as e:
            raise ConnectionError("No GraspGen server answered; start it with "
                                  f"--gripper_config .../graspgen_{self.gripper}.yml") from e
        if meta.get("gripper_name") != self.gripper:
            raise RuntimeError(f"GraspGen server serves '{meta.get('gripper_name')}', "
                               f"expected '{self.gripper}'")
        self._checked = True
        return meta

    def generate_candidates(self, points: np.ndarray) -> List[GraspCandidate]:
        if not self._checked:
            self.check_server()
        grasps, conf = self._client.infer(points, num_grasps=self.num_grasps,
                                          topk_num_grasps=self.topk_num_grasps,
                                          grasp_threshold=self.grasp_threshold)
        out = []
        for T, c in zip(grasps, conf):
            for Rz in (_RZ_POS90, _RZ_NEG90):
                cand = self.to_piperx(T, Rz, float(c))
                if cand is not None:
                    out.append(cand)
        out.sort(key=lambda c: c.score, reverse=True)
        return out

    def to_piperx(self, T_gg: np.ndarray, Rz: np.ndarray, score: float) -> Optional[GraspCandidate]:
        R = T_gg[:3, :3] @ Rz
        z = R[:, 2]
        grasp = T_gg[:3, 3] + z * (self.contact_depth - spec.CONTACT_OFFSET)
        cand = make_candidate(GraspType.SIX_DOF, R, grasp, FRANKA_MAX_OPENING,
                              self.approach_dist, self.lift_height, score)
        if self.table_z is not None:
            floor = self.table_z + self.table_clearance
            tips = [grasp + z * spec.FINGERTIP_BELOW + R[:, 1] * s * spec.MAX_OPENING / 2
                    for s in (-1, 1)]
            body_low = grasp[2] - abs(R[2, 0]) * spec.GRIPPER_HALF_THICKNESS
            if min(t[2] for t in tips) < floor or body_low < floor or cand.approach_pos[2] < floor:
                return None
        return cand

    def filter_reachable(self, candidates, env, max_candidates=None, ignore=()):
        return filter_reachable(candidates, env, max_candidates, ignore=ignore)
