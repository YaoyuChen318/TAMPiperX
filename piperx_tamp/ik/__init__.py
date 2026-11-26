from piperx_tamp.ik.base_ik import RobotIKBase, mat_to_quat, quat_to_mat
from piperx_tamp.ik.dls_ik import DLSIK
from piperx_tamp.ik.mink_ik import MinkIK


def make_ik(name: str, **kwargs) -> RobotIKBase:
    """``"mink"`` (default) or ``"dls"``."""
    solvers = {"mink": MinkIK, "dls": DLSIK}
    if name not in solvers:
        raise ValueError(f"Unknown IK '{name}', expected one of {sorted(solvers)}")
    return solvers[name](**kwargs)


__all__ = ["DLSIK", "MinkIK", "RobotIKBase", "make_ik", "mat_to_quat", "quat_to_mat"]
