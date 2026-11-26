"""Path post-processing: shortcut smoothing, densifying and time parameterisation."""

from typing import Callable, List, Optional

import numpy as np


def path_length(path: List[np.ndarray]) -> float:
    return float(sum(np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:])))


def shortcut(path: List[np.ndarray], edge_free: Callable[[np.ndarray, np.ndarray], bool],
             iterations: int = 100, rng: Optional[np.random.Generator] = None) -> List[np.ndarray]:
    """Random shortcutting: replace i..j by a straight edge when it is collision free."""
    rng = rng or np.random.default_rng()
    path = [p.copy() for p in path]
    for _ in range(iterations):
        if len(path) <= 2:
            break
        i = int(rng.integers(0, len(path) - 2))
        j = int(rng.integers(i + 2, len(path)))
        if edge_free(path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return path


def densify(path: List[np.ndarray], max_step: float) -> List[np.ndarray]:
    """Insert points so that no two consecutive configs differ by more than max_step (inf-norm)."""
    out = [path[0].copy()]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / max_step)))
        out += [a + (b - a) * (k / n) for k in range(1, n + 1)]
    return out


def time_parameterize(path: List[np.ndarray], dt: float, max_vel: float = 1.0,
                      max_acc: float = 2.0) -> List[np.ndarray]:
    """Sample a piecewise-linear joint path with a trapezoidal speed profile.

    Speed is measured as the fastest joint (inf-norm), so no joint exceeds
    ``max_vel`` [rad/s] or ``max_acc`` [rad/s^2].  Returns one config per dt.
    """
    if len(path) == 1:
        return [path[0].copy()]
    seg = np.array([np.max(np.abs(b - a)) for a, b in zip(path[:-1], path[1:])])
    s_knots = np.concatenate([[0.0], np.cumsum(seg)])
    L = s_knots[-1]
    if L < 1e-9:
        return [path[-1].copy()]

    t_acc = max_vel / max_acc
    if max_acc * t_acc ** 2 > L:            # triangular profile
        t_acc = np.sqrt(L / max_acc)
        v_peak = max_acc * t_acc
        T = 2 * t_acc
    else:
        v_peak = max_vel
        T = 2 * t_acc + (L - max_acc * t_acc ** 2) / v_peak

    ts = np.arange(dt, T + dt, dt)
    s = np.where(ts < t_acc, 0.5 * max_acc * ts ** 2,
                 np.where(ts < T - t_acc, 0.5 * max_acc * t_acc ** 2 + v_peak * (ts - t_acc),
                          L - 0.5 * max_acc * np.clip(T - ts, 0, None) ** 2))
    s = np.clip(s, 0, L)

    P = np.array(path)
    idx = np.clip(np.searchsorted(s_knots, s, side="right") - 1, 0, len(seg) - 1)
    alpha = np.where(seg[idx] > 0, (s - s_knots[idx]) / np.where(seg[idx] > 0, seg[idx], 1), 1.0)
    out = P[idx] + (P[idx + 1] - P[idx]) * alpha[:, None]
    out[-1] = P[-1]
    return list(out)


# ---- task-space limited, jerk-bounded trajectories --------------------------------------

def _min_jerk(u):
    """Quintic rest-to-rest profile on [0, 1]: zero velocity and acceleration at both ends."""
    return u ** 3 * (10 - 15 * u + 6 * u ** 2)


def _segment_curve(seg: np.ndarray):
    """q(sigma), sigma in [0, 1]: cubic spline through dense paths, straight line for 2 points."""
    d = np.linalg.norm(np.diff(seg, axis=0), axis=1)
    keep = np.concatenate([[True], d > 1e-9])
    seg = seg[keep]
    if len(seg) == 2:
        return lambda s: seg[0] + np.outer(s, seg[1] - seg[0])
    from scipy.interpolate import CubicSpline
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))])
    spline = CubicSpline(t / t[-1], seg, bc_type="clamped")
    return lambda s: spline(np.clip(s, 0.0, 1.0))


def tcp_limited_trajectory(segments, fk, dt: float, v_max: float, a_max: float, j_max: float,
                           qd_max: float = 1.0, qdd_max: float = 2.0, n_shape: int = 300):
    """Sample joint targets (one per dt) for rest-to-rest segments with TCP limits.

    Each segment is a joint path (2 points = straight joint line, more points =
    dense path from a Cartesian move, smoothed by a cubic spline).  The timing
    along a segment is the quintic min-jerk profile; its duration T is the
    smallest that keeps the TCP speed <= v_max, acceleration <= a_max and jerk
    <= j_max, and every joint within qd_max / qdd_max.  For a fixed geometric
    path these scale as 1/T, 1/T^2, 1/T^3, so T follows in closed form from the
    peaks of the T = 1 profile.

    Returns (targets, peaks) with peaks = max TCP (v, a, j) of the result.
    """
    out, peaks = [], np.zeros(3)
    u = np.linspace(0.0, 1.0, n_shape)
    du = u[1] - u[0]
    for seg in segments:
        if seg is None:
            raise ValueError("segment is None (no path)")
        seg = np.asarray(seg, float)
        if len(seg) < 2 or np.allclose(seg[0], seg[-1]):
            continue
        curve = _segment_curve(seg)
        Q = curve(_min_jerk(u))
        X = np.array([fk(q) for q in Q])
        V = np.gradient(X, du, axis=0)
        A = np.gradient(V, du, axis=0)
        J = np.gradient(A, du, axis=0)
        QV = np.gradient(Q, du, axis=0)
        QA = np.gradient(QV, du, axis=0)
        v1, a1, j1 = (np.linalg.norm(V, axis=1).max(), np.linalg.norm(A, axis=1).max(),
                      np.linalg.norm(J, axis=1).max())
        T = max(v1 / v_max, np.sqrt(a1 / a_max), np.cbrt(j1 / j_max),
                np.abs(QV).max() / qd_max, np.sqrt(np.abs(QA).max() / qdd_max), 4 * dt)
        n = int(np.ceil(T / dt))
        out += list(curve(_min_jerk(np.arange(1, n + 1) / n)))
        peaks = np.maximum(peaks, [v1 / T, a1 / T ** 2, j1 / T ** 3])
    return out, peaks
