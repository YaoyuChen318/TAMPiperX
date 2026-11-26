"""State grounding, PDDL generation and sampling for blocks world (ported from TAMPanda, MIT).

Pool (as TAMPanda): block_0-5 4 cm cubes, block_6-11 6 cm cubes, block_12-13
10 x 10 x 5 cm platforms, block_14-15 15 x 10 x 5 cm platforms; graspable:
the cubes (the platforms are wider than the 10 cm gripper opening).

Predicates (same tests as TAMPanda): on(A, B) = A's centre height matches
B's top within 1 cm and >= 80 % xy overlap; on-table(A) within 1.5 cm of
the table; clear(A) = nothing on A.

Differences: block sizes come from the model; parked blocks float (gravity
compensation); the pose helpers return what the PiPER X executor needs --
(target xy, support height) -- instead of Franka end-effector poses:

    xy, surface_z = sm.compute_stack_pose(target_block, block)
    executor.place(xy, surface_z=surface_z)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from piperx_tamp.grasping import GeometricGraspPlanner, GraspCandidate
from piperx_tamp.symbolic.base_domain import BaseStateManager
from piperx_tamp.symbolic.domains.blocks.blocks_domain import BlocksDomain

PARK_X = 100.0


class BlocksStateManager(BaseStateManager):
    GRASPABLE_BLOCKS = list(range(12))
    PLATFORM_BLOCKS = [12, 13, 14, 15]

    def __init__(self, domain: BlocksDomain, env):
        super().__init__(domain, env)
        self.model, self.data = env.model, env.data
        self.blocks = sorted((n for n in env.object_names() if n.startswith("block_")),
                             key=lambda n: int(n.split("_")[1]))
        # full size (width, depth, height) of every block, from its box geom
        self.BLOCK_SPECS: Dict[int, Tuple[float, float, float]] = {}
        for n in self.blocks:
            g = next(g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.model.body(n).id)
            self.BLOCK_SPECS[int(n.split("_")[1])] = tuple(2 * float(v) for v in self.model.geom_size[g][:3])
        self.gripper_holding: Optional[int] = None
        self.grasp_planner = GeometricGraspPlanner(table_z=domain.table_height)

    # ---- poses ---------------------------------------------------------------------------------
    def _get_block_pose(self, i: int):
        return self.env.object_pose(f"block_{i}")

    def _hide_block(self, i: int):
        self.model.body_gravcomp[self.model.body(f"block_{i}").id] = 1.0
        self.env.set_object_pose(f"block_{i}", np.array([PARK_X, 0.3 * i, 50.0]))

    def _set_block_position(self, i: int, x: float, y: float, z: float, quat=None):
        self.model.body_gravcomp[self.model.body(f"block_{i}").id] = 0.0
        self.env.set_object_pose(f"block_{i}", np.array([x, y, z]),
                                 np.array([1.0, 0, 0, 0]) if quat is None else quat)

    def _active(self) -> List[int]:
        return [int(n.split("_")[1]) for n in self.blocks if self.env.object_pose(n)[0][0] < 50.0]

    # ---- predicates -----------------------------------------------------------------------------
    def _check_xy_overlap(self, a: int, b: int, threshold: float = 0.8) -> bool:
        (pa, _), (pb, _) = self._get_block_pose(a), self._get_block_pose(b)
        wa, da, _ = self.BLOCK_SPECS[a]
        wb, db, _ = self.BLOCK_SPECS[b]
        ox = max(0.0, min(pa[0] + wa / 2, pb[0] + wb / 2) - max(pa[0] - wa / 2, pb[0] - wb / 2))
        oy = max(0.0, min(pa[1] + da / 2, pb[1] + db / 2) - max(pa[1] - da / 2, pb[1] - db / 2))
        return ox * oy >= threshold * min(wa * da, wb * db) and ox > 0 and oy > 0

    def _is_on_block(self, top: int, bottom: int) -> bool:
        (pt, _), (pb, _) = self._get_block_pose(top), self._get_block_pose(bottom)
        if pt[0] > 50 or pb[0] > 50:
            return False
        expected = pb[2] + self.BLOCK_SPECS[bottom][2] / 2 + self.BLOCK_SPECS[top][2] / 2
        return abs(pt[2] - expected) < 0.01 and self._check_xy_overlap(top, bottom)

    def _is_on_table(self, i: int) -> bool:
        p, _ = self._get_block_pose(i)
        return p[0] < 50 and abs(p[2] - (self.domain.table_height + self.BLOCK_SPECS[i][2] / 2)) < 0.015

    def _is_clear(self, i: int, active: List[int]) -> bool:
        return not any(o != i and self._is_on_block(o, i) for o in active)

    def ground_state(self) -> Dict[str, Any]:
        state = {"blocks": {}, "on": [], "on_table": [], "clear": [],
                 "gripper_empty": self.gripper_holding is None, "holding": self.gripper_holding}
        active = [i for i in self._active() if i != self.gripper_holding]
        for i in active:
            state["blocks"][f"block_{i}"] = {"position": self._get_block_pose(i)[0].tolist(),
                                             "size": self.BLOCK_SPECS[i]}
        for t in active:
            for b in active:
                if t != b and self._is_on_block(t, b):
                    state["on"].append((f"block_{t}", f"block_{b}"))
            if self._is_on_table(t):
                state["on_table"].append(f"block_{t}")
            if self._is_clear(t, active):
                state["clear"].append(f"block_{t}")
        return state

    def generate_pddl_problem(self, problem_name: str, output_path: Path,
                              goal_predicates: Optional[List[str]] = None) -> str:
        s = self.ground_state()
        names = sorted(s["blocks"]) + ([f"block_{s['holding']}"] if s["holding"] is not None else [])
        lines = [f"(define (problem {problem_name})", "  (:domain blocks-world)", "", "  (:objects",
                 f"    {' '.join(names)} - block", "    gripper1 - gripper", "  )", "", "  (:init"]
        lines += [f"    (on {a} {b})" for a, b in s["on"]]
        lines += [f"    (on-table {b})" for b in s["on_table"]]
        lines += [f"    (clear {b})" for b in s["clear"]]
        lines.append("    (gripper-empty gripper1)" if s["gripper_empty"]
                     else f"    (holding gripper1 block_{s['holding']})")
        lines.append("  )")
        if goal_predicates:
            lines += ["", "  (:goal (and"] + [f"    {p}" for p in goal_predicates] + ["  ))"]
        lines.append(")")
        text = "\n".join(lines)
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_text(text)
        return text

    def sample_random_state(self, n_blocks: int = 5, include_platforms: bool = True,
                            seed: Optional[int] = None, margin: float = 0.03, clearance: float = 0.01):
        """Random blocks on the table, non-overlapping, inside the working area."""
        rng = np.random.default_rng(seed)
        for i in self.BLOCK_SPECS:
            self._hide_block(i)
        self.gripper_holding = None
        graspable = [i for i in self.GRASPABLE_BLOCKS if i in self.BLOCK_SPECS]
        chosen = [int(x) for x in rng.choice(graspable, max(1, min(len(graspable), n_blocks)), replace=False)]
        if include_platforms:
            chosen += [i for i in self.PLATFORM_BLOCKS if i in self.BLOCK_SPECS]
        b = self.domain.get_working_bounds()
        placed = []
        for i in chosen:
            w, d, h = self.BLOCK_SPECS[i]
            for _ in range(200):
                x = rng.uniform(b["min_x"] + margin + w / 2, b["max_x"] - margin - w / 2)
                y = rng.uniform(b["min_y"] + margin + d / 2, b["max_y"] - margin - d / 2)
                if all(abs(x - px) >= (w + pw) / 2 + clearance or abs(y - py) >= (d + pd) / 2 + clearance
                       for px, py, pw, pd in placed):
                    self._set_block_position(i, x, y, self.domain.table_height + h / 2 + 0.003)
                    placed.append((x, y, w, d))
                    break
            else:
                print(f"Warning: could not place block_{i}")
        self.env.reset_velocities() if hasattr(self.env, "reset_velocities") else None
        self.env.rest(0.3)

    # ---- grasp / place targets ----------------------------------------------------------------------
    def compute_pickup_candidates(self, block_idx: int) -> List[GraspCandidate]:
        """Grasp candidates for a block, best first (geometric planner, before IK filtering)."""
        return self.grasp_planner.generate_candidates(*self.env.object_bbox(f"block_{block_idx}"))

    def compute_pickup_pose(self, block_idx: int) -> Optional[GraspCandidate]:
        c = self.compute_pickup_candidates(block_idx)
        return c[0] if c else None

    def compute_stack_pose(self, target_block_idx: int, block_to_place_idx: int):
        """(xy, support height) to put a block centred on ``target_block_idx``."""
        p, _ = self._get_block_pose(target_block_idx)
        return np.array(p[:2]), float(p[2] + self.BLOCK_SPECS[target_block_idx][2] / 2)

    def compute_table_pose(self, x: float, y: float, block_idx: int):
        """(xy, support height) to put a block on the table at (x, y)."""
        return np.array([x, y]), float(self.domain.table_height)
