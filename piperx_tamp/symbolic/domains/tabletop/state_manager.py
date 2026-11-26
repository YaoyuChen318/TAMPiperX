"""State grounding, initialisation and sampling for the tabletop domain (ported from TAMPanda, MIT).

As in TAMPanda the scene holds a pool of cylinders (``cylinder_0`` ...); the
ones not in use are parked far away.  Differences:

* parked objects get gravity compensation, so they float still instead of
  falling forever (TAMPanda parks them 50 m up and lets them fall);
* object sizes are read from the model (any pool, not a fixed table);
* the arm is reset to the PiPER X ready pose;
* while "holding" an object it is parked (the feasibility checker treats a
  put as the reverse pick at the target cell, see feasibility.py).

State dict (same as TAMPanda)::

    {"cylinders": {"cylinder_3": ["cell_2_4"], ...}, "gripper_empty": bool, "holding": name | None}
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from piperx_tamp.robot import piperx_spec as spec
from piperx_tamp.symbolic.base_domain import BaseStateManager
from piperx_tamp.symbolic.domains.tabletop.grid_domain import GridDomain

PARK_X = 100.0          # parked objects: x >= 50 means "not in the scene"


def extract_grid_dimensions_from_pddl(pddl_content: str) -> Tuple[int, int]:
    matches = re.findall(r"cell_(\d+)_(\d+)", pddl_content)
    if not matches:
        raise ValueError("No cell objects found in PDDL file")
    return max(int(x) for x, _ in matches) + 1, max(int(y) for _, y in matches) + 1


class StateManager(BaseStateManager):
    def __init__(self, grid_domain: GridDomain, env, prefix: str = "cylinder_"):
        super().__init__(grid_domain, env)
        self.grid = grid_domain
        self.model, self.data = env.model, env.data
        self.objects: List[str] = sorted((n for n in env.object_names() if n.startswith(prefix)),
                                         key=lambda n: int(n.split("_")[-1]))
        # (radius, half height) of every pool object, from its geom
        self.specs: Dict[str, Tuple[float, float]] = {}
        for n in self.objects:
            g = next(g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.model.body(n).id)
            r, hh = self.model.geom_size[g][:2]
            self.specs[n] = (float(r), float(hh))
        self.gripper_holding: Optional[str] = None

    # ---- parking ------------------------------------------------------------------------------
    def _hide(self, name: str):
        i = self.objects.index(name) if name in self.objects else 0
        self.model.body_gravcomp[self.model.body(name).id] = 1.0
        self.env.set_object_pose(name, np.array([PARK_X, 0.3 * i, 50.0]))

    def _place(self, name: str, x: float, y: float):
        _, hh = self.specs[name]
        self.model.body_gravcomp[self.model.body(name).id] = 0.0
        self.env.set_object_pose(name, np.array([x, y, self.grid.table_height + hh + 0.002]))

    def is_parked(self, name: str) -> bool:
        return self.env.object_pose(name)[0][0] > 50.0

    # ---- grounding ----------------------------------------------------------------------------
    def ground_state(self) -> Dict:
        state = {"cylinders": {}, "gripper_empty": self.gripper_holding is None,
                 "holding": self.gripper_holding}
        for n in self.objects:
            if n == self.gripper_holding or self.is_parked(n):
                continue
            x, y, _ = self.env.object_pose(n)[0]
            cell = self.grid.get_cell_at_position(x, y)
            if cell is not None:
                state["cylinders"][n] = [cell]
        return state

    def set_from_grounded_state(self, state: Dict):
        """Put the simulation into a symbolic state (arm at the ready pose, objects at cell centres)."""
        self.env.detach()
        for n in self.objects:
            self._hide(n)
        for n, cells in state.get("cylinders", {}).items():
            centres = [self.grid.cells[c]["center"] for c in cells]
            self._place(n, float(np.mean([c[0] for c in centres])), float(np.mean([c[1] for c in centres])))
        self.gripper_holding = state.get("holding")
        q = spec.READY_Q
        self.data.qpos[self.env.arm_qadr] = q
        self.data.qvel[:] = 0.0
        self.env.controller.hold(q)
        mujoco.mj_forward(self.model, self.data)

    def get_transport_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """TCP above the grid centre, gripper pointing down (as TAMPanda's canonical transport pose)."""
        b = self.grid.table_bounds
        pos = np.array([(b["min_x"] + b["max_x"]) / 2, (b["min_y"] + b["max_y"]) / 2,
                        self.grid.table_height + 0.15])
        return pos, np.array([0.0, 0.0, 1.0, 0.0])

    # ---- PDDL -----------------------------------------------------------------------------------
    def generate_pddl_problem(self, problem_name: str, output_path: Optional[str] = None,
                              goal_string: str = "", domain: str = "tabletop-manipulation") -> str:
        """PDDL problem for pddl/domain.pddl (TAMPanda's tabletop-manipulation domain)."""
        state = self.ground_state()
        cells = sorted(self.grid.cells)
        objects = [f"    {' '.join(cells)} - cell"]
        names = sorted(set(state["cylinders"]) | ({state["holding"]} if state["holding"] else set()))
        if names:
            objects.append(f"    {' '.join(names)} - cylinder")
        init = [f"    (adjacent {d} {c} {n})" for c, ds in self.grid.directional_adjacency.items()
                for d, n in ds.items()]
        occupied = set()
        for n, cs in state["cylinders"].items():
            for c in cs:
                init.append(f"    (occupied {c} {n})")
                occupied.add(c)
        init += [f"    (empty {c})" for c in cells if c not in occupied]
        init.append("    (gripper-empty)" if state["gripper_empty"] else f"    (holding {state['holding']})")
        problem = (f"(define (problem {problem_name})\n  (:domain {domain})\n\n  (:objects\n"
                   + "\n".join(objects) + "\n  )\n\n  (:init\n" + "\n".join(init)
                   + f"\n  )\n\n  (:goal (and\n    {goal_string}\n  ))\n)\n")
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_text(problem)
        return problem

    def init_from_pddl_state(self, pddl_state: str):
        """Place objects from the (occupied cell cylinder) atoms of a PDDL init section."""
        cyl = {}
        for cell, name in re.findall(r"\(occupied\s+(\S+)\s+(\S+)\)", pddl_state):
            cyl.setdefault(name, []).append(cell)
        self.set_from_grounded_state({"cylinders": cyl, "gripper_empty": True, "holding": None})

    # ---- sampling --------------------------------------------------------------------------------------
    def sample_random_state(self, n_cylinders: int = 5, seed: Optional[int] = None,
                            margin_cells: int = 1, allowed_cells: Optional[List[str]] = None):
        """Random scene: n cylinders at cell centres with ``margin_cells`` free cells around each."""
        rng = np.random.default_rng(seed)
        n = max(1, min(len(self.objects), n_cylinders))
        chosen = [str(x) for x in rng.choice(self.objects, n, replace=False)]
        free = set(allowed_cells or self.grid.cells)
        state = {"cylinders": {}, "gripper_empty": True, "holding": None}
        for name in chosen:
            options = sorted(free)
            rng.shuffle(options)
            if not options:
                print(f"Warning: no free cell for {name}")
                continue
            cell = options[0]
            state["cylinders"][name] = [cell]
            ix, iy = map(int, cell.split("_")[1:])
            for dx in range(-margin_cells, margin_cells + 1):
                for dy in range(-margin_cells, margin_cells + 1):
                    free.discard(f"cell_{ix + dx}_{iy + dy}")
        self.set_from_grounded_state(state)
        self.env.rest(0.3)
        return state
