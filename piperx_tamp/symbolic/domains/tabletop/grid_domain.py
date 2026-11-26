"""Grid discretisation of the tabletop for PDDL planning (ported from TAMPanda, MIT).

Differences from TAMPanda: the PiPER X faces +x (Franka scenes face +y), so
the grid is placed by its centre in the robot base frame instead of being
aligned to the table's robot-facing edge.  The default centre and size cover
the region the arm reaches with top-down and side grasps.  Cell ids, the
4-way adjacency and the directional (north/east) adjacency are as in TAMPanda.
"""

from typing import Dict, Set, Tuple

import mujoco

from piperx_tamp.symbolic.base_domain import BaseDomain


class GridDomain(BaseDomain):
    def __init__(self, model: mujoco.MjModel, cell_size: float = 0.04,
                 working_area: Tuple[float, float] = (0.24, 0.40),
                 center: Tuple[float, float] = (0.33, 0.0),
                 grid_offset_x: float = 0.0, grid_offset_y: float = 0.0,
                 table_body_name: str = "table", table_geom_name: str = "table_top"):
        """
        Args:
            model:          MuJoCo model with the table.
            cell_size:      cell edge [m].
            working_area:   (size_x, size_y) of the grid [m].
            center:         grid centre (x, y) in the robot base frame [m].
            grid_offset_x/y: extra shift of the centre (TAMPanda's parameters).
            table_geom_name: geom whose top face is the table surface.
        """
        self.model = model
        self.cell_size = cell_size
        self.working_area = working_area
        self.center = center
        self.grid_offset_x, self.grid_offset_y = grid_offset_x, grid_offset_y
        self.table_body_name, self.table_geom_name = table_body_name, table_geom_name
        self._temp_data = mujoco.MjData(model)
        mujoco.mj_forward(model, self._temp_data)
        self.table_bounds = self._parse_table_geometry()
        self.table_height = self.table_bounds["table_height"]
        self.cells_x = int(round(working_area[0] / cell_size))
        self.cells_y = int(round(working_area[1] / cell_size))
        self.cells = self._generate_cells()
        self.adjacency = self._compute_adjacency()
        self.directional_adjacency = self._compute_directional_adjacency()

    def _parse_table_geometry(self) -> Dict[str, float]:
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, self.table_geom_name)
        if gid < 0:
            raise ValueError(f"Could not find '{self.table_geom_name}' geom in model")
        table_height = float(self._temp_data.geom_xpos[gid][2] + self.model.geom_size[gid][2])
        cx = self.center[0] + self.grid_offset_x
        cy = self.center[1] + self.grid_offset_y
        hx, hy = self.working_area[0] / 2, self.working_area[1] / 2
        return {"min_x": cx - hx, "max_x": cx + hx, "min_y": cy - hy, "max_y": cy + hy,
                "table_height": table_height}

    def _generate_cells(self) -> Dict[str, Dict]:
        b, s = self.table_bounds, self.cell_size
        cells = {}
        for ix in range(self.cells_x):
            for iy in range(self.cells_y):
                x0, y0 = b["min_x"] + ix * s, b["min_y"] + iy * s
                cells[f"cell_{ix}_{iy}"] = {"center": (x0 + s / 2, y0 + s / 2),
                                            "bounds": (x0, x0 + s, y0, y0 + s)}
        return cells

    def _compute_adjacency(self) -> Dict[str, Set[str]]:
        adj = {}
        for ix in range(self.cells_x):
            for iy in range(self.cells_y):
                n = set()
                for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    jx, jy = ix + dx, iy + dy
                    if 0 <= jx < self.cells_x and 0 <= jy < self.cells_y:
                        n.add(f"cell_{jx}_{jy}")
                adj[f"cell_{ix}_{iy}"] = n
        return adj

    def _compute_directional_adjacency(self) -> Dict[str, Dict[str, str]]:
        """{cell: {'north': cell (+y), 'east': cell (+x)}} (2-way, as in TAMPanda)."""
        adj = {}
        for ix in range(self.cells_x):
            for iy in range(self.cells_y):
                d = {}
                if iy + 1 < self.cells_y:
                    d["north"] = f"cell_{ix}_{iy + 1}"
                if ix + 1 < self.cells_x:
                    d["east"] = f"cell_{ix + 1}_{iy}"
                adj[f"cell_{ix}_{iy}"] = d
        return adj

    # ---- BaseDomain interface ------------------------------------------------------------------
    def get_domain_info(self) -> Dict:
        return {"grid_dimensions": (self.cells_x, self.cells_y),
                "total_cells": self.cells_x * self.cells_y, "cell_size": self.cell_size,
                "working_area": self.working_area, "center": self.center,
                "grid_offset_x": self.grid_offset_x, "grid_offset_y": self.grid_offset_y,
                "table_height": self.table_height, "table_bounds": self.table_bounds}

    def get_location_at_position(self, x: float, y: float):
        return self.get_cell_at_position(x, y)

    def get_location_center(self, location_id: str) -> Tuple[float, float]:
        return self.get_cell_center(location_id)

    # ---- TAMPanda names ----------------------------------------------------------------------------
    def get_cell_at_position(self, x: float, y: float):
        b = self.table_bounds
        if not (b["min_x"] <= x <= b["max_x"] and b["min_y"] <= y <= b["max_y"]):
            return None
        ix = min(int((x - b["min_x"]) / self.cell_size), self.cells_x - 1)
        iy = min(int((y - b["min_y"]) / self.cell_size), self.cells_y - 1)
        return f"cell_{ix}_{iy}"

    def get_cell_center(self, cell_id: str) -> Tuple[float, float]:
        return self.cells[cell_id]["center"]

    def get_cell_bounds(self, cell_id: str) -> Tuple[float, float, float, float]:
        return self.cells[cell_id]["bounds"]

    def get_grid_info(self) -> Dict:
        return self.get_domain_info()
