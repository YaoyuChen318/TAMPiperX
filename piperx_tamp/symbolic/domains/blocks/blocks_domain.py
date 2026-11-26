"""Blocks-world domain with a continuous working area (ported from TAMPanda, MIT).

No discretisation: blocks keep continuous xy inside a rectangle on the table.
The PiPER X faces +x, so the area is placed by its centre in the robot base
frame (TAMPanda aligns it with the table edge facing its robot).
"""

from typing import Any, Dict, Tuple

import mujoco

from piperx_tamp.symbolic.base_domain import BaseDomain


class BlocksDomain(BaseDomain):
    def __init__(self, model: mujoco.MjModel, working_area: Tuple[float, float] = (0.24, 0.40),
                 center: Tuple[float, float] = (0.33, 0.0), offset_x: float = 0.0, offset_y: float = 0.0,
                 table_body_name: str = "table", table_geom_name: str = "table_top"):
        self.model = model
        self.working_area = working_area
        self.center = center
        self.offset_x, self.offset_y = offset_x, offset_y
        self.table_body_name, self.table_geom_name = table_body_name, table_geom_name
        self._temp_data = mujoco.MjData(model)
        mujoco.mj_forward(model, self._temp_data)
        self.table_bounds = self._parse_table_geometry()
        self.table_height = self.table_bounds["table_height"]

    def _parse_table_geometry(self) -> Dict[str, float]:
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, self.table_geom_name)
        if gid < 0:
            raise ValueError(f"Could not find '{self.table_geom_name}' geom in model")
        cx, cy = self.center[0] + self.offset_x, self.center[1] + self.offset_y
        hx, hy = self.working_area[0] / 2, self.working_area[1] / 2
        return {"min_x": cx - hx, "max_x": cx + hx, "min_y": cy - hy, "max_y": cy + hy,
                "table_height": float(self._temp_data.geom_xpos[gid][2] + self.model.geom_size[gid][2])}

    def get_working_bounds(self) -> Dict[str, float]:
        return self.table_bounds.copy()

    def is_in_bounds(self, x: float, y: float) -> bool:
        b = self.table_bounds
        return b["min_x"] <= x <= b["max_x"] and b["min_y"] <= y <= b["max_y"]

    def get_domain_info(self) -> Dict[str, Any]:
        return {"type": "blocks_world", "working_area": self.working_area, "center": self.center,
                "offset_x": self.offset_x, "offset_y": self.offset_y,
                "table_bounds": self.table_bounds, "table_height": self.table_height}

    def get_location_at_position(self, x: float, y: float) -> str:
        if not self.is_in_bounds(x, y):
            raise ValueError(f"Position ({x:.3f}, {y:.3f}) is outside working bounds")
        return f"pos_{int(round(x * 1000))}_{int(round(y * 1000))}"

    def get_location_center(self, location_id: str) -> Tuple[float, float]:
        if not location_id.startswith("pos_"):
            raise ValueError(f"Invalid location ID format: {location_id}")
        try:
            _, x_mm, y_mm = location_id.split("_")
            return int(x_mm) / 1000.0, int(y_mm) / 1000.0
        except ValueError as e:
            raise ValueError(f"Cannot parse location ID: {location_id}") from e
