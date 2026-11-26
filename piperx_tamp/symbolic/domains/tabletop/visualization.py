"""Grid-state plot for the tabletop domain (ported from TAMPanda, MIT).

The robot base is at the origin and faces +x; the plot shows x up and y to
the left, as seen from above with the robot at the bottom.
"""

from typing import Optional

import matplotlib
matplotlib.use("Agg")     # non-interactive: works under mjpython too
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from piperx_tamp.symbolic.domains.tabletop.state_manager import StateManager  # noqa: E402


def visualize_grid_state(state_manager: StateManager, save_path: Optional[str] = None,
                         title: str = "Grid State", figsize: tuple = (8, 6),
                         target_cylinder: Optional[str] = None, target_cell: Optional[str] = None,
                         state: Optional[dict] = None):
    """Draw the grid, occupied cells and cylinders (colours from the model)."""
    grid = state_manager.grid
    state = state or state_manager.ground_state()
    m = state_manager.model
    fig, ax = plt.subplots(figsize=figsize)

    def xy(x, y):                          # robot frame -> plot (y left, x up)
        return -y, x

    for cell, info in grid.cells.items():
        x0, x1, y0, y1 = info["bounds"]
        ax.add_patch(patches.Rectangle(xy(x0, y1), y1 - y0, x1 - x0, linewidth=0.5,
                                       edgecolor="gray", facecolor="white", alpha=0.3))
    if target_cell is not None:
        x0, x1, y0, y1 = grid.cells[target_cell]["bounds"]
        ax.add_patch(patches.Rectangle(xy(x0, y1), y1 - y0, x1 - x0, linewidth=2,
                                       edgecolor="black", facecolor="none", linestyle="--"))

    for name, cells in state["cylinders"].items():
        g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(name).id)
        color = tuple(m.geom_rgba[g][:3])
        for c in cells:
            x0, x1, y0, y1 = grid.cells[c]["bounds"]
            ax.add_patch(patches.Rectangle(xy(x0, y1), y1 - y0, x1 - x0, linewidth=0.5,
                                           edgecolor="gray", facecolor=color, alpha=0.4))
        cx = float(np.mean([grid.cells[c]["center"][0] for c in cells]))
        cy = float(np.mean([grid.cells[c]["center"][1] for c in cells]))
        r = state_manager.specs[name][0]
        target = name == target_cylinder
        ax.add_patch(patches.Circle(xy(cx, cy), r, linewidth=4 if target else 2,
                                    edgecolor="black" if target else color,
                                    facecolor=color if target else "none", alpha=0.8))
        if target:
            ax.plot(*xy(cx, cy), marker="*", markersize=15, color="black")
        ax.text(*xy(cx, cy + 0.0), "\n\n" + name.split("_")[-1], ha="center", va="top",
                fontsize=8, fontweight="bold")

    b = grid.table_bounds
    ax.set_xlim(-b["max_y"] - 0.01, -b["min_y"] + 0.01)
    ax.set_ylim(b["min_x"] - 0.01, b["max_x"] + 0.01)
    ax.set_aspect("equal")
    ax.set_xlabel("-y (m)   (robot frame; robot below the plot)")
    ax.set_ylabel("x (m)")
    ax.set_title(title)
    held = state.get("holding")
    ax.text(0.02, 0.98, f"Grid: {grid.cells_x}x{grid.cells_y} cells ({grid.cell_size * 100:.1f} cm)\n"
                        f"Cylinders: {len(state['cylinders'])}\n"
                        f"Gripper: {'holding ' + held if held else 'empty'}",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig, ax
