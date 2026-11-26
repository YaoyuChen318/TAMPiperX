"""Scene for the tabletop symbolic domain (ported from TAMPanda's make_symbolic_builder).

A pool of cylinders (15 thin, 10 medium, 5 thick, as in TAMPanda) parked
far away; StateManager places the ones a state uses.  Sizes are scaled to
the PiPER X (templates/objects/cylinder_*.xml).
"""

from piperx_tamp.scenes import ArmSceneBuilder

# 10-colour palette of TAMPanda's scene_symbolic.xml
COLORS = [
    [1.0, 0.2, 0.2, 1.0], [0.2, 1.0, 0.2, 1.0], [0.2, 0.2, 1.0, 1.0], [1.0, 1.0, 0.2, 1.0],
    [1.0, 0.2, 1.0, 1.0], [0.2, 1.0, 1.0, 1.0], [1.0, 0.5, 0.2, 1.0], [0.5, 0.2, 1.0, 1.0],
    [0.2, 1.0, 0.5, 1.0], [1.0, 0.8, 0.4, 1.0],
]


def make_symbolic_builder(n_thin: int = 15, n_medium: int = 10, n_thick: int = 5) -> ArmSceneBuilder:
    """Table + cylinder pool ``cylinder_0`` ... (thin, then medium, then thick), parked at x = 100."""
    b = ArmSceneBuilder()
    i = 0
    for kind, n in (("cylinder_thin", n_thin), ("cylinder_medium", n_medium), ("cylinder_thick", n_thick)):
        for _ in range(n):
            b.add_object(kind, [100.0, 0.3 * i, 50.0], name=f"cylinder_{i}", rgba=COLORS[i % len(COLORS)])
            i += 1
    return b
