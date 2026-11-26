import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp.environments import make_env  # noqa: E402
from piperx_tamp.scenes import TabletopSceneBuilder  # noqa: E402


@pytest.fixture
def env():
    e = make_env(ik="dls")
    e.rest(0.3)
    return e


@pytest.fixture
def wall_env():
    """Empty table with a wall between the two sides of the workspace."""
    b = TabletopSceneBuilder()
    b.add_box("wall", [0.12, 0.01, 0.12], [0.25, 0.0, 0.12], mass=5.0)
    return make_env(b, ik="dls")
