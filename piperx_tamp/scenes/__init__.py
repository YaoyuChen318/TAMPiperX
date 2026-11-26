"""Scene construction (structure of TAMPanda's scenes package).

    templates/objects/*.xml   bundled object templates (phase 0)
    assets/                   YCB / GSO download + cache (phase 0)
    configs/*.json            scene descriptions for SceneBuilder.from_json (phase 1)
    base_robot.py             base robot XML: piper_x.xml + sensors + pads (phase 1)
    builder.py                SceneBuilder / ArmSceneBuilder (phases 2-4)
    registry.py               AssetRegistry: source -> template file (phase 3)
    reloader.py               SceneReloader (phase 5)
    physics.py                physical parameters and their sources
"""

from piperx_tamp.scenes.assets import AssetCache, GSODownloader, YCBDownloader
from piperx_tamp.scenes.base_robot import PIPERX_BASE_XML, ensure_base_xml
from piperx_tamp.scenes.builder import (
    CONFIGS_DIR, FIXED_CAMERAS, WRIST_CAMERA, ArmSceneBuilder, SceneBuilder, TabletopSceneBuilder,
    default_tabletop, load_config, mixed_tabletop, tennis_box_tabletop, ycb_tabletop,
)
from piperx_tamp.scenes.registry import (
    OBJECTS_DIR, TEMPLATES_DIR, AssetRegistry, available_objects, builtin_resources,
)
from piperx_tamp.scenes.reloader import SceneReloader

BIN_TEMPLATE = OBJECTS_DIR / "bin.xml"
TENNIS_BALL_TEMPLATE = OBJECTS_DIR / "tennis_ball.xml"
BLOCK_TEMPLATE = OBJECTS_DIR / "block.xml"
CUBOID_TEMPLATE = OBJECTS_DIR / "cuboid.xml"
TABLE_TEMPLATE = OBJECTS_DIR / "table.xml"
PLACE_PLATE_TEMPLATE = OBJECTS_DIR / "place_plate.xml"


def list_objects() -> dict:
    """{type name: source} of everything add_object() can create without add_resource()."""
    return available_objects()


__all__ = [
    "ArmSceneBuilder", "AssetCache", "AssetRegistry", "BIN_TEMPLATE", "BLOCK_TEMPLATE",
    "CONFIGS_DIR", "CUBOID_TEMPLATE", "FIXED_CAMERAS", "GSODownloader", "OBJECTS_DIR",
    "PIPERX_BASE_XML", "PLACE_PLATE_TEMPLATE", "SceneBuilder", "SceneReloader", "TABLE_TEMPLATE",
    "TEMPLATES_DIR", "TENNIS_BALL_TEMPLATE", "TabletopSceneBuilder", "WRIST_CAMERA",
    "YCBDownloader", "available_objects", "builtin_resources", "default_tabletop",
    "ensure_base_xml", "list_objects", "load_config", "mixed_tabletop", "tennis_box_tabletop", "ycb_tabletop",
]
