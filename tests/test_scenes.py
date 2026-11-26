"""Scene pipeline: templates, registry, JSON configs, building, reloading."""
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from piperx_tamp.scenes import (
    OBJECTS_DIR, ArmSceneBuilder, SceneReloader, available_objects, load_config, physics,
)


def _geom(template, name="_geom"):
    body = ET.fromstring(f"<r>{(OBJECTS_DIR / template).read_text()}</r>").find("body")
    return next(g for g in body.iter("geom") if g.get("name") == name)


def _floats(s):
    return [float(x) for x in s.split()]


def test_templates_match_physics():
    ball = _geom("tennis_ball.xml")
    assert float(ball.get("size")) == physics.TENNIS_BALL_RADIUS
    assert float(ball.get("mass")) == physics.TENNIS_BALL_MASS
    assert _floats(ball.get("friction")) == list(physics.object_friction("felt", physics.TENNIS_BALL_ROLLING))
    assert _floats(ball.get("piperx_impact")) == list(physics.TENNIS_BALL_IMPACT_SOLREF)
    floor = _geom("bin.xml", "_part0")
    assert _floats(floor.get("friction")) == list(physics.object_friction("cardboard"))
    assert 2 * _floats(floor.get("size"))[2] == pytest.approx(physics.CARDBOARD_THICKNESS)
    for t in ("tennis_ball.xml", "block.xml", "cuboid.xml"):
        g = _geom(t)
        assert _floats(g.get("solref")) == physics.CONTACT_SOLREF
        assert _floats(g.get("solimp")) == physics.CONTACT_SOLIMP


def test_registry_lists_builtins_and_cached_ycb():
    objs = available_objects()
    for name in ("table", "bin", "tennis_ball", "block", "place_plate"):
        assert objs[name]["type"] == "builtin"
    assert objs.get("mug", {}).get("type") == "ycb"


def test_objects_without_z_rest_on_the_table():
    b = ArmSceneBuilder()
    b.add_object("bin", [0.28, -0.20])
    b.add_object("tennis_ball", [0.30, 0.10])
    b.add_object("mug", [0.40, 0.0], euler=[0, 0, 30])
    env = b.build_env(save_xml=None)
    for name in ("bin", "tennis_ball", "mug"):
        assert abs(env.object_lowest_z(name) - 0.0005) < 1e-4
    assert env.model.body("mug").mass[0] == pytest.approx(physics.YCB_MASSES["mug"], rel=1e-4)
    # bouncy pairs of the ball with every other surface: floor, table top,
    # 5 bin parts, 5 mug collision pieces
    assert env.model.npair == 12


def test_json_config_and_custom_template(tmp_path):
    tpl = tmp_path / "my_cylinder.xml"
    tpl.write_text('<body><joint name="_freejoint" type="free"/>'
                   '<geom name="_geom" type="cylinder" size="0.02 0.04" mass="0.1"/></body>')
    cfg = tmp_path / "scene.json"
    cfg.write_text(json.dumps({
        "resources": {"cyl": "my_cylinder.xml"},
        "objects": [{"type": "cyl", "name": "c1", "pos": [0.3, 0.1]},
                    {"type": "cyl", "pos": [0.3, -0.1, 0.2], "yaw": 45, "rgba": [1, 0, 0, 1]}],
        "options": {"timestep": 0.002},
    }))
    env = load_config(str(cfg)).build_env(save_xml=None)
    assert set(env.object_names()) == {"c1", "cyl"}
    assert env.object_pose("cyl")[0][2] == pytest.approx(0.2)
    assert abs(env.object_lowest_z("c1") - 0.0005) < 1e-4


def test_reloader_keeps_state():
    b = load_config("tennis_box")
    env = b.build_env(save_xml=None)
    env.reset(np.array([0.3, 1.2, -1.0, 0.5, 0.0, 0.2]))   # reset() also resets the objects
    env.set_object_pose("tennis_ball", [0.35, 0.05, 0.0335])
    b.add_object("block", [0.40, 0.15])
    new = SceneReloader().reload(env, b, save_xml=None)
    assert "block" in new.object_names()
    np.testing.assert_allclose(new.object_pose("tennis_ball")[0], [0.35, 0.05, 0.0335], atol=1e-9)
    np.testing.assert_allclose(new.arm_q, [0.3, 1.2, -1.0, 0.5, 0.0, 0.2], atol=1e-9)


def test_mixed_tabletop_has_everything_without_overlaps():
    import mujoco
    from piperx_tamp.scenes import mixed_tabletop
    env = mixed_tabletop().build_env(save_xml=None)
    names = set(env.object_names())
    assert {"paper_box", "tennis_ball", "red_block", "green_block", "blue_box", "mug",
            "tomato_soup_can", "gelatin_box", "potted_meat_can", "mustard_bottle", "sugar_box"} <= names
    m, d = env.model, env.data
    mujoco.mj_forward(m, d)
    bodies = {m.body(n).id for n in names}
    for c in d.contact[:d.ncon]:          # objects only touch the table at the start
        assert not (m.geom_bodyid[c.geom1] in bodies and m.geom_bodyid[c.geom2] in bodies)
