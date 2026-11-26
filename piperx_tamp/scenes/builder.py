"""Scene builder for the PiPER X (structure ported from TAMPanda's SceneBuilder, MIT).

Pipeline::

    phase 0  material     templates/objects/*.xml (body fragments);
                          YCB / GSO: assets/downloaders -> assets/cache.py
    phase 1  builder      ArmSceneBuilder()  (base = piper_x_tamp.xml, see base_robot.py)
                          or SceneBuilder.from_json("configs/....json")
    phase 2  register     add_resource(type, source) -> self._resources
                          add_object(type, pos, ...)  -> self._objects   (ObjectSpec)
                          add_camera / add_camera_orbit -> self._cameras (CameraSpec)
                          set_option / set_flag / add_numeric
    phase 3  build_xml()  include robot -> option -> visual -> asset -> worldbody
                          -> each object: registry resolves the source, the template
                             is read and instantiated (renamed, placed, recoloured)
                          -> contact: base/table exclude, bouncy pairs (piperx_impact)
    phase 4  build_env()  write a temporary file next to the base XML, load it,
                          delete it; objects given without z are first compiled
                          once and then set down on the table
    phase 5  runtime      env.set_object_pose(); SceneReloader (reloader.py)

Differences from TAMPanda: the base robot carries sensors and finger pads;
objects may omit z ("rest on the table"); templates may mark a geom with
``piperx_impact="timeconst dampratio"`` to get bouncy contacts with the
surfaces (tennis ball); YCB objects use their real mass (assets/downloaders/ycb.py).
"""

import copy
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from piperx_tamp.robot import piperx_spec as spec
from piperx_tamp.scenes import physics
from piperx_tamp.scenes.base_robot import (  # noqa: F401  (re-exported names)
    FIXED_CAMERAS, FT_SITE, PIPERX_BASE_XML, TOUCH_SENSORS, WRIST_CAMERA, WRIST_FORCE,
    WRIST_TORQUE, ensure_base_xml, look_at_quat,
)
from piperx_tamp.scenes.registry import AssetRegistry, available_objects

CONFIGS_DIR = Path(__file__).parent / "configs"
DEFAULT_SAVE_XML = spec.GENERATED_DIR / "tabletop.xml"
IMPACT_ATTR = "piperx_impact"
_REST_GAP = 0.0005          # objects set down on the table start 0.5 mm above it


def _fmt(v: Sequence[float]) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def _euler_xyz_to_quat(euler_deg: Sequence[float]) -> List[float]:
    """Intrinsic XYZ Euler angles (degrees) -> quaternion [w, x, y, z]."""
    rx, ry, rz = (math.radians(e) for e in euler_deg)
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    return [cx * cy * cz + sx * sy * sz, sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz]


def _orbit_pos(target, distance, elevation, azimuth) -> List[float]:
    el, az = math.radians(elevation), math.radians(azimuth)
    return [target[0] + distance * math.cos(el) * math.cos(az),
            target[1] + distance * math.cos(el) * math.sin(az),
            target[2] + distance * math.sin(el)]


def collision_vertices(model: mujoco.MjModel, body: str) -> np.ndarray:
    """Vertices of the body's collision geoms (meshes / primitive boxes) in the body frame."""
    b = model.body(body).id
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != b or (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0):
            continue
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, model.geom_quat[g])
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        else:
            h = model.geom_size[g]
            h = {mujoco.mjtGeom.mjGEOM_BOX: h[:3], mujoco.mjtGeom.mjGEOM_SPHERE: np.full(3, h[0])
                 }.get(model.geom_type[g], np.array([h[0], h[0], h[1]]))
            v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
        pts.append(v @ R.reshape(3, 3).T + model.geom_pos[g])
    return np.vstack(pts)


@dataclass
class ObjectSpec:
    type_name: str
    name: str
    pos: List[Optional[float]]          # [x, y, z]; z None = set down on the table
    quat: List[float]                   # [w, x, y, z]
    rgba: Optional[List[float]] = None  # applied to the template's named geoms


@dataclass
class CameraSpec:
    name: str
    fovy: float = 58.0
    pos: Optional[List[float]] = None
    quat: Optional[List[float]] = None
    xyaxes: Optional[str] = None
    target: Optional[Union[List[float], str]] = None   # look-at point, or body for orbit
    distance: Optional[float] = None
    elevation: float = 30.0
    azimuth: float = 0.0


class SceneBuilder:
    """Builds a MuJoCo scene from a base robot XML, resources and object instances."""

    def __init__(self, base: Union[str, Path]):
        self._base = Path(base)
        self._resources: Dict[str, Union[str, dict]] = {}
        self._objects: List[ObjectSpec] = []
        self._cameras: List[CameraSpec] = []
        self._options: dict = {}
        self._option_flags: dict = {}
        self._custom_numerics: dict = {}
        self._type_counters: Dict[str, int] = {}
        self._registry_base: Path = Path.cwd()
        self.support_z: float = 0.0        # height objects without z are set down on
        self.floor_z: float = 0.0

    # ---- phase 1: from JSON ------------------------------------------------------------------
    @classmethod
    def from_json(cls, path: Union[str, Path], **kwargs) -> "SceneBuilder":
        """Load a scene description.

        Keys: ``base`` (path, default the PiPER X base), ``table`` (bool),
        ``resources`` {type: source}, ``objects`` [{type, pos [x, y(, z)], name,
        euler (deg) | quat | yaw (deg), rgba}], ``cameras``, ``options``,
        ``option_flags``.  Paths are relative to the JSON file.
        """
        path = Path(path).resolve()
        desc = json.loads(path.read_text())
        if cls is SceneBuilder:
            cls = ArmSceneBuilder
        init = dict(kwargs)
        if "base" in desc:
            init["base"] = (path.parent / desc["base"]).resolve()
        if "table" in desc and issubclass(cls, ArmSceneBuilder):
            init.setdefault("table", desc["table"])
        b = cls(**init)
        b._registry_base = path.parent
        for name, source in desc.get("resources", {}).items():
            b.add_resource(name, source)
        for obj in desc.get("objects", []):
            obj = dict(obj)
            yaw = obj.pop("yaw", None)
            euler = obj.pop("euler", None)
            if yaw is not None:
                euler = [0.0, 0.0, yaw]
            b.add_object(obj.pop("type"), obj.pop("pos"), name=obj.pop("name", None),
                         euler=euler, quat=obj.pop("quat", None), rgba=obj.pop("rgba", None))
        for cam in desc.get("cameras", []):
            cam = dict(cam)
            name = cam.pop("name")
            if "distance" in cam:
                b.add_camera_orbit(name, **cam)
            else:
                b.add_camera(name, **cam)
        b._options.update(desc.get("options", {}))
        b._option_flags.update(desc.get("option_flags", {}))
        return b

    # ---- phase 2: registration -------------------------------------------------------------------
    def add_resource(self, name: str, source: Union[str, dict]):
        """Register an object type (see registry.py for the source forms)."""
        self._resources[name] = source
        return self

    def add_object(self, type_name: str, pos: Sequence[Optional[float]], *, name: str = None,
                   euler: Sequence[float] = None, quat: Sequence[float] = None,
                   rgba: Sequence[float] = None):
        """Add one instance of a registered type.

        ``pos`` = [x, y, z] or [x, y] / [x, y, None] to set it down on the table.
        Unregistered types are looked up among the bundled templates and the
        cached YCB objects and registered automatically.
        """
        if type_name not in self._resources:
            known = available_objects()
            if type_name not in known:
                raise ValueError(f"Unknown resource {type_name!r}: register it with add_resource(); "
                                 f"available: {sorted(known)}")
            self._resources[type_name] = known[type_name]
        if euler is not None and quat is not None:
            raise ValueError("Specify either euler or quat, not both.")
        if name is None:
            n = self._type_counters.get(type_name, 0)
            name = type_name if n == 0 else f"{type_name}_{n}"
            self._type_counters[type_name] = n + 1
        pos = list(pos) + [None] * (3 - len(pos))
        quat = _euler_xyz_to_quat(euler) if euler is not None else list(quat or [1, 0, 0, 0])
        self._objects.append(ObjectSpec(type_name, name, pos, list(quat),
                                        list(rgba) if rgba is not None else None))
        return self

    def remove_object(self, name: str):
        self._objects = [o for o in self._objects if o.name != name]
        return self

    @property
    def objects(self) -> List[ObjectSpec]:
        return list(self._objects)

    def add_camera(self, name: str, *, pos: Sequence[float], target: Sequence[float] = None,
                   fovy: float = 58.0, xyaxes: str = None, quat: Sequence[float] = None):
        """Camera at ``pos`` looking at ``target`` (or with explicit xyaxes / quat)."""
        self._cameras.append(CameraSpec(name, fovy, list(pos), list(quat) if quat else None,
                                        xyaxes, list(target) if target is not None else None))
        return self

    def add_camera_orbit(self, name: str, *, target, distance: float, elevation: float = 30.0,
                         azimuth: float = 0.0, fovy: float = 58.0):
        """Camera on a sphere around a point or a body (a body name makes it track the body)."""
        self._cameras.append(CameraSpec(name, fovy, target=target, distance=distance,
                                        elevation=elevation, azimuth=azimuth))
        return self

    def set_option(self, **attrs):
        self._options.update(attrs)
        return self

    def set_flag(self, **flags):
        self._option_flags.update(flags)
        return self

    def add_numeric(self, name: str, data):
        self._custom_numerics[name] = data
        return self

    # ---- phase 3: XML ---------------------------------------------------------------------------------
    def _load_template(self, source) -> Tuple[ET.Element, Optional[Path]]:
        """(element, path): a <body> fragment (path None for inline) or a full <mujoco> document."""
        if isinstance(source, dict) and source.get("type") == "inline":
            text, path = source["xml"], None
        else:
            path = AssetRegistry(self._registry_base).resolve(source)
            text = path.read_text()
        stripped = text.strip()
        if stripped.startswith("<mujoco") or stripped.startswith("<?xml"):
            return ET.fromstring(text), path
        wrapper = ET.fromstring(f"<_root>{text}</_root>")
        bodies = [c for c in wrapper if c.tag == "body"]
        if len(bodies) != 1:
            raise ValueError(f"Template {path or 'inline'} must contain exactly one <body>, "
                             f"found {len(bodies)}")
        return bodies[0], None

    @staticmethod
    def _extract_from_full_mjcf(root: ET.Element, xml_dir: Path, prefix: str):
        """Namespace a full MJCF document (YCB / GSO): body + assets, absolute file paths."""
        meshdir = xml_dir
        compiler = root.find("compiler")
        if compiler is not None and "meshdir" in compiler.attrib:
            md = Path(compiler.attrib["meshdir"])
            meshdir = md if md.is_absolute() else (xml_dir / md).resolve()
        name_map, assets = {}, []
        asset_elem = root.find("asset")
        if asset_elem is not None:
            for child in asset_elem:
                if child.get("name"):
                    name_map[child.get("name")] = f"{prefix}_{child.get('name')}"
            for child in asset_elem:
                el = copy.deepcopy(child)
                if "file" in el.attrib and not Path(el.attrib["file"]).is_absolute():
                    el.attrib["file"] = str((meshdir / el.attrib["file"]).resolve())
                if el.get("name"):
                    el.set("name", name_map[el.get("name")])
                for ref in ("texture", "mesh", "material"):
                    if el.get(ref, "") in name_map:
                        el.set(ref, name_map[el.get(ref)])
                assets.append(el)
        worldbody = root.find("worldbody")
        bodies = [e for e in worldbody if e.tag == "body"] if worldbody is not None else []
        if not bodies:
            raise ValueError("Full MJCF document has no <worldbody><body>")
        body = copy.deepcopy(bodies[0])
        for elem in body.iter():
            for ref in ("mesh", "material", "texture"):
                if elem.get(ref, "") in name_map:
                    elem.set(ref, name_map[elem.get(ref)])
            if elem.get("name"):
                elem.set("name", f"{prefix}_{elem.get('name')}")
        free = [c for c in body if (c.tag == "joint" and c.get("type") == "free") or c.tag == "freejoint"]
        for fj in free:
            fj.set("name", f"{prefix}_freejoint")
        if not free:
            body.insert(0, ET.Element("freejoint", name=f"{prefix}_freejoint"))
        return body, assets

    def _instantiate_object(self, o: ObjectSpec, z: float):
        """(body element, extra assets, impact geoms [(geom, solref, friction)])."""
        raw, path = self._load_template(self._resources[o.type_name])
        if raw.tag == "mujoco":
            body, assets = self._extract_from_full_mjcf(raw, path.parent, o.name)
        else:
            body, assets = copy.deepcopy(raw), []
            for elem in body.iter():
                if elem is not body and elem.get("name", "").startswith("_"):
                    elem.set("name", f"{o.name}{elem.get('name')}")
        body.set("name", o.name)
        body.set("pos", _fmt([o.pos[0], o.pos[1], z]))
        body.set("quat", _fmt(o.quat))
        impacts = []
        for elem in body.iter("geom"):
            if o.rgba is not None and elem.get("name") and elem.get("contype") != "0":
                elem.set("rgba", _fmt(o.rgba))
            if IMPACT_ATTR in elem.attrib:
                impacts.append((elem.get("name"), elem.attrib.pop(IMPACT_ATTR), elem.get("friction")))
        return body, assets, impacts

    def build_xml(self, z_override: Optional[Dict[str, float]] = None) -> str:
        """The full scene MJCF.  It <include>s the base, so it must be loaded next to it."""
        z_override = z_override or {}
        root = ET.Element("mujoco", model="piper_x scene")
        ET.SubElement(root, "include", file=self._base.name)
        ET.SubElement(root, "statistic", center="0.25 0 0.1", extent="0.9")
        if self._options or self._option_flags:
            opt = ET.SubElement(root, "option", **{k: str(v) for k, v in self._options.items()})
            for k, v in self._option_flags.items():
                ET.SubElement(opt, "flag", **{k: str(v)})
        if self._custom_numerics:
            custom = ET.SubElement(root, "custom")
            for k, v in self._custom_numerics.items():
                ET.SubElement(custom, "numeric", name=k, data=str(v))

        visual = ET.SubElement(root, "visual")
        ET.SubElement(visual, "headlight", diffuse="0.6 0.6 0.6", ambient="0.3 0.3 0.3",
                      specular="0 0 0")
        ET.SubElement(visual, "global", azimuth="150", elevation="-25", offwidth="1280",
                      offheight="960")

        asset = ET.SubElement(root, "asset")
        ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.3 0.5 0.7",
                      rgb2="0 0 0", width="512", height="3072")
        ET.SubElement(asset, "texture", type="2d", name="groundplane", builtin="checker",
                      mark="edge", rgb1="0.2 0.3 0.4", rgb2="0.1 0.2 0.3",
                      markrgb="0.8 0.8 0.8", width="300", height="300")
        ET.SubElement(asset, "material", name="groundplane", texture="groundplane",
                      texuniform="true", texrepeat="5 5", reflectance="0.2")

        worldbody = ET.SubElement(root, "worldbody")
        ET.SubElement(worldbody, "light", pos="0.3 0 1.5", dir="0 0 -1", directional="true")
        ET.SubElement(worldbody, "light", pos="1 -1 1.2", dir="-0.6 0.6 -0.6",
                      diffuse="0.3 0.3 0.3")
        ET.SubElement(worldbody, "geom", name="floor", type="plane", size="0 0 0.05",
                      pos=_fmt([0, 0, self.floor_z]), material="groundplane")
        for cam in self._cameras:
            ET.SubElement(worldbody, "camera", **self._camera_attrs(cam))

        impacts, surfaces = [], ["floor"]
        for o in self._objects:
            z = z_override.get(o.name, o.pos[2] if o.pos[2] is not None else self.support_z + 0.5)
            body, assets, imp = self._instantiate_object(o, z)
            worldbody.append(body)
            asset.extend(assets)
            impacts += imp
            if not imp:
                surfaces += [g.get("name") for g in body.iter("geom")
                             if g.get("name") and g.get("contype") != "0"
                             and g.get("conaffinity") != "0"]

        contact = ET.Element("contact")
        self._add_contact_extras(contact)
        for geom, solref, friction in impacts:
            mu, spin, roll = (friction or "1 0.005 0.0001").split()
            for s in surfaces:
                ET.SubElement(contact, "pair", geom1=geom, geom2=s, condim="6",
                              friction=f"{mu} {mu} {spin} {roll} {roll}", solref=solref,
                              solimp=_fmt(physics.TENNIS_BALL_IMPACT_SOLIMP))
        if len(contact):
            root.append(contact)
        ET.indent(root, space="  ")
        return ET.tostring(root, encoding="unicode")

    def _camera_attrs(self, c: CameraSpec) -> dict:
        attrs = {"name": c.name, "fovy": str(c.fovy)}
        if c.distance is not None:                         # orbit
            if isinstance(c.target, str):
                p = next(o.pos for o in self._objects if o.name == c.target)
                tgt = [p[0], p[1], p[2] if p[2] is not None else self.support_z]
                attrs["mode"], attrs["target"] = "targetbody", c.target
            else:
                tgt = list(c.target)
            pos = _orbit_pos(tgt, c.distance, c.elevation, c.azimuth)
            attrs["pos"] = _fmt(pos)
            if not isinstance(c.target, str):
                attrs["quat"] = _fmt(look_at_quat(pos, tgt))
            return attrs
        attrs["pos"] = _fmt(c.pos)
        if c.xyaxes:
            attrs["xyaxes"] = c.xyaxes
        elif c.quat:
            attrs["quat"] = _fmt(c.quat)
        elif c.target is not None:
            attrs["quat"] = _fmt(look_at_quat(c.pos, c.target))
        return attrs

    def _add_contact_extras(self, contact: ET.Element):
        """Subclass hook: extra <contact> children (excludes, pairs)."""

    # ---- phase 4: load ----------------------------------------------------------------------------------
    def _compile(self, xml: str) -> mujoco.MjModel:
        """Write next to the base XML (include + mesh paths), load, delete."""
        fd, tmp = tempfile.mkstemp(suffix=".xml", dir=self._base.parent)
        try:
            with os.fdopen(fd, "w") as f:
                f.write(xml)
            return mujoco.MjModel.from_xml_path(tmp)
        finally:
            os.unlink(tmp)

    def _rest_heights(self) -> Dict[str, float]:
        """z for every object given without one: lowest collision point on support_z."""
        pending = [o for o in self._objects if o.pos[2] is None]
        if not pending:
            return {}
        model = self._compile(self.build_xml())
        out = {}
        for o in pending:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, np.asarray(o.quat, float))
            lowest = (collision_vertices(model, o.name) @ R.reshape(3, 3).T)[:, 2].min()
            out[o.name] = self.support_z - lowest + _REST_GAP
        return out

    def build(self, save_xml: Optional[Union[str, Path]] = DEFAULT_SAVE_XML):
        """Compile the scene -> (MjModel, saved XML path or None).

        ``save_xml`` keeps a copy for the MuJoCo viewer (default
        piper_x_mj/generated/tabletop.xml); it must stay next to the base XML
        so the include and mesh paths resolve.
        """
        xml = self.build_xml(self._rest_heights())
        model = self._compile(xml)
        path = None
        if save_xml:
            path = Path(save_xml)
            path.write_text(xml)
        return model, path

    def _default_env_class(self):
        raise TypeError("Use ArmSceneBuilder, or pass env_class= explicitly.")

    def build_env(self, env_class=None, save_xml=DEFAULT_SAVE_XML, **kwargs):
        """Build the scene and return a ready environment (kwargs go to the env)."""
        env_class = env_class or self._default_env_class()
        model, _ = self.build(save_xml)
        return env_class(model, **kwargs)


class ArmSceneBuilder(SceneBuilder):
    """PiPER X on a table (base = piper_x_tamp.xml) with three fixed cameras.

    The table top is z = 0 (robot base frame); objects given without z are
    set down on it.  Default env: PiperXEnv.
    """

    def __init__(self, base: Union[str, Path] = None, table: bool = True,
                 table_pos: Sequence[float] = (0.25, 0.0, 0.0), cameras: bool = True,
                 wrist_camera: bool = True):
        super().__init__(base or ensure_base_xml(wrist_camera=wrist_camera))
        if table:
            self.add_object("table", list(table_pos), name="table")
            self.floor_z = table_pos[2] - 0.75
        if cameras:
            self.add_camera("top_camera", pos=[0.28, 0.0, 0.95], target=[0.28, 0.0, 0.0])
            self.add_camera("front_camera", pos=[0.95, 0.0, 0.45], target=[0.28, 0.0, 0.0])
            self.add_camera("side_camera", pos=[0.30, -0.75, 0.45], target=[0.28, 0.0, 0.0])

    def _add_contact_extras(self, contact: ET.Element):
        if any(o.name == "table" for o in self._objects):
            ET.SubElement(contact, "exclude", body1=spec.BASE_BODY, body2="table")

    def _default_env_class(self):
        from piperx_tamp.environments.piperx_env import PiperXEnv
        return PiperXEnv

    # ---- parametric objects (inline templates) ------------------------------------------------------
    def _inline(self, name: str, body_xml: str, pos, yaw_deg: float):
        rtype = f"inline:{name}"
        self.add_resource(rtype, {"type": "inline", "xml": body_xml})
        return self.add_object(rtype, pos, name=name, euler=[0, 0, yaw_deg])

    @staticmethod
    def _contact_attrs(material: str, rolling: float = physics.ROLLING_FRICTION) -> str:
        mu, spin, roll = physics.object_friction(material, rolling)
        return (f'friction="{mu} {spin} {roll}" condim="4" solref="{_fmt(physics.CONTACT_SOLREF)}" '
                f'solimp="{_fmt(physics.CONTACT_SOLIMP)}"')

    def add_box(self, name, half_size, pos, yaw=0.0, rgba=(0.8, 0.2, 0.2, 1.0), mass=0.05,
                material="wood"):
        """Free box of any size (``yaw`` in radians; ``pos`` = centre, z None = on the table)."""
        xml = (f'<body><joint name="_freejoint" type="free"/>'
               f'<geom name="_geom" type="box" size="{_fmt(half_size)}" mass="{mass}" '
               f'rgba="{_fmt(rgba)}" {self._contact_attrs(material)}/></body>')
        return self._inline(name, xml, pos, math.degrees(yaw))

    def add_open_box(self, name, outer=(0.20, 0.20, 0.10), pos=(0.28, -0.20), yaw=0.0,
                     wall=physics.CARDBOARD_THICKNESS, mass=None, material="cardboard",
                     rgba=(0.72, 0.55, 0.35, 1.0)):
        """Open-top box of any size (the "bin" template is the 20 x 20 x 10 cm one)."""
        lx, ly, h = outer
        t = wall
        total = lx * ly + 2 * (lx + ly) * h
        mass = total * physics.CARDBOARD_AREAL_DENSITY if mass is None else mass
        parts = [((lx / 2, ly / 2, t / 2), (0, 0, t / 2), lx * ly)]
        parts += [((t / 2, ly / 2, h / 2), (sx * (lx - t) / 2, 0, h / 2), ly * h) for sx in (-1, 1)]
        parts += [((lx / 2 - t, t / 2, h / 2), (0, sy * (ly - t) / 2, h / 2), lx * h)
                  for sy in (-1, 1)]
        geoms = "".join(
            f'<geom name="_part{i}" type="box" size="{_fmt(hs)}" pos="{_fmt(p)}" '
            f'mass="{mass * a / total:.6g}" rgba="{_fmt(rgba)}" {self._contact_attrs(material)}/>'
            for i, (hs, p, a) in enumerate(parts))
        return self._inline(name, f'<body><joint name="_freejoint" type="free"/>{geoms}</body>',
                            [pos[0], pos[1], 0.0], math.degrees(yaw))


# backward-compatible name
TabletopSceneBuilder = ArmSceneBuilder


# ---- preset scenes (configs/*.json) ------------------------------------------------------------------

def load_config(name: str, **kwargs) -> ArmSceneBuilder:
    """``name`` = a file in configs/ (without .json) or a path to a JSON file."""
    path = Path(name)
    if not path.suffix:
        path = CONFIGS_DIR / f"{name}.json"
    return ArmSceneBuilder.from_json(path, **kwargs)


def default_tabletop(**kwargs) -> ArmSceneBuilder:
    """Three blocks in front of the robot and a grey place plate on its left."""
    return load_config("blocks_tabletop", **kwargs)


def ycb_tabletop(**kwargs) -> ArmSceneBuilder:
    """Six YCB objects and the place plate."""
    return load_config("ycb_tabletop", **kwargs)


def mixed_tabletop(**kwargs) -> ArmSceneBuilder:
    """Blocks + tennis ball and bin + six YCB objects + place plate on one table."""
    return load_config("mixed_tabletop", **kwargs)


def tennis_box_tabletop(box_height: float = 0.10, **kwargs) -> ArmSceneBuilder:
    """A 20 x 20 cm open cardboard box ("bin") and a tennis ball next to it."""
    b = load_config("tennis_box", **kwargs)
    if abs(box_height - 0.10) > 1e-9:        # non-standard height: parametric box instead
        b.remove_object("paper_box")
        b.add_open_box("paper_box", outer=(0.20, 0.20, box_height), pos=(0.28, -0.20))
    return b
