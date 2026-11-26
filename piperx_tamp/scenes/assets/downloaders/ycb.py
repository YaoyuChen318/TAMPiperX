"""Downloader for elpis-lab/ycb_dataset — YCB objects (ported from TAMPanda, MIT).

The download is the same as TAMPanda's; the generated MJCF differs:
TAMPanda uses default density and adds damping / frictionloss to the free
joint (a stabilising trick).  Here the object gets

* its published YCB mass (physics.YCB_MASSES), as a density on the CoACD
  collision pieces computed from their volume (inertia from the meshes),
* the pad friction of its surface material (physics.YCB_MATERIALS),
* stiff contacts, condim 4, and no joint damping.

Expected files (elpis-lab layout): ``textured.obj`` (visual), ``texture_map.png``,
``textured_coacd_<i>.stl`` (collision).  The MJCF is written as
``<name>_piperx.xml`` next to them.
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional

import mujoco

from piperx_tamp.scenes import physics
from piperx_tamp.scenes.assets.downloaders.base import BaseDownloader

_OBJECTS_SUBDIR = "ycb"
_DEFAULT_MASS = 0.2


class YCBDownloader(BaseDownloader):
    REPO_OWNER = "elpis-lab"
    REPO_NAME = "ycb_dataset"
    BRANCHES = ["main", "master"]

    _available_cache: Optional[List[str]] = None

    @property
    def source_name(self) -> str:
        return "ycb"

    def list_available(self) -> List[str]:
        if YCBDownloader._available_cache is not None:
            return list(YCBDownloader._available_cache)
        branch = self._active_branch()
        entries = self._github_get(self._contents_url(_OBJECTS_SUBDIR, branch))
        YCBDownloader._available_cache = sorted(
            e["name"] for e in entries if e["type"] == "dir" and not e["name"].startswith("."))
        return list(YCBDownloader._available_cache)

    def _download(self, name: str, dest: Path) -> None:
        print(f"[YCB] Downloading '{name}' from {self.REPO_OWNER}/{self.REPO_NAME} …")
        self._download_tree(f"{_OBJECTS_SUBDIR}/{name}", dest, self._active_branch())
        print(f"[YCB] '{name}' cached at {dest}")

    def _mjcf_path(self, cache_dir: Path) -> Path:
        xml_path = cache_dir / f"{cache_dir.name}_piperx.xml"
        if not xml_path.exists():
            generate_mjcf(cache_dir, xml_path)
        return xml_path


def _mjcf(name: str, d: Path, col_meshes, density: Optional[float], material: str) -> str:
    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", meshdir=".")
    asset = ET.SubElement(root, "asset")
    has_tex = (d / "texture_map.png").exists()
    if has_tex:
        ET.SubElement(asset, "texture", name="tex", type="2d", file="texture_map.png")
        ET.SubElement(asset, "material", name="mat", texture="tex", specular="0.3", shininess="0.2")
    ET.SubElement(asset, "mesh", name="visual", file="textured.obj")
    for i, stl in enumerate(col_meshes):
        ET.SubElement(asset, "mesh", name=f"col{i}", file=stl.name)

    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name=name)
    ET.SubElement(body, "freejoint")
    vis = dict(type="mesh", mesh="visual", contype="0", conaffinity="0", group="2", density="0")
    if has_tex:
        vis["material"] = "mat"
    ET.SubElement(body, "geom", **vis)
    mu, spin, roll = physics.object_friction(material)
    for i in range(len(col_meshes)):
        g = dict(name=f"col{i}", type="mesh", mesh=f"col{i}", group="3", condim="4",
                 friction=f"{mu} {spin} {roll}",
                 solref=" ".join(map(str, physics.CONTACT_SOLREF)),
                 solimp=" ".join(map(str, physics.CONTACT_SOLIMP)))
        if density is not None:
            g["density"] = f"{density:.6g}"
        ET.SubElement(body, "geom", **g)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def generate_mjcf(cache_dir: Path, xml_path: Path) -> Path:
    """Write the object's MJCF with its real mass (density from the collision volume)."""
    name = cache_dir.name
    col = sorted(cache_dir.glob("textured_coacd_*.stl"))
    if not col:
        raise FileNotFoundError(f"no textured_coacd_*.stl collision meshes in {cache_dir}")
    material = physics.YCB_MATERIALS.get(name, "plastic")
    # pass 1: density 1000 -> mass = 1000 * collision volume
    xml_path.write_text(_mjcf(name, cache_dir, col, 1000.0, material))
    volume = mujoco.MjModel.from_xml_path(str(xml_path)).body(name).mass[0] / 1000.0
    mass = physics.YCB_MASSES.get(name, _DEFAULT_MASS)
    xml_path.write_text(_mjcf(name, cache_dir, col, mass / volume, material))
    return xml_path
