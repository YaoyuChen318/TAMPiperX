"""Filesystem cache for downloaded MuJoCo assets (ported from TAMPanda).

Layout::

    <base>/
      ycb/<name>/.ok              sentinel: download complete
      ycb/<name>/textured.obj ... meshes, textures
      ycb/<name>/<name>_piperx.xml  MJCF generated with our physical parameters
      gso/<name>/...

The base defaults to ``~/.cache/piperx_tamp/assets``; override with the
``PIPERX_ASSETS_CACHE`` environment variable or ``base_dir``.  Objects
already downloaded by TAMPanda (``~/.cache/tampanda/assets``) are reused
without network access.
"""

import os
import shutil
from pathlib import Path

TAMPANDA_CACHE = Path.home() / ".cache" / "tampanda" / "assets"


class AssetCache:
    def __init__(self, base_dir=None):
        self._base = Path(base_dir or os.environ.get(
            "PIPERX_ASSETS_CACHE", Path.home() / ".cache" / "piperx_tamp" / "assets"))

    @property
    def base(self) -> Path:
        return self._base

    def path(self, source: str, name: str) -> Path:
        return self._base / source / name

    def is_cached(self, source: str, name: str) -> bool:
        return (self.path(source, name) / ".ok").exists()

    def ensure(self, source: str, name: str, download_fn) -> Path:
        """Cache dir for (source, name): reuse, copy from TAMPanda's cache, or download."""
        dest = self.path(source, name)
        if (dest / ".ok").exists():
            return dest
        tampanda = TAMPANDA_CACHE / source / name
        dest.mkdir(parents=True, exist_ok=True)
        try:
            if (tampanda / ".ok").exists():
                for f in tampanda.iterdir():
                    if f.is_file() and f.suffix != ".xml":
                        shutil.copy(f, dest / f.name)
            else:
                download_fn(dest)
            (dest / ".ok").touch()
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        return dest

    def list(self, source: str) -> list:
        root = self._base / source
        names = {p.name for p in root.iterdir() if (p / ".ok").exists()} if root.exists() else set()
        tp = TAMPANDA_CACHE / source
        if tp.exists():
            names |= {p.name for p in tp.iterdir() if (p / ".ok").exists()}
        return sorted(names)
