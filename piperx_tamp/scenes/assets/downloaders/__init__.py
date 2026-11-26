"""Asset downloaders for remote MuJoCo object libraries."""

from piperx_tamp.scenes.assets.downloaders.base import BaseDownloader
from piperx_tamp.scenes.assets.downloaders.gso import GSODownloader
from piperx_tamp.scenes.assets.downloaders.ycb import YCBDownloader

__all__ = ["BaseDownloader", "GSODownloader", "YCBDownloader"]
