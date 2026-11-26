"""Open a scene in the MuJoCo viewer (macOS: run with mjpython).

    mjpython examples/01_view_scene.py                            # blocks (default)
    mjpython examples/01_view_scene.py --config mixed_tabletop    # blocks + ball + bin + YCB
    mjpython examples/01_view_scene.py --config ycb_tabletop
    mjpython examples/01_view_scene.py --config tennis_box
    mjpython examples/01_view_scene.py --config path/to/my_scene.json

--config is a file in piperx_tamp/scenes/configs/ (without .json) or a path.
Close the viewer window to quit.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piperx_tamp.scenes import CONFIGS_DIR, load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="blocks_tabletop",
                help=f"one of {sorted(p.stem for p in CONFIGS_DIR.glob('*.json'))} or a JSON path")
args = ap.parse_args()

env = load_config(args.config).build_env()
print("scene:", args.config)
print("objects:", env.object_names())
print("cameras:", env.sensors.cameras)
print("also saved to piper_x_mj/generated/tabletop.xml")
env.launch_viewer()
while env.viewer is not None:
    env.step()
