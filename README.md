# PiPER X pick and place in MuJoCo

`piperx_tamp` simulates tabletop manipulation with the six-axis AgileX PiPER X arm and its parallel gripper. It combines MJCF scene construction, camera-based perception, grasp generation, inverse kinematics, collision-aware motion planning, and force-controlled pick and place.

![PiPER X tabletop scene](home.png)

![MuJoCo 3.2+](https://img.shields.io/badge/MuJoCo-3.2%2B-7eecdf?style=flat-square&labelColor=0d0d12)
![AgileX PiPER X](https://img.shields.io/badge/robot-PiPER%20X-bf5fcf?style=flat-square&labelColor=0d0d12)

## Features

**Scenes and assets.** Build scenes from reusable MJCF templates, parametric boxes, and YCB or Google Scanned Objects assets. Reload a scene while preserving the physics state of matching bodies.

**Simulation and control.** Simulate joint trajectories, gripper force control, and wrist and fingertip sensors.

**Motion planning.** Solve inverse kinematics with Mink or damped least squares. Plan collision-aware paths with RRT* and RRT-Connect and use Cartesian moves for approach and retreat.

**Perception and manipulation.** Fuse segmented camera point clouds and run pick and place with geometric, point-cloud, or learned grasps.

**Symbolic planning.** Ground tabletop grid and blocks-world states, generate PDDL problems, and check tabletop pick and put feasibility.

## Setup

Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
```

> **macOS:** Use `mjpython` for scripts that open the passive viewer. The geometric demos run headless with `python`. Camera examples require a working MuJoCo rendering context.

## Quick Start

### Build a scene

`ArmSceneBuilder()` starts with the robot, a table whose top is at world `z = 0`, three fixed cameras, and a wrist camera. Add instances using a template type and a unique body name. Use the body name when querying the environment or picking an object.

```python
from piperx_tamp.scenes import ArmSceneBuilder, list_objects

print(list_objects())  # Bundled templates and cached YCB types

builder = ArmSceneBuilder()
builder.add_object("block", [0.32, 0.02], name="workpiece",
                   euler=[0, 0, 20], rgba=[0.2, 0.8, 0.3, 1.0])
builder.add_object("place_plate", [0.18, -0.28, 0.0], name="tray")

env = builder.build_env(ik="mink", save_xml=None)
try:
    env.rest(0.5)
    print(env.object_names())    # Free bodies
    print(env.support_bodies())  # Fixed supports such as the table and tray
    print(env.object_pose("workpiece"))
finally:
    env.close()
```

- Positions are world coordinates in metres. Use `[x, y]` or `[x, y, None]` to place the bottom of the collision geometry just above the support plane. With `[x, y, z]`, `z` sets the body origin.
- Use `euler=[rx, ry, rz]` in degrees or `quat=[w, x, y, z]` for orientation. If you omit `name`, the builder uses the type name and adds numeric suffixes for later unnamed instances of that type.
- Bundled templates live in [scenes/templates/objects](piperx_tamp/scenes/templates/objects) and include `table`, `block`, `cuboid`, `bin`, `tennis_ball`, and `place_plate`.
- Use `builder.add_box("part", half_size=(0.02, 0.03, 0.015), pos=(0.32, 0.04), mass=0.05)` for a movable solid box. Use `builder.add_open_box("bin_a", outer=(0.20, 0.20, 0.10), pos=(0.28, -0.20))` for an open box at `z = 0`. Mass is in kilograms. Both helpers accept `yaw` in radians.
- Add cameras with `add_camera(name, pos=..., target=...)` or `add_camera_orbit(name, target=..., distance=..., elevation=..., azimuth=...)`. An orbit camera can track a named body. Use `set_option(...)` and `set_flag(...)` for MuJoCo simulation settings.

By default, `build_env()` also saves the assembled scene to `piper_x_mj/generated/tabletop.xml`. Pass `save_xml=None` to skip saving it. `builder.build()` returns the compiled MuJoCo model and the saved XML path. Keep saved scene XML next to its base robot XML so the relative include resolves.

### Pick and place

Use `PickPlaceExecutor.pick_and_place()` with a movable body name, a world-space XY destination, and the height of the supporting surface in metres. `surface_z` defaults to the executor's `table_z` (0 m by default). For a plate, supply its upper surface height. For a container, supply the height of its interior floor.

```python
from piperx_tamp import PickPlaceExecutor, make_env

env = make_env(ik="mink", save_xml=None)  # Default blocks_tabletop scene
try:
    env.rest(0.5)
    executor = PickPlaceExecutor(env)
    result = executor.pick_and_place(
        "green_block",
        place_xy=[0.18, -0.28],
        surface_z=0.005,
        grasp_source="geometric",
    )
    print(result.success, result.stage, result.place_error)
finally:
    env.close()
```

`PickPlaceResult` reports the last stage reached, placement error in metres when available, and diagnostics such as grip force, measured mass, and slip. Set `return_ready=False` to skip the final move toward the ready pose. For a custom scene, pass your builder to `make_env(builder, ...)` or use the environment returned by `builder.build_env()`.

| Grasp source | Input |
| --- | --- |
| `geometric` | The simulator's object bounding box. Runs without camera rendering |
| `pointcloud` | An oriented box fitted to fused, segmented MuJoCo camera point clouds |
| `graspgen` | Object point cloud sent to an external CUDA-enabled GraspGen server. Supply a `GraspGenPlanner` to the executor. The client maps Franka grasp poses to the PiPER X tool frame |

```bash
python examples/05_pick_place.py
python examples/05_pick_place.py --grasp pointcloud
python examples/10_pick_and_place.py --config tennis_box --object tennis_ball --target paper_box
```

Example 10 uses the interior floor when the target has the built-in open-box floor geometry (`<target>_part0`). For stacking in Python, call `stack(executor, top="red_block", base="green_block")` from `piperx_tamp.tasks` after placing the green block. `stack()` computes the base's top surface, executes the placement, and reports contact, centre offset, and tilt after settling.

The executor filters grasps for reachability, approaches along a Cartesian path, closes the gripper into contact, and switches to force control. A short lift estimates payload mass from the wrist force/torque sensor. During transport it limits TCP motion and monitors slip. The default simulation holds objects through friction. Placement uses a contact monitor during descent.

## Scene and Template Reference

### Register reusable object templates

A resource maps a **template type** to its source. Register the resource once per builder with `add_resource(type_name, source)`, then create as many named instances as needed with `add_object(type_name, pos, name=...)`.

Save this example as `widget.xml` in the repository root.

```xml
<body>
  <freejoint name="_freejoint"/>
  <geom name="_geom" type="box" size="0.02 0.03 0.015"
        mass="0.05" rgba="0.2 0.5 0.9 1"/>
</body>
```

```python
from piperx_tamp.scenes import ArmSceneBuilder

builder = ArmSceneBuilder()
builder.add_resource("widget", "widget.xml")
builder.add_object("widget", [0.32, 0.02], name="widget_a")
builder.add_object("widget", [0.36, -0.13], name="widget_b", euler=[0, 0, 30])

env = builder.build_env(ik="dls", save_xml=None)
try:
    print(env.object_names())
finally:
    env.close()
```

For a body fragment, prefix child element names with `_` so the builder can namespace them per instance. A joint named `_freejoint` becomes `widget_a_freejoint`, which is the naming convention used by pose updates and grasp tracking. Omit the free joint for fixed supports. A full MJCF template contributes its first top-level `<worldbody><body>` and its `<asset>` entries. The builder namespaces these entries and adds a free joint if needed.

| Resource source | Example |
| --- | --- |
| Local file | `"widget.xml"` or `{"type": "local", "path": "widget.xml"}` |
| Bundled template under another type name | `{"type": "builtin", "name": "block"}` |
| YCB asset | `{"type": "ycb", "name": "mug"}` |
| Google Scanned Objects asset | `{"type": "gso", "name": "<asset-name>"}` |
| Inline body fragment | `{"type": "inline", "xml": "<body>...</body>"}` |

To use a YCB asset on a fresh cache, explicitly register it with `builder.add_resource("mug", {"type": "ycb", "name": "mug"})` before calling `add_object("mug", ...)`. Assets resolve during the build. The downloader uses the PiPER X cache, reuses assets from the TAMPanda cache when available, or downloads missing assets. The default cache is `~/.cache/piperx_tamp/assets`. Set `PIPERX_ASSETS_CACHE` to change it.

### Create and load a JSON scene

Save this as `my_scene.json` beside the `widget.xml` template above.

```json
{
  "table": true,
  "resources": {
    "widget": {"type": "local", "path": "widget.xml"}
  },
  "objects": [
    {"type": "widget", "name": "workpiece", "pos": [0.32, 0.02], "yaw": 20},
    {"type": "place_plate", "name": "tray", "pos": [0.18, -0.28, 0.0]}
  ]
}
```

```bash
mjpython examples/01_view_scene.py --config my_scene.json
```

In Python, use `load_config("my_scene.json").build_env()` or `SceneBuilder.from_json("my_scene.json").build_env()`. Local resource paths resolve relative to the JSON file. For builders created directly in Python, they resolve relative to the working directory at builder creation. JSON supports `yaw` in degrees, `euler`, or `quat`, plus top-level `cameras`, `options`, `option_flags`, and an optional `base` robot XML path.

Pass the preset name without `.json` to `load_config()` or the scene viewer.

| Preset | Contents |
| --- | --- |
| `blocks_tabletop` | Three movable blocks and a placement plate |
| `tennis_box` | A tennis ball and an open cardboard box |
| `ycb_tabletop` | Six YCB objects and a placement plate. Registers the YCB types for download on first build |
| `mixed_tabletop` | Blocks, a ball, an open box, six YCB objects, and a plate. Build `ycb_tabletop` first to populate the YCB cache |

Use the instance names from this JSON scene to place the custom workpiece on the tray.

```bash
python examples/10_pick_and_place.py --config my_scene.json --object workpiece --target tray
```

## Examples

**Scenes and perception**

- [01_view_scene.py](examples/01_view_scene.py). Open a preset or custom JSON scene in the viewer.
- [04_pointcloud.py](examples/04_pointcloud.py). Capture segmented object point clouds and fit oriented bounding boxes.

**Arm control and planning**

- [02_ik.py](examples/02_ik.py). Compare Mink and damped least-squares IK on world-frame targets.
- [03_rrt.py](examples/03_rrt.py). Plan and execute a path around a wall.

**Manipulation**

- [05_pick_place.py](examples/05_pick_place.py). Place a block on a plate, stack a second block above it, and move a box on the table.
- [06_ycb.py](examples/06_ycb.py). Move YCB objects to a plate with geometric or point-cloud grasps. Use `--only sugar_box` to select one object.
- [07_tennis_ball_box.py](examples/07_tennis_ball_box.py). Place a tennis ball in a cardboard box. Use `--grasp pointcloud` to locate the ball and box from cameras.
- [08_ball_drop_test.py](examples/08_ball_drop_test.py). Measure simulated tennis-ball bounce.
- [09_stack.py](examples/09_stack.py). Stack YCB objects. Use `--top` and `--base` to choose the objects.
- [10_pick_and_place.py](examples/10_pick_and_place.py). Place a named object in an open box or on another object.

### Learned grasps with GraspGen

Run a GraspGen server on a CUDA machine with Franka gripper weights. The client sends segmented object point clouds and maps the returned grasp poses to the PiPER X tool frame. The integration has been tested with a mock server. [GraspGen upstream](https://github.com/NVlabs/GraspGen)

```bash
python examples/05_pick_place.py --grasp graspgen --graspgen-host localhost --graspgen-port 5556
```

Replace `localhost` with the GPU server hostname if it runs on a different machine.

## API Reference

| Task | API and examples |
| --- | --- |
| Inverse kinematics | `env.ik.solve_multi(pos, quat)` solves a world-frame TCP target from multiple seeds. Select `ik="mink"` or `ik="dls"` when building the environment. [IK example](examples/02_ik.py) |
| Collision-aware motion | `RobustPlanner(env).plan(q_start, q_goal)` tries a direct path, RRT*, RRT-Connect, and a route via the ready pose. Execute a valid path with `env.execute(path)`. Use `linear_path()` for Cartesian segments. [Planning example](examples/03_rrt.py) |
| Camera and object perception | `MujocoCamera(env)` renders RGB, depth, and segmentation. `ObjectPerception(env).object_cloud(name)` retrieves a fused object cloud in world coordinates. [Point-cloud example](examples/04_pointcloud.py) |
| Robot sensors | `env.sensors.snapshot()` reads joint state, wrist force/torque, and fingertip touch sensors. Tare the wrist sensor at rest before measuring payload forces. [Sensor implementation](piperx_tamp/sensors/robot_sensors.py) |
| Runtime scene changes | `env.set_object_pose(name, pos, quat)` updates the pose of a free body. For additions and removals, edit the builder and call `SceneReloader().reload(env, builder)` to create a new environment with matching robot and free-body physics state carried over. [Scene reloader](piperx_tamp/scenes/reloader.py) |
| Symbolic tabletop state | The grid and blocks domains provide state grounding and PDDL problem generation. The tabletop domain also provides motion feasibility checks for pick and put actions. [Symbolic domains](piperx_tamp/symbolic/domains) |

## Model and Simulation Notes

- The [robot model](piper_x_mj/README.md) includes the base MJCF. [base_robot.py](piperx_tamp/scenes/base_robot.py) builds the simulation variant with finger pads, sensors, and a wrist camera.
- [physics.py](piperx_tamp/scenes/physics.py) records contact and friction parameters. [grip_force.py](piperx_tamp/controllers/grip_force.py) computes per-finger force from mass, friction, acceleration, and the payload's offset from the finger contact line.
- The gripper opens up to 100 mm. A straight downward grasp near the base can reach the wrist pitch limit. The geometric planner also tries tilted approaches.
- The tennis ball is a rigid body with tuned contact parameters. Its bounce approximates real-world behaviour.

## Acknowledgements

- The scene and planning package structure is adapted from [TAMPanda](https://github.com/snoato/TAMPanda) (MIT).
- Physics and rendering use [MuJoCo](https://mujoco.org).
- The default inverse kinematics backend uses [Mink](https://github.com/kevinzakka/mink).
