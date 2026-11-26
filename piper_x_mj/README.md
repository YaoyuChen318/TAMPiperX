# piper_x_mj — PiPER X MuJoCo 模型

```
piper_x_mj/
├── piper_x.xml          机器人本体：6 关节手臂 + AgileX 夹爪、执行器、惯量。由 tools/build_mjcf.py 生成，代码不会修改它
├── scene.xml            独立查看用的场景：地板、纸盒 bin、网球。由 tools/build_mjcf.py 生成
├── assets/              机器人网格（11 个 STL，来自官方 agx_arm_urdf）
├── tools/
│   ├── build_mjcf.py    agx_arm_urdf → piper_x.xml + scene.xml
│   └── verify_model.py  模型检查：加载、自碰撞、保持姿态、夹爪、TCP
└── generated/           piperx_tamp 自动生成，可以随时删除，下次运行时会重新生成
    ├── piper_x_tamp.xml 场景底座：piper_x.xml 加上传感器、指垫、手指物理参数和求解器设置
    │                    （由 piperx_tamp/scenes/base_robot.py 生成）
    └── tabletop.xml     最近一次构建的场景，方便用查看器打开
```

常用命令（在仓库根目录运行）：

```bash
python piper_x_mj/tools/build_mjcf.py <agx_arm_urdf 根目录> piper_x_mj   # 重新生成 piper_x.xml 和 scene.xml
python piper_x_mj/tools/verify_model.py piper_x_mj/scene.xml             # 检查模型
python -m mujoco.viewer --mjcf piper_x_mj/scene.xml                       # 查看独立场景
python -m mujoco.viewer --mjcf piper_x_mj/generated/tabletop.xml          # 查看最近构建的场景
```

说明：
- **要改机器人本身**：改 `tools/build_mjcf.py` 后重新生成，不要手动改 `piper_x.xml`。
- **要改传感器、指垫和物理参数**：改 `piperx_tamp/scenes/base_robot.py` 和 `physics.py`。
- **要改场景里的物体**：改 `piperx_tamp/scenes/` 下的模板和配置。
- **YCB 等下载的物体**：不放在这里，放在缓存 `~/.cache/piperx_tamp/assets/`。
- **`generated/` 下的场景**：它们用 `include` 引用底座，网格路径是 `../assets/`，所以这些文件必须留在 `generated/` 目录里。
