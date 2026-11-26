"""Scene reloader: rebuild a scene while preserving physics state (ported from TAMPanda).

Objects present in both the old and the new scene (matched by body name)
keep their pose and velocity; the robot's joint state and controls are
carried over by joint / actuator name (PiPER X: 6 arm + 2 finger joints).

    reloader = SceneReloader()
    new_env = reloader.reload(env, builder)      # snapshot -> rebuild -> restore
"""

from __future__ import annotations

import mujoco

from piperx_tamp.robot import piperx_spec as spec

_ROBOT_JOINTS = spec.ARM_JOINTS + spec.FINGER_JOINTS


class SceneReloader:
    def snapshot(self, env) -> dict:
        m, d = env.model, env.data
        state = {"joints": {}, "ctrl": {}, "objects": {}}
        for j in _ROBOT_JOINTS:
            jj = m.joint(j)
            state["joints"][j] = (float(d.qpos[jj.qposadr[0]]), float(d.qvel[jj.dofadr[0]]))
        for a in range(m.nu):
            state["ctrl"][m.actuator(a).name] = float(d.ctrl[a])
        for j in range(m.njnt):
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
            state["objects"][m.body(m.jnt_bodyid[j]).name] = (d.qpos[qa:qa + 7].copy(),
                                                              d.qvel[va:va + 6].copy())
        return state

    def restore(self, env, state: dict):
        """Write a snapshot into a (new) env; bodies missing on either side are skipped."""
        m, d = env.model, env.data
        for j, (q, v) in state["joints"].items():
            jj = m.joint(j)
            d.qpos[jj.qposadr[0]], d.qvel[jj.dofadr[0]] = q, v
        for name, value in state["ctrl"].items():
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid >= 0:
                d.ctrl[aid] = value
        for j in range(m.njnt):
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            name = m.body(m.jnt_bodyid[j]).name
            if name in state["objects"]:
                qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
                d.qpos[qa:qa + 7], d.qvel[va:va + 6] = state["objects"][name]
        mujoco.mj_forward(m, d)
        env.controller.hold(env.arm_q)

    def reload(self, env, builder, **build_kwargs):
        state = self.snapshot(env)
        new_env = builder.build_env(**build_kwargs)
        self.restore(new_env, state)
        return new_env
