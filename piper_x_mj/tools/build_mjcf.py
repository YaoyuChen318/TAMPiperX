"""Build piper_x.xml (arm + AgileX gripper) from the agx_arm_urdf sources.

Usage: python piper_x_mj/tools/build_mjcf.py <agx_arm_urdf root> piper_x_mj
"""

import re
import shutil
import sys
from pathlib import Path

import mujoco

src, out = Path(sys.argv[1]), Path(sys.argv[2])
assets = out / "assets"
assets.mkdir(parents=True, exist_ok=True)
for stl in list((src / "piper_x/meshes").glob("*.stl")) + list((src / "agx_gripper/meshes").glob("*.stl")):
    shutil.copy(stl, assets / stl.name)

arm = (src / "piper_x/urdf/piper_x_description.urdf").read_text()
grip = (src / "piper_x/urdf/piper_x_with_gripper_description.xacro").read_text()
grip_body = grip[grip.index("<link name=\"flange_link\">"):grip.rindex("</robot>")]
# MuJoCo has no use for the virtual "gripper" joint; finger 2 is coupled to finger 1 below
grip_body = re.sub(r'<link name="gripper_link"/>\s*<joint name="gripper".*?</joint>', "", grip_body, flags=re.S)
grip_body = re.sub(r"<mimic[^>]*/>", "", grip_body)

urdf = arm[:arm.rindex("</robot>")] + grip_body + "</robot>"
urdf = re.sub(r'filename="package://[^"]*/([^/"]+)\.(stl|dae)"', r'filename="\1.stl"', urdf)
urdf = re.sub(r"(<robot[^>]*>)",
              r'\1<mujoco><compiler meshdir="assets" discardvisual="true" fusestatic="false" balanceinertia="true"/></mujoco>',
              urdf, count=1)
tmp = out / "_piper_x.urdf"
tmp.write_text(urdf)

model = mujoco.MjModel.from_xml_path(str(tmp))
raw = out / "_piper_x_raw.xml"
mujoco.mj_saveLastXML(str(raw), model)
tmp.unlink()

xml = raw.read_text()
raw.unlink()
xml = xml.replace('<mujoco model="piper_x">', '<mujoco model="piper_x">')
xml = re.sub(r'<compiler[^>]*/>', '<compiler angle="radian" meshdir="assets" autolimits="true"/>', xml)

defaults = """
  <option integrator="implicitfast"/>
  <default>
    <default class="piper_x">
      <joint damping="1" armature="0.05" frictionloss="0.1" actuatorgravcomp="true"/>
      <geom type="mesh" contype="1" conaffinity="1" rgba="0.75 0.75 0.78 1"/>
      <general dyntype="none" biastype="affine" ctrlrange="-2.618 2.618" forcerange="-60 60"/>
      <default class="finger">
        <joint damping="5" armature="0.01"/>
        <general ctrlrange="0 0.05" forcerange="-20 20" gainprm="500" biasprm="0 -500 -30"/>
      </default>
    </default>
  </default>
"""
xml = xml.replace("<asset>", defaults + "\n  <asset>", 1)

# arm and fingers use the piper_x defaults; the gripper TCP sits between the fingertips
xml = re.sub(r'<body name="base_link"', '<body name="base_link" childclass="piper_x"', xml, count=1)
xml = re.sub(r'(<body name="gripper_base"[^>]*>)',
             r'\1\n          <site name="attachment_site" pos="0 0 0.12" size="0.005" rgba="1 0 0 1" group="1"/>',
             xml, count=1)
xml = re.sub(r'(<joint name="gripper_joint[12]")', r'\1 class="finger"', xml)
# gravity compensation through the actuators, so position control has no sag
xml = re.sub(r'<body name="(link[1-6]|flange_link|gripper_base|gripper_link[12])"', r'<body name="\1" gravcomp="1"', xml)

actuators = """
  <contact>
    <exclude body1="base_link" body2="link1"/>
    <exclude body1="gripper_base" body2="gripper_link1"/>
    <exclude body1="gripper_base" body2="gripper_link2"/>
    <exclude body1="gripper_link1" body2="gripper_link2"/>
  </contact>

  <equality>
    <joint joint1="gripper_joint1" joint2="gripper_joint2" polycoef="0 -1 0 0 0" solimp="0.95 0.99 0.001" solref="0.005 1"/>
  </equality>

  <actuator>
    <general class="piper_x" name="actuator1" joint="joint1" gainprm="400" biasprm="0 -400 -40" ctrlrange="-2.618 2.618"/>
    <general class="piper_x" name="actuator2" joint="joint2" gainprm="400" biasprm="0 -400 -40" ctrlrange="0 3.1416"/>
    <general class="piper_x" name="actuator3" joint="joint3" gainprm="400" biasprm="0 -400 -40" ctrlrange="-2.967 0"/>
    <general class="piper_x" name="actuator4" joint="joint4" gainprm="100" biasprm="0 -100 -10" ctrlrange="-1.553 1.553"/>
    <general class="piper_x" name="actuator5" joint="joint5" gainprm="100" biasprm="0 -100 -10" ctrlrange="-1.553 1.553"/>
    <general class="piper_x" name="actuator6" joint="joint6" gainprm="100" biasprm="0 -100 -10" ctrlrange="-2.094 2.094"/>
    <general class="finger" name="actuator7" joint="gripper_joint1"/>
  </actuator>
"""
xml = xml.replace("</mujoco>", actuators + "</mujoco>")
(out / "piper_x.xml").write_text(xml)

scene = """<mujoco model="piper_x scene">
  <include file="piper_x.xml"/>

  <!-- contact solver: see piperx_tamp/scenes/physics.py (SOLVER) -->
  <option cone="elliptic" impratio="10" noslip_iterations="3">
    <flag multiccd="enable"/>
  </option>

  <statistic center="0.25 0 0.2" extent="0.8"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="120" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <material name="cardboard" rgba="0.72 0.55 0.35 1"/>
    <material name="tennis_felt" rgba="0.80 0.90 0.15 1"/>
  </asset>

  <default>
    <!-- objects: stiff contacts (physics.CONTACT_SOLREF / CONTACT_SOLIMP) -->
    <default class="object">
      <geom condim="4" solref="0.004 1" solimp="0.99 0.999 0.0005 0.5 2"/>
    </default>
  </default>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
    <body name="target" mocap="true" pos="0.25 0 0.25">
      <geom type="box" size="0.01 0.01 0.01" contype="0" conaffinity="0" rgba="0.6 0.3 0.3 0.4"/>
    </body>

    <!-- bin: open cardboard box 20 x 20 x 10 cm, B-flute 3.2 mm, 67 g split by area
         (registry "bin"); origin = centre of the floor's underside -->
    <body name="bin" pos="0.28 -0.20 0" childclass="object">
      <freejoint name="bin_freejoint"/>
      <geom name="bin_part0" type="box" size="0.1 0.1 0.0016" pos="0 0 0.0016" mass="0.0224"
            material="cardboard" friction="0.55 0.004 0.0001"/>
      <geom name="bin_part1" type="box" size="0.0016 0.1 0.05" pos="-0.0984 0 0.05" mass="0.0112"
            material="cardboard" friction="0.55 0.004 0.0001"/>
      <geom name="bin_part2" type="box" size="0.0016 0.1 0.05" pos="0.0984 0 0.05" mass="0.0112"
            material="cardboard" friction="0.55 0.004 0.0001"/>
      <geom name="bin_part3" type="box" size="0.0968 0.0016 0.05" pos="0 -0.0984 0.05" mass="0.0112"
            material="cardboard" friction="0.55 0.004 0.0001"/>
      <geom name="bin_part4" type="box" size="0.0968 0.0016 0.05" pos="0 0.0984 0.05" mass="0.0112"
            material="cardboard" friction="0.55 0.004 0.0001"/>
    </body>

    <!-- tennis ball (ITF): d = 6.70 cm, 58 g, felt (friction estimate), rolling
         friction so it comes to rest (registry "tennis_ball") -->
    <body name="tennis_ball" pos="0.30 0.10 0.0335" childclass="object">
      <freejoint name="tennis_ball_freejoint"/>
      <geom name="tennis_ball_geom" type="sphere" size="0.0335" mass="0.058" condim="6"
            material="tennis_felt" friction="0.6 0.004 0.0005"/>
    </body>
  </worldbody>

  <!-- bounce: the ball's contacts with the floor and the bin are underdamped,
       coefficient of restitution ~0.73 (ITF rebound 135-147 cm from 254 cm);
       its contacts with the fingers keep the stiff object values -->
  <contact>
    <pair geom1="tennis_ball_geom" geom2="floor" condim="6" friction="0.6 0.6 0.004 0.0005 0.0005"
          solref="0.02 0.1" solimp="0.9 0.95 0.001 0.5 2"/>
    <pair geom1="tennis_ball_geom" geom2="bin_part0" condim="6" friction="0.6 0.6 0.004 0.0005 0.0005"
          solref="0.02 0.1" solimp="0.9 0.95 0.001 0.5 2"/>
    <pair geom1="tennis_ball_geom" geom2="bin_part1" condim="6" friction="0.6 0.6 0.004 0.0005 0.0005"
          solref="0.02 0.1" solimp="0.9 0.95 0.001 0.5 2"/>
    <pair geom1="tennis_ball_geom" geom2="bin_part2" condim="6" friction="0.6 0.6 0.004 0.0005 0.0005"
          solref="0.02 0.1" solimp="0.9 0.95 0.001 0.5 2"/>
    <pair geom1="tennis_ball_geom" geom2="bin_part3" condim="6" friction="0.6 0.6 0.004 0.0005 0.0005"
          solref="0.02 0.1" solimp="0.9 0.95 0.001 0.5 2"/>
    <pair geom1="tennis_ball_geom" geom2="bin_part4" condim="6" friction="0.6 0.6 0.004 0.0005 0.0005"
          solref="0.02 0.1" solimp="0.9 0.95 0.001 0.5 2"/>
  </contact>

  <keyframe>
    <!-- arm (6) + fingers (2) + bin free joint (7) + ball free joint (7) -->
    <key name="home"
         qpos="0 0.5 -0.5 0 0 0 0.04 -0.04  0.28 -0.2 0 1 0 0 0  0.3 0.1 0.0335 1 0 0 0"
         ctrl="0 0.5 -0.5 0 0 0 0.04" mpos="0.25 0 0.25" mquat="1 0 0 0"/>
  </keyframe>
</mujoco>
"""
(out / "scene.xml").write_text(scene)
print("wrote", out / "piper_x.xml", "and", out / "scene.xml")
