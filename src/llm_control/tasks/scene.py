"""MuJoCo scene for the benchmark tasks: G1 + floor + wall + button station + box.

One XML holds every object; a task places the ones it uses at reset time (sim_server
`reset` with a layout) and the rest stay parked far away. This keeps a single compiled
model for all tasks, so SONIC and the sim never need a restart between tasks.

Objects (body names, all prefixed obj_):
  obj_wall     static box, half size WALL_HALF. Pose: [x, y, yaw] of its centre.
  obj_station  static panel with a button. Pose: [x, y, yaw]; local +x points into the
               panel, so the button faces local -x. Child obj_button is a plunger on a
               slide joint (obj_button_slide, +q = pushed in), sprung back to 0.
  obj_box      free box, half size BOX_HALF, BOX_MASS kg. Pose: [x, y, yaw].
  obj_goal     site only (no collision): goal marker for box tasks. Pose: [x, y].
  obj_gate_a, obj_gate_b
               static slabs, half size GATE_HALF; two of them in line leave a narrow gap.
               Pose: [x, y, yaw] of each slab centre (long axis = local y).
The station pose may carry a 4th value: the button centre height (default BUTTON_Z); the
plunger and its housing move, the panel does not.

The robot must be included first so its joints keep ids 0..43; base_sim indexes qpos by
joint id. Robot joint names must not appear in object joint names (base_sim matches
"hip", "knee", "wrist", "hand", ...).

  python3 scene.py OUT.xml     # write the scene
"""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths import GROOT

G1_DIR = str(GROOT / "gear_sonic/data/robot_model/model_data/g1")

WALL_HALF = (0.10, 0.60, 0.60)          # m
STATION_HALF = (0.05, 0.40, 0.60)       # panel behind the button
BUTTON_Z = 0.86                         # button centre height (m)
BUTTON_CAP_HALF = (0.010, 0.045, 0.045)
BUTTON_TRAVEL = 0.020                   # m, plunger range
BUTTON_PRESS_DEPTH = 0.010              # m, pressed when q >= this (~2 N with the spring)
BUTTON_STIFFNESS = 200.0                # N/m
BUTTON_FACE_X = -0.06                   # cap front, station frame, at rest
BOX_HALF = (0.20, 0.20, 0.35)
BOX_MASS = 3.0
BOX_FRICTION = 0.4                      # wins over the floor's 1.0 via priority
GATE_HALF = (0.10, 1.30, 0.60)

PARK = {"obj_wall": [-20.0, 0.0, 0.0], "obj_station": [-20.0, 4.0, 0.0],
        "obj_box": [-20.0, 8.0, 0.0], "obj_goal": [-20.0, 12.0],
        "obj_gate_a": [-20.0, 16.0, 0.0], "obj_gate_b": [-20.0, 20.0, 0.0]}


def scene_xml():
    w, s, b = WALL_HALF, STATION_HALF, BOX_HALF
    c = BUTTON_CAP_HALF
    px = PARK
    return f"""<mujoco model="g1_benchmark_scene">
  <compiler meshdir="{G1_DIR}/meshes"/>
  <include file="{G1_DIR}/g1_29dof_with_hand.xml"/>
  <compiler meshdir="{G1_DIR}/meshes"/>

  <statistic center="0 0 0.5" extent="2.0"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <default>
    <geom friction="1.0"/>
  </default>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>

    <body name="obj_wall" pos="{px['obj_wall'][0]} {px['obj_wall'][1]} 0">
      <geom name="obj_wall_geom" type="box" size="{w[0]} {w[1]} {w[2]}" pos="0 0 {w[2]}" rgba="0.75 0.7 0.6 1"/>
    </body>

    <body name="obj_station" pos="{px['obj_station'][0]} {px['obj_station'][1]} 0">
      <geom name="obj_station_panel" type="box" size="{s[0]} {s[1]} {s[2]}" pos="{s[0]} 0 {s[2]}" rgba="0.5 0.5 0.55 1"/>
      <geom name="obj_station_housing" type="box" size="0.02 0.06 0.06" pos="-0.02 0 {BUTTON_Z}" rgba="0.2 0.2 0.2 1"/>
      <body name="obj_button" pos="-0.04 0 {BUTTON_Z}">
        <joint name="obj_button_slide" type="slide" axis="1 0 0" range="0 {BUTTON_TRAVEL}" limited="true"
               stiffness="{BUTTON_STIFFNESS}" springref="0" damping="2" armature="0.01"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
        <geom name="obj_button_cap" type="box" size="{c[0]} {c[1]} {c[2]}" pos="{-c[0]} 0 0" rgba="0.85 0.1 0.1 1"/>
      </body>
    </body>

    <body name="obj_box" pos="{px['obj_box'][0]} {px['obj_box'][1]} {b[2]}">
      <freejoint name="obj_box_free"/>
      <geom name="obj_box_geom" type="box" size="{b[0]} {b[1]} {b[2]}" mass="{BOX_MASS}"
            friction="{BOX_FRICTION} 0.005 0.0001" priority="1" rgba="0.6 0.4 0.2 1"/>
    </body>

    <body name="obj_gate_a" pos="{px['obj_gate_a'][0]} {px['obj_gate_a'][1]} 0">
      <geom name="obj_gate_a_geom" type="box" size="{GATE_HALF[0]} {GATE_HALF[1]} {GATE_HALF[2]}" pos="0 0 {GATE_HALF[2]}" rgba="0.6 0.65 0.75 1"/>
    </body>
    <body name="obj_gate_b" pos="{px['obj_gate_b'][0]} {px['obj_gate_b'][1]} 0">
      <geom name="obj_gate_b_geom" type="box" size="{GATE_HALF[0]} {GATE_HALF[1]} {GATE_HALF[2]}" pos="0 0 {GATE_HALF[2]}" rgba="0.6 0.65 0.75 1"/>
    </body>

    <site name="obj_goal" type="cylinder" size="0.10 0.002" pos="{px['obj_goal'][0]} {px['obj_goal'][1]} 0.002"
          rgba="0.1 0.8 0.1 0.6"/>
  </worldbody>

  <contact>
    <!-- the station is static (welded to the world), so MuJoCo's parent filter does not
         apply: without this the plunger cap jams against its own housing -->
    <exclude body1="obj_station" body2="obj_button"/>
  </contact>
</mujoco>
"""


def write(path):
    with open(path, "w") as f:
        f.write(scene_xml())
    return path


if __name__ == "__main__":
    print(write(sys.argv[1] if len(sys.argv) > 1 else "benchmark_scene.xml"))
