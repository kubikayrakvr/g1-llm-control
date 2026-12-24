"""Prompts for zero-shot policy-code generation (sections: task, robot, obs, act).

The prompt states only interface facts: frames, units, ranges, clamps and command limits.
Measured robot behaviour (e.g. stopping distance) is left out.
"""

SYSTEM = ("You write closed-loop Python control policies for a simulated humanoid robot. "
          "Answer with exactly one ```python code block and nothing else.")

ROBOT = """\
## Robot
Unitree G1 humanoid (about 1.3 m tall) in a physics simulation, driven by a frozen,
pre-trained whole-body controller that tracks your high-level commands and keeps balance.
- Pelvis height when standing: about 0.78 m. Shoulder width about 0.40 m; with the arms
  hanging, the body is about 0.50 m wide.
- A "hand point" is the centre of the palm, about 0.18 m beyond the wrist joint. Fingers
  extend about 0.08 m further.
- Both hands are passive (no grasping)."""

OBS = """\
## Observation (your policy is called every 0.1 s)
obs = {
  "t": float,                          # seconds since the episode started
  "robot": {
    "pos": [x, y, z],                  # pelvis position, world frame, metres
    "yaw": float,                      # heading, rad, world frame, counter-clockwise from +x
    "lin_vel": [vx, vy],               # pelvis velocity, world frame, m/s
    "yaw_rate": float,                 # rad/s
    "left_hand":  {"world": [x, y, z], "pelvis": [x, y, z]},   # hand point
    "right_hand": {"world": [x, y, z], "pelvis": [x, y, z]},
  },
  "button": {"pos": [x, y, z],         # centre of the button's front face, world frame
             "normal": [nx, ny, 0.0],  # unit vector out of the panel (towards the side you press from)
             "pressed": bool},
  "panel": {"center": [x, y, z], "yaw": float, "half_size": [hx, hy, hz]},   # box the button is mounted on
  "wall":  {"center": [x, y, z], "yaw": float, "half_size": [hx, hy, hz]},   # box obstacle
  "prev_action": dict or None,         # the action you returned last step
}
Boxes: "center" is the box centre in the world frame, "yaw" rotates the box's local x/y
axes about world z, "half_size" are half extents along the box's local x, y, z.
World frame: z up, ground at z = 0. Pelvis frame: origin at the pelvis, x forward,
y to the robot's left, z up (it turns with the robot)."""

ACT = """\
## Action (return a dict; missing keys keep their previous value)
action = {
  "base_velocity": [vx, vy],   # desired walking velocity, world frame, m/s.
                               # |v| < 0.05 means stand still. Any other speed is clamped to
                               # [0.4, 0.8] m/s: the walker cannot walk slower than 0.4 m/s.
                               # Direction is independent of heading (sideways and backward
                               # walking are possible).
  "heading": yaw,              # desired body heading, rad, world frame. The commanded heading
                               # changes at most 1 rad/s; the body follows it.
  "left_hand":  [x, y, z] or None,   # hand-point target in the PELVIS frame
  "right_hand": [x, y, z] or None,
                               # Targets are clamped to x in [0.15, 0.40], z in [-0.15, 0.28],
                               # y in [-0.05, 0.35] for the left hand and [-0.35, 0.05] for the
                               # right hand. If both are None the arms hang at the sides; if only
                               # one is None, that hand is held at [0.15, +-0.22, -0.10].
  "posture": "stand" | "squat" | "kneel",   # squat/kneel lower the pelvis; the robot cannot
                                            # walk while squatting or kneeling.
}"""

FORMAT = """\
## What to write
Write a function

    def policy(obs, state):
        ...
        return action, state

`state` is a dict you own; it is {} at the start of each episode and is passed back to you
on the next call. `math` and `numpy as np` are available (you may import math, numpy,
random, collections, itertools, functools, copy; nothing else). Do not do I/O. Each call
must return within 20 ms. The episode ends when the task succeeds, the robot falls, or
the time limit is reached. Return only the code."""

TASKS = {
    "obstacle_button": """\
## Task
The robot starts standing. Somewhere in the room is a panel with a red button on it, and
a wall stands between the robot and the panel (its position varies). Walk to the panel
without touching the wall or the panel, and press the button with either hand: the button
counts as pressed when its front face is pushed in by 10 mm (about 2 N). Touching the
wall, the panel, or the button with any body part other than a hand counts as a collision.
Time limit: 60 s.""",
}


TASKS.update({
    "box_push": """\
## Task
The robot starts standing. A box (0.40 x 0.40 x 0.70 m, 3 kg) stands on the floor and a green
goal marker lies on the floor elsewhere (positions vary). Push the box so that its centre ends
within 0.10 m of the goal marker and stays there for 1 s. Any body part may touch the box; the
box slides on the floor (it starts moving at about 12 N of push). Time limit: 60 s.""",
    "narrow_gate_button": """\
## Task
The robot starts standing. A long wall made of two slabs stands between the robot and a panel
with a red button; the slabs leave a gap of 0.55 m between them (positions vary). Go through
the gap, then press the button with either hand: the button counts as pressed when its front
face is pushed in by 10 mm (about 2 N). Going around the wall does not count. Touching the
wall, the panel, or the button with any body part other than a hand counts as a collision.
Time limit: 60 s.""",
    "low_shelf_button": """\
## Task
The robot starts standing. A panel somewhere in the room has a red button mounted low, at
about 0.52 m above the ground (position varies): too low for the hands to reach while
standing. Walk to the panel without touching it, lower the body, and press the button with
either hand: the button counts as pressed when its front face is pushed in by 10 mm (about
2 N). Touching the panel or the button with any body part other than a hand counts as a
collision. Time limit: 60 s.""",
    "push_then_press": """\
## Task
The robot starts standing. A box (0.40 x 0.40 x 0.70 m, 3 kg) stands on the floor, a green goal
marker lies on the floor elsewhere, and a panel with a red button stands nearby (positions vary).
First push the box so that its centre is within 0.10 m of the goal marker for at least 1 s; then
press the button with either hand (it counts as pressed when its front face is pushed in by
10 mm, about 2 N). Pressing before the box has been in place does not count. Any body part may
touch the box (it starts sliding at about 12 N of push); touching the panel, or the button with
any body part other than a hand, counts as a collision. Time limit: 60 s.""",
})

OBJ_DOCS = {
    "button": """  "button": {"pos": [x, y, z],         # centre of the button's front face, world frame
             "normal": [nx, ny, 0.0],  # unit vector out of the panel (towards the side you press from)
             "pressed": bool},""",
    "panel": """  "panel": {"center": [x, y, z], "yaw": float, "half_size": [hx, hy, hz]},   # box the button is mounted on""",
    "wall": """  "wall":  {"center": [x, y, z], "yaw": float, "half_size": [hx, hy, hz]},   # box obstacle""",
    "gates": """  "gates": [box, box],   # the two wall slabs, each {"center", "yaw", "half_size"}; the gap is between them""",
    "box": """  "box": {"center": [x, y, z], "yaw": float, "half_size": [hx, hy, hz], "lin_vel": [vx, vy]},""",
    "goal": """  "goal": {"pos": [x, y]},              # target for the box centre""",
}
TASK_OBJS = {"push_then_press": ["box", "goal", "button", "panel"], "box_push": ["box", "goal"], "narrow_gate_button": ["button", "panel", "gates"],
             "low_shelf_button": ["button", "panel"]}

POSTURE_NOTE = """\
Posture details: in "squat" the pelvis goes to "squat_height" (optional action key, metres,
clamped to [0.57, 0.72], default 0.65); "kneel" puts the pelvis at about 0.49 m with one knee
on the ground. Hand targets stay in the pelvis frame, so they move down with the pelvis.
Change posture only while standing still; set "posture": "stand" before walking again."""


def _obs_for(task):
    """OBS listing only the task's objects."""
    head, tail = OBS.split('  "button":', 1)
    tail = tail[tail.index('  "prev_action"'):]
    return head + "\n".join(OBJ_DOCS[k] for k in TASK_OBJS[task]) + "\n" + tail


def build(task="obstacle_button", memory=None):
    """memory: AS3 experience-memory text (memory_<task>.md), placed after the interface and before
    "What to write". None gives the AS1/AS2 prompt byte for byte."""
    if task == "obstacle_button":                       # byte-identical to the AS1 prompt
        parts = [TASKS[task], ROBOT, OBS, ACT, FORMAT]
    else:
        parts = [TASKS[task], ROBOT, _obs_for(task), ACT + "\n" + POSTURE_NOTE, FORMAT]
    if memory:
        parts.insert(-1, memory.strip())
    return "\n\n".join(parts)
