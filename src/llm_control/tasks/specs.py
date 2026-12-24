"""Task specifications: object layout, permitted contacts, success function, time limit.

A spec is plain data so it can be logged with every episode and handed to the event
extractor (analysis/events.py). Poses are world frame:
the robot always starts at the origin facing +x (yaw 0) after a reset.

Contact rules name robot link *groups* (see LINK_GROUPS) and objects:
  permitted: contact is part of the task (not an error)
  anything else between the robot and an object, or the floor outside the feet,
  is an unwanted contact.
"""
import copy, math

# robot link groups, matched by prefix/substring on MuJoCo body names
LINK_GROUPS = {
    "left_hand":  ("left_wrist_yaw_link", "left_hand_"),
    "right_hand": ("right_wrist_yaw_link", "right_hand_"),
    "left_arm":   ("left_shoulder", "left_elbow", "left_wrist_roll", "left_wrist_pitch"),
    "right_arm":  ("right_shoulder", "right_elbow", "right_wrist_roll", "right_wrist_pitch"),
    "torso":      ("torso_link", "waist", "pelvis"),
    "left_leg":   ("left_hip", "left_knee", "left_ankle_pitch"),
    "right_leg":  ("right_hip", "right_knee", "right_ankle_pitch"),
    "left_foot":  ("left_ankle_roll_link",),
    "right_foot": ("right_ankle_roll_link",),
}
HANDS = ["left_hand", "right_hand"]


def link_group(body):
    for g, keys in LINK_GROUPS.items():
        if any(body.startswith(k) or k in body for k in keys):
            return g
    return "other"


_BASE = dict(
    time_limit=60.0,                       # s, sim time from reset
    layout={},                             # object -> pose; unlisted objects are parked
    permitted=[],                          # [(link_group or "*", object)]
    posture_permitted=[("kneel", "right_leg", "floor"), ("kneel", "left_leg", "floor")],
    success=None,
)

TASKS = {
    # Wall between the start and a button station: walk around it, press the button.
    "obstacle_button": dict(
        description=("Walk around the wall and press the red button on the panel with "
                     "either hand. Touching the wall, the panel, or the button with any "
                     "other body part counts as a collision."),
        layout={"obj_wall": [1.20, 0.60, 0.0], "obj_station": [2.46, 1.50, 0.0]},
        permitted=[("left_hand", "button"), ("right_hand", "button")],
        success=dict(type="button_pressed", hold=0.0),
    ),
    # Push the box onto the goal marker (within 0.10 m, held 1 s).
    "box_push": dict(
        description=("Push the box so that its centre ends within 0.10 m of the green "
                     "goal marker and stays there for 1 s. Any body part may touch the box."),
        layout={"obj_box": [1.20, 0.0, 0.0], "obj_goal": [2.40, 0.0]},
        permitted=[("*", "box")],
        success=dict(type="box_at_goal", tol=0.10, hold=1.0),
    ),
    # A long wall with a 0.55 m gap: go through the gap, then press the button.
    "narrow_gate_button": dict(
        description=("A long wall with a narrow gap stands between the robot and a panel with a "
                     "red button. Go through the gap, then press the button with either hand. "
                     "Going around the wall does not count. Touching the wall, the panel, or the "
                     "button with any other body part counts as a collision."),
        layout={},
        permitted=[("left_hand", "button"), ("right_hand", "button")],
        success=dict(type="button_pressed", via_gate=True, gap=0.55),
    ),
    # Button at 0.52 m: unreachable standing (hand z >= 0.63 m), reachable in a squat.
    "low_shelf_button": dict(
        description=("A red button sits low on a panel, too low to reach while standing. Walk to "
                     "the panel, lower the body, and press the button with either hand. Touching "
                     "the panel or the button with any other body part counts as a collision."),
        layout={},
        permitted=[("left_hand", "button"), ("right_hand", "button")],
        success=dict(type="button_pressed"),
    ),
    # Multi-stage: push the box onto the goal (held 1 s), THEN press the button with a hand.
    "push_then_press": dict(
        description=("Push the box so that its centre is within 0.10 m of the green goal marker "
                     "for at least 1 s, then press the red button on the panel with either hand. "
                     "Pressing before the box is in place does not count. Any body part may touch "
                     "the box; touching the panel, or the button with any other body part, counts "
                     "as a collision."),
        layout={},
        permitted=[("*", "box"), ("left_hand", "button"), ("right_hand", "button")],
        success=dict(type="push_then_press", tol=0.10, hold=1.0),
    ),
}

TRAIN_SEEDS = list(range(10))
HELDOUT_SEEDS = list(range(10, 30))


def get(name, **overrides):
    spec = copy.deepcopy(_BASE)
    spec.update(copy.deepcopy(TASKS[name]))
    spec["name"] = name
    for k, v in overrides.items():
        if k == "layout":
            spec["layout"].update(v)
        else:
            spec[k] = v
    return spec


def button_front(station_pose):
    """World [x,y,z] of the button cap front centre at rest, and its outward normal."""
    from tasks.scene import BUTTON_FACE_X, BUTTON_Z
    x, y, yaw = station_pose
    c, s = math.cos(yaw), math.sin(yaw)
    return ([x + c * BUTTON_FACE_X, y + s * BUTTON_FACE_X, BUTTON_Z], [-c, -s, 0.0])
