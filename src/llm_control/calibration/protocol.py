"""E1 action-space characterisation protocol (channel-independent, no dependencies).

A protocol is a list of Segment(name, group, seconds, cmd). `cmd` is an abstract
command that each channel adapter in run_protocol.py maps to its own wire format:

  mode    "idle" | "slow" | "walk" | "squat" | "kneel"
  dir     movement direction in rad, relative to the commanded facing (0 = forward)
  speed   m/s (-1 = planner default)
  wz      yaw rate in rad/s (positive = CCW)
  height  pelvis height for squat/kneel (m)
  wrists  14 floats, pelvis frame: L xyz + wxyz, R xyz + wxyz; None = no wrist command
          (ZMQ then sends no vr_* fields; ROS 2 always needs wrists, so it uses NEUTRAL)

Wrist targets are SONIC "VR 3-point" hand points: the wrist_yaw_link origin plus a
local offset (0.18, -/+0.025, 0), expressed in the pelvis frame
(g1_deploy_onnx_ref.cpp GatherVR3PointPosition).
"""
from dataclasses import dataclass, field
import math

IDENT = [1.0, 0.0, 0.0, 0.0]


def wrists(left_xyz, right_xyz=None):
    """Both wrists with identity orientation; right defaults to the mirror of left."""
    if right_xyz is None:
        right_xyz = [left_xyz[0], -left_xyz[1], left_xyz[2]]
    return list(left_xyz) + IDENT + list(right_xyz) + IDENT


NEUTRAL = wrists([0.10, 0.18, 0.02])        # pose known to keep the robot standing


@dataclass
class Segment:
    name: str
    group: str
    seconds: float
    cmd: dict = field(default_factory=dict)


def cmd(mode="idle", dir=0.0, speed=-1.0, wz=0.0, height=-1.0, wrists=NEUTRAL):
    return dict(mode=mode, dir=dir, speed=speed, wz=wz, height=height, wrists=wrists)


def idle(seconds, group="settle", name="idle", w=NEUTRAL):
    return Segment(name, group, seconds, cmd(wrists=w))


WRIST_TARGETS = {
    "neutral":     [0.10, 0.18, 0.02],
    "fwd_mid":     [0.25, 0.18, 0.05],
    "fwd_far":     [0.35, 0.18, 0.10],
    "high":        [0.25, 0.20, 0.25],
    "very_high":   [0.20, 0.18, 0.35],
    "wide":        [0.15, 0.35, 0.10],
    "low_fwd":     [0.25, 0.18, -0.15],
    "inward":      [0.30, 0.05, 0.10],
}


def repeat_block(k):
    """30 s block repeated to measure run-to-run spread."""
    g = f"repeat{k}"
    return [
        Segment("fwd", g, 5.0, cmd("slow", 0.0, 0.4)),
        Segment("turn_l", g, 3.0, cmd(wz=0.6)),
        Segment("left", g, 4.0, cmd("slow", math.pi / 2, 0.4)),
        Segment("diag", g, 4.0, cmd("slow", math.pi / 4, 0.4)),
        Segment("reach", g, 4.0, cmd(wrists=wrists(WRIST_TARGETS["fwd_far"]))),
        Segment("turn_r", g, 3.0, cmd(wz=-0.6)),
        Segment("stop", g, 7.0, cmd()),
    ]


def build():
    P = []
    # 0) settle, and (ZMQ only) the robot's natural hand points without wrist commands
    P += [idle(4.0), Segment("natural", "natural", 5.0, cmd(wrists=None)), idle(3.0)]

    # 1) forward speed sweep; each step followed by an idle to measure stopping
    for mode, v in [("slow", 0.2), ("slow", 0.4), ("slow", 0.6), ("slow", 0.8),
                    ("walk", -1.0), ("walk", 1.2)]:
        P += [Segment(f"{mode}_{v:+.1f}", "speed", 5.0, cmd(mode, 0.0, v)),
              Segment(f"stop_after_{mode}_{v:+.1f}", "stop", 3.0, cmd())]

    # 2) direction sweep: 16 directions at 0.4 m/s, heading held
    for k in range(16):
        d = k * math.pi / 8
        P += [Segment(f"dir_{k * 22.5:05.1f}", "direction", 3.0, cmd("slow", d, 0.4)),
              Segment("idle", "settle", 1.0, cmd())]

    # 3) turn-in-place rates
    for wz in [0.3, -0.3, 0.6, -0.6, 1.0, -1.0]:
        P += [Segment(f"turn_{wz:+.1f}", "turn", 4.0, cmd(wz=wz)),
              Segment(f"settle_turn_{wz:+.1f}", "turn_settle", 2.5, cmd())]

    # 4) height: static squat / kneel targets, standing in between
    for mode, h in [("squat", 0.70), ("squat", 0.60), ("squat", 0.50),
                    ("kneel", 0.40), ("kneel", 0.30)]:
        P += [Segment(f"{mode}_{h:.2f}", "height", 5.0, cmd(mode, height=h)),
              Segment("stand", "settle", 4.0, cmd())]

    # 5) wrist targets while standing (steady state measured over the last 1.5 s)
    for name, xyz in WRIST_TARGETS.items():
        P.append(Segment(f"wrist_{name}", "wrist_stand", 4.0, cmd(wrists=wrists(xyz))))
    P.append(Segment("wrist_asym", "wrist_stand", 4.0,
                     cmd(wrists=wrists(WRIST_TARGETS["high"], [0.10, -0.18, 0.02]))))
    P.append(idle(3.0))

    # 6) the same wrist targets while walking forward at 0.4 m/s
    for name in ["neutral", "fwd_far", "high", "wide"]:
        w = wrists(WRIST_TARGETS[name])
        P += [Segment(f"walkwrist_{name}", "wrist_walk", 6.0, cmd("slow", 0.0, 0.4, wrists=w)),
              Segment("stop", "settle", 3.0, cmd(wrists=w))]
    P.append(idle(3.0))

    # 7) repeatability
    for k in range(3):
        P += repeat_block(k)
    return P


def build_e1b():
    """E1b long holds: separate start-up transient from steady-state tracking.

    Each direction is held 10 s (~9 gait cycles) and each wrist target 8 s.
    """
    P = [idle(5.0)]
    for deg in [0, 22.5, 45, 67.5, 90, 135, 180, 225, 270, 315]:
        P += [Segment(f"hold_dir_{deg:05.1f}", "hold_direction", 10.0,
                      cmd("slow", math.radians(deg), 0.5)),
              Segment("idle", "settle", 3.0, cmd())]
    for name in ["neutral", "fwd_far", "high", "wide"]:
        P.append(Segment(f"hold_wrist_{name}", "hold_wrist", 8.0,
                         cmd(wrists=wrists(WRIST_TARGETS[name]))))
    P.append(idle(3.0))
    return P


import os
PROTOCOL = {"e1": build, "e1b": build_e1b}[os.environ.get("E1_PROTOCOL", "e1")]()

if __name__ == "__main__":
    total = sum(s.seconds for s in PROTOCOL)
    print(f"{len(PROTOCOL)} segments, {total:.0f} s ({total / 60:.1f} min)")
