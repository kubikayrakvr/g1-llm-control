# Scripted feasibility policy for box_push (the controller of e3_events.py in policy form): walk to a
# point behind the box on the goal line, push with both hands forward at box-face height
# until 0.30 m remain, then nudge in short bursts until within 0.07 m, then stand still.
import math


def policy(obs, state):
    r, b, G = obs["robot"], obs["box"], obs["goal"]["pos"]
    X = b["center"]
    e = (G[0] - X[0], G[1] - X[1]); gd = math.hypot(*e); u = (e[0] / gd, e[1] / gd)
    head = math.atan2(u[1], u[0])
    behind = (X[0] - 0.75 * u[0], X[1] - 0.75 * u[1])
    hands = {"left_hand": [0.35, 0.18, -0.15], "right_hand": [0.35, -0.18, -0.15]}
    state.setdefault("phase", "approach")
    if state["phase"] == "approach":
        d = (behind[0] - r["pos"][0], behind[1] - r["pos"][1]); dist = math.hypot(*d)
        if dist < 0.10 + 0.35 * math.hypot(*r["lin_vel"]):
            state["phase"] = "align"; state["t1"] = obs["t"]
            return {"base_velocity": [0, 0], "heading": head}, state
        h = math.atan2(d[1], d[0]) if dist > 0.6 else head
        return {"base_velocity": [0.45 * d[0] / dist, 0.45 * d[1] / dist], "heading": h,
                "left_hand": None, "right_hand": None}, state
    if state["phase"] == "align":
        if obs["t"] - state["t1"] > 2.0:
            state["phase"] = "push"
        return dict({"base_velocity": [0, 0], "heading": head}, **hands), state
    want = (X[0] - 0.45 * u[0], X[1] - 0.45 * u[1])
    lat = (want[0] - r["pos"][0]) * -u[1] + (want[1] - r["pos"][1]) * u[0]
    push = [0.45 * u[0] - 1.5 * lat * u[1], 0.45 * u[1] + 1.5 * lat * u[0]]
    if state["phase"] == "push":
        if gd < 0.30:
            state["phase"] = "nudge_wait"; state["t2"] = obs["t"]
            return dict({"base_velocity": [0, 0], "heading": head}, **hands), state
        return dict({"base_velocity": push, "heading": head}, **hands), state
    if gd < 0.07:
        return dict({"base_velocity": [0, 0], "heading": head}, **hands), state
    if state["phase"] == "nudge_wait":
        if obs["t"] - state["t2"] > 2.0 and math.hypot(*r["lin_vel"]) < 0.05:
            state["phase"] = "nudge"; state["t3"] = obs["t"]
        return dict({"base_velocity": [0, 0], "heading": head}, **hands), state
    if obs["t"] - state["t3"] > 0.4:
        state["phase"] = "nudge_wait"; state["t2"] = obs["t"]
        return dict({"base_velocity": [0, 0], "heading": head}, **hands), state
    return dict({"base_velocity": push, "heading": head}, **hands), state
