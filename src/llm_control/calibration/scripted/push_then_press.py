# Scripted feasibility policy for push_then_press: the box_push script until the box has
# sat within 0.07 m of the goal for 1.5 s, then the closed-loop button press.
import math


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _go(r, goal, head, speed=0.45):
    e = (goal[0] - r["pos"][0], goal[1] - r["pos"][1]); d = math.hypot(*e)
    v = [0, 0] if d < 0.05 else [speed * e[0] / d, speed * e[1] / d]
    return d, {"base_velocity": v, "heading": head, "left_hand": None, "right_hand": None}

def push_policy(obs, state):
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


def policy(obs, state):
    r = obs["robot"]
    X, G = obs["box"]["center"], obs["goal"]["pos"]
    gd = math.hypot(G[0] - X[0], G[1] - X[1])
    if not state.get("pushed"):
        if gd < 0.08:
            state.setdefault("t_in", obs["t"])
            if obs["t"] - state["t_in"] > 1.5:
                state["pushed"] = True; state["phase"] = "backoff"; state["t_b"] = obs["t"]
        else:
            state.pop("t_in", None)
        if not state.get("pushed"):
            return push_policy(obs, state)
    if state["phase"] == "backoff":             # step back from the box before turning
        if obs["t"] - state["t_b"] > 1.2:
            state["phase"] = "button"
        h = r["yaw"]
        return {"base_velocity": [-0.45 * math.cos(h), -0.45 * math.sin(h)], "heading": h,
                "left_hand": None, "right_hand": None}, state
    b = obs["button"]; Bt, nb = b["pos"], b["normal"]
    f = math.atan2(-nb[1], -nb[0]); left = (-math.sin(f), math.cos(f))
    goal = (Bt[0] + 0.30 * nb[0] - 0.18 * left[0], Bt[1] + 0.30 * nb[1] - 0.18 * left[1])
    if state["phase"] == "button":
        d, a = _go(r, goal, math.atan2(goal[1] - r["pos"][1], goal[0] - r["pos"][0]) if math.dist(goal, r["pos"][:2]) > 0.6 else f)
        if d < 0.08 + 0.55 * math.hypot(*r["lin_vel"]):
            state["phase"] = "face"; state["t1"] = obs["t"]
            return {"base_velocity": [0, 0], "heading": f}, state
        return a, state
    if state["phase"] == "face":                    # closed loop on yaw (SONIC stops short)
        state.setdefault("fcmd", f)
        err = _wrap(f - r["yaw"])
        still = math.hypot(*r["lin_vel"]) < 0.05 and abs(r["yaw_rate"]) < 0.05
        if still and obs["t"] - state["t1"] > 1.0 and (abs(err) < 0.10 or obs["t"] - state["t1"] > 8.0):
            state["phase"] = "press"; state["depth"] = 0.0; state["lat"] = [0, 0, 0]
        elif still and obs["t"] - state["t1"] > 2.0:
            state["fcmd"] = _wrap(state["fcmd"] + err); state["t1"] = obs["t"] - 1.0
        return {"base_velocity": [0, 0], "heading": state["fcmd"]}, state
    if obs["t"] - state.get("t_step", -9) > 1.0:
        state["t_step"] = obs["t"]
        hw = r["left_hand"]["world"]
        err = [Bt[i] - hw[i] for i in range(3)]
        along = sum(err[i] * nb[i] for i in range(3))
        state["lat"] = [max(-0.04, min(0.04, err[i] - along * nb[i])) for i in range(3)]
        state["depth"] = min(0.08, state["depth"] + 0.015)
    tgt = [Bt[i] - nb[i] * state["depth"] + state["lat"][i] for i in range(3)]
    c, s = math.cos(r["yaw"]), math.sin(r["yaw"])
    dx, dy, dz = tgt[0] - r["pos"][0], tgt[1] - r["pos"][1], tgt[2] - r["pos"][2]
    return {"base_velocity": [0, 0], "heading": f, "left_hand": [c * dx + s * dy, -s * dx + c * dy, dz],
            "right_hand": [0.15, -0.22, -0.10]}, state
