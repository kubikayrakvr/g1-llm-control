# Scripted feasibility policy for narrow_gate_button: line up 0.8 m before the gap, turn
# sideways (heading along the wall), side-step through the gap with the arms down, then walk
# to the button standoff, face the panel and press with the left hand (closed loop).
import math


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _go(r, goal, head, speed=0.45):
    e = (goal[0] - r["pos"][0], goal[1] - r["pos"][1]); d = math.hypot(*e)
    v = [0, 0] if d < 0.05 else [speed * e[0] / d, speed * e[1] / d]
    return d, {"base_velocity": v, "heading": head, "left_hand": None, "right_hand": None}


def policy(obs, state):
    r, g = obs["robot"], obs["gates"]
    A, B = g[0]["center"], g[1]["center"]
    C = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
    u = ((B[0] - A[0]), (B[1] - A[1])); L = math.hypot(*u); u = (u[0] / L, u[1] / L)
    n = (-u[1], u[0])
    if (r["pos"][0] - C[0]) * n[0] + (r["pos"][1] - C[1]) * n[1] > 0 and "phase" not in state:
        n = (-n[0], -n[1])                          # n points from the robot's side through the gap
    state.setdefault("phase", "line_up")
    through = math.atan2(n[1], n[0]); side = _wrap(through + math.pi / 2)
    if state["phase"] == "line_up":
        pre = (C[0] - 0.8 * n[0], C[1] - 0.8 * n[1])
        d, a = _go(r, pre, math.atan2(pre[1] - r["pos"][1], pre[0] - r["pos"][0]) if math.dist(pre, r["pos"][:2]) > 0.6 else side)
        if d < 0.08 + 0.35 * math.hypot(*r["lin_vel"]):
            state["phase"] = "turn"
            return {"base_velocity": [0, 0], "heading": side}, state
        return a, state
    if state["phase"] == "turn":                    # closed loop on yaw: SONIC stops ~10% short
        state.setdefault("cmd", side); state.setdefault("t_turn", obs["t"])
        err = _wrap(side - r["yaw"])
        if abs(err) < 0.12 or obs["t"] - state["t_turn"] > 8.0:
            state["phase"] = "pass"
        elif abs(r["yaw_rate"]) < 0.05 and math.hypot(*r["lin_vel"]) < 0.08 and obs["t"] - state["t_turn"] > 2.0:
            state["cmd"] = _wrap(state["cmd"] + err); state["t_turn"] = obs["t"] - 1.0
        return {"base_velocity": [0, 0], "heading": state["cmd"]}, state
    if state["phase"] == "pass":                    # side-step along n, keep centred on the gap
        s_n = (r["pos"][0] - C[0]) * n[0] + (r["pos"][1] - C[1]) * n[1]
        lat = (r["pos"][0] - C[0]) * u[0] + (r["pos"][1] - C[1]) * u[1]
        if s_n > 0.7:
            state["phase"] = "button"
        v = [0.45 * n[0] - 1.0 * lat * u[0], 0.45 * n[1] - 1.0 * lat * u[1]]
        return {"base_velocity": v, "heading": state.get("cmd", side), "left_hand": None, "right_hand": None}, state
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
