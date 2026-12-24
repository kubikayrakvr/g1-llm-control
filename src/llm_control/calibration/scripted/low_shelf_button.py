# Scripted feasibility policy for low_shelf_button: stand 0.25 m in front of the button with
# it on the left-hand side, stop, squat to 0.60 m, push the left hand into the button,
# correcting from the measured hand point.
import math


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def policy(obs, state):
    r, b = obs["robot"], obs["button"]
    B, n = b["pos"], b["normal"]
    f = math.atan2(-n[1], -n[0])                   # face the panel
    left = (-math.sin(f), math.cos(f))
    goal = (B[0] + 0.25 * n[0] - 0.16 * left[0], B[1] + 0.25 * n[1] - 0.16 * left[1])   # squatting moves the pelvis back
    e = (goal[0] - r["pos"][0], goal[1] - r["pos"][1]); dist = math.hypot(*e)
    state.setdefault("phase", "go")
    if state["phase"] == "go":
        if dist < 0.06 + 0.35 * math.hypot(*r["lin_vel"]):
            state["phase"] = "settle"; state["t1"] = obs["t"]
            return {"base_velocity": [0, 0], "heading": f}, state
        head = math.atan2(e[1], e[0]) if dist > 0.6 else f
        return {"base_velocity": [0.45 * e[0] / dist, 0.45 * e[1] / dist], "heading": head,
                "left_hand": None, "right_hand": None, "posture": "stand"}, state
    if state["phase"] == "settle":
        if math.hypot(*r["lin_vel"]) < 0.05 and abs(_wrap(r["yaw"] - f)) < 0.07 and obs["t"] - state["t1"] > 1.0:
            if dist > 0.12:
                state["phase"] = "go"
            else:
                state["phase"] = "squat"; state["t2"] = obs["t"]
        return {"base_velocity": [0, 0], "heading": f}, state
    if state["phase"] == "squat":
        if obs["t"] - state["t2"] > 2.5:
            state["phase"] = "press"; state["t3"] = obs["t"]; state["depth"] = 0.0; state["lat"] = [0, 0, 0]
        return {"base_velocity": [0, 0], "heading": f, "posture": "squat", "squat_height": 0.60,
                "left_hand": [0.20, 0.18, 0.0], "right_hand": None}, state
    # press: world target = button front pushed in by `depth`, plus a lateral correction
    if obs["t"] - state.get("t_step", -9) > 1.0:
        state["t_step"] = obs["t"]
        hw = r["left_hand"]["world"]
        err = [B[i] - hw[i] for i in range(3)]
        along = sum(err[i] * n[i] for i in range(3))
        state["lat"] = [max(-0.04, min(0.04, err[i] - along * n[i])) for i in range(3)]
        state["depth"] = min(0.08, state["depth"] + 0.015)
    tgt = [B[i] - n[i] * state["depth"] + state["lat"][i] for i in range(3)]
    c, s = math.cos(r["yaw"]), math.sin(r["yaw"])
    dx, dy, dz = tgt[0] - r["pos"][0], tgt[1] - r["pos"][1], tgt[2] - r["pos"][2]
    return {"base_velocity": [0, 0], "heading": f, "posture": "squat", "squat_height": 0.60,
            "left_hand": [c * dx + s * dy, -s * dx + c * dy, dz], "right_hand": None}, state
