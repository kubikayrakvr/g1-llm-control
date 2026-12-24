#!/usr/bin/env python3
"""E2: RobotAPI validation. Closed-loop waypoint-and-reach, N episodes with resets.

Run through robot_api/run_with_sim.sh (results go to $RUN_OUT):
  bash src/llm_control/robot_api/run_with_sim.sh OUT_DIR \
       src/llm_control/calibration/e2_waypoint_reach.py --episodes 5

Every control decision uses get_state() (20 Hz loop):
  1. W1 (1.5, 0), W2 (1.5, 1.5): steer toward the goal from the measured pose; stop
     early to absorb overshoot; if the settled pose misses the tolerance, re-approach.
  2. Standoff in front of a virtual button B = (2.40, 1.50, 0.86), face +x (yaw 0).
  3. Reach B with the left hand point: command the pelvis-frame target computed from
     the measured pelvis pose, then servo on the measured world hand error.
  4. Return to the origin.
"""
import argparse, json, math, os, pathlib, time

import numpy as np

from robot_api import RobotAPI

POS_TOL = 0.20          # m, settled waypoint success (E1 repeat spread ~0.2-0.5 m open loop)
HEAD_TOL = math.radians(10)
REACH_TOL = 0.05        # m, hand point to button
BUTTON = np.array([2.40, 1.50, 0.86])
REACH_NOMINAL = np.array([0.30, 0.18])   # pelvis-frame (x, y) of the button at the standoff:
                                         # mid-workspace, ±0.10 m in x, ±0.17 m in y
RIGHT_HAND_PARK = [0.25, -0.18, 0.05]
LOOP = 0.05             # s, 20 Hz


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def xy(st):
    return np.array(st["pos"][:2])


def goto(api, goal, final_heading=None, timeout=45.0, max_corrections=4):
    """Closed-loop walk to goal (x, y). Returns metrics."""
    goal = np.asarray(goal, float)
    t0 = time.time()
    start = xy(api.get_state())
    seg = goal - start
    seg_len = np.linalg.norm(seg) + 1e-9
    cross, max_tilt, contacts, corrections = [], 0.0, set(), -1
    settled_err = None
    while time.time() - t0 < timeout and corrections < max_corrections:
        corrections += 1
        # --- approach -------------------------------------------------------------
        while time.time() - t0 < timeout:
            st = api.get_state()
            if st["fallen"]:
                return dict(ok=False, fell=True, t=time.time() - t0)
            p = xy(st)
            e = goal - p
            dist = np.linalg.norm(e)
            u, r = seg / seg_len, p - start
            cross.append(abs(u[0] * r[1] - u[1] * r[0]))
            max_tilt = max(max_tilt, st["tilt_deg"]); contacts.update(st["floor_contacts"])
            # stop distance grows with speed (E1: 0.13 m at 0.4, 0.33 m at 0.6)
            v = math.hypot(*st["lin_vel"][:2])
            if dist < 0.06 + 0.35 * v:
                break
            if dist > 0.6:
                api.set_heading(math.atan2(e[1], e[0]))       # walk forward: most accurate
            elif final_heading is not None:
                api.set_heading(final_heading)
            if dist < 0.8:                                    # slowest reliable speed near goal
                api.set_base_velocity(0.4 * e[0] / dist, 0.4 * e[1] / dist, frame="world")
            else:
                s = min(0.6, 0.4 + 0.2 * (dist - 0.8))
                api.set_base_velocity(s * e[0] / dist, s * e[1] / dist, frame="world")
            time.sleep(LOOP)
        api.stop()
        if final_heading is not None:
            api.turn_to(final_heading)                         # closed loop on measured yaw
        else:
            api.wait_settled(timeout=6.0)
        st = api.get_state()
        settled_err = float(np.linalg.norm(goal - xy(st)))
        if settled_err <= POS_TOL * 0.75:                       # margin so it stays inside
            break
    st = api.get_state()
    head_err = abs(wrap(st["yaw"] - final_heading)) if final_heading is not None else None
    return dict(ok=settled_err is not None and settled_err <= POS_TOL
                and (head_err is None or head_err <= HEAD_TOL),
                fell=False, t=time.time() - t0, settled_err=settled_err,
                heading_err_deg=math.degrees(head_err) if head_err is not None else None,
                corrections=corrections, cross_track_max=float(max(cross or [0])),
                cross_track_mean=float(np.mean(cross or [0])), max_tilt=max_tilt,
                floor_contacts=sorted(contacts),
                yaw_vs_cmd_deg=math.degrees(wrap(st["yaw"] - st["cmd_heading"])))


def pelvis_frame(st, pw):  # same maths as RobotAPI.world_to_pelvis
    """World point -> pelvis frame using the measured pelvis pose."""
    w, x, y, z = st["quat"]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R.T @ (np.asarray(pw) - np.asarray(st["pos"]))


def reach(api, target_world, iters=6, settle=1.5):
    """Closed-loop reach with the left hand point. Returns metrics."""
    t0 = time.time()
    st = api.get_state()
    cmd = pelvis_frame(st, target_world)
    hist, clamped_any = [], False
    for k in range(iters):
        L, _ = api.set_wrist_targets(list(cmd), RIGHT_HAND_PARK)
        clamped_any |= bool(np.linalg.norm(np.array(L) - cmd) > 1e-6)
        time.sleep(settle)
        errs = []
        for _ in range(10):                                   # 0.5 s average
            st = api.get_state()
            errs.append(np.asarray(target_world) - np.asarray(st["hands"]["left"]["world"]))
            time.sleep(LOOP)
        e_world = np.mean(errs, 0)
        hist.append(float(np.linalg.norm(e_world)))
        if hist[-1] <= REACH_TOL:
            break
        # feed the world error back into the pelvis-frame command
        cmd = np.array(L) + pelvis_frame(dict(st, pos=[0, 0, 0]), e_world)
    return dict(ok=hist[-1] <= REACH_TOL, err_first=hist[0], err_final=hist[-1],
                iterations=len(hist), err_history=hist, clamped=clamped_any,
                t=time.time() - t0)


def episode(api, k):
    res = dict(episode=k)
    res["reset"] = api.reset()
    t0 = time.time()
    res["w1"] = goto(api, (1.5, 0.0))
    res["w2"] = goto(api, (1.5, 1.5)) if not res["w1"]["fell"] else None
    standoff = tuple(BUTTON[:2] - REACH_NOMINAL)          # facing +x, so no rotation needed
    res["standoff"] = goto(api, standoff, final_heading=0.0) if res["w2"] and not res["w2"]["fell"] else None
    if res["standoff"] and not res["standoff"]["fell"]:
        # closed loop on reachability: re-place the base if the button is out of the box
        res["replace"] = []
        for _ in range(2):
            if api.in_wrist_workspace(api.world_to_pelvis(BUTTON)):
                break
            res["replace"].append(goto(api, standoff, final_heading=0.0))
        res["reach"] = reach(api, BUTTON)
        api.release_wrists(); time.sleep(1.0)
        res["home"] = goto(api, (0.0, 0.0), final_heading=0.0)
    parts = [res.get(p) for p in ("w1", "w2", "standoff", "reach", "home")]
    res["success"] = all(p is not None and p.get("ok") for p in parts)
    res["fell"] = any(p is not None and p.get("fell") for p in parts)
    res["t_task"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5)
    a = ap.parse_args()
    out = pathlib.Path(os.environ.get("RUN_OUT", "."))
    api = RobotAPI()
    try:
        print("[e2] start:", api.start(), flush=True)
        results = []
        for k in range(a.episodes):
            r = episode(api, k)
            results.append(r)
            (out / "e2_results.json").write_text(json.dumps(results, indent=1, default=float))
            (out / f"commands_ep{k}.json").write_text(json.dumps(list(api.commands), default=float))
            api.commands.clear()
            w = [r[p]["settled_err"] for p in ("w1", "w2", "standoff", "home") if r.get(p)]
            print(f"[e2] ep {k}: success={r['success']} fell={r['fell']} t={r['t_task']:.0f}s "
                  f"reset={r['reset']['reset_s']:.1f}s settled={r['reset']['settled']} "
                  f"wp_err={[round(x, 3) for x in w]} "
                  f"reach={r.get('reach', {}).get('err_history')}", flush=True)
    finally:
        api.close()


if __name__ == "__main__":
    main()
