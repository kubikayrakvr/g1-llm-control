import math
import numpy as np


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _unit2(v):
    n = math.hypot(v[0], v[1])
    if n < 1e-9:
        return np.array([1.0, 0.0], dtype=float), 0.0
    return np.array([v[0] / n, v[1] / n], dtype=float), n


def _world_to_pelvis_yaw(pt3, rob_pos3, rob_yaw):
    dx = pt3[0] - rob_pos3[0]
    dy = pt3[1] - rob_pos3[1]
    dz = pt3[2] - rob_pos3[2]
    cs, sn = math.cos(rob_yaw), math.sin(rob_yaw)
    return np.array([cs * dx + sn * dy, -sn * dx + cs * dy, dz], dtype=float)


def _point_to_obb(pt, obb):
    c, yaw, hx, hy = obb
    cs, sn = math.cos(yaw), math.sin(yaw)
    dx, dy = pt[0] - c[0], pt[1] - c[1]
    lx = cs * dx + sn * dy
    ly = -sn * dx + cs * dy
    clx = _clamp(lx, -hx, hx)
    cly = _clamp(ly, -hy, hy)
    rx, ry = lx - clx, ly - cly
    dist = math.hypot(rx, ry)
    if dist > 1e-9:
        nlx, nly = rx / dist, ry / dist
    else:
        px = hx - abs(lx)
        py = hy - abs(ly)
        if px <= py:
            nlx = 1.0 if lx >= 0.0 else -1.0
            nly = 0.0
            dist = -px
        else:
            nlx = 0.0
            nly = 1.0 if ly >= 0.0 else -1.0
            dist = -py
    nx = cs * nlx - sn * nly
    ny = sn * nlx + cs * nly
    return dist, np.array([nx, ny], dtype=float)


def _seg_hits_inflated_obb(a, b, obb, r):
    c, yaw, hx, hy = obb
    cs, sn = math.cos(yaw), math.sin(yaw)
    ax, ay = a[0] - c[0], a[1] - c[1]
    bx, by = b[0] - c[0], b[1] - c[1]
    p0x, p0y = cs * ax + sn * ay, -sn * ax + cs * ay
    p1x, p1y = cs * bx + sn * by, -sn * bx + cs * by
    dx, dy = p1x - p0x, p1y - p0y
    ex, ey = hx + r, hy + r
    tmin, tmax = 0.0, 1.0
    for p0, d, e in ((p0x, dx, ex), (p0y, dy, ey)):
        if abs(d) < 1e-9:
            if p0 < -e or p0 > e:
                return False
        else:
            t1 = (-e - p0) / d
            t2 = (e - p0) / d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _inflated_obb_corners(obb, r, eps=0.05):
    c, yaw, hx, hy = obb
    cs, sn = math.cos(yaw), math.sin(yaw)
    ex, ey = hx + r + eps, hy + r + eps
    corners = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            lx, ly = sx * ex, sy * ey
            wx = c[0] + cs * lx - sn * ly
            wy = c[1] + sn * lx + cs * ly
            corners.append(np.array([wx, wy], dtype=float))
    return corners


def _plan_path_2d(start, goal, obstacles):
    # Adjust obstacle radii if start or goal is inside an inflated obstacle
    eff_obs = []
    for obb, r in obstacles:
        ds, _ = _point_to_obb(start, obb)
        dg, _ = _point_to_obb(goal, obb)
        r_eff = min(r, max(0.02, min(ds, dg) - 0.02))
        if r_eff > 0.01:
            eff_obs.append((obb, r_eff))

    def seg_clear(a, b):
        for obb, r_eff in eff_obs:
            if _seg_hits_inflated_obb(a, b, obb, r_eff):
                return False
        return True

    if seg_clear(start, goal):
        return [goal]

    nodes = [start, goal]
    for obb, r_eff in eff_obs:
        for corner in _inflated_obb_corners(obb, r_eff, eps=0.05):
            ok = True
            for obb2, r2 in eff_obs:
                if _seg_hits_inflated_obb(corner, corner, obb2, r2):
                    ok = False
                    break
            if ok:
                nodes.append(corner)

    n = len(nodes)
    dist = [1e9] * n
    prev = [-1] * n
    used = [False] * n
    dist[0] = 0.0

    for _ in range(n):
        u = -1
        best = 1e9
        for i in range(n):
            if not used[i] and dist[i] < best:
                best = dist[i]
                u = i
        if u == -1 or u == 1:
            break
        used[u] = True
        pu = nodes[u]
        for v in range(n):
            if used[v]:
                continue
            pv = nodes[v]
            w = math.hypot(pv[0] - pu[0], pv[1] - pu[1])
            if dist[u] + w < dist[v] and seg_clear(pu, pv):
                dist[v] = dist[u] + w
                prev[v] = u

    if prev[1] == -1:
        return [goal]

    path = []
    cur = 1
    while cur != 0 and cur != -1:
        path.append(nodes[cur])
        cur = prev[cur]
    path.reverse()
    return path


def _clamp_walk_vel(v, vmin=0.40, vmax=0.80):
    spd = math.hypot(v[0], v[1])
    if spd < 1e-6:
        return np.array([0.0, 0.0], dtype=float)
    s = _clamp(spd, vmin, vmax)
    return np.array([v[0] * s / spd, v[1] * s / spd], dtype=float)


def _safe_panel_vel(v_cmd, rob_pos, panel_obb, min_dist=0.46):
    spd = math.hypot(v_cmd[0], v_cmd[1])
    d_now, n_out = _point_to_obb(rob_pos, panel_obb)
    if d_now < min_dist:
        # Remove inward component and push away from panel
        vn = float(np.dot(v_cmd, n_out))
        if spd < 0.05:
            if d_now < min_dist - 0.04:
                return _clamp_walk_vel(n_out * 0.42, 0.40, 0.50)
            return np.array([0.0, 0.0], dtype=float)
        v_tan = v_cmd - min(0.0, vn) * n_out
        v_safe = v_tan + max(0.0, (min_dist - d_now) * 3.0 + 0.20) * n_out
        return _clamp_walk_vel(v_safe, 0.40, 0.60)

    if spd < 0.05:
        return np.array([0.0, 0.0], dtype=float)

    # Lookahead check
    p_next = rob_pos + 0.25 * v_cmd
    d_next, n_next = _point_to_obb(p_next, panel_obb)
    if d_next < min_dist:
        vn = float(np.dot(v_cmd, n_next))
        if vn < 0.0:
            v_tan = v_cmd - vn * n_next
            t_spd = math.hypot(v_tan[0], v_tan[1])
            if t_spd > 0.05:
                v_safe = v_tan + 0.15 * n_next
            else:
                # Choose tangential direction perpendicular to normal
                v_safe = np.array([-n_next[1], n_next[0]], dtype=float) * 0.42 + 0.15 * n_next
            return _clamp_walk_vel(v_safe, 0.40, 0.65)
    return _clamp_walk_vel(v_cmd, 0.40, 0.80)


def _clamp_hand(pt, is_left):
    if pt is None:
        return None
    x = _clamp(float(pt[0]), 0.15, 0.40)
    y = _clamp(float(pt[1]), -0.05, 0.35) if is_left else _clamp(float(pt[1]), -0.35, 0.05)
    z = _clamp(float(pt[2]), -0.15, 0.28)
    return [x, y, z]


def _choose_staging(box_pos, push_dir, panel_obb, min_panel_d=0.48):
    # Try ideal staging behind box, rotate slightly if blocked by panel
    angles = (0.0, 0.35, -0.35, 0.70, -0.70, 1.05, -1.05, 1.45, -1.45, 2.0, -2.0)
    dists = (0.64, 0.52)
    for d in dists:
        for ang in angles:
            cs, sn = math.cos(ang), math.sin(ang)
            rdir = np.array([cs * push_dir[0] - sn * push_dir[1],
                             sn * push_dir[0] + cs * push_dir[1]], dtype=float)
            cand = box_pos - d * rdir
            dp, _ = _point_to_obb(cand, panel_obb)
            if dp >= min_panel_d:
                return cand, rdir
    # Fallback: push away from panel
    _, n_out = _point_to_obb(box_pos, panel_obb)
    return box_pos + 0.60 * n_out, -n_out


def policy(obs, state):
    t = float(obs["t"])
    rob = obs["robot"]
    rob_pos3 = np.array(rob["pos"], dtype=float)
    rob_pos = rob_pos3[:2]
    rob_z = float(rob_pos3[2])
    rob_yaw = float(rob["yaw"])
    rob_vel = np.array(rob["lin_vel"], dtype=float)
    rob_spd = math.hypot(rob_vel[0], rob_vel[1])

    box = obs["box"]
    box_pos3 = np.array(box["center"], dtype=float)
    box_pos = box_pos3[:2]
    box_yaw = float(box["yaw"])
    box_hs = box["half_size"]
    box_vel = np.array(box["lin_vel"], dtype=float)
    box_spd = math.hypot(box_vel[0], box_vel[1])
    box_obb = (box_pos, box_yaw, float(box_hs[0]), float(box_hs[1]))

    goal_pos = np.array(obs["goal"]["pos"], dtype=float)

    panel = obs["panel"]
    panel_pos = np.array(panel["center"][:2], dtype=float)
    panel_yaw = float(panel["yaw"])
    panel_hs = panel["half_size"]
    panel_obb = (panel_pos, panel_yaw, float(panel_hs[0]), float(panel_hs[1]))

    btn = obs["button"]
    btn_pos3 = np.array(btn["pos"], dtype=float)
    btn_pos = btn_pos3[:2]
    btn_z = float(btn_pos3[2])
    btn_n, _ = _unit2(np.array(btn["normal"][:2], dtype=float))
    btn_perp = np.array([-btn_n[1], btn_n[0]], dtype=float)
    btn_yaw = math.atan2(-btn_n[1], -btn_n[0])
    btn_pressed = bool(btn["pressed"])

    # Initialize state on first call
    if not state:
        state["prev_t"] = t
        state["cmd_heading"] = rob_yaw
        state["goal_hold_t"] = 0.0
        state["box_done"] = False
        state["phase"] = "APPROACH"
        state["phase_t0"] = t
        state["posture"] = "stand"
        state["squat_height"] = 0.65
        state["posture_t0"] = t
        # Push tracking
        state["push_prog_t"] = t
        state["push_prog_d"] = math.hypot(box_pos[0] - goal_pos[0], box_pos[1] - goal_pos[1])
        # Fine squat push
        state["sq_sub"] = "turn"
        state["sq_sub_t0"] = t
        state["sq_x"] = 0.15
        state["sq_max_t"] = 0.0
        state["nudge_dir"] = np.array([1.0, 0.0], dtype=float)
        state["nudge_dur"] = 0.25
        # Button pressing
        state["btn_d_stand"] = 0.40 if btn_z < 0.46 else 0.37
        state["btn_posture_bias"] = 0
        state["btn_retry"] = 0
        state["pulse_mode"] = "wait"
        state["pulse_t0"] = t
        state["pulse_dir"] = np.array([0.0, 0.0], dtype=float)
        state["pulse_dur"] = 0.20
        state["active_hand"] = "right_hand"
        state["press_x"] = 0.20
        state["press_iy"] = 0.0
        state["press_iz"] = 0.0
        state["press_max_t"] = 0.0

    dt = max(0.0, min(0.25, t - state["prev_t"]))
    if dt == 0.0:
        dt = 0.1
    state["prev_t"] = t

    box_goal_dist = math.hypot(box_pos[0] - goal_pos[0], box_pos[1] - goal_pos[1])

    # Track box-in-goal timer
    if not state["box_done"]:
        if box_goal_dist < 0.097:
            state["goal_hold_t"] += dt
        else:
            state["goal_hold_t"] = 0.0
        if state["goal_hold_t"] >= 1.25:
            state["box_done"] = True
            state["phase"] = "STAND_FOR_P2"
            state["phase_t0"] = t

    # Default action values
    v_cmd = np.array([0.0, 0.0], dtype=float)
    desired_yaw = state["cmd_heading"]
    left_hand = None
    right_hand = None
    posture = state["posture"]
    squat_height = state["squat_height"]
    use_panel_filter = True
    panel_filter_dist = 0.46

    def set_phase(new_p):
        state["phase"] = new_p
        state["phase_t0"] = t

    # =========================================================================
    # PHASE 1: PUSH BOX TO GOAL AND HOLD FOR >= 1 s
    # =========================================================================
    if not state["box_done"]:
        # Compute box path around panel if needed
        box_path = _plan_path_2d(box_pos, goal_pos, [(panel_obb, 0.58)])
        box_target = box_path[0]
        is_final_leg = (len(box_path) == 1)
        push_dir, push_dist = _unit2(box_target - box_pos)
        push_perp = np.array([-push_dir[1], push_dir[0]], dtype=float)
        push_yaw = math.atan2(push_dir[1], push_dir[0])

        rel = rob_pos - box_pos
        along = float(np.dot(rel, push_dir))
        lat = float(np.dot(rel, push_perp))

        # Immediately hold if box is inside goal and robot is not mid-squat-retract
        if box_goal_dist < 0.094 and state["phase"] not in ("HOLD_GOAL", "STAND_AFTER_SQUAT"):
            set_phase("HOLD_GOAL")

        ph = state["phase"]

        if ph == "HOLD_GOAL":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = rob_yaw
            left_hand = None
            right_hand = None
            # Keep current posture completely motionless while holding
            if box_goal_dist >= 0.098 and box_spd < 0.05:
                if posture != "stand":
                    set_phase("STAND_AFTER_SQUAT")
                else:
                    set_phase("SETTLE")

        elif ph == "STAND_AFTER_SQUAT":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = push_yaw
            left_hand = None
            right_hand = None
            if posture != "stand":
                posture = "stand"
                state["posture_t0"] = t
            if rob_z > 0.72 and (t - state["posture_t0"]) >= 0.4:
                if box_goal_dist < 0.25 and -0.85 <= along <= -0.25 and abs(lat) <= 0.22:
                    state["nudge_dir"] = push_dir
                    state["nudge_dur"] = 0.25 if box_goal_dist < 0.16 else 0.35
                    set_phase("NUDGE_STEP")
                else:
                    set_phase("APPROACH")
            elif (t - state["phase_t0"]) > 1.8:
                set_phase("APPROACH")

        elif ph == "APPROACH":
            posture = "stand"
            staging_pt, eff_dir = _choose_staging(box_pos, push_dir, panel_obb, min_panel_d=0.48)
            eff_yaw = math.atan2(eff_dir[1], eff_dir[0])
            eff_perp = np.array([-eff_dir[1], eff_dir[0]], dtype=float)
            eff_along = float(np.dot(rel, eff_dir))
            eff_lat = float(np.dot(rel, eff_perp))

            # Check if aligned behind box and ready to push
            d_panel_rob, _ = _point_to_obb(rob_pos, panel_obb)
            if (-0.85 <= eff_along <= -0.30 and abs(eff_lat) <= 0.15
                    and abs(_wrap_angle(rob_yaw - eff_yaw)) < 0.42 and d_panel_rob >= 0.44):
                state["push_prog_t"] = t
                state["push_prog_d"] = push_dist
                set_phase("PUSH")
            else:
                path = _plan_path_2d(rob_pos, staging_pt, [(panel_obb, 0.48), (box_obb, 0.46)])
                wp = path[0]
                to_wp, d_wp = _unit2(wp - rob_pos)
                d_stage = math.hypot(staging_pt[0] - rob_pos[0], staging_pt[1] - rob_pos[1])
                if d_stage < 0.16:
                    # Pause and align heading
                    v_cmd = np.array([0.0, 0.0], dtype=float)
                    desired_yaw = eff_yaw
                else:
                    spd = 0.65 if d_stage > 0.75 else 0.43
                    v_cmd = to_wp * spd
                    if d_stage < 0.55:
                        desired_yaw = eff_yaw
                    else:
                        desired_yaw = math.atan2(to_wp[1], to_wp[0])

        elif ph == "PUSH":
            posture = "stand"
            rem = float(np.dot(goal_pos - box_pos, push_dir))

            # Braking condition for final goal
            if is_final_leg and ((rem < 0.14 and box_goal_dist < 0.20 and along > -0.60) or box_goal_dist < 0.10):
                set_phase("SETTLE")
                v_cmd = np.array([0.0, 0.0], dtype=float)
                desired_yaw = push_yaw
            elif along > -0.20 or along < -1.10 or abs(lat) > 0.28:
                set_phase("APPROACH")
                v_cmd = np.array([0.0, 0.0], dtype=float)
                desired_yaw = push_yaw
            else:
                # Progress watchdog
                if push_dist < state["push_prog_d"] - 0.04:
                    state["push_prog_d"] = push_dist
                    state["push_prog_t"] = t
                elif (t - state["push_prog_t"]) > 3.5:
                    set_phase("APPROACH")
                desired_yaw = push_yaw
                v_fwd = 0.48 if (not is_final_leg or push_dist > 0.65) else 0.40
                v_lat = _clamp(-1.8 * lat, -0.24, 0.24)
                v_raw = v_fwd * push_dir + v_lat * push_perp
                v_cmd = _clamp_walk_vel(v_raw, 0.40, 0.52)

        elif ph == "SETTLE":
            posture = "stand"
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = push_yaw
            settled = (rob_spd < 0.06 and box_spd < 0.04) or (t - state["phase_t0"]) > 0.9
            if settled:
                if box_goal_dist < 0.095:
                    set_phase("HOLD_GOAL")
                else:
                    d_panel_rob, _ = _point_to_obb(rob_pos, panel_obb)
                    box_upright = (box_pos3[2] > 0.30)
                    if (is_final_leg and box_goal_dist < 0.24 and box_upright
                            and -0.56 <= along <= -0.25 and abs(lat) <= 0.18
                            and d_panel_rob >= 0.45):
                        state["sq_sub"] = "turn"
                        state["sq_sub_t0"] = t
                        state["sq_x"] = 0.15
                        state["sq_max_t"] = 0.0
                        set_phase("FINE_SQUAT_PUSH")
                    elif (is_final_leg and box_goal_dist < 0.28
                          and -0.85 <= along <= -0.25 and abs(lat) <= 0.20):
                        state["nudge_dir"] = push_dir
                        state["nudge_dur"] = 0.22 if box_goal_dist < 0.16 else 0.32
                        set_phase("NUDGE_STEP")
                    elif -0.85 <= along <= -0.30 and abs(lat) <= 0.15:
                        state["push_prog_t"] = t
                        state["push_prog_d"] = push_dist
                        set_phase("PUSH")
                    else:
                        set_phase("APPROACH")

        elif ph == "NUDGE_STEP":
            posture = "stand"
            desired_yaw = push_yaw
            rem = float(np.dot(goal_pos - box_pos, push_dir))
            if (t - state["phase_t0"]) >= state["nudge_dur"] or box_goal_dist < 0.10 or rem < 0.08:
                v_cmd = np.array([0.0, 0.0], dtype=float)
                set_phase("SETTLE")
            else:
                v_lat = _clamp(-1.5 * lat, -0.18, 0.18)
                v_cmd = _clamp_walk_vel(0.40 * state["nudge_dir"] + v_lat * push_perp, 0.40, 0.42)

        elif ph == "FINE_SQUAT_PUSH":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = push_yaw
            sub = state["sq_sub"]
            if sub == "turn":
                posture = "stand"
                if abs(_wrap_angle(rob_yaw - push_yaw)) < 0.14 or (t - state["sq_sub_t0"]) > 1.2:
                    if rob_spd < 0.07:
                        state["sq_sub"] = "squat"
                        state["sq_sub_t0"] = t
                        posture = "squat"
                        squat_height = 0.57
                        state["posture_t0"] = t
            elif sub == "squat":
                posture = "squat"
                squat_height = 0.57
                if rob_z < 0.61 or (t - state["sq_sub_t0"]) > 1.2:
                    state["sq_sub"] = "push"
                    state["sq_sub_t0"] = t
                    state["sq_x"] = 0.16
                    state["sq_max_t"] = 0.0
            else:
                posture = "squat"
                squat_height = 0.57
                rem = float(np.dot(goal_pos - box_pos, push_dir))
                if box_goal_dist < 0.065 or rem < 0.02:
                    left_hand = None
                    right_hand = None
                    if box_goal_dist < 0.095:
                        set_phase("HOLD_GOAL")
                    else:
                        set_phase("STAND_AFTER_SQUAT")
                else:
                    state["sq_x"] = min(0.40, state["sq_x"] + 0.015)
                    box_p = _world_to_pelvis_yaw(box_pos3, rob_pos3, rob_yaw)
                    by_p = float(box_p[1])
                    left_hand = _clamp_hand([state["sq_x"], by_p + 0.11, -0.15], True)
                    right_hand = _clamp_hand([state["sq_x"], by_p - 0.11, -0.15], False)
                    if state["sq_x"] >= 0.399:
                        state["sq_max_t"] += dt
                    if state["sq_max_t"] > 0.8 or (t - state["sq_sub_t0"]) > 3.5:
                        left_hand = None
                        right_hand = None
                        set_phase("STAND_AFTER_SQUAT")

    # =========================================================================
    # PHASE 2: NAVIGATE TO BUTTON AND PRESS IT
    # =========================================================================
    else:
        ph = state["phase"]
        btn_pre_pt = btn_pos + 0.78 * btn_n
        d_stand = state["btn_d_stand"]
        btn_stand_pt = btn_pos + d_stand * btn_n
        d_along = float(np.dot(rob_pos - btn_pos, btn_n))
        d_lat = float(np.dot(rob_pos - btn_pos, btn_perp))

        if btn_pressed:
            # Keep holding current press posture gently until episode ends
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = btn_yaw
            use_panel_filter = False
            if obs["prev_action"] is not None:
                left_hand = obs["prev_action"].get("left_hand", None)
                right_hand = obs["prev_action"].get("right_hand", None)
                posture = obs["prev_action"].get("posture", posture)
                squat_height = obs["prev_action"].get("squat_height", squat_height)

        elif ph == "STAND_FOR_P2":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = rob_yaw
            left_hand = None
            right_hand = None
            if posture != "stand":
                posture = "stand"
                state["posture_t0"] = t
            if rob_z > 0.72 and (t - state["posture_t0"]) >= 0.35:
                set_phase("GOTO_BTN_PRE")
            elif (t - state["phase_t0"]) > 1.6:
                set_phase("GOTO_BTN_PRE")

        elif ph == "GOTO_BTN_PRE":
            posture = "stand"
            # Skip pre-point if already cleanly on front side of button
            front_clear = (0.30 <= d_along <= 1.05 and abs(d_lat) <= 0.45
                           and not _seg_hits_inflated_obb(rob_pos, btn_stand_pt, panel_obb, 0.30))
            if front_clear or math.hypot(rob_pos[0] - btn_pre_pt[0], rob_pos[1] - btn_pre_pt[1]) < 0.24:
                state["pulse_mode"] = "wait"
                state["pulse_t0"] = t
                set_phase("ALIGN_BTN")
            else:
                obstacles = [(panel_obb, 0.48)]
                d_box_pre, _ = _point_to_obb(btn_pre_pt, box_obb)
                if d_box_pre > 0.50:
                    obstacles.append((box_obb, 0.44))
                path = _plan_path_2d(rob_pos, btn_pre_pt, obstacles)
                wp = path[0]
                to_wp, d_wp = _unit2(wp - rob_pos)
                d_pre = math.hypot(btn_pre_pt[0] - rob_pos[0], btn_pre_pt[1] - rob_pos[1])
                spd = 0.65 if d_pre > 0.70 else 0.43
                v_cmd = to_wp * spd
                if d_pre < 0.55:
                    desired_yaw = btn_yaw
                else:
                    desired_yaw = math.atan2(to_wp[1], to_wp[0])

        elif ph == "ALIGN_BTN":
            posture = "stand"
            desired_yaw = btn_yaw
            panel_filter_dist = 0.33  # allow approaching closely straight in front of button

            # Relax tolerance slightly if taking a long time
            elapsed = t - state["phase_t0"]
            tol_lo = 0.05 if elapsed < 6.0 else 0.07
            tol_hi = 0.04 if elapsed < 6.0 else 0.07
            tol_lat = 0.16 if elapsed < 6.0 else 0.24

            in_window = (d_stand - tol_lo <= d_along <= d_stand + tol_hi) and (abs(d_lat) <= tol_lat)
            yaw_ok = abs(_wrap_angle(rob_yaw - btn_yaw)) < 0.12

            if d_along < d_stand - tol_lo:
                # Too close to panel: step straight back
                v_cmd = _clamp_walk_vel(btn_n * 0.40, 0.40, 0.42)
                state["pulse_mode"] = "wait"
                state["pulse_t0"] = t
            elif in_window:
                v_cmd = np.array([0.0, 0.0], dtype=float)
                if rob_spd < 0.06 and yaw_ok:
                    set_phase("PREP_POSTURE")
            else:
                err = btn_stand_pt - rob_pos
                err_dir, err_dist = _unit2(err)
                p_pred = rob_pos + 0.25 * rob_vel
                d_along_pred = float(np.dot(p_pred - btn_pos, btn_n))
                d_lat_pred = float(np.dot(p_pred - btn_pos, btn_perp))

                if err_dist > 0.24:
                    # Continuous walk with braking anticipation
                    if d_along_pred < d_stand - 0.01 and float(np.dot(rob_vel, -btn_n)) > 0.15:
                        v_cmd = np.array([0.0, 0.0], dtype=float)
                    else:
                        v_cmd = _clamp_walk_vel(err_dir * 0.42, 0.40, 0.45)
                    state["pulse_mode"] = "wait"
                    state["pulse_t0"] = t
                else:
                    # Controlled pulse stepping for fine positioning
                    if state["pulse_mode"] == "wait":
                        v_cmd = np.array([0.0, 0.0], dtype=float)
                        if rob_spd < 0.06 and (t - state["pulse_t0"]) >= 0.30:
                            state["pulse_mode"] = "move"
                            state["pulse_t0"] = t
                            state["pulse_dir"] = err_dir
                            state["pulse_dur"] = 0.10 if err_dist < 0.09 else 0.20
                    else:
                        if (t - state["pulse_t0"]) >= state["pulse_dur"] or d_along < d_stand - 0.02:
                            v_cmd = np.array([0.0, 0.0], dtype=float)
                            state["pulse_mode"] = "wait"
                            state["pulse_t0"] = t
                        else:
                            v_cmd = _clamp_walk_vel(state["pulse_dir"] * 0.40, 0.40, 0.40)

        elif ph == "PREP_POSTURE":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = btn_yaw
            left_hand = None
            right_hand = None
            use_panel_filter = False

            # Select posture based on button z and any retry bias
            eff_bz = btn_z + 0.08 * state["btn_posture_bias"]
            if eff_bz >= 0.68:
                want_posture = "stand"
                want_z = 0.78
                want_sq = 0.65
            elif eff_bz >= 0.46:
                want_posture = "squat"
                want_sq = _clamp(btn_z - 0.05, 0.57, 0.72)
                want_z = want_sq
            else:
                want_posture = "kneel"
                want_z = 0.49
                want_sq = 0.57

            if posture != want_posture or (want_posture == "squat" and abs(squat_height - want_sq) > 0.01):
                if rob_spd < 0.07:
                    posture = want_posture
                    squat_height = want_sq
                    state["posture_t0"] = t

            ready = (abs(rob_z - want_z) < 0.045 and (t - state["posture_t0"]) >= 0.25) or (t - state["phase_t0"]) > 1.5
            if ready:
                btn_p = _world_to_pelvis_yaw(btn_pos3, rob_pos3, rob_yaw)
                if btn_p[0] < 0.26:
                    # Shifted too close to panel: stand up and back up
                    state["btn_d_stand"] = max(0.37, state["btn_d_stand"] + 0.03)
                    set_phase("STAND_FOR_P2")
                else:
                    state["active_hand"] = "left_hand" if btn_p[1] >= 0.0 else "right_hand"
                    state["press_x"] = _clamp(min(0.24, float(btn_p[0]) - 0.14), 0.15, 0.30)
                    state["press_iy"] = 0.0
                    state["press_iz"] = 0.0
                    state["press_max_t"] = 0.0
                    set_phase("PRESS_ALIGN")

        elif ph == "PRESS_ALIGN":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = btn_yaw
            use_panel_filter = False

            btn_p = _world_to_pelvis_yaw(btn_pos3, rob_pos3, rob_yaw)
            hkey = state["active_hand"]
            is_left = (hkey == "left_hand")
            hand_w = np.array(rob[hkey]["world"], dtype=float)

            # World error rotated into pelvis yaw frame
            cs, sn = math.cos(rob_yaw), math.sin(rob_yaw)
            ew = btn_pos3 - hand_w
            ey = -sn * ew[0] + cs * ew[1]
            ez = ew[2]

            state["press_iy"] = _clamp(state["press_iy"] + 0.30 * ey, -0.09, 0.09)
            state["press_iz"] = _clamp(state["press_iz"] + 0.30 * ez, -0.09, 0.09)

            x_pre = _clamp(min(0.24, float(btn_p[0]) - 0.14), 0.15, 0.32)
            y_cmd = float(btn_p[1]) + state["press_iy"]
            z_cmd = float(btn_p[2]) + state["press_iz"]
            target_h = _clamp_hand([x_pre, y_cmd, z_cmd], is_left)
            if is_left:
                left_hand = target_h
            else:
                right_hand = target_h

            align_err = math.hypot(ey, ez)
            elapsed = t - state["phase_t0"]
            if (align_err < 0.032 and elapsed >= 0.3) or (elapsed > 1.3 and align_err < 0.065):
                state["press_x"] = x_pre
                state["press_max_t"] = 0.0
                set_phase("PRESS_PUSH")
            elif elapsed > 1.6:
                # Check if z is saturated and needs posture adjustment
                if z_cmd < -0.14 and ez < -0.04 and posture != "kneel":
                    state["btn_posture_bias"] -= 1
                    set_phase("PREP_POSTURE")
                elif z_cmd > 0.27 and ez > 0.04 and posture != "stand":
                    state["btn_posture_bias"] += 1
                    set_phase("PREP_POSTURE")
                else:
                    state["press_x"] = x_pre
                    state["press_max_t"] = 0.0
                    set_phase("PRESS_PUSH")

        elif ph == "PRESS_PUSH":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = btn_yaw
            use_panel_filter = False

            btn_p = _world_to_pelvis_yaw(btn_pos3, rob_pos3, rob_yaw)
            hkey = state["active_hand"]
            is_left = (hkey == "left_hand")
            hand_w = np.array(rob[hkey]["world"], dtype=float)

            cs, sn = math.cos(rob_yaw), math.sin(rob_yaw)
            ew = btn_pos3 - hand_w
            ex = cs * ew[0] + sn * ew[1]
            ey = -sn * ew[0] + cs * ew[1]
            ez = ew[2]

            # Only update lateral/vertical integral before fingertip contact
            if state["press_x"] < float(btn_p[0]) - 0.10:
                state["press_iy"] = _clamp(state["press_iy"] + 0.18 * ey, -0.09, 0.09)
                state["press_iz"] = _clamp(state["press_iz"] + 0.18 * ez, -0.09, 0.09)

            x_cap = min(0.40, float(btn_p[0]) + 0.06)
            if state["btn_retry"] > 0:
                x_cap = 0.40
            state["press_x"] = min(x_cap, state["press_x"] + 0.015)

            y_cmd = float(btn_p[1]) + state["press_iy"]
            z_cmd = float(btn_p[2]) + state["press_iz"]
            target_h = _clamp_hand([state["press_x"], y_cmd, z_cmd], is_left)
            if is_left:
                left_hand = target_h
            else:
                right_hand = target_h

            if state["press_x"] >= x_cap - 0.002:
                state["press_max_t"] += dt

            if state["press_max_t"] > 1.2 or (t - state["phase_t0"]) > 4.0:
                state["btn_retry"] += 1
                left_hand = None
                right_hand = None
                if ex > 0.02 or state["press_x"] >= 0.395:
                    # Step slightly closer and retry
                    state["btn_d_stand"] = max(0.30, state["btn_d_stand"] - 0.04)
                    set_phase("STAND_FOR_P2")
                elif math.hypot(ey, ez) > 0.035:
                    # Re-align hand before pushing again
                    state["press_x"] = _clamp(min(0.24, float(btn_p[0]) - 0.14), 0.15, 0.30)
                    set_phase("PRESS_ALIGN")
                else:
                    state["btn_d_stand"] = max(0.30, state["btn_d_stand"] - 0.03)
                    set_phase("STAND_FOR_P2")

    # Apply safety panel filter when walking
    if posture != "stand":
        v_cmd = np.array([0.0, 0.0], dtype=float)
    elif use_panel_filter:
        v_cmd = _safe_panel_vel(v_cmd, rob_pos, panel_obb, min_dist=panel_filter_dist)
    else:
        v_cmd = _clamp_walk_vel(v_cmd, 0.40, 0.80) if math.hypot(v_cmd[0], v_cmd[1]) >= 0.05 else np.array([0.0, 0.0])

    # Slew heading smoothly at <= 1 rad/s (avoid wrap jumps)
    h_err = _wrap_angle(desired_yaw - state["cmd_heading"])
    state["cmd_heading"] = state["cmd_heading"] + _clamp(h_err, -0.10, 0.10)

    state["posture"] = posture
    state["squat_height"] = float(_clamp(squat_height, 0.57, 0.72))

    action = {
        "base_velocity": [float(v_cmd[0]), float(v_cmd[1])],
        "heading": float(state["cmd_heading"]),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = state["squat_height"]

    return action, state
