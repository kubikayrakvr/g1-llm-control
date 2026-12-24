import math
import numpy as np


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _world_to_pelvis(pt, pelvis_pos, yaw):
    dx = pt[0] - pelvis_pos[0]
    dy = pt[1] - pelvis_pos[1]
    dz = pt[2] - pelvis_pos[2]
    c = math.cos(yaw)
    s = math.sin(yaw)
    return [c * dx + s * dy, -s * dx + c * dy, dz]


def _clamp_hand(pt, hand_name):
    x = max(0.15, min(0.40, float(pt[0])))
    if hand_name == "left_hand":
        y = max(-0.05, min(0.35, float(pt[1])))
    else:
        y = max(-0.35, min(0.05, float(pt[1])))
    z = max(-0.15, min(0.28, float(pt[2])))
    return [x, y, z]


def _seg_intersects_box(a, b, hx, hy):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    tmin, tmax = 0.0, 1.0
    for p0, d, h in ((a[0], dx, hx), (a[1], dy, hy)):
        if abs(d) < 1e-9:
            if p0 < -h or p0 > h:
                return False
        else:
            t1 = (-h - p0) / d
            t2 = (h - p0) / d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _plan_around_panel(r_loc, s_loc, hx, hy, margin=0.50):
    Hx = hx + margin
    Hy = hy + margin
    Cx = Hx + 0.08
    Cy = Hy + 0.08

    # If robot is inside the inflated obstacle box, first move straight out to safe boundary
    if abs(r_loc[0]) < Hx and abs(r_loc[1]) < Hy:
        candidates = [
            (Cx - r_loc[0], (Cx, r_loc[1])),
            (r_loc[0] + Cx, (-Cx, r_loc[1])),
            (Cy - r_loc[1], (r_loc[0], Cy)),
            (r_loc[1] + Cy, (r_loc[0], -Cy)),
        ]
        _, esc = min(candidates, key=lambda item: item[0])
        return esc, False

    nodes = [
        (float(r_loc[0]), float(r_loc[1])),
        (float(s_loc[0]), float(s_loc[1])),
        (Cx, Cy),
        (Cx, -Cy),
        (-Cx, -Cy),
        (-Cx, Cy),
    ]
    n_nodes = len(nodes)
    dist = [1e9] * n_nodes
    prev = [-1] * n_nodes
    used = [False] * n_nodes
    dist[0] = 0.0

    for _ in range(n_nodes):
        u = -1
        best_d = 1e9
        for i in range(n_nodes):
            if not used[i] and dist[i] < best_d:
                best_d = dist[i]
                u = i
        if u < 0 or u == 1:
            break
        used[u] = True
        for v in range(n_nodes):
            if used[v]:
                continue
            if not _seg_intersects_box(nodes[u], nodes[v], Hx, Hy):
                w = math.hypot(nodes[v][0] - nodes[u][0], nodes[v][1] - nodes[u][1])
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
                    prev[v] = u

    if prev[1] == -1:
        # Fallback: go to nearest visible corner
        best_c = min(nodes[2:], key=lambda c: math.hypot(c[0] - r_loc[0], c[1] - r_loc[1]))
        return best_c, False

    path = []
    cur = 1
    while cur != -1:
        path.append(cur)
        cur = prev[cur]
    path.reverse()

    # Pick the first waypoint along the shortest path (skip if already very close)
    wp_idx = path[1]
    if wp_idx != 1 and len(path) > 2:
        if math.hypot(nodes[wp_idx][0] - r_loc[0], nodes[wp_idx][1] - r_loc[1]) < 0.16:
            wp_idx = path[2]
    return nodes[wp_idx], (wp_idx == 1)


def _choose_hand_and_yaw(pelvis_pos, button_pos, n, min_clear_req=0.075,
                         use_kneel=False, prefer_hand=None):
    nx, ny = n[0], n[1]
    yaw_face = math.atan2(-ny, -nx)
    bx, by, bz = button_pos[0], button_pos[1], button_pos[2]
    px, py = pelvis_pos[0], pelvis_pos[1]

    push_w = [bx - 0.05 * nx, by - 0.05 * ny, bz]
    pre_w = [bx + 0.10 * nx, by + 0.10 * ny, bz]

    knee_x = 0.29 if use_kneel else 0.26
    body_pts = (
        (knee_x, 0.10),
        (knee_x, -0.10),
        (0.05, 0.22),
        (0.05, -0.22),
        (0.14, 0.0),
    )

    best = None
    for hand in ("left_hand", "right_hand"):
        if hand == "left_hand":
            y_min, y_max, y_sh = -0.05, 0.35, 0.20
        else:
            y_min, y_max, y_sh = -0.35, 0.05, -0.20

        for k in range(-14, 15):
            alpha = k * 0.05
            yaw = _wrap(yaw_face + alpha)
            b_p = _world_to_pelvis(button_pos, pelvis_pos, yaw)
            push_p = _world_to_pelvis(push_w, pelvis_pos, yaw)
            pre_p = _world_to_pelvis(pre_w, pelvis_pos, yaw)

            if not (0.14 <= pre_p[0] <= 0.38):
                continue
            if not (0.17 <= b_p[0] <= 0.39):
                continue
            if not (0.17 <= push_p[0] <= 0.40):
                continue
            if not (y_min <= pre_p[1] <= y_max):
                continue
            if not (y_min + 0.01 <= b_p[1] <= y_max - 0.01):
                continue
            if not (y_min <= push_p[1] <= y_max):
                continue

            arm_xy = math.hypot(push_p[0], push_p[1] - y_sh)
            if arm_xy > 0.46:
                continue

            cy = math.cos(yaw)
            sy = math.sin(yaw)
            min_clear = 1e9
            for lx, ly in body_pts:
                wx = px + lx * cy - ly * sy
                wy = py + lx * sy + ly * cy
                c_val = (wx - bx) * nx + (wy - by) * ny
                if c_val < min_clear:
                    min_clear = c_val

            if min_clear < min_clear_req:
                continue

            margin_x = min(0.40 - push_p[0], push_p[0] - 0.15)
            margin_y = min(y_max - push_p[1], push_p[1] - y_min)
            bonus = 0.08 if (prefer_hand is not None and hand == prefer_hand) else 0.0
            score = (
                2.0 * min_clear
                - 1.5 * arm_xy
                + 1.0 * min(margin_x, 0.05)
                + 0.5 * min(margin_y, 0.05)
                - 0.12 * abs(alpha)
                + bonus
            )
            if best is None or score > best["score"]:
                best = {
                    "hand": hand,
                    "yaw": yaw,
                    "alpha": alpha,
                    "clearance": min_clear,
                    "arm_xy": arm_xy,
                    "score": score,
                }
    return best


def policy(obs, state):
    t = float(obs["t"])
    rob = obs["robot"]
    pos = np.array(rob["pos"], dtype=float)
    p_xy = pos[:2]
    pelvis_z = float(pos[2])
    yaw = float(rob["yaw"])
    lin_vel = np.array(rob["lin_vel"], dtype=float)
    speed = float(np.linalg.norm(lin_vel))
    yaw_rate = float(rob["yaw_rate"])

    btn = obs["button"]
    b_pos = np.array(btn["pos"], dtype=float)
    b_xy = b_pos[:2]
    n_raw = np.array(btn["normal"][:2], dtype=float)
    n_norm = float(np.linalg.norm(n_raw))
    n = n_raw / n_norm if n_norm > 1e-6 else np.array([1.0, 0.0])
    t_vec = np.array([-n[1], n[0]])  # panel tangent; -t_vec is robot +y when facing panel
    yaw_face = math.atan2(-n[1], -n[0])

    panel = obs["panel"]
    pc = np.array(panel["center"][:2], dtype=float)
    pyaw = float(panel["yaw"])
    hx, hy = float(panel["half_size"][0]), float(panel["half_size"][1])
    ux = np.array([math.cos(pyaw), math.sin(pyaw)])
    uy = np.array([-math.sin(pyaw), math.cos(pyaw)])

    def to_panel(xy):
        dv = xy - pc
        return np.array([float(np.dot(dv, ux)), float(np.dot(dv, uy))])

    def from_panel(lxy):
        return pc + lxy[0] * ux + lxy[1] * uy

    d = float(np.dot(p_xy - b_xy, n))
    s = float(np.dot(p_xy - b_xy, -t_vec))

    # Initialize state once
    if not state:
        state["phase"] = "NAVIGATE"
        state["phase_t"] = t
        state["d_target"] = 0.39
        state["tau"] = 0.25
        state["use_kneel"] = bool(b_pos[2] < 0.46)
        state["squat_height"] = max(0.57, min(0.72, float(b_pos[2]) + 0.05))
        state["prefer_hand"] = None
        state["approach_sub"] = "moving"
        state["approach_attempts"] = 0
        state["settle_count"] = 0
        state["sub_t"] = t
        state["brake_pos"] = p_xy.copy()
        state["brake_vel"] = np.zeros(2)
        state["press_hand"] = "left_hand"
        state["press_yaw"] = yaw_face
        state["push_depth"] = -0.08
        state["hand_corr"] = np.zeros(3)
        state["retries"] = 0

    def set_phase(new_phase):
        state["phase"] = new_phase
        state["phase_t"] = t
        state["settle_count"] = 0
        state["sub_t"] = t

    # Default safe action
    cmd_vel = [0.0, 0.0]
    cmd_heading = yaw
    cmd_left = None
    cmd_right = None
    cmd_posture = "stand"
    cmd_squat_h = state["squat_height"]

    # If button is already pressed, hold still
    if btn["pressed"]:
        prev = obs.get("prev_action")
        if prev is not None:
            action = {
                "base_velocity": [0.0, 0.0],
                "heading": prev.get("heading", yaw),
                "left_hand": prev.get("left_hand", None),
                "right_hand": prev.get("right_hand", None),
                "posture": prev.get("posture", "stand"),
            }
            if action["posture"] == "squat":
                action["squat_height"] = prev.get("squat_height", cmd_squat_h)
            return action, state

    # Ensure staging point is safely outside inflated panel box
    d_stage = 0.78
    p_stage = b_xy + d_stage * n
    s_loc = to_panel(p_stage)
    while abs(s_loc[0]) < hx + 0.58 and abs(s_loc[1]) < hy + 0.58 and d_stage < 1.5:
        d_stage += 0.10
        p_stage = b_xy + d_stage * n
        s_loc = to_panel(p_stage)

    r_loc = to_panel(p_xy)
    p_goal = b_xy + state["d_target"] * n
    g_loc = to_panel(p_goal)

    phase = state["phase"]
    t_in_phase = t - state["phase_t"]

    # ---------------- PHASE: NAVIGATE ----------------
    if phase == "NAVIGATE":
        cmd_posture = "stand"
        # Check if already cleanly in front of the panel
        clear_to_goal = (
            d >= 0.35
            and d <= 0.95
            and abs(s) <= 0.35
            and not _seg_intersects_box(r_loc, g_loc, hx + 0.30, hy + 0.30)
        )
        dist_stage = float(np.linalg.norm(p_stage - p_xy))
        if clear_to_goal or dist_stage < 0.22:
            if abs(_wrap(yaw - yaw_face)) < 0.35:
                state["approach_sub"] = "moving"
                state["approach_attempts"] = 0
                set_phase("APPROACH")
                phase = "APPROACH"
                t_in_phase = 0.0
            else:
                set_phase("FACE_PANEL")
                phase = "FACE_PANEL"
                t_in_phase = 0.0
        else:
            wp_loc, is_stage = _plan_around_panel(r_loc, s_loc, hx, hy, margin=0.50)
            wp_xy = from_panel(wp_loc)
            diff = wp_xy - p_xy
            wp_dist = float(np.linalg.norm(diff))
            if wp_dist > 1e-4:
                move_dir = diff / wp_dist
            else:
                move_dir = np.array([math.cos(yaw), math.sin(yaw)])

            if is_stage and wp_dist < 0.55:
                spd = 0.42
            elif wp_dist < 0.45:
                spd = 0.45
            else:
                spd = 0.75

            cmd_vel = [float(move_dir[0] * spd), float(move_dir[1] * spd)]
            if is_stage and dist_stage < 1.1:
                cmd_heading = yaw_face
            else:
                cmd_heading = math.atan2(move_dir[1], move_dir[0])

    # ---------------- PHASE: FACE_PANEL ----------------
    if phase == "FACE_PANEL":
        cmd_posture = "stand"
        cmd_vel = [0.0, 0.0]
        cmd_heading = yaw_face
        if (abs(_wrap(yaw - yaw_face)) < 0.15 and abs(yaw_rate) < 0.25) or t_in_phase > 4.0:
            state["approach_sub"] = "moving"
            state["approach_attempts"] = 0
            set_phase("APPROACH")
            phase = "APPROACH"
            t_in_phase = 0.0

    # ---------------- PHASE: APPROACH ----------------
    if phase == "APPROACH":
        cmd_posture = "stand"
        cmd_heading = yaw_face
        err = p_goal - p_xy
        dist = float(np.linalg.norm(err))
        d_min_safe = max(0.30, state["d_target"] - 0.05)

        if state["approach_sub"] == "moving":
            t_sub = t - state["sub_t"]
            if dist < 0.025:
                state["brake_pos"] = p_xy.copy()
                state["brake_vel"] = lin_vel.copy()
                state["approach_sub"] = "settling"
                state["settle_count"] = 0
                state["sub_t"] = t
                cmd_vel = [0.0, 0.0]
            else:
                move_dir = err / dist
                p_pred = p_xy + state["tau"] * lin_vel
                rem_pred = float(np.dot(p_goal - p_pred, move_dir))
                v_in = float(np.dot(lin_vel, -n))
                inward_stop = (
                    float(np.dot(move_dir, -n)) > 0.2
                    and (d - 0.22 * max(0.0, v_in)) <= d_min_safe
                )
                # Ensure at least one tick of push if starting from rest
                should_stop = (
                    (rem_pred <= 0.0 and t_sub >= 0.08)
                    or inward_stop
                    or t_sub > 2.5
                )
                if should_stop:
                    state["brake_pos"] = p_xy.copy()
                    state["brake_vel"] = lin_vel.copy()
                    state["approach_sub"] = "settling"
                    state["settle_count"] = 0
                    state["sub_t"] = t
                    cmd_vel = [0.0, 0.0]
                else:
                    spd = 0.55 if dist > 0.45 else 0.40
                    cmd_vel = [float(move_dir[0] * spd), float(move_dir[1] * spd)]
        else:
            # Settling
            cmd_vel = [0.0, 0.0]
            t_sub = t - state["sub_t"]
            if speed < 0.045 and abs(yaw_rate) < 0.14:
                state["settle_count"] += 1
            else:
                state["settle_count"] = 0

            if state["settle_count"] >= 3 or t_sub > 1.6:
                # Adapt braking time constant tau from observed stopping distance
                bv = state["brake_vel"]
                bv_norm = float(np.linalg.norm(bv))
                if bv_norm > 0.15:
                    b_dist = float(np.dot(p_xy - state["brake_pos"], bv / bv_norm))
                    if b_dist > 0.01:
                        tau_obs = b_dist / bv_norm
                        state["tau"] = max(0.10, min(0.55, 0.5 * state["tau"] + 0.5 * tau_obs))

                # Evaluate if current position has a high-clearance reachable press pose
                min_cl = 0.075 if state["approach_attempts"] < 4 else 0.045
                best = _choose_hand_and_yaw(
                    pos, b_pos, n,
                    min_clear_req=min_cl,
                    use_kneel=state["use_kneel"],
                    prefer_hand=state["prefer_hand"],
                )
                in_d_band = d >= d_min_safe and d <= state["d_target"] + 0.065
                if best is not None and (in_d_band or state["approach_attempts"] >= 5):
                    state["press_hand"] = best["hand"]
                    state["press_yaw"] = best["yaw"]
                    set_phase("TURN_FOR_PRESS")
                    phase = "TURN_FOR_PRESS"
                    t_in_phase = 0.0
                else:
                    state["approach_attempts"] += 1
                    state["approach_sub"] = "moving"
                    state["sub_t"] = t

    # ---------------- PHASE: TURN_FOR_PRESS ----------------
    if phase == "TURN_FOR_PRESS":
        cmd_posture = "stand"
        cmd_vel = [0.0, 0.0]
        cmd_heading = state["press_yaw"]
        yaw_err = abs(_wrap(yaw - state["press_yaw"]))
        if yaw_err < 0.06 and speed < 0.045 and abs(yaw_rate) < 0.10:
            state["settle_count"] += 1
        else:
            state["settle_count"] = 0

        if state["settle_count"] >= 3 or t_in_phase > 2.5:
            # Re-verify reachability after turn
            if d < 0.28:
                state["approach_sub"] = "moving"
                state["approach_attempts"] = 0
                set_phase("APPROACH")
                phase = "APPROACH"
            else:
                set_phase("LOWER")
                phase = "LOWER"
                t_in_phase = 0.0

    # ---------------- PHASE: LOWER ----------------
    if phase == "LOWER":
        cmd_vel = [0.0, 0.0]
        cmd_heading = state["press_yaw"]
        cmd_posture = "kneel" if state["use_kneel"] else "squat"
        cmd_squat_h = state["squat_height"]
        target_z = 0.49 if state["use_kneel"] else state["squat_height"]

        if (abs(pelvis_z - target_z) < 0.045 and speed < 0.05 and t_in_phase >= 0.8) or t_in_phase >= 2.2:
            set_phase("PRE_PRESS")
            phase = "PRE_PRESS"
            t_in_phase = 0.0

    # ---------------- PHASE: PRE_PRESS ----------------
    if phase == "PRE_PRESS":
        cmd_vel = [0.0, 0.0]
        cmd_heading = state["press_yaw"]
        cmd_posture = "kneel" if state["use_kneel"] else "squat"
        cmd_squat_h = state["squat_height"]

        hand_name = state["press_hand"]
        w_pre = np.array([b_pos[0] + 0.11 * n[0], b_pos[1] + 0.11 * n[1], b_pos[2]])
        h_pelvis = _clamp_hand(_world_to_pelvis(w_pre, pos, yaw), hand_name)
        if hand_name == "left_hand":
            cmd_left = h_pelvis
        else:
            cmd_right = h_pelvis

        h_world = np.array(rob[hand_name]["world"], dtype=float)
        h_err = h_world - b_pos
        h_n = float(h_err[0] * n[0] + h_err[1] * n[1])
        h_perp = math.hypot(float(h_err[0] * t_vec[0] + h_err[1] * t_vec[1]), float(h_err[2]))

        if (h_perp < 0.04 and h_n > 0.03 and t_in_phase >= 0.5) or t_in_phase >= 1.4:
            state["push_depth"] = -0.07
            state["hand_corr"] = np.zeros(3)
            state["max_push_t"] = None
            set_phase("PRESS")
            phase = "PRESS"
            t_in_phase = 0.0

    # ---------------- PHASE: PRESS ----------------
    if phase == "PRESS":
        cmd_vel = [0.0, 0.0]
        cmd_heading = state["press_yaw"]
        cmd_posture = "kneel" if state["use_kneel"] else "squat"
        cmd_squat_h = state["squat_height"]

        hand_name = state["press_hand"]
        h_world = np.array(rob[hand_name]["world"], dtype=float)

        state["push_depth"] = min(0.11, state["push_depth"] + 0.018)
        if state["push_depth"] >= 0.10 and state["max_push_t"] is None:
            state["max_push_t"] = t

        # Closed-loop perpendicular alignment feedback once close to button
        if state["push_depth"] >= -0.02:
            e_vec = b_pos - h_world
            e_n = float(e_vec[0] * n[0] + e_vec[1] * n[1])
            e_perp = np.array([e_vec[0] - e_n * n[0], e_vec[1] - e_n * n[1], e_vec[2]])
            corr = state["hand_corr"] + 0.22 * e_perp
            # Project perpendicular to n and clamp
            c_n = float(corr[0] * n[0] + corr[1] * n[1])
            corr[0] -= c_n * n[0]
            corr[1] -= c_n * n[1]
            c_norm = float(np.linalg.norm(corr))
            if c_norm > 0.06:
                corr *= 0.06 / c_norm
            state["hand_corr"] = corr

        z_scan = 0.0
        if state["max_push_t"] is not None:
            dt_max = t - state["max_push_t"]
            if 0.7 <= dt_max < 1.3:
                z_scan = 0.025
            elif 1.3 <= dt_max < 1.9:
                z_scan = -0.025

        w_target = np.array([
            b_pos[0] - state["push_depth"] * n[0] + state["hand_corr"][0],
            b_pos[1] - state["push_depth"] * n[1] + state["hand_corr"][1],
            b_pos[2] + state["hand_corr"][2] + z_scan,
        ])
        h_pelvis = _clamp_hand(_world_to_pelvis(w_target, pos, yaw), hand_name)
        if hand_name == "left_hand":
            cmd_left = h_pelvis
        else:
            cmd_right = h_pelvis

        # If not pressed after full push + scans, diagnose and retry
        if state["max_push_t"] is not None and (t - state["max_push_t"]) >= 2.0:
            state["retries"] += 1
            hand_z_err = float(h_world[2] - b_pos[2])
            if hand_z_err > 0.03 and not state["use_kneel"]:
                if state["squat_height"] > 0.575:
                    state["squat_height"] = 0.57
                    set_phase("LOWER")
                else:
                    state["use_kneel"] = True
                    set_phase("RETRACT")
            else:
                if state["d_target"] > 0.32:
                    state["d_target"] = max(0.31, state["d_target"] - 0.04)
                else:
                    state["prefer_hand"] = (
                        "right_hand" if state["press_hand"] == "left_hand" else "left_hand"
                    )
                set_phase("RETRACT")

    # ---------------- PHASE: RETRACT ----------------
    if phase == "RETRACT":
        cmd_vel = [0.0, 0.0]
        cmd_heading = state["press_yaw"]
        cmd_left = None
        cmd_right = None
        cmd_posture = "kneel" if state["use_kneel"] else "squat"
        cmd_squat_h = state["squat_height"]
        if t_in_phase >= 0.5:
            set_phase("STAND_UP")
            phase = "STAND_UP"
            t_in_phase = 0.0

    # ---------------- PHASE: STAND_UP ----------------
    if phase == "STAND_UP":
        cmd_vel = [0.0, 0.0]
        cmd_heading = yaw_face
        cmd_left = None
        cmd_right = None
        cmd_posture = "stand"
        if (pelvis_z > 0.72 and speed < 0.06 and t_in_phase >= 0.8) or t_in_phase >= 2.5:
            state["approach_sub"] = "settling"
            state["approach_attempts"] = 0
            set_phase("APPROACH")

    action = {
        "base_velocity": cmd_vel,
        "heading": float(_wrap(cmd_heading)),
        "left_hand": cmd_left,
        "right_hand": cmd_right,
        "posture": cmd_posture,
    }
    if cmd_posture == "squat":
        action["squat_height"] = float(max(0.57, min(0.72, cmd_squat_h)))
    return action, state
