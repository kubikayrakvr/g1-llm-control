import math
import numpy as np

TUCK_L = [0.15, 0.21, -0.11]
TUCK_R = [0.15, -0.21, -0.11]
TUCK_WIDE_L = [0.15, 0.24, -0.10]
TUCK_WIDE_R = [0.15, -0.24, -0.10]


def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return max(lo, min(hi, float(v)))


def _stop_dist_goal(v):
    if v <= 0.05:
        return 0.0
    return 0.62 * (v - 0.05) + 0.18 * v * v


def _stop_dist_safe(v):
    if v <= 0.05:
        return 0.0
    return 0.72 * (v - 0.05) + 0.22 * v * v


def _panel_axes(panel):
    yaw = float(panel["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c, s]), np.array([-s, c])


def _world_to_panel(pt_xy, panel):
    ux, uy = _panel_axes(panel)
    d = pt_xy - np.array(panel["center"][:2], dtype=float)
    return np.array([float(np.dot(d, ux)), float(np.dot(d, uy))])


def _panel_to_world(loc_xy, panel):
    ux, uy = _panel_axes(panel)
    c = np.array(panel["center"][:2], dtype=float)
    return c + loc_xy[0] * ux + loc_xy[1] * uy


def _dist_to_panel_xy(pt_xy, panel):
    loc = _world_to_panel(pt_xy, panel)
    hx = float(panel["half_size"][0])
    hy = float(panel["half_size"][1])
    dx = max(abs(loc[0]) - hx, 0.0)
    dy = max(abs(loc[1]) - hy, 0.0)
    return math.hypot(dx, dy)


def _away_from_panel_dir(pt_xy, panel):
    ux, uy = _panel_axes(panel)
    loc = _world_to_panel(pt_xy, panel)
    hx = float(panel["half_size"][0])
    hy = float(panel["half_size"][1])
    clamped = np.array([_clamp(loc[0], -hx, hx), _clamp(loc[1], -hy, hy)])
    diff = loc - clamped
    nrm = math.hypot(diff[0], diff[1])
    if nrm < 1e-6:
        if (hx - abs(loc[0])) < (hy - abs(loc[1])):
            diff = np.array([1.0 if loc[0] >= 0.0 else -1.0, 0.0])
        else:
            diff = np.array([0.0, 1.0 if loc[1] >= 0.0 else -1.0])
        nrm = 1.0
    d_loc = diff / nrm
    return d_loc[0] * ux + d_loc[1] * uy


def _seg_intersects_box(a, b, ex, ey):
    d = b - a
    tmin, tmax = 0.0, 1.0
    for i, e in enumerate((ex, ey)):
        if abs(d[i]) < 1e-9:
            if a[i] < -e or a[i] > e:
                return False
        else:
            inv_d = 1.0 / d[i]
            t1 = (-e - a[i]) * inv_d
            t2 = (e - a[i]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def _plan_path_around_panel(start_xy, goal_xy, panel, margin=0.72):
    hx = float(panel["half_size"][0])
    hy = float(panel["half_size"][1])
    ex, ey = hx + margin, hy + margin
    cx, cy = ex + 0.12, ey + 0.12

    s_loc = _world_to_panel(start_xy, panel)
    g_loc = _world_to_panel(goal_xy, panel)

    prefix = []
    if abs(s_loc[0]) <= ex and abs(s_loc[1]) <= ey:
        esc = s_loc.copy()
        if (cx - abs(s_loc[0])) < (cy - abs(s_loc[1])):
            esc[0] = cx if s_loc[0] >= 0.0 else -cx
        else:
            esc[1] = cy if s_loc[1] >= 0.0 else -cy
        prefix.append(esc)
        s_node = esc
    else:
        s_node = s_loc

    if abs(g_loc[0]) <= ex and abs(g_loc[1]) <= ey:
        g_node = g_loc.copy()
        if (cx - abs(g_loc[0])) < (cy - abs(g_loc[1])):
            g_node[0] = cx if g_loc[0] >= 0.0 else -cx
        else:
            g_node[1] = cy if g_loc[1] >= 0.0 else -cy
    else:
        g_node = g_loc

    nodes = [
        s_node,
        np.array([cx, cy]),
        np.array([cx, -cy]),
        np.array([-cx, cy]),
        np.array([-cx, -cy]),
        g_node,
    ]
    n_nodes = len(nodes)
    dist = [1e9] * n_nodes
    prev = [-1] * n_nodes
    visited = [False] * n_nodes
    dist[0] = 0.0

    for _ in range(n_nodes):
        u = -1
        best = 1e9
        for i in range(n_nodes):
            if not visited[i] and dist[i] < best:
                best = dist[i]
                u = i
        if u == -1 or u == n_nodes - 1:
            break
        visited[u] = True
        for v in range(n_nodes):
            if visited[v]:
                continue
            if not _seg_intersects_box(nodes[u], nodes[v], ex, ey):
                w = float(np.linalg.norm(nodes[u] - nodes[v]))
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
                    prev[v] = u

    path_loc = []
    if prev[n_nodes - 1] != -1:
        cur = n_nodes - 1
        while cur != 0 and cur != -1:
            path_loc.append(nodes[cur])
            cur = prev[cur]
        path_loc.reverse()
    else:
        path_loc = [g_node]

    full_loc = prefix + path_loc
    waypoints = [_panel_to_world(p, panel) for p in full_loc]
    if not waypoints or float(np.linalg.norm(waypoints[-1] - goal_xy)) > 1e-3:
        waypoints.append(goal_xy.copy())
    return waypoints


def _world_to_pelvis(p_world, robot_pos, robot_yaw):
    d = p_world - robot_pos
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])


def _world_to_pelvis_xy(p_xy, robot_xy, robot_yaw):
    dx = float(p_xy[0] - robot_xy[0])
    dy = float(p_xy[1] - robot_xy[1])
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    return c * dx + s * dy, -s * dx + c * dy


def _clamp_hand(pt, side):
    x = _clamp(pt[0], 0.15, 0.40)
    if side == "left":
        y = _clamp(pt[1], -0.05, 0.35)
    else:
        y = _clamp(pt[1], -0.35, 0.05)
    z = _clamp(pt[2], -0.15, 0.28)
    return [x, y, z]


def _squat_back_shift(squat_height):
    return 0.05 + 0.55 * max(0.0, 0.72 - float(squat_height))


def _compute_goal_xy(
    button_xy, n_xy, panel, side, d_btn_target, use_kneel, d_panel_min, lat_mag=0.11
):
    face_left = np.array([float(n_xy[1]), -float(n_xy[0])])
    if use_kneel:
        lat_off = 0.10
        d_use = max(d_btn_target, 0.44)
        p_goal = button_xy + d_use * n_xy + lat_off * face_left
    else:
        # Offset pelvis away from active arm so diagonal yaw twist puts push-through strictly inside workspace
        lat_off = -lat_mag if side == "left" else lat_mag
        p_goal = button_xy + d_btn_target * n_xy + lat_off * face_left

    d_p = _dist_to_panel_xy(p_goal, panel)
    min_p = 0.46 if use_kneel else (d_panel_min + 0.01)
    if d_p < min_p:
        p_goal = p_goal + (min_p - d_p + 0.005) * n_xy
    return p_goal


def _find_best_stance(
    robot_xy,
    robot_yaw,
    button_xy,
    n_xy,
    panel,
    squat_height,
    use_kneel,
    d_panel_min,
    locked_side=None,
    relaxed=False,
    min_abs_delta=0.0,
):
    yaw_face = math.atan2(-float(n_xy[1]), -float(n_xy[0]))
    d_pelvis = _dist_to_panel_xy(robot_xy, panel)
    min_pelvis = 0.43 if use_kneel else max(0.30, d_panel_min - 0.015)
    if d_pelvis < min_pelvis:
        return None

    d_front = float(np.dot(robot_xy - button_xy, n_xy))
    if d_front < 0.25 or d_front > (0.56 if use_kneel else 0.46):
        return None

    sides = (
        [locked_side]
        if locked_side is not None
        else (["right"] if use_kneel else ["left", "right"])
    )
    back_shift = -0.02 if use_kneel else _squat_back_shift(squat_height)
    push_depth_req = 0.05 if relaxed else 0.065
    push_w = button_xy - push_depth_req * n_xy

    x_face_max = 0.355 if relaxed else 0.338
    x_push_max = 0.396 if relaxed else 0.382
    y_min_abs = 0.06 if relaxed else 0.10
    y_max_abs = 0.325 if relaxed else 0.315
    py_max_abs = 0.345 if relaxed else 0.338

    best = None
    best_cost = 1e9

    for i in range(-38, 39):
        delta = 0.02 * i
        if abs(delta) < min_abs_delta:
            continue
        if use_kneel and delta < 0.34:
            continue
        yaw_c = _wrap_pi(yaw_face + delta)
        c, s = math.cos(yaw_c), math.sin(yaw_c)
        fwd = np.array([c, s])
        lft = np.array([-s, c])

        l_sh = robot_xy + 0.21 * lft
        r_sh = robot_xy - 0.21 * lft
        front_pt = robot_xy + 0.14 * fwd
        d_lsh = _dist_to_panel_xy(l_sh, panel)
        d_rsh = _dist_to_panel_xy(r_sh, panel)
        d_front_pt = _dist_to_panel_xy(front_pt, panel)
        if d_lsh < 0.195 or d_rsh < 0.195 or d_front_pt < 0.195:
            continue

        if use_kneel:
            l_knee = robot_xy + 0.36 * fwd + 0.10 * lft
            if _dist_to_panel_xy(l_knee, panel) < 0.16:
                continue

        post_xy = robot_xy - back_shift * fwd
        fx, fy = _world_to_pelvis_xy(button_xy, post_xy, yaw_c)
        px, py = _world_to_pelvis_xy(push_w, post_xy, yaw_c)

        if fx < 0.15 or fx > x_face_max or px > x_push_max:
            continue

        for side in sides:
            if side == "left":
                if delta > -0.18:
                    continue
                if not (y_min_abs <= fy <= y_max_abs and 0.04 <= py <= py_max_abs):
                    continue
                idle_pt = robot_xy + 0.15 * fwd - 0.22 * lft
                act_tuck = robot_xy + 0.15 * fwd + 0.21 * lft
            else:
                if delta < 0.18:
                    continue
                if not (-y_max_abs <= fy <= -y_min_abs and -py_max_abs <= py <= -0.04):
                    continue
                idle_pt = robot_xy + 0.15 * fwd + 0.22 * lft
                act_tuck = robot_xy + 0.15 * fwd - 0.21 * lft

            d_idle = _dist_to_panel_xy(idle_pt, panel)
            if d_idle < 0.17:
                continue
            d_act = _dist_to_panel_xy(act_tuck, panel)

            min_clear = min(d_lsh, d_rsh, d_front_pt, d_idle)
            # Strongly prioritize forward push-through headroom (px well below 0.40) and diagonal reach
            cost = (
                4.5 * max(0.0, px - 0.34)
                + 1.8 * px
                + 1.2 * abs(abs(py) - 0.28)
                + 1.5 * max(0.0, abs(py) - 0.32)
                + 0.12 * abs(delta)
                + 0.08 * abs(_wrap_pi(yaw_c - robot_yaw))
                + 1.0 * max(0.0, 0.09 - d_act)
                - 0.6 * min(min_clear, 0.30)
            )
            if cost < best_cost:
                best_cost = cost
                best = (side, yaw_c, delta, px, py)

    return best


def _set_phase(state, phase, t):
    state["phase"] = phase
    state["phase_t0"] = t


def _scale_vel(vx, vy, min_spd=0.40, max_spd=0.58):
    n = math.hypot(vx, vy)
    if n < 1e-6:
        return 0.0, 0.0
    s = _clamp(n, min_spd, max_spd)
    return vx * (s / n), vy * (s / n)


def policy(obs, state):
    t = float(obs["t"])
    robot = obs["robot"]
    robot_pos = np.array(robot["pos"], dtype=float)
    robot_xy = robot_pos[:2]
    robot_yaw = float(robot["yaw"])
    lin_vel = np.array(robot["lin_vel"], dtype=float)
    speed = float(np.linalg.norm(lin_vel))
    yaw_rate = float(robot["yaw_rate"])

    btn = obs["button"]
    button_pos = np.array(btn["pos"], dtype=float)
    button_xy = button_pos[:2]
    n_raw = np.array(btn["normal"][:2], dtype=float)
    n_norm = float(np.linalg.norm(n_raw))
    n_xy = n_raw / n_norm if n_norm > 1e-9 else np.array([1.0, 0.0])
    n_3d = np.array([n_xy[0], n_xy[1], 0.0])
    face_left = np.array([n_xy[1], -n_xy[0]])
    t_3d = np.array([face_left[0], face_left[1], 0.0])
    yaw_face = math.atan2(-float(n_xy[1]), -float(n_xy[0]))
    panel = obs["panel"]

    prev_t = state.get("prev_t", t - 0.1)
    prev_z = state.get("prev_z", robot_pos[2])
    dt = max(1e-3, t - prev_t)
    vz = abs(robot_pos[2] - prev_z) / dt
    state["prev_t"] = t
    state["prev_z"] = float(robot_pos[2])

    # Initialize episode state
    if not state.get("initialized", False):
        state["initialized"] = True
        state["use_kneel"] = bool(button_pos[2] < 0.40)
        state["squat_height"] = _clamp(button_pos[2] + 0.13, 0.58, 0.71)
        state["d_panel_min"] = 0.33
        state["d_btn_target"] = 0.45 if state["use_kneel"] else 0.35
        state["lat_mag"] = 0.11
        state["attempt"] = 0
        state["adjust_count"] = 0
        state["settle_ticks"] = 0
        state["locked_side"] = "right" if state["use_kneel"] else None
        state["failed_sides"] = set()
        state["min_abs_delta"] = 0.0
        state["force_move"] = False
        state["retry_reason"] = None
        state["bias_t"] = 0.0
        state["bias_z"] = 0.0
        state["push_depth"] = -0.08
        state["yaw_trim"] = 0.0
        state["stance_delta"] = 0.0
        state["backout_target_d"] = 0.42
        state["backout_next"] = "SETTLE"

        lat_init = float(np.dot(robot_xy - button_xy, face_left))
        pref_side = "right" if (state["use_kneel"] or lat_init > 0.02) else "left"
        state["side"] = pref_side

        lat_pre = (
            0.10
            if state["use_kneel"]
            else (-state["lat_mag"] if pref_side == "left" else state["lat_mag"])
        )
        p_pre = button_xy + 0.90 * n_xy + lat_pre * face_left
        d_pre_p = _dist_to_panel_xy(p_pre, panel)
        if d_pre_p < 0.82:
            p_pre = p_pre + (0.82 - d_pre_p) * n_xy
        state["p_pre"] = p_pre

        p_goal = _compute_goal_xy(
            button_xy,
            n_xy,
            panel,
            state["side"],
            state["d_btn_target"],
            state["use_kneel"],
            state["d_panel_min"],
            state["lat_mag"],
        )
        state["p_goal"] = p_goal
        state["yaw_target"] = yaw_face

        hx = float(panel["half_size"][0])
        hy = float(panel["half_size"][1])
        r_loc = _world_to_panel(robot_xy, panel)
        g_loc = _world_to_panel(p_goal, panel)
        d_front_init = float(np.dot(robot_xy - button_xy, n_xy))
        d_panel_init = _dist_to_panel_xy(robot_xy, panel)

        if (
            d_front_init >= 0.36
            and d_panel_init >= 0.38
            and float(np.linalg.norm(robot_xy - p_goal)) <= 0.75
            and abs(lat_init) <= 0.35
            and not _seg_intersects_box(r_loc, g_loc, hx + 0.40, hy + 0.40)
        ):
            _set_phase(state, "ALIGN_PRE", t)
        else:
            state["waypoints"] = _plan_path_around_panel(
                robot_xy, p_pre, panel, margin=0.72
            )
            state["wp_idx"] = 0
            _set_phase(state, "NAVIGATE", t)

    # Once button is pressed, hold steady and retract hands cleanly
    if btn.get("pressed", False):
        cur_posture = obs["prev_action"]["posture"] if obs.get("prev_action") else "stand"
        act = {
            "base_velocity": [0.0, 0.0],
            "heading": float(robot_yaw),
            "left_hand": list(TUCK_WIDE_L),
            "right_hand": list(TUCK_WIDE_R),
            "posture": cur_posture,
        }
        if cur_posture == "squat":
            act["squat_height"] = float(state["squat_height"])
        return act, state

    phase = state["phase"]
    t_in = t - state["phase_t0"]
    side = state["side"]
    p_pre = state["p_pre"]
    p_goal = state["p_goal"]
    yaw_target = state["yaw_target"]
    d_panel_min = state["d_panel_min"]
    d_panel = _dist_to_panel_xy(robot_xy, panel)
    d_btn_now = float(np.dot(robot_xy - button_xy, n_xy))
    v_in = float(np.dot(lin_vel, -n_xy))
    away = _away_from_panel_dir(robot_xy, panel)
    v_to_panel = float(np.dot(lin_vel, -away))
    v_close = max(0.0, v_in, v_to_panel)

    vx, vy = 0.0, 0.0
    heading = yaw_target
    left_hand = list(TUCK_L)
    right_hand = list(TUCK_R)
    posture = "stand"
    squat_height = state["squat_height"]

    # ---------------- NAVIGATE ----------------
    if phase == "NAVIGATE":
        waypoints = state["waypoints"]
        wp_idx = state["wp_idx"]
        hx = float(panel["half_size"][0])
        hy = float(panel["half_size"][1])
        r_loc = _world_to_panel(robot_xy, panel)

        while wp_idx + 1 < len(waypoints):
            nxt_loc = _world_to_panel(waypoints[wp_idx + 1], panel)
            if not _seg_intersects_box(r_loc, nxt_loc, hx + 0.68, hy + 0.68):
                wp_idx += 1
            else:
                break
        state["wp_idx"] = wp_idx

        wp = waypoints[wp_idx]
        diff = wp - robot_xy
        dist = float(np.linalg.norm(diff))
        is_last = wp_idx == len(waypoints) - 1

        if not is_last and dist < 0.25:
            state["wp_idx"] = wp_idx + 1
            wp = waypoints[state["wp_idx"]]
            diff = wp - robot_xy
            dist = float(np.linalg.norm(diff))
            is_last = state["wp_idx"] == len(waypoints) - 1

        u_wp = diff / max(dist, 1e-6)
        v_to_wp = float(np.dot(lin_vel, u_wp))
        d_stop_wp = _stop_dist_goal(max(0.0, v_to_wp))

        if d_panel < 0.48:
            vx, vy = float(0.44 * away[0]), float(0.44 * away[1])
            heading = yaw_face
        elif is_last and (dist < 0.14 or (v_to_wp > 0.10 and dist - d_stop_wp <= 0.08)):
            _set_phase(state, "ALIGN_PRE", t)
            vx, vy = 0.0, 0.0
            heading = yaw_face
        else:
            dist_pre = float(np.linalg.norm(p_pre - robot_xy))
            if is_last and dist < 1.00:
                spd = 0.41
            elif (not is_last and dist < 0.65) or d_panel < 0.82:
                spd = 0.44
            elif dist_pre > 1.60:
                spd = 0.58
            else:
                spd = 0.50

            vx, vy = float(spd * u_wp[0]), float(spd * u_wp[1])

            # Coast-predicted obstacle repulsion
            p_pred = robot_xy + 0.50 * lin_vel
            d_pred = _dist_to_panel_xy(p_pred, panel)
            margin_rep = 0.64
            if d_panel < margin_rep:
                push = _clamp(0.46 * (margin_rep - d_panel) / 0.12, 0.08, 0.48)
                vn = vx * away[0] + vy * away[1]
                if vn < push:
                    vx += (push - vn) * away[0]
                    vy += (push - vn) * away[1]
            elif d_pred < margin_rep - 0.02:
                away_p = _away_from_panel_dir(p_pred, panel)
                brake = _clamp(0.44 * (margin_rep - d_pred) / 0.14, 0.0, 0.46)
                vnp = vx * away_p[0] + vy * away_p[1]
                if vnp < brake:
                    vx += (brake - vnp) * away_p[0]
                    vy += (brake - vnp) * away_p[1]

            if math.hypot(vx, vy) < 0.12:
                tan = np.array([-away[1], away[0]])
                if float(np.dot(tan, u_wp)) < 0.0:
                    tan = -tan
                vx, vy = float(0.42 * tan[0]), float(0.42 * tan[1])

            if dist_pre > 0.90:
                heading = math.atan2(vy, vx)
            else:
                heading = yaw_face

            if abs(_wrap_pi(heading - robot_yaw)) > 0.45:
                vx, vy = _scale_vel(vx, vy, 0.40, 0.42)
            else:
                vx, vy = _scale_vel(vx, vy, 0.40, 0.58)

    # ---------------- ALIGN_PRE ----------------
    elif phase == "ALIGN_PRE":
        vx, vy = 0.0, 0.0
        heading = yaw_face
        yaw_err = abs(_wrap_pi(robot_yaw - yaw_face))
        min_panel_use = 0.44 if state["use_kneel"] else d_panel_min

        if d_panel < min_panel_use - 0.02:
            state["backout_target_d"] = min_panel_use + 0.08
            state["backout_next"] = "SETTLE"
            _set_phase(state, "BACK_OUT", t)
        elif (yaw_err < 0.20 and speed < 0.07) or t_in > 2.8:
            stance = None
            if not state.get("force_move", False):
                stance = _find_best_stance(
                    robot_xy,
                    robot_yaw,
                    button_xy,
                    n_xy,
                    panel,
                    state["squat_height"],
                    state["use_kneel"],
                    d_panel_min,
                    locked_side=state["locked_side"],
                    relaxed=False,
                    min_abs_delta=state["min_abs_delta"],
                )
            if stance is not None:
                state["side"] = stance[0]
                state["yaw_target"] = stance[1]
                state["stance_delta"] = stance[2]
                state["yaw_trim"] = 0.0
                _set_phase(state, "TURN_STANCE", t)
            else:
                lat_now = float(np.dot(robot_xy - button_xy, face_left))
                if state["locked_side"] is None and not state["use_kneel"]:
                    state["side"] = "right" if lat_now > 0.02 else "left"
                p_goal = _compute_goal_xy(
                    button_xy,
                    n_xy,
                    panel,
                    state["side"],
                    state["d_btn_target"],
                    state["use_kneel"],
                    d_panel_min,
                    state["lat_mag"],
                )
                state["p_goal"] = p_goal
                diff = p_goal - robot_xy
                ad_n = float(np.linalg.norm(diff))
                state["approach_dir"] = diff / ad_n if ad_n > 1e-6 else -n_xy
                state["approach_start_xy"] = robot_xy.copy()
                state["approach_init_need_in"] = float(np.dot(robot_xy - p_goal, n_xy))
                lat_err_init = float(np.dot(p_goal - robot_xy, face_left))
                state["crab_sign"] = (
                    (1.0 if lat_err_init >= 0.0 else -1.0)
                    if abs(lat_err_init) >= 0.03
                    else (-1.0 if state["side"] == "left" else 1.0)
                )
                state["settle_ticks"] = 0
                if ad_n < 0.045:
                    _set_phase(state, "SETTLE", t)
                else:
                    _set_phase(state, "APPROACH", t)

    # ---------------- APPROACH ----------------
    elif phase == "APPROACH":
        diff = p_goal - robot_xy
        dist = float(np.linalg.norm(diff))
        d_btn_goal = float(np.dot(p_goal - button_xy, n_xy))
        need_in = d_btn_now - d_btn_goal
        lat_err = float(np.dot(p_goal - robot_xy, face_left))

        if dist > 0.25:
            travel_yaw = math.atan2(float(diff[1]), float(diff[0]))
            if abs(_wrap_pi(travel_yaw - yaw_face)) < 0.45:
                heading = travel_yaw
            else:
                heading = yaw_face
        else:
            heading = yaw_face

        min_panel_use = 0.45 if state["use_kneel"] else d_panel_min
        hard_panel_min = 0.425 if state["use_kneel"] else max(0.295, d_panel_min - 0.025)

        d_btn_pred = d_btn_now - _stop_dist_goal(max(0.0, v_in))
        d_panel_pred_safe = d_panel - _stop_dist_safe(v_close)

        moved = float(np.linalg.norm(robot_xy - state.get("approach_start_xy", robot_xy)))
        stepped = (speed >= 0.14) or (moved >= 0.055) or (t_in >= 1.4)
        short_inward = 0.02 < state.get("approach_init_need_in", 0.0) < 0.18

        if d_panel < hard_panel_min or (
            v_close > 0.16 and d_panel_pred_safe < hard_panel_min
        ):
            vx, vy = float(0.42 * away[0]), float(0.42 * away[1])
            state["backout_target_d"] = min_panel_use + 0.08
            state["backout_next"] = "SETTLE"
            _set_phase(state, "BACK_OUT", t)
        else:
            proj_rem = float(
                np.dot(p_goal - (robot_xy + 0.52 * lin_vel), state["approach_dir"])
            )
            stop_now = (
                (d_panel <= min_panel_use + 0.005 and need_in > 0.0)
                or dist <= 0.045
                or (v_in > 0.07 and need_in > 0.0 and d_btn_pred <= d_btn_goal + 0.015)
                or (
                    v_close > 0.07
                    and need_in > -0.02
                    and d_panel_pred_safe <= min_panel_use + 0.015
                )
                or (short_inward and moved >= 0.055 and speed >= 0.14)
                or (stepped and proj_rem <= 0.02)
                or t_in >= 4.0
            )

            if stop_now:
                vx, vy = 0.0, 0.0
                state["settle_ticks"] = 0
                state["force_move"] = False
                _set_phase(state, "SETTLE", t)
            else:
                if abs(need_in) <= 0.035 and abs(lat_err) > 0.04:
                    # Pure lateral adjustment parallel to panel (zero inward component)
                    lat_sign = 1.0 if lat_err >= 0.0 else -1.0
                    v_vec = (0.40 * lat_sign) * face_left
                    vx, vy = float(v_vec[0]), float(v_vec[1])
                elif 0.035 < need_in < 0.20 and abs(lat_err) <= 0.24:
                    # Locked-direction gentle oblique step to avoid coast overshoot (LO07, LO14)
                    v_n_cmd = _clamp(0.14 + 0.50 * need_in, 0.14, 0.24)
                    crab_sign = state.get("crab_sign", 1.0)
                    v_l_cmd = (
                        math.sqrt(max(0.0, 0.41 * 0.41 - v_n_cmd * v_n_cmd)) * crab_sign
                    )
                    v_vec = -v_n_cmd * n_xy + v_l_cmd * face_left
                    vx, vy = float(v_vec[0]), float(v_vec[1])
                else:
                    if abs(lat_err) <= 0.10 and abs(need_in) >= 0.04:
                        u_dir = -n_xy if need_in > 0.0 else n_xy
                    else:
                        u_dir = diff / max(dist, 1e-6)
                    spd = 0.43 if dist > 0.48 else 0.40
                    vx, vy = float(spd * u_dir[0]), float(spd * u_dir[1])

    # ---------------- BACK_OUT ----------------
    elif phase == "BACK_OUT":
        heading = yaw_face
        v_out = float(np.dot(lin_vel, away))
        d_target_out = state.get("backout_target_d", 0.42)

        if d_panel + 0.42 * max(0.0, v_out) >= d_target_out or t_in >= 3.5:
            vx, vy = 0.0, 0.0
            state["settle_ticks"] = 0
            nxt = state.get("backout_next", "SETTLE")
            _set_phase(state, nxt, t)
        else:
            vx, vy = float(0.42 * away[0]), float(0.42 * away[1])

    # ---------------- SETTLE ----------------
    elif phase == "SETTLE":
        vx, vy = 0.0, 0.0
        heading = yaw_face

        if speed < 0.06 and abs(yaw_rate) < 0.18:
            state["settle_ticks"] = state.get("settle_ticks", 0) + 1
        else:
            state["settle_ticks"] = 0

        if state["settle_ticks"] >= 3 or t_in >= 1.8:
            min_panel_use = 0.43 if state["use_kneel"] else d_panel_min

            if d_panel < min_panel_use - 0.025:
                state["backout_target_d"] = min_panel_use + 0.08
                state["backout_next"] = "SETTLE"
                state["adjust_count"] += 1
                _set_phase(state, "BACK_OUT", t)
            else:
                relaxed = state["adjust_count"] >= 3
                stance = None
                if not state.get("force_move", False):
                    stance = _find_best_stance(
                        robot_xy,
                        robot_yaw,
                        button_xy,
                        n_xy,
                        panel,
                        state["squat_height"],
                        state["use_kneel"],
                        d_panel_min,
                        locked_side=state["locked_side"],
                        relaxed=relaxed,
                        min_abs_delta=state["min_abs_delta"],
                    )

                if stance is not None:
                    state["side"] = stance[0]
                    state["yaw_target"] = stance[1]
                    state["stance_delta"] = stance[2]
                    state["yaw_trim"] = 0.0
                    _set_phase(state, "TURN_STANCE", t)
                else:
                    state["adjust_count"] += 1
                    was_forced = state.get("force_move", False)
                    state["force_move"] = False

                    lat_now = float(np.dot(robot_xy - button_xy, face_left))
                    if state["locked_side"] is None and not state["use_kneel"]:
                        state["side"] = "right" if lat_now > 0.02 else "left"

                    p_goal = _compute_goal_xy(
                        button_xy,
                        n_xy,
                        panel,
                        state["side"],
                        state["d_btn_target"],
                        state["use_kneel"],
                        d_panel_min,
                        state["lat_mag"],
                    )
                    state["p_goal"] = p_goal
                    diff = p_goal - robot_xy
                    ad_n = float(np.linalg.norm(diff))
                    lat_to_goal = float(np.dot(diff, face_left))

                    if abs(lat_to_goal) > 0.24 and d_btn_now < 0.65:
                        state["backout_target_d"] = 0.78
                        state["backout_next"] = "ALIGN_PRE"
                        _set_phase(state, "BACK_OUT", t)
                    elif ad_n < 0.045:
                        # Already at p_goal; try stance search with current constraints
                        stance_r = _find_best_stance(
                            robot_xy,
                            robot_yaw,
                            button_xy,
                            n_xy,
                            panel,
                            state["squat_height"],
                            state["use_kneel"],
                            max(0.30, d_panel_min - 0.015),
                            locked_side=state["locked_side"],
                            relaxed=True,
                            min_abs_delta=state["min_abs_delta"],
                        )
                        same_failed = (
                            was_forced
                            and stance_r is not None
                            and stance_r[0] == state.get("last_attempt_side")
                            and abs(_wrap_pi(stance_r[1] - state.get("last_attempt_yaw", 99.0))) < 0.07
                        )
                        if stance_r is not None and not same_failed:
                            state["side"] = stance_r[0]
                            state["yaw_target"] = stance_r[1]
                            state["stance_delta"] = stance_r[2]
                            state["yaw_trim"] = 0.0
                            _set_phase(state, "TURN_STANCE", t)
                        else:
                            # Cannot improve at this spot: switch hand or back out to re-stage
                            if not state["use_kneel"]:
                                other = "right" if state["side"] == "left" else "left"
                                state["locked_side"] = other
                                state["side"] = other
                                state["min_abs_delta"] = 0.0
                                state["p_goal"] = _compute_goal_xy(
                                    button_xy,
                                    n_xy,
                                    panel,
                                    other,
                                    state["d_btn_target"],
                                    False,
                                    d_panel_min,
                                    state["lat_mag"],
                                )
                            state["backout_target_d"] = 0.72
                            state["backout_next"] = "ALIGN_PRE"
                            _set_phase(state, "BACK_OUT", t)
                    else:
                        state["approach_dir"] = diff / ad_n
                        state["approach_start_xy"] = robot_xy.copy()
                        state["approach_init_need_in"] = float(
                            np.dot(robot_xy - p_goal, n_xy)
                        )
                        state["crab_sign"] = (
                            (1.0 if lat_to_goal >= 0.0 else -1.0)
                            if abs(lat_to_goal) >= 0.03
                            else (-1.0 if state["side"] == "left" else 1.0)
                        )
                        _set_phase(state, "APPROACH", t)

    # ---------------- TURN_STANCE ----------------
    elif phase == "TURN_STANCE":
        vx, vy = 0.0, 0.0
        yaw_err_signed = _wrap_pi(yaw_target - robot_yaw)
        yaw_err = abs(yaw_err_signed)

        # Compensate standing in-place yaw deadband (~0.10-0.14 rad) once near target
        if t_in >= 0.40 and 0.04 < yaw_err < 0.38 and abs(yaw_rate) < 0.32:
            state["yaw_trim"] = _clamp(
                state["yaw_trim"] + 0.32 * yaw_err_signed, -0.24, 0.24
            )
        heading = _wrap_pi(yaw_target + state["yaw_trim"])

        min_panel_use = 0.42 if state["use_kneel"] else max(0.295, d_panel_min - 0.025)
        if d_panel < min_panel_use:
            state["backout_target_d"] = d_panel_min + 0.08
            state["backout_next"] = "SETTLE"
            _set_phase(state, "BACK_OUT", t)
        elif (
            (yaw_err < 0.06 and speed < 0.06 and abs(yaw_rate) < 0.18)
            or (t_in >= 2.2 and yaw_err < 0.10 and speed < 0.08)
            or t_in >= 3.2
        ):
            state["standing_d_btn"] = d_btn_now
            state["last_attempt_side"] = side
            state["last_attempt_yaw"] = yaw_target
            state["last_attempt_delta"] = abs(_wrap_pi(robot_yaw - yaw_face))
            _set_phase(state, "LOWER", t)

    # ---------------- LOWER ----------------
    elif phase == "LOWER":
        vx, vy = 0.0, 0.0
        heading = _wrap_pi(yaw_target + state["yaw_trim"])
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]
        left_hand = list(TUCK_WIDE_L)
        right_hand = list(TUCK_WIDE_R)

        if state["use_kneel"]:
            settled = (t_in >= 1.2 and robot_pos[2] < 0.54 and vz < 0.07) or t_in >= 3.2
        else:
            settled = (
                t_in >= 0.7
                and abs(robot_pos[2] - squat_height) < 0.05
                and vz < 0.07
            ) or t_in >= 2.2

        if settled:
            state["bias_t"] = 0.0
            state["bias_z"] = 0.0 if state["use_kneel"] else 0.06
            _set_phase(state, "PRE_PRESS", t)

    # ---------------- PRE_PRESS ----------------
    elif phase == "PRE_PRESS":
        vx, vy = 0.0, 0.0
        heading = _wrap_pi(yaw_target + state["yaw_trim"])
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]

        hand_key = "left_hand" if side == "left" else "right_hand"
        hand_world = np.array(robot[hand_key]["world"], dtype=float)
        target_world = button_pos + 0.09 * n_3d

        err_world = target_world - hand_world
        err_t = float(np.dot(err_world[:2], face_left))
        err_z = float(err_world[2])
        err_tan = math.hypot(err_t, err_z)

        if t_in >= 0.30 and err_tan < 0.16:
            state["bias_t"] = _clamp(state["bias_t"] + 0.22 * err_t, -0.09, 0.09)
            state["bias_z"] = _clamp(state["bias_z"] + 0.22 * err_z, -0.08, 0.14)

        corr_world = (
            target_world
            + state["bias_t"] * t_3d
            + np.array([0.0, 0.0, state["bias_z"]])
        )
        cmd_p = _world_to_pelvis(corr_world, robot_pos, robot_yaw)
        cmd_clamped = _clamp_hand(cmd_p, side)

        if side == "left":
            left_hand = cmd_clamped
            right_hand = list(TUCK_R)
        else:
            right_hand = cmd_clamped
            left_hand = list(TUCK_L)

        if (abs(err_t) < 0.035 and abs(err_z) < 0.035 and t_in >= 0.45) or t_in >= 1.4:
            state["push_depth"] = -0.08
            state["min_hand_front"] = 1.0
            _set_phase(state, "PRESS", t)

    # ---------------- PRESS ----------------
    elif phase == "PRESS":
        vx, vy = 0.0, 0.0
        heading = _wrap_pi(yaw_target + state["yaw_trim"])
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]

        hand_key = "left_hand" if side == "left" else "right_hand"
        hand_world = np.array(robot[hand_key]["world"], dtype=float)

        state["push_depth"] = min(0.11, state["push_depth"] + 0.019)
        push_depth = state["push_depth"]

        scan_t, scan_z = 0.0, 0.0
        if t_in >= 1.4:
            scans = [
                (0.0, 0.025),
                (0.0, -0.025),
                (0.025, 0.0),
                (-0.025, 0.0),
                (0.0, 0.045),
                (0.0, -0.045),
            ]
            idx = int((t_in - 1.4) / 0.45) % len(scans)
            scan_t, scan_z = scans[idx]

        goal_world = (
            button_pos
            - push_depth * n_3d
            + scan_t * t_3d
            + np.array([0.0, 0.0, scan_z])
        )
        err_world = goal_world - hand_world
        err_t = float(np.dot(err_world[:2], face_left))
        err_z = float(err_world[2])

        # Refine tangent/z bias only before reaching the button face; freeze during push-through (LO06, LO22)
        if push_depth < -0.01 and math.hypot(err_t, err_z) < 0.12:
            state["bias_t"] = _clamp(state["bias_t"] + 0.12 * err_t, -0.09, 0.09)
            state["bias_z"] = _clamp(state["bias_z"] + 0.12 * err_z, -0.08, 0.14)

        corr_world = (
            goal_world
            + state["bias_t"] * t_3d
            + np.array([0.0, 0.0, state["bias_z"]])
        )
        raw_p = _world_to_pelvis(corr_world, robot_pos, robot_yaw)
        cmd_clamped = _clamp_hand(raw_p, side)

        if side == "left":
            left_hand = cmd_clamped
            right_hand = list(TUCK_R)
        else:
            right_hand = cmd_clamped
            left_hand = list(TUCK_L)

        hand_front_dist = float(np.dot(hand_world[:2] - button_xy, n_xy))
        state["min_hand_front"] = min(state.get("min_hand_front", 1.0), hand_front_dist)
        x_sat = raw_p[0] >= 0.400
        z_sat_low = raw_p[2] <= -0.152 and (hand_world[2] > button_pos[2] + 0.03)

        if t_in >= 1.3 and z_sat_low:
            if not state["use_kneel"] and state["squat_height"] > 0.585:
                state["retry_reason"] = "lower_squat"
            else:
                state["retry_reason"] = "use_kneel"
            _set_phase(state, "RETRACT", t)
        elif t_in >= 1.7 and x_sat and state["min_hand_front"] > 0.04:
            state["retry_reason"] = "too_far"
            _set_phase(state, "RETRACT", t)
        elif t_in >= 4.1:
            if x_sat or state["min_hand_front"] > 0.025:
                state["retry_reason"] = "too_far"
            elif hand_world[2] > button_pos[2] + 0.035:
                if not state["use_kneel"] and state["squat_height"] > 0.585:
                    state["retry_reason"] = "lower_squat"
                else:
                    state["retry_reason"] = "use_kneel"
            else:
                state["retry_reason"] = "switch_hand"
            _set_phase(state, "RETRACT", t)

    # ---------------- RETRACT ----------------
    elif phase == "RETRACT":
        vx, vy = 0.0, 0.0
        heading = _wrap_pi(yaw_target + state["yaw_trim"])
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]
        left_hand = list(TUCK_WIDE_L)
        right_hand = list(TUCK_WIDE_R)

        hand_key = "left_hand" if side == "left" else "right_hand"
        hand_px = float(robot[hand_key]["pelvis"][0])

        if (t_in >= 0.40 and hand_px < 0.22) or t_in >= 0.80:
            if state.get("retry_reason") == "lower_squat":
                state["squat_height"] = 0.58
                _set_phase(state, "LOWER", t)
            else:
                _set_phase(state, "STAND_UP", t)

    # ---------------- STAND_UP ----------------
    elif phase == "STAND_UP":
        vx, vy = 0.0, 0.0
        heading = _wrap_pi(yaw_target + state["yaw_trim"])
        posture = "stand"
        left_hand = list(TUCK_WIDE_L)
        right_hand = list(TUCK_WIDE_R)

        if (t_in >= 0.7 and robot_pos[2] > 0.72 and vz < 0.08) or t_in >= 2.3:
            state["attempt"] += 1
            state["adjust_count"] = 0
            reason = state.get("retry_reason")
            last_delta = state.get("last_attempt_delta", 0.0)
            stand_d = state.get("standing_d_btn", d_btn_now)

            if reason == "too_far":
                if not state["use_kneel"] and last_delta < 0.62:
                    # First try a noticeably larger diagonal yaw twist + lateral offset (LO04)
                    state["min_abs_delta"] = min(0.72, max(state["min_abs_delta"], last_delta) + 0.12)
                    state["lat_mag"] = min(0.15, state["lat_mag"] + 0.025)
                    state["d_panel_min"] = max(0.305, state["d_panel_min"] - 0.015)
                    state["d_btn_target"] = max(
                        state["d_panel_min"], min(state["d_btn_target"], stand_d) - 0.03
                    )
                    state["force_move"] = True
                elif not state["use_kneel"]:
                    state["failed_sides"].add(state["side"])
                    if len(state["failed_sides"]) < 2:
                        other = "right" if state["side"] == "left" else "left"
                        state["locked_side"] = other
                        state["side"] = other
                        state["min_abs_delta"] = 0.50
                        state["d_panel_min"] = max(0.30, state["d_panel_min"] - 0.015)
                        state["d_btn_target"] = max(
                            state["d_panel_min"], min(state["d_btn_target"], stand_d) - 0.03
                        )
                        state["force_move"] = True
                    else:
                        state["use_kneel"] = True
                        state["locked_side"] = "right"
                        state["side"] = "right"
                        state["min_abs_delta"] = 0.36
                        state["d_btn_target"] = 0.44
                        state["force_move"] = True
                else:
                    state["d_btn_target"] = max(0.41, state["d_btn_target"] - 0.025)
                    state["min_abs_delta"] = min(0.68, last_delta + 0.08)
                    state["force_move"] = True
            elif reason == "use_kneel":
                state["use_kneel"] = True
                state["locked_side"] = "right"
                state["side"] = "right"
                state["min_abs_delta"] = 0.36
                state["d_btn_target"] = 0.44
                state["force_move"] = False
            else:
                if not state["use_kneel"]:
                    state["failed_sides"].add(state["side"])
                    other = "right" if state["side"] == "left" else "left"
                    state["locked_side"] = other
                    state["side"] = other
                    state["min_abs_delta"] = 0.48
                    state["squat_height"] = _clamp(
                        state["squat_height"] - 0.03, 0.58, 0.71
                    )
                state["force_move"] = True

            state["p_goal"] = _compute_goal_xy(
                button_xy,
                n_xy,
                panel,
                state["side"],
                state["d_btn_target"],
                state["use_kneel"],
                state["d_panel_min"],
                state["lat_mag"],
            )
            state["settle_ticks"] = 0
            _set_phase(state, "SETTLE", t)

    # Final safety guard: never walk unless standing upright
    if posture != "stand" or robot_pos[2] < 0.68:
        vx, vy = 0.0, 0.0

    action = {
        "base_velocity": [float(vx), float(vy)],
        "heading": float(heading),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = float(squat_height)

    return action, state
