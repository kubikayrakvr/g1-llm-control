import math
import numpy as np


def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return max(lo, min(hi, float(v)))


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


def _plan_path_around_panel(start_xy, goal_xy, panel, margin=0.65):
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


def _clamp_hand(pt, side):
    x = _clamp(pt[0], 0.15, 0.40)
    if side == "left":
        y = _clamp(pt[1], -0.05, 0.35)
    else:
        y = _clamp(pt[1], -0.35, 0.05)
    z = _clamp(pt[2], -0.15, 0.28)
    return [x, y, z]


def _compute_goal_pose(button_pos, n_xy, side, x_des, theta_deg):
    nx, ny = float(n_xy[0]), float(n_xy[1])
    yaw_face = math.atan2(-ny, -nx)
    theta = math.radians(theta_deg)
    if side == "left":
        yaw_target = _wrap_pi(yaw_face - theta)
        y_des = 0.21
    else:
        yaw_target = _wrap_pi(yaw_face + theta)
        y_des = -0.21
    fwd = np.array([math.cos(yaw_target), math.sin(yaw_target)])
    lft = np.array([-math.sin(yaw_target), math.cos(yaw_target)])
    p_goal = button_pos[:2] - x_des * fwd - y_des * lft
    return p_goal, yaw_target, y_des


def _find_best_press_pose(
    robot_xy,
    robot_yaw,
    button_xy,
    n_xy,
    panel,
    prefer_side,
    force_side,
    x_des,
    use_kneel,
    attempt,
    adjust_count,
):
    """Find an optimal (side, yaw) from the current standing xy without walking."""
    d_vec = button_xy - robot_xy
    r_dist = float(np.linalg.norm(d_vec))
    if r_dist < 0.14 or r_dist > 0.55:
        return None
    phi = math.atan2(d_vec[1], d_vec[0])
    yaw_face = math.atan2(-n_xy[1], -n_xy[0])

    # Acceptable standing button-in-pelvis x range (accounts for ~0.10 m pelvis shift in squat)
    if use_kneel:
        x_min_ok = 0.14
        x_max_ok = x_des + (0.05 if adjust_count < 3 else 0.07)
    else:
        x_min_ok = 0.11
        x_max_ok = x_des + (0.045 if adjust_count < 3 else 0.065)

    sh_min_clear = 0.145 if attempt < 2 else 0.125
    sides = [prefer_side] if force_side else [prefer_side, ("right" if prefer_side == "left" else "left")]

    best = None
    best_cost = 1e9

    for side in sides:
        side_pen = 0.0 if side == prefer_side else 0.025
        for theta_deg in range(8, 33, 2):
            theta = math.radians(theta_deg)
            yaw_cand = _wrap_pi(yaw_face - theta) if side == "left" else _wrap_pi(yaw_face + theta)
            alpha = _wrap_pi(phi - yaw_cand)
            x_cand = r_dist * math.cos(alpha)
            y_cand = r_dist * math.sin(alpha)

            if not (x_min_ok <= x_cand <= x_max_ok):
                continue
            if side == "left":
                if not (0.04 <= y_cand <= 0.29):
                    continue
                y_ideal = 0.21
            else:
                if not (-0.29 <= y_cand <= -0.04):
                    continue
                y_ideal = -0.21

            lft = np.array([-math.sin(yaw_cand), math.cos(yaw_cand)])
            sh_l = robot_xy + 0.20 * lft
            sh_r = robot_xy - 0.20 * lft
            if _dist_to_panel_xy(sh_l, panel) < sh_min_clear or _dist_to_panel_xy(sh_r, panel) < sh_min_clear:
                continue
            if float(np.dot(sh_l - button_xy, n_xy)) < sh_min_clear - 0.01:
                continue
            if float(np.dot(sh_r - button_xy, n_xy)) < sh_min_clear - 0.01:
                continue

            cost = (
                1.8 * abs(x_cand - x_des)
                + 1.0 * abs(y_cand - y_ideal)
                + 0.004 * abs(theta_deg - 20.0)
                + 0.08 * abs(_wrap_pi(yaw_cand - robot_yaw))
                + side_pen
            )
            if cost < best_cost:
                best_cost = cost
                best = (side, yaw_cand)

    return best


def _set_phase(state, phase, t):
    state["phase"] = phase
    state["phase_t0"] = t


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
    t_xy = np.array([-n_xy[1], n_xy[0]])
    t_3d = np.array([t_xy[0], t_xy[1], 0.0])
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
        state["side"] = "left"
        state["force_side"] = False
        state["use_kneel"] = bool(button_pos[2] < 0.43)
        # In squat, pelvis shifts ~0.10 m backward, so standing x_des=0.21 -> squatted x~0.31
        state["x_des"] = 0.25 if state["use_kneel"] else 0.21
        state["theta_deg"] = 24.0 if state["use_kneel"] else 20.0
        state["squat_height"] = _clamp(button_pos[2] + 0.04, 0.57, 0.72)
        state["attempt"] = 0
        state["adjust_count"] = 0
        state["micro_inward_tries"] = 0
        state["settle_ticks"] = 0
        state["coast_min"] = 0.31
        state["coast_k"] = 0.62
        state["measure_coast"] = False
        state["pulse_in_progress"] = False
        state["pulse_ticks"] = 0
        state["pulse_steps"] = 3
        state["pulse_step_base"] = 3
        state["bias_t"] = 0.0
        state["bias_z"] = 0.04
        state["push_depth"] = -0.06
        state["retry_reason"] = None

        p_goal, yaw_target, _ = _compute_goal_pose(
            button_pos, n_xy, state["side"], state["x_des"], state["theta_deg"]
        )
        p_pre = p_goal + 0.78 * n_xy
        state["p_goal"] = p_goal
        state["yaw_target"] = yaw_target
        state["p_pre"] = p_pre

        hx = float(panel["half_size"][0])
        hy = float(panel["half_size"][1])
        r_loc = _world_to_panel(robot_xy, panel)
        g_loc = _world_to_panel(p_goal, panel)
        pre_loc = _world_to_panel(p_pre, panel)
        d_front_init = float(np.dot(robot_xy - button_xy, n_xy))
        d_panel_init = _dist_to_panel_xy(robot_xy, panel)

        if (
            d_front_init >= 0.22
            and d_panel_init >= 0.22
            and float(np.linalg.norm(robot_xy - p_goal)) <= 0.45
            and not _seg_intersects_box(r_loc, g_loc, hx + 0.20, hy + 0.20)
        ):
            _set_phase(state, "SETTLE", t)
        elif (
            d_front_init >= 0.55
            and d_panel_init >= 0.50
            and float(np.linalg.norm(robot_xy - p_pre)) <= 0.25
        ):
            _set_phase(state, "ALIGN_PRE", t)
        elif (
            d_front_init >= 0.55
            and d_panel_init >= 0.50
            and not _seg_intersects_box(r_loc, pre_loc, hx + 0.50, hy + 0.50)
        ):
            state["waypoints"] = [p_pre.copy()]
            state["wp_idx"] = 0
            _set_phase(state, "NAVIGATE", t)
        else:
            state["waypoints"] = _plan_path_around_panel(robot_xy, p_pre, panel, margin=0.65)
            state["wp_idx"] = 0
            _set_phase(state, "NAVIGATE", t)

    # If button is already pressed, hold steady
    if btn.get("pressed", False) and obs.get("prev_action") is not None:
        hold = dict(obs["prev_action"])
        hold["base_velocity"] = [0.0, 0.0]
        return hold, state

    phase = state["phase"]
    t_in = t - state["phase_t0"]
    side = state["side"]
    p_goal = state["p_goal"]
    yaw_target = state["yaw_target"]
    p_pre = state["p_pre"]
    if state["use_kneel"]:
        d_min_safe = max(0.24, 0.27 - 0.015 * state["attempt"])
    else:
        d_min_safe = max(0.19, 0.22 - 0.015 * state["attempt"])
    d_panel = _dist_to_panel_xy(robot_xy, panel)
    d_front = float(np.dot(robot_xy - button_xy, n_xy))

    # Default standing-still action
    vx, vy = 0.0, 0.0
    heading = yaw_target
    left_hand = None
    right_hand = None
    posture = "stand"
    squat_height = state["squat_height"]

    # ---------------- NAVIGATE ----------------
    if phase == "NAVIGATE":
        waypoints = state["waypoints"]
        wp_idx = state["wp_idx"]
        hx = float(panel["half_size"][0])
        hy = float(panel["half_size"][1])
        r_loc = _world_to_panel(robot_xy, panel)

        # Shortcut to later waypoints only when line of sight safely clears panel
        while wp_idx + 1 < len(waypoints):
            nxt_loc = _world_to_panel(waypoints[wp_idx + 1], panel)
            if not _seg_intersects_box(r_loc, nxt_loc, hx + 0.62, hy + 0.62):
                wp_idx += 1
            else:
                break
        state["wp_idx"] = wp_idx

        wp = waypoints[wp_idx]
        diff = wp - robot_xy
        dist = float(np.linalg.norm(diff))
        is_last = wp_idx == len(waypoints) - 1

        if is_last:
            pos_pred = robot_xy + 0.55 * lin_vel
            dist_pred = float(np.linalg.norm(wp - pos_pred))
            passed = float(np.dot(wp - pos_pred, diff)) <= 0.0
            if dist < 0.18 or dist_pred < 0.15 or (dist < 0.55 and passed):
                _set_phase(state, "ALIGN_PRE", t)
                vx, vy = 0.0, 0.0
                heading = yaw_target
            else:
                v_dir = diff / max(dist, 1e-6)
                if d_panel < 0.52:
                    away = _away_from_panel_dir(robot_xy, panel)
                    w_rep = _clamp((0.52 - d_panel) / 0.16, 0.0, 1.0)
                    v_dir = (1.0 - w_rep) * v_dir + w_rep * away
                    v_nrm = float(np.linalg.norm(v_dir))
                    if v_nrm > 1e-6:
                        v_dir = v_dir / v_nrm
                if dist > 1.15:
                    spd = 0.72
                elif dist > 0.60:
                    spd = 0.52
                else:
                    spd = 0.40
                vx, vy = float(spd * v_dir[0]), float(spd * v_dir[1])
                heading = math.atan2(vy, vx) if dist > 0.90 else yaw_target
        else:
            if dist < 0.26:
                state["wp_idx"] = wp_idx + 1
                wp = waypoints[state["wp_idx"]]
                diff = wp - robot_xy
                dist = float(np.linalg.norm(diff))
            v_dir = diff / max(dist, 1e-6)
            if d_panel < 0.55:
                away = _away_from_panel_dir(robot_xy, panel)
                w_rep = _clamp((0.55 - d_panel) / 0.16, 0.0, 1.0)
                v_dir = (1.0 - w_rep) * v_dir + w_rep * away
                v_nrm = float(np.linalg.norm(v_dir))
                if v_nrm > 1e-6:
                    v_dir = v_dir / v_nrm
            spd = 0.70 if dist > 0.85 else (0.52 if dist > 0.45 else 0.42)
            vx, vy = float(spd * v_dir[0]), float(spd * v_dir[1])
            heading = math.atan2(vy, vx)

    # ---------------- ALIGN_PRE ----------------
    elif phase == "ALIGN_PRE":
        vx, vy = 0.0, 0.0
        heading = yaw_target
        yaw_err = abs(_wrap_pi(robot_yaw - yaw_target))
        if (yaw_err < 0.16 and speed < 0.06) or t_in > 3.2:
            diff = p_goal - robot_xy
            dist = float(np.linalg.norm(diff))
            state["settle_ticks"] = 0
            if dist < 0.36:
                _set_phase(state, "SETTLE", t)
            else:
                state["approach_dir"] = diff / max(dist, 1e-6)
                _set_phase(state, "APPROACH", t)

    # ---------------- APPROACH ----------------
    elif phase == "APPROACH":
        heading = yaw_target
        diff = p_goal - robot_xy
        dist = float(np.linalg.norm(diff))
        adir = state["approach_dir"]
        moving_inward = float(np.dot(adir, n_xy)) < -0.25
        v_along = max(0.0, float(np.dot(lin_vel, adir)))
        v_inward = max(0.0, float(-np.dot(lin_vel, n_xy)))
        proj_rem = float(np.dot(diff, adir))

        if moving_inward:
            coast_est = max(state["coast_min"], state["coast_k"] * v_along)
            d_panel_pred = d_panel - (max(0.22, 0.58 * v_inward) if v_inward > 0.12 else 0.0)
        else:
            coast_est = max(0.22, 0.52 * v_along)
            d_panel_pred = d_panel

        stop_now = (
            (moving_inward and d_panel_pred <= d_min_safe + 0.01)
            or (d_panel < d_min_safe)
            or (proj_rem <= coast_est and (t_in >= 0.35 or dist <= coast_est + 0.02))
            or dist < 0.10
            or t_in > 4.5
        )

        if stop_now:
            vx, vy = 0.0, 0.0
            state["settle_ticks"] = 0
            state["last_stop_pos"] = robot_xy.copy()
            state["last_stop_dir"] = adir.copy()
            state["last_stop_inward"] = moving_inward
            state["measure_coast"] = True
            _set_phase(state, "SETTLE", t)
        else:
            v_dir = diff / max(dist, 1e-6)
            spd = 0.44 if dist > 0.55 else 0.40
            vx, vy = float(spd * v_dir[0]), float(spd * v_dir[1])

    # ---------------- BACKUP ----------------
    elif phase == "BACKUP":
        heading = yaw_target
        diff = p_pre - robot_xy
        dist = float(np.linalg.norm(diff))
        pos_pred = robot_xy + 0.45 * lin_vel
        rem_out = float(np.dot(p_pre - pos_pred, n_xy))
        if rem_out <= 0.05 or dist < 0.18 or t_in > 3.5:
            vx, vy = 0.0, 0.0
            state["adjust_count"] = 0
            state["micro_inward_tries"] = 0
            _set_phase(state, "ALIGN_PRE", t)
        else:
            v_dir = diff / max(dist, 1e-6)
            vx, vy = float(0.42 * v_dir[0]), float(0.42 * v_dir[1])

    # ---------------- SETTLE ----------------
    elif phase == "SETTLE":
        vx, vy = 0.0, 0.0
        heading = yaw_target

        if speed < 0.045 and abs(yaw_rate) < 0.16:
            state["settle_ticks"] = state.get("settle_ticks", 0) + 1
        else:
            state["settle_ticks"] = 0

        ready = (state["settle_ticks"] >= 3) or t_in >= 2.2
        if ready:
            # Self-calibrate stopping coast estimate from previous approach
            if state.get("measure_coast", False):
                state["measure_coast"] = False
                if state.get("last_stop_inward", False):
                    err_in = float(np.dot(p_goal - robot_xy, state["last_stop_dir"]))
                    state["coast_min"] = _clamp(state["coast_min"] - 0.55 * err_in, 0.16, 0.48)
                    state["coast_k"] = _clamp(state["coast_k"] - 0.35 * err_in, 0.35, 0.85)

            # Measure last pulse movement to adapt micro-pulse duration
            if state.get("pulse_in_progress", False):
                state["pulse_in_progress"] = False
                moved = float(np.linalg.norm(robot_xy - state["pulse_start_pos"]))
                if moved < 0.035:
                    state["pulse_step_base"] = min(4, state["pulse_step_base"] + 1)
                elif moved > 0.18:
                    state["pulse_step_base"] = max(2, state["pulse_step_base"] - 1)

            # 1) Safety check: too close to panel
            if d_panel < d_min_safe or d_front < d_min_safe - 0.015:
                state["adjust_count"] += 1
                if (d_min_safe - d_panel) >= 0.08 or state["adjust_count"] >= 4:
                    _set_phase(state, "BACKUP", t)
                else:
                    state["pulse_dir"] = n_xy.copy()
                    state["pulse_steps"] = 3
                    state["pulse_ticks"] = 0
                    state["pulse_is_closer"] = False
                    state["pulse_start_pos"] = robot_xy.copy()
                    state["pulse_in_progress"] = True
                    _set_phase(state, "PULSE", t)
            else:
                # 2) Check if an optimal (side, yaw) works RIGHT FROM HERE without walking
                best_pose = _find_best_press_pose(
                    robot_xy,
                    robot_yaw,
                    button_xy,
                    n_xy,
                    panel,
                    state["side"],
                    state["force_side"],
                    state["x_des"],
                    state["use_kneel"],
                    state["attempt"],
                    state["adjust_count"],
                )
                if best_pose is not None:
                    best_side, best_yaw = best_pose
                    state["side"] = best_side
                    state["yaw_target"] = best_yaw
                    state["force_side"] = False
                    if abs(_wrap_pi(robot_yaw - best_yaw)) < 0.14:
                        _set_phase(state, "LOWER", t)
                    else:
                        _set_phase(state, "TURN_ONLY", t)
                else:
                    # 3) Need to reposition
                    err = p_goal - robot_xy
                    err_dist = float(np.linalg.norm(err))
                    err_in = float(-np.dot(err, n_xy))
                    err_t = float(np.dot(err, t_xy))
                    state["adjust_count"] += 1

                    if state["adjust_count"] >= 5 and err_in > 0.04:
                        _set_phase(state, "BACKUP", t)
                    elif err_dist >= 0.38:
                        state["approach_dir"] = err / max(err_dist, 1e-6)
                        _set_phase(state, "APPROACH", t)
                    elif abs(err_t) > 0.10 and err_in < 0.07:
                        # Pure sideways pulse (collision-free)
                        state["pulse_dir"] = (1.0 if err_t >= 0.0 else -1.0) * t_xy
                        state["pulse_steps"] = min(4, state["pulse_step_base"] + (1 if abs(err_t) > 0.22 else 0))
                        state["pulse_ticks"] = 0
                        state["pulse_is_closer"] = False
                        state["pulse_start_pos"] = robot_xy.copy()
                        state["pulse_in_progress"] = True
                        _set_phase(state, "PULSE", t)
                    elif err_in > 0.03:
                        if d_panel >= d_min_safe + 0.16:
                            state["pulse_dir"] = err / max(err_dist, 1e-6)
                            state["pulse_steps"] = state["pulse_step_base"] if err_dist < 0.24 else min(4, state["pulse_step_base"] + 1)
                            state["pulse_ticks"] = 0
                            state["pulse_is_closer"] = True
                            state["pulse_start_pos"] = robot_xy.copy()
                            state["pulse_in_progress"] = True
                            _set_phase(state, "PULSE", t)
                        elif state["micro_inward_tries"] < 2:
                            state["micro_inward_tries"] += 1
                            state["pulse_dir"] = err / max(err_dist, 1e-6)
                            state["pulse_steps"] = min(3, state["pulse_step_base"])
                            state["pulse_ticks"] = 0
                            state["pulse_is_closer"] = True
                            state["pulse_start_pos"] = robot_xy.copy()
                            state["pulse_in_progress"] = True
                            _set_phase(state, "PULSE", t)
                        else:
                            _set_phase(state, "BACKUP", t)
                    else:
                        # Slightly too close or tiny error: pulse backward or try LOWER
                        if err_in < -0.04:
                            state["pulse_dir"] = n_xy.copy()
                            state["pulse_steps"] = 3
                            state["pulse_ticks"] = 0
                            state["pulse_is_closer"] = False
                            state["pulse_start_pos"] = robot_xy.copy()
                            state["pulse_in_progress"] = True
                            _set_phase(state, "PULSE", t)
                        else:
                            _set_phase(state, "TURN_ONLY", t)

    # ---------------- PULSE ----------------
    elif phase == "PULSE":
        heading = yaw_target
        v_inward = max(0.0, float(-np.dot(lin_vel, n_xy)))
        abort = state.get("pulse_is_closer", False) and (
            d_panel < d_min_safe + 0.03 or (d_panel - 0.50 * v_inward) < d_min_safe
        )
        if state["pulse_ticks"] >= state["pulse_steps"] or abort:
            vx, vy = 0.0, 0.0
            state["settle_ticks"] = 0
            _set_phase(state, "SETTLE", t)
        else:
            pdir = state["pulse_dir"]
            vx, vy = float(0.40 * pdir[0]), float(0.40 * pdir[1])
            state["pulse_ticks"] += 1

    # ---------------- TURN_ONLY ----------------
    elif phase == "TURN_ONLY":
        vx, vy = 0.0, 0.0
        heading = state["yaw_target"]
        yaw_err = abs(_wrap_pi(robot_yaw - heading))
        if (yaw_err < 0.12 and abs(yaw_rate) < 0.15 and speed < 0.05) or t_in >= 2.2:
            if d_panel >= d_min_safe - 0.01:
                _set_phase(state, "LOWER", t)
            else:
                state["settle_ticks"] = 0
                _set_phase(state, "SETTLE", t)

    # ---------------- LOWER ----------------
    elif phase == "LOWER":
        vx, vy = 0.0, 0.0
        heading = state["yaw_target"]
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]
        # Tuck hands modestly to prevent default squat counterbalance from flinging arms into panel
        left_hand = [0.18, 0.22, -0.06]
        right_hand = [0.18, -0.22, -0.06]

        if state["use_kneel"]:
            settled = (t_in >= 1.0 and robot_pos[2] < 0.55 and vz < 0.08) or t_in >= 2.8
        else:
            settled = (
                t_in >= 0.7
                and abs(robot_pos[2] - squat_height) < 0.055
                and vz < 0.07
            ) or t_in >= 2.0
        if settled:
            state["bias_t"] = 0.0
            state["bias_z"] = 0.04
            _set_phase(state, "PRE_PRESS", t)

    # ---------------- PRE_PRESS ----------------
    elif phase == "PRE_PRESS":
        vx, vy = 0.0, 0.0
        heading = state["yaw_target"]
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]

        hand_key = "left_hand" if side == "left" else "right_hand"
        hand_world = np.array(robot[hand_key]["world"], dtype=float)
        target_world = button_pos + 0.08 * n_3d

        err_world = target_world - hand_world
        err_t = float(np.dot(err_world[:2], t_xy))
        err_z = float(err_world[2])

        state["bias_t"] = _clamp(state["bias_t"] + 0.30 * err_t, -0.10, 0.10)
        state["bias_z"] = _clamp(state["bias_z"] + 0.30 * err_z, -0.10, 0.12)

        corr_world = target_world + state["bias_t"] * t_3d + np.array([0.0, 0.0, state["bias_z"]])
        cmd_p = _world_to_pelvis(corr_world, robot_pos, robot_yaw)
        cmd_clamped = _clamp_hand(cmd_p, side)

        if side == "left":
            left_hand = cmd_clamped
            right_hand = None
        else:
            right_hand = cmd_clamped
            left_hand = None

        if (abs(err_t) < 0.03 and abs(err_z) < 0.03 and t_in >= 0.5) or t_in >= 1.5:
            state["push_depth"] = -0.06
            _set_phase(state, "PRESS", t)

    # ---------------- PRESS ----------------
    elif phase == "PRESS":
        vx, vy = 0.0, 0.0
        heading = state["yaw_target"]
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]

        hand_key = "left_hand" if side == "left" else "right_hand"
        hand_world = np.array(robot[hand_key]["world"], dtype=float)

        # Ramp straight into button; if not pressed by 2.0 s, scan small grid around center
        scan_t, scan_z = 0.0, 0.0
        if t_in < 2.0:
            state["push_depth"] = min(0.09, state["push_depth"] + 0.015)
            push_depth = state["push_depth"]
        else:
            scans = [
                (0.0, 0.025),
                (0.0, -0.025),
                (0.025, 0.0),
                (-0.025, 0.0),
                (0.02, 0.02),
                (-0.02, -0.02),
            ]
            dt_scan = t_in - 2.0
            slot = int(dt_scan / 0.9)
            phase_in_slot = dt_scan - slot * 0.9
            scan_t, scan_z = scans[slot % len(scans)]
            if phase_in_slot < 0.25:
                push_depth = -0.01
            else:
                push_depth = min(0.09, -0.01 + 0.22 * (phase_in_slot - 0.25))

        goal_world = (
            button_pos
            - push_depth * n_3d
            + scan_t * t_3d
            + np.array([0.0, 0.0, scan_z])
        )
        err_world = goal_world - hand_world
        err_t = float(np.dot(err_world[:2], t_xy))
        err_z = float(err_world[2])

        gain = 0.25 if push_depth < 0.01 else 0.14
        state["bias_t"] = _clamp(state["bias_t"] + gain * err_t, -0.10, 0.10)
        state["bias_z"] = _clamp(state["bias_z"] + gain * err_z, -0.10, 0.12)

        corr_world = goal_world + state["bias_t"] * t_3d + np.array([0.0, 0.0, state["bias_z"]])
        raw_p = _world_to_pelvis(corr_world, robot_pos, robot_yaw)
        cmd_clamped = _clamp_hand(raw_p, side)

        if side == "left":
            left_hand = cmd_clamped
            right_hand = None
        else:
            right_hand = cmd_clamped
            left_hand = None

        # Fast failure diagnosis and recovery
        hand_front_dist = float(np.dot(hand_world[:2] - button_xy, n_xy))
        x_sat = raw_p[0] > 0.398
        z_sat_low = raw_p[2] < -0.148 and (hand_world[2] > button_pos[2] + 0.025)
        y_sat = (
            (side == "left" and (raw_p[1] > 0.345 or raw_p[1] < -0.045))
            or (side == "right" and (raw_p[1] < -0.345 or raw_p[1] > 0.045))
        )

        if t_in >= 1.2 and z_sat_low:
            if not state["use_kneel"] and state["squat_height"] > 0.575:
                state["retry_reason"] = "lower_squat"
            else:
                state["retry_reason"] = "too_high"
            _set_phase(state, "RETRACT", t)
        elif t_in >= 1.6 and x_sat and hand_front_dist > 0.015:
            state["retry_reason"] = "too_far"
            _set_phase(state, "RETRACT", t)
        elif t_in >= 1.6 and y_sat and abs(err_t) > 0.04:
            state["retry_reason"] = "bad_y"
            _set_phase(state, "RETRACT", t)
        elif t_in >= 5.5:
            if hand_front_dist > 0.01 or x_sat:
                state["retry_reason"] = "too_far"
            elif hand_world[2] > button_pos[2] + 0.03:
                state["retry_reason"] = "too_high"
            else:
                state["retry_reason"] = "switch_hand"
            _set_phase(state, "RETRACT", t)

    # ---------------- RETRACT ----------------
    elif phase == "RETRACT":
        vx, vy = 0.0, 0.0
        heading = state["yaw_target"]
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]
        left_hand = [0.18, 0.22, -0.06]
        right_hand = [0.18, -0.22, -0.06]
        if t_in >= 0.45:
            if state.get("retry_reason") == "lower_squat":
                state["squat_height"] = 0.57
                _set_phase(state, "LOWER", t)
            else:
                _set_phase(state, "STAND_UP", t)

    # ---------------- STAND_UP ----------------
    elif phase == "STAND_UP":
        vx, vy = 0.0, 0.0
        heading = state["yaw_target"]
        posture = "stand"
        if robot_pos[2] < 0.72:
            left_hand = [0.18, 0.22, -0.06]
            right_hand = [0.18, -0.22, -0.06]
        else:
            left_hand = None
            right_hand = None

        if (t_in >= 0.7 and robot_pos[2] > 0.73 and vz < 0.10) or t_in >= 2.2:
            state["attempt"] += 1
            state["adjust_count"] = 0
            state["micro_inward_tries"] = 0
            reason = state.get("retry_reason")
            if reason == "too_far":
                state["x_des"] = max(0.14, state["x_des"] - 0.045)
                state["theta_deg"] = min(26.0, state["theta_deg"] + 3.0)
            elif reason == "too_high":
                state["use_kneel"] = True
                state["theta_deg"] = 24.0
                state["x_des"] = 0.24
            elif reason == "switch_hand":
                state["side"] = "right" if state["side"] == "left" else "left"
                state["force_side"] = True
                state["x_des"] = max(0.16, state["x_des"] - 0.02)

            p_goal, yaw_target, _ = _compute_goal_pose(
                button_pos, n_xy, state["side"], state["x_des"], state["theta_deg"]
            )
            state["p_goal"] = p_goal
            state["yaw_target"] = yaw_target
            state["p_pre"] = p_goal + 0.78 * n_xy
            state["settle_ticks"] = 0
            _set_phase(state, "SETTLE", t)

    # Final safety guard: never walk unless standing upright
    if posture != "stand" or robot_pos[2] < 0.66:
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
