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


def _plan_path_around_panel(start_xy, goal_xy, panel, margin=0.60):
    hx = float(panel["half_size"][0])
    hy = float(panel["half_size"][1])
    ex, ey = hx + margin, hy + margin
    cx, cy = ex + 0.10, ey + 0.10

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
        y_des = 0.20 if theta_deg < 22.0 else 0.24
    else:
        yaw_target = _wrap_pi(yaw_face + theta)
        y_des = -0.20 if theta_deg < 22.0 else -0.24
    fwd = np.array([math.cos(yaw_target), math.sin(yaw_target)])
    lft = np.array([-math.sin(yaw_target), math.cos(yaw_target)])
    p_goal = button_pos[:2] - x_des * fwd - y_des * lft
    return p_goal, yaw_target, y_des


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
        state["use_kneel"] = bool(button_pos[2] < 0.44)
        state["x_des"] = 0.34
        state["theta_deg"] = 25.0 if state["use_kneel"] else 18.0
        state["squat_height"] = _clamp(button_pos[2] + 0.06, 0.57, 0.72)
        state["attempt"] = 0
        state["adjust_count"] = 0
        state["settle_ticks"] = 0
        state["bias_t"] = 0.0
        state["bias_z"] = 0.0
        state["push_depth"] = -0.07
        state["retry_reason"] = None

        p_goal, yaw_target, _ = _compute_goal_pose(
            button_pos, n_xy, state["side"], state["x_des"], state["theta_deg"]
        )
        p_pre = button_xy + 0.85 * n_xy
        state["p_goal"] = p_goal
        state["yaw_target"] = yaw_target
        state["p_pre"] = p_pre

        hx = float(panel["half_size"][0])
        hy = float(panel["half_size"][1])
        r_loc = _world_to_panel(robot_xy, panel)
        g_loc = _world_to_panel(p_goal, panel)
        d_front = float(np.dot(robot_xy - button_xy, n_xy))
        d_panel_init = _dist_to_panel_xy(robot_xy, panel)

        if (
            d_front >= 0.36
            and d_panel_init >= 0.36
            and float(np.linalg.norm(robot_xy - p_goal)) <= 0.65
            and not _seg_intersects_box(r_loc, g_loc, hx + 0.34, hy + 0.34)
        ):
            _set_phase(state, "ALIGN_PRE", t)
        else:
            state["waypoints"] = _plan_path_around_panel(robot_xy, p_pre, panel, margin=0.60)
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
    d_min_safe = max(0.28, 0.33 - 0.02 * state["attempt"])
    d_panel = _dist_to_panel_xy(robot_xy, panel)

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

        # Shortcut to later waypoints if line of sight clears obstacle box
        while wp_idx + 1 < len(waypoints):
            nxt_loc = _world_to_panel(waypoints[wp_idx + 1], panel)
            if not _seg_intersects_box(r_loc, nxt_loc, hx + 0.58, hy + 0.58):
                wp_idx += 1
            else:
                break
        state["wp_idx"] = wp_idx

        wp = waypoints[wp_idx]
        diff = wp - robot_xy
        dist = float(np.linalg.norm(diff))
        is_last = wp_idx == len(waypoints) - 1

        if is_last and dist < 0.16:
            _set_phase(state, "ALIGN_PRE", t)
            vx, vy = 0.0, 0.0
            heading = yaw_target
        else:
            if not is_last and dist < 0.22:
                state["wp_idx"] = wp_idx + 1
                wp = waypoints[state["wp_idx"]]
                diff = wp - robot_xy
                dist = float(np.linalg.norm(diff))

            v_dir = diff / max(dist, 1e-6)
            # Reactive safety repulsion if ever close to panel
            if d_panel < 0.48:
                away = _away_from_panel_dir(robot_xy, panel)
                w_rep = _clamp((0.48 - d_panel) / 0.15, 0.0, 1.0)
                v_dir = (1.0 - w_rep) * v_dir + w_rep * away
                v_nrm = float(np.linalg.norm(v_dir))
                if v_nrm > 1e-6:
                    v_dir = v_dir / v_nrm

            if dist > 0.80:
                spd = 0.72
            elif dist > 0.35:
                spd = 0.55
            else:
                spd = 0.42
            vx, vy = float(spd * v_dir[0]), float(spd * v_dir[1])

            dist_pre = float(np.linalg.norm(p_pre - robot_xy))
            if dist_pre > 1.0:
                heading = math.atan2(vy, vx)
            else:
                heading = yaw_target

    # ---------------- ALIGN_PRE ----------------
    elif phase == "ALIGN_PRE":
        vx, vy = 0.0, 0.0
        heading = yaw_target
        yaw_err = abs(_wrap_pi(robot_yaw - yaw_target))
        if (yaw_err < 0.16 and speed < 0.08) or t_in > 3.5:
            state["approach_dir"] = p_goal - robot_xy
            ad_n = float(np.linalg.norm(state["approach_dir"]))
            if ad_n > 1e-6:
                state["approach_dir"] = state["approach_dir"] / ad_n
            else:
                state["approach_dir"] = -n_xy
            state["settle_ticks"] = 0
            if ad_n < 0.08:
                _set_phase(state, "SETTLE", t)
            else:
                _set_phase(state, "APPROACH", t)

    # ---------------- APPROACH ----------------
    elif phase == "APPROACH":
        heading = yaw_target
        diff = p_goal - robot_xy
        dist = float(np.linalg.norm(diff))
        pos_pred = robot_xy + 0.22 * lin_vel
        d_now = float(np.dot(robot_xy - button_xy, n_xy))
        d_goal = float(np.dot(p_goal - button_xy, n_xy))
        d_pred = float(np.dot(pos_pred - button_xy, n_xy))
        proj_rem = float(np.dot(p_goal - pos_pred, state["approach_dir"]))

        stop_now = (
            d_panel < d_min_safe - 0.01
            or float(np.linalg.norm(p_goal - pos_pred)) < 0.06
            or proj_rem <= 0.02
            or (d_now > d_goal + 0.02 and d_pred <= d_goal + 0.01)
            or dist < 0.06
            or t_in > 5.0
        )

        if stop_now:
            vx, vy = 0.0, 0.0
            state["settle_ticks"] = 0
            _set_phase(state, "SETTLE", t)
        else:
            v_dir = diff / max(dist, 1e-6)
            spd = 0.45 if dist > 0.35 else 0.40
            vx, vy = float(spd * v_dir[0]), float(spd * v_dir[1])

    # ---------------- SETTLE ----------------
    elif phase == "SETTLE":
        vx, vy = 0.0, 0.0
        heading = yaw_target
        yaw_err = abs(_wrap_pi(robot_yaw - yaw_target))

        if speed < 0.05 and abs(yaw_rate) < 0.18:
            state["settle_ticks"] = state.get("settle_ticks", 0) + 1
        else:
            state["settle_ticks"] = 0

        ready = (state["settle_ticks"] >= 3 and yaw_err < 0.20) or t_in >= 2.2
        if ready:
            btn_pelvis = _world_to_pelvis(button_pos, robot_pos, robot_yaw)
            x_btn, y_btn = float(btn_pelvis[0]), float(btn_pelvis[1])
            x_min_ok = 0.23
            x_max_ok = 0.375 if state["adjust_count"] < 4 else 0.395
            if side == "left":
                y_ok = -0.01 <= y_btn <= 0.30
            else:
                y_ok = -0.30 <= y_btn <= 0.01

            # Safety check first: too close to panel
            if d_panel < d_min_safe or x_btn < x_min_ok:
                state["pulse_dir"] = n_xy.copy()
                state["pulse_steps"] = 2 if (d_min_safe - d_panel) > 0.05 else 1
                state["pulse_is_closer"] = False
                state["adjust_count"] += 1
                _set_phase(state, "PULSE", t)
            elif x_min_ok <= x_btn <= x_max_ok and y_ok and yaw_err <= 0.24:
                _set_phase(state, "LOWER", t)
            elif state["adjust_count"] >= 5 and d_panel >= d_min_safe and x_btn <= 0.42:
                _set_phase(state, "LOWER", t)
            else:
                err = p_goal - robot_xy
                err_dist = float(np.linalg.norm(err))
                state["adjust_count"] += 1
                if err_dist > 0.24:
                    state["approach_dir"] = err / max(err_dist, 1e-6)
                    _set_phase(state, "APPROACH", t)
                else:
                    # Avoid pulsing closer if already near safety margin
                    moving_closer = float(np.dot(err, n_xy)) < -0.01
                    if moving_closer and d_panel < d_min_safe + 0.03:
                        # Remove inward component; only adjust tangentially
                        err = float(np.dot(err, t_xy)) * t_xy
                        err_dist = float(np.linalg.norm(err))
                    if err_dist < 0.03:
                        _set_phase(state, "LOWER", t)
                    else:
                        state["pulse_dir"] = err / err_dist
                        state["pulse_steps"] = 2 if err_dist > 0.11 else 1
                        state["pulse_is_closer"] = float(np.dot(state["pulse_dir"], n_xy)) < -0.1
                        _set_phase(state, "PULSE", t)

    # ---------------- PULSE ----------------
    elif phase == "PULSE":
        heading = yaw_target
        steps_done = int(round(t_in / 0.1))
        abort = state.get("pulse_is_closer", False) and d_panel < d_min_safe
        if steps_done >= state["pulse_steps"] or abort:
            vx, vy = 0.0, 0.0
            state["settle_ticks"] = 0
            _set_phase(state, "SETTLE", t)
        else:
            pdir = state["pulse_dir"]
            vx, vy = float(0.40 * pdir[0]), float(0.40 * pdir[1])

    # ---------------- LOWER ----------------
    elif phase == "LOWER":
        vx, vy = 0.0, 0.0
        heading = yaw_target
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]
        if state["use_kneel"]:
            settled = (t_in >= 1.0 and robot_pos[2] < 0.55 and vz < 0.08) or t_in >= 3.0
        else:
            settled = (
                t_in >= 0.6
                and abs(robot_pos[2] - squat_height) < 0.045
                and vz < 0.08
            ) or t_in >= 2.2
        if settled:
            state["bias_t"] = 0.0
            state["bias_z"] = 0.0
            _set_phase(state, "PRE_PRESS", t)

    # ---------------- PRE_PRESS ----------------
    elif phase == "PRE_PRESS":
        vx, vy = 0.0, 0.0
        heading = yaw_target
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]

        hand_key = "left_hand" if side == "left" else "right_hand"
        hand_world = np.array(robot[hand_key]["world"], dtype=float)
        target_world = button_pos + 0.10 * n_3d

        err_world = target_world - hand_world
        err_t = float(np.dot(err_world[:2], t_xy))
        err_z = float(err_world[2])

        state["bias_t"] = _clamp(state["bias_t"] + 0.30 * err_t, -0.09, 0.09)
        state["bias_z"] = _clamp(state["bias_z"] + 0.30 * err_z, -0.09, 0.09)

        corr_world = target_world + state["bias_t"] * t_3d + np.array([0.0, 0.0, state["bias_z"]])
        cmd_p = _world_to_pelvis(corr_world, robot_pos, robot_yaw)
        cmd_clamped = _clamp_hand(cmd_p, side)

        if side == "left":
            left_hand = cmd_clamped
        else:
            right_hand = cmd_clamped

        if (abs(err_t) < 0.04 and abs(err_z) < 0.04 and t_in >= 0.5) or t_in >= 1.6:
            state["push_depth"] = -0.07
            _set_phase(state, "PRESS", t)

    # ---------------- PRESS ----------------
    elif phase == "PRESS":
        vx, vy = 0.0, 0.0
        heading = yaw_target
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]

        hand_key = "left_hand" if side == "left" else "right_hand"
        hand_world = np.array(robot[hand_key]["world"], dtype=float)

        state["push_depth"] = min(0.08, state["push_depth"] + 0.012)
        push_depth = state["push_depth"]

        # Micro-scan around button center if straight push hasn't triggered yet
        scan_t, scan_z = 0.0, 0.0
        if t_in >= 2.0:
            scans = [(0.0, 0.025), (0.0, -0.025), (0.025, 0.0), (-0.025, 0.0)]
            idx = int((t_in - 2.0) / 0.6) % len(scans)
            scan_t, scan_z = scans[idx]

        goal_world = (
            button_pos
            - push_depth * n_3d
            + scan_t * t_3d
            + np.array([0.0, 0.0, scan_z])
        )
        err_world = goal_world - hand_world
        err_t = float(np.dot(err_world[:2], t_xy))
        err_z = float(err_world[2])

        gain = 0.25 if push_depth < 0.01 else 0.12
        state["bias_t"] = _clamp(state["bias_t"] + gain * err_t, -0.08, 0.08)
        state["bias_z"] = _clamp(state["bias_z"] + gain * err_z, -0.08, 0.08)

        corr_world = goal_world + state["bias_t"] * t_3d + np.array([0.0, 0.0, state["bias_z"]])
        raw_p = _world_to_pelvis(corr_world, robot_pos, robot_yaw)
        cmd_clamped = _clamp_hand(raw_p, side)

        if side == "left":
            left_hand = cmd_clamped
        else:
            right_hand = cmd_clamped

        # Failure diagnosis and recovery
        hand_front_dist = float(np.dot(hand_world[:2] - button_xy, n_xy))
        x_sat = raw_p[0] > 0.405
        z_sat_low = raw_p[2] < -0.155 and (hand_world[2] > button_pos[2] + 0.025)

        if t_in >= 1.5 and z_sat_low:
            if not state["use_kneel"] and state["squat_height"] > 0.575:
                state["retry_reason"] = "lower_squat"
            else:
                state["retry_reason"] = "too_high"
            _set_phase(state, "RETRACT", t)
        elif t_in >= 1.8 and x_sat and hand_front_dist > 0.075:
            state["retry_reason"] = "too_far"
            _set_phase(state, "RETRACT", t)
        elif t_in >= 4.5:
            if hand_front_dist > 0.04 or x_sat:
                state["retry_reason"] = "too_far"
            elif hand_world[2] > button_pos[2] + 0.03:
                state["retry_reason"] = "too_high"
            else:
                state["retry_reason"] = "switch_hand"
            _set_phase(state, "RETRACT", t)

    # ---------------- RETRACT ----------------
    elif phase == "RETRACT":
        vx, vy = 0.0, 0.0
        heading = yaw_target
        posture = "kneel" if state["use_kneel"] else "squat"
        squat_height = state["squat_height"]
        left_hand = None
        right_hand = None
        if t_in >= 0.45:
            if state.get("retry_reason") == "lower_squat":
                state["squat_height"] = 0.57
                _set_phase(state, "LOWER", t)
            else:
                _set_phase(state, "STAND_UP", t)

    # ---------------- STAND_UP ----------------
    elif phase == "STAND_UP":
        vx, vy = 0.0, 0.0
        heading = yaw_target
        posture = "stand"
        left_hand = None
        right_hand = None
        if (t_in >= 0.6 and robot_pos[2] > 0.72) or t_in >= 2.2:
            state["attempt"] += 1
            state["adjust_count"] = 0
            reason = state.get("retry_reason")
            if reason == "too_far":
                state["x_des"] = max(0.25, state["x_des"] - 0.04)
                state["theta_deg"] = min(26.0, state["theta_deg"] + 4.0)
            elif reason == "too_high":
                state["use_kneel"] = True
                state["theta_deg"] = 25.0
                state["x_des"] = 0.34
            else:
                state["side"] = "right" if state["side"] == "left" else "left"
                state["x_des"] = max(0.27, state["x_des"] - 0.02)

            p_goal, yaw_target, _ = _compute_goal_pose(
                button_pos, n_xy, state["side"], state["x_des"], state["theta_deg"]
            )
            state["p_goal"] = p_goal
            state["yaw_target"] = yaw_target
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
