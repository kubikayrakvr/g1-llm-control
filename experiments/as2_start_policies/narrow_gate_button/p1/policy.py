import math
import numpy as np


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _box_axes(box):
    yaw = float(box["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, s], dtype=float)
    v = np.array([-s, c], dtype=float)
    center = np.array(box["center"][:2], dtype=float)
    hx = float(box["half_size"][0])
    hy = float(box["half_size"][1])
    return center, u, v, hx, hy


def _closest_point_on_box_2d(pt, box):
    c, u, v, hx, hy = _box_axes(box)
    d = pt - c
    lx = float(np.clip(np.dot(d, u), -hx, hx))
    ly = float(np.clip(np.dot(d, v), -hy, hy))
    q = c + lx * u + ly * v
    return q, float(np.linalg.norm(pt - q))


def _seg_intersects_box_2d(a, b, box, margin=0.0):
    c, u, v, hx, hy = _box_axes(box)
    hx += margin
    hy += margin
    da = a - c
    db = b - c
    al = np.array([np.dot(da, u), np.dot(da, v)], dtype=float)
    bl = np.array([np.dot(db, u), np.dot(db, v)], dtype=float)
    dl = bl - al
    tmin, tmax = 0.0, 1.0
    for k, h in ((0, hx), (1, hy)):
        if abs(dl[k]) < 1e-9:
            if al[k] < -h or al[k] > h:
                return False
        else:
            t1 = (-h - al[k]) / dl[k]
            t2 = (h - al[k]) / dl[k]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def _compute_gap_geometry(gates, robot_pos_2d, button_pos_2d):
    c0, u0, v0, hx0, hy0 = _box_axes(gates[0])
    c1, u1, v1, hx1, hy1 = _box_axes(gates[1])

    best_sep = -1e9
    best_axis = u0
    for axis in (u0, v0, u1, v1):
        m0 = np.dot(c0, axis)
        m1 = np.dot(c1, axis)
        r0 = hx0 * abs(np.dot(u0, axis)) + hy0 * abs(np.dot(v0, axis))
        r1 = hx1 * abs(np.dot(u1, axis)) + hy1 * abs(np.dot(v1, axis))
        sep = abs(m1 - m0) - (r0 + r1)
        if sep > best_sep:
            best_sep = sep
            best_axis = axis

    T = best_axis.copy()
    if np.dot(c1 - c0, T) < 0.0:
        T = -T
    T = T / np.linalg.norm(T)

    m0 = np.dot(c0, T)
    m1 = np.dot(c1, T)
    r0 = hx0 * abs(np.dot(u0, T)) + hy0 * abs(np.dot(v0, T))
    r1 = hx1 * abs(np.dot(u1, T)) + hy1 * abs(np.dot(v1, T))
    t0 = m0 + r0
    t1 = m1 - r1
    t_gap = 0.5 * (t0 + t1)
    gap_width = max(0.0, t1 - t0)

    N = np.array([-T[1], T[0]], dtype=float)
    n0 = np.dot(c0, N)
    n1 = np.dot(c1, N)
    s0 = hx0 * abs(np.dot(u0, N)) + hy0 * abs(np.dot(v0, N))
    s1 = hx1 * abs(np.dot(u1, N)) + hy1 * abs(np.dot(v1, N))
    n_min = min(n0 - s0, n1 - s1)
    n_max = max(n0 + s0, n1 + s1)
    n_gap = 0.5 * (n_min + n_max)
    h_wall = 0.5 * (n_max - n_min)

    p_gap = t_gap * T + n_gap * N
    # Orient N from robot's side toward button's side
    if np.dot(button_pos_2d - p_gap, N) < 0.0:
        N = -N
    elif np.dot(robot_pos_2d - p_gap, N) > 0.0:
        N = -N

    return p_gap, T, N, gap_width, h_wall


def _plan_path_around_panel(start, goal, panel, gates):
    c, u, v, hx, hy = _box_axes(panel)

    for r_edge, r_corner, r_wall in ((0.42, 0.50, 0.38), (0.36, 0.44, 0.34), (0.30, 0.38, 0.28)):
        corners = [
            c + sx * (hx + r_corner) * u + sy * (hy + r_corner) * v
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
        ]
        nodes = [start] + corners + [goal]
        n = len(nodes)

        def edge_clear(i, j):
            a, b = nodes[i], nodes[j]
            if _seg_intersects_box_2d(a, b, panel, margin=r_edge):
                return False
            for g in gates:
                if _seg_intersects_box_2d(a, b, g, margin=r_wall):
                    return False
            return True

        dist = [1e9] * n
        prev = [-1] * n
        visited = [False] * n
        dist[0] = 0.0

        for _ in range(n):
            cur = -1
            best = 1e9
            for i in range(n):
                if not visited[i] and dist[i] < best:
                    best = dist[i]
                    cur = i
            if cur == -1 or cur == n - 1:
                break
            visited[cur] = True
            for j in range(n):
                if not visited[j] and edge_clear(cur, j):
                    d = dist[cur] + float(np.linalg.norm(nodes[j] - nodes[cur]))
                    if d < dist[j]:
                        dist[j] = d
                        prev[j] = cur

        if dist[n - 1] < 1e8:
            path = []
            idx = n - 1
            while idx != 0 and idx != -1:
                path.append(nodes[idx])
                idx = prev[idx]
            path.reverse()
            return path

    return [goal]


def _clamp_hand(pt, side):
    x = float(np.clip(pt[0], 0.15, 0.40))
    z = float(np.clip(pt[2], -0.15, 0.28))
    if side == "left":
        y = float(np.clip(pt[1], -0.05, 0.35))
    else:
        y = float(np.clip(pt[1], -0.35, 0.05))
    return [x, y, z]


def _world_to_pelvis_rot(vec3, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        c * vec3[0] + s * vec3[1],
        -s * vec3[0] + c * vec3[1],
        vec3[2],
    ], dtype=float)


def _precision_move(pos, vel, target, tol_stop, tol_start, state, t, max_speed=0.60):
    err = target - pos
    dist = float(np.linalg.norm(err))
    speed = float(np.linalg.norm(vel))

    mode = state.get("pm_mode", "IDLE")
    pm_t = state.get("pm_t", t)
    pulse_limit = state.get("pm_pulse_limit", 0.30)

    if dist > 0.32:
        state["pm_mode"] = "MOVE"
        state["pm_t"] = t
        state["pm_pulse_limit"] = 1.0
        v_mag = float(np.clip(0.95 * dist, 0.42, max_speed))
        return (err / dist) * v_mag

    if mode == "SETTLE":
        if (t - pm_t) >= 0.30 and speed < 0.07:
            state["pm_mode"] = "IDLE"
        return np.zeros(2, dtype=float)

    if mode == "IDLE":
        if dist <= tol_start:
            return np.zeros(2, dtype=float)
        state["pm_mode"] = "MOVE"
        state["pm_t"] = t
        state["pm_pulse_limit"] = 0.20 if dist < 0.12 else 0.45
        return (err / dist) * 0.40

    # mode == "MOVE"
    p_pred = pos + 0.25 * vel
    err_pred = target - p_pred
    if (
        float(np.linalg.norm(err_pred)) <= tol_stop
        or float(np.dot(err_pred, err)) <= 0.0
        or (t - pm_t) >= pulse_limit
    ):
        state["pm_mode"] = "SETTLE"
        state["pm_t"] = t
        return np.zeros(2, dtype=float)

    return (err / max(dist, 1e-6)) * 0.40


def _reset_pm(state, t):
    state["pm_mode"] = "IDLE"
    state["pm_t"] = t
    state["pm_pulse_limit"] = 0.30


def _compute_button_plan(obs, state, d_offset=0.0):
    button_pos = np.array(obs["button"]["pos"], dtype=float)
    bn_raw = np.array(obs["button"]["normal"][:2], dtype=float)
    bn_norm = float(np.linalg.norm(bn_raw))
    bn = bn_raw / max(bn_norm, 1e-6)
    bz = float(button_pos[2])

    panel = obs["panel"]
    pc, pu, pv, phx, phy = _box_axes(panel)
    n_panel_front = (
        float(np.dot(pc, bn))
        + phx * abs(float(np.dot(pu, bn)))
        + phy * abs(float(np.dot(pv, bn)))
    )
    protrusion = float(np.dot(button_pos[:2], bn)) - n_panel_front

    retry = state.get("retry_count", 0)
    if bz >= 0.76:
        posture = "stand"
        squat_height = 0.65
        base_d = max(0.37, 0.35 - protrusion)
        if retry >= 2 and bz < 0.85:
            posture = "squat"
            squat_height = float(np.clip(bz - 0.12, 0.57, 0.72))
            base_d = max(0.37, 0.36 - protrusion)
    elif bz >= 0.58:
        posture = "squat"
        squat_height = float(np.clip(bz - 0.10, 0.57, 0.72))
        base_d = max(0.38, 0.37 - protrusion)
        if retry >= 2 and bz < 0.65:
            posture = "kneel"
            base_d = max(0.39, 0.38 - protrusion)
    else:
        posture = "kneel"
        squat_height = 0.65
        base_d = max(0.39 if bz < 0.45 else 0.40, 0.38 - protrusion)

    d_stance = max(0.28, base_d - d_offset)
    e_x = -bn
    e_y = np.array([-e_x[1], e_x[0]], dtype=float)

    p_right = button_pos[:2] + d_stance * bn + 0.15 * e_y
    p_left = button_pos[:2] + d_stance * bn - 0.15 * e_y

    gates = obs["gates"]
    clr_r = min(_closest_point_on_box_2d(p_right, g)[1] for g in gates)
    clr_l = min(_closest_point_on_box_2d(p_left, g)[1] for g in gates)

    if clr_l > clr_r + 0.10 and clr_r < 0.48:
        hand_side = "left"
        y_off = -0.15
        p_stance = p_left
    else:
        hand_side = "right"
        y_off = 0.15
        p_stance = p_right

    # Pre-stance point well clear of panel and wall
    p_pre = p_stance
    for d_pre in (0.72, 0.60, 0.50, d_stance):
        cand = button_pos[:2] + d_pre * bn + y_off * e_y
        wall_clr = min(_closest_point_on_box_2d(cand, g)[1] for g in gates)
        if wall_clr >= 0.44:
            p_pre = cand
            break

    yaw_stance = math.atan2(e_x[1], e_x[0])
    state["target_posture"] = posture
    state["squat_height"] = squat_height
    state["d_stance"] = d_stance
    state["hand_side"] = hand_side
    state["p_stance"] = p_stance
    state["p_pre_stance"] = p_pre
    state["yaw_stance"] = yaw_stance
    state["bn"] = bn
    state["e_x"] = e_x
    state["e_y"] = e_y


def _apply_obstacle_guard(v_cmd, pos, gates, panel, guard_panel=True):
    v = v_cmd.copy()
    if float(np.linalg.norm(v)) < 1e-6:
        return v

    obstacles = list(gates) + ([panel] if guard_panel else [])
    for idx, box in enumerate(obstacles):
        min_clr = 0.40 if idx < len(gates) else 0.38
        q, d = _closest_point_on_box_2d(pos, box)
        if d < min_clr and d > 1e-6:
            away = (pos - q) / d
            vn = float(np.dot(v, away))
            if vn < 0.0:
                v = v - vn * away
            if d < min_clr - 0.05:
                v = v + 0.25 * away
    speed = float(np.linalg.norm(v))
    if speed > 0.05:
        v = v / speed * float(np.clip(speed, 0.40, 0.65))
    return v


def policy(obs, state):
    t = float(obs["t"])
    robot = obs["robot"]
    pos3 = np.array(robot["pos"], dtype=float)
    pos = pos3[:2]
    yaw = float(robot["yaw"])
    vel = np.array(robot["lin_vel"], dtype=float)
    speed = float(np.linalg.norm(vel))
    yaw_rate = float(robot["yaw_rate"])

    button_pos = np.array(obs["button"]["pos"], dtype=float)
    button_pressed = bool(obs["button"]["pressed"])
    gates = obs["gates"]
    panel = obs["panel"]

    if not state:
        p_gap, T, N, gap_width, h_wall = _compute_gap_geometry(gates, pos, button_pos[:2])
        d_approach = h_wall + 0.65
        d_exit = h_wall + 0.55

        # Ensure p_exit does not get too close to panel if panel is directly ahead
        for s in np.linspace(h_wall + 0.38, d_exit, 10):
            cand = p_gap + s * N
            if _closest_point_on_box_2d(cand, panel)[1] < 0.42:
                d_exit = max(h_wall + 0.38, float(s) - 0.05)
                break

        state["p_gap"] = p_gap
        state["T"] = T
        state["N"] = N
        state["h_wall"] = h_wall
        state["d_approach"] = d_approach
        state["d_exit"] = d_exit
        state["p_approach"] = p_gap - d_approach * N
        state["p_exit"] = p_gap + d_exit * N
        state["heading_sideways"] = None
        state["phase"] = "APPROACH_GAP"
        state["phase_t"] = t
        state["retry_count"] = 0
        state["d_offset"] = 0.0
        state["yz_int"] = np.zeros(2, dtype=float)
        state["push_offset"] = 0.12
        _reset_pm(state, t)
        _compute_button_plan(obs, state, d_offset=0.0)

    p_gap = state["p_gap"]
    T = state["T"]
    N = state["N"]
    h_wall = state["h_wall"]
    d_approach = state["d_approach"]
    d_exit = state["d_exit"]
    p_approach = state["p_approach"]

    rel_gap = pos - p_gap
    n_rel = float(np.dot(rel_gap, N))
    t_err = float(np.dot(rel_gap, T))
    t_vel = float(np.dot(vel, T))

    phase = state["phase"]
    base_vel = np.zeros(2, dtype=float)
    heading = yaw
    left_hand = None
    right_hand = None
    posture = "stand"
    squat_height = state["squat_height"]

    def set_phase(new_phase):
        state["phase"] = new_phase
        state["phase_t"] = t
        _reset_pm(state, t)

    if button_pressed:
        # Hold current pose cleanly once pressed
        prev = obs.get("prev_action") or {}
        action = {
            "base_velocity": [0.0, 0.0],
            "heading": float(prev.get("heading", yaw)),
            "left_hand": prev.get("left_hand", None),
            "right_hand": prev.get("right_hand", None),
            "posture": prev.get("posture", "stand"),
        }
        if action["posture"] == "squat":
            action["squat_height"] = float(squat_height)
        return action, state

    if phase == "APPROACH_GAP":
        dist_app = float(np.linalg.norm(p_approach - pos))
        if n_rel > -(h_wall + 0.48) and abs(t_err) > 0.15:
            # Back away from wall first before moving laterally
            target = pos - 0.50 * N
            base_vel = -0.45 * N
            heading = yaw
        else:
            base_vel = _precision_move(pos, vel, p_approach, 0.05, 0.08, state, t, max_speed=0.65)
            base_vel = _apply_obstacle_guard(base_vel, pos, gates, panel, guard_panel=False)
            if dist_app > 0.85:
                to_app = p_approach - pos
                heading = math.atan2(to_app[1], to_app[0])
            else:
                if state["heading_sideways"] is None:
                    y1 = math.atan2(T[1], T[0])
                    y2 = math.atan2(-T[1], -T[0])
                    state["heading_sideways"] = y1 if abs(_wrap_angle(y1 - yaw)) <= abs(_wrap_angle(y2 - yaw)) else y2
                heading = state["heading_sideways"]

        if (
            dist_app < 0.16
            or (-(h_wall + 0.85) <= n_rel <= -(h_wall + 0.48) and abs(t_err) < 0.10)
        ):
            if state["heading_sideways"] is None:
                y1 = math.atan2(T[1], T[0])
                y2 = math.atan2(-T[1], -T[0])
                state["heading_sideways"] = y1 if abs(_wrap_angle(y1 - yaw)) <= abs(_wrap_angle(y2 - yaw)) else y2
            set_phase("ALIGN_GAP")

    elif phase == "ALIGN_GAP":
        heading = state["heading_sideways"]
        yaw_err = abs(_wrap_angle(heading - yaw))

        # Only adjust N if outside safe band; otherwise focus purely on lateral T alignment
        n_target = n_rel
        if n_rel > -(h_wall + 0.50):
            n_target = -(h_wall + 0.65)
        elif n_rel < -(h_wall + 0.90):
            n_target = -(h_wall + 0.65)
        align_target = p_gap + n_target * N

        base_vel = _precision_move(pos, vel, align_target, 0.025, 0.035, state, t, max_speed=0.45)

        settled = speed < 0.08 and abs(yaw_rate) < 0.15 and yaw_err < 0.06
        good_pos = abs(t_err) < 0.035 and -(h_wall + 0.95) <= n_rel <= -(h_wall + 0.45)
        timeout_ok = (t - state["phase_t"]) > 4.5 and abs(t_err) < 0.055 and yaw_err < 0.08 and speed < 0.10

        if (settled and good_pos) or timeout_ok:
            set_phase("CROSS_GAP")

    elif phase == "CROSS_GAP":
        heading = state["heading_sideways"]
        yaw_err = abs(_wrap_angle(heading - yaw))

        # If misaligned before entering wall zone, re-align
        if n_rel < -(h_wall + 0.28) and (abs(t_err) > 0.085 or yaw_err > 0.16):
            set_phase("ALIGN_GAP")
            base_vel = np.zeros(2, dtype=float)
        else:
            v_n = 0.44
            v_t = float(np.clip(-2.2 * t_err - 0.50 * t_vel, -0.22, 0.22))
            base_vel = v_n * N + v_t * T

            if n_rel >= d_exit:
                # Plan collision-free path around panel to button
                p_stance = state["p_stance"]
                p_pre = state["p_pre_stance"]
                bn = state["bn"]
                direct_ok = (
                    float(np.dot(pos - button_pos[:2], bn)) > 0.25
                    and not _seg_intersects_box_2d(pos, p_stance, panel, margin=0.34)
                    and all(not _seg_intersects_box_2d(pos, p_stance, g, margin=0.35) for g in gates)
                    and float(np.linalg.norm(pos - p_stance)) < float(np.linalg.norm(pos - p_pre)) + 0.15
                )
                if direct_ok:
                    waypoints = [p_stance]
                else:
                    waypoints = _plan_path_around_panel(pos, p_pre, panel, gates)
                    if float(np.linalg.norm(waypoints[-1] - p_stance)) > 0.05:
                        waypoints.append(p_stance)
                state["waypoints"] = waypoints
                state["wp_idx"] = 0
                set_phase("NAV_TO_BUTTON")

    elif phase == "NAV_TO_BUTTON":
        waypoints = state["waypoints"]
        wp_idx = state["wp_idx"]
        wp = waypoints[wp_idx]
        is_last = (wp_idx == len(waypoints) - 1)
        dist_wp = float(np.linalg.norm(wp - pos))
        dist_stance = float(np.linalg.norm(state["p_stance"] - pos))

        if not is_last and dist_wp < 0.22:
            state["wp_idx"] += 1
            wp = waypoints[state["wp_idx"]]
            is_last = (state["wp_idx"] == len(waypoints) - 1)
            dist_wp = float(np.linalg.norm(wp - pos))

        if dist_stance < 1.2:
            heading = state["yaw_stance"]
        else:
            to_wp = wp - pos
            if float(np.linalg.norm(to_wp)) > 0.05:
                heading = math.atan2(to_wp[1], to_wp[0])
            else:
                heading = state["yaw_stance"]

        if is_last and dist_wp < 0.30:
            set_phase("ALIGN_BUTTON")
            base_vel = np.zeros(2, dtype=float)
        else:
            to_wp = wp - pos
            d = float(np.linalg.norm(to_wp))
            if d > 1e-6:
                v_mag = float(np.clip(0.95 * d, 0.42, 0.62)) if is_last else 0.58
                base_vel = (to_wp / d) * v_mag
            guard_panel = not (is_last and dist_wp < 0.50)
            base_vel = _apply_obstacle_guard(base_vel, pos, gates, panel, guard_panel=guard_panel)

    elif phase == "ALIGN_BUTTON":
        heading = state["yaw_stance"]
        p_stance = state["p_stance"]
        yaw_err = abs(_wrap_angle(heading - yaw))

        base_vel = _precision_move(pos, vel, p_stance, 0.028, 0.045, state, t, max_speed=0.45)

        rel_btn = pos - button_pos[:2]
        d_actual = float(np.dot(rel_btn, state["bn"]))
        y_err = abs(float(np.dot(pos - p_stance, state["e_y"])))
        d_err = abs(d_actual - state["d_stance"])

        settled = speed < 0.06 and abs(yaw_rate) < 0.12 and yaw_err < 0.08
        in_tol = d_err < 0.04 and y_err < 0.07
        timeout_ok = (t - state["phase_t"]) > 4.5 and speed < 0.08 and yaw_err < 0.12 and d_err < 0.065 and y_err < 0.11

        if (settled and in_tol) or timeout_ok:
            set_phase("SET_POSTURE")
            base_vel = np.zeros(2, dtype=float)

    elif phase == "SET_POSTURE":
        heading = state["yaw_stance"]
        base_vel = np.zeros(2, dtype=float)
        posture = state["target_posture"]

        expected_z = 0.78 if posture == "stand" else (squat_height if posture == "squat" else 0.49)
        elapsed = t - state["phase_t"]

        ready = False
        if posture == "stand":
            if elapsed >= 0.15 and speed < 0.07:
                ready = True
        else:
            if elapsed >= 0.60 and abs(pos3[2] - expected_z) < 0.055 and speed < 0.06:
                ready = True
            elif elapsed >= 2.5 and speed < 0.07:
                ready = True

        if ready:
            # Select hand dynamically based on button's lateral position in pelvis frame
            btn_pelvis = _world_to_pelvis_rot(button_pos - pos3, yaw)
            if btn_pelvis[1] > 0.02:
                state["active_hand"] = "left"
            elif btn_pelvis[1] < -0.02:
                state["active_hand"] = "right"
            else:
                state["active_hand"] = state["hand_side"]
            state["yz_int"] = np.zeros(2, dtype=float)
            state["push_offset"] = 0.12
            state["hold_t"] = None
            set_phase("PRE_REACH")

    elif phase == "PRE_REACH":
        heading = state["yaw_stance"]
        base_vel = np.zeros(2, dtype=float)
        posture = state["target_posture"]

        side = state["active_hand"]
        hand_key = "left_hand" if side == "left" else "right_hand"
        h_world = np.array(robot[hand_key]["world"], dtype=float)
        h_pelvis = np.array(robot[hand_key]["pelvis"], dtype=float)

        bn3 = np.array([state["bn"][0], state["bn"][1], 0.0], dtype=float)
        target_world = button_pos + 0.12 * bn3
        err_p = _world_to_pelvis_rot(target_world - h_world, yaw)

        if abs(err_p[1]) < 0.12 and abs(err_p[2]) < 0.12:
            state["yz_int"] = np.clip(state["yz_int"] + 0.18 * err_p[1:3], -0.06, 0.06)

        cmd = h_pelvis + err_p
        cmd[1] += state["yz_int"][0]
        cmd[2] += state["yz_int"][1]
        cmd_clamped = _clamp_hand(cmd, side)

        if side == "left":
            left_hand = cmd_clamped
        else:
            right_hand = cmd_clamped

        transverse_err = math.hypot(err_p[1], err_p[2])
        elapsed = t - state["phase_t"]
        if (elapsed >= 0.45 and transverse_err < 0.035) or elapsed >= 1.5:
            state["push_offset"] = 0.10
            state["hold_t"] = None
            set_phase("PUSH_BUTTON")

    elif phase == "PUSH_BUTTON":
        heading = state["yaw_stance"]
        base_vel = np.zeros(2, dtype=float)
        posture = state["target_posture"]

        side = state["active_hand"]
        hand_key = "left_hand" if side == "left" else "right_hand"
        h_world = np.array(robot[hand_key]["world"], dtype=float)
        h_pelvis = np.array(robot[hand_key]["pelvis"], dtype=float)

        state["push_offset"] = max(-0.14, state["push_offset"] - 0.015)

        # Small Y/Z wiggle if holding at max push without triggering press
        dy_wiggle = 0.0
        dz_wiggle = 0.0
        if state["push_offset"] <= -0.135:
            if state["hold_t"] is None:
                state["hold_t"] = t
            hold_dt = t - state["hold_t"]
            if 0.6 <= hold_dt < 1.1:
                dz_wiggle = 0.03
            elif 1.1 <= hold_dt < 1.6:
                dz_wiggle = -0.03
            elif 1.6 <= hold_dt < 2.1:
                dy_wiggle = 0.025
            elif 2.1 <= hold_dt < 2.6:
                dy_wiggle = -0.025
            elif hold_dt >= 2.6:
                set_phase("RETRY_STAND")

        bn3 = np.array([state["bn"][0], state["bn"][1], 0.0], dtype=float)
        ey3 = np.array([state["e_y"][0], state["e_y"][1], 0.0], dtype=float)
        target_world = (
            button_pos
            + state["push_offset"] * bn3
            + dy_wiggle * ey3
            + np.array([0.0, 0.0, dz_wiggle], dtype=float)
        )
        err_p = _world_to_pelvis_rot(target_world - h_world, yaw)
        if abs(err_p[1]) < 0.08 and abs(err_p[2]) < 0.08:
            state["yz_int"] = np.clip(state["yz_int"] + 0.15 * err_p[1:3], -0.06, 0.06)

        cmd = h_pelvis + err_p
        cmd[1] += state["yz_int"][0]
        cmd[2] += state["yz_int"][1]
        cmd_clamped = _clamp_hand(cmd, side)

        if side == "left":
            left_hand = cmd_clamped
        else:
            right_hand = cmd_clamped

    elif phase == "RETRY_STAND":
        heading = state["yaw_stance"]
        base_vel = np.zeros(2, dtype=float)
        posture = "stand"
        left_hand = None
        right_hand = None

        elapsed = t - state["phase_t"]
        if pos3[2] > 0.72 and speed < 0.08 and elapsed >= 0.5:
            state["retry_count"] += 1
            state["d_offset"] = min(0.10, state["d_offset"] + 0.04)
            _compute_button_plan(obs, state, d_offset=state["d_offset"])
            set_phase("ALIGN_BUTTON")

    # Safety invariant: never walk unless standing upright, never change posture while moving
    if posture != "stand" or pos3[2] < 0.68:
        base_vel = np.zeros(2, dtype=float)
    if posture != "stand" and speed >= 0.08:
        prev = obs.get("prev_action") or {}
        if prev.get("posture", "stand") == "stand":
            posture = "stand"
            base_vel = np.zeros(2, dtype=float)

    action = {
        "base_velocity": [float(base_vel[0]), float(base_vel[1])],
        "heading": float(_wrap_angle(heading)),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = float(squat_height)

    return action, state
