import math


def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _box_dist_and_normal(px, py, box):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    yaw = float(box["yaw"])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    c, s = math.cos(yaw), math.sin(yaw)

    dx = px - cx
    dy = py - cy
    lx = dx * c + dy * s
    ly = -dx * s + dy * c

    clx = _clamp(lx, -hx, hx)
    cly = _clamp(ly, -hy, hy)
    rx = lx - clx
    ry = ly - cly
    d = math.hypot(rx, ry)

    if d > 1e-9:
        nlx, nly = rx / d, ry / d
        nx = nlx * c - nly * s
        ny = nlx * s + nly * c
        return d, nx, ny

    pen_x = hx - abs(lx)
    pen_y = hy - abs(ly)
    if pen_x < pen_y:
        nlx = 1.0 if lx >= 0.0 else -1.0
        nly = 0.0
        dist = -pen_x
    else:
        nlx = 0.0
        nly = 1.0 if ly >= 0.0 else -1.0
        dist = -pen_y
    nx = nlx * c - nly * s
    ny = nlx * s + nly * c
    return dist, nx, ny


def _point_to_seg_dist(px, py, ax, ay, bx, by):
    vx = bx - ax
    vy = by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = _clamp(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _seg_to_box_dist(p1, p2, box):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    yaw = float(box["yaw"])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    c, s = math.cos(yaw), math.sin(yaw)

    ax = (p1[0] - cx) * c + (p1[1] - cy) * s
    ay = -(p1[0] - cx) * s + (p1[1] - cy) * c
    bx = (p2[0] - cx) * c + (p2[1] - cy) * s
    by = -(p2[0] - cx) * s + (p2[1] - cy) * c

    dx = bx - ax
    dy = by - ay
    tmin, tmax = 0.0, 1.0
    intersects = True
    for p0, d0, h in ((ax, dx, hx), (ay, dy, hy)):
        if abs(d0) < 1e-12:
            if p0 < -h or p0 > h:
                intersects = False
                break
        else:
            inv_d = 1.0 / d0
            t1 = (-h - p0) * inv_d
            t2 = (h - p0) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                intersects = False
                break
    if intersects:
        return 0.0

    best = math.hypot(max(abs(ax) - hx, 0.0), max(abs(ay) - hy, 0.0))
    d_b = math.hypot(max(abs(bx) - hx, 0.0), max(abs(by) - hy, 0.0))
    if d_b < best:
        best = d_b

    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            dc = _point_to_seg_dist(sx * hx, sy * hy, ax, ay, bx, by)
            if dc < best:
                best = dc
    return best


def _box_corner_nodes(box, radius):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    yaw = float(box["yaw"])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    c, s = math.cos(yaw), math.sin(yaw)
    r_v = radius * 1.12
    diag = r_v * 0.7071067811865476
    nodes = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for lx, ly in (
                (sx * (hx + r_v), sy * hy),
                (sx * (hx + diag), sy * (hy + diag)),
                (sx * hx, sy * (hy + r_v)),
            ):
                wx = cx + lx * c - ly * s
                wy = cy + lx * s + ly * c
                nodes.append((wx, wy))
    return nodes


def _plan_path(start_xy, goal_xy, wall, panel):
    d_sw, _, _ = _box_dist_and_normal(start_xy[0], start_xy[1], wall)
    d_sp, _, _ = _box_dist_and_normal(start_xy[0], start_xy[1], panel)
    d_gw, _, _ = _box_dist_and_normal(goal_xy[0], goal_xy[1], wall)
    d_gp, _, _ = _box_dist_and_normal(goal_xy[0], goal_xy[1], panel)

    clearances = (
        (0.58, 0.55),
        (0.50, 0.48),
        (0.44, 0.42),
        (0.38, 0.36),
        (0.32, 0.32),
        (0.27, 0.27),
    )

    for rw, rp in clearances:
        nodes = [start_xy, goal_xy]
        for pt in _box_corner_nodes(wall, rw):
            dp, _, _ = _box_dist_and_normal(pt[0], pt[1], panel)
            if dp >= rp - 1e-4:
                nodes.append(pt)
        for pt in _box_corner_nodes(panel, rp):
            dw, _, _ = _box_dist_and_normal(pt[0], pt[1], wall)
            if dw >= rw - 1e-4:
                nodes.append(pt)

        n = len(nodes)
        adj = [[] for _ in range(n)]
        rw_s = min(rw, max(0.24, d_sw - 0.02))
        rp_s = min(rp, max(0.24, d_sp - 0.02))
        rw_g = min(rw, max(0.24, d_gw - 0.02))
        rp_g = min(rp, max(0.24, d_gp - 0.02))

        for i in range(n):
            pi = nodes[i]
            for j in range(i + 1, n):
                pj = nodes[j]
                req_w = rw
                req_p = rp
                if i == 0 or j == 0:
                    req_w = min(req_w, rw_s)
                    req_p = min(req_p, rp_s)
                if i == 1 or j == 1:
                    req_w = min(req_w, rw_g)
                    req_p = min(req_p, rp_g)

                if _seg_to_box_dist(pi, pj, wall) < req_w - 1e-4:
                    continue
                if _seg_to_box_dist(pi, pj, panel) < req_p - 1e-4:
                    continue
                dist = math.hypot(pj[0] - pi[0], pj[1] - pi[1])
                adj[i].append((j, dist))
                adj[j].append((i, dist))

        # Dijkstra on small graph
        inf = 1e18
        dist_arr = [inf] * n
        prev_arr = [-1] * n
        used = [False] * n
        dist_arr[0] = 0.0

        for _ in range(n):
            u = -1
            best_d = inf
            for k in range(n):
                if not used[k] and dist_arr[k] < best_d:
                    best_d = dist_arr[k]
                    u = k
            if u == -1 or u == 1:
                break
            used[u] = True
            for v, w in adj[u]:
                nd = best_d + w
                if nd < dist_arr[v]:
                    dist_arr[v] = nd
                    prev_arr[v] = u

        if dist_arr[1] < inf * 0.5:
            path = []
            cur = 1
            while cur != -1:
                path.append(nodes[cur])
                cur = prev_arr[cur]
            path.reverse()
            return path, rw, rp

    return [start_xy, goal_xy], 0.25, 0.25


def _choose_approach_point(btn_xy, normal_xy, wall, panel):
    candidates = (0.65, 0.70, 0.60, 0.55, 0.50, 0.46, 0.42)
    best_pt = None
    best_score = -1e9
    for d in candidates:
        px = btn_xy[0] + d * normal_xy[0]
        py = btn_xy[1] + d * normal_xy[1]
        dw, _, _ = _box_dist_and_normal(px, py, wall)
        dp, _, _ = _box_dist_and_normal(px, py, panel)
        if dw >= 0.58 and dp >= 0.55:
            return (px, py)
        score = min(dw, dp) - 0.05 * abs(d - 0.58)
        if score > best_score:
            best_score = score
            best_pt = (px, py)
    return best_pt


def _world_to_pelvis(p_world, robot_pos, robot_yaw):
    dx = p_world[0] - robot_pos[0]
    dy = p_world[1] - robot_pos[1]
    dz = p_world[2] - robot_pos[2]
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    return (dx * c + dy * s, -dx * s + dy * c, dz)


def _vec_world_to_pelvis(v_world, robot_yaw):
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    return (v_world[0] * c + v_world[1] * s, -v_world[0] * s + v_world[1] * c, v_world[2])


def _filter_velocity(vx, vy, desired_speed, robot_xy, wall, panel, r_wall, r_panel):
    spd = math.hypot(vx, vy)
    if spd < 1e-6:
        return 0.0, 0.0
    vx = vx / spd * desired_speed
    vy = vy / spd * desired_speed

    for box, r_margin in ((wall, r_wall), (panel, r_panel)):
        d, nx, ny = _box_dist_and_normal(robot_xy[0], robot_xy[1], box)
        vn = vx * nx + vy * ny
        if d < r_margin:
            v_push = _clamp(0.45 * (r_margin - d) / 0.12, 0.0, 0.50)
            if vn < v_push:
                vx += (v_push - vn) * nx
                vy += (v_push - vn) * ny
        else:
            cur_spd = math.hypot(vx, vy)
            if cur_spd > 1e-6:
                ax = robot_xy[0] + 0.25 * (vx / cur_spd) * 0.45
                ay = robot_xy[1] + 0.25 * (vy / cur_spd) * 0.45
                da, nax, nay = _box_dist_and_normal(ax, ay, box)
                if da < r_margin - 0.02:
                    vna = vx * nax + vy * nay
                    if vna < 0.0:
                        vx -= vna * nax
                        vy -= vna * nay

    out_spd = math.hypot(vx, vy)
    if out_spd < 0.05:
        dw, nwx, nwy = _box_dist_and_normal(robot_xy[0], robot_xy[1], wall)
        dp, npx, npy = _box_dist_and_normal(robot_xy[0], robot_xy[1], panel)
        if dw < r_wall - 0.04:
            return 0.40 * nwx, 0.40 * nwy
        if dp < r_panel - 0.04:
            return 0.40 * npx, 0.40 * npy
        return 0.0, 0.0

    target_spd = _clamp(desired_speed, 0.40, 0.75)
    return vx / out_spd * target_spd, vy / out_spd * target_spd


def _clamp_hand(hand_name, x, y, z):
    xc = _clamp(float(x), 0.15, 0.40)
    zc = _clamp(float(z), -0.15, 0.28)
    if hand_name == "left_hand":
        yc = _clamp(float(y), -0.05, 0.35)
    else:
        yc = _clamp(float(y), -0.35, 0.05)
    return [xc, yc, zc]


def policy(obs, state):
    t = float(obs["t"])
    robot = obs["robot"]
    r_pos = [float(robot["pos"][0]), float(robot["pos"][1]), float(robot["pos"][2])]
    r_xy = (r_pos[0], r_pos[1])
    r_yaw = float(robot["yaw"])
    r_vel = (float(robot["lin_vel"][0]), float(robot["lin_vel"][1]))
    r_speed = math.hypot(r_vel[0], r_vel[1])

    btn = obs["button"]
    btn_pos = [float(btn["pos"][0]), float(btn["pos"][1]), float(btn["pos"][2])]
    btn_xy = (btn_pos[0], btn_pos[1])
    nx_raw, ny_raw = float(btn["normal"][0]), float(btn["normal"][1])
    n_norm = math.hypot(nx_raw, ny_raw)
    panel = obs["panel"]
    wall = obs["wall"]
    if n_norm > 1e-6:
        n_xy = (nx_raw / n_norm, ny_raw / n_norm)
    else:
        dx = btn_xy[0] - float(panel["center"][0])
        dy = btn_xy[1] - float(panel["center"][1])
        dn = math.hypot(dx, dy)
        n_xy = (dx / dn, dy / dn) if dn > 1e-6 else (1.0, 0.0)

    tan_xy = (-n_xy[1], n_xy[0])
    yaw_face = math.atan2(-n_xy[1], -n_xy[0])
    yaw_err = _wrap_pi(yaw_face - r_yaw)

    d_now = (r_xy[0] - btn_xy[0]) * n_xy[0] + (r_xy[1] - btn_xy[1]) * n_xy[1]
    lat_now = (r_xy[0] - btn_xy[0]) * tan_xy[0] + (r_xy[1] - btn_xy[1]) * tan_xy[1]
    d_wall_now, nwx, nwy = _box_dist_and_normal(r_xy[0], r_xy[1], wall)
    d_panel_now, npx, npy = _box_dist_and_normal(r_xy[0], r_xy[1], panel)

    # Initialize state once
    if not state:
        p_approach = _choose_approach_point(btn_xy, n_xy, wall, panel)
        init_d_target = 0.42 if btn_pos[2] < 0.65 else 0.39
        p_press_init = (
            btn_xy[0] + init_d_target * n_xy[0],
            btn_xy[1] + init_d_target * n_xy[1],
        )
        dw_p, _, _ = _box_dist_and_normal(p_press_init[0], p_press_init[1], wall)
        if dw_p < 0.38:
            init_d_target = max(0.34, init_d_target - (0.38 - dw_p))
            p_press_init = (
                btn_xy[0] + init_d_target * n_xy[0],
                btn_xy[1] + init_d_target * n_xy[1],
            )

        path, rw_plan, rp_plan = _plan_path(r_xy, p_approach, wall, panel)

        start_in_align = (
            0.32 <= d_now <= 0.72
            and abs(lat_now) <= 0.25
            and _seg_to_box_dist(r_xy, p_press_init, wall) >= 0.38
            and _seg_to_box_dist(r_xy, p_press_init, panel) >= 0.30
        )

        state["phase"] = "ALIGN" if start_in_align else "NAVIGATE"
        state["p_approach"] = p_approach
        state["path"] = path
        state["wp_idx"] = 1 if len(path) > 1 else 0
        state["rw_plan"] = rw_plan
        state["rp_plan"] = rp_plan
        state["d_target"] = init_d_target
        state["posture"] = "stand"
        state["last_progress_t"] = t
        state["last_progress_xy"] = r_xy
        state["align_start_t"] = t
        state["settle_ticks"] = 0
        state["pulse_steps_left"] = 0
        state["pulse_dir"] = (0.0, 0.0)
        state["last_pulse_end_t"] = -10.0
        state["pulse_start_xy"] = None
        state["extra_ticks"] = 0
        state["posture_t"] = t
        state["active_hand"] = "left_hand"
        state["pre_press_t"] = t
        state["press_t"] = t
        state["push_x"] = 0.20
        state["off_y"] = 0.0
        state["off_z"] = 0.0
        state["max_x_t"] = None
        state["retract_t"] = t
        state["retry_count"] = 0

    # If already pressed, hold position and keep pressing
    if btn.get("pressed", False):
        prev = obs.get("prev_action") or {}
        action = {
            "base_velocity": [0.0, 0.0],
            "heading": float(prev.get("heading", yaw_face)),
            "left_hand": prev.get("left_hand", None),
            "right_hand": prev.get("right_hand", None),
            "posture": prev.get("posture", state["posture"]),
        }
        return action, state

    vx, vy = 0.0, 0.0
    heading = yaw_face
    left_hand = None
    right_hand = None
    posture = state["posture"]

    phase = state["phase"]

    # Helper target press point
    d_target = state["d_target"]
    p_press = (btn_xy[0] + d_target * n_xy[0], btn_xy[1] + d_target * n_xy[1])

    # ======================== PHASE: NAVIGATE ========================
    if phase == "NAVIGATE":
        posture = "stand"
        state["posture"] = "stand"
        p_app = state["p_approach"]
        path = state["path"]
        wp_idx = state["wp_idx"]
        rw_plan = state["rw_plan"]
        rp_plan = state["rp_plan"]

        # Stuck detection -> replan
        if math.hypot(r_xy[0] - state["last_progress_xy"][0], r_xy[1] - state["last_progress_xy"][1]) > 0.18:
            state["last_progress_t"] = t
            state["last_progress_xy"] = r_xy
        elif t - state["last_progress_t"] > 2.5:
            path, rw_plan, rp_plan = _plan_path(r_xy, p_app, wall, panel)
            state["path"] = path
            state["wp_idx"] = 1 if len(path) > 1 else 0
            state["rw_plan"] = rw_plan
            state["rp_plan"] = rp_plan
            state["last_progress_t"] = t
            state["last_progress_xy"] = r_xy
            wp_idx = state["wp_idx"]

        # Line-of-sight shortcutting
        req_w_los = max(0.30, rw_plan - 0.04)
        req_p_los = max(0.30, rp_plan - 0.04)
        for k in range(len(path) - 1, wp_idx - 1, -1):
            if (
                _seg_to_box_dist(r_xy, path[k], wall) >= req_w_los
                and _seg_to_box_dist(r_xy, path[k], panel) >= req_p_los
            ):
                wp_idx = k
                break

        while wp_idx < len(path) - 1 and math.hypot(path[wp_idx][0] - r_xy[0], path[wp_idx][1] - r_xy[1]) < 0.28:
            wp_idx += 1
        state["wp_idx"] = wp_idx

        d_app = math.hypot(p_app[0] - r_xy[0], p_app[1] - r_xy[1])
        p_stop = (r_xy[0] + 0.28 * r_vel[0], r_xy[1] + 0.28 * r_vel[1])
        d_stop_app = math.hypot(p_app[0] - p_stop[0], p_app[1] - p_stop[1])

        direct_front_ready = (
            0.33 <= d_now <= 0.70
            and abs(lat_now) <= 0.22
            and _seg_to_box_dist(r_xy, p_press, wall) >= 0.38
            and _seg_to_box_dist(r_xy, p_press, panel) >= 0.30
        )

        if d_app < 0.24 or (wp_idx == len(path) - 1 and d_stop_app < 0.16) or direct_front_ready:
            state["phase"] = "ALIGN"
            state["align_start_t"] = t
            state["settle_ticks"] = 0
            state["pulse_steps_left"] = 0
            state["last_pulse_end_t"] = t - 0.2
            state["pulse_start_xy"] = None
            vx, vy = 0.0, 0.0
            heading = yaw_face
        else:
            tgt = path[wp_idx]
            dx = tgt[0] - r_xy[0]
            dy = tgt[1] - r_xy[1]
            d_tgt = math.hypot(dx, dy)
            d_obs = min(d_wall_now, d_panel_now)

            if d_app < 0.65:
                des_spd = 0.42
            elif d_obs < 0.65 or d_tgt < 0.45:
                des_spd = 0.48
            else:
                des_spd = 0.65

            rw_filt = _clamp(rw_plan - 0.04, 0.32, 0.48)
            rp_filt = _clamp(rp_plan - 0.04, 0.32, 0.48)
            vx, vy = _filter_velocity(dx, dy, des_spd, r_xy, wall, panel, rw_filt, rp_filt)

            if d_app < 1.15:
                heading = yaw_face
            elif math.hypot(vx, vy) > 0.1:
                heading = math.atan2(vy, vx)
            else:
                heading = r_yaw

    # ======================== PHASE: ALIGN ========================
    elif phase == "ALIGN":
        posture = "stand"
        state["posture"] = "stand"
        heading = yaw_face

        # If still rising from squat/kneel, wait
        if r_pos[2] < 0.70:
            vx, vy = 0.0, 0.0
        else:
            # Emergency back-off if too close to panel or wall
            if d_panel_now < 0.29:
                vx, vy = 0.40 * npx, 0.40 * npy
                state["pulse_steps_left"] = 0
                state["settle_ticks"] = 0
            elif d_wall_now < 0.30:
                vx, vy = 0.40 * nwx, 0.40 * nwy
                state["pulse_steps_left"] = 0
                state["settle_ticks"] = 0
            else:
                # Relax acceptance slightly if taking long
                align_elapsed = t - state["align_start_t"]
                if align_elapsed < 8.0:
                    d_lo = max(0.30, d_target - 0.05)
                    d_hi = min(0.45, d_target + 0.04)
                    lat_tol = 0.18
                    yaw_tol = 0.12
                else:
                    d_lo = 0.30
                    d_hi = 0.45
                    lat_tol = 0.24
                    yaw_tol = 0.18

                in_pos = (d_lo <= d_now <= d_hi) and (abs(lat_now) <= lat_tol) and (d_panel_now >= 0.30)

                err_x = p_press[0] - r_xy[0]
                err_y = p_press[1] - r_xy[1]
                err_dist = math.hypot(err_x, err_y)

                if in_pos:
                    vx, vy = 0.0, 0.0
                    state["pulse_steps_left"] = 0
                    if r_speed < 0.08 and abs(yaw_err) <= yaw_tol:
                        state["settle_ticks"] += 1
                        if state["settle_ticks"] >= 3:
                            state["phase"] = "POSTURE"
                            state["posture_t"] = t
                    else:
                        state["settle_ticks"] = 0
                elif abs(yaw_err) > 0.50 and err_dist < 0.45:
                    # Turn in place first before fine stepping near panel
                    vx, vy = 0.0, 0.0
                    state["pulse_steps_left"] = 0
                    state["settle_ticks"] = 0
                elif err_dist > 0.22 and state["pulse_steps_left"] == 0:
                    # Predictive smooth approach
                    state["settle_ticks"] = 0
                    p_stop = (r_xy[0] + 0.28 * r_vel[0], r_xy[1] + 0.28 * r_vel[1])
                    ux, uy = err_x / err_dist, err_y / err_dist
                    rem = (p_press[0] - p_stop[0]) * ux + (p_press[1] - p_stop[1]) * uy
                    if rem > 0.03:
                        vx, vy = _filter_velocity(err_x, err_y, 0.40, r_xy, wall, panel, 0.38, 0.31)
                    else:
                        vx, vy = 0.0, 0.0
                else:
                    # Pulse-and-settle fine positioning
                    state["settle_ticks"] = 0
                    if state["pulse_steps_left"] > 0:
                        pdx, pdy = state["pulse_dir"]
                        moving_into_panel = (pdx * (-n_xy[0]) + pdy * (-n_xy[1])) > 0.2
                        if d_panel_now < 0.31 and moving_into_panel:
                            vx, vy = 0.0, 0.0
                            state["pulse_steps_left"] = 0
                            state["last_pulse_end_t"] = t
                        else:
                            vx, vy = _filter_velocity(pdx, pdy, 0.40, r_xy, wall, panel, 0.36, 0.30)
                            state["pulse_steps_left"] -= 1
                            if state["pulse_steps_left"] == 0:
                                state["last_pulse_end_t"] = t
                    else:
                        vx, vy = 0.0, 0.0
                        if r_speed < 0.08 and (t - state["last_pulse_end_t"]) >= 0.45:
                            if state["pulse_start_xy"] is not None:
                                moved = math.hypot(
                                    r_xy[0] - state["pulse_start_xy"][0],
                                    r_xy[1] - state["pulse_start_xy"][1],
                                )
                                if moved < 0.02:
                                    state["extra_ticks"] = min(2, state["extra_ticks"] + 1)
                                elif moved > 0.14:
                                    state["extra_ticks"] = max(0, state["extra_ticks"] - 1)

                            if err_dist > 1e-6:
                                pdx, pdy = err_x / err_dist, err_y / err_dist
                                base_ticks = 1 if err_dist < 0.07 else (2 if err_dist < 0.14 else 3)
                                ticks = min(4, base_ticks + state["extra_ticks"])
                                state["pulse_dir"] = (pdx, pdy)
                                state["pulse_start_xy"] = r_xy
                                vx, vy = _filter_velocity(pdx, pdy, 0.40, r_xy, wall, panel, 0.36, 0.30)
                                state["pulse_steps_left"] = ticks - 1
                                if state["pulse_steps_left"] == 0:
                                    state["last_pulse_end_t"] = t

    # ======================== PHASE: POSTURE ========================
    elif phase == "POSTURE":
        vx, vy = 0.0, 0.0
        heading = yaw_face

        if d_panel_now < 0.28 or abs(lat_now) > 0.28 or d_now > 0.49:
            state["phase"] = "RETRACT"
            state["retract_t"] = t
        else:
            bz_p = btn_pos[2] - r_pos[2]
            if posture == "stand":
                if bz_p >= -0.13:
                    state["phase"] = "PRE_PRESS"
                    state["pre_press_t"] = t
                    bx_p, by_p, _ = _world_to_pelvis(btn_pos, r_pos, r_yaw)
                    state["active_hand"] = "left_hand" if by_p >= 0.0 else "right_hand"
                else:
                    posture = "squat"
                    state["posture"] = "squat"
                    state["posture_t"] = t
            elif posture == "squat":
                if t - state["posture_t"] >= 0.9:
                    if bz_p >= -0.14:
                        state["phase"] = "PRE_PRESS"
                        state["pre_press_t"] = t
                        bx_p, by_p, _ = _world_to_pelvis(btn_pos, r_pos, r_yaw)
                        state["active_hand"] = "left_hand" if by_p >= 0.0 else "right_hand"
                    else:
                        posture = "kneel"
                        state["posture"] = "kneel"
                        state["posture_t"] = t
            else:  # kneel
                if t - state["posture_t"] >= 1.0:
                    state["phase"] = "PRE_PRESS"
                    state["pre_press_t"] = t
                    bx_p, by_p, _ = _world_to_pelvis(btn_pos, r_pos, r_yaw)
                    state["active_hand"] = "left_hand" if by_p >= 0.0 else "right_hand"

    # ======================== PHASE: PRE_PRESS ========================
    elif phase == "PRE_PRESS":
        vx, vy = 0.0, 0.0
        heading = yaw_face
        hand_name = state["active_hand"]
        bx_p, by_p, bz_p = _world_to_pelvis(btn_pos, r_pos, r_yaw)

        pre_x = _clamp(min(0.22, bx_p - 0.14), 0.15, 0.28)
        tgt_hand = _clamp_hand(hand_name, pre_x, by_p, bz_p)
        if hand_name == "left_hand":
            left_hand = tgt_hand
        else:
            right_hand = tgt_hand

        cur_hp = robot[hand_name]["pelvis"]
        yz_err = math.hypot(cur_hp[1] - tgt_hand[1], cur_hp[2] - tgt_hand[2])

        if d_panel_now < 0.27 or d_now > 0.50:
            state["phase"] = "RETRACT"
            state["retract_t"] = t
        elif yz_err < 0.05 or (t - state["pre_press_t"]) >= 0.8:
            state["phase"] = "PRESS"
            state["press_t"] = t
            state["push_x"] = tgt_hand[0]
            state["off_y"] = 0.0
            state["off_z"] = 0.0
            state["max_x_t"] = None

    # ======================== PHASE: PRESS ========================
    elif phase == "PRESS":
        vx, vy = 0.0, 0.0
        heading = yaw_face
        hand_name = state["active_hand"]
        bx_p, by_p, bz_p = _world_to_pelvis(btn_pos, r_pos, r_yaw)

        hand_world = robot[hand_name]["world"]
        e_world = (
            btn_pos[0] - float(hand_world[0]),
            btn_pos[1] - float(hand_world[1]),
            btn_pos[2] - float(hand_world[2]),
        )
        ex_p, ey_p, ez_p = _vec_world_to_pelvis(e_world, r_yaw)

        # Ramp forward into the button
        max_push_x = _clamp(bx_p + 0.08, 0.20, 0.40)
        state["push_x"] = min(max_push_x, state["push_x"] + 0.03)

        reached_max = state["push_x"] >= max_push_x - 1e-4
        if reached_max and state["max_x_t"] is None:
            state["max_x_t"] = t

        hold_t = (t - state["max_x_t"]) if state["max_x_t"] is not None else 0.0

        # Small (y, z) search pattern if held at max without pressing yet
        dither_y, dither_z = 0.0, 0.0
        if hold_t < 0.6:
            state["off_y"] = _clamp(state["off_y"] + 0.16 * ey_p, -0.09, 0.09)
            state["off_z"] = _clamp(state["off_z"] + 0.16 * ez_p, -0.09, 0.09)
        else:
            pattern = (
                (0.0, 0.03),
                (0.0, -0.03),
                (0.03, 0.0),
                (-0.03, 0.0),
                (0.0, 0.055),
                (0.0, -0.055),
                (0.045, 0.03),
                (-0.045, 0.03),
            )
            idx = int((hold_t - 0.6) / 0.30) % len(pattern)
            dither_y, dither_z = pattern[idx]

        tgt_hand = _clamp_hand(
            hand_name,
            state["push_x"],
            by_p + state["off_y"] + dither_y,
            bz_p + state["off_z"] + dither_z,
        )
        if hand_name == "left_hand":
            left_hand = tgt_hand
        else:
            right_hand = tgt_hand

        # Distance from palm to button front plane along pressing direction (-normal)
        palm_short = e_world[0] * (-n_xy[0]) + e_world[1] * (-n_xy[1])

        need_closer = (
            (hold_t > 0.7 and palm_short > 0.065 and d_now > 0.32)
            or (hold_t > 2.6)
        )
        drifted_bad = d_panel_now < 0.27 or d_now > 0.50 or abs(lat_now) > 0.30

        if drifted_bad or need_closer:
            if need_closer and not drifted_bad:
                state["retry_count"] += 1
                if state["d_target"] > 0.31:
                    state["d_target"] = max(0.30, state["d_target"] - 0.05)
                else:
                    # Try the other hand if centered, or slightly adjust target
                    state["active_hand"] = "right_hand" if hand_name == "left_hand" else "left_hand"
            state["phase"] = "RETRACT"
            state["retract_t"] = t

    # ======================== PHASE: RETRACT ========================
    elif phase == "RETRACT":
        vx, vy = 0.0, 0.0
        heading = yaw_face
        left_hand = None
        right_hand = None
        posture = "stand"
        state["posture"] = "stand"

        if (t - state["retract_t"]) >= 0.6 and r_pos[2] > 0.70:
            state["phase"] = "ALIGN"
            state["align_start_t"] = t
            state["settle_ticks"] = 0
            state["pulse_steps_left"] = 0
            state["last_pulse_end_t"] = t - 0.2
            state["pulse_start_xy"] = None

    action = {
        "base_velocity": [float(vx), float(vy)],
        "heading": float(_wrap_pi(heading)),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
    }
    return action, state
