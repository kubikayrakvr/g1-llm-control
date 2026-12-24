import math


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _world_to_box2d(px, py, box):
    cx, cy = box["center"][0], box["center"][1]
    yaw = box["yaw"]
    dx = px - cx
    dy = py - cy
    c = math.cos(yaw)
    s = math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def _box2d_to_world(lx, ly, box):
    cx, cy = box["center"][0], box["center"][1]
    yaw = box["yaw"]
    c = math.cos(yaw)
    s = math.sin(yaw)
    return cx + c * lx - s * ly, cy + s * lx + c * ly


def _box2d_sdf_and_normal(px, py, box):
    lx, ly = _world_to_box2d(px, py, box)
    hx, hy = box["half_size"][0], box["half_size"][1]
    qx = abs(lx) - hx
    qy = abs(ly) - hy
    if qx > 0.0 or qy > 0.0:
        ox = qx if qx > 0.0 else 0.0
        oy = qy if qy > 0.0 else 0.0
        dist = math.hypot(ox, oy)
        if dist > 1e-9:
            nlx = (ox / dist) * (1.0 if lx >= 0.0 else -1.0)
            nly = (oy / dist) * (1.0 if ly >= 0.0 else -1.0)
        else:
            nlx, nly = 1.0, 0.0
    else:
        if qx > qy:
            dist = qx
            nlx = 1.0 if lx >= 0.0 else -1.0
            nly = 0.0
        else:
            dist = qy
            nlx = 0.0
            nly = 1.0 if ly >= 0.0 else -1.0
    yaw = box["yaw"]
    c = math.cos(yaw)
    s = math.sin(yaw)
    return dist, (c * nlx - s * nly, s * nlx + c * nly)


def _seg_intersects_aabb(x1, y1, x2, y2, hx, hy):
    dx = x2 - x1
    dy = y2 - y1
    tmin, tmax = 0.0, 1.0
    for p, d, h in ((x1, dx, hx), (y1, dy, hy)):
        if abs(d) < 1e-12:
            if p < -h or p > h:
                return False
        else:
            t1 = (-h - p) / d
            t2 = (h - p) / d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _pt_to_seg_dist(px, py, x1, y1, x2, y2):
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / l2
    t = _clamp(t, 0.0, 1.0)
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _pt_to_aabb_dist(px, py, hx, hy):
    ox = abs(px) - hx
    oy = abs(py) - hy
    return math.hypot(ox if ox > 0.0 else 0.0, oy if oy > 0.0 else 0.0)


def _seg_to_box2d_dist(p1, p2, box):
    x1, y1 = _world_to_box2d(p1[0], p1[1], box)
    x2, y2 = _world_to_box2d(p2[0], p2[1], box)
    hx, hy = box["half_size"][0], box["half_size"][1]
    if _seg_intersects_aabb(x1, y1, x2, y2, hx, hy):
        return 0.0
    d = min(_pt_to_aabb_dist(x1, y1, hx, hy), _pt_to_aabb_dist(x2, y2, hx, hy))
    for cx in (-hx, hx):
        for cy in (-hy, hy):
            dc = _pt_to_seg_dist(cx, cy, x1, y1, x2, y2)
            if dc < d:
                d = dc
    return d


def _seg_clearance(p1, p2, boxes):
    return min(_seg_to_box2d_dist(p1, p2, b) for b in boxes)


def _pt_clearance(p, boxes):
    return min(_box2d_sdf_and_normal(p[0], p[1], b)[0] for b in boxes)


def _plan_path(start, goal, boxes):
    angles = (0.0, 0.5235987756, 1.0471975512, 1.5707963268)  # 0, 30, 60, 90 deg

    for r_clear in (0.52, 0.45, 0.39, 0.33, 0.28):
        if _pt_clearance(start, boxes) < r_clear - 0.01:
            continue
        if _pt_clearance(goal, boxes) < r_clear - 0.01:
            continue
        if _seg_clearance(start, goal, boxes) >= r_clear:
            return [start, goal], r_clear

        r_v = r_clear * 1.06 + 0.01
        nodes = [start, goal]
        for box in boxes:
            hx, hy = box["half_size"][0], box["half_size"][1]
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for ang in angles:
                        lx = sx * (hx + r_v * math.cos(ang))
                        ly = sy * (hy + r_v * math.sin(ang))
                        wx, wy = _box2d_to_world(lx, ly, box)
                        if _pt_clearance((wx, wy), boxes) >= r_clear:
                            nodes.append((wx, wy))

        n = len(nodes)
        adj = [[] for _ in range(n)]
        for i in range(n):
            pi = nodes[i]
            for j in range(i + 1, n):
                pj = nodes[j]
                if _seg_clearance(pi, pj, boxes) >= r_clear:
                    w = math.hypot(pj[0] - pi[0], pj[1] - pi[1])
                    adj[i].append((j, w))
                    adj[j].append((i, w))

        # Dijkstra (O(V^2) for small V ~ 34)
        inf = 1e18
        dist = [inf] * n
        prev = [-1] * n
        vis = [False] * n
        dist[0] = 0.0

        for _ in range(n):
            u = -1
            best = inf
            for i in range(n):
                if not vis[i] and dist[i] < best:
                    best = dist[i]
                    u = i
            if u == -1 or u == 1:
                break
            vis[u] = True
            du = dist[u]
            for v, w in adj[u]:
                nd = du + w
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u

        if dist[1] < inf:
            path = []
            cur = 1
            while cur != -1:
                path.append(nodes[cur])
                cur = prev[cur]
            path.reverse()
            return path, r_clear

    # Fallback: push start slightly out of obstacle if needed, then retry
    px, py = start
    for b in boxes:
        d, (nx, ny) = _box2d_sdf_and_normal(px, py, b)
        if d < 0.34:
            shift = 0.36 - d
            px += nx * shift
            py += ny * shift
    if math.hypot(px - start[0], py - start[1]) > 0.01:
        sub_path, r_used = _plan_path((px, py), goal, boxes)
        return [start] + sub_path, r_used
    return [start, goal], 0.28


def _choose_staging_pos(btn_xy, normal, wall, panel):
    nx, ny = normal
    candidates = (0.65, 0.58, 0.52, 0.46, 0.40)
    best_p = (btn_xy[0] + 0.65 * nx, btn_xy[1] + 0.65 * ny)
    best_clear = -1e9
    for d in candidates:
        p = (btn_xy[0] + d * nx, btn_xy[1] + d * ny)
        c = min(_box2d_sdf_and_normal(p[0], p[1], wall)[0],
                _box2d_sdf_and_normal(p[0], p[1], panel)[0])
        if c >= 0.52:
            return p, d
        if c > best_clear:
            best_clear = c
            best_p = p
            best_d = d
    return best_p, best_d


def _world_to_pelvis(pt, rob_pos, rob_yaw):
    dx = pt[0] - rob_pos[0]
    dy = pt[1] - rob_pos[1]
    dz = pt[2] - rob_pos[2]
    c = math.cos(rob_yaw)
    s = math.sin(rob_yaw)
    return [c * dx + s * dy, -s * dx + c * dy, dz]


def _update_heading(state, rob_yaw, desired_yaw):
    if "cmd_heading" not in state:
        state["cmd_heading"] = rob_yaw
    err = _wrap(desired_yaw - state["cmd_heading"])
    state["cmd_heading"] += _clamp(err, -0.10, 0.10)
    return state["cmd_heading"]


def _clamp_vel(vx, vy, vmax=0.70):
    spd = math.hypot(vx, vy)
    if spd < 0.05:
        return [0.0, 0.0]
    target_spd = _clamp(spd, 0.40, vmax)
    s = target_spd / spd
    return [vx * s, vy * s]


def policy(obs, state):
    t = obs["t"]
    rob = obs["robot"]
    rob_pos = rob["pos"]
    rob_xy = (rob_pos[0], rob_pos[1])
    rob_yaw = rob["yaw"]
    vx_cur, vy_cur = rob["lin_vel"][0], rob["lin_vel"][1]
    speed_cur = math.hypot(vx_cur, vy_cur)

    btn = obs["button"]
    btn_pos = btn["pos"]
    btn_xy = (btn_pos[0], btn_pos[1])
    panel = obs["panel"]
    wall = obs["wall"]
    boxes = (wall, panel)

    # Button outward normal (2D unit vector)
    nx, ny = btn["normal"][0], btn["normal"][1]
    n_len = math.hypot(nx, ny)
    if n_len < 1e-6:
        nx = btn_pos[0] - panel["center"][0]
        ny = btn_pos[1] - panel["center"][1]
        n_len = math.hypot(nx, ny) + 1e-9
    nx /= n_len
    ny /= n_len
    normal = (nx, ny)

    face_yaw = math.atan2(-ny, -nx)
    # Robot's left unit vector when facing button (-normal)
    yp_x, yp_y = ny, -nx

    # Initialize episode state
    if not state:
        staging_pos, d_stage = _choose_staging_pos(btn_xy, normal, wall, panel)
        path, r_used = _plan_path(rob_xy, staging_pos, boxes)
        stand_z = rob_pos[2]
        is_low_btn = (btn_pos[2] - stand_z) < -0.13
        state.update({
            "phase": "NAVIGATE",
            "phase_t0": t,
            "staging_pos": staging_pos,
            "d_stage": d_stage,
            "path": path,
            "r_used": r_used,
            "wp_idx": 1,
            "last_prog_t": t,
            "last_prog_xy": rob_xy,
            "posture": "stand",
            "preferred_posture": "stand",
            "stand_z": stand_z,
            "d_target": 0.40 if is_low_btn else 0.36,
            "approach_sub": "SETTLE",
            "approach_sub_t0": t,
            "approach_steps": 0,
            "approach_pulse_steps": 2,
            "approach_pulses": 0,
            "approach_move_start_xy": rob_xy,
            "approach_move_dir": (-nx, -ny),
            "posture_t0": t,
            "prev_z": rob_pos[2],
            "press_hand": None,
            "press_sub": "PRE",
            "press_sub_t0": t,
            "press_depth": -0.10,
            "press_iy": 0.0,
            "press_iz": 0.0,
            "press_attempts": 0,
            "after_retract": None,
            "cmd_heading": rob_yaw,
        })

    # Already succeeded: hold still
    if btn["pressed"]:
        prev = obs["prev_action"] or {}
        return {
            "base_velocity": [0.0, 0.0],
            "heading": float(state["cmd_heading"]),
            "left_hand": prev.get("left_hand", None),
            "right_hand": prev.get("right_hand", None),
            "posture": state["posture"],
        }, state

    phase = state["phase"]
    base_vel = [0.0, 0.0]
    desired_yaw = face_yaw
    left_hand = None
    right_hand = None
    posture = state["posture"]

    # Current button-frame coordinates of robot
    rx_b = rob_xy[0] - btn_xy[0]
    ry_b = rob_xy[1] - btn_xy[1]
    d_curr = rx_b * nx + ry_b * ny
    lat_curr = rx_b * yp_x + ry_b * yp_y

    d_panel, panel_n = _box2d_sdf_and_normal(rob_xy[0], rob_xy[1], panel)
    d_wall, wall_n = _box2d_sdf_and_normal(rob_xy[0], rob_xy[1], wall)

    # ------------------------------------------------------------------
    # PHASE 1: NAVIGATE to staging_pos around wall & panel
    # ------------------------------------------------------------------
    if phase == "NAVIGATE":
        posture = "stand"
        staging_pos = state["staging_pos"]
        pred_xy = (rob_xy[0] + 0.25 * vx_cur, rob_xy[1] + 0.25 * vy_cur)
        dist_goal = math.hypot(staging_pos[0] - rob_xy[0], staging_pos[1] - rob_xy[1])
        dist_pred = math.hypot(staging_pos[0] - pred_xy[0], staging_pos[1] - pred_xy[1])
        stop_rad = min(0.22, 0.40 * state["d_stage"])

        if dist_goal < stop_rad or dist_pred < stop_rad * 0.75:
            state["phase"] = "ALIGN_STAGE"
            state["phase_t0"] = t
            base_vel = [0.0, 0.0]
            desired_yaw = face_yaw
        else:
            # Progress check -> replan if stuck
            if t - state["last_prog_t"] > 2.0:
                moved = math.hypot(rob_xy[0] - state["last_prog_xy"][0],
                                   rob_xy[1] - state["last_prog_xy"][1])
                state["last_prog_t"] = t
                state["last_prog_xy"] = rob_xy
                if moved < 0.15:
                    path, r_used = _plan_path(rob_xy, staging_pos, boxes)
                    state["path"] = path
                    state["r_used"] = r_used
                    state["wp_idx"] = 1

            path = state["path"]
            r_used = state["r_used"]
            wp_idx = state["wp_idx"]

            # Advance waypoint index if close
            while wp_idx < len(path) - 1:
                wx, wy = path[wp_idx]
                if math.hypot(wx - rob_xy[0], wy - rob_xy[1]) < 0.28:
                    wp_idx += 1
                else:
                    break

            # Line-of-sight shortcut to farthest safely visible waypoint
            r_los = max(0.32, r_used - 0.03)
            target_wp = path[wp_idx]
            for j in range(len(path) - 1, wp_idx - 1, -1):
                if _seg_clearance(rob_xy, path[j], boxes) >= r_los:
                    target_wp = path[j]
                    wp_idx = j
                    break
            state["wp_idx"] = wp_idx

            dx = target_wp[0] - rob_xy[0]
            dy = target_wp[1] - rob_xy[1]
            d_wp = math.hypot(dx, dy) + 1e-9
            ux, uy = dx / d_wp, dy / d_wp

            # Choose walking speed
            if dist_goal > 1.5:
                spd = 0.65
            elif dist_goal > 0.75:
                spd = 0.50
            else:
                spd = 0.40

            # Heading: face travel direction while far, turn to face button as we near staging
            if dist_goal > 1.0:
                travel_yaw = math.atan2(uy, ux)
                desired_yaw = travel_yaw
                if abs(_wrap(travel_yaw - rob_yaw)) > 1.1:
                    spd = min(spd, 0.45)
            else:
                desired_yaw = face_yaw

            vx_cmd = ux * spd
            vy_cmd = uy * spd

            # Real-time obstacle repulsion shield
            r_shield = _clamp(r_used - 0.04, 0.32, 0.45)
            for d_obs, (onx, ony) in ((d_wall, wall_n), (d_panel, panel_n)):
                if d_obs < r_shield:
                    vn = vx_cmd * onx + vy_cmd * ony
                    if vn < 0.0:
                        vx_cmd -= vn * onx
                        vy_cmd -= vn * ony
                    push = _clamp(0.55 * (r_shield - d_obs) / 0.12, 0.0, 0.60)
                    vx_cmd += push * onx
                    vy_cmd += push * ony

            base_vel = _clamp_vel(vx_cmd, vy_cmd, vmax=0.68)

    # ------------------------------------------------------------------
    # PHASE 2: ALIGN_STAGE (stop and face button safely)
    # ------------------------------------------------------------------
    elif phase == "ALIGN_STAGE":
        posture = "stand"
        base_vel = [0.0, 0.0]
        desired_yaw = face_yaw
        yaw_err = abs(_wrap(rob_yaw - face_yaw))

        # Safety back-off if somehow too close to panel or wall while aligning
        if d_panel < 0.28:
            base_vel = _clamp_vel(0.40 * panel_n[0], 0.40 * panel_n[1], 0.45)
        elif d_wall < 0.30:
            base_vel = _clamp_vel(0.40 * wall_n[0], 0.40 * wall_n[1], 0.45)
        elif (yaw_err < 0.09 and speed_cur < 0.06) or (t - state["phase_t0"] > 4.5 and speed_cur < 0.08):
            state["stand_z"] = rob_pos[2]
            is_low_btn = (btn_pos[2] - rob_pos[2]) < -0.13
            state["d_target"] = 0.40 if is_low_btn else 0.36
            state["phase"] = "APPROACH"
            state["phase_t0"] = t
            state["approach_sub"] = "SETTLE"
            state["approach_sub_t0"] = t
            state["approach_pulses"] = 0
            state["approach_pulse_steps"] = 2

    # ------------------------------------------------------------------
    # PHASE 3: APPROACH (precise positioning at d_target in front of button)
    # ------------------------------------------------------------------
    elif phase == "APPROACH":
        posture = "stand"
        desired_yaw = face_yaw
        d_target = state["d_target"]
        d_err = d_curr - d_target
        lat_tol = 0.16
        yaw_err = abs(_wrap(rob_yaw - face_yaw))

        # Immediate collision protection
        if d_panel < 0.25:
            base_vel = _clamp_vel(0.40 * panel_n[0], 0.40 * panel_n[1], 0.45)
            state["approach_sub"] = "SETTLE"
            state["approach_sub_t0"] = t
        elif d_wall < 0.29:
            base_vel = _clamp_vel(0.40 * wall_n[0], 0.40 * wall_n[1], 0.45)
            state["approach_sub"] = "SETTLE"
            state["approach_sub_t0"] = t
        elif state["approach_sub"] == "SETTLE":
            base_vel = [0.0, 0.0]
            settled = (speed_cur < 0.055 and (t - state["approach_sub_t0"] >= 0.25)) or (
                t - state["approach_sub_t0"] >= 1.2
            )
            if settled:
                good_d = (-0.045 <= d_err <= 0.035)
                good_lat = (abs(lat_curr) <= lat_tol)
                relaxed_ok = (
                    state["approach_pulses"] >= 7
                    and 0.27 <= d_curr <= 0.43
                    and abs(lat_curr) <= 0.26
                )
                if ((good_d and good_lat) or relaxed_ok) and d_panel >= 0.26 and yaw_err < 0.14:
                    state["phase"] = "POSTURE_ADJUST"
                    state["phase_t0"] = t
                    state["posture_t0"] = t
                    state["prev_z"] = rob_pos[2]
                    state["d_before_posture"] = d_curr
                elif yaw_err >= 0.14:
                    # Wait to finish facing button before stepping
                    pass
                else:
                    # Check if previous pulse actually moved the robot
                    if state["approach_pulses"] > 0:
                        moved = math.hypot(
                            rob_xy[0] - state["approach_move_start_xy"][0],
                            rob_xy[1] - state["approach_move_start_xy"][1],
                        )
                    else:
                        moved = 1.0

                    lat_goal = 0.0 if abs(lat_curr) > 0.13 else lat_curr
                    tx = btn_xy[0] + d_target * nx + lat_goal * yp_x
                    ty = btn_xy[1] + d_target * ny + lat_goal * yp_y
                    ex = tx - rob_xy[0]
                    ey = ty - rob_xy[1]
                    emag = math.hypot(ex, ey) + 1e-9

                    if moved < 0.018:
                        p_steps = min(state["approach_pulse_steps"] + 1, 5)
                    elif emag < 0.07:
                        p_steps = 1
                    elif emag < 0.14:
                        p_steps = 2
                    else:
                        p_steps = 99

                    state["approach_pulse_steps"] = p_steps
                    state["approach_steps"] = 0
                    state["approach_move_start_xy"] = rob_xy
                    state["approach_move_dir"] = (ex / emag, ey / emag)
                    state["approach_target_xy"] = (tx, ty)
                    state["approach_pulses"] += 1
                    state["approach_sub"] = "MOVE"
                    state["approach_sub_t0"] = t
                    base_vel = _clamp_vel(0.40 * ex / emag, 0.40 * ey / emag, 0.42)
        else:
            # MOVE sub-state
            state["approach_steps"] += 1
            tx, ty = state["approach_target_xy"]
            mdx, mdy = state["approach_move_dir"]
            pred_x = rob_xy[0] + 0.24 * vx_cur
            pred_y = rob_xy[1] + 0.24 * vy_cur
            rem_x = tx - pred_x
            rem_y = ty - pred_y
            rem_along = rem_x * mdx + rem_y * mdy

            d_panel_pred, _ = _box2d_sdf_and_normal(pred_x, pred_y, panel)
            d_wall_pred, _ = _box2d_sdf_and_normal(pred_x, pred_y, wall)
            closing_panel = (mdx * panel_n[0] + mdy * panel_n[1]) < -0.1
            closing_wall = (mdx * wall_n[0] + mdy * wall_n[1]) < -0.1

            should_stop = (
                state["approach_steps"] >= state["approach_pulse_steps"]
                or rem_along <= 0.0
                or (closing_panel and d_panel_pred < 0.27)
                or (closing_wall and d_wall_pred < 0.31)
                or state["approach_steps"] > 25
            )
            if should_stop:
                state["approach_sub"] = "SETTLE"
                state["approach_sub_t0"] = t
                base_vel = [0.0, 0.0]
            else:
                rmag = math.hypot(rem_x, rem_y) + 1e-9
                base_vel = _clamp_vel(0.40 * rem_x / rmag, 0.40 * rem_y / rmag, 0.42)

    # ------------------------------------------------------------------
    # PHASE 4: STAND_UP (return to stand before walking again)
    # ------------------------------------------------------------------
    elif phase == "STAND_UP":
        posture = "stand"
        state["posture"] = "stand"
        base_vel = [0.0, 0.0]
        desired_yaw = face_yaw
        dz = abs(rob_pos[2] - state["prev_z"])
        state["prev_z"] = rob_pos[2]
        dt_p = t - state["phase_t0"]
        if (rob_pos[2] > state["stand_z"] - 0.06 and dz < 0.015 and dt_p >= 0.6) or dt_p >= 2.0:
            state["phase"] = "APPROACH"
            state["phase_t0"] = t
            state["approach_sub"] = "SETTLE"
            state["approach_sub_t0"] = t
            state["approach_pulses"] = 0

    # ------------------------------------------------------------------
    # PHASE 5: POSTURE_ADJUST (stand / squat / kneel to match button z)
    # ------------------------------------------------------------------
    elif phase == "POSTURE_ADJUST":
        base_vel = [0.0, 0.0]
        desired_yaw = face_yaw
        dz = abs(rob_pos[2] - state["prev_z"])
        state["prev_z"] = rob_pos[2]
        dt_p = t - state["posture_t0"]
        z_diff = btn_pos[2] - rob_pos[2]

        # If we already know a preferred posture from a previous attempt, go straight there
        pref = state["preferred_posture"]
        if state["posture"] != pref and dt_p < 0.05:
            state["posture"] = pref
            posture = pref
            state["posture_t0"] = t
        else:
            posture = state["posture"]
            settled = (dt_p >= 0.7 and dz < 0.012 and speed_cur < 0.06) or (dt_p >= 2.0)
            if state["posture"] == "stand" and z_diff >= -0.12 and z_diff <= 0.26:
                settled = speed_cur < 0.06 or dt_p >= 0.5

            if settled:
                if z_diff < -0.13 and posture == "stand":
                    state["posture"] = "squat"
                    state["preferred_posture"] = "squat"
                    posture = "squat"
                    state["posture_t0"] = t
                elif z_diff < -0.13 and posture == "squat":
                    state["posture"] = "kneel"
                    state["preferred_posture"] = "kneel"
                    posture = "kneel"
                    state["posture_t0"] = t
                elif z_diff > 0.26 and posture == "kneel":
                    state["posture"] = "squat"
                    state["preferred_posture"] = "squat"
                    posture = "squat"
                    state["posture_t0"] = t
                elif z_diff > 0.26 and posture == "squat":
                    state["posture"] = "stand"
                    state["preferred_posture"] = "stand"
                    posture = "stand"
                    state["posture_t0"] = t
                else:
                    # Check if squatting/kneeling shifted pelvis out of horizontal reach
                    btn_p = _world_to_pelvis(btn_pos, rob_pos, rob_yaw)
                    if btn_p[0] > 0.43 and state["press_attempts"] < 4:
                        shift = btn_p[0] - state.get("d_before_posture", d_curr)
                        state["d_target"] = _clamp(state["d_target"] - max(0.05, shift), 0.28, 0.44)
                        state["phase"] = "STAND_UP" if posture != "stand" else "APPROACH"
                        state["phase_t0"] = t
                    else:
                        # Ready to reach and press!
                        if state["press_hand"] is None:
                            state["press_hand"] = "left_hand" if btn_p[1] >= 0.0 else "right_hand"
                        state["phase"] = "REACH_PRESS"
                        state["phase_t0"] = t
                        state["press_sub"] = "PRE"
                        state["press_sub_t0"] = t
                        state["press_depth"] = -0.10
                        state["press_iy"] = 0.0
                        state["press_iz"] = 0.0

    # ------------------------------------------------------------------
    # PHASE 6: REACH_PRESS (closed-loop hand servoing & press)
    # ------------------------------------------------------------------
    elif phase == "REACH_PRESS":
        base_vel = [0.0, 0.0]
        desired_yaw = face_yaw
        posture = state["posture"]
        hand_key = state["press_hand"]
        y_min, y_max = (-0.05, 0.35) if hand_key == "left_hand" else (-0.35, 0.05)

        btn_p = _world_to_pelvis(btn_pos, rob_pos, rob_yaw)
        hp = rob[hand_key]["pelvis"]
        dt_sub = t - state["press_sub_t0"]

        if state["press_sub"] == "RETRACT":
            left_hand = None
            right_hand = None
            if dt_sub >= 0.45:
                nxt = state["after_retract"]
                if nxt == "POSTURE":
                    state["phase"] = "POSTURE_ADJUST"
                    state["posture_t0"] = t
                    state["prev_z"] = rob_pos[2]
                elif nxt == "MOVE":
                    if posture != "stand":
                        state["phase"] = "STAND_UP"
                    else:
                        state["phase"] = "APPROACH"
                        state["approach_sub"] = "SETTLE"
                        state["approach_sub_t0"] = t
                        state["approach_pulses"] = 0
                    state["phase_t0"] = t
                else:
                    state["press_sub"] = "PRE"
                    state["press_sub_t0"] = t
                    state["press_depth"] = -0.10
                    state["press_iy"] = 0.0
                    state["press_iz"] = 0.0
        else:
            z_wiggle = 0.0
            if state["press_sub"] == "PRE":
                state["press_depth"] = -0.10
                yz_err = math.hypot(hp[1] - btn_p[1], hp[2] - btn_p[2])
                if (yz_err < 0.04 and dt_sub >= 0.4) or dt_sub >= 1.2:
                    state["press_sub"] = "PUSH"
                    state["press_sub_t0"] = t
                    state["press_depth"] = -0.08
            elif state["press_sub"] == "PUSH":
                max_depth = min(0.08, max(0.04, 0.40 - btn_p[0] + 0.02))
                state["press_depth"] = min(max_depth, state["press_depth"] + 0.025)
                if dt_sub > 1.3 and dt_sub <= 1.8:
                    z_wiggle = 0.025
                elif dt_sub > 1.8 and dt_sub <= 2.3:
                    z_wiggle = -0.025

                if dt_sub >= 2.6:
                    # Diagnose why press did not trigger yet
                    hw = rob[hand_key]["world"]
                    dxw = hw[0] - btn_pos[0]
                    dyw = hw[1] - btn_pos[1]
                    dzw = hw[2] - btn_pos[2]
                    err_n = dxw * nx + dyw * ny
                    err_lat = dxw * yp_x + dyw * yp_y

                    state["press_attempts"] += 1
                    state["press_sub"] = "RETRACT"
                    state["press_sub_t0"] = t

                    if dzw > 0.045 and posture != "kneel":
                        nxt_post = "squat" if posture == "stand" else "kneel"
                        state["posture"] = nxt_post
                        state["preferred_posture"] = nxt_post
                        state["after_retract"] = "POSTURE"
                    elif dzw < -0.045 and posture != "stand":
                        nxt_post = "squat" if posture == "kneel" else "stand"
                        state["posture"] = nxt_post
                        state["preferred_posture"] = nxt_post
                        state["after_retract"] = "POSTURE"
                    elif err_n > 0.005 or d_curr > 0.34:
                        step_in = _clamp(err_n + 0.045, 0.04, 0.12)
                        state["d_target"] = _clamp(d_curr - step_in, 0.27, 0.42)
                        state["after_retract"] = "MOVE"
                    elif abs(err_lat) > 0.06:
                        state["after_retract"] = "MOVE"
                    else:
                        if abs(btn_p[1]) < 0.09:
                            state["press_hand"] = "right_hand" if hand_key == "left_hand" else "left_hand"
                        state["d_target"] = _clamp(d_curr - 0.035, 0.27, 0.42)
                        state["after_retract"] = "MOVE"

            if state["press_sub"] != "RETRACT":
                depth = state["press_depth"]
                tgt_w = [
                    btn_pos[0] - depth * nx,
                    btn_pos[1] - depth * ny,
                    btn_pos[2] + z_wiggle,
                ]
                tgt_p = _world_to_pelvis(tgt_w, rob_pos, rob_yaw)

                # Closed-loop integral correction for gravity droop & lateral offset
                if dt_sub >= 0.2:
                    ey = tgt_p[1] - hp[1]
                    ez = tgt_p[2] - hp[2]
                    state["press_iy"] = _clamp(state["press_iy"] + 0.18 * ey, -0.07, 0.07)
                    state["press_iz"] = _clamp(state["press_iz"] + 0.18 * ez, -0.07, 0.07)

                cmd_hand = [
                    float(_clamp(tgt_p[0], 0.15, 0.40)),
                    float(_clamp(tgt_p[1] + state["press_iy"], y_min, y_max)),
                    float(_clamp(tgt_p[2] + state["press_iz"], -0.15, 0.28)),
                ]
                if hand_key == "left_hand":
                    left_hand = cmd_hand
                    right_hand = None
                else:
                    left_hand = None
                    right_hand = cmd_hand

    cmd_heading = _update_heading(state, rob_yaw, desired_yaw)

    action = {
        "base_velocity": [float(base_vel[0]), float(base_vel[1])],
        "heading": float(cmd_heading),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
    }
    return action, state
