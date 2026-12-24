import math


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(val, lo, hi):
    return lo if val < lo else (hi if val > hi else val)


def _world_to_box(p, box):
    cx, cy = box["center"][0], box["center"][1]
    yaw = box["yaw"]
    dx, dy = p[0] - cx, p[1] - cy
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * dx + s * dy, -s * dx + c * dy)


def _box_to_world(lp, box):
    cx, cy = box["center"][0], box["center"][1]
    yaw = box["yaw"]
    c, s = math.cos(yaw), math.sin(yaw)
    return (cx + c * lp[0] - s * lp[1], cy + s * lp[0] + c * lp[1])


def _dist_point_aabb(lx, ly, hx, hy):
    dx = max(abs(lx) - hx, 0.0)
    dy = max(abs(ly) - hy, 0.0)
    return math.hypot(dx, dy)


def _dist_point_segment(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * vx + (py - ay) * vy) / l2
    t = _clamp(t, 0.0, 1.0)
    qx, qy = ax + t * vx, ay + t * vy
    return math.hypot(px - qx, py - qy)


def _dist_and_normal_point_obb(p, box):
    lx, ly = _world_to_box(p, box)
    hx, hy = box["half_size"][0], box["half_size"][1]
    qx = _clamp(lx, -hx, hx)
    qy = _clamp(ly, -hy, hy)
    rx, ry = lx - qx, ly - qy
    dist = math.hypot(rx, ry)
    yaw = box["yaw"]
    c, s = math.cos(yaw), math.sin(yaw)
    if dist > 1e-9:
        ux, uy = rx / dist, ry / dist
    else:
        dx_face = hx - abs(lx)
        dy_face = hy - abs(ly)
        if dx_face < dy_face:
            ux, uy = (1.0 if lx >= 0.0 else -1.0), 0.0
        else:
            ux, uy = 0.0, (1.0 if ly >= 0.0 else -1.0)
        dist = 0.0
    wx = c * ux - s * uy
    wy = s * ux + c * uy
    return dist, (wx, wy)


def _dist_segment_obb(a, b, box):
    ax, ay = _world_to_box(a, box)
    bx, by = _world_to_box(b, box)
    hx, hy = box["half_size"][0], box["half_size"][1]

    t0, t1 = 0.0, 1.0
    dx, dy = bx - ax, by - ay
    hit = True
    for p0, dp, h in ((ax, dx, hx), (ay, dy, hy)):
        if abs(dp) < 1e-12:
            if p0 < -h or p0 > h:
                hit = False
                break
        else:
            inv = 1.0 / dp
            ta = (-h - p0) * inv
            tb = (h - p0) * inv
            if ta > tb:
                ta, tb = tb, ta
            if ta > t0:
                t0 = ta
            if tb < t1:
                t1 = tb
            if t0 > t1:
                hit = False
                break
    if hit:
        return 0.0

    best = min(
        _dist_point_aabb(ax, ay, hx, hy),
        _dist_point_aabb(bx, by, hx, hy),
    )
    for cx, cy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        d = _dist_point_segment(cx, cy, ax, ay, bx, by)
        if d < best:
            best = d
    return best


def _world_to_pelvis(w, pos, yaw):
    dx = w[0] - pos[0]
    dy = w[1] - pos[1]
    dz = w[2] - pos[2]
    c, s = math.cos(yaw), math.sin(yaw)
    return [c * dx + s * dy, -s * dx + c * dy, dz]


def _vec_world_to_pelvis(v, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]]


def _choose_stage_point(btn_xy, normal, left_vec, wall, panel):
    best_pt = (btn_xy[0] + 0.75 * normal[0], btn_xy[1] + 0.75 * normal[1])
    best_score = -1e9
    for d in (0.75, 0.80, 0.70, 0.85, 0.65, 0.90, 0.60, 0.55, 0.50, 0.45):
        for lat in (0.0, 0.15, -0.15, 0.30, -0.30):
            px = btn_xy[0] + d * normal[0] + lat * left_vec[0]
            py = btn_xy[1] + d * normal[1] + lat * left_vec[1]
            dw, _ = _dist_and_normal_point_obb((px, py), wall)
            dp, _ = _dist_and_normal_point_obb((px, py), panel)
            clr = min(dw, dp)
            score = min(clr, 0.65) - 0.08 * abs(d - 0.75) - 0.15 * abs(lat)
            if clr < 0.35:
                score -= 2.0 * (0.35 - clr)
            if score > best_score:
                best_score = score
                best_pt = (px, py)
    return best_pt


def _plan_path(start, goal, wall, panel):
    obstacles = (wall, panel)
    dw_s, nw_s = _dist_and_normal_point_obb(start, wall)
    dp_s, np_s = _dist_and_normal_point_obb(start, panel)
    dw_g, _ = _dist_and_normal_point_obb(goal, wall)
    dp_g, _ = _dist_and_normal_point_obb(goal, panel)

    c45 = 0.7071067811865476
    corner_dirs = ((1.0, 0.0), (c45, c45), (0.0, 1.0))

    for r_nav in (0.56, 0.48, 0.40, 0.33, 0.27):
        r_wp = max(r_nav * 1.12, r_nav + 0.07)
        nodes = [start, goal]

        # Push-out helper nodes if start is currently tight to an obstacle
        if dw_s < r_nav:
            push = r_wp - dw_s + 0.05
            nodes.append((start[0] + push * nw_s[0], start[1] + push * nw_s[1]))
        if dp_s < r_nav:
            push = r_wp - dp_s + 0.05
            nodes.append((start[0] + push * np_s[0], start[1] + push * np_s[1]))

        for box in obstacles:
            hx, hy = box["half_size"][0], box["half_size"][1]
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for ox, oy in corner_dirs:
                        lx = sx * (hx + r_wp * ox)
                        ly = sy * (hy + r_wp * oy)
                        wp = _box_to_world((lx, ly), box)
                        d0, _ = _dist_and_normal_point_obb(wp, wall)
                        d1, _ = _dist_and_normal_point_obb(wp, panel)
                        if d0 >= r_nav and d1 >= r_nav:
                            nodes.append(wp)

        n = len(nodes)
        adj = [[] for _ in range(n)]
        r_start_w = min(r_nav, max(0.22, dw_s - 0.02))
        r_start_p = min(r_nav, max(0.22, dp_s - 0.02))
        r_goal_w = min(r_nav, max(0.22, dw_g - 0.02))
        r_goal_p = min(r_nav, max(0.22, dp_g - 0.02))

        for i in range(n):
            ai = nodes[i]
            for j in range(i + 1, n):
                aj = nodes[j]
                rw = r_nav
                rp = r_nav
                if i == 0:
                    rw = min(rw, r_start_w)
                    rp = min(rp, r_start_p)
                if i == 1 or j == 1:
                    rw = min(rw, r_goal_w)
                    rp = min(rp, r_goal_p)
                if _dist_segment_obb(ai, aj, wall) >= rw and _dist_segment_obb(ai, aj, panel) >= rp:
                    dist_ij = math.hypot(aj[0] - ai[0], aj[1] - ai[1])
                    adj[i].append((j, dist_ij))
                    adj[j].append((i, dist_ij))

        # Simple O(V^2) Dijkstra (n <= 30)
        INF = 1e18
        dist = [INF] * n
        prev = [-1] * n
        used = [False] * n
        dist[0] = 0.0
        for _ in range(n):
            u = -1
            best_d = INF
            for i in range(n):
                if not used[i] and dist[i] < best_d:
                    best_d = dist[i]
                    u = i
            if u == -1 or u == 1:
                break
            used[u] = True
            for v, w in adj[u]:
                nd = best_d + w
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u

        if dist[1] < INF:
            path = []
            cur = 1
            while cur != -1:
                path.append(nodes[cur])
                cur = prev[cur]
            path.reverse()
            return path, r_nav

    return [start, goal], 0.30


def _apply_safety_shield(vel, pos_xy, lin_vel, wall, panel, d_wall_safe, d_wall_crit, d_panel_safe, d_panel_crit):
    vx, vy = vel[0], vel[1]
    pred_xy = (pos_xy[0] + 0.22 * lin_vel[0], pos_xy[1] + 0.22 * lin_vel[1])
    modified = False

    for box, d_safe, d_crit in (
        (wall, d_wall_safe, d_wall_crit),
        (panel, d_panel_safe, d_panel_crit),
    ):
        d_now, n_now = _dist_and_normal_point_obb(pos_xy, box)
        d_pred, n_pred = _dist_and_normal_point_obb(pred_xy, box)
        if d_now <= d_pred:
            d, n = d_now, n_now
        else:
            d, n = d_pred, n_pred

        if d < d_safe:
            vn = vx * n[0] + vy * n[1]
            if d < d_crit:
                min_out = 0.42
                if vn < min_out:
                    vx += (min_out - vn) * n[0]
                    vy += (min_out - vn) * n[1]
                    modified = True
            else:
                # Smoothly prevent inward motion and gently push away
                alpha = (d_safe - d) / max(d_safe - d_crit, 1e-6)
                min_out = 0.15 * alpha
                if vn < min_out:
                    vx += (min_out - vn) * n[0]
                    vy += (min_out - vn) * n[1]
                    modified = True

    speed = math.hypot(vx, vy)
    if modified:
        if speed < 0.05:
            return [0.0, 0.0]
        target_speed = _clamp(speed, 0.40, 0.72)
        return [vx * target_speed / speed, vy * target_speed / speed]
    return [vx, vy]


def _clamp_hand(cmd, is_left):
    x = _clamp(cmd[0], 0.15, 0.40)
    y = _clamp(cmd[1], -0.05, 0.35) if is_left else _clamp(cmd[1], -0.35, 0.05)
    z = _clamp(cmd[2], -0.15, 0.28)
    return [float(x), float(y), float(z)]


def policy(obs, state):
    t = obs["t"]
    robot = obs["robot"]
    pos = robot["pos"]
    pos_xy = (pos[0], pos[1])
    yaw = robot["yaw"]
    lin_vel = robot["lin_vel"]
    speed = math.hypot(lin_vel[0], lin_vel[1])

    btn = obs["button"]
    btn_pos = btn["pos"]
    btn_xy = (btn_pos[0], btn_pos[1])
    nx_raw, ny_raw = btn["normal"][0], btn["normal"][1]
    n_norm = math.hypot(nx_raw, ny_raw)
    if n_norm < 1e-9:
        nx, ny = 1.0, 0.0
    else:
        nx, ny = nx_raw / n_norm, ny_raw / n_norm
    normal = (nx, ny)
    # Robot +x when facing panel is -normal; robot +y (left) is (ny, -nx)
    left_vec = (ny, -nx)
    panel_face_yaw = math.atan2(-ny, -nx)

    panel = obs["panel"]
    wall = obs["wall"]

    # Initialize episode state
    if not state:
        # Compute button protrusion relative to panel front face along normal
        hx, hy = panel["half_size"][0], panel["half_size"][1]
        max_proj = -1e9
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                cx, cy = _box_to_world((sx * hx, sy * hy), panel)
                proj = (cx - btn_xy[0]) * nx + (cy - btn_xy[1]) * ny
                if proj > max_proj:
                    max_proj = proj
        # button_protrusion > 0 means button sticks out ahead of panel
        btn_protrusion = -max_proj

        stage_xy = _choose_stage_point(btn_xy, normal, left_vec, wall, panel)
        path, r_nav = _plan_path(pos_xy, stage_xy, wall, panel)

        state["phase"] = "NAVIGATE"
        state["phase_t"] = t
        state["btn_protrusion"] = btn_protrusion
        state["stage_xy"] = stage_xy
        state["path"] = path
        state["wp_idx"] = 1 if len(path) > 1 else 0
        state["r_nav"] = r_nav
        state["last_prog_t"] = t
        state["last_prog_dist"] = math.hypot(stage_xy[0] - pos_xy[0], stage_xy[1] - pos_xy[1])

        state["posture"] = "stand"
        state["posture_t"] = t
        state["prev_z"] = pos[2]
        state["z_stable_t"] = t

        state["pulse_until"] = -1.0
        state["pulse_vel"] = [0.0, 0.0]
        state["pulse_dir"] = 0
        state["settle_until"] = -1.0
        state["settle_min_t"] = -1.0
        state["in_box_since"] = -1.0

        state["tighten_count"] = 0
        state["force_hand"] = None
        state["active_hand"] = None
        state["int_yz"] = [0.0, 0.0]

    # If button already pressed, hold still
    if btn["pressed"]:
        prev = obs.get("prev_action") or {}
        return {
            "base_velocity": [0.0, 0.0],
            "heading": float(prev.get("heading", panel_face_yaw)),
            "left_hand": prev.get("left_hand", None),
            "right_hand": prev.get("right_hand", None),
            "posture": state["posture"],
        }, state

    # Track pelvis height stability
    if abs(pos[2] - state["prev_z"]) > 0.015:
        state["z_stable_t"] = t
    state["prev_z"] = pos[2]

    # Geometry relative to button and panel
    d_button = (pos_xy[0] - btn_xy[0]) * nx + (pos_xy[1] - btn_xy[1]) * ny
    # lat_err > 0 means robot is to the LEFT of the button (when facing panel)
    lat_err = (pos_xy[0] - btn_xy[0]) * left_vec[0] + (pos_xy[1] - btn_xy[1]) * left_vec[1]
    v_toward = -(lin_vel[0] * nx + lin_vel[1] * ny)
    v_lat = lin_vel[0] * left_vec[0] + lin_vel[1] * left_vec[1]
    d_panel, _ = _dist_and_normal_point_obb(pos_xy, panel)
    d_wall, n_wall = _dist_and_normal_point_obb(pos_xy, wall)
    yaw_err = _wrap_angle(panel_face_yaw - yaw)

    # Target distance window (slightly more clearance if button is low and requires squat/kneel)
    btn_protrusion = state["btn_protrusion"]
    tighten = 0.03 * state["tighten_count"]
    low_btn_extra = 0.015 if btn_pos[2] < 0.65 else 0.0
    d_panel_min = max(0.29, 0.33 - tighten)
    d_btn_min = max(0.29, max(0.32 - tighten, d_panel_min - max(0.0, btn_protrusion)))
    d_btn_max = max(d_btn_min + 0.06, 0.385 + low_btn_extra - tighten)
    d_btn_target = 0.5 * (d_btn_min + d_btn_max)

    base_vel = [0.0, 0.0]
    cmd_heading = panel_face_yaw
    left_hand = None
    right_hand = None
    posture = state["posture"]

    def _enter_phase(new_phase):
        state["phase"] = new_phase
        state["phase_t"] = t
        state["pulse_until"] = -1.0
        state["settle_until"] = -1.0
        state["in_box_since"] = -1.0

    # ==================== PHASE: NAVIGATE ====================
    if state["phase"] == "NAVIGATE":
        posture = "stand"
        state["posture"] = "stand"
        stage_xy = state["stage_xy"]
        dist_to_stage = math.hypot(stage_xy[0] - pos_xy[0], stage_xy[1] - pos_xy[1])
        pred_xy = (pos_xy[0] + 0.25 * lin_vel[0], pos_xy[1] + 0.25 * lin_vel[1])
        pred_dist_stage = math.hypot(stage_xy[0] - pred_xy[0], stage_xy[1] - pred_xy[1])

        # Check if we arrived at staging point (or already cleanly in front of panel)
        clear_to_btn = (
            _dist_segment_obb(pos_xy, (btn_xy[0] + d_btn_target * nx, btn_xy[1] + d_btn_target * ny), wall) >= 0.42
            and d_button > 0.30
            and d_button < 0.90
            and abs(lat_err) < 0.32
        )
        if dist_to_stage < 0.22 or pred_dist_stage < 0.16 or (clear_to_btn and d_panel >= 0.35):
            _enter_phase("ALIGN_AND_APPROACH")
            state["settle_until"] = t + 0.35
            state["settle_min_t"] = t + 0.15
        else:
            path = state["path"]
            r_vis = state["r_nav"]

            # Replan if stuck or path blocked
            if dist_to_stage < state["last_prog_dist"] - 0.12:
                state["last_prog_dist"] = dist_to_stage
                state["last_prog_t"] = t

            cur_wp = path[min(state["wp_idx"], len(path) - 1)]
            cur_blocked = (
                _dist_segment_obb(pos_xy, cur_wp, wall) < min(r_vis, d_wall) - 0.05
                or _dist_segment_obb(pos_xy, cur_wp, panel) < min(r_vis, d_panel) - 0.05
            )
            if (t - state["last_prog_t"] > 2.5) or cur_blocked:
                path, r_vis = _plan_path(pos_xy, stage_xy, wall, panel)
                state["path"] = path
                state["r_nav"] = r_vis
                state["wp_idx"] = 1 if len(path) > 1 else 0
                state["last_prog_t"] = t
                state["last_prog_dist"] = dist_to_stage

            # Advance along path to furthest safely visible waypoint
            best_idx = min(state["wp_idx"], len(path) - 1)
            for j in range(len(path) - 1, best_idx - 1, -1):
                pj = path[j]
                rw = min(r_vis, max(0.28, d_wall - 0.02))
                rp = min(r_vis, max(0.28, d_panel - 0.02))
                if _dist_segment_obb(pos_xy, pj, wall) >= rw and _dist_segment_obb(pos_xy, pj, panel) >= rp:
                    best_idx = j
                    break
            while best_idx < len(path) - 1:
                pj = path[best_idx]
                if math.hypot(pj[0] - pos_xy[0], pj[1] - pos_xy[1]) < 0.25:
                    best_idx += 1
                else:
                    break
            state["wp_idx"] = best_idx
            wp = path[best_idx]

            dx, dy = wp[0] - pos_xy[0], wp[1] - pos_xy[1]
            dist_wp = math.hypot(dx, dy)
            if dist_wp > 1e-6:
                ux, uy = dx / dist_wp, dy / dist_wp
            else:
                ux, uy = 0.0, 0.0

            walk_yaw = math.atan2(uy, ux)
            if dist_to_stage <= 0.65:
                cmd_heading = panel_face_yaw
            else:
                cmd_heading = walk_yaw

            align_err = abs(_wrap_angle(walk_yaw - yaw))
            min_obs = min(d_wall, d_panel)

            if dist_to_stage < 0.45:
                spd = 0.42
            elif align_err < 0.55:
                spd = 0.72 if min_obs > 0.65 else 0.56
            elif align_err < 1.15:
                spd = 0.50
            else:
                # If facing far away near an obstacle, turn in place first
                spd = 0.0 if min_obs < 0.65 else 0.42

            base_vel = [ux * spd, uy * spd]
            base_vel = _apply_safety_shield(
                base_vel, pos_xy, lin_vel, wall, panel,
                0.50, 0.40, 0.50, 0.40,
            )

    # ==================== PHASE: ALIGN_AND_APPROACH ====================
    if state["phase"] == "ALIGN_AND_APPROACH":
        posture = "stand"
        state["posture"] = "stand"
        cmd_heading = panel_face_yaw

        # If robot wandered far away or behind panel, go back to NAVIGATE
        if d_button > 1.50 or d_button < -0.10 or abs(lat_err) > 1.20:
            path, r_vis = _plan_path(pos_xy, state["stage_xy"], wall, panel)
            state["path"] = path
            state["r_nav"] = r_vis
            state["wp_idx"] = 1 if len(path) > 1 else 0
            state["last_prog_t"] = t
            _enter_phase("NAVIGATE")
            base_vel = [0.0, 0.0]
        else:
            in_dist = (d_btn_min <= d_button <= d_btn_max) and (d_panel >= d_panel_min)
            in_lat = abs(lat_err) <= 0.20
            in_yaw = abs(yaw_err) <= 0.14

            # Active micro-pulse execution
            if t < state["pulse_until"]:
                # Abort forward pulse early if we already entered close margin
                if state["pulse_dir"] == 1 and (d_button <= d_btn_min + 0.015 or d_panel <= d_panel_min + 0.01):
                    state["pulse_until"] = -1.0
                    state["settle_until"] = t + 0.55
                    state["settle_min_t"] = t + 0.25
                    base_vel = [0.0, 0.0]
                elif state["pulse_dir"] == -1 and d_button >= d_btn_max - 0.01:
                    state["pulse_until"] = -1.0
                    state["settle_until"] = t + 0.55
                    state["settle_min_t"] = t + 0.25
                    base_vel = [0.0, 0.0]
                else:
                    base_vel = list(state["pulse_vel"])
            else:
                # Just finished a pulse? Start settling
                if state["pulse_until"] > 0.0:
                    state["pulse_until"] = -1.0
                    state["settle_until"] = t + 0.55
                    state["settle_min_t"] = t + 0.25

                # Settling pause
                if t < state["settle_until"]:
                    base_vel = [0.0, 0.0]
                    if t >= state["settle_min_t"] and speed < 0.08:
                        state["settle_until"] = -1.0
                # Turn to face panel before approaching closely
                elif abs(yaw_err) > 0.40:
                    base_vel = [0.0, 0.0]
                # Ready inside target box!
                elif in_dist and in_lat and in_yaw:
                    base_vel = [0.0, 0.0]
                    if state["in_box_since"] < 0.0:
                        state["in_box_since"] = t
                    if (speed < 0.08 and t - state["in_box_since"] >= 0.20) or (t - state["in_box_since"] >= 0.90):
                        _enter_phase("POSTURE_SETUP")
                        state["posture_t"] = t
                else:
                    state["in_box_since"] = -1.0

                    # Choose lateral direction that reduces |lat_err| and avoids wall
                    side_sign = -1.0 if lat_err > 0.0 else 1.0
                    if abs(lat_err) < 0.03:
                        # Pick side away from wall if wall is nearby
                        wall_side = n_wall[0] * left_vec[0] + n_wall[1] * left_vec[1]
                        if d_wall < 0.85 and abs(wall_side) > 0.2:
                            side_sign = 1.0 if wall_side > 0.0 else -1.0

                    # Case 1: Too close to panel/button -> step back safely
                    if d_button < d_btn_min or d_panel < d_panel_min:
                        if d_panel < d_panel_min - 0.025:
                            vx = 0.42 * nx
                            vy = 0.42 * ny
                        else:
                            v_back = 0.18
                            v_side = math.sqrt(0.41 * 0.41 - v_back * v_back) * side_sign
                            vx = v_back * nx + v_side * left_vec[0]
                            vy = v_back * ny + v_side * left_vec[1]
                        state["pulse_vel"] = [vx, vy]
                        state["pulse_until"] = t + 0.19
                        state["pulse_dir"] = -1
                        base_vel = [vx, vy]

                    # Case 2: Laterally off -> walk sideways (parallel to panel)
                    elif not in_lat:
                        pred_lat = lat_err + 0.25 * v_lat
                        if abs(pred_lat) < 0.08:
                            base_vel = [0.0, 0.0]
                            state["settle_until"] = t + 0.45
                            state["settle_min_t"] = t + 0.20
                        else:
                            s_dir = -1.0 if lat_err > 0.0 else 1.0
                            v_fwd = 0.0
                            if d_button > d_btn_max + 0.15:
                                v_fwd = 0.16
                            v_lat_cmd = math.sqrt(0.42 * 0.42 - v_fwd * v_fwd) * s_dir
                            base_vel = [
                                -v_fwd * nx + v_lat_cmd * left_vec[0],
                                -v_fwd * ny + v_lat_cmd * left_vec[1],
                            ]

                    # Case 3: Still well back -> straight controlled approach
                    elif d_button > d_btn_max + 0.16:
                        d_pred = d_button - 0.30 * v_toward
                        if d_pred <= d_btn_target + 0.02:
                            base_vel = [0.0, 0.0]
                            state["settle_until"] = t + 0.55
                            state["settle_min_t"] = t + 0.25
                        else:
                            tx = (btn_xy[0] + d_btn_target * nx) - pos_xy[0]
                            ty = (btn_xy[1] + d_btn_target * ny) - pos_xy[1]
                            td = math.hypot(tx, ty)
                            spd = 0.42
                            base_vel = [spd * tx / max(td, 1e-6), spd * ty / max(td, 1e-6)]

                    # Case 4: Close gap -> oblique micro-creep forward so we never overshoot!
                    elif d_button > d_btn_max:
                        gap = d_button - d_btn_target
                        v_fwd = 0.14 if gap < 0.07 else 0.20
                        v_side = math.sqrt(0.41 * 0.41 - v_fwd * v_fwd) * side_sign
                        vx = -v_fwd * nx + v_side * left_vec[0]
                        vy = -v_fwd * ny + v_side * left_vec[1]
                        state["pulse_vel"] = [vx, vy]
                        state["pulse_until"] = t + 0.19
                        state["pulse_dir"] = 1
                        base_vel = [vx, vy]

                    # Case 5: Only yaw error remains
                    else:
                        base_vel = [0.0, 0.0]

            base_vel = _apply_safety_shield(
                base_vel, pos_xy, lin_vel, wall, panel,
                0.45, 0.36, 0.30, 0.275,
            )

    # ==================== PHASE: POSTURE_SETUP ====================
    if state["phase"] == "POSTURE_SETUP":
        base_vel = [0.0, 0.0]
        cmd_heading = panel_face_yaw
        dz = btn_pos[2] - pos[2]
        t_post = t - state["posture_t"]
        z_settled = (t - state["z_stable_t"] >= 0.35)

        if posture == "stand":
            if dz >= -0.12:
                _enter_phase("ALIGN_HAND")
                state["active_hand"] = None
                state["int_yz"] = [0.0, 0.0]
            else:
                posture = "squat"
                state["posture"] = "squat"
                state["posture_t"] = t
                state["z_stable_t"] = t
        elif posture == "squat":
            if (t_post >= 0.80 and z_settled) or t_post >= 2.0:
                if dz >= -0.12:
                    _enter_phase("ALIGN_HAND")
                    state["active_hand"] = None
                    state["int_yz"] = [0.0, 0.0]
                else:
                    posture = "kneel"
                    state["posture"] = "kneel"
                    state["posture_t"] = t
                    state["z_stable_t"] = t
        elif posture == "kneel":
            if (t_post >= 1.0 and z_settled) or t_post >= 2.5:
                _enter_phase("ALIGN_HAND")
                state["active_hand"] = None
                state["int_yz"] = [0.0, 0.0]

    # ==================== PHASE: ALIGN_HAND / PUSH_BUTTON ====================
    if state["phase"] in ("ALIGN_HAND", "PUSH_BUTTON"):
        base_vel = [0.0, 0.0]
        cmd_heading = panel_face_yaw
        posture = state["posture"]

        btn_p = _world_to_pelvis(btn_pos, pos, yaw)
        if state["active_hand"] is None:
            if state["force_hand"] is not None:
                state["active_hand"] = state["force_hand"]
            else:
                state["active_hand"] = "left" if btn_p[1] >= 0.0 else "right"
            state["int_yz"] = [0.0, 0.0]

        is_left = (state["active_hand"] == "left")
        hand_obs = robot["left_hand"] if is_left else robot["right_hand"]
        hand_w = hand_obs["world"]

        t_in = t - state["phase_t"]

        if state["phase"] == "ALIGN_HAND":
            # Line up hand 13 cm in front of button face before pushing
            pre_w = [
                btn_pos[0] + 0.13 * nx,
                btn_pos[1] + 0.13 * ny,
                btn_pos[2],
            ]
            pre_p = _world_to_pelvis(pre_w, pos, yaw)
            err_w = [pre_w[0] - hand_w[0], pre_w[1] - hand_w[1], pre_w[2] - hand_w[2]]
            err_p = _vec_world_to_pelvis(err_w, yaw)

            state["int_yz"][0] = _clamp(state["int_yz"][0] + 0.15 * err_p[1], -0.08, 0.08)
            state["int_yz"][1] = _clamp(state["int_yz"][1] + 0.15 * err_p[2], -0.08, 0.08)

            cmd = [
                _clamp(pre_p[0] + 0.35 * err_p[0], 0.15, 0.34),
                pre_p[1] + 0.45 * err_p[1] + state["int_yz"][0],
                pre_p[2] + 0.45 * err_p[2] + state["int_yz"][1],
            ]
            cmd = _clamp_hand(cmd, is_left)
            if is_left:
                left_hand = cmd
            else:
                right_hand = cmd

            if (abs(err_p[1]) < 0.035 and abs(err_p[2]) < 0.035 and t_in >= 0.30) or t_in >= 1.1:
                _enter_phase("PUSH_BUTTON")

        else:
            # PUSH_BUTTON: ramp past button front face while servoing y and z
            ramp = _clamp(t_in / 0.60, 0.0, 1.0)
            push_offset = 0.09 * (1.0 - ramp) - 0.10 * ramp  # from +9cm in front to -10cm past face

            # Small y/z dither if not pressed after 1.2 s to compensate for finger/palm offset
            dy_dither = 0.0
            dz_dither = 0.0
            if t_in > 1.2:
                dither_table = (
                    (0.0, 0.025),
                    (0.0, -0.025),
                    (0.025, 0.0),
                    (-0.025, 0.0),
                    (0.0, 0.045),
                    (0.0, -0.045),
                )
                idx = int((t_in - 1.2) / 0.40) % len(dither_table)
                dy_dither, dz_dither = dither_table[idx]

            target_w = [
                btn_pos[0] + push_offset * nx + dy_dither * left_vec[0],
                btn_pos[1] + push_offset * ny + dy_dither * left_vec[1],
                btn_pos[2] + dz_dither,
            ]
            target_p = _world_to_pelvis(target_w, pos, yaw)
            err_w = [target_w[0] - hand_w[0], target_w[1] - hand_w[1], target_w[2] - hand_w[2]]
            err_p = _vec_world_to_pelvis(err_w, yaw)

            state["int_yz"][0] = _clamp(state["int_yz"][0] + 0.12 * err_p[1], -0.08, 0.08)
            state["int_yz"][1] = _clamp(state["int_yz"][1] + 0.12 * err_p[2], -0.08, 0.08)

            cmd = [
                target_p[0],
                target_p[1] + 0.45 * err_p[1] + state["int_yz"][0],
                target_p[2] + 0.45 * err_p[2] + state["int_yz"][1],
            ]
            cmd = _clamp_hand(cmd, is_left)
            if is_left:
                left_hand = cmd
            else:
                right_hand = cmd

            # Recovery if still not pressed after full push + dither cycle
            if t_in >= 3.8:
                dz_now = btn_pos[2] - pos[2]
                if dz_now < -0.11 and posture == "stand":
                    state["posture"] = "squat"
                    state["posture_t"] = t
                    state["z_stable_t"] = t
                    left_hand = None
                    right_hand = None
                    _enter_phase("POSTURE_SETUP")
                elif dz_now < -0.11 and posture == "squat":
                    state["posture"] = "kneel"
                    state["posture_t"] = t
                    state["z_stable_t"] = t
                    left_hand = None
                    right_hand = None
                    _enter_phase("POSTURE_SETUP")
                else:
                    if state["tighten_count"] < 2:
                        state["tighten_count"] += 1
                    else:
                        # Try the other hand on next attempt
                        state["force_hand"] = "right" if is_left else "left"
                    left_hand = None
                    right_hand = None
                    _enter_phase("STAND_RECOVER")

    # ==================== PHASE: STAND_RECOVER ====================
    if state["phase"] == "STAND_RECOVER":
        base_vel = [0.0, 0.0]
        cmd_heading = panel_face_yaw
        left_hand = None
        right_hand = None
        posture = "stand"
        state["posture"] = "stand"
        t_in = t - state["phase_t"]
        if (pos[2] > 0.70 and t_in >= 0.50) or t_in >= 2.0:
            _enter_phase("ALIGN_AND_APPROACH")

    # Never walk while squatting or kneeling
    if posture != "stand":
        base_vel = [0.0, 0.0]

    # Enforce valid speed range on base_velocity
    v_mag = math.hypot(base_vel[0], base_vel[1])
    if v_mag < 0.05:
        base_vel = [0.0, 0.0]
    else:
        clamped_mag = _clamp(v_mag, 0.40, 0.80)
        base_vel = [float(base_vel[0] * clamped_mag / v_mag), float(base_vel[1] * clamped_mag / v_mag)]

    action = {
        "base_velocity": base_vel,
        "heading": float(_wrap_angle(cmd_heading)),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
    }
    return action, state
