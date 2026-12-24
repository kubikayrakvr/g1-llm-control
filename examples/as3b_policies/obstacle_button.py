import math
import numpy as np


TUCK_L = [0.15, 0.22, -0.10]
TUCK_R = [0.15, -0.22, -0.10]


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
    t = _clamp(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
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


def _world_to_pelvis_pitched(w, pos, yaw, pitch=0.0):
    dx = w[0] - pos[0]
    dy = w[1] - pos[1]
    dz = w[2] - pos[2]
    cy, sy = math.cos(yaw), math.sin(yaw)
    xh = cy * dx + sy * dy
    yh = -sy * dx + cy * dy
    zh = dz
    if abs(pitch) < 1e-9:
        return [xh, yh, zh]
    cp, sp = math.cos(pitch), math.sin(pitch)
    return [xh * cp - zh * sp, yh, xh * sp + zh * cp]


def _compute_R_w2p(robot):
    pos = robot["pos"]
    yaw = robot["yaw"]
    c, s = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    lh_w = np.array(robot["left_hand"]["world"], dtype=float) - np.array(pos, dtype=float)
    rh_w = np.array(robot["right_hand"]["world"], dtype=float) - np.array(pos, dtype=float)
    lh_p = np.array(robot["left_hand"]["pelvis"], dtype=float)
    rh_p = np.array(robot["right_hand"]["pelvis"], dtype=float)

    nlw = float(np.linalg.norm(lh_w))
    nrw = float(np.linalg.norm(rh_w))
    nlp = float(np.linalg.norm(lh_p))
    nrp = float(np.linalg.norm(rh_p))
    if min(nlw, nrw, nlp, nrp) < 0.05:
        return R_yaw

    cr_w = np.cross(lh_w, rh_w)
    cr_p = np.cross(lh_p, rh_p)
    ncw = float(np.linalg.norm(cr_w))
    ncp = float(np.linalg.norm(cr_p))
    if ncw < 0.015 or ncp < 0.015:
        return R_yaw

    e1_w = lh_w / nlw
    e3_w = cr_w / ncw
    e2_w = np.cross(e3_w, e1_w)

    e1_p = lh_p / nlp
    e3_p = cr_p / ncp
    e2_p = np.cross(e3_p, e1_p)

    R = np.column_stack((e1_p, e2_p, e3_p)) @ np.column_stack((e1_w, e2_w, e3_w)).T
    if abs(float(np.linalg.det(R)) - 1.0) > 0.05 or R[2, 2] < 0.65:
        return R_yaw
    return R


def _hand_bounds(is_left):
    lo = (0.15, -0.05 if is_left else -0.35, -0.15)
    hi = (0.40, 0.35 if is_left else 0.05, 0.28)
    return lo, hi


def _clamp_hand(cmd, is_left):
    lo, hi = _hand_bounds(is_left)
    return [
        float(_clamp(cmd[0], lo[0], hi[0])),
        float(_clamp(cmd[1], lo[1], hi[1])),
        float(_clamp(cmd[2], lo[2], hi[2])),
    ]


def _slew_hand(target, prev, is_left, max_step=0.055):
    dx = target[0] - prev[0]
    dy = target[1] - prev[1]
    dz = target[2] - prev[2]
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    if n > max_step and n > 1e-9:
        sc = max_step / n
        out = [prev[0] + dx * sc, prev[1] + dy * sc, prev[2] + dz * sc]
    else:
        out = [target[0], target[1], target[2]]
    return _clamp_hand(out, is_left)


def _ray_clamp_hand(p_origin, d_vec, s_des, is_left):
    lo, hi = _hand_bounds(is_left)
    t_lo = -1e9
    t_hi = 1e9
    hit_x_hi = False
    hit_z_lo = False

    for i in range(3):
        p0 = float(p_origin[i])
        dv = float(d_vec[i])
        if abs(dv) < 1e-9:
            if p0 < lo[i] or p0 > hi[i]:
                t_lo = 1.0
                t_hi = -1.0
                break
        else:
            ta = (lo[i] - p0) / dv
            tb = (hi[i] - p0) / dv
            if ta > tb:
                ta, tb = tb, ta
            if ta > t_lo:
                t_lo = ta
            if tb < t_hi:
                t_hi = tb

    if t_lo <= t_hi:
        s_c = _clamp(s_des, t_lo, t_hi)
        clamped = s_des > t_hi + 1e-6
        pt = [
            float(p_origin[0] + s_c * d_vec[0]),
            float(p_origin[1] + s_c * d_vec[1]),
            float(p_origin[2] + s_c * d_vec[2]),
        ]
        pt = _clamp_hand(pt, is_left)
        hit_x_hi = clamped and (pt[0] >= 0.398)
        hit_z_lo = (pt[2] <= -0.148)
        return pt, clamped, hit_x_hi, hit_z_lo

    raw = [
        float(p_origin[0] + s_des * d_vec[0]),
        float(p_origin[1] + s_des * d_vec[1]),
        float(p_origin[2] + s_des * d_vec[2]),
    ]
    pt = _clamp_hand(raw, is_left)
    hit_x_hi = raw[0] > 0.398
    hit_z_lo = raw[2] < -0.148
    return pt, True, hit_x_hi, hit_z_lo


def _predict_coast(v_along, coast_est):
    if v_along <= 0.08:
        return 0.0
    frac = min(1.0, (v_along - 0.08) / 0.22)
    return frac * coast_est + 0.14 * max(0.0, v_along - 0.40)


def _choose_stage_point(btn_xy, normal, left_vec, wall, panel, start_xy):
    best_pt = (btn_xy[0] + 0.90 * normal[0], btn_xy[1] + 0.90 * normal[1])
    best_score = -1e9
    for d in (0.92, 0.85, 1.00, 0.78, 1.08, 0.70, 0.62, 0.55):
        for lat in (0.0, 0.15, -0.15, 0.30, -0.30, 0.45, -0.45):
            px = btn_xy[0] + d * normal[0] + lat * left_vec[0]
            py = btn_xy[1] + d * normal[1] + lat * left_vec[1]
            dw, _ = _dist_and_normal_point_obb((px, py), wall)
            dp, _ = _dist_and_normal_point_obb((px, py), panel)
            clr = min(dw, dp)
            dist_s = math.hypot(px - start_xy[0], py - start_xy[1])
            score = min(clr, 0.75) - 0.10 * abs(d - 0.90) - 0.18 * abs(lat) - 0.01 * dist_s
            if clr < 0.48:
                score -= 3.0 * (0.48 - clr)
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

    for r_nav in (0.68, 0.60, 0.52, 0.44, 0.36, 0.30, 0.25):
        r_wp = max(r_nav * 1.12, r_nav + 0.08)
        nodes = [start, goal]

        if dw_s < r_nav:
            push = r_wp - dw_s + 0.06
            nodes.append((start[0] + push * nw_s[0], start[1] + push * nw_s[1]))
        if dp_s < r_nav:
            push = r_wp - dp_s + 0.06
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

    return [start, goal], 0.28


def _apply_safety_shield(vel, pos_xy, lin_vel, wall, panel,
                         d_wall_safe, d_wall_crit, d_panel_safe, d_panel_crit,
                         lookahead=0.40):
    vx, vy = float(vel[0]), float(vel[1])
    cmd_spd = math.hypot(vx, vy)
    pred_xy = (pos_xy[0] + lookahead * lin_vel[0], pos_xy[1] + lookahead * lin_vel[1])
    modified = False

    for box, d_safe, d_crit in (
        (wall, d_wall_safe, d_wall_crit),
        (panel, d_panel_safe, d_panel_crit),
    ):
        d_now, n_now = _dist_and_normal_point_obb(pos_xy, box)
        d_pred, n_pred = _dist_and_normal_point_obb(pred_xy, box)
        v_in_now = -(lin_vel[0] * n_now[0] + lin_vel[1] * n_now[1])

        if d_now <= d_pred:
            d, n = d_now, n_now
        else:
            d, n = d_pred, n_pred

        # If intentionally standing still, only override on critical incursion
        if cmd_spd < 0.05:
            if d_now < d_crit or (d_pred < d_crit and v_in_now > 0.12):
                vn = vx * n_now[0] + vy * n_now[1]
                if vn < 0.42:
                    vx += (0.42 - vn) * n_now[0]
                    vy += (0.42 - vn) * n_now[1]
                    modified = True
            continue

        if d < d_safe:
            vn = vx * n[0] + vy * n[1]
            if d < d_crit:
                min_out = 0.43
                if vn < min_out:
                    vx += (min_out - vn) * n[0]
                    vy += (min_out - vn) * n[1]
                    modified = True
            else:
                alpha = (d_safe - d) / max(d_safe - d_crit, 1e-6)
                min_out = 0.18 * alpha
                if vn < min_out:
                    vx += (min_out - vn) * n[0]
                    vy += (min_out - vn) * n[1]
                    modified = True

    speed = math.hypot(vx, vy)
    if modified:
        if speed < 0.05:
            return [0.0, 0.0]
        target_speed = _clamp(speed, 0.40, 0.62)
        return [vx * target_speed / speed, vy * target_speed / speed]
    return [vx, vy]


def _pose_clearance(r_xy, yaw, side, posture, panel, wall, squat_shift=0.095, relax=0.0):
    fx, fy = math.cos(yaw), math.sin(yaw)
    lx, ly = -fy, fx

    dp_pel, _ = _dist_and_normal_point_obb(r_xy, panel)
    dw_pel, _ = _dist_and_normal_point_obb(r_xy, wall)
    if dp_pel < 0.305 - relax or dw_pel < 0.33 - relax:
        return False, 0.0

    min_clr = min(dp_pel, dw_pel)

    # Check shoulders, front torso, and idle tucked hand at standing pose
    idle_y = -0.22 if side == "left" else 0.22
    check_pts = [
        ((r_xy[0] + 0.21 * lx, r_xy[1] + 0.21 * ly), 0.135 - relax, 0.155 - relax),
        ((r_xy[0] - 0.21 * lx, r_xy[1] - 0.21 * ly), 0.135 - relax, 0.155 - relax),
        ((r_xy[0] + 0.12 * fx, r_xy[1] + 0.12 * fy), 0.185 - relax, 0.205 - relax),
        ((r_xy[0] + 0.15 * fx + idle_y * lx, r_xy[1] + 0.15 * fy + idle_y * ly), 0.125 - relax, 0.145 - relax),
    ]

    if posture != "stand":
        px_sq = r_xy[0] - squat_shift * fx
        py_sq = r_xy[1] - squat_shift * fy
        dp_sq, _ = _dist_and_normal_point_obb((px_sq, py_sq), panel)
        dw_sq, _ = _dist_and_normal_point_obb((px_sq, py_sq), wall)
        if dp_sq < 0.31 - relax or dw_sq < 0.33 - relax:
            return False, 0.0
        min_clr = min(min_clr, dp_sq, dw_sq)
        # Shoulders, idle hand, and forward knees at squatted pose
        check_pts.extend([
            ((px_sq + 0.21 * lx, py_sq + 0.21 * ly), 0.135 - relax, 0.155 - relax),
            ((px_sq - 0.21 * lx, py_sq - 0.21 * ly), 0.135 - relax, 0.155 - relax),
            ((px_sq + 0.15 * fx + idle_y * lx, py_sq + 0.15 * fy + idle_y * ly), 0.125 - relax, 0.145 - relax),
            ((px_sq + 0.24 * fx + 0.12 * lx, py_sq + 0.24 * fy + 0.12 * ly), 0.085 - relax, 0.105 - relax),
            ((px_sq + 0.24 * fx - 0.12 * lx, py_sq + 0.24 * fy - 0.12 * ly), 0.085 - relax, 0.105 - relax),
        ])

    for pt, min_p, min_w in check_pts:
        dp, _ = _dist_and_normal_point_obb(pt, panel)
        dw, _ = _dist_and_normal_point_obb(pt, wall)
        if dp < min_p or dw < min_w:
            return False, 0.0
        min_clr = min(min_clr, dp, dw)

    return True, min_clr


def _find_best_press_pose(r_xy, cur_yaw, pelvis_z, btn_pos, normal, panel, wall,
                          posture, squat_shift, reach_tighten, prefer_hand=None, relax=0.0):
    nx, ny = normal[0], normal[1]
    face_yaw = math.atan2(-ny, -nx)
    push_w = [btn_pos[0] - 0.045 * nx, btn_pos[1] - 0.045 * ny, btn_pos[2]]

    max_face_x = max(0.30, 0.365 - 0.025 * reach_tighten)
    max_push_x = max(0.33, 0.392 - 0.025 * reach_tighten)
    max_deg = 54 if posture == "stand" else 74

    if posture == "stand":
        est_z = max(0.75, pelvis_z)
        est_pitch = 0.0
        shift = 0.0
    elif posture == "squat":
        est_z = 0.60
        est_pitch = 0.26
        shift = squat_shift
    else:
        est_z = 0.48
        est_pitch = 0.22
        shift = squat_shift * 1.15

    best = None
    sides = ("left", "right")
    if prefer_hand in sides:
        sides = (prefer_hand,)

    for side in sides:
        is_left = (side == "left")
        y_lo = -0.02 if is_left else -0.33
        y_hi = 0.33 if is_left else 0.02
        sh_y = 0.20 if is_left else -0.20

        for deg in range(-max_deg, max_deg + 1, 3):
            delta = math.radians(deg)
            yaw_c = _wrap_angle(face_yaw + delta)

            ok, min_clr = _pose_clearance(
                r_xy, yaw_c, side, posture, panel, wall,
                squat_shift=shift, relax=relax,
            )
            if not ok:
                continue

            fx, fy = math.cos(yaw_c), math.sin(yaw_c)
            p_eval = [r_xy[0] - shift * fx, r_xy[1] - shift * fy, est_z]
            face_p = _world_to_pelvis_pitched(btn_pos, p_eval, yaw_c, est_pitch)
            push_p = _world_to_pelvis_pitched(push_w, p_eval, yaw_c, est_pitch)

            if not (0.16 <= face_p[0] <= max_face_x and 0.16 <= push_p[0] <= max_push_x):
                continue
            if not (y_lo <= face_p[1] <= y_hi and y_lo <= push_p[1] <= y_hi):
                continue
            if not (-0.14 <= face_p[2] <= 0.26 and -0.14 <= push_p[2] <= 0.26):
                continue

            # Lower cost is better: prefer generous x margin, alignment with shoulder, high clearance, small turn
            x_margin_pen = max(0.0, push_p[0] - 0.33) * 2.5
            lat_pen = abs(face_p[1] - sh_y) * 0.45
            ang_pen = abs(delta) * 0.15 + abs(_wrap_angle(yaw_c - cur_yaw)) * 0.05
            clr_bonus = min(min_clr, 0.35) * 0.50
            cost = x_margin_pen + lat_pen + ang_pen - clr_bonus

            if best is None or cost < best[0]:
                best = (cost, side, yaw_c, posture)

    if best is None:
        return None
    return (best[1], best[2], best[3])


def policy(obs, state):
    t = obs["t"]
    robot = obs["robot"]
    pos = robot["pos"]
    pos_xy = (pos[0], pos[1])
    yaw = robot["yaw"]
    lin_vel = robot["lin_vel"]
    speed = math.hypot(lin_vel[0], lin_vel[1])
    lh_p = robot["left_hand"]["pelvis"]
    rh_p = robot["right_hand"]["pelvis"]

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
    left_vec = (ny, -nx)
    panel_face_yaw = math.atan2(-ny, -nx)

    panel = obs["panel"]
    wall = obs["wall"]

    if not state:
        hx, hy = panel["half_size"][0], panel["half_size"][1]
        max_proj = -1e9
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                cx, cy = _box_to_world((sx * hx, sy * hy), panel)
                proj = (cx - btn_xy[0]) * nx + (cy - btn_xy[1]) * ny
                if proj > max_proj:
                    max_proj = proj
        btn_protrusion = -max_proj

        stage_xy = _choose_stage_point(btn_xy, normal, left_vec, wall, panel, pos_xy)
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

        state["app_sub"] = "SETTLE"
        state["app_sub_t"] = t
        state["settle_quiet_t"] = -1.0
        state["move_start_xy"] = pos_xy
        state["backup_yaw"] = yaw
        state["oblique_side"] = 1.0
        state["oblique_start_d"] = None
        state["oblique_fail_count"] = 0
        state["brake_info"] = None
        state["coast_est"] = 0.36
        state["squat_shift"] = 0.095
        state["squat_start_xy"] = None

        state["reach_tighten"] = 0
        state["force_squat"] = False
        state["force_kneel"] = False
        state["prefer_hand"] = None
        state["press_plan"] = None
        state["press_yaw"] = panel_face_yaw
        state["yaw_nudged"] = False
        state["push_offset"] = 0.08
        state["int_t"] = [0.0, 0.0, 0.0]
        state["prev_lh_cmd"] = list(TUCK_L)
        state["prev_rh_cmd"] = list(TUCK_R)
        state["retract_sub"] = "RETRACT"

    # If button already pressed, hold still safely
    if btn["pressed"]:
        return {
            "base_velocity": [0.0, 0.0],
            "heading": float(_wrap_angle(state["press_yaw"])),
            "left_hand": list(state["prev_lh_cmd"]),
            "right_hand": list(state["prev_rh_cmd"]),
            "posture": state["posture"],
        }, state

    # Track pelvis height stability
    if abs(pos[2] - state["prev_z"]) > 0.012:
        state["z_stable_t"] = t
    state["prev_z"] = pos[2]

    # Geometry relative to button, panel, and wall
    d_button = (pos_xy[0] - btn_xy[0]) * nx + (pos_xy[1] - btn_xy[1]) * ny
    lat_err = (pos_xy[0] - btn_xy[0]) * left_vec[0] + (pos_xy[1] - btn_xy[1]) * left_vec[1]
    v_toward = -(lin_vel[0] * nx + lin_vel[1] * ny)
    v_lat = lin_vel[0] * left_vec[0] + lin_vel[1] * left_vec[1]
    d_panel, _ = _dist_and_normal_point_obb(pos_xy, panel)
    d_wall, n_wall = _dist_and_normal_point_obb(pos_xy, wall)
    v_into_wall = -(lin_vel[0] * n_wall[0] + lin_vel[1] * n_wall[1])
    yaw_err = _wrap_angle(panel_face_yaw - yaw)

    # Decide required posture for button height
    if state["force_kneel"] or btn_pos[2] < 0.40:
        req_posture = "kneel"
    elif state["force_squat"] or btn_pos[2] < 0.64:
        req_posture = "squat"
    else:
        req_posture = "stand"

    btn_protrusion = state["btn_protrusion"]
    d_panel_min = max(0.30, 0.325 - 0.012 * state["reach_tighten"])
    d_btn_min = max(0.285, d_panel_min - max(0.0, btn_protrusion))
    base_aim = 0.36 if req_posture == "stand" else 0.345
    d_aim = max(d_btn_min + 0.025, base_aim - 0.025 * state["reach_tighten"])

    # Defaults: ALWAYS keep hands tucked unless actively reaching!
    base_vel = [0.0, 0.0]
    cmd_heading = panel_face_yaw
    left_hand = list(TUCK_L)
    right_hand = list(TUCK_R)
    posture = state["posture"]

    def _enter_phase(new_phase):
        state["phase"] = new_phase
        state["phase_t"] = t

    def _enter_app_sub(sub):
        state["app_sub"] = sub
        state["app_sub_t"] = t
        state["move_start_xy"] = pos_xy
        if sub == "SETTLE":
            state["settle_quiet_t"] = -1.0

    # ==================== PHASE: NAVIGATE ====================
    if state["phase"] == "NAVIGATE":
        posture = "stand"
        state["posture"] = "stand"
        stage_xy = state["stage_xy"]
        dist_to_stage = math.hypot(stage_xy[0] - pos_xy[0], stage_xy[1] - pos_xy[1])
        pred_xy = (pos_xy[0] + 0.45 * lin_vel[0], pos_xy[1] + 0.45 * lin_vel[1])
        pred_dist_stage = math.hypot(stage_xy[0] - pred_xy[0], stage_xy[1] - pred_xy[1])

        aim_xy = (btn_xy[0] + d_aim * nx, btn_xy[1] + d_aim * ny)
        clear_to_btn = (
            _dist_segment_obb(pos_xy, aim_xy, wall) >= 0.48
            and 0.38 <= d_button <= 1.05
            and abs(lat_err) < 0.38
            and d_panel >= 0.42
        )

        if dist_to_stage < 0.25 or pred_dist_stage < 0.20 or clear_to_btn:
            _enter_phase("APPROACH_PANEL")
            _enter_app_sub("SETTLE")
            base_vel = [0.0, 0.0]
            cmd_heading = panel_face_yaw if d_panel >= 0.36 else yaw
        else:
            path = state["path"]
            r_vis = state["r_nav"]

            if dist_to_stage < state["last_prog_dist"] - 0.10:
                state["last_prog_dist"] = dist_to_stage
                state["last_prog_t"] = t

            cur_wp = path[min(state["wp_idx"], len(path) - 1)]
            cur_blocked = (
                _dist_segment_obb(pos_xy, cur_wp, wall) < min(r_vis, d_wall) - 0.05
                or _dist_segment_obb(pos_xy, cur_wp, panel) < min(r_vis, d_panel) - 0.05
            )
            if (t - state["last_prog_t"] > 2.8) or cur_blocked:
                path, r_vis = _plan_path(pos_xy, stage_xy, wall, panel)
                state["path"] = path
                state["r_nav"] = r_vis
                state["wp_idx"] = 1 if len(path) > 1 else 0
                state["last_prog_t"] = t
                state["last_prog_dist"] = dist_to_stage

            best_idx = min(state["wp_idx"], len(path) - 1)
            for j in range(len(path) - 1, best_idx - 1, -1):
                pj = path[j]
                rw = min(r_vis, max(0.30, d_wall - 0.02))
                rp = min(r_vis, max(0.30, d_panel - 0.02))
                if _dist_segment_obb(pos_xy, pj, wall) >= rw and _dist_segment_obb(pos_xy, pj, panel) >= rp:
                    best_idx = j
                    break
            while best_idx < len(path) - 1:
                pj = path[best_idx]
                if math.hypot(pj[0] - pos_xy[0], pj[1] - pos_xy[1]) < 0.28:
                    best_idx += 1
                else:
                    break
            state["wp_idx"] = best_idx
            wp = path[best_idx]

            dx, dy = wp[0] - pos_xy[0], wp[1] - pos_xy[1]
            dist_wp = math.hypot(dx, dy)
            ux, uy = (dx / dist_wp, dy / dist_wp) if dist_wp > 1e-6 else (0.0, 0.0)
            walk_yaw = math.atan2(uy, ux)

            if dist_to_stage <= 0.65 and d_panel >= 0.48:
                cmd_heading = panel_face_yaw
            else:
                cmd_heading = walk_yaw

            align_err = abs(_wrap_angle(walk_yaw - yaw))
            min_obs = min(d_wall, d_panel)

            if dist_to_stage < 0.55:
                spd = 0.42
            elif align_err > 1.10 and min_obs < 0.78:
                spd = 0.0
            elif align_err > 0.45:
                spd = 0.40
            elif min_obs > 0.85:
                spd = 0.60
            else:
                spd = 0.45

            base_vel = [ux * spd, uy * spd]
            base_vel = _apply_safety_shield(
                base_vel, pos_xy, lin_vel, wall, panel,
                0.58, 0.46, 0.58, 0.46, lookahead=0.40,
            )

    # ==================== PHASE: APPROACH_PANEL ====================
    if state["phase"] == "APPROACH_PANEL":
        posture = "stand"
        state["posture"] = "stand"
        t_app = t - state["phase_t"]
        t_sub = t - state["app_sub_t"]
        relax = 0.02 if t_app > 16.0 else 0.0

        # If robot ended up far away or behind panel, go back to NAVIGATE
        if (d_button > 1.85 or d_button < -0.05 or abs(lat_err) > 1.35) and state["app_sub"] != "BACKUP":
            path, r_vis = _plan_path(pos_xy, state["stage_xy"], wall, panel)
            state["path"] = path
            state["r_nav"] = r_vis
            state["wp_idx"] = 1 if len(path) > 1 else 0
            state["last_prog_t"] = t
            _enter_phase("NAVIGATE")
            base_vel = [0.0, 0.0]
        else:
            sub = state["app_sub"]
            cmd_heading = panel_face_yaw if d_panel >= 0.35 else state["backup_yaw"]

            # Immediate emergency backup if critically close to panel
            if sub != "BACKUP" and (d_panel < d_panel_min - 0.025 or d_button < d_btn_min - 0.02):
                state["backup_yaw"] = yaw
                state["brake_info"] = None
                state["oblique_start_d"] = None
                _enter_app_sub("BACKUP")
                sub = "BACKUP"

            if sub == "SETTLE":
                base_vel = [0.0, 0.0]
                if speed < 0.065:
                    if state["settle_quiet_t"] < 0.0:
                        state["settle_quiet_t"] = t
                else:
                    state["settle_quiet_t"] = -1.0

                settled = (
                    (state["settle_quiet_t"] >= 0.0 and (t - state["settle_quiet_t"] >= 0.25))
                    or t_sub >= 1.25
                )

                if settled:
                    # Online coast calibration from runway braking stop
                    if state["brake_info"] is not None:
                        b_xy, b_v = state["brake_info"]
                        b_dist = -((pos_xy[0] - b_xy[0]) * nx + (pos_xy[1] - b_xy[1]) * ny)
                        if b_v > 0.20 and 0.08 < b_dist < 0.65:
                            state["coast_est"] = _clamp(0.5 * state["coast_est"] + 0.5 * b_dist, 0.22, 0.48)
                        state["brake_info"] = None

                    # Track oblique stride progress
                    if state["oblique_start_d"] is not None:
                        prog = state["oblique_start_d"] - d_button
                        if prog < 0.02:
                            state["oblique_fail_count"] += 1
                        else:
                            state["oblique_fail_count"] = 0
                        state["oblique_start_d"] = None

                    # 1. Check if current stopped pose is already reachable via in-place (hand, yaw) search!
                    plan = _find_best_press_pose(
                        pos_xy, yaw, pos[2], btn_pos, normal, panel, wall,
                        req_posture, state["squat_shift"], state["reach_tighten"],
                        prefer_hand=state["prefer_hand"], relax=relax,
                    )
                    if plan is None and state["prefer_hand"] is not None:
                        plan = _find_best_press_pose(
                            pos_xy, yaw, pos[2], btn_pos, normal, panel, wall,
                            req_posture, state["squat_shift"], state["reach_tighten"],
                            prefer_hand=None, relax=relax,
                        )

                    if plan is not None and d_panel >= d_panel_min - relax:
                        state["press_plan"] = plan
                        state["press_yaw"] = plan[1]
                        state["yaw_nudged"] = False
                        _enter_phase("TURN_TO_PRESS")
                    # 2. Too close -> back up to clean runway
                    elif d_panel < d_panel_min or d_button < d_btn_min:
                        state["backup_yaw"] = yaw
                        _enter_app_sub("BACKUP")
                    # 3. Turn toward panel before stepping closer
                    elif abs(yaw_err) > 0.35:
                        _enter_app_sub("TURN_FACE")
                    # 4. Large lateral error -> shift parallel to panel
                    elif abs(lat_err) > 0.30:
                        _enter_app_sub("LAT_MOVE")
                    # 5. Far enough for straight calibrated runway approach
                    elif d_button > d_aim + state["coast_est"] + 0.04:
                        _enter_app_sub("RUNWAY_IN")
                    # 6. Close gap -> motion-confirmed oblique stride (or backup to runway if stalled/blocked)
                    else:
                        if state["oblique_fail_count"] >= 2:
                            state["oblique_fail_count"] = 0
                            state["backup_yaw"] = yaw
                            _enter_app_sub("BACKUP")
                        else:
                            # Pick safe lateral direction for oblique stride
                            dl_p, _ = _dist_and_normal_point_obb(
                                (pos_xy[0] + 0.45 * left_vec[0], pos_xy[1] + 0.45 * left_vec[1]), wall
                            )
                            dr_p, _ = _dist_and_normal_point_obb(
                                (pos_xy[0] - 0.45 * left_vec[0], pos_xy[1] - 0.45 * left_vec[1]), wall
                            )
                            if max(dl_p, dr_p) < 0.42:
                                state["backup_yaw"] = yaw
                                _enter_app_sub("BACKUP")
                            else:
                                if abs(lat_err) > 0.08:
                                    pref = -1.0 if lat_err > 0.0 else 1.0
                                    if (pref > 0.0 and dl_p >= 0.45) or (pref < 0.0 and dr_p >= 0.45):
                                        s_lat = pref
                                    else:
                                        s_lat = 1.0 if dl_p >= dr_p else -1.0
                                else:
                                    if abs(dl_p - dr_p) > 0.12:
                                        s_lat = 1.0 if dl_p >= dr_p else -1.0
                                    else:
                                        s_lat = -state["oblique_side"]
                                state["oblique_side"] = s_lat
                                state["oblique_start_d"] = d_button
                                _enter_app_sub("OBLIQUE_IN")

            elif sub == "TURN_FACE":
                base_vel = [0.0, 0.0]
                cmd_heading = panel_face_yaw
                if abs(yaw_err) <= 0.24 or t_sub >= 1.8:
                    _enter_app_sub("SETTLE")

            elif sub == "BACKUP":
                cmd_heading = state["backup_yaw"] if d_panel < 0.48 else panel_face_yaw
                v_away = -v_toward
                # Check how far back we can safely go before wall
                wall_near_back = (d_wall < 0.48) or (v_into_wall > 0.08 and d_wall - 0.50 * v_into_wall < 0.46)
                d_back_goal = 0.88
                if d_button + 0.36 * max(0.0, v_away) >= d_back_goal or (wall_near_back and d_panel >= 0.38) or t_sub >= 2.6:
                    base_vel = [0.0, 0.0]
                    _enter_app_sub("SETTLE")
                else:
                    base_vel = [0.44 * nx, 0.44 * ny]

            elif sub == "LAT_MOVE":
                cmd_heading = panel_face_yaw
                moved = math.hypot(pos_xy[0] - state["move_start_xy"][0], pos_xy[1] - state["move_start_xy"][1])
                stepped = (moved >= 0.06 and speed >= 0.12) or t_sub >= 0.70
                pred_lat = lat_err + 0.48 * v_lat
                panel_guard = (v_toward > 0.06 and d_panel - 0.60 * v_toward <= d_panel_min + 0.02) or d_panel <= d_panel_min + 0.02

                if panel_guard or (stepped and abs(pred_lat) <= 0.10) or t_sub >= 2.6:
                    base_vel = [0.0, 0.0]
                    _enter_app_sub("SETTLE")
                else:
                    s_dir = -1.0 if lat_err > 0.0 else 1.0
                    v_n = 0.0
                    if d_panel < 0.40:
                        v_n = 0.12
                    elif d_button > d_aim + 0.48:
                        v_n = -0.14
                    v_t = math.sqrt(max(0.0, 0.42 * 0.42 - v_n * v_n)) * s_dir
                    base_vel = [
                        v_n * nx + v_t * left_vec[0],
                        v_n * ny + v_t * left_vec[1],
                    ]

            elif sub == "RUNWAY_IN":
                cmd_heading = panel_face_yaw
                d_coast_pred = _predict_coast(v_toward, state["coast_est"])
                should_brake = (
                    (t_sub >= 0.15 and v_toward > 0.10 and (d_button - d_coast_pred <= d_aim + 0.01))
                    or (v_toward > 0.08 and d_panel - 0.62 * v_toward <= d_panel_min + 0.025)
                    or d_panel <= d_panel_min + 0.04
                    or t_sub >= 3.5
                )
                if should_brake:
                    base_vel = [0.0, 0.0]
                    if v_toward > 0.15:
                        state["brake_info"] = (pos_xy, v_toward)
                    _enter_app_sub("SETTLE")
                else:
                    tx = (btn_xy[0] + d_aim * nx) - pos_xy[0]
                    ty = (btn_xy[1] + d_aim * ny) - pos_xy[1]
                    td = math.hypot(tx, ty)
                    spd = 0.42
                    base_vel = [spd * tx / max(td, 1e-6), spd * ty / max(td, 1e-6)]

            elif sub == "OBLIQUE_IN":
                cmd_heading = panel_face_yaw
                s_lat = state["oblique_side"]
                moved = math.hypot(pos_xy[0] - state["move_start_xy"][0], pos_xy[1] - state["move_start_xy"][1])
                inward_moved = (state["oblique_start_d"] - d_button) if state["oblique_start_d"] is not None else 0.0
                need_in = max(0.03, d_button - d_aim)

                panel_guard = (
                    (v_toward > 0.06 and d_panel - 0.62 * v_toward <= d_panel_min + 0.02)
                    or d_panel <= d_panel_min + 0.03
                )
                target_reached = (v_toward > 0.08 and (d_button - 0.58 * v_toward <= d_aim + 0.01))
                stride_done = (
                    moved >= 0.07
                    and speed >= 0.14
                    and (
                        inward_moved >= min(0.10, 0.55 * need_in)
                        or abs(lat_err + 0.38 * v_lat) > 0.30
                        or t_sub >= 0.68
                    )
                )

                if panel_guard or target_reached or stride_done or t_sub >= 1.30:
                    base_vel = [0.0, 0.0]
                    _enter_app_sub("SETTLE")
                else:
                    v_in = _clamp(0.11 + 0.40 * need_in, 0.11, 0.22)
                    v_tan = math.sqrt(max(0.0, 0.41 * 0.41 - v_in * v_in)) * s_lat
                    base_vel = [
                        -v_in * nx + v_tan * left_vec[0],
                        -v_in * ny + v_tan * left_vec[1],
                    ]

            base_vel = _apply_safety_shield(
                base_vel, pos_xy, lin_vel, wall, panel,
                0.48, 0.38, d_panel_min + 0.01, d_panel_min - 0.02, lookahead=0.40,
            )

    # ==================== PHASE: TURN_TO_PRESS ====================
    if state["phase"] == "TURN_TO_PRESS":
        base_vel = [0.0, 0.0]
        posture = "stand"
        state["posture"] = "stand"
        plan = state["press_plan"]
        cmd_heading = plan[1]
        state["press_yaw"] = plan[1]
        t_in = t - state["phase_t"]

        hands_tucked = (lh_p[0] < 0.21 and rh_p[0] < 0.21)
        yaw_ok = abs(_wrap_angle(cmd_heading - yaw)) < 0.08
        if (yaw_ok and speed < 0.065 and hands_tucked and t_in >= 0.25) or t_in >= 2.5:
            state["int_t"] = [0.0, 0.0, 0.0]
            state["prev_lh_cmd"] = list(TUCK_L)
            state["prev_rh_cmd"] = list(TUCK_R)
            if plan[2] == "stand":
                _enter_phase("ALIGN_HAND")
            else:
                state["squat_start_xy"] = pos_xy
                state["posture"] = plan[2]
                state["posture_t"] = t
                state["z_stable_t"] = t
                _enter_phase("LOWER_POSTURE")

    # ==================== PHASE: LOWER_POSTURE ====================
    if state["phase"] == "LOWER_POSTURE":
        base_vel = [0.0, 0.0]
        plan = state["press_plan"]
        cmd_heading = state["press_yaw"]
        posture = plan[2]
        state["posture"] = posture
        # Keep BOTH hands explicitly tucked throughout lowering!
        left_hand = list(TUCK_L)
        right_hand = list(TUCK_R)

        t_in = t - state["phase_t"]
        z_settled = (t - state["z_stable_t"] >= 0.35)
        if (t_in >= 0.85 and z_settled) or t_in >= 2.3:
            # Update online estimate of backward squat pelvis shift
            if state["squat_start_xy"] is not None and posture == "squat":
                sx, sy = state["squat_start_xy"]
                fx, fy = math.cos(yaw), math.sin(yaw)
                meas_shift = -((pos_xy[0] - sx) * fx + (pos_xy[1] - sy) * fy)
                if 0.02 < meas_shift < 0.20:
                    state["squat_shift"] = _clamp(0.5 * state["squat_shift"] + 0.5 * meas_shift, 0.05, 0.16)
                state["squat_start_xy"] = None

            # Verify post-squat reachability using actual 3D pelvis orientation
            R_w2p = _compute_R_w2p(robot)
            btn_p = R_w2p @ (np.array(btn_pos, dtype=float) - np.array(pos, dtype=float))
            if float(btn_p[0]) > 0.405:
                state["reach_tighten"] = min(4, state["reach_tighten"] + 1)
                state["retract_sub"] = "RISE"
                _enter_phase("RETRACT_RECOVER")
            else:
                state["int_t"] = [0.0, 0.0, 0.0]
                _enter_phase("ALIGN_HAND")

    # ==================== PHASE: ALIGN_HAND ====================
    if state["phase"] == "ALIGN_HAND":
        base_vel = [0.0, 0.0]
        plan = state["press_plan"]
        is_left = (plan[0] == "left")
        cmd_heading = state["press_yaw"]
        posture = state["posture"]
        t_in = t - state["phase_t"]

        R_w2p = _compute_R_w2p(robot)
        hand_w = np.array(robot["left_hand"]["world"] if is_left else robot["right_hand"]["world"], dtype=float)
        pre_w = np.array([btn_pos[0] + 0.105 * nx, btn_pos[1] + 0.105 * ny, btn_pos[2]], dtype=float)
        pre_p = R_w2p @ (pre_w - np.array(pos, dtype=float))

        err_w = pre_w - hand_w
        err_n = float(err_w[0] * nx + err_w[1] * ny)
        err_t_w = np.array([err_w[0] - err_n * nx, err_w[1] - err_n * ny, err_w[2]], dtype=float)
        err_t_norm = float(np.linalg.norm(err_t_w))
        err_p = R_w2p @ err_w
        err_t_p = R_w2p @ err_t_w

        int_lim = 0.12 if posture != "stand" else 0.08
        if t_in >= 0.35 and err_t_norm < 0.18:
            for i in range(3):
                state["int_t"][i] = _clamp(state["int_t"][i] + 0.16 * float(err_t_p[i]), -int_lim, int_lim)

        raw_cmd = [
            _clamp(float(pre_p[0]) + 0.25 * float(err_p[0]) + 0.45 * float(err_t_p[0]) + state["int_t"][0], 0.15, 0.345),
            float(pre_p[1]) + 0.45 * float(err_t_p[1]) + state["int_t"][1],
            float(pre_p[2]) + 0.45 * float(err_t_p[2]) + state["int_t"][2],
        ]
        prev_cmd = state["prev_lh_cmd"] if is_left else state["prev_rh_cmd"]
        active_cmd = _slew_hand(raw_cmd, prev_cmd, is_left, max_step=0.055)

        if is_left:
            left_hand = active_cmd
            right_hand = list(TUCK_R)
        else:
            left_hand = list(TUCK_L)
            right_hand = active_cmd

        if (err_t_norm < 0.032 and t_in >= 0.40) or t_in >= 1.55:
            state["push_offset"] = 0.085
            _enter_phase("PUSH_BUTTON")

    # ==================== PHASE: PUSH_BUTTON ====================
    if state["phase"] == "PUSH_BUTTON":
        base_vel = [0.0, 0.0]
        plan = state["press_plan"]
        is_left = (plan[0] == "left")
        cmd_heading = state["press_yaw"]
        posture = state["posture"]
        t_in = t - state["phase_t"]

        R_w2p = _compute_R_w2p(robot)
        hand_w = np.array(robot["left_hand"]["world"] if is_left else robot["right_hand"]["world"], dtype=float)
        btn_w = np.array(btn_pos, dtype=float)
        n_vec3 = np.array([nx, ny, 0.0], dtype=float)

        e_w = btn_w - hand_w
        e_n = float(e_w[0] * nx + e_w[1] * ny)
        e_t_w = np.array([e_w[0] - e_n * nx, e_w[1] - e_n * ny, e_w[2]], dtype=float)
        e_t_norm = float(np.linalg.norm(e_t_w))
        e_t_p = R_w2p @ e_t_w

        int_lim = 0.13 if posture != "stand" else 0.09
        for i in range(3):
            state["int_t"][i] = _clamp(state["int_t"][i] + 0.14 * float(e_t_p[i]), -int_lim, int_lim)

        # Advance along button normal only while perpendicularly aligned
        if e_t_norm < 0.045 or (t_in > 0.75 and e_t_norm < 0.068):
            state["push_offset"] = max(-0.095, state["push_offset"] - 0.018)

        p_face = R_w2p @ (btn_w - np.array(pos, dtype=float)) + 0.45 * e_t_p + np.array(state["int_t"], dtype=float)
        dir_in_p = R_w2p @ (-n_vec3)
        s_des = -state["push_offset"]

        ray_cmd, clamped, hit_x_hi, hit_z_lo = _ray_clamp_hand(p_face, dir_in_p, s_des, is_left)
        prev_cmd = state["prev_lh_cmd"] if is_left else state["prev_rh_cmd"]
        active_cmd = _slew_hand(ray_cmd, prev_cmd, is_left, max_step=0.050)

        if is_left:
            left_hand = active_cmd
            right_hand = list(TUCK_R)
        else:
            left_hand = list(TUCK_L)
            right_hand = active_cmd

        # In-place yaw nudge if standing x-reach saturates near 0.40 m
        if posture == "stand" and hit_x_hi and (not state["yaw_nudged"]) and t_in >= 0.90:
            nudge = -0.11 if is_left else 0.11
            cand_yaw = _wrap_angle(state["press_yaw"] + nudge)
            ok, _ = _pose_clearance(pos_xy, cand_yaw, plan[0], "stand", panel, wall)
            if ok:
                state["press_yaw"] = cand_yaw
                cmd_heading = cand_yaw
            state["yaw_nudged"] = True

        max_push_t = 3.3 if state["yaw_nudged"] else 2.6
        if t_in >= max_push_t:
            z_short = (btn_pos[2] - float(hand_w[2]) < -0.04) and hit_z_lo
            if z_short and posture == "stand":
                state["force_squat"] = True
            elif z_short and posture == "squat":
                state["force_kneel"] = True
            elif hit_x_hi or clamped:
                state["reach_tighten"] = min(4, state["reach_tighten"] + 1)
                state["prefer_hand"] = None
            else:
                state["prefer_hand"] = "right" if is_left else "left"
                state["reach_tighten"] = min(4, state["reach_tighten"] + 1)
            state["retract_sub"] = "RETRACT"
            _enter_phase("RETRACT_RECOVER")

    # ==================== PHASE: RETRACT_RECOVER ====================
    if state["phase"] == "RETRACT_RECOVER":
        base_vel = [0.0, 0.0]
        cmd_heading = state["press_yaw"]
        t_in = t - state["phase_t"]

        if state["retract_sub"] == "RETRACT":
            posture = state["posture"]
            left_hand = _slew_hand(TUCK_L, state["prev_lh_cmd"], True, max_step=0.055)
            right_hand = _slew_hand(TUCK_R, state["prev_rh_cmd"], False, max_step=0.055)
            retracted = (
                lh_p[0] < 0.21
                and rh_p[0] < 0.21
                and math.hypot(left_hand[0] - TUCK_L[0], left_hand[1] - TUCK_L[1]) < 0.02
                and math.hypot(right_hand[0] - TUCK_R[0], right_hand[1] - TUCK_R[1]) < 0.02
            )
            if retracted or t_in >= 1.2:
                state["retract_sub"] = "RISE"
                state["phase_t"] = t
        else:
            posture = "stand"
            state["posture"] = "stand"
            left_hand = list(TUCK_L)
            right_hand = list(TUCK_R)
            if (pos[2] > 0.73 and t_in >= 0.45) or t_in >= 2.0:
                _enter_phase("APPROACH_PANEL")
                _enter_app_sub("SETTLE")

    # Never walk while squatting or kneeling
    if posture != "stand":
        base_vel = [0.0, 0.0]

    # Enforce valid walking velocity range
    v_mag = math.hypot(base_vel[0], base_vel[1])
    if v_mag < 0.05:
        base_vel = [0.0, 0.0]
    else:
        clamped_mag = _clamp(v_mag, 0.40, 0.80)
        base_vel = [
            float(base_vel[0] * clamped_mag / v_mag),
            float(base_vel[1] * clamped_mag / v_mag),
        ]

    # Save commanded hand poses for smooth slewing
    state["prev_lh_cmd"] = list(left_hand)
    state["prev_rh_cmd"] = list(right_hand)

    action = {
        "base_velocity": base_vel,
        "heading": float(_wrap_angle(cmd_heading)),
        "left_hand": [float(left_hand[0]), float(left_hand[1]), float(left_hand[2])],
        "right_hand": [float(right_hand[0]), float(right_hand[1]), float(right_hand[2])],
        "posture": posture,
    }
    return action, state
