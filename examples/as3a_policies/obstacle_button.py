import math
import numpy as np

TUCK_L = [0.15, 0.22, -0.10]
TUCK_R = [0.15, -0.22, -0.10]


def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _clamp_hand(p, side):
    x = _clamp(float(p[0]), 0.15, 0.40)
    if side == "left":
        y = _clamp(float(p[1]), -0.05, 0.35)
    else:
        y = _clamp(float(p[1]), -0.35, 0.05)
    z = _clamp(float(p[2]), -0.15, 0.28)
    return [x, y, z]


def _slew_hand(target, prev, side, max_step=0.05):
    t = np.array(_clamp_hand(target, side), dtype=float)
    p = np.array(prev, dtype=float)
    diff = t - p
    dist = float(np.linalg.norm(diff))
    if dist > max_step and dist > 1e-9:
        out = p + diff * (max_step / dist)
    else:
        out = t
    return _clamp_hand(out, side)


def _box_dist_and_normal(pt_xy, box):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    yaw = float(box["yaw"])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    c, s = math.cos(yaw), math.sin(yaw)
    dx = float(pt_xy[0]) - cx
    dy = float(pt_xy[1]) - cy
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    qx = _clamp(lx, -hx, hx)
    qy = _clamp(ly, -hy, hy)
    rx = lx - qx
    ry = ly - qy
    d = math.hypot(rx, ry)
    if d > 1e-9:
        nlx, nly = rx / d, ry / d
        nx = c * nlx - s * nly
        ny = s * nlx + c * nly
        return d, np.array([nx, ny], dtype=float)
    pen_x = hx - abs(lx)
    pen_y = hy - abs(ly)
    if pen_x < pen_y:
        nlx = 1.0 if lx >= 0.0 else -1.0
        nly = 0.0
        d_neg = -pen_x
    else:
        nlx = 0.0
        nly = 1.0 if ly >= 0.0 else -1.0
        d_neg = -pen_y
    nx = c * nlx - s * nly
    ny = s * nlx + c * nly
    return d_neg, np.array([nx, ny], dtype=float)


def _box_dist_grid(X, Y, box):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    yaw = float(box["yaw"])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    c, s = math.cos(yaw), math.sin(yaw)
    dx = X - cx
    dy = Y - cy
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    qx = np.clip(lx, -hx, hx)
    qy = np.clip(ly, -hy, hy)
    rx = lx - qx
    ry = ly - qy
    d_out = np.hypot(rx, ry)
    inside = d_out <= 1e-9
    if np.any(inside):
        pen = np.minimum(hx - np.abs(lx), hy - np.abs(ly))
        d_out = np.where(inside, -pen, d_out)
    return d_out


def _box_corners_xy(box):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    yaw = float(box["yaw"])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            pts.append((cx + c * sx - s * sy, cy + s * sx + c * sy))
    return pts


def _segment_min_clearance(p0, p1, boxes, step=0.06):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n_steps = max(2, int(math.ceil(dist / step)) + 1)
    min_c = 1e9
    for k in range(n_steps):
        u = k / float(n_steps - 1)
        pt = p0 + u * (p1 - p0)
        for box in boxes:
            d, _ = _box_dist_and_normal(pt, box)
            if d < min_c:
                min_c = d
    return min_c


def _heappush(heap, item):
    heap.append(item)
    idx = len(heap) - 1
    while idx > 0:
        parent = (idx - 1) >> 1
        if heap[idx][0] < heap[parent][0]:
            heap[idx], heap[parent] = heap[parent], heap[idx]
            idx = parent
        else:
            break


def _heappop(heap):
    top = heap[0]
    last = heap.pop()
    if heap:
        heap[0] = last
        n = len(heap)
        idx = 0
        while True:
            left = (idx << 1) + 1
            right = left + 1
            smallest = idx
            if left < n and heap[left][0] < heap[smallest][0]:
                smallest = left
            if right < n and heap[right][0] < heap[smallest][0]:
                smallest = right
            if smallest != idx:
                heap[idx], heap[smallest] = heap[smallest], heap[idx]
                idx = smallest
            else:
                break
    return top


def _choose_staging_point(robot_xy, obs):
    b_xy = np.array(obs["button"]["pos"][:2], dtype=float)
    n = np.array(obs["button"]["normal"][:2], dtype=float)
    n_norm = float(np.linalg.norm(n))
    n = n / max(n_norm, 1e-6)
    t_vec = np.array([-n[1], n[0]], dtype=float)
    wall = obs["wall"]
    panel = obs["panel"]

    # Prefer lateral side closer to robot arrival side while maximizing wall clearance
    rob_s = float(np.dot(robot_xy - b_xy, t_vec))
    best = None
    for min_w in (0.68, 0.55, 0.44, 0.35):
        for d in (0.85, 0.75, 0.95, 0.65, 0.55):
            for s_off in (0.28, -0.28, 0.0, 0.48, -0.48, 0.72, -0.72):
                cand = b_xy + d * n + s_off * t_vec
                dp, _ = _box_dist_and_normal(cand, panel)
                dw, _ = _box_dist_and_normal(cand, wall)
                if dp < 0.50 or dw < min_w:
                    continue
                # Score: lower is better
                cost = (
                    1.2 * abs(d - 0.82)
                    + 0.45 * abs(abs(s_off) - 0.25)
                    + 0.12 * abs(s_off - _clamp(rob_s, -0.5, 0.5))
                    - 0.60 * min(1.1, dw)
                    - 0.25 * min(0.95, dp)
                )
                if best is None or cost < best[0]:
                    best = (cost, cand)
        if best is not None:
            return best[1]
    return b_xy + 0.75 * n


def _plan_path(start_xy, goal_xy, obs):
    wall = obs["wall"]
    panel = obs["panel"]
    boxes = (wall, panel)

    # Quick direct check
    if _segment_min_clearance(start_xy, goal_xy, boxes, step=0.06) >= 0.72:
        return [np.array(goal_xy, dtype=float)], 0.72

    pts = [tuple(start_xy), tuple(goal_xy)] + _box_corners_xy(wall) + _box_corners_xy(panel)
    xs_all = [p[0] for p in pts]
    ys_all = [p[1] for p in pts]
    pad = 2.2
    xmin, xmax = min(xs_all) - pad, max(xs_all) + pad
    ymin, ymax = min(ys_all) - pad, max(ys_all) + pad

    span_x = xmax - xmin
    span_y = ymax - ymin
    res = 0.15
    while (span_x / res + 1) * (span_y / res + 1) > 3600:
        res += 0.03

    nx = max(5, int(round(span_x / res)) + 1)
    ny = max(5, int(round(span_y / res)) + 1)
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    d_wall = _box_dist_grid(X, Y, wall)
    d_panel = _box_dist_grid(X, Y, panel)
    d_obs = np.minimum(d_wall, d_panel)

    sx = int(_clamp(round((float(start_xy[0]) - xmin) / dx), 0, nx - 1))
    sy = int(_clamp(round((float(start_xy[1]) - ymin) / dy), 0, ny - 1))
    gx = int(_clamp(round((float(goal_xy[0]) - xmin) / dx), 0, nx - 1))
    gy = int(_clamp(round((float(goal_xy[1]) - ymin) / dy), 0, ny - 1))

    neighbors = (
        (-1, 0, dx),
        (1, 0, dx),
        (0, -1, dy),
        (0, 1, dy),
        (-1, -1, math.hypot(dx, dy)),
        (-1, 1, math.hypot(dx, dy)),
        (1, -1, math.hypot(dx, dy)),
        (1, 1, math.hypot(dx, dy)),
    )

    d_start = float(d_obs[sx, sy])
    d_goal = float(d_obs[gx, gy])

    for c_min in (0.72, 0.62, 0.52, 0.44, 0.36):
        passable = d_obs >= c_min
        # Allow immediate start/goal neighborhood if robot starts slightly tighter
        if d_start < c_min:
            for ix in range(max(0, sx - 2), min(nx, sx + 3)):
                for iy in range(max(0, sy - 2), min(ny, sy + 3)):
                    if d_obs[ix, iy] >= min(c_min, d_start - 0.02):
                        passable[ix, iy] = True
        if d_goal < c_min:
            passable[gx, gy] = True

        g_score = np.full((nx, ny), 1e18, dtype=float)
        parent = {}
        g_score[sx, sy] = 0.0
        heap = []
        h0 = math.hypot(xs[gx] - xs[sx], ys[gy] - ys[sy])
        _heappush(heap, (h0, 0.0, sx, sy))
        found = False

        while heap:
            _, g_cur, ix, iy = _heappop(heap)
            if g_cur > g_score[ix, iy] + 1e-9:
                continue
            if ix == gx and iy == gy:
                found = True
                break
            for ox, oy, step_len in neighbors:
                nx_i, ny_i = ix + ox, iy + oy
                if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                    continue
                if not passable[nx_i, ny_i]:
                    continue
                if ox != 0 and oy != 0:
                    if not (passable[ix + ox, iy] and passable[ix, iy + oy]):
                        continue
                c_cell = float(d_obs[nx_i, ny_i])
                pen = 0.0
                if c_cell < 0.98:
                    diff = 0.98 - c_cell
                    pen = 4.5 * diff * diff
                ng = g_cur + step_len * (1.0 + pen)
                if ng < g_score[nx_i, ny_i]:
                    g_score[nx_i, ny_i] = ng
                    parent[(nx_i, ny_i)] = (ix, iy)
                    h = math.hypot(xs[gx] - xs[nx_i], ys[gy] - ys[ny_i])
                    _heappush(heap, (ng + h, ng, nx_i, ny_i))

        if found:
            raw = []
            cur = (gx, gy)
            while cur != (sx, sy):
                raw.append(np.array([xs[cur[0]], ys[cur[1]]], dtype=float))
                cur = parent[cur]
            raw.reverse()
            if raw:
                raw[-1] = np.array(goal_xy, dtype=float)
            else:
                raw = [np.array(goal_xy, dtype=float)]

            # String-pull path while preserving clearance
            full = [np.array(start_xy, dtype=float)] + raw
            pruned = []
            i = 0
            clear_req = min(c_min, 0.72) - 0.02
            while i < len(full) - 1:
                best_j = i + 1
                for j in range(len(full) - 1, i + 1, -1):
                    if _segment_min_clearance(full[i], full[j], boxes, step=0.06) >= clear_req:
                        best_j = j
                        break
                pruned.append(full[best_j])
                i = best_j
            return pruned, c_min

    return [np.array(goal_xy, dtype=float)], 0.36


def _compute_R_w2p(obs):
    p_pos = np.array(obs["robot"]["pos"], dtype=float)
    yaw = float(obs["robot"]["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    lh_w = np.array(obs["robot"]["left_hand"]["world"], dtype=float) - p_pos
    rh_w = np.array(obs["robot"]["right_hand"]["world"], dtype=float) - p_pos
    lh_p = np.array(obs["robot"]["left_hand"]["pelvis"], dtype=float)
    rh_p = np.array(obs["robot"]["right_hand"]["pelvis"], dtype=float)
    cr_w = np.cross(lh_w, rh_w)
    cr_p = np.cross(lh_p, rh_p)
    nw_l, nw_r = float(np.linalg.norm(lh_w)), float(np.linalg.norm(rh_w))
    np_l, np_r = float(np.linalg.norm(lh_p)), float(np.linalg.norm(rh_p))
    if (
        nw_l > 0.08
        and nw_r > 0.08
        and np_l > 0.08
        and np_r > 0.08
        and float(np.linalg.norm(cr_w)) > 0.015
        and float(np.linalg.norm(cr_p)) > 0.015
    ):
        e1_w = lh_w / nw_l
        e3_w = cr_w / float(np.linalg.norm(cr_w))
        e2_w = np.cross(e3_w, e1_w)
        e1_p = lh_p / np_l
        e3_p = cr_p / float(np.linalg.norm(cr_p))
        e2_p = np.cross(e3_p, e1_p)
        R = np.column_stack((e1_p, e2_p, e3_p)) @ np.column_stack((e1_w, e2_w, e3_w)).T
        if float(np.trace(R @ R_yaw.T)) > 2.2:
            return R
    return R_yaw


def _pelvis_pt_to_world_xy(robot_xy, yaw, px, py):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([robot_xy[0] + c * px - s * py, robot_xy[1] + s * px + c * py], dtype=float)


def _body_clearance_ok(robot_xy, yaw, obs, need_squat=False, active_side=None, check_tight=True):
    panel = obs["panel"]
    wall = obs["wall"]
    b_xy = np.array(obs["button"]["pos"][:2], dtype=float)

    dp_c, _ = _box_dist_and_normal(robot_xy, panel)
    dw_c, _ = _box_dist_and_normal(robot_xy, wall)
    db_c = float(np.linalg.norm(robot_xy - b_xy))
    if dp_c < 0.295 or dw_c < 0.34 or db_c < 0.285:
        return False, 0.0
    min_margin = min(dp_c - 0.295, dw_c - 0.34)

    # Check shoulders
    for sy in (0.21, -0.21):
        pt = _pelvis_pt_to_world_xy(robot_xy, yaw, 0.02, sy)
        dp, _ = _box_dist_and_normal(pt, panel)
        dw, _ = _box_dist_and_normal(pt, wall)
        db = float(np.linalg.norm(pt - b_xy))
        if dp < 0.165 or dw < 0.22 or db < 0.155:
            return False, 0.0
        min_margin = min(min_margin, dp - 0.165, dw - 0.22)

    # Check forward knees / torso front
    kx = 0.22 if need_squat else 0.17
    k_pan_min = 0.115 if need_squat else 0.12
    for ky in (0.12, -0.12):
        pt = _pelvis_pt_to_world_xy(robot_xy, yaw, kx, ky)
        dp, _ = _box_dist_and_normal(pt, panel)
        dw, _ = _box_dist_and_normal(pt, wall)
        db = float(np.linalg.norm(pt - b_xy))
        if dp < k_pan_min or dw < 0.18 or db < k_pan_min - 0.01:
            return False, 0.0
        min_margin = min(min_margin, dp - k_pan_min, dw - 0.18)

    # Check tucked hands (idle hand at target pose, or both during turning)
    hand_min = 0.115 if check_tight else 0.075
    for side_name, hy in (("left", 0.22), ("right", -0.22)):
        if active_side is not None and side_name == active_side and not check_tight:
            continue
        pt = _pelvis_pt_to_world_xy(robot_xy, yaw, 0.15, hy)
        dp, _ = _box_dist_and_normal(pt, panel)
        dw, _ = _box_dist_and_normal(pt, wall)
        db = float(np.linalg.norm(pt - b_xy))
        if dp < hand_min or dw < 0.16 or db < hand_min - 0.01:
            return False, 0.0
        min_margin = min(min_margin, dp - hand_min, dw - 0.16)

    return True, min_margin


def _world_to_pelvis_model(pt_w, p_pos, yaw, pitch=0.0):
    v = np.asarray(pt_w, dtype=float) - np.asarray(p_pos, dtype=float)
    c, s = math.cos(yaw), math.sin(yaw)
    vx = c * v[0] + s * v[1]
    vy = -s * v[0] + c * v[1]
    vz = v[2]
    if abs(pitch) > 1e-6:
        cp, sp = math.cos(pitch), math.sin(pitch)
        # Forward pitch (nose down by +pitch): pelvis +x = cos*fwd - sin*up, pelvis +z = sin*fwd + cos*up
        px = cp * vx - sp * vz
        pz = sp * vx + cp * vz
        return np.array([px, vy, pz], dtype=float)
    return np.array([vx, vy, vz], dtype=float)


def _find_best_press_pose(robot_xy, robot_yaw, obs, need_squat, squat_shift=0.10, push_depth=0.065, x_max=0.388, prefer_side=None):
    b_pos = np.array(obs["button"]["pos"], dtype=float)
    n_xy = np.array(obs["button"]["normal"][:2], dtype=float)
    n_xy = n_xy / max(float(np.linalg.norm(n_xy)), 1e-6)
    n3 = np.array([n_xy[0], n_xy[1], 0.0], dtype=float)
    yaw_face = math.atan2(-n_xy[1], -n_xy[0])
    pz_stand = float(obs["robot"]["pos"][2])

    pre_w = b_pos + 0.09 * n3
    face_w = b_pos
    push_w = b_pos - push_depth * n3

    max_deg = 58 if need_squat else 48
    best = None

    for deg in range(-max_deg, max_deg + 1, 2):
        yaw = _wrap_pi(yaw_face + math.radians(deg))

        # Check turn sweep safety from current robot_yaw to yaw
        dyaw = _wrap_pi(yaw - robot_yaw)
        n_mid = max(1, int(math.ceil(abs(dyaw) / 0.20)))
        sweep_ok = True
        for k in range(1, n_mid):
            ym = _wrap_pi(robot_yaw + (k / float(n_mid)) * dyaw)
            ok_m, _ = _body_clearance_ok(robot_xy, ym, obs, need_squat=False, check_tight=False)
            if not ok_m:
                sweep_ok = False
                break
        if not sweep_ok:
            continue

        ok_pose, clear_m = _body_clearance_ok(robot_xy, yaw, obs, need_squat=need_squat, check_tight=True)
        if not ok_pose:
            continue

        if need_squat:
            p_press = np.array([
                robot_xy[0] - squat_shift * math.cos(yaw),
                robot_xy[1] - squat_shift * math.sin(yaw),
                0.59,
            ], dtype=float)
            pitch = math.radians(14.5)
        else:
            p_press = np.array([robot_xy[0], robot_xy[1], pz_stand], dtype=float)
            pitch = 0.0

        p_pre = _world_to_pelvis_model(pre_w, p_press, yaw, pitch)
        p_face = _world_to_pelvis_model(face_w, p_press, yaw, pitch)
        p_push = _world_to_pelvis_model(push_w, p_press, yaw, pitch)

        for side in ("left", "right"):
            y_lo, y_hi = (-0.02, 0.33) if side == "left" else (-0.33, 0.02)
            y_nom = 0.18 if side == "left" else -0.18

            if not (0.15 <= p_pre[0] <= 0.375):
                continue
            if not (0.16 <= p_face[0] <= min(0.375, x_max - 0.01)):
                continue
            if not (0.16 <= p_push[0] <= x_max):
                continue
            if not (y_lo <= p_pre[1] <= y_hi and y_lo <= p_face[1] <= y_hi and y_lo <= p_push[1] <= y_hi):
                continue
            if not (-0.135 <= p_pre[2] <= 0.265 and -0.135 <= p_face[2] <= 0.265 and -0.135 <= p_push[2] <= 0.265):
                continue

            # Prefer good forward headroom, natural shoulder lateral alignment, small yaw offset, high clearance
            x_headroom_cost = 2.2 * max(0.0, p_push[0] - 0.33)
            lat_cost = 0.9 * abs(p_face[1] - y_nom)
            yaw_cost = 0.22 * abs(math.radians(deg)) + 0.08 * abs(dyaw)
            clear_bonus = -0.8 * min(0.15, clear_m)
            side_bias = -0.04 if (prefer_side is not None and side == prefer_side) else 0.0
            score = x_headroom_cost + lat_cost + yaw_cost + clear_bonus + side_bias

            if best is None or score < best[0]:
                best = (score, side, yaw)

    if best is None:
        return None
    return best[1], best[2]


def _predict_coast(speed, d_coast_est):
    if speed < 0.08:
        return 0.0
    frac = min(1.0, (speed - 0.08) / 0.22)
    return frac * d_coast_est + 0.14 * max(0.0, speed - 0.40)


def _ray_clamp_hand(p_base, p_in_dir, s_des, side):
    y_lo, y_hi = (-0.05, 0.35) if side == "left" else (-0.35, 0.05)
    s_start = -0.11
    p_start = p_base + s_start * p_in_dir
    p_start = np.array([
        _clamp(float(p_start[0]), 0.15, 0.40),
        _clamp(float(p_start[1]), y_lo, y_hi),
        _clamp(float(p_start[2]), -0.15, 0.28),
    ], dtype=float)
    delta_s = s_des - s_start
    if delta_s <= 0.0:
        out = p_base + s_des * p_in_dir
        return _clamp_hand(out, side), False

    u_max = delta_s
    clamped = False
    # Ray-clamp on horizontal (x, y) workspace bounds so hitting x=0.40 stops along normal
    bounds = ((0.15, 0.40), (y_lo, y_hi))
    for i in (0, 1):
        di = float(p_in_dir[i])
        lo, hi = bounds[i]
        if di > 1e-6:
            u_lim = (hi - float(p_start[i])) / di
            if u_lim < u_max:
                u_max = max(0.0, u_lim)
                clamped = True
        elif di < -1e-6:
            u_lim = (lo - float(p_start[i])) / di
            if u_lim < u_max:
                u_max = max(0.0, u_lim)
                clamped = True

    out = p_start + u_max * p_in_dir
    out[2] = float(p_base[2] + s_des * p_in_dir[2])
    return _clamp_hand(out, side), clamped


def _make_walk_vel(vx, vy, min_spd=0.40, max_spd=0.65):
    spd = math.hypot(vx, vy)
    if spd < 1e-6:
        return [0.0, 0.0]
    scale = _clamp(spd, min_spd, max_spd) / spd
    return [float(vx * scale), float(vy * scale)]


def policy(obs, state):
    t = float(obs["t"])
    r_pos = np.array(obs["robot"]["pos"], dtype=float)
    r_xy = r_pos[:2]
    r_yaw = float(obs["robot"]["yaw"])
    r_vel = np.array(obs["robot"]["lin_vel"], dtype=float)
    r_spd = float(np.linalg.norm(r_vel))
    r_yaw_rate = float(obs["robot"]["yaw_rate"])

    b_pos = np.array(obs["button"]["pos"], dtype=float)
    b_xy = b_pos[:2]
    n_xy = np.array(obs["button"]["normal"][:2], dtype=float)
    n_xy = n_xy / max(float(np.linalg.norm(n_xy)), 1e-6)
    n3 = np.array([n_xy[0], n_xy[1], 0.0], dtype=float)
    t_xy = np.array([-n_xy[1], n_xy[0]], dtype=float)
    t3 = np.array([t_xy[0], t_xy[1], 0.0], dtype=float)
    z3 = np.array([0.0, 0.0, 1.0], dtype=float)
    yaw_face = math.atan2(-n_xy[1], -n_xy[0])

    panel = obs["panel"]
    wall = obs["wall"]
    d_panel, n_panel = _box_dist_and_normal(r_xy, panel)
    d_wall, n_wall = _box_dist_and_normal(r_xy, wall)
    d_btn_n = float(np.dot(r_xy - b_xy, n_xy))
    s_btn = float(np.dot(r_xy - b_xy, t_xy))

    need_squat = bool(b_pos[2] < 0.64)
    need_kneel = bool(b_pos[2] < 0.37)

    # First-step initialization
    if not state:
        stage_xy = _choose_staging_point(r_xy, obs)
        waypoints, plan_clear = _plan_path(r_xy, stage_xy, obs)
        state["phase"] = "NAVIGATE"
        state["phase_t"] = t
        state["stage_xy"] = stage_xy
        state["waypoints"] = waypoints
        state["wp_idx"] = 0
        state["plan_clear"] = plan_clear
        state["last_plan_t"] = t
        state["progress_t"] = t
        state["progress_xy"] = r_xy.copy()
        state["lh_cmd"] = list(TUCK_L)
        state["rh_cmd"] = list(TUCK_R)
        state["heading"] = r_yaw
        state["posture"] = "stand"
        state["d_coast_est"] = 0.34
        state["squat_shift"] = 0.10
        state["d_target"] = 0.335 if need_squat else 0.355
        state["press_attempts"] = 0
        state["brake_pos"] = None
        state["brake_spd"] = 0.0
        state["move_start_t"] = None
        state["move_start_xy"] = None
        state["step_mode"] = None
        state["step_dir"] = None
        state["single_stride"] = False
        state["settle_quiet_t"] = None
        state["backup_yaw"] = r_yaw
        state["press_side"] = "left"
        state["press_yaw"] = yaw_face
        state["int_t"] = 0.0
        state["int_z"] = 0.0
        state["press_offset"] = 0.11
        state["nudge_count"] = 0
        state["sat_t"] = None
        state["pre_squat_xy"] = r_xy.copy()
        state["prev_pz"] = float(r_pos[2])

        # If robot already starts on front side near panel with clear line, go straight to SETTLE
        if d_btn_n > 0.25 and d_btn_n < 0.95 and abs(s_btn) < 0.60 and d_wall > 0.50:
            if _segment_min_clearance(r_xy, b_xy + 0.40 * n_xy, (wall,), step=0.06) >= 0.48:
                state["phase"] = "SETTLE"

    def set_phase(new_phase):
        state["phase"] = new_phase
        state["phase_t"] = t
        if new_phase == "SETTLE":
            state["settle_quiet_t"] = None
        if new_phase in ("APPROACH_FINE", "BACKUP"):
            state["move_start_t"] = None
            state["move_start_xy"] = None

    # Default outputs
    cmd_vel = [0.0, 0.0]
    cmd_heading = float(state["heading"])
    des_lh = list(TUCK_L)
    des_rh = list(TUCK_R)
    cmd_posture = str(state["posture"])
    slew_max = 0.05

    # If button already pressed, hold still and retract hand slightly
    if obs["button"]["pressed"]:
        set_phase("DONE")

    phase = state["phase"]
    dt = t - state["phase_t"]

    # ------------------------------------------------------------------
    # PHASE: DONE
    # ------------------------------------------------------------------
    if phase == "DONE":
        cmd_vel = [0.0, 0.0]
        cmd_heading = r_yaw
        des_lh = list(TUCK_L)
        des_rh = list(TUCK_R)
        cmd_posture = state["posture"]

    # ------------------------------------------------------------------
    # PHASE: NAVIGATE (Global A* transit around wall and panel to stage_xy)
    # ------------------------------------------------------------------
    elif phase == "NAVIGATE":
        cmd_posture = "stand"
        stage_xy = state["stage_xy"]
        waypoints = state["waypoints"]
        wp_idx = state["wp_idx"]

        # Wait briefly if starting close to an obstacle so hands tuck before moving
        lh_p = obs["robot"]["left_hand"]["pelvis"]
        rh_p = obs["robot"]["right_hand"]["pelvis"]
        if t < 0.5 and min(d_wall, d_panel) < 0.65 and max(lh_p[0], rh_p[0]) > 0.21:
            cmd_vel = [0.0, 0.0]
            cmd_heading = r_yaw
        else:
            # Replan if stuck or far off path
            if float(np.linalg.norm(r_xy - state["progress_xy"])) > 0.20:
                state["progress_xy"] = r_xy.copy()
                state["progress_t"] = t
            need_replan = (t - state["progress_t"] > 2.5) and (t - state["last_plan_t"] > 1.2)
            if not need_replan and wp_idx < len(waypoints) and (t - state["last_plan_t"] > 1.5):
                if float(np.linalg.norm(r_xy - waypoints[wp_idx])) > 2.2:
                    need_replan = True
            if need_replan:
                stage_xy = _choose_staging_point(r_xy, obs)
                waypoints, plan_clear = _plan_path(r_xy, stage_xy, obs)
                state["stage_xy"] = stage_xy
                state["waypoints"] = waypoints
                state["wp_idx"] = 0
                state["plan_clear"] = plan_clear
                state["last_plan_t"] = t
                state["progress_t"] = t
                state["progress_xy"] = r_xy.copy()
                wp_idx = 0

            # Advance waypoints smoothly without cutting corners
            while wp_idx < len(waypoints) - 1:
                wp = waypoints[wp_idx]
                d_wp = float(np.linalg.norm(wp - r_xy))
                if d_wp < 0.22:
                    wp_idx += 1
                elif d_wp < 0.42:
                    clear_next = _segment_min_clearance(r_xy, waypoints[wp_idx + 1], (wall, panel), step=0.06)
                    if clear_next >= min(state["plan_clear"], 0.68) - 0.04:
                        wp_idx += 1
                    else:
                        break
                else:
                    break
            state["wp_idx"] = wp_idx

            target_wp = waypoints[min(wp_idx, len(waypoints) - 1)]
            is_final_wp = (wp_idx >= len(waypoints) - 1)
            to_wp = target_wp - r_xy
            dist_wp = float(np.linalg.norm(to_wp))
            dir_wp = to_wp / max(dist_wp, 1e-6)

            # Check arrival at staging point with coast prediction
            dist_stage = float(np.linalg.norm(stage_xy - r_xy))
            v_to_stage = float(np.dot(r_vel, (stage_xy - r_xy) / max(dist_stage, 1e-6)))
            coast_stage = _predict_coast(r_spd, state["d_coast_est"]) * (max(0.0, v_to_stage) / max(r_spd, 1e-3)) if r_spd > 0.08 else 0.0
            stage_clear = _segment_min_clearance(r_xy, stage_xy, (wall, panel), step=0.06) >= 0.42

            if is_final_wp and (
                dist_stage <= 0.22
                or (r_spd > 0.14 and dist_stage - coast_stage <= 0.14 and stage_clear)
                or (d_btn_n > 0.34 and d_btn_n < 0.88 and abs(s_btn) < 0.48 and d_wall > 0.55 and dist_stage < 0.42)
            ):
                cmd_vel = [0.0, 0.0]
                cmd_heading = r_yaw
                state["brake_pos"] = r_xy.copy()
                state["brake_spd"] = r_spd
                set_phase("SETTLE")
            else:
                # Heading: face travel direction while far, transition toward button face near stage
                if is_final_wp and dist_stage < 0.65:
                    cmd_heading = yaw_face
                else:
                    cmd_heading = math.atan2(dir_wp[1], dir_wp[0])

                heading_err = abs(_wrap_pi(cmd_heading - r_yaw))
                min_d = min(d_wall, d_panel)

                # Speed selection (OB29, OB36)
                if min_d < 0.72 or dist_wp < 0.60 or heading_err > 0.45:
                    des_spd = 0.42
                elif min_d < 1.05 or dist_wp < 1.05:
                    des_spd = 0.52
                else:
                    des_spd = 0.65

                v_des = dir_wp * des_spd

                # Predictive obstacle shield against BOTH wall and panel (OB01, OB29)
                shield_active = False
                for box, d_cur, n_out in ((wall, d_wall, n_wall), (panel, d_panel, n_panel)):
                    d_pred, _ = _box_dist_and_normal(r_xy + 0.42 * r_vel, box)
                    v_into_meas = -float(np.dot(r_vel, n_out))
                    v_into_des = -float(np.dot(v_des, n_out))

                    if d_cur < 0.44:
                        v_des = 0.44 * n_out
                        shield_active = True
                        break
                    elif d_pred < 0.48 and v_into_meas > 0.08:
                        if d_cur < 0.56:
                            # Push away + tangential
                            v_tan = v_des - float(np.dot(v_des, n_out)) * n_out
                            v_des = v_tan + 0.35 * n_out
                        else:
                            # Strip inward component
                            if v_into_des > 0.0:
                                v_des = v_des + v_into_des * n_out + 0.12 * n_out
                        shield_active = True
                    elif d_cur < 0.60 and v_into_des > 0.0:
                        v_des = v_des + v_into_des * n_out + 0.08 * n_out

                if shield_active and float(np.linalg.norm(v_des)) < 0.15:
                    cmd_vel = [0.0, 0.0]
                else:
                    cmd_vel = _make_walk_vel(v_des[0], v_des[1], 0.40, des_spd)

    # ------------------------------------------------------------------
    # PHASE: SETTLE (Come to full rest, calibrate coast, decide next action)
    # ------------------------------------------------------------------
    elif phase == "SETTLE":
        cmd_vel = [0.0, 0.0]
        cmd_posture = "stand"
        # Hold heading steady while coasting; once slow, turn toward button face if safe
        if r_spd < 0.08 and d_panel >= 0.32 and d_wall >= 0.36:
            cmd_heading = yaw_face
        else:
            cmd_heading = r_yaw

        if r_spd < 0.055 and abs(r_yaw_rate) < 0.12:
            if state["settle_quiet_t"] is None:
                state["settle_quiet_t"] = t
        else:
            state["settle_quiet_t"] = None

        settled = (
            (state["settle_quiet_t"] is not None and (t - state["settle_quiet_t"]) >= 0.25)
            or dt >= 1.7
        )

        if settled:
            # Online coast calibration (OB10, OB25)
            if state["brake_pos"] is not None and state["brake_spd"] > 0.22:
                obs_coast = float(np.linalg.norm(r_xy - state["brake_pos"]))
                if 0.08 < obs_coast < 0.65:
                    state["d_coast_est"] = _clamp(0.60 * state["d_coast_est"] + 0.40 * obs_coast, 0.22, 0.46)
            state["brake_pos"] = None
            state["brake_spd"] = 0.0

            # 1) Safety: too close to panel or button -> back straight out
            if d_panel < 0.305 or d_btn_n < 0.295:
                state["backup_yaw"] = r_yaw
                set_phase("BACKUP")
            # 2) If somehow behind/far from panel or wall blocks direct approach -> replan NAVIGATE
            elif d_btn_n < 0.15 or d_btn_n > 1.35 or abs(s_btn) > 0.95:
                stage_xy = _choose_staging_point(r_xy, obs)
                waypoints, plan_clear = _plan_path(r_xy, stage_xy, obs)
                state["stage_xy"] = stage_xy
                state["waypoints"] = waypoints
                state["wp_idx"] = 0
                state["plan_clear"] = plan_clear
                state["last_plan_t"] = t
                state["progress_t"] = t
                state["progress_xy"] = r_xy.copy()
                set_phase("NAVIGATE")
            else:
                # 3) Check if button is already reachable in place! (OB02, OB10, OB15)
                attempts = state["press_attempts"]
                prefer_side = None
                if attempts > 0:
                    prefer_side = "right" if state["press_side"] == "left" else "left"
                x_lim = 0.388 if attempts == 0 else 0.396
                p_dep = 0.065 if attempts == 0 else 0.055
                pose = _find_best_press_pose(
                    r_xy, r_yaw, obs, need_squat,
                    squat_shift=state["squat_shift"],
                    push_depth=p_dep,
                    x_max=x_lim,
                    prefer_side=prefer_side,
                )
                if pose is None and d_btn_n <= state["d_target"] + 0.055 and abs(s_btn) <= 0.24:
                    # Try relaxed margin before taking another close step
                    pose = _find_best_press_pose(
                        r_xy, r_yaw, obs, need_squat,
                        squat_shift=state["squat_shift"],
                        push_depth=0.048,
                        x_max=0.398,
                        prefer_side=prefer_side,
                    )

                if pose is not None:
                    state["press_side"], state["press_yaw"] = pose
                    set_phase("TURN_TO_PRESS")
                else:
                    # 4) Plan next fine approach step
                    set_phase("APPROACH_FINE")

    # ------------------------------------------------------------------
    # PHASE: BACKUP (Step straight away from panel along +n when too close)
    # ------------------------------------------------------------------
    elif phase == "BACKUP":
        cmd_posture = "stand"
        cmd_heading = float(state["backup_yaw"])  # Hold heading fixed while close (OB14)

        if state["move_start_t"] is None:
            state["move_start_t"] = t
            state["move_start_xy"] = r_xy.copy()
        move_dt = t - state["move_start_t"]
        moved = float(np.linalg.norm(r_xy - state["move_start_xy"]))
        v_out = float(np.dot(r_vel, n_xy))
        stepped = (move_dt >= 0.20 and r_spd >= 0.14 and moved >= 0.06) or move_dt >= 1.3

        # Guard against backing into the wall!
        dw_pred, _ = _box_dist_and_normal(r_xy + 0.45 * r_vel, wall)
        v_into_wall = -float(np.dot(r_vel, n_wall))
        wall_stop = (d_wall < 0.42) or (dw_pred < 0.44 and v_into_wall > 0.06)

        if wall_stop or (stepped and (d_panel + 0.50 * max(0.0, v_out) >= 0.44 or d_panel >= 0.44)) or move_dt >= 2.2:
            cmd_vel = [0.0, 0.0]
            state["brake_pos"] = r_xy.copy()
            state["brake_spd"] = r_spd
            set_phase("SETTLE")
        else:
            # Blend slight tangential escape if wall is directly behind
            v_dir = n_xy.copy()
            if d_wall < 0.55 and float(np.dot(n_xy, n_wall)) < -0.3:
                v_dir = n_xy + 0.7 * n_wall
            cmd_vel = _make_walk_vel(v_dir[0], v_dir[1], 0.41, 0.44)

    # ------------------------------------------------------------------
    # PHASE: APPROACH_FINE (Oblique / parallel precision positioning)
    # ------------------------------------------------------------------
    elif phase == "APPROACH_FINE":
        cmd_posture = "stand"
        cmd_heading = yaw_face

        # Turn in place first if not roughly facing the button (OB01, OB34)
        if state["move_start_t"] is None and abs(_wrap_pi(r_yaw - yaw_face)) > 0.34:
            cmd_vel = [0.0, 0.0]
        else:
            d_target = float(state["d_target"])
            rem_n = d_btn_n - d_target

            if state["move_start_t"] is None:
                state["move_start_t"] = t
                state["move_start_xy"] = r_xy.copy()

                # Choose step mode: parallel lateral shift vs oblique inward vs straight runway
                if rem_n <= 0.045 and abs(s_btn) > 0.16:
                    t_sign = -1.0 if s_btn > 0.0 else 1.0
                    # Check wall clearance along t_sign * t_xy
                    dw_t, _ = _box_dist_and_normal(r_xy + 0.40 * t_sign * t_xy, wall)
                    if dw_t >= 0.45:
                        v_n = 0.05 if d_panel < 0.34 else (-0.04 if rem_n > 0.015 else 0.0)
                        v_t = math.sqrt(max(0.0, 0.41 * 0.41 - v_n * v_n))
                        state["step_dir"] = v_n * n_xy + (t_sign * v_t) * t_xy
                        state["step_mode"] = "parallel"
                        state["single_stride"] = (abs(s_btn) < 0.24)
                    else:
                        state["backup_yaw"] = r_yaw
                        set_phase("BACKUP")
                        state["step_dir"] = None
                else:
                    # Need inward progress (rem_n > 0.045, or small nudge when pose wasn't found)
                    if abs(s_btn) > 0.08:
                        t_sign = -1.0 if s_btn > 0.0 else 1.0
                    else:
                        dw_p, _ = _box_dist_and_normal(r_xy + 0.45 * t_xy, wall)
                        dw_m, _ = _box_dist_and_normal(r_xy - 0.45 * t_xy, wall)
                        t_sign = 1.0 if dw_p >= dw_m else -1.0

                    dw_choice, _ = _box_dist_and_normal(r_xy + 0.42 * t_sign * t_xy, wall)
                    if dw_choice < 0.46:
                        # Try opposite tangential side
                        dw_alt, _ = _box_dist_and_normal(r_xy - 0.42 * t_sign * t_xy, wall)
                        if dw_alt >= 0.46:
                            t_sign = -t_sign
                            dw_choice = dw_alt

                    if dw_choice >= 0.46:
                        # Oblique approach (OB13, OB21, OB23, OB30)
                        if rem_n > 0.36:
                            v_n = -0.25
                        elif rem_n > 0.22:
                            v_n = -0.18
                        elif rem_n > 0.12:
                            v_n = -0.13
                        else:
                            v_n = -0.095
                        v_t = math.sqrt(max(0.0, 0.41 * 0.41 - v_n * v_n))
                        state["step_dir"] = v_n * n_xy + (t_sign * v_t) * t_xy
                        state["step_mode"] = "oblique"
                        state["single_stride"] = (rem_n <= 0.15)
                    else:
                        # Lateral space blocked on both sides -> straight runway approach (OB10)
                        if d_btn_n < 0.72 and rem_n > 0.04:
                            state["backup_yaw"] = r_yaw
                            set_phase("BACKUP")
                            state["step_dir"] = None
                        else:
                            state["step_dir"] = -0.40 * n_xy
                            state["step_mode"] = "straight"
                            state["single_stride"] = False

            if state["phase"] == "APPROACH_FINE" and state["step_dir"] is not None:
                move_dt = t - state["move_start_t"]
                moved = float(np.linalg.norm(r_xy - state["move_start_xy"]))
                v_in = float(np.dot(r_vel, -n_xy))
                v_t_meas = float(np.dot(r_vel, t_xy))

                coast_tot = _predict_coast(r_spd, state["d_coast_est"])
                coast_in = max(
                    0.62 * max(0.0, v_in),
                    coast_tot * (max(0.0, v_in) / max(r_spd, 1e-3)) if r_spd > 0.08 else 0.0,
                )
                s_pred = s_btn + 0.52 * v_t_meas

                # Hard safety brake against panel & wall (always active!)
                dw_pred, _ = _box_dist_and_normal(r_xy + 0.45 * r_vel, wall)
                v_into_wall = -float(np.dot(r_vel, n_wall))
                safety_brake = (
                    d_panel <= 0.312
                    or d_btn_n <= 0.305
                    or (v_in > 0.05 and (d_panel - coast_in <= 0.315 or d_btn_n - coast_in <= 0.308))
                    or d_wall <= 0.42
                    or (v_into_wall > 0.06 and dw_pred <= 0.44)
                )

                # Motion-gated step completion (OB13, OB25, OB32, OB38)
                stepped = (move_dt >= 0.20 and r_spd >= 0.14 and moved >= 0.065) or move_dt >= 1.35

                target_brake = False
                if stepped:
                    if state["single_stride"]:
                        target_brake = (moved >= 0.075 and r_spd >= 0.14) or move_dt >= 1.15
                    elif state["step_mode"] == "parallel":
                        t_cmd_sign = 1.0 if float(np.dot(state["step_dir"], t_xy)) >= 0.0 else -1.0
                        target_brake = (
                            abs(s_pred) <= 0.10
                            or (s_pred * t_cmd_sign > 0.05)
                            or move_dt >= 1.8
                        )
                    else:
                        t_cmd_sign = 1.0 if float(np.dot(state["step_dir"], t_xy)) >= 0.0 else -1.0
                        target_brake = (
                            (v_in > 0.04 and d_btn_n - coast_in <= d_target + 0.015)
                            or (d_btn_n <= d_target + 0.02 and abs(s_pred) <= 0.22)
                            or (abs(s_pred) > 0.34 and s_btn * t_cmd_sign > 0.0)
                            or move_dt >= 2.2
                        )

                if safety_brake or target_brake:
                    cmd_vel = [0.0, 0.0]
                    state["brake_pos"] = r_xy.copy()
                    state["brake_spd"] = r_spd
                    set_phase("SETTLE")
                else:
                    v_cmd = state["step_dir"]
                    cmd_vel = _make_walk_vel(v_cmd[0], v_cmd[1], 0.40, 0.42)

    # ------------------------------------------------------------------
    # PHASE: TURN_TO_PRESS (Rotate in place to optimal angled heading)
    # ------------------------------------------------------------------
    elif phase == "TURN_TO_PRESS":
        cmd_vel = [0.0, 0.0]
        cmd_posture = "stand"
        cmd_heading = float(state["press_yaw"])
        yaw_err = abs(_wrap_pi(r_yaw - cmd_heading))
        lh_p = obs["robot"]["left_hand"]["pelvis"]
        rh_p = obs["robot"]["right_hand"]["pelvis"]
        hands_tucked = (lh_p[0] < 0.205 and rh_p[0] < 0.205)

        if d_panel < 0.295 or d_btn_n < 0.285:
            state["backup_yaw"] = r_yaw
            set_phase("BACKUP")
        elif ((yaw_err < 0.045 and abs(r_yaw_rate) < 0.09 and r_spd < 0.05) or dt >= 2.2) and (hands_tucked or dt >= 1.2):
            state["int_t"] = 0.0
            state["int_z"] = 0.03 if need_squat else 0.0
            state["press_offset"] = 0.11
            state["nudge_count"] = 0
            state["sat_t"] = None
            if need_squat:
                state["pre_squat_xy"] = r_xy.copy()
                state["prev_pz"] = float(r_pos[2])
                set_phase("SQUAT_DOWN")
            else:
                set_phase("PRE_ALIGN")

    # ------------------------------------------------------------------
    # PHASE: SQUAT_DOWN (Lower posture with hands explicitly tucked! OB05/OB09)
    # ------------------------------------------------------------------
    elif phase == "SQUAT_DOWN":
        cmd_vel = [0.0, 0.0]
        cmd_heading = float(state["press_yaw"])
        cmd_posture = "kneel" if need_kneel else "squat"
        des_lh = list(TUCK_L)
        des_rh = list(TUCK_R)

        pz = float(r_pos[2])
        dpz = abs(pz - float(state["prev_pz"]))
        state["prev_pz"] = pz

        target_low = 0.54 if need_kneel else 0.66
        if (dt >= 1.1 and pz < target_low and dpz < 0.006) or dt >= 2.5:
            # Measure actual backward shift along heading (OB03)
            fwd = np.array([math.cos(r_yaw), math.sin(r_yaw)], dtype=float)
            shift_meas = float(np.dot(state["pre_squat_xy"] - r_xy, fwd))
            if 0.02 < shift_meas < 0.20:
                state["squat_shift"] = _clamp(0.5 * state["squat_shift"] + 0.5 * shift_meas, 0.05, 0.16)
            set_phase("PRE_ALIGN")

    # ------------------------------------------------------------------
    # PHASE: PRE_ALIGN (Hover hand in front of button and align laterally/vertically)
    # ------------------------------------------------------------------
    elif phase == "PRE_ALIGN":
        cmd_vel = [0.0, 0.0]
        cmd_heading = float(state["press_yaw"])
        cmd_posture = ("kneel" if need_kneel else "squat") if need_squat else "stand"
        slew_max = 0.045

        side = state["press_side"]
        h_w = np.array(obs["robot"][side + "_hand"]["world"], dtype=float)
        R_w2p = _compute_R_w2p(obs)

        err_t = float(np.dot(b_pos - h_w, t3))
        err_z = float(b_pos[2] - h_w[2])
        err_n = float(np.dot(h_w - b_pos, n3))
        err_perp = math.hypot(err_t, err_z)

        if dt >= 0.35 and err_perp < 0.16:
            state["int_t"] = _clamp(state["int_t"] + 0.22 * err_t, -0.09, 0.09)
            state["int_z"] = _clamp(state["int_z"] + 0.22 * err_z, -0.08, 0.14)

        hover_dist = 0.11
        tgt_w = (
            b_pos
            + hover_dist * n3
            + (0.42 * err_t + state["int_t"]) * t3
            + (0.42 * err_z + state["int_z"]) * z3
        )
        cmd_p = _clamp_hand(R_w2p @ (tgt_w - r_pos), side)

        if side == "left":
            des_lh = cmd_p
            des_rh = list(TUCK_R)
        else:
            des_rh = cmd_p
            des_lh = list(TUCK_L)

        if (abs(err_t) < 0.032 and abs(err_z) < 0.032 and err_n < 0.17 and dt >= 0.4) or (
            dt >= 1.8 and err_perp < 0.055
        ) or dt >= 2.6:
            state["press_offset"] = _clamp(min(hover_dist, err_n), 0.05, 0.11)
            state["sat_t"] = None
            set_phase("PRESS")

    # ------------------------------------------------------------------
    # PHASE: PRESS (Push straight along -normal with ray clamping & yaw nudge)
    # ------------------------------------------------------------------
    elif phase == "PRESS":
        cmd_vel = [0.0, 0.0]
        cmd_heading = float(state["press_yaw"])
        cmd_posture = ("kneel" if need_kneel else "squat") if need_squat else "stand"
        slew_max = 0.045

        side = state["press_side"]
        h_w = np.array(obs["robot"][side + "_hand"]["world"], dtype=float)
        R_w2p = _compute_R_w2p(obs)

        err_t = float(np.dot(b_pos - h_w, t3))
        err_z = float(b_pos[2] - h_w[2])
        err_perp = math.hypot(err_t, err_z)

        if err_perp < 0.14:
            state["int_t"] = _clamp(state["int_t"] + 0.20 * err_t, -0.09, 0.09)
            state["int_z"] = _clamp(state["int_z"] + 0.20 * err_z, -0.08, 0.14)

        if abs(err_t) < 0.042 and abs(err_z) < 0.042:
            state["press_offset"] = max(-0.10, state["press_offset"] - 0.017)

        base_w = (
            b_pos
            + (0.40 * err_t + state["int_t"]) * t3
            + (0.40 * err_z + state["int_z"]) * z3
        )
        p_base = R_w2p @ (base_w - r_pos)
        p_in_dir = R_w2p @ (-n3)
        cmd_p, was_clamped = _ray_clamp_hand(p_base, p_in_dir, -state["press_offset"], side)

        if side == "left":
            des_lh = cmd_p
            des_rh = list(TUCK_R)
        else:
            des_rh = cmd_p
            des_lh = list(TUCK_L)

        # Standing in-place yaw nudge if forward x saturates (OB02)
        if cmd_p[0] >= 0.394 or was_clamped:
            if state["sat_t"] is None:
                state["sat_t"] = t
            if (not need_squat) and state["nudge_count"] < 2 and (t - state["sat_t"]) >= 0.55:
                step_yaw = -0.11 if side == "left" else 0.11
                cand_yaw = _wrap_pi(state["press_yaw"] + step_yaw)
                if abs(_wrap_pi(cand_yaw - yaw_face)) <= 0.62:
                    ok_n, _ = _body_clearance_ok(r_xy, cand_yaw, obs, need_squat=False, active_side=side, check_tight=True)
                    if ok_n:
                        state["press_yaw"] = cand_yaw
                        cmd_heading = cand_yaw
                        state["sat_t"] = t
                state["nudge_count"] += 1
        else:
            state["sat_t"] = None

        # Retry if saturated or timed out without pressing
        sat_timeout = (state["sat_t"] is not None) and ((t - state["sat_t"]) >= 1.25)
        if dt >= 3.8 or sat_timeout:
            state["press_attempts"] += 1
            state["d_target"] = max(0.315, min(state["d_target"] - 0.025, d_btn_n - 0.025))
            set_phase("RETRACT")

    # ------------------------------------------------------------------
    # PHASE: RETRACT (Pull active hand straight back along +n, then tuck)
    # ------------------------------------------------------------------
    elif phase == "RETRACT":
        cmd_vel = [0.0, 0.0]
        cmd_heading = float(state["press_yaw"])
        cmd_posture = ("kneel" if need_kneel else "squat") if need_squat else "stand"
        slew_max = 0.045

        side = state["press_side"]
        h_w = np.array(obs["robot"][side + "_hand"]["world"], dtype=float)
        h_p = obs["robot"][side + "_hand"]["pelvis"]
        err_n = float(np.dot(h_w - b_pos, n3))

        if dt < 0.6 and err_n < 0.09:
            R_w2p = _compute_R_w2p(obs)
            back_w = b_pos + 0.13 * n3
            cmd_p = _clamp_hand(R_w2p @ (back_w - r_pos), side)
            if side == "left":
                des_lh = cmd_p
                des_rh = list(TUCK_R)
            else:
                des_rh = cmd_p
                des_lh = list(TUCK_L)
        else:
            des_lh = list(TUCK_L)
            des_rh = list(TUCK_R)
            if (h_p[0] < 0.205 and dt >= 0.5) or dt >= 1.5:
                if cmd_posture != "stand":
                    set_phase("STAND_UP")
                else:
                    set_phase("SETTLE")

    # ------------------------------------------------------------------
    # PHASE: STAND_UP (Rise back to standing with hands tucked! OB09)
    # ------------------------------------------------------------------
    elif phase == "STAND_UP":
        cmd_vel = [0.0, 0.0]
        cmd_heading = float(state["press_yaw"])
        cmd_posture = "stand"
        des_lh = list(TUCK_L)
        des_rh = list(TUCK_R)

        if (float(r_pos[2]) > 0.73 and dt >= 1.0) or dt >= 2.4:
            set_phase("SETTLE")

    # Slew-limit and persist hand commands (never leave hands None!)
    lh_out = _slew_hand(des_lh, state["lh_cmd"], "left", max_step=slew_max)
    rh_out = _slew_hand(des_rh, state["rh_cmd"], "right", max_step=slew_max)
    state["lh_cmd"] = lh_out
    state["rh_cmd"] = rh_out
    state["heading"] = cmd_heading
    state["posture"] = cmd_posture

    action = {
        "base_velocity": [float(cmd_vel[0]), float(cmd_vel[1])],
        "heading": float(cmd_heading),
        "left_hand": [float(lh_out[0]), float(lh_out[1]), float(lh_out[2])],
        "right_hand": [float(rh_out[0]), float(rh_out[1]), float(rh_out[2])],
        "posture": str(cmd_posture),
    }
    return action, state
