import math
import numpy as np


TUCK_L = [0.15, 0.22, -0.12]
TUCK_R = [0.15, -0.22, -0.12]
TUCK_SQUAT_L = [0.15, 0.22, -0.10]
TUCK_SQUAT_R = [0.15, -0.22, -0.10]
PUSH_HIGH_L = [0.15, 0.26, 0.20]
PUSH_HIGH_R = [0.15, -0.26, 0.20]

PUSH_OFFSETS = (
    (0.0, 0.0),
    (0.0, -0.03),
    (0.0, 0.03),
    (0.03, 0.0),
    (-0.03, 0.0),
    (0.0, -0.055),
)


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _obb_sdf_normal(px, py, cx, cy, yaw, hx, hy):
    dx = px - cx
    dy = py - cy
    c = math.cos(yaw)
    s = math.sin(yaw)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    qx = _clamp(lx, -hx, hx)
    qy = _clamp(ly, -hy, hy)
    rx = lx - qx
    ry = ly - qy
    if rx != 0.0 or ry != 0.0:
        dist = math.hypot(rx, ry)
        nlx = rx / dist
        nly = ry / dist
    else:
        ex = hx - abs(lx)
        ey = hy - abs(ly)
        if ex < ey:
            dist = -ex
            nlx = 1.0 if lx >= 0.0 else -1.0
            nly = 0.0
        else:
            dist = -ey
            nlx = 0.0
            nly = 1.0 if ly >= 0.0 else -1.0
    nx = c * nlx - s * nly
    ny = s * nlx + c * nly
    return dist, nx, ny


def _pt_aabb_dist(x, y, hx, hy):
    return math.hypot(max(0.0, abs(x) - hx), max(0.0, abs(y) - hy))


def _pt_seg_dist(px, py, x1, y1, x2, y2):
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / l2
    t = _clamp(t, 0.0, 1.0)
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _seg_aabb_dist(x1, y1, x2, y2, hx, hy):
    dx = x2 - x1
    dy = y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 + hx), (dx, hx - x1), (-dy, y1 + hy), (dy, hy - y1)):
        if abs(p) < 1e-12:
            if q < 0.0:
                t0 = 2.0
                break
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    t0 = 2.0
                    break
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    t0 = 2.0
                    break
                if r < t1:
                    t1 = r
    if t0 <= t1:
        return 0.0
    d = min(_pt_aabb_dist(x1, y1, hx, hy), _pt_aabb_dist(x2, y2, hx, hy))
    for cx, cy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        dc = _pt_seg_dist(cx, cy, x1, y1, x2, y2)
        if dc < d:
            d = dc
    return d


def _seg_obb_dist(ax, ay, bx, by, cx, cy, yaw, hx, hy):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dax, day = ax - cx, ay - cy
    dbx, dby = bx - cx, by - cy
    x1 = c * dax + s * day
    y1 = -s * dax + c * day
    x2 = c * dbx + s * dby
    y2 = -s * dbx + c * dby
    return _seg_aabb_dist(x1, y1, x2, y2, hx, hy)


def _panel_body_sdf(px, py, panel, btn_xy):
    pc = panel["center"]
    ph = panel["half_size"]
    d_p, _, _ = _obb_sdf_normal(px, py, pc[0], pc[1], panel["yaw"], ph[0], ph[1])
    d_b = math.hypot(px - btn_xy[0], py - btn_xy[1]) - 0.04
    return d_p if d_p < d_b else d_b


def _make_walk_vel(vx, vy, min_spd=0.40, max_spd=0.72):
    spd = math.hypot(vx, vy)
    if spd < 1e-6:
        return [0.0, 0.0]
    des = _clamp(spd, min_spd, max_spd)
    scale = des / spd
    return [vx * scale, vy * scale]


def _clamp_hand(side, target):
    x = _clamp(float(target[0]), 0.15, 0.40)
    if side == "left":
        y = _clamp(float(target[1]), -0.05, 0.35)
    else:
        y = _clamp(float(target[1]), -0.35, 0.05)
    z = _clamp(float(target[2]), -0.15, 0.28)
    return [x, y, z]


def _slew_hand(target, prev, max_step=0.045):
    if prev is None:
        return [float(target[0]), float(target[1]), float(target[2])]
    dx = target[0] - prev[0]
    dy = target[1] - prev[1]
    dz = target[2] - prev[2]
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d <= max_step or d < 1e-9:
        return [float(target[0]), float(target[1]), float(target[2])]
    sc = max_step / d
    return [prev[0] + dx * sc, prev[1] + dy * sc, prev[2] + dz * sc]


def _get_R_w2p(obs):
    rob = obs["robot"]
    p = np.array(rob["pos"], dtype=float)
    yaw = float(rob["yaw"])
    cy, sy = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])
    lh_w = np.array(rob["left_hand"]["world"], dtype=float) - p
    rh_w = np.array(rob["right_hand"]["world"], dtype=float) - p
    lh_p = np.array(rob["left_hand"]["pelvis"], dtype=float)
    rh_p = np.array(rob["right_hand"]["pelvis"], dtype=float)
    nwl = float(np.linalg.norm(lh_w))
    nwr = float(np.linalg.norm(rh_w))
    npl = float(np.linalg.norm(lh_p))
    npr = float(np.linalg.norm(rh_p))
    cr_w = np.cross(lh_w, rh_w)
    cr_p = np.cross(lh_p, rh_p)
    ncw = float(np.linalg.norm(cr_w))
    ncp = float(np.linalg.norm(cr_p))
    if nwl > 0.08 and nwr > 0.08 and npl > 0.08 and npr > 0.08 and ncw > 0.015 and ncp > 0.015:
        e1_w = lh_w / nwl
        e3_w = cr_w / ncw
        e2_w = np.cross(e3_w, e1_w)
        e1_p = lh_p / npl
        e3_p = cr_p / ncp
        e2_p = np.cross(e3_p, e1_p)
        R = np.column_stack((e1_p, e2_p, e3_p)) @ np.column_stack((e1_w, e2_w, e3_w)).T
        if np.linalg.norm(R @ lh_w - lh_p) < 0.025 and np.linalg.norm(R @ rh_w - rh_p) < 0.025:
            return R
    return R_yaw


def _ray_clamp_hand(p_base, dir_p, s_des, side):
    lo = [0.15, -0.05 if side == "left" else -0.35, -0.15]
    hi = [0.40, 0.35 if side == "left" else 0.05, 0.28]

    def _solve(base):
        t_lo, t_hi = -1e9, 1e9
        for i in range(3):
            di = float(dir_p[i])
            bi = float(base[i])
            if abs(di) < 1e-8:
                if bi < lo[i] or bi > hi[i]:
                    return None
            else:
                t1 = (lo[i] - bi) / di
                t2 = (hi[i] - bi) / di
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > t_lo:
                    t_lo = t1
                if t2 < t_hi:
                    t_hi = t2
        if t_lo <= t_hi:
            return t_lo, t_hi
        return None

    res = _solve(p_base)
    if res is not None:
        t_lo, t_hi = res
        s_use = _clamp(s_des, t_lo, t_hi)
        hit = s_des > t_hi + 0.004
        pt = [p_base[0] + s_use * dir_p[0], p_base[1] + s_use * dir_p[1], p_base[2] + s_use * dir_p[2]]
        return _clamp_hand(side, pt), hit

    # Fallback: clamp base y/z gently and solve x
    base2 = [p_base[0], _clamp(p_base[1], lo[1], hi[1]), _clamp(p_base[2], lo[2], hi[2])]
    res2 = _solve(base2)
    if res2 is not None:
        t_lo, t_hi = res2
        s_use = _clamp(s_des, t_lo, t_hi)
        hit = s_des > t_hi + 0.004
        pt = [base2[0] + s_use * dir_p[0], base2[1] + s_use * dir_p[1], base2[2] + s_use * dir_p[2]]
        return _clamp_hand(side, pt), hit

    raw = [p_base[0] + s_des * dir_p[0], p_base[1] + s_des * dir_p[1], p_base[2] + s_des * dir_p[2]]
    clamped = _clamp_hand(side, raw)
    hit = raw[0] > 0.402 or clamped[0] >= 0.398
    return clamped, hit


def _predict_coast(speed, d_coast):
    if speed < 0.08:
        return 0.0
    frac = min(1.0, (speed - 0.08) / 0.22)
    return frac * d_coast + 0.14 * max(0.0, speed - 0.40)


def _plan_waypoint(start_xy, goal_xy, obstacles):
    # obstacles: list of (cx, cy, yaw, hx, hy, margin_edge, margin_node, is_hard)
    sx, sy = float(start_xy[0]), float(start_xy[1])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])

    nodes = [(sx, sy), (gx, gy)]
    for cx, cy, yaw, hx, hy, m_edge, m_node, _ in obstacles:
        c = math.cos(yaw)
        s = math.sin(yaw)
        r = m_node
        b = 0.42 * r
        local_pts = (
            (hx + r, hy + b),
            (hx + b, hy + r),
            (-(hx + b), hy + r),
            (-(hx + r), hy + b),
            (-(hx + r), -(hy + b)),
            (-(hx + b), -(hy + r)),
            (hx + b, -(hy + r)),
            (hx + r, -(hy + b)),
        )
        for lx, ly in local_pts:
            wx = cx + c * lx - s * ly
            wy = cy + s * lx + c * ly
            ok = True
            for ocx, ocy, oyaw, ohx, ohy, om_edge, _, _ in obstacles:
                od, _, _ = _obb_sdf_normal(wx, wy, ocx, ocy, oyaw, ohx, ohy)
                if od < om_edge - 0.02:
                    ok = False
                    break
            if ok:
                nodes.append((wx, wy))

    n = len(nodes)
    start_dists = [_obb_sdf_normal(sx, sy, o[0], o[1], o[2], o[3], o[4])[0] for o in obstacles]
    goal_dists = [_obb_sdf_normal(gx, gy, o[0], o[1], o[2], o[3], o[4])[0] for o in obstacles]

    def _edge_ok(i, j):
        ax, ay = nodes[i]
        bx, by = nodes[j]
        for k, (cx, cy, yaw, hx, hy, m_edge, _, is_hard) in enumerate(obstacles):
            d_seg = _seg_obb_dist(ax, ay, bx, by, cx, cy, yaw, hx, hy)
            thresh = m_edge
            if i == 0 and start_dists[k] < m_edge:
                # Allow escaping outward from slightly inside soft margin
                d_end = _obb_sdf_normal(bx, by, cx, cy, yaw, hx, hy)[0]
                if not is_hard:
                    thresh = min(m_edge, max(0.30, start_dists[k] - 0.03))
                    if d_end < start_dists[k] - 0.02 and d_end < m_edge:
                        return False
                else:
                    thresh = min(m_edge, max(0.34, start_dists[k] - 0.01))
                    if d_end < start_dists[k] + 0.01 and d_end < m_edge:
                        return False
            if j == 1 and goal_dists[k] < m_edge and not is_hard:
                thresh = min(thresh, max(0.30, goal_dists[k] - 0.03))
            if d_seg < thresh:
                return False
        return True

    # Direct line-of-sight shortcut
    if _edge_ok(0, 1):
        return (gx, gy), True

    # O(n^2) Dijkstra (n <= 18)
    inf = 1e18
    dist = [inf] * n
    prev = [-1] * n
    used = [False] * n
    dist[0] = 0.0
    for _ in range(n):
        u = -1
        best = inf
        for i in range(n):
            if not used[i] and dist[i] < best:
                best = dist[i]
                u = i
        if u == -1 or u == 1:
            break
        used[u] = True
        ux, uy = nodes[u]
        for v in range(n):
            if used[v]:
                continue
            w = math.hypot(nodes[v][0] - ux, nodes[v][1] - uy)
            if dist[u] + w < dist[v] and _edge_ok(u, v):
                dist[v] = dist[u] + w
                prev[v] = u

    if prev[1] == -1:
        return (gx, gy), False

    path = []
    cur = 1
    while cur != -1:
        path.append(cur)
        cur = prev[cur]
    path.reverse()

    wp = nodes[path[1]]
    if len(path) >= 3 and math.hypot(wp[0] - sx, wp[1] - sy) < 0.25 and _edge_ok(0, path[2]):
        wp = nodes[path[2]]
    return wp, True


def _apply_panel_nav_shield(vx, vy, rx, ry, rvx, rvy, panel, btn_xy, margin=0.56):
    pc = panel["center"]
    ph = panel["half_size"]
    d, nx, ny = _obb_sdf_normal(rx, ry, pc[0], pc[1], panel["yaw"], ph[0], ph[1])
    px = rx + 0.45 * rvx
    py = ry + 0.45 * rvy
    dp, npx, npy = _obb_sdf_normal(px, py, pc[0], pc[1], panel["yaw"], ph[0], ph[1])

    # Also check button distance
    db = math.hypot(rx - btn_xy[0], ry - btn_xy[1]) - 0.04
    if db < d:
        d = db
        bn = max(math.hypot(rx - btn_xy[0], ry - btn_xy[1]), 1e-6)
        nx, ny = (rx - btn_xy[0]) / bn, (ry - btn_xy[1]) / bn

    orig_spd = math.hypot(vx, vy)
    orig_ux = vx / orig_spd if orig_spd > 1e-6 else 0.0
    orig_uy = vy / orig_spd if orig_spd > 1e-6 else 0.0

    if d < margin - 0.10:
        return [0.45 * nx, 0.45 * ny]

    if d < margin:
        push = _clamp(0.45 * (margin - d) / 0.10, 0.08, 0.45)
        vn = vx * nx + vy * ny
        if vn < push:
            vx += (push - vn) * nx
            vy += (push - vn) * ny
    elif dp < margin - 0.04:
        brake = _clamp(0.42 * (margin - 0.04 - dp) / 0.14, 0.0, 0.42)
        vnp = vx * npx + vy * npy
        if vnp < brake:
            vx += (brake - vnp) * npx
            vy += (brake - vnp) * npy

    if orig_spd >= 0.10 and math.hypot(vx, vy) < 0.10:
        tx, ty = -ny, nx
        if tx * orig_ux + ty * orig_uy < 0.0:
            tx, ty = -tx, -ty
        return [0.42 * tx, 0.42 * ty]

    if orig_spd >= 0.10:
        return _make_walk_vel(vx, vy, 0.40, max(0.45, orig_spd))
    return [vx, vy]


def _find_best_stance(
    rx, ry, ryaw, btn_pos, btn_n, panel, posture, squat_h, squat_shift, pref_hand=None, excl_hand=None
):
    bx, by, bz = float(btn_pos[0]), float(btn_pos[1]), float(btn_pos[2])
    nx, ny = float(btn_n[0]), float(btn_n[1])
    d_btn_face = (rx - bx) * nx + (ry - by) * ny
    if d_btn_face < 0.22 or d_btn_face > 0.56:
        return None

    d_panel_now = _panel_body_sdf(rx, ry, panel, (bx, by))
    min_pelvis_clear = 0.275 if posture == "stand" else (0.265 if posture == "squat" else 0.28)
    if d_panel_now < min_pelvis_clear:
        return None

    face_yaw = math.atan2(-ny, -nx)
    if posture == "stand":
        shift = 0.025
        pz_reach = 0.78
        pitch = 0.0
    elif posture == "squat":
        shift = squat_shift
        pz_reach = max(0.57, squat_h)
        pitch = 0.22
    else:
        shift = 0.08
        pz_reach = 0.49
        pitch = 0.24

    cp = math.cos(pitch)
    sp = math.sin(pitch)
    best = None

    for side in ("left", "right"):
        if side == excl_hand:
            continue
        y_sign = 1.0 if side == "left" else -1.0
        y_lo = 0.02 if side == "left" else -0.32
        y_hi = 0.32 if side == "left" else -0.02

        for deg in range(-54, 55, 2):
            ang = math.radians(deg)
            yaw = _wrap(face_yaw + ang)
            cy = math.cos(yaw)
            sy = math.sin(yaw)
            lx = -sy
            ly = cy

            # Standing clearance checks (shoulders, tucked hands, feet)
            s_l = _panel_body_sdf(rx + 0.21 * lx, ry + 0.21 * ly, panel, (bx, by))
            s_r = _panel_body_sdf(rx - 0.21 * lx, ry - 0.21 * ly, panel, (bx, by))
            if s_l < 0.125 or s_r < 0.125:
                continue

            th_l = _panel_body_sdf(rx + 0.15 * cy + 0.23 * lx, ry + 0.15 * sy + 0.23 * ly, panel, (bx, by))
            th_r = _panel_body_sdf(rx + 0.15 * cy - 0.23 * lx, ry + 0.15 * sy - 0.23 * ly, panel, (bx, by))
            idle_th = th_r if side == "left" else th_l
            act_th = th_l if side == "left" else th_r
            if idle_th < 0.115 or act_th < 0.095:
                continue

            ft_l = _panel_body_sdf(rx + 0.15 * cy + 0.12 * lx, ry + 0.15 * sy + 0.12 * ly, panel, (bx, by))
            ft_r = _panel_body_sdf(rx + 0.15 * cy - 0.12 * lx, ry + 0.15 * sy - 0.12 * ly, panel, (bx, by))
            if ft_l < 0.095 or ft_r < 0.095:
                continue

            # Lowered / reaching pelvis position
            prx = rx - shift * cy
            pry = ry - shift * sy
            min_clear = min(s_l, s_r, idle_th, ft_l, ft_r)

            if posture != "stand":
                kf = 0.23 if posture == "squat" else 0.26
                kn_l = _panel_body_sdf(prx + kf * cy + 0.13 * lx, pry + kf * sy + 0.13 * ly, panel, (bx, by))
                kn_r = _panel_body_sdf(prx + kf * cy - 0.13 * lx, pry + kf * sy - 0.13 * ly, panel, (bx, by))
                if kn_l < 0.075 or kn_r < 0.075:
                    continue
                ls_l = _panel_body_sdf(prx + 0.06 * cy + 0.21 * lx, pry + 0.06 * sy + 0.21 * ly, panel, (bx, by))
                ls_r = _panel_body_sdf(prx + 0.06 * cy - 0.21 * lx, pry + 0.06 * sy - 0.21 * ly, panel, (bx, by))
                if ls_l < 0.105 or ls_r < 0.105:
                    continue
                lth_i = _panel_body_sdf(
                    prx + 0.15 * cy - y_sign * 0.23 * lx,
                    pry + 0.15 * sy - y_sign * 0.23 * ly,
                    panel,
                    (bx, by),
                )
                if lth_i < 0.10:
                    continue
                min_clear = min(min_clear, kn_l, kn_r, ls_l, ls_r, lth_i)

            # Transform hover, face, and push points into predicted tilted pelvis frame
            def _to_pred_p(wx, wy, wz):
                dx = wx - prx
                dy = wy - pry
                dz = wz - pz_reach
                vx = cy * dx + sy * dy
                vy = -sy * dx + cy * dy
                return (vx * cp - dz * sp, vy, vx * sp + dz * cp)

            hover_p = _to_pred_p(bx + 0.10 * nx, by + 0.10 * ny, bz)
            face_p = _to_pred_p(bx, by, bz)
            push_p = _to_pred_p(bx - 0.055 * nx, by - 0.055 * ny, bz)

            if not (0.145 <= hover_p[0] <= 0.365):
                continue
            if not (0.155 <= face_p[0] <= 0.368):
                continue
            if not (0.165 <= push_p[0] <= 0.394):
                continue
            if not (y_lo <= face_p[1] <= y_hi):
                continue
            if not (y_lo - 0.025 <= push_p[1] <= y_hi + 0.025):
                continue
            if not (y_lo - 0.025 <= hover_p[1] <= y_hi + 0.025):
                continue
            if not (-0.145 <= face_p[2] <= 0.268 and -0.15 <= push_p[2] <= 0.278):
                continue

            score = (
                3.0 * max(0.0, push_p[0] - 0.34)
                + 1.2 * abs(abs(face_p[1]) - 0.18)
                - 1.4 * min(min_clear, 0.24)
                + 0.28 * abs(ang)
                + 0.08 * abs(_wrap(yaw - ryaw))
                - (0.05 if side == pref_hand else 0.0)
            )
            if best is None or score < best[0]:
                best = (score, side, yaw)

    if best is None:
        return None
    return best[1], best[2]


def policy(obs, state):
    t = float(obs["t"])
    rob = obs["robot"]
    rx, ry, rz = float(rob["pos"][0]), float(rob["pos"][1]), float(rob["pos"][2])
    ryaw = float(rob["yaw"])
    rvx, rvy = float(rob["lin_vel"][0]), float(rob["lin_vel"][1])
    ryaw_rate = float(rob["yaw_rate"])
    rspeed = math.hypot(rvx, rvy)
    lh_p = rob["left_hand"]["pelvis"]
    rh_p = rob["right_hand"]["pelvis"]

    box = obs["box"]
    bx, by, bz = float(box["center"][0]), float(box["center"][1]), float(box["center"][2])
    byaw = float(box["yaw"])
    bhx, bhy, bhz = float(box["half_size"][0]), float(box["half_size"][1]), float(box["half_size"][2])
    bvx, bvy = float(box["lin_vel"][0]), float(box["lin_vel"][1])
    bspeed = math.hypot(bvx, bvy)

    gx, gy = float(obs["goal"]["pos"][0]), float(obs["goal"]["pos"][1])

    btn = obs["button"]
    btn_pos = np.array(btn["pos"], dtype=float)
    btn_n_raw = np.array(btn["normal"][:2], dtype=float)
    btn_n_norm = float(np.linalg.norm(btn_n_raw))
    btn_n = btn_n_raw / max(btn_n_norm, 1e-9)
    btn_n3 = np.array([btn_n[0], btn_n[1], 0.0])
    btn_left = np.array([btn_n[1], -btn_n[0]])
    btn_left3 = np.array([btn_left[0], btn_left[1], 0.0])
    face_yaw = math.atan2(-btn_n[1], -btn_n[0])
    btn_pressed = bool(btn["pressed"])

    panel = obs["panel"]
    pcx, pcy = float(panel["center"][0]), float(panel["center"][1])
    pyaw = float(panel["yaw"])
    phx, phy = float(panel["half_size"][0]), float(panel["half_size"][1])

    # Compute button protrusion from panel front face along btn_n
    p_ex = (math.cos(pyaw), math.sin(pyaw))
    p_ey = (-math.sin(pyaw), math.cos(pyaw))
    panel_front_proj = (
        pcx * btn_n[0]
        + pcy * btn_n[1]
        + phx * abs(p_ex[0] * btn_n[0] + p_ex[1] * btn_n[1])
        + phy * abs(p_ey[0] * btn_n[0] + p_ey[1] * btn_n[1])
    )
    btn_protrusion = max(0.0, float(btn_pos[0] * btn_n[0] + btn_pos[1] * btn_n[1]) - panel_front_proj)

    d_panel_now, pan_nx, pan_ny = _obb_sdf_normal(rx, ry, pcx, pcy, pyaw, phx, phy)
    d_btn_face = float((rx - btn_pos[0]) * btn_n[0] + (ry - btn_pos[1]) * btn_n[1])
    s_btn_lat = float((rx - btn_pos[0]) * btn_left[0] + (ry - btn_pos[1]) * btn_left[1])

    d_goal = math.hypot(gx - bx, gy - by)

    # Initialize state once per episode
    if "init" not in state:
        btn_z = float(btn_pos[2])
        if btn_z >= 0.68:
            b_posture = "stand"
            sq_h = 0.65
        elif btn_z >= 0.40:
            b_posture = "squat"
            sq_h = _clamp(btn_z + 0.09, 0.57, 0.72)
        else:
            b_posture = "kneel"
            sq_h = 0.57
        sq_shift = 0.085 + 0.035 * _clamp((0.70 - sq_h) / 0.13, 0.0, 1.0)
        state.update(
            {
                "init": True,
                "prev_t": t,
                "phase": "BOX_ORBIT",
                "phase_t": t,
                "box_done": False,
                "box_hold_t": 0.0,
                "hold_yaw": ryaw,
                "nomove_count": 0,
                "push_start_box": (bx, by),
                "push_start_d": d_goal,
                "d_coast": 0.34,
                "stop_xy": None,
                "stop_v": (0.0, 0.0),
                "stop_spd": 0.0,
                "btn_posture": b_posture,
                "squat_h": sq_h,
                "squat_shift": sq_shift,
                "d_target_panel": 0.34 if b_posture == "stand" else 0.305,
                "must_move": False,
                "must_move_d": 10.0,
                "reach_hand": "left",
                "reach_yaw": face_yaw,
                "pref_hand": None,
                "tried_hands": set(),
                "offset_idx": 0,
                "push_depth": -0.10,
                "push_corr_t": 0.0,
                "push_limit_t": 0.0,
                "push_max_t": 0.0,
                "push_fail_reason": None,
                "pre_lower_xy": (rx, ry),
                "pre_lower_d_btn": d_btn_face,
                "pre_lower_d_panel": d_panel_now,
                "backup_yaw": ryaw,
                "crab_sign": 1.0,
                "crab_fails": 0,
                "prev_lh_cmd": list(TUCK_L),
                "prev_rh_cmd": list(TUCK_R),
                "posture": "stand",
                "heading": ryaw,
            }
        )

    dt = max(0.0, min(0.25, t - state["prev_t"]))
    state["prev_t"] = t

    def set_phase(new_p):
        state["phase"] = new_p
        state["phase_t"] = t

    # Track continuous box-in-goal hold time
    if not state["box_done"]:
        if d_goal <= 0.0985:
            state["box_hold_t"] += dt
        else:
            state["box_hold_t"] = 0.0
        if state["box_hold_t"] >= 1.15 and bspeed < 0.045:
            state["box_done"] = True
            set_phase("NAV_TO_PANEL")

    # Default action outputs
    base_vel = [0.0, 0.0]
    heading = state["heading"]
    posture = "stand"
    squat_h = state["squat_h"]
    lh_cmd = list(TUCK_L)
    rh_cmd = list(TUCK_R)

    # =========================================================================
    # PART 1: PUSH BOX TO GOAL AND HOLD FOR >= 1.0 s
    # =========================================================================
    if not state["box_done"]:
        # Hands: compact tuck near panel, high & clear above box when far from panel
        if d_panel_now < 0.90:
            lh_cmd = list(TUCK_L)
            rh_cmd = list(TUCK_R)
        else:
            lh_cmd = list(PUSH_HIGH_L)
            rh_cmd = list(PUSH_HIGH_R)

        # Global guard: stop immediately if box enters goal margin
        if d_goal <= 0.094 and state["phase"] != "BOX_HOLD":
            state["hold_yaw"] = ryaw
            set_phase("BOX_HOLD")

        # Push axis u from box center toward goal
        if d_goal > 1e-4:
            ux = (gx - bx) / d_goal
            uy = (gy - by) / d_goal
        else:
            ux, uy = math.cos(ryaw), math.sin(ryaw)
        lx_u, ly_u = -uy, ux
        push_yaw = math.atan2(uy, ux)

        # Box half-extent along push direction u
        bc, bs = math.cos(byaw), math.sin(byaw)
        r_box_u = bhx * abs(ux * bc + uy * bs) + bhy * abs(-ux * bs + uy * bc)

        behind = -((rx - bx) * ux + (ry - by) * uy)
        lat = (rx - bx) * lx_u + (ry - by) * ly_u
        gap = max(0.0, behind - r_box_u)

        # Shared outer staging point strictly outside box avoidance radius
        d_stage_box = r_box_u + (0.56 if d_goal > 0.35 else 0.48)
        stage_bx = bx - d_stage_box * ux
        stage_by = by - d_stage_box * uy
        # Keep staging point clear of the panel if panel is nearby
        ds_p, snx, sny = _obb_sdf_normal(stage_bx, stage_by, pcx, pcy, pyaw, phx, phy)
        if ds_p < 0.56:
            stage_bx += (0.58 - ds_p) * snx
            stage_by += (0.58 - ds_p) * sny

        # Forward-interior segment blocking test against box
        def _box_blocks(ax, ay, tx, ty, thresh):
            ddx, ddy = tx - ax, ty - ay
            l2 = ddx * ddx + ddy * ddy
            if l2 < 1e-9:
                return False
            proj = ((bx - ax) * ddx + (by - ay) * ddy) / l2
            if proj <= 0.0:
                return False
            tc = 1.0 if proj > 1.0 else proj
            return math.hypot(bx - (ax + tc * ddx), by - (ay + tc * ddy)) < thresh

        phase = state["phase"]
        t_in = t - state["phase_t"]

        # Transitions with hysteresis between BOX_ORBIT and BOX_ALIGN
        if phase == "BOX_ORBIT":
            behind_ok = behind > r_box_u + 0.25
            clear_ok = not _box_blocks(rx, ry, stage_bx, stage_by, 0.48)
            near_stage = math.hypot(rx - stage_bx, ry - stage_by) < 0.24
            if (behind_ok and clear_ok) or (near_stage and behind > r_box_u + 0.15):
                set_phase("BOX_ALIGN")
                phase = "BOX_ALIGN"
                t_in = 0.0
        elif phase == "BOX_ALIGN":
            if behind < r_box_u + 0.10 or _box_blocks(rx, ry, stage_bx, stage_by, 0.40):
                set_phase("BOX_ORBIT")
                phase = "BOX_ORBIT"
                t_in = 0.0

        # Execute Phase 1 state
        if phase == "BOX_HOLD":
            base_vel = [0.0, 0.0]
            heading = state["hold_yaw"]
            if d_goal > 0.0985 and rspeed < 0.08 and bspeed < 0.03 and t_in > 0.3:
                set_phase("BOX_ORBIT")

        elif phase == "BOX_SETTLE":
            base_vel = [0.0, 0.0]
            heading = ryaw if d_goal <= 0.12 else push_yaw
            if d_goal <= 0.096:
                state["hold_yaw"] = ryaw
                set_phase("BOX_HOLD")
            elif t_in >= 0.30 and rspeed < 0.085 and bspeed < 0.035:
                # Check if last push actually moved the box
                sbx, sby = state["push_start_box"]
                moved_tot = math.hypot(bx - sbx, by - sby)
                if moved_tot < 0.012:
                    state["nomove_count"] = min(state["nomove_count"] + 1, 3)
                else:
                    state["nomove_count"] = 0
                if behind > r_box_u + 0.22 and not _box_blocks(rx, ry, stage_bx, stage_by, 0.45):
                    set_phase("BOX_ALIGN")
                else:
                    set_phase("BOX_ORBIT")

        elif phase == "BOX_ORBIT":
            obstacles = [
                (pcx, pcy, pyaw, phx, phy, 0.52, 0.68, True),
                (bx, by, byaw, bhx, bhy, 0.46, 0.60, False),
            ]
            wp, _ = _plan_waypoint((rx, ry), (stage_bx, stage_by), obstacles)
            dx_w, dy_w = wp[0] - rx, wp[1] - ry
            dist_w = math.hypot(dx_w, dy_w)
            dist_st = math.hypot(stage_bx - rx, stage_by - ry)

            # Heading toward waypoint during large detour, push_yaw when close
            if dist_st > 0.55 and dist_w > 0.22:
                heading = math.atan2(dy_w, dx_w)
            else:
                heading = push_yaw

            herr = abs(_wrap(heading - ryaw))
            spd = 0.62 if dist_st > 1.10 else (0.48 if dist_st > 0.55 else 0.41)
            if herr > 0.45:
                spd = 0.40

            if dist_w > 1e-4:
                vx, vy = spd * dx_w / dist_w, spd * dy_w / dist_w
                # Soft box repulsion if too close while orbiting
                db_now, bnx, bny = _obb_sdf_normal(rx, ry, bx, by, byaw, bhx, bhy)
                if db_now < 0.42:
                    push_b = _clamp(0.45 * (0.42 - db_now) / 0.12, 0.08, 0.45)
                    vnb = vx * bnx + vy * bny
                    if vnb < push_b:
                        vx += (push_b - vnb) * bnx
                        vy += (push_b - vnb) * bny
                base_vel = _apply_panel_nav_shield(vx, vy, rx, ry, rvx, rvy, panel, btn_pos[:2], margin=0.56)

        elif phase == "BOX_ALIGN":
            heading = push_yaw
            herr = abs(_wrap(push_yaw - ryaw))
            behind_des = r_box_u + (0.46 if d_goal > 0.35 else 0.40)
            lat_tol = 0.11 if d_goal > 0.35 else 0.075

            if behind < r_box_u + 0.26:
                # Too close to box while misaligned -> back straight off radially
                vx, vy = -0.42 * ux, -0.42 * uy
                base_vel = _apply_panel_nav_shield(vx, vy, rx, ry, rvx, rvy, panel, btn_pos[:2], margin=0.52)
            elif abs(lat) <= lat_tol and (r_box_u + 0.25 <= behind <= r_box_u + 0.85):
                if herr > 0.21:
                    # Finish turning in place before pushing
                    base_vel = [0.0, 0.0]
                else:
                    # Ready to push!
                    state["push_start_box"] = (bx, by)
                    state["push_start_d"] = d_goal
                    set_phase("BOX_PUSH")
                    spd = 0.46 if d_goal > 0.90 else (0.42 if d_goal > 0.45 else 0.40)
                    v_lat = _clamp(-1.8 * lat, -0.28, 0.28)
                    vx = spd * ux + v_lat * lx_u
                    vy = spd * uy + v_lat * ly_u
                    base_vel = _apply_panel_nav_shield(
                        *_make_walk_vel(vx, vy, 0.40, spd), rx, ry, rvx, rvy, panel, btn_pos[:2], margin=0.50
                    )
            else:
                tx = bx - behind_des * ux
                ty = by - behind_des * uy
                dx_t, dy_t = tx - rx, ty - ry
                dist_t = math.hypot(dx_t, dy_t)
                # Predict stopping on target if close
                v_to = (rvx * dx_t + rvy * dy_t) / max(dist_t, 1e-6)
                if dist_t < 0.14 and abs(lat) < lat_tol + 0.04 and v_to > 0.10:
                    base_vel = [0.0, 0.0]
                elif dist_t > 1e-4:
                    spd = 0.48 if dist_t > 0.65 else 0.41
                    if herr > 0.45:
                        spd = 0.40
                    vx, vy = spd * dx_t / dist_t, spd * dy_t / dist_t
                    base_vel = _apply_panel_nav_shield(vx, vy, rx, ry, rvx, rvy, panel, btn_pos[:2], margin=0.54)

        elif phase == "BOX_PUSH":
            heading = push_yaw
            herr = abs(_wrap(push_yaw - ryaw))
            v_rob_u = rvx * ux + rvy * uy
            v_box_u = bvx * ux + bvy * uy

            # Box friction-predicted stop point (decel ~ 4 m/s^2 -> v^2 / 8)
            stop_scale = bspeed / 8.0 if bspeed > 1e-4 else 0.0
            bsx = bx + bvx * stop_scale
            bsy = by + bvy * stop_scale
            d_stop = math.hypot(gx - bsx, gy - bsy)
            proj_stop = (gx - bsx) * ux + (gy - bsy) * uy

            sbx, sby = state["push_start_box"]
            moved_u = (bx - sbx) * ux + (by - sby) * uy
            nomove = state["nomove_count"]

            # Stopping triggers
            should_stop = False
            if d_goal <= 0.094 or d_stop <= 0.082 or proj_stop <= 0.050:
                should_stop = True
            elif d_goal > 0.26:
                if nomove == 0 and (v_rob_u > 0.14 or v_box_u > 0.05):
                    v_eff = max(0.36, v_rob_u)
                    rob_coast = min(0.32, 1.85 * max(0.0, v_eff - 0.08) ** 2)
                    coast_push = max(0.0, rob_coast - max(0.0, gap - 0.13))
                    obj_slide = (max(0.0, v_box_u) ** 2) / 8.0
                    extra = max(obj_slide, coast_push) + 0.35 * min(obj_slide, coast_push)
                    if d_goal - extra <= 0.055:
                        should_stop = True
            else:
                # Close-range walk nudge (d_goal <= 0.26)
                if d_goal <= 0.16 and bspeed > 0.09:
                    should_stop = True
                elif d_goal <= 0.26 and bspeed > 0.15:
                    should_stop = True
                elif moved_u >= max(0.032, state["push_start_d"] - 0.065) and moved_u > 0.015:
                    should_stop = True
                elif nomove == 0 and d_goal <= 0.16 and gap < 0.22 and v_rob_u > 0.28:
                    should_stop = True

            # Abort checks (misaligned, panel too close, or timeout)
            d_p_pred = _obb_sdf_normal(rx + 0.45 * rvx, ry + 0.45 * rvy, pcx, pcy, pyaw, phx, phy)[0]
            if d_panel_now < 0.46 or d_p_pred < 0.42:
                # Abort push away from panel immediately
                base_vel = [0.44 * pan_nx, 0.44 * pan_ny]
                set_phase("BOX_ORBIT")
            elif should_stop:
                base_vel = [0.0, 0.0]
                set_phase("BOX_SETTLE")
            elif herr > 0.44 or abs(lat) > 0.24 or behind < r_box_u - 0.06 or t_in > 4.5:
                # Abort push; reverse immediately if close to box (no zero-vel tick)
                if behind < r_box_u + 0.24:
                    base_vel = _apply_panel_nav_shield(
                        -0.42 * ux, -0.42 * uy, rx, ry, rvx, rvy, panel, btn_pos[:2], margin=0.50
                    )
                else:
                    base_vel = [0.0, 0.0]
                set_phase("BOX_ALIGN")
            elif bz > bhz + 0.025:
                # Pause briefly if box is rocking/tilting
                base_vel = [0.0, 0.0]
            else:
                spd = 0.46 if d_goal > 0.90 else (0.42 if d_goal > 0.45 else 0.40)
                lat_gain = 1.8 if gap < 0.30 else 2.6
                v_lat = _clamp(-lat_gain * lat, -0.30, 0.30)
                vx = spd * ux + v_lat * lx_u
                vy = spd * uy + v_lat * ly_u
                base_vel = _apply_panel_nav_shield(
                    *_make_walk_vel(vx, vy, 0.40, spd), rx, ry, rvx, rvy, panel, btn_pos[:2], margin=0.50
                )

    # =========================================================================
    # PART 2: NAVIGATE TO PANEL AND PRESS BUTTON
    # =========================================================================
    else:
        phase = state["phase"]
        t_in = t - state["phase_t"]
        b_posture = state["btn_posture"]
        squat_h = state["squat_h"]

        # Choose a safe staging point in front of the button, clear of panel & box
        stage_px = float(btn_pos[0] + 0.95 * btn_n[0])
        stage_py = float(btn_pos[1] + 0.95 * btn_n[1])
        found_stage = False
        for d_cand in (0.95, 0.82, 1.12, 0.72):
            for s_cand in (0.0, 0.35, -0.35, 0.60, -0.60):
                cx_s = float(btn_pos[0] + d_cand * btn_n[0] + s_cand * btn_left[0])
                cy_s = float(btn_pos[1] + d_cand * btn_n[1] + s_cand * btn_left[1])
                dp_s = _panel_body_sdf(cx_s, cy_s, panel, btn_pos[:2])
                db_s = _obb_sdf_normal(cx_s, cy_s, bx, by, byaw, bhx, bhy)[0]
                if dp_s >= 0.62 and db_s >= 0.50:
                    stage_px, stage_py = cx_s, cy_s
                    found_stage = True
                    break
            if found_stage:
                break

        d_target_panel = state["d_target_panel"]
        d_target_btn = max(0.275, d_target_panel - btn_protrusion)

        # Default hands in Part 2: always explicitly tucked
        if state["posture"] != "stand" or rz < 0.74:
            lh_cmd = list(TUCK_SQUAT_L)
            rh_cmd = list(TUCK_SQUAT_R)
        else:
            lh_cmd = list(TUCK_L)
            rh_cmd = list(TUCK_R)

        # If already pressed, retract safely
        if btn_pressed and phase not in ("BTN_RETRACT", "BTN_STAND_UP", "DONE"):
            set_phase("BTN_RETRACT")
            phase = "BTN_RETRACT"
            t_in = 0.0

        if phase == "NAV_TO_PANEL":
            posture = "stand"
            obstacles = [
                (pcx, pcy, pyaw, phx, phy, 0.54, 0.70, True),
                (bx, by, byaw, bhx, bhy, 0.46, 0.58, False),
            ]
            wp, _ = _plan_waypoint((rx, ry), (stage_px, stage_py), obstacles)
            dx_w, dy_w = wp[0] - rx, wp[1] - ry
            dist_w = math.hypot(dx_w, dy_w)
            dist_st = math.hypot(stage_px - rx, stage_py - ry)

            if dist_st > 0.65 and dist_w > 0.22:
                heading = math.atan2(dy_w, dx_w)
            else:
                heading = face_yaw

            v_to_st = (rvx * (stage_px - rx) + rvy * (stage_py - ry)) / max(dist_st, 1e-6)
            v_in_p = -(rvx * pan_nx + rvy * pan_ny)
            d_coast_p = _predict_coast(rspeed, state["d_coast"])

            # Check if we already arrived near stage or in front of panel
            in_front = d_btn_face > 0.30 and abs(s_btn_lat) < 0.55 and d_panel_now < 1.15
            stop_nav = (
                (dist_st <= max(0.16, d_coast_p) and (v_to_st > 0.10 or dist_st < 0.18))
                or (in_front and d_panel_now - d_coast_p * max(0.0, v_in_p / max(rspeed, 1e-3)) <= 0.48)
            )
            if stop_nav:
                state["stop_xy"] = (rx, ry)
                state["stop_v"] = (rvx, rvy)
                state["stop_spd"] = rspeed
                base_vel = [0.0, 0.0]
                set_phase("BTN_SETTLE")
            else:
                herr = abs(_wrap(heading - ryaw))
                spd = 0.62 if dist_st > 1.20 else (0.48 if dist_st > 0.60 else 0.41)
                if herr > 0.45:
                    spd = 0.40
                vx, vy = spd * dx_w / max(dist_w, 1e-6), spd * dy_w / max(dist_w, 1e-6)
                base_vel = _apply_panel_nav_shield(vx, vy, rx, ry, rvx, rvy, panel, btn_pos[:2], margin=0.58)

        elif phase == "BTN_SETTLE":
            posture = "stand"
            base_vel = [0.0, 0.0]
            heading = face_yaw if d_panel_now >= 0.36 else ryaw

            if t_in >= 0.30 and rspeed < 0.075:
                # Online coast calibration from previous braking stop
                if state["stop_xy"] is not None and state["stop_spd"] >= 0.18:
                    s_x, s_y = state["stop_xy"]
                    svx, svy = state["stop_v"]
                    sspd = state["stop_spd"]
                    coast_obs = ((rx - s_x) * svx + (ry - s_y) * svy) / sspd
                    if 0.08 <= coast_obs <= 0.65:
                        state["d_coast"] = _clamp(0.55 * state["d_coast"] + 0.45 * coast_obs, 0.22, 0.48)
                state["stop_xy"] = None

                # If behind or far to side of panel, re-navigate
                if d_btn_face < 0.20 or abs(s_btn_lat) > 0.85:
                    set_phase("NAV_TO_PANEL")
                elif d_panel_now < 0.275:
                    state["backup_yaw"] = ryaw
                    set_phase("BTN_BACKUP")
                else:
                    # Try in-place (hand, yaw) stance search first!
                    excl = None
                    if len(state["tried_hands"]) == 1:
                        excl = next(iter(state["tried_hands"]))
                    cand = _find_best_stance(
                        rx,
                        ry,
                        ryaw,
                        btn_pos,
                        btn_n,
                        panel,
                        b_posture,
                        squat_h,
                        state["squat_shift"],
                        pref_hand=state["pref_hand"],
                        excl_hand=excl,
                    )
                    if cand is None and excl is not None:
                        cand = _find_best_stance(
                            rx,
                            ry,
                            ryaw,
                            btn_pos,
                            btn_n,
                            panel,
                            b_posture,
                            squat_h,
                            state["squat_shift"],
                            pref_hand=state["pref_hand"],
                            excl_hand=None,
                        )
                    can_reach_here = cand is not None and (not state["must_move"] or d_btn_face <= state["must_move_d"])
                    if can_reach_here:
                        state["reach_hand"], state["reach_yaw"] = cand
                        state["must_move"] = False
                        state["crab_fails"] = 0
                        state["offset_idx"] = 0
                        set_phase("BTN_TURN")
                    else:
                        # Need base adjustment
                        d_gap = d_panel_now - d_target_panel
                        if d_panel_now < 0.295 or (d_gap < 0.30 and state["crab_fails"] >= 2):
                            state["backup_yaw"] = ryaw
                            state["crab_fails"] = 0
                            set_phase("BTN_BACKUP")
                        elif d_gap >= 0.30 or abs(s_btn_lat) > 0.24:
                            set_phase("BTN_APPROACH")
                        else:
                            # Small gap inside one coast length -> oblique crab walk
                            # Pick lateral direction toward center or away from box
                            if abs(s_btn_lat) > 0.06:
                                state["crab_sign"] = -1.0 if s_btn_lat > 0.0 else 1.0
                            else:
                                p_plus = (rx + 0.30 * btn_left[0], ry + 0.30 * btn_left[1])
                                p_minus = (rx - 0.30 * btn_left[0], ry - 0.30 * btn_left[1])
                                d_p_box = _obb_sdf_normal(p_plus[0], p_plus[1], bx, by, byaw, bhx, bhy)[0]
                                d_m_box = _obb_sdf_normal(p_minus[0], p_minus[1], bx, by, byaw, bhx, bhy)[0]
                                state["crab_sign"] = 1.0 if d_p_box >= d_m_box else -1.0
                            set_phase("BTN_CRAB")

        elif phase == "BTN_BACKUP":
            posture = "stand"
            heading = state["backup_yaw"] if d_panel_now < 0.52 else face_yaw
            v_out = rvx * btn_n[0] + rvy * btn_n[1]
            if (d_panel_now + 0.30 * max(0.0, v_out) >= 0.88 and t_in >= 0.3) or d_panel_now >= 0.92 or t_in > 3.5:
                state["stop_xy"] = (rx, ry)
                state["stop_v"] = (rvx, rvy)
                state["stop_spd"] = rspeed
                base_vel = [0.0, 0.0]
                set_phase("BTN_SETTLE")
            else:
                vx = 0.45 * btn_n[0]
                vy = 0.45 * btn_n[1]
                # Steer gently around box if box is directly behind
                db_now, bnx, bny = _obb_sdf_normal(rx, ry, bx, by, byaw, bhx, bhy)
                if db_now < 0.48:
                    vnb = vx * bnx + vy * bny
                    if vnb < 0.15:
                        vx += (0.25 - vnb) * bnx
                        vy += (0.25 - vnb) * bny
                base_vel = _make_walk_vel(vx, vy, 0.42, 0.48)

        elif phase == "BTN_APPROACH":
            posture = "stand"
            heading = face_yaw
            herr = abs(_wrap(face_yaw - ryaw))

            # Target point in front of button
            s_tgt = _clamp(s_btn_lat, -0.10, 0.10) if d_panel_now < 0.70 else 0.0
            tx = float(btn_pos[0] + d_target_btn * btn_n[0] + s_tgt * btn_left[0])
            ty = float(btn_pos[1] + d_target_btn * btn_n[1] + s_tgt * btn_left[1])
            dx_t, dy_t = tx - rx, ty - ry
            dist_t = math.hypot(dx_t, dy_t)
            dir_x = dx_t / max(dist_t, 1e-6)
            dir_y = dy_t / max(dist_t, 1e-6)

            v_along = rvx * dir_x + rvy * dir_y
            v_in_p = -(rvx * pan_nx + rvy * pan_ny)
            d_coast_p = _predict_coast(rspeed, state["d_coast"])

            # Emergency panel safety guard
            if d_panel_now < 0.275 or (v_in_p > 0.16 and d_panel_now - max(0.32, d_coast_p) * (v_in_p / max(rspeed, 1e-3)) < 0.265):
                base_vel = [0.42 * pan_nx, 0.42 * pan_ny]
                state["backup_yaw"] = ryaw
                set_phase("BTN_BACKUP")
            elif herr > 0.35 and d_panel_now < 0.78:
                # Finish turning in place before stepping into close range
                base_vel = [0.0, 0.0]
            elif (
                (t_in >= 0.15 and v_along > 0.12 and dist_t <= d_coast_p)
                or (v_in_p > 0.08 and d_panel_now - d_coast_p * (v_in_p / max(rspeed, 1e-3)) <= 0.295)
                or (d_panel_now <= d_target_panel + 0.01 and abs(s_btn_lat) <= 0.16)
                or t_in > 4.0
            ):
                state["stop_xy"] = (rx, ry)
                state["stop_v"] = (rvx, rvy)
                state["stop_spd"] = rspeed
                base_vel = [0.0, 0.0]
                set_phase("BTN_SETTLE")
            else:
                # If large lateral error while already close to panel, shift sideways first
                if d_panel_now < 0.50 and abs(s_btn_lat) > 0.22:
                    lat_dir = -1.0 if s_btn_lat > 0.0 else 1.0
                    vx, vy = 0.41 * lat_dir * btn_left[0], 0.41 * lat_dir * btn_left[1]
                else:
                    spd = 0.46 if dist_t > 0.85 else 0.41
                    vx, vy = spd * dir_x, spd * dir_y
                base_vel = _make_walk_vel(vx, vy, 0.40, 0.48)

        elif phase == "BTN_CRAB":
            posture = "stand"
            heading = face_yaw
            v_in_p = -(rvx * pan_nx + rvy * pan_ny)
            d_coast_p = _predict_coast(rspeed, state["d_coast"])

            # Flip crab sign with hysteresis if drifting laterally too far
            cs = state["crab_sign"]
            if cs > 0.0 and s_btn_lat > 0.18:
                cs = -1.0
                state["crab_sign"] = cs
            elif cs < 0.0 and s_btn_lat < -0.18:
                cs = 1.0
                state["crab_sign"] = cs

            # Emergency panel guard
            if d_panel_now < 0.275 or (v_in_p > 0.16 and d_panel_now - max(0.32, d_coast_p) * (v_in_p / max(rspeed, 1e-3)) < 0.265):
                base_vel = [0.42 * pan_nx, 0.42 * pan_ny]
                state["backup_yaw"] = ryaw
                set_phase("BTN_BACKUP")
            elif (
                (t_in >= 0.20 and v_in_p > 0.05 and d_panel_now - 0.36 * v_in_p <= d_target_panel + 0.01)
                or (v_in_p > 0.08 and d_panel_now - 0.45 * v_in_p <= 0.29)
                or d_panel_now <= d_target_panel
                or t_in >= 1.5
            ):
                state["stop_xy"] = (rx, ry)
                state["stop_v"] = (rvx, rvy)
                state["stop_spd"] = rspeed
                state["crab_fails"] += 1
                base_vel = [0.0, 0.0]
                set_phase("BTN_SETTLE")
            else:
                v_in = _clamp(0.14 + 0.35 * max(0.0, d_panel_now - d_target_panel), 0.14, 0.21)
                v_lat = math.sqrt(max(0.0, 0.42 * 0.42 - v_in * v_in)) * cs
                vx = -v_in * btn_n[0] + v_lat * btn_left[0]
                vy = -v_in * btn_n[1] + v_lat * btn_left[1]
                base_vel = _make_walk_vel(vx, vy, 0.41, 0.43)

        elif phase == "BTN_TURN":
            posture = "stand"
            base_vel = [0.0, 0.0]
            heading = state["reach_yaw"]
            lh_cmd = list(TUCK_SQUAT_L)
            rh_cmd = list(TUCK_SQUAT_R)

            yaw_err = abs(_wrap(heading - ryaw))
            hands_in = max(lh_p[0], rh_p[0]) < 0.21 or t_in >= 0.7
            if (yaw_err < 0.08 and abs(ryaw_rate) < 0.15 and rspeed < 0.07 and hands_in) or t_in >= 2.0:
                state["pre_lower_xy"] = (rx, ry)
                state["pre_lower_d_btn"] = d_btn_face
                state["pre_lower_d_panel"] = d_panel_now
                state["push_fail_reason"] = None
                if b_posture == "stand":
                    set_phase("BTN_HOVER")
                else:
                    set_phase("BTN_LOWER")

        elif phase == "BTN_LOWER":
            posture = b_posture
            base_vel = [0.0, 0.0]
            heading = state["reach_yaw"]
            lh_cmd = list(TUCK_SQUAT_L)
            rh_cmd = list(TUCK_SQUAT_R)

            tgt_z = squat_h if b_posture == "squat" else 0.49
            if (t_in >= 0.65 and abs(rz - tgt_z) < 0.045 and rspeed < 0.06) or t_in >= 2.2:
                # Update measured backward shift online
                fwd_x, fwd_y = math.cos(state["reach_yaw"]), math.sin(state["reach_yaw"])
                plx, ply = state["pre_lower_xy"]
                meas_shift = (plx - rx) * fwd_x + (ply - ry) * fwd_y
                if 0.02 <= meas_shift <= 0.18:
                    state["squat_shift"] = _clamp(0.5 * state["squat_shift"] + 0.5 * meas_shift, 0.04, 0.16)
                set_phase("BTN_HOVER")

        elif phase == "BTN_HOVER":
            posture = b_posture
            base_vel = [0.0, 0.0]
            heading = state["reach_yaw"]
            side = state["reach_hand"]
            off_t, off_z = PUSH_OFFSETS[state["offset_idx"]]

            R = _get_R_w2p(obs)
            p_rob = np.array([rx, ry, rz], dtype=float)
            hover_w = btn_pos + 0.10 * btn_n3 + off_t * btn_left3 + np.array([0.0, 0.0, off_z])
            hover_p = _clamp_hand(side, R @ (hover_w - p_rob))

            if side == "left":
                lh_cmd = _slew_hand(hover_p, state["prev_lh_cmd"], 0.045)
                rh_cmd = list(TUCK_SQUAT_R)
                h_meas = lh_p
                cmd_now = lh_cmd
            else:
                lh_cmd = list(TUCK_SQUAT_L)
                rh_cmd = _slew_hand(hover_p, state["prev_rh_cmd"], 0.045)
                h_meas = rh_p
                cmd_now = rh_cmd

            cmd_err = math.sqrt(
                (cmd_now[0] - hover_p[0]) ** 2 + (cmd_now[1] - hover_p[1]) ** 2 + (cmd_now[2] - hover_p[2]) ** 2
            )
            meas_yz = math.hypot(h_meas[1] - hover_p[1], h_meas[2] - hover_p[2])
            if (t_in >= 0.55 and cmd_err < 0.015 and meas_yz < 0.05) or t_in >= 1.25:
                state["push_depth"] = -0.10
                state["push_corr_t"] = 0.0
                state["push_limit_t"] = 0.0
                state["push_max_t"] = 0.0
                set_phase("BTN_PUSH")

        elif phase == "BTN_PUSH":
            posture = b_posture
            base_vel = [0.0, 0.0]
            heading = state["reach_yaw"]
            side = state["reach_hand"]
            off_t, off_z = PUSH_OFFSETS[state["offset_idx"]]

            h_world = np.array(rob["left_hand" if side == "left" else "right_hand"]["world"], dtype=float)
            h_n = float(np.dot(h_world - btn_pos, btn_n3))

            # Gentle bounded lateral trim while approaching before contact
            if state["push_depth"] < 0.0:
                tgt_lat_w = btn_pos + off_t * btn_left3
                err_t = float(np.dot(tgt_lat_w - h_world, btn_left3))
                state["push_corr_t"] = _clamp(state["push_corr_t"] + 0.14 * err_t, -0.04, 0.04)

            # Advance push depth along inward normal
            if h_n > -0.01:
                state["push_depth"] = min(0.065, state["push_depth"] + 0.018)

            R = _get_R_w2p(obs)
            p_rob = np.array([rx, ry, rz], dtype=float)
            w_base = btn_pos + (off_t + state["push_corr_t"]) * btn_left3 + np.array([0.0, 0.0, off_z])
            p_base = R @ (w_base - p_rob)
            dir_p = R @ (-btn_n3)
            target_cmd, hit_limit = _ray_clamp_hand(p_base, dir_p, state["push_depth"], side)

            if side == "left":
                lh_cmd = _slew_hand(target_cmd, state["prev_lh_cmd"], 0.045)
                rh_cmd = list(TUCK_SQUAT_R)
            else:
                lh_cmd = list(TUCK_SQUAT_L)
                rh_cmd = _slew_hand(target_cmd, state["prev_rh_cmd"], 0.045)

            if hit_limit and h_n > 0.065:
                state["push_limit_t"] += dt
            else:
                state["push_limit_t"] = 0.0

            if state["push_depth"] >= 0.060 or h_n <= -0.005:
                state["push_max_t"] += dt

            if btn_pressed:
                state["push_fail_reason"] = None
                set_phase("BTN_RETRACT")
            elif state["push_limit_t"] >= 0.50:
                state["push_fail_reason"] = "too_far"
                set_phase("BTN_RETRACT")
            elif state["push_max_t"] >= 0.50 or t_in >= 2.2:
                state["push_fail_reason"] = "missed"
                set_phase("BTN_RETRACT")

        elif phase == "BTN_RETRACT":
            posture = b_posture
            base_vel = [0.0, 0.0]
            heading = state["reach_yaw"]
            side = state["reach_hand"]
            h_world = np.array(rob["left_hand" if side == "left" else "right_hand"]["world"], dtype=float)
            h_n = float(np.dot(h_world - btn_pos, btn_n3))

            if (
                not btn_pressed
                and state["push_fail_reason"] == "missed"
                and state["offset_idx"] + 1 < len(PUSH_OFFSETS)
            ):
                # Quick retract to hover and try next discrete (t, z) offset
                off_t, off_z = PUSH_OFFSETS[state["offset_idx"]]
                R = _get_R_w2p(obs)
                p_rob = np.array([rx, ry, rz], dtype=float)
                hover_w = btn_pos + 0.10 * btn_n3 + off_t * btn_left3 + np.array([0.0, 0.0, off_z])
                hover_p = _clamp_hand(side, R @ (hover_w - p_rob))
                if side == "left":
                    lh_cmd = _slew_hand(hover_p, state["prev_lh_cmd"], 0.045)
                    rh_cmd = list(TUCK_SQUAT_R)
                else:
                    lh_cmd = list(TUCK_SQUAT_L)
                    rh_cmd = _slew_hand(hover_p, state["prev_rh_cmd"], 0.045)
                if h_n >= 0.065 or t_in >= 0.65:
                    state["offset_idx"] += 1
                    set_phase("BTN_HOVER")
            else:
                # Full retract back to tuck
                if side == "left":
                    lh_cmd = _slew_hand(TUCK_SQUAT_L, state["prev_lh_cmd"], 0.045)
                    rh_cmd = list(TUCK_SQUAT_R)
                    h_x = lh_p[0]
                else:
                    lh_cmd = list(TUCK_SQUAT_L)
                    rh_cmd = _slew_hand(TUCK_SQUAT_R, state["prev_rh_cmd"], 0.045)
                    h_x = rh_p[0]

                if h_x < 0.21 or t_in >= 1.0:
                    if btn_pressed:
                        set_phase("DONE")
                    elif b_posture != "stand":
                        set_phase("BTN_STAND_UP")
                    else:
                        # Retry logic (standing)
                        state["tried_hands"].add(side)
                        other = "right" if side == "left" else "left"
                        state["pref_hand"] = other
                        if len(state["tried_hands"]) < 2:
                            cand = _find_best_stance(
                                rx, ry, ryaw, btn_pos, btn_n, panel, b_posture, squat_h, state["squat_shift"],
                                pref_hand=other, excl_hand=side
                            )
                            if cand is not None:
                                state["reach_hand"], state["reach_yaw"] = cand
                                state["offset_idx"] = 0
                                set_phase("BTN_TURN")
                                cand = "used"
                        else:
                            cand = None
                        if cand != "used":
                            state["tried_hands"].clear()
                            state["offset_idx"] = 0
                            # If lowish standing button failed both hands, try shallow squat
                            if b_posture == "stand" and float(btn_pos[2]) < 0.73:
                                state["btn_posture"] = "squat"
                                state["squat_h"] = 0.70
                                state["d_target_panel"] = 0.305
                            else:
                                d_ref = min(state["d_target_panel"], state["pre_lower_d_panel"], d_panel_now)
                                state["d_target_panel"] = max(0.285, d_ref - 0.035)
                                state["must_move_d"] = min(state["pre_lower_d_btn"], d_btn_face) - 0.025
                                state["must_move"] = True
                            set_phase("BTN_SETTLE")

        elif phase == "BTN_STAND_UP":
            posture = "stand"
            base_vel = [0.0, 0.0]
            heading = state["reach_yaw"]
            lh_cmd = list(TUCK_SQUAT_L)
            rh_cmd = list(TUCK_SQUAT_R)

            if (rz >= 0.74 and rspeed < 0.08 and t_in >= 0.5) or t_in >= 2.2:
                side = state["reach_hand"]
                state["tried_hands"].add(side)
                other = "right" if side == "left" else "left"
                state["pref_hand"] = other
                used_other = False
                if len(state["tried_hands"]) < 2:
                    cand = _find_best_stance(
                        rx, ry, ryaw, btn_pos, btn_n, panel, b_posture, squat_h, state["squat_shift"],
                        pref_hand=other, excl_hand=side
                    )
                    if cand is not None:
                        state["reach_hand"], state["reach_yaw"] = cand
                        state["offset_idx"] = 0
                        set_phase("BTN_TURN")
                        used_other = True
                if not used_other:
                    state["tried_hands"].clear()
                    state["offset_idx"] = 0
                    if b_posture == "squat" and float(btn_pos[2]) < 0.45:
                        state["btn_posture"] = "kneel"
                    d_ref = min(state["d_target_panel"], state["pre_lower_d_panel"], d_panel_now)
                    state["d_target_panel"] = max(0.28, d_ref - 0.035)
                    state["must_move_d"] = min(state["pre_lower_d_btn"], d_btn_face) - 0.025
                    state["must_move"] = True
                    set_phase("BTN_SETTLE")

        elif phase == "DONE":
            posture = b_posture
            base_vel = [0.0, 0.0]
            heading = state["reach_yaw"]
            lh_cmd = list(TUCK_SQUAT_L)
            rh_cmd = list(TUCK_SQUAT_R)

    # Hard posture safety: never walk while lowered or rising
    if posture != "stand" or rz < 0.73:
        base_vel = [0.0, 0.0]

    # Always clamp hand targets and persist commands
    lh_cmd = _clamp_hand("left", lh_cmd)
    rh_cmd = _clamp_hand("right", rh_cmd)
    state["prev_lh_cmd"] = lh_cmd
    state["prev_rh_cmd"] = rh_cmd
    state["posture"] = posture
    state["heading"] = _wrap(heading)

    action = {
        "base_velocity": [float(base_vel[0]), float(base_vel[1])],
        "heading": float(state["heading"]),
        "left_hand": lh_cmd,
        "right_hand": rh_cmd,
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = float(squat_h)
    return action, state
