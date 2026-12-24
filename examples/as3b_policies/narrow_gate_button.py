import math
import numpy as np


TUCK_L = [0.15, 0.22, -0.08]
TUCK_R = [0.15, -0.22, -0.08]
RETRY_OFFSETS = (
    (0.0, 0.0),
    (0.0, -0.026),
    (0.0, 0.026),
    (0.026, 0.0),
    (-0.026, 0.0),
)


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(val, lo, hi):
    return lo if val < lo else (hi if val > hi else val)


def _smooth_heading(curr_yaw, target_yaw, max_step=0.62):
    err = _wrap_angle(target_yaw - curr_yaw)
    return _wrap_angle(curr_yaw + _clamp(err, -max_step, max_step))


def _slew_vec3(target, prev, max_step=0.055):
    if prev is None:
        return [float(target[0]), float(target[1]), float(target[2])]
    dx = float(target[0]) - float(prev[0])
    dy = float(target[1]) - float(prev[1])
    dz = float(target[2]) - float(prev[2])
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    if n <= max_step or n < 1e-9:
        return [float(target[0]), float(target[1]), float(target[2])]
    s = max_step / n
    return [float(prev[0]) + dx * s, float(prev[1]) + dy * s, float(prev[2]) + dz * s]


def _world_xy_to_pelvis(vx, vy, yaw):
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    return (cy * vx + sy * vy, -sy * vx + cy * vy)


def _world_vec_to_pelvis(v3, yaw):
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    return np.array([
        cy * v3[0] + sy * v3[1],
        -sy * v3[0] + cy * v3[1],
        v3[2],
    ], dtype=float)


def _get_R_w2p(robot, pos3, yaw, use_3d=False):
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    R_yaw = np.array([
        [cy, sy, 0.0],
        [-sy, cy, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)
    if not use_3d:
        return R_yaw
    lh_w = np.array(robot["left_hand"]["world"], dtype=float) - pos3
    rh_w = np.array(robot["right_hand"]["world"], dtype=float) - pos3
    lh_p = np.array(robot["left_hand"]["pelvis"], dtype=float)
    rh_p = np.array(robot["right_hand"]["pelvis"], dtype=float)
    nlw = float(np.linalg.norm(lh_w))
    nrw = float(np.linalg.norm(rh_w))
    nlp = float(np.linalg.norm(lh_p))
    nrp = float(np.linalg.norm(rh_p))
    if nlw < 0.06 or nrw < 0.06 or nlp < 0.06 or nrp < 0.06:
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
    if R[2, 2] < 0.78:
        return R_yaw
    if float(np.linalg.norm(R @ lh_w - lh_p)) > 0.04 or float(np.linalg.norm(R @ rh_w - rh_p)) > 0.04:
        return R_yaw
    return R


def _box_corners_2d(box, inflate=0.0):
    c = np.array(box["center"][:2], dtype=float)
    yaw = float(box["yaw"])
    hx = float(box["half_size"][0]) + inflate
    hy = float(box["half_size"][1]) + inflate
    ux = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
    uy = np.array([-math.sin(yaw), math.cos(yaw)], dtype=float)
    return np.array([
        c + hx * ux + hy * uy,
        c + hx * ux - hy * uy,
        c - hx * ux - hy * uy,
        c - hx * ux + hy * uy,
    ], dtype=float)


def _dist_and_normal_box_2d(px, py, box):
    c = box["center"]
    yaw = float(box["yaw"])
    hx = float(box["half_size"][0])
    hy = float(box["half_size"][1])
    dx = px - float(c[0])
    dy = py - float(c[1])
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    lx = cy * dx + sy * dy
    ly = -sy * dx + cy * dy
    cx = _clamp(lx, -hx, hx)
    cy_pt = _clamp(ly, -hy, hy)
    rx = lx - cx
    ry = ly - cy_pt
    dist = math.hypot(rx, ry)
    if dist > 1e-9:
        nx_l, ny_l = rx / dist, ry / dist
    else:
        dx_face = hx - abs(lx)
        dy_face = hy - abs(ly)
        if dx_face < dy_face:
            nx_l = 1.0 if lx >= 0.0 else -1.0
            ny_l = 0.0
        else:
            nx_l = 0.0
            ny_l = 1.0 if ly >= 0.0 else -1.0
    nx_w = cy * nx_l - sy * ny_l
    ny_w = sy * nx_l + cy * ny_l
    return dist, nx_w, ny_w


def _dist_box_2d(px, py, box):
    c = box["center"]
    yaw = float(box["yaw"])
    hx = float(box["half_size"][0])
    hy = float(box["half_size"][1])
    dx = px - float(c[0])
    dy = py - float(c[1])
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    lx = cy * dx + sy * dy
    ly = -sy * dx + cy * dy
    rx = max(0.0, abs(lx) - hx)
    ry = max(0.0, abs(ly) - hy)
    return math.hypot(rx, ry)


def _seg_hits_box_2d(a, b, box, inflate=0.0):
    c = box["center"]
    yaw = float(box["yaw"])
    hx = float(box["half_size"][0]) + inflate
    hy = float(box["half_size"][1]) + inflate
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    dax = float(a[0]) - float(c[0])
    day = float(a[1]) - float(c[1])
    dbx = float(b[0]) - float(c[0])
    dby = float(b[1]) - float(c[1])
    lax = cy * dax + sy * day
    lay = -sy * dax + cy * day
    lbx = cy * dbx + sy * dby
    lby = -sy * dbx + cy * dby

    tmin, tmax = 0.0, 1.0
    for l0, l1, h in ((lax, lbx, hx), (lay, lby, hy)):
        d = l1 - l0
        if abs(d) < 1e-9:
            if l0 < -h or l0 > h:
                return False
        else:
            t1 = (-h - l0) / d
            t2 = (h - l0) / d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _stop_dist(v, d_coast=0.28):
    if v <= 0.06:
        return 0.0
    frac = min(1.0, (v - 0.06) / 0.28)
    return frac * d_coast + 0.18 * max(0.0, v - 0.40)


def _clamp_hand_target(cmd_p, hand_name):
    x = _clamp(float(cmd_p[0]), 0.15, 0.40)
    z = _clamp(float(cmd_p[2]), -0.15, 0.28)
    if hand_name == "left_hand":
        y = _clamp(float(cmd_p[1]), -0.05, 0.35)
    else:
        y = _clamp(float(cmd_p[1]), -0.35, 0.05)
    return [x, y, z]


def _ray_clamp_hand(p_base, dir_p, depth, hand_name):
    """Advance along p_base + depth * dir_p, stopping along the ray at workspace bounds."""
    y_lo, y_hi = (-0.05, 0.35) if hand_name == "left_hand" else (-0.35, 0.05)
    bounds = ((0.15, 0.40), (y_lo, y_hi), (-0.15, 0.28))

    # Start point clamped inside workspace
    p0 = [
        _clamp(float(p_base[0]), bounds[0][0], bounds[0][1]),
        _clamp(float(p_base[1]), bounds[1][0], bounds[1][1]),
        _clamp(float(p_base[2]), bounds[2][0], bounds[2][1]),
    ]
    if depth <= 0.0:
        tgt = [p_base[i] + depth * dir_p[i] for i in range(3)]
        return _clamp_hand_target(tgt, hand_name), False

    t_max = depth
    clamped = False
    for i in range(3):
        di = float(dir_p[i])
        lo, hi = bounds[i]
        if abs(di) < 1e-9:
            continue
        if di > 0.0:
            t_lim = (hi - p0[i]) / di
        else:
            t_lim = (lo - p0[i]) / di
        if t_lim < t_max:
            t_max = max(0.0, t_lim)
            clamped = True

    out = [
        _clamp(p0[0] + t_max * float(dir_p[0]), 0.15, 0.40),
        _clamp(p0[1] + t_max * float(dir_p[1]), y_lo, y_hi),
        _clamp(p0[2] + t_max * float(dir_p[2]), -0.15, 0.28),
    ]
    return out, clamped


def _select_posture_for_height(z_btn):
    if z_btn >= 0.67:
        return "stand", 0.65, 0.39
    elif z_btn >= 0.45:
        sh = _clamp(z_btn + 0.10, 0.57, 0.72)
        return "squat", sh, 0.36
    else:
        return "kneel", 0.65, 0.37


def _pose_clearance_ok(rx, ry, yaw_c, active_side, posture, panel, gates):
    cy = math.cos(yaw_c)
    sy = math.sin(yaw_c)
    lx = -sy
    ly = cy
    obs_boxes = (panel, gates[0], gates[1])

    def min_d(px, py):
        d = 1e9
        for b in obs_boxes:
            db = _dist_box_2d(px, py, b)
            if db < d:
                d = db
        return d

    d_pelvis = min_d(rx, ry)
    if d_pelvis < (0.295 if posture == "stand" else 0.305):
        return False, d_pelvis

    # Shoulders
    if min_d(rx + 0.21 * lx, ry + 0.21 * ly) < 0.125:
        return False, d_pelvis
    if min_d(rx - 0.21 * lx, ry - 0.21 * ly) < 0.125:
        return False, d_pelvis

    # Idle tucked hand (with finger margin)
    idle_y = -0.22 if active_side == "left_hand" else 0.22
    if min_d(rx + 0.17 * cy + idle_y * lx, ry + 0.17 * sy + idle_y * ly) < 0.13:
        return False, d_pelvis

    # Knees / toes
    kf = 0.17 if posture == "stand" else 0.23
    if min_d(rx + kf * cy + 0.11 * lx, ry + kf * sy + 0.11 * ly) < 0.075:
        return False, d_pelvis
    if min_d(rx + kf * cy - 0.11 * lx, ry + kf * sy - 0.11 * ly) < 0.075:
        return False, d_pelvis

    return True, d_pelvis


def _find_best_press_pose(pos_xy, curr_yaw, b_pos, b_norm, posture, squat_shift, panel, gates,
                          forced_side=None, push_margin=0.055):
    rx, ry = float(pos_xy[0]), float(pos_xy[1])
    bx, by = float(b_pos[0]), float(b_pos[1])
    bnx, bny = float(b_norm[0]), float(b_norm[1])

    # Must be on the pressable side of the button
    d_front = (rx - bx) * bnx + (ry - by) * bny
    if d_front < 0.22 or d_front > 0.56:
        return None

    heading_press = math.atan2(-bny, -bnx)
    push_x_w = bx - push_margin * bnx
    push_y_w = by - push_margin * bny

    sides = (forced_side,) if forced_side is not None else ("left_hand", "right_hand")
    x_max = 0.388 if posture == "stand" else 0.378
    shift_back = 0.025 if posture == "stand" else (squat_shift if posture == "squat" else 0.03)

    best = None
    for side in sides:
        y_lo, y_hi = (-0.015, 0.335) if side == "left_hand" else (-0.335, 0.015)
        for deg in range(-52, 53, 2):
            yaw_c = _wrap_angle(heading_press + math.radians(deg))
            cy = math.cos(yaw_c)
            sy = math.sin(yaw_c)

            pred_rx = rx - shift_back * cy
            pred_ry = ry - shift_back * sy

            tx, ty = _world_xy_to_pelvis(bx - pred_rx, by - pred_ry, yaw_c)
            px, py = _world_xy_to_pelvis(push_x_w - pred_rx, push_y_w - pred_ry, yaw_c)

            if not (0.16 <= tx <= x_max and 0.17 <= px <= x_max):
                continue
            if not (y_lo <= ty <= y_hi and y_lo <= py <= y_hi):
                continue

            ok, d_pelvis = _pose_clearance_ok(rx, ry, yaw_c, side, posture, panel, gates)
            if not ok:
                continue
            if posture == "squat":
                ok2, _ = _pose_clearance_ok(pred_rx, pred_ry, yaw_c, side, posture, panel, gates)
                if not ok2:
                    continue

            # Cost: prefer comfortable x headroom, natural shoulder lane, small turn, good clearance
            cost = (
                3.0 * max(0.0, px - 0.345)
                + 0.45 * abs(abs(py) - 0.21)
                + 0.07 * abs(_wrap_angle(yaw_c - curr_yaw))
                + 0.0018 * abs(deg)
                - 0.25 * min(0.45, d_pelvis)
            )
            if best is None or cost < best[0]:
                best = (cost, side, yaw_c, px, py)

    if best is None:
        return None
    return {"side": best[1], "yaw": best[2], "px": best[3], "py": best[4]}


def _compute_panel_path(start_xy, goal_xy, panel, gap_center, n_hat, wall_half_thick):
    goal_dist = _dist_box_2d(float(goal_xy[0]), float(goal_xy[1]), panel)
    start_dist = _dist_box_2d(float(start_xy[0]), float(start_xy[1]), panel)
    seg_inflate = min(0.38, max(0.24, min(goal_dist, start_dist) - 0.02))
    wall_min_n = wall_half_thick + 0.40

    def edge_ok(p1, p2, check_start_wall=True):
        if _seg_hits_box_2d(p1, p2, panel, inflate=seg_inflate):
            return False
        n1 = float(np.dot(p1 - gap_center, n_hat))
        n2 = float(np.dot(p2 - gap_center, n_hat))
        if n2 < wall_min_n:
            return False
        if check_start_wall and n1 < wall_min_n:
            return False
        return True

    if edge_ok(start_xy, goal_xy, check_start_wall=False):
        return [goal_xy]

    corners = _box_corners_2d(panel, inflate=0.58)
    nodes = [start_xy, goal_xy]
    for pt in corners:
        if float(np.dot(pt - gap_center, n_hat)) >= wall_min_n:
            nodes.append(pt)

    n_nodes = len(nodes)
    inf = 1e9
    dist_arr = [inf] * n_nodes
    prev_arr = [-1] * n_nodes
    used = [False] * n_nodes
    dist_arr[0] = 0.0

    for _ in range(n_nodes):
        u = -1
        best = inf
        for i in range(n_nodes):
            if not used[i] and dist_arr[i] < best:
                best = dist_arr[i]
                u = i
        if u == -1 or u == 1:
            break
        used[u] = True
        for v in range(n_nodes):
            if used[v]:
                continue
            if edge_ok(nodes[u], nodes[v], check_start_wall=(u != 0)):
                w = float(np.linalg.norm(nodes[v] - nodes[u]))
                if dist_arr[u] + w < dist_arr[v]:
                    dist_arr[v] = dist_arr[u] + w
                    prev_arr[v] = u

    if prev_arr[1] == -1:
        return [goal_xy]

    path = []
    cur = 1
    while cur != 0 and cur != -1:
        path.append(nodes[cur])
        cur = prev_arr[cur]
    path.reverse()
    return path


def _compute_press_stand(b_pos, b_norm, b_left, d_stand, lat_sign, panel, gap_center, n_hat, wall_half_thick):
    best_pt = None
    best_score = -1e9
    for ls in (lat_sign, 0.0, -lat_sign):
        pt = b_pos + d_stand * b_norm + ls * 0.10 * b_left
        d_p, pnx, pny = _dist_and_normal_box_2d(float(pt[0]), float(pt[1]), panel)
        if d_p < 0.35:
            pt = pt + (0.35 - d_p) * np.array([pnx, pny], dtype=float)
        sn = float(np.dot(pt - gap_center, n_hat))
        score = min(sn - (wall_half_thick + 0.42), 0.30) + (0.05 if ls == lat_sign else 0.0)
        if score > best_score:
            best_score = score
            best_pt = pt
    return best_pt


def _apply_post_gap_safety(v, pos, vel, panel, gap_center, n_hat, wall_half_thick, d_coast, panel_margin=0.35):
    vn = float(np.linalg.norm(v))
    if vn < 0.05:
        return np.zeros(2, dtype=float)

    v_out = v.copy()
    rx, ry = float(pos[0]), float(pos[1])
    vx, vy = float(vel[0]), float(vel[1])

    # Wall guard (stay on +n_hat side of wall)
    s_n = float(np.dot(pos - gap_center, n_hat))
    v_toward_wall = max(0.0, -float(np.dot(vel, n_hat)))
    wall_safe = wall_half_thick + 0.40
    if s_n < wall_safe + 0.06 or (s_n - _stop_dist(v_toward_wall, d_coast) < wall_safe):
        comp_n = float(np.dot(v_out, n_hat))
        if comp_n < 0.0:
            v_out = v_out - comp_n * n_hat
        if s_n < wall_safe:
            v_out = v_out + 0.35 * n_hat

    # Panel guard (current and coast-predicted)
    p_dist, pnx, pny = _dist_and_normal_box_2d(rx, ry, panel)
    p_norm = np.array([pnx, pny], dtype=float)
    v_into_p = max(0.0, -(vx * pnx + vy * pny))
    p_pred = p_dist - _stop_dist(v_into_p, d_coast)

    if p_dist < panel_margin or (v_into_p > 0.12 and p_pred < panel_margin - 0.02):
        comp_p = float(np.dot(v_out, p_norm))
        if comp_p < 0.0:
            v_out = v_out - comp_p * p_norm
        if p_dist < panel_margin - 0.04:
            v_out = v_out + 0.42 * p_norm

    new_norm = float(np.linalg.norm(v_out))
    if new_norm < 0.08:
        # Slide tangentially along panel if blocked
        tx, ty = -pny, pnx
        if tx * v[0] + ty * v[1] < 0.0:
            tx, ty = -tx, -ty
        v_out = np.array([0.42 * tx, 0.42 * ty], dtype=float)
        return v_out
    if new_norm < 0.41:
        v_out = v_out * (0.41 / new_norm)
    elif new_norm > 0.65:
        v_out = v_out * (0.65 / new_norm)
    return v_out


def _init_state(obs):
    gates = obs["gates"]
    box0, box1 = gates[0], gates[1]
    c0 = np.array(box0["center"][:2], dtype=float)
    c1 = np.array(box1["center"][:2], dtype=float)
    d = c1 - c0

    yaw0 = float(box0["yaw"])
    u0x = np.array([math.cos(yaw0), math.sin(yaw0)], dtype=float)
    u0y = np.array([-math.sin(yaw0), math.cos(yaw0)], dtype=float)
    t_hat = u0x if abs(float(np.dot(d, u0x))) >= abs(float(np.dot(d, u0y))) else u0y
    if float(np.dot(d, t_hat)) < 0.0:
        t_hat = -t_hat

    n_hat = np.array([-t_hat[1], t_hat[0]], dtype=float)
    start_xy = np.array(obs["robot"]["pos"][:2], dtype=float)
    panel_xy = np.array(obs["panel"]["center"][:2], dtype=float)
    if float(np.dot(panel_xy - start_xy, n_hat)) < 0.0:
        n_hat = -n_hat

    corners0 = _box_corners_2d(box0, inflate=0.0)
    corners1 = _box_corners_2d(box1, inflate=0.0)
    t0_max = float(np.max(corners0 @ t_hat))
    t1_min = float(np.min(corners1 @ t_hat))
    t_gap = 0.5 * (t0_max + t1_min)

    all_corners = np.vstack([corners0, corners1])
    proj_n = all_corners @ n_hat
    n_min = float(np.min(proj_n))
    n_max = float(np.max(proj_n))
    n_wall = 0.5 * (n_min + n_max)
    wall_half_thick = 0.5 * (n_max - n_min)
    gap_center = t_gap * t_hat + n_wall * n_hat

    # Pick sideways heading closer to initial robot yaw
    robot_yaw = float(obs["robot"]["yaw"])
    yaw_p = math.atan2(t_hat[1], t_hat[0])
    yaw_m = math.atan2(-t_hat[1], -t_hat[0])
    yaw_gap = yaw_p if abs(_wrap_angle(yaw_p - robot_yaw)) <= abs(_wrap_angle(yaw_m - robot_yaw)) else yaw_m

    h_gap = np.array([math.cos(yaw_gap), math.sin(yaw_gap)], dtype=float)
    fwd_sign = 1.0 if float(np.dot(h_gap, t_hat)) >= 0.0 else -1.0

    # Shift pelvis 3.5 cm backward from geometric gap center to equalize front (hands/toes) & rear clearance
    s_t_target = -0.035 * fwd_sign
    s_n_stage = -(wall_half_thick + 1.08)

    s_n_exit = wall_half_thick + 0.48
    for cand in (wall_half_thick + 0.48, wall_half_thick + 0.42, wall_half_thick + 0.36):
        p_dist = _dist_box_2d(
            float(gap_center[0] + cand * n_hat[0]),
            float(gap_center[1] + cand * n_hat[1]),
            obs["panel"],
        )
        s_n_exit = cand
        if p_dist >= 0.42:
            break

    z_btn = float(obs["button"]["pos"][2])
    target_posture, squat_height, d_stand = _select_posture_for_height(z_btn)
    squat_shift = 0.05 + 0.07 * (0.72 - squat_height) / 0.15

    b_pos = np.array(obs["button"]["pos"][:2], dtype=float)
    b_norm = np.array(obs["button"]["normal"][:2], dtype=float)
    bn_len = float(np.linalg.norm(b_norm))
    if bn_len > 1e-6:
        b_norm = b_norm / bn_len
    b_left = np.array([b_norm[1], -b_norm[0]], dtype=float)
    cand_p = b_pos + d_stand * b_norm + 0.10 * b_left
    cand_m = b_pos + d_stand * b_norm - 0.10 * b_left
    lat_sign = 1.0 if float(np.dot(cand_p - gap_center, n_hat)) >= float(np.dot(cand_m - gap_center, n_hat)) else -1.0

    # Check if already well-staged in front of gap
    s_n0 = float(np.dot(start_xy - gap_center, n_hat))
    s_t0 = float(np.dot(start_xy - gap_center, t_hat))
    init_phase = "STAGE_ALIGN" if (
        -(wall_half_thick + 1.50) <= s_n0 <= -(wall_half_thick + 0.80)
        and abs(s_t0 - s_t_target) <= 0.18
    ) else "APPROACH_GAP"

    lh_init = [
        _clamp(float(obs["robot"]["left_hand"]["pelvis"][0]), 0.15, 0.40),
        _clamp(float(obs["robot"]["left_hand"]["pelvis"][1]), -0.05, 0.35),
        _clamp(float(obs["robot"]["left_hand"]["pelvis"][2]), -0.15, 0.28),
    ]
    rh_init = [
        _clamp(float(obs["robot"]["right_hand"]["pelvis"][0]), 0.15, 0.40),
        _clamp(float(obs["robot"]["right_hand"]["pelvis"][1]), -0.35, 0.05),
        _clamp(float(obs["robot"]["right_hand"]["pelvis"][2]), -0.15, 0.28),
    ]

    return {
        "init": True,
        "phase": init_phase,
        "phase_t": float(obs["t"]),
        "t_hat": t_hat,
        "n_hat": n_hat,
        "gap_center": gap_center,
        "wall_half_thick": wall_half_thick,
        "yaw_gap": yaw_gap,
        "fwd_sign": fwd_sign,
        "s_t_target": s_t_target,
        "s_n_stage": s_n_stage,
        "s_n_exit": s_n_exit,
        "gap_i_t": 0.06 * fwd_sign,
        "gap_aborts": 0,
        "target_posture": target_posture,
        "squat_height": squat_height,
        "squat_shift": squat_shift,
        "d_stand": d_stand,
        "lat_sign": lat_sign,
        "d_coast": 0.28,
        "stop_ref_xy": None,
        "stop_ref_v": None,
        "stop_ref_spd": 0.0,
        "yaw_lead": 0.0,
        "yaw_lead_target": None,
        "press_side": "right_hand",
        "press_yaw": robot_yaw,
        "forced_side": None,
        "retry_off_idx": 0,
        "push_depth": -0.09,
        "push_clamped": False,
        "yaw_nudged": False,
        "corr_p": np.zeros(3, dtype=float),
        "btn_w_push": np.array(obs["button"]["pos"], dtype=float),
        "d_before_lower": 0.39,
        "retract_next": "CHECK_PRESS_POSE",
        "step_active": False,
        "step_t": 0.0,
        "step_start_xy": start_xy.copy(),
        "step_dir": np.array([1.0, 0.0], dtype=float),
        "step_target": start_xy.copy(),
        "step_is_backup": False,
        "stall_count": 0,
        "prev_lh": lh_init,
        "prev_rh": rh_init,
    }


def policy(obs, state):
    if not state.get("init", False):
        state.update(_init_state(obs))

    t = float(obs["t"])
    robot = obs["robot"]
    pos3 = np.array(robot["pos"], dtype=float)
    pos = pos3[:2]
    yaw = float(robot["yaw"])
    vel = np.array(robot["lin_vel"], dtype=float)
    speed = float(np.linalg.norm(vel))
    yaw_rate = float(robot["yaw_rate"])

    t_hat = state["t_hat"]
    n_hat = state["n_hat"]
    gap_center = state["gap_center"]
    wall_half_thick = state["wall_half_thick"]
    yaw_gap = state["yaw_gap"]
    fwd_sign = state["fwd_sign"]
    s_t_target = state["s_t_target"]
    s_n_stage = state["s_n_stage"]
    s_n_exit = state["s_n_exit"]

    rel_gap = pos - gap_center
    s_n = float(np.dot(rel_gap, n_hat))
    s_t = float(np.dot(rel_gap, t_hat))
    e_t = s_t - s_t_target
    v_n_meas = float(np.dot(vel, n_hat))
    vel_t = float(np.dot(vel, t_hat))

    btn = obs["button"]
    b_w = np.array(btn["pos"], dtype=float)
    b_pos = b_w[:2]
    b_n3 = np.array(btn["normal"], dtype=float)
    bn_len = float(np.linalg.norm(b_n3[:2]))
    if bn_len > 1e-6:
        b_n3 = np.array([b_n3[0] / bn_len, b_n3[1] / bn_len, 0.0], dtype=float)
    b_norm = b_n3[:2]
    b_left = np.array([b_norm[1], -b_norm[0]], dtype=float)
    b_left3 = np.array([b_left[0], b_left[1], 0.0], dtype=float)
    heading_press = math.atan2(-b_norm[1], -b_norm[0])

    panel = obs["panel"]
    gates = obs["gates"]

    # Online coast adaptation after a recorded stop settles
    if state["stop_ref_xy"] is not None and speed < 0.06:
        if state["stop_ref_spd"] >= 0.18:
            dxy = pos - state["stop_ref_xy"]
            coast_obs = float(np.dot(dxy, state["stop_ref_v"])) / state["stop_ref_spd"]
            if 0.06 <= coast_obs <= 0.55:
                state["d_coast"] = 0.65 * state["d_coast"] + 0.35 * coast_obs
        state["stop_ref_xy"] = None

    def set_phase(new_phase):
        state["phase"] = new_phase
        state["phase_t"] = t
        state["yaw_lead"] = 0.0
        state["yaw_lead_target"] = None

    def record_stop():
        if speed >= 0.18:
            state["stop_ref_xy"] = pos.copy()
            state["stop_ref_v"] = vel.copy()
            state["stop_ref_spd"] = speed

    base_vel = np.zeros(2, dtype=float)
    desired_yaw = yaw
    use_yaw_lead = False
    posture = "stand"
    squat_height = state["squat_height"]
    lh_tgt = TUCK_L
    rh_tgt = TUCK_R
    lh_slew = 0.055
    rh_slew = 0.055

    phase = state["phase"]
    dt_phase = t - state["phase_t"]

    # =====================================================================
    # PHASE 1: APPROACH_GAP — move to a clean runway before the wall gap
    # =====================================================================
    if phase == "APPROACH_GAP":
        stage_pt = gap_center + s_n_stage * n_hat + s_t_target * t_hat
        # If too close to wall and off-center, pull straight back first
        if s_n > -(wall_half_thick + 0.68) and abs(e_t) > 0.15:
            target_pt = gap_center + s_n_stage * n_hat + s_t * t_hat
        else:
            target_pt = stage_pt

        diff = target_pt - pos
        dist_pt = float(np.linalg.norm(diff))
        u_dir = diff / max(dist_pt, 1e-6)
        v_along = float(np.dot(vel, u_dir))
        coast = _stop_dist(max(0.0, v_along), state["d_coast"])

        if dist_pt < 1.15:
            desired_yaw = yaw_gap
        else:
            desired_yaw = math.atan2(diff[1], diff[0])

        in_runway = (
            -(wall_half_thick + 1.48) <= s_n <= -(wall_half_thick + 0.80)
            and abs(e_t) <= 0.16
        )
        should_stop = (
            (target_pt is stage_pt and v_along > 0.10 and dist_pt <= coast + 0.05)
            or (target_pt is stage_pt and dist_pt <= 0.12)
            or (in_runway and v_along > 0.10 and abs(e_t + 0.25 * vel_t) <= 0.14)
        )
        if should_stop:
            record_stop()
            base_vel = np.zeros(2, dtype=float)
            desired_yaw = yaw_gap
            set_phase("STAGE_ALIGN")
        else:
            heading_err = abs(_wrap_angle(desired_yaw - yaw))
            max_spd = 0.42 if (heading_err > 0.45 or dist_pt < 0.75) else 0.58
            cmd_spd = _clamp(0.42 + 0.30 * max(0.0, dist_pt - 0.50), 0.42, max_spd)
            v_cmd = u_dir * cmd_spd
            # Never coast into the wall while staging
            if s_n + _stop_dist(max(0.0, v_n_meas), state["d_coast"]) >= -(wall_half_thick + 0.62):
                vn_c = float(np.dot(v_cmd, n_hat))
                if vn_c > 0.0:
                    v_cmd = v_cmd - vn_c * n_hat
                if s_n > -(wall_half_thick + 0.68):
                    v_cmd = v_cmd - 0.42 * n_hat
                vn_norm = float(np.linalg.norm(v_cmd))
                if vn_norm >= 0.05:
                    v_cmd = v_cmd * (_clamp(vn_norm, 0.42, 0.52) / vn_norm)
            base_vel = v_cmd

    # =====================================================================
    # PHASE 2: STAGE_ALIGN — stop and turn cleanly to sideways yaw_gap
    # =====================================================================
    elif phase == "STAGE_ALIGN":
        desired_yaw = yaw_gap
        use_yaw_lead = True
        base_vel = np.zeros(2, dtype=float)
        yaw_err = abs(_wrap_angle(yaw_gap - yaw))

        settled = (
            (speed < 0.08 and yaw_err < 0.08 and abs(yaw_rate) < 0.25)
            or (dt_phase > 2.2 and speed < 0.10 and yaw_err < 0.12)
            or (dt_phase > 3.5 and speed < 0.14 and yaw_err < 0.18)
        )
        if settled:
            if s_n > -(wall_half_thick + 0.75):
                # Too close to wall for clean runway -> back up cleanly
                set_phase("GAP_BACKUP")
            elif abs(e_t) > (0.20 if state["gap_aborts"] == 0 else 0.14):
                # Too far laterally -> re-stage via APPROACH_GAP
                set_phase("APPROACH_GAP")
            else:
                state["gap_i_t"] = 0.06 * fwd_sign
                set_phase("PASS_GAP")

    # =====================================================================
    # PHASE 3: GAP_BACKUP — reverse cleanly away from wall if misaligned
    # =====================================================================
    elif phase == "GAP_BACKUP":
        desired_yaw = yaw_gap
        if s_n <= -(wall_half_thick + 1.00):
            record_stop()
            base_vel = np.zeros(2, dtype=float)
            set_phase("STAGE_ALIGN")
        else:
            v_t = _clamp(-1.1 * e_t - 0.35 * vel_t, -0.22, 0.22)
            v_n = -max(0.38, math.sqrt(max(0.0, 0.46 * 0.46 - v_t * v_t)))
            base_vel = v_n * n_hat + v_t * t_hat

    # =====================================================================
    # PHASE 4: PASS_GAP — smooth PI+D sideways traversal through 0.55 m gap
    # =====================================================================
    elif phase == "PASS_GAP":
        desired_yaw = yaw_gap
        yaw_err = abs(_wrap_angle(yaw_gap - yaw))

        # Check panel clearance once exiting wall
        p_dist, pnx, pny = _dist_and_normal_box_2d(float(pos[0]), float(pos[1]), panel)
        v_into_p = max(0.0, -(float(vel[0]) * pnx + float(vel[1]) * pny))
        p_pred = p_dist - _stop_dist(v_into_p, state["d_coast"])

        if s_n >= s_n_exit or (s_n >= wall_half_thick + 0.34 and p_pred <= 0.44):
            record_stop()
            base_vel = np.zeros(2, dtype=float)
            set_phase("POST_GAP_SETTLE")
        else:
            # Pre-entry alignment guard: abort BEFORE leading hand gets near wall face
            s_n_check = s_n + 0.30 * max(0.0, v_n_meas)
            if s_n < -(wall_half_thick + 0.34) and s_n_check >= -(wall_half_thick + 0.50):
                e_t_pred = e_t + 0.20 * vel_t
                e_fwd = e_t * fwd_sign
                e_fwd_pred = e_t_pred * fwd_sign
                # Strict on front/hand side (+0.065), balanced on rear side (-0.075)
                bad_lat = (
                    e_fwd > 0.065 or e_fwd_pred > 0.075
                    or e_fwd < -0.075 or e_fwd_pred < -0.085
                )
                if bad_lat or yaw_err > 0.17:
                    state["gap_aborts"] += 1
                    # Reverse immediately (no zero-velocity tick)
                    v_t = _clamp(-1.0 * e_t, -0.18, 0.18)
                    base_vel = -0.45 * n_hat + v_t * t_hat
                    set_phase("GAP_BACKUP")

            if state["phase"] == "PASS_GAP":
                # Update integral term once moving to cancel sideways backward drift
                if v_n_meas > 0.10:
                    state["gap_i_t"] = _clamp(state["gap_i_t"] - 0.50 * e_t * 0.1, -0.18, 0.18)

                if s_n < -(wall_half_thick + 0.60) and abs(e_t) > 0.07:
                    # On runway: angle decisively onto centerline before reaching wall
                    v_t = _clamp(-1.80 * e_t - 0.50 * vel_t + state["gap_i_t"], -0.34, 0.34)
                    v_n = max(0.28, math.sqrt(max(0.0, 0.43 * 0.43 - v_t * v_t)))
                else:
                    # Near and inside gap: gentle, well-damped centering at steady min speed
                    v_t = _clamp(-1.45 * e_t - 0.45 * vel_t + state["gap_i_t"], -0.20, 0.20)
                    v_n = 0.42
                base_vel = v_n * n_hat + v_t * t_hat

    # =====================================================================
    # PHASE 5: POST_GAP_SETTLE — finish braking past gap, check reach
    # =====================================================================
    elif phase == "POST_GAP_SETTLE":
        desired_yaw = yaw_gap if s_n < wall_half_thick + 0.38 else heading_press
        base_vel = np.zeros(2, dtype=float)
        if speed < 0.08 or dt_phase > 1.8:
            # Check if button is already reachable right here!
            pose = _find_best_press_pose(
                pos, yaw, b_pos, b_norm,
                state["target_posture"], state["squat_shift"],
                panel, gates, forced_side=state["forced_side"],
            )
            if pose is not None and s_n >= wall_half_thick + 0.36:
                state["press_side"] = pose["side"]
                state["press_yaw"] = pose["yaw"]
                set_phase("TURN_TO_PRESS")
            else:
                set_phase("NAV_TO_PANEL")

    # =====================================================================
    # PHASE 6: NAV_TO_PANEL — route safely around panel to press_stand
    # =====================================================================
    elif phase == "NAV_TO_PANEL":
        press_stand = _compute_press_stand(
            b_pos, b_norm, b_left, state["d_stand"], state["lat_sign"],
            panel, gap_center, n_hat, wall_half_thick,
        )
        path = _compute_panel_path(pos, press_stand, panel, gap_center, n_hat, wall_half_thick)
        if len(path) > 1 and float(np.linalg.norm(path[0] - pos)) < 0.28:
            path = path[1:]
        wp = path[0]
        is_final = (len(path) == 1)

        diff = wp - pos
        dist_wp = float(np.linalg.norm(diff))
        u_dir = diff / max(dist_wp, 1e-6)
        v_along = float(np.dot(vel, u_dir))
        coast = _stop_dist(max(0.0, v_along), state["d_coast"])

        if is_final and dist_wp < 0.95:
            desired_yaw = heading_press
        else:
            desired_yaw = math.atan2(diff[1], diff[0])

        # Also check predictive panel stop on final leg
        p_dist, pnx, pny = _dist_and_normal_box_2d(float(pos[0]), float(pos[1]), panel)
        v_into_p = max(0.0, -(float(vel[0]) * pnx + float(vel[1]) * pny))
        p_pred = p_dist - _stop_dist(v_into_p, state["d_coast"])

        if is_final and (
            (v_along > 0.10 and dist_wp <= coast + 0.04)
            or dist_wp <= 0.10
            or (v_into_p > 0.12 and p_pred <= 0.34)
        ):
            record_stop()
            base_vel = np.zeros(2, dtype=float)
            desired_yaw = heading_press
            set_phase("CHECK_PRESS_POSE")
        else:
            heading_err = abs(_wrap_angle(desired_yaw - yaw))
            if is_final:
                max_spd = 0.42 if (dist_wp < 0.85 or heading_err > 0.45) else 0.54
                cmd_spd = _clamp(0.42 + 0.25 * max(0.0, dist_wp - 0.55), 0.42, max_spd)
                margin = 0.34
            else:
                max_spd = 0.42 if heading_err > 0.45 else 0.58
                cmd_spd = max_spd
                margin = 0.44
            raw_v = u_dir * cmd_spd
            base_vel = _apply_post_gap_safety(
                raw_v, pos, vel, panel, gap_center, n_hat, wall_half_thick, state["d_coast"], panel_margin=margin
            )

    # =====================================================================
    # PHASE 7: CHECK_PRESS_POSE — settle & search in-place or fine-adjust
    # =====================================================================
    elif phase == "CHECK_PRESS_POSE":
        desired_yaw = heading_press
        base_vel = np.zeros(2, dtype=float)

        if state["step_active"]:
            # Execute sustained motion-terminated micro-step (NA02 / NA07 / NA12)
            step_dt = t - state["step_t"]
            s_dir = state["step_dir"]
            s_tgt = state["step_target"]
            v_along = float(np.dot(vel, s_dir))
            moved = float(np.dot(pos - state["step_start_xy"], s_dir))
            rem = float(np.dot(s_tgt - pos, s_dir))

            p_dist, pnx, pny = _dist_and_normal_box_2d(float(pos[0]), float(pos[1]), panel)
            v_into_p = max(0.0, -(float(vel[0]) * pnx + float(vel[1]) * pny))
            too_close_panel = (not state["step_is_backup"]) and (
                p_dist < 0.31 or (v_into_p > 0.10 and p_dist - 0.55 * v_into_p < 0.315)
            )
            too_close_wall = (s_n < wall_half_thick + 0.38) and (float(np.dot(s_dir, n_hat)) < -0.1)

            v_in_btn = max(0.0, -float(np.dot(vel, b_norm)))
            d_btn_now = float(np.dot(pos - b_pos, b_norm))
            in_target_pred = (not state["step_is_backup"]) and (
                v_in_btn > 0.10 and (d_btn_now - 0.55 * v_in_btn) <= state["d_stand"] + 0.01
            )

            motion_started = (v_along >= 0.12) or (moved >= 0.045)
            max_dur = 0.85 + 0.16 * min(state["stall_count"], 3)
            if state["step_is_backup"]:
                done_step = (rem <= 0.14 * max(0.0, v_along) + 0.03) or too_close_wall or (step_dt >= 1.8)
            else:
                done_step = (
                    too_close_panel
                    or too_close_wall
                    or (motion_started and (rem <= 0.45 * max(0.0, v_along) + 0.02 or in_target_pred))
                    or (step_dt >= max_dur)
                )

            if done_step:
                record_stop()
                state["step_active"] = False
                state["phase_t"] = t
                if moved < 0.03:
                    state["stall_count"] = min(state["stall_count"] + 1, 4)
                else:
                    state["stall_count"] = 0
                base_vel = np.zeros(2, dtype=float)
            else:
                base_vel = (0.43 if state["step_is_backup"] else 0.41) * s_dir
        else:
            # Settling before checking reachability
            if speed < 0.07 or dt_phase > 1.6:
                pose = _find_best_press_pose(
                    pos, yaw, b_pos, b_norm,
                    state["target_posture"], state["squat_shift"],
                    panel, gates, forced_side=state["forced_side"],
                )
                if pose is not None:
                    state["press_side"] = pose["side"]
                    state["press_yaw"] = pose["yaw"]
                    state["stall_count"] = 0
                    set_phase("TURN_TO_PRESS")
                else:
                    # Diagnose why no pose was found and plan adjustment
                    p_dist, pnx, pny = _dist_and_normal_box_2d(float(pos[0]), float(pos[1]), panel)
                    d_front = float(np.dot(pos - b_pos, b_norm))
                    press_stand = _compute_press_stand(
                        b_pos, b_norm, b_left, state["d_stand"], state["lat_sign"],
                        panel, gap_center, n_hat, wall_half_thick,
                    )
                    dp = press_stand - pos
                    err_dist = float(np.linalg.norm(dp))

                    if p_dist < 0.315 or d_front < 0.27:
                        # Too close to panel -> back away cleanly along +b_norm
                        back_dist = 0.28
                        tgt = pos + back_dist * b_norm
                        if float(np.dot(tgt - gap_center, n_hat)) < wall_half_thick + 0.44:
                            # Wall behind us -> step away from panel along panel normal/tangent
                            tgt = pos + 0.22 * np.array([pnx, pny], dtype=float)
                        bdir = tgt - pos
                        bl = max(float(np.linalg.norm(bdir)), 1e-6)
                        state["step_active"] = True
                        state["step_t"] = t
                        state["step_start_xy"] = pos.copy()
                        state["step_dir"] = bdir / bl
                        state["step_target"] = tgt
                        state["step_is_backup"] = True
                    elif d_front < 0.15 or err_dist > 0.55:
                        set_phase("NAV_TO_PANEL")
                    else:
                        # Small fine adjustment -> oblique step if closing small normal distance (NA07/NA12)
                        need_in = d_front - state["d_stand"]
                        need_lat = float(np.dot(press_stand - pos, b_left))
                        if 0.03 < need_in < 0.22 and abs(need_lat) < 0.16:
                            fwd_frac = _clamp(need_in / 0.25, 0.24, 0.72)
                            lat_frac = math.sqrt(max(0.0, 1.0 - fwd_frac * fwd_frac))
                            # Choose lateral side with more wall clearance or toward press_stand
                            s_lat = 1.0 if need_lat >= 0.0 else -1.0
                            cand1 = pos - 0.15 * b_norm + 0.20 * s_lat * b_left
                            cand2 = pos - 0.15 * b_norm - 0.20 * s_lat * b_left
                            if float(np.dot(cand2 - gap_center, n_hat)) > float(np.dot(cand1 - gap_center, n_hat)) + 0.08:
                                s_lat = -s_lat
                            s_dir = -fwd_frac * b_norm + s_lat * lat_frac * b_left
                            s_dir = s_dir / max(float(np.linalg.norm(s_dir)), 1e-6)
                            step_len = need_in / max(fwd_frac, 0.2)
                            s_tgt = pos + step_len * s_dir
                        else:
                            s_dir = dp / max(err_dist, 1e-6)
                            s_tgt = press_stand
                        state["step_active"] = True
                        state["step_t"] = t
                        state["step_start_xy"] = pos.copy()
                        state["step_dir"] = s_dir
                        state["step_target"] = s_tgt
                        state["step_is_backup"] = False

    # =====================================================================
    # PHASE 8: TURN_TO_PRESS — rotate in place to press_yaw before reaching
    # =====================================================================
    elif phase == "TURN_TO_PRESS":
        desired_yaw = state["press_yaw"]
        use_yaw_lead = True
        base_vel = np.zeros(2, dtype=float)
        yaw_err = abs(_wrap_angle(desired_yaw - yaw))

        ready = (
            (yaw_err < 0.075 and speed < 0.06 and abs(yaw_rate) < 0.20)
            or (dt_phase > 2.0 and yaw_err < 0.13 and speed < 0.08)
            or (dt_phase > 3.0 and speed < 0.10)
        )
        if ready:
            state["corr_p"] = np.zeros(3, dtype=float)
            state["yaw_nudged"] = False
            state["push_clamped"] = False
            if state["target_posture"] == "stand":
                set_phase("ALIGN_HAND")
            else:
                state["d_before_lower"] = float(np.dot(pos - b_pos, b_norm))
                set_phase("LOWER_POSTURE")

    # =====================================================================
    # PHASE 9: LOWER_POSTURE — squat or kneel with hands tucked (NA15)
    # =====================================================================
    elif phase == "LOWER_POSTURE":
        desired_yaw = state["press_yaw"]
        base_vel = np.zeros(2, dtype=float)
        posture = state["target_posture"]
        squat_height = state["squat_height"]

        if posture == "squat":
            ready = (abs(pos3[2] - squat_height) < 0.035 and dt_phase >= 0.6 and speed < 0.06) or dt_phase >= 2.0
        else:
            ready = (pos3[2] < 0.54 and dt_phase >= 1.2 and speed < 0.06) or dt_phase >= 2.8

        if ready:
            if posture == "squat":
                obs_shift = float(np.dot(pos - b_pos, b_norm)) - state["d_before_lower"]
                if -0.02 <= obs_shift <= 0.16:
                    state["squat_shift"] = _clamp(0.5 * state["squat_shift"] + 0.5 * obs_shift, 0.04, 0.15)
            R_w2p = _get_R_w2p(robot, pos3, yaw, use_3d=True)
            b_p = R_w2p @ (b_w - pos3)
            if float(b_p[0]) > 0.425:
                # Squat shifted pelvis too far back -> stand up and step closer
                state["d_stand"] = max(0.30, state["d_before_lower"] - 0.045)
                state["retract_next"] = "CHECK_PRESS_POSE"
                set_phase("RISE_POSTURE")
            else:
                state["corr_p"] = np.zeros(3, dtype=float)
                set_phase("ALIGN_HAND")

    # =====================================================================
    # PHASE 10: ALIGN_HAND — lift active hand smoothly to pre-contact hover
    # =====================================================================
    elif phase == "ALIGN_HAND":
        desired_yaw = state["press_yaw"]
        base_vel = np.zeros(2, dtype=float)
        posture = state["target_posture"]
        squat_height = state["squat_height"]
        hand_name = state["press_side"]
        use_3d = (posture != "stand")
        R_w2p = _get_R_w2p(robot, pos3, yaw, use_3d=use_3d)

        off_lat, off_z = RETRY_OFFSETS[state["retry_off_idx"]]
        standoff_w = b_w + 0.105 * b_n3 + off_lat * b_left3 + np.array([0.0, 0.0, off_z], dtype=float)
        h_w = np.array(robot[hand_name]["world"], dtype=float)
        err_w = standoff_w - h_w
        err_perp = err_w - float(np.dot(err_w, b_n3)) * b_n3

        # Gentle bounded pre-alignment feedback (squat/kneel for sag; lateral-only for standing per NA20/NA33)
        if dt_phase >= 0.40:
            err_p = R_w2p @ err_perp
            if use_3d:
                state["corr_p"][1] = _clamp(state["corr_p"][1] + 0.14 * float(err_p[1]), -0.07, 0.07)
                state["corr_p"][2] = _clamp(state["corr_p"][2] + 0.16 * float(err_p[2]), -0.06, 0.09)
            else:
                # Standing: keep nominal z steady (NA33), gentle lateral-only trim
                if abs(float(err_p[1])) < 0.08:
                    state["corr_p"][1] = _clamp(state["corr_p"][1] + 0.08 * float(err_p[1]), -0.035, 0.035)

        tgt_p = R_w2p @ (standoff_w - pos3) + state["corr_p"]
        clamped_hand = _clamp_hand_target(tgt_p, hand_name)
        if hand_name == "left_hand":
            lh_tgt = clamped_hand
        else:
            rh_tgt = clamped_hand

        if (float(np.linalg.norm(err_perp)) < 0.032 and dt_phase >= 0.55) or dt_phase >= 1.35:
            state["btn_w_push"] = b_w.copy()
            state["push_depth"] = -0.09
            state["push_clamped"] = False
            set_phase("PUSH_BUTTON")

    # =====================================================================
    # PHASE 11: PUSH_BUTTON — advance smoothly along inward normal & press
    # =====================================================================
    elif phase == "PUSH_BUTTON":
        desired_yaw = state["press_yaw"]
        base_vel = np.zeros(2, dtype=float)
        posture = state["target_posture"]
        squat_height = state["squat_height"]
        hand_name = state["press_side"]
        use_3d = (posture != "stand")
        R_w2p = _get_R_w2p(robot, pos3, yaw, use_3d=use_3d)

        if btn["pressed"]:
            # Hold hand steady once pressed to avoid post-press panel brush
            lh_tgt = state["prev_lh"]
            rh_tgt = state["prev_rh"]
            lh_slew = 0.02
            rh_slew = 0.02
        else:
            state["push_depth"] = min(0.105, state["push_depth"] + 0.018)
            off_lat, off_z = RETRY_OFFSETS[state["retry_off_idx"]]
            base_w = state["btn_w_push"] + off_lat * b_left3 + np.array([0.0, 0.0, off_z], dtype=float)
            p_base = R_w2p @ (base_w - pos3) + state["corr_p"]
            dir_p = R_w2p @ (-b_n3)

            clamped_hand, is_clamped = _ray_clamp_hand(p_base, dir_p, state["push_depth"], hand_name)
            if is_clamped:
                state["push_clamped"] = True

            if hand_name == "left_hand":
                lh_tgt = clamped_hand
                lh_slew = 0.032
            else:
                rh_tgt = clamped_hand
                rh_slew = 0.032

            # Mid-push standing yaw nudge if workspace x/y saturated (NA01)
            if posture == "stand" and dt_phase >= 1.1 and is_clamped and not state["yaw_nudged"]:
                cand_yaw = _wrap_angle(state["press_yaw"] + (-0.11 if hand_name == "left_hand" else 0.11))
                ok_c, _ = _pose_clearance_ok(float(pos[0]), float(pos[1]), cand_yaw, hand_name, posture, panel, gates)
                if ok_c:
                    state["press_yaw"] = cand_yaw
                state["yaw_nudged"] = True

            # Retry diagnosis if push stalled without actuating button
            if dt_phase >= 2.2:
                h_w = np.array(robot[hand_name]["world"], dtype=float)
                h_gap_n = float(np.dot(h_w - state["btn_w_push"], b_n3))
                d_now = float(np.dot(pos - b_pos, b_norm))

                if state["push_clamped"] and h_gap_n > 0.005:
                    # Ran out of reach short of full press -> step strictly closer or switch hand (NA19)
                    if d_now > 0.335:
                        state["d_stand"] = max(0.315, min(state["d_stand"], d_now) - 0.04)
                    else:
                        state["forced_side"] = "right_hand" if hand_name == "left_hand" else "left_hand"
                        state["retry_off_idx"] = 0
                    state["retract_next"] = "CHECK_PRESS_POSE"
                    set_phase("RETRACT_HAND")
                elif state["retry_off_idx"] + 1 < len(RETRY_OFFSETS):
                    # Try next small (lat, z) offset from standoff
                    state["retry_off_idx"] += 1
                    state["retract_next"] = "ALIGN_HAND"
                    set_phase("RETRACT_HAND")
                else:
                    # Exhausted offsets -> switch hand and step slightly closer
                    state["forced_side"] = "right_hand" if hand_name == "left_hand" else "left_hand"
                    state["retry_off_idx"] = 0
                    state["d_stand"] = max(0.315, min(state["d_stand"], d_now) - 0.03)
                    state["retract_next"] = "CHECK_PRESS_POSE"
                    set_phase("RETRACT_HAND")

    # =====================================================================
    # PHASE 12: RETRACT_HAND — slew active hand cleanly back to tuck
    # =====================================================================
    elif phase == "RETRACT_HAND":
        desired_yaw = state["press_yaw"]
        base_vel = np.zeros(2, dtype=float)
        posture = state["target_posture"]
        squat_height = state["squat_height"]
        hand_name = state["press_side"]
        hp = robot[hand_name]["pelvis"]

        if state["retract_next"] == "ALIGN_HAND":
            # Pull back just to standoff if trying another offset
            if float(hp[0]) < 0.24 or dt_phase >= 0.7:
                state["corr_p"] = np.zeros(3, dtype=float)
                set_phase("ALIGN_HAND")
        else:
            if (float(hp[0]) < 0.20 and dt_phase >= 0.4) or dt_phase >= 1.1:
                if posture != "stand":
                    set_phase("RISE_POSTURE")
                else:
                    set_phase("CHECK_PRESS_POSE")

    # =====================================================================
    # PHASE 13: RISE_POSTURE — stand up with both hands tucked (NA15)
    # =====================================================================
    elif phase == "RISE_POSTURE":
        desired_yaw = state["press_yaw"]
        base_vel = np.zeros(2, dtype=float)
        posture = "stand"
        if (pos3[2] > 0.73 and dt_phase >= 0.6) or dt_phase >= 2.2:
            set_phase("CHECK_PRESS_POSE")

    # =====================================================================
    # Standing-still yaw deadband compensation & output invariants
    # =====================================================================
    if posture != "stand" or pos3[2] < 0.70:
        base_vel = np.zeros(2, dtype=float)

    vel_norm = float(np.linalg.norm(base_vel))
    if vel_norm < 0.05:
        base_vel = np.zeros(2, dtype=float)
        if use_yaw_lead:
            if state["yaw_lead_target"] is None or abs(_wrap_angle(desired_yaw - state["yaw_lead_target"])) > 0.15:
                state["yaw_lead"] = 0.0
                state["yaw_lead_target"] = desired_yaw
            y_err = _wrap_angle(desired_yaw - yaw)
            if abs(y_err) > 0.05 and abs(yaw_rate) < 0.12:
                step_lead = 0.10 * (1.0 if y_err > 0.0 else -1.0) * min(1.0, abs(y_err) / 0.12)
                state["yaw_lead"] = _clamp(state["yaw_lead"] + step_lead, -0.35, 0.35)
            elif abs(y_err) < 0.035:
                state["yaw_lead"] *= 0.5
            cmd_heading = _smooth_heading(yaw, _wrap_angle(desired_yaw + state["yaw_lead"]))
        else:
            state["yaw_lead"] = 0.0
            cmd_heading = _smooth_heading(yaw, desired_yaw)
    else:
        state["yaw_lead"] = 0.0
        posture = "stand"
        lh_tgt = TUCK_L
        rh_tgt = TUCK_R
        if vel_norm < 0.40:
            base_vel = base_vel * (0.40 / vel_norm)
        elif vel_norm > 0.75:
            base_vel = base_vel * (0.75 / vel_norm)
        cmd_heading = _smooth_heading(yaw, desired_yaw)

    lh_cmd = _clamp_hand_target(_slew_vec3(lh_tgt, state["prev_lh"], lh_slew), "left_hand")
    rh_cmd = _clamp_hand_target(_slew_vec3(rh_tgt, state["prev_rh"], rh_slew), "right_hand")
    state["prev_lh"] = lh_cmd
    state["prev_rh"] = rh_cmd

    action = {
        "base_velocity": [float(base_vel[0]), float(base_vel[1])],
        "heading": float(cmd_heading),
        "left_hand": lh_cmd,
        "right_hand": rh_cmd,
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = float(squat_height)

    return action, state
