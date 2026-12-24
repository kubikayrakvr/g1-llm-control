import math
import numpy as np


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _clamp_hand(pt, side):
    y_lo, y_hi = (-0.05, 0.35) if side == "left" else (-0.35, 0.05)
    return [
        float(_clamp(pt[0], 0.15, 0.40)),
        float(_clamp(pt[1], y_lo, y_hi)),
        float(_clamp(pt[2], -0.15, 0.28)),
    ]


def _slew(target, prev, max_step=0.055):
    if prev is None:
        return [float(target[0]), float(target[1]), float(target[2])]
    dx = target[0] - prev[0]
    dy = target[1] - prev[1]
    dz = target[2] - prev[2]
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d <= max_step or d < 1e-9:
        return [float(target[0]), float(target[1]), float(target[2])]
    s = max_step / d
    return [float(prev[0] + dx * s), float(prev[1] + dy * s), float(prev[2] + dz * s)]


def _box_corners_2d(box):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    c, s = math.cos(float(box["yaw"])), math.sin(float(box["yaw"]))
    ux, uy = c, s
    vx, vy = -s, c
    corners = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            corners.append(
                np.array([cx + sx * hx * ux + sy * hy * vx,
                          cy + sx * hx * uy + sy * hy * vy], dtype=float)
            )
    return corners


def _dist_normal_box_2d(p, box):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    yaw = float(box["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = float(p[0]) - cx, float(p[1]) - cy
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    qx = _clamp(lx, -hx, hx)
    qy = _clamp(ly, -hy, hy)
    rx, ry = lx - qx, ly - qy
    d = math.hypot(rx, ry)
    if d > 1e-9:
        nlx, nly = rx / d, ry / d
        nx = nlx * c - nly * s
        ny = nlx * s + nly * c
        return d, np.array([nx, ny], dtype=float)
    # Inside box
    ex, ey = hx - abs(lx), hy - abs(ly)
    if ex <= ey:
        nlx = 1.0 if lx >= 0.0 else -1.0
        nly = 0.0
        sd = -ex
    else:
        nlx = 0.0
        nly = 1.0 if ly >= 0.0 else -1.0
        sd = -ey
    nx = nlx * c - nly * s
    ny = nlx * s + nly * c
    return sd, np.array([nx, ny], dtype=float)


def _seg_box_clear(p0, p1, box, margin, skip_start=0.0):
    diff = p1 - p0
    L = float(np.linalg.norm(diff))
    if L < 1e-6:
        d, _ = _dist_normal_box_2d(p0, box)
        return d >= margin
    n_steps = max(4, int(math.ceil(L / 0.08)))
    for i in range(n_steps + 1):
        frac = i / float(n_steps)
        if frac * L < skip_start:
            continue
        pt = p0 + frac * diff
        d, _ = _dist_normal_box_2d(pt, box)
        if d < margin:
            return False
    return True


def _extract_wall_geom(gates, btn_xy, start_xy):
    b0, b1 = gates[0], gates[1]
    c0 = np.array(b0["center"][:2], dtype=float)
    c1 = np.array(b1["center"][:2], dtype=float)
    d_vec = c1 - c0
    yaw0 = float(b0["yaw"])
    u0 = np.array([math.cos(yaw0), math.sin(yaw0)], dtype=float)
    v0 = np.array([-math.sin(yaw0), math.cos(yaw0)], dtype=float)
    if abs(float(np.dot(d_vec, u0))) >= abs(float(np.dot(d_vec, v0))):
        t_wall = u0.copy()
        n_wall = v0.copy()
    else:
        t_wall = v0.copy()
        n_wall = u0.copy()
    if float(np.dot(d_vec, t_wall)) < 0.0:
        t_wall = -t_wall

    corners0 = _box_corners_2d(b0)
    corners1 = _box_corners_2d(b1)
    t0s = [float(np.dot(p, t_wall)) for p in corners0]
    t1s = [float(np.dot(p, t_wall)) for p in corners1]
    n0s = [float(np.dot(p, n_wall)) for p in corners0]
    n1s = [float(np.dot(p, n_wall)) for p in corners1]

    t0_max = max(t0s)
    t1_min = min(t1s)
    if t0_max > t1_min:
        t0_max = max(t1s)
        t1_min = min(t0s)

    gap_t_center = 0.5 * (t0_max + t1_min)
    gap_width = max(0.30, t1_min - t0_max)
    wall_n_min = min(min(n0s), min(n1s))
    wall_n_max = max(max(n0s), max(n1s))
    wall_n_center = 0.5 * (wall_n_min + wall_n_max)
    wall_half_thick = 0.5 * (wall_n_max - wall_n_min)

    gap_center = gap_t_center * t_wall + wall_n_center * n_wall
    if float(np.dot(btn_xy - gap_center, n_wall)) < 0.0:
        n_wall = -n_wall
    # Ensure start_xy is on negative n_wall side when unambiguous
    if float(np.dot(start_xy - gap_center, n_wall)) > 0.0 and float(np.dot(btn_xy - gap_center, n_wall)) < 0.0:
        n_wall = -n_wall
    # Right-handed t_wall = left of n_wall
    t_wall = np.array([-n_wall[1], n_wall[0]], dtype=float)

    return {
        "gap_center": gap_center,
        "n_through": n_wall,
        "t_wall": t_wall,
        "gap_width": gap_width,
        "wall_half_thick": wall_half_thick,
    }


def _world_to_pelvis_yaw(vec3, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        vec3[0] * c + vec3[1] * s,
        -vec3[0] * s + vec3[1] * c,
        vec3[2],
    ], dtype=float)


def _reconstruct_R_w2p(obs, use_3d):
    yaw = float(obs["robot"]["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    if not use_3d:
        return R_yaw
    p_pos = np.array(obs["robot"]["pos"], dtype=float)
    lh_w = np.array(obs["robot"]["left_hand"]["world"], dtype=float) - p_pos
    rh_w = np.array(obs["robot"]["right_hand"]["world"], dtype=float) - p_pos
    lh_p = np.array(obs["robot"]["left_hand"]["pelvis"], dtype=float)
    rh_p = np.array(obs["robot"]["right_hand"]["pelvis"], dtype=float)
    nlw, nrw = float(np.linalg.norm(lh_w)), float(np.linalg.norm(rh_w))
    nlp, nrp = float(np.linalg.norm(lh_p)), float(np.linalg.norm(rh_p))
    if nlw < 0.08 or nrw < 0.08 or nlp < 0.08 or nrp < 0.08:
        return R_yaw
    cr_w = np.cross(lh_w, rh_w)
    cr_p = np.cross(lh_p, rh_p)
    ncw, ncp = float(np.linalg.norm(cr_w)), float(np.linalg.norm(cr_p))
    if ncw < 0.015 or ncp < 0.015:
        return R_yaw
    e1_w = lh_w / nlw
    e3_w = cr_w / ncw
    e2_w = np.cross(e3_w, e1_w)
    e1_p = lh_p / nlp
    e3_p = cr_p / ncp
    e2_p = np.cross(e3_p, e1_p)
    R = np.column_stack((e1_p, e2_p, e3_p)) @ np.column_stack((e1_w, e2_w, e3_w)).T
    if float(np.linalg.norm(R @ rh_w - rh_p)) > 0.035:
        return R_yaw
    return R


def _ray_clamp_hand(p_base, dir_p, s_des, side):
    y_lo, y_hi = (-0.05, 0.35) if side == "left" else (-0.35, 0.05)
    bounds = ((0.15, 0.40), (y_lo, y_hi), (-0.15, 0.28))

    def _intersect(base):
        s_lo, s_hi = -1e9, 1e9
        for i in range(3):
            lo, hi = bounds[i]
            di = float(dir_p[i])
            bi = float(base[i])
            if abs(di) < 1e-8:
                if bi < lo or bi > hi:
                    return None
            else:
                t1 = (lo - bi) / di
                t2 = (hi - bi) / di
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > s_lo:
                    s_lo = t1
                if t2 < s_hi:
                    s_hi = t2
        if s_lo <= s_hi:
            return s_lo, s_hi
        return None

    res = _intersect(p_base)
    base_use = p_base
    if res is None:
        base_use = np.array(_clamp_hand(p_base, side), dtype=float)
        res = _intersect(base_use)
    if res is None:
        pt = _clamp_hand(p_base + s_des * dir_p, side)
        return pt, (pt[0] >= 0.397 and float(p_base[0] + s_des * dir_p[0]) > 0.401)
    s_lo, s_hi = res
    s_use = _clamp(s_des, s_lo, s_hi)
    pt = base_use + s_use * dir_p
    hit_x_max = (s_des > s_hi + 0.003) and (float(pt[0]) >= 0.396)
    return _clamp_hand(pt, side), hit_x_max


def _predict_coast(v_in, coast_d):
    if v_in <= 0.06:
        return 0.0
    frac = min(1.0, (v_in - 0.06) / 0.26)
    return frac * coast_d + 0.20 * max(0.0, v_in - 0.38)


def _shield_velocity(vx, vy, pos_xy, vel_xy, boxes, margin):
    orig_spd = math.hypot(vx, vy)
    if orig_spd < 0.05:
        return 0.0, 0.0
    orig_ux, orig_uy = vx / orig_spd, vy / orig_spd
    p_pred = pos_xy + 0.42 * vel_xy
    nearest_d = 1e9
    nearest_n = np.array([1.0, 0.0])
    for box in boxes:
        d, n = _dist_normal_box_2d(pos_xy, box)
        dp, np_ = _dist_normal_box_2d(p_pred, box)
        if d < nearest_d:
            nearest_d = d
            nearest_n = n
        if d < margin:
            push = _clamp(0.45 * (margin - d) / 0.14, 0.08, 0.46)
            vn = vx * float(n[0]) + vy * float(n[1])
            if vn < push:
                vx += (push - vn) * float(n[0])
                vy += (push - vn) * float(n[1])
        elif dp < margin - 0.02:
            brake = _clamp(0.42 * (margin - dp) / 0.16, 0.0, 0.44)
            vnp = vx * float(np_[0]) + vy * float(np_[1])
            if vnp < brake:
                vx += (brake - vnp) * float(np_[0])
                vy += (brake - vnp) * float(np_[1])
    spd = math.hypot(vx, vy)
    if spd < 0.10:
        tx, ty = -float(nearest_n[1]), float(nearest_n[0])
        if tx * orig_ux + ty * orig_uy < 0.0:
            tx, ty = -tx, -ty
        return 0.41 * tx, 0.41 * ty
    clamped_spd = _clamp(spd, 0.40, max(0.42, orig_spd))
    return vx * (clamped_spd / spd), vy * (clamped_spd / spd)


def _plan_around_panel(r_xy, goal_xy, panel, gates):
    if _seg_box_clear(r_xy, goal_xy, panel, 0.56, skip_start=0.12) and all(
        _seg_box_clear(r_xy, goal_xy, g, 0.50, skip_start=0.15) for g in gates
    ):
        return goal_xy

    cx, cy = float(panel["center"][0]), float(panel["center"][1])
    hx, hy = float(panel["half_size"][0]), float(panel["half_size"][1])
    yaw = float(panel["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, s], dtype=float)
    v = np.array([-s, c], dtype=float)
    m = 0.68
    nodes = [r_xy, goal_xy]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            pt = np.array([cx, cy], dtype=float) + sx * (hx + m) * u + sy * (hy + m) * v
            if all(_dist_normal_box_2d(pt, g)[0] >= 0.48 for g in gates):
                nodes.append(pt)

    N = len(nodes)
    dist = [1e9] * N
    prev = [-1] * N
    used = [False] * N
    dist[0] = 0.0
    for _ in range(N):
        u_idx = -1
        best = 1e9
        for i in range(N):
            if not used[i] and dist[i] < best:
                best = dist[i]
                u_idx = i
        if u_idx < 0 or u_idx == 1:
            break
        used[u_idx] = True
        for j in range(N):
            if used[j] or j == u_idx:
                continue
            skip = 0.15 if u_idx == 0 else 0.0
            if not _seg_box_clear(nodes[u_idx], nodes[j], panel, 0.53, skip_start=skip):
                continue
            if not all(_seg_box_clear(nodes[u_idx], nodes[j], g, 0.46, skip_start=skip) for g in gates):
                continue
            w = float(np.linalg.norm(nodes[j] - nodes[u_idx]))
            if dist[u_idx] + w < dist[j]:
                dist[j] = dist[u_idx] + w
                prev[j] = u_idx

    if prev[1] < 0:
        return goal_xy
    path = []
    cur = 1
    while cur != 0 and cur != -1:
        path.append(nodes[cur])
        cur = prev[cur]
    path.reverse()
    return path[0] if path else goal_xy


def _check_body_clear(pelvis_xy, yaw, side, posture_need, panel, gates):
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = np.array([c, s], dtype=float)
    lft = np.array([-s, c], dtype=float)

    d_p, _ = _dist_normal_box_2d(pelvis_xy, panel)
    min_pelvis = 0.27 if posture_need == "stand" else (0.29 if posture_need == "squat" else 0.33)
    if d_p < min_pelvis:
        return False, 0.0

    sh_l = pelvis_xy + 0.21 * lft
    sh_r = pelvis_xy - 0.21 * lft
    d_sl, _ = _dist_normal_box_2d(sh_l, panel)
    d_sr, _ = _dist_normal_box_2d(sh_r, panel)
    if min(d_sl, d_sr) < 0.135:
        return False, 0.0

    knee_fwd = 0.15 if posture_need == "stand" else (0.23 if posture_need == "squat" else 0.27)
    knee_min = 0.10 if posture_need == "stand" else 0.075
    kl = pelvis_xy + knee_fwd * fwd + 0.11 * lft
    kr = pelvis_xy + knee_fwd * fwd - 0.11 * lft
    if min(_dist_normal_box_2d(kl, panel)[0], _dist_normal_box_2d(kr, panel)[0]) < knee_min:
        return False, 0.0

    idle_y = -0.22 if side == "left" else 0.22
    idle_h = pelvis_xy + 0.15 * fwd + idle_y * lft
    if _dist_normal_box_2d(idle_h, panel)[0] < 0.13:
        return False, 0.0

    for g in gates:
        if _dist_normal_box_2d(pelvis_xy, g)[0] < 0.28:
            return False, 0.0
        if min(_dist_normal_box_2d(sh_l, g)[0], _dist_normal_box_2d(sh_r, g)[0]) < 0.15:
            return False, 0.0

    return True, min(d_sl, d_sr)


def _search_in_place_pose(
    r_pos, r_yaw, btn_pos, btn_n, panel, gates,
    posture_need, squat_height, est_shift, extra_push_margin,
    d_max_override, prefer_side
):
    r_xy = r_pos[:2]
    d_btn_now = float(np.dot(r_xy - btn_pos[:2], btn_n))
    if d_max_override is not None and d_btn_now > d_max_override:
        return None

    yaw_face = math.atan2(-float(btn_n[1]), -float(btn_n[0]))
    push_depth = (0.055 if posture_need == "stand" else 0.045) + extra_push_margin
    push_w = np.array([
        btn_pos[0] - push_depth * btn_n[0],
        btn_pos[1] - push_depth * btn_n[1],
        btn_pos[2],
    ], dtype=float)

    theta_pitch = 0.0
    if posture_need == "squat":
        theta_pitch = 0.22 * _clamp((0.78 - squat_height) / 0.20, 0.0, 1.0)
    elif posture_need == "kneel":
        theta_pitch = 0.16

    best = None
    sides = [prefer_side, ("right" if prefer_side == "left" else "left")] if prefer_side else ["left", "right"]

    for side in sides:
        y_lo, y_hi = (-0.03, 0.33) if side == "left" else (-0.33, 0.03)
        y_pref = 0.18 if side == "left" else -0.18
        for idx in range(-31, 32):
            delta = idx * 0.02
            yaw = _wrap(yaw_face + delta)
            fwd = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)

            ok0, sh_c0 = _check_body_clear(r_xy, yaw, side, posture_need, panel, gates)
            if not ok0:
                continue

            if posture_need == "stand":
                eval_xy = r_xy - 0.022 * fwd
                eval_z = float(r_pos[2])
            elif posture_need == "squat":
                eval_xy = r_xy - est_shift * fwd
                eval_z = float(squat_height)
                ok1, sh_c1 = _check_body_clear(eval_xy, yaw, side, posture_need, panel, gates)
                if not ok1:
                    continue
                sh_c0 = min(sh_c0, sh_c1)
            else:
                eval_xy = r_xy - 0.04 * fwd
                eval_z = 0.49

            eval_p = np.array([eval_xy[0], eval_xy[1], eval_z], dtype=float)
            bp = _world_to_pelvis_yaw(btn_pos - eval_p, yaw)
            pp = _world_to_pelvis_yaw(push_w - eval_p, yaw)

            if theta_pitch > 1e-4:
                cp, sp = math.cos(theta_pitch), math.sin(theta_pitch)
                bp = np.array([bp[0] * cp - bp[2] * sp, bp[1], bp[0] * sp + bp[2] * cp])
                pp = np.array([pp[0] * cp - pp[2] * sp, pp[1], pp[0] * sp + pp[2] * cp])

            # Diagonal reach gives slightly better measured reach than midline
            x_lim = 0.394 if abs(float(pp[1])) >= 0.12 else 0.382
            if not (0.165 <= bp[0] <= 0.368 and 0.175 <= pp[0] <= x_lim):
                continue
            if not (y_lo <= bp[1] <= y_hi and y_lo <= pp[1] <= y_hi):
                continue
            if not (-0.145 <= bp[2] <= 0.265):
                continue

            cost = (
                4.5 * max(0.0, float(pp[0]) - 0.355)
                + 0.85 * abs(float(bp[1]) - y_pref)
                + 0.25 * abs(delta)
                + 0.12 * abs(_wrap(yaw - r_yaw))
                - 0.45 * min(0.30, sh_c0)
            )
            if prefer_side and side != prefer_side:
                cost += 0.35
            if best is None or cost < best[0]:
                best = (cost, side, yaw)

    if best is None:
        return None
    return {"side": best[1], "yaw": best[2]}


def policy(obs, state):
    TUCK_L = [0.15, 0.22, -0.08]
    TUCK_R = [0.15, -0.22, -0.08]
    OFFSETS = ((0.0, 0.0), (0.0, -0.028), (0.0, 0.028), (0.028, 0.0), (-0.028, 0.0))

    t = float(obs["t"])
    r_pos = np.array(obs["robot"]["pos"], dtype=float)
    r_xy = r_pos[:2]
    r_z = float(r_pos[2])
    r_yaw = float(obs["robot"]["yaw"])
    r_vel = np.array(obs["robot"]["lin_vel"], dtype=float)
    r_spd = float(np.linalg.norm(r_vel))
    yaw_rate = float(obs["robot"]["yaw_rate"])

    btn_pos = np.array(obs["button"]["pos"], dtype=float)
    btn_xy = btn_pos[:2]
    btn_z = float(btn_pos[2])
    btn_n = np.array(obs["button"]["normal"][:2], dtype=float)
    btn_n_norm = float(np.linalg.norm(btn_n))
    btn_n = btn_n / max(btn_n_norm, 1e-9)
    btn_t = np.array([-btn_n[1], btn_n[0]], dtype=float)
    btn_pressed = bool(obs["button"]["pressed"])

    panel = obs["panel"]
    gates = obs["gates"]

    # One-time initialization
    if not state:
        wg = _extract_wall_geom(gates, btn_xy, r_xy)
        protrusion = max(0.0, _dist_normal_box_2d(btn_xy, panel)[0])
        if btn_z >= 0.65:
            posture_need = "stand"
            squat_height = 0.65
            est_shift = 0.0
        elif btn_z >= 0.43:
            posture_need = "squat"
            squat_height = float(_clamp(btn_z + 0.10, 0.57, 0.72))
            est_shift = 0.05 + 0.07 * (0.72 - squat_height) / 0.15
        else:
            posture_need = "kneel"
            squat_height = 0.60
            est_shift = 0.04

        state.update({
            "phase": "PRE_GAP_NAV",
            "phase_t": t,
            "wg": wg,
            "protrusion": protrusion,
            "posture_need": posture_need,
            "squat_height": squat_height,
            "est_shift": est_shift,
            "gap_yaw": None,
            "coast_d": 0.34,
            "stop_rec": None,
            "settle_still_t": 0.0,
            "crab_sign": 1.0,
            "crab_count": 0,
            "move_start_xy": r_xy.copy(),
            "press_side": "left",
            "press_yaw": r_yaw,
            "prefer_side": None,
            "extra_push_margin": 0.0,
            "d_max_override": None,
            "last_attempt_d": None,
            "yaw_nudged": False,
            "offset_idx": 0,
            "push_depth": 0.085,
            "push_hold_t": 0.0,
            "hit_x_max": False,
            "pre_corr_t": 0.0,
            "pre_corr_z": 0.0,
            "d_before_lower": 0.35,
            "prev_lh": None,
            "prev_rh": None,
            "posture": "stand",
        })

    def set_phase(new_p):
        state["phase"] = new_p
        state["phase_t"] = t
        state["settle_still_t"] = 0.0
        state["move_start_xy"] = r_xy.copy()

    wg = state["wg"]
    gap_c = wg["gap_center"]
    n_th = wg["n_through"]
    t_wl = wg["t_wall"]
    w_ht = wg["wall_half_thick"]

    rel_gap = r_xy - gap_c
    s_along = float(np.dot(rel_gap, n_th))
    s_across = float(np.dot(rel_gap, t_wl))
    v_along = float(np.dot(r_vel, n_th))
    v_across = float(np.dot(r_vel, t_wl))

    rel_btn = r_xy - btn_xy
    d_btn = float(np.dot(rel_btn, btn_n))
    lat_btn = float(np.dot(rel_btn, btn_t))
    v_in_btn = -float(np.dot(r_vel, btn_n))
    d_panel, n_panel = _dist_normal_box_2d(r_xy, panel)
    d_wall_min = min(_dist_normal_box_2d(r_xy, g)[0] for g in gates)
    min_obs_d = min(d_panel, d_wall_min)

    yaw_face_btn = math.atan2(-float(btn_n[1]), -float(btn_n[0]))
    posture_need = state["posture_need"]
    protrusion = state["protrusion"]
    d_panel_min = 0.285 if posture_need == "stand" else (0.305 if posture_need == "squat" else 0.34)
    if posture_need == "stand":
        d_target = max(0.325, d_panel_min + 0.03 - protrusion)
    elif posture_need == "squat":
        d_target = max(0.285, 0.35 - state["est_shift"] * 0.80, d_panel_min + 0.02 - protrusion)
    else:
        d_target = max(0.34, d_panel_min + 0.02 - protrusion)

    if state["d_max_override"] is not None:
        d_target = min(d_target, max(d_panel_min - protrusion + 0.005, state["d_max_override"] - 0.02))

    # Default commands
    vx, vy = 0.0, 0.0
    heading = r_yaw
    lh_cmd = TUCK_L
    rh_cmd = TUCK_R
    posture = state["posture"]
    dt_p = t - state["phase_t"]

    if btn_pressed and state["phase"] != "DONE_RETRACT":
        set_phase("DONE_RETRACT")
        dt_p = 0.0

    phase = state["phase"]

    # ---------------- PHASE 1: PRE_GAP_NAV ----------------
    if phase == "PRE_GAP_NAV":
        pre_s = -(w_ht + 1.22)
        p_pre = gap_c + pre_s * n_th
        p_pred = r_xy + 0.42 * r_vel
        pred_along = float(np.dot(p_pred - gap_c, n_th))
        pred_across = float(np.dot(p_pred - gap_c, t_wl))

        in_box_now = (-(w_ht + 1.60) <= s_along <= -(w_ht + 0.85)) and (abs(s_across) <= 0.25)
        in_box_pred = (-(w_ht + 1.55) <= pred_along <= -(w_ht + 0.88)) and (abs(pred_across) <= 0.22)

        if in_box_now or (r_spd > 0.12 and in_box_pred):
            set_phase("PRE_GAP_ALIGN")
            vx, vy = 0.0, 0.0
            heading = r_yaw
        else:
            diff = p_pre - r_xy
            dist = float(np.linalg.norm(diff))
            u = diff / max(dist, 1e-6)
            heading = math.atan2(float(u[1]), float(u[0]))
            herr = abs(_wrap(heading - r_yaw))
            if dist > 1.1 and min_obs_d > 0.90 and herr < 0.45:
                spd = 0.58
            else:
                spd = 0.42
            vx, vy = _shield_velocity(spd * float(u[0]), spd * float(u[1]), r_xy, r_vel, gates + [panel], 0.62)
            if min_obs_d >= 0.88:
                lh_cmd, rh_cmd = None, None

    # ---------------- PHASE 2: PRE_GAP_ALIGN ----------------
    elif phase == "PRE_GAP_ALIGN":
        vx, vy = 0.0, 0.0
        # Pick wall-parallel yaw closer to current yaw
        if state["gap_yaw"] is None:
            y1 = math.atan2(float(t_wl[1]), float(t_wl[0]))
            y2 = _wrap(y1 + math.pi)
            state["gap_yaw"] = y1 if abs(_wrap(y1 - r_yaw)) <= abs(_wrap(y2 - r_yaw)) else y2
        heading = state["gap_yaw"]

        if r_spd < 0.06:
            state["settle_still_t"] += 0.1
        else:
            state["settle_still_t"] = 0.0

        settled = (state["settle_still_t"] >= 0.2) or (dt_p >= 1.6 and r_spd < 0.10)
        if settled:
            if s_along > -(w_ht + 0.76):
                set_phase("GAP_ABORT_BACK")
            elif abs(s_across) > 0.30:
                state["gap_yaw"] = None
                set_phase("PRE_GAP_NAV")
            else:
                lh_p = obs["robot"]["left_hand"]["pelvis"]
                rh_p = obs["robot"]["right_hand"]["pelvis"]
                hands_ok = (lh_p[0] < 0.21 and rh_p[0] < 0.21) or dt_p >= 2.2
                yaw_err = abs(_wrap(heading - r_yaw))
                if hands_ok and ((yaw_err < 0.085 and abs(yaw_rate) < 0.16) or (dt_p >= 3.2 and yaw_err < 0.13)):
                    set_phase("GAP_TRANSIT")

    # ---------------- PHASE 3: GAP_ABORT_BACK ----------------
    elif phase == "GAP_ABORT_BACK":
        if state["gap_yaw"] is None:
            state["gap_yaw"] = math.atan2(float(t_wl[1]), float(t_wl[0]))
        heading = state["gap_yaw"]
        if s_along <= -(w_ht + 1.05):
            set_phase("PRE_GAP_ALIGN")
            vx, vy = 0.0, 0.0
        else:
            v_des = -0.42 * n_th
            vx, vy = float(v_des[0]), float(v_des[1])

    # ---------------- PHASE 4: GAP_TRANSIT ----------------
    elif phase == "GAP_TRANSIT":
        heading = state["gap_yaw"]
        fwd_g = np.array([math.cos(heading), math.sin(heading)], dtype=float)
        # Shift 2 cm toward robot's back so hands/wrists and back/elbows maximize clearance
        target_across = -0.02 * float(np.dot(fwd_g, t_wl))
        err_across = s_across - target_across
        yaw_err = abs(_wrap(heading - r_yaw))

        # Exit condition: cleanly through the gap
        if s_along >= w_ht + 0.58 or (s_along >= w_ht + 0.26 and d_panel < 0.54):
            set_phase("APPROACH_STAGE")
            vx, vy = 0.0, 0.0
        # Safety abort before entering the slabs if misaligned
        elif (-(w_ht + 0.48) <= s_along <= -(w_ht + 0.15)) and (abs(err_across) > 0.068 or yaw_err > 0.16):
            set_phase("GAP_ABORT_BACK")
            v_des = -0.42 * n_th
            vx, vy = float(v_des[0]), float(v_des[1])
        else:
            if s_along < -(w_ht + 0.48):
                v_ac = _clamp(-1.55 * err_across - 0.45 * v_across, -0.36, 0.36)
                if abs(err_across) > 0.14:
                    v_al = max(0.10, math.sqrt(max(0.0, 0.42 * 0.42 - v_ac * v_ac)))
                else:
                    v_al = math.sqrt(max(0.0, 0.42 * 0.42 - v_ac * v_ac))
            else:
                v_ac = _clamp(-2.0 * err_across - 0.55 * v_across, -0.24, 0.24)
                v_al = math.sqrt(max(0.0, 0.42 * 0.42 - v_ac * v_ac))
            v_vec = v_al * n_th + v_ac * t_wl
            vn = float(np.linalg.norm(v_vec))
            if vn < 0.41:
                v_vec = v_vec * (0.41 / max(vn, 1e-6))
            vx, vy = float(v_vec[0]), float(v_vec[1])

    # ---------------- PHASE 5: APPROACH_STAGE ----------------
    elif phase == "APPROACH_STAGE":
        # Pick staging distance in front of button, respecting wall behind
        d_stage = 0.88
        for cand_d in (0.88, 0.76, 0.66, 0.56):
            pt = btn_xy + cand_d * btn_n
            if all(_dist_normal_box_2d(pt, g)[0] >= 0.55 for g in gates):
                d_stage = cand_d
                break
        p_stage = btn_xy + d_stage * btn_n

        # Emergency panel guard
        if d_panel < d_panel_min or (v_in_btn > 0.12 and d_panel - _predict_coast(v_in_btn, state["coast_d"] + 0.04) < d_panel_min):
            set_phase("BACKUP_PANEL")
            vx, vy = 0.42 * float(btn_n[0]), 0.42 * float(btn_n[1])
            heading = yaw_face_btn
        else:
            los_btn = _seg_box_clear(r_xy, btn_xy + 0.25 * btn_n, panel, 0.24, skip_start=0.05)
            p_pred = r_xy + 0.40 * r_vel
            d_stage_pred = float(np.linalg.norm(p_stage - p_pred))
            d_stage_now = float(np.linalg.norm(p_stage - r_xy))

            if los_btn and (0.42 <= d_btn <= d_stage + 0.28) and abs(lat_btn) <= 0.34:
                set_phase("APPROACH_CLOSE")
                vx, vy = 0.0, 0.0
                heading = yaw_face_btn
            elif d_stage_now <= 0.22 or (r_spd > 0.12 and d_stage_pred <= 0.20):
                set_phase("APPROACH_CLOSE")
                vx, vy = 0.0, 0.0
                heading = yaw_face_btn
            else:
                wp = _plan_around_panel(r_xy, p_stage, panel, gates)
                diff = wp - r_xy
                dist = float(np.linalg.norm(diff))
                u = diff / max(dist, 1e-6)
                heading = yaw_face_btn if d_stage_now < 0.75 else math.atan2(float(u[1]), float(u[0]))
                herr = abs(_wrap(heading - r_yaw))
                if d_stage_now > 1.15 and min_obs_d > 0.85 and herr < 0.45:
                    spd = 0.56
                else:
                    spd = 0.42
                vx, vy = _shield_velocity(spd * float(u[0]), spd * float(u[1]), r_xy, r_vel, gates + [panel], 0.56)
                if min_obs_d >= 0.85:
                    lh_cmd, rh_cmd = None, None

    # ---------------- PHASE 6: APPROACH_CLOSE ----------------
    elif phase == "APPROACH_CLOSE":
        heading = yaw_face_btn
        coast_pred = _predict_coast(v_in_btn, state["coast_d"])
        coast_safe = _predict_coast(v_in_btn, state["coast_d"] + 0.04)

        # Highest-priority safety guard
        if d_panel < d_panel_min - 0.01 or (v_in_btn > 0.12 and d_panel - coast_safe < d_panel_min - 0.025):
            set_phase("BACKUP_PANEL")
            vx, vy = 0.42 * float(btn_n[0]), 0.42 * float(btn_n[1])
        elif v_in_btn > 0.10 and d_panel - coast_safe <= d_panel_min + 0.005:
            state["stop_rec"] = (r_xy.copy(), v_in_btn)
            set_phase("SETTLE_BTN")
            vx, vy = 0.0, 0.0
        elif dt_p >= 0.15 and v_in_btn > 0.10 and (d_btn - coast_pred <= d_target + 0.015):
            state["stop_rec"] = (r_xy.copy(), v_in_btn)
            set_phase("SETTLE_BTN")
            vx, vy = 0.0, 0.0
        elif d_btn <= d_target + 0.03 and r_spd < 0.12:
            set_phase("SETTLE_BTN")
            vx, vy = 0.0, 0.0
        else:
            # Align heading before walking inward when close
            if abs(_wrap(heading - r_yaw)) > 0.30 and d_btn < 0.95 and r_spd < 0.15:
                vx, vy = 0.0, 0.0
            else:
                tgt_xy = btn_xy + d_target * btn_n
                diff = tgt_xy - r_xy
                dist = float(np.linalg.norm(diff))
                u = diff / max(dist, 1e-6)
                vx, vy = 0.41 * float(u[0]), 0.41 * float(u[1])
                # Shield against walls only (panel is handled by normal brake)
                vx, vy = _shield_velocity(vx, vy, r_xy, r_vel, gates, 0.50)

    # ---------------- PHASE 7: ADJUST_CRAB ----------------
    elif phase == "ADJUST_CRAB":
        heading = yaw_face_btn
        coast_safe = _predict_coast(v_in_btn, state["coast_d"] + 0.03)
        moved = float(np.linalg.norm(r_xy - state["move_start_xy"]))
        stepped = (dt_p >= 0.15) and (r_spd >= 0.14 or moved >= 0.055 or dt_p >= 1.0)

        if d_panel < d_panel_min - 0.01 or (v_in_btn > 0.10 and d_panel - coast_safe < d_panel_min - 0.02):
            set_phase("BACKUP_PANEL")
            vx, vy = 0.42 * float(btn_n[0]), 0.42 * float(btn_n[1])
        elif stepped and (
            (v_in_btn > 0.07 and d_btn - 0.55 * v_in_btn <= d_target + 0.015)
            or (d_btn <= d_target + 0.015 and abs(lat_btn) <= 0.18)
            or (abs(lat_btn) <= 0.10 and d_btn <= d_target + 0.06 and moved >= 0.06)
            or (v_in_btn > 0.09 and d_panel - coast_safe <= d_panel_min + 0.005)
            or dt_p >= 1.45
        ):
            state["crab_count"] += 1
            if v_in_btn > 0.14:
                state["stop_rec"] = (r_xy.copy(), v_in_btn)
            set_phase("SETTLE_BTN")
            vx, vy = 0.0, 0.0
        else:
            need_in = d_btn - d_target
            if abs(lat_btn) > 0.12:
                state["crab_sign"] = -1.0 if lat_btn > 0.0 else 1.0
            else:
                # Prefer side with more wall clearance
                p_plus = r_xy + 0.35 * btn_t
                p_minus = r_xy - 0.35 * btn_t
                c_plus = min(_dist_normal_box_2d(p_plus, g)[0] for g in gates)
                c_minus = min(_dist_normal_box_2d(p_minus, g)[0] for g in gates)
                if c_plus < 0.45 and c_minus >= 0.45:
                    state["crab_sign"] = -1.0
                elif c_minus < 0.45 and c_plus >= 0.45:
                    state["crab_sign"] = 1.0

            if need_in > 0.025:
                v_in_cmd = _clamp(0.11 + 0.38 * need_in, 0.11, 0.23)
            elif need_in < -0.04:
                v_in_cmd = -0.16
            else:
                v_in_cmd = 0.0
            v_lat_mag = math.sqrt(max(0.0, 0.415 * 0.415 - v_in_cmd * v_in_cmd))
            v_vec = -v_in_cmd * btn_n + (state["crab_sign"] * v_lat_mag) * btn_t
            vx, vy = float(v_vec[0]), float(v_vec[1])
            vx, vy = _shield_velocity(vx, vy, r_xy, r_vel, gates, 0.48)

    # ---------------- PHASE 8: BACKUP_PANEL ----------------
    elif phase == "BACKUP_PANEL":
        heading = yaw_face_btn
        v_wall_pred = r_xy + 0.40 * r_vel
        d_wall_pred = min(_dist_normal_box_2d(v_wall_pred, g)[0] for g in gates)
        backup_done = (d_btn >= 0.80 and d_panel >= 0.72) or (d_panel >= 0.56 and d_wall_pred < 0.52) or dt_p >= 3.2
        if backup_done:
            state["crab_count"] = 0
            set_phase("SETTLE_BTN")
            vx, vy = 0.0, 0.0
        else:
            v_vec = 0.42 * btn_n
            if abs(lat_btn) > 0.22:
                v_vec = 0.36 * btn_n - 0.22 * (1.0 if lat_btn > 0.0 else -1.0) * btn_t
            vx, vy = _shield_velocity(float(v_vec[0]), float(v_vec[1]), r_xy, r_vel, gates, 0.50)

    # ---------------- PHASE 9: SETTLE_BTN ----------------
    elif phase == "SETTLE_BTN":
        vx, vy = 0.0, 0.0
        heading = yaw_face_btn
        if r_spd < 0.055:
            state["settle_still_t"] += 0.1
        else:
            state["settle_still_t"] = 0.0

        settled = (state["settle_still_t"] >= 0.2) or (dt_p >= 1.45 and r_spd < 0.10)
        if settled:
            # Online coast calibration
            if state["stop_rec"] is not None:
                stop_xy, stop_vin = state["stop_rec"]
                state["stop_rec"] = None
                if stop_vin >= 0.18:
                    coast_obs = float(np.dot(stop_xy - r_xy, btn_n))
                    if 0.05 <= coast_obs <= 0.65:
                        frac = min(1.0, (stop_vin - 0.06) / 0.26)
                        if frac > 0.3:
                            est_d = _clamp(coast_obs / frac, 0.22, 0.48)
                            state["coast_d"] = 0.55 * state["coast_d"] + 0.45 * est_d

            if d_panel < d_panel_min - 0.015:
                set_phase("BACKUP_PANEL")
            else:
                pose = _search_in_place_pose(
                    r_pos, r_yaw, btn_pos, btn_n, panel, gates,
                    posture_need, state["squat_height"], state["est_shift"],
                    state["extra_push_margin"], state["d_max_override"],
                    state["prefer_side"]
                )
                if pose is not None:
                    state["press_side"] = pose["side"]
                    state["press_yaw"] = pose["yaw"]
                    state["yaw_nudged"] = False
                    state["offset_idx"] = 0
                    state["crab_count"] = 0
                    state["last_attempt_d"] = d_btn
                    set_phase("TURN_TO_PRESS")
                elif d_btn < 0.05 or abs(lat_btn) > 0.55:
                    set_phase("APPROACH_STAGE")
                elif d_btn >= 0.72:
                    set_phase("APPROACH_CLOSE")
                elif state["crab_count"] < 3:
                    set_phase("ADJUST_CRAB")
                else:
                    state["crab_count"] = 0
                    # Check if room to back up
                    if d_wall_min > 0.65:
                        set_phase("BACKUP_PANEL")
                    else:
                        set_phase("ADJUST_CRAB")

    # ---------------- PHASE 10: TURN_TO_PRESS ----------------
    elif phase == "TURN_TO_PRESS":
        vx, vy = 0.0, 0.0
        heading = state["press_yaw"]
        yaw_err = abs(_wrap(heading - r_yaw))
        if (yaw_err < 0.055 and abs(yaw_rate) < 0.14 and r_spd < 0.07) or (dt_p >= 2.8 and yaw_err < 0.12):
            if posture_need != "stand" and state["posture"] == "stand":
                state["d_before_lower"] = d_btn
                set_phase("LOWER_POSTURE")
            else:
                state["push_depth"] = 0.085
                state["pre_corr_t"] = 0.0
                state["pre_corr_z"] = 0.0
                set_phase("REACH_PRE")

    # ---------------- PHASE 11: LOWER_POSTURE ----------------
    elif phase == "LOWER_POSTURE":
        vx, vy = 0.0, 0.0
        heading = state["press_yaw"]
        posture = posture_need
        state["posture"] = posture
        target_z = state["squat_height"] if posture == "squat" else 0.49
        if (dt_p >= 0.65 and abs(r_z - target_z) < 0.038) or dt_p >= 1.9:
            # Update backward shift estimate online
            obs_shift = d_btn - state["d_before_lower"]
            if -0.02 <= obs_shift <= 0.18 and posture == "squat":
                cos_d = max(0.5, math.cos(_wrap(r_yaw - yaw_face_btn)))
                shift_along = _clamp(obs_shift / cos_d, 0.02, 0.15)
                state["est_shift"] = 0.5 * state["est_shift"] + 0.5 * shift_along
            # Check reachability from lowered pelvis
            R_w2p = _reconstruct_R_w2p(obs, use_3d=True)
            bp = R_w2p @ (btn_pos - r_pos)
            if float(bp[0]) > 0.425:
                state["d_max_override"] = min(
                    state["d_max_override"] if state["d_max_override"] is not None else 9.0,
                    max(d_panel_min - protrusion + 0.01, state["d_before_lower"] - 0.035),
                )
                set_phase("STAND_UP")
            else:
                state["push_depth"] = 0.085
                state["pre_corr_t"] = 0.0
                state["pre_corr_z"] = 0.0
                set_phase("REACH_PRE")

    # ---------------- PHASE 12: REACH_PRE ----------------
    elif phase == "REACH_PRE":
        vx, vy = 0.0, 0.0
        heading = state["press_yaw"]
        side = state["press_side"]
        use_3d = (state["posture"] != "stand")
        R_w2p = _reconstruct_R_w2p(obs, use_3d=use_3d)
        off_t, off_z = OFFSETS[state["offset_idx"] % len(OFFSETS)]

        # Gentle bounded pre-alignment only in squat (frozen during press)
        hand_key = "left_hand" if side == "left" else "right_hand"
        h_w = np.array(obs["robot"][hand_key]["world"], dtype=float)
        if use_3d and dt_p >= 0.45:
            et = float(np.dot(btn_pos[:2] - h_w[:2], btn_t)) + off_t
            ez = (btn_z + off_z) - float(h_w[2])
            if abs(et) < 0.08:
                state["pre_corr_t"] = _clamp(state["pre_corr_t"] + 0.14 * et, -0.05, 0.05)
            if abs(ez) < 0.10:
                state["pre_corr_z"] = _clamp(state["pre_corr_z"] + 0.18 * ez, -0.04, 0.08)

        w_tgt = np.array([
            btn_pos[0] + 0.085 * btn_n[0] + (off_t + state["pre_corr_t"]) * btn_t[0],
            btn_pos[1] + 0.085 * btn_n[1] + (off_t + state["pre_corr_t"]) * btn_t[1],
            btn_z + off_z + state["pre_corr_z"],
        ], dtype=float)
        p_tgt = _clamp_hand(R_w2p @ (w_tgt - r_pos), side)

        if side == "left":
            lh_cmd = p_tgt
            rh_cmd = TUCK_R
        else:
            rh_cmd = p_tgt
            lh_cmd = TUCK_L

        prev_active = state["prev_lh"] if side == "left" else state["prev_rh"]
        cmd_err = 0.0 if prev_active is None else float(np.linalg.norm(np.array(p_tgt) - np.array(prev_active)))
        perp_err = math.hypot(
            float(np.dot(btn_pos[:2] - h_w[:2], btn_t)) + off_t,
            (btn_z + off_z) - float(h_w[2]),
        )
        if (dt_p >= 0.45 and cmd_err < 0.025 and (perp_err < 0.065 or dt_p >= 1.0)) or dt_p >= 1.4:
            state["push_depth"] = 0.085
            state["push_hold_t"] = 0.0
            state["hit_x_max"] = False
            set_phase("REACH_PRESS")

    # ---------------- PHASE 13: REACH_PRESS ----------------
    elif phase == "REACH_PRESS":
        vx, vy = 0.0, 0.0
        heading = state["press_yaw"]
        side = state["press_side"]
        use_3d = (state["posture"] != "stand")
        R_w2p = _reconstruct_R_w2p(obs, use_3d=use_3d)
        off_t, off_z = OFFSETS[state["offset_idx"] % len(OFFSETS)]

        state["push_depth"] = max(-0.105, state["push_depth"] - 0.024)
        w_base = np.array([
            btn_pos[0] + (off_t + state["pre_corr_t"]) * btn_t[0],
            btn_pos[1] + (off_t + state["pre_corr_t"]) * btn_t[1],
            btn_z + off_z + state["pre_corr_z"],
        ], dtype=float)
        p_base = R_w2p @ (w_base - r_pos)
        dir_p = R_w2p @ np.array([-btn_n[0], -btn_n[1], 0.0], dtype=float)
        p_tgt, hit_x = _ray_clamp_hand(p_base, dir_p, -state["push_depth"], side)
        if hit_x:
            state["hit_x_max"] = True

        if side == "left":
            lh_cmd = p_tgt
            rh_cmd = TUCK_R
        else:
            rh_cmd = p_tgt
            lh_cmd = TUCK_L

        if state["push_depth"] <= -0.104 or hit_x:
            state["push_hold_t"] += 0.1

        if state["push_hold_t"] >= 0.75 or dt_p >= 2.2:
            set_phase("RETRACT_EVAL")

    # ---------------- PHASE 14: RETRACT_EVAL ----------------
    elif phase == "RETRACT_EVAL":
        vx, vy = 0.0, 0.0
        heading = state["press_yaw"]
        side = state["press_side"]
        use_3d = (state["posture"] != "stand")
        R_w2p = _reconstruct_R_w2p(obs, use_3d=use_3d)
        w_tgt = np.array([
            btn_pos[0] + 0.09 * btn_n[0],
            btn_pos[1] + 0.09 * btn_n[1],
            btn_z,
        ], dtype=float)
        p_tgt = _clamp_hand(R_w2p @ (w_tgt - r_pos), side)
        if side == "left":
            lh_cmd = p_tgt
            rh_cmd = TUCK_R
        else:
            rh_cmd = p_tgt
            lh_cmd = TUCK_L

        if dt_p >= 0.45:
            if state["hit_x_max"] and state["posture"] == "stand" and not state["yaw_nudged"]:
                cand = _wrap(state["press_yaw"] + (-0.12 if side == "left" else 0.12))
                ok_c, _ = _check_body_clear(r_xy, cand, side, "stand", panel, gates)
                state["yaw_nudged"] = True
                if ok_c:
                    state["press_yaw"] = cand
                    set_phase("TURN_TO_PRESS")
                else:
                    set_phase("RETRACT_TUCK")
            elif (not state["hit_x_max"]) and (state["offset_idx"] + 1 < 3):
                state["offset_idx"] += 1
                set_phase("REACH_PRE")
            else:
                set_phase("RETRACT_TUCK")

    # ---------------- PHASE 15: RETRACT_TUCK ----------------
    elif phase == "RETRACT_TUCK":
        vx, vy = 0.0, 0.0
        heading = state["press_yaw"]
        lh_cmd, rh_cmd = TUCK_L, TUCK_R
        lh_p = obs["robot"]["left_hand"]["pelvis"]
        rh_p = obs["robot"]["right_hand"]["pelvis"]
        if (dt_p >= 0.45 and lh_p[0] < 0.22 and rh_p[0] < 0.22) or dt_p >= 0.95:
            # Update retry constraints so we strictly step closer or switch hands
            if state["hit_x_max"] or (state["last_attempt_d"] is not None and state["last_attempt_d"] > d_panel_min - protrusion + 0.025):
                state["extra_push_margin"] = min(0.08, state["extra_push_margin"] + 0.028)
                if state["last_attempt_d"] is not None:
                    new_max = max(d_panel_min - protrusion + 0.015, state["last_attempt_d"] - 0.032)
                    if state["d_max_override"] is None or new_max < state["d_max_override"]:
                        state["d_max_override"] = new_max
            else:
                state["prefer_side"] = "right" if state["press_side"] == "left" else "left"

            if state["posture"] != "stand":
                set_phase("STAND_UP")
            else:
                set_phase("SETTLE_BTN")

    # ---------------- PHASE 16: STAND_UP ----------------
    elif phase == "STAND_UP":
        vx, vy = 0.0, 0.0
        heading = state["press_yaw"]
        posture = "stand"
        state["posture"] = "stand"
        lh_cmd, rh_cmd = TUCK_L, TUCK_R
        if (dt_p >= 0.5 and r_z >= 0.735) or dt_p >= 1.8:
            set_phase("SETTLE_BTN")

    # ---------------- PHASE 17: DONE_RETRACT ----------------
    elif phase == "DONE_RETRACT":
        vx, vy = 0.0, 0.0
        heading = state["press_yaw"]
        lh_cmd, rh_cmd = TUCK_L, TUCK_R

    # Never walk while lowered or still rising
    if posture != "stand" or r_z < 0.72:
        vx, vy = 0.0, 0.0
        if lh_cmd is None:
            lh_cmd = TUCK_L
        if rh_cmd is None:
            rh_cmd = TUCK_R

    # Slew-limit hand commands smoothly
    if lh_cmd is not None:
        prev_l = state["prev_lh"]
        if prev_l is None:
            prev_l = _clamp_hand(obs["robot"]["left_hand"]["pelvis"], "left")
        lh_out = _clamp_hand(_slew(lh_cmd, prev_l, 0.055), "left")
    else:
        lh_out = None

    if rh_cmd is not None:
        prev_r = state["prev_rh"]
        if prev_r is None:
            prev_r = _clamp_hand(obs["robot"]["right_hand"]["pelvis"], "right")
        rh_out = _clamp_hand(_slew(rh_cmd, prev_r, 0.055), "right")
    else:
        rh_out = None

    state["prev_lh"] = lh_out
    state["prev_rh"] = rh_out

    # Ensure clean velocity deadband / clamp
    v_mag = math.hypot(vx, vy)
    if v_mag < 0.05:
        vx, vy = 0.0, 0.0
    elif v_mag < 0.40:
        vx, vy = vx * (0.40 / v_mag), vy * (0.40 / v_mag)
    elif v_mag > 0.72:
        vx, vy = vx * (0.72 / v_mag), vy * (0.72 / v_mag)

    action = {
        "base_velocity": [float(vx), float(vy)],
        "heading": float(_wrap(heading)),
        "left_hand": lh_out,
        "right_hand": rh_out,
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = float(state["squat_height"])

    return action, state
