import math
import numpy as np


TUCK_L = [0.15, 0.22, -0.10]
TUCK_R = [0.15, -0.22, -0.10]
PUSH_L = [0.15, 0.28, 0.20]
PUSH_R = [0.15, -0.28, 0.20]
PRESS_OFFSETS = (
    (0.0, 0.0),
    (0.0, -0.028),
    (0.0, 0.028),
    (0.028, 0.0),
    (-0.028, 0.0),
)


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _unit2(v):
    n = math.hypot(v[0], v[1])
    if n < 1e-9:
        return np.array([1.0, 0.0], dtype=float), 0.0
    return np.array([v[0] / n, v[1] / n], dtype=float), n


def _world_to_pelvis_yaw(pt3, rob_pos3, rob_yaw):
    dx = pt3[0] - rob_pos3[0]
    dy = pt3[1] - rob_pos3[1]
    dz = pt3[2] - rob_pos3[2]
    cs, sn = math.cos(rob_yaw), math.sin(rob_yaw)
    return np.array([cs * dx + sn * dy, -sn * dx + cs * dy, dz], dtype=float)


def _world_to_pelvis_yaw_pitch(pt3, rob_pos3, rob_yaw, pitch):
    v = _world_to_pelvis_yaw(pt3, rob_pos3, rob_yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array([v[0] * cp - v[2] * sp, v[1], v[0] * sp + v[2] * cp], dtype=float)


def _reconstruct_R_w2p(rob, rob_pos3, rob_yaw):
    lh_w = np.array(rob["left_hand"]["world"], dtype=float) - rob_pos3
    rh_w = np.array(rob["right_hand"]["world"], dtype=float) - rob_pos3
    lh_p = np.array(rob["left_hand"]["pelvis"], dtype=float)
    rh_p = np.array(rob["right_hand"]["pelvis"], dtype=float)

    n_lw = float(np.linalg.norm(lh_w))
    n_lp = float(np.linalg.norm(lh_p))
    cr_w = np.cross(lh_w, rh_w)
    cr_p = np.cross(lh_p, rh_p)
    n_cw = float(np.linalg.norm(cr_w))
    n_cp = float(np.linalg.norm(cr_p))

    if n_lw > 0.08 and n_lp > 0.08 and n_cw > 0.015 and n_cp > 0.015:
        e1_w = lh_w / n_lw
        e3_w = cr_w / n_cw
        e2_w = np.cross(e3_w, e1_w)

        e1_p = lh_p / n_lp
        e3_p = cr_p / n_cp
        e2_p = np.cross(e3_p, e1_p)

        R = np.column_stack((e1_p, e2_p, e3_p)) @ np.column_stack((e1_w, e2_w, e3_w)).T
        err_l = float(np.linalg.norm(R @ lh_w - lh_p))
        err_r = float(np.linalg.norm(R @ rh_w - rh_p))
        if err_l < 0.04 and err_r < 0.04:
            return R

    cs, sn = math.cos(rob_yaw), math.sin(rob_yaw)
    return np.array([
        [cs, sn, 0.0],
        [-sn, cs, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)


def _point_to_obb(pt, obb):
    c, yaw, hx, hy = obb
    cs, sn = math.cos(yaw), math.sin(yaw)
    dx, dy = pt[0] - c[0], pt[1] - c[1]
    lx = cs * dx + sn * dy
    ly = -sn * dx + cs * dy
    clx = _clamp(lx, -hx, hx)
    cly = _clamp(ly, -hy, hy)
    rx, ry = lx - clx, ly - cly
    dist = math.hypot(rx, ry)
    if dist > 1e-9:
        nlx, nly = rx / dist, ry / dist
    else:
        px = hx - abs(lx)
        py = hy - abs(ly)
        if px <= py:
            nlx = 1.0 if lx >= 0.0 else -1.0
            nly = 0.0
            dist = -px
        else:
            nlx = 0.0
            nly = 1.0 if ly >= 0.0 else -1.0
            dist = -py
    nx = cs * nlx - sn * nly
    ny = sn * nlx + cs * nly
    return dist, np.array([nx, ny], dtype=float)


def _seg_hits_inflated_obb(a, b, obb, r):
    c, yaw, hx, hy = obb
    cs, sn = math.cos(yaw), math.sin(yaw)
    ax, ay = a[0] - c[0], a[1] - c[1]
    bx, by = b[0] - c[0], b[1] - c[1]
    p0x, p0y = cs * ax + sn * ay, -sn * ax + cs * ay
    p1x, p1y = cs * bx + sn * by, -sn * bx + cs * by
    dx, dy = p1x - p0x, p1y - p0y
    ex, ey = hx + r, hy + r
    tmin, tmax = 0.0, 1.0
    for p0, d, e in ((p0x, dx, ex), (p0y, dy, ey)):
        if abs(d) < 1e-9:
            if p0 < -e or p0 > e:
                return False
        else:
            t1 = (-e - p0) / d
            t2 = (e - p0) / d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _inflated_obb_corners(obb, r, eps=0.06):
    c, yaw, hx, hy = obb
    cs, sn = math.cos(yaw), math.sin(yaw)
    ex, ey = hx + r + eps, hy + r + eps
    corners = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            lx, ly = sx * ex, sy * ey
            wx = c[0] + cs * lx - sn * ly
            wy = c[1] + sn * lx + cs * ly
            corners.append(np.array([wx, wy], dtype=float))
    return corners


def _plan_path_2d(start, goal, obstacles):
    eff_obs = []
    for obb, r in obstacles:
        ds, _ = _point_to_obb(start, obb)
        dg, _ = _point_to_obb(goal, obb)
        r_eff = min(r, max(0.02, min(ds, dg) - 0.03))
        if r_eff > 0.01:
            eff_obs.append((obb, r_eff))

    def seg_clear(a, b):
        for obb, r_eff in eff_obs:
            if _seg_hits_inflated_obb(a, b, obb, r_eff):
                return False
        return True

    if seg_clear(start, goal):
        return [goal]

    nodes = [start, goal]
    for obb, r_eff in eff_obs:
        for corner in _inflated_obb_corners(obb, r_eff, eps=0.06):
            ok = True
            for obb2, r2 in eff_obs:
                if _seg_hits_inflated_obb(corner, corner, obb2, r2):
                    ok = False
                    break
            if ok:
                nodes.append(corner)

    n = len(nodes)
    dist = [1e9] * n
    prev = [-1] * n
    used = [False] * n
    dist[0] = 0.0

    for _ in range(n):
        u = -1
        best = 1e9
        for i in range(n):
            if not used[i] and dist[i] < best:
                best = dist[i]
                u = i
        if u == -1 or u == 1:
            break
        used[u] = True
        pu = nodes[u]
        for v in range(n):
            if used[v]:
                continue
            pv = nodes[v]
            w = math.hypot(pv[0] - pu[0], pv[1] - pu[1])
            if dist[u] + w < dist[v] and seg_clear(pu, pv):
                dist[v] = dist[u] + w
                prev[v] = u

    if prev[1] == -1:
        return [goal]

    path = []
    cur = 1
    while cur != 0 and cur != -1:
        path.append(nodes[cur])
        cur = prev[cur]
    path.reverse()
    return path


def _clamp_walk_vel(v, vmin=0.40, vmax=0.72):
    spd = math.hypot(v[0], v[1])
    if spd < 1e-6:
        return np.array([0.0, 0.0], dtype=float)
    s = _clamp(spd, vmin, vmax)
    return np.array([v[0] * s / spd, v[1] * s / spd], dtype=float)


def _predict_coast(speed, d_coast):
    if speed < 0.08:
        return 0.0
    frac = min(1.0, (speed - 0.08) / 0.22)
    return frac * d_coast + 0.14 * max(0.0, speed - 0.40)


def _safe_panel_vel(v_cmd, rob_pos, rob_vel, panel_obb, min_dist=0.56, deflect=True):
    spd = math.hypot(v_cmd[0], v_cmd[1])
    d_now, n_now = _point_to_obb(rob_pos, panel_obb)
    p_coast = rob_pos + 0.42 * rob_vel
    d_coast, n_coast = _point_to_obb(p_coast, panel_obb)
    v_in_coast = -float(np.dot(rob_vel, n_coast))

    if not deflect:
        # Strict braking/retreat guard for close button alignment
        if d_now < min_dist - 0.025 or (v_in_coast > 0.16 and d_coast < min_dist - 0.03):
            return _clamp_walk_vel(n_now * 0.42, 0.40, 0.46)
        if v_in_coast > 0.08 and d_coast < min_dist - 0.005:
            vn_cmd = float(np.dot(v_cmd, n_now))
            if vn_cmd < 0.0:
                return np.array([0.0, 0.0], dtype=float)
        if spd < 0.05:
            return np.array([0.0, 0.0], dtype=float)
        return _clamp_walk_vel(v_cmd, 0.40, 0.55)

    # Full obstacle shield with tangential fallback for general navigation
    vmax = 0.48 if d_now < 0.90 else 0.70

    if d_now < min_dist - 0.04 or (v_in_coast > 0.16 and d_coast < min_dist - 0.05):
        if spd < 0.05:
            return _clamp_walk_vel(n_now * 0.42, 0.40, 0.48)
        vn = float(np.dot(v_cmd, n_now))
        v_tan = v_cmd - min(0.0, vn) * n_now
        v_safe = v_tan + max(0.22, (min_dist - d_now) * 2.5 + 0.18) * n_now
        return _clamp_walk_vel(v_safe, 0.40, 0.52)

    if spd < 0.05:
        return np.array([0.0, 0.0], dtype=float)

    orig_u, _ = _unit2(v_cmd)
    v_out = v_cmd.copy()

    if d_now < min_dist:
        push = _clamp(0.42 * (min_dist - d_now) / 0.12 + 0.08, 0.08, 0.44)
        vn = float(np.dot(v_out, n_now))
        if vn < push:
            v_out = v_out + (push - vn) * n_now
    elif d_coast < min_dist - 0.02:
        brake = _clamp(0.40 * (min_dist - d_coast) / 0.14, 0.0, 0.42)
        vn = float(np.dot(v_out, n_coast))
        if vn < brake:
            v_out = v_out + (brake - vn) * n_coast
    else:
        p_next = rob_pos + 0.35 * v_out
        d_next, n_next = _point_to_obb(p_next, panel_obb)
        if d_next < min_dist:
            vn = float(np.dot(v_out, n_next))
            if vn < 0.0:
                v_out = v_out - vn * n_next + 0.10 * n_next

    if math.hypot(v_out[0], v_out[1]) < 0.08:
        t_vec = np.array([-n_now[1], n_now[0]], dtype=float)
        if float(np.dot(t_vec, orig_u)) < 0.0:
            t_vec = -t_vec
        v_out = 0.40 * t_vec + 0.08 * n_now

    return _clamp_walk_vel(v_out, 0.40, vmax)


def _clamp_hand(pt, is_left):
    if pt is None:
        return None
    x = _clamp(float(pt[0]), 0.15, 0.40)
    y = _clamp(float(pt[1]), -0.05, 0.35) if is_left else _clamp(float(pt[1]), -0.35, 0.05)
    z = _clamp(float(pt[2]), -0.15, 0.28)
    return [x, y, z]


def _slew_hand(target, prev, is_left, max_step=0.055):
    tgt = _clamp_hand(target, is_left)
    if prev is None:
        return tgt
    diff = np.array(tgt, dtype=float) - np.array(prev, dtype=float)
    n = float(np.linalg.norm(diff))
    if n > max_step:
        out = np.array(prev, dtype=float) + diff * (max_step / n)
        return _clamp_hand(out, is_left)
    return tgt


def _ray_clamp_hand(p_start, p_end, is_left):
    ps = np.array(_clamp_hand(p_start, is_left), dtype=float)
    pe = np.array(p_end, dtype=float)
    y_lo, y_hi = (-0.05, 0.35) if is_left else (-0.35, 0.05)
    bounds = ((0.15, 0.40), (y_lo, y_hi), (-0.15, 0.28))
    u_max = 1.0
    for i, (lo, hi) in enumerate(bounds):
        d = float(pe[i] - ps[i])
        if d > 1e-9:
            u_max = min(u_max, (hi - float(ps[i])) / d)
        elif d < -1e-9:
            u_max = min(u_max, (lo - float(ps[i])) / d)
    u_max = _clamp(u_max, 0.0, 1.0)
    pt = ps + u_max * (pe - ps)
    return _clamp_hand(pt, is_left), (u_max < 0.999)


def _body_panel_clearance(px, py, yaw, panel_obb, is_lowered=False):
    cs, sn = math.cos(yaw), math.sin(yaw)
    fwd = np.array([cs, sn], dtype=float)
    left = np.array([-sn, cs], dtype=float)
    p0 = np.array([px, py], dtype=float)

    d_pelv, _ = _point_to_obb(p0, panel_obb)
    margin = d_pelv - 0.285

    for sgn in (-1.0, 1.0):
        sh = p0 + (sgn * 0.23) * left
        d_sh, _ = _point_to_obb(sh, panel_obb)
        margin = min(margin, d_sh - 0.125)

        hk = p0 + 0.15 * fwd + (sgn * 0.22) * left
        d_hk, _ = _point_to_obb(hk, panel_obb)
        margin = min(margin, d_hk - 0.095)

        kn = p0 + (0.23 if is_lowered else 0.18) * fwd + (sgn * 0.12) * left
        d_kn, _ = _point_to_obb(kn, panel_obb)
        margin = min(margin, d_kn - (0.085 if is_lowered else 0.060))

    return margin


def _select_posture_for_button(btn_z, bias):
    eff_bz = btn_z + 0.06 * bias
    if eff_bz >= 0.67:
        return "stand", 0.65, 0.78, 0.025, 0.0
    if eff_bz >= 0.39:
        sq_h = _clamp(btn_z + 0.09, 0.57, 0.72)
        frac = _clamp((0.72 - sq_h) / 0.15, 0.0, 1.0)
        shift = 0.075 + 0.045 * frac
        pitch = 0.19 + 0.08 * frac
        return "squat", sq_h, sq_h, shift, pitch
    return "kneel", 0.57, 0.49, 0.085, 0.24


def _find_in_place_reach(rob_pos, panel_obb, btn_pos3, btn_n, btn_yaw,
                         want_posture, est_z, est_shift, est_pitch, force_hand=None):
    is_lowered = (want_posture != "stand")
    btn_n3 = np.array([btn_n[0], btn_n[1], 0.0], dtype=float)
    push_w = btn_pos3 - 0.045 * btn_n3
    sides = (force_hand,) if force_hand is not None else ("left_hand", "right_hand")

    best = None
    for side in sides:
        is_left = (side == "left_hand")
        y_lo, y_hi = (-0.02, 0.33) if is_left else (-0.33, 0.02)
        y_ideal = 0.18 if is_left else -0.18
        for deg in range(-48, 49, 3):
            yaw = _wrap_angle(btn_yaw + math.radians(deg))
            clr_stand = _body_panel_clearance(rob_pos[0], rob_pos[1], yaw, panel_obb, is_lowered=is_lowered)
            if clr_stand < 0.0:
                continue
            cs, sn = math.cos(yaw), math.sin(yaw)
            p_eff = np.array([rob_pos[0] - est_shift * cs, rob_pos[1] - est_shift * sn, est_z], dtype=float)
            clr_low = _body_panel_clearance(p_eff[0], p_eff[1], yaw, panel_obb, is_lowered=is_lowered)
            if clr_low < -0.005:
                continue

            bp = _world_to_pelvis_yaw_pitch(btn_pos3, p_eff, yaw, est_pitch)
            pp = _world_to_pelvis_yaw_pitch(push_w, p_eff, yaw, est_pitch)

            if not (0.15 <= bp[0] <= 0.375 and pp[0] <= 0.396):
                continue
            if not (y_lo <= bp[1] <= y_hi and y_lo <= pp[1] <= y_hi):
                continue
            if not (-0.14 <= bp[2] <= 0.265 and -0.145 <= pp[2] <= 0.27):
                continue

            # Lower score is better: maximize x-margin, stay in shoulder lane, good clearance, modest yaw
            x_pen = max(0.0, pp[0] - 0.33) * 3.0 + abs(bp[0] - 0.30) * 0.6
            y_pen = abs(bp[1] - y_ideal) * 0.8
            clr_pen = max(0.0, 0.06 - min(clr_stand, clr_low)) * 4.0
            yaw_pen = abs(deg) * 0.003
            score = x_pen + y_pen + clr_pen + yaw_pen
            if best is None or score < best[0]:
                best = (score, side, yaw)

    if best is None:
        return None
    return best[1], best[2]


def _choose_staging(box_pos, push_dir, panel_obb, d_stage=0.68):
    angles = (0.0, 0.30, -0.30, 0.60, -0.60, 0.95, -0.95, 1.35, -1.35, 1.85, -1.85)
    for min_pd in (0.56, 0.46, 0.38):
        for d in (d_stage, 0.54):
            for ang in angles:
                cs, sn = math.cos(ang), math.sin(ang)
                rdir = np.array([cs * push_dir[0] - sn * push_dir[1],
                                 sn * push_dir[0] + cs * push_dir[1]], dtype=float)
                cand = box_pos - d * rdir
                dp, _ = _point_to_obb(cand, panel_obb)
                if dp >= min_pd:
                    return cand, rdir
    _, n_out = _point_to_obb(box_pos, panel_obb)
    return box_pos + 0.62 * n_out, -n_out


def _choose_btn_pre_pt(btn_pos, btn_n, btn_perp, panel_obb, box_obb, lat_pref):
    for d in (0.94, 0.82, 1.08):
        for s in (lat_pref, 0.0, -lat_pref, 0.28, -0.28, 0.45, -0.45):
            cand = btn_pos + d * btn_n + s * btn_perp
            dp, _ = _point_to_obb(cand, panel_obb)
            db, _ = _point_to_obb(cand, box_obb)
            if dp >= 0.56 and db >= 0.46:
                return cand
    return btn_pos + 0.92 * btn_n


def policy(obs, state):
    t = float(obs["t"])
    rob = obs["robot"]
    rob_pos3 = np.array(rob["pos"], dtype=float)
    rob_pos = rob_pos3[:2]
    rob_z = float(rob_pos3[2])
    rob_yaw = float(rob["yaw"])
    rob_vel = np.array(rob["lin_vel"], dtype=float)
    rob_spd = math.hypot(rob_vel[0], rob_vel[1])
    lh_p_meas = np.array(rob["left_hand"]["pelvis"], dtype=float)
    rh_p_meas = np.array(rob["right_hand"]["pelvis"], dtype=float)

    box = obs["box"]
    box_pos3 = np.array(box["center"], dtype=float)
    box_pos = box_pos3[:2]
    box_z = float(box_pos3[2])
    box_yaw = float(box["yaw"])
    box_hs = box["half_size"]
    box_vel = np.array(box["lin_vel"], dtype=float)
    box_spd = math.hypot(box_vel[0], box_vel[1])
    box_tipped = (box_z < 0.28)
    box_obb = (box_pos, box_yaw, float(box_hs[0]), float(box_hs[1]))

    goal_pos = np.array(obs["goal"]["pos"], dtype=float)

    panel = obs["panel"]
    panel_pos = np.array(panel["center"][:2], dtype=float)
    panel_yaw = float(panel["yaw"])
    panel_hs = panel["half_size"]
    panel_obb = (panel_pos, panel_yaw, float(panel_hs[0]), float(panel_hs[1]))

    btn = obs["button"]
    btn_pos3 = np.array(btn["pos"], dtype=float)
    btn_pos = btn_pos3[:2]
    btn_z = float(btn_pos3[2])
    btn_n, _ = _unit2(np.array(btn["normal"][:2], dtype=float))
    btn_perp = np.array([-btn_n[1], btn_n[0]], dtype=float)
    btn_yaw = math.atan2(-btn_n[1], -btn_n[0])
    btn_pressed = bool(btn["pressed"])
    btn_protrusion = _clamp(_point_to_obb(btn_pos, panel_obb)[0], 0.0, 0.12)

    d_panel_rob, n_panel_rob = _point_to_obb(rob_pos, panel_obb)

    if not state:
        state["prev_t"] = t
        state["cmd_heading"] = rob_yaw
        state["prev_lh"] = list(TUCK_L)
        state["prev_rh"] = list(TUCK_R)
        state["goal_hold_t"] = 0.0
        state["box_done"] = False
        state["phase"] = "APPROACH"
        state["phase_t0"] = t
        state["posture"] = "stand"
        state["squat_height"] = 0.65
        state["posture_t0"] = t
        # Phase 1 tracking
        state["push_prog_t"] = t
        state["push_prog_d"] = math.hypot(box_pos[0] - goal_pos[0], box_pos[1] - goal_pos[1])
        state["push_start_box"] = box_pos.copy()
        state["nudge_start_dist"] = state["push_prog_d"]
        state["push_nomove"] = 0
        state["tilt_pause_t0"] = -1.0
        # Phase 2 tracking
        want_p0, _, _, _, _ = _select_posture_for_button(btn_z, 0)
        init_d = max(0.305, 0.325 - btn_protrusion) if want_p0 == "stand" else max(0.295, 0.315 - btn_protrusion)
        state["btn_d_stand"] = init_d
        state["btn_posture_bias"] = 0
        state["d_coast"] = 0.33
        state["stop_rec"] = None
        state["align_sub"] = "SETTLE"
        state["align_sub_t0"] = t
        state["align_start_xy"] = rob_pos.copy()
        state["align_step_dir"] = -btn_n.copy()
        state["align_target_xy"] = btn_pos + init_d * btn_n
        state["crab_sign"] = 1.0
        state["crab_tries"] = 0
        state["must_move"] = False
        state["force_hand"] = None
        state["active_hand"] = "right_hand"
        state["reach_yaw"] = btn_yaw
        state["d_before_reach"] = init_d
        state["backup_yaw"] = rob_yaw
        state["press_depth"] = 0.11
        state["corr_t"] = 0.0
        state["corr_z"] = 0.0
        state["offset_idx"] = 0
        state["stuck_t"] = 0.0
        state["btn_retry"] = 0

    dt = _clamp(t - state["prev_t"], 0.0, 0.25)
    if dt <= 1e-6:
        dt = 0.1
    state["prev_t"] = t

    box_goal_dist = math.hypot(box_pos[0] - goal_pos[0], box_pos[1] - goal_pos[1])

    def set_phase(new_p):
        state["phase"] = new_p
        state["phase_t0"] = t

    # Track box-in-goal timer
    if not state["box_done"]:
        if box_goal_dist < 0.096:
            state["goal_hold_t"] += dt
        else:
            state["goal_hold_t"] = 0.0
        if state["goal_hold_t"] >= 1.25:
            state["box_done"] = True
            set_phase("STAND_FOR_P2")

    v_cmd = np.array([0.0, 0.0], dtype=float)
    desired_yaw = state["cmd_heading"]
    lh_target = list(TUCK_L)
    rh_target = list(TUCK_R)
    slew_step = 0.06
    posture = state["posture"]
    squat_height = state["squat_height"]
    use_panel_filter = True
    panel_filter_dist = 0.56
    panel_filter_deflect = True

    # =========================================================================
    # PHASE 1: PUSH BOX TO GOAL AND HOLD FOR >= 1 s
    # =========================================================================
    if not state["box_done"]:
        posture = "stand"
        box_path = _plan_path_2d(box_pos, goal_pos, [(panel_obb, 0.58)])
        box_target = box_path[0]
        is_final_leg = (len(box_path) == 1)
        push_dir, push_dist = _unit2(box_target - box_pos)
        push_perp = np.array([-push_dir[1], push_dir[0]], dtype=float)
        push_yaw = math.atan2(push_dir[1], push_dir[0])

        rel = rob_pos - box_pos
        along = float(np.dot(rel, push_dir))
        lat = float(np.dot(rel, push_perp))

        # Effective box half-extent along push direction
        if box_tipped:
            box_r_eff = 0.35
        else:
            ang_b = box_yaw - push_yaw
            box_r_eff = abs(math.cos(ang_b)) * float(box_hs[0]) + abs(math.sin(ang_b)) * float(box_hs[1])

        rob_v_u = float(np.dot(rob_vel, push_dir))
        box_v_u = float(np.dot(box_vel, push_dir))
        box_stop_xy = box_pos + box_vel * (box_spd / 7.5 if box_spd > 1e-4 else 0.0)
        dist_stop = float(np.linalg.norm(goal_pos - box_stop_xy))
        box_slide = (max(0.0, box_v_u) ** 2) / 7.5
        rob_coast = _predict_coast(max(0.0, rob_v_u), 0.30)
        clear_gap = max(0.0, (-along) - (box_r_eff + 0.15))
        coast_push = max(0.0, rob_coast - clear_gap)
        extra_travel = max(box_slide, coast_push) + 0.35 * min(box_slide, coast_push)
        rem_proj = float(np.dot(goal_pos - box_pos, push_dir))

        # Global guard: stop immediately when box enters goal margin
        if box_goal_dist <= 0.093 and state["phase"] != "HOLD_GOAL":
            set_phase("HOLD_GOAL")

        ph = state["phase"]

        if ph == "HOLD_GOAL":
            desired_yaw = rob_yaw
            # If still coasting hard toward box, command immediate reverse to avoid bumping it out
            if rob_v_u > 0.22 and (-along - 0.35 * rob_v_u < box_r_eff + 0.16):
                v_cmd = _clamp_walk_vel(-0.42 * push_dir, 0.40, 0.44)
            else:
                v_cmd = np.array([0.0, 0.0], dtype=float)
            if box_goal_dist >= 0.099 and box_spd < 0.04 and rob_spd < 0.08:
                set_phase("SETTLE")

        elif ph == "BACK_OFF":
            # Step radially away from box center (and away from panel)
            away_dir, away_d = _unit2(rob_pos - box_pos)
            if away_d < 0.05:
                away_dir = -push_dir
            desired_yaw = rob_yaw
            if away_d >= (0.72 if box_tipped else 0.62) or (t - state["phase_t0"]) > 1.5:
                v_cmd = np.array([0.0, 0.0], dtype=float)
                set_phase("APPROACH")
            else:
                v_cmd = _clamp_walk_vel(0.42 * away_dir, 0.40, 0.44)

        elif ph == "APPROACH":
            d_stage_des = 0.78 if box_tipped else 0.66
            staging_pt, eff_dir = _choose_staging(box_pos, push_dir, panel_obb, d_stage=d_stage_des)
            eff_yaw = math.atan2(eff_dir[1], eff_dir[0])
            eff_perp = np.array([-eff_dir[1], eff_dir[0]], dtype=float)
            eff_along = float(np.dot(rel, eff_dir))
            eff_lat = float(np.dot(rel, eff_perp))

            p_pred = rob_pos + 0.35 * rob_vel
            rel_pred = p_pred - box_pos
            pred_along = float(np.dot(rel_pred, eff_dir))
            pred_lat = float(np.dot(rel_pred, eff_perp))

            behind_now = (-0.90 <= eff_along <= -(box_r_eff + 0.18) and abs(eff_lat) <= 0.15)
            behind_pred = (-0.88 <= pred_along <= -(box_r_eff + 0.20) and abs(pred_lat) <= 0.13)

            if (behind_now or behind_pred) and d_panel_rob >= 0.46:
                v_cmd = np.array([0.0, 0.0], dtype=float)
                desired_yaw = eff_yaw
                set_phase("ALIGN_PUSH")
            else:
                box_avoid_r = 0.56 if box_tipped else 0.44
                path = _plan_path_2d(rob_pos, staging_pt, [(panel_obb, 0.58), (box_obb, box_avoid_r)])
                wp = path[0]
                to_wp, d_wp = _unit2(wp - rob_pos)
                d_stage = math.hypot(staging_pt[0] - rob_pos[0], staging_pt[1] - rob_pos[1])
                rem_pred = float(np.dot(staging_pt - p_pred, to_wp))

                if d_stage < 0.14 or (d_stage < 0.36 and rem_pred <= 0.02 and rob_spd > 0.12):
                    v_cmd = np.array([0.0, 0.0], dtype=float)
                    desired_yaw = eff_yaw
                    if rob_spd < 0.10:
                        set_phase("ALIGN_PUSH")
                else:
                    if d_stage > 0.65:
                        desired_yaw = math.atan2(to_wp[1], to_wp[0])
                    else:
                        desired_yaw = eff_yaw
                    h_err_abs = abs(_wrap_angle(desired_yaw - rob_yaw))
                    if h_err_abs > 0.45 or d_stage < 0.85 or d_panel_rob < 0.90:
                        spd = 0.41
                    else:
                        spd = 0.60
                    v_cmd = to_wp * spd

        elif ph == "ALIGN_PUSH":
            staging_pt, eff_dir = _choose_staging(box_pos, push_dir, panel_obb, d_stage=(0.76 if box_tipped else 0.64))
            eff_yaw = math.atan2(eff_dir[1], eff_dir[0])
            eff_perp = np.array([-eff_dir[1], eff_dir[0]], dtype=float)
            eff_along = float(np.dot(rel, eff_dir))
            eff_lat = float(np.dot(rel, eff_perp))

            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = eff_yaw
            if d_panel_rob > 0.78 and not box_tipped:
                lh_target, rh_target = list(PUSH_L), list(PUSH_R)

            box_flat = box_tipped or (box_z <= float(box_hs[2]) + 0.012)
            yaw_ok = abs(_wrap_angle(rob_yaw - eff_yaw)) < 0.20
            elapsed = t - state["phase_t0"]

            if eff_along > -(box_r_eff + 0.10):
                set_phase("BACK_OFF")
            elif eff_along < -1.00 or abs(eff_lat) > 0.20:
                if rob_spd < 0.12 or elapsed > 0.5:
                    set_phase("APPROACH")
            elif (yaw_ok and rob_spd < 0.13 and box_flat) or elapsed > 1.8:
                state["push_prog_t"] = t
                state["push_prog_d"] = push_dist
                state["push_start_box"] = box_pos.copy()
                state["nudge_start_dist"] = box_goal_dist
                state["tilt_pause_t0"] = -1.0
                if is_final_leg and box_goal_dist < 0.32:
                    set_phase("NUDGE_PUSH")
                else:
                    set_phase("PUSH")

        elif ph in ("PUSH", "NUDGE_PUSH"):
            if d_panel_rob > 0.78 and not box_tipped:
                lh_target, rh_target = list(PUSH_L), list(PUSH_R)

            box_tilting = (not box_tipped) and (box_z > float(box_hs[2]) + 0.014)
            box_moved_u = float(np.dot(box_pos - state["push_start_box"], push_dir))
            moving_ok = (rob_v_u > 0.12 or box_v_u > 0.05)
            allow_pre_stop = (state["push_nomove"] == 0) or (box_v_u > 0.05) or (box_moved_u > 0.02)

            stop_for_goal = False
            if is_final_leg:
                if box_goal_dist <= 0.095 or dist_stop <= 0.078:
                    stop_for_goal = True
                elif ph == "NUDGE_PUSH":
                    if (box_goal_dist <= 0.18 and box_v_u > 0.09):
                        stop_for_goal = True
                    elif (box_moved_u >= max(0.025, state["nudge_start_dist"] - 0.088) and box_goal_dist <= 0.25):
                        stop_for_goal = True
                    elif allow_pre_stop and rob_v_u > 0.14 and (rem_proj - extra_travel <= 0.025):
                        stop_for_goal = True
                else:
                    if allow_pre_stop and moving_ok and box_goal_dist < 0.50 and (rem_proj - extra_travel <= 0.035):
                        stop_for_goal = True

            if stop_for_goal:
                v_cmd = np.array([0.0, 0.0], dtype=float)
                desired_yaw = rob_yaw if box_goal_dist < 0.18 else push_yaw
                set_phase("SETTLE")
            elif box_tilting:
                # Pause or gently pull off the box so it settles flat instead of tipping
                desired_yaw = rob_yaw
                if rob_v_u > 0.30 and (-along < box_r_eff + 0.32):
                    v_cmd = _clamp_walk_vel(-0.42 * push_dir, 0.40, 0.42)
                else:
                    v_cmd = np.array([0.0, 0.0], dtype=float)
                if state["tilt_pause_t0"] < 0.0:
                    state["tilt_pause_t0"] = t
                elif (t - state["tilt_pause_t0"]) > 1.2:
                    set_phase("SETTLE")
            else:
                state["tilt_pause_t0"] = -1.0
                h_err = abs(_wrap_angle(rob_yaw - push_yaw))
                if along > -(box_r_eff + 0.05):
                    set_phase("BACK_OFF")
                elif along < -1.10 or abs(lat) > 0.24:
                    set_phase("APPROACH")
                elif h_err > 0.36:
                    v_cmd = np.array([0.0, 0.0], dtype=float)
                    desired_yaw = push_yaw
                    set_phase("ALIGN_PUSH")
                elif ph == "NUDGE_PUSH" and (t - state["phase_t0"]) > 2.6:
                    v_cmd = np.array([0.0, 0.0], dtype=float)
                    desired_yaw = push_yaw
                    set_phase("SETTLE")
                else:
                    # Progress watchdog
                    if push_dist < state["push_prog_d"] - 0.03:
                        state["push_prog_d"] = push_dist
                        state["push_prog_t"] = t
                    elif (t - state["push_prog_t"]) > 3.2:
                        set_phase("BACK_OFF")
                    desired_yaw = push_yaw
                    lat_gain = -1.4 if (-along) < 0.55 else -2.0
                    v_lat = _clamp(lat_gain * lat, -0.15, 0.15)
                    v_fwd = 0.40
                    v_cmd = _clamp_walk_vel(v_fwd * push_dir + v_lat * push_perp, 0.40, 0.41)

        elif ph == "SETTLE":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = rob_yaw if box_goal_dist <= 0.15 else push_yaw
            settled = (rob_spd < 0.07 and box_spd < 0.03) or (t - state["phase_t0"]) > 1.6
            if settled:
                moved = float(np.linalg.norm(box_pos - state["push_start_box"]))
                if moved >= 0.015:
                    state["push_nomove"] = 0
                else:
                    state["push_nomove"] = min(state["push_nomove"] + 1, 3)

                if box_goal_dist <= 0.095:
                    set_phase("HOLD_GOAL")
                elif along > -(box_r_eff + 0.14):
                    set_phase("BACK_OFF")
                elif -0.88 <= along <= -(box_r_eff + 0.16) and abs(lat) <= 0.15 and d_panel_rob >= 0.46:
                    set_phase("ALIGN_PUSH")
                else:
                    set_phase("APPROACH")

    # =========================================================================
    # PHASE 2: NAVIGATE TO BUTTON AND PRESS IT
    # =========================================================================
    else:
        ph = state["phase"]
        d_along = float(np.dot(rob_pos - btn_pos, btn_n))
        d_lat = float(np.dot(rob_pos - btn_pos, btn_perp))
        want_posture, want_sq, est_z, est_shift, est_pitch = _select_posture_for_button(
            btn_z, state["btn_posture_bias"]
        )

        # Preferred lateral offset aligns one shoulder with the button
        if state["force_hand"] == "left_hand":
            lat_pref = 0.14
        elif state["force_hand"] == "right_hand":
            lat_pref = -0.14
        else:
            lat_pref = 0.14 if d_lat >= 0.0 else -0.14

        btn_pre_pt = _choose_btn_pre_pt(btn_pos, btn_n, btn_perp, panel_obb, box_obb, lat_pref)
        d_stand_tgt = state["btn_d_stand"]

        if btn_pressed:
            # Hold still cleanly until episode ends
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = rob_yaw
            use_panel_filter = False
            lh_target = list(state["prev_lh"])
            rh_target = list(state["prev_rh"])
            slew_step = 0.02

        elif ph == "STAND_FOR_P2":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = rob_yaw
            use_panel_filter = False
            hands_in = (lh_p_meas[0] < 0.21 and rh_p_meas[0] < 0.21) or (t - state["phase_t0"]) > 0.7
            if hands_in and posture != "stand":
                posture = "stand"
                state["posture_t0"] = t
            if posture == "stand" and ((rob_z > 0.73 and rob_spd < 0.10 and (t - state["posture_t0"]) >= 0.35)
                                       or (t - state["phase_t0"]) > 1.8):
                set_phase("GOTO_BTN_PRE")

        elif ph == "GOTO_BTN_PRE":
            posture = "stand"
            front_clear = (
                0.31 <= d_along <= 1.08
                and abs(d_lat) <= 0.42
                and d_panel_rob >= 0.31
                and not _seg_hits_inflated_obb(rob_pos, btn_pos + 0.35 * btn_n, panel_obb, 0.26)
            )
            d_pre = math.hypot(btn_pre_pt[0] - rob_pos[0], btn_pre_pt[1] - rob_pos[1])
            p_pred = rob_pos + _predict_coast(rob_spd, state["d_coast"]) * (rob_vel / max(rob_spd, 1e-4))
            d_pre_pred = math.hypot(btn_pre_pt[0] - p_pred[0], btn_pre_pt[1] - p_pred[1])

            if front_clear or d_pre < 0.22 or (d_pre < 0.55 and d_pre_pred < 0.18 and rob_spd > 0.12):
                v_cmd = np.array([0.0, 0.0], dtype=float)
                desired_yaw = btn_yaw
                state["align_sub"] = "SETTLE"
                state["align_sub_t0"] = t
                state["crab_tries"] = 0
                set_phase("ALIGN_BTN")
            else:
                obstacles = [(panel_obb, 0.58)]
                d_box_pre, _ = _point_to_obb(btn_pre_pt, box_obb)
                if d_box_pre > 0.46:
                    obstacles.append((box_obb, 0.48 if box_tipped else 0.44))
                path = _plan_path_2d(rob_pos, btn_pre_pt, obstacles)
                wp = path[0]
                to_wp, _ = _unit2(wp - rob_pos)
                if d_pre < 0.65:
                    desired_yaw = btn_yaw
                else:
                    desired_yaw = math.atan2(to_wp[1], to_wp[0])
                h_err_abs = abs(_wrap_angle(desired_yaw - rob_yaw))
                if h_err_abs > 0.45 or d_pre < 0.85 or d_panel_rob < 0.90:
                    spd = 0.42
                else:
                    spd = 0.62
                v_cmd = to_wp * spd

        elif ph == "ALIGN_BTN":
            posture = "stand"
            panel_filter_dist = 0.295
            panel_filter_deflect = False
            sub = state["align_sub"]
            t_sub = t - state["align_sub_t0"]

            if sub == "SETTLE":
                v_cmd = np.array([0.0, 0.0], dtype=float)
                desired_yaw = btn_yaw
                if rob_spd < 0.06 or t_sub > 1.3:
                    # Update online coast distance estimate from previous WALK_IN
                    rec = state["stop_rec"]
                    if rec is not None:
                        s_xy, s_v, s_spd = rec
                        if s_spd >= 0.18:
                            coast_obs = ((rob_pos[0] - s_xy[0]) * s_v[0] + (rob_pos[1] - s_xy[1]) * s_v[1]) / s_spd
                            if 0.12 <= coast_obs <= 0.55:
                                state["d_coast"] = 0.60 * state["d_coast"] + 0.40 * coast_obs
                        state["stop_rec"] = None

                    if d_panel_rob < 0.278:
                        state["align_sub"] = "BACKUP"
                        state["align_sub_t0"] = t
                        state["backup_yaw"] = rob_yaw
                    else:
                        # First check if we can reach in place by rotating yaw & selecting hand
                        reach_sol = None
                        if not state["must_move"]:
                            reach_sol = _find_in_place_reach(
                                rob_pos, panel_obb, btn_pos3, btn_n, btn_yaw,
                                want_posture, est_z, est_shift, est_pitch,
                                force_hand=state["force_hand"],
                            )
                        if reach_sol is not None:
                            state["active_hand"], state["reach_yaw"] = reach_sol
                            state["d_before_reach"] = d_along
                            set_phase("TURN_FOR_REACH")
                        else:
                            # Compute desired stance point
                            tgt_xy = btn_pos + d_stand_tgt * btn_n + lat_pref * btn_perp
                            err_vec = tgt_xy - rob_pos
                            step_dir, err_dist = _unit2(err_vec)
                            err_d = d_along - d_stand_tgt
                            err_lat = d_lat - lat_pref

                            if d_panel_rob < 0.295 or err_d < -0.055:
                                state["align_sub"] = "BACKUP"
                                state["align_sub_t0"] = t
                                state["backup_yaw"] = rob_yaw
                            elif abs(_wrap_angle(rob_yaw - btn_yaw)) > 0.35 and d_along < 0.65:
                                # Finish turning before close-range step
                                pass
                            elif err_dist >= state["d_coast"] + 0.05:
                                state["align_sub"] = "WALK_IN"
                                state["align_sub_t0"] = t
                                state["align_start_xy"] = rob_pos.copy()
                                state["align_step_dir"] = step_dir
                                state["align_target_xy"] = tgt_xy
                            elif state["crab_tries"] < 2 and err_d > 0.015:
                                # Continuous oblique crab walk to cover small inward gap
                                if d_lat > 0.16:
                                    state["crab_sign"] = -1.0
                                elif d_lat < -0.16:
                                    state["crab_sign"] = 1.0
                                else:
                                    state["crab_sign"] = 1.0 if err_lat <= 0.0 else -1.0
                                state["align_sub"] = "CRAB_IN"
                                state["align_sub_t0"] = t
                                state["align_start_xy"] = rob_pos.copy()
                            elif abs(err_d) <= 0.045 and abs(err_lat) > 0.14:
                                # Pure lateral adjustment parallel to panel
                                lat_dir = -btn_perp if err_lat > 0.0 else btn_perp
                                state["align_sub"] = "WALK_IN"
                                state["align_sub_t0"] = t
                                state["align_start_xy"] = rob_pos.copy()
                                state["align_step_dir"] = lat_dir
                                state["align_target_xy"] = rob_pos + (-err_lat) * btn_perp
                            else:
                                # Back up to full runway distance for a clean calibrated approach
                                state["align_sub"] = "BACKUP"
                                state["align_sub_t0"] = t
                                state["backup_yaw"] = rob_yaw

            elif sub == "WALK_IN":
                desired_yaw = btn_yaw
                tgt_xy = state["align_target_xy"]
                step_dir, dist_rem = _unit2(tgt_xy - rob_pos)
                if dist_rem < 0.05:
                    step_dir = state["align_step_dir"]
                v_along = float(np.dot(rob_vel, step_dir))
                v_inward = float(np.dot(rob_vel, -btn_n))
                rem_along = float(np.dot(tgt_xy - rob_pos, step_dir))
                d_coast_pred = _predict_coast(rob_spd, state["d_coast"])
                coast_in = d_coast_pred * (v_inward / max(rob_spd, 1e-3)) if v_inward > 0.0 else 0.0

                should_stop = (
                    (t_sub >= 0.20 and v_along > 0.12 and rem_along <= d_coast_pred)
                    or (v_inward > 0.08 and d_panel_rob - coast_in <= 0.305)
                    or d_panel_rob <= 0.302
                    or t_sub > 3.5
                )
                if should_stop:
                    v_cmd = np.array([0.0, 0.0], dtype=float)
                    state["stop_rec"] = (rob_pos.copy(), rob_vel.copy(), rob_spd)
                    if float(np.linalg.norm(rob_pos - state["align_start_xy"])) >= 0.025:
                        state["must_move"] = False
                    state["align_sub"] = "SETTLE"
                    state["align_sub_t0"] = t
                else:
                    v_cmd = _clamp_walk_vel(step_dir * 0.42, 0.40, 0.44)

            elif sub == "CRAB_IN":
                desired_yaw = btn_yaw
                v_inward = float(np.dot(rob_vel, -btn_n))
                d_pred_along = d_along - 0.35 * max(0.0, v_inward)
                d_pred_panel = d_panel_rob - 0.35 * max(0.0, v_inward)

                # Hysteresis on lateral sign
                if state["crab_sign"] > 0.0 and d_lat > 0.22:
                    state["crab_sign"] = -1.0
                elif state["crab_sign"] < 0.0 and d_lat < -0.22:
                    state["crab_sign"] = 1.0

                should_stop = (
                    (t_sub >= 0.20 and v_inward > 0.06 and d_pred_along <= d_stand_tgt + 0.005)
                    or (v_inward > 0.06 and d_pred_panel <= 0.300)
                    or d_panel_rob <= 0.295
                    or t_sub > 1.8
                )
                if should_stop:
                    v_cmd = np.array([0.0, 0.0], dtype=float)
                    state["crab_tries"] += 1
                    start_along = float(np.dot(state["align_start_xy"] - btn_pos, btn_n))
                    if start_along - d_along >= 0.02:
                        state["must_move"] = False
                    state["align_sub"] = "SETTLE"
                    state["align_sub_t0"] = t
                else:
                    v_in = _clamp(0.14 + 0.35 * (d_along - d_stand_tgt), 0.14, 0.22)
                    v_lat = math.sqrt(max(0.0, 0.42 * 0.42 - v_in * v_in)) * state["crab_sign"]
                    v_cmd = -v_in * btn_n + v_lat * btn_perp

            elif sub == "BACKUP":
                # Keep heading fixed while close to panel so body/arms never sweep into it
                desired_yaw = state["backup_yaw"] if d_panel_rob < 0.48 else btn_yaw
                v_out = float(np.dot(rob_vel, btn_n))
                if d_along + 0.30 * max(0.0, v_out) >= 0.88 or t_sub > 3.0:
                    v_cmd = np.array([0.0, 0.0], dtype=float)
                    state["crab_tries"] = 0
                    state["must_move"] = False
                    state["align_sub"] = "SETTLE"
                    state["align_sub_t0"] = t
                else:
                    # Also nudge laterally back toward front of button once clear
                    v_lat = _clamp(-0.6 * (d_lat - lat_pref), -0.16, 0.16) if d_panel_rob > 0.46 else 0.0
                    v_cmd = _clamp_walk_vel(0.44 * btn_n + v_lat * btn_perp, 0.42, 0.48)

        elif ph == "TURN_FOR_REACH":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = state["reach_yaw"]
            use_panel_filter = False
            yaw_ok = abs(_wrap_angle(rob_yaw - state["reach_yaw"])) < 0.08
            hands_in = (lh_p_meas[0] < 0.20 and rh_p_meas[0] < 0.20)
            if (yaw_ok and rob_spd < 0.06 and hands_in) or (t - state["phase_t0"]) > 2.4:
                set_phase("PREP_POSTURE")

        elif ph == "PREP_POSTURE":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = state["reach_yaw"]
            use_panel_filter = False
            slew_step = 0.05

            if posture != want_posture or (want_posture == "squat" and abs(squat_height - want_sq) > 0.01):
                if rob_spd < 0.08:
                    posture = want_posture
                    squat_height = want_sq
                    state["posture_t0"] = t

            ready = (
                abs(rob_z - est_z) < 0.045 and (t - state["posture_t0"]) >= 0.35
            ) or (t - state["phase_t0"]) > 1.8

            if ready:
                R_w2p = _reconstruct_R_w2p(rob, rob_pos3, rob_yaw)
                btn_p = R_w2p @ (btn_pos3 - rob_pos3)
                if btn_p[0] > 0.415:
                    # Pelvis shifted too far back during squat: stand up and step closer
                    d_ref = min(state["btn_d_stand"], state["d_before_reach"], d_along)
                    step_in = _clamp(btn_p[0] - 0.35, 0.04, 0.09)
                    state["btn_d_stand"] = max(0.285 - btn_protrusion, d_ref - step_in)
                    state["must_move"] = True
                    set_phase("RETRACT_AND_RETRY")
                else:
                    state["press_depth"] = 0.11
                    state["corr_t"] = 0.0
                    state["corr_z"] = 0.0
                    state["offset_idx"] = 0
                    state["stuck_t"] = 0.0
                    set_phase("PRESS_ALIGN")

        elif ph in ("PRESS_ALIGN", "PRESS_PUSH", "RETRACT_FOR_OFFSET"):
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = state["reach_yaw"]
            use_panel_filter = False

            R_w2p = _reconstruct_R_w2p(rob, rob_pos3, rob_yaw)
            hkey = state["active_hand"]
            is_left = (hkey == "left_hand")
            h_w = np.array(rob[hkey]["world"], dtype=float)

            btn_n3 = np.array([btn_n[0], btn_n[1], 0.0], dtype=float)
            t_axis = np.array([btn_perp[0], btn_perp[1], 0.0], dtype=float)
            z_axis = np.array([0.0, 0.0, 1.0], dtype=float)

            off_t, off_z = PRESS_OFFSETS[state["offset_idx"] % len(PRESS_OFFSETS)]
            tgt_center = btn_pos3 + off_t * t_axis + off_z * z_axis
            err_t = float(np.dot(tgt_center - h_w, t_axis))
            err_z = float(tgt_center[2] - h_w[2])
            h_n = float(np.dot(h_w - btn_pos3, btn_n3))

            if ph == "RETRACT_FOR_OFFSET":
                slew_step = 0.045
                w_hover = tgt_center + 0.11 * btn_n3 + state["corr_t"] * t_axis + state["corr_z"] * z_axis
                p_hover = _clamp_hand(R_w2p @ (w_hover - rob_pos3), is_left)
                if is_left:
                    lh_target = p_hover
                else:
                    rh_target = p_hover
                if h_n >= 0.095 or (t - state["phase_t0"]) > 0.6:
                    state["press_depth"] = 0.11
                    state["stuck_t"] = 0.0
                    set_phase("PRESS_ALIGN")

            elif ph == "PRESS_ALIGN":
                slew_step = 0.045
                z_lo = -0.03 if posture == "stand" else -0.04
                z_hi = 0.06 if posture == "stand" else 0.12
                state["corr_t"] = _clamp(state["corr_t"] + 0.22 * err_t, -0.06, 0.06)
                state["corr_z"] = _clamp(state["corr_z"] + 0.22 * err_z, z_lo, z_hi)

                w_hover = tgt_center + 0.11 * btn_n3 + state["corr_t"] * t_axis + state["corr_z"] * z_axis
                p_raw = R_w2p @ (w_hover - rob_pos3)
                p_hover = _clamp_hand(p_raw, is_left)
                if is_left:
                    lh_target = p_hover
                else:
                    rh_target = p_hover

                elapsed = t - state["phase_t0"]
                if (math.hypot(err_t, err_z) < 0.028 and elapsed >= 0.35) or elapsed >= 1.35:
                    # Check vertical saturation needing posture adjustment
                    if p_raw[2] < -0.145 and err_z < -0.04 and posture != "kneel":
                        state["btn_posture_bias"] -= 1
                        set_phase("RETRACT_AND_RETRY")
                    elif p_raw[2] > 0.275 and err_z > 0.04 and posture != "stand":
                        state["btn_posture_bias"] += 1
                        set_phase("RETRACT_AND_RETRY")
                    else:
                        state["press_depth"] = 0.11
                        state["stuck_t"] = 0.0
                        set_phase("PRESS_PUSH")

            else:  # PRESS_PUSH
                slew_step = 0.030
                if h_n >= 0.095:
                    z_lo = -0.03 if posture == "stand" else -0.04
                    z_hi = 0.06 if posture == "stand" else 0.12
                    state["corr_t"] = _clamp(state["corr_t"] + 0.12 * err_t, -0.06, 0.06)
                    state["corr_z"] = _clamp(state["corr_z"] + 0.12 * err_z, z_lo, z_hi)

                state["press_depth"] = max(-0.055, state["press_depth"] - 0.018)
                w_base = tgt_center + state["corr_t"] * t_axis + state["corr_z"] * z_axis
                p_start = R_w2p @ (w_base + 0.11 * btn_n3 - rob_pos3)
                p_end = R_w2p @ (w_base + state["press_depth"] * btn_n3 - rob_pos3)
                p_cmd, clamped = _ray_clamp_hand(p_start, p_end, is_left)
                if is_left:
                    lh_target = p_cmd
                else:
                    rh_target = p_cmd

                if clamped or state["press_depth"] <= -0.053:
                    state["stuck_t"] += dt

                if state["stuck_t"] >= 0.85 or (t - state["phase_t0"]) > 3.2:
                    state["btn_retry"] += 1
                    min_d_allowed = max(0.275, 0.295 - btn_protrusion)
                    if clamped and h_n > 0.075:
                        # Saturated short of the button: step closer or switch hands
                        d_ref = min(state["btn_d_stand"], state["d_before_reach"], d_along)
                        if d_ref > min_d_allowed + 0.015:
                            state["btn_d_stand"] = max(min_d_allowed, d_ref - 0.045)
                            state["must_move"] = True
                        else:
                            state["force_hand"] = "right_hand" if is_left else "left_hand"
                            state["must_move"] = False
                        set_phase("RETRACT_AND_RETRY")
                    else:
                        # Reached button plane without depressing: scan discrete offsets
                        state["offset_idx"] += 1
                        if state["offset_idx"] < len(PRESS_OFFSETS):
                            set_phase("RETRACT_FOR_OFFSET")
                        else:
                            state["offset_idx"] = 0
                            state["force_hand"] = "right_hand" if is_left else "left_hand"
                            d_ref = min(state["btn_d_stand"], state["d_before_reach"], d_along)
                            if d_ref > min_d_allowed + 0.015:
                                state["btn_d_stand"] = max(min_d_allowed, d_ref - 0.03)
                                state["must_move"] = True
                            set_phase("RETRACT_AND_RETRY")

        elif ph == "RETRACT_AND_RETRY":
            v_cmd = np.array([0.0, 0.0], dtype=float)
            desired_yaw = state["reach_yaw"]
            use_panel_filter = False
            slew_step = 0.05
            hands_in = (lh_p_meas[0] < 0.20 and rh_p_meas[0] < 0.20) or (t - state["phase_t0"]) > 0.8
            if hands_in and posture != "stand":
                posture = "stand"
                state["posture_t0"] = t
            if posture == "stand" and hands_in and (
                (rob_z > 0.73 and (t - state["posture_t0"]) >= 0.35) or (t - state["phase_t0"]) > 2.0
            ):
                state["align_sub"] = "SETTLE"
                state["align_sub_t0"] = t
                state["crab_tries"] = 0
                set_phase("ALIGN_BTN")

    # Apply safety panel filter when walking
    if posture != "stand":
        v_cmd = np.array([0.0, 0.0], dtype=float)
    elif use_panel_filter:
        v_cmd = _safe_panel_vel(
            v_cmd, rob_pos, rob_vel, panel_obb,
            min_dist=panel_filter_dist, deflect=panel_filter_deflect,
        )
    else:
        v_cmd = _clamp_walk_vel(v_cmd, 0.40, 0.72) if math.hypot(v_cmd[0], v_cmd[1]) >= 0.05 else np.array([0.0, 0.0])

    # Slew hands smoothly (never leave hands None near obstacles or while lowered)
    lh_cmd = _slew_hand(lh_target, state["prev_lh"], True, max_step=slew_step)
    rh_cmd = _slew_hand(rh_target, state["prev_rh"], False, max_step=slew_step)
    state["prev_lh"] = lh_cmd
    state["prev_rh"] = rh_cmd

    # Slew heading smoothly at <= 1 rad/s (continuous, no wrap jumps)
    h_err = _wrap_angle(desired_yaw - state["cmd_heading"])
    state["cmd_heading"] = state["cmd_heading"] + _clamp(h_err, -0.10, 0.10)

    state["posture"] = posture
    state["squat_height"] = float(_clamp(squat_height, 0.57, 0.72))

    action = {
        "base_velocity": [float(v_cmd[0]), float(v_cmd[1])],
        "heading": float(state["cmd_heading"]),
        "left_hand": lh_cmd,
        "right_hand": rh_cmd,
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = state["squat_height"]

    return action, state
