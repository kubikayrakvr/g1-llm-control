import math
import numpy as np


def _clamp(val, lo, hi):
    return lo if val < lo else (hi if val > hi else val)


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _stop_dist(v):
    if v <= 0.05:
        return 0.0
    return 0.72 * (v - 0.05) + 0.22 * v * v


def _world_to_pelvis(wx, wy, wz, rx, ry, rz, ryaw):
    dx = wx - rx
    dy = wy - ry
    dz = wz - rz
    c = math.cos(ryaw)
    s = math.sin(ryaw)
    px = dx * c + dy * s
    py = -dx * s + dy * c
    return px, py, dz


def _pelvis_to_world_xy(px, py, rx, ry, ryaw):
    c = math.cos(ryaw)
    s = math.sin(ryaw)
    return rx + px * c - py * s, ry + px * s + py * c


def _clamp_hand(side, x, y, z):
    cx = _clamp(x, 0.15, 0.40)
    if side == "left":
        cy = _clamp(y, -0.05, 0.35)
    else:
        cy = _clamp(y, -0.35, 0.05)
    cz = _clamp(z, -0.15, 0.28)
    return [float(cx), float(cy), float(cz)]


def _slew_vec(curr, target, max_step):
    if curr is None:
        return [float(target[0]), float(target[1]), float(target[2])]
    dx = target[0] - curr[0]
    dy = target[1] - curr[1]
    dz = target[2] - curr[2]
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d <= max_step or d < 1e-9:
        return [float(target[0]), float(target[1]), float(target[2])]
    k = max_step / d
    return [float(curr[0] + dx * k), float(curr[1] + dy * k), float(curr[2] + dz * k)]


def _panel_dist_normal(x, y, cx, cy, pyaw, hx, hy):
    dx = x - cx
    dy = y - cy
    c = math.cos(pyaw)
    s = math.sin(pyaw)
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    clx = _clamp(lx, -hx, hx)
    cly = _clamp(ly, -hy, hy)
    rx = lx - clx
    ry = ly - cly
    d = math.hypot(rx, ry)
    if d > 1e-9:
        lnx = rx / d
        lny = ry / d
        wnx = lnx * c - lny * s
        wny = lnx * s + lny * c
        return d, wnx, wny
    # Inside box: push toward nearest face
    px_pen = hx - abs(lx)
    py_pen = hy - abs(ly)
    if px_pen <= py_pen:
        lnx = 1.0 if lx >= 0.0 else -1.0
        lny = 0.0
        pen = px_pen
    else:
        lnx = 0.0
        lny = 1.0 if ly >= 0.0 else -1.0
        pen = py_pen
    wnx = lnx * c - lny * s
    wny = lnx * s + lny * c
    return -pen, wnx, wny


def _seg_min_panel_dist(ax, ay, bx, by, cx, cy, pyaw, hx, hy, n_samples=16, start_frac=0.0):
    best = 1e9
    for i in range(n_samples + 1):
        u = start_frac + (1.0 - start_frac) * (i / n_samples)
        px = ax + (bx - ax) * u
        py = ay + (by - ay) * u
        d, _, _ = _panel_dist_normal(px, py, cx, cy, pyaw, hx, hy)
        if d < best:
            best = d
    return best


def _plan_route_to_stage(rx, ry, sx, sy, cx, cy, pyaw, hx, hy):
    d_start, _, _ = _panel_dist_normal(rx, ry, cx, cy, pyaw, hx, hy)
    clear_req = 0.62
    start_req = min(clear_req, max(0.20, d_start - 0.02))

    # Direct line-of-sight check
    if _seg_min_panel_dist(rx, ry, sx, sy, cx, cy, pyaw, hx, hy, 20, 0.1) >= start_req:
        return [(sx, sy)]

    # 4 expanded corners of the panel OBB
    pad = 0.76
    c = math.cos(pyaw)
    s = math.sin(pyaw)
    local_corners = [
        (hx + pad, hy + pad),
        (hx + pad, -(hy + pad)),
        (-(hx + pad), -(hy + pad)),
        (-(hx + pad), hy + pad),
    ]
    nodes = [(rx, ry)]
    for lx, ly in local_corners:
        nodes.append((cx + lx * c - ly * s, cy + lx * s + ly * c))
    nodes.append((sx, sy))
    n = len(nodes)
    goal_idx = n - 1

    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            ax, ay = nodes[i]
            bx, by = nodes[j]
            req = start_req if i == 0 else clear_req
            sf = 0.12 if i == 0 else 0.0
            if _seg_min_panel_dist(ax, ay, bx, by, cx, cy, pyaw, hx, hy, 16, sf) >= req:
                w = math.hypot(bx - ax, by - ay)
                adj[i].append((j, w))
                adj[j].append((i, w))

    # Dijkstra on 6 nodes
    dist = [1e9] * n
    prev = [-1] * n
    visited = [False] * n
    dist[0] = 0.0
    for _ in range(n):
        u = -1
        best = 1e9
        for i in range(n):
            if not visited[i] and dist[i] < best:
                best = dist[i]
                u = i
        if u < 0 or u == goal_idx:
            break
        visited[u] = True
        for v, w in adj[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u

    if prev[goal_idx] != -1:
        path = []
        cur = goal_idx
        while cur > 0:
            path.append(nodes[cur])
            cur = prev[cur]
        path.reverse()
        return path

    # Fallback: pick corner with best clearance from robot, then stage
    best_corner = nodes[1]
    best_score = -1e9
    for idx in range(1, 5):
        bx, by = nodes[idx]
        md = _seg_min_panel_dist(rx, ry, bx, by, cx, cy, pyaw, hx, hy, 12, 0.12)
        sc = md - 0.15 * math.hypot(bx - sx, by - sy)
        if sc > best_score:
            best_score = sc
            best_corner = (bx, by)
    return [best_corner, (sx, sy)]


def _select_posture(btn_z, stand_z):
    if btn_z >= stand_z - 0.08:
        return "stand", 0.65
    if btn_z >= 0.62:
        return "squat", _clamp(btn_z + 0.02, 0.57, 0.72)
    return "kneel", 0.57


def _select_yaw_and_hand(
    rx, ry, ryaw, yaw_face, nx, ny,
    btn_x, btn_y,
    cx, cy, pyaw, hx, hy,
    target_posture, est_shift_n,
    forced_hand=None,
):
    # Predicted pelvis position after lowering
    r_px = rx + est_shift_n * nx
    r_py = ry + est_shift_n * ny

    # Push-through point 6.5 cm past button face
    push_x = btn_x - 0.065 * nx
    push_y = btn_y - 0.065 * ny

    sides = [forced_hand] if forced_hand in ("left", "right") else ["left", "right"]

    best = None
    best_cost = 1e9

    for i_d in range(-39, 40):
        delta = i_d * 0.02
        yaw_c = _wrap_angle(yaw_face + delta)

        # Clearance checks at current standing pelvis with yaw_c
        sh_l = _pelvis_to_world_xy(0.0, 0.21, rx, ry, yaw_c)
        sh_r = _pelvis_to_world_xy(0.0, -0.21, rx, ry, yaw_c)
        d_sh_l, _, _ = _panel_dist_normal(sh_l[0], sh_l[1], cx, cy, pyaw, hx, hy)
        d_sh_r, _, _ = _panel_dist_normal(sh_r[0], sh_r[1], cx, cy, pyaw, hx, hy)
        min_sh = min(d_sh_l, d_sh_r)
        if min_sh < 0.165:
            continue

        th_l = _pelvis_to_world_xy(0.15, 0.23, rx, ry, yaw_c)
        th_r = _pelvis_to_world_xy(0.15, -0.23, rx, ry, yaw_c)
        d_th_l, _, _ = _panel_dist_normal(th_l[0], th_l[1], cx, cy, pyaw, hx, hy)
        d_th_r, _, _ = _panel_dist_normal(th_r[0], th_r[1], cx, cy, pyaw, hx, hy)
        min_th = min(d_th_l, d_th_r)
        if min_th < 0.055:
            continue

        # Kneeling front leg clearance estimate
        kn_l = _pelvis_to_world_xy(0.26, 0.10, rx, ry, yaw_c)
        kn_r = _pelvis_to_world_xy(0.26, -0.10, rx, ry, yaw_c)
        d_kn = min(
            _panel_dist_normal(kn_l[0], kn_l[1], cx, cy, pyaw, hx, hy)[0],
            _panel_dist_normal(kn_r[0], kn_r[1], cx, cy, pyaw, hx, hy)[0],
        )

        # Button & push-through in predicted pelvis frame
        bx0, by0, _ = _world_to_pelvis(btn_x, btn_y, 0.0, r_px, r_py, 0.0, yaw_c)
        bxp, byp, _ = _world_to_pelvis(push_x, push_y, 0.0, r_px, r_py, 0.0, yaw_c)

        for side in sides:
            if side == "left":
                y_lo, y_hi = -0.05, 0.35
                # Prefer delta <= 0.15 (left shoulder forward)
                wrong_twist = max(0.0, delta - 0.10)
            else:
                y_lo, y_hi = -0.35, 0.05
                # Prefer delta >= -0.15 (right shoulder forward)
                wrong_twist = max(0.0, -delta - 0.10)

            # Workspace violation penalties
            pen = 0.0
            if bxp > 0.392:
                pen += 40.0 * (bxp - 0.392) + 2.0
            if bx0 > 0.365:
                pen += 25.0 * (bx0 - 0.365)
            if bx0 < 0.18:
                pen += 20.0 * (0.18 - bx0)
            if byp < y_lo + 0.025:
                pen += 35.0 * ((y_lo + 0.025) - byp) + 1.5
            if byp > y_hi - 0.025:
                pen += 35.0 * (byp - (y_hi - 0.025)) + 1.5
            if by0 < y_lo + 0.03:
                pen += 20.0 * ((y_lo + 0.03) - by0)
            if by0 > y_hi - 0.03:
                pen += 20.0 * (by0 - (y_hi - 0.03))

            # Prefer comfortable forward reach (~0.34) and lateral (~0.21)
            target_y = 0.21 if side == "left" else -0.21
            cost = (
                pen
                + 2.5 * abs(bxp - 0.34)
                + 1.8 * abs(byp - target_y)
                + 1.5 * wrong_twist
                + 0.30 * abs(delta)
                + 0.12 * abs(_wrap_angle(yaw_c - ryaw))
                + (8.0 * max(0.0, 0.22 - min_sh))
                + (6.0 * max(0.0, 0.10 - min_th))
                + (5.0 * max(0.0, 0.09 - d_kn) if target_posture == "kneel" else 0.0)
            )
            if cost < best_cost:
                best_cost = cost
                best = (side, yaw_c, delta, bx0, bxp)

    return best


def policy(obs, state):
    t = float(obs["t"])
    rob = obs["robot"]
    rx, ry, rz = float(rob["pos"][0]), float(rob["pos"][1]), float(rob["pos"][2])
    ryaw = float(rob["yaw"])
    vx, vy = float(rob["lin_vel"][0]), float(rob["lin_vel"][1])
    speed = math.hypot(vx, vy)
    yaw_rate = float(rob["yaw_rate"])

    lh_w = rob["left_hand"]["world"]
    rh_w = rob["right_hand"]["world"]
    lh_p = rob["left_hand"]["pelvis"]
    rh_p = rob["right_hand"]["pelvis"]

    btn = obs["button"]
    btn_x, btn_y, btn_z = float(btn["pos"][0]), float(btn["pos"][1]), float(btn["pos"][2])
    btn_pressed = bool(btn["pressed"])
    nx_raw, ny_raw = float(btn["normal"][0]), float(btn["normal"][1])
    n_norm = math.hypot(nx_raw, ny_raw)
    nx, ny = (nx_raw / n_norm, ny_raw / n_norm) if n_norm > 1e-9 else (-1.0, 0.0)
    t_lx, t_ly = ny, -nx  # robot's left when facing the button
    yaw_face = math.atan2(-ny, -nx)

    panel = obs["panel"]
    cx, cy = float(panel["center"][0]), float(panel["center"][1])
    pyaw = float(panel["yaw"])
    hx, hy = float(panel["half_size"][0]), float(panel["half_size"][1])

    # Panel front face along normal n
    cp, sp = math.cos(pyaw), math.sin(pyaw)
    ext_n = hx * abs(cp * nx + sp * ny) + hy * abs(-sp * nx + cp * ny)
    s_panel_face = cx * nx + cy * ny + ext_n
    d_panel_plane = (rx * nx + ry * ny) - s_panel_face
    d_btn_plane = (rx - btn_x) * nx + (ry - btn_y) * ny
    lat_btn = (rx - btn_x) * t_lx + (ry - btn_y) * t_ly
    btn_protrusion = (btn_x * nx + btn_y * ny) - s_panel_face

    d_panel_obb, pnx, pny = _panel_dist_normal(rx, ry, cx, cy, pyaw, hx, hy)
    v_in = -(vx * nx + vy * ny)  # velocity toward panel
    v_lat = vx * t_lx + vy * t_ly

    # Staging point 0.80 m in front of panel front face, aligned with button
    stage_x = btn_x + (0.80 - btn_protrusion) * nx
    stage_y = btn_y + (0.80 - btn_protrusion) * ny

    TUCK_WALK_L = [0.15, 0.22, -0.10]
    TUCK_WALK_R = [0.15, -0.22, -0.10]
    TUCK_POST_L = [0.15, 0.24, -0.08]
    TUCK_POST_R = [0.15, -0.24, -0.08]

    SCAN_OFFSETS = [
        (0.0, 0.0),
        (0.0, -0.035),
        (0.0, 0.035),
        (0.0, -0.065),
        (0.03, -0.02),
        (-0.03, -0.02),
        (0.0, 0.065),
    ]

    # Initialize state once
    if not state:
        posture_init, sq_h_init = _select_posture(btn_z, rz)
        already_in_front = (
            0.35 <= d_panel_plane <= 0.98
            and abs(lat_btn) <= 0.30
            and d_panel_obb >= 0.34
        )
        init_phase = "STAGE_ALIGN" if already_in_front else "NAVIGATE"
        route = [] if already_in_front else _plan_route_to_stage(
            rx, ry, stage_x, stage_y, cx, cy, pyaw, hx, hy
        )
        state.update({
            "phase": init_phase,
            "phase_t": t,
            "route": route,
            "route_idx": 0,
            "posture": "stand",
            "target_posture": posture_init,
            "squat_height": sq_h_init,
            "d_target": 0.39,
            "d_min_accept": 0.35,
            "d_max_accept": 0.44,
            "d_min_safe": 0.29,
            "stepping": False,
            "step_start_t": t,
            "step_start_xy": (rx, ry),
            "settle_t": t,
            "crab_sign": -1.0 if lat_btn >= 0.0 else 1.0,
            "backup_active": False,
            "active_hand": "right",
            "forced_hand": None,
            "target_yaw": yaw_face,
            "cmd_lh": list(TUCK_WALK_L),
            "cmd_rh": list(TUCK_WALK_R),
            "d_stand_before_lower": d_panel_plane,
            "measured_shift": {"stand": 0.02, "squat": 0.09, "kneel": 0.02},
            "last_z": rz,
            "z_stable_cnt": 0,
            "scan_idx": 0,
            "press_offset": 0.08,
            "press_hold_t": 0.0,
            "press_saturated": False,
            "min_hand_n_gap": 1.0,
            "need_step_closer": False,
            "attempt": 0,
            "stand_z": rz,
        })

    def set_phase(new_phase):
        state["phase"] = new_phase
        state["phase_t"] = t
        state["stepping"] = False
        state["backup_active"] = False
        state["settle_t"] = t
        state["z_stable_cnt"] = 0

    phase = state["phase"]
    dt_phase = t - state["phase_t"]

    # Default action outputs
    base_vel = [0.0, 0.0]
    desired_yaw = state["target_yaw"]
    cur_posture = state["posture"]
    des_lh = list(TUCK_WALK_L)
    des_rh = list(TUCK_WALK_R)
    slew_hands = False

    # Immediate win hold
    if btn_pressed:
        desired_yaw = ryaw
        return {
            "base_velocity": [0.0, 0.0],
            "heading": float(ryaw),
            "left_hand": list(state["cmd_lh"]),
            "right_hand": list(state["cmd_rh"]),
            "posture": cur_posture,
            **({"squat_height": float(state["squat_height"])} if cur_posture == "squat" else {}),
        }, state

    # ------------------------------------------------------------------
    # PHASE 1: NAVIGATE around panel to staging point
    # ------------------------------------------------------------------
    if phase == "NAVIGATE":
        cur_posture = "stand"
        state["posture"] = "stand"

        # Check if we can go directly to staging point now
        dist_stage = math.hypot(stage_x - rx, stage_y - ry)
        direct_ok = (
            _seg_min_panel_dist(rx, ry, stage_x, stage_y, cx, cy, pyaw, hx, hy, 18, 0.1)
            >= min(0.62, max(0.25, d_panel_obb - 0.02))
        )
        if direct_ok:
            state["route"] = [(stage_x, stage_y)]
            state["route_idx"] = 0
        elif not state["route"]:
            state["route"] = _plan_route_to_stage(
                rx, ry, stage_x, stage_y, cx, cy, pyaw, hx, hy
            )
            state["route_idx"] = 0

        # Advance waypoint if reached
        while state["route_idx"] < len(state["route"]) - 1:
            wx, wy = state["route"][state["route_idx"]]
            if math.hypot(wx - rx, wy - ry) < 0.28:
                state["route_idx"] += 1
            else:
                break

        wp_x, wp_y = state["route"][state["route_idx"]]
        to_wp_x = wp_x - rx
        to_wp_y = wp_y - ry
        dist_wp = math.hypot(to_wp_x, to_wp_y)

        # Heading: face travel waypoint during detour, face panel near staging
        if dist_stage < 0.78 and direct_ok:
            desired_yaw = yaw_face
        elif dist_wp > 0.20:
            desired_yaw = math.atan2(to_wp_y, to_wp_x)
        else:
            desired_yaw = yaw_face

        # Check predictive braking into STAGE_ALIGN
        ux = to_wp_x / dist_wp if dist_wp > 1e-6 else 0.0
        uy = to_wp_y / dist_wp if dist_wp > 1e-6 else 0.0
        v_toward_stage = (
            (vx * (stage_x - rx) + vy * (stage_y - ry)) / dist_stage
            if dist_stage > 1e-6
            else 0.0
        )
        d_pred_stage = dist_stage - _stop_dist(max(0.0, v_toward_stage))
        d_pred_in = d_panel_plane - _stop_dist(max(0.0, v_in))

        in_front_zone = (
            0.36 <= d_panel_plane <= 1.02
            and abs(lat_btn) <= 0.34
            and d_panel_obb >= 0.36
        )
        if (direct_ok and d_pred_stage <= 0.14) or (in_front_zone and d_pred_in <= 0.76):
            base_vel = [0.0, 0.0]
            desired_yaw = yaw_face
            state["target_yaw"] = yaw_face
            set_phase("STAGE_ALIGN")
        else:
            # Speed profile (LO01, LO10, LO33)
            yaw_err = abs(_wrap_angle(desired_yaw - ryaw))
            if yaw_err > 0.45 or d_panel_obb < 0.85 or dist_stage < 1.1:
                spd = 0.42
            elif dist_stage < 1.6:
                spd = 0.50
            else:
                spd = 0.62
            cmd_vx = ux * spd
            cmd_vy = uy * spd

            # Continuous obstacle safety repulsion at current & coast-predicted pos (LO10)
            p_pred_x = rx + 0.45 * vx
            p_pred_y = ry + 0.45 * vy
            dp, pnpx, pnpy = _panel_dist_normal(p_pred_x, p_pred_y, cx, cy, pyaw, hx, hy)
            margin = 0.60
            orig_ux, orig_uy = ux, uy
            if d_panel_obb < margin:
                push = _clamp(0.45 * (margin - d_panel_obb) / 0.12, 0.08, 0.50)
                vn = cmd_vx * pnx + cmd_vy * pny
                if vn < push:
                    cmd_vx += (push - vn) * pnx
                    cmd_vy += (push - vn) * pny
            elif dp < margin - 0.02:
                brake = _clamp(0.42 * (margin - dp) / 0.15, 0.0, 0.45)
                vnp = cmd_vx * pnpx + cmd_vy * pnpy
                if vnp < brake:
                    cmd_vx += (brake - vnp) * pnpx
                    cmd_vy += (brake - vnp) * pnpy

            mag = math.hypot(cmd_vx, cmd_vy)
            if mag < 0.10:
                # Slide tangentially along panel boundary instead of stalling
                tx, ty = -pny, pnx
                if tx * orig_ux + ty * orig_uy < 0.0:
                    tx, ty = -tx, -ty
                cmd_vx, cmd_vy = 0.40 * tx, 0.40 * ty
            else:
                clamped_mag = _clamp(mag, 0.40, spd)
                cmd_vx = cmd_vx / mag * clamped_mag
                cmd_vy = cmd_vy / mag * clamped_mag

            base_vel = [cmd_vx, cmd_vy]

    # ------------------------------------------------------------------
    # PHASE 2: STAGE_ALIGN (stop, face panel, fix large lateral offset)
    # ------------------------------------------------------------------
    elif phase == "STAGE_ALIGN":
        cur_posture = "stand"
        desired_yaw = yaw_face
        state["target_yaw"] = yaw_face
        yaw_err = abs(_wrap_angle(yaw_face - ryaw))
        d_pred_in = d_panel_plane - _stop_dist(max(0.0, v_in))

        # Safety back-out if braking coasted too close
        if d_panel_plane < state["d_min_accept"] - 0.03 or (
            v_in > 0.16 and d_pred_in < state["d_min_accept"] - 0.03
        ):
            base_vel = [0.42 * nx, 0.42 * ny]
            state["settle_t"] = t
        elif yaw_err > 0.28 and dt_phase < 4.5:
            # Finish turning in place before stepping
            base_vel = [0.0, 0.0]
            if speed > 0.08:
                state["settle_t"] = t
        elif abs(lat_btn) > 0.24 and d_panel_plane >= 0.46 and dt_phase < 6.0:
            # Correct large lateral offset parallel to panel
            lat_pred = lat_btn + 0.42 * v_lat
            if not state["stepping"]:
                if speed < 0.07:
                    state["stepping"] = True
                    state["step_start_t"] = t
                    state["step_start_xy"] = (rx, ry)
                    s_dir = -1.0 if lat_btn > 0.0 else 1.0
                    base_vel = [0.40 * s_dir * t_lx, 0.40 * s_dir * t_ly]
                else:
                    base_vel = [0.0, 0.0]
            else:
                moved = math.hypot(rx - state["step_start_xy"][0], ry - state["step_start_xy"][1])
                dt_step = t - state["step_start_t"]
                moving_ok = abs(v_lat) > 0.08 or moved >= 0.04 or dt_step >= 1.2
                if (moving_ok and abs(lat_pred) <= 0.12) or abs(lat_btn) <= 0.18 or dt_step >= 1.8:
                    base_vel = [0.0, 0.0]
                    state["stepping"] = False
                    state["settle_t"] = t
                else:
                    s_dir = -1.0 if lat_btn > 0.0 else 1.0
                    base_vel = [0.40 * s_dir * t_lx, 0.40 * s_dir * t_ly]
        else:
            base_vel = [0.0, 0.0]
            if speed > 0.08:
                state["settle_t"] = t
            if (speed < 0.08 and (t - state["settle_t"]) >= 0.25 and yaw_err <= 0.30) or dt_phase >= 6.5:
                set_phase("APPROACH")

    # ------------------------------------------------------------------
    # PHASE 3: APPROACH (close to working standoff with crab-walk & braking)
    # ------------------------------------------------------------------
    elif phase == "APPROACH":
        cur_posture = "stand"
        desired_yaw = yaw_face
        state["target_yaw"] = yaw_face

        d_tgt = state["d_target"]
        d_min = state["d_min_accept"]
        d_max = state["d_max_accept"]

        # Slight relaxation if hovering just outside after 10 s (LO35)
        if dt_phase > 10.0:
            d_max = min(0.46, d_max + 0.02)

        d_pred_stop = d_panel_plane - _stop_dist(max(0.0, v_in))
        d_pred_lin = d_panel_plane - 0.50 * max(0.0, v_in)
        pred_n = min(d_pred_stop, d_pred_lin)

        # 1. Hard safety back-out if dangerously close
        if d_panel_plane < d_min - 0.03 or (v_in > 0.18 and d_pred_stop < d_min - 0.03):
            state["backup_active"] = True
            state["stepping"] = False

        if state["backup_active"]:
            v_out = max(0.0, -v_in)
            if d_panel_plane + 0.38 * v_out >= d_tgt - 0.01 and d_panel_plane >= d_min:
                base_vel = [0.0, 0.0]
                state["backup_active"] = False
                state["settle_t"] = t
            else:
                base_vel = [0.42 * nx, 0.42 * ny]

        # 2. Check if already in acceptance zone
        elif (
            d_min <= d_panel_plane <= d_max
            and abs(lat_btn) <= 0.22
            and not state["stepping"]
        ):
            base_vel = [0.0, 0.0]
            if speed > 0.07:
                state["settle_t"] = t
            if speed < 0.07 and (t - state["settle_t"]) >= 0.35:
                set_phase("SELECT_YAW")

        # 3. Too close (below d_min): step straight back
        elif d_panel_plane < d_min:
            if not state["stepping"]:
                if speed < 0.07 and (t - state["settle_t"]) >= 0.30:
                    state["stepping"] = True
                    state["step_start_t"] = t
                    state["step_start_xy"] = (rx, ry)
                    base_vel = [0.40 * nx, 0.40 * ny]
                else:
                    base_vel = [0.0, 0.0]
                    if speed > 0.07:
                        state["settle_t"] = t
            else:
                moved = math.hypot(rx - state["step_start_xy"][0], ry - state["step_start_xy"][1])
                dt_step = t - state["step_start_t"]
                v_out = max(0.0, -v_in)
                started = v_out > 0.08 or moved >= 0.04 or dt_step >= 1.2
                if (started and d_panel_plane + 0.40 * v_out >= d_tgt) or d_panel_plane >= d_tgt + 0.02 or dt_step >= 1.8:
                    base_vel = [0.0, 0.0]
                    state["stepping"] = False
                    state["settle_t"] = t
                else:
                    base_vel = [0.40 * nx, 0.40 * ny]

        # 4. Distance ok, lateral too large: step sideways
        elif d_min <= d_panel_plane <= d_max and abs(lat_btn) > 0.22:
            if not state["stepping"]:
                if speed < 0.07 and (t - state["settle_t"]) >= 0.30:
                    state["stepping"] = True
                    state["step_start_t"] = t
                    state["step_start_xy"] = (rx, ry)
                    s_dir = -1.0 if lat_btn > 0.0 else 1.0
                    base_vel = [0.40 * s_dir * t_lx, 0.40 * s_dir * t_ly]
                else:
                    base_vel = [0.0, 0.0]
                    if speed > 0.07:
                        state["settle_t"] = t
            else:
                moved = math.hypot(rx - state["step_start_xy"][0], ry - state["step_start_xy"][1])
                dt_step = t - state["step_start_t"]
                lat_pred = lat_btn + 0.40 * v_lat
                started = abs(v_lat) > 0.08 or moved >= 0.04 or dt_step >= 1.2
                if (started and abs(lat_pred) <= 0.10) or abs(lat_btn) <= 0.16 or dt_step >= 1.8:
                    base_vel = [0.0, 0.0]
                    state["stepping"] = False
                    state["settle_t"] = t
                else:
                    s_dir = -1.0 if lat_btn > 0.0 else 1.0
                    base_vel = [0.40 * s_dir * t_lx, 0.40 * s_dir * t_ly]

        # 5. Too far (d_panel_plane > d_max): approach (straight if far, crab-walk if close)
        else:
            rem_n = d_panel_plane - d_tgt
            if not state["stepping"]:
                if speed < 0.07 and (t - state["settle_t"]) >= 0.35:
                    state["stepping"] = True
                    state["step_start_t"] = t
                    state["step_start_xy"] = (rx, ry)
                    if abs(lat_btn) > 0.03:
                        state["crab_sign"] = -1.0 if lat_btn > 0.0 else 1.0
                else:
                    base_vel = [0.0, 0.0]
                    if speed > 0.07:
                        state["settle_t"] = t

            if state["stepping"]:
                moved = math.hypot(rx - state["step_start_xy"][0], ry - state["step_start_xy"][1])
                dt_step = t - state["step_start_t"]

                if rem_n > 0.34:
                    # Farther approach: walk mostly straight in at 0.40 m/s
                    started = v_in > 0.10 or moved >= 0.06 or dt_step >= 1.2
                    if (
                        (started and pred_n <= d_tgt + 0.03)
                        or d_panel_plane <= d_max + 0.01
                        or dt_step >= 2.2
                    ):
                        base_vel = [0.0, 0.0]
                        state["stepping"] = False
                        state["settle_t"] = t
                    else:
                        v_l = _clamp(-0.6 * lat_btn, -0.14, 0.14) if abs(lat_btn) > 0.08 else 0.0
                        v_n = math.sqrt(max(0.04, 0.40 * 0.40 - v_l * v_l))
                        base_vel = [-v_n * nx + v_l * t_lx, -v_n * ny + v_l * t_ly]
                else:
                    # Close range: oblique crab walk at 0.40 m/s (LO07, LO14)
                    if abs(lat_btn) > 0.15 and state["crab_sign"] * lat_btn > 0.0:
                        state["crab_sign"] = -state["crab_sign"]
                    started = v_in > 0.06 or moved >= 0.04 or dt_step >= 1.2
                    stop_now = (
                        d_panel_plane <= d_min + 0.02
                        or (started and pred_n <= d_max - 0.015 and d_panel_plane - 0.45 * max(0.0, v_in) <= d_max - 0.01)
                        or (v_in > 0.08 and pred_n <= d_tgt + 0.02)
                        or (moved >= 0.05 and d_panel_plane <= d_max)
                        or dt_step >= 1.9
                    )
                    if stop_now:
                        base_vel = [0.0, 0.0]
                        state["stepping"] = False
                        state["settle_t"] = t
                    else:
                        v_in_cmd = _clamp(0.14 + 0.35 * rem_n, 0.14, 0.24)
                        v_lat_mag = math.sqrt(max(0.0, 0.40 * 0.40 - v_in_cmd * v_in_cmd))
                        cs = state["crab_sign"]
                        base_vel = [
                            -v_in_cmd * nx + cs * v_lat_mag * t_lx,
                            -v_in_cmd * ny + cs * v_lat_mag * t_ly,
                        ]

    # ------------------------------------------------------------------
    # PHASE 4: SELECT_YAW (choose optimal hand and yaw offset)
    # ------------------------------------------------------------------
    elif phase == "SELECT_YAW":
        cur_posture = "stand"
        base_vel = [0.0, 0.0]
        est_shift = state["measured_shift"].get(state["target_posture"], 0.03)
        choice = _select_yaw_and_hand(
            rx, ry, ryaw, yaw_face, nx, ny,
            btn_x, btn_y,
            cx, cy, pyaw, hx, hy,
            state["target_posture"], est_shift,
            forced_hand=state["forced_hand"],
        )
        if choice is None:
            # Retry without forced_hand
            choice = _select_yaw_and_hand(
                rx, ry, ryaw, yaw_face, nx, ny,
                btn_x, btn_y,
                cx, cy, pyaw, hx, hy,
                state["target_posture"], est_shift,
                forced_hand=None,
            )
        if choice is not None:
            side, yaw_c, delta, bx0, bxp = choice
            # If way too far even at optimal yaw and we still have clearance, step closer first
            if bxp > 0.44 and d_panel_plane > state["d_min_safe"] + 0.04 and state["attempt"] < 4:
                state["d_target"] = max(state["d_min_safe"], d_panel_plane - 0.06)
                state["d_min_accept"] = max(0.28, state["d_target"] - 0.035)
                state["d_max_accept"] = max(state["d_min_accept"] + 0.04, d_panel_plane - 0.025)
                set_phase("APPROACH")
            else:
                state["active_hand"] = side
                state["target_yaw"] = yaw_c
                desired_yaw = yaw_c
                set_phase("TURN_IN_PLACE")
        else:
            state["active_hand"] = "right" if lat_btn >= 0.0 else "left"
            state["target_yaw"] = yaw_face
            desired_yaw = yaw_face
            set_phase("TURN_IN_PLACE")

    # ------------------------------------------------------------------
    # PHASE 5: TURN_IN_PLACE (rotate standing before lowering)
    # ------------------------------------------------------------------
    elif phase == "TURN_IN_PLACE":
        cur_posture = "stand"
        base_vel = [0.0, 0.0]
        desired_yaw = state["target_yaw"]
        des_lh = list(TUCK_POST_L)
        des_rh = list(TUCK_POST_R)
        yaw_err = abs(_wrap_angle(desired_yaw - ryaw))
        if (yaw_err < 0.08 and abs(yaw_rate) < 0.14 and speed < 0.06) or (
            dt_phase >= 2.4 and yaw_err < 0.18
        ) or dt_phase >= 3.0:
            state["d_stand_before_lower"] = d_panel_plane
            state["last_z"] = rz
            state["z_stable_cnt"] = 0
            if state["target_posture"] == "stand":
                state["scan_idx"] = 0
                set_phase("PRE_ALIGN")
            else:
                set_phase("LOWER_BODY")

    # ------------------------------------------------------------------
    # PHASE 6: LOWER_BODY (squat or kneel while hands tucked wide)
    # ------------------------------------------------------------------
    elif phase == "LOWER_BODY":
        cur_posture = state["target_posture"]
        state["posture"] = cur_posture
        base_vel = [0.0, 0.0]
        desired_yaw = state["target_yaw"]
        des_lh = list(TUCK_POST_L)
        des_rh = list(TUCK_POST_R)

        if abs(rz - state["last_z"]) < 0.006:
            state["z_stable_cnt"] += 1
        else:
            state["z_stable_cnt"] = 0
        state["last_z"] = rz

        z_ok = (
            (cur_posture == "kneel" and rz < 0.56)
            or (cur_posture == "squat" and abs(rz - state["squat_height"]) < 0.06)
        )
        if (dt_phase >= 1.0 and z_ok and state["z_stable_cnt"] >= 3 and speed < 0.06) or dt_phase >= 2.8:
            # Record measured pelvis normal shift
            shift_n = _clamp(d_panel_plane - state["d_stand_before_lower"], -0.06, 0.16)
            state["measured_shift"][cur_posture] = shift_n

            bx, by, bz = _world_to_pelvis(btn_x, btn_y, btn_z, rx, ry, rz, ryaw)
            # Check vertical workspace (LO16)
            if bz < -0.125 and cur_posture == "squat":
                state["target_posture"] = "kneel"
                state["need_step_closer"] = False
                set_phase("STAND_UP")
            elif bz > 0.245 and cur_posture == "kneel":
                state["target_posture"] = "squat"
                state["squat_height"] = _clamp(btn_z + 0.02, 0.57, 0.72)
                state["need_step_closer"] = False
                set_phase("STAND_UP")
            elif bx > 0.45 and t < 48.0:
                # Clearly out of reach after lowering; stand up and step closer
                state["need_step_closer"] = True
                set_phase("STAND_UP")
            else:
                state["scan_idx"] = 0
                set_phase("PRE_ALIGN")

    # ------------------------------------------------------------------
    # PHASE 7: PRE_ALIGN (position active hand 10 cm in front of button)
    # ------------------------------------------------------------------
    elif phase == "PRE_ALIGN":
        cur_posture = state["posture"]
        base_vel = [0.0, 0.0]
        desired_yaw = state["target_yaw"]
        slew_hands = True

        side = state["active_hand"]
        off_t, off_z = SCAN_OFFSETS[state["scan_idx"] % len(SCAN_OFFSETS)]
        twx = btn_x + 0.10 * nx + off_t * t_lx
        twy = btn_y + 0.10 * ny + off_t * t_ly
        twz = btn_z + off_z
        px, py, pz = _world_to_pelvis(twx, twy, twz, rx, ry, rz, ryaw)
        tgt_h = _clamp_hand(side, px, py, pz)

        des_lh = list(TUCK_POST_L)
        des_rh = list(TUCK_POST_R)
        if side == "left":
            des_lh = tgt_h
            cur_cmd = state["cmd_lh"]
            hand_p = lh_p
        else:
            des_rh = tgt_h
            cur_cmd = state["cmd_rh"]
            hand_p = rh_p

        cmd_err = math.sqrt(
            (cur_cmd[0] - tgt_h[0]) ** 2
            + (cur_cmd[1] - tgt_h[1]) ** 2
            + (cur_cmd[2] - tgt_h[2]) ** 2
        )
        meas_err = math.sqrt(
            (hand_p[0] - tgt_h[0]) ** 2
            + (hand_p[1] - tgt_h[1]) ** 2
            + (hand_p[2] - tgt_h[2]) ** 2
        )
        if (dt_phase >= 0.4 and cmd_err < 0.015 and meas_err < 0.09) or dt_phase >= 0.8:
            state["press_offset"] = 0.08
            state["press_hold_t"] = 0.0
            state["press_saturated"] = False
            state["min_hand_n_gap"] = 1.0
            set_phase("PRESS")

    # ------------------------------------------------------------------
    # PHASE 8: PRESS (ramp forward along -normal, hold, diagnose failure)
    # ------------------------------------------------------------------
    elif phase == "PRESS":
        cur_posture = state["posture"]
        base_vel = [0.0, 0.0]
        desired_yaw = state["target_yaw"]
        slew_hands = True

        side = state["active_hand"]
        off_t, off_z = SCAN_OFFSETS[state["scan_idx"] % len(SCAN_OFFSETS)]

        state["press_offset"] = max(-0.10, state["press_offset"] - 0.020)
        if state["press_offset"] <= -0.095:
            state["press_hold_t"] += 0.1

        twx = btn_x + state["press_offset"] * nx + off_t * t_lx
        twy = btn_y + state["press_offset"] * ny + off_t * t_ly
        twz = btn_z + off_z
        px, py, pz = _world_to_pelvis(twx, twy, twz, rx, ry, rz, ryaw)
        tgt_h = _clamp_hand(side, px, py, pz)

        if px >= 0.405:
            state["press_saturated"] = True

        hw = lh_w if side == "left" else rh_w
        hand_n_gap = (hw[0] - btn_x) * nx + (hw[1] - btn_y) * ny
        if hand_n_gap < state["min_hand_n_gap"]:
            state["min_hand_n_gap"] = hand_n_gap

        des_lh = list(TUCK_POST_L)
        des_rh = list(TUCK_POST_R)
        if side == "left":
            des_lh = tgt_h
        else:
            des_rh = tgt_h

        # Done holding push without button press?
        if state["press_hold_t"] >= 0.6 or dt_phase >= 1.9:
            clearly_short = state["press_saturated"] and state["min_hand_n_gap"] > 0.095
            borderline_short = state["press_saturated"] and state["min_hand_n_gap"] > 0.068
            max_scans = 7 if t > 48.0 else (2 if borderline_short else 5)

            if clearly_short and t < 48.0:
                state["need_step_closer"] = True
                set_phase("RETRACT_TO_STAND")
            elif state["scan_idx"] + 1 < max_scans:
                state["scan_idx"] += 1
                set_phase("RETRACT_SCAN")
            else:
                state["need_step_closer"] = state["press_saturated"] or (
                    state["min_hand_n_gap"] > 0.055
                )
                set_phase("RETRACT_TO_STAND")

    # ------------------------------------------------------------------
    # PHASE 9: RETRACT_SCAN (pull straight back out before next offset)
    # ------------------------------------------------------------------
    elif phase == "RETRACT_SCAN":
        cur_posture = state["posture"]
        base_vel = [0.0, 0.0]
        desired_yaw = state["target_yaw"]
        slew_hands = True

        side = state["active_hand"]
        prev_idx = max(0, state["scan_idx"] - 1)
        off_t, off_z = SCAN_OFFSETS[prev_idx % len(SCAN_OFFSETS)]
        twx = btn_x + 0.10 * nx + off_t * t_lx
        twy = btn_y + 0.10 * ny + off_t * t_ly
        twz = btn_z + off_z
        px, py, pz = _world_to_pelvis(twx, twy, twz, rx, ry, rz, ryaw)
        tgt_h = _clamp_hand(side, px, py, pz)

        des_lh = list(TUCK_POST_L)
        des_rh = list(TUCK_POST_R)
        if side == "left":
            des_lh = tgt_h
        else:
            des_rh = tgt_h

        if dt_phase >= 0.35:
            set_phase("PRE_ALIGN")

    # ------------------------------------------------------------------
    # PHASE 10: RETRACT_TO_STAND (pull straight out, then tuck smoothly)
    # ------------------------------------------------------------------
    elif phase == "RETRACT_TO_STAND":
        cur_posture = state["posture"]
        base_vel = [0.0, 0.0]
        desired_yaw = state["target_yaw"]
        slew_hands = True

        side = state["active_hand"]
        hw = lh_w if side == "left" else rh_w
        hp = lh_p if side == "left" else rh_p
        hand_n_gap = (hw[0] - btn_x) * nx + (hw[1] - btn_y) * ny

        des_lh = list(TUCK_POST_L)
        des_rh = list(TUCK_POST_R)

        if dt_phase < 0.35 and hand_n_gap < 0.09:
            # Stage 1: pull straight back along +normal
            twx = btn_x + 0.11 * nx
            twy = btn_y + 0.11 * ny
            twz = btn_z
            px, py, pz = _world_to_pelvis(twx, twy, twz, rx, ry, rz, ryaw)
            tgt_h = _clamp_hand(side, px, py, pz)
            if side == "left":
                des_lh = tgt_h
            else:
                des_rh = tgt_h
        else:
            # Stage 2: tuck cleanly
            if (hp[0] < 0.22 and dt_phase >= 0.5) or dt_phase >= 1.2:
                if cur_posture == "stand":
                    # Skip stand-up wait, directly plan retry
                    set_phase("STAND_UP")
                    state["phase_t"] = t - 3.0
                else:
                    set_phase("STAND_UP")

    # ------------------------------------------------------------------
    # PHASE 11: STAND_UP (return to standing before repositioning)
    # ------------------------------------------------------------------
    elif phase == "STAND_UP":
        cur_posture = "stand"
        state["posture"] = "stand"
        base_vel = [0.0, 0.0]
        desired_yaw = state["target_yaw"]
        des_lh = list(TUCK_POST_L)
        des_rh = list(TUCK_POST_R)

        if (dt_phase >= 1.0 and rz >= 0.72 and speed < 0.07) or dt_phase >= 2.8:
            state["attempt"] += 1
            d_prev = state["d_stand_before_lower"]

            if state["need_step_closer"] and d_prev > state["d_min_safe"] + 0.025:
                # Strictly tighten standoff below failed attempt (LO03, LO12)
                new_d = max(state["d_min_safe"], min(state["d_target"], d_prev) - 0.055)
                state["d_target"] = new_d
                state["d_min_accept"] = max(0.275, new_d - 0.03)
                state["d_max_accept"] = max(
                    state["d_min_accept"] + 0.035, min(d_prev - 0.025, new_d + 0.03)
                )
            else:
                # Switch hand override (LO12)
                state["forced_hand"] = "left" if state["active_hand"] == "right" else "right"
                # If still stuck after 2+ attempts, also step slightly closer or toggle posture
                if state["attempt"] >= 2 and d_prev > state["d_min_safe"] + 0.02:
                    new_d = max(state["d_min_safe"], d_prev - 0.04)
                    state["d_target"] = new_d
                    state["d_min_accept"] = max(0.275, new_d - 0.03)
                    state["d_max_accept"] = max(
                        state["d_min_accept"] + 0.035, min(d_prev - 0.02, new_d + 0.03)
                    )
                if state["attempt"] >= 3 and btn_z >= 0.48:
                    if state["target_posture"] == "kneel":
                        state["target_posture"] = "squat"
                        state["squat_height"] = 0.57
                    else:
                        state["target_posture"] = "kneel"

            state["need_step_closer"] = False
            state["scan_idx"] = 0
            set_phase("APPROACH")

    # Smooth hand command slewing during reaching/retracting
    if slew_hands:
        state["cmd_lh"] = _slew_vec(state["cmd_lh"], des_lh, 0.06)
        state["cmd_rh"] = _slew_vec(state["cmd_rh"], des_rh, 0.06)
    else:
        state["cmd_lh"] = list(des_lh)
        state["cmd_rh"] = list(des_rh)

    # Shortest-direction unwrapped heading command
    heading_cmd = ryaw + _clamp(_wrap_angle(desired_yaw - ryaw), -0.5, 0.5)

    action = {
        "base_velocity": [float(base_vel[0]), float(base_vel[1])],
        "heading": float(heading_cmd),
        "left_hand": [float(v) for v in state["cmd_lh"]],
        "right_hand": [float(v) for v in state["cmd_rh"]],
        "posture": cur_posture,
    }
    if cur_posture == "squat":
        action["squat_height"] = float(_clamp(state["squat_height"], 0.57, 0.72))

    return action, state
