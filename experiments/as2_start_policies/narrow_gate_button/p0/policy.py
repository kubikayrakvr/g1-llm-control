import math
import numpy as np


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(val, lo, hi):
    return lo if val < lo else (hi if val > hi else val)


def _smooth_heading(curr_yaw, target_yaw, max_step=0.6):
    err = _wrap_angle(target_yaw - curr_yaw)
    return _wrap_angle(curr_yaw + _clamp(err, -max_step, max_step))


def _world_vec_to_pelvis(v3, yaw):
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    return np.array([
        cy * v3[0] + sy * v3[1],
        -sy * v3[0] + cy * v3[1],
        v3[2],
    ], dtype=float)


def _pelvis_xy_to_world(v2, yaw):
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    return np.array([
        cy * v2[0] - sy * v2[1],
        sy * v2[0] + cy * v2[1],
    ], dtype=float)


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


def _dist_and_normal_box_2d(p, box):
    c = np.array(box["center"][:2], dtype=float)
    yaw = float(box["yaw"])
    hx = float(box["half_size"][0])
    hy = float(box["half_size"][1])
    d = p - c
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    lx = cy * d[0] + sy * d[1]
    ly = -sy * d[0] + cy * d[1]
    cx = _clamp(lx, -hx, hx)
    cy_pt = _clamp(ly, -hy, hy)
    rx = lx - cx
    ry = ly - cy_pt
    dist = math.hypot(rx, ry)
    if dist > 1e-9:
        nx_l, ny_l = rx / dist, ry / dist
    else:
        # Inside box: push out along nearest face
        dx_face = hx - abs(lx)
        dy_face = hy - abs(ly)
        if dx_face < dy_face:
            nx_l = 1.0 if lx >= 0.0 else -1.0
            ny_l = 0.0
        else:
            nx_l = 0.0
            ny_l = 1.0 if ly >= 0.0 else -1.0
    n_world = np.array([
        cy * nx_l - sy * ny_l,
        sy * nx_l + cy * ny_l,
    ], dtype=float)
    return dist, n_world


def _seg_hits_box_2d(a, b, box, inflate=0.0):
    c = np.array(box["center"][:2], dtype=float)
    yaw = float(box["yaw"])
    hx = float(box["half_size"][0]) + inflate
    hy = float(box["half_size"][1]) + inflate
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    da = a - c
    db = b - c
    la = np.array([cy * da[0] + sy * da[1], -sy * da[0] + cy * da[1]], dtype=float)
    lb = np.array([cy * db[0] + sy * db[1], -sy * db[0] + cy * db[1]], dtype=float)

    d = lb - la
    tmin, tmax = 0.0, 1.0
    for i, h in ((0, hx), (1, hy)):
        if abs(d[i]) < 1e-9:
            if la[i] < -h or la[i] > h:
                return False
        else:
            t1 = (-h - la[i]) / d[i]
            t2 = (h - la[i]) / d[i]
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _compute_panel_path(start_xy, goal_xy, panel, gap_center, n_hat, wall_half_thick):
    goal_dist, _ = _dist_and_normal_box_2d(goal_xy, panel)
    start_dist, _ = _dist_and_normal_box_2d(start_xy, panel)
    seg_inflate = min(0.32, max(0.18, min(goal_dist, start_dist) - 0.02))
    wall_min_n = wall_half_thick + 0.38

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

    corners = _box_corners_2d(panel, inflate=0.52)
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


def _select_posture_for_height(z_btn):
    if z_btn >= 0.70:
        return "stand", 0.65, 0.36
    elif z_btn >= 0.48:
        sh = _clamp(z_btn - 0.04, 0.57, 0.72)
        return "squat", sh, 0.365
    else:
        return "kneel", 0.65, 0.38


def _clamp_hand_target(cmd_p, hand_name):
    x = _clamp(float(cmd_p[0]), 0.15, 0.40)
    z = _clamp(float(cmd_p[2]), -0.15, 0.28)
    if hand_name == "left_hand":
        y = _clamp(float(cmd_p[1]), -0.05, 0.35)
    else:
        y = _clamp(float(cmd_p[1]), -0.35, 0.05)
    return [x, y, z]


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

    # Shift pelvis slightly backward (2 cm along -heading) so toes & heels center in gap
    h_gap = np.array([math.cos(yaw_gap), math.sin(yaw_gap)], dtype=float)
    s_t_target = -0.02 * float(np.dot(h_gap, t_hat))
    s_n_pre = -(wall_half_thick + 0.82)

    # Choose gap exit distance avoiding panel if panel is very close behind wall
    s_n_exit = wall_half_thick + 0.50
    for cand in (wall_half_thick + 0.50, wall_half_thick + 0.44, wall_half_thick + 0.38):
        p_dist, _ = _dist_and_normal_box_2d(gap_center + cand * n_hat, obs["panel"])
        if p_dist >= 0.36:
            s_n_exit = cand
            break
        s_n_exit = cand

    z_btn = float(obs["button"]["pos"][2])
    target_posture, squat_height, d_stand = _select_posture_for_height(z_btn)

    # Choose lateral standing side (+0.13 or -0.13 along robot's left when facing button)
    b_pos = np.array(obs["button"]["pos"][:2], dtype=float)
    b_norm = np.array(obs["button"]["normal"][:2], dtype=float)
    bn_norm = float(np.linalg.norm(b_norm))
    if bn_norm > 1e-6:
        b_norm = b_norm / bn_norm
    b_left = np.array([b_norm[1], -b_norm[0]], dtype=float)
    cand_p = b_pos + d_stand * b_norm + 0.13 * b_left
    cand_m = b_pos + d_stand * b_norm - 0.13 * b_left
    n_p = float(np.dot(cand_p - gap_center, n_hat))
    n_m = float(np.dot(cand_m - gap_center, n_hat))
    lat_sign = 1.0 if n_p >= n_m else -1.0

    return {
        "init": True,
        "phase": "APPROACH_GAP",
        "sub": "SETTLE",
        "sub_t": float(obs["t"]),
        "phase_t": float(obs["t"]),
        "t_hat": t_hat,
        "n_hat": n_hat,
        "gap_center": gap_center,
        "wall_half_thick": wall_half_thick,
        "yaw_gap": yaw_gap,
        "s_t_target": s_t_target,
        "s_n_pre": s_n_pre,
        "s_n_exit": s_n_exit,
        "target_posture": target_posture,
        "squat_height": squat_height,
        "d_stand": d_stand,
        "lat_sign": lat_sign,
        "retry_closer": False,
        "active_hand": "right_hand",
        "bias_p": np.zeros(3, dtype=float),
        "btn_w_push": np.array(obs["button"]["pos"], dtype=float),
        "pulse_target": start_xy.copy(),
        "pulse_dir": np.array([1.0, 0.0], dtype=float),
        "pulse_init_err": 0.1,
    }


def _apply_nav_safety(v, pos, panel, gap_center, n_hat, wall_half_thick):
    vn = float(np.linalg.norm(v))
    if vn < 0.05:
        return np.zeros(2, dtype=float)

    v_out = v.copy()
    s_n = float(np.dot(pos - gap_center, n_hat))
    if s_n < wall_half_thick + 0.44:
        comp_n = float(np.dot(v_out, n_hat))
        if comp_n < 0.0:
            v_out = v_out - comp_n * n_hat
        if s_n < wall_half_thick + 0.40:
            v_out = v_out + 0.25 * n_hat

    p_dist, p_norm = _dist_and_normal_box_2d(pos, panel)
    if p_dist < 0.34:
        comp_p = float(np.dot(v_out, p_norm))
        if comp_p < 0.0:
            v_out = v_out - comp_p * p_norm
        if p_dist < 0.29:
            v_out = v_out + 0.30 * p_norm

    new_norm = float(np.linalg.norm(v_out))
    if new_norm < 0.05:
        return np.zeros(2, dtype=float)
    if new_norm < 0.42:
        v_out = v_out * (0.42 / new_norm)
    elif new_norm > 0.75:
        v_out = v_out * (0.75 / new_norm)
    return v_out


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
    s_t_target = state["s_t_target"]
    s_n_pre = state["s_n_pre"]
    s_n_exit = state["s_n_exit"]

    rel_gap = pos - gap_center
    s_n = float(np.dot(rel_gap, n_hat))
    s_t = float(np.dot(rel_gap, t_hat))

    btn = obs["button"]
    b_w = np.array(btn["pos"], dtype=float)
    b_pos = b_w[:2]
    b_n3 = np.array(btn["normal"], dtype=float)
    bn_len = float(np.linalg.norm(b_n3[:2]))
    if bn_len > 1e-6:
        b_n3 = np.array([b_n3[0] / bn_len, b_n3[1] / bn_len, 0.0], dtype=float)
    b_norm = b_n3[:2]
    b_left = np.array([b_norm[1], -b_norm[0]], dtype=float)
    heading_press = math.atan2(-b_norm[1], -b_norm[0])

    panel = obs["panel"]

    base_vel = np.zeros(2, dtype=float)
    desired_yaw = yaw
    left_hand = None
    right_hand = None
    posture = "stand"
    squat_height = state["squat_height"]

    phase = state["phase"]

    if phase == "APPROACH_GAP":
        stage_pt = gap_center + s_n_pre * n_hat + s_t_target * t_hat
        # If starting close to the wall and off-center, back away from wall first
        if s_n > -(wall_half_thick + 0.55) and abs(s_t - s_t_target) > 0.16:
            target_pt = gap_center + s_n_pre * n_hat + s_t * t_hat
        else:
            target_pt = stage_pt

        pred_pos = pos + 0.22 * vel
        diff = target_pt - pred_pos
        dist_pred = float(np.linalg.norm(diff))
        dist_stage = float(np.linalg.norm(stage_pt - pos))

        if dist_stage < 1.35:
            desired_yaw = yaw_gap
        else:
            desired_yaw = math.atan2(target_pt[1] - pos[1], target_pt[0] - pos[0])

        if (target_pt is stage_pt and dist_pred < 0.08) or (
            abs(s_t - s_t_target) < 0.075
            and (s_n_pre - 0.22) <= s_n <= -(wall_half_thick + 0.58)
            and dist_stage < 0.25
        ):
            state["phase"] = "STAGE_ALIGN"
            state["sub"] = "SETTLE"
            state["sub_t"] = t
            state["phase_t"] = t
            base_vel = np.zeros(2, dtype=float)
            desired_yaw = yaw_gap
        else:
            max_spd = 0.68 if dist_stage > 0.9 else 0.48
            cmd_spd = _clamp(1.4 * dist_pred, 0.42, max_spd)
            if dist_pred > 1e-6:
                base_vel = (diff / dist_pred) * cmd_spd

    elif phase == "STAGE_ALIGN":
        desired_yaw = yaw_gap
        yaw_err = abs(_wrap_angle(yaw_gap - yaw))
        e_t = s_t - s_t_target

        if state["sub"] == "SETTLE":
            base_vel = np.zeros(2, dtype=float)
            settled = (speed < 0.10 and yaw_err < 0.075 and abs(yaw_rate) < 0.25) or (
                (t - state["sub_t"] > 2.4) and yaw_err < 0.095 and speed < 0.14
            )
            if settled:
                if (abs(e_t) <= 0.075 and s_n <= -(wall_half_thick + 0.50)) or (
                    (t - state["phase_t"] > 7.5) and abs(e_t) <= 0.11 and s_n <= -(wall_half_thick + 0.45)
                ):
                    state["phase"] = "PASS_GAP"
                    state["phase_t"] = t
                else:
                    target_n = min(s_n, s_n_pre) if s_n > -(wall_half_thick + 0.55) else s_n
                    adj_target = gap_center + target_n * n_hat + s_t_target * t_hat
                    dp = adj_target - pos
                    err_norm = float(np.linalg.norm(dp))
                    if err_norm > 0.55:
                        state["phase"] = "APPROACH_GAP"
                    elif err_norm > 1e-6:
                        state["sub"] = "PULSE"
                        state["sub_t"] = t
                        state["pulse_target"] = adj_target
                        state["pulse_dir"] = dp / err_norm
                        state["pulse_init_err"] = err_norm
        else:
            # PULSE
            p_target = state["pulse_target"]
            p_dir = state["pulse_dir"]
            rem = float(np.dot(p_target - (pos + 0.22 * vel), p_dir))
            stop_thresh = min(0.03, 0.42 * state["pulse_init_err"])
            if (
                rem <= stop_thresh
                or (t - state["sub_t"] > 0.45)
                or (abs(e_t) < 0.035 and s_n <= -(wall_half_thick + 0.55))
            ):
                state["sub"] = "SETTLE"
                state["sub_t"] = t
                base_vel = np.zeros(2, dtype=float)
            else:
                base_vel = 0.42 * p_dir

    elif phase == "PASS_GAP":
        desired_yaw = yaw_gap
        yaw_err = abs(_wrap_angle(yaw_gap - yaw))
        e_t = s_t - s_t_target
        vel_t = float(np.dot(vel, t_hat))
        p_dist, _ = _dist_and_normal_box_2d(pos, panel)

        if s_n >= s_n_exit or (s_n > wall_half_thick + 0.34 and p_dist < 0.38):
            state["phase"] = "NAV_TO_PANEL"
            state["phase_t"] = t
            base_vel = np.zeros(2, dtype=float)
        elif s_n < -(wall_half_thick + 0.36) and yaw_err > 0.14:
            # Realign yaw before entering gap
            base_vel = np.zeros(2, dtype=float)
        elif s_n < -(wall_half_thick + 0.36) and abs(e_t) > 0.10:
            # Center laterally before entering gap
            v_t = -0.42 if e_t > 0.0 else 0.42
            v_n = 0.0 if s_n > -(wall_half_thick + 0.46) else 0.15
            base_vel = v_n * n_hat + v_t * t_hat
        else:
            v_n = 0.46
            v_t = _clamp(-2.8 * e_t - 0.55 * vel_t, -0.25, 0.25)
            base_vel = v_n * n_hat + v_t * t_hat

    elif phase == "NAV_TO_PANEL":
        press_stand = b_pos + state["d_stand"] * b_norm + state["lat_sign"] * 0.13 * b_left
        ps_dist, _ = _dist_and_normal_box_2d(press_stand, panel)
        if ps_dist < 0.34:
            press_stand = press_stand + (0.34 - ps_dist) * b_norm

        path = _compute_panel_path(pos, press_stand, panel, gap_center, n_hat, wall_half_thick)
        if len(path) > 1 and float(np.linalg.norm(path[0] - pos)) < 0.25:
            path = path[1:]
        wp = path[0]
        is_final = (len(path) == 1)

        dist_wp = float(np.linalg.norm(wp - pos))
        if is_final and dist_wp < 1.05:
            desired_yaw = heading_press
        else:
            desired_yaw = math.atan2(wp[1] - pos[1], wp[0] - pos[0])

        if is_final:
            pred_pos = pos + 0.22 * vel
            diff = wp - pred_pos
            dist_pred = float(np.linalg.norm(diff))
            if dist_pred < 0.075:
                state["phase"] = "ALIGN_PRESS"
                state["sub"] = "SETTLE"
                state["sub_t"] = t
                state["phase_t"] = t
                base_vel = np.zeros(2, dtype=float)
                desired_yaw = heading_press
            else:
                max_spd = 0.62 if dist_wp > 0.7 else 0.46
                cmd_spd = _clamp(1.4 * dist_pred, 0.42, max_spd)
                raw_v = (diff / max(dist_pred, 1e-6)) * cmd_spd
                base_vel = _apply_nav_safety(raw_v, pos, panel, gap_center, n_hat, wall_half_thick)
        else:
            diff = wp - pos
            d_norm = max(float(np.linalg.norm(diff)), 1e-6)
            raw_v = (diff / d_norm) * 0.65
            base_vel = _apply_nav_safety(raw_v, pos, panel, gap_center, n_hat, wall_half_thick)

    elif phase == "ALIGN_PRESS":
        desired_yaw = heading_press
        yaw_err = abs(_wrap_angle(heading_press - yaw))

        if state["sub"] == "SETTLE":
            base_vel = np.zeros(2, dtype=float)
            settled = (speed < 0.07 and yaw_err < 0.10 and abs(yaw_rate) < 0.25) or (
                (t - state["sub_t"] > 2.4) and yaw_err < 0.12 and speed < 0.12
            )
            if settled:
                b_p = _world_vec_to_pelvis(b_w - pos3, yaw)
                bx, by = float(b_p[0]), float(b_p[1])
                tp = state["target_posture"]
                if state["retry_closer"]:
                    bx_min, bx_max = 0.30, 0.375
                elif tp == "stand":
                    bx_min, bx_max = 0.31, 0.405
                elif tp == "squat":
                    bx_min, bx_max = 0.32, 0.405
                else:
                    bx_min, bx_max = 0.335, 0.41
                by_max = 0.26

                p_dist, _ = _dist_and_normal_box_2d(pos, panel)
                if (bx_min <= bx <= bx_max and abs(by) <= by_max and p_dist >= 0.29) or (
                    (t - state["phase_t"] > 7.5) and 0.29 <= bx <= 0.42 and abs(by) <= 0.30
                ):
                    state["phase"] = "SET_POSTURE"
                    state["sub_t"] = t
                    state["phase_t"] = t
                else:
                    bx_des = _clamp(state["d_stand"], bx_min + 0.015, bx_max - 0.015)
                    by_des = _clamp(by, -0.18, 0.18) if abs(by) > 0.23 else by
                    dp_pelvis = np.array([bx - bx_des, by - by_des], dtype=float)
                    dp_world = _pelvis_xy_to_world(dp_pelvis, yaw)
                    err_norm = float(np.linalg.norm(dp_world))
                    if err_norm > 0.65:
                        state["phase"] = "NAV_TO_PANEL"
                    elif err_norm > 1e-6:
                        state["sub"] = "PULSE"
                        state["sub_t"] = t
                        state["pulse_target"] = pos + dp_world
                        state["pulse_dir"] = dp_world / err_norm
                        state["pulse_init_err"] = err_norm
        else:
            p_target = state["pulse_target"]
            p_dir = state["pulse_dir"]
            rem = float(np.dot(p_target - (pos + 0.22 * vel), p_dir))
            stop_thresh = min(0.03, 0.42 * state["pulse_init_err"])
            p_dist, p_norm = _dist_and_normal_box_2d(pos, panel)
            too_close = (p_dist < 0.30) and (float(np.dot(p_dir, p_norm)) < -0.1)
            if rem <= stop_thresh or (t - state["sub_t"] > 0.45) or too_close:
                state["sub"] = "SETTLE"
                state["sub_t"] = t
                base_vel = np.zeros(2, dtype=float)
            else:
                base_vel = 0.40 * p_dir

    elif phase == "SET_POSTURE":
        desired_yaw = heading_press
        base_vel = np.zeros(2, dtype=float)
        posture = state["target_posture"]
        squat_height = state["squat_height"]
        dt_sub = t - state["sub_t"]

        ready = False
        if posture == "stand":
            ready = (pos3[2] > 0.72 and dt_sub >= 0.2) or dt_sub >= 1.0
        elif posture == "squat":
            ready = (abs(pos3[2] - squat_height) < 0.04 and dt_sub >= 0.5) or dt_sub >= 1.8
        else:
            ready = (pos3[2] < 0.55 and dt_sub >= 1.2) or dt_sub >= 2.6

        if ready:
            b_p = _world_vec_to_pelvis(b_w - pos3, yaw)
            state["active_hand"] = "left_hand" if float(b_p[1]) > 0.0 else "right_hand"
            state["bias_p"] = np.zeros(3, dtype=float)
            state["phase"] = "ALIGN_HAND"
            state["sub_t"] = t
            state["phase_t"] = t

    elif phase == "ALIGN_HAND":
        desired_yaw = heading_press
        base_vel = np.zeros(2, dtype=float)
        posture = state["target_posture"]
        squat_height = state["squat_height"]
        hand_name = state["active_hand"]
        dt_sub = t - state["sub_t"]

        target_w = b_w + 0.11 * b_n3
        h_w = np.array(robot[hand_name]["world"], dtype=float)
        err_w = target_w - h_w
        err_perp = err_w - float(np.dot(err_w, b_n3)) * b_n3

        if dt_sub >= 0.2:
            bias_p = state["bias_p"] + 0.25 * _world_vec_to_pelvis(err_perp, yaw)
            bias_p[0] = _clamp(bias_p[0], -0.04, 0.04)
            bias_p[1] = _clamp(bias_p[1], -0.09, 0.09)
            bias_p[2] = _clamp(bias_p[2], -0.09, 0.09)
            state["bias_p"] = bias_p

        cmd_p = _world_vec_to_pelvis(target_w - pos3, yaw) + state["bias_p"]
        clamped_hand = _clamp_hand_target(cmd_p, hand_name)
        if hand_name == "left_hand":
            left_hand = clamped_hand
        else:
            right_hand = clamped_hand

        if (float(np.linalg.norm(err_perp)) < 0.025 and dt_sub >= 0.5) or dt_sub >= 1.8:
            state["phase"] = "PUSH_BUTTON"
            state["sub_t"] = t
            state["phase_t"] = t
            state["btn_w_push"] = b_w.copy()

    elif phase == "PUSH_BUTTON":
        desired_yaw = heading_press
        base_vel = np.zeros(2, dtype=float)
        posture = state["target_posture"]
        squat_height = state["squat_height"]
        hand_name = state["active_hand"]
        dt_push = t - state["sub_t"]

        depth = -0.09 + 0.18 * min(1.0, dt_push / 1.4)
        dither_w = np.zeros(3, dtype=float)
        if dt_push > 1.8:
            ang = 4.0 * (dt_push - 1.8)
            rad = 0.018
            dither_w[:2] = rad * math.cos(ang) * b_left
            dither_w[2] = rad * math.sin(ang)

        target_w = state["btn_w_push"] - depth * b_n3 + dither_w
        h_w = np.array(robot[hand_name]["world"], dtype=float)
        if dt_push < 1.8:
            err_w = target_w - h_w
            err_perp = err_w - float(np.dot(err_w, b_n3)) * b_n3
            bias_p = state["bias_p"] + 0.12 * _world_vec_to_pelvis(err_perp, yaw)
            bias_p[0] = _clamp(bias_p[0], -0.04, 0.04)
            bias_p[1] = _clamp(bias_p[1], -0.09, 0.09)
            bias_p[2] = _clamp(bias_p[2], -0.09, 0.09)
            state["bias_p"] = bias_p

        cmd_p = _world_vec_to_pelvis(target_w - pos3, yaw) + state["bias_p"]
        clamped_hand = _clamp_hand_target(cmd_p, hand_name)
        if hand_name == "left_hand":
            left_hand = clamped_hand
        else:
            right_hand = clamped_hand

        if dt_push > 3.2 and not btn["pressed"]:
            dz = float(b_w[2] - h_w[2])
            if dz < -0.035:
                if state["target_posture"] == "stand":
                    state["target_posture"] = "squat"
                    state["squat_height"] = _clamp(float(b_w[2]) - 0.04, 0.57, 0.72)
                elif state["target_posture"] == "squat" and state["squat_height"] > 0.58:
                    state["squat_height"] = 0.57
                elif state["target_posture"] == "squat":
                    state["target_posture"] = "kneel"
            elif dz > 0.035:
                if state["target_posture"] == "kneel":
                    state["target_posture"] = "squat"
                    state["squat_height"] = 0.62
                elif state["target_posture"] == "squat" and state["squat_height"] < 0.71:
                    state["squat_height"] = 0.72
                elif state["target_posture"] == "squat":
                    state["target_posture"] = "stand"

            dist_along_n = float(np.dot(h_w - b_w, b_n3))
            if dist_along_n > 0.01:
                state["d_stand"] = max(0.31, state["d_stand"] - 0.04)
                state["retry_closer"] = True

            state["phase"] = "RETRACT_STAND"
            state["sub_t"] = t
            state["phase_t"] = t

    elif phase == "RETRACT_STAND":
        desired_yaw = heading_press
        base_vel = np.zeros(2, dtype=float)
        posture = "stand"
        left_hand = None
        right_hand = None
        dt_sub = t - state["sub_t"]
        if (pos3[2] > 0.72 and dt_sub >= 0.6) or dt_sub >= 2.5:
            state["phase"] = "ALIGN_PRESS"
            state["sub"] = "SETTLE"
            state["sub_t"] = t
            state["phase_t"] = t

    # Safety invariant: never walk unless standing upright with hands retracted
    if posture != "stand" or pos3[2] < 0.68:
        base_vel = np.zeros(2, dtype=float)
    if float(np.linalg.norm(base_vel)) >= 0.05:
        left_hand = None
        right_hand = None
        posture = "stand"

    cmd_heading = _smooth_heading(yaw, desired_yaw)
    action = {
        "base_velocity": [float(base_vel[0]), float(base_vel[1])],
        "heading": float(cmd_heading),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = float(squat_height)

    return action, state
