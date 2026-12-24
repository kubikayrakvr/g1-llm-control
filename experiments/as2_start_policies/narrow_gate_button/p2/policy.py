import math
import numpy as np


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _step_heading(cmd_heading, target_heading, max_step=0.095):
    err = _wrap_angle(target_heading - cmd_heading)
    return cmd_heading + _clamp(err, -max_step, max_step)


def _box_corners_2d(box):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    yaw = float(box["yaw"])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    ux = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
    uy = np.array([-math.sin(yaw), math.cos(yaw)], dtype=float)
    c = np.array([cx, cy], dtype=float)
    return [
        c + hx * ux + hy * uy,
        c + hx * ux - hy * uy,
        c - hx * ux + hy * uy,
        c - hx * ux - hy * uy,
    ]


def _dist_to_box_2d(x, y, box):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    yaw = float(box["yaw"])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = x - cx, y - cy
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    qx = abs(lx) - hx
    qy = abs(ly) - hy
    if qx > 0.0 or qy > 0.0:
        ox = max(qx, 0.0) * (1.0 if lx >= 0.0 else -1.0)
        oy = max(qy, 0.0) * (1.0 if ly >= 0.0 else -1.0)
        dist = math.hypot(ox, oy)
        if dist > 1e-9:
            nx_l, ny_l = ox / dist, oy / dist
        else:
            nx_l, ny_l = 1.0, 0.0
    else:
        if qx > qy:
            dist = qx
            nx_l = 1.0 if lx >= 0.0 else -1.0
            ny_l = 0.0
        else:
            dist = qy
            nx_l = 0.0
            ny_l = 1.0 if ly >= 0.0 else -1.0
    nx = c * nx_l - s * ny_l
    ny = s * nx_l + c * ny_l
    return dist, np.array([nx, ny], dtype=float)


def _seg_hits_box_2d(p1, p2, box, margin):
    cx, cy = float(box["center"][0]), float(box["center"][1])
    yaw = float(box["yaw"])
    hx = float(box["half_size"][0]) + margin
    hy = float(box["half_size"][1]) + margin
    c, s = math.cos(yaw), math.sin(yaw)

    d1x, d1y = float(p1[0]) - cx, float(p1[1]) - cy
    d2x, d2y = float(p2[0]) - cx, float(p2[1]) - cy
    ax, ay = c * d1x + s * d1y, -s * d1x + c * d1y
    bx, by = c * d2x + s * d2y, -s * d2x + c * d2y

    dx, dy = bx - ax, by - ay
    tmin, tmax = 0.0, 1.0
    for p0, d, h in ((ax, dx, hx), (ay, dy, hy)):
        if abs(d) < 1e-9:
            if p0 < -h or p0 > h:
                return False
        else:
            t1 = (-h - p0) / d
            t2 = (h - p0) / d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _compute_gate_geometry(gates, start_pos, panel_center):
    b0, b1 = gates[0], gates[1]
    c0 = np.array(b0["center"][:2], dtype=float)
    c1 = np.array(b1["center"][:2], dtype=float)
    d = c1 - c0
    dn = float(np.linalg.norm(d))
    u_centers = d / dn if dn > 1e-6 else np.array([0.0, 1.0])

    yaw0 = float(b0["yaw"])
    ux0 = np.array([math.cos(yaw0), math.sin(yaw0)], dtype=float)
    uy0 = np.array([-math.sin(yaw0), math.cos(yaw0)], dtype=float)
    if abs(float(np.dot(ux0, u_centers))) >= abs(float(np.dot(uy0, u_centers))):
        w_hat = ux0.copy()
    else:
        w_hat = uy0.copy()
    if abs(float(np.dot(w_hat, u_centers))) < 0.85:
        w_hat = u_centers.copy()
    if float(np.dot(w_hat, u_centers)) < 0.0:
        w_hat = -w_hat

    n_hat = np.array([-w_hat[1], w_hat[0]], dtype=float)

    corners0 = _box_corners_2d(b0)
    corners1 = _box_corners_2d(b1)
    w0_vals = [float(np.dot(p, w_hat)) for p in corners0]
    w1_vals = [float(np.dot(p, w_hat)) for p in corners1]
    w0_max = max(w0_vals)
    w1_min = min(w1_vals)

    gap_w = 0.5 * (w0_max + w1_min)
    gap_width = max(0.1, w1_min - w0_max)

    face_pts = [p for p, wv in zip(corners0, w0_vals) if wv >= w0_max - 1e-2]
    face_pts += [p for p, wv in zip(corners1, w1_vals) if wv <= w1_min + 1e-2]
    n_vals = [float(np.dot(p, n_hat)) for p in face_pts]
    n_min, n_max = min(n_vals), max(n_vals)
    gap_n = 0.5 * (n_min + n_max)
    wall_half_thick = max(0.02, 0.5 * (n_max - n_min))

    gap_center = gap_w * w_hat + gap_n * n_hat

    ref_vec = np.array(panel_center[:2], dtype=float) - np.array(start_pos[:2], dtype=float)
    if float(np.dot(ref_vec, n_hat)) < 0.0:
        n_hat = -n_hat

    return {
        "gap_center": gap_center,
        "w_hat": w_hat,
        "n_hat": n_hat,
        "gap_width": gap_width,
        "wall_half_thick": wall_half_thick,
    }


def _plan_path_around_panel(start_2d, goal_2d, panel, gates):
    d_start_p = _dist_to_box_2d(start_2d[0], start_2d[1], panel)[0]
    d_goal_p = _dist_to_box_2d(goal_2d[0], goal_2d[1], panel)[0]
    r_panel = min(0.42, max(0.22, min(d_start_p, d_goal_p) - 0.03))

    d_start_g = min((_dist_to_box_2d(start_2d[0], start_2d[1], g)[0] for g in gates), default=10.0)
    d_goal_g = min((_dist_to_box_2d(goal_2d[0], goal_2d[1], g)[0] for g in gates), default=10.0)
    r_gate = min(0.38, max(0.18, min(d_start_g, d_goal_g) - 0.03))

    def edge_ok(p1, p2, check_gates=True):
        if _seg_hits_box_2d(p1, p2, panel, r_panel):
            return False
        if check_gates:
            for g in gates:
                if _seg_hits_box_2d(p1, p2, g, r_gate):
                    return False
        return True

    if edge_ok(start_2d, goal_2d, True):
        return [goal_2d.copy()]

    pc = np.array(panel["center"][:2], dtype=float)
    pyaw = float(panel["yaw"])
    hx, hy = float(panel["half_size"][0]), float(panel["half_size"][1])
    ux = np.array([math.cos(pyaw), math.sin(pyaw)], dtype=float)
    uy = np.array([-math.sin(pyaw), math.cos(pyaw)], dtype=float)
    r_corner = 0.56
    nodes = [start_2d.copy(), goal_2d.copy()]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            nodes.append(pc + sx * (hx + r_corner) * ux + sy * (hy + r_corner) * uy)

    for check_gates in (True, False):
        n_nodes = len(nodes)
        dist = [float("inf")] * n_nodes
        prev = [-1] * n_nodes
        visited = [False] * n_nodes
        dist[0] = 0.0
        for _ in range(n_nodes):
            u = -1
            best = float("inf")
            for i in range(n_nodes):
                if not visited[i] and dist[i] < best:
                    best = dist[i]
                    u = i
            if u == -1 or u == 1:
                break
            visited[u] = True
            for v in range(n_nodes):
                if not visited[v] and edge_ok(nodes[u], nodes[v], check_gates):
                    w = float(np.linalg.norm(nodes[v] - nodes[u]))
                    if dist[u] + w < dist[v]:
                        dist[v] = dist[u] + w
                        prev[v] = u
        if dist[1] < float("inf"):
            path = []
            cur = 1
            while cur != 0 and cur != -1:
                path.append(nodes[cur])
                cur = prev[cur]
            path.reverse()
            return path

    return [goal_2d.copy()]


def _clamp_walk_vel(vx, vy, min_spd=0.42, max_spd=0.65):
    spd = math.hypot(vx, vy)
    if spd < 1e-6:
        return [0.0, 0.0]
    target_spd = _clamp(spd, min_spd, max_spd)
    scale = target_spd / spd
    return [vx * scale, vy * scale]


def _choose_posture(bz, override=None):
    if override is not None:
        posture, sq_h = override
    elif bz >= 0.70:
        posture, sq_h = "stand", 0.65
    elif bz >= 0.52:
        posture, sq_h = "squat", _clamp(bz - 0.05, 0.57, 0.72)
    else:
        posture, sq_h = "kneel", 0.65

    if posture == "stand":
        expected_z = 0.78
        default_d = 0.35
    elif posture == "squat":
        expected_z = sq_h
        default_d = 0.36
    else:
        expected_z = 0.49
        default_d = 0.37
    return posture, sq_h, expected_z, default_d


def policy(obs, state):
    t = float(obs["t"])
    robot = obs["robot"]
    pos = np.array(robot["pos"], dtype=float)
    pos_2d = pos[:2]
    rz = float(pos[2])
    ryaw = float(robot["yaw"])
    lin_vel = np.array(robot["lin_vel"], dtype=float)
    speed = float(np.linalg.norm(lin_vel))
    yaw_rate = float(robot["yaw_rate"])

    button = obs["button"]
    btn_pos = np.array(button["pos"], dtype=float)
    btn_2d = btn_pos[:2]
    bz = float(btn_pos[2])
    btn_n = np.array(button["normal"][:2], dtype=float)
    bn_norm = float(np.linalg.norm(btn_n))
    btn_n = btn_n / bn_norm if bn_norm > 1e-6 else np.array([-1.0, 0.0])
    heading_press = math.atan2(-btn_n[1], -btn_n[0])
    robot_left_press = np.array([btn_n[1], -btn_n[0]], dtype=float)

    panel = obs["panel"]
    gates = obs.get("gates", [])

    # One-time initialization
    if not state:
        state["cmd_heading"] = ryaw
        state["last_t"] = t
        state["state_enter_t"] = t
        state["posture"] = "stand"
        state["squat_height"] = 0.65
        state["posture_override"] = None
        state["d_target_override"] = None
        state["force_hand"] = None
        state["press_retries"] = 0
        state["backing_up"] = False
        state["creep_dir"] = 1.0
        state["iy"] = 0.0
        state["iz"] = 0.0

        if len(gates) >= 2:
            geom = _compute_gate_geometry(gates, pos_2d, panel["center"])
            state["geom"] = geom
            w_hat = geom["w_hat"]
            yaw_a = math.atan2(w_hat[1], w_hat[0])
            yaw_b = _wrap_angle(yaw_a + math.pi)
            if abs(_wrap_angle(yaw_a - ryaw)) <= abs(_wrap_angle(yaw_b - ryaw)):
                state["yaw_sideways"] = yaw_a
            else:
                state["yaw_sideways"] = yaw_b
            # Slight torso/feet centering offset in pelvis +x direction
            head_dir = np.array([math.cos(state["yaw_sideways"]), math.sin(state["yaw_sideways"])])
            state["w_target"] = -0.02 * float(np.dot(head_dir, w_hat))

            # Check if robot already past the wall
            n_cur = float(np.dot(pos_2d - geom["gap_center"], geom["n_hat"]))
            if n_cur > geom["wall_half_thick"] + 0.45:
                state["phase"] = "NAV_TO_PANEL"
            else:
                state["phase"] = "APPROACH_GAP"
        else:
            state["geom"] = None
            state["phase"] = "NAV_TO_PANEL"

    dt = _clamp(t - state["last_t"], 0.01, 0.25)
    state["last_t"] = t

    def set_phase(new_phase):
        state["phase"] = new_phase
        state["state_enter_t"] = t
        state["settle_steps"] = 0

    phase = state["phase"]
    t_in_state = t - state["state_enter_t"]

    # Default outputs
    base_vel = [0.0, 0.0]
    target_heading = state["cmd_heading"]
    left_hand = None
    right_hand = None
    posture = state["posture"]
    squat_height = state["squat_height"]

    # If button already pressed, hold still
    if button.get("pressed", False):
        return {
            "base_velocity": [0.0, 0.0],
            "heading": state["cmd_heading"],
            "left_hand": state.get("last_lh", None),
            "right_hand": state.get("last_rh", None),
            "posture": posture,
            "squat_height": squat_height,
        }, state

    geom = state.get("geom")

    # ------------------------------------------------------------------
    # PHASE 1: APPROACH_GAP
    # ------------------------------------------------------------------
    if phase == "APPROACH_GAP":
        posture = "stand"
        gc = geom["gap_center"]
        w_hat = geom["w_hat"]
        n_hat = geom["n_hat"]
        wht = geom["wall_half_thick"]
        w_target = state["w_target"]

        rel = pos_2d - gc
        w_cur = float(np.dot(rel, w_hat))
        n_cur = float(np.dot(rel, n_hat))

        entry_dist = wht + 0.95
        p_entry = gc - entry_dist * n_hat + w_target * w_hat
        to_entry = p_entry - pos_2d
        dist_entry = float(np.linalg.norm(to_entry))

        if dist_entry < 0.18 and n_cur < -(wht + 0.72):
            set_phase("ALIGN_SIDEWAYS")
            target_heading = state["yaw_sideways"]
            base_vel = [0.0, 0.0]
        else:
            if n_cur > -(wht + 0.58) and abs(w_cur - w_target) > 0.15:
                # Back away from wall first before moving laterally
                v_dir = -n_hat
                base_vel = _clamp_walk_vel(v_dir[0] * 0.45, v_dir[1] * 0.45, 0.42, 0.55)
                target_heading = ryaw
            else:
                des_spd = 0.62 if dist_entry > 0.7 else 0.44
                v_vec = (to_entry / max(dist_entry, 1e-6)) * des_spd
                base_vel = _clamp_walk_vel(v_vec[0], v_vec[1], 0.42, 0.65)
                if dist_entry < 0.55:
                    target_heading = state["yaw_sideways"]
                else:
                    target_heading = math.atan2(base_vel[1], base_vel[0])

    # ------------------------------------------------------------------
    # PHASE 2: ALIGN_SIDEWAYS
    # ------------------------------------------------------------------
    elif phase == "ALIGN_SIDEWAYS":
        posture = "stand"
        target_heading = state["yaw_sideways"]
        base_vel = [0.0, 0.0]
        yaw_err = abs(_wrap_angle(ryaw - target_heading))
        if yaw_err < 0.075 and speed < 0.08 and abs(yaw_rate) < 0.20:
            state["settle_steps"] = state.get("settle_steps", 0) + 1
        else:
            state["settle_steps"] = 0
        if state["settle_steps"] >= 2 or t_in_state > 3.5:
            set_phase("PASS_GAP")

    # ------------------------------------------------------------------
    # PHASE 3: PASS_GAP
    # ------------------------------------------------------------------
    elif phase == "PASS_GAP":
        posture = "stand"
        target_heading = state["yaw_sideways"]
        gc = geom["gap_center"]
        w_hat = geom["w_hat"]
        n_hat = geom["n_hat"]
        wht = geom["wall_half_thick"]
        w_target = state["w_target"]

        rel = pos_2d - gc
        w_cur = float(np.dot(rel, w_hat))
        n_cur = float(np.dot(rel, n_hat))
        vel_w = float(np.dot(lin_vel, w_hat))
        w_err = w_cur - w_target
        yaw_err = abs(_wrap_angle(ryaw - target_heading))

        # Compute safe exit distance past the wall (respecting panel distance)
        n_exit = wht + 0.65
        while n_exit > wht + 0.36:
            pt_exit = gc + n_exit * n_hat
            if _dist_to_box_2d(pt_exit[0], pt_exit[1], panel)[0] >= 0.48:
                break
            n_exit -= 0.05

        d_panel_now = _dist_to_box_2d(pos_2d[0], pos_2d[1], panel)[0]

        if n_cur >= n_exit or (n_cur > wht + 0.32 and d_panel_now < 0.46):
            state["waypoints"] = None
            set_phase("NAV_TO_PANEL")
            base_vel = [0.0, 0.0]
        elif -(wht + 0.52) < n_cur < -(wht + 0.22) and (abs(w_err) > 0.065 or yaw_err > 0.13):
            # Guard: never enter the gap misaligned; retreat and re-align
            set_phase("APPROACH_GAP")
            v_vec = -0.45 * n_hat
            base_vel = _clamp_walk_vel(v_vec[0], v_vec[1], 0.42, 0.50)
        else:
            if n_cur < -(wht + 0.38):
                # Pre-gap centering runway
                v_w = _clamp(-2.0 * w_err - 0.35 * vel_w, -0.45, 0.45)
                if yaw_err > 0.12 and abs(w_err) <= 0.05:
                    base_vel = [0.0, 0.0]
                else:
                    v_n = 0.42 if abs(w_err) <= 0.05 else 0.15
                    v_vec = v_n * n_hat + v_w * w_hat
                    base_vel = _clamp_walk_vel(v_vec[0], v_vec[1], 0.42, 0.52)
            else:
                # Inside gap: steady sideways progress with tight centering
                v_w = _clamp(-2.2 * w_err - 0.40 * vel_w, -0.32, 0.32)
                v_n = 0.44
                v_vec = v_n * n_hat + v_w * w_hat
                base_vel = _clamp_walk_vel(v_vec[0], v_vec[1], 0.42, 0.52)

    # ------------------------------------------------------------------
    # PHASE 4: NAV_TO_PANEL
    # ------------------------------------------------------------------
    elif phase == "NAV_TO_PANEL":
        posture = "stand"
        _, _, _, default_d = _choose_posture(bz, state["posture_override"])
        d_target = state["d_target_override"] if state["d_target_override"] is not None else default_d

        # Choose pre-press staging point in front of button, clear of gates
        pre_dist = 0.72
        while pre_dist > d_target + 0.16:
            cand = btn_2d + pre_dist * btn_n
            d_g = min((_dist_to_box_2d(cand[0], cand[1], g)[0] for g in gates), default=10.0)
            if d_g >= 0.42:
                break
            pre_dist -= 0.05
        p_pre = btn_2d + pre_dist * btn_n

        # Plan or replan path if needed
        if state.get("waypoints") is None or t_in_state - state.get("wp_plan_t", -10.0) > 6.0:
            state["waypoints"] = _plan_path_around_panel(pos_2d, p_pre, panel, gates)
            state["wp_idx"] = 0
            state["wp_plan_t"] = t_in_state

        waypoints = state["waypoints"]
        wp_idx = state["wp_idx"]
        while wp_idx < len(waypoints) - 1 and float(np.linalg.norm(waypoints[wp_idx] - pos_2d)) < 0.26:
            wp_idx += 1
            state["wp_idx"] = wp_idx
            state["wp_plan_t"] = t_in_state

        wp = waypoints[wp_idx]
        to_wp = wp - pos_2d
        dist_wp = float(np.linalg.norm(to_wp))

        d_btn = float(np.dot(pos_2d - btn_2d, btn_n))
        y_off = float(np.dot(btn_2d - pos_2d, robot_left_press))
        direct_clear = not _seg_hits_box_2d(pos_2d, btn_2d + d_target * btn_n, panel, 0.28)

        if wp_idx == len(waypoints) - 1 and (
            dist_wp < 0.20 or (direct_clear and d_target - 0.02 <= d_btn <= pre_dist + 0.08 and abs(y_off) < 0.22)
        ):
            set_phase("ALIGN_FOR_PRESS")
            target_heading = heading_press
            base_vel = [0.0, 0.0]
        else:
            des_spd = 0.56 if (wp_idx < len(waypoints) - 1 or dist_wp > 0.75) else 0.44
            v_vec = (to_wp / max(dist_wp, 1e-6)) * des_spd

            # Reactive obstacle clearance guard
            d_p, n_p = _dist_to_box_2d(pos_2d[0], pos_2d[1], panel)
            if d_p < 0.44:
                inward = float(np.dot(v_vec, n_p))
                if inward < 0.0:
                    v_vec = v_vec - inward * n_p
                v_vec = v_vec + (0.44 - d_p) * 1.5 * n_p
            for g in gates:
                d_g, n_g = _dist_to_box_2d(pos_2d[0], pos_2d[1], g)
                if d_g < 0.40:
                    inward = float(np.dot(v_vec, n_g))
                    if inward < 0.0:
                        v_vec = v_vec - inward * n_g
                    v_vec = v_vec + (0.40 - d_g) * 1.5 * n_g

            base_vel = _clamp_walk_vel(v_vec[0], v_vec[1], 0.42, 0.62)
            if wp_idx == len(waypoints) - 1 and dist_wp < 0.85:
                target_heading = heading_press
            else:
                target_heading = math.atan2(base_vel[1], base_vel[0])

    # ------------------------------------------------------------------
    # PHASE 5: ALIGN_FOR_PRESS
    # ------------------------------------------------------------------
    elif phase == "ALIGN_FOR_PRESS":
        posture = "stand"
        target_heading = heading_press
        base_vel = [0.0, 0.0]
        yaw_err = abs(_wrap_angle(ryaw - heading_press))
        if yaw_err < 0.08 and speed < 0.08 and abs(yaw_rate) < 0.20:
            state["settle_steps"] = state.get("settle_steps", 0) + 1
        else:
            state["settle_steps"] = 0
        if state["settle_steps"] >= 2 or t_in_state > 3.5:
            state["backing_up"] = False
            set_phase("APPROACH_BUTTON")

    # ------------------------------------------------------------------
    # PHASE 6: APPROACH_BUTTON
    # ------------------------------------------------------------------
    elif phase == "APPROACH_BUTTON":
        posture = "stand"
        target_heading = heading_press
        _, _, _, default_d = _choose_posture(bz, state["posture_override"])
        d_target = state["d_target_override"] if state["d_target_override"] is not None else default_d
        d_min = d_target - 0.045
        d_max = d_target + 0.045

        d_btn = float(np.dot(pos_2d - btn_2d, btn_n))
        y_off = float(np.dot(btn_2d - pos_2d, robot_left_press))
        v_d = float(np.dot(lin_vel, btn_n))
        d_pred = d_btn + min(0.0, v_d) * 0.18
        yaw_err = abs(_wrap_angle(ryaw - heading_press))

        if state.get("backing_up", False):
            v_lat = _clamp(1.2 * y_off, -0.18, 0.18)
            v_vec = 0.42 * btn_n + v_lat * robot_left_press
            base_vel = _clamp_walk_vel(v_vec[0], v_vec[1], 0.42, 0.48)
            if d_btn >= d_target + 0.25:
                state["backing_up"] = False
        elif d_btn < d_min:
            state["backing_up"] = True
            v_vec = 0.42 * btn_n
            base_vel = _clamp_walk_vel(v_vec[0], v_vec[1], 0.42, 0.48)
        elif d_min <= d_btn <= d_max and abs(y_off) <= 0.20:
            base_vel = [0.0, 0.0]
            if speed < 0.07 and yaw_err < 0.09 and abs(yaw_rate) < 0.20:
                state["settle_steps"] = state.get("settle_steps", 0) + 1
            else:
                state["settle_steps"] = 0
            if state["settle_steps"] >= 2:
                set_phase("SET_POSTURE")
        elif d_btn > d_max:
            if d_pred <= d_target + 0.01 and abs(y_off) <= 0.20:
                base_vel = [0.0, 0.0]
            elif d_btn - d_target > 0.20:
                v_toward = 0.42
                v_lat = _clamp(1.8 * y_off, -0.25, 0.25)
                v_vec = -v_toward * btn_n + v_lat * robot_left_press
                base_vel = _clamp_walk_vel(v_vec[0], v_vec[1], 0.42, 0.50)
            else:
                # Diagonal creep for millimeter-accurate stopping in d_btn
                err_d = d_btn - d_target
                v_toward = _clamp(1.0 * err_d, 0.12, 0.22)
                if y_off > 0.09:
                    creep_dir = 1.0
                elif y_off < -0.09:
                    creep_dir = -1.0
                else:
                    creep_dir = state.get("creep_dir", 1.0 if y_off >= 0.0 else -1.0)
                # Avoid creeping into a gate slab
                probe = pos_2d + 0.22 * creep_dir * robot_left_press
                if any(_dist_to_box_2d(probe[0], probe[1], g)[0] < 0.36 for g in gates):
                    creep_dir = -creep_dir
                state["creep_dir"] = creep_dir
                v_lat = creep_dir * math.sqrt(max(0.0, 0.43 * 0.43 - v_toward * v_toward))
                v_vec = -v_toward * btn_n + v_lat * robot_left_press
                base_vel = _clamp_walk_vel(v_vec[0], v_vec[1], 0.42, 0.46)
        else:
            # Good distance, adjust laterally
            v_lat = 0.42 * (1.0 if y_off > 0.0 else -1.0)
            v_d_corr = _clamp(1.5 * (d_target - d_btn), -0.12, 0.12)
            v_vec = v_d_corr * btn_n + v_lat * robot_left_press
            base_vel = _clamp_walk_vel(v_vec[0], v_vec[1], 0.42, 0.48)

    # ------------------------------------------------------------------
    # PHASE 7: SET_POSTURE
    # ------------------------------------------------------------------
    elif phase == "SET_POSTURE":
        target_heading = heading_press
        base_vel = [0.0, 0.0]
        des_posture, des_sq_h, expected_z, _ = _choose_posture(bz, state["posture_override"])

        if t_in_state < 0.20 and (speed > 0.06 or abs(yaw_rate) > 0.15):
            # Ensure completely still before changing posture
            posture = state["posture"]
            squat_height = state["squat_height"]
        else:
            posture = des_posture
            squat_height = des_sq_h
            if posture == "stand":
                if abs(rz - expected_z) < 0.06 and speed < 0.06:
                    state["settle_steps"] = state.get("settle_steps", 0) + 1
                else:
                    state["settle_steps"] = 0
                if state["settle_steps"] >= 2 or t_in_state > 1.2:
                    state["active_hand"] = None
                    state["iy"] = 0.0
                    state["iz"] = 0.0
                    set_phase("PRE_PRESS")
            else:
                if abs(rz - expected_z) < 0.045 and speed < 0.06:
                    state["settle_steps"] = state.get("settle_steps", 0) + 1
                else:
                    state["settle_steps"] = 0
                if state["settle_steps"] >= 3 or t_in_state > 2.2:
                    state["active_hand"] = None
                    state["iy"] = 0.0
                    state["iz"] = 0.0
                    set_phase("PRE_PRESS")

    # ------------------------------------------------------------------
    # PHASE 8: PRE_PRESS
    # ------------------------------------------------------------------
    elif phase == "PRE_PRESS":
        target_heading = heading_press
        base_vel = [0.0, 0.0]

        # Transform button position into current pelvis frame
        dx, dy, dz = btn_pos[0] - pos[0], btn_pos[1] - pos[1], btn_pos[2] - pos[2]
        c, s = math.cos(ryaw), math.sin(ryaw)
        bx_p = c * dx + s * dy
        by_p = -s * dx + c * dy
        bz_p = dz

        if state.get("active_hand") is None:
            if state.get("force_hand") is not None:
                state["active_hand"] = state["force_hand"]
            else:
                state["active_hand"] = "left" if by_p >= 0.0 else "right"

        hand_side = state["active_hand"]
        hand_key = "left_hand" if hand_side == "left" else "right_hand"
        y_lo, y_hi = (-0.05, 0.35) if hand_side == "left" else (-0.35, 0.05)
        hand_p = robot[hand_key]["pelvis"]

        ey = by_p - float(hand_p[1])
        ez = bz_p - float(hand_p[2])
        state["iy"] = _clamp(state["iy"] + 0.5 * ey * dt, -0.08, 0.08)
        state["iz"] = _clamp(state["iz"] + 0.5 * ez * dt, -0.08, 0.08)

        tx = _clamp(bx_p - 0.13, 0.15, 0.30)
        ty = _clamp(by_p + state["iy"], y_lo, y_hi)
        tz = _clamp(bz_p + state["iz"], -0.15, 0.28)
        target_hand = [tx, ty, tz]

        if hand_side == "left":
            left_hand = target_hand
        else:
            right_hand = target_hand

        if (abs(ey) < 0.035 and abs(ez) < 0.035 and t_in_state >= 0.45) or t_in_state >= 1.5:
            state["push_x"] = tx
            state["max_reach_t"] = None
            set_phase("PRESS")

    # ------------------------------------------------------------------
    # PHASE 9: PRESS
    # ------------------------------------------------------------------
    elif phase == "PRESS":
        target_heading = heading_press
        base_vel = [0.0, 0.0]

        dx, dy, dz = btn_pos[0] - pos[0], btn_pos[1] - pos[1], btn_pos[2] - pos[2]
        c, s = math.cos(ryaw), math.sin(ryaw)
        bx_p = c * dx + s * dy
        by_p = -s * dx + c * dy
        bz_p = dz

        hand_side = state.get("active_hand", "left")
        hand_key = "left_hand" if hand_side == "left" else "right_hand"
        y_lo, y_hi = (-0.05, 0.35) if hand_side == "left" else (-0.35, 0.05)
        hand_p = robot[hand_key]["pelvis"]

        state["push_x"] = min(0.40, state.get("push_x", 0.22) + 0.18 * dt)
        if state["push_x"] >= 0.399 and state.get("max_reach_t") is None:
            state["max_reach_t"] = t

        # Small gentle probe pattern if still not pressed after reaching max x
        probe_y, probe_z = 0.0, 0.0
        t_at_max = 0.0 if state.get("max_reach_t") is None else (t - state["max_reach_t"])
        if t_at_max > 0.6:
            idx = int((t_at_max - 0.6) / 0.4)
            probes = [(0.0, 0.025), (0.0, -0.025), (0.025, 0.0), (-0.025, 0.0)]
            if idx < len(probes):
                probe_y, probe_z = probes[idx]

        ey = (by_p + probe_y) - float(hand_p[1])
        ez = (bz_p + probe_z) - float(hand_p[2])
        state["iy"] = _clamp(state["iy"] + 0.5 * ey * dt, -0.08, 0.08)
        state["iz"] = _clamp(state["iz"] + 0.5 * ez * dt, -0.08, 0.08)

        tx = _clamp(state["push_x"], 0.15, 0.40)
        ty = _clamp(by_p + probe_y + state["iy"] + 0.20 * ey, y_lo, y_hi)
        tz = _clamp(bz_p + probe_z + state["iz"] + 0.20 * ez, -0.15, 0.28)
        target_hand = [tx, ty, tz]

        if hand_side == "left":
            left_hand = target_hand
        else:
            right_hand = target_hand

        # Recovery if pressing failed after full probe
        if t_at_max > 2.3:
            state["press_retries"] = state.get("press_retries", 0) + 1
            cur_posture, cur_sq_h, _, default_d = _choose_posture(bz, state["posture_override"])
            cur_d_target = state["d_target_override"] if state["d_target_override"] is not None else default_d

            need_walk = True
            if bz_p - float(hand_p[2]) > 0.045 and tz >= 0.26:
                # Too low -> go taller
                if cur_posture == "kneel":
                    state["posture_override"] = ("squat", 0.64)
                    need_walk = False
                elif cur_posture == "squat":
                    if cur_sq_h < 0.70:
                        state["posture_override"] = ("squat", 0.72)
                    else:
                        state["posture_override"] = ("stand", 0.65)
                    need_walk = False
            elif float(hand_p[2]) - bz_p > 0.045 and tz <= -0.13:
                # Too high -> go lower
                if cur_posture == "stand":
                    state["posture_override"] = ("squat", 0.62)
                    need_walk = False
                elif cur_posture == "squat":
                    if cur_sq_h > 0.59:
                        state["posture_override"] = ("squat", 0.57)
                    else:
                        state["posture_override"] = ("kneel", 0.65)
                    need_walk = False

            if need_walk:
                if cur_d_target > 0.295:
                    state["d_target_override"] = max(0.29, cur_d_target - 0.04)
                else:
                    state["force_hand"] = "right" if hand_side == "left" else "left"
                    state["d_target_override"] = 0.34
                state["recover_next"] = "APPROACH_BUTTON"
            else:
                state["recover_next"] = "SET_POSTURE"

            set_phase("RECOVER_STAND")

    # ------------------------------------------------------------------
    # PHASE 10: RECOVER_STAND
    # ------------------------------------------------------------------
    elif phase == "RECOVER_STAND":
        target_heading = heading_press
        base_vel = [0.0, 0.0]
        left_hand = None
        right_hand = None
        posture = "stand"
        if rz > 0.72 and speed < 0.07 and t_in_state >= 0.45:
            state["settle_steps"] = state.get("settle_steps", 0) + 1
        else:
            state["settle_steps"] = 0
        if state["settle_steps"] >= 2 or t_in_state > 2.2:
            state["backing_up"] = False
            set_phase(state.get("recover_next", "APPROACH_BUTTON"))

    # Update rate-limited heading and persist state
    state["cmd_heading"] = _step_heading(state["cmd_heading"], target_heading, max_step=0.095)
    state["posture"] = posture
    state["squat_height"] = squat_height
    state["last_lh"] = left_hand
    state["last_rh"] = right_hand

    action = {
        "base_velocity": [float(base_vel[0]), float(base_vel[1])],
        "heading": float(state["cmd_heading"]),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
        "squat_height": float(squat_height),
    }
    return action, state
