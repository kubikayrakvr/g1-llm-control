import math
import numpy as np


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _world_to_pelvis(p_world, robot_pos, robot_yaw):
    dx = p_world[0] - robot_pos[0]
    dy = p_world[1] - robot_pos[1]
    dz = p_world[2] - robot_pos[2]
    c = math.cos(robot_yaw)
    s = math.sin(robot_yaw)
    return np.array([c * dx + s * dy, -s * dx + c * dy, dz], dtype=float)


def _rot_world_to_pelvis_vec(v_world, robot_yaw):
    c = math.cos(robot_yaw)
    s = math.sin(robot_yaw)
    return np.array(
        [c * v_world[0] + s * v_world[1], -s * v_world[0] + c * v_world[1], v_world[2]],
        dtype=float,
    )


def _clamp_hand(p, hand_side):
    x = _clamp(float(p[0]), 0.15, 0.40)
    z = _clamp(float(p[2]), -0.15, 0.28)
    if hand_side == "left":
        y = _clamp(float(p[1]), -0.05, 0.35)
    else:
        y = _clamp(float(p[1]), -0.35, 0.05)
    return [x, y, z]


def _obb_sdf_2d(p, center, yaw, hx, hy):
    dx = p[0] - center[0]
    dy = p[1] - center[1]
    c = math.cos(yaw)
    s = math.sin(yaw)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cx = _clamp(lx, -hx, hx)
    cy = _clamp(ly, -hy, hy)
    qx = lx - cx
    qy = ly - cy
    if qx != 0.0 or qy != 0.0:
        dist = math.hypot(qx, qy)
        nx_l = qx / dist
        ny_l = qy / dist
    else:
        ox = hx - abs(lx)
        oy = hy - abs(ly)
        if ox < oy:
            dist = -ox
            nx_l = 1.0 if lx >= 0.0 else -1.0
            ny_l = 0.0
        else:
            dist = -oy
            nx_l = 0.0
            ny_l = 1.0 if ly >= 0.0 else -1.0
    nx = c * nx_l - s * ny_l
    ny = s * nx_l + c * ny_l
    return dist, np.array([nx, ny], dtype=float)


def _point_in_expanded_obb(p, center, yaw, hx, hy, margin):
    dx = p[0] - center[0]
    dy = p[1] - center[1]
    c = math.cos(yaw)
    s = math.sin(yaw)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    return abs(lx) <= hx + margin and abs(ly) <= hy + margin


def _push_out_expanded_obb(p, center, yaw, hx, hy, margin, extra=0.05):
    dx = p[0] - center[0]
    dy = p[1] - center[1]
    c = math.cos(yaw)
    s = math.sin(yaw)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    ex = hx + margin
    ey = hy + margin
    if abs(lx) <= ex and abs(ly) <= ey:
        ox = ex - abs(lx)
        oy = ey - abs(ly)
        if ox < oy:
            lx = (ex + extra) if lx >= 0.0 else -(ex + extra)
        else:
            ly = (ey + extra) if ly >= 0.0 else -(ey + extra)
        wx = center[0] + c * lx - s * ly
        wy = center[1] + s * lx + c * ly
        return np.array([wx, wy], dtype=float), True
    return p, False


def _seg_hits_obb(a, b, center, yaw, hx, hy, margin):
    c = math.cos(yaw)
    s = math.sin(yaw)
    ax = a[0] - center[0]
    ay = a[1] - center[1]
    bx = b[0] - center[0]
    by = b[1] - center[1]
    p0x = c * ax + s * ay
    p0y = -s * ax + c * ay
    p1x = c * bx + s * by
    p1y = -s * bx + c * by
    dx = p1x - p0x
    dy = p1y - p0y
    ex = hx + margin
    ey = hy + margin
    tmin = 0.0
    tmax = 1.0
    for p0, d, e in ((p0x, dx, ex), (p0y, dy, ey)):
        if abs(d) < 1e-9:
            if abs(p0) > e:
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


def _plan_path(start, goal, obstacles):
    s = np.array(start, dtype=float)
    prefix = []
    for _ in range(4):
        moved = False
        for c, yaw, hx, hy, m in obstacles:
            s, ch = _push_out_expanded_obb(s, c, yaw, hx, hy, m, extra=0.05)
            if ch:
                moved = True
        if not moved:
            break
    if float(np.linalg.norm(s - start)) > 0.02:
        prefix.append(s)

    g = np.array(goal, dtype=float)
    g_pushed = False
    for _ in range(4):
        moved = False
        for c, yaw, hx, hy, m in obstacles:
            g, ch = _push_out_expanded_obb(g, c, yaw, hx, hy, m, extra=0.04)
            if ch:
                moved = True
                g_pushed = True
        if not moved:
            break

    def clear(p, q):
        for c, yaw, hx, hy, m in obstacles:
            if _seg_hits_obb(p, q, c, yaw, hx, hy, m):
                return False
        return True

    if clear(s, g):
        res = prefix + [g]
        if g_pushed:
            res.append(np.array(goal, dtype=float))
        return res

    nodes = [s, g]
    for c, yaw, hx, hy, m in obstacles:
        co = math.cos(yaw)
        si = math.sin(yaw)
        ex = hx + m + 0.08
        ey = hy + m + 0.08
        for sx in (-ex, ex):
            for sy in (-ey, ey):
                cand = np.array(
                    [c[0] + co * sx - si * sy, c[1] + si * sx + co * sy],
                    dtype=float,
                )
                ok = True
                for oc, oyaw, ohx, ohy, om in obstacles:
                    if _point_in_expanded_obb(cand, oc, oyaw, ohx, ohy, om):
                        ok = False
                        break
                if ok:
                    nodes.append(cand)

    n = len(nodes)
    dist = [float("inf")] * n
    prev = [-1] * n
    vis = [False] * n
    dist[0] = 0.0
    for _ in range(n):
        u = -1
        best = float("inf")
        for i in range(n):
            if not vis[i] and dist[i] < best:
                best = dist[i]
                u = i
        if u == -1 or u == 1:
            break
        vis[u] = True
        for v in range(n):
            if vis[v]:
                continue
            d_uv = float(np.linalg.norm(nodes[u] - nodes[v]))
            if dist[u] + d_uv < dist[v]:
                if clear(nodes[u], nodes[v]):
                    dist[v] = dist[u] + d_uv
                    prev[v] = u

    if prev[1] == -1:
        res = prefix + [g]
        if g_pushed:
            res.append(np.array(goal, dtype=float))
        return res

    path = []
    cur = 1
    while cur != -1:
        path.append(nodes[cur])
        cur = prev[cur]
    path.reverse()
    res = prefix + path[1:]
    if g_pushed:
        res.append(np.array(goal, dtype=float))
    return res


def _box_support_radius(box_yaw, hx, hy, direction):
    c = math.cos(box_yaw)
    s = math.sin(box_yaw)
    dux = abs(direction[0] * c + direction[1] * s)
    duy = abs(-direction[0] * s + direction[1] * c)
    return hx * dux + hy * duy


def _choose_push_dir(box_pos, target_pos, panel_c, panel_yaw, panel_hx, panel_hy):
    diff = target_pos - box_pos
    nrm = float(np.linalg.norm(diff))
    if nrm < 1e-6:
        return np.array([1.0, 0.0], dtype=float), 0.65
    u0 = diff / nrm
    base_ang = math.atan2(u0[1], u0[0])
    # Try direct direction first, then progressively angled directions if panel blocks behind box
    for deg in (0, 25, -25, 45, -45, 70, -70, 95, -95):
        ang = base_ang + math.radians(deg)
        u = np.array([math.cos(ang), math.sin(ang)], dtype=float)
        for d_stage in (0.65, 0.52):
            p_st = box_pos - d_stage * u
            dp, _ = _obb_sdf_2d(p_st, panel_c, panel_yaw, panel_hx, panel_hy)
            if dp >= 0.48:
                # Also ensure we don't push the box straight into the panel
                p_ahead = box_pos + 0.30 * u
                dp_ahead, _ = _obb_sdf_2d(p_ahead, panel_c, panel_yaw, panel_hx, panel_hy)
                if dp_ahead >= 0.28 or deg == 0:
                    return u, d_stage
    return u0, 0.55


def _shield_panel_vel(vel, robot_xy, panel_c, panel_yaw, panel_hx, panel_hy, min_clear=0.46):
    dp, n_p = _obb_sdf_2d(robot_xy, panel_c, panel_yaw, panel_hx, panel_hy)
    if dp >= min_clear:
        return vel
    v = np.array(vel, dtype=float)
    vn = float(np.dot(v, n_p))
    if vn < 0.0:
        v = v - vn * n_p
    if dp < min_clear - 0.04:
        push_out = (min_clear - dp) * 4.0
        v = v + push_out * n_p
    spd = float(np.linalg.norm(v))
    if spd >= 0.05:
        spd_c = _clamp(spd, 0.40, 0.65)
        v = v * (spd_c / spd)
    else:
        v = np.zeros(2, dtype=float)
    return v


def _make_action(vel, heading, left_hand=None, right_hand=None, posture="stand", squat_height=None):
    vx, vy = float(vel[0]), float(vel[1])
    spd = math.hypot(vx, vy)
    if posture != "stand" or spd < 0.05:
        vx, vy = 0.0, 0.0
    else:
        spd_c = _clamp(spd, 0.40, 0.80)
        vx = vx * (spd_c / spd)
        vy = vy * (spd_c / spd)
    act = {
        "base_velocity": [vx, vy],
        "heading": float(heading),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
    }
    if posture == "squat" and squat_height is not None:
        act["squat_height"] = float(_clamp(squat_height, 0.57, 0.72))
    return act


def policy(obs, state):
    t = float(obs["t"])
    robot = obs["robot"]
    r_pos = np.array(robot["pos"], dtype=float)
    r_xy = r_pos[:2]
    r_yaw = float(robot["yaw"])
    r_vel = np.array(robot["lin_vel"], dtype=float)
    r_spd = float(np.linalg.norm(r_vel))
    r_yr = float(robot["yaw_rate"])

    box = obs["box"]
    b_pos = np.array(box["center"], dtype=float)
    b_xy = b_pos[:2]
    b_yaw = float(box["yaw"])
    b_hx, b_hy = float(box["half_size"][0]), float(box["half_size"][1])
    b_vel = np.array(box["lin_vel"], dtype=float)

    goal_xy = np.array(obs["goal"]["pos"], dtype=float)

    panel = obs["panel"]
    p_c = np.array(panel["center"][:2], dtype=float)
    p_yaw = float(panel["yaw"])
    p_hx, p_hy = float(panel["half_size"][0]), float(panel["half_size"][1])

    btn = obs["button"]
    btn_pos = np.array(btn["pos"], dtype=float)
    btn_n_raw = np.array(btn["normal"][:2], dtype=float)
    btn_n_norm = float(np.linalg.norm(btn_n_raw))
    btn_n = btn_n_raw / btn_n_norm if btn_n_norm > 1e-6 else np.array([1.0, 0.0])
    btn_n3 = np.array([btn_n[0], btn_n[1], 0.0], dtype=float)
    btn_t = np.array([-btn_n[1], btn_n[0]], dtype=float)
    yaw_btn = math.atan2(-btn_n[1], -btn_n[0])

    d_panel, n_panel = _obb_sdf_2d(r_xy, p_c, p_yaw, p_hx, p_hy)

    # Initialize state
    if not state:
        state["mode"] = "BOX_NAV"
        state["mode_t"] = t
        state["box_done"] = False
        state["goal_hold_start"] = None
        state["squat_push_cooldown"] = 0.0
        state["push_x"] = 0.15
        state["push_max_t"] = None
        state["stand_ok_t"] = None
        state["btn_target_dn"] = 0.41
        state["press_hand"] = "right"
        state["btn_posture"] = "stand"
        state["btn_squat_h"] = 0.65
        state["press_offset"] = 0.14
        state["hand_int"] = np.zeros(3, dtype=float)
        state["press_end_t"] = None
        state["last_heading"] = r_yaw

    def set_mode(new_mode):
        state["mode"] = new_mode
        state["mode_t"] = t
        state["stand_ok_t"] = None
        state["push_max_t"] = None
        state["press_end_t"] = None

    # ------------------------------------------------------------------
    # PHASE 1: BOX PUSHING & 1-SECOND DWELL CHECK
    # ------------------------------------------------------------------
    box_dist = float(np.linalg.norm(b_xy - goal_xy))
    if not state["box_done"]:
        if box_dist <= 0.095:
            if state["goal_hold_start"] is None:
                state["goal_hold_start"] = t
            if t - state["goal_hold_start"] >= 1.25:
                state["box_done"] = True
                if r_pos[2] < 0.72 or state["mode"] == "BOX_SQUAT_PUSH":
                    set_mode("BTN_STAND_UP")
                else:
                    set_mode("BTN_NAV")
            else:
                # Hold completely still while box dwells in goal
                cur_posture = "squat" if state["mode"] == "BOX_SQUAT_PUSH" else "stand"
                lh, rh = None, None
                if cur_posture == "squat":
                    # Pull hands back slightly so they don't keep pushing the box
                    b_p = _world_to_pelvis(b_pos, r_pos, r_yaw)
                    lh = _clamp_hand([0.15, b_p[1] + 0.12, -0.15], "left")
                    rh = _clamp_hand([0.15, b_p[1] - 0.12, -0.15], "right")
                return (
                    _make_action(
                        [0.0, 0.0],
                        state["last_heading"],
                        left_hand=lh,
                        right_hand=rh,
                        posture=cur_posture,
                        squat_height=0.57,
                    ),
                    state,
                )
        elif box_dist > 0.098:
            state["goal_hold_start"] = None

    # Execute Phase 1 state machine
    if not state["box_done"]:
        # Route box around panel if panel blocks box -> goal
        box_obs = [(p_c, p_yaw, p_hx, p_hy, max(b_hx, b_hy) + 0.22)]
        box_path = _plan_path(b_xy, goal_xy, box_obs)
        box_target = box_path[0]
        if len(box_path) > 1 and float(np.linalg.norm(b_xy - box_target)) < 0.20:
            box_target = box_path[1]
        aiming_final_goal = float(np.linalg.norm(box_target - goal_xy)) < 0.05

        u_push, d_stage = _choose_push_dir(b_xy, box_target, p_c, p_yaw, p_hx, p_hy)
        u_perp = np.array([-u_push[1], u_push[0]], dtype=float)
        yaw_push = math.atan2(u_push[1], u_push[0])
        r_box = _box_support_radius(b_yaw, b_hx, b_hy, u_push)

        rel = r_xy - b_xy
        back = -float(np.dot(rel, u_push))
        lat = float(np.dot(rel, u_perp))
        yaw_err = _wrap_angle(yaw_push - r_yaw)

        mode = state["mode"]

        if mode == "BOX_STAND_UP":
            if r_pos[2] >= 0.72:
                if state["stand_ok_t"] is None:
                    state["stand_ok_t"] = t
                if t - state["stand_ok_t"] >= 0.25:
                    set_mode("BOX_NAV")
            else:
                state["stand_ok_t"] = None
            state["last_heading"] = r_yaw
            return _make_action([0.0, 0.0], r_yaw, None, None, "stand"), state

        if mode == "BOX_SQUAT_PUSH":
            state["last_heading"] = yaw_push
            # Wait for squat to settle before extending hands
            if r_pos[2] <= 0.63 or (t - state["mode_t"] >= 0.85):
                state["push_x"] = min(0.40, state["push_x"] + 0.025)
            b_p = _world_to_pelvis(b_pos, r_pos, r_yaw)
            px = state["push_x"]
            lh = _clamp_hand([px, b_p[1] + 0.10, -0.15], "left")
            rh = _clamp_hand([px, b_p[1] - 0.10, -0.15], "right")

            if px >= 0.398:
                if state["push_max_t"] is None:
                    state["push_max_t"] = t
            if (
                (state["push_max_t"] is not None and t - state["push_max_t"] >= 0.6)
                or (t - state["mode_t"] >= 2.8)
                or (back > 0.65)
                or (abs(lat) > 0.22)
            ):
                state["squat_push_cooldown"] = t + 3.5
                set_mode("BOX_STAND_UP")
                return _make_action([0.0, 0.0], yaw_push, None, None, "stand"), state

            return (
                _make_action([0.0, 0.0], yaw_push, lh, rh, "squat", squat_height=0.57),
                state,
            )

        if mode == "BOX_SETTLE":
            state["last_heading"] = yaw_push
            b_spd = float(np.linalg.norm(b_vel))
            if (t - state["mode_t"] >= 0.55 and r_spd < 0.10 and b_spd < 0.06) or (
                t - state["mode_t"] >= 1.1
            ):
                set_mode("BOX_ALIGN")
            return _make_action([0.0, 0.0], yaw_push, None, None, "stand"), state

        if mode == "BOX_NAV":
            # Ensure standing before walking
            if r_pos[2] < 0.70:
                set_mode("BOX_STAND_UP")
                return _make_action([0.0, 0.0], r_yaw, None, None, "stand"), state

            # Already well aligned behind box?
            if 0.36 <= back <= 0.85 and abs(lat) <= 0.14 and d_panel >= 0.45:
                set_mode("BOX_ALIGN")
                mode = "BOX_ALIGN"
            else:
                p_stage = b_xy - d_stage * u_push
                obstacles = [
                    (p_c, p_yaw, p_hx, p_hy, 0.52),
                    (b_xy, b_yaw, b_hx, b_hy, 0.36),
                ]
                wps = _plan_path(r_xy, p_stage, obstacles)
                wp = wps[0]
                if len(wps) > 1 and float(np.linalg.norm(r_xy - wp)) < 0.16:
                    wp = wps[1]
                to_wp = wp - r_xy
                d_wp = float(np.linalg.norm(to_wp))
                d_stage_now = float(np.linalg.norm(p_stage - r_xy))
                if d_wp < 0.08:
                    set_mode("BOX_ALIGN")
                    return _make_action([0.0, 0.0], yaw_push, None, None, "stand"), state

                dir_wp = to_wp / d_wp
                spd = 0.62 if d_stage_now > 0.70 else 0.42
                vel = _shield_panel_vel(
                    dir_wp * spd, r_xy, p_c, p_yaw, p_hx, p_hy, min_clear=0.46
                )
                if d_stage_now > 0.55 and float(np.linalg.norm(vel)) >= 0.05:
                    hdg = math.atan2(vel[1], vel[0])
                else:
                    hdg = yaw_push
                state["last_heading"] = hdg
                return _make_action(vel, hdg, None, None, "stand"), state

        if mode == "BOX_ALIGN":
            state["last_heading"] = yaw_push
            if back < 0.32 or back > 1.00 or abs(lat) > 0.22:
                set_mode("BOX_NAV")
                return _make_action([0.0, 0.0], yaw_push, None, None, "stand"), state
            if abs(yaw_err) > 0.24:
                return _make_action([0.0, 0.0], yaw_push, None, None, "stand"), state

            # Check for precision squat push when close to final goal
            if (
                aiming_final_goal
                and box_dist <= 0.22
                and 0.35 <= back <= 0.56
                and abs(lat) <= 0.14
                and d_panel >= 0.45
                and t >= state["squat_push_cooldown"]
            ):
                if r_spd < 0.07 and abs(r_yr) < 0.25:
                    state["push_x"] = 0.15
                    set_mode("BOX_SQUAT_PUSH")
                    return (
                        _make_action(
                            [0.0, 0.0], yaw_push, None, None, "squat", squat_height=0.57
                        ),
                        state,
                    )
                return _make_action([0.0, 0.0], yaw_push, None, None, "stand"), state

            set_mode("BOX_PUSH")
            mode = "BOX_PUSH"

        if mode == "BOX_PUSH":
            state["last_heading"] = yaw_push
            if back < 0.22 or abs(lat) > 0.25 or back > 1.20:
                set_mode("BOX_NAV")
                return _make_action([0.0, 0.0], yaw_push, None, None, "stand"), state
            if d_panel < 0.44 and float(np.dot(u_push, n_panel)) < -0.15:
                set_mode("BOX_NAV")
                return _make_action([0.0, 0.0], yaw_push, None, None, "stand"), state

            # Predictive braking near final goal
            v_rob = float(np.dot(r_vel, u_push))
            v_box = float(np.dot(b_vel, u_push))
            if aiming_final_goal and box_dist <= 0.16 and (t - state["mode_t"] >= 0.20):
                gap = max(0.0, back - (r_box + 0.22))
                carry = max(0.0, 0.28 * v_rob - gap)
                contact_likely = (v_box > 0.06) or (back < r_box + 0.30 and v_rob > 0.20)
                if contact_likely and (box_dist - carry <= 0.045):
                    set_mode("BOX_SETTLE")
                    return _make_action([0.0, 0.0], yaw_push, None, None, "stand"), state

            # Steer straight behind box with lateral centering
            v_dir = 0.42 * u_push - 1.8 * lat * u_perp
            v_nrm = float(np.linalg.norm(v_dir))
            if v_nrm > 1e-6:
                v_dir = v_dir / v_nrm
            else:
                v_dir = u_push
            if box_dist > 0.65 and abs(lat) < 0.10 and back < 0.58:
                spd = 0.48
            else:
                spd = 0.41
            vel = _shield_panel_vel(
                v_dir * spd, r_xy, p_c, p_yaw, p_hx, p_hy, min_clear=0.45
            )
            return _make_action(vel, yaw_push, None, None, "stand"), state

    # ------------------------------------------------------------------
    # PHASE 2: NAVIGATE TO PANEL & PRESS BUTTON
    # ------------------------------------------------------------------
    d_n = float(np.dot(r_xy - btn_pos[:2], btn_n))
    d_lat = float(np.dot(r_xy - btn_pos[:2], btn_t))
    yaw_btn_err = _wrap_angle(yaw_btn - r_yaw)
    target_dn = float(state["btn_target_dn"])
    mode = state["mode"]

    # If button is already pressed after box is done, hold steady
    if btn["pressed"]:
        return (
            _make_action(
                [0.0, 0.0],
                yaw_btn,
                None,
                None,
                state.get("btn_posture", "stand"),
                state.get("btn_squat_h", 0.65),
            ),
            state,
        )

    if mode == "BTN_STAND_UP":
        if r_pos[2] >= 0.72:
            if state["stand_ok_t"] is None:
                state["stand_ok_t"] = t
            if t - state["stand_ok_t"] >= 0.25:
                if 0.30 <= d_n <= 0.95 and abs(d_lat) <= 0.35:
                    set_mode("BTN_APPROACH")
                else:
                    set_mode("BTN_NAV")
        else:
            state["stand_ok_t"] = None
        state["last_heading"] = r_yaw
        return _make_action([0.0, 0.0], r_yaw, None, None, "stand"), state

    if mode == "BTN_NAV":
        if r_pos[2] < 0.70:
            set_mode("BTN_STAND_UP")
            return _make_action([0.0, 0.0], r_yaw, None, None, "stand"), state

        p_stage = btn_pos[:2] + 0.80 * btn_n
        d_stage = float(np.linalg.norm(p_stage - r_xy))
        if 0.45 <= d_n <= 0.95 and abs(d_lat) <= 0.25 and d_panel >= 0.42:
            set_mode("BTN_APPROACH")
            mode = "BTN_APPROACH"
        else:
            obstacles = [
                (p_c, p_yaw, p_hx, p_hy, 0.54),
                (b_xy, b_yaw, b_hx, b_hy, 0.38),
            ]
            wps = _plan_path(r_xy, p_stage, obstacles)
            wp = wps[0]
            if len(wps) > 1 and float(np.linalg.norm(r_xy - wp)) < 0.16:
                wp = wps[1]
            to_wp = wp - r_xy
            d_wp = float(np.linalg.norm(to_wp))
            if d_wp < 0.10:
                set_mode("BTN_APPROACH")
                return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state

            dir_wp = to_wp / d_wp
            spd = 0.62 if d_stage > 0.70 else 0.42
            vel = _shield_panel_vel(
                dir_wp * spd, r_xy, p_c, p_yaw, p_hx, p_hy, min_clear=0.46
            )
            if d_stage > 0.55 and float(np.linalg.norm(vel)) >= 0.05:
                hdg = math.atan2(vel[1], vel[0])
            else:
                hdg = yaw_btn
            state["last_heading"] = hdg
            return _make_action(vel, hdg, None, None, "stand"), state

    if mode == "BTN_APPROACH":
        state["last_heading"] = yaw_btn
        if r_pos[2] < 0.70:
            set_mode("BTN_STAND_UP")
            return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state

        # Emergency back-up if too close to panel
        if d_panel < 0.34 or d_n < 0.33:
            vel = btn_n * 0.40
            return _make_action(vel, yaw_btn, None, None, "stand"), state

        # If robot wandered behind/far from panel front, go back to BTN_NAV
        if d_n < 0.25 or d_n > 1.35 or abs(d_lat) > 0.75:
            set_mode("BTN_NAV")
            return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state

        # Turn to face the panel before stepping close
        if abs(yaw_btn_err) > 0.35 and d_n < 0.75:
            return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state

        v_n = float(np.dot(r_vel, btn_n))
        v_t = float(np.dot(r_vel, btn_t))
        pred_dn = d_n + 0.25 * v_n
        pred_lat = d_lat + 0.25 * v_t

        in_zone = (
            abs(pred_dn - target_dn) <= 0.045
            and abs(pred_lat) <= 0.16
            and d_panel >= 0.34
        )
        # Fallback if spending too long fine-tuning while already in a pressable zone
        if (
            t - state["mode_t"] > 3.0
            and 0.34 <= d_n <= target_dn + 0.06
            and abs(d_lat) <= 0.22
            and d_panel >= 0.34
        ):
            in_zone = True

        if in_zone:
            set_mode("BTN_SETTLE")
            return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state

        err_n = d_n - target_dn
        err_lat = d_lat
        # If very close laterally/normally, prioritize lateral when further back
        v_dir = -err_n * btn_n - 1.2 * err_lat * btn_t
        v_nrm = float(np.linalg.norm(v_dir))
        if v_nrm < 1e-6:
            set_mode("BTN_SETTLE")
            return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state
        vel = (v_dir / v_nrm) * 0.40
        return _make_action(vel, yaw_btn, None, None, "stand"), state

    if mode == "BTN_SETTLE":
        state["last_heading"] = yaw_btn
        if d_panel < 0.33 or d_n < 0.33:
            set_mode("BTN_APPROACH")
            return _make_action(btn_n * 0.40, yaw_btn, None, None, "stand"), state

        settled = (
            t - state["mode_t"] >= 0.30
            and r_spd < 0.06
            and abs(r_yr) < 0.18
            and abs(yaw_btn_err) < 0.18
        ) or (t - state["mode_t"] >= 1.2 and r_spd < 0.08)

        if settled:
            btn_p = _world_to_pelvis(btn_pos, r_pos, r_yaw)
            if (
                btn_p[0] < 0.33
                or btn_p[0] > target_dn + 0.065
                or abs(btn_p[1]) > 0.25
            ):
                set_mode("BTN_APPROACH")
                return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state

            # Pick best hand and posture for button height
            state["press_hand"] = "left" if btn_p[1] >= 0.0 else "right"
            bz = float(btn_pos[2])
            if bz >= 0.70:
                state["btn_posture"] = "stand"
                state["btn_squat_h"] = 0.65
            elif bz >= 0.46:
                state["btn_posture"] = "squat"
                state["btn_squat_h"] = _clamp(bz - 0.02, 0.57, 0.72)
            else:
                state["btn_posture"] = "kneel"
                state["btn_squat_h"] = 0.57
            set_mode("BTN_POSTURE")
            mode = "BTN_POSTURE"
        else:
            return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state

    if mode == "BTN_POSTURE":
        state["last_heading"] = yaw_btn
        posture = state["btn_posture"]
        sq_h = state["btn_squat_h"]
        if d_panel < 0.32:
            set_mode("BTN_STAND_UP")
            return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state

        ready = False
        if posture == "stand":
            ready = True
        elif posture == "squat":
            if abs(r_pos[2] - sq_h) < 0.045 or (t - state["mode_t"] >= 1.0):
                ready = True
        else:  # kneel
            if r_pos[2] < 0.54 or (t - state["mode_t"] >= 1.4):
                ready = True

        if ready:
            state["press_offset"] = 0.14
            state["hand_int"] = np.zeros(3, dtype=float)
            set_mode("BTN_PRE_ALIGN")
            mode = "BTN_PRE_ALIGN"
        else:
            return _make_action([0.0, 0.0], yaw_btn, None, None, posture, sq_h), state

    if mode in ("BTN_PRE_ALIGN", "BTN_PRESS"):
        state["last_heading"] = yaw_btn
        posture = state["btn_posture"]
        sq_h = state["btn_squat_h"]
        side = state["press_hand"]
        hand_w = np.array(robot[f"{side}_hand"]["world"], dtype=float)

        if d_panel < 0.31:
            set_mode("BTN_STAND_UP")
            return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state

        diff = hand_w - btn_pos
        lat_err = abs(float(np.dot(diff[:2], btn_t)))
        z_err = abs(float(diff[2]))
        cur_off = float(np.dot(diff[:2], btn_n))

        if mode == "BTN_PRE_ALIGN":
            target_w = btn_pos + 0.14 * btn_n3
            err_w = target_w - hand_w
            err_p = _rot_world_to_pelvis_vec(err_w, r_yaw)
            state["hand_int"] = np.clip(state["hand_int"] + 0.25 * err_p, -0.06, 0.06)
            nom_p = _world_to_pelvis(target_w, r_pos, r_yaw)
            cmd_p = _clamp_hand(nom_p + state["hand_int"] + 0.30 * err_p, side)

            aligned = (lat_err < 0.020 and z_err < 0.020 and cur_off > 0.07) or (
                t - state["mode_t"] >= 1.5 and lat_err < 0.035 and z_err < 0.035
            )
            if aligned:
                state["press_offset"] = min(0.14, max(0.08, cur_off))
                set_mode("BTN_PRESS")
            elif t - state["mode_t"] >= 2.4:
                # Re-approach if hand couldn't align
                set_mode("BTN_STAND_UP")
                return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state
        else:
            # BTN_PRESS: advance smoothly into the button while holding y, z dead-center
            if (lat_err > 0.045 or z_err > 0.045) and cur_off < 0.08:
                # Hand drifted off-center near panel -> retract and re-align
                state["press_offset"] = 0.14
                set_mode("BTN_PRE_ALIGN")
                target_w = btn_pos + 0.14 * btn_n3
                nom_p = _world_to_pelvis(target_w, r_pos, r_yaw)
                cmd_p = _clamp_hand(nom_p, side)
            else:
                state["press_offset"] = max(-0.08, state["press_offset"] - 0.012)
                target_w = btn_pos + state["press_offset"] * btn_n3
                err_w = target_w - hand_w
                err_p = _rot_world_to_pelvis_vec(err_w, r_yaw)
                hi = state["hand_int"]
                hi[0] = _clamp(hi[0] + 0.15 * err_p[0], -0.04, 0.05)
                hi[1] = _clamp(hi[1] + 0.25 * err_p[1], -0.06, 0.06)
                hi[2] = _clamp(hi[2] + 0.25 * err_p[2], -0.06, 0.06)
                state["hand_int"] = hi
                nom_p = _world_to_pelvis(target_w, r_pos, r_yaw)
                raw_cmd = nom_p + hi + np.array([0.20 * err_p[0], 0.30 * err_p[1], 0.30 * err_p[2]])
                cmd_p = _clamp_hand(raw_cmd, side)

                # If we maxed out reach without pressing, step slightly closer and retry
                if state["press_offset"] <= -0.075 or cmd_p[0] >= 0.398:
                    if state["press_end_t"] is None:
                        state["press_end_t"] = t
                    if t - state["press_end_t"] >= 0.9:
                        state["btn_target_dn"] = max(0.34, state["btn_target_dn"] - 0.035)
                        set_mode("BTN_STAND_UP")
                        return _make_action([0.0, 0.0], yaw_btn, None, None, "stand"), state

        lh = cmd_p if side == "left" else None
        rh = cmd_p if side == "right" else None
        return _make_action([0.0, 0.0], yaw_btn, lh, rh, posture, sq_h), state

    return _make_action([0.0, 0.0], r_yaw, None, None, "stand"), state
