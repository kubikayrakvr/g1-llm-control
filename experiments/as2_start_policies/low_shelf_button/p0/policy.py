import math
import numpy as np


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _seg_intersects_aabb(p0, p1, ax, ay):
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    t0, t1 = 0.0, 1.0
    for p, d, lim in ((p0[0], dx, ax), (p0[1], dy, ay)):
        if abs(d) < 1e-12:
            if abs(p) < lim:
                continue
            return False
        tmin = (-lim - p) / d
        tmax = (lim - p) / d
        if tmin > tmax:
            tmin, tmax = tmax, tmin
        t0 = max(t0, tmin)
        t1 = min(t1, tmax)
        if t0 >= t1:
            return False
    return True


def _plan_waypoints(q_robot, q_stage, hx, hy, margin=0.55):
    ax = hx + margin
    ay = hy + margin
    pre_wps = []

    if abs(q_robot[0]) < ax and abs(q_robot[1]) < ay:
        dists = [
            (ax - q_robot[0], np.array([ax + 0.08, q_robot[1]])),
            (ax + q_robot[0], np.array([-ax - 0.08, q_robot[1]])),
            (ay - q_robot[1], np.array([q_robot[0], ay + 0.08])),
            (ay + q_robot[1], np.array([q_robot[0], -ay - 0.08])),
        ]
        _, q_start = min(dists, key=lambda item: item[0])
        pre_wps.append(q_start)
    else:
        q_start = q_robot

    if not _seg_intersects_aabb(q_start, q_stage, ax, ay):
        return pre_wps + [q_stage]

    cx = ax + 0.12
    cy = ay + 0.12
    nodes = [
        q_start,
        np.array([cx, cy]),
        np.array([cx, -cy]),
        np.array([-cx, cy]),
        np.array([-cx, -cy]),
        q_stage,
    ]
    n = len(nodes)
    dist_arr = [float("inf")] * n
    prev = [-1] * n
    used = [False] * n
    dist_arr[0] = 0.0

    for _ in range(n):
        u = -1
        best = float("inf")
        for i in range(n):
            if not used[i] and dist_arr[i] < best:
                best = dist_arr[i]
                u = i
        if u < 0 or u == n - 1:
            break
        used[u] = True
        for v in range(n):
            if used[v]:
                continue
            if not _seg_intersects_aabb(nodes[u], nodes[v], ax, ay):
                w = float(np.linalg.norm(nodes[v] - nodes[u]))
                if dist_arr[u] + w < dist_arr[v]:
                    dist_arr[v] = dist_arr[u] + w
                    prev[v] = u

    if prev[n - 1] == -1:
        return pre_wps + [q_stage]

    path = []
    cur = n - 1
    while cur > 0:
        path.append(nodes[cur])
        cur = prev[cur]
    path.reverse()
    return pre_wps + path


def _world_to_pelvis_yaw(vec_world, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array([
        vec_world[0] * c + vec_world[1] * s,
        -vec_world[0] * s + vec_world[1] * c,
        vec_world[2],
    ], dtype=float)


def _clamp_hand(cmd, is_left):
    x = float(np.clip(cmd[0], 0.15, 0.40))
    if is_left:
        y = float(np.clip(cmd[1], -0.05, 0.35))
    else:
        y = float(np.clip(cmd[1], -0.35, 0.05))
    z = float(np.clip(cmd[2], -0.15, 0.28))
    return [x, y, z]


def policy(obs, state):
    t = float(obs["t"])
    robot = obs["robot"]
    pos = np.array(robot["pos"], dtype=float)
    robot_xy = pos[:2]
    pz = float(pos[2])
    yaw = float(robot["yaw"])
    lin_vel = np.array(robot["lin_vel"], dtype=float)
    speed = float(np.linalg.norm(lin_vel))
    yaw_rate = float(robot["yaw_rate"])

    btn = obs["button"]
    btn_pos = np.array(btn["pos"], dtype=float)
    btn_xy = btn_pos[:2]
    btn_z = float(btn_pos[2])
    n_raw = np.array(btn["normal"][:2], dtype=float)
    n_norm = float(np.linalg.norm(n_raw))
    N = n_raw / n_norm if n_norm > 1e-6 else np.array([1.0, 0.0])
    N3 = np.array([N[0], N[1], 0.0], dtype=float)

    # Robot heading to face the button: forward = -N, left = (Ny, -Nx)
    target_yaw = math.atan2(-N[1], -N[0])
    L_axis = np.array([N[1], -N[0]], dtype=float)
    yaw_err = _wrap_angle(target_yaw - yaw)

    panel = obs["panel"]
    panel_center = np.array(panel["center"][:2], dtype=float)
    panel_yaw = float(panel["yaw"])
    hx, hy, _ = [float(v) for v in panel["half_size"]]
    ux = np.array([math.cos(panel_yaw), math.sin(panel_yaw)], dtype=float)
    uy = np.array([-math.sin(panel_yaw), math.cos(panel_yaw)], dtype=float)

    def world_to_panel(p_xy):
        d = p_xy - panel_center
        return np.array([float(np.dot(d, ux)), float(np.dot(d, uy))], dtype=float)

    def panel_to_world(q_xy):
        return panel_center + q_xy[0] * ux + q_xy[1] * uy

    def panel_vec_to_world(v_xy):
        return v_xy[0] * ux + v_xy[1] * uy

    extent_n = hx * abs(float(np.dot(N, ux))) + hy * abs(float(np.dot(N, uy)))
    proj_panel_front = float(np.dot(panel_center, N)) + extent_n
    proj_btn = float(np.dot(btn_xy, N))
    d_panel_offset = max(0.0, proj_btn - proj_panel_front)
    d_panel = float(np.dot(robot_xy, N)) - proj_panel_front
    d_btn = float(np.dot(robot_xy, N)) - proj_btn
    y_btn_pelvis = float(np.dot(btn_xy - robot_xy, L_axis))

    if not state:
        force_kneel = btn_z < 0.45
        d_init = 0.40 if force_kneel else 0.37
        d_stage = 0.85
        p_stage = btn_xy + N * d_stage
        q_robot = world_to_panel(robot_xy)
        q_stage = world_to_panel(p_stage)

        target_init = btn_xy + N * d_init
        q_target_init = world_to_panel(target_init)
        direct_ok = (
            d_btn > 0.36
            and d_btn < 1.15
            and abs(y_btn_pelvis) < 0.45
            and not _seg_intersects_aabb(q_robot, q_target_init, hx + 0.35, hy + 0.35)
        )

        if direct_ok:
            wps_world = [p_stage]
            init_phase = "ALIGN_APPROACH"
        else:
            wps_local = _plan_waypoints(q_robot, q_stage, hx, hy, margin=0.55)
            wps_world = [panel_to_world(q) for q in wps_local]
            init_phase = "NAVIGATE"

        state.update({
            "phase": init_phase,
            "subphase": "turn",
            "phase_t": t,
            "sub_t": t,
            "waypoints": wps_world,
            "wp_idx": 0,
            "d_target": d_init,
            "y_desired": 0.0,
            "k_brake": 0.40,
            "force_kneel": force_kneel,
            "fine_pulses": 0,
            "attempts": 0,
            "move_dir": -N.copy(),
            "move_max_dur": 2.0,
            "stop_d_btn": d_btn,
            "stop_v_in": 0.0,
            "came_from_fwd": False,
            "prev_pz": pz,
            "posture": "stand",
            "squat_h": float(np.clip(btn_z - 0.10, 0.57, 0.72)),
            "active_hand": "left_hand",
            "btn_pos_init": btn_pos.copy(),
            "int_yz": np.zeros(2, dtype=float),
            "push_depth": -0.09,
            "min_hand_dist_n": 1.0,
            "last_hand_cmd": None,
        })

    def set_phase(new_phase, subphase="turn"):
        state["phase"] = new_phase
        state["subphase"] = subphase
        state["phase_t"] = t
        state["sub_t"] = t

    def set_sub(new_sub):
        state["subphase"] = new_sub
        state["sub_t"] = t

    # Default outputs
    vx, vy = 0.0, 0.0
    desired_yaw = target_yaw
    posture = state["posture"]
    squat_h = state["squat_h"]
    lh_cmd = None
    rh_cmd = None

    # Hold steady if button is already pressed
    if btn.get("pressed", False):
        if state["last_hand_cmd"] is not None:
            if state["active_hand"] == "left_hand":
                lh_cmd = state["last_hand_cmd"]
            else:
                rh_cmd = state["last_hand_cmd"]
        heading_cmd = yaw + _wrap_angle(desired_yaw - yaw)
        action = {
            "base_velocity": [0.0, 0.0],
            "heading": float(heading_cmd),
            "left_hand": lh_cmd,
            "right_hand": rh_cmd,
            "posture": posture,
        }
        if posture == "squat":
            action["squat_height"] = float(squat_h)
        state["prev_pz"] = pz
        return action, state

    phase = state["phase"]
    phase_elapsed = t - state["phase_t"]
    sub_elapsed = t - state["sub_t"]

    # Helper for closed-loop hand target in pelvis frame
    def compute_hand_cmd(W_target, hand_key, update_int=True, k_i=0.22):
        is_left = (hand_key == "left_hand")
        h_info = robot[hand_key]
        h_world = np.array(h_info["world"], dtype=float)
        h_pelvis = np.array(h_info["pelvis"], dtype=float)

        cmd_nom = _world_to_pelvis_yaw(W_target - pos, yaw)
        h_yaw = _world_to_pelvis_yaw(h_world - pos, yaw)
        err_world = W_target - h_world
        err_p = _world_to_pelvis_yaw(err_world, yaw)

        if update_int:
            state["int_yz"][0] = float(np.clip(state["int_yz"][0] + k_i * err_p[1], -0.07, 0.07))
            state["int_yz"][1] = float(np.clip(state["int_yz"][1] + k_i * err_p[2], -0.07, 0.07))

        dist_h = float(np.linalg.norm(err_world))
        frame_diff = np.clip(h_pelvis - h_yaw, -0.06, 0.06) if dist_h < 0.18 else np.zeros(3)

        cmd = cmd_nom + frame_diff
        cmd[1] += state["int_yz"][0] + 0.20 * float(np.clip(err_p[1], -0.05, 0.05))
        cmd[2] += state["int_yz"][1] + 0.20 * float(np.clip(err_p[2], -0.05, 0.05))
        return _clamp_hand(cmd, is_left), h_world

    # -------------------- STATE MACHINE --------------------
    if phase == "NAVIGATE":
        posture = "stand"
        state["posture"] = "stand"
        wps = state["waypoints"]
        idx = state["wp_idx"]

        # Advance intermediate waypoints cleanly
        while idx < len(wps) - 1 and float(np.linalg.norm(wps[idx] - robot_xy)) < 0.30:
            idx += 1
        state["wp_idx"] = idx

        wp = wps[idx]
        to_wp = wp - robot_xy
        dist_wp = float(np.linalg.norm(to_wp))

        # Check transition to ALIGN_APPROACH
        if idx == len(wps) - 1 and (
            dist_wp < 0.28 or (d_btn > 0.50 and d_btn < 1.05 and abs(y_btn_pelvis) < 0.35)
        ):
            set_phase("ALIGN_APPROACH", "turn")
            vx, vy = 0.0, 0.0
        else:
            v_dir = to_wp / max(dist_wp, 1e-6)

            # Safety repulsion from panel box
            q_rob = world_to_panel(robot_xy)
            q_clamped = np.array([
                float(np.clip(q_rob[0], -hx, hx)),
                float(np.clip(q_rob[1], -hy, hy)),
            ])
            diff_box = q_rob - q_clamped
            dist_box = float(np.linalg.norm(diff_box))
            if dist_box < 0.50:
                if dist_box > 1e-6:
                    out_w = panel_vec_to_world(diff_box / dist_box)
                else:
                    out_w = N.copy()
                if dist_box < 0.40:
                    v_dir = out_w
                else:
                    dot_out = float(np.dot(v_dir, out_w))
                    if dot_out < 0.25:
                        v_dir = v_dir + (0.25 - dot_out) * out_w
                        v_dir = v_dir / max(float(np.linalg.norm(v_dir)), 1e-6)

            # Remaining distance along path
            rem_dist = dist_wp
            for k in range(idx, len(wps) - 1):
                rem_dist += float(np.linalg.norm(wps[k + 1] - wps[k]))

            walk_spd = 0.65 if rem_dist > 0.85 else 0.48
            vx, vy = float(v_dir[0] * walk_spd), float(v_dir[1] * walk_spd)

            if rem_dist > 1.25:
                desired_yaw = math.atan2(v_dir[1], v_dir[0])
            else:
                desired_yaw = target_yaw

    elif phase == "ALIGN_APPROACH":
        posture = "stand"
        state["posture"] = "stand"
        desired_yaw = target_yaw

        d_target = state["d_target"]
        y_desired = state["y_desired"]
        target_xy = btn_xy + N * d_target - L_axis * y_desired
        sub = state["subphase"]

        if sub == "turn":
            vx, vy = 0.0, 0.0
            if (abs(yaw_err) < 0.12 and abs(yaw_rate) < 0.18 and speed < 0.08) or sub_elapsed > 4.5:
                set_sub("settle")

        elif sub == "move":
            # Emergency back-up if too close to panel
            if d_panel < 0.27 or d_btn < d_target - 0.055:
                pred_d_out = d_btn + float(np.dot(lin_vel, N)) * 0.30
                if pred_d_out >= d_target + 0.01:
                    vx, vy = 0.0, 0.0
                    state["came_from_fwd"] = False
                    set_sub("settle")
                else:
                    vx, vy = float(N[0] * 0.42), float(N[1] * 0.42)
            else:
                err_vec = target_xy - robot_xy
                dist_err = float(np.linalg.norm(err_vec))
                # Continuously refine move direction when far from target
                if dist_err > 0.22:
                    move_dir = err_vec / max(dist_err, 1e-6)
                    state["move_dir"] = move_dir
                else:
                    move_dir = state["move_dir"]

                k_brake = state["k_brake"]
                pred_xy = robot_xy + lin_vel * k_brake
                pred_d_btn = float(np.dot(pred_xy - btn_xy, N))
                rem_along = float(np.dot(target_xy - pred_xy, move_dir))
                moving_in = float(np.dot(move_dir, -N)) > 0.25

                should_stop = (
                    (moving_in and pred_d_btn <= d_target)
                    or rem_along <= 0.0
                    or sub_elapsed >= state["move_max_dur"]
                )
                if should_stop:
                    vx, vy = 0.0, 0.0
                    state["stop_d_btn"] = d_btn
                    state["stop_v_in"] = float(-np.dot(lin_vel, N))
                    state["came_from_fwd"] = moving_in
                    set_sub("settle")
                else:
                    spd = 0.48 if dist_err > 0.35 else 0.42
                    vx, vy = float(move_dir[0] * spd), float(move_dir[1] * spd)

        else:  # settle
            vx, vy = 0.0, 0.0
            settled = (speed < 0.04 and abs(yaw_rate) < 0.15 and sub_elapsed >= 0.35) or sub_elapsed >= 1.2
            if settled:
                # Adapt braking time constant from measured stopping drift
                if state["came_from_fwd"] and state["stop_v_in"] > 0.15:
                    actual_drift = state["stop_d_btn"] - d_btn
                    k_meas = actual_drift / state["stop_v_in"]
                    if 0.05 <= k_meas <= 0.90:
                        state["k_brake"] = float(np.clip(0.5 * state["k_brake"] + 0.5 * k_meas, 0.15, 0.65))
                state["came_from_fwd"] = False

                lat_err = abs(y_btn_pelvis - y_desired)
                d_ok = (d_btn >= d_target - 0.045) and (d_btn <= d_target + 0.045) and (d_panel >= 0.28)
                lat_ok = lat_err <= 0.13
                yaw_ok = abs(yaw_err) <= 0.14
                fallback_ok = (
                    state["fine_pulses"] >= 5
                    and d_panel >= 0.28
                    and d_btn <= 0.46
                    and lat_err <= 0.22
                    and abs(yaw_err) <= 0.20
                )

                if (d_ok and lat_ok and yaw_ok) or fallback_ok:
                    set_phase("LOWER_BODY")
                elif not yaw_ok:
                    set_sub("turn")
                else:
                    err_vec = target_xy - robot_xy
                    dist_err = float(np.linalg.norm(err_vec))
                    if dist_err < 0.25:
                        state["fine_pulses"] += 1
                    state["move_dir"] = err_vec / max(dist_err, 1e-6)
                    if dist_err < 0.10:
                        state["move_max_dur"] = 0.22
                    elif dist_err < 0.25:
                        state["move_max_dur"] = 0.45
                    else:
                        state["move_max_dur"] = 3.0
                    set_sub("move")

    elif phase == "LOWER_BODY":
        vx, vy = 0.0, 0.0
        desired_yaw = target_yaw
        if btn_z < 0.45 or state["force_kneel"]:
            posture = "kneel"
            target_pz = 0.49
        else:
            posture = "squat"
            squat_h = float(np.clip(btn_z - 0.10, 0.57, 0.72))
            state["squat_h"] = squat_h
            target_pz = squat_h
        state["posture"] = posture

        pz_vel = abs(pz - state["prev_pz"])
        settled = (
            phase_elapsed >= 0.7
            and abs(pz - target_pz) < 0.04
            and speed < 0.05
            and pz_vel < 0.006
        ) or phase_elapsed >= 2.5

        if settled:
            if posture == "squat" and (btn_z - pz) < -0.135:
                state["force_kneel"] = True
                state["min_hand_dist_n"] = 0.0
                set_phase("STAND_UP")
            else:
                state["active_hand"] = "left_hand" if y_btn_pelvis >= 0.0 else "right_hand"
                state["btn_pos_init"] = btn_pos.copy()
                state["int_yz"] = np.zeros(2, dtype=float)
                state["push_depth"] = -0.09
                state["min_hand_dist_n"] = 1.0
                state["last_hand_cmd"] = None
                set_phase("PRE_ALIGN")

    elif phase == "PRE_ALIGN":
        vx, vy = 0.0, 0.0
        desired_yaw = target_yaw
        posture = state["posture"]
        squat_h = state["squat_h"]
        h_key = state["active_hand"]

        W_pre = state["btn_pos_init"] + N3 * 0.10
        h_cmd, h_world = compute_hand_cmd(W_pre, h_key, update_int=True, k_i=0.22)
        if h_key == "left_hand":
            lh_cmd = h_cmd
        else:
            rh_cmd = h_cmd
        state["last_hand_cmd"] = h_cmd

        lat_err = abs(float(np.dot(h_world[:2] - state["btn_pos_init"][:2], L_axis)))
        z_err = abs(float(h_world[2] - state["btn_pos_init"][2]))
        if (lat_err < 0.035 and z_err < 0.035 and phase_elapsed >= 0.4) or phase_elapsed >= 1.5:
            state["push_depth"] = -0.09
            state["min_hand_dist_n"] = 1.0
            set_phase("PUSH")

    elif phase == "PUSH":
        vx, vy = 0.0, 0.0
        desired_yaw = target_yaw
        posture = state["posture"]
        squat_h = state["squat_h"]
        h_key = state["active_hand"]

        state["push_depth"] = min(0.08, state["push_depth"] + 0.02)
        z_off = 0.0
        lat_off = 0.0
        if phase_elapsed >= 1.6:
            if state["min_hand_dist_n"] > 0.085:
                set_phase("RETRACT")
            elif phase_elapsed < 2.0:
                z_off = 0.025
            elif phase_elapsed < 2.4:
                z_off = -0.025
            elif phase_elapsed < 2.75:
                lat_off = 0.025
            elif phase_elapsed < 3.1:
                lat_off = -0.025
            else:
                set_phase("RETRACT")

        if state["phase"] == "PUSH":
            W_push = (
                state["btn_pos_init"]
                - N3 * state["push_depth"]
                + np.array([L_axis[0] * lat_off, L_axis[1] * lat_off, z_off], dtype=float)
            )
            do_int = state["push_depth"] < 0.0
            h_cmd, h_world = compute_hand_cmd(W_push, h_key, update_int=do_int, k_i=0.12)
            if h_key == "left_hand":
                lh_cmd = h_cmd
            else:
                rh_cmd = h_cmd
            state["last_hand_cmd"] = h_cmd

            hand_dist_n = float(np.dot(h_world[:2] - state["btn_pos_init"][:2], N))
            if hand_dist_n < state["min_hand_dist_n"]:
                state["min_hand_dist_n"] = hand_dist_n

    elif phase == "RETRACT":
        vx, vy = 0.0, 0.0
        desired_yaw = target_yaw
        posture = state["posture"]
        squat_h = state["squat_h"]
        h_key = state["active_hand"]

        if phase_elapsed < 0.35 and state["last_hand_cmd"] is not None:
            pulled = list(state["last_hand_cmd"])
            pulled[0] = 0.17
            if h_key == "left_hand":
                lh_cmd = pulled
            else:
                rh_cmd = pulled
        else:
            lh_cmd = None
            rh_cmd = None
            state["last_hand_cmd"] = None

        if phase_elapsed >= 0.75:
            set_phase("STAND_UP")

    elif phase == "STAND_UP":
        vx, vy = 0.0, 0.0
        desired_yaw = target_yaw
        posture = "stand"
        state["posture"] = "stand"
        lh_cmd = None
        rh_cmd = None

        if (pz > 0.73 and speed < 0.06 and phase_elapsed >= 0.7) or phase_elapsed >= 2.5:
            state["attempts"] += 1
            min_d_panel = 0.33 if state["force_kneel"] else 0.28
            min_d_btn = max(0.24, min_d_panel - d_panel_offset)
            step_in = float(np.clip(state["min_hand_dist_n"], 0.04, 0.07)) if state["min_hand_dist_n"] > 0.02 else 0.04
            new_d = max(min_d_btn, state["d_target"] - step_in)

            if new_d >= state["d_target"] - 0.005:
                # Already at closest safe distance: align shoulder directly with button
                state["y_desired"] = 0.14 if (state["attempts"] % 2 == 1) else -0.14
            state["d_target"] = new_d
            state["fine_pulses"] = 0
            set_phase("ALIGN_APPROACH", "settle")

    heading_cmd = yaw + _wrap_angle(desired_yaw - yaw)
    action = {
        "base_velocity": [float(vx), float(vy)],
        "heading": float(heading_cmd),
        "left_hand": lh_cmd,
        "right_hand": rh_cmd,
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = float(squat_h)

    state["prev_pz"] = pz
    return action, state
