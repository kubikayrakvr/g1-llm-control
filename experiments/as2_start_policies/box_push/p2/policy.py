import math
import numpy as np


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _norm2(x, y):
    return math.hypot(x, y)


def _box_extent_along(box_yaw, hx, hy, ux, uy):
    c = math.cos(box_yaw)
    s = math.sin(box_yaw)
    # Local axes ax = (c, s), ay = (-s, c)
    return hx * abs(c * ux + s * uy) + hy * abs(-s * ux + c * uy)


def _ray_box_s(box_yaw, hx, hy, ux, uy, y_lat):
    """Return max s = -dot(p, u) on box surface at lateral offset y_lat along n = (-uy, ux)."""
    nx, ny = -uy, ux
    c = math.cos(box_yaw)
    s = math.sin(box_yaw)
    axes = ((c, s, hx), (-s, c, hy))
    s_lo = -1e9
    s_hi = 1e9
    for ax, ay, h in axes:
        a = -(ux * ax + uy * ay)
        b = y_lat * (nx * ax + ny * ay)
        if abs(a) < 1e-9:
            if abs(b) > h:
                return None
        else:
            t1 = (-h - b) / a
            t2 = (h - b) / a
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > s_lo:
                s_lo = t1
            if t2 < s_hi:
                s_hi = t2
    if s_lo <= s_hi:
        return s_hi
    return None


def _compute_stand_s(box_yaw, hx, hy, box_z, ux, uy, offset):
    if box_z < 0.28:
        # Box is lying on its side; kneel-push from safe distance
        return _clamp(0.47 + offset, 0.36, 0.58)
    r_u = _box_extent_along(box_yaw, hx, hy, ux, uy)
    s_l = _ray_box_s(box_yaw, hx, hy, ux, uy, 0.09)
    s_r = _ray_box_s(box_yaw, hx, hy, ux, uy, -0.09)
    hits = [v for v in (s_l, s_r) if v is not None]
    s_contact = max(hits) if hits else (0.85 * r_u)
    base_s = max(r_u + 0.17, s_contact + 0.22)
    return _clamp(base_s + offset, r_u + 0.12, r_u + 0.34)


def _clamp_hand(pt, is_left):
    if pt is None:
        return None
    x = float(_clamp(pt[0], 0.15, 0.40))
    if is_left:
        y = float(_clamp(pt[1], -0.05, 0.35))
    else:
        y = float(_clamp(pt[1], -0.35, 0.05))
    z = float(_clamp(pt[2], -0.15, 0.28))
    return [x, y, z]


def policy(obs, state):
    t = float(obs["t"])
    rob = obs["robot"]
    rx, ry, rz = float(rob["pos"][0]), float(rob["pos"][1]), float(rob["pos"][2])
    ryaw = float(rob["yaw"])
    rvx, rvy = float(rob["lin_vel"][0]), float(rob["lin_vel"][1])
    rspeed = _norm2(rvx, rvy)
    lh_pelvis = rob["left_hand"]["pelvis"]
    rh_pelvis = rob["right_hand"]["pelvis"]

    box = obs["box"]
    bx, by, bz = float(box["center"][0]), float(box["center"][1]), float(box["center"][2])
    byaw = float(box["yaw"])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    bvx, bvy = float(box["lin_vel"][0]), float(box["lin_vel"][1])
    bspeed = _norm2(bvx, bvy)

    gx, gy = float(obs["goal"]["pos"][0]), float(obs["goal"]["pos"][1])

    if not state:
        state["phase"] = "APPROACH"
        state["phase_t0"] = t
        state["cmd_heading"] = ryaw
        state["orbit_sign"] = 0
        state["orbiting"] = False
        state["force_squat_push"] = False
        state["fine_mode"] = False
        state["s_stand_offset"] = 0.0
        state["walk_push_tilt_count"] = 0
        state["last_tilt_t"] = -10.0
        state["wp_best_dist"] = 1e9
        state["wp_best_t"] = t
        state["fine_posture"] = "squat"
        state["push_x_cmd"] = 0.15
        state["push_max_t0"] = None
        state["push_start_box"] = (bx, by)
        state["push_u"] = (1.0, 0.0)
        state["push_heading"] = ryaw
        state["hold_posture"] = "stand"
        state["rise_stand_t0"] = None
        state["prev_posture"] = "stand"
        state["pulse_counter"] = 0
        state["near_target_t0"] = None

    def set_phase(new_phase):
        state["phase"] = new_phase
        state["phase_t0"] = t
        if new_phase != "APPROACH":
            state["orbiting"] = False
            state["near_target_t0"] = None
            state["pulse_counter"] = 0

    # Box-to-goal geometry
    dgx, dgy = gx - bx, gy - by
    dist_goal = _norm2(dgx, dgy)
    if dist_goal > 1e-5:
        ux, uy = dgx / dist_goal, dgy / dist_goal
    else:
        ux, uy = math.cos(ryaw), math.sin(ryaw)
    nx, ny = -uy, ux

    # Predicted box stopping position (friction decel ~ 4 m/s^2 -> d_stop = v^2 / 8)
    b_stop_scale = bspeed / 8.0 if bspeed > 1e-4 else 0.0
    bx_stop = bx + bvx * b_stop_scale
    by_stop = by + bvy * b_stop_scale
    dist_goal_stop = _norm2(gx - bx_stop, gy - by_stop)

    # Robot position in box-push frame: s behind box, e_lat left of push line
    dx_rb, dy_rb = rx - bx, ry - by
    r_rb = _norm2(dx_rb, dy_rb)
    s = -(dx_rb * ux + dy_rb * uy)
    e_lat = dx_rb * nx + dy_rb * ny

    # Box rear extent along push direction
    r_u = 0.30 if bz < 0.28 else _box_extent_along(byaw, hx, hy, ux, uy)
    push_yaw = math.atan2(uy, ux)
    heading_err = _wrap_angle(push_yaw - ryaw)

    # Fine vs coarse mode hysteresis
    if state["force_squat_push"] or dist_goal <= 0.42:
        state["fine_mode"] = True
    elif dist_goal > 0.65:
        state["fine_mode"] = False
    use_fine = state["fine_mode"]

    # Default action outputs
    vx_cmd, vy_cmd = 0.0, 0.0
    target_yaw = push_yaw
    l_hand = [0.15, 0.28, 0.16]
    r_hand = [0.15, -0.28, 0.16]
    posture = "stand"
    squat_height = 0.57

    phase = state["phase"]
    dt_phase = t - state["phase_t0"]

    # Global immediate goal check (if not already in HOLD or rising)
    if phase in ("APPROACH", "WALK_PUSH", "TILT_PAUSE") and dist_goal_stop < 0.082 and dist_goal < 0.095:
        state["hold_posture"] = "stand"
        set_phase("HOLD")
        phase = "HOLD"
        dt_phase = 0.0

    # --- STATE MACHINE ---
    if phase == "HOLD":
        posture = state["hold_posture"]
        vx_cmd, vy_cmd = 0.0, 0.0
        target_yaw = state["cmd_heading"]
        if posture == "stand":
            l_hand = [0.15, 0.28, 0.18]
            r_hand = [0.15, -0.28, 0.18]
        else:
            l_hand = [0.15, 0.12, -0.15]
            r_hand = [0.15, -0.12, -0.15]

        # Only exit HOLD if box clearly settled outside goal tolerance
        if dist_goal > 0.092 and bspeed < 0.04:
            if posture != "stand":
                state["rise_stand_t0"] = None
                set_phase("FINE_RISE")
            else:
                set_phase("APPROACH")

    elif phase == "TILT_PAUSE":
        posture = "stand"
        vx_cmd, vy_cmd = 0.0, 0.0
        l_hand = [0.15, 0.29, 0.18]
        r_hand = [0.15, -0.29, 0.18]
        target_yaw = push_yaw
        if dt_phase >= 0.45 and (bz < 0.365 or dt_phase >= 1.0):
            set_phase("APPROACH")

    elif phase == "APPROACH":
        posture = "stand"
        if use_fine:
            s_target = _compute_stand_s(byaw, hx, hy, bz, ux, uy, state["s_stand_offset"])
        else:
            s_target = r_u + 0.38

        # Staging point in world frame
        tx = bx - s_target * ux
        ty = by - s_target * uy
        ex, ey = tx - rx, ty - ry
        dist_target = _norm2(ex, ey)

        # Hands: natural when far, high & wide when near box
        if r_rb > 0.85:
            l_hand, r_hand = None, None
        else:
            l_hand = [0.15, 0.29, 0.18]
            r_hand = [0.15, -0.29, 0.18]

        # Check if we are ready to push
        if use_fine:
            if dist_target < 0.28:
                if state["near_target_t0"] is None:
                    state["near_target_t0"] = t
            else:
                state["near_target_t0"] = None
                state["pulse_counter"] = 0

            near_dt = 0.0 if state["near_target_t0"] is None else (t - state["near_target_t0"])
            lat_tol = 0.085 if near_dt < 2.2 else 0.115
            s_lo_tol = 0.09 if near_dt < 2.2 else 0.115
            s_hi_tol = 0.10 if near_dt < 2.2 else 0.135

            ready = (
                abs(e_lat) < lat_tol
                and (s_target - s_lo_tol) <= s <= (s_target + s_hi_tol)
                and s >= r_u + 0.08
                and abs(heading_err) < 0.22
            )
            if ready:
                vx_cmd, vy_cmd = 0.0, 0.0
                target_yaw = push_yaw
                set_phase("FINE_SETTLE")
        else:
            ready = (
                abs(e_lat) < 0.10
                and (r_u + 0.18) <= s <= (r_u + 0.60)
                and abs(heading_err) < 0.28
            )
            if ready:
                state["wp_best_dist"] = dist_goal
                state["wp_best_t"] = t
                set_phase("WALK_PUSH")

        if state["phase"] == "APPROACH":
            # Check whether the box blocks the straight path to (tx, ty)
            w2 = ex * ex + ey * ey
            if w2 > 1e-6:
                t_cl = _clamp(((bx - rx) * ex + (by - ry) * ey) / w2, 0.0, 1.0)
            else:
                t_cl = 0.0
            clx = rx + t_cl * ex
            cly = ry + t_cl * ey
            d_clear = _norm2(clx - bx, cly - by)

            r_block = r_u + 0.28
            interior_blocked = (0.02 < t_cl < 0.98) and (d_clear < r_block)
            if (s < r_u + 0.05) or interior_blocked:
                state["orbiting"] = True
            elif (s > r_u + 0.22) and (not interior_blocked) and (d_clear >= r_block or t_cl <= 0.02 or t_cl >= 0.98):
                state["orbiting"] = False

            if state["orbiting"]:
                ang_r = math.atan2(dy_rb, dx_rb)
                ang_t = math.atan2(-uy, -ux)
                ang_diff = _wrap_angle(ang_t - ang_r)
                if state["orbit_sign"] == 0:
                    state["orbit_sign"] = 1 if ang_diff >= 0.0 else -1
                elif abs(ang_diff) < 2.2:
                    state["orbit_sign"] = 1 if ang_diff >= 0.0 else -1

                sign = state["orbit_sign"]
                r_safe = max(r_rb, 1e-4)
                rad_x, rad_y = dx_rb / r_safe, dy_rb / r_safe
                tang_x, tang_y = -sign * rad_y, sign * rad_x
                r_orbit = max(0.76, r_u + 0.48)
                v_rad = _clamp(1.6 * (r_orbit - r_rb), -0.35, 0.55)
                v_tang = 0.62 if r_rb > r_u + 0.30 else 0.35
                vx_cmd = v_tang * tang_x + v_rad * rad_x
                vy_cmd = v_tang * tang_y + v_rad * rad_y
                spd = _norm2(vx_cmd, vy_cmd)
                if spd > 1e-5:
                    des_spd = _clamp(spd, 0.45, 0.68)
                    vx_cmd = vx_cmd * (des_spd / spd)
                    vy_cmd = vy_cmd * (des_spd / spd)
                if dist_target > 1.0:
                    target_yaw = math.atan2(vy_cmd, vx_cmd)
                else:
                    target_yaw = push_yaw
            else:
                # Direct approach to staging point with velocity-aware braking
                px_pred = rx + 0.22 * rvx
                py_pred = ry + 0.22 * rvy
                s_pred = -((px_pred - bx) * ux + (py_pred - by) * uy)
                lat_pred = (px_pred - bx) * nx + (py_pred - by) * ny

                in_inner = (
                    abs(s_pred - s_target) < 0.06
                    and abs(lat_pred) < 0.055
                    and s_pred >= r_u + 0.08
                )
                in_pos_box = (
                    abs(s - s_target) < 0.075
                    and abs(e_lat) < 0.07
                    and s >= r_u + 0.08
                )

                if in_pos_box or (use_fine and in_inner):
                    # Just turn in place to align heading
                    vx_cmd, vy_cmd = 0.0, 0.0
                    target_yaw = push_yaw
                elif use_fine and dist_target < 0.20:
                    # Short pulse-and-settle to avoid 0.4 m/s oscillation
                    state["pulse_counter"] = (state["pulse_counter"] + 1) % 4
                    if state["pulse_counter"] in (1, 2):
                        vx_cmd = 0.40 * (ex / max(dist_target, 1e-5))
                        vy_cmd = 0.40 * (ey / max(dist_target, 1e-5))
                    else:
                        vx_cmd, vy_cmd = 0.0, 0.0
                    target_yaw = push_yaw
                else:
                    v_des = _clamp(0.42 + 0.35 * dist_target, 0.42, 0.72 if dist_target > 0.8 else 0.50)
                    vx_cmd = v_des * (ex / max(dist_target, 1e-5))
                    vy_cmd = v_des * (ey / max(dist_target, 1e-5))
                    if dist_target > 1.1:
                        target_yaw = math.atan2(vy_cmd, vx_cmd)
                    else:
                        target_yaw = push_yaw

    elif phase == "WALK_PUSH":
        posture = "stand"
        l_hand = [0.15, 0.29, 0.18]
        r_hand = [0.15, -0.29, 0.18]
        target_yaw = push_yaw

        # Track progress
        if dist_goal < state["wp_best_dist"] - 0.06:
            state["wp_best_dist"] = dist_goal
            state["wp_best_t"] = t

        # Check tilt
        if bz > 0.368:
            if t - state["last_tilt_t"] > 1.0:
                state["walk_push_tilt_count"] += 1
                state["last_tilt_t"] = t
            vx_cmd, vy_cmd = 0.0, 0.0
            if state["walk_push_tilt_count"] >= 2:
                state["force_squat_push"] = True
                state["fine_mode"] = True
                set_phase("TILT_PAUSE")
            else:
                set_phase("TILT_PAUSE")
        elif dist_goal_stop <= 0.40:
            # Close to goal: stop walking and transition to precise squat-push
            vx_cmd, vy_cmd = 0.0, 0.0
            state["fine_mode"] = True
            set_phase("APPROACH")
        elif (t - state["wp_best_t"]) > 4.2:
            # Stalled during walk-push: fall back to squat-push
            vx_cmd, vy_cmd = 0.0, 0.0
            state["force_squat_push"] = True
            state["fine_mode"] = True
            set_phase("APPROACH")
        elif (
            abs(e_lat) > 0.18
            or s < r_u + 0.05
            or s > r_u + 1.15
            or abs(heading_err) > 0.50
        ):
            # Lost alignment behind box: re-align
            vx_cmd, vy_cmd = 0.0, 0.0
            set_phase("APPROACH")
        else:
            # Gentle forward walking push with lateral centering
            v_fwd = 0.50 if s > r_u + 0.42 else 0.43
            v_lat = _clamp(-2.2 * e_lat, -0.32, 0.32)
            vx_cmd = v_fwd * ux + v_lat * nx
            vy_cmd = v_fwd * uy + v_lat * ny
            spd = _norm2(vx_cmd, vy_cmd)
            max_spd = 0.54 if s > r_u + 0.42 else 0.46
            if spd > 1e-5:
                des_spd = _clamp(spd, 0.42, max_spd)
                vx_cmd *= des_spd / spd
                vy_cmd *= des_spd / spd

    elif phase == "FINE_SETTLE":
        posture = "stand"
        vx_cmd, vy_cmd = 0.0, 0.0
        target_yaw = push_yaw
        l_hand = [0.15, 0.24, 0.05]
        r_hand = [0.15, -0.24, 0.05]

        if dist_goal_stop < 0.082 and dist_goal < 0.095:
            state["hold_posture"] = "stand"
            set_phase("HOLD")
        elif dt_phase >= 0.20 and (rspeed < 0.08 or dt_phase >= 0.90):
            s_target = _compute_stand_s(byaw, hx, hy, bz, ux, uy, state["s_stand_offset"])
            if abs(e_lat) > 0.14 or s > s_target + 0.16 or s < r_u + 0.06:
                set_phase("APPROACH")
            else:
                state["push_heading"] = ryaw
                state["push_start_box"] = (bx, by)
                state["push_u"] = (ux, uy)
                state["push_x_cmd"] = 0.15
                state["push_max_t0"] = None
                state["fine_posture"] = "kneel" if bz < 0.28 else "squat"
                set_phase("FINE_LOWER")

    elif phase == "FINE_LOWER":
        posture = state["fine_posture"]
        vx_cmd, vy_cmd = 0.0, 0.0
        target_yaw = state["push_heading"]

        # Center hands laterally on the box in pelvis frame
        c_y, s_y = math.cos(ryaw), math.sin(ryaw)
        by_pel = -(bx - rx) * s_y + (by - ry) * c_y
        yc = _clamp(by_pel, -0.14, 0.14)
        l_hand = [0.15, yc + 0.09, -0.15]
        r_hand = [0.15, yc - 0.09, -0.15]

        lowered = (rz < 0.615) if posture == "squat" else (rz < 0.535)
        timeout = 1.4 if posture == "squat" else 1.8
        if lowered or dt_phase >= timeout:
            state["push_start_box"] = (bx, by)
            state["push_x_cmd"] = 0.15
            state["push_max_t0"] = None
            set_phase("FINE_PUSH")

    elif phase == "FINE_PUSH":
        posture = state["fine_posture"]
        vx_cmd, vy_cmd = 0.0, 0.0
        target_yaw = state["push_heading"]

        # Box in pelvis frame
        c_y, s_y = math.cos(ryaw), math.sin(ryaw)
        by_pel = -(bx - rx) * s_y + (by - ry) * c_y
        yc = _clamp(by_pel, -0.14, 0.14)

        pux, puy = state["push_u"]
        proj_rem = (gx - bx_stop) * pux + (gy - by_stop) * puy

        # Check if box reached goal or passed perpendicular line of goal
        if dist_goal_stop < 0.062 or (dist_goal < 0.085 and proj_rem <= 0.015):
            l_hand = [0.15, yc + 0.11, -0.15]
            r_hand = [0.15, yc - 0.11, -0.15]
            state["hold_posture"] = posture
            set_phase("HOLD")
        elif proj_rem < -0.015:
            # Passed goal plane; retract and re-align
            l_hand = [0.15, yc + 0.12, -0.15]
            r_hand = [0.15, yc - 0.12, -0.15]
            state["rise_stand_t0"] = None
            set_phase("FINE_RISE")
        else:
            avg_hx = 0.5 * (float(lh_pelvis[0]) + float(rh_pelvis[0]))
            if posture == "squat" and bz > 0.368:
                # Slight tilt detected: pause/back off slightly
                state["push_x_cmd"] = max(0.15, state["push_x_cmd"] - 0.01)
            else:
                dx = 0.025 if dist_goal < 0.16 else 0.040
                next_x = state["push_x_cmd"] + dx
                # Keep commanded x reasonably close to actual hand x to avoid force spikes
                next_x = min(next_x, avg_hx + 0.085, 0.40)
                state["push_x_cmd"] = max(0.15, next_x)

            x_cmd = state["push_x_cmd"]
            l_hand = [x_cmd, yc + 0.09, -0.15]
            r_hand = [x_cmd, yc - 0.09, -0.15]

            if x_cmd >= 0.398:
                if state["push_max_t0"] is None:
                    state["push_max_t0"] = t
                if (t - state["push_max_t0"]) >= 0.35 or avg_hx >= 0.365:
                    sx0, sy0 = state["push_start_box"]
                    moved = _norm2(bx - sx0, by - sy0)
                    if moved < 0.025:
                        state["s_stand_offset"] = _clamp(state["s_stand_offset"] - 0.04, -0.10, 0.06)
                    state["rise_stand_t0"] = None
                    set_phase("FINE_RISE")
            elif dt_phase >= 2.6:
                state["rise_stand_t0"] = None
                set_phase("FINE_RISE")

    elif phase == "FINE_RISE":
        vx_cmd, vy_cmd = 0.0, 0.0
        target_yaw = state["push_heading"]

        if dist_goal_stop < 0.082 and dist_goal < 0.092 and dt_phase < 0.25:
            state["hold_posture"] = state["fine_posture"]
            posture = state["fine_posture"]
            l_hand = [0.15, 0.14, -0.15]
            r_hand = [0.15, -0.14, -0.15]
            set_phase("HOLD")
        elif dt_phase < 0.20:
            # First retract hands clear of box face before rising
            posture = state["fine_posture"]
            l_hand = [0.15, 0.18, -0.15]
            r_hand = [0.15, -0.18, -0.15]
        else:
            posture = "stand"
            l_hand = [0.15, 0.29, 0.16]
            r_hand = [0.15, -0.29, 0.16]
            if state["rise_stand_t0"] is None:
                state["rise_stand_t0"] = t
            rise_dt = t - state["rise_stand_t0"]
            if (rz > 0.725 and rise_dt >= 0.30) or rise_dt >= 1.80:
                if dist_goal < 0.085 and bspeed < 0.05:
                    state["hold_posture"] = "stand"
                    set_phase("HOLD")
                else:
                    set_phase("APPROACH")

    # --- HARD SAFETY INVARIANTS ---
    # 1. Only change posture away from stand when standing still
    if posture != "stand" and state["prev_posture"] == "stand" and rspeed > 0.10:
        posture = "stand"
        vx_cmd, vy_cmd = 0.0, 0.0

    # 2. Never walk while not standing or while still rising from squat/kneel
    if posture != "stand" or rz < 0.69:
        vx_cmd, vy_cmd = 0.0, 0.0

    # 3. Respect base_velocity speed bounds ([0] or [0.40, 0.78])
    spd_cmd = _norm2(vx_cmd, vy_cmd)
    if spd_cmd < 0.05:
        base_vel = [0.0, 0.0]
    else:
        clamped_spd = _clamp(spd_cmd, 0.40, 0.78)
        base_vel = [float(vx_cmd * (clamped_spd / spd_cmd)), float(vy_cmd * (clamped_spd / spd_cmd))]

    # 4. Smoothly slew commanded heading at <= 0.098 rad per 0.1 s step
    h_err = _wrap_angle(target_yaw - state["cmd_heading"])
    state["cmd_heading"] = float(state["cmd_heading"] + _clamp(h_err, -0.098, 0.098))
    state["prev_posture"] = posture

    action = {
        "base_velocity": base_vel,
        "heading": state["cmd_heading"],
        "left_hand": _clamp_hand(l_hand, True),
        "right_hand": _clamp_hand(r_hand, False),
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = float(_clamp(squat_height, 0.57, 0.72))

    return action, state
