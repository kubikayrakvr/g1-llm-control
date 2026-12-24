import math


def _wrap_angle(a):
    return ((a + math.pi) % (2.0 * math.pi)) - math.pi


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _clamp_hand(pt, is_left):
    x = _clamp(pt[0], 0.15, 0.40)
    y = _clamp(pt[1], -0.05, 0.35) if is_left else _clamp(pt[1], -0.35, 0.05)
    z = _clamp(pt[2], -0.15, 0.28)
    return [float(x), float(y), float(z)]


def _make_vel(vx, vy, speed):
    norm = math.hypot(vx, vy)
    if norm < 1e-6 or speed < 0.05:
        return [0.0, 0.0]
    s = _clamp(speed, 0.40, 0.80)
    return [float(vx / norm * s), float(vy / norm * s)]


def _seg_point_dist(p1x, p1y, p2x, p2y, cx, cy):
    dx, dy = p2x - p1x, p2y - p1y
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(cx - p1x, cy - p1y)
    t = _clamp(((cx - p1x) * dx + (cy - p1y) * dy) / l2, 0.0, 1.0)
    px, py = p1x + t * dx, p1y + t * dy
    return math.hypot(cx - px, cy - py)


def _box_extent_along(half_size, box_yaw, ux, uy, tipped=False):
    hx, hy, hz = half_size
    if tipped:
        return max(hx, hy, hz) * 0.85
    cb, sb = math.cos(box_yaw), math.sin(box_yaw)
    return hx * abs(cb * ux + sb * uy) + hy * abs(-sb * ux + cb * uy)


def policy(obs, state):
    t = float(obs["t"])
    rx, ry, rz = obs["robot"]["pos"]
    ryaw = float(obs["robot"]["yaw"])
    rvx, rvy = obs["robot"]["lin_vel"]
    ryaw_rate = float(obs["robot"]["yaw_rate"])
    rspeed = math.hypot(rvx, rvy)

    bx, by, bz = obs["box"]["center"]
    byaw = float(obs["box"]["yaw"])
    bhx, bhy, bhz = obs["box"]["half_size"]
    bvx, bvy = obs["box"]["lin_vel"]
    bspeed = math.hypot(bvx, bvy)

    gx, gy = obs["goal"]["pos"]

    dx_bg, dy_bg = gx - bx, gy - by
    d_goal = math.hypot(dx_bg, dy_bg)
    if d_goal > 1e-6:
        ux, uy = dx_bg / d_goal, dy_bg / d_goal
    else:
        ux, uy = math.cos(ryaw), math.sin(ryaw)
    nx, ny = -uy, ux
    u_yaw = math.atan2(uy, ux)
    heading_err = _wrap_angle(u_yaw - ryaw)

    tipped = (bhz > max(bhx, bhy) + 0.05) and (bz < bhz - 0.08)
    box_ext_u = _box_extent_along((bhx, bhy, bhz), byaw, ux, uy, tipped)

    rel_x, rel_y = rx - bx, ry - by
    dist_rb = math.hypot(rel_x, rel_y)
    along = rel_x * ux + rel_y * uy
    lat = rel_x * nx + rel_y * ny
    gap = -along - box_ext_u

    vel_u = rvx * ux + rvy * uy
    vel_n = rvx * nx + rvy * ny
    bvel_u = bvx * ux + bvy * uy

    hands_up_l = [0.16, 0.24, 0.18]
    hands_up_r = [0.16, -0.24, 0.18]

    def set_mode(new_mode):
        state["mode"] = new_mode
        state["mode_t"] = t
        if new_mode == "PUSH":
            state["push_best_d"] = d_goal
            state["push_best_t"] = t
        elif new_mode == "SQUAT_PREP":
            state["squat_heading"] = ryaw
            state["crouch_posture"] = "kneel" if tipped else "squat"
        elif new_mode == "SQUAT_PUSH":
            state["hand_x"] = 0.15
            state["hand_x_max_t"] = None
        elif new_mode == "STAND_UP":
            state["stand_cmd_t"] = None

    if not state:
        state["mode"] = "INIT"
        state["mode_t"] = t
        state["orbit_sign"] = 0
        state["posture"] = "stand"
        state["crouch_posture"] = "squat"
        state["squat_heading"] = ryaw
        state["hand_x"] = 0.15
        state["hand_x_max_t"] = None
        state["squat_fails"] = 0
        state["last_squat_gap"] = None
        state["push_best_d"] = d_goal
        state["push_best_t"] = t
        state["stand_cmd_t"] = None
        state["hold_lh"] = list(hands_up_l)
        state["hold_rh"] = list(hands_up_r)
        state["hold_heading"] = ryaw

        if d_goal <= 0.090:
            set_mode("HOLD")
        elif along > -(box_ext_u + 0.15):
            state["orbit_sign"] = 1 if lat >= 0.0 else -1
            set_mode("ORBIT")
        else:
            set_mode("ALIGN")

    if d_goal > 0.30:
        state["squat_fails"] = 0
        state["last_squat_gap"] = None

    # Default action values
    base_vel = [0.0, 0.0]
    heading = u_yaw
    lh = list(hands_up_l)
    rh = list(hands_up_r)
    posture = state.get("posture", "stand")

    mode = state["mode"]
    dt_mode = t - state["mode_t"]

    # Global quick-win check while standing and nearly settled
    if mode not in ("HOLD", "SQUAT_PREP", "SQUAT_PUSH", "STAND_UP") and posture == "stand":
        if d_goal <= 0.090 and bspeed < 0.04 and rspeed < 0.10:
            state["hold_lh"] = list(hands_up_l)
            state["hold_rh"] = list(hands_up_r)
            state["hold_heading"] = ryaw
            set_mode("HOLD")
            mode = "HOLD"
            dt_mode = 0.0

    # --- State Machine ---
    if mode == "HOLD":
        base_vel = [0.0, 0.0]
        heading = state["hold_heading"]
        lh = list(state["hold_lh"])
        rh = list(state["hold_rh"])
        if d_goal > 0.096:
            if posture != "stand":
                set_mode("STAND_UP")
            else:
                set_mode("SETTLE")

    elif mode == "ORBIT":
        posture = "stand"
        r_orbit = 0.88 if tipped else 0.78
        if state["orbit_sign"] == 0:
            state["orbit_sign"] = 1 if lat >= 0.0 else -1

        stage_x = bx - (box_ext_u + 0.55) * ux
        stage_y = by - (box_ext_u + 0.55) * uy
        clear_dist = _seg_point_dist(rx, ry, stage_x, stage_y, bx, by)

        if along <= -(box_ext_u + 0.32) and (clear_dist >= 0.62 or abs(lat) < 0.35):
            state["orbit_sign"] = 0
            set_mode("ALIGN")
            base_vel = [0.0, 0.0]
            heading = u_yaw
        else:
            inv_d = 1.0 / max(dist_rb, 1e-6)
            erx, ery = rel_x * inv_d, rel_y * inv_d
            if state["orbit_sign"] > 0:
                etx, ety = -ery, erx
            else:
                etx, ety = ery, -erx

            rad_err = r_orbit - dist_rb
            if dist_rb < 0.55:
                rad_coeff = _clamp(4.0 * rad_err, -1.0, 3.0)
            else:
                rad_coeff = _clamp(2.5 * rad_err, -1.2, 2.0)

            vx = etx + rad_coeff * erx
            vy = ety + rad_coeff * ery
            spd = 0.65 if dist_rb > 1.25 else 0.52
            base_vel = _make_vel(vx, vy, spd)
            heading = math.atan2(base_vel[1], base_vel[0]) if dist_rb > 1.3 else u_yaw

    elif mode == "ALIGN":
        posture = "stand"
        want_squat = (d_goal <= 0.22) and (state["squat_fails"] < 2) and (dt_mode < 6.5)

        if want_squat:
            gap_target = 0.25
            if state["last_squat_gap"] is not None:
                gap_target = _clamp(state["last_squat_gap"] - 0.06, 0.18, 0.24)
            gap_min = 0.16
            gap_max = 0.36 if dt_mode > 4.0 else min(0.33, gap_target + 0.07)
            lat_max = 0.14 if dt_mode > 4.0 else 0.11
            hdg_max = 0.24
        else:
            gap_target = 0.50

        stage_x = bx - (box_ext_u + gap_target) * ux
        stage_y = by - (box_ext_u + gap_target) * uy
        clear_dist = _seg_point_dist(rx, ry, stage_x, stage_y, bx, by)

        if along > -(box_ext_u + 0.12) or (dist_rb > 0.72 and clear_dist < 0.58):
            state["orbit_sign"] = 1 if lat >= 0.0 else -1
            set_mode("ORBIT")
            base_vel = [0.0, 0.0]
            heading = u_yaw
        elif not want_squat:
            # Align for walking push
            if (0.22 <= gap <= 0.72) and (abs(lat) < 0.10) and (abs(heading_err) < 0.28):
                set_mode("PUSH")
                base_vel = _make_vel(ux, uy, 0.45)
                heading = u_yaw
            else:
                tx, ty = stage_x - rx, stage_y - ry
                dist_s = math.hypot(tx, ty)
                if dist_s < 0.16 and abs(lat) < 0.12:
                    # Wait to finish turning in place
                    base_vel = [0.0, 0.0]
                    heading = u_yaw
                else:
                    spd = 0.65 if dist_s > 0.9 else (0.50 if dist_s > 0.35 else 0.42)
                    base_vel = _make_vel(tx, ty, spd)
                    heading = math.atan2(base_vel[1], base_vel[0]) if dist_s > 1.1 else u_yaw
        else:
            # Align for squat/kneel fine hand push
            in_gap = (gap_min <= gap <= gap_max)
            in_lat = (abs(lat) <= lat_max)
            gap_pred = gap - 0.18 * vel_u
            lat_pred = lat + 0.18 * vel_n
            coasting_in_gap = (
                (gap > gap_max and vel_u > 0.12 and gap_pred <= gap_max - 0.02)
                or (gap < gap_min and vel_u < -0.12 and gap_pred >= gap_min + 0.02)
            )
            coasting_in_lat = (
                (abs(lat) > lat_max)
                and (lat * vel_n < -0.01)
                and (abs(lat_pred) <= lat_max - 0.02)
            )

            if in_gap and in_lat:
                base_vel = [0.0, 0.0]
                heading = u_yaw
                if rspeed < 0.06 and abs(ryaw_rate) < 0.22 and abs(heading_err) <= hdg_max:
                    set_mode("SQUAT_PREP")
            elif (in_gap or coasting_in_gap) and (in_lat or coasting_in_lat):
                base_vel = [0.0, 0.0]
                heading = u_yaw
            else:
                tx, ty = stage_x - rx, stage_y - ry
                dist_s = math.hypot(tx, ty)
                spd = 0.60 if dist_s > 0.85 else (0.45 if dist_s > 0.30 else 0.40)
                base_vel = _make_vel(tx, ty, spd)
                heading = math.atan2(base_vel[1], base_vel[0]) if dist_s > 1.0 else u_yaw

    elif mode == "PUSH":
        posture = "stand"
        if gap >= 0.45:
            state["push_best_t"] = t
            state["push_best_d"] = min(state["push_best_d"], d_goal)
        elif d_goal < state["push_best_d"] - 0.025:
            state["push_best_d"] = d_goal
            state["push_best_t"] = t

        fallback_push = (state["squat_fails"] >= 2)
        stop_d = 0.105 if fallback_push else 0.17
        pred_d = d_goal - 0.12 * max(0.0, bvel_u)

        if d_goal <= stop_d or pred_d <= (stop_d - 0.015):
            base_vel = [0.0, 0.0]
            heading = u_yaw
            state["squat_fails"] = 0
            set_mode("SETTLE")
        elif along > -(box_ext_u + 0.05):
            base_vel = [0.0, 0.0]
            heading = u_yaw
            if along > -0.15:
                state["orbit_sign"] = 1 if lat >= 0.0 else -1
                set_mode("ORBIT")
            else:
                set_mode("BACKUP")
        elif abs(lat) > 0.17:
            base_vel = [0.0, 0.0]
            heading = u_yaw
            if gap < 0.32:
                set_mode("BACKUP")
            else:
                set_mode("ALIGN")
        elif abs(heading_err) > 0.55:
            base_vel = [0.0, 0.0]
            heading = u_yaw
            set_mode("ALIGN")
        elif (t - state["push_best_t"]) > 2.5 and gap < 0.45:
            base_vel = [0.0, 0.0]
            heading = u_yaw
            set_mode("BACKUP")
        else:
            lat_corr = _clamp(-3.5 * lat, -0.65, 0.65)
            vx = ux + lat_corr * nx
            vy = uy + lat_corr * ny
            if fallback_push:
                spd = 0.40
            elif d_goal > 0.90:
                spd = 0.50
            elif d_goal > 0.40:
                spd = 0.43
            else:
                spd = 0.40
            base_vel = _make_vel(vx, vy, spd)
            heading = u_yaw

    elif mode == "BACKUP":
        posture = "stand"
        if gap >= 0.48 or dt_mode > 1.5:
            base_vel = [0.0, 0.0]
            heading = u_yaw
            if along > -(box_ext_u + 0.15):
                state["orbit_sign"] = 1 if lat >= 0.0 else -1
                set_mode("ORBIT")
            else:
                set_mode("ALIGN")
        else:
            if dist_rb > 1e-5:
                vx = -ux + 0.35 * (rel_x / dist_rb)
                vy = -uy + 0.35 * (rel_y / dist_rb)
            else:
                vx, vy = -ux, -uy
            base_vel = _make_vel(vx, vy, 0.42)
            heading = u_yaw

    elif mode == "SETTLE":
        posture = "stand"
        base_vel = [0.0, 0.0]
        heading = u_yaw if d_goal > 0.09 else ryaw
        settled = (dt_mode >= 0.3 and rspeed < 0.06 and bspeed < 0.04) or (dt_mode >= 0.9)
        if settled:
            if d_goal <= 0.092:
                state["hold_lh"] = list(hands_up_l)
                state["hold_rh"] = list(hands_up_r)
                state["hold_heading"] = ryaw
                set_mode("HOLD")
            elif along > -(box_ext_u + 0.12):
                state["orbit_sign"] = 1 if lat >= 0.0 else -1
                set_mode("ORBIT")
            elif (
                d_goal <= 0.25
                and state["squat_fails"] < 2
                and (0.16 <= gap <= 0.35)
                and abs(lat) <= 0.11
                and abs(heading_err) <= 0.24
            ):
                set_mode("SQUAT_PREP")
            else:
                set_mode("ALIGN")

    elif mode == "SQUAT_PREP":
        base_vel = [0.0, 0.0]
        heading = state["squat_heading"]
        posture = state["crouch_posture"]
        # Drop hands wide of the box so fingers never snag the top edge
        lh = [0.15, 0.32, -0.15]
        rh = [0.15, -0.32, -0.15]
        target_z = 0.52 if posture == "kneel" else 0.60
        if (dt_mode >= 0.4 and rz <= target_z) or dt_mode >= 1.1:
            set_mode("SQUAT_PUSH")

    elif mode == "SQUAT_PUSH":
        base_vel = [0.0, 0.0]
        heading = state["squat_heading"]
        posture = state["crouch_posture"]

        cy, sy = math.cos(ryaw), math.sin(ryaw)
        bx_p = cy * (bx - rx) + sy * (by - ry)
        by_p = -sy * (bx - rx) + cy * (by - ry)
        gx_p = cy * (gx - rx) + sy * (gy - ry)
        x_rem = gx_p - bx_p

        box_ext_xp = _box_extent_along((bhx, bhy, bhz), byaw, cy, sy, tipped)
        box_face_x = bx_p - box_ext_xp

        y_center = _clamp(by_p, -0.08, 0.08)
        lh_y = _clamp(y_center + 0.11, -0.05, 0.35)
        rh_y = _clamp(y_center - 0.11, -0.35, 0.05)

        if d_goal <= 0.045 or (d_goal <= 0.086 and x_rem <= 0.015):
            ret_x = max(0.15, state["hand_x"] - 0.06)
            lh = [ret_x, lh_y, -0.15]
            rh = [ret_x, rh_y, -0.15]
            state["hold_lh"] = list(lh)
            state["hold_rh"] = list(rh)
            state["hold_heading"] = heading
            set_mode("HOLD")
        elif dt_mode < 0.3:
            # Move hands inward behind the box before advancing
            state["hand_x"] = 0.15
            lh = [0.15, lh_y, -0.15]
            rh = [0.15, rh_y, -0.15]
        else:
            if x_rem < -0.03 and d_goal > 0.092:
                state["squat_fails"] += 1
                state["last_squat_gap"] = gap
                set_mode("STAND_UP")
                lh = [0.15, 0.32, -0.15]
                rh = [0.15, -0.32, -0.15]
            else:
                hx_cur = state["hand_x"]
                if hx_cur < box_face_x - 0.08:
                    step = 0.035
                elif d_goal > 0.10:
                    step = 0.016
                else:
                    step = 0.010
                hx_next = min(0.40, hx_cur + step)
                state["hand_x"] = hx_next
                lh = [hx_next, lh_y, -0.15]
                rh = [hx_next, rh_y, -0.15]

                if hx_next >= 0.399:
                    if state["hand_x_max_t"] is None:
                        state["hand_x_max_t"] = t
                    if (t - state["hand_x_max_t"]) >= 0.65:
                        if d_goal <= 0.092:
                            ret_x = max(0.15, hx_next - 0.06)
                            state["hold_lh"] = [ret_x, lh_y, -0.15]
                            state["hold_rh"] = [ret_x, rh_y, -0.15]
                            state["hold_heading"] = heading
                            set_mode("HOLD")
                        else:
                            state["squat_fails"] += 1
                            state["last_squat_gap"] = gap
                            set_mode("STAND_UP")
                elif dt_mode > 4.5:
                    state["squat_fails"] += 1
                    state["last_squat_gap"] = gap
                    set_mode("STAND_UP")

    elif mode == "STAND_UP":
        base_vel = [0.0, 0.0]
        heading = state["squat_heading"]
        if dt_mode < 0.35:
            # Pull hands back and wide before standing up
            posture = state["crouch_posture"]
            lh = [0.15, 0.32, -0.15]
            rh = [0.15, -0.32, -0.15]
        else:
            posture = "stand"
            lh = list(hands_up_l)
            rh = list(hands_up_r)
            if state["stand_cmd_t"] is None:
                state["stand_cmd_t"] = t
            if ((t - state["stand_cmd_t"]) >= 0.6 and rz > 0.72) or dt_mode >= 2.0:
                set_mode("SETTLE")

    # Enforce safety invariants
    if posture != "stand":
        base_vel = [0.0, 0.0]
    state["posture"] = posture

    action = {
        "base_velocity": [float(base_vel[0]), float(base_vel[1])],
        "heading": float(_wrap_angle(heading)),
        "left_hand": _clamp_hand(lh, True),
        "right_hand": _clamp_hand(rh, False),
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = 0.57

    return action, state
