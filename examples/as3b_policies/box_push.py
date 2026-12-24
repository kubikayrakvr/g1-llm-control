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
    bvel_u = bvx * ux + bvy * uy

    # Predictive stopping position accounting for walker deceleration coast
    coast_d = min(0.45, 0.42 * max(0.0, rspeed - 0.04))
    if rspeed > 1e-4:
        rx_stop = rx + (rvx / rspeed) * coast_d
        ry_stop = ry + (rvy / rspeed) * coast_d
    else:
        rx_stop, ry_stop = rx, ry
    rel_stop_x, rel_stop_y = rx_stop - bx, ry_stop - by
    along_stop = rel_stop_x * ux + rel_stop_y * uy
    lat_stop = rel_stop_x * nx + rel_stop_y * ny
    gap_stop = -along_stop - box_ext_u

    # Outer staging point used consistently for obstacle-clearance / orbit checks
    outer_gap = 0.65 if tipped else 0.58
    outer_x = bx - (box_ext_u + outer_gap) * ux
    outer_y = by - (box_ext_u + outer_gap) * uy
    clear_dist_outer = _seg_point_dist(rx, ry, outer_x, outer_y, bx, by)

    hands_up_l = [0.16, 0.24, 0.18]
    hands_up_r = [0.16, -0.24, 0.18]

    def need_orbit_basic():
        return (along > -(box_ext_u - 0.02)) or (
            along > -(box_ext_u + 0.15) and abs(lat) > 0.24
        )

    def squat_gap_bounds(relaxed=False):
        # Compensate for rotated corners sticking out ahead of the side faces
        # and for backward pelvis shift (~0.12 m) when squatting
        corner_comp = _clamp(0.6 * (box_ext_u - 0.20), 0.0, 0.05) if not tipped else 0.0
        base_target = 0.16 - corner_comp
        last_g = state.get("last_squat_gap")
        if last_g is not None:
            g_target = _clamp(last_g - 0.05, 0.08, base_target)
        else:
            g_target = base_target
        g_min = max(0.075, min(0.10 - 0.3 * corner_comp, g_target - 0.02))
        g_max = g_target + (0.09 if relaxed else 0.06)
        if last_g is not None:
            g_max = min(g_max, max(g_target + 0.04, last_g - 0.015))
        return g_target, g_min, g_max

    def set_mode(new_mode):
        state["mode"] = new_mode
        state["mode_t"] = t
        if new_mode == "PUSH":
            state["push_best_d"] = d_goal
            state["push_best_t"] = t
            state["push_start_d"] = d_goal
            state["push_start_box"] = (bx, by)
            state["push_nudge"] = d_goal <= 0.26
        elif new_mode == "SQUAT_PREP":
            state["squat_heading"] = u_yaw
            state["squat_entry_gap"] = gap
            state["crouch_posture"] = "kneel" if tipped else "squat"
        elif new_mode == "SQUAT_PUSH":
            state["hand_x"] = 0.15
            state["hand_x_max_t"] = None
            state["squat_start_d"] = d_goal
            state["last_lh_y"] = 0.11
            state["last_rh_y"] = -0.11
        elif new_mode == "STAND_UP":
            state["stand_cmd_t"] = None

    if not state:
        state["mode"] = "INIT"
        state["mode_t"] = t
        state["orbit_sign"] = 0
        state["posture"] = "stand"
        state["crouch_posture"] = "squat"
        state["squat_heading"] = ryaw
        state["squat_entry_gap"] = gap
        state["hand_x"] = 0.15
        state["hand_x_max_t"] = None
        state["squat_start_d"] = d_goal
        state["squat_fails"] = 0
        state["last_squat_gap"] = None
        state["last_squat_uyaw"] = None
        state["last_lh_y"] = 0.11
        state["last_rh_y"] = -0.11
        state["push_best_d"] = d_goal
        state["push_best_t"] = t
        state["push_start_d"] = d_goal
        state["push_start_box"] = (bx, by)
        state["push_nudge"] = False
        state["stand_cmd_t"] = None
        state["hold_lh"] = list(hands_up_l)
        state["hold_rh"] = list(hands_up_r)
        state["hold_heading"] = ryaw

        if d_goal <= 0.090:
            set_mode("HOLD")
        elif need_orbit_basic():
            state["orbit_sign"] = 1 if lat >= 0.0 else -1
            set_mode("ORBIT")
        else:
            set_mode("ALIGN")

    if d_goal > 0.30 or (
        state["last_squat_uyaw"] is not None
        and abs(_wrap_angle(u_yaw - state["last_squat_uyaw"])) > 0.60
    ):
        state["squat_fails"] = 0
        state["last_squat_gap"] = None
        state["last_squat_uyaw"] = None

    # Default action values
    base_vel = [0.0, 0.0]
    heading = u_yaw
    lh = list(hands_up_l)
    rh = list(hands_up_r)
    posture = state.get("posture", "stand")

    mode = state["mode"]
    dt_mode = t - state["mode_t"]

    # Global quick-win check while standing
    if mode not in ("HOLD", "SQUAT_PREP", "SQUAT_PUSH", "STAND_UP") and posture == "stand":
        if d_goal <= 0.090 and bspeed < 0.04:
            if rspeed < 0.10:
                state["hold_lh"] = list(hands_up_l)
                state["hold_rh"] = list(hands_up_r)
                state["hold_heading"] = ryaw
                set_mode("HOLD")
                mode = "HOLD"
                dt_mode = 0.0
            elif mode != "SETTLE":
                set_mode("SETTLE")
                mode = "SETTLE"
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

        if along <= -(box_ext_u + 0.35) and (clear_dist_outer >= 0.62 or abs(lat) < 0.35):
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
                rad_coeff = _clamp(4.5 * rad_err, -1.0, 3.5)
            else:
                rad_coeff = _clamp(2.5 * rad_err, -1.4, 2.0)

            vx = etx + rad_coeff * erx
            vy = ety + rad_coeff * ery
            spd = 0.56 if dist_rb > 1.25 else 0.46
            base_vel = _make_vel(vx, vy, spd)
            vel_yaw = math.atan2(base_vel[1], base_vel[0])
            if along > -(box_ext_u + 0.10) or abs(lat) > 0.48:
                heading = vel_yaw
            else:
                heading = u_yaw

    elif mode == "ALIGN":
        posture = "stand"
        want_squat = (
            (d_goal <= 0.26)
            and (state["squat_fails"] < 2)
            and (dt_mode < 8.5)
        )

        if want_squat:
            gap_target, gap_min, gap_max = squat_gap_bounds(relaxed=(dt_mode > 4.5))
            lat_max = 0.13 if dt_mode > 4.5 else 0.10
            hdg_max = 0.22 if dt_mode > 4.5 else 0.16
            # Pull staging point further behind box while laterally offset so we never clip a corner
            gap_stage = gap_target + _clamp(1.2 * (abs(lat) - 0.14), 0.0, 0.35)
        else:
            gap_stage = 0.42 if state["squat_fails"] >= 2 else 0.50

        stage_x = bx - (box_ext_u + gap_stage) * ux
        stage_y = by - (box_ext_u + gap_stage) * uy

        # Strict hysteresis against ORBIT exit (along <= -(box_ext_u + 0.35), clear >= 0.62)
        if need_orbit_basic() or (
            along > -(box_ext_u + 0.30) and dist_rb > 0.72 and clear_dist_outer < 0.52
        ):
            state["orbit_sign"] = 1 if lat >= 0.0 else -1
            set_mode("ORBIT")
            base_vel = [0.0, 0.0]
            heading = u_yaw
        elif not want_squat:
            # Align for walking push (or gentle walking nudge fallback)
            if (
                (0.05 <= gap <= 0.75)
                and (abs(lat) < 0.10)
                and (abs(lat_stop) < 0.14)
                and (abs(heading_err) < 0.26)
            ):
                set_mode("PUSH")
                base_vel = _make_vel(ux, uy, 0.40 if d_goal <= 0.26 else 0.42)
                heading = u_yaw
            else:
                tx, ty = stage_x - rx, stage_y - ry
                dist_s = math.hypot(tx, ty)
                if dist_s < 0.18 and abs(lat) < 0.12:
                    base_vel = [0.0, 0.0]
                    heading = u_yaw
                else:
                    spd = 0.62 if dist_s > 0.95 else (0.48 if dist_s > 0.35 else 0.40)
                    base_vel = _make_vel(tx, ty, spd)
                    heading = (
                        math.atan2(base_vel[1], base_vel[0]) if dist_s > 1.0 else u_yaw
                    )
        else:
            # Align for squat/kneel fine hand push
            in_gap = gap_min <= gap <= gap_max
            in_lat = abs(lat) <= lat_max
            stop_in_gap = gap_min <= gap_stop <= gap_max
            stop_in_lat = abs(lat_stop) <= lat_max

            if in_gap and in_lat:
                base_vel = [0.0, 0.0]
                heading = u_yaw
                if (
                    rspeed < 0.06
                    and abs(ryaw_rate) < 0.22
                    and abs(heading_err) <= hdg_max
                ):
                    set_mode("SQUAT_PREP")
            elif stop_in_gap and stop_in_lat:
                base_vel = [0.0, 0.0]
                heading = u_yaw
            elif gap < gap_max + 0.28 and gap_stop < gap_min and vel_u > 0.10:
                # Moving toward box fast enough to overshoot gap_min: brake now
                base_vel = [0.0, 0.0]
                heading = u_yaw
            else:
                tx, ty = stage_x - rx, stage_y - ry
                dist_s = math.hypot(tx, ty)
                spd = 0.56 if dist_s > 0.90 else (0.44 if dist_s > 0.40 else 0.40)
                base_vel = _make_vel(tx, ty, spd)
                heading = (
                    math.atan2(base_vel[1], base_vel[0]) if dist_s > 0.95 else u_yaw
                )

    elif mode == "PUSH":
        posture = "stand"
        if gap >= 0.45:
            state["push_best_t"] = t
            state["push_best_d"] = min(state["push_best_d"], d_goal)
        elif d_goal < state["push_best_d"] - 0.025:
            state["push_best_d"] = d_goal
            state["push_best_t"] = t

        push_nudge = state.get("push_nudge", False) or (state["squat_fails"] >= 2)
        bx0, by0 = state.get("push_start_box", (bx, by))
        box_moved = math.hypot(bx - bx0, by - by0)
        d_progress = state.get("push_start_d", d_goal) - d_goal

        box_slide = (max(0.0, bvel_u) ** 2) / 7.0

        if push_nudge:
            # Use actual forward velocity so we never stop at tick 0 before nudging
            robot_coast_act = min(0.32, 0.42 * max(0.0, vel_u - 0.04))
            coast_push_act = max(0.0, robot_coast_act - max(0.0, gap - 0.10))
            extra_box_act = max(box_slide, coast_push_act) + 0.40 * min(
                box_slide, coast_push_act
            )
            pred_d_act = d_goal - extra_box_act
            should_stop = (
                d_goal <= 0.092
                or ((box_moved >= 0.02 or bvel_u > 0.06) and pred_d_act <= 0.075)
                or (vel_u > 0.22 and gap < 0.24 and pred_d_act <= 0.070)
                or (d_goal <= 0.15 and bvel_u > 0.10)
            )
        else:
            v_push_eff = (
                max(0.36, vel_u) if (vel_u > 0.12 or dt_mode > 0.4) else max(0.0, vel_u)
            )
            robot_coast = min(0.34, 1.9 * max(0.0, v_push_eff - 0.08) ** 2)
            coast_push = max(0.0, robot_coast - max(0.0, gap - 0.12))
            extra_box = max(box_slide, coast_push) + 0.45 * min(box_slide, coast_push)
            pred_d_final = d_goal - extra_box
            should_stop = (
                pred_d_final <= 0.075
                or (d_goal <= 0.23 and gap < 0.42)
                or d_goal <= 0.14
            )

        if should_stop:
            base_vel = [0.0, 0.0]
            heading = u_yaw
            # Only reset squat_fails if the box actually made meaningful progress
            if d_progress >= 0.04 or box_moved >= 0.05:
                state["squat_fails"] = 0
                state["last_squat_gap"] = None
            set_mode("SETTLE")
        elif along > -0.16 or gap < -0.04:
            base_vel = [0.0, 0.0]
            heading = u_yaw
            if along > -0.15:
                state["orbit_sign"] = 1 if lat >= 0.0 else -1
                set_mode("ORBIT")
            else:
                set_mode("BACKUP")
        elif abs(lat) > 0.22 or (abs(lat) > 0.17 and gap < 0.20):
            base_vel = [0.0, 0.0]
            heading = u_yaw
            if gap < 0.30:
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
            if push_nudge:
                spd = 0.40
            elif d_goal > 0.90:
                spd = 0.48
            elif d_goal > 0.45:
                spd = 0.42
            else:
                spd = 0.40
            base_vel = _make_vel(vx, vy, spd)
            heading = u_yaw

    elif mode == "BACKUP":
        posture = "stand"
        if gap >= 0.46 or gap_stop >= 0.48 or dt_mode > 1.5:
            base_vel = [0.0, 0.0]
            heading = u_yaw
            if need_orbit_basic():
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
        heading = u_yaw if d_goal > 0.092 else ryaw
        settled = (dt_mode >= 0.3 and rspeed < 0.06 and bspeed < 0.04) or (
            dt_mode >= 1.1
        )
        if settled:
            _, s_gmin, s_gmax = squat_gap_bounds(relaxed=False)
            if d_goal <= 0.092:
                state["hold_lh"] = list(hands_up_l)
                state["hold_rh"] = list(hands_up_r)
                state["hold_heading"] = ryaw
                set_mode("HOLD")
            elif need_orbit_basic():
                state["orbit_sign"] = 1 if lat >= 0.0 else -1
                set_mode("ORBIT")
            elif (
                d_goal <= 0.26
                and state["squat_fails"] < 2
                and (s_gmin <= gap <= s_gmax)
                and abs(lat) <= 0.10
                and abs(heading_err) <= 0.18
                and abs(ryaw_rate) < 0.22
            ):
                set_mode("SQUAT_PREP")
            else:
                set_mode("ALIGN")

    elif mode == "SQUAT_PREP":
        base_vel = [0.0, 0.0]
        heading = state["squat_heading"]
        posture = state["crouch_posture"]
        crouch_z = -0.15 if posture == "kneel" else -0.10
        # Drop hands wide and behind the box so fingers never snag the top edge
        lh = [0.15, 0.35, crouch_z]
        rh = [0.15, -0.35, crouch_z]
        target_z = 0.52 if posture == "kneel" else 0.60
        max_prep_t = 1.4 if posture == "kneel" else 1.1
        if (dt_mode >= 0.45 and rz <= target_z) or dt_mode >= max_prep_t:
            set_mode("SQUAT_PUSH")

    elif mode == "SQUAT_PUSH":
        base_vel = [0.0, 0.0]
        heading = state["squat_heading"]
        posture = state["crouch_posture"]
        crouch_z = -0.15 if posture == "kneel" else -0.10

        cy, sy = math.cos(ryaw), math.sin(ryaw)
        bx_p = cy * (bx - rx) + sy * (by - ry)
        by_p = -sy * (bx - rx) + cy * (by - ry)
        gx_p = cy * (gx - rx) + sy * (gy - ry)
        x_rem = gx_p - bx_p

        box_ext_xp = _box_extent_along((bhx, bhy, bhz), byaw, cy, sy, tipped)
        box_face_x = bx_p - box_ext_xp

        # Keep hands symmetric and away from centerline to avoid hip/wrist self-contact
        y_center = _clamp(by_p, -0.05, 0.05)
        lh_y = _clamp(y_center + 0.11, 0.06, 0.25)
        rh_y = _clamp(y_center - 0.11, -0.25, -0.06)
        state["last_lh_y"] = lh_y
        state["last_rh_y"] = rh_y

        def finish_squat_stand():
            if d_goal > state["squat_start_d"] - 0.025:
                state["squat_fails"] += 1
                state["last_squat_gap"] = state.get("squat_entry_gap", gap)
            else:
                state["last_squat_gap"] = None
            state["last_squat_uyaw"] = u_yaw
            set_mode("STAND_UP")

        if d_goal <= 0.050 or (d_goal <= 0.088 and x_rem <= 0.015):
            ret_x = max(0.15, min(box_face_x - 0.10, state["hand_x"] - 0.08))
            lh = [ret_x, lh_y, crouch_z]
            rh = [ret_x, rh_y, crouch_z]
            state["hold_lh"] = list(lh)
            state["hold_rh"] = list(rh)
            state["hold_heading"] = heading
            set_mode("HOLD")
        elif dt_mode < 0.30:
            # Move hands inward behind the box before advancing
            state["hand_x"] = 0.15
            lh = [0.15, lh_y, crouch_z]
            rh = [0.15, rh_y, crouch_z]
        else:
            if x_rem < -0.025 and d_goal > 0.092:
                finish_squat_stand()
                lh = [0.15, lh_y, crouch_z]
                rh = [0.15, rh_y, crouch_z]
            else:
                hx_cur = state["hand_x"]
                if hx_cur < box_face_x - 0.08:
                    step = 0.035
                elif d_goal > 0.10:
                    step = 0.020
                else:
                    step = 0.010
                hx_next = min(0.40, hx_cur + step)
                state["hand_x"] = hx_next
                lh = [hx_next, lh_y, crouch_z]
                rh = [hx_next, rh_y, crouch_z]

                if hx_next >= 0.399:
                    if state["hand_x_max_t"] is None:
                        state["hand_x_max_t"] = t
                    wait_lim = 0.75 if bspeed > 0.02 else 0.45
                    if (t - state["hand_x_max_t"]) >= wait_lim:
                        if d_goal <= 0.092:
                            ret_x = max(
                                0.15, min(box_face_x - 0.10, hx_next - 0.08)
                            )
                            state["hold_lh"] = [ret_x, lh_y, crouch_z]
                            state["hold_rh"] = [ret_x, rh_y, crouch_z]
                            state["hold_heading"] = heading
                            set_mode("HOLD")
                        else:
                            finish_squat_stand()
                elif dt_mode > 4.5:
                    finish_squat_stand()

    elif mode == "STAND_UP":
        base_vel = [0.0, 0.0]
        heading = state["squat_heading"]
        crouch_p = state["crouch_posture"]
        crouch_z = -0.15 if crouch_p == "kneel" else -0.10
        if dt_mode < 0.25:
            # Pull hands straight back from box before widening
            posture = crouch_p
            lh = [0.15, state.get("last_lh_y", 0.11), crouch_z]
            rh = [0.15, state.get("last_rh_y", -0.11), crouch_z]
        elif dt_mode < 0.50:
            # Widen hands clear of the box before standing up
            posture = crouch_p
            lh = [0.15, 0.35, crouch_z]
            rh = [0.15, -0.35, crouch_z]
        else:
            posture = "stand"
            lh = list(hands_up_l)
            rh = list(hands_up_r)
            if state["stand_cmd_t"] is None:
                state["stand_cmd_t"] = t
            if ((t - state["stand_cmd_t"]) >= 0.6 and rz > 0.72) or dt_mode >= 2.2:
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
