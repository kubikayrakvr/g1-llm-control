import math
import numpy as np


def _wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))


def _seg_point_dist(a, b, p):
    ab = b - a
    ab_sq = float(np.dot(ab, ab))
    if ab_sq < 1e-8:
        return float(np.linalg.norm(p - a))
    t = _clamp(float(np.dot(p - a, ab)) / ab_sq, 0.0, 1.0)
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def policy(obs, state):
    t = float(obs["t"])
    rob = obs["robot"]
    box = obs["box"]
    goal = obs["goal"]

    rob_pos = np.array(rob["pos"], dtype=float)
    rob_xy = rob_pos[:2]
    rob_z = float(rob_pos[2])
    rob_yaw = float(rob["yaw"])
    rob_vel = np.array(rob["lin_vel"], dtype=float)
    rob_speed = float(np.linalg.norm(rob_vel))
    rob_yaw_rate = float(rob["yaw_rate"])

    box_pos = np.array(box["center"], dtype=float)
    box_xy = box_pos[:2]
    box_z = float(box_pos[2])
    box_yaw = float(box["yaw"])
    hx, hy, hz = [float(v) for v in box["half_size"]]
    box_vel = np.array(box["lin_vel"], dtype=float)
    box_speed = float(np.linalg.norm(box_vel))

    goal_xy = np.array(goal["pos"], dtype=float)

    # Box geometry and upright detection
    box_upright = box_z > max(0.24, 0.78 * hz)
    box_radius = math.hypot(hx, hy) if box_upright else math.hypot(max(hx, hy), hz)
    r_clear = box_radius + 0.56
    d_stage = box_radius + 0.50

    # Push frame (u: box -> goal, n: left of u)
    bg_vec = goal_xy - box_xy
    dist_bg = float(np.linalg.norm(bg_vec))
    if dist_bg > 1e-6:
        u = bg_vec / dist_bg
    else:
        u = np.array([math.cos(rob_yaw), math.sin(rob_yaw)], dtype=float)
    n = np.array([-u[1], u[0]], dtype=float)
    yaw_goal = math.atan2(u[1], u[0])
    yaw_err = _wrap_angle(yaw_goal - rob_yaw)

    # Robot position in push frame centered at box
    br_vec = rob_xy - box_xy
    r_dist = float(np.linalg.norm(br_vec))
    robot_long = float(np.dot(br_vec, u))
    robot_lat = float(np.dot(br_vec, n))
    v_along_u = float(np.dot(rob_vel, u))
    v_along_n = float(np.dot(rob_vel, n))

    # Box & goal in robot pelvis frame
    c_yaw = math.cos(rob_yaw)
    s_yaw = math.sin(rob_yaw)
    d_bx = box_xy[0] - rob_xy[0]
    d_by = box_xy[1] - rob_xy[1]
    bx_p = c_yaw * d_bx + s_yaw * d_by
    by_p = -s_yaw * d_bx + c_yaw * d_by

    d_gx = goal_xy[0] - rob_xy[0]
    d_gy = goal_xy[1] - rob_xy[1]
    gx_p = c_yaw * d_gx + s_yaw * d_gy
    gy_p = -s_yaw * d_gx + c_yaw * d_gy

    rel_box_yaw = box_yaw - rob_yaw
    if box_upright:
        d_box_pelvis = hx * abs(math.cos(rel_box_yaw)) + hy * abs(math.sin(rel_box_yaw))
        rel_u_yaw = box_yaw - yaw_goal
        d_box_u = hx * abs(math.cos(rel_u_yaw)) + hy * abs(math.sin(rel_u_yaw))
    else:
        d_box_pelvis = 0.26
        d_box_u = 0.26

    x_face_pelvis = bx_p - d_box_pelvis
    x_face_u = -robot_long - d_box_u
    push_needed = gx_p - bx_p
    lat_goal_err = abs(gy_p - by_p)

    # Initialize state
    if not state:
        state["mode"] = "HOLD" if (dist_bg < 0.088 and box_speed < 0.05) else "APPROACH"
        state["mode_t"] = t
        state["squat_fail_count"] = 0
        state["orbit_side"] = None
        state["squat_yaw"] = rob_yaw
        state["squat_posture"] = "squat"
        state["best_dist"] = dist_bg
        state["best_dist_t"] = t
        state["hx_cmd"] = 0.15
        state["max_ext_t"] = None
        state["hold_use_hands"] = False
        state["hold_hx"] = 0.15
        state["hold_ly"] = 0.12
        state["hold_ry"] = -0.12
        state["last_ly"] = 0.12
        state["last_ry"] = -0.12
        state["stop_still_t"] = None

    def set_mode(new_mode):
        state["mode"] = new_mode
        state["mode_t"] = t
        if new_mode == "WALK_PUSH":
            state["best_dist"] = dist_bg
            state["best_dist_t"] = t
        elif new_mode == "STOP_CHECK":
            state["stop_still_t"] = None
        elif new_mode == "APPROACH":
            state["orbit_side"] = None

    mode = state["mode"]
    elapsed = t - state["mode_t"]

    # Default action (standing still, arms hanging)
    base_vel = [0.0, 0.0]
    heading = rob_yaw
    left_hand = None
    right_hand = None
    posture = "stand"
    squat_height = 0.57

    # ------------------------------------------------------------------
    # State Machine
    # ------------------------------------------------------------------
    if mode == "HOLD":
        base_vel = [0.0, 0.0]
        heading = rob_yaw
        posture = "stand"
        if dist_bg >= 0.092 and box_speed < 0.04 and elapsed > 0.3:
            set_mode("STOP_CHECK")

    elif mode == "STAND_UP":
        base_vel = [0.0, 0.0]
        heading = state["squat_yaw"]
        posture = "stand"
        if (rob_z > 0.72 and elapsed >= 0.4) or elapsed > 1.8:
            set_mode("STOP_CHECK")

    elif mode == "HOLD_SQUAT":
        base_vel = [0.0, 0.0]
        heading = state["squat_yaw"]
        posture = state["squat_posture"]
        if state["hold_use_hands"]:
            left_hand = [state["hold_hx"], state["hold_ly"], -0.15]
            right_hand = [state["hold_hx"], state["hold_ry"], -0.15]
        if dist_bg >= 0.092 and box_speed < 0.04 and elapsed > 0.35:
            if (
                push_needed > 0.02
                and lat_goal_err < 0.075
                and abs(by_p) < 0.15
                and 0.05 <= x_face_pelvis <= 0.35
                and state["squat_fail_count"] < 2
            ):
                state["hx_cmd"] = _clamp(x_face_pelvis - 0.08, 0.15, 0.35)
                state["max_ext_t"] = None
                state["squat_start_dist"] = dist_bg
                set_mode("SQUAT_PUSH")
            else:
                set_mode("STAND_UP")

    elif mode == "SQUAT_DOWN":
        base_vel = [0.0, 0.0]
        heading = state["squat_yaw"]
        posture = state["squat_posture"]
        if dist_bg < 0.085 and box_speed < 0.04:
            state["hold_use_hands"] = False
            set_mode("HOLD_SQUAT")
        else:
            lowered = (
                (posture == "squat" and ((rob_z < 0.62 and elapsed >= 0.4) or elapsed > 1.6))
                or (posture == "kneel" and ((rob_z < 0.54 and elapsed >= 0.5) or elapsed > 2.0))
            )
            if lowered:
                state["hx_cmd"] = _clamp(x_face_pelvis - 0.08, 0.15, 0.35)
                state["max_ext_t"] = None
                state["squat_start_dist"] = dist_bg
                set_mode("SQUAT_PUSH")

    elif mode == "SQUAT_PUSH":
        base_vel = [0.0, 0.0]
        heading = state["squat_yaw"]
        posture = state["squat_posture"]

        if dist_bg < 0.055 or (dist_bg < 0.085 and push_needed <= 0.015):
            state["hold_use_hands"] = True
            state["hold_hx"] = _clamp(state["hx_cmd"] - 0.08, 0.15, 0.35)
            state["hold_ly"] = state["last_ly"]
            state["hold_ry"] = state["last_ry"]
            set_mode("HOLD_SQUAT")
            left_hand = [state["hold_hx"], state["hold_ly"], -0.15]
            right_hand = [state["hold_hx"], state["hold_ry"], -0.15]
        elif push_needed < -0.025:
            set_mode("STAND_UP")
        else:
            if push_needed > 0.10:
                step = 0.025
            elif push_needed > 0.05:
                step = 0.018
            else:
                step = 0.010
            if box_speed > 0.08 and push_needed < 0.08:
                step = 0.004

            hx_cmd = _clamp(state["hx_cmd"] + step, 0.15, 0.40)
            hx_cmd = max(hx_cmd, _clamp(x_face_pelvis - 0.08, 0.15, 0.40))
            state["hx_cmd"] = hx_cmd

            by_c = _clamp(by_p, -0.15, 0.15)
            ly = _clamp(by_c + 0.11, -0.05, 0.35)
            ry = _clamp(by_c - 0.11, -0.35, 0.05)
            state["last_ly"] = ly
            state["last_ry"] = ry

            left_hand = [hx_cmd, ly, -0.15]
            right_hand = [hx_cmd, ry, -0.15]

            done_reach = False
            if hx_cmd >= 0.398:
                if state["max_ext_t"] is None:
                    state["max_ext_t"] = t
                elif t - state["max_ext_t"] > 0.8 and box_speed < 0.04:
                    done_reach = True
            if elapsed > 4.0:
                done_reach = True

            if done_reach:
                progress = state["squat_start_dist"] - dist_bg
                if progress < 0.03:
                    state["squat_fail_count"] = state.get("squat_fail_count", 0) + 1
                else:
                    state["squat_fail_count"] = 0
                set_mode("STAND_UP")

    elif mode == "STOP_CHECK":
        base_vel = [0.0, 0.0]
        posture = "stand"
        behind_box = (-1.30 < robot_long < -0.22) and (abs(robot_lat) < 0.16)
        heading = yaw_goal if (dist_bg >= 0.085 and behind_box) else rob_yaw

        is_still = (rob_speed < 0.08 and box_speed < 0.05)
        if is_still:
            if state["stop_still_t"] is None:
                state["stop_still_t"] = t
        else:
            state["stop_still_t"] = None

        settled = (
            (state["stop_still_t"] is not None and (t - state["stop_still_t"]) >= 0.2)
            or elapsed > 1.5
        )

        if settled:
            if dist_bg < 0.088:
                set_mode("HOLD")
            elif behind_box and abs(yaw_err) > 0.14 and elapsed < 2.6:
                # Finish turning in place cleanly toward goal
                pass
            elif dist_bg <= 0.35 and state["squat_fail_count"] < 2:
                can_squat = (
                    push_needed > 0.02
                    and lat_goal_err < 0.075
                    and abs(by_p) < 0.15
                    and 0.05 <= x_face_pelvis <= 0.35
                    and abs(yaw_err) < 0.28
                    and abs(rob_yaw_rate) < 0.25
                )
                if can_squat:
                    state["squat_yaw"] = rob_yaw
                    state["squat_posture"] = "squat" if box_upright else "kneel"
                    set_mode("SQUAT_DOWN")
                elif (
                    abs(robot_lat) < 0.14
                    and x_face_pelvis > 0.35
                    and robot_long > -1.30
                    and abs(yaw_err) < 0.30
                ):
                    set_mode("STEP_CLOSER")
                else:
                    set_mode("APPROACH")
            else:
                if -1.25 < robot_long < -0.35 and abs(robot_lat) < 0.16 and abs(yaw_err) < 0.30:
                    set_mode("WALK_PUSH")
                else:
                    set_mode("APPROACH")

    elif mode == "STEP_CLOSER":
        posture = "stand"
        heading = yaw_goal
        x_face_pred = x_face_u - 0.35 * max(0.0, v_along_u)

        if x_face_pred <= 0.22 or dist_bg < 0.095 or elapsed > 3.0:
            set_mode("STOP_CHECK")
            base_vel = [0.0, 0.0]
        elif abs(robot_lat) > 0.22 or robot_long > -0.20 or abs(yaw_err) > 0.55:
            set_mode("APPROACH")
            base_vel = [0.0, 0.0]
        else:
            v_long_des = 0.40
            v_lat_des = _clamp(-2.0 * robot_lat - 0.25 * v_along_n, -0.22, 0.22)
            v_vec = v_long_des * u + v_lat_des * n
            v_norm = float(np.linalg.norm(v_vec))
            if v_norm > 1e-6:
                v_vec = (0.40 / v_norm) * v_vec
            base_vel = [float(v_vec[0]), float(v_vec[1])]

    elif mode == "WALK_PUSH":
        posture = "stand"
        heading = yaw_goal

        if dist_bg < state["best_dist"] - 0.03:
            state["best_dist"] = dist_bg
            state["best_dist_t"] = t

        if state["squat_fail_count"] >= 2:
            d_stop = 0.04 + 0.30 * max(0.0, v_along_u)
        else:
            d_stop = 0.10 + 0.32 * max(0.0, v_along_u)

        if dist_bg <= d_stop or dist_bg < 0.095:
            set_mode("STOP_CHECK")
            base_vel = [0.0, 0.0]
        elif (
            abs(robot_lat) > 0.24
            or robot_long > -0.18
            or robot_long < -1.45
            or abs(yaw_err) > 0.65
        ):
            set_mode("APPROACH")
            base_vel = [0.0, 0.0]
        elif t - state["best_dist_t"] > 3.5:
            set_mode("STOP_CHECK" if dist_bg < 0.35 else "APPROACH")
            base_vel = [0.0, 0.0]
        else:
            if not box_upright:
                v_speed = 0.40
            elif dist_bg > 0.90:
                v_speed = 0.50
            elif dist_bg > 0.50:
                v_speed = 0.44
            else:
                v_speed = 0.40

            if robot_long < -0.60:
                v_lat_des = _clamp(-2.2 * robot_lat - 0.30 * v_along_n, -0.35, 0.35)
                v_long_des = max(0.28, v_speed)
            else:
                v_lat_des = _clamp(-1.8 * robot_lat - 0.25 * v_along_n, -0.25, 0.25)
                v_long_des = v_speed

            v_vec = v_long_des * u + v_lat_des * n
            v_norm = float(np.linalg.norm(v_vec))
            if v_norm > 1e-6:
                v_vec = (v_speed / v_norm) * v_vec
            base_vel = [float(v_vec[0]), float(v_vec[1])]

    elif mode == "APPROACH":
        posture = "stand"
        if dist_bg < 0.088 and box_speed < 0.05:
            set_mode("HOLD")
            base_vel = [0.0, 0.0]
            heading = rob_yaw
        else:
            in_stage_zone = (-1.25 < robot_long < -0.45) and (abs(robot_lat) < 0.14)
            rob_pred = rob_xy + 0.30 * rob_vel
            long_pred = float(np.dot(rob_pred - box_xy, u))
            lat_pred = float(np.dot(rob_pred - box_xy, n))
            will_land_in_stage = (-1.15 < long_pred < -0.50) and (abs(lat_pred) < 0.10)

            p_stage = box_xy - d_stage * u
            dist_to_stage = float(np.linalg.norm(p_stage - rob_xy))

            if in_stage_zone and abs(yaw_err) < 0.30:
                if dist_bg > 0.30 or state["squat_fail_count"] >= 2:
                    set_mode("WALK_PUSH")
                else:
                    set_mode("STEP_CLOSER")
                heading = yaw_goal
                v_vec = 0.42 * u
                base_vel = [float(v_vec[0]), float(v_vec[1])]
            elif (in_stage_zone or will_land_in_stage) and abs(yaw_err) >= 0.30:
                # Wait in place while turning toward goal
                base_vel = [0.0, 0.0]
                heading = yaw_goal
            else:
                # Obstacle-avoiding navigation to p_stage
                avoid_r = 0.72 if box_upright else 0.85
                seg_dist = _seg_point_dist(rob_xy, p_stage, box_xy)

                if seg_dist >= avoid_r and r_dist >= (avoid_r - 0.04):
                    wp = p_stage
                    state["orbit_side"] = None
                else:
                    alpha = math.atan2(br_vec[1], br_vec[0])
                    alpha_stage = math.atan2(-u[1], -u[0])
                    d_alpha = _wrap_angle(alpha_stage - alpha)

                    if state["orbit_side"] is None or abs(d_alpha) < 2.2:
                        state["orbit_side"] = 1.0 if d_alpha >= 0.0 else -1.0
                    side = state["orbit_side"]

                    ang_rem = (side * d_alpha) % (2.0 * math.pi)
                    if ang_rem > 5.8:
                        ang_rem = 0.0

                    if r_dist > r_clear:
                        tang_step = math.acos(_clamp(r_clear / r_dist, -1.0, 1.0))
                        step_ang = min(ang_rem, max(0.65, tang_step))
                    else:
                        step_ang = min(ang_rem, 0.65)

                    alpha_wp = alpha + side * step_ang
                    wp = box_xy + r_clear * np.array(
                        [math.cos(alpha_wp), math.sin(alpha_wp)], dtype=float
                    )

                to_wp = wp - rob_xy
                d_wp = float(np.linalg.norm(to_wp))

                if r_dist < 1.6 or dist_to_stage < 1.2:
                    heading = yaw_goal
                elif d_wp > 0.15:
                    heading = math.atan2(to_wp[1], to_wp[0])
                else:
                    heading = yaw_goal

                if d_wp < 0.08:
                    base_vel = [0.0, 0.0]
                else:
                    if d_wp > 0.80:
                        spd = 0.65
                    elif d_wp > 0.40:
                        spd = 0.50
                    else:
                        spd = 0.40
                    v_dir = to_wp / d_wp
                    base_vel = [float(spd * v_dir[0]), float(spd * v_dir[1])]

    # Enforce strict posture/velocity safety invariant
    if posture != "stand":
        base_vel = [0.0, 0.0]

    action = {
        "base_velocity": base_vel,
        "heading": float(_wrap_angle(heading)),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
    }
    if posture == "squat":
        action["squat_height"] = float(squat_height)

    return action, state
