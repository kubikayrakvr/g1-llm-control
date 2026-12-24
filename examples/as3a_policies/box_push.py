import math
import numpy as np


def _wrap_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _unit(v):
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.array([1.0, 0.0], dtype=float)
    return v / n


def _path_blocked(a, b, c, clear_r):
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-9:
        return False
    t = float(np.dot(c - a, ab)) / ab2
    if t <= 0.02:
        return False
    t = min(1.0, t)
    d = float(np.linalg.norm(c - (a + t * ab)))
    return d < clear_r


def _predict_push_coast(v_rob, v_box, bias=0.0):
    vr = max(0.0, float(v_rob))
    vb = max(0.0, float(v_box))
    frac = min(1.0, max(0.0, (vr - 0.06) / 0.26))
    return max(0.0, 0.16 * frac + 0.28 * vr + 0.20 * vb + bias * frac)


def policy(obs, state):
    t = float(obs["t"])
    rob = obs["robot"]
    box = obs["box"]
    goal = obs["goal"]

    rob_xy = np.array(rob["pos"][:2], dtype=float)
    rob_yaw = float(rob["yaw"])
    rob_vel = np.array(rob["lin_vel"][:2], dtype=float)
    rob_speed = float(np.linalg.norm(rob_vel))

    box_xy = np.array(box["center"][:2], dtype=float)
    box_yaw = float(box["yaw"])
    hx, hy = float(box["half_size"][0]), float(box["half_size"][1])
    box_vel = np.array(box["lin_vel"][:2], dtype=float)
    box_speed = float(np.linalg.norm(box_vel))

    goal_xy = np.array(goal["pos"][:2], dtype=float)

    # Keep both hands lifted above the 0.70 m box top so arms never snag or tip it.
    hand_l = [0.15, 0.24, 0.22]
    hand_r = [0.15, -0.24, 0.22]

    to_goal = goal_xy - box_xy
    dist_goal = float(np.linalg.norm(to_goal))
    if dist_goal > 1e-4:
        u = to_goal / dist_goal
    else:
        u = np.array([math.cos(rob_yaw), math.sin(rob_yaw)], dtype=float)
    t_hat = np.array([-u[1], u[0]], dtype=float)
    push_yaw = math.atan2(float(u[1]), float(u[0]))
    yaw_err = _wrap_pi(push_yaw - rob_yaw)

    # Box half-extent along push direction u.
    bx = np.array([math.cos(box_yaw), math.sin(box_yaw)], dtype=float)
    by = np.array([-math.sin(box_yaw), math.cos(box_yaw)], dtype=float)
    r_box = hx * abs(float(np.dot(bx, u))) + hy * abs(float(np.dot(by, u)))

    rel = rob_xy - box_xy
    d_box = float(np.linalg.norm(rel))
    s_along = float(np.dot(rel, u))
    s_lat = float(np.dot(rel, t_hat))
    v_rob_along = float(np.dot(rob_vel, u))
    v_rob_lat = float(np.dot(rob_vel, t_hat))
    v_box_along = float(np.dot(box_vel, u))

    if not state:
        state["mode"] = "INIT"
        state["orbit_side"] = None
        state["hold_yaw"] = rob_yaw
        state["brake_bias"] = 0.0
        state["brake_snap"] = None
        state["settle_t0"] = t
        state["still_since"] = None
        state["push_t0"] = t
        state["push_prog_t"] = t
        state["push_prog_box"] = box_xy.copy()
        state["nudge_snap"] = None
        state["align_moving"] = False
        state["align_settling"] = False
        state["align_settle_t0"] = t
        state["align_move_t0"] = t
        state["align_move_start_xy"] = rob_xy.copy()
        state["align_s_des"] = -(r_box + 0.44)
        state["align_retries"] = 0
        state["hold_t0"] = t

    def enter_hold():
        state["mode"] = "HOLD"
        state["hold_yaw"] = rob_yaw
        state["hold_t0"] = t

    def enter_settle():
        state["mode"] = "SETTLE"
        state["hold_yaw"] = rob_yaw
        state["settle_t0"] = t
        state["still_since"] = None
        state["align_moving"] = False
        state["align_settling"] = False

    def enter_orbit(reset_side=True):
        state["mode"] = "ORBIT"
        if reset_side:
            state["orbit_side"] = None
        state["align_moving"] = False
        state["align_settling"] = False
        state["align_retries"] = 0

    def enter_align(reset_retries=True):
        state["mode"] = "ALIGN"
        state["align_moving"] = False
        state["align_settling"] = rob_speed > 0.09
        state["align_settle_t0"] = t
        if reset_retries:
            state["align_retries"] = 0

    def enter_push():
        state["mode"] = "PUSH"
        state["push_t0"] = t
        state["push_prog_t"] = t
        state["push_prog_box"] = box_xy.copy()
        state["align_retries"] = 0

    def enter_nudge():
        state["mode"] = "NUDGE"
        state["nudge_snap"] = {
            "box0": box_xy.copy(),
            "u0": u.copy(),
            "t0": t,
            "rem0": dist_goal,
        }
        state["align_retries"] = 0

    def dispatch_from_rest():
        if dist_goal <= 0.096:
            enter_hold()
            return
        if s_along > -(r_box + 0.10) or abs(s_lat) > 0.24:
            enter_orbit(reset_side=True)
            return
        if dist_goal > 0.36:
            if (
                -(r_box + 0.78) <= s_along <= -(r_box + 0.18)
                and abs(s_lat) <= 0.11
                and abs(yaw_err) <= 0.22
            ):
                enter_push()
            else:
                enter_align(reset_retries=True)
        else:
            s_min_n = -(r_box + (0.31 if dist_goal <= 0.18 else 0.38))
            if (
                s_min_n <= s_along <= -(r_box + 0.12)
                and abs(s_lat) <= 0.09
                and abs(yaw_err) <= 0.22
            ):
                enter_nudge()
            else:
                enter_align(reset_retries=True)

    # Brief arm-lift settle at episode start if spawning right beside the box.
    if state["mode"] == "INIT":
        if dist_goal <= 0.096:
            enter_hold()
        elif t < 0.35 and d_box < 0.85:
            return {
                "base_velocity": [0.0, 0.0],
                "heading": rob_yaw,
                "left_hand": hand_l,
                "right_hand": hand_r,
                "posture": "stand",
            }, state
        else:
            dispatch_from_rest()

    # Global goal capture: stop immediately once box center is inside goal radius.
    if dist_goal <= 0.095 and state["mode"] != "HOLD":
        enter_hold()

    cmd_vel = [0.0, 0.0]
    cmd_heading = push_yaw

    mode = state["mode"]

    if mode == "HOLD":
        cmd_vel = [0.0, 0.0]
        cmd_heading = state["hold_yaw"]
        if dist_goal > 0.098 and (t - state["hold_t0"]) > 0.30:
            enter_settle()

    elif mode == "SETTLE":
        cmd_vel = [0.0, 0.0]
        cmd_heading = state["hold_yaw"]
        is_still = (rob_speed < 0.065) and (box_speed < 0.025)
        if is_still:
            if state["still_since"] is None:
                state["still_since"] = t
        else:
            state["still_since"] = None

        settled = (
            (state["still_since"] is not None and (t - state["still_since"]) >= 0.25)
            or (t - state["settle_t0"]) >= 2.2
        )
        if settled:
            # Update online coast calibration from the completed brake event.
            snap = state["brake_snap"]
            if snap is not None:
                box0, u0, vr0, vb0, pred0 = snap
                actual_slide = float(np.dot(box_xy - box0, u0))
                if vr0 > 0.16 and 0.02 <= actual_slide <= 0.60:
                    err = actual_slide - pred0
                    state["brake_bias"] = max(
                        -0.10, min(0.12, state["brake_bias"] + 0.35 * err)
                    )
                state["brake_snap"] = None
            dispatch_from_rest()

    elif mode == "ORBIT":
        d_stage = r_box + (0.50 if dist_goal > 0.38 else 0.42)
        stage_xy = box_xy - d_stage * u
        to_stage = stage_xy - rob_xy
        dist_stage = float(np.linalg.norm(to_stage))

        if state["orbit_side"] is None:
            state["orbit_side"] = 1.0 if s_lat >= 0.0 else -1.0

        clear_r = min(0.62, d_stage - 0.02)
        blocked = (s_along > -0.25) or _path_blocked(rob_xy, stage_xy, box_xy, clear_r)

        if blocked:
            n_out = _unit(rel)
            ccw_tan = np.array([-n_out[1], n_out[0]], dtype=float)
            ang_back = math.atan2(float(-u[1]), float(-u[0]))
            ang_rob = math.atan2(float(rel[1]), float(rel[0]))
            ang_diff = _wrap_pi(ang_back - ang_rob)

            if s_along > -0.10:
                dir_sign = state["orbit_side"]
            else:
                dir_sign = 1.0 if ang_diff >= 0.0 else -1.0

            tan_dir = dir_sign * ccw_tan
            r_orbit = 0.82

            if d_box < 0.62 and s_along > -0.35:
                # Close on wrong side: step radially away first with fixed heading.
                v_dir = _unit(0.90 * n_out + 0.45 * tan_dir)
                spd = 0.42
                cmd_heading = rob_yaw
            else:
                rad_gain = max(-0.55, min(1.80, 2.6 * (r_orbit - d_box)))
                v_dir = _unit(tan_dir + rad_gain * n_out)
                spd = 0.54 if (d_box > 0.76 and abs(ang_diff) > 0.85) else 0.42
                if d_box < 0.65:
                    cmd_heading = rob_yaw
                elif dist_stage <= 1.05:
                    cmd_heading = push_yaw
                else:
                    cmd_heading = math.atan2(float(v_dir[1]), float(v_dir[0]))

            cmd_vel = [float(spd * v_dir[0]), float(spd * v_dir[1])]
        else:
            # Clear path behind the box toward staging point.
            if (
                dist_goal > 0.38
                and -(r_box + 0.90) <= s_along <= -(r_box + 0.28)
                and abs(s_lat) <= 0.10
                and abs(yaw_err) <= 0.24
                and rob_speed <= 0.48
                and abs(v_rob_lat) <= 0.12
            ):
                enter_push()
                v_lat_c = max(-0.14, min(0.14, -1.8 * s_lat - 0.35 * v_rob_lat))
                v_vec = (0.40 if dist_goal < 0.75 else 0.42) * u + v_lat_c * t_hat
                spd = max(0.40, min(0.43, float(np.linalg.norm(v_vec))))
                v_vec = _unit(v_vec) * spd
                cmd_vel = [float(v_vec[0]), float(v_vec[1])]
                cmd_heading = push_yaw
            else:
                dir_stage = _unit(to_stage)
                v_to_stage = float(np.dot(rob_vel, dir_stage))
                brake_stage = 0.28 * min(1.0, max(0.0, v_to_stage / 0.40)) + 0.06
                if dist_stage <= 0.22 or (v_to_stage > 0.12 and dist_stage <= brake_stage):
                    enter_align(reset_retries=True)
                    cmd_vel = [0.0, 0.0]
                    cmd_heading = push_yaw
                else:
                    spd = 0.58 if dist_stage > 1.05 else 0.42
                    cmd_vel = [float(spd * dir_stage[0]), float(spd * dir_stage[1])]
                    if dist_stage <= 1.15:
                        cmd_heading = push_yaw
                    else:
                        cmd_heading = math.atan2(float(dir_stage[1]), float(dir_stage[0]))

    elif mode == "ALIGN":
        cmd_heading = push_yaw
        if s_along > -(r_box + 0.08) or abs(s_lat) > 0.30:
            enter_orbit(reset_side=True)
            cmd_vel = [0.0, 0.0]
        elif state["align_settling"]:
            cmd_vel = [0.0, 0.0]
            if (rob_speed < 0.07 and box_speed < 0.03) or (
                t - state["align_settle_t0"] >= 1.5
            ):
                state["align_settling"] = False
        else:
            is_short = dist_goal <= 0.36
            retries = state["align_retries"]
            lat_tol = min(0.14, (0.085 if is_short else 0.11) + 0.015 * retries)
            yaw_tol = 0.20 if is_short else 0.24
            if is_short:
                s_min = -(r_box + (0.31 if (dist_goal <= 0.18 and retries < 2) else 0.38))
                s_max = -(r_box + 0.12)
            else:
                s_min = -(r_box + 0.78)
                s_max = -(r_box + 0.18)

            pos_ok = (s_min <= s_along <= s_max) and (abs(s_lat) <= lat_tol)

            if not state["align_moving"] and pos_ok:
                if abs(yaw_err) <= yaw_tol:
                    if is_short:
                        enter_nudge()
                    else:
                        enter_push()
                    cmd_vel = [float(0.40 * u[0]), float(0.40 * u[1])]
                else:
                    cmd_vel = [0.0, 0.0]
            else:
                if not state["align_moving"]:
                    if abs(yaw_err) > 0.45:
                        cmd_vel = [0.0, 0.0]
                    else:
                        if abs(s_lat) > 0.10 and s_along > -(r_box + 0.34):
                            s_des = -(r_box + 0.48)
                        elif is_short:
                            s_des = -(r_box + 0.22)
                        else:
                            s_des = -(r_box + 0.44)
                        state["align_s_des"] = s_des
                        state["align_moving"] = True
                        state["align_move_t0"] = t
                        state["align_move_start_xy"] = rob_xy.copy()

                if state["align_moving"]:
                    tgt_xy = box_xy + state["align_s_des"] * u
                    to_tgt = tgt_xy - rob_xy
                    err_dist = float(np.linalg.norm(to_tgt))
                    dir_tgt = _unit(to_tgt)
                    v_to_tgt = float(np.dot(rob_vel, dir_tgt))
                    move_dt = t - state["align_move_t0"]
                    moved = float(np.linalg.norm(rob_xy - state["align_move_start_xy"]))
                    stepped = (rob_speed >= 0.13) or (moved >= 0.06) or (move_dt >= 1.5)

                    frac = min(1.0, max(0.0, (v_to_tgt - 0.07) / 0.23))
                    coast_align = 0.25 * frac + 0.10 * max(0.0, v_to_tgt - 0.40)
                    fwd_hit = (v_rob_along > 0.10) and (
                        s_along + 0.55 * v_rob_along >= -(r_box + 0.18)
                    )

                    if (
                        (stepped and err_dist <= coast_align + 0.03)
                        or fwd_hit
                        or (box_speed > 0.045)
                        or (move_dt >= 2.2)
                    ):
                        state["align_moving"] = False
                        state["align_settling"] = True
                        state["align_settle_t0"] = t
                        state["align_retries"] += 1
                        if state["align_retries"] >= 5:
                            enter_orbit(reset_side=True)
                        cmd_vel = [0.0, 0.0]
                    else:
                        cmd_vel = [float(0.40 * dir_tgt[0]), float(0.40 * dir_tgt[1])]

    elif mode == "PUSH":
        cmd_heading = push_yaw
        push_dt = t - state["push_t0"]

        if float(np.linalg.norm(box_xy - state["push_prog_box"])) >= 0.06:
            state["push_prog_t"] = t
            state["push_prog_box"] = box_xy.copy()

        coast_pred = _predict_push_coast(
            v_rob_along, v_box_along, state["brake_bias"]
        )
        should_brake = (
            push_dt >= 0.20
            and (v_rob_along > 0.10 or v_box_along > 0.05)
            and dist_goal <= coast_pred
        )
        misaligned = (
            abs(s_lat) > 0.20
            or (abs(s_lat) > 0.15 and dist_goal < 0.45)
            or s_along > -(r_box + 0.02)
            or abs(yaw_err) > 0.55
        )
        stalled = (push_dt > 4.0) and ((t - state["push_prog_t"]) > 3.5)

        if should_brake:
            state["brake_snap"] = (
                box_xy.copy(),
                u.copy(),
                v_rob_along,
                v_box_along,
                coast_pred,
            )
            enter_settle()
            cmd_vel = [0.0, 0.0]
            cmd_heading = state["hold_yaw"]
        elif misaligned or stalled:
            enter_settle()
            cmd_vel = [0.0, 0.0]
            cmd_heading = state["hold_yaw"]
        else:
            v_fwd = 0.40 if dist_goal < 0.75 else 0.42
            v_lat_c = max(-0.16, min(0.16, -1.8 * s_lat - 0.35 * v_rob_lat))
            v_vec = v_fwd * u + v_lat_c * t_hat
            max_spd = 0.42 if dist_goal < 0.75 else 0.44
            spd = max(0.40, min(max_spd, float(np.linalg.norm(v_vec))))
            v_vec = _unit(v_vec) * spd
            cmd_vel = [float(v_vec[0]), float(v_vec[1])]

    elif mode == "NUDGE":
        cmd_heading = push_yaw
        ns = state["nudge_snap"]
        u0 = ns["u0"]
        box_moved = float(np.dot(box_xy - ns["box0"], u0))
        rem = float(np.dot(goal_xy - box_xy, u0))
        v_rob_u = float(np.dot(rob_vel, u0))
        v_box_u = float(np.dot(box_vel, u0))
        nudge_dt = t - ns["t0"]

        coast_pred = _predict_push_coast(v_rob_u, v_box_u, state["brake_bias"])
        box_started = (box_moved >= 0.012) or (v_box_u >= 0.05)
        close_vel = (v_rob_u >= 0.18) and (-(s_along) <= r_box + 0.32)
        tiny_done = (
            (ns["rem0"] <= 0.145)
            and (box_moved >= 0.025)
            and (rem <= max(0.085, coast_pred))
        )

        if dist_goal <= 0.093:
            enter_hold()
            cmd_vel = [0.0, 0.0]
            cmd_heading = state["hold_yaw"]
        elif (
            ((box_started or close_vel) and rem <= coast_pred)
            or tiny_done
            or abs(s_lat) > 0.19
            or s_along > -(r_box + 0.02)
            or nudge_dt >= 2.5
        ):
            if v_rob_u > 0.15:
                state["brake_snap"] = (
                    box_xy.copy(),
                    u0.copy(),
                    v_rob_u,
                    v_box_u,
                    coast_pred,
                )
            enter_settle()
            cmd_vel = [0.0, 0.0]
            cmd_heading = state["hold_yaw"]
        else:
            v_lat_c = max(-0.12, min(0.12, -1.5 * s_lat - 0.30 * v_rob_lat))
            v_vec = _unit(0.40 * u + v_lat_c * t_hat) * 0.40
            cmd_vel = [float(v_vec[0]), float(v_vec[1])]

    return {
        "base_velocity": [float(cmd_vel[0]), float(cmd_vel[1])],
        "heading": float(_wrap_pi(cmd_heading)),
        "left_hand": hand_l,
        "right_hand": hand_r,
        "posture": "stand",
    }, state
