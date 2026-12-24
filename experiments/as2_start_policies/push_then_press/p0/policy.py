import math
import numpy as np


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _obb_axes(yaw):
    return math.cos(yaw), math.sin(yaw)


def _dist_and_normal_point_obb(px, py, obb):
    cx, cy = float(obb["center"][0]), float(obb["center"][1])
    hx, hy = float(obb["half_size"][0]), float(obb["half_size"][1])
    c, s = _obb_axes(float(obb["yaw"]))
    dx = px - cx
    dy = py - cy
    lx = c * dx + s * dy
    ly = -s * dx + c * dy

    qx = abs(lx) - hx
    qy = abs(ly) - hy
    if qx > 0.0 or qy > 0.0:
        ox = qx if qx > 0.0 else 0.0
        oy = qy if qy > 0.0 else 0.0
        dist = math.hypot(ox, oy)
        if dist < 1e-9:
            nlx, nly = 1.0, 0.0
        else:
            nlx = (ox / dist) * (1.0 if lx >= 0.0 else -1.0)
            nly = (oy / dist) * (1.0 if ly >= 0.0 else -1.0)
    else:
        if qx > qy:
            dist = qx
            nlx = 1.0 if lx >= 0.0 else -1.0
            nly = 0.0
        else:
            dist = qy
            nlx = 0.0
            nly = 1.0 if ly >= 0.0 else -1.0

    nx = nlx * c - nly * s
    ny = nlx * s + nly * c
    return dist, nx, ny


def _dist_point_aabb(lx, ly, hx, hy):
    ox = abs(lx) - hx
    oy = abs(ly) - hy
    if ox < 0.0:
        ox = 0.0
    if oy < 0.0:
        oy = 0.0
    return math.hypot(ox, oy)


def _dist_point_segment(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _seg_intersects_aabb(ax, ay, bx, by, hx, hy):
    tmin = 0.0
    tmax = 1.0
    for a, b, h in ((ax, bx, hx), (ay, by, hy)):
        d = b - a
        if abs(d) < 1e-12:
            if a < -h or a > h:
                return False
        else:
            inv_d = 1.0 / d
            t1 = (-h - a) * inv_d
            t2 = (h - a) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _dist_seg_obb(ax, ay, bx, by, obb):
    cx, cy = float(obb["center"][0]), float(obb["center"][1])
    hx, hy = float(obb["half_size"][0]), float(obb["half_size"][1])
    c, s = _obb_axes(float(obb["yaw"]))
    alx = c * (ax - cx) + s * (ay - cy)
    aly = -s * (ax - cx) + c * (ay - cy)
    blx = c * (bx - cx) + s * (by - cy)
    bly = -s * (bx - cx) + c * (by - cy)
    if _seg_intersects_aabb(alx, aly, blx, bly, hx, hy):
        return 0.0
    return min(
        _dist_point_aabb(alx, aly, hx, hy),
        _dist_point_aabb(blx, bly, hx, hy),
        _dist_point_segment(hx, hy, alx, aly, blx, bly),
        _dist_point_segment(hx, -hy, alx, aly, blx, bly),
        _dist_point_segment(-hx, hy, alx, aly, blx, bly),
        _dist_point_segment(-hx, -hy, alx, aly, blx, bly),
    )


def _segment_clear(ax, ay, bx, by, obstacles):
    for obb, margin in obstacles:
        if _dist_seg_obb(ax, ay, bx, by, obb) < margin:
            return False
    return True


def _point_clear(px, py, obstacles):
    for obb, margin in obstacles:
        d, _, _ = _dist_and_normal_point_obb(px, py, obb)
        if d < margin:
            return False
    return True


def _plan_path_once(sx, sy, gx, gy, obstacles):
    if _segment_clear(sx, sy, gx, gy, obstacles):
        return [(gx, gy)]

    nodes = [(sx, sy), (gx, gy)]
    for obb, margin in obstacles:
        cx, cy = float(obb["center"][0]), float(obb["center"][1])
        hx, hy = float(obb["half_size"][0]), float(obb["half_size"][1])
        c, s = _obb_axes(float(obb["yaw"]))
        r = margin + 0.06
        local_pts = (
            (hx + r, hy + r),
            (hx + r, -(hy + r)),
            (-(hx + r), hy + r),
            (-(hx + r), -(hy + r)),
            (hx + r, 0.0),
            (-(hx + r), 0.0),
            (0.0, hy + r),
            (0.0, -(hy + r)),
        )
        for lx, ly in local_pts:
            wx = cx + lx * c - ly * s
            wy = cy + lx * s + ly * c
            if _point_clear(wx, wy, obstacles):
                nodes.append((wx, wy))

    n = len(nodes)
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
        if u == -1 or u == 1:
            break
        visited[u] = True
        ux, uy = nodes[u]
        for v in range(n):
            if visited[v]:
                continue
            vx, vy = nodes[v]
            w = math.hypot(vx - ux, vy - uy)
            if dist[u] + w >= dist[v]:
                continue
            if _segment_clear(ux, uy, vx, vy, obstacles):
                dist[v] = dist[u] + w
                prev[v] = u

    if prev[1] == -1:
        return None

    path = []
    cur = 1
    while cur != 0 and cur != -1:
        path.append(nodes[cur])
        cur = prev[cur]
    path.reverse()
    return path


def _plan_path(sx, sy, gx, gy, panel_obb, panel_margin, box_obb=None, box_margin=0.0):
    obs_list = [(panel_obb, panel_margin)]
    if box_obb is not None and box_margin > 0.0:
        obs_list.append((box_obb, box_margin))

    path = _plan_path_once(sx, sy, gx, gy, obs_list)
    if path is not None:
        return path

    # Retry with relaxed box margin if box+panel pinch off a corridor
    if box_obb is not None and box_margin > 0.0:
        path = _plan_path_once(sx, sy, gx, gy, [(panel_obb, max(0.45, panel_margin - 0.04)), (box_obb, 0.24)])
        if path is not None:
            return path
        path = _plan_path_once(sx, sy, gx, gy, [(panel_obb, max(0.45, panel_margin - 0.04))])
        if path is not None:
            return path

    # Retry with slightly relaxed panel margin
    path = _plan_path_once(sx, sy, gx, gy, [(panel_obb, max(0.40, panel_margin - 0.08))])
    if path is not None:
        return path

    return [(gx, gy)]


def _world_to_pelvis(pw, r_pos, r_yaw):
    dx = pw[0] - r_pos[0]
    dy = pw[1] - r_pos[1]
    dz = pw[2] - r_pos[2]
    c = math.cos(r_yaw)
    s = math.sin(r_yaw)
    return [c * dx + s * dy, -s * dx + c * dy, dz]


def _clamp_hand(p, side):
    x = max(0.15, min(0.40, float(p[0])))
    z = max(-0.15, min(0.28, float(p[2])))
    if side == "left":
        y = max(-0.05, min(0.35, float(p[1])))
    else:
        y = max(-0.35, min(0.05, float(p[1])))
    return [x, y, z]


def _choose_box_waypoint(bx, by, gx, gy, panel_obb):
    # Plan a collision-free path for the box around the panel
    panel_box_margin = 0.56
    d_p, nx, ny = _dist_and_normal_point_obb(bx, by, panel_obb)
    if d_p < panel_box_margin - 0.02:
        # Box is close to panel; first push it away from panel
        return bx + 0.50 * nx, by + 0.50 * ny, False

    path = _plan_path_once(bx, by, gx, gy, [(panel_obb, panel_box_margin)])
    if path is None:
        path = _plan_path_once(bx, by, gx, gy, [(panel_obb, 0.42)])
    if path is None or len(path) == 0:
        return gx, gy, True

    wx, wy = path[0]
    is_final = (len(path) == 1 and math.hypot(wx - gx, wy - gy) < 1e-3)
    if not is_final and math.hypot(wx - bx, wy - by) < 0.25 and len(path) > 1:
        wx, wy = path[1]
        is_final = (len(path) == 2 and math.hypot(wx - gx, wy - gy) < 1e-3)
    return wx, wy, is_final


def _choose_push_dir_and_behind(bx, by, wx, wy, panel_obb, d_behind=0.70):
    dx = wx - bx
    dy = wy - by
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = dx / dist, dy / dist

    # Check if behind-box staging point is clear of the panel; if not, angle the push
    base_ang = math.atan2(uy, ux)
    cand_offsets = (0.0, 0.45, -0.45, 0.9, -0.9, 1.35, -1.35, 1.8, -1.8, 2.4, -2.4, math.pi)
    best = None
    for off in cand_offsets:
        ang = base_ang + off
        cux, cuy = math.cos(ang), math.sin(ang)
        px = bx - d_behind * cux
        py = by - d_behind * cuy
        dp, _, _ = _dist_and_normal_point_obb(px, py, panel_obb)
        # Also ensure pushing along (cux, cuy) does not drive the box straight into the panel
        fx = bx + 0.35 * cux
        fy = by + 0.35 * cuy
        df, _, _ = _dist_and_normal_point_obb(fx, fy, panel_obb)
        if dp >= 0.50 and df >= 0.40:
            return cux, cuy, px, py, (abs(off) < 1e-3)
        score = min(dp, df + 0.08) - 0.05 * abs(off)
        if best is None or score > best[0]:
            best = (score, cux, cuy, px, py, abs(off) < 1e-3)

    _, cux, cuy, px, py, aligned_to_wp = best
    return cux, cuy, px, py, aligned_to_wp


def _navigate_to(rx, ry, rvx, rvy, ryaw, tx, ty, panel_obb, panel_margin,
                 box_obb=None, box_margin=0.0, speed=0.65,
                 pre_align_yaw=None, pre_align_dist=0.45):
    # Escape if currently inside panel safety margin
    dp, pnx, pny = _dist_and_normal_point_obb(rx, ry, panel_obb)
    if dp < panel_margin - 0.04:
        return 0.45 * pnx, 0.45 * pny, ryaw

    # Escape if currently inside box safety margin (when avoiding box)
    if box_obb is not None and box_margin > 0.0:
        db, bnx, bny = _dist_and_normal_point_obb(rx, ry, box_obb)
        if db < box_margin - 0.05:
            # Make sure escaping box doesn't move straight into panel
            if dp < panel_margin + 0.12 and (bnx * pnx + bny * pny) < -0.3:
                # Slide tangentially along panel normal + box normal
                ex = bnx + pnx
                ey = bny + pny
                en = math.hypot(ex, ey)
                if en > 1e-4:
                    return 0.45 * ex / en, 0.45 * ey / en, ryaw
                return 0.45 * pnx, 0.45 * pny, ryaw
            return 0.45 * bnx, 0.45 * bny, ryaw

    path = _plan_path(rx, ry, tx, ty, panel_obb, panel_margin, box_obb, box_margin)
    wx, wy = path[0]
    if len(path) > 1 and math.hypot(wx - rx, wy - ry) < 0.20:
        wx, wy = path[1]

    dx = wx - rx
    dy = wy - ry
    dist_wp = math.hypot(dx, dy)
    dist_goal = math.hypot(tx - rx, ty - ry)

    if dist_wp < 1e-5:
        return 0.0, 0.0, (pre_align_yaw if pre_align_yaw is not None else ryaw)

    ux = dx / dist_wp
    uy = dy / dist_wp

    # Slow down near obstacles or near final target
    spd = speed
    if dp < panel_margin + 0.25 or dist_goal < 0.65:
        spd = min(spd, 0.48)
    if dist_goal < 0.35:
        spd = 0.40

    # Extra panel repulsion guard if velocity points into panel while close
    if dp < panel_margin + 0.08 and (ux * pnx + uy * pny) < 0.0:
        dot_n = ux * pnx + uy * pny
        ux -= dot_n * pnx
        uy -= dot_n * pny
        ux += 0.25 * pnx
        uy += 0.25 * pny
        un = math.hypot(ux, uy)
        if un > 1e-5:
            ux /= un
            uy /= un
        else:
            ux, uy = pnx, pny

    if pre_align_yaw is not None and dist_goal < pre_align_dist and len(path) == 1:
        heading = pre_align_yaw
    else:
        heading = math.atan2(uy, ux)

    return spd * ux, spd * uy, heading


def policy(obs, state):
    t = float(obs["t"])
    prev_t = state.get("prev_t", t - 0.1)
    dt = max(0.0, min(0.2, t - prev_t))
    if dt <= 0.0:
        dt = 0.1
    state["prev_t"] = t

    robot = obs["robot"]
    r_pos = robot["pos"]
    rx, ry, rz = float(r_pos[0]), float(r_pos[1]), float(r_pos[2])
    ryaw = float(robot["yaw"])
    rvx, rvy = float(robot["lin_vel"][0]), float(robot["lin_vel"][1])
    rob_speed = math.hypot(rvx, rvy)

    box = obs["box"]
    bx, by, bz_box = float(box["center"][0]), float(box["center"][1]), float(box["center"][2])
    bvx, bvy = float(box["lin_vel"][0]), float(box["lin_vel"][1])
    box_speed = math.hypot(bvx, bvy)

    gx, gy = float(obs["goal"]["pos"][0]), float(obs["goal"]["pos"][1])
    panel = obs["panel"]

    btn = obs["button"]
    btn_pos = [float(btn["pos"][0]), float(btn["pos"][1]), float(btn["pos"][2])]
    bnx, bny = float(btn["normal"][0]), float(btn["normal"][1])
    bn_len = math.hypot(bnx, bny)
    if bn_len < 1e-6:
        bnx, bny = 1.0, 0.0
    else:
        bnx /= bn_len
        bny /= bn_len
    btn_pressed = bool(btn["pressed"])

    # Initialize persistent state
    if "mode" not in state:
        state["mode"] = "NAV_TO_PUSH"
        state["mode_t"] = 0.0
        state["box_in_goal_t"] = 0.0
        state["box_done"] = False
        state["cmd_posture"] = "stand"
        state["brake_lead"] = 0.10
        state["last_push_dir"] = None
        state["push_start_box"] = (bx, by)
        state["push_progress_t"] = t
        state["push_progress_box"] = (bx, by)
        state["btn_hand"] = None
        state["btn_d_target"] = None
        state["btn_posture"] = None
        state["btn_squat_h"] = 0.65
        state["approach_wait"] = 0.0
        state["approach_pulse"] = 0.0
        state["press_offset"] = 0.12
        state["press_hold_t"] = 0.0
        state["hand_int_err"] = [0.0, 0.0, 0.0]
        state["retry_count"] = 0

    def set_mode(new_mode):
        if state["mode"] != new_mode:
            state["mode"] = new_mode
            state["mode_t"] = 0.0
            if new_mode == "PUSH_BOX":
                state["push_start_box"] = (bx, by)
                state["push_progress_t"] = t
                state["push_progress_box"] = (bx, by)
            elif new_mode == "APPROACH_BUTTON":
                state["approach_wait"] = 0.0
                state["approach_pulse"] = 0.0
            elif new_mode == "ALIGN_HAND":
                state["hand_int_err"] = [0.0, 0.0, 0.0]
                state["press_offset"] = 0.12
                state["press_hold_t"] = 0.0
            elif new_mode == "PRESS_HAND":
                state["press_offset"] = 0.12
                state["press_hold_t"] = 0.0

    state["mode_t"] += dt

    # Default action values
    vx, vy = 0.0, 0.0
    heading = ryaw
    left_hand = None
    right_hand = None
    posture = "stand"
    squat_height = None

    dist_bg = math.hypot(gx - bx, gy - by)

    # Track box-in-goal hold timer continuously during Phase 1
    if not state["box_done"]:
        if dist_bg < 0.098:
            state["box_in_goal_t"] += dt
            if state["box_in_goal_t"] >= 1.30:
                state["box_done"] = True
                set_mode("NAV_TO_PRE_BUTTON")
        else:
            state["box_in_goal_t"] = 0.0

    # =========================================================================
    # PHASE 1: PUSH BOX TO GOAL AND HOLD FOR >= 1 s
    # =========================================================================
    if not state["box_done"]:
        wx, wy, is_final_wp = _choose_box_waypoint(bx, by, gx, gy, panel)
        ux, uy, pbx, pby, aligned_to_wp = _choose_push_dir_and_behind(bx, by, wx, wy, panel, d_behind=0.70)
        px_perp, py_perp = -uy, ux  # left of push direction
        push_yaw = math.atan2(uy, ux)

        # Robot position relative to box in push frame
        along = (rx - bx) * ux + (ry - by) * uy
        lat = (rx - bx) * px_perp + (ry - by) * py_perp
        yaw_err = _wrap_angle(push_yaw - ryaw)

        # If box is already inside goal radius, stop immediately and wait!
        if dist_bg < 0.096 and state["mode"] != "SETTLE_BOX":
            set_mode("SETTLE_BOX")

        mode = state["mode"]

        if mode == "RECOVER_BACK":
            # Back up briefly from box to unstick
            dp, pnx, pny = _dist_and_normal_point_obb(rx, ry, panel)
            db, bnx, bny = _dist_and_normal_point_obb(rx, ry, box)
            if dp < 0.48:
                vx, vy = 0.45 * pnx, 0.45 * pny
            else:
                vx, vy = 0.45 * bnx, 0.45 * bny
            heading = ryaw
            if db > 0.50 or state["mode_t"] > 0.8:
                set_mode("NAV_TO_PUSH")

        elif mode == "NAV_TO_PUSH":
            # Check if already well positioned behind the box
            dp_r, _, _ = _dist_and_normal_point_obb(rx, ry, panel)
            dist_behind = math.hypot(pbx - rx, pby - ry)
            if dp_r >= 0.46 and (dist_behind < 0.16 or (-0.95 < along < -0.38 and abs(lat) < 0.13)):
                set_mode("ALIGN_PUSH")
                vx, vy = 0.0, 0.0
                heading = push_yaw
            else:
                vx, vy, heading = _navigate_to(
                    rx, ry, rvx, rvy, ryaw, pbx, pby,
                    panel_obb=panel, panel_margin=0.52,
                    box_obb=box, box_margin=0.38,
                    speed=0.65, pre_align_yaw=push_yaw, pre_align_dist=0.50
                )

        elif mode == "ALIGN_PUSH":
            vx, vy = 0.0, 0.0
            heading = push_yaw
            dp_r, _, _ = _dist_and_normal_point_obb(rx, ry, panel)
            if dp_r < 0.44 or abs(lat) > 0.22 or along > -0.26 or along < -1.15:
                set_mode("NAV_TO_PUSH")
            elif abs(yaw_err) < 0.30 and rob_speed < 0.15:
                set_mode("PUSH_BOX")
                state["last_push_dir"] = (ux, uy)

        elif mode == "PUSH_BOX":
            dp_r, pnx, pny = _dist_and_normal_point_obb(rx, ry, panel)
            # Track box movement to detect stall and confirm contact
            box_moved_total = math.hypot(bx - state["push_start_box"][0], by - state["push_start_box"][1])
            if math.hypot(bx - state["push_progress_box"][0], by - state["push_progress_box"][1]) > 0.04:
                state["push_progress_box"] = (bx, by)
                state["push_progress_t"] = t

            # Compute signed distance to goal along push direction
            proj_dist = (gx - bx) * ux + (gy - by) * uy
            v_along = max(rvx * ux + rvy * uy, bvx * ux + bvy * uy, 0.0)
            contact_made = (box_moved_total > 0.015 or box_speed > 0.08 or along > -0.43)
            stop_thresh = max(0.082, state["brake_lead"] * max(0.75, v_along / 0.40))

            if dist_bg < 0.095:
                set_mode("SETTLE_BOX")
                vx, vy = 0.0, 0.0
                heading = ryaw
            elif is_final_wp and aligned_to_wp and contact_made and proj_dist <= stop_thresh:
                state["last_push_dir"] = (ux, uy)
                set_mode("SETTLE_BOX")
                vx, vy = 0.0, 0.0
                heading = ryaw
            elif dp_r < 0.44 and (ux * pnx + uy * pny) < 0.1:
                set_mode("RECOVER_BACK")
                vx, vy = 0.45 * pnx, 0.45 * pny
                heading = ryaw
            elif abs(lat) > 0.24 or along > -0.18 or along < -1.25 or abs(yaw_err) > 0.58:
                set_mode("NAV_TO_PUSH")
                vx, vy = 0.0, 0.0
                heading = push_yaw
            elif (t - state["push_progress_t"]) > 3.5:
                set_mode("RECOVER_BACK")
                vx, vy = 0.0, 0.0
                heading = ryaw
            else:
                # Lateral steering to keep box centered on push line
                lat_corr = max(-0.65, min(0.65, 2.8 * lat))
                vdx = ux - lat_corr * px_perp
                vdy = uy - lat_corr * py_perp
                vn = math.hypot(vdx, vdy)
                if vn > 1e-6:
                    vdx /= vn
                    vdy /= vn
                # Speed selection: moderate when far, slow & controlled near goal
                if is_final_wp and dist_bg < 0.85:
                    spd = 0.40
                elif abs(lat) < 0.09 and along > -0.65:
                    spd = 0.50
                else:
                    spd = 0.42
                vx, vy = spd * vdx, spd * vdy
                heading = push_yaw

        elif mode == "SETTLE_BOX":
            # Hold still and do not turn in place (turning swings legs and can bump box)
            vx, vy = 0.0, 0.0
            heading = ryaw
            if dist_bg >= 0.098:
                if (rob_speed < 0.06 and box_speed < 0.03 and state["mode_t"] >= 0.35) or state["mode_t"] > 1.1:
                    # Adapt brake_lead if we overshot or stopped short
                    if state["last_push_dir"] is not None:
                        lux, luy = state["last_push_dir"]
                        rem = (gx - bx) * lux + (gy - by) * luy
                        if rem < -0.095:
                            state["brake_lead"] = min(0.22, state["brake_lead"] + 0.035)
                        elif rem > 0.095:
                            state["brake_lead"] = max(0.05, state["brake_lead"] - 0.015)
                        state["last_push_dir"] = None

                    dp_r, _, _ = _dist_and_normal_point_obb(rx, ry, panel)
                    if dp_r >= 0.46 and -0.80 < along < -0.28 and abs(lat) < 0.14:
                        set_mode("ALIGN_PUSH")
                    else:
                        set_mode("NAV_TO_PUSH")

    # =========================================================================
    # PHASE 2: NAVIGATE TO PANEL AND PRESS BUTTON WITH HAND
    # =========================================================================
    else:
        # Facing direction when standing in front of button: -normal
        fwd_x, fwd_y = -bnx, -bny
        left_x, left_y = bny, -bnx  # robot's +y_pelvis when facing -normal
        btn_face_yaw = math.atan2(fwd_y, fwd_x)
        bz_btn = btn_pos[2]

        # Initialize button approach parameters once
        if state["btn_hand"] is None:
            # Choose posture based on button height
            if bz_btn >= 0.68:
                state["btn_posture"] = "stand"
                state["btn_d_target"] = 0.41
            elif bz_btn >= 0.47:
                state["btn_posture"] = "squat"
                state["btn_squat_h"] = max(0.57, min(0.72, bz_btn + 0.08))
                state["btn_d_target"] = 0.41
            else:
                state["btn_posture"] = "kneel"
                state["btn_d_target"] = 0.43

            # Choose left or right hand so robot body stays further from box (or closer to robot)
            d_t = state["btn_d_target"]
            p_r = (btn_pos[0] + d_t * bnx + 0.12 * left_x, btn_pos[1] + d_t * bny + 0.12 * left_y)
            p_l = (btn_pos[0] + d_t * bnx - 0.12 * left_x, btn_pos[1] + d_t * bny - 0.12 * left_y)
            db_r, _, _ = _dist_and_normal_point_obb(p_r[0], p_r[1], box)
            db_l, _, _ = _dist_and_normal_point_obb(p_l[0], p_l[1], box)
            if min(db_r, db_l) < 0.55:
                state["btn_hand"] = "right" if db_r >= db_l else "left"
            else:
                dr = math.hypot(p_r[0] - rx, p_r[1] - ry)
                dl = math.hypot(p_l[0] - rx, p_l[1] - ry)
                state["btn_hand"] = "right" if dr <= dl + 0.1 else "left"

        side = state["btn_hand"]
        lat_sign = 1.0 if side == "right" else -1.0  # robot offset along left_vec so button is in front of shoulder
        d_target = state["btn_d_target"]

        p_stand_x = btn_pos[0] + d_target * bnx + lat_sign * 0.12 * left_x
        p_stand_y = btn_pos[1] + d_target * bny + lat_sign * 0.12 * left_y

        # Compute pre-approach waypoint safely outside panel margin and clear of box
        pre_d = 0.74
        p_pre_x = btn_pos[0] + pre_d * bnx + lat_sign * 0.12 * left_x
        p_pre_y = btn_pos[1] + pre_d * bny + lat_sign * 0.12 * left_y
        dp_pre, _, _ = _dist_and_normal_point_obb(p_pre_x, p_pre_y, panel)
        if dp_pre < 0.60:
            extra = 0.62 - dp_pre
            p_pre_x += extra * bnx
            p_pre_y += extra * bny

        # If box happens to sit right on P_pre, search a clear pre-approach point
        db_pre, _, _ = _dist_and_normal_point_obb(p_pre_x, p_pre_y, box)
        if db_pre < 0.44:
            for cand_d, cand_lat in ((0.74, -lat_sign * 0.12), (0.98, lat_sign * 0.12),
                                     (0.74, 0.35), (0.74, -0.35), (1.10, 0.0)):
                cx_t = btn_pos[0] + cand_d * bnx + cand_lat * left_x
                cy_t = btn_pos[1] + cand_d * bny + cand_lat * left_y
                dp_c, _, _ = _dist_and_normal_point_obb(cx_t, cy_t, panel)
                db_c, _, _ = _dist_and_normal_point_obb(cx_t, cy_t, box)
                if dp_c >= 0.56 and db_c >= 0.44:
                    p_pre_x, p_pre_y = cx_t, cy_t
                    break

        mode = state["mode"]
        yaw_err_btn = _wrap_angle(btn_face_yaw - ryaw)

        if mode == "NAV_TO_PRE_BUTTON":
            r_pred_x = rx + 0.22 * rvx
            r_pred_y = ry + 0.22 * rvy
            dist_pre = math.hypot(p_pre_x - rx, p_pre_y - ry)
            dist_pre_pred = math.hypot(p_pre_x - r_pred_x, p_pre_y - r_pred_y)
            if dist_pre < 0.15 or dist_pre_pred < 0.12:
                set_mode("FACE_BUTTON")
                vx, vy = 0.0, 0.0
                heading = btn_face_yaw
            else:
                # Avoid box while navigating unless box is right on top of P_pre
                db_pre_chk, _, _ = _dist_and_normal_point_obb(p_pre_x, p_pre_y, box)
                b_margin = 0.40 if db_pre_chk >= 0.42 else 0.0
                vx, vy, heading = _navigate_to(
                    rx, ry, rvx, rvy, ryaw, p_pre_x, p_pre_y,
                    panel_obb=panel, panel_margin=0.54,
                    box_obb=(box if b_margin > 0.0 else None), box_margin=b_margin,
                    speed=0.65, pre_align_yaw=btn_face_yaw, pre_align_dist=0.50
                )

        elif mode == "FACE_BUTTON":
            vx, vy = 0.0, 0.0
            heading = btn_face_yaw
            if abs(yaw_err_btn) < 0.12 and rob_speed < 0.06:
                set_mode("APPROACH_BUTTON")
            elif state["mode_t"] > 4.0 and abs(yaw_err_btn) < 0.20:
                set_mode("APPROACH_BUTTON")

        elif mode == "APPROACH_BUTTON":
            heading = btn_face_yaw
            d_curr = (rx - btn_pos[0]) * bnx + (ry - btn_pos[1]) * bny
            lat_err = (rx - p_stand_x) * left_x + (ry - p_stand_y) * left_y
            dp_curr, pnx, pny = _dist_and_normal_point_obb(rx, ry, panel)

            r_pred_x = rx + 0.25 * rvx
            r_pred_y = ry + 0.25 * rvy
            d_pred = (r_pred_x - btn_pos[0]) * bnx + (r_pred_y - btn_pos[1]) * bny
            lat_pred = (r_pred_x - p_stand_x) * left_x + (r_pred_y - p_stand_y) * left_y

            min_safe_d = 0.34 if state["btn_posture"] == "kneel" else 0.32

            if d_curr < min_safe_d or dp_curr < min_safe_d:
                # Too close to panel: step directly away along normal
                vx, vy = 0.40 * bnx, 0.40 * bny
                state["approach_wait"] = 0.35
                state["approach_pulse"] = 0.0
            elif (d_target - 0.05 <= d_curr <= d_target + 0.04 and abs(lat_err) <= 0.11
                  and rob_speed < 0.06 and abs(yaw_err_btn) < 0.14):
                vx, vy = 0.0, 0.0
                set_mode("PREPARE_POSTURE")
            elif state["mode_t"] > 5.5 and min_safe_d <= d_curr <= 0.47 and abs(lat_err) <= 0.16 and rob_speed < 0.08:
                vx, vy = 0.0, 0.0
                set_mode("PREPARE_POSTURE")
            elif state["approach_wait"] > 0.0:
                vx, vy = 0.0, 0.0
                state["approach_wait"] = max(0.0, state["approach_wait"] - dt)
            elif state["approach_pulse"] > 0.0:
                dx = p_stand_x - rx
                dy = p_stand_y - ry
                dn = math.hypot(dx, dy)
                if dn > 1e-4:
                    vx, vy = 0.40 * dx / dn, 0.40 * dy / dn
                else:
                    vx, vy = 0.0, 0.0
                state["approach_pulse"] = max(0.0, state["approach_pulse"] - dt)
                if state["approach_pulse"] <= 0.0:
                    state["approach_wait"] = 0.45
            elif (d_target - 0.04 <= d_pred <= d_target + 0.03 and abs(lat_pred) <= 0.09):
                vx, vy = 0.0, 0.0
                state["approach_wait"] = 0.45
            else:
                dx = p_stand_x - rx
                dy = p_stand_y - ry
                dist_st = math.hypot(dx, dy)
                if dist_st < 0.18:
                    # Short pulse for fine adjustment
                    vx, vy = 0.40 * dx / max(dist_st, 1e-5), 0.40 * dy / max(dist_st, 1e-5)
                    state["approach_pulse"] = 0.10 if dist_st > 0.12 else 0.0
                    state["approach_wait"] = 0.45 if dist_st <= 0.12 else 0.0
                else:
                    # Guard against clipping panel if approaching from an angle
                    if d_curr < d_target + 0.02 and abs(lat_err) > 0.15:
                        vx, vy = 0.40 * bnx, 0.40 * bny
                    else:
                        vx, vy = 0.40 * dx / dist_st, 0.40 * dy / dist_st

        elif mode == "PREPARE_POSTURE":
            vx, vy = 0.0, 0.0
            heading = btn_face_yaw
            des_p = state["btn_posture"]
            if rob_speed < 0.06:
                posture = des_p
                if posture == "squat":
                    squat_height = state["btn_squat_h"]

            ready = False
            if posture == "stand" and rz > 0.72 and rob_speed < 0.06 and state["mode_t"] >= 0.25:
                ready = True
            elif posture == "squat" and abs(rz - state["btn_squat_h"]) < 0.04 and state["mode_t"] >= 0.5:
                ready = True
            elif posture == "kneel" and rz < 0.55 and state["mode_t"] >= 0.7:
                ready = True
            elif state["mode_t"] >= 1.6:
                ready = True

            if ready:
                set_mode("ALIGN_HAND")

        elif mode in ("ALIGN_HAND", "PRESS_HAND"):
            vx, vy = 0.0, 0.0
            heading = btn_face_yaw
            posture = state["btn_posture"]
            if posture == "squat":
                squat_height = state["btn_squat_h"]

            hand_key = "left_hand" if side == "left" else "right_hand"
            hand_w = robot[hand_key]["world"]
            hx_w, hy_w, hz_w = float(hand_w[0]), float(hand_w[1]), float(hand_w[2])

            if mode == "ALIGN_HAND":
                offset = 0.12
            else:
                if not btn_pressed:
                    state["press_offset"] = max(-0.055, state["press_offset"] - 0.015)
                offset = state["press_offset"]

            wt = [btn_pos[0] + offset * bnx, btn_pos[1] + offset * bny, btn_pos[2]]
            p_cmd = _world_to_pelvis(wt, r_pos, ryaw)

            # Closed-loop tangent-plane error correction (keep hand centered on button)
            ewx = wt[0] - hx_w
            ewy = wt[1] - hy_w
            ewz = wt[2] - hz_w
            en_dot = ewx * bnx + ewy * bny
            # Tangent error in world frame (perpendicular to button normal)
            etx = ewx - en_dot * bnx
            ety = ewy - en_dot * bny
            etz = ewz
            err_yz = math.hypot(math.hypot(etx, ety), etz)

            c_r, s_r = math.cos(ryaw), math.sin(ryaw)
            ep_x = c_r * etx + s_r * ety
            ep_y = -s_r * etx + c_r * ety
            ep_z = etz

            ie = state["hand_int_err"]
            ie[0] = max(-0.03, min(0.03, ie[0] + 0.12 * ep_x))
            ie[1] = max(-0.05, min(0.05, ie[1] + 0.18 * ep_y))
            ie[2] = max(-0.05, min(0.05, ie[2] + 0.18 * ep_z))

            target_p = _clamp_hand([p_cmd[0] + ie[0], p_cmd[1] + ie[1], p_cmd[2] + ie[2]], side)
            if side == "left":
                left_hand = target_p
                right_hand = None
            else:
                right_hand = target_p
                left_hand = None

            if mode == "ALIGN_HAND":
                if (err_yz < 0.035 and abs(en_dot) < 0.06 and state["mode_t"] >= 0.4) or state["mode_t"] >= 1.2:
                    set_mode("PRESS_HAND")
            else:
                if btn_pressed:
                    state["press_hold_t"] += dt
                elif state["press_offset"] <= -0.054 or target_p[0] >= 0.399:
                    state["press_hold_t"] += dt
                    if state["press_hold_t"] >= 0.85:
                        # Diagnose failure and adjust for retry
                        state["retry_count"] += 1
                        z_diff = hz_w - btn_pos[2]
                        if z_diff > 0.045:
                            if state["btn_posture"] == "stand":
                                state["btn_posture"] = "squat"
                                state["btn_squat_h"] = max(0.57, min(0.72, bz_btn + 0.06))
                            elif state["btn_posture"] == "squat":
                                if state["btn_squat_h"] > 0.58:
                                    state["btn_squat_h"] = 0.57
                                else:
                                    state["btn_posture"] = "kneel"
                        elif z_diff < -0.045:
                            if state["btn_posture"] == "kneel":
                                state["btn_posture"] = "squat"
                                state["btn_squat_h"] = max(0.57, min(0.72, bz_btn + 0.08))
                            elif state["btn_posture"] == "squat":
                                state["btn_posture"] = "stand"
                        else:
                            min_d = 0.35 if state["btn_posture"] == "kneel" else 0.33
                            state["btn_d_target"] = max(min_d, state["btn_d_target"] - 0.04)
                        set_mode("RETRACT_RETRY")

        elif mode == "RETRACT_RETRY":
            vx, vy = 0.0, 0.0
            heading = btn_face_yaw
            if state["mode_t"] < 0.45:
                posture = state["btn_posture"]
                if posture == "squat":
                    squat_height = state["btn_squat_h"]
                wt = [btn_pos[0] + 0.14 * bnx, btn_pos[1] + 0.14 * bny, btn_pos[2]]
                target_p = _clamp_hand(_world_to_pelvis(wt, r_pos, ryaw), side)
                if side == "left":
                    left_hand = target_p
                    right_hand = None
                else:
                    right_hand = target_p
                    left_hand = None
            else:
                left_hand = None
                right_hand = None
                posture = "stand"
                if rz > 0.72 and rob_speed < 0.06 and state["mode_t"] >= 1.1:
                    set_mode("APPROACH_BUTTON")
                elif state["mode_t"] >= 2.2:
                    set_mode("APPROACH_BUTTON")

    # =========================================================================
    # GLOBAL SAFETY INVARIANTS (POSTURE / VELOCITY / CLAMPING)
    # =========================================================================
    if posture != "stand":
        vx, vy = 0.0, 0.0
        if state["cmd_posture"] == "stand" and rob_speed > 0.07:
            posture = "stand"
            squat_height = None
    else:
        if state["cmd_posture"] != "stand" or rz < 0.70:
            vx, vy = 0.0, 0.0

    # Ensure walking velocity obeys [0] or [0.4, 0.8] cleanly
    v_mag = math.hypot(vx, vy)
    if v_mag < 0.05:
        vx, vy = 0.0, 0.0
    else:
        v_clamped = max(0.40, min(0.75, v_mag))
        vx = vx * (v_clamped / v_mag)
        vy = vy * (v_clamped / v_mag)

    state["cmd_posture"] = posture

    action = {
        "base_velocity": [float(vx), float(vy)],
        "heading": float(_wrap_angle(heading)),
        "left_hand": left_hand,
        "right_hand": right_hand,
        "posture": posture,
    }
    if posture == "squat" and squat_height is not None:
        action["squat_height"] = float(max(0.57, min(0.72, squat_height)))

    return action, state
