"""Physical-event extractor: one episode log -> structured, LLM-readable failure signatures.

Input: RobotAPI.episode_log() (states at 50 Hz sim time, commands on change, reset info)
and the task spec (tasks/specs.py). Output (extract()):
  outcome   success | fall | timeout | incomplete, with time
  events    list of dicts {type, severity (failure|warning|info), t, t_end, ...details},
            times in sim seconds since the episode start
  metrics   scalar summaries (path length, max tilt, min clearance, task progress)
  summary   <= 200-word text built only from the events

Deterministic. Thresholds are calibrated on scripted runs (E2 and E3, docs/REPRODUCE.md;
nominal walking: tilt <= 15 deg; squat/kneel <= 18 deg; kneel pelvis >= 0.48 m).

  python3 events.py EPISODE.json [--spec-in-meta]   # prints the summary and events
"""
import bisect, json, math, re, sys

if __package__ in (None, ""):
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tasks.specs import link_group, HANDS

TILT_WARN = 25.0          # deg, balance loss (nominal max 18)
TILT_FALL = 45.0
Z_FALL = 0.40             # m, pelvis
FALL_LINKS = {"torso", "left_arm", "right_arm", "left_hand", "right_hand"}  # on floor = fall
COLLISION_N = 20.0        # N, above this a contact is a collision, below it a brush
COLLISION_S = 0.30        # s, ... or if it lasts longer than this
GAP = 0.10                # s, contact gaps shorter than this are merged
CLAMP_M = 0.01            # m, workspace clamp worth reporting
TURN_MIN = math.radians(10)
HEADING_WARN = math.radians(5)
STOP_V = 0.05             # m/s, considered stopped
MOVING = ("slow", "walk")


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tilt_dir(q, yaw):
    """Direction the pelvis leans, in the heading frame: forward/backward/left/right."""
    w, x, y, z = q
    zx, zy = 2 * (x * z + w * y), 2 * (y * z - w * x)       # pelvis z axis, world xy
    f = math.cos(yaw) * zx + math.sin(yaw) * zy
    l = -math.sin(yaw) * zx + math.cos(yaw) * zy
    return ("forward" if f > 0 else "backward") if abs(f) >= abs(l) else ("left" if l > 0 else "right")


def _intervals(flags, ts, gap=GAP, min_len=0.0):
    out, start, last = [], None, None
    for f, t in zip(flags, ts):
        if f:
            if start is None:
                start = t
            last = t
        elif start is not None and t - last > gap:
            if last - start >= min_len:
                out.append((start, last))
            start = None
    if start is not None and last - start >= min_len:
        out.append((start, last))
    return out


class _Cmd:
    """Command active at a given wall time."""
    def __init__(self, commands):
        self.c = commands
        self.t = [c["wall"] for c in commands]

    def at(self, wall):
        i = bisect.bisect_right(self.t, wall) - 1
        return self.c[i] if i >= 0 else (self.c[0] if self.c else {})


def _clamped_hands(req, sent):
    """The hands whose target was moved by the clamp in one command. req: left xyz + right xyz as asked for;
    sent: left xyz + quaternion + right xyz + quaternion as sent."""
    out = []
    for hand, r, s in (("left", req[:3], sent[:3]), ("right", req[3:6], sent[7:10])):
        if math.dist(r, s) > CLAMP_M:
            out.append(dict(hand=hand, requested=[round(v, 2) for v in r], applied=[round(v, 2) for v in s]))
    return out


def _permitted(spec, group, obj, posture):
    for g, o in spec.get("permitted", []):
        if o == obj and (g == "*" or g == group):
            return True
    for p, g, o in spec.get("posture_permitted", []):
        if p == posture and g == group and o == obj:
            return True
    return False


def _nominal_self(a, b):
    ga, gb = sorted((link_group(a), link_group(b)))
    legs = {"left_leg", "right_leg", "left_foot", "right_foot"}
    if ga in legs and gb in legs:
        return True                                   # ankles brushing while stepping
    side = lambda g: g.split("_")[0]
    hand_leg = ({ga, gb} & set(HANDS)) and ({ga, gb} & legs)
    return bool(hand_leg and side(ga) == side(gb))   # hanging hand on its own hip


def _wall_clearance(st, wall, half):
    """Distance from the pelvis to the wall's footprint (m), and the nearest face."""
    from tasks.scene import WALL_HALF
    hx, hy = half or WALL_HALF[:2]
    c, s = math.cos(wall["yaw"]), math.sin(wall["yaw"])
    dx, dy = st["pos"][0] - wall["pos"][0], st["pos"][1] - wall["pos"][1]
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    ox, oy = max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0)
    face = ("+x" if lx > 0 else "-x") if ox >= oy else ("+y" if ly > 0 else "-y")
    return math.hypot(ox, oy), face


def extract(log, spec=None):
    spec = spec or log.get("meta", {}).get("spec") or {}
    S = log["states"]
    cmds = _Cmd(log["commands"])
    ev, metrics = [], {}
    if not S:
        return dict(outcome=dict(result="no_data"), events=[], metrics={}, summary="No states.")

    # --- truncate at the sim's built-in fall reset (it teleports and restarts time) ---
    end = len(S)
    for i in range(1, len(S)):
        if S[i].get("fall_reset") or S[i]["sim_t"] < S[i - 1]["sim_t"] - 1e-6:
            end = i; break
    S = S[:end]
    t0 = S[0]["sim_t"]
    T = [s["sim_t"] - t0 for s in S]
    posture = [cmds.at(s["wall"]).get("mode", "idle") for s in S]
    pose = lambda i: dict(x=round(S[i]["pos"][0], 2), y=round(S[i]["pos"][1], 2),
                          yaw_deg=round(math.degrees(S[i]["yaw"]), 0))

    def speed(i, win=0.5):
        """Planar base speed over the preceding win s (instantaneous pelvis velocity
        sways with the gait: up to 1.35 m/s while walking at 0.8)."""
        k = max(0, bisect.bisect_left(T, T[i] - win))
        if k >= i:
            return math.hypot(*S[i]["lin_vel"][:2])
        return math.dist(S[i]["pos"][:2], S[k]["pos"][:2]) / (T[i] - T[k])

    # --- fall ----------------------------------------------------------------------
    fall_i = None
    for i, s in enumerate(S):
        on_floor = {link_group(b) for b in s.get("floor_contacts", [])}
        if s["tilt_deg"] > TILT_FALL or s["pos"][2] < Z_FALL or (on_floor & FALL_LINKS):
            fall_i = i; break
    t_fall = T[fall_i] if fall_i is not None else None

    # --- balance loss (tilt above nominal) -----------------------------------------
    for a, b in _intervals([s["tilt_deg"] > TILT_WARN for s in S], T, min_len=0.1):
        ia = T.index(a)
        ended = t_fall is not None and a <= t_fall <= b + 2.0
        seg = [S[k]["tilt_deg"] for k in range(len(T)) if a <= T[k] <= b]
        ev.append(dict(type="balance_loss", severity="failure" if ended else "warning",
                       t=round(a, 2), t_end=round(b, 2), max_tilt_deg=round(max(seg), 1),
                       lean=_tilt_dir(S[ia]["quat"], S[ia]["yaw"]),
                       commanded_mode=posture[ia], ended_in_fall=ended, pose=pose(ia)))

    # --- environment contacts ----------------------------------------------------------
    pairs = {}
    for s in S:
        for body, obj, f in s.get("contacts", []):
            pairs.setdefault((link_group(body), obj), None)
    contact_events = []
    for (grp, obj) in pairs:
        flags, force, links = [], [], {}
        for s in S:
            hit = [(b, f) for b, o, f in s.get("contacts", []) if o == obj and link_group(b) == grp]
            flags.append(bool(hit)); force.append(sum(f for _, f in hit))
            for b, f in hit:
                links[b] = max(links.get(b, 0.0), f)
        for a, b in _intervals(flags, T):
            ia = T.index(a)
            if t_fall is not None and a > t_fall + 0.05:
                continue                                  # consequence of the fall
            seg = [force[k] for k in range(len(T)) if a <= T[k] <= b]
            perm = _permitted(spec, grp, obj, posture[ia])
            d = dict(t=round(a, 2), t_end=round(b, 2), duration=round(b - a + 0.02, 2),
                     link_group=grp, object=obj, links=sorted(links, key=links.get, reverse=True)[:3],
                     max_force_N=round(max(seg), 1), pose=pose(ia),
                     base_speed=round(speed(ia), 2),
                     commanded_mode=posture[ia])
            if obj == "wall" and S[ia].get("objects", {}).get("wall"):
                cl, face = _wall_clearance(S[ia], S[ia]["objects"]["wall"], None)
                d.update(pelvis_to_wall_m=round(cl, 2), wall_face=face)
            if perm:
                d.update(type="task_contact", severity="info")
            else:
                hard = d["max_force_N"] > COLLISION_N or d["duration"] > COLLISION_S
                d.update(type="unwanted_contact", severity="failure" if hard else "warning",
                         kind="collision" if hard else "brush")
            contact_events.append(d)
    ev += contact_events

    # --- self contacts outside the nominal set --------------------------------------
    sp = {}
    for k, s in enumerate(S):
        for a_, b_ in s.get("self_contacts", []):
            if not _nominal_self(a_, b_):
                sp.setdefault((a_, b_), []).append(k)
    for (a_, b_), ks in sp.items():
        fl = [False] * len(S)
        for k in ks:
            fl[k] = True
        for a, b in _intervals(fl, T):
            if t_fall is not None and a > t_fall:
                continue
            ev.append(dict(type="self_contact", severity="warning", t=round(a, 2), t_end=round(b, 2),
                           links=[a_, b_], commanded_mode=posture[T.index(a)]))

    # --- fall event with context ---------------------------------------------------
    if fall_i is not None:
        s = S[fall_i]
        first_floor = None
        for k in range(fall_i, len(S)):
            fb = [b for b in S[k].get("floor_contacts", []) if link_group(b) in FALL_LINKS | {"left_leg", "right_leg"}]
            if fb:
                first_floor = fb[0]; break
        k0 = max(0, bisect.bisect_left(T, T[fall_i] - 1.0))
        pre = [e for e in ev if e["type"] in ("unwanted_contact", "self_contact", "balance_loss")
               and t_fall - 2.0 <= e["t"] <= t_fall]
        ev.append(dict(type="fall", severity="failure", t=round(t_fall, 2),
                       trigger=("tilt" if s["tilt_deg"] > TILT_FALL else
                                "height" if s["pos"][2] < Z_FALL else "body_on_floor"),
                       lean=_tilt_dir(s["quat"], s["yaw"]), first_floor_link=first_floor,
                       speed_1s_before=round(speed(k0), 2),
                       commanded_mode_1s_before=posture[k0], pose=pose(fall_i),
                       preceded_by=[f"{e['type']}:{e.get('object', e.get('lean', ''))}@{e['t']}" for e in pre]))

    # --- commands: workspace clamping, stops, heading -------------------------------
    C = log["commands"]
    state_wall = [s["wall"] for s in S]
    def idx_at(wall):
        return min(len(S) - 1, max(0, bisect.bisect_left(state_wall, wall)))
    clamp = [(c["wall"], c.get("clamp_m", 0.0), c.get("wrists_req"), c.get("wrists")) for c in C
             if c.get("clamp_m", 0.0) > CLAMP_M]
    if clamp:
        worst = max(clamp, key=lambda x: x[1])
        ev.append(dict(type="workspace_clamp", severity="warning", t=round(T[idx_at(clamp[0][0])], 2),
                       t_end=round(T[idx_at(clamp[-1][0])], 2), n_commands=len(clamp),
                       max_clamp_m=round(worst[1], 3), hands=_clamped_hands(worst[2], worst[3])))
    stops = []
    for prev, c in zip(C, C[1:]):
        if prev.get("mode") in MOVING and c.get("mode") not in MOVING:
            i = idx_at(c["wall"])
            if t_fall is not None and T[i] > t_fall:
                continue
            v0 = speed(i)
            nxt = next((n["wall"] for n in C if n["wall"] > c["wall"] and n.get("mode") in MOVING), None)
            j, still = i, None
            while j < len(S) and (nxt is None or S[j]["wall"] < nxt):
                if math.hypot(*S[j]["lin_vel"][:2]) < STOP_V:
                    still = still if still is not None else j
                    if T[j] - T[still] >= 0.3:
                        break
                else:
                    still = None
                j += 1
            j = min(j, len(S) - 1); k = still if still is not None else j
            stops.append(dict(type="stop_coast", severity="info", t=round(T[i], 2),
                              speed_at_stop=round(v0, 2),
                              coast_m=round(math.dist(S[i]["pos"][:2], S[k]["pos"][:2]), 2),
                              coast_s=round(T[k] - T[i], 2), settled=still is not None))
    ev += stops
    targets = [(c["wall"], c.get("psi_target")) for c in C if c.get("psi_target") is not None]
    turns = []
    for (w0, p0), (w1, p1), nxt in zip(targets, targets[1:], targets[2:] + [(None, None)]):
        if abs(_wrap(p1 - p0)) < TURN_MIN:
            continue
        hold_end = nxt[0] or S[-1]["wall"]
        i, j = idx_at(w1), idx_at(hold_end)
        if T[j] - T[i] < 1.0:
            continue
        k, since = i, None
        for k in range(i, j + 1):
            if abs(S[k]["ang_vel"][2]) < 0.1:
                since = since if since is not None else k
                if T[k] - T[since] >= 0.5:
                    break
            else:
                since = None
        if since is None or T[k] - T[since] < 0.5:
            continue
        err = _wrap(p1 - S[k]["yaw"])
        turns.append(dict(turn_deg=round(math.degrees(_wrap(p1 - p0)), 0),
                          residual_deg=round(math.degrees(err), 1), t=round(T[i], 2)))
    for tr in turns:
        if abs(math.radians(tr["residual_deg"])) > HEADING_WARN:
            ev.append(dict(type="heading_residual", severity="warning", **tr,
                           undershoot=tr["residual_deg"] * tr["turn_deg"] > 0))
    metrics["turns"] = turns

    # --- postures ----------------------------------------------------------------------
    for p in ("squat", "kneel"):
        for a, b in _intervals([m == p for m in posture], T):
            ev.append(dict(type="posture", severity="info", posture=p, t=round(a, 2), t_end=round(b, 2)))

    # --- task progress and success ------------------------------------------------------
    succ = spec.get("success") or {}
    t_success = None
    objs = [s.get("objects", {}) for s in S]
    t_gate, t_box, hand_presses = None, None, []
    ga, gb = objs[0].get("gate_a"), objs[0].get("gate_b")
    if ga and gb and ga.get("active") and gb.get("active"):
        from tasks.scene import GATE_HALF
        A, B = ga["pos"], gb["pos"]
        C = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
        L = math.dist(A, B); u = ((B[0] - A[0]) / L, (B[1] - A[1]) / L); nrm = (-u[1], u[0])
        gap_half = L / 2 - GATE_HALF[1]
        sd = [(st["pos"][0] - C[0]) * nrm[0] + (st["pos"][1] - C[1]) * nrm[1] for st in S]
        start_side = 1 if sd[0] >= 0 else -1
        crossed = None
        for k in range(1, len(S)):
            if sd[k] * start_side < 0 <= sd[k - 1] * start_side:
                crossed = k; break
        clear = [min(_wall_clearance(S[k], dict(pos=g["pos"], yaw=g["yaw"]), GATE_HALF[:2])[0]
                     for g in (ga, gb)) for k in range(len(S))]
        metrics["min_pelvis_to_gate_m"] = round(min(clear[:fall_i] if fall_i else clear), 3)
        if crossed is None:
            ev.append(dict(type="gate_not_reached", severity="failure", t=round(T[-1], 2),
                           min_dist_to_gate_line_m=round(min(abs(x) for x in sd), 2)))
        else:
            lat = (S[crossed]["pos"][0] - C[0]) * u[0] + (S[crossed]["pos"][1] - C[1]) * u[1]
            body = abs(math.degrees(_wrap(S[crossed]["yaw"] - math.atan2(nrm[1] * -start_side, nrm[0] * -start_side))))
            body = min(body, 180 - body)               # 0 = facing through the gap, 90 = sideways
            win = [clear[j] for j in range(len(S)) if abs(T[j] - T[crossed]) <= 1.0]
            if abs(lat) <= gap_half:
                t_gate = T[crossed]
                ev.append(dict(type="gate_passed", severity="info", t=round(T[crossed], 2),
                               body_angle_to_gate_deg=round(body, 0), lateral_offset_m=round(lat, 3),
                               gap_m=round(2 * gap_half, 2), min_pelvis_clearance_m=round(min(win), 3)))
            else:
                ev.append(dict(type="gate_bypassed", severity="failure", t=round(T[crossed], 2),
                               lateral_offset_m=round(lat, 2), gap_half_m=round(gap_half, 3)))
    btn = [o.get("button") for o in objs]
    if btn[0] and btn[0].get("active"):
        depth = [b["depth"] for b in btn]
        press = next((T[k] for k, b in enumerate(btn) if b["pressed"]), None)
        hd = []
        for k, s in enumerate(S):
            hd.append(min(math.dist(s["hands"][h]["world"], btn[k]["pos"]) for h in ("left", "right")))
        metrics.update(button_max_depth_mm=round(1000 * max(depth), 1),
                       hand_to_button_min_m=round(min(hd), 3), hand_to_button_final_m=round(hd[-1], 3))
        touched = [e for e in contact_events if e["object"] == "button" and e["type"] == "task_contact"]
        if press is not None:
            # Walk every press (rising edge of `pressed`) and attribute it to the link in
            # contact with the button within +-0.1 s (contacts flicker at 50 Hz), strongest
            # contact first. Success needs a press by a HAND; a bump by another body
            # part does not count.
            edges = [k for k, b_ in enumerate(btn) if b_["pressed"] and (k == 0 or not btn[k - 1]["pressed"])]
            for k in edges:
                near = [S[j] for j in range(len(S)) if abs(T[j] - T[k]) <= 0.1]
                cands = sorted(((f, link_group(bd)) for s_ in near for bd, o, f in s_.get("contacts", [])
                                if o == "button"), reverse=True)
                hand = next((g for f, g in cands if g in HANDS), None)
                who = hand or (cands[0][1] if cands else None)
                if hand:
                    if not hand_presses:
                        ev.append(dict(type="button_pressed", severity="info", t=round(T[k], 2), hand=hand,
                                       pose=pose(k)))
                    hand_presses.append(T[k])
                    if succ.get("type") == "button_pressed" and t_success is None:
                        t_success = T[k]
                    continue
                if hand_presses:
                    continue                    # body bumps after a valid press do not matter
                ev.append(dict(type="button_pressed_by_body" if who else "button_pressed_unattributed",
                               severity="failure" if who else "warning", t=round(T[k], 2), link_group=who,
                               depth_mm=round(1000 * btn[k]["depth"], 1), pose=pose(k)))
        elif touched:
            ev.append(dict(type="button_contact_no_press", severity="failure", t=touched[0]["t"],
                           max_depth_mm=metrics["button_max_depth_mm"],
                           needed_mm=10.0, max_force_N=max(e["max_force_N"] for e in touched)))
        elif succ.get("type") in ("button_pressed", "push_then_press"):
            ev.append(dict(type="target_not_reached", severity="failure", t=round(T[-1], 2),
                           target="button", min_hand_distance_m=metrics["hand_to_button_min_m"],
                           final_hand_distance_m=metrics["hand_to_button_final_m"]))
    if succ.get("via_gate") and t_success is not None and (t_gate is None or t_gate > t_success):
        ev.append(dict(type="pressed_without_gate", severity="failure", t=round(t_success, 2),
                       note="button pressed before going through the gap"))
        t_success = None
    box = [o.get("box") for o in objs]
    if box[0] and box[0].get("active"):
        goal = objs[0].get("goal", {}).get("pos")
        b0 = box[0]["pos"]
        disp = [math.dist(b["pos"][:2], b0[:2]) for b in box]
        metrics.update(box_displacement_m=round(disp[-1], 3), box_max_tilt_deg=round(max(b["tilt_deg"] for b in box), 1))
        if max(b["tilt_deg"] for b in box) > 30:
            k = next(k for k, b in enumerate(box) if b["tilt_deg"] > 30)
            ev.append(dict(type="box_tipped", severity="failure", t=round(T[k], 2)))
        if goal:
            gd = [math.dist(b["pos"][:2], goal) for b in box]
            metrics.update(box_goal_dist_start_m=round(gd[0], 3), box_goal_dist_min_m=round(min(gd), 3),
                           box_goal_dist_final_m=round(gd[-1], 3))
            tol, hold = succ.get("tol", 0.10), succ.get("hold", 1.0)
            for a, b in _intervals([g <= tol for g in gd], T, gap=0.0):
                if b - a >= hold:
                    t_box = a + hold; break
            if succ.get("type") == "box_at_goal":
                t_success = t_box
            if t_box is not None and succ.get("type") == "push_then_press":
                ev.append(dict(type="box_placed", severity="info", t=round(t_box, 2),
                               goal_dist_m=round(gd[T.index(min(T, key=lambda x: abs(x - t_box)))], 3)))
            if t_box is None and min(gd) <= tol:
                ev.append(dict(type="goal_not_held", severity="failure", t=round(T[gd.index(min(gd))], 2),
                               min_goal_dist_m=round(min(gd), 3)))
            k = gd.index(min(gd))
            if t_box is None and min(gd) > tol:
                ev.append(dict(type="goal_not_reached", severity="failure", t=round(T[-1], 2),
                               target="box_goal", final_goal_dist_m=round(gd[-1], 3),
                               min_goal_dist_m=round(min(gd), 3), tol_m=tol,
                               box_displacement_m=metrics["box_displacement_m"]))
            if t_box is None and gd[-1] > min(gd) + 0.05:
                ev.append(dict(type="box_overshoot", severity="warning", t=round(T[k], 2),
                               closest_m=round(min(gd), 3), final_m=round(gd[-1], 3)))

    if succ.get("type") == "push_then_press":
        after = [tp for tp in hand_presses if t_box is not None and tp >= t_box]
        if after:
            t_success = after[0]
        elif hand_presses:
            ev.append(dict(type="pressed_before_push", severity="failure", t=round(hand_presses[0], 2),
                           note="button pressed before the box had been held at the goal"))
    # --- whole-episode metrics -----------------------------------------------------------
    path = sum(math.dist(S[k]["pos"][:2], S[k - 1]["pos"][:2]) for k in range(1, len(S)))
    upto = fall_i if fall_i is not None else len(S)
    metrics.update(duration_s=round(T[-1], 2), path_m=round(path, 2),
                   max_tilt_deg=round(max(s["tilt_deg"] for s in S[:upto] or S), 1))
    walls = [(_wall_clearance(s, s["objects"]["wall"], None)[0]) for s in S[:upto]
             if s.get("objects", {}).get("wall", {}).get("active")]
    if walls:
        metrics["min_pelvis_to_wall_m"] = round(min(walls), 3)
    # --- outcome -------------------------------------------------------------------------
    limit = spec.get("time_limit", float("inf"))
    if t_success is not None and (t_fall is None or t_success < t_fall):
        outcome = dict(result="success", t=round(t_success, 2))
    elif t_fall is not None:
        outcome = dict(result="fall", t=round(t_fall, 2))
    elif T[-1] >= limit - 0.5:
        outcome = dict(result="timeout", t=round(T[-1], 2))
        ev.append(dict(type="timeout", severity="failure", t=round(T[-1], 2), limit_s=limit))
    else:
        outcome = dict(result="incomplete", t=round(T[-1], 2))
    # a success reached through collisions or a near-fall is not a clean success
    upto_t = outcome["t"]
    coll = [e for e in ev if e["type"] == "unwanted_contact" and e["severity"] == "failure" and e["t"] <= upto_t]
    brush = [e for e in ev if e["type"] == "unwanted_contact" and e["severity"] == "warning" and e["t"] <= upto_t]
    bal = [e for e in ev if e["type"] == "balance_loss" and e["t"] <= upto_t]
    outcome.update(collisions=len(coll), brushes=len(brush), balance_losses=len(bal),
                   clean=not coll and not bal and outcome["result"] != "fall")
    ev.sort(key=lambda e: e["t"])
    return dict(outcome=outcome, events=ev, metrics=metrics,
                summary=summarize(outcome, ev, metrics, spec))


def summarize(outcome, ev, metrics, spec, max_words=200):
    """Deterministic text from the events, ordered failure > warning > info."""
    parts = [f"Outcome: {outcome['result']}" + ("" if outcome.get("clean", True) else " (NOT clean)") +
             f" at t={outcome['t']}s (task {spec.get('name', '?')}, limit {spec.get('time_limit', '?')}s; "
             f"{outcome.get('collisions', 0)} collisions, {outcome.get('brushes', 0)} brushes before the outcome)."]
    rank = {"failure": 0, "warning": 1, "info": 2}
    def line(e):
        t = e["type"]
        if t == "fall":
            return (f"FALL t={e['t']}s: leaned {e['lean']} ({e['trigger']}), first floor contact "
                    f"{e['first_floor_link']}, speed 1s before {e['speed_1s_before']} m/s, mode "
                    f"{e['commanded_mode_1s_before']}" + (f", preceded by {', '.join(e['preceded_by'])}" if e["preceded_by"] else "") + ".")
        if t == "unwanted_contact":
            extra = f", pelvis {e['pelvis_to_wall_m']} m from wall face {e['wall_face']}" if "pelvis_to_wall_m" in e else ""
            return (f"{e['kind'].upper()} {e['link_group']} with {e['object']} t={e['t']}-{e['t_end']}s, "
                    f"max {e['max_force_N']} N, links {','.join(e['links'])}, speed {e['base_speed']} m/s, "
                    f"mode {e['commanded_mode']}, at ({e['pose']['x']},{e['pose']['y']}){extra}.")
        if t == "balance_loss":
            return f"Balance loss t={e['t']}s: tilt {e['max_tilt_deg']} deg {e['lean']}, mode {e['commanded_mode']}."
        if t == "workspace_clamp":
            return (f"Wrist target clamped in {e['n_commands']} commands (max {e['max_clamp_m']} m): "
                    + "; ".join(f"requested {h['hand']} {h['requested']}, applied {h['applied']}" for h in e["hands"])
                    + " (pelvis frame).")
        if t == "button_contact_no_press":
            return f"Hand touched the button but max depth {e['max_depth_mm']} mm < {e['needed_mm']} mm needed (max {e['max_force_N']} N)."
        if t == "target_not_reached":
            return (f"{e['target'].capitalize()} never touched: closest hand {e['min_hand_distance_m']} m"
                    + (f", final {e['final_hand_distance_m']} m." if "final_hand_distance_m" in e else "."))
        if t == "gate_passed":
            return (f"Went through the gap t={e['t']}s, body at {e['body_angle_to_gate_deg']} deg to the gate "
                    f"(90 = sideways), {e['lateral_offset_m']} m off centre, min pelvis clearance {e['min_pelvis_clearance_m']} m.")
        if t == "gate_bypassed":
            return f"Crossed the wall line OUTSIDE the gap t={e['t']}s ({e['lateral_offset_m']} m from the gap centre): bypass."
        if t == "gate_not_reached":
            return f"Never crossed the wall line (closest {e['min_dist_to_gate_line_m']} m)."
        if t == "box_placed":
            return f"Box placed on the goal t={e['t']}s ({e['goal_dist_m']} m)."
        if t == "pressed_before_push":
            return f"Button pressed t={e['t']}s BEFORE the box was placed: does not count."
        if t == "pressed_without_gate":
            return f"Button pressed t={e['t']}s without first going through the gap: does not count."
        if t == "button_pressed_by_body":
            return f"Button pushed in by the {e['link_group']} (not a hand) t={e['t']}s: does not count as a press."
        if t == "button_pressed_unattributed":
            return f"Button registered a press at t={e['t']}s with no contact found; not counted."
        if t == "button_pressed":
            return f"Button pressed t={e['t']}s by {e['hand']}."
        if t == "heading_residual":
            return f"Heading settled {e['residual_deg']} deg short of a {e['turn_deg']} deg turn command (t={e['t']}s)."
        if t == "stop_coast":
            return f"Stop at {e['speed_at_stop']} m/s coasted {e['coast_m']} m in {e['coast_s']} s."
        if t == "self_contact":
            return f"Self contact {e['links'][0]}-{e['links'][1]} t={e['t']}s."
        if t == "task_contact":
            return f"Task contact {e['link_group']}-{e['object']} t={e['t']}s, max {e['max_force_N']} N."
        if t == "goal_not_reached":
            return (f"Box never within {e['tol_m']} m of the goal: closest {e['min_goal_dist_m']} m, "
                    f"final {e['final_goal_dist_m']} m after moving {e['box_displacement_m']} m.")
        if t in ("box_tipped", "goal_not_held", "box_overshoot", "timeout", "posture"):
            return f"{t.replace('_', ' ')} t={e['t']}s " + json.dumps({k: v for k, v in e.items() if k not in ('type', 'severity', 't')})
        return None
    # unwanted contacts: first one per object in full, the rest aggregated
    # (repeated contacts would fill the word budget)
    first_uc, agg = {}, {}
    for e in sorted((e for e in ev if e["type"] == "unwanted_contact"), key=lambda e: e["t"]):
        if e["object"] not in first_uc:
            first_uc[e["object"]] = e
        else:
            a_ = agg.setdefault(e["object"], dict(n=0, groups=set(), maxf=0.0, t_last=0.0))
            a_["n"] += 1; a_["groups"].add(e["link_group"]); a_["maxf"] = max(a_["maxf"], e["max_force_N"])
            a_["t_last"] = e["t"]
    seen = {}
    for e in sorted(ev, key=lambda e: (rank[e["severity"]], e["t"])):
        if e["type"] == "unwanted_contact":
            if first_uc.get(e["object"]) is not e:
                continue
            parts.append(line(e))
            if e["object"] in agg:
                a_ = agg[e["object"]]
                parts.append(f"Then {a_['n']} more contacts with {e['object']} until t={a_['t_last']}s "
                             f"({', '.join(sorted(a_['groups']))}; max {a_['maxf']} N).")
            continue
        if e["type"] in ("stop_coast", "self_contact", "task_contact"):
            seen[e["type"]] = seen.get(e["type"], 0) + 1
            if seen[e["type"]] > 2:
                continue
        l = line(e)
        if l:
            parts.append(l)
    m = {k: v for k, v in metrics.items() if k != "turns"}
    parts.append("Metrics: " + ", ".join(f"{k}={v}" for k, v in m.items()) + ".")
    words, out = 0, []
    for p in parts:
        n = len(p.split())
        if words + n > max_words:
            out.append("[truncated]"); break
        out.append(p); words += n
    # the policy prompt and the trace call the simulator's "station" the panel
    return re.sub(r"\bstation\b", "panel", " ".join(out))


if __name__ == "__main__":
    log = json.load(open(sys.argv[1]))
    r = extract(log, log.get("meta", {}).get("spec"))
    print(r["summary"]); print(json.dumps(r["events"], indent=1))
