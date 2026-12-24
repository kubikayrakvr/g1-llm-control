"""Run LLM-generated policy code against RobotAPI at 10 Hz (closed loop).

The policy runs in a child process (sandbox): a crash, hang or infinite loop cannot take
the rollout down. Restricted imports (math, numpy, random, collections, itertools,
functools, copy), a per-step timeout, state reset per episode.

  sb = Sandbox(code); sb.reset(); action, err = sb.step(obs); sb.close()
  run_episode(api, sb, spec, time_limit) -> dict(end, steps, errors, actions)

Observation and action formats are defined in llm/prompts.py (OBS, ACT); keep them in sync.
"""
import math, multiprocessing as mp, time, traceback

STEP_S = 0.1                  # policy period (wall clock; SONIC's planner runs at 10 Hz)
STEP_TIMEOUT = 0.2            # s per policy call before it counts as a hang
REST = {"left": [0.15, 0.22, -0.10], "right": [0.15, -0.22, -0.10]}
ALLOWED_IMPORTS = {"math", "numpy", "random", "collections", "itertools", "functools", "copy"}


def _child(conn, code):
    import builtins, math as _m, numpy as _np
    real_import = builtins.__import__

    def safe_import(name, *a, **k):
        if name.split(".")[0] not in ALLOWED_IMPORTS:
            raise ImportError(f"import of '{name}' is not allowed")
        return real_import(name, *a, **k)
    bi = {k: getattr(builtins, k) for k in dir(builtins) if k not in ("open", "exec", "eval", "input", "compile", "exit", "quit")}
    bi["__import__"] = safe_import
    g = {"__builtins__": bi, "math": _m, "np": _np, "numpy": _np, "__name__": "policy_module"}
    try:
        exec(compile(code, "policy.py", "exec"), g)
        fn = g["policy"]
        conn.send(("ready", None))
    except Exception:
        conn.send(("load_error", traceback.format_exc(limit=3))); return
    state = {}
    while True:
        msg, obs = conn.recv()
        if msg == "reset":
            state = {}; conn.send(("ok", None)); continue
        if msg == "close":
            return
        try:
            action, state = fn(obs, state)
            if state is None:
                state = {}
            conn.send(("action", action))
        except Exception:
            conn.send(("error", traceback.format_exc(limit=3)[-1500:]))


class Sandbox:
    def __init__(self, code):
        self.code = code
        self._start()

    def _start(self):
        ctx = mp.get_context("fork")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_child, args=(child, self.code), daemon=True)
        self.proc.start()
        if not self.conn.poll(5.0):
            self.load_error = "policy module did not load within 5 s"
        else:
            kind, payload = self.conn.recv()
            self.load_error = payload if kind == "load_error" else None

    def reset(self):
        if self.load_error:
            return
        if not self.proc.is_alive():
            self._start()
        self.conn.send(("reset", None))
        if not self.conn.poll(2.0):
            self.kill(); self._start()
        else:
            self.conn.recv()

    def step(self, obs):
        """Returns (action, error_string_or_None)."""
        if self.load_error:
            return None, "load_error: " + self.load_error
        self.conn.send(("step", obs))
        if not self.conn.poll(STEP_TIMEOUT):
            self.kill(); self._start()                 # restart for the next episode
            return None, f"timeout: policy call exceeded {STEP_TIMEOUT} s"
        kind, payload = self.conn.recv()
        if kind == "error":
            return None, "exception: " + payload
        return payload, None

    def kill(self):
        if self.proc.is_alive():
            self.proc.kill()
        self.proc.join(1.0)

    def close(self):
        try:
            if self.proc.is_alive():
                self.conn.send(("close", None))
            self.proc.join(1.0)
        finally:
            self.kill()


# --- observation / action ------------------------------------------------------------------
def _box(center_xy, yaw, local_offset, half):
    c, s = math.cos(yaw), math.sin(yaw)
    ox, oy, oz = local_offset
    return {"center": [center_xy[0] + c * ox - s * oy, center_xy[1] + s * ox + c * oy, oz],
            "yaw": yaw, "half_size": list(half)}


def build_obs(st, t, prev_action):
    from tasks import scene as sc
    o = st.get("objects", {})
    obs = {
        "t": round(t, 3),
        "robot": {"pos": [round(v, 4) for v in st["pos"]], "yaw": round(st["yaw"], 4),
                  "lin_vel": [round(v, 4) for v in st["lin_vel"][:2]],
                  "yaw_rate": round(st["ang_vel"][2], 4),
                  "left_hand": {k: [round(v, 4) for v in st["hands"]["left"][k]] for k in ("world", "pelvis")},
                  "right_hand": {k: [round(v, 4) for v in st["hands"]["right"][k]] for k in ("world", "pelvis")}},
        "prev_action": prev_action,
    }
    if "button" in o and o["button"].get("active"):
        b = o["button"]
        obs["button"] = {"pos": [round(v, 4) for v in b["pos"]], "normal": [round(v, 4) for v in b["normal"]],
                         "pressed": bool(b["pressed"])}
    if "station" in o and o["station"].get("active"):
        s = o["station"]
        obs["panel"] = _box(s["pos"], s["yaw"], (sc.STATION_HALF[0], 0, sc.STATION_HALF[2]), sc.STATION_HALF)
    if "wall" in o and o["wall"].get("active"):
        w = o["wall"]
        obs["wall"] = _box(w["pos"], w["yaw"], (0, 0, sc.WALL_HALF[2]), sc.WALL_HALF)
    if o.get("gate_a", {}).get("active") and o.get("gate_b", {}).get("active"):
        obs["gates"] = [_box(o[k]["pos"], o[k]["yaw"], (0, 0, sc.GATE_HALF[2]), sc.GATE_HALF)
                        for k in ("gate_a", "gate_b")]
    if o.get("box", {}).get("active"):
        b = o["box"]
        obs["box"] = dict(_box(b["pos"][:2], b["yaw"], (0, 0, sc.BOX_HALF[2]), sc.BOX_HALF),
                          lin_vel=[round(v, 4) for v in b["lin_vel"][:2]])
    if o.get("goal", {}).get("active"):
        obs["goal"] = {"pos": [round(v, 4) for v in o["goal"]["pos"]]}
    return obs


def _vec(v, n):
    if v is None:
        return None
    v = [float(x) for x in v]
    if len(v) != n or not all(math.isfinite(x) for x in v):
        raise ValueError(f"expected {n} finite numbers, got {v}")
    return v


def apply_action(api, action, cur):
    """Merge action into the current command `cur` (missing keys keep previous values) and
    send it. Raises ValueError on malformed actions."""
    if not isinstance(action, dict):
        raise ValueError(f"action must be a dict, got {type(action).__name__}")
    for k in action:
        if k not in ("base_velocity", "heading", "left_hand", "right_hand", "posture", "squat_height"):
            raise ValueError(f"unknown action key '{k}'")
    if "base_velocity" in action:
        cur["base_velocity"] = _vec(action["base_velocity"], 2) or [0.0, 0.0]
    if "heading" in action and action["heading"] is not None:
        h = float(action["heading"])
        if not math.isfinite(h):
            raise ValueError("heading not finite")
        cur["heading"] = h
    for side in ("left_hand", "right_hand"):
        if side in action:
            cur[side] = _vec(action[side], 3)
    if "posture" in action and action["posture"] is not None:
        if action["posture"] not in ("stand", "squat", "kneel"):
            raise ValueError(f"bad posture {action['posture']}")
        cur["posture"] = action["posture"]
    if action.get("squat_height") is not None:
        h = float(action["squat_height"])
        if not math.isfinite(h):
            raise ValueError("squat_height not finite")
        cur["squat_height"] = h

    if cur["posture"] in ("squat", "kneel"):
        api.set_posture(cur["posture"], height=cur.get("squat_height"))
    else:
        vx, vy = cur["base_velocity"]
        if math.hypot(vx, vy) < 0.05:
            api.stop()
        else:
            api.set_base_velocity(vx, vy, frame="world")
    if cur.get("heading") is not None:
        api.set_heading(cur["heading"])
    L, R = cur["left_hand"], cur["right_hand"]
    if L is None and R is None:
        api.release_wrists()
    else:
        api.set_wrist_targets(L or REST["left"], R or REST["right"])


def _hand_on_button(api, window=10):
    """True if a hand link touched the button in the last `window` states (0.2 s at 50 Hz):
    the same attribution rule as analysis/events.py."""
    from tasks.specs import link_group, HANDS
    recent = list(api.states)[-window:]
    return any(o == "button" and link_group(b) in HANDS for st in recent for b, o, f in st.get("contacts", []))


def _object_success(st, spec, t, hold):
    """Runner-side copy of the extractor's box_at_goal rule, so the episode
    ends at success (the extractor's verdict on the full log stays the official one)."""
    succ, o = spec.get("success") or {}, st.get("objects", {})
    if succ.get("type") == "box_at_goal" and o.get("box", {}).get("active") and o.get("goal", {}).get("active"):
        ok = math.dist(o["box"]["pos"][:2], o["goal"]["pos"]) <= succ.get("tol", 0.10)
    else:
        return False
    if not ok:
        hold.pop("since", None); return False
    hold.setdefault("since", t)
    return t - hold["since"] >= succ.get("hold", 1.0) + 0.2


def run_episode(api, sb, spec, time_limit=60.0, after_success_s=0.5, after_fall_s=1.5):
    """Closed loop until success, fall, time limit (sim s) or a policy error."""
    sb.reset()
    st = api.get_state(); t0 = st["sim_t"]
    cur = dict(base_velocity=[0.0, 0.0], heading=st["yaw"], left_hand=None, right_hand=None, posture="stand")
    prev, actions, errors, end, end_t = None, [], [], None, None
    hold_state = {}
    wall_end = time.time() + time_limit / 0.6 + 10
    nxt = time.monotonic()
    while True:
        st = api.get_state(); t = st["sim_t"] - t0
        if end is None:
            ptp = (spec.get("success") or {}).get("type") == "push_then_press"
            if ptp and not hold_state.get("box_done") and _object_success(st, dict(spec, success=dict(
                    spec["success"], type="box_at_goal")), t, hold_state):
                hold_state["box_done"] = True          # stage 1 of push_then_press
            if (st.get("objects", {}).get("button", {}).get("pressed") and _hand_on_button(api)
                    and (not ptp or hold_state.get("box_done"))):
                end, end_t = "success", t          # a body/elbow bump is not a press
            elif _object_success(st, spec, t, hold_state):
                end, end_t = "success", t
            elif st["fallen"]:
                end, end_t = "fall", t
            elif t >= time_limit or time.time() > wall_end:
                end, end_t = "time_limit", t
        if end is not None:
            hold = after_success_s if end == "success" else after_fall_s if end == "fall" else 0.0
            if t - end_t >= hold:
                break
        if end is None:
            obs = build_obs(st, t, prev)
            t_call = time.perf_counter()
            action, err = sb.step(obs)
            dt_ms = (time.perf_counter() - t_call) * 1000
            if err is None:
                try:
                    apply_action(api, action, cur)
                except Exception as e:
                    err = f"bad_action: {e}"
            if err is not None:
                errors.append(dict(t=round(t, 2), error=err))
                end, end_t = "policy_error", t
                api.stop()
                continue
            prev = action
            actions.append(dict(t=round(t, 2), a=action, ms=round(dt_ms, 1)))
        nxt += STEP_S
        time.sleep(max(0.0, nxt - time.monotonic()))
    api.stop()
    return dict(end=end, end_t=round(end_t, 2), steps=len(actions), errors=errors, actions=actions)
