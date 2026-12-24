"""AS2 refinement: feedback builders (one per arm) and the refinement prompt.

Refinement loop (studies/as2_run.py): the LLM sees the task prompt, the
current code, its score on the training layouts, feedback on ONE failed rollout, and the
attempts that did not improve this policy (diff + result + feedback). It returns the
complete revised code.

Feedback modes:
  events  analysis/events.py summary (<= 200 words: physical events, contacts, forces, ...)
  raw     only outcome, clean, duration and the final robot / object coordinates
  hybrid  events + a blank line + raw, both unchanged
  trace   the outcome line + a time table of the whole failed rollout (pose, tilt, velocity,
          the policy's action, hand points, button/box, peak contact forces); data only, no
          events or labels.
  trace_events  events + a blank line + trace, both unchanged
Everything else in the prompt is identical between the modes.
"""
import difflib, math

from llm import prompts


def _r(v, n=2):
    return [round(x, n) for x in v]


def feedback_raw(rec):
    """Terminal numbers only: no events, contacts, forces or trajectories."""
    res = rec["result"]; o = res["outcome"]; S = rec["log"]["states"]
    last = S[-1]; obj = last.get("objects", {})
    lines = [f"Outcome: {o['result']} at t={o['t']}s; clean: {o['clean']}; "
             f"episode duration: {res['metrics'].get('duration_s')} s.",
             f"Final robot pelvis position: {_r(last['pos'])}, yaw {round(math.degrees(last['yaw']), 1)} deg."]
    if obj.get("button", {}).get("active"):
        lines.append(f"Button front (final): {_r(obj['button']['pos'])}.")
    if obj.get("box", {}).get("active"):
        lines.append(f"Box centre (final): {_r(obj['box']['pos'])}.")
    if obj.get("goal", {}).get("active"):
        lines.append(f"Goal: {_r(obj['goal']['pos'])}.")
    lines.append(f"Final hand points (world): left {_r(last['hands']['left']['world'])}, "
                 f"right {_r(last['hands']['right']['world'])}.")
    return "\n".join(lines)


def feedback_events(rec):
    return rec["result"]["summary"]


def feedback_hybrid(rec):
    """Events, then raw, both unchanged."""
    return feedback_events(rec) + "\n\n" + feedback_raw(rec)


_OBJ_NAME = {"station": "panel"}            # state labels -> the names the task prompt uses


def _trace_rows(states, actions, end_t, base_dt=0.5, dense_dt=0.1, tail_s=5.0, max_rows=240):
    """Times to sample: every base_dt, every dense_dt while a contact is active (or 0.3 s around
    it) and in the last tail_s before end_t. Coarsens both steps if the cap is exceeded.
    Returns (times, base_dt, dense_dt) as used."""
    t0 = states[0]["sim_t"]
    contact_t = [s["sim_t"] - t0 for s in states if s.get("contacts")]
    while True:
        ts, t, k = [], 0.0, 0
        while t <= end_t + 1e-9:
            near = any(abs(t - c) <= 0.3 for c in contact_t[k:k + 400]) if contact_t else False
            while k < len(contact_t) and contact_t[k] < t - 0.3:
                k += 1
            step = dense_dt if (near or t >= end_t - tail_s) else base_dt
            ts.append(round(t, 2))
            t += step
        if len(ts) <= max_rows or base_dt >= 2.0:
            return ts, base_dt, dense_dt
        base_dt *= 2
        dense_dt = min(dense_dt * 2, 0.2)


def feedback_trace(rec):
    """Data only, no interpretation: the outcome line, then a time table of the rollout (robot
    pose, tilt, the policy's own action, hand points, button depth, box, and the peak contact
    force per body link and object since the previous row). No events, labels or thresholds."""
    res = rec["result"]; o = res["outcome"]; L = rec.get("log") or {}; S = L.get("states") or []
    if not S:                                    # e.g. outcome no_data; events says "No states." too
        return f"Outcome: {o.get('result')}.\nNo states."
    acts = rec.get("actions") or []
    t0 = S[0]["sim_t"]
    end_t = min(float(o.get("t") or S[-1]["sim_t"] - t0), S[-1]["sim_t"] - t0)
    obj0 = S[0].get("objects", {})
    has_btn = obj0.get("button", {}).get("active")
    has_box = obj0.get("box", {}).get("active")
    goal = obj0.get("goal", {}).get("pos") if obj0.get("goal", {}).get("active") else None

    def f(v, n=2):
        return "-" if v is None else f"{v:.{n}f}"

    def vec(v, n=2):
        return "-" if v is None else "[" + ",".join(f"{x:.{n}f}" for x in v) + "]"

    cols = ["t", "x", "y", "z", "yaw", "tilt", "vx", "vy", "a_vel", "a_heading", "a_posture",
            "a_left", "a_right", "left_hand", "right_hand"]
    if has_btn:
        cols.append("button_mm")
    if has_box:
        cols += ["box_xy", "box_yaw", "box_tilt"]
    cols.append("contacts")
    times, bdt, ddt = _trace_rows(S, acts, end_t)
    head = [f"Outcome: {o['result']} at t={o['t']}s; clean: {o['clean']}; episode duration: "
            f"{res['metrics'].get('duration_s')} s.",
            f"Rollout trace (one row every {bdt:g} s, every {ddt:g} s around contacts and in the last "
            "5 s; columns separated by ';'). "
            "x, y, z: pelvis, world frame, m; yaw: rad; tilt: deg from upright; vx, vy: pelvis "
            "velocity, m/s; a_*: your action in effect (base_velocity, heading, posture, left/right "
            "hand targets in the pelvis frame); left_hand/right_hand: measured hand points, world "
            "frame" + ("; button_mm: button travel (pressed at 10 mm)" if has_btn else "")
            + ("; box_*: box centre xy, yaw rad, tilt deg" if has_box else "")
            + "; contacts: body link>object:peak force N since the previous row (foot-floor "
            "contacts and forces under 1 N omitted).",
            *([f"Goal: {vec(goal)}."] if goal else []),
            ";".join(cols)]
    rows = []
    si = ai = 0
    prev_t = -1.0
    for t in times:
        peak = {}
        while si + 1 < len(S) and S[si + 1]["sim_t"] - t0 <= t + 1e-6:
            si += 1
            st = S[si]
            if st["sim_t"] - t0 > prev_t:
                for link, obj, fN in st.get("contacts") or []:
                    if fN < 1.0:
                        continue
                    key = (link.replace("_link", ""), _OBJ_NAME.get(obj, obj))
                    peak[key] = max(peak.get(key, 0.0), fN)
        if si == 0:
            for link, obj, fN in S[0].get("contacts") or []:
                if fN < 1.0:
                    continue
                key = (link.replace("_link", ""), _OBJ_NAME.get(obj, obj))
                peak[key] = max(peak.get(key, 0.0), fN)
        s = S[si]
        while ai + 1 < len(acts) and acts[ai + 1]["t"] <= t + 1e-6:
            ai += 1
        a = (acts[ai]["a"] if acts and acts[ai]["t"] <= t + 1e-6 else {}) or {}
        ob = s.get("objects", {})
        r = [f(t), f(s["pos"][0]), f(s["pos"][1]), f(s["pos"][2]), f(s["yaw"]), f(s["tilt_deg"], 0),
             f(s["lin_vel"][0]), f(s["lin_vel"][1]), vec(a.get("base_velocity")), f(a.get("heading")),
             a.get("posture") or "-", vec(a.get("left_hand")), vec(a.get("right_hand")),
             vec(s["hands"]["left"]["world"]), vec(s["hands"]["right"]["world"])]
        if has_btn:
            r.append(f(max(0.0, 1000 * ob.get("button", {}).get("depth", 0.0)), 1))
        if has_box:
            b = ob["box"]
            r += [vec(b["pos"][:2]), f(b["yaw"]), f(b["tilt_deg"], 0)]
        r.append(" ".join(f"{l}>{ob_}:{fN:.0f}" for (l, ob_), fN in sorted(peak.items(), key=lambda kv: -kv[1])) or "-")
        rows.append(";".join(r))
        prev_t = t
    return "\n".join(head + rows)


def feedback_trace_events(rec):
    """Events, then trace, both unchanged."""
    return feedback_events(rec) + "\n\n" + feedback_trace(rec)


FEEDBACK = {"events": feedback_events, "raw": feedback_raw, "hybrid": feedback_hybrid,
            "trace": feedback_trace, "trace_events": feedback_trace_events}


def score_line(ev):
    n = len(ev["seeds"])
    return (f"Evaluated on {n} layout(s){' (stopped early: failed one of the first two layouts)' if ev.get('gate_failed') else ''}: "
            f"{ev['clean']} clean success(es), {ev['success']} success(es). A clean success is a success "
            f"without collisions, balance loss or falls.")


def diff(old, new, max_lines=80):
    d = list(difflib.unified_diff(old.splitlines(), new.splitlines(), "current", "attempt", lineterm="", n=1))
    return "\n".join(d[:max_lines]) + (f"\n... ({len(d) - max_lines} more diff lines)" if len(d) > max_lines else "")


def build(task, code, cur_eval, fb_seed, fb_text, history, memory=None):
    parts = [prompts.build(task, memory=memory),
             "## Current policy code\n```python\n" + code.rstrip() + "\n```",
             "## Evaluation of the current policy\n" + score_line(cur_eval),
             f"## Feedback on one failed rollout (layout {fb_seed})\n" + fb_text]
    if history:
        h = ["## Earlier attempts at revising this policy that did not improve it"]
        for j, a in enumerate(history, 1):
            h.append(f"### Attempt {j}\nChanges:\n```diff\n{a['diff']}\n```\nResult: {score_line(a['eval'])}\n"
                     f"Feedback on its failed rollout (layout {a['fb_seed']}):\n{a['fb_text']}")
        parts.append("\n\n".join(h))
    parts.append("## What to do\nDiagnose why the rollout failed, then revise the policy to fix it while keeping "
                 "what already works. Do not repeat changes that did not help. Return the complete revised "
                 "policy as one ```python code block.")
    return "\n\n".join(parts)
