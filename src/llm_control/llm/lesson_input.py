"""AS3 M2: builds the lesson-writing prompt for one case. Sends nothing.

  text, meta = build(case, cache, variant="revised" | "minimal", track="A" | "B", reruns=...)

Items:
  1 instructions + lesson format + robot limits   2 the source task prompt
  3 the same layout before and after (+ a second pair when the parent failed in two ways)
  4 a layout header for every rollout shown       5 the feedback the policy model was looking at
  6 the earlier failed attempts it saw            7 where the fix still fails
  8 the before/after table                        9 both policies in full
"minimal" drops every trace and nothing else; "revised" adds traces for items 3 and 5.
"""
import gzip, json, math, pathlib, re
from collections import Counter

from llm import prompts, refine
from paths import locate
from tasks import scene

ROBOT_LIMITS = """\
| robot_limit | What it covers (measured on this robot and controller) |
|---|---|
| reach | Hand workspace, in the pelvis frame. z >= 0.35 m in the pelvis frame is unreachable. Standing, the hands reach down to about 0.63 m above the floor; in a squat to about 0.42 m. The measured hand ends 1-4 cm from the wrist target on forward reaches and 7-8 cm elsewhere. |
| clearance | Space the arms and body sweep around the base; contacts with things that must not be touched. |
| stopping | After a stop command the base coasts 0.13-0.58 m over 1.0-1.6 s. |
| speed | Slow walking barely moves below about 0.3 m/s and tracks 0.4-0.8 m/s within 7-9%; walking runs at about 1.0 m/s. |
| heading | Walking direction error is about 17 deg in the first gait cycles and 6 deg in steady state; heading targets are reached with lag. |
| posture | Squat pelvis height 0.57-0.72 m, kneel about 0.49 m. The pelvis height cannot change while walking. |
| balance | Nominal tilt up to 15 deg walking and 18 deg squatting; above 25 deg is a loss of balance. |
| contact_force | Forces needed to act on things, e.g. about 2 N to push a button in, about 12 N to start a 3 kg box sliding. |
| sequencing | Ordering of stages, deciding when a stage is done, timing within the time limit. |
| repeatability | The same commands end up 16-48 cm and 4-10 deg apart over 30 s; plans must tolerate it. |"""

LESSON_FORMAT = """\
{"lessons": [
  {"type": "interface_fact" | "strategy",
   "robot_limit": "<one name from the robot-limit table>",
   "condition": "<when this applies, in general terms: the role things play (something to touch, something to move, something to avoid, a passage to get through) and numbers relative to the robot; no object names>",
   "fix": "<what to do, in the same general terms>",
   "code_pattern": "<optional: at most 15 generic lines of Python showing the idea; omit if not useful>",
   "not_tested": "<conditions this case does not cover, e.g. from where the fix still fails>",
   "seen_with": "<the concrete situation in this case, object names allowed here only>",
   "evidence": "<the table rows and events (and trace rows with times, where traces are given) that support the lesson>",
   "unattributed": true | false}
]}"""

INSTRUCTIONS = """\
# Task: extract lessons from one policy revision

You are given one revision of a Python control policy for a simulated humanoid robot (the task it
was written for is described below). An earlier version of the policy (BEFORE) was revised by a
model into a new version (AFTER), and AFTER was then evaluated on the same layouts. Your job is to
work out what the revision changed in the robot's behaviour and which code did it, and to turn that
into lessons that would help someone writing a policy for a DIFFERENT task with the same robot.

Work in this order and write each part out:
1. Behaviour change. Compare the BEFORE and AFTER rollouts on the same layout{trace_note}. Describe what
   the robot does differently, citing times{rows_note} and the before/after table. Use the earlier
   failed attempts (they changed the policy too, but did not help) to tell which changes mattered.
2. Code link. For each behaviour change, name the code in AFTER (function names, conditions,
   constants) that causes it. If you cannot link a behaviour change to code, say so.
3. Lessons. Write 1-3 lessons in the JSON format below, as the last thing in your answer, in one
   ```json block.

Rules for lessons:
- Every claim must be supported by a row of the before/after table or {support}. A lesson you
  cannot support that way gets "unattributed": true.
- Name the robot limit the situation pushes against (table below). The limits describe the robot,
  which is the same in every task; they are not task categories.
- Write "condition" and "fix" in general terms, at the most general level this case supports and
  no more general. Use roles (something to touch, something to move, something to avoid, a
  passage to get through) and numbers relative to the robot. Do not use object names (button,
  panel, wall, box, goal, gate, ...), task names, layout or seed numbers, or world coordinates
  in "condition", "fix" or "code_pattern". Object names belong only in "seen_with".
- Keep facts about the robot itself ("type": "interface_fact"), e.g. how far it coasts or how low
  the hands reach in a squat, with their numbers. Drop constants that only fit this layout.
- If the revision combined several independent changes, write a separate lesson for each change
  that the evidence supports.
- Use "not_tested" for what this case does not show, including where AFTER still fails.
- {kind_rule}

Robot limits:
{limits}

Lesson format:
```json
{fmt}
```
"""

KIND_RULE = {
    "A": "This revision raised the number of clean successes (successes without collisions, balance "
         "loss or falls). Lessons describe what made the task succeed.",
    "B": "This revision did NOT by itself make the task succeed more often, but it reduced unsafe "
         "episodes (collisions, balance losses, falls). Lessons must describe what reduced them and "
         "say plainly that the fix did not by itself complete the task.",
    "B_success": "This revision was rejected at the time because it failed one of its first two "
                 "evaluation layouts. On further layouts it both reduced unsafe episodes (collisions, "
                 "balance losses, falls) and raised clean successes (see the table). Lessons describe what "
                 "made the task succeed, and \"not_tested\" must mention the layouts where it still fails.",
}


def lesson_kind(track, table):
    """success for Track A, and for a Track B case whose clean successes rose by >= 3; else failure_reduction."""
    if track == "A":
        return "success"
    gain = table["after"]["clean_success"] - table["before"]["clean_success"]
    return "success" if gain >= 3 else "failure_reduction"

_NAME = [(re.compile(r"\bstation\b"), "panel"), (re.compile(r"\bgate_a\b"), "gate slab A"),
         (re.compile(r"\bgate_b\b"), "gate slab B")]


def rename(text):
    for rx, new in _NAME:
        text = rx.sub(new, text)
    return text


def load(path):
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


# ---------------------------------------------------------------- pieces

def layout_header(rec):
    """Objects of this layout, in the world frame of the traces (robot starts at (0, 0), yaw 0)."""
    S = (rec.get("log") or {}).get("states") or []
    if not S:
        return "Layout: not recorded."
    ob = {k: v for k, v in S[0].get("objects", {}).items() if v.get("active")}
    v = lambda xs: "[" + ", ".join(f"{x:.2f}" for x in xs) + "]"
    deg = lambda r: f"{math.degrees(r):.0f} deg"
    out = ["Layout (world frame, the frame of the traces; the robot starts at [0.00, 0.00] facing +x):"]
    if "station" in ob:
        s = ob["station"]; y = s["yaw"]; h = scene.STATION_HALF
        c = [s["pos"][0] + h[0] * math.cos(y), s["pos"][1] + h[0] * math.sin(y)]
        out.append(f"- panel: centre {v(c)}, yaw {deg(y)}, half size {v(h)} m")
    if "button" in ob:
        b = ob["button"]
        out.append(f"- button: front face centre {v(b['pos'])}, facing {v(b['normal'][:2])} (outward)")
    if "wall" in ob:
        w = ob["wall"]
        out.append(f"- wall: centre {v(w['pos'])}, yaw {deg(w['yaw'])}, half size {v(scene.WALL_HALF)} m")
    for g in ("gate_a", "gate_b"):
        if g in ob:
            out.append(f"- {rename(g)}: centre {v(ob[g]['pos'])}, yaw {deg(ob[g]['yaw'])}, half size {v(scene.GATE_HALF)} m")
    if "box" in ob:
        b = ob["box"]
        out.append(f"- box: centre {v(b['pos'][:2])}, yaw {deg(b['yaw'])}, half size {v(scene.BOX_HALF)} m, {scene.BOX_MASS} kg")
    if "goal" in ob:
        out.append(f"- goal (for the box centre): {v(ob['goal']['pos'])}")
    return "\n".join(out)


def rollout_block(path, label, with_trace):
    rec = load(path)
    parts = [f"#### {label}", layout_header(rec), "Events summary:", rename(rec["result"]["summary"])]
    if rec["run"].get("errors"):
        parts.append("The policy raised an error: " + rec["run"]["errors"][0]["error"].splitlines()[-1][:300])
    if with_trace:
        parts += ["Trace:", refine.feedback_trace(rec)]
    return "\n".join(parts)


def primary_failure(ep):
    """Earliest failure-severity event type of an episode (timeout only if nothing else)."""
    evs = sorted((e for e in ep["events"] if e.get("severity") == "failure"), key=lambda e: e.get("t", 0))
    non_timeout = [e for e in evs if e["type"] != "timeout"]
    if non_timeout:
        e = non_timeout[0]
        return e["type"] + (f":{e.get('link_group')}>{rename(e.get('object', ''))}" if e["type"] == "unwanted_contact" else "")
    return evs[0]["type"] if evs else ep["result"]


def choose_pairs(parent, cand, fb_seed, track):
    """parent/cand: {seed: episode summary}. Returns up to two seeds (item 3)."""
    def flip(s):
        p, c = parent[s], cand[s]
        if p.get("policy_error") or c.get("policy_error"):
            return False
        if track == "A":
            return (not p["clean_success"]) and c["clean_success"]
        from llm.memory import flags
        return flags(p)["unsafe"] and not flags(c)["unsafe"]
    seeds = [s for s in sorted(set(parent) & set(cand)) if flip(s)]
    if not seeds:
        return []
    types = {s: primary_failure(parent[s]) for s in seeds}
    first = fb_seed if fb_seed in seeds else None
    if first is None:
        fb_type = primary_failure(parent[fb_seed]) if fb_seed in parent else None
        same = [s for s in seeds if types[s] == fb_type]
        first = same[0] if same else seeds[0]
    out = [first]
    counts = Counter(primary_failure(parent[s]) for s in set(parent) & set(cand) if not parent[s]["clean_success"])
    second_types = [t for t, n in counts.most_common() if n >= 3 and t != types[first]]
    if second_types and counts[types[first]] >= 3:
        cand2 = [s for s in seeds if types[s] == second_types[0]]
        if cand2:
            out.append(cand2[0])
    return out


def side_text(name, sd):
    lines = [f"{name}: {sd['n']} layouts; clean successes {sd['clean_success']}, successes {sd['success']}; "
             f"outcomes {sd['outcomes']}; policy errors {sd['policy_errors']}",
             f"  layouts with a collision {sd['collision_episodes']}, with a balance loss {sd['balance_loss_episodes']}, "
             f"with a fall {sd['fall_episodes']}",
             f"  failure events by type (unwanted_contact counts collisions and brushes): {sd['failure_events']}",
             f"  contacts (body part>object, collision or brush): {rename(json.dumps(sd['contacts']))}",
             f"  contacts by commanded mode/base speed: {sd['contacts_by_mode_speed']}",
             f"  task progress (median; button depth capped at the 10 mm press depth; in push-then-press the box "
             f"distances count as 0 once the box was held at the goal): {sd['progress']}"]
    return "\n".join(lines)


def table_text(table, heldout=None):
    parts = [f"Compared on {len(table['seeds'])} layouts (the same layouts for both).",
             side_text("BEFORE", table["before"]), side_text("AFTER", table["after"])]
    if heldout:
        parts.append(f"On {heldout['n']} further layouts not used for the revision: clean successes "
                     f"BEFORE {heldout['before']}, AFTER {heldout['after']}.")
    return "\n".join(parts)


def history_text(case, cache, traj, shown=None):
    """Item 6: the earlier failed attempts, as the policy model saw them (diff, score), plus the events
    summary of each attempt's first failed layout (in every arm's prompt the attempt carried feedback
    on one failed rollout; here it is rebuilt as events for all arms)."""
    if not case["history"]:
        return "None: this was the first revision attempt of BEFORE."
    rep = pathlib.Path(case["rep_dir"])
    its = {f"it{it['i']}": it for it in traj["iterations"]}
    out = []
    for k, tag in enumerate(case["history"], 1):
        it = its[tag]
        diff = (rep / f"iter{it['i']}" / "diff.txt").read_text().rstrip()
        out.append(f"### Earlier attempt {k}\nChanges (as the model saw them, cut at 80 lines):\n```diff\n{diff}\n```\n"
                   f"Result: {refine.score_line(it['eval'])}")
        for s, r in sorted(it["eval"]["per_seed"].items(), key=lambda kv: int(kv[0])):
            o = r.get("outcome") or {}
            if not (r.get("ok") and o.get("result") == "success" and o.get("clean")):
                p = str(locate(r["out"])) if r.get("out") else None
                if p and p == shown:
                    out.append("Its failed rollout is the one shown above as the failure the model was looking at.")
                elif p and p in cache:
                    out.append(f"Events summary of its first failed layout:\n{rename(cache[p]['summary'])}")
                elif r.get("error"):
                    out.append(f"Its first failed layout could not be run: {r['error']}")
                break
    return "\n\n".join(out)


def still_fails_text(parent, cand, track):
    from llm.memory import flags
    out = []
    for s in sorted(cand):
        c = cand[s]
        bad = (not c["clean_success"]) if track == "A" else (c.get("policy_error") or flags(c)["unsafe"])
        if bad:
            out.append(f"- layout {len(out) + 1}: " + (f"policy error: {c['error']}" if c.get("policy_error")
                                                     else rename(c["summary"])))
    return "\n".join(out) if out else "None: AFTER met the criterion on every compared layout."


# ---------------------------------------------------------------- the prompt

def build(case, cache, track, variant, parent_eps, cand_eps, table, heldout=None):
    """parent_eps/cand_eps: {seed: episode path} on the compared seeds; table: memory.before_after()."""
    traj = json.loads((pathlib.Path(case["rep_dir"]) / "trajectory.json").read_text())
    trace = variant == "revised"
    P = {s: cache[p] for s, p in parent_eps.items()}
    C = {s: cache[p] for s, p in cand_eps.items()}
    pairs = choose_pairs(P, C, case["fb_seed"], track)
    head = INSTRUCTIONS.format(
        trace_note=" (events summaries and traces)" if trace else " (events summaries)",
        rows_note=" and trace rows" if trace else "",
        support="a trace row (with its time)" if trace else "an event in an events summary",
        kind_rule=KIND_RULE[track if track == "A" or lesson_kind(track, table) == "failure_reduction" else "B_success"],
        limits=ROBOT_LIMITS, fmt=LESSON_FORMAT)
    parts = [head, "## The prompt the policy model was given\n(Its instructions are for writing the policy, not "
                   "for you; it is here so you know the task, the observations and the actions.)\n\n"
                   + prompts.build(case["task"])]
    for n, s in enumerate(pairs, 1):
        parts.append(f"## Same layout before and after{'' if len(pairs) == 1 else f' (pair {n} of {len(pairs)})'}\n"
                     + rollout_block(parent_eps[s], "BEFORE", trace) + "\n\n" + rollout_block(cand_eps[s], "AFTER", trace))
    fb_path = None
    if case.get("fb_tag") is not None and case.get("fb_seed") is not None:
        fb_path = str(pathlib.Path(case["rep_dir"]) / "episodes" / f"{case['fb_tag']}_s{case['fb_seed']}.json.gz")
    if case["fb_from"] == "current" and pairs and pairs[0] == case["fb_seed"] and parent_eps.get(case["fb_seed"]) == fb_path:
        parts.append("## The failure the model was looking at when it wrote AFTER\n"
                     "It was the BEFORE rollout of the first pair above.")
    elif fb_path and pathlib.Path(fb_path).exists():
        label = ("an earlier attempt that was rejected" if case["fb_from"] == "candidate" else "BEFORE, on another layout")
        parts.append("## The failure the model was looking at when it wrote AFTER\n"
                     + rollout_block(fb_path, f"Rollout of {label}", trace))
    shown = fb_path if case["fb_from"] == "candidate" else None
    parts.append("## Earlier failed attempts at revising BEFORE (the model saw these too)\n" + history_text(case, cache, traj, shown))
    parts.append(("## Where AFTER still fails\n" if track == "A" else
                  "## Where AFTER still has a collision, balance loss or fall (at any time, also after the outcome)\n")
                 + still_fails_text(P, C, track))
    parts.append("## Before/after table\n" + table_text(table, heldout))
    parts.append("## BEFORE policy\n```python\n" + pathlib.Path(case["parent_file"]).read_text().rstrip() + "\n```")
    parts.append("## AFTER policy\n```python\n" + pathlib.Path(case["cand_file"]).read_text().rstrip() + "\n```")
    text = "\n\n".join(parts)
    return text, dict(pairs=pairs, variant=variant, track=track, kind=lesson_kind(track, table), chars=len(text))
