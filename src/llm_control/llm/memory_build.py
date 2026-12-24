"""AS3 memory building after M2: lesson checks, repair prompts, M3 merge per held-out
task, wording test and the automated part of the audit.

Pure stdlib + llm.prompts / llm.lesson_input strings; the LLM calls are made by
studies/as3_build.py (.venv_llm). Everything reads/writes experiments/as3_memory/.
"""
import json, pathlib, random, re

from llm import prompts
from paths import EXPERIMENTS
from llm.lesson_input import ROBOT_LIMITS

OUT = EXPERIMENTS / "as3_memory"
M2 = OUT / "m2"
TASKS = ["obstacle_button", "box_push", "narrow_gate_button", "low_shelf_button", "push_then_press"]
LIMITS = ["reach", "clearance", "stopping", "speed", "heading", "posture", "balance", "contact_force",
          "sequencing", "repeatability"]
FIELDS = ["type", "robot_limit", "condition", "fix", "code_pattern", "not_tested", "seen_with", "evidence",
          "unattributed"]

# ---------------------------------------------------------------- lessons from M2

def evidence_summary(rec):
    """Short evidence line from the M1 record: train/judge table, held-out result."""
    t = rec["table"]
    b, a, n = t["before"], t["after"], t["after"]["n"]
    seeds = "train seeds" if rec["track"] == "A" else "8 unseen train seeds"
    s = (f"{seeds}: clean successes {b['clean_success']}->{a['clean_success']} of {n}, "
         f"unsafe episodes {b['unsafe_episodes']}->{a['unsafe_episodes']}")
    ho = rec.get("heldout")
    if ho:
        s += f"; held-out clean {ho['before']}->{ho['after']} of {ho['n']}"
    return s


def heldout_gain(rec):
    ho = rec.get("heldout")
    return (ho["after"] - ho["before"]) if ho else 0


def collect_lessons():
    """All M2 lessons, each with id, kind, source, group, task, evidence_summary and the M1 numbers."""
    idx = json.loads((M2 / "inputs/index.json").read_text())
    kept = {r["id"]: r for r in json.loads((OUT / "m1.json").read_text())["kept"]}
    out, missing = [], []
    for name, meta in sorted(idx.items()):
        f = M2 / "outputs" / (name[:-4] + ".json")
        if not f.exists():
            missing.append(name)
            continue
        d = json.loads(f.read_text())
        rec = kept[meta["case"]]
        for i, l in enumerate(d["lessons"] or []):
            out.append(dict({k: l.get(k) for k in FIELDS},
                            id=f"{meta['case']}#{i}", kind=meta["kind"], track=meta["track"],
                            source=meta["case"], group=meta["group"], task=meta["task"],
                            evidence_summary=evidence_summary(rec), heldout_gain=heldout_gain(rec),
                            train_gain=rec.get("train_gain") or (rec["table"]["after"]["clean_success"]
                                                                 - rec["table"]["before"]["clean_success"])))
    return out, missing

# ---------------------------------------------------------------- lesson checks

TASK_WORDS = re.compile(r"low[ _-]?shelf|narrow[ _-]?gate|push[ _-]?then[ _-]?press|obstacle[ _]button|"
                        r"box[ _]push|\bseeds?\b|\blayouts?\b|this task", re.I)
# object words; "box" as the hand workspace and "gate" as a verb are not object names
GENERIC_BOX = re.compile(r"\b(hand|workspace|clamp(?:ing)?|bounding|target|wrist)[- ](?:\w+[- ])?box\b|\bbox[- ]clamp\w*|"
                         r"\bbox(?:-shaped)? (?:workspace|limits?|bounds)", re.I)
# "gate" counts as an object name only as a noun after an article or adjective, or in the plural
GATE_VERB = re.compile(r"(?<!the )(?<!\ba )(?<!\ban )(?<!entry )(?<!narrow )(?<!wall )\bgate\b(?!s)", re.I)
OBJECT_WORDS = re.compile(r"\b(buttons?|panels?|walls?|box(?:es)?|goals?|gates?|shel(?:f|ves)|stations?|"
                          r"plungers?|markers?|slabs?|doors?|doorways?|carts?)\b", re.I)
COORD = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*(?:,\s*(-?\d+(?:\.\d+)?)\s*)?\]")
SEEN_OBJS = {"button": r"button|plunger", "panel": r"panel|station", "wall": r"\bwall", "gates": r"\bgates?\b|slab|gap",
             "box": r"\bbox", "goal": r"goal|marker"}
TASK_SEEN = {"obstacle_button": {"button", "panel", "wall"}, "box_push": {"box", "goal"},
             "narrow_gate_button": {"button", "panel", "gates", "wall"}, "low_shelf_button": {"button", "panel"},
             "push_then_press": {"box", "goal", "button", "panel"}}


def object_names(text):
    t = GATE_VERB.sub(" ", GENERIC_BOX.sub(" ", text or ""))
    return sorted({m.group(1).lower() for m in OBJECT_WORDS.finditer(t)})


def world_coords(text):
    """Bracketed 2-3 number lists with a value beyond 0.85: not a pelvis-frame target or a velocity."""
    return [m.group(0) for m in COORD.finditer(text or "")
            if any(g is not None and abs(float(g)) > 0.85 for g in m.groups())]


def numbers(text):
    return set(re.findall(r"(?<![\w.])\d+\.\d+|(?<![\w.])\d+(?= ?(?:m|cm|mm|s|deg|N)\b)", text or ""))


def interface_text():
    """The interface sections of the policy prompt, without task text or task objects."""
    head, tail = prompts.OBS.split('  "button":', 1)
    obs = head + tail[tail.index('  "prev_action"'):]
    return "\n\n".join([prompts.ROBOT, obs, prompts.ACT + "\n" + prompts.POSTURE_NOTE])


def check(lesson, source_tasks):
    """Wording checks. Returns (repairable failures, notes for the audit). source_tasks: set of task names."""
    fails, notes = [], []
    for f in ("condition", "fix", "code_pattern"):
        if TASK_WORDS.search(lesson.get(f) or ""):
            fails.append(f"1: '{f}' names a task, seed or layout ({TASK_WORDS.search(lesson[f]).group(0)!r})")
        wc = world_coords(lesson.get(f))
        if wc:
            fails.append(f"1: '{f}' has absolute (world) coordinates {wc[:3]}")
    for f in ("condition", "fix"):
        names = object_names(lesson.get(f))
        if names:
            fails.append(f"2: '{f}' uses object names {names}; use roles (something to touch / to move / "
                         f"to avoid, a passage to get through)")
    if lesson.get("robot_limit") not in LIMITS:
        fails.append(f"3: robot_limit {lesson.get('robot_limit')!r} is not one of {LIMITS}")
    if lesson.get("type") not in ("interface_fact", "strategy"):
        fails.append(f"3: type {lesson.get('type')!r} is not interface_fact or strategy")
    seen = lesson.get("seen_with") or ""
    seen = (" ".join(seen) if isinstance(seen, list) else seen).lower()
    allowed = set().union(*(TASK_SEEN[t] for t in source_tasks))
    present = {o for o, rx in SEEN_OBJS.items() if re.search(rx, GENERIC_BOX.sub(" ", seen))}
    wrong = present - allowed
    if "gates" in wrong and not re.search(r"\bgates?\b|slab", seen):   # a "gap" alone is fine in any task
        wrong.discard("gates")
    if wrong:
        fails.append(f"4: 'seen_with' mentions {sorted(wrong)}, which the source task(s) do not have")
    if not present:
        notes.append("4: 'seen_with' names no object of the source task")
    if lesson.get("type") == "interface_fact":
        nums = numbers(lesson.get("fix", "") + " " + lesson.get("condition", ""))
        known = numbers(interface_text())
        if nums and nums <= known:
            notes.append(f"5: interface fact whose numbers {sorted(nums)} all appear in the policy prompt "
                         f"(possibly redundant)")
        notes.append("5: interface fact: numbers to be checked against the calibration experiments (E1, E2)")
    if lesson.get("unattributed") is True:
        notes.append("unattributed: the model could not support it from the table or traces")
    cp = lesson.get("code_pattern") or ""
    if cp and cp.count("\n") + 1 > 15:
        notes.append(f"code_pattern has {cp.count(chr(10)) + 1} lines (limit 15)")
    return fails, notes


REPAIR = """\
# Task: fix one lesson so it passes the automatic wording checks

A lesson was extracted from a revision of a control policy for a simulated humanoid robot. Lessons
must help someone writing a policy for a DIFFERENT task with the same robot, so they are worded by the
role things play, not by what they are. The lesson below failed these checks:

{fails}

Rules:
- "condition" and "fix" use roles (something to touch, something to move, something to avoid, a passage
  to get through) and numbers relative to the robot. No object names (button, panel, wall, box, goal,
  gate, shelf, marker, ...), no task names, seeds, layouts or world coordinates in "condition", "fix" or
  "code_pattern". Object names belong only in "seen_with". Coordinates in the pelvis frame and
  velocities are fine.
- "seen_with" describes the source situation, which had these objects: {objects}.
- "robot_limit" is one of: {limits}.
- Change only what the checks require; keep the meaning, the numbers about the robot and the evidence.

The lesson:
```json
{lesson}
```

Answer with the corrected lesson only, as one ```json block with the same fields.
"""

OBJ_DESC = {"box": "a box to push", "goal": "a floor goal marker", "button": "a button",
            "panel": "the panel it is mounted on", "wall": "a wall", "gates": "two wall slabs with a gap"}


def repair_prompt(lesson, fails):
    objs = sorted(set().union(*(TASK_SEEN[t] for t in {lesson["task"]})))
    body = {k: lesson.get(k) for k in FIELDS}
    return REPAIR.format(fails="\n".join(f"- {f}" for f in fails),
                         objects=", ".join(OBJ_DESC[o] for o in objs), limits=", ".join(LIMITS),
                         lesson=json.dumps(body, indent=1))

# ---------------------------------------------------------------- M3 merge

MERGE = """\
# Task: merge lessons about a robot into one memory

Below are lessons extracted from revisions of Python control policies for a simulated humanoid robot.
Each came from one revision that measurably helped on some task. Someone will later read the merged
memory while writing a policy for a NEW task with the same robot, so the memory is about the robot,
organised by the robot limit each lesson pushes against.

## The robot's interface (what a policy sees and commands)
{interface}

## Robot limits
{limits}

## The lessons
Fields: "id"; "kind" (success = what made a task succeed; failure_reduction = what cut collisions,
balance losses or falls without by itself completing the task); "type" (interface_fact = a fact about
the robot; strategy = how to act); "robot_limit"; "condition"; "fix"; "code_pattern" (optional);
"not_tested"; "seen_with" (the concrete situation); "task" and "group" (anonymous labels: a group is one
start policy on one task; lessons from the same group are one piece of evidence, not independent
confirmations); "evidence" (the measured effect of the revision).

```json
{lessons}
```

## What to do
1. Merge lessons that say the same thing. Merge only within the same robot_limit, and never merge a
   success lesson with a failure_reduction lesson. Lessons from the same group confirm each other less
   than lessons from different groups.
2. Write each merged lesson's "condition" and "fix" in the same general terms (roles such as something
   to touch, something to move, something to avoid, a passage to get through; numbers relative to the
   robot; no object names, task labels or world coordinates). Broaden the wording beyond a source's own
   wording ONLY when the merged sources come from more than one task; a lesson seen in one task keeps
   that task's narrower condition. Keep the robot's numbers (ranges where sources differ).
3. Keep interface facts and strategies apart (do not merge an interface_fact with a strategy).
4. Flag lessons that contradict each other, with a one-line note on what they disagree about. Keep both
   in the memory; do not resolve a contradiction by dropping one side.
5. Every input id must appear in exactly one merged lesson's "from" list. A lesson that merges with
   nothing becomes a merged lesson of its own (copy its condition and fix unchanged).
6. For each merged lesson, "code_from" is the id of the one source whose code_pattern best shows the
   idea, or null.

Write your reasoning first, then the result as the last thing in your answer, in one ```json block:
```json
{{"merged": [
  {{"id": "M1", "kind": "success" | "failure_reduction", "type": "interface_fact" | "strategy",
   "robot_limit": "<limit>", "condition": "...", "fix": "...", "not_tested": "...",
   "from": ["<input id>", ...], "code_from": "<input id>" | null}}
 ],
 "contradictions": [{{"ids": ["M3", "M7"], "note": "..."}}]}}
```
"""


def anon_maps(target, seed=20261220):
    """Anonymous task labels for the four source tasks, and group labels within them."""
    src = [t for t in TASKS if t != target]
    random.Random(f"{seed}/{target}").shuffle(src)
    return {t: f"task_{chr(65 + i)}" for i, t in enumerate(src)}


# With written reasoning, the push_then_press merge hit the 65,536-token output limit, so it is asked for the
# result only. The other four write their reasoning first.
ANSWER_ONLY_TARGETS = ("push_then_press",)
ANSWER_ONLY = ("Do not write out your reasoning (think it through, but keep the answer short): answer with only "
               "the result, in one ```json block:")


def merge_inputs(lessons, target):
    """Lessons whose source is not the target, anonymised; returns (prompt, id map new->original)."""
    tmap = anon_maps(target)
    gmap, idmap, rows = {}, {}, []
    use = [l for l in lessons if l["task"] != target and not l.get("dropped")]
    use.sort(key=lambda l: (LIMITS.index(l["robot_limit"]) if l["robot_limit"] in LIMITS else 99,
                            l["type"], l["kind"], l["source"]))
    for i, l in enumerate(use, 1):
        if l["group"] not in gmap:
            k = sum(1 for v in gmap.values() if v.startswith(tmap[l["task"]] + "/")) + 1
            gmap[l["group"]] = f"{tmap[l['task']]}/p{k}"
        g = gmap[l["group"]]
        lid = f"L{i:03d}"
        idmap[lid] = l["id"]
        rows.append({"id": lid, "kind": l["kind"], "type": l["type"], "robot_limit": l["robot_limit"],
                     "condition": l["condition"], "fix": l["fix"], "code_pattern": l.get("code_pattern") or None,
                     "not_tested": l["not_tested"], "seen_with": l["seen_with"], "task": tmap[l["task"]],
                     "group": g, "evidence": l["evidence_summary"]})
    name_rx = re.compile("|".join(re.escape(t).replace("_", "[ _]") for t in TASKS), re.I)
    for r in rows:   # the prompt never names a task (in particular not the held-out one)
        for k, v in r.items():
            if isinstance(v, str) and k not in ("task", "group", "id"):
                r[k] = name_rx.sub(lambda m: "push" if m.group(0).lower().startswith("box") else "task", v)
    tmpl = MERGE
    if target in ANSWER_ONLY_TARGETS:
        tmpl = tmpl.replace("Write your reasoning first, then the result as the last thing in your answer, in one ```json block:",
                            ANSWER_ONLY)
        assert ANSWER_ONLY in tmpl
    text = tmpl.format(interface=interface_text(), limits=ROBOT_LIMITS,
                       lessons=json.dumps(rows, indent=1, ensure_ascii=False))
    return text, idmap


def parse_json_block(text):
    blocks = re.findall(r"```json\s*(.*?)```", text or "", re.S)
    if not blocks:
        return None, "no json block"
    try:
        return json.loads(blocks[-1]), None
    except Exception as exc:
        return None, f"invalid json: {exc}"[:200]


TASK_IN_RX = re.compile(r"\s+in (?:the )?(?:" + "|".join(TASKS) + r")(?: task)?\b")


def strip_task_names(text):
    """seen_with must not name tasks: removes ' in <task>'."""
    out = TASK_IN_RX.sub("", text)
    assert not any(t in out for t in TASKS), f"task name left in seen_with: {out!r}"
    return out


def postprocess(target, merged_out, idmap, lessons, cap=3):
    """Code part of M3: validate coverage, support counts, wording breadth, per-group cap, order."""
    by_id = {l["id"]: l for l in lessons}
    log, seen = [], {}
    merged = []
    for m in merged_out.get("merged", []):
        src = []
        for lid in m.get("from", []):
            if lid not in idmap:
                log.append(f"{m.get('id')}: unknown input id {lid} ignored")
            elif lid in seen:
                log.append(f"{m.get('id')}: {lid} already in {seen[lid]}; kept there only")
            else:
                seen[lid] = m.get("id")
                src.append(idmap[lid])
        if not src:
            log.append(f"{m.get('id')}: no valid sources, dropped")
            continue
        merged.append(dict(m, sources=src))
    for lid, orig in idmap.items():
        if lid not in seen:
            l = by_id[orig]
            log.append(f"{lid} ({orig}) was in no merged lesson: added as its own lesson")
            merged.append({"id": f"X{lid}", "kind": l["kind"], "type": l["type"], "robot_limit": l["robot_limit"],
                           "condition": l["condition"], "fix": l["fix"], "not_tested": l["not_tested"],
                           "from": [lid], "code_from": lid, "sources": [orig]})
    inv = {v: k for k, v in idmap.items()}
    for m in merged:
        S = [by_id[s] for s in m["sources"]]
        m["groups"] = sorted({s["group"] for s in S})
        m["tasks"] = sorted({s["task"] for s in S})
        m["arms"] = sorted({s["source"].split("/")[1] for s in S})
        m["best_heldout_gain"] = max(s["heldout_gain"] for s in S)
        m["seen_with"] = list(dict.fromkeys(strip_task_names(x) for x in sorted({s["seen_with"] for s in S}, key=lambda x: (len(x), x))))
        m["evidence"] = [f"{s['source']}: {s['evidence_summary']}" for s in S]
        cf = m.get("code_from")
        m["code_pattern"] = by_id[idmap[cf]].get("code_pattern") if cf in idmap and idmap[cf] in m["sources"] else None
        m["audit"] = []
        if len({s["robot_limit"] for s in S} | {m.get("robot_limit")}) > 1:
            m["audit"].append(f"sources span robot limits {sorted({s['robot_limit'] for s in S})}")
        if len({s["kind"] for s in S} | {m.get("kind")}) > 1:
            m["audit"].append("mixes success and failure_reduction sources")
        if len({s["type"] for s in S} | {m.get("type")}) > 1:
            m["audit"].append("mixes interface_fact and strategy sources")
        if len(S) == 1 and (m.get("condition"), m.get("fix")) != (S[0]["condition"], S[0]["fix"]):
            m["audit"].append("single source: condition/fix restored to the source wording")
            m["condition"], m["fix"] = S[0]["condition"], S[0]["fix"]
        elif len(m["tasks"]) == 1 and len(S) > 1:
            m["audit"].append("several sources from one task: check the wording is no broader than theirs")
        fails, notes = check(m, set(m["tasks"]))
        m["audit"] += fails + [n for n in notes if not n.startswith("4:")]
        m["from_input_ids"] = [inv[s] for s in m["sources"]]
    # cap: at most `cap` lessons per group among lessons that group alone supports
    dropped = []
    for g in sorted({m["groups"][0] for m in merged if len(m["groups"]) == 1}):
        own = [m for m in merged if m["groups"] == [g]]
        if len(own) > cap:
            own.sort(key=lambda m: (-m["best_heldout_gain"], -len(m["arms"]), -len(m["sources"])))
            for m in own[cap:]:
                dropped.append(dict(m, drop_reason=f"group {g} cap of {cap}"))
            merged = [m for m in merged if m not in own[cap:]]
    merged.sort(key=lambda m: (-len(m["groups"]), -len(m["tasks"]), -m["best_heldout_gain"],
                               LIMITS.index(m["robot_limit"]) if m["robot_limit"] in LIMITS else 99))
    for i, m in enumerate(merged, 1):
        m["mid"] = f"{target[:2].upper()}{i:02d}"
    return merged, dropped, log


def render(merged, contradictions=()):
    """Prompt text of one memory, grouped by kind."""
    title = {"success": "What made tasks succeed",
             "failure_reduction": "What reduced collisions, balance losses or falls (did not by itself complete the task)"}
    out = ["## Experience memory: lessons about this robot from earlier tasks",
           "Each lesson comes from policy revisions that measurably helped on a different task with the same "
           "robot. They are about the robot, not about your task: use those that apply."]
    for kind in ("success", "failure_reduction"):
        ms = [m for m in merged if m["kind"] == kind]
        if not ms:
            continue
        out.append(f"\n### {title[kind]}")
        for m in ms:
            lim = m["robot_limit"].replace("_", " ").capitalize()
            tag = " (robot fact)" if m["type"] == "interface_fact" else ""
            cond = re.sub(r"^\s*when\s+", "", m["condition"], flags=re.I).rstrip(".")
            s = (f"\n**[{m['mid']}] {lim}{tag}.** When {cond}: "
                 f"{m['fix'].rstrip('.')}.")
            if m.get("code_pattern"):
                s += "\n```python\n" + m["code_pattern"].strip("\n") + "\n```"
            s += (f"\n*Not tested: {m['not_tested'].rstrip('.')}. Seen with: {m['seen_with'][0].rstrip('.')}. "
                  f"Seen in {len(m['groups'])} start polic{'y' if len(m['groups']) == 1 else 'ies'} across "
                  f"{len(m['tasks'])} task{'s' if len(m['tasks']) > 1 else ''}.*")
            out.append(s)
    if contradictions:
        out.append("\n### Lessons that disagree")
        for c in contradictions:
            out.append(f"- {', '.join(c['ids'])}: {c['note']}")
    return "\n".join(out) + "\n"

# ---------------------------------------------------------------- M4 wording test

WORDING_TASKS = """\
### Task W1: door
The robot starts standing. A hinged door (0.9 m wide, 2.0 m tall, hinge on one side) closes a doorway
in a wall in front of the robot (positions vary). The door swings away from the robot when pushed
(it starts to swing at about 8 N at its free edge). Push the door open by hand and walk through the
doorway to a floor mark behind it. Touching the wall or the door frame counts as a collision; the
hands, arms and torso may touch the door. Time limit: 60 s.

### Task W2: cart
The robot starts standing. A wheeled cart (0.6 x 0.4 x 0.9 m, 8 kg, rolls easily, starts at about 5 N)
stands on the floor; a doorway 0.9 m wide in a wall and a floor mark beyond it are elsewhere (positions
vary). Push the cart through the doorway so that its centre ends within 0.15 m of the floor mark and
stays there for 1 s. Any body part may touch the cart; touching the wall or the door frame counts as a
collision, and so does the cart touching them. Time limit: 60 s.

### Task W3: call button
The robot starts standing. Beside a doorway 0.8 m wide in a wall is a call button at 1.0 m above the
ground, mounted on the wall (positions vary). Press the call button with either hand (it counts as
pressed when pushed in by 10 mm, about 2 N); the doorway opens 2 s later. Then walk through the
doorway to a floor mark behind it. Touching the wall or the door frame with any body part, or the
button with anything but a hand, counts as a collision. Time limit: 60 s.
"""

WORDING = """\
# Task: which lessons apply to these new tasks?

Below is an experience memory: lessons about a simulated humanoid robot, learned on earlier tasks. Then
three new tasks for the same robot. For every lesson and every task, decide whether the lesson applies,
and if it does, say concretely what a policy for that task would do differently because of it (a
specific behaviour, threshold or check, with numbers where the lesson gives them). If you cannot name a
concrete change, the lesson does not apply. Do not give credit for generic advice.

## The robot's interface
{interface}

{memory}

## The new tasks
{tasks}

Answer with your reasoning first, then one ```json block as the last thing in your answer:
```json
{{"lessons": {{"<lesson id>": {{"W1": "<concrete change>" | null, "W2": "..." | null, "W3": "..." | null}}}}}}
```
Include every lesson id.
"""


def wording_prompt(memory_md):
    return WORDING.format(interface=interface_text(), memory=memory_md, tasks=WORDING_TASKS)


REWORD = """\
# Task: reword lessons that are too tied to the scenes they came from

These lessons about a simulated humanoid robot were judged to apply concretely to none of three new
tasks (a hinged door to push open and walk through, a wheeled cart to push through a doorway, a call
button beside a doorway). Reword each one so that it says what it teaches about the robot in terms a
writer of a different task could use: roles (something to touch, something to move, something to avoid,
a passage to get through) and numbers relative to the robot. Do not claim more than the lesson's
evidence supports: if the lesson really only fits its source situation, return it unchanged and say so.

## Robot limits
{limits}

## The lessons
```json
{lessons}
```

Answer with one ```json block: {{"lessons": [{{"id": "...", "condition": "...", "fix": "...",
"unchanged_reason": null | "..."}}]}}
"""


def reword_prompt(ms):
    rows = [{"id": m["mid"], "robot_limit": m["robot_limit"], "type": m["type"], "condition": m["condition"],
             "fix": m["fix"], "not_tested": m["not_tested"], "seen_with": m["seen_with"][0]} for m in ms]
    return REWORD.format(limits=ROBOT_LIMITS, lessons=json.dumps(rows, indent=1, ensure_ascii=False))
