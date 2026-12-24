"""AS3 experience memory: inventory of AS2 refinement cases, re-run planning, filter (steps M0 and M1, docs/REPRODUCE.md).

Stdlib only (runs under any python3).

  cache  = build_episode_cache(paths)            # compact summaries of saved episodes
  cases  = load_cases(as2_dir)                   # one record per AS2 iteration
  table  = before_after(cache, parent_eps, cand_eps, seeds)

Vocabulary used throughout:
  parent     the policy current when an iteration was written (start policy or last accept)
  candidate  the policy that iteration produced
  tag        the episode-file prefix AS2 used for a policy in a rep: it0 = start, it<i> = iteration i
  group      <task>/<start policy name>: rep k of a task starts from the same policy in all arms
"""
import gzip, hashlib, json, os, pathlib, re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from paths import EXPERIMENTS, locate, rel

AS2 = EXPERIMENTS / "as2_neon"
OUT = EXPERIMENTS / "as3_memory"
TASKS = ["obstacle_button", "box_push", "narrow_gate_button", "low_shelf_button", "push_then_press"]
TRAIN, HELDOUT = list(range(10)), list(range(10, 30))
SELECT_SEEDS = [0, 1]          # the AS2 gate seeds; Track B is judged only on the other 8
JUDGE_SEEDS = list(range(2, 10))


def sha(text):
    return hashlib.sha1(text.encode()).hexdigest()[:10]


# ---------------------------------------------------------------- episode summaries

SUMMARY_SCHEMA = 2   # bump when summarize_episode changes; older cache entries are rebuilt


def summarize_episode(path):
    """Compact, analysis-ready view of one saved episode (.json.gz)."""
    try:
        with gzip.open(path, "rt") as fh:
            e = json.load(fh)
    except Exception as exc:                      # unreadable file: report, never guess
        return dict(path=str(path), unreadable=repr(exc)[:200])
    r, run = e["result"], e.get("run", {})
    events = [ev for ev in r["events"] if ev.get("severity") != "info"]
    o = r["outcome"]
    errs = run.get("errors") or []
    return dict(
        path=str(path), task=e["task"], seed=e["seed"], tag=e.get("policy"), code_sha=e.get("code_sha"),
        end=run.get("end"), policy_error=run.get("end") == "policy_error",
        error=(errs[0]["error"].splitlines()[-1][:200] if errs else None),
        result=o["result"], clean=bool(o.get("clean")), success=o["result"] == "success",
        clean_success=o["result"] == "success" and bool(o.get("clean")),
        collisions=o.get("collisions", 0), balance_losses=o.get("balance_losses", 0),
        fall=o["result"] == "fall" or any(ev["type"] == "fall" for ev in events),
        metrics=r.get("metrics", {}), summary=r.get("summary", ""), events=events,
        layout=e.get("layout"), settled=e.get("reset", {}).get("settled"),
        # push_then_press: the box stage was completed (an info event, so not in `events`)
        box_placed=any(ev["type"] == "box_placed" for ev in r["events"]),
        schema=SUMMARY_SCHEMA)


def build_episode_cache(paths, cache_file, workers=12):
    """Summaries keyed by path; reuses cache_file and only reads new paths."""
    cache_file = pathlib.Path(cache_file)
    saved = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    cache = {str(locate(p)): dict(s, path=str(locate(p))) for p, s in saved.items()}
    todo = sorted(p for p in {str(p) for p in paths}
                  if p not in cache or cache[p].get("schema") != SUMMARY_SCHEMA and "unreadable" not in cache[p])
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            for s in ex.map(summarize_episode, todo, chunksize=8):
                cache[s["path"]] = s
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({rel(p): dict(s, path=rel(p)) for p, s in cache.items()}))
        tmp.replace(cache_file)
    return cache


# ---------------------------------------------------------------- cases

def load_cases(as2_dir=AS2):
    """One record per AS2 iteration, with parent/candidate identity and episode locations."""
    as2_dir = pathlib.Path(as2_dir)
    cases = []
    for tf in sorted(as2_dir.glob("*/*/rep*/trajectory.json")):
        t = json.loads(tf.read_text())
        rep_dir = tf.parent
        start = locate(t["start_policy"])
        group = f"{t['task']}/{start.parent.name}"
        parent_tag, parent_file = "it0", start
        prev_tag, history = None, []            # history: rejected iterations since the last accept
        for it in t["iterations"]:
            i = it["i"]
            cand_file = rep_dir / f"iter{i}" / "policy.py"
            seeds = sorted(int(s) for s in it["eval"]["per_seed"])
            fb_from = it.get("fb_from")
            fb_tag = parent_tag if fb_from == "current" else prev_tag
            cases.append(dict(
                id=f"{t['task']}/{t['mode']}/rep{t['rep']}/it{i}", task=t["task"], mode=t["mode"], rep=t["rep"],
                i=i, group=group, accepted=bool(it.get("accepted")),
                rep_dir=str(rep_dir), iter_dir=str(rep_dir / f"iter{i}"),
                parent_tag=parent_tag, parent_file=str(parent_file),
                cand_tag=f"it{i}", cand_file=str(cand_file),
                parent_sha=sha(parent_file.read_text()) if parent_file.exists() else None,
                cand_sha=sha(cand_file.read_text()) if cand_file.exists() else None,
                cand_seeds=seeds, gate_stopped=bool(it["eval"].get("gate_failed")),
                fb_from=fb_from, fb_seed=it.get("fb_seed"), fb_tag=fb_tag,
                history=list(history), diff_lines=it.get("diff_lines"),
                finish=it.get("finish"), usd=it.get("usd")))
            if it.get("accepted"):
                parent_tag, parent_file, history = f"it{i}", cand_file, []
            else:
                history.append(f"it{i}")
            prev_tag = f"it{i}"
    return cases


def rep_episode(rep_dir, tag, seed):
    return str(pathlib.Path(rep_dir) / "episodes" / f"{tag}_s{seed}.json.gz")


def all_as2_episode_paths(as2_dir=AS2):
    return [str(p) for p in pathlib.Path(as2_dir).glob("**/episodes/*.json.gz")]


def heldout_index(as2_dir=AS2, extra_dirs=()):
    """policy sha -> {seed: episode path} for every saved held-out evaluation (AS2 + re-runs)."""
    as2_dir = pathlib.Path(as2_dir)
    idx = {}
    for tf in sorted(as2_dir.glob("*/*/rep*/trajectory.json")):
        t = json.loads(tf.read_text())
        if t.get("final_policy") and locate(t["final_policy"]).exists():
            s = sha(locate(t["final_policy"]).read_text())
            for seed in HELDOUT:
                p = tf.parent / "episodes" / f"final_heldout_s{seed}.json.gz"
                if p.exists():
                    idx.setdefault(s, {})[seed] = str(p)
        start = locate(t["start_policy"])
        d = as2_dir / t["task"] / "start_heldout" / start.parent.name / "episodes"
        s = sha(start.read_text())
        for p in d.glob("*.json.gz"):
            seed = int(p.name.rsplit("_s", 1)[1].split(".")[0])
            idx.setdefault(s, {})[seed] = str(p)
    for d in extra_dirs:                          # re-runs: <dir>/<sha>/s<seed>.json.gz
        for p in pathlib.Path(d).glob("*/s*.json.gz"):
            idx.setdefault(p.parent.name, {})[int(p.name[1:].split(".")[0])] = str(p)
    return idx


# ---------------------------------------------------------------- before/after table

def speed_band(v):
    v = abs(v or 0.0)
    return "still(<0.1)" if v < 0.1 else "slow(0.1-0.4)" if v < 0.4 else "medium(0.4-0.8)" if v < 0.8 else "fast(>=0.8)"


def flags(ep):
    """Episode-level failure flags used by Track B (policy-error episodes are handled by the caller)."""
    col = any(ev["type"] == "unwanted_contact" and ev.get("kind") == "collision" for ev in ep["events"])
    bal = any(ev["type"] == "balance_loss" for ev in ep["events"])
    return dict(collision=col, balance_loss=bal, fall=ep["fall"], unsafe=col or bal or ep["fall"])


def side(eps):
    """Aggregate a list of episode summaries (one policy, several seeds)."""
    ok = [e for e in eps if not e.get("policy_error")]
    by_type, by_contact, by_mode = Counter(), Counter(), Counter()
    for e in ok:
        for ev in e["events"]:
            if ev.get("severity") != "failure" and ev["type"] != "unwanted_contact":
                continue
            by_type[ev["type"]] += 1
            if ev["type"] in ("unwanted_contact", "task_contact"):
                key = f"{ev.get('link_group', '?')}>{ev.get('object', '?')}"
                by_contact[f"{key} {ev.get('kind', '')}".strip()] += 1
                by_mode[f"{ev.get('commanded_mode', '?')}/{speed_band(ev.get('base_speed'))}"] += 1
    outcomes = Counter(("clean success" if e["clean_success"] else e["result"] + ("" if e["clean"] else " (not clean)"))
                       for e in ok)
    fl = [flags(e) for e in ok]
    return dict(n=len(eps), policy_errors=sum(1 for e in eps if e.get("policy_error")),
                clean_success=sum(e["clean_success"] for e in ok), success=sum(e["success"] for e in ok),
                outcomes=dict(outcomes), unsafe_episodes=sum(f["unsafe"] for f in fl),
                collision_episodes=sum(f["collision"] for f in fl),
                balance_loss_episodes=sum(f["balance_loss"] for f in fl), fall_episodes=sum(f["fall"] for f in fl),
                failure_events=dict(by_type), contacts=dict(by_contact), contacts_by_mode_speed=dict(by_mode),
                progress=progress(ok))


PROGRESS_KEYS = {          # metric -> (larger is better?, tolerance for "no worse")
    "button_max_depth_mm": (True, 2.0), "hand_to_button_min_m": (False, 0.05),
    "box_goal_dist_min_m": (False, 0.10), "box_goal_dist_final_m": (False, 0.10),
}


PRESS_DEPTH_MM = 10.0     # tasks/scene.py: the button counts as pressed at 10 mm


def progress_value(e, k):
    """Per-episode progress value, capped where more is no better:
    - button depth is capped at the press depth (deeper than 10 mm is not more progress);
    - in push_then_press, once the box stage is done (box held at the goal), the box distances count
      as reached (0): where the box ends up afterwards does not affect success."""
    v = e["metrics"].get(k)
    if not isinstance(v, (int, float)):
        return None
    if k == "button_max_depth_mm":
        return min(v, PRESS_DEPTH_MM)
    if k.startswith("box_goal_dist") and e.get("box_placed"):
        return 0.0
    return v


def progress(eps):
    """Median of the task-progress metrics present (used for 'progress no worse')."""
    out = {}
    for k in PROGRESS_KEYS:
        vals = sorted(v for v in (progress_value(e, k) for e in eps) if v is not None)
        if vals:
            out[k] = vals[len(vals) // 2]
    return out


def before_after(cache, parent_paths, cand_paths):
    """parent_paths/cand_paths: {seed: path}; compares on the seeds both have."""
    seeds = sorted(set(parent_paths) & set(cand_paths))
    P = [cache[parent_paths[s]] for s in seeds if parent_paths[s] in cache]
    C = [cache[cand_paths[s]] for s in seeds if cand_paths[s] in cache]
    return dict(seeds=seeds, before=side(P), after=side(C))


def progress_no_worse(before, after):
    """Every progress metric present in both: the candidate's median is not worse beyond tolerance."""
    worse = []
    for k, (up, tol) in PROGRESS_KEYS.items():
        if k in before and k in after:
            d = after[k] - before[k]
            if (d < -tol) if up else (d > tol):
                worse.append(f"{k}: {before[k]} -> {after[k]}")
    return not worse, worse


def failure_types(side_):
    return {k for k, v in side_["failure_events"].items() if v}


# ---------------------------------------------------------------- re-run planning

def cand_paths(case):
    return {s: rep_episode(case["rep_dir"], case["cand_tag"], s) for s in case["cand_seeds"]}


def parent_paths(case, seeds=TRAIN):
    return {s: rep_episode(case["rep_dir"], case["parent_tag"], s) for s in seeds}


def train_gain(case, by_id):
    """Clean successes on seeds 0-9, candidate minus parent (None if the candidate stopped at the gate)."""
    if case["gate_stopped"]:
        return None
    return case["_cand_clean"] - case["_parent_clean"]


def annotate(cases, cache):
    """Adds per-case counts used for planning (train clean, gate-seed failure events)."""
    for c in cases:
        P, C = parent_paths(c), cand_paths(c)
        pe = [cache[P[s]] for s in TRAIN if P[s] in cache]
        ce = [cache[C[s]] for s in c["cand_seeds"] if C[s] in cache]
        c["_parent_clean"] = sum(e["clean_success"] for e in pe)
        c["_cand_clean"] = sum(e["clean_success"] for e in ce)
        c["train_gain"] = None if c["gate_stopped"] else c["_cand_clean"] - c["_parent_clean"]
        sel = [s for s in SELECT_SEEDS if s in C and C[s] in cache and P[s] in cache]
        fe = lambda e: sum(1 for ev in e["events"] if ev.get("severity") == "failure")
        b = sum(fe(cache[P[s]]) for s in sel); a = sum(fe(cache[C[s]]) for s in sel)
        c["select"] = dict(seeds=sel, parent_failure_events=b, cand_failure_events=a,
                           cand_policy_errors=sum(cache[C[s]]["policy_error"] for s in sel),
                           halved=bool(sel) and b > 0 and a <= 0.5 * b
                           and not any(cache[C[s]]["policy_error"] for s in sel))
    return cases


# ---------------------------------------------------------------- inventory (M0a)

def inventory(cache, out_file=OUT / "cases.jsonl"):
    """Writes one line per AS2 iteration: identity, selection counts, AS2 before/after table."""
    cases = annotate(load_cases(), cache)
    with open(out_file, "w") as fh:
        for c in cases:
            C = cand_paths(c)
            P = parent_paths(c, seeds=c["cand_seeds"])
            fb = (rep_episode(c["rep_dir"], c["fb_tag"], c["fb_seed"])
                  if c.get("fb_tag") and c.get("fb_seed") is not None else None)
            row = {k: v for k, v in c.items() if not k.startswith("_")}
            row.update(parent_train_clean=c["_parent_clean"], cand_clean=c["_cand_clean"],
                       fb_episode=fb if fb and fb in cache else None,
                       as2_table=before_after(cache, P, C))
            row.update({k: rel(row[k]) for k in ("rep_dir", "iter_dir", "parent_file", "cand_file", "fb_episode") if row[k]})
            fh.write(json.dumps(row) + "\n")
    return cases


# ---------------------------------------------------------------- filter (M1)

REEVAL = OUT / "reeval"
SAFETY_TYPES = {"fall", "balance_loss", "unwanted_contact", "button_pressed_by_body", "box_tipped",
                "self_contact"}      # "no new kind of failure" is checked on these


def reeval_paths(sha, seeds, kind="train"):
    return {s: str(REEVAL / kind / sha / f"s{s}.json.gz") for s in seeds}


def heldout_clean(ho, sha, cache):
    eps = ho.get(sha, {})
    if len(eps) < len(HELDOUT) or not all(eps[s] in cache for s in HELDOUT):
        return None
    return sum(cache[eps[s]]["clean_success"] for s in HELDOUT)


def drop_error_seeds(P, C, cache):
    """Policy-error rule: >1 error episode on either side drops the case; one error drops that seed."""
    pe = [s for s in P if cache[P[s]].get("policy_error")]
    ce = [s for s in C if cache[C[s]].get("policy_error")]
    if len(pe) > 1 or len(ce) > 1:
        return None, None, f"policy errors parent {len(pe)}, candidate {len(ce)}"
    bad = set(pe) | set(ce)
    return ({s: p for s, p in P.items() if s not in bad}, {s: p for s, p in C.items() if s not in bad},
            f"seed(s) {sorted(bad)} left out (policy error)" if bad else None)


def rerun_spread(cases, cache):
    """|unsafe episodes, re-run - AS2| of Track B parents on the judge seeds (run-to-run noise)."""
    out = {}
    for c in cases:
        sha = c["parent_sha"]
        if sha in out:
            continue
        R = reeval_paths(sha, JUDGE_SEEDS)
        A = parent_paths(c, JUDGE_SEEDS)
        if not all(R[s] in cache and A[s] in cache for s in JUDGE_SEEDS):
            continue
        u = lambda ps: sum(flags(cache[ps[s]])["unsafe"] for s in JUDGE_SEEDS if not cache[ps[s]].get("policy_error"))
        out[sha] = dict(task=c["task"], as2=u(A), rerun=u(R), diff=abs(u(A) - u(R)),
                        clean_as2=sum(cache[A[s]]["clean_success"] for s in JUDGE_SEEDS),
                        clean_rerun=sum(cache[R[s]]["clean_success"] for s in JUDGE_SEEDS))
    return out


def m1(cases, cache, ho):
    """Applies both tracks. Returns (kept, rejected, info)."""
    kept, rejected = [], []
    a_ids = set()
    for c in cases:                                            # Track A
        if not (c["accepted"] and (c["train_gain"] or 0) >= 3):
            continue
        a_ids.add(c["id"])
        P, C, note = drop_error_seeds(parent_paths(c), cand_paths(c), cache)
        why = []
        if P is None:
            why.append(note)
        hp, hc = heldout_clean(ho, c["parent_sha"], cache), heldout_clean(ho, c["cand_sha"], cache)
        if hp is None or hc is None:
            why.append("held-out evaluation missing")
        else:
            ceiling = hc >= 18 and hc >= hp - 1
            if not (hc - hp >= 3 or ceiling):
                why.append(f"held-out {hp} -> {hc}")
        tab = before_after(cache, P, C) if P is not None else None
        if tab:
            down = [k for k, v in tab["before"]["failure_events"].items() if tab["after"]["failure_events"].get(k, 0) < v]
            if not down:
                why.append("no failure type went down")
        rec = dict(id=c["id"], track="A", group=c["group"], task=c["task"], train_gain=c["train_gain"],
                   heldout=dict(n=len(HELDOUT), before=hp, after=hc,
                                evidence=("held at ceiling" if hp is not None and hc is not None and hc - hp < 3 else "gain")),
                   note=note, table=tab, reasons=why)
        (rejected if why else kept).append(rec)
    spread = rerun_spread([c for c in cases if c["select"]["halved"] and c["id"] not in a_ids], cache)
    diffs = sorted(v["diff"] for v in spread.values())
    p90 = diffs[int(0.9 * (len(diffs) - 1))] if diffs else 0
    thr = max(3, p90 + 1)
    for c in cases:                                            # Track B
        if not c["select"]["halved"] or c["id"] in a_ids:
            continue
        P0, C0 = reeval_paths(c["parent_sha"], JUDGE_SEEDS), reeval_paths(c["cand_sha"], JUDGE_SEEDS)
        if not all(P0[s] in cache and C0[s] in cache for s in JUDGE_SEEDS):
            rejected.append(dict(id=c["id"], track="B", group=c["group"], task=c["task"], reasons=["re-runs missing"]))
            continue
        P, C, note = drop_error_seeds(P0, C0, cache)
        why = [note] if P is None else []
        tab = before_after(cache, P, C) if P is not None else None
        route = None
        if tab:
            b, a = tab["before"], tab["after"]
            # Two routes: fewer unsafe episodes, or more clean successes with
            # unsafe episodes not up beyond run-to-run noise. Same threshold for both.
            cut = b["unsafe_episodes"] - a["unsafe_episodes"] >= thr
            gain = (a["clean_success"] - b["clean_success"] >= thr
                    and a["unsafe_episodes"] - b["unsafe_episodes"] < thr)
            route = "+".join(r for r, ok in (("fewer_unsafe", cut), ("more_clean", gain)) if ok)
            if not route:
                why.append(f"unsafe episodes {b['unsafe_episodes']} -> {a['unsafe_episodes']} (need {thr} fewer) "
                           f"and clean successes {b['clean_success']} -> {a['clean_success']} "
                           f"(need {thr} more, unsafe not up by {thr})")
            ok, worse = progress_no_worse(b["progress"], a["progress"])
            if not ok:
                why.append("progress worse: " + "; ".join(worse))
            new = (failure_types(a) - failure_types(b)) & SAFETY_TYPES
            if new:
                why.append(f"new failure type(s): {sorted(new)}")
        rec = dict(id=c["id"], track="B", group=c["group"], task=c["task"], note=note, table=tab, reasons=why,
                   route=(route if tab and not why else None))
        (rejected if why else kept).append(rec)
    return kept, rejected, dict(trackB_threshold=thr, spread_p90=p90, spread=spread)


def m1_report(kept, rejected, info, path=OUT / "m1_kept.md"):
    L = ["# M1: kept cases", "",
         f"Track B threshold: at least {info['trackB_threshold']} fewer unsafe episodes of the 8 judge seeds, or at least "
         f"{info['trackB_threshold']} more clean successes with unsafe episodes not up by {info['trackB_threshold']} "
         f"(run-to-run spread p90 = {info['spread_p90']} over {len(info['spread'])} parents).", ""]
    for track in ("A", "B"):
        ks = [k for k in kept if k["track"] == track]
        L += [f"## Track {track}: {len(ks)} kept", "", "| Case | Group | Evidence |", "|---|---|---|"]
        for k in sorted(ks, key=lambda k: k["id"]):
            t = k["table"]
            ev = (f"train +{k['train_gain']}, held-out {k['heldout']['before']}→{k['heldout']['after']} ({k['heldout']['evidence']})"
                  if track == "A" else
                  f"unsafe {t['before']['unsafe_episodes']}→{t['after']['unsafe_episodes']} of {len(t['seeds'])}, "
                  f"clean {t['before']['clean_success']}→{t['after']['clean_success']} [{k['route']}]")
            L.append(f"| {k['id']} | {k['group']} | {ev}{'; ' + k['note'] if k.get('note') else ''} |")
        L.append("")
    by = Counter((k["track"], k["task"]) for k in kept)
    L += ["## Kept by task", "", "| Task | Track A | Track B | Groups |", "|---|---:|---:|---:|"]
    for t in TASKS:
        L.append(f"| {t} | {by[('A', t)]} | {by[('B', t)]} | {len({k['group'] for k in kept if k['task'] == t})} |")
    L += ["", f"## Rejected: {len(rejected)}", ""]
    def reason_kind(r):
        if r.startswith("unsafe episodes"):
            return "neither fewer unsafe episodes nor more clean successes (by the threshold)"
        return re.split(r"[:(]| -> | \d", r)[0].strip()
    reasons = Counter(reason_kind(r) for x in rejected for r in x["reasons"])
    L += [f"- {r}: {n} (reasons per case can overlap)" if i == 0 else f"- {r}: {n}"
          for i, (r, n) in enumerate(reasons.most_common())]
    # Flag for review (not part of the filter): rejected Track B candidates whose clean successes rose
    # by >= 3 on the 8 judge seeds but failed another check.
    flag = []
    for x in rejected:
        t = x.get("table")
        if x["track"] != "B" or not t:
            continue
        b, a = t["before"], t["after"]
        if a["clean_success"] - b["clean_success"] >= 3:
            flag.append((x["id"], b, a, x["reasons"]))
    if flag:
        L += ["", f"## For review: {len(flag)} rejected Track B candidates with clean successes up by 3 or more",
              "", "Rejected by another check (unsafe up, progress worse, or a new failure type). Judge seeds 2-9.", "",
              "| Case | Clean | Unsafe | Rejected because |", "|---|---|---|---|"]
        for cid, b, a, why in sorted(flag):
            L.append(f"| {cid} | {b['clean_success']}→{a['clean_success']} | "
                     f"{b['unsafe_episodes']}→{a['unsafe_episodes']} | {'; '.join(why).replace('->', '→')} |")
    path.write_text("\n".join(L) + "\n")

