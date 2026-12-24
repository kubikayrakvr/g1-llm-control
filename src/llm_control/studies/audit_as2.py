#!/usr/bin/env python3
"""Post-run validity audit of an AS2 run directory (read-only).

  python audit_as2.py experiments/as2_neon [--jobs 12]

Arms are the mode directories present (events, raw, hybrid, trace, trace_events, ...). Three checks, then a JSON report at OUT/audit.json (exit 1 on any failure):
  1. Paired baseline: rep k of a task starts from the same policy (path + sha) in every
     arm; the shared start held-out evaluation is identical in all trajectories and on disk;
     every arm's start train evaluation really ran that policy.
  2. Completeness: every evaluation in every trajectory has exactly its seeds (train 0-9,
     gate-failed candidates exactly the gate seeds, held-out 10-29); every episode file loads,
     carries the right task/seed/tag/code sha, started from a settled reset, has run.steps > 0,
     a non-empty state log, and re-extracting it reproduces the stored outcome.
  3. Final policy: final_policy is the last accepted candidate (or the start policy if none was
     accepted), final_eval equals that candidate's evaluation, accepted candidates strictly
     improve, and the held-out episodes ran exactly that code.
"""
import argparse, gzip, hashlib, json, pathlib, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import locate, rel

TRAIN, GATE, HELDOUT = list(range(10)), [0, 1], list(range(10, 30))


def sha(text):
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def check_episode(args):
    """-> (path, problems[], steps) for one saved episode."""
    path, task, seed, tag, code_sha, outcome = args
    from analysis.events import extract
    p = []
    try:
        with gzip.open(path, "rt") as fh:
            r = json.load(fh)
    except Exception as e:                               # noqa: BLE001  (report, do not crash)
        return path, [f"unreadable: {type(e).__name__}"], 0, None
    got = (r.get("task"), r.get("seed"), r.get("policy"), r.get("code_sha"))
    if got != (task, seed, tag, code_sha):
        p.append(f"identity {got} != {(task, seed, tag, code_sha)}")
    if not r.get("reset", {}).get("settled"):
        p.append("unsettled reset")
    steps = r.get("run", {}).get("steps", 0)
    note = None
    if not steps or steps <= 0:
        if r["run"].get("end") == "policy_error" and r["run"].get("errors"):
            # the policy failed before its first action: a real (scored) episode, not missing data
            note = "steps=0 policy_error: " + r["run"]["errors"][0]["error"].strip().splitlines()[-1][:80]
        else:
            p.append(f"steps={steps}")
    if len(r.get("actions", [])) != steps:
        p.append(f"actions {len(r.get('actions', []))} != steps {steps}")
    if not r.get("log", {}).get("states"):
        if note is None:
            p.append("empty state log")
    else:
        re = extract(r["log"], r["log"]["meta"]["spec"])["outcome"]
        if re != r["result"]["outcome"]:
            p.append(f"re-extracted outcome {re} != saved {r['result']['outcome']}")
        if outcome is not None and outcome != r["result"]["outcome"]:
            p.append("trajectory outcome != episode file outcome")
    return path, p, steps, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    out = pathlib.Path(a.out).resolve()
    fails, notes, ep_jobs = [], [], []
    cfg = json.loads((out / "run_config.json").read_text())
    same = lambda p: rel(locate(p))                       # saved paths, in one form
    norm = lambda plan: {t: [same(f) for f in files] for t, files in plan.items()}
    plan = norm(cfg["plan"])
    for extra in out.glob("run_config.*.json"):           # all arms must share the plan
        if norm(json.loads(extra.read_text())["plan"]) != plan:
            fails.append(f"{extra.name}: plan differs from run_config.json")
    found = {t.parent.parent.name for t in out.glob("*/*/rep*/trajectory.json")}
    modes = [m for m in ("events", "raw", "hybrid") if m in found] + sorted(found - {"events", "raw", "hybrid"})
    report = dict(paired=[], branches=[])

    def fail(where, msg):
        fails.append(f"{where}: {msg}")

    def want_eval(where, ev, seeds, task, tag, code_sha):
        if ev["seeds"] != seeds:
            fail(where, f"seeds {ev['seeds']} != {seeds}")
        if sorted(int(s) for s in ev["per_seed"]) != seeds:
            fail(where, "per_seed keys differ from seeds")
        clean = success = 0
        for s, row in ev["per_seed"].items():
            if not row["ok"]:
                fail(where, f"seed {s} not ok: {row.get('error')}"); continue
            o = row["outcome"]
            success += o["result"] == "success"; clean += o["result"] == "success" and o["clean"]
            ep_jobs.append((str(locate(row["out"])), task, int(s), tag, code_sha, o))
        if (clean, success) != (ev["clean"], ev["success"]):
            fail(where, f"stored clean/success {ev['clean']}/{ev['success']} != recount {clean}/{success}")

    for task, starts in plan.items():
        for k, start in enumerate(starts):
            start_sha = sha(locate(start).read_text())
            sh_file = out / task / "start_heldout" / pathlib.Path(start).parent.name / "heldout.json"
            sh_disk = json.loads(sh_file.read_text())
            want_eval(f"{task}/start_heldout/{pathlib.Path(start).parent.name}", sh_disk, HELDOUT, task,
                      "start", start_sha)
            trajs = {}
            for mode in modes:
                d = out / task / mode / f"rep{k}"
                w = f"{task}/{mode}/rep{k}"
                if not (d / "trajectory.json").exists():
                    fail(w, "missing trajectory.json"); continue
                t = json.loads((d / "trajectory.json").read_text())
                trajs[mode] = t
                max_iters = t["max_iters"]
                # 1. paired baseline
                if not t.get("done"):
                    fail(w, "not done"); continue
                if (same(t["start_policy"]), t["start_sha"]) != (start, start_sha):
                    fail(w, f"start {t['start_policy']}@{t['start_sha']} != plan {start}@{start_sha}")
                if t["start_heldout"] != sh_disk:
                    fail(w, "start_heldout differs from shared heldout.json")
                if t.get("stopped", "").startswith("budget"):
                    fail(w, f"budget stop: {t['stopped']}")
                # 2. completeness of every evaluation
                want_eval(f"{w}/start_eval", t["start_eval"], TRAIN, task, "it0", start_sha)
                cur_file, cur_eval, cur_clean, accepted = start, t["start_eval"], t["start_eval"]["clean"], []
                if len(t["iterations"]) > max_iters:
                    fail(w, f"{len(t['iterations'])} iterations > max {max_iters}")
                for j, it in enumerate(t["iterations"], 1):
                    iw = f"{w}/it{it['i']}"
                    if it["i"] != j:
                        fail(iw, "iteration numbering gap")
                    pfile = d / f"iter{it['i']}" / "policy.py"
                    psha = sha(pfile.read_text())
                    if psha != it["policy_sha"]:
                        fail(iw, f"policy.py sha {psha} != recorded {it['policy_sha']}")
                    ev = it["eval"]
                    want_eval(iw, ev, GATE if ev["gate_failed"] else TRAIN, task, f"it{it['i']}", psha)
                    gate_ok = all(ev["per_seed"][str(s)]["ok"] and ev["per_seed"][str(s)]["outcome"]["result"] == "success"
                                  and ev["per_seed"][str(s)]["outcome"]["clean"] for s in GATE if str(s) in ev["per_seed"])
                    if gate_ok == ev["gate_failed"]:
                        fail(iw, f"gate_failed={ev['gate_failed']} but gate seeds clean={gate_ok}")
                    should = (not ev["gate_failed"]) and ev["clean"] > cur_clean
                    if should != it["accepted"]:
                        fail(iw, f"accepted={it['accepted']} but rule says {should} (clean {ev['clean']} vs {cur_clean})")
                    if it["accepted"]:
                        accepted.append(it["i"]); cur_file, cur_eval, cur_clean = rel(pfile), ev, ev["clean"]
                # 3. final policy = last accepted candidate
                final_sha = sha(locate(t["final_policy"]).read_text())
                if same(t["final_policy"]) != cur_file:
                    fail(w, f"final_policy {t['final_policy']} != expected {cur_file}")
                if t["final_eval"] != cur_eval:
                    fail(w, "final_eval != evaluation of the last accepted candidate")
                if not accepted and (same(t["final_policy"]) != start or final_sha != start_sha):
                    fail(w, "no accept but final policy is not the start policy")
                if cur_clean < len(TRAIN) and len(t["iterations"]) < max_iters and not t.get("stopped"):
                    fail(w, f"stopped after {len(t['iterations'])} iterations without reason")
                want_eval(f"{w}/heldout", t["heldout"], HELDOUT, task, "final_heldout", final_sha)
                empty = sum(1 for it in t["iterations"]
                            if not (d / f"iter{it['i']}" / "policy.py").read_text().strip())
                report["branches"].append(dict(
                    task=task, mode=mode, rep=k, accepted=accepted, iterations=len(t["iterations"]),
                    empty_answers=empty, stopped=t.get("stopped"),
                    final=("start" if not accepted else f"iter{accepted[-1]}"), final_sha=final_sha,
                    train=[t["start_eval"]["clean"], t["final_eval"]["clean"]],
                    heldout=[t["start_heldout"]["clean"], t["heldout"]["clean"]]))
            done = [m for m in modes if trajs.get(m, {}).get("done")]
            report["paired"].append(dict(task=task, rep=k, start_sha=start_sha,
                                         start={m: trajs[m]["start_eval"]["clean"] for m in done},
                                         start_heldout=sh_disk["clean"]))

    with ProcessPoolExecutor(a.jobs) as ex:
        steps = Counter()
        zero = []
        for path, probs, n, note in ex.map(check_episode, ep_jobs, chunksize=4):
            steps["episodes"] += 1; steps["min_steps"] = min(steps.get("min_steps", 10**9), n)
            if note:
                zero.append(f"{path.replace(str(out) + '/', '')}: {note}")
            for pr in probs:
                fail(path.replace(str(out) + "/", ""), pr)
    report["episodes_checked"], report["min_steps"] = steps["episodes"], steps["min_steps"]
    report["zero_step_policy_errors"] = zero
    if zero:
        notes.append(f"{len(zero)} episodes ended with a policy error before the first step "
                     f"(scored as failures; listed in audit.json zero_step_policy_errors)")
    on_disk = len(list(out.glob("*/*/rep*/episodes/*.json.gz"))) + len(list(out.glob("*/start_heldout/*/episodes/*.json.gz")))
    referenced = len({j[0] for j in ep_jobs})
    report["episodes_on_disk"], report["episodes_referenced"] = on_disk, referenced
    if on_disk != referenced:
        notes.append(f"{on_disk - referenced} episode files on disk are not referenced by any trajectory")
    report["failures"], report["notes"] = fails, notes
    (out / "audit.json").write_text(json.dumps(report, indent=1))

    br = report["branches"]
    print(f"branches {len(br)}; no accept {sum(not b['accepted'] for b in br)}; "
          f"episodes checked {report['episodes_checked']} (min steps {report['min_steps']}); "
          f"on disk {on_disk}, referenced {referenced}")
    print(f"arms {modes}; paired start train clean:")
    for p in report["paired"]:
        print(f"  {p['task']:20s} rep{p['rep']}: {p['start']}")
    for n in notes:
        print("NOTE", n)
    print(f"{len(fails)} failures")
    for f in fails[:60]:
        print("FAIL", f)
    return int(bool(fails))


if __name__ == "__main__":
    sys.exit(main())
