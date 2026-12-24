#!/usr/bin/env python3
"""Audit and progress table of a running (or finished) AS3b, next to AS2's trace_events arm. Read-only.

  python3 as3b_check.py [--procs 2] [--dir experiments/as3b_refine]

For every evaluation saved so far: the episodes load, ran the recorded code on the right task and seed from a settled
start, and re-extracting them gives the saved outcome (audit_as2.check_episode). For every rep: same start
policy as AS2's rep, and a frozen memory exactly once in each prompt.
Exit code 1 on any problem.
"""
import argparse, hashlib, json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor

from audit_as2 import check_episode, sha          # also puts src/llm_control on the path
from paths import EXPERIMENTS, locate, rel

E = EXPERIMENTS
TASKS = ["obstacle_button", "box_push", "narrow_gate_button", "low_shelf_button", "push_then_press"]


def episode(j):
    path, p, steps, note = check_episode(j)
    return path, p, note


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=2); ap.add_argument("--dir", default=str(E / "as3b_refine"))
    a = ap.parse_args(); B = pathlib.Path(a.dir); bad, jobs, rows = [], [], []
    frozen = json.loads((E / "as3_memory/hashes.json").read_text())["sha256"]
    memory = {}
    for t in TASKS:
        raw = (E / f"as3_memory/memory_{t}.md").read_bytes(); h = hashlib.sha256(raw).hexdigest()
        if h not in frozen.values():
            bad.append(f"memory_{t}.md is not the frozen file")
        memory[t] = raw.decode().strip()

    def add(where, ev, t, tag, code):
        for s, r in ev["per_seed"].items():
            if r["ok"]:
                jobs.append((str(locate(r["out"])), t, int(s), tag, code, r["outcome"]))
            else:
                bad.append(f"{where} seed {s}: {r.get('error')}")

    plan = json.loads((B / "run_config.json").read_text())["plan"]
    for t in plan:
        for k in range(len(plan[t])):
            d = B / t / "trace_events" / f"rep{k}"; f = d / "trajectory.json"; old = json.loads((E / "as2_neon" / t / "trace_events" / f"rep{k}" / "trajectory.json").read_text())
            start = old["start_heldout"]["clean"]; as2 = f"{start} -> {old['heldout']['clean']}"
            if not f.exists():
                rows.append((t, k, "not started", "", as2)); continue
            j = json.loads(f.read_text()); w = f"{t}/rep{k}"
            if (rel(locate(j["start_policy"])), j["start_sha"]) != (rel(locate(old["start_policy"])), old["start_sha"]):
                bad.append(f"{w}: different start policy than AS2")
            if str(j.get("stopped", "")).startswith("budget"):      # "10/10 clean" is the normal early finish
                bad.append(f"{w}: stopped early: {str(j['stopped'])[:100]}")
            if j.get("start_eval"):
                add(w + " start", j["start_eval"], t, "it0", j["start_sha"])
            for p in sorted(d.glob("iter*/prompt.txt")):
                if (n := p.read_text().count(memory[t])) != 1:
                    bad.append(f"{w} {p.parent.name}: memory in the prompt {n} times")
            for it in j["iterations"]:
                pol = d / f"iter{it['i']}" / "policy.py"
                if sha(pol.read_text()) != it["policy_sha"]:
                    bad.append(f"{w} it{it['i']}: policy.py differs from the one recorded")
                add(f"{w} it{it['i']}", it["eval"], t, f"it{it['i']}", it["policy_sha"])
            steps = " ".join(f"it{i['i']}:{'gate' if i['eval']['gate_failed'] else i['eval']['clean']}{'*' if i.get('accepted') else ''}" for i in j["iterations"])
            ho = f"{start} -> {j['heldout']['clean']}" if j.get("heldout") else ""
            rows.append((t, k, f"{j['start_eval']['clean']} {steps}" if j.get("start_eval") else "start running", ho, as2))
    with ProcessPoolExecutor(a.procs) as ex:
        R = list(ex.map(episode, jobs, chunksize=5))
    bad += [f"{'/'.join(p.split('/')[-5:])}: {x}" for p, q, _ in R for x in q]
    print("| Task | Rep | Train clean of 10: start, then each iteration (* accepted) | Held-out clean of 20 | AS2 trace_events held-out |\n|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")
    print(f"\n{len(R)} episodes checked" + f"; ended in a policy error: {sum(n is not None for *_, n in R)}")
    print("problems: " + ("none" if not bad else str(len(bad)))); [print("  -", b) for b in bad[:30]]
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
