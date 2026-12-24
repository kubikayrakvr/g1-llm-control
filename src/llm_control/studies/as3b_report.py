#!/usr/bin/env python3
"""AS3b (refinement with memory) against AS2's trace_events arm (the same refinement without memory). Read-only.

  python3 as3b_report.py [--out F.md]
  python3 as3b_report.py --a as2_neon:trace --b as2_neon:trace_events        # dry run on two AS2 arms

Rules:
- Primary: clean successes of each rep's final policy on the held-out seeds 10-29. The unit is the rep. Rep k starts from
  the same policy in both arms, so the reps are paired; the difference is averaged over the reps.
- Covers all 15 reps of the plan: 5 tasks, 3 start policies each.
- p: exact sign-flip test on the 15 paired differences, two-sided. 95% CI: the differences that this test does not reject.
- Tests are printed only when all 15 reps of both arms are finished.
- Secondary, without tests: success, episodes with a collision, balance losses, falls, iterations to the first accepted
  candidate, candidates stopped at the gate, clean successes on the train seeds.
"""
import argparse, json, pathlib, statistics as st

from as2_report import E, TASKS, is_clean, sign

NOT_RUN = ("policy_error", "no_data")
PLAN = [(t, k) for t in TASKS for k in range(3)]


def load(where):
    """{(task, rep): record} of the finished reps of an arm given as FOLDER:ARM."""
    folder, arm = where.split(":"); R = {}
    for t, k in PLAN:
        d = E / folder / t / arm / f"rep{k}"; f = d / "trajectory.json"
        j = json.loads(f.read_text()) if f.exists() else {}
        if not j.get("done") or not j.get("heldout"):
            continue
        assert not str(j.get("stopped", "")).startswith("budget"), f"{d}: stopped early by the budget, not a finished rep"
        out = {int(s): x["outcome"] for s, x in j["heldout"]["per_seed"].items()}
        assert sorted(out) == list(range(10, 30)), d
        its = [i for i in j["iterations"] if i.get("eval")]; acc = [i["i"] for i in its if i["accepted"]]
        ran = [o for o in out.values() if o["result"] not in NOT_RUN]
        R[t, k] = dict(start=j["start_sha"], clean=sum(map(is_clean, out.values())), success=sum(o["result"] == "success" for o in out.values()),
                       ran=len(ran), collision=sum(bool(o.get("collisions")) for o in ran), balance=sum(bool(o.get("balance_losses")) for o in ran), fall=sum(o["result"] == "fall" for o in ran),
                       its=len(its), first=acc[0] if acc else None, accepts=len(acc), gate=sum(bool(i["eval"]["gate_failed"]) for i in its),
                       train=(j["start_eval"]["clean"], j["final_eval"]["clean"]), usd=sum(i.get("usd") or 0 for i in j["iterations"]))
    return R


def flip_test(d):
    """(p, low, high): exact sign-flip test on the mean of paired differences, and the 95% CI that belongs to it.
    The CI ends are order statistics of the means of all non-empty subsets of the differences (Hartigan 1969)."""
    n = len(d); obs = abs(sum(d)); hits = 0; means = []
    sums = [0.0]; sizes = [0]
    for x in d:
        sums += [s + x for s in sums]; sizes += [m + 1 for m in sizes]
    total = sum(d)
    for s, m in zip(sums, sizes):
        hits += abs(total - 2 * s) >= obs - 1e-9               # flipping the subset's signs changes the sum by -2s
        if m:
            means.append(s / m)
    means.sort(); k = int(0.025 * 2 ** n)
    return hits / 2 ** n, means[k - 1], means[-k]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--a", default="as2_neon:trace_events"); ap.add_argument("--b", default="as3b_refine:trace_events"); ap.add_argument("--out")
    a = ap.parse_args(); A, B = load(a.a), load(a.b); both = [x for x in PLAN if x in A and x in B]
    for x in both:
        assert A[x]["start"] == B[x]["start"], f"{x}: different start policies"
    P = [f"# {a.b} against {a.a}\n", f"Finished pairs of reps: {len(both)} of {len(PLAN)}. A = {a.a}, B = {a.b}. Held-out seeds 10-29.\n"]
    pct = lambda n, m: f"{100 * n / m:.1f}%" if m else "-"
    P += ["| Task | Clean of 20 per rep, A -> B | Total A | Total B |", "|---|---|---|---|"]
    for t in TASKS + ["all"]:
        X = [x for x in both if t in ("all", x[0])]
        if X:
            P.append(f"| {t} | {', '.join(f'{A[x]['clean']} -> {B[x]['clean']}' for x in X) if t != 'all' else ''} | {sum(A[x]['clean'] for x in X)} of {20 * len(X)} | {sum(B[x]['clean'] for x in X)} of {20 * len(X)} |")
    if len(both) == len(PLAN):
        d = [100 * (B[x]["clean"] - A[x]["clean"]) / 20 for x in both]; p, lo, hi = flip_test(d); w, e, l, ps = sign([B[x]["clean"] for x in both], [A[x]["clean"] for x in both])
        P.append(f"\n**Primary: {st.mean(d):+.1f} points clean success** (95% CI {lo:+.1f} to {hi:+.1f}), p = {p:.3f}. B better in {w} reps, equal in {e}, worse in {l} (sign test p = {ps:.3f}).")
    else:
        P.append(f"\nNo test yet: it is computed once, when all {len(PLAN)} reps are finished.")
    P += ["\n| Secondary (finished pairs, no tests) | A | B |", "|---|---|---|"]
    row = lambda name, f: P.append(f"| {name} | {f(A)} | {f(B)} |")
    tot = lambda R, k: sum(R[x][k] for x in both)
    row("Success, held-out", lambda R: f"{tot(R, 'success')} of {20 * len(both)}")
    for k, name in (("collision", "Episodes with a collision, of those that ran"), ("balance", "Episodes with a balance loss"), ("fall", "Falls")):
        row(name, lambda R: f"{tot(R, k)} of {tot(R, 'ran')} ({pct(tot(R, k), tot(R, 'ran'))})")
    row("Reps with an accepted candidate", lambda R: sum(R[x]["accepts"] > 0 for x in both))
    row("Iteration of the first accepted candidate, per rep", lambda R: " ".join(str(R[x]["first"] or "-") for x in both))
    row("Iterations", lambda R: tot(R, "its"))
    row("Candidates stopped at the gate", lambda R: tot(R, "gate"))
    row("Train clean, start -> final (biased upwards)", lambda R: f"{sum(R[x]['train'][0] for x in both)} -> {sum(R[x]['train'][1] for x in both)} of {10 * len(both)}")
    row("LLM spend, ledger prices", lambda R: f"${tot(R, 'usd'):.2f}")
    out = "\n".join(P); print(out)
    if a.out:
        pathlib.Path(a.out).write_text(out + "\n")


if __name__ == "__main__":
    main()
