#!/usr/bin/env python3
"""AS2 results: held-out clean successes per arm and the paired comparisons between arms. Read-only.

  python3 as2_report.py [--out F.md]

Held-out seeds 10-29 of each rep's final policy; 15 reps per arm (5 tasks x 3), all arms share the 15 start policies.
"""
import argparse, collections, itertools, json, math, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paths import EXPERIMENTS, locate, rel

E = EXPERIMENTS; A2 = E / "as2_neon"
TASKS = ["obstacle_button", "box_push", "narrow_gate_button", "low_shelf_button", "push_then_press"]
ARMS = ["events", "raw", "hybrid", "trace", "trace_events"]
is_clean = lambda o: o["result"] == "success" and bool(o.get("clean"))


def sign(a, b):
    """Exact two-sided sign test on paired reps: (better, equal, worse, p)."""
    w, l = sum(x > y for x, y in zip(a, b)), sum(x < y for x, y in zip(a, b)); n = w + l
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
    return w, len(a) - n, l, p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out")
    a = ap.parse_args()
    clean, count = {}, collections.Counter()

    def heldout(key, h):
        assert len(h["per_seed"]) == 20, key
        clean[key] = sum(is_clean(x["outcome"]) for x in h["per_seed"].values())
        assert clean[key] == h["clean"], key
        count[key[0]] += sum(x["outcome"]["result"] == "fall" for x in h["per_seed"].values())

    for t, k in itertools.product(TASKS, range(3)):
        used = {rel(locate(json.loads((A2 / t / arm / f"rep{k}" / "trajectory.json").read_text())["start_policy"])) for arm in ARMS}; assert len(used) == 1, used
        d = A2 / t / "start_heldout" / pathlib.Path(used.pop()).parent.name          # p0-p4, not always the rep's number
        heldout(("start", t, k), json.loads((d / "heldout.json").read_text()))
    for arm, t, k in itertools.product(ARMS, TASKS, range(3)):
        d = A2 / t / arm / f"rep{k}"; j = json.loads((d / "trajectory.json").read_text())
        heldout((arm, t, k), j["heldout"])
        cur = j["start_eval"]
        for it in j["iterations"]:
            if not it.get("eval"):
                continue
            acc = not it["eval"]["gate_failed"] and it["eval"]["clean"] > cur["clean"]; assert acc == bool(it["accepted"]), (arm, t, k, it["i"])
            if acc:
                cur = it["eval"]
    S = lambda arm, t=None: sum(v for (x, y, _), v in clean.items() if x == arm and t in (None, y))
    P = ["## AS2 held-out clean successes of 300\n", "| Arm | Clean | Falls | " + " | ".join(TASKS) + " |", "|---|---|---|" + "---|" * 5]
    for arm in ["start"] + ARMS:
        P.append(f"| {arm} | **{S(arm)}** | {count[arm]} | " + " | ".join(str(S(arm, t)) for t in TASKS) + " |")
    pairs = list(itertools.combinations(ARMS, 2))
    P += [f"\nPaired over the 15 reps (same start policies): exact sign test, Bonferroni correction for the {len(pairs)} comparisons\n",
          "| Comparison | Better / equal / worse | p | Corrected p |", "|---|---|---|---|"]
    for y, x in pairs:
        w, e, l, p = sign(*[[clean[m, t, k] for t in TASKS for k in range(3)] for m in (x, y)])
        P.append(f"| {x} vs {y} | {w} / {e} / {l} | {p:.3f} | {min(1.0, p * len(pairs)):.3f} |")
    out = "\n".join(P); print(out)
    if a.out:
        pathlib.Path(a.out).write_text(out + "\n")


if __name__ == "__main__":
    main()
