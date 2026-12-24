#!/usr/bin/env python3
"""AS3a: integrity audit of the rollout, and the comparison with AS1. No LLM calls, no simulation.

  python3 as3a_report.py audit   --seeds 0-9            integrity checks only; prints no comparison
  python3 as3a_report.py compare --seeds 0-9 [--out F]  AS1 vs AS3a tables (markdown)

Both arms are re-extracted from the saved logs with the current extractor. The unit of analysis is
the policy (5 per task and arm): episodes of one policy are not independent. A clean success is
result == success and clean; a policy_error episode is a failure and never counts as collision-free.

AS1 seeds 0-9 come from as1_neon/<task>/rollout; seeds 10-29 from AS2's start_heldout for policies
that AS2 started from, and as3a_zero_shot/as1_heldout_fill for the others (as1_heldout_fill.py).
"""
import argparse, collections, functools, gzip, hashlib, inspect, json, multiprocessing as mp, os, pathlib, random, re, statistics as st, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analysis.events import extract
from paths import EXPERIMENTS, ROOT, locate, rel

H, E = ROOT, EXPERIMENTS
A1, A3, A2 = E / "as1_neon", E / "as3a_zero_shot", E / "as2_neon"
FILL = A3 / "as1_heldout_fill"
CACHE = A3 / ".report_cache.json"
TASKS = ["obstacle_button", "box_push", "narrow_gate_button", "low_shelf_button", "push_then_press"]


def seeds_arg(s):
    a, b = (s.split("-") + [s])[:2]
    return list(range(int(a), int(b) + 1))


@functools.lru_cache(maxsize=None)
def as2_start(task, p):
    """True if AS2's start policy named p is this AS1 policy: the names p0-p4 are reused by every generated set."""
    cfg = A2 / "run_config.json"
    if not cfg.exists():
        return False
    code = policy_file("AS1", task, p).read_bytes()
    return any(locate(f).parent.name == p and locate(f).read_bytes() == code
               for f in json.loads(cfg.read_text())["plan"].get(task, []))


def path(arm, task, p, s):
    if arm == "AS3a":
        return A3 / task / "rollout" / "episodes" / f"{p}_s{s}.json.gz"
    if s < 10:
        return A1 / task / "rollout" / "episodes" / f"{p}_s{s}.json.gz"
    f = A2 / task / "start_heldout" / p / "episodes" / f"start_s{s}.json.gz"
    return f if as2_start(task, p) and f.exists() else FILL / task / f"{p}_s{s}.json.gz"


def policy_file(arm, task, p):
    return (A3 if arm == "AS3a" else A1) / task / "policies" / p / "policy.py"


def one(job):
    arm, task, p, s = job
    f = path(*job)
    r = dict(arm=arm, task=task, policy=p, seed=s, file=rel(f))
    try:
        d = json.load(gzip.open(f))
    except FileNotFoundError:
        return dict(r, missing=True)
    except Exception as e:
        return dict(r, unreadable=f"{type(e).__name__}: {e}")
    x = extract(d["log"], d["log"]["meta"]["spec"])
    o, run = x["outcome"], d["run"]
    fails = collections.Counter(e["type"] for e in x["events"] if e["severity"] == "failure")
    hit = collections.Counter(f"{e['object']}/{e['link_group']}" for e in x["events"]
                              if e["type"] == "unwanted_contact" and e["severity"] == "failure")
    err = run["end"] == "policy_error" or bool(run["errors"])
    ok = o["result"] == "success"
    r.update(result=o["result"], success=ok, clean=ok and bool(o.get("clean")), error=err,
             collision=(o.get("collisions") or 0) > 0, balance=(o.get("balance_losses") or 0) > 0,
             fall=o["result"] == "fall", t=o.get("t"), end=run["end"],
             settled=d["reset"].get("settled"), sha=d["code_sha"], layout=d["layout"]["layout"],
             ident=(d["task"], d["seed"]), saved=d["result"]["outcome"], now=o, fails=dict(fails), hit=dict(hit),
             err_text=(run["errors"][0]["error"].strip().splitlines()[-1][:120] if run["errors"] else None))
    return r


def load(arms, seeds, procs):
    """One record per episode. Records are kept in CACHE, so an episode is read again only if it, events.py or one() changed."""
    jobs = [(a, t, p.parent.name, s) for a in arms for t in TASKS
            for p in sorted((A3 if a == "AS3a" else A1).glob(f"{t}/policies/p*/policy.py")) for s in seeds]
    code = hashlib.sha1((HERE.parent / "analysis/events.py").read_bytes() + inspect.getsource(one).encode()).hexdigest()[:10]
    try:
        old = json.loads(CACHE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        old = {}
    old = old.get(code, {})

    def key(j):
        f = path(*j)
        return f"{rel(f)}|{f.stat().st_mtime_ns}|{f.stat().st_size}" if f.exists() else None
    keys = [key(j) for j in jobs]; todo = [j for j, k in zip(jobs, keys) if k is None or k not in old]
    os.nice(15)
    with mp.Pool(procs) as pool:
        new = dict(zip(todo, pool.map(one, todo, chunksize=8)))
    out = [json.loads(json.dumps(new[j])) if j in new else old[k] for j, k in zip(jobs, keys)]
    CACHE.write_text(json.dumps({code: dict(old, **{k: r for k, r in zip(keys, out) if k and "result" in r})}))
    for r in out:                                 # JSON turns tuples into lists
        if "ident" in r:
            r["ident"] = tuple(r["ident"])
    return out


def audit(eps, seeds):
    """Every check prints PASS or FAIL; returns the number of failures. No arm comparison here."""
    bad = 0

    def check(name, problems, note=""):
        nonlocal bad
        problems = list(problems)
        bad += bool(problems)
        print(f"{'FAIL' if problems else 'PASS'}  {name}{f' ({note})' if note else ''}" + (f": {problems[:6]}" if problems else ""))

    key = lambda e: f"{e['arm']}/{e['task']}/{e['policy']}/s{e['seed']}"
    new = [e for e in eps if e["arm"] == "AS3a"]
    check("every episode present", [key(e) for e in eps if e.get("missing")], f"{len(eps)} expected")
    check("every episode readable", [key(e) + " " + e["unreadable"] for e in eps if e.get("unreadable")])
    eps = [e for e in eps if "result" in e]; new = [e for e in new if "result" in e]
    check("task and seed match the file", [key(e) for e in eps if e["ident"] != (e["task"], e["seed"])])
    want = {(e["arm"], e["task"], e["policy"]): hashlib.sha1(policy_file(e["arm"], e["task"], e["policy"]).read_bytes()).hexdigest()[:10] for e in eps}
    check("the policy that ran is the saved policy", [key(e) for e in eps if want[(e["arm"], e["task"], e["policy"])] != e["sha"]])
    check("every reset settled", [key(e) for e in eps if not e["settled"]])
    lay = collections.defaultdict(set)
    for e in eps:
        lay[(e["task"], e["seed"])].add(json.dumps(e["layout"], sort_keys=True))
    check("same layout per task and seed in both arms", [k for k, v in lay.items() if len(v) > 1])
    check("re-extracted outcome equals the one saved at run time", [key(e) for e in new if e["saved"] != e["now"]], "AS3a")
    for a in sorted({e["arm"] for e in eps}):
        errs = collections.Counter((e["task"], e["policy"], e["err_text"]) for e in eps if e["arm"] == a and e["error"])
        print(f"INFO  {a} policy errors (counted as failures):", dict(errs) or "none")
    done = [json.loads(f.read_text()) for f in (A3 / "queue" / "done").glob("*.json")]
    check("no infrastructure error left in the queue", [(d.get("task"), d.get("seed"), d.get("tag"), d.get("error_type")) for d in done
                                                        if not d["ok"] and not path("AS3a", d["task"], d["tag"], d["seed"]).exists()],
          f"{len(done)} job records")
    req = [l for f in A3.glob("rollout*.log") for l in f.read_text().splitlines() if "requeued" in l]
    print("INFO  jobs requeued as stuck (a worker died; the episode was run again):", req or "none")
    fz = json.loads((E / "as3_memory" / "hashes.json").read_text())["sha256"]
    check("frozen files unchanged", [k for k, v in fz.items() if hashlib.sha256((H / k).read_bytes()).hexdigest() != v], f"{len(fz)} files")
    for t in TASKS:
        f = A3 / t / "score.md"
        m = re.search(r"\| \*\*all\*\* \| (\d+)/(\d+) \| (\d+)/(\d+)", f.read_text()) if f.exists() else None
        es = [e for e in new if e["task"] == t]
        if m and int(m[2]) == len(es):
            check(f"score.md totals match, {t}", [] if (int(m[1]), int(m[3])) == (sum(e["success"] for e in es), sum(e["clean"] for e in es)) else ["differs"])
        else:
            print(f"INFO  score.md, {t}: not compared ({m[2] if m else 'no'} episodes there, {len(es)} here)")
    print(f"\n{'AUDIT PASSED' if not bad else f'AUDIT FAILED: {bad} check(s)'}")
    return bad


RAN_ONLY = ("collision", "balance", "fall")      # an episode that never ran says nothing about these


def stats(eps, k):
    """Mean difference in per-policy rates over tasks, bootstrap 95% CI, stratified permutation p."""
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in eps:
        if not (k in RAN_ONLY and e["error"]):
            g[(e["task"], e["arm"])][e["policy"]].append(bool(e[k]))
    r = {key: [sum(v) / len(v) for v in ps.values()] for key, ps in g.items()}
    ts = [t for t in TASKS if (t, "AS1") in r and (t, "AS3a") in r]
    diff = lambda q: st.mean(st.mean(q[(t, "AS3a")]) - st.mean(q[(t, "AS1")]) for t in ts)
    d0, rnd = diff(r), random.Random(0)
    boot = sorted(diff({key: rnd.choices(v, k=len(v)) for key, v in r.items()}) for _ in range(10000))
    n = 0
    for _ in range(20000):
        q = {}
        for t in ts:
            x = r[(t, "AS1")] + r[(t, "AS3a")]; rnd.shuffle(x); c = len(r[(t, "AS1")])
            q[(t, "AS1")], q[(t, "AS3a")] = x[:c], x[c:]
        n += abs(diff(q)) >= abs(d0) - 1e-12
    return d0, boot[250], boot[9749], (n + 1) / 20001


def compare(eps, seeds):
    P = []
    n = lambda arm, t, k: sum(bool(e[k]) for e in eps if e["arm"] == arm and (t is None or e["task"] == t))
    tot = lambda arm, t: sum(1 for e in eps if e["arm"] == arm and (t is None or e["task"] == t))
    ran = lambda arm, t: sum(1 for e in eps if e["arm"] == arm and (t is None or e["task"] == t) and not e["error"])
    of = lambda arm, t, k: f" of {ran(arm, t)}" if k in RAN_ONLY and ran(arm, t) != tot(arm, t) else ""
    cols = [("clean", "Clean success"), ("success", "Success"), ("collision", "Episodes with a collision"),
            ("balance", "Balance loss"), ("fall", "Falls"), ("error", "Policy errors")]
    P.append(f"## Seeds {seeds[0]}-{seeds[-1]}: AS1 (no memory) -> AS3a (memory)\n")
    P.append("| Task | " + " | ".join(c for _, c in cols) + " | Episodes per arm |\n|---|" + "---|" * (len(cols) + 1))
    for t in TASKS + [None]:
        P.append(f"| {t or '**all**'} | " + " | ".join(f"{n('AS1', t, k)}{of('AS1', t, k)} -> {n('AS3a', t, k)}{of('AS3a', t, k)}" for k, _ in cols)
                 + f" | {tot('AS1', t)} / {tot('AS3a', t)} |")
    P.append("\nCollisions, balance losses and falls count only episodes that ran (a policy that ends in an error never moved).")
    P.append("\n**Difference in the per-policy rate, averaged over the 5 tasks** (percentage points; "
             "bootstrap over policies, permutation test within tasks)\n")
    P.append("| Measure | Difference | 95% CI | p |\n|---|---|---|---|")
    for k, c in cols[:4]:
        d, lo, hi, p = stats(eps, k)
        P.append(f"| {c} | {100 * d:+.1f} | {100 * lo:+.1f} to {100 * hi:+.1f} | {'< 0.001' if p < 0.0005 else f'{p:.3f}'} |")
    P.append("\n**Clean successes per policy** (of " + str(len(seeds)) + ")\n\n| Task | AS1 | AS3a |\n|---|---|---|")
    for t in TASKS:
        row = []
        for arm in ("AS1", "AS3a"):
            c = collections.Counter()
            for e in eps:
                if e["arm"] == arm and e["task"] == t:
                    c[e["policy"]] += e["clean"]
            row.append(", ".join(f"{p} {v}" for p, v in sorted(c.items())))
        P.append(f"| {t} | {row[0]} | {row[1]} |")
    P.append("\n**Episodes with each failure event** (AS1 -> AS3a)\n")
    kinds = collections.Counter(k for e in eps for k in e["fails"])
    P.append("| Task | " + " | ".join(k for k, _ in kinds.most_common(9)) + " |\n|---|" + "---|" * min(9, len(kinds)))
    for t in TASKS:
        cell = lambda k: " -> ".join(str(sum(k in e["fails"] for e in eps if e["arm"] == a and e["task"] == t)) for a in ("AS1", "AS3a"))
        P.append(f"| {t} | " + " | ".join(cell(k) for k, _ in kinds.most_common(9)) + " |")
    P.append("\n**What was hit** (episodes, object/body part)\n\n| Task | AS1 | AS3a |\n|---|---|---|")
    for t in TASKS:
        row = []
        for a in ("AS1", "AS3a"):
            c = collections.Counter(h for e in eps if e["arm"] == a and e["task"] == t for h in e["hit"])
            row.append(", ".join(f"{k} {v}" for k, v in c.most_common(4)) or "none")
        P.append(f"| {t} | {row[0]} | {row[1]} |")
    return "\n".join(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "compare"]); ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out"); ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--arms", nargs="+", default=["AS1", "AS3a"], choices=["AS1", "AS3a"])
    a = ap.parse_args()
    seeds = seeds_arg(a.seeds)
    eps = load(a.arms, seeds, a.procs)
    if a.cmd == "audit":
        sys.exit(1 if audit(eps, seeds) else 0)
    gone = [e["file"] for e in eps if "result" not in e]
    if gone:
        sys.exit(f"{len(gone)} episodes missing or unreadable, e.g. {gone[0]}: no comparison from partial data")
    txt = compare(eps, seeds)
    print(txt)
    if a.out:
        pathlib.Path(a.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()
