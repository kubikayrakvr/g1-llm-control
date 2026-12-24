#!/usr/bin/env python3
"""AS1 policies on held-out seeds 10-29, for the policies AS2 does not evaluate (simulation only, no LLM calls).

as1_neon/ is only read; episodes go to as3a_zero_shot/as1_heldout_fill/<task>/<p>_s<seed>.json.gz. Existing files are skipped.

  python3 as1_heldout_fill.py [--workers 4] [--dry-run]
"""
import argparse, collections, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from as3a_report import A1, A2, FILL, TASKS, as2_start
from llm.eval_pool import EvalPool

ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
jobs = []
for s in range(10, 30):
    for t in TASKS:
        for f in sorted((A1 / t / "policies").glob("p*/policy.py")):
            p = f.parent.name
            if as2_start(t, p) and (A2 / t / "start_heldout" / p / "heldout.json").exists():
                continue
            out = FILL / t / f"{p}_s{s}.json.gz"
            if not out.exists():
                jobs.append(dict(task=t, seed=s, tag=p, policy_file=str(f), out=str(out)))
print(f"[fill] {len(jobs)} episodes to run:", dict(collections.Counter(f"{j['task']}/{j['tag']}" for j in jobs)), flush=True)
if jobs and not a.dry_run:
    pool = EvalPool(FILL / "queue", n_workers=a.workers, log_dir=FILL / "workers", record_worker_states=False)
    try:
        for attempt in range(3):                       # an unsettled reset is an infrastructure error: retry it
            res = pool.wait(pool.submit([j for j in jobs if not pathlib.Path(j["out"]).exists()]))
            bad = [r for r in res if not r["ok"]]
            for r in bad:
                print(f"[fill] attempt {attempt + 1}: {r['task']} s{r['seed']} {r['tag']}: {r['exception'].splitlines()[-1]}", flush=True)
            if not bad:
                break
    finally:
        pool.stop()
    left = [j["out"] for j in jobs if not pathlib.Path(j["out"]).exists()]
    print(f"[fill] finished, {len(left)} missing {left[:3]}", flush=True)
    sys.exit(1 if left else 0)
