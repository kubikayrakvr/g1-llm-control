#!/usr/bin/env python3
"""AS1 and AS3a rollout on the parallel pool: every task's policies x seeds 0-9 (--seeds 30: 0-29).

  python3 as1_rollout.py AS1_DIR --tasks t1 t2 ... [--workers 4]

Reads AS1_DIR/<task>/policies/p*/policy.py, writes AS1_DIR/<task>/rollout/episodes/<p>_s<seed>.json.gz
(skips existing), then scores each task with as1_score.py into AS1_DIR/<task>/score.md.
"""
import argparse, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from llm.eval_pool import EvalPool

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--tasks", nargs="+", required=True)
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seeds", type=int, default=10)
a = ap.parse_args()
root = pathlib.Path(a.root)
jobs = []
for s in range(a.seeds):                         # seed-major across tasks and policies
    for t in a.tasks:
        for p in sorted((root / t / "policies").glob("p*/policy.py")):
            out = root / t / "rollout" / "episodes" / f"{p.parent.name}_s{s}.json.gz"
            if not out.exists():
                jobs.append(dict(task=t, seed=s, tag=p.parent.name, policy_file=str(p), out=str(out)))
print(f"[as1] {len(jobs)} episodes to run", flush=True)
if jobs:
    pool = EvalPool(root / "queue", n_workers=a.workers, log_dir=root / "workers", record_worker_states=False)
    try:
        ids = pool.submit(jobs)
        results = pool.wait(ids)
        for r in results:
            o = r.get("outcome") or {}
            print(f"[as1] {r['task']} s{r['seed']} {r['tag']}: " + (f"{o.get('result')} clean={o.get('clean')} coll={o.get('collisions')}"
                  if r["ok"] else r["exception"]), flush=True)
        if any(not r["ok"] for r in results):
            sys.exit("AS1 rollout is incomplete. Rerun to evaluate the missing episodes.")
    finally:
        pool.stop()
for t in a.tasks:
    with open(root / t / "score.md", "w") as f:
        subprocess.run([sys.executable, str(HERE / "as1_score.py"), str(root / t)], stdout=f, check=True)
    print(f"[as1] scored {t}", flush=True)
