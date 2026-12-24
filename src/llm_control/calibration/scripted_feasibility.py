#!/usr/bin/env python3
"""Feasibility check: can a hand-written policy do each task? Runs calibration/scripted/ on a few seeds.

  python3 scripted_feasibility.py OUT --seeds 0 1 2 [--tasks box_push ...]
"""
import argparse, gzip, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from llm.eval_pool import EvalPool
from paths import locate

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--tasks", nargs="+", default=["box_push", "narrow_gate_button", "low_shelf_button", "push_then_press"])
ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
out = pathlib.Path(a.out)
pool = EvalPool(out / "queue", n_workers=a.workers, log_dir=out / "workers")
try:
    jobs = [dict(task=t, seed=s, tag=f"scripted_{t}", policy_file=str(HERE / "scripted" / f"{t}.py"),
                 out=str(out / "episodes" / f"{t}_s{s}.json.gz")) for s in a.seeds for t in a.tasks]
    res = pool.wait(pool.submit(jobs), timeout=3600)
finally:
    pool.stop()
for r in res:
    if not r["ok"]:
        print(f"== {r['task']} s{r['seed']}: EXCEPTION\n{r['exception'][-800:]}"); continue
    d = json.load(gzip.open(locate(r["out"])))
    print(f"== {r['task']} s{r['seed']}: end={r['end']} outcome={r['outcome']['result']} clean={r['outcome']['clean']}"
          + (f" err={r['error']}" if r["error"] else ""))
    print("   " + d["result"]["summary"][:700])
