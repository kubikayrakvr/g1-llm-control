#!/usr/bin/env python3
"""AS3 M0: simulator re-runs for the memory filter (no LLM calls).

  python3 as3_reeval.py [--workers 4] [--dry-run]

Re-runs, deduplicated by policy sha:
  train    Track B candidates (gate-seed failure events halved, no policy error) and their parents,
           on the judge seeds 2-9, in the same batch. The parents' re-runs also measure the
           run-to-run spread against their AS2 evaluations.
  heldout  parent and candidate of every Track A accept (train gain >= 3) lacking a full held-out
           evaluation, on seeds 10-29.
Episodes go to experiments/as3_memory/reeval/{train,heldout}/<sha>/s<seed>.json.gz; existing
files are skipped, so the script resumes after an interruption. Non-retryable failures are
logged to reeval/failures.jsonl and do not stop the run.
"""
import argparse, gzip, json, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from llm import memory as m
from llm.eval_pool import EvalPool
from paths import rel

R = m.OUT / "reeval"


def log(msg):
    print(f"[as3-reeval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def plan():
    cache = json.loads((m.OUT / "episode_cache.json").read_text())
    cases = m.annotate(m.load_cases(), cache)
    ho = m.heldout_index()
    track_a = [c for c in cases if c["accepted"] and (c["train_gain"] or 0) >= 3]
    track_b = [c for c in cases if c["select"]["halved"] and c not in track_a]
    jobs = {}                                       # (kind, sha, seed) -> job

    def add(kind, sha, policy_file, task, seeds, prio):
        for s in seeds:
            key = (kind, sha, s)
            out = R / kind / sha / f"s{s}.json.gz"
            if out.exists():
                continue
            j = jobs.get(key)
            if j is None or prio < j["_prio"]:
                jobs[key] = dict(task=task, seed=s, policy_file=policy_file, tag=sha, out=str(out), _prio=prio)

    for c in track_b:
        add("train", c["cand_sha"], c["cand_file"], c["task"], m.JUDGE_SEEDS, 1)
        add("train", c["parent_sha"], c["parent_file"], c["task"], m.JUDGE_SEEDS, 1)
    for c in track_a:
        for k in ("parent", "cand"):
            if len(ho.get(c[f"{k}_sha"], {})) < len(m.HELDOUT):
                add("heldout", c[f"{k}_sha"], c[f"{k}_file"], c["task"], m.HELDOUT, 2)
    missing = [c["id"] for c in track_b + track_a if not pathlib.Path(c["cand_file"]).exists()]
    if missing:
        raise SystemExit(f"candidate policy files missing: {missing}")
    return sorted(jobs.values(), key=lambda j: (j["_prio"], j["task"], j["tag"], j["seed"])), track_a, track_b


def check_episode(job):
    """The saved episode must be for this policy, task and seed, from a settled reset."""
    with gzip.open(job["out"], "rt") as fh:
        rec = json.load(fh)
    want = (job["task"], job["seed"], job["tag"], m.sha(pathlib.Path(job["policy_file"]).read_text()))
    got = (rec["task"], rec["seed"], rec["policy"], rec["code_sha"])
    if got != want:
        raise ValueError(f"episode inputs differ: {job['out']}: {got} != {want}")
    if not rec["reset"]["settled"]:
        raise ValueError(f"unsettled reset in {job['out']}")


def run_batch(pool, batch, name):
    pending = [dict(j) for j in batch]
    for attempt in range(3):
        if not pending:
            break
        for j in pending:
            j.pop("_prio", None)
        t0 = time.time()
        res = pool.wait(pool.submit(pending))
        retry = []
        for j, r in zip(pending, res):
            if r["ok"]:
                try:
                    check_episode(j)
                except Exception as exc:
                    r = dict(r, ok=False, exception=repr(exc))
            if r["ok"]:
                continue
            if r.get("retryable") and attempt < 2:
                retry.append(j)
            else:
                with open(R / "failures.jsonl", "a") as fh:
                    fh.write(json.dumps(dict(job=dict(j, policy_file=rel(j["policy_file"]), out=rel(j["out"])), result=r)) + "\n")
                log(f"{name}: FAILED {j['task']} {j['tag']} s{j['seed']}: {str(r.get('exception'))[-200:]}")
        log(f"{name}: {len(pending) - len(retry)} finished in {time.time() - t0:.0f}s, {len(retry)} to retry")
        pending = retry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    jobs, track_a, track_b = plan()
    by = {}
    for j in jobs:
        by[(j["out"].split("/reeval/")[1].split("/")[0], j["_prio"])] = by.get((j["out"].split("/reeval/")[1].split("/")[0], j["_prio"]), 0) + 1
    log(f"Track A {len(track_a)} cases, Track B {len(track_b)} cases; jobs to run: {len(jobs)} {by}")
    if a.dry_run:
        return
    R.mkdir(parents=True, exist_ok=True)
    pool = EvalPool(R / "queue", n_workers=a.workers, log_dir=R / "workers", record_worker_states=False)
    try:
        # submit in chunks so progress is logged and a stop loses little
        for k in range(0, len(jobs), 40):
            run_batch(pool, jobs[k:k + 40], f"batch {k // 40 + 1}/{(len(jobs) + 39) // 40}")
        log("ALL RE-RUNS DONE")
    finally:
        pool.stop()


if __name__ == "__main__":
    main()
