#!/usr/bin/env python3
"""AS2: within-task refinement with several kinds of feedback (paired ablation); AS3b with --memory-dir.

  python as2_run.py OUT --plan PLAN.json --modes events raw \
      [--max-iters 5 --workers 4 --concurrency 2 --max-budget-usd 235]

PLAN.json: {"<task>": ["<start policy.py>", ...], ...}; rep k of a task starts from entry k,
in every mode (paired). Per rep, OUT/<task>/<mode>/rep<k>/:
  trajectory.json   start policy, per-iteration prompt/response files, policy sha, LLM usage
                    and USD, evaluation per seed (outcome, clean, episode file), gate result,
                    accepted flag, feedback; final policy, held-out evaluation.
  iter<i>/          prompt.txt, response.txt, generation.json, policy.py, feedback.txt, diff.txt
  episodes/         every evaluated episode (.json.gz, full log + extraction)
Held-out (seeds 10-29): the final policy of every rep, and each start policy once
(OUT/<task>/start_heldout/<name>/), shared by all modes.

Loop per rep (max_iters LLM calls):
  eval(start, seeds 0-9) -> current
  repeat: feedback on the first non-clean episode of the latest evaluation (the rejected
  candidate's if the last attempt failed, else current's) -> LLM -> candidate ->
  2-seed gate (seeds 0, 1 must both be clean successes, else stop it there) -> seeds 2-9 ->
  accept iff gate passed and clean(candidate) > clean(current); history is cleared on accept.
  Stop early at 10/10 clean.
A call that stops at the output-token limit (thinking + answer share 65,536 tokens) is redrawn
with the same prompt up to --max-resamples times before it counts as an iteration.
"""
import argparse, gzip, hashlib, json, os, pathlib, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from llm.vertex import VertexLLM, BudgetExceeded, spent_usd
from llm.eval_pool import EvalPool
from llm import refine, prompts
from paths import ROOT, locate, rel
from as1_generate import KEY, extract_code

TRAIN, GATE, HELDOUT = list(range(10)), [0, 1], list(range(10, 30))
_lock = threading.Lock()


def log(msg):
    with _lock:
        print(f"[as2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha(text):
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def save_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=1))
    pending.replace(path)


class Runner:
    def __init__(self, a, pool, llm):
        self.a, self.pool, self.llm = a, pool, llm

    def evaluate(self, task, policy_file, seeds, ep_dir, tag, gate=False):
        """Returns {seeds, per_seed{seed: {...}}, clean, success, gate_failed}."""
        ep_dir.mkdir(parents=True, exist_ok=True)
        def jobs(ss):
            return [dict(task=task, seed=s, policy_file=str(policy_file), tag=tag,
                         out=str(ep_dir / f"{tag}_s{s}.json.gz")) for s in ss]
        per = {}
        digest = sha(pathlib.Path(policy_file).read_text())
        first = [s for s in seeds if s in GATE] if gate else seeds
        rest = [s for s in seeds if s not in first]
        def collect(seeds):
            pending = []
            for job in jobs(seeds):
                seed, path = job["seed"], pathlib.Path(job["out"])
                try:
                    with gzip.open(path, "rt") as episode:
                        record = json.load(episode)
                except (FileNotFoundError, EOFError, gzip.BadGzipFile, json.JSONDecodeError):
                    pending.append(seed)
                    continue
                if (record["task"], record["seed"], record["policy"], record["code_sha"]) != (task, seed, tag, digest):
                    raise ValueError(f"Saved episode has different benchmark inputs: {path}")
                if not record["reset"]["settled"]:
                    raise ValueError(f"Saved episode has an unsettled reset: {path}")
                run = record["run"]
                per[seed] = dict(ok=True, end=run["end"], outcome=record["result"]["outcome"],
                                 out=rel(path), error=run["errors"][0]["error"].splitlines()[-1][:200]
                                 if run["errors"] else None)
            for attempt in range(3):
                if not pending:
                    return
                retry = []
                for r in self.pool.wait(self.pool.submit(jobs(pending))):
                    seed = r["seed"]
                    if r["ok"]:
                        per[seed] = r
                    elif r.get("retryable") and attempt < 2:
                        retry.append(seed)
                        log(f"{task}/{tag} seed {seed}: retrying worker error ({r.get('error_type', 'reset')})")
                    else:
                        raise RuntimeError(f"{task}/{tag} seed {seed} failed: {r['exception']}")
                pending = retry

        collect(first)
        gate_failed = gate and any(not (r["ok"] and r["outcome"]["result"] == "success" and r["outcome"]["clean"])
                                   for r in per.values())
        if not gate_failed and rest:
            collect(rest)
        cs = lambda r: r["ok"] and r["outcome"]["result"] == "success"
        return dict(seeds=sorted(per), gate_failed=bool(gate_failed),
                    clean=sum(cs(r) and r["outcome"]["clean"] for r in per.values()),
                    success=sum(cs(r) for r in per.values()),
                    per_seed={s: dict(ok=r["ok"], end=r.get("end"), outcome=r.get("outcome"), out=r.get("out"),
                                      error=r.get("error") or (r.get("exception", "")[-300:] or None))
                              for s, r in sorted(per.items())})

    def feedback(self, ev, mode):
        """First non-clean episode of an evaluation -> (seed, text)."""
        for s, r in sorted(ev["per_seed"].items()):
            o = r["outcome"]
            if not r["ok"]:
                return s, f"The episode could not be run: {r['error']}"
            if not (o["result"] == "success" and o["clean"]):
                rec = json.load(gzip.open(locate(r["out"])))
                text = refine.FEEDBACK[mode](rec)
                if rec["run"]["errors"]:
                    text += f"\nThe policy raised an error and the episode was stopped: {rec['run']['errors'][0]['error'][-600:]}"
                return s, text
        return None, None

    _locks, _locks_guard = {}, threading.Lock()

    def start_heldout(self, task, start_file):
        """Held-out evaluation of a start policy, computed once and shared by all modes."""
        d = pathlib.Path(self.a.out) / task / "start_heldout" / pathlib.Path(start_file).parent.name
        f = d / "heldout.json"
        with self._locks_guard:
            lk = self._locks.setdefault(str(f), threading.Lock())
        with lk:
            if f.exists():
                return json.loads(f.read_text())
            ev = self.evaluate(task, start_file, HELDOUT, d / "episodes", "start")
            save_json(f, ev)
            return ev

    def rep(self, task, k, start_file, mode):
        a = self.a
        d = pathlib.Path(a.out) / task / mode / f"rep{k}"
        d.mkdir(parents=True, exist_ok=True)
        tf = d / "trajectory.json"
        code = pathlib.Path(start_file).read_text()
        protocol = dict(task=task, mode=mode, rep=k, start_policy=rel(start_file), start_sha=sha(code),
                        model=self.llm.model, max_iters=a.max_iters, heldout_seeds=HELDOUT)
        if tf.exists():
            traj = json.loads(tf.read_text())
            traj["start_policy"] = rel(locate(traj["start_policy"]))
            if any(traj.get(key) != value for key, value in protocol.items()):
                raise ValueError(f"Saved trajectory has different benchmark settings: {tf}")
            if traj.get("done"):
                return traj
        else:
            traj = dict(protocol, iterations=[], done=False)
            traj["start_eval"] = self.evaluate(task, start_file, TRAIN, d / "episodes", "it0")
            save_json(tf, traj)
        cur_file, cur_code = pathlib.Path(start_file), code
        cur_eval = traj["start_eval"]
        log(f"{task}/{mode}/rep{k}: start {cur_eval['clean']}/10 clean, {cur_eval['success']}/10 success")
        history, last_failed_eval = [], None
        for iteration in traj["iterations"]:
            idir = d / f"iter{iteration['i']}"
            ev = iteration["eval"]
            if iteration["accepted"]:
                cur_file = idir / "policy.py"
                cur_code, cur_eval, history, last_failed_eval = cur_file.read_text(), ev, [], None
            else:
                cs, ct = self.feedback(ev, mode)
                history.append(dict(diff=(idir / "diff.txt").read_text(), eval=ev, fb_seed=cs,
                                    fb_text=ct or "(no failed rollout)"))
                last_failed_eval = ev if cs is not None else None
        for i in range(len(traj["iterations"]) + 1, a.max_iters + 1):
            if cur_eval["clean"] == len(TRAIN):
                traj["stopped"] = "10/10 clean"; break
            src = last_failed_eval or cur_eval
            fb_seed, fb_text = self.feedback(src, mode)
            idir = d / f"iter{i}"; idir.mkdir(exist_ok=True)
            prompt = refine.build(task, cur_code, cur_eval, fb_seed, fb_text, history, memory=memory_text(self.a, task))
            (idir / "prompt.txt").write_text(prompt); (idir / "feedback.txt").write_text(fb_text or "")
            saved = idir / "generation.json"
            if saved.exists():
                generated = json.loads(saved.read_text())
                text, rec = generated["response"], generated["record"]
            else:
                try:
                    text, rec = self.llm.generate(prompt, system=prompts.SYSTEM, tag=f"{task}/{mode}/rep{k}/it{i}",
                                                  max_resamples=a.max_resamples)
                except BudgetExceeded as e:
                    traj["stopped"] = f"budget: {e}"; log(f"{task}/{mode}/rep{k}: BUDGET STOP"); break
                save_json(saved, dict(response=text, record=rec))
            new = extract_code(text)
            (idir / "response.txt").write_text(text); (idir / "policy.py").write_text(new)
            dtext = refine.diff(cur_code, new); (idir / "diff.txt").write_text(dtext)
            ev = self.evaluate(task, idir / "policy.py", TRAIN, d / "episodes", f"it{i}", gate=True)
            accepted = (not ev["gate_failed"]) and ev["clean"] > cur_eval["clean"]
            it = dict(i=i, fb_from=("candidate" if last_failed_eval else "current"), fb_seed=fb_seed,
                      policy_sha=sha(new), usage=rec.get("usage"), usd=rec.get("usd_total", rec.get("usd")),
                      attempts=rec.get("attempts"), finish=rec.get("finish"), capped=len(rec.get("capped", [])),
                      latency_s=rec.get("latency_s"), eval=ev, accepted=accepted, diff_lines=dtext.count("\n") + 1)
            traj["iterations"].append(it)
            res_txt = "gate FAILED" if ev["gate_failed"] else f"{ev['clean']}/10 clean"
            log(f"{task}/{mode}/rep{k} it{i}: {res_txt}"
                f" -> {'ACCEPT' if accepted else 'reject'} (current {cur_eval['clean']}/10), ${it['usd']}"
                + (f" incl. {it['capped']} capped draw(s)" if it["capped"] else ""))
            if accepted:
                cur_file, cur_code, cur_eval, history, last_failed_eval = idir / "policy.py", new, ev, [], None
            else:
                cs, ct = self.feedback(ev, mode)
                history.append(dict(diff=dtext, eval=ev, fb_seed=cs, fb_text=ct or "(no failed rollout)"))
                last_failed_eval = ev if cs is not None else None
            save_json(tf, traj)
        traj["final_policy"], traj["final_eval"] = rel(cur_file), cur_eval
        traj["heldout"] = self.evaluate(task, cur_file, HELDOUT, d / "episodes", "final_heldout")
        traj["start_heldout"] = self.start_heldout(task, start_file)
        traj["done"] = True
        save_json(tf, traj)
        log(f"{task}/{mode}/rep{k} DONE: train clean {traj['start_eval']['clean']}->{cur_eval['clean']}/10, "
            f"held-out clean {traj['start_heldout']['clean']}->{traj['heldout']['clean']}/20")
        return traj


def memory_text(a, task):
    """AS3b: the frozen memory_<task>.md from --memory-dir, or None (AS2)."""
    if not getattr(a, "memory_dir", None):
        return None
    return (pathlib.Path(a.memory_dir) / f"memory_{task}.md").read_text()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--plan", required=True)
    ap.add_argument("--modes", nargs="+", default=["events", "raw"], choices=sorted(refine.FEEDBACK)); ap.add_argument("--max-iters", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--model", default="gemini-4-neon"); ap.add_argument("--thinking-level", default="high")
    ap.add_argument("--max-budget-usd", type=float, default=235.0)
    ap.add_argument("--max-resamples", type=int, default=2,
                    help="redraw a call that hit the output-token limit (MAX_TOKENS) up to N times")
    ap.add_argument("--worker-offset", type=int, default=0, help="run beside another pool (e.g. 4)")
    ap.add_argument("--heldout-n", type=int, default=20, help="held-out seeds 10..10+n-1 (smaller only for tests)")
    ap.add_argument("--max-retries", type=int, default=30,
                    help="retries per LLM call (429s and intermittent 403s; ~1-2 min each at the cap)")
    ap.add_argument("--key", action="append", default=None,
                    help="service-account JSON; repeat to use several accounts in parallel (default: GOOGLE_APPLICATION_CREDENTIALS)")
    ap.add_argument("--memory-dir", default=None,
                    help="AS3b: put memory_<task>.md from this directory in every refinement prompt")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    global HELDOUT
    HELDOUT = list(range(10, 10 + a.heldout_n))
    plan = json.loads(pathlib.Path(a.plan).read_text())
    plan = plan["plan"] if "plan" in plan and "args" in plan else plan
    plan = {t: [str(ROOT / f) for f in files] for t, files in plan.items()}   # paths are relative to the repository
    # One config per set of modes, so running further arms in the same directory keeps every arm's config.
    cfg_file = out / "run_config.json"
    if cfg_file.exists() and json.loads(cfg_file.read_text())["args"]["modes"] != a.modes:
        cfg_file = out / f"run_config.{'_'.join(a.modes)}.json"
    saved_plan = {t: [rel(f) for f in files] for t, files in plan.items()}
    if cfg_file.exists() and {t: [rel(locate(f)) for f in files] for t, files in json.loads(cfg_file.read_text())["plan"].items()} != saved_plan:
        raise ValueError(f"Plan differs from the one this run directory used: {cfg_file}")
    mem = {t: sha(memory_text(a, t)) for t in plan} if a.memory_dir else None
    args = {k: v for k, v in vars(a).items() if k != "key"}           # the key files are not recorded
    args.update({k: rel(args[k]) for k in ("out", "plan", "memory_dir") if args[k]})
    save_json(cfg_file, dict(plan=saved_plan, args=args, **({"memory_sha1": mem} if mem else {})))
    llm = VertexLLM(a.key or [KEY], model=a.model, location="global", call_log=str(out / "llm_calls.jsonl"),
                    max_retries=a.max_retries, base_delay=4.0, max_delay=120.0, timeout_s=1800,
                    thinking_level=a.thinking_level, max_budget_usd=a.max_budget_usd, run_tag="as2")
    spent0 = spent_usd()
    pool = EvalPool(out / "queue", n_workers=a.workers, log_dir=out / "workers", worker_offset=a.worker_offset,
                    record_worker_states=False)
    runner = Runner(a, pool, llm)
    work = [(t, k, f, m) for k in range(max(len(v) for v in plan.values())) for t, v in plan.items()
            if k < len(v) for f in [v[k]] for m in a.modes]
    failed = False
    try:
        with ThreadPoolExecutor(a.concurrency) as ex:
            futs = {ex.submit(runner.rep, t, k, f, m): (t, k, m) for t, k, f, m in work}
            for fu in as_completed(futs):
                try:
                    fu.result()
                except Exception:
                    failed = True
                    log(f"{futs[fu]} CRASHED:\n{traceback.format_exc(limit=5)}")
    finally:
        pool.stop()
        s = spent_usd()
        log(f"AS2 spend this run ${s - spent0:.2f}; cumulative ${s:.2f}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
