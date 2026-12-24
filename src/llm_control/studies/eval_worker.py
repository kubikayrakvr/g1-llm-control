#!/usr/bin/env python3
"""Episode worker for the parallel evaluator (runs inside robot_api/worker.sh).

  bash robot_api/worker.sh K OUT/workerK studies/eval_worker.py --queue QUEUE_DIR

Loop: claim QUEUE/pending/<id>.json by atomic rename to QUEUE/running/<id>.w<K>.json, run
one episode, write the full episode (.json.gz) to job["out"] and a summary to
QUEUE/done/<id>.json. Exits when QUEUE/STOP exists and nothing is pending.

When the robot cannot be reset or SONIC has died, the worker exits with code 75 and EvalPool starts it again.

Job: {"id", "task", "seed", "policy_file", "out", "time_limit"?, "tag"?}, with paths relative to the repository
"""
import argparse, gzip, hashlib, json, os, pathlib, sys, time, traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tasks import specs, layouts
from analysis.events import extract
from llm.policy_runner import Sandbox, run_episode
from paths import locate, scrub


RESTART = 75                                          # exit code: EvalPool starts this worker again


class UnsettledReset(RuntimeError):
    pass


class ControllerExited(RuntimeError):
    pass


def check_controller(pid):
    if pid is None:
        return
    try:
        os.kill(pid, 0)
    except ProcessLookupError as exc:
        raise ControllerExited("SONIC exited while the simulator was running") from exc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    a = ap.parse_args()
    q = pathlib.Path(a.queue)
    for d in ("pending", "running", "done"):
        (q / d).mkdir(parents=True, exist_ok=True)
    wid = os.environ.get("WORKER_ID", "0")
    sonic_pid = int(os.environ["SONIC_WRAPPER_PID"]) if "SONIC_WRAPPER_PID" in os.environ else None
    from robot_api import RobotAPI
    api = RobotAPI()
    boxes = {}                                        # code sha -> Sandbox (reused across seeds)
    try:
        start = api.start()
        print(f"[w{wid}] start:", start, flush=True)
        if not start["settled"]:
            raise RuntimeError("Robot failed to settle during worker startup")
        check_controller(sonic_pid)
        (q / f"ready.w{wid}").touch()
        while True:
            check_controller(sonic_pid)
            jobs = sorted(q.glob("pending/*.json"))
            if not jobs:
                if (q / "STOP").exists():
                    break
                time.sleep(0.3); continue
            mine = q / "running" / f"{jobs[0].stem}.w{wid}.json"
            try:
                # Mark claim time before the rename so waiting in the queue does not
                # make an active episode look stuck to the coordinator.
                os.utime(jobs[0], None)
                os.rename(jobs[0], mine)              # atomic claim
            except FileNotFoundError:
                continue                              # another worker took it
            job = json.loads(mine.read_text())
            t0 = time.time(); broken = False
            try:
                code = locate(job["policy_file"]).read_text()
                sha = hashlib.sha1(code.encode()).hexdigest()[:10]
                if sha not in boxes:
                    if len(boxes) > 8:
                        for b in boxes.values():
                            b.close()
                        boxes.clear()
                    boxes[sha] = Sandbox(code)
                L = (dict(seed=job["seed"], layout=job["layout"], override=True) if job.get("layout")
                     else layouts.SAMPLERS[job["task"]](job["seed"]))
                spec = specs.get(job["task"], layout=L["layout"], time_limit=job.get("time_limit", 60.0))
                os.utime(mine, None)                  # the run gets the coordinator's full time allowance
                info = api.reset(layout=L["layout"])
                # After a fall, SONIC's carried-over history can need longer than one
                # 15 s settle window.
                # Retry with longer windows; the episode still starts only from a settled stand.
                for settle_s in (30.0, 45.0):
                    if info["settled"]:
                        break
                    check_controller(sonic_pid)
                    info = api.reset(layout=L["layout"], settle_timeout=settle_s)
                if not info["settled"]:
                    check_controller(sonic_pid)
                    raise UnsettledReset("Robot failed to settle after three resets")
                run = run_episode(api, boxes[sha], spec, time_limit=spec["time_limit"])
                run["errors"] = [dict(e, error=scrub(e["error"])) for e in run["errors"]]
                check_controller(sonic_pid)
                log = api.episode_log(spec=spec, policy=job.get("tag"), seed=job["seed"])
                res = extract(log, spec)
                rec = dict(job=job, policy=job.get("tag"), seed=job["seed"], task=job["task"],
                           code_sha=sha, layout=L, reset=info, worker=wid,
                           run={k: v for k, v in run.items() if k != "actions"},
                           wall_s=round(time.time() - t0, 1), result=res)
                out = locate(job["out"]); out.parent.mkdir(parents=True, exist_ok=True)
                episode_tmp = out.with_name(f".{out.name}.{job['id']}.w{wid}.tmp")
                try:
                    with gzip.open(episode_tmp, "wt") as fh:
                        json.dump(dict(rec, actions=run["actions"], log=log), fh)
                    episode_tmp.replace(out)
                finally:
                    episode_tmp.unlink(missing_ok=True)
                o = res["outcome"]
                summ = dict(id=job["id"], ok=True, task=job["task"], seed=job["seed"], tag=job.get("tag"),
                            worker=wid, end=run["end"], outcome=o, out=job["out"], wall_s=rec["wall_s"],
                            reset_s=round(info["reset_s"], 2), settled=info["settled"],
                            error=run["errors"][0]["error"].splitlines()[-1][:200] if run["errors"] else None)
            except Exception as exc:
                summ = dict(id=job["id"], ok=False, worker=wid, task=job.get("task"), seed=job.get("seed"),
                            tag=job.get("tag"), retryable=isinstance(exc, (UnsettledReset, ControllerExited)),
                            error_type=type(exc).__name__,
                            exception=scrub(traceback.format_exc(limit=4))[-1500:])
                broken = isinstance(exc, (UnsettledReset, ControllerExited))
            tmp = q / "done" / f".{job['id']}.tmp"
            tmp.write_text(json.dumps(summ)); os.rename(tmp, q / "done" / f"{job['id']}.json")
            mine.unlink(missing_ok=True)
            print(f"[w{wid}] {job['id']}: " + (f"{summ['outcome']['result']} clean={summ['outcome'].get('clean')} "
                  f"{summ['wall_s']}s" if summ["ok"] else "EXCEPTION"), flush=True)
            if broken:
                return RESTART
    finally:
        for b in boxes.values():
            b.close()
        api.close()


if __name__ == "__main__":
    try:
        code = main()
    except ControllerExited as exc:                   # SONIC died between two jobs
        print(exc, flush=True); code = RESTART
    sys.exit(code)
