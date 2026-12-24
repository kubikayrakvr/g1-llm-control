"""Coordinator side of the parallel evaluator (file queue shared with eval_worker.py).

  pool = EvalPool(queue_dir, n_workers=4, log_dir=...)   # starts N worker.sh processes
  ids = pool.submit([dict(task=..., seed=..., policy_file=..., out=..., tag=...), ...])   # paths are saved relative to the repository
  results = pool.wait(ids)        # list of done-records, same order as ids
  pool.stop()

Workers are independent sim+SONIC pairs (robot_api/worker.sh); they are started one at a
time (SONIC loads TensorRT engines; staggering avoids start-up contention). A job whose
worker died is requeued once after `stuck_s`. A worker that exits with code 75 (its robot
could not be reset, or SONIC died; see eval_worker.py) is started again.
"""
import json, os, pathlib, subprocess, threading, time, uuid

import environment
from paths import rel

LLM = pathlib.Path(__file__).resolve().parent.parent


RESTART, MAX_RESTARTS = 75, 30                       # per worker


class EvalPool:
    def __init__(self, queue_dir, n_workers=4, log_dir=None, start=True, stuck_s=300, worker_offset=0,
                 record_worker_states=True):
        self.q = pathlib.Path(os.path.abspath(queue_dir))     # the workers run in another folder
        for d in ("pending", "running", "done"):
            (self.q / d).mkdir(parents=True, exist_ok=True)
        (self.q / "STOP").unlink(missing_ok=True)
        self.log_dir = pathlib.Path(os.path.abspath(log_dir or self.q / "workers"))
        self.n, self.stuck_s, self.procs, self.cancelled = n_workers, stuck_s, [], set()
        self.offset = worker_offset          # worker ids offset..offset+n-1 (ports/DDS domains per id)
        self.record_worker_states = record_worker_states
        self.restarts, self.stopping = {}, False
        if start:
            environment.append(self.q.parent / "environments.jsonl")
            try:
                self.start()
            except Exception:
                self.stop(timeout=60)          # do not leave started workers holding the GPU
                raise

    # GPU memory: each SONIC instance takes ~900 MB, so a 4 GB GPU fits 4 workers in total
    # across all pools (one too many fails with a TensorRT OutOfMemory).
    def _spawn(self, k):
        (self.q / f"ready.w{k}").unlink(missing_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with open(self.log_dir / f"w{k}.log", "a") as f:
            return subprocess.Popen(
                ["bash", str(LLM / "robot_api" / "worker.sh"), str(k), str(self.log_dir / f"w{k}"),
                 str(LLM / "studies" / "eval_worker.py"), "--queue", str(self.q)],
                stdout=f, stderr=subprocess.STDOUT,
                env=dict(os.environ, SONIC_WORKER_STATE_LOG=str(int(self.record_worker_states))))

    def _keep(self):
        """Start workers again that asked for it, one at a time."""
        while not self.stopping:
            for i, p in enumerate(self.procs):
                k = self.offset + i
                if self._restartable(k, p) and not (self.q / "STOP").exists():
                    self.restarts[k] = self.restarts.get(k, 0) + 1
                    print(f"[pool] worker {k} could not go on; starting it again ({self.restarts[k]})", flush=True)
                    time.sleep(10)                     # let the old SONIC free its ports and GPU memory
                    if not self.stopping:
                        self.procs[i] = self._spawn(k)
            time.sleep(1)

    def _restartable(self, k, p):
        return p.poll() == RESTART and self.restarts.get(k, 0) < MAX_RESTARTS

    def start(self, ready_timeout=400):
        for k in range(self.offset, self.offset + self.n):
            self.procs.append(self._spawn(k))
            t_end = time.time() + ready_timeout
            while not (self.q / f"ready.w{k}").exists():
                if self.procs[-1].poll() is not None or time.time() > t_end:
                    raise RuntimeError(f"worker {k} failed to start; see {self.log_dir}/w{k}.log")
                time.sleep(1)
            print(f"[pool] worker {k} ready", flush=True)
        threading.Thread(target=self._keep, daemon=True).start()

    def submit(self, jobs):
        ids = []
        for j in jobs:
            jid = j.get("id") or f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:8]}"
            j = dict(j, id=jid, policy_file=rel(j["policy_file"]), out=rel(j["out"]))
            tmp = self.q / "pending" / f".{jid}.tmp"
            tmp.write_text(json.dumps(j)); os.rename(tmp, self.q / "pending" / f"{jid}.json")
            ids.append(jid)
        return ids

    def cancel(self, ids):
        """Drop jobs that no worker has claimed yet (fast-fail gate)."""
        n = 0
        for jid in ids:
            try:
                (self.q / "pending" / f"{jid}.json").unlink(); n += 1; self.cancelled.add(jid)
            except FileNotFoundError:
                pass
        return n

    def poll(self, ids):
        return {jid: json.loads((self.q / "done" / f"{jid}.json").read_text())
                for jid in ids if (self.q / "done" / f"{jid}.json").exists()}

    def wait(self, ids, timeout=None):
        """Block until every non-cancelled job is done; returns their done-records in order."""
        requeued, t_end = set(), (time.time() + timeout if timeout else None)
        while True:
            want = [j for j in ids if j not in self.cancelled]
            done = self.poll(want)
            if len(done) == len(want):
                return [done[j] for j in want]
            for r in self.q.glob("running/*.json"):        # requeue jobs of dead workers, once
                jid = r.name.split(".w")[0]
                if jid in want and jid not in requeued and time.time() - r.stat().st_mtime > self.stuck_s:
                    requeued.add(jid)
                    os.rename(r, self.q / "pending" / f"{jid}.json")
                    print(f"[pool] requeued stuck job {jid}", flush=True)
            if not any(self.alive()) and self.procs:
                raise RuntimeError("all workers exited")
            if t_end and time.time() > t_end:
                raise TimeoutError(f"{len(want) - len(done)} jobs unfinished")
            time.sleep(0.5)

    def alive(self):
        return [p.poll() is None or self._restartable(self.offset + i, p) for i, p in enumerate(self.procs)]

    def stop(self, timeout=120):
        self.stopping = True
        (self.q / "STOP").touch()
        t_end = time.time() + timeout
        for p in self.procs:
            try:
                p.wait(max(1, t_end - time.time()))
            except subprocess.TimeoutExpired:
                p.terminate()
        self.procs = []
