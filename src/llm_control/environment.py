"""What a study ran on: hardware, OS, package versions and the GR00T-WholeBodyControl commit.

EvalPool appends one record per start to environments.jsonl next to its queue. Nothing here raises: what cannot be
found is null. The host name and user name are left out.

  python3 src/llm_control/environment.py      # print the record of this machine
"""
import hashlib, json, os, pathlib, platform, subprocess, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paths import GROOT, ROOT

PACKAGES = ("mujoco", "numpy", "pyzmq", "msgpack", "google-genai")
VERSIONS = ("import json, sys\nfrom importlib import metadata as m\nr = {'python': sys.version.split()[0]}\n"
            "for p in sys.argv[1:]:\n    try: r[p] = m.version(p)\n    except m.PackageNotFoundError: pass\nprint(json.dumps(r))")


def _run(*cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _field(path, key, sep):
    try:
        for line in open(path):
            k, _, v = line.partition(sep)
            if k.strip() == key:
                return v.strip().strip('"')
    except OSError:
        pass
    return None


def _repo(path):
    """Commit and local changes of the repository whose top folder is `path` (None if it is not one)."""
    top = _run("git", "-C", str(path), "rev-parse", "--show-toplevel")
    if not top or pathlib.Path(top).resolve() != pathlib.Path(path).resolve():
        return None
    diff = _run("git", "-C", str(path), "diff", "HEAD")
    return dict(commit=_run("git", "-C", str(path), "rev-parse", "HEAD"),
                changed_files=(_run("git", "-C", str(path), "diff", "HEAD", "--name-only") or "").splitlines(),
                diff_sha256=hashlib.sha256(diff.encode()).hexdigest() if diff else None)


def _versions(python):
    out = _run(str(python), "-c", VERSIONS, *PACKAGES)
    return json.loads(out) if out else None


def record():
    return dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), cpu=_field("/proc/cpuinfo", "model name", ":"),
                threads=os.cpu_count(), ram=_field("/proc/meminfo", "MemTotal", ":"),
                gpu=_run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"),
                os=_field("/etc/os-release", "PRETTY_NAME", "="), kernel=platform.release(),
                groot=_repo(GROOT), this_repo=_repo(ROOT),
                llm_env=_versions(sys.executable), sim_env=_versions(GROOT / ".venv_sim/bin/python"))


def append(path):
    """Add this machine's record to a .jsonl file. A failure is printed and never stops a run."""
    try:
        with open(path, "a") as f:
            f.write(json.dumps(record()) + "\n")
    except Exception as e:                               # noqa: BLE001
        print(f"[environment] not recorded: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    print(json.dumps(record(), indent=1))
