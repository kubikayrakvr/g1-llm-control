"""Headless GR00T MuJoCo sim with ground-truth logging for experiments.

Runs run_sim_loop.py unchanged and additionally
  - releases the elastic band when BAND_FLAG appears,
  - writes one CSV row every 4 physics steps (50 Hz sim time) to OUT_CSV:
      wall, sim_t, base pose/vel, yaw, tilt, both SONIC hand points (wrist_yaw_link
      origin + (0.18, -/+0.025, 0) local offset) in the pelvis frame and world frame,
      wrist orientation relative to the pelvis, robot-floor contacts other than the
      feet, robot self-contact count, band state, and built-in fall-reset events.

  cd $GROOT_DIR
  env -u LD_LIBRARY_PATH .venv_sim/bin/python REPO/src/llm_control/calibration/sim_logger.py BAND_FLAG OUT_CSV
"""
import atexit, os, signal, sys, time, runpy

import mujoco
import numpy as np

BAND_FLAG, OUT_CSV = sys.argv[1], sys.argv[2]
del sys.argv[1:3]

from gear_sonic.utils.mujoco_sim import unitree_sdk2py_bridge as b, base_sim as bs

LOG_EVERY = 4
HAND_OFFSET = {"left": np.array([0.18, -0.025, 0.0]), "right": np.array([0.18, 0.025, 0.0])}
FEET = {"left_ankle_roll_link", "right_ankle_roll_link"}
LOWER_TO = float(os.environ.get("E1_BAND_LOWER", "-0.18"))   # band length before release (m)

COLS = (["wall", "sim_t", "px", "py", "pz", "qw", "qx", "qy", "qz",
         "vx", "vy", "vz", "wx", "wy", "wz", "yaw", "tilt_deg"]
        + [f"{s}_{a}" for s in ("lp", "rp") for a in "xyz"]           # hand point, pelvis frame
        + [f"{s}_{a}" for s in ("lq", "rq") for a in "wxyz"]          # wrist quat rel. pelvis
        + [f"{s}_{a}" for s in ("lw", "rw") for a in "xyz"]           # hand point, world
        + ["floor_bodies", "self_contacts", "band", "fall_reset"])

out = open(OUT_CSV, "w", buffering=1 << 16)
out.write(",".join(COLS) + "\n")
atexit.register(out.close)
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

# --- band release on flag file ---------------------------------------------------
_orig_band = b.ElasticBand.__init__
def _band_init(self):
    _orig_band(self)
    import threading
    def watch():
        while not os.path.exists(BAND_FLAG):
            time.sleep(0.05)
        # Soft landing: the band holds the pelvis at ~0.96 m, ~0.18 m above standing
        # height. Lower it over 2 s so the feet touch before release (dropped
        # from full height, the robot falls).
        for k in range(1, 21):
            self.length = LOWER_TO * k / 20
            time.sleep(0.1)
        time.sleep(1.5)
        self.enable = False
        print("[logger] elastic band released", flush=True)
    threading.Thread(target=watch, daemon=True).start()
b.ElasticBand.__init__ = _band_init

# --- logging hook ----------------------------------------------------------------
_state = {"n": 0, "ids": None, "fall": 0}

def _ids(m):
    floor = m.geom("floor").id
    pelvis = m.body("pelvis").id
    wrist = {s: m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")}
    return floor, pelvis, wrist

def _log(env):
    m, d = env.mj_model, env.mj_data
    if _state["ids"] is None:
        _state["ids"] = _ids(m)
    floor, pelvis, wrist = _state["ids"]

    p0, R0, q0 = d.xpos[pelvis], d.xmat[pelvis].reshape(3, 3), d.xquat[pelvis]
    qw, qx, qy, qz = q0
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    tilt = np.degrees(np.arccos(np.clip(R0[2, 2], -1, 1)))
    q0inv = np.zeros(4); mujoco.mju_negQuat(q0inv, q0)

    hp, hq, hw = [], [], []
    for s in ("left", "right"):
        Rw = d.xmat[wrist[s]].reshape(3, 3)
        pw = d.xpos[wrist[s]] + Rw @ HAND_OFFSET[s]
        hw += list(pw)
        hp += list(R0.T @ (pw - p0))
        qr = np.zeros(4); mujoco.mju_mulQuat(qr, q0inv, d.xquat[wrist[s]])
        hq += list(qr if qr[0] >= 0 else -qr)

    floor_bodies, self_contacts = set(), 0
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if c.geom1 == floor or c.geom2 == floor:
            name = m.body(b2 if c.geom1 == floor else b1).name
            if name not in FEET:
                floor_bodies.add(name)
        elif b1 != 0 and b2 != 0:
            self_contacts += 1

    band = getattr(env, "elastic_band", None)
    row = ([time.time(), d.time] + list(d.qpos[:7]) + list(d.qvel[:6]) + [yaw, tilt]
           + hp + hq + hw
           + ["|".join(sorted(floor_bodies)), self_contacts,
              int(bool(band and band.enable)), _state["fall"]])
    out.write(",".join(f"{v:.5f}" if isinstance(v, float) else str(v) for v in row) + "\n")
    _state["fall"] = 0

_orig_step = bs.DefaultEnv.sim_step
def _sim_step(self):
    _orig_step(self)
    _state["n"] += 1
    if _state["n"] % LOG_EVERY == 0:
        _log(self)
bs.DefaultEnv.sim_step = _sim_step

_orig_check_fall = bs.DefaultEnv.check_fall
def _check_fall(self):
    if self.mj_data.qpos[2] < 0.2:
        _state["fall"] = 1               # built-in reset is about to happen
    _orig_check_fall(self)
bs.DefaultEnv.check_fall = _check_fall

sys.argv = ["run_sim_loop.py"]
runpy.run_path(os.path.join(os.path.dirname(bs.__file__), "../../scripts/run_sim_loop.py"),
               run_name="__main__")
