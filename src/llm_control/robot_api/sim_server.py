"""GR00T MuJoCo sim + state stream + episode reset, for robot_api.

Runs run_sim_loop.py unchanged and hooks DefaultEnv.sim_step (physics thread):
  - PUB tcp://*:5560  msgpack state at 50 Hz sim time (see _state below)
  - REP tcp://*:5561  requests {"op": "land" | "snapshot" | "reset" | "push" | "ping"}
      land      lower the elastic band to standing height over 2 s, then release
      snapshot  store the current standing state as the reset pose (base moved to
                the origin, yaw removed)
      reset     teleport to the snapshot, place objects from "layout" (see
                tasks/scene.py; unlisted objects are parked), hold on the band at
                standing height for HOLD_S, release; replies when released
      push      failure injection for validation: external force "force" [N, world]
                on "body" (default torso_link) for "duration" s of sim time
  - optional JSONL log of every state message (--log)
  - --scene XML replaces the robot scene (tasks/scene.py writes one with objects)

  cd $GROOT_DIR
  env -u LD_LIBRARY_PATH .venv_sim/bin/python REPO/src/llm_control/robot_api/sim_server.py [--log JSONL]
"""
import argparse, json, os, sys, threading, time, runpy

import msgpack
import mujoco
import numpy as np
import zmq

ap = argparse.ArgumentParser()
ap.add_argument("--log", default=None)
ap.add_argument("--state-port", type=int, default=5560)
ap.add_argument("--req-port", type=int, default=5561)
ap.add_argument("--scene", default=None, help="absolute path of a scene XML")
ap.add_argument("--domain", type=int, default=None, help="Unitree DDS domain (default: the WBC config's 0)")
args, rest = ap.parse_known_args()
sys.argv = [sys.argv[0]] + rest

from gear_sonic.utils.mujoco_sim import base_sim as bs

PUB_EVERY = 4                                  # physics steps (200 Hz) per state message
HAND_OFFSET = {"left": np.array([0.18, -0.025, 0.0]), "right": np.array([0.18, 0.025, 0.0])}
FEET = {"left_ankle_roll_link", "right_ankle_roll_link"}
BAND_STAND = -0.19                             # band length that holds the pelvis at ~0.78 m
HOLD_S = 1.0                                   # band hold after a reset teleport
FALL_TILT, FALL_Z = 45.0, 0.40                 # kneeling puts the pelvis at ~0.48 m (E1)
OBJ_LABEL = {"obj_wall": "wall", "obj_station": "station", "obj_button": "button",
             "obj_box": "box", "obj_gate_a": "gate", "obj_gate_b": "gate"}
PARK_X = -15.0                                 # objects with x below this are parked

ctx = zmq.Context()
pub = ctx.socket(zmq.PUB); pub.bind(f"tcp://*:{args.state_port}")
rep = ctx.socket(zmq.REP); rep.bind(f"tcp://*:{args.req_port}")
log = open(args.log, "w", buffering=1 << 16) if args.log else None

_lock = threading.Lock()
_S = dict(n=0, ids=None, snapshot=None, pending=None, done=threading.Event(),
          band_ramp=None, band_release_at=None, fall_reset=0, episode=0, push=None)


def _ids(m):
    pelvis = m.body("pelvis").id
    robot = {b for b in range(m.nbody) if b == pelvis or _is_desc(m, b, pelvis)}
    owner = {}                                     # geom id -> label
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if b in robot:
            owner[g] = ("robot", m.body(b).name)
        elif m.geom(g).name == "floor":
            owner[g] = ("env", "floor")
        else:
            root = b
            while m.body_parentid[root] != 0:
                root = m.body_parentid[root]
            nm = m.body(b).name if m.body(b).name in OBJ_LABEL else m.body(root).name
            owner[g] = ("env", OBJ_LABEL.get(nm, nm or "world"))
    objs = {n: m.body(n).id for n in OBJ_LABEL if _has_body(m, n)}
    robot_jnts = [j for j in range(m.njnt) if m.jnt_bodyid[j] in robot]
    robot_nq = int(max(m.jnt_qposadr[j] + (7 if m.jnt_type[j] == 0 else 1) for j in robot_jnts))
    return dict(floor=m.geom("floor").id, pelvis=pelvis, owner=owner, objs=objs,
                robot_nq=robot_nq,
                wrist={s: m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")})


def _is_desc(m, b, root):
    while b != 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return False


def _has_body(m, name):
    try:
        m.body(name); return True
    except KeyError:
        return False


def _yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _objects(m, d, I):
    """Task observation: object poses and button state (world frame)."""
    from tasks import scene as sc
    out = {}
    o = I["objs"]
    for name, key in (("obj_wall", "wall"), ("obj_station", "station"), ("obj_gate_a", "gate_a"),
                      ("obj_gate_b", "gate_b")):
        if name in o:
            b = o[name]
            out[key] = dict(pos=d.xpos[b][:2].tolist(), yaw=_yaw_of(d.xquat[b]),
                            active=bool(d.xpos[b][0] > PARK_X))
    if "obj_button" in o:
        b = o["obj_button"]
        R = d.xmat[b].reshape(3, 3)
        q = float(d.qpos[m.joint("obj_button_slide").qposadr[0]])
        front = d.xpos[b] + R @ np.array([-2 * sc.BUTTON_CAP_HALF[0], 0, 0])
        out["button"] = dict(pos=front.tolist(), normal=(-R[:, 0]).tolist(), depth=q,
                             pressed=bool(q >= sc.BUTTON_PRESS_DEPTH),
                             active=bool(d.xpos[b][0] > PARK_X))
    if "obj_box" in o:
        b = o["obj_box"]
        a = m.joint("obj_box_free").qposadr[0]; v = m.joint("obj_box_free").dofadr[0]
        R = d.xmat[b].reshape(3, 3)
        out["box"] = dict(pos=d.qpos[a:a + 3].tolist(), yaw=_yaw_of(d.qpos[a + 3:a + 7]),
                          tilt_deg=float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))),
                          lin_vel=d.qvel[v:v + 3].tolist(), active=bool(d.qpos[a] > PARK_X))
    try:
        sid = m.site("obj_goal").id
        out["goal"] = dict(pos=m.site_pos[sid][:2].tolist(), active=bool(m.site_pos[sid][0] > PARK_X))
    except KeyError:
        pass
    return out


def _yaw_quat_inv(q):
    w, x, y, z = q
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(-yaw / 2), 0, 0, np.sin(-yaw / 2)])


def _state(env):
    m, d, I = env.mj_model, env.mj_data, _S["ids"]
    p0, R0, q0 = d.xpos[I["pelvis"]], d.xmat[I["pelvis"]].reshape(3, 3), d.xquat[I["pelvis"]]
    w, x, y, z = q0
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    tilt = float(np.degrees(np.arccos(np.clip(R0[2, 2], -1, 1))))
    hands = {}
    for s in ("left", "right"):
        Rw = d.xmat[I["wrist"][s]].reshape(3, 3)
        pw = d.xpos[I["wrist"][s]] + Rw @ HAND_OFFSET[s]
        hands[s] = dict(world=pw.tolist(), pelvis=(R0.T @ (pw - p0)).tolist())
    floor_bodies, self_pairs, env_force = set(), set(), {}
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        k1, n1 = I["owner"][c.geom1]; k2, n2 = I["owner"][c.geom2]
        if k1 == "env" and k2 == "env":
            continue                               # e.g. box on floor
        if k1 == "robot" and k2 == "robot":
            self_pairs.add(tuple(sorted((n1, n2)))); continue
        body, other = (n1, n2) if k1 == "robot" else (n2, n1)
        if other == "floor" and body in FEET:
            continue
        if other == "floor":
            floor_bodies.add(body)
        mujoco.mj_contactForce(m, d, i, f6)
        env_force[(body, other)] = env_force.get((body, other), 0.0) + float(abs(f6[0]))
    band = env.elastic_band
    return dict(
        sim_t=float(d.time), wall=time.time(), episode=_S["episode"],
        pos=d.qpos[:3].tolist(), quat=d.qpos[3:7].tolist(), yaw=yaw, tilt_deg=tilt,
        lin_vel=d.qvel[:3].tolist(), ang_vel=d.qvel[3:6].tolist(),
        hands=hands, floor_contacts=sorted(floor_bodies),
        self_contacts=[list(p) for p in sorted(self_pairs)],
        contacts=[[b, o, round(f, 2)] for (b, o), f in sorted(env_force.items())],
        objects=_objects(m, d, I),
        fallen=bool(tilt > FALL_TILT or d.qpos[2] < FALL_Z),
        band=bool(band.enable), fall_reset=_S["fall_reset"])


def _apply_request(env):
    """Runs in the physics thread between steps."""
    req = _S["pending"]; _S["pending"] = None
    m, d, band = env.mj_model, env.mj_data, env.elastic_band
    op = req["op"]
    if op == "land":
        band.enable = True
        _S["band_ramp"] = (d.time, band.length, BAND_STAND, 2.0)
        _S["band_release_at"] = d.time + 2.0 + 1.0
        return dict(ok=True, note="landing")
    if op == "push":
        body = req.get("body", "torso_link")
        _S["push"] = (m.body(body).id, np.array(req["force"], float), d.time + req.get("duration", 0.2))
        return dict(ok=True, body=body)
    if op == "snapshot":
        q = d.qpos[:_S["ids"]["robot_nq"]].copy()
        q[:2] = 0.0
        mujoco.mju_mulQuat(q[3:7], _yaw_quat_inv(d.qpos[3:7]), d.qpos[3:7].copy())
        _S["snapshot"] = q
        return dict(ok=True, qpos_z=float(q[2]))
    if op == "reset":
        if _S["snapshot"] is None:
            return dict(ok=False, error="no snapshot; call snapshot after landing")
        d.qpos[:_S["ids"]["robot_nq"]] = _S["snapshot"]
        d.qvel[:] = 0.0; d.qacc[:] = 0.0; d.xfrc_applied[:] = 0.0
        _S["push"] = None
        _place_objects(m, d, req.get("layout") or {})
        mujoco.mj_forward(m, d)
        band.enable = True; band.length = BAND_STAND
        _S["band_ramp"] = None
        _S["band_release_at"] = d.time + HOLD_S
        _S["episode"] += 1
        return dict(ok=True, episode=_S["episode"], hold_s=HOLD_S)
    return dict(ok=True)


def _place_objects(m, d, layout):
    from tasks.scene import PARK, BOX_HALF, BUTTON_Z
    for name in ("obj_wall", "obj_station", "obj_box", "obj_goal", "obj_gate_a", "obj_gate_b"):
        pose = layout.get(name, PARK[name])
        if name == "obj_goal":
            try:
                m.site_pos[m.site("obj_goal").id][:2] = pose[:2]
            except KeyError:
                pass
            continue
        if name not in _S["ids"]["objs"]:
            continue
        yaw = pose[2] if len(pose) > 2 else 0.0
        quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        if name == "obj_box":
            a = m.joint("obj_box_free").qposadr[0]
            d.qpos[a:a + 7] = [pose[0], pose[1], BOX_HALF[2]] + quat
        elif name == "obj_station":
            b = _S["ids"]["objs"][name]
            m.body_pos[b][:2] = pose[:2]; m.body_quat[b] = quat
            bz = pose[3] if len(pose) > 3 else BUTTON_Z  # optional button height
            m.body_pos[_S["ids"]["objs"]["obj_button"]][2] = bz
            m.geom_pos[m.geom("obj_station_housing").id][2] = bz
        else:
            b = _S["ids"]["objs"][name]
            m.body_pos[b][:2] = pose[:2]; m.body_quat[b] = quat
    if "obj_button" in _S["ids"]["objs"]:
        d.qpos[m.joint("obj_button_slide").qposadr[0]] = 0.0


def _band_tick(env):
    d, band = env.mj_data, env.elastic_band
    if _S["band_ramp"]:
        t0, l0, l1, dur = _S["band_ramp"]
        a = min(1.0, (d.time - t0) / dur)
        band.length = l0 + a * (l1 - l0)
        if a >= 1.0:
            _S["band_ramp"] = None
    if _S["band_release_at"] is not None and d.time >= _S["band_release_at"]:
        band.enable = False
        _S["band_release_at"] = None
        _S["done"].set()


_orig_step = bs.DefaultEnv.sim_step
def _sim_step(self):
    if _S["ids"] is None:
        _S["ids"] = _ids(self.mj_model)
    with _lock:
        if _S["pending"] is not None:
            _S["reply"] = _apply_request(self)
            _S["applied"].set()
    _band_tick(self)
    if _S["push"] is not None:
        b, f, t_end = _S["push"]
        if self.mj_data.time < t_end:
            self.mj_data.xfrc_applied[b, :3] = f
        else:
            self.mj_data.xfrc_applied[b, :3] = 0.0; _S["push"] = None
    _orig_step(self)
    _S["n"] += 1
    if _S["n"] % PUB_EVERY == 0:
        st = _state(self)
        pub.send(msgpack.packb(st))
        if log:
            log.write(json.dumps(st) + "\n")
        _S["fall_reset"] = 0
bs.DefaultEnv.sim_step = _sim_step

def _check_fall(self):
    """Replaces base_sim's check, which calls mj_resetData when the pelvis drops below
    0.2 m: that teleports the robot upright mid-episode and restarts sim time at 0.
    Here the fallen robot stays down until the next `reset`. fall_reset marks pelvis < 0.2 m."""
    self.fall = bool(self.mj_data.qpos[2] < 0.2)
    if self.fall:
        _S["fall_reset"] = 1
bs.DefaultEnv.check_fall = _check_fall

if args.domain is not None:                   # parallel workers: one DDS domain per sim+SONIC pair
    from gear_sonic.utils.mujoco_sim import simulator_factory as _sf
    _orig_cfi = _sf.ChannelFactoryInitialize
    _sf.ChannelFactoryInitialize = lambda d, *a, **k: _orig_cfi(args.domain, *a, **k)
    print(f"[sim_server] Unitree DDS domain {args.domain}", flush=True)

if args.scene:
    _orig_init_scene = bs.DefaultEnv.init_scene
    def _init_scene(self):
        self.config["ROBOT_SCENE"] = os.path.abspath(args.scene)   # Path / abs = abs
        _orig_init_scene(self)
    bs.DefaultEnv.init_scene = _init_scene
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _serve():
    while True:
        req = msgpack.unpackb(rep.recv())
        if req.get("op") == "ping":
            rep.send(msgpack.packb(dict(ok=True))); continue
        _S["applied"] = threading.Event()
        _S["done"].clear()
        with _lock:
            _S["pending"] = req
        _S["applied"].wait(5.0)
        reply = _S.get("reply", dict(ok=False, error="not applied"))
        if req["op"] in ("land", "reset") and reply.get("ok"):
            reply["released"] = _S["done"].wait(15.0)
        rep.send(msgpack.packb(reply))
threading.Thread(target=_serve, daemon=True).start()

print(f"[sim_server] state PUB :{args.state_port}, requests REP :{args.req_port}", flush=True)
sys.argv = ["run_sim_loop.py"] + rest              # e.g. --no-enable-onscreen for headless workers
runpy.run_path(os.path.join(os.path.dirname(bs.__file__), "../../scripts/run_sim_loop.py"),
               run_name="__main__")
