"""RobotAPI: the control surface LLM-generated code calls (ZMQ planner channel).

Talks to SONIC (`deploy.sh --input-type zmq_manager sim`) over its ZMQ planner topic and
to sim_server.py for state and episode resets. A 20 Hz keepalive thread re-sends the
current command, so SONIC's 1 s planner timeout does not expire.
Limits come from the action-space calibration (E1, docs/REPRODUCE.md).

Frames: world = sim frame (x forward at spawn, z up, origin at spawn). Headings are
world yaw in rad. Wrist targets are SONIC hand points in the pelvis frame (x forward,
y left, z up); a hand point is ~0.18 m beyond the wrist joint, roughly the palm.

Run with the sim venv: .venv_sim/bin/python (pyzmq, msgpack, gear_sonic).
"""
import math, threading, time
from collections import deque

import msgpack
import zmq
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (
    build_command_message, build_planner_message)

# --- limits measured in E1 ---------------------------------------------------------
SLOW_MIN, SLOW_MAX = 0.4, 0.8        # SLOW_WALK tracks 0.4-0.8 m/s; < 0.3 barely moves
WALK_SPEED = 1.0                     # WALK runs at its default ~1.0 m/s
MAX_TURN_RATE = 1.0                  # rad/s, ramp applied to heading set-points
WRIST_BOX = dict(x=(0.15, 0.40), y=(-0.05, 0.35), z=(-0.15, 0.28))   # left hand; right mirrored
SQUAT_RANGE = (0.57, 0.72)           # achievable pelvis heights in IDEL_SQUAT
KNEEL_HEIGHT = 0.49                  # IDEL_KNEEL pelvis height (command is ignored)

MODES = {"idle": 0, "slow": 1, "walk": 2, "squat": 4, "kneel": 6}
IDENT = [1.0, 0.0, 0.0, 0.0]
HEAD_POS = [0.0241, -0.0081, 0.4028]
HEAD_QUAT = [0.9991, 0.011, 0.0402, -0.0002]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class RobotAPI:
    def __init__(self, sonic_port=None, state_port=None, req_port=None, rate=20.0,
                 trace_len=60000):
        # parallel workers (robot_api/worker.sh): ports offset by 10 * WORKER_ID + 10
        import os
        off = 10 * int(os.environ.get("WORKER_ID", "-1")) + 10 if os.environ.get("WORKER_ID") else 0
        sonic_port = sonic_port or 5556 + off
        state_port = state_port or 5560 + off
        req_port = req_port or 5561 + off
        self.ctx = zmq.Context()
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.bind(f"tcp://*:{sonic_port}")
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.connect(f"tcp://localhost:{state_port}")
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.req_addr = f"tcp://localhost:{req_port}"
        self.period = 1.0 / rate

        self._lock = threading.Lock()
        self._cmd = dict(mode="idle", move_dir=0.0, speed=-1.0, height=-1.0, wrists=None)
        self._psi = 0.0                    # heading sent to SONIC (world yaw)
        self._psi_target = 0.0
        self._yaw_rate = None              # if set, psi_target advances continuously
        self._state = None
        self.states = deque(maxlen=trace_len)     # every state message (50 Hz)
        self.commands = deque(maxlen=trace_len)   # (wall, command snapshot) on change
        self._running = True
        threading.Thread(target=self._recv_loop, daemon=True).start()
        threading.Thread(target=self._send_loop, daemon=True).start()

    # --- plumbing --------------------------------------------------------------------
    def _recv_loop(self):
        while self._running:
            if self.sub.poll(200):
                st = msgpack.unpackb(self.sub.recv())
                self._state = st
                self.states.append(st)

    def _send_loop(self):
        last = time.monotonic()
        while self._running:
            now = time.monotonic(); dt = now - last; last = now
            with self._lock:
                if self._yaw_rate is not None:
                    self._psi_target = self._psi_target + self._yaw_rate * dt
                err = _wrap(self._psi_target - self._psi)
                step = MAX_TURN_RATE * dt
                self._psi = _wrap(self._psi + _clamp(err, -step, step))
                c = dict(self._cmd); psi = self._psi
            facing = [math.cos(psi), math.sin(psi), 0.0]
            moving = c["mode"] in ("slow", "walk")
            movement = [math.cos(c["move_dir"]), math.sin(c["move_dir"]), 0.0] if moving else [0.0, 0.0, 0.0]
            kw = {}
            if c["wrists"] is not None:
                w = c["wrists"]
                kw = dict(vr_3pt_position=w[0:3] + w[7:10] + HEAD_POS,
                          vr_3pt_orientation=w[3:7] + w[10:14] + HEAD_QUAT)
            self.pub.send(build_planner_message(
                mode=MODES[c["mode"]], movement=movement, facing=facing,
                speed=c["speed"] if moving else -1.0, height=c["height"], **kw))
            time.sleep(max(0.0, self.period - (time.monotonic() - now)))

    def _set(self, **kw):
        with self._lock:
            self._cmd.update(kw)
            snap = dict(self._cmd, psi_target=self._psi_target, yaw_rate=self._yaw_rate)
        self.commands.append((time.time(), snap))

    def _request(self, op, timeout=30.0, **kw):
        s = self.ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(self.req_addr)
        s.send(msgpack.packb(dict(op=op, **kw)))
        if not s.poll(int(timeout * 1000)):
            s.close(); raise TimeoutError(f"sim_server did not answer '{op}'")
        r = msgpack.unpackb(s.recv()); s.close()
        if not r.get("ok"):
            raise RuntimeError(f"sim_server '{op}' failed: {r}")
        return r

    # --- session ---------------------------------------------------------------------
    def start(self, settle_timeout=20.0):
        """Start SONIC control, land the robot from the band, store the reset pose."""
        self.wait_for_state(30.0)
        time.sleep(1.0)                                   # PUB/SUB slow joiner
        for _ in range(30):                               # start is idempotent in SONIC
            self.pub.send(build_command_message(start=True, stop=False, planner=True))
            time.sleep(0.1)
        time.sleep(2.0)
        self._request("land")
        info = self.wait_settled(settle_timeout)
        self._request("snapshot")
        return info

    def reset(self, layout=None, settle_timeout=15.0):
        """Teleport to the standing start pose at the origin, yaw 0, and place the task
        objects (layout: object -> pose, see tasks/scene.py; None parks them all).
        Starts a new episode record (states and commands, see episode_log).
        Returns timing and pose."""
        t0 = time.time()
        self._yaw_rate = None
        with self._lock:
            self._psi = self._psi_target = 0.0
        self._set(mode="idle", move_dir=0.0, speed=-1.0, height=-1.0, wrists=None,
                  wrists_req=None, clamp_m=0.0)
        r = self._request("reset", layout=layout or {})
        info = self.wait_settled(settle_timeout)
        info.update(reset_s=time.time() - t0, episode=r.get("episode"))
        self.states.clear(); self.commands.clear()
        self._set()                                   # first command of the episode
        self.episode_info = dict(info, layout=layout or {}, t_start=time.time())
        return info

    def episode_log(self, **meta):
        """Everything recorded since the last reset: states (50 Hz), commands (on change),
        reset info and any meta (task spec, outcome). Input to analysis/events.py."""
        return dict(states=list(self.states),
                    commands=[dict(c, wall=t) for t, c in self.commands],
                    reset=getattr(self, "episode_info", None), meta=meta)

    def _inject_push(self, force, duration=0.2, body="torso_link"):
        """Validation only (not part of the policy API): external force on a body."""
        return self._request("push", force=list(force), duration=duration, body=body)

    def close(self):
        self._set(mode="idle", wrists=None)
        time.sleep(0.3)
        self._running = False
        time.sleep(0.3)
        self.pub.close(0); self.sub.close(0); self.ctx.term()

    # --- observation -----------------------------------------------------------------
    def wait_for_state(self, timeout=10.0):
        t_end = time.time() + timeout
        while self._state is None:
            if time.time() > t_end:
                raise TimeoutError("no state from sim_server")
            time.sleep(0.05)

    def get_state(self):
        """Latest ground-truth state (50 Hz). Keys: sim_t, pos [x,y,z], yaw, tilt_deg,
        lin_vel, ang_vel, hands{left,right}{world,pelvis}, floor_contacts (non-foot
        bodies touching the floor), self_contacts, contacts [[robot_link, object,
        normal_force_N]], objects (button{pos,normal,depth,pressed}, box{pos,yaw,
        tilt_deg,lin_vel}, wall/station{pos,yaw}, goal{pos}; each with active), fallen,
        plus cmd_heading."""
        st = dict(self._state)
        st["cmd_heading"] = self._psi
        return st

    def world_to_pelvis(self, point, st=None):
        """World point [x,y,z] -> pelvis frame, using the measured pelvis pose."""
        st = st or self.get_state()
        w, x, y, z = st["quat"]
        R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        d = [point[i] - st["pos"][i] for i in range(3)]
        return [sum(R[r][c] * d[r] for r in range(3)) for c in range(3)]

    @staticmethod
    def in_wrist_workspace(p, side="left"):
        """True if a pelvis-frame hand point is inside the clamp box (no clamping)."""
        y = p[1] if side == "left" else -p[1]
        return (WRIST_BOX["x"][0] <= p[0] <= WRIST_BOX["x"][1] and
                WRIST_BOX["y"][0] <= y <= WRIST_BOX["y"][1] and
                WRIST_BOX["z"][0] <= p[2] <= WRIST_BOX["z"][1])

    def wait_settled(self, timeout=10.0, hold=1.0, v_max=0.05, tilt_max=6.0, z_min=0.72,
                     wz_max=0.1):
        """Block until the base is still (planar speed and yaw rate) and upright for
        `hold` s. Returns the pose."""
        t_end, since = time.time() + timeout, None
        while time.time() < t_end:
            st = self.get_state()
            ok = (math.hypot(*st["lin_vel"][:2]) < v_max and st["tilt_deg"] < tilt_max
                  and st["pos"][2] > z_min and abs(st["ang_vel"][2]) < wz_max)
            since = (since or time.time()) if ok else None
            if since and time.time() - since >= hold:
                return dict(settled=True, pos=st["pos"], yaw=st["yaw"], t=time.time())
            time.sleep(0.05)
        st = self.get_state()
        return dict(settled=False, pos=st["pos"], yaw=st["yaw"], t=time.time())

    # --- commands --------------------------------------------------------------------
    def set_base_velocity(self, vx, vy, frame="world", mode="slow"):
        """Walk with planar velocity (vx, vy) m/s. frame='world' or 'body' (current yaw).
        Speed is clamped to SLOW_WALK's usable range [0.4, 0.8]; below 0.05 the robot
        stops. mode='walk' runs at ~1.0 m/s regardless of speed. Heading is independent:
        use set_heading. Returns (direction_rad_world, speed_sent)."""
        v = math.hypot(vx, vy)
        if v < 0.05:
            self.stop(); return (None, 0.0)
        d = math.atan2(vy, vx)
        if frame == "body":
            d += self.get_state()["yaw"]
        if mode == "walk":
            self._set(mode="walk", move_dir=_wrap(d), speed=-1.0, height=-1.0)
            return (_wrap(d), WALK_SPEED)
        s = _clamp(v, SLOW_MIN, SLOW_MAX)
        self._set(mode="slow", move_dir=_wrap(d), speed=s, height=-1.0)
        return (_wrap(d), s)

    def stop(self):
        """Stop walking (expect 0.1-0.6 m of overshoot). Keeps heading and wrists."""
        self._set(mode="idle", speed=-1.0, height=-1.0)

    def set_heading(self, yaw):
        """Face world yaw (rad). The command ramps at <= 1 rad/s; the body lags."""
        with self._lock:
            self._yaw_rate = None
            self._psi_target = _wrap(yaw)
        self._set()

    def turn_to(self, yaw, tol=math.radians(4), max_iters=4, timeout=12.0):
        """Closed-loop heading: command yaw, then re-command with the measured residual
        added until |yaw error| < tol. SONIC's body settles ~10% short of a commanded
        facing change (E1), so set_heading alone leaves several degrees on big turns.
        Returns the final error in rad."""
        target = _wrap(yaw)
        cmd = target
        t_end = time.time() + timeout
        for _ in range(max_iters):
            self.set_heading(cmd)
            while abs(_wrap(self._psi - cmd)) > 1e-3 and time.time() < t_end:
                time.sleep(0.05)                       # wait for the command ramp
            self.wait_settled(timeout=max(0.5, t_end - time.time()), hold=0.5)
            err = _wrap(target - self.get_state()["yaw"])
            if abs(err) < tol or time.time() >= t_end:
                break
            cmd = _wrap(cmd + err)
        return err

    def set_yaw_rate(self, wz):
        """Turn continuously at wz rad/s (|wz| <= 1). set_heading cancels it."""
        with self._lock:
            self._yaw_rate = _clamp(wz, -MAX_TURN_RATE, MAX_TURN_RATE)
            self._psi_target = self._psi
        self._set()

    def set_wrist_targets(self, left, right=None, left_quat=None, right_quat=None):
        """Hand-point targets [x,y,z] in the pelvis frame (right defaults to the mirror
        of left). Clamped to the workspace measured in E1. Orientation defaults to
        identity (palm frame aligned with the pelvis, i.e. reaching forward), the only
        orientation covered by the calibration. Returns the clamped (left, right)."""
        if right is None:
            right = [left[0], -left[1], left[2]]
        L = [_clamp(left[0], *WRIST_BOX["x"]), _clamp(left[1], *WRIST_BOX["y"]),
             _clamp(left[2], *WRIST_BOX["z"])]
        R = [_clamp(right[0], *WRIST_BOX["x"]), -_clamp(-right[1], *WRIST_BOX["y"]),
             _clamp(right[2], *WRIST_BOX["z"])]
        clamp = max(math.dist(L, left), math.dist(R, right))
        self._set(wrists=L + list(left_quat or IDENT) + R + list(right_quat or IDENT),
                  wrists_req=list(left) + list(right), clamp_m=clamp)
        return L, R

    def release_wrists(self):
        """Let the controller choose the arm pose (arms down)."""
        self._set(wrists=None, wrists_req=None, clamp_m=0.0)

    def set_posture(self, posture, height=None):
        """'stand', 'squat' (height 0.57-0.72 m) or 'kneel' (~0.49 m). The robot cannot
        walk while squatting or kneeling."""
        if posture == "stand":
            self._set(mode="idle", height=-1.0, speed=-1.0)
        elif posture == "squat":
            h = _clamp(height if height is not None else 0.65, *SQUAT_RANGE)
            self._set(mode="squat", height=h, speed=-1.0)
        elif posture == "kneel":
            self._set(mode="kneel", height=0.4, speed=-1.0)
        else:
            raise ValueError(posture)
