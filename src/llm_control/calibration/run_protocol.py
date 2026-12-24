#!/usr/bin/env python3
"""Play protocol.PROTOCOL to SONIC over one channel at 20 Hz and log segment times.

  ros2: system python (rclpy). SONIC in `manager` mode, `]` pressed, band released,
        `$` pressed before this starts. Publishes ControlPolicy/upper_body_pose.
  zmq:  .venv_sim python (pyzmq + gear_sonic). SONIC started with
        `deploy.sh --input-type zmq_manager sim`. Binds PUB on tcp://*:5556, sends
        command{start, planner} itself and optionally touches the band flag file.

Output: <out>/segments.jsonl, one line per segment with wall-clock start/end, the
abstract command and (zmq) the commanded facing angle.

  python3 run_protocol.py ros2 --out DIR
  .venv_sim/bin/python run_protocol.py zmq --out DIR --band-flag FILE
"""
import argparse, json, math, os, pathlib, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protocol import PROTOCOL, NEUTRAL, cmd as make_cmd

RATE = 20.0
HEAD_POS = [0.0241, -0.0081, 0.4028]           # SONIC's default head target
HEAD_QUAT = [0.9991, 0.011, 0.0402, -0.0002]
ZMQ_MODES = {"idle": 0, "slow": 1, "walk": 2, "squat": 4, "kneel": 6}


class Ros2Channel:
    def __init__(self):
        import rclpy, msgpack
        from std_msgs.msg import ByteMultiArray
        self.rclpy, self.msgpack, self.Msg = rclpy, msgpack, ByteMultiArray
        rclpy.init()
        self.node = rclpy.create_node("e1_protocol")
        self.pub = self.node.create_publisher(ByteMultiArray, "ControlPolicy/upper_body_pose", 1)
        self.psi = 0.0                       # SONIC integrates the heading itself

    def send(self, c, dt):
        moving = c["mode"] in ("slow", "walk")
        mag = abs(c["speed"]) if c["speed"] > 0 else 1.0     # magnitude is ignored by SONIC
        nav = [mag * math.cos(c["dir"]), mag * math.sin(c["dir"]), c["wz"]] if moving \
            else [0.0, 0.0, c["wz"]]
        height = c["height"] if c["mode"] in ("squat", "kneel") else 0.75
        payload = self.msgpack.packb({
            "navigate_cmd": nav,
            "base_height_command": height,
            "locomotion_mode": 1 if c["mode"] == "walk" else 0,
            "toggle_policy_action": False,
            "wrist_pose": c["wrists"] or NEUTRAL,
        })
        msg = self.Msg()
        msg.data = [bytes([b]) for b in payload]
        self.pub.publish(msg)

    def subscribers(self):
        return self.pub.get_subscription_count()

    def close(self):
        self.node.destroy_node()
        self.rclpy.try_shutdown()


class ZmqChannel:
    def __init__(self, port):
        import zmq
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (
            build_command_message, build_planner_message)
        self.build_cmd, self.build_plan = build_command_message, build_planner_message
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PUB)
        self.sock.bind(f"tcp://*:{port}")
        self.psi = 0.0                       # commanded facing, integrated here at true dt

    def start_control(self):
        self.sock.send(self.build_cmd(start=True, stop=False, planner=True))

    def send(self, c, dt):
        self.psi += c["wz"] * dt
        moving = c["mode"] in ("slow", "walk")
        facing = [math.cos(self.psi), math.sin(self.psi), 0.0]
        movement = [math.cos(self.psi + c["dir"]), math.sin(self.psi + c["dir"]), 0.0] \
            if moving else [0.0, 0.0, 0.0]
        kw = {}
        if c["wrists"] is not None:
            w = c["wrists"]
            kw = dict(vr_3pt_position=w[0:3] + w[7:10] + HEAD_POS,
                      vr_3pt_orientation=w[3:7] + w[10:14] + HEAD_QUAT)
        self.sock.send(self.build_plan(
            mode=ZMQ_MODES[c["mode"]], movement=movement, facing=facing,
            speed=c["speed"] if moving else -1.0,
            height=c["height"] if c["mode"] in ("squat", "kneel") else -1.0, **kw))

    def subscribers(self):
        return "n/a"

    def close(self):
        self.sock.close(linger=0)
        self.ctx.term()


def hold(ch, seconds, c, period):
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        ch.send(c, period)
        if isinstance(ch, Ros2Channel):
            ch.rclpy.spin_once(ch.node, timeout_sec=0)
        time.sleep(period)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("channel", choices=["ros2", "zmq"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--band-flag", help="zmq: touch this file after start to drop the robot")
    ap.add_argument("--preroll", type=float, default=8.0, help="idle seconds before protocol")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ch = Ros2Channel() if a.channel == "ros2" else ZmqChannel(a.port)
    period = 1.0 / RATE
    idle = make_cmd()

    if a.channel == "zmq":
        time.sleep(1.0)                      # PUB/SUB slow-joiner
        t_end = time.monotonic() + 4.0
        while time.monotonic() < t_end:      # start is idempotent on SONIC's side
            ch.start_control()
            ch.send(idle, period)
            time.sleep(0.1)
        print("[e1] start + planner sent", flush=True)
        if a.band_flag:
            hold(ch, 2.0, idle, period)
            pathlib.Path(a.band_flag).touch()
            print("[e1] band released", flush=True)

    print(f"[e1] publishing (preroll {a.preroll:.0f} s)", flush=True)
    hold(ch, a.preroll, idle, period)
    print(f"[e1] protocol: {len(PROTOCOL)} segments, subscribers={ch.subscribers()}", flush=True)

    with open(out / "segments.jsonl", "w") as f:
        try:
            for i, seg in enumerate(PROTOCOL):
                rec = dict(i=i, name=seg.name, group=seg.group, cmd=seg.cmd,
                           t0=time.time(), psi0=ch.psi)
                t_next = time.monotonic()
                t_end = t_next + seg.seconds
                last = t_next
                while True:
                    now = time.monotonic()
                    if now >= t_end:
                        break
                    ch.send(seg.cmd, now - last)
                    last = now
                    if isinstance(ch, Ros2Channel):
                        ch.rclpy.spin_once(ch.node, timeout_sec=0)
                    t_next += period
                    time.sleep(max(0.0, t_next - time.monotonic()))
                rec.update(t1=time.time(), psi1=ch.psi)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[e1] {i:3d} {seg.group:<12} {seg.name}", flush=True)
        finally:
            hold(ch, 2.0, idle, period)
            ch.close()
    print("[e1] done", flush=True)


if __name__ == "__main__":
    main()
