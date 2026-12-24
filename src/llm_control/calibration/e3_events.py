#!/usr/bin/env python3
"""E3: validate the physical-event extractor on scripted successes and failures.

Run through robot_api/run_with_sim.sh with the benchmark scene:
  SCENE=benchmark bash src/llm_control/robot_api/run_with_sim.sh OUT_DIR \
       src/llm_control/calibration/e3_events.py --reps 3

Each case is a scripted behaviour with labels: event types that must appear, types
that must not, and the allowed outcomes. Per episode: OUT/episodes/<rep>_<case>.json.gz (log + extraction).
"""
import argparse, gzip, json, math, os, pathlib, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tasks import specs
from analysis.events import extract
from e2_waypoint_reach import goto

LOOP = 0.05
RIGHT_PARK = [0.15, -0.22, -0.10]    # clear of the panel


def sim_elapsed(api, t0):
    return api.get_state()["sim_t"] - t0


def hold_until(api, t0, sim_s, stop_on_fall=True):
    wall_end = time.time() + sim_s / 0.6 + 5.0        # cap: RTF is ~0.8
    while sim_elapsed(api, t0) < sim_s and time.time() < wall_end:
        if stop_on_fall and api.get_state()["fallen"]:
            time.sleep(1.5); return
        time.sleep(LOOP)


# --- scripted behaviours ------------------------------------------------------------------
def press_button(api, timeout=25.0):
    """Closed loop on the button state: advance the left hand along the button normal
    until it reports pressed, correcting the lateral error of the measured hand point."""
    st = api.get_state()
    b = st["objects"]["button"]
    front, n = b["pos"], b["normal"]
    depth_in, t_end = 0.0, time.time() + timeout
    lat = [0.0, 0.0, 0.0]
    while time.time() < t_end:
        tgt = [front[i] - n[i] * depth_in + lat[i] for i in range(3)]
        api.set_wrist_targets(api.world_to_pelvis(tgt), RIGHT_PARK)
        t_step = time.time() + 1.2
        while time.time() < t_step:
            if api.get_state()["objects"]["button"]["pressed"]:
                time.sleep(0.6); return True
            time.sleep(LOOP)
        # lateral offset from the hand's error to the button centre, recomputed each
        # step (accumulating it winds up once the hand is blocked)
        st = api.get_state()
        e = [front[i] - st["hands"]["left"]["world"][i] for i in range(3)]
        along = sum(e[i] * n[i] for i in range(3))
        lat = [max(-0.03, min(0.03, e[i] - along * n[i])) for i in range(3)]
        depth_in = min(0.08, depth_in + 0.015)
    return False


def case_success_press(api, t0):
    btn = api.get_state()["objects"]["button"]["pos"]
    standoff = (btn[0] - 0.30, btn[1] - 0.18)
    # approach the standoff from -x (cutting the corner hits the panel)
    for wp in [(0.6, -0.6), (1.75, -0.6), (1.75, standoff[1])]:
        if goto(api, wp)["fell"]:
            return
    api.turn_to(0.0)                 # face the panel first (turning close to it hits it)
    for _ in range(3):               # re-place until the button is comfortably reachable
        if goto(api, standoff, final_heading=0.0)["fell"]:
            return
        p = api.world_to_pelvis(btn)
        if 0.22 <= p[0] <= 0.36 and 0.05 <= p[1] <= 0.30:
            break
    press_button(api)
    api.release_wrists(); time.sleep(1.5)


def case_wall_collision(api, t0):
    """Open loop straight at the standoff, ignoring the wall in between."""
    btn = api.get_state()["objects"]["button"]["pos"]
    gx, gy = btn[0] - 0.30, btn[1] - 0.18
    api.set_heading(math.atan2(gy, gx))
    wall_end = time.time() + 20.0
    while sim_elapsed(api, t0) < 9.0 and time.time() < wall_end:
        st = api.get_state()
        if st["fallen"]:
            break
        api.set_base_velocity(gx - st["pos"][0], gy - st["pos"][1])   # clamps to >= 0.4 m/s
        time.sleep(LOOP)
    api.stop(); hold_until(api, t0, 12.0)


def case_unreachable(api, t0):
    """Reach for the button from the start pose (about 2.9 m away) until the time limit."""
    btn = api.get_state()["objects"]["button"]["pos"]
    wall_end = time.time() + 25.0
    while sim_elapsed(api, t0) < 12.5 and time.time() < wall_end:
        api.set_wrist_targets(api.world_to_pelvis(btn), RIGHT_PARK)
        time.sleep(0.5)


def case_push_fall(api, t0):
    hold_until(api, t0, 2.0)
    api._inject_push([0.0, 600.0, 0.0], duration=0.25)               # lateral shove
    hold_until(api, t0, 7.0, stop_on_fall=False)


def case_kneel_ok(api, t0):
    hold_until(api, t0, 1.0)
    api.set_posture("kneel"); hold_until(api, t0, 7.0)
    api.set_posture("stand"); hold_until(api, t0, 11.0)


def case_open_loop_motion(api, t0):
    api.set_base_velocity(0.8, 0.0); hold_until(api, t0, 4.0)
    api.stop(); hold_until(api, t0, 7.0)
    api.set_heading(math.radians(120)); hold_until(api, t0, 13.0)    # no turn_to on purpose


def case_box_push(api, t0):
    """Hands forward at box-face height; push along the goal line, closed loop on the box.
    Phase 1 pushes until 0.30 m remain (a stop coasts ~0.35 m); phase 2 nudges in 0.4 s bursts until within 0.07 m."""
    goal = api.get_state()["objects"]["goal"]["pos"]
    api.set_wrist_targets([0.35, 0.18, -0.15], [0.35, -0.18, -0.15])
    time.sleep(1.0)

    def drive(until_m, t_max):
        t_end = time.time() + t_max
        while time.time() < t_end:
            st = api.get_state()
            if st["fallen"]:
                return "fell"
            box = st["objects"]["box"]["pos"]
            e = (goal[0] - box[0], goal[1] - box[1]); dist = math.hypot(*e)
            if dist < until_m:
                return "done"
            u = (e[0] / dist, e[1] / dist)
            want = (box[0] - 0.45 * u[0], box[1] - 0.45 * u[1])
            lat = (want[0] - st["pos"][0]) * -u[1] + (want[1] - st["pos"][1]) * u[0]
            api.set_heading(math.atan2(u[1], u[0]))
            api.set_base_velocity(0.45 * u[0] - 1.5 * lat * u[1], 0.45 * u[1] + 1.5 * lat * u[0])
            time.sleep(LOOP)
        return "timeout"

    if drive(0.30, 40.0) != "done":
        api.stop(); time.sleep(2.0); return
    api.stop(); api.wait_settled(timeout=5.0)
    for _ in range(6):
        if drive(0.07, 0.4) != "timeout":
            break
        api.stop(); api.wait_settled(timeout=4.0)
        st = api.get_state()
        if math.dist(st["objects"]["box"]["pos"][:2], goal) < 0.07:
            break
    api.stop(); time.sleep(2.5)                     # success needs 1 s on the goal
    api.release_wrists(); time.sleep(1.0)


B = specs.get("obstacle_button")
CASES = [
    # name, spec, behaviour, labels
    ("success_press", B, case_success_press,
     dict(must=["button_pressed"], must_not=["unwanted_contact", "fall", "balance_loss", "timeout"],
          outcome=["success"])),
    ("wall_collision", B, case_wall_collision,
     dict(must=["unwanted_contact:wall"], must_not=["button_pressed"],
          outcome=["incomplete", "fall"])),
    ("unreachable", specs.get("obstacle_button", time_limit=12.0), case_unreachable,
     dict(must=["workspace_clamp", "target_not_reached", "timeout"],
          must_not=["button_pressed", "fall", "unwanted_contact"], outcome=["timeout"])),
    ("push_fall", specs.get("obstacle_button", layout={"obj_wall": [-20, 0, 0], "obj_station": [-20, 4, 0]}),
     case_push_fall, dict(must=["fall", "balance_loss"], must_not=[], outcome=["fall"])),
    ("success_press_after_fall", B, case_success_press,
     dict(must=["button_pressed"], must_not=["unwanted_contact", "fall", "balance_loss", "timeout"],
          outcome=["success"])),
    ("kneel_ok", specs.get("obstacle_button", layout={"obj_wall": [-20, 0, 0], "obj_station": [-20, 4, 0]}),
     case_kneel_ok, dict(must=["posture"], must_not=["unwanted_contact", "fall", "balance_loss"],
                         outcome=["incomplete"])),
    ("open_loop_motion", specs.get("obstacle_button", layout={"obj_wall": [-20, 0, 0], "obj_station": [-20, 4, 0]}),
     case_open_loop_motion, dict(must=["stop_coast", "heading_residual"],
                                 must_not=["unwanted_contact", "fall"], outcome=["incomplete"])),
    ("box_push", specs.get("box_push"), case_box_push,
     dict(must=["task_contact:box"], must_not=["unwanted_contact", "fall"],
          outcome=["success", "incomplete"])),
]


def check(result, labels):
    have = set()
    for e in result["events"]:
        have.add(e["type"])
        if "object" in e:
            have.add(f"{e['type']}:{e['object']}")
    missing = [m for m in labels["must"] if m not in have]
    unexpected = [m for m in labels["must_not"] if m in have]
    ok_outcome = result["outcome"]["result"] in labels["outcome"]
    return dict(pass_=not missing and not unexpected and ok_outcome,
                missing=missing, unexpected=unexpected, outcome_ok=ok_outcome)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out = pathlib.Path(os.environ.get("RUN_OUT", ".")); (out / "episodes").mkdir(parents=True, exist_ok=True)
    from robot_api import RobotAPI              # lazy: score_e3.py imports check() without zmq
    api = RobotAPI()
    rows = []
    try:
        print("[e3] start:", api.start(), flush=True)
        for rep in range(a.reps):
            for name, spec, fn, labels in CASES:
                if a.only and name not in a.only:
                    continue
                info = api.reset(layout=spec["layout"])
                t0 = api.get_state()["sim_t"]
                fn(api, t0)
                log = api.episode_log(spec=spec, case=name, rep=rep)
                res = extract(log, spec)
                chk = check(res, labels)
                row = dict(rep=rep, case=name, reset_s=round(info["reset_s"], 2),
                           reset_settled=info["settled"], **chk,
                           outcome=res["outcome"], types=sorted({e["type"] for e in res["events"]}),
                           metrics={k: v for k, v in res["metrics"].items() if k != "turns"})
                rows.append(row)
                with gzip.open(out / "episodes" / f"{rep}_{name}.json.gz", "wt") as f:
                    json.dump(dict(log=log, result=res, labels=labels, check=row), f)
                (out / "e3_results.json").write_text(json.dumps(rows, indent=1))
                print(f"[e3] rep{rep} {name:26s} pass={chk['pass_']} outcome={res['outcome']['result']} "
                      f"missing={chk['missing']} unexpected={chk['unexpected']} reset={info['reset_s']:.1f}s "
                      f"settled={info['settled']}", flush=True)
                print("      " + res["summary"][:400], flush=True)
    finally:
        api.close()


if __name__ == "__main__":
    main()
