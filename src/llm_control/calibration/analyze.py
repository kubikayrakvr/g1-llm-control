#!/usr/bin/env python3
"""Analyse E1 sessions: commanded (segments.jsonl) vs achieved (sim.csv).

  python3 analyze.py RUN_DIR [RUN_DIR ...] > report.md

Needs only numpy. Each RUN_DIR holds segments.jsonl and sim.csv from run_session.sh;
its basename (e.g. zmq_r1) labels the run. Prints a markdown report and writes
RUN_DIR/metrics.json.
"""
import csv, json, math, pathlib, sys
from collections import defaultdict

import numpy as np

STEADY = {"speed": 3.0, "direction": 1.5, "height": 2.0, "wrist_stand": 1.5,
          "wrist_walk": 4.0, "natural": 3.0}
TILT_FALL, Z_FALL = 45.0, 0.35


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load(run):
    run = pathlib.Path(run)
    with open(run / "sim.csv") as f:
        rows = list(csv.DictReader(f))
    num = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "floor_bodies"}
    num["floor_bodies"] = np.array([r["floor_bodies"] for r in rows], dtype=object)
    segs = [json.loads(l) for l in open(run / "segments.jsonl")]
    return run, num, segs


def window(S, t0, t1):
    return (S["wall"] >= t0) & (S["wall"] <= t1)


def planar_disp(S, m):
    i = np.flatnonzero(m)
    if len(i) < 2:
        return None
    a, b = i[0], i[-1]
    dt = S["sim_t"][b] - S["sim_t"][a]          # physical (sim) time
    dtw = S["wall"][b] - S["wall"][a]           # what code on the wall clock sees
    d = np.array([S["px"][b] - S["px"][a], S["py"][b] - S["py"][a]])
    return d, dt, dtw, S["yaw"][a]


def quat_err_deg(q, qt):
    dots = np.abs(q @ np.asarray(qt))
    return np.degrees(2 * np.arccos(np.clip(dots, -1, 1)))


def seg_metrics(S, seg):
    g, c = seg["group"], seg["cmd"]
    t0, t1 = seg["t0"], seg["t1"]
    full = window(S, t0, t1)
    if not full.any():
        return None
    st = window(S, t1 - STEADY.get(g, t1 - t0), t1)
    out = dict(i=seg["i"], name=seg["name"], group=g,
               fall=bool(((S["tilt_deg"][full] > TILT_FALL) |
                          ((S["pz"][full] < Z_FALL) & (g != "height"))).any()
                         or S["fall_reset"][full].any()),
               floor=sorted({b for s in S["floor_bodies"][full] if s for b in s.split("|")}),
               self_contacts=int(S["self_contacts"][full].max()))

    if g in ("speed", "direction", "wrist_walk"):
        d, dt, dtw, yaw0 = planar_disp(S, st)
        v = np.linalg.norm(d) / dt
        dir_body = math.atan2(*(np.array([[-math.sin(yaw0), math.cos(yaw0)],
                                          [math.cos(yaw0), math.sin(yaw0)]]) @ d))
        out.update(cmd_speed=c["speed"], speed=v, speed_wall=np.linalg.norm(d) / dtw, cmd_dir=math.degrees(c["dir"]),
                   dir=math.degrees(dir_body),
                   dir_err=math.degrees(wrap(dir_body - c["dir"])),
                   yaw_drift=math.degrees(wrap(S["yaw"][st][-1] - S["yaw"][st][0])))
    if g in ("stop",):
        i = np.flatnonzero(full)
        sp = np.hypot(S["vx"][i], S["vy"][i])
        moving = np.flatnonzero(sp > 0.05)
        out.update(stop_dist=float(np.hypot(S["px"][i[-1]] - S["px"][i[0]],
                                            S["py"][i[-1]] - S["py"][i[0]])),
                   stop_time=float(S["sim_t"][i[moving[-1]]] - S["sim_t"][i[0]]) if len(moving) else 0.0)
    if g == "turn":
        m = window(S, t0 + 1.0, t1)
        t, y = S["sim_t"][m], np.unwrap(S["yaw"][m])
        rate = np.polyfit(t - t[0], y, 1)[0]
        rate_w = np.polyfit(S["wall"][m] - S["wall"][m][0], y, 1)[0]
        out.update(cmd_wz=c["wz"], wz=float(rate), ratio=float(rate / c["wz"]),
                   wz_wall=float(rate_w), ratio_wall=float(rate_w / c["wz"]))
    if g == "turn_settle":
        out.update(yaw_end=float(S["yaw"][full][-1]))
    if g == "height":
        out.update(cmd_mode=c["mode"], cmd_height=c["height"], pz=float(S["pz"][st].mean()),
                   tilt=float(S["tilt_deg"][st].mean()))
    if g in ("wrist_stand", "wrist_walk", "natural", "repeat0") and c.get("wrists") is not None \
            or g == "natural":
        lp = np.stack([S[f"lp_{a}"][st] for a in "xyz"], 1)
        rp = np.stack([S[f"rp_{a}"][st] for a in "xyz"], 1)
        lq = np.stack([S[f"lq_{a}"][st] for a in "wxyz"], 1)
        rq = np.stack([S[f"rq_{a}"][st] for a in "wxyz"], 1)
        out.update(lp=lp.mean(0).tolist(), rp=rp.mean(0).tolist(),
                   lq=lq.mean(0).tolist(), rq=rq.mean(0).tolist())
        w = c.get("wrists")
        if w is not None:
            el, er = lp - w[0:3], rp - w[7:10]
            out.update(target_l=w[0:3], target_r=w[7:10],
                       err_l=float(np.linalg.norm(el, axis=1).mean()),
                       err_r=float(np.linalg.norm(er, axis=1).mean()),
                       bias_l=el.mean(0).tolist(), bias_r=er.mean(0).tolist(),
                       rot_err_l=float(quat_err_deg(lq, w[3:7]).mean()),
                       rot_err_r=float(quat_err_deg(rq, w[10:14]).mean()))
    return out


def turn_totals(M, segs):
    """Yaw change over turn + settle vs commanded wz * duration."""
    res = []
    for s in segs:
        if s["group"] != "turn":
            continue
        nxt = by_i.get(s["i"] + 1)
        res.append((s, nxt))
    return res


def repeat_spread(S, segs):
    """Trajectories of the 3 repeat blocks in each block's start frame."""
    blocks = defaultdict(list)
    for s in segs:
        if s["group"].startswith("repeat"):
            blocks[s["group"]].append(s)
    trajs = []
    for g in sorted(blocks):
        b = blocks[g]
        t0, t1 = b[0]["t0"], b[-1]["t1"]
        m = window(S, t0, t1)
        i = np.flatnonzero(m)
        if len(i) < 2:
            continue
        x0, y0, yaw0 = S["px"][i[0]], S["py"][i[0]], S["yaw"][i[0]]
        c, s_ = math.cos(-yaw0), math.sin(-yaw0)
        tt = S["wall"][i] - t0
        dx, dy = S["px"][i] - x0, S["py"][i] - y0
        xl, yl = c * dx - s_ * dy, s_ * dx + c * dy
        yl_yaw = np.unwrap(S["yaw"][i]) - yaw0
        grid = np.arange(0, min(tt[-1], t1 - t0), 0.5)
        trajs.append(np.stack([np.interp(grid, tt, xl), np.interp(grid, tt, yl),
                               np.interp(grid, tt, yl_yaw)], 1))
    if len(trajs) < 2:
        return None
    n = min(len(t) for t in trajs)
    T = np.stack([t[:n] for t in trajs])                     # blocks x time x 3
    final = T[:, -1, :]
    pair = max(np.linalg.norm(final[a, :2] - final[b, :2])
               for a in range(len(T)) for b in range(a + 1, len(T)))
    dev = np.linalg.norm(T[:, :, :2] - T[:, :, :2].mean(0), axis=2)
    return dict(n=len(T), final=final.tolist(), final_pair_max=float(pair),
                final_yaw_spread_deg=float(np.degrees(np.ptp(final[:, 2]))),
                mean_dev=float(dev.mean()), max_dev=float(dev.max()))


def fmt(v, p=2):
    return "–" if v is None else f"{v:.{p}f}"


def report(run, S, segs):
    M = [m for m in (seg_metrics(S, s) for s in segs) if m]
    name = run.name
    P = print
    P(f"\n## Run `{name}`\n")
    dur = S["wall"][-1] - S["wall"][0]
    k = 250                                      # 5 s windows; skip windows spanning a reset
    r = [(S["sim_t"][i + k] - S["sim_t"][i]) / (S["wall"][i + k] - S["wall"][i])
         for i in range(0, len(S["wall"]) - k, k)]
    rtf = float(np.median([x for x in r if x > 0]))
    P(f"- sim log: {len(S['wall'])} rows, {dur:.0f} s wall, real-time factor {rtf:.2f} (median of 5 s windows). Speeds and rates below are per **sim** second.")
    P(f"- built-in fall resets: {int(S['fall_reset'].sum())}; segments flagged as fall "
      f"(tilt>{TILT_FALL}° or pz<{Z_FALL} m outside height tests): "
      f"{[m['name'] for m in M if m['fall']] or 'none'}")
    nf = [(m['name'], m['floor']) for m in M if m['floor']]
    P(f"- non-foot floor contact: {nf or 'none'}")

    P("\n### Speed (forward, last 3 s)\n\n| segment | cmd m/s | achieved m/sim-s | per wall-s | dir err ° | yaw drift ° |\n|---|---|---|---|---|---|")
    for m in M:
        if m["group"] == "speed":
            P(f"| {m['name']} | {fmt(m['cmd_speed'])} | {fmt(m['speed'])} | {fmt(m['speed_wall'])} | {fmt(m['dir_err'],1)} | {fmt(m['yaw_drift'],1)} |")
    P("\n### Stopping\n\n| after | distance m | time to <0.05 m/s s |\n|---|---|---|")
    for m in M:
        if m["group"] == "stop":
            P(f"| {m['name'].replace('stop_after_','')} | {fmt(m['stop_dist'])} | {fmt(m['stop_time'],1)} |")
    P("\n### Direction (0.4 m/s, last 1.5 s, body frame)\n\n| cmd ° | achieved ° | err ° | speed m/s | yaw drift ° |\n|---|---|---|---|---|")
    D = [m for m in M if m["group"] == "direction"]
    for m in D:
        P(f"| {m['cmd_dir']:.1f} | {m['dir']:.1f} | {m['dir_err']:.1f} | {m['speed']:.2f} | {m['yaw_drift']:.1f} |")
    if D:
        e = np.abs([m["dir_err"] for m in D])
        P(f"\nMean |dir err| {e.mean():.1f}°, max {e.max():.1f}°.")
    P("\n### Turn in place (rate fit from t0+1 s)\n\n| cmd wz | achieved wz /sim-s | ratio | ratio per wall-s | yaw change incl. settle ° | cmd wz·4 s ° |\n|---|---|---|---|---|---|")
    for m in M:
        if m["group"] == "turn":
            seg = next(x for x in segs if x["i"] == m["i"])
            nxt = next((x for x in segs if x["i"] == m["i"] + 1), None)
            span = window(S, seg["t0"] - 0.1, nxt["t1"] if nxt else seg["t1"])
            y = np.unwrap(S["yaw"][span])
            total = math.degrees(y[-1] - y[0]) if len(y) > 1 else None
            P(f"| {m['cmd_wz']:+.1f} | {m['wz']:+.2f} | {m['ratio']:.2f} | {m['ratio_wall']:.2f} | {fmt(total,0)} | {math.degrees(m['cmd_wz']*4):.0f} |")
    P("\n### Height (last 2 s)\n\n| cmd | cmd height m | pelvis z m | tilt ° |\n|---|---|---|---|")
    for m in M:
        if m["group"] == "height":
            P(f"| {m['cmd_mode']} | {m['cmd_height']:.2f} | {m['pz']:.3f} | {m['tilt']:.1f} |")
    for g, title in (("wrist_stand", "Wrist targets, standing (last 1.5 s)"),
                     ("wrist_walk", "Wrist targets, walking 0.4 m/s (last 4 s)")):
        W = [m for m in M if m["group"] == g and "err_l" in m]
        if not W:
            continue
        P(f"\n### {title}\n\n| segment | target L (x,y,z) | achieved L | err L cm | err R cm | rot err L/R ° |"
          + (" speed m/s |" if g == "wrist_walk" else "") + "\n|---|---|---|---|---|---|" + ("---|" if g == "wrist_walk" else ""))
        for m in W:
            tl = ",".join(f"{v:.2f}" for v in m["target_l"])
            al = ",".join(f"{v:.2f}" for v in m["lp"])
            extra = f" {m['speed']:.2f} |" if g == "wrist_walk" else ""
            P(f"| {m['name']} | {tl} | {al} | {100*m['err_l']:.1f} | {100*m['err_r']:.1f} | "
              f"{m['rot_err_l']:.0f}/{m['rot_err_r']:.0f} |{extra}")
        P(f"\nMean position error: {100*np.mean([m['err_l'] for m in W] + [m['err_r'] for m in W]):.1f} cm.")
    nat = [m for m in M if m["group"] == "natural"]
    if nat:
        m = nat[0]
        P(f"\nNatural hand points with no wrist command (pelvis frame): "
          f"L {np.round(m['lp'],3).tolist()} R {np.round(m['rp'],3).tolist()}, "
          f"L quat {np.round(m['lq'],2).tolist()}")
    R = repeat_spread(S, segs)
    if R:
        P(f"\n### Repeatability ({R['n']} × 30 s block, block-start frame)\n")
        P(f"- final position (x, y, yaw rad) per block: {np.round(R['final'],3).tolist()}")
        P(f"- max pairwise final position distance: {100*R['final_pair_max']:.1f} cm; "
          f"final yaw spread {R['final_yaw_spread_deg']:.1f}°")
        P(f"- deviation from mean trajectory: mean {100*R['mean_dev']:.1f} cm, max {100*R['max_dev']:.1f} cm")
    (run / "metrics.json").write_text(json.dumps(dict(segments=M, repeat=R, rtf=rtf), indent=1))
    return M, R


def summary(results):
    """One row per run with the headline numbers."""
    P = print
    P("\n## Summary across runs\n")
    P("| run | slow-walk speed err (0.4-0.8) | speed range m/s | mean dir err ° | turn ratio /wall-s "
      "| squat/kneel z range m | wrist err stand / walk cm | repeat spread cm | falls (non-teardown) |")
    P("|---|---|---|---|---|---|---|---|---|")
    for name, M, R, S in results:
        g = lambda k: [m for m in M if m["group"] == k]
        sp = [m for m in g("speed") if m["name"].startswith("slow") and m["cmd_speed"] >= 0.4]
        spe = np.mean([abs(m["speed"] - m["cmd_speed"]) / m["cmd_speed"] for m in sp]) if sp else None
        allsp = [m["speed"] for m in g("speed")]
        de = np.mean([abs(m["dir_err"]) for m in g("direction")]) if g("direction") else None
        tr = [m["ratio_wall"] for m in g("turn")]
        hz = [m["pz"] for m in g("height")]
        ws = [e for m in g("wrist_stand") if "err_l" in m for e in (m["err_l"], m["err_r"])]
        ww = [e for m in g("wrist_walk") if "err_l" in m for e in (m["err_l"], m["err_r"])]
        falls = [m["name"] for m in M if m["fall"]]
        P(f"| {name} | {fmt(100*spe if spe is not None else None,0)} % | "
          f"{min(allsp):.2f}–{max(allsp):.2f} | {fmt(de,1)} | "
          f"{min(tr):.2f}–{max(tr):.2f} | {min(hz):.2f}–{max(hz):.2f} | "
          f"{100*np.mean(ws):.1f} / {100*np.mean(ww):.1f} | "
          f"{fmt(100*R['final_pair_max'] if R else None,1)} | {len(falls)} |")


def main():
    print("# E1 action-space characterisation: results")
    results = []
    for r in sys.argv[1:]:
        run, S, segs = load(r)
        M, R = report(run, S, segs)
        results.append((run.name, M, R, S))
    summary(results)


if __name__ == "__main__":
    main()
