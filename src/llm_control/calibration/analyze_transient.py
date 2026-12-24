#!/usr/bin/env python3
"""Transient vs steady state inside E1 segments.

  python3 analyze_transient.py RUN_DIR [RUN_DIR ...]

Direction segments: heading of the displacement over a sliding window (one stride,
WIN s) ending at time t after segment start, in the body frame at window start,
compared with the commanded direction. Wrist segments: hand-point error vs time.
Reports error per time bin, pooled across runs.
"""
import math, sys

import numpy as np

from analyze import load, window, wrap

WIN = 1.0           # s; ~one gait cycle (GAIT_PERIOD 0.9 s), averages out sway


def direction_curves(S, segs, ts):
    rows = []
    for s in segs:
        if s["group"] != "direction":
            continue
        cmd = s["cmd"]["dir"]
        errs, speeds = [], []
        for t in ts:
            m = window(S, s["t0"] + t - WIN, s["t0"] + t)
            i = np.flatnonzero(m)
            if len(i) < 5:
                errs.append(np.nan); speeds.append(np.nan); continue
            a, b = i[0], i[-1]
            d = np.array([S["px"][b] - S["px"][a], S["py"][b] - S["py"][a]])
            y = S["yaw"][a]
            xb = math.cos(y) * d[0] + math.sin(y) * d[1]
            yb = -math.sin(y) * d[0] + math.cos(y) * d[1]
            sp = np.hypot(xb, yb) / (S["sim_t"][b] - S["sim_t"][a])
            speeds.append(sp)
            errs.append(abs(math.degrees(wrap(math.atan2(yb, xb) - cmd))) if sp > 0.1 else np.nan)
        rows.append((math.degrees(cmd), errs, speeds))
    return rows


def wrist_curves(S, segs, ts, group):
    rows = []
    for s in segs:
        w = s["cmd"].get("wrists")
        if s["group"] != group or w is None:
            continue
        errs = []
        for t in ts:
            m = window(S, s["t0"] + t - 0.25, s["t0"] + t)
            if not m.any():
                errs.append(np.nan); continue
            el = np.linalg.norm(np.stack([S[f"lp_{a}"][m] for a in "xyz"], 1) - w[0:3], axis=1)
            er = np.linalg.norm(np.stack([S[f"rp_{a}"][m] for a in "xyz"], 1) - w[7:10], axis=1)
            errs.append(100 * (el.mean() + er.mean()) / 2)
        rows.append((s["name"], errs))
    return rows


def main():
    runs = [load(r) for r in sys.argv[1:]]
    zmq = [r for r in runs if r[0].name.startswith("zmq")]

    ts = np.round(np.arange(1.25, 3.01, 0.25), 2)
    print(f"## Direction error vs time in segment (ZMQ, {WIN:.1f} s displacement window, 3 s segments)\n")
    print("| cmd ° | " + " | ".join(f"t={t:.2f}" for t in ts) + " |")
    print("|---|" + "---|" * len(ts))
    pooled = []
    for run, S, segs in zmq:
        pooled += direction_curves(S, segs, ts)
    by_dir = {}
    for d, e, sp in pooled:
        by_dir.setdefault(d, []).append((e, sp))
    for d in sorted(by_dir):
        E = np.nanmean([e for e, _ in by_dir[d]], 0)
        V = np.nanmean([sp for _, sp in by_dir[d]], 0)
        print(f"| {d:.1f} | " + " | ".join(f"{e:.0f}° ({v:.2f})" for e, v in zip(E, V)) + " |")
    E_all = np.nanmean([e for d, e, _ in pooled], 0)
    print("| **mean** | " + " | ".join(f"**{e:.1f}°**" for e in E_all) + " |")
    print("\n(cell = mean |direction error| over both ZMQ runs, (speed m/s); NaN if speed < 0.1)")

    for group, dur in (("wrist_stand", 4.0), ("wrist_walk", 6.0)):
        tw = np.round(np.arange(0.5, dur + 0.01, 0.5), 2)
        print(f"\n## Wrist error (cm, mean of L and R) vs time in segment: {group}, all runs\n")
        print("| target | " + " | ".join(f"t={t:.1f}" for t in tw) + " |")
        print("|---|" + "---|" * len(tw))
        allc = {}
        for run, S, segs in runs:
            for name, e in wrist_curves(S, segs, tw, group):
                allc.setdefault(name, []).append(e)
        means = []
        for name, es in allc.items():
            e = np.nanmean(es, 0)
            means.append(e)
            print(f"| {name} | " + " | ".join(f"{v:.1f}" for v in e) + " |")
        print("| **mean** | " + " | ".join(f"**{v:.1f}**" for v in np.nanmean(means, 0)) + " |")


if __name__ == "__main__":
    main()
