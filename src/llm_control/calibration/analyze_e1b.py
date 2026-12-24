#!/usr/bin/env python3
"""E1b long holds: direction error per gait cycle, wrist error vs time.

  python3 analyze_e1b.py RUN_DIR

Direction: the 10 s hold is cut into consecutive gait cycles (GAIT s of sim time).
For each cycle, the displacement heading in the body frame at cycle start is compared
with the command. Cycles 1-2 are the transient; cycles >= 3 are taken as steady state.
"""
import math, sys

import numpy as np

from analyze import load, wrap

GAIT = 0.9          # s sim (GAIT_PERIOD in the WBC config)
STEADY_FROM = 3     # first cycle counted as steady state (1-based)


def cycles(S, s):
    m = (S["wall"] >= s["t0"]) & (S["wall"] <= s["t1"])
    i = np.flatnonzero(m)
    st = S["sim_t"][i]
    out, k = [], 0
    while st[0] + (k + 1) * GAIT <= st[-1]:
        a = i[np.searchsorted(st, st[0] + k * GAIT)]
        b = i[np.searchsorted(st, st[0] + (k + 1) * GAIT) - 1]
        d = np.array([S["px"][b] - S["px"][a], S["py"][b] - S["py"][a]])
        y = S["yaw"][a]
        xb = math.cos(y) * d[0] + math.sin(y) * d[1]
        yb = -math.sin(y) * d[0] + math.cos(y) * d[1]
        sp = math.hypot(xb, yb) / (S["sim_t"][b] - S["sim_t"][a])
        err = math.degrees(wrap(math.atan2(yb, xb) - s["cmd"]["dir"]))
        out.append((err, sp, math.degrees(wrap(S["yaw"][b] - S["yaw"][a]))))
        k += 1
    return out


def main():
    run, S, segs = load(sys.argv[1])
    print(f"## E1b `{run.name}`: direction held 10 s at 0.5 m/s, per gait cycle ({GAIT} s sim)\n")
    print("| cmd ° | cycle 1 | cycle 2 | cycle 3 | steady mean err ° (cycles ≥3) | steady |err| ° | std ° | steady speed m/s | yaw drift °/cycle |")
    print("|---|---|---|---|---|---|---|---|---|")
    ss_abs, tr_abs = [], []
    for s in segs:
        if s["group"] != "hold_direction":
            continue
        c = cycles(S, s)
        e = np.array([x[0] for x in c]); v = np.array([x[1] for x in c]); yd = np.array([x[2] for x in c])
        st = slice(STEADY_FROM - 1, None)
        ss_abs.append(np.abs(e[st]).mean()); tr_abs.append(np.abs(e[:2]).mean())
        cell = lambda j: f"{e[j]:+.0f}° ({v[j]:.2f})" if j < len(e) else "–"
        print(f"| {math.degrees(s['cmd']['dir']):.1f} | {cell(0)} | {cell(1)} | {cell(2)} | "
              f"{e[st].mean():+.1f} | {np.abs(e[st]).mean():.1f} | {e[st].std():.1f} | "
              f"{v[st].mean():.2f} | {yd[st].mean():+.1f} |")
    print(f"\nMean |error|: transient (cycles 1-2) {np.mean(tr_abs):.1f}°, "
          f"steady state (cycles ≥{STEADY_FROM}) {np.mean(ss_abs):.1f}°.")

    print("\n## Wrist targets held 8 s (cm, mean of L/R)\n")
    tw = [0.5, 1, 2, 3, 4, 6, 8]
    print("| target | " + " | ".join(f"t={t}" for t in tw) + " | steady (t≥2) std cm |")
    print("|---|" + "---|" * len(tw) + "---|")
    for s in segs:
        if s["group"] != "hold_wrist":
            continue
        w = s["cmd"]["wrists"]
        def err(t0, t1):
            m = (S["wall"] >= s["t0"] + t0) & (S["wall"] <= s["t0"] + t1)
            el = np.linalg.norm(np.stack([S[f"lp_{a}"][m] for a in "xyz"], 1) - w[0:3], axis=1)
            er = np.linalg.norm(np.stack([S[f"rp_{a}"][m] for a in "xyz"], 1) - w[7:10], axis=1)
            return 100 * (el + er) / 2
        row = [err(t - 0.25, t).mean() for t in tw]
        print(f"| {s['name']} | " + " | ".join(f"{x:.1f}" for x in row) + f" | {err(2, 8).std():.2f} |")


if __name__ == "__main__":
    main()
