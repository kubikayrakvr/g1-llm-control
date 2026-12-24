#!/usr/bin/env python3
"""Check of the AS3 memory: measure the interface-fact lessons' numbers from recorded
episodes (AS1, AS2 and the AS3 re-runs). Read-only, no simulation, no LLM calls.

  python3 as3_fact_check.py [--n 800] [--procs 2] [--json F]

Each claim is tested on plain situations cut out of the 50 Hz logs: a short walking pulse from a
standstill, a stop, a stand-to-squat transition, hands left to hang or held tucked, a straight or
diagonal reach. States with a hand or arm contact are left out of the hand measurements.
"""
import argparse, collections, gzip, json, math, multiprocessing as mp, os, pathlib, random, statistics as st, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import EXPERIMENTS as E
WALK, STILL = ("slow", "walk"), ("idle",)


def target(W, q):
    """Commanded xyz of hand q (0 left, 1 right) in the pelvis frame, or None. wrists = L xyz+wxyz, R xyz+wxyz."""
    return None if W is None else tuple(round(z, 3) for z in W[7 * q:7 * q + 3])


def episodes():
    fs = list(E.glob("as1_neon/*/rollout/episodes/*.json.gz")) + list(E.glob("as2_neon/*/*/rep*/episodes/*.json.gz")) \
        + list(E.glob("as2_neon/*/start_heldout/*/episodes/*.json.gz")) + list(E.glob("as3_memory/reeval/*/*/s*.json.gz"))
    return sorted(map(str, fs))


def scan(f):
    out = collections.defaultdict(list)
    try:
        d = json.load(gzip.open(f))
    except Exception:
        return {}
    S, C = d["log"]["states"], d["log"]["commands"]
    if len(S) < 100 or not C:
        return {}
    # command in force at every state (last one sent before the state's wall time)
    cmd, j = [], -1
    for s in S:
        while j + 1 < len(C) and C[j + 1]["wall"] <= s["wall"]:
            j += 1
        cmd.append(C[j] if j >= 0 else None)
    t = [s["sim_t"] for s in S]
    xy = [s["pos"][:2] for s in S]
    v = [math.hypot(*s["lin_vel"][:2]) for s in S]
    mode = [c["mode"].lower() if c else "none" for c in cmd]
    out["modes"] = list(set(mode))
    n = len(S)

    def ahead(i, side):                       # hand relative to the pelvis, horizontal, in the heading frame
        h, p, y = S[i]["hands"][side]["world"], S[i]["pos"], S[i]["yaw"]
        dx, dy = h[0] - p[0], h[1] - p[1]
        return dx * math.cos(y) + dy * math.sin(y), -dx * math.sin(y) + dy * math.cos(y)

    def touching(i):
        return any(("hand" in b or "wrist" in b or "elbow" in b or "shoulder" in b) for b, _, _ in S[i].get("contacts", []))

    # runs of constant mode
    runs, a = [], 0
    for i in range(1, n + 1):
        if i == n or mode[i] != mode[a]:
            runs.append((mode[a], a, i)); a = i
    for k, (m, a, b) in enumerate(runs):
        if m == "none":
            continue
        prev, nxt = runs[k - 1] if k and runs[k - 1][0] != "none" else None, runs[k + 1] if k + 1 < len(runs) else None
        dur = t[b - 1] - t[a]
        still_before = prev and prev[0] in STILL and t[a] - t[prev[1]] >= 0.5 and max(v[max(prev[1], a - 20):a] or [1]) < 0.06
        sp = [cmd[i]["speed"] for i in range(a, b)]
        if m == "slow" and still_before and 0.36 <= min(sp) and max(sp) <= 0.46:
            d0 = cmd[a]["move_dir"]
            if nxt and nxt[0] in STILL and t[nxt[2] - 1] - t[nxt[1]] >= 0.6:        # pulse then stop
                e = next((i for i in range(nxt[1], nxt[2]) if t[i] - t[b - 1] >= 1.0), nxt[2] - 1)
                out["pulse"].append((round(dur, 2), math.dist(xy[a], xy[e]), max(v[a:e + 1])))
            if dur >= 1.2 and all(abs(math.remainder(cmd[i]["move_dir"] - d0, 2 * math.pi)) < 0.35 for i in range(a, b)):
                w = next((t[i] - t[a] for i in range(a, b) if v[i] > 0.15), None)
                full = next((t[i] - t[a] for i in range(a, b) if v[i] > 0.32), None)
                out["start"].append((w, full))
        if m in STILL and prev and prev[0] in WALK and dur >= 1.2:                    # stop: how far it coasts
            e = next((i for i in range(a, b) if v[i] < 0.05), b - 1)
            free = not any(S[i].get("contacts") for i in range(a, e + 1))
            if free:
                out["coast"].append((round(st.mean(v[max(a - 10, 0):a + 1]), 3), math.dist(xy[a], xy[e]), t[e] - t[a]))
        if m == "squat" and prev and prev[0] in STILL and max(v[max(a - 15, 0):a] or [1]) < 0.08 and S[a]["pos"][2] > 0.75 and dur >= 1.5:
            e = next((i for i in range(a, b) if t[i] - t[a] >= 2.0), b - 1)
            y = S[a]["yaw"]
            if abs(math.remainder(S[e]["yaw"] - y, 2 * math.pi)) < 0.15 and not any(touching(i) for i in range(a, e, 5)):
                dx, dy = xy[e][0] - xy[a][0], xy[e][1] - xy[a][1]
                out["squat"].append((cmd[e]["height"], S[a]["pos"][2] - S[e]["pos"][2], dx * math.cos(y) + dy * math.sin(y),
                                     cmd[a]["wrists"] is None))
    # hands: a situation counts once it has held without a break for `hold` seconds
    begin = {}

    def held(key, true, now, hold):
        if not true:
            begin.pop(key, None); return False
        return now - begin.setdefault(key, now) >= hold

    for i in range(0, n, 5):
        c = cmd[i]
        if c is None or touching(i):
            begin.clear(); continue
        m, z = mode[i], S[i]["pos"][2]
        lowered, walking, still = m == "squat" and z < 0.70, m in WALK and v[i] > 0.2, m in STILL and v[i] < 0.06
        for q, side in enumerate(("left", "right")):
            g = target(c["wrists"], q)
            hx, hy = ahead(i, side)
            rec = (round(math.hypot(hx, hy), 3), round(hx, 3), round(S[i]["hands"][side]["pelvis"][0], 3))
            tuck = bool(g) and 0.10 <= g[0] <= 0.20 and 0.15 <= abs(g[1]) <= 0.26
            far = bool(g) and g[0] >= 0.395
            for key, true, hold in (("hang_walk", g is None and walking, 0), ("hang_squat", g is None and lowered, 0),
                                    ("tuck_walk", tuck and walking, 1.0), ("tuck_squat", tuck and lowered, 1.0),
                                    ("reach_straight", far and still and abs(g[1]) <= 0.08, 0.8),
                                    ("reach_diag", far and still and 0.24 <= abs(g[1]) <= 0.30, 0.8),
                                    ("reach_deep_squat", far and lowered and z < 0.61 and g[2] <= -0.12 and abs(g[1]) <= 0.16, 0.8)):
                if held((key, q), true, t[i], hold):
                    out[key].append(rec)
    # one hand goes from tucked (x <= 0.20) or hanging to x >= 0.35 while the robot stands: pelvis movement
    for q in (0, 1):
        near, hit = None, None
        for i in range(n):
            c = cmd[i]
            if c is None or mode[i] not in STILL or touching(i):
                near = hit = None; continue
            g = target(c["wrists"], q); x = -1 if g is None else g[0]
            if x <= 0.20:
                near, hit = i, None
            elif x >= 0.35 and near is not None and hit is None:
                hit = i
            if hit is not None and t[i] - t[hit] >= 1.0:
                if t[near] - t[max(near - 15, 0)] > 0.2 and max(v[max(near - 15, 0):near + 1]) < 0.05:
                    y = S[near]["yaw"]; dx, dy = xy[i][0] - xy[near][0], xy[i][1] - xy[near][1]
                    out["reach_recoil"].append(round(dx * math.cos(y) + dy * math.sin(y), 4))
                near = hit = None
    return {k: v for k, v in out.items()}


def pct(x, *q):
    x = sorted(x)
    return [x[min(len(x) - 1, int(p * len(x)))] for p in q]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800); ap.add_argument("--procs", type=int, default=2); ap.add_argument("--json")
    a = ap.parse_args()
    fs = episodes(); random.Random(0).shuffle(fs)
    fs = fs[:a.n]
    os.nice(19)
    D = collections.defaultdict(list)
    with mp.Pool(a.procs) as pool:
        for r in pool.imap_unordered(scan, fs, chunksize=8):
            for k, v in r.items():
                D[k] += v
    print(f"{len(fs)} episodes; modes seen: {sorted(set(D['modes']))}\n")
    print("PULSES of ~0.40 m/s from a standstill (then stop):\n| pulse s | n | median travel cm | moved > 3 cm | median top speed |\n|---|---|---|---|---|")
    for lo, hi in ((0, .15), (.15, .25), (.25, .35), (.35, .45), (.45, .55), (.55, .75), (.75, 1.0), (1.0, 1.4)):
        x = [p for p in D["pulse"] if lo <= p[0] < hi]
        if x:
            print(f"| {lo:.2f}-{hi:.2f} | {len(x)} | {100 * st.median(p[1] for p in x):.1f} | {100 * sum(p[1] > .03 for p in x) / len(x):.0f}% | {st.median(p[2] for p in x):.2f} |")
    x = [p for p in D["start"] if p[0]]
    if x:
        print("\nSTART of a sustained ~0.40 m/s walk, n=%d: seconds to 0.15 m/s 10/50/90%% = %s; to 0.32 m/s = %s" % (
            len(D["start"]), [round(q, 2) for q in pct([p[0] for p in x], .1, .5, .9)], [round(q, 2) for q in pct([p[1] for p in x if p[1]], .1, .5, .9)]))
    print("\nCOAST after a stop:\n| speed at stop | n | coast cm 10/50/90% | seconds, median |\n|---|---|---|---|")
    for lo, hi in ((.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .7), (.7, 1.2)):
        x = [p for p in D["coast"] if lo <= p[0] < hi]
        if len(x) >= 5:
            print(f"| {lo}-{hi} | {len(x)} | {' / '.join(f'{100 * q:.0f}' for q in pct([p[1] for p in x], .1, .5, .9))} | {st.median(p[2] for p in x):.2f} |")
    x = [(p[0], p[1]) for p in D["coast"] if p[0] >= .1]
    if len(x) > 10:
        mx, my = st.mean(p[0] for p in x), st.mean(p[1] for p in x)
        b = sum((p[0] - mx) * (p[1] - my) for p in x) / sum((p[0] - mx) ** 2 for p in x)
        print(f"best straight line, all speeds: coast = {my - b * mx:.2f} + {b:.2f} * speed (n={len(x)})")
    print("\nSTAND -> SQUAT, pelvis shift along the heading (minus = backward):\n| commanded height | hands | n | drop m | shift cm 10/50/90% | shift / drop |\n|---|---|---|---|---|---|")
    for lo, hi in ((.0, .585), (.585, .63), (.63, .68), (.68, .74)):
        for hang in (False, True):
            x = [p for p in D["squat"] if lo <= p[0] < hi and p[3] == hang]
            if len(x) >= 5:
                print(f"| {lo:.2f}-{hi:.2f} | {'hanging' if hang else 'commanded'} | {len(x)} | {st.median(p[1] for p in x):.2f} | "
                      f"{' / '.join(f'{100 * q:.0f}' for q in pct([p[2] for p in x], .1, .5, .9))} | {st.median(p[2] / p[1] for p in x if p[1] > .05):.2f} |")
    print("\nHANDS, horizontal distance from the pelvis and part ahead of it (cm, 5/50/95%):\n| situation | samples | distance | ahead (level) | x in the pelvis frame |\n|---|---|---|---|---|")
    for k, lab in (("hang_walk", "hanging, walking"), ("tuck_walk", "tucked, walking"), ("hang_squat", "hanging, in a squat"), ("tuck_squat", "tucked, in a squat"),
                   ("reach_straight", "x=0.40, |y|<=0.08, standing"), ("reach_diag", "x=0.40, |y| 0.24-0.30, standing"),
                   ("reach_deep_squat", "x=0.40, z<=-0.12, |y|<=0.16, pelvis < 0.61 m")):
        x = D[k]
        if x:
            f = lambda i: " / ".join(f"{100 * q:.0f}" for q in pct([p[i] for p in x], .05, .5, .95))
            print(f"| {lab} | {len(x)} | {f(0)} | {f(1)} | {f(2)} |")
    if D["reach_recoil"]:
        print("\nONE HAND REACHES OUT while standing still: pelvis moves %s cm along the heading (10/50/90%%), n=%d" % (
            " / ".join(f"{100 * q:.1f}" for q in pct(D["reach_recoil"], .1, .5, .9)), len(D["reach_recoil"])))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(D))


if __name__ == "__main__":
    main()
