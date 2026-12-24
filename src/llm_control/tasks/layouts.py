"""Seeded random layouts (the initial-state distribution) for the benchmark tasks.

The robot always starts at the origin facing +x (the reset pose); objects vary.

obstacle_button:
  button front 2.4-3.2 m away at bearing +-0.6 rad, facing back towards the start
  within +-0.5 rad; a wall across the straight start->standoff line at 40-60 % of its
  length, offset +-0.25 m sideways, long axis perpendicular to the line +-0.3 rad.
  Rejection constraints: wall footprint >= 0.7 m from the start and from the standoff
  point (0.35 m in front of the button), and >= 0.4 m from the panel.

  python3 layouts.py obstacle_button 10    # print layouts for seeds 0..9
"""
import json, math, sys

import numpy as np

from tasks import scene as sc


def _box_dist(p, center, yaw, hx, hy):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = p[0] - center[0], p[1] - center[1]
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return math.hypot(max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0))


def _box_corners(center, yaw, hx, hy):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(center[0] + c * a - s * b, center[1] + s * a + c * b)
            for a, b in ((hx, hy), (hx, -hy), (-hx, hy), (-hx, -hy))]


def obstacle_button(seed):
    rng = np.random.default_rng(seed)
    for attempt in range(1000):
        d = rng.uniform(2.4, 3.2); b = rng.uniform(-0.6, 0.6); phi = rng.uniform(-0.5, 0.5)
        B = (d * math.cos(b), d * math.sin(b))                   # button front
        theta = b + phi                                          # station yaw (button faces -x local)
        S = (B[0] + 0.06 * math.cos(theta), B[1] + 0.06 * math.sin(theta))
        n = (-math.cos(theta), -math.sin(theta))
        stand = (B[0] + 0.35 * n[0], B[1] + 0.35 * n[1])
        line = math.atan2(stand[1], stand[0]); L = math.hypot(*stand)
        f = rng.uniform(0.4, 0.6); eps = rng.uniform(-0.25, 0.25)
        W = (f * L * math.cos(line) - eps * math.sin(line), f * L * math.sin(line) + eps * math.cos(line))
        wyaw = line + rng.uniform(-0.3, 0.3)
        wh = sc.WALL_HALF
        panel_c = (S[0] + sc.STATION_HALF[0] * math.cos(theta), S[1] + sc.STATION_HALF[0] * math.sin(theta))
        ok = (_box_dist((0, 0), W, wyaw, wh[0], wh[1]) >= 0.7 and
              _box_dist(stand, W, wyaw, wh[0], wh[1]) >= 0.7 and
              min(_box_dist(p, panel_c, theta, sc.STATION_HALF[0], sc.STATION_HALF[1])
                  for p in _box_corners(W, wyaw, wh[0], wh[1])) >= 0.4)
        if ok:
            return dict(seed=seed, attempts=attempt + 1,
                        layout={"obj_wall": [round(W[0], 4), round(W[1], 4), round(wyaw, 4)],
                                "obj_station": [round(S[0], 4), round(S[1], 4), round(theta, 4)]},
                        button_front=[round(B[0], 3), round(B[1], 3)], standoff_hint=[round(stand[0], 3), round(stand[1], 3)])
    raise RuntimeError(f"no valid layout for seed {seed}")


def box_push(seed):
    """Box 1.0-1.6 m ahead (bearing +-0.5 rad); goal 1.0-1.5 m beyond it, direction within
    +-0.6 rad of the start->box line (so the push needs steering), >= 0.9 m from the start."""
    rng = np.random.default_rng(1000 + seed)
    for attempt in range(1000):
        d, b = rng.uniform(1.0, 1.6), rng.uniform(-0.5, 0.5)
        X = (d * math.cos(b), d * math.sin(b))
        g_dir, g_d = b + rng.uniform(-0.6, 0.6), rng.uniform(1.0, 1.5)
        G = (X[0] + g_d * math.cos(g_dir), X[1] + g_d * math.sin(g_dir))
        if math.hypot(*G) >= 0.9 + d * 0.5:
            return dict(seed=seed, attempts=attempt + 1,
                        layout={"obj_box": [round(X[0], 4), round(X[1], 4), round(rng.uniform(-0.4, 0.4), 4)],
                                "obj_goal": [round(G[0], 4), round(G[1], 4)]})
    raise RuntimeError(seed)


GATE_GAP = 0.55    # m, wide enough for a sideways pass without foot contact


def narrow_gate_button(seed):
    """A wall of two slabs across the way at 1.0-1.4 m (normal within +-0.4 rad of +x),
    leaving a GATE_GAP gap offset +-0.3 m; the button station 1.0-1.4 m beyond the gate,
    offset +-0.4 m, facing back towards the gap within +-0.4 rad."""
    rng = np.random.default_rng(2000 + seed)
    th = rng.uniform(-0.4, 0.4); g = rng.uniform(1.0, 1.4); off = rng.uniform(-0.3, 0.3)
    n, u = (math.cos(th), math.sin(th)), (-math.sin(th), math.cos(th))      # gate normal / line
    C = (g * n[0] + off * u[0], g * n[1] + off * u[1])                      # gap centre
    half = GATE_GAP / 2 + sc.GATE_HALF[1]
    A = (C[0] + half * u[0], C[1] + half * u[1]); B_ = (C[0] - half * u[0], C[1] - half * u[1])
    e, lat = rng.uniform(1.0, 1.4), rng.uniform(-0.4, 0.4)
    Bt = (C[0] + e * n[0] + lat * u[0], C[1] + e * n[1] + lat * u[1])        # button front
    theta = math.atan2(Bt[1] - C[1], Bt[0] - C[0]) + rng.uniform(-0.4, 0.4)  # station yaw
    S = (Bt[0] + 0.06 * math.cos(theta), Bt[1] + 0.06 * math.sin(theta))
    return dict(seed=seed, attempts=1, gate_center=[round(C[0], 4), round(C[1], 4)], gate_yaw=round(th, 4),
                layout={"obj_gate_a": [round(A[0], 4), round(A[1], 4), round(th, 4)],
                        "obj_gate_b": [round(B_[0], 4), round(B_[1], 4), round(th, 4)],
                        "obj_station": [round(S[0], 4), round(S[1], 4), round(theta, 4)]},
                button_front=[round(Bt[0], 3), round(Bt[1], 3)])


LOW_BUTTON_Z = 0.52


def low_shelf_button(seed):
    """Station 1.8-2.8 m away (bearing +-0.6 rad), facing the start within +-0.4 rad, button
    centre at LOW_BUTTON_Z (standing hand points reach down to ~0.63 m, a squat to ~0.42 m)."""
    rng = np.random.default_rng(3000 + seed)
    d, b, phi = rng.uniform(1.8, 2.8), rng.uniform(-0.6, 0.6), rng.uniform(-0.4, 0.4)
    B = (d * math.cos(b), d * math.sin(b)); theta = b + phi
    S = (B[0] + 0.06 * math.cos(theta), B[1] + 0.06 * math.sin(theta))
    return dict(seed=seed, attempts=1, button_front=[round(B[0], 3), round(B[1], 3)],
                layout={"obj_station": [round(S[0], 4), round(S[1], 4), round(theta, 4), LOW_BUTTON_Z]})


def push_then_press(seed):
    """box_push layout (own seed stream) plus a button station 1.1-1.5 m from the goal, off
    to one side of the push line (0.7-1.3 rad), facing the goal within +-0.4 rad; panel
    >= 0.9 m from the start and >= 0.7 m from the box's start->goal segment."""
    rng = np.random.default_rng(5000 + seed)
    for attempt in range(1000):
        d, b = rng.uniform(1.0, 1.6), rng.uniform(-0.5, 0.5)
        X = (d * math.cos(b), d * math.sin(b))
        g_dir, g_d = b + rng.uniform(-0.5, 0.5), rng.uniform(1.0, 1.4)
        G = (X[0] + g_d * math.cos(g_dir), X[1] + g_d * math.sin(g_dir))
        side = rng.choice([-1, 1]) * rng.uniform(0.7, 1.3)
        sd = rng.uniform(1.1, 1.5)
        Bt = (G[0] + sd * math.cos(g_dir + side), G[1] + sd * math.sin(g_dir + side))
        theta = math.atan2(Bt[1] - G[1], Bt[0] - G[0]) + rng.uniform(-0.4, 0.4)
        S = (Bt[0] + 0.06 * math.cos(theta), Bt[1] + 0.06 * math.sin(theta))
        seg = lambda P: min(math.dist(P, (X[0] + k / 20 * (G[0] - X[0]), X[1] + k / 20 * (G[1] - X[1]))) for k in range(21))
        if math.hypot(*S) >= 0.9 and seg(S) >= 0.7 and math.hypot(*G) >= 0.9 + d * 0.5:
            return dict(seed=seed, attempts=attempt + 1, button_front=[round(Bt[0], 3), round(Bt[1], 3)],
                        layout={"obj_box": [round(X[0], 4), round(X[1], 4), round(rng.uniform(-0.4, 0.4), 4)],
                                "obj_goal": [round(G[0], 4), round(G[1], 4)],
                                "obj_station": [round(S[0], 4), round(S[1], 4), round(theta, 4)]})
    raise RuntimeError(seed)


SAMPLERS = {"obstacle_button": obstacle_button, "box_push": box_push,
            "narrow_gate_button": narrow_gate_button, "low_shelf_button": low_shelf_button,
            "push_then_press": push_then_press}


if __name__ == "__main__":
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    task, n = sys.argv[1], int(sys.argv[2])
    for s in range(n):
        print(json.dumps(SAMPLERS[task](s)))
