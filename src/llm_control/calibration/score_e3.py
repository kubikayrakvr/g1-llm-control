#!/usr/bin/env python3
"""Score E3: per-case pass rate, per-label detection / false positives, reset health.

  python3 score_e3.py RUN_DIR > RUN_DIR/score.md
"""
import collections, gzip, json, os, pathlib, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from analysis.events import extract
from e3_events import check

run = pathlib.Path(sys.argv[1])
# re-extract every episode with the current extractor (deterministic from the log)
rows, EP = [], {}
for f in sorted((run / "episodes").glob("*.json.gz")):
    d = json.load(gzip.open(f))
    res = extract(d["log"], d["log"]["meta"]["spec"])
    chk = check(res, d["labels"])
    old = d["check"]
    rows.append(dict(old, **chk, outcome=res["outcome"], types=sorted({e["type"] for e in res["events"]})))
    EP[f.name] = (d["labels"], chk, res)
rows.sort(key=lambda r: (r["rep"], r["case"]))
P = print
P(f"# E3 score: `{run.name}`\n")
P("| case | pass | outcomes | missing labels | unexpected labels | reset s (max) | reset settled |")
P("|---|---|---|---|---|---|---|")
by = collections.defaultdict(list)
for r in rows:
    by[r["case"]].append(r)
for case, rs in by.items():
    miss = collections.Counter(m for r in rs for m in r["missing"])
    unex = collections.Counter(m for r in rs for m in r["unexpected"])
    P(f"| {case} | {sum(r['pass_'] for r in rs)}/{len(rs)} | "
      f"{dict(collections.Counter(r['outcome']['result'] for r in rs))} | {dict(miss) or '–'} | "
      f"{dict(unex) or '–'} | {max(r['reset_s'] for r in rs):.1f} | {sum(r['reset_settled'] for r in rs)}/{len(rs)} |")
P("\n| case | rep | outcome | clean | collisions | brushes |\n|---|---|---|---|---|---|")
for r in rows:
    o = r["outcome"]
    P(f"| {r['case']} | {r['rep']} | {o['result']} | {o['clean']} | {o['collisions']} | {o['brushes']} |")
P(f"\n**Total: {sum(r['pass_'] for r in rows)}/{len(rows)} episodes match their labels.**\n")

# label-level detection: each 'must' is a positive, each 'must_not' a negative
pos, neg = collections.Counter(), collections.Counter()
tp, fp = collections.Counter(), collections.Counter()
for name, (lab, chk, res) in EP.items():
    for m in lab["must"]:
        pos[m] += 1; tp[m] += m not in chk["missing"]
    for m in lab["must_not"]:
        neg[m] += 1; fp[m] += m in chk["unexpected"]
P("| label | detected when expected | false positives when excluded |\n|---|---|---|")
for m in sorted(set(pos) | set(neg)):
    P(f"| {m} | {tp[m]}/{pos[m]} | {fp[m]}/{neg[m]} |")

# fall latency: push applied at t = 2.0 s of the episode
lat = []
for name, (lab, chk, res) in EP.items():
    if "push_fall" not in name:
        continue
    fa = [e for e in res["events"] if e["type"] == "fall"]
    bl = [e for e in res["events"] if e["type"] == "balance_loss"]
    if fa:
        lat.append((round(fa[0]["t"] - 2.0, 2), round(bl[0]["t"] - 2.0, 2) if bl else None,
                    fa[0]["lean"], fa[0]["first_floor_link"]))
P(f"\nFall after a 600 N x 0.25 s push at t=2.0 s: (fall latency s, balance-loss latency s, lean, first floor link) = {lat}")
