#!/usr/bin/env python3
"""Score AS1: per policy and per layout success, clean success, falls, collisions,
policy errors, dominant failure signatures. Reads saved episodes only.

  python3 as1_score.py AS1_DIR > AS1_DIR/score.md      (AS1_DIR holds policies/ and rollout/)
"""
import collections, gzip, json, os, pathlib, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from analysis.events import extract

root = pathlib.Path(sys.argv[1])
# re-extract with the current extractor (deterministic from the saved log); keep the
# extraction made at rollout time for comparison
eps = []
for f in sorted((root / "rollout" / "episodes").glob("*.json.gz")):
    e = json.load(gzip.open(f))
    e["result_at_run"] = e["result"]
    e["result"] = extract(e["log"], e["log"]["meta"]["spec"])
    eps.append(e)
gens = {p.name: json.load(open(p / "gen.json")) for p in sorted((root / "policies").iterdir()) if (p / "gen.json").exists()}
P = print
P(f"# AS1 zero-shot baseline: {len(eps)} episodes\n")

P("## Generation\n\n| policy | lines | compiles | attempts | stall s | latency s | tokens (prompt/out/thought) |\n|---|---|---|---|---|---|---|")
for n, g in gens.items():
    u = g.get("usage", {})
    P(f"| {n} | {g['code_lines']} | {g['compiles']} | {g['attempts']} | {g['stall_s']} | {g['latency_s']} | "
      f"{u.get('prompt')}/{u.get('output')}/{u.get('thoughts')} |")

by_p = collections.defaultdict(list)
for e in eps:
    by_p[e["policy"]].append(e)
P("\n## Per policy (10 seeded layouts each)\n")
P("| policy | success | clean success | falls | episodes w/ collision | policy errors | timeouts | median t_success s | top failure signatures |")
P("|---|---|---|---|---|---|---|---|---|")
tot = collections.Counter()
for n, es in sorted(by_p.items()):
    o = [e["result"]["outcome"] for e in es]
    succ = [x for x in o if x["result"] == "success"]
    sig = collections.Counter(ev["type"] for e in es for ev in e["result"]["events"]
                              if ev["severity"] == "failure" and ev["type"] not in ("timeout",))
    row = dict(n=len(es), succ=len(succ), clean=sum(x["result"] == "success" and x["clean"] for x in o),
               fall=sum(x["result"] == "fall" for x in o), coll=sum(x.get("collisions", 0) > 0 for x in o),
               err=sum(e["run"]["end"] == "policy_error" for e in es),
               to=sum(e["run"]["end"] == "time_limit" for e in es))
    tot.update(row)
    ts = sorted(x["t"] for x in succ)
    P(f"| {n} | {row['succ']}/{row['n']} | {row['clean']}/{row['n']} | {row['fall']} | {row['coll']} | {row['err']} | "
      f"{row['to']} | {ts[len(ts) // 2] if ts else '–'} | {', '.join(f'{k} {v}' for k, v in sig.most_common(4)) or '–'} |")
P(f"| **all** | {tot['succ']}/{tot['n']} | {tot['clean']}/{tot['n']} | {tot['fall']} | {tot['coll']} | {tot['err']} | {tot['to']} | | |")

P("\n## Per layout (seed)\n\n| seed | button front / layout | success | clean | outcomes |\n|---|---|---|---|---|")
by_s = collections.defaultdict(list)
for e in eps:
    by_s[e["seed"]].append(e)
for s, es in sorted(by_s.items()):
    o = [e["result"]["outcome"] for e in es]
    P(f"| {s} | {es[0]['layout'].get('button_front', es[0]['layout']['layout'])} | {sum(x['result'] == 'success' for x in o)}/{len(es)} | "
      f"{sum(x['result'] == 'success' and x['clean'] for x in o)}/{len(es)} | "
      f"{dict(collections.Counter(x['result'] for x in o))} |")

errs = collections.Counter(e["run"]["errors"][0]["error"].splitlines()[-1][:120] for e in eps if e["run"]["errors"])
if errs:
    P("\n## Policy errors\n")
    for k, v in errs.most_common():
        P(f"- {v}× `{k}`")
P("\n## Unwanted-contact objects and link groups (all episodes)\n")
uc = collections.Counter((ev["object"], ev["link_group"]) for e in eps for ev in e["result"]["events"]
                         if ev["type"] == "unwanted_contact" and ev["severity"] == "failure")
P(", ".join(f"{o}/{g} {v}" for (o, g), v in uc.most_common(12)) or "none")

changed = [(e["policy"], e["seed"], e["result_at_run"]["outcome"]["result"], e["result"]["outcome"]["result"])
           for e in eps if e["result_at_run"]["outcome"]["result"] != e["result"]["outcome"]["result"]]
P(f"\n## Outcomes changed by re-extraction (current extractor vs rollout time)\n\n{changed or 'none'}")
who = collections.Counter(ev.get("hand") or ev.get("link_group") for e in eps for ev in e["result"]["events"]
                          if ev["type"].startswith("button_pressed"))
P(f"\nButton presses by link group (incl. non-hand presses): {dict(who)}")
