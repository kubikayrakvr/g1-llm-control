#!/usr/bin/env python3
"""AS3 memory extraction CLI. No LLM calls in this file.

  python3 as3_memory.py cache          # refresh episode summaries (AS2 + re-runs)
  python3 as3_memory.py inventory      # cases.jsonl (M0)
  python3 as3_memory.py m1             # filter -> m1_kept.md, m1.json
  python3 as3_memory.py m2-inputs      # M2: the lesson-writing prompt for every kept case
The re-runs (also M0) are in as3_reeval.py. The steps are listed in docs/REPRODUCE.md.
"""
import argparse, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from llm import memory as m, lesson_input as li


def cache():
    paths = m.all_as2_episode_paths() + [str(p) for p in m.REEVAL.glob("*/*/s*.json.gz")]
    return m.build_episode_cache(paths, m.OUT / "episode_cache.json")


def run_m1(c):
    cases = m.annotate(m.load_cases(), c)
    kept, rejected, info = m.m1(cases, c, m.heldout_index(extra_dirs=[m.REEVAL / "heldout"]))
    m.m1_report(kept, rejected, info)
    (m.OUT / "m1.json").write_text(json.dumps(dict(kept=kept, rejected=rejected, info=info), indent=1))
    print(f"kept {len(kept)} (A {sum(k['track'] == 'A' for k in kept)}, B {sum(k['track'] == 'B' for k in kept)}), "
          f"rejected {len(rejected)}; Track B threshold {info['trackB_threshold']}")
    return cases, kept


def case_inputs(case, kept_rec, c):
    """Episode paths, table and held-out numbers for one kept case, per track."""
    if kept_rec["track"] == "A":
        P, C = m.parent_paths(case), m.cand_paths(case)
        P, C, _ = m.drop_error_seeds(P, C, c)
        h = kept_rec["heldout"]
        return P, C, m.before_after(c, P, C), dict(n=h["n"], before=h["before"], after=h["after"])
    P, C = m.reeval_paths(case["parent_sha"], m.JUDGE_SEEDS), m.reeval_paths(case["cand_sha"], m.JUDGE_SEEDS)
    P, C, _ = m.drop_error_seeds(P, C, c)
    return P, C, m.before_after(c, P, C), None


def m2_inputs(c, variant="revised"):
    """M2: one lesson-writing prompt per kept case."""
    cases, kept = run_m1(c)
    by_id = {x["id"]: x for x in cases}
    out = m.OUT / "m2" / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.txt"):
        old.unlink()
    meta = {}
    for rec in sorted(kept, key=lambda k: k["id"]):
        case = by_id[rec["id"]]
        P, C, tab, ho = case_inputs(case, rec, c)
        text, mt = li.build(case, c, rec["track"], variant, P, C, tab, ho)
        f = out / f"{rec['id'].replace('/', '__')}.{variant}.txt"
        f.write_text(text)
        meta[f.name] = dict(mt, case=rec["id"], track=rec["track"], group=rec["group"], task=rec["task"],
                            route=rec.get("route"), fb_from=case["fb_from"], approx_tokens=approx_tokens(text))
    (out / "index.json").write_text(json.dumps(meta, indent=1))
    toks = sorted(v["approx_tokens"] for v in meta.values())
    print(f"{len(meta)} inputs; ~tokens min {toks[0]}, median {toks[len(toks) // 2]}, max {toks[-1]}; "
          f"second pairs {sum(len(v['pairs']) > 1 for v in meta.values())}")


def approx_tokens(text):
    """Rough count: ~1.2 chars/token for trace rows (measured), ~3.5 for other text."""
    trace = sum(len(l) + 1 for l in text.splitlines() if l[:1].isdigit() and l.count(";") > 8)
    return round(trace / 1.2 + (len(text) - trace) / 3.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "inventory", "m1", "m2-inputs"])
    a = ap.parse_args()
    c = cache()
    if a.cmd == "inventory":
        m.inventory(c)
    elif a.cmd == "m1":
        run_m1(c)
    elif a.cmd == "m2-inputs":
        m2_inputs(c)


if __name__ == "__main__":
    main()
