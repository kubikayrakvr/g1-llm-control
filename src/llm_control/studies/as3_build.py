"""AS3 after M2: lesson checks and repair, M3 merge, M4 wording test and the automated audit.

  as3_build.py checks            # no LLM: check every M2 lesson, write m2/checks.json
  as3_build.py repair            # one repair call per failing lesson; a second failure drops it
  as3_build.py m3 [--dry-run]    # one merge call per held-out task -> memory_<T>.{json,md}, coverage.md
  as3_build.py wording           # one wording-test call per memory; one reword call per memory with flags
  as3_build.py audit             # no LLM: audit_auto.md (automated checks only)
  as3_build.py all               # the above in order (resumable: finished calls are reused)

Every call: gemini-4-neon, thinking high, no system prompt, max_resamples 2, hard stop ledger + --budget-add-usd.
"""
import argparse, hashlib, json, pathlib, re, sys, threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from llm import memory_build as mb  # noqa: E402

from as1_generate import KEY  # noqa: E402

OUT = mb.OUT
_LLM = None
_LOCK = threading.Lock()


def llm(args):
    global _LLM
    with _LOCK:
        return _make_llm(args)


def _make_llm(args):
    global _LLM
    if _LLM is None:
        from llm.vertex import VertexLLM, spent_usd
        s0 = spent_usd()
        _LLM = VertexLLM([KEY], model="gemini-4-neon", location="global", call_log=str(OUT / "build_llm_calls.jsonl"),
                         max_retries=args.max_retries, base_delay=4.0, max_delay=120.0, timeout_s=1800,
                         thinking_level="high", max_budget_usd=s0 + args.budget_add_usd, run_tag="as3_build")
        print(f"ledger ${s0:.2f}; hard stop at ${s0 + args.budget_add_usd:.2f}", flush=True)
    return _LLM


def call(args, prompt, tag, out_dir):
    """One saved call: out_dir/{prompt.txt,response.txt,call.json}; reused if the prompt is unchanged."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(prompt.encode()).hexdigest()
    rec_f = out_dir / "call.json"
    if rec_f.exists():
        r = json.loads(rec_f.read_text())
        if r["prompt_sha256"] == h and r.get("ok"):
            return (out_dir / "response.txt").read_text()
    (out_dir / "prompt.txt").write_text(prompt)
    resp, rec = llm(args).generate(prompt, system=None, tag=f"as3_build/{tag}", max_resamples=2)
    (out_dir / "response.txt").write_text(resp or "")
    rec_f.write_text(json.dumps(dict(prompt_sha256=h, ok=bool(resp), record=rec), indent=1, default=str))
    with _LOCK:
        print(f"done {tag}: ${rec.get('usd_total', rec.get('usd', 0)):.3f}, finish {rec.get('finish')}", flush=True)
    return resp or ""


# ---------------------------------------------------------------- checks / repair

def lessons_with_checks():
    lessons, missing = mb.collect_lessons()
    for l in lessons:
        l["fails"], l["notes"] = mb.check(l, {l["task"]})
    return lessons, missing


def cmd_checks(args):
    lessons, missing = lessons_with_checks()
    rep = OUT / "m2/repair"
    for l in lessons:                     # apply finished repairs
        d = rep / l["id"].replace("/", "__").replace("#", "_L")
        if (d / "result.json").exists():
            r = json.loads((d / "result.json").read_text())
            l["repair"] = r
            if r["status"] == "repaired":
                for k in mb.FIELDS:
                    if k in r["lesson"] and k not in ("evidence", "unattributed"):
                        l[k] = r["lesson"][k]
                l["fails"], l["notes"] = mb.check(l, {l["task"]})
            elif r["status"] == "dropped":
                l["dropped"] = r["reason"]
    (OUT / "m2/checks.json").write_text(json.dumps(dict(missing=missing, lessons=lessons), indent=1))
    nf = sum(bool(l["fails"]) and not l.get("dropped") for l in lessons)
    print(f"{len(lessons)} lessons from {52 - len(missing)} cases ({len(missing)} missing); "
          f"{nf} failing checks; {sum(bool(l.get('dropped')) for l in lessons)} dropped", flush=True)
    return lessons, missing


def cmd_repair(args):
    lessons, _ = cmd_checks(args)
    todo = [l for l in lessons if l["fails"] and not l.get("repair")]
    print(f"repair: {len(todo)} lessons", flush=True)

    def one(l):
        d = OUT / "m2/repair" / l["id"].replace("/", "__").replace("#", "_L")
        resp = call(args, mb.repair_prompt(l, l["fails"]), f"repair/{l['id']}", d)
        new, err = mb.parse_json_block(resp)
        if isinstance(new, dict) and "lessons" in new:
            new = (new["lessons"] or [None])[0]
        if not isinstance(new, dict):
            res = dict(status="dropped", reason=f"repair answer unusable ({err})", fails=l["fails"])
        else:
            cand = dict(l, **{k: new.get(k, l.get(k)) for k in mb.FIELDS if k not in ("evidence", "unattributed")})
            f2, _ = mb.check(cand, {l["task"]})
            res = (dict(status="repaired", lesson=new, fails_before=l["fails"]) if not f2 else
                   dict(status="dropped", reason="still fails after one repair: " + "; ".join(f2),
                        fails_before=l["fails"], lesson=new))
        (d / "result.json").write_text(json.dumps(res, indent=1))
        return res["status"]

    with ThreadPoolExecutor(args.concurrency) as ex:
        st = list(ex.map(one, todo))
    print(f"repair: {st.count('repaired')} repaired, {st.count('dropped')} dropped", flush=True)
    cmd_checks(args)


# ---------------------------------------------------------------- M3

def cmd_m3(args):
    lessons, missing = cmd_checks(args)
    assert not missing or args.dry_run, f"M2 not finished: {missing}"
    lessons = [l for l in lessons if not l.get("dropped")]

    def one(t):
        prompt, idmap = mb.merge_inputs(lessons, t)
        d = OUT / "m3" / t
        d.mkdir(parents=True, exist_ok=True)
        (d / "idmap.json").write_text(json.dumps(idmap, indent=1))
        assert t not in prompt and t.replace("_", " ") not in prompt, f"target name leaks into the {t} prompt"
        print(f"m3 {t}: {len(idmap)} input lessons, prompt {len(prompt)} chars (~{len(prompt) // 3} tokens)",
              flush=True)
        if args.dry_run:
            (d / "prompt.dry.txt").write_text(prompt)
            return t
        resp = call(args, prompt, f"m3/{t}", d)
        out, err = mb.parse_json_block(resp)
        if not isinstance(out, dict):
            raise RuntimeError(f"m3 {t}: unusable answer ({err})")
        merged, dropped, log = mb.postprocess(t, out, idmap, lessons)
        mids = {m["id"]: m["mid"] for m in merged}
        rx = re.compile(r"\bM\d+\b")
        contra = []
        for c in out.get("contradictions", []):
            ids = c.get("ids", [])
            contra.append(dict(c, model_ids=ids, ids=[mids.get(i, f"{i} (cut by the group cap)") for i in ids],
                               note=rx.sub(lambda x: mids.get(x.group(0), "another lesson"), c.get("note", "")),
                               in_memory=all(i in mids for i in ids)))
        (OUT / f"memory_{t}.json").write_text(json.dumps(dict(target=t, lessons=merged, dropped_by_cap=dropped,
                                                              contradictions=contra, log=log), indent=1))
        md = mb.render(merged, [c for c in contra if c["in_memory"]])
        (OUT / f"memory_{t}.md").write_text(md)
        print(f"m3 {t}: {len(merged)} lessons ({len(dropped)} cut by the group cap), memory {len(md)} chars "
              f"(~{len(md) // 4} tokens), {len(log)} log lines", flush=True)
        return t

    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(one, [t for t in mb.TASKS if not args.targets or t in args.targets]))
    if not args.dry_run:
        coverage()


def coverage():
    rows = ["# Coverage of each memory by robot limit", "",
            "| memory (held-out task) | lessons | " + " | ".join(mb.LIMITS) + " | multi-task | multi-group |",
            "|---|---|" + "---|" * (len(mb.LIMITS) + 2)]
    for t in mb.TASKS:
        f = OUT / f"memory_{t}.json"
        if not f.exists():
            continue
        L = json.loads(f.read_text())["lessons"]
        rows.append(f"| {t} | {len(L)} | " + " | ".join(str(sum(m['robot_limit'] == k for m in L)) for k in mb.LIMITS)
                    + f" | {sum(len(m['tasks']) > 1 for m in L)} | {sum(len(m['groups']) > 1 for m in L)} |")
    (OUT / "coverage.md").write_text("\n".join(rows) + "\n")


# ---------------------------------------------------------------- M4 wording test

def cmd_wording(args):
    (OUT / "wording").mkdir(exist_ok=True)
    (OUT / "wording/tasks.md").write_text(mb.WORDING_TASKS)

    def one(t):
        mem = json.loads((OUT / f"memory_{t}.json").read_text())
        md = (OUT / f"memory_{t}.md").read_text()
        resp = call(args, mb.wording_prompt(md), f"wording/{t}", OUT / "wording" / t)
        ans, err = mb.parse_json_block(resp)
        per = (ans or {}).get("lessons", {}) if isinstance(ans, dict) else {}
        res, flagged = {}, []
        for m in mem["lessons"]:
            a = per.get(m["mid"]) or {}
            applies = {w: v for w, v in a.items() if isinstance(v, str) and v.strip()}
            res[m["mid"]] = dict(applies=applies, answered=m["mid"] in per)
            if not applies:
                flagged.append(m)
        reworded = {}
        if flagged:
            r = call(args, mb.reword_prompt(flagged), f"reword/{t}", OUT / "wording" / t / "reword")
            rw, _ = mb.parse_json_block(r)
            for x in (rw or {}).get("lessons", []) if isinstance(rw, dict) else []:
                reworded[x.get("id")] = x
        out = dict(target=t, parse_error=err, results=res, flagged=[m["mid"] for m in flagged], reworded=reworded,
                   share_applying=round(1 - len(flagged) / max(1, len(mem["lessons"])), 3))
        (OUT / "wording" / f"{t}.json").write_text(json.dumps(out, indent=1))
        print(f"wording {t}: {len(mem['lessons']) - len(flagged)}/{len(mem['lessons'])} apply concretely to >= 1 "
              f"made-up task; {len(reworded)} reworded", flush=True)

    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(one, mb.TASKS))


# ---------------------------------------------------------------- audit (automated part)

def cmd_audit(args):
    lines = ["# AS3 memory audit: automated part", "",
             "Generated by `as3_build.py audit`. It does not replace reading every lesson against its source case.", ""]
    chk = json.loads((OUT / "m2/checks.json").read_text())
    L = chk["lessons"]
    lines += ["## M2 lessons", "",
              f"- {len(L)} lessons from {52 - len(chk['missing'])} cases; missing cases: {chk['missing'] or 'none'}",
              f"- repaired: {sum(l.get('repair', {}).get('status') == 'repaired' for l in L)}, "
              f"dropped after a failed repair: {sum(bool(l.get('dropped')) for l in L)}",
              f"- still failing a check (not dropped): {sum(bool(l['fails']) and not l.get('dropped') for l in L)}", ""]
    for l in L:
        if l.get("dropped"):
            lines.append(f"  - dropped {l['id']}: {l['dropped']}")
    for t in mb.TASKS:
        f = OUT / f"memory_{t}.json"
        if not f.exists():
            lines += [f"## memory_{t}: not built", ""]
            continue
        mem = json.loads(f.read_text())
        leak = [m["mid"] for m in mem["lessons"] if any(s.startswith(t + "/") for s in m["sources"])]
        w = OUT / "wording" / f"{t}.json"
        wd = json.loads(w.read_text()) if w.exists() else None
        lines += [f"## memory_{t}", "",
                  f"- {len(mem['lessons'])} lessons; {len(mem['dropped_by_cap'])} cut by the group cap; "
                  f"{len(mem['contradictions'])} contradictions flagged",
                  f"- sources that include the held-out task: {leak or 'none'}",
                  f"- wording test: {('%d%% apply concretely to at least one made-up task; flagged: %s'
                                      % (100 * wd['share_applying'], ', '.join(wd['flagged']) or 'none')) if wd else 'not run'}",
                  f"- merge log: {len(mem['log'])} lines" + (": " + "; ".join(mem["log"][:8]) if mem["log"] else ""), ""]
        for c in mem["contradictions"]:
            lines.append(f"  - contradiction {', '.join(c['ids'])}: {c['note']}")
        lines.append("")
        lines.append("| id | limit | type | kind | groups | tasks | automated flags |")
        lines.append("|---|---|---|---|---|---|---|")
        for m in mem["lessons"]:
            fl = m["audit"] + ([f"wording test: applies to none (reworded: "
                                f"{'yes' if m['mid'] in wd['reworded'] else 'no'})"] if wd and m["mid"] in wd["flagged"] else [])
            lines.append(f"| {m['mid']} | {m['robot_limit']} | {m['type']} | {m['kind']} | {len(m['groups'])} | "
                         f"{len(m['tasks'])} | {'; '.join(fl).replace('|', '/') or '-'} |")
        lines.append("")
    (OUT / "audit_auto.md").write_text("\n".join(lines) + "\n")
    print("wrote audit_auto.md", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["checks", "repair", "m3", "wording", "audit", "all"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--targets", nargs="+", default=None, help="m3: only these held-out tasks")
    ap.add_argument("--budget-add-usd", type=float, default=20.0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-retries", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "all":
        cmd_repair(a); cmd_m3(a); cmd_wording(a); cmd_audit(a)
        print("BUILD ALL DONE", flush=True)
    else:
        {"checks": cmd_checks, "repair": cmd_repair, "m3": cmd_m3, "wording": cmd_wording, "audit": cmd_audit}[a.cmd](a)


if __name__ == "__main__":
    main()
