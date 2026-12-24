#!/usr/bin/env python3
"""AS3 M2: send every lesson-writing prompt to the model.

  python as3_distill.py [--concurrency 4 --budget-add-usd 15]

Prompts come from `as3_memory.py m2-inputs` (experiments/as3_memory/m2/inputs/*.txt). Each is sent unchanged as the
whole user prompt, with no system prompt and the same model and thinking level as AS2. Outputs go to m2/outputs/:
<name>.response.txt, <name>.json (call record + parsed lessons). Resumable: a finished output is skipped.
"""
import argparse, hashlib, json, pathlib, re, sys, threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from llm.vertex import VertexLLM, spent_usd  # noqa: E402
from as1_generate import KEY  # noqa: E402
from paths import EXPERIMENTS  # noqa: E402

M2 = EXPERIMENTS / "as3_memory" / "m2"


def parse_lessons(text):
    """The last ```json block; a list of lessons (or {"lessons": [...]}). None if absent or invalid."""
    blocks = re.findall(r"```json\s*(.*?)```", text, re.S)
    if not blocks:
        return None, "no json block"
    try:
        v = json.loads(blocks[-1])
    except Exception as exc:
        return None, f"invalid json: {exc}"[:200]
    if isinstance(v, dict):
        v = v.get("lessons", v)
    return (v if isinstance(v, list) else [v]), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-add-usd", type=float, default=15.0, help="hard stop: current ledger + this")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-retries", type=int, default=2000)
    a = ap.parse_args()
    inp, out = M2 / "inputs", M2 / "outputs"
    out.mkdir(exist_ok=True)
    files = sorted(inp.glob("*.txt"))
    expect = len(json.loads((inp / "index.json").read_text()))
    assert len(files) == expect, (len(files), expect)
    spent0 = spent_usd()
    llm = VertexLLM([KEY], model="gemini-4-neon", location="global", call_log=str(out / "llm_calls.jsonl"),
                    max_retries=a.max_retries, base_delay=4.0, max_delay=120.0, timeout_s=1800,
                    thinking_level="high", max_budget_usd=spent0 + a.budget_add_usd, run_tag="as3_distill")
    print(f"ledger ${spent0:.2f}; hard stop at ${spent0 + a.budget_add_usd:.2f}", flush=True)
    lock = threading.Lock()

    def one(f):
        name = f.name[:-4]
        if (out / f"{name}.json").exists():
            return name, "skip"
        text = f.read_text()
        resp, rec = llm.generate(text, system=None, tag=f"as3_distill/{name}", max_resamples=2)
        (out / f"{name}.response.txt").write_text(resp or "")
        lessons, err = parse_lessons(resp or "")
        (out / f"{name}.json").write_text(json.dumps(dict(
            input=f.name, input_sha256=hashlib.sha256(text.encode()).hexdigest(),
            record=rec, lessons=lessons, parse_error=err), indent=1, default=str))
        with lock:
            print(f"done {name}: {len(lessons) if lessons else 0} lessons"
                  f"{' (' + err + ')' if err else ''}, ${rec.get('usd_total', rec.get('usd', 0)):.3f}", flush=True)
        return name, "ok"

    with ThreadPoolExecutor(a.concurrency) as ex:
        for name, st in ex.map(one, files):
            pass
    print(f"CALLS DONE; this run ${spent_usd() - spent0:.2f}", flush=True)


if __name__ == "__main__":
    main()
