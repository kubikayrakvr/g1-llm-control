#!/usr/bin/env python3
"""AS1 and AS3a (with --memory-dir): N zero-shot policies per task, generated concurrently, budget-capped.

  python as1_generate.py OUT --tasks t1 t2 ... --n 5 \
      [--model gemini-4-neon --thinking-level high --concurrency 2 --max-budget-usd 235]

OUT/<task>/policies/p<i>/{prompt.txt, response.txt, policy.py, gen.json}. Existing policies
are skipped. An answer without a compilable policy() is kept as rejected<k>.txt/.json and the call fails; running
the command again draws a new answer. OUT/llm_calls.jsonl logs every call, and all spend goes to the shared ledger
experiments/llm_spend.jsonl (BudgetExceeded stops new calls).
"""
import argparse, json, os, pathlib, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm.vertex import VertexLLM, BudgetExceeded
from llm import prompts

KEY = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")   # path of a Vertex AI service-account JSON key


def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else text


def one(llm, out, task, i, temperature, memory_dir=None):
    d = out / task / "policies" / f"p{i}"
    if (d / "policy.py").exists():
        return f"{task}/p{i}: exists"
    d.mkdir(parents=True, exist_ok=True)
    memory = (pathlib.Path(memory_dir) / f"memory_{task}.md").read_text() if memory_dir else None
    prompt = prompts.build(task, memory=memory)
    (d / "prompt.txt").write_text(prompts.SYSTEM + "\n\n" + prompt)
    t0 = time.time()
    text, rec = llm.generate(prompt, system=prompts.SYSTEM, temperature=temperature, tag=f"{task}/p{i}")
    code = extract_code(text)
    (d / "response.txt").write_text(text)
    try:
        compile(code, "policy.py", "exec"); ok = "def policy" in code
    except SyntaxError:
        ok = False
    gen = json.dumps(dict(rec, task=task, temperature=temperature, compiles=ok,
                          wall_s=round(time.time() - t0, 1), code_lines=code.count("\n") + 1), indent=1)
    (d / "gen.json").write_text(gen)
    if not ok:
        k = len(list(d.glob("rejected*.json"))) + 1       # the next draw overwrites response.txt and gen.json
        (d / f"rejected{k}.txt").write_text(text); (d / f"rejected{k}.json").write_text(gen)
        raise ValueError(f"{task}/p{i}: response did not produce a compilable policy")
    pending = d / ".policy.py.tmp"
    pending.write_text(code)
    pending.replace(d / "policy.py")
    return f"{task}/p{i}: {code.count(chr(10)) + 1} lines, compiles={ok}, attempts={rec['attempts']}, ${rec.get('usd')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--tasks", nargs="+", required=True); ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--model", default="gemini-4-neon"); ap.add_argument("--thinking-level", default="high")
    ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-budget-usd", type=float, default=235.0)
    ap.add_argument("--memory-dir", default=None, help="AS3a: put memory_<task>.md from this directory in the prompt")
    ap.add_argument("--key", action="append", default=None, help="service-account JSON; repeatable (default: GOOGLE_APPLICATION_CREDENTIALS)")
    ap.add_argument("--max-retries", type=int, default=30)
    ap.add_argument("--run-tag", default="as1_neon")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    llm = VertexLLM(a.key or KEY, model=a.model, location="global", call_log=str(out / "llm_calls.jsonl"),
                    max_retries=a.max_retries, base_delay=4.0, max_delay=120.0, timeout_s=1800,
                    thinking_level=a.thinking_level, max_budget_usd=a.max_budget_usd, run_tag=a.run_tag)
    work = [(t, i) for i in range(a.n) for t in a.tasks]
    failed = False
    with ThreadPoolExecutor(a.concurrency) as ex:
        futs = {ex.submit(one, llm, out, t, i, a.temperature, a.memory_dir): (t, i) for t, i in work}
        for f in as_completed(futs):
            try:
                print("[gen]", f.result(), flush=True)
            except BudgetExceeded as e:
                failed = True
                print("[gen] BUDGET STOP:", e, flush=True)
            except Exception as e:
                failed = True
                print(f"[gen] {futs[f]} FAILED: {str(e)[:200]}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
