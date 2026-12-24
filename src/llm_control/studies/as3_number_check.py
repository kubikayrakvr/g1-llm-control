"""Check of the AS3 memories: does every number in a merged lesson's condition and fix appear in one of its
source lessons (as written, or in cm instead of m)? python3 as3_number_check.py."""
import json, pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from paths import EXPERIMENTS

M = EXPERIMENTS / "as3_memory"
T = dict(obstacle_button="OB", box_push="BO", narrow_gate_button="NA", low_shelf_button="LO", push_then_press="PU")
nums = lambda s: {float(x) for x in re.findall(r"\d+\.\d+|\d+", s or "")}


def source(s):
    case, i = s.rsplit("#", 1)
    d = json.loads((M / "m2/outputs" / (case.replace("/", "__") + ".revised.json")).read_text())
    return (d.get("lessons") or d["parsed"]["lessons"])[int(i)]


n = 0
for t, p in T.items():
    for j, l in enumerate(json.loads((M / f"memory_{t}.json").read_text())["lessons"], 1):
        have = nums(json.dumps([source(s) for s in l["sources"]], ensure_ascii=False)); n += 1
        near = lambda x: any(abs(x - h) <= 0.011 * max(1, h) and h != int(h) or x == h or abs(x - 100 * h) < 1e-6 for h in have)
        bad = sorted(x for x in nums(l["condition"] + " " + l["fix"]) if x not in (0, 1, 2, 3, 4, 5) and not near(x))
        if bad:
            print(f"{p}{j:02d} ({len(l['sources'])} sources): not in any source: {bad}")
print(n, "lessons checked")
