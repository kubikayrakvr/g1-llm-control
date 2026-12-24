# Running the studies

Follow [SETUP.md](SETUP.md) first. Run the commands from the root of the repository, in the LLM environment. `X` and `TASKS` are set in the first block and used in all of them. Finished work is skipped, so an interrupted command can be run again.

This repository has the memory files and the lessons they were merged from, the study plan, the 15 start policies of AS2 and AS3b, and a few [examples](../examples/README.md). The report commands read the output of the studies, so run each study before its report. Policies are sampled at temperature 1.0, so counts will differ from [RESULTS.md](../RESULTS.md).

## AS1: baseline

This generates and runs 25 new policies in `experiments/as1_neon/`. AS2 does not need them. Do not copy the AS2 start policies there: they are the weakest three of five per task and would lower the baseline.

```bash
X=src/llm_control/studies
TASKS="obstacle_button box_push narrow_gate_button low_shelf_button push_then_press"
python $X/as1_generate.py experiments/as1_neon --tasks $TASKS --n 5
python $X/as1_rollout.py  experiments/as1_neon --tasks $TASKS
```

## AS2: refinement

```bash
python $X/as2_run.py experiments/as2_neon --plan experiments/as2_neon/plan.example.json \
    --modes events raw hybrid trace trace_events --max-budget-usd 400
python $X/audit_as2.py  experiments/as2_neon
python $X/as2_report.py
```

In the study, the model calls for the five feedback types cost about $336. The spending limit counts the calls of all studies so far (`experiments/llm_spend.jsonl`), and its default is $235. Set `--max-budget-usd` for AS3a and AS3b as well when they are run after AS2.

The plan lists the start policies used in the study. To start from newly generated policies instead, write a plan with the three that have the fewest clean successes on layouts 0-9 for each task.

Names in the code and in RESULTS.md: `hybrid` is "Events + raw", `trace_events` is "Trace + events".

Each repetition makes at most 5 revisions. A revision is first run on layouts 0 and 1 and rejected unless both are clean successes. Otherwise it is run on layouts 2-9 as well, and accepted only if it has more clean successes than the current policy. The final policy is then run on layouts 10-29.

## Building the memory

| Step | Command | What it does |
|---|---|---|
| M0 | `as3_memory.py inventory`, `as3_reeval.py` | List every AS2 revision; run the promising ones on more layouts |
| M1 | `as3_memory.py m1` | Keep the revisions that measurably helped |
| M2 | `as3_memory.py m2-inputs`, `as3_distill.py` | Have the model write lessons for each kept revision |
| M3 | `as3_build.py checks`, `repair`, `m3` | Check the wording, then merge the lessons of the other four tasks into one memory per task |
| M4 | `as3_build.py wording`, `audit` | Test whether lessons apply to made-up tasks; automated checks |

The output of these steps in the study is in `experiments/as3_memory/build/`:

- `revisions.json`: the 52 selected revisions with their scores before and after, and the 65 rejected ones with the reasons (M1). Track A is revisions that refinement accepted. Track B is other revisions that at least halved the failure events on layouts 0 and 1, judged on new runs of layouts 2-9.
- `lessons.json`: the 147 lessons as the model wrote them (M2). For the 6 that failed a wording check, it also has the version the model rewrote (M3).

The ids match the `sources` of each lesson in `memory_<task>.json`.

`as3_number_check.py` and `as3_fact_check.py` compare numbers in the memory with the source lessons and with recorded episodes.

These steps write to `experiments/as3_memory/` and M3 overwrites the memory used in the studies. `hashes.json` holds the checksums of the originals.

## AS3a: memory without refinement

```bash
python $X/as1_generate.py experiments/as3a_zero_shot --tasks $TASKS --n 5 --memory-dir experiments/as3_memory
python $X/as1_rollout.py  experiments/as3a_zero_shot --tasks $TASKS --seeds 30
python $X/as1_heldout_fill.py                    # AS1 policies that were not start policies in AS2, on layouts 10-29
python $X/as3a_report.py audit   --seeds 0-29
python $X/as3a_report.py compare --seeds 0-9     # main comparison
python $X/as3a_report.py compare --seeds 10-29
```

## AS3b: memory with refinement

```bash
python $X/as2_run.py experiments/as3b_refine --plan experiments/as2_neon/plan.example.json \
    --modes trace_events --memory-dir experiments/as3_memory
python $X/as3b_check.py
python $X/as3b_report.py
```

## Calibration

The scripts in the table are in `src/llm_control/calibration/`. These runs measured the robot limits and tested the scoring. `run_session.sh` and `src/llm_control/robot_api/run_with_sim.sh` start the simulator themselves.

| | Scripts | Purpose |
|---|---|---|
| E1 | `run_session.sh`, `analyze*.py` | What the controller can do: speeds, turning, reach, postures |
| E2 | `e2_waypoint_reach.py` | Accuracy of walking to a point and reaching |
| E3 | `e3_events.py`, `score_e3.py` | Event detection on scripted successes and failures |
| | `scripted_feasibility.py` | Hand-written policies for the tasks |
