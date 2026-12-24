# Examples

A small selection of the generated policies and one refinement run. The code is as the model wrote it. [REPRODUCE.md](../docs/REPRODUCE.md) describes how the studies are run, and [RESULTS.md](../RESULTS.md) defines a clean success.

**Generated policies are run as code.** Read the warning in [SETUP.md](../docs/SETUP.md) before running them.

## `as3a_policies/`: written with the memory, no refinement

One policy per task: of the five, the one with the median number of clean successes on layouts 0-29. For equal numbers, the lower policy number comes first.

| Task | Policy | Clean successes, of 30 |
|---|---|---|
| obstacle_button | p1 | 19 |
| box_push | p4 | 26 |
| narrow_gate_button | p1 | 5 |
| low_shelf_button | p3 | 10 |
| push_then_press | p2 | 18 |

## `as3b_policies/`: refined with the memory

Final policies, one per task, each from the first repetition that accepted a revision. They are examples of successful refinement, not of the average result. Clean successes are on the held-out layouts 10-29.

| Task | Repetition | Start policy, of 20 | Final policy, of 20 |
|---|---|---|---|
| obstacle_button | 0 | 4 | 18 |
| box_push | 0 | 8 | 20 |
| narrow_gate_button | 0 | 0 | 15 |
| low_shelf_button | 0 | 0 | 19 |
| push_then_press | 1 | 0 | 15 |

## `refinement_trace/`: one complete refinement run

AS2, `low_shelf_button`, trace + events feedback, repetition 0. The run was chosen because it is short and has both a rejected and an accepted revision.

| Step | Clean successes | Result |
|---|---|---|
| `start_policy.py` | 0 of 10 | |
| `iter1/` | 0 of 2 | Rejected: failed on layouts 0 and 1 |
| `iter2/` | 10 of 10 | Accepted |
| Held-out layouts 10-29 | 0 of 20 -> 19 of 20 | Start policy -> final policy |

Each `iter` folder has the prompt, the feedback in it, the model's response, the resulting policy and its difference from the current policy. `summary.json` has the outcome of every episode.
