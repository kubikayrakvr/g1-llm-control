# Results

Seeds 0-9 are training layouts, 10-29 are held out. Model: `gemini-4-neon`. Hardware and software: [docs/SETUP.md](docs/SETUP.md#environment).

## How episodes are scored

A **clean success** finishes the task with no collision, balance loss or fall before that.

- **Collision:** a contact that the task does not permit, with a force above 20 N or lasting longer than 0.3 s. Lighter, shorter contacts are recorded as brushes and do not count against a clean success. The policy prompt is stricter: it says that any such touch counts as a collision.
- **Balance loss:** the pelvis tilts more than 25 degrees for at least 0.1 s.
- **Floor contact:** a leg or knee touching the floor is permitted while the robot is commanded to kneel. At any other time, including in a squat, it counts as a collision under the same force and duration limits.
- **Rule violations:** a policy that compiles but breaks a rule in the prompt in a way that stops it from running, for example by importing a module that is not allowed, fails its episodes. This applies to every study, and these failures are included in all results.

## AS1: the baseline, no refinement and no memory

Five policies per task, each written in one call with no feedback from the simulator. An answer without a policy that compiles was rejected and drawn again, here and in AS3a, so the results are for policies that compile.

| Task | Clean, layouts 0-9 (of 50) | Clean, layouts 10-29 (of 100) | Success, layouts 0-29 (of 150) |
|---|---|---|---|
| obstacle_button | 18 | 39 | 70 |
| box_push | 38 | 71 | 111 |
| narrow_gate_button | 0 | 0 | 32 |
| low_shelf_button | 8 | 21 | 57 |
| push_then_press | 2 | 3 | 6 |
| **All** | **66 of 250 (26.4%)** | **134 of 500 (26.8%)** | **276 of 750 (36.8%)** |

"Success" also counts episodes that finished the task after a collision or balance loss. AS1 is the baseline for AS3a. AS2 and AS3b start from 15 of these 25 policies, 3 per task, which scored 46 of 300 on the held-out layouts (see AS2 for how they compare with the other 10).

## AS2: which feedback helps refinement most?

Clean successes on held-out layouts; 15 repetitions per arm, 3 per task.

| Feedback | Total, of 300 | obstacle_button | box_push | narrow_gate_button | low_shelf_button | push_then_press |
|---|---|---|---|---|---|---|
| Start policies | 46 | 12 | 32 | 0 | 1 | 1 |
| Events | 88 | 26 | 60 | 0 | 1 | 1 |
| Raw outcome | 91 | 29 | 52 | 3 | 4 | 3 |
| Events + raw | 132 | 34 | 59 | 2 | 26 | 11 |
| Trace | 146 | 52 | 59 | 1 | 24 | 10 |
| **Trace + events** | **185** | 52 | 60 | 5 | 55 | 13 |

**Trace + events scored highest of the five feedback types we tested, and scored highest or tied for highest on every task.** It reached 185 of 300 clean successes, against 146 for the trace alone, with the largest gain on `low_shelf_button` (55 vs. 24 of 60), which accounts for 31 of the 39 extra clean successes. Paired over the 15 repetitions, it was better than the trace alone in 7, equal in 4 and worse in 4 (exact sign test, p = 0.549). This makes it the most promising of the five, and a larger study is needed to confirm the ranking.

**The start policies are weaker than the average AS1 policy.** The start policies are chosen to be the three weakest of the five AS1 policies per task, by clean successes on training layouts 0-9. Clean successes on layouts 10-29, before any refinement:

| Task | The 15 start policies | The other 10 AS1 policies |
|---|---|---|
| obstacle_button | 12 of 60 | 27 of 40 |
| box_push | 32 of 60 | 39 of 40 |
| narrow_gate_button | 0 of 60 | 0 of 40 |
| low_shelf_button | 1 of 60 | 20 of 40 |
| push_then_press | 1 of 60 | 2 of 40 |
| **All** | **46 of 300 (15.3%)** | **88 of 200 (44.0%)** |

The gain from 46 to 185 therefore measures refinement from weak starting points and may be smaller from an average policy (all 25 AS1 policies: 26.8%). Every feedback arm, and AS3b, starts from the same 15 policies, so comparisons between arms are not affected by this difference.

**Not all of this gain comes from the richer feedback.** With only the raw outcome as feedback, refinement already reached 91 of 300.

## What the memory contains

The memory for a task has two sources:

1. **Lessons from the other four tasks**, written by the model from AS2 policy revisions that measurably helped. Revisions were selected partly by their scores on layouts 10-29 of those four tasks; no result from the task being tested was used.
2. **Robot facts we measured ourselves.** The model that wrote and merged the lessons was given a table of robot limits from our own calibration experiments, such as stopping distance, reach and heading error. Some of these numbers appear in the memory: the 0.13-0.58 m stopping distance is in all five files.

**The memory is built automatically.** One aim of the study was to test whether a memory built without manual review can help. A model wrote and merged the lessons, and scripts selected the revisions and checked the wording. No lesson was corrected or chosen by hand. Where lessons disagree, the memory keeps both and lists the conflict.

## AS3a: does the memory help without refinement?

**The memory increased clean successes on held-out tasks from 26.4% to 43.2%** (+16.8 points, 95% CI +4.4 to +28.8, p = 0.024; five policies per task and arm). "Held-out task" means that the memory contains no lessons from the task being tested. The gain is an average over the five tasks. Clean successes, without memory (AS1) -> with memory; 25 policies per arm. The lessons for a task come only from the other four tasks.

| Task | Layouts 0-9, of 50 | Layouts 10-29, of 100 |
|---|---|---|
| obstacle_button | 18 -> 22 | 39 -> 52 |
| box_push | 38 -> 38 | 71 -> 76 |
| narrow_gate_button | 0 -> 7 | 0 -> 18 |
| low_shelf_button | 8 -> 17 | 21 -> 47 |
| push_then_press | 2 -> 24 | 3 -> 49 |
| **All** | **66 -> 108 of 250** | **134 -> 242 of 500** |
| Gain in points (95% CI) | +16.8 (+4.4 to +28.8), p = 0.024 | +21.6 (+6.8 to +35.6), p = 0.011 |

Layouts 0-9 are the main comparison.

**The largest gain was on `push_then_press`, which combines skills from the other tasks.** It requires pushing a box and pressing a button, both of which appear in its source tasks. With memory, its clean successes rose from 3 to 49 of 100 on layouts 10-29. This suggests that lessons from individual skills can carry over to a task that combines them.

## AS3b: does the memory help refinement?

**With memory, refined policies reached 78.0% clean successes, against 61.7% without**, a 26% relative increase (+16.3 points, 95% CI -8.6 to +40.6, p = 0.181, exact sign-flip test over 15 pairs). Of the 15 paired repetitions, 7 were better with memory, 4 equal and 4 worse. Clean successes on held-out layouts, against AS2's trace + events arm, from the same start policies; 15 repetitions per arm. Each cell is AS2 -> AS3b, of 20.

| Task | Rep 0 | Rep 1 | Rep 2 | Total, of 60 |
|---|---|---|---|---|
| obstacle_button | 19 -> 18 | 17 -> 18 | 16 -> 19 | 52 -> 55 |
| box_push | 20 -> 20 | 20 -> 20 | 20 -> 20 | 60 -> 60 |
| narrow_gate_button | 0 -> 15 | 5 -> 0 | 0 -> 17 | 5 -> 32 |
| low_shelf_button | 19 -> 19 | 16 -> 18 | 20 -> 19 | 55 -> 56 |
| push_then_press | 13 -> 0 | 0 -> 15 | 0 -> 16 | 13 -> 31 |
| **All, of 300** | | | | **185 (61.7%) -> 234 (78.0%)** |

The two hardest tasks, `narrow_gate_button` and `push_then_press`, supply 45 of the 49 extra clean successes, and their results vary strongly between repetitions.

## Limitations

- **Number of repetitions.** The API budget allowed five policies per task and arm in AS1 and AS3a, and three repetitions per task and arm in AS2 and AS3b. In AS3b, memory raised the average clean success rate by 16.3 points, but results varied strongly between repetitions, so a larger study is needed to establish the size and reliability of this gain.
- **Memory evaluated as a whole.** The studies were designed to test whether an automatically built memory helps at all, so the gains reflect lessons and measured robot facts together. Within the API budget, we prioritized this question over additional arms. A facts-only arm, and one with unrelated text of the same length, would show how much each part contributes and are left for future work.
- **Timing follows the wall clock.** The simulator, the controller and the policy calls run in real time and are not synchronized to simulation time, so results can depend on the speed and load of the machine.
- **Narrow setting.** Five tasks with shared skills, one language model, one robot and one controller, in simulation, with exact robot and object positions given to the policy.
