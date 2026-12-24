# LLM-written control policies for a simulated Unitree G1

An LLM writes Python policies that drive a Unitree G1 humanoid in MuJoCo through NVIDIA's SONIC whole-body controller. The policies are tested on five tasks, refined from feedback on their failures, and helped by a memory: lessons a model distilled from policy revisions on the other tasks, plus facts about the robot.

| Study | Question |
|---|---|
| AS1 | How well do policies work with no refinement? |
| AS2 | Which feedback helps refinement most? |
| AS3a | Does the memory help without refinement? |
| AS3b | Does the memory help refinement? |

Tasks: `obstacle_button`, `box_push`, `narrow_gate_button`, `low_shelf_button`, `push_then_press`. Seeds 0-9 are for training, 10-29 are held out.

## Results

| Study | Clean successes | Finding |
|---|---|---|
| AS1 (baseline) | 66 of 250 | Without refinement or memory, about one episode in four is a clean success |
| AS2 | 46 -> 185 of 300 | Refinement with a trace plus event summary scored highest of five kinds of feedback. The start policies were chosen as the three weakest of five per task (15% clean on held-out layouts, against 27% for all AS1 policies) |
| AS3a | 66 -> 108 of 250 | The memory increased clean successes on held-out tasks from 26.4% to 43.2% (+16.8 points, 95% CI +4.4 to +28.8, p = 0.024; five policies per task and arm) |
| AS3b | 185 -> 234 of 300 | With memory, refined policies reached 78.0% clean successes against 61.7% without, 26% more (+16.3 points, 95% CI -8.6 to +40.6, p = 0.181) |

AS1 and AS3a counts are for layouts 0-9; AS2 and AS3b counts are for the held-out layouts 10-29.

- **What the memory is.** It combines lessons distilled from refinement on the other four tasks with robot limits we measured in calibration. The results are for the memory as a whole.
- **A clean success allows light contact.** Contacts of up to 20 N lasting up to 0.3 s are not counted as collisions.

Full tables, definitions and caveats: [RESULTS.md](RESULTS.md).

## Contents

| Path | What it is |
|---|---|
| `src/llm_control/robot_api/` | Robot API, simulator server, parallel workers |
| `src/llm_control/tasks/` | Scene, task definitions, seeded layouts |
| `src/llm_control/analysis/` | Event extraction and outcomes |
| `src/llm_control/llm/` | Prompts, policy runner, refinement, memory |
| `src/llm_control/studies/` | Scripts that run, audit and report the studies |
| `src/llm_control/calibration/` | Calibration runs, event-detection checks and hand-written policies |
| `experiments/as3_memory/` | The memory used in the studies, one file per held-out task, and its hashes |
| `experiments/as3_memory/build/` | How the memory was built: the selected and rejected revisions, and the original lessons |
| `experiments/as2_neon/plan.example.json` | The AS2/AS3b plan: 5 tasks, 3 start policies each |
| `experiments/as2_start_policies/` | The 15 start policies of AS2 and AS3b, 3 per task |
| `examples/` | Example policies from AS3a and AS3b, and one complete refinement run |
| `patches/` | Local changes to SONIC |

## Related work

This project builds on [HuGo](https://arxiv.org/abs/2609.30594) (Choi et al., 2026), in which an LLM writes and refines closed-loop policy code for a Unitree G1. The policy format, prompt structure and refinement loop follow that work. This project adds a comparison of non-visual feedback types and a cross-task memory, which HuGo names as future work. The code, tasks and experiments here are separate from theirs, and the results are not directly comparable.

## Documentation

- [docs/SETUP.md](docs/SETUP.md): installation
- [docs/REPRODUCE.md](docs/REPRODUCE.md): how to run each study
- [docs/SIMULATION.md](docs/SIMULATION.md): how to run the simulator by hand
